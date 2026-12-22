"""Retraining dataset from live camera labels: train/build_dataset.py --source live.

Frames: camera key frames (frame.source='camera') with a time-block split (core/live.assign_splits):
  train  -> new-class training frames (oversampled x2 + one Part A lighting copy), 15% of them as val
  test   -> written to data/retrain/<name>_live_test/ for gate.py --test live+heldout, NEVER uploaded
  gap    -> unused (key frames next to a test block are near-duplicates of it)
Clean-frame rule: every stored object of a frame (stored objects are already inside the work area) must be
accounted for: a verified label, a confident AUTO-class model detection that is not suppressed, a
"Not a part" answer / suppressed detection (hard negative, no label) or a proposal of an ignored cluster
(background). Frames with an unconfirmed suggestion, an open novel proposal, an unverified detection of a
non-AUTO class, a verified label of a new class that is not exported, or blur are rejected (with reason).
Images are cropped to the key frame's work area (model detections outside it are not stored).
Classes: the base model's names in its order, new classes appended (old class ids never change).
Replay: 250 annotated frames of the 3 original videos (never the gate's held-out last 10%).
Data rule: >= 30 verified train instances in clean frames from >= 2 sessions per new class.
"""
from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]

from core.config import load_config  # noqa: E402
from core.live import assign_splits, check_live_data_rule, suppressed_mask  # noqa: E402
from core.propagation import box_iou  # noqa: E402
from train.build_dataset import allocate, spread, yolo_line, zip_dataset  # noqa: E402
from train.gate import frame_index, heldout_cutoff  # noqa: E402


# ---------------------------------------------------------------- classes
def model_names(weights) -> list[str]:
    from ultralytics import YOLO

    names = YOLO(str(weights)).names
    return [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)


def class_list(base_names: list[str], new_classes: list[str]) -> list[str]:
    """Base model classes in their order, new classes appended: old ids never change."""
    return list(base_names) + [c for c in new_classes if c not in base_names]


# ---------------------------------------------------------------- clean-frame rule
def _polygon(row, propagated: bool = False) -> np.ndarray:
    for value in ((_get(row, "prop_polygon") if propagated else row["label_polygon"]), row["polygon"]):
        if value:
            pts = np.asarray(json.loads(value), dtype=np.float32)
            if pts.size >= 6:
                return pts.reshape(-1, 2)
    x1, y1, x2, y2 = json.loads(row["bbox"])
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)


def frame_objects(con: sqlite3.Connection, frame_id: int) -> list[sqlite3.Row]:
    return con.execute(
        """SELECT d.id, d.class_id, d.confidence, d.bbox, d.polygon, d.source, c.name, c.status,
                  (SELECT l.class_id FROM label l WHERE l.detection_id=d.id AND l.verified=1 AND COALESCE(l.source,'human')='human' ORDER BY l.id DESC LIMIT 1) AS label_class,
                  (SELECT l.polygon FROM label l WHERE l.detection_id=d.id AND l.verified=1 AND COALESCE(l.source,'human')='human' ORDER BY l.id DESC LIMIT 1) AS label_polygon,
                  (SELECT k.kind FROM correction k WHERE k.detection_id=d.id AND k.undone=0 ORDER BY k.id DESC LIMIT 1) AS last_correction,
                  (SELECT l.class_id FROM label l WHERE l.detection_id=d.id AND l.source='propagated' ORDER BY l.id DESC LIMIT 1) AS prop_class,
                  (SELECT l.polygon FROM label l WHERE l.detection_id=d.id AND l.source='propagated' ORDER BY l.id DESC LIMIT 1) AS prop_polygon,
                  EXISTS(SELECT 1 FROM propagated_background b WHERE b.detection_id=d.id) AS prop_background,
                  e.dimension, e.vector
           FROM detection d LEFT JOIN part_class c ON c.id=d.class_id
           LEFT JOIN detection_embedding e ON e.detection_id=d.id
           WHERE d.frame_id=? AND d.deleted=0 ORDER BY d.id""", (frame_id,)).fetchall()


def audit_frame(objects, *, names: list[str], base_names: list[str], new_classes: set[str], class_names: dict,
                cluster_status: dict, suppression: np.ndarray, cluster_ids: dict | None = None,
                background_ids: set | None = None, suppress_threshold: float, known_conf: float,
                blur: float | None = None, blur_threshold: float = 1.0, allow_propagated: bool = True) -> dict:
    """Clean-frame rule for one key frame -> {"reason": None | first reason, "blockers": [every unaccounted object],
    "labels": [(name, pts)], "hard_negatives": n, "new": Counter}.

    Accounted for: a verified label; a confident (>= known_conf) unsuppressed detection of an AUTO base class;
    a "Not a part" answer or a suppressed detection (hard negative, no label); a proposal that is background:
    member of an ignored cluster (cluster_status) or matching the ignore memory now (background_ids, i.e.
    "Not a part" answers applied retroactively to past frames; a model detection in background_ids becomes a
    hard negative instead of a label). With allow_propagated (train frames), a propagated label / propagated
    "Not a part" (core/propagation.py) also accounts for an object; test frames need human answers only.
    Anything else is a blocker."""
    out = {"reason": None, "blockers": [], "labels": [], "hard_negatives": 0, "new": Counter(), "blocker": None,
           "new_propagated": Counter()}
    if blur is not None and blur > blur_threshold:
        out["reason"] = "blurred"
        out["blockers"].append({"kind": "blur", "reason": "blurred"})
        return out

    answered, auto = [], []          # (name, bbox) of human/propagated labels; AUTO labels to cross-check

    def block(row, kind, reason, **extra):
        out["blockers"].append({"kind": kind, "reason": reason, "detection_id": int(row["id"]),
                                "class_id": row["class_id"], "name": row["name"], **extra})

    for row in objects:
        if row["last_correction"] == "not-a-part":
            out["hard_negatives"] += 1
            continue
        if row["label_class"] is not None:
            name = class_names.get(int(row["label_class"]), str(row["label_class"]))
            if name not in names:
                block(row, "label", f"verified label of a new class not exported ({name})")
                continue
            out["labels"].append((name, _polygon(row)))
            answered.append((name, row["bbox"]))
            if name in new_classes:
                out["new"][name] += 1
            continue
        if allow_propagated and _get(row, "prop_background"):
            out["hard_negatives"] += 1                     # "Not a part" carried along the track
            continue
        if allow_propagated and _get(row, "prop_class") is not None:
            name = class_names.get(int(row["prop_class"]), str(row["prop_class"]))
            if name not in names:
                block(row, "label", f"propagated label of a new class not exported ({name})")
                continue
            out["labels"].append((name, _polygon(row, propagated=True)))
            answered.append((name, row["bbox"]))
            if name in new_classes:
                out["new"][name] += 1
                out["new_propagated"][name] += 1
            continue
        if row["source"] == "few-shot":
            block(row, "suggestion", "unconfirmed suggestion")
            continue
        if row["class_id"] is None:
            did = int(row["id"])
            if cluster_status.get(did) == "ignored" or (background_ids and did in background_ids):
                continue                                   # answered background (Not a part), now or retroactively
            cid = cluster_ids.get(did) if cluster_ids else None
            block(row, "proposal", "open novel proposal", cluster_id=cid, cluster_status=cluster_status.get(did))
            continue
        if row["source"] == "model":
            if background_ids and int(row["id"]) in background_ids:
                out["hard_negatives"] += 1              # matches a "Not a part" answer: hard negative, no label
                continue
            if row["status"] == "AUTO" and row["name"] in base_names and float(row["confidence"]) >= known_conf:
                if row["vector"] is not None and len(suppression):
                    vector = np.frombuffer(row["vector"], dtype=np.float32, count=row["dimension"])[None]
                    if suppressed_mask(vector, suppression, suppress_threshold)[0]:
                        out["hard_negatives"] += 1          # looks like a "Not a part": no label
                        continue
                auto.append((len(out["labels"]), row["name"], row["bbox"]))
                out["labels"].append((row["name"], _polygon(row)))
                continue
            block(row, "detection", "low-confidence detection" if float(row["confidence"]) < known_conf
                  else f"unverified detection of {row['status']} class")
    # an AUTO detection on an object that has a human / propagated label of another class is the same object
    # misclassified by the model (e.g. the red cylinder detected as friction_pin_2L): it gets no label
    drop = set()
    for idx, name, bbox in auto:
        b = json.loads(bbox) if bbox else None
        if b and any(n != name and a and box_iou(b, json.loads(a)) >= 0.5 for n, a in answered):
            drop.add(idx)
    if drop:
        out["labels"] = [lab for i, lab in enumerate(out["labels"]) if i not in drop]
        out["superseded"] = len(drop)
    if out["blockers"]:
        first = out["blockers"][0]
        out["reason"] = first["reason"]
        out["blocker"] = blocker_text(first)
        out["labels"] = []
        out["new"] = Counter()
        out["new_propagated"] = Counter()
    return out


def _get(row, key):
    try:
        return row[key]
    except (IndexError, KeyError):
        return None


def blocker_text(b: dict) -> str:
    if b["kind"] == "suggestion":
        return f"suggestion: {b['name']}"
    if b["kind"] == "proposal":
        return (f"cluster {b['cluster_id']} ({b['cluster_status']})" if b.get("cluster_id") is not None
                else "proposal outside clusters")
    return b["reason"]


def cluster_membership(con: sqlite3.Connection, cache_dir: Path, videos) -> tuple[dict, dict, dict]:
    """Detection id -> status / id of its novelty cluster, and cluster id -> video. Members come from each
    session's cluster state AND the DB example ids; the status is the DB's (the user's answer wins)."""
    db_rows = {int(r["id"]): r for r in con.execute("SELECT id, status, example_detection_ids FROM novel_cluster")}
    status, ids, video_of = {}, {}, {}
    for video in videos:
        path = Path(cache_dir) / video / "novel_clusters.json"
        if not path.exists():
            continue
        for cluster in json.loads(path.read_text()).get("clusters", []):
            cid = cluster.get("id")
            row = db_rows.get(cid)
            members = {m for m in cluster.get("member_ids", []) if isinstance(m, int)}
            if row is not None:
                members |= {int(m) for m in json.loads(row["example_detection_ids"] or "[]")}
            video_of[cid] = video
            for m in members:
                status[m] = row["status"] if row is not None else cluster.get("status")
                ids[m] = cid
    for cid, row in db_rows.items():               # clusters known only to the DB (no session state file)
        if cid in video_of:
            continue
        for m in json.loads(row["example_detection_ids"] or "[]"):
            status.setdefault(int(m), row["status"])
            ids.setdefault(int(m), cid)
            if cid not in video_of:
                v = con.execute("SELECT f.video FROM detection d JOIN frame f ON f.id=d.frame_id WHERE d.id=?",
                                (int(m),)).fetchone()
                if v is not None:
                    video_of[cid] = v[0]
    return status, ids, video_of


PROPAGATED_SPLITS = ("train", "ptest")      # splits whose frames carry propagated labels (core/propagation.py)


class LiveAuditor:
    """Clean-frame rule over camera key frames with every answer applied retroactively:
    proposals of ignored clusters, and open proposals whose novelty feature matches the ignore memory now
    (the test the live novelty filter applies to new frames, at the same threshold), count as background."""

    def __init__(self, con: sqlite3.Connection, cfg: dict, names: list[str], base_names: list[str],
                 new_classes, class_names: dict):
        from core.prototypes import PrototypeMemory

        self.con, self.cfg = con, cfg
        videos = [r[0] for r in con.execute("SELECT DISTINCT video FROM frame WHERE source='camera'")]
        self.cluster_status, self.cluster_ids, self.cluster_video = cluster_membership(con, Path(cfg["cache_dir"]), videos)
        rows = con.execute("SELECT dimension, vector FROM suppression WHERE active=1").fetchall()
        suppression = np.zeros((0, 384), np.float32)
        if rows:   # every active suppression (user "Not a part" + learned background of any source)
            mat = np.stack([np.frombuffer(r["vector"], np.float32, r["dimension"]) for r in rows])
            suppression = mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)
        self.memory = PrototypeMemory.load(cfg["prototypes_dir"])
        self.ignore_thr = float(cfg.get("live_ignore_similarity", 0.80))
        self.retro = Counter()
        self.ctx = dict(names=names, base_names=base_names, new_classes=set(new_classes), class_names=class_names,
                        cluster_status=self.cluster_status, cluster_ids=self.cluster_ids, suppression=suppression,
                        suppress_threshold=float(cfg.get("live_suppress_similarity", 0.85)),
                        known_conf=float(cfg.get("known_conf", 0.5)), blur_threshold=float(cfg["blur_threshold"]))

    def background_ids(self, frame, objects) -> set[int]:
        from core.novelty import NoveltyDetector

        # open proposals and unverified model detections (a known-class detection of something the user
        # called "Not a part", e.g. the rail bolt detected as a pin, must not become a training label)
        open_rows = [o for o in objects if o["label_class"] is None and o["last_correction"] is None
                     and _get(o, "prop_class") is None and not _get(o, "prop_background")
                     and o["vector"] is not None and o["source"] != "few-shot"
                     and (o["class_id"] is not None or self.cluster_status.get(int(o["id"])) != "ignored")]
        if not open_rows or not len(self.memory.ignored):
            return set()
        image = cv2.imread(frame["image_path"])
        if image is None:
            return set()
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        out = set()
        for o in open_rows:
            dino = np.frombuffer(o["vector"], np.float32, o["dimension"]).copy()
            proposal = {"bbox": json.loads(o["bbox"]), "polygon": json.loads(o["polygon"] or "null")}
            if self.memory.is_ignored(NoveltyDetector._combined_feature(rgb, proposal, dino), thr=self.ignore_thr):
                out.add(int(o["id"]))
                kind = "proposals" if o["class_id"] is None else f"{o['name']} detections (-> hard negatives)"
                self.retro[f"{kind} matched to Not a part"] += 1
        return out

    def audit(self, frame, allow_propagated: bool | None = None) -> tuple[list, dict]:
        """allow_propagated defaults to the frame's split: propagated labels exist on 'train' and 'ptest'
        (provisional test session) frames only."""
        objects = frame_objects(self.con, frame["id"])
        if allow_propagated is None:
            allow_propagated = (frame["split"] or "train") in PROPAGATED_SPLITS
        audit = audit_frame(objects, blur=frame["blur_score"], background_ids=self.background_ids(frame, objects),
                            allow_propagated=allow_propagated, **self.ctx)
        if audit.get("superseded"):
            self.retro["model detections superseded by a human/propagated label (no label)"] += audit["superseded"]
        if not objects and not audit["reason"]:
            audit["reason"] = "no objects"
        return objects, audit


def live_names(con: sqlite3.Connection, cfg: dict, classes=None, base_weights=None):
    """(base path, base names, new classes, all names, class id -> name) for a live export."""
    class_rows = {int(r["id"]): (r["name"], r["status"]) for r in con.execute("SELECT id, name, status FROM part_class")}
    learnable = [name for _, (name, status) in sorted(class_rows.items()) if status in ("LABELLED", "LEARNING")]
    if classes:
        unknown = [c for c in classes if c not in learnable]
        if unknown:
            raise SystemExit(f"Not a LABELLED/LEARNING class: {unknown}. Live classes: {learnable}")
        new_classes = [c for c in learnable if c in classes]   # stable order: part_class id
    else:
        new_classes = learnable
    base = Path(base_weights or ROOT / cfg.get("current_model", cfg["weights"]))
    base = base if base.is_absolute() else ROOT / base
    base_names = model_names(base)
    return base, base_names, new_classes, class_list(base_names, new_classes), {cid: n for cid, (n, _) in class_rows.items()}


def pending_frames(con: sqlite3.Connection, cfg: dict | None = None, base_weights=None) -> list[dict]:
    """Camera key frames (train/test, not gap) rejected by the clean-frame rule, with all their blockers.
    Frames holding verified labels first (they are what the data rule counts), then newest first."""
    cfg = cfg or load_config()
    assign_splits(con)
    from core.propagation import propagate
    propagate(con, config=cfg)                     # answers carried along tracks, retroactively
    _, base_names, new_classes, names, class_names = live_names(con, cfg, None, base_weights)
    auditor = LiveAuditor(con, cfg, names, base_names, new_classes, class_names)
    out = []
    for frame in con.execute("""SELECT id, session, frame_idx, image_path, blur_score, split, roi, captured_at, video
                                FROM frame WHERE source='camera' AND COALESCE(split,'train')!='gap'
                                ORDER BY captured_at DESC, frame_idx DESC""").fetchall():
        objects, audit = auditor.audit(frame)
        if not audit["blockers"]:
            continue
        out.append({"frame": dict(frame), "reason": audit["reason"], "blockers": audit["blockers"],
                    "n_verified": sum(o["label_class"] is not None for o in objects)})
    out.sort(key=lambda f: (f["n_verified"] == 0,))
    for f in out:
        for b in f["blockers"]:
            if b.get("cluster_id") is not None:
                b["video"] = auditor.cluster_video.get(b["cluster_id"], f["frame"]["video"])
    return out


# ---------------------------------------------------------------- images
def crop_box(roi, width: int, height: int) -> tuple[int, int, int, int]:
    if not roi:
        return 0, 0, width, height
    x1, y1, x2, y2 = roi
    return (max(0, int(x1 * width)), max(0, int(y1 * height)), min(width, int(round(x2 * width))),
            min(height, int(round(y2 * height))))


def crop_lines(image: np.ndarray, roi, labels, names: list[str]) -> tuple[np.ndarray, list[str]]:
    """Crop to the work area and convert (name, pixel polygon) labels to YOLO lines in the crop."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = crop_box(roi, w, h)
    crop = image[y1:y2, x1:x2]
    lines = []
    for name, pts in labels:
        line = yolo_line(names.index(name), np.asarray(pts, np.float32) - [x1, y1], x2 - x1, y2 - y1)
        if line:
            lines.append(line)
    return crop, lines


# ---------------------------------------------------------------- build
def select_provisional_sessions(per_session: dict, new_classes: list[str], min_test: int, *,
                                max_sessions: int = 3, rule=None) -> dict:
    """Pick whole sessions to hold out as a provisional test set.

    per_session = {session: {class: clean instances (human + propagated)}}. A choice is valid when every new
    class has >= min_test instances in the held-out sessions AND the data rule still passes on the sessions
    left for training. Fewest sessions first, then the most recent ones (session names are timestamps).
    Returns {"sessions", "test", "train_rule", "tried"}; sessions is None when nothing up to max_sessions works.
    """
    from itertools import combinations

    rule = rule or check_live_data_rule
    order = sorted(per_session, reverse=True)                       # newest first
    tried = {}
    for k in range(1, max_sessions + 1):
        valid, why = [], Counter()
        for combo in combinations(order, k):
            test = {c: sum(per_session[s].get(c, 0) for s in combo) for c in new_classes}
            low = [c for c in new_classes if test[c] < min_test]
            train_rule = {c: rule({s: n.get(c, 0) for s, n in per_session.items() if s not in combo})
                          for c in new_classes}
            broken = [c for c, r in train_rule.items() if not r["passed"]]
            if low:
                why[f"test < {min_test}: " + ", ".join(low)] += 1
            elif broken:
                why["train data rule fails: " + ", ".join(broken)] += 1
            else:
                valid.append((combo, test, train_rule))
        if valid:
            combo, test, train_rule = valid[0]                     # combinations() keeps newest-first order
            return {"sessions": sorted(combo), "test": test, "train_rule": train_rule, "tried": tried,
                    "alternatives": [sorted(v[0]) for v in valid[1:4]]}
        tried[k] = dict(why.most_common(4))
    return {"sessions": None, "test": {}, "train_rule": {}, "tried": tried, "alternatives": []}


def _hold_out_sessions(con, cfg, auditor, frames, new_classes, min_test, test_sessions, max_sessions, lock=True):
    """Choose the provisional test sessions from the clean train counts and mark their frames 'ptest', locked
    at once (split_locked=1) so that a dashboard / worker running assign_splits meanwhile cannot re-split them.
    Returns (selection, restore rows (split, split_locked, id) to undo the marking)."""
    per_session = defaultdict(Counter)
    for frame in frames:
        if (frame["split"] or "train") != "train":
            continue
        _, audit = auditor.audit(frame)
        if not audit["reason"]:
            for name, n in audit["new"].items():
                per_session[frame["session"]][name] += n
    for (s,) in con.execute("SELECT DISTINCT session FROM frame WHERE source='camera' AND session IS NOT NULL"):
        per_session.setdefault(s, Counter())
    if test_sessions:
        unknown = sorted(set(test_sessions) - set(per_session))
        if unknown:
            raise SystemExit(f"Unknown session(s) for --test-sessions: {', '.join(unknown)}")
        rest = {s: n for s, n in per_session.items() if s not in test_sessions}
        selection = {"sessions": sorted(test_sessions), "tried": {}, "alternatives": [], "chosen_by": "user",
                     "test": {c: sum(per_session[s].get(c, 0) for s in test_sessions) for c in new_classes},
                     "train_rule": {c: check_live_data_rule({s: n.get(c, 0) for s, n in rest.items()}) for c in new_classes}}
    else:
        selection = select_provisional_sessions(per_session, new_classes, min_test, max_sessions=max_sessions)
        selection["chosen_by"] = "auto"
    selection["candidates"] = {s: {c: n for c, n in per_session[s].items() if n} for s in sorted(per_session)}
    restore = []
    if selection["sessions"]:
        marks = ",".join("?" * len(selection["sessions"]))
        restore = [(r["split"], r["split_locked"], r["id"]) for r in con.execute(
            f"SELECT id, split, split_locked FROM frame WHERE source='camera' AND session IN ({marks})", selection["sessions"])]
        locked = [r for r in restore if r[1] == 1]
        if locked:
            raise SystemExit(f"{len(locked)} frames of {', '.join(selection['sessions'])} are locked by an exported dataset; "
                             "release it first (--overwrite of that dataset) or pick other --test-sessions")
        con.execute(f"UPDATE frame SET split='ptest', split_locked=? WHERE source='camera' AND session IN ({marks})",
                    [1 if lock else 0, *selection["sessions"]])
        con.commit()
    return selection, restore


def build_live(db_path: Path, out: Path, classes: list[str] | None = None, *, base_weights=None, replay_n: int = 250,
               val_frac: float = 0.15, oversample: int = 2, augment: bool = True, max_background: int = 30,
               seed: int = 17, make_zip: bool = False, check_only: bool = False, live_dir: Path | None = None,
               overwrite: bool = False, min_test: int | None = None, provisional_test: bool = False,
               test_sessions: list[str] | None = None, provisional_max_sessions: int = 3) -> dict:
    """provisional_test: hold out whole sessions as a provisional test set (split 'ptest', labels = human +
    propagated, never trained on) instead of requiring >= live_test_target human-answered test instances.
    The sessions are chosen by select_provisional_sessions (or given as test_sessions)."""
    cfg = load_config()
    from core.db import init_db

    con = init_db(db_path)                                 # applies migrations (frame.roi, split_locked)
    con.row_factory = sqlite3.Row
    assign_splits(con)                                     # time-block split, locked frames unchanged
    from core.propagation import propagate
    propagation = propagate(con, config=cfg)               # human answers carried along tracks (retroactive)
    base, base_names, new_classes, names, class_names = live_names(con, cfg, classes, base_weights)
    if not new_classes:
        raise SystemExit("No LABELLED/LEARNING classes to export")
    live_dir = Path(live_dir or ROOT / "data/live")

    frames = con.execute(
        """SELECT id, session, frame_idx, image_path, blur_score, split, roi, captured_at, video FROM frame
           WHERE source='camera' ORDER BY session, captured_at, frame_idx""").fetchall()
    auditor = LiveAuditor(con, cfg, names, base_names, new_classes, class_names)
    min_test = int(cfg.get("live_test_target", 20) if min_test is None else min_test)
    min_sessions = int(cfg.get("live_min_sessions", 2))

    released = False
    if out.exists() and not check_only:                    # fail fast, and free the old export's frames first
        if not overwrite:
            raise SystemExit(f"{out} already exists; pick another --name or pass --overwrite")
        from core.live_testset import release_dataset
        try:
            release_dataset(con, out)              # refuses if it was zipped or a model was registered on it
        except ValueError as exc:
            raise SystemExit(f"Cannot overwrite {out.name}: {exc}")
        released = True
        assign_splits(con)
        propagation = propagate(con, config=cfg)
        frames = con.execute(
            """SELECT id, session, frame_idx, image_path, blur_score, split, roi, captured_at, video FROM frame
               WHERE source='camera' ORDER BY session, captured_at, frame_idx""").fetchall()

    provisional, restore = None, []
    if provisional_test:
        provisional, restore = _hold_out_sessions(con, cfg, auditor, frames, new_classes, min_test, test_sessions,
                                                  provisional_max_sessions, lock=True)
        if provisional["sessions"]:
            propagation = propagate(con, config=cfg)       # the held-out sessions are now 'ptest': labelled in full
            frames = con.execute(
                """SELECT id, session, frame_idx, image_path, blur_score, split, roi, captured_at, video FROM frame
                   WHERE source='camera' ORDER BY session, captured_at, frame_idx""").fetchall()
            auditor = LiveAuditor(con, cfg, names, base_names, new_classes, class_names)

    def undo_hold_out():                                   # check / refusal: put the sessions back as they were
        if restore:
            con.executemany("UPDATE frame SET split=?, split_locked=? WHERE id=?", restore)
            con.commit()
            propagate(con, config=cfg)

    verified = defaultdict(lambda: defaultdict(Counter))     # class -> session -> split -> instances (before clean rule)
    for row in con.execute(
            """SELECT c.name, f.session, COALESCE(f.split,'train') AS split, COUNT(*) AS n FROM label l
               JOIN part_class c ON c.id=l.class_id JOIN detection d ON d.id=l.detection_id JOIN frame f ON f.id=d.frame_id
               WHERE l.verified=1 AND f.source='camera' GROUP BY c.name, f.session, split"""):
        verified[row["name"]][row["session"]][row["split"]] += int(row["n"])
    propagated = defaultdict(lambda: defaultdict(Counter))   # class -> session -> split -> propagated labels
    for row in con.execute(
            """SELECT c.name, f.session, COALESCE(f.split,'train') AS split, COUNT(*) AS n FROM label l
               JOIN part_class c ON c.id=l.class_id JOIN detection d ON d.id=l.detection_id JOIN frame f ON f.id=d.frame_id
               WHERE l.source='propagated' AND f.source='camera' GROUP BY c.name, f.session, split"""):
        propagated[row["name"]][row["session"]][row["split"]] += int(row["n"])
    blocked_by_class = defaultdict(Counter)                  # class -> reason -> rejected frames showing it

    sessions = defaultdict(lambda: {"frames": Counter(), "kept": Counter(), "rejected": Counter()})
    kept = {"train": [], "test": [], "ptest": [], "ptest_human": []}
    blockers = Counter()
    for frame in frames:
        split = frame["split"] or "train"
        s = sessions[frame["session"]]
        s["frames"][split] += 1
        if split == "gap":
            continue
        objects, audit = auditor.audit(frame)
        if split == "ptest" and not audit["reason"] and audit["new"]:
            _, human = auditor.audit(frame, allow_propagated=False)   # also human-verified GT on its own?
            if not human["reason"]:
                kept["ptest_human"].append({"frame": dict(frame), **human})
        if audit["reason"]:
            s["rejected"][f"{split}: {audit['reason']}"] += 1
            if audit["blockers"] and any(o["label_class"] is not None or _get(o, "prop_class") is not None
                                         for o in objects):
                for what in {blocker_text(b) for b in audit["blockers"]}:
                    blockers[what] += 1                    # what keeps labelled frames out
            shown = {class_names.get(int(c)) for o in objects
                     for c in (o["label_class"], _get(o, "prop_class"), o["class_id"] if o["source"] == "few-shot" else None)
                     if c is not None}
            for c in shown & set(new_classes):
                blocked_by_class[c][f"{split}: {audit['reason']}"] += 1
            continue
        s["kept"][split] += 1
        kept[split].append({"frame": dict(frame), **audit})

    new_train = [k for k in kept["train"] if k["new"]]
    per_class_train = {c: Counter() for c in new_classes}
    for k in new_train:
        for name, n in k["new"].items():
            per_class_train[name][k["frame"]["session"]] += n
    prop_train = {c: Counter() for c in new_classes}
    for k in new_train:
        for name, n in k["new_propagated"].items():
            prop_train[name][k["frame"]["session"]] += n
    rules = {c: check_live_data_rule(dict(per_class_train[c])) for c in new_classes}
    test_instances = {c: Counter() for c in new_classes}
    for k in kept["test"] + kept["ptest_human"]:            # human-verified test frames
        for name, n in k["new"].items():
            test_instances[name][k["frame"]["session"]] += n
    test_rule = {c: {"instances": sum(test_instances[c].values()),
                     "sessions": sorted(s for s, n in test_instances[c].items() if n),
                     "passed": sum(test_instances[c].values()) >= min_test
                     and len([n for n in test_instances[c].values() if n]) >= (min_sessions if min_test > 0 else 0)}
                 for c in new_classes}
    if provisional is not None:
        prov_counts = {c: {"human": 0, "propagated": 0, "sessions": Counter()} for c in new_classes}
        for k in kept["ptest"] + kept["test"]:
            for name, n in k["new"].items():
                p = k.get("new_propagated", {}).get(name, 0) if k["frame"]["split"] == "ptest" else 0
                prov_counts[name]["human"] += n - p
                prov_counts[name]["propagated"] += p
                prov_counts[name]["sessions"][k["frame"]["session"]] += n
        prov_rule = {c: {"instances": v["human"] + v["propagated"], "human": v["human"], "propagated": v["propagated"],
                         "sessions": dict(v["sessions"]), "passed": v["human"] + v["propagated"] >= min_test}
                     for c, v in prov_counts.items()}
        provisional.update(per_class=prov_rule, min_instances=min_test,
                           passed=bool(provisional["sessions"]) and all(r["passed"] for r in prov_rule.values()),
                           frames=len(kept["ptest"]), human_frames=len(kept["ptest_human"]))
        # the gate decides on this set: it replaces the human test rule for this round
        test_rule = {c: {"instances": r["instances"], "sessions": sorted(r["sessions"]), "passed": r["passed"]}
                     for c, r in prov_rule.items()}
    background = spread([k for k in kept["train"] if not k["new"] and k["hard_negatives"]], max_background)
    learned_bg = sorted((live_dir / "background").glob("*/frames/*.jpg"))
    learned_bg = spread(learned_bg, max(0, max_background - len(background)))

    manifest = {
        "source": "live", "db": str(db_path), "base_model": str(base.relative_to(ROOT) if base.is_relative_to(ROOT) else base),
        "names": names, "new_classes": new_classes, "base_names": base_names,
        "data_rule": {"passed": all(r["passed"] for r in rules.values()), "per_class": rules},
        "verified_before_clean": {c: {s: dict(v) for s, v in verified[c].items()} for c in new_classes},
        "propagated_before_clean": {c: {s: dict(v) for s, v in propagated[c].items()} for c in new_classes},
        "train_instances_clean": {c: dict(per_class_train[c]) for c in new_classes},
        "train_propagated_clean": {c: dict(prop_train[c]) for c in new_classes},
        "blocked_frames_by_class": {c: dict(blocked_by_class[c].most_common()) for c in new_classes},
        "propagation": propagation,
        "test_instances_clean": {c: dict(test_instances[c]) for c in new_classes},
        "test_rule": {"min_instances": min_test, "min_sessions": 1 if provisional else min_sessions,
                      "per_class": test_rule, "passed": all(r["passed"] for r in test_rule.values()),
                      "kind": "provisional" if provisional else "human"},
        "provisional_test": provisional,
        "blocking_labelled_frames": dict(blockers.most_common()),
        "retroactive_background": dict(auditor.retro),
        "sessions": {s: {k: dict(v) for k, v in d.items()} for s, d in sessions.items()},
        "new_class_train_frames": len(new_train), "test_frames": len(kept["test"]),
        "background_frames": {"hard_negative_frames": len(background), "learned_empty_frames": len(learned_bg)},
        "replay_n": replay_n, "val_frac": val_frac, "oversample": oversample, "augment": augment, "seed": seed,
    }
    if check_only or not manifest["data_rule"]["passed"] or not manifest["test_rule"]["passed"]:
        undo_hold_out()
        con.close()
        print_live_manifest(manifest, out)
        if provisional is not None and not provisional["sessions"] and not check_only:
            raise SystemExit("No session choice gives a provisional test set, dataset NOT built (see above).")
        if not manifest["data_rule"]["passed"] and not check_only:
            missing = "; ".join(f"{c}: {', '.join(r['missing'])}" for c, r in rules.items() if not r["passed"])
            raise SystemExit(f"Data rule not met, dataset NOT built. Missing: {missing}")
        if not manifest["test_rule"]["passed"] and not check_only:
            short = "; ".join(f"{c}: {r['instances']}/{min_test} from {len(r['sessions'])} session(s)"
                              for c, r in test_rule.items() if not r["passed"])
            if provisional is not None:
                raise SystemExit(f"Provisional test set too small, dataset NOT built ({short}).")
            raise SystemExit(f"Live test split too small for the gate, dataset NOT built ({short}). "
                             "Review test frames in the dashboard's Test review tab, or move a train block to test.")
        return manifest

    if out.exists():
        import shutil

        assert released                                    # released before the audit (above)
        shutil.rmtree(out)
        shutil.rmtree(out.parent / f"{out.name}_live_test", ignore_errors=True)
        shutil.rmtree(out.parent / f"{out.name}_provisional_test", ignore_errors=True)
    test_dir = out.parent / f"{out.name}_live_test"
    prov_dir = out.parent / f"{out.name}_provisional_test"
    for d in (out / "train", out / "val", test_dir) + ((prov_dir,) if provisional else ()):
        (d / "images").mkdir(parents=True, exist_ok=False)
        (d / "labels").mkdir()
    from core.partA.light_bg_aug import lighting

    counts = {s: Counter() for s in ("train", "val", "test", "provisional")}
    images = Counter()

    def write(root: Path, split: str, name: str, image, lines):
        cv2.imwrite(str(root / "images" / f"{name}.jpg"), image)
        (root / "labels" / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        images[split] += 1
        for line in lines:
            counts[split][names[int(line.split()[0])]] += 1

    # val: per session, evenly over time
    val_ids = set()
    by_session = defaultdict(list)
    for k in new_train:
        by_session[k["frame"]["session"]].append(k)
    for lst in by_session.values():
        n_val = round(len(lst) * val_frac) if len(lst) >= 4 else 0
        val_ids |= {k["frame"]["id"] for k in spread(lst[1:-1] if len(lst) > 2 else lst, n_val)}
    manifest["frames"] = []
    rng = np.random.default_rng(seed)
    for k in new_train:
        f = k["frame"]
        image = cv2.imread(f["image_path"])
        if image is None:
            raise FileNotFoundError(f["image_path"])
        crop, lines = crop_lines(image, json.loads(f["roi"]) if f["roi"] else None, k["labels"], names)
        split = "val" if f["id"] in val_ids else "train"
        name = f"live_{f['session']}_{f['frame_idx']:06d}"
        files = [name]
        write(out / split, split, name, crop, lines)
        if split == "train":
            for rep in range(1, oversample):
                write(out / split, split, f"{name}_dup{rep}", crop, lines)
                files.append(f"{name}_dup{rep}")
            if augment:
                write(out / split, split, f"{name}_aug", lighting(crop, rng), lines)
                files.append(f"{name}_aug")
        manifest["frames"].append({"frame_id": f["id"], "session": f["session"], "frame_idx": f["frame_idx"],
                                   "split": split, "files": files, "new": dict(k["new"]),
                                   "labels": len(lines), "hard_negatives": k["hard_negatives"], "roi": f["roi"]})
    manifest["background"] = []
    for k in background:
        f = k["frame"]
        crop, lines = crop_lines(cv2.imread(f["image_path"]), json.loads(f["roi"]) if f["roi"] else None, k["labels"], names)
        name = f"bg_{f['session']}_{f['frame_idx']:06d}"
        write(out / "train", "train", name, crop, lines)
        manifest["background"].append({"file": name, "frame_id": f["id"], "hard_negatives": k["hard_negatives"]})
    for path in learned_bg:
        side = path.with_suffix(".json")
        roi = json.loads(side.read_text()).get("roi") if side.exists() else None
        crop, _ = crop_lines(cv2.imread(str(path)), roi, [], names)
        name = f"bg_empty_{path.parent.parent.name}_{path.stem}"
        write(out / "train", "train", name, crop, [])     # empty scene: no parts, no labels
        manifest["background"].append({"file": name, "path": str(path)})
    manifest["test"] = []
    for k in kept["test"] + kept["ptest_human"]:          # human-verified GT only
        f = k["frame"]
        crop, lines = crop_lines(cv2.imread(f["image_path"]), json.loads(f["roi"]) if f["roi"] else None, k["labels"], names)
        name = f"test_{f['session']}_{f['frame_idx']:06d}"
        write(test_dir, "test", name, crop, lines)
        manifest["test"].append({"file": name, "frame_id": f["id"], "session": f["session"], "new": dict(k["new"])})
    manifest["live_test_dir"] = str(test_dir)
    if provisional:                                       # held-out sessions (human + propagated) + the human test frames
        provisional["files"] = []
        for k in kept["ptest"] + kept["test"]:
            f = k["frame"]
            crop, lines = crop_lines(cv2.imread(f["image_path"]), json.loads(f["roi"]) if f["roi"] else None, k["labels"], names)
            name = f"test_{f['session']}_{f['frame_idx']:06d}"
            write(prov_dir, "provisional", name, crop, lines)
            provisional["files"].append({"file": name, "frame_id": f["id"], "session": f["session"],
                                         "new": dict(k["new"]), "propagated": dict(k.get("new_propagated", {}))})
        provisional["dir"] = str(prov_dir)
        provisional["frame_ids"] = [r[0] for r in con.execute(
            f"SELECT id FROM frame WHERE source='camera' AND session IN ({','.join('?' * len(provisional['sessions']))})",
            provisional["sessions"])]

    # replay: annotated frames of the original videos, never the held-out last 10%
    videos = {}
    for d in map(Path, cfg["datasets"]):
        gt_names = yaml.safe_load((d / "data.yaml").read_text())["names"]
        cutoff = heldout_cutoff(d)
        imgs = sorted((p for p in (d / "train/images").glob("*.jpg") if (frame_index(p) or 10**9) <= cutoff),
                      key=lambda p: frame_index(p))
        videos[d.name] = (d, gt_names, imgs)
    quota = allocate({v: len(i) for v, (_, _, i) in videos.items()}, replay_n, 1.0)
    manifest["replay"] = []
    for video, (d, gt_names, imgs) in videos.items():
        for path in spread(imgs, quota[video]):
            label = d / "train/labels" / f"{path.stem}.txt"
            lines = []
            for raw in (label.read_text().splitlines() if label.exists() else []):
                parts = raw.split()
                if len(parts) >= 7 and gt_names[int(parts[0])] in names:
                    parts[0] = str(names.index(gt_names[int(parts[0])]))
                    lines.append(" ".join(parts))
            name = f"replay_{video.replace('-', '_')}_{frame_index(path):06d}"
            write(out / "train", "train", name, cv2.imread(str(path)), lines)
            manifest["replay"].append({"file": name, "video": video, "frame_idx": frame_index(path)})
    manifest["replay_per_video"] = dict(Counter(r["video"] for r in manifest["replay"]))
    manifest["counts_per_class"] = {s: {n: counts[s][n] for n in names} for s in counts}
    manifest["images"] = dict(images)
    (out / "data.yaml").write_text(yaml.safe_dump({"path": str(out.resolve()), "train": "train/images", "val": "val/images",
                                                   "nc": len(names), "names": names}, sort_keys=False))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    used = [f["frame_id"] for f in manifest["frames"]] + [b["frame_id"] for b in manifest["background"] if "frame_id" in b] + \
           [t["frame_id"] for t in manifest["test"]]
    used += (provisional or {}).get("frame_ids", [])     # held-out sessions stay out until released
    con.executemany("UPDATE frame SET split_locked=1 WHERE id=?", [(i,) for i in used])  # never re-split
    con.commit()
    con.close()
    print_live_manifest(manifest, out)
    if make_zip:
        manifest["zip"] = str(zip_dataset(out))
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
        extra = f" and {prov_dir.name}/" if provisional else ""
        print(f"Wrote {manifest['zip']} (the test frames in {test_dir.name}/{extra} are not in the zip)")
    return manifest


def print_live_manifest(m: dict, out: Path) -> None:
    print(f"Live dataset: {out}  (base model {m['base_model']}; classes {len(m['names'])}: "
          f"old 0-{len(m['base_names']) - 1}, new {', '.join(f'{len(m['base_names']) + i}={c}' for i, c in enumerate(m['new_classes']))})")
    print("\nLabels per session: human-verified (by split), propagated along tracks (train), and train/test "
          "instances in clean frames (clean train = human + propagated; clean test = human only):")
    print(f"{'class':16s} {'session':16s} {'human':>6s} {'train':>6s} {'test':>5s} {'gap':>4s} {'propag':>7s} "
          f"{'clean train':>11s} {'(propag)':>9s} {'clean test':>10s}")
    for c in m["new_classes"]:
        sessions = sorted(set(m["verified_before_clean"].get(c, {})) | set(m["train_instances_clean"].get(c, {}))
                          | set(m.get("propagated_before_clean", {}).get(c, {})))
        for s in sessions:
            v = m["verified_before_clean"].get(c, {}).get(s, {})
            pr = sum(m.get("propagated_before_clean", {}).get(c, {}).get(s, {}).values())
            print(f"{c:16s} {s:16s} {sum(v.values()):6d} {v.get('train', 0):6d} {v.get('test', 0):5d} {v.get('gap', 0):4d} "
                  f"{pr:7d} {m['train_instances_clean'].get(c, {}).get(s, 0):11d} "
                  f"{m.get('train_propagated_clean', {}).get(c, {}).get(s, 0):9d} {m['test_instances_clean'].get(c, {}).get(s, 0):10d}")
    if m.get("propagation"):
        p = m["propagation"]
        print(f"\nPropagation: {p['sources']} human answers -> {p['labels']} propagated labels, "
              f"{p['background']} propagated background ({p['conflicts']} conflicts left unlabelled)")
    if any(m.get("blocked_frames_by_class", {}).values()):
        print("\nBlocked frames per class (rejected key frames that show the class) and why:")
        for c, reasons in m["blocked_frames_by_class"].items():
            if reasons:
                print(f"  {c:16s} " + "; ".join(f"{n} {r}" for r, n in reasons.items()))
    print("\nClean-frame rule per session (kept / rejected and why):")
    for s, d in sorted(m["sessions"].items()):
        print(f"  {s}: frames {d['frames']}  kept {d['kept']}")
        for reason, n in sorted(d["rejected"].items(), key=lambda kv: -kv[1]):
            print(f"      rejected {n:4d}  {reason}")
    if m.get("blocking_labelled_frames"):
        print("\nWhat keeps frames WITH your labels out (answer these, then re-check; a frame can have several):")
        for what, n in list(m["blocking_labelled_frames"].items())[:15]:
            print(f"  {n:4d} labelled frames blocked by {what}")
    if m.get("retroactive_background"):
        print("\nAnswers applied to past frames: " + ", ".join(f"{n} {k}" for k, n in m["retroactive_background"].items()))
    print("\nData rule (>= 30 train instances in clean frames, human + propagated, >= 2 sessions):")
    for c, r in m["data_rule"]["per_class"].items():
        print(f"  {c:16s} {'PASS' if r['passed'] else 'FAIL'}  {r['instances']} instances from {len(r['sessions'])} session(s)"
              + (f"  -> missing: {'; '.join(r['missing'])}" if r["missing"] else ""))
    pv = m.get("provisional_test")
    if pv is not None:
        print("\nPROVISIONAL TEST (whole sessions held out, never trained on; GT = human + propagated labels):")
        for k, why in pv.get("tried", {}).items():
            print(f"  no valid choice with {k} session(s): " + "; ".join(f"{n}x {r}" for r, n in why.items()))
        if not pv.get("sessions"):
            print("  no session choice works; candidates (clean instances per session):")
            for sess, c in pv.get("candidates", {}).items():
                print(f"    {sess}: {c}")
        else:
            print(f"  held-out sessions ({pv.get('chosen_by')}): {', '.join(pv['sessions'])}"
                  + (f"   (next options: {pv['alternatives']})" if pv.get("alternatives") else ""))
            print(f"  {'class':16s} {'test total':>10s} {'human':>6s} {'propag':>7s}  per session")
            for c, r in pv.get("per_class", {}).items():
                print(f"  {c:16s} {r['instances']:10d} {r['human']:6d} {r['propagated']:7d}  "
                      + ", ".join(f"{sess}: {n}" for sess, n in r["sessions"].items())
                      + ("" if r["passed"] else f"   LOW (< {pv['min_instances']})"))
            print(f"  provisional test frames: {pv.get('frames', 0)} from held-out sessions + the human test frames; "
                  f"{pv.get('human_frames', 0)} held-out frames are fully human-answered (also in the human-verified test)")
            print("  train data rule without these sessions: " + ", ".join(
                f"{c} {'PASS' if r['passed'] else 'FAIL'} ({len(r['sessions'])} sessions)" for c, r in pv["train_rule"].items()))
    if m.get("test_rule"):
        t = m["test_rule"]
        if t.get("kind") == "provisional":
            print("\nHuman-verified test (reported by the gate, not decided on this round):")
            for c, per in m["test_instances_clean"].items():
                print(f"  {c:16s} {sum(per.values()):3d}  " + ", ".join(f"{sess}: {n}" for sess, n in per.items()))
        else:
          print(f"\nLive test split (human-answered clean test frames, >= {t['min_instances']} per class from >= {t['min_sessions']} sessions):")
          for c, r in t["per_class"].items():
            per = m["test_instances_clean"].get(c, {})
            print(f"  {c:16s} {'OK  ' if r['passed'] else 'LOW '} {r['instances']:3d}  " + ", ".join(f"{s}: {n}" for s, n in per.items()))
    if "images" in m:
        print(f"\nimages {m['images']}; new-class train frames {m['new_class_train_frames']}, test frames {m['test_frames']}, "
              f"background {m['background_frames']}, replay {m['replay_per_video']}")
        for s, c in m["counts_per_class"].items():
            print(f"  {s} instances per class: {c}")
