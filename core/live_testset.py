"""Live test split: progress toward the gate's target, review queue and time-block moves.

The gate tests new classes on live TEST key frames that are clean and human-answered (propagation never labels
test frames). Target: >= live_test_target (20) human test instances per class from >= live_min_sessions (2)
sessions.

- test_progress(): clean human test instances per class and session, plus instances still waiting for an answer
  in blocked test frames (they count once the frame is reviewed in the dashboard's Test review tab).
- suggest_block() / move_block_to_test(): when existing test frames cannot reach the target, a contiguous time
  block of a session's train key frames becomes test (whole blocks, never single frames, so test frames are not
  near-duplicates of the train frames around them); the key frames within live_split_gap_s on both sides become
  'gap'. Moved frames are locked (frame.split_locked = 2, manual) so assign_splits never moves them back, and
  propagation is recomputed: moved frames lose their propagated labels and need human answers.
- release_dataset(): an export locks its frames (split_locked = 1); a dataset that was never zipped or registered
  may be released so its frames can be moved.
"""
from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from core.config import load_config

MANUAL_LOCK = 2


def _auditor(con, cfg):
    from train.live_dataset import LiveAuditor, live_names

    _, base_names, new_classes, names, class_names = live_names(con, cfg)
    return LiveAuditor(con, cfg, names, base_names, new_classes, class_names), new_classes, class_names


def _frames(con, where: str, args=()):
    return con.execute(f"""SELECT id, session, frame_idx, image_path, blur_score, split, roi, captured_at, video,
                                  split_locked FROM frame WHERE source='camera' AND {where}
                           ORDER BY session, captured_at, frame_idx""", args).fetchall()


def object_class(o, class_names) -> str | None:
    """Class an object shows: human label, propagated label, else the suggestion / detection class."""
    for key in ("label_class", "prop_class"):
        try:
            if o[key] is not None:
                return class_names.get(int(o[key]))
        except (IndexError, KeyError):
            pass
    return class_names.get(int(o["class_id"])) if o["class_id"] is not None else None


def test_progress(con: sqlite3.Connection, cfg: dict | None = None, *, refresh: bool = True) -> dict:
    """{"classes": {class: {session: {"clean": n, "pending": n}}}, "summary": {class: {...}}, "blocked": [frame ids]}"""
    from core.live import assign_splits
    from core.propagation import propagate

    cfg = cfg or load_config()
    if refresh:
        assign_splits(con)
        propagate(con, config=cfg)
    auditor, new_classes, class_names = _auditor(con, cfg)
    per = {c: defaultdict(lambda: {"clean": 0, "pending": 0}) for c in new_classes}
    blocked, blockers = [], {}
    for frame in _frames(con, "split='test'"):
        objects, audit = auditor.audit(frame)
        if not audit["reason"]:
            for c, n in audit["new"].items():
                per[c][frame["session"]]["clean"] += n
            continue
        if any(b["kind"] in ("suggestion", "detection", "proposal", "label") for b in audit["blockers"]):
            blocked.append(int(frame["id"]))
            blockers[int(frame["id"])] = [int(b["detection_id"]) for b in audit["blockers"] if b.get("detection_id")]
        for o in objects:
            c = object_class(o, class_names)
            if c in per and o["last_correction"] != "not-a-part":
                per[c][frame["session"]]["pending"] += 1
    target = int(cfg.get("live_test_target", 20))
    min_sessions = int(cfg.get("live_min_sessions", 2))
    summary = {}
    for c in new_classes:
        clean = sum(v["clean"] for v in per[c].values())
        pending = sum(v["pending"] for v in per[c].values())
        sessions = sorted(s for s, v in per[c].items() if v["clean"])
        reachable_sessions = sorted(s for s, v in per[c].items() if v["clean"] + v["pending"])
        summary[c] = {"clean": clean, "pending": pending, "sessions": sessions, "target": target,
                      "ok": clean >= target and len(sessions) >= min_sessions,
                      "reachable": clean + pending >= target and len(reachable_sessions) >= min_sessions,
                      "need_instances": max(0, target - clean - pending),
                      "need_sessions": max(0, min_sessions - len(reachable_sessions))}
    return {"classes": {c: dict(v) for c, v in per.items()}, "summary": summary, "blocked": blocked,
            "blockers": blockers,
            "target": target, "min_sessions": min_sessions}


def _session_presence(con, class_names) -> tuple[dict, dict]:
    """Unlocked train key frames per session, and instances per class per session in train frames."""
    from train.live_dataset import frame_objects

    frames_by_session, presence = defaultdict(list), defaultdict(Counter)
    for f in _frames(con, "COALESCE(split,'train')='train'"):
        objs = [o for o in frame_objects(con, f["id"]) if o["last_correction"] != "not-a-part"]
        shown = Counter(object_class(o, class_names) for o in objs)
        frames_by_session[f["session"]].append((f, shown))
        for c, n in shown.items():
            if c:
                presence[c][f["session"]] += n
    return frames_by_session, presence


def _crops_similarity(con, block_ids: list[int], rest_ids: list[int], cls: str, class_names) -> float | None:
    """Median over the block's instances of the best DINOv2 similarity to the class's instances left in train."""
    import numpy as np

    from train.live_dataset import frame_objects

    def vecs(ids):
        out = []
        for fid in ids:
            for o in frame_objects(con, fid):
                if object_class(o, class_names) == cls and o["vector"] is not None:
                    v = np.frombuffer(o["vector"], np.float32, o["dimension"]).astype(np.float32)
                    out.append(v / max(float(np.linalg.norm(v)), 1e-12))
        return np.stack(out) if out else None

    a, b = vecs(block_ids[:: max(1, len(block_ids) // 20)]), vecs(rest_ids[:: max(1, len(rest_ids) // 60)])
    if a is None or b is None:
        return None
    return float(np.median((a @ b.T).max(axis=1)))


def suggest_block(con: sqlite3.Connection, cls: str, cfg: dict | None = None, *, need: int | None = None,
                  max_frames: int | None = None, exclude_sessions=()) -> dict | None:
    """What to move from train to test so `cls` gets `need` more test instances.

    1. Preferred: a WHOLE session (all its unlocked train key frames) that shows the class, if every class in it
       keeps >= live_min_instances train instances from >= live_min_sessions other sessions. Camera sessions are
       mostly static scenes, so only a whole session gives test frames that are not near-duplicates of train.
    2. Otherwise: the shortest contiguous block of unlocked train key frames holding `need` instances, preferring
       sessions without test instances of the class; `duplicate_similarity` (median best DINOv2 similarity of the
       block's crops to the same class left in train in that session) says how near-duplicate it is.
    None if nothing is movable."""
    cfg = cfg or load_config()
    need = int(need or cfg.get("live_test_target", 20))
    max_frames = int(max_frames or cfg.get("live_test_block_max", 40))
    min_inst, min_sess = int(cfg.get("live_min_instances", 30)), int(cfg.get("live_min_sessions", 2))
    class_names = {int(r["id"]): r["name"] for r in con.execute("SELECT id, name FROM part_class")}
    test_sessions = {r[0] for r in con.execute(
        """SELECT DISTINCT f.session FROM label l JOIN detection d ON d.id=l.detection_id JOIN frame f ON f.id=d.frame_id
           JOIN part_class c ON c.id=l.class_id WHERE f.split='test' AND c.name=? AND l.verified=1""", (cls,))}
    frames_by_session, presence = _session_presence(con, class_names)
    new_classes = {r[0] for r in con.execute("SELECT name FROM part_class WHERE status IN ('LABELLED','LEARNING')")}

    whole = []
    for session, items in frames_by_session.items():
        if session in exclude_sessions or presence[cls].get(session, 0) == 0 or any(f["split_locked"] for f, _ in items):
            continue
        blockers = []
        for c in new_classes:
            if presence[c].get(session, 0) == 0:
                continue
            rest = {s: n for s, n in presence[c].items() if s != session and n}
            if len(rest) < min_sess or sum(rest.values()) < min_inst:
                blockers.append(c)
        if not blockers:
            whole.append({"kind": "session", "session": session, "frame_ids": [int(f["id"]) for f, _ in items],
                          "instances": presence[cls][session], "first_idx": items[0][0]["frame_idx"],
                          "last_idx": items[-1][0]["frame_idx"], "start": items[0][0]["captured_at"],
                          "end": items[-1][0]["captured_at"], "new_session": session not in test_sessions,
                          "duplicate_similarity": None})
    if whole:
        # enough instances first, then a session new to the class's test set, then the smallest session
        return max(whole, key=lambda b: (min(b["instances"], need), b["new_session"], -len(b["frame_ids"])))

    best = None
    for session, items in frames_by_session.items():
        if session in exclude_sessions:
            continue
        runs, run = [], []
        for f, shown in items:                                 # contiguous unlocked runs
            if f["split_locked"]:
                if run:
                    runs.append(run)
                run = []
            else:
                run.append((f, shown.get(cls, 0)))
        if run:
            runs.append(run)
        for run in runs:
            for i in range(len(run)):
                if run[i][1] == 0:
                    continue
                total = 0
                for j in range(i, min(len(run), i + max_frames)):
                    total += run[j][1]
                    if run[j][1] == 0:
                        continue                               # blocks start and end on a frame showing the class
                    score = (min(total, need), session not in test_sessions, -(j - i))
                    if best is None or score > best["score"]:
                        best = {"score": score, "kind": "block", "session": session,
                                "frame_ids": [int(x[0]["id"]) for x in run[i:j + 1]], "instances": total,
                                "first_idx": run[i][0]["frame_idx"], "last_idx": run[j][0]["frame_idx"],
                                "start": run[i][0]["captured_at"], "end": run[j][0]["captured_at"],
                                "new_session": session not in test_sessions}
                    if total >= need:
                        break
    if best:
        best.pop("score")
        ids = set(best["frame_ids"])
        rest = [int(f["id"]) for f, _ in frames_by_session[best["session"]] if int(f["id"]) not in ids]
        best["duplicate_similarity"] = _crops_similarity(con, best["frame_ids"], rest, cls, class_names)
    return best


def move_block_to_test(con: sqlite3.Connection, frame_ids: list[int], cfg: dict | None = None) -> dict:
    """Move a contiguous block of one session's train key frames to test (+ gap band), lock them, re-propagate."""
    from core.live import _seconds
    from core.propagation import propagate

    cfg = cfg or load_config()
    gap_s = float(cfg.get("live_split_gap_s", 3.0))
    rows = con.execute(f"""SELECT id, session, frame_idx, captured_at, split, split_locked FROM frame
                           WHERE id IN ({','.join('?' * len(frame_ids))})""", frame_ids).fetchall()
    sessions = {r["session"] for r in rows}
    if len(sessions) != 1:
        raise ValueError("a block must come from one session")
    session = sessions.pop()
    if any(r["split_locked"] == 1 for r in rows):
        raise ValueError("block contains frames locked by an exported dataset; release that dataset first")
    frames = _frames(con, "session=?", (session,))
    times = {int(f["id"]): _seconds(f["captured_at"], f["frame_idx"]) for f in frames}
    ids = {int(r["id"]) for r in rows}
    order = [int(f["id"]) for f in frames]
    pos = sorted(order.index(i) for i in ids)
    if pos != list(range(pos[0], pos[-1] + 1)):
        raise ValueError("a block must be contiguous in time (whole time block, not single frames)")
    t0, t1 = times[order[pos[0]]], times[order[pos[-1]]]
    con.executemany("UPDATE frame SET split='test', split_locked=? WHERE id=?", [(MANUAL_LOCK, i) for i in ids])
    gap = [int(f["id"]) for f in frames if int(f["id"]) not in ids and not f["split_locked"]
           and (t0 - gap_s <= times[int(f["id"])] < t0 or t1 < times[int(f["id"])] <= t1 + gap_s)]
    con.executemany("UPDATE frame SET split='gap', split_locked=? WHERE id=?", [(MANUAL_LOCK, i) for i in gap])
    con.commit()
    stats = propagate(con, [session], config=cfg)              # moved frames lose their propagated labels
    return {"session": session, "moved": len(ids), "gap": len(gap), "propagation": stats}


def release_dataset(con: sqlite3.Connection, dataset_dir: Path) -> int:
    """Unlock the frames an export locked, when the dataset was never zipped nor registered as a model."""
    dataset_dir = Path(dataset_dir)
    manifest_path = dataset_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("zip") or dataset_dir.with_suffix(".zip").exists():
        raise ValueError(f"{dataset_dir.name} was zipped (it may have been trained on): its frames stay locked")
    for (raw,) in con.execute("SELECT metrics_json FROM model_version"):
        try:
            reg = (json.loads(raw or "{}").get("registration") or {})
        except ValueError:
            continue
        if Path(reg.get("dataset_manifest", "")).resolve() == manifest_path.resolve():
            raise ValueError(f"a registered model was trained on {dataset_dir.name}: its frames stay locked")
    ids = [f["frame_id"] for f in manifest.get("frames", [])] + [t["frame_id"] for t in manifest.get("test", [])] + \
          [b["frame_id"] for b in manifest.get("background", []) if "frame_id" in b] + \
          list((manifest.get("provisional_test") or {}).get("frame_ids", []))
    con.executemany("UPDATE frame SET split_locked=0 WHERE id=? AND split_locked=1", [(i,) for i in ids])
    con.commit()
    manifest["released"] = True
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return len(ids)


# ---------------------------------------------------------------- label conflicts (gate)
CONFLICT_EVENT = "label_conflict_answer"


def propagation_root(con: sqlite3.Connection, detection_id: int) -> int:
    """The detection whose human label a propagated label came from (itself if it has none)."""
    row = con.execute("""SELECT h.detection_id FROM label p JOIN label h ON h.id=p.propagated_from
                         WHERE p.detection_id=? AND p.source='propagated' ORDER BY p.id DESC LIMIT 1""",
                      (int(detection_id),)).fetchone()
    return int(row[0]) if row else int(detection_id)


def reviewed(con: sqlite3.Connection, detection_id: int) -> bool:
    """A real human decision on this object: a relabel / Not a part correction, or a label-conflict answer."""
    did = int(detection_id)
    return bool(con.execute("SELECT 1 FROM correction WHERE detection_id=? AND undone=0 AND kind IN ('relabel','not-a-part')",
                            (did,)).fetchone()
                or con.execute("SELECT 1 FROM events WHERE detection_id=? AND action=?", (did, CONFLICT_EVENT)).fetchone())


def confirmed_model_guess(con: sqlite3.Connection, detection_id: int) -> bool:
    """A human label that only confirmed the model's own class (e.g. "Confirm all" on a v4 detection), never
    corrected or answered as a label conflict: as weak as the model's guess for the gate."""
    row = con.execute("SELECT source FROM detection WHERE id=?", (int(detection_id),)).fetchone()
    return bool(row) and row[0] == "model" and not reviewed(con, detection_id)


def _answered(con: sqlite3.Connection, detection_ids) -> set[int]:
    """Detections whose object (itself or its propagation root) got a real decision since (see reviewed())."""
    return {int(d) for d in detection_ids if reviewed(con, d) or reviewed(con, propagation_root(con, d))}
def pending_label_conflicts(con: sqlite3.Connection, gate_dir: str | Path | None = None) -> list[dict]:
    """Label conflicts of the latest gate run of every model (data/gate/label_conflicts/model_<id>.json: an
    old-class label that the base model exported, where the candidate predicts a new class), merged per object
    (overlapping detection ids), without the objects answered since. Each: session, label, candidates, pending
    detection ids, sheets, models."""
    gate_dir = Path(gate_dir or Path(__file__).resolve().parents[1] / "data/gate")
    merged: list[dict] = []
    for path in sorted((gate_dir / "label_conflicts").glob("model_*.json")):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        for g in data.get("groups", []):
            ids = set(g.get("detection_ids") or [])
            if not ids:
                continue
            hit = next((m for m in merged if m["ids"] & ids), None)
            if hit is None:
                hit = {"ids": set(), "session": g["session"], "label": g["label"], "candidates": set(),
                       "sheets": [], "models": set()}
                merged.append(hit)
            hit["ids"] |= ids
            hit["candidates"].add(g["candidate"])
            hit["sheets"].append(g.get("sheet"))
            hit["models"].add(data.get("model_version"))
    out = []
    for m in merged:
        pending = sorted(m["ids"] - _answered(con, m["ids"]))
        if pending:
            out.append({"session": m["session"], "label": m["label"], "candidates": sorted(m["candidates"]),
                        "detection_ids": pending, "objects": len(m["ids"]), "sheets": [s for s in m["sheets"] if s],
                        "models": sorted(x for x in m["models"] if x is not None)})
    return out


def answer_label_conflict(con: sqlite3.Connection, detection_ids, class_name: str | None,
                          config: dict | None = None) -> int:
    """The user's answer for one conflict group (one physical object): class_name, or None = "Not a part".
    Answers one representative key frame of a provisional-test ('ptest') session and propagates it along its
    track (one prototype, not one per near-duplicate frame); frames of the human test split ('test') get no
    propagated labels, so each of them is answered directly. Returns the number of detections answered."""
    from core import live
    from core.corrections import confirm_detection
    from core.events import log_event
    from core.propagation import propagate

    config = config or load_config()
    con.row_factory = sqlite3.Row
    ids = [int(i) for i in detection_ids]
    marks = ",".join("?" * len(ids)) or "NULL"
    rows = con.execute(f"""SELECT d.id, d.class_id, d.source, f.split, f.session FROM detection d
                           JOIN frame f ON f.id=d.frame_id WHERE d.id IN ({marks}) ORDER BY f.frame_idx""", ids).fetchall()
    done = _answered(con, ids)
    pending = [r for r in rows if int(r["id"]) not in done]
    if not pending:
        return 0
    # answer the object where its label came from: the human label most members were propagated from, else
    # one provisional-test key frame (propagation carries it along the track)
    roots = Counter(propagation_root(con, r["id"]) for r in pending)
    root = next((d for d, _ in roots.most_common() if d != 0), None)
    by_id = {int(r["id"]): r for r in pending}
    if root is not None and root not in by_id:
        extra = con.execute("""SELECT d.id, d.class_id, d.source, f.split, f.session FROM detection d
                               JOIN frame f ON f.id=d.frame_id WHERE d.id=?""", (root,)).fetchone()
        if extra is not None and extra["session"] in {r["session"] for r in pending}:
            by_id[root] = extra
    rep = by_id.get(root) if root is not None and roots[root] > 1 else None
    rep = rep or next((r for r in pending if r["split"] == "ptest"), pending[0])
    targets = [rep] + [r for r in pending if r["split"] == "test" and r["id"] != rep["id"]]
    class_id = live.class_id_for(con, class_name) if class_name else None
    for r in targets:
        did = int(r["id"])
        if class_id is None:
            if r["class_id"] is not None and r["source"] == "model":
                live.suppress_detection(con, did, config=config)
            else:
                live.not_a_part_proposal(con, did, config=config)
        elif r["class_id"] == class_id:
            confirm_detection(con, did, class_id, config=config)
        else:
            live.relabel(con, did, class_id=class_id, config=config)
        log_event(con, CONFLICT_EVENT, detection_id=did, class_id=class_id, n_items=1)
    propagate(con, sorted({r["session"] for r in rows if r["session"]}), config)
    return len(targets)
