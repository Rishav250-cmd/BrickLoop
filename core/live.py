"""Live camera bookkeeping and user actions shared by the camera worker, the dashboard and tests.

A camera session is stored like a video: frame.video = "camera-<session>", frame.source = 'camera'.
All user answers go through core/corrections.py / core/actions.py (audit trail + click counter);
this module adds what is specific to the live camera:

- suppression of model false positives ("Not a part" on a MODEL detection): its embedding goes into the
  `suppression` table; the worker hides later detections of any class that are >= live_suppress_similarity
  similar, and the frame is flagged as a hard negative (background) for the next retrain
- relabelling to a new name (creates a LABELLED class)
- a missed part with a FastSAM box-prompt mask whose embedding becomes a prototype immediately
- ~20% of verified frames per class are marked split='test' (never trained on)
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import cv2
import numpy as np

from core.config import CONFIG_PATH, PROJECT_ROOT, load_config
from core.corrections import (_embedding, _recount, confirm_detection, correct_detection, mark_missed,
                              undo_last_correction)
from core.events import log_event
from core.prototypes import PrototypeMemory

CAMERA_PREFIX = "camera-"


def camera_video(session: str) -> str:
    return f"{CAMERA_PREFIX}{session}"


# ---------------------------------------------------------------- classes
def class_id_for(connection: sqlite3.Connection, name: str, *, create_status: str = "LABELLED") -> int:
    """Existing class id by name, or a new class (LABELLED by default) for a new name."""
    from core.db import canonical_class_name

    name = canonical_class_name(name, [r[0] for r in connection.execute("SELECT name FROM part_class")])
    if not name:
        raise ValueError("Enter a class name")
    row = connection.execute("SELECT id FROM part_class WHERE name=?", (name,)).fetchone()
    if row:
        return int(row["id"])
    cursor = connection.execute("INSERT INTO part_class(name, colour, status) VALUES (?, 'unknown', ?)",
                                (name, create_status))
    connection.commit()
    return int(cursor.lastrowid)


def ensure_model_classes(connection: sqlite3.Connection, names) -> dict[str, int]:
    """part_class ids for every class the deployed model knows (missing ones are added as AUTO)."""
    from core.db import KNOWN_CLASSES

    for name in names:
        colour = KNOWN_CLASSES.get(name, "blue" if name == load_config().get("hidden_class") else "unknown")
        connection.execute("INSERT OR IGNORE INTO part_class(name, colour, status) VALUES (?, ?, 'AUTO')",
                           (name, colour))
    connection.commit()
    return {row["name"]: int(row["id"]) for row in connection.execute("SELECT id, name FROM part_class")}


# ---------------------------------------------------------------- suppression
def load_suppression(connection: sqlite3.Connection, source_key: str | None = None) -> np.ndarray:
    """Active suppression vectors: every user "Not a part", plus the learned background of this source."""
    rows = connection.execute(
        """SELECT dimension, vector FROM suppression
           WHERE active=1 AND (reason='user' OR source_key IS ?) ORDER BY id""", (source_key,)).fetchall()
    vectors = [np.frombuffer(r["vector"], dtype=np.float32, count=r["dimension"]) for r in rows]
    if not vectors:
        return np.empty((0, 384), dtype=np.float32)
    matrix = np.stack(vectors).astype(np.float32)
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


def suppression_version(connection: sqlite3.Connection) -> tuple[int, int]:
    row = connection.execute("SELECT COUNT(*), COALESCE(MAX(id), 0) FROM suppression WHERE active=1").fetchone()
    return int(row[0]), int(row[1])


def add_background_suppression(connection: sqlite3.Connection, source_key: str, vectors, class_ids, bboxes) -> int:
    """Model detections seen on the empty scene (Learn background) join the suppression list for this source."""
    n = 0
    for vector, class_id, bbox in zip(vectors, class_ids, bboxes):
        vec = np.asarray(vector, dtype=np.float32).reshape(-1)
        connection.execute(
            """INSERT INTO suppression(class_id, bbox, dimension, vector, reason, source_key)
               VALUES (?, ?, ?, ?, 'background', ?)""", (class_id, json.dumps(list(map(float, bbox))), vec.size,
                                                          vec.tobytes(), source_key))
        n += 1
    connection.commit()
    return n



def suppressed_mask(vectors: np.ndarray, suppression: np.ndarray, threshold: float) -> np.ndarray:
    """True for each embedding whose cosine similarity to any suppression vector is >= threshold."""
    if not len(vectors) or not len(suppression):
        return np.zeros(len(vectors), dtype=bool)
    vectors = np.asarray(vectors, dtype=np.float32)
    vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    return (vectors @ suppression.T).max(axis=1) >= threshold


def suppress_detection(connection: sqlite3.Connection, detection_id: int, *, user: str = "demo",
                       config: dict | None = None) -> dict:
    """"Not a part" on a MODEL detection: audited correction + suppression list + hard-negative frame."""
    config = config or load_config()
    row = connection.execute("SELECT frame_id, class_id, bbox FROM detection WHERE id=?", (detection_id,)).fetchone()
    if row is None:
        raise ValueError(f"Detection {detection_id} does not exist")
    vector = _embedding(connection, detection_id)
    correct_detection(connection, detection_id, kind="not-a-part", user=user, config=config)
    suppression_id = None
    if vector is not None:
        cursor = connection.execute(
            """INSERT INTO suppression(detection_id, class_id, frame_id, bbox, dimension, vector)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (detection_id, row["class_id"], row["frame_id"], row["bbox"], vector.size, vector.tobytes()))
        suppression_id = int(cursor.lastrowid)
    connection.execute("UPDATE frame SET hard_negative=1 WHERE id=?", (row["frame_id"],))
    connection.commit()
    return {"suppression_id": suppression_id, "old_class": row["class_id"], "hard_negative_frame": row["frame_id"]}


def undo_last(connection: sqlite3.Connection, *, user: str = "demo", config: dict | None = None) -> bool:
    """Undo the last correction; an undone "Not a part" also lifts its suppression and hard-negative flag."""
    row = connection.execute("SELECT detection_id, kind FROM correction WHERE undone=0 ORDER BY id DESC LIMIT 1").fetchone()
    if not undo_last_correction(connection, user=user, config=config):
        return False
    if row["kind"] == "not-a-part" and row["detection_id"] is not None:
        frames = [r["frame_id"] for r in connection.execute(
            "SELECT frame_id FROM suppression WHERE detection_id=? AND active=1", (row["detection_id"],))]
        connection.execute("UPDATE suppression SET active=0 WHERE detection_id=?", (row["detection_id"],))
        for frame_id in frames:
            connection.execute("""UPDATE frame SET hard_negative=0 WHERE id=? AND NOT EXISTS
                                  (SELECT 1 FROM suppression WHERE frame_id=? AND active=1)""", (frame_id, frame_id))
        connection.commit()
    return True


# ---------------------------------------------------------------- proposals / relabel / missed
def not_a_part_proposal(connection: sqlite3.Connection, detection_id: int, *, user: str = "demo",
                        config: dict | None = None) -> dict:
    """"Not a part" on a proposal or suggestion: audited correction, and its novelty feature is ignored."""
    config = config or load_config()
    from core.novelty import NoveltyDetector

    row = connection.execute(
        """SELECT d.bbox, d.polygon, f.image_path FROM detection d JOIN frame f ON f.id=d.frame_id
           WHERE d.id=?""", (detection_id,)).fetchone()
    vector = _embedding(connection, detection_id)
    result = correct_detection(connection, detection_id, kind="not-a-part", user=user, config=config)
    image = cv2.imread(row["image_path"]) if row else None
    if vector is not None and image is not None:
        proposal = {"bbox": json.loads(row["bbox"]), "polygon": json.loads(row["polygon"] or "null")}
        feature = NoveltyDetector._combined_feature(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), proposal, vector)
        memory = PrototypeMemory.load(config["prototypes_dir"])
        memory.add_ignore(feature)  # same 512-d feature the novelty filter compares against
        memory.save(config["prototypes_dir"])
    return result


def relabel(connection: sqlite3.Connection, detection_id: int, *, class_id: int | None = None,
            new_name: str | None = None, user: str = "demo", config: dict | None = None) -> dict:
    """Relabel to an existing class or a new name; unlabelled proposals are confirmed into the class."""
    config = config or load_config()
    if class_id is None:
        class_id = class_id_for(connection, new_name or "")
    current = connection.execute("SELECT class_id FROM detection WHERE id=?", (detection_id,)).fetchone()
    if current is not None and current["class_id"] is None:
        return confirm_detection(connection, detection_id, class_id, user=user, config=config)
    return correct_detection(connection, detection_id, kind="relabel", class_id=int(class_id), user=user, config=config)


def similar_in_video(connection: sqlite3.Connection, detection_id: int, old_class: int | None, video: str, *,
                     threshold: float = 0.85, limit: int = 50) -> list[int]:
    """Unverified detections in the same session with the detection's OLD class that look like it."""
    vector = _embedding(connection, detection_id)
    if vector is None:
        return []
    rows = connection.execute(
        """SELECT d.id, e.dimension, e.vector FROM detection d JOIN detection_embedding e ON e.detection_id=d.id
           JOIN frame f ON f.id=d.frame_id
           WHERE f.video=? AND d.id<>? AND d.deleted=0 AND d.class_id IS ?
             AND NOT EXISTS (SELECT 1 FROM label l WHERE l.detection_id=d.id AND l.verified=1)""",
        (video, detection_id, old_class)).fetchall()
    vector = vector / max(float(np.linalg.norm(vector)), 1e-12)
    scored = []
    for row in rows:
        other = np.frombuffer(row["vector"], dtype=np.float32, count=row["dimension"])
        if other.size == vector.size:
            sim = float(np.dot(vector, other) / max(float(np.linalg.norm(other)), 1e-12))
            if sim >= threshold:
                scored.append((sim, int(row["id"])))
    return [did for _, did in sorted(scored, reverse=True)[:limit]]


def fastsam_box_polygon(fastsam, image_bgr: np.ndarray, bbox, device: str = "cpu") -> list | None:
    """Mask polygon for a user box using a FastSAM box prompt (largest contour), or None."""
    try:
        result = fastsam(image_bgr, bboxes=[list(map(float, bbox))], device=device, retina_masks=True,
                         imgsz=1024, conf=0.25, iou=0.9, verbose=False)[0]
    except Exception:  # noqa: BLE001 - fall back to a box label
        return None
    if result.masks is None or not len(result.masks.xy):
        return None
    polygon = max(result.masks.xy, key=lambda p: cv2.contourArea(np.asarray(p, dtype=np.float32)) if len(p) >= 3 else 0)
    return np.asarray(polygon, dtype=float).tolist() if len(polygon) >= 3 else None


def mark_missed_live(connection: sqlite3.Connection, video: str, frame_idx: int, bbox, class_id: int, *,
                     fastsam=None, embedder=None, device: str = "cpu", user: str = "demo",
                     config: dict | None = None) -> dict:
    """Missed part on a camera key frame: mask from FastSAM (box prompt), embedding -> prototype, verified label."""
    config = config or load_config()
    frame = connection.execute("SELECT image_path FROM frame WHERE video=? AND frame_idx=?", (video, frame_idx)).fetchone()
    if frame is None:
        raise ValueError("Frame does not exist")
    image = cv2.imread(frame["image_path"])
    polygon = fastsam_box_polygon(fastsam, image, bbox, device) if (fastsam is not None and image is not None) else None
    embedding = None
    if embedder is not None and image is not None:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        embedding = embedder.embed_crops(rgb, [list(map(float, bbox))], [polygon] if polygon else None)[0]
    result = mark_missed(connection, video, frame_idx, bbox, class_id, user=user, config=config,
                         polygon=polygon, embedding=embedding)
    result["polygon"] = polygon is not None
    return result


def confirm_all(connection: sqlite3.Connection, items: list[tuple[int, int]], *, user: str = "demo",
                config: dict | None = None) -> int:
    """Confirm (detection_id, class_id) pairs as one click."""
    config = config or load_config()
    for detection_id, class_id in items:
        confirm_detection(connection, detection_id, class_id, user=user, config=config, log=False)
    if items:
        log_event(connection, "confirm_all", class_id=items[0][1], n_items=len(items))
    return len(items)


def answer_pending_frame(connection: sqlite3.Connection, blockers: list[dict], action: str, *, user: str = "demo",
                         config: dict | None = None) -> dict:
    """One click on a frame rejected by the clean-frame rule (train/live_dataset.pending_frames).

    action 'confirm': every unconfirmed suggestion / unverified detection in the frame is confirmed as its class.
    action 'not_a_part': every open proposal is background: a proposal of a novelty cluster ignores the whole
    cluster (its answer then applies to all past and future frames), any other proposal gets "Not a part".
    """
    from core.actions import ignore_cluster

    config = config or load_config()
    done = {"confirmed": 0, "clusters_ignored": [], "not_a_part": 0}
    if action == "confirm":
        items = [(int(b["detection_id"]), int(b["class_id"])) for b in blockers
                 if b["kind"] in ("suggestion", "detection") and b.get("class_id") is not None]
        done["confirmed"] = confirm_all(connection, items, user=user, config=config)
    elif action == "not_a_part":
        for b in blockers:
            if b["kind"] != "proposal":
                continue
            cid = b.get("cluster_id")
            if cid is not None:
                if cid in done["clusters_ignored"]:
                    continue
                row = connection.execute("SELECT status FROM novel_cluster WHERE id=?", (cid,)).fetchone()
                if row is not None and row["status"] not in ("ignored", "labelled"):
                    ignore_cluster(connection, int(cid), b.get("video") or "", config=config)
                    done["clusters_ignored"].append(cid)
                    continue
            not_a_part_proposal(connection, int(b["detection_id"]), user=user, config=config)
            done["not_a_part"] += 1
    else:
        raise ValueError(f"unknown action {action}")
    from core.propagation import propagate
    done["propagation"] = propagate(connection, config=config)   # the answers travel along their tracks
    return done


# ---------------------------------------------------------------- retrain bookkeeping
def _seconds(value, fallback: float) -> float:
    from datetime import datetime as _dt
    try:
        return _dt.fromisoformat(value).timestamp()
    except (TypeError, ValueError):
        return float(fallback)


def assign_splits(connection: sqlite3.Connection, test_fraction: float | None = None,
                  gap_s: float | None = None) -> dict[str, int]:
    """Time-block train/test split of camera frames, per session.

    For every class with verified labels in a session, the last test_fraction of the key frames it appears
    in (at least 1 frame once it has >= 3) form one contiguous test block. Frames inside any test block are
    'test'; frames within gap_s seconds of a block are 'gap' (neither trained nor tested: neighbouring key
    frames are near-duplicates); all other frames are 'train'. Frames locked by an exported dataset keep
    their split. Also fills label.session for camera labels.
    """
    cfg = load_config()
    test_fraction = float(cfg.get("live_test_fraction", 0.2) if test_fraction is None else test_fraction)
    gap_s = float(cfg.get("live_split_gap_s", 3.0) if gap_s is None else gap_s)
    connection.execute(
        """UPDATE label SET session=(SELECT f.session FROM detection d JOIN frame f ON f.id=d.frame_id
                                     WHERE d.id=label.detection_id)
           WHERE session IS NULL AND EXISTS (SELECT 1 FROM detection d JOIN frame f ON f.id=d.frame_id
                                             WHERE d.id=label.detection_id AND f.source='camera')""")
    counts = {"train": 0, "test": 0, "gap": 0}
    sessions = [r[0] for r in connection.execute(
        "SELECT DISTINCT session FROM frame WHERE source='camera' AND session IS NOT NULL")]
    for session in sessions:
        frames = connection.execute(
            "SELECT id, frame_idx, captured_at, split, split_locked FROM frame WHERE source='camera' AND session=?",
            (session,)).fetchall()
        times = {r["id"]: _seconds(r["captured_at"], r["frame_idx"]) for r in frames}
        labelled = connection.execute(
            """SELECT DISTINCT l.class_id, f.id AS frame_id FROM label l JOIN detection d ON d.id=l.detection_id
               JOIN frame f ON f.id=d.frame_id WHERE l.verified=1 AND f.source='camera' AND f.session=?""",
            (session,)).fetchall()
        by_class: dict[int, list[int]] = {}
        for row in labelled:
            by_class.setdefault(int(row["class_id"]), []).append(int(row["frame_id"]))
        blocks = []
        for frame_ids in by_class.values():
            ordered = sorted(frame_ids, key=lambda fid: times[fid])
            n = len(ordered)
            k = max(1, round(test_fraction * n)) if n >= 3 else 0
            if k:
                blocks.append((times[ordered[n - k]], times[ordered[-1]]))
        for row in frames:
            if row["split_locked"]:
                counts[row["split"] or "train"] = counts.get(row["split"] or "train", 0) + 1
                continue
            t = times[row["id"]]
            split = "train"
            if any(a <= t <= b for a, b in blocks):
                split = "test"
            elif any(a - gap_s <= t < a or b < t <= b + gap_s for a, b in blocks):
                split = "gap"
            if split != row["split"]:
                connection.execute("UPDATE frame SET split=? WHERE id=?", (split, row["id"]))
            counts[split] += 1
    connection.commit()
    return counts


def class_session_counts(connection: sqlite3.Connection, statuses=("LABELLED", "LEARNING")) -> dict:
    """{class name: {session: {"verified", "train", "test", "gap"}}} of verified camera labels."""
    marks = ",".join("?" * len(statuses))
    rows = connection.execute(
        f"""SELECT c.name, f.session, COALESCE(f.split, 'train') AS split, COUNT(*) AS n FROM label l
            JOIN part_class c ON c.id=l.class_id JOIN detection d ON d.id=l.detection_id JOIN frame f ON f.id=d.frame_id
            WHERE l.verified=1 AND f.source='camera' AND c.status IN ({marks})
            GROUP BY c.name, f.session, split""", tuple(statuses)).fetchall()
    out: dict = {}
    for row in rows:
        entry = out.setdefault(row["name"], {}).setdefault(row["session"], {"verified": 0, "train": 0, "test": 0, "gap": 0})
        entry[row["split"]] = entry.get(row["split"], 0) + int(row["n"])
        entry["verified"] += int(row["n"])
    return out


def check_live_data_rule(per_session_train: dict[str, int], min_instances: int | None = None,
                         min_sessions: int | None = None) -> dict:
    """Section-17 data rule for a live class: >= 30 verified TRAIN instances from >= 2 sessions."""
    cfg = load_config()
    min_instances = int(cfg.get("live_min_instances", 30) if min_instances is None else min_instances)
    min_sessions = int(cfg.get("live_min_sessions", 2) if min_sessions is None else min_sessions)
    total = sum(per_session_train.values())
    sessions = sorted(s for s, n in per_session_train.items() if n > 0)
    missing = []
    if total < min_instances:
        missing.append(f"{min_instances - total} more train instances ({total}/{min_instances})")
    if len(sessions) < min_sessions:
        missing.append(f"labels from {min_sessions - len(sessions)} more session(s) ({len(sessions)}/{min_sessions})")
    return {"passed": not missing, "missing": missing, "reasons": missing, "instances": total,
            "sessions": sessions, "per_session": dict(per_session_train)}


def recount_all(connection: sqlite3.Connection, config: dict | None = None) -> None:
    config = config or load_config()
    for row in connection.execute("SELECT id FROM part_class").fetchall():
        _recount(connection, int(row["id"]), config)
    connection.commit()


def fastsam_weights() -> str:
    local = PROJECT_ROOT / "FastSAM-s.pt"
    return str(local) if local.exists() else "FastSAM-s.pt"


def read_json(path: str | Path) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


# ---------------------------------------------------------------- work area (ROI) per camera source
def source_key(source: str) -> str:
    """Stable key for a camera source: webcam index / URL as typed, files relative to the project."""
    text = str(source).strip()
    if text.isdigit() or "://" in text:
        return text
    path = Path(text).expanduser()
    path = (path if path.is_absolute() else PROJECT_ROOT / path).resolve()
    return str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path)


def source_slug(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", key).strip("_")[-80:] or "source"


def get_roi(key: str, config: dict | None = None) -> list[float] | None:
    """Normalised [x1, y1, x2, y2] (0..1) work area of a source from config live_roi, or None."""
    config = config if config is not None else load_config()
    roi = (config.get("live_roi") or {}).get(key)
    return [float(v) for v in roi] if roi else None


def set_roi(key: str, roi: list[float] | None, config_path: str | Path = CONFIG_PATH) -> dict:
    """Save (or with None clear) a source's work area in the single-line `live_roi:` entry of config.yaml."""
    import yaml

    path = Path(config_path)
    text = path.read_text(encoding="utf-8")
    current = (yaml.safe_load(text) or {}).get("live_roi") or {}
    if roi is None:
        current.pop(key, None)
    else:
        x1, y1, x2, y2 = (min(1.0, max(0.0, float(v))) for v in roi)
        if x2 - x1 < 0.02 or y2 - y1 < 0.02:
            raise ValueError("Work area is too small")
        current[key] = [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]
    line = "live_roi: " + json.dumps(current)
    if re.search(r"^live_roi:.*$", text, flags=re.M):
        text = re.sub(r"^live_roi:.*$", line, text, count=1, flags=re.M)
    else:
        text = text.rstrip("\n") + "\n# Live camera work area per source, normalised [x1, y1, x2, y2] (set in the dashboard)\n" + line + "\n"
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    import os
    os.replace(tmp, path)
    return current


def roi_pixels(roi: list[float] | None, width: int, height: int) -> list[float] | None:
    if not roi:
        return None
    return [roi[0] * width, roi[1] * height, roi[2] * width, roi[3] * height]


def inside_fraction(bbox, roi_px) -> float:
    x1, y1, x2, y2 = map(float, bbox)
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if area <= 0:
        return 0.0
    iw = max(0.0, min(x2, roi_px[2]) - max(x1, roi_px[0]))
    ih = max(0.0, min(y2, roi_px[3]) - max(y1, roi_px[1]))
    return iw * ih / area


def centre_inside(bbox, roi_px) -> bool:
    cx, cy = (float(bbox[0]) + float(bbox[2])) / 2, (float(bbox[1]) + float(bbox[3])) / 2
    return roi_px[0] <= cx <= roi_px[2] and roi_px[1] <= cy <= roi_px[3]


def in_roi(bbox, roi_px, min_fraction: float = 0.7) -> bool:
    """Work-area rule for proposals: centre inside and >= min_fraction of the box inside."""
    return roi_px is None or (centre_inside(bbox, roi_px) and inside_fraction(bbox, roi_px) >= min_fraction)


# ---------------------------------------------------------------- learned background per source
class BackgroundStore:
    """Novelty features (512-d, as compared by the novelty filter) of objects on the empty scene.

    Separate from the user's "Not a part" answers (prototype ignore memory); one file per source."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.path = self.directory / "background.npz"
        self.features = np.empty((0, 512), dtype=np.float32)
        self.mtime = None
        self.reload()

    def reload(self) -> bool:
        mtime = self.path.stat().st_mtime if self.path.exists() else None
        if mtime == self.mtime:
            return False
        self.mtime = mtime
        if mtime is None:
            self.features = np.empty((0, 512), dtype=np.float32)
            return True
        try:
            with np.load(self.path, allow_pickle=False) as data:
                self.features = np.asarray(data["features"], dtype=np.float32)
        except (OSError, ValueError, KeyError):
            self.mtime = None  # half-written; retry next time
        return True

    def __len__(self) -> int:
        return len(self.features)

    def add(self, features) -> None:
        features = np.asarray(features, dtype=np.float32).reshape(-1, 512)
        features = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
        self.features = np.concatenate((self.features, features), axis=0)

    def save(self) -> None:
        import os

        self.directory.mkdir(parents=True, exist_ok=True)
        tmp = self.directory / f".background.{os.getpid()}.tmp.npz"
        np.savez_compressed(tmp, features=self.features)
        os.replace(tmp, self.path)
        self.mtime = self.path.stat().st_mtime

    def max_similarity(self, feature) -> float:
        if not len(self.features):
            return 0.0
        vector = np.asarray(feature, dtype=np.float32).reshape(-1)
        vector = vector / max(float(np.linalg.norm(vector)), 1e-12)
        return float(np.max(self.features @ vector))


def background_dir(out_dir: str | Path, key: str) -> Path:
    return Path(out_dir) / "background" / source_slug(key)


def request_learn_background(out_dir: str | Path, key: str, keyframes: int = 8) -> None:
    import time as _time

    requests = Path(out_dir) / "requests"
    requests.mkdir(parents=True, exist_ok=True)
    (requests / "learn_background.json").write_text(json.dumps({"source_key": key, "keyframes": int(keyframes),
                                                                "time": _time.time()}))


def reset_background(connection: sqlite3.Connection, out_dir: str | Path, key: str) -> dict:
    """Forget the learned background of a source (store file + its background suppression rows)."""
    store = background_dir(out_dir, key) / "background.npz"
    n_features = 0
    if store.exists():
        with np.load(store, allow_pickle=False) as data:
            n_features = len(data["features"])
        store.unlink()
    cursor = connection.execute(
        "UPDATE suppression SET active=0 WHERE reason='background' AND source_key=? AND active=1", (key,))
    connection.commit()
    return {"features": n_features, "detections": cursor.rowcount}


# ---------------------------------------------------------------- live proposal gate (work area, background, shape)
class ProposalGate:
    """Extra live-camera filter plugged into NoveltyDetector.proposal_gate.

    geometry (before DINOv2, no embedding cost):
      roi    centre outside the work area or < roi_fraction of the box inside
      shape  touching the work-area (or frame) border, thin (rotated min side < min_side px),
             low solidity (mask area / convex hull < min_solidity)
    feature (after DINOv2):
      background  >= background_similarity to the learned empty scene of this source
      shape       very long (rotated aspect > max_aspect) unless it matches a known class prototype
    """

    def __init__(self, *, roi=None, background: BackgroundStore | None = None, prototypes_fn=None,
                 min_side: float = 12, max_aspect: float = 8, min_solidity: float = 0.5, border_px: float = 3,
                 roi_fraction: float = 0.7, background_similarity: float = 0.65, long_match: float = 0.65,
                 background_min_dino: float | None = None, background_min_hsv: float | None = None,
                 grey_min_dino: float = 0.85):
        """background_min_dino / _hsv (live): a proposal is background only when BOTH its DINOv2 part and its
        colour histogram match one learned background object; else the combined similarity
        (background_similarity) decides (replay / tests)."""
        self.background_min_dino, self.background_min_hsv = background_min_dino, background_min_hsv
        self.grey_min_dino = grey_min_dino
        self.roi = roi
        self.background = background
        self.prototypes_fn = prototypes_fn
        self.min_side, self.max_aspect, self.min_solidity = min_side, max_aspect, min_solidity
        self.border_px, self.roi_fraction = border_px, roi_fraction
        self.background_similarity, self.long_match = background_similarity, long_match

    @staticmethod
    def shape_metrics(proposal: dict) -> tuple[float, float, float]:
        """(rotated min side px, rotated aspect, solidity) of a proposal mask (box if no polygon)."""
        polygon = proposal.get("polygon")
        if polygon is not None and len(polygon) >= 3:
            pts = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
            (_, _), (w, h), _ = cv2.minAreaRect(pts)
            hull = float(cv2.contourArea(cv2.convexHull(pts)))
            solidity = abs(float(cv2.contourArea(pts))) / hull if hull > 0 else 0.0
        else:
            x1, y1, x2, y2 = map(float, proposal["bbox"])
            w, h, solidity = x2 - x1, y2 - y1, 1.0
        short, long_ = min(w, h), max(w, h)
        return short, long_ / max(short, 1e-6), solidity

    def geometry(self, proposals: list[dict], image_shape) -> tuple[list[dict], dict[str, int]]:
        height, width = image_shape[:2]
        roi_px = roi_pixels(self.roi, width, height)
        area = roi_px or [0, 0, width, height]
        kept, dropped = [], {"roi": 0, "shape": 0}
        for proposal in proposals:
            x1, y1, x2, y2 = map(float, proposal["bbox"])
            if roi_px is not None and not in_roi(proposal["bbox"], roi_px, self.roi_fraction):
                dropped["roi"] += 1
                proposal["_gate"] = ("roi", {"inside": inside_fraction(proposal["bbox"], roi_px),
                                             "min_inside": self.roi_fraction})
                continue
            touches = (x1 <= area[0] + self.border_px or y1 <= area[1] + self.border_px
                       or x2 >= area[2] - self.border_px or y2 >= area[3] - self.border_px)
            short, aspect, solidity = self.shape_metrics(proposal)
            if touches or short < self.min_side or solidity < self.min_solidity:
                dropped["shape"] += 1
                why = "touches work-area border" if touches else ("thin" if short < self.min_side else "low solidity")
                proposal["_gate"] = ("shape", {"why": why, "min_side": short, "solidity": solidity})
                continue
            proposal["long"] = aspect > self.max_aspect
            kept.append(proposal)
        return kept, {k: v for k, v in dropped.items() if v}

    def feature(self, proposal: dict) -> str | None:
        """Reason to drop after embedding (None = keep); numbers in proposal["_gate_feature"]."""
        if self.background is not None and len(self.background):
            if self.background_min_dino is not None:
                from core.novelty import colour_match, split_similarity

                dino, hsv, combined = split_similarity(self.background.features, proposal["cluster_embedding"])
                ok = colour_match(dino, hsv, proposal["cluster_embedding"], self.background.features,
                                  self.background_min_dino, self.background_min_hsv or 0.0,
                                  grey_min_dino=self.grey_min_dino)
                best = int(np.argmax(np.where(ok, combined, -1.0))) if ok.any() else int(np.argmax(dino))
                proposal["_gate_feature"] = {"dino": float(dino[best]), "hsv": float(hsv[best])}
                if ok.any():
                    return "background"
            else:
                similarity = self.background.max_similarity(proposal["cluster_embedding"])
                proposal["_gate_feature"] = {"similarity": similarity}
                if similarity >= self.background_similarity:
                    return "background"
        if proposal.get("long"):
            prototypes = self.prototypes_fn() if self.prototypes_fn else None
            similarity = prototypes.query(proposal["embedding"], k=5)[1] if prototypes is not None else 0.0
            if similarity < self.long_match:
                proposal["_gate_feature"] = {"why": "very long", "best_class_sim": similarity}
                return "shape"
        return None


# ---------------------------------------------------------------- "Why not detected?" (Freeze frame)
FATE_EXPLANATION = {
    "size": "proposal too small or too large (largest = live_max_area_frac of the work area)",
    "aspect": "proposal aspect ratio out of range",
    "solidity": "proposal mask too ragged (solidity)",
    "duplicate": "duplicate of another proposal (kept the other one)",
    "frame border": "touches the frame border",
    "work area": "outside the work area",
    "roi": "outside the work area",
    "shape": "shape filter (thin / ragged / touching the work-area border / very long)",
    "background": "matches the learned empty scene (DINOv2 AND colour; grey objects: DINOv2 >= 0.85)",
    "known part": "inside a model detection of a known class",
    "known part (overlap)": "overlaps a model detection of a known class",
    "not a part": "matches an answered “Not a part” object (DINOv2 AND colour; grey objects: DINOv2 only)",
    "known (novelty threshold)": "looks like a known class prototype (above the novelty threshold), but not enough "
                                 "for a suggestion",
    "suggestion": "kept: suggested as a known / taught class",
    "novel: surfaced": "kept: new part, its cluster is surfaced (“New part found”)",
    "novel: cluster not surfaced yet": "kept: new part, its cluster needs more sightings (3 within 4 s)",
}


def _box_iou(a, b) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _covered(inner, outer) -> float:
    """Share of `inner`'s area inside `outer`."""
    iw = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    ih = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return iw * ih / max((inner[2] - inner[0]) * (inner[3] - inner[1]), 1e-9)


def explain_region(keyframe: dict, box, min_iou: float = 0.2) -> dict:
    """Which stage of the key-frame analysis dropped (or kept) the object the user boxed.

    Looks at keyframe["fates"] (every FastSAM / blob proposal with its stage) and keyframe["objects"] (model
    detections). Returns {"verdict", "stage", "fate", "iou", "model", "others"}: the best-overlapping proposal's
    fate, model detections on the box, and the other proposals overlapping it."""
    box = [float(v) for v in box]
    scored = []
    for fate in keyframe.get("fates") or []:
        iou = _box_iou(box, fate["bbox"])
        inside = _covered(fate["bbox"], box)
        if iou >= min_iou or inside >= 0.8:
            scored.append((iou, inside, fate))
    # a "duplicate" was dropped in favour of an overlapping proposal: that one's fate is the informative one
    scored.sort(key=lambda item: (item[2]["stage"] == "duplicate", -item[0], -item[1]))
    model = [o for o in keyframe.get("objects") or [] if o.get("kind") == "model"
             and (_box_iou(box, o["bbox"]) >= 0.3 or _covered(o["bbox"], box) >= 0.8)]
    result = {"fate": None, "stage": None, "iou": 0.0, "model": model,
              "others": [f for _, _, f in scored[1:6]]}
    if scored:
        iou, _, fate = scored[0]
        stage = fate["stage"]
        result.update(fate=fate, stage=stage, iou=round(iou, 2),
                      verdict=f"{stage}: {FATE_EXPLANATION.get(stage, stage)}")
    elif keyframe.get("skip_reason"):
        result.update(stage="skipped", verdict=f"key frame skipped ({keyframe['skip_reason']}): no proposals")
    else:
        result.update(stage="no proposal", verdict="no proposal: FastSAM and the colour blobs found no object here "
                                                   "(try a plainer background or more contrast)")
    if model:
        names = ", ".join(f"{o.get('class_name')} {o.get('confidence', 0):.2f}"
                          + (" (hidden: Not a part)" if o.get("suppressed") else "") for o in model)
        result["verdict"] += f" · the model detects it as {names}"
    return result
