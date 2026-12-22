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
import sqlite3
from pathlib import Path

import cv2
import numpy as np

from core.config import PROJECT_ROOT, load_config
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
    name = name.strip()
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
def load_suppression(connection: sqlite3.Connection) -> np.ndarray:
    rows = connection.execute("SELECT dimension, vector FROM suppression WHERE active=1 ORDER BY id").fetchall()
    vectors = [np.frombuffer(r["vector"], dtype=np.float32, count=r["dimension"]) for r in rows]
    if not vectors:
        return np.empty((0, 384), dtype=np.float32)
    matrix = np.stack(vectors).astype(np.float32)
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


def suppression_version(connection: sqlite3.Connection) -> tuple[int, int]:
    row = connection.execute("SELECT COUNT(*), COALESCE(MAX(id), 0) FROM suppression WHERE active=1").fetchone()
    return int(row[0]), int(row[1])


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


# ---------------------------------------------------------------- retrain bookkeeping
def assign_splits(connection: sqlite3.Connection, test_fraction: float | None = None) -> dict[str, int]:
    """Fill label.session for camera labels and give each newly verified camera frame a split.

    Per class, a frame becomes 'test' when that keeps the class's test share at or below test_fraction
    (every 5th verified frame of a class at 0.2). Split is per frame, so a test frame is never trained on.
    """
    if test_fraction is None:
        test_fraction = float(load_config().get("live_test_fraction", 0.2))
    connection.execute(
        """UPDATE label SET session=(SELECT f.session FROM detection d JOIN frame f ON f.id=d.frame_id
                                     WHERE d.id=label.detection_id)
           WHERE session IS NULL AND EXISTS (SELECT 1 FROM detection d JOIN frame f ON f.id=d.frame_id
                                             WHERE d.id=label.detection_id AND f.source='camera')""")
    rows = connection.execute(
        """SELECT f.id AS frame_id, MIN(l.id) AS first_label, l.class_id FROM label l
           JOIN detection d ON d.id=l.detection_id JOIN frame f ON f.id=d.frame_id
           WHERE l.verified=1 AND f.source='camera' AND f.split IS NULL
           GROUP BY f.id ORDER BY first_label""").fetchall()
    assigned = {"train": 0, "test": 0}
    for row in rows:
        stats = connection.execute(
            """SELECT COUNT(DISTINCT f.id) AS n, COUNT(DISTINCT CASE WHEN f.split='test' THEN f.id END) AS n_test
               FROM label l JOIN detection d ON d.id=l.detection_id JOIN frame f ON f.id=d.frame_id
               WHERE l.verified=1 AND l.class_id=? AND f.source='camera' AND f.split IS NOT NULL""",
            (row["class_id"],)).fetchone()
        split = "test" if (stats["n_test"] + 1) / (stats["n"] + 1) <= test_fraction + 1e-9 else "train"
        connection.execute("UPDATE frame SET split=? WHERE id=?", (split, row["frame_id"]))
        assigned[split] += 1
    connection.commit()
    return assigned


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
