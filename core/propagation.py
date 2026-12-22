"""Track propagation (report Part B section 16): one answer yields many labelled examples.

A human answer on a camera key frame (confirm, label, relabel -> a verified label with source 'human'; or
"Not a part" -> a not-a-part correction) is carried to the same object on the neighbouring key frames of the
session, forward and backward, while
  - the track is continuous: at most `max_gap` (2) consecutive key frames without a match, and no time jump
    larger than `max_gap_s` between matched key frames;
  - the match overlaps the previous position: box IoU >= `min_iou` (0.3) with the object on the previous matched
    key frame (a detection with the same stored track id is preferred, e.g. a ByteTrack id);
  - it still looks like the answered crop: DINOv2 cosine similarity to the answered detection >= `min_similarity`
    (0.85);
  - nothing conflicts: the walk stops at a detection with a different human answer.
Propagated answers are written on TRAIN key frames only: walks may start on and pass through test and gap
frames (an object answered only inside the test block still labels its train frames), but test frames stay
human-only for the gate, and labelling train images from an answer leaks no test image into training.

Results are derived data, recomputed from the human answers by propagate():
  label rows with source='propagated', verified=0, propagated_from = the human label id (ON DELETE CASCADE),
  propagated_background rows (detection, from_correction) for "Not a part".
When two answers reach the same detection, the nearer one (in key frames) wins; a tie between different
answers propagates neither. Undoing a human answer and calling propagate() removes what it produced.

Note: ByteTrack only tracks classes the YOLO model knows, so new parts (few-shot suggestions, novelty
proposals) have no ByteTrack id: their track is followed by IoU between key frames, the same test ByteTrack and
the novelty tracker use.
"""
from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from datetime import datetime

import numpy as np

from core.config import load_config


def _seconds(value, fallback) -> float:
    try:
        return datetime.fromisoformat(value).timestamp()
    except (TypeError, ValueError):
        return float(fallback)


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def settings(config: dict | None = None) -> dict:
    cfg = config or load_config()
    return {"max_gap": int(cfg.get("live_propagate_max_gap", 2)),
            "max_gap_s": float(cfg.get("live_propagate_max_gap_s", 6.0)),
            "min_iou": float(cfg.get("live_propagate_min_iou", 0.3)),
            "min_similarity": float(cfg.get("live_propagate_min_similarity", 0.85))}


def _load_session(connection: sqlite3.Connection, session: str):
    frames = connection.execute(
        """SELECT id, frame_idx, captured_at, COALESCE(split, 'train') AS split FROM frame
           WHERE source='camera' AND session=?""", (session,)).fetchall()
    frames = sorted(frames, key=lambda r: (_seconds(r["captured_at"], r["frame_idx"]), r["frame_idx"]))
    ids = [int(r["id"]) for r in frames]
    marks = ",".join("?" * len(ids)) or "NULL"
    dets: dict[int, list[dict]] = defaultdict(list)
    for r in connection.execute(
            f"""SELECT d.id, d.frame_id, d.bbox, d.polygon, d.track_id, d.class_id, e.dimension, e.vector,
                       (SELECT l.id FROM label l WHERE l.detection_id=d.id AND l.verified=1
                          AND COALESCE(l.source,'human')='human' ORDER BY l.id DESC LIMIT 1) AS human_label,
                       (SELECT l.class_id FROM label l WHERE l.detection_id=d.id AND l.verified=1
                          AND COALESCE(l.source,'human')='human' ORDER BY l.id DESC LIMIT 1) AS human_class,
                       (SELECT k.id FROM correction k WHERE k.detection_id=d.id AND k.undone=0
                          AND k.kind='not-a-part' ORDER BY k.id DESC LIMIT 1) AS not_a_part
                FROM detection d LEFT JOIN detection_embedding e ON e.detection_id=d.id
                WHERE d.deleted=0 AND d.frame_id IN ({marks})""", ids):
        vec = None
        if r["vector"] is not None:
            vec = np.frombuffer(r["vector"], np.float32, r["dimension"]).astype(np.float32)
            vec = vec / max(float(np.linalg.norm(vec)), 1e-12)
        # a not-a-part answer newer than any label wins (correct_detection deletes the label anyway)
        dets[int(r["frame_id"])].append({
            "id": int(r["id"]), "bbox": json.loads(r["bbox"]) if r["bbox"] else None, "polygon": r["polygon"],
            "track": r["track_id"], "vec": vec, "human_label": r["human_label"], "human_class": r["human_class"],
            "not_a_part": r["not_a_part"] if r["human_label"] is None else None})
    return frames, dets


def walk(frames, dets, start: int, source: dict, answer: tuple, step: int, cfg: dict) -> list[tuple[int, int]]:
    """Follow `source` (on frames[start]) in direction step (+1/-1). Returns [(detection_id, distance)] of
    the detections that receive the answer. answer = ('label', class_id) or ('background', None)."""
    out = []
    prev_box, prev_time = source["bbox"], _seconds(frames[start]["captured_at"], frames[start]["frame_idx"])
    misses = 0
    i = start + step
    while 0 <= i < len(frames):
        frame = frames[i]
        t = _seconds(frame["captured_at"], frame["frame_idx"])
        if abs(t - prev_time) > cfg["max_gap_s"]:
            break
        candidates = [d for d in dets.get(int(frame["id"]), []) if d["bbox"] is not None]
        same_track = [d for d in candidates if source["track"] and d["track"] == source["track"]]
        best = max(same_track or candidates, key=lambda d: box_iou(prev_box, d["bbox"]), default=None)
        ok = (best is not None and best["vec"] is not None and box_iou(prev_box, best["bbox"]) >= cfg["min_iou"]
              and float(best["vec"] @ source["vec"]) >= cfg["min_similarity"])
        if not ok:
            misses += 1
            if misses > cfg["max_gap"]:
                break
            i += step
            continue
        kind, class_id = answer
        if best["human_label"] is not None or best["not_a_part"] is not None:   # another human answer
            agrees = (kind == "label" and best["human_class"] == class_id) or \
                     (kind == "background" and best["not_a_part"] is not None)
            if not agrees:
                break                                                        # conflicting answer: stop
        elif frame["split"] in ("train", "ptest"):    # test / gap: human answers only ('ptest' = whole session
            out.append((best["id"], abs(i - start)))  # held out by build_dataset.py --provisional-test)
        prev_box, prev_time, misses = best["bbox"], t, 0
        i += step
    return out


def propagate(connection: sqlite3.Connection, sessions: list[str] | None = None, config: dict | None = None) -> dict:
    """Recompute propagated labels / background of camera sessions from the current human answers."""
    cfg = settings(config)
    if sessions is None:
        sessions = [r[0] for r in connection.execute(
            "SELECT DISTINCT session FROM frame WHERE source='camera' AND session IS NOT NULL")]
    stats = {"labels": 0, "background": 0, "sources": 0, "conflicts": 0}
    for session in sessions:
        frames, dets = _load_session(connection, session)
        frame_ids = [int(f["id"]) for f in frames]
        marks = ",".join("?" * len(frame_ids)) or "NULL"
        connection.execute(f"""DELETE FROM label WHERE source='propagated' AND detection_id IN
                               (SELECT id FROM detection WHERE frame_id IN ({marks}))""", frame_ids)
        connection.execute(f"""DELETE FROM propagated_background WHERE detection_id IN
                               (SELECT id FROM detection WHERE frame_id IN ({marks}))""", frame_ids)
        reached: dict[int, list[tuple[int, tuple, int]]] = defaultdict(list)   # det -> [(distance, answer, origin)]
        for i, frame in enumerate(frames):
            for d in dets.get(int(frame["id"]), []):
                if d["vec"] is None or d["bbox"] is None:
                    continue
                if d["human_label"] is not None:
                    answer, origin = ("label", int(d["human_class"])), int(d["human_label"])
                elif d["not_a_part"] is not None:
                    answer, origin = ("background", None), int(d["not_a_part"])
                else:
                    continue
                stats["sources"] += 1
                for step in (1, -1):
                    for did, dist in walk(frames, dets, i, d, answer, step, cfg):
                        reached[did].append((dist, answer, origin))
        polygons = {d["id"]: d["polygon"] for lst in dets.values() for d in lst}
        for did, hits in reached.items():
            best = min(h[0] for h in hits)
            nearest = {(h[1], h[2]) for h in hits if h[0] == best}
            if len({a for a, _ in nearest}) > 1:
                stats["conflicts"] += 1                  # equally near, different answers: neither
                continue
            (kind, class_id), origin = min(nearest, key=lambda x: x[1])
            if kind == "label":
                connection.execute(
                    """INSERT INTO label(detection_id, class_id, polygon, verified, user, source, propagated_from, session)
                       VALUES (?, ?, ?, 0, 'propagation', 'propagated', ?, ?)""",
                    (did, class_id, polygons.get(did), origin, session))
                stats["labels"] += 1
            else:
                connection.execute("INSERT INTO propagated_background(detection_id, from_correction) VALUES (?, ?)",
                                   (did, origin))
                stats["background"] += 1
    connection.commit()
    return stats


def propagate_for_detection(connection: sqlite3.Connection, detection_id: int | None, config: dict | None = None) -> dict | None:
    """Refresh the session of a camera detection (after an answer or an undo); no-op for video frames."""
    if detection_id is None:
        return None
    row = connection.execute("""SELECT f.session FROM detection d JOIN frame f ON f.id=d.frame_id
                                WHERE d.id=? AND f.source='camera'""", (detection_id,)).fetchone()
    return propagate(connection, [row[0]], config) if row and row[0] else None


def counts_by_class(connection: sqlite3.Connection) -> dict:
    """{class name: {"human": n, "propagated": n}} over camera frames."""
    out: dict = defaultdict(lambda: {"human": 0, "propagated": 0})
    for r in connection.execute(
            """SELECT c.name, COALESCE(l.source,'human') AS source, COUNT(*) FROM label l
               JOIN part_class c ON c.id=l.class_id JOIN detection d ON d.id=l.detection_id JOIN frame f ON f.id=d.frame_id
               WHERE f.source='camera' AND (l.verified=1 OR l.source='propagated') GROUP BY 1, 2"""):
        out[r[0]]["human" if r[1] == "human" else "propagated"] += int(r[2])
    return dict(out)
