"""Live camera step L2: novelty on a video source, "Not a part" suppression, retrain bookkeeping.

The worker runs as a subprocess on a short MJPG video made from ezyZip-2 frames (no camera), with an
isolated DB / prototypes / cache (BRICKLOOP_* overrides) and --analysis sync (every frame is a key frame).
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.config import PROJECT_ROOT, load_config
from core.db import init_db
from core.infer import blur_score

FRAMES = PROJECT_ROOT / "data/annotations/ezyZip-2/train/images"
LABELS = PROJECT_ROOT / "data/annotations/ezyZip-2/train/labels"
BLUE_PIN = 2  # GT class index of long_friction_pin_3L
needs_data = pytest.mark.skipif(not FRAMES.exists() or not (PROJECT_ROOT / "data/prototypes/prototypes.npz").exists(),
                                reason="needs data/annotations/ezyZip-2 and data/prototypes")


def _sharp_frames(n: int, step: int = 4) -> list[Path]:
    threshold = load_config()["blur_threshold"]
    chosen = []
    for path in sorted(FRAMES.glob("*.jpg"))[::step]:
        image = cv2.imread(str(path))
        if blur_score(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)) <= threshold - 0.05:
            chosen.append(path)
        if len(chosen) == n:
            break
    return chosen


def _video(frames: list[Path], path: Path) -> Path:
    first = cv2.imread(str(frames[0]))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (first.shape[1], first.shape[0]))
    for frame in frames:
        writer.write(cv2.imread(str(frame)))
    writer.release()
    return path


@pytest.fixture
def live_env(tmp_path, monkeypatch):
    """Fresh DB (7 known classes), the base prototypes (no blue pin) and a private cache."""
    (tmp_path / "prototypes").mkdir()
    shutil.copy2(PROJECT_ROOT / "data/prototypes/prototypes.npz", tmp_path / "prototypes/prototypes.npz")
    env = {"BRICKLOOP_DB": str(tmp_path / "hitl.db"), "BRICKLOOP_PROTOTYPES": str(tmp_path / "prototypes"),
           "BRICKLOOP_CACHE": str(tmp_path / "cache")}
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    init_db(env["BRICKLOOP_DB"]).close()
    return tmp_path


def _run_worker(tmp_path: Path, video: Path, weights: str, frames: int, out: str = "live") -> dict:
    import os

    proc = subprocess.run(
        [sys.executable, "-m", "core.camera_worker", "--source", str(video), "--weights", weights,
         "--analysis", "sync", "--analyze-every", "0", "--max-frames", str(frames), "--out", str(tmp_path / out)],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=600, env=os.environ.copy())
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    return json.loads((tmp_path / out / "latest/status.json").read_text())


def _gt_boxes(image_path: Path, class_index: int, width: int, height: int) -> list[list[float]]:
    boxes = []
    for line in (LABELS / f"{image_path.stem}.txt").read_text().splitlines():
        values = line.split()
        if values and int(values[0]) == class_index:
            pts = np.asarray(values[1:], dtype=float).reshape(-1, 2) * [width, height]
            boxes.append([*pts.min(axis=0), *pts.max(axis=0)])
    return boxes


@needs_data
def test_novelty_surfaces_cluster_for_class_missing_from_prototypes(live_env):
    """M0 + prototypes without the blue pin: the blue pins surface as a "New part found" cluster."""
    frames = _sharp_frames(8)
    video = _video(frames, live_env / "clip.avi")
    status = _run_worker(live_env, video, "data/weights/m0.pt", len(frames))
    analysis = status["analysis"]
    assert analysis["errors"] == 0 and analysis["analyses"] >= 6, analysis

    con = init_db(live_env / "hitl.db")
    session_frames = con.execute("SELECT frame_idx, image_path, session FROM frame WHERE source='camera'").fetchall()
    assert len(session_frames) == analysis["analyses"]
    assert all(row["session"] == status["session"] and Path(row["image_path"]).exists() for row in session_frames)
    assert con.execute("SELECT COUNT(*) FROM detection_embedding").fetchone()[0] > 0

    clusters = json.loads((live_env / "cache" / analysis["video"] / "novel_clusters.json").read_text())["clusters"]
    asked = [c for c in clusters if c["status"] == "asked"]
    assert asked, f"no cluster surfaced: {[(c['n_members'], c['status']) for c in clusters]}"
    db_status = {r["id"]: r["status"] for r in con.execute("SELECT id, status FROM novel_cluster")}
    assert all(db_status[c["id"]] == "asked" for c in asked)

    # the best surfaced cluster is the blue pin: its members lie on GT blue-pin boxes
    width, height = cv2.imread(str(frames[0])).shape[1::-1]
    best = 0.0
    for cluster in asked:
        ids = [i for i in cluster["member_ids"] if isinstance(i, int)]
        rows = con.execute(f"""SELECT d.bbox, f.frame_idx FROM detection d JOIN frame f ON f.id=d.frame_id
                               WHERE d.id IN ({','.join('?' * len(ids))})""", ids).fetchall()
        hits = 0
        for row in rows:
            x1, y1, x2, y2 = json.loads(row["bbox"])
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            gt = _gt_boxes(frames[row["frame_idx"]], BLUE_PIN, width, height)
            hits += any(a <= cx <= c and b <= cy <= d for a, b, c, d in gt)
        best = max(best, hits / max(len(rows), 1))
    assert best >= 0.8, f"no surfaced cluster lies on the blue pins (best {best:.2f})"
    keyframe = json.loads((live_env / "live/latest/keyframe.json").read_text())
    assert any(o["kind"] == "novel" for o in keyframe["objects"])


def _iou(a, b) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-9)


@needs_data
def test_not_a_part_suppresses_model_detection_on_next_frames(live_env):
    from core.live import suppress_detection

    weights = str(Path(load_config().get("current_model", "data/weights/v4.pt")))
    if not (PROJECT_ROOT / weights).exists():
        pytest.skip(f"needs {weights}")
    frames = _sharp_frames(6)
    video = _video(frames, live_env / "clip.avi")
    _run_worker(live_env, video, weights, 3, out="run1")
    keyframe = json.loads((live_env / "run1/latest/keyframe.json").read_text())
    target = next(o for o in keyframe["objects"] if o["kind"] == "model" and o["class_name"] == "frictionless_pin_2L")

    con = init_db(live_env / "hitl.db")
    result = suppress_detection(con, target["detection_id"], config=load_config())
    assert result["suppression_id"] is not None
    assert con.execute("SELECT hard_negative FROM frame WHERE id=?", (result["hard_negative_frame"],)).fetchone()[0] == 1
    assert con.execute("SELECT kind FROM correction WHERE detection_id=?", (target["detection_id"],)).fetchone()[0] == "not-a-part"
    assert con.execute("SELECT action FROM events ORDER BY id DESC LIMIT 1").fetchone()[0] == "not_a_part"
    con.close()

    status = _run_worker(live_env, video, weights, 4, out="run2")   # new process, same DB
    latest = json.loads((live_env / "run2/latest/detections.json").read_text())
    assert any(_iou(d["bbox"], target["bbox"]) > 0.5 for d in latest["suppressed"]), "marked detection not hidden"
    assert not any(_iou(d["bbox"], target["bbox"]) > 0.5 for d in latest["detections"])
    visible = {d["class_name"] for d in latest["detections"]}
    assert {"beam_1x5_yellow", "beam_1x7_yellow", "L_beam_3x5_yellow"} <= visible, "suppression hid unrelated parts"
    assert status["hidden"] == len(latest["suppressed"]) >= 1

    from core.live import undo_last, suppression_version
    con = init_db(live_env / "hitl.db")
    assert undo_last(con, config=load_config())          # Undo lifts the suppression and the hard negative
    assert suppression_version(con)[0] == 0
    assert con.execute("SELECT hard_negative FROM frame WHERE id=?", (result["hard_negative_frame"],)).fetchone()[0] == 0


def test_assign_splits_holds_out_a_time_block(tmp_path):
    from core.live import assign_splits

    con = init_db(tmp_path / "db.sqlite")
    class_id = con.execute("SELECT id FROM part_class WHERE name='axle_pin_3L'").fetchone()[0]
    for i in range(10):   # key frames 1 s apart
        frame_id = con.execute("""INSERT INTO frame(video, frame_idx, image_path, source, session, captured_at)
                                  VALUES ('camera-s1', ?, 'x.jpg', 'camera', 's1', ?)""",
                               (i, f"2026-12-22T12:00:{i:02d}")).lastrowid
        for _ in range(2):  # two parts per frame: the split is per frame
            did = con.execute("""INSERT INTO detection(frame_id, class_id, confidence, source)
                                 VALUES (?, ?, 0.9, 'model')""", (frame_id, class_id)).lastrowid
            con.execute("INSERT INTO label(detection_id, class_id, verified) VALUES (?, ?, 1)", (did, class_id))
    video_frame = con.execute("INSERT INTO frame(video, frame_idx, image_path) VALUES ('ezyZip', 1, 'y.jpg')").lastrowid
    did = con.execute("INSERT INTO detection(frame_id, class_id, confidence, source) VALUES (?, ?, 1, 'human')",
                      (video_frame, class_id)).lastrowid
    con.execute("INSERT INTO label(detection_id, class_id, verified) VALUES (?, ?, 1)", (did, class_id))
    con.commit()

    # last 20% (2 frames) form one contiguous test block; the 2 key frames before it (gap 2 s) are unused
    assert assign_splits(con, 0.2, gap_s=2.0) == {"train": 6, "test": 2, "gap": 2}
    splits = [r[0] for r in con.execute("SELECT split FROM frame WHERE source='camera' ORDER BY frame_idx")]
    assert splits == ["train"] * 6 + ["gap"] * 2 + ["test"] * 2
    assert con.execute("SELECT split FROM frame WHERE video='ezyZip'").fetchone()[0] is None  # replay untouched
    assert {r[0] for r in con.execute("""SELECT l.session FROM label l JOIN detection d ON d.id=l.detection_id
                                         JOIN frame f ON f.id=d.frame_id WHERE f.source='camera'""")} == {"s1"}
    assert assign_splits(con, 0.2, gap_s=2.0) == {"train": 6, "test": 2, "gap": 2}  # stable
    # an exported frame keeps its split even when later labels move the test block
    con.execute("UPDATE frame SET split_locked=1 WHERE frame_idx=9")
    con.commit()
    assert assign_splits(con, 0.5, gap_s=0.0)["test"] == 5
    assert con.execute("SELECT split FROM frame WHERE frame_idx=9").fetchone()[0] == "test"
