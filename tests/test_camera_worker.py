"""Live camera worker: runs on an image folder and writes frame.jpg / detections.json / status.json."""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import pytest

from core.camera_worker import Source, auto_detect_every, resolve_model_path
from core.config import PROJECT_ROOT, load_config

FRAMES = PROJECT_ROOT / "data/annotations/ezyZip-2/train/images"


def test_auto_detect_every():
    assert auto_detect_every(0.05, 0.01, 5) == 1          # 16 fps with full detection
    assert auto_detect_every(0.5, 0.03, 5) == 3           # 3 / (0.5 + 0.09) = 5.1 fps
    assert auto_detect_every(5.0, 0.03, 5, max_n=15) == 15


def test_missing_source_message(tmp_path):
    empty = Source(str(tmp_path))
    assert not empty.opened() and "No images" in empty.error_message()
    assert "permission" in Source.__init__.__globals__["CAMERA_HELP"]


@pytest.mark.skipif(not FRAMES.exists(), reason="needs data/annotations/ezyZip-2")
def test_worker_runs_on_image_folder(tmp_path):
    weights = resolve_model_path(None, load_config())
    if not weights.exists():
        pytest.skip(f"needs {weights}")
    frames = tmp_path / "frames"
    frames.mkdir()
    for path in sorted(FRAMES.glob("*.jpg"))[:10]:
        (frames / path.name).symlink_to(path)
    out = tmp_path / "live"
    proc = subprocess.run([sys.executable, "-m", "core.camera_worker", "--source", str(frames), "--loop",
                           "--max-frames", "30", "--out", str(out), "--record", "10", "--analysis", "off"],
                          cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stdout + proc.stderr

    latest = out / "latest"
    image = cv2.imread(str(latest / "frame.jpg"))
    assert image is not None and image.shape[2] == 3
    detections = json.loads((latest / "detections.json").read_text())
    assert detections["detections"], "v4 should see parts in ezyZip-2"
    first = detections["detections"][0]
    assert {"class_name", "confidence", "bbox", "polygon", "track_id", "colour"} <= set(first)
    assert sum(detections["counts"].values()) == len(detections["detections"])
    status = json.loads((latest / "status.json").read_text())
    assert status["frame_count"] == 30 and status["running"] is False
    assert status["model_name"] == weights.stem and status["fps"] > 0
    assert len(list((out / "raw").glob("*/*.jpg"))) == 3              # --record 10 -> frames 0, 10, 20
    assert not list(latest.glob(".*.tmp")) and not (out / "stop.flag").exists()


@pytest.mark.skipif(not FRAMES.exists(), reason="needs data/annotations/ezyZip-2")
def test_threaded_pipeline_streams_mjpeg_while_running(tmp_path):
    """Threaded pipeline (cameras / dashboard): raw frames are streamed at once, YOLO runs in its own thread,
    and /stream serves JPEG parts while the worker runs."""
    import time
    import urllib.request

    weights = resolve_model_path(None, load_config())
    if not weights.exists():
        pytest.skip(f"needs {weights}")
    frames = tmp_path / "frames"
    frames.mkdir()
    for path in sorted(FRAMES.glob("*.jpg"))[:10]:
        (frames / path.name).symlink_to(path)
    out = tmp_path / "live"
    proc = subprocess.Popen([sys.executable, "-m", "core.camera_worker", "--source", str(frames), "--loop",
                             "--pipeline", "threaded", "--port", "0", "--analysis", "off", "--max-fps", "20",
                             "--max-frames", "150", "--out", str(out)],
                            cwd=PROJECT_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    status_path = out / "latest/status.json"
    url, parts = None, 0
    try:
        deadline = time.time() + 120
        while time.time() < deadline and url is None:
            try:
                url = json.loads(status_path.read_text()).get("stream_url")
            except (OSError, ValueError):
                time.sleep(0.1)
        assert url and url.startswith("http://127.0.0.1:")
        with urllib.request.urlopen(url + "/stream", timeout=10) as response:
            buffer = b""
            while buffer.count(b"\xff\xd8") < 5:
                buffer += response.read1(65536)
        parts = buffer.count(b"Content-Type: image/jpeg")
    finally:
        output = proc.communicate(timeout=300)[0]
    assert proc.returncode == 0, output
    assert parts >= 4
    status = json.loads(status_path.read_text())
    assert status["pipeline"] == "threaded" and status["running"] is False
    assert status["frame_count"] == 150 and status["detect_count"] > 0
    assert "analysis" not in status
    assert cv2.imread(str(out / "latest/frame.jpg")) is not None          # file fallback still written
