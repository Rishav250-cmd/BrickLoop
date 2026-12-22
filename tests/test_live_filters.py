"""Live camera step L3: work area (ROI), learned background, shape filter.

Video tests use M0 (the blue pin is the unknown part) on a short clip of ezyZip-2 frames. Without filters the
storage box itself (divider clips, logo, lid) surfaces as "new parts" next to the blue pins; the work area and
the learned background must leave only the blue pins. The "empty scene" is the same frames with every annotated
part inpainted away, written to the same path as the clip with parts (one camera source).
"""

import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.config import PROJECT_ROOT
from core.live import (BackgroundStore, ProposalGate, add_background_suppression, get_roi, load_suppression,
                       reset_background, set_roi, source_key)
from tests.test_live_novelty import BLUE_PIN, LABELS, _gt_boxes, _sharp_frames, _video, needs_data


# ---------------------------------------------------------------- unit tests
def _square(x, y, size=60):
    return {"bbox": [x, y, x + size, y + size],
            "polygon": [[x, y], [x + size, y], [x + size, y + size], [x, y + size]]}


def test_gate_geometry_work_area_and_shape():
    gate = ProposalGate(roi=[0.25, 0.25, 0.75, 0.75])          # 320..960 x 180..540 on 1280x720
    inside = _square(600, 300)
    outside = _square(20, 20)
    half_out = _square(300, 300)                               # centre inside, only ~1/3 of the box inside
    touching = _square(320, 400)                               # on the work-area border
    thin = {"bbox": [500, 300, 800, 380], "polygon": [[500, 300], [800, 370], [800, 380], [500, 310]]}  # 10 px strip, diagonal
    low_solidity = {"bbox": [600, 300, 700, 400],               # thin "L" (hinge/frame corner): area/hull ~0.2
                    "polygon": [[600, 300], [610, 300], [610, 390], [700, 390], [700, 400], [600, 400]]}
    long_ = {"bbox": [500, 400, 860, 430], "polygon": [[500, 400], [860, 400], [860, 430], [500, 430]]}  # aspect 12
    kept, dropped = gate.geometry([inside, outside, half_out, touching, thin, low_solidity, long_], (720, 1280, 3))
    assert kept == [inside, long_]
    assert dropped == {"roi": 2, "shape": 3}
    assert long_["long"] and not inside["long"]
    short, aspect, _ = ProposalGate.shape_metrics(thin)
    assert short < 12 and aspect > 8   # rotated box: the diagonal strip's axis-aligned box is 300x80


def test_gate_feature_background_and_long_parts():
    class Prototypes:
        def __init__(self, similarity):
            self.similarity = similarity

        def query(self, embedding, k=5):
            return 1, self.similarity

    rng = np.random.default_rng(0)
    background_feature = rng.normal(size=512).astype(np.float32)
    store = BackgroundStore("/nonexistent-dir-for-test")
    store.add(background_feature[None])
    gate = ProposalGate(background=store, prototypes_fn=lambda: Prototypes(0.4), background_similarity=0.65)
    other = rng.normal(size=512).astype(np.float32)
    assert gate.feature({"cluster_embedding": background_feature * 3, "embedding": None}) == "background"
    assert gate.feature({"cluster_embedding": other, "embedding": np.ones(384), "long": False}) is None
    assert gate.feature({"cluster_embedding": other, "embedding": np.ones(384), "long": True}) == "shape"
    gate.prototypes_fn = lambda: Prototypes(0.9)                # long, but looks like a known beam -> kept
    assert gate.feature({"cluster_embedding": other, "embedding": np.ones(384), "long": True}) is None


def test_work_area_saved_per_source_in_config(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("# comment kept\nknown_conf: 0.5\nlive_roi: {}\n")
    set_roi("0", [0.1, 0.2, 0.8, 0.9], config)
    set_roi("data/annotations/ezyZip-2", [0.5, 0.5, 0.9, 0.9], config)
    text = config.read_text()
    assert text.startswith("# comment kept\n") and text.count("live_roi:") == 1
    import yaml
    loaded = yaml.safe_load(text)
    assert get_roi("0", loaded) == [0.1, 0.2, 0.8, 0.9]
    set_roi("0", None, config)
    assert get_roi("0", yaml.safe_load(config.read_text())) is None
    assert get_roi("data/annotations/ezyZip-2", yaml.safe_load(config.read_text())) == [0.5, 0.5, 0.9, 0.9]
    with pytest.raises(ValueError):
        set_roi("0", [0.5, 0.5, 0.505, 0.9], config)
    assert source_key("0") == "0" and source_key(str(PROJECT_ROOT / "data/x.mp4")) == "data/x.mp4"


def test_background_suppression_is_per_source_and_resettable(tmp_path):
    from core.db import init_db

    con = init_db(tmp_path / "db.sqlite")
    vector = np.ones(384, dtype=np.float32)
    add_background_suppression(con, "0", [vector], [1], [[0, 0, 10, 10]])
    assert len(load_suppression(con, "0")) == 1 and len(load_suppression(con, "1")) == 0
    store = BackgroundStore(tmp_path / "live/background/0")
    store.add(np.ones((2, 512), dtype=np.float32))
    store.save()
    assert reset_background(con, tmp_path / "live", "0") == {"features": 2, "detections": 1}
    assert len(load_suppression(con, "0")) == 0 and not store.path.exists()


# ---------------------------------------------------------------- video tests
def _empty_scene(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    h, w = image.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    for line in (LABELS / f"{path.stem}.txt").read_text().splitlines():
        values = line.split()
        cv2.fillPoly(mask, [(np.asarray(values[1:], float).reshape(-1, 2) * [w, h]).astype(np.int32)], 255)
    return cv2.inpaint(image, cv2.dilate(mask, np.ones((11, 11), np.uint8)), 7, cv2.INPAINT_TELEA)


def _env(directory: Path) -> dict:
    shutil.rmtree(directory, ignore_errors=True)
    (directory / "prototypes").mkdir(parents=True)
    shutil.copy2(PROJECT_ROOT / "data/prototypes/prototypes.npz", directory / "prototypes/prototypes.npz")
    return dict(os.environ, BRICKLOOP_DB=str(directory / "hitl.db"),
                BRICKLOOP_PROTOTYPES=str(directory / "prototypes"), BRICKLOOP_CACHE=str(directory / "cache"))


def _run(directory: Path, env: dict, video: Path, *extra) -> dict:
    proc = subprocess.run(
        [sys.executable, "-m", "core.camera_worker", "--source", str(video), "--weights", "data/weights/m0.pt",
         "--analysis", "sync", "--analyze-every", "0", "--max-frames", "8", "--out", str(directory / "live"), *extra],
        cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    return json.loads((directory / "live/latest/status.json").read_text())


def _surfaced(directory: Path, status: dict, frames: list[Path]) -> list[dict]:
    """Surfaced clusters with member box centres and the fraction of members on GT blue pins."""
    con = sqlite3.connect(directory / "hitl.db")
    con.row_factory = sqlite3.Row
    clusters = json.loads((directory / "cache" / status["analysis"]["video"] / "novel_clusters.json").read_text())
    width, height = cv2.imread(str(frames[0])).shape[1::-1]
    out = []
    for cluster in clusters["clusters"]:
        if cluster["status"] != "asked":
            continue
        ids = [i for i in cluster["member_ids"] if isinstance(i, int)]
        rows = con.execute(f"""SELECT d.bbox, f.frame_idx FROM detection d JOIN frame f ON f.id=d.frame_id
                               WHERE d.id IN ({','.join('?' * len(ids))})""", ids).fetchall()
        centres, hits = [], 0
        for row in rows:
            x1, y1, x2, y2 = json.loads(row["bbox"])
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            centres.append((cx, cy))
            hits += any(a <= cx <= c and b <= cy <= d
                        for a, b, c, d in _gt_boxes(frames[row["frame_idx"]], BLUE_PIN, width, height))
        out.append({"id": cluster["id"], "centres": centres, "blue": hits / max(len(rows), 1)})
    return out


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    """Frames, a camera path, and the unfiltered baseline: background objects DO surface without L3 filters."""
    if not (PROJECT_ROOT / "data/annotations/ezyZip-2").exists():
        pytest.skip("needs data/annotations/ezyZip-2")
    root = tmp_path_factory.mktemp("l3")
    frames = _sharp_frames(8)
    empty = []
    (root / "empty").mkdir()
    for frame in frames:
        path = root / "empty" / frame.name
        cv2.imwrite(str(path), _empty_scene(frame))
        empty.append(path)
    camera = root / "camera.avi"
    _video(frames, camera)
    status = _run(root / "baseline", _env(root / "baseline"), camera)
    baseline = _surfaced(root / "baseline", status, frames)
    assert any(c["blue"] >= 0.8 for c in baseline), "baseline must find the blue pin"
    assert any(c["blue"] < 0.2 for c in baseline), "baseline should also surface background objects"
    return {"root": root, "frames": frames, "empty": empty, "camera": camera, "baseline": baseline}


@needs_data
def test_background_object_outside_work_area_is_never_surfaced(scene):
    frames, root = scene["frames"], scene["root"]
    width, height = cv2.imread(str(frames[0])).shape[1::-1]
    blue = np.array([box for frame in frames for box in _gt_boxes(frame, BLUE_PIN, width, height)])
    x1, y1 = blue[:, :2].min(axis=0) - 60
    x2, y2 = blue[:, 2:].max(axis=0) + 60
    roi = [x1, y1, x2, y2]
    outside_baseline = [c for c in scene["baseline"]
                        if not all(x1 <= cx <= x2 and y1 <= cy <= y2 for cx, cy in c["centres"])]
    assert outside_baseline, "baseline has clusters outside the work area"

    status = _run(root / "roi", _env(root / "roi"), scene["camera"],
                  "--roi", f"{x1 / width},{y1 / height},{x2 / width},{y2 / height}")
    surfaced = _surfaced(root / "roi", status, frames)
    assert surfaced and all(x1 <= cx <= x2 and y1 <= cy <= y2 for c in surfaced for cx, cy in c["centres"])
    assert all(c["blue"] >= 0.8 for c in surfaced)
    assert status["analysis"]["dropped_total"].get("roi", 0) > 0

    keyframe = json.loads((root / "roi/live/latest/keyframe.json").read_text())
    for obj in keyframe["objects"]:            # stored/asked objects: all inside the work area
        cx, cy = (obj["bbox"][0] + obj["bbox"][2]) / 2, (obj["bbox"][1] + obj["bbox"][3]) / 2
        assert x1 <= cx <= x2 and y1 <= cy <= y2, obj
    latest = json.loads((root / "roi/live/latest/detections.json").read_text())
    assert latest["outside_roi"] and status["outside_roi"] == len(latest["outside_roi"])   # drawn grey
    assert all(not (x1 <= (d["bbox"][0] + d["bbox"][2]) / 2 <= x2 and y1 <= (d["bbox"][1] + d["bbox"][3]) / 2 <= y2)
               for d in latest["outside_roi"])


@needs_data
def test_learned_background_is_not_surfaced_when_parts_are_added(scene):
    root, camera = scene["root"], scene["camera"]
    directory = root / "background"
    env = _env(directory)
    _video(scene["empty"], camera)                       # same camera, scene emptied
    _run(directory, env, camera, "--learn-background", "8")
    store = next((directory / "live/background").glob("*/background.npz"))
    assert len(np.load(store)["features"]) > 20
    _video(scene["frames"], camera)                      # parts put back
    status = _run(directory, env, camera)
    surfaced = _surfaced(directory, status, scene["frames"])
    assert surfaced, "the blue pin must still surface"
    assert all(c["blue"] >= 0.8 for c in surfaced), [(c["id"], c["blue"]) for c in surfaced]
    assert status["analysis"]["dropped_total"].get("background", 0) > 0
    assert status["analysis"]["background"]["features"] == len(np.load(store)["features"])
