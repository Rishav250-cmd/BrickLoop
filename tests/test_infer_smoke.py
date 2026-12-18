"""Small real-model inference smoke test on five dataset frames."""

import numpy as np

from core.config import PROJECT_ROOT, load_config
from core.infer import Inference, blur_score


def test_inference_five_frames(tmp_path):
    config = load_config()
    assert blur_score(np.zeros((32, 32, 3), dtype=np.uint8)) > config["blur_threshold"]
    config["cache_dir"] = str(tmp_path / "cache")
    inference = Inference(config["weights"], config=config, db_path=tmp_path / "db.sqlite",
                          cache_dir=tmp_path / "cache", embedder_mode="yolo")
    try:
        video_dir = PROJECT_ROOT / "data/annotations/ezyZip"
        results = inference.process_video(video_dir, step=1, limit=5)
        assert len(results) == 5
        detections = [det for result in results for det in result["detections"]]
        assert detections
        assert all(len(det["embedding"]) == 384 for det in detections)
        assert all(abs(float((det["embedding"] ** 2).sum()) - 1.0) < 1e-3 for det in detections)
        replay = inference.process_video(video_dir, step=1, limit=5)
        assert all(result["cached"] for result in replay)
        assert inference.connection.execute("SELECT COUNT(*) FROM frame").fetchone()[0] == 5
    finally:
        inference.close()
