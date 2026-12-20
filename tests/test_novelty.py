"""Synthetic checks for proposal filtering and embedding cluster merging."""

import numpy as np
import cv2

from core.novelty import NoveltyDetector
from scripts.replay import evaluate_frames


def test_iou_known_overlap_border_tiny_and_nms_filters():
    known = [{"bbox": [100, 100, 200, 200], "class_id": 1, "confidence": 0.9}]
    proposals = [
        {"bbox": [110, 110, 190, 190], "confidence": 0.95},  # overlaps known
        {"bbox": [250, 250, 260, 260], "confidence": 0.9},   # tiny
        {"bbox": [0, 300, 40, 350], "confidence": 0.8},      # touches border
        {"bbox": [300, 300, 360, 360], "confidence": 0.9},   # retained
        {"bbox": [305, 305, 355, 355], "confidence": 0.7},   # NMS duplicate
    ]
    result = NoveltyDetector.filter_proposals(proposals, known, (500, 500, 3))
    assert len(result) == 1
    assert result[0]["bbox"] == [300, 300, 360, 360]


def test_nearby_embedding_clusters_merge():
    clusters = [
        {"id": 1, "mean_embedding": [1.0, 0.0], "n_members": 2,
         "track_ids": ["a"], "examples": [1]},
        {"id": 2, "mean_embedding": [0.99, 0.01], "n_members": 3,
         "track_ids": ["b"], "examples": [2]},
        {"id": 3, "mean_embedding": [0.0, 1.0], "n_members": 1,
         "track_ids": ["c"], "examples": [3]},
    ]
    merged = NoveltyDetector.merge_clusters(clusters, similarity_threshold=0.8)
    assert len(merged) == 2
    assert merged[0]["n_members"] == 5
    assert set(merged[0]["track_ids"]) == {"a", "b"}
    assert np.isclose(np.linalg.norm(merged[0]["mean_embedding"]), 1.0)


def test_cluster_surfacing_requires_members_and_distinct_keyframes():
    detector = object.__new__(NoveltyDetector)
    detector.config = {"min_cluster_members": 3, "min_cluster_keyframes": 2}
    cluster = {"status": "pending", "n_members": 3, "frame_indices": [6],
               "member_embeddings": [[1, 0], [1, 0], [1, 0]]}
    assert detector._cluster_status(cluster) == "pending"
    cluster["frame_indices"] = [6, 12]
    assert detector._cluster_status(cluster) == "asked"
    cluster["n_members"] = 2
    assert detector._cluster_status(cluster) == "pending"


def test_known_detection_drop_gate_skips_novelty():
    detector = object.__new__(NoveltyDetector)
    detector.config = {"known_conf": 0.5, "novelty_drop_ratio": 0.3, "blur_threshold": 0.47,
                       "novelty_threshold": 0.73}
    detector.state = {"known_count_history": [20] * 10, "clusters": []}
    detector.skip_counts = {"blur": 0, "known_drop": 0}
    detector.persist = False
    frame = {"frame_idx": 66, "image_path": "does-not-need-to-exist", "blur_score": 0.2}
    known = [{"class_id": 1, "confidence": 0.9} for _ in range(10)]
    result = detector.process_frame(frame, known)
    assert result["skip_reason"] == "known_drop"
    assert detector.skip_counts["known_drop"] == 1


def test_surfaced_metrics_include_members_seen_while_pending(tmp_path):
    video = tmp_path / "video"
    (video / "train" / "images").mkdir(parents=True)
    (video / "train" / "labels").mkdir(parents=True)
    frames = []
    for idx in (0, 6):
        image_path = video / "train" / "images" / f"frame-{idx}.jpg"
        cv2.imwrite(str(image_path), np.zeros((100, 100, 3), dtype=np.uint8))
        (video / "train" / "labels" / f"frame-{idx}.txt").write_text(
            "0 0.2 0.2 0.4 0.2 0.4 0.4 0.2 0.4\n"
        )
        frames.append({"frame_idx": idx, "image_path": str(image_path)})
    candidate = {"bbox": [20, 20, 40, 40], "cluster_id": 7}
    results = [
        {"novel": [dict(candidate, surfaced=False)], "clusters": [{"id": 7, "status": "pending"}]},
        {"novel": [dict(candidate, surfaced=True)], "clusters": [{"id": 7, "status": "asked"}]},
    ]
    metrics = evaluate_frames(video, frames, results, "hidden", ["hidden"])
    assert metrics["surfaced_clusters"] == 1
    assert metrics["surfaced_member_weighted_purity"] == 1.0
    assert metrics["surfaced_recall"] == 1.0
    assert metrics["surfaced_first_found_frame"] == 0
