"""Synthetic checks for proposal filtering and embedding cluster merging."""

import numpy as np

from core.novelty import NoveltyDetector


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
    cluster = {"status": "pending", "n_members": 3, "frame_indices": [6]}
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
