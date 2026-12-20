"""Tests for few-shot suggestions and inbox label/ignore actions."""

import json

import numpy as np

from core.actions import ignore_cluster, label_cluster
from core.config import load_config
from core.db import init_db, insert_row
from core.prototypes import PrototypeMemory
from core.suggest import suggest_detection


def test_suggest_only_labelled_learning_classes(tmp_path):
    connection = init_db(tmp_path / "suggest.db")
    try:
        labelled_id = insert_row(connection, "part_class", {
            "name": "new_blue_part", "colour": "blue", "status": "LABELLED",
        })
        memory = PrototypeMemory(dimension=4)
        memory.add([1, 0, 0, 0], 1)  # AUTO seed class
        memory.add([0, 1, 0, 0], labelled_id)
        assert suggest_detection(memory, [0, 1, 0, 0], connection, 0.8)["class_id"] == labelled_id
        assert suggest_detection(memory, [1, 0, 0, 0], connection, 0.8) is None
        assert suggest_detection(memory, [0.7, 0.7, 0, 0], connection, 0.999) is None
    finally:
        connection.close()


def test_label_and_ignore_cluster_actions(tmp_path):
    config = load_config()
    config["cache_dir"] = str(tmp_path / "cache")
    config["prototypes_dir"] = str(tmp_path / "prototypes")
    connection = init_db(tmp_path / "actions.db")
    memory = PrototypeMemory(dimension=4)
    memory.save(config["prototypes_dir"])
    try:
        model_id = connection.execute("SELECT id FROM model_version LIMIT 1").fetchone()[0]
        frame_id = insert_row(connection, "frame", {
            "video": "ezyZip", "frame_idx": 12, "image_path": "frame.jpg", "blur_score": 0.1,
        })
        detection_id = insert_row(connection, "detection", {
            "frame_id": frame_id, "class_id": None, "confidence": 0.9, "bbox": "[1,1,20,20]",
            "polygon": "[]", "embedding_idx": 10000, "model_version": model_id, "source": "model",
        })
        connection.execute(
            "INSERT INTO detection_embedding(detection_id,dimension,vector) VALUES (?,?,?)",
            (detection_id, 4, np.asarray([1, 0, 0, 0], dtype=np.float32).tobytes()),
        )
        cluster_id = insert_row(connection, "novel_cluster", {
            "n_members": 1, "example_detection_ids": json.dumps([detection_id]), "status": "asked",
        })
        state_path = tmp_path / "cache" / "ezyZip" / "novel_clusters.json"
        state_path.parent.mkdir(parents=True)
        state_path.write_text(json.dumps({"clusters": [{
            "id": cluster_id, "member_ids": [detection_id], "mean_embedding": [1, 0, 0, 0],
        }]}))

        result = label_cluster(connection, cluster_id, "ezyZip", new_class_name="blue_part", config=config)
        assert result["n_items"] == 1
        assert result["prototypes_added"] == 1
        label = connection.execute("SELECT * FROM label WHERE detection_id=?", (detection_id,)).fetchone()
        assert label["verified"] == 1 and label["user"] == "demo"
        assert connection.execute("SELECT status FROM novel_cluster WHERE id=?", (cluster_id,)).fetchone()[0] == "labelled"
        assert json.loads(state_path.read_text())["clusters"][0]["status"] == "labelled"
        labelled_memory = PrototypeMemory.load(config["prototypes_dir"])
        assert labelled_memory.query([1, 0, 0, 0], k=1)[0] == result["class_id"]
        suggestion = suggest_detection(labelled_memory, [0.99, 0.01, 0, 0], connection, 0.8)
        assert suggestion["class_id"] == result["class_id"]
        assert suggestion["source"] == "few-shot"

        ignored_frame = insert_row(connection, "frame", {
            "video": "ezyZip", "frame_idx": 18, "image_path": "frame2.jpg", "blur_score": 0.1,
        })
        ignored_detection = insert_row(connection, "detection", {
            "frame_id": ignored_frame, "class_id": None, "confidence": 0.8, "bbox": "[2,2,30,30]",
            "polygon": "[]", "embedding_idx": 10001, "model_version": model_id, "source": "model",
        })
        connection.execute(
            "INSERT INTO detection_embedding(detection_id,dimension,vector) VALUES (?,?,?)",
            (ignored_detection, 4, np.asarray([0, 1, 0, 0], dtype=np.float32).tobytes()),
        )
        ignored_cluster = insert_row(connection, "novel_cluster", {
            "n_members": 1, "example_detection_ids": json.dumps([ignored_detection]), "status": "asked",
        })
        state = json.loads(state_path.read_text())
        state["clusters"].append({"id": ignored_cluster, "member_ids": [ignored_detection],
                                  "mean_embedding": [0, 1, 0, 0]})
        state_path.write_text(json.dumps(state))
        ignored = ignore_cluster(connection, ignored_cluster, "ezyZip", config=config)
        assert ignored["prototypes_ignored"] == 1
        assert connection.execute("SELECT status FROM novel_cluster WHERE id=?", (ignored_cluster,)).fetchone()[0] == "ignored"
        assert json.loads(state_path.read_text())["clusters"][1]["status"] == "ignored"
        loaded = PrototypeMemory.load(config["prototypes_dir"])
        assert loaded.is_ignored([0, 1, 0, 0], thr=0.99)
        assert [row[0] for row in connection.execute("SELECT action FROM events ORDER BY id")] == ["label", "not_a_part"]
    finally:
        connection.close()
