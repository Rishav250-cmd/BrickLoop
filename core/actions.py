"""Database actions for labelling and ignoring surfaced novelty clusters."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np

from core.config import load_config
from core.events import log_event
from core.prototypes import PrototypeMemory


def _cluster_record(cluster_id: int, video: str, cache_dir: str | Path) -> dict:
    state_path = Path(cache_dir) / video / "novel_clusters.json"
    if not state_path.exists():
        return {"member_ids": [], "mean_embedding": None}
    state = json.loads(state_path.read_text(encoding="utf-8"))
    return next((c for c in state.get("clusters", []) if int(c.get("id", -1)) == int(cluster_id)),
                {"member_ids": [], "mean_embedding": None})


def _set_cluster_state_status(cluster_id: int, video: str, cache_dir: str | Path, status: str) -> None:
    path = Path(cache_dir) / video / "novel_clusters.json"
    if not path.exists():
        return
    state = json.loads(path.read_text(encoding="utf-8"))
    for cluster in state.get("clusters", []):
        if int(cluster.get("id", -1)) == int(cluster_id):
            cluster["status"] = status
            break
    path.write_text(json.dumps(state), encoding="utf-8")


def _member_vectors(connection: sqlite3.Connection, member_ids: list[int], mean_embedding) -> tuple[list[int], list[np.ndarray]]:
    rows = []
    if member_ids:
        placeholders = ",".join("?" for _ in member_ids)
        rows = connection.execute(
            f"""SELECT d.id, e.dimension, e.vector FROM detection d
                LEFT JOIN detection_embedding e ON e.detection_id=d.id
                WHERE d.id IN ({placeholders}) ORDER BY d.id""",
            tuple(member_ids),
        ).fetchall()
    ids = [int(row["id"]) for row in rows]
    vectors = [np.frombuffer(row["vector"], dtype=np.float32, count=row["dimension"]).copy()
               for row in rows if row["vector"] is not None]
    if not vectors and mean_embedding is not None:
        vectors = [np.asarray(mean_embedding, dtype=np.float32)]
    return ids, vectors


def label_cluster(connection: sqlite3.Connection, cluster_id: int, video: str, *,
                  new_class_name: str | None = None, class_id: int | None = None,
                  user: str = "demo", config: dict | None = None) -> dict:
    """Create/use a class, verify cluster detections, and seed prototypes immediately."""
    config = config or load_config()
    cluster = connection.execute("SELECT * FROM novel_cluster WHERE id=?", (cluster_id,)).fetchone()
    if cluster is None:
        raise ValueError(f"Novel cluster {cluster_id} does not exist")
    if cluster["status"] == "labelled":
        return {"class_id": None, "n_items": 0, "prototypes_added": 0, "already_labelled": True}
    state = _cluster_record(cluster_id, video, config["cache_dir"])
    member_ids = [int(value) for value in state.get("member_ids", []) if isinstance(value, (int, float))]
    if not member_ids:
        member_ids = [int(value) for value in json.loads(cluster["example_detection_ids"] or "[]")]
    if class_id is None:
        if not new_class_name or not new_class_name.strip():
            raise ValueError("Enter a class name or select an existing class")
        from core.db import canonical_class_name
        class_name = canonical_class_name(new_class_name, [r[0] for r in connection.execute("SELECT name FROM part_class")])
        existing = connection.execute("SELECT id FROM part_class WHERE name=?", (class_name,)).fetchone()
        if existing:
            class_id = int(existing["id"])
            if class_name == config.get("hidden_class"):
                connection.execute("UPDATE part_class SET colour='blue' WHERE id=?",(class_id,))
        else:
            cursor = connection.execute(
                "INSERT INTO part_class(name, colour, status) VALUES (?, ?, 'LABELLED')",
                (class_name, "blue" if class_name == config.get("hidden_class") else "unknown"),
            )
            class_id = int(cursor.lastrowid)
    else:
        row = connection.execute("SELECT id FROM part_class WHERE id=?", (class_id,)).fetchone()
        if row is None:
            raise ValueError(f"Class id {class_id} does not exist")
        class_id = int(row["id"])

    member_ids, vectors = _member_vectors(connection, member_ids, state.get("mean_embedding"))
    n_items = 0
    for detection_id in member_ids:
        row = connection.execute("SELECT polygon FROM detection WHERE id=?", (detection_id,)).fetchone()
        if row is None:
            continue
        connection.execute("UPDATE detection SET class_id=? WHERE id=?", (class_id, detection_id))
        exists = connection.execute(
            "SELECT id FROM label WHERE detection_id=? AND class_id=? AND COALESCE(source,'human')='human'",
            (detection_id, class_id)).fetchone()
        connection.execute("DELETE FROM label WHERE detection_id=? AND source='propagated'", (detection_id,))
        if exists is None:
            connection.execute(
                """INSERT INTO label(detection_id, class_id, polygon, verified, user)
                   VALUES (?, ?, ?, 1, ?)""",
                (detection_id, class_id, row["polygon"], user),
            )
            n_items += 1
    verified = connection.execute("SELECT COUNT(*) FROM label WHERE class_id=? AND verified=1",(class_id,)).fetchone()[0]
    class_row=connection.execute("SELECT status FROM part_class WHERE id=?",(class_id,)).fetchone()
    status="LEARNING" if class_row and class_row["status"]=="LABELLED" and verified>=10 else class_row["status"]
    connection.execute("UPDATE part_class SET n_verified=?,status=? WHERE id=?", (verified,status,class_id))
    for trigger in sorted(int(x) for x in config.get("retrain_triggers",[10,25,50,100,200,400])):
        if verified>=trigger:
            connection.execute("INSERT OR IGNORE INTO pending_retrain(class_id,n_verified,trigger) VALUES (?,?,?)",
                               (class_id,verified,trigger))
    connection.execute("UPDATE novel_cluster SET status='labelled' WHERE id=?", (cluster_id,))
    connection.commit()
    _set_cluster_state_status(cluster_id, video, config["cache_dir"], "labelled")

    memory = PrototypeMemory.load(config["prototypes_dir"])
    for vector in vectors:
        memory.add(vector, class_id)
    memory.save(config["prototypes_dir"])
    log_event(connection, "label", cluster_id=cluster_id, class_id=class_id, n_items=n_items)
    return {"class_id": class_id, "n_items": n_items, "prototypes_added": len(vectors),
            "already_labelled": False}


def ignore_cluster(connection: sqlite3.Connection, cluster_id: int, video: str, *,
                   config: dict | None = None) -> dict:
    """Add cluster embeddings to the ignore memory and mark the cluster ignored."""
    config = config or load_config()
    cluster = connection.execute("SELECT * FROM novel_cluster WHERE id=?", (cluster_id,)).fetchone()
    if cluster is None:
        raise ValueError(f"Novel cluster {cluster_id} does not exist")
    state = _cluster_record(cluster_id, video, config["cache_dir"])
    member_ids = [int(value) for value in state.get("member_ids", []) if isinstance(value, (int, float))]
    if not member_ids:
        member_ids = [int(value) for value in json.loads(cluster["example_detection_ids"] or "[]")]
    _, vectors = _member_vectors(connection, member_ids, state.get("mean_embedding"))
    memory = PrototypeMemory.load(config["prototypes_dir"])
    ignored_vectors = [np.asarray(value, dtype=np.float32) for value in state.get("member_embeddings", [])]
    if not ignored_vectors and state.get("mean_embedding") is not None:
        ignored_vectors = [np.asarray(state["mean_embedding"], dtype=np.float32)]
    if not ignored_vectors:
        ignored_vectors = vectors
    for vector in ignored_vectors:
        memory.add_ignore(vector)
    memory.save(config["prototypes_dir"])
    connection.execute("UPDATE novel_cluster SET status='ignored' WHERE id=?", (cluster_id,))
    connection.commit()
    _set_cluster_state_status(cluster_id, video, config["cache_dir"], "ignored")
    log_event(connection, "not_a_part", cluster_id=cluster_id, n_items=len(member_ids))
    return {"n_items": len(member_ids), "prototypes_ignored": len(ignored_vectors)}


def defer_cluster(connection: sqlite3.Connection, cluster_id: int, n_items: int) -> None:
    """Log a Later click; the inbox uses this timestamp to sort the cluster last."""
    log_event(connection, "later", cluster_id=cluster_id, n_items=n_items)
