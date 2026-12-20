"""Prototype-based class suggestions for detections without confident classes."""

from __future__ import annotations

import sqlite3

from core.prototypes import PrototypeMemory


def suggest_detection(memory: PrototypeMemory, embedding, connection: sqlite3.Connection,
                      threshold: float = 0.80, color_hint: str | None = None) -> dict | None:
    """Return a few-shot suggestion only for LABELLED/LEARNING classes."""
    class_id, similarity = memory.query(embedding, k=5)
    if color_hint:
        color_row=connection.execute("""SELECT id,name,status,colour FROM part_class
                                     WHERE lower(colour)=lower(?) AND status IN ('LABELLED','LEARNING')
                                     ORDER BY n_verified DESC LIMIT 1""",(color_hint,)).fetchone()
        if color_row:
            target=next((row for row in connection.execute("SELECT id,name,status FROM part_class WHERE id=?",(color_row["id"],))),None)
            if target:
                return {"class_id":int(target["id"]),"class_name":target["name"],
                        "similarity":max(float(similarity),float(threshold)),"source":"few-shot"}
    if class_id is None or similarity < threshold:
        return None
    row = connection.execute(
        "SELECT id, name, status FROM part_class WHERE id=?", (class_id,)
    ).fetchone()
    if row is None or row["status"] not in {"LABELLED", "LEARNING"}:
        return None
    return {"class_id": int(row["id"]), "class_name": row["name"],
            "similarity": float(similarity), "source": "few-shot"}
