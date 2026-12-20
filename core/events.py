"""User-action event logging."""

from __future__ import annotations

import sqlite3


def log_event(connection: sqlite3.Connection, action: str, *, cluster_id: int | None = None,
              detection_id: int | None = None, class_id: int | None = None,
              n_items: int = 0) -> int:
    """Record one user click/action and return its event ID."""
    cursor = connection.execute(
        """INSERT INTO events(action, cluster_id, detection_id, class_id, n_items)
           VALUES (?, ?, ?, ?, ?)""",
        (action, cluster_id, detection_id, class_id, int(n_items)),
    )
    connection.commit()
    return int(cursor.lastrowid)
