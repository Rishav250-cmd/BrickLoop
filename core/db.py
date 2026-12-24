"""SQLite persistence for frames, detections, labels, corrections, and models."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from core.config import load_config


KNOWN_CLASSES = {
    "friction_pin_2L": "black",
    "frictionless_pin_2L": "grey",
    "axle_pin_3L": "black",
    "L_beam_2x4_black": "black",
    "L_beam_3x5_yellow": "yellow",
    "beam_1x7_yellow": "yellow",
    "beam_1x5_yellow": "yellow",
}

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS part_class (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    colour TEXT,
    status TEXT NOT NULL CHECK (status IN ('UNKNOWN','LABELLED','LEARNING','CANDIDATE','AUTO')),
    n_verified INTEGER NOT NULL DEFAULT 0,
    precision REAL,
    recall REAL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS frame (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video TEXT NOT NULL,
    frame_idx INTEGER NOT NULL,
    image_path TEXT NOT NULL,
    blur_score REAL,
    UNIQUE(video, frame_idx)
);
CREATE TABLE IF NOT EXISTS detection (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    frame_id INTEGER NOT NULL REFERENCES frame(id) ON DELETE CASCADE,
    track_id TEXT,
    class_id INTEGER REFERENCES part_class(id),
    confidence REAL NOT NULL,
    bbox TEXT,
    polygon TEXT,
    embedding_idx INTEGER,
    model_version INTEGER REFERENCES model_version(id),
    source TEXT NOT NULL CHECK (source IN ('model','few-shot','human'))
    ,deleted INTEGER NOT NULL DEFAULT 0 CHECK (deleted IN (0,1))
);
CREATE TABLE IF NOT EXISTS label (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    detection_id INTEGER NOT NULL REFERENCES detection(id) ON DELETE CASCADE,
    class_id INTEGER NOT NULL REFERENCES part_class(id),
    polygon TEXT,
    verified INTEGER NOT NULL DEFAULT 0 CHECK (verified IN (0,1)),
    user TEXT,
    hard_example INTEGER NOT NULL DEFAULT 0 CHECK (hard_example IN (0,1)),
    time TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS correction (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    detection_id INTEGER REFERENCES detection(id) ON DELETE CASCADE,
    old_class INTEGER REFERENCES part_class(id),
    new_class INTEGER REFERENCES part_class(id),
    kind TEXT NOT NULL CHECK (kind IN ('relabel','not-a-part','missed','mask')),
    user TEXT,
    time TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    model_version INTEGER REFERENCES model_version(id)
);
CREATE TABLE IF NOT EXISTS novel_cluster (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prototype_embedding_idx INTEGER,
    n_members INTEGER NOT NULL DEFAULT 0,
    example_detection_ids TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL CHECK (status IN ('pending','asked','labelled','ignored'))
);
CREATE TABLE IF NOT EXISTS detection_embedding (
    detection_id INTEGER PRIMARY KEY REFERENCES detection(id) ON DELETE CASCADE,
    dimension INTEGER NOT NULL,
    vector BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    action TEXT NOT NULL,
    cluster_id INTEGER,
    detection_id INTEGER,
    class_id INTEGER REFERENCES part_class(id),
    n_items INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS pending_retrain (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    class_id INTEGER NOT NULL REFERENCES part_class(id),
    n_verified INTEGER NOT NULL,
    trigger INTEGER NOT NULL,
    time TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(class_id, trigger)
);
CREATE TABLE IF NOT EXISTS suppression (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    detection_id INTEGER REFERENCES detection(id) ON DELETE SET NULL,
    class_id INTEGER REFERENCES part_class(id),
    frame_id INTEGER REFERENCES frame(id) ON DELETE SET NULL,
    bbox TEXT,
    dimension INTEGER NOT NULL,
    vector BLOB NOT NULL,
    active INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0,1)),
    time TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS model_version (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    parent_id INTEGER REFERENCES model_version(id),
    weights_path TEXT NOT NULL,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    gate_result TEXT,
    deployed_at TEXT
);
"""


def _ensure_pending_clusters(connection: sqlite3.Connection) -> None:
    """Migrate older novel_cluster tables to include the pending review state."""
    row = connection.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='novel_cluster'"
    ).fetchone()
    if row is None or "pending" in (row["sql"] or ""):
        return
    connection.execute("BEGIN")
    connection.execute("""CREATE TABLE novel_cluster_migrated (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        prototype_embedding_idx INTEGER,
        n_members INTEGER NOT NULL DEFAULT 0,
        example_detection_ids TEXT NOT NULL DEFAULT '[]',
        status TEXT NOT NULL CHECK (status IN ('pending','asked','labelled','ignored'))
    )""")
    connection.execute("""INSERT INTO novel_cluster_migrated
        (id, prototype_embedding_idx, n_members, example_detection_ids, status)
        SELECT id, prototype_embedding_idx, n_members, example_detection_ids, status FROM novel_cluster""")
    connection.execute("DROP TABLE novel_cluster")
    connection.execute("ALTER TABLE novel_cluster_migrated RENAME TO novel_cluster")
    connection.commit()


def connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Open a configured SQLite database with foreign key enforcement enabled."""
    if db_path is None:
        db_path = load_config()["db_path"]
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, check_same_thread=False)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA journal_mode=WAL")
    return connection


def init_db(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Create schema, seed the seven visible classes, and register baseline v0."""
    config = load_config()
    connection = connect(db_path or config["db_path"])
    connection.executescript(SCHEMA)
    from core.belt_supervisor import BELT_EVENT_SQL
    connection.executescript(BELT_EVENT_SQL)   # belt stop log (core/belt_supervisor.py)
    label_columns = {row[1] for row in connection.execute("PRAGMA table_info(label)")}
    if "hard_example" not in label_columns:
        connection.execute("ALTER TABLE label ADD COLUMN hard_example INTEGER NOT NULL DEFAULT 0")
    detection_columns={row[1] for row in connection.execute("PRAGMA table_info(detection)")}
    if "deleted" not in detection_columns:
        connection.execute("ALTER TABLE detection ADD COLUMN deleted INTEGER NOT NULL DEFAULT 0")
    correction_columns = {row[1] for row in connection.execute("PRAGMA table_info(correction)")}
    if "undone" not in correction_columns:
        connection.execute("ALTER TABLE correction ADD COLUMN undone INTEGER NOT NULL DEFAULT 0")
    frame_columns = {row[1] for row in connection.execute("PRAGMA table_info(frame)")}
    for column, ddl in (("source", "TEXT NOT NULL DEFAULT 'video'"), ("session", "TEXT"), ("captured_at", "TEXT"),
                        ("hard_negative", "INTEGER NOT NULL DEFAULT 0"), ("split", "TEXT"),
                        ("roi", "TEXT"), ("split_locked", "INTEGER NOT NULL DEFAULT 0")):
        if column not in frame_columns:  # live camera bookkeeping (core/live.py)
            connection.execute(f"ALTER TABLE frame ADD COLUMN {column} {ddl}")
    suppression_columns = {row[1] for row in connection.execute("PRAGMA table_info(suppression)")}
    if "reason" not in suppression_columns:   # 'user' (Not a part) or 'background' (Learn background)
        connection.execute("ALTER TABLE suppression ADD COLUMN reason TEXT NOT NULL DEFAULT 'user'")
    if "source_key" not in suppression_columns:
        connection.execute("ALTER TABLE suppression ADD COLUMN source_key TEXT")
    if "session" not in label_columns:
        connection.execute("ALTER TABLE label ADD COLUMN session TEXT")
    if "source" not in label_columns:   # 'human' (verified answer) or 'propagated' (core/propagation.py)
        connection.execute("ALTER TABLE label ADD COLUMN source TEXT NOT NULL DEFAULT 'human'")
    if "propagated_from" not in label_columns:
        connection.execute("ALTER TABLE label ADD COLUMN propagated_from INTEGER REFERENCES label(id) ON DELETE CASCADE")
    connection.execute("""CREATE TABLE IF NOT EXISTS propagated_background (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        detection_id INTEGER NOT NULL REFERENCES detection(id) ON DELETE CASCADE,
        from_correction INTEGER REFERENCES correction(id) ON DELETE CASCADE)""")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_label_detection ON label(detection_id)")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_propbg_detection ON propagated_background(detection_id)")
    _ensure_pending_clusters(connection)
    for name, colour in KNOWN_CLASSES.items():
        connection.execute(
            "INSERT OR IGNORE INTO part_class(name, colour, status) VALUES (?, ?, 'AUTO')",
            (name, colour),
        )
    connection.execute(
        """INSERT INTO model_version(parent_id, weights_path, metrics_json, gate_result)
           SELECT NULL, ?, ?, 'baseline' WHERE NOT EXISTS (SELECT 1 FROM model_version)""",
        (config["weights"], json.dumps({"version": "v0"})),
    )
    connection.commit()
    return connection


def canonical_class_name(name: str, existing=()) -> str:
    """snake_case for user-entered class names ("Black Gear" -> black_gear, "Brown_Cylinder" -> brown_cylinder).
    An existing class name matched exactly or case-insensitively (e.g. friction_pin_2L, L_beam_2x4_black) is
    returned unchanged, so model class names keep their spelling."""
    import re

    raw = (name or "").strip()
    existing = list(existing)
    if raw in existing:
        return raw
    snake = re.sub(r"[^0-9A-Za-z]+", "_", raw).strip("_").lower()
    for e in existing:
        if e.lower() == snake or e.lower() == raw.lower():
            return e
    return snake


def insert_row(connection: sqlite3.Connection, table: str, values: dict[str, Any]) -> int:
    """Insert a row into a known table and return its ID."""
    allowed = {"part_class", "frame", "detection", "label", "correction", "novel_cluster", "model_version"}
    if table not in allowed or not values:
        raise ValueError(f"Unsupported table or empty values: {table}")
    columns = ", ".join(values)
    placeholders = ", ".join("?" for _ in values)
    cursor = connection.execute(
        f"INSERT INTO {table} ({columns}) VALUES ({placeholders})", tuple(values.values())
    )
    connection.commit()
    return int(cursor.lastrowid)


def query_rows(connection: sqlite3.Connection, sql: str, parameters: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
    """Run a parameterized read query and return rows."""
    if not sql.lstrip().lower().startswith("select"):
        raise ValueError("query_rows accepts SELECT statements only")
    return connection.execute(sql, parameters).fetchall()
