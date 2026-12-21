"""Database bootstrap checks."""

from core.db import KNOWN_CLASSES, init_db


def test_database_schema_and_seed(tmp_path):
    connection = init_db(tmp_path / "test.db")
    try:
        tables = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert {"part_class", "frame", "detection", "label", "correction", "novel_cluster", "model_version"} <= tables
        classes = connection.execute("SELECT name, status FROM part_class ORDER BY id").fetchall()
        assert len(classes) == 7
        assert {row["name"] for row in classes} == set(KNOWN_CLASSES)
        assert all(row["status"] == "AUTO" for row in classes)
        assert connection.execute(
            "SELECT COUNT(*) FROM part_class WHERE name = ?", ("long_friction_pin_3L",)
        ).fetchone()[0] == 0
        model = connection.execute("SELECT * FROM model_version").fetchone()
        assert model["id"] == 1
        assert model["weights_path"].endswith("data/weights/best.pt")
        assert connection.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    finally:
        connection.close()


def test_config_env_overrides(monkeypatch, tmp_path):
    from core.config import load_config
    monkeypatch.setenv("BRICKLOOP_DB", str(tmp_path / "x.db"))
    monkeypatch.setenv("BRICKLOOP_PROTOTYPES", str(tmp_path / "p"))
    cfg = load_config()
    assert cfg["db_path"] == str(tmp_path / "x.db") and cfg["prototypes_dir"] == str(tmp_path / "p")
    monkeypatch.delenv("BRICKLOOP_DB"); monkeypatch.delenv("BRICKLOOP_PROTOTYPES")
    assert load_config()["db_path"].endswith("data/hitl.db")
