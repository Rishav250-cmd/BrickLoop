"""Live test split: block moves to test, release of an unused export, test-size rule, progress, block suggestion."""

import json

import pytest

from core.config import load_config
from core.corrections import confirm_detection
from core.db import init_db
from core.live import assign_splits
from core.propagation import propagate
from core.live_testset import MANUAL_LOCK, move_block_to_test, release_dataset, suggest_block
from core.live_testset import test_progress as progress_of
from tests.test_live_retrain import M0, _live_db, needs_models
from train.live_dataset import build_live


def _cfg(tmp_path):
    from core.prototypes import PrototypeMemory

    cfg = {**load_config(), "cache_dir": str(tmp_path / "cache"), "prototypes_dir": str(tmp_path / "prototypes"),
           "live_split_gap_s": 2.0, "live_test_target": 4}
    PrototypeMemory().save(cfg["prototypes_dir"])
    return cfg


def _session_with_suggestions(tmp_path, n=30):
    """One verified gear in the first frame of s1/s2, the same gear as unconfirmed suggestions afterwards."""
    db = _live_db(tmp_path, {"s1": n, "s2": n})
    con = init_db(db)
    con.execute("""UPDATE detection SET source='few-shot' WHERE id IN (SELECT detection_id FROM label)""")
    keep = [r[0] for r in con.execute(
        "SELECT MIN(l.id) FROM label l JOIN detection d ON d.id=l.detection_id JOIN frame f ON f.id=d.frame_id GROUP BY f.session")]
    con.execute(f"DELETE FROM label WHERE id NOT IN ({','.join(map(str, keep))})")   # one human answer per session
    import numpy as np
    gear, beam = np.ones(384, np.float32), np.r_[np.ones(192), -np.ones(192)].astype(np.float32)
    for did, source in con.execute("SELECT id, source FROM detection").fetchall():
        con.execute("INSERT INTO detection_embedding(detection_id, dimension, vector) VALUES (?, 384, ?)",
                    (did, (gear if source == "few-shot" else beam).tobytes()))
    con.commit()
    return con


def test_move_block_to_test_sets_gap_band_locks_and_drops_propagated_labels(tmp_path):
    cfg = _cfg(tmp_path)
    con = _session_with_suggestions(tmp_path)
    assign_splits(con)
    propagate(con, config=cfg)
    frames = [r[0] for r in con.execute("SELECT id FROM frame WHERE session='s1' ORDER BY frame_idx")]
    block = frames[10:15]
    assert con.execute(f"SELECT COUNT(*) FROM label l JOIN detection d ON d.id=l.detection_id WHERE l.source='propagated' "
                       f"AND d.frame_id IN ({','.join(map(str, block))})").fetchone()[0] == 5
    done = move_block_to_test(con, block, cfg)
    assert done["moved"] == 5 and done["gap"] == 4                      # 2 key frames (2 s) on each side
    splits = dict(con.execute("SELECT id, split FROM frame WHERE session='s1'").fetchall())
    assert [splits[i] for i in frames[8:17]] == ["gap"] * 2 + ["test"] * 5 + ["gap"] * 2
    assert con.execute(f"SELECT COUNT(*) FROM label l JOIN detection d ON d.id=l.detection_id WHERE l.source='propagated' "
                       f"AND d.frame_id IN ({','.join(map(str, block))})").fetchone()[0] == 0
    # labels on the far side of the moved block are still reached through it
    assert con.execute(f"SELECT COUNT(*) FROM label l JOIN detection d ON d.id=l.detection_id WHERE l.source='propagated' "
                       f"AND d.frame_id={frames[20]}").fetchone()[0] == 1
    assign_splits(con)                                                    # manual blocks never move back
    assert con.execute(f"SELECT COUNT(*) FROM frame WHERE split='test' AND split_locked={MANUAL_LOCK}").fetchone()[0] == 5
    with pytest.raises(ValueError, match="contiguous"):
        move_block_to_test(con, [frames[1], frames[3]], cfg)
    with pytest.raises(ValueError, match="one session"):
        s2 = con.execute("SELECT id FROM frame WHERE session='s2' LIMIT 1").fetchone()[0]
        move_block_to_test(con, [frames[1], s2], cfg)


@needs_models
def test_progress_and_suggested_block_reach_the_target(tmp_path):
    cfg = _cfg(tmp_path)
    con = _session_with_suggestions(tmp_path)
    prog = progress_of(con, cfg)
    assert not prog["summary"]["gear_16t"]["ok"]
    block = suggest_block(con, "gear_16t", cfg, need=4, max_frames=10)
    assert block and block["instances"] >= 4 and len(block["frame_ids"]) == 4
    move_block_to_test(con, block["frame_ids"], cfg)
    prog = progress_of(con, cfg)
    s = block["session"]
    c = prog["classes"]["gear_16t"][s]
    assert c["pending"] >= 3 and c["pending"] + c["clean"] >= 4      # waiting for human answers
    for fid in block["frame_ids"]:                                        # the user reviews the moved frames
        did = con.execute("SELECT id FROM detection WHERE frame_id=? AND source='few-shot'", (fid,)).fetchone()[0]
        confirm_detection(con, did, con.execute("SELECT id FROM part_class WHERE name='gear_16t'").fetchone()[0], config=cfg)
    prog = progress_of(con, cfg)
    assert prog["classes"]["gear_16t"][s]["clean"] >= 4


@needs_models
def test_build_refuses_small_test_split_and_release_rules(tmp_path):
    db = _live_db(tmp_path, {"s1": 25, "s2": 25})
    out = tmp_path / "retrain" / "live_small"
    with pytest.raises(SystemExit, match="test split too small"):
        build_live(db, out, None, base_weights=M0, replay_n=0, live_dir=tmp_path / "live", min_test=50)
    assert not out.exists()
    build_live(db, out, None, base_weights=M0, replay_n=0, live_dir=tmp_path / "live", min_test=10)
    con = init_db(db)
    locked = con.execute("SELECT COUNT(*) FROM frame WHERE split_locked=1").fetchone()[0]
    assert locked and release_dataset(con, out) == locked
    assert con.execute("SELECT COUNT(*) FROM frame WHERE split_locked=1").fetchone()[0] == 0
    # rebuilding over it works with --overwrite, and a zipped dataset can no longer be released / overwritten
    build_live(db, out, None, base_weights=M0, replay_n=0, live_dir=tmp_path / "live", min_test=10, overwrite=True,
               make_zip=True)
    with pytest.raises(ValueError, match="zipped"):
        release_dataset(init_db(db), out)
    with pytest.raises(SystemExit, match="Cannot overwrite"):
        build_live(db, out, None, base_weights=M0, replay_n=0, live_dir=tmp_path / "live", min_test=10, overwrite=True)


def test_whole_session_is_preferred_when_every_class_can_spare_it(tmp_path):
    cfg = {**_cfg(tmp_path), "live_min_instances": 5}
    db = _live_db(tmp_path, {"s1": 8, "s2": 8, "s3": 8})
    con = init_db(db)
    block = suggest_block(con, "gear_16t", cfg, need=4)
    assert block["kind"] == "session" and len(block["frame_ids"]) == 8      # whole session: no near-duplicates
    tight = suggest_block(con, "gear_16t", {**cfg, "live_min_sessions": 3}, need=4)
    assert tight["kind"] == "block" and len(tight["frame_ids"]) == 4         # cannot spare a session: block
