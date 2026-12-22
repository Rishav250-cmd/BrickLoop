"""Track propagation (Part B section 16): stop conditions, conflicts, background, undo, split, class names."""

import json

import numpy as np
import pytest

from core.config import load_config
from core.corrections import confirm_detection, correct_detection, undo_last_correction
from core.db import canonical_class_name, init_db
from core.propagation import propagate
from core.prototypes import PrototypeMemory

BASE = np.random.default_rng(1).normal(size=384).astype(np.float32)


def _vec(noise=0.0, seed=0):
    v = BASE + noise * np.random.default_rng(seed).normal(size=384).astype(np.float32)
    return v / np.linalg.norm(v)


@pytest.fixture
def scene(tmp_path):
    con = init_db(tmp_path / "hitl.db")
    cfg = {**load_config(), "prototypes_dir": str(tmp_path / "prototypes"), "db_path": str(tmp_path / "hitl.db")}
    PrototypeMemory().save(cfg["prototypes_dir"])
    gear = con.execute("INSERT INTO part_class(name, colour, status) VALUES ('black_gear', 'grey', 'LEARNING')").lastrowid
    cap = con.execute("INSERT INTO part_class(name, colour, status) VALUES ('yellow_cap', 'yellow', 'LEARNING')").lastrowid

    def frames(n, session="s1", t0=0, step=1.0, split=None):
        ids = []
        for i in range(n):
            t = t0 + i * step
            ids.append(con.execute(
                """INSERT INTO frame(video, frame_idx, image_path, source, session, captured_at, split)
                   VALUES (?, ?, 'x.jpg', 'camera', ?, ?, ?)""",
                (f"camera-{session}", int(t * 10), session, f"2026-12-22T12:{int(t) // 60:02d}:{t % 60:06.3f}",
                 split)).lastrowid)
        return ids

    def det(frame_id, x=100, vec=None, class_id=None, source="few-shot", track=None):
        class_id = gear if class_id is None and source == "few-shot" else class_id
        did = con.execute("""INSERT INTO detection(frame_id, track_id, class_id, confidence, bbox, polygon, source)
                             VALUES (?, ?, ?, 0.9, ?, NULL, ?)""",
                          (frame_id, track, class_id, json.dumps([x, 100, x + 40, 140]), source)).lastrowid
        v = _vec() if vec is None else vec
        con.execute("INSERT INTO detection_embedding(detection_id, dimension, vector) VALUES (?, 384, ?)",
                    (did, v.astype(np.float32).tobytes()))
        return did

    con.commit()
    return {"con": con, "cfg": cfg, "gear": gear, "cap": cap, "frames": frames, "det": det}


def _propagated(con):
    return {r[0]: (r[1], r[2]) for r in con.execute(
        "SELECT detection_id, class_id, propagated_from FROM label WHERE source='propagated'")}


def test_propagates_forward_and_backward_from_one_answer(scene):
    con, det = scene["con"], scene["det"]
    f = scene["frames"](7)
    dets = [det(fid, x=100 + 2 * i, vec=_vec(0.05, i)) for i, fid in enumerate(f)]
    confirm_detection(con, dets[3], scene["gear"], config=scene["cfg"])
    human = con.execute("SELECT id FROM label WHERE detection_id=? AND source='human'", (dets[3],)).fetchone()[0]
    stats = propagate(con, config=scene["cfg"])
    prop = _propagated(con)
    assert set(prop) == set(dets) - {dets[3]} and stats["labels"] == 6
    assert all(v == (scene["gear"], human) for v in prop.values())
    assert con.execute("SELECT COUNT(*) FROM label WHERE source='propagated' AND verified=1").fetchone()[0] == 0
    assert con.execute("SELECT n_verified FROM part_class WHERE id=?", (scene["gear"],)).fetchone()[0] == 1


def test_stops_at_low_iou_and_low_similarity(scene):
    con, det = scene["con"], scene["det"]
    f = scene["frames"](6)
    a = det(f[0]); b = det(f[1])
    det(f[2], x=400)                                  # jumped: IoU with the previous position < 0.3
    det(f[3], x=400)
    c = det(f[4]); d = det(f[5])                      # back in place after 2 missed key frames
    confirm_detection(con, a, scene["gear"], config=scene["cfg"])
    propagate(con, config=scene["cfg"])
    assert set(_propagated(con)) == {b, c, d}       # the 400-px boxes never get the label

    con.execute("DELETE FROM label")
    f1 = scene["frames"](7, session="s1b")
    a1 = det(f1[0]); b1 = det(f1[1])
    jumped = [det(fid, x=400) for fid in f1[2:5]]   # 3 key frames away: track broken
    late = det(f1[5])
    confirm_detection(con, a1, scene["gear"], config=scene["cfg"])
    propagate(con, ["s1b"], config=scene["cfg"])
    assert set(_propagated(con)) == {b1} and late not in _propagated(con)

    con.execute("DELETE FROM label")
    other = np.random.default_rng(9).normal(size=384).astype(np.float32)
    f2 = scene["frames"](4, session="s2")
    x0 = det(f2[0]); x1 = det(f2[1]); det(f2[2], vec=other); det(f2[3], vec=other)
    confirm_detection(con, x0, scene["gear"], config=scene["cfg"])
    propagate(con, ["s2"], config=scene["cfg"])
    assert set(_propagated(con)) == {x1}            # similarity < 0.85: not the answered object


def test_gap_of_more_than_two_key_frames_stops(scene):
    con, det = scene["con"], scene["det"]
    f = scene["frames"](8)
    a = det(f[0]); b = det(f[1])
    # frames 2, 3, 4 have no detection of the object (3 consecutive misses)
    late = det(f[5])
    confirm_detection(con, a, scene["gear"], config=scene["cfg"])
    propagate(con, config=scene["cfg"])
    assert set(_propagated(con)) == {b} and late not in _propagated(con)


def test_time_jump_stops_and_test_frames_stay_human_only(scene):
    con, det = scene["con"], scene["det"]
    f = scene["frames"](3) + scene["frames"](2, t0=30)             # 28 s pause between key frames 2 and 3
    d = [det(fid) for fid in f]
    confirm_detection(con, d[0], scene["gear"], config=scene["cfg"])
    propagate(con, config=scene["cfg"])
    assert set(_propagated(con)) == {d[1], d[2]}

    # test / gap frames never get propagated labels, but the walk passes through them, also when the only
    # answer sits in the test block
    g = (scene["frames"](3, session="s3", split="train") + scene["frames"](2, session="s3", t0=3, split="gap")
         + scene["frames"](2, session="s3", t0=5, split="test"))
    e = [det(fid) for fid in g]
    confirm_detection(con, e[6], scene["gear"], config=scene["cfg"])        # answered on a test frame only
    propagate(con, ["s3"], config=scene["cfg"])
    assert set(_propagated(con)) & set(e) == {e[0], e[1], e[2]}


def test_conflicting_human_answer_stops_and_nearest_answer_wins(scene):
    con, det = scene["con"], scene["det"]
    f = scene["frames"](7)
    d = [det(fid) for fid in f]
    confirm_detection(con, d[0], scene["gear"], config=scene["cfg"])
    correct_detection(con, d[3], kind="relabel", class_id=scene["cap"], config=scene["cfg"])   # user: yellow_cap
    propagate(con, config=scene["cfg"])
    prop = _propagated(con)
    assert prop[d[1]][0] == scene["gear"] and prop[d[2]][0] == scene["cap"]   # nearer answer wins
    assert prop[d[4]][0] == prop[d[6]][0] == scene["cap"]                    # gear never passes the cap answer
    assert d[0] not in prop and d[3] not in prop


def test_not_a_part_propagates_as_background(scene):
    con, det = scene["con"], scene["det"]
    f = scene["frames"](4)
    d = [det(fid, source="model", class_id=None) for fid in f]            # novelty proposals
    correct_detection(con, d[1], kind="not-a-part", config=scene["cfg"])
    stats = propagate(con, config=scene["cfg"])
    assert stats["background"] == 3
    assert {r[0] for r in con.execute("SELECT detection_id FROM propagated_background")} == {d[0], d[2], d[3]}


def test_undo_removes_propagated_labels_and_background(scene):
    con, det, cfg = scene["con"], scene["det"], scene["cfg"]
    f = scene["frames"](5)
    d = [det(fid, source="model", class_id=None) for fid in f]
    correct_detection(con, d[2], kind="relabel", class_id=scene["gear"], config=cfg)      # label a proposal
    propagate(con, config=cfg)
    assert len(_propagated(con)) == 4
    assert undo_last_correction(con, config=cfg)
    assert _propagated(con) == {}
    correct_detection(con, d[2], kind="not-a-part", config=cfg)
    propagate(con, config=cfg)
    assert con.execute("SELECT COUNT(*) FROM propagated_background").fetchone()[0] == 4
    assert undo_last_correction(con, config=cfg)
    assert con.execute("SELECT COUNT(*) FROM propagated_background").fetchone()[0] == 0


def test_human_answer_on_a_propagated_detection_becomes_human(scene):
    con, det, cfg = scene["con"], scene["det"], scene["cfg"]
    f = scene["frames"](3)
    d = [det(fid) for fid in f]
    confirm_detection(con, d[0], scene["gear"], config=cfg)
    propagate(con, config=cfg)
    confirm_detection(con, d[2], scene["gear"], config=cfg)
    row = con.execute("SELECT source, verified, propagated_from FROM label WHERE detection_id=?", (d[2],)).fetchone()
    assert tuple(row) == ("human", 1, None)
    propagate(con, config=cfg)
    assert set(_propagated(con)) == {d[1]}


def test_test_frames_need_human_answers():
    from tests.test_live_retrain import CTX, _obj
    from train.live_dataset import audit_frame

    prop = _obj(1, class_id=9, source="few-shot", name="gear_16t", status="LEARNING", prop_class=9)
    train = audit_frame([prop], allow_propagated=True, **CTX)
    test = audit_frame([prop], allow_propagated=False, **CTX)
    assert train["reason"] is None and train["new"] == {"gear_16t": 1} and train["new_propagated"] == {"gear_16t": 1}
    assert test["reason"] == "unconfirmed suggestion"


def test_canonical_class_names():
    existing = ["friction_pin_2L", "L_beam_2x4_black", "black_gear"]
    assert canonical_class_name("Black Gear", existing) == "black_gear"
    assert canonical_class_name("Brown_Cylinder") == "brown_cylinder"
    assert canonical_class_name("  red  cylinder ") == "red_cylinder"
    assert canonical_class_name("Friction_Pin_2L", existing) == "friction_pin_2L"       # model names unchanged
    assert canonical_class_name("L_beam_2x4_black", existing) == "L_beam_2x4_black"


def test_auto_detection_on_an_answered_object_gets_no_label():
    from tests.test_live_retrain import CTX, _obj
    from train.live_dataset import audit_frame

    cyl = _obj(1, class_id=9, source="few-shot", name="gear_16t", status="LEARNING", prop_class=9, bbox="[0, 0, 10, 40]")
    misread = _obj(2, name="beam_1x5_yellow", confidence=0.7, bbox="[1, 0, 10, 41]")      # same object, model class
    elsewhere = _obj(3, name="beam_1x5_yellow", confidence=0.9, bbox="[50, 50, 90, 60]")
    out = audit_frame([cyl, misread, elsewhere], **CTX)
    assert out["reason"] is None and out["superseded"] == 1
    assert sorted(n for n, _ in out["labels"]) == ["beam_1x5_yellow", "gear_16t"]
