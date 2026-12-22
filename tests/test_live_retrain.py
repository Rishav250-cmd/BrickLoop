"""Live step L3: dataset from live labels, data rule, clean-frame rule, class order, hot reload, live gate."""

import json
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from core.config import PROJECT_ROOT
from core.db import init_db
from train.gate import NAMES
from train.gate_live import (decision_live, evaluate_rows, live_test_rows, promote_live, rollback,
                             stability_key)
from train.live_dataset import audit_frame, build_live, class_list

M0 = PROJECT_ROOT / "data/weights/m0.pt"
V4 = PROJECT_ROOT / "data/weights/v4.pt"
FRAMES = PROJECT_ROOT / "data/annotations/ezyZip-2/train/images"
needs_models = pytest.mark.skipif(not (M0.exists() and V4.exists()), reason="needs data/weights/m0.pt and v4.pt")


# ---------------------------------------------------------------- class order
def test_new_classes_are_appended_and_old_ids_never_change():
    base = ["a", "b", "c"]
    names = class_list(base, ["gear_16t", "b", "cap"])
    assert names == ["a", "b", "c", "gear_16t", "cap"]
    assert [names.index(n) for n in base] == [0, 1, 2]


# ---------------------------------------------------------------- clean-frame rule
def _obj(i, **kw):
    row = {"id": i, "class_id": 1, "confidence": 0.9, "bbox": "[0, 0, 10, 10]", "polygon": None, "source": "model",
           "name": "beam_1x5_yellow", "status": "AUTO", "label_class": None, "label_polygon": None,
           "last_correction": None, "dimension": None, "vector": None}
    row.update(kw)
    return row


CTX = dict(names=["beam_1x5_yellow", "gear_16t"], base_names=["beam_1x5_yellow"], new_classes={"gear_16t"},
           class_names={1: "beam_1x5_yellow", 9: "gear_16t", 10: "other_new"}, cluster_status={7: "ignored", 8: "asked"},
           suppression=np.zeros((0, 4), np.float32), suppress_threshold=0.85, known_conf=0.5, blur_threshold=0.47)


def test_clean_frame_rule():
    verified = _obj(1, class_id=9, source="few-shot", name="gear_16t", status="LEARNING", label_class=9)
    known = _obj(2, bbox="[100, 100, 140, 120]")
    ok = audit_frame([verified, known], **CTX)
    assert ok["reason"] is None and ok["new"] == {"gear_16t": 1}
    assert sorted(n for n, _ in ok["labels"]) == ["beam_1x5_yellow", "gear_16t"]

    # ignored background proposal and a "Not a part" answer are accounted for (the latter: hard negative, no label)
    ok = audit_frame([verified, _obj(7, class_id=None, name=None, status=None), _obj(3, last_correction="not-a-part")], **CTX)
    assert ok["reason"] is None and ok["hard_negatives"] == 1 and len(ok["labels"]) == 1

    reject = {
        "unconfirmed suggestion": _obj(4, class_id=9, source="few-shot", name="gear_16t", status="LEARNING"),
        "open novel proposal": _obj(8, class_id=None, name=None, status=None),
        "low-confidence detection": _obj(5, confidence=0.3),
        "unverified detection of LEARNING class": _obj(6, class_id=9, name="gear_16t", status="LEARNING"),
        "verified label of a new class not exported (other_new)": _obj(11, class_id=10, label_class=10),
    }
    for reason, bad in reject.items():
        assert audit_frame([verified, bad], **CTX)["reason"] == reason
    assert audit_frame([verified], blur=0.9, **CTX)["reason"] == "blurred"

    # a confident detection that looks like a suppressed "Not a part" is a hard negative, not a label
    vec = np.array([1, 0, 0, 0], np.float32)
    ctx = dict(CTX, suppression=vec[None])
    sup = _obj(12, dimension=4, vector=vec.tobytes())
    out = audit_frame([verified, sup], **ctx)
    assert out["reason"] is None and out["hard_negatives"] == 1 and len(out["labels"]) == 1


# ---------------------------------------------------------------- synthetic live DB
def _live_db(tmp_path, per_session: dict[str, int], name="gear_16t"):
    """Camera key frames with one verified gear each (+ one confident AUTO beam), 1 s apart."""
    con = init_db(tmp_path / "hitl.db")
    cid = con.execute("INSERT INTO part_class(name, colour, status) VALUES (?, 'red', 'LEARNING')", (name,)).lastrowid
    beam = con.execute("SELECT id FROM part_class WHERE name='beam_1x5_yellow'").fetchone()[0]
    img_dir = tmp_path / "frames"
    img_dir.mkdir(exist_ok=True)
    t0 = datetime(2026, 12, 22, 12, 0, 0)
    for s_i, (session, n) in enumerate(per_session.items()):
        for i in range(n):
            image = np.full((240, 320, 3), 60 + s_i * 40, np.uint8)
            cv2.circle(image, (100 + i, 120), 20, (0, 0, 200), -1)
            cv2.rectangle(image, (200, 60), (290, 80), (0, 220, 220), -1)
            path = img_dir / f"{session}_{i:04d}.jpg"
            cv2.imwrite(str(path), image)
            fid = con.execute(
                """INSERT INTO frame(video, frame_idx, image_path, blur_score, source, session, captured_at, roi)
                   VALUES (?, ?, ?, 0.1, 'camera', ?, ?, ?)""",
                (f"camera-{session}", i, str(path), session, (t0 + timedelta(hours=s_i, seconds=i)).isoformat(),
                 json.dumps([0.0, 0.0, 1.0, 1.0]))).lastrowid
            gear = [[80 + i, 100], [120 + i, 100], [120 + i, 140], [80 + i, 140]]
            did = con.execute("""INSERT INTO detection(frame_id, class_id, confidence, bbox, polygon, source)
                                 VALUES (?, ?, 0.8, ?, ?, 'few-shot')""",
                              (fid, cid, json.dumps([80 + i, 100, 120 + i, 140]), json.dumps(gear))).lastrowid
            con.execute("INSERT INTO label(detection_id, class_id, polygon, verified) VALUES (?, ?, ?, 1)",
                        (did, cid, json.dumps(gear)))
            con.execute("""INSERT INTO detection(frame_id, class_id, confidence, bbox, polygon, source)
                           VALUES (?, ?, 0.9, '[200, 60, 290, 80]', '[[200,60],[290,60],[290,80],[200,80]]', 'model')""",
                        (fid, beam))
    con.commit()
    con.close()
    return tmp_path / "hitl.db"


@needs_models
def test_data_rule_refuses_and_says_what_is_missing(tmp_path, capsys):
    db = _live_db(tmp_path, {"s1": 20})
    out = tmp_path / "retrain" / "too_few"
    with pytest.raises(SystemExit) as err:
        build_live(db, out, ["gear_16t"], base_weights=M0, replay_n=0, live_dir=tmp_path / "live")
    message = str(err.value)
    assert "Data rule not met" in message and "more train instances" in message and "1 more session" in message
    assert not out.exists()
    assert "FAIL" in capsys.readouterr().out


@needs_models
def test_live_dataset_build_class_ids_splits_and_zip(tmp_path):
    db = _live_db(tmp_path, {"s1": 25, "s2": 25})
    out = tmp_path / "retrain" / "live_ok"
    m = build_live(db, out, None, base_weights=M0, replay_n=6, live_dir=tmp_path / "live", make_zip=True, min_test=10)
    names = yaml.safe_load((out / "data.yaml").read_text())["names"]
    assert names[:7] == m["base_names"] and names[7] == "gear_16t" and m["data_rule"]["passed"]
    new_id = names.index("gear_16t")
    train_files = {p.stem for p in (out / "train/labels").glob("live_*.txt")}
    assert any(p.endswith("_dup1") for p in train_files) and any(p.endswith("_aug") for p in train_files)
    ids = {int(l.split()[0]) for p in (out / "train/labels").glob("live_*.txt") for l in p.read_text().splitlines()}
    assert new_id in ids and ids <= {new_id, names.index("beam_1x5_yellow")}
    assert list((out / "val/images").glob("*.jpg")), "15% of the new-class frames are Ultralytics val"
    assert len(list((out / "train/images").glob("replay_*.jpg"))) == 6
    # test frames: separate folder, never in train/val nor in the zip
    test_dir = Path(m["live_test_dir"])
    test_ids = {(t["session"], t["frame_id"]) for t in m["test"]}
    assert test_ids and {s for s, _ in test_ids} == {"s1", "s2"}
    used = {f["frame_id"] for f in m["frames"]}
    assert not used & {fid for _, fid in test_ids}
    with zipfile.ZipFile(m["zip"]) as z:
        assert not [n for n in z.namelist() if "test_" in Path(n).name]
    assert len(list((test_dir / "images").glob("*.jpg"))) == len(m["test"])
    # frames used by an export keep their split afterwards
    con = init_db(db)
    assert con.execute("SELECT COUNT(*) FROM frame WHERE split_locked=1").fetchone()[0] == len(used) + len(test_ids)


# ---------------------------------------------------------------- hot model reload
@needs_models
@pytest.mark.skipif(not FRAMES.exists(), reason="needs data/annotations/ezyZip-2")
def test_worker_picks_up_reload_flag(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()
    for path in sorted(FRAMES.glob("*.jpg"))[:5]:
        (frames / path.name).symlink_to(path)
    out = tmp_path / "live"
    proc = subprocess.Popen([sys.executable, "-m", "core.camera_worker", "--source", str(frames), "--loop",
                             "--weights", str(V4), "--analysis", "off", "--out", str(out), "--max-fps", "10",
                             "--max-frames", "2000"], cwd=PROJECT_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True)
    status_path = out / "latest/status.json"

    def model_name():
        try:
            return json.loads(status_path.read_text()).get("model_name")
        except (OSError, ValueError):
            return None

    try:
        deadline = time.time() + 120
        while model_name() != "v4" and time.time() < deadline:
            time.sleep(0.5)
        assert model_name() == "v4"
        (out / "reload.flag").write_text(json.dumps({"weights": "data/weights/m0.pt"}))
        deadline = time.time() + 60
        while model_name() != "m0" and time.time() < deadline:
            time.sleep(0.5)
        assert model_name() == "m0", "worker did not swap the model"
        assert not (out / "reload.flag").exists()
    finally:
        (out / "stop.flag").write_text("stop")
        try:
            log = proc.communicate(timeout=60)[0]
        except subprocess.TimeoutExpired:
            proc.kill()
            log = proc.communicate()[0]
    assert "model reloaded: m0.pt" in log


# ---------------------------------------------------------------- live gate
def _m(p, r, gt=20):
    tp = round(r * gt)
    fp = round(tp / p) - tp if p else 0
    return {"precision": p, "recall": r, "tp": tp, "fp": fp, "fn": gt - tp, "gt": gt}


def _metrics(new_pr=(1.0, 1.0), old=(0.98, 0.97), sessions=None):
    names = ["beam", "gear"]
    n = len(names)
    conf = np.zeros((n + 1, n + 1), int)
    conf[1, 1] = 20
    sessions = sessions or {"s1": new_pr, "s2": new_pr}
    live = {"beam": _m(*old), "gear": _m(*new_pr), "_names": names, "_confusion": conf.tolist(), "_frames": 10,
            "_groups": {f"live:{s}": {"frames": 5, "beam": _m(*old, gt=10), "gear": _m(*pr, gt=10)} for s, pr in sessions.items()}}
    held = {"beam": _m(*old), "gear": None, "_names": names, "_confusion": conf.tolist(), "_frames": 193, "_groups": {}}
    return {"live": live, "heldout": held}


def test_live_gate_decision_rules_and_stability():
    base = _metrics(old=(0.98, 0.97))
    first = decision_live(_metrics(), base, ["gear"], prior_passes=0)
    assert first["current_pass"] and not first["passed"] and first["stability_count"] == 1
    assert first["new_class"] == stability_key(["gear"]) and set(first["per_session"]["gear"]) == {"s1", "s2"}
    second = decision_live(_metrics(), base, ["gear"], prior_passes=1)
    assert second["passed"] and not second["reasons"]
    weak_session = decision_live(_metrics(sessions={"s1": (1.0, 1.0), "s2": (1.0, 0.8)}), base, ["gear"], 1)
    assert not weak_session["passed"] and any("session s2" in r for r in weak_session["reasons"])
    old_drop = decision_live(_metrics(old=(0.98, 0.90)), base, ["gear"], 1)
    assert any("beam recall dropped" in r and "heldout" in r for r in old_drop["reasons"])
    assert any("beam recall dropped" in r and "on live" in r for r in old_drop["reasons"])


@needs_models
@pytest.mark.skipif(not FRAMES.exists(), reason="needs data/annotations/ezyZip-2")
def test_gate_with_live_test_split(tmp_path):
    """ezyZip-2 held-out frames as two 'camera sessions'; the blue pin plays the new class (v4 knows it, M0 not)."""
    folder = PROJECT_ROOT / "data/annotations/ezyZip-2"
    gt_names = yaml.safe_load((folder / "data.yaml").read_text())["names"]
    gt_names = [gt_names[i] for i in sorted(gt_names)] if isinstance(gt_names, dict) else list(gt_names)
    test_dir = tmp_path / "live_test"
    (test_dir / "images").mkdir(parents=True)
    (test_dir / "labels").mkdir()
    for i, image in enumerate(sorted(FRAMES.glob("*.jpg"))[-6:]):
        stem = f"test_{'sA' if i < 3 else 'sB'}_{i:06d}"
        (test_dir / "images" / f"{stem}.jpg").symlink_to(image)
        lines = [l.split() for l in (folder / "train/labels" / f"{image.stem}.txt").read_text().splitlines() if l.strip()]
        (test_dir / "labels" / f"{stem}.txt").write_text(
            "\n".join(" ".join([str(NAMES.index(gt_names[int(v[0])]))] + v[1:]) for v in lines) + "\n")
    rows = live_test_rows(test_dir, NAMES)
    assert {r[0] for r in rows} == {"live:sA", "live:sB"}
    cand = {"live": evaluate_rows(str(V4), rows, NAMES), "heldout": evaluate_rows(str(V4), rows[:2], NAMES)}
    base = {"live": evaluate_rows(str(M0), rows, NAMES), "heldout": evaluate_rows(str(M0), rows[:2], NAMES)}
    assert base["live"]["long_friction_pin_3L"] is None                     # M0 has no blue pin
    assert cand["live"]["long_friction_pin_3L"]["gt"] > 0
    d = decision_live(cand, base, ["long_friction_pin_3L"], prior_passes=1)
    assert set(d["per_session"]["long_friction_pin_3L"]) == {"sA", "sB"}
    assert "long_friction_pin_3L" in d["confusion"]
    assert all("dropped" not in r or "on" in r for r in d["reasons"])


def test_promote_and_roll_back(tmp_path):
    con = init_db(tmp_path / "hitl.db")
    con.execute("INSERT INTO part_class(name, colour, status) VALUES ('gear', 'red', 'LEARNING')")
    row = con.execute("INSERT INTO model_version(weights_path, metrics_json) VALUES (?, '{}')",
                      (str(PROJECT_ROOT / "data/weights/v5b.pt"),)).lastrowid
    con.commit()
    cfg = tmp_path / "config.yaml"
    cfg.write_text("weights: data/weights/best.pt\ncurrent_model: data/weights/v4.pt\nlive_roi: {}\n")
    cand = {"live": {"gear": {"precision": 0.97, "recall": 0.96}}}
    promote_live(con, row, cand, ["gear"], cfg, tmp_path / "live", "data/weights/v4.pt")
    assert "current_model: data/weights/v5b.pt" in cfg.read_text() and "live_roi: {}" in cfg.read_text()
    assert con.execute("SELECT status FROM part_class WHERE name='gear'").fetchone()[0] == "AUTO"
    assert json.loads((tmp_path / "live/reload.flag").read_text()) == {"weights": "data/weights/v5b.pt"}
    done = rollback(con, cfg, tmp_path / "live")
    assert done["restored"] == "data/weights/v4.pt" and "current_model: data/weights/v4.pt" in cfg.read_text()
    assert con.execute("SELECT status FROM part_class WHERE name='gear'").fetchone()[0] == "LEARNING"
    assert json.loads((tmp_path / "live/reload.flag").read_text()) == {"weights": "data/weights/v4.pt"}
    assert rollback(con, cfg, tmp_path / "live") is None


# ---------------------------------------------------------------- retroactive answers + pending answers
@needs_models
def test_answers_apply_retroactively_and_pending_frames_clear(tmp_path):
    from core.config import load_config
    from core.live import answer_pending_frame
    from core.novelty import NoveltyDetector
    from core.prototypes import PrototypeMemory
    from train.live_dataset import pending_frames

    db = _live_db(tmp_path, {"s1": 10})          # frames 0-4 train, 5-7 gap, 8-9 test
    con = init_db(db)
    frames = [r["id"] for r in con.execute("SELECT id FROM frame ORDER BY frame_idx")][:4]
    rng = np.random.default_rng(0)

    def proposal(fid, bbox, vec=None, source="model", class_id=None):
        did = con.execute("""INSERT INTO detection(frame_id, class_id, confidence, bbox, polygon, source)
                             VALUES (?, ?, 0.9, ?, NULL, ?)""", (fid, class_id, json.dumps(bbox), source)).lastrowid
        vec = rng.normal(size=384).astype(np.float32) if vec is None else vec
        con.execute("INSERT INTO detection_embedding(detection_id, dimension, vector) VALUES (?, 384, ?)", (did, vec.tobytes()))
        return did, vec

    bolt, bolt_vec = proposal(frames[0], [10, 10, 40, 40])                 # old frame: never shown to the user
    member, _ = proposal(frames[1], [10, 10, 40, 40])                      # member of a novelty cluster
    con.execute("INSERT INTO novel_cluster(id, n_members, example_detection_ids, status) VALUES (5, 1, ?, 'asked')",
                (json.dumps([member]),))
    gear = con.execute("SELECT id FROM part_class WHERE name='gear_16t'").fetchone()[0]
    sugg, _ = proposal(frames[2], [150, 150, 180, 180], source="few-shot", class_id=gear)
    stray, _ = proposal(frames[3], [250, 200, 280, 230])
    con.commit()
    cfg = {**load_config(), "cache_dir": str(tmp_path / "cache"), "prototypes_dir": str(tmp_path / "prototypes")}
    PrototypeMemory().save(cfg["prototypes_dir"])

    pending = {p["frame"]["id"]: p for p in pending_frames(con, cfg, base_weights=M0)}
    assert set(pending) == set(frames)
    assert pending[frames[1]]["blockers"][0]["cluster_id"] == 5
    assert pending[frames[2]]["reason"] == "unconfirmed suggestion"

    # "Not a part" given later: the bolt's feature enters the ignore memory, cluster 5 is ignored in the DB
    image = cv2.cvtColor(cv2.imread(con.execute("SELECT image_path FROM frame WHERE id=?", (frames[0],)).fetchone()[0]),
                         cv2.COLOR_BGR2RGB)
    memory = PrototypeMemory()
    memory.add_ignore(NoveltyDetector._combined_feature(image, {"bbox": [10, 10, 40, 40], "polygon": None}, bolt_vec.copy()))
    memory.save(cfg["prototypes_dir"])
    con.execute("UPDATE novel_cluster SET status='ignored' WHERE id=5")
    con.commit()
    pending = {p["frame"]["id"]: p for p in pending_frames(con, cfg, base_weights=M0)}
    assert frames[0] not in pending and frames[1] not in pending          # applied to past frames
    assert set(pending) == {frames[2], frames[3]}

    # one-click answers clear the rest
    assert answer_pending_frame(con, pending[frames[2]]["blockers"], "confirm", config=cfg)["confirmed"] == 1
    assert answer_pending_frame(con, pending[frames[3]]["blockers"], "not_a_part", config=cfg)["not_a_part"] == 1
    assert pending_frames(con, cfg, base_weights=M0) == []
    assert con.execute("SELECT verified FROM label WHERE detection_id=?", (sugg,)).fetchone()[0] == 1
    assert con.execute("SELECT kind FROM correction WHERE detection_id=?", (stray,)).fetchone()[0] == "not-a-part"


def test_known_class_detection_matching_not_a_part_is_a_hard_negative():
    verified = _obj(1, class_id=9, source="few-shot", name="gear_16t", status="LEARNING", label_class=9)
    bolt_as_pin = _obj(2, name="beam_1x5_yellow", confidence=0.7)
    out = audit_frame([verified, bolt_as_pin], background_ids={2}, **CTX)
    assert out["reason"] is None and out["hard_negatives"] == 1 and [n for n, _ in out["labels"]] == ["gear_16t"]
