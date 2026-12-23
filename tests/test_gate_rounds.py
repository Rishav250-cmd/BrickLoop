"""Gate rounds: new classes by name, stability per (new-class set, dataset), provisional never auto-deploys."""

import json
import sys

import pytest

import train.gate as gate
import train.gate_live as gate_live
from core.db import init_db
from train.gate import NAMES, choose_test, new_class_names, prior_consecutive_passes, stability_key_for
from train.gate_live import stability_key

from tests.test_live_retrain import _metrics

LIVE = ["yellow_cap", "black_gear", "red_cylinder", "yellow_pen", "brown_cylinder"]


# ---------------------------------------------------------------- new classes by name
def test_new_classes_are_found_by_name_not_by_id():
    v4 = NAMES                                            # 8 classes
    v5 = NAMES + LIVE                                     # 13: the 5 live classes appended
    assert new_class_names(v5, v4) == LIVE
    shuffled = list(reversed(v4))                         # other id order, same names: nothing new
    assert new_class_names(shuffled, v4) == []
    m0 = [n for n in NAMES if n != "long_friction_pin_3L"]
    assert new_class_names(v4, m0) == ["long_friction_pin_3L"]
    assert choose_test(LIVE, {"source": "live"}) == "live+heldout"
    assert choose_test(LIVE, None) == "live+heldout"      # classes the 193 video frames have no labels for
    assert choose_test(["long_friction_pin_3L"], {}) == "heldout"
    with pytest.raises(SystemExit):
        choose_test([], {})


def test_gate_main_routes_live_classes_to_the_live_gate(tmp_path, monkeypatch):
    con = init_db(tmp_path / "hitl.db")
    manifest = tmp_path / "retrain/live_gear1/manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"source": "live", "base_model": "data/weights/v4.pt", "names": NAMES + LIVE,
                                    "new_classes": LIVE}))
    weights = str((tmp_path / "v5a.pt").resolve())
    con.execute("INSERT INTO model_version(weights_path, metrics_json) VALUES (?, ?)",
                (weights, json.dumps({"registration": {"dataset_manifest": str(manifest)}})))
    con.commit()
    cfg = tmp_path / "config.yaml"
    cfg.write_text((gate.ROOT / "config.yaml").read_text())
    monkeypatch.setattr(gate, "model_class_names", lambda w: NAMES + LIVE if "v5a" in str(w) else NAMES)
    calls = []
    monkeypatch.setattr(gate_live, "run", lambda *a, **k: calls.append((a, k)))
    monkeypatch.setattr(sys, "argv", ["gate.py", "--model", weights, "--baseline", "data/weights/v4.pt",
                                      "--db", str(tmp_path / "hitl.db"), "--config", str(cfg)])
    gate.main()                                           # default --test auto
    assert len(calls) == 1 and calls[0][0][1].endswith("data/weights/v4.pt")
    monkeypatch.setattr(sys, "argv", sys.argv + ["--test", "heldout"])
    with pytest.raises(SystemExit, match="no labels"):     # the old 8-class gate refuses live classes
        gate.main()


# ---------------------------------------------------------------- stability per round
def _row(con, weights, dataset, decision):
    metrics = {"registration": {"dataset_snapshot": f"/x/data/retrain/{dataset}"}, "decision": decision}
    return con.execute("INSERT INTO model_version(weights_path, metrics_json) VALUES (?, ?)",
                       (weights, json.dumps(metrics))).lastrowid


def test_stability_counts_only_the_same_class_set_and_dataset(tmp_path):
    con = init_db(tmp_path / "hitl.db")
    # the earlier blue-pin round, stored before stability keys existed (v3 failed only on stability, v4 passed)
    _row(con, "v3.pt", "v3_clean", {"new_class": "long_friction_pin_3L", "current_pass": True})
    _row(con, "v4.pt", "v3_clean", {"new_class": "long_friction_pin_3L", "current_pass": True})
    key = stability_key(LIVE, "live_gear1")
    assert key == stability_key_for(LIVE, "live_gear1") == ",".join(sorted(LIVE)) + "@live_gear1"
    v5a = _row(con, "v5a.pt", "live_gear1", None)
    assert prior_consecutive_passes(con, v5a, key=key) == 0          # v3/v4 never count for the live round
    con.execute("UPDATE model_version SET metrics_json=? WHERE id=?", (json.dumps(
        {"registration": {"dataset_snapshot": "/x/data/retrain/live_gear1"},
         "decision": {"stability_key": key, "current_pass": True}}), v5a))
    v5b = _row(con, "v5b.pt", "live_gear1", None)
    assert prior_consecutive_passes(con, v5b, key=key) == 1          # v5a then v5b = 2/2
    other = _row(con, "v6.pt", "live_gear2", None)                   # same classes, new dataset: starts over
    assert prior_consecutive_passes(con, other, key=stability_key(LIVE, "live_gear2")) == 0
    v4_regate = _row(con, "v4b.pt", "v3_clean", None)                # the blue-pin round still counts its own
    assert prior_consecutive_passes(con, v4_regate, key=stability_key_for(["long_friction_pin_3L"], "v3_clean")) == 2


# ---------------------------------------------------------------- provisional never auto-deploys
def test_provisional_pass_is_never_deployed_without_approve(tmp_path, monkeypatch):
    con = init_db(tmp_path / "hitl.db")
    con.execute("INSERT INTO part_class(name, colour, status) VALUES ('gear', 'red', 'LEARNING')")
    retrain = tmp_path / "retrain/round1"
    for d in ("round1_live_test", "round1_provisional_test"):
        (tmp_path / "retrain" / d / "images").mkdir(parents=True)
    retrain.mkdir(parents=True)
    (retrain / "manifest.json").write_text(json.dumps({
        "source": "live", "names": ["beam", "gear"], "new_classes": ["gear"], "base_model": "/x/base.pt",
        "live_test_dir": str(tmp_path / "retrain/round1_live_test"),
        "provisional_test": {"dir": str(tmp_path / "retrain/round1_provisional_test")}, "data_rule": {"passed": True}}))
    registration = {"registration": {"dataset_manifest": str(retrain / "manifest.json"),
                                     "dataset_snapshot": str(retrain)}}
    key = stability_key(["gear"], "round1")
    con.execute("INSERT INTO model_version(weights_path, metrics_json) VALUES ('/x/v5a.pt', ?)",
                (json.dumps({**registration, "decision": {"stability_key": key, "current_pass": True}}),))
    con.execute("INSERT INTO model_version(weights_path, metrics_json) VALUES ('/x/v5b.pt', ?)", (json.dumps(registration),))
    con.commit()
    con.close()
    cfg = tmp_path / "config.yaml"
    cfg.write_text("weights: data/weights/best.pt\ncurrent_model: data/weights/v4.pt\n")

    def fake_eval(model_path, names, *args, **kwargs):
        m = _metrics()
        m["provisional"] = m["live"]
        m["model_names"] = ["beam", "gear"] if "v5b" in str(model_path) else ["beam"]
        return m
    monkeypatch.setattr(gate_live, "evaluate_live", fake_eval)
    result = gate_live.run("/x/v5b.pt", "/x/base.pt", tmp_path / "hitl.db", cfg, live_dir=tmp_path / "live", gate_dir=tmp_path / "gate")
    d = result["decision"]
    assert d["passed"] and d["provisional"] and d["stability_count"] == 2 and not result["promoted"]
    assert cfg.read_text() == "weights: data/weights/best.pt\ncurrent_model: data/weights/v4.pt\n"
    assert not (tmp_path / "live/reload.flag").exists()
    con = init_db(tmp_path / "hitl.db")
    assert con.execute("SELECT status FROM part_class WHERE name='gear'").fetchone()[0] == "LEARNING"
    gate_result, deployed = con.execute("SELECT gate_result, deployed_at FROM model_version WHERE weights_path='/x/v5b.pt'").fetchone()
    assert gate_result.startswith("PROVISIONAL pass") and deployed is None
    con.close()
    # only --approve deploys it
    result = gate_live.run("/x/v5b.pt", "/x/base.pt", tmp_path / "hitl.db", cfg, live_dir=tmp_path / "live", gate_dir=tmp_path / "gate",
                           approve_pass=True)
    assert result["promoted"] and "current_model: /x/v5b.pt" in cfg.read_text()


# ---------------------------------------------------------------- old classes on live frames (no labels for them)
def _sq(x, y, s=40):
    import numpy as np
    return np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]], np.float32)


NAMES3 = ["beam_1x7_yellow", "beam_1x5_yellow", "yellow_cap"]


def _raw(pred, gt=(), image="f.jpg", group="unseen:s1"):
    return {"group": group, "image": image, "size": (200, 300), "pred": list(pred), "gt": list(gt)}


def _tables(base_preds, cand_preds, gts=None):
    gts = gts or [()] * len(base_preds)
    b = {"_names": NAMES3, "_raw": [_raw(p, g, f"f{i}.jpg") for i, (p, g) in enumerate(zip(base_preds, gts))]}
    c = {"_names": NAMES3, "_raw": [_raw(p, g, f"f{i}.jpg") for i, (p, g) in enumerate(zip(cand_preds, gts))]}
    return c, b


class _Judge:
    """Stands in for ReferenceJudge: a rename to yellow_cap is 'corrected', a miss in f1 is the bolt."""
    def classify(self, image, size, poly, candidate_class):
        if candidate_class == "yellow_cap":
            return "corrected", "prototypes"
        if image == "f1.jpg" and candidate_class is None:
            return "suppressed", "Not a part memory"
        return "unexplained", ""


def test_old_class_reference_splits_kept_corrected_suppressed_unexplained():
    from train import gate_review

    base = [[(0, 0.9, _sq(10, 10)), (1, 0.9, _sq(100, 10))],   # beam_1x7 + beam_1x5
            [(0, 0.9, _sq(10, 10)), (1, 0.9, _sq(100, 10))],
            [(0, 0.5, _sq(10, 10))],                             # below the reference confidence
            [(1, 0.9, _sq(200, 100))]]                           # on a labelled object: GT tables judge it
    cand = [[(0, 0.8, _sq(12, 10)), (2, 0.9, _sq(100, 10))],   # 1x7 kept, 1x5 -> yellow_cap (corrected)
            [(1, 0.8, _sq(10, 10))],                             # 1x7 called beam_1x5 (unexplained), 1x5 missed (bolt)
            [],
            []]
    c, b = _tables(base, cand, [(), (), (), [(2, _sq(200, 100))]])
    ref = gate_review.old_class_reference(c, b, ["beam_1x7_yellow", "beam_1x5_yellow"], _Judge())
    r7, r5 = ref["classes"]["beam_1x7_yellow"], ref["classes"]["beam_1x5_yellow"]
    assert (r7["ref"], r7["kept"], r7["corrected"], r7["suppressed"], r7["unexplained"]) == (2, 1, 0, 0, 1)
    assert (r5["ref"], r5["kept"], r5["corrected"], r5["suppressed"], r5["unexplained"]) == (2, 0, 1, 1, 0)
    assert r7["recall_vs_base"] == 0.5 and r5["recall_vs_base"] is None    # nothing left to judge for 1x5
    assert r7["candidate_as"] == {"beam_1x5_yellow": 1}
    no_judge = gate_review.old_class_reference(c, b, ["beam_1x5_yellow"])
    assert no_judge["classes"]["beam_1x5_yellow"]["unexplained"] == 2


def _decision_tables(gt_new=30):
    def table(n):
        t = {nm: {"precision": 1.0, "recall": 1.0, "tp": 0, "fp": 0, "fn": 0, "gt": 0}
             for nm in ["beam_1x7_yellow", "yellow_cap"]}
        t["yellow_cap"] = {"precision": 1.0, "recall": 1.0, "tp": n, "fp": 0, "fn": 0, "gt": n}
        t.update(_names=["beam_1x7_yellow", "yellow_cap"], _confusion=[[0, 0, 0]] * 3, _frames=5,
                 _groups={"live:s1": {"frames": 5, "yellow_cap": t["yellow_cap"]}, "live:s2": {"frames": 1}})
        return t
    cand = {"live": table(gt_new), "heldout": table(0)}
    base = {"live": table(0), "heldout": table(0)}
    base["live"]["yellow_cap"] = base["heldout"]["yellow_cap"] = None
    return cand, base


def test_only_unexplained_losses_fail_the_gate():
    from train import gate_live

    cand, base = _decision_tables()
    row = {"ref": 20, "kept": 15, "corrected": 3, "suppressed": 2, "unexplained": 0, "judged": 15,
           "candidate_as": {"yellow_cap": 3, "nothing": 2}, "recall_vs_base": 1.0}
    cand["old_reference"] = {"unseen": {"ref_conf": 0.7, "groups": {}, "classes": {"beam_1x7_yellow": row}}}
    kw = dict(prior_passes=1, consecutive=2, old_classes=["beam_1x7_yellow"], dataset="ds")
    assert gate_live.decision_live(cand, base, ["yellow_cap"], **kw)["passed"]
    row.update(kept=14, unexplained=1, recall_vs_base=14 / 15)              # 1/15 = 6.7 % > 2 %
    d = gate_live.decision_live(cand, base, ["yellow_cap"], **kw)
    assert not d["passed"]
    assert any("beam_1x7_yellow: 1 unexplained of 15" in r and "live sessions not in the dataset" in r
               for r in d["reasons"])
    report = gate_live._reference_lines(cand, d)
    assert any("corr." in line and "unexpl." in line for line in report)


# ---------------------------------------------------------------- label conflicts
def test_label_conflicts_are_found_and_left_out_of_both_classes():
    from train import gate_live, gate_review

    names = ["beam_1x5_yellow", "yellow_pen"]
    raw = [_raw([(1, 0.9, _sq(10, 10))], [(0, _sq(10, 10))], "a.jpg", "live:s1"),     # v4 label vs pen
           _raw([(1, 0.9, _sq(10, 10))], [(0, _sq(10, 10))], "b.jpg", "live:s1"),     # human said beam: real error
           _raw([(1, 0.9, _sq(100, 10))], [(1, _sq(100, 10))], "c.jpg", "live:s1")]   # a real pen
    raw[0]["gt_info"] = [{"origin": "model", "detection_id": 11}]
    raw[1]["gt_info"] = [{"origin": "human", "detection_id": 12}]
    raw[2]["gt_info"] = [{"origin": "human", "detection_id": 13}]
    conflicts = gate_review.find_conflicts(raw, names, ["yellow_pen"], "provisional")
    assert [(c["image"], c["label"], c["candidate"], c["detection_id"]) for c in conflicts] == \
        [("a.jpg", "beam_1x5_yellow", "yellow_pen", 11)]
    plain = gate_live.score_raw(raw, names, [0, 1])
    assert (plain["yellow_pen"]["fp"], plain["beam_1x5_yellow"]["fn"]) == (2, 2)
    scored = gate_live.score_raw(raw, names, [0, 1], {(c["image"], c["gt_index"]) for c in conflicts})
    assert (scored["yellow_pen"]["tp"], scored["yellow_pen"]["fp"]) == (1, 1)     # the human-labelled beam still counts
    assert (scored["beam_1x5_yellow"]["gt"], scored["beam_1x5_yellow"]["fn"]) == (1, 1)
    groups = gate_review.group_conflicts(conflicts * 3)
    assert len(groups) == 1 and len(groups[0]) == 3


def test_approve_refuses_while_label_conflicts_are_pending(tmp_path):
    import json
    import pytest
    from core.db import init_db
    from train import gate_live

    con = init_db(tmp_path / "hitl.db")
    decision = {"passed": True, "provisional": True, "new_classes": ["yellow_pen"], "label_conflicts_pending": 3,
                "reasons": []}
    rid = con.execute("INSERT INTO model_version(weights_path, metrics_json) VALUES (?, ?)",
                      ("/x/v5b.pt", json.dumps({"decision": decision, "candidate": {}}))).lastrowid
    con.commit()
    with pytest.raises(SystemExit, match="label conflicts"):
        gate_live.approve(con, rid, tmp_path / "config.yaml", tmp_path / "live", "data/weights/v4.pt")
    assert not (tmp_path / "config.yaml").exists()


def test_answering_a_conflict_labels_one_key_frame_and_propagates(tmp_path):
    import json
    import numpy as np
    from core.config import load_config
    from core.db import init_db
    from core.live_testset import answer_label_conflict, pending_label_conflicts
    from core.prototypes import PrototypeMemory

    con = init_db(tmp_path / "hitl.db")
    cfg = {**load_config(), "prototypes_dir": str(tmp_path / "prototypes"), "db_path": str(tmp_path / "hitl.db")}
    PrototypeMemory().save(cfg["prototypes_dir"])
    con.execute("INSERT OR IGNORE INTO part_class(name, colour, status) VALUES ('beam_1x5_yellow', 'yellow', 'AUTO')")
    beam = con.execute("SELECT id FROM part_class WHERE name='beam_1x5_yellow'").fetchone()[0]
    con.execute("INSERT INTO part_class(name, colour, status) VALUES ('yellow_pen', 'yellow', 'LEARNING')")
    vec = np.random.default_rng(3).normal(size=384).astype(np.float32)
    vec /= np.linalg.norm(vec)
    dets, splits = [], ["ptest"] * 5 + ["test"]
    for i, split in enumerate(splits):
        fid = con.execute("""INSERT INTO frame(video, frame_idx, image_path, source, session, captured_at, split)
                             VALUES ('camera-s1', ?, 'x.jpg', 'camera', 's1', ?, ?)""",
                          (i * 10, f"2026-12-22T12:00:{i:02d}.000", split)).lastrowid
        did = con.execute("""INSERT INTO detection(frame_id, track_id, class_id, confidence, bbox, polygon, source)
                             VALUES (?, 1, ?, 0.9, '[100, 100, 140, 140]', NULL, 'model')""", (fid, beam)).lastrowid
        con.execute("INSERT INTO detection_embedding(detection_id, dimension, vector) VALUES (?, 384, ?)",
                    (did, vec.tobytes()))
        dets.append(did)
    con.commit()
    gate_dir = tmp_path / "gate"
    (gate_dir / "label_conflicts").mkdir(parents=True)
    (gate_dir / "label_conflicts" / "model_8.json").write_text(json.dumps({"model_version": 8, "groups": [
        {"session": "s1", "label": "beam_1x5_yellow", "candidate": "yellow_pen", "detection_ids": dets, "sheet": None}]}))
    pending = pending_label_conflicts(con, gate_dir)
    assert len(pending) == 1 and pending[0]["detection_ids"] == dets
    assert answer_label_conflict(con, dets, "yellow_pen", config=cfg) == 2     # one ptest key frame + the test frame
    human = con.execute("SELECT COUNT(*) FROM label WHERE source='human' OR source IS NULL").fetchone()[0]
    propagated = con.execute("SELECT COUNT(*) FROM label WHERE source='propagated'").fetchone()[0]
    assert human == 2 and propagated == 4
    assert pending_label_conflicts(con, gate_dir) == []


def test_a_confirmed_model_guess_stays_weak_until_answered_in_the_conflict_review(tmp_path):
    import json
    import numpy as np
    from core.config import load_config
    from core.corrections import confirm_detection
    from core.db import init_db
    from core.live_testset import (answer_label_conflict, confirmed_model_guess, pending_label_conflicts,
                                   propagation_root)
    from core.propagation import propagate
    from core.prototypes import PrototypeMemory

    con = init_db(tmp_path / "hitl.db")
    cfg = {**load_config(), "prototypes_dir": str(tmp_path / "prototypes"), "db_path": str(tmp_path / "hitl.db")}
    PrototypeMemory().save(cfg["prototypes_dir"])
    con.execute("INSERT OR IGNORE INTO part_class(name, colour, status) VALUES ('beam_1x5_yellow', 'yellow', 'AUTO')")
    beam = con.execute("SELECT id FROM part_class WHERE name='beam_1x5_yellow'").fetchone()[0]
    vec = np.random.default_rng(4).normal(size=384).astype(np.float32)
    vec /= np.linalg.norm(vec)
    dets = []
    for i in range(4):
        fid = con.execute("""INSERT INTO frame(video, frame_idx, image_path, source, session, captured_at, split)
                             VALUES ('camera-s1', ?, 'x.jpg', 'camera', 's1', ?, 'ptest')""",
                          (i * 10, f"2026-12-22T12:00:{i:02d}.000")).lastrowid
        did = con.execute("""INSERT INTO detection(frame_id, track_id, class_id, confidence, bbox, polygon, source)
                             VALUES (?, 1, ?, 0.9, '[100, 100, 140, 140]', NULL, 'model')""", (fid, beam)).lastrowid
        con.execute("INSERT INTO detection_embedding(detection_id, dimension, vector) VALUES (?, 384, ?)",
                    (did, vec.tobytes()))
        dets.append(did)
    con.commit()
    confirm_detection(con, dets[2], beam, config=cfg)          # "Confirm all" on v4's guess
    propagate(con, config=cfg)
    assert confirmed_model_guess(con, dets[2])
    assert all(propagation_root(con, d) == dets[2] for d in dets if d != dets[2])
    gate_dir = tmp_path / "gate"
    (gate_dir / "label_conflicts").mkdir(parents=True)
    (gate_dir / "label_conflicts" / "model_8.json").write_text(json.dumps({"model_version": 8, "groups": [
        {"session": "s1", "label": "beam_1x5_yellow", "candidate": "yellow_pen", "detection_ids": dets, "sheet": None}]}))
    assert pending_label_conflicts(con, gate_dir)[0]["detection_ids"] == dets      # labelled, but still open
    assert answer_label_conflict(con, dets, "beam_1x5_yellow", config=cfg) == 1  # answered at the root label
    assert not confirmed_model_guess(con, dets[2])                                 # now a real decision
    assert pending_label_conflicts(con, gate_dir) == []
