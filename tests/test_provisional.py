"""Provisional test round: whole held-out sessions (human + propagated labels), gate on that table, --approve."""

import json
import zipfile
from pathlib import Path

from core.db import init_db
from core.live_testset import release_dataset
from train.gate_live import approve, decide, format_report_live
from train.live_dataset import build_live, select_provisional_sessions

from tests.test_live_retrain import M0, _live_db, _metrics, needs_models


def test_selection_needs_three_sessions_when_two_would_break_the_data_rule():
    # the real round: cap / pen / brown each live in exactly 3 sessions -> one of each may be held out
    per_session = {
        "122206": {"cap": 80, "gear": 33},
        "124320": {"gear": 47, "red": 27},
        "150635": {"cap": 128, "gear": 126, "red": 126, "pen": 104},
        "151416": {"gear": 145, "red": 145},
        "151852": {"cap": 238, "gear": 238, "red": 238, "brown": 235},
        "155003": {"gear": 238, "pen": 238, "brown": 238},
        "161856": {"pen": 50, "brown": 50},
    }
    classes = ["cap", "gear", "red", "pen", "brown"]
    sel = select_provisional_sessions(per_session, classes, 20, max_sessions=3)
    assert sel["sessions"] == ["122206", "151416", "161856"]              # newest valid choice
    assert set(sel["tried"]) == {1, 2}                                    # 1 and 2 sessions explained
    assert all(r["passed"] for r in sel["train_rule"].values())
    assert all(sel["test"][c] >= 20 for c in classes)
    assert select_provisional_sessions(per_session, classes, 20, max_sessions=2)["sessions"] is None


def test_selection_prefers_the_most_recent_sessions():
    per_session = {"a": {"x": 40}, "b": {"x": 40}, "c": {"x": 40}, "d": {"x": 40}}
    assert select_provisional_sessions(per_session, ["x"], 20)["sessions"] == ["d"]
    assert select_provisional_sessions(per_session, ["x"], 60)["sessions"] == ["c", "d"]


@needs_models
def test_provisional_build_holds_out_whole_sessions(tmp_path, capsys):
    db = _live_db(tmp_path, {"s1": 25, "s2": 25, "s3": 25})
    out = tmp_path / "retrain" / "prov"
    # check mode leaves the splits as they were
    build_live(db, out, None, base_weights=M0, replay_n=0, live_dir=tmp_path / "live", check_only=True,
               provisional_test=True, min_test=10)
    con = init_db(db)
    assert not con.execute("SELECT COUNT(*) FROM frame WHERE split='ptest'").fetchone()[0]
    con.close()
    assert "PROVISIONAL TEST" in capsys.readouterr().out

    m = build_live(db, out, None, base_weights=M0, replay_n=0, live_dir=tmp_path / "live", make_zip=True,
                   provisional_test=True, min_test=10)
    pv = m["provisional_test"]
    assert pv["sessions"] == ["s3"] and pv["passed"] and m["test_rule"]["kind"] == "provisional"
    assert pv["per_class"]["gear_16t"]["instances"] >= 25 and pv["per_class"]["gear_16t"]["human"] >= 25
    assert {f["session"] for f in m["frames"]} == {"s1", "s2"}             # never trained on
    prov_dir = Path(pv["dir"])
    s3_files = {p.stem for p in (prov_dir / "images").glob("test_s3_*.jpg")}
    assert len(s3_files) == 25                                             # the whole session, no gap rule
    assert {Path(m["live_test_dir"]).name, prov_dir.name} == {"prov_live_test", "prov_provisional_test"}
    with zipfile.ZipFile(m["zip"]) as z:
        assert not [n for n in z.namelist() if "test_" in Path(n).name or "_s3_" in n]
    con = init_db(db)
    assert con.execute("SELECT COUNT(*) FROM frame WHERE session='s3' AND split='ptest' AND split_locked=1"
                       ).fetchone()[0] == 25
    # an unzipped, unregistered dataset can be released: the session goes back to the time-block split
    Path(m["zip"]).unlink()
    manifest = json.loads((out / "manifest.json").read_text())
    manifest.pop("zip")
    (out / "manifest.json").write_text(json.dumps(manifest))
    release_dataset(con, out)
    assert not con.execute("SELECT COUNT(*) FROM frame WHERE split_locked=1").fetchone()[0]


def _prov(metrics):
    return {**metrics, "provisional": metrics["live"]}


def test_gate_decides_on_provisional_table_and_waits_for_approval(tmp_path):
    base = _prov(_metrics())
    weak_human = _metrics(new_pr=(1.0, 0.5))                               # human table alone would fail
    cand = {**weak_human, "provisional": _metrics()["live"]}
    d = decide(cand, base, ["gear"], prior=1)
    assert d["passed"] and d["provisional"] and d["test"] == "provisional+heldout"
    assert not d["human_verified"]["passed"]
    report = format_report_live(cand, base, d)
    assert "human-verified live test" in report
    assert "provisional live test (human + propagated): 10 frames  <- DECIDES the new classes" in report
    assert "GATE: PROVISIONAL PASS" in report

    con = init_db(tmp_path / "hitl.db")
    con.execute("INSERT INTO part_class(name, colour, status) VALUES ('gear', 'red', 'LEARNING')")
    metrics = {"candidate": cand, "decision": d}
    row = con.execute("INSERT INTO model_version(weights_path, metrics_json, gate_result) VALUES (?, ?, 'PROVISIONAL pass: []')",
                      ("/x/data/weights/v5b.pt", json.dumps(metrics))).lastrowid
    con.commit()
    cfg = tmp_path / "config.yaml"
    cfg.write_text("weights: data/weights/best.pt\ncurrent_model: data/weights/v4.pt\n")
    approve(con, row, cfg, tmp_path / "live", "data/weights/v4.pt")
    assert "current_model: /x/data/weights/v5b.pt" in cfg.read_text()
    status, recall = con.execute("SELECT status, recall FROM part_class WHERE name='gear'").fetchone()
    assert status == "AUTO" and recall == 1.0                              # P/R from the provisional table
    result, raw = con.execute("SELECT gate_result, metrics_json FROM model_version WHERE id=?", (row,)).fetchone()
    assert result.startswith("PROVISIONAL pass") and result.endswith("(approved)")
    assert json.loads(raw)["approved"]["provisional"]
