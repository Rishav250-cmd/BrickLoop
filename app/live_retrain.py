"""Dashboard pieces for retraining from live camera labels (Classes and Models tabs).

Classes tab: verified labels per session for every LABELLED/LEARNING class, a "Retrain ready" badge from the
clean-frame + data-rule check, "Export retrain dataset" (build_dataset.py --source live --zip) and
"Import trained models" (register_model.py --parent current, then gate.py --test live+heldout, in order).
Models tab: live gate results (per class, per session, reasons) and "Roll back".
"""
from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import streamlit as st

from core.live import class_session_counts

ROOT = Path(__file__).resolve().parents[1]


def _db_path(config: dict) -> Path:
    p = Path(config["db_path"])
    return p if p.is_absolute() else ROOT / p


def _run(cmd: list[str]) -> tuple[int, str]:
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    return proc.returncode, (proc.stdout + ("\n" + proc.stderr if proc.returncode else "")).strip()


@st.cache_data(show_spinner=False, ttl=30)
def _check(db: str, n_labels: int, n_frames: int) -> tuple[dict | None, str]:
    """Clean-frame rule + data rule report (no files written). Cached on the label/frame counts."""
    from train.live_dataset import build_live

    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            manifest = build_live(Path(db), ROOT / "data/retrain/live_check", check_only=True)
    except SystemExit as exc:
        return None, f"{buf.getvalue()}\n{exc}"
    return manifest, buf.getvalue()


def live_datasets() -> list[Path]:
    out = []
    for m in sorted((ROOT / "data/retrain").glob("*/manifest.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            if json.loads(m.read_text()).get("source") == "live":
                out.append(m.parent)
        except ValueError:
            continue
    return out


def render_classes_live(connection, config: dict) -> None:
    st.subheader("Retrain from live camera labels")
    counts = class_session_counts(connection)
    if not counts:
        st.caption("No verified camera labels of LABELLED/LEARNING classes yet. Label parts in the Live camera tab.")
        return
    db = str(_db_path(config))
    n_labels = connection.execute("SELECT COUNT(*) FROM label WHERE verified=1").fetchone()[0]
    n_frames = connection.execute("SELECT COUNT(*) FROM frame WHERE source='camera'").fetchone()[0]
    with st.spinner("Checking clean frames and the data rule…"):
        manifest, report = _check(db, n_labels, n_frames)
    need_n, need_s = int(config.get("live_min_instances", 30)), int(config.get("live_min_sessions", 2))
    m = manifest or {}
    rules = m.get("data_rule", {}).get("per_class", {})
    clean, clean_prop = m.get("train_instances_clean", {}), m.get("train_propagated_clean", {})
    prop_all, blocked = m.get("propagated_before_clean", {}), m.get("blocked_frames_by_class", {})
    html = ["<table style='width:100%;border-collapse:collapse'><tr><th>Class</th><th>Session</th>"
            "<th>Human-verified<br><small>train / test / gap</small></th><th>Propagated</th>"
            "<th>Clean train<br><small>(of which propagated)</small></th><th>Clean test<br><small>human only</small></th>"
            "<th>Retrain</th></tr>"]
    for name, sessions in counts.items():
        rule = rules.get(name, {})
        ready = bool(rule.get("passed"))
        badge = (f"<span style='background:{'#16a34a' if ready else '#64748b'};color:white;padding:3px 9px;"
                 f"border-radius:10px'>{'Retrain ready' if ready else 'Not ready'}</span>")
        missing = "<br><small>" + "; ".join(rule.get("missing", [])) + "</small>" if rule.get("missing") else ""
        reasons = blocked.get(name) or {}
        block_txt = ("<br><small><b>blocked frames:</b> " + "; ".join(f"{n} {r}" for r, n in list(reasons.items())[:4])
                     + "</small>") if reasons else ""
        for i, (session, c) in enumerate(sorted(sessions.items())):
            prop = sum(prop_all.get(name, {}).get(session, {}).values())
            html.append(f"<tr><td>{name if i == 0 else ''}</td><td>{session}</td>"
                        f"<td>{c['verified']} <small>({c['train']} / {c['test']} / {c['gap']})</small></td><td>{prop}</td>"
                        f"<td>{clean.get(name, {}).get(session, 0)} <small>({clean_prop.get(name, {}).get(session, 0)})</small></td>"
                        f"<td>{m.get('test_instances_clean', {}).get(name, {}).get(session, 0)}</td>"
                        f"<td>{badge + missing + block_txt if i == 0 else ''}</td></tr>")
    html.append("</table>")
    st.markdown("".join(html), unsafe_allow_html=True)
    p = m.get("propagation") or {}
    st.caption(f"Data rule per new class: ≥ {need_n} train instances in clean frames (human-verified + propagated "
               f"along the track) from ≥ {need_s} sessions. The gate's test split uses human-verified frames only "
               "(a --provisional-test build holds out whole sessions with human + propagated labels instead). "
               + (f"Propagation: {p.get('sources', 0)} human answers → {p.get('labels', 0)} labels, "
                  f"{p.get('background', 0)} background." if p else ""))
    blockers = (manifest or {}).get("blocking_labelled_frames") or {}
    if blockers:
        st.warning("Frames with your labels are left out until these are answered: " +
                   "; ".join(f"{what} ({n} frames)" for what, n in list(blockers.items())[:6]))
    with st.expander("Clean-frame report"):
        st.code(report or "—")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Export retrain dataset**")
        name = st.text_input("Dataset name", value=f"live_{datetime.now():%Y%m%d_%H%M}", key="live_ds_name")
        if st.button("Export retrain dataset", key="live_export"):
            with st.spinner("Building dataset (frames, replay, augmentation, zip)…"):
                code, out = _run([sys.executable, "train/build_dataset.py", "--source", "live", "--db", db,
                                  "--name", name, "--zip"])
            st.session_state["live_export_result"] = (code, out, name)
        if "live_export_result" in st.session_state:
            code, out, built = st.session_state["live_export_result"]
            (st.success if code == 0 else st.error)("Dataset built" if code == 0 else "Not built")
            st.code(out[-6000:])
            if code == 0:
                cur = config.get("current_model", config["weights"])
                st.markdown(f"Upload to the top level of **My Drive**:\n- `data/retrain/{built}.zip`\n- `{cur}` "
                            f"(as `{Path(cur).name}`, the notebook's `BASE`)\n\nThen run "
                            f"`notebooks/retrain_colab.ipynb` with `ARCHIVE = '{built}.zip'` and download "
                            "`v5a.pt` and `v5b.pt` into `data/weights/`.")
    with c2:
        st.markdown("**Import trained models**")
        datasets = live_datasets()
        if not datasets:
            st.caption("Export a dataset first.")
            return
        dataset = st.selectbox("Trained on dataset", datasets, format_func=lambda p: p.name, key="live_import_ds")
        paths = st.text_area("Weights, in gate order (one per line)", value="data/weights/v5a.pt\ndata/weights/v5b.pt",
                             key="live_import_paths")
        if st.button("Register and gate", key="live_import"):
            log = []
            for path in [p.strip() for p in paths.splitlines() if p.strip()]:
                with st.spinner(f"{path}: register + gate (live test + 193 held-out frames)…"):
                    code, out = _run([sys.executable, "scripts/register_model.py", "--weights", path,
                                      "--dataset", str(dataset), "--db", db, "--parent", "current"])
                    log.append(f"$ register {path}\n{out}")
                    if code:
                        break
                    code, out = _run([sys.executable, "train/gate.py", "--test", "live+heldout", "--model", path,
                                      "--db", db])
                    log.append(f"$ gate {path}\n{out}")
                if code:
                    break
            st.session_state["live_import_result"] = "\n\n".join(log)
            st.cache_data.clear()
        if "live_import_result" in st.session_state:
            st.code(st.session_state["live_import_result"][-12000:])


def render_models_live(connection, config: dict) -> None:
    from train.gate_live import approve, rollback

    rows = connection.execute("SELECT id, weights_path, metrics_json, gate_result, deployed_at FROM model_version "
                              "ORDER BY id DESC").fetchall()
    live_rows = []
    for row in rows:
        try:
            m = json.loads(row["metrics_json"] or "{}")
        except ValueError:
            continue
        if (m.get("decision") or {}).get("test") in ("live+heldout", "provisional+heldout"):
            live_rows.append((row, m))
    st.subheader("Live retrains")
    st.caption(f"Camera model now: **{config.get('current_model', config['weights'])}**")
    for row, m in live_rows:
        d = m["decision"]
        status = "PASS (deployed)" if row["deployed_at"] else ("PASS" if d["passed"] else "FAIL")
        if "rolled back" in (row["gate_result"] or ""):
            status = "PASS, rolled back"
        if d.get("provisional"):
            status = "PROVISIONAL " + status + ("" if row["deployed_at"] or not d["passed"] else ", awaiting approval")
        with st.expander(f"{Path(row['weights_path']).name}: {status}, stability {d['stability_count']}/"
                         f"{d['stability_required']}, new {', '.join(d['new_classes'])}", expanded=not d["passed"]):
            table = []
            tests = ("provisional", "live", "heldout") if d.get("provisional") else ("live", "heldout")
            for test in tests:
                for nm in m["candidate"][test]["_names"]:
                    c, b = m["candidate"][test].get(nm), m["baseline"][test].get(nm)
                    if not c and not b:
                        continue
                    label = {"provisional": "provisional (decides)", "live": "human-verified"}.get(test, test) \
                        if d.get("provisional") else test
                    table.append({"test": label, "class": nm, "new": nm in d["new_classes"],
                                  "cand P": c and round(c["precision"], 3), "cand R": c and round(c["recall"], 3),
                                  "base P": b and round(b["precision"], 3), "base R": b and round(b["recall"], 3),
                                  "GT": c["gt"] if c else None})
            st.dataframe(table, hide_index=True, width="stretch")
            per = [{"class": c, "session": s, **{k: r[k] for k in ("gt", "tp", "fp", "fn")},
                    "P": round(r["precision"], 3), "R": round(r["recall"], 3)}
                   for c, sessions in d["per_session"].items() for s, r in sessions.items()]
            if per:
                st.dataframe(per, hide_index=True, width="stretch")
            if d["reasons"]:
                st.write("\n".join(f"• {r}" for r in d["reasons"]))
            if d.get("provisional"):
                hv = d.get("human_verified") or {}
                st.caption("Decided on the PROVISIONAL test (whole held-out sessions, human + propagated labels). "
                           f"Human-verified test alone: {'pass' if hv.get('passed') else 'not passing'}"
                           + (f" ({'; '.join(hv.get('reasons', [])[:4])})" if hv.get("reasons") else ""))
                if d["passed"] and not row["deployed_at"] and not m.get("approved"):
                    if st.button(f"Approve and deploy {Path(row['weights_path']).name}", key=f"approve_{row['id']}"):
                        weights = approve(connection, row["id"], ROOT / "config.yaml", ROOT / "data/live",
                                          config.get("current_model", config["weights"]))
                        st.success(f"Deployed {Path(weights).name}: {', '.join(d['new_classes'])} → AUTO. "
                                   "The camera reloads the model between frames.")
    if not live_rows:
        st.caption("No live retrains gated yet.")
    if st.button("Roll back the last live deployment", key="live_rollback"):
        cfg_path = ROOT / "config.yaml"
        done = rollback(connection, cfg_path, ROOT / "data/live")
        if done:
            st.success(f"Rolled back {Path(done['weights']).name} → {done['restored']}; "
                       f"{', '.join(done['classes'])} back to LEARNING. The camera reloads the model between frames.")
        else:
            st.info("Nothing to roll back.")
