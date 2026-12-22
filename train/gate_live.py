"""Gate for live-camera retrains: python train/gate.py --test live+heldout --model data/weights/v5a.pt

Test sets (never trained on):
  live     data/retrain/<name>_live_test/ (time-block test split of the camera sessions, cropped to the work area,
           labels in the dataset's class order; written by build_dataset.py --source live)
  heldout  the original 193 held-out frames (last 10% of each annotated video), GT matched by class name
Rules (report section 17), every class compared by NAME:
  new classes   precision and recall >= 0.95 on the live test split, overall and in every session
  old classes   no precision/recall drop > 0.02 vs the base (current) model on heldout AND on live
  confusion     new class <-> other classes (misses excluded) < 2% on live
  stability     2 consecutive metric passes for the same new-class set (v5a, then v5b)
PASS -> new classes AUTO, model deployed, config current_model = candidate, data/live/reload.flag written
(the running camera worker swaps the model between frames). FAIL -> nothing changes. rollback() undoes a PASS.

Provisional round (dataset built with build_dataset.py --provisional-test): two tables are reported, the
human-verified test (<name>_live_test/) and the provisional test (<name>_provisional_test/: whole held-out
sessions labelled by human + propagated answers). The decision uses the provisional table and is stored as
"PROVISIONAL pass/fail". A provisional PASS is NOT deployed: rerun with --approve to set AUTO + current_model.
"""
from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

from train.gate import _iou, _poly_mask, frame_index, heldout_cutoff, prior_consecutive_passes

ROOT = Path(__file__).resolve().parents[1]
TEST_RE = re.compile(r"^test_(.+)_(\d+)$")


# ---------------------------------------------------------------- test rows
def live_test_rows(test_dir: Path, names: list[str]) -> list[tuple]:
    """(group = 'live:<session>', image, label, gt_names) for every live test frame."""
    rows = []
    for image in sorted((Path(test_dir) / "images").glob("*.jpg")):
        m = TEST_RE.match(image.stem)
        rows.append((f"live:{m.group(1) if m else 'unknown'}", image, Path(test_dir) / "labels" / f"{image.stem}.txt", names))
    return rows


def heldout_rows_named(datasets, limit: int | None = None) -> list[tuple]:
    """(group = 'heldout:<video>', image, label, gt_names): the gate's last-10% frames of each video."""
    rows = []
    for folder in map(Path, datasets):
        gt_names = yaml.safe_load((folder / "data.yaml").read_text())["names"]
        gt_names = [gt_names[i] for i in sorted(gt_names)] if isinstance(gt_names, dict) else list(gt_names)
        cutoff = heldout_cutoff(folder)
        images = sorted(p for p in (folder / "train/images").glob("*.jpg") if (frame_index(p) or -1) > cutoff)
        if limit:
            images = images[:limit]
        rows += [(f"heldout:{folder.name}", p, folder / "train/labels" / f"{p.stem}.txt", gt_names) for p in images]
    return rows


# ---------------------------------------------------------------- evaluation
def evaluate_rows(model, rows, names: list[str], device="mps", imgsz=960, conf=0.5) -> dict:
    """Mask-IoU >= 0.5 greedy matching; classes matched by name over `names` (+ miss / false-positive slot).
    Returns {class: {precision, recall, tp, fp, fn} | None if the model lacks the class, '_groups': per group,
    '_confusion': (n+1)x(n+1), '_frames': n}."""
    if isinstance(model, (str, Path)):
        from ultralytics import YOLO
        model = YOLO(str(model))
    model_names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    cmap = {int(i): (names.index(n) if n in names else None) for i, n in model_names.items()}
    known = {i for i in cmap.values() if i is not None}
    n = len(names)
    miss = n
    matrix = np.zeros((n + 1, n + 1), np.int64)
    groups: dict[str, np.ndarray] = {}
    frames = Counter()
    for group, image_path, label_path, gt_names in rows:
        image = cv2.imread(str(image_path))
        h, w = image.shape[:2]
        gt = []
        for line in (label_path.read_text().splitlines() if label_path.exists() else []):
            v = line.split()
            if len(v) >= 7 and gt_names[int(v[0])] in names:
                gt.append((names.index(gt_names[int(v[0])]), _poly_mask(np.asarray(v[1:], np.float32).reshape(-1, 2), w, h)))
        result = model.predict(str(image_path), conf=conf, iou=0.5, imgsz=imgsz, device=device, verbose=False)[0]
        pred = []
        if result.masks is not None:
            for cls, xy in zip(result.boxes.cls.cpu().numpy().astype(int), result.masks.xy):
                cid = cmap.get(int(cls))
                if cid is not None and len(xy) >= 3:
                    pred.append((cid, _poly_mask(xy, w, h)))
        g = groups.setdefault(group, np.zeros((3, n), np.int64))      # rows: tp, fp, fn
        frames[group] += 1
        used = set()
        for gc, gm in gt:
            score, pi = max(((_iou(gm, pm), pi) for pi, (pc, pm) in enumerate(pred) if pi not in used), default=(0, -1))
            if score >= 0.5:
                used.add(pi)
                pc = pred[pi][0]
                matrix[gc, pc] += 1
                if gc == pc:
                    g[0, gc] += 1
                else:
                    g[2, gc] += 1
                    g[1, pc] += 1
            else:
                matrix[gc, miss] += 1
                g[2, gc] += 1
        for pi, (pc, _) in enumerate(pred):
            if pi not in used:
                matrix[miss, pc] += 1
                g[1, pc] += 1

    def stats(a, i):
        tp, fp, fn = (int(x) for x in a[:, i])
        return {"precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn), "tp": tp, "fp": fp, "fn": fn,
                "gt": tp + fn}

    total = sum(groups.values()) if groups else np.zeros((3, n), np.int64)
    out = {nm: (stats(total, i) if i in known else None) for i, nm in enumerate(names)}
    out["_groups"] = {gname: {"frames": frames[gname], **{nm: (stats(a, i) if i in known else None) for i, nm in enumerate(names)}}
                      for gname, a in sorted(groups.items())}
    out["_confusion"] = matrix.tolist()
    out["_frames"] = int(sum(frames.values()))
    out["_names"] = list(names)
    return out


def evaluate_live(model_path, names, test_dir, datasets, device="mps", imgsz=960, conf=0.5,
                  heldout_limit: int | None = None, provisional_dir=None) -> dict:
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    out = {"live": evaluate_rows(model, live_test_rows(test_dir, names), names, device, imgsz, conf),
           "heldout": evaluate_rows(model, heldout_rows_named(datasets, heldout_limit), names, device, imgsz, conf),
           "model_names": [str(x) for x in (model.names.values() if isinstance(model.names, dict) else model.names)]}
    if provisional_dir is not None:
        out["provisional"] = evaluate_rows(model, live_test_rows(provisional_dir, names), names, device, imgsz, conf)
    return out


# ---------------------------------------------------------------- decision
def confusion_fraction(matrix, i: int) -> float:
    m = np.asarray(matrix)
    n = m.shape[0] - 1
    wrong = m[i, :n].sum() - m[i, i] + m[:n, i].sum() - m[i, i]
    return float(wrong / max(1, m[i, :].sum()))


def stability_key(new_classes) -> str:
    return "live:" + ",".join(sorted(new_classes))


def decision_live(cand: dict, base: dict, new_classes: list[str], prior_passes: int = 0, consecutive: int = 2,
                  min_precision=0.95, min_recall=0.95, max_drop=0.02, max_confusion=0.02) -> dict:
    reasons, per_session = [], {}
    live, names = cand["live"], cand["live"]["_names"]
    for c in new_classes:
        m = live.get(c)
        if m is None:
            reasons.append(f"{c}: candidate model has no class {c}")
            continue
        if m["gt"] == 0:
            reasons.append(f"{c}: no instances in the live test split")
        if m["precision"] < min_precision:
            reasons.append(f"{c} precision {m['precision']:.3f} < {min_precision:.2f} (live test)")
        if m["recall"] < min_recall:
            reasons.append(f"{c} recall {m['recall']:.3f} < {min_recall:.2f} (live test)")
        for group, g in live["_groups"].items():
            s = g.get(c)
            if not s or (s["gt"] == 0 and s["fp"] == 0):
                continue
            per_session.setdefault(c, {})[group.split(":", 1)[1]] = s
            if s["precision"] < min_precision or s["recall"] < min_recall:
                reasons.append(f"{c} in session {group.split(':', 1)[1]}: P {s['precision']:.3f} R {s['recall']:.3f} "
                               f"(gt {s['gt']}) < {min_precision:.2f}")
    old_checked = []
    for test in ("heldout", "live"):
        for nm in names:
            if nm in new_classes:
                continue
            b, k = base[test].get(nm), cand[test].get(nm)
            if b is None or k is None or (b["gt"] == 0 and b["fp"] == 0 and k["fp"] == 0):
                continue
            old_checked.append(f"{test}:{nm}")
            for metric in ("precision", "recall"):
                drop = b[metric] - k[metric]
                if drop > max_drop:
                    reasons.append(f"{nm} {metric} dropped {drop:.3f} on {test} (> {max_drop:.2f})")
    confusion = {c: confusion_fraction(live["_confusion"], names.index(c)) for c in new_classes if c in names}
    for c, f in confusion.items():
        if f >= max_confusion:
            reasons.append(f"{c} confusion {f:.3f} >= {max_confusion:.2f}")
    passed = not reasons
    stability = prior_passes + 1 if passed else 0
    if passed and stability < consecutive:
        reasons.append(f"stability: {stability}/{consecutive} consecutive passing retrains")
    return {"passed": passed and stability >= consecutive, "current_pass": passed, "stability_count": stability,
            "stability_required": consecutive, "new_class": stability_key(new_classes), "new_classes": list(new_classes),
            "test": "live+heldout", "confusion": confusion, "per_session": per_session,
            "old_classes_checked": old_checked, "reasons": reasons}


def _f(m, key):
    return "   n/a" if m is None else f"{m[key]:6.3f}"


def format_report_live(cand: dict, base: dict, decision: dict, data_rule: dict | None = None) -> str:
    names, new = cand["live"]["_names"], decision["new_classes"]
    provisional = "provisional" in cand
    tests = [("live", "human-verified test" if provisional else "live")] + \
            ([("provisional", "provisional test (incl. propagated)")] if provisional else []) + [("heldout", "heldout")]
    decided = "provisional" if provisional else "live"
    out = [f"Test frames: live {cand['live']['_frames']} (human-verified), "
           + (f"provisional {cand['provisional']['_frames']} (held-out sessions, human + propagated GT), " if provisional else "")
           + f"heldout {cand['heldout']['_frames']} (last 10% of the original videos)", ""]
    for test, title in tests:
        tag = "  <- DECIDES" if test == decided and provisional else ("  (reported only)" if provisional and test == "live" else "")
        out.append(f"{title}{tag}")
        out.append(f"      {'class':22s} {'cand P':>7s} {'cand R':>7s} {'base P':>7s} {'base R':>7s} {'GT':>5s}  check")
        for nm in names:
            c, b = cand[test].get(nm), base[test].get(nm)
            if nm in new:
                check = "new class (not in these videos)" if test == "heldout" else \
                    ("new class (P,R >= 0.95)" if test == decided else "new class (reported)")
            elif c is None or b is None:
                check = "n/a"
            else:
                d = max(b["precision"] - c["precision"], b["recall"] - c["recall"])
                check = "ok" if d <= 0.02 else f"DROP {d:.3f}"
            gt = c["gt"] if c else 0
            out.append(f"      {nm:22s} {_f(c, 'precision'):>7s} {_f(c, 'recall'):>7s} {_f(b, 'precision'):>7s} "
                       f"{_f(b, 'recall'):>7s} {gt:5d}  {check}")
        out.append("")
    out.append(f"New classes per session (candidate, {'provisional' if provisional else 'live'} test):")
    out.append(f"  {'class':16s} {'session':16s} {'GT':>4s} {'TP':>4s} {'FP':>4s} {'FN':>4s} {'P':>6s} {'R':>6s}")
    for c in new:
        for s, r in decision["per_session"].get(c, {}).items():
            out.append(f"  {c:16s} {s:16s} {r['gt']:4d} {r['tp']:4d} {r['fp']:4d} {r['fn']:4d} {r['precision']:6.3f} {r['recall']:6.3f}")
    out.append("")
    out.append("confusion (new <-> other classes, live): " + ", ".join(f"{c} {f:.3f}" for c, f in decision["confusion"].items()))
    if data_rule is not None:
        out.append(f"data rule (>= 30 instances, >= 2 sessions per new class): {'PASS' if data_rule.get('passed') else 'FAIL'}")
    out.append(f"stability: {decision['stability_count']}/{decision['stability_required']} consecutive metric-passing retrains")
    verdict = "PASS" if decision["passed"] else "FAIL"
    out.append(f"GATE: {'PROVISIONAL ' if decision.get('provisional') else ''}{verdict}")
    out += [f"  - {r}" for r in decision["reasons"]]
    return "\n".join(out)


# ---------------------------------------------------------------- deploy / roll back
def _rel(path) -> str:
    p = Path(path)
    return str(p.relative_to(ROOT)) if p.is_absolute() and p.is_relative_to(ROOT) else str(p)


def set_current_model(config_path: Path, weights) -> None:
    """Single-line edit of current_model in config.yaml, written atomically (the worker watches its mtime)."""
    config_path = Path(config_path)
    text = config_path.read_text()
    text, n = re.subn(r"^current_model:.*$", f"current_model: {_rel(weights)}", text, flags=re.M)
    if not n:
        text = text.rstrip("\n") + f"\ncurrent_model: {_rel(weights)}\n"
    tmp = config_path.with_suffix(".yaml.tmp")
    tmp.write_text(text)
    tmp.replace(config_path)


def write_reload_flag(live_dir: Path, weights) -> Path:
    live_dir = Path(live_dir)
    live_dir.mkdir(parents=True, exist_ok=True)
    flag = live_dir / "reload.flag"
    tmp = live_dir / "reload.flag.tmp"
    tmp.write_text(json.dumps({"weights": _rel(weights)}))
    tmp.replace(flag)
    return flag


def promote_live(con: sqlite3.Connection, row_id: int, cand: dict, new_classes: list[str], config_path: Path,
                 live_dir: Path, previous_model: str) -> str:
    """PASS: new classes -> AUTO (with live P/R), model deployed, config current_model, reload.flag."""
    for c in new_classes:
        m = cand["live"][c]
        con.execute("UPDATE part_class SET status='AUTO', precision=?, recall=? WHERE name=?", (m["precision"], m["recall"], c))
    con.execute("UPDATE model_version SET deployed_at=CURRENT_TIMESTAMP WHERE id=?", (row_id,))
    raw = con.execute("SELECT weights_path, metrics_json FROM model_version WHERE id=?", (row_id,)).fetchone()
    metrics = json.loads(raw[1] or "{}")
    metrics["deploy"] = {"previous_model": _rel(previous_model), "promoted_classes": list(new_classes)}
    con.execute("UPDATE model_version SET metrics_json=? WHERE id=?", (json.dumps(metrics), row_id))
    con.commit()
    set_current_model(config_path, raw[0])
    write_reload_flag(live_dir, raw[0])
    return raw[0]


def rollback(con: sqlite3.Connection, config_path: Path, live_dir: Path) -> dict | None:
    """Undo the latest live deployment: config current_model -> its previous model, promoted classes back to
    LEARNING, deployment cleared, reload.flag written. None when there is nothing to roll back."""
    for row_id, weights, raw in con.execute(
            "SELECT id, weights_path, metrics_json FROM model_version WHERE deployed_at IS NOT NULL ORDER BY deployed_at DESC, id DESC"):
        metrics = json.loads(raw or "{}")
        deploy = metrics.get("deploy")
        if not deploy or deploy.get("rolled_back"):
            continue
        for c in deploy.get("promoted_classes", []):
            con.execute("UPDATE part_class SET status='LEARNING' WHERE name=? AND status='AUTO'", (c,))
        deploy["rolled_back"] = True
        con.execute("UPDATE model_version SET deployed_at=NULL, metrics_json=?, gate_result=gate_result||' (rolled back)' WHERE id=?",
                    (json.dumps(metrics), row_id))
        con.commit()
        set_current_model(config_path, deploy["previous_model"])
        write_reload_flag(live_dir, deploy["previous_model"])
        return {"model_version": row_id, "weights": weights, "restored": deploy["previous_model"],
                "classes": deploy.get("promoted_classes", [])}
    return None


# ---------------------------------------------------------------- CLI (called by gate.py --test live+heldout)
def decide(cand: dict, base: dict, new_classes: list[str], prior: int = 0, consecutive: int = 2,
           thresholds: dict | None = None) -> dict:
    """decision_live on the live test, or, for a provisional dataset, on the provisional test (the human-verified
    table is then evaluated too and stored as decision['human_verified'], for the record only)."""
    if "provisional" not in cand:
        return decision_live(cand, base, new_classes, prior, consecutive, **(thresholds or {}))
    swap = lambda m: {**m, "live": m["provisional"]}
    decision = decision_live(swap(cand), swap(base), new_classes, prior, consecutive, **(thresholds or {}))
    human = decision_live(cand, base, new_classes, 0, 1, **(thresholds or {}))
    decision.update(provisional=True, test="provisional+heldout",
                    human_verified={"passed": human["current_pass"], "reasons": human["reasons"],
                                    "per_session": human["per_session"], "confusion": human["confusion"]})
    return decision


def _gate_result(decision: dict) -> str:
    verdict = "pass" if decision["passed"] else "fail"
    return ("PROVISIONAL " if decision.get("provisional") else "") + verdict + ": " + json.dumps(decision["reasons"])


def approve(con: sqlite3.Connection, row_id: int, config_path: Path, live_dir: Path, previous: str) -> str:
    """Deploy a stored PROVISIONAL pass (gate.py --approve): AUTO, current_model, reload.flag."""
    metrics = json.loads(con.execute("SELECT metrics_json FROM model_version WHERE id=?", (row_id,)).fetchone()[0] or "{}")
    decision = metrics.get("decision") or {}
    if not decision.get("passed"):
        raise SystemExit("Nothing to approve: this model has no passing gate result")
    cand = dict(metrics["candidate"])
    if decision.get("provisional"):
        cand["live"] = cand["provisional"]                   # AUTO precision/recall from the table that decided
    weights = promote_live(con, row_id, cand, decision["new_classes"], config_path, live_dir, previous)
    metrics = json.loads(con.execute("SELECT metrics_json FROM model_version WHERE id=?", (row_id,)).fetchone()[0])
    metrics["approved"] = {"by": "gate.py --approve", "provisional": bool(decision.get("provisional"))}
    con.execute("UPDATE model_version SET metrics_json=?, gate_result=? WHERE id=?",
                (json.dumps(metrics), _gate_result(decision) + " (approved)", row_id))
    con.commit()
    return weights


def run(model: str, baseline: str | None, db: Path, config_path: Path, test_dir: str | None = None, device="mps",
        imgsz=960, consecutive=2, heldout_limit: int | None = None, live_dir: Path | None = None, cfg: dict | None = None,
        thresholds: dict | None = None, approve_pass: bool = False) -> dict:
    cfg = cfg or {}
    live_dir = Path(live_dir or ROOT / "data/live")
    model_path = str(Path(model).resolve())
    con = sqlite3.connect(db)
    row = con.execute("SELECT id, metrics_json FROM model_version WHERE weights_path=? ORDER BY id DESC LIMIT 1",
                      (model_path,)).fetchone()
    if not row:
        raise SystemExit("Candidate weights must be registered first (scripts/register_model.py --parent current)")
    metrics = json.loads(row[1] or "{}")
    registration = metrics.get("registration") or {}
    manifest_path = Path(registration.get("dataset_manifest", ""))
    if not manifest_path.is_file():
        raise SystemExit("Registration has no dataset manifest; register with --dataset data/retrain/<name>")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("source") != "live":
        raise SystemExit("--test live+heldout needs a model trained on a build_dataset.py --source live dataset")
    names, new_classes = manifest["names"], manifest["new_classes"]
    test_dir = Path(test_dir or manifest.get("live_test_dir") or manifest_path.parent.parent / f"{manifest_path.parent.name}_live_test")
    previous = cfg.get("current_model", cfg.get("weights"))
    stored = metrics.get("decision") or {}
    if approve_pass and stored.get("passed") and stored.get("provisional") and not metrics.get("approved"):
        weights = approve(con, row[0], config_path, live_dir, previous)    # already gated: no re-evaluation
        print(f"APPROVED provisional pass of model_version {row[0]}: {', '.join(stored['new_classes'])} -> AUTO; "
              f"current_model = {_rel(weights)} (previous {previous}); the running camera reloads it between frames")
        con.close()
        return {"model_version": row[0], "decision": stored, "report": "", "promoted": True}
    provisional = manifest.get("provisional_test") or None
    prov_dir = Path(provisional["dir"]) if provisional and provisional.get("dir") else None
    baseline = baseline or registration.get("parent_weights") or previous
    baseline = Path(baseline) if Path(baseline).is_absolute() else ROOT / baseline
    datasets = [ROOT / d if not Path(d).is_absolute() else Path(d) for d in cfg.get("datasets", [])]
    cand = evaluate_live(model_path, names, test_dir, datasets, device, imgsz, heldout_limit=heldout_limit,
                         provisional_dir=prov_dir)
    base = evaluate_live(baseline, names, test_dir, datasets, device, imgsz, heldout_limit=heldout_limit,
                         provisional_dir=prov_dir)
    prior = prior_consecutive_passes(con, row[0], new_class=stability_key(new_classes))
    decision = decide(cand, base, new_classes, prior, consecutive, thresholds)
    data_rule = manifest.get("data_rule")
    if data_rule is not None and not data_rule.get("passed"):
        decision.update(passed=False, current_pass=False, stability_count=0)
        decision["reasons"].append("data rule not met in the training dataset")
    metrics.update(candidate=cand, baseline=base, baseline_model=_rel(baseline), decision=decision, data_rule=data_rule)
    con.execute("UPDATE model_version SET metrics_json=?, gate_result=? WHERE id=?",
                (json.dumps(metrics), _gate_result(decision), row[0]))
    con.commit()
    gate_dir = ROOT / "data/gate"
    gate_dir.mkdir(parents=True, exist_ok=True)
    (gate_dir / f"model_{row[0]}_report.json").write_text(json.dumps(metrics, indent=2))
    report = format_report_live(cand, base, decision, data_rule)
    print(report)
    result = {"model_version": row[0], "decision": decision, "report": report, "promoted": False}
    if decision["passed"] and decision.get("provisional") and not approve_pass:
        print(f"PROVISIONAL PASS: not deployed, current_model stays {previous}. Check the tables above, then run\n"
              f"  python train/gate.py --test live+heldout --model {_rel(model_path)} --approve")
    elif decision["passed"] and decision.get("provisional"):
        weights = approve(con, row[0], config_path, live_dir, previous)
        print(f"APPROVED: {', '.join(new_classes)} -> AUTO; current_model = {_rel(weights)} (previous {previous})")
        result["promoted"] = True
    elif decision["passed"]:
        weights = promote_live(con, row[0], cand, new_classes, config_path, live_dir, previous)
        print(f"PROMOTED: {', '.join(new_classes)} -> AUTO; current_model = {_rel(weights)} "
              f"(previous {previous}); the running camera reloads it between frames")
        result["promoted"] = True
    else:
        print(f"Not deployed: current_model stays {previous}")
    con.close()
    return result
