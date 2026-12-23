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

from train.gate import (_iou, _poly_mask, frame_index, heldout_cutoff, new_class_names, prior_consecutive_passes,
                        stability_key_for)

ROOT = Path(__file__).resolve().parents[1]
TEST_RE = re.compile(r"^test_(.+)_(\d+)$")
# confusions worth a look in every report (shown even when 0): new class <-> look-alike old class
WATCH_PAIRS = [("yellow_cap", "beam_1x5_yellow"), ("yellow_pen", "beam_1x5_yellow"), ("brown_cylinder", "friction_pin_2L"),
               ("black_gear", "friction_pin_2L"), ("black_gear", "frictionless_pin_2L"), ("black_gear", "axle_pin_3L"),
               ("black_gear", "long_friction_pin_3L")]
TABLE_TITLES = {"live": "human-verified live test", "provisional": "provisional live test (human + propagated)",
                "heldout": "193 held-out video frames", "unseen": "live sessions not in the dataset (no labels)"}
REF_CONF = 0.7          # a baseline detection at >= this confidence is an old-class reference instance on live frames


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
def evaluate_rows(model, rows, names: list[str], device="mps", imgsz=960, conf=0.5, keep: bool = False) -> dict:
    """Mask-IoU >= 0.5 greedy matching; classes matched by name over `names` (+ miss / false-positive slot).
    Returns {class: {precision, recall, tp, fp, fn} | None if the model lacks the class, '_groups': per group,
    '_confusion': (n+1)x(n+1), '_frames': n} (+ '_raw' polygons per frame with keep=True, see score_raw)."""
    if isinstance(model, (str, Path)):
        from ultralytics import YOLO
        model = YOLO(str(model))
    model_names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    cmap = {int(i): (names.index(n) if n in names else None) for i, n in model_names.items()}
    known = sorted({i for i in cmap.values() if i is not None})
    raw = []
    for group, image_path, label_path, gt_names in rows:
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        h, w = image.shape[:2]
        gt = []
        for line in (label_path.read_text().splitlines() if label_path and Path(label_path).exists() else []):
            v = line.split()
            if len(v) >= 7 and gt_names[int(v[0])] in names:
                poly = np.asarray(v[1:], np.float32).reshape(-1, 2)
                gt.append((names.index(gt_names[int(v[0])]), (poly * [w, h]).astype(np.float32)))
        result = model.predict(image, conf=conf, iou=0.5, imgsz=imgsz, device=device, verbose=False)[0]
        pred = []
        if result.masks is not None:
            for cls, score, xy in zip(result.boxes.cls.cpu().numpy().astype(int), result.boxes.conf.cpu().numpy(),
                                      result.masks.xy):
                cid = cmap.get(int(cls))
                if cid is not None and len(xy) >= 3:
                    pred.append((cid, float(score), np.asarray(xy, np.float32)))
        raw.append({"group": group, "image": str(image_path), "size": (h, w), "pred": pred, "gt": gt})
    out = score_raw(raw, names, known)
    if keep:
        out["_raw"] = raw
        out["_known"] = known
    return out


def score_raw(raw: list[dict], names: list[str], known, exclude: set | None = None) -> dict:
    """Score kept raw polygons (evaluate_rows): greedy mask-IoU >= 0.5 matching per frame. `exclude` holds
    (image, gt index) pairs left out of every score (label conflicts awaiting review): the GT object and every
    prediction on it (IoU >= 0.5) are dropped. A GT entry may carry a 3rd item, its class after the DB truth."""
    n = len(names)
    miss = n
    matrix = np.zeros((n + 1, n + 1), np.int64)
    groups: dict[str, np.ndarray] = {}
    frames = Counter()
    known = set(known)
    exclude = exclude or set()
    for item in raw:
        h, w = item["size"]
        gt_all = [(g[0], _poly_mask(g[1], w, h)) for g in item["gt"]]
        dropped = [m for i, (_, m) in enumerate(gt_all) if (item["image"], i) in exclude]
        gt = [g for i, g in enumerate(gt_all) if (item["image"], i) not in exclude]
        pred = [(p[0], _poly_mask(p[2], w, h)) for p in item["pred"]]
        if dropped:
            pred = [p for p in pred if not any(_iou(p[1], m) >= 0.5 for m in dropped)]
        g = groups.setdefault(item["group"], np.zeros((3, n), np.int64))      # rows: tp, fp, fn
        frames[item["group"]] += 1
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
                  heldout_limit: int | None = None, provisional_dir=None, unseen_rows=None) -> dict:
    """Tables live / heldout (+ provisional, + unseen). Live tables keep raw predictions ('_raw') for the
    old-class reference check (old_class_reference); run() strips them before storing."""
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    out = {"live": evaluate_rows(model, live_test_rows(test_dir, names), names, device, imgsz, conf, keep=True),
           "heldout": evaluate_rows(model, heldout_rows_named(datasets, heldout_limit), names, device, imgsz, conf),
           "model_names": [str(x) for x in (model.names.values() if isinstance(model.names, dict) else model.names)]}
    if provisional_dir is not None:
        out["provisional"] = evaluate_rows(model, live_test_rows(provisional_dir, names), names, device, imgsz, conf,
                                           keep=True)
    if unseen_rows:
        out["unseen"] = evaluate_rows(model, unseen_rows, names, device, imgsz, conf, keep=True)
    return out


def unseen_live_rows(con: sqlite3.Connection, manifest: dict, per_session: int = 100) -> list[tuple]:
    """Camera key frames of sessions that are NOT in the training dataset (recorded later, e.g. while previewing a
    candidate): no labels, used only for the old-class reference check. Up to `per_session` frames per session,
    evenly over time."""
    used = set(manifest.get("sessions") or [])
    rows = []
    sessions = [r[0] for r in con.execute("SELECT DISTINCT session FROM frame WHERE source='camera' AND session IS NOT NULL "
                                          "ORDER BY session")]
    for session in sessions:
        if session in used:
            continue
        paths = [Path(r[0]) for r in con.execute("SELECT image_path FROM frame WHERE source='camera' AND session=? "
                                                 "ORDER BY frame_idx", (session,))]
        paths = [p if p.is_absolute() else ROOT / p for p in paths]
        paths = [p for p in paths if p.is_file()]
        if len(paths) > per_session:
            paths = [paths[round(i)] for i in np.linspace(0, len(paths) - 1, per_session)]
        rows += [(f"unseen:{session}", p, None, []) for p in paths]
    return rows


def review_live_tables(cand: dict, base: dict, names: list[str], new_classes: list[str], old_names: list[str],
                       manifest: dict, db, cfg: dict, device: str, gate_dir: Path, row_id) -> dict:
    """DB truth for the live test labels, label conflicts (left out of the scores until answered, written to the
    Test review queue), the live tables rescored, and the old-class reference split into kept / corrected /
    suppressed / unexplained (train/gate_review.py), with contact sheets."""
    from train import gate_review as gr

    live_tables = [t for t in ("live", "provisional") if t in cand and "_raw" in cand[t] and "_raw" in base.get(t, {})]
    truth = judge = None
    if cfg.get("prototypes_dir") and cfg.get("cache_dir"):
        truth = gr.LiveTruth(sqlite3.connect(db), cfg, manifest)
        judge = gr.ReferenceJudge(truth, cfg, device="cpu" if device == "cpu" else device)
    conflicts = []
    if truth is not None:
        cand["live_truth"] = {}
        for t in live_tables:
            stats = gr.apply_truth(cand[t]["_raw"], names, truth)
            for rc, rb in zip(cand[t]["_raw"], base[t]["_raw"]):      # same frames, same GT for the baseline
                rb["gt"], rb["gt_info"] = list(rc["gt"]), rc["gt_info"]
            cand["live_truth"][t] = dict(stats)
            conflicts += gr.find_conflicts(cand[t]["_raw"], names, new_classes, t)
    exclude = {(c["image"], c["gt_index"]) for c in conflicts}
    for t in live_tables:                                  # rescore both models without the conflicts
        for tables in (cand, base):
            known = tables[t]["_known"]
            raw = tables[t]["_raw"]
            tables[t].update(score_raw(raw, names, known, exclude))
    groups = gr.conflict_sheets(conflicts, gate_dir / f"model_{row_id}_label_conflicts") if conflicts else []
    queue = gate_dir / "label_conflicts" / f"model_{row_id}.json"
    queue.parent.mkdir(parents=True, exist_ok=True)
    dataset = Path(manifest.get("live_test_dir") or "").name.replace("_live_test", "")
    queue.write_text(json.dumps({"model_version": row_id, "dataset": dataset, "groups": groups,
                                 "conflicts": conflicts}, indent=1))
    cand["label_conflicts"] = {"objects": len(conflicts), "groups": groups,
                               "by_table": dict(Counter(c["table"] for c in conflicts))}
    reference = {t: gr.old_class_reference(cand[t], base[t], old_names, judge, REF_CONF)
                 for t in ("unseen", "provisional" if "provisional" in cand else "live")
                 if t in cand and "_raw" in cand[t] and "_raw" in base.get(t, {})}
    sheets = gr.reference_sheets(reference, gate_dir / f"model_{row_id}_old_classes")
    for t in reference.values():
        t["examples"] = len(t["examples"])                 # counts only in the stored metrics
    cand["old_reference"] = reference
    return {"conflicts": conflicts, "groups": groups, "sheets": sheets, "queue": queue}


def strip_raw(tables: dict) -> None:
    for t in tables.values():
        if isinstance(t, dict):
            t.pop("_raw", None)
            t.pop("_known", None)


# ---------------------------------------------------------------- decision
def confusion_fraction(matrix, i: int) -> float:
    m = np.asarray(matrix)
    n = m.shape[0] - 1
    wrong = m[i, :n].sum() - m[i, i] + m[:n, i].sum() - m[i, i]
    return float(wrong / max(1, m[i, :].sum()))


def stability_key(new_classes, dataset: str | None = None) -> str:
    """Stability counter key: the new-class set AND the training dataset (old retrains never count)."""
    return stability_key_for(new_classes, dataset) if dataset else "live:" + ",".join(sorted(new_classes))


def confusion_pairs(table: dict, cls: str) -> dict:
    """Mistakes of one new class against every other class: {other: {"as_other": GT cls predicted other,
    "as_new": GT other predicted cls}} (misses / background false positives excluded)."""
    names, m = table["_names"], np.asarray(table["_confusion"])
    if cls not in names:
        return {}
    i = names.index(cls)
    return {o: {"as_other": int(m[i, j]), "as_new": int(m[j, i])} for j, o in enumerate(names)
            if o != cls and (m[i, j] or m[j, i])}


def decision_live(cand: dict, base: dict, new_classes: list[str], prior_passes: int = 0, consecutive: int = 2,
                  min_precision=0.95, min_recall=0.95, max_drop=0.02, max_confusion=0.02, *, new_table: str = "live",
                  old_tables=("heldout", "live"), old_classes: list[str] | None = None,
                  dataset: str | None = None) -> dict:
    """New classes: P/R >= thresholds overall and per session, confusion < max_confusion, on `new_table`.
    Old classes (the baseline's, by name): no P/R drop > max_drop vs the baseline on every table in `old_tables`."""
    reasons, per_session = [], {}
    live = cand[new_table]
    names = live["_names"]
    where = {"live": "live test", "provisional": "provisional test"}.get(new_table, new_table)
    for c in new_classes:
        m = live.get(c)
        if c not in names:
            reasons.append(f"{c}: no labels in the {where} (class not in the dataset)")
            continue
        if m is None:
            reasons.append(f"{c}: candidate model has no class {c}")
            continue
        if m["gt"] == 0:
            reasons.append(f"{c}: no instances in the {where}")
        if m["precision"] < min_precision:
            reasons.append(f"{c} precision {m['precision']:.3f} < {min_precision:.2f} ({where})")
        if m["recall"] < min_recall:
            reasons.append(f"{c} recall {m['recall']:.3f} < {min_recall:.2f} ({where})")
        for group, g in live["_groups"].items():
            st = g.get(c)
            if not st or (st["gt"] == 0 and st["fp"] == 0):
                continue
            per_session.setdefault(c, {})[group.split(":", 1)[1]] = st
            if st["precision"] < min_precision or st["recall"] < min_recall:
                reasons.append(f"{c} in session {group.split(':', 1)[1]}: P {st['precision']:.3f} R {st['recall']:.3f} "
                               f"(gt {st['gt']}) < {min_precision:.2f}")
    old = [n for n in (old_classes if old_classes is not None else names) if n not in new_classes]
    old_checked, measured_live = [], set()
    for test in old_tables:
        if test not in cand or test not in base:
            continue
        for nm in old:
            b, k = base[test].get(nm), cand[test].get(nm)
            if b is None or k is None or b["gt"] == 0:
                continue                                   # no labels of it here: the baseline reference judges it
            old_checked.append(f"{test}:{nm}")
            if test != "heldout":
                measured_live.add(nm)
            for metric in ("precision", "recall"):
                drop = b[metric] - k[metric]
                if drop > max_drop:
                    reasons.append(f"{nm} {metric} dropped {drop:.3f} on {test} (> {max_drop:.2f})")
    reference = cand.get("old_reference") or {}
    old_ref_checked = []
    for test in [t for t in ("unseen",) + tuple(old_tables) if t in reference]:
        where_ref = TABLE_TITLES.get(test, test)
        for nm in old:
            r = reference[test]["classes"].get(nm)
            if not r or r["ref"] == 0:
                continue
            old_ref_checked.append(f"{test}:{nm}")
            measured_live.add(nm)
            judged = r["judged"]
            if judged and r["unexplained"] / judged > max_drop:
                said = ", ".join(f"{o} {n}" for o, n in r.get("candidate_as", {}).items())
                reasons.append(f"{nm}: {r['unexplained']} unexplained of {judged} baseline detections lost on {where_ref} "
                               f"(R vs base {r['recall_vs_base']:.3f}; corrected {r['corrected']}, suppressed "
                               f"{r['suppressed']} not counted; candidate said: {said})")
    confusion = {c: confusion_fraction(live["_confusion"], names.index(c)) for c in new_classes if c in names}
    for c, f in confusion.items():
        if f >= max_confusion:
            pairs = ", ".join(f"{o} {v['as_other']}/{v['as_new']}" for o, v in confusion_pairs(live, c).items())
            reasons.append(f"{c} confusion {f:.3f} >= {max_confusion:.2f}" + (f" ({pairs})" if pairs else ""))
    passed = not reasons
    stability = prior_passes + 1 if passed else 0
    if passed and stability < consecutive:
        reasons.append(f"stability: {stability}/{consecutive} consecutive passing retrains")
    key = stability_key(new_classes, dataset)
    return {"passed": passed and stability >= consecutive, "current_pass": passed, "stability_count": stability,
            "stability_required": consecutive, "new_class": key, "stability_key": key,
            "new_classes": list(new_classes), "dataset": dataset, "test": f"{new_table}+heldout",
            "decided_on": new_table, "confusion": confusion, "per_session": per_session,
            "old_classes": old, "old_classes_checked": old_checked, "old_reference_checked": old_ref_checked,
            "old_classes_unmeasured_live": [n for n in old if n not in measured_live],
            "reasons": reasons}


def _f(m, key):
    return "   n/a" if m is None else f"{m[key]:6.3f}"


def _table(cand: dict, base: dict, test: str, new: list[str], decided: bool) -> list[str]:
    c_t, b_t = cand[test], base.get(test) or {}
    names = c_t["_names"]
    out = [f"{TABLE_TITLES.get(test, test)}: {c_t['_frames']} frames" + ("  <- DECIDES the new classes" if decided else
                                                                          ("  (old classes only)" if test == "heldout" else "  (reported)"))]
    out.append(f"  {'class':22s} {'P':>6s} {'R':>6s} {'TP':>5s} {'FP':>5s} {'FN':>5s} | {'base P':>6s} {'base R':>6s}  check")
    for nm in names:
        c, b = c_t.get(nm), b_t.get(nm)
        if nm in new:
            if test == "heldout":
                continue                               # not in the original videos
            check = "NEW (P,R >= 0.95)" if decided else "new"
        elif c is None or b is None:
            check = "n/a"
        elif b["gt"] == 0:
            check = "no labels here (see baseline reference)" if test != "heldout" else "not in this test"
        else:
            d = max(b["precision"] - c["precision"], b["recall"] - c["recall"])
            check = "ok" if d <= 0.02 else f"DROP {d:.3f}"
        cells = (f"{c['precision']:6.3f} {c['recall']:6.3f} {c['tp']:5d} {c['fp']:5d} {c['fn']:5d}" if c else
                 f"{'n/a':>6s} {'n/a':>6s} {'':5s} {'':5s} {'':5s}")
        out.append(f"  {nm:22s} {cells} | {_f(b, 'precision'):>6s} {_f(b, 'recall'):>6s}  {check}")
    if test != "heldout":
        out.append(f"  per session (candidate):")
        out.append(f"    {'class':16s} {'session':16s} {'GT':>4s} {'TP':>4s} {'FP':>4s} {'FN':>4s} {'P':>6s} {'R':>6s}")
        for c in new:
            for group, g in c_t["_groups"].items():
                r = g.get(c)
                if r and (r["gt"] or r["fp"]):
                    out.append(f"    {c:16s} {group.split(':', 1)[1]:16s} {r['gt']:4d} {r['tp']:4d} {r['fp']:4d} {r['fn']:4d} "
                               f"{r['precision']:6.3f} {r['recall']:6.3f}")
        out.append("  confusion (candidate; 'GT new -> predicted other' / 'GT other -> predicted new'):")
        for c in new:
            pairs = confusion_pairs(c_t, c)
            watched = [o for a, o in WATCH_PAIRS if a == c and o in names]
            shown = ", ".join(f"{o} {pairs.get(o, {'as_other': 0})['as_other']}/{pairs.get(o, {'as_new': 0})['as_new']}"
                              for o in dict.fromkeys(watched + list(pairs)))
            frac = confusion_fraction(c_t["_confusion"], names.index(c)) if c in names else 0.0
            out.append(f"    {c:16s} {frac:6.3f}  {shown or 'none'}")
    out.append("")
    return out


def _conflict_lines(cand: dict) -> list[str]:
    conflicts = cand.get("label_conflicts") or {}
    groups = conflicts.get("groups") or []
    if not groups:
        return []
    out = [f"label conflicts awaiting review: {conflicts.get('objects', 0)} objects in {len(groups)} group(s) "
           "(old-class label from the base model, candidate says a new class; left out of both classes' scores, "
           "answer them in the dashboard: Test review -> Label conflicts, then rerun the gate)"]
    for g in groups:
        tables = ", ".join(f"{t} {n}" for t, n in g["tables"].items())
        out.append(f"  #{g['group']:<2d} session {g['session']}: label {g['label']} ({g['label_origin']}) vs candidate "
                   f"{g['candidate']}: {g['objects']} objects ({tables})  sheet {_rel(g['sheet'])}")
    out.append("")
    return out


def _reference_lines(cand: dict, decision: dict, max_drop: float = 0.02) -> list[str]:
    reference = cand.get("old_reference") or {}
    if not reference:
        return []
    old = decision.get("old_classes") or []
    out = []
    for test, ref in reference.items():
        frames = (cand.get(test) or {}).get("_frames", "?")
        out.append(f"old classes vs baseline detections on {TABLE_TITLES.get(test, test)}: {frames} frames "
                   f"(reference = baseline detections >= {ref['ref_conf']:.2f} on unlabelled objects)")
        out.append(f"  {'class':22s} {'ref':>5s} {'kept':>5s} {'corr.':>5s} {'supp.':>5s} {'unexpl.':>7s} {'R vs base':>9s}  check"
                   "   (R vs base = kept / (ref - corrected - suppressed))")
        for nm in old:
            r = ref["classes"].get(nm)
            if not r or not r["ref"]:
                out.append(f"  {nm:22s} {0:5d} {'':5s} {'':5s} {'':5s} {'':7s} {'':>9s}  not seen")
                continue
            bad = r["judged"] and r["unexplained"] / r["judged"] > max_drop
            rec = "n/a" if r["recall_vs_base"] is None else f"{r['recall_vs_base']:.3f}"
            said = ", ".join(f"{o} {n}" for o, n in r.get("candidate_as", {}).items())
            out.append(f"  {nm:22s} {r['ref']:5d} {r['kept']:5d} {r['corrected']:5d} {r['suppressed']:5d} "
                       f"{r['unexplained']:7d} {rec:>9s}  {'DROP' if bad else 'ok'}"
                       + (f"  (candidate said: {said})" if said else ""))
        sessions = []
        for group, per in sorted(ref["groups"].items()):
            for nm, g in per.items():
                if g.get("unexplained"):
                    sessions.append(f"{nm} {group.split(':', 1)[1]} {g['unexplained']}/{g['ref']}")
        if sessions:
            out.append("  unexplained per session: " + ", ".join(sessions))
        out.append("")
    unmeasured = decision.get("old_classes_unmeasured_live") or []
    if unmeasured:
        out.append("old classes NOT measured on any live frame (no labels, no baseline detection): " + ", ".join(unmeasured))
        out.append("")
    return out


def format_report_live(cand: dict, base: dict, decision: dict, data_rule: dict | None = None) -> str:
    new = decision["new_classes"]
    decided = decision.get("decided_on") or ("provisional" if decision.get("provisional") else "live")
    out = [f"new classes (by name, candidate vs baseline): {', '.join(new)}",
           f"old classes (baseline): {', '.join(decision.get('old_classes') or [])}", ""]
    truth = cand.get("live_truth") or {}
    if truth:
        out.append("live test labels now (DB): " + ", ".join(f"{t}: " + ", ".join(f"{k} {v}" for k, v in c.items())
                                                         for t, c in truth.items()))
        out.append("")
    for test in ("live", "provisional", "heldout"):
        if test in cand:
            out += _table(cand, base, test, new, test == decided)
    out += _conflict_lines(cand)
    out += _reference_lines(cand, decision)
    if decision.get("provisional"):
        hv = decision.get("human_verified") or {}
        out.append(f"human-verified table alone: {'pass' if hv.get('passed') else 'FAIL'}"
                   + "".join(f"\n  - {r}" for r in hv.get("reasons", [])))
    if data_rule is not None:
        out.append(f"data rule (>= 30 instances, >= 2 sessions per new class): {'PASS' if data_rule.get('passed') else 'FAIL'}")
    out.append(f"stability ({decision.get('stability_key')}): {decision['stability_count']}/{decision['stability_required']} "
               "consecutive metric-passing retrains of this class set on this dataset")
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


def revoke_deploy(con: sqlite3.Connection, row_ids, config_path: Path, live_dir: Path, restore_model: str,
                  classes_to_learning=(), restore_class_metrics: dict | None = None, reason: str = "") -> None:
    """Undo deployments that should not have happened (e.g. an auto-deploy by the wrong gate): model rows
    no longer deployed and marked revoked, config current_model = restore_model (+ reload.flag), the given
    classes back to LEARNING, AUTO metrics of other classes restored."""
    for row_id in row_ids:
        raw = con.execute("SELECT metrics_json FROM model_version WHERE id=?", (row_id,)).fetchone()
        metrics = json.loads((raw[0] if raw else None) or "{}")
        metrics["revoked"] = {"reason": reason, "restored": _rel(restore_model)}
        con.execute("UPDATE model_version SET deployed_at=NULL, metrics_json=?, gate_result=? WHERE id=?",
                    (json.dumps(metrics), f"revoked: {reason}", row_id))
    for c in classes_to_learning:
        con.execute("UPDATE part_class SET status='LEARNING', precision=NULL, recall=NULL WHERE name=?", (c,))
    for c, m in (restore_class_metrics or {}).items():
        con.execute("UPDATE part_class SET precision=?, recall=? WHERE name=?", (m.get("precision"), m.get("recall"), c))
    con.commit()
    set_current_model(config_path, restore_model)
    write_reload_flag(live_dir, restore_model)


# ---------------------------------------------------------------- CLI (called by gate.py --test live+heldout)
def decide(cand: dict, base: dict, new_classes: list[str], prior: int = 0, consecutive: int = 2,
           thresholds: dict | None = None, old_classes: list[str] | None = None, dataset: str | None = None) -> dict:
    """New classes judged on the live test, or, for a provisional dataset, on the provisional test (the
    human-verified table is judged too and stored as decision['human_verified'], for the record). Old classes
    must hold on the held-out video frames AND on every live table."""
    kw = dict(thresholds or {}, old_classes=old_classes, dataset=dataset)
    live_tables = tuple(t for t in ("live", "provisional") if t in cand)
    if "provisional" not in cand:
        return decision_live(cand, base, new_classes, prior, consecutive, new_table="live",
                             old_tables=("heldout",) + live_tables, **kw)
    decision = decision_live(cand, base, new_classes, prior, consecutive, new_table="provisional",
                             old_tables=("heldout",) + live_tables, **kw)
    human = decision_live(cand, base, new_classes, 0, 1, new_table="live", old_tables=("live",), **kw)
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
    if decision.get("label_conflicts_pending"):
        raise SystemExit(f"{decision['label_conflicts_pending']} label conflicts were left out of this gate result: answer "
                         "them (dashboard Test review -> Label conflicts) and rerun the gate before approving")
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
        thresholds: dict | None = None, approve_pass: bool = False, unseen_per_session: int = 100,
        gate_dir: Path | None = None) -> dict:
    if not cfg and Path(config_path).is_file():
        cfg = yaml.safe_load(Path(config_path).read_text()) or {}     # current_model of the config we deploy to
    cfg = cfg or {}
    live_dir = Path(live_dir or ROOT / "data/live")
    gate_dir = Path(gate_dir or ROOT / "data/gate")          # reports, contact sheets, label-conflict queue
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
    names = manifest["names"]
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
    baseline = baseline or manifest.get("base_model") or registration.get("parent_weights") or previous
    baseline = Path(baseline) if Path(baseline).is_absolute() else ROOT / baseline
    datasets = [ROOT / d if not Path(d).is_absolute() else Path(d) for d in cfg.get("datasets", [])]
    unseen = unseen_live_rows(con, manifest, unseen_per_session) if unseen_per_session else []
    if unseen:
        print(f"old-class check also on {len(unseen)} key frames of live sessions not in the dataset: "
              + ", ".join(sorted({r[0].split(':', 1)[1] for r in unseen})))
    cand = evaluate_live(model_path, names, test_dir, datasets, device, imgsz, heldout_limit=heldout_limit,
                         provisional_dir=prov_dir, unseen_rows=unseen)
    base = evaluate_live(baseline, names, test_dir, datasets, device, imgsz, heldout_limit=heldout_limit,
                         provisional_dir=prov_dir, unseen_rows=unseen)
    new_classes = new_class_names(cand["model_names"], base["model_names"])        # by name, never by id
    old_names = [n for n in base["model_names"] if n not in new_classes]
    review = review_live_tables(cand, base, names, new_classes, old_names, manifest, db, cfg, device,
                                gate_dir, row[0])
    strip_raw(cand)
    strip_raw(base)
    if sorted(new_classes) != sorted(manifest.get("new_classes", [])):
        print(f"note: the dataset lists new classes {manifest.get('new_classes')}; by name the candidate adds {new_classes}")
    dataset = manifest_path.parent.name
    key = stability_key(new_classes, dataset)
    prior = prior_consecutive_passes(con, row[0], key=key)
    decision = decide(cand, base, new_classes, prior, consecutive, thresholds,
                      old_classes=list(base["model_names"]), dataset=dataset)
    decision["label_conflicts_pending"] = len(review["conflicts"])
    data_rule = manifest.get("data_rule")
    if data_rule is not None and not data_rule.get("passed"):
        decision.update(passed=False, current_pass=False, stability_count=0)
        decision["reasons"].append("data rule not met in the training dataset")
    metrics.update(candidate=cand, baseline=base, baseline_model=_rel(baseline), decision=decision, data_rule=data_rule)
    con.execute("UPDATE model_version SET metrics_json=?, gate_result=? WHERE id=?",
                (json.dumps(metrics), _gate_result(decision), row[0]))
    con.commit()
    gate_dir.mkdir(parents=True, exist_ok=True)
    (gate_dir / f"model_{row[0]}_report.json").write_text(json.dumps(metrics, indent=2))
    report = format_report_live(cand, base, decision, data_rule)
    print(report)
    print(f"old-class contact sheets (<class>_<kept|corrected|suppressed|unexplained>.jpg): {_rel(review['sheets'])}")
    result = {"model_version": row[0], "decision": decision, "report": report, "promoted": False}
    if not new_classes:
        decision.update(passed=False, current_pass=False, stability_count=0)
        decision["reasons"].append("the candidate has no class the baseline lacks: nothing to promote")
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
