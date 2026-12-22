"""Build an 8-class YOLO-seg retraining dataset from verified new-class labels plus replay.

New-class frames: frames whose every new-class detection is a verified label, from all requested
videos, spread evenly over time, capped at --max-frames with no video above --max-share. The gate's
held-out test frames (last 10% of each video) are never used. --val-frac of the chosen frames form
a real Ultralytics val split (originals only); train frames are oversampled and get one Part A
lighting-augmented copy. Old-class labels on new-class frames come from stored M0 predictions
(conf >= 0.5), dropping any that overlap a verified new-class polygon.

Replay: --replay frames from data/m0_dataset/train (same seeded selection as v1), remapped to the
8-class order, with the hidden blue pin inpainted out using the source annotation polygons.

Refuses to build unless the section-17 data rule holds (>= 30 verified instances, >= 2 videos).

    python train/build_dataset.py --videos all --db data/sim/ezyZip-2/hitl.db --name v2_multi --zip
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
import sqlite3
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from core.config import load_config
from train.gate import NAMES, NEW_CLASS, check_data_rule, heldout_cutoff

NEW_ID = NAMES.index(NEW_CLASS)


def poly_points(value):
    v = json.loads(value) if isinstance(value, str) else value
    a = np.asarray(v, np.float32)
    return a.reshape(-1, 2) if a.size >= 6 else np.empty((0, 2), np.float32)


def yolo_line(cls, pts, w, h):
    p = np.asarray(pts, np.float32).reshape(-1, 2).copy()
    if len(p) < 3: return None
    p[:, 0] = np.clip(p[:, 0] / w, 0, 1); p[:, 1] = np.clip(p[:, 1] / h, 0, 1)
    return str(cls) + " " + " ".join(f"{x:.6f}" for x in p.ravel())


def _mask(pts, w, h):
    m = np.zeros((h, w), np.uint8); cv2.fillPoly(m, [np.asarray(pts, np.float32).reshape(-1, 2).astype(np.int32)], 1); return m


def _overlap(a, b):
    """Intersection over the smaller mask, so a prediction covering a pin is caught either way."""
    inter = np.logical_and(a, b).sum(); return inter / max(1, min(a.sum(), b.sum()))


def allocate(available: dict[str, int], max_frames: int, max_share: float) -> dict[str, int]:
    """Water-fill max_frames over videos, then cap every video at max_share of the total."""
    q = {v: 0 for v in available}; left = max_frames
    while left > 0:
        open_ = [v for v in q if q[v] < available[v]]
        if not open_: break
        for v in sorted(open_, key=lambda v: q[v]):
            if left == 0: break
            q[v] += 1; left -= 1
    while True:
        total = sum(q.values()); big = max(q, key=q.get)
        if total == 0 or q[big] <= max_share * total: return q
        others = total - q[big]
        q[big] = max(0, math.floor(max_share / (1 - max_share) * others))


def spread(items: list, n: int) -> list:
    """n items evenly spaced over the list (which is sorted by frame index)."""
    if n >= len(items): return list(items)
    if n <= 0: return []
    idx = np.unique(np.round(np.linspace(0, len(items) - 1, n)).astype(int))
    return [items[i] for i in idx]


def eligible_frames(con, video_dirs: dict[str, Path]) -> dict[str, list[dict]]:
    """Complete verified new-class frames per video, excluding the gate's held-out frames."""
    out = defaultdict(list); skipped = Counter()
    rows = con.execute("""SELECT f.id frame_id,f.video,f.frame_idx,f.image_path,f.blur_score,
          SUM(CASE WHEN l.verified=1 THEN 1 ELSE 0 END) n_verified, COUNT(*) n_total
          FROM frame f JOIN detection d ON d.frame_id=f.id JOIN label l ON l.detection_id=d.id
          JOIN part_class c ON c.id=l.class_id
          WHERE c.name=? AND d.deleted=0 GROUP BY f.id ORDER BY f.video,f.frame_idx""", (NEW_CLASS,)).fetchall()
    cutoffs = {v: heldout_cutoff(d) for v, d in video_dirs.items()}
    for r in rows:
        v = r["video"]
        if v not in video_dirs: continue
        if r["frame_idx"] > cutoffs[v]: skipped[(v, "heldout")] += 1; continue
        if r["n_verified"] != r["n_total"] or r["n_verified"] == 0: skipped[(v, "incomplete")] += 1; continue
        polys = con.execute("""SELECT l.polygon FROM label l JOIN detection d ON d.id=l.detection_id
              JOIN part_class c ON c.id=l.class_id WHERE d.frame_id=? AND c.name=? AND l.verified=1 AND d.deleted=0""",
              (r["frame_id"], NEW_CLASS)).fetchall()
        polys = [poly_points(p[0]).tolist() for p in polys]
        polys = [p for p in polys if len(p) >= 3]
        if not polys: skipped[(v, "no polygon")] += 1; continue
        out[v].append({"frame_id": r["frame_id"], "video": v, "frame_idx": r["frame_idx"],
                       "image_path": r["image_path"], "blur_score": r["blur_score"], "polygons": polys})
    return dict(out), skipped


def gt_new_class_count(video_dir: Path, image_path: str) -> int:
    """Simulation-only diagnostic: blue pins in the GT of this frame (not used to build labels)."""
    lab = video_dir / "train/labels" / (Path(image_path).stem + ".txt")
    if not lab.exists(): return 0
    return sum(1 for line in lab.read_text().splitlines() if line.split() and int(line.split()[0]) == NEW_ID)


def m0_known_parts(model, image_path, pin_polys, w, h, imgsz=960):
    """Fresh M0 prediction (conf >= 0.5): known-class (NAMES id, polygon) pairs, mapped by name.
    Predictions overlapping a verified new-class polygon are dropped (M0 calling a pin an old part)."""
    r = model.predict(str(image_path), conf=.5, iou=.5, imgsz=imgsz, device=load_config()["device"], verbose=False)[0]
    pins = [_mask(p, w, h) for p in pin_polys]; out = []; dropped = 0
    if r.masks is None: return out, dropped
    for c, xy in zip(r.boxes.cls.cpu().numpy().astype(int), r.masks.xy):
        name = r.names[int(c)]
        if name not in NAMES or name == NEW_CLASS or len(xy) < 3: continue
        if any(_overlap(_mask(xy, w, h), m) > .3 for m in pins): dropped += 1; continue
        out.append((NAMES.index(name), np.asarray(xy, np.float32)))
    return out, dropped


def consistency_reason(fr, legend: dict, blur_threshold: float, tolerate_missing: int = 0) -> str | None:
    """None if the frame holds the exact expected part set (Part A rule), else why it is rejected."""
    if (fr.get("blur_score") or 0) > blur_threshold: return "blurred"
    have = Counter(NAMES[c] for c, _ in fr["known"]); have[NEW_CLASS] = len(fr["polygons"])
    diff = {n: have[n] - legend[n] for n in NAMES if have[n] != legend[n]}
    if not diff: return None
    if any(d > 0 for d in diff.values()) or -sum(diff.values()) > tolerate_missing:
        return "count " + ",".join(f"{n}{d:+d}" for n, d in sorted(diff.items()))
    return None


def frame_lines(fr, w, h):
    lines = [yolo_line(NEW_ID, p, w, h) for p in fr["polygons"]]
    lines += [yolo_line(c, pts, w, h) for c, pts in fr["known"]]
    return [x for x in lines if x]


def replay_source_label(src: Path) -> Path | None:
    """Annotation label for an m0_dataset image named <video_tag>_<idx>_<roboflow hash>.jpg."""
    m = re.match(r"(ezyZip(?:_\d)?)_(\d{6})_(.+)$", src.stem)
    if not m: return None
    video = m.group(1).replace("_", "-"); rf = m.group(3)
    hits = list((ROOT / f"data/annotations/{video}/train/labels").glob(f"*.rf.{rf}.txt"))
    return hits[0] if hits else None


def build(db_path: Path, out: Path, videos: list[str] | None = None, max_frames: int = 80, max_share: float = .5,
          val_frac: float = .15, oversample: int = 2, augment: bool = True, replay_n: int = 120, seed: int = 17,
          make_zip: bool = False, clean: bool = False, tolerate_missing: int = 0, replay_mode: str = "spread"):
    cfg = load_config()
    video_dirs = {Path(d).name: Path(d) for d in cfg["datasets"]}
    if videos: video_dirs = {v: video_dirs[v] for v in videos}
    con = sqlite3.connect(db_path); con.row_factory = sqlite3.Row
    class_by_row = {r["id"]: r["name"] for r in con.execute("SELECT id,name FROM part_class")}
    frames, skipped = eligible_frames(con, video_dirs)
    from ultralytics import YOLO
    m0_model = YOLO(cfg["m0_weights"]); legend = cfg["part_legend"]
    rejected = {v: Counter() for v in video_dirs}; complete = {v: len(frames.get(v, [])) for v in video_dirs}
    for v in list(frames):
        kept = []
        for fr in frames[v]:
            img = cv2.imread(fr["image_path"]); h, w = img.shape[:2]
            fr["known"], fr["m0_dropped"] = m0_known_parts(m0_model, fr["image_path"], fr["polygons"], w, h)
            why = consistency_reason(fr, legend, float(cfg["blur_threshold"]), tolerate_missing) if clean else None
            if why: rejected[v][why] += 1
            else: kept.append(fr)
        frames[v] = kept
    available = {v: len(frames.get(v, [])) for v in video_dirs}
    quotas = allocate({v: n for v, n in available.items() if n}, max_frames, max_share)
    chosen = {v: spread(frames[v], q) for v, q in quotas.items() if q}

    # Val split: every ~1/val_frac-th chosen frame of each video, evenly over time; never augmented.
    split = {}
    for v, lst in chosen.items():
        n_val = round(len(lst) * val_frac) if len(lst) >= 4 else 0
        val_ids = {f["frame_id"] for f in spread(lst[1:-1] if len(lst) > 2 else lst, n_val)}
        for f in lst: split[f["frame_id"]] = "val" if f["frame_id"] in val_ids else "train"

    per_video_instances = Counter({v: sum(len(f["polygons"]) for f in lst) for v, lst in chosen.items()})
    rule = check_data_rule(dict(per_video_instances))
    if not rule["passed"]:
        con.close()
        raise SystemExit("Data rule not met, dataset NOT built: " + "; ".join(rule["reasons"]) +
                         f"\nframes kept per video: {available}; rejected: { {v: dict(r) for v, r in rejected.items()} }")

    if out.exists(): raise SystemExit(f"{out} already exists; pick another --name or remove it")
    for s in ("train", "val"):
        (out / s / "images").mkdir(parents=True); (out / s / "labels").mkdir()
    from core.partA.light_bg_aug import lighting
    counts = {s: Counter() for s in ("train", "val")}; images = Counter()
    manifest = {"db": str(db_path), "seed": seed, "max_frames": max_frames, "max_share": max_share, "val_frac": val_frac,
                "oversample": oversample, "augment": augment, "data_rule": rule, "available_frames": available,
                "clean": clean, "tolerate_missing": tolerate_missing, "part_legend": legend,
                "complete_verified_frames": complete, "rejected": {v: dict(r) for v, r in rejected.items()},
                "known_labels_from": "fresh M0 prediction (conf>=0.5), pin overlaps dropped",
                "skipped": {f"{v}:{why}": n for (v, why), n in skipped.items()},
                "frames": [], "replay": [], "per_video": {}}

    def write(split_, name, img, lines):
        cv2.imwrite(str(out / split_ / "images" / f"{name}.jpg"), img)
        (out / split_ / "labels" / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        images[split_] += 1
        for line in lines: counts[split_][NAMES[int(line.split()[0])]] += 1

    for v in video_dirs:
        if v in chosen: continue
        manifest["per_video"][v] = {"frames_train": 0, "frames_val": 0, "instances_train": 0, "instances_val": 0, "train_images": 0,
                                    "frame_idx_range": None, "heldout_cutoff": heldout_cutoff(video_dirs[v]),
                                    "m0_labels_dropped_on_pin": 0, "gt_pins_unlabelled": 0}
    for v, lst in chosen.items():
        pv = {"frames_train": 0, "frames_val": 0, "instances_train": 0, "instances_val": 0,
              "train_images": 0, "frame_idx_range": [lst[0]["frame_idx"], lst[-1]["frame_idx"]],
              "heldout_cutoff": heldout_cutoff(video_dirs[v]), "m0_labels_dropped_on_pin": 0, "gt_pins_unlabelled": 0}
        for fr in lst:
            img = cv2.imread(fr["image_path"])
            if img is None: raise FileNotFoundError(fr["image_path"])
            h, w = img.shape[:2]; lines = frame_lines(fr, w, h); dropped = fr["m0_dropped"]
            s = split[fr["frame_id"]]; tag = v.replace("-", "_"); name = f"new_{tag}_{fr['frame_idx']:06d}"
            write(s, name, img, lines)
            files = [name]
            if s == "train":
                for rep in range(1, oversample):
                    write(s, f"{name}_dup{rep}", img, lines); files.append(f"{name}_dup{rep}")
                if augment:
                    write(s, f"{name}_aug", lighting(img, np.random.default_rng(seed + fr["frame_idx"])), lines); files.append(f"{name}_aug")
                pv["train_images"] += len(files)
            pv[f"frames_{s}"] += 1; pv[f"instances_{s}"] += len(fr["polygons"])
            pv["m0_labels_dropped_on_pin"] += dropped
            pv["gt_pins_unlabelled"] += max(0, gt_new_class_count(video_dirs[v], fr["image_path"]) - len(fr["polygons"]))
            manifest["frames"].append({"video": v, "frame_idx": fr["frame_idx"], "split": s, "files": files,
                                       "verified_objects": len(fr["polygons"]), "m0_labels_dropped": dropped})
        manifest["per_video"][v] = pv
    con.close()

    # Replay from M0 train; held-out frames are excluded defensively.
    m0 = ROOT / "data/m0_dataset"; m0_names = yaml.safe_load((m0 / "data.yaml").read_text())["names"]
    candidates = sorted((m0 / "train/images").glob("*.jpg"))
    if replay_mode == "random":   # v1/v2 selection
        random.Random(seed).shuffle(candidates); candidates = candidates[:replay_n]
    else:                         # equal share per video, evenly spaced in time
        by_vid = defaultdict(list)
        for c in candidates: by_vid[re.match(r"(ezyZip(?:_\d)?)_", c.stem).group(1)].append(c)
        q = allocate({v: len(l) for v, l in by_vid.items()}, replay_n, 1.0)
        candidates = [c for v in sorted(by_vid) for c in spread(by_vid[v], q[v])]
    cutoffs = {v: heldout_cutoff(d) for v, d in {Path(d).name: Path(d) for d in cfg["datasets"]}.items()}
    rcount = Counter()
    for src in candidates:
        m = re.match(r"(ezyZip(?:_\d)?)_(\d{6})_", src.stem); vid = m.group(1).replace("_", "-"); idx = int(m.group(2))
        if idx > cutoffs[vid]: raise RuntimeError(f"replay frame {src.name} is a gate held-out frame")
        lab = m0 / "train/labels" / (src.stem + ".txt"); lines = []
        for raw in (lab.read_text().splitlines() if lab.exists() else []):
            f = raw.split()
            if len(f) >= 7: f[0] = str(NAMES.index(m0_names[int(f[0])])); lines.append(" ".join(f))
        image = cv2.imread(str(src))
        if image is None: continue
        hidden = []; gt = replay_source_label(src)
        if gt is None: raise RuntimeError(f"no source annotation for replay frame {src.name}; cannot inpaint the hidden class")
        for raw in gt.read_text().splitlines():
            f = raw.split()
            if f and int(f[0]) == NEW_ID: hidden.append(np.asarray(f[1:], np.float32).reshape(-1, 2))
        if hidden:
            h, w = image.shape[:2]; mask = np.zeros((h, w), np.uint8)
            for pts in hidden: cv2.fillPoly(mask, [(pts * [w, h]).astype(np.int32)], 255)
            mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
            image = cv2.inpaint(image, mask, 5, cv2.INPAINT_TELEA)
        name = f"replay_{len(manifest['replay']):04d}"; write("train", name, image, lines); rcount[vid] += 1
        manifest["replay"].append({"file": name, "path": str(src), "video": vid, "hidden_inpaint_polygons": len(hidden)})

    manifest["counts_per_class"] = {s: {n: counts[s][n] for n in NAMES} for s in counts}
    manifest["images"] = dict(images); manifest["replay_per_video"] = dict(rcount); manifest["replay_mode"] = replay_mode
    (out / "data.yaml").write_text(f"path: {out.resolve()}\ntrain: train/images\nval: val/images\nnc: 8\nnames:\n" + "".join(f"- {n}\n" for n in NAMES))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print_manifest(manifest, out)
    if make_zip: print(f"Wrote {zip_dataset(out)}")
    return manifest


def print_manifest(m, out):
    total_frames = sum(p["frames_train"] + p["frames_val"] for p in m["per_video"].values())
    print(f"Dataset: {out}")
    if m.get("clean"):
        print(f"Consistency check (not blurred, M0 known parts + verified pins == legend {m['part_legend']}):")
        for v in m["per_video"]:
            print(f"  {v:10s} complete verified frames {m['complete_verified_frames'].get(v, 0):4d}  kept {m['available_frames'].get(v, 0):4d}  "
                  f"rejected {sum(m['rejected'].get(v, {}).values()):4d} {m['rejected'].get(v, {})}")
    print(f"{'video':10s} {'avail':>5s} {'train fr':>8s} {'val fr':>6s} {'share':>6s} {'inst tr':>7s} {'inst val':>8s} {'train img':>9s} {'idx range':>11s} {'cutoff':>6s} {'replay':>6s}")
    for v, p in m["per_video"].items():
        n = p["frames_train"] + p["frames_val"]
        if not n: print(f"{v:10s} {m['available_frames'].get(v, 0):5d}  (no new-class frames)  replay {m['replay_per_video'].get(v, 0)}"); continue
        print(f"{v:10s} {m['available_frames'][v]:5d} {p['frames_train']:8d} {p['frames_val']:6d} {n/total_frames:6.1%} "
              f"{p['instances_train']:7d} {p['instances_val']:8d} {p['train_images']:9d} {str(p['frame_idx_range']):>11s} "
              f"{p['heldout_cutoff']:6d} {m['replay_per_video'].get(v, 0):6d}")
    print(f"data rule: {'PASS' if m['data_rule']['passed'] else 'FAIL'} ({m['data_rule']['instances']} instances from {m['data_rule']['videos']})")
    print(f"images: {m['images']}; replay frames: {len(m['replay'])} ({sum(r['hidden_inpaint_polygons'] for r in m['replay'])} blue-pin polygons inpainted)")
    for s, c in m["counts_per_class"].items(): print(f"{s} instances per class: {c}")
    print("diagnostics: M0 labels dropped on pins", {v: p["m0_labels_dropped_on_pin"] for v, p in m["per_video"].items()},
          "| GT pins left unlabelled in chosen frames", {v: p["gt_pins_unlabelled"] for v, p in m["per_video"].items()})


def zip_dataset(ds: Path) -> Path:
    """Portable archive (data.yaml path: .) with the dataset folder at the top level."""
    zip_path = ds.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(ds.rglob("*")):
            if not f.is_file(): continue
            rel = f.relative_to(ds).as_posix()
            if rel == "data.yaml": z.writestr(f"{ds.name}/data.yaml", re.sub(r"^path:.*$", "path: .", f.read_text(), flags=re.M))
            else: z.write(f, f"{ds.name}/{rel}")
    return zip_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["video", "live"], default="video",
                    help="video: simulated/replay labels (Day 3); live: camera key-frame labels (train/live_dataset.py)")
    ap.add_argument("--classes", default=None, help="--source live: comma-separated LABELLED/LEARNING classes (default all)")
    ap.add_argument("--base", type=Path, default=None, help="--source live: base model (default config current_model)")
    ap.add_argument("--check", action="store_true", help="--source live: only report the clean-frame rule and data rule")
    ap.add_argument("--max-background", type=int, default=30)
    ap.add_argument("--overwrite", action="store_true", help="--source live: rebuild an existing, never zipped/registered dataset")
    ap.add_argument("--min-test", type=int, default=None, help="--source live: human test instances per class (config live_test_target)")
    ap.add_argument("--provisional-test", action="store_true",
                    help="--source live: hold out whole sessions as a PROVISIONAL test set (human + propagated labels, "
                         "never trained on) instead of requiring >= live_test_target human test instances")
    ap.add_argument("--test-sessions", default=None,
                    help="with --provisional-test: comma-separated sessions to hold out (default: chosen automatically)")
    ap.add_argument("--provisional-max-sessions", type=int, default=3,
                    help="with --provisional-test: most sessions the automatic choice may hold out")
    ap.add_argument("--videos", default="all", help="comma-separated video names or 'all'")
    ap.add_argument("--db", type=Path, default=ROOT / "data/sim/ezyZip-2/hitl.db")
    ap.add_argument("--name", default=None, help="dataset folder under data/retrain/, e.g. v2_multi")
    ap.add_argument("--max-frames", type=int, default=80); ap.add_argument("--max-share", type=float, default=.5)
    ap.add_argument("--val-frac", type=float, default=.15); ap.add_argument("--oversample", type=int, default=2)
    ap.add_argument("--no-augment", action="store_true"); ap.add_argument("--replay", type=int, default=120)
    ap.add_argument("--seed", type=int, default=17); ap.add_argument("--zip", action="store_true")
    ap.add_argument("--clean", action="store_true", help="keep only non-blurred frames with the exact legend part set")
    ap.add_argument("--tolerate-missing", type=int, default=0, help="with --clean: allow this many known parts missed by M0")
    ap.add_argument("--replay-mode", choices=["spread", "random"], default="spread")
    a = ap.parse_args()
    if a.source == "live":
        from train.live_dataset import build_live
        live_db = a.db if "--db" in sys.argv else ROOT / load_config()["db_path"]
        build_live(live_db, ROOT / "data/retrain" / (a.name or "live_check"),
                   a.classes.split(",") if a.classes else None, base_weights=a.base,
                   replay_n=a.replay if "--replay" in sys.argv else 250, val_frac=a.val_frac, oversample=a.oversample,
                   augment=not a.no_augment, max_background=a.max_background, seed=a.seed, make_zip=a.zip,
                   check_only=a.check or not a.name, overwrite=a.overwrite, min_test=a.min_test,
                   provisional_test=a.provisional_test or bool(a.test_sessions),
                   test_sessions=a.test_sessions.split(",") if a.test_sessions else None,
                   provisional_max_sessions=a.provisional_max_sessions)
        sys.exit(0)
    if not a.name: ap.error("--name is required")
    build(a.db, ROOT / "data/retrain" / a.name, None if a.videos == "all" else a.videos.split(","), a.max_frames,
          a.max_share, a.val_frac, a.oversample, not a.no_augment, a.replay, a.seed, a.zip, a.clean,
          a.tolerate_missing, a.replay_mode)
