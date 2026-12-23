"""Live gate review: what the exported test labels are NOW, label conflicts, and the old-class reference.

DB truth
    Every GT object of a live test file is looked up in the DB (manifest file -> frame, mask IoU >= 0.5 with the
    frame's objects). Its origin is 'human' (verified label), 'propagated', 'model' (a confident AUTO detection
    that the clean-frame rule exported as a label, i.e. the base model's own guess), 'confirmed' /
    'propagated-confirmed' (a human label, or one propagated from it, that only confirmed a model detection's class:
    "Confirm all" on v4's guess; core/live_testset.confirmed_model_guess) or 'background'. A human /
    propagated answer given after the export replaces the class in the file.

Label conflicts
    A GT object of an OLD class whose origin is 'model' (nobody confirmed it) on which the candidate predicts a
    NEW class, also when a human only confirmed the model's class: e.g. v4's "beam_1x5_yellow" on the pen
    (confirmed once, propagated to 149 key frames) that v5 calls yellow_pen. Until a human answers it
    (dashboard Test review -> Label conflicts) it is left out of every score, for both classes and both models.

Old-class reference (classify)
    Each baseline reference detection the candidate does not keep is
      corrected    it overlaps (IoU >= 0.5) a human/propagated label of a NEW class, or the candidate's new-class
                   prediction there matches that class's prototypes (DINOv2 similarity >= 0.8)  -> not a drop
      suppressed   it matches "Not a part" / learned background / suppression: an overlapping DB object answered
                   as background (not-a-part, propagated background, ignored cluster, retroactive ignore match),
                   or its crop matches the suppression list (DINOv2 >= live_suppress_similarity) or the ignore
                   memory (DINOv2+HSV >= live_ignore_similarity)                                   -> not a drop
      unexplained  everything else                                                                  -> a drop
"""
from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from core.live_testset import confirmed_model_guess, propagation_root
from train.gate import _iou, _poly_mask

ANSWERED = ("human", "propagated", "confirmed", "propagated-confirmed")
WEAK = ("model", "unmatched", "confirmed", "propagated-confirmed")    # the base model's guess, nobody decided

CORRECTED_SIMILARITY = 0.8
GROUPS = ("kept", "corrected", "suppressed", "unexplained")


def _bbox(poly) -> list[float]:
    p = np.asarray(poly, np.float32).reshape(-1, 2)
    return [float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())]


def _box_overlap(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _mask_iou(a, b, size) -> float:
    h, w = size
    if not _box_overlap(_bbox(a), _bbox(b)):
        return 0.0
    return _iou(_poly_mask(a, w, h), _poly_mask(b, w, h))


# ---------------------------------------------------------------- DB truth
class LiveTruth:
    """Frame lookup (test files via the manifest, unseen frames via frame.image_path) and the DB objects of a
    frame with their current class / origin, in the coordinates of the evaluated image (crop offset applied)."""

    def __init__(self, con: sqlite3.Connection, cfg: dict, manifest: dict | None = None):
        from train.live_dataset import LiveAuditor

        con.row_factory = sqlite3.Row
        self.con, self.cfg = con, cfg
        self.class_names = {int(r["id"]): r["name"] for r in con.execute("SELECT id, name FROM part_class")}
        self.class_ids = {v: k for k, v in self.class_names.items()}
        manifest = manifest or {}
        self.by_file = {}
        for entry in (manifest.get("test") or []) + ((manifest.get("provisional_test") or {}).get("files") or []):
            if isinstance(entry, dict) and entry.get("frame_id"):
                self.by_file[entry["file"]] = int(entry["frame_id"])
        names = manifest.get("names") or []
        self.new_classes = set(manifest.get("new_classes") or [])
        self.auditor = LiveAuditor(con, cfg, names, manifest.get("base_names") or [], self.new_classes,
                                   self.class_names)
        self._frames: dict = {}
        self._objects: dict = {}

    def frame(self, image: str):
        if image in self._frames:
            return self._frames[image]
        stem = Path(image).stem
        row = None
        if stem in self.by_file:
            row = self.con.execute("SELECT * FROM frame WHERE id=?", (self.by_file[stem],)).fetchone()
        if row is None:
            row = self.con.execute("SELECT * FROM frame WHERE image_path=?", (str(image),)).fetchone()
        offset = (0, 0)
        if row is not None and row["roi"] and stem in self.by_file:      # test files are cropped to the work area
            from train.live_dataset import crop_box

            full = cv2.imread(row["image_path"])
            if full is not None:
                x1, y1, _, _ = crop_box(json.loads(row["roi"]), full.shape[1], full.shape[0])
                offset = (x1, y1)
        self._frames[image] = (row, offset)
        return row, offset

    def objects(self, image: str) -> list[dict]:
        """[{detection_id, class, origin, poly (image coords), background}] for the frame behind `image`."""
        if image in self._objects:
            return self._objects[image]
        from train.live_dataset import _polygon, frame_objects

        frame, (ox, oy) = self.frame(image)
        out = []
        if frame is not None:
            rows = frame_objects(self.con, int(frame["id"]))
            try:
                bg_ids = self.auditor.background_ids(frame, rows)
            except Exception:                                  # missing image / memory: no retroactive matches
                bg_ids = set()
            for r in rows:
                did = int(r["id"])
                background = (r["last_correction"] == "not-a-part" or bool(r["prop_background"]) or did in bg_ids
                              or self.auditor.cluster_status.get(did) == "ignored")
                if r["label_class"] is not None:
                    cls, poly = self.class_names.get(int(r["label_class"])), _polygon(r)
                    origin = "confirmed" if confirmed_model_guess(self.con, did) else "human"
                elif r["prop_class"] is not None:
                    cls, poly = self.class_names.get(int(r["prop_class"])), _polygon(r, True)
                    root = propagation_root(self.con, did)
                    origin = "propagated-confirmed" if confirmed_model_guess(self.con, root) else "propagated"
                elif background:
                    cls, origin, poly = None, "background", _polygon(r)
                elif r["class_id"] is None:
                    cls, origin, poly = None, "proposal", _polygon(r)
                else:
                    cls, origin, poly = r["name"], ("suggestion" if r["source"] == "few-shot" else "model"), _polygon(r)
                out.append({"detection_id": did, "class": cls, "origin": origin, "background": background,
                            "poly": np.asarray(poly, np.float32) - np.array([ox, oy], np.float32)})
        self._objects[image] = out
        return out

    def match(self, image: str, poly, size, min_iou: float = 0.5) -> dict | None:
        best, hit = 0.0, None
        for o in self.objects(image):
            iou = _mask_iou(poly, o["poly"], size)
            if iou > best:
                best, hit = iou, o
        return hit if best >= min_iou else None


def apply_truth(raw: list[dict], names: list[str], truth: LiveTruth) -> Counter:
    """Attach item['gt_info'] (file class, current class, origin, detection id) and replace a GT class by a later
    human / propagated answer. Returns counts of origins and of classes changed since the export."""
    stats = Counter()
    for item in raw:
        info = []
        for k, (cid, poly) in enumerate(item["gt"]):
            obj = truth.match(item["image"], poly, item["size"])
            origin = obj["origin"] if obj else "unmatched"
            current = obj["class"] if obj and obj["origin"] in ANSWERED else names[cid]
            stats[origin] += 1
            if current in names and current != names[cid]:
                stats["changed since export"] += 1
                item["gt"][k] = (names.index(current), poly)
            info.append({"file_class": names[cid], "class": current, "origin": origin,
                         "detection_id": obj["detection_id"] if obj else None})
        item["gt_info"] = info
    return stats


def find_conflicts(raw: list[dict], names: list[str], new_classes, table: str) -> list[dict]:
    """GT of an old class that is only the base model's guess (origin 'model', unmatched, or a human/propagated
    label that merely confirmed a model detection's class) where the candidate predicts a new class."""
    new = set(new_classes)
    out = []
    for item in raw:
        for k, (cid, poly) in enumerate(item["gt"]):
            info = (item.get("gt_info") or [{}] * len(item["gt"]))[k]
            if names[cid] in new or info.get("origin") not in WEAK:
                continue
            best, hit = 0.0, None
            for pc, score, ppoly in item["pred"]:
                iou = _mask_iou(poly, ppoly, item["size"])
                if iou > best:
                    best, hit = iou, (pc, score)
            if best >= 0.5 and names[hit[0]] in new:
                out.append({"table": table, "image": item["image"], "gt_index": k, "group": item["group"],
                            "session": item["group"].split(":", 1)[-1], "label": names[cid],
                            "label_origin": info.get("origin"), "candidate": names[hit[0]],
                            "conf": round(float(hit[1]), 3), "detection_id": info.get("detection_id"),
                            "bbox": _bbox(poly)})
    return out


def group_conflicts(conflicts: list[dict], radius: float = 60.0) -> list[list[dict]]:
    """One group per physical object: same session, label, candidate class and position (static scenes)."""
    groups: list[list[dict]] = []
    anchors: list[tuple] = []
    for c in conflicts:
        cx, cy = (c["bbox"][0] + c["bbox"][2]) / 2, (c["bbox"][1] + c["bbox"][3]) / 2
        for g, (key, ax, ay) in zip(groups, anchors):
            if key == (c["session"], c["label"], c["candidate"]) and np.hypot(cx - ax, cy - ay) <= radius:
                g.append(c)
                break
        else:
            groups.append([c])
            anchors.append(((c["session"], c["label"], c["candidate"]), cx, cy))
    return groups


# ---------------------------------------------------------------- old-class reference classification
class ReferenceJudge:
    """Classifies the baseline reference instances the candidate did not keep (see module docstring)."""

    def __init__(self, truth: LiveTruth, cfg: dict, device: str = "cpu", embedder=None):
        from core.prototypes import PrototypeMemory

        self.truth, self.cfg = truth, cfg
        self.memory = PrototypeMemory.load(cfg["prototypes_dir"])
        rows = truth.con.execute("SELECT dimension, vector FROM suppression WHERE active=1").fetchall()
        mat = (np.stack([np.frombuffer(r["vector"], np.float32, r["dimension"]) for r in rows])
               if rows else np.zeros((0, 384), np.float32))
        self.suppression = mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12) if len(mat) else mat
        self.suppress_thr = float(cfg.get("live_suppress_similarity", 0.85))
        self.ignore_thr = float(cfg.get("live_ignore_similarity", 0.80))
        self._embedder = embedder
        self.device = device

    @property
    def embedder(self):
        if self._embedder is None:
            from core.embedder import Embedder

            self._embedder = Embedder("dinov2", device=self.device)
        return self._embedder

    def features(self, image: str, poly) -> tuple[np.ndarray, np.ndarray] | None:
        from core.novelty import NoveltyDetector

        bgr = cv2.imread(image)
        if bgr is None:
            return None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        box = _bbox(poly)
        dino = self.embedder.embed_crops(rgb, [box], [np.asarray(poly).tolist()])[0]
        combined = NoveltyDetector._combined_feature(rgb, {"bbox": box, "polygon": np.asarray(poly).tolist()}, dino)
        return dino, combined

    def classify(self, image: str, size, poly, candidate_class: str | None) -> tuple[str, str]:
        """-> (group, why) for one baseline detection the candidate did not keep."""
        for o in self.truth.objects(image):
            if _mask_iou(poly, o["poly"], size) < 0.5:
                continue
            if o["origin"] in ANSWERED and o["class"] in self.truth.new_classes:
                return "corrected", f"{o['origin']} label {o['class']}"
            if o["background"]:
                return "suppressed", "answered Not a part / background"
        feats = self.features(image, poly)
        if feats is None:
            return "unexplained", "image missing"
        dino, combined = feats
        if candidate_class in self.truth.new_classes and candidate_class in self.truth.class_ids:
            sim = self.memory.class_similarity(dino, self.truth.class_ids[candidate_class])
            if sim is not None and sim >= CORRECTED_SIMILARITY:
                return "corrected", f"{candidate_class} prototypes {sim:.2f}"
        if len(self.suppression) and float((self.suppression @ (dino / max(np.linalg.norm(dino), 1e-12))).max()) >= self.suppress_thr:
            return "suppressed", "suppression list"
        if self.memory.is_ignored(combined, thr=self.ignore_thr):
            return "suppressed", "Not a part memory"
        return "unexplained", ""


def old_class_reference(cand: dict, base: dict, old_classes: list[str], judge: ReferenceJudge | None = None,
                        ref_conf: float = 0.7, iou: float = 0.5, exclude: set | None = None) -> dict:
    """Every baseline detection of an old class at >= ref_conf that is not on a labelled object (the GT tables
    judge those) is a reference instance; the candidate keeps it (same class, IoU >= 0.5) or it is classified by
    `judge` as corrected / suppressed / unexplained (without a judge everything not kept is unexplained).
    R vs base = kept / (ref - corrected - suppressed)."""
    names = cand["_names"]
    old = [n for n in old_classes if n in names]
    stats = {n: Counter() for n in old}
    candidate_as = {n: Counter() for n in old}
    groups: dict = {}
    examples = []
    exclude = exclude or set()
    for rc, rb in zip(cand.get("_raw", []), base.get("_raw", [])):
        assert rc["image"] == rb["image"], "candidate and baseline evaluated different frames"
        size = rb["size"]
        used = set()
        gt_polys = [g[1] for g in rb["gt"]]
        for bc, score, bpoly in sorted(rb["pred"], key=lambda p: -p[1]):
            nm = names[bc]
            if nm not in stats or score < ref_conf:
                continue
            if any(_mask_iou(bpoly, gpoly, size) >= iou for gpoly in gt_polys):
                continue                                   # a labelled object: the GT tables judge it
            best, bi = max(((_mask_iou(bpoly, cpoly, size), i) for i, (_, _, cpoly) in enumerate(rc["pred"])
                            if i not in used), default=(0.0, -1))
            other = None
            if best >= iou:
                used.add(bi)
                other = names[rc["pred"][bi][0]]
            if other == nm:
                group, why = "kept", ""
            elif judge is not None:
                group, why = judge.classify(rb["image"], size, bpoly, other)
            else:
                group, why = "unexplained", ""
            st = stats[nm]
            st["ref"] += 1
            st[group] += 1
            if group != "kept":
                candidate_as[nm][other or "nothing"] += 1
            g = groups.setdefault(rb["group"], {}).setdefault(nm, Counter())
            g["ref"] += 1
            g[group] += 1
            examples.append({"image": rb["image"], "group": rb["group"], "class": nm, "kind": group, "as": other,
                             "why": why, "conf": round(float(score), 3), "box": _bbox(bpoly)})
    out = {}
    for nm, st in stats.items():
        judged = st["ref"] - st["corrected"] - st["suppressed"]
        out[nm] = {"ref": st["ref"], **{k: st[k] for k in GROUPS}, "judged": judged,
                   "candidate_as": dict(candidate_as[nm]),
                   "recall_vs_base": (st["kept"] / judged) if judged else None}
    return {"classes": out, "groups": {g: {n: dict(c) for n, c in v.items()} for g, v in groups.items()},
            "examples": examples, "ref_conf": ref_conf}


# ---------------------------------------------------------------- contact sheets
def _tile(image_path: str, box, caption: str, size: int = 180):
    image = cv2.imread(image_path)
    if image is None:
        return np.zeros((size, size, 3), np.uint8)
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in box)
    pad = max(20, (x2 - x1) // 2, (y2 - y1) // 2)
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
    crop = image[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
    scale = size / max(crop.shape[:2])
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))))
    tile = np.full((size + 30, size, 3), 30, np.uint8)
    tile[:crop.shape[0], :crop.shape[1]] = crop
    for i, text in enumerate(caption.split("\n")[:2]):
        cv2.putText(tile, text[:30], (3, size + 12 + 13 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (240, 240, 240), 1)
    return tile


def contact_sheet(items: list[tuple[str, list, str]], path: Path, cols: int = 6, limit: int = 24) -> Path | None:
    """items = [(image, box, caption)]; evenly sampled down to `limit` tiles."""
    if not items:
        return None
    if len(items) > limit:
        items = [items[round(i)] for i in np.linspace(0, len(items) - 1, limit)]
    tiles = [_tile(*it) for it in items]
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 30))
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), sheet)
    return path


def reference_sheets(reference: dict, out_dir: Path) -> Path:
    """data/gate/model_<id>_old_classes/<class>_<group>.jpg for every class and group with instances."""
    import shutil

    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    by = defaultdict(list)
    for table, ref in reference.items():
        for ex in ref["examples"]:
            caption = f"{table}:{ex['group'].split(':', 1)[-1][-6:]} {ex['conf']:.2f}\n-> {ex['as'] or 'nothing'} {ex['why']}"
            by[(ex["class"], ex["kind"])].append((ex["image"], ex["box"], caption))
    for (cls, kind), items in by.items():
        contact_sheet(items, out_dir / f"{cls}_{kind}.jpg")
    return out_dir


def conflict_sheets(conflicts: list[dict], out_dir: Path) -> list[dict]:
    """One sheet per conflict group; returns the group summaries (also the Test review queue entries)."""
    import shutil

    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    summary = []
    for n, group in enumerate(group_conflicts(conflicts), 1):
        first = group[0]
        name = f"{n:02d}_{first['session']}_{first['label']}_as_{first['candidate']}.jpg"
        contact_sheet([(c["image"], c["bbox"], f"{Path(c['image']).stem[-6:]} {c['table']}\n{c['candidate']} {c['conf']:.2f}")
                       for c in group], out_dir / name)
        summary.append({"group": n, "session": first["session"], "label": first["label"],
                        "label_origin": first["label_origin"], "candidate": first["candidate"], "objects": len(group),
                        "tables": dict(Counter(c["table"] for c in group)), "sheet": str(out_dir / name),
                        "detection_ids": sorted({c["detection_id"] for c in group if c["detection_id"]}),
                        "images": sorted({c["image"] for c in group})})
    return summary
