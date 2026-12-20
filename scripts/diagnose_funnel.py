"""GT-linked proposal funnel and false-cluster crop export for M0 replay."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.config import load_config
from core.infer import Inference
from core.novelty import NoveltyDetector, box_iou
from core.prototypes import PrototypeMemory
from scripts.replay import resolve_video


def gt_instances(video_dir, frame, names):
    image = cv2.imread(frame["image_path"])
    if image is None:
        return []
    h, w = image.shape[:2]
    labels = video_dir / "train" / "labels" / f"{Path(frame['image_path']).stem}.txt"
    out = []
    if not labels.exists():
        return out
    for line in labels.read_text().splitlines():
        row = line.split()
        cls = int(row[0]); coords = np.asarray(row[1:], float).reshape(-1, 2) * [w, h]
        out.append({"class": names[cls], "bbox": [float(coords[:, 0].min()), float(coords[:, 1].min()),
                                                   float(coords[:, 0].max()), float(coords[:, 1].max())]})
    return out


def main():
    config = load_config(); config["proposal_sources"] = ["model", "blobs", "fastsam"]
    for video in ("ezyZip", "ezyZip-2", "ezyZip-3"):
        video_dir = resolve_video(video, config)
        names = yaml.safe_load((video_dir / "data.yaml").read_text())["names"]
        inference = Inference("m0", config=config)
        detector = NoveltyDetector(inference, PrototypeMemory.load(config["prototypes_dir"]), video=video,
                                   state_dir=ROOT / "data/debug" / video, persist=False)
        rows = []; false_clusters = {}; crop_dir = ROOT / "data/debug" / video; crop_dir.mkdir(parents=True, exist_ok=True)
        try:
            frames = inference.process_video(video_dir, step=config["keyframe_step"], treat_as_unknown=[config["hidden_class"]])
            for frame in frames:
                known = frame["detections"]
                result = detector.process_frame(frame, known)
                if result.get("skip_reason"):
                    continue
                gt = gt_instances(video_dir, frame, names)
                hidden = [g for g in gt if g["class"] == config["hidden_class"]]
                for target in hidden:
                    source_hits = {source: any(box_iou(p["bbox"], target["bbox"]) > .5 for p in props)
                                   for source, props in detector.last_source_proposals.items()}
                    passed = [p for p in result["proposals"] if box_iou(p["bbox"], target["bbox"]) > .5]
                    judged = [p for p in result["novel"] if box_iou(p["bbox"], target["bbox"]) > .5]
                    rows.append({"frame": frame["frame_idx"], "gt": target["bbox"], "proposed_by": source_hits,
                                 "passed_filters": bool(passed),
                                 "similarities": [float(p["max_similarity"]) for p in passed],
                                 "judged_novel": bool(judged),
                                 "surfaced": any(p.get("surfaced") for p in judged),
                                 "cluster_ids": [p.get("cluster_id") for p in judged]})
                for p in result["novel"]:
                    cluster = next((c for c in result["clusters"] if c.get("id") == p.get("cluster_id")), None)
                    if not cluster or cluster.get("status") != "asked": continue
                    cid = str(p["cluster_id"])
                    entry = false_clusters.setdefault(cid, {"gt_classes": set(), "crops": 0})
                    overlaps = {b["class"] for b in gt if box_iou(p["bbox"], b["bbox"]) > .5}
                    if config["hidden_class"] in overlaps: continue
                    entry["gt_classes"].update(overlaps)
                    if entry["crops"] < 6:
                        name = f"cluster_{cid}_frame_{frame['frame_idx']}.jpg"
                        image = cv2.imread(frame["image_path"]); x1,y1,x2,y2=map(int,p["bbox"])
                        cv2.imwrite(str(crop_dir / name), image[max(0,y1):y2, max(0,x1):x2])
                        entry["crops"] += 1
            for value in false_clusters.values():
                value["gt_classes"] = sorted(value["gt_classes"])
                value["contains"] = value["gt_classes"] or ["background / no GT overlap"]
            (crop_dir / "funnel.json").write_text(json.dumps(rows, indent=2))
            (crop_dir / "false_clusters.json").write_text(json.dumps(false_clusters, indent=2))
            print(video, "hidden instances", len(rows), "proposed per source",
                  {s: sum(r["proposed_by"].get(s, False) for r in rows) for s in ("model","blobs","fastsam")},
                  "passed", sum(r["passed_filters"] for r in rows), "novel", sum(r["judged_novel"] for r in rows),
                  "surfaced", sum(r["surfaced"] for r in rows), "debug", crop_dir)
        finally: inference.close()


if __name__ == "__main__": main()
