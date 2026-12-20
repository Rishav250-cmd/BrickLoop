"""Replay a video through known detection and novelty discovery."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml
import numpy as np

from core.config import load_config
from core.infer import Inference
from core.novelty import NoveltyDetector, box_iou
from core.prototypes import PrototypeMemory


def resolve_video(video: str, config: dict) -> Path:
    candidate = Path(video).expanduser()
    if candidate.exists():
        return candidate.resolve()
    for dataset in config["datasets"]:
        path = Path(dataset)
        if path.name == video:
            return path
    raise FileNotFoundError(f"Video/dataset {video!r} not found in config datasets")


def ground_truth_hidden_boxes(video_dir: Path, image_path: str, hidden_class: str,
                              class_names: list[str]) -> list[list[float]]:
    image_path = Path(image_path)
    label_path = video_dir / "train" / "labels" / f"{image_path.stem}.txt"
    if not label_path.exists():
        return []
    try:
        import cv2

        image = cv2.imread(str(image_path))
        height, width = image.shape[:2]
    except Exception:
        return []
    hidden_id = class_names.index(hidden_class)
    boxes = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) < 7 or int(fields[0]) != hidden_id:
            continue
        coords = [float(v) for v in fields[1:]]
        xs = coords[0::2]
        ys = coords[1::2]
        boxes.append([min(xs) * width, min(ys) * height, max(xs) * width, max(ys) * height])
    return boxes


def ground_truth_class_boxes(video_dir: Path, frame: dict, class_names: list[str]) -> list[tuple[str, list[float]]]:
    import cv2
    image = cv2.imread(frame["image_path"])
    if image is None: return []
    h, w = image.shape[:2]
    label = video_dir / "train" / "labels" / f"{Path(frame['image_path']).stem}.txt"
    if not label.exists(): return []
    out = []
    for line in label.read_text(encoding="utf-8").splitlines():
        fields = line.split(); cls = int(fields[0]); values = [float(v) for v in fields[1:]]
        xs, ys = values[0::2], values[1::2]
        out.append((class_names[cls], [min(xs)*w, min(ys)*h, max(xs)*w, max(ys)*h]))
    return out


def evaluate_frames(video_dir: Path, frames: list[dict], novelty_results: list[dict],
                    hidden_class: str, class_names: list[str]) -> dict:
    cluster_members: dict[str, list[bool]] = {}
    surfaced_members: dict[str, list[bool]] = {}
    hidden_total = all_hidden_covered = surfaced_hidden_covered = 0
    containment_removed = hidden_removed = 0
    first_found = surfaced_first_found = None
    final_clusters = novelty_results[-1]["clusters"] if novelty_results else []
    surfaced_ids = {str(cluster.get("id")) for cluster in final_clusters if cluster.get("status") == "asked"}
    for frame, novelty in zip(frames, novelty_results):
        gt_boxes = ground_truth_hidden_boxes(video_dir, frame["image_path"], hidden_class, class_names)
        hidden_total += len(gt_boxes)
        containment_removed += int(novelty.get("containment_removed", 0))
        hidden_removed += sum(any(box_iou(p["bbox"], gt) > 0.5 for p in novelty.get("removed_by_containment", []))
                              for gt in gt_boxes)
        covered = set()
        frame_idx = int(frame["frame_idx"])
        for proposal in novelty["novel"]:
            matched = [idx for idx, gt in enumerate(gt_boxes) if box_iou(proposal["bbox"], gt) > 0.5]
            is_hidden = bool(matched)
            cluster_id = str(proposal.get("cluster_id"))
            cluster_members.setdefault(cluster_id, []).append(is_hidden)
            covered.update(matched)
            if is_hidden and (first_found is None or frame_idx < first_found):
                first_found = frame_idx
            if cluster_id in surfaced_ids:
                surfaced_members.setdefault(cluster_id, []).append(is_hidden)
                if is_hidden and (surfaced_first_found is None or frame_idx < surfaced_first_found):
                    surfaced_first_found = frame_idx
        surfaced_covered = set()
        for proposal in novelty["novel"]:
            if str(proposal.get("cluster_id")) not in surfaced_ids:
                continue
            for idx, gt in enumerate(gt_boxes):
                if box_iou(proposal["bbox"], gt) > 0.5:
                    surfaced_covered.add(idx)
        all_hidden_covered += len(covered)
        surfaced_hidden_covered += len(surfaced_covered)
    purities = {cluster_id: float(sum(matches) / len(matches)) for cluster_id, matches in cluster_members.items()}
    surfaced_purities = {cluster_id: float(sum(matches) / len(matches)) for cluster_id, matches in surfaced_members.items()}
    false_clusters = sum(value <= 0.8 for value in purities.values())
    surfaced_member_count = sum(len(matches) for matches in surfaced_members.values())
    surfaced_true = sum(value > 0.8 for value in surfaced_purities.values())
    surfaced_false = sum(value <= 0.8 for value in surfaced_purities.values())
    cluster_first = {}
    cluster_truth = {}
    cluster_vectors = {}
    for frame, result in zip(frames, novelty_results):
        gt_boxes = ground_truth_hidden_boxes(video_dir, frame["image_path"], hidden_class, class_names)
        for proposal in result["novel"]:
            cid = str(proposal.get("cluster_id"))
            if cid not in surfaced_ids: continue
            cluster_first[cid] = min(cluster_first.get(cid, int(frame["frame_idx"])), int(frame["frame_idx"]))
            cluster_truth.setdefault(cid, []).append(any(box_iou(proposal["bbox"], gt) > .5 for gt in gt_boxes))
    for cluster in final_clusters:
        cid = str(cluster.get("id"))
        if cid in surfaced_ids and cluster.get("member_embeddings"):
            cluster_vectors[cid] = np.asarray(cluster["member_embeddings"], dtype=np.float32).mean(axis=0)
    ignored = []
    asked_true = asked_false = 0
    simulated_covered = set()
    simulated_first = None
    gt_by_frame = {}
    for frame in frames:
        gt_by_frame[int(frame["frame_idx"])] = ground_truth_hidden_boxes(
            video_dir, frame["image_path"], hidden_class, class_names)
    for cid in sorted(cluster_first, key=cluster_first.get):
        vector = cluster_vectors.get(cid)
        if vector is not None and ignored:
            vector = vector / max(float(np.linalg.norm(vector)), 1e-12)
            if max(float(np.dot(vector, v)) for v in ignored) >= .80:
                continue
        matches = cluster_truth.get(cid, [])
        is_true = bool(matches) and sum(matches) / len(matches) > .8
        if is_true:
            asked_true += 1
            for frame, result in zip(frames, novelty_results):
                for proposal in result["novel"]:
                    if str(proposal.get("cluster_id")) == cid:
                        for idx, gt in enumerate(gt_by_frame[int(frame["frame_idx"]) ]):
                            if box_iou(proposal["bbox"], gt) > .5:
                                simulated_covered.add((int(frame["frame_idx"]), idx))
                                if simulated_first is None or int(frame["frame_idx"]) < simulated_first:
                                    simulated_first = int(frame["frame_idx"])
        else:
            asked_false += 1
            if vector is not None:
                ignored.append(vector / max(float(np.linalg.norm(vector)), 1e-12))
    return {
        "cluster_count": len(cluster_members),
        "cluster_purities": purities,
        "cluster_purity": float(sum(purities.values()) / len(purities)) if purities else 0.0,
        "false_clusters": false_clusters,
        "hidden_gt_instances": hidden_total,
        "containment_removed_proposals": containment_removed,
        "hidden_gt_proposals_wrongly_removed": hidden_removed,
        "hidden_gt_covered": all_hidden_covered,
        "recall": all_hidden_covered / hidden_total if hidden_total else 0.0,
        "first_found_frame": first_found,
        "surfaced_clusters": len(surfaced_members),
        "surfaced_true_clusters": surfaced_true,
        "surfaced_false_clusters": surfaced_false,
        "surfaced_member_weighted_purity": (
            sum(sum(matches) for matches in surfaced_members.values()) / surfaced_member_count
            if surfaced_member_count else 0.0
        ),
        "surfaced_hidden_gt_covered": surfaced_hidden_covered,
        "surfaced_recall": surfaced_hidden_covered / hidden_total if hidden_total else 0.0,
        "surfaced_first_found_frame": surfaced_first_found,
        "surfaced_cluster_purities": surfaced_purities,
        "simulated_questions_true": asked_true,
        "simulated_questions_false": asked_false,
        "simulated_recall": len(simulated_covered) / hidden_total if hidden_total else 0.0,
        "simulated_first_found_frame": simulated_first,
    }


def run_replay(video: str, weights: str = "auto", step: int = 6, max_frames: int | None = None,
               threshold: float | None = None, persist: bool = True,
               force: bool = False) -> tuple[dict, list[dict], list[dict]]:
    config = load_config()
    video_dir = resolve_video(video, config)
    video_name = video_dir.name
    m0_path = Path(config["m0_weights"])
    if weights == "auto":
        weights = "m0" if m0_path.exists() else "best"
    if weights == "m0" and not m0_path.exists():
        print(f"M0 weights not found at {m0_path}; using best.pt and treating {config['hidden_class']} as unknown.")
        weights = "best"
    unknown = [config["hidden_class"]] if weights == "best" else []

    inference = Inference(weights, config=config)
    prototypes = PrototypeMemory.load(config["prototypes_dir"])
    detector = NoveltyDetector(inference, prototypes, video=video_name, persist=persist)
    try:
        frames = inference.process_video(video_dir, step=step, force=force,
                                         treat_as_unknown=unknown, limit=max_frames)
        dataset_yaml = yaml.safe_load((video_dir / "data.yaml").read_text(encoding="utf-8"))
        class_names = dataset_yaml["names"]
        novelty_results = []
        announced = set()
        for frame in frames:
            known_count = sum(d.get("class_id") is not None and d["confidence"] >= float(config["known_conf"])
                              for d in frame["detections"])
            novelty = detector.process_frame(frame, frame["detections"], threshold=threshold)
            novelty_results.append(novelty)
            active = [c for c in novelty["clusters"] if c.get("status") not in {"ignored", "labelled"}]
            surfaced_count = sum(c.get("status") == "asked" for c in active)
            pending_count = sum(c.get("status") == "pending" for c in active)
            print(f"frame {frame['frame_idx']}  known: {known_count}  novel proposals: {len(novelty['novel'])}  "
                  f"surfaced: {surfaced_count}  pending: {pending_count}"
                  f"  sources: {novelty.get('proposal_counts', {})}"
                  + (f"  skipped: {novelty['skip_reason']}" if novelty.get("skip_reason") else ""))
            for proposal in novelty["novel"]:
                cluster_id = proposal.get("cluster_id")
                if proposal.get("newly_surfaced") or (proposal.get("surfaced") and cluster_id not in announced):
                    announced.add(cluster_id)
                    cluster_size = next((c["n_members"] for c in novelty["clusters"]
                                         if c.get("id") == proposal["cluster_id"]), "merged")
                    print(f"NEW PART FOUND: cluster {proposal['cluster_id']} at frame {frame['frame_idx']} "
                          f"({cluster_size} members)")
        metrics = evaluate_frames(video_dir, frames, novelty_results, config["hidden_class"], class_names)
        source_totals = {}
        source_frames = {}
        for result in novelty_results:
            for source, count in result.get("proposal_counts", {}).items():
                source_totals[source] = source_totals.get(source, 0) + count
                source_frames[source] = source_frames.get(source, 0) + 1
        proposal_means = {source: source_totals[source] / source_frames[source]
                          for source in source_totals}
        summary = {
            "video": video_name,
            "weights": weights,
            "threshold": config["novelty_threshold"] if threshold is None else threshold,
            "step": step,
            "frames_processed": len(frames),
            "novelty_skipped": detector.skip_counts,
            "proposals_per_source_mean": proposal_means,
            **metrics,
        }
        debug_root = ROOT / "data" / "debug" / video_name / "remaining_false"
        debug_root.mkdir(parents=True, exist_ok=True)
        false_ids = {cid for cid, purity in metrics["surfaced_cluster_purities"].items() if purity <= 0.8}
        false_debug = {cid: {"gt_classes": set(), "crops": []} for cid in false_ids}
        for frame, result in zip(frames, novelty_results):
            all_gt = ground_truth_class_boxes(video_dir, frame, class_names)
            for proposal in result["novel"]:
                cid = str(proposal.get("cluster_id"))
                if cid not in false_debug: continue
                false_debug[cid]["gt_classes"].update(cls for cls, box in all_gt if box_iou(proposal["bbox"], box) > 0.5)
                if len(false_debug[cid]["crops"]) >= 6: continue
                import cv2
                image = cv2.imread(frame["image_path"]); x1,y1,x2,y2=map(int,proposal["bbox"])
                crop_path = debug_root / f"cluster_{cid}_frame_{frame['frame_idx']}.jpg"
                cv2.imwrite(str(crop_path), image[max(0,y1):max(0,y2),max(0,x1):max(0,x2)])
                false_debug[cid]["crops"].append(str(crop_path))
        for item in false_debug.values():
            item["gt_classes"] = sorted(item["gt_classes"])
            item["contains"] = item["gt_classes"] or ["background / no GT overlap"]
        summary["remaining_false_cluster_debug"] = false_debug
        output_path = ROOT / "data" / f"replay_{video_name}_summary.json"
        output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("Replay evaluation:")
        print(f"  all clusters: {summary['cluster_count']}, mean purity={summary['cluster_purity']:.3f}, "
              f"false={summary['false_clusters']}, recall={summary['recall']:.3f}, first={summary['first_found_frame']}")
        print(f"  surfaced clusters: {summary['surfaced_clusters']} "
              f"(true={summary['surfaced_true_clusters']}, false={summary['surfaced_false_clusters']}), "
              f"member-weighted purity={summary['surfaced_member_weighted_purity']:.3f}, "
              f"recall={summary['surfaced_recall']:.3f}, first={summary['surfaced_first_found_frame']}")
        print(f"  novelty skipped: {summary['novelty_skipped']}")
        print(f"  summary: {output_path}")
        return summary, frames, novelty_results
    finally:
        inference.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, help="Dataset/video name, e.g. ezyZip")
    parser.add_argument("--weights", choices=("auto", "m0", "best"), default="auto")
    parser.add_argument("--step", type=int, default=6)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--force", action="store_true", help="Recompute cached model detections")
    parser.add_argument("--ephemeral", action="store_true", help="Do not persist novelty state")
    args = parser.parse_args()
    run_replay(args.video, args.weights, args.step, args.max_frames, args.threshold,
               persist=not args.ephemeral, force=args.force)


if __name__ == "__main__":
    main()
