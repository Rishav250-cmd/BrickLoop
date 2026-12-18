"""Sweep novelty thresholds across all key frames of ezyZip."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml

from core.config import load_config
from core.infer import Inference
from core.novelty import NoveltyDetector
from core.prototypes import PrototypeMemory
from replay import evaluate_frames, resolve_video


THRESHOLDS = (0.70, 0.72, 0.73, 0.75)


def main() -> None:
    config = load_config()
    video_dir = resolve_video("ezyZip", config)
    step = int(config["keyframe_step"])
    m0_path = Path(config["m0_weights"])
    weights = "m0" if m0_path.exists() else "best"
    unknown = [config["hidden_class"]] if weights == "best" else []
    if weights == "best":
        print(f"M0 weights not found; tuning best.pt with {config['hidden_class']} treated as unknown.")
    inference = Inference(weights, config=config)
    prototypes = PrototypeMemory.load(config["prototypes_dir"])
    try:
        frames = inference.process_video(video_dir, step=step, treat_as_unknown=unknown)
        class_names = yaml.safe_load((video_dir / "data.yaml").read_text(encoding="utf-8"))["names"]
        rows = []
        for threshold in THRESHOLDS:
            detector = NoveltyDetector(inference, prototypes, video=video_dir.name, persist=False)
            results = [detector.process_frame(frame, frame["detections"], threshold) for frame in frames]
            metrics = evaluate_frames(video_dir, frames, results, config["hidden_class"], class_names)
            rows.append({"threshold": threshold, **metrics})
        print("FULL VIDEO threshold sweep (surfaced clusters)")
        print("threshold | first | surfaced | true | false | member purity | recall | all clusters/false")
        print("----------|-------|----------|------|-------|---------------|--------|------------------")
        for row in rows:
            first = "None" if row["surfaced_first_found_frame"] is None else str(row["surfaced_first_found_frame"])
            print(f"{row['threshold']:.2f}      | {first:5} | {row['surfaced_clusters']:8d} | "
                  f"{row['surfaced_true_clusters']:4d} | {row['surfaced_false_clusters']:5d} | "
                  f"{row['surfaced_member_weighted_purity']:.3f}         | {row['surfaced_recall']:.3f}  | "
                  f"{row['cluster_count']:3d}/{row['false_clusters']}")
        ranked = sorted(rows, key=lambda row: (
            row["surfaced_recall"], row["surfaced_member_weighted_purity"], -row["surfaced_false_clusters"],
            -(row["surfaced_first_found_frame"] if row["surfaced_first_found_frame"] is not None else 10**9),
        ), reverse=True)
        best = ranked[0]
        print(f"Recommended threshold: {best['threshold']:.2f} "
              f"(surfaced recall={best['surfaced_recall']:.3f}, "
              f"member-weighted purity={best['surfaced_member_weighted_purity']:.3f}, "
              f"false surfaced clusters={best['surfaced_false_clusters']}, "
              f"first found={best['surfaced_first_found_frame']})")
        print("config.yaml was not changed.")
    finally:
        inference.close()


if __name__ == "__main__":
    main()
