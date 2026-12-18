"""Seed known-class prototypes and report held-out similarity sanity checks."""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import load_config
from core.db import init_db
from core.embedder import Embedder
from core.prototypes import PrototypeMemory


def collect_instances(config: dict, names: dict[int, str]) -> dict[str, list[dict]]:
    instances: dict[str, list[dict]] = defaultdict(list)
    for source in config["datasets"]:
        source = Path(source)
        labels_dir = source / "train" / "labels"
        images_dir = source / "train" / "images"
        image_sizes = {}
        for label_path in sorted(labels_dir.glob("*.txt")):
            image_path = images_dir / f"{label_path.stem}.jpg"
            if not image_path.exists():
                image_path = next((images_dir / f"{label_path.stem}{suffix}" for suffix in (".jpeg", ".png", ".bmp") if (images_dir / f"{label_path.stem}{suffix}").exists()), image_path)
            if not image_path.exists():
                continue
            for line_no, line in enumerate(label_path.read_text(encoding="utf-8").splitlines()):
                fields = line.split()
                if len(fields) < 7:
                    continue
                class_idx = int(fields[0])
                class_name = names.get(class_idx)
                if class_name is None:
                    continue
                coords = np.asarray([float(v) for v in fields[1:]], dtype=np.float32).reshape(-1, 2)
                if image_path not in image_sizes:
                    image_shape = cv2.imread(str(image_path), cv2.IMREAD_COLOR).shape
                    image_sizes[image_path] = image_shape[:2]
                height, width = image_sizes[image_path]
                coords[:, 0] *= width
                coords[:, 1] *= height
                box = [float(coords[:, 0].min()), float(coords[:, 1].min()),
                       float(coords[:, 0].max()), float(coords[:, 1].max())]
                instances[class_name].append({
                    "source": source.name,
                    "class_name": class_name,
                    "image_path": image_path,
                    "key": (source.name, label_path.name, line_no),
                    "box": box,
                    "polygon": coords,
                })
    return instances


def embed_instances(embedder: Embedder, items: list[dict]) -> np.ndarray:
    crops = []
    for item in items:
        image_bgr = cv2.imread(str(item["image_path"]), cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        crops.extend(embedder._make_crops(image, [item["box"]], [item["polygon"]]))
    return embedder.embed_pil_crops(crops)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-per-class", type=int, default=30)
    parser.add_argument("--sanity-samples", type=int, default=50)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--weights", choices=("best", "m0"), default="best")
    args = parser.parse_args()
    rng = random.Random(args.seed)
    # Import FAISS before torch/OpenMP is initialized on macOS.
    memory = PrototypeMemory(384)
    config = load_config()
    connection = init_db()
    class_ids = {row["name"]: row["id"] for row in connection.execute("SELECT id, name FROM part_class")}
    names = {int(idx): name for idx, name in enumerate([
        "friction_pin_2L", "frictionless_pin_2L", "long_friction_pin_3L", "axle_pin_3L",
        "L_beam_2x4_black", "L_beam_3x5_yellow", "beam_1x7_yellow", "beam_1x5_yellow",
    ])}
    instances = collect_instances(config, names)

    from ultralytics import YOLO

    model = YOLO(config["weights" if args.weights == "best" else "m0_weights"])
    embedder = Embedder(config.get("embedder", "dinov2"), config["device"], yolo_model=model)
    selected: list[dict] = []
    seeded_keys = set()
    for class_name, class_id in class_ids.items():
        count = args.seed_per_class
        videos = [group for group in config["datasets"]]
        per_video = count // len(videos)
        extra = count % len(videos)
        chosen = []
        for video_idx, video in enumerate(videos):
            pool = [item for item in instances[class_name] if item["source"] == Path(video).name]
            take = per_video + (1 if video_idx < extra else 0)
            chosen.extend(rng.sample(pool, min(take, len(pool))))
        if len(chosen) < count:
            chosen_keys = {item["key"] for item in chosen}
            remaining = [item for item in instances[class_name] if item["key"] not in chosen_keys]
            chosen.extend(rng.sample(remaining, min(count - len(chosen), len(remaining))))
        selected.extend(chosen)
        seeded_keys.update(item["key"] for item in chosen)

    seed_vectors = embed_instances(embedder, selected)
    counts: Counter[str] = Counter()
    for item, vector in zip(selected, seed_vectors):
        class_name = item["class_name"]
        memory.add(vector, class_ids[class_name])
        counts[class_name] += 1
    memory.save(config["prototypes_dir"])
    print(f"Embedding backend: {embedder.mode}")
    print("Seed prototypes per class:")
    for class_name in class_ids:
        print(f"  {class_name}: {counts[class_name]}")

    known_pool = [item for name, items in instances.items() if name != config["hidden_class"]
                  for item in items if item["key"] not in seeded_keys]
    hidden_pool = instances.get(config["hidden_class"], [])
    known_checks = rng.sample(known_pool, min(args.sanity_samples, len(known_pool)))
    hidden_checks = rng.sample(hidden_pool, min(args.sanity_samples, len(hidden_pool)))
    known_vectors = embed_instances(embedder, known_checks)
    hidden_vectors = embed_instances(embedder, hidden_checks)
    correct = 0
    known_similarities = []
    for item, vector in zip(known_checks, known_vectors):
        predicted_id, _ = memory.query(vector, k=5)
        correct += int(predicted_id == class_ids[item["class_name"]])
        known_similarities.append(memory.max_similarity_to_known(vector))
    hidden_similarities = [memory.max_similarity_to_known(vector) for vector in hidden_vectors]
    accuracy = correct / max(1, len(known_checks))
    print(f"Known-crop prototype accuracy: {correct}/{len(known_checks)} = {accuracy:.1%}")
    print(f"Known-crop mean max similarity: {np.mean(known_similarities):.4f}")
    print(f"Hidden-crop mean max similarity: {np.mean(hidden_similarities):.4f}")
    print("Known-crop max similarity p10/p50/p90: " + "/".join(
        f"{value:.4f}" for value in np.percentile(known_similarities, [10, 50, 90])))
    print("Hidden-crop max similarity p10/p50/p90: " + "/".join(
        f"{value:.4f}" for value in np.percentile(hidden_similarities, [10, 50, 90])))
    print(f"Saved prototype memory: {Path(config['prototypes_dir']) / 'prototypes.npz'}")
    connection.close()


if __name__ == "__main__":
    main()
