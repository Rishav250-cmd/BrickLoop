"""Build an M0 dataset with the hidden class removed and temporal validation split."""

from __future__ import annotations

import argparse
import math
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = [
    "friction_pin_2L",
    "frictionless_pin_2L",
    "long_friction_pin_3L",
    "axle_pin_3L",
    "L_beam_2x4_black",
    "L_beam_3x5_yellow",
    "beam_1x7_yellow",
    "beam_1x5_yellow",
]
FRAME_RE = re.compile(r"^(?P<video>.*?)-(?P<frame>\d+)_jpg(?:\.rf\..*)?$", re.IGNORECASE)


def frame_identity(path: Path) -> tuple[str, int]:
    match = FRAME_RE.match(path.stem)
    if match:
        return match.group("video"), int(match.group("frame"))
    return path.stem, 0


def class_counts(label_paths: list[Path]) -> Counter[int]:
    counts: Counter[int] = Counter()
    for label_path in label_paths:
        if not label_path.exists():
            continue
        for line in label_path.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if fields:
                counts[int(fields[0])] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml", help="Project config YAML")
    parser.add_argument("--out", default="data/m0_dataset", help="Output dataset directory")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    hidden_name = config["hidden_class"]
    source_dirs = [Path(p) if Path(p).is_absolute() else ROOT / p for p in config["datasets"]]
    output = Path(args.out)
    if not output.is_absolute():
        output = ROOT / output

    all_frames: list[tuple[Path, Path, str, int]] = []
    before = Counter()
    for source in source_dirs:
        source_yaml = yaml.safe_load((source / "data.yaml").read_text(encoding="utf-8"))
        names = source_yaml["names"]
        if names != CLASS_NAMES:
            raise ValueError(f"Unexpected class order in {source / 'data.yaml'}: {names}")
        images_dir = source / "train" / "images"
        labels_dir = source / "train" / "labels"
        images = sorted(p for p in images_dir.iterdir() if p.is_file())
        label_paths = [labels_dir / f"{p.stem}.txt" for p in images]
        before.update(class_counts(label_paths))
        prefix = source.name.replace("-", "_")
        for image, label in zip(images, label_paths):
            video, frame_idx = frame_identity(image)
            all_frames.append((image, label, f"{prefix}:{video}", frame_idx))

    hidden_id = CLASS_NAMES.index(hidden_name)
    if hidden_name not in CLASS_NAMES:
        raise ValueError(f"Hidden class {hidden_name!r} is not in the dataset class list")

    by_video: dict[str, list[tuple[Path, Path, str, int]]] = defaultdict(list)
    for record in all_frames:
        by_video[record[2]].append(record)
    split: dict[Path, str] = {}
    for records in by_video.values():
        ordered = sorted(records, key=lambda row: (row[3], row[0].name))
        n_val = max(1, math.ceil(len(ordered) * 0.10)) if ordered else 0
        val_images = {row[0] for row in ordered[-n_val:]} if n_val else set()
        split.update({row[0]: ("val" if row[0] in val_images else "train") for row in ordered})

    if output.exists():
        shutil.rmtree(output)
    for partition in ("train", "val"):
        (output / partition / "images").mkdir(parents=True, exist_ok=True)
        (output / partition / "labels").mkdir(parents=True, exist_ok=True)

    after = Counter()
    hidden_removed = 0
    for image, label, video, frame_idx in all_frames:
        partition = split[image]
        source_tag = video.split(":", 1)[0]
        new_stem = f"{source_tag}_{frame_idx:06d}_{image.stem.rsplit('.rf.', 1)[-1]}"
        shutil.copy2(image, output / partition / "images" / f"{new_stem}{image.suffix.lower()}")
        kept_lines = []
        if label.exists():
            for line in label.read_text(encoding="utf-8").splitlines():
                fields = line.split()
                if not fields:
                    continue
                class_id = int(fields[0])
                if class_id == hidden_id:
                    hidden_removed += 1
                    continue
                new_id = class_id if class_id < hidden_id else class_id - 1
                fields[0] = str(new_id)
                kept_lines.append(" ".join(fields))
                after[new_id] += 1
        (output / partition / "labels" / f"{new_stem}.txt").write_text(
            "\n".join(kept_lines) + ("\n" if kept_lines else ""), encoding="utf-8"
        )

    output_names = [name for idx, name in enumerate(CLASS_NAMES) if idx != hidden_id]
    (output / "data.yaml").write_text(
        yaml.safe_dump(
            {"path": str(output.resolve()), "train": "train/images", "val": "val/images",
             "nc": len(output_names), "names": output_names},
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    print("Class counts before hidden-class removal:")
    for class_id, name in enumerate(CLASS_NAMES):
        print(f"  {name}: {before[class_id]}")
    print("Class counts after removal (7-class IDs):")
    for class_id, name in enumerate(output_names):
        print(f"  {name}: {after[class_id]}")
    hidden_remaining = 0
    for label_path in list((output / "train" / "labels").glob("*.txt")) + list((output / "val" / "labels").glob("*.txt")):
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if line.split() and int(line.split()[0]) >= len(output_names):
                hidden_remaining += 1
    print(f"Frames: {sum(1 for _ in (output / 'train/images').iterdir())} train, "
          f"{sum(1 for _ in (output / 'val/images').iterdir())} val")
    print(f"Hidden-class labels remaining: {hidden_remaining}")
    print(f"Hidden-class labels removed: {hidden_removed}")
    if hidden_remaining:
        raise RuntimeError("Hidden-class labels remain in output dataset")


if __name__ == "__main__":
    main()
