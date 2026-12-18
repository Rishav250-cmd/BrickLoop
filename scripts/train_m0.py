"""Train the seven-class M0 segmentation model with Ultralytics."""

from __future__ import annotations

import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def default_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "0"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="yolo11m-seg.pt")
    parser.add_argument("--data", default="data/m0_dataset/data.yaml")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=-1)
    parser.add_argument("--device", default=None, help="Ultralytics device, e.g. 0, mps, cpu")
    args = parser.parse_args()

    from ultralytics import YOLO

    data_path = Path(args.data).expanduser()
    if not data_path.is_absolute():
        data_path = ROOT / data_path
    model = YOLO(args.model)
    model.train(
        data=str(data_path),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device or default_device(),
        project=str(ROOT / "runs" / "m0"),
        name="train",
    )


if __name__ == "__main__":
    main()
