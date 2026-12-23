"""YOLO tracking, blur filtering, embeddings, SQLite persistence, and frame cache."""

from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np

from core.config import load_config
from core.db import init_db
from core.embedder import Embedder


FRAME_RE = re.compile(r"mov-(\d+)_jpg", re.IGNORECASE)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def blur_score(image: np.ndarray) -> float:
    """Return a 0..1 blur score where larger values indicate blurrier frames."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Low edge energy means a blurrier frame. This scale puts the configured
    # 0.47 cutoff at a Laplacian variance of about 34 for source frames.
    return 30.0 / (30.0 + variance)


def _frame_index(path: Path, fallback: int) -> int:
    match = FRAME_RE.search(path.name)
    return int(match.group(1)) if match else fallback


def _video_name(path: Path) -> str:
    if path.name == "images" and path.parent.name in {"train", "val", "test"}:
        return path.parent.parent.name
    return path.name


class Inference:
    """Run persistent YOLO tracking on a directory of video frames."""

    def __init__(self, weights: str | Path = "best", config: dict | None = None,
                 db_path: str | Path | None = None, cache_dir: str | Path | None = None,
                 embedder_mode: str | None = None):
        import time

        t = time.perf_counter()
        from ultralytics import YOLO

        self.load_times = {"import ultralytics": time.perf_counter() - t}   # seconds, for camera_worker --profile
        self.config = config or load_config()
        if str(weights) in {"best", "m0"}:
            weights = self.config["weights" if str(weights) == "best" else "m0_weights"]
        elif not Path(weights).is_absolute():
            weights = Path(__file__).resolve().parents[1] / weights
        self.weights_path = str(weights)
        self.device = self.config["device"]
        t = time.perf_counter()
        self.model = YOLO(self.weights_path)
        self.load_times["YOLO load"] = time.perf_counter() - t
        self.names = self.model.names
        print(f"Loaded model task={self.model.task}, names={self.names}")
        t = time.perf_counter()
        self.embedder = Embedder(
            mode=embedder_mode or self.config.get("embedder", "dinov2"),
            device=self.device,
            yolo_model=self.model,
        )
        self.load_times["DINOv2 load"] = time.perf_counter() - t
        print(f"Embedding backend: {self.embedder.mode}")
        self.cache_dir = Path(cache_dir or self.config["cache_dir"])
        t = time.perf_counter()
        self.connection = init_db(db_path)
        self.load_times["DB setup (init_db)"] = time.perf_counter() - t
        self.class_row_ids = {
            row["name"]: row["id"]
            for row in self.connection.execute("SELECT id, name FROM part_class")
        }
        model_row = self.connection.execute(
            "SELECT id FROM model_version WHERE weights_path=? ORDER BY id LIMIT 1", (self.weights_path,)
        ).fetchone()
        if model_row is None:
            parent = self.connection.execute("SELECT id FROM model_version ORDER BY id LIMIT 1").fetchone()
            version_name = "m0" if self.weights_path == self.config["m0_weights"] else Path(self.weights_path).stem
            cursor = self.connection.execute(
                "INSERT INTO model_version(parent_id, weights_path, metrics_json, gate_result) VALUES (?, ?, ?, ?)",
                (parent["id"] if parent else None, self.weights_path,
                 json.dumps({"version": version_name}), "not-evaluated"),
            )
            self.connection.commit()
            self.model_version_id = cursor.lastrowid
        else:
            self.model_version_id = model_row["id"]

    def close(self) -> None:
        self.connection.close()

    def _cache_path(self, video: str, frame_idx: int) -> Path:
        return self.cache_dir / video / f"{frame_idx}.npz"

    def _cache_matches(self, cache_path: Path) -> bool:
        try:
            with np.load(cache_path, allow_pickle=False) as data:
                return (
                    str(data["weights_path"]) == self.weights_path
                    and str(data["embedder_mode"]) == self.embedder.mode
                )
        except (OSError, KeyError, ValueError):
            return False

    def _read_cache(self, cache_path: Path, image_path: Path) -> dict:
        with np.load(cache_path, allow_pickle=False) as data:
            detections = []
            for idx in range(len(data["class_names"])):
                detections.append({
                    "class_id": int(data["class_ids"][idx]),
                    "model_class_id": int(data["class_ids"][idx]),
                    "class_name": str(data["class_names"][idx]),
                    "confidence": float(data["confidences"][idx]),
                    "bbox": data["boxes"][idx].astype(float).tolist(),
                    "polygon": json.loads(str(data["polygons"][idx])) if str(data["polygons"][idx]) else None,
                    "track_id": str(data["track_ids"][idx]) if str(data["track_ids"][idx]) else None,
                    "embedding": data["embeddings"][idx].astype(np.float32),
                })
            return {"frame_idx": int(data["frame_idx"]), "image_path": str(image_path),
                    "blur_score": float(data["blur_score"]), "detections": detections,
                    "skipped": bool(data["skipped"]), "cached": True}

    def _write_cache(self, cache_path: Path, result: dict) -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        detections = result["detections"]
        np.savez_compressed(
            cache_path,
            frame_idx=result["frame_idx"],
            blur_score=result["blur_score"],
            skipped=result["skipped"],
            weights_path=self.weights_path,
            embedder_mode=self.embedder.mode,
            class_ids=np.asarray([d["model_class_id"] for d in detections], dtype=np.int32),
            class_names=np.asarray([d["class_name"] for d in detections], dtype=str),
            confidences=np.asarray([d["confidence"] for d in detections], dtype=np.float32),
            boxes=np.asarray([d["bbox"] for d in detections], dtype=np.float32).reshape(-1, 4),
            polygons=np.asarray([json.dumps(d["polygon"]) if d["polygon"] is not None else "" for d in detections], dtype=str),
            track_ids=np.asarray([str(d["track_id"] or "") for d in detections], dtype=str),
            embeddings=np.asarray([d["embedding"] for d in detections], dtype=np.float32).reshape(-1, 384),
        )

    def _persist(self, video: str, result: dict, treat_as_unknown: set[str]) -> None:
        frame_idx = result["frame_idx"]
        self.connection.execute(
            "INSERT OR IGNORE INTO frame(video, frame_idx, image_path, blur_score) VALUES (?, ?, ?, ?)",
            (video, frame_idx, result["image_path"], result["blur_score"]),
        )
        frame = self.connection.execute(
            "SELECT id FROM frame WHERE video=? AND frame_idx=?", (video, frame_idx)
        ).fetchone()
        frame_id = frame["id"]
        existing_detections = self.connection.execute(
            "SELECT COUNT(*) FROM detection WHERE frame_id=?", (frame_id,)
        ).fetchone()[0]
        if existing_detections == 0:
            for embedding_idx, detection in enumerate(result["detections"]):
                class_id = None if detection["class_name"] in treat_as_unknown else self.class_row_ids.get(detection["class_name"])
                self.connection.execute(
                    """INSERT INTO detection(frame_id, track_id, class_id, confidence, bbox, polygon,
                       embedding_idx, model_version, source) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'model')""",
                    (frame_id, detection["track_id"], class_id, detection["confidence"],
                     json.dumps(detection["bbox"]), json.dumps(detection["polygon"]), embedding_idx,
                     self.model_version_id),
                )
        else:
            for embedding_idx, detection in enumerate(result["detections"]):
                class_id = None if detection["class_name"] in treat_as_unknown else self.class_row_ids.get(detection["class_name"])
                self.connection.execute(
                    """UPDATE detection SET class_id=? WHERE frame_id=? AND embedding_idx=? AND source='model'
                       AND NOT EXISTS (SELECT 1 FROM label WHERE label.detection_id=detection.id)
                       AND NOT EXISTS (SELECT 1 FROM correction WHERE correction.detection_id=detection.id)""",
                    (class_id, frame_id, embedding_idx),
                )
        self.connection.commit()

    def process_video(self, video_dir: str | Path, step: int | None = None, force: bool = False,
                      treat_as_unknown: list[str] | None = None, limit: int | None = None,
                      start_frame: int | None = None) -> list[dict]:
        """Process ordered frames, optionally sampling every `step` frames."""
        directory = Path(video_dir)
        direct_images = any(p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES for p in directory.iterdir())
        if not direct_images:
            for candidate in (directory / "train" / "images", directory / "images", directory / "train"):
                if candidate.is_dir() and any(p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES for p in candidate.iterdir()):
                    directory = candidate
                    break
        images = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        frame_step = max(1, int(step or 1))
        images = images[::frame_step]
        if start_frame is not None:
            images = [path for path in images if _frame_index(path, 0) >= int(start_frame)]
        if limit is not None:
            images = images[:limit]
        video = _video_name(directory)
        unknown = set(treat_as_unknown or [])
        output = []
        for sequence_idx, image_path in enumerate(images):
            frame_idx = _frame_index(image_path, sequence_idx * frame_step)
            cache_path = self._cache_path(video, frame_idx)
            if cache_path.exists() and not force and self._cache_matches(cache_path):
                result = self._read_cache(cache_path, image_path)
                for detection in result["detections"]:
                    if detection["class_name"] in unknown:
                        detection["class_id"] = None
                self._persist(video, result, unknown)
                output.append(result)
                continue
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            score = blur_score(image)
            detections = []
            skipped = score > float(self.config["blur_threshold"])
            if not skipped:
                results = self.model.track(
                    str(image_path), persist=True, tracker="bytetrack.yaml",
                    conf=float(self.config["known_conf"]), device=self.device, verbose=False,
                )
                result = results[0]
                boxes_obj = result.boxes
                if boxes_obj is not None and len(boxes_obj):
                    boxes = boxes_obj.xyxy.detach().cpu().numpy().astype(np.float32)
                    class_ids = boxes_obj.cls.detach().cpu().numpy().astype(np.int32)
                    confidences = boxes_obj.conf.detach().cpu().numpy().astype(np.float32)
                    track_ids = boxes_obj.id
                    track_ids = track_ids.detach().cpu().numpy() if track_ids is not None else [None] * len(boxes)
                    polygons = None
                    if getattr(result, "masks", None) is not None and result.masks.xy is not None:
                        polygons = [np.asarray(poly, dtype=np.float32) for poly in result.masks.xy]
                    embeddings = self.embedder.embed_crops(image, boxes, polygons)
                    for i, (box, class_id, confidence, vector) in enumerate(zip(boxes, class_ids, confidences, embeddings)):
                        class_id = int(class_id)
                        class_name = self.names[class_id]
                        polygon = polygons[i].reshape(-1).tolist() if polygons is not None and i < len(polygons) else None
                        raw_track = track_ids[i]
                        track_id = str(int(raw_track)) if raw_track is not None else None
                        detections.append({
                            "class_id": None if class_name in unknown else class_id,
                            "model_class_id": class_id,
                            "class_name": class_name,
                            "confidence": float(confidence),
                            "bbox": box.astype(float).tolist(),
                            "polygon": polygon,
                            "track_id": track_id,
                            "embedding": vector.astype(np.float32),
                        })
            result = {"frame_idx": frame_idx, "image_path": str(image_path), "blur_score": score,
                      "detections": detections, "skipped": skipped, "cached": False}
            self._write_cache(cache_path, result)
            self._persist(video, result, unknown)
            output.append(result)
        return output
