"""Batched DINOv2 or YOLO feature embeddings for detected image crops."""

from __future__ import annotations

import logging
from typing import Sequence

import cv2
import numpy as np
from PIL import Image


LOG = logging.getLogger(__name__)
EMBEDDING_DIM = 384


class Embedder:
    """Create unit-normalized 384-dimensional descriptors for boxes in an image."""

    def __init__(self, mode: str = "dinov2", device: str = "cpu", yolo_model=None, batch_size: int = 32):
        if mode not in {"dinov2", "yolo"}:
            raise ValueError("mode must be 'dinov2' or 'yolo'")
        self.requested_mode = mode
        self.mode = mode
        self.device = device
        self.batch_size = batch_size
        self.yolo_model = yolo_model
        self.model = None
        self.processor = None
        self._head_features = None
        if mode == "dinov2":
            try:
                import torch
                from transformers import AutoImageProcessor, AutoModel

                self.processor = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
                self.model = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
            except Exception as exc:
                LOG.warning("Could not load DINOv2 (%s); using YOLO feature fallback", exc)
                self.mode = "yolo"
        if self.mode == "yolo":
            if self.yolo_model is None:
                raise RuntimeError("YOLO fallback requested but no loaded YOLO model was provided")
            self._install_yolo_hook()

    def _install_yolo_hook(self) -> None:
        backend = getattr(self.yolo_model, "model", self.yolo_model)
        modules = getattr(backend, "model", None)
        if modules is None or not len(modules):
            raise RuntimeError("Could not locate the YOLO detection head for feature extraction")
        head = modules[-1]

        def capture(_module, args):
            self._head_features = args[0]

        self._hook = head.register_forward_pre_hook(capture)

    @staticmethod
    def _make_crops(image: np.ndarray, boxes: Sequence, polygons: Sequence | None) -> list[Image.Image]:
        height, width = image.shape[:2]
        crops: list[Image.Image] = []
        for index, box in enumerate(boxes):
            x1, y1, x2, y2 = map(float, box)
            pad_x, pad_y = (x2 - x1) * 0.10, (y2 - y1) * 0.10
            left = max(0, int(np.floor(x1 - pad_x)))
            top = max(0, int(np.floor(y1 - pad_y)))
            right = min(width, int(np.ceil(x2 + pad_x)))
            bottom = min(height, int(np.ceil(y2 + pad_y)))
            if right <= left or bottom <= top:
                crops.append(Image.new("RGB", (224, 224)))
                continue
            crop = image[top:bottom, left:right].copy()
            if polygons is not None and index < len(polygons) and polygons[index] is not None:
                polygon = np.asarray(polygons[index], dtype=np.float32).reshape(-1, 2).copy()
                if len(polygon) >= 3:
                    polygon[:, 0] -= left
                    polygon[:, 1] -= top
                    mask = np.zeros(crop.shape[:2], dtype=np.uint8)
                    cv2.fillPoly(mask, [np.round(polygon).astype(np.int32)], 255)
                    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
                    gray_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
                    crop[mask == 0] = gray_rgb[mask == 0]
            crop = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
            crops.append(Image.fromarray(crop))
        return crops

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        vectors = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.maximum(norms, 1e-12)

    def embed_crops(self, image: np.ndarray, boxes: Sequence, polygons: Sequence | None = None) -> np.ndarray:
        """Return one 384-D L2-normalized embedding for each xyxy box."""
        if len(boxes) == 0:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)
        crops = self._make_crops(image, boxes, polygons)
        return self.embed_pil_crops(crops)

    def embed_pil_crops(self, crops: Sequence[Image.Image]) -> np.ndarray:
        """Embed already cropped PIL images in batches (also used by prototype seeding)."""
        if len(crops) == 0:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)
        if self.mode == "dinov2":
            import torch

            chunks = []
            for start in range(0, len(crops), self.batch_size):
                processed = self.processor(images=crops[start:start + self.batch_size], return_tensors="pt")
                pixels = processed["pixel_values"].to(self.device)
                with torch.inference_mode():
                    result = self.model(pixel_values=pixels)
                    vectors = result.last_hidden_state[:, 0]
                chunks.append(vectors.float().cpu().numpy())
            return self._normalize(np.concatenate(chunks, axis=0))

        import torch

        vectors = []
        backend = getattr(self.yolo_model, "model", self.yolo_model)
        backend_device = next(backend.parameters()).device
        for start in range(0, len(crops), self.batch_size):
            batch = np.stack([np.asarray(crop) for crop in crops[start:start + self.batch_size]])
            tensor = torch.from_numpy(batch).permute(0, 3, 1, 2).float().to(backend_device) / 255.0
            self._head_features = None
            with torch.inference_mode():
                backend(tensor)
            features = self._head_features
            if not isinstance(features, (list, tuple)):
                raise RuntimeError("YOLO model did not expose its multi-scale head features")
            pooled = torch.cat([f.mean(dim=(2, 3)) for f in features], dim=1)
            # Pool the channel descriptor to a fixed size so detect and segment models agree.
            pooled = torch.nn.functional.adaptive_avg_pool1d(pooled.unsqueeze(1), EMBEDDING_DIM).squeeze(1)
            vectors.append(pooled.float().cpu().numpy())
        return self._normalize(np.concatenate(vectors, axis=0))
