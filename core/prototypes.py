"""Similarity search memory for labelled object embeddings."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from core.config import load_config


class PrototypeMemory:
    """Store normalized vectors with FAISS when available, otherwise NumPy."""

    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.embeddings = np.empty((0, dimension), dtype=np.float32)
        self.class_ids: list[int | str] = []
        self.ignore_dimension = dimension + 128
        self.ignored = np.empty((0, self.ignore_dimension), dtype=np.float32)
        # On macOS, FAISS and PyTorch MPS can load competing libomp runtimes in
        # one process. Use the equivalent exact NumPy cosine search there.
        try:
            if sys.platform == "darwin":
                raise ImportError("using NumPy on macOS to avoid FAISS/PyTorch OpenMP conflict")
            import faiss

            self._faiss = faiss
            self._index = faiss.IndexFlatIP(dimension)
            self._ignore_index = faiss.IndexFlatIP(self.ignore_dimension)
        except ImportError:
            self._faiss = None
            self._index = None
            self._ignore_index = None

    def _vector(self, embedding) -> np.ndarray:
        vector = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        if vector.shape[1] != self.dimension:
            raise ValueError(f"Expected embedding dimension {self.dimension}, got {vector.shape[1]}")
        norm = np.linalg.norm(vector, axis=1, keepdims=True)
        return vector / np.maximum(norm, 1e-12)

    def _rebuild(self) -> None:
        if self._faiss is not None:
            self._index = self._faiss.IndexFlatIP(self.dimension)
            if len(self.embeddings):
                self._index.add(np.ascontiguousarray(self.embeddings))
            self._ignore_index = self._faiss.IndexFlatIP(self.ignore_dimension)
            if len(self.ignored):
                self._ignore_index.add(np.ascontiguousarray(self.ignored))

    def add(self, embedding, class_id: int | str) -> None:
        vector = self._vector(embedding)
        self.embeddings = np.concatenate((self.embeddings, vector), axis=0)
        self.class_ids.append(class_id)
        if self._faiss is not None:
            self._index.add(np.ascontiguousarray(vector))

    def query(self, embedding, k: int = 5) -> tuple[int | str | None, float]:
        if not len(self.embeddings):
            return None, 0.0
        vector = self._vector(embedding)
        count = min(max(1, int(k)), len(self.embeddings))
        if self._faiss is not None:
            similarities, indices = self._index.search(np.ascontiguousarray(vector), count)
            sims, idxs = similarities[0], indices[0]
        else:
            sims_all = self.embeddings @ vector[0]
            idxs = np.argsort(sims_all)[::-1][:count]
            sims = sims_all[idxs]
        votes: dict[int | str, list[float]] = {}
        for index, similarity in zip(idxs, sims):
            if index < 0:
                continue
            votes.setdefault(self.class_ids[int(index)], []).append(float(similarity))
        winner = max(votes, key=lambda label: (len(votes[label]), float(np.mean(votes[label]))))
        return winner, float(np.mean(votes[winner]))

    def class_similarity(self, embedding, class_id, k: int = 3) -> float | None:
        """Mean of the top-k similarities to the prototypes of one class; None if the class has none."""
        rows = [i for i, label in enumerate(self.class_ids) if label == class_id]
        if not rows:
            return None
        sims = np.sort(self.embeddings[rows] @ self._vector(embedding)[0])[::-1][:k]
        return float(np.mean(sims))

    def max_similarity_to_known(self, embedding) -> float:
        return self.query(embedding, k=1)[1]

    def add_ignore(self, embedding) -> None:
        raw = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        if raw.shape[1] == self.dimension:
            raw = np.pad(raw, ((0, 0), (0, 128)))
        if raw.shape[1] != self.ignore_dimension:
            raise ValueError(f"Expected ignore embedding dimension {self.ignore_dimension}, got {raw.shape[1]}")
        vector = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
        self.ignored = np.concatenate((self.ignored, vector), axis=0)
        if self._faiss is not None:
            self._ignore_index.add(np.ascontiguousarray(vector))

    def is_ignored(self, embedding, thr: float = 0.8) -> bool:
        if not len(self.ignored):
            return False
        raw = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        if raw.shape[1] == self.dimension:
            raw = np.pad(raw, ((0, 0), (0, 128)))
        vector = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
        if self._faiss is not None:
            similarity = float(self._ignore_index.search(np.ascontiguousarray(vector), 1)[0][0, 0])
        else:
            similarity = float(np.max(self.ignored @ vector[0]))
        return similarity >= thr

    def remove_ignore(self, embedding, tolerance: float = 1e-5) -> bool:
        raw = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        if raw.shape[1] == self.dimension: raw = np.pad(raw, ((0,0),(0,self.ignore_dimension-self.dimension)))
        vector = raw / np.maximum(np.linalg.norm(raw,axis=1,keepdims=True),1e-12)
        for index, candidate in enumerate(self.ignored):
            if float(np.dot(candidate,vector[0])) >= 1.0-tolerance:
                keep=np.ones(len(self.ignored),dtype=bool); keep[index]=False; self.ignored=self.ignored[keep]
                self._rebuild(); return True
        return False

    def remove_class(self, class_id: int | str) -> None:
        keep = [label != class_id for label in self.class_ids]
        self.embeddings = self.embeddings[np.asarray(keep, dtype=bool)]
        self.class_ids = [label for label in self.class_ids if label != class_id]
        self._rebuild()

    def remove_embedding(self, embedding, class_id: int | str, tolerance: float = 1e-5) -> bool:
        vector = self._vector(embedding)[0]
        for index, (candidate, label) in enumerate(zip(self.embeddings, self.class_ids)):
            if label == class_id and float(np.dot(candidate, vector)) >= 1.0 - tolerance:
                keep = np.ones(len(self.embeddings), dtype=bool); keep[index] = False
                self.embeddings = self.embeddings[keep]
                self.class_ids.pop(index)
                self._rebuild()
                return True
        return False

    def save(self, path: str | Path | None = None) -> Path:
        if path is None:
            path = load_config()["prototypes_dir"]
        target = Path(path)
        if target.suffix != ".npz":
            target.mkdir(parents=True, exist_ok=True)
            target = target / "prototypes.npz"
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
        labels = np.asarray([f"{type(label).__name__}:{label}" for label in self.class_ids], dtype=str)
        # write then rename: the live camera worker reloads this file while the dashboard saves it
        tmp = target.with_name(f".{target.stem}.{os.getpid()}.tmp.npz")
        np.savez_compressed(tmp, dimension=self.dimension, embeddings=self.embeddings,
                            labels=labels, ignored=self.ignored)
        os.replace(tmp, target)
        return target

    @classmethod
    def load(cls, path: str | Path | None = None) -> "PrototypeMemory":
        if path is None:
            path = load_config()["prototypes_dir"]
        source = Path(path)
        if source.is_dir():
            source = source / "prototypes.npz"
        with np.load(source, allow_pickle=False) as data:
            memory = cls(int(data["dimension"]))
            memory.embeddings = np.asarray(data["embeddings"], dtype=np.float32)
            memory.ignored = np.asarray(data["ignored"], dtype=np.float32)
            if memory.ignored.shape[1] < memory.ignore_dimension:
                memory.ignored = np.pad(memory.ignored, ((0, 0), (0, memory.ignore_dimension-memory.ignored.shape[1])))
            memory.class_ids = []
            for value in data["labels"].tolist():
                kind, label = value.split(":", 1)
                memory.class_ids.append(int(label) if kind == "int" else label)
        memory._rebuild()
        return memory
