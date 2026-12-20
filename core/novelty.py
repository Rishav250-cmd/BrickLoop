"""Class-agnostic proposals, novelty filtering, and persistent object clusters."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from core.config import load_config
from core.prototypes import PrototypeMemory


def box_iou(box_a, box_b) -> float:
    """Intersection over union for xyxy boxes."""
    ax1, ay1, ax2, ay2 = map(float, box_a)
    bx1, by1, bx2, by2 = map(float, box_b)
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return intersection / max(area_a + area_b - intersection, 1e-12)


class NoveltyDetector:
    """Propose unknown objects, compare embeddings, and maintain novel clusters."""

    def __init__(self, inference, prototypes: PrototypeMemory | None = None,
                 video: str = "video", state_dir: str | Path | None = None,
                 persist: bool = True):
        self.inference = inference
        self.config = inference.config
        self.prototypes = prototypes or PrototypeMemory.load(self.config["prototypes_dir"])
        self.video = video
        self.persist = persist
        if self.config.get("use_sam", False):
            raise RuntimeError("SAM 2 is optional and not installed; set use_sam: false")
        self.state_path = Path(state_dir or self.config["cache_dir"]) / video / "novel_clusters.json"
        self.state = {"next_track_id": 1, "previous": [], "clusters": []}
        if persist and self.state_path.exists():
            self.state = json.loads(self.state_path.read_text(encoding="utf-8"))
        self.state.setdefault("known_count_history", [])
        self.skip_counts = {"blur": 0, "known_drop": 0}
        self._upgrade_cluster_state()

    def _upgrade_cluster_state(self) -> None:
        """Backfill member/frame IDs for clusters written by the previous replay."""
        clusters = self.state.get("clusters", [])
        for cluster in clusters:
            cluster.setdefault("member_ids", [])
            cluster.setdefault("frame_indices", [])
        if self.persist and clusters:
            rows = self.inference.connection.execute(
                """SELECT d.id, d.track_id, f.frame_idx FROM detection d JOIN frame f ON f.id=d.frame_id
                   WHERE f.video=? AND d.embedding_idx>=10000 AND d.source='model'""", (self.video,)
            ).fetchall()
            for cluster in clusters:
                if cluster["member_ids"] and cluster["frame_indices"]:
                    continue
                track_ids = set(cluster.get("track_ids", []))
                matches = [row for row in rows if row["track_id"] in track_ids]
                cluster["member_ids"] = sorted({int(row["id"]) for row in matches})
                cluster["frame_indices"] = sorted({int(row["frame_idx"]) for row in matches})
                if cluster["member_ids"]:
                    cluster["n_members"] = len(cluster["member_ids"])
                if cluster.get("status") not in {"labelled", "ignored"}:
                    cluster["status"] = self._cluster_status(cluster)
                if cluster.get("id") is not None:
                    self.inference.connection.execute(
                        "UPDATE novel_cluster SET n_members=?, status=? WHERE id=?",
                        (cluster["n_members"], cluster["status"], cluster["id"]),
                    )
            self.inference.connection.commit()

    def _cluster_status(self, cluster: dict) -> str:
        if cluster.get("status") in {"labelled", "ignored"}:
            return cluster["status"]
        enough_members = int(cluster.get("n_members", 0)) >= int(self.config["min_cluster_members"])
        enough_frames = len(set(cluster.get("frame_indices", []))) >= int(self.config["min_cluster_keyframes"])
        return "asked" if enough_members and enough_frames else "pending"

    @staticmethod
    def filter_proposals(proposals: list[dict], known: list[dict], image_shape,
                         iou_threshold: float = 0.5, min_area: float = 150.0,
                         border_px: int = 1) -> list[dict]:
        """Remove known overlaps, tiny/border fragments, then class-agnostic NMS."""
        height, width = image_shape[:2]
        known_boxes = [d["bbox"] for d in known if d.get("class_id") is not None
                       and float(d.get("confidence", 0.0)) >= 0.5]
        eligible = []
        for proposal in proposals:
            x1, y1, x2, y2 = map(float, proposal["bbox"])
            if x2 <= x1 or y2 <= y1:
                continue
            polygon = proposal.get("polygon")
            area = float(cv2.contourArea(np.asarray(polygon, dtype=np.float32))) if polygon is not None and len(polygon) >= 3 else (x2 - x1) * (y2 - y1)
            if area < min_area:
                continue
            if x1 <= border_px or y1 <= border_px or x2 >= width - border_px or y2 >= height - border_px:
                continue
            if any(box_iou(proposal["bbox"], known_box) > iou_threshold for known_box in known_boxes):
                continue
            eligible.append(proposal)

        kept = []
        for proposal in sorted(eligible, key=lambda d: float(d.get("confidence", 0.0)), reverse=True):
            if all(box_iou(proposal["bbox"], prior["bbox"]) <= iou_threshold for prior in kept):
                kept.append(proposal)
        return kept

    @staticmethod
    def merge_clusters(clusters: list[dict], similarity_threshold: float = 0.8) -> list[dict]:
        """Merge cluster records when their normalized mean embeddings are similar."""
        merged = []
        for cluster in clusters:
            vector = np.asarray(cluster["mean_embedding"], dtype=np.float32)
            norm = np.linalg.norm(vector)
            vector = vector / max(float(norm), 1e-12)
            match = next((existing for existing in merged
                          if float(np.dot(vector, np.asarray(existing["mean_embedding"], dtype=np.float32))) > similarity_threshold), None)
            if match is None:
                clone = dict(cluster)
                clone["mean_embedding"] = vector.tolist()
                merged.append(clone)
            else:
                old_n = int(match["n_members"])
                new_n = int(cluster["n_members"])
                mean = (np.asarray(match["mean_embedding"]) * old_n + vector * new_n) / max(old_n + new_n, 1)
                mean /= max(float(np.linalg.norm(mean)), 1e-12)
                match["mean_embedding"] = mean.tolist()
                match["n_members"] = old_n + new_n
                match["track_ids"] = sorted(set(match.get("track_ids", [])) | set(cluster.get("track_ids", [])))
                match["examples"] = (match.get("examples", []) + cluster.get("examples", []))[:6]
                match["member_ids"] = sorted(set(match.get("member_ids", [])) | set(cluster.get("member_ids", [])))
                match["frame_indices"] = sorted(set(match.get("frame_indices", [])) | set(cluster.get("frame_indices", [])))
                match["n_members"] = len(match["member_ids"]) if match["member_ids"] else old_n + new_n
                match["status"] = "asked" if "asked" in (match.get("status"), cluster.get("status")) else "pending"
        return merged

    def _proposal_cache_path(self, frame_idx: int) -> Path:
        return self.state_path.parent / f"proposals_{frame_idx}.npz"

    def _propose(self, frame: dict, image: np.ndarray) -> list[dict]:
        path = self._proposal_cache_path(frame["frame_idx"])
        if path.exists():
            try:
                with np.load(path, allow_pickle=False) as data:
                    if str(data["weights_path"]) == self.inference.weights_path:
                        boxes = data["boxes"].astype(np.float32)
                        polygons = [json.loads(str(v)) if str(v) else None for v in data["polygons"]]
                        return [{"bbox": box.tolist(), "polygon": polygons[i],
                                 "confidence": float(data["confidences"][i])}
                                for i, box in enumerate(boxes)]
            except (OSError, KeyError, ValueError):
                pass
        predictions = self.inference.model.predict(
            source=frame["image_path"], conf=float(self.config["proposal_conf"]),
            agnostic_nms=True, device=self.inference.device, verbose=False,
        )
        result = predictions[0]
        proposals = []
        if result.boxes is not None and len(result.boxes):
            boxes = result.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
            confidences = result.boxes.conf.detach().cpu().numpy().astype(np.float32)
            polygons = None
            if getattr(result, "masks", None) is not None and result.masks.xy is not None:
                polygons = [np.asarray(poly, dtype=np.float32) for poly in result.masks.xy]
            for idx, (box, confidence) in enumerate(zip(boxes, confidences)):
                polygon = polygons[idx].reshape(-1, 2).tolist() if polygons is not None and idx < len(polygons) else None
                proposals.append({"bbox": box.tolist(), "polygon": polygon, "confidence": float(confidence)})
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, weights_path=self.inference.weights_path,
            boxes=np.asarray([p["bbox"] for p in proposals], dtype=np.float32).reshape(-1, 4),
            polygons=np.asarray([json.dumps(p["polygon"]) if p["polygon"] is not None else "" for p in proposals], dtype=str),
            confidences=np.asarray([p["confidence"] for p in proposals], dtype=np.float32),
        )
        return proposals

    def _assign_track(self, proposal: dict, known: list[dict]) -> str:
        matched_known = [d for d in known if d.get("track_id") is not None
                         and box_iou(proposal["bbox"], d["bbox"]) >= 0.3]
        if matched_known:
            return f"det:{max(matched_known, key=lambda d: box_iou(proposal['bbox'], d['bbox']))['track_id']}"
        matches = [(box_iou(proposal["bbox"], previous["bbox"]), previous["track_id"])
                   for previous in self.state.get("previous", [])]
        if matches:
            overlap, track_id = max(matches)
            if overlap >= 0.3:
                return track_id
        track_id = f"proposal:{self.state['next_track_id']}"
        self.state["next_track_id"] += 1
        return track_id

    def _persist_detection(self, frame_idx: int, proposal_idx: int, proposal: dict) -> int:
        connection = self.inference.connection
        frame_row = connection.execute(
            "SELECT id FROM frame WHERE video=? AND frame_idx=?", (self.video, frame_idx)
        ).fetchone()
        if frame_row is None:
            raise RuntimeError(f"Frame {self.video}:{frame_idx} was not written before novelty processing")
        frame_id = frame_row["id"]
        embedding_idx = 10000 + proposal_idx
        existing = connection.execute(
            "SELECT id FROM detection WHERE frame_id=? AND embedding_idx=? AND source='model'",
            (frame_id, embedding_idx),
        ).fetchone()
        if existing:
            vector = np.asarray(proposal["embedding"], dtype=np.float32)
            connection.execute(
                "INSERT OR REPLACE INTO detection_embedding(detection_id, dimension, vector) VALUES (?, ?, ?)",
                (existing["id"], vector.size, vector.tobytes()),
            )
            connection.commit()
            return int(existing["id"])
        cursor = connection.execute(
            """INSERT INTO detection(frame_id, track_id, class_id, confidence, bbox, polygon,
               embedding_idx, model_version, source) VALUES (?, ?, NULL, ?, ?, ?, ?, ?, 'model')""",
            (frame_id, proposal.get("track_id"), proposal["confidence"], json.dumps(proposal["bbox"]),
             json.dumps(proposal.get("polygon")), embedding_idx, self.inference.model_version_id),
        )
        vector = np.asarray(proposal["embedding"], dtype=np.float32)
        connection.execute(
            "INSERT OR REPLACE INTO detection_embedding(detection_id, dimension, vector) VALUES (?, ?, ?)",
            (cursor.lastrowid, vector.size, vector.tobytes()),
        )
        connection.commit()
        return int(cursor.lastrowid)

    def _upsert_cluster(self, cluster: dict) -> None:
        if not self.persist:
            return
        connection = self.inference.connection
        examples = json.dumps(cluster["examples"][:6])
        if cluster.get("id") is None:
            cursor = connection.execute(
                """INSERT INTO novel_cluster(prototype_embedding_idx, n_members, example_detection_ids, status)
                   VALUES (NULL, ?, ?, ?)""",
                (cluster["n_members"], examples, cluster["status"]),
            )
            cluster["id"] = int(cursor.lastrowid)
            connection.execute("UPDATE novel_cluster SET prototype_embedding_idx=? WHERE id=?",
                               (cluster["id"], cluster["id"]))
        else:
            connection.execute(
                "UPDATE novel_cluster SET n_members=?, example_detection_ids=?, status=? WHERE id=?",
                (cluster["n_members"], examples, cluster["status"], cluster["id"]),
            )
        connection.commit()

    def _merge_state_clusters(self) -> None:
        active = [c for c in self.state["clusters"] if c.get("status") not in {"ignored", "labelled"}]
        terminal = [c for c in self.state["clusters"] if c.get("status") in {"ignored", "labelled"}]
        merged = self.merge_clusters(active, similarity_threshold=0.8)
        if len(merged) == len(active):
            self.state["clusters"] = merged + terminal
            return
        for cluster in merged:
            cluster["status"] = self._cluster_status(cluster)
        if self.persist:
            active_ids = {c.get("id") for c in merged}
            removed_ids = {c.get("id") for c in active} - active_ids
            for removed_id in removed_ids:
                if removed_id is not None:
                    self.inference.connection.execute("DELETE FROM novel_cluster WHERE id=?", (removed_id,))
            self.inference.connection.commit()
            for cluster in merged:
                self._upsert_cluster(cluster)
        self.state["clusters"] = merged + terminal

    def _save_state(self) -> None:
        if self.persist:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            self.state_path.write_text(json.dumps(self.state), encoding="utf-8")

    def process_frame(self, frame: dict, known_detections: list[dict] | None = None,
                      threshold: float | None = None) -> dict:
        """Propose and cluster novel regions from one already-inferred frame."""
        known_detections = known_detections or []
        threshold = float(self.config["novelty_threshold"] if threshold is None else threshold)
        known_count = sum(d.get("class_id") is not None
                          and float(d.get("confidence", 0.0)) >= float(self.config["known_conf"])
                          for d in known_detections)
        history = self.state["known_count_history"][-10:]
        reason = None
        if frame.get("skipped", False) or float(frame.get("blur_score", 0.0)) > float(self.config["blur_threshold"]):
            reason = "blur"
        elif history:
            median = float(np.median(history))
            if median > 0 and known_count < median * (1.0 - float(self.config["novelty_drop_ratio"])):
                reason = "known_drop"
        self.state["known_count_history"] = (history + [known_count])[-10:]
        if reason is not None:
            self.skip_counts[reason] += 1
            self._save_state()
            return {"proposals": [], "novel": [], "clusters": self.state["clusters"],
                    "skip_reason": reason, "known_count": known_count}
        image_bgr = cv2.imread(frame["image_path"], cv2.IMREAD_COLOR)
        if image_bgr is None:
            return {"proposals": [], "novel": [], "clusters": self.state["clusters"],
                    "skip_reason": "unreadable", "known_count": known_count}
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        proposals = self._propose(frame, image)
        proposals = self.filter_proposals(proposals, known_detections, image.shape)
        boxes = [p["bbox"] for p in proposals]
        polygons = [p["polygon"] for p in proposals]
        embeddings = self.inference.embedder.embed_crops(image, boxes, polygons)
        for proposal, vector in zip(proposals, embeddings):
            proposal["embedding"] = vector
            proposal["max_similarity"] = self.prototypes.max_similarity_to_known(vector)
        track_frame = []
        novel = []
        frame_gt = []
        for proposal_idx, proposal in enumerate(proposals):
            track_id = self._assign_track(proposal, known_detections)
            proposal["track_id"] = track_id
            track_frame.append({"bbox": proposal["bbox"], "track_id": track_id})
            is_ignored = self.prototypes.is_ignored(proposal["embedding"], thr=threshold)
            if proposal["max_similarity"] >= threshold or is_ignored:
                continue
            detection_id = self._persist_detection(frame["frame_idx"], proposal_idx, proposal) if self.persist else None
            proposal["detection_id"] = detection_id
            active_clusters = [c for c in self.state["clusters"] if c.get("status") != "ignored"]
            cluster = next((c for c in active_clusters if track_id in c.get("track_ids", [])), None)
            if cluster is None:
                for candidate in active_clusters:
                    mean = np.asarray(candidate["mean_embedding"], dtype=np.float32)
                    if float(np.dot(mean, proposal["embedding"])) > 0.8:
                        cluster = candidate
                        break
            if cluster is None:
                cluster = {"id": None, "track_ids": [], "mean_embedding": proposal["embedding"].tolist(),
                           "n_members": 0, "examples": [], "member_ids": [], "frame_indices": [],
                           "status": "pending"}
                self.state["clusters"].append(cluster)
                if not self.persist:
                    cluster["id"] = -1 - len([c for c in self.state["clusters"]
                                               if isinstance(c.get("id"), int) and c["id"] < 0])
                else:
                    self._upsert_cluster(cluster)
                proposal["new_cluster"] = True
            else:
                proposal["new_cluster"] = False
            was_surfaced = cluster.get("status") == "asked"
            cluster["track_ids"] = sorted(set(cluster.get("track_ids", [])) | {track_id})
            old_n = int(cluster["n_members"])
            new_mean = (np.asarray(cluster["mean_embedding"], dtype=np.float32) * old_n + proposal["embedding"]) / (old_n + 1)
            new_mean /= max(float(np.linalg.norm(new_mean)), 1e-12)
            cluster["mean_embedding"] = new_mean.tolist()
            member_id = detection_id if detection_id is not None else f"{frame['frame_idx']}:{proposal_idx}"
            if member_id not in cluster["member_ids"]:
                cluster["member_ids"].append(member_id)
                cluster["n_members"] = len(cluster["member_ids"])
                cluster["frame_indices"] = sorted(set(cluster["frame_indices"]) | {int(frame["frame_idx"])})
            if detection_id is not None and detection_id not in cluster["examples"] and len(cluster["examples"]) < 6:
                cluster["examples"].append(detection_id)
            cluster["status"] = self._cluster_status(cluster)
            self._upsert_cluster(cluster)
            proposal["cluster_id"] = cluster["id"]
            proposal["surfaced"] = cluster["status"] == "asked"
            proposal["newly_surfaced"] = not was_surfaced and cluster["status"] == "asked"
            novel.append(proposal)
            self._merge_state_clusters()
            final_cluster = next((c for c in self.state["clusters"]
                                  if track_id in c.get("track_ids", []) and c.get("status") != "ignored"), cluster)
            if final_cluster.get("id") != cluster.get("id"):
                proposal["new_cluster"] = False
            proposal["cluster_id"] = final_cluster.get("id")
        self.state["previous"] = track_frame
        self._save_state()
        surfaced = [c for c in self.state["clusters"] if c.get("status") == "asked"]
        pending = [c for c in self.state["clusters"] if c.get("status") == "pending"]
        return {"proposals": proposals, "novel": novel, "clusters": self.state["clusters"],
                "skip_reason": None, "known_count": known_count,
                "surfaced_count": len(surfaced), "pending_count": len(pending)}
