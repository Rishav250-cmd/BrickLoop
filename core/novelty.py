"""Class-agnostic proposals, novelty filtering, and persistent object clusters."""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np

from core.config import load_config
from core.prototypes import PrototypeMemory
from core.suggest import suggest_detection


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
        self.proposal_dir = self.state_path.parent / "proposals" / Path(inference.weights_path).stem
        self._fastsam = None
        self.state = {"next_track_id": 1, "previous": [], "clusters": []}
        if persist and self.state_path.exists():
            self.state = json.loads(self.state_path.read_text(encoding="utf-8"))
        self.state.setdefault("known_count_history", [])
        self.skip_counts = {"blur": 0, "known_drop": 0}
        # optional extra proposal filter (live camera: work area, learned background, shape), with
        # .geometry(proposals, image_shape) -> (kept, {reason: n}) before embedding and
        # .feature(proposal) -> reason | None after embedding
        self.proposal_gate = None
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
        vectors = np.asarray(cluster.get("member_embeddings", []), dtype=np.float32)
        if len(vectors) >= 2:
            vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
            n = len(vectors)
            coherence = float((np.square(vectors.sum(axis=0)).sum() - n) / (n * (n - 1)))
        else:
            coherence = 0.0
        cluster["mean_pairwise_similarity"] = coherence
        return "asked" if enough_members and enough_frames and coherence >= 0.75 else "pending"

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
                match["member_embeddings"] = match.get("member_embeddings", []) + cluster.get("member_embeddings", [])
                match["n_members"] = len(match["member_ids"]) if match["member_ids"] else old_n + new_n
                match["status"] = "asked" if "asked" in (match.get("status"), cluster.get("status")) else "pending"
        return merged

    def _proposal_cache_path(self, frame_idx: int) -> Path:
        return self.proposal_dir / f"{frame_idx}.npz"

    @staticmethod
    def _known_containment(proposal: dict, known: list[dict], image_shape, confidence: float) -> bool:
        px1, py1, px2, py2 = map(int, proposal["bbox"])
        ph, pw = image_shape[:2]
        px1, py1, px2, py2 = max(px1, 0), max(py1, 0), min(px2, pw), min(py2, ph)
        if px2 <= px1 or py2 <= py1: return False
        polygon = proposal.get("polygon")
        pmask = np.zeros((py2 - py1, px2 - px1), np.uint8)
        if polygon is not None:
            pts = np.asarray(polygon, dtype=np.int32) - np.array([px1, py1])
            cv2.fillPoly(pmask, [pts], 1)
        else:
            pmask[:] = 1
        parea = int(pmask.sum())
        if parea == 0: return False
        for detection in known:
            if detection.get("class_id") is None or float(detection.get("confidence", 0)) < confidence:
                continue
            kbox = detection.get("bbox")
            if not kbox or box_iou(proposal["bbox"], kbox) <= 0: continue
            kmask = np.zeros_like(pmask)
            kpoly = detection.get("polygon")
            if kpoly is not None and len(kpoly):
                points = np.asarray(kpoly, dtype=np.int32).reshape(-1, 2) - np.array([px1, py1])
                cv2.fillPoly(kmask, [points], 1)
            else:
                x1,y1,x2,y2=map(int,kbox)
                x1,y1,x2,y2=max(px1,x1)-px1,max(py1,y1)-py1,min(px2,x2)-px1,min(py2,y2)-py1
                if x2>x1 and y2>y1: kmask[y1:y2,x1:x2]=1
            if int(np.logical_and(pmask, kmask).sum()) / parea >= 0.6:
                return True
        return False

    @staticmethod
    def _combined_feature(image: np.ndarray, proposal: dict, dino: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        polygon = proposal.get("polygon")
        if polygon is not None and len(polygon) >= 3:
            cv2.fillPoly(mask, [np.asarray(polygon, dtype=np.int32)], 255)
        else:
            x1,y1,x2,y2=map(int,proposal["bbox"]); mask[max(0,y1):min(h,y2),max(0,x1):min(w,x2)]=255
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv], [0, 1], mask, [16, 8], [0, 180, 0, 256]).reshape(-1).astype(np.float32)
        hist /= max(float(hist.sum()), 1e-12)
        hist = hist / max(float(np.linalg.norm(hist)), 1e-12)
        dino = np.asarray(dino, dtype=np.float32).reshape(-1)
        dino /= max(float(np.linalg.norm(dino)), 1e-12)
        combined = np.concatenate((0.7 * dino, 0.3 * hist))
        return combined / max(float(np.linalg.norm(combined)), 1e-12)

    @staticmethod
    def _colour_hint(image: np.ndarray, proposal: dict) -> str | None:
        h,w=image.shape[:2]; mask=np.zeros((h,w),np.uint8)
        polygon=proposal.get("polygon")
        if polygon is not None and len(polygon)>=3: cv2.fillPoly(mask,[np.asarray(polygon,dtype=np.int32)],255)
        else:
            x1,y1,x2,y2=map(int,proposal["bbox"]); mask[max(0,y1):min(h,y2),max(0,x1):min(w,x2)]=255
        hsv=cv2.cvtColor(image,cv2.COLOR_RGB2HSV); pixels=hsv[mask>0]
        if not len(pixels): return None
        saturated=pixels[:,1]>100
        if float(saturated.mean())<.4: return None
        if float(((pixels[:,0]>=90)&(pixels[:,0]<=135)&saturated).mean())>=.5: return "blue"
        return None

    @staticmethod
    def _polygon_proposal(polygon, confidence=1.0):
        points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
        if len(points) < 3:
            return None
        x1, y1 = points.min(axis=0)
        x2, y2 = points.max(axis=0)
        return {"bbox": [float(x1), float(y1), float(x2), float(y2)],
                "polygon": points.tolist(), "confidence": float(confidence)}

    def _blob_proposals(self, image: np.ndarray, known: list[dict]) -> list[dict]:
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        mask = ((hsv[:, :, 1] > 120) & (hsv[:, :, 2] > 60)).astype(np.uint8)
        h, w = mask.shape
        mask[:int(h * .04)] = mask[int(h * .96):] = 0
        mask[:, :int(w * .04)] = mask[:, int(w * .96):] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        proposals = []
        for idx in range(1, count):
            x, y, bw, bh, area = map(int, stats[idx])
            if not 300 <= area <= 15000:
                continue
            aspect = max(bw, bh) / max(min(bw, bh), 1)
            if aspect < float(self.config.get("proposal_min_aspect", 1.1)) or aspect > float(self.config.get("proposal_max_aspect", 4.0)):
                continue
            component = (labels[y:y + bh, x:x + bw] == idx).astype(np.uint8) * 255
            contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            contour = max(contours, key=cv2.contourArea)
            solidity = cv2.contourArea(contour) / max(bw * bh, 1)
            if not 0.35 <= solidity <= 0.95:
                continue
            contour = contour + np.array([[[x, y]]], dtype=np.int32)
            proposal = self._polygon_proposal(cv2.approxPolyDP(contour, 2, True))
            if proposal and not any(d.get("class_id") is not None
                                    and float(d.get("confidence", 0)) >= float(self.config["known_conf"])
                                    and box_iou(proposal["bbox"], d["bbox"]) > 0.3 for d in known):
                proposals.append(proposal)
        return proposals

    def _fastsam_proposals(self, frame: dict, image_shape) -> list[dict]:
        if self._fastsam is None:
            from ultralytics import FastSAM
            self._fastsam = FastSAM("FastSAM-s.pt")
        result = self._fastsam(frame["image_path"], device=self.inference.device, retina_masks=True,
                               imgsz=1024, conf=0.4, iou=0.9, verbose=False)[0]
        proposals = []
        if result.masks is None or result.masks.xy is None:
            return proposals
        frame_area = int(image_shape[0]) * int(image_shape[1])
        for polygon in result.masks.xy:
            proposal = self._polygon_proposal(polygon)
            if proposal is None:
                continue
            x1, y1, x2, y2 = proposal["bbox"]
            area = max(0, x2 - x1) * max(0, y2 - y1)
            aspect = max(x2 - x1, y2 - y1) / max(min(x2 - x1, y2 - y1), 1)
            polygon_area = abs(float(cv2.contourArea(np.asarray(proposal["polygon"], dtype=np.float32))))
            solidity = polygon_area / max(area, 1)
            if (150 <= area <= frame_area * 0.05
                    and float(self.config.get("proposal_min_aspect", 1.1)) <= aspect <= float(self.config.get("proposal_max_aspect", 4.0))
                    and 0.35 <= solidity <= 0.95):
                proposals.append(proposal)
        return proposals

    def _propose(self, frame: dict, image: np.ndarray) -> list[dict]:
        path = self._proposal_cache_path(frame["frame_idx"])
        sources = self.config.get("proposal_sources", ["model"])
        if path.exists():
            try:
                with np.load(path, allow_pickle=False) as data:
                    if (str(data["weights_path"]) == self.inference.weights_path
                            and str(data["sources"]) == ",".join(sources)
                            and str(data["proposal_version"]) == "shape-gate-2"):
                        boxes = data["boxes"].astype(np.float32)
                        polygons = [json.loads(str(v)) if str(v) else None for v in data["polygons"]]
                        self.last_proposal_counts = json.loads(str(data["counts"]))
                        self.last_source_proposals = json.loads(str(data["source_proposals"]))
                        cached_sources = data["proposal_sources_final"].tolist()
                        return [{"bbox": box.tolist(), "polygon": polygons[i], "source": cached_sources[i],
                                 "confidence": float(data["confidences"][i])}
                                for i, box in enumerate(boxes)]
            except (OSError, KeyError, ValueError):
                pass
        by_source = {source: [] for source in sources}
        if "model" in by_source:
            result = self.inference.model.predict(source=frame["image_path"],
                conf=float(self.config["proposal_conf"]), agnostic_nms=True,
                device=self.inference.device, verbose=False)[0]
            if result.boxes is not None and len(result.boxes):
                boxes = result.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
                confidence = result.boxes.conf.detach().cpu().numpy().astype(np.float32)
                polygons = result.masks.xy if getattr(result, "masks", None) is not None else None
                for idx, (box, conf) in enumerate(zip(boxes, confidence)):
                    polygon = np.asarray(polygons[idx], dtype=np.float32) if polygons is not None and idx < len(polygons) else None
                    by_source["model"].append({"bbox": box.tolist(), "polygon": polygon.tolist() if polygon is not None else None,
                                               "confidence": float(conf)})
        if "blobs" in by_source:
            by_source["blobs"] = self._blob_proposals(image, getattr(self, "_known_for_proposals", []))
        if "fastsam" in by_source:
            by_source["fastsam"] = self._fastsam_proposals(frame, image.shape)
        self.last_proposal_counts = {source: len(items) for source, items in by_source.items()}
        self.last_source_proposals = by_source
        self.last_source_proposals = by_source
        proposals = [dict(item, source=source) for source, items in by_source.items() for item in items]
        kept = []
        for proposal in sorted(proposals, key=lambda item: item["confidence"], reverse=True):
            if all(box_iou(proposal["bbox"], prior["bbox"]) <= 0.5 for prior in kept):
                kept.append(proposal)
        proposals = kept
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, weights_path=self.inference.weights_path, sources=",".join(sources),
            proposal_version="shape-gate-2", counts=json.dumps(self.last_proposal_counts),
            source_proposals=json.dumps(by_source, default=lambda value: np.asarray(value).tolist()),
            proposal_sources_final=np.asarray([p.get("source", "unknown") for p in proposals], dtype=str),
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

    def _persist_detection(self, frame_idx: int, proposal_idx: int, proposal: dict,
                           class_id: int | None = None, source: str = "model") -> int:
        connection = self.inference.connection
        frame_row = connection.execute(
            "SELECT id FROM frame WHERE video=? AND frame_idx=?", (self.video, frame_idx)
        ).fetchone()
        if frame_row is None:
            raise RuntimeError(f"Frame {self.video}:{frame_idx} was not written before novelty processing")
        frame_id = frame_row["id"]
        embedding_idx = 10000 + proposal_idx
        existing = connection.execute(
            "SELECT id FROM detection WHERE frame_id=? AND embedding_idx=? AND source=?",
            (frame_id, embedding_idx, source),
        ).fetchone()
        if existing:
            connection.execute("UPDATE detection SET class_id=?,confidence=? WHERE id=?",
                               (class_id,proposal["confidence"],existing["id"]))
            vector = np.asarray(proposal["embedding"], dtype=np.float32)
            connection.execute(
                "INSERT OR REPLACE INTO detection_embedding(detection_id, dimension, vector) VALUES (?, ?, ?)",
                (existing["id"], vector.size, vector.tobytes()),
            )
            connection.commit()
            return int(existing["id"])
        cursor = connection.execute(
            """INSERT INTO detection(frame_id, track_id, class_id, confidence, bbox, polygon,
               embedding_idx, model_version, source) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (frame_id, proposal.get("track_id"), class_id, proposal["confidence"], json.dumps(proposal["bbox"]),
             json.dumps(proposal.get("polygon")), embedding_idx, self.inference.model_version_id, source),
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
            # a user answer (labelled/ignored) stored by another process is never overwritten
            connection.execute(
                """UPDATE novel_cluster SET n_members=?, example_detection_ids=?,
                   status=CASE WHEN status IN ('labelled','ignored') THEN status ELSE ? END WHERE id=?""",
                (cluster["n_members"], examples, cluster["status"], cluster["id"]),
            )
            row = connection.execute("SELECT status FROM novel_cluster WHERE id=?", (cluster["id"],)).fetchone()
            if row is not None and row["status"] in {"labelled", "ignored"}:
                cluster["status"] = row["status"]
        connection.commit()

    def _merge_state_clusters(self) -> None:
        if self.persist:  # answers stored meanwhile by another process (live dashboard) are final
            ids = [c["id"] for c in self.state["clusters"] if isinstance(c.get("id"), int) and c["id"] > 0
                   and c.get("status") not in {"ignored", "labelled"}]
            if ids:
                rows = self.inference.connection.execute(
                    f"SELECT id, status FROM novel_cluster WHERE id IN ({','.join('?' * len(ids))})", ids).fetchall()
                final = {int(r["id"]): r["status"] for r in rows if r["status"] in {"ignored", "labelled"}}
                for cluster in self.state["clusters"]:
                    if cluster.get("id") in final:
                        cluster["status"] = final[cluster["id"]]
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
            tmp = self.state_path.with_name(f".{self.state_path.name}.tmp")
            tmp.write_text(json.dumps(self.state), encoding="utf-8")
            os.replace(tmp, self.state_path)  # the dashboard reads this while the live worker writes it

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
        self._known_for_proposals = known_detections
        proposals = self._propose(frame, image)
        source_proposals = getattr(self, "last_source_proposals", {})
        self.last_proposals_before_filters = [dict(p, source=s) for s, items in source_proposals.items() for p in items]
        proposal_counts = dict(getattr(self, "last_proposal_counts", {}))
        proposal_candidates = proposals
        removed_by_containment = []
        proposals = []
        for proposal in proposal_candidates:
            if self._known_containment(proposal, known_detections, image.shape,
                                       float(self.config["known_conf"])):
                removed_by_containment.append(proposal)
            else:
                proposals.append(proposal)
        containment_removed = len(proposal_candidates) - len(proposals)
        proposals = self.filter_proposals(proposals, known_detections, image.shape)
        dropped: dict[str, int] = {}
        if self.proposal_gate is not None:
            proposals, dropped = self.proposal_gate.geometry(proposals, image.shape)
            dropped = dict(dropped)
        self.last_proposals_after_filters = proposals
        boxes = [p["bbox"] for p in proposals]
        polygons = [p["polygon"] for p in proposals]
        embeddings = self.inference.embedder.embed_crops(image, boxes, polygons)
        kept = []
        for proposal, vector in zip(proposals, embeddings):
            proposal["embedding"] = vector
            proposal["cluster_embedding"] = self._combined_feature(image, proposal, vector)
            proposal["max_similarity"] = self.prototypes.max_similarity_to_known(vector)
            if self.proposal_gate is not None:
                reason = self.proposal_gate.feature(proposal)
                if reason:
                    dropped[reason] = dropped.get(reason, 0) + 1
                    continue
            proposal["suggestion"] = suggest_detection(
                self.prototypes, vector, self.inference.connection,
                threshold=float(self.config["suggest_threshold"]),
                color_hint=self._colour_hint(image,proposal))
            kept.append(proposal)
        proposals = kept
        track_frame = []
        novel = []
        suggestions = []
        frame_gt = []
        for proposal_idx, proposal in enumerate(proposals):
            if proposal.get("suggestion"):
                # suggestions are tracked across key frames too (track propagation, core/propagation.py)
                proposal["track_id"] = self._assign_track(proposal, known_detections)
                track_frame.append({"bbox": proposal["bbox"], "track_id": proposal["track_id"]})
                did=self._persist_detection(frame["frame_idx"],proposal_idx,proposal,
                                            proposal["suggestion"]["class_id"],"few-shot") if self.persist else None
                proposal["detection_id"]=did
                suggestions.append({**proposal["suggestion"],"bbox":proposal["bbox"],"polygon":proposal.get("polygon"),
                                    "confidence":proposal["suggestion"]["similarity"],"detection_id":did,
                                    "source":"few-shot"})
                continue
            track_id = self._assign_track(proposal, known_detections)
            proposal["track_id"] = track_id
            track_frame.append({"bbox": proposal["bbox"], "track_id": track_id})
            is_ignored = self.prototypes.is_ignored(proposal["cluster_embedding"], thr=0.80)
            if is_ignored:
                dropped["ignored"] = dropped.get("ignored", 0) + 1
            if proposal["max_similarity"] >= threshold or is_ignored:
                continue
            detection_id = self._persist_detection(frame["frame_idx"], proposal_idx, proposal) if self.persist else None
            proposal["detection_id"] = detection_id
            active_clusters = [c for c in self.state["clusters"] if c.get("status") not in {"ignored", "labelled"}]
            cluster = next((candidate for candidate in active_clusters
                            if float(np.dot(np.asarray(candidate["mean_embedding"], dtype=np.float32),
                                            proposal["cluster_embedding"])) > 0.8), None)
            if cluster is None:
                cluster = {"id": None, "track_ids": [], "mean_embedding": proposal["cluster_embedding"].tolist(),
                           "n_members": 0, "examples": [], "member_ids": [], "frame_indices": [],
                           "member_embeddings": [], "status": "pending"}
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
            new_mean = (np.asarray(cluster["mean_embedding"], dtype=np.float32) * old_n + proposal["cluster_embedding"]) / (old_n + 1)
            new_mean /= max(float(np.linalg.norm(new_mean)), 1e-12)
            cluster["mean_embedding"] = new_mean.tolist()
            cluster.setdefault("member_embeddings", []).append(proposal["cluster_embedding"].tolist())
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
        return {"proposals": proposals, "novel": novel, "suggestions": suggestions,
                "clusters": self.state["clusters"],
                "proposal_counts": proposal_counts, "containment_removed": containment_removed,
                "removed_by_containment": removed_by_containment, "dropped": dropped,
                "skip_reason": None, "known_count": known_count,
                "surfaced_count": len(surfaced), "pending_count": len(pending)}
