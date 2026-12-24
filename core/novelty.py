"""Class-agnostic proposals, novelty filtering, and persistent object clusters."""

from __future__ import annotations

import json
import time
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


def split_similarity(matrix: np.ndarray, feature) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Similarities of a 512-d novelty feature (0.7 DINOv2 + 0.3 HSV histogram, see _combined_feature) to each
    row of `matrix`, per part: (dino, hsv, combined). Rows without a colour part (old 384-d entries, zero-padded)
    get hsv = 1.0, i.e. only the DINOv2 part is checked for them."""
    matrix = np.asarray(matrix, dtype=np.float32).reshape(-1, 512)
    feature = np.asarray(feature, dtype=np.float32).reshape(-1)
    if feature.size == 384:
        feature = np.pad(feature, (0, 128))

    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
    rows_d, rows_h = matrix[:, :384], matrix[:, 384:]
    dino = unit(rows_d) @ unit(feature[:384])
    has_colour = np.linalg.norm(rows_h, axis=1) > 1e-6
    if np.linalg.norm(feature[384:]) > 1e-6:
        hsv = np.where(has_colour, unit(rows_h) @ unit(feature[384:]), 1.0)
    else:
        hsv = np.ones(len(matrix), dtype=np.float32)
    combined = unit(matrix) @ unit(feature)
    return dino.astype(np.float32), hsv.astype(np.float32), combined.astype(np.float32)


def grey_share(features) -> np.ndarray:
    """Share of the colour histogram (H 16 x S 8 bins, see _combined_feature) with saturation < 25 % per row.
    Hue is noise on grey / white / black surfaces, so the HSV similarity of two such objects says nothing."""
    hist = np.abs(np.asarray(features, dtype=np.float32).reshape(-1, 512)[:, 384:]).reshape(-1, 16, 8)
    return hist[:, :, :2].sum(axis=(1, 2)) / np.maximum(hist.sum(axis=(1, 2)), 1e-12)


def colour_match(dino: np.ndarray, hsv: np.ndarray, feature, matrix, min_dino: float, min_hsv: float,
                 grey_min_dino: float = 0.85, grey: float = 0.8) -> np.ndarray:
    """Live "same object" test per row of `matrix`: DINOv2 >= min_dino AND colour histogram >= min_hsv; for two
    achromatic objects (both >= `grey` of their pixels unsaturated) the colour test is skipped and DINOv2 must
    reach max(min_dino, grey_min_dino) instead. Measured on the webcam: the same white ceiling light / grey wall
    item scored DINOv2 0.89-0.96 but HSV 0.07-0.67 between frames; real new parts score <= 0.59 DINOv2."""
    ok = (dino >= float(min_dino)) & (hsv >= float(min_hsv))
    both_grey = (grey_share(feature)[0] >= grey) & (grey_share(matrix) >= grey)
    return ok | (both_grey & (dino >= max(float(min_dino), float(grey_min_dino))))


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
        self.last_timings: dict[str, float] = {}     # ms per stage of the last process_frame (camera --profile)
        # live camera ("fates"): what happened to every proposal of the last frame, for the debug view and
        # "Why not detected?"; dicts {bbox, source, stage, kept, detail}
        self.last_fates: list[dict] = []
        self.max_proposal_area_fn = None              # live: lambda image_shape -> px (work-area relative)
        self._last_state_save = 0.0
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
        if cluster.get("forced_asked"):   # live belt stop opened the question (core/belt_supervisor.py)
            return "asked"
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
        window = self.config.get("surface_window_s")
        if window:   # live camera: >= surface_sightings key frames within any window of surface_window_s seconds
            times = sorted({t for t, _ in cluster.get("sightings", [])})
            need = int(self.config.get("surface_sightings", 3))
            dense = any(times[i + need - 1] - times[i] <= float(window) for i in range(len(times) - need + 1))
            return "asked" if dense and coherence >= float(self.config.get("surface_coherence", 0.7)) else "pending"
        return "asked" if enough_members and enough_frames and coherence >= 0.75 else "pending"

    def _recent_cluster_at(self, proposal: dict, clusters: list[dict], now: float) -> dict | None:
        """Live: track ids change when an object moves or is re-segmented; a proposal overlapping (IoU >= 0.3)
        a sighting of a cluster from the last surface_window_s seconds, with a similar look (>= 0.6), joins it."""
        window = float(self.config.get("surface_window_s", 4))
        best, best_score = None, 0.0
        for cluster in clusters:
            recent = [box for t, box in cluster.get("sightings", []) if now - window <= t < now]
            if not recent:
                continue
            overlap = max(box_iou(proposal["bbox"], box) for box in recent)
            similarity = float(np.dot(np.asarray(cluster["mean_embedding"], dtype=np.float32), proposal["cluster_embedding"]))
            if overlap >= 0.3 and similarity >= 0.6 and overlap + similarity > best_score:
                best, best_score = cluster, overlap + similarity
        return best

    @staticmethod
    def _filter_reason(proposal: dict, known: list[dict], image_shape, kept: list[dict]) -> str:
        """Why filter_proposals removed a proposal (same tests, in the same order)."""
        height, width = image_shape[:2]
        x1, y1, x2, y2 = map(float, proposal["bbox"])
        if x2 <= x1 or y2 <= y1:
            return "empty box"
        polygon = proposal.get("polygon")
        area = float(cv2.contourArea(np.asarray(polygon, dtype=np.float32))) if polygon is not None and len(polygon) >= 3 else (x2 - x1) * (y2 - y1)
        if area < 150:
            return "size"
        if x1 <= 1 or y1 <= 1 or x2 >= width - 1 or y2 >= height - 1:
            return "frame border"
        if any(box_iou(proposal["bbox"], d["bbox"]) > 0.5 for d in known
               if d.get("class_id") is not None and float(d.get("confidence", 0.0)) >= 0.5):
            return "known part (overlap)"
        return "duplicate"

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

    def _commit(self) -> None:
        """Commit now, or once per frame when config defer_commits is set (live camera: one short write)."""
        if not self.config.get("defer_commits"):
            self.inference.connection.commit()

    def _fate(self, proposal: dict, stage: str, kept: bool = False, **detail) -> None:
        self.last_fates.append({"bbox": [round(float(v), 1) for v in proposal["bbox"]],
                                "source": proposal.get("source", "?"), "stage": stage, "kept": kept,
                                "detail": {k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v)
                                           for k, v in detail.items()}})

    def _ignored_match(self, feature) -> tuple[bool, dict]:
        """"Not a part" memory. Legacy: combined similarity >= 0.80. Live (config ignore_min_dino): the DINOv2
        part AND the HSV colour-histogram part of the best match must both be similar."""
        ignored = getattr(self.prototypes, "ignored", None)
        if ignored is None or not len(ignored):
            return False, {}
        min_dino = self.config.get("ignore_min_dino")
        if min_dino is None:
            hit = self.prototypes.is_ignored(feature, thr=0.80)
            return hit, {"similarity": split_similarity(np.asarray(ignored), feature)[2].max(initial=0.0)}
        dino, hsv, combined = split_similarity(np.asarray(ignored), feature)
        ok = colour_match(dino, hsv, feature, np.asarray(ignored), float(min_dino),
                          float(self.config.get("ignore_min_hsv", 0.8)),
                          grey_min_dino=float(self.config.get("grey_min_dino", 0.85)))
        best = int(np.argmax(np.where(ok, combined, -1.0))) if ok.any() else int(np.argmax(dino))
        return bool(ok.any()), {"dino": float(dino[best]), "hsv": float(hsv[best])}

    def _containment_override(self, proposal: dict, known: list[dict], image_shape) -> dict | None:
        """Live: a proposal inside a model detection is still sent on to suggest/novelty when that detection
        looks unlike its own class (prototype similarity < containment_min_class_sim) or more like a
        user-taught (LABELLED/LEARNING) class, e.g. the yellow pen that v4 calls beam_1x5_yellow."""
        if not self.config.get("containment_check"):
            return None
        holder = self._containing_detection(proposal, known, image_shape, float(self.config["known_conf"]))
        if holder is None or holder.get("embedding") is None:
            return None
        vector = np.asarray(holder["embedding"], dtype=np.float32)
        own = self.prototypes.class_similarity(vector, holder["class_id"]) \
            if hasattr(self.prototypes, "class_similarity") else None
        best_class, best_sim = self.prototypes.query(vector, k=5)
        taught = self._taught_classes()
        detail = {"model_class_id": holder["class_id"], "model_conf": float(holder.get("confidence", 0)),
                  "own_class_sim": own, "best_class_id": best_class, "best_sim": float(best_sim)}
        if own is not None and own < float(self.config.get("containment_min_class_sim", 0.75)):
            return {**detail, "why": "model detection unlike its class"}
        if best_class in taught and best_class != holder["class_id"] and best_sim > (own or 0.0) \
                and best_sim >= float(self.config["suggest_threshold"]):
            return {**detail, "why": "looks more like a taught class"}
        return None

    def _taught_classes(self) -> set:
        rows = self.inference.connection.execute(
            "SELECT id FROM part_class WHERE status IN ('LABELLED','LEARNING')").fetchall()
        return {int(r[0]) for r in rows}

    @staticmethod
    def _containing_detection(proposal: dict, known: list[dict], image_shape, confidence: float) -> dict | None:
        for detection in known:
            if NoveltyDetector._known_containment(proposal, [detection], image_shape, confidence):
                return detection
        return None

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
        # colour histogram over the object's own region only (the whole-frame HSV conversion per proposal
        # cost ~4 ms each); identical result: the mask is zero outside that region
        h, w = image.shape[:2]
        polygon = proposal.get("polygon")
        if polygon is not None and len(polygon) >= 3:
            pts = np.asarray(polygon, dtype=np.int32).reshape(-1, 2)
            x1, y1 = max(0, int(pts[:, 0].min())), max(0, int(pts[:, 1].min()))
            x2, y2 = min(w, int(pts[:, 0].max()) + 1), min(h, int(pts[:, 1].max()) + 1)
        else:
            x1, y1, x2, y2 = map(int, proposal["bbox"])
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            x1, y1, x2, y2 = 0, 0, w, h
        mask = np.zeros((y2 - y1, x2 - x1), np.uint8)
        if polygon is not None and len(polygon) >= 3:
            cv2.fillPoly(mask, [pts - np.array([x1, y1], dtype=np.int32)], 255)
        else:
            mask[:] = 255
        hsv = cv2.cvtColor(np.ascontiguousarray(image[y1:y2, x1:x2]), cv2.COLOR_RGB2HSV)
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
            t = time.perf_counter()
            from ultralytics import FastSAM
            self._fastsam = FastSAM("FastSAM-s.pt")
            self.last_timings["fastsam load"] = 1000 * (time.perf_counter() - t)
        t = time.perf_counter()
        result = self._fastsam(frame["image_path"], device=self.inference.device, retina_masks=True,
                               imgsz=1024, conf=0.4, iou=0.9, verbose=False)[0]
        self.last_timings["fastsam"] = 1000 * (time.perf_counter() - t)
        proposals = []
        if result.masks is None or result.masks.xy is None:
            return proposals
        frame_area = int(image_shape[0]) * int(image_shape[1])
        max_area = self.max_proposal_area_fn(image_shape) if self.max_proposal_area_fn else frame_area * 0.05
        min_aspect = float(self.config.get("proposal_min_aspect", 1.1))
        max_aspect = float(self.config.get("proposal_max_aspect", 4.0))
        for polygon in result.masks.xy:
            proposal = self._polygon_proposal(polygon)
            if proposal is None:
                continue
            x1, y1, x2, y2 = proposal["bbox"]
            area = max(0, x2 - x1) * max(0, y2 - y1)
            aspect = max(x2 - x1, y2 - y1) / max(min(x2 - x1, y2 - y1), 1)
            polygon_area = abs(float(cv2.contourArea(np.asarray(proposal["polygon"], dtype=np.float32))))
            solidity = polygon_area / max(area, 1)
            proposal["source"] = "fastsam"
            if not 150 <= area <= max_area:
                self._fate(proposal, "size", area=area, min=150, max=max_area)
            elif not min_aspect <= aspect <= max_aspect:
                self._fate(proposal, "aspect", aspect=aspect, min=min_aspect)
            elif not 0.35 <= solidity <= 0.95:
                self._fate(proposal, "solidity", solidity=solidity)
            else:
                proposals.append(proposal)
        return proposals

    def _propose(self, frame: dict, image: np.ndarray) -> list[dict]:
        path = self._proposal_cache_path(frame["frame_idx"])
        sources = self.config.get("proposal_sources", ["model"])
        use_cache = self.config.get("proposal_cache", True)
        if use_cache and path.exists():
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
            t = time.perf_counter()
            by_source["blobs"] = self._blob_proposals(image, getattr(self, "_known_for_proposals", []))
            self.last_timings["blobs"] = 1000 * (time.perf_counter() - t)
        if "fastsam" in by_source:
            by_source["fastsam"] = self._fastsam_proposals(frame, image.shape)
        self.last_proposal_counts = {source: len(items) for source, items in by_source.items()}
        self.last_source_proposals = by_source
        self.last_source_proposals = by_source
        proposals = [dict(item, source=source) for source, items in by_source.items() for item in items]
        kept = []
        for proposal in sorted(proposals, key=lambda item: item["confidence"], reverse=True):
            prior = next((prior for prior in kept if box_iou(proposal["bbox"], prior["bbox"]) > 0.5), None)
            if prior is None:
                kept.append(proposal)
            else:
                self._fate(proposal, "duplicate", of=prior.get("source"), iou=box_iou(proposal["bbox"], prior["bbox"]))
        proposals = kept
        if not use_cache:
            return proposals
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
            self._commit()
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
        self._commit()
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
        self._commit()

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
        if len(active) > 1:
            # merge_clusters only merges when some pair of (original) means is > 0.8 apart: check that with one
            # matrix product first (called per novel proposal; the pairwise Python loop cost ~300 ms per live
            # key frame with ~45 clusters)
            try:
                means = np.asarray([c["mean_embedding"] for c in active], dtype=np.float32)
            except ValueError:            # mixed sizes (old state file): use the full merge
                means = None
            if means is not None and means.ndim == 2:
                means /= np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-12)
            if means is not None and means.ndim == 2 and not (np.triu(means @ means.T, k=1) > 0.8).any():
                self.state["clusters"] = active + terminal
                return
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
            self._commit()
            for cluster in merged:
                self._upsert_cluster(cluster)
        self.state["clusters"] = merged + terminal

    def _save_state(self, force: bool = False) -> None:
        interval = float(self.config.get("state_save_interval_s", 0) or 0)
        if interval and not force and time.time() - self._last_state_save < interval:
            return
        self._last_state_save = time.time()
        if self.persist:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_name(f".{self.state_path.name}.tmp")
            tmp.write_text(json.dumps(self.state), encoding="utf-8")
            os.replace(tmp, self.state_path)  # the dashboard reads this while the live worker writes it

    def process_frame(self, frame: dict, known_detections: list[dict] | None = None,
                      threshold: float | None = None) -> dict:
        """Propose and cluster novel regions from one already-inferred frame."""
        known_detections = known_detections or []
        self.last_timings = {}
        self.last_fates = []
        tick = [time.perf_counter()]

        def lap(name):
            now = time.perf_counter()
            self.last_timings[name] = self.last_timings.get(name, 0.0) + 1000 * (now - tick[0])
            tick[0] = now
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
            return {"proposals": [], "novel": [], "clusters": self.state["clusters"], "fates": [],
                    "skip_reason": reason, "known_count": known_count,
                    "skip_detail": {"known_count": known_count, "median_before": float(np.median(history)) if history else None}}
        image_bgr = cv2.imread(frame["image_path"], cv2.IMREAD_COLOR)
        if image_bgr is None:
            return {"proposals": [], "novel": [], "clusters": self.state["clusters"],
                    "skip_reason": "unreadable", "known_count": known_count}
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        lap("read image")
        self._known_for_proposals = known_detections
        proposals = self._propose(frame, image)
        lap("propose (fastsam + blobs + cache)")
        source_proposals = getattr(self, "last_source_proposals", {})
        self.last_proposals_before_filters = [dict(p, source=s) for s, items in source_proposals.items() for p in items]
        proposal_counts = dict(getattr(self, "last_proposal_counts", {}))
        proposal_candidates = proposals
        removed_by_containment = []
        proposals = []
        known_conf = float(self.config["known_conf"])
        for proposal in proposal_candidates:
            if self._known_containment(proposal, known_detections, image.shape, known_conf):
                override = self._containment_override(proposal, known_detections, image.shape)
                if override is None:
                    holder = self._containing_detection(proposal, known_detections, image.shape, known_conf) or {}
                    removed_by_containment.append(proposal)
                    self._fate(proposal, "known part", class_id=holder.get("class_id"),
                               conf=float(holder.get("confidence", 0)))
                    continue
                proposal["containment_override"] = override
            proposals.append(proposal)
        containment_removed = len(removed_by_containment)
        # filter_proposals drops boxes overlapping confident model detections; overridden ones are exempt
        exempt = [p for p in proposals if p.get("containment_override")]
        checked = [p for p in proposals if not p.get("containment_override")]
        filtered = self.filter_proposals(checked, known_detections, image.shape)
        kept_ids = {id(p) for p in filtered}
        for proposal in checked:
            if id(proposal) not in kept_ids:
                self._fate(proposal, self._filter_reason(proposal, known_detections, image.shape, filtered))
        proposals = filtered + exempt
        dropped: dict[str, int] = {}
        if self.proposal_gate is not None:
            before = proposals
            proposals, dropped = self.proposal_gate.geometry(proposals, image.shape)
            dropped = dict(dropped)
            kept_ids = {id(p) for p in proposals}
            for proposal in before:
                if id(proposal) not in kept_ids:
                    reason, detail = proposal.get("_gate", ("shape", {}))
                    self._fate(proposal, "work area" if reason == "roi" else reason, **detail)
        self.last_proposals_after_filters = proposals
        boxes = [p["bbox"] for p in proposals]
        polygons = [p["polygon"] for p in proposals]
        lap("filters (containment, geometry)")
        embeddings = self.inference.embedder.embed_crops(image, boxes, polygons)
        lap("embed proposals (DINOv2)")
        self.last_timings["proposals embedded"] = float(len(boxes))
        kept = []
        for proposal, vector in zip(proposals, embeddings):
            proposal["embedding"] = vector
            proposal["cluster_embedding"] = self._combined_feature(image, proposal, vector)
            proposal["max_similarity"] = self.prototypes.max_similarity_to_known(vector)
            if self.proposal_gate is not None:
                reason = self.proposal_gate.feature(proposal)
                if reason:
                    dropped[reason] = dropped.get(reason, 0) + 1
                    self._fate(proposal, reason, **proposal.get("_gate_feature", {}))
                    continue
            proposal["suggestion"] = suggest_detection(
                self.prototypes, vector, self.inference.connection,
                threshold=float(self.config["suggest_threshold"]),
                color_hint=self._colour_hint(image,proposal))
            kept.append(proposal)
        proposals = kept
        lap("features + suggest")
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
                self._fate(proposal, "suggestion", kept=True, class_name=proposal["suggestion"].get("class_name"),
                           similarity=float(proposal["suggestion"]["similarity"]),
                           **({"containment_override": proposal["containment_override"]["why"]}
                              if proposal.get("containment_override") else {}))
                continue
            track_id = self._assign_track(proposal, known_detections)
            proposal["track_id"] = track_id
            track_frame.append({"bbox": proposal["bbox"], "track_id": track_id})
            is_ignored, ignore_detail = self._ignored_match(proposal["cluster_embedding"])
            if is_ignored:
                dropped["ignored"] = dropped.get("ignored", 0) + 1
                self._fate(proposal, "not a part", **ignore_detail)
                continue
            if proposal["max_similarity"] >= threshold:
                self._fate(proposal, "known (novelty threshold)", similarity=proposal["max_similarity"],
                           threshold=threshold)
                continue
            detection_id = self._persist_detection(frame["frame_idx"], proposal_idx, proposal) if self.persist else None
            proposal["detection_id"] = detection_id
            active_clusters = [c for c in self.state["clusters"] if c.get("status") not in {"ignored", "labelled"}]
            cluster = next((candidate for candidate in active_clusters
                            if float(np.dot(np.asarray(candidate["mean_embedding"], dtype=np.float32),
                                            proposal["cluster_embedding"])) > 0.8), None)
            if cluster is None and frame.get("time") is not None and self.config.get("surface_window_s"):
                cluster = self._recent_cluster_at(proposal, active_clusters, float(frame["time"]))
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
            if frame.get("time") is not None:
                sightings = cluster.setdefault("sightings", [])
                if not sightings or sightings[-1][0] != float(frame["time"]):
                    sightings.append([float(frame["time"]), [round(float(v), 1) for v in proposal["bbox"]]])
                del sightings[:-50]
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
            self._fate(proposal, "novel: surfaced" if final_cluster.get("status") == "asked" else "novel: cluster not surfaced yet",
                       kept=True, cluster_id=final_cluster.get("id"), similarity=proposal["max_similarity"],
                       sightings=len(final_cluster.get("sightings", [])) or len(final_cluster.get("frame_indices", [])))
        if self.config.get("defer_commits") and self.persist:
            self.inference.connection.commit()
        lap("novelty: persist + clusters (DB)")
        self.state["previous"] = track_frame
        self._save_state()
        lap("save cluster state")
        surfaced = [c for c in self.state["clusters"] if c.get("status") == "asked"]
        pending = [c for c in self.state["clusters"] if c.get("status") == "pending"]
        return {"proposals": proposals, "novel": novel, "suggestions": suggestions,
                "clusters": self.state["clusters"],
                "proposal_counts": proposal_counts, "containment_removed": containment_removed,
                "removed_by_containment": removed_by_containment, "dropped": dropped, "fates": self.last_fates,
                "skip_reason": None, "known_count": known_count,
                "surfaced_count": len(surfaced), "pending_count": len(pending)}
