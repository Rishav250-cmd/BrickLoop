"""Live camera worker: run the deployed model on a camera/video/folder and publish the latest frame.

Runs in its own process (Streamlit re-runs the dashboard script on every click, which would restart
or freeze a camera loop). The dashboard only reads what this writes:

    <out>/latest/frame.jpg        annotated frame (written atomically)
    <out>/latest/detections.json  detections of that frame
    <out>/latest/status.json      fps, model, source, time, frame count
    <out>/raw/<session>/          every Nth raw frame, only with --record N
    <out>/stop.flag               create it to stop the worker

    python -m core.camera_worker --source 0                      # Mac camera
    python -m core.camera_worker --source data/annotations/ezyZip-2 --loop
    python -m core.camera_worker --source http://<phone-ip>:8080/video

Every ~0.7 s a sharp key frame is analysed in a background thread (novelty proposals, suggestions,
suppression of "Not a part" model detections) and stored in the DB as frame.source='camera'
(video "camera-<session>", image in <out>/frames/<session>/). The dashboard's "Live camera" tab answers
through core/live.py; the worker reloads prototypes and suppressions so the next frames show the fix.
"""

from __future__ import annotations

import time

_T_MODULE = time.time()                 # camera_worker module starts importing (interpreter is up)

import argparse
import json
import math
import os
import signal
import sys
import threading
import traceback
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from core.colors import color_for
from core.config import PROJECT_ROOT, load_config
from core.profiling import NULL as NULL_PROFILER
from core.profiling import Profiler, process_start_time

_T_IMPORTED = time.time()               # cv2, numpy, core.config imported

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
CAMERA_HELP = (
    "Could not open camera {src}.\n"
    "On macOS the app that runs Python needs camera permission:\n"
    "  System Settings > Privacy & Security > Camera > enable Terminal (or Visual Studio Code / iTerm),\n"
    "  then quit and reopen that app. Also check that no other app (FaceTime, Zoom, Photo Booth) holds the camera,\n"
    "  and try --source 1 if you have more than one camera."
)


# ---------------------------------------------------------------- sources
class Source:
    """Frames from a webcam index, a video file, an image folder, or an RTSP/HTTP URL."""

    def __init__(self, spec: str, loop: bool = False, width: int = 1280, height: int = 720):
        self.spec, self.loop = spec, loop
        self.cap = None
        self.images: list[Path] = []
        self.pos = 0
        path = Path(spec).expanduser()
        if spec.isdigit():
            self.kind = "camera"
            self.cap = cv2.VideoCapture(int(spec), cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY)
            if self.cap.isOpened():
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        elif path.is_dir():
            self.kind = "folder"
            images = [p for p in path.rglob("*") if p.suffix.lower() in IMAGE_EXTS]
            # annotation folders also hold a visualized/ copy: prefer the raw images
            raw = [p for p in images if "visualized" not in p.parts]
            self.images = sorted(raw or images, key=_frame_sort_key)
        elif "://" in spec or path.suffix.lower() in VIDEO_EXTS or path.is_file():
            self.kind = "url" if "://" in spec else "video"
            self.cap = cv2.VideoCapture(spec)
        else:
            self.kind = "missing"

    def opened(self) -> bool:
        if self.kind == "folder":
            return bool(self.images)
        if self.cap is None or not self.cap.isOpened():
            return False
        ok, frame = self.cap.read()  # macOS reports isOpened() before permission is granted
        if not ok or frame is None:
            return False
        self._first = frame
        return True

    def error_message(self) -> str:
        if self.kind == "camera":
            return CAMERA_HELP.format(src=self.spec)
        if self.kind == "folder":
            return f"No images found in folder {self.spec}."
        if self.kind == "url":
            return (f"Could not open stream {self.spec}. Check the phone app is streaming, that the phone and "
                    "Mac are on the same Wi-Fi, and that the URL opens in a browser.")
        return f"Could not open source {self.spec} (not a camera index, folder, video file or URL)."

    def read(self) -> np.ndarray | None:
        if self.kind == "folder":
            if self.pos >= len(self.images):
                if not self.loop:
                    return None
                self.pos = 0
            frame = cv2.imread(str(self.images[self.pos]), cv2.IMREAD_COLOR)
            self.pos += 1
            return frame
        first = getattr(self, "_first", None)
        if first is not None:
            self._first = None
            return first
        ok, frame = self.cap.read()
        if not ok and self.kind == "video" and self.loop:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        return frame if ok else None

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()


def _frame_sort_key(path: Path):
    import re
    match = re.search(r"mov-(\d+)", path.name)
    return (int(match.group(1)) if match else 10**9, path.name)


# ---------------------------------------------------------------- outputs
def atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as stream:
        stream.write(data)
    os.replace(tmp, path)


def atomic_write_json(path: Path, payload) -> None:
    atomic_write_bytes(path, json.dumps(payload, indent=1).encode("utf-8"))


# ---------------------------------------------------------------- model
def resolve_model_path(weights: str | None, config: dict) -> Path:
    value = Path(weights or config.get("current_model") or config["weights"]).expanduser()
    return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()


def load_model(path: Path, device: str, imgsz: int):
    """Load YOLO and warm it up on `device`; fall back to CPU if that device fails."""
    from ultralytics import YOLO

    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    for dev in dict.fromkeys([device, "cpu"]):
        model = YOLO(str(path))
        try:
            model.predict(dummy, imgsz=imgsz, device=dev, verbose=False)
            return model, dev
        except Exception as error:  # noqa: BLE001 - e.g. MPS op not implemented
            print(f"[camera] device {dev} failed ({error}); falling back to cpu", flush=True)
    raise RuntimeError("could not run the model on any device")


def extract(result, names: dict[int, str]) -> list[dict]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.cpu().numpy()
    conf = boxes.conf.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)
    ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(xyxy)
    polygons = result.masks.xy if result.masks is not None else [None] * len(xyxy)
    detections = []
    for i in range(len(xyxy)):
        name = names.get(int(cls[i]), str(cls[i]))
        poly = polygons[i]
        detections.append({
            "track_id": None if ids[i] is None else int(ids[i]),
            "class_id": int(cls[i]),
            "class_name": name,
            "confidence": round(float(conf[i]), 4),
            "bbox": [round(float(v), 1) for v in xyxy[i]],
            "polygon": [] if poly is None else np.round(poly, 1).tolist(),
            "colour": list(color_for(name)),
        })
    return detections


# ---------------------------------------------------------------- drawing
def _free_label_y(placed, x, y, w, h, max_y, tries=8) -> int:
    """Bottom y for a w x h label at x, moved up/down until it does not cover an earlier label."""
    for step in range(tries + 1):
        for cand in ((y,) if step == 0 else (y - step * h, y + step * h)):
            if cand - h < 0 or cand > max_y:
                continue
            if all(x + w <= a or x >= c or cand <= b or cand - h >= d for a, b, c, d in placed):
                return cand
    return y


def _text_color(rgb) -> tuple[int, int, int]:
    return (0, 0, 0) if sum(rgb) > 400 else (255, 255, 255)


def _dashed(img, points: np.ndarray, color, thickness: int, dash: int = 12) -> None:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    for a, b in zip(pts, np.roll(pts, -1, axis=0)):
        length = float(np.hypot(*(b - a)))
        steps = max(1, int(length // dash))
        for k in range(0, steps, 2):
            p = a + (b - a) * (k / steps)
            q = a + (b - a) * (min(k + 1, steps) / steps)
            cv2.line(img, tuple(int(v) for v in p), tuple(int(v) for v in q), color, thickness, cv2.LINE_AA)


def _outline(item: dict) -> np.ndarray:
    if item.get("polygon"):
        return np.asarray(item["polygon"], dtype=np.int32).reshape(-1, 2)
    x1, y1, x2, y2 = (int(v) for v in item["bbox"])
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.int32)


def draw(frame: np.ndarray, detections: list[dict], counts: dict[str, int], fps: float,
         model_name: str, stale: bool, overlays: list[dict] | None = None,
         info: str | None = None, roi_px: list[float] | None = None) -> np.ndarray:
    """Model detections (filled masks + "name 0.93"), plus analysis overlays:
    suggestion = dashed class colour "? name 0.81"; novel = thin white "?"; suppressed = grey (debug only)."""
    out = frame.copy()
    overlay = frame.copy()
    for det in detections:
        if det["polygon"]:
            pts = np.asarray(det["polygon"], dtype=np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(overlay, [pts], tuple(int(c) for c in det["colour"][::-1]))
    cv2.addWeighted(overlay, 0.35, out, 0.65, 0, out)
    scale = max(0.5, frame.shape[1] / 1600)
    thick = max(1, round(scale * 2))
    placed: list[tuple[int, int, int, int]] = []

    def put_label(x1, y1, label, rgb):
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale * 0.6, thick)
        ty = _free_label_y(placed, x1, max(th + base + 4, y1), tw + 6, th + base + 4, frame.shape[0])
        placed.append((x1, ty - th - base - 4, x1 + tw + 6, ty))
        cv2.rectangle(out, (x1, ty - th - base - 4), (x1 + tw + 6, ty), tuple(int(c) for c in rgb[::-1]), -1)
        cv2.putText(out, label, (x1 + 3, ty - base - 2), cv2.FONT_HERSHEY_SIMPLEX, scale * 0.6,
                    _text_color(rgb), thick, cv2.LINE_AA)

    for det in detections:
        rgb = det["colour"]
        cv2.polylines(out, [_outline(det).reshape(-1, 1, 2)], True, tuple(int(c) for c in rgb[::-1]), thick + 1)
        put_label(int(det["bbox"][0]), int(det["bbox"][1]), f"{det['class_name']} {det['confidence']:.2f}", rgb)

    for item in overlays or []:
        x1, y1 = int(item["bbox"][0]), int(item["bbox"][1])
        if item["kind"] == "suggestion":
            rgb = color_for(item["class_name"])
            _dashed(out, _outline(item), tuple(int(c) for c in rgb[::-1]), thick + 1)
            put_label(x1, y1, f"? {item['class_name']} {item['confidence']:.2f}", rgb)
        elif item["kind"] == "novel":
            cv2.polylines(out, [_outline(item).reshape(-1, 1, 2)], True, (255, 255, 255), max(1, thick - 1) + (1 if item.get("surfaced") else 0))
            put_label(x1, y1, "? new part" if item.get("surfaced") else "?", (255, 255, 255))
        elif item["kind"] == "outside":   # model detection outside the work area: greyed, never asked about
            cv2.polylines(out, [_outline(item).reshape(-1, 1, 2)], True, (130, 130, 130), 1, cv2.LINE_AA)
            put_label(x1, y1, f"{item['class_name']} {item['confidence']:.2f}", (130, 130, 130))
        elif item["kind"] == "fate":     # debug: every proposal with the stage that kept / dropped it
            colour = (0, 220, 0) if item.get("kept") else (0, 140, 255) if item["stage"] in FATE_LATE else (0, 0, 230)
            x2, y2 = int(item["bbox"][2]), int(item["bbox"][3])
            cv2.rectangle(out, (x1, y1), (x2, y2), colour, 1, cv2.LINE_AA)
            cv2.putText(out, fate_label(item), (x1 + 2, max(10, y2 - 3)), cv2.FONT_HERSHEY_SIMPLEX, scale * 0.38,
                        colour, 1, cv2.LINE_AA)
        elif item["kind"] == "suppressed":
            _dashed(out, _outline(item), (150, 150, 150), 1, dash=6)
            put_label(x1, y1, f"hidden {item['class_name']} {item['confidence']:.2f}", (150, 150, 150))

    if roi_px is not None:
        x1, y1, x2, y2 = (int(v) for v in roi_px)
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 255, 0), max(1, thick - 1), cv2.LINE_AA)
        cv2.putText(out, "work area", (x1 + 4, y2 - 6), cv2.FONT_HERSHEY_SIMPLEX, scale * 0.5, (255, 255, 0), 1, cv2.LINE_AA)

    # legend: counts per class
    header = f"model {model_name}  {fps:4.1f} fps" + ("  (tracking)" if stale else "")
    lines = [(header, (255, 255, 255))] + ([(info, (255, 255, 255))] if info else [])
    n_header = len(lines)
    lines += [(f"{name}: {n}", color_for(name)) for name, n in sorted(counts.items())]
    line_h = int(26 * scale)
    width = int(max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale * 0.55, thick)[0][0] for t, _ in lines)
                + 34 * scale)
    pad = int(8 * scale)
    box = out[pad:pad + line_h * len(lines) + pad, pad:pad + width]
    box[:] = (box * 0.35).astype(np.uint8)
    for i, (text, rgb) in enumerate(lines):
        y = pad + line_h * (i + 1)
        x = pad + int(8 * scale)
        if i >= n_header:
            cv2.rectangle(out, (x, y - int(14 * scale)), (x + int(14 * scale), y), tuple(int(c) for c in rgb[::-1]), -1)
            cv2.rectangle(out, (x, y - int(14 * scale)), (x + int(14 * scale), y), (255, 255, 255), 1)
            x += int(22 * scale)
        cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale * 0.55, (255, 255, 255), thick, cv2.LINE_AA)
    return out


FATE_LATE = {"not a part", "background", "known (novelty threshold)", "novel: cluster not surfaced yet", "known part"}


def fate_label(fate: dict) -> str:
    """Short label of a proposal fate for the debug overlay, e.g. "not a part d.91 h.75"."""
    detail = fate.get("detail") or {}
    parts = [fate["stage"].replace("novel: cluster not surfaced yet", "novel: pending")]
    for key, short in (("dino", "d"), ("hsv", "h"), ("similarity", "s"), ("own_class_sim", "own"), ("area", "a"),
                       ("inside", "in")):
        value = detail.get(key)
        if isinstance(value, (int, float)):
            parts.append(f"{short}{value:.0f}" if key == "area" else f"{short}{value:.2f}")
    return " ".join(parts)


# ---------------------------------------------------------------- loop
def auto_detect_every(t_detect: float, t_other: float, target_fps: float, max_n: int = 15) -> int:
    """Smallest N so that N frames (1 detection + N frame overheads) take <= N / target_fps seconds."""
    for n in range(1, max_n + 1):
        if n / (t_detect + n * t_other) >= target_fps:
            return n
    return max_n


class Stopper:
    def __init__(self):
        self.stop = False
        signal.signal(signal.SIGTERM, self._handle)

    def _handle(self, *_):
        self.stop = True


# ---------------------------------------------------------------- key-frame analysis (novelty)
class Analyzer:
    """Key-frame analysis off the display loop: save frame, persist detections + embeddings, hide suppressed
    model detections, run the replay novelty pipeline (FastSAM + blobs -> filters -> suggestions -> novelty
    -> clusters) and publish the result for drawing and for the dashboard's "Freeze frame"."""

    def __init__(self, inference, config: dict, session: str, out: Path, display_conf: float,
                 source_key: str = "0", roi: list[float] | None = None, profiler: Profiler | None = None,
                 out_logs: Path | None = None):
        self.prof = prof = profiler or NULL_PROFILER
        from core.live import (BackgroundStore, ProposalGate, background_dir, camera_video, load_suppression,
                               suppression_version)
        from core.novelty import NoveltyDetector
        from core.prototypes import PrototypeMemory

        self.config = dict(config)
        self.config["proposal_sources"] = list(config.get("live_proposal_sources", ["fastsam", "blobs"]))
        # replay's shape gate (aspect >= 1.1) was tuned for elongated pins/beams; round parts (gears) are ~1.0
        self.config["proposal_min_aspect"] = float(config.get("live_proposal_min_aspect", 1.0))
        self.config["proposal_max_aspect"] = 1e9   # long proposals are judged by the live shape filter instead
        self.config.update(live_novelty_config(config))
        inference.config = self.config            # NoveltyDetector reads its config from the inference object
        self.inference = inference
        self.connection = inference.connection
        self.session, self.video = session, camera_video(session)
        self.display_conf = display_conf
        self.suppress_threshold = float(config.get("live_hide_similarity", 0.88))
        self.suppress_min_hsv = float(config.get("live_suppress_min_hsv", config.get("live_ignore_min_hsv", 0.70)))
        self.log_path = (out_logs or out / "logs") / "suppressions.jsonl"
        self.frames_dir = out / "frames" / session
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.latest = out / "latest"
        self.proto_path = Path(config["prototypes_dir"]) / "prototypes.npz"
        self._proto_mtime = self.proto_path.stat().st_mtime if self.proto_path.exists() else None
        with prof.timer("startup", "prototypes + FAISS load"):
            prototypes = PrototypeMemory.load(config["prototypes_dir"]) if self.proto_path.exists() else PrototypeMemory()
        with prof.timer("startup", "novelty detector (cluster state)"):
            self.detector = NoveltyDetector(inference, prototypes=prototypes, video=self.video,
                                            state_dir=config["cache_dir"], persist=True)
        self.source_key = source_key
        t_bg = time.perf_counter()
        self.background = BackgroundStore(background_dir(out, source_key))
        self.background_frames = background_dir(out, source_key) / "frames"
        self.gate = ProposalGate(
            roi=roi, background=self.background, prototypes_fn=lambda: self.detector.prototypes,
            min_side=float(config.get("live_min_side", 12)), max_aspect=float(config.get("live_max_aspect", 8)),
            min_solidity=float(config.get("live_min_solidity", 0.5)),
            roi_fraction=float(config.get("live_roi_min_inside", 0.7)),
            background_similarity=float(config.get("live_background_similarity", 0.65)),
            long_match=float(config["suggest_threshold"]),
            background_min_dino=_opt_float(config.get("live_background_min_dino", 0.60)),
            background_min_hsv=_opt_float(config.get("live_background_min_hsv", 0.70)),
            grey_min_dino=float(config.get("live_grey_min_dino", 0.85)))
        self.detector.proposal_gate = self.gate
        self.max_area_frac = float(config.get("live_max_area_frac", 0.25))
        self.update_area_limit()
        self.learning_remaining = 0
        self.learned = {"features": 0, "detections": 0}
        self.bg_suppressed = self.connection.execute(
            "SELECT COUNT(*) FROM suppression WHERE active=1 AND reason='background' AND source_key=?",
            (source_key,)).fetchone()[0]
        self._load_suppression, self._suppression_version = load_suppression, suppression_version
        self._supp_version = suppression_version(self.connection)
        self.suppression = load_suppression(self.connection, source_key)
        self._supp_hsv_cache: dict[int, np.ndarray | None] = {}
        self.suppression_hsv = self._load_suppression_hsv()
        prof.add("startup", "background store + suppression list", 1000 * (time.perf_counter() - t_bg))
        self.suppressed_tracks: set = set()
        self._track_vectors: dict = {}
        self.track_ttl = float(config.get("live_track_embed_ttl", 5.0))
        self.class_ids = {row["name"]: int(row["id"]) for row in self.connection.execute("SELECT id, name FROM part_class")}
        self.result: dict | None = None
        self.stats = {"analyses": 0, "skipped_blur": 0, "skipped_known_drop": 0, "errors": 0,
                      "last_ms": 0.0, "avg_ms": 0.0, "last_error": None,
                      "dropped_last": {}, "dropped_total": {}}
        self.surface_queue: list[int] = []   # belt stops: clusters to ask about now (drained in process())
        self._job = None
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._busy = False
        self._thread: threading.Thread | None = None
        self._stop = False

    # -- threading
    def start(self):
        self._thread = threading.Thread(target=self._loop, name="analyzer", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop = True
        self._wake.set()
        if self._thread:
            self._thread.join(timeout=10)

    @property
    def busy(self) -> bool:
        return self._busy or self._job is not None

    def submit(self, job: dict) -> None:
        with self._lock:
            self._job = job
        self._wake.set()

    def _loop(self):
        while not self._stop:
            self._wake.wait(0.5)
            self._wake.clear()
            with self._lock:
                job, self._job = self._job, None
            if job is None:
                continue
            self._busy = True
            try:
                self.process(job)
            except Exception as error:  # noqa: BLE001 - keep the camera running
                import traceback
                traceback.print_exc()
                self.stats["errors"] += 1
                self.stats["last_error"] = f"{type(error).__name__}: {error}"
                self.prof.count(f"key frame errors: {type(error).__name__}: {str(error)[:60]}")
            finally:
                self._busy = False

    # -- state sync with the dashboard
    def refresh(self) -> None:
        from core.prototypes import PrototypeMemory

        mtime = self.proto_path.stat().st_mtime if self.proto_path.exists() else None
        if mtime != self._proto_mtime:
            try:
                self.detector.prototypes = PrototypeMemory.load(self.config["prototypes_dir"])
                self._proto_mtime = mtime
            except (OSError, ValueError, KeyError):
                pass  # half-written by another process; next key frame retries
        self.background.reload()
        version = self._suppression_version(self.connection)
        if version != self._supp_version:
            self.suppression = self._load_suppression(self.connection, self.source_key)
            self.suppression_hsv = self._load_suppression_hsv()
            self.bg_suppressed = self.connection.execute(
                "SELECT COUNT(*) FROM suppression WHERE active=1 AND reason='background' AND source_key=?",
                (self.source_key,)).fetchone()[0]
            self._supp_version = version
        clusters = [c for c in self.detector.state.get("clusters", []) if isinstance(c.get("id"), int) and c["id"] > 0]
        if clusters:
            marks = ",".join("?" for _ in clusters)
            status = {int(r["id"]): r["status"] for r in self.connection.execute(
                f"SELECT id, status FROM novel_cluster WHERE id IN ({marks})", [c["id"] for c in clusters])}
            for cluster in clusters:
                if status.get(cluster["id"]) in {"labelled", "ignored"}:
                    cluster["status"] = status[cluster["id"]]
        self.class_ids = {row["name"]: int(row["id"]) for row in self.connection.execute("SELECT id, name FROM part_class")}

    def update_area_limit(self) -> None:
        """Largest proposal: live_max_area_frac (25%) of the work area, of the frame without one."""
        frac = self.max_area_frac

        def limit(shape):
            height, width = int(shape[0]), int(shape[1])
            roi = self.gate.roi
            if roi:
                return frac * max(1.0, (roi[2] - roi[0]) * width) * max(1.0, (roi[3] - roi[1]) * height)
            return frac * width * height
        self.detector.max_proposal_area_fn = limit

    def _load_suppression_hsv(self) -> list:
        """Colour histogram of each active suppression row (same order as load_suppression), from the frame the
        "Not a part" answer was given on; None where that frame is gone (background rows: DINOv2 only)."""
        from core.novelty import NoveltyDetector

        rows = self.connection.execute(
            """SELECT s.id, s.bbox, d.polygon, COALESCE(f1.image_path, f2.image_path) AS image_path
               FROM suppression s LEFT JOIN detection d ON d.id = s.detection_id
               LEFT JOIN frame f1 ON f1.id = s.frame_id LEFT JOIN frame f2 ON f2.id = d.frame_id
               WHERE s.active=1 AND (s.reason='user' OR s.source_key IS ?) ORDER BY s.id""",
            (self.source_key,)).fetchall()
        out = []
        for row in rows:
            sid = int(row["id"])
            if sid not in self._supp_hsv_cache:
                hist = None
                image = cv2.imread(row["image_path"]) if row["image_path"] and row["bbox"] else None
                if image is not None:
                    item = {"bbox": json.loads(row["bbox"]),
                            "polygon": json.loads(row["polygon"]) if row["polygon"] else None}
                    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    hist = NoveltyDetector._combined_feature(rgb, item, np.ones(384, np.float32))[384:]
                    hist = hist / max(float(np.linalg.norm(hist)), 1e-12)
                self._supp_hsv_cache[sid] = hist
            out.append(self._supp_hsv_cache[sid])
        return out

    def _suppressed(self, rgb: np.ndarray, detections: list[dict], vectors: np.ndarray) -> list[dict | None]:
        """Per detection: the matching suppression row ({dino, hsv, row}) or None. Hidden only if DINOv2 >=
        live_suppress_similarity (0.88) AND the colour histogram >= live_suppress_min_hsv where known."""
        from core.novelty import NoveltyDetector

        out: list[dict | None] = [None] * len(detections)
        if not len(vectors) or not len(self.suppression):
            return out
        unit = np.asarray(vectors, dtype=np.float32)
        unit = unit / np.maximum(np.linalg.norm(unit, axis=1, keepdims=True), 1e-12)
        sims = unit @ self.suppression.T
        for i, det in enumerate(detections):
            candidates = np.flatnonzero(sims[i] >= self.suppress_threshold)
            if not len(candidates):
                continue
            hist = None
            for j in candidates[np.argsort(-sims[i][candidates])]:
                ref = self.suppression_hsv[j] if j < len(self.suppression_hsv) else None
                hsv = None
                if ref is not None:
                    if hist is None:
                        hist = NoveltyDetector._combined_feature(rgb, det, np.ones(384, np.float32))[384:]
                        hist = hist / max(float(np.linalg.norm(hist)), 1e-12)
                    hsv = float(np.dot(hist, ref))
                    grey = _grey(hist) >= 0.8 and _grey(ref) >= 0.8    # hue is noise on grey/black/white
                    if hsv < self.suppress_min_hsv and not grey:
                        continue
                out[i] = {"dino": round(float(sims[i][j]), 3), "hsv": None if hsv is None else round(hsv, 3),
                          "row": int(j)}
                break
        return out

    def _log(self, entries: list[dict]) -> None:
        if not entries:
            return
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a") as stream:
                for entry in entries:
                    stream.write(json.dumps(entry) + "\n")
        except OSError:
            pass

    def _embed_tracks(self, rgb: np.ndarray, detections: list[dict]) -> np.ndarray:
        """DINOv2 embeddings of model detections, cached per ByteTrack id (DINOv2 is the costly step:
        ~160 ms for 22 crops on MPS). A track is re-embedded after track_embed_ttl seconds."""
        now = time.time()
        todo = [i for i, d in enumerate(detections)
                if d["track_id"] is None or now - self._track_vectors.get(d["track_id"], (None, -1e9))[1] > self.track_ttl]
        vectors = np.zeros((len(detections), 384), dtype=np.float32)
        if todo:
            fresh = self.inference.embedder.embed_crops(rgb, [detections[i]["bbox"] for i in todo],
                                                        [detections[i]["polygon"] or None for i in todo])
            for i, vector in zip(todo, fresh):
                vectors[i] = vector
                if detections[i]["track_id"] is not None:
                    self._track_vectors[detections[i]["track_id"]] = (vector, now)
        for i, d in enumerate(detections):
            if i not in todo:
                vectors[i] = self._track_vectors[d["track_id"]][0]
        self.stats["embedded_last"] = len(todo)
        if len(self._track_vectors) > 500:  # forget tracks not seen for a while
            self._track_vectors = {k: v for k, v in self._track_vectors.items() if now - v[1] < 30}
        return vectors

    def swap_model(self, model, weights_path: Path) -> None:
        """Hot model swap (deploy/rollback): applied in the analysis thread before its next key frame."""
        self._pending_model = (model, Path(weights_path))

    def _apply_model_swap(self) -> None:
        pending = getattr(self, "_pending_model", None)
        if pending is None:
            return
        self._pending_model = None
        from core.live import ensure_model_classes

        model, weights = pending
        inference = self.inference
        inference.model, inference.weights_path, inference.names = model, str(weights), model.names
        row = self.connection.execute("SELECT id FROM model_version WHERE weights_path=? ORDER BY id DESC LIMIT 1",
                                      (str(weights),)).fetchone()
        if row is None:
            cursor = self.connection.execute(
                "INSERT INTO model_version(parent_id, weights_path, metrics_json, gate_result) VALUES (NULL, ?, ?, 'not-evaluated')",
                (str(weights), json.dumps({"version": weights.stem})))
            self.connection.commit()
            inference.model_version_id = int(cursor.lastrowid)
        else:
            inference.model_version_id = int(row["id"])
        ensure_model_classes(self.connection, model.names.values())
        self.class_ids = {r["name"]: int(r["id"]) for r in self.connection.execute("SELECT id, name FROM part_class")}
        self._track_vectors, self.suppressed_tracks = {}, set()   # new model -> new ByteTrack ids

    def force_surface(self, cluster_id: int) -> None:
        """Belt stop on a cluster that has not surfaced yet: ask about it now ("New part found"). Sticky until
        the user answers; a labelled / ignored answer is never overwritten (core/novelty.py)."""
        for cluster in self.detector.state.get("clusters", []):
            if cluster.get("id") == int(cluster_id) and cluster.get("status") not in ("labelled", "ignored"):
                cluster["forced_asked"] = True
                cluster["status"] = "asked"
                self.detector._upsert_cluster(cluster)
                self.connection.commit()
                self.detector._save_state(force=True)

    def start_learning(self, keyframes: int) -> None:
        self.learned = {"features": 0, "detections": 0}
        self._learned_vectors: list[np.ndarray] = []
        self.learning_remaining = int(keyframes)

    def _learn(self, job: dict) -> dict:
        """Learn background: every proposal on the (empty) scene inside the work area -> background store,
        every model detection -> background suppression list of this source."""
        from core.live import add_background_suppression, in_roi, roi_pixels
        from core.novelty import NoveltyDetector

        t0 = time.perf_counter()
        self.refresh()
        image = job["image"]
        height, width = image.shape[:2]
        roi_px = roi_pixels(self.gate.roi, width, height)
        self.background_frames.mkdir(parents=True, exist_ok=True)
        path = self.background_frames / f"{self.session}_{job['frame_idx']:06d}.jpg"
        cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        path.with_suffix(".json").write_text(json.dumps({"roi": self.gate.roi, "session": self.session}))
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        self.detector._known_for_proposals = []
        proposals = self.detector._propose({"frame_idx": f"bg_{self.session}_{job['frame_idx']}",
                                            "image_path": str(path)}, rgb)
        proposals = [p for p in proposals if in_roi(p["bbox"], roi_px, self.gate.roi_fraction)]
        new = []
        if proposals:
            vectors = self.inference.embedder.embed_crops(rgb, [p["bbox"] for p in proposals],
                                                          [p.get("polygon") for p in proposals])
            for proposal, vector in zip(proposals, vectors):
                feature = NoveltyDetector._combined_feature(rgb, proposal, vector)
                if all(float(np.dot(feature, old)) < 0.97 for old in new) and \
                        self.background.max_similarity(feature) < 0.97:   # skip near-duplicates
                    new.append(feature)
        if new:
            self.background.add(np.stack(new))
            self.background.save()
        detections = [d for d in job["detections"] if d["confidence"] >= self.display_conf
                      and (roi_px is None or in_roi(d["bbox"], roi_px, 0.5))]
        n_det = 0
        if detections:
            vectors = self.inference.embedder.embed_crops(rgb, [d["bbox"] for d in detections],
                                                          [d["polygon"] or None for d in detections])
            keep = [i for i, v in enumerate(vectors)
                    if all(float(np.dot(v, old)) < 0.95 for old in self._learned_vectors)]
            for i in keep:
                self._learned_vectors.append(vectors[i])
            n_det = add_background_suppression(self.connection, self.source_key, [vectors[i] for i in keep],
                                               [self.class_ids.get(detections[i]["class_name"]) for i in keep],
                                               [detections[i]["bbox"] for i in keep])
        self.learned["features"] += len(new)
        self.learned["detections"] += n_det
        self.learning_remaining -= 1
        self.stats["last_ms"] = round(1000 * (time.perf_counter() - t0), 1)
        if self.learning_remaining == 0:
            print(f"[camera] learned background: {self.learned['features']} object features, "
                  f"{self.learned['detections']} model detections suppressed (store {len(self.background)})", flush=True)
        return {"learning": True, **self.learned}

    # -- one key frame
    def process(self, job: dict) -> dict:
        from core.live import centre_inside, roi_pixels

        self._apply_model_swap()
        while self.surface_queue:
            self.force_surface(self.surface_queue.pop(0))
        if self.learning_remaining > 0:
            return self._learn(job)
        t0 = time.perf_counter()
        prof = self.prof
        prof.add("keyframe", "queue wait (submit -> start)", 1000 * (time.time() - job["time"]))
        with prof.timer("keyframe", "refresh (prototypes, suppression, clusters)"):
            self.refresh()
        frame_idx, image, blur = job["frame_idx"], job["image"], job["blur"]
        path = self.frames_dir / f"{frame_idx:06d}.jpg"
        with prof.timer("keyframe", "save frame jpg"):
            cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        con = self.connection
        t_db = time.perf_counter()
        con.execute("""INSERT OR IGNORE INTO frame(video, frame_idx, image_path, blur_score, source, session, captured_at, roi)
                       VALUES (?, ?, ?, ?, 'camera', ?, ?, ?)""",
                    (self.video, frame_idx, str(path), blur, self.session,
                     datetime.fromtimestamp(job["time"]).isoformat(timespec="milliseconds"),
                     json.dumps(self.gate.roi) if self.gate.roi else None))  # work area -> dataset crop
        frame_id = int(con.execute("SELECT id FROM frame WHERE video=? AND frame_idx=?",
                                   (self.video, frame_idx)).fetchone()["id"])
        prof.add("keyframe", "DB insert frame (incl. lock wait)", 1000 * (time.perf_counter() - t_db))
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        detections = job["detections"]
        roi_px = roi_pixels(self.gate.roi, image.shape[1], image.shape[0])
        # model detections outside the work area are never stored or asked about
        shown = [d for d in detections if d["confidence"] >= self.display_conf
                 and (roi_px is None or centre_inside(d["bbox"], roi_px))]
        t_emb = time.perf_counter()
        vectors = self._embed_tracks(rgb, shown)
        prof.add("keyframe", "embed model detections (DINOv2)", 1000 * (time.perf_counter() - t_emb))
        prof.add("keyframe", "  model detections embedded (count)", self.stats.get("embedded_last", 0))
        self.stats["embed_ms"] = round(1000 * (time.perf_counter() - t0), 1)
        t_db = time.perf_counter()
        matches = self._suppressed(rgb, shown, vectors)
        hidden = [m is not None for m in matches]
        objects = []
        for i, (det, vector, is_hidden) in enumerate(zip(shown, vectors, hidden)):
            cursor = con.execute(
                """INSERT INTO detection(frame_id, track_id, class_id, confidence, bbox, polygon, embedding_idx,
                   model_version, source) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'model')""",
                (frame_id, None if det["track_id"] is None else str(det["track_id"]), self.class_ids.get(det["class_name"]),
                 det["confidence"], json.dumps(det["bbox"]), json.dumps(det["polygon"] or None), i,
                 self.inference.model_version_id))
            vec = np.asarray(vector, dtype=np.float32)
            con.execute("INSERT OR REPLACE INTO detection_embedding(detection_id, dimension, vector) VALUES (?, ?, ?)",
                        (cursor.lastrowid, vec.size, vec.tobytes()))
            objects.append({"kind": "model", "detection_id": int(cursor.lastrowid), "class_name": det["class_name"],
                            "class_id": self.class_ids.get(det["class_name"]), "confidence": det["confidence"],
                            "bbox": det["bbox"], "polygon": det["polygon"], "track_id": det["track_id"],
                            "suppressed": bool(is_hidden)})
        con.commit()
        prof.add("keyframe", "DB insert detections + embeddings", 1000 * (time.perf_counter() - t_db))
        # tracks hidden until they disappear; re-checked on every key frame
        seen = {d["track_id"] for d in shown if d["track_id"] is not None}
        newly = {d["track_id"] for d, h in zip(shown, hidden) if h and d["track_id"] is not None}
        self.suppressed_tracks = (self.suppressed_tracks - seen) | newly

        embedded = {id(d): v for d, v in zip(shown, vectors)}   # containment exception compares to prototypes
        known = [{"class_id": self.class_ids.get(d["class_name"]), "confidence": d["confidence"], "bbox": d["bbox"],
                  "polygon": d["polygon"] or None, "track_id": None if d["track_id"] is None else str(d["track_id"]),
                  "embedding": embedded.get(id(d))}
                 for d in detections]
        t_nov = time.perf_counter()
        novelty = self.detector.process_frame({"frame_idx": frame_idx, "image_path": str(path), "blur_score": blur,
                                               "time": job.get("scene_time", job["time"])}, known)
        fates = novelty.get("fates") or []
        stamp = {"time": round(job["time"], 3), "session": self.session, "frame_idx": frame_idx}
        self._log([{**stamp, "kind": "model detection", "class_name": d["class_name"], "track_id": d["track_id"],
                    "bbox": d["bbox"], **m} for d, m in zip(shown, matches) if m is not None]
                  + [{**stamp, "kind": "proposal", "stage": f["stage"], "bbox": f["bbox"], **f.get("detail", {})}
                     for f in fates if f["stage"] in ("not a part", "background")])
        novelty_ms = 1000 * (time.perf_counter() - t_nov)
        prof.add("keyframe", "novelty total", novelty_ms)
        for stage, ms in getattr(self.detector, "last_timings", {}).items():
            if stage == "fastsam load":
                prof.info["fastsam_load_s"] = round(ms / 1000, 2)
                prof.mark("FastSAM loaded (lazily, inside the first key frame)", once=True)
            elif stage == "proposals embedded":
                prof.add("keyframe", "  proposals embedded (count)", ms)
            else:
                prof.add("keyframe", f"  novelty: {stage}", ms)
        if novelty.get("skip_reason") == "known_drop":
            self.stats["skipped_known_drop"] += 1
        dropped = dict(novelty.get("dropped") or {})
        if novelty.get("containment_removed"):
            dropped["known part"] = int(novelty["containment_removed"])
        self.stats["dropped_last"] = dropped
        for key, value in dropped.items():
            self.stats["dropped_total"][key] = self.stats["dropped_total"].get(key, 0) + value
        names = {v: k for k, v in self.class_ids.items()}
        for sug in novelty.get("suggestions", []):
            objects.append({"kind": "suggestion", "detection_id": sug.get("detection_id"), "class_id": sug["class_id"],
                            "class_name": sug.get("class_name") or names.get(sug["class_id"], "?"),
                            "confidence": round(float(sug["similarity"]), 3), "bbox": _round(sug["bbox"]),
                            "polygon": _round_poly(sug.get("polygon"))})
        features = []     # belt supervisor: combined DINOv2+HSV feature per novel object (not in keyframe.json)
        for prop in novelty.get("novel", []):
            feature = prop.get("cluster_embedding")
            objects.append({"kind": "novel", "detection_id": prop.get("detection_id"), "class_id": None,
                            "class_name": None, "cluster_id": prop.get("cluster_id"), "surfaced": bool(prop.get("surfaced")),
                            "confidence": round(float(prop.get("max_similarity", 0)), 3), "bbox": _round(prop["bbox"]),
                            "polygon": _round_poly(prop.get("polygon")), "track_id": prop.get("track_id"),
                            "feature_idx": None if feature is None else len(features)})
            if feature is not None:
                features.append(np.round(np.asarray(feature, dtype=np.float32), 4).tolist())
        # below the display confidence (ByteTrack sees them): belt.stop_on_low_confidence
        low_confidence = [{"class_name": d["class_name"], "confidence": d["confidence"], "bbox": d["bbox"],
                           "track_id": d["track_id"]} for d in detections
                          if d["confidence"] < self.display_conf and (roi_px is None or centre_inside(d["bbox"], roi_px))]
        clusters = novelty.get("clusters", [])
        surfaced = [int(c["id"]) for c in clusters if c.get("status") == "asked" and isinstance(c.get("id"), int)]
        elapsed = 1000 * (time.perf_counter() - t0)
        n = self.stats["analyses"] = self.stats["analyses"] + 1
        self.stats["last_ms"] = round(elapsed, 1)
        self.stats["novelty_ms"] = round(novelty_ms, 1)
        self.stats["avg_ms"] = round(self.stats["avg_ms"] + (elapsed - self.stats["avg_ms"]) / n, 1)
        result = {"frame_idx": frame_idx, "frame_id": frame_id, "time": time.time(), "objects": objects,
                  "surfaced_clusters": surfaced, "pending_clusters": sum(c.get("status") == "pending" for c in clusters),
                  "skip_reason": novelty.get("skip_reason"), "analysis_ms": round(elapsed, 1), "dropped": dropped,
                  "proposal_counts": novelty.get("proposal_counts", {}), "fates": fates,
                  "blur_threshold": job.get("blur_threshold"), "reason": job.get("reason"),
                  "frame_time": float(job.get("scene_time", job["time"])), "captured_at": float(job["time"]),
                  "image_path": str(path), "video": self.video, "width": int(image.shape[1]),
                  "height": int(image.shape[0]), "model_version_id": self.inference.model_version_id,
                  "features": features, "low_confidence": low_confidence}
        self.result = result
        prof.add("keyframe", "total", elapsed)
        prof.mark("first key frame analysed", once=True)
        prof.count("key frames analysed")
        atomic_write_json(self.latest / "keyframe.json", {
            **{k: v for k, v in result.items() if k not in ("features", "low_confidence")}, "video": self.video, "session": self.session, "image_path": str(path),
            "width": int(image.shape[1]), "height": int(image.shape[0]), "blur_score": blur})
        return result


def live_novelty_config(config: dict) -> dict:
    """NoveltyDetector settings for the live camera (opt-in keys; replay keeps its behaviour)."""
    from core.belt_supervisor import belt_config

    belt = belt_config(config)
    extra = {"novelty_drop_ratio": float(belt["novelty_drop_ratio"])} if belt["enabled"] else {}
    return {**extra,
        "proposal_cache": False,                # every key frame is new: no npz per frame
        "defer_commits": True,                  # one DB commit per key frame
        "state_save_interval_s": float(config.get("live_state_save_interval_s", 2.0)),
        "blur_threshold": 1e9,                  # the worker's AutoBlur gate already chose a sharp frame
        "ignore_min_dino": _opt_float(config.get("live_ignore_min_dino", 0.88)),
        "ignore_min_hsv": float(config.get("live_ignore_min_hsv", 0.70)),
        "grey_min_dino": float(config.get("live_grey_min_dino", 0.85)),
        "containment_check": True,
        "containment_min_class_sim": float(config.get("live_containment_min_class_sim", 0.75)),
        "surface_window_s": float(config.get("live_surface_window_s", 4.0)),
        "surface_sightings": int(config.get("live_surface_sightings", 3)),
        "surface_coherence": float(config.get("live_surface_coherence", 0.7)),
    }


def _grey(hist: np.ndarray) -> float:
    """Unsaturated share of a 128-bin H x S histogram (see core.novelty.grey_share)."""
    h = np.abs(np.asarray(hist, dtype=np.float32)).reshape(16, 8)
    return float(h[:, :2].sum() / max(float(h.sum()), 1e-12))


def _opt_float(value):
    return None if value in (None, "", "off") else float(value)


def _round(values):
    return [round(float(v), 1) for v in values]


def _round_poly(polygon):
    return None if polygon is None else np.round(np.asarray(polygon, dtype=float), 1).tolist()


def overlays_from(result: dict | None, suppressed_tracks: set, debug: bool, max_age: float = 3.0) -> list[dict]:
    if not result or time.time() - result["time"] > max_age:
        return []
    return [o for o in result["objects"] if o["kind"] in {"suggestion", "novel"}]


# ---------------------------------------------------------------- belt
def make_belt_runtime(config: dict, out: Path, session: str, model_name: str):
    """BeltRuntime (core/belt_supervisor.py) when config belt.enabled (or --belt), else None."""
    from core.belt_supervisor import BeltRuntime, belt_config

    if not belt_config(config)["enabled"]:
        return None
    return BeltRuntime(config, out, session, model_name=model_name, log=lambda m: print(m, flush=True))


def belt_blur_gate(config: dict):
    """Blur gate while the belt runs: median blur of key-frame candidates WHILE RUNNING + belt.blur_margin, so
    the threshold follows the motion blur at the current belt speed (the static gate would skip moving parts)."""
    from core.belt_supervisor import belt_config
    from core.live_pipeline import AutoBlur

    return AutoBlur(margin=float(belt_config(config)["blur_margin"]), floor=float(config.get("live_blur_floor", 0.30)),
                    ceiling=float(config.get("live_blur_ceiling", 0.9)))


# ---------------------------------------------------------------- loop
def _timed_imports(prof: Profiler) -> None:
    """--profile: import the heavy libraries one by one so the startup timeline shows each."""
    import importlib

    for name in ("torch", "ultralytics", "transformers", "faiss", "core.infer", "core.novelty", "core.live"):
        t = time.perf_counter()
        try:
            importlib.import_module(name)
        except ImportError:
            continue
        prof.add("startup", f"import {name}", 1000 * (time.perf_counter() - t))
        prof.mark(f"import {name}")


def run(args, config: dict) -> int:
    prof = Profiler(enabled=bool(getattr(args, "profile", False)), t0=process_start_time())
    spec = str(args.source)
    pipeline = args.pipeline
    if pipeline == "auto":     # cameras / streams: threaded; files and folders (tests): one sequential loop
        pipeline = "threaded" if spec.isdigit() or "://" in spec else "sequential"
    if prof.enabled:
        prof.marks += [("python interpreter up (camera_worker import starts)", _T_MODULE - prof.t0),
                       ("import cv2, numpy, core.config", _T_IMPORTED - prof.t0)]
        prof.mark("run() entered")
        if pipeline == "sequential":
            _timed_imports(prof)

    out = Path(args.out).expanduser()
    out = out if out.is_absolute() else PROJECT_ROOT / out
    latest = out / "latest"
    latest.mkdir(parents=True, exist_ok=True)
    stop_flag = out / "stop.flag"
    stop_flag.unlink(missing_ok=True)  # a stale flag from the last run must not stop this one
    control_path = out / "control.json"

    if args.device:
        config["device"] = args.device
    if getattr(args, "belt", None):
        belt = dict(config.get("belt") or {})
        belt.update({"enabled": False} if args.belt == "off" else
                    {"enabled": True, "port": "" if args.belt == "auto" else args.belt})
        config["belt"] = belt
    if getattr(args, "belt_stop_on", None):
        config["belt"] = {**(config.get("belt") or {}), "stop_on": args.belt_stop_on}
    if pipeline == "sequential":
        from core.config import _available_device
        config["device"] = _available_device(config.get("device", "auto"))
    model_path = resolve_model_path(args.weights, config)
    imgsz = args.imgsz or int(config.get("live_imgsz", 640))
    conf = args.conf if args.conf is not None else float(config.get("live_conf", 0.5))
    track_conf = min(conf, float(config.get("live_track_conf", 0.1)))
    target_fps = float(config.get("live_target_fps", 5))
    fixed_every = args.detect_every if args.detect_every is not None else int(config.get("live_detect_every", 0))
    analysis = args.analysis or (("process" if pipeline == "threaded" else "thread")
                                 if config.get("live_novelty", True) else "off")
    if pipeline == "sequential" and analysis == "process":
        analysis = "thread"
    if pipeline == "threaded" and analysis in ("thread", "sync"):
        analysis = "process"              # the threaded pipeline always analyses in its own process
    interval = args.analyze_every if args.analyze_every is not None else float(config.get("live_analyze_every", 0.7))
    live_blur = config.get("live_blur_threshold", config["blur_threshold"])
    blur_threshold = float(config["blur_threshold"] if str(live_blur).lower() == "auto" else live_blur)
    if getattr(args, "blur_threshold", None) is not None:
        blur_threshold = config["blur_threshold"] = float(args.blur_threshold)   # novelty re-checks config's value
    session = datetime.now().strftime("%Y%m%d_%H%M%S")
    from core.config import CONFIG_PATH
    from core.live import centre_inside, get_roi, roi_pixels, source_key as make_source_key

    key = make_source_key(spec)
    fixed_roi = [float(v) for v in args.roi.split(",")] if args.roi else None
    roi = fixed_roi or get_roi(key, config)
    saved = sorted((config.get("live_roi") or {}).keys())
    if roi is None:
        print(f"[camera] no work area for source '{key}' in config.yaml live_roi"
              + (f" (saved for: {', '.join(saved)})" if saved else " (none saved)")
              + ": the whole frame is used. Dashboard → Live camera → Work area → Save work area, or --roi x1,y1,x2,y2",
              flush=True)
    else:
        print(f"[camera] work area for source '{key}': {roi}" + (" (--roi)" if fixed_roi else " (config live_roi)"), flush=True)
    config_mtime = CONFIG_PATH.stat().st_mtime if CONFIG_PATH.exists() else None
    requests_path = out / "requests" / "learn_background.json"
    reload_flag = out / "reload.flag"
    reload_flag.unlink(missing_ok=True)
    follow_config = not args.weights           # explicit --weights: only reload.flag can change the model

    client = None
    if pipeline == "threaded" and analysis != "off":
        # spawn first: FastSAM / DINOv2 / FAISS take ~10 s to load there, in parallel with the camera and YOLO
        from core.analysis_process import AnalysisClient

        client = AnalysisClient({
            "config": config, "weights": str(model_path), "session": session, "out": str(out), "conf": conf,
            "source_key": key, "roi": roi, "profile": prof.enabled, "t0": prof.t0,
            "learn_background": args.learn_background})
        prof.mark("analysis process spawned")

    t_open = time.perf_counter()
    source = Source(spec, loop=args.loop, width=args.width, height=args.height)
    opened = source.opened()
    prof.add("startup", "camera open + first frame", 1000 * (time.perf_counter() - t_open))
    prof.mark(f"camera open, first raw frame read ({source.kind})")
    if not opened:
        if client is not None:
            client.stop(timeout=2)
        print(source.error_message(), file=sys.stderr, flush=True)
        atomic_write_json(latest / "status.json", {"running": False, "error": source.error_message(),
                                                     "source": spec, "time": time.time()})
        return 2

    if pipeline == "threaded":
        return run_threaded(args, config, prof, source, out, session=session, key=key, roi=roi, fixed_roi=fixed_roi,
                            model_path=model_path, imgsz=imgsz, conf=conf, track_conf=track_conf,
                            analysis=analysis, interval=interval, client=client)

    from core.infer import blur_score

    analyzer = None
    if analysis == "off":
        model, device = load_model(model_path, config["device"], imgsz)
        prof.mark("YOLO loaded + warm-up (analysis off)")
    else:
        from core.infer import Inference
        from core.live import ensure_model_classes

        inference = Inference(model_path, config=config)
        for step, seconds in getattr(inference, "load_times", {}).items():
            prof.add("startup", step, 1000 * seconds)
        prof.mark("Inference ready: YOLO + DINOv2 loaded, DB set up")
        model, device = inference.model, inference.device
        ensure_model_classes(inference.connection, inference.model.names.values())
        with prof.timer("startup", "YOLO warm-up predict"):
            model.predict(np.zeros((imgsz, imgsz, 3), np.uint8), imgsz=imgsz, device=device, verbose=False)
        prof.mark("YOLO warm-up done")
        analyzer = Analyzer(inference, config, session, out, conf, source_key=key, roi=roi, profiler=prof)
        prof.mark("analyzer ready: prototypes/FAISS, cluster state, background, suppression (FastSAM still lazy)")
        if analysis == "thread":
            analyzer.start()
    names = {int(k): v for k, v in model.names.items()}
    model_name = model_path.stem
    print(f"[camera] source={args.source} ({source.kind}) model={model_path.name} device={device} "
          f"imgsz={imgsz} conf={conf} analysis={analysis} session={session} work_area={roi}", flush=True)

    raw_dir = out / "raw" / session
    if args.record:
        raw_dir.mkdir(parents=True, exist_ok=True)

    if analyzer is not None and args.learn_background:
        analyzer.start_learning(args.learn_background)
    from core.belt_supervisor import belt_config as _belt_config
    belt_cfg = _belt_config(config)
    running_blur = belt_blur_gate(config)
    last_belt_result = None
    runtime = make_belt_runtime(config, out, session, model_path.stem)
    stopper = Stopper()
    started = time.time()
    frame_times: deque[float] = deque(maxlen=30)
    t_detect = t_other = None  # EMAs in seconds
    detect_every = max(1, fixed_every) if fixed_every else 1
    tracked: list[dict] = []
    frame_count = detect_count = 0
    last_detect_frame = -1
    last_submit = 0.0
    last_blur = None
    debug = False
    last_control = 0.0
    profile_path = out / "profile" / "worker.json"
    last_dump = 0.0
    prof.info.update(source=str(args.source), source_kind=source.kind, device=device, imgsz=imgsz,
                     analysis=analysis, session=session, analyze_every_s=interval, blur_threshold=blur_threshold)
    try:
        while not stopper.stop and not stop_flag.exists():
            if args.max_frames and frame_count >= args.max_frames:
                break
            t0 = time.perf_counter()
            busy = "busy" if analyzer is not None and analysis == "thread" and analyzer.busy else "idle"
            frame = source.read()
            t_cap = time.perf_counter()
            prof.add("frame", "capture", 1000 * (t_cap - t0))
            prof.add("frame", f"capture (analysis {busy})", 1000 * (t_cap - t0))
            if frame is None:
                print("[camera] source ended", flush=True)
                break
            if args.record and frame_count % args.record == 0:
                cv2.imwrite(str(raw_dir / f"frame_{frame_count:06d}.jpg"), frame)
            if t0 - last_control > 0.5:
                debug = bool(_read_json(control_path).get("debug", args.debug))
                last_control = t0
                new_weights = None
                swapped = None
                if CONFIG_PATH.exists() and CONFIG_PATH.stat().st_mtime != config_mtime:
                    config_mtime = CONFIG_PATH.stat().st_mtime   # work area or deployed model changed
                    from core.config import load_config as _load_config
                    fresh = _load_config()
                    if not fixed_roi and get_roi(key, fresh) != roi:
                        roi = get_roi(key, fresh)
                        if analyzer is not None:
                            analyzer.gate.roi = roi
                        print(f"[camera] work area {roi}", flush=True)
                    if follow_config and resolve_model_path(None, fresh) != model_path:
                        new_weights = resolve_model_path(None, fresh)
                if reload_flag.exists():
                    request = _read_json(reload_flag)
                    reload_flag.unlink(missing_ok=True)
                    from core.config import load_config as _load_config
                    new_weights = resolve_model_path(request.get("weights"), _load_config())
                if new_weights is not None and new_weights != model_path:
                    if not new_weights.exists():
                        print(f"[camera] reload skipped: {new_weights} not found", flush=True)
                    else:
                        from ultralytics import YOLO
                        try:
                            swapped = YOLO(str(new_weights))
                            swapped.predict(np.zeros((imgsz, imgsz, 3), np.uint8), imgsz=imgsz, device=device, verbose=False)
                        except Exception as exc:              # keep running the old model
                            print(f"[camera] reload of {new_weights} failed, keeping {model_path.name}: {exc}", flush=True)
                            swapped = None
                    if new_weights.exists() and swapped is not None:
                        model, model_path, model_name = swapped, new_weights, new_weights.stem
                        names = {int(k): v for k, v in model.names.items()}
                        tracked = []
                        if analyzer is not None:
                            analyzer.swap_model(model, model_path)
                        print(f"[camera] model reloaded: {model_path.name} ({len(names)} classes)", flush=True)
                if analyzer is not None and requests_path.exists():
                    request = _read_json(requests_path)
                    requests_path.unlink(missing_ok=True)
                    if request.get("source_key", key) == key:
                        analyzer.start_learning(int(request.get("keyframes", 8)))
                        print(f"[camera] learning background for {analyzer.learning_remaining} key frames", flush=True)

            detected = frame_count % detect_every == 0
            dt = 0.0
            if detected:
                td = time.perf_counter()
                result = model.track(frame, persist=True, tracker="bytetrack.yaml", imgsz=imgsz, conf=track_conf,
                                     device=device, verbose=False)[0]
                tracked = extract(result, names)
                dt = time.perf_counter() - td
                prof.add("frame", "YOLO track", 1000 * dt)
                prof.add("frame", f"YOLO track (analysis {busy})", 1000 * dt)
                t_detect = dt if t_detect is None else 0.8 * t_detect + 0.2 * dt
                detect_count += 1
                last_detect_frame = frame_count

                # key frame for analysis: every `interval` s on a sharp frame, only when the analyzer is free
                learning = analyzer is not None and analyzer.learning_remaining > 0
                wait = min(interval, float(config.get("live_learn_interval", 0.4))) if learning else interval
                belt_running = runtime is not None and runtime.running
                if belt_running:
                    wait = min(wait, float(belt_cfg["keyframe_interval"]))
                if analyzer is not None and time.time() - last_submit >= wait and not (analysis == "thread" and analyzer.busy):
                    t_blur = time.perf_counter()
                    small = cv2.resize(frame, (1620, int(frame.shape[0] * 1620 / frame.shape[1]))) if frame.shape[1] != 1620 else frame
                    last_blur = blur_score(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))  # calibrated on 1620-px frames
                    prof.add("frame", "blur score (key frame candidates)", 1000 * (time.perf_counter() - t_blur))
                    prof.add("blur", "score", last_blur)
                    threshold = blur_threshold
                    if belt_running:   # moving belt: threshold from the motion blur measured while running
                        threshold = max(blur_threshold, running_blur.threshold)
                        running_blur.add(last_blur)
                    if last_blur <= threshold:
                        job = {"frame_idx": frame_count, "image": frame.copy(), "detections": tracked,
                               "blur": last_blur, "time": time.time(),
                               # files: scene time = media time, so "3 sightings within 4 s" does not depend on
                               # how long analysis takes (sync mode / tests)
                               "scene_time": started + frame_count / (args.max_fps or 15.0)
                               if source.kind in ("folder", "video") else time.time()}
                        last_submit = time.time()
                        analyzer.process(job) if analysis == "sync" else analyzer.submit(job)
                        prof.count("key frames submitted")
                    else:
                        analyzer.stats["skipped_blur"] += 1
                        prof.count("key frames skipped (blur)")
                elif analyzer is not None and time.time() - last_submit >= wait:
                    prof.count("key frame due but analysis busy")

            suppressed_tracks = analyzer.suppressed_tracks if analyzer else set()
            roi_px = roi_pixels(roi, frame.shape[1], frame.shape[0])
            shown = [d for d in tracked if d["confidence"] >= conf]
            outside = [d for d in shown if roi_px is not None and not centre_inside(d["bbox"], roi_px)]
            shown = [d for d in shown if d not in outside]
            visible = [d for d in shown if d["track_id"] is None or d["track_id"] not in suppressed_tracks]
            hidden = [d for d in shown if d not in visible]
            counts: dict[str, int] = {}
            for det in visible:
                counts[det["class_name"]] = counts.get(det["class_name"], 0) + 1
            now = time.perf_counter()
            frame_times.append(now)
            fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0]) if len(frame_times) > 1 else 0.0

            analysis_result = analyzer.result if analyzer else None
            overlays = overlays_from(analysis_result, suppressed_tracks, debug)
            overlays += [dict(d, kind="outside") for d in outside]
            if debug:
                overlays += [dict(d, kind="suppressed") for d in hidden]
            n_novel = sum(o["kind"] == "novel" for o in overlays)
            n_sugg = sum(o["kind"] == "suggestion" for o in overlays)
            info = None
            if analyzer is not None:
                surfaced = len(analysis_result["surfaced_clusters"]) if analysis_result else 0
                info = f"? {n_novel}  suggested {n_sugg}  hidden {len(hidden)}" + (f"  NEW PART x{surfaced}" if surfaced else "")
                if analyzer.learning_remaining > 0:
                    info = f"LEARNING BACKGROUND ({analyzer.learning_remaining} key frames left)"
            t_draw = time.perf_counter()
            annotated = draw(frame, visible, counts, fps, model_name, stale=not detected, overlays=overlays, info=info,
                             roi_px=roi_px)
            t_enc = time.perf_counter()
            prof.add("frame", "draw", 1000 * (t_enc - t_draw))
            ok, jpg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
            t_write = time.perf_counter()
            prof.add("frame", "JPEG encode", 1000 * (t_write - t_enc))
            if ok:
                atomic_write_bytes(latest / "frame.jpg", jpg.tobytes())
                prof.add("frame", "JPEG size (KB)", len(jpg) / 1024)
            prof.add("frame", "write frame.jpg", 1000 * (time.perf_counter() - t_write))
            t_json = time.perf_counter()
            atomic_write_json(latest / "detections.json", {
                "frame": frame_count, "detected_at_frame": last_detect_frame, "time": time.time(),
                "width": int(frame.shape[1]), "height": int(frame.shape[0]),
                "counts": counts, "detections": visible,
                "suppressed": hidden, "outside_roi": outside, "overlays": overlays})
            status = {
                "running": True, "pid": os.getpid(), "time": time.time(), "started": started,
                "source": str(args.source), "source_kind": source.kind, "session": session,
                "model": str(model_path.relative_to(PROJECT_ROOT) if model_path.is_relative_to(PROJECT_ROOT) else model_path),
                "model_name": model_name, "device": device, "imgsz": imgsz, "conf": conf,
                "fps": round(fps, 2), "detect_ms": round(1000 * (t_detect or 0), 1),
                "detect_every": detect_every, "frame_count": frame_count + 1, "detect_count": detect_count,
                "counts": counts, "hidden": len(hidden), "outside_roi": len(outside), "debug": debug,
                "source_key": key, "work_area": roi,
                "recording": str(raw_dir) if args.record else None}
            if analyzer is not None:
                status["analysis"] = {
                    "mode": analysis, "video": analyzer.video, "interval_s": interval,
                    "blur": None if last_blur is None else round(last_blur, 3), "blur_threshold": blur_threshold,
                    **analyzer.stats,
                    "surfaced_clusters": analysis_result["surfaced_clusters"] if analysis_result else [],
                    "pending_clusters": analysis_result["pending_clusters"] if analysis_result else 0,
                    "last_keyframe": analysis_result["frame_idx"] if analysis_result else None,
                    "background": {"features": len(analyzer.background), "learning_remaining": analyzer.learning_remaining,
                                   "learned": analyzer.learned,
                                   "suppressed_detections": analyzer.bg_suppressed}}
            if runtime is not None:
                status["belt"] = {"state": runtime.state, "reason": runtime.reason}
            atomic_write_json(latest / "status.json", status)
            prof.add("frame", "write detections.json + status.json", 1000 * (time.perf_counter() - t_json))
            if runtime is not None:
                alive = analyzer is not None and (analysis != "thread" or (analyzer._thread is not None
                                                                          and analyzer._thread.is_alive()))
                runtime.frame_processed(True, alive, None if alive else "key-frame analysis off")
                belt_result = analyzer.result if analyzer is not None else None
                if belt_result is not None and belt_result is not last_belt_result:
                    last_belt_result = belt_result
                    runtime.on_result(belt_result, roi_pixels(roi, frame.shape[1], frame.shape[0]))
                    analyzer.surface_queue.extend(runtime.surface_requests)
                    runtime.surface_requests.clear()
            prof.add("frame", "loop total", 1000 * (time.perf_counter() - t0))
            if frame_times and len(frame_times) > 1:
                prof.add("frame", "frame interval (1/fps)", 1000 * (frame_times[-1] - frame_times[-2]))
            prof.mark("first frame written (frame.jpg)", once=True)
            if visible:
                prof.mark("first frame with detections written", once=True)
            if prof.enabled and time.time() - last_dump > 2:
                prof.info.update(frames=frame_count + 1, detect_every=detect_every, fps=round(fps, 2),
                                 analysis_stats={k: v for k, v in (analyzer.stats if analyzer else {}).items()
                                                 if k not in {"dropped_total"}})
                prof.dump(profile_path)
                last_dump = time.time()

            # per-frame cost without detection, for auto detect_every
            elapsed = time.perf_counter() - t0 - dt
            t_other = elapsed if t_other is None else 0.8 * t_other + 0.2 * elapsed
            frame_count += 1
            if not fixed_every and frame_count % 10 == 0 and t_detect is not None:
                new_every = auto_detect_every(t_detect, t_other, target_fps) if fps < target_fps or detect_every > 1 else 1
                if new_every != detect_every:
                    print(f"[camera] fps {fps:.1f}, detect {1000 * t_detect:.0f} ms -> detect every {new_every} frames",
                          flush=True)
                    detect_every = new_every
            if args.max_fps:
                time.sleep(max(0.0, 1.0 / args.max_fps - (time.perf_counter() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        if runtime is not None:
            runtime.close("worker exited")     # first: stop the belt before anything else can fail
        source.release()
        if analyzer is not None and analysis == "thread":
            analyzer.stop()
        if analyzer is not None:
            try:
                analyzer.detector._save_state(force=True)   # state saves are throttled during the run
            except Exception as error:  # noqa: BLE001
                print(f"[camera] could not save cluster state: {error}", flush=True)
        stop_flag.unlink(missing_ok=True)
        status_path = latest / "status.json"
        status = _read_json(status_path)
        status.update({"running": False, "stopped": time.time()})
        if analyzer is not None:
            status.setdefault("analysis", {}).update(analyzer.stats)
        atomic_write_json(status_path, status)
        total = time.time() - started
        line = (f"[camera] stopped after {frame_count} frames, {detect_count} detections, "
                f"{frame_count / total if total else 0:.1f} fps average")
        if analyzer is not None:
            line += (f"; {analyzer.stats['analyses']} key frames analysed, {analyzer.stats['avg_ms']:.0f} ms average, "
                     f"{analyzer.stats['skipped_blur']} skipped (blur)")
        print(line, flush=True)
        if prof.enabled:
            prof.info.update(frames=frame_count, run_s=round(total, 1), average_fps=round(frame_count / total, 2) if total else 0)
            blur = list(prof.samples.get("blur", {}).get("score", []))
            if blur:
                prof.info["blur_percentiles (p5,p25,p50,p75,p95)"] = [round(float(v), 3) for v in np.percentile(blur, [5, 25, 50, 75, 95])]
            prof.dump(profile_path)
            print(prof.report(), flush=True)
    return 0


# ---------------------------------------------------------------- threaded live pipeline
class DetectorThread(threading.Thread):
    """YOLO + ByteTrack on the newest captured frame, as fast as the GPU allows. The model loads here, so the
    render loop already streams raw frames while it loads."""

    def __init__(self, grabber, model_path: Path, device: str, imgsz: int, track_conf: float, prof: Profiler,
                 on_detect=None):
        super().__init__(name="detector", daemon=True)
        self.grabber, self.model_path, self.device, self.imgsz = grabber, model_path, device, imgsz
        self.track_conf, self.prof, self.on_detect = track_conf, prof, on_detect
        self.model = None
        self.names: dict[int, str] = {}
        self.state = "loading model"
        self.error: str | None = None
        self._lock = threading.Lock()
        self.detections: list[dict] = []
        self.det_index, self.det_time = -1, 0.0
        self.detect_count = 0
        self.track_ms: deque[float] = deque(maxlen=60)
        self.times: deque[float] = deque(maxlen=60)
        self.stopped = False
        self.pending_weights: Path | None = None
        self.swapped: Path | None = None

    def snapshot(self) -> tuple[list[dict], int, float]:
        with self._lock:
            return self.detections, self.det_index, self.det_time

    @property
    def fps(self) -> float:
        t = list(self.times)
        return (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else 0.0

    def run(self) -> None:
        try:
            t = time.perf_counter()
            if self.device in (None, "auto"):
                from core.config import _available_device
                self.device = _available_device("auto")
            self.model, self.device = load_model(self.model_path, self.device, self.imgsz)
            self.names = {int(k): v for k, v in self.model.names.items()}
            self.prof.add("startup", "YOLO import + load + warm-up (detector thread)", 1000 * (time.perf_counter() - t))
            self.prof.mark("YOLO ready (detector thread)")
            self.state = "running"
        except Exception as error:  # noqa: BLE001 - keep streaming raw frames, show the error
            self.state, self.error = "error", f"{type(error).__name__}: {error}"
            print(f"[camera] model load failed: {self.error}", flush=True)
            return
        last = -1
        while not self.stopped:
            if self.pending_weights is not None:
                self._swap(self.pending_weights)
            index, frame, t_frame = self.grabber.latest(last, timeout=0.5)
            if frame is None or index == last:
                if self.grabber.ended:
                    break
                continue
            last = index
            t0 = time.perf_counter()
            try:
                result = self.model.track(frame, persist=True, tracker="bytetrack.yaml", imgsz=self.imgsz,
                                          conf=self.track_conf, device=self.device, verbose=False)[0]
                detections = extract(result, self.names)
            except Exception as error:  # noqa: BLE001
                self.error = f"{type(error).__name__}: {error}"
                continue
            ms = 1000 * (time.perf_counter() - t0)
            self.track_ms.append(ms)
            self.times.append(time.time())
            self.prof.add("detector", "YOLO track", ms)
            with self._lock:
                self.detections, self.det_index, self.det_time = detections, index, t_frame
            self.detect_count += 1
            if self.on_detect is not None:
                try:
                    self.on_detect(index, frame, t_frame, detections)
                except Exception as error:  # noqa: BLE001
                    traceback.print_exc()
                    self.error = f"key frame: {type(error).__name__}: {error}"

    def request_swap(self, weights: Path) -> None:
        self.pending_weights = Path(weights)

    def _swap(self, weights: Path) -> None:
        self.pending_weights = None
        try:
            model, _ = load_model(weights, self.device, self.imgsz)
        except Exception as error:  # noqa: BLE001 - keep running the old model
            print(f"[camera] reload of {weights} failed, keeping {self.model_path.name}: {error}", flush=True)
            return
        self.model, self.model_path = model, weights
        self.names = {int(k): v for k, v in model.names.items()}
        with self._lock:
            self.detections = []
        self.swapped = weights
        print(f"[camera] model reloaded: {weights.name} ({len(self.names)} classes)", flush=True)

    def stop(self) -> None:
        self.stopped = True


def run_threaded(args, config: dict, prof: Profiler, source: Source, out: Path, *, session: str, key: str,
                 roi, fixed_roi, model_path: Path, imgsz: int, conf: float, track_conf: float, analysis: str,
                 interval: float, client=None) -> int:
    """Live pipeline: capture thread -> detector thread (YOLO track, key-frame choice) -> render loop (draw,
    JPEG, MJPEG hub, throttled file fallback); key frames go to the analysis process (drop-old queue)."""
    from core.config import CONFIG_PATH
    from core.config import load_config as _load_config
    from core.infer import blur_score
    from core.live import centre_inside, get_roi, roi_pixels
    from core.live_pipeline import AutoBlur, FrameGrabber, KeyframePolicy, follow_overlays, scene_thumb
    from core.live_stream import StreamHub, StreamServer

    latest = out / "latest"
    stop_flag, control_path = out / "stop.flag", out / "control.json"
    requests_path, reload_flag = out / "requests" / "learn_background.json", out / "reload.flag"
    follow_config = not args.weights
    config_mtime = CONFIG_PATH.stat().st_mtime if CONFIG_PATH.exists() else None

    hub = StreamHub()
    server = None
    port = args.port if args.port is not None else int(config.get("live_stream_port", 8765))
    if port >= 0:
        try:
            server = StreamServer(hub, port)
            prof.mark(f"MJPEG server up ({server.url})")
        except OSError as error:
            print(f"[camera] MJPEG server not started: {error} (file fallback only)", flush=True)

    grabber = FrameGrabber(source, max_fps=args.max_fps if source.kind in ("folder", "video") else 0)
    grabber.start()


    fixed_blur = config.get("live_blur_threshold", "auto")
    if getattr(args, "blur_threshold", None) is not None:
        fixed_blur = args.blur_threshold
    blur_gate = AutoBlur(fixed=None if str(fixed_blur).lower() == "auto" else float(fixed_blur),
                         margin=float(config.get("live_blur_margin", 0.03)),
                         floor=float(config.get("live_blur_floor", 0.30)),
                         ceiling=float(config.get("live_blur_ceiling", 0.9)))
    policy = KeyframePolicy(min_interval=float(config.get("live_analyze_min_interval", 0.5)), heartbeat=interval,
                            scene_diff=float(config.get("live_scene_diff", 6.0)),
                            settle_s=float(config.get("live_settle_s", 3.0)))
    keyinfo = {"blur": None, "skipped_blur": 0, "reason": None}
    state = {"roi": roi}
    from core.belt_supervisor import belt_config as _belt_config
    belt_cfg = _belt_config(config)
    runtime = make_belt_runtime(config, out, session, model_path.stem)
    running_blur = belt_blur_gate(config)
    policy_static = (policy.min_interval, policy.heartbeat)
    belt_interval = float(belt_cfg["keyframe_interval"])
    learn_interval = float(config.get("live_learn_interval", 0.4))

    def on_detect(index, frame, t_frame, detections):
        if client is None:
            return
        roi_px = roi_pixels(state["roi"], frame.shape[1], frame.shape[0])
        thumb = scene_thumb(frame, roi_px)
        policy.observe(t_frame, thumb, [d["track_id"] for d in detections if d["confidence"] >= track_conf])
        if not client.ready:
            return
        learning = client.learning_remaining > 0
        reason = policy.due(t_frame, learn_interval if learning else None)
        if reason is None:
            return
        t0 = time.perf_counter()
        small = cv2.resize(frame, (1620, int(frame.shape[0] * 1620 / frame.shape[1]))) if frame.shape[1] != 1620 else frame
        score = blur_score(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))   # calibrated on 1620-px frames
        prof.add("detector", "blur score", 1000 * (time.perf_counter() - t0))
        prof.add("blur", "score", score)
        keyinfo["blur"] = score
        gate = running_blur if runtime is not None and runtime.running else blur_gate   # moving belt: own motion blur
        threshold = gate.threshold
        gate.add(score)
        if score > threshold and not learning:
            keyinfo["skipped_blur"] += 1
            prof.count("key frames skipped (blur)")
            return
        client.submit({"frame_idx": index, "image": frame, "detections": detections, "blur": score,
                       "time": t_frame, "blur_threshold": round(threshold, 3), "reason": reason})
        policy.submitted(t_frame, thumb, reason)
        keyinfo["reason"] = reason
        prof.count(f"key frames submitted ({reason})")

    detector = DetectorThread(grabber, model_path, config.get("device", "auto"), imgsz, track_conf, prof, on_detect=on_detect)
    detector.start()

    raw_dir = out / "raw" / session
    if args.record:
        raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"[camera] source={args.source} ({source.kind}) model={model_path.name} imgsz={imgsz} conf={conf} "
          f"analysis={analysis} pipeline=threaded session={session} work_area={roi} "
          f"stream={server.url + '/stream' if server else None}", flush=True)
    stopper = Stopper()
    started = time.time()
    frame_times: deque[float] = deque(maxlen=60)
    rendered = 0
    last_index = -1
    debug = bool(args.debug)
    last_control = last_files = last_status = last_dump = 0.0
    quality = int(config.get("live_jpeg_quality", 75))
    file_interval = float(config.get("live_file_interval", 0.25))
    model_name = model_path.stem
    # --weights other than config current_model: a candidate shown for a visual check, NOT deployed
    preview = bool(args.weights) and resolve_model_path(None, config) != model_path
    if preview:
        print(f"[camera] PREVIEW of {model_path.name}: not deployed (current_model is "
              f"{resolve_model_path(None, config).name})", flush=True)
    status: dict = {}
    profile_path = out / "profile" / "worker.json"
    prof.info.update(source=str(args.source), source_kind=source.kind, imgsz=imgsz, analysis=analysis,
                     pipeline="threaded", session=session, analyze_every_s=interval)
    last_belt_idx = None

    def analysis_alive() -> tuple[bool, str | None]:
        if client is None:
            return False, "key-frame analysis off"
        if client.state != "ready":
            return False, f"analysis {client.state}"
        if time.time() - client.last_message > float(belt_cfg["analysis_timeout_s"]):
            return False, "analysis process not answering"
        return True, None

    try:
        while not stopper.stop and not stop_flag.exists():
            if args.max_frames and rendered >= args.max_frames:
                break
            index, frame, t_frame = grabber.latest(last_index, timeout=0.2)
            now = time.time()
            if now - last_control > 0.5:
                last_control = now
                debug = bool(_read_json(control_path).get("debug", args.debug))
                new_weights = None
                if CONFIG_PATH.exists() and CONFIG_PATH.stat().st_mtime != config_mtime:
                    config_mtime = CONFIG_PATH.stat().st_mtime
                    fresh = _load_config()
                    if not fixed_roi and get_roi(key, fresh) != state["roi"]:
                        state["roi"] = get_roi(key, fresh)
                        if client is not None:
                            client.set_roi(state["roi"])
                        print(f"[camera] work area {state['roi']}", flush=True)
                    if follow_config and resolve_model_path(None, fresh) != detector.model_path:
                        new_weights = resolve_model_path(None, fresh)
                if reload_flag.exists():
                    request = _read_json(reload_flag)
                    reload_flag.unlink(missing_ok=True)
                    new_weights = resolve_model_path(request.get("weights"), _load_config())
                if new_weights is not None and new_weights != detector.model_path:
                    if new_weights.exists():
                        detector.request_swap(new_weights)
                    else:
                        print(f"[camera] reload skipped: {new_weights} not found", flush=True)
                if detector.swapped is not None:
                    model_name = detector.swapped.stem
                    if client is not None:
                        client.swap_model(detector.swapped)
                    detector.swapped = None
                if client is not None and requests_path.exists():
                    request = _read_json(requests_path)
                    requests_path.unlink(missing_ok=True)
                    if request.get("source_key", key) == key:
                        client.start_learning(int(request.get("keyframes", 8)))
                        print(f"[camera] learning background for {client.learning_remaining} key frames", flush=True)
            if runtime is not None:   # key frames every belt.keyframe_interval while the belt runs
                policy.min_interval, policy.heartbeat = (belt_interval, belt_interval) if runtime.running else policy_static
            if frame is None or index == last_index:
                if runtime is not None:     # no new camera frame for 0.2 s: no heartbeat
                    a_ok, a_why = analysis_alive()
                    runtime.frame_processed(False, a_ok, "camera frozen: no new frame")
                if grabber.ended:
                    print("[camera] source ended", flush=True)
                    break
                continue
            last_index = index
            t0 = time.perf_counter()
            if args.record and index % args.record == 0:
                cv2.imwrite(str(raw_dir / f"frame_{index:06d}.jpg"), frame)
            tracked, det_index, det_time = detector.snapshot()
            if det_time and now - det_time > 1.5:
                tracked = []              # detector stalled (model swap): do not draw stale boxes
            suppressed_tracks = client.suppressed_tracks if client else set()
            roi_px = roi_pixels(state["roi"], frame.shape[1], frame.shape[0])
            shown = [d for d in tracked if d["confidence"] >= conf]
            outside = [d for d in shown if roi_px is not None and not centre_inside(d["bbox"], roi_px)]
            shown = [d for d in shown if d not in outside]
            visible = [d for d in shown if d["track_id"] is None or d["track_id"] not in suppressed_tracks]
            hidden = [d for d in shown if d not in visible]
            counts: dict[str, int] = {}
            for det in visible:
                counts[det["class_name"]] = counts.get(det["class_name"], 0) + 1
            frame_times.append(time.perf_counter())
            fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0]) if len(frame_times) > 1 else 0.0

            result = client.result if client else None
            overlays = []
            if result and now - result["time"] <= 3.0:
                items = [o for o in result["objects"] if o["kind"] in {"suggestion", "novel"}]
                overlays = follow_overlays(items, client.result_detections, tracked)
                if debug:
                    overlays += [dict(f, kind="fate") for f in result.get("fates") or []]
            overlays += [dict(d, kind="outside") for d in outside]
            if debug:
                overlays += [dict(d, kind="suppressed") for d in hidden]
            info = None
            if detector.state != "running":
                info = detector.error or "loading model…"
            elif client is not None:
                if client.state in ("starting", "loading"):
                    info = "loading analysis…"
                elif client.state == "error":
                    info = f"analysis error: {client.error}"
                elif client.learning_remaining > 0:
                    info = f"LEARNING BACKGROUND ({client.learning_remaining} key frames left)"
                else:
                    n_novel = sum(o["kind"] == "novel" for o in overlays)
                    n_sugg = sum(o["kind"] == "suggestion" for o in overlays)
                    surfaced = len(result["surfaced_clusters"]) if result else 0
                    info = f"? {n_novel}  suggested {n_sugg}  hidden {len(hidden)}" + (f"  NEW PART x{surfaced}" if surfaced else "")
            if runtime is not None:
                info = f"BELT {runtime.state}" + (f" ({runtime.reason[:40]})" if runtime.state == "STOPPED" else "") \
                    + (f" | {info}" if info else "")
            t_draw = time.perf_counter()
            annotated = draw(frame, visible, counts, fps, model_name + (" PREVIEW (not deployed)" if preview else ""),
                             stale=det_index != index, overlays=overlays,
                             info=info, roi_px=roi_px)
            t_enc = time.perf_counter()
            ok, jpg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, quality])
            t_pub = time.perf_counter()
            if ok:
                data = jpg.tobytes()
                hub.publish(data)
            prof.add("frame", "draw", 1000 * (t_enc - t_draw))
            prof.add("frame", "JPEG encode", 1000 * (t_pub - t_enc))
            prof.add("frame", "JPEG size (KB)", len(jpg) / 1024 if ok else 0)
            if rendered == 0:
                prof.mark("first frame published (stream)")
            if visible:
                prof.mark("first frame with detections published", once=True)
            rendered += 1
            if ok and now - last_files >= file_interval:   # fallback + Freeze frame / work-area drawing
                last_files = now
                atomic_write_bytes(latest / "frame.jpg", data)
                atomic_write_json(latest / "detections.json", {
                    "frame": index, "detected_at_frame": det_index, "time": now,
                    "width": int(frame.shape[1]), "height": int(frame.shape[0]), "counts": counts,
                    "detections": visible, "suppressed": hidden, "outside_roi": outside,
                    "overlays": [o for o in overlays if o["kind"] != "fate"]})
                prof.add("frame", "file fallback write (throttled)", 1000 * (time.perf_counter() - t_pub))
            if runtime is not None:
                fresh = detector.state == "running" and det_time and time.time() - det_time <= float(belt_cfg["detector_timeout_s"])
                a_ok, a_why = analysis_alive()
                runtime.frame_processed(bool(fresh), a_ok, a_why if fresh else f"detector {detector.state}: no fresh YOLO result")
                if result is not None and result.get("frame_idx") != last_belt_idx:
                    last_belt_idx = result.get("frame_idx")
                    runtime.on_result(result, roi_px)
                    for cluster_id in runtime.surface_requests:
                        client.surface(cluster_id)
                    runtime.surface_requests.clear()
            if now - last_status >= 0.5 or rendered == 1:
                last_status = now
                status = {
                    "running": True, "pid": os.getpid(), "time": now, "started": started,
                    "source": str(args.source), "source_kind": source.kind, "session": session,
                    "model": str(detector.model_path.relative_to(PROJECT_ROOT) if detector.model_path.is_relative_to(PROJECT_ROOT) else detector.model_path),
                    "model_name": model_name, "device": detector.device, "imgsz": imgsz, "conf": conf,
                    "state": detector.state, "error": detector.error,
                    "fps": round(fps, 2), "capture_fps": round(grabber.fps, 2), "detect_fps": round(detector.fps, 2),
                    "detect_ms": round(float(np.mean(detector.track_ms)) if detector.track_ms else 0.0, 1),
                    "detect_every": 1, "frame_count": rendered, "detect_count": detector.detect_count,
                    "counts": counts, "hidden": len(hidden), "outside_roi": len(outside), "debug": debug,
                    "source_key": key, "work_area": state["roi"], "pipeline": "threaded",
                    "preview": preview,
                    "stream_url": server.url if server else None, "stream_clients": hub.clients,
                    "recording": str(raw_dir) if args.record else None}
                if client is not None:
                    status["analysis"] = {
                        "mode": "process", "state": client.state, "error": client.error, "ready_s": client.ready_s,
                        "video": client.video or camera_video_name(session), "interval_s": interval,
                        "blur": None if keyinfo["blur"] is None else round(keyinfo["blur"], 3),
                        "blur_threshold": round(blur_gate.threshold, 3), "blur_auto": blur_gate.fixed is None,
                        "blur_percentiles": blur_gate.percentiles(),
                        **client.stats, "skipped_blur": keyinfo["skipped_blur"],
                        "submitted": client.submitted, "queue_dropped": client.jobs.dropped,
                        "keyframe_reasons": dict(policy.reasons), "scene_diff": round(policy.last_diff, 2),
                        "surfaced_clusters": result["surfaced_clusters"] if result else [],
                        "pending_clusters": result["pending_clusters"] if result else 0,
                        "last_keyframe": result["frame_idx"] if result else None,
                        "background": {"features": client.background_features,
                                       "learning_remaining": client.learning_remaining,
                                       "learned": client.learned, "suppressed_detections": client.bg_suppressed}}
                if runtime is not None:
                    status["belt"] = {"state": runtime.state, "reason": runtime.reason}
                hub.set_status(status)
                atomic_write_json(latest / "status.json", status)
            prof.add("frame", "render loop total", 1000 * (time.perf_counter() - t0))
            if len(frame_times) > 1:
                prof.add("frame", "display interval (1/fps)", 1000 * (frame_times[-1] - frame_times[-2]))
            if prof.enabled and now - last_dump > 2:
                prof.info.update(frames=rendered, fps=round(fps, 2), capture_fps=round(grabber.fps, 2),
                                 detect_fps=round(detector.fps, 2), stream_clients=hub.clients,
                                 analysis_state=client.state if client else None,
                                 analysis_ready_s=client.ready_s if client else None,
                                 analysis_stats=dict(client.stats) if client else {})
                if client is not None and client.ready_s is not None:
                    prof.mark("analysis ready (reported by the analysis process)", once=True)
                if result is not None:
                    prof.mark("first key frame result received", once=True)
                prof.dump(profile_path)
                last_dump = now
    except KeyboardInterrupt:
        pass
    finally:
        if runtime is not None:
            runtime.close("worker exited")     # first: stop the belt before anything else can fail
        grabber.stop()
        detector.stop()
        if client is not None:
            client.stop()
        detector.join(timeout=5)
        source.release()
        if server is not None:
            server.close()
        stop_flag.unlink(missing_ok=True)
        status = _read_json(latest / "status.json") or status
        status.update({"running": False, "stopped": time.time(), "frame_count": rendered,
                       "detect_count": detector.detect_count})
        if client is not None:
            status.setdefault("analysis", {}).update(client.stats)
            status["analysis"]["state"] = client.state
        atomic_write_json(latest / "status.json", status)
        total = time.time() - started
        line = (f"[camera] stopped after {rendered} frames, {detector.detect_count} detections, "
                f"{rendered / total if total else 0:.1f} fps average")
        if client is not None:
            line += (f"; {client.stats.get('analyses', 0)} key frames analysed, "
                     f"{client.stats.get('avg_ms', 0):.0f} ms average, {keyinfo['skipped_blur']} skipped (blur), "
                     f"{client.jobs.dropped} dropped (newer key frame)")
        print(line, flush=True)
        if prof.enabled:
            prof.info.update(frames=rendered, run_s=round(total, 1),
                             average_fps=round(rendered / total, 2) if total else 0)
            blur = list(prof.samples.get("blur", {}).get("score", []))
            if blur:
                prof.info["blur_percentiles (p5,p25,p50,p75,p95)"] = [round(float(v), 3) for v in np.percentile(blur, [5, 25, 50, 75, 95])]
            prof.info["blur_threshold_final"] = round(blur_gate.threshold, 3)
            prof.dump(profile_path)
            print(prof.report(), flush=True)
    return 0


def camera_video_name(session: str) -> str:
    from core.live import camera_video
    return camera_video(session)


def _read_json(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default="0", help="webcam index, video file, image folder, or RTSP/HTTP URL")
    parser.add_argument("--weights", help="default: config current_model. Another model (e.g. a gated candidate) runs "
                                          "as a PREVIEW for a visual check: nothing is deployed, config is not changed")
    parser.add_argument("--device", help="default: config device (mps if available)")
    parser.add_argument("--imgsz", type=int, help="default: config live_imgsz")
    parser.add_argument("--conf", type=float, help="display confidence (default: config live_conf)")
    parser.add_argument("--detect-every", type=int, help="run detection every N frames (0 = auto; default config)")
    parser.add_argument("--analysis", choices=["process", "thread", "sync", "off"],
                        help="key-frame novelty analysis: own process (threaded pipeline, default), background "
                             "thread / inline (sequential pipeline; sync for tests), or off")
    parser.add_argument("--pipeline", choices=["auto", "threaded", "sequential"], default="auto",
                        help="threaded: capture / YOLO / render threads + MJPEG stream (default for cameras and "
                             "URLs); sequential: one loop (files, tests)")
    parser.add_argument("--port", type=int, help="MJPEG stream port on 127.0.0.1 (default config live_stream_port; "
                                                 "0 = any free port, -1 = off)")
    parser.add_argument("--analyze-every", type=float, help="seconds between key frames (default config live_analyze_every)")
    parser.add_argument("--debug", action="store_true", help="draw hidden (suppressed) detections greyed")
    parser.add_argument("--roi", help="work area x1,y1,x2,y2 normalised 0..1 (default: config live_roi for this source)")
    parser.add_argument("--learn-background", type=int, default=0, metavar="N",
                        help="start by learning the background for N key frames (scene must be empty)")
    parser.add_argument("--record", type=int, default=0, metavar="N", help="save every Nth raw frame (0 = off)")
    parser.add_argument("--out", default="data/live")
    parser.add_argument("--loop", action="store_true", help="loop a video file / image folder")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--max-fps", type=float, default=0, help="pace files/folders (0 = as fast as possible)")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--blur-threshold", type=float, help="key-frame blur gate (default config live_blur_threshold)")
    parser.add_argument("--belt", help="override config belt: sim (simulated controller), auto (find the ESP8266), "
                                       "a serial port, or off")
    parser.add_argument("--belt-stop-on", choices=["fast", "surfaced_cluster"], help="override config belt.stop_on")
    parser.add_argument("--profile", action="store_true",
                        help="measure startup, per-frame and per-key-frame timings -> <out>/profile/worker.json")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    return run(parse_args(argv), load_config(resolve_device=False))   # device "auto" is resolved lazily


if __name__ == "__main__":
    sys.exit(main())
