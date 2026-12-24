"""Key-frame analysis in its own (spawned) process.

The display loop only runs YOLO tracking. Everything slow - FastSAM, DINOv2, suggestions, novelty clusters,
DB writes, saving key frames - runs here, so it never stalls the video. The parent (core/camera_worker.py)
talks to it through three queues:

    jobs     LatestQueue (max 1): {"frame_idx", "image", "detections", "blur", "time"}; older jobs are dropped
    results  {"type": "state", "state": "loading"|"ready"|"error", ...} and
             {"type": "result", "result": <key-frame result or None>, "stats", "suppressed_tracks", ...}
    control  ("swap", weights) | ("learn", n) | ("roi", roi) | ("surface", cluster_id) | ("stop",)

Models load here in the background (status "loading analysis…"); the camera shows frames meanwhile.
"""

from __future__ import annotations

import os
import queue
import threading
import time
import traceback
from pathlib import Path


def analysis_main(params: dict, jobs, results, control) -> None:
    """Entry point of the analysis process (multiprocessing spawn target)."""
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    t0 = time.time()
    results.put({"type": "state", "state": "loading", "time": time.time()})
    try:
        import numpy as np

        from core.camera_worker import Analyzer
        from core.infer import Inference
        from core.live import ensure_model_classes
        from core.profiling import Profiler

        from core.config import _available_device

        config = dict(params["config"])
        config["device"] = _available_device(config.get("device", "auto"))
        prof = Profiler(enabled=params.get("profile", False), t0=params.get("t0") or t0)
        prof.mark("analysis process started")
        inference = Inference(Path(params["weights"]), config=config)
        for step, seconds in getattr(inference, "load_times", {}).items():
            prof.add("startup", f"analysis: {step}", 1000 * seconds)
        inference.connection.execute("PRAGMA busy_timeout=30000")   # dashboard writes compete for the DB
        ensure_model_classes(inference.connection, inference.model.names.values())
        prof.mark("analysis: YOLO + DINOv2 loaded")
        analyzer = Analyzer(inference, config, params["session"], Path(params["out"]), params["conf"],
                            source_key=params["source_key"], roi=params.get("roi"), profiler=prof,
                            out_logs=Path(params["out"]) / "logs")
        t = time.perf_counter()
        from ultralytics import FastSAM

        fastsam = FastSAM("FastSAM-s.pt")
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        fastsam(dummy, device=inference.device, retina_masks=True, imgsz=1024, conf=0.4, iou=0.9, verbose=False)
        analyzer.detector._fastsam = fastsam
        inference.embedder.embed_crops(dummy, [[0, 0, 64, 64]], [None])   # DINOv2 warm-up (MPS kernels)
        prof.add("startup", "analysis: FastSAM load + warm-up, DINOv2 warm-up", 1000 * (time.perf_counter() - t))
        prof.mark("analysis ready")
        if params.get("learn_background"):
            analyzer.start_learning(int(params["learn_background"]))
        results.put({"type": "state", "state": "ready", "time": time.time(), "ready_s": round(time.time() - t0, 2),
                     "video": analyzer.video, **_snapshot(analyzer)})
    except Exception as error:  # noqa: BLE001 - report to the parent, which keeps showing the camera
        traceback.print_exc()
        results.put({"type": "state", "state": "error", "error": f"{type(error).__name__}: {error}",
                     "time": time.time()})
        return

    profile_path = Path(params["out"]) / "profile" / "analysis.json"
    last_beat = last_dump = 0.0
    while True:
        stop = False
        while True:                                  # control messages first
            try:
                message = control.get_nowait()
            except queue.Empty:
                break
            kind = message[0]
            if kind == "stop":
                stop = True
            elif kind == "learn":
                analyzer.start_learning(int(message[1]))
            elif kind == "surface":
                try:
                    analyzer.force_surface(int(message[1]))
                except Exception as error:  # noqa: BLE001
                    analyzer.stats["last_error"] = f"surface failed: {error}"
            elif kind == "roi":
                analyzer.gate.roi = message[1]
                analyzer.update_area_limit()
            elif kind == "swap":
                try:
                    from ultralytics import YOLO
                    analyzer.swap_model(YOLO(str(message[1])), Path(message[1]))
                except Exception as error:  # noqa: BLE001
                    analyzer.stats["last_error"] = f"model swap failed: {error}"
        if stop:
            break
        try:
            job = jobs.get(timeout=0.2)
        except queue.Empty:
            job = None
        except (EOFError, OSError):
            break
        result = None
        if job is not None:
            job["picked"] = time.time()
            try:
                result = analyzer.process(job)
            except Exception as error:  # noqa: BLE001 - keep analysing the next key frames
                traceback.print_exc()
                analyzer.stats["errors"] += 1
                analyzer.stats["last_error"] = f"{type(error).__name__}: {error}"
                prof.count(f"key frame errors: {type(error).__name__}: {str(error)[:60]}")
        now = time.time()
        if job is not None or now - last_beat > 1.0:
            results.put({"type": "result", "result": result, "done": job is not None, "time": now,
                         **_snapshot(analyzer)})
            last_beat = now
        if prof.enabled and now - last_dump > 2:
            prof.info["analysis_stats"] = {k: v for k, v in analyzer.stats.items() if k != "dropped_total"}
            prof.dump(profile_path)
            last_dump = now
    try:
        analyzer.detector._save_state(force=True)
    except Exception:  # noqa: BLE001
        pass
    if prof.enabled:
        prof.dump(profile_path)
    results.put({"type": "state", "state": "stopped", "time": time.time(), **_snapshot(analyzer)})


def _snapshot(analyzer) -> dict:
    return {"stats": dict(analyzer.stats), "suppressed_tracks": sorted(analyzer.suppressed_tracks),
            "learning_remaining": analyzer.learning_remaining, "learned": dict(analyzer.learned),
            "background_features": len(analyzer.background), "bg_suppressed": analyzer.bg_suppressed,
            "roi": analyzer.gate.roi}


class AnalysisClient:
    """Parent-side handle of the analysis process, with the attributes the render loop reads."""

    def __init__(self, params: dict):
        import multiprocessing as mp

        from core.live_pipeline import LatestQueue

        ctx = mp.get_context("spawn")
        self.jobs = LatestQueue(ctx)
        self.results = ctx.Queue()
        self.control = ctx.Queue()
        self.state = "starting"
        self.error: str | None = None
        self.started = time.time()
        self.last_message = time.time()       # belt watchdog: the analysis process is alive and answering
        self.ready_s: float | None = None
        self.video = None
        self.result: dict | None = None
        self.result_detections: list[dict] = []
        self.stats: dict = {"analyses": 0, "errors": 0, "skipped_blur": 0, "last_ms": 0.0, "avg_ms": 0.0}
        self.suppressed_tracks: set = set()
        self.learning_remaining = int(params.get("learn_background") or 0)
        self.learned = {"features": 0, "detections": 0}
        self.background_features = 0
        self.bg_suppressed = 0
        self.submitted = self.processed = 0
        self.skipped_blur = 0
        self._jobs_detections: dict[int, list[dict]] = {}
        self.process = ctx.Process(target=analysis_main, args=(params, self.jobs.queue, self.results, self.control),
                                   name="brickloop-analysis", daemon=True)
        self.process.start()
        self._reader = threading.Thread(target=self._read, name="analysis-results", daemon=True)
        self._reader.start()

    @property
    def ready(self) -> bool:
        return self.state == "ready"

    @property
    def busy(self) -> bool:
        return self.submitted > self.processed + self.jobs.dropped

    def submit(self, job: dict) -> None:
        self._jobs_detections[job["frame_idx"]] = job["detections"]
        if len(self._jobs_detections) > 20:
            for key in sorted(self._jobs_detections)[:-10]:
                self._jobs_detections.pop(key, None)
        self.submitted += 1
        self.jobs.put(job)

    def _read(self) -> None:
        while True:
            try:
                message = self.results.get(timeout=0.5)
            except queue.Empty:
                if not self.process.is_alive():
                    if self.state not in ("stopped", "error"):
                        self.state, self.error = "error", f"analysis process exited ({self.process.exitcode})"
                    return
                continue
            except (EOFError, OSError):
                return
            self.last_message = time.time()
            for key in ("stats", "learned"):
                if key in message:
                    setattr(self, key, message[key])
            if "suppressed_tracks" in message:
                self.suppressed_tracks = set(message["suppressed_tracks"])
            for key in ("learning_remaining", "background_features", "bg_suppressed", "video"):
                if key in message:
                    setattr(self, key, message[key])
            if message["type"] == "state":
                self.state = message["state"]
                self.error = message.get("error")
                if self.state == "ready":
                    self.ready_s = message.get("ready_s")
                if self.state in ("stopped", "error"):
                    return
            elif message["type"] == "result":
                result = message.get("result")
                if message.get("done"):
                    self.processed += 1
                if result is not None:
                    if "objects" in result:
                        self.result = result
                        self.result_detections = self._jobs_detections.get(result["frame_idx"], [])

    def swap_model(self, weights) -> None:
        self.control.put(("swap", str(weights)))
        self.suppressed_tracks = set()

    def start_learning(self, keyframes: int) -> None:
        self.learning_remaining = int(keyframes)
        self.control.put(("learn", int(keyframes)))

    def surface(self, cluster_id: int) -> None:
        self.control.put(("surface", int(cluster_id)))

    def set_roi(self, roi) -> None:
        self.control.put(("roi", roi))

    def stop(self, timeout: float = 10.0) -> None:
        try:
            self.control.put(("stop",))
        except (OSError, ValueError):
            pass
        self.process.join(timeout)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(2)
        self.jobs.close()
