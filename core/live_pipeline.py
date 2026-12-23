"""Building blocks of the live camera pipeline (core/camera_worker.py), kept free of model imports so they
can be unit-tested:

    LatestQueue     cross-process queue of at most one item: a new key frame replaces the unprocessed one
    FrameGrabber    capture thread: always holds the newest camera frame (the camera never waits for YOLO)
    AutoBlur        key-frame blur gate from the measured blur distribution of this camera
    KeyframePolicy  when to analyse: ~every 0.5 s after a scene change / a new track, else a slow heartbeat
    follow_overlays analysis results (from an older key frame) moved along with the model track they sit on
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque

import cv2
import numpy as np


# ---------------------------------------------------------------- queue
class LatestQueue:
    """multiprocessing queue holding at most one item. put() never blocks: an item still waiting is dropped
    (and counted) so the consumer always gets the newest one."""

    def __init__(self, ctx=None):
        import multiprocessing as mp

        self.queue = (ctx or mp.get_context("spawn")).Queue(maxsize=1)
        self.dropped = 0
        self.put_count = 0

    def put(self, item) -> int:
        """Put `item`; returns how many older items were dropped to make room (0 or 1)."""
        dropped = 0
        for _ in range(5):
            try:
                self.queue.put_nowait(item)
                self.put_count += 1
                self.dropped += dropped
                return dropped
            except queue.Full:
                try:
                    self.queue.get(timeout=0.05)
                    dropped += 1
                except queue.Empty:
                    pass        # the consumer took it meanwhile
        self.dropped += dropped + 1   # could not get in: this one is dropped too
        return dropped + 1

    def get(self, timeout: float | None = None):
        return self.queue.get(timeout=timeout)

    def close(self) -> None:
        self.queue.cancel_join_thread()
        self.queue.close()


# ---------------------------------------------------------------- capture
class FrameGrabber(threading.Thread):
    """Reads the source as fast as it delivers and keeps only the newest frame (index, image, time)."""

    def __init__(self, source, max_fps: float = 0.0):
        super().__init__(name="capture", daemon=True)
        self.source, self.max_fps = source, max_fps
        self._cond = threading.Condition()
        self.index = -1
        self.frame: np.ndarray | None = None
        self.time = 0.0
        self.ended = False
        self.stopped = False
        self.read_ms: deque[float] = deque(maxlen=120)
        self.times: deque[float] = deque(maxlen=60)

    def run(self) -> None:
        while not self.stopped:
            t0 = time.perf_counter()
            frame = self.source.read()
            self.read_ms.append(1000 * (time.perf_counter() - t0))
            if frame is None:
                break
            with self._cond:
                self.frame, self.index, self.time = frame, self.index + 1, time.time()
                self.times.append(self.time)
                self._cond.notify_all()
            if self.max_fps:
                time.sleep(max(0.0, 1.0 / self.max_fps - (time.perf_counter() - t0)))
        with self._cond:
            self.ended = True
            self._cond.notify_all()

    def latest(self, after: int = -1, timeout: float = 0.5) -> tuple[int, np.ndarray | None, float]:
        """Newest frame with index > after, waiting up to `timeout` (returns the current one on timeout)."""
        with self._cond:
            self._cond.wait_for(lambda: self.index > after or self.ended or self.stopped, timeout=timeout)
            return self.index, self.frame, self.time

    @property
    def fps(self) -> float:
        t = list(self.times)
        return (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else 0.0

    def stop(self) -> None:
        self.stopped = True
        with self._cond:
            self._cond.notify_all()


# ---------------------------------------------------------------- blur gate
class AutoBlur:
    """Key frames must be sharp, but "sharp" depends on the camera and the scene: blur_score = 30 / (30 + Laplacian
    variance), so a plain, low-texture work area scores high even when in focus. The Mac webcam scored 0.50-0.54 in
    one session and 0.65-0.71 in another (higher = blurrier), above the 0.47 tuned on the phone videos, so every
    key frame was skipped.
    Threshold = rolling median of this camera's scores + margin, clamped to [floor, ceiling]; a fixed value
    (live_blur_threshold: <number>) turns this off."""

    def __init__(self, fixed: float | None = None, margin: float = 0.03, floor: float = 0.3,
                 ceiling: float = 0.9, window: int = 120, min_samples: int = 8):
        self.fixed, self.margin, self.floor, self.ceiling = fixed, margin, floor, ceiling
        self.scores: deque[float] = deque(maxlen=window)
        self.min_samples = min_samples

    def add(self, score: float) -> None:
        self.scores.append(float(score))

    @property
    def threshold(self) -> float:
        if self.fixed is not None:
            return float(self.fixed)
        if len(self.scores) < self.min_samples:
            return self.ceiling          # warming up: accept everything but motion blur
        return float(np.clip(np.median(self.scores) + self.margin, self.floor, self.ceiling))

    def sharp(self, score: float) -> bool:
        return float(score) <= self.threshold

    def percentiles(self) -> list[float]:
        if not self.scores:
            return []
        return [round(float(v), 3) for v in np.percentile(list(self.scores), [5, 50, 95])]


# ---------------------------------------------------------------- key-frame policy
def scene_thumb(frame: np.ndarray, roi_px=None, size=(64, 36)) -> np.ndarray:
    """Small grey thumbnail of the work area (whole frame without one) for the scene-change test."""
    if roi_px is not None:
        x1, y1, x2, y2 = (int(v) for v in roi_px)
        if x2 > x1 + 8 and y2 > y1 + 8:
            frame = frame[max(0, y1):y2, max(0, x1):x2]
    small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)


class KeyframePolicy:
    """Key frame due when
      - the work area changed since the last key frame (mean abs grey diff of a 64x36 thumbnail > scene_diff)
        or a track id appeared that was not seen in the last `track_memory` s: then every `min_interval` s
        for `settle_s` s (the hand leaves, the part settles, a sharp frame comes), or
      - `heartbeat` s passed since the last key frame (static scene)."""

    def __init__(self, min_interval: float = 0.5, heartbeat: float = 1.0, scene_diff: float = 6.0,
                 settle_s: float = 3.0, track_memory: float = 5.0):
        self.min_interval, self.heartbeat = float(min_interval), max(float(heartbeat), float(min_interval))
        self.scene_diff, self.settle_s, self.track_memory = float(scene_diff), float(settle_s), float(track_memory)
        self.last_submit = -1e9
        self.last_thumb: np.ndarray | None = None
        self.change_until = -1e9
        self.tracks: dict = {}
        self.last_diff = 0.0
        self.reasons: dict[str, int] = {}

    def observe(self, now: float, thumb: np.ndarray | None, track_ids) -> bool:
        """Feed every detected frame; returns True if it starts/extends a change window."""
        changed = False
        if thumb is not None and self.last_thumb is not None and thumb.shape == self.last_thumb.shape:
            self.last_diff = float(np.abs(thumb - self.last_thumb).mean())
            changed = self.last_diff > self.scene_diff
        new = [t for t in track_ids if t is not None and now - self.tracks.get(t, -1e9) > self.track_memory]
        for t in track_ids:
            if t is not None:
                self.tracks[t] = now
        if len(self.tracks) > 300:
            self.tracks = {k: v for k, v in self.tracks.items() if now - v < self.track_memory}
        if changed or (new and self.last_submit > -1e9):
            self.change_until = now + self.settle_s
            return True
        return False

    def due(self, now: float, interval: float | None = None) -> str | None:
        """'change' / 'heartbeat' / None. `interval` overrides the minimum interval (background learning)."""
        since = now - self.last_submit
        if since < (self.min_interval if interval is None else interval):
            return None
        if interval is not None or now <= self.change_until:
            return "change"
        if since >= self.heartbeat:
            return "heartbeat"
        return None

    def submitted(self, now: float, thumb: np.ndarray | None, reason: str | None = None) -> None:
        self.last_submit = now
        if thumb is not None:
            self.last_thumb = thumb
        if reason:
            self.reasons[reason] = self.reasons.get(reason, 0) + 1


# ---------------------------------------------------------------- overlays on later frames
def _iou(a, b) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def follow_overlays(objects: list[dict], key_detections: list[dict], current: list[dict],
                    min_iou: float = 0.3) -> list[dict]:
    """Analysis overlays come from a key frame ~1 s old. An overlay that sat on a tracked model detection
    (IoU >= min_iou in the key frame) moves by that track's displacement; others stay where they were."""
    now_by_track = {d["track_id"]: d["bbox"] for d in current if d.get("track_id") is not None}
    out = []
    for item in objects:
        best, best_iou = None, min_iou
        for det in key_detections:
            if det.get("track_id") is None:
                continue
            iou = _iou(item["bbox"], det["bbox"])
            if iou >= best_iou:
                best, best_iou = det, iou
        if best is None or best["track_id"] not in now_by_track:
            out.append(item)
            continue
        old, new = best["bbox"], now_by_track[best["track_id"]]
        dx = (new[0] + new[2] - old[0] - old[2]) / 2
        dy = (new[1] + new[3] - old[1] - old[3]) / 2
        moved = dict(item, bbox=[item["bbox"][0] + dx, item["bbox"][1] + dy, item["bbox"][2] + dx, item["bbox"][3] + dy])
        if item.get("polygon"):
            moved["polygon"] = (np.asarray(item["polygon"], dtype=float) + [dx, dy]).tolist()
        out.append(moved)
    return out
