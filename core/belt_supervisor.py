"""Belt stop: stop the conveyor when the live camera sees a new part, so it can be labelled.

    BeltSupervisor   pure decision logic on key-frame results (no models, no I/O): which objects count, linking
                     sightings across key frames on a moving belt, the "fast" / "surfaced_cluster" rules, and the
                     freeze list (a part that stopped the belt never stops it again).
    BeltRuntime      used by core/camera_worker.py: owns the BeltController (or SimBeltController), feeds its
                     watchdog only while frames are really processed, executes dashboard commands
                     (<out>/belt/command.json), writes <out>/belt/status.json, saves the trigger frame + crop
                     (<out>/belt/stops/) and logs every start / stop / resume / heartbeat_lost in table belt_event.

Safety rules (also in docs/live_camera.md):
- the belt starts STOPPED; allow_run() is only called for a Resume command from the dashboard,
- Resume is refused while the new-part question of the last stop is unanswered (unless forced: "Resume anyway",
  logged), while the ESP is not connected and while the key-frame analysis is not running,
- heartbeats only while frames are processed (camera, YOLO and analysis alive); after heartbeat_lost_s without
  that the runtime also sends an explicit stop, and close() stops the belt (worker exit, exception, SIGTERM).
The emergency stop is hard-wired and never controlled by this software.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

DEFAULTS = {
    "enabled": False,
    "port": "",                    # "" = auto-detect the ESP8266, "sim" = SimBeltController (no hardware)
    "stop_on": "fast",             # "fast" | "surfaced_cluster"
    "fast_min_sightings": 2,       # fast: key frames with the same unknown part ...
    "fast_window_s": 1.0,          # ... within this many seconds
    "ignore_classes": [],          # class names that never stop the belt
    "stop_on_low_confidence": False,   # also stop on model detections below live_conf (LABELLED/LEARNING classes)
    "direction": "auto",           # belt direction in the image: auto | +x | -x | +y | -y
    "max_shift_per_s": 1.5,        # fastest part motion: share of the work area's long side per second
    "link_similarity": 0.80,       # combined DINOv2+HSV feature: same part in two key frames
    "freeze_similarity": 0.60,     # a sighting near a frozen part needs only this similarity
    "freeze_ttl_s": 8.0,           # a frozen part is forgotten after this long unseen
    "keyframe_interval": 0.4,      # s between key frames while the belt runs
    "blur_margin": 0.06,           # running belt: blur threshold = median blur while running + this
    "feed_timeout_s": 0.5,         # controller: no heartbeat if the last processed frame is older
    "heartbeat_lost_s": 1.0,       # runtime: explicit stop + heartbeat_lost event after this long
    "detector_timeout_s": 1.5,     # YOLO result older than this = detector stalled
    "analysis_timeout_s": 5.0,     # no message from the analysis process for this long = analysis stalled
    "novelty_drop_ratio": 1.0,     # key-frame "known count dropped" skip: off on a belt (parts leave the view)
}

EVENTS = ("start", "stop", "resume", "resume_refused", "heartbeat_lost")
BELT_EVENT_SQL = f"""
CREATE TABLE IF NOT EXISTS belt_event (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time TEXT NOT NULL,
    event TEXT NOT NULL CHECK (event IN ({",".join(repr(e) for e in EVENTS)})),
    reason TEXT,
    cluster_id INTEGER,
    track_id TEXT,
    detection_id INTEGER,
    frame_path TEXT,
    crop_path TEXT,
    model_version TEXT,
    session TEXT,
    latency_ms REAL,
    forced INTEGER NOT NULL DEFAULT 0
);
"""


def belt_config(config: dict) -> dict:
    """config['belt'] with defaults filled in."""
    return {**DEFAULTS, **(config.get("belt") or {})}


# ---------------------------------------------------------------- geometry
def _iou(a, b) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _centre(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def centre_inside(bbox, roi_px) -> bool:
    if roi_px is None:
        return True
    cx, cy = _centre(bbox)
    return roi_px[0] <= cx <= roi_px[2] and roi_px[1] <= cy <= roi_px[3]


def _unit(feature):
    if feature is None:
        return None
    v = np.asarray(feature, dtype=np.float32).ravel()
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else None


def _cos(a, b) -> float | None:
    if a is None or b is None or a.shape != b.shape:
        return None
    return float(np.dot(a, b))


# ---------------------------------------------------------------- decision logic
class BeltSupervisor:
    """Decides on each key-frame result whether the belt must stop.

    Counts only objects whose centre is inside the work area and that are
      - novel proposals (unknown: not a suggestion of any class; proposals matching the not-a-part memory or the
        learned background never reach the result, the analysis drops them), or
      - with stop_on_low_confidence: model detections below the display confidence of a non-AUTO class.
    Never counts: suggestions, model detections at display confidence, suppressed detections, AUTO classes,
    belt.ignore_classes, and parts on the freeze list."""

    def __init__(self, cfg: dict):
        self.cfg = {**DEFAULTS, **cfg}
        self.mode = str(self.cfg["stop_on"])
        if self.mode not in ("fast", "surfaced_cluster"):
            raise ValueError(f"belt.stop_on must be 'fast' or 'surfaced_cluster', not {self.mode!r}")
        self.ignore = set(self.cfg.get("ignore_classes") or [])
        self.pending: list[dict] = []
        self.frozen: list[dict] = []
        self.stopped_clusters: set = set()
        self._next = 1

    # -- which objects count
    def candidates(self, result: dict, roi_px=None, class_status: dict | None = None) -> list[dict]:
        out = []
        features = result.get("features") or []      # kept out of objects (they go to keyframe/detections JSON)
        for obj in result.get("objects") or []:
            if obj.get("kind") != "novel" or not centre_inside(obj["bbox"], roi_px):
                continue
            idx = obj.get("feature_idx")
            feature = features[idx] if isinstance(idx, int) and 0 <= idx < len(features) else obj.get("feature")
            out.append({"kind": "novel", "bbox": list(obj["bbox"]), "feature": _unit(feature),
                        "track_id": obj.get("track_id"), "cluster_id": obj.get("cluster_id"),
                        "detection_id": obj.get("detection_id"), "surfaced": bool(obj.get("surfaced")),
                        "class_name": None, "confidence": obj.get("confidence")})
        if self.cfg.get("stop_on_low_confidence"):
            status = class_status or {}
            for det in result.get("low_confidence") or []:
                name = det.get("class_name")
                if name in self.ignore or status.get(name, "AUTO") == "AUTO" or not centre_inside(det["bbox"], roi_px):
                    continue
                out.append({"kind": "low_confidence", "bbox": list(det["bbox"]), "feature": None,
                            "track_id": None if det.get("track_id") is None else f"det:{det['track_id']}",
                            "cluster_id": None, "detection_id": det.get("detection_id"), "surfaced": False,
                            "class_name": name, "confidence": det.get("confidence")})
        return out

    # -- linking across key frames
    def _scale(self, roi_px, size) -> float:
        if roi_px is not None:
            return max(roi_px[2] - roi_px[0], roi_px[3] - roi_px[1], 1.0)
        if size:
            return float(max(size))
        return 1000.0

    def moved_ok(self, prev, bbox, dt: float, scale: float) -> bool:
        """Can a part at `prev` be at `bbox` `dt` s later? Same place (IoU >= 0.3), or a shift along the belt
        direction of at most max_shift_per_s * scale * dt (plus half a part), with a similar size."""
        if _iou(prev, bbox) >= 0.3:
            return True
        pw, ph = prev[2] - prev[0], prev[3] - prev[1]
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if pw <= 0 or ph <= 0 or w <= 0 or h <= 0:
            return False
        ratio = (w * h) / (pw * ph)
        if not 0.4 <= ratio <= 2.5:
            return False
        (px, py), (cx, cy) = _centre(prev), _centre(bbox)
        dx, dy = cx - px, cy - py
        size = max(pw, ph, w, h)
        reach = float(self.cfg["max_shift_per_s"]) * scale * max(dt, 0.05) + 0.5 * size
        direction = str(self.cfg.get("direction") or "auto")
        if direction == "auto":
            return math.hypot(dx, dy) <= reach
        along, across = (dx, dy) if direction.endswith("x") else (dy, dx)
        if direction.startswith("-"):
            along = -along
        back = 0.25 * size            # segmentation jitter
        return -back <= along <= reach and abs(across) <= 0.5 * size + 0.02 * scale

    def _matches(self, obs: dict, entry: dict, now: float, scale: float, similarity: float) -> float | None:
        """Score (higher = better) if `obs` is the part of `entry`, else None."""
        if obs.get("track_id") is not None and obs["track_id"] in entry["track_ids"]:
            return 3.0
        dt = now - entry["last_seen"]
        if not self.moved_ok(entry["bbox"], obs["bbox"], dt, scale):
            return None
        sim = _cos(obs.get("feature"), entry.get("feature"))
        if sim is None:
            return 1.0 + _iou(entry["bbox"], obs["bbox"]) if _iou(entry["bbox"], obs["bbox"]) >= 0.3 else None
        return 1.0 + sim if sim >= similarity else None

    def _best(self, obs, entries, now, scale, similarity):
        best, best_score = None, None
        for entry in entries:
            score = self._matches(obs, entry, now, scale, similarity)
            if score is not None and (best_score is None or score > best_score):
                best, best_score = entry, score
        return best

    @staticmethod
    def _update(entry: dict, obs: dict, now: float) -> None:
        entry["bbox"] = obs["bbox"]
        entry["last_seen"] = now
        if obs.get("track_id") is not None:
            entry["track_ids"].add(obs["track_id"])
        if obs.get("feature") is not None:
            old = entry.get("feature")
            entry["feature"] = obs["feature"] if old is None else _unit(0.5 * old + 0.5 * obs["feature"])

    def freeze(self, entry: dict, now: float) -> None:
        self.frozen.append({"id": entry.get("id"), "track_ids": set(entry["track_ids"]), "bbox": entry["bbox"],
                            "feature": entry.get("feature"), "last_seen": now, "first_seen": now})

    def is_frozen(self, obs: dict, now: float, scale: float) -> dict | None:
        return self._best(obs, self.frozen, now, scale, float(self.cfg["freeze_similarity"]))

    def _expire(self, now: float) -> None:
        ttl = float(self.cfg["freeze_ttl_s"])
        self.frozen = [f for f in self.frozen if now - f["last_seen"] <= ttl]
        keep = 2 * float(self.cfg["fast_window_s"])
        self.pending = [p for p in self.pending if now - p["last_seen"] <= keep]

    # -- one key frame
    def observe(self, result: dict, running: bool, roi_px=None, class_status: dict | None = None) -> dict | None:
        """Feed one key-frame result (time = result['frame_time']). Returns the stop decision or None."""
        now = float(result.get("frame_time", result.get("time", time.time())))
        size = (result.get("width"), result.get("height")) if result.get("width") else None
        scale = self._scale(roi_px, size)
        self._expire(now)
        if not running:
            self.pending = []          # sightings while stopped never count after Resume
        decision = None
        claimed: set[int] = set()
        for obs in self.candidates(result, roi_px, class_status):
            frozen = self.is_frozen(obs, now, scale)
            if frozen is not None:
                self._update(frozen, obs, now)        # follow the frozen part along the belt
                continue
            if not running:
                continue
            entry = self._best(obs, [p for p in self.pending if id(p) not in claimed], now, scale,
                               float(self.cfg["link_similarity"]))
            if entry is None:
                entry = {"id": self._next, "track_ids": set(), "bbox": obs["bbox"], "feature": obs.get("feature"),
                         "first_seen": now, "last_seen": now, "sightings": []}
                self._next += 1
                self.pending.append(entry)
            self._update(entry, obs, now)
            claimed.add(id(entry))
            if not entry["sightings"] or entry["sightings"][-1] != now:
                entry["sightings"].append(now)
            entry["obs"] = obs
            if decision is not None:
                continue
            if self.mode == "fast":
                window = float(self.cfg["fast_window_s"])
                recent = [t for t in entry["sightings"] if now - t <= window + 1e-6]
                if len(recent) >= int(self.cfg["fast_min_sightings"]):
                    decision = entry
            elif obs["kind"] == "novel" and obs["surfaced"] and obs.get("cluster_id") is not None \
                    and obs["cluster_id"] not in self.stopped_clusters:
                decision = entry
        if decision is None:
            return None
        obs = decision["obs"]
        self.pending.remove(decision)
        self.freeze(decision, now)
        if obs.get("cluster_id") is not None:
            self.stopped_clusters.add(obs["cluster_id"])
        return {"kind": obs["kind"], "bbox": obs["bbox"], "track_id": obs.get("track_id"),
                "track_ids": sorted(map(str, decision["track_ids"])), "cluster_id": obs.get("cluster_id"),
                "detection_id": obs.get("detection_id"), "class_name": obs.get("class_name"),
                "confidence": obs.get("confidence"), "first_seen": decision["first_seen"], "frame_time": now,
                "sightings": len(decision["sightings"]), "mode": self.mode}


# ---------------------------------------------------------------- runtime (worker side)
def _atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=1, default=str))
    os.replace(tmp, path)


def ensure_belt_table(connection) -> None:
    connection.executescript(BELT_EVENT_SQL)
    connection.commit()


def question_answered(connection, question: dict | None) -> bool:
    """The new-part question of a stop is answered when its cluster is labelled / ignored, or its detection has a
    verified label or an active correction (Relabel, Not a part)."""
    if not question:
        return True
    cid, did = question.get("cluster_id"), question.get("detection_id")
    if cid is None and did is None:
        return True
    if cid is not None:
        row = connection.execute("SELECT status FROM novel_cluster WHERE id=?", (cid,)).fetchone()
        if row is not None and row[0] in ("labelled", "ignored"):
            return True
    if did is not None:
        if connection.execute("SELECT 1 FROM label WHERE detection_id=? AND verified=1", (did,)).fetchone():
            return True
        if connection.execute("SELECT 1 FROM correction WHERE detection_id=? AND undone=0", (did,)).fetchone():
            return True
    return False


class BeltRuntime:
    """The belt inside the camera worker. All methods are called from the worker's render loop thread."""

    def __init__(self, config: dict, out: Path, session: str, *, belt=None, db_path=None, model_name: str = "",
                 log=print, clock=time.time):
        from core.db import connect

        self.cfg = belt_config(config)
        self.out, self.session, self.model_name, self.log, self.clock = Path(out), session, model_name, log, clock
        self.dir = self.out / "belt"
        self.stops_dir = self.dir / "stops"
        self.stops_dir.mkdir(parents=True, exist_ok=True)
        self.status_path, self.command_path = self.dir / "status.json", self.dir / "command.json"
        self.command_path.unlink(missing_ok=True)   # a stale Resume from the last run never starts the belt
        self.supervisor = BeltSupervisor(self.cfg)
        self.connection = connect(db_path or config["db_path"])
        self.connection.execute("PRAGMA busy_timeout=5000")
        ensure_belt_table(self.connection)
        self.error = None
        self.belt = belt
        if self.belt is None:
            try:
                from core.belt_controller import make_belt
                self.belt = make_belt(self.cfg, log=log)
            except Exception as error:  # noqa: BLE001 - no ESP: the belt can never be allowed to run
                self.error = f"{type(error).__name__}: {error}"
                log(f"[belt] controller not available: {self.error}")
        self.state, self.reason, self.since = "STOPPED", "worker started", clock()
        self.question: dict | None = None
        self.last_stop: dict | None = None
        self.last_refusal: dict | None = None
        self.frame_ok, self.analysis_ok, self.why = False, False, "starting"
        self._last_ok = clock()
        self._last_status = 0.0
        self.keyframe_times: deque[float] = deque(maxlen=60)
        self.surface_requests: list[int] = []
        self.n_stops = 0
        self.closed = False
        if self.belt is not None:
            self.belt.stop("worker started: belt starts STOPPED")
        self.event("start", reason="worker started (belt STOPPED)" + (f"; controller error: {self.error}" if self.error else ""))
        self.write_status(force=True)

    # -- state
    @property
    def running(self) -> bool:
        return self.belt is not None and bool(self.belt.allowed) and self.state == "RUNNING"

    def event(self, event: str, **values) -> None:
        values.setdefault("model_version", self.model_name)
        values.setdefault("session", self.session)
        try:
            columns = ["time", "event"] + list(values)
            self.connection.execute(
                f"INSERT INTO belt_event({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})",
                [datetime.now().isoformat(timespec="milliseconds"), event, *values.values()])
            self.connection.commit()
        except Exception as error:  # noqa: BLE001 - logging must never block a stop
            self.log(f"[belt] could not log {event}: {error}")

    def _stop(self, reason: str, event: str = "stop", **values) -> None:
        if self.belt is not None:
            try:
                self.belt.stop(reason)
            except Exception as error:  # noqa: BLE001 - serial gone: the ESP stops the belt without heartbeats
                self.log(f"[belt] stop command failed: {error}")
        was = self.state
        self.state, self.reason, self.since = "STOPPED", reason, self.clock()
        if was == "RUNNING" or event != "stop" or values:
            self.event(event, reason=reason, **values)
        self.write_status(force=True)

    # -- per rendered frame
    def frame_processed(self, frame_ok: bool, analysis_ok: bool, why: str | None = None) -> None:
        """Every render-loop iteration. frame_ok: a new camera frame was processed and YOLO is fresh."""
        now = self.clock()
        self.frame_ok, self.analysis_ok = bool(frame_ok), bool(analysis_ok)
        self.why = why
        ok = self.frame_ok and self.analysis_ok
        if ok:
            self._last_ok = now
            if self.belt is not None:
                self.belt.feed()
        if self.state == "RUNNING" and self.belt is not None and not self.belt.allowed:
            # the controller stopped by itself (simulated ESP fail-safe)
            self._stop(self.belt.last_reason or "controller stopped", event="heartbeat_lost")
        elif self.state == "RUNNING" and now - self._last_ok > float(self.cfg["heartbeat_lost_s"]):
            self._stop(f"heartbeat lost: {why or 'frames not processed'}", event="heartbeat_lost")
        self.poll_commands()
        self.write_status()

    # -- commands from the dashboard
    def poll_commands(self) -> None:
        if not self.command_path.exists():
            return
        try:
            command = json.loads(self.command_path.read_text())
        except (OSError, ValueError):
            return                     # half-written: next loop
        self.command_path.unlink(missing_ok=True)
        cmd = command.get("cmd")
        if cmd == "stop":
            self._stop("manual stop (dashboard)", event="stop", forced=0)
        elif cmd == "resume":
            self.resume(force=bool(command.get("force")))

    def answered(self) -> bool:
        try:
            return question_answered(self.connection, self.question)
        except Exception:  # noqa: BLE001
            return False

    def resume(self, force: bool = False) -> bool:
        why = None
        if self.belt is None:
            why = f"ESP not connected ({self.error})"
        elif not self.analysis_ok:
            why = f"key-frame analysis not running ({self.why or 'not ready'}): the belt could not stop on new parts"
        elif not self.frame_ok:
            why = f"camera frames not processed ({self.why or 'no frames'})"
        elif self.question and not force and not self.answered():
            why = "answer the new-part question first (or Resume anyway)"
        if why:
            self.last_refusal = {"time": self.clock(), "why": why}
            self.event("resume_refused", reason=why, forced=int(force))
            self.log(f"[belt] resume refused: {why}")
            self.write_status(force=True)
            return False
        unanswered = bool(self.question) and not self.answered()
        q = self.question or {}
        self.belt.allow_run()
        self.state, self.since = "RUNNING", self.clock()
        self.reason = "resume anyway (question unanswered)" if unanswered else "resumed"
        self._last_ok = self.clock()
        self.event("resume", reason=self.reason, forced=int(unanswered), cluster_id=q.get("cluster_id"),
                   detection_id=q.get("detection_id"), track_id=q.get("track_id"))
        self.question = None
        self.last_refusal = None
        self.write_status(force=True)
        return True

    # -- per key-frame result
    def on_result(self, result: dict, roi_px=None, class_status: dict | None = None) -> dict | None:
        if not result:
            return None
        self.keyframe_times.append(float(result.get("frame_time", result.get("time", 0.0))))
        decision = self.supervisor.observe(result, self.running, roi_px=roi_px, class_status=class_status)
        if decision is None:
            return None
        self.stop_for_part(decision, result)
        return decision

    def stop_for_part(self, decision: dict, result: dict) -> None:
        t_stop = self.clock()
        what = f"cluster {decision['cluster_id']}" if decision.get("cluster_id") is not None else \
            (decision.get("class_name") or decision["kind"])
        reason = f"new part ({what}, track {decision.get('track_id')}, {decision['sightings']} sightings)"
        if self.belt is not None:
            try:
                self.belt.stop(reason)          # first: everything else can wait
            except Exception as error:  # noqa: BLE001
                self.log(f"[belt] stop command failed: {error}")
        self.state, self.reason, self.since = "STOPPED", reason, t_stop
        # first sighting -> stop command: scene time between the sightings + wall time since the trigger frame
        captured = float(result.get("captured_at", result.get("frame_time", t_stop)))
        latency_ms = 1000 * ((decision["frame_time"] - decision["first_seen"]) + max(0.0, t_stop - captured))
        self.n_stops += 1
        frame_path, crop_path = self._snapshot(result, decision["bbox"])
        self.question = {
            "n": self.n_stops, "time": t_stop, "kind": decision["kind"], "cluster_id": decision.get("cluster_id"),
            "detection_id": decision.get("detection_id"), "track_id": decision.get("track_id"),
            "class_name": decision.get("class_name"), "bbox": decision["bbox"], "frame_path": frame_path,
            "crop_path": crop_path, "image_path": result.get("image_path"), "video": result.get("video"),
            "frame_idx": result.get("frame_idx"), "frame_id": result.get("frame_id"),
            "latency_ms": round(latency_ms, 1), "sightings": decision["sightings"], "mode": decision["mode"],
            "first_seen": decision["first_seen"]}
        self.last_stop = dict(self.question)
        if decision.get("cluster_id") is not None:
            self.surface_requests.append(int(decision["cluster_id"]))
            try:   # open the new-part question (a user answer is never overwritten)
                self.connection.execute("UPDATE novel_cluster SET status='asked' WHERE id=? AND status NOT IN "
                                        "('labelled','ignored')", (int(decision["cluster_id"]),))
                self.connection.commit()
            except Exception as error:  # noqa: BLE001
                self.log(f"[belt] could not open the question: {error}")
        self.event("stop", reason=reason, cluster_id=decision.get("cluster_id"), track_id=decision.get("track_id"),
                   detection_id=decision.get("detection_id"), frame_path=frame_path, crop_path=crop_path,
                   latency_ms=round(latency_ms, 1))
        self.log(f"[belt] STOP {reason}: {latency_ms:.0f} ms after the first sighting")
        self.write_status(force=True)

    def _snapshot(self, result: dict, bbox) -> tuple[str | None, str | None]:
        """Frozen trigger frame (box drawn) + crop -> <out>/belt/stops/."""
        try:
            import cv2

            image = cv2.imread(str(result.get("image_path") or ""))
            if image is None:
                return None, None
            stem = f"{self.session}_{self.n_stops:03d}_kf{result.get('frame_idx')}"
            h, w = image.shape[:2]
            x1, y1, x2, y2 = (int(round(v)) for v in bbox)
            pad = max(12, int(0.15 * max(x2 - x1, y2 - y1)))
            crop = image[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
            crop_path = self.stops_dir / f"{stem}_crop.jpg"
            if crop.size:
                cv2.imwrite(str(crop_path), crop)
            marked = image.copy()
            cv2.rectangle(marked, (x1, y1), (x2, y2), (0, 0, 255), max(2, w // 400))
            frame_path = self.stops_dir / f"{stem}_frame.jpg"
            cv2.imwrite(str(frame_path), marked, [cv2.IMWRITE_JPEG_QUALITY, 90])
            return str(frame_path), str(crop_path) if crop.size else None
        except Exception as error:  # noqa: BLE001
            self.log(f"[belt] could not save the stop frame: {error}")
            return None, None

    # -- status for the dashboard
    def keyframe_interval(self) -> float | None:
        t = sorted(self.keyframe_times)
        if len(t) < 2:
            return None
        return float(np.median(np.diff(t)))

    def status(self) -> dict:
        belt = self.belt.status() if self.belt is not None else {}
        interval = self.keyframe_interval()
        return {"time": self.clock(), "pid": os.getpid(), "state": self.state, "reason": self.reason,
                "since": self.since, "connected": bool(belt.get("connected")), "port": belt.get("port"),
                "simulated": bool(belt.get("simulated")), "esp_state": belt.get("esp_state"),
                "heartbeats": belt.get("heartbeats"), "error": self.error, "stop_on": self.supervisor.mode,
                "frame_ok": self.frame_ok, "analysis_ok": self.analysis_ok, "why": self.why,
                "question": self.question, "answered": self.answered() if self.question else None,
                "last_stop": self.last_stop, "last_refusal": self.last_refusal, "stops": self.n_stops,
                "frozen_parts": len(self.supervisor.frozen),
                "keyframe_interval_s": None if interval is None else round(interval, 3)}

    def write_status(self, force: bool = False) -> None:
        now = self.clock()
        if not force and now - self._last_status < 0.25:
            return
        self._last_status = now
        try:
            _atomic_json(self.status_path, self.status())
        except OSError:
            pass

    def close(self, reason: str = "worker exited") -> None:
        """Always stop the belt (try/finally of the worker loop, SIGTERM, exceptions)."""
        if self.closed:
            return
        self.closed = True
        self._stop(f"shutdown: {reason}", event="stop", forced=0)
        if self.belt is not None:
            try:
                self.belt.close()
            except Exception:  # noqa: BLE001
                pass
        status = self.status()
        status.update({"state": "STOPPED", "worker_running": False, "reason": f"shutdown: {reason}"})
        try:
            _atomic_json(self.status_path, status)
        except OSError:
            pass
        try:
            self.connection.close()
        except Exception:  # noqa: BLE001
            pass


def send_command(out: str | Path, cmd: str, force: bool = False) -> None:
    """Dashboard -> worker: {"cmd": "stop"|"resume", "force"}; the worker consumes it within ~0.2 s."""
    _atomic_json(Path(out) / "belt" / "command.json", {"cmd": cmd, "force": bool(force), "time": time.time()})
