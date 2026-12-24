"""Replay a video file or image folder as a "moving belt" and show when the belt would stop (simulated ESP).

Runs the real camera worker (threaded pipeline + analysis process, `--belt sim`) on isolated copies of the DB,
prototypes and cache under data/demo/belt/<name>/ (never data/hitl.db). A simulated user presses Resume at the
start and answers every stop `--answer-after` s later:
    --answer anyway   "Resume anyway", no answer (the freeze list must keep the same part from stopping again)
    --answer gt       like an operator, from the ground truth: Label it (cluster -> --new-class) on the new part,
                      Not a part on anything else (core/actions.py label_cluster / ignore_cluster), then Resume

    python scripts/belt_demo.py --source data/annotations/ezyZip-2 --seconds 90
    python scripts/belt_demo.py --source data/annotations/ezyZip-3 --weights data/weights/v4.pt

Reports: key-frame interval while the belt runs, first sighting -> stop command (ms), stops per minute, and
for annotated folders (YOLO labels next to the images) true / false stops: a stop is true if the trigger box
lies on a ground-truth part of --new-class (default long_friction_pin_3L, the part M0 never learned).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.belt_supervisor import send_command  # noqa: E402
from core.db import init_db  # noqa: E402


def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _gt_names(source: Path) -> list[str]:
    import yaml

    for path in (source / "data.yaml", source.parent / "data.yaml"):
        if path.exists():
            return list(yaml.safe_load(path.read_text()).get("names") or [])
    return []


def _gt_boxes(image: Path, class_index: int, width: int, height: int) -> list[list[float]] | None:
    label = image.parent.parent / "labels" / f"{image.stem}.txt"
    if not label.exists():
        return None
    boxes = []
    for line in label.read_text().splitlines():
        values = line.split()
        if values and int(values[0]) == class_index:
            pts = np.asarray(values[1:], dtype=float).reshape(-1, 2) * [width, height]
            boxes.append([*pts.min(axis=0), *pts.max(axis=0)])
    return boxes


def _on_gt(bbox, boxes) -> bool:
    cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    return any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in boxes)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default="data/annotations/ezyZip-2", help="video file or image folder")
    parser.add_argument("--weights", default="data/weights/m0.pt", help="model (default M0: the blue pin is new)")
    parser.add_argument("--new-class", default="long_friction_pin_3L", help="GT class that is really new")
    parser.add_argument("--seconds", type=float, default=90, help="replay duration (wall time)")
    parser.add_argument("--max-fps", type=float, default=15, help="playback speed of the file/folder")
    parser.add_argument("--answer-after", type=float, default=2.0, help="s after a stop until the answer + Resume")
    parser.add_argument("--answer", choices=["anyway", "gt"], default="gt",
                        help="gt: Label it / Not a part from the ground truth; anyway: Resume anyway (no answer)")
    parser.add_argument("--stop-on", choices=["fast", "surfaced_cluster"], help="override config belt.stop_on")
    parser.add_argument("--roi", help="work area x1,y1,x2,y2 normalised (default: whole frame)")
    parser.add_argument("--name", help="demo folder name (default: source name)")
    args = parser.parse_args(argv)

    source = Path(args.source)
    source = source if source.is_absolute() else ROOT / source
    name = args.name or source.stem
    base = ROOT / "data/demo/belt" / name
    if base.exists():
        shutil.rmtree(base)
    (base / "prototypes").mkdir(parents=True)
    shutil.copy2(ROOT / "data/prototypes/prototypes.npz", base / "prototypes/prototypes.npz")
    env = {**os.environ, "BRICKLOOP_DB": str(base / "hitl.db"), "BRICKLOOP_PROTOTYPES": str(base / "prototypes"),
           "BRICKLOOP_CACHE": str(base / "cache")}
    init_db(base / "hitl.db").close()
    os.environ.update({k: env[k] for k in ("BRICKLOOP_DB", "BRICKLOOP_PROTOTYPES", "BRICKLOOP_CACHE")})
    from core.config import load_config

    config = load_config()             # isolated paths (the answers below write there, never data/hitl.db)
    out = base / "live"

    from core.camera_worker import Source

    names = _gt_names(source)
    new_index = names.index(args.new_class) if args.new_class in names else None
    images = Source(str(source)).images if source.is_dir() else []

    def verdict_for(stop: dict) -> bool | None:
        """True: the trigger box lies on a GT part of --new-class; None: no ground truth."""
        if new_index is None or not images or stop.get("frame_idx") is None:
            return None
        import cv2

        image = images[int(stop["frame_idx"]) % len(images)]
        h, w = cv2.imread(str(image)).shape[:2]
        boxes = _gt_boxes(image, new_index, w, h)
        return None if boxes is None else _on_gt(stop["bbox"], boxes)

    def answer(stop: dict, verdict: bool | None) -> str:
        from core.actions import ignore_cluster, label_cluster

        cid = stop.get("cluster_id")
        if args.answer == "anyway" or verdict is None or cid is None:
            return "anyway"
        con = init_db(config["db_path"])
        try:
            if verdict:
                label_cluster(con, cid, stop["video"], new_class_name=args.new_class, config=config)
                return "label"
            ignore_cluster(con, cid, stop["video"], config=config)
            return "not a part"
        finally:
            con.close()
    command = [sys.executable, "-m", "core.camera_worker", "--source", str(source), "--loop", "--pipeline", "threaded",
               "--port", "-1", "--belt", "sim", "--max-fps", str(args.max_fps), "--out", str(out),
               "--weights", args.weights]
    if args.roi:
        command += ["--roi", args.roi]
    if args.stop_on:
        command += ["--belt-stop-on", args.stop_on]
    log = open(base / "worker.log", "w")
    print(f"[demo] {' '.join(command[2:])}\n[demo] isolated data in {base.relative_to(ROOT)}", flush=True)
    proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    status_path = out / "belt/status.json"
    timeline: list[dict] = []
    started = None
    try:
        deadline = time.time() + 180
        while time.time() < deadline:                  # analysis process ready: FastSAM / DINOv2 loaded
            status = _read(status_path)
            if status.get("frame_ok") and status.get("analysis_ok"):
                break
            if proc.poll() is not None:
                raise RuntimeError(f"worker exited: see {base / 'worker.log'}")
            time.sleep(0.2)
        else:
            raise RuntimeError("worker not ready after 180 s")
        send_command(out, "resume")
        started = time.time()
        print(f"[demo] analysis ready; Resume pressed. Replaying for {args.seconds:.0f} s…", flush=True)
        seen, resume_at, pending = 0, None, None
        while time.time() - started < args.seconds:
            status = _read(status_path)
            q = status.get("last_stop") or {}
            if q.get("n", 0) > seen:
                seen = q["n"]
                verdict = verdict_for(q)
                timeline.append({"t": round(time.time() - started, 1), **q, "true_stop": verdict})
                print(f"[demo] +{time.time() - started:5.1f} s STOP #{q['n']}: {q.get('kind')} cluster {q.get('cluster_id')} "
                      f"track {q.get('track_id')} key frame {q.get('frame_idx')} · first sighting -> stop "
                      f"{q.get('latency_ms', 0):.0f} ms · " + {True: "TRUE (new part)", False: "FALSE",
                                                                None: "no GT"}[verdict], flush=True)
                resume_at = time.time() + args.answer_after
                pending = q
            if resume_at is not None and time.time() >= resume_at and status.get("question") and pending:
                timeline[-1]["answer"] = how = answer(pending, timeline[-1]["true_stop"])
                pending = None
                send_command(out, "resume", force=how == "anyway")
                resume_at = None
                continue
            if status.get("state") == "STOPPED" and resume_at is None:
                resume_at = time.time() + args.answer_after     # heartbeat lost etc.
            if resume_at is not None and time.time() >= resume_at:
                send_command(out, "resume", force=True)        # no open question (heartbeat lost): Resume
                resume_at = None
            time.sleep(0.1)
    finally:
        (out / "stop.flag").touch()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.send_signal(signal.SIGTERM)
            proc.wait(timeout=10)
        log.close()

    # ---------------------------------------------------------------- report
    con = sqlite3.connect(base / "hitl.db")
    con.row_factory = sqlite3.Row
    events = [dict(r) for r in con.execute("SELECT * FROM belt_event ORDER BY id")]
    frames = [dict(r) for r in con.execute(
        "SELECT frame_idx, captured_at, image_path FROM frame WHERE source='camera' ORDER BY captured_at")]
    con.close()
    from datetime import datetime

    def ts(text):
        return datetime.fromisoformat(text).timestamp()

    # running periods: resume -> next stop / heartbeat_lost / end
    periods, start = [], None
    for e in events:
        if e["event"] == "resume":
            start = ts(e["time"])
        elif e["event"] in ("stop", "heartbeat_lost") and start is not None:
            periods.append((start, ts(e["time"])))
            start = None
    running_s = sum(b - a for a, b in periods)
    times = [ts(f["captured_at"]) for f in frames if f["captured_at"]]
    running_times = [t for t in times if any(a <= t <= b for a, b in periods)]
    gaps = [b - a for a, b in zip(running_times, running_times[1:]) if b - a < 5 and
            any(a >= p[0] and b <= p[1] for p in periods)]
    stops = [e for e in events if e["event"] == "stop" and (e["reason"] or "").startswith("new part")]

    verdicts = [stop.get("true_stop") for stop in timeline]
    n_false = sum(v is False for v in verdicts)
    half = args.seconds / 2
    false_halves = [sum(s.get("true_stop") is False and (s["t"] < half) == first for s in timeline)
                    for first in (True, False)]
    report = {
        "source": str(source.relative_to(ROOT) if source.is_relative_to(ROOT) else source), "weights": args.weights,
        "seconds": args.seconds, "max_fps": args.max_fps, "running_s": round(running_s, 1),
        "keyframes_analysed": len(frames),
        "keyframe_interval_running_s": {"median": round(float(np.median(gaps)), 3) if gaps else None,
                                        "p90": round(float(np.percentile(gaps, 90)), 3) if gaps else None,
                                        "n": len(gaps)},
        "stops": len(stops),
        "first_sighting_to_stop_ms": {
            "median": round(float(np.median([s["latency_ms"] for s in stops])), 1) if stops else None,
            "max": round(float(max(s["latency_ms"] for s in stops)), 1) if stops else None,
            "all": [s["latency_ms"] for s in stops]},
        "stops_per_min_running": round(len(stops) / (running_s / 60), 2) if running_s else None,
        "true_stops": sum(v is True for v in verdicts), "false_stops": n_false,
        "false_stops_per_min_running": round(n_false / (running_s / 60), 2) if running_s and any(
            v is not None for v in verdicts) else None,
        "false_stops_first_half_second_half": false_halves, "answer": args.answer,
        "heartbeat_lost": sum(e["event"] == "heartbeat_lost" for e in events),
        "timeline": [{k: s.get(k) for k in ("t", "n", "kind", "cluster_id", "track_id", "frame_idx", "bbox",
                                           "latency_ms", "sightings", "true_stop", "answer")} for s in timeline],
    }
    (base / "report.json").write_text(json.dumps(report, indent=1))
    print("\n[demo] report (" + str((base / "report.json").relative_to(ROOT)) + ")")
    for key in ("running_s", "keyframes_analysed", "keyframe_interval_running_s", "stops", "first_sighting_to_stop_ms",
                "stops_per_min_running", "true_stops", "false_stops", "false_stops_per_min_running",
                "false_stops_first_half_second_half", "heartbeat_lost"):
        value = report[key]
        if isinstance(value, dict) and "all" in value:
            value = {k: v for k, v in value.items() if k != "all"}
        print(f"  {key}: {value}")
    print(f"  stop frames + crops: {(out / 'belt/stops').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
