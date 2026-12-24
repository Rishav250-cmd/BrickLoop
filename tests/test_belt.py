"""Belt stop (core/belt_supervisor.py, core/belt_controller.py), all simulated: no ESP8266, no models except in
the worker tests at the end (YOLO only, analysis off)."""

import json
import sqlite3
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from core.belt_controller import SimBeltController
from core.belt_supervisor import BeltRuntime, BeltSupervisor, question_answered, send_command
from core.db import init_db


def _feature(seed: int, noise: float = 0.0, rng_seed: int = 0) -> list[float]:
    """Unit vector; `noise` = relative size of a random perturbation (cosine to the clean one ~ 1/sqrt(1+noise²))."""
    v = np.random.default_rng(seed).normal(size=512)
    v /= np.linalg.norm(v)
    if noise:
        n = np.random.default_rng(1000 + rng_seed).normal(size=512)
        v = v + noise * n / np.linalg.norm(n)
    return (v / np.linalg.norm(v)).tolist()


def _result(t: float, objects: list[dict], *, image: str | None = None, frame_idx: int = 0, **extra) -> dict:
    features = []
    for obj in objects:
        if "feature" in obj:
            obj["feature_idx"] = len(features)
            features.append(obj.pop("feature"))
    return {"frame_time": t, "captured_at": t, "time": t, "objects": objects, "features": features,
            "width": 1280, "height": 720, "image_path": image, "frame_idx": frame_idx, "video": "camera-test", **extra}


def _novel(x: float, feature, track="proposal:1", cluster=None, detection=None, y: float = 300, w: float = 60,
           h: float = 30, **extra) -> dict:
    return {"kind": "novel", "bbox": [x, y, x + w, y + h], "feature": feature, "track_id": track,
            "cluster_id": cluster, "detection_id": detection, "surfaced": False, "confidence": 0.4, **extra}


class Clock:
    def __init__(self, t: float = 1000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def env(tmp_path):
    db = tmp_path / "hitl.db"
    init_db(db).close()
    image = tmp_path / "kf.jpg"
    cv2.imwrite(str(image), np.full((720, 1280, 3), 90, np.uint8))
    clock = Clock()
    belt = SimBeltController(thread=False, log=lambda m: None)
    config = {"db_path": str(db), "belt": {"enabled": True, "port": "sim"}}
    runtime = BeltRuntime(config, tmp_path / "live", "test", belt=belt, model_name="v4", log=lambda m: None,
                          clock=clock)
    runtime.frame_processed(True, True)
    yield SimpleNamespace(runtime=runtime, belt=belt, clock=clock, image=str(image), db=db, tmp=tmp_path,
                          con=sqlite3.connect(db))
    runtime.close("test end")


def _events(db) -> list[tuple]:
    con = sqlite3.connect(db)
    try:
        return con.execute("SELECT event, reason, cluster_id, detection_id, latency_ms, forced FROM belt_event "
                           "ORDER BY id").fetchall()
    finally:
        con.close()


def _cluster(con, status="pending") -> int:
    cur = con.execute("INSERT INTO novel_cluster(n_members, example_detection_ids, status) VALUES (1, '[]', ?)",
                      (status,))
    con.commit()
    return int(cur.lastrowid)


# ---------------------------------------------------------------- start state
def test_belt_starts_stopped_and_never_runs_by_itself(env):
    assert env.runtime.state == "STOPPED" and not env.belt.allowed
    assert [c[1] for c in env.belt.commands] == ["S"]                 # only an explicit stop at startup
    for i in range(5):
        env.clock.t += 0.4
        env.runtime.frame_processed(True, True)
        env.runtime.on_result(_result(env.clock.t, [_novel(100 + 40 * i, _feature(1))], image=env.image))
    assert not env.belt.allowed and "G" not in [c[1] for c in env.belt.commands]
    assert _events(env.db)[0][0] == "start"


# ---------------------------------------------------------------- fast rule
def test_new_part_in_work_area_stops_within_two_keyframes(env):
    rt = env.runtime
    assert rt.resume()
    assert env.belt.allowed and rt.state == "RUNNING"
    t0 = env.clock.t
    # the part moves 80 px along the belt between key frames; FastSAM proposals get a new track id each time
    first = rt.on_result(_result(t0, [_novel(100, _feature(7), track="proposal:1", detection=11)], image=env.image))
    assert first is None and env.belt.allowed
    env.clock.t = t0 + 0.4 + 0.25                 # second key frame at +0.4 s, its analysis took 250 ms
    second = rt.on_result(_result(t0 + 0.4, [_novel(180, _feature(7, 0.1, 1), track="proposal:2", detection=12)],
                                  image=env.image, frame_idx=6), roi_px=[0, 0, 1280, 720])
    assert second is not None and second["sightings"] == 2
    assert not env.belt.allowed and rt.state == "STOPPED" and rt.reason.startswith("new part")
    q = rt.question
    assert q["detection_id"] == 12 and q["track_id"] == "proposal:2"
    assert q["latency_ms"] == pytest.approx(650, abs=1)            # first sighting -> stop command
    assert Path(q["frame_path"]).exists() and Path(q["crop_path"]).exists()
    stop = [e for e in _events(env.db) if e[0] == "stop"][-1]
    assert stop[3] == 12 and stop[4] == pytest.approx(650, abs=1)
    status = json.loads((env.tmp / "live/belt/status.json").read_text())
    assert status["state"] == "STOPPED" and status["question"]["detection_id"] == 12 and status["answered"] is False


def test_one_sighting_or_slow_second_sighting_does_not_stop(env):
    rt = env.runtime
    rt.resume()
    t0 = env.clock.t
    assert rt.on_result(_result(t0, [_novel(100, _feature(3))], image=env.image)) is None
    # second sighting 1.6 s later: outside fast_window_s (1.0)
    assert rt.on_result(_result(t0 + 1.6, [_novel(140, _feature(3), track="proposal:9")], image=env.image)) is None
    assert env.belt.allowed


def test_part_outside_work_area_does_not_stop(env):
    rt = env.runtime
    rt.resume()
    roi = [400, 0, 1280, 720]
    for i in range(4):
        assert rt.on_result(_result(env.clock.t + 0.4 * i, [_novel(100 + 20 * i, _feature(5))], image=env.image),
                            roi_px=roi) is None
    assert env.belt.allowed


def test_two_different_parts_are_not_linked(env):
    rt = env.runtime
    rt.resume()
    t0 = env.clock.t
    assert rt.on_result(_result(t0, [_novel(100, _feature(1), track="proposal:1")], image=env.image)) is None
    # different look far away: a new part, its first sighting
    assert rt.on_result(_result(t0 + 0.4, [_novel(900, _feature(2), track="proposal:2", y=600)],
                                image=env.image)) is None
    assert env.belt.allowed


def test_direction_rejects_backward_jump():
    sup = BeltSupervisor({"direction": "+x"})
    prev = [100, 300, 160, 330]
    assert sup.moved_ok(prev, [200, 300, 260, 330], 0.4, 1280)        # forward along the belt
    assert sup.moved_ok(prev, [95, 302, 155, 332], 0.4, 1280)         # jitter
    assert not sup.moved_ok(prev, [20, 300, 80, 330], 0.4, 1280)      # backwards
    assert not sup.moved_ok(prev, [200, 500, 260, 530], 0.4, 1280)    # across the belt


# ---------------------------------------------------------------- after resume
def test_same_part_after_resume_does_not_stop_again(env):
    rt = env.runtime
    rt.resume()
    t = env.clock.t
    rt.on_result(_result(t, [_novel(100, _feature(7), detection=1)], image=env.image))
    assert rt.on_result(_result(t + 0.4, [_novel(160, _feature(7, 0.1, 1), track="proposal:2", detection=2)],
                                image=env.image)) is not None
    # belt stopped: the part sits still; the analysis keeps seeing it
    for i in range(3):
        t += 0.4
        assert rt.on_result(_result(t + 0.4, [_novel(160, _feature(7, 0.1, 10 + i), track="proposal:3")],
                                    image=env.image)) is None
    env.clock.t = t + 1
    assert rt.resume(force=True)                                      # "Resume anyway", logged
    assert _events(env.db)[-1][0] == "resume" and _events(env.db)[-1][5] == 1
    # the same part rides on: new track ids, slightly different look -> frozen, no second stop
    for i in range(6):
        t += 0.4
        assert rt.on_result(_result(t + 0.4, [_novel(220 + 70 * i, _feature(7, 0.4, 20 + i),
                                                     track=f"proposal:{10 + i}")], image=env.image)) is None
    assert env.belt.allowed and rt.n_stops == 1
    # a different new part still stops the belt
    t += 0.4
    rt.on_result(_result(t, [_novel(100, _feature(8), track="proposal:50", y=500)], image=env.image))
    assert rt.on_result(_result(t + 0.4, [_novel(170, _feature(8, 0.1, 3), track="proposal:51", y=500)],
                                image=env.image)) is not None
    assert rt.n_stops == 2 and not env.belt.allowed


# ---------------------------------------------------------------- what never stops
def test_not_a_part_and_suppressed_objects_do_not_stop(env):
    """A proposal answered "Not a part" (ignore memory) or matching the learned background is dropped by the
    key-frame analysis (fate 'not a part' / 'background', test_live_fates), so it never reaches the result as a
    novel object; a model detection answered "Not a part" comes back suppressed."""
    rt = env.runtime
    rt.resume()
    for i in range(5):
        result = _result(env.clock.t + 0.4 * i, [
            {"kind": "model", "bbox": [100 + 30 * i, 300, 160 + 30 * i, 330], "class_name": "beam_1x5_yellow",
             "confidence": 0.9, "track_id": 4, "suppressed": True},
            {"kind": "suggestion", "bbox": [500, 300, 560, 330], "class_name": "black_gear", "confidence": 0.8}],
            image=env.image, fates=[{"stage": "not a part", "bbox": [700, 300, 760, 330], "kept": False},
                                    {"stage": "background", "bbox": [800, 300, 860, 330], "kept": False}])
        assert rt.on_result(result) is None
    assert env.belt.allowed


def test_auto_class_never_stops_even_at_low_confidence(env):
    env.runtime.close()
    con = env.con
    con.execute("INSERT INTO part_class(name, status) VALUES ('black_gear', 'LABELLED')")
    con.commit()
    belt = SimBeltController(thread=False, log=lambda m: None)
    config = {"db_path": str(env.db), "belt": {"enabled": True, "port": "sim", "stop_on_low_confidence": True,
                                                 "ignore_classes": ["red_gear"]}}
    rt = BeltRuntime(config, env.tmp / "live2", "t2", belt=belt, log=lambda m: None, clock=env.clock)
    rt.frame_processed(True, True)
    rt.resume()
    status = {"friction_pin_2L": "AUTO", "black_gear": "LABELLED", "red_gear": "LABELLED"}
    t = env.clock.t
    for i in range(4):   # AUTO class (model at display confidence and below it) and an ignored class
        result = _result(t + 0.4 * i, [{"kind": "model", "bbox": [100, 300, 160, 330], "class_name": "friction_pin_2L",
                                        "confidence": 0.95, "track_id": 3, "suppressed": False}], image=env.image,
                         low_confidence=[{"class_name": "friction_pin_2L", "confidence": 0.3, "track_id": 5,
                                          "bbox": [300 + 40 * i, 300, 360 + 40 * i, 330]},
                                         {"class_name": "red_gear", "confidence": 0.3, "track_id": 6,
                                          "bbox": [700, 300, 760, 330]}])
        assert rt.on_result(result, class_status=status) is None
    assert belt.allowed
    # control: a low-confidence detection of a LABELLED class does stop (stop_on_low_confidence)
    for i in range(2):
        decision = rt.on_result(_result(t + 2 + 0.4 * i, [], image=env.image, low_confidence=[
            {"class_name": "black_gear", "confidence": 0.3, "track_id": 9, "bbox": [500, 300, 560, 330]}]),
            class_status=status)
    assert decision is not None and decision["kind"] == "low_confidence" and not belt.allowed
    rt.close()


def test_surfaced_cluster_mode_stops_once_per_cluster(env):
    sup = BeltSupervisor({"stop_on": "surfaced_cluster"})
    pending = _result(0.0, [_novel(100, _feature(1), cluster=4)])
    assert sup.observe(pending, running=True) is None
    surfaced = _result(0.4, [_novel(140, _feature(1), cluster=4, surfaced=True)])
    assert sup.observe(surfaced, running=True)["cluster_id"] == 4
    again = _result(5.0, [_novel(900, _feature(1, 0.1), cluster=4, surfaced=True, y=600)])
    assert sup.observe(again, running=True) is None


# ---------------------------------------------------------------- resume rules
def test_resume_refused_before_the_answer(env):
    rt, con = env.runtime, env.con
    cid = _cluster(con)
    rt.resume()
    t = env.clock.t
    rt.on_result(_result(t, [_novel(100, _feature(2), cluster=cid, detection=None)], image=env.image))
    rt.on_result(_result(t + 0.4, [_novel(160, _feature(2), cluster=cid, track="proposal:2")], image=env.image))
    assert not env.belt.allowed and rt.question["cluster_id"] == cid
    assert con.execute("SELECT status FROM novel_cluster WHERE id=?", (cid,)).fetchone()[0] == "asked"  # question open
    assert rt.surface_requests == [cid]
    assert not rt.resume()
    send_command(env.tmp / "live", "resume")                         # the dashboard button: same rule
    rt.frame_processed(True, True)
    assert not env.belt.allowed and rt.last_refusal and "answer" in rt.last_refusal["why"]
    assert [e[0] for e in _events(env.db)].count("resume_refused") == 2
    con.execute("UPDATE novel_cluster SET status='labelled' WHERE id=?", (cid,))   # Label it
    con.commit()
    assert question_answered(con, rt.question)
    send_command(env.tmp / "live", "resume")
    rt.frame_processed(True, True)
    assert env.belt.allowed and rt.state == "RUNNING" and rt.question is None
    resume = _events(env.db)[-1]
    assert resume[0] == "resume" and resume[2] == cid and resume[5] == 0


def test_answer_on_detection_counts(env):
    con = env.con
    frame = con.execute("INSERT INTO frame(video, frame_idx, image_path) VALUES ('camera-x', 1, 'x.jpg')").lastrowid
    did = con.execute("INSERT INTO detection(frame_id, confidence, bbox, source) VALUES (?, 0.5, '[0,0,1,1]', 'model')",
                      (frame,)).lastrowid
    con.commit()
    q = {"detection_id": did, "cluster_id": None}
    assert not question_answered(con, q)
    con.execute("INSERT INTO correction(detection_id, kind) VALUES (?, 'not-a-part')", (did,))   # Not a part
    con.commit()
    assert question_answered(con, q)


def test_resume_refused_without_analysis_or_frames(env):
    rt = env.runtime
    rt.frame_processed(True, False, "key-frame analysis off")
    assert not rt.resume() and "analysis" in rt.last_refusal["why"]
    rt.frame_processed(False, True, "camera frozen")
    assert not rt.resume() and "camera" in rt.last_refusal["why"]
    assert not env.belt.allowed


def test_manual_stop_command(env):
    rt = env.runtime
    rt.resume()
    send_command(env.tmp / "live", "stop")
    rt.frame_processed(True, True)
    assert not env.belt.allowed and rt.reason == "manual stop (dashboard)"


# ---------------------------------------------------------------- heartbeats / fail-safe
def test_heartbeats_only_while_frames_are_processed():
    belt = SimBeltController(thread=False, log=lambda m: None, feed_timeout=0.5, failsafe_s=1.0)
    belt.allow_run(now=0.0)
    t = 0.0
    while t < 2.0:                        # frames processed: heartbeat every 0.2 s
        belt.feed(t)
        belt.tick(t)
        t = round(t + 0.05, 2)
    beats = belt.heartbeats
    assert beats >= 7 and belt.allowed
    while t < 2.45:                       # camera frozen: still within feed_timeout
        belt.tick(t)
        t = round(t + 0.05, 2)
    assert belt.allowed
    frozen_at = belt.heartbeats
    while t < 4.0:
        belt.tick(t)
        t = round(t + 0.05, 2)
    assert belt.heartbeats <= frozen_at + 1                 # no heartbeats without processed frames
    assert not belt.allowed and belt.esp_failsafe_trips == 1 and "fail-safe" in belt.last_reason


def test_runtime_stops_and_logs_heartbeat_lost_when_frames_stop(env):
    rt = env.runtime
    rt.resume()
    for _ in range(3):
        env.clock.t += 0.3
        rt.frame_processed(False, True, "camera frozen: no new frame")
    assert rt.state == "RUNNING"            # 0.9 s
    env.clock.t += 0.3
    rt.frame_processed(False, True, "camera frozen: no new frame")
    assert rt.state == "STOPPED" and not env.belt.allowed
    event = _events(env.db)[-1]
    assert event[0] == "heartbeat_lost" and "camera frozen" in event[1]


def test_real_controller_sends_heartbeats_only_when_fed(monkeypatch):
    """BeltController with a fake serial port: 'H' only while feed() is called."""
    import core.belt_controller as bc

    class FakeSerial:
        def __init__(self, *a, **k):
            self.written, self.is_open = [], True

        def reset_input_buffer(self):
            pass

        def write(self, data):
            self.written.append(data)

        def readline(self):
            threading.Event().wait(0.01)
            return b""

        def close(self):
            self.is_open = False

    fake = SimpleNamespace(Serial=FakeSerial)
    monkeypatch.setitem(sys.modules, "serial", fake)
    real_sleep = bc.time.sleep
    monkeypatch.setattr(bc.time, "sleep", lambda s: real_sleep(min(s, 0.01)))
    belt = bc.BeltController("fake", heartbeat_s=0.05, feed_timeout=0.2)
    try:
        belt.allow_run()
        end = bc.time.monotonic() + 0.4
        while bc.time.monotonic() < end:
            belt.feed()
            threading.Event().wait(0.01)
        fed_beats = belt.ser.written.count(b"H")
        assert fed_beats >= 4
        threading.Event().wait(0.6)                   # no feed for 0.6 s (> feed_timeout)
        later = belt.ser.written.count(b"H")
        assert later - fed_beats <= 5                 # only within the 0.2 s grace
        threading.Event().wait(0.3)
        assert belt.ser.written.count(b"H") == later
    finally:
        belt.close()
    assert belt.ser.written[-1] == b"S"


def test_close_stops_the_belt_on_exception(env):
    rt = env.runtime
    rt.resume()
    with pytest.raises(RuntimeError):
        try:
            raise RuntimeError("worker crashed")
        finally:
            rt.close("exception")
    assert not env.belt.allowed
    assert _events(env.db)[-1][0] == "stop" and "shutdown" in _events(env.db)[-1][1]
    status = json.loads((env.tmp / "live/belt/status.json").read_text())
    assert status["state"] == "STOPPED" and status["worker_running"] is False


# ---------------------------------------------------------------- the worker process (YOLO only)
FRAMES = Path(__file__).resolve().parents[1] / "data/annotations/ezyZip-2/train/images"


def _worker_env(tmp_path):
    from core.camera_worker import resolve_model_path
    from core.config import load_config

    config = load_config(resolve_device=False)
    if not FRAMES.exists() or not resolve_model_path(None, config).exists():
        pytest.skip("needs data/annotations/ezyZip-2 and the deployed model")
    frames = tmp_path / "frames"
    frames.mkdir()
    for path in sorted(FRAMES.glob("*.jpg"))[:6]:
        (frames / path.name).symlink_to(path)
    config["db_path"] = str(tmp_path / "hitl.db")
    config["cache_dir"] = str(tmp_path / "cache")
    return config, frames


def test_worker_exception_stops_belt(tmp_path, monkeypatch):
    """An exception inside the worker loop: the belt is stopped in finally and the stop is logged."""
    import core.camera_worker as cw

    config, frames = _worker_env(tmp_path)
    out = tmp_path / "live"
    calls = {"n": 0}
    real_draw = cw.draw

    def failing_draw(*a, **k):
        calls["n"] += 1
        if calls["n"] == 4:
            raise RuntimeError("boom in the render loop")
        return real_draw(*a, **k)

    monkeypatch.setattr(cw, "draw", failing_draw)
    args = cw.parse_args(["--source", str(frames), "--loop", "--analysis", "off", "--out", str(out),
                          "--belt", "sim", "--max-frames", "50"])
    with pytest.raises(RuntimeError, match="boom"):
        cw.run(args, config)
    status = json.loads((out / "belt/status.json").read_text())
    assert status["state"] == "STOPPED" and status["worker_running"] is False and "shutdown" in status["reason"]
    events = [e[0] for e in _events(tmp_path / "hitl.db")]
    assert events[0] == "start" and events[-1] == "stop"


def test_worker_exit_stops_belt_and_refuses_resume_without_analysis(tmp_path):
    import subprocess

    from core.config import PROJECT_ROOT

    config, frames = _worker_env(tmp_path)
    out = tmp_path / "live"
    send_command(out, "resume")             # stale command from an earlier run: must never start the belt
    env = {**__import__("os").environ, "BRICKLOOP_DB": str(tmp_path / "hitl.db"), "BRICKLOOP_CACHE": str(tmp_path / "cache")}
    proc = subprocess.Popen([sys.executable, "-m", "core.camera_worker", "--source", str(frames), "--loop",
                             "--analysis", "off", "--out", str(out), "--belt", "sim", "--max-fps", "10"],
                            cwd=PROJECT_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        import time

        deadline = time.time() + 120
        status_path = out / "belt/status.json"
        while time.time() < deadline and not (status_path.exists() and json.loads(status_path.read_text()).get("frame_ok")):
            time.sleep(0.2)
        assert status_path.exists(), proc.stdout.read() if proc.poll() is not None else "no belt status"
        send_command(out, "resume")
        time.sleep(1.0)
        status = json.loads(status_path.read_text())
        assert status["state"] == "STOPPED" and "analysis" in status["last_refusal"]["why"]
        proc.terminate()                    # SIGTERM: the worker exits through its finally
        proc.wait(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
    status = json.loads((out / "belt/status.json").read_text())
    assert status["state"] == "STOPPED" and status["worker_running"] is False
    events = [e[0] for e in _events(tmp_path / "hitl.db")]
    assert events[0] == "start" and "resume_refused" in events and events[-1] == "stop" and "resume" not in events
