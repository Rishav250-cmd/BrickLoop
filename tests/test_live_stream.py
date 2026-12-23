"""Live camera display pipeline: MJPEG stream endpoint, drop-old analysis queue, key-frame policy, blur gate,
overlay following. No models are loaded."""

import json
import queue
import threading
import time
import urllib.request

import numpy as np
import pytest

from core.live_pipeline import AutoBlur, KeyframePolicy, LatestQueue, follow_overlays, scene_thumb
from core.live_stream import BOUNDARY, StreamHub, StreamServer


# ---------------------------------------------------------------- stream endpoint
@pytest.fixture
def server():
    hub = StreamHub()
    srv = StreamServer(hub, port=0)
    yield srv
    srv.close()


def test_stream_endpoint_serves_new_frames_as_multipart_jpeg(server):
    hub = server.hub
    frames = [b"\xff\xd8frame-%d\xff\xd9" % i for i in range(3)]

    def publish():
        for data in frames:
            time.sleep(0.1)
            hub.publish(data)
    threading.Thread(target=publish, daemon=True).start()
    with urllib.request.urlopen(server.url + "/stream", timeout=5) as response:
        assert response.headers["Content-Type"] == f"multipart/x-mixed-replace; boundary={BOUNDARY}"
        buffer = b""
        while buffer.count(b"\xff\xd9") < 3:
            chunk = response.read1(4096)
            assert chunk, "stream closed early"
            buffer += chunk
    parts = [p for p in buffer.split(f"--{BOUNDARY}\r\n".encode()) if p]
    bodies = [p.split(b"\r\n\r\n", 1)[1].rstrip(b"\r\n") for p in parts]
    assert bodies[:3] == frames               # every new frame, in order, once
    assert all(b"Content-Type: image/jpeg" in p for p in parts[:3])


def test_status_and_latest_frame_endpoints(server):
    hub = server.hub
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(server.url + "/frame.jpg", timeout=5)
    assert error.value.code == 503            # no frame yet
    hub.publish(b"jpeg-bytes")
    hub.set_status({"running": True, "fps": 25.0})
    assert urllib.request.urlopen(server.url + "/frame.jpg", timeout=5).read() == b"jpeg-bytes"
    status = json.loads(urllib.request.urlopen(server.url + "/status", timeout=5).read())
    assert status == {"running": True, "fps": 25.0}
    assert server.url.startswith("http://127.0.0.1:")
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(server.url + "/nope", timeout=5)
    assert error.value.code == 404


def test_busy_port_moves_to_the_next_one(server):
    other = StreamServer(StreamHub(), port=server.port, tries=5)
    try:
        assert other.port != server.port and server.port < other.port <= server.port + 4
    finally:
        other.close()


# ---------------------------------------------------------------- analysis queue
def test_latest_queue_drops_older_key_frames():
    jobs = LatestQueue()
    try:
        for i in range(5):                    # the analysis process is busy: nobody reads
            jobs.put({"frame_idx": i})
        assert jobs.get(timeout=2) == {"frame_idx": 4}   # only the newest is analysed
        assert jobs.dropped == 4 and jobs.put_count == 5
        with pytest.raises(queue.Empty):
            jobs.get(timeout=0.2)
        assert jobs.put({"frame_idx": 5}) == 0           # empty queue: nothing dropped
        assert jobs.get(timeout=2)["frame_idx"] == 5
    finally:
        jobs.close()


def _consume(q, out):
    time.sleep(1.0)                           # busy with a long key frame
    seen = []
    while True:
        try:
            item = q.get(timeout=0.5)
        except queue.Empty:
            break
        seen.append(item)
    out.put(seen)


def test_latest_queue_across_processes_keeps_only_newest():
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    jobs, out = LatestQueue(ctx), ctx.Queue()
    worker = ctx.Process(target=_consume, args=(jobs.queue, out))
    worker.start()
    try:
        for i in range(10):
            jobs.put(i)
            time.sleep(0.02)
        assert out.get(timeout=20) == [9]
        assert jobs.dropped == 9
    finally:
        worker.join(5)
        jobs.close()


# ---------------------------------------------------------------- key-frame policy and blur gate
def test_keyframe_policy_heartbeat_change_and_new_track():
    policy = KeyframePolicy(min_interval=0.5, heartbeat=2.0, scene_diff=6.0, settle_s=3.0)
    still = np.full((36, 64), 100, np.float32)
    assert not policy.observe(0.0, still, [1])   # track 1 is already there at the start
    assert policy.due(0.0) == "heartbeat"     # first key frame
    policy.submitted(0.0, still, "heartbeat")
    for t in (0.6, 1.0, 1.9):                 # static scene: only the slow heartbeat
        policy.observe(t, still, [1])
        assert policy.due(t) is None
    policy.observe(2.1, still, [1])
    assert policy.due(2.1) == "heartbeat"
    policy.submitted(2.1, still)
    changed = still + 20                       # a part is put down
    assert policy.observe(2.3, changed, [1])
    assert policy.due(2.3) is None            # < min_interval since the last key frame
    assert policy.due(2.7) == "change"
    policy.submitted(2.7, changed)
    policy.observe(3.2, changed, [1])
    assert policy.due(3.2) == "change"        # still inside the settle window: every 0.5 s
    policy.submitted(3.2, changed)
    assert policy.due(5.2) == "change"        # the change at 2.3 s keeps key frames coming until 5.3 s
    policy.submitted(5.2, changed)
    assert policy.due(5.8) is None and policy.due(7.0) is None   # window over: back to the heartbeat
    assert policy.due(7.3) == "heartbeat"
    policy.submitted(7.3, changed)
    assert policy.observe(7.4, changed, [1, 7])   # new track id = new object
    assert policy.due(7.85) == "change"
    assert policy.due(7.9, interval=0.4) == "change"   # background learning: fixed interval


def test_scene_thumb_uses_the_work_area():
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[:, :640] = 255                       # left half white
    assert scene_thumb(frame, [0, 0, 640, 720]).mean() == pytest.approx(255)
    assert scene_thumb(frame).mean() == pytest.approx(127.5, abs=3)


def test_auto_blur_threshold_follows_the_camera():
    gate = AutoBlur(margin=0.03, floor=0.3, ceiling=0.65, min_samples=8)
    assert gate.threshold == 0.65             # warming up
    for score in [0.50, 0.51, 0.52, 0.53, 0.50, 0.51, 0.52, 0.53, 0.54, 0.51]:
        gate.add(score)
    assert gate.threshold == pytest.approx(np.median([0.50, 0.51, 0.52, 0.53, 0.50, 0.51, 0.52, 0.53, 0.54, 0.51]) + 0.03)
    assert gate.sharp(0.52) and not gate.sharp(0.60)   # the webcam's normal frames pass, motion blur does not
    assert AutoBlur(fixed=0.47).threshold == 0.47


def test_overlays_follow_their_track():
    key_dets = [{"track_id": 5, "bbox": [100, 100, 200, 140]}]
    current = [{"track_id": 5, "bbox": [130, 110, 230, 150]}]       # moved +30, +10
    on_track = {"kind": "suggestion", "bbox": [105, 100, 195, 140], "polygon": [[105, 100], [195, 140]]}
    elsewhere = {"kind": "novel", "bbox": [400, 400, 450, 450]}
    moved, still = follow_overlays([on_track, elsewhere], key_dets, current)
    assert moved["bbox"] == [135, 110, 225, 150] and moved["polygon"] == [[135, 110], [225, 150]]
    assert still == elsewhere
    assert follow_overlays([on_track], key_dets, [])[0] == on_track   # track gone: stays put
