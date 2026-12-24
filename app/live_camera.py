"""Dashboard "Live camera" tab: start/stop the camera worker, show its output, and answer it.

The worker (core/camera_worker.py) runs in its own process and writes data/live/latest/*. This tab
- shows frame.jpg ~4x per second in a fragment (only that part re-runs)
- shows a "New part found" banner when the worker surfaces a novelty cluster (Label it / Not a part / Later)
- "Freeze frame": the latest analysed key frame with numbered objects; per object Confirm / Relabel /
  Not a part, "Confirm all", "Mark missed part", "Fix similar"
Every answer goes through core/actions.py, core/corrections.py and core/live.py (audit trail, click counter,
prototype memory); the worker reloads prototypes/suppressions, so the next frames already show the fix.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from core import live
from core.actions import defer_cluster, ignore_cluster, label_cluster
from core.colors import color_for
from core.config import PROJECT_ROOT
from core.corrections import confirm_detection, fix_similar

LIVE_DIR = Path(os.environ.get("BRICKLOOP_LIVE_DIR") or PROJECT_ROOT / "data/live")   # override: isolated runs
PROFILE = os.environ.get("BRICKLOOP_PROFILE") == "1"   # worker --profile + log every view render (display fps)
NEW_CLASS = "➕ new class…"
KIND_COLOUR = {"model": None, "suggestion": None, "novel": (255, 255, 255)}


# ---------------------------------------------------------------- worker process
def _worker_pid() -> int | None:
    """PID of the running camera worker (stored in a file so it survives Streamlit reruns)."""
    pid_file = LIVE_DIR / "worker.pid"
    try:
        pid = int(pid_file.read_text().strip())
        os.kill(pid, 0)
    except (OSError, ValueError):
        pid_file.unlink(missing_ok=True)
        return None
    try:  # reap if it was our child and has exited (a zombie still answers kill 0)
        done, _ = os.waitpid(pid, os.WNOHANG)
        if done == pid:
            pid_file.unlink(missing_ok=True)
            return None
    except ChildProcessError:
        pass
    return pid


def _stream_port(config) -> int:
    """First free port from config live_stream_port (the worker also moves on if it is taken meanwhile)."""
    from core.live_stream import port_free

    base = int(config.get("live_stream_port", 8765))
    return next((p for p in range(base, base + 10) if port_free(p)), base)


def _start_worker(source: str, loop: bool, record: int, novelty: bool, config: dict | None = None,
                  weights: str | None = None) -> None:
    """Spawn the worker (never on a plain rerun: only from the Start button, and only if none is alive)."""
    if _worker_pid() is not None:
        return
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    (LIVE_DIR / "stop.flag").unlink(missing_ok=True)
    port = _stream_port(config or {})
    (LIVE_DIR / "worker.port").write_text(str(port))
    (LIVE_DIR / "latest" / "status.json").unlink(missing_ok=True)   # no stale "running" from the last session
    command = [sys.executable, "-m", "core.camera_worker", "--source", source, "--out", str(LIVE_DIR),
               "--pipeline", "threaded", "--port", str(port)]
    if PROFILE:
        command.append("--profile")
    if loop:
        command.append("--loop")
    if record:
        command += ["--record", str(record)]
    if not novelty:
        command += ["--analysis", "off"]
    if not source.isdigit() and "://" not in source:
        command += ["--max-fps", "15"]  # files/folders: play at about camera speed
    if debug_on():
        command.append("--debug")
    if weights:
        command += ["--weights", weights]    # preview of a candidate: not deployed
    if PROFILE:
        (LIVE_DIR / "profile").mkdir(parents=True, exist_ok=True)
    log = open(LIVE_DIR / "worker.log", "w")
    process = subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True, env={**os.environ, "BRICKLOOP_T0": str(time.time())})
    (LIVE_DIR / "worker.pid").write_text(str(process.pid))


def _stop_worker(pid: int) -> None:
    (LIVE_DIR / "stop.flag").touch()
    for _ in range(50):
        if _worker_pid() is None:
            return
        time.sleep(0.1)
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass
    (LIVE_DIR / "worker.pid").unlink(missing_ok=True)


def debug_on() -> bool:
    return bool(live.read_json(LIVE_DIR / "control.json").get("debug", False))


def _set_debug(value: bool) -> None:
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    (LIVE_DIR / "control.json").write_text(json.dumps({"debug": bool(value)}))


# ---------------------------------------------------------------- helpers
def _crop(image_path: str, bbox, pad: int = 12):
    image = cv2.imread(str(image_path))
    if image is None:
        return None
    x1, y1, x2, y2 = (int(v) for v in (json.loads(bbox) if isinstance(bbox, str) else bbox))
    h, w = image.shape[:2]
    crop = image[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) if crop.size else None


def _classes(connection):
    rows = connection.execute("SELECT id, name, status FROM part_class ORDER BY name").fetchall()
    return {row["name"]: int(row["id"]) for row in rows}, {int(row["id"]): row["name"] for row in rows}


def _after_action(connection, message: str | None = None) -> None:
    from core.propagation import propagate

    live.assign_splits(connection)
    propagate(connection)          # carry the answer along its track (~0.2 s for all sessions)
    if message:
        st.session_state["camera_message"] = message
    st.rerun()


def _class_choice(container, key: str, names: list[str], default: str | None):
    options = names + [NEW_CLASS]
    index = options.index(default) if default in options else len(options) - 1
    choice = container.selectbox("Class", options, index=index, key=f"{key}_sel", label_visibility="collapsed")
    new_name = container.text_input("New class name", key=f"{key}_new", placeholder="new class name",
                                    label_visibility="collapsed")
    return choice, new_name


def _resolve_class(connection, choice: str, new_name: str) -> int:
    if choice == NEW_CLASS:
        return live.class_id_for(connection, new_name)
    return live.class_id_for(connection, choice)


def _object_state(connection, detection_id: int | None) -> str | None:
    if detection_id is None:
        return None
    label = connection.execute(
        """SELECT c.name FROM label l JOIN part_class c ON c.id=l.class_id
           WHERE l.detection_id=? AND l.verified=1 ORDER BY l.id DESC LIMIT 1""", (detection_id,)).fetchone()
    if label:
        return f"✓ {label['name']}"
    correction = connection.execute(
        "SELECT kind FROM correction WHERE detection_id=? AND undone=0 ORDER BY id DESC LIMIT 1",
        (detection_id,)).fetchone()
    if correction and correction["kind"] == "not-a-part":
        return "✗ not a part"
    return None


def _session_clusters(connection, config, video: str) -> list[dict]:
    """Surfaced ('asked') clusters of this camera session, with example crops."""
    state = live.read_json(Path(config["cache_dir"]) / video / "novel_clusters.json")
    clusters = [c for c in state.get("clusters", []) if isinstance(c.get("id"), int) and c["id"] > 0]
    if not clusters:
        return []
    marks = ",".join("?" for _ in clusters)
    status = {int(r["id"]): r["status"] for r in connection.execute(
        f"SELECT id, status FROM novel_cluster WHERE id IN ({marks})", [c["id"] for c in clusters])}
    surfaced = []
    for cluster in clusters:
        if status.get(cluster["id"]) != "asked":
            continue
        ids = [int(v) for v in cluster.get("member_ids", []) if isinstance(v, (int, float))]
        ids = ids[-60:]  # recent members; spread examples over them
        examples = []
        if ids:
            rows = connection.execute(
                f"""SELECT d.id, d.bbox, f.image_path, f.frame_idx FROM detection d JOIN frame f ON f.id=d.frame_id
                    WHERE d.id IN ({','.join('?' for _ in ids)}) ORDER BY f.frame_idx""", ids).fetchall()
            step = max(1, len(rows) // 6)
            examples = rows[::step][:6]
        later = connection.execute("SELECT MAX(time) FROM events WHERE cluster_id=? AND action='later'",
                                   (cluster["id"],)).fetchone()[0]
        surfaced.append({"id": cluster["id"], "n_members": int(cluster.get("n_members", 0)),
                         "n_frames": len(set(cluster.get("frame_indices", []))), "examples": examples,
                         "deferred": later is not None})
    return sorted(surfaced, key=lambda c: (c["deferred"], -c["n_members"]))


@st.cache_resource(show_spinner="Loading FastSAM + DINOv2 for the missed part…")
def _missed_part_models(device: str):
    from ultralytics import FastSAM

    from core.embedder import Embedder

    return FastSAM(live.fastsam_weights()), Embedder("dinov2", device=device)


# ---------------------------------------------------------------- live view
STREAM_HTML = """
<div style="position:relative;width:100%;height:{height}px;background:#111;border-radius:6px;overflow:hidden">
  <img id="v" crossorigin="anonymous" src="{url}/stream?w={pid}"
       style="width:100%;height:100%;object-fit:contain;display:block"/>
  <div id="m" style="position:absolute;top:8px;left:10px;color:#ddd;font:13px sans-serif">connecting to the camera…</div>
</div>
<script>
const img = document.getElementById("v"), msg = document.getElementById("m");
let tries = 0;
img.onerror = () => {{                       // worker still starting (server not up yet): retry
  msg.style.display = "block"; msg.textContent = "waiting for the camera worker…";
  setTimeout(() => {{ img.src = "{url}/stream?w={pid}&r=" + (++tries); }}, 400);
}};
setInterval(() => {{ if (img.naturalWidth > 0) msg.style.display = "none"; }}, 200);
</script>
"""


def _stream_url(status: dict) -> str:
    if status.get("stream_url"):
        return status["stream_url"]
    try:
        return f"http://127.0.0.1:{int((LIVE_DIR / 'worker.port').read_text())}"
    except (OSError, ValueError):
        return "http://127.0.0.1:8765"


def _live_panel(connection, config):
    """Controls + video + status in one fragment: Start / Stop / Debug re-run only this part of the page."""
    import streamlit.components.v1 as components

    pid = _worker_pid()
    cols = st.columns([3, 1, 1, 1, 1, 1, 1])
    source = cols[0].text_input("Source", value="0", key="camera_source",
                                help="0 = Mac camera, a video file, an image folder, or an RTSP/HTTP URL")
    loop = cols[1].checkbox("Loop file", value=True, key="camera_loop")
    novelty = cols[2].checkbox("Find new parts", value=bool(config.get("live_novelty", True)), key="camera_novelty")
    debug = cols[3].checkbox("Debug", value=False, key="camera_debug",
                             help="draw every proposal with its fate (why kept / dropped) and hidden detections")
    if debug != debug_on():
        _set_debug(debug)
    record = cols[4].number_input("Record N", min_value=0, value=0, step=5, key="camera_record",
                                  help="0 = off; saves every Nth raw frame to data/live/raw/<session>/")
    current = Path(str(config.get("current_model") or config["weights"])).name
    options = [f"deployed ({current})"] + sorted(p.name for p in (PROJECT_ROOT / "data/weights").glob("*.pt") if p.name != current)
    model_choice = st.selectbox("Model", options, key="camera_model", disabled=pid is not None,
                                help="Another model runs as a PREVIEW (camera_worker --weights) for a visual check: "
                                     "nothing is deployed, current_model is not changed")
    weights = None if model_choice.startswith("deployed") else f"data/weights/{model_choice}"
    if cols[5].button("Start", disabled=pid is not None, type="primary", width="stretch"):
        st.session_state["camera_started_at"] = time.time()
        _start_worker(source.strip(), loop, int(record), novelty, config, weights)
        pid = _worker_pid()
    if cols[6].button("Stop", disabled=pid is None, width="stretch"):
        _stop_worker(pid)
        pid = None
        st.session_state["camera_page_running"] = False
    if pid is None:
        st.session_state["camera_page_running"] = False
    mode = st.radio("Video", ["Stream", "File fallback"], horizontal=True, key="camera_video_mode",
                    label_visibility="collapsed",
                    help="Stream = MJPEG from the worker (smooth). File fallback = frame.jpg re-read ~4x per second.")
    left, right = st.columns([4, 1])
    status = live.read_json(LIVE_DIR / "latest" / "status.json")
    with left:
        if pid is not None and mode == "Stream":
            components.html(STREAM_HTML.format(url=_stream_url(status), pid=pid, height=560), height=570)
        elif pid is not None:
            st.fragment(run_every=0.25)(_file_view)(pid)
        else:
            frame = LIVE_DIR / "latest" / "frame.jpg"
            if frame.exists():
                st.caption("last frame")
                st.image(str(frame), width="stretch")
    with right:
        st.fragment(run_every=1.5 if pid is not None else None)(_status_view)(pid)


def _file_view(pid: int | None):
    """Fallback display: frame.jpg (the worker writes it ~4x per second)."""
    t_render = time.time()
    frame = LIVE_DIR / "latest" / "frame.jpg"
    if not frame.exists():
        st.caption("waiting for the first frame…")
        return
    try:
        data = frame.read_bytes()
        st.image(data, width="stretch")
        if PROFILE:
            shown = live.read_json(LIVE_DIR / "latest" / "detections.json").get("frame")
            with open(LIVE_DIR / "profile" / "display.jsonl", "a") as log_file:
                log_file.write(json.dumps({"t": t_render, "render_ms": round(1000 * (time.time() - t_render), 1),
                                           "frame": shown, "kb": round(len(data) / 1024, 1)}) + "\n")
    except Exception:  # noqa: BLE001 - replaced mid-read; next tick shows it
        pass


def _status_view(pid: int | None):
    """Status panel, refreshed every 1.5 s. Triggers ONE full page rerun when the worker becomes running (so the
    banner / Freeze frame appear) and when a new cluster is surfaced (banner with its form)."""
    status = live.read_json(LIVE_DIR / "latest" / "status.json")
    age = time.time() - float(status.get("time", 0))
    running = bool(status.get("running")) and age <= 3
    analysis = status.get("analysis") or {}
    if running and analysis.get("state") == "ready" and not st.session_state.get("camera_page_running"):
        st.session_state["camera_page_running"] = True
        st.rerun(scope="app")
    surfaced = tuple(sorted(analysis.get("surfaced_clusters") or []))
    if running and surfaced and not set(surfaced) <= set(st.session_state.get("camera_seen_surfaced", ())):
        st.session_state["camera_seen_surfaced"] = tuple(sorted(set(surfaced) | set(st.session_state.get("camera_seen_surfaced", ()))))
        st.rerun(scope="app")
    if not running:
        if status.get("error") and not status.get("running"):
            st.error(status["error"])
        elif pid is not None:
            waited = time.time() - float(st.session_state.get("camera_started_at", time.time()))
            st.info(f"starting the camera… {waited:.0f} s")
        else:
            st.warning("camera not running")
        log = LIVE_DIR / "worker.log"
        if pid is None and log.exists() and log.stat().st_size:
            with st.expander("worker log"):
                st.code(log.read_text()[-3000:])
        return
    state = status.get("state", "running")
    if status.get("preview"):
        st.warning(f"PREVIEW of {status.get('model_name')}: not deployed")
    if state == "running":
        st.success(f"running · {status.get('fps', 0):.0f} fps")
    else:
        st.info(status.get("error") or f"{state}…")
    st.caption(f"camera {status.get('capture_fps', 0):.0f} fps · model {status.get('detect_fps', 0):.0f} fps "
               f"({status.get('detect_ms', 0):.0f} ms) · stream clients {status.get('stream_clients', '—')}")
    st.caption(f"model **{status.get('model_name')}** on {status.get('device')} · imgsz {status.get('imgsz')} · "
               f"conf {status.get('conf')}")
    if analysis:
        a_state = analysis.get("state", "ready")
        if a_state in ("starting", "loading"):
            st.info("loading analysis… (FastSAM, DINOv2, prototypes)")
        elif a_state == "error":
            st.error(f"analysis: {analysis.get('error')}")
        blur, threshold = analysis.get("blur"), analysis.get("blur_threshold")
        sharp = blur is not None and threshold is not None and blur <= threshold
        st.caption(f"key frames **{analysis.get('analyses', 0)}** · {analysis.get('last_ms', 0):.0f} ms · "
                   f"blur {blur if blur is not None else '—'} / {threshold}"
                   + (" auto" if analysis.get("blur_auto") else "") + (" (sharp)" if sharp else " (blurred: skipped)")
                   + f" · skipped {analysis.get('skipped_blur', 0)} · replaced {analysis.get('queue_dropped', 0)}")
        st.caption(f"new-part clusters: {len(analysis.get('surfaced_clusters') or [])} surfaced, "
                   f"{analysis.get('pending_clusters', 0)} pending · hidden {status.get('hidden', 0)}")
        background = analysis.get("background") or {}
        if background.get("learning_remaining"):
            st.info(f"Learning background… {background['learning_remaining']} key frames left")
        else:
            st.caption(f"background: {background.get('features', 0)} objects learned, "
                       f"{background.get('suppressed_detections', 0)} model detections suppressed")
        last = analysis.get("dropped_last") or {}
        if last:
            st.caption("proposals dropped, last key frame: " + " · ".join(f"{k} {v}" for k, v in sorted(last.items())))
        if analysis.get("last_error"):
            st.error(analysis["last_error"])
    if status.get("work_area"):
        st.caption(f"work area {status['work_area']} · {status.get('outside_roi', 0)} detections outside (grey)")
    counts = status.get("counts") or {}
    if counts:
        st.markdown("**Parts in view**")
        for name, n in sorted(counts.items(), key=lambda kv: -kv[1]):
            st.markdown(f"<span style='color:rgb{color_for(name)}'>■</span> {name}: **{n}**",
                        unsafe_allow_html=True)
        st.caption(f"total {sum(counts.values())}")


def _render_banner(connection, config, video: str):
    clusters = _session_clusters(connection, config, video)
    if not clusters:
        return
    show_deferred = st.session_state.get("camera_show_deferred", False)
    active = [c for c in clusters if not c["deferred"]]
    deferred = [c for c in clusters if c["deferred"]]
    names, _ = _classes(connection)
    if len(active) > 1:
        if st.button(f"Not a part — all {len(active)} shown", key="camera_ignore_all",
                     help="Background objects (box dividers, logo, shadows): ignore every cluster shown below"):
            for cluster in active:
                ignore_cluster(connection, cluster["id"], video, config=config)
            _after_action(connection, f"Ignored {len(active)} clusters")
    for cluster in active + (deferred if show_deferred else []):
        cid = cluster["id"]
        with st.container(border=True):
            st.markdown(f"#### 🆕 New part found · cluster {cid}" + (" (later)" if cluster["deferred"] else ""))
            st.caption(f"{cluster['n_members']} sightings over {cluster['n_frames']} key frames")
            cols = st.columns(6)
            for col, row in zip(cols, cluster["examples"]):
                crop = _crop(row["image_path"], row["bbox"])
                if crop is not None:
                    col.image(crop, caption=f"key frame {row['frame_idx']}", width="stretch")
            with st.form(f"camera_cluster_{cid}"):
                a, b = st.columns(2)
                choice, new_name = _class_choice(a, f"camera_cluster_{cid}", sorted(names), None)
                b.caption("Pick an existing class, or choose “➕ new class…” and type a name (e.g. black_gear).")
                c1, c2, c3 = st.columns(3)
                label_click = c1.form_submit_button("Label it", type="primary")
                ignore_click = c2.form_submit_button("Not a part")
                later_click = c3.form_submit_button("Later")
            if label_click:
                try:
                    if choice == NEW_CLASS:
                        result = label_cluster(connection, cid, video, new_class_name=new_name, config=config)
                    else:
                        result = label_cluster(connection, cid, video, class_id=names[choice], config=config)
                    _after_action(connection, f"Cluster {cid}: verified {result['n_items']} detections, "
                                              f"added {result['prototypes_added']} prototypes")
                except ValueError as error:
                    st.error(str(error))
            elif ignore_click:
                result = ignore_cluster(connection, cid, video, config=config)
                _after_action(connection, f"Cluster {cid} ignored ({result['n_items']} sightings)")
            elif later_click:
                defer_cluster(connection, cid, cluster["n_members"])
                _after_action(connection)
    if deferred:
        st.checkbox(f"Show {len(deferred)} deferred cluster(s)", key="camera_show_deferred")


# ---------------------------------------------------------------- frozen frame
def _numbered_image(frozen: dict, objects: list[dict]):
    image = cv2.imread(frozen["image_path"])
    if image is None:
        return None
    scale = max(0.6, image.shape[1] / 1400)
    for n, obj in enumerate(objects, 1):
        rgb = (255, 255, 255) if obj["kind"] == "novel" else color_for(obj.get("class_name"))
        bgr = tuple(int(c) for c in rgb[::-1])
        if obj.get("polygon"):
            pts = np.asarray(obj["polygon"], dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(image, [pts], True, bgr, 2 if obj["kind"] == "model" else 1, cv2.LINE_AA)
        x1, y1, x2, y2 = (int(v) for v in obj["bbox"])
        if not obj.get("polygon"):
            cv2.rectangle(image, (x1, y1), (x2, y2), bgr, 2)
        cx, cy = x1, max(int(18 * scale), y1)
        cv2.circle(image, (cx, cy), int(15 * scale), (0, 0, 0), -1)
        cv2.circle(image, (cx, cy), int(15 * scale), bgr, 2)
        text = str(n)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, 2)
        cv2.putText(image, text, (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale,
                    (255, 255, 255), 2, cv2.LINE_AA)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _render_frozen(connection, config, frozen: dict, debug: bool):
    video, frame_idx = frozen["video"], frozen["frame_idx"]
    objects = [o for o in frozen["objects"] if debug or not o.get("suppressed")]
    names, labels = _classes(connection)
    sorted_names = sorted(names)
    st.markdown(f"#### Frozen key frame {frame_idx} · {len(objects)} objects")
    top = st.columns([1, 1, 1, 3])
    pending = [(o["detection_id"], o["class_id"]) for o in objects
               if o["kind"] in {"model", "suggestion"} and o.get("detection_id") and o.get("class_id")
               and not o.get("suppressed") and _object_state(connection, o["detection_id"]) is None]
    if top[0].button(f"Confirm all ({len(pending)})", disabled=not pending, type="primary", key="camera_confirm_all"):
        n = live.confirm_all(connection, pending, config=config)
        _after_action(connection, f"Confirmed {n} objects in key frame {frame_idx}")
    if top[1].button("Unfreeze", key="camera_unfreeze"):
        st.session_state.pop("camera_frozen", None)
        st.rerun()
    if top[2].button("Undo last", key="camera_undo"):
        if live.undo_last(connection, config=config):
            _after_action(connection, "Last correction undone")
    image = _numbered_image(frozen, objects)
    if image is not None:
        st.image(image, width="stretch")

    similar = st.session_state.get("camera_similar")
    if similar and similar.get("ids"):
        with st.container(border=True):
            st.markdown(f"**{len(similar['ids'])} similar unverified detections in this session** "
                        f"(still `{similar['old_name']}`, similarity ≥ 0.85)")
            a, b = st.columns(2)
            if a.button(f"Fix all similar → {similar['new_name']}", key="camera_fix_similar"):
                fix_similar(connection, similar["detection_id"], similar["class_id"], config=config,
                            ids=similar["ids"])
                st.session_state.pop("camera_similar", None)
                _after_action(connection, f"Relabelled {len(similar['ids'])} similar detections")
            if b.button("Dismiss", key="camera_dismiss_similar"):
                st.session_state.pop("camera_similar", None)
                st.rerun()

    for n, obj in enumerate(objects, 1):
        did = obj.get("detection_id")
        if did is None:
            continue
        state = _object_state(connection, did)
        kind = {"model": "model", "suggestion": "suggestion (few-shot)", "novel": "unknown object"}[obj["kind"]]
        shown = obj.get("class_name") or "?"
        with st.form(f"camera_obj_{frozen['frame_id']}_{did}", border=True):
            cols = st.columns([1, 3, 3, 1, 1, 1])
            crop = _crop(frozen["image_path"], obj["bbox"])
            if crop is not None:
                cols[0].image(crop, width=80)
            cols[1].markdown(f"**#{n} · {shown}** {obj['confidence']:.2f}  \n{kind}"
                             + ("  \n*hidden (suppressed)*" if obj.get("suppressed") else "")
                             + (f"  \n**{state}**" if state else ""))
            choice, new_name = _class_choice(cols[2], f"camera_obj_{did}", sorted_names, obj.get("class_name"))
            confirm = cols[3].form_submit_button("Confirm", disabled=obj["kind"] == "novel")
            relabel = cols[4].form_submit_button("Relabel" if obj["kind"] != "novel" else "Label")
            not_part = cols[5].form_submit_button("Not a part")
        try:
            if confirm:
                confirm_detection(connection, did, obj["class_id"], config=config)
                _after_action(connection, f"#{n} confirmed as {shown}")
            elif relabel:
                old_class = connection.execute("SELECT class_id FROM detection WHERE id=?", (did,)).fetchone()["class_id"]
                class_id = _resolve_class(connection, choice, new_name)
                live.relabel(connection, did, class_id=class_id, config=config)
                ids = live.similar_in_video(connection, did, old_class, video) if old_class is not None else []
                st.session_state["camera_similar"] = {"detection_id": did, "class_id": class_id, "ids": ids,
                                                      "old_name": labels.get(old_class, "?"),
                                                      "new_name": labels.get(class_id) or new_name}
                _after_action(connection, f"#{n} → {labels.get(class_id) or new_name.strip()}")
            elif not_part:
                if obj["kind"] == "model":
                    live.suppress_detection(connection, did, config=config)
                    _after_action(connection, f"#{n} {shown} is not a part: similar detections are now hidden, "
                                              "frame saved as a hard negative")
                else:
                    live.not_a_part_proposal(connection, did, config=config)
                    _after_action(connection, f"#{n} is not a part")
        except ValueError as error:
            st.error(str(error))

    with st.expander("Why not detected?"):
        _render_why(frozen)

    with st.expander("Mark missed part"):
        width, height = int(frozen.get("width", 1280)), int(frozen.get("height", 720))
        a, b = st.columns(2)
        x1, x2 = a.slider("x range", 0, width, (width // 3, width // 2), key="camera_missed_x")
        y1, y2 = b.slider("y range", 0, height, (height // 3, height // 2), key="camera_missed_y")
        preview = cv2.imread(frozen["image_path"])
        if preview is not None:
            cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 0, 255), 3)
            st.image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB), width="stretch")
        c, d = st.columns([2, 1])
        choice, new_name = _class_choice(c, "camera_missed", sorted_names, None)
        if d.button("Save missed part", key="camera_missed_save", disabled=x2 <= x1 or y2 <= y1):
            try:
                class_id = _resolve_class(connection, choice, new_name)
                fastsam, embedder = _missed_part_models(config["device"])
                result = live.mark_missed_live(connection, video, frame_idx, [x1, y1, x2, y2], class_id,
                                               fastsam=fastsam, embedder=embedder, device=config["device"],
                                               config=config)
                _after_action(connection, "Missed part saved" + (" with FastSAM mask" if result["polygon"] else " (box only)"))
            except ValueError as error:
                st.error(str(error))


def _render_why(frozen: dict) -> None:
    """Draw a box around the part the camera missed; shows the stage of the key-frame analysis that dropped it."""
    if "fates" not in frozen:
        st.info("This key frame was analysed before proposal fates were recorded: freeze a newer one.")
        return
    width, height = int(frozen.get("width", 1280)), int(frozen.get("height", 720))
    a, b = st.columns(2)
    x1, x2 = a.slider("x range", 0, width, (width // 3, width // 2), key="camera_why_x")
    y1, y2 = b.slider("y range", 0, height, (height // 3, height // 2), key="camera_why_y")
    answer = live.explain_region(frozen, [x1, y1, x2, y2])
    preview = cv2.imread(frozen["image_path"])
    if preview is not None:
        for other in answer["others"]:
            ox1, oy1, ox2, oy2 = (int(v) for v in other["bbox"])
            cv2.rectangle(preview, (ox1, oy1), (ox2, oy2), (160, 160, 160), 1)
        if answer["fate"]:
            fx1, fy1, fx2, fy2 = (int(v) for v in answer["fate"]["bbox"])
            colour = (0, 200, 0) if answer["fate"]["kept"] else (0, 140, 255)
            cv2.rectangle(preview, (fx1, fy1), (fx2, fy2), colour, 3)
        cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 0, 255), 2)
        st.image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB), width="stretch",
                 caption="red = your box · orange = best matching proposal (dropped) / green (kept) · grey = other proposals")
    (st.success if answer["fate"] and answer["fate"]["kept"] else st.warning)(answer["verdict"])
    if answer["fate"]:
        fate = answer["fate"]
        detail = " · ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in fate["detail"].items())
        st.caption(f"proposal from {fate['source']} · IoU with your box {answer['iou']:.2f}" + (f" · {detail}" if detail else ""))
    for other in answer["others"]:
        st.caption(f"also overlapping: {other['source']} → {other['stage']}")
    st.caption(f"key frame blur {frozen.get('blur_score', 0):.3f} (threshold {frozen.get('blur_threshold') or '—'}) · "
               f"chosen because: {frozen.get('reason') or '—'} · {len(frozen.get('fates') or [])} proposals in total")


# ---------------------------------------------------------------- belt (core/belt_supervisor.py)
DRIVE_NOTE = "Drive shows External fault: press STOP/RST, then Resume here, then RUN on the drive."


def _belt_status() -> tuple[dict, bool]:
    """(belt/status.json, worker alive and writing it)."""
    status = live.read_json(LIVE_DIR / "belt" / "status.json")
    alive = bool(status) and status.get("worker_running", True) and time.time() - float(status.get("time", 0)) <= 3 \
        and _worker_pid() is not None
    return status, alive


def _belt_command(cmd: str, force: bool = False) -> None:
    from core.belt_supervisor import send_command

    send_command(LIVE_DIR, cmd, force)


def _ago(t) -> str:
    if not t:
        return "—"
    s = max(0.0, time.time() - float(t))
    return f"{s:.0f} s ago" if s < 120 else f"{s / 60:.0f} min ago"


def _belt_panel(config):
    """Belt status + Stop / Resume, refreshed every second; one full rerun when a new stop question appears."""
    from core.belt_supervisor import belt_config

    status, alive = _belt_status()
    enabled = belt_config(config)["enabled"]
    if not enabled and not alive:
        st.caption("Belt control off (config.yaml `belt.enabled: false`). With it on, the camera worker stops the "
                   "conveyor when a new part enters the work area.")
        return
    question = status.get("question") if alive else None
    seen = st.session_state.get("belt_seen_question")
    if question and question.get("n") != seen:
        st.session_state["belt_seen_question"] = question.get("n")
        st.rerun(scope="app")                       # show the red banner with its form
    with st.container(border=True):
        a, b, c, d = st.columns([2, 3, 1, 1])
        state = status.get("state", "STOPPED") if alive else "STOPPED"
        if state == "RUNNING":
            a.success("Belt **RUNNING**")
        else:
            a.error("Belt **STOPPED**")
        if not alive:
            b.caption("camera worker not running: no heartbeats, the ESP keeps the belt stopped")
        else:
            b.caption(f"{status.get('reason', '')} · {_ago(status.get('since'))}")
            esp = "simulated" if status.get("simulated") else ("yes" if status.get("connected") else "**no**")
            interval = status.get("keyframe_interval_s")
            b.caption(f"ESP connected: {esp}" + (f" ({status.get('port')})" if status.get("port") else "")
                      + f" · heartbeats {status.get('heartbeats', 0)} · rule `{status.get('stop_on')}`"
                      + (f" · key frame every {interval:.2f} s" if interval else "")
                      + ("" if status.get("frame_ok") and status.get("analysis_ok") else
                         f" · ⚠ {status.get('why') or 'frames not processed'}"))
            if status.get("error"):
                b.error(status["error"])
        if c.button("Stop", key="belt_stop", disabled=not alive or state != "RUNNING", width="stretch"):
            _belt_command("stop")
        unanswered = bool(question) and not status.get("answered")
        if d.button("Resume", key="belt_resume", type="primary", width="stretch",
                    disabled=not alive or state == "RUNNING" or unanswered,
                    help="Allowed after the new-part question is answered. " + DRIVE_NOTE):
            _belt_command("resume")
        if alive and state != "RUNNING":
            st.caption(DRIVE_NOTE)
        refusal = status.get("last_refusal")
        if alive and refusal and time.time() - float(refusal.get("time", 0)) < 30:
            st.warning(f"Resume refused: {refusal['why']}")


def _render_belt_question(connection, config):
    """Red banner after a new-part stop: crop, frozen frame, Label it / Not a part / Relabel, Resume anyway."""
    status, alive = _belt_status()
    q = status.get("question") if alive else None
    if not q:
        return
    from core.belt_supervisor import question_answered

    answered = question_answered(connection, q)
    names, labels = _classes(connection)
    with st.container(border=True):
        if answered:
            st.success("New part answered: press **Resume** (then RUN on the drive). " + DRIVE_NOTE)
        else:
            st.error("### 🛑 Belt stopped – new part found")
        first = f"{q['latency_ms']:.0f} ms" if q.get("latency_ms") is not None else "—"
        st.caption(f"stop #{q.get('n')} · {q.get('kind')}" + (f" · cluster {q['cluster_id']}" if q.get("cluster_id") else "")
                   + f" · track {q.get('track_id')} · {q.get('sightings')} sightings · key frame {q.get('frame_idx')}"
                   + f" · **part in work area → stop command: {first}** (first sighting; it may have entered up to "
                     "one key-frame interval earlier)")
        left, right = st.columns([1, 3])
        if q.get("crop_path") and Path(q["crop_path"]).exists():
            left.image(q["crop_path"], caption="the part", width="stretch")
        if q.get("frame_path") and Path(q["frame_path"]).exists():
            right.image(q["frame_path"], caption="frozen trigger frame", width="stretch")
        if answered:
            return
        did, cid, video = q.get("detection_id"), q.get("cluster_id"), q.get("video")
        with st.form(f"belt_question_{q.get('n')}"):
            a, b = st.columns(2)
            choice, new_name = _class_choice(a, f"belt_q_{q.get('n')}", sorted(names), q.get("class_name"))
            b.caption("Label it = the whole new-part cluster (every sighting) · Relabel = only this object · "
                      "Not a part = it never stops the belt again")
            c1, c2, c3 = st.columns(3)
            label_click = c1.form_submit_button("Label it", type="primary", disabled=cid is None and did is None)
            ignore_click = c2.form_submit_button("Not a part", disabled=cid is None and did is None)
            relabel_click = c3.form_submit_button("Relabel", disabled=did is None)
        try:
            if label_click:
                if cid is not None:
                    if choice == NEW_CLASS:
                        result = label_cluster(connection, cid, video, new_class_name=new_name, config=config)
                    else:
                        result = label_cluster(connection, cid, video, class_id=names[choice], config=config)
                    _after_action(connection, f"Cluster {cid}: verified {result['n_items']} detections, added "
                                              f"{result.get('prototypes_added', 0)} prototypes. Now Resume.")
                else:
                    class_id = _resolve_class(connection, choice, new_name)
                    live.relabel(connection, did, class_id=class_id, config=config)
                    _after_action(connection, f"Labelled as {labels.get(class_id) or new_name}. Now Resume.")
            elif ignore_click:
                if cid is not None:
                    result = ignore_cluster(connection, cid, video, config=config)
                    _after_action(connection, f"Cluster {cid} is not a part ({result['n_items']} sightings). Now Resume.")
                elif q.get("kind") == "low_confidence":
                    live.suppress_detection(connection, did, config=config)
                    _after_action(connection, "Not a part: similar detections are hidden. Now Resume.")
                else:
                    live.not_a_part_proposal(connection, did, config=config)
                    _after_action(connection, "Not a part. Now Resume.")
            elif relabel_click:
                class_id = _resolve_class(connection, choice, new_name)
                live.relabel(connection, did, class_id=class_id, config=config)
                _after_action(connection, f"Relabelled as {labels.get(class_id) or new_name}. Now Resume.")
        except ValueError as error:
            st.error(str(error))
        if st.button("Resume anyway (logged)", key=f"belt_force_{q.get('n')}",
                     help="Resume without answering; the event is logged. " + DRIVE_NOTE):
            _belt_command("resume", force=True)
            st.session_state["camera_message"] = "Resume anyway sent (logged). " + DRIVE_NOTE
            st.rerun()


def _render_stop_history(connection):
    from core.belt_supervisor import ensure_belt_table

    ensure_belt_table(connection)
    rows = connection.execute(
        """SELECT time, event, reason, cluster_id, track_id, latency_ms, forced, model_version FROM belt_event
           WHERE event != 'start' ORDER BY id DESC LIMIT 15""").fetchall()
    with st.expander(f"Stop history ({connection.execute('SELECT COUNT(*) FROM belt_event WHERE event=?', ('stop',)).fetchone()[0]} stops)"):
        if not rows:
            st.caption("no belt events yet")
            return
        st.dataframe([{"time": r["time"][11:19], "event": r["event"] + (" (anyway)" if r["forced"] and r["event"] == "resume" else ""),
                       "reason": r["reason"], "cluster": r["cluster_id"], "track": r["track_id"],
                       "entered→stop ms": r["latency_ms"], "model": r["model_version"]} for r in rows],
                     hide_index=True, width="stretch")


# ---------------------------------------------------------------- tab
def _render_work_area(connection, config, source: str, pid: int | None, status: dict):
    """Work area (ROI) per source in config live_roi, and the learned background of the source."""
    key = live.source_key(source)
    roi = live.get_roi(key)
    with st.expander(f"Work area & background · source `{key}`", expanded=False):
        st.caption("Novelty only looks inside the work area; model detections outside it are drawn grey and never "
                   "asked about. Draw it on a frozen frame, then Learn background with the work area empty.")
        frozen = st.session_state.get("camera_frozen") or live.read_json(LIVE_DIR / "latest" / "keyframe.json")
        image_path = frozen.get("image_path") if frozen else None
        image = cv2.imread(image_path) if image_path else None
        if image is None and (LIVE_DIR / "latest" / "frame.jpg").exists():
            image = cv2.imread(str(LIVE_DIR / "latest" / "frame.jpg"))
        if image is None:
            st.info("Start the camera (with “Find new parts”) to get a frame to draw on.")
        else:
            height, width = image.shape[:2]
            start = roi or [0.1, 0.1, 0.9, 0.9]
            a, b = st.columns(2)
            x1, x2 = a.slider("work area x", 0, width, (int(start[0] * width), int(start[2] * width)), key=f"roi_x_{key}")
            y1, y2 = b.slider("work area y", 0, height, (int(start[1] * height), int(start[3] * height)), key=f"roi_y_{key}")
            preview = image.copy()
            if roi:
                px = [int(v) for v in live.roi_pixels(roi, width, height)]
                cv2.rectangle(preview, (px[0], px[1]), (px[2], px[3]), (0, 255, 255), 2)
            cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 0, 255), 3)
            st.image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB), width="stretch",
                     caption="red = draft (not used until saved)" + (", yellow = saved work area" if roi else ""))
            draft = [x1 / width, y1 / height, x2 / width, y2 / height]
            if roi is None:
                st.warning(f"No work area saved for source `{key}`: the camera uses the whole frame. "
                           "The red box is only a draft — press **Save work area**.")
            elif any(abs(a - b) > 0.005 for a, b in zip(draft, roi)):
                st.info("The red draft differs from the saved work area (yellow): press **Save work area** to use it.")
            c1, c2, c3 = st.columns(3)
            if c1.button("Save work area", key="roi_save", type="primary"):
                try:
                    live.set_roi(key, [x1 / width, y1 / height, x2 / width, y2 / height])
                    _after_action(connection, f"Work area saved for `{key}` (the worker applies it within a second)")
                except ValueError as error:
                    st.error(str(error))
            if c2.button("Clear work area", key="roi_clear", disabled=roi is None):
                live.set_roi(key, None)
                _after_action(connection, f"Work area cleared for `{key}`")
            c3.caption(f"saved: {roi}" if roi else "saved: whole frame")
        st.divider()
        analysis = (status.get("analysis") or {}) if status.get("source_key") == key else {}
        running = pid is not None and bool(analysis)
        d1, d2, d3 = st.columns([2, 1, 2])
        if d1.button("Learn background (remove all parts first)", key="bg_learn", disabled=not running,
                     help="~3 s (8 key frames): every object proposed on the empty scene is ignored from now on, "
                          "and model detections on it are suppressed"):
            live.request_learn_background(LIVE_DIR, key, 8)
            _after_action(connection, "Learning background: keep the work area empty for ~3 s")
        if d2.button("Reset background", key="bg_reset"):
            result = live.reset_background(connection, LIVE_DIR, key)
            _after_action(connection, f"Background reset: {result['features']} objects and "
                                      f"{result['detections']} suppressed detections forgotten")
        store = live.background_dir(LIVE_DIR, key) / "background.npz"
        n_bg = 0
        if store.exists():
            with np.load(store, allow_pickle=False) as data:
                n_bg = len(data["features"])
        n_det = connection.execute("SELECT COUNT(*) FROM suppression WHERE active=1 AND reason='background' "
                                   "AND source_key=?", (key,)).fetchone()[0]
        d3.caption(f"learned background: {n_bg} objects, {n_det} model detections suppressed"
                   + ("" if running else " · start the camera with “Find new parts” to learn"))


@st.cache_data(show_spinner=False, max_entries=4)
def _pending(db_path: str, cache_dir: str, prototypes_dir: str, stamp: tuple) -> list[dict]:
    """Frames rejected by the clean-frame rule (cached until labels, answers, frames or memory change)."""
    from core.config import load_config
    from core.db import init_db
    from train.live_dataset import pending_frames

    cfg = {**load_config(), "db_path": db_path, "cache_dir": cache_dir, "prototypes_dir": prototypes_dir}
    con = init_db(db_path)
    try:
        return pending_frames(con, cfg)
    finally:
        con.close()


def _pending_stamp(connection, config) -> tuple:
    q = lambda sql: connection.execute(sql).fetchone()[0]
    proto = Path(config["prototypes_dir"]) / "prototypes.npz"
    return (q("SELECT COUNT(*) FROM frame WHERE source='camera'"),
            q("SELECT COUNT(*) || ':' || COALESCE(MAX(id), 0) || ':' || SUM(verified) FROM label WHERE COALESCE(source,'human')='human'"),
            q("SELECT COUNT(*) || ':' || COALESCE(SUM(undone), 0) FROM correction"),
            q("SELECT group_concat(id || status) FROM novel_cluster"), q("SELECT COUNT(*) FROM detection WHERE deleted=0"),
            proto.stat().st_mtime if proto.exists() else 0)


def _pending_image(frame: dict, blockers: list[dict], width: int = 560):
    image = cv2.imread(frame["image_path"])
    if image is None:
        return None
    for i, b in enumerate(blockers, 1):
        row = b.get("bbox")
        if not row:
            continue
        x1, y1, x2, y2 = (int(v) for v in row)
        colour = (0, 200, 255) if b["kind"] == "suggestion" else (255, 255, 255) if b["kind"] == "proposal" else (0, 0, 255)
        cv2.rectangle(image, (x1, y1), (x2, y2), colour, 3)
        cv2.putText(image, str(i), (x1 + 3, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
    scale = width / image.shape[1]
    image = cv2.resize(image, None, fx=scale, fy=scale)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _render_pending(connection, config, worker_running: bool) -> None:
    """Pending answers: key frames the clean-frame rule rejects, with the reason and one-click answers."""
    st.subheader("Pending answers")
    show = st.toggle("Show frames that need an answer before they can be trained on", value=False,
                     key="pending_show", help="Off by default: checking every key frame against the clean-frame rule "
                                              "takes up to a minute, and the page (and Start) waits for it")
    if not show:
        return
    with st.spinner("Checking key frames against the clean-frame rule…"):
        pending = _pending(str(config["db_path"]), str(config["cache_dir"]), str(config["prototypes_dir"]),
                           _pending_stamp(connection, config))
    actionable = [f for f in pending if any(b["kind"] in ("suggestion", "detection", "proposal") for b in f["blockers"])]
    blurred = len(pending) - len(actionable)
    if not actionable:
        st.success("No pending answers: every sharp key frame is accounted for." +
                   (f" ({blurred} blurred frames are excluded; nothing to answer.)" if blurred else ""))
        return
    with_labels = sum(f["n_verified"] > 0 for f in actionable)
    from collections import Counter
    from train.live_dataset import blocker_text
    top = Counter(t for f in actionable if f["n_verified"] for t in {blocker_text(b) for b in f["blockers"]})
    st.caption(f"{len(actionable)} frames rejected ({with_labels} hold your verified labels and are listed first)"
               + (f"; {blurred} blurred frames excluded" if blurred else "") +
               ". Confirm all = every suggestion / unverified detection in the frame is right. Not a part = every "
               "open proposal is background; for a proposal of a novelty cluster the whole cluster is ignored, "
               "which also clears its other frames.")
    if top:
        st.caption("Most labelled frames are blocked by: " + "; ".join(f"{t} ({n})" for t, n in top.most_common(5)))
    per_page = 6
    pages = max(1, (len(actionable) + per_page - 1) // per_page)
    page = st.number_input("Page", 1, pages, 1, key="pending_page", help=f"{pages} pages") if pages > 1 else 1
    for f in actionable[(page - 1) * per_page: page * per_page]:
        frame, blockers = f["frame"], f["blockers"]
        bboxes = {int(r["id"]): json.loads(r["bbox"]) for r in connection.execute(
            f"SELECT id, bbox FROM detection WHERE id IN ({','.join(str(int(b['detection_id'])) for b in blockers if b.get('detection_id')) or 0})")}
        for b in blockers:
            b["bbox"] = bboxes.get(b.get("detection_id"))
        n_confirm = sum(b["kind"] in ("suggestion", "detection") for b in blockers)
        props = [b for b in blockers if b["kind"] == "proposal"]
        clusters = sorted({b["cluster_id"] for b in props if b.get("cluster_id") is not None})
        left, right = st.columns([3, 2])
        image = _pending_image(frame, blockers)
        if image is not None:
            left.image(image, width="stretch")
        right.markdown(f"**{frame['video']} · key frame {frame['frame_idx']}** · {frame.get('split') or 'train'} split"
                       + (f" · {f['n_verified']} verified" if f["n_verified"] else ""))
        right.markdown("\n".join(
            f"{i}. {b['reason']}" + (f" · {b['name']}" if b.get("name") else "")
            + (f" · cluster {b['cluster_id']} ({b.get('cluster_status')})" if b.get("cluster_id") is not None else "")
            for i, b in enumerate(blockers, 1)))
        key = f"pending_{frame['id']}"
        b1, b2 = right.columns(2)
        if b1.button(f"Confirm all ({n_confirm})", key=f"{key}_confirm", disabled=not n_confirm, width="stretch"):
            done = live.answer_pending_frame(connection, blockers, "confirm", config=config)
            _after_action(connection, f"Confirmed {done['confirmed']} object(s) in key frame {frame['frame_idx']}.")
        label = f"Not a part ({len(props)})" + (f" · cluster {', '.join(map(str, clusters))}" if clusters else "")
        if b2.button(label, key=f"{key}_nap", disabled=not props, width="stretch"):
            done = live.answer_pending_frame(connection, blockers, "not_a_part", config=config)
            msg = f"Not a part: {done['not_a_part']} proposal(s)"
            if done["clusters_ignored"]:
                msg += f", clusters {', '.join(map(str, done['clusters_ignored']))} ignored on all frames"
            _after_action(connection, msg + ".")
        st.divider()


def render(connection, config):
    st.caption("The deployed model (config current_model) on a live camera, a video file, an image folder or a phone "
               "stream URL, in a separate worker process. The video is an MJPEG stream from the worker; key frames "
               "(~2 per second after a change) are analysed for unknown parts in their own process; answers update "
               "the prototype memory and the worker picks them up on the next key frame.")
    st.fragment(_live_panel)(connection, config)
    pid = _worker_pid()
    st.fragment(run_every=1.0 if pid is not None else None)(_belt_panel)(config)
    _render_belt_question(connection, config)
    _render_stop_history(connection)
    source = str(st.session_state.get("camera_source", "0")).strip()
    _render_work_area(connection, config, source, pid, live.read_json(LIVE_DIR / "latest" / "status.json"))

    message = st.session_state.pop("camera_message", None)
    if message:
        st.success(message)

    status = live.read_json(LIVE_DIR / "latest" / "status.json")
    video = (status.get("analysis") or {}).get("video")
    clicks = connection.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    a, b = st.columns([1, 4])
    a.metric("User clicks", clicks)
    if video:
        b.caption(f"session `{video}` · key frames in data/live/frames/{video.removeprefix(live.CAMERA_PREFIX)}/")
        _render_banner(connection, config, video)
        keyframe = LIVE_DIR / "latest" / "keyframe.json"
        if b.button("📸 Freeze frame", key="camera_freeze", disabled=not keyframe.exists(),
                    help="Review the latest analysed key frame: confirm, relabel, not a part, missed part"):
            st.session_state["camera_frozen"] = live.read_json(keyframe)
            st.session_state.pop("camera_similar", None)
        frozen = st.session_state.get("camera_frozen")
        if frozen and frozen.get("video") == video:
            _render_frozen(connection, config, frozen, debug_on())
    elif status:
        b.caption("Start with “Find new parts” on to get key-frame analysis, the banner and Freeze frame.")

    _render_pending(connection, config, pid is not None)
