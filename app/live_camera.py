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
from core.colors import COLORS, DEFAULT_COLOR
from core.config import PROJECT_ROOT
from core.corrections import confirm_detection, fix_similar

LIVE_DIR = PROJECT_ROOT / "data/live"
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


def _start_worker(source: str, loop: bool, record: int, novelty: bool) -> None:
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    (LIVE_DIR / "stop.flag").unlink(missing_ok=True)
    command = [sys.executable, "-m", "core.camera_worker", "--source", source]
    if loop:
        command.append("--loop")
    if record:
        command += ["--record", str(record)]
    if not novelty:
        command += ["--analysis", "off"]
    if not source.isdigit() and "://" not in source:
        command += ["--max-fps", "15"]  # files/folders: play at about camera speed
    log = open(LIVE_DIR / "worker.log", "w")
    process = subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True)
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
def _render_view(pid: int | None):
    status = live.read_json(LIVE_DIR / "latest" / "status.json")
    age = time.time() - float(status.get("time", 0))
    running = bool(status.get("running")) and age <= 3
    analysis = status.get("analysis") or {}
    # a newly surfaced cluster: re-run the whole page so the banner (with its form) appears
    surfaced = tuple(sorted(analysis.get("surfaced_clusters") or []))
    if running and surfaced and not set(surfaced) <= set(st.session_state.get("camera_seen_surfaced", ())):
        st.session_state["camera_seen_surfaced"] = tuple(sorted(set(surfaced) | set(st.session_state.get("camera_seen_surfaced", ()))))
        st.rerun(scope="app")
    frame = LIVE_DIR / "latest" / "frame.jpg"
    left, right = st.columns([4, 1])
    with right:
        if running:
            st.success("running")
            st.metric("FPS", f"{status.get('fps', 0):.1f}")
            st.caption(f"model **{status.get('model_name')}** on {status.get('device')} · imgsz {status.get('imgsz')} · "
                       f"conf {status.get('conf')} · detect every {status.get('detect_every')}")
            if analysis:
                blur = analysis.get("blur")
                sharp = blur is not None and blur <= analysis.get("blur_threshold", 1)
                st.caption(f"key frames **{analysis.get('analyses', 0)}** · {analysis.get('last_ms', 0):.0f} ms · "
                           f"blur {blur if blur is not None else '—'} {'(sharp)' if sharp else '(blurred: skipped)'}")
                st.caption(f"new-part clusters: {len(analysis.get('surfaced_clusters') or [])} surfaced, "
                           f"{analysis.get('pending_clusters', 0)} pending · hidden {status.get('hidden', 0)}")
                background = analysis.get("background") or {}
                if background.get("learning_remaining"):
                    st.info(f"Learning background… {background['learning_remaining']} key frames left")
                else:
                    st.caption(f"background: {background.get('features', 0)} objects learned, "
                               f"{background.get('suppressed_detections', 0)} model detections suppressed")
                last = analysis.get("dropped_last") or {}
                total = analysis.get("dropped_total") or {}
                if last or total:
                    labels = [("roi", "work area"), ("background", "background"), ("shape", "shape"),
                              ("known part", "known part"), ("ignored", "answered not a part")]
                    fmt = lambda d: " · ".join(f"{label} {d.get(k, 0)}" for k, label in labels)
                    st.caption(f"proposals dropped, last key frame: {fmt(last)}")
                    st.caption(f"total: {fmt(total)}")
                if status.get("work_area"):
                    st.caption(f"work area {status['work_area']} · {status.get('outside_roi', 0)} detections outside (grey)")
                if analysis.get("last_error"):
                    st.error(analysis["last_error"])
        else:
            st.warning("camera not running")
            if status.get("error"):
                st.error(status["error"])
            elif pid is not None:
                st.caption("worker starting (loading models)…")
        counts = (status.get("counts") or {}) if running else {}
        if counts:
            st.markdown("**Parts in view**")
            for name, n in sorted(counts.items(), key=lambda kv: -kv[1]):
                st.markdown(f"<span style='color:rgb{COLORS.get(name, DEFAULT_COLOR)}'>■</span> {name}: **{n}**",
                            unsafe_allow_html=True)
            st.caption(f"total {sum(counts.values())}")
    with left:
        if frame.exists() and (running or pid is not None):
            try:
                st.image(frame.read_bytes(), width="stretch")
            except Exception:  # noqa: BLE001 - replaced mid-read; next tick shows it
                pass
        elif frame.exists():
            st.caption("last frame")
            st.image(str(frame), width="stretch")
    log = LIVE_DIR / "worker.log"
    if not running and log.exists() and log.stat().st_size:
        with st.expander("worker log"):
            st.code(log.read_text()[-3000:])


# ---------------------------------------------------------------- new part banner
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
        rgb = (255, 255, 255) if obj["kind"] == "novel" else COLORS.get(obj.get("class_name"), DEFAULT_COLOR)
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
                     caption="red = new work area" + (", yellow = saved" if roi else ""))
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
    show = st.toggle("Show frames that need an answer before they can be trained on", value=not worker_running,
                     key="pending_show", help="Off while the camera runs: the list is recomputed whenever answers change")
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
               "stream URL, in a separate worker process. Every ~1 s a sharp key frame is analysed for unknown "
               "parts; answers update the prototype memory and the worker picks them up on the next key frame.")
    pid = _worker_pid()
    cols = st.columns([3, 1, 1, 1, 1, 1, 1])
    source = cols[0].text_input("Source", value="0", key="camera_source",
                                help="0 = Mac camera, a video file, an image folder, or an RTSP/HTTP URL")
    loop = cols[1].checkbox("Loop file", value=True, key="camera_loop")
    novelty = cols[2].checkbox("Find new parts", value=bool(config.get("live_novelty", True)), key="camera_novelty")
    debug = cols[3].checkbox("Debug", value=False, key="camera_debug", help="show hidden (suppressed) detections greyed")
    if debug != live.read_json(LIVE_DIR / "control.json").get("debug", False):
        _set_debug(debug)
    record = cols[4].number_input("Record N", min_value=0, value=0, step=5, key="camera_record",
                                  help="0 = off; saves every Nth raw frame to data/live/raw/<session>/")
    if cols[5].button("Start", disabled=pid is not None, type="primary", width="stretch"):
        _start_worker(source.strip(), loop, int(record), novelty)
        time.sleep(0.3)
        st.rerun()
    if cols[6].button("Stop", disabled=pid is None, width="stretch"):
        _stop_worker(pid)
        st.rerun()

    _render_work_area(connection, config, source.strip(), pid, live.read_json(LIVE_DIR / "latest" / "status.json"))

    message = st.session_state.pop("camera_message", None)
    if message:
        st.success(message)

    st.fragment(run_every=0.25 if pid is not None else None)(_render_view)(pid)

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
            _render_frozen(connection, config, frozen, debug)
    elif status:
        b.caption("Start with “Find new parts” on to get key-frame analysis, the banner and Freeze frame.")

    _render_pending(connection, config, pid is not None)
