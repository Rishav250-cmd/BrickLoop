"""Streamlit review dashboard. This page reads cached inference and SQLite only."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw

from app import live_camera, live_retrain, test_review
from core.actions import defer_cluster, ignore_cluster, label_cluster
from core.corrections import (confirm_detection, correct_detection, fix_similar, mark_missed,
                              similar_detections, undo_last_correction)
from core.colors import color_for
from core.config import load_config
from core.db import init_db
from core.prototypes import PrototypeMemory
from core.suggest import suggest_detection




@st.cache_resource
def database() -> sqlite3.Connection:
    return init_db()


def _model_version(connection: sqlite3.Connection, config: dict, model: str):
    weight_path = config["m0_weights"] if model == "m0" else config["weights"]
    if model.startswith("v") and model[1:].isdigit():
        weight_path = str(PROJECT_ROOT / "data" / "weights" / f"{model}.pt")
    return connection.execute(
        "SELECT id FROM model_version WHERE weights_path=? ORDER BY id DESC LIMIT 1", (weight_path,)
    ).fetchone()


def _frames(connection: sqlite3.Connection, video: str, model_version: int):
    return connection.execute(
        """SELECT f.* FROM frame f WHERE f.video=? AND EXISTS
           (SELECT 1 FROM detection d WHERE d.frame_id=f.id AND d.model_version=?)
           ORDER BY f.frame_idx""", (video, model_version)
    ).fetchall()


def _detections(connection: sqlite3.Connection, frame_id: int, model_version: int):
    return connection.execute(
        """SELECT d.*, c.name AS class_name, c.status AS class_status, c.colour AS class_colour
           FROM detection d LEFT JOIN part_class c ON c.id=d.class_id
           WHERE d.frame_id=? AND d.model_version=? AND d.deleted=0 ORDER BY d.embedding_idx, d.id""",
        (frame_id, model_version),
    ).fetchall()


def _embedding(connection: sqlite3.Connection, detection, video: str, frame_idx: int,
               config: dict) -> np.ndarray | None:
    row = connection.execute(
        "SELECT dimension, vector FROM detection_embedding WHERE detection_id=?", (detection["id"],)
    ).fetchone()
    if row:
        return np.frombuffer(row["vector"], dtype=np.float32, count=row["dimension"]).copy()
    idx = detection["embedding_idx"]
    if idx is None or idx >= 10000:
        return None
    cache_path = Path(config["cache_dir"]) / video / f"{frame_idx}.npz"
    if not cache_path.exists():
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as data:
            if idx < len(data["embeddings"]):
                return data["embeddings"][idx].astype(np.float32)
    except (OSError, KeyError, ValueError):
        return None
    return None


def _draw_dashed(draw: ImageDraw.ImageDraw, points: list[tuple[int, int]], color, width=3):
    if len(points) < 2:
        return
    path = points + [points[0]]
    for start, end in zip(path[:-1], path[1:]):
        x1, y1 = start
        x2, y2 = end
        length = max(1.0, float(np.hypot(x2 - x1, y2 - y1)))
        dx, dy = (x2 - x1) / length, (y2 - y1) / length
        pos = 0.0
        while pos < length:
            end_pos = min(length, pos + 9.0)
            draw.line((x1 + dx * pos, y1 + dy * pos, x1 + dx * end_pos, y1 + dy * end_pos),
                      fill=color, width=width)
            pos += 15.0


def _render_frame(image_path: str, detections, suggestions: dict[int, dict], class_names: dict[int, str]):
    bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if bgr is None:
        return None, {}
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    base = Image.fromarray(rgb).convert("RGBA")
    mask_layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    mask_draw = ImageDraw.Draw(mask_layer)
    draw = ImageDraw.Draw(base)
    counts: dict[str, int] = {}
    for detection in detections:
        suggestion = suggestions.get(int(detection["id"]))
        class_name = suggestion["class_name"] if suggestion else detection["class_name"]
        if not class_name and detection["embedding_idx"] is not None and detection["embedding_idx"] < 10000:
            class_name = class_names.get(int(detection["embedding_idx"]), "unknown")
        class_name = class_name or "novel proposal"
        color = color_for(class_name)
        label = (f"? {class_name} {suggestion['similarity']:.2f}" if suggestion else
                 f"{class_name} {detection['confidence']:.2f}")
        counts[class_name] = counts.get(class_name, 0) + 1
        polygon_value = detection["polygon"]
        try:
            polygon = json.loads(polygon_value) if polygon_value else None
        except (TypeError, json.JSONDecodeError):
            polygon = None
        if polygon:
            points_arr = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
            points = [(int(x), int(y)) for x, y in points_arr]
        else:
            bbox = json.loads(detection["bbox"]) if detection["bbox"] else [0, 0, 0, 0]
            x1, y1, x2, y2 = map(int, bbox)
            points = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        if len(points) >= 3:
            mask_draw.polygon(points, fill=(*color, 50))
        if suggestion:
            _draw_dashed(draw, points, color)
        elif len(points) >= 3:
            draw.line(points + [points[0]], fill=color, width=3)
        x, y = points[0] if points else (0, 0)
        draw.rectangle((x, max(0, y - 22), x + max(85, len(label) * 7), y), fill=(*color, 220))
        draw.text((x + 3, max(0, y - 20)), label, fill=(255, 255, 255, 255))
    composed = Image.alpha_composite(base, mask_layer).convert("RGB")
    return composed, counts


def _cluster_state(config: dict, video: str, cluster_id: int) -> dict:
    path = Path(config["cache_dir"]) / video / "novel_clusters.json"
    if not path.exists():
        return {}
    state = json.loads(path.read_text(encoding="utf-8"))
    return next((c for c in state.get("clusters", []) if int(c.get("id", -1)) == cluster_id), {})


def _cluster_examples(connection, cluster, config, video):
    ids = [int(value) for value in json.loads(cluster["example_detection_ids"] or "[]")]
    if not ids:
        state = _cluster_state(config, video, int(cluster["id"]))
        ids = [int(value) for value in state.get("member_ids", [])[:6]]
    if not ids:
        return [], None, 0
    placeholders = ",".join("?" for _ in ids)
    rows = connection.execute(
        f"""SELECT d.id,d.bbox,d.polygon,f.image_path,f.frame_idx,f.video FROM detection d
            JOIN frame f ON f.id=d.frame_id WHERE d.id IN ({placeholders}) ORDER BY f.frame_idx""", ids
    ).fetchall()
    return rows, (rows[0]["video"] if rows else video), len(_cluster_state(config, video, int(cluster["id"])).get("member_ids", []))


def _crop(image_path: str, bbox_text: str):
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        return None
    h, w = image.shape[:2]
    x1, y1, x2, y2 = map(int, json.loads(bbox_text))
    pad_x, pad_y = int((x2 - x1) * 0.12), int((y2 - y1) * 0.12)
    crop = image[max(0, y1 - pad_y):min(h, y2 + pad_y), max(0, x1 - pad_x):min(w, x2 + pad_x)]
    if crop.size == 0:
        return None
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def _render_live(connection, config, video, model_version, model_name, memory, threshold):
    frames = _frames(connection, video, model_version)
    if not frames:
        st.info("No cached frames for this video/model. Run replay for this model first; the dashboard does not run inference.")
        return
    pos_key = f"frame_pos_{video}_{model_name}"
    st.session_state.setdefault(pos_key, 0)
    play_key = f"playing_{video}_{model_name}"
    st.session_state.setdefault(play_key, False)
    if st.button("⏸ Pause" if st.session_state[play_key] else "▶ Play", key=f"toggle_{play_key}"):
        st.session_state[play_key] = not st.session_state[play_key]
        st.rerun()

    @st.fragment(run_every=0.8 if st.session_state[play_key] else None)
    def controls():
        current = min(int(st.session_state.get(pos_key, 0)), len(frames) - 1)
        st.session_state[pos_key] = current
        if st.session_state[play_key]:
            current = (current + 1) % len(frames)
            st.session_state[pos_key] = current
        left, slider_col, right = st.columns([1, 8, 1])
        if len(frames) == 1:
            selected = 0
        else:
            selected = None
        if left.button("◀ Prev", key=f"prev_{pos_key}"):
            st.session_state[pos_key] = max(0, current - 1)
            st.rerun()
        if right.button("Next ▶", key=f"next_{pos_key}"):
            st.session_state[pos_key] = min(len(frames) - 1, current + 1)
            st.rerun()
        if len(frames) > 1:
            with slider_col:
                selected = st.slider("Key frame", 0, len(frames) - 1, key=pos_key)
        st.caption(f"Novelty threshold {threshold:.2f} · Few-shot suggestion threshold "
                   f"{config['suggest_threshold']:.2f}")
        frame = frames[selected]
        detections = _detections(connection, frame["id"], model_version)
        memory_cache = {}
        suggestions = {}
        model_classes = {}
        cache_path = Path(config["cache_dir"]) / video / f"{frame['frame_idx']}.npz"
        if cache_path.exists():
            try:
                with np.load(cache_path, allow_pickle=False) as cache:
                    model_classes = {idx: str(name) for idx, name in enumerate(cache["class_names"].tolist())}
            except (OSError, KeyError, ValueError):
                pass
        for detection in detections:
            if detection["source"] == "few-shot" and detection["class_id"] is not None:
                suggestions[int(detection["id"])] = {"class_id":int(detection["class_id"]),
                    "class_name":detection["class_name"],"similarity":float(detection["confidence"]),"source":"few-shot"}
                continue
            if detection["class_id"] is not None and detection["confidence"] >= config["known_conf"]:
                continue
            vector = _embedding(connection, detection, video, frame["frame_idx"], config)
            if vector is not None:
                memory_cache[int(detection["id"])] = vector
                suggestion = suggest_detection(memory, vector, connection, threshold=config["suggest_threshold"])
                if suggestion:
                    suggestions[int(detection["id"])] = suggestion
        rendered, counts = _render_frame(frame["image_path"], detections, suggestions, model_classes)
        col_image, col_legend = st.columns([4, 1])
        with col_image:
            st.image(rendered if rendered else frame["image_path"], width="stretch")
            st.caption(f"{video} · frame {frame['frame_idx']} · blur {frame['blur_score'] if frame['blur_score'] is not None else 'n/a'}")
        with col_legend:
            st.markdown("**Current frame**")
            if counts:
                for class_name, count in sorted(counts.items()):
                    st.markdown(f"<span style='color:rgb{color_for(class_name)}'>■</span> "
                                f"{class_name}: {count}", unsafe_allow_html=True)
            else:
                st.caption("No detections")
            if suggestions:
                st.caption(f"Few-shot suggestions: {len(suggestions)} (dashed outlines)")

    controls()


def _render_inbox(connection, config, video):
    clusters = connection.execute(
        "SELECT * FROM novel_cluster WHERE status='asked' ORDER BY id DESC"
    ).fetchall()
    visible = []
    for cluster in clusters:
        examples, cluster_video, member_count = _cluster_examples(connection, cluster, config, video)
        if cluster_video == video and examples:
            later = connection.execute(
                "SELECT MAX(time) FROM events WHERE cluster_id=? AND action='later'", (cluster["id"],)
            ).fetchone()[0]
            visible.append((later is not None, later or "", cluster, examples, member_count))
    visible.sort(key=lambda item: (item[0], item[1], -int(item[2]["id"])))
    if not visible:
        st.success("No surfaced novel parts for this video.")
        return
    classes = connection.execute("SELECT id,name,status FROM part_class ORDER BY name").fetchall()
    existing_names = [row["name"] for row in classes]
    class_by_name = {row["name"]: int(row["id"]) for row in classes}
    for _, _, cluster, examples, member_count in visible:
        cluster_id = int(cluster["id"])
        state = _cluster_state(config, video, cluster_id)
        first_frame = min(state.get("frame_indices", [row["frame_idx"] for row in examples]))
        with st.container(border=True):
            st.subheader(f"New part found · cluster {cluster_id}")
            st.caption(f"{member_count or cluster['n_members']} members · first frame {first_frame}")
            crop_cols = st.columns(min(6, max(1, len(examples))))
            for col, row in zip(crop_cols, examples[:6]):
                crop = _crop(row["image_path"], row["bbox"])
                if crop is not None:
                    col.image(crop, caption=f"frame {row['frame_idx']}", width="stretch")
            with st.form(f"cluster_action_{cluster_id}"):
                label_mode = st.radio("Label as", ["Create new class", "Use existing class"],
                                      horizontal=True, key=f"mode_{cluster_id}")
                new_name = st.text_input("New class name", key=f"new_name_{cluster_id}")
                selected_name = st.selectbox("Existing class", existing_names, key=f"existing_{cluster_id}")
                a, b, c = st.columns(3)
                label_click = a.form_submit_button("Label it", type="primary")
                ignore_click = b.form_submit_button("Not a part")
                later_click = c.form_submit_button("Later")
            if label_click:
                try:
                    if label_mode == "Create new class":
                        result = label_cluster(connection, cluster_id, video, new_class_name=new_name, config=config)
                    else:
                        result = label_cluster(connection, cluster_id, video,
                                               class_id=class_by_name[selected_name], config=config)
                    st.success(f"Verified {result['n_items']} detections; added {result['prototypes_added']} prototypes.")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
            elif ignore_click:
                result = ignore_cluster(connection, cluster_id, video, config=config)
                st.info(f"Ignored {result['n_items']} detections.")
                st.rerun()
            elif later_click:
                defer_cluster(connection, cluster_id, member_count or int(cluster["n_members"]))
                st.rerun()


def _render_review(connection, config, video, model_version, model_name, memory):
    frames = _frames(connection, video, model_version) if model_version >= 0 else []
    if frames:
        pos_key=f"frame_pos_{video}_{model_name}"
        pos=min(int(st.session_state.get(pos_key,0)),len(frames)-1)
        frame=frames[pos]
        st.subheader(f"Current frame · {video} · {frame['frame_idx']}")
        detections=_detections(connection,frame["id"],model_version)
        class_rows=connection.execute("SELECT id,name FROM part_class ORDER BY name").fetchall()
        class_ids=[int(r["id"]) for r in class_rows]; class_labels={int(r["id"]):r["name"] for r in class_rows}
        suggestions={}
        for d in detections:
            if d["source"] == "few-shot" and d["class_id"] is not None:
                suggestions[int(d["id"])]= {"class_id":int(d["class_id"]),"class_name":d["class_name"],
                    "similarity":float(d["confidence"]),"source":"few-shot"}
                continue
            if d["class_id"] is None or d["confidence"] < config["known_conf"]:
                vector=_embedding(connection,d,video,frame["frame_idx"],config)
                if vector is not None:
                    suggestions[int(d["id"])]=suggest_detection(memory,vector,connection,config["suggest_threshold"])
        candidate_ids=[did for did,s in suggestions.items() if s]
        if st.button(f"Confirm all in this frame ({len(candidate_ids)})",disabled=not candidate_ids,key=f"confirm_all_{frame['id']}"):
            for did in candidate_ids: confirm_detection(connection,did,suggestions[did]["class_id"],config=config,log=False)
            from core.events import log_event
            log_event(connection,"confirm_all",class_id=suggestions[candidate_ids[0]]["class_id"] if candidate_ids else None,
                      n_items=len(candidate_ids))
            st.success(f"Confirmed {len(candidate_ids)} suggestions."); st.rerun()
        for d in detections:
            did=int(d["id"]); suggestion=suggestions.get(did)
            shown=(suggestion["class_name"] if suggestion else d["class_name"]) or "Unknown"
            conf=(suggestion["similarity"] if suggestion else d["confidence"])
            source="few-shot" if suggestion else d["source"]
            label_row=connection.execute("SELECT verified FROM label WHERE detection_id=? ORDER BY id DESC LIMIT 1",(did,)).fetchone()
            crop=_crop(frame["image_path"],d["bbox"])
            cols=st.columns([1,3,2,2,2,2,2,2])
            if crop is not None: cols[0].image(crop,width=72)
            cols[1].markdown(f"**{did} · {shown}**")
            cols[2].write(f"{conf:.2f}")
            cols[3].write(source)
            cols[4].write("yes" if label_row and label_row["verified"] else "no")
            choice=cols[5].selectbox("Class",class_ids,format_func=lambda cid:class_labels[cid],key=f"revclass_{did}",label_visibility="collapsed")
            if cols[6].button("Confirm",key=f"confirm_{did}"):
                confirm_detection(connection,did,suggestion["class_id"] if suggestion else (d["class_id"] or choice),config=config); st.rerun()
            if cols[7].button("Change",key=f"change_{did}"):
                result=correct_detection(connection,did,kind="relabel",class_id=choice,config=config)
                st.session_state["last_corrected_detection"]=did; st.session_state["last_corrected_class"]=choice; st.rerun()
            a,b=st.columns([1,1])
            if a.button("Not a part",key=f"notpart_{did}"):
                correct_detection(connection,did,kind="not-a-part",config=config); st.rerun()
            if b.button("Delete",key=f"delete_{did}"):
                correct_detection(connection,did,kind="delete",config=config); st.rerun()
        with st.expander("Mark missed part"):
            chosen=st.selectbox("Missed part class",class_ids,format_func=lambda cid:class_labels[cid],key="missed_class")
            x1,x2=st.columns(2); y1,y2=st.columns(2)
            bbox=[x1.number_input("x1",min_value=0.0),y1.number_input("y1",min_value=0.0),
                  x2.number_input("x2",min_value=0.0),y2.number_input("y2",min_value=0.0)]
            if st.button("Save missed part"):
                mark_missed(connection,video,int(frame["frame_idx"]),bbox,chosen,config=config); st.rerun()
    else:
        st.info("No cached frames for this video/model. Run replay first.")
    if st.button("Undo last correction",key="undo_correction"):
        if undo_last_correction(connection,config=config): st.success("Last correction undone."); st.rerun()
    did=st.session_state.get("last_corrected_detection"); class_id=st.session_state.get("last_corrected_class")
    if did and class_id:
        similar=similar_detections(connection,did)
        st.markdown(f"**Similar past detections (similarity ≥ 0.85): {len(similar)}**")
        if st.button(f"Fix all similar ({len(similar)})",disabled=not similar):
            fix_similar(connection,did,class_id,config=config); st.session_state.pop("last_corrected_detection",None); st.rerun()
        st.caption(", ".join(map(str,similar)))
    st.markdown("#### Class progress")
    classes=connection.execute("SELECT id,name,status,n_verified FROM part_class ORDER BY name").fetchall()
    st.dataframe([dict(row) for row in classes],width="stretch",hide_index=True)
    pending=connection.execute("""SELECT c.name,p.n_verified,p.trigger,p.time FROM pending_retrain p
                                 JOIN part_class c ON c.id=p.class_id ORDER BY p.id DESC LIMIT 20""").fetchall()
    st.markdown("#### Pending retrain")
    st.dataframe([dict(row) for row in pending],width="stretch",hide_index=True)
    st.markdown("#### Verified labels")
    labels = connection.execute(
        """SELECT l.id,l.time,l.user,l.verified,c.name,f.video,f.frame_idx,d.confidence
           FROM label l JOIN part_class c ON c.id=l.class_id JOIN detection d ON d.id=l.detection_id
           JOIN frame f ON f.id=d.frame_id ORDER BY l.id DESC LIMIT 100"""
    ).fetchall()
    if labels:
        st.dataframe([dict(row) for row in labels], width="stretch", hide_index=True)
    else:
        st.caption("No verified labels yet.")
    st.markdown("#### Corrections")
    corrections = connection.execute(
        """SELECT c.id,c.kind,c.user,c.time,old.name AS old_class,new.name AS new_class,f.video,f.frame_idx
           FROM correction c LEFT JOIN part_class old ON old.id=c.old_class
           LEFT JOIN part_class new ON new.id=c.new_class LEFT JOIN detection d ON d.id=c.detection_id
           LEFT JOIN frame f ON f.id=d.frame_id ORDER BY c.id DESC LIMIT 100"""
    ).fetchall()
    st.dataframe([dict(row) for row in corrections], width="stretch", hide_index=True)


def _render_classes(connection):
    rows = connection.execute("""SELECT id,name,colour,status,n_verified,precision,recall
                               FROM part_class ORDER BY name""").fetchall()
    triggers=sorted(int(x) for x in load_config().get("retrain_triggers",[10,25,50,100,200,400]))
    display=[]
    for row in rows:
        verified=int(row["n_verified"])
        next_trigger=next((x for x in triggers if x>verified),"—")
        display.append({"Class":row["name"],"Status":row["status"],"Colour":row["colour"],
                        "Verified":verified,"Next trigger":next_trigger,
                        "Precision":row["precision"],"Recall":row["recall"],
                        "Gate progress":min(1.0,verified/30)})
    badge={"UNKNOWN":"#64748b","LABELLED":"#2563eb","LEARNING":"#16a34a","CANDIDATE":"#d97706","AUTO":"#7c3aed"}
    table=["<table style='width:100%;border-collapse:collapse'><tr><th>Class</th><th>Status</th><th>Verified</th><th>Next trigger</th><th>Precision</th><th>Recall</th><th>Progress to 30</th></tr>"]
    for row in display:
        pct=round(100*row["Gate progress"])
        table.append(f"<tr><td>{row['Class']}</td><td><span style='background:{badge[row['Status']]};color:white;padding:3px 9px;border-radius:10px'>{row['Status']}</span></td><td>{row['Verified']}</td><td>{row['Next trigger']}</td><td>{row['Precision'] if row['Precision'] is not None else '—'}</td><td>{row['Recall'] if row['Recall'] is not None else '—'}</td><td><progress value='{pct}' max='100'></progress> {pct}%</td></tr>")
    table.append("</table>")
    st.markdown("".join(table),unsafe_allow_html=True)
    pending=connection.execute("""SELECT c.name,p.n_verified,p.trigger,p.time FROM pending_retrain p
                                 JOIN part_class c ON c.id=p.class_id ORDER BY p.id DESC""").fetchall()
    st.subheader("Pending retrains")
    if pending: st.dataframe([dict(row) for row in pending],width="stretch",hide_index=True)
    else: st.caption("No pending retrain triggers.")


def _render_models(connection):
    rows=connection.execute("""SELECT id,weights_path,metrics_json,gate_result,deployed_at
                                FROM model_version ORDER BY id""").fetchall()
    display=[]
    for row in rows:
        try: metrics=json.loads(row["metrics_json"] or "{}")
        except json.JSONDecodeError: metrics={}
        decision=metrics.get("decision",{})
        candidate=metrics.get("candidate",{})
        new_classes=decision.get("new_classes") or ([decision["new_class"]] if decision.get("new_class") in candidate else [])
        table=candidate.get(decision.get("decided_on") or ("provisional" if decision.get("provisional") else "live")) \
            if "live" in candidate else candidate          # live gate: per-table metrics; heldout gate: flat
        def _min(key):
            values=[(table or {}).get(c,{}) or {} for c in new_classes]
            values=[v.get(key) for v in values if v.get(key) is not None]
            return round(min(values),3) if values else None
        display.append({"Version":metrics.get("registration",{}).get("version",metrics.get("version",Path(row["weights_path"]).stem)),
                        "Weights":Path(row["weights_path"]).name,"Gate":row["gate_result"] or "not evaluated",
                        "New classes":", ".join(new_classes) or "—",
                        "Stability":f"{decision.get('stability_count','—')}/{decision.get('stability_required','—')}",
                        "New class min P":_min("precision"),"New class min R":_min("recall"),
                        "Deployed":row["deployed_at"] or "—"})
    st.subheader("Model gate history")
    if display:
        st.dataframe(display,width="stretch",hide_index=True)
        for row,shown in zip(rows,display):
            try: metrics=json.loads(row["metrics_json"] or "{}")
            except json.JSONDecodeError: metrics={}
            decision=metrics.get("decision")
            if decision and decision.get("reasons"):
                with st.expander(f"{shown['Version']} gate details"):
                    st.write("\n".join(f"• {reason}" for reason in decision["reasons"]))
    else:
        st.caption("No model versions have been registered yet.")


def main():
    st.set_page_config(page_title="BrickLoop", page_icon="🧱", layout="wide")
    st.title("🧱 BrickLoop")
    st.caption("Human-in-the-loop LEGO Technic part discovery")
    config = load_config()
    connection = database()
    memory = PrototypeMemory.load(config["prototypes_dir"])

    with st.sidebar:
        st.header("Replay")
        video_names = [Path(dataset).name for dataset in config["datasets"]]
        video = st.selectbox("Video", video_names)
        model_name = st.selectbox("Model", ["m0", "best", "v1", "v2", "v3", "v4"], index=0)
        threshold = st.slider("Novelty threshold", 0.0, 1.0,
                              float(config["novelty_threshold"]), 0.01)
        clicks = connection.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        st.metric("User clicks", clicks)

    model_row = _model_version(connection, config, model_name)
    if model_row is None:
        st.warning(f"No cached results for {model_name}. Run replay with that model first. The dashboard does not run inference.")
        model_version = -1
    else:
        model_version = int(model_row["id"])
    # Lazy tabs: only the selected tab runs (the Classes / Test review checks take tens of seconds and the
    # live camera tab reruns while the worker writes key frames).
    live_tab, inbox_tab, review_tab, classes_tab, models_tab, camera_tab, test_tab = st.tabs(
        ["Live", "New parts", "Review", "Classes", "Models", "Live camera", "Test review"],
        key="main_tabs", on_change="rerun")
    if live_tab.open:
        with live_tab:
            if model_version >= 0:
                _render_live(connection, config, video, model_version, model_name, memory, threshold)
    if inbox_tab.open:
        with inbox_tab:
            _render_inbox(connection, config, video)
    if review_tab.open:
        with review_tab:
            _render_review(connection, config, video, model_version, model_name, memory)
    if classes_tab.open:
        with classes_tab:
            _render_classes(connection)
            live_retrain.render_classes_live(connection, config)
    if models_tab.open:
        with models_tab:
            live_retrain.render_models_live(connection, config)
            _render_models(connection)
    if camera_tab.open:
        with camera_tab:
            live_camera.render(connection, config)
    if test_tab.open:
        with test_tab:
            test_review.render(connection, config)

if __name__ == "__main__":
    main()
