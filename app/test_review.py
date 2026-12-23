"""Dashboard tab "Test review": human answers for the gate's live TEST key frames.

Propagation never labels test frames, so a test frame only counts once every object in it is answered by a
human. This tab shows the progress toward the target (>= live_test_target instances per class from
>= live_min_sessions sessions), then the blocked test frames one at a time, frames with the classes that still
need instances first. Every object is numbered with its crop and suggested class: Confirm all, per object
Relabel / Not a part, Skip, Next. A class that cannot reach the target from the existing test frames can get a
whole train time block moved to test (core/live_testset.py).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import streamlit as st

from app.live_camera import _after_action, _crop, _pending_stamp
from core import live
from core.corrections import confirm_detection


@st.cache_data(show_spinner=False, max_entries=4)
def _progress(db_path: str, cache_dir: str, prototypes_dir: str, stamp: tuple) -> dict:
    from core.config import load_config
    from core.db import init_db
    from core.live_testset import test_progress

    cfg = {**load_config(), "db_path": db_path, "cache_dir": cache_dir, "prototypes_dir": prototypes_dir}
    con = init_db(db_path)
    try:
        return test_progress(con, cfg)
    finally:
        con.close()


@st.cache_data(show_spinner=False, max_entries=16)
def _suggest(db_path: str, cls: str, need: int, stamp: tuple) -> dict | None:
    from core.config import load_config
    from core.db import init_db
    from core.live_testset import suggest_block

    con = init_db(db_path)
    try:
        return suggest_block(con, cls, load_config(), need=need)
    finally:
        con.close()


def _cfg_paths(config):
    return str(config["db_path"]), str(config["cache_dir"]), str(config["prototypes_dir"])


def _render_progress(progress: dict) -> list[str]:
    target, min_s = progress["target"], progress["min_sessions"]
    sessions = sorted({s for per in progress["classes"].values() for s in per})
    html = ["<table style='width:100%;border-collapse:collapse;font-size:0.9em'><tr><th>Class</th>"
            + "".join(f"<th>{s}</th>" for s in sessions) + "<th>Total</th><th>Status</th></tr>"]
    needy = []
    for c, per in progress["classes"].items():
        summ = progress["summary"][c]
        if not summ["ok"]:
            needy.append(c)
        colour = "#16a34a" if summ["ok"] else ("#d97706" if summ["reachable"] else "#dc2626")
        status = ("done" if summ["ok"] else "review pending frames" if summ["reachable"]
                  else "needs more test frames: move a train block")
        cells = "".join(f"<td>{per.get(s, {}).get('clean', 0) or ''}"
                        + (f" <small style='color:#d97706'>+{per[s]['pending']}</small>" if per.get(s, {}).get("pending") else "")
                        + "</td>" for s in sessions)
        html.append(f"<tr><td><b>{c}</b></td>{cells}<td><b>{summ['clean']}</b>/{target} "
                    f"<small>({len(summ['sessions'])}/{min_s} sessions)</small></td>"
                    f"<td><span style='background:{colour};color:white;padding:2px 8px;border-radius:9px'>{status}</span></td></tr>")
    html.append("</table>")
    st.markdown("".join(html), unsafe_allow_html=True)
    st.caption(f"Human-answered instances in clean test frames per session; orange +n = instances in blocked test "
               f"frames that count once answered. Target ≥ {target} per class from ≥ {min_s} sessions.")
    return needy


def _render_block_moves(connection, config, progress: dict, stamp: tuple) -> None:
    from core.live_testset import move_block_to_test

    short = [c for c, s in progress["summary"].items() if not s["reachable"]]
    if not short:
        return
    st.markdown("**Classes that cannot reach the target from existing test frames.** Move a whole time block of a "
                "session from train to test: its frames lose their propagated labels and appear in the review queue; "
                "the key frames around the block become gap frames.")
    for c in short:
        s = progress["summary"][c]
        need = max(s["need_instances"], 1) if not s["need_sessions"] else progress["target"]
        block = _suggest(_cfg_paths(config)[0], c, need, stamp)
        cols = st.columns([4, 1])
        if block is None:
            cols[0].warning(f"{c}: no movable train block shows this class (all locked by an export, or none recorded).")
            continue
        if block["kind"] == "session":
            cols[0].markdown(f"`{c}`: move **the whole session {block['session']}** to test ({len(block['frame_ids'])} "
                             f"key frames, {block['instances']} instances; every class in it keeps enough train data in "
                             "other sessions). Test frames from a separate session are not near-duplicates of train.")
        else:
            dup = block.get("duplicate_similarity")
            cols[0].markdown(f"`{c}`: block in session **{block['session']}**, key frames {block['first_idx']}–"
                             f"{block['last_idx']} ({len(block['frame_ids'])} key frames, {block['instances']} instances"
                             f"{', new test session' if block['new_session'] else ''})")
            if dup is not None and dup >= 0.95:
                cols[0].warning(f"No whole session can be spared for {c}. This block looks like the train frames left in "
                                f"its session (DINOv2 similarity {dup:.2f}): test results on it will be optimistic. "
                                "Better: record one more short session with this part in a new position.")
        if cols[1].button("Move to test", key=f"move_block_{c}"):
            done = move_block_to_test(connection, block["frame_ids"], config)
            _after_action(connection, f"Moved {done['moved']} key frames of {done['session']} to test "
                                      f"(+{done['gap']} gap frames); review them below.")


def _queue(connection, progress: dict, needy: list[str]) -> list[int]:
    blocked = progress["blocked"]
    if not blocked:
        return []
    skipped = set(st.session_state.get("test_review_skipped", []))
    rows = connection.execute(f"""SELECT f.id, f.captured_at,
            (SELECT group_concat(DISTINCT c.name) FROM detection d JOIN part_class c ON c.id=d.class_id
             WHERE d.frame_id=f.id AND d.deleted=0) AS classes
            FROM frame f WHERE f.id IN ({','.join(map(str, blocked))})""").fetchall()
    def priority(r):
        names = set((r["classes"] or "").split(","))
        return (r["id"] in skipped, -len(names & set(needy)), r["captured_at"] or "")
    return [int(r["id"]) for r in sorted(rows, key=priority)]


def _numbered(image_path: str, objects: list) -> object:
    image = cv2.imread(image_path)
    if image is None:
        return None
    for n, o in enumerate(objects, 1):
        x1, y1, x2, y2 = (int(v) for v in json.loads(o["bbox"]))
        colour = (0, 0, 255) if o["_blocking"] else (90, 200, 90)
        cv2.rectangle(image, (x1, y1), (x2, y2), colour, 3)
        cv2.putText(image, str(n), (x1 + 3, max(22, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, 2)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _render_label_conflicts(connection, config) -> None:
    """Gate label conflicts: an old-class label the base model exported (e.g. v4's beam_1x5_yellow on a pen) where
    the candidate says a new class. The gate leaves them out of both classes' scores until answered here."""
    from core.live_testset import answer_label_conflict, pending_label_conflicts

    conflicts = pending_label_conflicts(connection)
    if not conflicts:
        return
    with st.expander(f"Label conflicts from the gate: {len(conflicts)} object(s) to check", expanded=True):
        st.caption("The exported test label came from the base model, the candidate says a new class. Which is right? "
                   "The answer goes to one key frame and is propagated along its track (human test frames are each "
                   "answered); rerun the gate afterwards.")
        for n, c in enumerate(conflicts):
            st.markdown(f"**{c['session']}** · label **{c['label']}** (base model) · candidate: "
                        f"**{', '.join(c['candidates'])}** · {len(c['detection_ids'])} of {c['objects']} objects open")
            for sheet in c["sheets"][:1]:
                if sheet and Path(sheet).is_file():
                    st.image(sheet, width="stretch")
            choices = c["candidates"] + [c["label"]]
            cols = st.columns(len(choices) + 1)
            answer = None
            for k, name in enumerate(choices):
                if cols[k].button(f"It is {name}", key=f"conflict_{n}_{k}", type="primary" if k == 0 else "secondary"):
                    answer = ("class", name)
            if cols[-1].button("Not a part", key=f"conflict_{n}_none"):
                answer = ("none", None)
            if answer:
                count = answer_label_conflict(connection, c["detection_ids"], answer[1], config=config)
                _after_action(connection, f"{c['session']}: {count} detection(s) answered as "
                                          f"{answer[1] or 'not a part'}; rerun the gate.")
            st.divider()


def render(connection, config) -> None:
    from train.live_dataset import frame_objects

    st.caption("The gate tests new classes on live TEST key frames answered by a human (propagation never labels "
               "them). Answer the blocked test frames here until every class has enough test instances.")
    stamp = _pending_stamp(connection, config)
    with st.spinner("Counting test instances…"):
        progress = _progress(*_cfg_paths(config), stamp)
    _render_label_conflicts(connection, config)
    needy = _render_progress(progress)
    _render_block_moves(connection, config, progress, stamp)
    message = st.session_state.pop("camera_message", None)
    if message:
        st.success(message)

    queue = _queue(connection, progress, needy)
    if not queue:
        st.success("No blocked test frames." + ("" if not needy else " Move a train block to test for the classes above."))
        return
    pos = min(st.session_state.get("test_review_pos", 0), len(queue) - 1)
    frame_id = queue[pos]
    frame = connection.execute("SELECT * FROM frame WHERE id=?", (frame_id,)).fetchone()
    names = {r["name"]: int(r["id"]) for r in connection.execute("SELECT id, name FROM part_class ORDER BY name")}
    class_names = {v: k for k, v in names.items()}
    objects = []
    for o in frame_objects(connection, frame_id):
        o = dict(o)
        o["_blocking"] = int(o["id"]) in set(progress["blockers"].get(frame_id, progress["blockers"].get(str(frame_id), [])))
        objects.append(o)
    st.markdown(f"#### Test frame {pos + 1} of {len(queue)} · {frame['video']} · key frame {frame['frame_idx']}")
    top = st.columns([1.2, 1, 1, 3])
    confirmable = [(o["id"], o["class_id"]) for o in objects if o["_blocking"] and o["class_id"] is not None]
    if top[0].button(f"Confirm all ({len(confirmable)})", type="primary", disabled=not confirmable, key="test_confirm_all"):
        live.confirm_all(connection, confirmable, config=config)
        _after_action(connection, f"Confirmed {len(confirmable)} objects in test key frame {frame['frame_idx']}.")
    if top[1].button("Skip", key="test_skip", help="Leave this frame for later (moves to the end of the queue)"):
        st.session_state.setdefault("test_review_skipped", []).append(frame_id)
        st.rerun()
    if top[2].button("Next", key="test_next"):
        st.session_state["test_review_pos"] = (pos + 1) % len(queue)
        st.rerun()
    image = _numbered(frame["image_path"], objects)
    if image is not None:
        st.image(image, width="stretch")
    for n, o in enumerate(objects, 1):
        did = int(o["id"])
        kind = "suggestion" if o["source"] == "few-shot" else "unknown object" if o["class_id"] is None else \
               "missed part" if o["source"] == "human" else "model"
        shown = class_names.get(o["label_class"]) or o["name"] or "?"
        state = ("verified" if o["label_class"] is not None else "not a part" if o["last_correction"] == "not-a-part"
                 else "needs an answer" if o["_blocking"] else "accounted for (confident model detection or background)")
        with st.form(f"test_obj_{frame_id}_{did}", border=True):
            cols = st.columns([1, 3, 3, 1, 1, 1])
            crop = _crop(frame["image_path"], o["bbox"])
            if crop is not None:
                cols[0].image(crop, width=80)
            cols[1].markdown(f"**#{n} · {shown}** {float(o['confidence']):.2f}  \n{kind} · *{state}*")
            options = sorted(names)
            choice = cols[2].selectbox("Class", options, index=options.index(shown) if shown in options else 0,
                                       key=f"test_cls_{did}", label_visibility="collapsed")
            confirm = cols[3].form_submit_button("Confirm", disabled=o["class_id"] is None)
            relabel = cols[4].form_submit_button("Relabel" if o["class_id"] is not None else "Label")
            not_part = cols[5].form_submit_button("Not a part")
        try:
            if confirm:
                confirm_detection(connection, did, o["class_id"], config=config)
                _after_action(connection, f"#{n} confirmed as {shown}")
            elif relabel:
                live.relabel(connection, did, class_id=names[choice], config=config)
                _after_action(connection, f"#{n} → {choice}")
            elif not_part:
                if o["source"] == "model" and o["class_id"] is not None:
                    live.suppress_detection(connection, did, config=config)
                else:
                    live.not_a_part_proposal(connection, did, config=config)
                _after_action(connection, f"#{n} is not a part")
        except ValueError as error:
            st.error(str(error))
