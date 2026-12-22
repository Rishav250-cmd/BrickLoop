"""Audited review corrections, prototype updates, and retrain triggers."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np

from core.config import load_config
from core.events import log_event
from core.prototypes import PrototypeMemory


def _embedding(connection, detection_id: int) -> np.ndarray | None:
    row = connection.execute("SELECT dimension,vector FROM detection_embedding WHERE detection_id=?", (detection_id,)).fetchone()
    return np.frombuffer(row["vector"], dtype=np.float32, count=row["dimension"]).copy() if row else None


def _recount(connection, class_id: int, config: dict) -> int:
    count = connection.execute("SELECT COUNT(*) FROM label WHERE class_id=? AND verified=1", (class_id,)).fetchone()[0]
    status = connection.execute("SELECT status FROM part_class WHERE id=?", (class_id,)).fetchone()[0]
    if status == "LABELLED" and count >= 10:
        status = "LEARNING"
    connection.execute("UPDATE part_class SET n_verified=?,status=? WHERE id=?", (count, status, class_id))
    triggers = sorted(int(x) for x in config.get("retrain_triggers", [10,25,50,100,200,400]))
    for trigger in triggers:
        if count >= trigger:
            connection.execute("INSERT OR IGNORE INTO pending_retrain(class_id,n_verified,trigger) VALUES (?,?,?)",
                               (class_id, count, trigger))
    return count


def _record(connection, detection_id, old_class, new_class, kind, user, model_version):
    cur = connection.execute("""INSERT INTO correction(detection_id,old_class,new_class,kind,user,model_version)
                                VALUES (?,?,?,?,?,?)""",
                             (detection_id, old_class, new_class, kind, user, model_version))
    return int(cur.lastrowid)


def _memory(config):
    return PrototypeMemory.load(config["prototypes_dir"])


def _save(memory, config):
    memory.save(config["prototypes_dir"])


def _set_verified_label(connection, detection_id, class_id, user, hard_example=False):
    row = connection.execute("SELECT polygon FROM detection WHERE id=?", (detection_id,)).fetchone()
    connection.execute("UPDATE detection SET class_id=? WHERE id=?", (class_id,detection_id))
    existing=connection.execute("SELECT id FROM label WHERE detection_id=? ORDER BY id DESC LIMIT 1",(detection_id,)).fetchone()
    if existing:  # a propagated label becomes the human answer (source/propagated_from reset)
        connection.execute("UPDATE label SET class_id=?,polygon=?,verified=1,user=?,hard_example=?,source='human',propagated_from=NULL WHERE id=?",
                           (class_id,row["polygon"] if row else None,user,int(hard_example),existing["id"]))
    else:
        connection.execute("INSERT INTO label(detection_id,class_id,polygon,verified,user,hard_example) VALUES (?,?,?,?,?,?)",
                           (detection_id,class_id,row["polygon"] if row else None,1,user,int(hard_example)))


def confirm_detection(connection, detection_id: int, class_id: int | None = None, *, user="demo", config=None, log=True):
    config = config or load_config()
    detection = connection.execute("SELECT class_id,model_version FROM detection WHERE id=?", (detection_id,)).fetchone()
    if detection is None: raise ValueError(f"Detection {detection_id} does not exist")
    class_id = int(class_id if class_id is not None else detection["class_id"])
    if class_id is None: raise ValueError("A suggested class is required")
    old = detection["class_id"]
    _set_verified_label(connection,detection_id,class_id,user)
    if old != class_id: _record(connection,detection_id,old,class_id,"relabel",user,detection["model_version"])
    vector = _embedding(connection,detection_id)
    if vector is not None:
        memory = _memory(config); memory.add(vector,class_id); _save(memory,config)
    count = _recount(connection,class_id,config); connection.commit()
    if log: log_event(connection,"confirm",detection_id=detection_id,class_id=class_id,n_items=1)
    return {"class_id":class_id,"n_verified":count}


def correct_detection(connection, detection_id: int, *, kind: str, class_id: int | None = None,
                      user="demo", config=None, log=True):
    config = config or load_config()
    row = connection.execute("SELECT class_id,model_version FROM detection WHERE id=?", (detection_id,)).fetchone()
    if row is None: raise ValueError(f"Detection {detection_id} does not exist")
    old = row["class_id"]; vector = _embedding(connection,detection_id)
    if kind not in {"relabel","not-a-part","delete"}: raise ValueError("Unsupported correction")
    if kind == "relabel" and class_id is None: raise ValueError("Choose a class")
    _record(connection,detection_id,old,class_id,
            "not-a-part" if kind in {"not-a-part","delete"} else "relabel",user,row["model_version"])
    memory = _memory(config)
    if kind == "relabel":
        _set_verified_label(connection,detection_id,int(class_id),user,hard_example=True)
        if vector is not None: memory.add(vector,int(class_id))
        if old is not None and old != class_id: _recount(connection,int(old),config)
        _recount(connection,int(class_id),config)
        if log: log_event(connection,"relabel",detection_id=detection_id,class_id=int(class_id),n_items=1)
    elif kind == "not-a-part":
        connection.execute("DELETE FROM label WHERE detection_id=?",(detection_id,))
        connection.execute("UPDATE detection SET class_id=NULL WHERE id=?",(detection_id,))
        if vector is not None: memory.add_ignore(vector)
        if old is not None: _recount(connection,int(old),config)
        if log: log_event(connection,"not_a_part",detection_id=detection_id,n_items=1)
    else:
        connection.execute("DELETE FROM label WHERE detection_id=?",(detection_id,))
        connection.execute("UPDATE detection SET deleted=1 WHERE id=?",(detection_id,))
        if old is not None: _recount(connection,int(old),config)
        if log: log_event(connection,"delete",detection_id=detection_id,n_items=1)
    _save(memory,config); connection.commit()
    return {"old_class":old,"new_class":class_id,"kind":kind}


def mark_missed(connection, video: str, frame_idx: int, bbox, class_id: int, *, user="demo", config=None,
                polygon=None, embedding=None):
    """Add a human box (optionally with a mask polygon and an embedding, which also becomes a prototype)."""
    config = config or load_config()
    frame = connection.execute("SELECT id FROM frame WHERE video=? AND frame_idx=?",(video,frame_idx)).fetchone()
    if frame is None: raise ValueError("Frame does not exist")
    polygon_json=json.dumps(np.asarray(polygon,dtype=float).tolist()) if polygon is not None else None
    cur=connection.execute("""INSERT INTO detection(frame_id,track_id,class_id,confidence,bbox,polygon,model_version,source)
                           VALUES (?,NULL,?,1.0,?,?,NULL,'human')""",(frame["id"],class_id,json.dumps(list(map(float,bbox))),polygon_json))
    did=int(cur.lastrowid)
    connection.execute("INSERT INTO label(detection_id,class_id,polygon,verified,user,hard_example) VALUES (?,?,?,1,?,1)",
                       (did,class_id,polygon_json,user))
    if embedding is not None:
        vector=np.asarray(embedding,dtype=np.float32).reshape(-1)
        connection.execute("INSERT OR REPLACE INTO detection_embedding(detection_id,dimension,vector) VALUES (?,?,?)",
                           (did,vector.size,vector.tobytes()))
        memory=_memory(config); memory.add(vector,int(class_id)); _save(memory,config)
    _record(connection,did,None,class_id,"missed",user,None)
    count=_recount(connection,class_id,config); connection.commit()
    log_event(connection,"missed",detection_id=did,class_id=class_id,n_items=1)
    return {"detection_id":did,"n_verified":count}


def similar_detections(connection, detection_id: int, *, threshold=.85, limit=20, video: str | None = None):
    """Detections of the same class with embedding similarity >= threshold (optionally one video/session only)."""
    current=connection.execute("SELECT class_id FROM detection WHERE id=?",(detection_id,)).fetchone()
    vector=_embedding(connection,detection_id)
    if current is None or vector is None or current["class_id"] is None: return []
    rows=connection.execute("""SELECT d.id,e.dimension,e.vector FROM detection d
                              JOIN detection_embedding e ON e.detection_id=d.id JOIN frame f ON f.id=d.frame_id
                              WHERE d.class_id=? AND d.id<>? AND (? IS NULL OR f.video=?)""",
                            (current["class_id"],detection_id,video,video)).fetchall()
    scored=[]
    for row in rows:
        other=np.frombuffer(row["vector"],dtype=np.float32,count=row["dimension"])
        if len(other)!=len(vector): continue
        sim=float(np.dot(vector,other)/(max(np.linalg.norm(vector)*np.linalg.norm(other),1e-12)))
        if sim>=threshold: scored.append((sim,int(row["id"])))
    return [did for _,did in sorted(scored,reverse=True)[:limit]]


def fix_similar(connection, detection_id: int, class_id: int, *, user="demo", config=None, video: str | None = None,
                ids: list[int] | None = None):
    ids=similar_detections(connection,detection_id,video=video) if ids is None else ids
    for did in ids: correct_detection(connection,did,kind="relabel",class_id=class_id,user=user,config=config,log=False)
    log_event(connection,"bulk_fix",detection_id=detection_id,class_id=class_id,n_items=len(ids))
    return ids


def undo_last_correction(connection, *, user="demo", config=None):
    config=config or load_config()
    row=connection.execute("SELECT * FROM correction WHERE undone=0 ORDER BY id DESC LIMIT 1").fetchone()
    if row is None: return False
    did=row["detection_id"]
    memory=_memory(config)
    vector=_embedding(connection,did) if did is not None else None
    if did is not None and row["new_class"] is not None and vector is not None:
        memory.remove_embedding(vector,int(row["new_class"]))
    if row["kind"] == "not-a-part" and vector is not None:
        memory.remove_ignore(vector)
    if did is not None and connection.execute("SELECT 1 FROM detection WHERE id=?",(did,)).fetchone():
        if row["old_class"] is None:
            connection.execute("DELETE FROM label WHERE detection_id=?",(did,))
            connection.execute("UPDATE detection SET class_id=NULL,deleted=0 WHERE id=?",(did,))
        else:
            _set_verified_label(connection,did,int(row["old_class"]),user)
            connection.execute("UPDATE detection SET deleted=0 WHERE id=?",(did,))
            if vector is not None: memory.add(vector,int(row["old_class"]))
            _recount(connection,int(row["old_class"]),config)
        if row["new_class"] is not None: _recount(connection,int(row["new_class"]),config)
    connection.execute("UPDATE correction SET undone=1 WHERE id=?",(row["id"],))
    if did is not None:   # undo removes what the answer propagated (core/propagation.py)
        connection.execute("DELETE FROM propagated_background WHERE from_correction=?",(row["id"],))
        connection.execute("""DELETE FROM label WHERE source='propagated' AND propagated_from IN
                              (SELECT id FROM label WHERE detection_id=?)""",(did,))
    connection.commit()
    _save(memory,config)
    if did is not None:
        from core.propagation import propagate_for_detection
        propagate_for_detection(connection,did,config)
    log_event(connection,"undo",detection_id=did,class_id=row["old_class"],n_items=1)
    return True
