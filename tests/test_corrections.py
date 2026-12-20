import numpy as np

from core.config import load_config
from core.corrections import (confirm_detection, correct_detection, fix_similar,
                              mark_missed, similar_detections, undo_last_correction)
from core.db import init_db, insert_row
from core.prototypes import PrototypeMemory


def test_corrections_bulk_undo_and_retrain_status(tmp_path):
    config=load_config(); config["prototypes_dir"]=str(tmp_path/"prototypes")
    connection=init_db(tmp_path/"review.db")
    memory=PrototypeMemory(4); memory.save(config["prototypes_dir"])
    try:
        class_id=insert_row(connection,"part_class",{"name":"blue_pin","colour":"blue","status":"LABELLED"})
        model_id=connection.execute("SELECT id FROM model_version LIMIT 1").fetchone()[0]
        frame_ids=[]; detections=[]
        for i in range(12):
            frame_id=insert_row(connection,"frame",{"video":"ezyZip-2","frame_idx":i*6,"image_path":"x.jpg","blur_score":0.1})
            frame_ids.append(frame_id)
            did=insert_row(connection,"detection",{"frame_id":frame_id,"class_id":None,"confidence":0.9,
                         "bbox":"[1,1,20,20]","polygon":"[]","embedding_idx":10000+i,
                         "model_version":model_id,"source":"model"})
            connection.execute("INSERT INTO detection_embedding VALUES (?,?,?)",(did,4,np.array([1,0,0,0],np.float32).tobytes()))
            detections.append(did)
            if i >= 10:
                connection.execute("UPDATE detection SET class_id=? WHERE id=?",(class_id,did))
        connection.commit()
        for did in detections[:10]: confirm_detection(connection,did,class_id,config=config)
        row=connection.execute("SELECT status,n_verified FROM part_class WHERE id=?",(class_id,)).fetchone()
        assert tuple(row)==("LEARNING",10)
        assert connection.execute("SELECT COUNT(*) FROM pending_retrain WHERE class_id=? AND trigger=10",(class_id,)).fetchone()[0]==1
        assert set(similar_detections(connection,detections[0],threshold=.85))==set(detections[1:])
        fixed=fix_similar(connection,detections[0],class_id,config=config)
        assert len(fixed)==11
        assert connection.execute("SELECT COUNT(*) FROM events WHERE action='bulk_fix'").fetchone()[0]==1
        assert undo_last_correction(connection,config=config)
        assert connection.execute("SELECT undone FROM correction ORDER BY id DESC LIMIT 1").fetchone()[0]==1
        correct_detection(connection,detections[11],kind="not-a-part",config=config)
        assert connection.execute("SELECT action FROM events ORDER BY id DESC LIMIT 1").fetchone()[0]=="not_a_part"
    finally:
        connection.close()


def test_missed_part_is_hard_verified_label(tmp_path):
    config=load_config(); connection=init_db(tmp_path/"missed.db")
    try:
        cid=insert_row(connection,"part_class",{"name":"missed_blue","colour":"blue","status":"LABELLED"})
        insert_row(connection,"frame",{"video":"ezyZip-2","frame_idx":12,"image_path":"x.jpg","blur_score":0.1})
        result=mark_missed(connection,"ezyZip-2",12,[1,2,10,20],cid,config=config)
        label=connection.execute("SELECT verified,hard_example FROM label WHERE detection_id=?",(result["detection_id"],)).fetchone()
        assert tuple(label)==(1,1)
        assert connection.execute("SELECT kind FROM correction ORDER BY id DESC LIMIT 1").fetchone()[0]=="missed"
    finally: connection.close()
