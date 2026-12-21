"""Replay M0 with a GT-guided simulated user using an isolated data/sim database."""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import yaml

from core.actions import ignore_cluster,label_cluster
from core.config import load_config
from core.corrections import confirm_detection,correct_detection
from core.db import init_db
from core.events import log_event
from core.infer import Inference
from core.novelty import NoveltyDetector,box_iou
from core.prototypes import PrototypeMemory
from core.suggest import suggest_detection
from scripts.replay import ground_truth_class_boxes,resolve_video


def fresh_copy(source: Path,target: Path):
    source.parent.mkdir(parents=True,exist_ok=True)
    if not source.exists(): return
    src=sqlite3.connect(str(source)); dst=sqlite3.connect(str(target))
    try: src.backup(dst)
    finally: dst.close(); src.close()


def simulate(video: str,max_frames: int|None=None,reset=False,sim_dir: str|None=None,*,
             weights="m0",initial_db: Path|None=None,prototype_source: Path|None=None,
             output_dir: Path|None=None,start_frame: int|None=None,
             stop_at_verified: int|None=None,timeline_name="timeline.csv",step=6,device=None):
    """sim_dir names the data/sim/<sim_dir> database to use (default: the video). Pass an existing
    one (e.g. ezyZip-2) to continue a simulation on another video with the same class and prototypes."""
    sim_dir=sim_dir or video
    config=load_config()
    if device is not None: config["device"]=device
    video_dir=resolve_video(video,config)
    out=Path(output_dir) if output_dir else ROOT/"data"/"sim"/sim_dir
    if sim_dir!=video and not reset and not (out/"hitl.db").exists():
        raise SystemExit(f"--sim-dir {sim_dir}: {out/'hitl.db'} does not exist; run that simulation first")
    tag=video if sim_dir==video else f"{sim_dir}+{video}"
    db_path=out/"hitl.db"; proto_dir=out/"prototypes"; cache_dir=out/"cache"
    if reset and out.exists(): shutil.rmtree(out)
    out.mkdir(parents=True,exist_ok=True)
    if not db_path.exists(): fresh_copy(initial_db or Path(config["db_path"]),db_path)
    proto_dir.mkdir(parents=True,exist_ok=True)
    source_proto=prototype_source or Path(config["prototypes_dir"])/"prototypes.npz"
    target_proto=proto_dir/"prototypes.npz"
    if not target_proto.exists(): shutil.copy2(source_proto,target_proto)
    config.update(db_path=str(db_path),prototypes_dir=str(proto_dir),cache_dir=str(cache_dir))
    names=yaml.safe_load((video_dir/"data.yaml").read_text())["names"]
    connection=init_db(db_path)
    class_id_by_name={row["name"]:int(row["id"]) for row in connection.execute("SELECT id,name FROM part_class")}
    inference=Inference(weights,config=config,db_path=db_path,cache_dir=cache_dir)
    memory=PrototypeMemory.load(proto_dir)
    detector=NoveltyDetector(inference,memory,video=video,persist=True)
    timeline=[]; handled_clusters=set(); milestones={10:None,25:None,50:None}; hidden=config["hidden_class"]
    try:
        frames=inference.process_video(video_dir,step=step,
                                       treat_as_unknown=[hidden] if weights=="m0" else [],
                                       limit=max_frames,start_frame=start_frame)
        for frame in frames:
            truth=ground_truth_class_boxes(video_dir,frame,names)
            result=detector.process_frame(frame,frame["detections"])
            frame_id=connection.execute("SELECT id FROM frame WHERE video=? AND frame_idx=?",(video,frame["frame_idx"])).fetchone()[0]
            clusters=connection.execute("SELECT * FROM novel_cluster WHERE status='asked' ORDER BY id").fetchall()
            for cluster in clusters:
                cid=int(cluster["id"])
                if cid in handled_clusters: continue
                state=json.loads((cache_dir/video/"novel_clusters.json").read_text())
                record=next((c for c in state["clusters"] if int(c.get("id",-1))==cid),{})
                member_ids=[int(x) for x in record.get("member_ids",[])]
                member_rows=[]
                for did in member_ids:
                    row=connection.execute("SELECT d.bbox,f.image_path,f.frame_idx FROM detection d JOIN frame f ON f.id=d.frame_id WHERE d.id=?",(did,)).fetchone()
                    if row: member_rows.append(row)
                hidden_hits=0
                for row in member_rows:
                    member_gt=ground_truth_class_boxes(video_dir,{"image_path":row["image_path"]},names)
                    box=json.loads(row["bbox"] or "[]")
                    hidden_hits+=any(cls==hidden and box_iou(box,gt)>.5 for cls,gt in member_gt)
                if member_rows and hidden_hits/len(member_rows)>=.8:
                    label_cluster(connection,cid,video,new_class_name=hidden,config=config)
                    terminal="labelled"
                    created=connection.execute("SELECT id FROM part_class WHERE name=?",(hidden,)).fetchone()
                    if created: class_id_by_name[hidden]=int(created["id"])
                else:
                    ignore_cluster(connection,cid,video,config=config); terminal="ignored"
                for item in detector.state["clusters"]:
                    if int(item.get("id",-1))==cid: item["status"]=terminal
                detector._save_state()
                handled_clusters.add(cid); memory=PrototypeMemory.load(proto_dir); detector.prototypes=memory
            suggestions=[]
            for proposal in result.get("suggestions",[]):
                if proposal.get("detection_id") is not None:
                    suggestions.append((int(proposal["detection_id"]),proposal,proposal["bbox"]))
            for detection in frame["detections"]:
                if detection.get("class_id") is not None and detection["confidence"]>=config["known_conf"]: continue
                proposal=suggest_detection(memory,detection["embedding"],connection,config["suggest_threshold"])
                if proposal is None: continue
                row=connection.execute("SELECT id FROM detection WHERE frame_id=? AND embedding_idx=? AND source='model'",
                                       (frame_id,next((i for i,d in enumerate(frame["detections"]) if d is detection),-1))).fetchone()
                if row: suggestions.append((int(row["id"]),proposal,detection["bbox"]))
            decisions=[]
            for did,suggestion,bbox in suggestions:
                matches=[cls for cls,gt in truth if box_iou(bbox,gt)>.5]
                decisions.append((did,suggestion,matches[0] if matches else None))
            if decisions and all(actual==suggestion["class_name"] for _,suggestion,actual in decisions):
                for did,suggestion,_ in decisions: confirm_detection(connection,did,suggestion["class_id"],config=config,log=False)
                log_event(connection,"confirm_all",class_id=decisions[0][1]["class_id"],n_items=len(decisions))
            else:
                for did,suggestion,actual in decisions:
                    if actual==suggestion["class_name"]:
                        confirm_detection(connection,did,suggestion["class_id"],config=config)
                    elif actual is None: correct_detection(connection,did,kind="not-a-part",config=config)
                    else: correct_detection(connection,did,kind="relabel",class_id=class_id_by_name[actual],config=config)
            memory=PrototypeMemory.load(proto_dir); detector.prototypes=memory
            hidden_id=class_id_by_name.get(hidden)
            verified=connection.execute("SELECT n_verified,status FROM part_class WHERE id=?",(hidden_id,)).fetchone() if hidden_id else (0,"UNKNOWN")
            clicks=connection.execute("SELECT COUNT(*) FROM events").fetchone()[0]
            timeline.append({"frame":frame["frame_idx"],"clicks_so_far":clicks,"n_verified":verified[0],
                             "class_status":verified[1],"model":Path(inference.weights_path).stem})
            for milestone in milestones:
                if milestones[milestone] is None and verified[0]>=milestone: milestones[milestone]=frame["frame_idx"]
            if stop_at_verified is not None and verified[0]>=stop_at_verified:
                break
        clicks_by_type={}
        for r in connection.execute("SELECT action,COUNT(*) AS n FROM events GROUP BY action"):
            kind="confirm" if r["action"] in {"confirm","confirm_all"} else r["action"]
            clicks_by_type[kind]=clicks_by_type.get(kind,0)+int(r["n"])
        hidden_id=class_id_by_name.get(hidden)
        # Verified labels and label noise per video (each label is checked against its own video's GT).
        noise=0; verified_count=0; per_video={}
        if hidden_id:
            rows=connection.execute("""SELECT l.class_id,d.bbox,f.image_path,f.video FROM label l JOIN detection d ON d.id=l.detection_id
                                      JOIN frame f ON f.id=d.frame_id WHERE l.verified=1 AND d.deleted=0""").fetchall()
            dirs={}
            for row in rows:
                verified_count+=1
                vdir=dirs.setdefault(row["video"],resolve_video(row["video"],config))
                truth=ground_truth_class_boxes(vdir,{"image_path":row["image_path"]},names)
                box=json.loads(row["bbox"] or "[]")
                stats=per_video.setdefault(row["video"],{"verified_labels":0,"verified_new_class":0,"label_noise":0})
                stats["verified_labels"]+=1; stats["verified_new_class"]+=int(row["class_id"]==hidden_id)
                if not any(row["class_id"]==class_id_by_name.get(cls) and box_iou(box,gt)>.5 for cls,gt in truth):
                    noise+=1; stats["label_noise"]+=1
        pending=[dict(r) for r in connection.execute("SELECT c.name,p.n_verified,p.trigger,p.time FROM pending_retrain p JOIN part_class c ON c.id=p.class_id")]
        summary={"video":video,"frames":len(timeline),"total_clicks":timeline[-1]["clicks_so_far"] if timeline else 0,
                 "clicks_by_type":clicks_by_type,"frames_n_verified_reached":milestones,"pending_retrains":pending,
                 "verified_labels":verified_count,"label_noise":noise,"sim_dir":sim_dir,"per_video":per_video}
        (ROOT/"data"/"sim").mkdir(exist_ok=True)
        import csv
        with (out/timeline_name).open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=["frame","clicks_so_far","n_verified","class_status","model"]); writer.writeheader(); writer.writerows(timeline)
        (out/f"{Path(timeline_name).stem}_summary.json").write_text(json.dumps(summary,indent=2))
        print(json.dumps(summary,indent=2)); return summary
    finally:
        inference.close(); connection.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--video",required=True)
    parser.add_argument("--max-frames",type=int); parser.add_argument("--reset",action="store_true")
    parser.add_argument("--sim-dir",help="continue in data/sim/<SIM_DIR> (e.g. ezyZip-2) instead of data/sim/<video>")
    args=parser.parse_args(); simulate(args.video,args.max_frames,args.reset,args.sim_dir)

if __name__=="__main__": main()
