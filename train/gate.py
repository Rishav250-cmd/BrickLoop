"""Held-out polygon metrics and promotion gate for a retrained YOLO-seg model.

All metrics live in the 8-class NAMES order. Each model's predicted class ids are mapped to that
order by *name* (model.names), so a 7-class model such as M0 (no long_friction_pin_3L, later ids
shifted) is scored against exactly the same ground truth as an 8-class candidate. Classes a model
does not know are reported as n/a (None) and skipped by the old-class check.
"""
from __future__ import annotations
import argparse, json, math, re, sqlite3, sys
from collections import Counter
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from core.config import load_config

NAMES=['friction_pin_2L','frictionless_pin_2L','long_friction_pin_3L','axle_pin_3L','L_beam_2x4_black','L_beam_3x5_yellow','beam_1x7_yellow','beam_1x5_yellow']
NEW_CLASS=NAMES[2]
MISS=len(NAMES)  # extra column (missed GT) / extra row (unmatched prediction = false positive)
FRAME_RE=re.compile(r'mov-(\d+)_jpg')

# Section-17 data rule: what a dataset needs before it may be trained.
MIN_VERIFIED_INSTANCES=30
MIN_VIDEOS=2


def frame_index(path) -> int|None:
    m=FRAME_RE.search(Path(path).name); return int(m.group(1)) if m else None


def heldout_cutoff(folder) -> int:
    """Frames with index > cutoff are the gate's held-out test frames (last 10% of the video)."""
    idx=[i for i in (frame_index(p) for p in (Path(folder)/'train/images').glob('*.jpg')) if i is not None]
    if not idx: raise RuntimeError(f'No mov-NNNN frames in {folder}')
    return math.floor(max(idx)*.9)


def is_heldout(folder, idx: int) -> bool:
    return idx>heldout_cutoff(folder)


def check_data_rule(instances_per_video: dict, min_instances=MIN_VERIFIED_INSTANCES, min_videos=MIN_VIDEOS) -> dict:
    """Return {'passed', 'reasons', ...} for the >= 30 instances from >= 2 videos rule."""
    total=sum(instances_per_video.values()); videos=sorted(v for v,n in instances_per_video.items() if n>0)
    reasons=[]
    if total<min_instances: reasons.append(f'only {total} verified new-class instances (< {min_instances})')
    if len(videos)<min_videos: reasons.append(f'instances from {len(videos)} video(s) {videos} (< {min_videos})')
    return {'passed':not reasons,'reasons':reasons,'instances':total,'videos':videos,'per_video':dict(instances_per_video)}


def _confusion_fraction(matrix, new_i):
    """New class mistaken for another class, or another class predicted as the new class, over the
    new-class GT count. Misses and background false positives are excluded (recall/precision cover them)."""
    m=np.asarray(matrix); total=m[new_i,:].sum()
    wrong=m[new_i,:MISS].sum()-m[new_i,new_i]+m[:MISS,new_i].sum()-m[new_i,new_i]
    return float(wrong/max(1,total))


def model_class_names(weights) -> list[str]:
    """Class names of a YOLO weights file, in id order (loads the checkpoint, not the GPU)."""
    from ultralytics import YOLO
    names=YOLO(str(weights)).names
    return [str(names[i]) for i in sorted(names)] if isinstance(names,dict) else [str(n) for n in names]


def new_class_names(candidate_names, baseline_names) -> list[str]:
    """New classes = classes of the candidate that the baseline does not have, compared by NAME (never by id)."""
    base=set(baseline_names)
    return [n for n in candidate_names if n not in base]


def choose_test(new_classes, manifest: dict|None) -> str:
    """'live+heldout' when the candidate was trained on a live dataset or any new class is not one of the
    original 8 (only the live test split has labels for it); 'heldout' only for the original blue-pin round."""
    if (manifest or {}).get('source')=='live' or any(c not in NAMES for c in new_classes): return 'live+heldout'
    if len(new_classes)!=1:
        raise SystemExit(f'heldout gate needs exactly one new class among {NAMES}, got {new_classes or "none"} '
                         '(candidate vs baseline, by name)')
    return 'heldout'


def dataset_name(metrics: dict) -> str:
    reg=(metrics or {}).get('registration') or {}
    snap=reg.get('dataset_snapshot') or Path(reg.get('dataset_manifest') or '').parent.as_posix()
    return Path(snap).name if snap and snap!='.' else '?'


def stability_key_for(new_classes, dataset: str) -> str:
    """Stability is counted per (new-class set, training dataset): retrains of an earlier round never count."""
    return ','.join(sorted(new_classes))+'@'+str(dataset)


def row_stability_key(metrics: dict) -> str|None:
    d=(metrics or {}).get('decision') or {}
    if not d: return None
    if d.get('stability_key'): return d['stability_key']
    classes=d.get('new_classes') or [d.get('new_class',NEW_CLASS)]       # rows gated before the key existed
    return stability_key_for(classes,dataset_name(metrics))


def gate_decision(candidate, baseline, consecutive=2, prior_passes=0, new_class=NEW_CLASS,
                  min_precision=.95, min_recall=.95, max_drop=.02, max_confusion=.02):
    reasons=[]; new=candidate[new_class]
    if new['precision'] < min_precision: reasons.append(f"{new_class} precision {new['precision']:.3f} < {min_precision:.3f}")
    if new['recall'] < min_recall: reasons.append(f"{new_class} recall {new['recall']:.3f} < {min_recall:.3f}")
    old_checked=[]
    for name in NAMES:
        if name==new_class or name not in baseline: continue
        if baseline[name] is None or candidate.get(name) is None: continue  # class unknown to a model: n/a
        old_checked.append(name)
        for metric in ('precision','recall'):
            drop=baseline[name][metric]-candidate[name][metric]
            if drop > max_drop: reasons.append(f"{name} {metric} dropped {drop:.3f} (> {max_drop:.3f})")
    frac=_confusion_fraction(candidate['_confusion'],NAMES.index(new_class))
    if frac >= max_confusion: reasons.append(f"{new_class} confusion {frac:.3f} >= {max_confusion:.3f}")
    passed=not reasons
    stability=(prior_passes+1) if passed else 0
    if passed and stability < consecutive: reasons.append(f"stability: {stability}/{consecutive} consecutive passing retrains")
    return {'passed':passed and stability>=consecutive,'current_pass':passed,'stability_count':stability,
            'stability_required':consecutive,'new_class':new_class,
            'confusion':frac,'old_classes_checked':old_checked,'reasons':reasons}


def prior_consecutive_passes(connection, row_id, new_class=NEW_CLASS, key: str|None=None) -> int:
    """Consecutive metric passes (decision.current_pass) of the gated candidates registered before row_id,
    newest first, with the same stability key (new-class set + training dataset; legacy callers: new_class
    only). A result that failed only on stability is a metric pass; any metric failure ends the run. Rows
    never gated or gated for another round are skipped."""
    n=0
    for _,raw in connection.execute('SELECT id,metrics_json FROM model_version WHERE id<? ORDER BY id DESC',(row_id,)):
        try: m=json.loads(raw or '{}')
        except json.JSONDecodeError: continue
        d=m.get('decision')
        if not d: continue
        if key is not None:
            if row_stability_key(m)!=key: continue
        elif d.get('new_class',NEW_CLASS)!=new_class: continue
        if not d.get('current_pass'): break
        n+=1
    return n


def promote(connection, row_id, candidate, new_class=NEW_CLASS, extra_dbs=(), config_path=None, colour='blue'):
    """Gate passed: new class -> AUTO (created if missing), model marked deployed, config current_model."""
    m=candidate[new_class]
    for con in (connection,*extra_dbs):
        if con.execute('SELECT 1 FROM part_class WHERE name=?',(new_class,)).fetchone() is None:
            con.execute("INSERT INTO part_class(name,colour,status) VALUES(?,?,'AUTO')",(new_class,colour))
        con.execute("UPDATE part_class SET status='AUTO',precision=?,recall=? WHERE name=?",(m['precision'],m['recall'],new_class))
        con.commit()
    connection.execute("UPDATE model_version SET deployed_at=CURRENT_TIMESTAMP WHERE id=?",(row_id,)); connection.commit()
    weights=connection.execute('SELECT weights_path FROM model_version WHERE id=?',(row_id,)).fetchone()[0]
    if config_path is not None:
        cfg=Path(config_path); text=cfg.read_text(); w=Path(weights)
        value=str(w.relative_to(ROOT)) if w.is_relative_to(ROOT) else str(w)
        text,n=re.subn(r'^current_model:.*$',f'current_model: {value}',text,flags=re.M)
        cfg.write_text(text if n else text.rstrip('\n')+f'\ncurrent_model: {value}\n')
    return weights


def demote_if_below(connection, class_id, measured_precision, target=.95):
    """Move an AUTO class back to LEARNING after measured precision falls below target."""
    row=connection.execute('SELECT status FROM part_class WHERE id=?',(class_id,)).fetchone()
    if row and row[0]=='AUTO' and measured_precision < target:
        connection.execute("UPDATE part_class SET status='LEARNING',precision=? WHERE id=?",(measured_precision,class_id)); connection.commit(); return True
    return False

def _poly_mask(poly,w,h):
    m=np.zeros((h,w),np.uint8); p=np.asarray(poly,np.float32).reshape(-1,2)
    if p.max(initial=0)<=1.01: p=p*[w,h]
    cv2.fillPoly(m,[p.astype(np.int32)],1); return m

def _iou(a,b):
    inter=np.logical_and(a,b).sum(); union=np.logical_or(a,b).sum(); return inter/union if union else 0


def class_map(model_names) -> dict[int,int|None]:
    """Model class id -> NAMES index, by name. Unknown names map to None (ignored)."""
    items=model_names.items() if isinstance(model_names,dict) else enumerate(model_names)
    return {int(i):(NAMES.index(n) if n in NAMES else None) for i,n in items}


def heldout_rows(datasets):
    rows=[]
    for folder in map(Path,datasets):
        images=sorted((folder/'train/images').glob('*.jpg'))
        if not images: continue
        cutoff=heldout_cutoff(folder)
        rows.extend((folder.name,p,folder/'train/labels'/(p.stem+'.txt')) for p in images
                    if (frame_index(p) or -1)>cutoff)
    if not rows: raise RuntimeError('No last-10% held-out frames found in annotation folders')
    return rows


def evaluate(model_path, device='mps', imgsz=960, datasets=None, conf=.5):
    """Mask-IoU >= 0.5 greedy matching on held-out frames; returns per-class metrics in NAMES order."""
    from ultralytics import YOLO
    model=YOLO(str(model_path)); cmap=class_map(model.names)
    known={i for i in cmap.values() if i is not None}
    rows=heldout_rows(datasets)
    n=len(NAMES); matrix=np.zeros((n+1,n+1),np.int64); tp=np.zeros(n); fp=np.zeros(n); fn=np.zeros(n)
    new_i=NAMES.index(NEW_CLASS); per_video={}; per_class_video={}
    for video,image_path,label_path in rows:
        if not label_path.exists(): raise RuntimeError(f'Missing held-out GT: {label_path}')
        image=cv2.imread(str(image_path)); h,w=image.shape[:2]; gt=[]
        for line in label_path.read_text().splitlines():
            v=line.split()
            if len(v)<7: continue
            gt.append((int(v[0]),_poly_mask(np.asarray(v[1:],np.float32).reshape(-1,2),w,h)))
        result=model.predict(str(image_path),conf=conf,iou=.5,imgsz=imgsz,device=device,verbose=False)[0]
        pred=[]
        if result.masks is not None:
            for cls,xy in zip(result.boxes.cls.cpu().numpy().astype(int),result.masks.xy):
                cid=cmap.get(int(cls))
                if cid is not None: pred.append((cid,_poly_mask(xy,w,h)))
        pv=per_video.setdefault(video,Counter(frames=0)); pv['frames']+=1
        vc=per_class_video.setdefault(video,np.zeros((3,n),np.int64))  # rows: tp, fp, fn
        used=set()
        for gc,gm in gt:
            score,pi=max(((_iou(gm,pm),pi) for pi,(pc,pm) in enumerate(pred) if pi not in used),default=(0,-1))
            if score>=.5:
                used.add(pi); pc=pred[pi][0]; matrix[gc,pc]+=1
                if gc==pc: tp[gc]+=1; vc[0,gc]+=1
                else: fn[gc]+=1; fp[pc]+=1; vc[2,gc]+=1; vc[1,pc]+=1
            else: matrix[gc,MISS]+=1; fn[gc]+=1; vc[2,gc]+=1; pc=None
            if gc==new_i: pv['tp' if pc==new_i else 'fn']+=1
            elif pc==new_i: pv['fp']+=1
        for pi,(pc,_) in enumerate(pred):
            if pi not in used:
                matrix[MISS,pc]+=1; fp[pc]+=1; per_class_video[video][1,pc]+=1
                if pc==new_i: per_video[video]['fp']+=1
    metrics={nm:({'precision':float(tp[i]/max(1,tp[i]+fp[i])),'recall':float(tp[i]/max(1,tp[i]+fn[i])),
                  'tp':int(tp[i]),'fp':int(fp[i]),'fn':int(fn[i])} if i in known else None)
             for i,nm in enumerate(NAMES)}
    metrics['_per_video_new_class']=({v:{'frames':c['frames'],'gt':c['tp']+c['fn'],'tp':c['tp'],'fp':c['fp'],'fn':c['fn'],
                                         'precision':c['tp']/max(1,c['tp']+c['fp']),'recall':c['tp']/max(1,c['tp']+c['fn'])}
                                      for v,c in sorted(per_video.items())} if new_i in known else None)
    metrics['_per_video']={v:{nm:({'precision':float(a[0,i]/max(1,a[0,i]+a[1,i])),'recall':float(a[0,i]/max(1,a[0,i]+a[2,i])),
                                   'tp':int(a[0,i]),'fp':int(a[1,i]),'fn':int(a[2,i])} if i in known else None)
                              for i,nm in enumerate(NAMES)} for v,a in sorted(per_class_video.items())}
    metrics['_confusion']=matrix.tolist(); metrics['_frames']=len(rows); metrics['_model_names']=[str(x) for x in (model.names.values() if isinstance(model.names,dict) else model.names)]
    return metrics


def _fmt(m,key):
    return '   n/a' if m is None else f'{m[key]:6.3f}'


def format_report(candidate, baseline, decision, data_rule=None) -> str:
    out=[f"Held-out frames: {candidate['_frames']} (last 10% of each video, never trained on)",'',
         f"{'class':24s} {'cand P':>7s} {'cand R':>7s} {'base P':>7s} {'base R':>7s}  check"]
    for nm in NAMES:
        c,b=candidate[nm],baseline[nm]
        if nm==NEW_CLASS: check='new class (P,R >= 0.95)'
        elif b is None or c is None: check='n/a'
        else:
            d=max(b['precision']-c['precision'],b['recall']-c['recall'])
            check='ok' if d<=.02 else f'DROP {d:.3f}'
        out.append(f"{nm:24s} {_fmt(c,'precision'):>7s} {_fmt(c,'recall'):>7s} {_fmt(b,'precision'):>7s} {_fmt(b,'recall'):>7s}  {check}")
    pv=candidate.get('_per_video_new_class') or {}
    out+=['',f'{NEW_CLASS} per video (candidate):',f"{'video':10s} {'frames':>6s} {'GT':>5s} {'TP':>5s} {'FP':>5s} {'FN':>5s} {'P':>6s} {'R':>6s}"]
    for v,r in pv.items():
        out.append(f"{v:10s} {r['frames']:6d} {r['gt']:5d} {r['tp']:5d} {r['fp']:5d} {r['fn']:5d} {r['precision']:6.3f} {r['recall']:6.3f}")
    out+=['',f"confusion {NEW_CLASS} <-> other classes: {decision['confusion']:.3f}"]
    if data_rule is not None:
        out.append(f"data rule (>= {MIN_VERIFIED_INSTANCES} instances, >= {MIN_VIDEOS} videos): {'PASS' if data_rule['passed'] else 'FAIL'} {data_rule.get('per_video',{})}")
    out.append(f"stability: {decision['stability_count']}/{decision.get('stability_required','?')} consecutive metric-passing retrains")
    out.append(f"GATE: {'PASS' if decision['passed'] else 'FAIL'}")
    out+=[f'  - {r}' for r in decision['reasons']]
    return '\n'.join(out)


def _dataset_data_rule(weights_path, con):
    """Data rule recorded in the candidate's dataset manifest (set by register_model.py), if any."""
    row=con.execute('select metrics_json from model_version where weights_path=? order by id desc limit 1',(weights_path,)).fetchone()
    try:
        meta=json.loads(row[0]); meta=meta.get('registration',meta)
        manifest=Path(meta.get('dataset_manifest',''))
    except Exception: return None
    if not manifest.is_file(): return None
    m=json.loads(manifest.read_text())
    if 'data_rule' in m: return m['data_rule']
    per=Counter(f['video'] for f in m.get('frames',[]) for _ in range(f.get('verified_objects',0)))
    return check_data_rule(dict(per))


def _registered(con, model_path):
    row=con.execute('select id,metrics_json from model_version where weights_path=? order by id desc limit 1',(model_path,)).fetchone()
    if not row: raise SystemExit('Candidate weights must be registered as a model_version before gating (scripts/register_model.py)')
    metrics=json.loads(row[1] or '{}'); reg=metrics.get('registration') or {}
    mp=Path(reg.get('dataset_manifest') or '')
    manifest=json.loads(mp.read_text()) if mp.is_file() else None
    return row[0],metrics,manifest


def main():
    p=argparse.ArgumentParser(description='Promotion gate. New classes = candidate classes missing from the baseline (by name).')
    p.add_argument('--model',required=True); p.add_argument('--baseline',default=None,
        help='default: the base model of the candidate\'s dataset (live) / required for the original heldout round')
    p.add_argument('--test',choices=['auto','heldout','live+heldout'],default='auto',
        help='auto (default): live+heldout for live datasets or new classes outside the original 8, else heldout')
    p.add_argument('--test-dir',default=None); p.add_argument('--heldout-limit',type=int,default=None); p.add_argument('--device',default='mps'); p.add_argument('--imgsz',type=int,default=960); p.add_argument('--config',default='config.yaml'); p.add_argument('--db'); p.add_argument('--consecutive',type=int); p.add_argument('--approve',action='store_true',help='live: deploy a PROVISIONAL pass')
    p.add_argument('--unseen-per-session',type=int,default=100,help='live: key frames per camera session NOT in the dataset '
                   'for the old-class check against the baseline detections (0 = off)'); a=p.parse_args()
    cfg=load_config(a.config); db=Path(a.db or cfg['db_path']); consecutive=a.consecutive or cfg.get('gate_consecutive',2)
    db=db if db.is_absolute() else ROOT/db
    model_path=str(Path(a.model).resolve())
    con=sqlite3.connect(db); con.row_factory=sqlite3.Row
    row_id,stored,manifest=_registered(con,model_path)
    baseline=a.baseline or (manifest or {}).get('base_model')
    if baseline is None: p.error('--baseline is required (the candidate\'s dataset names no base model)')
    baseline=str(Path(baseline) if Path(baseline).is_absolute() else ROOT/baseline)
    new_classes=new_class_names(model_class_names(model_path),model_class_names(baseline))
    test=choose_test(new_classes,manifest) if a.test=='auto' else a.test
    if test=='heldout' and ((manifest or {}).get('source')=='live' or any(c not in NAMES for c in new_classes)):
        raise SystemExit(f'--test heldout cannot judge new classes {new_classes}: the 193 video frames have no labels for them. '
                         'Use --test live+heldout (the default).')
    print(f'new classes (candidate vs {Path(baseline).name}, by name): {", ".join(new_classes) or "none"} -> test {test}')
    if test=='live+heldout':
        con.close()
        from train.gate_live import run
        cfg_file=Path(a.config); cfg_file=cfg_file if cfg_file.is_absolute() else ROOT/cfg_file
        run(a.model,baseline,db,cfg_file,a.test_dir,a.device,a.imgsz,consecutive,a.heldout_limit,cfg=cfg,approve_pass=a.approve,unseen_per_session=a.unseen_per_session,
            thresholds=dict(min_precision=cfg.get('gate_new_precision',.95),min_recall=cfg.get('gate_new_recall',.95),
                            max_drop=cfg.get('gate_old_max_drop',.02),max_confusion=cfg.get('gate_max_confusion',.02)))
        return
    new_class=new_classes[0]
    datasets=[Path(x) for x in cfg['datasets']]
    candidate=evaluate(a.model,a.device,a.imgsz,datasets); baseline_m=evaluate(baseline,a.device,a.imgsz,datasets)
    key=stability_key_for([new_class],dataset_name(stored))
    prior=prior_consecutive_passes(con,row_id,key=key)
    decision=gate_decision(candidate,baseline_m,consecutive,prior,new_class=new_class,
                           min_precision=cfg.get('gate_new_precision',.95),min_recall=cfg.get('gate_new_recall',.95),
                           max_drop=cfg.get('gate_old_max_drop',.02),max_confusion=cfg.get('gate_max_confusion',.02))
    decision['stability_key']=key; decision['new_classes']=[new_class]
    data_rule=_dataset_data_rule(model_path,con)
    if data_rule is not None and not data_rule['passed']:
        decision['passed']=False; decision['current_pass']=False; decision['stability_count']=0
        decision['reasons'].append('data rule: '+'; '.join(data_rule['reasons']))
    registration=stored.get('registration') or {k:v for k,v in stored.items() if k not in ('candidate','baseline','decision','data_rule')}
    metrics={'registration':registration,'candidate':candidate,'baseline':baseline_m,'decision':decision,'data_rule':data_rule}; conf=np.asarray(candidate['_confusion'])
    gate_dir=ROOT/'data/gate'; gate_dir.mkdir(parents=True,exist_ok=True); png=gate_dir/f"model_{row_id}_confusion.png"
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,7)); ax.imshow(conf,cmap='Blues')
    for (i,j),v in np.ndenumerate(conf):
        if v: ax.text(j,i,str(v),ha='center',va='center',fontsize=7)
    ax.set_xticks(range(9),NAMES+['miss']); ax.set_yticks(range(9),NAMES+['false positive']); ax.set_xlabel('predicted'); ax.set_ylabel('ground truth'); ax.tick_params(axis='x',rotation=65); fig.tight_layout(); fig.savefig(png,dpi=150); plt.close(fig)
    con.execute('update model_version set metrics_json=?,gate_result=? where id=?',(json.dumps(metrics),('pass' if decision['passed'] else 'fail')+': '+json.dumps(decision['reasons']),row_id)); con.commit()
    (gate_dir/f"model_{row_id}_report.json").write_text(json.dumps(metrics,indent=2))
    print(format_report(candidate,baseline_m,decision,data_rule)); print(f'Confusion matrix: {png}')
    if decision['passed']:
        extra=[]; promoted_in=[str(db)]
        src=Path(((metrics.get('registration') or {}).get('dataset_manifest')) or '')
        if src.is_file():
            sdb=Path(json.loads(src.read_text()).get('db','')); sdb=sdb if sdb.is_absolute() else ROOT/sdb
            if sdb.is_file() and sdb.resolve()!=db.resolve():
                extra.append(sqlite3.connect(sdb)); promoted_in.append(str(sdb))
        cfg_file=Path(a.config); cfg_file=cfg_file if cfg_file.is_absolute() else ROOT/cfg_file
        weights=promote(con,row_id,candidate,new_class=new_class,extra_dbs=extra,config_path=cfg_file)
        print(f"PROMOTED: {new_class} -> AUTO in {' and '.join(promoted_in)}; "
              f"model_version {row_id} deployed; current_model = {weights}")
if __name__=='__main__': main()
