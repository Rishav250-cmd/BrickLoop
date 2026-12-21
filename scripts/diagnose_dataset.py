"""Audit a retraining dataset's labels against ground truth (simulation diagnostic only).

    python scripts/diagnose_dataset.py --dataset data/retrain/v2_multi

New-class frames: compares every label line with the annotation GT of that frame (mask IoU >= 0.5,
greedy): missing GT parts, extra label parts, wrong class; also blurred frames (frame.blur_score >
blur_threshold) and frames whose known-class labels (M0 predictions) differ from the legend counts.
Replay frames: checks the labels equal the source annotation with the hidden class removed and the
7-class M0 ids remapped by name into the 8-class order.
"""
from __future__ import annotations
import argparse, json, re, sqlite3, sys
from collections import Counter, defaultdict
from pathlib import Path
import cv2
import numpy as np
import yaml

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from core.config import load_config
from train.gate import NAMES, NEW_CLASS, frame_index

NEW_ID=NAMES.index(NEW_CLASS)


def read_label(path: Path, w: int, h: int):
    out=[]
    for line in path.read_text().splitlines():
        v=line.split()
        if len(v)>=7:
            pts=(np.asarray(v[1:],np.float32).reshape(-1,2)*[w,h]).astype(np.int32)
            m=np.zeros((h,w),np.uint8); cv2.fillPoly(m,[pts],1); out.append((int(v[0]),m))
    return out


def gt_label_path(video_dir: Path, idx: int) -> Path:
    hits=[p for p in (video_dir/'train/labels').glob('*.txt') if frame_index(p)==idx]
    if len(hits)!=1: raise RuntimeError(f'{len(hits)} GT files for {video_dir.name} frame {idx}')
    return hits[0]


def compare(labels, gt):
    """Greedy mask-IoU matching. Returns Counter(correct, wrong_class, missing, extra) + per-class misses."""
    res=Counter(); per=Counter(); used=set()
    for gc,gm in gt:
        best=(0,-1)
        for li,(lc,lm) in enumerate(labels):
            if li in used: continue
            inter=np.logical_and(gm,lm).sum()
            if inter: best=max(best,(inter/np.logical_or(gm,lm).sum(),li))
        if best[0]>=.5:
            used.add(best[1]); lc=labels[best[1]][0]
            if lc==gc: res['correct']+=1
            else: res['wrong_class']+=1; per[f'wrong:{NAMES[gc]}->{NAMES[lc]}']+=1
        else: res['missing']+=1; per[f'missing:{NAMES[gc]}']+=1
    for li,(lc,_) in enumerate(labels):
        if li not in used: res['extra']+=1; per[f'extra:{NAMES[lc]}']+=1
    return res,per


def audit(dataset: Path, db: Path|None=None):
    cfg=load_config(); manifest=json.loads((dataset/'manifest.json').read_text())
    db=Path(db or manifest['db']); con=sqlite3.connect(db); con.row_factory=sqlite3.Row
    vdirs={Path(d).name:Path(d) for d in cfg['datasets']}
    legend=cfg.get('part_legend') or {n:c for n,c in zip(NAMES,[4,4,2,3,2,2,2,3])}
    expected_known=sum(c for n,c in legend.items() if n!=NEW_CLASS)
    known_rows={r['id'] for r in con.execute('SELECT id,name FROM part_class') if r['name'] in NAMES and r['name']!=NEW_CLASS}
    rows=defaultdict(Counter); kinds=defaultdict(Counter)
    for fr in manifest['frames']:
        v=fr['video']; name=fr['files'][0]; split=fr['split']
        img=cv2.imread(str(dataset/split/'images'/f'{name}.jpg')); h,w=img.shape[:2]
        labels=read_label(dataset/split/'labels'/f'{name}.txt',w,h)
        gt=read_label(gt_label_path(vdirs[v],fr['frame_idx']),w,h)
        known_res,per=compare([x for x in labels if x[0]!=NEW_ID],[x for x in gt if x[0]!=NEW_ID])
        new_res,_=compare([x for x in labels if x[0]==NEW_ID],[x for x in gt if x[0]==NEW_ID])
        r=rows[v]; r['frames']+=1; r.update({f'known_{k}':n for k,n in known_res.items()})
        r['known_gt']+=sum(1 for c,_ in gt if c!=NEW_ID); r['new_missing']+=new_res['missing']; r['new_extra']+=new_res['extra']
        exact=known_res['missing']==known_res['extra']==known_res['wrong_class']==0
        r['frames_exact_known']+=exact
        kinds[v].update(per)
        f=con.execute('SELECT id,blur_score FROM frame WHERE video=? AND frame_idx=?',(v,fr['frame_idx'])).fetchone()
        r['blurred']+=int((f['blur_score'] or 0)>float(cfg['blur_threshold']))
        known_counts=Counter(NAMES[c] for c,_ in labels if c!=NEW_ID)   # known labels = M0 predictions written to the dataset
        r['m0_count_wrong']+=int(any(known_counts[n]!=legend[n] for n in NAMES if n!=NEW_CLASS))
    con.close()
    # Replay: labels must equal source GT minus the hidden class, remapped by name.
    m0_names=yaml.safe_load((ROOT/'data/m0_dataset/data.yaml').read_text())['names']
    rep=Counter()
    for r in manifest['replay']:
        src=Path(r['path']); m=re.match(r'(ezyZip(?:_\d)?)_(\d{6})_(.+)$',src.stem)
        gt=next((ROOT/f"data/annotations/{m.group(1).replace('_','-')}/train/labels").glob(f'*.rf.{m.group(3)}.txt'))
        want=sorted(l.strip() for l in gt.read_text().splitlines() if l.split() and int(l.split()[0])!=NEW_ID)
        have=sorted(l.strip() for l in (dataset/'train/labels'/f"{r['file']}.txt").read_text().splitlines() if l.strip())
        m0lab=[l.split() for l in (ROOT/'data/m0_dataset/train/labels'/f'{src.stem}.txt').read_text().splitlines() if l.strip()]
        by_name_ok=all(NAMES.index(m0_names[int(a[0])])==int(b.split()[0]) for a,b in zip(sorted(m0lab,key=lambda x:x[1:]),sorted(have,key=lambda x:x.split()[1:])))
        rep['frames']+=1; rep['labels']+=len(have); rep['identical_to_gt_minus_pin']+=int(want==have)
        rep['remap_by_name_ok']+=int(by_name_ok); rep['pin_label_present']+=sum(1 for l in have if int(l.split()[0])==NEW_ID)
        rep['inpainted_polygons']+=r['hidden_inpaint_polygons']
    return dict(rows),dict(kinds),dict(rep),expected_known


def print_audit(rows,kinds,rep,expected_known):
    print(f"New-class frames: known-class labels (from M0) vs GT (expected {expected_known} known parts per frame)")
    print(f"{'video':10s} {'frames':>6s} {'GT known':>8s} {'correct':>7s} {'missing':>7s} {'extra':>5s} {'wrong':>5s} {'exact fr':>8s} {'blurred':>7s} {'M0cnt!=':>7s} {'pin miss':>8s} {'pin extra':>9s}")
    tot=Counter()
    for v,r in rows.items():
        tot.update(r)
        print(f"{v:10s} {r['frames']:6d} {r['known_gt']:8d} {r['known_correct']:7d} {r['known_missing']:7d} {r['known_extra']:5d} {r['known_wrong_class']:5d} {r['frames_exact_known']:8d} {r['blurred']:7d} {r['m0_count_wrong']:7d} {r['new_missing']:8d} {r['new_extra']:9d}")
    r=tot; print(f"{'total':10s} {r['frames']:6d} {r['known_gt']:8d} {r['known_correct']:7d} {r['known_missing']:7d} {r['known_extra']:5d} {r['known_wrong_class']:5d} {r['frames_exact_known']:8d} {r['blurred']:7d} {r['m0_count_wrong']:7d} {r['new_missing']:8d} {r['new_extra']:9d}")
    print("Most common label errors per video:")
    for v,k in kinds.items(): print(f"  {v}: {dict(k.most_common(6))}")
    print(f"Replay: {rep}")


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset',type=Path,required=True); ap.add_argument('--db',type=Path); a=ap.parse_args()
    print_audit(*audit(a.dataset,a.db))
