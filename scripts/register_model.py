"""Register a downloaded retrained model, recording the dataset it was actually trained on.

    python scripts/register_model.py --weights data/weights/v3.pt --dataset data/retrain/v3_clean

--dataset is required: the gate reads the section-17 data rule from <dataset>/manifest.json.
If the weights are already registered, their registration (dataset, manifest) is corrected in
place instead of adding a duplicate model_version; earlier gate results on that row are kept.
"""
from __future__ import annotations
import argparse, json, re, sqlite3
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from core.config import load_config


def registration(weights: Path, dataset: Path, version: str) -> dict:
    manifest=json.loads((dataset/'manifest.json').read_text())
    return {'version':version,'dataset_snapshot':str(dataset),'dataset_manifest':str(dataset/'manifest.json'),
            'registered_weights':str(weights),'data_rule':manifest.get('data_rule')}


def previous_candidate(c, before_id=None):
    """Latest model_version created by registration (a retrained candidate), optionally before an id."""
    for rid,raw in c.execute('SELECT id,metrics_json FROM model_version WHERE id<? ORDER BY id DESC',(before_id or 2**62,)):
        try: m=json.loads(raw or '{}')
        except json.JSONDecodeError: continue
        if m.get('registration') or m.get('decision'): return (rid,)
    return None


def register(weights, dataset, db, parent='previous') -> tuple[int,dict,bool]:
    """parent: 'previous' (latest registered candidate, else M0; Day 3) or 'current' (config current_model,
    the model running live; registered first if missing): live retrains fine-tune the current model."""
    weights=Path(weights).expanduser().resolve(); dataset=Path(dataset).expanduser().resolve()
    if not weights.is_file(): raise SystemExit(f'Weights not found: {weights}')
    if not (dataset/'manifest.json').is_file(): raise SystemExit(f'Dataset manifest not found: {dataset}/manifest.json')
    cfg=load_config(); c=sqlite3.connect(db); c.execute('PRAGMA foreign_keys=ON')
    m=re.match(r'v(\d+)\.pt$',weights.name); version=f'v{m.group(1)}' if m else weights.stem
    existing=c.execute('SELECT id,metrics_json FROM model_version WHERE weights_path=? ORDER BY id DESC LIMIT 1',(str(weights),)).fetchone()
    reg=registration(weights,dataset,version)
    if existing:
        metrics=json.loads(existing[1] or '{}')
        if 'registration' not in metrics and 'candidate' not in metrics: metrics={}
        metrics['registration']=reg
        c.execute('UPDATE model_version SET metrics_json=? WHERE id=?',(json.dumps(metrics),existing[0])); c.commit()
        return existing[0],reg,False
    # Parent = the previous candidate (latest registered retrain); the first candidate's parent is M0.
    if parent=='current':
        cur_w=Path(cfg.get('current_model',cfg['weights'])); cur_w=(cur_w if cur_w.is_absolute() else ROOT/cur_w).resolve()
        parent=c.execute('SELECT id FROM model_version WHERE weights_path=? ORDER BY id DESC LIMIT 1',(str(cur_w),)).fetchone()
        if not parent:
            parent=(c.execute("INSERT INTO model_version(weights_path,metrics_json,gate_result) VALUES(?,'{}','current model')",(str(cur_w),)).lastrowid,)
        reg['parent_weights']=str(cur_w)
    else: parent=previous_candidate(c)
    if not parent:
        parent=c.execute('SELECT id FROM model_version WHERE weights_path=? ORDER BY id DESC LIMIT 1',(str(Path(cfg['m0_weights']).resolve()),)).fetchone()
    if not parent: raise SystemExit('M0 parent is not registered in this database; initialize the configured database first.')
    cur=c.execute('INSERT INTO model_version(parent_id,weights_path,metrics_json,gate_result) VALUES(?,?,?,?)',
                  (parent[0],str(weights),json.dumps({'registration':reg}),'trained'))
    c.commit(); return cur.lastrowid,reg,True


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--weights',required=True); p.add_argument('--dataset',required=True,help='dataset folder used for training, e.g. data/retrain/v3_clean'); p.add_argument('--db',default=None)
    p.add_argument('--parent',choices=['previous','current'],default='previous',help='current: parent = config current_model (live retrains)'); a=p.parse_args()
    cfg=load_config(); db=Path(a.db or cfg['db_path']); db=db if db.is_absolute() else ROOT/db
    row_id,reg,created=register(a.weights,a.dataset,db,a.parent)
    rule=reg['data_rule'] or {}
    print(f"{'Registered' if created else 'Updated registration of'} {reg['version']} (model_version id {row_id}) "
          f"with dataset {reg['dataset_snapshot']}; data rule: {'PASS' if rule.get('passed') else 'FAIL/unknown'} {rule.get('per_video',rule.get('per_class',''))}")
if __name__=='__main__': main()
