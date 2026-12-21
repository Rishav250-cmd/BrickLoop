"""Register a downloaded retrained model as the next model_version."""
from __future__ import annotations
import argparse, json, re, sqlite3
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from core.config import load_config

def main():
    p=argparse.ArgumentParser(); p.add_argument('--weights',required=True); p.add_argument('--dataset',default='data/retrain/v25_ezyZip-2-snapshot'); p.add_argument('--db',default=None); a=p.parse_args()
    weights=Path(a.weights).expanduser().resolve(); dataset=Path(a.dataset).expanduser().resolve()
    if not weights.is_file(): raise SystemExit(f'Weights not found: {weights}')
    if not (dataset/'manifest.json').is_file(): raise SystemExit(f'Dataset snapshot manifest not found: {dataset}/manifest.json')
    cfg=load_config(); db=Path(a.db or cfg['db_path']); db=db if db.is_absolute() else ROOT/db
    c=sqlite3.connect(db); c.execute('PRAGMA foreign_keys=ON')
    parent=c.execute('SELECT id FROM model_version WHERE weights_path=? ORDER BY id DESC LIMIT 1',(str(Path(cfg['m0_weights']).resolve()),)).fetchone()
    if not parent: raise SystemExit('M0 parent is not registered in this database; initialize the configured database first.')
    version=c.execute('SELECT count(*)+1 FROM model_version WHERE weights_path LIKE ?',('%/v%.pt',)).fetchone()[0]
    metrics={'version':f'v{version}','dataset_snapshot':str(dataset),'dataset_manifest':str(dataset/'manifest.json'),'registered_weights':str(weights)}
    cur=c.execute('INSERT INTO model_version(parent_id,weights_path,metrics_json,gate_result) VALUES(?,?,?,?)',(parent[0],str(weights),json.dumps(metrics),'trained'))
    c.commit(); print(f'Registered v{version} as model_version id {cur.lastrowid}; parent model_version id {parent[0]}')
if __name__=='__main__': main()
