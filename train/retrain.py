"""Fine-tune M0 on an 8-class snapshot and record the resulting model version."""
from __future__ import annotations
import argparse, json, re, shutil, sqlite3, time
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',required=True); p.add_argument('--base',default='data/weights/m0.pt'); p.add_argument('--device',default='mps'); p.add_argument('--imgsz',type=int,default=960); p.add_argument('--epochs',type=int,default=15); p.add_argument('--batch',type=int,default=4); p.add_argument('--export-colab',action='store_true'); p.add_argument('--db',default='data/sim/ezyZip-2/hitl.db'); a=p.parse_args()
    ds=Path(a.dataset).resolve(); base=Path(a.base); base=base if base.is_absolute() else ROOT/base
    if a.export_colab:
        import zipfile, tempfile
        zip_path=ds.with_suffix('.zip')
        with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
            for f in ds.rglob('*'):
                if f.is_file():
                    rel=f.relative_to(ds)
                    if rel.as_posix()=='data.yaml':
                        doc=f.read_text(); doc=re.sub(r'^path:.*$', 'path: .', doc, flags=re.M)
                        z.writestr(f'{ds.name}/data.yaml',doc)
                    else: z.write(f,f'{ds.name}/{rel.as_posix()}')
        print(f'Wrote portable archive {zip_path}'); return
    from ultralytics import YOLO
    model=YOLO(str(base))
    out=ROOT/'data/weights'; out.mkdir(parents=True,exist_ok=True)
    t0=time.perf_counter()
    result=model.train(data=str(ds/'data.yaml'),imgsz=a.imgsz,epochs=a.epochs,batch=a.batch,device=a.device,project=str(ROOT/'data/retrain_runs'),name=ds.name,exist_ok=True,save=True,plots=False,verbose=True,val=False)
    elapsed=time.perf_counter()-t0
    best=Path(result.save_dir)/'weights'/'best.pt'; last=Path(result.save_dir)/'weights'/'last.pt'; weight=best if best.exists() else last
    c=sqlite3.connect(a.db); parent=c.execute('SELECT id FROM model_version WHERE weights_path=? ORDER BY id DESC LIMIT 1',(str(base),)).fetchone(); parent_id=parent[0] if parent else None
    current=c.execute("SELECT coalesce(max(id),0)+1 FROM model_version").fetchone()[0]; dest=out/f'v{current}.pt'; shutil.copy2(weight,dest)
    c.execute('INSERT INTO model_version(parent_id,weights_path,metrics_json,gate_result) VALUES(?,?,?,?)',(parent_id,str(dest),json.dumps({'dataset':str(ds),'epochs':a.epochs,'device':a.device,'elapsed_seconds':elapsed}), 'trained')); c.commit()
    # pending_retrain schema in existing demo DB has no status field; preserve it and record completion in model metrics.
    print(f'Model saved: {dest}; elapsed {elapsed:.1f}s; estimated full run {elapsed/a.epochs*15/60:.1f} min (15 epochs)')
if __name__=='__main__': main()
