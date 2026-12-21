import json, sqlite3
from scripts.register_model import register


def test_register_stores_dataset_and_reregister_updates(tmp_path):
    db=tmp_path/'hitl.db'; c=sqlite3.connect(db)
    c.execute('CREATE TABLE model_version(id INTEGER PRIMARY KEY AUTOINCREMENT,parent_id INTEGER,weights_path TEXT,metrics_json TEXT,gate_result TEXT,deployed_at TEXT)')
    from core.config import load_config
    from pathlib import Path
    c.execute('INSERT INTO model_version(weights_path,metrics_json) VALUES(?,?)',(str(Path(load_config()['m0_weights']).resolve()),'{}')); c.commit()
    w=tmp_path/'v9.pt'; w.write_bytes(b'x')
    for name,per in (('old',{'a':26}),('new',{'a':20,'b':20})):
        d=tmp_path/name; d.mkdir(); (d/'manifest.json').write_text(json.dumps({'data_rule':{'passed':len(per)>1,'per_video':per}}))
    rid,reg,created=register(w,tmp_path/'old',db); assert created
    rid2,reg2,created2=register(w,tmp_path/'new',db); assert not created2 and rid2==rid
    stored=json.loads(c.execute('SELECT metrics_json FROM model_version WHERE id=?',(rid,)).fetchone()[0])
    assert stored['registration']['dataset_snapshot'].endswith('new') and stored['registration']['data_rule']['passed']
    assert c.execute('SELECT count(*) FROM model_version').fetchone()[0]==2


def test_new_candidate_parent_is_previous_candidate(tmp_path):
    c=sqlite3.connect(tmp_path/'hitl.db')
    c.execute('CREATE TABLE model_version(id INTEGER PRIMARY KEY AUTOINCREMENT,parent_id INTEGER,weights_path TEXT,metrics_json TEXT,gate_result TEXT,deployed_at TEXT)')
    from core.config import load_config
    from pathlib import Path
    c.execute('INSERT INTO model_version(weights_path,metrics_json) VALUES(?,?)',(str(Path(load_config()['m0_weights']).resolve()),'{"version":"m0"}')); c.commit()
    d=tmp_path/'ds'; d.mkdir(); (d/'manifest.json').write_text('{}')
    ids=[]
    for n in (3,4):
        w=tmp_path/f'v{n}.pt'; w.write_bytes(b'x'); ids.append(register(w,d,tmp_path/'hitl.db')[0])
    parents=dict(c.execute('SELECT id,parent_id FROM model_version').fetchall())
    assert parents[ids[0]]==1 and parents[ids[1]]==ids[0]
