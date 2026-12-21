from train.gate import NAMES, gate_decision


def metrics(value=0.98):
    result={name:{'precision':value,'recall':value} for name in NAMES}
    matrix=[[0]*9 for _ in range(9)]
    matrix[2][2]=100
    result['_confusion']=matrix
    return result


def test_gate_pass_after_required_consecutive_runs():
    result=gate_decision(metrics(),metrics(),consecutive=2,prior_passes=1)
    assert result['passed']


def test_gate_fails_new_class_precision_and_recall():
    candidate=metrics(); candidate[NAMES[2]]={'precision':0.8,'recall':0.9}
    result=gate_decision(candidate,metrics(),consecutive=1)
    assert not result['passed']
    assert any('precision' in reason for reason in result['reasons'])


def test_gate_fails_old_class_drop():
    candidate=metrics(); candidate[NAMES[0]]={'precision':0.95,'recall':0.98}
    result=gate_decision(candidate,metrics(),consecutive=1)
    assert not result['passed']
    assert any(NAMES[0] in reason for reason in result['reasons'])


def test_baseline_without_new_class_is_na_and_skipped():
    from train.gate import NEW_CLASS
    baseline=metrics(); baseline[NEW_CLASS]=None
    result=gate_decision(metrics(),baseline,consecutive=1)
    assert result['passed']
    assert NEW_CLASS not in result['old_classes_checked'] and len(result['old_classes_checked'])==7


def test_class_map_by_name_for_seven_class_m0():
    from train.gate import class_map
    m0={i:n for i,n in enumerate(n for n in NAMES if n!='long_friction_pin_3L')}
    cmap=class_map(m0)
    assert all(NAMES[cmap[i]]==n for i,n in m0.items())
    assert cmap[2]==NAMES.index('axle_pin_3L') and cmap[6]==NAMES.index('beam_1x5_yellow')
    assert class_map({0:'something_else'})[0] is None


def test_confusion_excludes_misses():
    candidate=metrics(); m=candidate['_confusion']; m[2][2]=30; m[2][8]=70   # misses only
    result=gate_decision(candidate,metrics(),consecutive=1)
    assert result['confusion']==0 and not any('confusion' in r for r in result['reasons'])
    m[2][7]=10   # new class predicted as beam_1x5_yellow
    result=gate_decision(candidate,metrics(),consecutive=1)
    assert any('confusion' in r for r in result['reasons'])


def test_data_rule():
    from train.gate import check_data_rule
    assert not check_data_rule({'ezyZip-2':200})['passed']             # one video
    assert not check_data_rule({'ezyZip-2':20,'ezyZip-3':5})['passed']  # < 30 instances
    assert check_data_rule({'ezyZip-2':20,'ezyZip-3':10})['passed']


def _registry():
    import sqlite3
    c=sqlite3.connect(':memory:')
    c.execute('CREATE TABLE model_version(id INTEGER PRIMARY KEY AUTOINCREMENT,parent_id INTEGER,weights_path TEXT,metrics_json TEXT,gate_result TEXT,deployed_at TEXT)')
    c.execute("CREATE TABLE part_class(id INTEGER PRIMARY KEY AUTOINCREMENT,name TEXT UNIQUE,colour TEXT,status TEXT,n_verified INTEGER DEFAULT 0,precision REAL,recall REAL)")
    c.execute("INSERT INTO model_version(weights_path,metrics_json,gate_result) VALUES('best.pt','{\"version\":\"v0\"}','baseline')")
    c.execute("INSERT INTO model_version(parent_id,weights_path,metrics_json,gate_result) VALUES(1,'m0.pt','{\"version\":\"m0\"}','not-evaluated')")
    return c


def _gate_and_store(c, candidate):
    """Register a candidate, gate it the way gate.main does, store the decision."""
    import json
    from train.gate import prior_consecutive_passes
    rid=c.execute("INSERT INTO model_version(parent_id,weights_path,metrics_json,gate_result) VALUES(2,'v.pt','{\"registration\":{}}','trained')").lastrowid
    d=gate_decision(candidate,metrics(),consecutive=2,prior_passes=prior_consecutive_passes(c,rid))
    c.execute('UPDATE model_version SET metrics_json=?,gate_result=? WHERE id=?',
              (json.dumps({'decision':d}),('pass' if d['passed'] else 'fail')+': '+json.dumps(d['reasons']),rid))
    return d


def test_stability_fail_pass_pass_is_two_of_two():
    c=_registry(); bad=metrics(); bad[NAMES[2]]={'precision':1.0,'recall':0.3}
    d1=_gate_and_store(c,bad);       assert not d1['current_pass'] and d1['stability_count']==0
    d2=_gate_and_store(c,metrics()); assert d2['current_pass'] and not d2['passed'] and d2['stability_count']==1
    assert any('stability: 1/2' in r for r in d2['reasons'])   # failed only on stability: still a metric pass
    d3=_gate_and_store(c,metrics()); assert d3['stability_count']==2 and d3['passed'] and d3['reasons']==[]


def test_metric_failure_resets_stability():
    c=_registry(); bad=metrics(); bad[NAMES[0]]={'precision':0.5,'recall':1.0}
    _gate_and_store(c,metrics()); _gate_and_store(c,bad)
    assert _gate_and_store(c,metrics())['stability_count']==1


def test_promote_creates_class_auto_and_updates_config(tmp_path):
    from train.gate import promote
    c=_registry(); rid=c.execute("INSERT INTO model_version(parent_id,weights_path) VALUES(2,'/x/v4.pt')").lastrowid
    cfg=tmp_path/'config.yaml'; cfg.write_text('db_path: data/hitl.db\ncurrent_model: data/weights/m0.pt\n')
    promote(c,rid,metrics(1.0),config_path=cfg)
    assert c.execute("SELECT status FROM part_class WHERE name=?",(NAMES[2],)).fetchone()[0]=='AUTO'
    assert c.execute('SELECT deployed_at FROM model_version WHERE id=?',(rid,)).fetchone()[0]
    assert 'current_model: /x/v4.pt' in cfg.read_text() and 'db_path: data/hitl.db' in cfg.read_text()
