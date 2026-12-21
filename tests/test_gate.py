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
