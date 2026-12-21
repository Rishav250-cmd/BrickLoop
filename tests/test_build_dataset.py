from train.build_dataset import allocate, spread


def test_allocate_respects_cap_and_max_share():
    q=allocate({'a':100,'b':5,'c':60},80,.5)
    assert sum(q.values())<=80 and q['b']==5
    assert all(n<=.5*sum(q.values()) for n in q.values())
    q=allocate({'a':100,'b':10},80,.5)
    assert q=={'a':10,'b':10}


def test_spread_is_even_and_ordered():
    items=list(range(100))
    s=spread(items,5)
    assert s==[0,25,50,74,99] or (s[0]==0 and s[-1]==99 and len(s)==5)
    assert spread(items[:3],10)==[0,1,2] and spread(items,0)==[]


LEGEND={'friction_pin_2L':4,'frictionless_pin_2L':4,'long_friction_pin_3L':2,'axle_pin_3L':3,
        'L_beam_2x4_black':2,'L_beam_3x5_yellow':2,'beam_1x7_yellow':2,'beam_1x5_yellow':3}


def _frame(known_counts,pins=2,blur=0.1):
    from train.gate import NAMES
    known=[(NAMES.index(n),None) for n,c in known_counts.items() for _ in range(c)]
    return {'known':known,'polygons':[None]*pins,'blur_score':blur}


def test_consistency_keeps_only_exact_part_set():
    from train.build_dataset import consistency_reason
    full={n:c for n,c in LEGEND.items() if n!='long_friction_pin_3L'}
    assert consistency_reason(_frame(full),LEGEND,.47) is None
    assert consistency_reason(_frame(full,blur=.9),LEGEND,.47)=='blurred'
    assert 'long_friction_pin_3L-1' in consistency_reason(_frame(full,pins=1),LEGEND,.47)
    missing=dict(full,L_beam_3x5_yellow=1)
    assert 'L_beam_3x5_yellow-1' in consistency_reason(_frame(missing),LEGEND,.47)
    assert consistency_reason(_frame(missing),LEGEND,.47,tolerate_missing=1) is None
    extra=dict(full,beam_1x5_yellow=4)
    assert consistency_reason(_frame(extra),LEGEND,.47,tolerate_missing=5) is not None  # extras never tolerated
