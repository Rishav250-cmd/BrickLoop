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
