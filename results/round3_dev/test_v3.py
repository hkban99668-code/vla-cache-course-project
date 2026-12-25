from budget_v3 import *
import numpy as np
import random
def test():
    rng=random.Random(7)
    assert len(set(PAIRS))==16
    for t,s in PAIRS:
        order=order_for(t,s)
        assert set(order)==set(ARMS) and order.index('joint')<order.index('matched')
    # Compare effective prefix counts against the float32 mask schedule.
    for _ in range(5000):
        n=rng.randrange(1,131)
        p=np.array([rng.random() for i in LAYERS],np.float32)
        scores=[rng.random() for _ in range(16)]
        base=Budget('v2').decide(p,n,scores,-1)['counts']
        ref=np.maximum.accumulate(np.maximum(1,(p*n).astype(int))).tolist()
        assert base==ref
        for arm in ('risk','joint','matched'):
            b=Budget(arm,[15.,20.,35.,48.] if arm=='matched' else None)
            b.decide(p,n,scores,-1)
            d=b.decide(p,n,scores,1)
            k=d['counts']
            encoded=np.asarray([min(1.,(c+.25)/n) for c in k],np.float32)
            assert np.maximum.accumulate(np.maximum(1,(encoded*n).astype(int))).tolist()==k
            assert len(expand(k))==32
            if arm!='matched':assert all(i<=j for i,j in zip(k,base))
    b=Budget('joint')
    assert [b.decide([.4,.8,.6,.9],50,[.3]*16,g)['phase'] for g in [-1,1,1,1,1]]==[False,True,True,True,False]
    b=Budget('matched',[12.5,20.,25.,32.])
    for i in range(100):b.decide([.2]*4,10 if i<5 else 65,[.2]*16,-1)
    assert b.spent==[1250,2000,2500,3200]
    print('PASS 5000 schedules, phase, paired design, matched recovery')
if __name__=='__main__':test()
