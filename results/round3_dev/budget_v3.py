"""Pure CPU policy. Only previous commands and current frozen scores are inputs."""
import math, struct

LAYERS = (2, 6, 9, 11)
WIDTHS = (4, 3, 2, 21)
ARMS = ('v2', 'risk', 'joint', 'matched')
WEIGHT_SHA = '3ce7af34ff3b185a6f24cbdcb37fa676c403a3731451253d986cee20d055fcc9'
PAIRS = tuple((t,s) for s in (30,31) for t in range(8))
TOL = .02

def order_for(t,s):
    # Rotate the baseline and risk-only positions. The control requires joint's cost.
    return (('v2','joint','matched','risk'),('risk','joint','matched','v2'),
            ('joint','v2','risk','matched'),('joint','risk','v2','matched'))[(t+s)%4]

def expand(counts):
    return [0,0]+[k for k,w in zip(counts,WIDTHS) for _ in range(w)]

def raw_counts(proportions,n):
    out=[]
    for p in proportions:
        assert math.isfinite(p) and 0<=p<=1.00001
        out.append(max(out[-1] if out else 0,min(n,max(1,int(struct.unpack("f",struct.pack("f",p*n))[0])))))
    return out

def target(rows):
    # Same episode's realized average by layer, excluding the initial full pass.
    assert len(rows)>1
    return [sum(r['lengths'][0]-r['lengths'][i] for r in rows[1:])/(len(rows)-1)
            for i in LAYERS]

class Budget:
    def __init__(self,arm,means=None):
        assert arm in ARMS
        if arm=='matched':
            assert means and len(means)==4 and sorted(means)==means and 0<=means[0]<=means[-1]<=130
        self.arm=arm
        self.means=means
        self.spent=[0]*4
        self.steps=0
        self.prev=None
        self.hold=0

    def decide(self,proportions,n,scores,previous_grip):
        assert 0<=n<=130 and len(scores)==16 and all(math.isfinite(v) for v in scores)
        raw=raw_counts(proportions,n)
        assert len(raw)==4
        level=sum(sorted(map(float,scores))[-4:])/4
        risk=max(0.,min(1.,(level-.36)/(.61-.36)))
        flip=self.prev is not None and previous_grip!=self.prev
        if flip:self.hold=3
        self.prev=previous_grip
        phase=self.hold>0
        self.hold=max(0,self.hold-1)
        self.steps+=1
        if self.arm=='v2':
            counts=raw
        elif self.arm=='matched':
            # Round cumulative targets, catch up after candidate shortage.
            # Counts must be nondecreasing because pruning is cumulative.
            counts=[]
            for i,mean in enumerate(self.means):
                k=round(self.steps*mean)-self.spent[i]
                counts.append(min(n,max(1,k,counts[-1] if counts else 0)))
        else:
            scale=1-.45*risk
            if phase and self.arm=='joint':scale=min(scale,.25)
            counts=[min(n,max(1,round(k*scale))) for k in raw]
        assert sorted(counts)==counts and counts[-1]<=n
        self.spent=[x+y for x,y in zip(self.spent,counts)]
        return dict(raw=raw,counts=counts,risk=risk,flip=flip,phase=phase,candidates=n)
