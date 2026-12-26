import numpy as np
from plan import zone
from analyze import dot

def load(path):
    with np.load(path) as weights:
        return dict(weights)

def order(base,adapter,features,ids,ks,tokens,mode):
    import scorer
    scores={'v2':scorer.scores(base,features)}
    order=sorted(ids,key=lambda q:scores['v2'][zone(q)])
    if adapter is None or not order:
        return order,0
    tok=tokens[np.array(order,dtype=int)-1]
    z=np.array([zone(q) for q in order])
    def proposal(left,right,kind):
        key=tuple(zip(left,right))
        if key in used:return
        used.add(key)
        other=order.copy()
        for l,r in key:other[l],other[r]=order[r],order[l]
        def side(idx):
            return [*tok[idx].mean(0),*tok[idx,:4].max(0),float(scores['v2'][z[idx]].mean()),float(np.mean([np.sum(z==v) for v in z[idx]]))]
        layers=sum(l<c<=r for l,r in key for c in ks)
        feat=side(left)+side(right)+[len(key),layers,len(order),min(right),max(left)]
        swaps[str(len(swaps))]=dict(pairs=key,kind=kind,x=feat,order=other)
    used=set()
    swaps={}
    for k in sorted(set(ks)):
        if not 0<k<len(order):
            continue
        width0=12
        left=list(range(max(0,k-width0),k))
        right=list(range(k,min(len(order),k+width0)))
        near=sorted((j-i,i,j) for i in left for j in right if z[i]!=z[j])
        if near:
            _,l,r=near[0]
            proposal([l],[r],'near')
        risk=tok[:,3]*(1+tok[:,2])
        for kind,values in [('drift',risk),('attention',tok[:,1])]:
            ll=sorted(left,key=lambda q:-values[q])
            rr=sorted(right,key=lambda q:values[q])
            for n in [1,4]:
                if min(len(ll),len(rr))>=n:proposal(ll[:n],rr[:n],kind+str(n))
    if not swaps:
        return order,0
    options=list(swaps.values())
    x=np.array([item['x'] for item in options],dtype=float)
    a=np.column_stack([np.ones(len(x)),(x-adapter['mu'])/adapter['sd']])
    gain=dot(a,adapter['cond'])/(1+np.exp(-dot(a,adapter['theta']).clip(-30,30)))
    if mode=="ridge":gain=dot(a,adapter["beta"])
    assert np.isfinite(gain).all()
    idx=int(gain.argmax())
    if gain[idx]<=0.01:
        return order,0
    return options[idx]['order'],1
