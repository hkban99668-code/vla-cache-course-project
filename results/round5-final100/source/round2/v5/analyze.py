"""NumPy CPU, train and evaluate each suite separately on complete episodes."""
import json,math,sys
from pathlib import Path
import numpy as np
def cost(a,b):
    assert len(a)==len(b)==7 and abs(a[-1])==abs(b[-1])==1
    g=int(a[-1]!=b[-1])
    return [math.dist(a[:3],b[:3])/.4433838091385869+math.dist(a[3:6],b[3:6])/.1279689164229613+g,g]
def read(d,suite):
    data={}
    for f in sorted((d/'done').glob(suite+'_*.json')):
        e=json.loads(f.read_text())
        key=e['task'],e['state']
        assert key not in data and key[0]<8 and key[1]<40
        rows=[]
        for h in e['steps']:
            r=json.loads((d/'samples'/f'{f.stem}_{h}.json').read_text())
            assert (r['task'],r['state'],r['step'],r['suite'])==(*key,h,suite)
            b=np.array(cost(r['acts']['v2'],r['full']))
            options=list(r['swaps'].values())
            x=np.array([q['x'] for q in options],float).reshape(-1,29)
            a=np.array([cost(q['action'],r['full']) for q in options]).reshape(-1,2)
            assert np.isfinite(x).all() and np.isfinite(a).all() and np.isfinite(b).all()
            rows.append((x,a,b))
        assert rows
        data[key]=rows
    return data
def dot(a,b):
    return np.einsum('ij,j...->i...',a,b)
def fit(data):
    train=[(x,b[0]-a[:,0]) for (t,s),rows in data.items() if s<30 for x,a,b in rows if len(x)]
    x,y=map(np.concatenate,zip(*train))
    mu=x.mean(0); sd=x.std(0).clip(1e-6)
    def design(x):return np.column_stack([np.ones(len(x)),(x-mu)/sd])
    z=design(x)
    changed=abs(y)>1e-10
    assert changed.any()
    def ridge(a,b):
        return np.linalg.solve(dot(a.T,a)+len(a)*np.diag([1e-7]+[.1]*(a.shape[1]-1)),dot(a.T,b))
    beta=ridge(z,y)
    cond=ridge(z[changed],y[changed])
    theta=np.zeros(z.shape[1])
    reg=len(z)*np.diag([1e-7]+[.01]*(z.shape[1]-1))
    def sigmoid(x):return 1/(1+np.exp(-x.clip(-30,30)))
    for _ in range(15):
        p=sigmoid(dot(z,theta))
        theta-=np.linalg.solve(dot(z.T*(p*(1-p)),z)+reg,dot(z.T,p-changed)+dot(reg,theta))
    def predict(x):
        a=design(x)
        return dot(a,beta),sigmoid(dot(a,theta))*(dot(a,cond))
    return predict,dict(mu=mu,sd=sd,beta=beta,cond=cond,theta=theta)
def report(data,dest):
    n=sum(s<30 for t,s in data)
    out=dict(train=n,dev=len(data)-n)
    if n<16 or len(data)==n:return out
    predict,params=fit(data)
    np.savez(dest,**params)
    scores=[]; grips=[]; counts=[]; keys=[]
    for key,rows in sorted(data.items()):
        if key[1]<30:continue
        frames=[]
        for x,a,b in rows:
            pred=predict(x)
            assert all(np.isfinite(u).all() for u in pred)
            ids=[int(u.argmax()) if len(u) and u.max()>.01 else -1 for u in pred]
            counts.append([i>=0 for i in ids])
            r,h=[a[i] if i>=0 else b for i in ids]
            matched=a.mean(0) if ids[1]>=0 else b
            oracle=min([b,*a],key=lambda q:q[0])
            frames.append([b,r,h,matched,oracle])
        keys.append(key)
        scores.append(np.mean(frames,axis=0)[:,0])
        grips.append(np.sum(frames,axis=0)[:,1])
    names=['v2','ridge','hurdle','matched','oracle']
    out.update(error=dict(zip(names,np.mean(scores,0).tolist())),grip=dict(zip(names,np.sum(grips,0).tolist())),frames=len(counts),swaps=np.sum(counts,0).tolist())
    rng=np.random.default_rng(42)
    tasks=np.array(keys)[:,0]
    ids=np.hstack([rng.choice(idx,(5000,len(idx))) for t in np.unique(tasks) for idx in [np.where(tasks==t)[0]]])
    for j in [0,1,3]:
        delta=np.array(scores)[:,2]-np.array(scores)[:,j]
        out['vs_'+names[j]]=np.quantile(delta[ids].mean(1),[.025,.975]).tolist()
    return out
if __name__=='__main__':
    root=Path(__file__).resolve().parent
    result={}
    for d in sorted(root.glob('w[0-9]*')):
        for suite in ['spatial','goal','object']:
            data=read(d,suite)
            if data:result[d.name+'_'+suite]=report(data,d/suite)
    tmp=root/'metrics.tmp'
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
    tmp.replace(root/'metrics.json')
    print(result)
