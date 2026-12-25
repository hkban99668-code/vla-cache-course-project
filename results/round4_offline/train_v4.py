"""CPU-only V4 pilots. No simulator, test episodes or V3 outcomes."""
import argparse,csv,hashlib,json,os,sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

ap=argparse.ArgumentParser()
ap.add_argument('--data',type=Path,default=Path('results'))
ap.add_argument('--out',type=Path,required=True)
ap.add_argument('--states',type=int,required=True,choices=range(1,31))
ap.add_argument('--seeds',type=int,nargs='+',default=[7,17,27])
args=ap.parse_args()
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
candidate=args.data/'round2/candidate'
sys.path.insert(0,str(candidate.resolve()))
from policy import ASP
from context_impl import Context
from scorer import load
cfg=json.loads((candidate/'context_rank7.json').read_text())
assert hashlib.sha256((candidate/'context_rank7.pt').read_bytes()).hexdigest()=='3ce7af34ff3b185a6f24cbdcb37fa676c403a3731451253d986cee20d055fcc9'
baseline=load()
suites=['spatial','goal','object']
out=args.out
out.mkdir(exist_ok=True,parents=True)

def get_data(s,valid):
    spatial=s=='spatial'
    folder=args.data/('spatial4090/overnight' if spatial else 'round2/'+s)
    states=range(30,40 if spatial else 38) if valid else range(30 if spatial else args.states)
    splits=['validation'] if valid else (['train','extra'] if spatial else ['train'])
    bank={}
    for split in splits:
        for k in states:
            with (folder/f'{split}_s{k:02}.csv').open() as fp:
                for r in csv.DictReader(fp):
                    t,i,z=[int(r[key]) for key in ('task','step','region')]
                    assert r['suite']=='libero_'+s and 0<=t<8 and int(r['state'])==k and 0<=z<16
                    assert int(r['replaced_count'])==16
                    frame=bank.setdefault((t,k,i),{})
                    assert z not in frame
                    frame[z]=[float(r[key]) for key in cfg['features']+['d_p','d_r','d_g']]
    keys=sorted(bank)
    assert set(q[:2] for q in keys)=={(t,k) for t in range(8) for k in states}
    a=np.array([[bank[q][z] for z in range(16)] for q in keys])
    assert np.isfinite(a).all() and a[:,:,3].min()>=-1e-6 and a[:,:,6:].min()>=0
    a[:,:,3]=np.maximum(0,a[:,:,3])
    x=baseline.preprocess(torch.tensor(a[:,:,:6],dtype=torch.float32))
    y=torch.tensor(a[:,:,6]/cfg['scales'][0]+a[:,:,7]/cfg['scales'][1]+a[:,:,8],dtype=torch.float64 if valid else torch.float32)
    return x,y,np.array([t*50+k for t,k,i in keys])

tr=[get_data(s,False) for s in suites]
va=[get_data(s,True) for s in suites]
assert len(tr[0][0])==11262 and len(va[0][0])==776
print('frames train, validation',[(len(x[0]),len(v[0])) for x,v in zip(tr,va)],flush=True)
def metrics(net,d):
    x,y,g=d
    with torch.no_grad():
        pred=net(x).squeeze(-1)
    z=pred.numpy()
    y=y.numpy()
    def rank(a):
        diff=a[:,:,None]-a[:,None,:]
        ranks=(diff>0).sum(2)+.5*(diff==0).sum(2)-8
        return ranks/np.maximum(1e-9,np.linalg.norm(ranks,axis=1)[:,None])
    def top(a):return np.argsort(-a,axis=1,kind='stable')[:,:4]
    def avg(a):return np.mean([a[g==k].mean() for k in np.unique(g)])
    error=float(np.mean((z-y)**2))
    # Mean observed deviation of the four lowest-scored regions. All frames included.
    proxy=avg(np.take_along_axis(y,top(-z),1).mean(1))
    ok=np.ptp(y,axis=1)>0
    rho=(rank(y)*rank(z)).sum(1)
    hit=(top(y)[:,:,None]==top(z)[:,None,:]).sum((1,2))/4
    return [error,*[np.mean([v[ok&(g==k)].mean() for k in np.unique(g[ok])]) for v in (rho,hit)],proxy]

def fit(seed,hard,control):
    pool=[tr[0]]*3 if control else tr
    torch.manual_seed(seed)
    net=ASP(10)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.001)
    generator=torch.Generator().manual_seed(seed)
    best=float('inf')
    # Identical exposures across arms: 120 batches per suite, round robin.
    for epoch in range(1,101):
        net.train()
        order=[torch.randint(len(x),(120,32),generator=generator) for x,y,g in pool]
        for j in range(120):
            for h,(x,y,g) in enumerate(pool):
                idx=order[h][j]
                a=net(x[idx]).squeeze(-1)
                b=y[idx]
                hi=b.argmax(1,keepdim=True)
                mask=(b.gather(1,hi)-b)>.01
                loss=(a-b).square().mean()+.25*(F.softplus(a-a.gather(1,hi))*mask).sum()/mask.sum().clamp_min(1)
                if hard:
                    # Compare mistakenly low-scored regions to safer alternatives.
                    low=a.detach().argsort(dim=1,stable=True)[:,:4]
                    gap=(b.gather(1,low).unsqueeze(2)-b.unsqueeze(1)-.01).clamp(min=0,max=1)
                    penalty=F.softplus(a.unsqueeze(1)-a.gather(1,low).unsqueeze(2))
                    loss=loss+.25*(penalty*gap).sum()/gap.sum().clamp_min(1)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        net.eval()
        with torch.no_grad():
            mse=np.mean([(net(x).squeeze(-1)-y).square().mean().item() for x,y,g in va])
        assert np.isfinite(mse)
        if mse<best:
            best=mse; ep=epoch
            snapshot={k:v.detach().clone() for k,v in net.state_dict().items()}
        elif epoch-ep>=10:break
    net.load_state_dict(snapshot)
    return net,ep

columns='arm seed suite train_frames validation_frames best_epoch mse spearman top4 low4_risk'.split()
def report(name,seed,net,epoch):
    rows=[]
    for s,d,v in zip(suites,tr,va):
        m=metrics(net,v)
        if name=='frozen_v2' and s=='spatial':
            print('V2 check',m,flush=True)
            assert abs(m[0]-cfg['validation_mse'])<1e-5 and abs(m[1]-cfg['rho'])<1e-5
        rows.append([name,seed,s,len(d[0]) if name not in ('frozen_v2','spatial_control') or s=='spatial' else 0,len(v[0]),epoch,*m])
    filename=out/f'{name}_{seed}.csv'
    with filename.with_suffix('.tmp').open('w') as f:
        w=csv.writer(f);w.writerow(columns);w.writerows(rows)
    filename.with_suffix('.tmp').replace(filename)
    print(name,seed,'epoch',epoch,'macro',np.round(np.mean([r[6:] for r in rows],0),5),flush=True)
report('frozen_v2',7,baseline.model,cfg['best_epoch'])
for seed in args.seeds:
    for name in ['mixed','hard','spatial_control']:
        if (out/f'{name}_{seed}.csv').exists() and (out/f'{name}_{seed}.pt').exists():continue
        net,ep=fit(seed,name=='hard',name=='spatial_control')
        torch.save(net.state_dict(),out/f'{name}_{seed}.pt')
        report(name,seed,net,ep)
