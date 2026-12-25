"""CPU-only fine-tuning for equal-budget regional prioritization. Lower score = reuse first."""
import sys,os,math,csv,hashlib,json,itertools
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
root=Path(__file__).resolve().parent
os.chdir(root)
candidate=next(d for d in (root.parent/'round2/candidate',root.parent/'r2/candidate') if (d/'context_rank7.pt').is_file())
sys.path.insert(0,str(candidate))
import scorer
from policy import FEATURES
assert hashlib.sha256((candidate/'context_rank7.pt').read_bytes()).hexdigest()=='3ce7af34ff3b185a6f24cbdcb37fa676c403a3731451253d986cee20d055fcc9'
base=scorer.load()
suites=['spatial','goal','object']
def dataset():
    keys=[];raw=[];extra=[];labels=[];valid=[];orig=[]
    for f in sorted(Path('labels').glob('*.csv')):
        with f.open() as stream:
            for key,it in itertools.groupby(csv.DictReader(stream),lambda r:(r['suite'],int(r['task']),int(r['state']),int(r['step']))):
                s,t,k,i=key
                rows=list(it)
                assert s in suites and 0<=t<8 and k in (*range(30),33,34)
                assert [int(r['region']) for r in rows]==list(range(16))
                keys.append(key)
                raw.append([[float(r[x]) for x in FEATURES] for r in rows])
                extra.append([[int(r['legal_region'])/16,int(r['legal_total'])/130,
                               int(r['k2'])/int(r['legal_total']),int(r['k11'])/int(r['legal_total']),
                               int(r['moved'])/480] for r in rows])
                orig.append([float(r['v2_score']) for r in rows])
                labels.append([float(r['delta'] or 0) for r in rows])
                valid.append([int(r['moved'])>0 for r in rows])
    assert len(keys)==len(set(keys))
    x=torch.tensor(raw,dtype=torch.float32);x[:,:,3].clamp_(min=0)
    with torch.no_grad():
        context=base.preprocess(x)
        frozen=base.model(context).squeeze(-1)
        torch.testing.assert_close(frozen,torch.tensor(orig),rtol=0,atol=1e-5)
        feat=torch.cat((context,torch.tensor(extra),frozen.unsqueeze(2)),2)
    assert torch.isfinite(feat).all()
    return keys,feat,torch.tensor(labels,dtype=torch.float64),torch.tensor(valid)
class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.adjust=nn.Sequential(nn.Linear(16,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))
        nn.init.zeros_(self.adjust[-1].weight)
        nn.init.zeros_(self.adjust[-1].bias)
    def forward(self,x):
        return x[...,15]+self.adjust(x).squeeze(-1)
def fit(x,y,mask,seed,epochs):
    torch.manual_seed(seed)
    model=Ranker()
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    gap=y[:,:,None]-y[:,None,:]
    # One orientation per strict preference. Equal costs and non-switchable regions have no ranking target.
    ok=mask[:,:,None]&mask[:,None,:]&(gap>1e-10)
    weight=gap.float().clamp(.02,1)*ok
    weight=weight/weight.sum((1,2),keepdim=True).clamp_min(1e-8)
    active=torch.where(ok.any((1,2)))[0]
    assert len(active)>0
    for _ in range(epochs):
        for b in active[torch.randperm(len(active))].split(32):
            a=model(x[b])
            loss=(F.softplus((a[:,None,:]-a[:,:,None])/.25)*weight[b]).sum((1,2)).mean()
            loss=loss+.025*((a-x[b,:,15])**2).mean()
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
    return model.eval(),len(active)
def measure(pred,y,m):
    pair=(y[:,:,None]-y[:,None,:]>1e-10)&m[:,:,None]&m[:,None,:]
    diff=pred[:,:,None]-pred[:,None,:]
    concord=(diff>1e-10).float()+.5*(diff.abs()<=1e-10).float()
    count=pair.sum((1,2))
    score=(concord*pair).sum((1,2))/count.clamp_min(1)
    if not count.any():return 0,0,''
    return int((count>0).sum()),int(count.sum()),round(float(score[count>0].mean()),7)
def train(n):
    keys,x,y,m=dataset()
    if n<0:
        manifest=json.loads(Path('models',f'preview{-n:03}','manifest.json').read_text())
        trainkeys={tuple(q) for q in manifest['train']}
        valkeys={tuple(q) for q in manifest['validation']}
        assert len(trainkeys)==-n and all(k<30 for s,t,k in trainkeys) and all(k in (33,34) for s,t,k in valkeys)
    elif n:
        trainkeys={(s,t,k) for s in suites for t in range(8) for k in range(n)}
        valkeys={(s,t,k) for s in suites for t in range(8) for k in [33,34]}
    else:
        trainkeys={('spatial',0,0)}
        valkeys={('spatial',0,33)}
    assert trainkeys.isdisjoint(valkeys) and trainkeys|valkeys<={a[:3] for a in keys}
    ti=torch.tensor([a[:3] in trainkeys for a in keys])
    vi=torch.tensor([a[:3] in valkeys for a in keys])
    dest=Path('models')/(f'preview{-n:03}' if n<0 else f'n{n:02}' if n else 'smoke')
    dest.mkdir(exist_ok=True,parents=True)
    rows=[]
    for seed in ([7,17,27] if n>0 else [7]):
        model,active=fit(x[ti],y[ti],m[ti],seed,30 if n>0 else 8)
        path=dest/f'net_{seed}.pt'
        torch.save(model.state_dict(),path)
        check=Ranker();check.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        with torch.no_grad():
            out=model(x)
            assert torch.isfinite(out).all()
            torch.testing.assert_close(check(x),out)
            for suite in (suites+['all'] if n>0 else ['all'] if n<0 else ['spatial']):
                pick=vi&torch.tensor([suite=='all' or a[0]==suite for a in keys])
                nf,npair,baseline=measure(x[pick,:,15],y[pick],m[pick])
                _,_,metric=measure(out[pick],y[pick],m[pick])
                rows.append([n,seed,suite,len(trainkeys),int(ti.sum()),active,int(pick.sum()),nf,npair,baseline,metric])
                if suite=='all' or not n:print('CPU fit',rows[-1],flush=True)
    with (dest/'report.tmp').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('states seed suite train_episodes train_frames train_informative validation_frames validation_informative validation_pairs v2_agreement v41_agreement'.split())
        w.writerows(rows)
    (dest/'report.tmp').replace(dest/'report.csv')
if __name__=='__main__':
    n=int(sys.argv[1]);assert n in (-8,-16,-32,-48,0,1,2,4,8,12,16,24,30);train(n)
