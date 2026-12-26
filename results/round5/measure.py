"""OpenVLA BF16, paired cache on/off. Run from VLA-Experiment under xvfb-run."""
import argparse, contextlib, fcntl, hashlib, inspect, io, json, os, re
import shutil, statistics as st, time
from pathlib import Path
import paired as p

arg = argparse.ArgumentParser()
arg.add_argument("suite", choices=["spatial","object","goal","10"])
arg.add_argument("--check", action="store_true")
arg.add_argument("--limit", type=int, default=1000)
arg.add_argument('--rank',type=int,required=True)
arg.add_argument('--job',choices=['base','probe','rule','asp','pilot','validation','drift','random','dense'],required=True)
arg.add_argument('--world',type=int,default=4)
a = arg.parse_args()
sample_steps={1,5,12,22,34,48,65,80,100,125,155,185,212}
if a.job=="dense":
    sample_steps=set(range(2,220,3))-sample_steps
name = "libero_"+a.suite
cap = dict(spatial=220, object=280, goal=300).get(a.suite,520)
suite = p.benchmark.get_benchmark_dict()[name]()
assert suite.n_tasks == 10
states = [suite.get_task_init_states(i) for i in range(10)]
assert all(len(s)>=50 for s in states)
p.ckpt = p.base/"checkpoints"/("openvla-7b-finetuned-libero-"+a.suite)
index = json.loads((p.ckpt/"model.safetensors.index.json").read_text())
weights = {k:(p.ckpt/k).stat().st_size for k in sorted(set(index["weight_map"].values()))}
assert sum(weights.values()) >= index["metadata"]["total_size"]
llama = p.root/"fork/src/transformers/models/llama/modeling_llama.py"
assert llama.read_bytes() == Path(p.modeling_llama.__file__).read_bytes()
print("INPUT_OK", name, len(states), 50, len(weights), cap)
if a.check:
    raise SystemExit
g = p.gpu
device = g.get_device_name()
print("DEVICE",device,g.get_device_capability(),g.is_bf16_supported())
assert "4090" in device and g.is_bf16_supported()
tag=os.environ["ASP_RUN"]
out=p.root/'round2/v5/sessions'/a.suite
out.mkdir(exist_ok=True,parents=True)
lock = (out/f"worker{a.rank}.lock").open("a")
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
meta = dict(tag=tag,sort_seed=int(os.environ["ASP_SEED"]),suite=name, gpu=device, torch=str(p.torch.__version__), cuda=p.torch.version.cuda,
    dtype="bf16", cap=cap, seed=7, wait=10, env_seed=0, weights=weights,
    repos=(p.root/"logs/repos.txt").read_text(), runner=sha(__file__), loader=sha(p.__file__),
    llama=sha(llama), api=sha(p.api.__file__), config=sha(p.ckpt/"config.json"))
def write(path,data):
    tmp = path.with_suffix(".tmp")
    p.save(tmp,data)
    tmp.replace(path)
write(out/f"run_{a.rank}.json",dict(meta=meta,args=vars(a)))
session=out/(time.strftime("run_%Y%m%d_%H%M%S")+f"_{a.rank}")
session.mkdir()
load = p.load
if a.suite != "spatial":
    src = inspect.getsource(p.load)
    assert src.count('key = "libero_spatial"')==1
    ns = dict(vars(p))
    exec(src.replace('key = "libero_spatial"',"key = "+repr(name)),ns)
    load = ns["load"]
cfg, model, proc, key = load("bf16",session)
lc = model.language_model.config
lengths = []
def count(module,inputs):
    if inputs[0].shape[1]>1:
        lengths.append(inputs[0].shape[1])
for layer in model.language_model.model.layers:
    layer.register_forward_pre_hook(count)

def reset(mode):
    cfg.use_vla_cache = mode!="off"
    lc.reusable_patches = lc.proportion_attn_var = None

def predict(img,prev,desc,last):
    lengths.clear()
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        result = p.api.get_vla_action(cfg,model,proc,cfg.pretrained_checkpoint,
            dict(full_image=img,prev_image=prev),desc,key,center_crop=True,last_caches=last)
    return result,log

import copy
import numpy as np
import torch
from experiments.robot import vla_cache_utils as vu
from PIL import Image
groups=np.array([(i//64)*4+(i%16)//4 for i in range(256)])
original=p.api.task_relevant_selection
schedule=p.api.get_layer_mask_schedule
def cmdof(act):
    return p.invert_gripper_action(p.normalize_gripper_action(act.copy(),binarize=True))
class Local:
    def __init__(self,t,s,mode):
        self.t,self.s,self.mode=t,s,mode
        self.age=np.zeros(256)
        self.command=np.zeros(7)
        self.anchor=None
        self.net=None
        if mode=='asp':
            import sys
            sys.path.insert(0,str(p.root/'round2/candidate'))
            import scorer
            self.net=scorer.load()
            self.score=scorer.scores
    def features(self,img,prev,last):
        patch=lambda x:vu.patchify(np.asarray(p.api.process_image(Image.fromarray(x))))
        now,old=patch(img),patch(prev)
        if self.anchor is None:self.anchor=old.copy()
        attention=vu.token_attention_merge(last['attentions']).numpy()
        sim=vu.calculate_patch_similarity(now,old)
        drift=1-vu.calculate_patch_similarity(now,self.anchor)
        f=np.stack([sim,attention,self.age,drift,np.full(256,np.linalg.norm(self.command[:3])),np.full(256,self.command[-1])],1)
        self.tokens=f.copy()
        x=np.stack([f[groups==j].mean(0) for j in range(16)])
        assert np.isfinite(x).all()
        return x,now
    def forward(self,img,prev,desc,last):
        if last is None or self.mode in ('off','on'):return predict(img,prev,desc,last)
        x,now=self.features(img,prev,last)
        if self.mode in ('rule','asp','drift','random'):
            score=x[:,3]*(1+x[:,2])
            if self.mode=='drift':score=x[:,3]
            if self.mode=='random':score=np.random.default_rng(int(os.environ["ASP_SEED"])*1000000+self.t*100000+self.s*1000+self.idx).random(16)
            if self.net is not None:
                score=self.score(self.net,x)
            def reorder(*args):
                overlay,ids=original(*args)
                return overlay,sorted(ids,key=lambda i:score[groups[i-1]])
            p.api.task_relevant_selection=reorder
        try: ans=predict(img,prev,desc,last)
        finally:p.api.task_relevant_selection=original
        keep=np.zeros(256,bool)
        if lc.reusable_patches is not None:
            skipped=max(lengths)-min(lengths)
            keep[lc.reusable_patches[:skipped].cpu().numpy()-1]=True
        self.age=np.where(keep,self.age+1,0)
        self.anchor[~keep]=now[~keep]
        return ans
# Separate diagnostic, paired on archived probe states, not on independent test episodes.
import sys
sys.path.insert(0,str(p.root/'round2/candidate'))
import scorer
audit=p.root/'round2/v5'
output=audit/('w'+os.environ['V5_WIDTH'])
v2=scorer.load()
assert sha(p.root/'round2/candidate/context_rank7.pt')=='3ce7af34ff3b185a6f24cbdcb37fa676c403a3731451253d986cee20d055fcc9'
def guard():
    if time.time()>=int((audit/'deadline').read_text())-90 or any(q.exists() for q in [p.root/'round2/STOP',p.root/'STOP_NIGHT',audit/'STOP',audit/'PAUSE',p.root/'round2/v42/STOP',p.root/'round2/v42/PAUSE']):
        raise SystemExit(0)
    assert shutil.disk_usage(audit).free>25*2**30

def audit_step(t,state,ref,i,img,prev,desc,last,local,expected):
    guard()
    data=json.loads((ref/f'sample_{t}_{state}_{i}.json').read_text())
    x,_=local.features(img,prev,last)
    xerr=float(np.abs(x-np.array(data['features'])).max())
    assert xerr<1e-5, (t,i,xerr)
    reset('off')
    full=cmdof(predict(img,prev,desc,None)[0][0])
    assert np.allclose(full,data['full'],rtol=0,atol=1e-6),(t,i,'full')
    width=lengths[0]
    now=p.api.process_image(Image.fromarray(img))
    before=p.api.process_image(Image.fromarray(prev))
    stable=p.api.find_static_patches(now,before,top_k=130)
    _,ids=original(last['attentions'],now,stable)
    assert len(set(ids))==len(ids)
    scores={'v2':scorer.scores(v2,x)}
    zone=lambda z:int(groups[z-1])
    cache={}
    def run(order):
        guard()
        key=tuple(order)
        if key in cache:return cache[key]
        reset('on')
        def select(att,im,st):
            overlay,legal=original(att,im,st)
            assert legal==ids and sorted(order)==sorted(ids)
            return overlay,order
        p.api.task_relevant_selection=select
        try:
            act=cmdof(predict(img,prev,desc,copy.deepcopy(last))[0][0])
            assert lengths==expected['lengths'],(lengths,expected['lengths'])
            assert lc.reusable_patches.cpu().tolist()==order
        finally:
            p.api.task_relevant_selection=original
        cache[key]=act.tolist()
        return cache[key]
    base=run(ids)
    assert np.allclose(base,expected['cmd'],rtol=0,atol=1e-6)
    ks=[width-j for j in lengths]
    assert len(ks)==32 and ks==sorted(ks) and ks[-1]<=len(ids)
    orders={arm:sorted(ids,key=lambda q:sc[zone(q)]) for arm,sc in scores.items()}
    acts={arm:run(o) for arm,o in orders.items()}
    replay_step=i
    order=orders['v2']
    tok=local.tokens[np.array(order,dtype=int)-1]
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
        swaps[str(len(swaps))]=dict(pairs=key,kind=kind,x=feat,action=run(other))
    used=set()
    swaps={}
    for k in sorted(set(ks)):
        if not 0<k<len(order):
            continue
        width0=int(os.environ.get('V5_WIDTH','12'))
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
    return dict(task=t,state=state,step=replay_step,suite=a.suite,stable=len(stable),ids=ids,ks=ks,
                v2order=order,
                feature_error=xerr,base=base,full=full.tolist(),acts=acts,swaps=swaps,
                width=int(os.environ.get('V5_WIDTH','12')))

@torch.inference_mode()
def replay(t,state):
    assert t in range(8) and 0<=state<40
    kind='validation' if state>=30 else 'probe'
    ref=p.root/'results/four_spatial'/kind if a.suite=='spatial' else p.root/'round2/results/cross'/a.suite/kind
    record=json.loads((ref/f't{t:02}_s{state:02}_probe.json').read_text())
    p.set_seed_everywhere(7)
    env,desc=p.get_libero_env(suite.get_task(t),'openvla',resolution=256)
    try:
        env.reset()
        obs=env.set_init_state(states[t][state])
        for _ in range(10):obs=env.step(p.get_libero_dummy_action('openvla'))[0]
        first=p.get_libero_image(obs,224)
        assert hashlib.sha256(first.tobytes()).hexdigest()==record['initial_sha']
        reset('on')
        prev,last=first,None
        local=Local(t,state,'probe')
        steps=[i for i in sorted(sample_steps) if i<record['steps'] and (ref/f"sample_{t}_{state}_{i}.json").exists()]
        for i in range(max(steps)+1):
            guard()
            expected=record['rows'][i]
            img=p.get_libero_image(obs,224) if i else first
            data=None
            if i in steps:
                target=output/'samples'/f'{a.suite}_{t}_{state}_{i}.json'
                if not target.exists():data=audit_step(t,state,ref,i,img,prev,desc,last,local,expected)
                reset('on')
            local.idx=i
            (act,last,_),_=local.forward(img,prev,desc,last)
            cmd=cmdof(act)
            assert np.allclose(cmd,expected['cmd'],atol=1e-6,rtol=0) and lengths==expected['lengths'],(t,i,'replay')
            local.command=cmd.copy()
            if data is not None:
                write(target,data)
                print('VALID',a.suite,t,state,i,len(data['ids']),len(data['swaps']),flush=True)
            obs,_,done,_=env.step(cmd.tolist())
            prev=img
    finally:env.close()


    return steps
for entry in os.environ['V5_JOBS'].split(','):
    task,state=map(int,entry.split(':'))
    done=output/'done'/f'{a.suite}_{task}_{state}.json'
    guard()
    if done.exists():continue
    steps=replay(task,state)
    assert steps and all((output/'samples'/f'{a.suite}_{task}_{state}_{i}.json').exists() for i in steps)
    write(done,dict(suite=a.suite,task=task,state=state,steps=steps))
    print('COMPLETE',a.suite,task,state,flush=True)
print('V5_DONE',a.suite)
