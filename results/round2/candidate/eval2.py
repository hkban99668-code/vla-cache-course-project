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
out=p.root/"round2/results"/tag/a.suite/a.job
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

@p.torch.inference_mode()
def rollout(t,s,mode,warm):
    p.set_seed_everywhere(7)
    env,desc = p.get_libero_env(suite.get_task(t),"openvla",resolution=256)
    rows = []
    try:
        env.reset()
        obs = env.set_init_state(states[t][s])
        for _ in range(10):
            obs = env.step(p.get_libero_dummy_action("openvla"))[0]
        first = p.get_libero_image(obs,224)
        if warm:
            for flag in ("off","on"):
                reset(flag)
                mem = None
                for _ in range(3):
                    (_,mem,_),_ = predict(first,first,desc,mem)
                del mem
        reset(mode)
        prev,last = first,None
        local=Local(t,s,mode)
        g.synchronize()
        g.reset_peak_memory_stats()
        start = time.perf_counter()
        for i in range(cap):
            if (p.root/'round2/STOP').exists() or (p.root/'STOP_NIGHT').exists():
                print('TIME_GUARD',flush=True)
                raise SystemExit(0)
            img = p.get_libero_image(obs,224) if i else first
            if mode=="probe" and i in sample_steps:
                local.measure(i,img,prev,desc,last)
            g.synchronize()
            before = time.perf_counter()
            local.idx=i
            (act,last,_),log = local.forward(img,prev,desc,last)
            g.synchronize()
            ms = (time.perf_counter()-before)*1000
            events = re.findall(r"Current CUDA latency: ([0-9.]+) ms",log.getvalue())
            assert len(events)==1 and len(lengths)==32, log.getvalue()[-400:]
            assert act.shape==(7,) and p.np.isfinite(act).all()
            if not i:
                full = max(lengths)
            skip = [full-x for x in lengths]
            assert 0<=min(skip)<=max(skip)<=130
            if not i or mode=="off":
                assert not any(skip)
            if i and mode=="on":
                assert p.torch.isfinite(lc.proportion_attn_var).all()
            cmd = p.invert_gripper_action(p.normalize_gripper_action(act.copy(),binarize=True))
            local.command=cmd.copy()
            pos = obs["robot0_eef_pos"].tolist()
            obs,_,done,_ = env.step(cmd.tolist())
            rows.append(dict(step=i,ms=ms,prefill=float(events[0]),lengths=lengths.copy(),
                pos=pos,action=act.tolist(),cmd=cmd.tolist(),success=bool(done)))
            prev = img
            if done:
                break
        elapsed = time.perf_counter()-start
        active = sum(min(r["lengths"])<full for r in rows)
        if t==0 and s==0 and mode=="on":
            assert active
        return dict(task=t,state=s,mode=mode,desc=desc,session=session.name,
            initial_sha=hashlib.sha256(first.tobytes()).hexdigest(),success=int(done),
            steps=len(rows),ms=st.mean(r["ms"] for r in rows),
            prefill=st.mean(r["prefill"] for r in rows),peak_mib=g.max_memory_allocated()/2**20,
            wall_s=elapsed,active=active,rows=rows)
    finally:
        env.close()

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
    def measure(self,i,img,prev,desc,last):
        dest=out/f"sample_{self.t}_{self.s}_{i}.json"
        if dest.exists():return
        x,_=self.features(img,prev,last)
        reset('off')
        full=cmdof(predict(img,prev,desc,None)[0][0])
        base=lengths.copy()
        assert len(base)==32 and len(set(base))==1
        reset('on')
        acts=[]
        try:
            p.api.get_layer_mask_schedule=lambda att:torch.ones(31,device='cuda')
            for j in range(16):
                ids=(np.flatnonzero(groups==j)+1).tolist()
                p.api.task_relevant_selection=lambda att,image,static:(np.asarray(image),ids)
                val=cmdof(predict(img,prev,desc,copy.deepcopy(last))[0][0])
                assert [u-v for u,v in zip(base,lengths)]==[0,0]+[16]*30
                acts.append(val.tolist())
        finally:
            p.api.task_relevant_selection=original
            p.api.get_layer_mask_schedule=schedule
            reset('on')
        write(dest,dict(task=self.t,state=self.s,step=i,features=x.tolist(),full=full.tolist(),reuse=acts))
        print('PROBE',dest.name,round(float(np.max(abs(np.array(acts)-full))),5),flush=True)
def main():
    train=a.job in ('probe','pilot','validation','dense')
    jobs=[(t,s) for s in (range(30,40) if a.job=='validation' else range(30) if train else range(40,50)) for t in range(8 if train else 10)]
    modes={'dense':['probe'],'validation':['probe'],'drift':['drift'],'random':['random'],'probe':['probe'],'base':['off','on'],'rule':['rule'],'asp':['asp'],'pilot':['off','on']}[a.job]
    n=0
    for t,s in jobs[a.rank::a.world]:
        if (out/'PAUSE').exists() or (p.root/'STOP_NIGHT').exists(): break
        ref=None
        for mode in (modes if (s+t)%2==0 else modes[::-1]):
            path=out/f't{t:02d}_s{s:02d}_{mode}.json'
            if path.exists():
                r=json.loads(path.read_text())
            else:
                if (p.root/'round2/STOP').exists() or n>=a.limit:return
                assert shutil.disk_usage(out).free>12*2**30
                print('START',path.stem,flush=True)
                r=rollout(t,s,mode,n==0)
                if ref:assert ref==r['initial_sha']
                write(path,r)
                print('SAVED',path.stem,r['success'],r['steps'],round(r['ms'],1),r['active'],flush=True)
                n+=1
            ref=r['initial_sha']
    print('DONE',a.job,a.rank)
main()
