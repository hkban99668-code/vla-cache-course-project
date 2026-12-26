"""OpenVLA BF16, paired cache on/off. Run from VLA-Experiment under xvfb-run."""
import argparse, contextlib, fcntl, hashlib, inspect, io, json, os, re
import shutil, statistics as st, time
from pathlib import Path
import paired as p
import close_plan as bv
import close_rank as rank

arg = argparse.ArgumentParser()
arg.add_argument("suite", choices=["spatial","object","goal","10"])
arg.add_argument("--check", action="store_true")
arg.add_argument("--limit", type=int, default=1000)
arg.add_argument('--rank',type=int,required=True)
arg.add_argument('--job',choices=['base','probe','rule','asp','pilot','validation','drift','random','dense'],required=True)
arg.add_argument('--world',type=int,default=4)
a = arg.parse_args()
assert a.job=='asp' and 0<=a.rank<a.world==4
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
tag='close'
root5=p.root/'round2/v5'
queue=p.root/'round2/close'
out=queue/a.suite
def stopped():
    return time.time()>=1798336600 or any(x.exists() for x in (queue/'STOP',queue/'PAUSE',p.root/'STOP_NIGHT')) or (queue.parent/'STOP').exists() and (queue.parent/'STOP').stat().st_mtime > 1798286625
if stopped():raise SystemExit(0)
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
assert sha(p.root/'round2/candidate/context_rank7.pt')==bv.WEIGHT_SHA
weights_file=root5/'freeze64.npz'
cert={'sha':sha(weights_file)}
assert cert['sha']=='64ce2c398a9914888f222353c02486028256878f258710d6314a3c93f34f50fd'
adapter=rank.load(weights_file)
meta.update(model_sha=bv.WEIGHT_SHA,adapter_sha=cert['sha'],budget_sha=sha(bv.__file__))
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
assert tuple(model.language_model.model.pruning_loc)==bv.LAYERS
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
            dict(full_image=img,prev_image=prev),desc,key,center_crop=True,last_caches=last if cfg.use_vla_cache else None)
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
            if stopped():
                print('TIME_GUARD',flush=True)
                raise SystemExit(0)
            image_begin=time.perf_counter()
            img = p.get_libero_image(obs,224) if i else first
            image_ms=(time.perf_counter()-image_begin)*1000
            g.synchronize()
            before = time.perf_counter()
            timing.clear()
            local.idx=i
            local.diag=None
            (act,last,_),log = local.forward(img,prev,desc,last)
            g.synchronize()
            ms = (time.perf_counter()-before)*1000
            events = re.findall(r"Current CUDA latency: ([0-9.]+) ms",log.getvalue())
            assert len(events)==1 and len(lengths)==32, log.getvalue()[-400:]
            assert act.shape==(7,) and p.np.isfinite(act).all()
            if not i:
                full = max(lengths)
            skip = [full-x for x in lengths]
            assert 0<=min(skip)<=max(skip)<=budget
            if i and mode=="asp":
                assert local.diag is not None
                assert skip==bv.expand(local.diag['counts']), (i,skip,local.diag)
            if not i or mode=="off":
                assert not any(skip)
            if i and mode=="asp":
                assert p.torch.isfinite(lc.proportion_attn_var).all()
            cmd = p.invert_gripper_action(p.normalize_gripper_action(act.copy(),binarize=True))
            local.command=cmd.copy()
            pos = obs["robot0_eef_pos"].tolist()
            sim_begin=time.perf_counter()
            obs,_,done,_ = env.step(cmd.tolist())
            rows.append(dict(sim_ms=(time.perf_counter()-sim_begin)*1000,image_ms=image_ms,stages=dict(timing),budget=local.diag,step=i,ms=ms,prefill=float(events[0]),lengths=lengths.copy(),
                pos=pos,action=act.tolist(),cmd=cmd.tolist(),success=bool(done)))
            prev = img
            if done:
                break
        elapsed = time.perf_counter()-start
        active = sum(min(r["lengths"])<full for r in rows)
        if mode=="asp":
            assert active
        return dict(task=t,state=s,mode=mode,model_sha=cert['sha'] if mode=='asp' else None,base_sha=bv.WEIGHT_SHA if mode=='asp' else None,desc=desc,session=session.name,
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
timing={}
def timed(fn,label):
    def wrapped(*args,**kwargs):
        begin=time.perf_counter()
        value=fn(*args,**kwargs)
        timing[label]=timing.get(label,0)+(time.perf_counter()-begin)*1000
        return value
    return wrapped
static=timed(p.api.find_static_patches,"static")
def candidates(image,previous,top_k):
    return static(image,previous,top_k=budget)
p.api.find_static_patches=candidates
p.api.task_relevant_selection=timed(p.api.task_relevant_selection,"filter")
p.api.process_image=timed(p.api.process_image,"process_image")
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
        if mode in ("asp","region","ridge"):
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
        begin=time.perf_counter()
        x,now=self.features(img,prev,last)
        timing["features"]=(time.perf_counter()-begin)*1000
        saved=[]
        def reorder(att,image,stable):
            overlay,ids=original(att,image,stable)
            assert not saved
            prop=schedule(att)
            ks=bv.counts(prop[list(bv.LAYERS)].detach().float().cpu().tolist(),len(ids))
            begin=time.perf_counter()
            order,changed=rank.order(self.net,None if self.mode=="region" else adapter,x,ids,bv.expand(ks),self.tokens,self.mode)
            timing["score"]=(time.perf_counter()-begin)*1000
            assert sorted(order)==sorted(ids)
            self.diag=dict(counts=ks,n=len(ids),changed=changed)
            saved.append(prop if ids else None)
            return overlay,order
        def adjusted(att):
            assert len(saved)==1
            return saved.pop()
        p.api.task_relevant_selection=reorder
        p.api.get_layer_mask_schedule=adjusted
        try:ans=predict(img,prev,desc,last)
        finally:
            p.api.task_relevant_selection=original
            p.api.get_layer_mask_schedule=schedule
        keep=np.zeros(256,bool)
        if lc.reusable_patches is not None:
            skipped=max(lengths)-min(lengths)
            keep[lc.reusable_patches[:skipped].cpu().numpy()-1]=True
        self.age=np.where(keep,self.age+1,0)
        self.anchor[~keep]=now[~keep]
        return ans



import itertools
def jobs():
    orders=list(itertools.permutations(['off','on','asp']))
    for j in range(100):
        yield 'main',j%10,40+j//10,130,orders[j%6]
    if a.suite=='spatial':
        for j in range(32):
            modes=['on','region','ridge','asp']
            k=j%4
            yield 'ablate',j%8,32+j//8,130,modes[k:]+modes[:k]
        for b in (50,100,200):
            for j in range(32):
                yield 'scan',j%8,32+j//8,b,(['on','asp'] if j%2 else ['asp','on'])
def main():
    global budget
    warm=True
    for j,(phase,t,s,budget,modes) in enumerate(jobs()):
        key=f'{phase}_{budget}_t{t:02}_s{s:02}'
        with (out/(key+'.lock')).open('a') as group:
            try:fcntl.flock(group,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if (out/(key+'.done')).exists():continue
            initial=None
            for mode in modes:
                if stopped():return
                path=out/(key+'_'+mode+'.json')
                if path.exists():r=json.loads(path.read_text())
                else:
                    assert shutil.disk_usage(out).free>12*2**30
                    print('START',key,mode,flush=True)
                    r=rollout(t,s,mode,warm)
                    warm=False
                    r.update(rank=a.rank,suite=a.suite,phase=phase,top_k=budget,order=list(modes),end=time.time())
                initial=initial or r['initial_sha']
                assert r['initial_sha']==initial and (t,s,mode)==(r['task'],r['state'],r['mode'])
                assert len(r['rows'])==r['steps'] and (r['success'] or r['steps']==cap)
                if not path.exists():write(path,r)
                print('SAVED',key,mode,r['success'],r['steps'],flush=True)
            (out/(key+'.done')).touch()
    print('PASS_DONE')
main()
