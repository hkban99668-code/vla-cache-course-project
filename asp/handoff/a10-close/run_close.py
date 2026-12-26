"""A10 first actions and fixed-frame diagnostic. No training or full rollouts."""
from pathlib import Path
import csv, hashlib, json, math, os, time, sys, fcntl, re, io, contextlib
import platform, subprocess, statistics as st, zipfile, importlib.metadata as md
from time import perf_counter as tick
import importlib.util
boot=time.time()
if not __debug__: raise RuntimeError('Run without -O')
ROOT=Path('/workspace/A10-V5-80d195f')
D=Path(__file__).resolve().parent
OLD=ROOT/'round2/a10-v5-final100'
assert D.name=='a10-close' and D.parent==ROOT
lock=(D/'job.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
end=int(os.environ['CLOSE_DEADLINE'])
def guard():
    if time.time()>=end or any(x.exists() for x in [ROOT/'STOP',ROOT/'STOP_NIGHT',ROOT/'round2/STOP',ROOT/'round2/v5/STOP',ROOT/'round2/v5/PAUSE',D/'PAUSE',D/'STOP']):
        raise SystemExit('TIME_OR_STOP')
guard()
assert boot+60<end<=boot+7200 and os.environ['ASP_SEED']=='0'
def sha(b): return hashlib.sha256(b).hexdigest()
def check_blob(path,h):
    b=path.read_bytes()
    assert hashlib.sha1(b'blob '+str(len(b)).encode()+bytes(1)+b).hexdigest()==h,path.name
def persist(path,record):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)
def shell(*args):
    return subprocess.check_output(args,text=True).strip()
def device_pids():
    return shell('nvidia-smi','--query-compute-apps=pid','--format=csv,noheader').splitlines()
print('PREFLIGHT',time.strftime('%FT%TZ',time.gmtime()),flush=True)
assert not device_pids(),'another GPU process'
hardware=shell('nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader')
print(hardware,flush=True)
assert hardware.startswith('NVIDIA A10,') and '\n' not in hardware
assert sha((OLD/'evaluate_a10.py').read_bytes())=='2f8249b7b42ef0ffaa6fb3edb9d3bf7a2eb3a3cce77d34be0d4192962a3c1bde'
assert sha((OLD/'comparison_meta.json').read_bytes())=='b792c44581291d7d1a003562a2db7b797253a5be2baa6d73531717e2f759f55e'
ref=json.loads((OLD/'comparison_meta.json').read_bytes())
check_blob(D/'divergence.csv','1ce789f25b4922696d034a2f16ff20dfbf3ff18b')
check_blob(D/'first_step.json','4f3e812c0e1b187b8e18e9ed91758473db1b05c4')
cases=[(int(x['task']),int(x['state'])) for x in csv.DictReader((D/'divergence.csv').open()) if x['mode']=='off' and x['first_cmd_diff_zero_based']=='0']
hist={(x['task'],x['state'],x['mode']):x for x in json.loads((D/'first_step.json').read_bytes())}
assert len(cases)==len(set(cases))==12 and set(hist)=={(t,s,m) for t,s in cases for m in ['off','asp']}
for (t,s,m),h in hist.items():
    r=json.loads((OLD/f't{t:02}_s{s:02}_{m}.json').read_bytes())
    assert h['initial_sha']==r['initial_sha'] and h['a10_cmd']==r['rows'][0]['cmd']!=h['rtx4090_cmd']
SRC={
    "paired.py": "3ea63654c5ea54e39733de0fa02cae9458103080",
    "round2/candidate/context_impl.py": "1e8d6b318737dcd9a1ec851bf3a543d7b68a59d1",
    "round2/candidate/context_rank7.json": "85248cd58d8865feb1c7fda67a81879ee41660b4",
    "round2/candidate/context_rank7.pt": "858c69d7dd34602a7863593d748ad32f67f6b907",
    "round2/candidate/policy.py": "c0e212dec1b46a574162a1b1de3d4a6352300bce",
    "round2/candidate/scorer.py": "1ef0937a7a0dda6432b06f96de6fef3da83d0660",
    "round2/v5/analyze.py": "69e653fa1c0be82cbbcafc0ca5a1f9f691038646",
    "round2/v5/freeze64.npz": "7be7e8f95dabe9c21987ed1dabb0a9f52b3cb957",
    "round2/v5/plan.py": "d74e5b759ad7b4aef15e1f04cf43c08911792ff9",
    "round2/v5/rank5.py": "6a7997b850f87274efd6f3facfb582ba7dea3254"
}
WEIGHTS=[
'094ba8d798d0e13152230897e893d4d12ca3fe11ddb218f27545b1e6e7536134',
'086780bb21b61eee9fb54acc0b938017c599e9d741bcdda18da23c4617fa36d7',
'd696e042cf49abd0b5846e73cbd4931d75a5467ae44857bf8e54a90ed6588308',
'234f92229d4055749c17e904e4d3f1c9a9af3eb13f96f14eaaa4530c0c376473']

for path,digest in SRC.items(): check_blob(ROOT/path,digest)
for name,line in zip(('vla-cache','spatial-lib','fork'),ref['repos'].splitlines(),strict=True):
    assert shell('git','-C',str(ROOT/name),'rev-parse','HEAD')==line.split()[-1]
    assert not shell('git','-C',str(ROOT/name),'status','--porcelain','-uno')
ckpt=ROOT/'vla-cache/src/openvla/checkpoints/openvla-7b-finetuned-libero-spatial'
shards={}
for name,expected in zip(sorted(ref['weights']),WEIGHTS,strict=True):
    digest=hashlib.sha256()
    with (ckpt/name).open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''): digest.update(b)
    shards[name]=digest.hexdigest()
    assert shards[name]==expected and (ckpt/name).stat().st_size==ref['weights'][name]
print('FROZEN_INPUTS_OK',len(cases),len(shards),flush=True)
import paired as p
import plan as bv, rank5 as rank
import numpy as np, torch
g=torch.cuda
assert g.device_count()==1 and g.is_bf16_supported() and g.get_device_name()=='NVIDIA A10'
assert str(torch.__version__)==ref['torch'] and torch.version.cuda==ref['cuda']
for k,path in [('config',ckpt/'config.json'),('api',Path(p.api.__file__)),('loader',Path(p.__file__)),('llama',Path(p.modeling_llama.__file__)),('budget_sha',Path(bv.__file__)),('model_sha',ROOT/'round2/candidate/context_rank7.pt'),('adapter_sha',ROOT/'round2/v5/freeze64.npz')]:
    assert sha(path.read_bytes())==ref[k], k
adapter=rank.load(ROOT/'round2/v5/freeze64.npz')
suite=p.benchmark.get_benchmark_dict()['libero_spatial']()
states=[suite.get_task_init_states(i) for i in range(10)]
assert all(len(x)>=50 for x in states)
guard()
session=D/('session_'+str(time.time_ns()))
session.mkdir()
start=tick()
cfg,model,proc,key=p.load('bf16',session)
load_s=tick()-start
print('LOADED',round(load_s,2),flush=True)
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
        saved=[]
        def reorder(att,image,stable):
            overlay,ids=original(att,image,stable)
            assert not saved
            prop=schedule(att)
            ks=bv.counts(prop[list(bv.LAYERS)].detach().float().cpu().tolist(),len(ids))
            order,changed=rank.order(self.net,adapter,x,ids,bv.expand(ks),self.tokens)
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





from contextlib import contextmanager, ExitStack
from unittest.mock import patch
sys.path.insert(0,str(ROOT/'round2/candidate'))
import scorer
NA='NA'
fields=['image_ms','processor_ms','candidate_ms','features_ms','score_ms','schedule_ms','index_ms','prefill_ms','decode_ms','vision_ms']
def ts(t): return (tick()-t)*1000
def timer(fn,k,d):
    def wrapped(*args,**kwargs):
        t=tick()
        v=fn(*args,**kwargs)
        d[k]=d.get(k,0.)+ts(t)
        if k=='features_ms': d['feature_image']=d.get('image_ms',0.)
        return v
    return wrapped
def digest_tensor(x):
    return sha(x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
@contextmanager
def instrument(local,d,probe):
    global proc,original,schedule
    times,events,logits,captured={},{},[],{}
    def before(module,args,kwargs):
        if probe and not logits:
            captured['pixels']=kwargs.get('pixel_values')
            captured['ids']=kwargs.get('input_ids',args[0] if args else None)
        a,b=g.Event(enable_timing=True),g.Event(enable_timing=True)
        events[len(events)]=(a,b)
        a.record()
    def after(module,args,result):
        events[len(events)-1][1].record()
        if probe: logits.append(result.logits[0,-1,:].detach())
    vstart,vend=g.Event(enable_timing=True),g.Event(enable_timing=True)
    def vpre(*a): vstart.record()
    def vpost(*a): vend.record()
    gen=model.generate
    def track(*args,**kwargs):
        out=gen(*args,**kwargs)
        captured['tokens']=out.sequences[0,-7:]
        return out
    old=(proc,original,schedule)
    with ExitStack() as stack:
        for hook in [model.register_forward_pre_hook(before,with_kwargs=True),model.register_forward_hook(after),
                     model.vision_backbone.register_forward_pre_hook(vpre),model.vision_backbone.register_forward_hook(vpost)]:
            stack.callback(hook.remove)
        stack.enter_context(patch.object(model,'generate',track))
        for obj,k,label in [(local,'features','features_ms'),(p.api,'process_image','image_ms'),
                            (p.api,'find_static_patches','candidate_ms'),(scorer,'scores','score_ms'),
                            (rank,'dot','score_ms'),(rank,'order','ranking'),(bv,'counts','schedule_ms')]:
            stack.enter_context(patch.object(obj,k,timer(getattr(obj,k),label,times)))
        proc=timer(proc,'processor_ms',times)
        original=timer(original,'candidate_ms',times)
        schedule=timer(schedule,'schedule_ms',times)
        try: yield
        finally: proc,original,schedule=old
    assert len(events)==7,('forward count',len(events))
    elapsed=[a.elapsed_time(b) for a,b in events.values()]
    times.update(prefill_ms=elapsed[0],decode_ms=sum(elapsed[1:]),vision_ms=vstart.elapsed_time(vend))
    if 'ranking' in times: times['index_ms']=times['ranking']-times['score_ms']
    if 'features_ms' in times: times['features_ms']-=times['feature_image']
    for k in fields: d[k]=times.get(k,NA)
    d['output_tokens']=captured['tokens'].tolist()
    if probe:
        assert len(logits)==7
        pix,ids=captured['pixels'],captured['ids']
        d.update(tensor_sha=digest_tensor(pix),input_ids_sha=digest_tensor(ids),
                 tensor_shape=list(pix.shape),tensor_dtype=str(pix.dtype),input_ids=ids[0].tolist())
        vals,ix=torch.stack(logits).float().topk(2,dim=-1)
        d.update(logit_gap=(vals[:,0]-vals[:,1]).tolist(),top2_ids=ix.tolist())
        d['raw_argmax']=torch.stack(logits).argmax(-1).tolist()

def start_env(t,s):
    p.set_seed_everywhere(7)
    env,desc=p.get_libero_env(suite.get_task(t),'openvla',resolution=256)
    env.reset()
    obs=env.set_init_state(states[t][s])
    for _ in range(10): obs=env.step(p.get_libero_dummy_action('openvla'))[0]
    return env,desc,obs

def frame(obs): return p.get_libero_image(obs,224).copy()
def sha_img(img): return sha(img.tobytes())
def first_diff(a,b): return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),NA)
def new(mode,t,s):
    reset(mode)
    assert lc.reusable_patches is None and lc.proportion_attn_var is None
    return Local(t,s,mode)

@torch.inference_mode()
def infer(local,img,prev,desc,last,phase,rep,i,initial):
    guard()
    det=phase in ('probe','detail')
    local.idx=i
    local.diag=None
    row=dict(suite='libero_spatial',task=local.t,state=local.s,phase=phase,mode=local.mode,
             repeat=rep,step=i,initial_sha=initial,image_sha=sha_img(img),sim_ms=NA,
             cmd=NA,action=NA,ref_cmd=NA,predict_ms=NA,peak_mib=NA,legacy_cuda_ms=NA,
             **{k:NA for k in fields+['tensor_sha','tensor_shape','tensor_dtype','input_ids_sha','input_ids',
                 'output_tokens','raw_argmax','logit_gap','top2_ids','first_vs_a10','first_vs_4090','history_a10_cmd','history_4090_cmd','counts','changed']})
    with instrument(local,row,phase=='probe') if det else contextlib.nullcontext():
        g.synchronize()
        g.reset_peak_memory_stats()
        before=tick()
        (act,cache,_),log=local.forward(img,prev,desc,last)
        g.synchronize()
        row['predict_ms']=ts(before)
        row['peak_mib']=g.max_memory_allocated()/2**20
    native=re.findall(r'Current CUDA latency: ([0-9.]+) ms',log.getvalue())
    assert len(native)==1 and len(lengths)==32 and act.shape==(7,) and np.isfinite(act).all()
    if local.mode=='asp' and i:
        assert local.diag and [max(lengths)-v for v in lengths]==bv.expand(local.diag['counts'])
        row.update(counts=local.diag['counts'],changed=int(local.diag['changed']))
    else: assert len(set(lengths))==1
    cmd=cmdof(act)
    local.command=cmd.copy()
    row.update(action=act.tolist(),cmd=cmd.tolist(),legacy_cuda_ms=float(native[0]))
    if phase=='probe':
        h=hist[local.t,local.s,local.mode]
        assert initial==h['initial_sha']
        row.update(history_a10_cmd=h['a10_cmd'],history_4090_cmd=h['rtx4090_cmd'],
                   first_vs_a10=first_diff(row['cmd'],h['a10_cmd']),first_vs_4090=first_diff(row['cmd'],h['rtx4090_cmd']))
    return row,cache if local.mode=='asp' else None

@torch.inference_mode()
def warmup():
    env,desc,obs=start_env(0,32)
    try:
        image=frame(obs)
        for m in ('off','asp'):
            l,cache=new(m,0,32),None
            for j in range(3):
                r,cache=infer(l,image,image,desc,cache,'warmup',0,j,sha_img(image))
                warm.append(r)
            del cache
    finally: env.close()

def probe(t,s,m,rep):
    env,desc,obs=start_env(t,s)
    try:
        img=frame(obs)
        digest=sha_img(img)
        target=D/'frames'/f't{t:02}_s{s:02}.png'
        if not target.exists(): Image.fromarray(img).save(target)
        assert sha_img(np.asarray(Image.open(target)))==digest
        row,_=infer(new(m,t,s),img,img,desc,None,'probe',rep,0,digest)
        return [row]
    finally: env.close()

def reference(t):
    env,desc,obs=start_env(t,32)
    try:
        l=new('off',t,32)
        rows=[]
        for i in range(20):
            img=frame(obs)
            if i==0: prev=img; initial=sha_img(img)
            row,_=infer(l,img,prev,desc,None,'reference',0,i,initial)
            row['ref_cmd']=row['cmd']
            b=tick()
            obs,_,done,_=env.step(row['cmd'])
            row['sim_ms']=ts(b)
            assert not done or i==19
            rows.append(row)
            prev=img
        return rows
    finally: env.close()

def replay(t,m,rep,phase,refrows):
    env,desc,obs=start_env(t,32)
    try:
        l,cache,rows=new(m,t,32),None,[]
        for i,refrow in enumerate(refrows):
            img=frame(obs)
            assert sha_img(img)==refrow['image_sha'],('frame drift',t,m,i,rep)
            if i==0: prev=img
            row,cache=infer(l,img,prev,desc,cache,phase,rep,i,refrow['initial_sha'])
            row['ref_cmd']=refrow['cmd']
            b=tick()
            obs,_,done,_=env.step(row['ref_cmd'])
            row['sim_ms']=ts(b)
            assert not done or i==19
            rows.append(row)
            prev=img
        return rows
    finally: env.close()

def version(name):
    try: return md.version(name)
    except md.PackageNotFoundError: return NA
def dump_table(fn,rows):
    def encode(x):
        return json.dumps(x,separators=(',',':'),allow_nan=False) if isinstance(x,(list,dict)) else x
    with (D/fn).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        for r in rows: w.writerow({k:encode(v) for k,v in r.items()})

(D/'frames').mkdir(exist_ok=True)
cache_dir=D/'completed'
cache_dir.mkdir(exist_ok=True)
script_sha=sha(Path(__file__).read_bytes())
meta=dict(source='80d195f3a30b354cadb4bb1f8d803a7b4cc9b533',prior='0eb963d1468b7049dbf773447a54c544396aa4d5',
          task_ref='1a836cb3db8e47e0c7d292c71a4fa77d47f3b900',script_sha256=script_sha,
          protocol={k:v for k,v in ref.items() if k not in ('gpu','tag','runner')},weights_sha256=shards,
          hardware=hardware,python=platform.python_version(),versions={k:version(k) for k in
          ('torch','torchvision','transformers','tensorflow','numpy','robosuite','mujoco','Pillow','timm')},
          cuda=torch.version.cuda,torch=str(torch.__version__),attention_config=str(getattr(lc,'_attn_implementation',NA)),
          attention_class=type(model.language_model.model.layers[0].self_attn).__name__,
          renderer=dict(backend=os.environ.get('MUJOCO_GL',NA),software=os.environ.get('LIBGL_ALWAYS_SOFTWARE',NA),xvfb=True),
          cpu_threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),
          cpu_affinity_count=len(os.sched_getaffinity(0)),omp=os.environ.get('OMP_NUM_THREADS',NA),
          gpu_processes_after_load=len(device_pids()),gpu_processes_before_load=0,workers=1,
          warmups_per_mode=3,cases=cases,dev_tasks=list(range(8)),dev_state=32,dev_steps=20,
          start_unix=boot,load_s=load_s,ready_unix=time.time(),course_units_per_hour=3.3,currency=NA,
          hourly_money_price=NA,additional_payment=0)
persist(session/'started.json',meta)
fingerprint=sha(json.dumps({k:v for k,v in meta.items() if k not in ['start_unix','load_s','ready_unix','gpu_processes_after_load']},sort_keys=True).encode())
warm,rows=[],[]
def block(name,fn,*args):
    guard()
    path=cache_dir/(name+'.json')
    if path.is_file():
        saved=json.loads(path.read_bytes())
        assert saved['fingerprint']==fingerprint
        items=saved['rows']
    else:
        items=fn(*args)
        persist(path,dict(fingerprint=fingerprint,session=session.name,rows=items))
    rows.extend(items)
    print('PROGRESS',len(rows),name,round(time.time()-boot,1),flush=True)
    return items
with torch.inference_mode():
    warmup()
    dump_table('warmup.csv',warm)
    print('WARM_OK',len(warm),flush=True)
    for t,s in cases:
        for rep in range(1,4):
            for m in (('off','asp') if (t+s+rep)%2 else ('asp','off')):
                block(f'probe_{t}_{s}_{m}_{rep}',probe,t,s,m,rep)
    for t in range(8):
        refrows=block(f'ref_{t}',reference,t)
        for rep in range(1,5):
            phase='detail' if rep<=3 else 'control'
            for m in (('off','asp') if (t+rep)%2 else ('asp','off')):
                block(f'{phase}_{t}_{m}_{rep}',replay,t,m,rep,phase,refrows)
meta['end_unix']=time.time()
meta['gpu_processes_end']=len(device_pids())
meta['counts']={k:sum(r['phase']==k for r in rows) for k in ('probe','reference','detail','control')}
assert meta['counts']=={'probe':72,'reference':160,'detail':960,'control':320}
assert len({(r['phase'],r['task'],r['state'],r['mode'],r['repeat'],r['step']) for r in rows})==1512
dump_table('steps.csv',rows)
meta['steps_sha256']=sha((D/'steps.csv').read_bytes())
meta['session_history']=[json.loads(f.read_bytes())['start_unix'] for f in sorted(D.glob('session_*/started.json'))]
persist(D/'runtime.json',meta)
files=[D/k for k in ('steps.csv','warmup.csv','runtime.json','run_close.py','first_step.json','divergence.csv')]
files+=sorted((D/'frames').glob('t??_s??.png'))
assert len(files)==18
out=D/'A10-close-1226.zip'
with zipfile.ZipFile(out.with_suffix('.part'),'w',zipfile.ZIP_DEFLATED) as z:
    for f in files: z.write(f,f.relative_to(D).as_posix())
with zipfile.ZipFile(out.with_suffix('.part')) as z:
    assert len(z.namelist())==18 and z.testzip() is None
out.with_suffix('.part').replace(out)
import shutil
target=Path('/workspace')/out.name
if not target.exists(): shutil.copyfile(out,target)
assert sha(target.read_bytes())==sha(out.read_bytes())
print('ARCHIVE_OK',len(rows),out.stat().st_size,sha(out.read_bytes()),flush=True)
