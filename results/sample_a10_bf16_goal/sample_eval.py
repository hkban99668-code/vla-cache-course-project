"""OpenVLA BF16, paired cache on/off. Run from VLA-Experiment under xvfb-run."""
import argparse, contextlib, fcntl, hashlib, inspect, io, json, os, re
import shutil, statistics as st, time
from pathlib import Path
import paired as p

arg = argparse.ArgumentParser()
arg.add_argument("suite", choices=["object","goal","10"])
arg.add_argument("--check", action="store_true")
arg.add_argument("--limit", type=int, default=1000)
a = arg.parse_args()
import random
def pick(t,k): return random.Random(7+t).sample(range(50),5)[:k]
name = "libero_"+a.suite
K=4 if a.suite=="10" else 5
cap = dict(spatial=220, object=280, goal=300).get(a.suite,520)
suite = p.benchmark.get_benchmark_dict()[name]()
assert suite.n_tasks == 10
states = [suite.get_task_init_states(i) for i in range(10)]
assert all(len(s)>=50 for s in states)
p.ckpt = p.base/"checkpoints"/("openvla-7b-finetuned-libero-"+a.suite)
index = json.loads((p.ckpt/"model.safetensors.index.json").read_text())
weights = {k:(p.ckpt/k).stat().st_size for k in sorted(set(index["weight_map"].values()))}
assert sum(weights.values()) >= index["metadata"]["total_size"]
llama = p.root/"transformers-cache/src/transformers/models/llama/modeling_llama.py"
assert llama.read_bytes() == Path(p.modeling_llama.__file__).read_bytes()
print("INPUT_OK", name, len(states), 50, len(weights), cap)
if a.check:
    raise SystemExit
g = p.gpu
device = g.get_device_name()
print("DEVICE",device,g.get_device_capability(),g.is_bf16_supported())
assert device.split()[-1]=="A10" and g.is_bf16_supported()
out = p.root/"results"/("sample_a10_bf16_"+a.suite)
out.mkdir(exist_ok=True)
lock = (p.root/"results"/"full.lock").open("a")
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
meta = dict(plan=[pick(t,K) for t in range(10)],suite=name, gpu=device, torch=str(p.torch.__version__), cuda=p.torch.version.cuda,
    dtype="bf16", cap=cap, seed=7, wait=10, env_seed=0, weights=weights,
    repos=(p.root/"logs/repos.txt").read_text(), runner=sha(__file__), loader=sha(p.__file__),
    llama=sha(llama), api=sha(p.api.__file__), config=sha(p.ckpt/"config.json"))
def write(path,data):
    tmp = path.with_suffix(".tmp")
    p.save(tmp,data)
    tmp.replace(path)
if (out/"run.json").exists():
    assert meta == json.loads((out/"run.json").read_text())
else:
    for f in (__file__,p.__file__):
        shutil.copy2(f,out)
    write(out/"run.json",meta)
session = out/time.strftime("run_%Y%m%d_%H%M%S")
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
    cfg.use_vla_cache = mode=="on"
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
        g.synchronize()
        g.reset_peak_memory_stats()
        start = time.perf_counter()
        for i in range(cap):
            img = p.get_libero_image(obs,224) if i else first
            g.synchronize()
            before = time.perf_counter()
            (act,last,_),log = predict(img,prev,desc,last)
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

def main():
    n = 0
    pairs = 0
    for j in range(K):
        for t in range(10):
            s=pick(t,K)[j]
            ref = None
            for mode in (("off","on") if (j+t)%2==0 else ("on","off")):
                path = out/f"t{t:02d}_s{s:02d}_{mode}.json"
                if path.exists():
                    r = json.loads(path.read_text())
                else:
                    if time.time()>=float(os.environ["SAMPLE_STOP"]) or (p.root/"results"/"SAMPLE_PAUSE").exists() or n>=a.limit or (out/"PAUSE").exists():
                        print("PAUSED",pairs); raise SystemExit(75)
                        return
                    assert shutil.disk_usage(out).free>2**30
                    print("START",path.stem,flush=True)
                    r = rollout(t,s,mode,n==0)
                    if ref:
                        assert ref==r["initial_sha"]
                    write(path,r)
                    n+=1
                    print("SAVED",path.stem,r["success"],r["steps"],round(r["ms"],2),
                          round(r["prefill"],2),round(r["peak_mib"]),r["active"],flush=True)
                assert (r["task"],r["state"],r["mode"])==(t,s,mode)
                assert len(r["rows"])==r["steps"] and (r["success"] or r["steps"]==cap)
                assert ref is None or ref==r["initial_sha"]
                ref = r["initial_sha"]
            pairs+=1
            print("PAIRED",pairs,"/"+str(10*K),time.strftime("%F %T"),flush=True)
    print("SAMPLE_DONE",name,pairs)
main()
