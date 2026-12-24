"""Verify local historical records, or explicitly preflight an existing A10 instance."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
JOBS=[("spatial","full_a10_bf16_spatial","full_eval.py"),
      ("goal","sample_a10_bf16_goal","sample_eval.py")]


def verify(path,target,allow_crlf=False):
    b=path.read_bytes()
    if hashlib.sha256(b).hexdigest()==target:
        return
    if allow_crlf and hashlib.sha256(b.replace(b"\r\n",b"\n")).hexdigest()==target:
        print(path.name,"matches after CRLF normalization")
        return
    raise ValueError(f"SHA-256 mismatch: {path}")


def offline():
    results=ROOT.parent/"results"
    refs={}
    for suite,folder,runner in JOBS:
        d=results/folder
        cfg=json.loads((d/"run.json").read_text(encoding="utf-8"))
        if cfg["suite"]!="libero_"+suite or cfg["dtype"]!="bf16" or cfg["gpu"]!="NVIDIA A10":
            raise ValueError(folder)
        for name,key in [(runner,"runner"),("paired.py","loader")]:
            verify(d/name,cfg[key])
        refs[suite]={k:cfg[k] for k in ("loader","runner","llama","api","weights","config","torch","cuda")}
        print("HISTORY_OK",suite,len(cfg["weights"]),sum(cfg["weights"].values()))
    return refs


def live(root,refs):
    import torch
    root=root.resolve(strict=True)
    if not torch.cuda.is_available() or torch.cuda.get_device_name().split()[-1]!="A10":
        raise RuntimeError("Expected A10")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 unavailable")
    subprocess.run(["nvidia-smi","--query-gpu=name,memory.total,memory.free","--format=csv"],check=True)
    base=root/"vla-cache/src/openvla"
    env=os.environ.copy()
    for key in ("PYTHONPATH","PYTHONOPTIMIZE"):
        env.pop(key,None)
    env.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONDONTWRITEBYTECODE="1")
    for suite,_,runner in JOBS:
        cfg=refs[suite]
        if (str(torch.__version__),torch.version.cuda)!=(cfg["torch"],cfg["cuda"]):
            raise RuntimeError(f"Review versions: {torch.__version__}, {torch.version.cuda}")
        verify(root/runner,cfg["runner"])
        verify(root/"paired.py",cfg["loader"])
        verify(root/"transformers-cache/src/transformers/models/llama/modeling_llama.py",cfg["llama"])
        verify(base/"experiments/robot/openvla_utils.py",cfg["api"])
        ckpt=base/"checkpoints"/("openvla-7b-finetuned-libero-"+suite)
        verify(ckpt/"config.json",cfg["config"])
        for name,size in cfg["weights"].items():
            if (ckpt/name).stat().st_size!=size:
                raise ValueError(f"Incorrect shard size: {suite}/{name}")
        subprocess.run(["xvfb-run","-a",sys.executable,"-B",runner,suite,"--check"],
                       cwd=root,env=env,check=True,timeout=180)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",type=Path)
    p.add_argument("--export",type=Path)
    a=p.parse_args()
    if a.live:
        live(a.live,json.loads((ROOT/"a10_reference.json").read_text(encoding="utf-8")))
    else:
        refs=offline()
        if a.export:
            with a.export.open("x",encoding="utf-8") as f:
                json.dump(refs,f,indent=2)
