"""Verify the rolling Spatial training shards. Produce a rule-only handoff."""
import argparse
import csv
import json
from pathlib import Path
import shutil
from collections import Counter

import numpy as np
from dataset import FIELDS, calibrate, digest, read_csv, protocol, split
from policy import Policy, order

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent/"results/spatial4090"


def records(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f)


def key(r):
    return (r["suite"], *(int(r[k]) for k in ("task","state","step","region")))


def build(out, dtype="unknown", root=DATA):
    pilot, rolling = root/"pilot257", root/"overnight"
    ref = json.loads((pilot/"manifest.json").read_text(encoding="utf-8"))
    if digest(pilot/"regions.csv") != ref["sha256"]:
        raise ValueError("Pilot hash mismatch. Check original bytes and line endings.")
    initial = {key(r):r for r in records(pilot/"regions.csv")}
    if len(initial)!=ref["regions"]:
        raise ValueError("Incomplete pilot")
    paths=sorted(rolling.glob("train_s*.csv"))
    if not paths:
        raise ValueError("No training shards")
    hashes={p.name:digest(p) for p in paths+[rolling/"split.csv",pilot/"manifest.json"]}
    data={}
    clipped=0
    for path in paths:
        for r in records(path):
            k=key(r)
            if k in data or k[0]!="libero_spatial" or split(*k[:3])!="train":
                raise ValueError(f"Duplicate or non-development key {k}")
            if k in initial and any(r[c]!=initial[k][c] for c in FIELDS):
                raise ValueError(f"Pilot mismatch {k}")
            if r["candidate_ratio"].strip() or int(r["replaced_count"])!=16:
                raise ValueError(f"Changed intervention protocol {k}")
            a=np.array([float(r[f"full_{j}"]) for j in range(7)])
            b=np.array([float(r[f"reuse_{j}"]) for j in range(7)])
            dp,dr,dg=np.linalg.norm((a-b)[:3]),np.linalg.norm((a-b)[3:6]),int(a[6]!=b[6])
            np.testing.assert_allclose([dp,dr,dg,dp/ref["s_p"]+dr/ref["s_r"]+dg],
                [float(r[c]) for c in ("d_p","d_r","d_g","sensitivity")],rtol=1e-7,atol=1e-10)
            drift=float(r["feature_drift"])
            if not (-1e-6<=drift<=2+1e-6 and abs(float(r["similarity"])+drift-1)<=1e-6):
                raise ValueError(f"Check cosine distance {k}")
            if drift<0:
                clipped+=1
                r["feature_drift"]="0"
            data[k]=r
    if initial.keys()-data.keys():
        raise ValueError("Rolling snapshot missing pilot keys. Never append pilot blindly.")
    plan={(r["suite"],int(r["task"]),int(r["state"])):16*int(r["frames"])
          for r in records(rolling/"split.csv") if r["split"]=="train"}
    if Counter(k[:3] for k in data)!=plan:
        raise ValueError("Training shards disagree with split.csv")
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    path=out/"development.csv"
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS+["source","run_id","dtype","feature_version"],
                         extrasaction="ignore",lineterminator="\n")
        w.writeheader()
        for k,r in sorted(data.items()):
            w.writerow(dict(r,source="real",run_id="spatial4090-overnight",dtype=dtype,
                            feature_version="spatial4090-pilot257"))
    frames=read_csv(path)
    cfg=dict(version=1,source="real",model=False,dim=6,protocol=protocol(path),
             sha256=digest(path),train_suites=["libero_spatial"],train_frames=len(frames),
             train_episodes=len(plan),train_rows=len(data),clipped_negative_drift=clipped,
             gripper_flips=sum(int(r["d_g"]) for r in data.values()),input_sha256=hashes,
             usage="R1/R2 interface check only. No trained weights or held-out metrics.",
             **calibrate(frames))
    # First frame with nonconstant age and drift for order verification.
    sample=next(f for f in frames if np.ptp(f.x[:,2]) and np.ptp(f.x[:,3]))
    cfg["example_key"]=sample.key
    pkg=out/"R2"
    pkg.mkdir()
    x=sample.x.astype("float32")
    policy=Policy(cfg)
    scores=policy.scores(x,"R2")
    np.savez(pkg/"example.npz",x=x,scores=scores.numpy(),order=order(scores).numpy(),
             reuse=order(scores,reuse=True).numpy(),r1=policy.scores(x,"R1").numpy(),source="real")
    for name in ("policy.py","regions.py"):
        shutil.copyfile(ROOT/name,pkg/name)
    (pkg/"config.json").write_text(json.dumps(cfg,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(cfg["train_episodes"],"episodes",len(frames),"frames",len(data),"regions",
          clipped,"tiny negatives",cfg["gripper_flips"],"gripper flips",cfg["rule"])
    print("example",sample.key,"reuse",order(scores,reuse=True).tolist())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--dtype",default="unknown",choices=["unknown","bf16","fp16"],
                   help="Specify only after confirming the precision with the collector.")
    build(**vars(p.parse_args()))
