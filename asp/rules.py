"""Offline intervention checks and Spatial percentile calculation. No optimizer."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

import numpy as np
from dataset import SUITES, read_csv, calibrate, digest, checked_protocol
from policy import Policy, order


def inspect(path, mock=False):
    frames = read_csv(path, mock=mock)
    info = checked_protocol(path, mock)
    counts = Counter((r.key[0],r.part) for r in frames)
    groups = []
    for suite,part in sorted(counts):
        subset = [r for r in frames if (r.key[0],r.part)==(suite,part)]
        groups.append(dict(suite=suite,split=part,frames=len(subset),
                           episodes=len({r.key[:3] for r in subset}),
                           valid_rows=sum(int(r.valid.sum()) for r in subset),
                           empty_frames=sum(not r.valid.any() for r in subset),
                           trivial_top4_frames=sum(int(r.valid.sum()==4) for r in subset)))
    drift = [r.key for r in frames if (r.delta[~r.valid]!=0).any()]
    duplicates = len(frames)-len({r.key[:4] for r in frames})
    report = dict(source="mock" if mock else "real",protocol=info,sha256=digest(path),
                  groups=groups,frames_with_change_without_replacement=len(drift),
                  first_flagged_keys=drift[:5], repeated_frame_keys_across_runs=duplicates)
    return frames,report


def preview(frame, out, source):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,3,figsize=(11,4),layout="constrained")
    k=frame.key
    fig.suptitle(f"{source.upper()}  |  {k[0]}   task {k[1]}   state {k[2]}   step {k[3]}")
    for j,(ax,name) in enumerate(zip(axes,("Translation L2","Rotation L2","Gripper flip"))):
        v=np.where(frame.valid,frame.delta[:,j],np.nan)
        high=1. if j==2 else max(float(v[frame.valid].max(initial=0)),1e-8)
        image=ax.imshow(v.reshape(4,4),vmin=0,vmax=high,cmap="viridis")
        ax.set_axis_off()
        ax.set_title(name)
        for i,a in enumerate(v):
            ax.text(i%4,i//4,f"{a:.2g}" if np.isfinite(a) else "NA",
                    ha="center",va="center",fontsize=8,color="white" if a<high*.52 else "black")
        fig.colorbar(image,ax=ax,shrink=.65)
    fig.savefig(out/"components.png",dpi=150)
    plt.close(fig)


def prepare(path,out,*,mock=False,package=False):
    frames,report=inspect(path,mock)
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    (out/"audit.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    dev = [r for r in frames if r.part=="train"]
    if dev:
        preview(dev[0],out,report["source"])
    if not package:
        return report
    if report["frames_with_change_without_replacement"] or report["repeated_frame_keys_across_runs"]:
        raise ValueError("Check snapshot consistency and duplicated frames before packaging")
    rows=[r for r in dev if r.key[0]==SUITES[0] and r.valid.any()]
    episodes=len({r.key[:3] for r in rows})
    if episodes < 2:
        raise ValueError("A single episode is for interface checks only. Need multiple Spatial episodes.")
    cfg=dict(version=1,source=report["source"],model=False,dim=6,protocol=report["protocol"],
             sha256=report["sha256"],train_suites=[SUITES[0]],train_frames=len(rows),
             train_episodes=episodes,train_rows=sum(int(r.valid.sum()) for r in rows),
             **calibrate(rows))
    pkg=out/"R2"
    pkg.mkdir()
    for file in ["policy.py","regions.py"]:
        shutil.copyfile(Path(__file__).with_name(file),pkg/file)
    x=rows[0].x.astype(np.float32)
    scores=Policy(cfg).scores(x,"R2")
    np.savez(pkg/"example.npz",x=x,scores=scores.numpy(),order=order(scores).numpy(),
             reuse=order(scores,reuse=True).numpy(),source=cfg["source"])
    (pkg/"config.json").write_text(json.dumps(cfg,indent=2,allow_nan=False),encoding="utf-8")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("out")
    p.add_argument("--mock",action="store_true")
    p.add_argument("--package",action="store_true")
    print(json.dumps(prepare(**vars(p.parse_args())),indent=2))
