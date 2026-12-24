"""Evaluate on held-out episodes. All methods share the reference label scales."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import torch
from dataset import SUITES, labels, read_csv, digest, checked_protocol
from policy import load_policy


def ranks(v):
    # Midranks, zero based. One frame has at most 16 values.
    return (v[:,None] > v).sum(1) + 0.5 * ((v[:,None] == v).sum(1) - 1)


def ranking(y, pred):
    if len(y) < 2 or np.ptp(y) == 0:
        return None, None
    rho = 0.0 if np.ptp(pred) == 0 else float(np.corrcoef(ranks(y), ranks(pred))[0,1])
    if len(y) < 4:
        return rho, None
    top = lambda v: set(np.argsort(-v, kind="stable")[:4])
    return rho, len(top(y) & top(pred)) / 4


def aggregate(rows, truth, scores, regression):
    by_ep = defaultdict(lambda: defaultdict(list))
    skipped = dict(spearman=0, top4=0)
    for row, y, pred in zip(rows, truth, scores):
        mask = row.valid
        y, pred = y[mask], pred[mask]
        rho, hit = ranking(y, pred)
        if len(y) and regression:
            err = pred-y
            by_ep[row.key[:3]]["mae"].append(abs(err).mean())
            by_ep[row.key[:3]]["mse"].append((err**2).mean())
        for name, value in (("spearman",rho), ("top4",hit)):
            if value is not None:
                by_ep[row.key[:3]][name].append(value)
            else:
                skipped[name] += 1
    out = dict(frames=len(rows), valid_frames=sum(int(r.valid.any()) for r in rows),
               episodes=len({r.key[:3] for r in rows if r.valid.any()}),
               valid_rows=sum(int(r.valid.sum()) for r in rows))
    for name in ("spearman","top4","mae","mse"):
        data = [np.mean(ep[name]) for ep in by_ep.values() if ep[name]]
        if name in skipped:
            out[name+"_episodes"] = len(data)
            out[name+"_frames"] = len(rows)-skipped[name]
            out[name+"_skip_fraction"] = skipped[name]/len(rows)
        if name == "mse":
            out["rmse"] = np.mean(np.sqrt(data)) if data else ""
        else:
            out[name] = np.mean(data) if data else ""
    return out


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def visualize(out, rows, truth, scores, method, source):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    misses = []
    rule = method in ("R1","R2")
    for i, (row, y, pred) in enumerate(zip(rows, truth, scores)):
        ids = np.flatnonzero(row.valid)
        if len(ids) < 5 or np.ptp(y[ids]) == 0:
            continue
        actual = ids[np.argsort(-y[ids], kind="stable")]
        predicted = ids[np.argsort(-pred[ids], kind="stable")]
        for true_rank, rid in enumerate(actual[:4], 1):
            rank = int(np.where(predicted==rid)[0][0])+1
            if rank > 4 and (rule or y[rid] > pred[rid]):
                severity = rank-true_rank if rule else float(y[rid]-pred[rid])
                misses.append((severity, i, int(rid), rank, true_rank))
    cases = []
    selected = set()
    for err,i,rid,rank,true_rank in sorted(misses, reverse=True):
        if rows[i].key[:3] not in selected:
            selected.add(rows[i].key[:3])
            cases.append(dict(key=rows[i].key, region=rid, truth=float(truth[i,rid]),
                              prediction=float(scores[i,rid]), predicted_rank=rank,
                              measured_rank=true_rank))
        if len(cases)==2:
            break
    (out / "cases.json").write_text(json.dumps(dict(source=source, method=method,
        cases=cases), indent=2), encoding="utf-8")
    candidates = [i for i,r in enumerate(rows) if r.valid.any()]
    if not candidates:
        return
    i = max(misses)[1] if misses else candidates[0]
    y, p = truth[i], np.where(rows[i].valid, scores[i], np.nan)
    vmax = max(float(np.nanmax([y,p])),1e-8)
    fig, axes = plt.subplots(1,2,figsize=(8.4,4.3), layout="constrained")
    key = rows[i].key
    fig.suptitle(f"{source.upper()}  |  {key[0]}   task {key[1]}   state {key[2]}   step {key[3]}")
    for ax, v, title in zip(axes,(y,p),("Synthetic target" if source=="mock" else "Measured D",
                                       method+" risk" if rule else method)):
        limit = (1.0 if v is p else max(float(np.nanmax(y)),1e-8)) if rule else vmax
        im = ax.imshow(v.reshape(4,4), vmin=0,vmax=limit,cmap="viridis")
        ax.set_title(title)
        ax.set_axis_off()
        for j,val in enumerate(v):
            ax.text(j%4, j//4, f"{val:.2f}" if np.isfinite(val) else "NA",
                    color="white" if val < limit*0.54 else "black", ha="center", va="center")
        if rule:
            fig.colorbar(im,ax=ax,shrink=0.78)
    if not rule:
        fig.colorbar(im,ax=axes,shrink=0.78)
    fig.savefig(out/"heatmap.png",dpi=150)
    plt.close(fig)


def evaluate(csv_path, package, out, *, suite=SUITES[0], part="test",
             mock=False, ablation=None, mixed=None, cross=False):
    torch.set_num_threads(1)
    if part not in ("test","unseen_task","heldout_suite"):
        raise ValueError("Only held-out evaluation is supported")
    rows = [f for f in read_csv(csv_path,mock=mock) if f.key[0]==suite and f.part==part]
    if not rows:
        raise ValueError("No matching held-out frames")
    def read(path):
        return json.loads((Path(path)/"config.json").read_text(encoding="utf-8"))
    cfg = read(package)
    if cfg["source"] != ("mock" if mock else "real"):
        raise ValueError("Incompatible source")
    if cfg["protocol"] != checked_protocol(csv_path, mock):
        raise ValueError("Precision or feature version differs from training")
    if cfg["dim"]!=6 or cfg["train_suites"]!=[SUITES[0]]:
        raise ValueError("Reference must use Spatial and six inputs")
    if not cfg["model"] and (ablation or mixed):
        raise ValueError("Rule-only packages cannot perform model ablations")
    if cross and (suite in cfg["train_suites"] or mixed):
        raise ValueError("Cross-suite evaluation must exclude the target from all fitting")
    x = np.stack([r.x for r in rows]).astype(np.float32)
    truth = np.stack([labels(f,cfg) for f in rows])
    main = ("M3" if cross else "M1") if cfg["model"] else "R2"
    methods = ("R1","R2",main) if cfg["model"] else ("R1","R2")
    policy = load_policy(package, allow_mock=mock)
    preds = {m:policy.scores(x, m if m.startswith("R") else "asp").numpy()
             for m in methods}
    for name, path in [("M2",ablation),("M4",mixed)]:
        if path is None:
            continue
        other = read(path)
        if other["protocol"]!=cfg["protocol"] or other["source"]!=cfg["source"]:
            raise ValueError("Incompatible comparison package")
        if name=="M2" and (other["dim"]!=4 or any(cfg[k]!=other[k] for k in
                ("train_suites","sha256","seed","train_frames","scales"))):
            raise ValueError("M2 requires matching training samples and four inputs")
        if name=="M4" and (other.get("reference_sha256")!=digest(Path(package)/"config.json")
                           or len(other["train_suites"])<2 or other["dim"]!=6 or
                           other["train_frames"]!=cfg["train_frames"]):
            raise ValueError("M4 requires equal training frame counts and mixed suites")
        if suite=="libero_10" and suite in other["train_suites"]:
            raise ValueError("Long is held out")
        if other["scales"]!=cfg["scales"]:
            raise ValueError("Fit with the same reference label scales before comparing")
        preds[name] = load_policy(path,allow_mock=mock).scores(x).numpy()
    if not all(np.isfinite(v).all() for v in preds.values()):
        raise ValueError("Invalid model predictions")
    out = Path(out)
    out.mkdir(parents=True,exist_ok=False)
    table = [dict(source=cfg["source"],suite=suite,split=part,method=m,
                  **aggregate(rows,truth,v,m.startswith("M"))) for m,v in preds.items()]
    write_csv(out/"metrics.csv",table)
    write_csv(out/"labels.csv", [
        dict(suite=f.key[0],task=f.key[1],state=f.key[2],step=f.key[3],run_id=f.key[4],
             region=j,valid=int(f.valid[j]),dp=f.delta[j,0],dr=f.delta[j,1],
             dg=f.delta[j,2],D=truth[i,j] if f.valid[j] else "",
             **{m:v[i,j] for m,v in preds.items()})
        for i,f in enumerate(rows) for j in range(16)])
    manifest=dict(data_sha256=digest(csv_path), source=cfg["source"], scales=cfg["scales"],
                  config_sha256={k:digest(Path(p)/"config.json") for k,p in
                    [(main,package),("M2",ablation),("M4",mixed)] if p})
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    visualize(out,rows,truth,preds[main],main,cfg["source"])
    return table


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("csv_path","package","out"):
        p.add_argument(k)
    p.add_argument("--mock",action="store_true")
    p.add_argument("--cross",action="store_true")
    p.add_argument("--suite",choices=SUITES,default=SUITES[0])
    p.add_argument("--part",choices=["test","unseen_task","heldout_suite"],default="test")
    p.add_argument("--ablation")
    p.add_argument("--mixed")
    for row in evaluate(**vars(p.parse_args())):
        print(row)
