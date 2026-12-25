#!/usr/bin/env python3
"""Frozen paired Spatial 4090 evaluation. No training, no tuning, no partial metrics."""
import argparse, csv, hashlib, json, math, random, statistics as st
from pathlib import Path
from collections import Counter
MODES=("off","on","drift","random","rule","asp")
CASES={(t,s) for t in range(10) for s in range(40,50)}
FIELDS=("task","state","mode","success","steps","ms","prefill","wall_s","peak_mib","active")
METRICS=("success","steps","ms","prefill","wall_s","peak_mib","steps_per_s")
SEED=42
REPS=5000

def read(path):
    with path.open(newline="",encoding="utf-8-sig") as f:
        rd=csv.DictReader(f)
        if len(set(rd.fieldnames or []))!=len(FIELDS) or set(rd.fieldnames or [])!=set(FIELDS):
            raise ValueError("unexpected/missing CSV columns")
        data={m:{} for m in MODES}
        for i,r in enumerate(rd,2):
            if None in r or None in r.values(): raise ValueError(f"row {i}: fields")
            t,s=int(r["task"]),int(r["state"])
            key=(t,s); m=r["mode"]
            if key not in CASES or m not in MODES or key in data[m]:
                raise ValueError(f"row {i}: invalid scope/mode or duplicate key {key}, {m}")
            a={k:float(r[k]) for k in FIELDS[3:]}
            if not all(math.isfinite(v) and v>=0 for v in a.values()): raise ValueError(f"row {i}: invalid number")
            if a["success"] not in (0,1) or a["steps"]<=0 or a["steps"]%1 or a["active"]%1 or a["active"]>a["steps"] or min(a[k] for k in ("ms","wall_s","peak_mib"))<=0:
                raise ValueError(f"row {i}: invalid binary/count/timing")
            a["steps_per_s"]=a["steps"]/a["wall_s"]
            data[m][key]=a
    return data

def exact_mcnemar(b,c):
    n=b+c
    return min(1.,2*sum(math.comb(n,k) for k in range(min(b,c)+1))/2**n) if n else 1.

def mean(xs): return st.fmean(xs)
def bootstrap(ds, seed):
    rng=random.Random(seed); n=len(ds)
    draws=sorted(mean(rng.choices(ds,k=n)) for _ in range(REPS))
    return [draws[int((REPS-1)*.025)],draws[int((REPS-1)*.975)]]

def evaluate(data):
    result={"schema":"asp_closed_loop_paired_v1","planned":len(CASES),
            "progress":{m:{"complete":len(data[m]),"missing":[list(k) for k in sorted(CASES-data[m].keys())]} for m in MODES}}
    if any(set(data[m])!=CASES for m in MODES):
        result["status"]="INCOMPLETE_NO_FINAL_METRICS"; return result
    result["status"]="COMPLETE"
    result["method"]={"unit":"episode","bootstrap_seed":SEED,"replicates":REPS,"direction":"ASP minus comparator","mcnemar":"two-sided exact, exploratory unadjusted","rule":"legacy drift*(1+age), not R1/R2"}
    groups={"all":CASES,"seen_task_0_7":{k for k in CASES if k[0]<8},"unseen_task_8_9":{k for k in CASES if k[0]>=8}}
    result["groups"]={}
    for group,keys in groups.items():
        keys=sorted(keys)
        summary={m:{k:mean([data[m][case][k] for case in keys]) for k in METRICS} for m in MODES}
        for m in MODES: summary[m]["success_n"]=sum(data[m][case]["success"] for case in keys)
        compares={}
        for m in MODES[:-1]:
            b=sum(data["asp"][case]["success"]==1 and data[m][case]["success"]==0 for case in keys)
            c=sum(data["asp"][case]["success"]==0 and data[m][case]["success"]==1 for case in keys)
            diffs={metric:[data["asp"][case][metric]-data[m][case][metric] for case in keys] for metric in METRICS}
            compares[m]={"asp_only_success":b,"comparator_only_success":c,"mcnemar_p":exact_mcnemar(b,c),
              "difference":{metric:mean(ds) for metric,ds in diffs.items()},
              "paired_episode_bootstrap_95pct":{metric:bootstrap(ds,SEED) for metric,ds in diffs.items()}}
        result["groups"][group]={"n":len(keys),"metrics":summary,"asp_vs":compares}
    return result

def report(r):
    if r["status"]!="COMPLETE":
        return "# Incomplete: final metrics suppressed\n\n"+"\n".join(f"- {m}: {v['complete']}/100" for m,v in r["progress"].items())+"\n"
    s="# Frozen paired Spatial 4090 report\n\nSource SHA256: "+r["input_sha256"]+"\n\n"
    s+="All results on identical task/state episodes; success is episode-weighted, not averaged across frames. ms and prefill are means within episodes then equal across episodes. wall_s includes rollout overhead. steps/s = episode steps/wall_s, not network FPS. Peak MiB is logged max memory allocated, not total device memory. Same logged hardware/runtime only; no comparison to A10 or LAC. No tuning from these episodes. Legacy rule is drift*(1+age), not R1/R2. McNemar p-values and bootstrap intervals exploratory, unadjusted; intervals assume independent episodes (task correlations may violate this).\n"
    for g,d in r["groups"].items():
        s+=f"\n## {g}: {d['n']} paired episodes\n\n|Mode|Success|Action ms|Prefill ms|Wall s|Steps/s|Peak MiB|\n|---|---:|---:|---:|---:|---:|---:|\n"
        for m,a in d["metrics"].items():
            s+=f"|{m}|{int(a['success_n'])}/{d['n']} ({a['success']:.1%})|{a['ms']:.2f}|{a['prefill']:.2f}|{a['wall_s']:.2f}|{a['steps_per_s']:.3f}|{a['peak_mib']:.1f}|\n"
        s+="\n| ASP vs | Success difference (pp) | paired 95% bootstrap (pp) | ASP-only / comparator-only | exact p |\n|---|---:|---:|---:|---:|\n"
        for m,a in d["asp_vs"].items():
            lo,hi=a["paired_episode_bootstrap_95pct"]["success"]
            s+=f"|{m}|{100*a['difference']['success']:+.2f}|[{100*lo:.2f}, {100*hi:.2f}]|{a['asp_only_success']}/{a['comparator_only_success']}|{a['mcnemar_p']:.4g}|\n"
    return s

def chart(r):
    a=r["groups"]["all"]["metrics"]
    panels=[("Success (%)","success",100),("Action time (ms)","ms",1),("Prefill (ms)","prefill",1),("Steps / wall sec","steps_per_s",1)]
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="660" viewBox="0 0 1000 660"><rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" fill="#17273e">','<text x="35" y="36" font-size="25" font-weight="bold">Spatial — 100 matched episodes per mode</text>']
    for i,(title,key,scale) in enumerate(panels):
        x=30+(i%2)*495; y=60+(i//2)*300
        vals=[a[m][key]*scale for m in MODES]; cap=100 if key=="success" else max(vals)*1.15
        parts.append(f'<text x="{x}" y="{y+20}" font-size="18" font-weight="bold">{title}</text>')
        for j,(m,v) in enumerate(zip(MODES,vals)):
            yy=y+35+j*40; w=320*v/cap
            parts.extend([f'<text x="{x}" y="{yy+22}" font-size="13">{m}</text>',f'<rect x="{x+72}" y="{yy}" width="{w:.2f}" height="28" rx="3" fill="{ "#047d80" if m=="asp" else "#a8b9c9"}"/>',f'<text x="{x+78+w:.2f}" y="{yy+21}" font-size="13">{v:.2f}</text>'])
    return "".join(parts)+"</g></svg>"

def main():
    p=argparse.ArgumentParser();p.add_argument("csv",type=Path);p.add_argument("out",type=Path);p.add_argument("--source-ref",default="not supplied");args=p.parse_args()
    data=read(args.csv);r=evaluate(data);r["input_sha256"]=hashlib.sha256(args.csv.read_bytes()).hexdigest();r["source_ref"]=args.source_ref
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/"summary.json").write_text(json.dumps(r,indent=2),encoding="utf-8")
    (args.out/"report.md").write_text(report(r),encoding="utf-8")
    if r["status"]=="COMPLETE":(args.out/"comparison.svg").write_text(chart(r),encoding="utf-8")
    print(r["status"])
if __name__=="__main__": main()

