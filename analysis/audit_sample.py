"""Validate a snapshot of a full_eval.py run. Only matched episodes enter pooled results."""
import argparse, csv, hashlib, json, math, statistics as st
from pathlib import Path


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read_episode(path, cap):
    r = json.loads(path.read_text(encoding="utf-8"))
    seq = r.pop("rows")
    n = len(seq)
    require(path.name == "t%02d_s%02d_%s.json" % (r["task"],r["state"],r["mode"]), path)
    require(0 <= r["task"] < 10 and 0 <= r["state"] < 50 and r["mode"] in ("on","off"),path)
    require(1 <= n == r["steps"] <= cap and r["success"] in [0,1],path)
    require(n == cap or r["success"],path)
    require(len(r["initial_sha"]) == 64 and r["peak_mib"] > 0 and r["wall_s"] > 0,path)
    full = seq[0]["lengths"][0]
    active = 0
    for i,v in enumerate(seq):
        require(v["step"] == i and v["success"] == (i == n-1 and bool(r["success"])),(path,i))
        require(len(v["action"]) == len(v["cmd"]) == 7 and len(v["pos"]) == 3,(path,i))
        require(all(map(math.isfinite, v["action"]+v["cmd"]+v["pos"]+[v["ms"],v["prefill"]])),(path,i))
        require(v["ms"] > 0 and v["prefill"] > 0,(path,i))
        lengths = v["lengths"]
        require(len(lengths) == 32 and all(0 <= full-q <= 130 for q in lengths),(path,i))
        if i == 0 or r["mode"] == "off":
            require(min(lengths)==full,(path,i))
        active += int(min(lengths) < full)
    require(active == r["active"],path)
    for k in ("ms","prefill"):
        require(math.isclose(r[k],st.mean(v[k] for v in seq),abs_tol=1e-6),path)
    r["hz"] = 1000/r["ms"]
    r["loop_hz"] = n/r["wall_s"]
    r["predict_s"] = n*r["ms"]/1000
    return r,seq[0]["cmd"]


import random
def pick(t,k): return random.Random(7+t).sample(range(50),5)[:k]
def report(folder, complete=False):
    meta = json.loads((folder/"run.json").read_text(encoding="utf-8"))
    require(meta["dtype"]=="bf16" and meta["cap"]=={"libero_spatial":220,"libero_goal":300,
            "libero_object":280,"libero_10":520}[meta["suite"]], "Unexpected protocol")
    for key,filename in [("loader","paired.py"),("runner","sample_eval.py")]:
        require(hashlib.sha256((folder/filename).read_bytes()).hexdigest()==meta[key],filename)
    K={"libero_object":5,"libero_goal":5,"libero_10":4}[meta["suite"]]
    require(meta["plan"]==[pick(t,K) for t in range(10)],"plan")
    paths = sorted(folder.glob("t*_s*_*.json"))
    records = {}
    for path in paths:
        r,cmd = read_episode(path,meta["cap"])
        index = (r["task"],r["state"],r["mode"])
        require(index[1] in pick(index[0],K) and index not in records,index)
        records[index] = r,cmd
    matched, missing = [], []
    for j in range(K):
        for t in range(10):
            s=pick(t,K)[j]
            keys = [(t,s,m) for m in ("off","on")]
            missing.extend(k for k in keys if k not in records)
            if all(k in records for k in keys):
                (x,c1),(y,c2) = [records[k] for k in keys]
                require(x["initial_sha"]==y["initial_sha"] and x["desc"]==y["desc"],keys)
                require(c1==c2,("different first actions",keys))
                matched.extend([x,y])
    def export(file,rows,fields):
        target = folder/file
        tmp = target.with_suffix(".csv.partial")
        with tmp.open("w",encoding="utf-8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(target)
    export("missing.csv",[dict(task=t,state=s,mode=m) for t,s,m in missing],["task","state","mode"])
    print("VERIFIED",len(paths),"PAIRS",len(matched)//2,"MISSING",len(missing))
    if matched:
        export("paired_episodes.csv",matched,list(matched[0]))
        summary = []
        for task in list(range(10))+["all"]:
            for mode in ("off","on"):
                rows = [r for r in matched if (task=="all" or task==r["task"]) and r["mode"]==mode]
                if not rows:
                    continue
                mean = st.mean(r["ms"] for r in rows)
                sr = sum(r["success"] for r in rows)
                total = sum(r["steps"] for r in rows)
                summary.append(dict(task=task,mode=mode,n=len(rows),success=sr,rate=sr/len(rows),
                    mean_ms=mean,hz=1000/mean,pooled_hz=total/sum(r["predict_s"] for r in rows),
                    loop_hz=total/sum(r["wall_s"] for r in rows),mean_prefill=st.mean(r["prefill"] for r in rows),
                    peak_mib=max(r["peak_mib"] for r in rows),steps=total,
                    active=sum(r["active"] for r in rows),predict_s=sum(r["predict_s"] for r in rows)))
                if task=="all":
                    print(mode,sr,len(rows),round(mean,2),round(1000/mean,3),round(summary[-1]["peak_mib"],1))
        export("summary.csv",summary,list(summary[0]))
    if complete:
        require(not missing and len(matched)==20*K, "incomplete suite")
        require(sum(r["active"] for r in matched)>0,"cache inactive")
        print("SAMPLE_OK",meta["suite"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--complete",action="store_true")
    args=parser.parse_args()
    report(args.folder,args.complete)
