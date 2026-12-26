"""Validate frozen Spatial streams as data only. No model loading or inference."""
import base64
import csv
import gzip
import hashlib
import io
import json
import math
import random
import statistics as st
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check(cond, detail):
    if not cond:
        raise ValueError(detail)


def write(path, records):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)

REF = "80d195f3a30b354cadb4bb1f8d803a7b4cc9b533"
DIR = ROOT / ("v5-" + REF[:7])
PREFIX = "results/round5-final100/"
KEYS = [(t, s) for t in range(10) for s in range(40, 50)]
FILES = {"runner": "evaluate.py", "loader": "source/paired.py",
         "adapter_sha": "source/round2/v5/freeze64.npz",
         "model_sha": "source/round2/candidate/context_rank7.pt",
         "budget_sha": "source/round2/v5/plan.py"}


def read(name):
    path = DIR / "inputs" / (name + ".json")
    if not path.exists():
        return subprocess.check_output(["git", "-C", str(ROOT), "show", REF + ":" + PREFIX + name])
    rec = json.loads(path.read_text(encoding="utf8"))
    data = base64.b64decode(rec["b64"], validate=True)
    digest = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data)
    check(rec["ref"] == REF and digest.hexdigest() == rec["sha"], name)
    return data


def table(name, with_mode=False):
    result = {}
    for r in csv.DictReader(io.StringIO(read(name).decode("utf-8-sig"))):
        key = (int(r["task"]), int(r["state"])) + ((r["mode"],) if with_mode else ())
        check(key not in result, key)
        result[key] = r
    return result


def same(a, b, key):
    if isinstance(a, float):
        check(math.isclose(a, float(b), abs_tol=1e-9, rel_tol=1e-10), (key, a, b))
    else:
        check(a == b or str(a) == str(b), (key, a, b))


def validate(r, meta, h, ep):
    tag = r["task"], r["state"], r["mode"]
    t, s, mode = tag
    using = mode == "asp"
    check(r["rank"] == (10*(s-40)+t) % 4 and r["v2"] == h["v2"], tag)
    check(r["initial_sha"] == h["initial_sha"], tag)
    for field, key in [("model_sha","adapter_sha"),("base_sha","model_sha")]:
        check(r[field] == (meta[key] if using else None), tag)
    xs = r["rows"]
    check(0 < len(xs) == r["steps"] <= 220 and r["success"] in (0,1)
          and (r["success"] or len(xs) == 220), tag)
    length = xs[0]["lengths"][0]
    skips = changes = active = 0
    for j, x in enumerate(xs):
        key = tag + (j,)
        check(x["step"] == j and x["success"] == (j == len(xs)-1 and bool(r["success"])), key)
        for field, size in (("action",7),("cmd",7),("pos",3)):
            check(len(x[field]) == size and all(map(math.isfinite, x[field])), key)
        a = x["action"]
        check(x["cmd"] == a[:6] + [1 if a[-1] < .5 else -1], key)
        check(0 < x["prefill"] <= x["ms"] < math.inf, key)
        b = x["budget"]
        expected = [length]*32
        if using and j:
            check(isinstance(b,dict) and b["changed"] in (0,1), key)
            q = b["counts"]
            check(len(q)==4 and all(type(i) is int for i in q+[b["n"]])
                  and q==sorted(q) and 0 < q[0] <= q[-1] <= b["n"] <= 130, key)
            expected[2:] = [length-k for k, width in zip(q,(4,3,2,21)) for _ in range(width)]
            changes += b["changed"]
            active += 1
        else:
            check(b is None, key)
        check(x["lengths"] == expected and min(expected)>0, key)
        skips += length*32 - sum(expected)
    cmds = json.dumps([x["cmd"] for x in xs]).encode()
    expected = dict(cmd_sha=hashlib.sha256(cmds).hexdigest(), skipped=skips, changed=changes,
                    active=active, visual_skip_pct=100*skips/(len(xs)*32*256),
                    ms=st.mean(x["ms"] for x in xs), prefill=st.mean(x["prefill"] for x in xs))
    for k,v in expected.items():
        same(v,r[k],(tag,k))
    for k,v in ep.items():
        same(r[k],v,(tag,k))
    if not using:
        check(r["cmd_sha"] == h["cmd_sha"] and r["success"] == h["full"], tag)


def first(seq):
    return next((i for i,v in enumerate(seq) if v), None)


def diagnose(a, b, h, pair):
    x,y = a["rows"], b["rows"]
    check(x[0]["lengths"] == y[0]["lengths"] and a["desc"] == b["desc"], "pair")
    cmd = first(i["cmd"] != j["cmd"] for i,j in zip(x,y))
    change = first(i["budget"] and i["budget"]["changed"] for i in x)
    grip = first(i["cmd"][-1]!=j["cmd"][-1] for i,j in zip(x,y))
    motion = first(i["cmd"][:6]!=j["cmd"][:6] for i,j in zip(x,y))
    pos = first(math.dist(i["pos"],j["pos"]) > 1e-6 for i,j in zip(x,y))
    t,s = a["task"],a["state"]
    delta = a["success"] - b["success"]
    row = dict(task=t,state=s,v5=a["success"],full=b["success"],delta=delta,
               v5_ms=a["ms"],full_ms=b["ms"],first_cmd_diff="" if cmd is None else cmd,
               history_v2=h["v2"],history_original=h["original"],history_full=h["full"],
               full_cmd_reproduced=1,initial_sha=a["initial_sha"])
    for k,v in row.items():
        same(v,pair[k],(t,s,k))
    relation = ("no_diff" if cmd is None else "no_change" if change is None else
                "before" if cmd<change else "same" if cmd==change else "after")
    return dict(task=t,state=s,rank=a["rank"],planned_first="asp" if (t+s)%2 else "off",
                v5=a["success"],full=b["success"],delta=delta,v5_steps=len(x),full_steps=len(y),
                first_change=change,first_cmd_diff=cmd,cmd_vs_change=relation,first_motion=motion,
                first_grip=grip,first_pos_diff=pos,changed_steps=a["changed"],
                delta_ms=a["ms"]-b["ms"],delta_prefill=a["prefill"]-b["prefill"],
                delta_wall_s=a["wall_s"]-b["wall_s"])


def summary(rows):
    d = [r["delta"] for r in rows]
    w,l = d.count(1),d.count(-1)
    avg = lambda k: st.mean(r[k] for r in rows)
    return dict(n=len(d),wins=w,losses=l,both_success=sum(r["v5"]*r["full"] for r in rows),
                both_fail=sum(not (r["v5"] or r["full"]) for r in rows),
                difference_pp=100*st.mean(d),delta_ms=avg("delta_ms"),delta_prefill=avg("delta_prefill"),
                residual_ms=avg("delta_ms")-avg("delta_prefill"),delta_wall_s=avg("delta_wall_s"))


def bootstrap(rows):
    rng = random.Random(7)
    draws = {k:[] for k in ("delta","delta_ms","delta_prefill","residual_ms","delta_wall_s")}
    groups = [[dict(r,residual_ms=r["delta_ms"]-r["delta_prefill"])
               for r in rows if r["task"]==t] for t in range(10)]
    for _ in range(10000):
        sample = [r for g in groups for r in rng.choices(g,k=10)]
        for k, vals in draws.items():
            vals.append(sum(r[k] for r in sample) / (1 if k=="delta" else 100))
    return {k:[sorted(v)[249],sorted(v)[9749]] for k,v in draws.items()}


def run():
    meta, hist, published = (json.loads(read(n+".json")) for n in ("meta","history","progress"))
    check([meta[k] for k in ("suite","dtype","seed","env_seed","cap","wait","gpu")] ==
          ["libero_spatial","bf16",7,0,220,10,"NVIDIA GeForce RTX 4090"], "metadata")
    for k,name in FILES.items():
        check(hashlib.sha256(read(name)).hexdigest()==meta[k],name)
    ep,pairs = table("episodes.csv",True),table("pairs.csv")
    check(len(hist)==len(pairs)==published["paired"]==100 and
          len(ep)==published["episodes"]==200 and published["finished"],"coverage")
    data = {}
    for t in range(10):
        for line in gzip.decompress(read(f"traces/t{t:02}.jsonl.gz")).splitlines():
            r = json.loads(line)
            key = r["task"], r["state"], r["mode"]
            check(key[0]==t and key in ep and key not in data, key)
            data[key]=r
    out=[]
    for t,s in KEYS:
        h=hist[f"t{t:02}_s{s:02}"]
        for m in ("asp","off"):
            validate(data[t,s,m],meta,h,ep[t,s,m])
        out.append(diagnose(data[t,s,"asp"],data[t,s,"off"],h,pairs[t,s]))
    for mode,name in (("asp","v5"),("off","full")):
        records=[data[t,s,mode] for t,s in KEYS]
        ms=sorted(x["ms"] for r in records for x in r["rows"])
        avg=lambda k:st.mean(r[k] for r in records)
        metrics=dict(success=sum(r["success"] for r in records),mean_episode_ms_per_step=avg("ms"),
                     all_steps_mean_ms=st.mean(ms),p95_ms=ms[math.ceil(.95*len(ms))-1],
                     prefill_ms=avg("prefill"),mean_peak_mib=avg("peak_mib"),mean_steps=avg("steps"),
                     visual_skip_pct=avg("visual_skip_pct"),changed_steps=sum(r["changed"] for r in records),steps=len(ms))
        for k,v in metrics.items():
            same(v,published[name][k],(name,k))
    stats=summary(out)
    w,l=stats["wins"],stats["losses"]
    stats["mcnemar_exact_two_sided"]=min(1.,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
    ci=bootstrap(out)
    stats["bootstrap95_pp"]=ci["delta"]
    for k,v in published["vs_full"].items():
        same(stats[k],v,k)
    by=[]
    for k in ("rank","planned_first","task"):
        for val in sorted(set(r[k] for r in out)):
            by.append(dict(group=k,value=val,**summary([r for r in out if r[k]==val])))
    DIR.mkdir(exist_ok=True)
    write(DIR/"diagnostics.csv",out)
    write(DIR/"discordant.csv",[r for r in out if r["delta"]])
    write(DIR/"groups.csv",by)
    (DIR/"checked.json").write_text(json.dumps(dict(ref=REF,summary=stats,ci95=ci,
        v5=published["v5"],full=published["full"]),indent=2)+"\n",encoding="utf8")
    print(stats,ci)


if __name__=="__main__":
    run()
