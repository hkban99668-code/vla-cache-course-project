"""Compare matched Spatial episodes. Run after a successful strict audit."""
import argparse
import csv
import math
import random
import statistics
from pathlib import Path

from audit_full import report, require


def mcnemar(gain, loss):
    n = gain + loss
    tail = sum(math.comb(n, i) for i in range(min(gain, loss) + 1))
    return min(1.0, 2 * tail / (2 ** n))


def metrics(pairs):
    n = len(pairs)
    win = sum(a == 0 and b == 1 for a,b,_,_ in pairs)
    loss = sum(a == 1 and b == 0 for a,b,_,_ in pairs)
    both = sum(a == b == 1 for a,b,_,_ in pairs)
    ratio = sum(x for _,_,x,y in pairs) / sum(y for _,_,x,y in pairs)
    return dict(pairs=n, both_ok=both, both_fail=n-both-win-loss, gain=win, loss=loss,
                delta_pp=100*(win-loss)/n, exact_p=mcnemar(win,loss),
                speedup=ratio, latency_reduction_pct=100*(1-1/ratio))


def interval(groups, repeats=4000):
    # Within each task resample the same state indices for both modes.
    rng = random.Random(7)
    delta, speed = [], []
    for _ in range(repeats):
        sample = [r for g in groups for r in rng.choices(g, k=len(g))]
        delta.append(100*sum(y-x for x,y,_,_ in sample)/len(sample))
        speed.append(sum(x for _,_,x,y in sample)/sum(y for _,_,x,y in sample))
    def bounds(xs):
        q = statistics.quantiles(xs, n=40, method="inclusive")
        return q[0],q[-1]
    return bounds(delta), bounds(speed)


def compare(folder):
    report(folder, complete=True)
    import json
    require(json.loads((folder/"run.json").read_text())["suite"]=="libero_spatial","suite")
    with (folder/"paired_episodes.csv").open(encoding="utf-8",newline="") as f:
        data = {(int(r["task"]),int(r["state"]),r["mode"]):r for r in csv.DictReader(f)}
    groups, table, flips = [], [], []
    for t in range(10):
        group = []
        for s in range(50):
            off,on = [data[t,s,m] for m in ("off","on")]
            a,b = int(off["success"]), int(on["success"])
            group.append((a,b,float(off["ms"]),float(on["ms"])))
            if a != b:
                flips.append([t,s,"gain" if b else "loss",off["steps"],on["steps"],off["desc"]])
        groups.append(group)
        table.append(dict(task=t,**metrics(group)))
    all_pairs = [r for group in groups for r in group]
    total = metrics(all_pairs)
    table.append(dict(task="all",**total))
    di,si = interval(groups)
    with (folder/"effects.csv").open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    with (folder/"discordant.csv").open("w",encoding="utf-8",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["task","state","change","off_steps","on_steps","desc"])
        writer.writerows(flips)
    result = dict(**total, delta_pp_ci95=di, speedup_ci95=si,
                  bootstrap="paired within task, seed 7, 4000 draws")
    (folder/"effects.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("PAIRED_EFFECTS",result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    compare(parser.parse_args().folder)
