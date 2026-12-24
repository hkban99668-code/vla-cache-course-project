"""Deterministic collection targets. No model calls. Steps are 1-based."""
import csv
from pathlib import Path


def plan():
    with Path(__file__).with_name("split.csv").open(encoding="utf-8-sig") as f:
        lookup={(int(r["task"]),int(r["state"])):r["split"]
                for r in csv.DictReader(f) if r["suite"]=="libero_goal"}
    # Each prefix covers the task ids, starting with two development episodes.
    blocks=[[(t,s) for s in (0,1,30,40) for t in range(8)] +
            [(t,s) for s in range(40,44) for t in (8,9)],
            [(t,s) for s in [*range(2,22),*range(31,37),*range(41,47)] for t in range(8)] +
            [(t,s) for s in (44,45) for t in (8,9)],
            [(t,s) for s in [*range(22,28),*range(37,40),*range(47,50)] for t in range(8)] +
            [(t,s) for s in (46,47) for t in (8,9)]]
    episodes=sum(blocks,[])
    assert len(set(episodes))==len(episodes)==400
    for i,(t,s) in enumerate(episodes):
        stage=10 if i<2 else 200 if i<40 else 1500 if i<300 else 2000
        assert lookup[t,s]!="reserved"
        for step in (5,15,30,50,75):
            yield (stage,"libero_goal",t,s,lookup[t,s],step)


if __name__=="__main__":
    with Path(__file__).with_name("goal_plan.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["stage","suite","task","state","split","control_step_1based"])
        w.writerows(plan())
