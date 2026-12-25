"""Build a separate paired R1/R2 runner from pinned 4090 full_eval.py (no model execution)."""
import argparse
import hashlib
from pathlib import Path
import ast

SOURCE_BLOB = "f96fe7038365812e98c8ccee8b1f5533f328e57f"

def blob_sha(raw):
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()

def transform(raw):
    if blob_sha(raw) != SOURCE_BLOB:
        raise ValueError("Source is not the reviewed f96fe70 Git blob. Do not fuzzy apply.")
    src = raw.decode("utf-8")
    def one(old, new):
        nonlocal src
        if src.count(old) != 1:
            raise ValueError("Patch context mismatch: " + repr(old[:100]))
        src = src.replace(old, new, 1)
    one("import paired as p\n", "import paired as p\nfrom frozen_rule_adapter import (make_reorder, audit_prefix, DATA_COMMIT, AGE_P95, DRIFT_P95)\n")
    one("choices=['base','probe','rule','asp','pilot']", "choices=['base','probe','rule','asp','pilot','r1r2']")
    one("a = arg.parse_args()\n", '''arg.add_argument("--pair-plan", help="absolute path to explicitly approved JSON episode plan")
a = arg.parse_args()
pair_plan, plan_sha = None, None
if a.job == "r1r2":
    if a.suite != "spatial" or not a.pair_plan or a.world < 1 or not (0 <= a.rank < a.world):
        arg.error("r1r2 requires spatial, a valid worker rank/world, and explicit --pair-plan")
    if a.limit < 2 or a.limit % 2:
        arg.error("r1r2 --limit must be positive/even")
    path = Path(a.pair_plan)
    if not path.is_absolute():
        arg.error("--pair-plan must be an absolute path")
    raw_plan = path.read_bytes()
    plan = json.loads(raw_plan)
    if plan.get("purpose") not in ("development_smoke", "team_approved_evaluation"):
        raise ValueError("Explicit plan purpose required")
    pair_plan = [(r["task"], r["state"]) for r in plan["episodes"]]
    if (not pair_plan or len(set(pair_plan)) != len(pair_plan)
            or any(type(t) is not int or type(s) is not int or not 0 <= t < 10 or not 0 <= s < 50
                   for t,s in pair_plan)):
        raise ValueError("Unique valid task/state episode keys required")
    if plan["purpose"] == "development_smoke" and any(t >= 8 or s >= 30 for t,s in pair_plan):
        raise ValueError("Development smoke uses only designated development task/state ranges")
    plan_sha = hashlib.sha256(raw_plan).hexdigest()
elif a.pair_plan:
    arg.error("--pair-plan only valid for r1r2")
''')
    one('out = p.root/"results"/("four_"+a.suite)/a.job', 'out = p.root/"results"/("four_"+a.suite)/(a.job + ("_"+plan_sha if a.job=="r1r2" else ""))')
    one('def write(path,data):', '''if a.job == "r1r2":
    meta["rule_calibration"] = dict(data_commit=DATA_COMMIT, age_p95=AGE_P95,
                                   drift_p95=DRIFT_P95, adapter=sha(Path(__file__).with_name("frozen_rule_adapter.py")),
                                   pair_plan_sha256=plan_sha, mask_contract="configured_prefix_only")
def write(path,data):''')
    one('rows.append(dict(step=i,ms=ms,prefill=float(events[0]),lengths=lengths.copy(),\n                pos=pos,action=act.tolist(),cmd=cmd.tolist(),success=bool(done)))',
        '''row=dict(step=i,ms=ms,prefill=float(events[0]),lengths=lengths.copy(),
                pos=pos,action=act.tolist(),cmd=cmd.tolist(),success=bool(done))
            if mode in ("r1","r2"):
                if not i:
                    row["rule_trace"] = dict(mask_evidence="first_full_refresh",budgets=skip)
                else:
                    row["rule_trace"] = local.rule_trace
            rows.append(row)''')
    one("self.net=None\n", "self.net=None\n        self.rule_trace=None\n")
    one("        if self.mode in ('rule','asp'):", '''        trace={}
        if self.mode in ("r1","r2"):
            p.api.task_relevant_selection=make_reorder(original,x,self.mode.upper(),trace)
        if self.mode in ('rule','asp'):''')
    one("        keep=np.zeros(256,bool)\n", '''        if self.mode in ("r1","r2"):
            max_len=max(lengths)
            budgets=[max_len-n for n in lengths]
            configured=[] if lc.reusable_patches is None else lc.reusable_patches.detach().cpu().tolist()
            audit=audit_prefix(trace,budgets,observed_order=configured)
            # Only prove configured prefix; this hook does not export internal actual masks.
            self.rule_trace=dict(budgets=audit["budgets"],legal_count=audit["legal_count"],
                requested_reuse=audit["requested_reuse"],mask_evidence=audit["mask_evidence"],
                original_legal=trace["original_legal"],ordered_legal=trace["ordered_legal"])
        keep=np.zeros(256,bool)
''')
    one("    modes={'probe':['probe'],'base':['off','on'],'rule':['rule'],'asp':['asp'],'pilot':['off','on']}[a.job]", 
        "    if a.job=='r1r2': jobs=pair_plan\n    modes={'probe':['probe'],'base':['off','on'],'rule':['rule'],'asp':['asp'],'pilot':['off','on'],'r1r2':['r1','r2']}[a.job]")
    one("            ref=r['initial_sha']\n", "            if ref is not None and ref!=r['initial_sha']: raise ValueError('Mismatched initial observation, including resumed rows')\n            ref=r['initial_sha']\n")
    ast.parse(src)
    return src

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("output")
    a = parser.parse_args()
    src, out = Path(a.source), Path(a.output)
    if out.resolve() == src.resolve() or out.exists():
        raise FileExistsError("Output must be a new file; original is not modified")
    output = transform(src.read_bytes())
    with out.open("x", encoding="utf-8", newline="\n") as f:
        f.write(output)
    print("SOURCE BLOB VERIFIED; PATCH GENERATED + AST PARSE PASS; GPU NOT RUN")
