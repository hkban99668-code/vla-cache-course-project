"""CPU-only regression against previously exported real frame; no model imports."""
import csv
import json
import pathlib
import unittest
import ast
from frozen_rule_adapter import *
from build_rule_runner import transform, blob_sha, SOURCE_BLOB

ROOT = pathlib.Path(__file__).resolve().parent
FIX = ROOT / "replay-source"

class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.replay = json.loads((FIX/"replay_step5.json").read_text(encoding="utf-8"))
        with (FIX/"first.csv").open(newline="", encoding="utf-8-sig") as f:
            rows = sorted(csv.DictReader(f), key=lambda r:int(r["region"]))
        self.assertEqual([int(r["region"]) for r in rows], list(range(16)))
        self.rows = [[float(r[k]) for k in FEATURES] for r in rows]
        self.ids = self.replay["legal_ids"]
        self.q = self.replay["budgets"]
        self.expected = json.loads((ROOT/"prior_replay_audit.json").read_text(encoding="utf-8"))

    def test_real_replay_exact(self):
        both=[]
        for method in ("R1","R2"):
            trace={}
            overlay=object()
            wrapped=make_reorder(lambda _: (overlay,self.ids),self.rows,method,trace)
            actual_overlay, ordered=wrapped(None)
            self.assertIs(actual_overlay,overlay)
            old=self.expected["decisions"][method]
            self.assertEqual(ordered,old["ordered_legal"])
            self.assertEqual(trace["scores"],old["scores"])
            self.assertEqual(set(ordered),set(self.ids))
            audit=audit_prefix(trace,self.q,observed_order=ordered)
            self.assertEqual(audit["expected_masks"],old["reuse_by_layer"])
            self.assertEqual(audit["mask_evidence"],"configured_prefix_only")
            self.assertEqual(audit_prefix(trace,self.q)["mask_evidence"],"offline_expected_only")
            both.append(dict(trace,budgets=self.q))
            with self.assertRaises(RuntimeError): wrapped(None)
        self.assertTrue(compare_same_state(*both))
        self.assertEqual(self.q[:7],[0,0,36,36,36,36,62])
        self.assertEqual(len(self.ids),65)

    def test_fail_closed(self):
        trace={}
        make_reorder(lambda: (None,self.ids),self.rows,"R1",trace)()
        with self.assertRaises(ValueError): rank_legal_ids([0]*16,[0,257])
        with self.assertRaises(ValueError): rank_legal_ids([0]*16,[1,1])
        with self.assertRaises(ValueError): audit_prefix(trace,[0,0]+[66]*30)
        with self.assertRaises(ValueError): audit_prefix(trace,self.q,observed_order=trace["ordered_legal"][::-1])
        with self.assertRaises(ValueError): audit_prefix(trace,self.q,actual_masks=[[]]*32)
        with self.assertRaises(ValueError): compare_same_state(dict(trace,budgets=self.q),dict(trace,budgets=[0]*32))
        broken=[list(x) for x in self.rows]
        broken[0][3]=-0.01
        with self.assertRaises(ValueError): score_rows(broken,"R1")

    def test_tie_stable(self):
        self.assertEqual(rank_legal_ids([0]*16,[17,5,1,16,256]),[1,17,5,16,256])
        self.assertEqual(score_rows([[1,0,0,-1e-8,0,0]]*16,"R2"),[0]*16)

    def test_pinned_runner_build(self):
        raw=(ROOT/"full_eval_source.py").read_bytes()
        self.assertEqual(blob_sha(raw),SOURCE_BLOB)
        src=transform(raw)
        ast.parse(src)
        self.assertIn("'r1r2':['r1','r2']",src)
        self.assertIn("make_reorder(original,x,self.mode.upper(),trace)",src)
        self.assertIn('Explicit plan purpose required',src)
        with self.assertRaises(ValueError): transform(raw+b"\n")

if __name__ == "__main__":
    unittest.main(verbosity=2)
