import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from dataset import calibrate, checked_protocol
from evaluate import evaluate
from goal_plan import plan
from policy import load_policy, order
from regions import legal_mask, regions, select_reuse, WriteHistory
from rules import inspect, prepare

MOCK = Path(__file__).parent/"mock"


class Offline(unittest.TestCase):
    def test_map(self):
        r=regions()
        self.assertEqual(r.bincount().tolist(), [16]*16)
        self.assertEqual(r[[0,3,4,15,16,63,64,255]].tolist(),[0,0,1,3,0,3,4,15])
        self.assertEqual(legal_mask([1,256]).nonzero().flatten().tolist(),[0,255])
        for bad in ([0],[257],[3,3],[.1]):
            with self.assertRaises(ValueError):
                legal_mask(bad)

    def test_original_budgets(self):
        gen=torch.Generator().manual_seed(32)
        mask=torch.rand(32,256,generator=gen)>.55
        quotas=torch.arange(32)*3
        risk=torch.randint(0,5,(16,),generator=gen)
        out=select_reuse(risk,mask,quotas)
        self.assertFalse((out & ~mask).any())
        self.assertTrue(torch.equal(out.sum(1),quotas))
        for layer, q in enumerate(quotas.tolist()):
            def key(i):
                row,col=divmod(i,16)
                rid=row//4*4+col//4
                return (int(risk[rid]),rid,i)
            ids=mask[layer].nonzero().flatten().tolist()
            self.assertEqual(out[layer].nonzero().flatten().tolist(),sorted(sorted(ids,key=key)[:q]))

    def test_ties_and_empty(self):
        r=torch.zeros(16)
        m=legal_mask([5,17,1])
        self.assertEqual(select_reuse(r,m,[2])[0].nonzero().flatten().tolist(),[0,16])
        self.assertFalse(select_reuse(r,legal_mask([]),[0,0]).any())
        for q in ([-1],[4],[.3],[]):
            with self.assertRaises(ValueError):
                select_reuse(r,m,q)
        r[1]=torch.nan
        with self.assertRaises(ValueError):
            select_reuse(r,m,[1])

    def test_snapshot(self):
        h=WriteHistory()
        x=torch.zeros(2,256,2)
        m=torch.ones(2,256,dtype=torch.bool)
        with self.assertRaises(ValueError):
            h.commit(0,x,~m)
        h.commit(0,x,m)
        x[:]=torch.tensor([3,4])
        for _ in range(17):
            age,drift=h.probe(1,x)
            self.assertTrue((age==1).all() and (drift==5).all())
        m[1,0]=False
        h.commit(1,x,m)
        age,drift=h.probe(2,x)
        self.assertEqual(age[:,0].tolist(),[1,2])
        self.assertEqual(drift[:,0].tolist(),[0,5])

    def test_plan(self):
        rows=list(plan())
        self.assertEqual(len(set(r[2:4]+r[-1:] for r in rows)),2000)
        for n in (10,200,1500,2000):
            self.assertEqual(sum(r[0]<=n for r in rows),n)
        self.assertTrue(all(r[4]=="train" for r in rows[:10]))

    def test_provenance(self):
        with self.assertRaises(ValueError):
            checked_protocol(MOCK/"first_frame.csv")
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"bad.csv"
            with (MOCK/"first_frame.csv").open(newline="") as f:
                header,*rows=csv.reader(f)
            rows[0][header.index("replaced_count")]="0"
            rows[0][header.index("reuse_0")]="1"
            with path.open("w",newline="") as f:
                csv.writer(f).writerows([header,*rows])
            self.assertEqual(inspect(path,True)[1]["frames_with_change_without_replacement"],1)

    def test_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=MOCK/"mock.csv"
            d=Path(tmp)/"audit"
            prepare(path,d,mock=True,package=True)
            pkg=d/"R2"
            self.assertFalse((pkg/"asp.pt").exists())
            p=load_policy(pkg,allow_mock=True)
            self.assertIsNone(p.model)
            frames,_=inspect(path,True)
            expected=calibrate([r for r in frames if r.part=="train" and r.key[0]=="libero_spatial"])
            self.assertEqual(p.rule,expected["rule"])
            with np.load(pkg/"example.npz",allow_pickle=False) as e:
                s=p.scores(e["x"],"R2")
                np.testing.assert_allclose(s.numpy(),e["scores"])
                np.testing.assert_array_equal(order(s,reuse=True).numpy(),e["reuse"])
            for mode,kw in [("test",{}),("unseen",{"part":"unseen_task"}),
                            ("goal",{"suite":"libero_goal","cross":True})]:
                table=evaluate(path,pkg,d/mode,mock=True,**kw)
                self.assertEqual([r["method"] for r in table],["R1","R2"])
                self.assertTrue(all(r["mae"]==r["rmse"]=="" for r in table))
                self.assertTrue((d/mode/"heatmap.png").is_file())


if __name__=="__main__":
    unittest.main()
