import csv
import tempfile
from pathlib import Path
import unittest
import warnings
import numpy as np
import torch

from dataset import Frame, read_csv, calibrate, labels, split, SUITES
from evaluate import aggregate, ranking
from policy import ASP, age_drift, load_policy, order


class Checks(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)/"test.csv"
        self.path.write_bytes((Path(__file__).parent/"mock/first_frame.csv").read_bytes())
        with self.path.open(newline="") as f:
            self.header, *rows = csv.reader(f)
        self.rows = rows[:16]

    def read(self, rows):
        with self.path.open("w", newline="") as f:
            csv.writer(f).writerows([self.header,*rows])
        return read_csv(self.path, mock=True)

    def test_order(self):
        x = torch.zeros(2,16,6)
        x[0,:,2] = torch.arange(16)
        x[0,:,3] = .2
        risk = age_drift(x,10,.4)
        self.assertTrue((risk[0].diff()>=0).all())
        self.assertAlmostEqual(risk[0,5].item(),.5)
        self.assertEqual(order(risk)[0,:6].tolist(),list(range(10,16)))
        self.assertEqual(order(risk,reuse=True)[1].tolist(),list(range(16)))
        self.assertEqual(ASP()(x).shape, (2,16,1))

    def test_validation(self):
        with self.assertRaises(ValueError):
            self.read(self.rows[:-1])
        with self.assertRaises(ValueError):
            self.read(self.rows+[self.rows[0]])
        for key,value in (("similarity","nan"),("full_0","7"),("region","17"),
                          ("reuse_6","0.5"),("replaced_count","-1")):
            rows=[r.copy() for r in self.rows]
            rows[0][self.header.index(key)] = value
            with self.assertRaises(ValueError,msg=key):
                self.read(rows)
        with self.assertRaises(ValueError):
            read_csv(self.path, mock=False)

    def test_mask_and_features(self):
        self.rows.sort(key=lambda r:int(r[4]))
        self.rows[0][self.header.index("replaced_count")]="0"
        self.rows[0][self.header.index("feature_drift")]="9999"
        self.rows[1][self.header.index("replaced_count")]="1"
        self.rows[1][self.header.index("candidate_ratio")]="1"
        self.rows[1][self.header.index("reuse_6")]=str(-float(self.rows[1][17]))
        f = self.read(self.rows[::-1])[0]
        self.assertEqual(f.x[0,3],9999)
        cfg=calibrate([f])
        self.assertLessEqual(cfg["rule"]["drift_p95"],1)
        self.assertTrue(np.isnan(labels(f,cfg)[0]))
        self.assertEqual(f.delta[1,2],1)
        self.assertGreaterEqual(labels(f,cfg)[1],1)

    def test_scale(self):
        f=Frame((SUITES[0],0,0,0,"a"),np.zeros((16,6)),np.zeros((16,3)),np.ones(16,bool))
        f.delta[0]=[2,0,1]
        with warnings.catch_warnings(record=True) as w:
            cfg=calibrate([f])
            self.assertTrue(w)
        self.assertEqual(cfg["scales"],[2,None])
        self.assertEqual(cfg["std"],[1.]*6)
        self.assertEqual(labels(f,cfg)[0],2)
        f.key=(SUITES[0],0,31,1,"a")
        with self.assertRaises(ValueError):
            calibrate([f])

    def test_splits(self):
        for suite in SUITES[:3]:
            parts=[split(suite,t,s) for t in range(10) for s in range(50)]
            self.assertEqual([parts.count(p) for p in ("train","val","test","unseen_task","reserved")],
                             [240,80,80,20,80])
        self.assertEqual(split(SUITES[3],0,0),"heldout_suite")

    def test_ranking(self):
        v=np.arange(6)
        self.assertEqual(ranking(np.zeros(6),v),(None,None))
        self.assertEqual(ranking(v[:3],v[:3])[1],None)
        self.assertEqual(ranking(v,v[::-1]),(-1.,.5))
        self.assertEqual(ranking(v,np.ones(6))[0],0)
        frames=[Frame((SUITES[0],0,s,k,"r"),None,None,np.ones(6,bool))
                for k,s in enumerate([1,1,2])]
        out=aggregate(frames,[v,v,v],[v,v,v[::-1]],True)
        self.assertAlmostEqual(out["spearman"],0)
        self.assertAlmostEqual(out["top4"],.75)

    def test_mock_guard(self):
        folder=self.path.parent
        (folder/"config.json").write_text('{"source":"mock"}')
        with self.assertRaises(ValueError):
            load_policy(folder)


if __name__=="__main__":
    unittest.main()
