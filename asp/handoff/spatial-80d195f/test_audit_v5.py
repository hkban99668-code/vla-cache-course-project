import gzip
import json
import unittest
from audit_v5 import read, table, validate, first


class TestFrozen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=gzip.decompress(read("traces/t00.jsonl.gz")).splitlines()[0]
        cls.meta=json.loads(read("meta.json"))
        cls.ep=table("episodes.csv",True)[0,40,"asp"]
        cls.hist=json.loads(read("history.json"))["t00_s40"]

    def setUp(self):
        self.r=json.loads(self.data)

    def verify(self):
        validate(self.r,self.meta,self.hist,self.ep)

    def test_original(self):
        self.verify()
        self.assertEqual(first([False,True,True]),1)
        self.assertIsNone(first([]))

    def test_command(self):
        self.r["rows"][2]["cmd"][-1]*=-1
        with self.assertRaises(ValueError):
            self.verify()

    def test_budget(self):
        self.r["rows"][1]["lengths"][11]+=1
        with self.assertRaises(ValueError):
            self.verify()

    def test_relabel(self):
        self.r["initial_sha"]="incorrect"
        with self.assertRaises(ValueError):
            self.verify()

    def test_missing_step(self):
        self.r["rows"].pop()
        with self.assertRaises(ValueError):
            self.verify()

    def test_prefill(self):
        self.r["rows"][1]["prefill"]+=1
        with self.assertRaises(ValueError):
            self.verify()

    def test_release(self):
        self.r["model_sha"]="other"
        with self.assertRaises(ValueError):
            self.verify()
