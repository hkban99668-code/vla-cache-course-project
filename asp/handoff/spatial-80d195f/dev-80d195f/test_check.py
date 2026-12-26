import itertools
from statistics import mean
import unittest
from check_dev import best_four, parse, read


class Check(unittest.TestCase):
    def setUp(self):
        self.r=next(read('round42/candidates.csv'))

    def test_equal_count(self):
        for n in range(4,11):
            values=[.4,0.,.5,.3,.2,.1,.2,.2,.2,.3][:n]
            for base in (0.,.08,.15,.8):
                brute=mean(min(base,*choice) for choice in itertools.combinations(values,4))
                self.assertAlmostEqual(best_four(base,values),brute)

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            parse([self.r,self.r],False)

    def test_final_overlap(self):
        with self.assertRaises(ValueError):
            parse([dict(self.r,state='40')],False)

    def test_invalid_feature(self):
        with self.assertRaises(ValueError):
            parse([dict(self.r,x_left_drift='nan')],False)

    def test_inconsistent_base(self):
        with self.assertRaises(ValueError):
            parse([self.r,dict(self.r,right='44',base='12.0')],False)
