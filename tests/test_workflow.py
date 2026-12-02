import unittest
import numpy as np
from benchmark import load_data, bootstrap_auc, candidate_models


class BenchmarkTests(unittest.TestCase):
    def test_disjoint_stratified_split(self):
        a,b,c,d=load_data()
        self.assertFalse(set(a.index)&set(b.index))
        self.assertEqual(len(a)+len(b),569)
        self.assertLess(abs(c.mean()-d.mean()),.02)

    def test_perfect_classifier_auc(self):
        lo,hi=bootstrap_auc([0,0,1,1],[.1,.2,.8,.9],n_boot=50)
        self.assertEqual(lo,1);self.assertEqual(hi,1)

    def test_scaling_inside_estimator_pipeline(self):
        models=candidate_models(42)
        for name in ['Logistic regression','RBF SVM','Deep MLP']:
            self.assertIn('scale',models[name][0].named_steps)


if __name__=='__main__':unittest.main()
