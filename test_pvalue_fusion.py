"""Numerical checks for adaptive empirical fusion."""
import unittest
import numpy as np
from pvalue_fusion_experiment import critic, fusion, all_scores
from single_metric_experiment import upper_tail_p


class FusionTests(unittest.TestCase):
    def test_critic_direction_and_constants(self):
        p=np.array([[.1,.8,.5],[.3,.4,.5],[.7,.2,.5],[.9,.1,.5]])
        weights,_=critic(p)
        np.testing.assert_allclose(weights,critic(1-p)[0])
        self.assertEqual(weights[2],0)
        self.assertAlmostEqual(weights.sum(),1)
        self.assertEqual(critic(np.ones((3,5)))[1],'all_constant')
        np.testing.assert_allclose(critic(np.array([[.1,.5],[.2,.5],[.3,.5]]))[0],[1,0])

    def test_identical_columns(self):
        p=np.tile(np.array([.1,.2,.3])[:,None],(1,5))
        weights,reason=critic(p)
        self.assertEqual(reason,'zero_information')
        np.testing.assert_allclose(weights,np.ones(5)/5)

    def test_fisher_and_stouffer(self):
        p=np.array([[.1,.8,.5],[.3,.4,1.]])
        f,z=fusion(p,np.ones(3)/3,1e-5)
        np.testing.assert_allclose(f*3,-2*np.log(p).sum(axis=1))
        self.assertTrue(np.isfinite(z).all())
        self.assertTrue(np.isfinite(all_scores(np.ones((3,5)),1e-5)[0]).all())

    def test_empirical_ties_and_strict_boundary(self):
        p=upper_tail_p(np.array([1,2,2,3]),np.array([2,4]))
        np.testing.assert_allclose(p,[.8,.2])
        self.assertFalse(p[1]<.2)

    def test_each_graph_has_own_weights(self):
        a=np.array([[.1,.8,.5],[.3,.4,.5],[.7,.2,.5],[.9,.1,.5]])
        b=a[:,[2,1,0]]
        wa=all_scores(a,1e-5)[1]
        wb=all_scores(b,1e-5)[1]
        self.assertEqual(wa[2],0)
        self.assertEqual(wb[0],0)
        np.testing.assert_allclose(wa,wb[::-1])


if __name__=='__main__':
    unittest.main()
