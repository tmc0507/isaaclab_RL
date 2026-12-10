"""CPU-only V4 tests: python -m unittest discover -s tests -p test_qcar_reorientation.py"""
import importlib
import math
import os
from pathlib import Path
import sys
import types
import unittest

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"source/isaaclab_assets/isaaclab_assets/QS_car_v1/mixed"
PKG="_qcar_v4_cpu_test"
pkg=types.ModuleType(PKG)
pkg.__path__=[str(BASE)]
sys.modules[PKG]=pkg
h=importlib.import_module(PKG+".reorientation_heading")
c=importlib.import_module(PKG+".reorientation_cost")
g=importlib.import_module(PKG+".goal_layouts")


class ReorientationTests(unittest.TestCase):
    def test_heading_direction_and_no_stationary_reward(self):
        xy=torch.zeros(4,2)
        goal=torch.tensor([[2.,0.],[2.,0.],[2.,0.],[0.,0.]])
        yaw=torch.tensor([0.,math.pi/2,math.pi,0.])
        cosine=h.waypoint_alignment(xy,yaw,goal)
        torch.testing.assert_close(cosine,torch.tensor([1.,0.,-1.,0.]),atol=1e-6,rtol=0.)
        p=h.heading_potential(cosine,torch.zeros(4))
        self.assertGreater(p[0].item(),p[1].item())
        self.assertGreater(p[1].item(),p[2].item())
        torch.testing.assert_close(p-p,torch.zeros_like(p))
        # Turning away is a signed penalty, not an action restriction.
        self.assertLess((p[2]-p[0]).item(),0.)
        self.assertGreater(h.heading_potential(cosine,torch.ones(4))[0].item(),p[0].item())

    def test_short_offsets(self):
        offsets=c.local_offsets()
        self.assertEqual({length for length,_ in offsets},set(c.LENGTHS))
        self.assertEqual(c.LOCAL_YAW_BINS,72)
        for length, headings in offsets:
            self.assertEqual(len(headings),c.LOCAL_YAW_BINS)
            for i,(samples,(_,_,j)) in enumerate(headings):
                bins=(j-i+c.LOCAL_YAW_BINS//2)%c.LOCAL_YAW_BINS-c.LOCAL_YAW_BINS//2
                self.assertLessEqual(abs(bins)*2*math.pi/c.LOCAL_YAW_BINS/length,1/c.RADIUS+1e-6)
                self.assertTrue(samples)

    def test_local_cost_with_witness(self):
        # Open space, no coarse anchors. The fine graph must propagate the
        # continuous witness's terminal anchor in both position and heading.
        witness=np.array([[0.,0.,0.],[.05,0.,0.],[.10,0.,0.]])
        layout=types.SimpleNamespace(
            witness=witness, obstacles=(),
            cost_field=np.full((c.SIDE,c.SIDE,c.YAW_BINS),c.COST_CAP,dtype=np.float32),
        )
        field=c.build_local_cost(layout)
        self.assertEqual(field.shape,(c.LOCAL_SIDE,c.LOCAL_SIDE,c.LOCAL_YAW_BINS))
        self.assertTrue(np.isfinite(field).all())
        self.assertGreater(field[c.LOCAL_HALF,c.LOCAL_HALF,0],0.)
        self.assertLess(field[c.LOCAL_HALF,c.LOCAL_HALF,0],c.COST_CAP)
        self.assertAlmostEqual(float(field[c.LOCAL_HALF+2,c.LOCAL_HALF,0]),0.)
        self.assertLess(field[c.LOCAL_HALF-2,c.LOCAL_HALF,0],c.COST_CAP)

    @unittest.skipUnless(os.getenv("QCAR_TEST_BANK")=="1","opt-in procedural cases")
    def test_real_layouts(self):
        for family in ("A02","B01","D08","F02"):
            with self.subTest(family=family):
                layout=g.make_layout(family,42)
                field=c.build_local_cost(layout)
                self.assertTrue(np.isfinite(field).all())
                self.assertLess(float(field.min()),c.COST_CAP)


if __name__=="__main__":
    unittest.main()
