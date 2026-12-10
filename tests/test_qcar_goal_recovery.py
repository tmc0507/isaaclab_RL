"""CPU-only tests; run from repo root: python -m unittest discover -s tests -p test_qcar_goal_recovery.py"""
import importlib
import importlib.util
import math
import os
from pathlib import Path
import sys
import types
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"source/isaaclab_assets/isaaclab_assets/QS_car_v1/mixed"
PKG="_qcar_goal_cpu_test"
pkg=types.ModuleType(PKG)
pkg.__path__=[str(BASE)]
sys.modules[PKG]=pkg
g=importlib.import_module(PKG+".goal_layouts")
spec=importlib.util.spec_from_file_location("relative_goal",ROOT/"scripts/qcar/relative_goal.py")
helper=importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


class GoalTests(unittest.TestCase):
    def test_relative_transform(self):
        np.testing.assert_allclose(helper.relative_goal(2,1,math.pi/2,5,3),
                                   [2,-3,math.sqrt(13),-3/math.sqrt(13),2/math.sqrt(13)])
        np.testing.assert_allclose(helper.relative_goal(-.5,0,0,2,0),[2.5,0,2.5,0,1])
        with self.assertRaises(ValueError):
            helper.relative_goal(float("nan"),0,0,2,0)

    def test_forward_field(self):
        start=np.zeros(3)
        goal=np.array([2.4,0.])
        field,fwd=g.build_fields((),start,goal)
        self.assertEqual(field.shape,(g.SIDE,g.SIDE,g.YAW_BINS))
        self.assertLess(g.forward_lookup(fwd,start),g.FORWARD_CAP)
        self.assertTrue(g.forward_options(start,(),start,goal,fwd).any())
        self.assertEqual(g.forward_lookup(fwd,[99,0,0]),g.FORWARD_CAP)

    @unittest.skipUnless(os.getenv("QCAR_TEST_BANK")=="1","opt-in slower layout generation")
    def test_bank(self):
        for family in ("A02","D08","F02"):
            with self.subTest(family=family):
                item=g.make_layout(family,42)
                goal=np.array(item.goals[0][:2])
                start=item.witness[0]
                self.assertGreaterEqual(np.linalg.norm(goal-start[:2]),g.GOAL_MIN-1e-6)
                self.assertFalse(g.forward_options(start,item.obstacles,start,goal,item.forward_field).any())
                self.assertTrue(g.forward_options(item.witness[-1],item.obstacles,start,goal,item.forward_field).any())
                self.assertTrue(g.clear_paths(item.witness[None],item.obstacles,g.HANDOFF_MARGIN).all())


if __name__=="__main__":
    unittest.main()
