"""Run with python -m unittest discover -s tests -p test_qcar_goal_progress.py."""
import importlib.util
from pathlib import Path
import unittest
import torch

path=Path(__file__).resolve().parents[1]/"source/isaaclab_assets/isaaclab_assets/QS_car_v1/mixed/goal_progress.py"
spec=importlib.util.spec_from_file_location("goal_progress",path)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ProgressTest(unittest.TestCase):
    def test_loop_progress_reset_and_handoff(self):
        m=module.ProgressMonitor(3,.1,"cpu")
        prev=torch.zeros(3)
        travel=torch.zeros(3)
        active=torch.ones(3,dtype=torch.bool)
        nav=torch.zeros(3,dtype=torch.bool)
        loop=False
        for i in range(70):
            x=torch.tensor([.15*(1-abs((i%20)-10)/10),i*.01,0.])
            travel+=(x-prev).abs()
            prev=x
            m.step(torch.stack((x,torch.zeros(3)),1),torch.zeros(3),travel,
                   torch.tensor([4.,4.-i*.015,4.]),torch.zeros(3),active,nav)
            loop |= bool(m.loop[0])
            self.assertEqual(m.loop[1],0)
            self.assertEqual(m.stall[1],0)
        self.assertTrue(loop)
        self.assertGreater(m.stall[0],0)
        self.assertGreater(m.stall[2],0)
        m.reset(torch.tensor([0]))
        self.assertEqual(m.age[0],0)
        self.assertFalse(m.valid[0].any())
        self.assertGreater(m.age[2],0)
        m.step(torch.zeros(3,2),torch.zeros(3),travel,torch.tensor([4.,3.,4.]),
               torch.zeros(3),active,torch.ones(3,dtype=torch.bool))
        self.assertFalse(m.stall.any())
        self.assertFalse(m.loop.any())


if __name__=="__main__":
    unittest.main()
