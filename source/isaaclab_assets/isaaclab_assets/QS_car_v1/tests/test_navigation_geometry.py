"""CPU regression checks for V2; run without Isaac Sim."""
from pathlib import Path
import sys
import types
import unittest

import numpy as np

PACKAGE = "_qcar_navigation_test"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(Path(__file__).resolve().parents[1] / "mixed")]
sys.modules[PACKAGE] = package
from _qcar_navigation_test.layouts import box, wall, footprint_clearance
from _qcar_navigation_test.navigation_layouts import (
    HORIZON, COST_CAP, HANDOFF_MARGIN, SAMPLE_PAD, forward_templates,
    forward_options, build_cost_field, lookup, search_witness, make_layout,
)


class NavigationTests(unittest.TestCase):
    def test_templates(self):
        paths = forward_templates()
        self.assertEqual(paths.shape[0], 25)
        np.testing.assert_allclose(paths[:,0], 0., atol=1e-6)
        np.testing.assert_allclose(paths[0,-1], (HORIZON,0.,0.), atol=1e-6)

    def test_open_space(self):
        start = np.zeros(3)
        self.assertTrue(forward_options(start, (), start).any())
        self.assertEqual(lookup(build_cost_field((), start), start), 0.)

    def test_no_return_to_original_trap(self):
        spawn = np.zeros(3)
        pose = np.array((-0.7,0.,0.))
        self.assertFalse(forward_options(pose, (), spawn)[0])

    def test_wall_and_witness(self):
        start = np.zeros(3)
        obstacles = tuple(wall((.55,-.55),(.55,.55)) +
                          wall((-1.0,-.55),(.55,-.55)) +
                          wall((-1.0,.55),(.55,.55)))
        self.assertFalse(forward_options(start, obstacles, start).any())
        field = build_cost_field(obstacles, start)
        self.assertGreater(lookup(field,start), 0.)
        self.assertLess(lookup(field,start), COST_CAP)
        result = search_witness(start, obstacles, field, max_nodes=1200)
        self.assertIsNotNone(result)
        path, gears = result
        self.assertGreater(footprint_clearance(path,obstacles,HANDOFF_MARGIN+SAMPLE_PAD).min(),0.)
        self.assertTrue(forward_options(path[-1],obstacles,start).any())

    def test_seeded_bank_item(self):
        item = make_layout("A02", 42)
        self.assertFalse(forward_options(item.witness[0],item.obstacles,item.witness[0]).any())
        self.assertTrue(forward_options(item.witness[-1],item.obstacles,item.witness[0]).any())
        self.assertGreater(footprint_clearance(item.witness,item.obstacles,HANDOFF_MARGIN+SAMPLE_PAD).min(),0.)

    def test_f02_reported_seed(self):
        # Regression: the original coarse lattice rejected all 100 candidates.
        item = make_layout("F02", 65000237)
        self.assertFalse(forward_options(item.witness[0],item.obstacles,item.witness[0]).any())
        self.assertTrue(forward_options(item.witness[-1],item.obstacles,item.witness[0]).any())
        self.assertGreater(footprint_clearance(item.witness,item.obstacles,HANDOFF_MARGIN+SAMPLE_PAD).min(),0.)
        self.assertLess(lookup(item.cost_field,item.witness[0]),COST_CAP)


if __name__ == "__main__":
    unittest.main()
