"""CPU-only geometry regression tests; no Isaac Sim startup required."""
import importlib.util
from pathlib import Path
import sys
import types
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "mixed"
PACKAGE = "_qcar_geometry_test"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT)]
sys.modules[PACKAGE] = package
from _qcar_geometry_test.layouts import box, footprint_clearance, RADIUS
from _qcar_geometry_test.generalized_layouts import (
    HANDOFF_MARGIN, SAMPLE_PAD, local_path, make_procedural_layout,
    search_recovery, straight_score,
)


class GeometryTests(unittest.TestCase):
    def test_motion(self):
        np.testing.assert_allclose(local_path(0.2, 0.)[-1], (0.2, 0., 0.), atol=1e-8)
        self.assertAlmostEqual(local_path(-0.2, 1/RADIUS)[-1, 2], -0.2/RADIUS)

    def test_prefix(self):
        self.assertAlmostEqual(straight_score((0., 0., 0.), (box(2., 0., .16, .16),)), 1.)
        self.assertLess(straight_score((0., 0., 0.), (box(.6, 0., .16, .16),)), 0.5)

    def test_forward_first(self):
        obstacles = (box(.65, 0., .16, .16), box(-.36, 0., .16, .16))
        result = search_recovery((0., 0., 0.), obstacles, max_nodes=1000, first_gear=1)
        self.assertIsNotNone(result)
        path, gears = result
        self.assertEqual(gears[0], 1)
        self.assertGreater(footprint_clearance(path, obstacles, HANDOFF_MARGIN + SAMPLE_PAD).min(), 0.)
        self.assertEqual(straight_score(path[-1], obstacles), 1.)

    def test_already_clear(self):
        self.assertIsNone(search_recovery((0., 0., 0.), (box(2., 0., .16, .16),)))

    def test_seed_and_witness(self):
        a = make_procedural_layout("A03", 42)
        b = make_procedural_layout("A03", 42)
        np.testing.assert_array_equal(a.witness, b.witness)
        self.assertEqual(a.obstacles, b.obstacles)
        self.assertLess(straight_score(a.witness[0], a.obstacles), 1.)
        self.assertEqual(straight_score(a.witness[-1], a.obstacles), 1.)
        self.assertGreater(footprint_clearance(a.witness, a.obstacles, HANDOFF_MARGIN + SAMPLE_PAD).min(), 0.)


if __name__ == "__main__":
    unittest.main()
