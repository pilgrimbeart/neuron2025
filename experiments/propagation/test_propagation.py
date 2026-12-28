"""Run from this directory with python3 -m unittest."""
import unittest
import numpy as np
from propagation import Sheet, measure


class Propagation(unittest.TestCase):
    def test_emission(self):
        sheet = Sheet()
        sheet.flame[0, :3] = [.27, .30, .33]
        np.testing.assert_allclose(sheet.light()[0, :3], [0, .25, .5])
        self.assertAlmostEqual(sheet.q, .30)
        self.assertEqual(Sheet(gain=12, compensate=False).q, .30)

    def test_darkness_and_no_self_excitation(self):
        sheet = Sheet(gain=0.1)
        self.assertEqual(measure(sheet)[:3], (1, 0, 0))
        for _ in range(10):
            self.assertFalse(sheet.step().any())

    def test_random_updates(self):
        sheet = Sheet()
        sheet.energy.fill(.5)
        sheet.step()
        self.assertTrue((sheet.energy == .5).any())
        self.assertTrue((sheet.energy > .5).any())
        self.assertRaises(ValueError, Sheet, probability=1)

    def test_speed_order_and_recovery(self):
        fast, slow = [measure(Sheet(size=33, q0=q)) for q in (.26, .34)]
        for trial in fast, slow:
            self.assertEqual(trial[:3], (33**2, 0, 0))
        self.assertGreater(fast[3], 1.5 * slow[3])


if __name__ == "__main__":
    unittest.main()
