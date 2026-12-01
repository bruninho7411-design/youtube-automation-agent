import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from pve import actions


class ActionTests(unittest.TestCase):
    def synth(self):
        m = np.zeros(300, np.float32)
        m[60:90] = 8.0          # object travels
        m[90:96] = 6.0          # lands (still moving a little)
        m[96:140] = 2.5         # hand adjusts
        m[200:230] = 7.0        # second action
        return m

    def test_activity_finds_two_actions_and_bridges_small_gaps(self):
        m = self.synth()
        m[130:135] = 0.2        # a pause shorter than the merge gap must not split the first action
        iv = actions.activity(m, 30, thr=1.3)
        self.assertEqual(len(iv), 2)
        self.assertAlmostEqual(iv[0][0], 2.0, delta=0.1)
        self.assertAlmostEqual(iv[1][0], 200 / 30, delta=0.1)

    def test_settle_is_the_sharpest_drop_after_the_peak(self):
        m = self.synth()
        t = actions.settle_time(m, 30, 1.8, 5.2)
        self.assertTrue(2.9 <= t <= 3.4, t)

    def test_activity_ignores_blips(self):
        m = np.zeros(100, np.float32)
        m[10:13] = 9.0
        self.assertEqual(actions.activity(m, 30, min_s=0.3), [])


if __name__ == "__main__":
    unittest.main()
