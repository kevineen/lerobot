"""save_home_pose.py — the pose summary, no bus, no hardware."""

import os
import sys
import unittest

LOCAL_TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, LOCAL_TOOLS)

from save_home_pose import ARM_JOINTS, MAX_SPREAD, summarize  # noqa: E402


def samples(**series):
    n = max([len(v) for v in series.values()] + [3])
    return [{j: series.get(j, [1000] * n)[i] for j in ARM_JOINTS} for i in range(n)]


class SummarizeTest(unittest.TestCase):
    def test_mean_and_spread_per_joint(self):
        pose, spread = summarize(samples(shoulder_lift=[1000, 1010, 1020], wrist_flex=[500, 560, 500]))
        self.assertEqual(pose["shoulder_lift"], 1010)
        self.assertEqual(spread["shoulder_lift"], 20)
        self.assertEqual(pose["wrist_flex"], 520)
        self.assertEqual(spread["wrist_flex"], 60)
        self.assertEqual(spread["shoulder_pan"], 0)

    def test_all_arm_joints_are_reported(self):
        pose, spread = summarize(samples())
        self.assertEqual(tuple(pose), ARM_JOINTS)
        self.assertEqual(tuple(spread), ARM_JOINTS)

    def test_threshold_is_a_few_degrees(self):
        self.assertLess(MAX_SPREAD, 200)
        self.assertGreater(MAX_SPREAD, 10)


if __name__ == "__main__":
    unittest.main()
