"""local_tools/floor_guard.py — the pose-dependent floor check that replaced the per-joint box."""

import math
import os
import sys
import unittest
from types import SimpleNamespace

LOCAL_TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(LOCAL_TOOLS, "hand_teleop"))
sys.path.insert(0, LOCAL_TOOLS)

from floor_guard import FloorGuard, goal_raw  # noqa: E402
from mapping import ARM_JOINTS  # noqa: E402

#: the servos' full ranges (the 2026-12-30 06:10 calibration)
CAL = {
    "shoulder_pan": SimpleNamespace(range_min=36, range_max=4058),
    "shoulder_lift": SimpleNamespace(range_min=797, range_max=3297),
    "elbow_flex": SimpleNamespace(range_min=754, range_max=3339),
    "wrist_flex": SimpleNamespace(range_min=894, range_max=3200),
    "wrist_roll": SimpleNamespace(range_min=0, range_max=4095),
}


class StubFk:
    """Clearance from the elbow alone: 8 cm when it is at or above 1500 counts, 3 cm below."""

    def __init__(self):
        self.calls = 0

    def has_clearance(self):
        return True

    def clearance(self, raw_counts):
        self.calls += 1
        return 0.08 if raw_counts[2] >= 1500 else 0.03


class GoalRawTest(unittest.TestCase):
    def test_normalized_goals_become_raw_counts_with_the_buss_arithmetic(self):
        targets = {"shoulder_pan": 0.0, "shoulder_lift": -100.0, "elbow_flex": 100.0, "wrist_flex": 0.0, "wrist_roll": 92.2}
        raw = goal_raw(CAL, targets)
        self.assertEqual(raw, [round((0 + 100) / 200 * 4022 + 36), 797, 3339, round((0 + 100) / 200 * 2306 + 894), 3935])

    def test_a_joint_without_a_goal_keeps_its_present_position_and_the_roll_folds(self):
        present = {"shoulder_pan": 1991, "shoulder_lift": 2589, "elbow_flex": 1545, "wrist_flex": 1793, "wrist_roll": 4090}
        raw = goal_raw(CAL, {"elbow_flex": -100.0, "wrist_roll": -101.0}, present)  # the roll goal lies 1 unit past the wrap
        self.assertEqual(raw[2], 754)
        self.assertEqual(raw[0], 1991)  # no goal: the present
        self.assertEqual(raw[4], 4076)  # -20.5 counts past the wrap: rounded, folded back into 0..4095
        self.assertEqual(goal_raw(CAL, {}, None), [None] * 5)


class FloorGuardTest(unittest.TestCase):
    def test_a_goal_below_the_margin_is_blocked_and_explained(self):
        guard = FloorGuard(StubFk())
        self.assertTrue(guard.active)
        ok, clearance = guard.check_goal(CAL, {"elbow_flex": -10.0})  # raw 1916: high enough
        self.assertTrue(ok)
        self.assertAlmostEqual(clearance, 8.0)
        ok, clearance = guard.check_goal(CAL, {"elbow_flex": -100.0})  # raw 754: through the table
        self.assertFalse(ok)
        self.assertAlmostEqual(clearance, 3.0)
        message = guard.blocked(clearance)
        self.assertIn("3.0 cm", message)
        self.assertIn("余裕 5 cm", message)

    def test_without_clearance_data_everything_passes_and_says_nan(self):
        guard = FloorGuard(None)
        self.assertFalse(guard.active)
        ok, clearance = guard.check([1, 2, 3, 4, 5])
        self.assertTrue(ok)
        self.assertTrue(math.isnan(clearance))

    def test_the_margin_is_a_parameter(self):
        strict = FloorGuard(StubFk(), margin_m=0.1)
        self.assertFalse(strict.check([1991, 2589, 1545, 1793, 82])[0])  # 8 cm < 10 cm


class RampFk:
    """Clearance rises with the elbow: 0 cm at 1300 counts, 0.5 cm per 10 counts (5 cm at 1400)."""

    def has_clearance(self):
        return True

    def clearance(self, raw_counts):
        return max(0.0, (raw_counts[2] - 1300) * 0.0005)


class RiseFromUnderTheMarginTest(unittest.TestCase):
    """An arm laid on the table before the torque went on rests under the margin: it must still be
    able to rise, or the guard would keep it there for good."""

    LOW = [1991, 2589, 1360, 1793, 82]  # 3 cm
    MID = [1991, 2589, 1385, 1793, 82]  # 4.25 cm: still under the margin
    DOWN = [1991, 2589, 1300, 1793, 82]  # 0 cm

    def test_a_goal_under_the_margin_passes_only_when_it_stays_or_rises_from_the_reference(self):
        guard = FloorGuard(RampFk())
        self.assertFalse(guard.check(self.MID)[0])  # no reference: under the margin
        self.assertTrue(guard.check(self.MID, reference_cm=3.0)[0])  # rising from 3 cm
        self.assertTrue(guard.check(self.LOW, reference_cm=3.0)[0])  # level
        self.assertTrue(guard.check([1991, 2589, 1359, 1793, 82], reference_cm=3.0)[0])  # 0.05 cm of jitter is level
        self.assertFalse(guard.check(self.DOWN, reference_cm=3.0)[0])  # sinking
        self.assertFalse(guard.check(self.MID, reference_cm=4.5)[0])  # the last goal sent was higher than the present

    def test_the_reference_is_the_higher_of_the_present_pose_and_the_last_goal(self):
        guard = FloorGuard(RampFk())
        present = dict(zip(ARM_JOINTS, self.LOW))
        self.assertAlmostEqual(guard.rise_reference(present, 2.0), 3.0)  # the present is higher than the last goal
        self.assertAlmostEqual(guard.rise_reference(present, 4.5), 4.5)  # the arm sagged below the last goal
        self.assertAlmostEqual(guard.rise_reference(None, 4.5), 4.5)
        self.assertTrue(math.isnan(guard.rise_reference(None, float("nan"))))

    def test_the_message_says_when_the_arm_itself_is_under_the_margin(self):
        message = FloorGuard(RampFk()).blocked(2.0, low=True)
        self.assertIn("今の姿勢がすでに余裕 5 cm より低い", message)
        self.assertIn("2.0 cm", message)
        self.assertNotIn("床避け: その目標では", message)


if __name__ == "__main__":
    unittest.main()
