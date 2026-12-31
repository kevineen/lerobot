"""robot_io.ForkSink: every arm goal passes the pose-dependent floor guard (local_tools/floor_guard.py)."""

import os
import sys
import unittest
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
HAND_TELEOP_DIR = os.path.dirname(HERE)
LOCAL_TOOLS = os.path.dirname(HAND_TELEOP_DIR)
sys.path.insert(0, HAND_TELEOP_DIR)
sys.path.insert(0, LOCAL_TOOLS)

import robot_io  # noqa: E402
from floor_guard import FloorGuard  # noqa: E402
from mapping import ARM_JOINTS  # noqa: E402

RANGES = {"shoulder_pan": (36, 4058), "shoulder_lift": (797, 3297), "elbow_flex": (754, 3339), "wrist_flex": (894, 3200), "wrist_roll": (0, 4095)}


class StubFk:
    def has_clearance(self):
        return True

    def clearance(self, raw_counts):
        return 0.08 if raw_counts[2] >= 1500 else 0.03


class RampFk:
    """Clearance rises with the elbow: 0 cm at 1300 counts, 0.5 cm per 10 counts (5 cm at 1400)."""

    def has_clearance(self):
        return True

    def clearance(self, raw_counts):
        return max(0.0, (raw_counts[2] - 1300) * 0.0005)


def norm(raw):
    """The elbow's normalized value for a raw count (its calibrated range 754..3339)."""
    return (raw - 754) / (3339 - 754) * 200.0 - 100.0


class StubBus:
    def __init__(self, present):
        self.calibration = {j: SimpleNamespace(range_min=lo, range_max=hi) for j, (lo, hi) in RANGES.items()}
        self.present = dict(present)
        self.actions = []

    def sync_read(self, name, normalize=True):
        if name != "Present_Position":
            raise AssertionError(name)
        if normalize:
            return {j: (self.present[j] - lo) / (hi - lo) * 200.0 - 100.0 for j, (lo, hi) in RANGES.items()}
        return dict(self.present)


class GuardedSinkTest(unittest.TestCase):
    def make_sink(self):
        sink = robot_io.ForkSink("/dev/null-arm", "/dev/null-hand", 2.0)
        sink.robot = SimpleNamespace(bus=StubBus({"shoulder_pan": 1991, "shoulder_lift": 2589, "elbow_flex": 1545, "wrist_flex": 1793, "wrist_roll": 82}))
        sink.robot.send_action = lambda action: (sink.robot.bus.actions.append(action), dict(action))[1]
        sink.floor_guard = FloorGuard(StubFk())
        return sink

    def test_a_clear_goal_goes_through_and_is_remembered(self):
        sink = self.make_sink()
        sent = sink.send_arm({"shoulder_pan": 0.0, "shoulder_lift": 0.0, "elbow_flex": 0.0, "wrist_flex": 0.0, "wrist_roll": 0.0})  # elbow 2046
        self.assertEqual(len(sink.robot.bus.actions), 1)
        self.assertEqual(sink._last_safe_arm["elbow_flex"], 0.0)
        self.assertEqual(sent["elbow_flex"], 0.0)

    def test_a_goal_into_the_floor_is_replaced_by_the_last_clear_one(self):
        sink = self.make_sink()
        sink.send_arm({"shoulder_pan": 0.0, "shoulder_lift": 0.0, "elbow_flex": 0.0, "wrist_flex": 0.0, "wrist_roll": 0.0})
        sent = sink.send_arm({"shoulder_pan": 0.0, "shoulder_lift": 0.0, "elbow_flex": -100.0, "wrist_flex": 0.0, "wrist_roll": 0.0})  # raw 754
        self.assertEqual(sink.robot.bus.actions[-1]["elbow_flex.pos"], 0.0)
        self.assertEqual(sent["elbow_flex"], 0.0)

    def test_the_first_goal_into_the_floor_holds_the_present_pose(self):
        sink = self.make_sink()
        sink.send_arm({"shoulder_pan": 0.0, "shoulder_lift": 0.0, "elbow_flex": -100.0, "wrist_flex": 0.0, "wrist_roll": 0.0})
        self.assertEqual(sink.robot.bus.actions[-1]["elbow_flex.pos"], (1545 - 754) / 2585 * 200.0 - 100.0)

    def test_without_a_guard_the_goals_pass(self):
        sink = self.make_sink()
        sink.floor_guard = None
        sink.send_arm({"shoulder_pan": 0.0, "shoulder_lift": 0.0, "elbow_flex": -100.0, "wrist_flex": 0.0, "wrist_roll": 0.0})
        self.assertEqual(sink.robot.bus.actions[-1]["elbow_flex.pos"], -100.0)

    def test_an_arm_under_the_margin_may_rise_but_not_sink(self):
        """3 cm up when the teleop starts (laid on the table): a goal above the present goes through
        although it is still under the margin, a goal below it is replaced by the higher last goal."""
        sink = self.make_sink()
        sink.robot.bus.present["elbow_flex"] = 1360
        sink.floor_guard = FloorGuard(RampFk())
        goal = {"shoulder_pan": 0.0, "shoulder_lift": 0.0, "wrist_flex": 0.0, "wrist_roll": 0.0}
        sent = sink.send_arm({**goal, "elbow_flex": norm(1350)})  # 2.5 cm: below the present, first goal
        self.assertEqual(sent["elbow_flex"], norm(1360))  # stay
        sent = sink.send_arm({**goal, "elbow_flex": norm(1385)})  # 4.25 cm: under the margin, above the present
        self.assertEqual(sent["elbow_flex"], norm(1385))
        sent = sink.send_arm({**goal, "elbow_flex": norm(1300)})  # 0 cm
        self.assertEqual(sent["elbow_flex"], norm(1385))  # the last goal, which was higher


if __name__ == "__main__":
    unittest.main()
