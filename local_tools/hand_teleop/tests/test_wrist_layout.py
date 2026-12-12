"""The wrist layout option: which servo models the arm bus is declared with.

`--wrist-layout wrist_sts3250` is for an arm whose servos 4 and 5 have been replaced by STS3250.
The default must leave the stock layout untouched.
"""

import os
import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import robot_io  # noqa: E402

ROBOT_MODULE = "lerobot.robots.so_amazing_hand.so102_amazing_hand"


def motor_models(**kwargs):
    from lerobot.motors import MotorNormMode
    from lerobot.motors.so_arm102 import so102_motors

    motors = so102_motors(MotorNormMode.DEGREES, **kwargs)
    return {joint: motor.model for joint, motor in motors.items()}


class WristLayoutTest(unittest.TestCase):
    def test_default_layout_is_the_stock_one(self):
        models = motor_models()
        self.assertEqual(
            models,
            {
                "shoulder_pan": "sts3235",
                "shoulder_lift": "sts3250",
                "elbow_flex": "sts3250",
                "wrist_flex": "sts3235",
                "wrist_roll": "sts3215",
                "gripper": "sts3215",
            },
        )
        self.assertEqual(motor_models(layout="stock"), models)

    def test_swapped_wrist_changes_only_servos_4_and_5(self):
        models = motor_models(layout="wrist_sts3250", with_gripper=False)
        self.assertEqual(list(models), ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"])
        self.assertEqual(models["wrist_flex"], "sts3250")
        self.assertEqual(models["wrist_roll"], "sts3250")
        stock = motor_models(with_gripper=False)
        self.assertEqual({j: m for j, m in models.items() if j not in ("wrist_flex", "wrist_roll")},
                         {j: m for j, m in stock.items() if j not in ("wrist_flex", "wrist_roll")})

    def test_unknown_layout_is_refused(self):
        with self.assertRaises(ValueError):
            motor_models(layout="wrist_sts3250x")

    def test_follower_config_checks_the_layout(self):
        from lerobot.robots.so_amazing_hand.so102_amazing_hand import SO102AmazingHandFollowerConfig

        follower = SO102AmazingHandFollowerConfig(port="/dev/x", hand_port="/dev/y", wrist_layout="wrist_sts3250")
        self.assertEqual(follower.wrist_layout, "wrist_sts3250")
        with self.assertRaises(ValueError):
            SO102AmazingHandFollowerConfig(port="/dev/x", hand_port="/dev/y", wrist_layout="nope")

    def test_sink_passes_layout_and_id_to_the_robot_config(self):
        made = {}

        class FakeConfig:
            def __init__(self, **kwargs):
                made.update(kwargs)

        class FakeRobot:
            def __init__(self, config):
                made["robot_class"] = type(self).__name__

            def connect(self):
                made["connected"] = True

        fake_module = types.ModuleType(ROBOT_MODULE)
        fake_module.SO102AmazingHandFollowerConfig = FakeConfig
        fake_module.SO102AmazingHandFollower = FakeRobot
        sink = robot_io.ForkSink("/dev/arm", "/dev/hand", 2.0, robot_id="wrist3250", wrist_layout="wrist_sts3250")
        with mock.patch.dict(sys.modules, {ROBOT_MODULE: fake_module}):
            sink.connect()
        self.assertEqual(made["id"], "wrist3250")
        self.assertEqual(made["wrist_layout"], "wrist_sts3250")
        self.assertEqual(made["port"], "/dev/arm")
        self.assertTrue(made["connected"])

    def test_make_sink_defaults(self):
        with mock.patch.object(robot_io, "ForkSink") as sink:
            robot_io.make_sink("so102_amazing_hand", 2.0, "/dev/arm", "/dev/hand")
        sink.assert_called_once_with("/dev/arm", "/dev/hand", 2.0, robot_io.ROBOT_ID, "stock")
        with mock.patch.object(robot_io, "ForkSink") as sink:
            robot_io.make_sink("so102_amazing_hand", 2.0, "/dev/arm", "/dev/hand", "other", "wrist_sts3250")
        sink.assert_called_once_with("/dev/arm", "/dev/hand", 2.0, "other", "wrist_sts3250")


if __name__ == "__main__":
    unittest.main()
