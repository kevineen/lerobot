"""ConsoleSink torque handling against a stub robot (no lerobot import needed).

The stub records the order of the bus calls: the anti-jump hold (goal = present)
must be written before torque is enabled, on the arm and on the hand alike.
"""

import contextlib
import os
import sys
import threading
import time
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROBOT_CONSOLE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAND_TELEOP_DIR = os.path.join(os.path.dirname(ROBOT_CONSOLE_DIR), "hand_teleop")
sys.path.insert(0, ROBOT_CONSOLE_DIR)
sys.path.insert(0, HAND_TELEOP_DIR)

import server  # noqa: E402

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
ARM_RAW = {name: 2048 for name in ARM_JOINTS}


class StubCal:
    """One motor's calibration entry (range + drive_mode) as the bus exposes it."""

    def __init__(self, range_min, range_max):
        self.range_min = range_min
        self.range_max = range_max
        self.drive_mode = 0


class StubBus:
    def __init__(self):
        self.calls = []
        self.torque_register = {}  # Torque_Enable readback, per joint (0 = off)
        self.voltage_register = {}  # Present_Voltage readback in 0.1 V LSB (default 12.0 V)
        self.current_register = {}  # Present_Current readback in 6.932 mA LSB (default 0)
        self.goal_register = {}  # Goal_Position readback, per joint; sync_write("Goal_Position") fills it
        self.velocity_register = {}  # Goal_Velocity readback (raw), per joint
        self.p_gain_register = {}  # P_Coefficient readback, per joint
        self.calibration = {name: StubCal(0, 4095) for name in ARM_RAW}

    @contextlib.contextmanager
    def torque_disabled(self, motors=None):
        """Like the fork bus's manager: guarantees the torque is re-enabled on exit."""
        self.calls.append(("torque_disabled_enter",))
        self.disable_torque(motors)
        try:
            yield
        finally:
            self.enable_torque(motors)

    def sync_read(self, data_name, motors=None, normalize=True, num_retry=0):
        self.calls.append(("sync_read", data_name, normalize))
        if data_name == "Torque_Enable":
            return {name: self.torque_register.get(name, 0) for name in ARM_RAW}
        if data_name == "Present_Voltage":
            return {name: self.voltage_register.get(name, 120) for name in ARM_RAW}
        if data_name == "Present_Current":
            return {name: self.current_register.get(name, 0) for name in ARM_RAW}
        if data_name == "Goal_Position":
            return dict(self.goal_register)
        if data_name == "Goal_Velocity":
            return dict(self.velocity_register)
        if data_name == "P_Coefficient":
            return dict(self.p_gain_register)
        return dict(ARM_RAW)

    def sync_write(self, data_name, values, normalize=True, num_retry=0):
        self.calls.append(("sync_write", data_name, normalize))
        if data_name == "Goal_Position" and isinstance(values, dict):
            self.goal_register.update({name: int(value) for name, value in values.items()})
        if data_name == "Goal_Velocity" and isinstance(values, dict):
            self.velocity_register.update({name: int(value) for name, value in values.items()})
        if data_name == "P_Coefficient" and isinstance(values, dict):
            self.p_gain_register.update({name: int(value) for name, value in values.items()})

    def read(self, data_name, motor, normalize=True, num_retry=0):
        self.calls.append(("read", data_name, motor, normalize))
        if data_name == "Goal_Position":
            return self.goal_register.get(motor, 0)
        return 0

    def write(self, data_name, motor, value, normalize=True, num_retry=0):
        self.calls.append(("write", data_name, motor, normalize))
        if data_name == "Goal_Position":
            self.goal_register[motor] = int(value)

    def enable_torque(self, motors=None, num_retry=0):
        self.calls.append(("enable_torque",))
        self.torque_register = {name: 1 for name in ARM_RAW}  # the enable took effect

    def disable_torque(self, motors=None, num_retry=0):
        self.calls.append(("disable_torque",))
        self.torque_register = {}


class StubHand:
    def __init__(self):
        self.calls = []
        self.torque_flags = [0] * 8  # sync_read_torque_enable readback
        self.raw_currents = [0] * 8  # sync_read_present_current readback

    def sync_read_present_position(self, ids):
        self.calls.append(("read", tuple(ids)))
        return {i: 100 * i for i in ids}

    def sync_read_torque_enable(self, ids):
        self.calls.append(("read_torque", tuple(ids)))
        return list(self.torque_flags)

    def sync_read_present_current(self, ids):
        self.calls.append(("read_current", tuple(ids)))
        return list(self.raw_currents)

    def sync_write_goal_speed(self, ids, speeds):
        self.calls.append(("speed", tuple(ids)))

    def sync_write_goal_position(self, ids, positions):
        self.calls.append(("position", tuple(ids)))

    def sync_write_torque_enable(self, ids, flags):
        self.calls.append(("torque", tuple(ids), tuple(flags)))


class StubRobot:
    def __init__(self):
        self.bus = StubBus()
        self.hand = StubHand()
        self.MaxSpeed = 10
        self._hand_torque_enabled = True

    def _hand_torque_flags(self, enabled):
        return [enabled] * 8

    def send_action(self, action):
        return dict(action)


class ReadOnlyHand(StubHand):
    """Like the fork's hand controller (a pybind object): attributes cannot be assigned —
    patching a method on it raises, which the first version of ConsoleSink.connect did."""

    def __init__(self):
        object.__setattr__(self, "calls", [])
        object.__setattr__(self, "torque_flags", [0] * 8)
        object.__setattr__(self, "raw_currents", [0] * 8)

    def __setattr__(self, name, value):
        raise AttributeError(f"'{type(self).__name__}' object attribute '{name}' is read-only")


class ForkLikeRobot(StubRobot):
    """connect() as the fork does it: configure() under the bus's torque_disabled() — which
    re-enables on exit — then the hand is enabled and its flag set. The hand controller is
    read-only like the real (pybind) one."""

    def __init__(self):
        super().__init__()
        self.hand = ReadOnlyHand()

    def connect(self):
        with self.bus.torque_disabled():
            self.bus.calls.append(("configure",))
        self.hand.sync_write_torque_enable(list(range(1, 9)), self._hand_torque_flags(True))
        self._hand_torque_enabled = True


class ConsoleSinkConnect(unittest.TestCase):
    def test_the_fork_like_connect_alone_energises_the_arm(self):
        robot = ForkLikeRobot()
        robot.connect()
        self.assertEqual(set(robot.bus.torque_register.values()), {1})
        self.assertIn(("torque", tuple(range(1, 9)), (True,) * 8), robot.hand.calls)

    def test_connect_leaves_the_torque_off(self):
        """F-20261230-01: with shrunk servo limits and the arm resting outside them, a torque ON
        is the unverified situation torque_on() refuses — merely starting the console must not
        create it. The fork's connect() is run, but nothing stays energised."""
        sink = server.ConsoleSink("/dev/null-arm", "/dev/null-hand", 2.0)
        robot = ForkLikeRobot()
        with mock.patch.object(sink, "make_robot", return_value=robot):
            sink.connect()
        self.assertIn(("configure",), robot.bus.calls)  # the fork's configure() did run
        self.assertEqual(robot.bus.torque_register, {})  # ...and the torque is still off
        self.assertNotIn(("torque", tuple(range(1, 9)), (True,) * 8), robot.hand.calls)
        self.assertFalse(robot._hand_torque_enabled)
        self.assertNotIn("torque_disabled", vars(robot.bus))  # the fork's own manager is back
        self.assertIs(robot.hand, sink.robot.hand)  # the real controller again, not the wrapper
        self.assertIsInstance(robot.hand, ReadOnlyHand)
        self.assertEqual(sink.hold_joints, set())
        self.assertIs(sink.robot, robot)

    def test_the_quiet_hand_forwards_everything_but_enabling(self):
        hand = ReadOnlyHand()
        quiet = server._QuietHand(hand)
        quiet.sync_write_torque_enable([1, 2], [True, True])  # dropped
        quiet.sync_write_torque_enable([1, 2], [0, 0])  # disabling passes
        self.assertEqual([c for c in hand.calls if c[0] == "torque"], [("torque", (1, 2), (0, 0))])
        self.assertEqual(quiet.sync_read_torque_enable([1, 2]), [0] * 8)  # any other call goes through

    def test_a_failed_connect_drops_the_robot(self):
        sink = server.ConsoleSink("/dev/null-arm", "/dev/null-hand", 2.0)
        robot = ForkLikeRobot()

        def boom():
            raise OSError("port busy")

        robot.connect = boom
        with mock.patch.object(sink, "make_robot", return_value=robot):
            with self.assertRaises(OSError):
                sink.connect()
        self.assertIsNone(sink.robot)
        self.assertNotIn("torque_disabled", vars(robot.bus))  # the patch never outlives connect()
        self.assertIsInstance(robot.hand, ReadOnlyHand)


class ConsoleSinkBeforeConnect(unittest.TestCase):
    def test_degrees_per_unit_are_empty_before_connect(self):
        """The console builds its state before the sink connects (startup crashed on this once)."""
        sink = server.ConsoleSink("/dev/null-arm", "/dev/null-hand", 2.0)
        sink.servo_speed_cap = "auto"
        self.assertEqual(sink.degrees_per_unit(), {})
        limits = server.Limits(ARM_JOINTS, path=Path(tempfile.mkdtemp()) / "joint_limits.json")
        console = server.ConsoleState(sink, limits, "none")
        self.assertTrue(console.auto_speed_cap)
        self.assertEqual(sink.servo_speed_cap["shoulder_lift"], round(0.9 * 16.5 * 4096 / 360 / 15))  # nominal
        sink.robot = StubRobot()
        sink.servo_speed_cap = "auto"
        console._apply_speed_cap()
        # the cap follows the count-based speed (12.5 counts per unit, the same for every joint), not the
        # stub's wider range: a floor box must not change how fast the arm moves
        self.assertEqual(sink.servo_speed_cap["shoulder_lift"], max(1, round(0.9 * 0.5 * 12.5 * 360 / 4096 * 30 * 4096 / 360 / 15)))


class ConsoleSinkTorque(unittest.TestCase):
    def make_sink(self):
        sink = server.ConsoleSink("/dev/null-arm", "/dev/null-hand", 2.0)
        sink.robot = StubRobot()
        return sink, sink.robot

    def test_torque_off_disables_both_buses(self):
        sink, robot = self.make_sink()
        sink.torque_off()
        self.assertIn(("disable_torque",), robot.bus.calls)
        hand_torque = [call for call in robot.hand.calls if call[0] == "torque"]
        self.assertEqual(hand_torque, [("torque", server.ConsoleSink.HAND_IDS, (False,) * 8)])
        self.assertFalse(robot._hand_torque_enabled)

    def test_torque_on_holds_present_pose_before_enabling(self):
        sink, robot = self.make_sink()
        sink.torque_on()
        # voltage check, hold (raw), hold read-back, enable, readback — in this order
        kinds = [call[1] if call[0] in ("sync_read", "sync_write") else call[0] for call in robot.bus.calls]
        self.assertEqual(
            kinds,
            ["Present_Voltage", "Present_Position", "Goal_Position", "Goal_Position", "enable_torque", "Torque_Enable"],
        )
        # the hold is written in raw units, like the fork's own configure()
        self.assertEqual(robot.bus.calls[2], ("sync_write", "Goal_Position", False))

    def test_speed_cap_is_written_verified_and_cleared_with_the_torque(self):
        """--servo-speed-cap: Goal_Velocity goes to every arm servo once the torque is on, is read
        back, and goes back to 0 at torque OFF (a servo that kept it would surprise the next tool)."""
        sink, robot = self.make_sink()
        sink.servo_speed_cap = 4
        sink.torque_on()
        writes = [call for call in robot.bus.calls if call[:2] == ("sync_write", "Goal_Velocity")]
        self.assertEqual(writes, [("sync_write", "Goal_Velocity", False)])
        self.assertEqual(robot.bus.velocity_register, dict.fromkeys(ARM_RAW, 4))
        self.assertIn(("sync_read", "Goal_Velocity", False), robot.bus.calls)
        sink.torque_off()
        self.assertEqual(robot.bus.velocity_register, dict.fromkeys(ARM_RAW, 0))

    def test_speed_cap_that_does_not_take_fails_the_torque_on(self):
        sink, robot = self.make_sink()
        sink.servo_speed_cap = 4
        original = robot.bus.sync_write

        def dropping(data_name, values, normalize=True, num_retry=0):
            if data_name == "Goal_Velocity":
                raise ConnectionError("no status packet")
            return original(data_name, values, normalize, num_retry)

        robot.bus.sync_write = dropping
        with self.assertRaises(ConnectionError):
            sink.torque_on()
        self.assertEqual(robot.bus.torque_register, {})  # nothing left energised without the cap
        self.assertEqual(robot.hand.torque_flags, [0] * 8)

    def test_p_gain_override_is_written_before_the_hold_and_restored_at_torque_off(self):
        """--servo-p-gain: the fork leaves P=16 (half the servo default) and under the AmazingHand the
        elbow then held 26 counts behind its goal and could not lift (2026-12-30)."""
        sink, robot = self.make_sink()
        robot.bus.p_gain_register = dict.fromkeys(ARM_RAW, 16)
        sink.servo_p_gain = {"elbow_flex": 32}
        sink.torque_on()
        self.assertEqual(robot.bus.p_gain_register["elbow_flex"], 32)
        self.assertEqual(robot.bus.p_gain_register["shoulder_lift"], 16)
        writes = [call[1] for call in robot.bus.calls if call[0] == "sync_write"]
        self.assertLess(writes.index("P_Coefficient"), writes.index("Goal_Position"))  # the hold already runs with it
        sink.torque_off()
        self.assertEqual(robot.bus.p_gain_register["elbow_flex"], 16)

    def test_p_gain_can_be_changed_while_the_torque_is_on_and_still_restores_the_original(self):
        """POST /api/servo: 19:09 UTC the shoulder stalled behind the vertical with P=16 and a restart
        would have meant dropping the arm. A later change must not lose the first backup."""
        sink, robot = self.make_sink()
        robot.bus.p_gain_register = dict.fromkeys(ARM_RAW, 16)
        sink.torque_on()
        sink.set_servo_p_gain({"shoulder_lift": 32})
        self.assertEqual(robot.bus.p_gain_register["shoulder_lift"], 32)
        self.assertEqual(robot.bus.p_gain_register["elbow_flex"], 16)
        sink.set_servo_p_gain({"shoulder_lift": 32, "elbow_flex": 32})
        self.assertEqual(robot.bus.p_gain_register["elbow_flex"], 32)
        sink.torque_off()
        self.assertEqual(robot.bus.p_gain_register, dict.fromkeys(ARM_RAW, 16))
        sink.set_servo_p_gain({"shoulder_lift": 32})  # torque off: only remembered
        self.assertEqual(robot.bus.p_gain_register["shoulder_lift"], 16)
        sink.torque_on()
        self.assertEqual(robot.bus.p_gain_register["shoulder_lift"], 32)
        sink.torque_off()
        self.assertEqual(robot.bus.p_gain_register["shoulder_lift"], 16)

    def test_p_gain_that_does_not_take_fails_the_torque_on(self):
        sink, robot = self.make_sink()
        robot.bus.p_gain_register = dict.fromkeys(ARM_RAW, 16)
        sink.servo_p_gain = 32
        robot.bus.sync_write = lambda *args, **kwargs: None  # the write never reaches the servos
        with self.assertRaisesRegex(RuntimeError, "P ゲイン"):
            sink.torque_on()
        self.assertEqual(robot.bus.torque_register, {})  # nothing energised
        self.assertEqual(robot.hand.torque_flags, [0] * 8)

    def test_without_a_p_gain_override_the_register_is_untouched(self):
        sink, robot = self.make_sink()
        sink.torque_on()
        sink.torque_off()
        self.assertFalse([call for call in robot.bus.calls if call[1:2] == ("P_Coefficient",)])

    def test_without_a_speed_cap_the_register_is_untouched(self):
        sink, robot = self.make_sink()
        sink.torque_on()
        sink.torque_off()
        self.assertFalse([call for call in robot.bus.calls if call[1:2] == ("Goal_Velocity",)])

    def test_torque_on_raises_when_the_goal_hold_does_not_take(self):
        """A hold write that silently fails must not enable torque: the servos
        would run to the stale RAM goal (raw 0 after a power cycle)."""
        sink, robot = self.make_sink()

        def deaf_write(data_name, values, normalize=True, num_retry=0):
            robot.bus.calls.append(("sync_write", data_name, normalize))  # reports ok, changes nothing

        robot.bus.sync_write = deaf_write
        with mock.patch.object(server.hand_teleop_robot_io, "release_bus_port"):
            with self.assertRaisesRegex(RuntimeError, "位置保持"):
                sink.torque_on()
        self.assertNotIn(("enable_torque",), robot.bus.calls)

    def test_torque_on_retries_the_goal_hold_once(self):
        sink, robot = self.make_sink()
        attempts = {"n": 0}
        real_write = robot.bus.sync_write

        def flaky_write(data_name, values, normalize=True, num_retry=0):
            robot.bus.calls.append(("sync_write", data_name, normalize))
            if data_name != "Goal_Position" or not isinstance(values, dict):
                return real_write(data_name, values, normalize=normalize, num_retry=num_retry)
            attempts["n"] += 1
            if attempts["n"] > 1:  # the first hold write is lost, the retry lands
                real_write(data_name, values, normalize=normalize, num_retry=num_retry)

        robot.bus.sync_write = flaky_write
        sink.torque_on()
        self.assertEqual(attempts["n"], 2)
        self.assertIn(("enable_torque",), robot.bus.calls)
        hand_calls = [call[0] for call in robot.hand.calls]
        self.assertEqual(hand_calls, ["read", "speed", "position", "torque"])
        hand_torque = [call for call in robot.hand.calls if call[0] == "torque"][0]
        self.assertEqual(hand_torque[2], (True,) * 8)
        self.assertTrue(robot._hand_torque_enabled)

    def test_torque_on_refuses_when_the_supply_sags(self):
        """Below the lab GUARD threshold the enable is refused with the measured
        values — a supply that only droops under load otherwise looks like a
        mysteriously silent bus right after torque on."""
        sink, robot = self.make_sink()
        robot.bus.voltage_register["shoulder_lift"] = 87  # 8.7 V
        with self.assertRaisesRegex(RuntimeError, "電圧"):
            sink.torque_on()
        self.assertNotIn(("enable_torque",), robot.bus.calls)

    def test_torque_on_raises_when_enable_did_not_take(self):
        sink, robot = self.make_sink()

        def silent_enable(motors=None, num_retry=0):
            robot.bus.calls.append(("enable_torque",))  # reports ok, changes nothing

        robot.bus.enable_torque = silent_enable
        with self.assertRaisesRegex(RuntimeError, "有効化されていない"):
            sink.torque_on()

    def test_torque_on_without_robot_raises(self):
        sink = server.ConsoleSink("/dev/null-arm", "/dev/null-hand", 2.0)
        with self.assertRaises(RuntimeError):
            sink.torque_on()

    def test_torque_off_retries_after_releasing_the_bus(self):
        """A silent bus ('no status packet') is recovered by release_bus_port +
        one retry — the same recovery as the send path."""
        sink, robot = self.make_sink()
        attempts = {"n": 0}
        real_disable = robot.bus.disable_torque

        def flaky_disable(motors=None, num_retry=0):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise ConnectionError("Failed to write 'Torque_Enable' ... There is no status packet!")
            real_disable(motors=motors, num_retry=num_retry)

        robot.bus.disable_torque = flaky_disable
        with mock.patch.object(server.hand_teleop_robot_io, "release_bus_port") as release:
            sink.torque_off()
        release.assert_called_once_with(robot.bus)
        self.assertEqual(attempts["n"], 2)
        self.assertIn(("disable_torque",), robot.bus.calls)
        self.assertFalse(robot._hand_torque_enabled)

    def test_torque_off_raises_when_torque_still_on(self):
        """The readback verification must not let a silent failure pass as an
        OFF: a servo that ignores the disable command raises."""
        sink, robot = self.make_sink()
        robot.bus.torque_register["wrist_flex"] = 1

        def deaf_disable(motors=None, num_retry=0):
            robot.bus.calls.append(("disable_torque",))  # the servo ignores the command

        robot.bus.disable_torque = deaf_disable
        with mock.patch.object(server.hand_teleop_robot_io, "release_bus_port"):
            with self.assertRaisesRegex(RuntimeError, "wrist_flex"):
                sink.torque_off()

    def test_torque_off_raises_when_hand_torque_still_on(self):
        sink, robot = self.make_sink()
        robot.hand.torque_flags = [0, 0, 0, 0, 0, 0, 1, 1]  # thumb pair stayed on
        with mock.patch.object(server.hand_teleop_robot_io, "release_bus_port"):
            with self.assertRaisesRegex(RuntimeError, r"hand.*\[7, 8\]"):
                sink.torque_off()

    def test_current_torque_reads_both_buses(self):
        sink, robot = self.make_sink()
        robot.bus.torque_register["wrist_flex"] = 1
        robot.hand.torque_flags = [1, 0, 0, 0, 0, 0, 0, 0]
        arm, hand = sink.current_torque()
        self.assertEqual(arm["wrist_flex"], 1)
        self.assertEqual(set(hand), set(range(1, 9)))
        self.assertEqual(hand[1], 1)
        self.assertEqual(hand[8], 0)

    def test_raw_targets_are_converted_with_the_calibration(self):
        """The raw-count input box: 20:20 UTC the browser converted with a range it did not have
        (raw_limits None) and sent the wrist to +100. The conversion now happens here."""
        sink, robot = self.make_sink()
        self.assertEqual(sink.calibration_ranges()["elbow_flex"], [0, 4095])
        converted = sink.raw_to_normalized({"elbow_flex": 2048, "wrist_roll": 4095})
        self.assertAlmostEqual(converted["elbow_flex"], 0.0244, places=3)  # (2048 - 0) / 4095 * 200 - 100
        self.assertEqual(converted["wrist_roll"], 100.0)
        robot.bus.calibration["wrist_flex"] = StubCal(894, 3200)
        self.assertEqual(sink.raw_to_normalized({"wrist_flex": 2047})["wrist_flex"], 0.0)  # the range centre
        self.assertAlmostEqual(sink.raw_to_normalized({"wrist_flex": 100})["wrist_flex"], -100.0)  # clamped

    def test_read_arm_settings_reads_every_register_raw_and_skips_unknown_ones(self):
        """GET /api/servo: what the position loop runs with. 18:18 UTC the elbow could not lift and
        nobody could say whether P was 16, a speed cap was stale or a limit was left over."""
        sink, robot = self.make_sink()
        robot.bus.velocity_register = {"elbow_flex": 93}
        robot.bus.p_gain_register = dict.fromkeys(ARM_RAW, 16)
        original = robot.bus.sync_read

        def sync_read(data_name, motors=None, normalize=True, num_retry=0):
            if data_name == "Torque_Limit":
                raise KeyError(data_name)  # a register this servo model does not have
            return original(data_name, motors, normalize, num_retry)

        robot.bus.sync_read = sync_read
        settings = sink.read_arm_settings()
        self.assertEqual(set(settings), set(ARM_JOINTS))
        self.assertEqual(settings["elbow_flex"]["Goal_Velocity"], 93)
        self.assertNotIn("Torque_Limit", settings["elbow_flex"])
        self.assertIn("P_Coefficient", settings["shoulder_lift"])
        self.assertNotIn("Torque_Enable", settings["shoulder_lift"])
        self.assertTrue(all(("sync_read", name, False) in robot.bus.calls for name in server.ConsoleSink.SERVO_SETTINGS if name != "Torque_Limit"))

    def test_current_current_converts_the_raw_registers(self):
        sink, robot = self.make_sink()
        robot.bus.current_register["shoulder_lift"] = 145  # 145 * 6.932 mA ≈ 1.0 A
        robot.bus.current_register["elbow_flex"] = -72  # signed; magnitude shown
        robot.hand.raw_currents = [0, 0, 29, 0, 0, 0, 0, 0]  # 29 * 6.932 mA ≈ 0.2 A
        arm, hand = sink.current_current()
        self.assertEqual(arm["shoulder_lift"], 1.0)
        self.assertEqual(arm["elbow_flex"], 0.5)  # |−72| * 0.006932 ≈ 0.5
        self.assertEqual(arm["shoulder_pan"], 0.0)
        self.assertEqual(hand["s3"], 0.2)
        self.assertEqual(set(hand), {f"s{i}" for i in range(1, 9)})

    def test_torque_on_refuses_a_joint_outside_the_calibration_range(self):
        """F-20261230-01: with the arm resting outside a shrunk range (the limp pose after a
        floor-limit apply) torque ON is refused before anything is enabled — how the servos treat
        goals beyond shrunk EEPROM limits was never verified, and the return from a limp pose is
        not a controlled motion. Nothing is retried either."""
        sink, robot = self.make_sink()
        robot.bus.calibration["shoulder_lift"] = StubCal(2348, 2881)  # the stub's present (2048) is below
        with mock.patch.object(server.hand_teleop_robot_io, "release_bus_port") as release:
            with self.assertRaises(server.TorqueRefused) as caught:
                sink.torque_on()
        release.assert_not_called()
        self.assertNotIn(("enable_torque",), robot.bus.calls)
        self.assertEqual(robot.hand.calls, [])
        self.assertIn("shoulder_lift 2048 (範囲 2348–2881)", str(caught.exception))
        self.assertIn("手で範囲の内側", str(caught.exception))

    def test_a_joint_just_beyond_its_range_is_brought_to_the_range_edge(self):
        """The limp arm: the hand hangs ~35 counts below wrist_flex's recorded range. Torque ON
        holds everything at its present pose except that joint, whose goal is the range edge (a few
        counts, upward) — instead of refusing every torque ON from the rest pose."""
        sink, robot = self.make_sink()
        robot.bus.calibration["wrist_flex"] = StubCal(2060, 3000)  # the stub's present (2048) is 12 below
        sink.torque_on()
        self.assertEqual(robot.bus.goal_register["wrist_flex"], 2060)  # the range edge
        self.assertEqual(robot.bus.goal_register["shoulder_lift"], 2048)  # everything else: held where it is
        self.assertEqual(sink.hold_joints, set())
        self.assertEqual(robot.bus.torque_register, dict.fromkeys(ARM_RAW, 1))

    def test_the_edge_tolerance_is_fifty_counts(self):
        sink, robot = self.make_sink()
        robot.bus.calibration["wrist_flex"] = StubCal(2048 + 50, 3000)
        sink.torque_on()  # 50 counts beyond: still brought in
        self.assertEqual(robot.bus.goal_register["wrist_flex"], 2098)
        robot.bus.torque_register = {}
        robot.bus.calibration["wrist_flex"] = StubCal(2048 + 51, 3000)
        with self.assertRaises(server.TorqueRefused):
            sink.torque_on()

    def test_torque_on_holds_joints_outside_the_calibration_range(self):
        """Only with allow_outside_range: a joint parked beyond its calibrated range (gravity
        stops there) cannot be commanded in normalized space — the first goal write would jump it
        to the range edge at full servo speed. It must be held instead."""
        sink, robot = self.make_sink()
        sink.allow_outside_range = True
        robot.bus.calibration["wrist_flex"] = StubCal(4000, 4090)  # the stub's present (2048) is far below
        sink.torque_on()
        self.assertEqual(sink.hold_joints, {"wrist_flex"})

    def test_send_arm_skips_held_joints_without_a_target(self):
        sink, robot = self.make_sink()
        sink.hold_joints = {"wrist_flex"}
        targets = {name: 1.0 for name in ARM_JOINTS}
        targets["wrist_flex"] = None
        sent = sink.send_arm(targets)
        self.assertNotIn("wrist_flex", sent)
        self.assertEqual(set(sent), set(ARM_JOINTS) - {"wrist_flex", "wrist_roll"})  # the roll goes out in raw counts

    def test_send_arm_paces_a_held_joint_back_in_raw_counts(self):
        """The held joint approaches its target in raw space, APPROACH_STEP per tick, and the
        normalized path takes over only once it is inside the range."""
        sink, robot = self.make_sink()
        sink.hold_joints = {"wrist_flex"}
        robot.bus.calibration["wrist_flex"] = StubCal(725, 3131)
        robot.bus.goal_register["wrist_flex"] = 3880  # where the anti-jump hold left it

        def raw_present(data_name, motor, normalize=True, num_retry=0):
            robot.bus.calls.append(("read", data_name, motor, normalize))
            return robot.bus.goal_register.get(motor, 0)  # read what the servo was last told

        robot.bus.read = raw_present
        targets = {name: 0.0 for name in ARM_JOINTS}
        targets["wrist_flex"] = 100.0  # normalized +100 -> raw 3131, 749 counts away
        sent = sink.send_arm(targets)
        self.assertNotIn("wrist_flex", sent)  # still approaching
        self.assertEqual(sink.hold_joints, {"wrist_flex"})
        self.assertEqual(robot.bus.goal_register["wrist_flex"], 3880 - server.ConsoleSink.APPROACH_STEP)
        self.assertLessEqual(server.ConsoleSink.APPROACH_STEP, 10)  # ~16 deg/s at 30 Hz, not a whip (F-20261230-01)
        # once close enough, the hold clears and the normalized send includes the joint
        robot.bus.goal_register["wrist_flex"] = 3135
        sent = sink.send_arm(targets)
        self.assertNotIn("wrist_flex", sink.hold_joints)
        self.assertIn("wrist_flex", sent)

    def test_the_roll_is_written_in_raw_counts_across_the_wrap(self):
        """The normalized write clamps to the range edges; the roll's goal may lie across 0/4095."""
        sink, robot = self.make_sink()
        sent = sink.send_arm({"shoulder_pan": 1.0, "wrist_roll": 100.5})  # +100.5 == raw 6
        self.assertEqual(set(sent), {"shoulder_pan"})
        writes = [call for call in robot.bus.calls if call[:2] == ("write", "Goal_Position")]
        self.assertEqual(writes, [("write", "Goal_Position", "wrist_roll", False)])
        self.assertEqual(robot.bus.goal_register["wrist_roll"], 9)  # (200.5/200)*4095 = 4105 -> 9
        sink.send_arm({"wrist_roll": -100.5})
        self.assertEqual(robot.bus.goal_register["wrist_roll"], 4086)  # -10.2 -> 4086

    def test_send_arm_waits_for_the_bus_lock(self):
        """The control thread and the /api/state poll share one lock: a send
        started while another thread holds the lock waits, never interleaves."""
        sink, _robot = self.make_sink()
        acquired, release = threading.Event(), threading.Event()

        def hold():
            with sink.bus_lock:
                acquired.set()
                release.wait(2.0)

        holder = threading.Thread(target=hold, daemon=True)
        holder.start()
        self.assertTrue(acquired.wait(2.0))

        done = []

        def send():
            done.append(sink.send_arm({name: 1.0 for name in ARM_JOINTS}))

        sender = threading.Thread(target=send, daemon=True)
        sender.start()
        time.sleep(0.05)
        self.assertEqual(done, [])  # still waiting for the lock
        release.set()
        sender.join(2.0)
        self.assertEqual(len(done), 1)
        self.assertEqual(set(done[0]), set(ARM_JOINTS) - {"wrist_roll"})  # the roll is written in raw counts


class ConsoleSinkReleasedHand(unittest.TestCase):
    """--release-hand: the hand bus belongs to a recording tool (T-01); only the arm keeps ticking."""

    def make_sink(self):
        sink = server.ConsoleSink("/dev/null-arm", "/dev/null-hand", 2.0)
        sink.robot = StubRobot()
        return sink, sink.robot

    def test_release_hand_stubs_and_closes_the_controller(self):
        sink, robot = self.make_sink()
        real_hand = RecordingHand()
        robot.hand = real_hand
        sink.release_hand()
        self.assertTrue(sink.hand_released)
        self.assertTrue(real_hand.closed)
        self.assertIsInstance(sink.robot.hand, server._ReleasedHand)
        self.assertFalse(sink.robot._hand_torque_enabled)
        self.assertRaises(RuntimeError, sink.release_hand)  # a second release has nothing left to close

    def test_released_hand_refuses_every_access(self):
        stub = server._ReleasedHand()
        with self.assertRaises(RuntimeError):
            stub.sync_write_torque_enable(list(range(1, 9)), [False] * 8)
        with self.assertRaises(RuntimeError):
            stub.sync_read_present_position(list(range(1, 9)))
        with self.assertRaises(RuntimeError):
            stub.close()

    def test_torque_on_with_a_released_hand_enables_only_the_arm(self):
        sink, robot = self.make_sink()
        real_hand = robot.hand
        sink.release_hand()
        sink.torque_on()
        self.assertEqual(robot.bus.torque_register, dict.fromkeys(ARM_RAW, 1))
        self.assertEqual(real_hand.calls, [])  # the stub stands in front; nothing reached the real controller
        self.assertFalse(robot._hand_torque_enabled)

    def test_torque_off_with_a_released_hand_leaves_the_hand_bus_alone(self):
        sink, robot = self.make_sink()
        real_hand = robot.hand
        sink.torque_on()
        sink.release_hand()
        after_release = len(real_hand.calls)
        sink.torque_off()
        self.assertEqual(robot.bus.torque_register, {})
        self.assertEqual(real_hand.calls[after_release:], [])  # no write reached the released bus

    def test_send_fingers_with_a_released_hand_sends_nothing(self):
        sink, robot = self.make_sink()
        real_hand = robot.hand
        sink.release_hand()
        curls = {name: 0.5 for name in server.FINGERS}
        self.assertEqual(sink.send_fingers(curls), curls)
        self.assertEqual(real_hand.calls, [])

    def test_current_current_with_a_released_hand_has_an_empty_hand_part(self):
        sink, robot = self.make_sink()
        robot.bus.current_register = dict.fromkeys(ARM_RAW, 100)
        sink.release_hand()
        arm_a, hand_a = sink.current_current()
        self.assertEqual(hand_a, {})
        self.assertTrue(arm_a)

    def test_disconnect_with_a_released_hand_closes_only_the_arm_port(self):
        sink, robot = self.make_sink()
        real_hand = robot.hand
        sink.release_hand()
        robot.bus.port_handler = PortHandlerStub()
        sink.disconnect()
        self.assertEqual(robot.bus.port_handler.ports_closed, 1)
        self.assertIsNone(sink.robot)
        self.assertEqual(real_hand.calls, [])  # the fork's disconnect never ran (it would reach the hand)

    def test_disconnect_without_a_release_behaves_as_before(self):
        sink, robot = self.make_sink()
        sink.robot.bus.port_handler = PortHandlerStub()
        sink.disconnect()
        self.assertIsNone(sink.robot)

    def test_console_state_refuses_finger_commands_while_released(self):
        sink, _ = self.make_sink()
        sink.release_hand()
        console = server.ConsoleState(sink, server.Limits(ARM_JOINTS), "none")
        console.connected = True
        with self.assertRaises(ValueError):
            console.set_action(fingers={"index": 0.5})
        console.set_action(arm={"shoulder_pan": 5.0})  # the arm keeps working
        self.assertEqual(console.wanted["shoulder_pan"], 5.0)


class PortHandlerStub:
    """The Feetech port handler surface the sink's disconnect path touches."""

    def __init__(self):
        self.is_using = False
        self.is_open = False
        self.ports_closed = 0

    def closePort(self):
        self.ports_closed += 1
        return True


class RecordingHand(StubHand):
    """StubHand + a recorded close(), like a real controller's."""

    def __init__(self):
        super().__init__()
        self.closed = False

    def close(self):
        self.closed = True


if __name__ == "__main__":
    unittest.main()
