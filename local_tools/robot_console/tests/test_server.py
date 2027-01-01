"""The console HTTP API against a NullSink (dry run, no hardware, no camera).

Follows the hand_teleop test_pipeline.py approach: the real aiohttp app, driven
through aiohttp's test client.
"""

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROBOT_CONSOLE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAND_TELEOP_DIR = os.path.join(os.path.dirname(ROBOT_CONSOLE_DIR), "hand_teleop")
sys.path.insert(0, ROBOT_CONSOLE_DIR)
sys.path.insert(0, HAND_TELEOP_DIR)

from aiohttp.test_utils import AioHTTPTestCase  # noqa: E402

import robot_io as hand_teleop_robot_io  # noqa: E402
from limits import Limits  # noqa: E402
from mapping import ARM_JOINTS, FINGERS  # noqa: E402
import server  # noqa: E402
from floor_guard import FloorGuard  # noqa: E402


class ConsoleAppBase(AioHTTPTestCase):
    """App + console fixture only — no test methods here, so the subclasses
    below don't re-run each other's tests. The tick log goes to a temporary
    directory: a torque-ON test must not leave console_ticks_*.csv in local_tools/logs."""

    def make_console(self):
        """Overridden per test class; default is a connected dry run."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        limits = Limits(ARM_JOINTS, path=Path(tmp.name) / "joint_limits.json")
        console = server.ConsoleState(hand_teleop_robot_io.NullSink(max_step=2.0), limits, "none")
        console.connected = True
        return console

    async def get_application(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patcher = mock.patch.object(server, "LOG_DIR", Path(tmp.name))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.console = self.make_console()
        return server.create_app(self.console, camera=None)


class ConsoleApiTestCase(ConsoleAppBase):

    async def test_p_gain_change_reaches_the_sink_and_is_validated(self):
        resp = await self.client.post("/api/servo", json={"p_gain": {"elbow_flex": 32, "shoulder_lift": 32}})
        self.assertEqual(resp.status, 200)
        self.assertEqual((await resp.json())["servo_p_gain"], {"elbow_flex": 32, "shoulder_lift": 32})
        applied = []
        self.console.sink.set_servo_p_gain = applied.append
        resp = await self.client.post("/api/servo", json={"p_gain": {"wrist_roll": 24}})
        self.assertEqual(resp.status, 200)
        self.assertEqual(applied, [{"wrist_roll": 24}])
        resp = await self.client.post("/api/servo", json={"p_gain": None})
        self.assertEqual((await resp.json())["servo_p_gain"], None)
        for bad in ({"elbow": 32}, {"elbow_flex": 0}, {"elbow_flex": "32"}, {"elbow_flex": 3.5}, {}):
            resp = await self.client.post("/api/servo", json={"p_gain": bad})
            self.assertEqual(resp.status, 400, bad)

    async def test_action_accepts_raw_counts(self):
        """「この raw へ移動」 posts arm_raw; the server converts it (dry run: full-turn mapping)."""
        resp = await self.client.post("/api/action", json={"arm_raw": {"elbow_flex": 3072}})
        self.assertEqual(resp.status, 200)
        self.assertAlmostEqual((await resp.json())["arm"]["elbow_flex"], 50.0)
        resp = await self.client.post("/api/action", json={"arm_raw": {"elbow": 3072}})
        self.assertEqual(resp.status, 400)
        resp = await self.client.post("/api/action", json={"arm_raw": {"elbow_flex": "abc"}})
        self.assertEqual(resp.status, 400)

    async def test_servo_settings_come_from_the_sink(self):
        resp = await self.client.get("/api/servo")
        self.assertEqual(resp.status, 200)
        self.assertEqual((await resp.json())["servo"], {})  # a sink without registers
        self.console.sink.read_arm_settings = lambda: {"elbow_flex": {"P_Coefficient": 16, "Goal_Velocity": 0}}
        resp = await self.client.get("/api/servo")
        self.assertEqual((await resp.json())["servo"], {"elbow_flex": {"P_Coefficient": 16, "Goal_Velocity": 0}})

    async def test_state_fields(self):
        resp = await self.client.get("/api/state")
        self.assertEqual(resp.status, 200)
        snap = await resp.json()
        self.assertEqual(snap["robot"], "none")
        self.assertTrue(snap["connected"])
        self.assertFalse(snap["torque"])
        self.assertFalse(snap["estop"])
        self.assertFalse(snap["camera"])  # camera=None in this test app
        self.assertIsNone(snap["error"])
        self.assertIsNone(snap["voltages"])  # NullSink has no voltage read
        self.assertIsNone(snap["currents"])  # or current read
        self.assertFalse(snap["torque_mismatch"])
        self.assertEqual(set(snap["joints"]), set(ARM_JOINTS))
        self.assertEqual(set(snap["fingers"]), set(FINGERS))
        for joint in snap["joints"].values():
            self.assertIn("present", joint)
            self.assertIn("raw", joint)
            self.assertIn("limits", joint)

    async def test_index_served(self):
        resp = await self.client.get("/")
        self.assertEqual(resp.status, 200)
        body = await resp.text()
        self.assertIn("SO-102 + AmazingHand console", body)
        self.assertIn("/static/app.js", body)

    async def test_action_is_clamped_by_limits(self):
        self.console.limits.update("elbow_flex", low=-20.0, high=20.0)
        resp = await self.client.post("/api/action", json={"arm": {"elbow_flex": 50.0}})
        self.assertEqual(resp.status, 200)
        data = await resp.json()
        self.assertEqual(data["arm"]["elbow_flex"], 20.0)

    async def test_action_rejects_unknown_joint(self):
        resp = await self.client.post("/api/action", json={"arm": {"gripper": 1.0}})
        self.assertEqual(resp.status, 400)

    async def test_finger_curl_is_bounded(self):
        resp = await self.client.post("/api/action", json={"fingers": {"index": 1.7}})
        self.assertEqual(resp.status, 200)
        self.assertEqual((await resp.json())["fingers"]["index"], 1.0)

    async def test_limits_post_and_get(self):
        resp = await self.client.post(
            "/api/limits", json={"limits": {"wrist_roll": {"min": -30.0, "max": 30.0}}}
        )
        self.assertEqual(resp.status, 200)
        data = await resp.json()
        stored = data["limits"]["wrist_roll"]
        self.assertEqual((stored["min"], stored["max"]), (-30.0, 30.0))
        resp = await self.client.get("/api/limits")
        self.assertEqual((await resp.json())["limits"]["wrist_roll"]["max"], 30.0)

    async def test_limits_post_rejects_inverted_range(self):
        resp = await self.client.post(
            "/api/limits", json={"limits": {"wrist_roll": {"min": 30.0, "max": -30.0}}}
        )
        self.assertEqual(resp.status, 400)

    async def test_capture_records_present_position(self):
        resp = await self.client.post(
            "/api/limits/capture", json={"joint": "shoulder_pan", "endpoint": "max"}
        )
        self.assertEqual(resp.status, 200)
        data = await resp.json()
        # the NullSink sits at 0.0, so "max" is captured there
        self.assertEqual(data["limits"]["shoulder_pan"]["max"], 0.0)

    async def test_capture_requires_torque_off(self):
        self.console.torque = True
        resp = await self.client.post(
            "/api/limits/capture", json={"joint": "shoulder_pan", "endpoint": "max"}
        )
        self.assertEqual(resp.status, 409)
        self.assertIn("トルク", (await resp.json())["error"])

    async def test_capture_unknown_joint_is_400(self):
        resp = await self.client.post(
            "/api/limits/capture", json={"joint": "gripper", "endpoint": "max"}
        )
        self.assertEqual(resp.status, 400)

    async def test_estop_blocks_torque_until_cleared(self):
        resp = await self.client.post("/api/torque", json={"on": True})
        self.assertEqual(resp.status, 200)
        self.assertTrue(self.console.torque)

        resp = await self.client.post("/api/estop")
        self.assertEqual(resp.status, 200)
        snap = await (await self.client.get("/api/state")).json()
        self.assertTrue(snap["estop"])
        self.assertFalse(snap["torque"])

        resp = await self.client.post("/api/torque", json={"on": True})
        self.assertEqual(resp.status, 409)

        resp = await self.client.post("/api/estop/clear")
        self.assertEqual(resp.status, 200)
        # two-step resume: after the clear the torque is still OFF
        snap = await (await self.client.get("/api/state")).json()
        self.assertFalse(snap["estop"])
        self.assertFalse(snap["torque"])
        resp = await self.client.post("/api/torque", json={"on": True})
        self.assertEqual(resp.status, 200)

    async def test_torque_requires_connection(self):
        self.console.connected = False
        resp = await self.client.post("/api/torque", json={"on": True})
        self.assertEqual(resp.status, 409)

    async def test_state_includes_voltages_when_the_sink_reports_them(self):
        self.console.sink = FakeSink([0.0])
        snap = await (await self.client.get("/api/state")).json()
        self.assertEqual(snap["voltages"], {joint: 12.0 for joint in ARM_JOINTS})

    async def test_state_currents_are_a_named_pair(self):
        """{arm: {...}, hand: {...}} — not a bare JSON array: the UI reads
        .arm/.hand, and a tuple used to serialize as an array and crash it."""
        self.console.sink = FakeSink([0.0])
        snap = await (await self.client.get("/api/state")).json()
        self.assertEqual(
            snap["currents"],
            {"arm": {joint: 0.5 for joint in ARM_JOINTS}, "hand": {f"s{i}": 0.1 for i in range(1, 9)}},
        )

    async def test_state_reports_torque_mismatch(self):
        """The console flag says OFF while a servo register still reports ON:
        the snapshot must flag it so the UI can warn."""
        self.console.sink = FakeSink([0.0])
        self.console.sink.arm_torque_flags = {"shoulder_pan": 1}
        snap = await (await self.client.get("/api/state")).json()
        self.assertFalse(snap["torque"])
        self.assertTrue(snap["torque_mismatch"])
        self.assertEqual(snap["torque_actual"][0]["shoulder_pan"], 1)

        self.console.sink.arm_torque_flags = {}
        snap = await (await self.client.get("/api/state")).json()
        self.assertFalse(snap["torque_mismatch"])

    async def test_torque_on_failure_is_a_409_with_guidance(self):
        self.console.sink = DeadBusSink()
        resp = await self.client.post("/api/torque", json={"on": True})
        self.assertEqual(resp.status, 409)
        self.assertIn("トルク ON に失敗", (await resp.json())["error"])

    async def test_send_failures_never_cut_the_torque(self):
        """2026-12-30 23:58 UTC: a console bug failed every send for 2 s, the torque was cut at the
        grace ticks and the raised arm fell onto the floor. The servos hold their last goal, so a
        dead send path keeps the torque and asks for a hand under the arm instead."""
        self.console.sink = FakeSink([0.0], fail_send=True, fail_torque_off=True)
        self.console.SEND_OUTAGE_TICKS = 2
        self.console.SEND_FAIL_GRACE_TICKS = 3
        await self.client.post("/api/torque", json={"on": True})
        for _ in range(3):
            self.console.tick()
        snap = await (await self.client.get("/api/state")).json()
        self.assertTrue(snap["torque"])  # never cut by a failed send
        self.assertIsNone(self.console.wanted)  # frozen after 2: nothing moves by itself
        self.assertIn("手で支えてから", snap["error"])  # the arm is still up: said from the first freeze
        self.assertEqual(self.console._send_fail_streak, 2)  # a read does not end a send streak
        self.console.wanted = {joint: 0.0 for joint in ARM_JOINTS}  # the user tries again
        self.console.tick()
        snap = await (await self.client.get("/api/state")).json()
        self.assertTrue(snap["torque"])  # past the grace count: still never
        self.assertIn("3 回連続で失敗", snap["error"])
        self.assertIn("トルクは切っていません", snap["error"])
        self.assertIn("手で支えてから", snap["error"])
        self.assertNotIn("緊急トルクOFF", snap["error"])  # torque_off was never attempted
        for _ in range(10):
            self.console.tick()
        self.assertTrue(self.console.torque)
        self.console.sink.fail_send = False  # a send goes through: only now the streak ends
        self.console.wanted = {joint: 0.0 for joint in ARM_JOINTS}
        self.console.tick()
        self.assertEqual(self.console._send_fail_streak, 0)

    async def test_one_corrupted_packet_does_not_drop_the_arm(self):
        """F-20261230-01: a single failed send used to cut the torque at once, which dropped a
        raised arm over a glitch. The servos hold their last goal, so the tick is retried."""
        self.console.sink = FakeSink([0.0], fail_send=True)
        self.console.SEND_FAIL_GRACE_TICKS = 3
        await self.client.post("/api/torque", json={"on": True})
        self.console.tick()
        self.console.tick()
        snap = await (await self.client.get("/api/state")).json()
        self.assertTrue(snap["torque"])
        self.assertEqual(snap["send_fail_streak"], 2)
        self.assertIn("再試行中", snap["error"])
        self.console.sink.fail_send = False  # the bus is back
        self.console.tick()
        snap = await (await self.client.get("/api/state")).json()
        self.assertTrue(snap["torque"])
        self.assertEqual(snap["send_fail_streak"], 0)
        self.assertIsNone(snap["error"])

    async def test_every_tick_is_logged_while_the_torque_is_on(self):
        """The CSV that lets an incident be reconstructed: present raw counts and the goals,
        one line per tick, closed when the torque goes off."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with mock.patch.object(server, "LOG_DIR", Path(tmp.name)):
            await self.client.post("/api/torque", json={"on": True})
            self.console.tick()
            self.console.tick()
            await self.client.post("/api/torque", json={"on": False})
        paths = list(Path(tmp.name).glob("console_ticks_*.csv"))
        self.assertEqual(len(paths), 1)
        lines = paths[0].read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 3)  # header + two ticks
        self.assertEqual(lines[0].split(",")[:3], ["t", "shoulder_pan_present", "shoulder_pan_goal"])
        self.assertFalse(self.console._tick_log)  # closed with the torque

    async def test_voltage_guard_drops_torque_when_the_supply_stays_down(self):
        self.console.sink = FakeSink([0.0])
        self.console.volt_guard_s = 0.0
        self.console.volt_cut_s = 0.0
        self.console.volt_check_period = 0.0
        await self.client.post("/api/torque", json={"on": True})
        self.console.sink.voltage = 9.0  # the adapter collapses under load
        self.console.tick()
        snap = await (await self.client.get("/api/state")).json()
        self.assertFalse(snap["torque"])
        self.assertIn("電圧低下を検出", snap["error"])
        self.assertIn("トルクを切りました", snap["error"])
        self.assertIn("9.0V", snap["error"])

    async def test_voltage_sag_freezes_the_arm_before_cutting_the_torque(self):
        """A sag caused by the motion usually goes away once it stops: hold first (nothing new is
        sent, the servos keep their last goal), cut only if the voltage stays down."""
        self.console.sink = FakeSink([0.0])
        self.console.volt_guard_s = 0.0
        self.console.volt_cut_s = 10.0
        self.console.volt_check_period = 0.0
        await self.client.post("/api/torque", json={"on": True})
        self.console.tick()
        self.assertIsNotNone(self.console.last_sent)
        self.console.sink.voltage = 9.5
        self.console.tick()
        self.assertIsNone(self.console.targets)  # frozen: the arm holds where it is
        self.assertTrue(self.console.torque)
        snap = await (await self.client.get("/api/state")).json()
        self.assertIn("その場で保持しています", snap["error"])
        self.console.sink.voltage = 12.0  # the sag was the motion's own doing
        self.console.tick()
        snap = await (await self.client.get("/api/state")).json()
        self.assertTrue(snap["torque"])
        self.assertIn("電圧が回復", snap["error"])
        resp = await self.client.post("/api/action", json={"arm": {"shoulder_pan": 5.0}})  # resumes from the present pose
        self.assertEqual(resp.status, 200)
        self.assertIsNotNone(self.console.wanted)
        self.assertIsNone(self.console.targets)  # nothing sent again until the next tick

    async def test_speed_is_shown_and_can_be_changed(self):
        """The goal ramp pace from the browser: 0.5 (about 16 deg/s on the shoulder) before a
        first torque ON, faster once the arm is trusted."""
        snap = await (await self.client.get("/api/state")).json()
        self.assertEqual(snap["speed"], 0.5)
        self.assertEqual(snap["speed_range"], [0.1, 8.0])
        # the readout is count-based (REF_COUNTS_PER_UNIT), so it is there without a calibration too
        self.assertAlmostEqual(snap["speed_deg_s"]["shoulder_lift"], 0.5 * 12.5 * 360 / 4096 * 30, places=6)
        resp = await self.client.post("/api/speed", json={"speed": 1.0})
        self.assertEqual(resp.status, 200)
        self.assertEqual((await resp.json())["speed"], 1.0)
        self.assertEqual((await (await self.client.get("/api/speed")).json())["speed"], 1.0)
        resp = await self.client.post("/api/speed", json={"speed": 50})
        self.assertEqual(resp.status, 400)
        resp = await self.client.post("/api/speed", json={"speed": "slow"})
        self.assertEqual(resp.status, 400)
        self.assertEqual(self.console.speed, 1.0)

    async def test_state_without_kinematics_says_so(self):
        home = Path(tempfile.mkdtemp()) / "home_pose.json"  # whatever the repo's own home file holds
        patcher = mock.patch.object(server, "HOME_POSE_PATH", home)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.console._ruler_cache = None
        snap = await (await self.client.get("/api/state")).json()
        self.assertIsNone(snap["fk"])
        self.assertIsNone(snap["fk_error"])
        self.assertIsNone(snap["home_measured"])

    async def test_voltage_guard_ignores_a_healthy_supply(self):
        self.console.sink = FakeSink([0.0])
        self.console.volt_check_period = 0.0
        await self.client.post("/api/torque", json={"on": True})
        self.console.tick()
        self.console.tick()
        snap = await (await self.client.get("/api/state")).json()
        self.assertTrue(snap["torque"])
        self.assertIsNone(snap["error"])

    async def test_tick_sends_only_when_torque_is_on(self):
        await self.client.post("/api/action", json={"arm": {"shoulder_pan": 10.0}})
        self.console.tick()
        self.assertIsNone(self.console.last_sent)  # torque off: no send

        await self.client.post("/api/torque", json={"on": True})
        self.console.tick()
        self.assertIsNotNone(self.console.last_sent)
        self.assertIn("shoulder_pan", self.console.last_sent["arm"])

        await self.client.post("/api/estop")
        self.console.tick()
        snap = await (await self.client.get("/api/state")).json()
        self.assertFalse(snap["torque"])  # send failure path or estop cut it


class FakeSink:
    """A stand-in whose present positions step through a script — lets the
    record/capture flows see a joint that actually moves."""

    def __init__(self, positions, fail_send=False, fail_torque_off=False):
        self.positions = list(positions)
        self.index = 0
        self.temperatures = {joint: 40 for joint in ARM_JOINTS}
        self.speed_caps = []  # what set_servo_speed_cap was given
        self.fail_send = fail_send
        self.fail_read = False  # a dead bus fails the reads too
        self.fail_torque_off = fail_torque_off
        self.voltage = 12.0
        self.arm_torque_flags = {}
        self.hand_torque_flags = {}
        self.hold_joints = set()  # joints parked outside the calibration range (set at torque on)

    def connect(self):
        pass

    def disconnect(self):
        pass

    def current_joints(self):
        if self.fail_read:
            raise ConnectionError("There is no status packet!")
        value = self.positions[min(self.index, len(self.positions) - 1)]
        self.index += 1
        return {joint: value for joint in ARM_JOINTS}

    def send_arm(self, targets):
        if self.fail_send:
            raise ConnectionError("no status packet")
        return dict(targets)

    def send_fingers(self, curls):
        return dict(curls)

    def torque_off(self):
        if self.fail_torque_off:
            raise ConnectionError("no status packet")
        self.hold_joints = set()

    def torque_on(self):
        self.hold_joints = set(getattr(self, "hold_when_on", ()) or ())

    def current_temperature(self):
        return dict(self.temperatures)

    def set_servo_speed_cap(self, value):
        self.speed_caps.append(value)

    def current_voltage(self):
        return {joint: self.voltage for joint in ARM_JOINTS}

    def current_current(self):
        return {joint: 0.5 for joint in ARM_JOINTS}, {f"s{i}": 0.1 for i in range(1, 9)}

    def current_torque(self):
        return (
            {joint: self.arm_torque_flags.get(joint, 0) for joint in ARM_JOINTS},
            {i: self.hand_torque_flags.get(i, 0) for i in range(1, 9)},
        )


class BoxedSink(FakeSink):
    """A sink whose calibrated ranges are the 2026-12-30 23:21 floor box: 200 units span only
    419 counts on the elbow and 794 on the lift (2500 before any box)."""

    RANGES = {
        "shoulder_pan": (36, 4058),
        "shoulder_lift": (2503, 3297),
        "elbow_flex": (1481, 1900),
        "wrist_flex": (894, 1937),
        "wrist_roll": (0, 4095),
    }

    def __init__(self, positions):
        super().__init__(positions)
        self.robot = SimpleNamespace(config=SimpleNamespace(max_relative_target=4.0))

    def degrees_per_unit(self):
        return {joint: (hi - lo) / 200.0 * 360.0 / 4096.0 for joint, (lo, hi) in self.RANGES.items()}


class RawRollSink(FakeSink):
    """Present positions in raw counts with a 0..4095 roll calibration, like the real sink
    (`current_present`, `calibration_ranges`, `raw_to_normalized`). With `follow` the roll acts
    like the servo measured on 2026-12-31: it takes the straight difference goal - present, so a
    goal folded across the wrap sends it the long way round at full speed."""

    def __init__(self, raw_roll, follow=False):
        super().__init__([0.0])
        self.raw = {joint: 2000 for joint in ARM_JOINTS}
        self.raw["wrist_roll"] = raw_roll
        self.follow = follow

    def _norm(self, raw):
        return raw / 4095.0 * 200.0 - 100.0

    def current_joints(self):
        return {joint: self._norm(value) for joint, value in self.raw.items()}

    def current_present(self):
        return self.current_joints(), dict(self.raw)

    def calibration_ranges(self):
        return {joint: [0, 4095] for joint in ARM_JOINTS}

    def raw_to_normalized(self, raw_counts):
        return {joint: self._norm(value) for joint, value in raw_counts.items()}

    def send_arm(self, targets):
        goal = targets.get("wrist_roll")
        if self.follow and goal is not None:
            raw_goal = int(round((goal + 100.0) / 200.0 * 4095)) % 4096
            here = self.raw["wrist_roll"]
            if abs(raw_goal - here) <= 2048:
                self.raw["wrist_roll"] += max(-6, min(6, raw_goal - here))  # follows a same-side goal
            else:
                self.raw["wrist_roll"] = (here + 300) % 4096  # across the wrap: a lap, fast
        return dict(targets)


class GuardSink(RawRollSink):
    """A real-looking sink for the floor guard: `robot.bus.calibration` with the servos' full
    ranges and a present pose in raw counts."""

    RANGES = {"shoulder_pan": (36, 4058), "shoulder_lift": (797, 3297), "elbow_flex": (754, 3339), "wrist_flex": (894, 3200), "wrist_roll": (0, 4095)}

    def __init__(self, raw):
        super().__init__(raw.get("wrist_roll", 82), follow=False)
        self.raw = {joint: int(raw.get(joint, 2000)) for joint in ARM_JOINTS}
        self.robot = SimpleNamespace(
            bus=SimpleNamespace(calibration={j: SimpleNamespace(range_min=lo, range_max=hi) for j, (lo, hi) in self.RANGES.items()})
        )

    def current_joints(self):
        return {joint: (self.raw[joint] - lo) / (hi - lo) * 200.0 - 100.0 for joint, (lo, hi) in self.RANGES.items()}

    def raw_to_normalized(self, raw_counts):
        return {joint: (value - self.RANGES[joint][0]) / (self.RANGES[joint][1] - self.RANGES[joint][0]) * 200.0 - 100.0 for joint, value in raw_counts.items()}


class StubFk:
    """Clearance from the elbow alone: 8 cm at or above 1500 counts, 3 cm below."""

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


class HomeSink(FakeSink):
    """A sink with the home-pose conversions: raw counts <-> normalized, like the
    calibration-based ConsoleSink.home_pose_normalized (full-turn mapping here)."""

    def home_pose_normalized(self, raw_counts):
        return {joint: float(raw) / 4096.0 * 200.0 - 100.0 for joint, raw in raw_counts.items()}

    def current_present(self):
        value = self.positions[min(self.index, len(self.positions) - 1)]
        norm = {joint: value for joint in ARM_JOINTS}
        raw = {joint: (value + 100.0) / 200.0 * 4096.0 for joint in ARM_JOINTS}
        return norm, raw


class DeadBusSink:
    """Every read fails, like a bus whose servos stopped answering."""

    def connect(self):
        pass

    def disconnect(self):
        pass

    def current_joints(self):
        raise ConnectionError("Failed to read ... There is no status packet!")


class RecordRangeTestCase(ConsoleAppBase):
    """The 範囲記録 flow: start, move by hand (tick samples), stop → limits."""

    def make_console(self):
        console = super().make_console()
        console.sink = FakeSink([10.0, 25.0, -30.0])
        return console

    async def test_record_flow_commits_the_observed_extremes(self):
        resp = await self.client.post("/api/limits/record", json={"joint": "shoulder_pan", "action": "start"})
        self.assertEqual(resp.status, 200)
        for _ in range(3):
            self.console.tick()  # FakeSink steps 10.0, 25.0, -30.0
        snap = await (await self.client.get("/api/state")).json()
        self.assertEqual(snap["recording"]["joint"], "shoulder_pan")
        self.assertAlmostEqual(snap["recording"]["min"], -30.0)
        self.assertAlmostEqual(snap["recording"]["max"], 25.0)

        resp = await self.client.post("/api/limits/record", json={"joint": "shoulder_pan", "action": "stop"})
        self.assertEqual(resp.status, 200)
        data = await resp.json()
        self.assertAlmostEqual(data["limits"]["shoulder_pan"]["min"], -30.0)
        self.assertAlmostEqual(data["limits"]["shoulder_pan"]["max"], 25.0)
        snap = await (await self.client.get("/api/state")).json()
        self.assertIsNone(snap["recording"])

    async def test_record_requires_torque_off(self):
        self.console.torque = True
        resp = await self.client.post("/api/limits/record", json={"joint": "shoulder_pan", "action": "start"})
        self.assertEqual(resp.status, 409)

    async def test_only_one_joint_records_at_a_time(self):
        await self.client.post("/api/limits/record", json={"joint": "shoulder_pan", "action": "start"})
        resp = await self.client.post("/api/limits/record", json={"joint": "wrist_roll", "action": "start"})
        self.assertEqual(resp.status, 409)
        resp = await self.client.post("/api/limits/record", json={"joint": "wrist_roll", "action": "stop"})
        self.assertEqual(resp.status, 409)

    async def test_record_of_a_still_joint_is_400(self):
        self.console.sink = FakeSink([5.0])  # never moves
        await self.client.post("/api/limits/record", json={"joint": "shoulder_pan", "action": "start"})
        self.console.tick()
        resp = await self.client.post("/api/limits/record", json={"joint": "shoulder_pan", "action": "stop"})
        self.assertEqual(resp.status, 400)

    async def test_capture_reports_a_swap(self):
        self.console.sink = FakeSink([-18.24, -38.85])
        resp = await self.client.post("/api/limits/capture", json={"joint": "wrist_roll", "endpoint": "min"})
        self.assertEqual(resp.status, 200)
        resp = await self.client.post("/api/limits/capture", json={"joint": "wrist_roll", "endpoint": "max"})
        data = await resp.json()
        self.assertTrue(data["swapped"])
        self.assertEqual(data["chosen"], "min")
        self.assertAlmostEqual(data["limits"]["wrist_roll"]["min"], -38.85)


class HomePoseTestCase(ConsoleAppBase):
    """The home pose flow: save the present pose, glide there, auto-home at torque ON."""

    def make_console(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home_path = Path(tmp.name) / "home_pose.json"
        patcher = mock.patch.object(server, "HOME_POSE_PATH", self.home_path)
        patcher.start()
        self.addCleanup(patcher.stop)
        limits = Limits(ARM_JOINTS, path=Path(tmp.name) / "joint_limits.json")
        console = server.ConsoleState(HomeSink([10.0]), limits, "none")
        console.connected = True
        return console

    async def _save_home(self):
        resp = await self.client.post("/api/home", json={"action": "save"})
        self.assertEqual(resp.status, 200)
        return await resp.json()

    async def test_save_records_the_present_pose(self):
        data = await self._save_home()
        self.assertTrue(self.home_path.is_file())
        raw = (10.0 + 100.0) / 200.0 * 4096.0
        for joint in ARM_JOINTS:
            self.assertEqual(data["home"][joint], int(raw))

    async def test_a_new_home_drops_the_measurement_of_the_old_one(self):
        await self._save_home()
        resp = await self.client.post("/api/home/measure", json={"part": "wrist", "cm": 34.8})
        self.assertEqual(resp.status, 200)
        data = json.loads(self.home_path.read_text(encoding="utf-8"))
        self.assertEqual(data["measured"]["part"], "wrist")
        self.assertAlmostEqual(data["measured"]["height_cm"], 34.8)
        self.assertIsNone(data["measured"]["fk_cm"])  # no kinematics in a dry run
        snap = await (await self.client.get("/api/state")).json()
        self.assertEqual(snap["home_measured"]["part"], "wrist")
        await self._save_home()
        self.assertNotIn("measured", json.loads(self.home_path.read_text(encoding="utf-8")))

    async def test_a_measurement_away_from_home_goes_to_the_ruler_log_only(self):
        """Any pose can be measured (held under power too): the entry keeps the raw counts for the FK
        fit; only a measurement in the saved home pose becomes the floor_limits ruler check."""
        resp = await self.client.post("/api/home/measure", json={"part": "wrist", "cm": 34.8})
        self.assertEqual(resp.status, 200)  # nothing saved yet: still worth recording
        data = (await resp.json())["measure"]
        self.assertFalse(data["at_home"])
        await self._save_home()
        resp = await self.client.post("/api/home/measure", json={"part": "wrist", "cm": 34.8})
        data = (await resp.json())["measure"]
        self.assertTrue(data["at_home"])
        self.assertEqual(data["raw_counts"]["shoulder_pan"], 2252)
        self.assertIn("measured", json.loads(self.home_path.read_text(encoding="utf-8")))
        self.console.sink = HomeSink([-40.0])  # moved away: half the range = 1024 counts
        resp = await self.client.post("/api/home/measure", json={"part": "tip", "cm": 12.0})
        self.assertEqual(resp.status, 200)
        data = (await resp.json())["measure"]
        self.assertFalse(data["at_home"])
        self.assertEqual(json.loads(self.home_path.read_text(encoding="utf-8"))["measured"]["part"], "wrist")  # unchanged
        entries = json.loads(Path(data["log"]).read_text(encoding="utf-8"))
        self.assertEqual([e["height_cm"] for e in entries], [34.8, 34.8, 12.0])
        snap = await (await self.client.get("/api/state")).json()
        self.assertEqual(len(snap["ruler_recent"]), 3)
        self.assertEqual(snap["ruler_recent"][-1]["raw_counts"]["shoulder_lift"], 1228)

    async def test_measure_rejects_unknown_parts_and_numbers(self):
        await self._save_home()
        resp = await self.client.post("/api/home/measure", json={"part": "elbow", "cm": 1})
        self.assertEqual(resp.status, 400)
        resp = await self.client.post("/api/home/measure", json={"part": "wrist", "cm": "high"})
        self.assertEqual(resp.status, 400)

    async def test_measure_is_compared_with_the_fk(self):
        """With the kinematics loaded the difference to the FK height comes back; over 5 cm it is not ok."""
        await self._save_home()
        fk = mock.Mock()
        fk.heights.return_value = {"tip_cm": 44.3, "plate_cm": 34.6, "hand_mount_cm": 35.7, "model_deg": {}}
        self.console.fk = fk
        resp = await self.client.post("/api/home/measure", json={"part": "wrist", "cm": 35.0})
        measure = (await resp.json())["measure"]
        self.assertAlmostEqual(measure["fk_cm"], 34.6)
        self.assertAlmostEqual(measure["diff_cm"], 0.4)
        self.assertTrue(measure["ok"])
        resp = await self.client.post("/api/home/measure", json={"part": "tip", "cm": 30.0})
        self.assertFalse((await resp.json())["measure"]["ok"])
        snap = await (await self.client.get("/api/state")).json()
        self.assertEqual(snap["fk"]["tip_cm"], 44.3)  # the state carries the FK of the present pose

    async def test_move_aims_the_ramp_at_the_home_pose(self):
        """「ホームへ移動」sets the wanted pose; the goals reach it tick by tick (see GoalRampTestCase)."""
        await self._save_home()
        resp = await self.client.post("/api/torque", json={"on": True})
        self.assertEqual(resp.status, 200)
        self.console.sink = HomeSink([-30.0])  # the arm is somewhere else now
        resp = await self.client.post("/api/home", json={"action": "move"})
        self.assertEqual(resp.status, 200)
        expected = 10.0  # the saved pose, normalized
        for joint in ARM_JOINTS:
            if joint != "wrist_roll":
                self.assertAlmostEqual(self.console.wanted[joint], expected, places=1)  # raw counts quantize
        self.assertNotIn("wrist_roll", self.console.wanted)  # the wrist turns last (StallAndHeatTestCase)
        self.assertAlmostEqual(self.console.targets["shoulder_pan"], 10.0, places=1)  # the hold from torque ON

    async def test_move_is_refused_while_torque_is_off(self):
        await self._save_home()
        resp = await self.client.post("/api/home", json={"action": "move"})
        self.assertEqual(resp.status, 409)

    async def test_move_without_a_saved_pose_is_refused(self):
        await self.client.post("/api/torque", json={"on": True})
        resp = await self.client.post("/api/home", json={"action": "move"})
        self.assertEqual(resp.status, 409)
        data = await resp.json()
        self.assertIn("未記録", data["error"])

    async def test_auto_home_aims_at_home_at_torque_on(self):
        await self._save_home()
        self.console.auto_home = True
        await self.client.post("/api/torque", json={"on": True})
        for joint in ARM_JOINTS:
            self.assertAlmostEqual(self.console.wanted[joint], 10.0, places=1)
            self.assertAlmostEqual(self.console.targets[joint], 10.0, places=1)  # the goals still start at the hold

    async def test_auto_home_falls_back_to_holding_when_nothing_is_saved(self):
        self.console.auto_home = True
        await self.client.post("/api/torque", json={"on": True})
        for joint in ARM_JOINTS:
            self.assertAlmostEqual(self.console.wanted[joint], 10.0, places=1)  # the present pose


class HeldJointTestCase(ConsoleAppBase):
    """Joints parked outside the calibration range are held (target None) until they get a
    target; the state marks them so the UI can show 保持."""

    def make_console(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        limits = Limits(ARM_JOINTS, path=Path(tmp.name) / "joint_limits.json")
        console = server.ConsoleState(FakeSink([10.0]), limits, "none")
        console.connected = True
        return console

    async def test_torque_on_holds_out_of_range_joints(self):
        self.console.sink.hold_when_on = {"wrist_flex"}
        resp = await self.client.post("/api/torque", json={"on": True})
        self.assertEqual(resp.status, 200)
        self.assertIsNone(self.console.targets["wrist_flex"])
        self.assertAlmostEqual(self.console.targets["shoulder_pan"], 10.0, places=1)
        snap = await (await self.client.get("/api/state")).json()
        self.assertTrue(snap["joints"]["wrist_flex"]["held"])
        self.assertFalse(snap["joints"]["shoulder_pan"]["held"])

    async def test_slider_command_clears_the_hold(self):
        self.console.sink.hold_when_on = {"wrist_flex"}
        await self.client.post("/api/torque", json={"on": True})
        resp = await self.client.post("/api/action", json={"arm": {"wrist_flex": 20.0}})
        self.assertEqual(resp.status, 200)
        self.assertAlmostEqual(self.console.wanted["wrist_flex"], 20.0, places=1)


class GoalRampTestCase(ConsoleAppBase):
    """The speed limit (F-20261230-02: a goal handed over in one piece is run at full speed —
    the fork's max_relative_target is a lead cap, not a pace). The present is a script, so
    the arm can be made to follow, stall or lag."""

    def make_console(self):
        return super().make_console()  # NullSink: its present follows the goal, like a servo that keeps up

    async def _on(self):
        resp = await self.client.post("/api/torque", json={"on": True})
        self.assertEqual(resp.status, 200)

    async def test_goals_move_speed_per_tick_toward_the_target(self):
        await self._on()
        await self.client.post("/api/action", json={"arm": {"shoulder_pan": 30.0}})
        goals = []
        for _ in range(5):
            self.console.tick()
            goals.append(self.console.targets["shoulder_pan"])
        self.assertEqual(goals, [0.5, 1.0, 1.5, 2.0, 2.5])
        self.assertAlmostEqual(self.console.sink.current_joints()["shoulder_pan"], 2.5)  # and it keeps up
        self.assertAlmostEqual(self.console.wanted["shoulder_pan"], 30.0)
        for _ in range(100):
            self.console.tick()
        self.assertAlmostEqual(self.console.targets["shoulder_pan"], 30.0)  # reached, not overshot
        self.assertAlmostEqual(self.console.last_sent["arm"]["shoulder_pan"], 30.0)
        snap = await (await self.client.get("/api/state")).json()
        self.assertEqual(snap["joints"]["shoulder_pan"]["target"], 30.0)
        self.assertEqual(snap["joints"]["shoulder_pan"]["goal"], 30.0)

    async def test_other_joints_keep_their_hold(self):
        self.console.sink = FakeSink([10.0])
        await self._on()
        await self.client.post("/api/action", json={"arm": {"shoulder_pan": 30.0}})
        self.console.tick()
        self.console.tick()
        self.assertAlmostEqual(self.console.targets["shoulder_lift"], 10.0)
        self.assertAlmostEqual(self.console.targets["wrist_roll"], 10.0)

    async def test_a_goal_never_leads_the_present_by_more_than_LEAD(self):
        """An arm that does not follow (stalled, heavy): the goal waits for it instead of piling up."""
        self.console.sink = FakeSink([10.0])
        await self._on()
        await self.client.post("/api/action", json={"arm": {"shoulder_pan": 30.0}})
        for _ in range(20):
            self.console.tick()
        self.assertAlmostEqual(self.console.targets["shoulder_pan"], 10.0 + self.console.LEAD)
        self.console.sink = FakeSink([12.0])  # the arm caught up
        self.console.tick()
        # the goal was 2 ahead of the old present, the new present is 2 further: it may run on to the lead cap
        self.assertAlmostEqual(self.console.targets["shoulder_pan"], 14.5)
        for _ in range(10):
            self.console.tick()
        self.assertAlmostEqual(self.console.targets["shoulder_pan"], 12.0 + self.console.LEAD)

    async def test_the_lead_cap_is_the_same_with_and_without_the_servo_speed_cap(self):
        """50 counts is the lead that moved every loaded joint on 2026-12-30; the ramp keeps the speed
        down, and the servo speed cap (`--servo-speed-cap`) only lowers the torque (12:32 UTC)."""
        self.console.sink = FakeSink([10.0])
        await self._on()
        self.assertEqual(self.console._lead_cap(), 4.0)
        self.console.sink.servo_speed_cap = 4
        self.assertEqual(self.console._lead_cap(), 4.0)
        await self.client.post("/api/action", json={"arm": {"shoulder_pan": 30.0}})
        for _ in range(30):
            self.console.tick()
        self.assertAlmostEqual(self.console.targets["shoulder_pan"], 14.0)  # 10 + 4, the arm still does not follow
        snap = await (await self.client.get("/api/state")).json()
        self.assertEqual(snap["servo_speed_cap"], 4)
        self.assertEqual(snap["lead_cap"], 4.0)

    async def test_the_elbow_gets_a_double_lead(self):
        """18:18 UTC: the elbow stopped at raw 1387 with its goal 50 counts ahead and did not move,
        while it followed a goal that kept receding 37 counts ahead — it needs the larger error to
        break loose under the hand's weight (P=16, half the servo default)."""
        self.console.sink = FakeSink([10.0])
        await self._on()
        await self.client.post("/api/action", json={"arm": {"shoulder_pan": 30.0, "elbow_flex": 30.0}})
        for _ in range(30):
            self.console.tick()
        self.assertAlmostEqual(self.console.targets["shoulder_pan"], 10.0 + self.console.LEAD)
        self.assertAlmostEqual(self.console.targets["elbow_flex"], 10.0 + 2 * self.console.LEAD)
        snap = await (await self.client.get("/api/state")).json()
        self.assertEqual(snap["lead_by_joint"], {"elbow_flex": 8.0, "shoulder_lift": 8.0})
        self.assertEqual(snap["lead_cap"], self.console.LEAD)

    async def test_speed_and_lead_keep_their_counts_inside_a_narrow_box(self):
        """2026-12-30 23:34 UTC: with the floor box the elbow's 419-count range made 8 units 17 counts
        and 0.5 units/tick 1 count — the loaded elbow sat still through every glide and the shoulder
        stalled (console_ticks_20261230_233433). Speed and lead are set in counts; the units follow
        the joint's range, and the fork's own clip (normalized units) is set to match."""
        self.console.sink = BoxedSink([10.0])
        await self._on()
        elbow_lead = self.console._lead_cap("elbow_flex")
        self.assertAlmostEqual(elbow_lead * 419 / 200.0, 100.0, places=5)  # 100 counts, whatever the range
        self.assertAlmostEqual(self.console._lead_cap("shoulder_pan") * (4058 - 36) / 200.0, 50.0, places=5)
        self.assertAlmostEqual(self.console._speed_units("elbow_flex") * 419 / 200.0, 0.5 * 12.5, places=5)
        self.assertAlmostEqual(self.console.speed_deg_s()["elbow_flex"], 0.5 * 12.5 * 360 / 4096 * 30, places=5)
        await self.client.post("/api/action", json={"arm": {"elbow_flex": 90.0}})
        for _ in range(30):
            self.console.tick()
        # a stalled arm gets a goal 100 counts ahead (47.7 units), not 17 counts
        self.assertAlmostEqual(self.console.targets["elbow_flex"], 10.0 + 100.0 * 200.0 / 419, places=4)
        self.console.set_speed(0.5)
        clip = self.console.sink.robot.config.max_relative_target
        # the fork's clip is a float (a dict must match the keys of every action, and the console
        # sends partial ones): not below any joint's lead, so only the console's clamp decides
        self.assertIsInstance(clip, float)
        self.assertAlmostEqual(clip * 419 / 200.0, 100.0, places=5)  # = the elbow's 100 counts
        self.assertGreater(clip, 40.0)  # the fork's 4 units would have been 8 counts

    async def test_a_glide_stage_is_released_within_counts_not_units(self):
        """The loaded elbow stops 16 counts short of home (the flex 33 past it); inside a 419-count box
        that is 7.6 units, so a gate of "2 units" (4 counts) would never release the next stage."""
        self.console.sink = BoxedSink([10.0])
        await self._on()
        self.console._start_glide({"shoulder_lift": 20.0, "wrist_roll": -50.0}, [["wrist_roll"]])
        self.console._advance_stages({"shoulder_lift": 20.0 - 16 * 200 / 794.0})  # 16 counts short: arrived
        self.assertEqual(self.console.wanted["wrist_roll"], -50.0)
        self.console._start_glide({"shoulder_lift": 20.0, "wrist_roll": -50.0}, [["wrist_roll"]])
        self.console._advance_stages({"shoulder_lift": 20.0 - 60 * 200 / 794.0})  # 60 counts: still on its way
        self.assertNotIn("wrist_roll", self.console.wanted)

    async def test_a_moving_arm_slows_down_when_the_speed_is_lowered(self):
        await self._on()
        self.console.set_speed(2.0)
        await self.client.post("/api/action", json={"arm": {"shoulder_pan": 30.0}})
        self.console.tick()
        self.assertAlmostEqual(self.console.targets["shoulder_pan"], 2.0)
        self.console.set_speed(0.25)
        self.console.tick()
        self.assertAlmostEqual(self.console.targets["shoulder_pan"], 2.25)

    async def test_the_goals_restart_from_the_present_after_a_freeze(self):
        self.console.sink = FakeSink([10.0])
        await self._on()
        await self.client.post("/api/action", json={"arm": {"shoulder_pan": 30.0}})
        for _ in range(4):
            self.console.tick()
        self.assertAlmostEqual(self.console.targets["shoulder_pan"], 12.0)  # this arm does not follow: the goal waits
        self.console.sink = FakeSink([-20.0])  # the arm was moved (by hand, or it fell) while frozen
        self.console._freeze()
        await self.client.post("/api/action", json={"arm": {"shoulder_pan": 30.0}})
        self.console.tick()
        self.assertAlmostEqual(self.console.targets["shoulder_pan"], -20.0 + 0.5)  # from where it is, one step

    async def test_a_long_outage_drops_the_goals_and_does_not_resume(self):
        """F-20261230-02: 5.5 s of bus silence while the arm was moving. After SEND_OUTAGE_TICKS
        failed sends the goals are dropped, and a bus that comes back is reported, not resumed."""
        self.console.sink = FakeSink([10.0])
        await self._on()
        await self.client.post("/api/action", json={"arm": {"shoulder_pan": 30.0}})
        self.console.tick()
        self.assertAlmostEqual(self.console.targets["shoulder_pan"], 10.5)
        self.console.sink.fail_send = True
        self.console.sink.fail_read = True
        for _ in range(self.console.SEND_OUTAGE_TICKS):
            self.console.tick()
        snap = await (await self.client.get("/api/state")).json()
        self.assertTrue(snap["torque"])  # within the grace: the torque stays
        self.assertIn("通信が途絶しています", snap["error"])
        self.assertIn("自動では動きません", snap["error"])
        self.assertIsNone(self.console.wanted)
        self.assertIsNone(self.console.targets)
        self.console.tick()
        self.assertIn("途絶しています", self.console.error)  # still dead: no change
        self.console.sink.fail_send = False  # the bus is back
        self.console.sink.fail_read = False
        self.console.tick()
        snap = await (await self.client.get("/api/state")).json()
        self.assertIn("通信が回復しました", snap["error"])
        self.assertEqual(snap["send_fail_streak"], self.console.SEND_OUTAGE_TICKS)  # ends with a send, not a read
        self.assertAlmostEqual(self.console.last_sent["arm"]["shoulder_pan"], 10.5)  # nothing new went out
        await self.client.post("/api/action", json={"arm": {"shoulder_pan": 12.0}})  # the explicit resume
        self.console.tick()
        self.assertAlmostEqual(self.console.last_sent["arm"]["shoulder_pan"], 10.5)  # from the present, one step

    async def test_a_short_outage_resumes_by_itself(self):
        """A few corrupted packets are noise (F-20261230-01): the ramp simply continues."""
        self.console.sink = FakeSink([10.0])
        await self._on()
        await self.client.post("/api/action", json={"arm": {"shoulder_pan": 30.0}})
        self.console.sink.fail_send = True
        for _ in range(self.console.SEND_OUTAGE_TICKS - 1):
            self.console.tick()
        self.assertIn("再試行中", self.console.error)
        self.assertIsNotNone(self.console.wanted)
        self.console.sink.fail_send = False
        self.console.tick()
        self.assertIsNone(self.console.error)
        self.assertAlmostEqual(self.console.targets["shoulder_pan"], 10.5)

    async def test_torque_off_clears_the_goals(self):
        await self._on()
        await self.client.post("/api/action", json={"arm": {"shoulder_pan": 30.0}})
        await self.client.post("/api/torque", json={"on": False})
        snap = await (await self.client.get("/api/state")).json()
        self.assertIsNone(snap["joints"]["shoulder_pan"]["target"])


class StallAndHeatTestCase(ConsoleAppBase):
    """11:12 UTC: the elbow's goal sat 50 counts ahead, the joint did not move, and the servo got
    hot pushing. A joint that does not follow is held where it is; a hot servo stops the arm."""

    def make_console(self):
        console = super().make_console()
        console.sink = FakeSink([10.0])
        return console

    async def _on(self):
        resp = await self.client.post("/api/torque", json={"on": True})
        self.assertEqual(resp.status, 200)

    async def test_a_stalled_joint_is_held_where_it_is(self):
        await self._on()
        await self.client.post("/api/action", json={"arm": {"shoulder_pan": 30.0}})
        ticks = 0
        while self.console.wanted["shoulder_pan"] == 30.0 and ticks < self.console.STALL_TICKS + 10:
            self.console.tick()
            ticks += 1
        self.assertGreaterEqual(ticks, self.console.STALL_TICKS)  # not before the grace is over ...
        self.assertLess(ticks, self.console.STALL_TICKS + 10)  # ... but not much later (the goal needs 8 ticks to reach the cap)
        self.assertAlmostEqual(self.console.wanted["shoulder_pan"], 10.0)  # hold: the goal goes back to the present
        for _ in range(10):  # the goal walks back to the present at the ramp speed (4 units from the lead cap)
            self.console.tick()
        self.assertAlmostEqual(self.console.targets["shoulder_pan"], 10.0)
        snap = await (await self.client.get("/api/state")).json()
        self.assertIn("動きませんでした", snap["error"])

    async def test_a_slowly_moving_joint_is_not_a_stall(self):
        await self._on()
        await self.client.post("/api/action", json={"arm": {"shoulder_pan": 30.0}})
        for i in range(self.console.STALL_TICKS * 2):
            self.console.sink = FakeSink([10.0 + 0.3 * i])  # creeps along with its goal at the cap
            self.console.tick()
        self.assertAlmostEqual(self.console.wanted["shoulder_pan"], 30.0)
        self.assertIsNone(self.console.error)

    async def _heat(self, joint, value, reads):
        self.console.sink.temperatures[joint] = value
        for _ in range(reads):
            self.console.tick()

    async def test_a_hot_servo_stops_the_arm_and_a_colder_one_lets_it_resume(self):
        self.console.sink = FakeSink([10.0])
        self.console.temp_check_period = 0.0
        await self._on()
        self.console.tick()
        await self._heat("elbow_flex", 63, 3)  # a real rise: +23 degC, seen three times
        snap = await (await self.client.get("/api/state")).json()
        self.assertTrue(snap["torque"])
        self.assertIn("63°C", snap["error"])
        self.assertIsNone(self.console.wanted)  # frozen
        self.assertEqual(snap["temperatures"]["elbow_flex"], 63)
        await self._heat("elbow_flex", 45, 3)
        self.assertIn("温度が下がりました", self.console.error)

    async def test_a_very_hot_servo_drops_the_torque(self):
        self.console.sink = FakeSink([10.0])
        self.console.temp_check_period = 0.0
        await self._on()
        self.console.tick()
        await self._heat("elbow_flex", 72, 4)  # three "impossible" jumps, then the median follows: 8 s at 2 s/read
        snap = await (await self.client.get("/api/state")).json()
        self.assertFalse(snap["torque"])
        self.assertIn("トルクを切りました", snap["error"])

    async def test_one_corrupted_temperature_reading_does_not_drop_the_arm(self):
        """12:21 UTC: a single 97 degC reading on a 33 degC shoulder cut the torque while the arm was
        being measured, and it fell. An impossible jump is a bad packet; only what persists counts."""
        self.console.sink = FakeSink([10.0])
        self.console.temp_check_period = 0.0
        await self._on()
        self.console.tick()
        self.console.sink.temperatures["shoulder_lift"] = 97
        self.console.tick()
        self.console.tick()
        snap = await (await self.client.get("/api/state")).json()
        self.assertTrue(snap["torque"])
        self.assertEqual(snap["temperatures"]["shoulder_lift"], 40)  # the last plausible value
        self.assertIsNone(snap["error"])
        self.console.sink.temperatures["shoulder_lift"] = 41  # back to normal: no stale alarm
        self.console.tick()
        self.assertTrue(self.console.torque)

    async def test_a_reading_that_stays_high_is_believed(self):
        self.console.sink = FakeSink([10.0])
        self.console.temp_check_period = 0.0
        await self._on()
        self.console.tick()
        await self._heat("shoulder_lift", 75, 5)  # three jumps in a row, then a median above the limit
        snap = await (await self.client.get("/api/state")).json()
        self.assertFalse(snap["torque"])

    async def test_torque_on_is_refused_on_a_hot_servo(self):
        self.console.sink = FakeSink([10.0])
        self.console.sink.temperatures["elbow_flex"] = 64
        resp = await self.client.post("/api/torque", json={"on": True})
        self.assertEqual(resp.status, 409)
        self.assertIn("64°C", (await resp.json())["error"])

    async def test_torque_on_ignores_a_single_corrupted_reading(self):
        self.console.sink = FakeSink([10.0])
        readings = iter([{"shoulder_lift": 99, **{j: 40 for j in ARM_JOINTS if j != "shoulder_lift"}},
                         {j: 40 for j in ARM_JOINTS}])
        self.console.sink.current_temperature = lambda: dict(next(readings))
        resp = await self.client.post("/api/torque", json={"on": True})
        self.assertEqual(resp.status, 200)

    async def test_the_wrist_turns_last_on_a_home_move(self):
        """A rolling wrist with the fingers still on the table twists against it."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patcher = mock.patch.object(server, "HOME_POSE_PATH", Path(tmp.name) / "home_pose.json")
        patcher.start()
        self.addCleanup(patcher.stop)
        server.save_home_pose({"shoulder_pan": 2253, "shoulder_lift": 2253, "elbow_flex": 2253, "wrist_flex": 2253, "wrist_roll": 1024})
        self.console.sink = HomeSink([10.0])  # raw 2253 = normalized 10
        await self._on()
        resp = await self.client.post("/api/home", json={"action": "move"})
        self.assertEqual(resp.status, 200)
        self.assertNotIn("wrist_roll", self.console.wanted)  # not yet
        self.console.tick()
        self.assertAlmostEqual(self.console.wanted["wrist_roll"], -50.0)  # raw 1024: the arm is "there" (HomeSink)
        self.console.tick()
        self.assertAlmostEqual(self.console.targets["wrist_roll"], 10.0 - 0.5)

    async def test_auto_speed_cap_follows_the_speed_selector(self):
        self.console.sink = FakeSink([10.0])
        self.console.sink.servo_speed_cap = "auto"
        self.console = server.ConsoleState(self.console.sink, self.console.limits, "none", control_hz=30.0)
        self.assertEqual(self.console._lead_cap(), 4.0)
        cap = self.console.sink.speed_caps[-1]
        self.assertEqual(set(cap), set(ARM_JOINTS))
        self.assertTrue(all(isinstance(v, int) and v >= 1 for v in cap.values()))
        # 0.5/tick = 6.25 counts/tick = 16.5 deg/s -> *0.9 -> 11 LSB of 15 steps/s (count-based, dry run too)
        nominal = cap["shoulder_lift"]
        self.assertEqual(nominal, round(0.9 * 0.5 * 12.5 * 360 / 4096 * 30 * 4096 / 360 / 15))
        self.console.set_speed(1.0)
        self.assertEqual(self.console.sink.speed_caps[-1]["shoulder_lift"], round(0.9 * 12.5 * 360 / 4096 * 30 * 4096 / 360 / 15))


class FollowingSink(HomeSink):
    """The present creeps toward the last goal sent (at most `step` units a tick): the stages of a
    glide can be watched arriving."""

    def __init__(self, start=10.0, step=3.0):
        super().__init__([start])
        self.step = step
        self.pos = {joint: start for joint in ARM_JOINTS}
        self.last = {}

    def send_arm(self, targets):
        self.last = dict(targets)
        return dict(targets)

    def current_present(self):
        for joint in ARM_JOINTS:
            goal = self.last.get(joint)
            if goal is not None:
                self.pos[joint] += max(-self.step, min(self.step, goal - self.pos[joint]))
        return dict(self.pos), {joint: (value + 100.0) / 200.0 * 4096.0 for joint, value in self.pos.items()}


def raw_of(norm):
    return int((norm + 100.0) / 200.0 * 4096.0)


class ParkPoseTestCase(ConsoleAppBase):
    """The park (folded) pose the arm returns to before torque OFF, reached in stages."""

    def make_console(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.park_path = Path(tmp.name) / "park_pose.json"
        patcher = mock.patch.object(server, "PARK_POSE_PATH", self.park_path)
        patcher.start()
        self.addCleanup(patcher.stop)
        limits = Limits(ARM_JOINTS, path=Path(tmp.name) / "joint_limits.json")
        console = server.ConsoleState(FollowingSink(), limits, "none")
        console.connected = True
        return console

    async def _on(self):
        resp = await self.client.post("/api/torque", json={"on": True})
        self.assertEqual(resp.status, 200)

    def _store_park(self):
        server.save_park_pose({"shoulder_pan": raw_of(10.0), "shoulder_lift": raw_of(80.0), "elbow_flex": raw_of(-60.0),
                               "wrist_flex": raw_of(-60.0), "wrist_roll": raw_of(40.0)})

    async def test_save_records_the_present_pose(self):
        resp = await self.client.post("/api/park", json={"action": "save"})
        self.assertEqual(resp.status, 200)
        self.assertTrue(self.park_path.is_file())
        self.assertEqual((await resp.json())["park"]["elbow_flex"], raw_of(10.0))

    async def test_the_park_move_goes_in_stages(self):
        """Shoulder first (the hand rises and moves off the table), then elbow and wrist bring it
        down, the roll turns last."""
        self._store_park()
        await self._on()
        resp = await self.client.post("/api/park", json={"action": "move"})
        self.assertEqual(resp.status, 200)
        self.assertAlmostEqual(self.console.wanted["shoulder_lift"], 80.0, places=1)  # raw counts round
        for joint in ("elbow_flex", "wrist_flex", "wrist_roll"):
            self.assertNotIn(joint, self.console.wanted)  # waiting
        self.assertTrue(self.console._deferred)
        self.console.set_speed(4.0)  # the ramp, not the sink, paces the glide: 10 -> 80 takes ~18 ticks
        for _ in range(60):
            self.console.tick()
            if self.console.wanted.get("elbow_flex") is not None:
                break
        self.assertAlmostEqual(self.console.sink.pos["shoulder_lift"], 80.0, delta=self.console.GLIDE_ARRIVED)  # within the arrival tolerance
        self.assertAlmostEqual(self.console.wanted["elbow_flex"], -60.0, places=1)
        self.assertAlmostEqual(self.console.wanted["wrist_flex"], -60.0, places=1)
        self.assertNotIn("wrist_roll", self.console.wanted)
        snap = await (await self.client.get("/api/state")).json()
        self.assertTrue(snap["roll_deferred"])
        self.assertEqual(snap["stages_pending"], [["wrist_roll"]])
        for _ in range(80):
            self.console.tick()
            if self.console.wanted.get("wrist_roll") is not None:
                break
        self.assertAlmostEqual(self.console.sink.pos["elbow_flex"], -60.0, delta=self.console.GLIDE_ARRIVED)  # within the arrival tolerance
        self.assertAlmostEqual(self.console.sink.pos["wrist_flex"], -60.0, delta=self.console.GLIDE_ARRIVED)  # within the arrival tolerance
        self.assertAlmostEqual(self.console.wanted["wrist_roll"], 40.0, places=1)
        for _ in range(40):
            self.console.tick()
        snap = await (await self.client.get("/api/state")).json()
        self.assertEqual(snap["stages_pending"], [])
        self.assertAlmostEqual(self.console.sink.pos["wrist_roll"], 40.0, places=1)

    async def test_a_slider_takes_a_waiting_joint_back(self):
        self._store_park()
        await self._on()
        await self.client.post("/api/park", json={"action": "move"})
        resp = await self.client.post("/api/action", json={"arm": {"elbow_flex": 20.0}})
        self.assertEqual(resp.status, 200)
        self.assertAlmostEqual(self.console.wanted["elbow_flex"], 20.0)
        self.assertNotIn("elbow_flex", self.console._deferred)
        self.assertNotIn("elbow_flex", [j for stage in self.console._stage_queue for j in stage])

    async def test_park_move_needs_torque_and_a_stored_pose(self):
        resp = await self.client.post("/api/park", json={"action": "move"})
        self.assertEqual(resp.status, 409)  # torque off
        await self._on()
        resp = await self.client.post("/api/park", json={"action": "move"})
        self.assertEqual(resp.status, 409)  # nothing stored
        self.assertIn("折りたたみ位置", (await resp.json())["error"])


class PGainArgumentTestCase(unittest.TestCase):
    """--servo-p-gain: a number for every joint, joint=P pairs, or nothing (elbow and shoulder at the servo default)."""

    def test_forms(self):
        self.assertIsNone(server.parse_p_gain(None))
        self.assertEqual(server.parse_p_gain(server.parse_args(["--servo-p-gain"]).servo_p_gain), {"elbow_flex": 32, "shoulder_lift": 32})
        self.assertEqual(server.parse_p_gain("32"), 32)
        self.assertEqual(server.parse_p_gain("elbow_flex=32, shoulder_lift=24"), {"elbow_flex": 32, "shoulder_lift": 24})
        for bad in ("elbow=32", "elbow_flex=0", "elbow_flex=300", "elbow_flex=x"):
            with self.assertRaises(SystemExit, msg=bad):
                server.parse_p_gain(bad)


class FloorGuardTestCase(ConsoleAppBase):
    """2026-12-31: the per-joint box gave way to a pose check — every goal is looked up in the FK
    before it is sent, a goal that would bring the arm closer than the margin to the floor is held
    back at the last safe one, and the torque cannot even be switched on without the check."""

    def make_console(self):
        console = super().make_console()
        console.sink = GuardSink({"shoulder_pan": 1991, "shoulder_lift": 2589, "elbow_flex": 1545, "wrist_flex": 1793, "wrist_roll": 82})
        return console

    async def _on(self):
        resp = await self.client.post("/api/torque", json={"on": True})
        self.assertEqual(resp.status, 200)

    async def test_torque_on_is_refused_without_the_floor_check(self):
        """The servos are on their full ranges: nothing else keeps the hand out of the floor."""
        resp = await self.client.post("/api/torque", json={"on": True})
        self.assertEqual(resp.status, 409)
        self.assertIn("床避けの FK が使えません", (await resp.json())["error"])
        self.console.allow_no_floor_guard = True
        await self._on()  # an explicit override still works
        self.console.torque_off()

    def _raw_of(self, normalized):
        return (normalized + 100.0) / 200.0 * (3339 - 754) + 754

    @staticmethod
    def _norm_of(raw):
        return (raw - 754) / (3339 - 754) * 200.0 - 100.0

    async def test_a_goal_into_the_floor_is_held_back_and_reported(self):
        self.console.floor_guard = FloorGuard(StubFk())
        await self._on()
        self.console.tick()
        snap = await (await self.client.get("/api/state")).json()
        self.assertTrue(snap["floor_guard"])
        self.assertEqual(snap["floor_margin_cm"], 5.0)
        self.assertAlmostEqual(snap["floor_clearance_cm"], 8.0)  # readout of the present pose
        await self.client.post("/api/action", json={"arm": {"elbow_flex": -100.0}})  # raw 754: through the table
        for _ in range(20):
            self.console.tick()
        # the goal walked down 6 counts a tick and stopped at the last one clear of the floor: never below 1500
        sent = self.console.last_sent["arm"]["elbow_flex"]
        self.assertGreaterEqual(round(self._raw_of(sent)), 1500)  # the check works on rounded counts
        self.assertLess(self._raw_of(sent), 1515)
        snap = await (await self.client.get("/api/state")).json()
        self.assertTrue(snap["floor_hold"])
        self.assertIn("床避け", snap["error"])
        self.assertIn("3.0 cm", snap["error"])

    async def test_the_hold_ends_when_the_goal_is_clear_of_the_floor_again(self):
        self.console.floor_guard = FloorGuard(StubFk())
        await self._on()
        await self.client.post("/api/action", json={"arm": {"elbow_flex": -100.0}})
        for _ in range(20):
            self.console.tick()
        self.assertTrue(self.console.floor_hold)
        held = self.console.targets["elbow_flex"]
        await self.client.post("/api/action", json={"arm": {"elbow_flex": 0.0}})  # raw 2046: higher, fine
        for _ in range(3):
            self.console.tick()
        self.assertFalse(self.console.floor_hold)
        self.assertIsNone(self.console.error)
        self.assertGreater(self.console.targets["elbow_flex"], held)  # on its way up again

    async def test_an_arm_that_starts_under_the_margin_can_rise_but_not_sink(self):
        """Laid on the table before the torque went on (3 cm): holding it is fine — it is where the
        arm is —, rising is fine, a goal lower than the present is held back with the low-pose text."""
        self.console.sink = GuardSink({"shoulder_pan": 1991, "shoulder_lift": 2589, "elbow_flex": 1360, "wrist_flex": 1793, "wrist_roll": 82})
        self.console.floor_guard = FloorGuard(RampFk())
        await self._on()
        self.console.tick()
        self.assertFalse(self.console.floor_hold)
        self.assertIsNone(self.console.error)
        await self.client.post("/api/action", json={"arm": {"elbow_flex": self._norm_of(754)}})  # into the table
        for _ in range(10):
            self.console.tick()
        self.assertTrue(self.console.floor_hold)
        snap = await (await self.client.get("/api/state")).json()
        self.assertIn("床避け: 今の姿勢がすでに余裕 5 cm より低い", snap["error"])
        self.assertIn("2.7 cm", snap["error"])
        self.assertEqual(round(self._raw_of(self.console.last_sent["arm"]["elbow_flex"])), 1360)  # held where it is
        await self.client.post("/api/action", json={"arm": {"elbow_flex": self._norm_of(1700)}})  # up
        for _ in range(20):
            self.console.tick()
        self.assertFalse(self.console.floor_hold)
        self.assertIsNone(self.console.error)
        self.assertGreater(round(self._raw_of(self.console.last_sent["arm"]["elbow_flex"])), 1400)  # past the margin, rising


class RollServoWrapTestCase(ConsoleAppBase):
    """2026-12-31 00:10 UTC: the wrist rested at raw 3935, gravity swung it over the wrap to raw 494,
    and the circle ramp's goals — folded across the wrap — made the servo run +4000 counts the long
    way at full speed, then again every ~25 s. The servo's loop is linear in 0..4095."""

    def make_console(self):
        console = super().make_console()
        console.sink = RawRollSink(494, follow=True)
        return console

    async def _on(self):
        resp = await self.client.post("/api/torque", json={"on": True})
        self.assertEqual(resp.status, 200)

    @staticmethod
    def fold(value):
        return int(round((value + 100.0) / 200.0 * 4095)) % 4096

    async def test_a_goal_across_the_wrap_is_never_written(self):
        await self._on()  # holding at raw 494
        await self.client.post("/api/action", json={"arm": {"wrist_roll": 92.2}})  # raw 3935: the other side
        for _ in range(120):
            self.console.tick()
        self.assertTrue(450 <= self.console.sink.raw["wrist_roll"] <= 550)  # the wrist stayed put: no lap
        snap = await (await self.client.get("/api/state")).json()
        self.assertEqual(snap["roll_wrap"]["want"], 3935)
        self.assertEqual(snap["roll_wrap"]["here"], 494)
        self.assertIn("折り返し点", snap["error"])
        self.assertIn("遠回り 約 302°", snap["error"])

    async def test_a_plain_hold_follows_the_wrist_over_the_wrap(self):
        self.console.sink = RawRollSink(3935, follow=False)
        await self._on()
        self.console.sink.raw["wrist_roll"] = 494  # gravity carried it over the wrap right after torque ON
        for _ in range(3):
            self.console.tick()
        self.assertLessEqual(abs(self.fold(self.console.targets["wrist_roll"]) - 494), 60)  # same side as the wrist
        snap = await (await self.client.get("/api/state")).json()
        self.assertIsNone(snap["roll_wrap"])
        self.assertIsNone(snap["error"])

    async def test_the_long_way_ramps_in_raw_counts_and_never_crosses_the_wrap(self):
        await self._on()
        await self.client.post("/api/action", json={"arm": {"wrist_roll": 92.2}})  # raw 3935, held
        self.console.tick()
        self.assertIsNotNone(self.console._roll_wrap)
        resp = await self.client.post("/api/roll", json={"long_way": True})
        self.assertEqual(resp.status, 200)
        steps, last = [], 494
        for _ in range(800):
            self.console.tick()
            here = self.console.sink.raw["wrist_roll"]
            steps.append(abs(here - last))
            last = here
        self.assertLessEqual(max(steps), 6)  # the ramp's pace (6.25 counts a tick), no lap
        self.assertEqual(last, 3935)  # arrived the long way: 494 up to 3935, never past 0/4095
        self.assertFalse(self.console._roll_long_way)
        self.assertIsNone(self.console.error)
        resp = await self.client.post("/api/roll", json={"long_way": True})
        self.assertEqual(resp.status, 409)  # nothing is across the wrap any more


class RollWrapTestCase(ConsoleAppBase):
    """11:57 and 11:59 UTC: the wrist sagged across the raw 0/4095 wrap right after torque ON; the
    console read the present as 196 units away and sent the wrist the long way round (346°)."""

    def make_console(self):
        console = super().make_console()
        console.sink = FakeSink([10.0])
        return console

    async def _on(self):
        resp = await self.client.post("/api/torque", json={"on": True})
        self.assertEqual(resp.status, 200)

    def _present(self, raw):
        # normalized for a 0..4095 range
        self.console.sink = FakeSink([(raw - 0) / 4095.0 * 200.0 - 100.0])

    async def test_a_wrapped_present_is_reached_the_short_way(self):
        self._present(75)  # the wrist wrapped: raw 75 == raw 4171 == normalized -96.3
        await self._on()
        await self.client.post("/api/action", json={"arm": {"wrist_roll": 96.0}})  # raw 4014: 76 counts away
        self.console.tick()
        goal = self.console.targets["wrist_roll"]
        # from the present (-96.3) one step *down* (-96.8 == raw 75 - 10): across the wrap, not 192 units up
        self.assertAlmostEqual(goal, -96.34 - 0.5, places=1)
        for _ in range(40):
            self.console.tick()
        # the joint never follows: the goal waits at the lead cap on the short side of the wrap
        self.assertAlmostEqual(abs(self.console.targets["wrist_roll"] - self.console.sink.current_joints()["wrist_roll"]), self.console.LEAD)

    async def test_the_roll_ramp_crosses_the_wrap(self):
        self._present(4090)  # normalized 99.8
        await self._on()
        await self.client.post("/api/action", json={"arm": {"wrist_roll": -99.0}})  # raw 20: 26 counts the short way
        for _ in range(5):
            self.console.tick()
        goal = self.console.targets["wrist_roll"]
        self.assertGreater(goal, 100.0)  # past +100 == across the wrap in raw counts
        self.assertAlmostEqual(goal, 99.78 + 1.22, places=1)  # reached the short way (26 counts), not 194 units
        for _ in range(20):
            self.console.tick()
        self.assertAlmostEqual(self.console.targets["wrist_roll"], 101.0, places=1)

    async def test_circle_error_is_folded(self):
        self.assertAlmostEqual(self.console._circle(196.0), -4.0)
        self.assertAlmostEqual(self.console._circle(-196.0), 4.0)
        self.assertAlmostEqual(self.console._circle(60.0), 60.0)

    async def test_a_resting_roll_goal_stays_where_it_is(self):
        """12:32 UTC: the roll goal was rewritten to the present every tick, so the joint had no
        stiffness and the hand swung on the roll axis for minutes (+-5 counts at 1.5 Hz). At target
        the goal sits still, whatever the present reads."""
        self._present(80)
        await self._on()
        seed = self.console.targets["wrist_roll"]
        for raw in (85, 76, 88, 74, 80, 84, 77):
            self._present(raw)
            self.console.tick()
            self.assertAlmostEqual(self.console.targets["wrist_roll"], seed)
        snap = await (await self.client.get("/api/state")).json()
        self.assertAlmostEqual(snap["joints"]["wrist_roll"]["goal"], seed)

    async def test_the_snapshot_shows_the_roll_goal_next_to_the_present(self):
        """The stored goal is unwrapped (it may sit a whole turn from the present's +-100 frame);
        the browser gets it next to the present, on the circle."""
        self._present(4090)  # normalized 99.8
        await self._on()
        await self.client.post("/api/action", json={"arm": {"wrist_roll": -99.0}})  # 26 counts the short way
        for _ in range(5):
            self.console.tick()
        self.assertAlmostEqual(self.console.targets["wrist_roll"], 101.0, places=1)
        self._present(20)  # the wrist followed across the wrap: normalized -99.0
        self.console.tick()
        self.assertAlmostEqual(self.console.targets["wrist_roll"], 101.0, places=1)  # a whole turn from -99.0
        snap = await (await self.client.get("/api/state")).json()
        self.assertAlmostEqual(snap["joints"]["wrist_roll"]["goal"], -99.0, places=1)


class DisconnectedConsoleTestCase(ConsoleAppBase):
    """A console whose sink failed to connect. Deliberately not a subclass of
    ConsoleApiTestCase: the inherited tests would run again in this context."""

    def make_console(self):
        console = super().make_console()
        console.connected = False
        console.error = "接続に失敗しました: OSError"
        return console

    async def test_state_reports_error(self):
        snap = await (await self.client.get("/api/state")).json()
        self.assertFalse(snap["connected"])
        self.assertIn("接続に失敗", snap["error"])

    async def test_torque_refused(self):
        resp = await self.client.post("/api/torque", json={"on": True})
        self.assertEqual(resp.status, 409)

    async def test_servo_settings_refused(self):
        resp = await self.client.get("/api/servo")
        self.assertEqual(resp.status, 409)

    async def test_p_gain_change_refused(self):
        resp = await self.client.post("/api/servo", json={"p_gain": {"elbow_flex": 32}})
        self.assertEqual(resp.status, 409)


class HandPortLockTestCase(unittest.TestCase):
    """The hand's port is a second serial port with a 0.5 s timeout. The diagnostics (GET /api/state,
    twice a second) read it without the arm's `bus_lock`, a failed read pauses the port, and a tick's
    finger goals do not wait for a slow read. 2027-01-01 06:03–06:12 UTC the read held `bus_lock`:
    every lost hand answer stalled the control thread 0.5 s (the "カクカク", 83 % of that session in
    console_ticks_20270101_060318.csv) and the request behind the poll hit the page's 2.5 s limit
    ("signal is aborted without reason")."""

    class Hand:
        def __init__(self, sink):
            self.sink = sink
            self.arm_lock_held = []
            self.fail = False

        def _probe(self):
            self.arm_lock_held.append(self.sink.bus_lock._is_owned())  # the calling thread holds it?
            if self.fail:
                raise ConnectionError("no status packet")

        def sync_read_torque_enable(self, ids):
            self._probe()
            return {i: 1 for i in ids}

        def sync_read_present_current(self, ids):
            self._probe()
            return [0] * len(ids)

    def make_sink(self):
        sink = server.ConsoleSink.__new__(server.ConsoleSink)
        sink.bus_lock = threading.RLock()
        sink.hand_lock = threading.RLock()
        sink._hand_read_pause = 0.0
        sink.hand_released = False
        sink.writes = []
        sink.robot = SimpleNamespace(
            bus=SimpleNamespace(sync_read=lambda name, normalize=False: {joint: 1 for joint in ARM_JOINTS}),
            hand=self.Hand(sink),
        )
        sink.robot.move_fingers = lambda curls: sink.writes.append(dict(curls))
        return sink

    def test_diagnostics_read_the_hand_without_the_arm_lock(self):
        sink = self.make_sink()
        arm, hand_flags = sink.current_torque()
        arm_a, hand_a = sink.current_current()
        self.assertEqual(sink.robot.hand.arm_lock_held, [False, False])
        self.assertEqual(set(arm), set(ARM_JOINTS))
        self.assertEqual(sorted(hand_flags), list(range(1, 9)))
        self.assertEqual(len(hand_a), 8)

    def test_a_failed_hand_read_pauses_the_port(self):
        sink = self.make_sink()
        hand = sink.robot.hand
        hand.fail = True
        with self.assertRaises(ConnectionError):
            sink.current_torque()
        with self.assertRaises(ConnectionError):  # not asked again: a lost answer costs the full timeout
            sink.current_current()
        self.assertEqual(len(hand.arm_lock_held), 1)
        hand.fail = False
        sink._hand_read_pause = 0.0
        arm_a, hand_a = sink.current_current()
        self.assertEqual(len(hand_a), 8)

    def test_finger_goals_do_not_wait_for_a_slow_read(self):
        sink = self.make_sink()
        held = threading.Event()
        release = threading.Event()

        def slow_read():
            with sink.hand_lock:
                held.set()
                release.wait(2.0)

        reader = threading.Thread(target=slow_read, daemon=True)
        reader.start()
        self.assertTrue(held.wait(2.0))
        curls = {name: 0.0 for name in FINGERS}
        started = time.monotonic()
        sent = sink.send_fingers(curls)
        waited = time.monotonic() - started
        release.set()
        reader.join(2.0)
        self.assertLess(waited, 0.3)  # HAND_WRITE_WAIT_S, not the port's 0.5 s timeout
        self.assertEqual(sent, curls)
        self.assertEqual(sink.writes, [])
        sink.send_fingers(curls)  # the port is free again: the next tick sends
        self.assertEqual(sink.writes, [curls])


class LoopingSink(FakeSink):
    """Present reads and sends wait for a lock the torque-off holds for a while — the real sink on
    its bus while `torque_off` switches the servos (2027-01-01 09:57 UTC)."""

    def __init__(self, off_seconds=0.12):
        super().__init__([0.0])
        self.lock = threading.Lock()
        self.off_seconds = off_seconds
        self.sent = 0

    def current_present(self):
        with self.lock:
            time.sleep(0.003)
        return self.current_joints(), None

    def send_arm(self, targets):
        with self.lock:
            self.sent += 1
        return dict(targets)

    def torque_off(self):
        with self.lock:
            time.sleep(self.off_seconds)


class ControlLoopSurvivalTestCase(unittest.TestCase):
    """The control thread must outlive a torque OFF that lands mid-tick and a tick that raises, and
    torque ON must be refused while the loop is down. 2027-01-01 09:57 UTC: the thread died at the
    torque OFF (`_watch_stall` on `wanted` None), the next torque ON went through, and nothing moved
    or was guarded (`console_ticks_20270101_095838.csv` is a header only; 20 of 20 in emulation)."""

    def make(self, sink):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patcher = mock.patch.object(server, "LOG_DIR", Path(tmp.name))
        patcher.start()
        self.addCleanup(patcher.stop)
        limits = Limits(ARM_JOINTS, path=Path(tmp.name) / "joint_limits.json")
        console = server.ConsoleState(sink, limits, "none")
        console.connected = True
        self.addCleanup(console._close_tick_log)
        self.stop = threading.Event()
        self.thread = threading.Thread(
            target=server.control_loop, args=(console, self.stop, 30.0), name="control", daemon=True
        )
        self.thread.start()
        self.addCleanup(self.stop.set)
        return console

    def count_rows(self, console):
        """The tick log is buffered: count the lines the control thread writes."""
        rows = []
        original = console._log_tick

        def counted(sent_arm, present=None):
            rows.append(dict(sent_arm))
            return original(sent_arm, present)

        console._log_tick = counted
        return rows

    def wait_until(self, condition, seconds=3.0):
        deadline = time.time() + seconds
        while time.time() < deadline and not condition():
            time.sleep(0.01)
        self.assertTrue(condition(), "the control thread did not get there in time")

    def test_torque_off_by_button_keeps_the_control_thread_alive(self):
        sink = LoopingSink()
        console = self.make(sink)
        console.torque_on()
        rows = self.count_rows(console)
        self.wait_until(lambda: len(rows) >= 5)
        console.torque_off()  # the freeze lands while a tick waits for the sink's lock
        time.sleep(0.2)
        self.assertTrue(self.thread.is_alive())
        self.assertIsNone(console.loop_dead_for())
        self.assertNotIn("制御ループでエラー", console.error or "")
        written = len(rows)
        console.torque_on()
        self.wait_until(lambda: len(rows) >= written + 5)
        self.assertTrue(self.thread.is_alive())
        self.assertTrue(rows[-1], "after the second torque ON the goals flow again")

    def test_a_tick_that_raises_does_not_end_the_loop(self):
        sink = LoopingSink()
        console = self.make(sink)
        console.torque_on()
        rows = self.count_rows(console)
        self.wait_until(lambda: len(rows) >= 3)
        sink.current_voltage = lambda: None  # the voltage guard is outside the try: None.values() raises
        self.wait_until(lambda: (console.error or "").startswith("制御ループでエラーが発生しました"))
        self.assertTrue(self.thread.is_alive())
        self.assertIsNone(console.wanted)  # the goals were dropped: nothing moves by itself
        sink.current_voltage = lambda: {joint: 12.0 for joint in ARM_JOINTS}
        written = len(rows)
        self.wait_until(lambda: len(rows) >= written + 5)  # and the hold ticks go on
        self.assertIsNone(console.loop_dead_for())
        self.assertTrue(self.thread.is_alive())

    def test_torque_on_is_refused_while_the_loop_is_down(self):
        sink = LoopingSink()
        console = self.make(sink)
        console.torque_on()
        self.stop.set()
        self.thread.join(2.0)
        time.sleep(server.ConsoleState.LOOP_DEAD_S + 0.2)
        dead_for = console.snapshot(camera_available=False)["loop_dead_s"]
        self.assertGreater(dead_for, server.ConsoleState.LOOP_DEAD_S)
        console.torque_off()
        with self.assertRaises(server.TorqueRefused) as caught:
            console.torque_on()
        self.assertIn("制御ループが止まっています", str(caught.exception))
        self.assertFalse(console.torque)

    def test_a_console_whose_loop_never_ran_is_not_refused(self):
        """The tests and the dry scripts drive `tick()` themselves."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        limits = Limits(ARM_JOINTS, path=Path(tmp.name) / "joint_limits.json")
        console = server.ConsoleState(FakeSink([0.0]), limits, "none")
        console.connected = True
        self.addCleanup(console._close_tick_log)
        self.assertIsNone(console.loop_dead_for())
        console.torque_on()
        self.assertTrue(console.torque)

    def test_the_stall_watcher_tolerates_a_freeze(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        limits = Limits(ARM_JOINTS, path=Path(tmp.name) / "joint_limits.json")
        console = server.ConsoleState(FakeSink([0.0]), limits, "none")
        console.wanted, console.targets = None, None
        console._watch_stall({joint: 0.0 for joint in ARM_JOINTS})  # must not raise


if __name__ == "__main__":
    unittest.main()
