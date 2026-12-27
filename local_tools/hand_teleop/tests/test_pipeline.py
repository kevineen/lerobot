import asyncio
import json
import os
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aiohttp import ClientSession  # noqa: E402

from landmark_server import LandmarkServer  # noqa: E402
from mapping import ARM_JOINTS, FINGERS, ArmConfig, ArmDeltaMapper, FingerSmoother, palm_features  # noqa: E402
from robot_io import NullSink  # noqa: E402
from synth import synth_hand  # noqa: E402
from teleop import HandTeleop  # noqa: E402
from wire import make_frame, parse_frame  # noqa: E402

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
PERIOD = 1 / 30


def sample(**hand):
    # 640x480 frame: the synthetic landmarks are made with the same aspect ratio
    return parse_frame(make_frame(synth_hand(aspect=640 / 480, **hand), size=(640, 480)))


def make_teleop(control="arm_hand", sink=None, **kwargs):
    sink = sink if sink is not None else NullSink()
    mapper = ArmDeltaMapper(ArmConfig.from_dict({"smooth_tau_s": 0}))
    fingers = FingerSmoother(tau_s=0.0, max_step=1.0)
    return HandTeleop(sink, mapper, fingers, control=control, **kwargs), sink


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.teleop, self.sink = make_teleop()
        self.now = 0.0

    def tick(self, hand_sample, engage=True, age_s=0.01):
        self.now += PERIOD
        return self.teleop.tick(hand_sample, engage, age_s, self.now)

    def assertCurls(self, curls, value, places=4):  # landmarks are rounded to 6 decimals on the wire
        self.assertEqual(set(curls), set(FINGERS))
        for name, curl in curls.items():
            self.assertAlmostEqual(curl, value, places=places, msg=name)

    def test_no_producer_holds(self):
        result = self.tick(None)
        self.assertEqual(result.state, "no_producer")
        self.assertIsNone(result.arm_sent)
        self.assertIsNone(result.fingers_sent)

    def test_idle_while_the_switch_is_off(self):
        result = self.tick(sample(), engage=False)
        self.assertEqual(result.state, "idle")
        self.assertIsNone(result.arm_sent)

    def test_first_engaged_tick_sends_the_current_robot_pose(self):
        self.sink.present.update(shoulder_pan=12.0, elbow_flex=-30.0)
        expected = dict(self.sink.present)
        result = self.tick(sample())
        self.assertEqual(result.state, "engaged")
        for joint, value in expected.items():
            self.assertAlmostEqual(result.arm_targets[joint], value, places=3)

    def test_hand_movement_moves_the_arm_and_the_fingers(self):
        self.tick(sample(curl=dict.fromkeys(FINGERS, 0.0)))
        result = self.tick(sample(palm=(0.6, 0.5), scale=0.12, roll=0.4, curl=dict.fromkeys(FINGERS, 1.0)))
        self.assertCurls(result.curls, 1.0)
        self.assertCurls(result.fingers_sent, 1.0)
        self.assertAlmostEqual(result.arm_targets["shoulder_pan"], 120.0 * (0.10 - 0.01), places=3)
        self.assertAlmostEqual(result.arm_targets["elbow_flex"], 120.0 * (0.20 - 0.02), places=2)
        self.assertAlmostEqual(result.arm_targets["wrist_roll"], 35.0 * (0.4 - 0.03), places=2)
        self.assertAlmostEqual(result.arm_targets["wrist_flex"], 0.0, places=3)  # gain 0: disabled
        for joint, value in result.arm_targets.items():
            self.assertAlmostEqual(result.arm_sent[joint], min(value, 2.0))  # NullSink step limit

    def test_release_holds_and_the_next_engagement_starts_from_here(self):
        self.tick(sample())
        self.tick(sample(palm=(0.6, 0.5)))
        held = dict(self.sink.present)
        self.assertEqual(self.tick(sample(palm=(0.8, 0.2)), engage=False).state, "idle")
        self.assertEqual(self.sink.present, held)
        result = self.tick(sample(palm=(0.8, 0.2)))
        self.assertEqual(result.state, "engaged")
        for joint, value in held.items():  # no jump: the new reference is where the arm is
            self.assertAlmostEqual(result.arm_targets[joint], value, places=3)

    def test_stale_holds(self):
        self.tick(sample())
        held = dict(self.sink.present)
        result = self.tick(sample(palm=(0.9, 0.1)), age_s=0.5)
        self.assertEqual(result.state, "stale")
        self.assertEqual(self.sink.present, held)

    def test_fresh_enough_frames_are_followed(self):
        self.assertEqual(self.tick(sample(), age_s=0.29).state, "engaged")

    def test_no_hand_holds(self):
        self.tick(sample())
        held = dict(self.sink.present)
        result = self.tick(parse_frame(make_frame(None)))
        self.assertEqual(result.state, "no_hand")
        self.assertEqual(self.sink.present, held)

    def test_disarmed_holds(self):
        self.tick(sample())
        held = dict(self.sink.present)
        self.teleop.disarm()
        self.assertEqual(self.tick(sample(palm=(0.2, 0.8))).state, "disarmed")
        self.assertEqual(self.sink.present, held)
        self.teleop.arm()
        self.assertEqual(self.tick(sample(palm=(0.2, 0.8))).state, "engaged")

    def test_hand_only(self):
        teleop, sink = make_teleop(control="hand")
        result = teleop.tick(sample(curl=dict.fromkeys(FINGERS, 0.5)), True, 0.01, PERIOD)
        self.assertIsNone(result.arm_sent)
        self.assertCurls(result.fingers_sent, 0.5)
        self.assertEqual(sink.present, dict.fromkeys(ARM_JOINTS, 0.0))

    def test_arm_only(self):
        teleop, sink = make_teleop(control="arm")
        result = teleop.tick(sample(), True, 0.01, PERIOD)
        self.assertIsNotNone(result.arm_sent)
        self.assertIsNone(result.fingers_sent)
        self.assertEqual(sink.fingers, dict.fromkeys(FINGERS, 0.0))

    def test_handedness_filter(self):
        teleop, _ = make_teleop(hand="left")
        self.assertEqual(teleop.tick(sample(), True, 0.01, PERIOD).state, "no_hand")
        left = parse_frame(make_frame(synth_hand(), handedness="Left"))
        self.assertEqual(teleop.tick(left, True, 0.01, 2 * PERIOD).state, "engaged")

    def test_world_landmarks_give_the_curls_when_configured(self):
        teleop, _ = make_teleop(curl_source="world")
        fist = synth_hand(curl=dict.fromkeys(FINGERS, 1.0)) * 0.1  # world landmarks are in metres
        mixed = parse_frame(make_frame(synth_hand(), world=fist))
        self.assertCurls(teleop.tick(mixed, True, 0.01, PERIOD).curls, 1.0, places=3)

    def test_falls_back_to_normalised_landmarks_without_world(self):
        teleop, _ = make_teleop(curl_source="world")
        curls = teleop.tick(sample(curl={"index": 1.0}), True, 0.01, PERIOD).curls
        self.assertAlmostEqual(curls["index"], 1.0, places=4)

    def test_the_palm_still_comes_from_the_image_with_world_landmarks(self):
        teleop, _ = make_teleop(curl_source="world")
        fist = synth_hand(curl=dict.fromkeys(FINGERS, 1.0)) * 0.1  # hand-centred: it carries no position

        def at(x):
            return parse_frame(make_frame(synth_hand(aspect=640 / 480, palm=(x, 0.5)), world=fist, size=(640, 480)))

        self.assertEqual(teleop.tick(at(0.5), True, 0.01, PERIOD).state, "engaged")
        result = teleop.tick(at(0.6), True, 0.01, 2 * PERIOD)
        self.assertAlmostEqual(result.palm.x, 0.6, places=3)
        self.assertAlmostEqual(result.arm_targets["shoulder_pan"], 120 * (0.1 - 0.01), places=4)


class BadArgumentsTest(unittest.TestCase):
    def test_rejects_unknown_control_and_source(self):
        with self.assertRaises(ValueError):
            make_teleop(control="elbow")
        with self.assertRaises(ValueError):
            make_teleop(curl_source="image")


class ServerTest(unittest.TestCase):
    def setUp(self):
        self.server = LandmarkServer("127.0.0.1", 0, WEB_DIR, status_hz=30.0)
        self.server.start()
        self.base = f"http://127.0.0.1:{self.server.port_actual}"

    def tearDown(self):
        self.server.stop()

    async def receive_of(self, ws, kind, timeout=3.0):
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            msg = await asyncio.wait_for(ws.receive(), max(deadline - time.perf_counter(), 0.01))
            if msg.type.name == "TEXT":
                data = json.loads(msg.data)
                if data.get("type") == kind:
                    return data
        self.fail(f"no {kind!r} message within {timeout}s")

    async def wait_until(self, condition, timeout=3.0):
        """Messages are handled on the server thread: give them time to land."""
        deadline = time.perf_counter() + timeout
        while not condition():
            if time.perf_counter() > deadline:
                self.fail("condition not met in time")
            await asyncio.sleep(0.01)

    def test_page_and_state_are_served(self):
        async def check():
            async with ClientSession() as session:
                async with session.get(f"{self.base}/") as response:
                    self.assertEqual(response.status, 200)
                    self.assertIn("ハンドテレオペ", await response.text())
                async with session.get(f"{self.base}/web/app.js") as response:
                    self.assertEqual(response.status, 200)
                    self.assertIn("HandLandmarker", await response.text())
                async with session.get(f"{self.base}/state") as response:
                    data = await response.json()
                self.assertIn("status", data)
                self.assertIn("stats", data)

        asyncio.run(check())

    def test_websocket_scenario(self):
        async def scenario():
            async with ClientSession() as session:
                ws = await session.ws_connect(f"{self.base}/ws")
                await ws.send_json({"type": "ping"})
                self.assertEqual((await self.receive_of(ws, "pong"))["type"], "pong")

                await ws.send_json(make_frame(synth_hand(), engage=True, src="test", t=1000))
                await self.wait_until(lambda: self.server.snapshot()[0] is not None)
                frame, engage, _, source = self.server.snapshot()
                self.assertIsNotNone(frame)
                self.assertTrue(engage)
                self.assertEqual(len(frame.hands), 1)
                self.assertEqual(source, "ws1")

                self.server.set_status({"state": "idle"})
                while (await self.receive_of(ws, "status"))["state"] != "idle":
                    pass  # skip the status messages queued before the update

                # out of order: an older frame from the same producer is dropped (not "malformed")
                await ws.send_json(make_frame(None, t=999))
                await self.wait_until(lambda: self.server.stats()["out_of_order"] == 1)
                self.assertEqual(self.server.stats()["malformed"], 0)
                self.assertEqual(len(self.server.snapshot()[0].hands), 1)

                await ws.send_str("this is not json")
                await ws.send_json({"type": "lm", "hands": [{"h": "Right", "lm": [[0.0, 0.0, 0.0]] * 5}]})
                rejected = await self.receive_of(ws, "reject")
                self.assertIn("malformed", rejected["reason"])
                await self.wait_until(lambda: self.server.stats()["malformed"] == 2)
                self.assertEqual(self.server.stats()["out_of_order"], 1)
                self.assertEqual(len(self.server.snapshot()[0].hands), 1)  # the last good frame stays

                # a second producer replaces the first one
                async with session.ws_connect(f"{self.base}/ws") as ws2:
                    closed = await asyncio.wait_for(ws.receive(), 3.0)
                    self.assertIn(closed.type.name, ("CLOSE", "CLOSED"))
                    self.assertEqual(ws.close_code, 4001)
                    await self.wait_until(lambda: self.server.snapshot()[0] is None)  # old frame gone
                    self.assertEqual(self.server.stats()["replaced"], 1)

                    await ws2.send_json(make_frame(synth_hand(), src="test", t=2000))
                    await self.wait_until(lambda: self.server.snapshot()[3] == "ws2")

                    await ws2.send_json({"type": "estop"})
                    await self.wait_until(lambda: self.server.stats()["estop"] == 1)
                    self.assertFalse(self.server.snapshot()[1])  # the switch dropped with it
                    self.assertTrue(self.server.take_estop())
                    self.assertFalse(self.server.take_estop())

                    await ws2.send_json({"type": "control", "engage": True})
                    await self.wait_until(lambda: self.server.snapshot()[1])

                await self.wait_until(lambda: self.server.snapshot()[0] is None)  # producer gone
                self.assertEqual(self.server.stats()["frames"], 2)

        asyncio.run(scenario())

    def test_server_keeps_the_latest_frame_only(self):
        async def scenario():
            async with ClientSession() as session, session.ws_connect(f"{self.base}/ws") as ws:
                for i in range(5):
                    await ws.send_json(make_frame(synth_hand(aspect=640 / 480, palm=(0.1 * i, 0.5)), t=i))
                await self.wait_until(lambda: self.server.stats()["frames"] == 5)
                frame, _, _, _ = self.server.snapshot()
                self.assertAlmostEqual(palm_features(frame.hands[0].lm, frame.aspect).x, 0.4, places=4)

        asyncio.run(scenario())


if __name__ == "__main__":
    unittest.main()
