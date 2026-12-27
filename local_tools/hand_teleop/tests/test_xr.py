import asyncio
import json
import math
import os
import shutil
import ssl
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aiohttp import ClientSession, TCPConnector  # noqa: E402
import numpy as np  # noqa: E402

from landmark_server import LandmarkServer  # noqa: E402
from mapping import ArmConfig, ArmDeltaMapper, FINGERS, FingerSmoother, finger_curls, palm_features  # noqa: E402
from robot_io import NullSink  # noqa: E402
from synth import head_pose, synth_hand, synth_xr_fist, synth_xr_joints  # noqa: E402
from teleop import HandTeleop  # noqa: E402
from wire import make_frame  # noqa: E402
from xr import (  # noqa: E402
    IMAGE_SIZE,
    NUM_XR_JOINTS,
    PALM_JOINTS,
    TIP_JOINTS,
    XR_JOINTS,
    XR_JOINT_OF_LANDMARK,
    XrConfig,
    XrConverter,
    in_floor_frame,
    is_fist,
    is_pinch,
    parse_xr,
    project,
    yaw_of,
)

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
ASPECT = IMAGE_SIZE[0] / IMAGE_SIZE[1]
HEAD = (0.0, 1.6, 0.0)


def hand_joints(**hand):
    """The WebXR joints of a synthetic hand 0.5 m in front of the headset."""
    return synth_xr_joints(synth_hand(aspect=ASPECT, **hand))


def fist_joints(**hand):
    return synth_xr_fist(hand_joints(**hand))


def reach_ratio(joints):
    """Mean distance of the fingertips from the palm centre, in palm lengths."""
    palm = joints[list(PALM_JOINTS)].mean(axis=0)
    return float(np.linalg.norm(joints[list(TIP_JOINTS)] - palm, axis=1).mean() / np.linalg.norm(palm - joints[0]))


def turned(orientation, axis, angle):
    """`orientation` (x, y, z, w) followed by a rotation of `angle` radians about `axis`."""
    ax, ay, az, aw = orientation
    half = angle / 2.0
    bx, by, bz = (math.sin(half) * value for value in axis)
    bw = math.cos(half)
    return [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]


def xr_message(right=None, left=None, yaw: float = 0.0, head=HEAD, orientation=None, t: float = 1000.0) -> dict:
    """An "xr" message, as JSON gives it back, with the given hands seen by a headset turned by `yaw`.

    The hand joints are given in the head frame (origin at the headset, -z forward).
    """
    position, turn = head_pose(yaw, head)
    hands = []
    for handedness, joints in (("right", right), ("left", left)):
        if joints is None:
            continue
        world = in_floor_frame(joints, position, yaw_of(turn))
        hands.append({"h": handedness, "j": [[round(value, 6) for value in point] for point in world]})
    message = {"type": "xr", "t": t, "src": "test", "mode": "ar", "view": [*position, *(orientation or turn)], "hands": hands}
    return json.loads(json.dumps(message))


def convert(converter, message):
    converted = converter.convert(message)
    assert converted is not None, "the message was refused"
    return converted


class JointTableTest(unittest.TestCase):
    def test_landmarks_pick_the_matching_joint(self):
        self.assertEqual(XR_JOINTS[XR_JOINT_OF_LANDMARK[0]], "wrist")
        for landmark in range(1, 21):
            finger = "thumb" if landmark <= 4 else ("index", "middle", "ring", "pinky")[(landmark - 5) // 4]
            self.assertTrue(XR_JOINTS[XR_JOINT_OF_LANDMARK[landmark]].startswith(finger + "-"), landmark)
        for landmark in (4, 8, 12, 16, 20):
            self.assertTrue(XR_JOINTS[XR_JOINT_OF_LANDMARK[landmark]].endswith("-tip"), landmark)

    def test_only_the_metacarpals_are_left_out(self):
        unused = sorted(set(range(NUM_XR_JOINTS)) - set(XR_JOINT_OF_LANDMARK))
        self.assertEqual([XR_JOINTS[joint] for joint in unused], [f"{finger}-finger-metacarpal" for finger in ("index", "middle", "ring", "pinky")])


class ProjectionTest(unittest.TestCase):
    def lm(self, message):
        hands = convert(XrConverter(), message)[0].hands
        self.assertEqual(len(hands), 1)
        return hands[0]

    def assertSameImage(self, hand: dict, **view):
        """The hand `hand` (synth_hand options) is imaged the same whatever the headset pose `view`."""
        got = palm_features(self.lm(xr_message(right=hand_joints(**hand), **view)).lm, ASPECT)
        expected = palm_features(synth_hand(aspect=ASPECT, **hand), ASPECT)
        for field in ("x", "y", "scale", "roll", "pitch"):
            self.assertAlmostEqual(getattr(got, field), getattr(expected, field), places=4, msg=field)

    def test_the_hand_is_imaged_as_if_by_a_camera(self):
        self.assertSameImage({"palm": (0.5, 0.5)})
        self.assertSameImage({"palm": (0.62, 0.41), "scale": 0.09, "roll": 0.4})
        self.assertSameImage({"palm": (0.3, 0.7), "scale": 0.12, "roll": -1.1, "pitch": 0.3, "curl": {"index": 1.0}})

    def test_normalised_landmarks_come_back_from_the_joints(self):
        original = synth_hand(aspect=ASPECT, palm=(0.6, 0.4), scale=0.1, roll=0.3)
        hand = self.lm(xr_message(right=synth_xr_joints(original)))
        self.assertAlmostEqual(float(abs(hand.lm - original).max()), 0.0, places=5)
        self.assertEqual(hand.handedness, "Right")
        self.assertEqual(convert(XrConverter(), xr_message(right=hand_joints()))[0].size, IMAGE_SIZE)

    def test_head_pitch_and_roll_do_not_move_the_hand(self):
        _, turn = head_pose(0.7)
        self.assertSameImage({"palm": (0.55, 0.45)}, yaw=0.7)
        self.assertSameImage({"palm": (0.55, 0.45)}, yaw=0.7, orientation=turned(turn, (1, 0, 0), 0.5))
        self.assertSameImage({"palm": (0.55, 0.45)}, yaw=0.7, orientation=turned(turn, (0, 0, 1), -0.4))

    def test_head_yaw_and_position_do_not_move_the_hand_either(self):
        self.assertSameImage({"palm": (0.45, 0.6)}, yaw=0.0)
        self.assertSameImage({"palm": (0.45, 0.6)}, yaw=-1.3)
        self.assertSameImage({"palm": (0.45, 0.6)}, yaw=2.2, head=(0.4, 1.45, -0.3))

    def test_world_landmarks_are_hand_centred_metres(self):
        hand = self.lm(xr_message(right=hand_joints(scale=0.1), yaw=1.0))
        self.assertAlmostEqual(float(abs(hand.world.mean(axis=0)).max()), 0.0, places=6)
        joints = hand_joints(scale=0.1)[list(XR_JOINT_OF_LANDMARK)]
        wrist_to_knuckle = math.sqrt(sum((joints[9] - joints[0]) ** 2))
        self.assertAlmostEqual(math.sqrt(sum((hand.world[9] - hand.world[0]) ** 2)), wrist_to_knuckle, places=5)

    def test_finger_curls_come_from_the_metric_joints(self):
        for curl in (0.0, 0.5, 1.0):
            hand = self.lm(xr_message(right=hand_joints(curl=dict.fromkeys(FINGERS, curl)), yaw=-0.4))
            curls = finger_curls(hand.world, 20.0, 160.0)
            for name, value in curls.items():
                self.assertAlmostEqual(value, curl, places=3, msg=f"{name} at curl {curl}")

    def test_hand_behind_or_too_close_is_unseen(self):
        joints = hand_joints()
        behind = joints.copy()
        behind[:, 2] *= -1.0
        self.assertEqual(convert(XrConverter(), xr_message(right=behind))[0].hands, [])
        close = joints.copy()
        close[:, 2] = -0.1
        self.assertEqual(convert(XrConverter(), xr_message(right=close))[0].hands, [])
        untracked = xr_message(right=joints)
        untracked["hands"][0]["j"][0] = None  # the headset gives a whole hand or none of it
        self.assertEqual(convert(XrConverter(), untracked)[0].hands, [])

    def test_project_rejects_a_point_behind_the_camera(self):
        self.assertIsNone(project([[0.0, 0.0, 0.5]]))
        self.assertIsNone(project([[0.0, 0.0, float("nan")]]))


class GestureTest(unittest.TestCase):
    def test_a_fist_whatever_the_size_of_the_hand(self):
        self.assertFalse(is_fist(hand_joints(), 0.7))
        self.assertTrue(is_fist(fist_joints(), 0.7))
        self.assertTrue(is_fist(fist_joints() * 1.3 + [0.2, -0.1, 0.0], 0.7))
        self.assertLess(reach_ratio(fist_joints()), 0.7)
        self.assertGreater(reach_ratio(hand_joints()), 1.0)

    def test_a_pinch(self):
        joints = hand_joints()
        self.assertFalse(is_pinch(joints, 0.025))
        joints[4] = joints[9] + [0.01, 0.0, 0.0]
        self.assertTrue(is_pinch(joints, 0.025))
        self.assertFalse(is_pinch(joints, 0.005))

    def test_quest_options_are_validated(self):
        self.assertEqual(XrConfig.from_dict({"engage": "other_pinch", "engage_frames": 1}).engage_frames, 1)
        for bad in ({"engage": "thumb_up"}, {"engage_frames": 0}, {"hfov_deg": 0}, {"fist_ratio": -1}, {"pinch": 0.1}):
            with self.assertRaises(ValueError, msg=bad):
                XrConfig.from_dict(bad)


class DeadManTest(unittest.TestCase):
    def converter(self, **options):
        return XrConverter(XrConfig.from_dict({"engage_frames": 3, **options}))

    def frames(self, converter, right, left, count):
        results = [convert(converter, xr_message(right=right, left=left, t=1000 + i)) for i in range(count)]
        return results[-1]

    def test_the_gesture_has_to_last(self):
        converter = self.converter()
        fist = fist_joints()
        self.assertFalse(self.frames(converter, hand_joints(), fist, 2)[1])
        sample, engage = self.frames(converter, hand_joints(), fist, 3)
        self.assertTrue(engage)
        self.assertEqual([hand.handedness for hand in sample.hands], ["Right"])  # only the hand that is followed

    def test_letting_go_releases_at_once(self):
        converter = self.converter()
        self.frames(converter, hand_joints(), fist_joints(), 5)
        sample, engage = convert(converter, xr_message(right=hand_joints(), left=hand_joints()))
        self.assertFalse(engage)
        self.assertEqual([hand.handedness for hand in sample.hands], ["Right", "Left"])  # both are reported again

    def test_losing_the_switch_hand_releases_at_once(self):
        converter = self.converter()
        self.frames(converter, hand_joints(), fist_joints(), 5)
        sample, engage = convert(converter, xr_message(right=hand_joints()))
        self.assertFalse(engage)
        self.assertEqual([hand.handedness for hand in sample.hands], ["Right"])

    def test_a_broken_gesture_starts_the_count_again(self):
        converter = self.converter()
        fist = fist_joints()
        self.frames(converter, hand_joints(), fist, 2)
        convert(converter, xr_message(right=hand_joints(), left=hand_joints()))
        self.assertFalse(self.frames(converter, hand_joints(), fist, 2)[1])
        self.assertTrue(self.frames(converter, hand_joints(), fist, 1)[1])

    def test_either_hand_can_be_the_switch(self):
        converter = self.converter()
        sample, engage = self.frames(converter, hand_joints(), fist_joints(), 3)
        self.assertTrue(engage)
        self.assertEqual([hand.handedness for hand in sample.hands], ["Right"])
        converter.reset()
        sample, engage = self.frames(converter, fist_joints(), hand_joints(), 3)
        self.assertTrue(engage)
        self.assertEqual([hand.handedness for hand in sample.hands], ["Left"])

    def test_two_fists_or_none_do_not_engage(self):
        for right, left in ((fist_joints(), fist_joints()), (hand_joints(), hand_joints())):
            self.assertFalse(self.frames(self.converter(), right, left, 5)[1])

    def test_the_followed_hand_has_to_be_in_front_of_the_headset(self):
        converter = self.converter()
        behind = hand_joints()
        behind[:, 2] *= -1.0
        sample, engage = self.frames(converter, behind, fist_joints(), 5)
        self.assertFalse(engage)
        self.assertEqual([hand.handedness for hand in sample.hands], ["Left"])  # the fist is all that can be seen

    def test_a_pinch_can_be_the_switch(self):
        pinch = hand_joints()
        pinch[4] = pinch[9] + [0.01, 0.0, 0.0]
        self.assertTrue(self.frames(self.converter(engage="other_pinch"), hand_joints(), pinch, 3)[1])
        self.assertFalse(self.frames(self.converter(engage="other_pinch"), hand_joints(), fist_joints(), 5)[1])

    def test_off_leaves_the_switch_to_someone_else(self):
        sample, engage = self.frames(self.converter(engage="off"), hand_joints(), fist_joints(), 5)
        self.assertIsNone(engage)
        self.assertEqual([hand.handedness for hand in sample.hands], ["Right", "Left"])

    def test_bad_frames_are_refused(self):
        good = xr_message(right=hand_joints(), left=fist_joints())
        self.assertIsNotNone(parse_xr(good))
        cases = {
            "no hands": {**good, "hands": None},
            "24 joints": {**good, "hands": [{**good["hands"][0], "j": good["hands"][0]["j"][:24]}]},
            "text joint": {**good, "hands": [{**good["hands"][0], "j": [["a", 0.0, 0.0]] + good["hands"][0]["j"][1:]}]},
            "not a number": {**good, "hands": [{**good["hands"][0], "j": [[float("nan"), 0.0, 0.0]] + good["hands"][0]["j"][1:]}]},
            "far away": {**good, "hands": [{**good["hands"][0], "j": [[0.0, 0.0, 50.0]] + good["hands"][0]["j"][1:]}]},
            "short view": {**good, "view": good["view"][:6]},
            "zero orientation": {**good, "view": [*good["view"][:3], 0.0, 0.0, 0.0, 0.0]},
            "unknown hand": {**good, "hands": [{**good["hands"][0], "h": "middle"}]},
            "the same hand twice": {**good, "hands": [good["hands"][0], good["hands"][0]]},
        }
        for name, message in cases.items():
            self.assertIsNone(XrConverter().convert(message), name)
        self.assertIsNone(XrConverter().convert("not an object"))

    def test_a_hand_with_a_missing_joint_only_counts_as_unseen(self):
        message = xr_message(right=hand_joints(), left=fist_joints())
        message["hands"][1]["j"][14] = None  # a fingertip the headset did not report
        sample, engage = XrConverter().convert(message)
        self.assertFalse(engage)  # a fist that is not whole is no switch


class ServerXrTest(unittest.TestCase):
    def setUp(self):
        self.server = LandmarkServer("127.0.0.1", 0, WEB_DIR, status_hz=30.0, xr=XrConverter(XrConfig.from_dict({"engage_frames": 2})))
        self.server.start()
        self.base = f"http://127.0.0.1:{self.server.port_actual}"

    def tearDown(self):
        self.server.stop()

    async def wait_until(self, condition, timeout=3.0):
        deadline = time.perf_counter() + timeout
        while not condition():
            if time.perf_counter() > deadline:
                self.fail("condition not met in time")
            await asyncio.sleep(0.01)

    def test_pages_are_served(self):
        async def check():
            async with ClientSession() as session:
                for page, text in (("/xr", "Quest 3"), ("/web/xr.js", "hand-tracking"), ("/", "ハンドテレオペ")):
                    async with session.get(f"{self.base}{page}") as response:
                        self.assertEqual(response.status, 200)
                        self.assertIn(text, await response.text())

        asyncio.run(check())

    def test_the_fist_switches_the_robot(self):
        async def scenario():
            async with ClientSession() as session, session.ws_connect(f"{self.base}/ws") as ws:
                for i in range(3):
                    await ws.send_json(xr_message(right=hand_joints(), left=fist_joints(), t=2000 + i))
                await self.wait_until(lambda: self.server.snapshot()[1])  # engaged after 2 frames
                sample, engage, _, _ = self.server.snapshot()
                self.assertTrue(engage)
                self.assertEqual([hand.handedness for hand in sample.hands], ["Right"])

                await ws.send_json(xr_message(right=hand_joints(), left=hand_joints(), t=2010))  # let go
                await self.wait_until(lambda: not self.server.snapshot()[1])

                for i in range(5):  # frames out of order are dropped, not counted as malformed
                    await ws.send_json(xr_message(right=hand_joints(), left=fist_joints(), t=1000 + i))
                await self.wait_until(lambda: self.server.stats()["out_of_order"] == 5)
                self.assertEqual(self.server.stats()["malformed"], 0)
                self.assertFalse(self.server.snapshot()[1])

                await ws.send_json({"type": "xr", "t": 3000, "view": [0, 1.6, 0, 0, 0, 0, 1], "hands": "none"})
                await self.wait_until(lambda: self.server.stats()["malformed"] == 1)

                # another producer has to make the gesture anew
                async with session.ws_connect(f"{self.base}/ws") as ws2:
                    await ws2.send_json(xr_message(right=hand_joints(), left=fist_joints(), t=4000))
                    await self.wait_until(lambda: self.server.snapshot()[3] == "ws2")
                    self.assertFalse(self.server.snapshot()[1])

        asyncio.run(scenario())

    def test_frames_are_refused_without_a_converter(self):
        server = LandmarkServer("127.0.0.1", 0, WEB_DIR, status_hz=30.0)
        reason = server.accept(xr_message(right=hand_joints()), "ws1", now=1.0)
        self.assertIn("malformed", reason)
        self.assertEqual(server.stats()["malformed"], 1)

    def test_a_timestamp_that_is_not_a_number_is_malformed(self):
        for message in ({"type": "xr", "t": "soon", "view": [0, 1.6, 0, 0, 0, 0, 1], "hands": []}, make_frame(None, t=float("nan"))):
            self.assertIn("malformed", self.server.accept(message, "ws1", now=1.0))
        self.assertEqual(self.server.stats()["malformed"], 2)


class TlsTest(unittest.TestCase):
    def setUp(self):
        openssl = shutil.which("openssl")
        if openssl is None:
            self.skipTest("openssl is not installed")
        self.tmp = tempfile.TemporaryDirectory()
        self.cert, self.key = Path(self.tmp.name) / "cert.pem", Path(self.tmp.name) / "key.pem"
        subprocess.run(
            [openssl, "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes",
             "-keyout", str(self.key), "-out", str(self.cert), "-days", "2", "-subj", "/CN=hand-teleop-test",
             "-addext", "subjectAltName=IP:127.0.0.1"],
            check=True, capture_output=True,
        )
        self.server = LandmarkServer(
            "127.0.0.1", 0, WEB_DIR, status_hz=30.0, tls_cert=str(self.cert), tls_key=str(self.key),
            xr=XrConverter(XrConfig.from_dict({"engage_frames": 2})),
        )
        self.server.start()
        self.base = f"https://127.0.0.1:{self.server.port_actual}"
        self.ssl = ssl.create_default_context(cafile=str(self.cert))

    def tearDown(self):
        self.server.stop()
        self.tmp.cleanup()

    def test_pages_and_socket_are_served_over_https(self):
        async def check():
            async with ClientSession(connector=TCPConnector(ssl=self.ssl)) as session:
                async with session.get(f"{self.base}/xr") as response:
                    self.assertEqual(response.status, 200)
                    self.assertIn("Quest 3", await response.text())
                async with session.get(f"{self.base}/web/xr.js") as response:
                    self.assertEqual(response.status, 200)
                async with session.get(f"{self.base}/state") as response:
                    self.assertIn("status", await response.json())
                async with session.ws_connect(f"{self.base}/ws") as ws:
                    await ws.send_json({"type": "ping"})
                    self.assertEqual((await self.receive_of(ws, "pong"))["type"], "pong")  # status messages come first
                    await ws.send_json(xr_message(right=hand_joints(), left=fist_joints(), t=1))
                    await ws.send_json(xr_message(right=hand_joints(), left=fist_joints(), t=2))
                    await self.receive_of(ws, "status", lambda data: self.server.snapshot()[1])

        asyncio.run(check())

    async def receive_of(self, ws, kind, done=lambda data: True, timeout=3.0):
        """The next message of `kind` for which `done` holds (messages are handled on the server thread)."""
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            msg = await asyncio.wait_for(ws.receive(), max(deadline - time.perf_counter(), 0.01))
            if msg.type.name == "TEXT":
                data = json.loads(msg.data)
                if data.get("type") == kind and done(data):
                    return data
        self.fail(f"no {kind!r} message within {timeout}s")

    def test_a_certificate_the_client_does_not_trust_is_refused(self):
        async def check():
            async with ClientSession() as session:
                with self.assertRaises(ssl.SSLError):
                    await session.get(f"{self.base}/xr", ssl=ssl.create_default_context())

        asyncio.run(check())
        self.assertEqual(self.server.scheme, "https")

    def test_a_key_without_a_certificate_is_an_error(self):
        with self.assertRaises(ValueError):
            LandmarkServer(tls_key=str(self.key))


class TeleopFromXrTest(unittest.TestCase):
    def test_the_converted_hands_drive_the_same_pipeline(self):
        sink = NullSink()
        teleop = HandTeleop(
            sink,
            ArmDeltaMapper(ArmConfig.from_dict({"smooth_tau_s": 0})),
            FingerSmoother(tau_s=0.0, max_step=1.0),
            control="arm_hand",
            curl_source="world",
        )
        converter = XrConverter(XrConfig.from_dict({"engage_frames": 1}))
        sample, engage = convert(converter, xr_message(right=hand_joints(palm=(0.5, 0.5)), left=fist_joints()))
        self.assertEqual(teleop.tick(sample, engage, 0.01, 1 / 30).state, "engaged")

        moved = hand_joints(palm=(0.6, 0.5), curl={"index": 1.0})
        sample, engage = convert(converter, xr_message(right=moved, left=fist_joints(), yaw=0.9))
        result = teleop.tick(sample, engage, 0.01, 2 / 30)
        self.assertEqual(result.state, "engaged")
        self.assertAlmostEqual(result.curls["index"], 1.0, places=3)
        self.assertAlmostEqual(result.arm_targets["shoulder_pan"], 120 * 0.1 - 0.01 * 120, places=2)
        self.assertGreater(result.arm_sent["shoulder_pan"], 0.0)


if __name__ == "__main__":
    unittest.main()
