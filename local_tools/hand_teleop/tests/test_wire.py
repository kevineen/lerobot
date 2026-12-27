import json
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from handpose import is_rotation, pose_from_landmarks  # noqa: E402
from landmark_server import LandmarkServer  # noqa: E402
from synth import synth_hand  # noqa: E402
from wire import HandData, make_frame, make_pose_frame, parse_frame, parse_pose_frame, select_hand  # noqa: E402


def roundtrip(frame):
    return parse_frame(json.loads(json.dumps(frame)))


def sample_pose():
    """A right hand half a metre in front of a camera, wrist at (0, 0, 0.5)."""
    lm = synth_hand(palm=(0.0, 0.0)) * 0.1
    return pose_from_landmarks(lm - lm[0] + [0.0, 0.0, 0.5], 0.9, "right", 0.0)


class FrameTest(unittest.TestCase):
    def test_roundtrip(self):
        lm = synth_hand()
        frame = make_frame(lm, engage=True, handedness="Left", score=0.7, world=lm * 0.1, size=(640, 480), t=5)
        sample = roundtrip(frame)
        self.assertIsNotNone(sample)
        self.assertEqual(len(sample.hands), 1)
        hand = sample.hands[0]
        self.assertEqual(hand.lm.shape, (21, 3))
        self.assertAlmostEqual(float(abs(hand.lm - lm).max()), 0.0, places=5)
        self.assertIsNotNone(hand.world)
        self.assertEqual(hand.handedness, "Left")
        self.assertAlmostEqual(hand.score, 0.7)
        self.assertEqual(sample.size, (640.0, 480.0))
        self.assertAlmostEqual(sample.aspect, 4 / 3)

    def test_frame_without_a_hand(self):
        sample = roundtrip(make_frame(None))
        self.assertEqual(sample.hands, [])
        self.assertEqual(sample.aspect, 1.0)

    def test_single_hand_only(self):
        sample = roundtrip(make_frame(synth_hand()))
        self.assertEqual(len(sample.hands), 1)


class MalformedFrameTest(unittest.TestCase):
    def assertRejected(self, msg):
        self.assertIsNone(parse_frame(msg))

    def test_wrong_landmark_count(self):
        msg = make_frame([[0.0, 0.0, 0.0]] * 20)
        self.assertRejected(msg)
        msg["hands"][0]["lm"] = [[0.0, 0.0, 0.0]] * 22
        self.assertRejected(msg)

    def test_non_numeric_and_non_finite(self):
        for bad in (["a", 0.0, 0.0], [None, 0.0, 0.0], [float("nan"), 0.0, 0.0], [float("inf"), 0.0, 0.0]):
            msg = make_frame([[0.0, 0.0, 0.0]] * 21)
            msg["hands"][0]["lm"][7] = bad
            self.assertRejected(msg)

    def test_out_of_range_coordinates(self):
        self.assertRejected(make_frame([[9.0, 0.0, 0.0]] * 21))
        self.assertRejected(make_frame([[0.0, 0.0, 0.0]] * 20 + [[0.0, 0.0, -5.0]]))

    def test_bad_hand_envelope(self):
        self.assertRejected({"type": "lm", "hands": ["nope"]})
        self.assertRejected({"type": "lm", "hands": [{"h": 3, "lm": [[0.0, 0.0, 0.0]] * 21}]})
        self.assertRejected({"type": "lm", "hands": [{"h": "Right", "s": "x", "lm": [[0.0, 0.0, 0.0]] * 21}]})
        self.assertRejected({"type": "lm", "hands": [{"h": "Right", "lm": "nope"}]})

    def test_bad_world_landmarks_reject_the_hand(self):
        msg = make_frame([[0.0, 0.0, 0.0]] * 21, world=[[0.0, 0.0, 0.0]] * 5)
        self.assertRejected(msg)

    def test_bad_size(self):
        msg = make_frame([[0.0, 0.0, 0.0]] * 21)
        msg["size"] = [640, "480"]
        self.assertRejected(msg)
        msg["size"] = [640]
        self.assertRejected(msg)

    def test_missing_hands_key(self):
        self.assertRejected({"type": "lm"})


class SelectHandTest(unittest.TestCase):
    def setUp(self):
        self.right = HandData(None, None, "Right", 0.6)
        self.left = HandData(None, None, "Left", 0.9)

    def test_no_hand(self):
        self.assertIsNone(select_hand([], "any"))

    def test_preferred_handedness(self):
        self.assertIs(select_hand([self.right, self.left], "left"), self.left)
        self.assertIs(select_hand([self.right, self.left], "right"), self.right)

    def test_preferred_handedness_not_seen(self):
        self.assertIsNone(select_hand([self.right], "left"))

    def test_any_takes_the_most_confident(self):
        self.assertIs(select_hand([self.right, self.left], "any"), self.left)


class PoseFrameTest(unittest.TestCase):
    def test_roundtrip(self):
        frame = make_pose_frame(sample_pose(), engage=True, src="rgbd", size=(640, 480), t=5)
        self.assertEqual(frame["type"], "pose")
        sample = parse_pose_frame(json.loads(json.dumps(frame)))
        self.assertIsNotNone(sample)
        hand = sample.hands[0]
        self.assertIsNone(hand.lm)
        self.assertEqual(hand.handedness, "Right")
        self.assertAlmostEqual(hand.score, 0.9, places=4)
        pose = hand.pose
        self.assertEqual(pose.handedness, "right")
        np.testing.assert_allclose(pose.joints_3d, sample_pose().joints_3d, atol=1e-6)
        np.testing.assert_allclose(pose.joint_confidences, sample_pose().joint_confidences, atol=1e-4)
        np.testing.assert_allclose(pose.wrist_pose, sample_pose().wrist_pose, atol=1e-5)
        np.testing.assert_allclose(pose.camera_intrinsics, sample_pose().camera_intrinsics, atol=1e-4)
        self.assertEqual(sample.size, (640.0, 480.0))

    def test_minimal_entry(self):
        """Only joints and a label: the wrist frame and the intrinsics are derived, the score is the confidence."""
        frame = make_pose_frame(None)
        frame["hands"] = [{"h": "right", "s": 0.5, "j": sample_pose().joints_3d.tolist()}]
        pose = parse_pose_frame(frame).hands[0].pose
        np.testing.assert_allclose(pose.joint_confidences, 0.5)
        self.assertTrue(is_rotation(pose.wrist_rotation))
        np.testing.assert_allclose(pose.camera_intrinsics, np.eye(3))

    def test_frame_without_a_hand(self):
        frame = make_pose_frame(None)
        self.assertEqual(parse_pose_frame(frame).hands, [])


class MalformedPoseFrameTest(unittest.TestCase):
    def assertRejected(self, msg):
        self.assertIsNone(parse_pose_frame(msg))

    def frame(self, **changes):
        frame = make_pose_frame(sample_pose())
        frame["hands"][0].update(changes)
        return frame

    def test_joints(self):
        self.assertRejected(self.frame(j=[[0.0, 0.0, 0.0]] * 20))
        self.assertRejected(self.frame(j=[[0.0, 0.0, 3.0]] * 21))  # 3 m: beyond POSE_LIMIT
        self.assertRejected(self.frame(j=[[0.0, 0.0, np.nan]] * 21))
        self.assertRejected(self.frame(j="nope"))

    def test_wrist_frame(self):
        pose = sample_pose()
        self.assertRejected(self.frame(w=(pose.wrist_pose * 2.0).tolist()))  # not a rotation
        wrist = pose.wrist_pose.copy()
        wrist[3] = [0.0, 0.0, 0.0, 2.0]
        self.assertRejected(self.frame(w=wrist.tolist()))
        self.assertRejected(self.frame(w=np.eye(3).tolist()))

    def test_confidences(self):
        self.assertRejected(self.frame(c=[0.5] * 20))
        self.assertRejected(self.frame(c=[1.5] * 21))
        self.assertRejected(self.frame(c=[-0.1] * 21))
        self.assertRejected(self.frame(c="x"))

    def test_intrinsics(self):
        self.assertRejected(self.frame(k=np.eye(3, 4).tolist()))
        self.assertRejected(self.frame(k=[[1.0, 0.0, 0.0]] * 2))

    def test_envelope(self):
        self.assertRejected({"type": "pose"})
        self.assertRejected({"type": "pose", "hands": ["nope"]})
        self.assertRejected({"type": "pose", "hands": [{"h": 3, "j": sample_pose().joints_3d.tolist()}]})
        frame = make_pose_frame(sample_pose())
        frame["size"] = [640]
        self.assertRejected(frame)


class ServerPoseTest(unittest.TestCase):
    def test_pose_frame_is_kept_and_stamped_with_the_server_clock(self):
        server = LandmarkServer(port=0)
        self.assertIsNone(server.accept(make_pose_frame(sample_pose(), engage=True), "ws", now=10.0))
        sample, engage, t_recv, _ = server.snapshot()
        self.assertTrue(engage)
        self.assertEqual(t_recv, 10.0)
        self.assertEqual(sample.hands[0].pose.timestamp, 10.0)
        self.assertIsNone(server.accept(make_pose_frame(None), "ws", now=10.1))  # the hand went away
        self.assertEqual(server.snapshot()[0].hands, [])

    def test_malformed_pose_is_rejected(self):
        server = LandmarkServer(port=0)
        frame = make_pose_frame(sample_pose())
        frame["hands"][0]["j"] = [[0.0, 0.0, 0.0]] * 20
        self.assertEqual(server.accept(frame, "ws", now=10.0), "malformed pose frame")
        self.assertIsNone(server.snapshot()[0])


if __name__ == "__main__":
    unittest.main()
