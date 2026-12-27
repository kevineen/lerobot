import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from handpose import BONES, CORE_JOINTS, HandPose3D, bone_lengths, is_rotation, pose_from_landmarks, wrist_rotation  # noqa: E402
from synth import head_pose, synth_hand, synth_xr_joints  # noqa: E402
from xr import XrConverter  # noqa: E402


def metric_hand(**kwargs) -> np.ndarray:
    """The synthetic hand as metres, wrist at the origin (10 cm from the wrist to the middle knuckle)."""
    lm = synth_hand(palm=(0.0, 0.0), **kwargs) * 0.1
    return lm - lm[0]


class WristFrameTest(unittest.TestCase):
    def test_right_handed_and_orthonormal(self):
        for roll in (0.0, 0.7, -2.0):
            rotation = wrist_rotation(metric_hand(roll=roll))
            self.assertTrue(is_rotation(rotation))

    def test_axes_follow_the_landmarks(self):
        points = metric_hand()
        rotation = wrist_rotation(points)
        y_axis = points[9] / np.linalg.norm(points[9])
        # y: the middle of the palm plane (the mean of the index and pinky knuckle directions), so it
        # points roughly along the middle finger.
        self.assertGreater(float(rotation[:, 1] @ y_axis), math.cos(math.radians(15.0)))
        np.testing.assert_allclose(rotation[:, 2], [0.0, 0.0, 1.0], atol=1e-9)  # z: the palm plane is flat here
        self.assertGreater(rotation[0, 0], 0.9)  # x: from the thumb side of the palm to the pinky side
        self.assertAlmostEqual(float(rotation[:, 0] @ rotation[:, 1]), 0.0)

    def test_degenerate_palm(self):
        points = np.zeros((21, 3))
        self.assertIsNone(wrist_rotation(points))


class PoseTest(unittest.TestCase):
    def test_build(self):
        pose = pose_from_landmarks(metric_hand(), 0.8, "Right", 12.5)
        self.assertEqual(pose.handedness, "right")
        self.assertEqual(pose.timestamp, 12.5)
        self.assertEqual(pose.joints_3d.shape, (21, 3))
        np.testing.assert_allclose(pose.joint_confidences, 0.8)
        self.assertTrue(is_rotation(pose.wrist_rotation))
        np.testing.assert_allclose(pose.wrist_position, [0.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(pose.camera_intrinsics, np.eye(3))

    def test_rejects_bad_input(self):
        self.assertIsNone(pose_from_landmarks(np.zeros((20, 3)), 1.0, "right", 0.0))
        self.assertIsNone(pose_from_landmarks(np.zeros((21, 4)), 1.0, "right", 0.0))
        bad = metric_hand()
        bad[3, 2] = np.nan
        self.assertIsNone(pose_from_landmarks(bad, 1.0, "right", 0.0))
        self.assertIsNone(pose_from_landmarks(metric_hand(), np.ones(20), "right", 0.0))
        self.assertIsNone(pose_from_landmarks(np.zeros((21, 3)), 1.0, "right", 0.0))  # degenerate palm

    def test_confidence_is_clipped(self):
        pose = pose_from_landmarks(metric_hand(), np.full(21, 1.7), "right", 0.0)
        np.testing.assert_allclose(pose.joint_confidences, 1.0)

    def test_valid_follows_the_core_joints_only(self):
        confidence = np.ones(21)
        confidence[list(CORE_JOINTS)] = 0.39
        self.assertFalse(pose_from_landmarks(metric_hand(), confidence, "right", 0.0).is_valid())
        confidence[list(CORE_JOINTS)] = 0.4
        confidence[[4, 8, 12, 16, 20]] = 0.0
        self.assertTrue(pose_from_landmarks(metric_hand(), confidence, "right", 0.0).is_valid())
        self.assertFalse(pose_from_landmarks(metric_hand(), confidence, "right", 0.0).is_valid(min_confidence=0.5))

    def test_pinch_distances(self):
        points = metric_hand()
        pose = pose_from_landmarks(points, 1.0, "right", 0.0)
        self.assertEqual(pose.pinch_distances().shape, (4,))
        self.assertTrue((pose.pinch_distances() > 0.0).all())
        points[8] = points[4]
        self.assertAlmostEqual(pose_from_landmarks(points, 1.0, "right", 0.0).pinch_distances()[0], 0.0)

    def test_bone_lengths(self):
        self.assertEqual(bone_lengths(np.zeros((21, 3))).shape, (len(BONES),))
        self.assertTrue((bone_lengths(metric_hand()) > 0.0).all())


class QuestPoseTest(unittest.TestCase):
    def test_quest_hand_comes_with_a_pose(self):
        joints = synth_xr_joints(synth_hand())
        position, orientation = head_pose()
        message = {"type": "xr", "t": 5, "src": "quest", "mode": "ar", "view": position + orientation, "hands": [{"h": "right", "j": joints.tolist()}]}
        sample = XrConverter().convert(message)[0]
        pose = sample.hands[0].pose
        self.assertIsNotNone(pose)
        self.assertEqual(pose.joints_3d.shape, (21, 3))
        self.assertEqual(pose.handedness, "right")
        self.assertTrue(pose.is_valid())
        self.assertTrue(np.isfinite(pose.wrist_pose).all())
        # The same points as the world landmarks: a pose is just the metric hand, with a frame at the wrist.
        np.testing.assert_allclose(pose.joints_3d, sample.hands[0].world, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
