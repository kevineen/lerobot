import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from handpose import is_rotation, pose_from_landmarks  # noqa: E402
from smooth import (  # noqa: E402
    OneEuroFilter,
    RotationSmoother,
    alpha,
    matrix_from_quat,
    quat_from_matrix,
    rotation_angle,
    smooth_offline,
    smooth_pose_track,
    slerp,
)
from synth import synth_hand  # noqa: E402

DT = 1.0 / 30.0


def metric_hand(shift=(0.0, 0.0, 0.0), t: float = 0.0):
    lm = synth_hand(palm=(0.0, 0.0)) * 0.1
    return pose_from_landmarks(lm - lm[0] + np.asarray(shift), 0.9, "right", t)


def random_rotation(rng) -> np.ndarray:
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = rng.uniform(-math.pi, math.pi)
    return matrix_from_quat(np.append(axis * math.sin(angle / 2.0), math.cos(angle / 2.0)))


class AlphaTest(unittest.TestCase):
    def test_formula(self):
        self.assertAlmostEqual(alpha(1.0, 1.0 / (2.0 * math.pi)), 0.5)
        self.assertAlmostEqual(alpha(2.0, 1.0 / (4.0 * math.pi)), 0.5)
        self.assertEqual(alpha(1.0, 0.0), 0.0)


class OneEuroTest(unittest.TestCase):
    def test_first_sample_passes_through(self):
        f = OneEuroFilter()
        np.testing.assert_allclose(f(np.ones((21, 3)), 0.0), 1.0)

    def test_out_of_order_time_holds(self):
        f = OneEuroFilter()
        f(0.0, 1.0)
        out = f(1.0, 1.0)  # same instant
        np.testing.assert_allclose(out, 0.0)
        out = f(1.0, 0.5)  # older: dropped
        np.testing.assert_allclose(out, 0.0)

    def test_a_still_hand_is_calmed(self):
        rng = np.random.default_rng(0)
        noise = rng.normal(0.0, 1e-3, size=(300, 21, 3))
        f = OneEuroFilter()
        out = np.stack([f(noise[i], i * DT) for i in range(len(noise))])
        self.assertLess(np.std(out[-150:]), 0.6 * np.std(noise[-150:]))

    def test_a_moving_hand_is_followed_with_less_lag(self):
        times = np.arange(60) * DT
        ramp = 0.5 + 1.0 * times  # 1 m/s
        adaptive = OneEuroFilter()
        fixed = OneEuroFilter(beta=0.0)  # the same filter with its cut-off stuck at min_cutoff
        for value, t in zip(ramp, times):
            lag_adaptive = value - float(adaptive(value, t))
            lag_fixed = value - float(fixed(value, t))
        self.assertLess(abs(lag_adaptive), 0.05)
        self.assertLess(abs(lag_adaptive), abs(lag_fixed) / 3.0)

    def test_reset(self):
        f = OneEuroFilter()
        f(1.0, 0.0)
        f.reset()
        np.testing.assert_allclose(f(5.0, 0.1), 5.0)


class QuaternionTest(unittest.TestCase):
    def test_roundtrip(self):
        rng = np.random.default_rng(1)
        for _ in range(50):
            rotation = random_rotation(rng)
            np.testing.assert_allclose(matrix_from_quat(quat_from_matrix(rotation)), rotation, atol=1e-9)
        for axis in np.eye(3):  # 180 degrees, where the naive trace formula divides by zero
            rotation = matrix_from_quat(np.append(axis, 0.0))
            np.testing.assert_allclose(matrix_from_quat(quat_from_matrix(rotation)), rotation, atol=1e-9)

    def test_slerp(self):
        q0 = np.array([0.0, 0.0, 0.0, 1.0])
        q90 = np.array([0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)])
        np.testing.assert_allclose(slerp(q0, q90, 0.0), q0)
        np.testing.assert_allclose(slerp(q0, q90, 1.0), q90)
        np.testing.assert_allclose(slerp(q0, q90, 0.5), slerp(q0, -q90, 0.5))  # the other hemisphere is the same rotation
        self.assertAlmostEqual(rotation_angle(matrix_from_quat(slerp(q0, q90, 0.5))), math.pi / 4.0)


class RotationSmootherTest(unittest.TestCase):
    def test_output_stays_a_rotation_and_moves_toward_the_target(self):
        f = RotationSmoother()
        start = np.eye(3)
        target = matrix_from_quat([0.0, 0.0, math.sin(math.radians(5.0)), math.cos(math.radians(5.0))])
        out = f(start, 0.0)
        np.testing.assert_allclose(out, start)
        for i in range(1, 60):
            out = f(target, i * DT)
        self.assertTrue(is_rotation(out))
        self.assertLess(rotation_angle(out.T @ target), math.radians(1.0))

    def test_turns_through_the_short_arc(self):
        """A wrist that flips by 180 degrees must not be unwound the long way round."""
        f = RotationSmoother()
        flipped = matrix_from_quat([0.0, 0.0, 1.0, 0.0])
        f(np.eye(3), 0.0)
        angles = [rotation_angle(f(flipped, i * DT)) for i in range(1, 30)]
        self.assertLess(max(angles), math.pi + 1e-6)
        self.assertLess(rotation_angle(f(flipped, 30 * DT).T @ flipped), math.radians(5.0))

    def test_out_of_order_time_holds(self):
        f = RotationSmoother()
        f(np.eye(3), 1.0)
        before = f(matrix_from_quat([0.0, 0.0, 0.5, math.sqrt(0.75)]), 1.0)
        np.testing.assert_allclose(before, np.eye(3))


class HandPoseTrackTest(unittest.TestCase):
    def test_smoother_keeps_everything_but_the_geometry(self):
        from smooth import HandPoseSmoother

        smoother = HandPoseSmoother()
        first = smoother(metric_hand(t=0.0))
        np.testing.assert_allclose(first.joints_3d, metric_hand(t=0.0).joints_3d)
        moved = metric_hand(shift=(0.02, 0.0, 0.0), t=DT)
        out = smoother(moved)
        self.assertEqual(out.timestamp, moved.timestamp)
        self.assertEqual(out.handedness, moved.handedness)
        np.testing.assert_allclose(out.joint_confidences, moved.joint_confidences)
        self.assertTrue(is_rotation(out.wrist_rotation))
        step = np.abs(out.joints_3d - first.joints_3d).max()
        self.assertGreater(step, 0.0)
        self.assertLess(step, 0.02)

    def test_offline_has_no_lag_at_the_end_of_a_track(self):
        times = np.arange(90) * DT
        poses = [metric_hand(shift=(1.0 * t, 0.0, 0.0), t=t) for t in times]
        online = OneEuroFilter()
        for pose in poses:
            online_lag = pose.joints_3d[0, 0] - online(pose.joints_3d[0], pose.timestamp)[0]
        offline = smooth_pose_track(poses)
        offline_lag = poses[-1].joints_3d[0, 0] - offline[-1].joints_3d[0, 0]
        self.assertLess(abs(offline_lag), abs(online_lag))
        self.assertEqual(len(offline), len(poses))
        self.assertEqual(offline[0].timestamp, poses[0].timestamp)

    def test_offline_rejects_short_or_unordered_tracks(self):
        poses = [metric_hand(t=0.0)]
        self.assertEqual(smooth_pose_track(poses), poses)
        values = np.array([[1.0], [2.0], [3.0]])
        np.testing.assert_allclose(smooth_offline([0.0, 0.0, 1.0], values), values)


if __name__ == "__main__":
    unittest.main()
