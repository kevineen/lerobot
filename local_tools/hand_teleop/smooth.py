#!/usr/bin/env python
"""Stage 2 of the hand pipeline: time smoothing of a HandPose3D, in metres.

The joints and the wrist position go through a One-Euro filter: the cut-off frequency rises with the
speed of the hand, so a still hand is calm and a moving one is followed with little lag. The wrist
rotation is smoothed on the unit sphere (quaternion SLERP) with the same speed-adaptive blend. Euler
angles are never taken, so a wrist crossing +-180 degrees does not spin.

Pure functions: numpy only.
"""

import math
from dataclasses import replace

import numpy as np

from handpose import HandPose3D, WRIST

# The design's beta of 0.007 is per pixel, the unit of the original One-Euro demo inputs. A metre of
# workspace is about a thousand pixels, hence 7 per (m/s) here. Both are configuration values.
BETA_PER_METRE = 7.0


def alpha(cutoff_hz, dt_s: float) -> float:
    """Blend factor of a low-pass with cut-off `cutoff_hz` sampled every `dt_s`; 0 when no time passed."""
    if dt_s <= 0.0:
        return 0.0
    return 1.0 / (1.0 + 1.0 / (2.0 * math.pi * cutoff_hz * dt_s))


class OneEuroFilter:
    """Speed-adaptive low-pass along the last axis of its input (a scalar, a vector, an array)."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = BETA_PER_METRE, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff  # Hz: cut-off of a still input. Smaller is calmer and laggier
        self.beta = beta  # Hz per unit of speed: how fast the cut-off opens up when the input moves
        self.d_cutoff = d_cutoff  # Hz: low-pass on the speed estimate
        self._x_hat: np.ndarray | None = None  # filtered value
        self._dx_hat: np.ndarray | None = None  # filtered derivative
        self._x_prev: np.ndarray | None = None  # previous raw value
        self._t: float | None = None

    def reset(self) -> None:
        self._x_hat = self._dx_hat = self._x_prev = None
        self._t = None

    def __call__(self, x, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self._x_hat is None or self._t is None:
            self._x_hat, self._dx_hat, self._x_prev, self._t = x.copy(), np.zeros_like(x), x.copy(), t
            return self._x_hat.copy()
        dt_s = t - self._t
        if dt_s <= 0.0:  # same instant, or a frame out of order: nothing new
            return self._x_hat.copy()
        a_d = alpha(self.d_cutoff, dt_s)
        self._dx_hat = a_d * (x - self._x_prev) / dt_s + (1.0 - a_d) * self._dx_hat
        self._x_prev = x.copy()
        a = alpha(self.min_cutoff + self.beta * np.abs(self._dx_hat), dt_s)
        self._x_hat = a * x + (1.0 - a) * self._x_hat
        self._t = t
        return self._x_hat.copy()


def smooth_offline(times, values, min_cutoff: float = 1.0, beta: float = BETA_PER_METRE) -> np.ndarray:
    """Zero-phase smoothing of a whole track: the One-Euro filter run forwards and backwards, averaged.

    For recordings, where the future is known; the on-line filter lags by construction.
    """
    times, values = np.asarray(times, dtype=float), np.asarray(values, dtype=float)
    if len(times) < 2 or np.any(np.diff(times) <= 0.0):
        return values.copy()
    forward = OneEuroFilter(min_cutoff, beta)
    backward = OneEuroFilter(min_cutoff, beta)
    return 0.5 * (
        np.stack([forward(value, t) for value, t in zip(values, times)])
        + np.stack([backward(value, t) for value, t in zip(values[::-1], times[::-1])])[::-1]
    )


def quat_from_matrix(rotation) -> np.ndarray:
    """Unit quaternion (x, y, z, w) of a rotation matrix."""
    m = np.asarray(rotation, dtype=float)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        q = (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s
    quaternion = np.array(q)
    return quaternion / np.linalg.norm(quaternion)


def matrix_from_quat(quaternion) -> np.ndarray:
    """Rotation matrix of a unit quaternion (x, y, z, w)."""
    x, y, z, w = (float(value) for value in quaternion)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ]
    )


def slerp(q0, q1, t: float) -> np.ndarray:
    """Interpolate between two unit quaternions along the shorter arc."""
    q0, q1 = np.asarray(q0, dtype=float), np.asarray(q1, dtype=float)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:  # q and -q are the same rotation: keep to one hemisphere
        q1, dot = -q1, -dot
    if dot > 0.9995:
        result = q0 + t * (q1 - q0)
    else:
        theta0 = math.acos(dot)
        result = (math.cos(theta0 * t) - math.sin(theta0 * t) / math.tan(theta0)) * q0 + math.sin(theta0 * t) / math.sin(theta0) * q1
    return result / np.linalg.norm(result)


def rotation_between(r0, r1) -> np.ndarray:
    """The rotation that takes frame `r0` to frame `r1` (r1 @ r0.T)."""
    return np.asarray(r1, dtype=float) @ np.asarray(r0, dtype=float).T


def rotation_angle(rotation) -> float:
    """Angle of a rotation matrix, radians."""
    return math.acos(max(-1.0, min(1.0, (float(np.trace(rotation)) - 1.0) / 2.0)))


def rotation_vector(rotation) -> np.ndarray:
    """Rotation matrix as an axis-angle vector (3,), radians. The shortest representation."""
    x, y, z, w = (float(value) for value in quat_from_matrix(rotation))
    if w < 0.0:  # the short way round
        x, y, z, w = -x, -y, -z, -w
    sin_half = math.sqrt(x * x + y * y + z * z)
    if sin_half < 1e-12:
        return np.zeros(3)
    return 2.0 * math.atan2(sin_half, w) / sin_half * np.array([x, y, z])


def matrix_from_rotation_vector(vector) -> np.ndarray:
    """Rotation matrix of an axis-angle vector (3,), radians (Rodrigues)."""
    x, y, z = (float(value) for value in vector)
    angle = math.sqrt(x * x + y * y + z * z)
    if angle < 1e-12:
        return np.eye(3)
    kx, ky, kz = x / angle, y / angle, z / angle
    cross = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]])
    return np.eye(3) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * (cross @ cross)


def inverse_pose(pose) -> np.ndarray:
    """Inverse of a 4x4 rigid transform."""
    pose = np.asarray(pose, dtype=float)
    out = np.eye(4)
    out[:3, :3] = pose[:3, :3].T
    out[:3, 3] = -pose[:3, :3].T @ pose[:3, 3]
    return out


class RotationSmoother:
    """One-Euro rule for a rotation: blend toward the new rotation by SLERP, more when it turns fast."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 2.0, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff  # Hz
        self.beta = beta  # Hz per rad/s
        self.d_cutoff = d_cutoff
        self._q: np.ndarray | None = None
        self._omega = 0.0  # filtered angular speed, rad/s
        self._t: float | None = None

    def reset(self) -> None:
        self._q, self._omega, self._t = None, 0.0, None

    def __call__(self, rotation, t: float) -> np.ndarray:
        q = quat_from_matrix(rotation)
        if self._q is None or self._t is None:
            self._q, self._omega, self._t = q, 0.0, t
            return np.asarray(rotation, dtype=float).copy()
        dt_s = t - self._t
        if dt_s <= 0.0:
            return matrix_from_quat(self._q)
        if float(np.dot(q, self._q)) < 0.0:  # same rotation, other hemisphere
            q = -q
        speed = rotation_angle(rotation_between(matrix_from_quat(self._q), matrix_from_quat(q))) / dt_s
        a_d = alpha(self.d_cutoff, dt_s)
        self._omega = a_d * speed + (1.0 - a_d) * self._omega
        self._q = slerp(self._q, q, alpha(self.min_cutoff + self.beta * self._omega, dt_s))
        self._t = t
        return matrix_from_quat(self._q)


class HandPoseSmoother:
    """Stage 2 on live poses: One-Euro on the joints, SLERP on the wrist rotation. Confidences pass."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = BETA_PER_METRE, rot_min_cutoff: float = 1.0, rot_beta: float = 2.0):
        self.joints = OneEuroFilter(min_cutoff, beta)
        self.rotation = RotationSmoother(rot_min_cutoff, rot_beta)

    def reset(self) -> None:
        self.joints.reset()
        self.rotation.reset()

    def __call__(self, pose: HandPose3D) -> HandPose3D:
        joints = self.joints(pose.joints_3d, pose.timestamp)
        rotation = self.rotation(pose.wrist_rotation, pose.timestamp)
        wrist = np.eye(4)
        wrist[:3, :3], wrist[:3, 3] = rotation, joints[WRIST]
        return replace(pose, joints_3d=joints, wrist_pose=wrist)


def smooth_pose_track(poses: list[HandPose3D], min_cutoff: float = 1.0, beta: float = BETA_PER_METRE) -> list[HandPose3D]:
    """Zero-phase smoothing of a recorded track of poses (joints and wrist position)."""
    if len(poses) < 2:
        return list(poses)
    times = [pose.timestamp for pose in poses]
    joints = smooth_offline(times, np.stack([pose.joints_3d for pose in poses]), min_cutoff, beta)
    out = []
    for pose, smoothed in zip(poses, joints):
        wrist = pose.wrist_pose.copy()
        wrist[:3, 3] = smoothed[WRIST]
        out.append(replace(pose, joints_3d=smoothed, wrist_pose=wrist))
    return out
