#!/usr/bin/env python
"""Synthetic MediaPipe-style hand landmarks, for the tests and the fake producers.

The hand is built flat in the image plane as a right palm facing the camera (thumb on +x), then
scaled, rotated and translated. Finger curls reproduce the wrist-MCP-TIP angle that
`mapping.finger_curls` measures, so a requested curl of 0 / 0.5 / 1 comes back as 0 / 0.5 / 1.

`synth_xr_joints` puts such a hand in front of a headset, as the 25 joints WebXR reports.
"""

import math

import numpy as np

from mapping import FINGERS, NUM_LANDMARKS, PALM_POINTS
from xr import IMAGE_SIZE, NUM_XR_JOINTS, XR_JOINT_OF_LANDMARK

# name: (MCP, PIP, DIP, TIP) landmark indices.
FINGER_CHAINS = {
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
# Base and length of each finger in hand units, with wrist -> middle MCP = 1.
FINGER_BASES = {"index": (0.25, 0.92), "middle": (0.0, 1.0), "ring": (-0.25, 0.9), "pinky": (-0.42, 0.68)}
FINGER_LENGTHS = {"index": 0.95, "middle": 1.05, "ring": 0.95, "pinky": 0.7}


def _rot2(angle: float) -> np.ndarray:
    cos, sin = math.cos(angle), math.sin(angle)
    return np.array([[cos, -sin], [sin, cos]])


def synth_hand(
    curl: dict[str, float] | None = None,
    palm: tuple[float, float] = (0.5, 0.5),
    scale: float = 0.1,
    roll: float = 0.0,
    pitch: float = 0.0,
    aspect: float = 1.0,
    angle_min: float = 20.0,
    angle_max: float = 160.0,
) -> np.ndarray:
    """Return a (21, 3) array of normalised landmarks.

    curl: curl per finger in [0, 1] (the pinky follows the middle finger unless given).
    palm: where the palm centre goes, as fractions of the image width / height.
    scale: wrist -> middle MCP distance, in fractions of the image height.
    roll: rotation of the hand in the image plane, radians. pitch: tilt of the fingers toward the
    camera (>0 = fingertips away from the camera), radians.
    """
    curl = {**dict.fromkeys(FINGERS + ("pinky",), 0.0), **(curl or {})}
    curl["pinky"] = (curl or {}).get("pinky", curl["middle"])

    pts = np.zeros((NUM_LANDMARKS, 3))
    for name, (mcp, pip, dip, tip) in FINGER_CHAINS.items():
        base = np.append(FINGER_BASES[name], 0.0)
        bend = math.radians(angle_min + curl[name] * (angle_max - angle_min))
        # "Straight" is the wrist -> MCP direction, so the angle at the MCP is exactly 180 - bend.
        direction = np.append(_rot2(bend) @ base[:2] / np.linalg.norm(base[:2]), 0.0)
        pts[mcp] = base
        pts[pip] = base + 0.45 * FINGER_LENGTHS[name] * direction
        pts[dip] = base + 0.8 * FINGER_LENGTHS[name] * direction
        pts[tip] = base + FINGER_LENGTHS[name] * direction

    # Thumb: CMC (1) and MCP (2) are fixed, the angle at the IP joint (3) follows the thumb curl.
    mcp_to_ip = np.array([0.6, 0.8, 0.0])
    bend = math.radians(angle_min + curl["thumb"] * (angle_max - angle_min))
    pts[1] = (0.3, 0.2, 0.0)
    pts[2] = (0.55, 0.45, 0.0)
    pts[3] = pts[2] + 0.3 * mcp_to_ip
    pts[4] = pts[3] + 0.35 * np.append(_rot2(-bend) @ mcp_to_ip[:2], 0.0)

    flat = pts[:, :2] - pts[list(PALM_POINTS), :2].mean(axis=0)
    flat = flat @ _rot2(roll).T
    pts[:, 0] = palm[0] + scale * flat[:, 0] / aspect
    pts[:, 1] = palm[1] + scale * flat[:, 1]
    pts[:, 2] = scale * math.tan(pitch) * flat[:, 1] / aspect
    return pts


# A right hand in metres, in its own wrist frame: x toward the thumb, y toward the fingers, z out of
# the palm. name: knuckle position and the lengths of its three segments.
METRIC_KNUCKLES = {"index": (0.025, 0.090, 0.0), "middle": (0.0, 0.095, 0.0), "ring": (-0.025, 0.090, 0.0), "pinky": (-0.025, 0.090, 0.0)}
METRIC_SEGMENTS = {"index": (0.044, 0.026, 0.017), "middle": (0.048, 0.030, 0.019), "ring": (0.045, 0.028, 0.018), "pinky": (0.035, 0.020, 0.015)}


def metric_hand(curl: float = 0.0, thumb: float = 0.0) -> np.ndarray:
    """Return a (21, 3) right hand in metres, in its wrist frame.

    x points toward the thumb, y toward the fingers, z out of the palm. The fingers bend the way real
    ones do, toward the palm (+z): `curl` 0 is straight, 1 is closed. `thumb` 0 is the thumb at rest,
    1 is its tip on the index tip (a pinch). Unlike `synth_hand`, this hand can be turned into a
    HandPose3D and followed by retargeting (see retarget/).
    """
    points = np.zeros((NUM_LANDMARKS, 3))
    for name, (mcp, pip, dip, tip) in FINGER_CHAINS.items():
        position, angle = np.array(METRIC_KNUCKLES[name]), 0.0
        points[mcp] = position
        bends = (10.0 + 80.0 * curl, 5.0 + 95.0 * curl, 5.0 + 40.0 * curl)
        for joint, length, bend in zip((pip, dip, tip), METRIC_SEGMENTS[name], bends, strict=True):
            angle += math.radians(bend)
            position = position + length * np.array([0.0, math.cos(angle), math.sin(angle)])
            points[joint] = position
    rest = np.array([[0.020, 0.030, 0.010], [0.048, 0.045, 0.0], [0.065, 0.060, -0.005], [0.080, 0.075, -0.010]])
    opposed = np.array([rest[0], [0.045, 0.050, 0.020], [0.040, 0.072, 0.036], points[FINGER_CHAINS["index"][3]] + [0.004, 0.0, 0.004]])
    points[1:5] = rest + thumb * (opposed - rest)
    return points


def synth_xr_joints(lm, depth: float = 0.5, hfov_deg: float = 90.0) -> np.ndarray:
    """Return the (25, 3) WebXR joints, in metres, of a hand whose normalised landmarks are `lm`.

    The hand is put with its wrist `depth` metres in front of a headset that sits at the origin looking
    down -z (x to its right, y up), so `xr.project()` maps it back to `lm`: x and y exactly, z up to the
    depth of the wrist, which is the origin of MediaPipe's z. The metacarpal joints, which MediaPipe has
    no landmark for, sit 40 % of the way from the wrist to the knuckle.
    """
    lm = np.asarray(lm, dtype=float)
    scale = 2.0 * math.tan(math.radians(hfov_deg) / 2.0)
    width, height = IMAGE_SIZE
    depth = depth * (1.0 + (lm[:, 2] - lm[0, 2]) * scale)  # xr.project(): z = (depth - depth_wrist) / (depth_wrist * scale)
    points = np.stack(
        [(lm[:, 0] - 0.5) * scale * depth, -(lm[:, 1] - 0.5) * scale * (height / width) * depth, -depth], axis=1
    )
    joints = np.full((NUM_XR_JOINTS, 3), np.nan)
    joints[list(XR_JOINT_OF_LANDMARK)] = points
    for joint in (5, 10, 15, 20):  # metacarpal, the proximal joint right after it is the knuckle
        joints[joint] = joints[0] + 0.4 * (joints[joint + 1] - joints[0])
    return joints


def synth_xr_fist(joints) -> np.ndarray:
    """Return the same hand with the four fingers folded into the palm, the way a real fist closes.

    `synth_hand` curls its fingers in the image plane, which puts the fingertips next to the palm
    rather than against it, so a fist made that way does not look like one to `xr.is_fist()`.
    """
    joints = np.array(joints, dtype=float)
    palm = joints[[0, 6, 11, 16, 21]].mean(axis=0)
    palm_length = float(np.linalg.norm(palm - joints[0]))
    normal = np.cross(joints[6] - joints[0], joints[16] - joints[0])  # the palm faces along this
    normal /= np.linalg.norm(normal)
    for proximal in (6, 11, 16, 21):
        knuckle = joints[proximal]
        toward = (knuckle - palm) / np.linalg.norm(knuckle - palm)
        folded = palm + 0.35 * palm_length * toward - 0.2 * palm_length * normal
        joints[proximal + 1] = knuckle + 0.5 * (folded - knuckle) + 0.3 * palm_length * normal
        joints[proximal + 2] = knuckle + 0.85 * (folded - knuckle)
        joints[proximal + 3] = folded
    return joints


def head_pose(yaw: float = 0.0, position=(0.0, 1.6, 0.0)) -> tuple[list[float], list[float]]:
    """A headset pose for the "view" field of an "xr" message: metres and a quaternion (x, y, z, w)."""
    return [float(value) for value in position], [0.0, math.sin(yaw / 2.0), 0.0, math.cos(yaw / 2.0)]
