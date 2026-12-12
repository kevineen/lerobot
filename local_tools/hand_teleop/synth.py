#!/usr/bin/env python
"""Synthetic MediaPipe-style hand landmarks, for the tests and the fake producer.

The hand is built flat in the image plane as a right palm facing the camera (thumb on +x), then
scaled, rotated and translated. Finger curls reproduce the wrist-MCP-TIP angle that
`mapping.finger_curls` measures, so a requested curl of 0 / 0.5 / 1 comes back as 0 / 0.5 / 1.
"""

import math

import numpy as np

from mapping import FINGERS, NUM_LANDMARKS, PALM_POINTS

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
