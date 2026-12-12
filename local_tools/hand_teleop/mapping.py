#!/usr/bin/env python
"""Hand landmarks -> robot targets. Pure functions: no robot, network or lerobot imports.

Fingers (AmazingHand): every finger gets a "curl" in [0, 1] (0 = open, 1 = closed) from the angle
wrist-MCP-TIP, the same formula as the Seeed wiki demo.

Arm (SO-102): delta mapping. When teleoperation is engaged, the current hand pose and the current
arm joints become the reference. The hand's movement relative to that reference is scaled by a
per-axis gain and added to the reference joints.

Usage from the other modules:
    curls = finger_curls(hand.lm, 20.0, 160.0)
    palm = palm_features(hand.lm, aspect=4 / 3)
    mapper = ArmDeltaMapper(ArmConfig.from_dict(cfg["arm"]))
    mapper.engage(palm, robot.current_joints())
    targets = mapper.update(palm, dt_s)
"""

import math
from dataclasses import dataclass, field, fields, replace

import numpy as np

# MediaPipe hand landmark indices.
WRIST = 0
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_TIP = 12
RING_MCP = 13
RING_TIP = 16
PINKY_MCP = 17
NUM_LANDMARKS = 21

PALM_POINTS = (0, 5, 9, 13, 17)
# (a, b, c): angle at b, as in the Seeed wiki demo. The thumb bends at its IP joint instead.
FINGER_TRIPLETS = {
    "index": (WRIST, INDEX_MCP, INDEX_TIP),
    "middle": (WRIST, MIDDLE_MCP, MIDDLE_TIP),
    "ring": (WRIST, RING_MCP, RING_TIP),
    "thumb": (2, THUMB_IP, THUMB_TIP),
}
FINGERS = tuple(FINGER_TRIPLETS)  # AmazingHand servo pairs: (1,2) (3,4) (5,6) (7,8)

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
JOINT_MIN, JOINT_MAX = -100.0, 100.0  # lerobot RANGE_M100_100 normalisation

# Arm axis -> hand movement it follows -> joint it drives.
AXIS_JOINT = {
    "pan": "shoulder_pan",  # palm moves left / right
    "lift": "shoulder_lift",  # palm moves up / down
    "reach": "elbow_flex",  # hand gets bigger (nearer the camera) / smaller
    "pitch": "wrist_flex",  # hand tilts toward / away from the camera
    "roll": "wrist_roll",  # hand rotates in the image
}


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(value, high))


def wrap_pi(angle: float) -> float:
    """Fold an angle difference into (-pi, pi]."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


def joint_angle_deg(a, b, c) -> float:
    """Angle at b between the vectors b->a and b->c, in degrees (180 for degenerate points)."""
    v1, v2 = np.asarray(a, dtype=float) - b, np.asarray(c, dtype=float) - b
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 180.0
    cos = clamp(float(np.dot(v1, v2) / (n1 * n2)), -1.0, 1.0)
    return math.degrees(math.acos(cos))


def finger_curls(points, angle_min: float = 20.0, angle_max: float = 160.0, aspect: float = 1.0) -> dict[str, float]:
    """Curl of each finger in [0, 1].

    `angle_min` / `angle_max` are the "bend" angles (180 - wrist-MCP-TIP angle, in degrees) that
    count as fully open and fully closed. `aspect` (image width / height) rescales the normalised
    landmarks to a square frame, as in `palm_features`; leave it at 1 for world landmarks.
    """
    lm = np.asarray(points, dtype=float) * np.array([aspect, 1.0, aspect])
    curls = {}
    for name, (a, b, c) in FINGER_TRIPLETS.items():
        bend = 180.0 - joint_angle_deg(lm[a], lm[b], lm[c])  # ~0 extended, ~160+ flexed
        curls[name] = clamp((bend - angle_min) / (angle_max - angle_min), 0.0, 1.0)
    return curls


@dataclass
class PalmFeatures:
    x: float  # palm centre, fraction of the image width
    y: float  # palm centre, fraction of the image height
    scale: float  # wrist -> middle MCP distance in a square frame: grows when the hand nears the camera
    roll: float  # index MCP -> pinky MCP direction in the image, radians
    pitch: float  # tilt of the hand plane away from the camera (z of the middle MCP), radians


def palm_features(points, aspect: float = 1.0) -> PalmFeatures:
    """Position, size and orientation of the palm from the normalised landmarks.

    `aspect` is the image width / height. x and z are normalised by the image width and y by its
    height, so x and z are rescaled to a square frame for the geometric measures.
    """
    lm = np.asarray(points, dtype=float)
    square = lm * np.array([aspect, 1.0, aspect])
    palm = lm[list(PALM_POINTS), :2].mean(axis=0)
    hand = square[MIDDLE_MCP] - square[WRIST]
    across = square[PINKY_MCP] - square[INDEX_MCP]
    return PalmFeatures(
        x=float(palm[0]),
        y=float(palm[1]),
        scale=float(np.linalg.norm(hand[:2])),
        roll=float(math.atan2(across[1], across[0])),
        pitch=float(math.atan2(hand[2], float(np.linalg.norm(hand[:2])))),
    )


def apply_deadzone(value: float, deadzone: float) -> float:
    if abs(value) <= deadzone:
        return 0.0
    return value - math.copysign(deadzone, value)


@dataclass
class AxisConfig:
    gain: float = 0.0  # joint units (of the -100..100 range) per unit of hand movement
    sign: float = 1.0  # +1 / -1, flip when the joint moves the wrong way
    max_delta: float = 30.0  # largest offset from the reference joint, in joint units
    deadzone: float = 0.0  # hand movement ignored, in the input unit of the axis

    @classmethod
    def from_dict(cls, data: dict) -> dict:
        """Validate the options given for one axis; unknown keys are typos, so they are an error."""
        data = dict(data or {})
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown arm axis option(s): {sorted(unknown)}")
        return data


@dataclass
class ArmConfig:
    pan: AxisConfig = field(default_factory=lambda: AxisConfig(gain=120.0, max_delta=40.0, deadzone=0.01))
    lift: AxisConfig = field(default_factory=lambda: AxisConfig(gain=120.0, max_delta=30.0, deadzone=0.01))
    reach: AxisConfig = field(default_factory=lambda: AxisConfig(gain=120.0, max_delta=30.0, deadzone=0.02))
    pitch: AxisConfig = field(default_factory=lambda: AxisConfig(gain=0.0, max_delta=20.0, deadzone=0.05))
    roll: AxisConfig = field(default_factory=lambda: AxisConfig(gain=35.0, max_delta=40.0, deadzone=0.03))
    smooth_tau_s: float = 0.10  # time constant of the low-pass on the joint targets (0 = off)

    @classmethod
    def from_dict(cls, data: dict) -> "ArmConfig":
        data = dict(data or {})
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown arm option(s): {sorted(unknown)}")
        # Options left out keep the defaults of that axis.
        defaults = cls()
        for axis in AXIS_JOINT:
            if axis in data:
                data[axis] = replace(getattr(defaults, axis), **AxisConfig.from_dict(data[axis]))
        return cls(**data)


class ArmDeltaMapper:
    """Joint targets from the hand pose, relative to the pose captured by `engage()`."""

    def __init__(self, config: ArmConfig):
        self.config = config
        self._ref: PalmFeatures | None = None
        self._q0: dict[str, float] = {}
        self._smooth: dict[str, float] = {}

    @property
    def engaged(self) -> bool:
        return self._ref is not None

    def reset(self) -> None:
        """Drop the reference: the next `engage()` captures a new one, so the arm does not jump."""
        self._ref = None

    def engage(self, palm: PalmFeatures, joints: dict[str, float]) -> None:
        self._ref = palm
        self._q0 = {joint: float(joints[joint]) for joint in ARM_JOINTS}
        self._smooth = dict(self._q0)

    def _offset(self, axis: str, palm: PalmFeatures) -> float:
        ref = self._ref
        if axis == "pan":
            return palm.x - ref.x
        if axis == "lift":
            return palm.y - ref.y
        if axis == "reach":
            return palm.scale / max(ref.scale, 1e-6) - 1.0
        if axis == "pitch":
            return wrap_pi(palm.pitch - ref.pitch)
        return wrap_pi(palm.roll - ref.roll)

    def update(self, palm: PalmFeatures, dt_s: float) -> dict[str, float] | None:
        """Smoothed joint targets, or None while not engaged."""
        if self._ref is None:
            return None
        raw = {}
        for axis, joint in AXIS_JOINT.items():
            cfg = getattr(self.config, axis)
            value = apply_deadzone(self._offset(axis, palm), cfg.deadzone)
            delta = clamp(cfg.sign * cfg.gain * value, -cfg.max_delta, cfg.max_delta)
            raw[joint] = clamp(self._q0[joint] + delta, JOINT_MIN, JOINT_MAX)

        tau = self.config.smooth_tau_s
        alpha = 1.0 - math.exp(-dt_s / tau) if tau > 0 and dt_s > 0 else 1.0
        for joint in ARM_JOINTS:
            self._smooth[joint] += alpha * (raw[joint] - self._smooth[joint])
        return dict(self._smooth)


class FingerSmoother:
    """Low-pass and slew limit on the finger curls, so a jumping detection does not snap the hand."""

    def __init__(self, tau_s: float = 0.08, max_step: float = 0.12):
        self.tau_s = tau_s
        self.max_step = max_step  # max change per control tick at 30 Hz
        self._values: dict[str, float] = {}

    def reset(self, curls: dict[str, float]) -> None:
        self._values = {name: float(curls[name]) for name in FINGERS}

    def update(self, curls: dict[str, float], dt_s: float) -> dict[str, float]:
        if not self._values:
            self.reset(curls)
        alpha = 1.0 - math.exp(-dt_s / self.tau_s) if self.tau_s > 0 and dt_s > 0 else 1.0
        step = self.max_step * clamp(dt_s * 30.0, 0.0, 2.0)
        for name in FINGERS:
            previous = self._values[name]
            value = previous + alpha * (float(curls[name]) - previous)
            self._values[name] = clamp(value, previous - step, previous + step)
        return dict(self._values)
