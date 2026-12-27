#!/usr/bin/env python
"""WebXR hand joints (the Quest page, web/xr.js) -> the landmarks every other producer sends.

Message (producer -> server):
    {"type": "xr", "t": 1734000000123, "src": "quest", "mode": "ar",
     "view": [px, py, pz, qx, qy, qz, qw],
     "hands": [{"h": "right", "j": [[x, y, z], null, ... 25]}]}
        t       producer clock in ms, only used to drop out-of-order frames
        view    headset pose in the XR "local-floor" space: metres, quaternion (x, y, z, w)
        j       the 25 WebXR hand joints in the same space, null while the hand is not tracked

`XrConverter` turns one message into what the control loop already takes: a `wire.HandSample`
(normalised landmarks laid out like MediaPipe's, plus hand-centred world landmarks in metres) and the
state of the dead-man switch. mapping.py, teleop.py and the safety logic are shared with the cameras.

Normalised landmarks: the hand is seen by a virtual camera at the headset. The camera follows only
the yaw of the head, so looking up or down, or tilting the head, does not move the hand in the image.
"""

import math
from dataclasses import dataclass, fields

import numpy as np

from handpose import HandPose3D, pose_from_landmarks
from wire import HandData, HandSample

NUM_XR_JOINTS = 25
POSITION_LIMIT = 5.0  # metres from the origin of the floor space: anything further is treated as garbage
MIN_DEPTH = 0.15  # a hand closer than this to the headset is not tracked reliably: it counts as unseen
IMAGE_SIZE = (640.0, 480.0)  # the virtual camera "images" the hand in a 4:3 frame, like the web camera

# The joints of one hand, in the order of the WebXR Hand Input spec: the wrist, four for the thumb,
# then five per finger from the metacarpal to the tip.
XR_JOINTS = (
    "wrist",
    "thumb-metacarpal", "thumb-phalanx-proximal", "thumb-phalanx-distal", "thumb-tip",
    "index-finger-metacarpal", "index-finger-phalanx-proximal", "index-finger-phalanx-intermediate",
    "index-finger-phalanx-distal", "index-finger-tip",
    "middle-finger-metacarpal", "middle-finger-phalanx-proximal", "middle-finger-phalanx-intermediate",
    "middle-finger-phalanx-distal", "middle-finger-tip",
    "ring-finger-metacarpal", "ring-finger-phalanx-proximal", "ring-finger-phalanx-intermediate",
    "ring-finger-phalanx-distal", "ring-finger-tip",
    "pinky-finger-metacarpal", "pinky-finger-phalanx-proximal", "pinky-finger-phalanx-intermediate",
    "pinky-finger-phalanx-distal", "pinky-finger-tip",
)
# The WebXR joint behind each of the 21 MediaPipe landmarks (wrist, thumb CMC / MCP / IP / tip, then
# MCP / PIP / DIP / tip per finger). MediaPipe has no point for the metacarpal joints.
LANDMARK_JOINTS = (
    "wrist",
    "thumb-metacarpal", "thumb-phalanx-proximal", "thumb-phalanx-distal", "thumb-tip",
    "index-finger-phalanx-proximal", "index-finger-phalanx-intermediate", "index-finger-phalanx-distal", "index-finger-tip",
    "middle-finger-phalanx-proximal", "middle-finger-phalanx-intermediate", "middle-finger-phalanx-distal", "middle-finger-tip",
    "ring-finger-phalanx-proximal", "ring-finger-phalanx-intermediate", "ring-finger-phalanx-distal", "ring-finger-tip",
    "pinky-finger-phalanx-proximal", "pinky-finger-phalanx-intermediate", "pinky-finger-phalanx-distal", "pinky-finger-tip",
)
XR_JOINT_OF_LANDMARK = tuple(XR_JOINTS.index(name) for name in LANDMARK_JOINTS)
assert len(XR_JOINTS) == NUM_XR_JOINTS and len(set(XR_JOINTS)) == NUM_XR_JOINTS and len(XR_JOINT_OF_LANDMARK) == 21

PALM_JOINTS = (0, 6, 11, 16, 21)  # wrist and the four knuckles, as mapping.PALM_POINTS
TIP_JOINTS = (9, 14, 19, 24)
THUMB_TIP, INDEX_TIP = 4, 9
HANDS = ("left", "right")
ENGAGE_MODES = ("other_fist", "other_pinch", "off")


@dataclass
class XrHand:
    handedness: str  # "Right" / "Left", the hand the headset reports
    joints: np.ndarray  # (25, 3) metres in the floor space; NaN where the headset gave no pose


@dataclass
class XrSample:
    view_position: np.ndarray  # (3,) metres
    view_orientation: np.ndarray  # (4,) unit quaternion (x, y, z, w)
    hands: list[XrHand]


@dataclass
class XrConfig:
    engage: str = "other_fist"  # other_fist | other_pinch: the other hand is the dead-man switch. off: an external switch sends "control" messages
    hfov_deg: float = 90.0  # horizontal field of view of the virtual camera
    fist_ratio: float = 0.7  # a fist: fingertips this many palm lengths (wrist -> palm centre) from the palm centre, at most
    pinch_m: float = 0.025  # a pinch: thumb tip and index tip closer than this, in metres
    engage_frames: int = 3  # the gesture has to be seen this many frames in a row before the robot moves

    @classmethod
    def from_dict(cls, data: dict) -> "XrConfig":
        """Validate the `quest` options; unknown keys are typos, so they are an error."""
        data = dict(data or {})
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown quest option(s): {sorted(unknown)}")
        config = cls(**data)
        if config.engage not in ENGAGE_MODES:
            raise ValueError(f"quest.engage must be one of {ENGAGE_MODES}, not {config.engage!r}")
        if not 0.0 < config.hfov_deg < 180.0:
            raise ValueError("quest.hfov_deg must be between 0 and 180")
        if config.fist_ratio <= 0.0 or config.pinch_m <= 0.0:
            raise ValueError("quest.fist_ratio and quest.pinch_m must be positive")
        if config.engage_frames < 1:
            raise ValueError("quest.engage_frames must be at least 1")
        return config


def _vector(value, size: int) -> np.ndarray | None:
    """A list of `size` finite floats, or None."""
    if not isinstance(value, (list, tuple)) or len(value) != size:
        return None
    try:
        vector = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    return vector if np.isfinite(vector).all() else None


def parse_xr(msg: dict) -> XrSample | None:
    """Decode an "xr" message, or None if it is malformed."""
    if not isinstance(msg, dict):
        return None
    view = _vector(msg.get("view"), 7)
    if view is None or np.abs(view[:3]).max() > POSITION_LIMIT:
        return None
    orientation = view[3:]
    norm = float(np.linalg.norm(orientation))
    if norm < 1e-9:
        return None
    raw_hands = msg.get("hands")
    if not isinstance(raw_hands, list):
        return None
    hands = []
    for raw in raw_hands:
        if not isinstance(raw, dict) or raw.get("h") not in HANDS or not isinstance(raw.get("j"), list):
            return None
        if len(raw["j"]) != NUM_XR_JOINTS:
            return None
        joints = np.full((NUM_XR_JOINTS, 3), np.nan)
        for i, joint in enumerate(raw["j"]):
            # the headset reports a whole hand or none of it, but a null joint is allowed for either way
            if joint is None:
                continue
            point = _vector(joint, 3)
            if point is None or np.abs(point).max() > POSITION_LIMIT:
                return None
            joints[i] = point
        hands.append(XrHand(raw["h"].capitalize(), joints))
    if len({hand.handedness for hand in hands}) != len(hands):
        return None  # the same hand twice
    return XrSample(view[:3], orientation / norm, hands)


def yaw_of(quaternion) -> float:
    """Rotation about the vertical axis (radians) of a quaternion (x, y, z, w): where the head faces."""
    x, y, z, w = (float(value) for value in quaternion)
    return math.atan2(2.0 * (w * y + z * x), 1.0 - 2.0 * (x * x + y * y))


def _turn(yaw: float) -> np.ndarray:
    cos, sin = math.cos(yaw), math.sin(yaw)
    return np.array([[cos, 0.0, sin], [0.0, 1.0, 0.0], [-sin, 0.0, cos]])


def in_head_frame(points, view_position, yaw: float) -> np.ndarray:
    """Metres with the origin at the head, x to its right, y up and -z in the direction it faces."""
    return (np.asarray(points, dtype=float) - view_position) @ _turn(yaw)


def in_floor_frame(points, view_position, yaw: float) -> np.ndarray:
    """The other way round: points of the head frame in the floor space of a headset at `view_position`."""
    return np.asarray(points, dtype=float) @ _turn(yaw).T + np.asarray(view_position, dtype=float)


def project(points, hfov_deg: float = 90.0) -> np.ndarray | None:
    """Normalised landmarks of points in the head frame, or None if a point is behind or too close.

    x and y are fractions of the image width and height. z is the depth relative to the wrist, in the
    same units as x (larger is further away), which is what MediaPipe reports.
    """
    points = np.asarray(points, dtype=float)
    depth = -points[:, 2]
    if not np.isfinite(points).all() or depth.min() < MIN_DEPTH:
        return None
    tan_half = math.tan(math.radians(hfov_deg) / 2.0)
    width, height = IMAGE_SIZE
    out = np.empty_like(points)
    scale = 1.0 / (depth * 2.0 * tan_half)
    out[:, 0] = 0.5 + points[:, 0] * scale
    out[:, 1] = 0.5 - points[:, 1] * scale * (width / height)
    out[:, 2] = (depth - depth[0]) * scale[0]
    return out


def is_fist(joints, fist_ratio: float) -> bool:
    """The four fingertips near the palm centre, whatever the size of the hand."""
    joints = np.asarray(joints, dtype=float)
    palm = joints[list(PALM_JOINTS)].mean(axis=0)
    palm_length = float(np.linalg.norm(palm - joints[0]))
    if not np.isfinite(joints).all() or palm_length < 1e-6:
        return False
    reach = np.linalg.norm(joints[list(TIP_JOINTS)] - palm, axis=1).mean()
    return bool(reach <= fist_ratio * palm_length)


def is_pinch(joints, pinch_m: float) -> bool:
    joints = np.asarray(joints, dtype=float)
    if not np.isfinite(joints[[THUMB_TIP, INDEX_TIP]]).all():
        return False
    return bool(np.linalg.norm(joints[THUMB_TIP] - joints[INDEX_TIP]) <= pinch_m)


class XrConverter:
    """One "xr" message per call: the hands to follow and the state of the dead-man switch.

    With `other_fist` / `other_pinch`, exactly one hand makes the gesture and the other one is followed,
    so both hands have to be seen. Letting go, or losing either hand, releases at once; engaging takes
    `engage_frames` frames in a row. With `off`, the switch is not touched (None).
    """

    def __init__(self, config: XrConfig | None = None):
        self.config = config if config is not None else XrConfig()
        self._streak = 0

    def reset(self) -> None:
        """Forget the gesture count, e.g. when another producer connects."""
        self._streak = 0

    @staticmethod
    def _pose(hand: XrHand, frame: np.ndarray) -> HandPose3D | None:
        """The hand as a HandPose3D in metres. The headset tracks every joint or none, so a pose is
        either whole and confident (1.0) or absent."""
        return pose_from_landmarks(frame, 1.0, hand.handedness, 0.0)

    def seen_hands(self, sample: XrSample) -> list[HandData]:
        """The tracked hands as landmarks; a hand behind or too close to the headset is left out."""
        hands = []
        for hand in sample.hands:
            frame = in_head_frame(hand.joints[list(XR_JOINT_OF_LANDMARK)], sample.view_position, yaw_of(sample.view_orientation))
            landmarks = project(frame, self.config.hfov_deg)
            if landmarks is None:
                continue
            world = frame - frame.mean(axis=0)
            hands.append(HandData(lm=landmarks, world=world, handedness=hand.handedness, score=1.0, pose=self._pose(hand, world)))
        return hands

    def convert(self, msg: dict) -> tuple[HandSample, bool | None] | None:
        """The sample and the switch for one message, or None if the message is malformed."""
        sample = parse_xr(msg)
        if sample is None:
            return None
        hands = self.seen_hands(sample)
        if self.config.engage == "off":
            return HandSample(hands, IMAGE_SIZE), None

        gestures = {"other_fist": lambda hand: is_fist(hand.joints, self.config.fist_ratio), "other_pinch": lambda hand: is_pinch(hand.joints, self.config.pinch_m)}
        switch = [hand for hand in sample.hands if gestures[self.config.engage](hand)]
        pressed = len(sample.hands) == 2 and len(switch) == 1
        self._streak = self._streak + 1 if pressed else 0
        if not pressed or self._streak < self.config.engage_frames:
            return HandSample(hands, IMAGE_SIZE), False
        followed = [hand for hand in hands if hand.handedness != switch[0].handedness]
        if not followed:
            return HandSample(hands, IMAGE_SIZE), False  # the other hand is not in front of the headset
        return HandSample(followed, IMAGE_SIZE), True
