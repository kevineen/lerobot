#!/usr/bin/env python
"""Wire format shared by every landmark producer and the Pi server (JSON over WebSocket).

Producer -> server:
    {"type": "lm", "t": 1733900000123, "src": "browser", "engage": false,
     "hands": [{"h": "Right", "s": 0.98, "lm": [[x, y, z], ... 21], "w": [[x, y, z], ... 21]}],
     "size": [640, 480]}
        t       producer clock in ms, only used to drop out-of-order frames
        engage  dead-man switch: the robot only moves while it is true
        lm      normalised landmarks (6 decimals): x, y in fractions of the image, z relative to the wrist
        w       optional world landmarks in metres (hand-centred)
    {"type": "pose", "t": ..., "src": "rgbd", "engage": false, "size": [640, 480],
     "hands": [{"h": "right", "s": 0.93, "j": [[x, y, z], ... 21], "c": [conf, ... 21],
                "w": [[4 rows of the wrist SE(3)]], "k": [[3 rows of the camera matrix K]]}]}
        a hand as a HandPose3D in metres (handpose.py): the joints `j` in the camera frame, the
        per-joint confidences `c`, the wrist frame `w` and the intrinsics `k`. Sent by the RGB-D
        producer; the retargeter works from this
    {"type": "control", "engage": false}   switch without a new frame (e.g. button released)
    {"type": "estop"}                      hold until Enter is pressed at the server console
    {"type": "ping"}

Server -> producer:
    {"type": "status", "state": ..., "armed": ..., "lm_fps": ..., "targets": {...}, ...}
    {"type": "pong"}
"""

import math
import time
from dataclasses import dataclass

import numpy as np

from handpose import HandPose3D, NUM_LANDMARKS, is_rotation, wrist_rotation

COORD_LIMIT = 2.0  # normalised coordinates outside +-2 (world: +-2 m) are treated as garbage
POSE_LIMIT = 2.0  # a joint of a metric pose further than 2 m from the camera is garbage


@dataclass
class HandData:
    lm: np.ndarray | None  # (21, 3) normalised landmarks, None for a pose-only frame
    world: np.ndarray | None  # (21, 3) world landmarks in metres, if the producer sent them
    handedness: str  # "Right" / "Left", as labelled by the model
    score: float
    pose: HandPose3D | None = None  # metric joints, for the retargeter (RGB-D, Quest, replay)


@dataclass
class HandSample:
    hands: list[HandData]
    size: tuple[float, float] | None  # (width, height) of the image, if the producer sent it

    @property
    def aspect(self) -> float:
        width, height = self.size if self.size else (1.0, 1.0)
        return width / height if width > 0 and height > 0 else 1.0


def _points(value, limit: float) -> np.ndarray | None:
    try:
        pts = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if pts.shape != (NUM_LANDMARKS, 3) or not np.isfinite(pts).all() or np.abs(pts).max() > limit:
        return None
    return pts


def _matrix(value, shape: tuple[int, int]) -> np.ndarray | None:
    """A finite matrix of the given shape, or None."""
    try:
        matrix = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if matrix.shape != shape or not np.isfinite(matrix).all():
        return None
    return matrix


def hand_entry(lm, handedness: str = "Right", score: float = 1.0, world=None) -> dict:
    """One hand in the wire format. Coordinates are rounded to 6 decimals."""
    entry = {"h": str(handedness), "s": float(score), "lm": np.round(np.asarray(lm, dtype=float), 6).tolist()}
    if world is not None:
        entry["w"] = np.round(np.asarray(world, dtype=float), 6).tolist()
    return entry


def lm_message(hands: list[dict], engage: bool = False, src: str = "py", size=None, t: float | None = None) -> dict:
    """Build an "lm" message. `hands` are `hand_entry` dicts; an empty list means "no hand seen"."""
    return {
        "type": "lm",
        "t": time.time_ns() // 1_000_000 if t is None else float(t),
        "src": src,
        "engage": bool(engage),
        "size": [float(size[0]), float(size[1])] if size else None,
        "hands": list(hands),
    }


def make_frame(
    lm,
    engage: bool = False,
    handedness: str = "Right",
    score: float = 1.0,
    world=None,
    src: str = "py",
    size=None,
    t: float | None = None,
) -> dict:
    """Build an "lm" message with one hand. `lm` None or empty gives a frame without a hand."""
    hands = [hand_entry(lm, handedness, score, world)] if lm is not None and len(lm) else []
    return lm_message(hands, engage, src, size, t)


def pose_entry(pose: HandPose3D) -> dict:
    """One hand as a HandPose3D in the wire format. Metres rounded to a micrometre."""
    return {
        "h": pose.handedness.capitalize(),
        "s": float(np.mean(pose.joint_confidences)),
        "j": np.round(pose.joints_3d, 6).tolist(),
        "c": np.round(pose.joint_confidences, 4).tolist(),
        "w": np.round(pose.wrist_pose, 6).tolist(),
        "k": np.round(pose.camera_intrinsics, 4).tolist(),
    }


def pose_message(hands: list[dict], engage: bool = False, src: str = "pose", size=None, t: float | None = None) -> dict:
    """Build a "pose" message. `hands` are `pose_entry` dicts; an empty list means "no hand seen"."""
    return {
        "type": "pose",
        "t": time.time_ns() // 1_000_000 if t is None else float(t),
        "src": src,
        "engage": bool(engage),
        "size": [float(size[0]), float(size[1])] if size else None,
        "hands": list(hands),
    }


def make_pose_frame(pose: HandPose3D | None, engage: bool = False, src: str = "py", size=None, t: float | None = None) -> dict:
    """Build a "pose" message with one hand. `pose` None gives a frame without a hand."""
    hands = [pose_entry(pose)] if pose is not None else []
    return pose_message(hands, engage, src, size, t)


def _pose_of(hand: dict) -> HandPose3D | None:
    """The HandPose3D of one pose entry, or None if it is malformed."""
    joints = _points(hand.get("j"), POSE_LIMIT)
    if joints is None:
        return None
    if hand.get("c") is None:  # confidences left out: the hand score counts for every joint
        confidences = np.full(NUM_LANDMARKS, float(hand.get("s", 1.0)))
    else:
        try:
            confidences = np.asarray(hand["c"], dtype=float)
        except (TypeError, ValueError):
            return None
    if confidences.shape != (NUM_LANDMARKS,) or not np.isfinite(confidences).all() or ((confidences < 0.0) | (confidences > 1.0)).any():
        return None
    if hand.get("k") is None:
        intrinsics = np.eye(3)
    else:
        intrinsics = _matrix(hand["k"], (3, 3))
        if intrinsics is None:
            return None
    if hand.get("w") is None:  # wrist frame left out: it is derived from the joints
        rotation = wrist_rotation(joints)
        if rotation is None:
            return None
        wrist = np.eye(4)
        wrist[:3, :3], wrist[:3, 3] = rotation, joints[0]
    else:
        wrist = _matrix(hand["w"], (4, 4))
        if wrist is None or not is_rotation(wrist[:3, :3], 1e-2) or np.abs(wrist[3] - [0.0, 0.0, 0.0, 1.0]).max() > 1e-6:
            return None
    # The server stamps the arrival time itself; the producer clock stays in the message ("t").
    return HandPose3D(0.0, str(hand["h"]).lower(), joints, confidences, wrist, intrinsics)


def parse_pose_frame(msg: dict) -> HandSample | None:
    """Decode a "pose" message, or None if it is malformed."""
    if not isinstance(msg.get("hands"), list):
        return None
    hands = []
    for hand in msg["hands"]:
        if not isinstance(hand, dict):
            return None
        label, score = hand.get("h"), hand.get("s", 1.0)
        if not isinstance(label, str) or not isinstance(score, (int, float)) or not math.isfinite(score):
            return None
        pose = _pose_of(hand)
        if pose is None:
            return None
        hands.append(HandData(lm=None, world=None, handedness=label.capitalize(), score=float(score), pose=pose))
    size = msg.get("size")
    if size is not None:
        if not (isinstance(size, (list, tuple)) and len(size) == 2 and all(isinstance(v, (int, float)) for v in size)):
            return None
        size = (float(size[0]), float(size[1]))
    return HandSample(hands=hands, size=size)


def parse_frame(msg: dict) -> HandSample | None:
    """Decode an "lm" message, or None if it is malformed."""
    if not isinstance(msg.get("hands"), list):
        return None
    hands = []
    for hand in msg["hands"]:
        if not isinstance(hand, dict):
            return None
        lm = _points(hand.get("lm"), COORD_LIMIT)
        if lm is None:
            return None
        world = hand.get("w")
        world = _points(world, COORD_LIMIT) if world is not None else None
        if world is None and hand.get("w") is not None:
            return None
        label = hand.get("h")
        score = hand.get("s", 1.0)
        if not isinstance(label, str) or not isinstance(score, (int, float)) or not math.isfinite(score):
            return None
        hands.append(HandData(lm=lm, world=world, handedness=label.capitalize(), score=float(score)))

    size = msg.get("size")
    if size is not None:
        if not (isinstance(size, (list, tuple)) and len(size) == 2 and all(isinstance(v, (int, float)) for v in size)):
            return None
        size = (float(size[0]), float(size[1]))
    return HandSample(hands=hands, size=size)


def select_hand(hands: list[HandData], prefer: str) -> HandData | None:
    """Pick the hand to follow: the one with the requested handedness, else the first one seen."""
    if not hands:
        return None
    if prefer in ("right", "left"):
        label = prefer.capitalize()
        for hand in hands:
            if hand.handedness == label:
                return hand
        return None
    return max(hands, key=lambda h: h.score)
