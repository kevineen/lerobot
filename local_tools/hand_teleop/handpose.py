#!/usr/bin/env python
"""HandPose3D: what every 3D hand source hands to the retargeter, in metres.

This is the common output of the design's Stage 1 (RGB-D camera, Quest, a replayed recording), so the
retargeting, the dataset writer and the logger do not care where the hand came from. The joints are in
the frame of whatever camera measured them; only the relative motion from one frame to the next is
used downstream, so the camera convention does not have to be converted here.

Pure functions: numpy only, no robot, network or lerobot imports.
"""

from dataclasses import dataclass

import numpy as np

NUM_LANDMARKS = 21

WRIST = 0
THUMB_MCP, THUMB_TIP = 1, 4
INDEX_MCP, INDEX_TIP = 5, 8
MIDDLE_MCP, MIDDLE_TIP = 9, 12
RING_MCP, RING_TIP = 13, 16
PINKY_MCP, PINKY_TIP = 17, 20

# The joints whose confidence decides whether a pose can be followed (HandPose3D.is_valid).
CORE_JOINTS = (WRIST, THUMB_MCP, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)

# Rigid bones of a hand: (parent, child) landmark indices. Their lengths do not change while the
# hand moves, which the RGB-D reconstruction uses to discipline the noisy depth.
BONES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)

# Fingertip pairs whose distance is a "pinch": the canonical end-effector feature keeps them.
PINCH_PAIRS = ((THUMB_TIP, INDEX_TIP), (THUMB_TIP, MIDDLE_TIP), (THUMB_TIP, RING_TIP), (THUMB_TIP, PINKY_TIP))


@dataclass(frozen=True)
class HandPose3D:
    """One hand at one instant (design doc section 3.3)."""

    timestamp: float  # seconds; the clock of the source
    handedness: str  # "left" or "right"
    joints_3d: np.ndarray  # (21, 3) metres, camera frame
    joint_confidences: np.ndarray  # (21,) in [0, 1]
    wrist_pose: np.ndarray  # (4, 4) SE(3) of the wrist frame, camera frame
    camera_intrinsics: np.ndarray  # (3, 3) pinhole matrix K, identity when the source has none

    def is_valid(self, min_confidence: float = 0.4) -> bool:
        """Whether the wrist and the knuckles are seen well enough to be followed."""
        return float(np.mean(self.joint_confidences[list(CORE_JOINTS)])) >= min_confidence - 1e-9

    @property
    def wrist_position(self) -> np.ndarray:
        return self.wrist_pose[:3, 3]

    @property
    def wrist_rotation(self) -> np.ndarray:
        return self.wrist_pose[:3, :3]

    def pinch_distances(self) -> np.ndarray:
        """(4,) metres from the thumb tip to each fingertip."""
        return np.linalg.norm(self.joints_3d[[b for _, b in PINCH_PAIRS]] - self.joints_3d[THUMB_TIP], axis=1)


def _unit(vector: np.ndarray, eps: float = 1e-9) -> np.ndarray | None:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > eps else None


def wrist_rotation(joints) -> np.ndarray | None:
    """Rotation of the wrist frame from the landmarks, or None if the palm points are degenerate.

    y points from the wrist to the middle knuckle, z is the normal of the palm (it flips with the
    handedness), x completes a right-handed frame. Columns are the axes, in the frame of the joints.
    """
    points = np.asarray(joints, dtype=float)
    v_index, v_pinky = points[INDEX_MCP] - points[WRIST], points[PINKY_MCP] - points[WRIST]
    y = _unit(0.5 * (v_index + v_pinky))
    z = _unit(np.cross(v_index, v_pinky))
    if y is None or z is None:
        return None
    x = _unit(np.cross(y, z))
    if x is None:
        return None
    return np.stack([x, np.cross(z, x), z], axis=1)


def pose_from_landmarks(
    joints,
    confidences,
    handedness: str,
    timestamp: float,
    intrinsics=None,
) -> HandPose3D | None:
    """Build a pose from metric joints, deriving the wrist frame from the landmarks."""
    joints = np.asarray(joints, dtype=float)
    if joints.shape != (NUM_LANDMARKS, 3) or not np.isfinite(joints).all():
        return None
    confidence = np.full(NUM_LANDMARKS, float(confidences)) if np.isscalar(confidences) else np.asarray(confidences, dtype=float)
    if confidence.shape != (NUM_LANDMARKS,) or not np.isfinite(confidence).all():
        return None
    rotation = wrist_rotation(joints)
    if rotation is None:
        return None
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotation, joints[WRIST]
    return HandPose3D(
        timestamp=float(timestamp),
        handedness=str(handedness).lower(),
        joints_3d=joints,
        joint_confidences=np.clip(confidence, 0.0, 1.0),
        wrist_pose=pose,
        camera_intrinsics=np.eye(3) if intrinsics is None else np.asarray(intrinsics, dtype=float),
    )


def bone_lengths(joints) -> np.ndarray:
    """(len(BONES),) length of every rigid bone."""
    points = np.asarray(joints, dtype=float)
    return np.linalg.norm(points[[b for _, b in BONES]] - points[[a for a, _ in BONES]], axis=1)


def is_rotation(matrix, tolerance: float = 1e-3) -> bool:
    matrix = np.asarray(matrix, dtype=float)
    return (
        matrix.shape == (3, 3)
        and np.isfinite(matrix).all()
        and np.abs(matrix.T @ matrix - np.eye(3)).max() <= tolerance
        and abs(float(np.linalg.det(matrix)) - 1.0) <= tolerance
    )
