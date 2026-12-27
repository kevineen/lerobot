"""The human wrist -> the robot's hand mount, relative to the pose captured when the dead-man switch
was pressed.

Frames. The human wrist frame is handpose.wrist_rotation: y points to the knuckles, z is the normal of
cross(index, pinky), x completes it. The robot's hand frame is built by the same rule from the index
and ring knuckles of the AmazingHand (sim2rl.kin.fk_table.palm_frame_of), in the frame of the
`hand_mount` site. `hand_to_site` is the fixed rotation between the two: human y (fingers) goes along
the robot's fingers, human z along the robot's palm normal, human x toward the robot's thumb side.

Mapping (engage-relative, so re-pressing the switch never makes the arm jump):

    robot = robot_at_engage  o  (human motion since engage), scaled by pos_scale / rot_scale

The robot has a right hand, so a left hand is followed as its mirror image across the hand's own
sagittal plane (the plane through the fingers and the palm normal): the wrist position and rotation
are taken in the frame of the mirror image, which is a right hand. The palm keeps facing where the
human palm faces and the fingers keep their direction; only the thumb side is swapped. The fingers
themselves keep their identity in hand_ik (thumb -> thumb).

Positions can also be followed in the robot's base frame (`translation="base"`), which needs the
camera-to-base calibration and makes the hand mount move in the direction the hand moves, whatever
the pose the arm was in at engage.

Pure functions: numpy only.
"""

from dataclasses import dataclass

import numpy as np

from handpose import HandPose3D
from smooth import matrix_from_rotation_vector, rotation_vector

# A rotation of 180 degrees about the fingers axis. It turns the wrist frame of a left hand into
# the one of its mirror image: x (thumb side) -> -x, z (back of the hand) -> -z = palm normal.
MIRROR = np.diag([-1.0, 1.0, -1.0])
TRANSLATION_MODES = ("wrist", "base")


@dataclass(frozen=True)
class Workspace:
    """A box in the robot's base frame (metres) the hand mount is kept in."""

    minimum: np.ndarray
    maximum: np.ndarray

    @classmethod
    def from_dict(cls, data: dict) -> "Workspace":
        if set(data) != {"min", "max"}:
            raise ValueError("workspace needs exactly 'min' and 'max'")
        box = cls(np.asarray(data["min"], dtype=float), np.asarray(data["max"], dtype=float))
        if box.minimum.shape != (3,) or box.maximum.shape != (3,) or not np.isfinite(box.minimum).all() or not np.isfinite(box.maximum).all():
            raise ValueError("workspace min / max must be 3 finite numbers each")
        if np.any(box.minimum >= box.maximum):
            raise ValueError("workspace min must be below max on every axis")
        return box

    def clamp(self, position, allow=None) -> tuple[np.ndarray, bool]:
        """The position pulled into the box, and whether it had to be. A point in `allow` (the pose
        the arm was in at engage) is always inside, so that the box never moves the arm by itself."""
        minimum, maximum = self.minimum, self.maximum
        if allow is not None:
            minimum, maximum = np.minimum(minimum, allow), np.maximum(maximum, allow)
        clamped = np.clip(np.asarray(position, dtype=float), minimum, maximum)
        return clamped, bool(np.linalg.norm(clamped - position) > 1e-9)


@dataclass(frozen=True)
class WristTarget:
    """Where the hand mount should go."""

    position: np.ndarray  # (3,) base frame
    rotation: np.ndarray  # (3, 3) base frame
    clamped: bool = False  # the position was outside the workspace and was pulled back in
    mirrored: bool = False  # following a left hand


class WristMapper:
    """Hand pose -> hand mount pose, relative to the pose captured by `engage()`."""

    def __init__(
        self,
        hand_to_site,
        pos_scale: float = 1.0,
        rot_scale: float = 1.0,
        workspace: Workspace | None = None,
        translation: str = "wrist",
        camera_to_base=None,
    ):
        if translation not in TRANSLATION_MODES:
            raise ValueError(f"translation must be one of {TRANSLATION_MODES}, not {translation!r}")
        if translation == "base" and camera_to_base is None:
            raise ValueError("translation 'base' needs camera_to_base (the camera calibration)")
        self.hand_to_site = np.asarray(hand_to_site, dtype=float)
        self.pos_scale = float(pos_scale)
        self.rot_scale = float(rot_scale)
        self.workspace = workspace
        self.translation = translation
        self.camera_rotation = None if camera_to_base is None else np.asarray(camera_to_base, dtype=float)[:3, :3]
        self._ref: tuple[np.ndarray, np.ndarray, bool] | None = None  # R_h0, p_h0, mirror
        self._robot: tuple[np.ndarray, np.ndarray] | None = None  # p_r0, R_r0

    @property
    def engaged(self) -> bool:
        return self._ref is not None

    def reset(self) -> None:
        """Drop the reference: the next `engage()` captures a new one, so the arm does not jump."""
        self._ref = self._robot = None

    def engage(self, pose: HandPose3D, robot_position, robot_rotation) -> None:
        """The current hand pose and the current hand mount pose become the reference."""
        self._ref = (pose.wrist_rotation.copy(), pose.wrist_position.copy(), pose.handedness == "left")
        self._robot = (np.asarray(robot_position, dtype=float).copy(), np.asarray(robot_rotation, dtype=float).copy())

    def target(self, pose: HandPose3D) -> WristTarget | None:
        """The hand mount pose for `pose`, or None while not engaged."""
        if self._ref is None or self._robot is None:
            return None
        rotation0, position0, mirror = self._ref
        robot_position, robot_rotation = self._robot
        relative_position = rotation0.T @ (pose.wrist_position - position0)
        relative_rotation = rotation0.T @ pose.wrist_rotation
        if mirror:
            relative_position, relative_rotation = MIRROR @ relative_position, MIRROR @ relative_rotation @ MIRROR
        if self.rot_scale != 1.0:
            relative_rotation = matrix_from_rotation_vector(self.rot_scale * rotation_vector(relative_rotation))

        if self.translation == "wrist":
            offset = robot_rotation @ (self.hand_to_site @ relative_position)
        else:  # base frame: the direction the hand moved in, whatever its pose at engage
            offset = self.camera_rotation @ (pose.wrist_position - position0)
        position = robot_position + self.pos_scale * offset
        clamped = False
        if self.workspace is not None:
            position, clamped = self.workspace.clamp(position, allow=robot_position)
        rotation = robot_rotation @ (self.hand_to_site @ relative_rotation @ self.hand_to_site.T)
        return WristTarget(position, rotation, clamped, mirror)
