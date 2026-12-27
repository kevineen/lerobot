"""The fingers: human landmarks -> AmazingHand, on the fingertip FK table.

`curl` mode (the default) keeps what the fork already does: every finger gets a curl in [0, 1] from
the wrist-MCP-TIP angle and each servo moves between its open and its close angle. That mapping is
the one the fork ships.

`motors` mode points the robot's index, middle and ring the way the human ones point, with the
curl and the sway taken as fractions of the hand's range: a half-closed human finger is a
half-closed robot finger, although the robot's curl from straight to closed is 24 degrees back to
84 degrees toward the palm against a human's 0 to 130. The robot's range is the quadrilateral its
fingertip direction covers over the two motors (read from the corners of the table). The fingers of
the AmazingHand are closed loops, so the tip positions come from the table of sim2rl.kin.fk_table:
the nearest grid point, then a local search on the interpolated table.

The thumb follows the pinch. The robot's thumb works above the palm plane and cannot point the way
a human thumb does at rest, so it is moved between an open pose and the robot's own pinch (the grid
point where its thumb tip meets its index tip) by how far the human thumb tip has closed on the
index tip. The index is blended toward that pinch as well. A fingertip the camera is not sure
about keeps the angles it had.

The motor angles are MJCF degrees. units.HandUnits turns them into servo angles, and that
correspondence is provisional: check it before using `motors` mode (see units.py).
"""

import math
from dataclasses import dataclass, fields

import numpy as np

from handpose import INDEX_MCP, INDEX_TIP, MIDDLE_MCP, MIDDLE_TIP, RING_MCP, RING_TIP, THUMB_TIP, WRIST, HandPose3D
from mapping import FingerSmoother, finger_curls

#: robot finger 1..3 (index, middle, ring) -> the human knuckle and fingertip it follows.
HUMAN_KNUCKLES = (INDEX_MCP, MIDDLE_MCP, RING_MCP)
HUMAN_TIPS = (INDEX_TIP, MIDDLE_TIP, RING_TIP)
INDEX, THUMB = 0, 3
FINGERS = 3  # the aimed ones; the thumb is robot finger 4 (motors 6 and 7)
MODES = ("curl", "motors")
HUMAN_SWIVEL_DEG = 50.0  # a human finger sways about +-25 degrees
OPEN_REACH_CAP_M = 0.20  # the widest a thumb and an index tip can be apart
OPEN_REACH_DECAY_M = 1e-4  # per tick: the remembered width forgets, so it follows a change of posture
# Landmarks of a left hand into the right-hand convention of the robot's palm frame: the thumb
# stays on the thumb side, the back of the hand becomes the palm normal.
LEFT_HAND = np.diag([1.0, 1.0, -1.0])


@dataclass(frozen=True)
class HandIkConfig:
    mode: str = "curl"
    angle_min: float = 20.0  # curl: bend angle that counts as fully open
    angle_max: float = 160.0  # curl: bend angle that counts as fully closed
    smooth_tau_s: float = 0.08  # curl: low-pass time constant
    max_curl_step: float = 0.12  # curl: largest change per control tick at 30 Hz
    human_curl_max_deg: float = 130.0  # motors: how far (degrees) a human fingertip turns toward the palm in a fist
    pinch_gap_m: float = 0.015  # motors: thumb-to-index-tip distance that counts as a closed pinch
    open_reach_m: float = 0.06  # motors: ... and at least this far apart as fully open (it widens as it sees the hand)
    thumb_open_deg: tuple[float, float] = (0.0, 0.0)  # motors: the thumb's pose while nothing is pinched
    min_confidence: float = 0.2  # motors: below this the fingertip is not followed
    motor_tau_s: float = 0.05  # motors: low-pass time constant
    max_motor_step_deg: float = 3.0  # motors: largest change per control tick at 30 Hz

    @classmethod
    def from_dict(cls, data: dict | None) -> "HandIkConfig":
        data = dict(data or {})
        unknown = set(data) - {f.name for f in fields(cls)} - {"units"}
        if unknown:
            raise ValueError(f"Unknown hand option(s): {sorted(unknown)}")
        data.pop("units", None)
        config = cls(**data)
        if config.mode not in MODES:
            raise ValueError(f"hand.mode must be one of {MODES}, not {config.mode!r}")
        return config


@dataclass(frozen=True)
class HandTick:
    """The finger goals of one tick."""

    curls: dict[str, float]  # smoothed; what `curl` mode sends
    motors_deg: np.ndarray | None  # (8,) smoothed MJCF motor angles; `motors` mode only
    aim_error_deg: np.ndarray | None = None  # (3,) angle between the robot fingertip and where it was aimed
    held: np.ndarray | None = None  # (4,) the fingertip is not seen well enough: its angles are kept
    pinch: float | None = None  # motors: how far the thumb is into the robot's pinch (0..1)
    pinch_gap_m: float | None = None  # motors: distance between the robot's thumb tip and index tip


def _interp(tips: np.ndarray, first: float, step: float, finger, motor1, motor2) -> np.ndarray:
    """Bilinear interpolation of the table (4, n, n, 3) at `finger[k]`, (`motor1[k]`, `motor2[k]`)."""
    count = tips.shape[1]
    c1 = np.clip((motor1 - first) / step, 0.0, count - 1.0)
    c2 = np.clip((motor2 - first) / step, 0.0, count - 1.0)
    i, j = np.minimum(c1.astype(int), count - 2), np.minimum(c2.astype(int), count - 2)
    u, v = (c1 - i)[:, None], (c2 - j)[:, None]
    near = (1 - u) * (1 - v) * tips[finger, i, j] + u * v * tips[finger, i + 1, j + 1]
    return near + u * (1 - v) * tips[finger, i + 1, j] + (1 - u) * v * tips[finger, i, j + 1]


class HandRetarget:
    """HandPose3D -> finger goals, in the configured mode.

    `knuckles` (4, 3) are the robot's knuckles (the motor 1 joints) in its palm frame and
    `finger_lengths_m` (4,) the longest knuckle-to-fingertip distance of each finger.
    """

    def __init__(self, table, knuckles, finger_lengths_m, config: HandIkConfig | None = None):
        self.config = config if config is not None else HandIkConfig()
        self.table = table
        self.tips = np.asarray(table.tips, dtype=float)
        self.rotation = table.palm_frame[:3, :3]  # the robot's palm frame, in the hand root frame
        self.knuckles = np.asarray(knuckles, dtype=float)
        self.finger_lengths_m = np.asarray(finger_lengths_m, dtype=float)
        self._first, self._step, self._last = table.grid
        self._probe = self._grid(1.0, 6)  # 13x13 at 1 degree: one table cell either side
        self._corners = [self._corner_angles(finger) for finger in range(FINGERS)]
        self.pinch = self._pinch_pose()  # (4,) the robot's own pinch, see the module docstring
        self.thumb_open = np.asarray(self.config.thumb_open_deg, dtype=float)
        self._curls = FingerSmoother(self.config.smooth_tau_s, self.config.max_curl_step)
        self._motors: np.ndarray | None = None
        self._open_reach = self.config.open_reach_m  # how far apart the human thumb and index tips are when open

    @staticmethod
    def _grid(step: float, radius: int) -> np.ndarray:
        offsets = step * np.arange(-radius, radius + 1)
        return np.stack(np.meshgrid(offsets, offsets, indexing="ij"), axis=-1).reshape(-1, 2)

    def _corner_angles(self, finger: int) -> tuple[np.ndarray, np.ndarray]:
        """The fingertip direction in the palm frame at the four corners of the table, in degrees:
        [curl][sway] -> flexion around the knuckle (0 along the fingers, toward the palm positive)
        and swivel (toward the thumb positive). Motor 1 closed and motor 2 toward the thumb are 1."""
        block = self.tips[finger]
        relative = (block[[0, 0, -1, -1], [0, -1, 0, -1]] @ self.rotation) - self.knuckles[finger]
        flexion = np.degrees(np.arctan2(relative[:, 2], relative[:, 1])).reshape(2, 2)
        swivel = np.degrees(np.arctan2(relative[:, 0], np.hypot(relative[:, 1], relative[:, 2]))).reshape(2, 2)
        return flexion, swivel

    def _pinch_pose(self) -> np.ndarray:
        """The grid point where the robot's thumb tip and index tip come closest: the index's two
        motor angles, then the thumb's."""
        thumb, index = self.tips[THUMB].reshape(-1, 3), self.tips[INDEX].reshape(-1, 3)
        best = (np.inf, 0, 0)
        for start in range(0, len(thumb), 128):  # in rows, to keep the distance matrix small
            gap = np.linalg.norm(thumb[start : start + 128, None, :] - index[None, :, :], axis=-1)
            row, column = np.unravel_index(int(np.argmin(gap)), gap.shape)
            if gap[row, column] < best[0]:
                best = (float(gap[row, column]), start + int(row), int(column))
        side = len(self.table.motor1_deg)
        cell = np.array([divmod(best[2], side) + divmod(best[1], side)], dtype=float)  # index, thumb
        return (cell[0] * self._step + self._first).round(6)

    def reset(self) -> None:
        """Forget the smoothed state: the next tick starts from the hand as it is then."""
        self._curls = FingerSmoother(self.config.smooth_tau_s, self.config.max_curl_step)
        self._motors = None

    def update(self, pose: HandPose3D, dt_s: float) -> HandTick:
        curls = self._curls.update(
            finger_curls(pose.joints_3d, self.config.angle_min, self.config.angle_max), dt_s
        )
        if self.config.mode == "curl":
            return HandTick(curls, None)
        raw, error, held, pinch, gap = self._solve(pose)
        if self._motors is not None:
            tau = self.config.motor_tau_s
            alpha = 1.0 - math.exp(-dt_s / tau) if tau > 0.0 and dt_s > 0.0 else 1.0
            limit = self.config.max_motor_step_deg * min(dt_s * 30.0, 2.0)
            value = self._motors + alpha * (raw - self._motors)
            self._motors = np.clip(value, self._motors - limit, self._motors + limit)
        else:
            self._motors = raw
            gap = float(np.linalg.norm(self.tips_of(raw)[THUMB] - self.tips_of(raw)[INDEX]))
        return HandTick(curls, self._motors.copy(), error, held, pinch, gap)

    def tips_of(self, motor_deg) -> np.ndarray:
        """The four fingertips (4, 3) in the hand root frame, from (8,) motor angles."""
        motor_deg = np.asarray(motor_deg, dtype=float)
        return _interp(self.tips, self._first, self._step, np.arange(4), motor_deg[0::2], motor_deg[1::2])

    def _coarse(self, finger: int, target: np.ndarray) -> np.ndarray:
        """The grid point whose fingertip is closest to `target`, read straight from the table."""
        block = self.tips[finger]
        row, column = np.unravel_index(int(np.argmin(np.sum((block - target) ** 2, axis=-1))), block.shape[:2])
        return np.array([self.table.motor1_deg[int(row)], self.table.motor2_deg[int(column)]])

    def _search(self, jobs, cost_of) -> dict[int, np.ndarray]:
        """Around every (finger, centre) of `jobs`, the angles with the lowest `cost_of(finger,
        points)` on the probe grid. The best centre of each finger wins."""
        size = len(self._probe)
        fingers = np.repeat([job[0] for job in jobs], size)
        centres = np.vstack([np.asarray(centre, dtype=float) for _, centre in jobs])
        motor1 = np.clip(centres[:, 0, None] + self._probe[:, 0], self._first, self._last).ravel()
        motor2 = np.clip(centres[:, 1, None] + self._probe[:, 1], self._first, self._last).ravel()
        points = _interp(self.tips, self._first, self._step, fingers, motor1, motor2)
        best: dict[int, tuple[float, np.ndarray]] = {}
        for k, (finger, _) in enumerate(jobs):
            costs = cost_of(finger, points[k * size : (k + 1) * size])
            index = int(np.argmin(costs))
            if finger not in best or costs[index] < best[finger][0]:
                best[finger] = (float(costs[index]), np.array([motor1[k * size + index], motor2[k * size + index]]))
        return {finger: angles for finger, (_, angles) in best.items()}

    def _direction(self, finger: int, point: np.ndarray) -> np.ndarray:
        """The robot fingertip's direction for a human one (`point`, knuckle to fingertip, in the
        right-hand wrist frame): the human curl and sway as fractions, placed on the robot's range
        (bilinearly between the corners of the table). In the robot's palm frame, a unit vector."""
        flexion, swivel = self._corners[finger]
        curl = min(max(math.degrees(math.atan2(point[2], point[1])) / self.config.human_curl_max_deg, 0.0), 1.0)
        sway = min(max((math.degrees(math.atan2(point[0], math.hypot(point[1], point[2]))) + HUMAN_SWIVEL_DEG / 2) / HUMAN_SWIVEL_DEG, 0.0), 1.0)
        weight = ((1 - curl) * (1 - sway), (1 - curl) * sway, curl * (1 - sway), curl * sway)
        phi = math.radians(sum(w * v for w, v in zip(weight, flexion.ravel(), strict=True)))
        psi = math.radians(sum(w * v for w, v in zip(weight, swivel.ravel(), strict=True)))
        return np.array([math.sin(psi) * math.cos(phi), math.cos(psi) * math.cos(phi), math.sin(phi)])

    def _targets(self, local: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Where the robot's three fingers are aimed: (3, 3) positions in the hand root frame, the
        robot's own finger length from each knuckle along the direction, and (3, 3) those directions."""
        directions = np.array(
            [self._direction(finger, local[HUMAN_TIPS[finger]] - local[HUMAN_KNUCKLES[finger]]) for finger in range(FINGERS)]
        )
        targets = (self.knuckles[:FINGERS] + self.finger_lengths_m[:FINGERS, None] * directions) @ self.rotation.T
        return targets, directions

    def _solve(self, pose: HandPose3D):
        cfg = self.config
        joints, confidence = pose.joints_3d, pose.joint_confidences
        # The landmarks in the wrist frame (as rows), in the right-hand convention.
        local = (joints - joints[WRIST]) @ pose.wrist_rotation
        if pose.handedness == "left":
            local = local @ LEFT_HAND
        targets, directions = self._targets(local)

        previous = self._motors
        held = np.array(
            [previous is not None and confidence[tip] < cfg.min_confidence for tip in HUMAN_TIPS + (THUMB_TIP,)]
        )
        motors = np.zeros(8) if previous is None else previous.copy()

        def aim(finger: int, points: np.ndarray) -> np.ndarray:
            return np.sum((points - targets[finger]) ** 2, axis=1)

        jobs = []
        for finger in range(FINGERS):
            if held[finger]:
                continue
            start = self._coarse(finger, targets[finger])
            jobs.append((finger, start))
            if previous is not None and np.linalg.norm(previous[2 * finger : 2 * finger + 2] - start) > 5.0:
                jobs.append((finger, previous[2 * finger : 2 * finger + 2]))  # the last angles are in another cell
        for finger, angles in self._search(jobs, aim).items():
            motors[2 * finger : 2 * finger + 2] = angles

        # The pinch: how far the human thumb tip has closed on the index tip, counted from the
        # widest the hand has been opened so far.
        reach = float(np.linalg.norm(joints[THUMB_TIP] - joints[INDEX_TIP]))
        self._open_reach = max(cfg.open_reach_m, min(reach, OPEN_REACH_CAP_M), self._open_reach - OPEN_REACH_DECAY_M)
        pinch = min(max((self._open_reach - reach) / (self._open_reach - cfg.pinch_gap_m), 0.0), 1.0)
        if not held[INDEX]:
            motors[:2] = (1.0 - pinch) * motors[:2] + pinch * self.pinch[:2]
        if not held[THUMB]:
            motors[6:] = (1.0 - pinch) * self.thumb_open + pinch * self.pinch[2:]

        tips = self.tips_of(motors)
        aimed_at = (tips[:FINGERS] - self.knuckles[:FINGERS] @ self.rotation.T) @ self.rotation  # -> the palm frame
        cosine = np.sum(aimed_at * directions, axis=1) / np.maximum(np.linalg.norm(aimed_at, axis=1), 1e-9)
        error = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
        return motors, error, held, pinch, float(np.linalg.norm(tips[THUMB] - tips[INDEX]))
