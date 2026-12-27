"""Stage 3 on one control tick: smoothing -> wrist mapping -> arm IK -> fingers (design doc 4.2).

`Retargeter.tick()` takes the latest HandPose3D and the arm's measured angles and gives the goals of
the tick. It holds (no goals) when the hand is not seen well enough for `valid_frames` ticks, when
the IK keeps failing, or when a joint is seen moving against its command. That last watch is what
catches a wrong sign in mount.json: the IK plans in the model and cannot see it. Holding drops the
wrist reference, so following resumes from where the hand and the arm are.
"""

import logging
import math
from collections import deque
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import numpy as np

from handpose import HandPose3D
from mapping import ARM_JOINTS
from retarget import sim2rl_kin
from retarget.arm_ik import ArmIk, ArmIkConfig
from retarget.frames import TRANSLATION_MODES, Workspace, WristMapper
from retarget.hand_ik import HandIkConfig, HandRetarget
from retarget.units import ArmUnits, HandUnits
from smooth import BETA_PER_METRE, HandPoseSmoother

logger = logging.getLogger(__name__)

TABLE_PATH = Path(__file__).resolve().parent.parent / "assets" / "amazinghand_fk_table.npz"
#: hand_mount の動ける範囲 [m]。腕の到達範囲 (x <= 0.35) とテーブル面 (z = 0) から決めた既定値。
DEFAULT_WORKSPACE = {"min": [0.12, -0.18, 0.05], "max": [0.32, 0.18, 0.35]}


@dataclass
class RetargetConfig:
    min_cutoff_hz: float = 1.0  # One-Euro filter on the joints
    beta: float = BETA_PER_METRE
    rot_min_cutoff_hz: float = 1.0  # One-Euro rule on the wrist rotation
    rot_beta: float = 2.0
    min_confidence: float = 0.4  # HandPose3D.is_valid(): mean confidence of the wrist and knuckles
    valid_frames: int = 3  # the hand may be lost this many ticks before the arm holds
    pos_scale: float = 1.0  # hand motion -> hand mount motion
    rot_scale: float = 1.0
    workspace: dict | None = field(default_factory=lambda: dict(DEFAULT_WORKSPACE))  # None = no box
    translation: str = "wrist"  # wrist = relative to the engage pose; base = in the robot's frame
    camera_to_base: list | None = None  # 4x4, for translation "base" (pc/calib_camera.py)
    arm: dict = field(default_factory=dict)  # ArmIkConfig
    hand: dict = field(default_factory=dict)  # HandIkConfig, plus "units" (HandUnits)
    ik_fail_frames: int = 5  # consecutive failed QPs before the arm holds
    wrong_way_frames: int = 8  # ticks over which a joint is seen moving against its command
    wrong_way_deg: float = 5.0  # the command has to add up to this much before it counts

    @classmethod
    def from_dict(cls, data: dict | None) -> "RetargetConfig":
        data = dict(data or {})
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown retarget option(s): {sorted(unknown)}")
        config = cls(**data)
        if config.translation not in TRANSLATION_MODES:
            raise ValueError(f"retarget.translation must be one of {TRANSLATION_MODES}")
        if config.translation == "base" and config.camera_to_base is None:
            raise ValueError("retarget.translation 'base' needs camera_to_base (pc/calib_camera.py)")
        if config.workspace is not None:
            Workspace.from_dict(config.workspace)
        return config


@dataclass
class RetargetTick:
    """The goals of one tick. `ok` is False while holding, and `reason` says why. With `ok` True
    and `reason` "ik_failed" the arm could not step (it holds where it is) but the fingers follow."""

    ok: bool
    arm_rad: np.ndarray | None = None  # (5,) joint goal, model radians
    curls: dict[str, float] | None = None  # smoothed finger curls (hand.mode curl)
    motors_deg: np.ndarray | None = None  # (8,) smoothed MJCF motor angles (hand.mode motors)
    aim_error_deg: np.ndarray | None = None  # (3,) robot fingertip to where it was aimed (hand.mode motors)
    pinch: float | None = None  # how far the thumb is into the robot's pinch, 0..1 (hand.mode motors)
    pinch_gap_m: float | None = None  # robot thumb tip to index tip (hand.mode motors)
    solution: object = None  # the QP-IK's diagnostics (IkSolution)
    clamped: bool = False  # the wrist target was outside the workspace
    mirrored: bool = False  # following a left hand
    reason: str | None = None
    pose: HandPose3D | None = None  # the smoothed pose that was followed


class Retargeter:
    """HandPose3D -> joint goals for one robot, in the units of sim2rl's model."""

    def __init__(
        self,
        config: RetargetConfig,
        arm: ArmIk,
        hand: HandRetarget,
        hand_units: HandUnits,
        mapper: WristMapper,
        smoother: HandPoseSmoother | None = None,
    ):
        self.config = config
        self.arm = arm
        self.units = arm.units
        self.hand = hand
        self.hand_units = hand_units
        self.mapper = mapper
        self.smoother = smoother if smoother is not None else HandPoseSmoother(
            config.min_cutoff_hz, config.beta, config.rot_min_cutoff_hz, config.rot_beta
        )
        self._time: float | None = None  # the control loop's clock: the filter runs per tick
        self.reset()

    @classmethod
    def from_config(cls, data: dict | None = None) -> "Retargeter":
        """From the `retarget:` section of a config: loads the FK table, mount.json and the MJCF."""
        config = RetargetConfig.from_dict(data)
        table = sim2rl_kin.load("fk_lookup").load_table(TABLE_PATH)
        arm = ArmIk(ArmUnits.from_mount(sim2rl_kin.load_mount()), table, ArmIkConfig.from_dict(config.arm))
        hand = HandRetarget(
            table, arm.hand.knuckles, arm.hand.finger_lengths_m, HandIkConfig.from_dict(config.hand)
        )
        workspace = None if config.workspace is None else Workspace.from_dict(config.workspace)
        mapper = WristMapper(
            arm.hand_to_site, config.pos_scale, config.rot_scale, workspace, config.translation, config.camera_to_base
        )
        return cls(config, arm, hand, HandUnits.from_dict(config.hand.get("units")), mapper)

    def reset(self, fingers: bool = True) -> None:
        """Hold: drop the wrist reference and the IK's memory. `fingers` also forgets the finger
        filters, so they start from the hand as it is when following resumes."""
        self.mapper.reset()
        self.smoother.reset()
        self.arm.reset()
        if fingers:
            self.hand.reset()
        self._pose: HandPose3D | None = None
        self._invalid = 0
        self._dq_prev = np.zeros(len(ARM_JOINTS))
        self._ik_failures = 0
        self._tripped: str | None = None
        self._q_last: np.ndarray | None = None
        self._commands: deque = deque(maxlen=self.config.wrong_way_frames)
        self._steps: deque = deque(maxlen=self.config.wrong_way_frames)

    def arm_to_normalized(self, rad) -> np.ndarray:
        """Joint goals (model radians) in lerobot's units (-100..100), as the robot takes them."""
        return self.units.model_to_normalized(rad)

    def hand_servo_deg(self, motors_deg) -> np.ndarray:
        """MJCF motor angles (deg) as the fork's `_move_hand` takes them."""
        return self.hand_units.to_servo_angles(motors_deg)

    def _wrong_way(self, q: np.ndarray) -> str | None:
        """The joint that moved against its command over the last ticks, if any.

        The command has to have been mostly one way round and to add up to `wrong_way_deg`; the
        measured motion has to be the other way round, by at least 30 % of it. An arm that is still
        turning after a reversal is not caught by that.
        """
        step = np.zeros(len(q)) if self._q_last is None else q - self._q_last
        self._q_last = q.copy()
        self._steps.append(step)
        if len(self._commands) < self._commands.maxlen or len(self._steps) < self._steps.maxlen:
            return None
        net = np.sum(self._commands, axis=0)
        travel = np.sum(self._steps, axis=0)
        one_way = (np.abs(net) >= math.radians(self.config.wrong_way_deg)) & (
            np.abs(net) >= 0.6 * np.sum(np.abs(self._commands), axis=0)
        )
        opposite = (net * travel < 0.0) & (np.abs(travel) >= 0.3 * np.abs(net))
        wrong = np.nonzero(one_way & opposite)[0]
        return ARM_JOINTS[int(wrong[0])] if len(wrong) else None

    def tick(self, pose: HandPose3D | None, q_measured, dt_s: float) -> RetargetTick:
        """One control tick. `q_measured` are the arm's measured angles (model radians) and `dt_s`
        the time since the last tick."""
        cfg = self.config
        self._time = 0.0 if self._time is None else self._time + max(dt_s, 0.0)
        if pose is not None and pose.is_valid(cfg.min_confidence):
            self._invalid = 0
            self._pose = self.smoother(replace(pose, timestamp=self._time))
        else:
            self._invalid += 1
        if self._pose is None or self._invalid >= cfg.valid_frames:
            self.reset(fingers=False)
            return RetargetTick(False, reason="no_pose" if pose is None else "low_confidence")
        smooth = self._pose

        q = np.clip(np.asarray(q_measured, dtype=float), self.arm.q_min, self.arm.q_max)
        if not self.mapper.engaged:  # (re)engage: the current poses are the reference
            mount = self.arm.forward(q)
            self.mapper.engage(smooth, mount.position, mount.rotation)
            self._dq_prev = np.zeros(len(q))
            self._ik_failures = 0
            self._q_last = q.copy()
            self._commands.clear()
            self._steps.clear()
        if self._tripped is None and (wrong := self._wrong_way(q)) is not None:
            self._tripped = wrong
            self.mapper.reset()
            logger.error(f"{wrong} が指令と逆向きに動いています。mount.json の sign を確認してください。")
        if self._tripped is not None:
            return RetargetTick(False, reason=f"wrong_way:{self._tripped}", pose=smooth)
        if dt_s <= 0.0:  # the first tick has no time step to plan over
            return RetargetTick(False, reason="no_time", pose=smooth)

        target = self.mapper.target(smooth)
        goal, solution = self.arm.solve(q, target, dt_s, self._dq_prev)
        reason = None
        if solution.ok:
            self._ik_failures = 0
            self._dq_prev = solution.dq.copy()
            self._commands.append(solution.dq.copy())
        else:  # no feasible step (pressed into the table at speed, say): the arm holds, the fingers follow
            self._ik_failures += 1
            self._dq_prev = np.zeros(len(q))
            self._commands.append(np.zeros(len(q)))
            if self._ik_failures >= cfg.ik_fail_frames:
                self.mapper.reset()  # the reference is taken again from where the arm is
            reason = "ik_failed"

        fingers = self.hand.update(smooth, dt_s)
        return RetargetTick(
            True,
            goal,
            fingers.curls,
            fingers.motors_deg,
            aim_error_deg=fingers.aim_error_deg,
            solution=solution,
            clamped=target.clamped,
            mirrored=target.mirrored,
            reason=reason,
            pose=smooth,
            pinch=fingers.pinch,
            pinch_gap_m=fingers.pinch_gap_m,
        )
