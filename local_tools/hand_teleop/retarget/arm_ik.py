"""The arm: the QP-IK of sim2rl on the integrated MJCF, in the units of the real robot.

The model is the one sim2rl trains on (sim2rl/assets/robots/so102_amazing_hand), with a table plane
at z = 0 of the base frame. The fingers stay at the reference pose of the FK table (every motor at
0 degrees): closing their loops takes 10 ms a time on the Pi, too slow for a control tick. `solve()`
gives the joint goal of one tick in model radians; units.ArmUnits converts it for the robot.

Position comes first. The arm has five joints and cannot hold a hand pose while it moves, and an
IK that insists on the orientation stays where it is (the orientation it has is the one that keeps
the error at zero). So the orientation is weighted low, and when the hand mount has not come
closer to its target for `stuck_ticks` the weight is dropped further until it has.
"""

import logging
import os
from dataclasses import dataclass, fields, replace

import mujoco
import numpy as np

from mapping import ARM_JOINTS
from retarget import sim2rl_kin
from retarget.frames import WristTarget
from retarget.units import ArmUnits

logger = logging.getLogger(__name__)

SITE = "hand_mount"
FINGERS = (1, 2, 3, 4)  # index, middle, ring, thumb (mount.json hand_fingers)
TIP_SITES = ("tip1", "tip2", "tip3", "tip4")  # kept above the table by a hard floor, with the hand mount
RELAXED_ORIENTATION = 0.01  # the orientation weight while the arm is unsticking itself


@dataclass(frozen=True)
class ArmIkConfig:
    """Limits and weights of the QP-IK. Angles in degrees here, radians in the QP."""

    dq_max_deg: float = 90.0  # per joint, per second
    ddq_max_deg: float = 360.0  # per joint, per second squared
    joint_margin_deg: float = 2.0  # the arm stays this far inside the joint range
    min_distance_m: float = 0.01  # kept from the table plane and the base
    table: bool = True  # a barrier against the table plane at z = 0
    collision: bool = True  # barriers between the links as well
    position_weight: float = 1.0
    orientation_weight: float = 0.1  # above about 0.15 a 5-DoF arm stops following (see the module)
    posture_weight: float = 1e-3
    nominal_pose: str = "home"  # the pose the redundant joints drift toward (mount.json `poses`)
    stuck_ticks: int = 30  # no progress for this many ticks, and ...
    stuck_m: float = 0.05  # ... still this far from the target: the orientation gives way

    @classmethod
    def from_dict(cls, data: dict | None) -> "ArmIkConfig":
        data = dict(data or {})
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown arm option(s): {sorted(unknown)}")
        return cls(**data)


@dataclass(frozen=True)
class HandFrame:
    """The robot's hand, as the human one is mapped onto it. Frames: the `hand_mount` site."""

    to_site: np.ndarray  # (3, 3) human wrist frame -> site frame (the same construction rule)
    palm_length_m: float  # hand root -> the middle of the index and ring knuckles
    knuckles: np.ndarray  # (4, 3) the motor 1 joints, in the robot's palm frame
    finger_lengths_m: np.ndarray  # (4,) longest knuckle-to-fingertip distance


class ArmIk:
    """Differential IK of the five arm joints, driving the `hand_mount` site."""

    def __init__(self, units: ArmUnits, table, config: ArmIkConfig | None = None, directory=None):
        self.config = config if config is not None else ArmIkConfig()
        self.units = units
        directory = sim2rl_kin.robot_dir() if directory is None else os.fspath(directory)
        mount = sim2rl_kin.load_mount(directory)
        if str(table.model) != mount["model"]:
            raise SystemExit(
                f"FK テーブルは {table.model} 向きですが、mount.json のモデルは {mount['model']} です。"
                " sim2rl で `uv run python -m sim2rl.kin.fk_table` を実行して作り直してください。"
            )
        spec = mujoco.MjSpec.from_file(os.path.join(directory, mount["model"]))
        if self.config.table:
            spec.worldbody.add_geom(
                type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[0.0, 0.0, 0.0], size=[1.0, 1.0, 0.1]
            )
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:] = table.qpos_ref  # fingers with their loops closed, arm at 0

        ik = sim2rl_kin.load("qp_ik")
        ids = [self.model.joint(name).id for name in ARM_JOINTS]
        ranges = self.model.jnt_range[ids]
        cfg, count = self.config, len(ARM_JOINTS)
        self.q_min, self.q_max = ranges[:, 0].copy(), ranges[:, 1].copy()
        limits = ik.IkLimits(
            q_min=self.q_min,
            q_max=self.q_max,
            dq_max=np.full(count, np.radians(cfg.dq_max_deg)),
            ddq_max=np.full(count, np.radians(cfg.ddq_max_deg)),
            joint_margin=np.radians(cfg.joint_margin_deg),
            min_distance=cfg.min_distance_m,
        )
        self._weights = ik.IkWeights(
            position=cfg.position_weight, orientation=cfg.orientation_weight, posture=cfg.posture_weight
        )
        self.ik = ik.DifferentialIk(
            self.model, self.data, ARM_JOINTS, SITE, limits, self._weights, cfg.collision, guards=TIP_SITES
        )
        if cfg.table and cfg.collision and self.ik.plane_pairs == 0:
            raise SystemExit("テーブル面が QP-IK の監視するペアに入っていません。sim2rl/kin/qp_ik.py を確認してください。")
        self.q_nominal = np.radians([mount["poses"][cfg.nominal_pose]["model_deg"][j] for j in ARM_JOINTS])
        self.hand = self._hand_frame(table, mount)
        self.reset()

    @property
    def hand_to_site(self) -> np.ndarray:
        return self.hand.to_site

    @property
    def palm_length_m(self) -> float:
        return self.hand.palm_length_m

    @property
    def relaxed(self) -> bool:
        """The orientation has given way because the arm was not getting closer to its target."""
        return self.ik.weights.orientation != self._weights.orientation

    def reset(self) -> None:
        self._closest = np.inf  # the smallest distance to the target since the last improvement
        self._idle = 0  # ticks without getting closer

    def _hand_frame(self, table, mount: dict) -> HandFrame:
        """How the human hand maps onto the robot's (see HandFrame). The robot's hand frame is built
        by the rule of the human wrist frame (sim2rl.kin.fk_table.palm_frame_of)."""
        root = self.model.body(mount["mount"]["hand_body"]).id
        if self.model.body(root).parentid[0] != self.model.body(mount["mount"]["parent_body"]).id:
            raise SystemExit("mount.json の hand_body が、site のある body の直下にありません。")
        mujoco.mj_kinematics(self.model, self.data)
        site_to_root = self.data.site_xmat[self.model.site(SITE).id].reshape(3, 3).T @ self.data.xmat[root].reshape(3, 3)
        palm = site_to_root @ table.palm_frame[:3, :3]  # the robot's palm frame, in the site frame
        rotation, origin = self.data.xmat[root].reshape(3, 3), self.data.xpos[root]
        knuckles = np.array([rotation.T @ (self.data.xpos[self.model.joint(f"finger{k}_motor1").bodyid[0]] - origin) for k in FINGERS])
        tips = np.asarray(table.tips, dtype=float).reshape(4, -1, 3)
        return HandFrame(
            to_site=palm,
            palm_length_m=float(np.linalg.norm(0.5 * (knuckles[0] + knuckles[2]))),
            knuckles=knuckles @ table.palm_frame[:3, :3],  # -> the robot's palm frame
            finger_lengths_m=np.linalg.norm(tips - knuckles[:, None, :], axis=-1).max(axis=1),
        )

    def forward(self, q) -> WristTarget:
        """Pose of the hand mount at the arm angles `q` (model radians)."""
        position, rotation = self.ik.forward(np.clip(np.asarray(q, dtype=float), self.q_min, self.q_max))
        return WristTarget(position, rotation)

    def _follow(self, error: float) -> None:
        """Keep the orientation from holding the arm back (see the module docstring)."""
        cfg = self.config
        if error < self._closest - 1e-3:
            self._closest, self._idle = error, 0
        else:
            self._idle += 1
        if not self.relaxed and self._idle >= cfg.stuck_ticks and error > cfg.stuck_m:
            logger.warning(f"手先が目標に近づきません ({error * 100:.0f} cm): 向きの重みを下げて追従します。")
            self.ik.weights = replace(self._weights, orientation=RELAXED_ORIENTATION)
        elif self.relaxed and error < 0.5 * cfg.stuck_m:
            self.ik.weights = self._weights
            self._closest = error

    def solve(self, q, target: WristTarget, dt: float, dq_prev=None):
        """The joint goal for this tick (model radians) and the QP-IK's diagnostics (`ok` False when
        the arm holds). The fingertips and the hand mount never go below the table plane: they slow
        down into it and stop on it, however fast the hand is driven."""
        q = np.clip(np.asarray(q, dtype=float), self.q_min, self.q_max)
        self._follow(float(np.linalg.norm(target.position - self.ik.forward(q)[0])))
        solution = self.ik.solve(q, target.position, target.rotation, dt, dq_prev=dq_prev, q_nominal=self.q_nominal)
        if not solution.ok:  # no feasible step (pressed into the table at speed, say): hold
            return q.copy(), solution
        return q + solution.dq, solution
