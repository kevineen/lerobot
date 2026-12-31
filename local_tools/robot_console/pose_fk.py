#!/usr/bin/env python
"""Arm kinematics of the integrated SO-102 + AmazingHand model for the console, numpy only.

The console cannot afford MuJoCo on a 3.8 GB Pi (the real-robot mode already takes ~400 MB with
torch, and MuJoCo adds ~180 MB), so the part of the model the pose readout needs is exported once
by `build_pose_fk_cache.py`: the five arm joints (body offset, joint anchor and axis) and the
geometry that is rigid with the wrist-roll body — the fingertips with the fingers straight, the
hand's mounting plate (convex hull of its meshes) and the hand mount point — in that body's frame.
`PoseFk` chains the five rotations and transforms those points. The counts -> angle table is
`ArmUnits`, moved into the calibration's homing frame like everywhere else (F-20261230-01).
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_CACHE = HERE / "pose_fk_cache.json"


def rot_axis(axis, angle) -> np.ndarray:
    """Rodrigues' rotation matrix: rotation by `angle` [rad] about the unit vector `axis`."""
    axis = np.asarray(axis, dtype=float)
    c, s = math.cos(angle), math.sin(angle)
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) * c + s * k + (1.0 - c) * np.outer(axis, axis)


def quat_to_mat(quat_wxyz) -> np.ndarray:
    w, x, y, z = (float(v) for v in quat_wxyz)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def transform(rot, pos) -> np.ndarray:
    mat = np.eye(4)
    mat[:3, :3], mat[:3, 3] = rot, np.asarray(pos, dtype=float)
    return mat


def apply(mat, points) -> np.ndarray:
    """World coordinates of `points` (n, 3) given in a frame `mat` (4x4)."""
    return np.asarray(points, dtype=float) @ mat[:3, :3].T + mat[:3, 3]


class PoseFk:
    """Heights of the fingertips, the hand's mounting plate and the hand mount for raw counts."""

    def __init__(self, cache: dict, units):
        self.joints = cache["joints"]
        self.units = units
        self._clearance_cache = cache.get("clearance")  # None in a v1 cache: no floor clearance
        self._sets = None  # the clearance point sets as arrays, built on first use
        self.tips = np.asarray(cache["points"]["tips"], dtype=float)
        self.plate = np.asarray(cache["points"]["plate"], dtype=float)
        self.hand_mount = np.asarray(cache["points"]["hand_mount"], dtype=float)
        self.wrist_body = cache["points"]["frame_body"]

    @classmethod
    def load(cls, cache_path: Path | None, mount: dict, homing_offsets: dict, limits: dict, cache_dir: Path | None = None):
        """From the cache file, mount.json and the servos' current homing offsets and ranges.
        The cache records which model files it was built from; a model that changed since makes
        this raise instead of silently computing with stale geometry."""
        from retarget.units import ArmUnits  # hand_teleop/retarget on sys.path

        cache_path = Path(cache_path) if cache_path else DEFAULT_CACHE
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        base = Path(cache_dir) if cache_dir else cache_path.parent
        for name, digest in cache["source"].items():
            path = base / name
            if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"{path.name} changed since {cache_path.name} was built — rebuild the cache")
        units = ArmUnits.from_mount(mount, homing_offsets=homing_offsets, limits=limits)
        return cls(cache, units)

    def frames(self, raw_counts) -> list:
        """World transform (4x4) of each arm body, in chain order, for the five raw counts."""
        rad = self.units.counts_to_model(np.asarray(raw_counts, dtype=float))
        mats, parent = [], np.eye(4)
        for joint, q in zip(self.joints, rad):
            local = transform(quat_to_mat(joint["body_quat"]), joint["body_pos"])
            anchor = np.asarray(joint["jnt_pos"], dtype=float)
            # MuJoCo turns a hinge by qpos - qpos0 (the joint's reference angle), about its anchor
            hinge = transform(rot_axis(joint["jnt_axis"], float(q) - joint["jnt_ref"]), anchor) @ transform(
                np.eye(3), -anchor
            )
            parent = parent @ local @ hinge
            mats.append(parent.copy())
        return mats

    def heights(self, raw_counts) -> dict:
        """{tip_cm, plate_cm, hand_mount_cm, model_deg} at the pose: lowest fingertip with the
        fingers straight, lowest point of the hand's mounting plate, hand mount point."""
        mats = self.frames(raw_counts)
        frame = mats[[joint["body"] for joint in self.joints].index(self.wrist_body)]
        rot, pos = frame[:3, :3], frame[:3, 3]
        model_deg = np.degrees(self.units.counts_to_model(np.asarray(raw_counts, dtype=float)))
        return {
            "tip_cm": float((self.tips @ rot.T + pos)[:, 2].min()) * 100.0,
            "plate_cm": float((self.plate @ rot.T + pos)[:, 2].min()) * 100.0,
            "hand_mount_cm": float((self.hand_mount @ rot.T + pos)[2]) * 100.0,
            "model_deg": {joint["name"]: float(((d + 180.0) % 360.0) - 180.0) for joint, d in zip(self.joints, model_deg)},
        }

    def has_clearance(self) -> bool:
        return bool(self._clearance_cache)

    def _clearance_sets(self):
        """The cached point sets as arrays (built once; ~6k points, a fraction of a millisecond)."""
        if self._sets is None:
            c = self._clearance_cache
            bodies = [joint["body"] for joint in self.joints]
            self._sets = (
                [(bodies.index(body), np.asarray(points, dtype=float)) for body, points in c["chain_points"].items()],
                np.asarray(c["gripper_points"], dtype=float) if c["gripper_points"] else None,
                [np.asarray(points, dtype=float) for points in c["hand_per_curl"]],
                [np.asarray(points, dtype=float) for points in c["tips_per_curl"]],
            )
        return self._sets

    def clearance(self, raw_counts) -> float:
        """Guaranteed lowest point of the arm and hand above the model floor [m] at the pose, over
        every finger curl — the number `floor_limits.py` shrinks the ranges for, computed from the
        same voxel-reduced point sets (`clearance` in the cache) with numpy alone. NaN without them."""
        arm, hand = self.clearance_parts(raw_counts)
        return min(arm, hand)

    def clearance_parts(self, raw_counts) -> tuple:
        """`(arm, hand)`: the lowest point of the arm's links, and of the hand (gripper frame,
        hand and fingertips over every curl, mounting plate), above the model floor [m]. The arm's
        number is the shoulder housing most of the time (≈ 8 cm however the arm is posed), so the
        hand's own height is what tells the user how close the hand is. (NaN, NaN) without the cache."""
        c = self._clearance_cache
        if not c:
            return float("nan"), float("nan")
        chain, gripper, hand, tips = self._clearance_sets()
        mats = self.frames(raw_counts)
        arm = float("inf")
        for index, points in chain:
            frame = mats[index]
            arm = min(arm, float((points @ frame[2, :3] + frame[2, 3]).min()))  # world z of every point
        frame = mats[[joint["body"] for joint in self.joints].index(self.wrist_body)]
        zrow, zoff = frame[2, :3], frame[2, 3]
        hand_lowest = float("inf")
        for points in [gripper, *hand, *tips]:
            if points is not None and len(points):
                hand_lowest = min(hand_lowest, float((points @ zrow + zoff).min()))
        hand_lowest = min(hand_lowest, float(self.hand_mount @ zrow + zoff))
        pad = float(c["pad_r"])
        return arm - pad, hand_lowest - pad

