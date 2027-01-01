#!/usr/bin/env python
"""Floor-avoidance joint limits for the SO-102 + AmazingHand, computed from the MJCF.

Optional since 2026-12-31: the floor avoidance in daily use is the pose-dependent guard
(`local_tools/floor_guard.py` — the console and the hand teleop look every goal up in the numpy
FK before sending it, with the servos back on their full ranges), because no rectangle holds both
the home pose and the folded resting pose the arm must be *started* from (see the last paragraph
of this docstring). This tool still computes a box, for whoever wants the servos themselves to
refuse out-of-range goals, and its `FloorModel` is the reference the guard's point sets come from.

Samples the calibrated joint space on the integrated MJCF (the same model the hand-tracking
teleop runs its IK on; the base frame z = 0 is the surface the arm stands on), measures the
clearance of the fingertips and of every arm/hand collision mesh, and shrinks the calibrated
ranges of the three pitch joints (shoulder_lift, elbow_flex, wrist_flex) until no sampled pose
with any wrist_roll value dips below a margin above z = 0. shoulder_pan is verified vertical
(excluded from the search) and wrist_roll keeps its full turn: the box must be safe for every
roll angle instead.

Enforcement: the fork's bus clamps every normalized goal write to the calibration range
(`motors_bus.py` _unnormalize), so an applied range protects teleop, dataset recording,
inference and the browser console at once. As an extra, opt-in step the same ranges can be
written into the servos' EEPROM Min/Max_Position_Limit — the servo then refuses out-of-range
goals even when all software is bypassed. `--restore-eeprom` undoes it from the backup.

The simulation is only as good as the raw-counts -> model-angle table (mount.json `joint_map`).
That table belongs to the homing frame the servos were in when it was recorded; here it is moved
into the calibration's frame every run (`ArmUnits.from_mount(..., homing_offsets=...)`), and the
seed pose file must have been recorded in that same frame. A box computed in the wrong frame let
the arm hit the table (so101-lab design_notes F-20261230-01), so `--apply` also wants one
height at the seed pose measured with a ruler on the real arm: the lowest fingertip with the
fingers held straight (`--home-tip-cm`) or the lowest point of the hand's mounting plate
(`--home-wrist-cm`).

The box is one rectangle per joint, so it has to contain every pose the arm must be *started*
from: with the limits in the servos' EEPROM a joint resting outside them cannot be energised
without jumping to the edge, and torque OFF parks the arm wherever gravity puts it (lift on its
stop, forearm folded, hand hanging). The plain search grows outward from the home and may shut
that resting pose out — `--cap JOINT:LO..HI` trades reach on one side for a lower edge on another
(repeatable; the box is grown inside the caps, the default is the calibrated range).

Usage:
    python floor_limits.py                       # report only (read-only, no hardware)
    python floor_limits.py --margin 0.05 --home-wrist-cm 35 --apply   # rewrite the calibration JSON (backup first)
    python floor_limits.py --margin 0.05 --cap elbow_flex:754..1900 --cap wrist_flex:894..3200   # shaped search
    python floor_limits.py --write-eeprom --arm-port /dev/serial/by-id/...   # servo EEPROM (user present!)
    python floor_limits.py --restore-eeprom local_tools/logs/calibration_backup_<ts>.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

LOCAL_TOOLS_DIR = Path(__file__).resolve().parent
HAND_TELEOP_DIR = LOCAL_TOOLS_DIR / "hand_teleop"
sys.path.insert(0, str(HAND_TELEOP_DIR))

import mujoco  # noqa: E402
from mapping import ARM_JOINTS  # noqa: E402  hand_teleop/mapping.py: ["shoulder_pan", ...]
from retarget import sim2rl_kin  # noqa: E402  the validated model directory (see its DEFAULT_ROBOT_DIR)
from retarget.units import ArmUnits  # noqa: E402  counts <-> MJCF radians (mount.json joint_map)

#: the same directory the console reads: the validated sim2rl ba5b64b copy in robot_console/fk_model/
#: when it exists (2027-01-01), else sim2rl's HEAD
DEFAULT_ROBOT_DIR = sim2rl_kin.DEFAULT_ROBOT_DIR
#: the three joints whose calibrated range may shrink; wrist_roll is searched but never shrunk
#: (it keeps its full turn), shoulder_pan is verified vertical and excluded from the search.
SHRINK_JOINTS = ("shoulder_lift", "elbow_flex", "wrist_flex")
SEARCH_JOINTS = SHRINK_JOINTS + ("wrist_roll",)
#: the MJCF hand hinges are pinned at these angles per evaluated pose (worst-case finger curl)
HAND_POSES = (0.0, np.pi / 2, -np.pi / 2)
#: how far the FK fingertip height at the seed pose may be from the ruler measurement [m]
TIP_TOLERANCE_M = 0.05


def load_calibration(fpath: Path) -> dict:
    return json.loads(fpath.read_text())


def homing_offsets(calibration: dict) -> dict:
    """{joint: Homing_Offset [raw counts]} of a calibration file."""
    return {joint: int(entry["homing_offset"]) for joint, entry in calibration.items()}


def frame_shifts(mount: dict, calibration: dict) -> dict:
    """{joint: shift} [raw counts]: how far the servos' homing moved since mount.json's table was
    recorded. A pose recorded then reads `new = old - shift` (mod 4096) now."""
    recorded = mount["joint_map"]["homing_frame"]["homing_offsets"]
    now = homing_offsets(calibration)
    return {joint: float(now[joint]) - float(recorded[joint]) for joint in ARM_JOINTS if joint in now}


def check_seed_frame(seed: dict, calibration: dict) -> list:
    """Joints whose homing offset differs between the seed pose file and the calibration — the
    seed would then be a pose in another frame. Empty when they agree (or the file predates the
    record of the offsets and says nothing)."""
    recorded = seed.get("homing_offsets")
    if not recorded:
        return []
    now = homing_offsets(calibration)
    return [joint for joint, value in recorded.items() if joint in now and int(value) != now[joint]]


#: how far (raw counts) the arm may sit from the saved home pose for the console's ruler
#: measurement to count for it — the console's own ConsoleState.MEASURE_TOL_COUNTS. The arm sags
#: 10–20 counts under the hand's weight when it returns to the home, so "exactly" is never met.
MEASURE_TOL_COUNTS = 30


def recorded_measurement(seed: dict) -> dict:
    """The ruler measurement the console stored with the home pose (home_pose.json `measured`,
    written by its 姿勢チェック panel): {"tip": cm} or {"wrist": cm}, when it was taken with the
    arm in the pose the file saves (within MEASURE_TOL_COUNTS) — {} otherwise."""
    measured = seed.get("measured")
    if not measured or measured.get("part") not in ("tip", "wrist"):
        return {}
    try:
        taken_at = {joint: int(measured["raw_counts"][joint]) for joint in ARM_JOINTS}
        height = float(measured["height_cm"])
    except (KeyError, TypeError, ValueError):
        return {}
    if any(abs(taken_at[joint] - int(seed[joint])) > MEASURE_TOL_COUNTS for joint in ARM_JOINTS):
        return {}  # measured in another pose than the one saved
    return {measured["part"]: height}


def calibration_path(args) -> Path:
    if args.calib:
        return Path(args.calib)
    from lerobot.utils.constants import HF_LEROBOT_CALIBRATION, ROBOTS

    return HF_LEROBOT_CALIBRATION / ROBOTS / "so102_amazing_hand" / f"{args.id}.json"


class FloorModel:
    """MJCF forward kinematics: worst-case min z over the moving arm/hand geoms and tips.

    Only bodies descending from the shoulder-lift body are checked: the base column and the
    shoulder-pan housing are bolted at a fixed height and can never newly hit the floor. The
    full-resolution hull meshes are far too many vertices to transform per sample (310k), so each
    geom is reduced to its convex hull vertices — exact for min-z, since the lowest point of a
    rigidly transformed point set is always a hull vertex — and then voxel-clustered: one point
    per cell of `voxel_cell` [m], with the guaranteed bound `pad_r = cell * sqrt(3) / 2`. The
    clearance reported by `min_clearance` subtracts `pad_r`, so the value is a true lower bound
    of the real clearance. Meshes shared by several geoms are hull-built once. The hand (finger
    hinges + tips) is rigid with respect to the wrist body for a fixed finger pose, so its
    geometry is precomputed once per HAND_POSES in wrist-local coordinates."""

    def __init__(self, robot_dir: Path, voxel_cell: float = 0.004, calibration: dict | None = None):
        self.pad_r = voxel_cell * np.sqrt(3.0) / 2
        mount = json.loads((robot_dir / "mount.json").read_text())
        self.model = mujoco.MjModel.from_xml_path(str(robot_dir / mount["model"]))
        self.data = mujoco.MjData(self.model)
        # mount.json's own recorded poses are raw counts of the frame its table was built in;
        # the servos are read and driven in the calibration's frame, so that is the one used here
        self.units_recorded = ArmUnits.from_mount(mount)
        if calibration is None:
            self.units = self.units_recorded
            self.frame = "mount.json の記録時のまま (キャリブレーション未指定)"
        else:
            homing = homing_offsets(calibration)
            limits = {j: (int(calibration[j]["range_min"]), int(calibration[j]["range_max"])) for j in ARM_JOINTS}
            self.units = ArmUnits.from_mount(mount, homing_offsets=homing, limits=limits)
            self.frame = "キャリブレーションのホーミング座標系"
        self.adr = {j: self.model.jnt_qposadr[self.model.joint(j).id] for j in ARM_JOINTS}
        # worst-case finger curl: every non-arm hinge to the pose angle (clipped), ball joints stay
        arm_jids = {self.model.joint(j).id for j in ARM_JOINTS}
        self.hand_hinges = [
            (self.model.jnt_qposadr[j], tuple(self.model.jnt_range[j]))
            for j in range(self.model.njnt)
            if j not in arm_jids and self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
        ]
        self.tip_ids = [self.model.site(s).id for s in mount["tips"]["sites"]]
        self.hand_mount_id = self.model.site("hand_mount").id
        self.wrist_body = self.model.body(mount["mount"]["hand_body"]).id
        first_hand_jid = min(j for j in range(self.model.njnt) if j not in arm_jids)
        hand_root = int(self.model.jnt_bodyid[first_hand_jid])
        z_root = int(self.model.jnt_bodyid[self.model.joint("shoulder_lift").id])
        self._load_geometry(hand_root, z_root, mount, voxel_cell)
        self._mount_checks(mount)

    def _geom_points(self, g: int) -> np.ndarray:
        """Local-space sample points of one geom: mesh vertices or box corners."""
        gtype = self.model.geom_type[g]
        if gtype == mujoco.mjtGeom.mjGEOM_MESH:
            mid = self.model.geom_dataid[g]
            a, n = self.model.mesh_vertadr[mid], self.model.mesh_vertnum[mid]
            return np.asarray(self.model.mesh_vert[a : a + n], dtype=float)
        if gtype == mujoco.mjtGeom.mjGEOM_BOX:
            sx, sy, sz = self.model.geom_size[g]
            return np.array([[x * sx, y * sy, z * sz] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
        raise RuntimeError(f"unsupported geom type {int(gtype)} for geom {g}")

    def _reduce(self, pts: np.ndarray, cell: float) -> np.ndarray:
        """Convex hull vertices, voxel-clustered to cell centers: every original point lies within
        `pad_r = cell * sqrt(3) / 2` of some returned point, which bounds the estimate from below."""
        pts = np.unique(pts, axis=0)
        if len(pts) <= 4 or cell <= 0:
            return pts
        from scipy.spatial import ConvexHull

        try:
            pts = pts[ConvexHull(pts).vertices]
        except Exception:  # degenerate (flat/collinear) sets: the points themselves are fine
            pass
        keys = np.unique(np.floor(pts / cell).astype(np.int64), axis=0)
        return (keys + 0.5) * cell

    def _is_descendant(self, body: int, root: int) -> bool:
        while body > 0:
            if body == root:
                return True
            body = int(self.model.body_parentid[body])
        return False

    def _load_geometry(self, hand_root: int, z_root: int, mount: dict, cell: float):
        """Split geoms into the arm set (transformed per config) and the hand set (precomputed
        wrist-local per finger pose); drop everything that cannot reach the floor."""
        hull_cache = {}  # mesh id -> reduced points, shared by geoms using the same mesh
        arm_pts, hand_geoms = [], []
        for g in range(self.model.ngeom):
            if self.model.geom_bodyid[g] <= 0:
                continue
            body = int(self.model.geom_bodyid[g])
            if not self._is_descendant(body, z_root):
                continue  # fixed base / pan housing: constant height, never a new floor contact
            mid = self.model.geom_dataid[g]
            if self.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                pts = hull_cache.setdefault(mid, self._reduce(self._geom_points(g), cell))
            else:
                pts = self._reduce(self._geom_points(g), cell)
            if self._is_descendant(body, hand_root):
                hand_geoms.append((g, pts))
            else:
                arm_pts.append((g, pts))
        self._arm_geom = np.concatenate([np.full(len(p), g, dtype=int) for g, p in arm_pts]) if arm_pts else np.zeros(0, dtype=int)
        self._arm_verts = np.concatenate([p for _, p in arm_pts]) if arm_pts else np.zeros((0, 3))
        # the finger pose is fixed per HAND_POSES: express hand geoms + tips in wrist-local frame once
        self._hand_points = []
        self._hand_tips = []
        for hp in HAND_POSES:
            self._set_qpos([0.0] * 5, hp)
            mujoco.mj_kinematics(self.model, self.data)
            # the wrist body's *body* frame (xpos/xmat) — the geom arrays are indexed by geom id
            xw = self.data.xpos[self.wrist_body]
            rw = self.data.xmat.reshape(-1, 3, 3)[self.wrist_body]
            local = []
            for g, pts in hand_geoms:
                world = pts @ self.data.geom_xmat.reshape(-1, 3, 3)[g].T + self.data.geom_xpos[g]
                local.append((world - xw) @ rw)  # rw is orthonormal: inverse transform = transpose
            self._hand_points.append(np.concatenate(local) if local else np.zeros((0, 3)))
            tips = self.data.site_xpos[self.tip_ids]
            self._hand_tips.append((tips - xw) @ rw)

    def _mount_checks(self, mount: dict):
        """The units convention is validated against mount.json's recorded poses (FK truth), in
        the frame the table was recorded in."""
        for name in ("home", "front"):
            pose = mount["poses"][name]
            counts = [pose["raw_counts"][j] for j in ARM_JOINTS]
            pos = self.hand_mount_position(counts, units=self.units_recorded)
            ref = np.asarray(pose["hand_mount_pos_m"], dtype=float)
            if np.linalg.norm(pos - ref) > 1e-3:
                raise RuntimeError(
                    f"FK convention mismatch at the mount.json '{name}' pose: hand_mount "
                    f"{np.round(pos, 4).tolist()} != recorded {ref.tolist()}"
                )

    def _set_qpos(self, arm_counts, hand_pose=None, units=None):
        units = self.units if units is None else units
        self.data.qpos[:] = self.model.qpos0
        rad = units.counts_to_model(np.asarray(arm_counts, dtype=float))
        for j, r in zip(ARM_JOINTS, rad):
            self.data.qpos[self.adr[j]] = r
        if hand_pose is not None:
            for adr, rng in self.hand_hinges:
                self.data.qpos[adr] = min(max(hand_pose, rng[0]), rng[1])

    def hand_mount_position(self, arm_counts, units=None) -> np.ndarray:
        self._set_qpos(arm_counts, units=units)
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self.hand_mount_id].copy()

    def tip_height(self, arm_counts) -> float:
        """Lowest fingertip with the fingers straight [m] — what a ruler measures on the real arm
        (torque off, fingers held straight). The clearance scan is stricter: every finger curl and
        every collision mesh."""
        self._set_qpos(arm_counts, hand_pose=0.0)
        mujoco.mj_kinematics(self.model, self.data)
        return float(self.data.site_xpos[self.tip_ids][:, 2].min())

    def hand_base_height(self, arm_counts) -> float:
        """Lowest point of the hand's mounting interface (the plate between the wrist and the
        hand) [m]: rigid, so no finger pose is involved — the easier thing to measure."""
        self._set_qpos(arm_counts, hand_pose=0.0)
        mujoco.mj_kinematics(self.model, self.data)
        xmat = self.data.geom_xmat.reshape(-1, 3, 3)
        lowest = np.inf
        for g in range(self.model.ngeom):
            if int(self.model.geom_bodyid[g]) != self.wrist_body:
                continue
            try:
                pts = self._geom_points(g)  # mesh vertices or box corners, local
            except RuntimeError:
                continue  # sphere / capsule & co: not a corner of the plate
            lowest = min(lowest, float((pts @ xmat[g].T + self.data.geom_xpos[g])[:, 2].min()))
        return float(lowest) if np.isfinite(lowest) else float(self.data.site_xpos[self.hand_mount_id][2])

    def evaluate(self, arm_counts):
        """(hand_mount_pos, raw min z over the reduced arm/hand point sets — subtract pad_r
        for the guaranteed clearance)."""
        self._set_qpos(arm_counts)
        mujoco.mj_kinematics(self.model, self.data)
        hm = self.data.site_xpos[self.hand_mount_id].copy()
        xpos = self.data.geom_xpos
        xmat = self.data.geom_xmat.reshape(-1, 3, 3)
        # world z of a transformed point = the z row of the rotation dotted with the point + z offset
        best = float("inf")
        if len(self._arm_verts):
            z = np.einsum("vi,vi->v", xmat[self._arm_geom][:, 2, :], self._arm_verts) + xpos[self._arm_geom][:, 2]
            best = float(z.min())
        xw = self.data.xpos[self.wrist_body]
        rw = self.data.xmat.reshape(-1, 3, 3)[self.wrist_body][2, :]
        for pts, tips in zip(self._hand_points, self._hand_tips):
            if len(pts):
                best = min(best, float((rw @ pts.T + xw[2]).min()))
            best = min(best, float((rw @ tips.T + xw[2]).min()))
        return hm, min(best, float(hm[2]))

    def min_clearance(self, arm_counts):
        """Guaranteed min z for one arm configuration (counts): raw estimate minus the voxel pad."""
        return self.evaluate(arm_counts)[1] - self.pad_r


def grid_counts(low, high, levels):
    return [low + (high - low) * i / (levels - 1) for i in range(levels)]


def scan(model: FloorModel, box, roll_range, pan_mid, levels, roll_levels, rng=None, count_cap=None, stop_below=None):
    """Configs on the box grid (plus optional random ones) -> [((lift, elbow, flex, roll), clearance)].

    shoulder_pan is fixed at `pan_mid`: it is verified vertical and carries no height information.
    With `stop_below`, the scan returns as soon as one config dips below it (early exit)."""
    lows = [box[j][0] for j in SHRINK_JOINTS]
    highs = [box[j][1] for j in SHRINK_JOINTS]
    axes = [grid_counts(low, high, levels) for low, high in zip(lows, highs)]
    rolls = grid_counts(roll_range[0], roll_range[1], roll_levels)
    combos = [
        (lift, elbow, flex, roll) for lift in axes[0] for elbow in axes[1] for flex in axes[2] for roll in rolls
    ]
    if rng is not None and count_cap:
        extra = np.stack(
            [
                rng.uniform(lows[0], highs[0], count_cap),
                rng.uniform(lows[1], highs[1], count_cap),
                rng.uniform(lows[2], highs[2], count_cap),
                rng.uniform(roll_range[0], roll_range[1], count_cap),
            ],
            axis=1,
        )
        combos = combos + [tuple(row) for row in extra]
    samples = []
    for combo in combos:
        clearance = model.min_clearance((pan_mid,) + combo)
        samples.append((combo, clearance))
        if stop_below is not None and clearance < stop_below:
            break
    return samples


def in_box(counts, box):
    return all(box[j][0] <= c <= box[j][1] for j, c in zip(SHRINK_JOINTS, counts[:3]))


def apply_caps(limits, caps):
    """Narrow the search limits with `JOINT:LO..HI` strings; the box is grown inside the result.

    A cap outside the calibrated range is clipped to it (it cannot widen the search). Raises
    ValueError for a malformed cap, an unknown joint, or a cap that leaves no span."""
    capped = {j: tuple(float(v) for v in limits[j]) for j in SHRINK_JOINTS}
    for cap in caps:
        joint, sep, span = cap.partition(":")
        lo_s, sep2, hi_s = span.partition("..")
        try:
            lo, hi = float(lo_s), float(hi_s)
            if not (sep and sep2 and lo < hi):
                raise ValueError
        except ValueError:
            raise ValueError(f"--cap {cap!r} is not of the form JOINT:LO..HI") from None
        if joint not in capped:
            raise ValueError(f"--cap {cap!r}: '{joint}' is not one of {', '.join(SHRINK_JOINTS)}")
        clipped = (max(capped[joint][0], lo), min(capped[joint][1], hi))
        if clipped[0] >= clipped[1]:
            raise ValueError(f"--cap {cap!r} leaves no range for {joint} (calibrated {capped[joint]})")
        capped[joint] = clipped
    return capped


def tighten_box(samples, box, margin, lattice=64, min_span=150.0):
    """Pull box edges inward past the violating configs a verification scan found (no FK).

    Each violating configuration is excluded by the cheapest edge pull — one lattice step of the
    current box span past the violating value. wrist_roll is never pulled. Returns (box, pulls)."""
    box = {j: list(v) for j, v in box.items()}
    violating = sorted([(c, z) for c, z in samples if z < margin], key=lambda item: item[1])
    pulls = 0
    for counts, _z in violating:
        if not in_box(counts, box):
            continue  # an earlier pull already excluded this configuration
        options = []
        for idx, joint in enumerate(SHRINK_JOINTS):
            value = counts[idx]
            lo, hi = box[joint]
            if hi - lo <= min_span:
                continue
            step = (hi - lo) / lattice
            lo_new = lo + (np.floor((value - lo) / step) + 1) * step
            hi_new = hi - (np.floor((hi - value) / step) + 1) * step
            if lo_new > lo and hi - lo_new >= min_span:
                options.append((lo_new - lo, joint, "min", lo_new))
            if hi_new < hi and hi_new - lo >= min_span:
                options.append((hi - hi_new, joint, "max", hi_new))
        if not options:
            continue
        _cost, joint, edge, new_value = min(options, key=lambda o: o[0])
        box[joint][0 if edge == "min" else 1] = new_value
        pulls += 1
    return box, pulls


def grow_box(model, box, limits, roll_range, pan_mid, margin, rng, levels=7, roll_levels=4, random=500, min_inc=40.0):
    """Grow a safe seed box outward toward the calibrated limits, edge by edge (round-robin).

    Every candidate edge extension must pass a sampled scan (grid + random, early exit on the
    first config below `margin`); a failing extension is halved until it passes or the step
    becomes smaller than `min_inc`. wrist_roll keeps its full range and is inside every scan, so
    the box stays safe for any roll angle. Returns (box, tests)."""
    todo = [(j, side) for j in SHRINK_JOINTS for side in (0, 1)]
    tests = 0
    rounds = 0
    while todo and rounds < 40:
        rounds += 1
        for joint, side in list(todo):
            lo, hi = box[joint]
            limit = limits[joint][side]
            inc = abs(limit - (lo if side == 0 else hi))
            reached = False
            while inc >= min_inc:
                cand = {k: list(v) for k, v in box.items()}
                cand[joint][side] = lo - inc if side == 0 else hi + inc
                samples = scan(
                    model, cand, roll_range, pan_mid, levels, roll_levels, rng=rng, count_cap=random, stop_below=margin
                )
                tests += 1
                if all(z >= margin for _, z in samples):
                    box[joint][side] = cand[joint][side]
                    reached = abs(box[joint][side] - limit) < 1.0
                    break
                inc /= 2
            if reached or inc < min_inc:
                todo.remove((joint, side))
    return box, tests


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--margin", type=float, default=0.02, help="clearance to keep above z=0 [m] (default 0.02)")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_ROBOT_DIR, help="MJCF + mount.json directory")
    ap.add_argument("--calib", type=Path, default=None, help="calibration JSON (default: the lerobot cache path)")
    ap.add_argument("--id", default="amazing_hand_follower", help="calibration id when --calib is not given")
    ap.add_argument("--roll-levels", type=int, default=5, help="grid levels for wrist_roll")
    ap.add_argument("--confirm-grid", type=int, default=15, help="grid levels for the verification scans")
    ap.add_argument("--random", type=int, default=2000, help="random extra configs per verification scan")
    ap.add_argument("--seed", type=Path, default=None, metavar="JSON", help="seed pose JSON with raw counts (default: local_tools/config/home_pose.json)")
    ap.add_argument(
        "--cap",
        action="append",
        default=[],
        metavar="JOINT:LO..HI",
        help="keep the search inside these counts for one joint, repeatable (e.g. elbow_flex:754..1900): trade "
        "reach on one side for a lower edge on another, so the arm's resting pose stays inside the box",
    )
    ap.add_argument(
        "--home-tip-cm",
        type=float,
        default=None,
        metavar="CM",
        help="ruler check, variant A: lowest fingertip height at the seed pose with the fingers held "
        "straight (torque off, arm held in the pose)",
    )
    ap.add_argument(
        "--home-wrist-cm",
        type=float,
        default=None,
        metavar="CM",
        help="ruler check, variant B: lowest point of the hand's mounting plate (between the wrist and "
        "the hand) at the seed pose. One of the two is required for --apply: it is the check that "
        "the simulated arm is the real one",
    )
    ap.add_argument("--apply", action="store_true", help="write the shrunk ranges into the calibration JSON")
    ap.add_argument("--write-eeprom", action="store_true", help="also write Min/Max_Position_Limit to the servos")
    ap.add_argument("--restore-eeprom", type=Path, default=None, metavar="BACKUP", help="restore servo EEPROM + JSON from a backup")
    ap.add_argument("--arm-port", default=None, help="serial port for --write-eeprom / --restore-eeprom")
    args = ap.parse_args()

    if args.restore_eeprom:
        return restore_eeprom(args)

    calib_fpath = calibration_path(args)
    calibration = load_calibration(calib_fpath)
    print(f"calibration: {calib_fpath}")

    model = FloorModel(args.model_dir, calibration=calibration)
    mount = json.loads((args.model_dir / "mount.json").read_text())
    shifts = frame_shifts(mount, calibration)
    print(
        "raw-counts -> model table: mount.json recorded with homing "
        f"{mount['joint_map']['homing_frame']['homing_offsets']}, moved into the calibration's frame "
        f"(shift [counts] {dict((j, round(s)) for j, s in shifts.items())})"
    )
    roll_range = (
        int(calibration["wrist_roll"]["range_min"]),
        int(calibration["wrist_roll"]["range_max"]),
    )
    box0 = {j: (int(calibration[j]["range_min"]), int(calibration[j]["range_max"])) for j in SHRINK_JOINTS}
    pan_lo = int(calibration["shoulder_pan"]["range_min"])
    pan_hi = int(calibration["shoulder_pan"]["range_max"])
    pan_mid = (pan_lo + pan_hi) / 2
    base5 = [pan_mid] + [int(calibration[j]["range_min"]) for j in SHRINK_JOINTS] + [sum(roll_range) / 2]
    a = model.min_clearance([pan_lo] + base5[1:])
    b = model.min_clearance([pan_hi] + base5[1:])
    if abs(a - b) >= 1e-6:
        print("ABORT: shoulder_pan changes the height — it must join the search first.")
        return 1
    print(f"shoulder_pan is vertical (clearance at both ends: {min(a, b):.3f} m) — excluded from the search")

    try:
        capped = apply_caps(box0, args.cap)
    except ValueError as exc:
        print(f"ABORT: {exc}")
        return 1
    caps_active = {j: list(v) for j, v in capped.items() if tuple(v) != tuple(float(x) for x in box0[j])}
    if caps_active:
        print(f"search kept inside --cap: {caps_active} (calibrated range elsewhere)")

    # the seed pose anchors the safe box: the recorded home pose by default
    rng = np.random.default_rng(0)
    seed_fpath = Path(args.seed) if args.seed else LOCAL_TOOLS_DIR / "config" / "home_pose.json"
    seed_source = str(seed_fpath) if seed_fpath.is_file() else "mount.json home"
    if seed_fpath.is_file():
        seed_raw = json.loads(seed_fpath.read_text())
        stale = check_seed_frame(seed_raw, calibration)
        if stale:
            print(
                "ABORT: the seed pose file was recorded in another homing frame (homing_offset differs "
                f"for {stale}). Re-record it (local_tools/save_home_pose.py) in the calibration's frame."
            )
            return 1
    else:
        seed_raw = dict(mount["poses"]["home"]["raw_counts"])
        for joint, shift in shifts.items():  # mount.json's counts belong to its recorded frame
            seed_raw[joint] = (float(seed_raw[joint]) - shift) % 4096
    seed5 = [float(seed_raw[j]) for j in ARM_JOINTS]
    seed = seed5[1:4]
    print(f"seed pose: {seed_source} — {dict(zip(ARM_JOINTS, [round(s) for s in seed5]))}")
    if not in_box(seed, capped):
        outside = {j: (round(s), capped[j]) for j, s in zip(SHRINK_JOINTS, seed) if not capped[j][0] <= s <= capped[j][1]}
        print(f"ABORT: the seed pose lies outside the --cap limits {outside} — the box is grown from the seed.")
        return 1
    tip_cm = model.tip_height(seed5) * 100
    hand_cm = model.hand_mount_position(seed5)[2] * 100
    base_cm = model.hand_base_height(seed5) * 100
    print(
        f"FK at the seed pose: lowest fingertip (fingers straight) {tip_cm:.1f} cm, hand mount {hand_cm:.1f} cm, "
        f"lowest point of the hand's mounting plate {base_cm:.1f} cm"
    )
    fk_heights = {"tip": tip_cm, "wrist": base_cm}
    labels = {"tip": "lowest fingertip, fingers straight", "wrist": "hand's mounting plate"}
    measured = {part: value for part, value in (("tip", args.home_tip_cm), ("wrist", args.home_wrist_cm)) if value is not None}
    if seed_fpath.is_file():
        from_file = {part: value for part, value in recorded_measurement(seed_raw).items() if part not in measured}
        if from_file:
            print(f"ruler measurement recorded with the home pose: {from_file} cm")
        measured.update(from_file)
    if not measured:
        print(
            "  not checked against the real arm: hold the arm in the seed pose (torque off), measure with a "
            "ruler and pass --home-tip-cm (lowest fingertip, fingers held straight) or --home-wrist-cm (lowest "
            "point of the hand's mounting plate) — or record it in the console's 姿勢チェック panel. "
            "One of them is required for --apply."
        )
    for part, value in measured.items():
        if abs(value - fk_heights[part]) > TIP_TOLERANCE_M * 100:
            print(
                f"ABORT: FK puts the {labels[part]} at {fk_heights[part]:.1f} cm, the ruler says {value:.1f} cm — "
                "the simulated arm is not the real one (mapping frame, seed pose or model). Nothing to apply."
            )
            return 1
        print(f"  ruler check ({labels[part]}): {value:.1f} cm measured, within {TIP_TOLERANCE_M * 100:.0f} cm.")
    seed_clearance = min(
        model.min_clearance((pan_mid,) + (seed[0], seed[1], seed[2], r))
        for r in grid_counts(roll_range[0], roll_range[1], 9)
    )
    print(f"seed clearance over the full wrist_roll range: {seed_clearance * 100:.1f} cm")
    if seed_clearance < args.margin:
        print("ABORT: the seed pose itself dips below the margin — record a higher home pose (--seed) or lower --margin.")
        return 1

    limits = capped
    box = None
    for half in (60.0, 30.0, 12.0, 4.0):
        cand = {
            j: [max(limits[j][0], seed[i] - half), min(limits[j][1], seed[i] + half)]
            for i, j in enumerate(SHRINK_JOINTS)
        }
        samples = scan(model, cand, roll_range, pan_mid, 7, 5, rng=rng, count_cap=800, stop_below=args.margin)
        if all(z >= args.margin for _, z in samples):
            box = cand
            break
        print(f"  seed box ±{half:.0f} counts has unsafe neighbours, trying smaller...")
    if box is None:
        print("ABORT: even the smallest seed box is unsafe — the neighbourhood of the seed pose violates the margin.")
        return 1

    t0 = time.perf_counter()
    box, tests = grow_box(model, box, limits, roll_range, pan_mid, args.margin, rng, random=min(args.random, 800))
    print(f"growth done in {time.perf_counter() - t0:.0f} s ({tests} candidate scans)")

    # the growth scans are coarse: a dense verification decides, and violating corners are
    # pulled back in until the dense scan passes (or rounds run out — then the box is unsafe)
    pulls_total = 0
    worst_counts = worst_z = None
    for round_no in range(8):
        samples = scan(
            model, box, roll_range, pan_mid, args.confirm_grid, max(args.roll_levels, 5), rng=rng, count_cap=args.random
        )
        inside = [(c, z) for c, z in samples if in_box(c, box)]
        worst_counts, worst_z = min(inside, key=lambda item: item[1])
        if worst_z >= args.margin:
            break
        print(f"  verification round {round_no + 1}: worst {worst_z * 100:.2f} cm < margin — pulling edges back...")
        box, pulls = tighten_box(inside, box, args.margin)
        pulls_total += pulls
        if pulls == 0:
            break
    safe = worst_z >= args.margin
    print(
        f"verification: {len(samples)} configs, {pulls_total} edge pulls, worst clearance "
        f"{worst_z * 100:.2f} cm ({'PASS' if safe else 'FAIL'})"
    )

    print(f"\n margin: {args.margin * 100:.1f} cm  |  worst case inside the final box: {worst_z * 100:.1f} cm")
    print(" joint          | range_min (now -> new) | range_max (now -> new) | change")
    report = {
        "margin_m": args.margin,
        "homing_offsets": homing_offsets(calibration),
        "seed_tip_cm_fk": float(tip_cm),
        "seed_wrist_cm_fk": float(base_cm),
        "seed_tip_cm_measured": measured.get("tip"),
        "seed_wrist_cm_measured": measured.get("wrist"),
        "caps": caps_active,
        "before": {},
        "after": {},
        "worst": {},
    }
    for joint in ARM_JOINTS:
        lo_now, hi_now = int(calibration[joint]["range_min"]), int(calibration[joint]["range_max"])
        if joint in SHRINK_JOINTS:
            lo_new, hi_new = int(round(box[joint][0])), int(round(box[joint][1]))
            change = f"{lo_now - lo_new:+d} / {hi_new - hi_now:+d}"
        else:
            lo_new, hi_new = lo_now, hi_now
            change = "kept" + (" (searched)" if joint == "wrist_roll" else " (vertical axis)")
        print(f" {joint:<13} | {lo_now:>6} -> {lo_new:<9} | {hi_now:>6} -> {hi_new:<9} | {change}")
        report["before"][joint] = [lo_now, hi_now]
        report["after"][joint] = [lo_new, hi_new]
    report["worst"] = {
        "counts": dict(zip(SEARCH_JOINTS, [round(float(c), 1) for c in worst_counts])),
        "min_z_m": float(worst_z),
        "safe": bool(safe),
        "seed_counts": dict(zip(SHRINK_JOINTS, [round(s) for s in seed])),
        "growth_tests": int(tests),
        "samples": len(samples),
        "voxel_pad_m": float(model.pad_r),
    }
    if not safe:
        print("\nWARNING: the verification scan still found poses below the margin — do NOT --apply this box.")

    log = LOCAL_TOOLS_DIR / "logs"
    log.mkdir(exist_ok=True)
    log_path = log / f"floor_limits_{time.strftime('%Y%m%d_%H%M%S')}.json"
    log_path.write_text(json.dumps(report, indent=2))
    print(f"report saved to {log_path}")

    if args.apply:
        if not safe:
            print("ABORT: refusing to apply an unsafe box.")
            return 1
        if not measured:
            print("ABORT: --apply needs a ruler measurement at the seed pose (--home-tip-cm / --home-wrist-cm, or one recorded in the console).")
            return 1
        apply_ranges(calib_fpath, calibration, report["after"])
    if args.write_eeprom:
        if not args.arm_port:
            print("ABORT: --write-eeprom needs --arm-port.")
            return 1
        return write_eeprom(args.arm_port, load_calibration(calib_fpath), label=str(calib_fpath))
    return 0


def apply_ranges(calib_fpath: Path, calibration: dict, after: dict):
    backup = LOCAL_TOOLS_DIR / "logs" / f"calibration_backup_{time.strftime('%Y%m%d_%H%M%S')}.json"
    backup.write_text(json.dumps(calibration, indent=4))
    for joint, (lo, hi) in after.items():
        calibration[joint]["range_min"] = lo
        calibration[joint]["range_max"] = hi
    calib_fpath.write_text(json.dumps(calibration, indent=4))
    print(f"\ncalibration updated: {calib_fpath}")
    print(f"  previous calibration backed up to {backup}")
    print("  this clamps every normalized goal write in teleop / record / inference / console (bus level).")
    print("  console: home / park / raw targets outside the box are clamped to its edge (a folded park pose")
    print("  ends at the box edge); torque ON is refused from a pose outside the box — the arm must be placed")
    print("  inside by hand (keep the hanging wrist inside the box, e.g. with --cap, so only the forearm")
    print("  needs lifting).")


def write_eeprom(arm_port: str, calibration: dict, label: str = "") -> int:
    """Write the calibration ranges into the servos' EEPROM Min/Max_Position_Limit."""
    from lerobot.motors import MotorCalibration, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus
    from lerobot.motors.so_arm102 import so102_motors

    print("\nEEPROM write: Min/Max_Position_Limit of", label)
    print("  トルク OFF の状態で実行してください。書き込んだ範囲は全ソフトウェアより強く効きます")
    print("  （間違った値を書くと関節が届かなくなることがあります — バックアップから復元できます）")
    if input("  'YES' と入力すると書き込みます: ").strip() != "YES":
        print("aborted")
        return 1
    # the JSON holds plain dicts; write_calibration needs MotorCalibration objects
    calibrations = {
        motor: entry
        if isinstance(entry, MotorCalibration)
        else MotorCalibration(
            id=int(entry["id"]),
            drive_mode=int(entry["drive_mode"]),
            homing_offset=int(entry["homing_offset"]),
            range_min=int(entry["range_min"]),
            range_max=int(entry["range_max"]),
        )
        for motor, entry in calibration.items()
    }
    bus = FeetechMotorsBus(port=arm_port, motors=so102_motors(MotorNormMode.DEGREES, with_gripper=False), calibration=None)
    bus.connect()
    try:
        bus.disable_torque()  # unlock EEPROM (Lock=0) and guarantee torque off
        bus.write_calibration(calibrations, cache=False)
        readback = bus.read_calibration()
        bad = []
        print("\n joint          | homing (w/r)   | min (w/r)      | max (w/r)")
        for motor, cal in calibrations.items():
            rb = readback[motor]
            ok = (
                int(rb.homing_offset) == int(cal.homing_offset)
                and int(rb.range_min) == int(cal.range_min)
                and int(rb.range_max) == int(cal.range_max)
            )
            if not ok:
                bad.append(motor)
            print(
                f" {motor:<13} | {int(cal.homing_offset):>6}/{int(rb.homing_offset):<6} "
                f"| {int(cal.range_min):>6}/{int(rb.range_min):<7} "
                f"| {int(cal.range_max):>6}/{int(rb.range_max):<7}" + ("" if ok else "  MISMATCH")
            )
        if bad:
            print(f"\nFAILED: read-back mismatch for {bad} — restore with --restore-eeprom.")
            return 1
        print("\nEEPROM written and verified. Torque stays OFF; check the readback table above.")
        return 0
    finally:
        bus.disconnect()


def restore_eeprom(args) -> int:
    """Undo an EEPROM write from a calibration backup (and align the JSON with it)."""
    backup = Path(args.restore_eeprom)
    calibration = json.loads(backup.read_text())
    if not args.arm_port:
        print("ABORT: --restore-eeprom needs --arm-port.")
        return 1
    print(f"restore: EEPROM + calibration JSON <- {backup}")
    if input("  'YES' と入力すると書き込みます: ").strip() != "YES":
        print("aborted")
        return 1
    live = calibration_path(args)
    if live.is_file():
        pre = LOCAL_TOOLS_DIR / "logs" / f"calibration_before_restore_{time.strftime('%Y%m%d_%H%M%S')}.json"
        pre.write_text(live.read_text())
        print(f"  current calibration saved to {pre}")
    result = write_eeprom(args.arm_port, calibration, label=str(backup))
    if result == 0:
        live.parent.mkdir(parents=True, exist_ok=True)
        live.write_text(json.dumps(calibration, indent=4))
        print(f"  calibration JSON restored: {live}")
    return result


if __name__ == "__main__":
    sys.exit(main())
