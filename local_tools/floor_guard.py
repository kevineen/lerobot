#!/usr/bin/env python
"""Pose-dependent floor avoidance for the SO-102 + AmazingHand (2026-12-31).

Every arm goal is checked with the console's numpy FK before it reaches the servos:
`pose_fk.PoseFk.clearance` evaluates the same voxel-reduced point sets `floor_limits.py` verifies a
box with (the arm's collision meshes, the hand at every finger curl, the fingertips), so the number
is the guaranteed lowest point of the arm above the model floor at that pose. A goal below the
margin is not sent: the caller holds its last safe goals and reports the clearance. An arm that
already rests under the margin (laid on the table before the torque went on) can still rise — a
goal may stay or rise from the higher of the present pose and the last goal sent — otherwise it
would be stuck there for good.

Why not the per-joint box (the calibration range + EEPROM Min/Max): the floor-safe region is a
diagonal band — how far the elbow may fold depends on the lift — and no rectangle holds both the
home pose and the folded (limp) pose the arm rests in (so101-lab design_notes D-20261231-01). With
EEPROM limits a joint resting outside them cannot be energised without jumping, so the arm could
not be started from its rest pose. With the servos back on their full ranges this guard is the
floor avoidance — for every tool that sends its goals through it. Goals that are not checked
(LeRobot's own CLI, Web Remote's own driver) are unprotected: keep to the console and the hand
teleop, or route them through `FloorGuard` too.

The check is on commanded poses; the real arm sags about 1.4 cm under the hand's weight and the
board and cables on the table (about 4 cm) are not in the model, hence the 5 cm margin and the
rule: no palm-up while the hand is low.
"""

from mapping import ARM_JOINTS  # hand_teleop on sys.path

#: clearance to keep above the model floor [m]; floor_limits' margin
DEFAULT_MARGIN_M = 0.05
#: how much lower than where the arm already is a goal may lie while the arm is under the margin
#: (the present pose jitters by a few counts): a level move, not a descent
LEVEL_TOL_CM = 0.1
#: every clearance is the lowest the hand can reach for *any* turn of the hand about the
#: wrist-roll axis, not just its modelled orientation. How the hand sits on that axis is only as
#: good as its mount: on 2027-01-01 the real hand sat 90 deg off its modelled orientation, and
#: changed again between sessions with the roll's raw counts unchanged. Until the mount is
#: verified the guard must not rely on it (pose_fk.PoseFk.clearance_parts). False = modelled only.
HAND_ANY_ROLL = True


def goal_raw(calibration, targets: dict, present_raw: dict | None = None) -> list:
    """Raw counts of a goal pose ({joint: normalized}, the bus's own arithmetic; wrist_roll folded
    to 0..4095). A joint without a goal keeps its present raw position."""
    raw = {}
    for joint in ARM_JOINTS:
        value = targets.get(joint)
        if value is None:
            raw[joint] = None if not present_raw else present_raw.get(joint)
            continue
        cal = calibration[joint]
        count = (float(value) + 100.0) / 200.0 * (cal.range_max - cal.range_min) + cal.range_min
        raw[joint] = int(round(count)) % 4096 if joint == "wrist_roll" else int(round(count))
    return [raw[j] for j in ARM_JOINTS]


class FloorGuard:
    """`check(goal)` -> (ok, clearance_cm): False when the goal's lowest point would come closer to
    the floor than the margin. Without an FK that knows the clearance (a v1 cache, a dry run)
    everything passes and the clearance is NaN — the caller shows that it is unprotected.

    An arm that already rests under the margin (laid on the table before the torque went on) must
    still be able to rise: `check(..., reference_cm=...)` lets a goal through that stays or rises
    from the reference — the caller passes the higher of the present pose and the last goal sent."""
    LEVEL_TOL_CM = LEVEL_TOL_CM

    def __init__(self, fk, margin_m: float = DEFAULT_MARGIN_M, hand_any_roll: bool = HAND_ANY_ROLL):
        self.fk = fk
        self.margin_m = float(margin_m)
        #: whether the hand's number is its lowest over every turn about the roll axis; an FK that
        #: cannot do it (test doubles) is asked for the modelled orientation only
        self.hand_any_roll = bool(hand_any_roll) and getattr(fk, "supports_any_roll", False)

    @property
    def active(self) -> bool:
        return self.fk is not None and getattr(self.fk, "has_clearance", lambda: False)()

    def clearance_m(self, raw_counts) -> float:
        if not self.active:
            return float("nan")
        if self.hand_any_roll:
            return self.fk.clearance(list(raw_counts), hand_any_roll=True)
        return self.fk.clearance(list(raw_counts))

    def clearance_cm(self, raw_counts) -> float:
        return self.clearance_m(raw_counts) * 100.0

    def parts_cm(self, raw_counts) -> tuple:
        """(arm_cm, hand_cm): the lowest point of the arm's links and of the hand, for display —
        the arm's is the shoulder housing (≈ 8 cm however the arm is posed) most of the time."""
        if not self.active:
            return float("nan"), float("nan")
        if not hasattr(self.fk, "clearance_parts"):  # an FK that only knows the combined number
            return self.clearance_cm(raw_counts), float("nan")
        if self.hand_any_roll:
            arm, hand = self.fk.clearance_parts(list(raw_counts), hand_any_roll=True)
        else:
            arm, hand = self.fk.clearance_parts(list(raw_counts))
        return arm * 100.0, hand * 100.0

    def check(self, raw_counts, reference_cm: float | None = None):
        """(ok, clearance_cm) of one pose in raw counts."""
        if not self.active:
            return True, float("nan")
        clearance = self.clearance_cm(raw_counts)
        if clearance >= self.margin_m * 100.0:
            return True, clearance
        if reference_cm is not None and clearance >= reference_cm - self.LEVEL_TOL_CM:
            return True, clearance
        return False, clearance

    def check_goal(self, calibration, targets: dict, present_raw: dict | None = None, reference_cm: float | None = None):
        """`check` for a normalized goal pose (see `goal_raw`)."""
        return self.check(goal_raw(calibration, targets, present_raw), reference_cm)

    def blocked(self, clearance_cm: float, margin: float = None, low: bool = False) -> str:
        margin = self.margin_m * 100.0 if margin is None else margin
        if low:
            return (
                f"床避け: 今の姿勢がすでに余裕 {margin:.0f} cm より低いところにあります。これより低くなる目標 "
                f"(最低点 {clearance_cm:.1f} cm) は止めて、前の目標を保持しています。"
                "スライダーで肩・肘を上へ (1 関節ずつ) 動かしてから「ホームへ移動」"
            )
        return (
            f"床避け: その目標では腕・手の最低点が机から {clearance_cm:.1f} cm になります (余裕 {margin:.0f} cm)。"
            "目標は手前で止めて、前の安全な目標を保持しています。スライダーや「ホームへ移動」で高い姿勢へ動かしてください"
        )

    def rise_reference(self, present_raw: dict | None, last_goal_cm: float) -> float:
        """The `reference_cm` for `check`: the higher of the present pose and the last goal sent
        (NaN when neither is known)."""
        values = [last_goal_cm]
        if present_raw and all(present_raw.get(j) is not None for j in ARM_JOINTS):
            values.append(self.clearance_cm([present_raw[j] for j in ARM_JOINTS]))
        values = [value for value in values if value == value]
        return max(values) if values else float("nan")


def load_floor_guard(
    calibration,
    cache_path=None,
    model_dir=None,
    margin_m: float = DEFAULT_MARGIN_M,
    hand_any_roll: bool = HAND_ANY_ROLL,
):
    """A guard for a connected robot: the console's FK cache (`robot_console/pose_fk_cache.json`),
    mount.json (sim2rl's integrated model unless `model_dir` says otherwise) and the servos' homing
    offsets and ranges. None when any of it is missing — the caller decides whether that is fatal."""
    try:
        import json
        import sys
        from pathlib import Path

        robot_console = Path(__file__).resolve().parent / "robot_console"
        if str(robot_console) not in sys.path:
            sys.path.insert(0, str(robot_console))
        import pose_fk  # numpy only

        from retarget import sim2rl_kin  # hand_teleop on sys.path

        cache_path = Path(cache_path) if cache_path else robot_console / "pose_fk_cache.json"
        model_dir = Path(model_dir) if model_dir else sim2rl_kin.robot_dir()
        mount = json.loads((model_dir / "mount.json").read_text(encoding="utf-8"))
        homing = {j: int(calibration[j].homing_offset) for j in ARM_JOINTS}
        limits = {j: (int(calibration[j].range_min), int(calibration[j].range_max)) for j in ARM_JOINTS}
        fk = pose_fk.PoseFk.load(cache_path, mount, homing, limits, cache_dir=model_dir)
    except Exception:  # noqa: BLE001
        return None
    guard = FloorGuard(fk, margin_m, hand_any_roll)
    return guard if guard.active else None

