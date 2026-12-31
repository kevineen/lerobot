"""The search logic of floor_limits.py against a stub FK — no MJCF, no hardware.

grow_box must expand a safe seed box toward the calibrated limits without ever accepting a
candidate whose sampled scan dips below the margin, and tighten_box must pull edges back past
the configurations a dense verification scan found violating.
"""

import os
import sys
import unittest

LOCAL_TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, LOCAL_TOOLS)

from floor_limits import (  # noqa: E402
    SHRINK_JOINTS,
    apply_caps,
    check_seed_frame,
    frame_shifts,
    grow_box,
    grid_counts,
    homing_offsets,
    in_box,
    recorded_measurement,
    scan,
    tighten_box,
)

MARGIN = 0.02
LIMITS = {"shoulder_lift": (0.0, 4000.0), "elbow_flex": (0.0, 4000.0), "wrist_flex": (0.0, 4000.0)}
ROLL_RANGE = (0.0, 4095.0)
PAN_MID = 2000.0

# The homing frame of the real arm (F-20261230-01): mount.json's table was recorded with the
# 12-11 homing; the arm was re-homed on 2026-12-30 06:10.
MOUNT_FRAME = {
    "joint_map": {
        "homing_frame": {
            "homing_offsets": {
                "shoulder_pan": 1234,
                "shoulder_lift": 1906,
                "elbow_flex": -1164,
                "wrist_flex": -2024,
                "wrist_roll": -1391,
            }
        }
    }
}
CALIBRATION_2026_12_30 = {
    "shoulder_pan": {"id": 1, "drive_mode": 0, "homing_offset": 1277, "range_min": 36, "range_max": 4058},
    "shoulder_lift": {"id": 2, "drive_mode": 0, "homing_offset": 1456, "range_min": 797, "range_max": 3297},
    "elbow_flex": {"id": 3, "drive_mode": 0, "homing_offset": -711, "range_min": 754, "range_max": 3339},
    "wrist_flex": {"id": 4, "drive_mode": 0, "homing_offset": 961, "range_min": 894, "range_max": 3200},
    "wrist_roll": {"id": 5, "drive_mode": 0, "homing_offset": 971, "range_min": 0, "range_max": 4095},
}


class FrameTest(unittest.TestCase):
    """The raw counts of mount.json's table belong to a homing frame; the tools work in the calibration's."""

    def test_the_shifts_of_the_2026_12_30_rehoming(self):
        shifts = frame_shifts(MOUNT_FRAME, CALIBRATION_2026_12_30)
        self.assertEqual(
            shifts,
            {
                "shoulder_pan": 43.0,
                "shoulder_lift": -450.0,
                "elbow_flex": 453.0,
                "wrist_flex": 2985.0,
                "wrist_roll": 2362.0,
            },
        )

    def test_the_shifted_old_ranges_are_the_measured_ones(self):
        """lift [339, 2843] and elbow [1199, 3785] (12-11), read as new = old - shift, land on the
        ranges measured on 2026-12-30 within 8 counts — the evidence that the shift is the right one."""
        shifts = frame_shifts(MOUNT_FRAME, CALIBRATION_2026_12_30)
        for joint, old in (("shoulder_lift", (339, 2843)), ("elbow_flex", (1199, 3785))):
            new = [v - shifts[joint] for v in old]
            measured = [CALIBRATION_2026_12_30[joint]["range_min"], CALIBRATION_2026_12_30[joint]["range_max"]]
            for a, b in zip(new, measured):
                self.assertLessEqual(abs(a - b), 8.0, joint)

    def test_a_measurement_recorded_with_the_home_pose_is_used(self):
        """The console's 姿勢チェック panel stores the ruler value with the pose it was taken in."""
        home = {"shoulder_lift": 2408, "elbow_flex": 1614, "wrist_flex": 1932, "shoulder_pan": 2037, "wrist_roll": 1079}
        taken = {**home, "measured": {"part": "wrist", "height_cm": 34.8, "raw_counts": dict(home)}}
        self.assertEqual(recorded_measurement(taken), {"wrist": 34.8})
        sagged = {**taken, "measured": {"part": "tip", "height_cm": 31.0, "raw_counts": {**home, "shoulder_lift": 2397, "elbow_flex": 1598}}}
        self.assertEqual(recorded_measurement(sagged), {"tip": 31.0})  # the arm sags a little under the hand's weight
        moved = {**taken, "shoulder_lift": 2500}  # the home was re-saved: the number belongs to the old pose
        self.assertEqual(recorded_measurement(moved), {})
        self.assertEqual(recorded_measurement(home), {})  # nothing measured
        broken = {**taken, "measured": {"part": "elbow", "height_cm": 1, "raw_counts": dict(home)}}
        self.assertEqual(recorded_measurement(broken), {})

    def test_homing_offsets_of_a_calibration(self):
        self.assertEqual(homing_offsets(CALIBRATION_2026_12_30)["wrist_flex"], 961)

    def test_a_seed_pose_of_another_frame_is_reported(self):
        same = {"homing_offsets": homing_offsets(CALIBRATION_2026_12_30), "shoulder_lift": 2408}
        self.assertEqual(check_seed_frame(same, CALIBRATION_2026_12_30), [])
        twelve_twenty_nine = {"homing_offsets": {"shoulder_pan": 1299, "shoulder_lift": -1396, "elbow_flex": -2011, "wrist_flex": -193, "wrist_roll": 971}}
        self.assertEqual(
            check_seed_frame(twelve_twenty_nine, CALIBRATION_2026_12_30),
            ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"],
        )
        self.assertEqual(check_seed_frame({"shoulder_lift": 2408}, CALIBRATION_2026_12_30), [])  # says nothing about its frame


class CapsTest(unittest.TestCase):
    """--cap trades reach on one side of a joint for a lower edge elsewhere, so the box grown from
    the home can still contain the arm's resting pose (the 2026-12-30 22:22 box shut the hanging
    wrist out: torque ON from the folded pose needed a two-joint placement by hand)."""

    PHYSICAL = {
        "shoulder_lift": (797, 3297),
        "elbow_flex": (754, 3339),
        "wrist_flex": (894, 3200),
    }

    def test_no_caps_leaves_the_calibrated_range(self):
        self.assertEqual(apply_caps(self.PHYSICAL, []), {j: (float(lo), float(hi)) for j, (lo, hi) in self.PHYSICAL.items()})

    def test_a_cap_narrows_one_joint_and_is_clipped_to_the_calibration(self):
        capped = apply_caps(self.PHYSICAL, ["elbow_flex:754..1900", "wrist_flex:894..9999", "shoulder_lift:2400..3297"])
        self.assertEqual(capped["elbow_flex"], (754.0, 1900.0))
        self.assertEqual(capped["wrist_flex"], (894.0, 3200.0))  # cannot widen the search
        self.assertEqual(capped["shoulder_lift"], (2400.0, 3297.0))

    def test_a_malformed_or_impossible_cap_is_refused(self):
        for bad in ("elbow_flex=754..1900", "elbow_flex:1900..754", "elbow_flex:754", "wrist_pan:0..100", "elbow_flex:3400..3500"):
            with self.assertRaises(ValueError, msg=bad):
                apply_caps(self.PHYSICAL, [bad])


class StubModel:
    """min_clearance computed by a plain function of the five arm counts."""

    pad_r = 0.0

    def __init__(self, fn):
        self.fn = fn

    def min_clearance(self, arm_counts):
        return self.fn(arm_counts)


def clearance_by_lift(arm_counts):
    """Unsafe whenever shoulder_lift (index 1) dips below 2500, regardless of the others."""
    return MARGIN + 0.01 if arm_counts[1] >= 2500 else MARGIN - 0.01


def clearance_by_flex_and_elbow(arm_counts):
    """Coupled: unsafe when elbow is low AND flex is high — the box must shrink one of them."""
    _pan, _lift, elbow, flex, _roll = arm_counts
    bad = elbow < 1500 and flex > 2500
    return MARGIN - 0.01 if bad else MARGIN + 0.01


class ScanTest(unittest.TestCase):
    def test_scan_early_exits_on_the_first_violation(self):
        model = StubModel(lambda counts: 0.0)  # everything violates
        box = {j: [0.0, 4000.0] for j in SHRINK_JOINTS}
        samples = scan(model, box, ROLL_RANGE, PAN_MID, 7, 4, stop_below=MARGIN)
        self.assertEqual(len(samples), 1)  # stopped instead of scanning the whole grid
        self.assertLess(samples[0][1], MARGIN)

    def test_grid_counts_spans_the_interval(self):
        values = grid_counts(0.0, 4000.0, 5)
        self.assertEqual(values[0], 0.0)
        self.assertEqual(values[-1], 4000.0)
        self.assertEqual(len(values), 5)

    def test_in_box_checks_only_the_shrunk_joints(self):
        box = {"shoulder_lift": [0, 4000], "elbow_flex": [0, 4000], "wrist_flex": [0, 4000]}
        self.assertTrue(in_box((100.0, 2000.0, 3000.0, 4095.0), box))
        self.assertFalse(in_box((100.0, 4500.0, 3000.0, 4095.0), box))


class GrowBoxTest(unittest.TestCase):
    def test_grow_expands_safe_edges_and_stops_at_the_unsafe_one(self):
        model = StubModel(clearance_by_lift)
        box = {j: [1900.0, 2100.0] for j in SHRINK_JOINTS}
        box["shoulder_lift"] = [2900.0, 3100.0]  # the seed, safely above 2500
        rng = __import__("numpy").random.default_rng(0)
        box, tests = grow_box(model, box, LIMITS, ROLL_RANGE, PAN_MID, MARGIN, rng, random=200, min_inc=40.0)
        # the two joints the clearance ignores reach their calibration limits
        self.assertEqual(box["elbow_flex"], [0.0, 4000.0])
        self.assertEqual(box["wrist_flex"], [0.0, 4000.0])
        # the unsafe direction stops just above the 2500 boundary (binary halving, min step 40)
        low, high = box["shoulder_lift"]
        self.assertGreaterEqual(low, 2460.0)
        self.assertLessEqual(low, 2560.0)
        self.assertEqual(high, 4000.0)
        self.assertGreater(tests, 0)

    def test_grow_keeps_the_box_safe_for_every_roll(self):
        """The stub violates for one roll band only — the box must exclude it even though
        wrist_roll itself never shrinks."""
        def roll_band_violation(arm_counts):
            _pan, _lift, _elbow, _flex, roll = arm_counts
            return MARGIN - 0.01 if 2000.0 <= roll <= 2100.0 else MARGIN + 0.01

        model = StubModel(roll_band_violation)
        box = {j: [1900.0, 2100.0] for j in SHRINK_JOINTS}
        rng = __import__("numpy").random.default_rng(0)
        box, _tests = grow_box(model, box, LIMITS, ROLL_RANGE, PAN_MID, MARGIN, rng, random=400)
        # the violation is roll-driven and roll cannot shrink: the scan grid must still cover
        # the roll band, so the box can only stay as-is (the stub is safe outside the band)
        self.assertEqual(box["shoulder_lift"][0], 1900.0)

    def test_grow_on_a_coupled_clearance_grows_the_free_joint_fully(self):
        model = StubModel(clearance_by_flex_and_elbow)
        box = {j: [1900.0, 2100.0] for j in SHRINK_JOINTS}
        rng = __import__("numpy").random.default_rng(0)
        box, _tests = grow_box(model, box, LIMITS, ROLL_RANGE, PAN_MID, MARGIN, rng, random=300)
        # lift is free: it reaches both calibration limits
        self.assertEqual(box["shoulder_lift"], [0.0, 4000.0])


class TightenBoxTest(unittest.TestCase):
    def test_tighten_pulls_the_nearest_edge_past_a_violating_config(self):
        box = {j: [0.0, 4000.0] for j in SHRINK_JOINTS}
        violating = [((500.0, 2000.0, 2000.0, 1000.0), MARGIN - 0.01)]  # lift is nearest its low edge
        box, pulls = tighten_box(violating, box, MARGIN, lattice=100)
        self.assertEqual(pulls, 1)
        self.assertGreater(box["shoulder_lift"][0], 500.0)
        self.assertEqual(box["shoulder_lift"][1], 4000.0)

    def test_tighten_excludes_each_violator_without_re_introducing_others(self):
        box = {j: [0.0, 4000.0] for j in SHRINK_JOINTS}
        violating = [
            ((500.0, 2000.0, 2000.0, 100.0), 0.0),
            ((900.0, 2000.0, 2000.0, 100.0), 0.0),
        ]
        box, pulls = tighten_box(violating, box, MARGIN, lattice=100)
        self.assertEqual(pulls, 2)
        low = box["shoulder_lift"][0]
        self.assertGreater(low, 900.0)  # both excluded by successive low-edge pulls
        self.assertTrue(all(not in_box(c, box) for c, _z in violating))

    def test_tighten_never_touches_a_joint_at_its_span_floor(self):
        box = {"shoulder_lift": [0.0, 4000.0], "elbow_flex": [0.0, 100.0], "wrist_flex": [0.0, 100.0]}
        violating = [((500.0, 50.0, 50.0, 100.0), 0.0)]
        box, pulls = tighten_box(violating, box, MARGIN, lattice=100, min_span=150.0)
        self.assertEqual(pulls, 1)  # only lift had room to shrink
        self.assertEqual(box["elbow_flex"], [0.0, 100.0])


if __name__ == "__main__":
    unittest.main()
