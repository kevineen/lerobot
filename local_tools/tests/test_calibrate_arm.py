"""The range-recording logic of calibrate_arm.py — no bus, no hardware.

RangeTracker must keep an isolated bus glitch out of the recorded range while letting a sustained
move through (fast moves, and the position register wrapping 0 <-> 4095 — which then shows up in the
span), and over_span must list a limited joint that turned (nearly) a full turn but never the
joints that really do turn nearly a full turn on this arm (wrist_roll, shoulder_pan, wrist_flex).
The 2026-12-29 recording that put shoulder_lift / elbow_flex at [2, 4091] / [3, 4090] is the case
this guards against (design_notes F-20261229-01).

VisitedRange is what the interactive calibration relies on: the range of a joint is the complement
of the largest empty arc of the turn, so a range that straddles 0/4095 (the state after the
2026-12-29 21:53 calibration, which homed the arm where it happened to rest) is still measured
correctly, and centred_homing moves its middle onto 2047.
"""

import os
import sys
import unittest

LOCAL_TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, LOCAL_TOOLS)

from calibrate_arm import (  # noqa: E402
    CONFIRM_TOL,
    MAX_SPAN,
    MAX_STEP,
    NEAR_FULL_TURN_MOTORS,
    TURN,
    FULL_TURN_MOTOR,
    RangeTracker,
    VisitedRange,
    centred_homing,
    check_ranges,
    circular_diff,
    over_span,
    retry,
    shift_verdict,
    span_bounds,
    span_plausible,
    verify_centred,
)

LIFT, ELBOW, ROLL, PAN, FLEX = "shoulder_lift", "elbow_flex", "wrist_roll", "shoulder_pan", "wrist_flex"


def feed(tracker, *values):
    for value in values:
        tracker.feed(value)


class RangeTrackerTest(unittest.TestCase):
    def test_smooth_motion_records_both_ends(self):
        tracker = RangeTracker({LIFT: 1000})
        feed(tracker, {LIFT: 1010}, {LIFT: 1030}, {LIFT: 900}, {LIFT: 850})
        self.assertEqual((tracker.mins[LIFT], tracker.maxes[LIFT]), (850, 1030))
        self.assertEqual(tracker.rejected[LIFT], 0)

    def test_isolated_glitch_never_widens_the_range(self):
        tracker = RangeTracker({LIFT: 1000})
        feed(tracker, {LIFT: 1010}, {LIFT: 4095}, {LIFT: 1012}, {LIFT: 1030}, {LIFT: 0}, {LIFT: 1028})
        self.assertEqual((tracker.mins[LIFT], tracker.maxes[LIFT]), (1010, 1030))
        self.assertEqual(tracker.rejected[LIFT], 2)

    def test_sustained_wrap_is_recorded_so_the_span_check_can_catch_it(self):
        # the physical range straddles 0/4095: 1000 -> up to the wrap -> continues from 0
        tracker = RangeTracker({LIFT: 1000})
        feed(tracker, {LIFT: 1010}, {LIFT: 4050}, {LIFT: 4055}, {LIFT: 4060}, {LIFT: 20}, {LIFT: 25}, {LIFT: 30})
        self.assertEqual((tracker.mins[LIFT], tracker.maxes[LIFT]), (20, 4060))
        self.assertGreater(tracker.maxes[LIFT] - tracker.mins[LIFT], MAX_SPAN)

    def test_fast_move_is_accepted_once_the_next_reading_confirms_it(self):
        tracker = RangeTracker({LIFT: 1000})
        feed(tracker, {LIFT: 1400}, {LIFT: 1420}, {LIFT: 1800}, {LIFT: 1830})
        self.assertEqual((tracker.mins[LIFT], tracker.maxes[LIFT]), (1400, 1830))
        self.assertEqual(tracker.rejected[LIFT], 2)

    def test_a_glitch_in_the_first_reading_does_not_seed_the_range(self):
        tracker = RangeTracker({LIFT: 4095})
        feed(tracker, {LIFT: 1000}, {LIFT: 1002}, {LIFT: 1004})
        self.assertEqual((tracker.mins[LIFT], tracker.maxes[LIFT]), (1000, 1004))

    def test_a_stale_held_glitch_is_not_confirmed_by_a_later_fast_move(self):
        # 4095 was a glitch; much later the joint really moves to 4090 in one big step
        tracker = RangeTracker({LIFT: 1000})
        feed(tracker, {LIFT: 4095}, {LIFT: 1002}, {LIFT: 3700}, {LIFT: 4090}, {LIFT: 4092})
        self.assertEqual((tracker.mins[LIFT], tracker.maxes[LIFT]), (1002, 4092))

    def test_motors_are_tracked_independently(self):
        tracker = RangeTracker({LIFT: 1000, ELBOW: 2000, ROLL: 3000})
        feed(tracker, {LIFT: 1010, ELBOW: 4095, ROLL: 3010}, {LIFT: 1020, ELBOW: 2005, ROLL: 3020})
        self.assertEqual((tracker.mins[ELBOW], tracker.maxes[ELBOW]), (2005, 2005))
        self.assertEqual((tracker.mins[ROLL], tracker.maxes[ROLL]), (3010, 3020))
        self.assertEqual(tracker.rejected, {LIFT: 0, ELBOW: 1, ROLL: 0})

    def test_thresholds_are_configurable(self):
        tracker = RangeTracker({LIFT: 1000}, max_step=50, confirm_tol=5)
        feed(tracker, {LIFT: 1060}, {LIFT: 1062}, {LIFT: 1070})
        self.assertEqual((tracker.mins[LIFT], tracker.maxes[LIFT]), (1060, 1070))
        self.assertEqual(tracker.rejected[LIFT], 1)

    def test_constants_are_sane(self):
        self.assertLess(MAX_STEP, MAX_SPAN)
        self.assertLess(CONFIRM_TOL, MAX_STEP)
        self.assertGreater(MAX_SPAN, 2600)  # a healthy SO-102 pitch joint (~2500 counts) must pass
        self.assertLess(MAX_SPAN, 4096)


class CircularDiffTest(unittest.TestCase):
    def test_shortest_step_across_the_wrap(self):
        self.assertEqual(circular_diff(4095, 0), -1)
        self.assertEqual(circular_diff(0, 4095), 1)
        self.assertEqual(circular_diff(1000, 1000), 0)
        self.assertEqual(circular_diff(3000, 1000), 2000)
        self.assertEqual(circular_diff(1000, 3000), -2000)


class VisitedRangeTest(unittest.TestCase):
    def feed(self, visited, *values):
        for value in values:
            visited.feed(value)

    def test_plain_range_and_gap(self):
        visited = VisitedRange(1000)
        self.feed(visited, 1010, 1500, 2000, 2500, 3000, 2990, 2500, 1500, 1100, 1000)
        self.assertEqual(visited.range(), (1000, 3000, TURN - 2001))

    def test_range_across_the_wrap(self):
        # the physical range straddles 0/4095: 3800 .. 4095 | 0 .. 300
        visited = VisitedRange(3800)
        self.feed(visited, 3850, 4000, 4090, 20, 100, 200, 300, 250, 50, 4090, 3900, 3800)
        self.assertEqual(visited.range(), (3800, 300, TURN - 597))

    def test_negative_readings_are_the_same_counts(self):
        # a register that reports below zero as negative instead of wrapping to 4095 (-20 == 4076)
        visited = VisitedRange(3800)
        self.feed(visited, 3900, 4000, -20, -100, -180, -100, -20, 4000)
        self.assertEqual(visited.range(), (3800, 4076, TURN - 277))

    def test_isolated_glitch_never_splits_the_gap(self):
        visited = VisitedRange(1000)
        self.feed(visited, 1010, 4095, 1012, 1030, 0, 1028)
        self.assertEqual(visited.range(), (1000, 1030, TURN - 31))

    def test_a_fast_move_leaves_no_hole(self):
        visited = VisitedRange(1000)
        self.feed(visited, 1250, 1500, 1750)
        self.assertEqual(visited.range(), (1000, 1750, TURN - 751))

    def test_nothing_or_everything_visited_gives_no_range(self):
        self.assertIsNone(VisitedRange(1000).range())
        visited = VisitedRange(0)
        self.feed(visited, *range(200, 4001, 200), 104)  # 200, 400, ... 4000, then across 4095 back to 104
        self.assertIsNone(visited.range())


class CentredHomingTest(unittest.TestCase):
    def test_middle_of_the_range_moves_onto_2047(self):
        offset, low, high = centred_homing(-1396, 1900, 2500)
        self.assertEqual((offset, low, high), (-293, 797, 3296))
        # the register reads actual - offset (Feetech): the middle of the range reads 2047 afterwards
        self.assertEqual((1900 + 1250 - (offset - (-1396))) % TURN, 2047)

    def test_range_across_the_wrap(self):
        offset, low, high = centred_homing(1299, 3800, 597)  # 3800 .. 4095 | 0 .. 300, middle at 2
        self.assertEqual((offset, low, high), (1299 + 2 - 2047, 1749, 2345))
        self.assertEqual((2 - (offset - 1299)) % TURN, 2047)

    def test_the_first_real_run_of_2026_12_30(self):
        # pasted from the terminal: range 3650 .. 4095 | 0 .. 2052 in the stored frame; the old tool's sign
        # put the middle at 3655 in the verify step and the previous calibration was restored
        offset, low, high = centred_homing(-1396, 3650, 2499)
        self.assertEqual((low, high), (798, 3296))
        self.assertEqual((803 - (offset - (-1396))) % TURN, 2047)
        self.assertEqual(offset, -1396 + 803 - 2047 + TURN)


class ShiftVerdictTest(unittest.TestCase):
    def test_the_2026_12_30_write(self):
        # pasted from the terminal: the register moved by the negative of the (wrongly signed) shift
        self.assertEqual(shift_verdict(-1230, 1244), "opposite")
        self.assertEqual(shift_verdict(1309, -1302), "opposite")
        self.assertEqual(shift_verdict(1154, -1154), "opposite")
        self.assertEqual(shift_verdict(-21, -18), "ok")

    def test_motion_is_inconclusive_not_a_failure(self):
        self.assertIsNone(shift_verdict(300, 1244))
        self.assertIsNone(shift_verdict(-60, 10))  # too small a shift to tell the sign


class RangeChecksTest(unittest.TestCase):
    def test_span_bounds_follow_the_joint(self):
        self.assertEqual(span_bounds(LIFT), [(2000, MAX_SPAN)])
        self.assertEqual(span_bounds(PAN), [(3400, TURN - 40)])
        self.assertEqual(span_bounds(ROLL), [(3400, TURN - 40)])
        self.assertIn(PAN, NEAR_FULL_TURN_MOTORS)
        # measured 2316 counts on 2026-12-30 (like a stock SO-102), reported as about 350 deg the same day
        self.assertEqual(span_bounds(FLEX), [(2000, MAX_SPAN), (3400, TURN - 40)])
        self.assertTrue(span_plausible(FLEX, 2316))
        self.assertTrue(span_plausible(FLEX, 3980))
        self.assertFalse(span_plausible(FLEX, 3000))
        self.assertFalse(span_plausible(FLEX, 1500))
        # the 2026-12-30 measurement of the base joint: span 4010, a gap of 86 counts
        self.assertTrue(span_plausible(PAN, 4010))
        self.assertFalse(span_plausible(PAN, 4060))

    def test_check_ranges_sorts_plausible_from_not(self):
        lift = (1900, 450, 1449)  # 1900 .. 4095 | 0 .. 450: span 2647, straddling the wrap (state of 2026-12-29 21:53)
        pan = (60, 4037, 118)  # about 350 deg: 60 .. 4037, span 3978
        ok, bad = check_ranges([LIFT, ELBOW, PAN], {LIFT: lift, ELBOW: None, PAN: pan})
        self.assertEqual(bad, [ELBOW])
        self.assertEqual(ok[LIFT], (1900, 450, 2647, 1449))
        self.assertEqual(ok[PAN], (60, 4037, 3978, 118))

    def test_a_joint_that_was_not_moved_enough_is_rejected(self):
        ok, bad = check_ranges([LIFT, PAN], {LIFT: (1000, 1400, TURN - 401), PAN: (1000, 4900 % TURN, 996)})
        self.assertEqual(ok, {})
        self.assertEqual(bad, [LIFT, PAN])

    def test_the_2026_12_30_first_exploration(self):
        # pasted from the terminal: the stored frame is the one of 2026-12-29 21:53
        ranges = {
            PAN: (25, 4034, 86),
            LIFT: (3651, 2051, 1599),
            ELBOW: (2056, 543, 1512),
            FLEX: (2044, 263, 1780),
        }
        ok, bad = check_ranges([PAN, LIFT, ELBOW, FLEX], ranges)
        self.assertEqual(bad, [])
        self.assertEqual(ok[FLEX], (2044, 263, 2316, 1780))
        self.assertEqual(ok[LIFT], (3651, 2051, 2497, 1599))

    def test_verify_centred(self):
        expected = {LIFT: 2500, PAN: 3980}
        self.assertEqual(verify_centred({LIFT: (797, 3296, 2500, 1596), PAN: (57, 4036, 3980, 116)}, expected), {})
        problems = verify_centred({LIFT: (0, 4095, 4096, 0), PAN: (300, 4276 % TURN, 3980, 116)}, expected)
        self.assertIn(LIFT, problems)
        self.assertIn(PAN, problems)  # middle 300 + 1990 = 2290: 243 away from 2047
        self.assertIn("width", problems[LIFT])


class OverSpanTest(unittest.TestCase):
    def test_full_turn_on_a_limited_joint_is_listed(self):
        mins = {"shoulder_pan": 44, LIFT: 2, ELBOW: 3, "wrist_flex": 9, ROLL: 0}
        maxes = {"shoulder_pan": 4015, LIFT: 4091, ELBOW: 4090, "wrist_flex": 4083, ROLL: 4095}
        self.assertEqual(over_span([LIFT, ELBOW], mins, maxes), [LIFT, ELBOW])
        # 4083 - 9 = 4074 > 4096 - MIN_GAP: a wrapped range of the wrist pitch is still caught
        self.assertEqual(over_span([FLEX], mins, maxes), [FLEX])

    def test_healthy_ranges_pass(self):
        mins = {LIFT: 351, ELBOW: 1205}
        maxes = {LIFT: 2844, ELBOW: 3790}
        self.assertEqual(over_span([LIFT, ELBOW], mins, maxes), [])

    def test_wrist_roll_is_never_listed(self):
        mins, maxes = {ROLL: 0}, {ROLL: 4095}
        self.assertEqual(over_span([ROLL], mins, maxes), [])
        self.assertEqual(FULL_TURN_MOTOR, ROLL)

    def test_shoulder_pan_is_never_listed(self):
        # the base joint really does turn about 350 deg: 2026-12-29 10:41 hand measurement, raw counts
        mins, maxes = {PAN: 89, LIFT: 351}, {PAN: 4065, LIFT: 2844}
        self.assertEqual(over_span([PAN, LIFT], mins, maxes), [])
        self.assertIn(PAN, NEAR_FULL_TURN_MOTORS)

    def test_wrist_flex_is_listed_only_when_wide_and_implausible(self):
        # 203 deg (measured 2026-12-30) and about 350 deg (reported the same day) are both fine; in between is not
        self.assertEqual(over_span([FLEX], {FLEX: 57}, {FLEX: 4037}), [])
        self.assertEqual(over_span([FLEX], {FLEX: 889}, {FLEX: 3204}), [])
        self.assertEqual(over_span([FLEX], {FLEX: 9}, {FLEX: 4083}), [FLEX])


class RetryTest(unittest.TestCase):
    def test_a_dropped_packet_is_retried(self):
        calls = []

        def action():
            calls.append(1)
            if len(calls) < 3:
                raise ConnectionError("Incorrect status packet!")
            return 42

        self.assertEqual(retry(action, pause=0), 42)
        self.assertEqual(len(calls), 3)

    def test_it_gives_up_after_three_tries(self):
        def action():
            raise ConnectionError("There is no status packet!")

        with self.assertRaises(ConnectionError):
            retry(action, pause=0)


if __name__ == "__main__":
    unittest.main()
