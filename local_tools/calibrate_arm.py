#!/usr/bin/env python
"""Calibrate a SO-ARM 102 arm the way `lerobot-calibrate` does, but without a countdown.

Run from a terminal the tool is interactive: a live table of every joint, Enter to go on, no time limit
(the timed recording and the stillness check failed three times on 2026-12-30):

  A. Torque off. Move every joint except the wrist roll to both of its ends. The table shows the current
     count, the visited range and its middle. Press Enter when every joint has reached both ends.
  B. Place every joint in the middle of its range (`now-mid` near 0) and press Enter.
  C. The homing offsets are computed so that the MIDDLE OF THE RANGE RECORDED IN A becomes 2047. The pose
     of B only cross-checks that middle; the arm does not have to keep still at any point.
  D. The calibration is written to the servos — only once every range passed its checks.
  E. Verify: move the joints to both ends again. In the new frame every range must be as wide as in A and
     centred on 2047. Otherwise the previous calibration is restored and nothing is saved.

Without a terminal the joints are recorded for --duration seconds and steps B and E are skipped.
--skip-homing keeps the stored homing offsets and only records the ranges (step A, then the checks).
--no-write runs everything but writes nothing to the servos or to the calibration file.

Checks on a recorded range: a reading that jumps from the previous one is held back until the next
reading confirms it, so an isolated bus glitch never widens a range. shoulder_lift and elbow_flex turn
about 2500 counts and must lie within MIN_SPAN_LIMITED..MAX_SPAN; shoulder_pan turns about 350 deg and
must leave at least MIN_GAP counts free; wrist_flex is accepted either as a limited joint or as a
near-full-turn one (span_bounds). A joint outside its bounds is reported and nothing is written.

Usage:
    python calibrate_arm.py PORT --kind follower --id amazing_hand_follower [--no-write]
    python calibrate_arm.py PORT --kind follower --id amazing_hand_follower --skip-homing
"""

import argparse
import json
import sys
import threading
import time
from collections import deque
from pathlib import Path

FULL_TURN_MOTOR = "wrist_roll"
# Joints that turn nearly a full turn: the base joint (measured 4010 counts on 2026-12-30) and the leader's
# gripper (stock calibrations record 434-4003 and 564-4067). A wide span is normal for them.
NEAR_FULL_TURN_MOTORS = ("shoulder_pan", "gripper")
TURN = 4096  # counts per turn of the position register
MIN_SPAN_LIMITED = 2000  # shoulder_lift / elbow_flex move about 2500 counts
MIN_SPAN_NEAR_FULL = 3400  # shoulder_pan / wrist_flex turn about 350 deg (3980 counts)
MAX_SPAN = 2800  # raw counts; the pitch joints of the SO-102 move about 2500 (MJCF +-112 .. +-121.5 deg), a turn is 4096
MIN_GAP = 40  # counts a near-full-turn joint must leave free (shoulder_pan left 86 on 2026-12-30); its middle is undefined without a gap
MIN_MARGIN = 100  # raw counts the middle pose must keep away from both ends of the recorded range
MAX_STEP = 300  # raw counts a joint may move between two 50 Hz samples; a larger jump is a glitch or the 0/4095 wrap
CONFIRM_TOL = 50  # two consecutive readings this close together confirm a jump as real
PLACE_TOL = 300  # counts the hand-placed middle (step B) may differ from the middle of the range of step A
SPAN_TOL = 250  # counts the re-recorded width (step E) may differ from the width of step A
CENTRE_TOL = 200  # counts the middle of a re-recorded range (step E) may lie away from 2047
READINGS_AVG = 10  # readings averaged for the pose of step B


def circular_diff(b, a):
    """Signed shortest step from count `a` to count `b` on the turn, in [-TURN/2, TURN/2)."""
    return ((b - a + TURN // 2) % TURN) - TURN // 2


class RangeTracker:
    """Min/max of the plausible readings per motor.

    A reading within `max_step` counts of the last accepted one is taken as is. A larger jump is
    held back until the next reading lies within `confirm_tol` of it: an isolated bus glitch never
    is confirmed and is dropped; a sustained jump (a fast move, or the position register wrapping
    0 <-> 4095) is, and both readings count — the wrap then shows up in the span, which the caller
    checks against MAX_SPAN. The very first reading only anchors, it does not seed the range (it
    may itself be a glitch)."""

    def __init__(self, first, max_step=MAX_STEP, confirm_tol=CONFIRM_TOL):
        self.max_step, self.confirm_tol = max_step, confirm_tol
        self.mins, self.maxes = {}, {}
        self.rejected = {motor: 0 for motor in first}
        self._prev = dict(first)
        self._held = {}

    def feed(self, positions):
        for motor, value in positions.items():
            held = self._held.get(motor)
            if held is not None and abs(circular_diff(value, held)) <= self.confirm_tol:
                self._accept(motor, held)  # confirmed by this reading: the jump was real
            if abs(circular_diff(value, self._prev[motor])) <= self.max_step:
                self._accept(motor, value)
            else:
                self._held[motor] = value
                self.rejected[motor] += 1

    def _accept(self, motor, value):
        self._held.pop(motor, None)
        self._prev[motor] = value
        self.mins[motor] = value if motor not in self.mins else min(value, self.mins[motor])
        self.maxes[motor] = value if motor not in self.maxes else max(value, self.maxes[motor])


def over_span(motors, mins, maxes, max_span=MAX_SPAN):
    """Motors whose recorded plain range is wider than `max_span` without being a plausible wide range: a limited
    joint that turned (nearly) a full turn. Joints that turn nearly a full turn are never listed."""
    return [
        m
        for m in motors
        if m != FULL_TURN_MOTOR
        and m not in NEAR_FULL_TURN_MOTORS
        and maxes[m] - mins[m] > max_span
        and not span_plausible(m, maxes[m] - mins[m])
    ]


class VisitedRange:
    """Which counts of the turn a joint was seen at, kept across the 0/4095 wrap.

    Readings are filtered like RangeTracker: a jump larger than `max_step` is held back until the next
    reading lies within `confirm_tol` of it, so an isolated glitch never counts. The counts passed between
    two accepted readings are marked as well, so a fast move leaves no hole inside the range, while the
    stretch between the two ends of the range (never crossed) stays empty. That largest empty arc is the
    joint's mechanical gap; the range is its complement, wrapped or not."""

    def __init__(self, first, max_step=600, confirm_tol=CONFIRM_TOL):
        self.max_step, self.confirm_tol = max_step, confirm_tol
        self.visited = bytearray(TURN)
        self.rejected = 0
        self._prev = first % TURN
        self._held = None

    def feed(self, value):
        value %= TURN
        held = self._held
        if held is not None and abs(circular_diff(value, held)) <= self.confirm_tol:
            self._accept(held, mark_between=False)  # confirmed by this reading: the jump was real
        step = circular_diff(value, self._prev)
        if abs(step) <= self.max_step:
            self._accept(value, mark_between=True)
        else:
            self._held = value
            self.rejected += 1

    def _accept(self, value, mark_between):
        self._held = None
        if mark_between:
            step = circular_diff(value, self._prev)
            for k in range(abs(step) + 1):
                self.visited[(self._prev + (k if step >= 0 else -k)) % TURN] = 1
        else:
            self.visited[value] = 1
        self._prev = value

    def range(self):
        """(start, end, gap): the first and last visited count of the complement of the largest empty arc, and the
        length of that arc. `None` when nothing was visited or nothing is empty (a true full turn)."""
        v = self.visited
        try:
            anchor = v.index(1)
        except ValueError:
            return None
        if all(v):
            return None
        best_start, best_len, run_start, run_len = 0, 0, 0, 0
        for k in range(1, TURN + 1):  # every position after the anchor; the anchor is visited, so no run is cut
            if v[(anchor + k) % TURN]:
                if run_len > best_len:
                    best_start, best_len = run_start, run_len
                run_len = 0
            else:
                if run_len == 0:
                    run_start = (anchor + k) % TURN
                run_len += 1
        return (best_start + best_len) % TURN, (best_start - 1) % TURN, best_len


def centred_homing(old_offset, start, span):
    """(homing offset, range_min, range_max) that move the middle of a range of `span` counts starting at
    `start` (counts in the current frame) onto 2047.

    A Feetech servo reports Present_Position = Actual_Position - Homing_Offset (lerobot's _get_half_turn_homings
    relies on it), so moving the offset by `shift` moves the register by -shift at an unchanged pose. The first
    real run on 2026-12-30 had the sign the other way round: the verify step caught it and the previous
    calibration was restored."""
    middle = (start + span // 2) % TURN
    shift = circular_diff(middle, 2047)
    offset = ((old_offset + shift + TURN // 2) % TURN) - TURN // 2
    return offset, 2047 - span // 2, 2047 - span // 2 + span - 1


LIMITED_SPAN = (MIN_SPAN_LIMITED, MAX_SPAN)
NEAR_FULL_TURN_SPAN = (MIN_SPAN_NEAR_FULL, TURN - MIN_GAP)
BOUNDS_NOTE = (
    f"limited joints {MIN_SPAN_LIMITED}-{MAX_SPAN} counts, near-full-turn joints "
    f"{MIN_SPAN_NEAR_FULL}-{TURN - MIN_GAP}, wrist_flex either"
)


def span_bounds(motor):
    """The plausible widths of the range of `motor`, as (lowest, highest) count intervals."""
    if motor == "wrist_flex":
        # 2316 counts (203 deg) with this recorder on 2026-12-30 and 2406 on 2026-12-11, like a stock SO-102
        # (about 170-196 deg); the user reported about 350 deg on 2026-12-30. Both widths are accepted.
        return [LIMITED_SPAN, NEAR_FULL_TURN_SPAN]
    if motor == FULL_TURN_MOTOR or motor in NEAR_FULL_TURN_MOTORS:
        return [NEAR_FULL_TURN_SPAN]
    return [LIMITED_SPAN]


def span_plausible(motor, span):
    return any(low <= span <= high for low, high in span_bounds(motor))


def check_ranges(motors, ranges):
    """({motor: (start, end, span, gap)} of the joints with a plausible visited range, [joints without])."""
    ok, bad = {}, []
    for motor in motors:
        found = ranges.get(motor)
        if found is not None:
            start, end, gap = found
            span = TURN - gap
            if span_plausible(motor, span):
                ok[motor] = (start, end, span, gap)
                continue
        bad.append(motor)
    return ok, bad


def shift_verdict(seen, expected, tol=40):
    """"ok" when the register moved by the homing shift, "opposite" when it moved by the negative of it (the
    servo applies the offset the other way round: the first real run on 2026-12-30 did, because centred_homing
    had its sign wrong), else None (the arm moved during the write; step E verifies anyway)."""
    if abs(seen - expected) <= tol:
        return "ok"
    if abs(expected) > 2 * tol and abs(seen + expected) <= tol:
        return "opposite"
    return None


def verify_centred(facts, expected_spans):
    """Problems of a range re-recorded in the centred frame: {motor: reason}."""
    problems = {}
    for motor, (start, end, span, gap) in facts.items():
        if abs(span - expected_spans[motor]) > SPAN_TOL:
            problems[motor] = f"width {span} differs from {expected_spans[motor]} by more than {SPAN_TOL}"
        elif abs(circular_diff((start + span // 2) % TURN, 2047)) > CENTRE_TOL:
            problems[motor] = "the middle of the range is not at 2047"
    return problems


def retry(action, attempts=3, pause=0.3):
    """Run a servo access again after a dropped status packet; raise the last error after `attempts` tries.

    Only for accesses that can be repeated as they are (reading a register, or a calibration write that
    sets every value it touches)."""
    for n in range(attempts):
        try:
            return action()
        except ConnectionError:
            if n == attempts - 1:
                raise
            print(f"  a status packet was dropped; retrying ({n + 2}/{attempts})...", flush=True)
            time.sleep(pause)


class LiveRecorder:
    """Reads the joints in a background thread: the latest reading, the average of the last READINGS_AVG
    readings, and per joint the visited counts (VisitedRange) and the plain min/max (RangeTracker)."""

    def __init__(self, bus, motors):
        self.bus, self.motors = bus, list(motors)
        self.lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.failures = 0
        self.reset()

    def reset(self):
        """Start over from the current pose (the ranges are empty again). Call with the thread stopped."""
        first = self.bus.sync_read("Present_Position", self.motors, normalize=False, num_retry=2)
        with self.lock:
            self.now = dict(first)
            self.recent = deque([dict(first)], maxlen=READINGS_AVG)
            self.tracker = RangeTracker(first)
            self.visited = {motor: VisitedRange(first[motor]) for motor in self.motors}
            self.failures = 0

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None

    def restart(self):
        self.stop()
        self.reset()
        self.start()

    def _run(self):
        while not self._stop.is_set():
            try:
                positions = self.bus.sync_read("Present_Position", self.motors, normalize=False, num_retry=2)
            except ConnectionError:
                self.failures += 1  # a dropped packet now and then is fine
                self._stop.wait(0.02)
                continue
            with self.lock:
                self.failures = 0
                self.now = dict(positions)
                self.recent.append(dict(positions))
                self.tracker.feed(positions)
                for motor in self.motors:
                    self.visited[motor].feed(positions[motor])
            self._stop.wait(0.02)

    def snapshot(self):
        """(now, visited ranges, averaged pose, plain min/max) — all dicts keyed by motor."""
        with self.lock:
            n = len(self.recent)
            average = {motor: round(sum(r[motor] for r in self.recent) / n) for motor in self.motors}
            ranges = {motor: self.visited[motor].range() for motor in self.motors}
            plain = {motor: (self.tracker.mins.get(motor), self.tracker.maxes.get(motor)) for motor in self.motors}
            return dict(self.now), ranges, average, plain


COLUMNS = " joint          |    now |  start |    end |   span |    gap | middle | now-mid"


def table_rows(motors, now, ranges):
    rows = []
    for motor in motors:
        found = ranges.get(motor)
        current = now.get(motor, 0)
        if found is None:
            rows.append(f" {motor:<13} | {current % TURN:>6} |   —   move this joint to both of its ends")
            continue
        start, end, gap = found
        span = TURN - gap
        middle = (start + span // 2) % TURN
        rows.append(
            f" {motor:<13} | {current % TURN:>6} | {start:>6} | {end:>6} | {span:>6} | {gap:>6} | {middle:>6} | "
            f"{circular_diff(current, middle):>7}"
        )
    return rows


def wait_for_enter(live, motors, title, refresh=0.2):
    """Refresh the live table until Enter is pressed; the recorder's snapshot at that moment is returned."""
    import select

    printed = 0
    while True:
        now, ranges, average, plain = live.snapshot()
        block = [f"{title}  — no time limit, press Enter when done", COLUMNS, *table_rows(motors, now, ranges)]
        if live.failures > 20:
            block.append("  no answer from the servos (check the power and the USB cable)")
        if printed:
            print(f"\x1b[{printed}A", end="", flush=True)  # back up to the top of the previous table
        for line in block:
            print("\x1b[2K" + line, flush=True)
        printed = len(block)
        if select.select([sys.stdin], [], [], refresh)[0]:
            if sys.stdin.readline() == "":
                raise EOFError("Enter was not received")
            return live.snapshot()


def main():
    from dataclasses import replace

    import draccus

    from lerobot.motors import MotorCalibration, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus, OperatingMode
    from lerobot.motors.so_arm102 import so102_motors
    from lerobot.utils.constants import HF_LEROBOT_CALIBRATION, ROBOTS, TELEOPERATORS

    calibration_dirs = {
        "follower": HF_LEROBOT_CALIBRATION / ROBOTS / "so102_amazing_hand",
        "leader": HF_LEROBOT_CALIBRATION / TELEOPERATORS / "so102_leader",
    }
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("port")
    ap.add_argument("--kind", choices=list(calibration_dirs), required=True)
    ap.add_argument("--id", required=True)
    ap.add_argument(
        "--duration",
        type=float,
        default=90.0,
        help="seconds to record the ranges when not run from a terminal (then the homing is centred on the "
        "middle of the recorded ranges without the cross-checks of steps B and E)",
    )
    ap.add_argument("--batch", action="store_true", help="never wait for Enter, even in a terminal")
    ap.add_argument(
        "--record-wrist-roll",
        action="store_true",
        help="also record the wrist roll range (by default it stays a full turn, as in LeRobot)",
    )
    ap.add_argument(
        "--skip-homing",
        action="store_true",
        help="keep the homing offsets already stored in the servos and only record the ranges",
    )
    ap.add_argument(
        "--merge-ranges",
        nargs="*",
        default=[],
        metavar="JSON",
        help="range files saved by a previous run; their min/max are merged with this recording",
    )
    ap.add_argument(
        "--save-ranges",
        default=None,
        metavar="JSON",
        help="where to save the recorded ranges (default: local_tools/logs/<kind>_ranges_<time>.json)",
    )
    ap.add_argument(
        "--no-write",
        action="store_true",
        help="only record and check (the log files are still written): write nothing to the servos, and neither "
        "the torque nor the operating mode is touched",
    )
    args = ap.parse_args()
    interactive = sys.stdin.isatty() and sys.stdout.isatty() and not args.batch
    centring = not args.skip_homing

    def abort(message):
        print(f"\nABORT: {message} Nothing was written.")
        return 1

    bus = FeetechMotorsBus(
        port=args.port,
        motors=so102_motors(MotorNormMode.DEGREES, with_gripper=args.kind == "leader"),
        calibration=None,
    )
    bus.connect()
    try:
        if not args.no_write:
            bus.disable_torque()
            for motor in bus.motors:
                bus.write("Operating_Mode", motor, OperatingMode.POSITION.value)
        if args.no_write:
            print("--no-write: nothing is written to the servos or to the calibration file.", flush=True)

        # What the servos hold now: the homing offsets (kept unless they are re-centred) and, for a restore, the limits.
        homing_offsets = {
            motor: retry(lambda m=motor: bus.read("Homing_Offset", m, normalize=False)) for motor in bus.motors
        }
        previous = {
            motor: MotorCalibration(
                id=m.id,
                drive_mode=1 if (args.kind == "leader" and motor == "gripper") else 0,
                homing_offset=int(homing_offsets[motor]),
                range_min=int(retry(lambda m=motor: bus.read("Min_Position_Limit", m, normalize=False))),
                range_max=int(retry(lambda m=motor: bus.read("Max_Position_Limit", m, normalize=False))),
            )
            for motor, m in bus.motors.items()
        }
        print(f"Homing offsets stored in the servos: {homing_offsets}", flush=True)

        motors = list(bus.motors) if args.record_wrist_roll else [m for m in bus.motors if m != FULL_TURN_MOTOR]
        to_centre = [m for m in motors if m != FULL_TURN_MOTOR] if centring else []
        live = LiveRecorder(bus, motors)

        try:
            live.start()
            now = ranges = average = plain = None
            if interactive:
                while True:
                    print(
                        "\nA. Torque off. Move every joint to BOTH of its ends, slowly (a few times). "
                        "The table shows the visited range."
                    )
                    now, ranges, average, plain = wait_for_enter(live, motors, "A: explore the range")
                    if not centring:
                        break
                    ok, bad = check_ranges(to_centre, ranges)
                    if not bad:
                        break
                    print(
                        f"  {bad}: the range is not plausible yet ({BOUNDS_NOTE}). Keep moving those joints to "
                        "both of their ends, then press Enter again (Ctrl-C to abort)."
                    )
                if centring:
                    print(
                        "\nB. Place every joint in the MIDDLE of its range: the `now-mid` column should come close "
                        "to 0. The arm does not have to keep still."
                    )
                    now, ranges, average, plain = wait_for_enter(live, motors, "B: place the joints in the middle")
            else:
                print(f"Recording for {args.duration:.0f} s: move {motors} through their entire range of motion...")
                time.sleep(args.duration)
                live.stop()
                now, ranges, average, plain = live.snapshot()
        except EOFError as e:
            return abort(f"{e}.")
        finally:
            live.stop()

        mins = {motor: plain[motor][0] for motor in motors}
        maxes = {motor: plain[motor][1] for motor in motors}
        rejected = {motor: n for motor, n in live.tracker.rejected.items() if n}
        if rejected:
            print(f"Held back as unconfirmed jumps: {rejected}")
        for path in args.merge_ranges:
            for motor, (low, high) in json.loads(Path(path).read_text()).items():
                if motor in mins and mins[motor] is not None:
                    mins[motor] = min(mins[motor], low)
                    maxes[motor] = max(maxes[motor], high)
            print(f"Merged ranges from {path}", flush=True)
        if not args.record_wrist_roll:
            mins[FULL_TURN_MOTOR], maxes[FULL_TURN_MOTOR] = 0, 4095

        stamp = time.strftime("%Y%m%d_%H%M%S")
        logs = Path(__file__).parent / "logs"
        centring_facts = {}
        if centring:
            ok, bad = check_ranges(to_centre, ranges)
            print("\n measured in the current frame (counts) | homing offset shift (the register moves by its negative)")
            print(" joint          |  start |    end |   span |    gap | middle | shift")
            for motor in to_centre:
                found = ranges.get(motor)
                if found is None or motor in bad:
                    print(f" {motor:<13} | no plausible range")
                    continue
                start, end, gap = found
                span, middle = TURN - gap, (start + (TURN - gap) // 2) % TURN
                centring_facts[motor] = {
                    "current_start": start,
                    "current_end": end,
                    "span": span,
                    "gap": gap,
                    "homing_before": int(homing_offsets[motor]),
                    "homing_shift": circular_diff(middle, 2047),  # the register moves by its negative
                }
                print(
                    f" {motor:<13} | {start:>6} | {end:>6} | {span:>6} | {gap:>6} | {middle:>6} | "
                    f"{centring_facts[motor]['homing_shift']:>6}"
                )
            logs.mkdir(parents=True, exist_ok=True)
            (logs / f"{args.kind}_centring_{stamp}.json").write_text(json.dumps(centring_facts, indent=2))
            if bad:
                return abort(f"the range of {bad} is not plausible ({BOUNDS_NOTE}).")
            off = [
                motor
                for motor, facts in centring_facts.items()
                if abs(circular_diff(average[motor], (facts["current_start"] + facts["span"] // 2) % TURN)) > PLACE_TOL
            ]
            if off and interactive:  # without a terminal nobody placed the joints (step B is skipped)
                return abort(
                    f"the middle you placed ({ {m: average[m] for m in off} }) is more than {PLACE_TOL} counts away "
                    f"from the middle of the recorded range for {off}. Explore the range again."
                )
            for motor, facts in centring_facts.items():
                homing_offsets[motor], mins[motor], maxes[motor] = centred_homing(
                    facts["homing_before"], facts["current_start"], facts["span"]
                )
                facts["homing_after"] = int(homing_offsets[motor])

        missing = [m for m in motors if mins[m] is None or maxes[m] is None]
        if missing:
            return abort(f"no plausible reading for {missing}.")
        too_wide = [] if centring else over_span(motors, mins, maxes)
        if too_wide and not args.no_write:
            return abort(
                f"the recorded range of {too_wide} spans more than {MAX_SPAN} counts — a limited joint cannot turn "
                "a full turn (the position register wrapped 0 <-> 4095, or the readings glitched). Record it again, "
                "or re-home so that the range does not cross the wrap."
            )

        calibration = {
            motor: MotorCalibration(
                id=m.id,
                drive_mode=0,
                homing_offset=int(homing_offsets[motor]),
                range_min=int(mins[motor]),
                range_max=int(maxes[motor]),
            )
            for motor, m in bus.motors.items()
        }
        if args.kind == "leader":
            # The SO-ARM 102 gripper is inverted, as in the `lerobot_robot_so_arm102` plugin.
            calibration["gripper"] = replace(calibration["gripper"], drive_mode=1)

        print("\n joint          | homing_offset | range_min | range_max | margin to middle pose | free counts")
        outside, narrow_gap = [], []
        for motor, cal in calibration.items():
            middle = 2047  # present position of the middle pose, by definition of the half-turn homing
            low, high = middle - cal.range_min, cal.range_max - middle
            gap = TURN - (cal.range_max - cal.range_min)
            print(f" {motor:<13} | {cal.homing_offset:>13} | {cal.range_min:>9} | {cal.range_max:>9} | {low:>6} / {high:<6} | {gap:>6}")
            if motor not in to_centre and motor != FULL_TURN_MOTOR and motor not in NEAR_FULL_TURN_MOTORS and (low < MIN_MARGIN or high < MIN_MARGIN):
                outside.append(motor)
            if motor != FULL_TURN_MOTOR and motor in NEAR_FULL_TURN_MOTORS and gap < MIN_GAP:
                narrow_gap.append(motor)
        if narrow_gap:
            print(f"\nWARNING: the range of {narrow_gap} leaves fewer than {MIN_GAP} counts free: it may have crossed 0/4095.")
        if outside and not args.no_write:
            return abort(f"the middle pose is too close to an end of the recorded range for {outside}.")

        if args.no_write:
            if too_wide:
                print(f"\nA real run would ABORT here: {too_wide} span more than {MAX_SPAN} counts.")
            if outside:
                print(f"\nA real run would ABORT here: the middle pose is too close to an end for {outside}.")
            print("\n--no-write: the ranges were recorded and checked only. Nothing was written.")
            return 0

        before = bus.sync_read("Present_Position", normalize=False, num_retry=2)
        retry(lambda: bus.write_calibration(calibration))
        after = bus.sync_read("Present_Position", normalize=False, num_retry=2)
        if centring:
            # At an unchanged pose the register moves by the homing shift (register = actual - offset). A
            # sagging arm makes the check inconclusive (reported, not enforced); a register that moved by the
            # NEGATIVE of the shift is a hard failure: the previous calibration goes straight back.
            print("\n position register before -> after the write (an unmoved joint shifts by its homing shift)")
            opposite = []
            for motor, facts in centring_facts.items():
                expected = circular_diff(facts["homing_before"], calibration[motor].homing_offset)
                seen = circular_diff(after[motor], before[motor])
                verdict = shift_verdict(seen, expected)
                print(
                    f" {motor:<13} {before[motor]:>6} -> {after[motor]:>6}   shift {seen:>6}   expected {expected:>6}   "
                    f"{verdict or 'differs (the arm moved?)'}"
                )
                if verdict == "opposite":
                    opposite.append(motor)
            (logs / f"{args.kind}_centring_{stamp}.json").write_text(json.dumps(centring_facts, indent=2))
            if opposite:
                retry(lambda: bus.write_calibration(previous))
                return abort(
                    f"the register of {opposite} moved by the NEGATIVE of the homing shift: these servos apply the "
                    "offset the other way round than lerobot's homing assumes. The previous calibration was "
                    "restored to the servos."
                )

        if centring and interactive:
            # E. Verify in the new frame; restore the previous calibration when it does not hold.
            print("\nE. Verify: the new homing is in the servos. Move every joint to both of its ends once more.")
            live.restart()
            try:
                _, ranges, _, _ = wait_for_enter(live, motors, "E: verify the range in the new frame")
            except EOFError as e:
                retry(lambda: bus.write_calibration(previous))
                return abort(f"{e}. The previous calibration was restored to the servos.")
            finally:
                live.stop()
            ok, bad = check_ranges(to_centre, ranges)
            problems = {motor: "no plausible range in the new frame" for motor in bad}
            problems.update(verify_centred(ok, {motor: f["span"] for motor, f in centring_facts.items()}))
            if problems:
                retry(lambda: bus.write_calibration(previous))
                print(f"  {problems}")
                return abort("the re-recorded ranges do not match in the new frame. The previous calibration was restored to the servos.")
            print("  verified: every range is as wide as before and centred on 2047.")

        save_path = Path(args.save_ranges) if args.save_ranges else logs / f"{args.kind}_ranges_{stamp}.json"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps({motor: [int(mins[motor]), int(maxes[motor])] for motor in motors}, indent=2))
        print(f"Recorded ranges saved to {save_path}")
        fpath = Path(calibration_dirs[args.kind]) / f"{args.id}.json"
        fpath.parent.mkdir(parents=True, exist_ok=True)
        with open(fpath, "w") as f, draccus.config_type("json"):
            draccus.dump(calibration, f, indent=4)
        print(f"\nCalibration written to the servos and saved to {fpath}")
        print(f"  servos calibrated: {bus.is_calibrated}")
        return 0 if bus.is_calibrated else 1
    finally:
        bus.disconnect(disable_torque=not args.no_write)


if __name__ == "__main__":
    sys.exit(main())
