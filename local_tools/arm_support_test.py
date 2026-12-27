#!/usr/bin/env python
"""Light load test: can the SO-102 hold the AmazingHand against gravity?

Only the arm bus is touched (the hand bus is never opened until stage 3, so the fingers
hang limp -- that is the honest worst case for weight). The protocol:

1. Home: torque is enabled where the arm stands (or re-held if a killed run left it on),
   then `shoulder_lift`, `elbow_flex` and `wrist_flex` are raised --home-deg in their
   confirmed "up" directions (UP_SIGNS below). That raised pose is the home for the whole
   test -- the hand hangs in the air clear of the table, and it is where the arm returns
   at the end.
2. Baseline hold (~3 s) at the home pose.
3. Raise 1: `elbow_flex` steps --stage1-deg further up, then holds --hold-s.
4. Raise 2: all three joints step --stage2-deg further up, then hold --hold-s.
5. Hand open/close: the AmazingHand cycles open -> middle -> close -> middle while the
   arm holds the raised pose (arm monitoring continues throughout).
6. Return + rest: the joints walk back to the home pose, then are lowered gently to the
   start pose (where the arm stood when the run began -- normally its resting spot).
   While lowering, a joint that stops tracking its goal is considered resting on
   something and stops being pushed, so nothing is pressed into the table. Only after
   that the torque is dropped. An abort (sag, stall, over-temp) takes the same path;
   only Ctrl+C drops the torque on the spot.

The position error and Present_Load during the holds answer the question: a joint that
sags (error grows past ~13 deg) or loads near 100 % cannot support the hand.

UP_SIGNS was confirmed by eye on the real arm on 2026-12-12 (+ = counts increase):
shoulder_lift + raises the arm, elbow_flex + (extend) raises the forearm, wrist_flex -
raises the hand. Do NOT infer directions from the Present_Load sign: while the hand
rested on the table the sign was dominated by the contact and came out inverted.

wrist_roll (ID 5) is never moved: its calibration says full turn, but the hand mount has
a physical limit that was never recorded -- ramp() refuses to command it.

When the torque is dropped at the very end the arm and the fingers go limp, so keep a
hand under the arm. If the servos are found with torque already on (the leftover of a
killed run), the test re-holds where the arm stands instead of dropping it.

Usage:
    python arm_support_test.py [PORT] [--home-deg 12] [--stage1-deg 12] [--stage2-deg 12]
                              [--hold-s 8] [--home-file JSON] [--no-hand] [--no-stage2]

With --home-file local_tools/config/home_pose.json the home phase moves to the recorded
pose that was verified good on 2026-12-12 (see local_tools/config/home_pose.md).
"""

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

from lerobot.motors import MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus, OperatingMode
from lerobot.motors.so_arm102 import so102_motors
from rustypot import Sts3215PyController

DEFAULT_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B91028541-if00"
DEFAULT_HAND_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B90149675-if00"
# SO-102 AmazingHand config values (hand_middle_pos measured 2026-12-11).
HAND_MIDDLE = [-22.2, -18.5, -10.7, -15.7, -12.5, -0.9, 9.5, 16.4]
HAND_OPEN_OFF = [-30.0, 30.0, -30.0, 30.0, -30.0, 30.0, -30.0, 30.0]
HAND_CLOSE_OFF = [80.0, -80.0, 80.0, -80.0, 80.0, -80.0, 70.0, -70.0]
HAND_OPEN_SPEED = 10.0
HAND_CLOSE_SPEEDS = [3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 4.0, 4.0]
HAND_SERVO_IDS = list(range(1, 9))
HAND_MAX_ERR_DEG = 8.0  # a finger further off its goal is blocked or jammed
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
RAISE_JOINTS = ["shoulder_lift", "elbow_flex", "wrist_flex"]
RETURN_JOINTS = RAISE_JOINTS
EXTEND_JOINT = "elbow_flex"
# Confirmed by eye on the real arm on 2026-12-12 (+ = counts increase): lift + raises the
# arm, elbow + (extend) raises the forearm, wrist - raises the hand. The Present_Load sign
# is NOT a reliable up-indicator on this robot (see the docstring).
UP_SIGNS = {"shoulder_lift": +1, "elbow_flex": +1, "wrist_flex": -1}
WRIST_ROLL_GUARD_DEG = 10.0  # its physical limit was never calibrated; never command it
COUNTS_PER_DEG = 4096 / 360.0
CYCLE_S = 0.05
STEP_COUNTS = 3  # per cycle -> <= ~5.3 deg/s
MARGIN_COUNTS = 60  # keep goals this far from the servos' position limits
ABORT_ERR = 300  # moving: error (counts) with no progress -> overloaded/stuck
FAIL_ERR = 150  # holding: error while goal is constant -> sagging
CONTACT_ERR = 30  # while lowering: sustained tracking error this big means the joint rests
CONTACT_CYCLES = 6  # ...on something; stop pushing after this many cycles (~0.3 s)
STALL_COUNTS = 10  # ...and travelled less than this over the stall window
STALL_WINDOW_S = 0.6
MAX_TEMP_C = 60.0
MIN_VOLT_01V = 60  # 6.0 V
BAD_READ_STREAK = 3  # over-temp / under-volt must persist this many reads to abort
VOLT_TEMP_EVERY = 5  # read them every Nth cycle
LOG_DIR = Path(__file__).parent / "logs"


class Abort(Exception):
    pass


def deg(counts):
    return counts / COUNTS_PER_DEG


def deg2counts(d):
    return int(round(d * COUNTS_PER_DEG))


def clamp_goal(joint, value, limits):
    lo, hi = limits[joint]
    return int(max(lo + MARGIN_COUNTS, min(hi - MARGIN_COUNTS, value)))


class Hand:
    """The AmazingHand on its own bus, driven like `hand_direction_test.py`."""

    def __init__(self, port):
        self.c = Sts3215PyController(serial_port=port, baudrate=1_000_000, timeout=0.5)
        self.torque_on = False

    def hold_present(self):
        """Torque on where the fingers are, so they cannot jump to a stale goal."""
        self.c.sync_write_goal_speed(HAND_SERVO_IDS, [HAND_OPEN_SPEED] * 8)
        self.c.sync_write_goal_position(HAND_SERVO_IDS, [float(v) for v in self.c.sync_read_present_position(HAND_SERVO_IDS)])
        self.c.sync_write_torque_enable(HAND_SERVO_IDS, [True] * 8)
        self.torque_on = True

    def go(self, offsets, speeds):
        """Move to middle + offsets [deg]; returns the absolute goals [deg]."""
        goals = [m + a for m, a in zip(HAND_MIDDLE, offsets)]
        self.c.sync_write_goal_speed(HAND_SERVO_IDS, [float(s) for s in speeds])
        self.c.sync_write_goal_position(HAND_SERVO_IDS, [math.radians(g) for g in goals])
        return goals

    def errors_deg(self, goals_deg):
        present = [math.degrees(v) for v in self.c.sync_read_present_position(HAND_SERVO_IDS)]
        return [abs(p - g) for p, g in zip(present, goals_deg)]

    def go_servos(self, ids, goals_deg, speeds):
        """Move only the servos in ids to absolute goals [deg]."""
        self.c.sync_write_goal_speed(ids, [float(s) for s in speeds])
        self.c.sync_write_goal_position(ids, [math.radians(g) for g in goals_deg])
        return goals_deg

    def errors_ids(self, ids, goals_deg):
        present = [math.degrees(v) for v in self.c.sync_read_present_position(ids)]
        return [abs(p - g) for p, g in zip(present, goals_deg)]

    def off(self):
        self.c.sync_write_torque_enable(HAND_SERVO_IDS, [False] * 8)
        self.torque_on = False

    def shutdown(self):
        try:
            if self.torque_on:
                self.off()
        finally:
            self.c.close()


def rest(sampler, arm_goals, seconds, phase):
    """Keep sampling the arm at full rate while the hand (or nothing) moves."""
    prev_pos = {}
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        sampler.cycle(phase, arm_goals, prev_pos, False, {})
        time.sleep(CYCLE_S)


class Sampler:
    """Reads the bus once per cycle, writes one CSV row per joint, checks aborts."""

    def __init__(self, bus, csv_path):
        self.bus = bus
        self.t0 = time.perf_counter()
        self.volt_min = 255
        self.temp_max = 0
        self.rows = 0
        self.cycles = 0
        self.volt_low_streak = 0
        self.temp_high_streak = 0
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.f = open(csv_path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["t_s", "phase", "joint", "goal", "present", "err", "load", "volt_0.1V", "temp_C"])

    def close(self):
        self.f.close()

    def cycle(self, phase, goals, prev_pos, moving, stalls):
        """One read cycle. goals covers every joint. prev_pos/stalls feed stall detection
        while moving (pass an empty dict each when holding). Returns (pos, load)."""
        pos = self.bus.sync_read("Present_Position", normalize=False, num_retry=2)
        load = self.bus.sync_read("Present_Load", normalize=False, num_retry=2)
        t = time.perf_counter() - self.t0
        volt = temp = None
        if self.cycles % VOLT_TEMP_EVERY == 0:
            volt = min(self.bus.sync_read("Present_Voltage", normalize=False, num_retry=2).values())
            temp = max(self.bus.sync_read("Present_Temperature", normalize=False, num_retry=2).values())
            self.volt_min = min(self.volt_min, volt)
            self.temp_max = max(self.temp_max, temp)
            # The STS servos occasionally emit a single bogus SRAM reading while busy, so only a
            # sustained excursion aborts.
            self.volt_low_streak = self.volt_low_streak + 1 if volt < MIN_VOLT_01V else 0
            self.temp_high_streak = self.temp_high_streak + 1 if temp >= MAX_TEMP_C else 0
            if self.volt_low_streak >= BAD_READ_STREAK:
                raise Abort(f"supply voltage stayed under {MIN_VOLT_01V / 10:.1f} V (last {volt / 10:.1f} V)")
            if self.temp_high_streak >= BAD_READ_STREAK:
                raise Abort(f"servo temperature stayed at {temp} C over {BAD_READ_STREAK} reads")
        for joint in JOINTS:
            err = pos[joint] - goals[joint]
            self.w.writerow([f"{t:.2f}", phase, joint, goals[joint], pos[joint], err, load[joint], volt, temp])
            if moving:
                if abs(err) > ABORT_ERR:
                    if abs(pos[joint] - prev_pos.get(joint, pos[joint])) < STALL_COUNTS:
                        stalls[joint] = stalls.get(joint, 0.0) + CYCLE_S
                        if stalls[joint] >= STALL_WINDOW_S:
                            raise Abort(
                                f"{joint}: stalled (err {deg(err):+.1f} deg, load {load[joint] / 10:.0f} %)"
                            )
                    else:
                        stalls[joint] = 0.0
            elif abs(err) > FAIL_ERR:
                raise Abort(
                    f"{joint} is sagging while holding (err {deg(err):+.1f} deg, load {load[joint] / 10:.0f} %)"
                )
            prev_pos[joint] = pos[joint]
        self.rows += len(JOINTS)
        self.cycles += 1
        return pos, load

    def status(self, phase, goals, pos, load):
        errs = "  ".join(f"{j[:6]}:{deg(pos[j] - goals[j]):+5.1f}" for j in RAISE_JOINTS)
        loads = "  ".join(f"{j[:6]}:{load[j] / 10:4.0f}%" for j in RAISE_JOINTS)
        print(f"  [{phase:<11}] err {errs}  load {loads}", flush=True)


def ramp(bus, joint_list, targets, goals, limits, sampler, phase):
    """Step every joint in joint_list toward targets[joint] by <= STEP_COUNTS per cycle."""
    if "wrist_roll" in joint_list:
        print("  refusing to move wrist_roll (its physical limit was never calibrated)")
        joint_list = [j for j in joint_list if j != "wrist_roll"]
        if not joint_list:
            return goals
    targets = {j: clamp_goal(j, targets[j], limits) for j in joint_list}
    for j in joint_list:
        print(f"  {j}: {goals[j]} -> {targets[j]} ({deg(targets[j] - goals[j]):+.1f} deg)")
    prev_pos, stalls = {}, {}
    moving = True
    while moving:
        moving = False
        for j in joint_list:
            delta = targets[j] - goals[j]
            if abs(delta) > STEP_COUNTS:
                goals[j] += STEP_COUNTS if delta > 0 else -STEP_COUNTS
                moving = True
            elif delta != 0:
                goals[j] += delta  # clamp the final step: overshoot would oscillate
                moving = True
        bus.sync_write("Goal_Position", goals, normalize=False)
        pos, load = sampler.cycle(phase, goals, prev_pos, moving, stalls)
        if sampler.rows % 200 == 0:  # ~ once a second
            sampler.status(phase, goals, pos, load)
        time.sleep(CYCLE_S)
    return goals


def hold(bus, goals, sampler, phase, seconds):
    """Hold the pose; return per-joint stats over the second half (steady state)."""
    print(f"  holding {seconds:.0f} s ...", flush=True)
    first, samples = {}, {j: [] for j in JOINTS}
    end = time.perf_counter() + seconds
    prev_pos = {}
    while time.perf_counter() < end:
        pos, load = sampler.cycle(phase, goals, prev_pos, False, {})
        for j in JOINTS:
            if j not in first:
                first[j] = pos[j]
            if time.perf_counter() > end - seconds / 2:  # steady-state half
                samples[j].append((pos[j], load[j]))
        if sampler.rows % 200 == 0:
            sampler.status(phase, goals, pos, load)
        time.sleep(CYCLE_S)
    stats = {}
    for j in JOINTS:
        xs, ls = zip(*samples[j])
        stats[j] = {
            "max_err_deg": max(abs(deg(x - goals[j])) for x in xs),
            "load_pct": max(abs(l) for l in ls) / 10.0,
            "drift_deg": deg(xs[-1] - xs[0]),
            "mean_load": sum(ls) / len(ls),
        }
    return stats


def print_stats(phase, stats):
    print(f"  {phase} hold results:")
    for j, s in stats.items():
        print(
            f"    {j:<13} err<= {s['max_err_deg']:5.1f} deg  load<= {s['load_pct']:5.1f} %  "
            f"drift {s['drift_deg']:+5.1f} deg"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("port", nargs="?", default=DEFAULT_PORT)
    ap.add_argument("--home-deg", type=float, default=12.0)
    ap.add_argument(
        "--home-file",
        default=None,
        metavar="JSON",
        help="recorded absolute home pose (raw counts, see local_tools/config/home_pose.json); "
        "moves lift/elbow/wrist there instead of the relative raise",
    )
    ap.add_argument("--stage1-deg", type=float, default=12.0)
    ap.add_argument("--stage2-deg", type=float, default=12.0)
    ap.add_argument("--baseline-s", type=float, default=3.0)
    ap.add_argument("--hold-s", type=float, default=8.0)
    ap.add_argument("--hand-port", default=DEFAULT_HAND_PORT)
    ap.add_argument("--hand-hold", type=float, default=2.0, help="seconds per hand open/close step")
    ap.add_argument("--no-stage2", action="store_true")
    ap.add_argument("--no-hand", action="store_true")
    args = ap.parse_args()

    csv_path = LOG_DIR / f"arm_support_test_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    bus = FeetechMotorsBus(
        port=args.port, motors=so102_motors(MotorNormMode.DEGREES, with_gripper=False), calibration=None
    )
    sampler = None
    home = goals = limits = start_pos = None
    status = 0

    def return_to_home():
        """Best effort: walk the joints that moved slowly back to the home pose."""
        if not (sampler and home and goals and limits):
            return
        moved = [j for j in RETURN_JOINTS if abs(goals[j] - home[j]) > 1]
        if not moved:
            return
        print("\nreturning to the home pose ...", flush=True)
        try:
            ramp(bus, moved, {j: home[j] for j in moved}, goals, limits, sampler, "return")
            rest(sampler, goals, 1.0, "settle")
            print("  back at the home pose", flush=True)
        except (Abort, ConnectionError, KeyboardInterrupt) as e:
            print(f"  return interrupted ({type(e).__name__}) -- dropping torque here", flush=True)

    def lower_to_rest():
        """Best effort: lower the joints gently to the start pose before the torque drops.

        A joint whose tracking error stays above CONTACT_ERR stops being stepped: it is
        resting on the table (or its position limit), and pushing further would only press
        the arm into it.
        """
        if not (sampler and start_pos and goals and limits):
            return
        joints = [j for j in RETURN_JOINTS if abs(goals[j] - start_pos[j]) > 1]
        if not joints:
            print("\nalready at the start pose -- dropping torque here", flush=True)
            return
        print("\nlowering to the start pose before cutting the torque ...", flush=True)
        try:
            resting = set()
            contact = {}
            prev_pos = {}
            for j in joints:
                print(f"  {j}: {goals[j]} -> {start_pos[j]} ({deg(start_pos[j] - goals[j]):+.1f} deg)")
            while True:
                moving = False
                send = {}
                for j in joints:
                    if j in resting or abs(goals[j] - start_pos[j]) <= 1:
                        continue
                    delta = start_pos[j] - goals[j]
                    goals[j] += max(-STEP_COUNTS, min(STEP_COUNTS, delta))  # no overshoot
                    send[j] = goals[j]
                    moving = True
                if not moving:
                    break
                bus.sync_write("Goal_Position", send, normalize=False)
                pos, _ = sampler.cycle("rest", goals, prev_pos, True, {})
                for j in list(send):
                    if abs(pos[j] - goals[j]) > CONTACT_ERR:
                        contact[j] = contact.get(j, 0) + 1
                        if contact[j] >= CONTACT_CYCLES:
                            resting.add(j)
                            goals[j] = pos[j]  # hold where it actually is, stop pushing
                            print(f"  {j}: resting on something at {pos[j]}, not pushing further", flush=True)
                    else:
                        contact[j] = 0
            rest(sampler, goals, 1.0, "rest")
            note = ", ".join(sorted(resting)) if resting else "no contact detected"
            print(f"  at the start pose ({note}) -- safe to cut the torque", flush=True)
        except (Abort, ConnectionError, KeyboardInterrupt) as e:
            print(f"  lowering interrupted ({type(e).__name__}) -- dropping torque here", flush=True)
    try:
        bus.connect()
        # If a previous run died with torque still on, the arm is being held right now: aim it at
        # where it stands and re-hold after the (unavoidably brief) reconfigure, instead of
        # letting it flop between disable and the countdown.
        was_torqued = any(bus.sync_read("Torque_Enable", normalize=False).values())
        pos = bus.sync_read("Present_Position", normalize=False)
        if was_torqued:
            bus.sync_write("Goal_Position", pos, normalize=False)
        bus.disable_torque()
        for motor in bus.motors:
            bus.write("Operating_Mode", motor, OperatingMode.POSITION.value)
        if was_torqued:
            pos = bus.sync_read("Present_Position", normalize=False)  # where it settled
            bus.sync_write("Goal_Position", pos, normalize=False)
            bus.enable_torque()
            print("torque was already on -- re-holding where the arm stands", flush=True)

        limits = {
            m: (bus.read("Min_Position_Limit", m, normalize=False), bus.read("Max_Position_Limit", m, normalize=False))
            for m in bus.motors
        }
        pos = bus.sync_read("Present_Position", normalize=False)
        print("start pose (deg): " + "  ".join(f"{j}={deg(pos[j]):+.1f}" for j in JOINTS), flush=True)
        start_pos = dict(pos)
        sampler = Sampler(bus, csv_path)
        print(f"logging to {csv_path}")

        if not was_torqued:
            print("torque ON in 3 s -- keep a hand near the arm ...", flush=True)
            for i in (3, 2, 1):
                time.sleep(1)
                print(f"  {i}", flush=True)
        goals = dict(pos)
        bus.sync_write("Goal_Position", goals, normalize=False)
        bus.enable_torque()

        # Home: move to a recorded absolute pose, or raise lift / elbow / wrist in their
        # confirmed up directions from wherever the arm stands. Every hold is measured from
        # here and the arm returns here at the end.
        if args.home_file:
            with open(args.home_file) as f:
                recorded = json.load(f)
            targets = {j: int(recorded[j]) for j in RAISE_JOINTS}
            print(f"\nhome: moving to the recorded pose in {args.home_file} ...", flush=True)
        else:
            print("\nhome: raising the arm and the hand (lift +, elbow +, wrist -) ...", flush=True)
            targets = {j: goals[j] + UP_SIGNS[j] * deg2counts(args.home_deg) for j in RAISE_JOINTS}
        goals = ramp(bus, RAISE_JOINTS, targets, goals, limits, sampler, "home")
        rest(sampler, goals, 1.0, "home")
        home = dict(goals)
        print("home pose (deg): " + "  ".join(f"{j}={deg(home[j]):+.1f}" for j in JOINTS), flush=True)

        hold(bus, goals, sampler, "baseline", args.baseline_s)

        # Stage 1: raise the elbow further up and hold.
        print(f"\nstage 1: raise elbow {args.stage1_deg:.0f} deg", flush=True)
        targets = {EXTEND_JOINT: goals[EXTEND_JOINT] + UP_SIGNS[EXTEND_JOINT] * deg2counts(args.stage1_deg)}
        goals = ramp(bus, [EXTEND_JOINT], targets, goals, limits, sampler, "raise_elbow")
        s1 = hold(bus, goals, sampler, "raise_elbow_hold", args.hold_s)
        print_stats("raise elbow", s1)

        # Stage 2: raise all three joints further up and hold.
        s2 = None
        if not args.no_stage2:
            print(f"\nstage 2: raise all {args.stage2_deg:.0f} deg", flush=True)
            targets = {j: goals[j] + UP_SIGNS[j] * deg2counts(args.stage2_deg) for j in RAISE_JOINTS}
            goals = ramp(bus, RAISE_JOINTS, targets, goals, limits, sampler, "raise_all")
            s2 = hold(bus, goals, sampler, "raise_all_hold", args.hold_s)
            print_stats("raise all", s2)

        # Stage 3: hand open/close while the arm keeps holding the raised pose.
        hand_note = ""
        if not args.no_hand:
            print("\nstage 3: hand open -> middle -> close -> middle", flush=True)
            try:
                hand = Hand(args.hand_port)
                try:
                    hand.hold_present()
                    steps = [
                        ("open", HAND_OPEN_OFF, [HAND_OPEN_SPEED] * 8),
                        ("middle", [0.0] * 8, [HAND_OPEN_SPEED] * 8),
                        ("close", HAND_CLOSE_OFF, HAND_CLOSE_SPEEDS),
                        ("middle", [0.0] * 8, [HAND_OPEN_SPEED] * 8),
                    ]
                    for name, offsets, speeds in steps:
                        goals_deg = hand.go(offsets, speeds)
                        rest(sampler, goals, args.hand_hold, f"hand_{name}")
                        errs = hand.errors_deg(goals_deg)
                        worst_i = max(range(8), key=lambda i: errs[i])
                        print(f"  {name}: max finger error {errs[worst_i]:.1f} deg (ID {worst_i + 1})", flush=True)
                        if errs[worst_i] > HAND_MAX_ERR_DEG:
                            hand_note = (
                                f"finger servo ID {worst_i + 1} did not reach its goal "
                                f"(blocked or jammed; err {errs[worst_i]:.1f} deg)"
                            )
                            print(f"  hand fault: {hand_note} -- going back to the middle, hand disabled")
                            rest(sampler, goals, 1.0, "hand_back")
                            break
                finally:
                    hand.shutdown()
            except (Abort, ConnectionError):
                raise
            except Exception as e:  # noqa: BLE001 -- the arm test must survive a hand failure
                hand_note = f"hand phase failed: {type(e).__name__}: {e}"
                print(f"  {hand_note} -- continuing with the arm only", flush=True)

        sagging = {
            j: max(s1[j]["max_err_deg"], (s2[j]["max_err_deg"] if s2 else 0.0))
            for j in RAISE_JOINTS
        }
        maxload = max(s["load_pct"] for s in list(s1.values()) + (list(s2.values()) if s2 else []))
        worst = max(sagging.values())
        if worst < 2.0 and maxload < 90:
            verdict = "PASS: the arm holds the hand with margin"
        elif worst < 2.0:
            verdict = "WEAK: it holds, but the loads are high"
        else:
            verdict = "FAIL: joints sag under the hand's weight"
        print(f"\nverdict: {verdict}")
        print(
            f"  worst sag {worst:.1f} deg, peak load {maxload:.0f} %, "
            f"voltage min {sampler.volt_min / 10:.1f} V, temp max {sampler.temp_max} C"
        )
        if hand_note:
            print(f"  hand: {hand_note}")
        status = 0 if verdict.startswith("PASS") else (1 if verdict.startswith("FAIL") else 2)
        return_to_home()
        lower_to_rest()
    except Abort as e:
        print(f"\nABORT: {e}", flush=True)
        status = 1
        return_to_home()
        lower_to_rest()
    except ConnectionError as e:
        print(f"\nABORT: the bus stopped answering: {e}", flush=True)
        status = 1
        return_to_home()
        lower_to_start()
    except Exception as e:  # noqa: BLE001 -- even on a bug, put the arm down before quitting
        print(f"\nERROR: {type(e).__name__}: {e}", flush=True)
        status = 1
        return_to_home()
        lower_to_start()
    except KeyboardInterrupt:
        print("\ninterrupted -- dropping torque now", flush=True)
        return 130
    finally:
        try:
            bus.disable_torque()
            print("torque OFF -- the arm is limp, support it before letting go", flush=True)
            bus.disconnect()
        except Exception:
            pass
        if sampler:
            sampler.close()
    return status


if __name__ == "__main__":
    sys.exit(main())
