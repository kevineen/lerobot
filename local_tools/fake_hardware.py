#!/usr/bin/env python
"""Simulated SO-102 arm bus, AmazingHand and cameras for `tweezer_trial.py` -- no hardware, no serial port.

`--dry-run` and the unit tests run the real trial code against these stand-ins:

    FakeArmBus      the calls the local tools make on FeetechMotorsBus (raw counts, normalize=False)
    fake_hand()     the real `Hand` class bound to a fake rustypot controller, so its unit handling is the real one
    FakeCameras     synthetic frames, the same calls as `tweezer_record.Cameras`
    FakeClock       a stand-in for the `time` module: the servo modules' sleeps and timers run on a virtual clock

The arm moves its present positions toward the goals at a fixed speed. Faults are scripted by hand:
`blocked_below` (a joint rests on something), `stall` (a joint stops tracking), `sag` (a joint sits off its
goal while holding), and the hand controller's `push_fn` (the table pushes the fingers off their goal).

Joint limits are the follower ranges recorded on 2026-12-11 (logs/follower_ranges_20261211_233309.json).
wrist_roll was not in that record and is never commanded anyway.
"""

from __future__ import annotations

import contextlib
import math
import time

import cv2
import numpy as np

import arm_support_test
import finger_cycle_test
from arm_support_test import COUNTS_PER_DEG, HAND_MIDDLE, Hand

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
LIMITS = {
    "shoulder_pan": (93, 4092),
    "shoulder_lift": (339, 2843),
    "elbow_flex": (1199, 3785),
    "wrist_flex": (725, 3131),
    "wrist_roll": (0, 4095),
}
#: Where the simulated arm stands at the start: lift low (at rest), the rest as the recorded home pose.
REST_POSE = {
    "shoulder_pan": 2086,
    "shoulder_lift": 1000,
    "elbow_flex": 1321,
    "wrist_flex": 785,
    "wrist_roll": 2204,
}
FRAME_SIZE = (640, 480)  # (width, height), the size the real cameras are opened at


class RealClock:
    """Reads the real clock; the fake hardware then moves in real time."""

    @property
    def now(self) -> float:
        return time.perf_counter()


class FakeClock:
    """A stand-in for the `time` module. `sleep` only advances the clock, so a trial takes no wall time."""

    def __init__(self, epoch: float = 1_767_225_600.0) -> None:  # 2026-01-01 00:00:00 UTC
        self.now = 0.0
        self.epoch = epoch

    def perf_counter(self) -> float:
        return self.now

    def monotonic(self) -> float:
        return self.now

    def time(self) -> float:
        return self.epoch + self.now

    def sleep(self, seconds: float) -> None:
        self.now += max(0.0, seconds)

    def __getattr__(self, name):
        return getattr(time, name)  # strftime and friends: the real ones

    @contextlib.contextmanager
    def patched(self, *modules):
        """Hand the clock to modules that did `import time` and call time.sleep / time.perf_counter."""
        previous = [module.time for module in modules]
        for module in modules:
            module.time = self
        try:
            yield self
        finally:
            for module, real in zip(modules, previous, strict=True):
                module.time = real


class FakeArmBus:
    """Answers the FeetechMotorsBus calls the local tools make. Everything is raw counts."""

    def __init__(self, clock, start=None, limits=None, *, speed_deg_s: float = 200.0, torque_at_start: bool = False):
        self.clock = clock
        self.motors = list(ARM_JOINTS)  # iterating the real bus yields the motor names too
        self.limits = dict(limits or LIMITS)
        self.speed_deg_s = speed_deg_s
        self.pos = {j: int(v) for j, v in (start or REST_POSE).items()}
        self.goal = dict(self.pos)
        self.torque = {j: bool(torque_at_start) for j in self.motors}
        self.loads = {j: 0 for j in self.motors}
        self.voltage = 118  # 11.8 V, in the servo's 0.1 V steps
        self.temperature = 33
        #: Faults, set by a test: counts a joint cannot go below, joints that stopped tracking,
        #: and how far a joint sits off its goal while holding.
        self.blocked_below = {}
        self.stall = set()
        self.sag = {}
        self.writes = []  # (register, {joint: value}) in order
        self.connected = False
        self._t = clock.now

    def connect(self):
        self.connected = True

    def disconnect(self):
        self.connected = False

    def _advance(self):
        now = self.clock.now
        step = self.speed_deg_s * COUNTS_PER_DEG * max(0.0, now - self._t)
        self._t = now
        for j in self.motors:
            if not (self.connected and self.torque[j]) or j in self.stall:
                continue
            self.pos[j] += max(-step, min(step, self.goal[j] - self.pos[j]))
            if j in self.sag:
                self.pos[j] = self.goal[j] + self.sag[j]
            if j in self.blocked_below:
                self.pos[j] = max(self.pos[j], self.blocked_below[j])

    @staticmethod
    def _names(motors):
        if motors is None:
            return None
        return [motors] if isinstance(motors, str) else list(motors)

    def _value(self, data_name, joint):
        if data_name == "Torque_Enable":
            return int(self.torque[joint])
        if data_name == "Present_Position":
            return int(round(self.pos[joint]))
        if data_name == "Present_Load":
            return self.loads[joint]
        if data_name == "Present_Voltage":
            return self.voltage
        if data_name == "Present_Temperature":
            return self.temperature
        if data_name == "Min_Position_Limit":
            return self.limits[joint][0]
        if data_name == "Max_Position_Limit":
            return self.limits[joint][1]
        raise KeyError(data_name)

    def sync_read(self, data_name, motors=None, normalize=False, num_retry=0):
        self._advance()
        names = self._names(motors) or self.motors
        return {j: self._value(data_name, j) for j in names}

    def sync_write(self, data_name, values, normalize=False):
        self._advance()
        self.writes.append((data_name, dict(values)))
        for joint, value in values.items():
            if data_name == "Goal_Position":
                self.goal[joint] = value
            elif data_name == "Torque_Enable":
                self.torque[joint] = bool(value)

    def read(self, data_name, motor, normalize=False):
        return self.sync_read(data_name, motor)[motor]

    def write(self, data_name, motor, value, normalize=False):
        self.writes.append((data_name, {motor: value}))
        if data_name == "Torque_Enable":
            self.torque[motor] = bool(value)

    def enable_torque(self):
        self.sync_write("Torque_Enable", {j: 1 for j in self.motors})

    def disable_torque(self):
        self.sync_write("Torque_Enable", {j: 0 for j in self.motors})


class FakeHandController:
    """Answers the rustypot calls `Hand` makes. Positions are radians, as rustypot hands them out."""

    def __init__(self, clock, middle_deg, *, speed_deg_s: float = 120.0) -> None:
        self.clock = clock
        self.present = [math.radians(v) for v in middle_deg]
        self.goal = list(self.present)
        self.speed = [0.0] * 8  # deg/s
        self.torque = [False] * 8
        #: -> how far the table pushes the fingers off their goal [deg] (0 = free). Set by a test.
        self.push_fn = None
        self.writes = []  # (register, [ids], [values]) in order
        self.closed = False
        self._t = clock.now

    def _advance(self):
        now = self.clock.now
        dt = max(0.0, now - self._t)
        self._t = now
        push = math.radians(self.push_fn()) if self.push_fn else 0.0
        for i in range(8):
            if not self.torque[i]:
                continue
            step = math.radians(self.speed[i]) * dt
            self.present[i] += max(-step, min(step, self.goal[i] - self.present[i]))
            if push:
                self.present[i] = self.goal[i] + push

    def sync_read_present_position(self, ids):
        self._advance()
        return [self.present[i - 1] for i in ids]

    def sync_write_goal_position(self, ids, values):
        self._advance()
        self.writes.append(("goal_position", list(ids), list(values)))
        for i, v in zip(ids, values, strict=True):
            self.goal[i - 1] = v

    def sync_write_goal_speed(self, ids, values):
        self.writes.append(("goal_speed", list(ids), list(values)))
        for i, v in zip(ids, values, strict=True):
            self.speed[i - 1] = v

    def sync_write_torque_enable(self, ids, flags):
        self.writes.append(("torque_enable", list(ids), list(flags)))
        for i, f in zip(ids, flags, strict=True):
            self.torque[i - 1] = bool(f)

    def sync_read_present_load(self, ids):
        return [0] * len(ids)

    def close(self):
        self.closed = True


def fake_hand(clock, *, speed_deg_s: float = 120.0) -> Hand:
    """The real `Hand`, minus its __init__ (that opens the serial port), on a fake controller."""
    hand = Hand.__new__(Hand)
    hand.c = FakeHandController(clock, HAND_MIDDLE, speed_deg_s=speed_deg_s)
    hand.torque_on = False
    return hand


class FakeCameras:
    """Synthetic frames and the same calls as `tweezer_record.Cameras`. Each snapshot is one video frame."""

    def __init__(self) -> None:
        self.video = None
        self.frames = 0
        self.is_open = False
        self.trials = 0  # start_trial calls

    def open(self):
        self.is_open = True

    def start(self):  # the real cameras read in a thread; here a snapshot is a frame
        pass

    def start_trial(self, path, fps) -> bool:
        self.trials += 1
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, FRAME_SIZE)
        self.video = writer if writer.isOpened() else None
        return self.video is not None

    def snapshot(self, label: str = "") -> dict:
        self.frames += 1
        frames = {name: _frame(name, label, self.frames) for name in ("front", "wrist")}
        if self.video is not None:
            self.video.write(frames["front"])
        return frames

    def stop_trial(self):
        if self.video is not None:
            self.video.release()
        self.video = None

    def close(self):
        self.stop_trial()
        self.is_open = False


def _frame(name: str, label: str, n: int):
    img = np.zeros((FRAME_SIZE[1], FRAME_SIZE[0], 3), dtype=np.uint8)
    img[:] = (60, 40, 20) if name == "front" else (20, 40, 60)
    cv2.putText(img, f"SIM {name}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
    cv2.putText(img, f"{label}  #{n}", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 255), 2)
    return img


def make_runner(
    params,
    out_dir,
    *,
    home_file=None,
    video=True,
    realtime=False,
    touch_at=None,
    torque_at_start=False,
    **runner_kwargs,
):
    """A TrialRunner on simulated hardware: for `tweezer_trial.py --dry-run`, robot_node's dry run and the tests.

    With `touch_at`, the table is where shoulder_lift counts fall below that value: the fingers are pushed
    off their goal, which is what stops a descent on the real arm. With `torque_at_start`, the arm is found
    with the torque on, as after a killed run.
    """
    import tweezer_trial  # imported here: tweezer_trial imports this module for its dry run

    clock = RealClock() if realtime else FakeClock()
    arm = FakeArmBus(clock, torque_at_start=torque_at_start)
    hand = fake_hand(clock)
    if touch_at is not None:
        hand.c.push_fn = lambda: max(0.0, (touch_at - arm.pos["shoulder_lift"]) / COUNTS_PER_DEG)
    return tweezer_trial.TrialRunner(
        params,
        make_bus=lambda: arm,
        make_hand=lambda: hand,
        cameras=FakeCameras(),
        out_dir=out_dir,
        log_dir=out_dir,
        dry_run=True,
        home_file=home_file or tweezer_trial.DEFAULT_HOME_FILE,
        video=video,
        clock=lambda: clock.patched(arm_support_test, finger_cycle_test, tweezer_trial),
        **runner_kwargs,
    )
