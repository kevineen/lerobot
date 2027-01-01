#!/usr/bin/env python
"""Browser maintenance console for the SO-102 + AmazingHand rig.

Camera preview (MJPEG), manual joint/finger jogging with sliders, and per-joint
soft range limits — the things the hand-tracking teleop (:8790) does not do.
The teleop path is untouched; this is a separate server on :8791.

Dry run first (no hardware, torque is simulated):

    .venv/bin/python local_tools/robot_console/server.py

Real robot — torque stays OFF at connect and is enabled only by the browser
button (with an anti-jump hold). Never run it while Web Remote (:8765), LeLab
(:8000) or the hand teleop (:8790) hold the serial ports:

    .venv/bin/python local_tools/robot_console/server.py --robot so102_amazing_hand \
      --arm-port /dev/serial/by-id/usb-1a86_USB_Single_Serial_5B91028541-if00 \
      --hand-port /dev/serial/by-id/usb-1a86_USB_Single_Serial_5B90149675-if00

Safety rules learned from F-20261230-01 (an arm that hit the table twice):
  * Torque ON is refused while a joint rests outside its calibrated range — place the arm inside
    by hand (the home pose) first. The servos' handling of goals outside shrunk EEPROM limits was
    never verified, and a three-joint return from a limp pose is not a controlled motion.
    `--allow-outside-range` lifts the refusal (unverified path, slow raw return).
  * One corrupted status packet is common on this bus under load and the servos hold their last
    goal while nothing new arrives, so a failed tick is retried for a while instead of cutting
    the torque at the first error (which drops a raised arm).
  * Every tick while the torque is on is logged (local_tools/logs/console_ticks_*.csv), so an
    incident can be reconstructed from what was actually commanded and read.

Safety rules learned from F-20261230-02 (at torque ON the arm rushed into the floor):
  * Speed is a ramp: every tick the goal moves at most `speed` (default 0.5 normalized units,
    ≈16°/s on the shoulder at 30 Hz) toward what was asked, and never leads the present pose by
    more than `LEAD` (4 units ≈ 50 counts). The fork's `max_relative_target` is not a speed
    limit — it caps how far the goal may lead, and a servo with a goal ahead of it accelerates
    to full speed (185–350°/s measured, then over the vertical).
  * After a bus outage nothing moves again by itself: the goals are dropped when the sends have
    failed for `SEND_OUTAGE_TICKS` ticks, and a recovered bus is reported, not resumed.
  * A failed send never cuts the torque (the servos hold their last goal; going limp drops the
    arm where it is — 2026-12-30 23:58 UTC): after `SEND_FAIL_GRACE_TICKS` the console asks for
    a hand under the arm before the user switches the torque off. Heat and a collapsed supply
    are the only automatic cuts.

Servo behaviour learned on 2026-12-30 (10:47–12:32 UTC), see ConsoleState.LEAD:
  * A loaded Feetech servo needs a goal about 50 counts ahead before it moves at all; with 25 it
    sits still (the elbow lifting the hand, the shoulder pushing over the vertical).
  * A `Goal_Velocity` cap (`--servo-speed-cap`) also caps the torque: with the cap the elbow could
    not lift the hand at all and only moved when gravity helped. The ramp bounds the speed on its
    own, so the cap is off by default.
  * A goal that is rewritten to the present every tick gives a joint no stiffness: the hand swung
    on the wrist roll axis for minutes (+-5 counts at 1.5 Hz). Goals stay where they are.
"""

import argparse
import asyncio
import contextlib
import json
import logging
import sys
import threading
import time
from pathlib import Path

import cv2
from aiohttp import web

HERE = Path(__file__).resolve().parent
WEB_DIR = HERE / "web"
LOG_DIR = HERE.parent / "logs"

# The sink and the joint/finger names live in the hand_teleop package (flat
# modules, imported by directory like its own tests do).
HAND_TELEOP_DIR = HERE.parent / "hand_teleop"
sys.path.insert(0, str(HAND_TELEOP_DIR))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))  # local_tools: floor_guard

import robot_io as hand_teleop_robot_io  # noqa: E402  (after sys.path setup)
from floor_guard import FloorGuard, load_floor_guard  # noqa: E402
from limits import Limits, LimitsError  # noqa: E402
from mapping import ARM_JOINTS, FINGERS  # noqa: E402

logger = logging.getLogger(__name__)
REAL_ROBOT = "so102_amazing_hand"

# The recorded home pose (raw servo counts), shared with arm_support_test.py & co.
HOME_POSE_PATH = HERE.parent / "config" / "home_pose.json"
#: the folded pose the arm returns to before the torque goes off: lying on the table, nothing falls
PARK_POSE_PATH = HERE.parent / "config" / "park_pose.json"


def _load_pose(path: Path):
    """A stored pose as {joint: raw counts}, or None when nothing is stored (or a joint is missing)."""
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    values = {joint: data[joint] for joint in ARM_JOINTS if joint in data}
    return values if len(values) == len(ARM_JOINTS) else None


def _save_pose(path: Path, raw_counts: dict, homing_offsets: dict | None, comment: str, source: str) -> None:
    """Record the present pose (atomic write). A new home invalidates a ruler measurement recorded for
    the old one, so the file starts fresh; the servos' homing offsets go in when known —
    floor_limits.py checks that the pose was recorded in the calibration's frame."""
    data = {
        "comment": comment,
        "source": source,
        "recorded": time.strftime("%Y-%m-%dT%H:%M:%S"),
        **{joint: int(raw_counts[joint]) for joint in ARM_JOINTS},
    }
    if homing_offsets:
        data["homing_offsets"] = {joint: int(homing_offsets[joint]) for joint in ARM_JOINTS if joint in homing_offsets}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def load_home_pose():
    """The stored home pose as {joint: raw counts}, or None when nothing is stored yet."""
    return _load_pose(HOME_POSE_PATH)


def save_home_pose(raw_counts: dict, homing_offsets: dict | None = None) -> None:
    _save_pose(
        HOME_POSE_PATH,
        raw_counts,
        homing_offsets,
        "Home pose for the robot console (raw counts in the servos' homed frame). "
        "Saved from the browser console; re-save after recalibration.",
        "local_tools/robot_console (ホームに保存)",
    )


def load_park_pose():
    """The stored park (folded) pose as {joint: raw counts}, or None when nothing is stored yet."""
    return _load_pose(PARK_POSE_PATH)


def save_park_pose(raw_counts: dict, homing_offsets: dict | None = None) -> None:
    _save_pose(
        PARK_POSE_PATH,
        raw_counts,
        homing_offsets,
        "Park pose for the robot console (raw counts in the servos' homed frame): the folded pose the "
        "arm returns to before the torque goes off. Re-save after recalibration.",
        "local_tools/robot_console (折りたたみ位置に保存)",
    )


def _torque_stays_off(bus):
    """A stand-in for the fork bus's `torque_disabled()` context manager that does not re-enable
    the torque on exit (the fork's version always does)."""

    @contextlib.contextmanager
    def _manager(motors=None):
        bus.disable_torque(motors)
        try:
            yield
        finally:
            bus.disable_torque(motors)

    return _manager


class TorqueRefused(RuntimeError):
    """Torque ON was refused on purpose (a joint outside its calibrated range): nothing was
    enabled, and the caller must not retry."""


class _QuietHand:
    """The fork's hand controller with one difference while connect() runs: `sync_write_torque_enable`
    drops every 'enable', so starting the console leaves the hand limp (the fork enables and opens
    it there). Everything else goes through to the real controller — a pybind object whose
    attributes are read-only, hence a wrapper instead of a patched method."""

    def __init__(self, hand):
        self._hand = hand

    def sync_write_torque_enable(self, ids, flags):
        if any(bool(flag) for flag in flags):
            return  # enabling is the console's torque_on(), not connect()'s
        self._hand.sync_write_torque_enable(ids, flags)

    def __getattr__(self, name):
        return getattr(self._hand, name)


class _ReleasedHand:
    """Stands in for the hand controller once `--release-hand` has given the bus away.

    Every access raises, so no code path can reach the port the other tool now owns. The
    stub goes in BEFORE the real controller is closed, so a control tick in between fails
    fast (the tick holds the goals, never cutting the torque) instead of interleaving
    packets on a port that is being closed.
    """

    def sync_write_torque_enable(self, ids, flags):
        raise RuntimeError("ハンドのバスは解放中です (--release-hand): 記録ツールが所有しています")

    def __getattr__(self, name):
        def _refuse(*args, **kwargs):
            raise RuntimeError(f"ハンドのバスは解放中です (--release-hand): {name} は呼べません")

        return _refuse


class ConsoleSink(hand_teleop_robot_io.ForkSink):
    """The teleop ForkSink + torque control, a bus lock and raw position reads.

    The lock serializes every bus access (30 Hz sends from the control thread vs
    reads for the /api/state poll and the limit capture), the same recovery
    problem `_with_bus_recovery` already handles for interrupted packets.
    """

    HAND_IDS = tuple(range(1, 9))
    #: below this the lab's own jog tool refuses to move (arm_load_log.py GUARD);
    #: a supply that sags under the torque-on current spike is the classic cause
    #: of a bus that goes silent right after enabling torque
    VOLT_MIN_V = 10.5
    #: Feetech STS memory table: Present_Current is 6.932 mA per LSB (signed)
    CURRENT_UNIT_A = 0.006932
    #: a joint resting up to this many raw counts (≈4°) beyond its calibration range is brought to the
    #: range edge at torque ON instead of refusing: the limp arm lies on its mechanical stops and
    #: the hand hangs ~35 counts below wrist_flex's recorded range (10:5x UTC) — every torque ON
    #: from the rest pose would otherwise need a hand holding the wrist. Further out: refused
    NEAR_TOLERANCE = 50
    #: raw counts per tick a held joint is paced back toward the calibrated range — a plain
    #: normalized write would order the full gap at once, at full servo speed. 6 counts at 30 Hz is
    #: about 16 deg/s: the servos take maximum acceleration (the fork sets Acceleration 254), so a
    #: larger step whips a loaded arm (F-20261230-01 had 30)
    APPROACH_STEP = 6
    #: torque ON while a joint rests outside its calibrated range: refused unless set
    allow_outside_range = False
    #: raw Goal_Velocity (Feetech register 46) written to the arm servos while the torque is on;
    #: None = untouched (the servos' default 0 = full speed), an int for all joints or a dict per
    #: joint. Off by default: the ramp already bounds the speed, and with the cap a loaded servo
    #: could not lift at all (12:32 UTC: the elbow followed its goal downhill only, and sat 25
    #: counts below it whenever the goal asked it to rise). Verified by a read-back, set back to 0
    #: at torque OFF so other tools do not inherit it. "auto" is resolved by ConsoleState from the
    #: speed selector.
    servo_speed_cap = None
    #: Position P gain override while the torque is on: None = untouched (whatever the last
    #: calibration left — the fork writes P=16, half the servo default, "to avoid shakiness" with
    #: the stock gripper), an int for all joints or a dict per joint. Under the AmazingHand the
    #: elbow with P=16 held 26 counts behind its goal and stalled lifting (2026-12-30 12:27 and
    #: 18:18 UTC; snapshot 18:34: P 16 / I 0 / D 32 on all five). RAM register, so a power cycle is
    #: back to the default anyway. Written before the hold at torque ON and confirmed by a read-back,
    #: restored at torque OFF.
    servo_p_gain = None
    #: Goal_Velocity unit, steps/s per LSB. Measured 2026-12-30 11:11 UTC: a cap of 4 moved the
    #: lift, the wrist and the roll at 2 counts/tick = 60 steps/s (console_ticks_20261230_111144)
    SERVO_SPEED_UNIT = 15

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.bus_lock = threading.RLock()
        #: The hand's port has its own lock: it is a second serial port with a 0.5 s timeout
        #: (so102_amazing_hand.py) and the control thread only needs it for finger goals. Until
        #: 2027-01-01 the diagnostics read it while holding `bus_lock`: every lost hand answer then
        #: stalled the control thread 0.5 s (console_ticks_20270101_060318.csv: 1.0 and 1.5 s gaps for
        #: 83 % of that session — the "カクカク" — and the page gave up waiting: "signal is aborted
        #: without reason"). Lock order where both are needed: `bus_lock` first, then this one.
        self.hand_lock = threading.RLock()
        #: time.monotonic() until which the diagnostics do not touch the hand port (after a failed answer)
        self._hand_read_pause = 0.0
        #: joints resting outside their calibration range when torque was enabled: they are
        #: held at the raw anti-jump goal and only moved again through the paced raw approach
        self.hold_joints = set()
        self._p_gain_backup = {}  # P gain as it was before servo_p_gain was written (restored at torque OFF)
        self.hand_released = False  # --release-hand: the hand bus belongs to another tool now

    def release_hand(self) -> None:
        """Close the hand controller's port and stub it out (--release-hand).

        For a hand-only recording session (T-01): the arm keeps ticking under the console's
        guards, while `hand_load_log.py` owns the hand's serial port. Torque paths skip the
        hand from here on; the fingers' torque is the recording tool's business."""
        if self.robot is None:
            raise RuntimeError("ロボット未接続です")
        if self.hand_released:
            raise RuntimeError("ハンドのバスはすでに解放済みです (--release-hand)")
        hand, self.robot.hand = self.robot.hand, _ReleasedHand()  # stub first: ticks fail fast, not on a closing port
        try:
            hand.close()
        except Exception:  # noqa: BLE001
            logger.warning("closing the hand controller failed", exc_info=True)
        self.hand_released = True
        self.robot._hand_torque_enabled = False
        logger.info("hand bus released (--release-hand): the console no longer reads or drives the hand")

    def connect(self) -> None:
        """Connect like the teleop sink, but with the torque staying off.

        The fork's connect() ends with torque on: the bus's `torque_disabled()` re-enables it
        when configure() is done, and the hand is enabled and opened. Merely starting the
        console must not energise an arm that rests outside its servo limits (F-20261230-01),
        so both are held back here; torque_on() enables them on request."""
        self.robot = None
        robot = self.make_robot()
        bus = robot.bus
        bus.torque_disabled = lambda motors=None: _torque_stays_off(bus)(motors)
        robot.hand = _QuietHand(robot.hand)
        try:
            robot.connect()
        finally:
            robot.hand = robot.hand._hand  # the real controller again ...
            vars(bus).pop("torque_disabled", None)  # ... and the fork's own torque manager
        self.robot = robot
        robot._hand_torque_enabled = False  # nothing was enabled
        self.hold_joints = set()

    def torque_off(self):
        """Torque OFF on both buses: the arm goes limp, the hand goes limp.

        One interrupted packet leaves the bus silent ("There is no status
        packet!"), so a failed write is retried once after `release_bus_port`
        — the same recovery as the send path (`ForkSink._with_bus_recovery`).
        Then Torque_Enable is read back: a silent failure that leaves torque ON
        must not pass as an OFF.
        """
        if self.robot is None:
            return

        def _disable():
            if self.servo_speed_cap is not None:
                try:
                    self.robot.bus.sync_write("Goal_Velocity", dict.fromkeys(ARM_JOINTS, 0), normalize=False)
                except Exception:  # noqa: BLE001
                    logger.warning("could not clear Goal_Velocity; it stays until the servos lose power", exc_info=True)
            if self._p_gain_backup:
                try:
                    self.robot.bus.sync_write("P_Coefficient", self._p_gain_backup, normalize=False)
                except Exception:  # noqa: BLE001
                    logger.warning("could not restore the P gain; it stays until the servos lose power", exc_info=True)
                self._p_gain_backup = {}
            self.robot.bus.disable_torque(num_retry=2)
            if not self.hand_released:
                ids = list(self.HAND_IDS)
                with self.hand_lock:
                    self.robot.hand.sync_write_torque_enable(ids, self.robot._hand_torque_flags(False))
            self.robot._hand_torque_enabled = False
            self.hold_joints = set()

        try:
            with self.bus_lock:
                _disable()
        except Exception:  # noqa: BLE001
            hand_teleop_robot_io.release_bus_port(self.robot.bus)
            logger.warning("torque off interrupted once; released the bus port and retrying", exc_info=True)
            with self.bus_lock:
                _disable()
        self._verify_torque_off()

    def _verify_torque_off(self):
        """Read torque flags back; raise when any servo is still energized."""
        with self.bus_lock:
            arm_flags = self.robot.bus.sync_read("Torque_Enable", normalize=False)
            hand_leftover = []
            if not self.hand_released:
                ids = list(self.HAND_IDS)
                with self.hand_lock:
                    hand_flags = self.robot.hand.sync_read_torque_enable(ids)
                if isinstance(hand_flags, dict):
                    hand_leftover = [i for i, v in hand_flags.items() if int(v) != 0]
                else:
                    hand_leftover = [i for i, v in zip(ids, hand_flags) if int(v) != 0]
        arm_leftover = {name: int(v) for name, v in arm_flags.items() if int(v) != 0}
        if arm_leftover or hand_leftover:
            raise RuntimeError(f"トルクが残っているサーボがあります arm={arm_leftover} hand={hand_leftover}")

    def _read_voltage(self):
        """Per-servo supply voltage in volts (register is 0.1 V per LSB)."""
        raw = self.robot.bus.sync_read("Present_Voltage", normalize=False)
        return {name: round(v * 0.1, 1) for name, v in raw.items()}

    def _check_voltage(self):
        volts = self._read_voltage()
        logger.info("arm servo voltages: %s", volts)
        low = {name: v for name, v in volts.items() if v < self.VOLT_MIN_V}
        if low:
            raise RuntimeError(
                f"サーボ電圧が {self.VOLT_MIN_V}V 未満です（電源容量・配線を確認）: {low}"
            )

    def torque_on(self):
        """Enable torque while holding the present pose so nothing jumps.

        Same anti-jump hold as `arm_load_log.py` (goal = present before enabling)
        and the lab's AmazingHand controller; the fork's own configure() already
        wrote goal = present, but the hand was left open — we re-hold it here.
        Refuses when the bus is dead or the supply is sagging, and verifies both
        the goal hold and the enable readback so a silent failure (a dropped
        hold write would send the arm to its stale RAM goal) cannot pass. The
        failed write is retried once after `release_bus_port`, like torque_off().

        Joints resting outside their calibrated range make it refuse (`TorqueRefused`) unless
        `allow_outside_range` is set; then they are held and paced back in raw counts.
        """
        if self.robot is None:
            raise RuntimeError("robot not connected")

        def _enable():
            self._check_voltage()
            self._apply_p_gain()
            present = self.robot.bus.sync_read("Present_Position", normalize=False)
            # Joints resting outside their calibration range (gravity parks them on the
            # mechanical stops) cannot be commanded in normalized space: the normalized read
            # clamps to +-100 and the first goal write would jump them to the range edge at
            # full servo speed. Hold them at the raw anti-jump goal instead; send_arm paces
            # them back in raw counts once a target is given.
            calibration = self.robot.bus.calibration
            outside = {
                name: (int(raw), int(calibration[name].range_min), int(calibration[name].range_max))
                for name, raw in present.items()
                if name in calibration
                and not (calibration[name].range_min <= int(raw) <= calibration[name].range_max)
            }
            far = {name: info for name, info in outside.items() if self._beyond(info) > self.NEAR_TOLERANCE}
            if far and not self.allow_outside_range:
                listed = ", ".join(f"{name} {raw} (範囲 {lo}–{hi})" for name, (raw, lo, hi) in sorted(far.items()))
                raise TorqueRefused(
                    f"キャリブレーション範囲の外に置かれた関節があります: {listed}。"
                    "手で範囲の内側（できればホーム姿勢）に置いてからトルク ON してください"
                )
            # a joint just beyond its range gets the range edge as its goal (a few counts, up and
            # away from the table for the hanging hand); one parked far out (allowed only with
            # --allow-outside-range) keeps its raw anti-jump goal and is paced back by send_arm
            hold = dict(present)
            for name, (raw, lo, hi) in outside.items():
                if name not in far:
                    hold[name] = min(max(raw, lo), hi)
            # A hold write that silently fails leaves the stale RAM goal in place
            # (raw 0 after a power cycle): verify with a read-back and one retry,
            # like the fork's own configure() does before enabling torque.
            goals = {}
            for _attempt in (1, 2):
                self.robot.bus.sync_write("Goal_Position", hold, normalize=False)
                goals = self.robot.bus.sync_read("Goal_Position", normalize=False)
                if all(name in goals and int(goals[name]) == int(value) for name, value in hold.items()):
                    break
            else:
                unmoved = [
                    name for name, value in hold.items() if name not in goals or int(goals[name]) != int(value)
                ]
                raise RuntimeError(f"トルク有効化前の位置保持が確認できません（goal ≠ present）: {unmoved}")
            self.robot.bus.enable_torque(num_retry=2)
            flags = self.robot.bus.sync_read("Torque_Enable", normalize=False)
            still_off = [name for name, v in flags.items() if int(v) == 0]
            if still_off:
                raise RuntimeError(f"トルクが有効化されていない関節があります: {still_off}")
            self.hold_joints = set(far)
            if self.hold_joints:
                logger.warning("holding joints outside the calibrated range: %s", sorted(self.hold_joints))
            if not self.hand_released:
                ids = list(self.HAND_IDS)
                with self.hand_lock:
                    hand_present = self.robot.hand.sync_read_present_position(ids)
                    self.robot.hand.sync_write_goal_speed(ids, [self.robot.MaxSpeed] * 8)
                    self.robot.hand.sync_write_goal_position(ids, hand_present)
                    self.robot.hand.sync_write_torque_enable(ids, self.robot._hand_torque_flags(True))
                self.robot._hand_torque_enabled = True
            if self.servo_speed_cap is not None:
                try:
                    self._write_goal_velocity(self.servo_speed_cap)
                except Exception:  # noqa: BLE001
                    # the torque is already on: nothing stays energised without the speed limit
                    logger.error("speed cap did not take; disabling the torque again", exc_info=True)
                    self.robot.bus.disable_torque(num_retry=2)
                    if not self.hand_released:
                        ids = list(self.HAND_IDS)
                        with self.hand_lock:
                            self.robot.hand.sync_write_torque_enable(ids, self.robot._hand_torque_flags(False))
                        self.robot._hand_torque_enabled = False
                    raise

        try:
            with self.bus_lock:
                _enable()
        except TorqueRefused:
            raise
        except Exception:  # noqa: BLE001
            hand_teleop_robot_io.release_bus_port(self.robot.bus)
            logger.warning("torque on interrupted once; released the bus port and retrying", exc_info=True)
            with self.bus_lock:
                _enable()

    @staticmethod
    def _beyond(info) -> int:
        """How far a (raw, range_min, range_max) rest lies beyond its range, in raw counts."""
        raw, lo, hi = info
        return lo - raw if raw < lo else raw - hi

    def set_servo_p_gain(self, value) -> None:
        """Change the P gain override (POST /api/servo): at once while the torque is on, otherwise at
        the next torque ON. Joints that were already overridden keep their original value in the
        backup, so torque OFF still restores what the servos had before the console touched them."""
        self.servo_p_gain = value
        if value is not None and self.robot is not None and self.robot._hand_torque_enabled:
            self._apply_p_gain()

    def _apply_p_gain(self):
        """Write the P gain override (ConsoleSink.servo_p_gain) and remember what it replaces, so
        torque_off can put it back."""
        if self.servo_p_gain is None:
            return
        if isinstance(self.servo_p_gain, dict):  # only the listed joints, the rest keep theirs
            wanted = {name: int(value) for name, value in self.servo_p_gain.items()}
        else:
            wanted = dict.fromkeys(ARM_JOINTS, int(self.servo_p_gain))
        before = self.robot.bus.sync_read("P_Coefficient", normalize=False)
        for name in wanted:
            if name in before and name not in self._p_gain_backup:  # first override of this joint since torque ON
                self._p_gain_backup[name] = int(before[name])
        self.robot.bus.sync_write("P_Coefficient", wanted, normalize=False)
        read = self.robot.bus.sync_read("P_Coefficient", normalize=False)
        wrong = {name: (value, read.get(name)) for name, value in wanted.items() if read.get(name) != value}
        if wrong:
            raise RuntimeError(f"サーボの P ゲインが書き込めていません: {wrong}")

    def _write_goal_velocity(self, value):
        """Goal_Velocity on every arm servo, confirmed by a read-back (a servo that kept 0 would
        run at full speed toward whatever goal it gets)."""
        goal = {name: int(value[name] if isinstance(value, dict) else value) for name in ARM_JOINTS}
        self.robot.bus.sync_write("Goal_Velocity", goal, normalize=False)
        read = self.robot.bus.sync_read("Goal_Velocity", normalize=False)
        wrong = {name: (wanted, read.get(name)) for name, wanted in goal.items() if read.get(name) != wanted}
        if wrong:
            raise RuntimeError(f"サーボ速度制限 (Goal_Velocity) が書き込めていません: {wrong}")

    def set_servo_speed_cap(self, value) -> None:
        """Change the speed limit; takes effect at once while the torque is on, otherwise at the
        next torque ON."""
        self.servo_speed_cap = value
        if value is not None and self.robot is not None and self.robot._hand_torque_enabled:
            self._write_goal_velocity(value)

    def current_temperature(self):
        """Per-servo temperature in degC (register 63, 1 degC per LSB)."""
        with self.bus_lock:
            raw = self.robot.bus.sync_read("Present_Temperature", normalize=False)
        return {name: int(v) for name, v in raw.items()}

    #: what the arm's position loop actually runs with, reported by GET /api/servo. The fork writes
    #: P=16 / D=32 (half the servo's default P) only while calibrating — RAM, gone after a power
    #: cycle — and a stale Goal_Velocity cap or a torque limit would make a loaded joint unable to
    #: lift (18:18 UTC: the elbow sat 50 counts behind its goal and did not move). Registers a servo
    #: model does not have are left out.
    SERVO_SETTINGS = (
        "P_Coefficient",
        "I_Coefficient",
        "D_Coefficient",
        "Goal_Velocity",
        "Acceleration",
        "Max_Torque_Limit",
        "Torque_Limit",
        "Protection_Current",
        "Overload_Torque",
        "Min_Position_Limit",
        "Max_Position_Limit",
        "Present_Load",
        "Present_Current",
    )

    def read_arm_settings(self, names=SERVO_SETTINGS) -> dict:
        """{joint: {register: raw value}} of the arm servos."""
        out = {joint: {} for joint in ARM_JOINTS}
        with self.bus_lock:
            for name in names:
                try:
                    raw = self.robot.bus.sync_read(name, normalize=False)
                except Exception:  # noqa: BLE001  (not a register of this servo model)
                    continue
                for joint, value in raw.items():
                    if joint in out:
                        out[joint][name] = int(value)
        return out

    def send_arm(self, targets):
        """Send the arm targets, respecting the held joints.

        A held joint (resting outside its calibration range) with no target yet is left at
        its raw hold. Once it gets a target, it is paced back in raw counts — APPROACH_STEP
        counts per tick — until it is inside the range, then the normalized path takes over.
        Joints with a None target are simply not sent."""
        with self.bus_lock:
            active = {joint: value for joint, value in targets.items() if value is not None}
            if active.get("wrist_roll") is not None:
                # the roll is a full turn: its goal may lie across the 0/4095 wrap, where the
                # normalized write would clamp to the range edge (11:59 UTC: the wrist was sent
                # the long way round, 346°, because the present had wrapped to raw 75)
                self._write_roll(active.pop("wrist_roll"))
            for joint in sorted(self.hold_joints):
                if joint not in active:
                    continue  # no target yet: keep holding (the raw anti-jump goal stands)
                cal = self.robot.bus.calibration[joint]
                norm = -active[joint] if cal.drive_mode else active[joint]
                target_raw = int((norm + 100.0) / 200.0 * (cal.range_max - cal.range_min) + cal.range_min)
                raw = int(self.robot.bus.read("Present_Position", joint, normalize=False))
                delta = target_raw - raw
                if abs(delta) <= self.APPROACH_STEP:
                    self.hold_joints.discard(joint)  # inside the range: the normalized path takes over
                    continue
                step = self.APPROACH_STEP if delta > 0 else -self.APPROACH_STEP
                self.robot.bus.write("Goal_Position", joint, raw + step, normalize=False, num_retry=2)
                active.pop(joint)
            if not active:
                return {}
            if len(active) == len(ARM_JOINTS):
                return super().send_arm(active)
            action = {f"{joint}.pos": float(value) for joint, value in active.items()}
            sent = self._with_bus_recovery(lambda: self.robot.send_action(action))
            return {key.removesuffix(".pos"): float(value) for key, value in sent.items() if key != "gripper.pos"}

    def _write_roll(self, normalized):
        cal = self.robot.bus.calibration["wrist_roll"]
        norm = -normalized if cal.drive_mode else normalized
        raw = int(round((norm + 100.0) / 200.0 * (cal.range_max - cal.range_min) + cal.range_min)) % 4096
        self.robot.bus.write("Goal_Position", "wrist_roll", raw, normalize=False, num_retry=2)
        return raw

    #: how long the diagnostics leave the hand port alone after a read failed (a lost answer costs the
    #: port's full 0.5 s timeout; the page polls twice a second)
    HAND_READ_PAUSE_S = 5.0
    #: how long a tick's finger goals wait for the hand port when a diagnostic read holds it
    HAND_WRITE_WAIT_S = 0.02

    def send_fingers(self, curls):
        if self.hand_released:
            return {name: float(curls[name]) for name in FINGERS}  # nothing sent: the bus belongs to the recording tool
        # The arm's lock is not taken: finger goals are the control thread's only hand-port access.
        # A diagnostic read waiting out a lost answer (0.5 s) must not hold the tick: skip this
        # tick's write, the servos keep their goal and the next tick sends again.
        if not self.hand_lock.acquire(timeout=self.HAND_WRITE_WAIT_S):
            return {name: float(curls[name]) for name in FINGERS}
        try:
            return super().send_fingers(curls)
        finally:
            self.hand_lock.release()

    def _read_hand(self, read):
        """One hand-port read for the diagnostics, under `hand_lock` only. Raises ConnectionError while
        the port is paused after a failed answer, and starts that pause when the read fails."""
        if time.monotonic() < self._hand_read_pause:
            raise ConnectionError("hand port: skipped, the last read got no answer")
        with self.hand_lock:
            try:
                return read()
            except Exception:
                self._hand_read_pause = time.monotonic() + self.HAND_READ_PAUSE_S
                raise

    def disconnect(self) -> None:
        """Release the arm's port. With `--release-hand` the hand port is not ours to touch:
        the fork's robot.disconnect() would reach into the controller we gave away, so only
        the arm port is closed (torque_off() has already run and disabled the arm)."""
        robot, self.robot = self.robot, None
        if robot is None:
            return
        try:
            if self.hand_released:
                hand_teleop_robot_io.release_bus_port(robot.bus)
                robot.bus.port_handler.closePort()
                return
            robot.disconnect()
        except Exception:  # noqa: BLE001
            logger.warning("disconnect failed, forcing the bus port closed", exc_info=True)
            hand_teleop_robot_io.release_bus_port(robot.bus)
            robot.bus.port_handler.closePort()

    def _calibration(self):
        if self.robot is None:
            raise RuntimeError("ロボット未接続です")
        with self.bus_lock:
            return dict(self.robot.bus.calibration)

    @staticmethod
    def _raw_to_norm(raw, cal):
        """Raw counts -> normalized units, the bus's own arithmetic (drive mode included)."""
        norm = (float(raw) - cal.range_min) / (cal.range_max - cal.range_min) * 200.0 - 100.0
        return -norm if cal.drive_mode else norm

    def present_pose(self):
        """(normalized, raw) present positions of the arm joints from one sync read — the
        control tick's view of the arm for the goal ramp and the tick log."""
        calibration = self._calibration()
        with self.bus_lock:
            raw = {name: int(v) for name, v in self.robot.bus.sync_read("Present_Position", normalize=False).items()}
        return {name: self._raw_to_norm(value, calibration[name]) for name, value in raw.items()}, raw

    def degrees_per_unit(self):
        """Degrees per normalized unit for each arm joint (the calibration range is 200 units);
        empty before connect()."""
        if self.robot is None:
            return {}
        return {
            name: (cal.range_max - cal.range_min) / 200.0 * 360.0 / 4096.0 for name, cal in self._calibration().items()
        }

    def current_present(self):
        """(normalized, raw) present positions of the arm joints."""
        with self.bus_lock:
            norm = self.robot.bus.sync_read("Present_Position")
            raw = self.robot.bus.sync_read("Present_Position", normalize=False)
        return norm, raw

    def current_present_raw(self):
        """Raw present positions of the arm joints — one sync read."""
        with self.bus_lock:
            return {name: int(v) for name, v in self.robot.bus.sync_read("Present_Position", normalize=False).items()}

    def calibration_ranges(self):
        """{joint: [range_min, range_max]} of the connected servos — the raw counts that map to
        normalized -100..100 (the bus's own arithmetic)."""
        calibration = self._calibration()
        return {joint: [int(cal.range_min), int(cal.range_max)] for joint, cal in calibration.items() if joint in ARM_JOINTS}

    def raw_to_normalized(self, raw_counts):
        """Raw counts -> normalized units through the calibration (what the bus would read at that
        position), clamped to -100..100; joints the hand is not calibrated for are dropped."""
        normalized = self.home_pose_normalized(raw_counts)
        return {joint: value for joint, value in normalized.items() if joint in raw_counts}

    def goal_to_raw(self, joint, normalized):
        """A normalized arm goal in raw counts, the bus's own arithmetic."""
        cal = self.robot.bus.calibration[joint]
        return int((float(normalized) + 100.0) / 200.0 * (cal.range_max - cal.range_min) + cal.range_min)

    def home_pose_normalized(self, raw_counts):
        """The stored home pose (raw counts) in normalized units, via the calibration —
        the same math as the bus's _normalize, so a home pose stays correct across
        calibration range changes."""
        calibration = self._calibration()
        return {
            joint: max(-100.0, min(100.0, self._raw_to_norm(raw, calibration[joint])))
            for joint, raw in raw_counts.items()
        }

    def current_voltage(self):
        """Per-servo supply voltage in volts, for the live readout."""
        with self.bus_lock:
            return self._read_voltage()

    def current_torque(self):
        """(arm_flags, hand_flags) as actually read from the servo registers —
        the truth the UI can be checked against, not the internal flag."""
        with self.bus_lock:
            arm = self.robot.bus.sync_read("Torque_Enable", normalize=False)
        ids = list(self.HAND_IDS)
        hand = self._read_hand(lambda: self.robot.hand.sync_read_torque_enable(ids))
        if isinstance(hand, dict):
            hand_map = {int(k): int(v) for k, v in hand.items()}
        else:
            hand_map = {i: int(v) for i, v in zip(ids, hand)}
        return {name: int(v) for name, v in arm.items()}, hand_map

    def current_current(self):
        """(arm_A, hand_A) per servo in amperes, one decimal, from the
        Present_Current registers. rustypot returns the hand's raw values; the
        arm's come through the lerobot bus with normalize=False — same LSBs."""
        with self.bus_lock:
            raw_arm = self.robot.bus.sync_read("Present_Current", normalize=False)
        if self.hand_released:
            raw_hand = {}
            ids = []
        else:
            ids = list(self.HAND_IDS)
            raw_hand = self._read_hand(lambda: self.robot.hand.sync_read_present_current(ids))

        def to_a(raw_map):
            return {name: round(abs(int(v)) * self.CURRENT_UNIT_A, 1) for name, v in raw_map.items()}

        arm_a = to_a(raw_arm)
        if isinstance(raw_hand, dict):
            hand_a = {f"s{int(k)}": round(abs(int(v)) * self.CURRENT_UNIT_A, 1) for k, v in raw_hand.items()}
        else:
            hand_a = {f"s{i}": round(abs(int(v)) * self.CURRENT_UNIT_A, 1) for i, v in zip(ids, raw_hand)}
        return arm_a, hand_a


class CameraStream:
    """Latest JPEG from one V4L2 device, produced in a daemon thread.

    Plain cv2 like `record_camera.py` — deliberately not the lerobot camera
    class, so the dry run imports no torch. An unreadable device never raises:
    the thread retries every 2 s and just reports unavailable.
    """

    def __init__(self, device="/dev/video0", width=640, height=480, fps=15.0, quality=70):
        self.device = device
        self.width, self.height, self.fps, self.quality = width, height, fps, quality
        self.available = False
        self._jpeg = None
        self._jpeg_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self._thread.start()

    def _open(self):
        cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        return cap if cap.isOpened() else None

    def _loop(self):
        while not self._stop.is_set():
            cap = self._open()
            if cap is None:
                self.available = False
                if self._stop.wait(2.0):
                    return
                continue
            logger.info("camera %s opened at %.0fx%.0f", self.device, self.width, self.height)
            period = 1.0 / self.fps
            while not self._stop.is_set():
                started = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    break
                encoded, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
                if encoded:
                    with self._jpeg_lock:
                        self._jpeg = buf.tobytes()
                    self.available = True
                delay = period - (time.perf_counter() - started)
                if delay > 0 and self._stop.wait(delay):
                    break
            cap.release()
            self.available = False
            logger.warning("camera %s stopped producing frames; retrying", self.device)
            if self._stop.wait(1.0):
                return

    def latest(self):
        with self._jpeg_lock:
            return self._jpeg

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


class ConsoleState:
    """Everything the API reads or mutates, guarded by one lock.

    Motion only happens when `connected and torque and not estop`: the control
    thread then sends goals every tick, exactly like the teleop loop drives its
    sink. Torque ON re-seeds the goals from the present pose, so enabling torque
    never makes the arm jump. What the browser asks for is `wanted`; what goes
    out is `targets`, the wanted values approached at `speed` per tick — the
    speed limit (F-20261230-02: a goal handed to the servo in one piece is run
    at full speed, whatever `max_relative_target` says).
    """

    def __init__(self, sink, limits: Limits, robot_kind: str, auto_home: bool = False, speed: float | None = None, control_hz: float = 30.0):
        self.sink = sink
        self.limits = limits
        self.robot_kind = robot_kind
        self.auto_home = bool(auto_home)  # torque ON glides to the stored home pose instead of holding
        self.connected = False
        self.torque = False
        self.estop = False
        self.error = None
        self.wanted = None  # {joint: normalized | None (held)} as asked for, or None until torque ON
        self.targets = None  # {joint: normalized | None} actually being sent (the ramped goals)
        self.fingers = {name: 0.0 for name in FINGERS}
        self.last_sent = None
        self._recording_joint = None  # joint whose range is being recorded by hand
        self._recording = None  # {"min", "max", "raw_min", "raw_max"} extremes so far
        self.volt_guard_s = 0.3  # below VOLT_MIN_V this long → freeze in place (lab GUARD rule)
        self.volt_cut_s = 2.0  # ... and this long → drop the torque
        self.volt_check_period = 0.5  # pace the voltage reads in the control loop
        self._last_volt_check = 0.0
        self._low_volt_since = None
        self._frozen_by_voltage = False
        self._send_fail_streak = 0  # consecutive ticks whose send failed
        self._outage = False  # the sends failed so long that the goals were dropped
        self._stall = {}  # joint -> [ticks at the lead cap, present when it got there]
        #: pose-dependent floor avoidance (set once the FK is loaded; None = no FK, unprotected)
        self.floor_guard = None
        self.floor_hold = False  # the last goal was held back by the floor guard
        self.present_clearance = None  # lowest point of the arm at the present pose [cm], for the readout
        self.present_clearance_parts = None  # (arm_cm, hand_cm) of the present pose: the hand's own height
        self._clearance_tick = 0  # the present clearance is computed every 10th tick (1.9 ms each)
        self._roll_wrap = None  # the roll's goal lies across the raw wrap from the present (held)
        self._roll_long_way = False  # the user asked for the long way round to such a target
        self._hold_seed = None  # the torque-ON hold targets (a hold re-seeds itself after a wrap)
        self._stage_queue = []  # stages of a glide (home, park) not released yet: lists of joint names
        self._deferred = {}  # joint -> its goal, sent once the stages before it have arrived
        self.temp_max_c = 60.0  # above this the goals are dropped (a stalled servo heats up)
        self.temp_cut_c = 70.0  # ... and above this the torque is cut
        self.temp_check_period = 2.0
        self._last_temp_check = 0.0
        self._frozen_by_temp = False
        self._temp_history = {}  # joint -> last three (filtered) temperature readings
        self._temp_jumps = {}  # joint -> consecutive readings that jumped by more than TEMP_JUMP_C
        self._tick_log = None  # open CSV file while the torque is on
        self.tick_log_path = None
        #: the control loop's heartbeat (`control_loop` stamps it every tick): torque ON is refused
        #: while the loop is down — nothing would be sent and none of the guards would run
        self.loop_started = False
        self.last_tick_monotonic = None
        self._tick_crash_streak = 0  # consecutive ticks that raised
        self._ruler_cache = None  # today's ruler measurements (see _ruler_entries)
        #: how far a goal may move per tick toward the wanted value (normalized units)
        self.speed = self.DEFAULT_SPEED if speed is None else float(speed)
        self.control_hz = control_hz  # for the deg/s readout of `speed`
        #: pose_fk.PoseFk of the real arm (heights of the present pose), or None
        self.fk = None
        self.fk_error = None
        self._lock = threading.RLock()
        #: the servos' own speed limit follows the speed selector (`--servo-speed-cap` without a value)
        self.auto_speed_cap = getattr(sink, "servo_speed_cap", None) == "auto"
        if self.auto_speed_cap:
            self._apply_speed_cap()

    #: the wrist roll turns a full circle: its normalized 200 units are one turn, and raw 0/4095 is
    #: wherever the calibration put it — a palm-up home sits 80 counts from that wrap (11:57 UTC)
    FULL_TURN_JOINT = "wrist_roll"
    #: default goal speed, normalized units per tick (0.5 ≈ 16°/s on the shoulder at 30 Hz)
    DEFAULT_SPEED = 0.5
    #: allowed range of `speed` (normalized units per tick)
    SPEED_RANGE = (0.1, 8.0)
    #: how far a goal may lead the present pose (normalized units; never less than `speed`). The
    #: ramp bounds the goal's speed; this bounds how far a servo that stalls and then breaks free
    #: (or that keeps its last goal while the bus is silent) can still run: 50 counts, 4–5 deg.
    #: 25 counts was too little for a *loaded* servo (10:47 UTC: the elbow lifting the hand and
    #: the shoulder pushing over the vertical did not move at all, current 0.1 A); 50 is the value
    #: at which every joint moved on 2026-12-30. The fork's clip in F-20261230-02 had 50 too, but
    #: there the goal was re-clipped every tick to present + 50 from a target 100+ units away —
    #: the ramp is what stops that, not a smaller lead.
    LEAD = 4.0
    #: joints that need a longer lead. The elbow carries the hand and its position loop is soft
    #: (P=16, half the servo default): on 2026-12-30 it held the hand 26 counts behind its goal and,
    #: lifting, stopped dead at raw 1387 with the goal 50 counts ahead (console_ticks_20261230_181858,
    #: four times), while it followed a goal that kept receding 37 counts ahead; at 19:09 UTC the
    #: shoulder did the same behind the vertical (goal 44 counts ahead for 20 s, 0 counts). A stalled
    #: joint only moves when the error is large enough, so both get twice the lead: 100 counts, 8.8 deg.
    LEAD_BY_JOINT = {"elbow_flex": 8.0, "shoulder_lift": 8.0}
    #: raw counts per normalized unit that `speed`, `LEAD` and `LEAD_BY_JOINT` are written in: the
    #: arm's calibrated ranges before a floor box (≈2500 counts over 200 units). A box shrinks a
    #: joint's calibrated range — the 2026-12-30 23:21 box left elbow_flex 419 counts (2.1 per unit)
    #: and shoulder_lift 794 (4.0) — and with it the counts behind "4 units": the lead fell from
    #: 50/100 counts to 8/16, the speed from 16 to 3–5 deg/s, and the loaded elbow and shoulder
    #: stalled at every glide (console_ticks_20261230_233433: elbow goal 17 counts ahead, 0 counts
    #: for 60 s). Speed and lead are therefore scaled per joint by this reference over the joint's
    #: own calibrated counts per unit (`_unit_scale`), so a box changes where the arm may go, not
    #: how it moves.
    REF_COUNTS_PER_UNIT = 12.5
    #: the arm must be within this many raw counts of the saved home pose to record a ruler measurement
    MEASURE_TOL_COUNTS = 30
    #: a ruler measurement this far from the FK height means the simulated arm is not the real one
    MEASURE_TOL_CM = 5.0

    def set_speed(self, value) -> float:
        """How far the goals move per tick (reference units, see REF_COUNTS_PER_UNIT): the glides to
        home and every slider motion are paced by it."""
        value = float(value)
        low, high = self.SPEED_RANGE
        if not low <= value <= high:
            raise ValueError(f"速度は {low}〜{high} の範囲で指定してください")
        with self._lock:
            self.speed = value
            if self.auto_speed_cap:
                self._apply_speed_cap()
            self._sync_fork_clip()
        return value

    def _apply_speed_cap(self):
        """The servos' speed limit from the speed selector (`--servo-speed-cap` without a value):
        a little below the ramp, so a joint never catches up with its goal and loses the lead it
        needs to keep moving. Off by default — the cap also lowers the torque a loaded servo can
        put out (12:32 UTC: the elbow only moved downhill)."""
        deg_s = self.speed_deg_s() or {}
        cap = {}
        for joint in ARM_JOINTS:
            per_s = deg_s.get(joint, self.speed * self.control_hz * 1.1)  # dry run: 1.1 deg/unit
            cap[joint] = max(1, round(0.9 * per_s * 4096 / 360 / ConsoleSink.SERVO_SPEED_UNIT))
        if hasattr(self.sink, "set_servo_speed_cap"):
            self.sink.set_servo_speed_cap(cap)
        return cap

    def _unit_scale(self, joint: str | None) -> float:
        """Reference units -> the joint's normalized units: `REF_COUNTS_PER_UNIT` over the joint's
        calibrated counts per unit (1 in a dry run, where 12.5 counts are a unit)."""
        per_unit = self.sink.degrees_per_unit() if hasattr(self.sink, "degrees_per_unit") else None
        if not per_unit or not per_unit.get(joint):
            return 1.0
        return self.REF_COUNTS_PER_UNIT / (per_unit[joint] * 4096.0 / 360.0)

    def _speed_units(self, joint: str) -> float:
        """`speed` in the joint's normalized units per tick."""
        return self.speed * self._unit_scale(joint)

    def _lead_cap(self, joint: str | None = None) -> float:
        return max(self.LEAD, self.LEAD_BY_JOINT.get(joint, 0.0)) * self._unit_scale(joint)

    def _sync_fork_clip(self):
        """The fork clips every goal to its normalized present +- `max_relative_target`. A float —
        the largest of the console's per-joint leads in units (4 units were 8 counts on a 419-count
        elbow): the console's own count-based clamp is tighter and comes first. It must NOT be a
        dict: the fork demands the dict's keys to equal the keys of each action, and the console
        sends partial actions (the roll is written raw, held joints are skipped) — with a dict every
        send raised "max_relative_target keys must match those of goal_present_pos", 60 failed
        sends later the torque was cut and the arm dropped (2026-12-30 23:58 UTC)."""
        robot = getattr(self.sink, "robot", None)
        if robot is None or not getattr(self.sink, "degrees_per_unit", None) or not self.sink.degrees_per_unit():
            return
        clip = float(max(max(self._lead_cap(joint), self._speed_units(joint)) for joint in ARM_JOINTS))
        robot.config.max_relative_target = clip
        return clip

    def speed_deg_s(self):
        """`speed` in deg/s (the same for every joint: it is set in counts, see REF_COUNTS_PER_UNIT)."""
        return {joint: self.speed * self.REF_COUNTS_PER_UNIT * 360.0 / 4096.0 * self.control_hz for joint in ARM_JOINTS}

    # -- lifecycle ---------------------------------------------------------

    def connect(self):
        """Connect the sink, then drop back to torque OFF (the fork enables
        torque and opens the hand inside connect())."""
        try:
            self.sink.connect()
        except Exception as exc:  # noqa: BLE001
            self.error = (
                f"接続に失敗しました: {exc} — Web Remote(:8765) / LeLab(:8000) / "
                "hand_teleop(:8790) がシリアルポートを掴んでいないか `ss -ltnp` と "
                "`fuser /dev/ttyACM*` で確認してください"
            )
            logger.error("sink connect failed: %s", exc, exc_info=True)
            return False
        self.connected = True
        if self.auto_speed_cap:
            self._apply_speed_cap()
        self._sync_fork_clip()
        if hasattr(self.sink, "torque_off"):
            try:
                self.sink.torque_off()
            except Exception as exc:  # noqa: BLE001
                self.error = f"接続後のトルク OFF に失敗: {exc}"
                logger.error("torque off after connect failed", exc_info=True)
        return True

    def disconnect(self):
        self.torque_off()
        self.connected = False
        try:
            self.sink.disconnect()
        except Exception:  # noqa: BLE001
            logger.warning("sink disconnect failed", exc_info=True)

    # -- API actions -------------------------------------------------------

    def set_action(self, arm=None, fingers=None, arm_raw=None):
        """Merge a browser action into the wanted goals, clamped by the limits. The control
        tick approaches them at `speed`; joints without a wanted value are not sent (the
        servos keep their last goal). `arm_raw` is the same in servo raw counts, converted here
        with the calibration (the browser does not know it)."""
        if arm_raw:
            unknown = [key for key in arm_raw if key not in ARM_JOINTS]
            if unknown:
                raise ValueError(f"未知の関節: {unknown}")
            try:
                raw = {joint: int(value) for joint, value in arm_raw.items()}
            except (TypeError, ValueError) as exc:
                raise ValueError(f"raw 値は整数で指定してください: {exc}") from None
            if hasattr(self.sink, "raw_to_normalized"):
                arm = self.sink.raw_to_normalized(raw)
            else:  # dry run: no calibration, a full-turn mapping
                arm = {joint: float(value) / 4096.0 * 200.0 - 100.0 for joint, value in raw.items()}
            arm = {joint: value for joint, value in arm.items()}
        with self._lock:
            if arm:
                unknown = [key for key in arm if key not in ARM_JOINTS]
                if unknown:
                    raise ValueError(f"未知の関節: {unknown}")
                wanted = dict(self.wanted) if self.wanted is not None else {}
                for joint, value in arm.items():
                    wanted[joint] = self.limits.clamp(joint, float(value))
                for joint in arm:  # a slider takes the joint back out of a glide's waiting stages
                    self._deferred.pop(joint, None)
                    self._stage_queue = [[j for j in stage if j != joint] for stage in self._stage_queue]
                    self._stage_queue = [stage for stage in self._stage_queue if stage]
                self.wanted = wanted
                if self._hold_seed is not None and any(self._hold_seed.get(j) != wanted.get(j) for j in arm):
                    self._hold_seed = None
            if fingers:
                unknown = [key for key in fingers if key not in FINGERS]
                if unknown:
                    raise ValueError(f"未知の指: {unknown}")
                if getattr(self.sink, "hand_released", False):
                    raise ValueError(
                        "ハンドのバスは解放中です (--release-hand)。指の指令は記録ツール (hand_load_log) から出してください"
                    )
                for name, value in fingers.items():
                    self.fingers[name] = min(1.0, max(0.0, float(value)))

    #: torque ON without an active floor guard is refused on the real robot unless set explicitly
    allow_no_floor_guard = False

    def torque_on(self):
        with self._lock:
            if not self.connected:
                raise RuntimeError("ロボット未接続です")
            if self.estop:
                raise RuntimeError("ESTOP 中です。先に解除してください")
            dead_for = self.loop_dead_for()
            if dead_for is not None:
                raise TorqueRefused(
                    f"制御ループが止まっています (最後の制御周期から {dead_for:.1f} 秒)。"
                    "トルク ON を拒否しました。このまま入れても何も動かず、電圧・温度の監視も働きません — "
                    "コンソールを再起動してください"
                )
            # the servos are on their full ranges: without the pose check nothing keeps the hand
            # out of the floor (2026-12-31, the box replaced by this guard)
            if getattr(getattr(self.sink, "robot", None), "bus", None) is not None and not self.allow_no_floor_guard:
                if self.floor_guard is None or not self.floor_guard.active:
                    raise TorqueRefused(
                        "床避けの FK が使えません (キャッシュに床クリアランスがありません)。サーボは全範囲なのでトルク ON を拒否します。"
                        "コンソールを止めて local_tools/robot_console/build_pose_fk_cache.py を再実行するか、"
                        "--allow-no-floor-guard で明示的に外してください"
                    )
        try:
            self._check_temperature()
            if self.auto_speed_cap:
                self._apply_speed_cap()
            seed = {j: float(v) for j, v in self.sink.current_joints().items()}
            if hasattr(self.sink, "torque_on"):
                self.sink.torque_on()
        except TorqueRefused:
            raise  # a deliberate refusal with its own instructions, nothing to retry
        except Exception as exc:  # noqa: BLE001
            logger.error("torque on failed: %s", exc, exc_info=True)
            raise RuntimeError(
                f"トルク ON に失敗: {exc} — サーボの電源・ケーブルを確認してください"
                "（トルクを入れない状態で local_tools/probe_ports.py を実行すると PING 応答を確認できます）"
            ) from exc
        with self._lock:
            holds = set(getattr(self.sink, "hold_joints", ()) or ())
            # Hold the present pose exactly: the soft limits bound *commands* (set_action,
            # home), not the hold — clamping the seed would move the arm at torque ON
            # whenever it rests outside the recorded range.
            targets = {j: None if j in holds else seed.get(j, 0.0) for j in ARM_JOINTS}
            self.wanted = dict(targets)
            if self.auto_home:
                # hold first (the sink enables torque on the present pose), then ramp to home:
                # the goals move `speed` per tick, the soft limits apply, and joints outside
                # the calibration range are paced back in raw counts
                try:
                    self.wanted = self.home_targets()
                except Exception:  # noqa: BLE001
                    logger.warning("auto-home failed; holding the present pose instead", exc_info=True)
            self.targets = targets
            self.torque = True
            self.error = None
            self._hold_seed = None if self.auto_home else dict(targets)
            self._roll_long_way = False
            self._low_volt_since = None
            self._send_fail_streak = 0
            self._outage = False
            self._frozen_by_voltage = False
            self._frozen_by_temp = False
            self._stall = {}
            self._stage_queue = []
            self._deferred = {}
            self._last_volt_check = 0.0  # check the voltage soon after enabling
            self._last_temp_check = 0.0
            self._open_tick_log()

    def loop_dead_for(self):
        """Seconds since the control loop's last tick once that is longer than `LOOP_DEAD_S`, else
        None: None while the loop runs, and None when it never ran (the tests and dry scripts drive
        `tick()` themselves)."""
        if not self.loop_started or self.last_tick_monotonic is None:
            return None
        dead_for = time.monotonic() - self.last_tick_monotonic
        return dead_for if dead_for > self.LOOP_DEAD_S else None

    def tick_crashed(self, exc):
        """A tick raised: the loop goes on (the guards keep running), the goals are dropped so
        nothing moves by itself, and the user is told. 2027-01-01 09:57 UTC: a torque OFF that
        landed mid-tick left `wanted` None, `_watch_stall` died on it and the control thread was
        gone; the next torque ON went through and nothing moved or was guarded
        (`console_ticks_20270101_095838.csv`: a header only)."""
        with self._lock:
            self._tick_crash_streak += 1
            streak = self._tick_crash_streak
            frozen = self.wanted is not None
            if frozen:
                self._freeze()
            if streak == 1 or streak % 300 == 0:
                logger.error(
                    "control tick crashed (%d in a row): the goals are %s",
                    streak,
                    "dropped" if frozen else "already off",
                    exc_info=True,
                )
            self.error = (
                f"制御ループでエラーが発生しました ({streak} 回連続): {exc} — "
                + ("目標を解除しました。サーボは最後の指令を保持しています。" if frozen else "")
                + "「ホームへ移動」やスライダーで再開できます。繰り返す場合はコンソールを再起動してください"
            )

    def home_targets(self):
        """The stored home pose in normalized units, clamped by the soft limits."""
        raw = load_home_pose()
        if raw is None:
            raise RuntimeError("ホームポーズが未記録です。まず「現在をホームに保存」で記録してください")
        if hasattr(self.sink, "home_pose_normalized"):
            normalized = self.sink.home_pose_normalized(raw)
        else:  # dry run: no calibration, treat the raw counts as a full-turn mapping
            normalized = {j: float(raw[j]) / 4096.0 * 200.0 - 100.0 for j in ARM_JOINTS}
        return {j: self.limits.clamp(j, normalized[j]) for j in ARM_JOINTS}

    def home_move(self):
        """Go to the stored home pose (torque ON required): the goals move `speed` per tick
        toward it, clamped by the soft limits. Also the explicit resume after a freeze or an
        outage — the goals restart from wherever the arm is."""
        with self._lock:
            if not self.connected:
                raise RuntimeError("ロボット未接続です")
            if self.estop:
                raise RuntimeError("ESTOP 中です。先に解除してください")
            if not self.torque:
                raise RuntimeError("ホームへの移動はトルク ON 中に実行してください")
            # the wrist turns last: with the fingers still on the table a rolling hand twists
            # against it, and a home roll on the far side of the wrap is a long turn
            self._start_glide(self.home_targets(), [["wrist_roll"]])

    def park_targets(self):
        """The stored park (folded) pose in normalized units, clamped by the soft limits."""
        raw = load_park_pose()
        if raw is None:
            raise RuntimeError("折りたたみ位置が未記録です。まず「現在を折りたたみ位置に保存」で記録してください")
        if hasattr(self.sink, "home_pose_normalized"):
            normalized = self.sink.home_pose_normalized(raw)
        else:  # dry run: no calibration, treat the raw counts as a full-turn mapping
            normalized = {j: float(raw[j]) / 4096.0 * 200.0 - 100.0 for j in ARM_JOINTS}
        return {j: self.limits.clamp(j, normalized[j]) for j in ARM_JOINTS}

    def park_move(self):
        """Go to the stored park pose, ready for torque OFF: first the shoulder lays the arm forward
        (the hand rises and moves away from the table), then the elbow and the wrist bring the hand
        down onto it, the roll turns last. Torque ON required."""
        with self._lock:
            if not self.connected:
                raise RuntimeError("ロボット未接続です")
            if self.estop:
                raise RuntimeError("ESTOP 中です。先に解除してください")
            if not self.torque:
                raise RuntimeError("折りたたみ位置への移動はトルク ON 中に実行してください")
            self._start_glide(self.park_targets(), [["elbow_flex", "wrist_flex"], ["wrist_roll"]])

    def park_save(self):
        """Record the present pose as the park pose."""
        with self._lock:
            if not self.connected:
                raise RuntimeError("ロボット未接続です")
        raw = self._present_raw()
        save_park_pose(raw, self._homing_offsets())
        return raw

    #: a glide's stage is released once every joint before it is this close to its goal (reference
    #: units = 50 counts, scaled per joint like speed and lead: under the hand's weight the elbow
    #: sits 13–16 counts behind its goal, the flex 33 past it and the hanging roll 42 (2026-12-31
    #: 00:21 UTC, console_ticks_20261231_002143), so 25 counts never released the roll's stage)
    GLIDE_ARRIVED = 4.0

    def _start_glide(self, targets: dict, stages: list):
        """A glide in stages: `stages` is a list of joint lists in order; the joints of the first
        stage go at once, every later stage only once every joint released before it has arrived
        (or is held where it is by the stall guard, which counts as arrived)."""
        targets = dict(targets)
        self._deferred = {joint: targets.pop(joint) for stage in stages for joint in stage}
        self._stage_queue = [list(stage) for stage in stages]
        self.wanted = targets
        self._hold_seed = None

    def _advance_stages(self, present):
        """Release the next stage of a glide once the joints before it have arrived."""
        if not self._stage_queue or not self.wanted:
            return
        released = [j for j in ARM_JOINTS if j not in self._deferred and self.wanted.get(j) is not None]
        arrived = {j: self.GLIDE_ARRIVED * self._unit_scale(j) for j in released}
        if any(self._distance(j, present.get(j, 0.0), self.wanted[j]) > arrived[j] for j in released):
            return
        for joint in self._stage_queue.pop(0):
            value = self._deferred.pop(joint, None)
            if value is not None:
                self.wanted[joint] = value

    def _floor_check(self, targets, present_norm, present_raw):
        """Pose-dependent floor avoidance: a goal whose lowest point would come closer to the floor
        than the margin is not sent — the last safe goals (or the present pose) are held instead and
        the user is told (2026-12-31: replaces the per-joint box, so the arm can start folded). An
        arm that already rests under the margin (laid on the table before the torque went on) may
        still rise: a goal that stays or rises from the higher of the present pose and the last
        goal sent goes through."""
        self.floor_hold = False
        guard = self.floor_guard
        bus = getattr(getattr(self.sink, "robot", None), "bus", None)
        if guard is None or bus is None or not guard.active or any(present_raw.get(j) is None for j in ARM_JOINTS):
            return targets
        ok, clearance = guard.check_goal(bus.calibration, targets, present_raw)
        if not ok:
            last = self.targets or {}
            last_cm = guard.check_goal(bus.calibration, last, present_raw)[1] if last else float("nan")
            reference = guard.rise_reference(present_raw, last_cm)
            ok = clearance >= reference - guard.LEVEL_TOL_CM  # False against NaN
        if ok:
            if self.error and self.error.startswith("床避け:"):
                self.error = None  # the goal is clear of the floor again (or on its way up)
            return targets
        held = {joint: (self.targets or {}).get(joint) for joint in ARM_JOINTS}
        if any(value is None for value in held.values()):
            held = {joint: present_norm.get(joint) for joint in ARM_JOINTS}  # nothing sent yet: stay where the arm is
        self.floor_hold = True
        self.error = guard.blocked(clearance, low=reference < guard.margin_m * 100.0)
        return held

    def _watch_stall(self, present):
        """A joint whose goal has sat at the lead cap without the joint moving is held where it is:
        the servo would otherwise keep pushing (and heating up) until somebody notices."""
        if not self.wanted or not self.targets:  # frozen or torque off since this tick began
            return
        for joint in ARM_JOINTS:
            lead = max(self._lead_cap(joint), self._speed_units(joint))
            want, goal, here = self.wanted.get(joint), self.targets.get(joint), present.get(joint)
            if want is None or goal is None or here is None or self._distance(joint, goal, here) < 0.9 * lead:
                self._stall.pop(joint, None)
                continue
            count, since = self._stall.get(joint, (0, here))
            if self._distance(joint, here, since) >= self.STALL_MOVE * self._unit_scale(joint):  # 3 counts
                count, since = 0, here
            count += 1
            if count >= self.STALL_TICKS:
                self.wanted[joint] = here  # hold where it is
                self._stall.pop(joint, None)
                logger.error("%s did not move for %d ticks with its goal at the lead cap: holding", joint, count)
                self.error = (
                    f"{joint} が {count / self.control_hz:.0f} 秒間動きませんでした（目標が現在位置より約 "
                    f"{lead:.1f} 先にあるのに追従なし）: 目標を現在位置に戻して保持しています。"
                    "サーボの温度を確認し、スライダーか「ホームへ移動」で再開してください"
                )
                continue
            self._stall[joint] = (count, since)

    def _present_raw(self) -> dict:
        """Raw counts of the arm's present pose."""
        if hasattr(self.sink, "current_present"):
            _norm, raw = self.sink.current_present()
            return {j: int(raw[j]) for j in ARM_JOINTS}
        # dry run: no raw registers, convert the simulated normalized values back
        return {j: int((float(v) + 100.0) / 200.0 * 4096.0) for j, v in self.sink.current_joints().items()}

    def _homing_offsets(self) -> dict | None:
        """The servos' homing offsets as the connected bus knows them (None in a dry run)."""
        robot = getattr(self.sink, "robot", None)
        calibration = getattr(getattr(robot, "bus", None), "calibration", None)
        if not calibration:
            return None
        return {j: int(calibration[j].homing_offset) for j in ARM_JOINTS if j in calibration}

    def fk_heights(self, raw: dict) -> dict | None:
        """FK heights of a raw pose (cm), or None when the kinematics are not loaded."""
        if self.fk is None or any(raw.get(j) is None for j in ARM_JOINTS):
            return None
        try:
            return self.fk.heights([raw[j] for j in ARM_JOINTS])
        except Exception:  # noqa: BLE001
            logger.warning("pose FK failed", exc_info=True)
            return None

    def home_save(self):
        """Record the present pose as the home pose (works with torque OFF: pose the arm by hand)."""
        with self._lock:
            if not self.connected:
                raise RuntimeError("ロボット未接続です")
        raw = self._present_raw()
        save_home_pose(raw, self._homing_offsets())
        return raw

    def set_p_gain(self, gains):
        """The P gain override from the browser ({joint: P}); takes effect at once (see
        ConsoleSink.set_servo_p_gain). Returns what is now set."""
        if gains is not None:
            if not isinstance(gains, dict) or not gains:
                raise ValueError("p_gain は {関節: P} の形で指定してください")
            clean = {}
            for joint, value in gains.items():
                if joint not in ARM_JOINTS or not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 255:
                    raise ValueError(f"p_gain: {joint}={value!r} は使えません (関節名と 1..255 の整数)")
                clean[joint] = value
            gains = clean
        with self._lock:
            if not self.connected:
                raise RuntimeError("ロボット未接続です")
            setter = getattr(self.sink, "set_servo_p_gain", None)
        if setter is not None:
            setter(gains)
        return gains

    def servo_settings(self) -> dict:
        """The arm servos' settings as they are now ({joint: {register: value}}; {} in a dry run).
        The bus lock serialises this with the control tick, so the tick is only delayed, never
        interleaved with a write."""
        with self._lock:
            if not self.connected:
                raise RuntimeError("ロボット未接続です")
            reader = getattr(self.sink, "read_arm_settings", None)
        return reader() if reader is not None else {}

    def ruler_log_path(self) -> Path:
        return LOG_DIR / f"fk_ruler_{time.strftime('%Y%m%d')}.json"

    def _ruler_entries(self) -> list:
        """Today's ruler log (loaded once, then extended in memory)."""
        if self._ruler_cache is None:
            try:
                self._ruler_cache = json.loads(self.ruler_log_path().read_text())
            except (OSError, ValueError):
                self._ruler_cache = []
        return self._ruler_cache

    def home_measure(self, part: str, height_cm: float):
        """Record a ruler measurement of the pose the arm is in — any pose, held by hand or under power.

        `part` is 'tip' (lowest fingertip, fingers straight) or 'wrist' (lowest point of the
        hand's mounting plate). Every measurement is appended to local_tools/logs/fk_ruler_<date>.json
        with the raw counts it was taken at: the data the FK mapping is checked and fitted against
        (11:34 UTC: the FK said 36 cm where the real fingertip was on the floor). When the pose is
        the saved home (within MEASURE_TOL_COUNTS) it also becomes home_pose.json `measured`, which
        floor_limits.py takes as the ruler check before applying a floor-limit box. The FK height of
        the same point comes back with it: a difference over MEASURE_TOL_CM means the simulated
        arm is not the real one."""
        if part not in ("tip", "wrist"):
            raise ValueError("part は tip (指先) か wrist (手の付け根の板) です")
        height_cm = float(height_cm)
        with self._lock:
            if not self.connected:
                raise RuntimeError("ロボット未接続です")
            raw = self._present_raw()
            home = load_home_pose()
            at_home = home is not None and all(abs(raw[j] - int(home[j])) <= self.MEASURE_TOL_COUNTS for j in ARM_JOINTS)
            heights = self.fk_heights(raw)
            fk_cm = None if heights is None else heights["tip_cm" if part == "tip" else "plate_cm"]
            diff = None if fk_cm is None else height_cm - fk_cm
            entry = {
                "recorded": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "part": part,
                "height_cm": height_cm,
                "raw_counts": raw,
                "homing_offsets": self._homing_offsets(),
                "torque_on": self.torque,
                "at_home": at_home,
                "fk_cm": fk_cm,
                "diff_cm": diff,
                "ok": diff is None or abs(diff) <= self.MEASURE_TOL_CM,
            }
            entries = self._ruler_entries()
            entries.append(entry)
            path = self.ruler_log_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n")
            tmp.replace(path)
            if at_home:
                data = json.loads(HOME_POSE_PATH.read_text())
                data["measured"] = {
                    "part": part,
                    "height_cm": height_cm,
                    "recorded": entry["recorded"],
                    "raw_counts": raw,
                    "fk_cm": fk_cm,
                    "note": "定規で測った机からの高さ [cm]。floor_limits.py --apply が FK との照合に使う",
                }
                tmp = HOME_POSE_PATH.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
                tmp.replace(HOME_POSE_PATH)
            return {**entry, "log": str(path)}

    def torque_off(self):
        if hasattr(self.sink, "torque_off"):
            try:
                self.sink.torque_off()
            except Exception as exc:  # noqa: BLE001
                logger.error("torque off failed: %s", exc, exc_info=True)
                with self._lock:
                    self.error = (
                        f"トルク OFF に失敗: {exc} — もう一度 ESTOP／トルク OFF を押してください。"
                        "それでも出る場合はサーボ電源を一度切って入れ直すのが確実です"
                        "（腕が突然脱力するので支えながら）"
                    )
        with self._lock:
            self.torque = False
            self._low_volt_since = None
            self._frozen_by_temp = False
            self._stall = {}
            self._freeze()  # the sliders show the present again, not a stale goal
            self._close_tick_log()

    def trigger_estop(self):
        """Cut torque and latch the flag. `estop` (the attribute) stays True
        until clear_estop(); motion stays off until torque_on() again."""
        with self._lock:
            self.estop = True
        self.torque_off()

    def clear_estop(self):
        """Two-step resume: clear the flag here, then the browser re-enables
        torque explicitly. Torque stays OFF across the clear."""
        with self._lock:
            self.estop = False
            self.torque = False

    def capture_limit(self, joint, endpoint):
        """Record the present position as one end of the joint's range.

        Requires torque OFF — the joint must be movable by hand to its stop.
        Returns (entry, chosen_endpoint): the pressed endpoint is a hint and the
        position decides, so the UI can tell the operator about a swap.
        """
        if joint not in ARM_JOINTS:
            raise LimitsError(f"未知の関節: {joint!r}")
        with self._lock:
            if self.torque:
                raise RuntimeError("トルクが ON です。OFF にして手で動かしてから記録してください")
            if not self.connected:
                raise RuntimeError("ロボット未接続です")
        if hasattr(self.sink, "current_present"):
            norm_map, raw_map = self.sink.current_present()
        else:
            norm_map, raw_map = self.sink.current_joints(), None
        entry, chosen = self.limits.capture(joint, endpoint, float(norm_map[joint]), (raw_map or {}).get(joint))
        self.limits.save()
        return entry, chosen

    def record_start(self, joint):
        """Begin a hand range recording for one joint (torque OFF required).

        While active, every control tick samples the joint's present position;
        record_stop() commits the observed extremes as the range."""
        if joint not in ARM_JOINTS:
            raise LimitsError(f"未知の関節: {joint!r}")
        with self._lock:
            if self._recording_joint is not None:
                raise RuntimeError(f"{self._recording_joint} を記録中です。先に停止してください")
            if not self.connected:
                raise RuntimeError("ロボット未接続です")
            if self.torque:
                raise RuntimeError("トルクが ON です。OFF にして手で動かしてください")
            self._recording_joint = joint
            self._recording = {"min": None, "max": None, "raw_min": None, "raw_max": None}

    def record_stop(self, joint):
        if joint not in ARM_JOINTS:
            raise LimitsError(f"未知の関節: {joint!r}")
        with self._lock:
            if self._recording_joint != joint or self._recording is None:
                raise RuntimeError(f"{joint} の記録は開始されていません")
            rec, self._recording_joint, self._recording = self._recording, None, None
        if rec["min"] is None:
            raise RuntimeError("位置を 1 回も読めませんでした")
        entry = self.limits.finish_record(joint, rec["min"], rec["max"], rec["raw_min"], rec["raw_max"])
        self.limits.save()
        return entry

    # -- state -------------------------------------------------------------

    def snapshot(self, camera_available: bool) -> dict:
        try:
            if hasattr(self.sink, "current_present"):
                norm, raw = self.sink.current_present()
            else:
                norm, raw = self.sink.current_joints(), None
        except Exception as exc:  # noqa: BLE001
            norm, raw = {}, None
            with self._lock:
                if self.error is None:
                    self.error = f"現在位置の読み取りに失敗: {exc}"
        try:
            volts = self.sink.current_voltage() if hasattr(self.sink, "current_voltage") else None
        except Exception:  # noqa: BLE001
            volts = None  # a dead bus reads nothing; the last known values stay on screen
        try:
            currents = self.sink.current_current() if hasattr(self.sink, "current_current") else None
        except Exception:  # noqa: BLE001
            currents = None
        # the pose readout: raw counts of the present pose (a dry run has no registers — convert)
        if raw is not None and all(raw.get(j) is not None for j in ARM_JOINTS):
            fk_raw = {j: int(raw[j]) for j in ARM_JOINTS}
        elif norm and all(j in norm for j in ARM_JOINTS):
            fk_raw = {j: int((float(norm[j]) + 100.0) / 200.0 * 4096.0) for j in ARM_JOINTS}
        else:
            fk_raw = None
        fk = self.fk_heights(fk_raw) if fk_raw else None
        temps = self._read_temperature()
        home_measured = None
        if HOME_POSE_PATH.is_file():
            try:
                home_measured = json.loads(HOME_POSE_PATH.read_text()).get("measured")
            except (OSError, ValueError):
                home_measured = None
        try:
            torque_actual = (
                self.sink.current_torque() if hasattr(self.sink, "current_torque") else None
            )
        except Exception:  # noqa: BLE001
            torque_actual = None
        if torque_actual is not None:
            arm_actual, hand_actual = torque_actual
            mismatch = (not self.torque) and (
                any(v != 0 for v in arm_actual.values()) or any(v != 0 for v in hand_actual.values())
            )
        else:
            mismatch = False
        with self._lock:
            holds = set(getattr(self.sink, "hold_joints", ()) or ())
            joints = {}
            try:
                ranges = self.sink.calibration_ranges() if hasattr(self.sink, "calibration_ranges") else {}
            except Exception:  # noqa: BLE001
                ranges = {}
            for name in ARM_JOINTS:
                entry = self.limits.data[name]
                goal = (self.targets or {}).get(name)  # what is actually being sent (ramped)
                if goal is not None and name == self.FULL_TURN_JOINT and norm.get(name) is not None:
                    goal = norm[name] + self._circle(goal - norm[name])  # unwrapped internally
                joints[name] = {
                    "present": norm.get(name),
                    "raw": (raw or {}).get(name),
                    "target": (self.wanted or {}).get(name),
                    "goal": goal,
                    "held": name in holds,
                    "limits": {"min": entry["min"], "max": entry["max"]},
                    "raw_limits": {"min": entry["raw_min"], "max": entry["raw_max"]},
                    "calibration_range": ranges.get(name),  # raw counts of normalized -100..100
                }
            recording = (
                {"joint": self._recording_joint, **dict(self._recording)}
                if self._recording_joint is not None
                else None
            )
            return {
                "robot": self.robot_kind,
                "connected": self.connected,
                "torque": self.torque,
                "estop": self.estop,
                "camera": camera_available,
                "error": self.error,
                "joints": joints,
                "fingers": {name: {"target": value} for name, value in self.fingers.items()},
                "sent": self.last_sent,
                "send_fail_streak": self._send_fail_streak,
                "tick_log": str(self.tick_log_path) if self.tick_log_path else None,
                "speed": self.speed,
                "speed_range": list(self.SPEED_RANGE),
                "speed_deg_s": self.speed_deg_s(),
                "lead_cap": self._lead_cap(),
                "lead_by_joint": dict(self.LEAD_BY_JOINT),
                "servo_speed_cap": getattr(self.sink, "servo_speed_cap", None),
                "servo_p_gain": getattr(self.sink, "servo_p_gain", None),
                "temperatures": temps,
                "roll_deferred": "wrist_roll" in self._deferred,
                "roll_wrap": dict(self._roll_wrap) if self._roll_wrap else None,
                "floor_clearance_cm": None if self.present_clearance != self.present_clearance else self.present_clearance,
                "floor_arm_cm": None if not self.present_clearance_parts else self.present_clearance_parts[0],
                "floor_hand_cm": None if not self.present_clearance_parts else self.present_clearance_parts[1],
                "floor_margin_cm": self.floor_guard.margin_m * 100.0 if self.floor_guard else None,
                "floor_guard": bool(self.floor_guard and self.floor_guard.active),
                "floor_hand_any_roll": bool(self.floor_guard and self.floor_guard.hand_any_roll),
                "loop_dead_s": self.loop_dead_for(),
                "floor_hold": self.floor_hold,
                "roll_long_way": self._roll_long_way,
                "stages_pending": [list(stage) for stage in self._stage_queue],
                "fk": fk,
                "fk_error": self.fk_error,
                "home_measured": home_measured,
                "ruler_log": str(self.ruler_log_path()),
                "ruler_recent": self._ruler_entries()[-8:],
                "recording": recording,
                "voltages": volts,
                "currents": None if currents is None else {"arm": currents[0], "hand": currents[1]},
                "torque_actual": torque_actual,
                "torque_mismatch": mismatch,
            }

    # -- tick log -----------------------------------------------------------

    #: consecutive failed sends after which the message becomes the instruction to support the arm
    #: before switching the torque off by hand. A failed send never cuts the torque: while nothing
    #: new arrives the servos hold their last goal, and a console that goes limp drops the arm
    #: wherever it is (F-20261230-01 cut at the first error; 2026-12-30 23:58 UTC a console bug
    #: failed every send for 2 s, the cut at 60 dropped a raised arm onto the floor). Only heat and
    #: a collapsed supply cut the torque
    SEND_FAIL_GRACE_TICKS = 60
    #: a temperature reading this far above the previous one is a corrupted packet, not physics
    TEMP_JUMP_C = 25
    #: a joint whose goal sits at the lead cap this many ticks without the joint moving is held
    #: where it is (11:12 UTC: the elbow pushed 50 counts ahead for 8 minutes and got hot)
    STALL_TICKS = 90
    #: this much present movement (reference units = 3 counts, scaled per joint like the lead)
    #: restarts the stall count
    STALL_MOVE = 0.25
    #: consecutive failed sends after which the goals are dropped: whatever the servos keep doing
    #: until the bus returns is bounded by the last goal, and nothing resumes by itself when it
    #: does (F-20261230-02: 5.5 s of silence while the arm was moving, then it kept moving)
    SEND_OUTAGE_TICKS = 10
    #: the control loop (30 Hz) is down once its last tick is this old
    LOOP_DEAD_S = 1.0

    def _open_tick_log(self):
        """Start the CSV of every tick while the torque is on (present raw, goal normalized)."""
        self._close_tick_log()
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            path = LOG_DIR / f"console_ticks_{time.strftime('%Y%m%d_%H%M%S')}.csv"
            log = open(path, "w", encoding="utf-8")
            log.write("t," + ",".join(f"{j}_present,{j}_goal" for j in ARM_JOINTS) + "\n")
        except OSError as exc:
            logger.warning("tick log not opened: %s", exc)
            self._tick_log, self.tick_log_path = None, None
            return
        self._tick_log, self.tick_log_path = log, path
        logger.info("tick log: %s", path)

    def _close_tick_log(self):
        log, self._tick_log = self._tick_log, None
        if log is not None:
            try:
                log.close()
            except OSError:
                pass

    def _log_tick(self, sent_arm, present=None):
        if self._tick_log is None:
            return
        if present is None:
            try:
                present = self.sink.current_present_raw() if hasattr(self.sink, "current_present_raw") else {}
            except Exception:  # noqa: BLE001
                present = {}  # the read of the log line failed; the control path is not affected
        cells = []
        for joint in ARM_JOINTS:
            goal = sent_arm.get(joint)
            cells.append(str(present.get(joint, "nan")))
            cells.append("" if goal is None else f"{float(goal):.2f}")
        try:
            self._tick_log.write(f"{time.time():.4f}," + ",".join(cells) + "\n")
        except OSError:
            pass

    # -- control tick ------------------------------------------------------

    def _read_present(self):
        """(normalized, raw) present pose of this tick — one sync read on the real sink."""
        if hasattr(self.sink, "present_pose"):
            return self.sink.present_pose()
        if hasattr(self.sink, "current_present"):  # dry-run sinks with the conversions
            norm, raw = self.sink.current_present()
            return norm, raw
        return {j: float(v) for j, v in self.sink.current_joints().items()}, None

    def _ramped(self, present, raw=None):
        """The goals for this tick: each one moves at most `speed` from what was sent last toward
        the wanted value, and never leads the present pose by more than `LEAD`. This is the speed
        limit — the fork's max_relative_target only caps how far a goal may lead, and a servo with
        a goal ahead of it runs at full speed (F-20261230-02). Joints held by the sink (outside
        their calibration range) are passed through: it paces them in raw counts itself."""
        wanted = self.wanted or {}
        sent = self.targets or {}
        holds = set(getattr(self.sink, "hold_joints", ()) or ())
        out = {}
        for joint in ARM_JOINTS:
            want = wanted.get(joint)
            if want is None or joint in holds:
                out[joint] = want
                continue
            here = present.get(joint)
            goal = sent.get(joint)
            if here is None:
                out[joint] = None  # not read this tick: nothing goes out for it
                continue
            if goal is None:
                goal = here  # first tick after a hold or a freeze: start from where the arm is
            speed = self._speed_units(joint)
            lead = max(self._lead_cap(joint), speed)
            if joint == self.FULL_TURN_JOINT:
                # A full turn, so the goal lives in an unwrapped frame (it may leave +-100; the
                # sink folds it to raw counts). Only the step toward the wanted value is taken on
                # the circle: a present that wrapped past 0/4095 is 76 counts away, not 196 units
                # (the long way round). The goal itself is never re-based on the present: with
                # `here + offset` every tick the joint had no stiffness and the hand swung on the
                # roll axis for minutes (12:32 UTC, +-5 counts at 1.5 Hz).
                goal += max(-speed, min(speed, self._circle(want - goal)))
                off = self._circle(goal - here)
                if abs(off) > lead:
                    goal = here + max(-lead, min(lead, off))
                # ... but the servo's own loop is linear in 0..4095: a goal folded across the wrap is
                # the long way round for it, at full speed. Hold the roll on the present's side then.
                goal = self._guard_roll_wrap(goal, want, sent.get(joint), here, (raw or {}).get(joint))
            else:
                goal += max(-speed, min(speed, want - goal))
                goal = min(max(goal, here - lead), here + lead)
            out[joint] = goal
        return out

    def _roll_range(self):
        """[min, max] raw counts of the roll's calibration (None when the sink has none)."""
        ranges = self.sink.calibration_ranges() if hasattr(self.sink, "calibration_ranges") else None
        return ranges.get(self.FULL_TURN_JOINT) if ranges else None

    def _fold_roll(self, value: float) -> int:
        """A normalized roll goal -> raw counts, exactly as ConsoleSink._write_roll folds it."""
        lo, hi = self._roll_range()
        return int(round((value + 100.0) / 200.0 * (hi - lo) + lo)) % 4096

    def _guard_roll_wrap(self, goal, want, last, here, here_raw):
        """The roll servo takes the straight difference goal - present in 0..4095 (2026-12-31 00:10 UTC:
        goal raw 4083 at present 21 ran the wrist +4062 counts, the long way, at full speed, and the
        circle ramp set that up again every ~25 s). The circle ramp above may fold the goal across
        the wrap from the present — the short way for the console is a full-speed lap for the servo.
        Then: a plain hold (the torque-ON seed) is re-seeded on the present; a requested target is
        held at the last goal on the present's side (or the present) and recorded for the message.
        With `_roll_long_way` (the user asked for it) the goal ramps the long way in raw counts
        instead — that path never crosses the wrap. Returns the goal to send."""
        self._roll_wrap = None
        if here_raw is None or self._roll_range() is None:
            return goal
        here_raw = int(here_raw)
        want_raw = self._fold_roll(want)
        if abs(want_raw - here_raw) <= 2048:
            self._roll_long_way = False  # same side: the circle ramp is the servo's path from here
            return goal
        if self._hold_seed is not None and self._hold_seed.get(self.FULL_TURN_JOINT) == want:
            self.wanted[self.FULL_TURN_JOINT] = here  # "hold" means where the arm is now
            self._hold_seed = None
            return here
        if self._roll_long_way:
            step = self._roll_step_raw(want_raw - here_raw, here_raw)
            if abs(step) < 1:
                self._roll_long_way = False
            goal_raw = here_raw + step
            return here + self._circle((goal_raw - here_raw) / (self._roll_range()[1] - self._roll_range()[0]) * 200.0)
        last_raw = self._fold_roll(last) if last is not None else None
        if last is not None and abs(last_raw - here_raw) <= 2048:
            hold = last
        else:
            hold = here
        self._roll_wrap = {"here": here_raw, "want": want_raw, "hold": self._fold_roll(hold)}
        return hold

    def roll_long_way(self):
        """The user asked for the long way round to a roll target that lies across the raw wrap
        (the servo cannot take the short way): the goal then ramps in raw counts, never crossing
        0/4095, until the roll arrives."""
        with self._lock:
            if not self._roll_wrap:
                raise ValueError("wrist_roll の目標は折り返し点をまたいでいません")
            self._roll_long_way = True
            if self.error and self.error.startswith("wrist_roll の目標"):
                self.error = None

    def _roll_step_raw(self, delta_raw, here_raw):
        """One tick of the long way: `lead` counts toward the target, never past 0/4095."""
        lo, hi = self._roll_range()
        lead = max(self._lead_cap(self.FULL_TURN_JOINT), self._speed_units(self.FULL_TURN_JOINT)) / 200.0 * (hi - lo)
        step = max(-lead, min(lead, delta_raw))
        goal_raw = min(max(here_raw + step, lo), hi)
        return goal_raw - here_raw

    @staticmethod
    def _circle(error: float) -> float:
        """An error in normalized units folded to +-100 (one turn = 200 units): shortest way round."""
        return (error + 100.0) % 200.0 - 100.0

    def _distance(self, joint: str, a: float, b: float) -> float:
        return abs(self._circle(a - b)) if joint == "wrist_roll" else abs(a - b)

    def _freeze(self):
        """Drop every goal: nothing is sent and the servos keep their last one (a resume
        restarts the ramp from the present pose)."""
        self.targets = None
        self.wanted = None
        self._roll_wrap = None
        self._roll_long_way = False
        self._hold_seed = None
        self._stage_queue = []
        self._deferred = {}

    def tick(self):
        """One control tick: sample a running hand range recording, watch the
        supply voltage, then ramp the goals toward the wanted values and send them
        while torque is on and armed."""
        self._sample_recording()
        self._voltage_guard()
        self._temperature_guard()
        with self._lock:
            active = self.connected and self.torque and not self.estop
            eligible = active and self.wanted is not None
        if not eligible:
            if active:
                self._hold_tick()  # frozen by the voltage guard or after an outage
            return
        try:
            present_norm, present_raw = self._read_present()
            with self._lock:
                targets = self._ramped(present_norm, present_raw)
                targets = self._floor_check(targets, present_norm, present_raw)
                fingers = dict(self.fingers)
            if (
                self._clearance_tick % 10 == 0
                and self.floor_guard is not None
                and self.floor_guard.active
                and all(present_raw.get(j) is not None for j in ARM_JOINTS)  # a half-read pose is no pose
            ):
                self.present_clearance_parts = self.floor_guard.parts_cm([present_raw[j] for j in ARM_JOINTS])
                self.present_clearance = min(self.present_clearance_parts)
            self._clearance_tick += 1
            sent_arm = self.sink.send_arm(targets)
            sent_fingers = self.sink.send_fingers(fingers)
        except Exception as exc:  # noqa: BLE001
            self._send_failed(exc)
            return
        with self._lock:
            if self.wanted is None:
                # a torque OFF or a freeze landed while this tick was sending: nothing to watch or
                # to advance (2027-01-01 09:57 UTC: this is what killed the control thread)
                self._log_tick({}, present_raw)
                return
            self._send_fail_streak = 0
            self._tick_crash_streak = 0
            if self.error and self.error.startswith("指令の送信に失敗しています"):
                self.error = None  # the streak is over
            if self._roll_wrap:
                w = self._roll_wrap
                self.error = (
                    f"wrist_roll の目標 (raw {w['want']}) は折り返し点 (0/4095) の向こう側にあります (現在 raw {w['here']}、"
                    f"遠回り 約 {abs(w['want'] - w['here']) / 4096 * 360:.0f}°)。サーボは折り返し点を越えて近い方向には"
                    "動けないので、roll は今の位置 (他の関節は通常どおり) で保持しています。手首を手で折り返し点の"
                    "こちら側へ回すか、スライダーで遠回りに回してください"
                )
            elif self.error and self.error.startswith("wrist_roll の目標"):
                self.error = None  # the roll is on its target's side again
            self.targets = targets
            self.last_sent = {"arm": sent_arm, "fingers": sent_fingers, "t": time.time()}
            self._watch_stall(present_norm)
            self._advance_stages(present_norm)
        if targets.get(self.FULL_TURN_JOINT) is not None:
            sent_arm = {**sent_arm, self.FULL_TURN_JOINT: targets[self.FULL_TURN_JOINT]}
        self._log_tick(sent_arm, present_raw)

    def _read_temperature_raw(self):
        if not hasattr(self.sink, "current_temperature"):
            return None
        try:
            return self.sink.current_temperature()
        except Exception:  # noqa: BLE001
            return None  # the bus is already complaining elsewhere

    def _read_temperature(self):
        """Per-servo temperature, filtered: a reading more than TEMP_JUMP_C above the previous one is a
        corrupted packet (a servo cannot heat that fast) unless it persists three reads, and the value
        acted upon is the median of the last three readings. 12:21 UTC: a single 97 degC reading on a
        33 degC servo cut the torque and the arm fell while it was being measured."""
        raw = self._read_temperature_raw()
        if not raw:
            return None
        out = {}
        for joint, value in raw.items():
            history = self._temp_history.setdefault(joint, [])
            if history and value - history[-1] > self.TEMP_JUMP_C:
                self._temp_jumps[joint] = self._temp_jumps.get(joint, 0) + 1
                if self._temp_jumps[joint] < 3:
                    value = history[-1]
            else:
                self._temp_jumps[joint] = 0
            history.append(int(value))
            del history[:-3]
            out[joint] = sorted(history)[(len(history) - 1) // 2]  # median; the lower one of two
        return out

    def _check_temperature(self):
        """Before the torque goes on: a servo still hot from a stall must cool down first (two reads
        in a row, so one corrupted packet only makes the user press again)."""
        hot = {}
        for attempt in (1, 2):
            temps = self._read_temperature() or {}
            hot = {name: t for name, t in temps.items() if t > self.temp_max_c}
            if not hot:
                return
            if attempt == 1:
                time.sleep(0.3)
        if hot:
            raise RuntimeError(
                f"サーボが高温です ({', '.join(f'{n} {t}°C' for n, t in hot.items())})。"
                f"{self.temp_max_c:.0f}°C 以下まで冷めてからトルク ON してください"
            )

    def _temperature_guard(self):
        """Like the voltage guard: a servo past temp_max_c stops moving (a stalled joint heats up
        fast), past temp_cut_c the torque is dropped."""
        with self._lock:
            active = self.connected and self.torque and not self.estop
        if not active:
            return
        now = time.monotonic()
        if now - self._last_temp_check < self.temp_check_period:
            return
        self._last_temp_check = now
        temps = self._read_temperature()
        if not temps:
            return
        hot = max(temps.items(), key=lambda item: item[1])
        with self._lock:
            if hot[1] > self.temp_cut_c:
                self.torque = False
                self._frozen_by_temp = False
                self.error = f"{hot[0]} が {hot[1]}°C になったのでトルクを切りました。冷めるのを待ってください"
                tripped = True
            elif hot[1] > self.temp_max_c:
                if self.wanted is not None:
                    self._freeze()
                    self._frozen_by_temp = True
                self.error = (
                    f"{hot[0]} が {hot[1]}°C です (上限 {self.temp_max_c:.0f}°C): 動きを止めてその場で保持しています。"
                    f"{self.temp_cut_c:.0f}°C でトルクを切ります"
                )
                return
            elif self._frozen_by_temp:
                self._frozen_by_temp = False
                self.error = (
                    f"サーボの温度が下がりました (最高 {hot[1]}°C)。腕はその場で保持しています（目標は解除済み）。"
                    "「ホームへ移動」やスライダーで再開できます"
                )
                return
            else:
                return
        if tripped:
            logger.warning("temperature guard tripped: %s %s degC", *hot)
            self._close_tick_log()
            try:
                if hasattr(self.sink, "torque_off"):
                    self.sink.torque_off()
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self.error += f"（さらに緊急トルクOFFも失敗: {exc}）"

    def _hold_tick(self):
        """Torque on, no goals (frozen): keep logging where the arm is, and notice when a bus
        that went silent answers again — reporting it, not resuming."""
        try:
            present, raw = self._read_present()
        except Exception:  # noqa: BLE001
            present, raw = None, None
        with self._lock:
            if present and self._outage:
                self._outage = False
                # the failure streak ends with a send that succeeds, not with a read: a console
                # bug that fails every send while the bus answers (2026-12-30 23:58 UTC) must not
                # look "recovered" every tick
                self.error = (
                    "通信が回復しました（読み取りは成功。送信は次の指令で確認されます）。腕はその場で保持しています"
                    "（目標は解除済み）。「ホームへ移動」やスライダーで再開してください。**トルク OFF は手で支えてから**"
                )
        self._log_tick({}, raw)

    def _send_failed(self, exc):
        """A failed send never cuts the torque: the servos keep their last goal (at most a lead ahead
        of the arm), and a console that goes limp drops the arm wherever it is. After
        SEND_OUTAGE_TICKS the goals are dropped (nothing moves by itself when the bus returns), after
        SEND_FAIL_GRACE_TICKS the message turns into the instruction to support the arm before
        switching the torque off by hand. Heat and a collapsed supply are the only automatic cuts."""
        with self._lock:
            self._send_fail_streak += 1
            streak = self._send_fail_streak
            if streak >= self.SEND_OUTAGE_TICKS and not self._outage:
                self._outage = True
                self._freeze()
                logger.error("send failed %d ticks in a row: dropping the goals", streak)
            if streak >= self.SEND_FAIL_GRACE_TICKS:
                # the servos keep their last goal: keep the torque, but nothing moves again by
                # itself when the bus returns
                self.error = (
                    f"指令の送信に {streak} 回連続で失敗しています: {exc} — トルクは切っていません。"
                    "サーボは最後の指令を保持、目標は解除済みです。通信が回復したら「ホームへ移動」で再開できます"
                    "（送信エラーが続くならコンソールを再起動）。**腕が落ちるので、手で支えてから「トルク OFF」を押してください**"
                )
            elif self._outage:
                self.error = (
                    f"通信が途絶しています（{streak} 回連続で失敗）: {exc} — サーボは最後の指令を保持、"
                    "目標は解除済みです。回復しても自動では動きません。**腕は持ち上がったままなので、"
                    "トルク OFF は手で支えてから**"
                )
            else:
                if streak == 1:
                    logger.warning("send failed, holding the last goal and retrying: %s", exc)
                self.error = (
                    f"指令の送信に失敗しています（{streak} 回目。サーボは最後の指令を保持、再試行中）: {exc}"
                )

    def _voltage_guard(self):
        """React to a supply that sags below VOLT_MIN_V while running.

        Holding a pose needs far less current than moving it, and a sag that the motion caused
        usually goes away once it stops — so after `volt_guard_s` of low voltage the arm *freezes*
        (nothing new is sent, the servos hold their last goal) and only after `volt_cut_s` the
        torque is cut (`arm_load_log.py`'s GUARD rule, 10.5 V). Cutting at the first sag dropped
        many a half-raised arm (F-20261230-01)."""
        with self._lock:
            active = self.connected and self.torque and not self.estop
        if not active or not hasattr(self.sink, "current_voltage"):
            return
        now = time.monotonic()
        if now - self._last_volt_check < self.volt_check_period:
            return
        self._last_volt_check = now
        try:
            volts = self.sink.current_voltage()
        except Exception:  # noqa: BLE001
            return  # bus already dead: the send below reports it
        lowest = min(volts.values(), default=None)
        tripped, lowest_v = False, None
        with self._lock:
            if lowest is not None and lowest < ConsoleSink.VOLT_MIN_V:
                lowest_v = lowest
                if self._low_volt_since is None:
                    self._low_volt_since = now
                low_for = now - self._low_volt_since
                if low_for >= self.volt_cut_s:
                    self._low_volt_since = None
                    self.torque = False
                    self.error = (
                        f"電圧低下を検出（最低 {lowest}V < {ConsoleSink.VOLT_MIN_V}V が "
                        f"{self.volt_cut_s:.1f} 秒継続）したのでトルクを切りました。"
                        "電源の容量を確認してください"
                    )
                    tripped = True
                elif low_for >= self.volt_guard_s and self.wanted is not None:
                    self._freeze()  # the servos hold their last goal
                    self._frozen_by_voltage = True
                    self.error = (
                        f"電圧低下を検出（最低 {lowest}V < {ConsoleSink.VOLT_MIN_V}V）: 動きを止めてその場で保持しています。"
                        f"このまま {self.volt_cut_s:.1f} 秒続くとトルクを切ります"
                    )
                    logger.warning("voltage sag to %.1f V: freezing in place", lowest)
            else:
                recovered = self._frozen_by_voltage
                self._low_volt_since = None
                self._frozen_by_voltage = False
                if recovered and self.error and self.error.startswith("電圧低下を検出"):
                    self.error = (
                        "電圧が回復しました。腕はその場で保持しています（目標は解除済み）。"
                        "「ホームへ移動」やスライダーで再開できます"
                    )
        if tripped:
            logger.warning("voltage guard tripped at %.1f V: dropping torque", lowest_v)
            self._close_tick_log()
            try:
                if hasattr(self.sink, "torque_off"):
                    self.sink.torque_off()
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self.error += f"（さらに緊急トルクOFFも失敗: {exc}）"

    def _sample_recording(self):
        """Track the extremes of the joint being recorded (called every tick)."""
        with self._lock:
            joint = self._recording_joint
        if joint is None:
            return
        try:
            if hasattr(self.sink, "current_present"):
                norm, raw = self.sink.current_present()
            else:
                norm, raw = self.sink.current_joints(), None
        except Exception:  # noqa: BLE001
            logger.warning("range recording: present read failed", exc_info=True)
            return
        value = float(norm[joint])
        raw_value = (raw or {}).get(joint)
        with self._lock:
            rec = self._recording
            if rec is None:
                return
            if rec["min"] is None or value < rec["min"]:
                rec["min"] = value
                if raw_value is not None:
                    rec["raw_min"] = int(raw_value)
            if rec["max"] is None or value > rec["max"]:
                rec["max"] = value
                if raw_value is not None:
                    rec["raw_max"] = int(raw_value)


def load_pose_fk(model_dir: Path, sink):
    """The pose readout of the real arm: numpy kinematics from the cache, with the counts->angle
    table moved into the connected servos' homing frame. Returns (PoseFk, error): one of them is
    None — a missing model never stops the console, it only leaves the FK column empty."""
    try:
        import pose_fk  # numpy only; MuJoCo is not loaded in this process

        robot = getattr(sink, "robot", None)
        calibration = getattr(getattr(robot, "bus", None), "calibration", None)
        if not calibration:
            return None, "ロボットが接続されていないため FK は使えません"
        homing = {j: int(calibration[j].homing_offset) for j in ARM_JOINTS}
        limits = {j: (int(calibration[j].range_min), int(calibration[j].range_max)) for j in ARM_JOINTS}
        mount = json.loads((model_dir / "mount.json").read_text(encoding="utf-8"))
        return pose_fk.PoseFk.load(HERE / "pose_fk_cache.json", mount, homing, limits, cache_dir=model_dir), None
    except Exception as exc:  # noqa: BLE001
        logger.warning("pose FK unavailable: %s", exc)
        return None, f"FK を読み込めません: {exc}"


def control_loop(console: ConsoleState, stop: threading.Event, hz: float):
    """The control thread. A tick that raises must not end it: with the thread gone the page still
    switches the torque on, and then nothing is sent and no guard runs (2027-01-01 09:57 UTC,
    `ConsoleState.tick_crashed`). The heartbeat it stamps lets `torque_on` refuse while it is down."""
    period = 1.0 / hz
    next_t = time.perf_counter()
    while not stop.is_set():
        console.last_tick_monotonic = time.monotonic()
        console.loop_started = True
        try:
            console.tick()
        except Exception as exc:  # noqa: BLE001
            console.tick_crashed(exc)
        next_t += period
        delay = next_t - time.perf_counter()
        if delay > 0:
            stop.wait(delay)
        else:
            next_t = time.perf_counter()  # fell behind; do not accumulate


# -- HTTP ------------------------------------------------------------------


def create_app(console: ConsoleState, camera: CameraStream | None, web_dir: Path = WEB_DIR) -> web.Application:
    async def index(request):
        return web.FileResponse(web_dir / "index.html", headers={"Cache-Control": "no-store"})

    async def api_state(request):
        return web.json_response(console.snapshot(camera_available=bool(camera and camera.available)))

    async def api_action(request):
        try:
            data = await request.json()
        except ValueError:
            return web.json_response({"error": "JSON を解析できません"}, status=400)
        try:
            console.set_action(arm=data.get("arm"), fingers=data.get("fingers"), arm_raw=data.get("arm_raw"))
        except (ValueError, LimitsError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response({"ok": True, "arm": console.wanted, "fingers": console.fingers})

    async def api_torque(request):
        try:
            data = await request.json()
        except ValueError:
            return web.json_response({"error": "JSON を解析できません"}, status=400)
        try:
            if data.get("on"):
                console.torque_on()
            else:
                console.torque_off()
        except RuntimeError as exc:
            return web.json_response({"error": str(exc)}, status=409)
        return web.json_response({"ok": True, "torque": console.torque})

    async def api_speed_get(request):
        return web.json_response(
            {"speed": console.speed, "range": list(ConsoleState.SPEED_RANGE), "deg_s": console.speed_deg_s()}
        )

    async def api_speed_post(request):
        try:
            data = await request.json()
        except ValueError:
            return web.json_response({"error": "JSON を解析できません"}, status=400)
        try:
            speed = console.set_speed(data.get("speed"))
        except (TypeError, ValueError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response({"ok": True, "speed": speed, "deg_s": console.speed_deg_s()})

    async def api_servo_post(request):
        """Change the P gain override while running ({"p_gain": {"shoulder_lift": 32}} or null to drop it)."""
        try:
            data = await request.json()
        except ValueError:
            return web.json_response({"error": "JSON を解析できません"}, status=400)
        try:
            gains = await asyncio.get_running_loop().run_in_executor(None, console.set_p_gain, data.get("p_gain"))
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except Exception as exc:  # noqa: BLE001
            return web.json_response({"error": str(exc)}, status=409)
        return web.json_response({"ok": True, "servo_p_gain": gains})

    async def api_servo(request):
        """What the arm's position loop runs with — on request only, it is a dozen bus reads."""
        try:
            settings = await asyncio.get_running_loop().run_in_executor(None, console.servo_settings)
        except Exception as exc:  # noqa: BLE001
            return web.json_response({"error": str(exc)}, status=409)
        return web.json_response({"servo": settings})

    async def api_home_measure(request):
        try:
            data = await request.json()
        except ValueError:
            return web.json_response({"error": "JSON を解析できません"}, status=400)
        try:
            result = console.home_measure(data.get("part"), data.get("cm"))
        except (TypeError, ValueError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except (RuntimeError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=409)
        return web.json_response({"ok": True, "measure": result})

    async def api_home(request):
        try:
            data = await request.json()
        except ValueError:
            return web.json_response({"error": "JSON を解析できません"}, status=400)
        action = data.get("action")
        try:
            if action == "move":
                console.home_move()
            elif action == "save":
                console.home_save()
            else:
                raise ValueError("action は move か save です")
        except (RuntimeError, ValueError) as exc:
            return web.json_response({"error": str(exc)}, status=409)
        return web.json_response({"ok": True, "action": action, "home": load_home_pose()})

    async def api_roll(request):
        try:
            data = await request.json()
        except ValueError:
            return web.json_response({"error": "JSON を解析できません"}, status=400)
        try:
            if data.get("long_way"):
                console.roll_long_way()
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=409)
        return web.json_response({"ok": True, "roll_wrap": console._roll_wrap, "roll_long_way": console._roll_long_way})

    async def api_park(request):
        try:
            data = await request.json()
        except ValueError:
            return web.json_response({"error": "JSON を解析できません"}, status=400)
        action = data.get("action")
        try:
            if action == "move":
                console.park_move()
            elif action == "save":
                console.park_save()
            else:
                raise ValueError("action は move か save です")
        except (RuntimeError, ValueError) as exc:
            return web.json_response({"error": str(exc)}, status=409)
        return web.json_response({"ok": True, "action": action, "park": load_park_pose()})

    async def api_estop(request):
        console.trigger_estop()
        return web.json_response({"ok": True, "estop": True, "torque": False})

    async def api_estop_clear(request):
        console.clear_estop()
        return web.json_response({"ok": True, "estop": False, "torque": False})

    async def api_limits_get(request):
        return web.json_response({"limits": console.limits.as_dict(), "path": str(console.limits.path)})

    async def api_limits_post(request):
        try:
            data = await request.json()
        except ValueError:
            return web.json_response({"error": "JSON を解析できません"}, status=400)
        stored = data.get("limits") or {}
        try:
            for joint, entry in stored.items():
                console.limits.update(joint, entry.get("min"), entry.get("max"))
            console.limits.save()
        except (LimitsError, TypeError, ValueError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response({"ok": True, "limits": console.limits.as_dict()})

    async def api_limits_capture(request):
        try:
            data = await request.json()
        except ValueError:
            return web.json_response({"error": "JSON を解析できません"}, status=400)
        try:
            _entry, chosen = console.capture_limit(data.get("joint"), data.get("endpoint"))
        except LimitsError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except RuntimeError as exc:
            return web.json_response({"error": str(exc)}, status=409)
        return web.json_response(
            {
                "ok": True,
                "joint": data.get("joint"),
                "chosen": chosen,
                "swapped": chosen != data.get("endpoint"),
                "limits": console.limits.as_dict(),
            }
        )

    async def api_limits_record(request):
        try:
            data = await request.json()
        except ValueError:
            return web.json_response({"error": "JSON を解析できません"}, status=400)
        action = data.get("action")
        try:
            if action == "start":
                console.record_start(data.get("joint"))
                return web.json_response({"ok": True, "recording": data.get("joint")})
            if action == "stop":
                console.record_stop(data.get("joint"))
                return web.json_response(
                    {"ok": True, "recording": None, "limits": console.limits.as_dict()}
                )
        except LimitsError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except RuntimeError as exc:
            return web.json_response({"error": str(exc)}, status=409)
        return web.json_response({"error": "action は start か stop です"}, status=400)

    async def camera_mjpeg(request):
        if camera is None:
            return web.json_response({"error": "camera disabled"}, status=404)
        response = web.StreamResponse(
            status=200,
            reason="OK",
            headers={
                "Content-Type": "multipart/x-mixed-replace; boundary=frame",
                "Cache-Control": "no-cache, private",
                "Pragma": "no-cache",
            },
        )
        await response.prepare(request)
        try:
            while True:
                jpeg = camera.latest()
                if jpeg is not None:
                    await response.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"
                    )
                await asyncio.sleep(1.0 / max(camera.fps, 1.0))
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        return response

    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_static("/static/", str(web_dir))
    app.router.add_get("/api/state", api_state)
    app.router.add_post("/api/action", api_action)
    app.router.add_post("/api/torque", api_torque)
    app.router.add_get("/api/speed", api_speed_get)
    app.router.add_get("/api/servo", api_servo)
    app.router.add_post("/api/servo", api_servo_post)
    app.router.add_post("/api/speed", api_speed_post)
    app.router.add_post("/api/home/measure", api_home_measure)
    app.router.add_post("/api/home", api_home)
    app.router.add_post("/api/park", api_park)
    app.router.add_post("/api/roll", api_roll)
    app.router.add_post("/api/estop", api_estop)
    app.router.add_post("/api/estop/clear", api_estop_clear)
    app.router.add_get("/api/limits", api_limits_get)
    app.router.add_post("/api/limits", api_limits_post)
    app.router.add_post("/api/limits/capture", api_limits_capture)
    app.router.add_post("/api/limits/record", api_limits_record)
    app.router.add_get("/camera.mjpg", camera_mjpeg)
    return app


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", choices=("none", REAL_ROBOT), default="none", help="none = dry run")
    parser.add_argument("--arm-port", help="arm serial by-id path (real robot)")
    parser.add_argument("--hand-port", help="hand serial by-id path (real robot)")
    parser.add_argument(
        "--release-hand",
        action="store_true",
        help="real robot only: close the hand's serial port after connecting and stop driving the "
        "fingers, so a recording tool (hand_load_log) can own the hand bus. The arm keeps ticking "
        "under the console's guards; finger commands are refused",
    )
    parser.add_argument("--robot-id", default=hand_teleop_robot_io.ROBOT_ID, help="calibration file id")
    parser.add_argument("--wrist-layout", choices=("stock", "wrist_sts3250"), default="stock")
    parser.add_argument(
        "--max-relative-target",
        type=float,
        default=2.0,
        help="the fork's lead cap in normalized units. For the real robot the console replaces it after connecting with "
        "its own count-based lead per joint (REF_COUNTS_PER_UNIT), so a floor box cannot shrink it. Not a speed "
        "limit: the speed is the console's ramp (--speed)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=ConsoleState.DEFAULT_SPEED,
        help="goal speed in normalized units per tick: how far each goal moves per control tick toward what was asked "
        "(default 0.5 = about 16 deg/s on the shoulder at 30 Hz; the browser can change it)",
    )
    parser.add_argument(
        "--servo-speed-cap",
        nargs="?",
        const="auto",
        default=None,
        metavar="N",
        help="Goal_Velocity on the arm servos while the torque is on: they limit their own speed with full torque, "
        "and the lead cap rises to 4 units. Without N it follows the speed selector (15 steps/s per LSB, measured "
        "2026-12-30); N sets a raw value instead",
    )
    parser.add_argument(
        "--auto-home",
        action="store_true",
        help="torque ON goes to the stored home pose (config/home_pose.json) instead of holding the present pose — "
        "at --speed, like every other motion",
    )
    parser.add_argument("--camera", default="/dev/video0", help="V4L2 device for the MJPEG stream")
    parser.add_argument("--no-camera", action="store_true")
    parser.add_argument("--camera-fps", type=float, default=15.0)
    parser.add_argument("--control-hz", type=float, default=30.0)
    # 実機で検証済みのモデル (sim2rl ba5b64b を fk_model/ に展開したもの) があればそれを使う。
    # sim2rl の HEAD は RL 用に取付の向きや表を変えるので、床避けの FK に無検証の変更を効かせない
    # (2027-01-01)。詳しくは hand_teleop/retarget/sim2rl_kin.py の DEFAULT_ROBOT_DIR。
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=HERE / "fk_model"
        if (HERE / "fk_model" / "mount.json").is_file()
        else Path.home() / "robot" / "sim2rl" / "assets" / "robots" / "so102_amazing_hand",
        help="integrated model directory (mount.json) for the pose readout; the kinematics cache is rebuilt with build_pose_fk_cache.py when the model changes",
    )
    parser.add_argument(
        "--allow-no-floor-guard",
        action="store_true",
        help="let the torque on although the pose-dependent floor guard has no clearance data (the servos are on "
        "their full ranges then: nothing keeps the hand out of the floor). Only for a deliberate test",
    )
    parser.add_argument(
        "--allow-outside-range",
        action="store_true",
        help="let torque ON while a joint rests outside its calibrated range (held, then paced back at "
        "APPROACH_STEP per tick). Unverified with shrunk servo limits — keep the arm supported",
    )
    parser.add_argument(
        "--servo-p-gain",
        nargs="?",
        const="elbow_flex=32,shoulder_lift=32",
        default=None,
        metavar="P|joint=P,...",
        help="Position P gain of the arm servos while the torque is on (RAM, restored at torque OFF): a number "
        "for every joint, or joint=P pairs. Without a value: elbow_flex=32,shoulder_lift=32 (the servo default; "
        "the fork leaves 16, under which neither could lift the hand on 2026-12-30). Changeable live: POST /api/servo",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8791)
    return parser.parse_args(argv)


def parse_p_gain(text):
    """--servo-p-gain: None, a number for every joint, or 'joint=P' pairs -> what ConsoleSink takes."""
    if text is None:
        return None
    text = text.strip()
    if text.lstrip("+-").isdigit():
        return int(text)
    gains = {}
    for item in text.split(","):
        joint, _, value = item.partition("=")
        joint, value = joint.strip(), value.strip()
        if joint not in ARM_JOINTS or not value.isdigit() or not 1 <= int(value) <= 255:
            raise SystemExit(f"--servo-p-gain: '{item.strip()}' は 関節=1..255 の形で指定してください ({', '.join(ARM_JOINTS)})")
        gains[joint] = int(value)
    return gains


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)

    if args.robot == REAL_ROBOT:
        missing = [name for name, value in (("--arm-port", args.arm_port), ("--hand-port", args.hand_port)) if not value]
        if missing:
            raise SystemExit(f"--robot {REAL_ROBOT} needs {' and '.join(missing)}")
        # the console's own lead cap (ConsoleState.LEAD) applies first; the fork's clip only
        # matters when it is tighter, and a tight one stalls the arm (see LEAD)
        lead = ConsoleState.LEAD
        sink = ConsoleSink(
            args.arm_port, args.hand_port, max(args.max_relative_target, lead), args.robot_id, args.wrist_layout
        )
        sink.allow_outside_range = args.allow_outside_range
        allow_no_floor_guard = args.allow_no_floor_guard
        sink.servo_speed_cap = args.servo_speed_cap if args.servo_speed_cap in (None, "auto") else int(args.servo_speed_cap)
        sink.servo_p_gain = parse_p_gain(args.servo_p_gain)
    else:
        sink = hand_teleop_robot_io.NullSink(max_step=args.max_relative_target)
        allow_no_floor_guard = args.allow_no_floor_guard

    limits = Limits(ARM_JOINTS)
    console = ConsoleState(
        sink, limits, args.robot, auto_home=args.auto_home, speed=args.speed, control_hz=args.control_hz
    )
    console.allow_no_floor_guard = allow_no_floor_guard
    console.connect()
    if args.robot == REAL_ROBOT:
        console.fk, console.fk_error = load_pose_fk(args.model_dir, sink)
        if console.fk is not None:
            console.floor_guard = FloorGuard(console.fk)
            if console.floor_guard.active:
                logger.info(
                    "floor guard active: every goal is checked against a %.0f cm clearance%s",
                    console.floor_guard.margin_m * 100,
                    ", the hand at its lowest for any turn about the roll axis (its mount is not verified)"
                    if console.floor_guard.hand_any_roll
                    else "",
                )
            else:
                console.fk_error = "FK キャッシュに床クリアランスがありません (床避けは無効): local_tools/robot_console/build_pose_fk_cache.py を再実行してください"
            logger.info("goal speed %.2f/tick = %s deg/s", console.speed, {k: round(v, 1) for k, v in (console.speed_deg_s() or {}).items()})

    if args.release_hand:
        if args.robot != REAL_ROBOT:
            raise SystemExit("--release-hand は --robot so102_amazing_hand (実機) のときだけ使えます")
        if not console.connected:
            raise SystemExit("--release-hand: 接続に失敗したのでハンドのバスを解放できません (上の接続エラーを参照)")
        sink.release_hand()

    camera = None
    if not args.no_camera:
        camera = CameraStream(args.camera, fps=args.camera_fps)
        camera.start()

    stop = threading.Event()
    control = threading.Thread(target=control_loop, args=(console, stop, args.control_hz), name="control", daemon=True)
    control.start()

    app = create_app(console, camera)
    try:
        # short shutdown timeout: an open /camera.mjpg stream otherwise keeps the
        # process (and the camera device) for the 60 s default, so a quick
        # restart hits "address already in use"
        web.run_app(app, host=args.host, port=args.port, shutdown_timeout=2.0)
    finally:
        stop.set()
        if camera is not None:
            camera.stop()
        if console.connected:
            console.disconnect()


if __name__ == "__main__":
    main()
