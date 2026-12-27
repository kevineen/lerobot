#!/usr/bin/env python
"""Tweezer pick trial: the SO-102 + AmazingHand picks up the tweezers lying on the table, one trial at a time, and records it.

Stages -- both cameras, the joints and the fingers are recorded at every boundary:

    home -> hover -> descend -> pinch -> lift -> hold -> [label] -> lower -> release -> return

    hover, descend   the hand goes to the spot the tweezers are placed at, then lowers until the fingers foul
                     the table or the touch pose is reached (descend_bottom_guarded)
    pinch            the index and thumb pairs close on the tweezers (the middle and ring pairs too
                     when --close-middle / --close-ring are set: a pinch alone may not hold them)
    lift, hold       the wrist rises first (retract_wrist), then carry_climb raises the arm while pinched; the
                     hold is the moment a judge looks at
    lower, release   back down with the pinch held, then open: the tweezers drop onto the table
    return           the wrist rises again, then home: fingers left hanging would drag through the ground

The tweezers are placed by hand at the marked spot before each trial (Enter). A scripted pick only works
there; finding them elsewhere from the camera is a later step. On the real arm there is a second wait at
the pose itself, fingers open: the tweezers go between the index and thumb fingertips, Enter closes them.
While it waits, "2/3/4 with a signed angle" moves a joint (4-10 raises the wrist 10 deg) and it waits again,
so the pose is fitted with the hand where the tweezers are; --save-config then keeps what was adjusted.

Safety is that of finger_cycle_test.py: the arm is re-held where it stands if the torque was still on, torque
comes on after a 3 s countdown, only lift / elbow / wrist_flex are ever commanded, goals keep 60 counts off the
servos' position limits, a joint that rests on something stops being pushed, and an abort (sag, stall, over-temp,
under-voltage) walks the arm home and down to the start pose before the torque drops. Only Ctrl+C drops the
torque on the spot. Torque stays on while the script waits for Enter (q there ends the run the usual way).
Nothing else on the Pi may have the serial ports open (docs/07 in so101-lab).

Usage (from the fork root, ~/robot/lerobot-soarm-amazinghand):

    .venv/bin/python local_tools/tweezer_trial.py --rehearse                  # poses only, no pinch: find the spot
    .venv/bin/python local_tools/tweezer_trial.py --rehearse --close-middle 40 --close-ring 40 --settle-s 30
                                                                             # the same, held with the middle and
                                                                             # ring pairs closed: fit the hand to the tweezers
    .venv/bin/python local_tools/tweezer_trial.py --trials 10                 # trials, outcome typed on the keyboard
    .venv/bin/python local_tools/tweezer_trial.py --trials 10 --speed 2       # the same at twice the usual arm speed
    .venv/bin/python local_tools/tweezer_trial.py --hover-lift -150 --save-config local_tools/config/tweezer_pick.json
    .venv/bin/python local_tools/tweezer_trial.py --dry-run --trials 2 --label-auto success   # no hardware

Outcome keys: s success, r no_reach, g no_grasp, d slip (dropped on the way up), a disturb, u unlabeled.
Records: tweezer_record.py. `robot_node.py` runs the same TrialRunner under dora.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import re
import sys
import tempfile
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from lerobot.motors import MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus, OperatingMode
from lerobot.motors.so_arm102 import so102_motors

from arm_support_test import (
    DEFAULT_HAND_PORT,
    DEFAULT_PORT,
    HAND_MIDDLE,
    HAND_OPEN_SPEED,
    HAND_SERVO_IDS,
    JOINTS,
    LOG_DIR,
    RAISE_JOINTS,
    Abort,
    Hand,
    Sampler,
    clamp_goal,
    deg,
    deg2counts,
    rest,
)
import finger_cycle_test
from finger_cycle_test import (
    PINCH_SERVO_IDS,
    carry_climb,
    descend_bottom_guarded,
    pinch_sample,
    ramp_contact,
    staged_ramp,
)
from tweezer_record import OUTCOMES, Cameras, TrialRecorder

DEFAULT_HOME_FILE = Path(__file__).resolve().parent / "config" / "home_pose.json"
DEFAULT_OUT = LOG_DIR / "trials"
DEFAULT_TASK = "Pick up the tweezers from the table and hold them up."
#: Stable camera names (/dev/videoN changes on replug). D435 colour on the front, Innomaker U20CAM on the wrist.
#: The D435's colour stream is 2:1.3 index0 (2:1.0 index2 is the infrared stream; the odd indices and 2:1.0 index3
#: are metadata nodes and give no frame). Two identical Innomakers sit on the hub: 1.1.4.2 is the one at the hand.
#: Checked 2026-12-12 by taking a frame from every node; `--front` / `--wrist` override.
_BY_PATH = "/dev/v4l/by-path/platform-fd500000.pcie-pci-0000:01:00.0-usb-0"
DEFAULT_FRONT = _BY_PATH + ":2:1.3-video-index0"
DEFAULT_WRIST = _BY_PATH + ":1.1.4.2:1.0-video-index0"
PINCH_SPEEDS = [3.0, 3.0, 4.0, 4.0]  # as finger_cycle_test.py: index pair slower than the thumb pair
EXTRA_SERVO_IDS = [3, 4, 5, 6]  # the middle and ring pairs: closed along with the pinch when the pick needs them
EXTRA_SPEEDS = [3.0, 3.0, 4.0, 4.0]
LAB_STEP_COUNTS = finger_cycle_test.STEP_COUNTS  # 6 counts a cycle (about 10 deg/s): the speed its ramps were tuned at
LAB_CONTACT_ERR = finger_cycle_test.CONTACT_ERR  # 30 counts behind its goal: a joint rests on something
#: An adjustment typed at the place gate: a joint (2 lift, 3 elbow, 4 wrist; or l / e / w) and a signed angle.
TUNE_TOKEN = re.compile(r"(2|3|4|l|e|w)([+-]\d+(?:\.\d+)?)")
TUNE_JOINTS = {"2": "shoulder_lift", "l": "shoulder_lift", "3": "elbow_flex", "e": "elbow_flex", "4": "wrist_flex", "w": "wrist_flex"}
HOVER_PARAM = {"shoulder_lift": "hover_lift", "elbow_flex": "hover_elbow", "wrist_flex": "hover_wrist"}
FINGER_NAMES = [f"finger{i}" for i in HAND_SERVO_IDS]
PICK_STAGES = ("home", "hover", "descend", "pinch", "lift", "hold", "lower", "release", "return")
REHEARSE_STAGES = ("home", "hover", "descend", "return")
LABEL_KEYS = {"s": "success", "r": "no_reach", "g": "no_grasp", "d": "slip", "a": "disturb", "u": "unlabeled"}
LABEL_HELP = "s=success  r=no_reach  g=no_grasp  d=slip  a=disturb  u=unlabeled"


@dataclass
class TrialParams:
    """How the pick is shaped. Angles in degrees: from the recorded home pose, or from the hand's middle pose."""

    hover_elbow: float = 136.0  # elbow up (extend) from home: the front pose of finger_cycle_test.py
    hover_lift: float = -163.0  # lift from home (negative = forward-down)
    hover_wrist: float = 76.0  # wrist down from home
    touch_dlift: float = -8.0  # lift from the hover pose; contact stops the descent earlier
    ready_index: float = 0.0  # pre-pinch gap: index / thumb pairs from the middle pose
    ready_thumb: float = 0.0
    pinch_index: float = 40.0  # pinch: index / thumb pairs from the middle pose
    pinch_thumb: float = 40.0
    close_middle: float = 0.0  # servo pair 3, 4 (taken for the middle finger, by ID order) closes this far too; 0 = open
    close_ring: float = 0.0  # servo pair 5, 6 (taken for the ring finger), likewise
    retract_wrist: float = 60.0  # before the arm leaves the ground pose the wrist rises this far, so the fingers do
    # not drag on the ground while it moves; never above the wrist's home angle. 0 = off
    hold_s: float = 2.0  # held up, pinched: the moment a judge looks at
    settle_s: float = 1.0  # rest after each arm move
    speed: float = 1.0  # how fast the arm ramps, as a multiple of finger_cycle_test.py's speed (about 10 deg/s)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> TrialParams:
        known = {f.name for f in fields(cls)}
        unknown = sorted(k for k in data if k not in known and not k.startswith("_"))
        if unknown:
            raise ValueError(f"unknown trial parameter(s): {', '.join(unknown)}")
        params = cls(**{k: float(v) for k, v in data.items() if k in known})
        params.check()
        return params

    def check(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if not math.isfinite(value):
                raise ValueError(f"{f.name} must be a finite number, got {value!r}")
        if self.hold_s <= 0 or self.settle_s <= 0:
            raise ValueError("hold_s and settle_s must be positive")
        if not 0.25 <= self.speed <= 3.0:
            raise ValueError("speed must be between 0.25 and 3.0")

    @classmethod
    def load(cls, path) -> TrialParams:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path) -> None:
        text = json.dumps(self.to_dict(), indent=2) + "\n"
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text, encoding="utf-8")


def finger_present_deg(hand: Hand) -> list[float]:
    """The eight finger positions in degrees (the hand bus speaks radians)."""
    return [math.degrees(v) for v in hand.c.sync_read_present_position(HAND_SERVO_IDS)]


def set_speed(multiplier: float) -> None:
    """Scale how fast every arm ramp of finger_cycle_test.py moves (1.0 = the speed it was tuned at).

    The ramps read their step and their contact threshold from the module at every cycle, so this is all it takes;
    the file itself stays as it was. A joint lags further behind its goal the faster it goes: with the step doubled
    and the threshold untouched, the elbow held a steady 31 counts and the wrist 30 on 2026-12-12, so both were
    taken for contact and stopped short. The threshold therefore grows with the speed, and a real contact is
    noticed after twice the travel.
    """
    finger_cycle_test.STEP_COUNTS = max(1, round(LAB_STEP_COUNTS * multiplier))
    finger_cycle_test.CONTACT_ERR = round(LAB_CONTACT_ERR * multiplier)


def _fingers(values) -> dict:
    return {name: round(v, 2) for name, v in zip(FINGER_NAMES, values, strict=True)}


class StopSampler(Sampler):
    """The arm sampler with two additions: an abort request stops the arm, and the last cycle is kept for others to read."""

    def __init__(self, bus, csv_path, abort_event: threading.Event):
        super().__init__(bus, csv_path)
        self.abort_event = abort_event
        self.last = None  # (pos, load) of the most recent cycle

    def cycle(self, phase, goals, prev_pos, moving, stalls):
        if self.abort_event.is_set():
            raise Abort("abort requested")
        self.last = super().cycle(phase, goals, prev_pos, moving, stalls)
        return self.last


class Stopped(Abort):
    """The operator ended the trial at the gate before the pinch. Nothing went wrong, so it is no disturbance."""


class TrialRunner:
    """Drives the arm and the hand through trials and records them.

    The hardware comes in through `make_bus`, `make_hand` and `cameras`, so the same code runs on the real
    arm and on the simulated one (fake_hardware.py). Every method except `request_abort`, `state_payload` and
    `state_text` talks to the hardware, so call those from one thread only.
    """

    def __init__(
        self,
        params: TrialParams,
        *,
        make_bus,
        make_hand,
        cameras,
        out_dir=DEFAULT_OUT,
        task: str = DEFAULT_TASK,
        dry_run: bool = False,
        video: bool = True,
        home_file=DEFAULT_HOME_FILE,
        log_dir=LOG_DIR,
        clock=None,
    ) -> None:
        self.params = params
        self.make_bus, self.make_hand, self.cameras = make_bus, make_hand, cameras
        self.out_dir = Path(out_dir)
        self.task = task
        self.dry_run = dry_run
        self.video = video
        self.home_file = Path(home_file)
        self.log_dir = Path(log_dir)
        self.clock = clock  # () -> context manager that swaps in a virtual clock (dry run), or None
        self.abort_event = threading.Event()
        self.label_fn = None  # (record, reached_stage) -> None, or (outcome, note[, labeled_by])
        self.gate_fn = None  # optional: called with the record at the pose just before the pinch, fingers open.
        # The real arm waits there until the tweezers are set between the fingertips; what it returns is applied
        # as an adjustment (see tune), then it is asked again. An empty answer goes on to the pinch; Stopped ends.
        self.tuned = []  # the adjustments made at the place gate, as typed
        self.support_fn = None  # optional: called with the joints that could not be lowered, before the torque drops
        self.bus = self.hand = self.sampler = self.recorder = None
        self.goals = self.limits = self.start_pos = self.home_pose = None
        self.flog = self.fcsv = None
        self.finger_goals = dict(zip(HAND_SERVO_IDS, HAND_MIDDLE, strict=True))  # what the fingers were last told
        self.finger_reading = None  # (present_deg, err_deg) at the latest stage
        self.stage = "init"
        self.trials_run = 0
        self.outcomes: list[str] = []
        self.last_record = None
        self.closed = False

    # --- shapes ---------------------------------------------------------------------------------

    @property
    def _pinch_middle(self) -> list:
        return [HAND_MIDDLE[i] for i in (0, 1, 6, 7)]

    @property
    def ready(self) -> list:
        m, p = self._pinch_middle, self.params
        return [m[0] + p.ready_index, m[1] - p.ready_index, m[2] + p.ready_thumb, m[3] - p.ready_thumb]

    @property
    def pinch(self) -> list:
        m, p = self._pinch_middle, self.params
        return [m[0] + p.pinch_index, m[1] - p.pinch_index, m[2] + p.pinch_thumb, m[3] - p.pinch_thumb]

    @property
    def _extra_middle(self) -> list:
        return [HAND_MIDDLE[i] for i in (2, 3, 4, 5)]

    @property
    def extra_open(self) -> list:
        return list(self._extra_middle)

    @property
    def extra_closed(self) -> list:
        """The other two finger pairs, each closed from the middle pose (odd ID +, even ID -, as every pair)."""
        m, p = self._extra_middle, self.params
        return [m[0] + p.close_middle, m[1] - p.close_middle, m[2] + p.close_ring, m[3] - p.close_ring]

    @property
    def extra_needed(self) -> bool:
        return bool(self.params.close_middle or self.params.close_ring)

    def pose(self, dlift: float = 0.0) -> dict:
        """A spot over the table: the home pose plus the hover offsets, lift moved by dlift (clamped by the ramps).

        Only lift, elbow and wrist_flex: shoulder_pan and wrist_roll are never commanded.
        """
        p = self.params
        pose = {j: self.home_pose[j] for j in RAISE_JOINTS}
        pose["elbow_flex"] += deg2counts(p.hover_elbow)
        pose["shoulder_lift"] += deg2counts(p.hover_lift + dlift)
        pose["wrist_flex"] += deg2counts(p.hover_wrist)
        return pose

    # --- session --------------------------------------------------------------------------------

    def _clocked(self):
        return contextlib.nullcontext() if self.clock is None else self.clock()

    def setup(self) -> None:
        """Connect, home the arm, bring the fingers to the ready gap. Once; the torque stays on until close()."""
        with self._clocked():
            self._setup()

    def _setup(self) -> None:
        if self.closed:
            raise RuntimeError("this TrialRunner is closed")
        if self.sampler is not None:
            return
        set_speed(self.params.speed)
        recorded = json.loads(self.home_file.read_text(encoding="utf-8"))
        home_targets = {j: int(recorded[j]) for j in RAISE_JOINTS}

        bus = self.bus = self.make_bus()
        bus.connect()
        # If a previous run died with torque still on, the arm is being held right now: aim it at where it
        # stands and re-hold after the (unavoidably brief) reconfigure, instead of letting it flop.
        was_torqued = any(bus.sync_read("Torque_Enable", normalize=False).values())
        pos = bus.sync_read("Present_Position", normalize=False)
        if was_torqued:
            bus.sync_write("Goal_Position", pos, normalize=False)
        bus.disable_torque()
        for motor in bus.motors:
            bus.write("Operating_Mode", motor, OperatingMode.POSITION.value)
        if was_torqued:
            pos = bus.sync_read("Present_Position", normalize=False)
            bus.sync_write("Goal_Position", pos, normalize=False)
            bus.enable_torque()
            print("torque was already on -- re-holding where the arm stands", flush=True)
        self.limits = {
            m: (bus.read("Min_Position_Limit", m, normalize=False), bus.read("Max_Position_Limit", m, normalize=False))
            for m in bus.motors
        }
        pos = bus.sync_read("Present_Position", normalize=False)
        print("start pose (deg): " + "  ".join(f"{j}={deg(pos[j]):+.1f}" for j in JOINTS), flush=True)
        self.start_pos = dict(pos)

        tag = time.strftime("%Y%m%d_%H%M%S")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.sampler = StopSampler(bus, self.log_dir / f"tweezer_arm_{tag}.csv", self.abort_event)
        self.flog = open(self.log_dir / f"tweezer_fingers_{tag}.csv", "w", newline="")
        self.fcsv = csv.writer(self.flog)
        self.fcsv.writerow(["t", "pose", "cycle", "step", "worst_deg"] + [f"err_id{i}" for i in HAND_SERVO_IDS])
        print(f"logging to {self.sampler.f.name} and {self.flog.name}", flush=True)

        self.cameras.open()
        self.cameras.start()
        self.recorder = TrialRecorder(
            self.out_dir,
            self.cameras,
            session=("dryrun_" if self.dry_run else "") + tag,
            video=self.video,
        )
        self.recorder.write_session(
            {
                "task": self.task,
                "dry_run": self.dry_run,
                "params": self.params.to_dict(),
                "home_file": str(self.home_file),
                "home_targets": home_targets,
                "start_pose_counts": self.start_pos,
                "limits_counts": self.limits,
            }
        )
        print(f"recording to {self.recorder.dir}", flush=True)

        if not was_torqued:
            print("torque ON in 3 s -- keep a hand near the arm ...", flush=True)
            for i in (3, 2, 1):
                time.sleep(1)
                print(f"  {i}", flush=True)
        self.goals = dict(pos)
        bus.sync_write("Goal_Position", self.goals, normalize=False)
        bus.enable_torque()

        self.stage = "home"
        self.goals = staged_ramp(bus, home_targets, self.goals, self.limits, self.sampler, "home")
        rest(self.sampler, self.goals, 1.0, "home")
        self.home_pose = dict(self.goals)
        print("home pose (deg): " + "  ".join(f"{j}={deg(self.home_pose[j]):+.1f}" for j in JOINTS), flush=True)

        hand = self.hand = self.make_hand()
        hand.hold_present()
        hand.go([0.0] * 8, [HAND_OPEN_SPEED] * 8)
        rest(self.sampler, self.goals, 2.0, "hand_middle")
        self._set_fingers(self.ready, PINCH_SPEEDS)
        rest(self.sampler, self.goals, 2.0, "ready")
        self.stage = "ready"
        err = max(hand.errors_ids(PINCH_SERVO_IDS, self.ready))
        print(f"ready pose: max finger err {err:.1f} deg", flush=True)

    def _set_fingers(self, goals: list, speeds: list) -> None:
        self.hand.go_servos(PINCH_SERVO_IDS, goals, speeds)
        for i, g in zip(PINCH_SERVO_IDS, goals, strict=True):
            self.finger_goals[i] = g

    def _set_extra(self, goals: list, speeds: list) -> None:
        """Give goals to the other two finger pairs. They are not watched for fouling: closed fingers may rest on each other."""
        self.hand.go_servos(EXTRA_SERVO_IDS, goals, speeds)
        for i, g in zip(EXTRA_SERVO_IDS, goals, strict=True):
            self.finger_goals[i] = g

    def _close_extra(self) -> None:
        self._set_extra(self.extra_closed, EXTRA_SPEEDS)
        rest(self.sampler, self.goals, 2.0, "extra_close")

    def go_home(self) -> None:
        """Walk back to the recorded home pose."""
        with self._clocked():
            self._go_home()

    def tune(self, text: str) -> bool:
        """One adjustment typed at the place gate, e.g. "4-10": wrist_flex 10 deg up. False when it is not one.

        The joint ramps from where it is, and the hover offset of the trial parameters moves by what it really
        travelled, so the lower pose, the record and a saved config all carry the pose the pinch was made in.
        """
        match = TUNE_TOKEN.fullmatch(text.strip().lower())
        if not match:
            return False
        joint = TUNE_JOINTS[match[1]]
        before = self.goals[joint]
        target = before + deg2counts(float(match[2]))
        with self._clocked():
            self.goals = ramp_contact(self.bus, {joint: target}, self.goals, self.limits, self.sampler, "tune")
            rest(self.sampler, self.goals, 0.5, "tune")
        name = HOVER_PARAM[joint]
        moved = round(deg(self.goals[joint] - before), 1)  # whole counts: a tenth of a degree is finer than they are
        setattr(self.params, name, round(getattr(self.params, name) + moved, 1))
        self.tuned.append(text.strip().lower())
        print(f"  {joint} at {deg(self.goals[joint]):+.1f} deg ({name} {getattr(self.params, name):+.1f})", flush=True)
        return True

    def _retract_wrist(self, phase: str) -> None:
        """Raise the wrist before the arm leaves the ground pose.

        With the hand hanging down, the fingertips are on the ground: moving the arm from there (the climb with its
        elbow folds, the way home) drags them through it. The wrist goes up first, by retract_wrist degrees, and
        never past its home angle. Nothing to do when it is already up.
        """
        target = max(self.home_pose["wrist_flex"], self.goals["wrist_flex"] - deg2counts(self.params.retract_wrist))
        if target < self.goals["wrist_flex"] - 1:
            self.goals = ramp_contact(self.bus, {"wrist_flex": target}, self.goals, self.limits, self.sampler, phase)
            rest(self.sampler, self.goals, 0.5, phase)

    def _go_home(self) -> None:
        self._retract_wrist("return_wrist")  # the fingers come up first: they must not drag while the arm rises
        home = {j: self.home_pose[j] for j in RAISE_JOINTS}
        self.goals = staged_ramp(self.bus, home, self.goals, self.limits, self.sampler, "return")
        rest(self.sampler, self.goals, 1.0, "home_settle")
        self.stage = "home"

    def request_abort(self) -> None:
        """Ask the arm to stop at its next sampler cycle (thread-safe). The trial then ends the safe way."""
        self.abort_event.set()

    def close(self, *, lower: bool = True) -> None:
        """End the session: lower to the start pose (unless told not to), torque off, disconnect, close the files."""
        with self._clocked():
            self._close(lower)

    def _close(self, lower: bool) -> None:
        if self.closed:
            return
        self.closed = True
        self.abort_event.clear()  # a controlled lowering must get through the sampler
        try:
            if lower:
                self._lower_to_start()
        finally:
            try:
                if self.hand is not None:
                    self.hand.shutdown()
            except Exception as e:  # noqa: BLE001 -- the arm must still be shut down
                print(f"hand shutdown failed ({type(e).__name__}: {e})", flush=True)
            try:
                if self.bus is not None:
                    self.bus.disable_torque()
                    print("torque OFF -- the arm is limp, support it before letting go", flush=True)
                    self.bus.disconnect()
            except Exception as e:  # noqa: BLE001
                print(f"arm shutdown failed ({type(e).__name__}: {e})", flush=True)
            if self.sampler is not None:
                self.sampler.close()
            if self.flog is not None:
                self.flog.close()
            if self.recorder is not None:
                self.recorder.close()
            if self.cameras is not None:
                self.cameras.close()

    def _lower_to_start(self) -> None:
        """Lower lift/elbow/wrist gently back to the start pose, freezing on contact (as finger_cycle_test.py).

        At the speed finger_cycle_test.py was tuned at, whatever the session ran at: at twice that speed on
        2026-12-12 a lagging wrist was taken for contact twice on the way here, and the arm was not down when the
        torque went. A joint that stops short all the same gets one more try; if it is still short, support_fn is
        called before the torque drops, because the arm falls from wherever it is.
        """
        if not (self.sampler and self.start_pos and self.goals and self.limits):
            return
        aim = {j: clamp_goal(j, self.start_pos[j], self.limits) for j in RAISE_JOINTS}
        targets = {j: aim[j] for j in RAISE_JOINTS if abs(self.goals[j] - aim[j]) > 1}
        if not targets:
            return
        print("\nlowering to the start pose before cutting the torque ...", flush=True)
        set_speed(1.0)
        off = {}
        try:
            for attempt in (1, 2):
                self.goals = staged_ramp(self.bus, targets, self.goals, self.limits, self.sampler, "rest")
                rest(self.sampler, self.goals, 1.0, "rest")
                off = self._off_start_pose(aim)
                if not off:
                    break
                targets = {j: aim[j] for j in off}
                print(f"  stopped short{self._fmt_off(off)} -- trying once more", flush=True)
            self._report_start_pose(off)
        except (Abort, ConnectionError) as e:
            print(f"  lowering interrupted ({type(e).__name__}: {e}) -- dropping torque here", flush=True)
            return
        if off and self.support_fn is not None:
            self.support_fn(off)

    def _off_start_pose(self, aim: dict) -> dict:
        """How far (counts) each joint is from the pose the arm is to be put down in; only those more than 3 deg off."""
        pos = self.bus.sync_read("Present_Position", normalize=False)
        return {j: pos[j] - aim[j] for j in RAISE_JOINTS if abs(pos[j] - aim[j]) > deg2counts(3)}

    @staticmethod
    def _fmt_off(off: dict) -> str:
        return " (" + ", ".join(f"{j} {deg(d):+.1f} deg" for j, d in off.items()) + ")"

    def _report_start_pose(self, off: dict) -> None:
        """Say whether the arm really is where it is to be put down. A joint that stopped on the way is not held
        by the torque any more once it drops, so that must be said, not passed over."""
        if off:
            print("  NOT at the start pose" + self._fmt_off(off) + " -- it will drop when the torque goes", flush=True)
        else:
            print("  at the start pose -- safe to cut the torque", flush=True)

    # --- trials ---------------------------------------------------------------------------------

    def run_trial(self, rehearse: bool = False) -> dict:
        """One pick from the home pose and back (with `rehearse`: the poses only, no pinch).

        Raises Abort when the arm's safety stopped the trial; the arm is home and the record is written by then.
        """
        with self._clocked():
            return self._run_trial(rehearse)

    def _run_trial(self, rehearse: bool) -> dict:
        p = self.params
        number = self.trials_run + 1
        t0 = time.perf_counter()
        rec = self.recorder.begin_trial(number, self.task)
        print(f"\ntrial {number}{' (poses only)' if rehearse else ''}:", flush=True)
        hover, touch = self.pose(), self.pose(p.touch_dlift)
        aborted = stopped = None
        notes: list[str] = []
        try:
            self._stage(rec, "home", t0)
            self.goals = staged_ramp(self.bus, hover, self.goals, self.limits, self.sampler, "hover")
            if rehearse and self.extra_needed:
                self._close_extra()  # a rehearsal shows the hand as it grips, so the fit can be judged
            rest(self.sampler, self.goals, p.settle_s, "hover_settle")
            self._stage(rec, "hover", t0)
            self.goals = descend_bottom_guarded(
                self.bus, touch, self.goals, self.limits, self.sampler, self.hand, self.fcsv, "descend", self.ready
            )
            rest(self.sampler, self.goals, p.settle_s, "descend_settle")
            self._stage(rec, "descend", t0)
            if not rehearse and self.gate_fn is not None:
                while True:  # each answer moves a joint and is asked again; an empty one goes on to the pinch
                    command = self.gate_fn(rec)
                    if command in ("q", "quit", "abort"):
                        raise Stopped("operator ended it here")
                    if not command:
                        break
                    if not self.tune(command):
                        print(f"  not an adjustment: {command!r} (e.g. 4-10)", flush=True)
            if not rehearse:
                self._set_fingers(self.pinch, PINCH_SPEEDS)
                if self.extra_needed:
                    self._set_extra(self.extra_closed, EXTRA_SPEEDS)
                rest(self.sampler, self.goals, 2.0, "pinch")
                grip = pinch_sample(self.hand, self.pinch, self.fcsv, f"trial{number}", "pinch")
                self._stage(rec, "pinch", t0, extra={"grip_err_deg": round(grip, 1)})
                self._retract_wrist("lift_wrist")  # the hand comes up off the ground before the arm starts climbing
                top_lift = clamp_goal("shoulder_lift", 4096, self.limits)  # as high as the arm reaches
                fold_floor = self.pose()["elbow_flex"] - deg2counts(40)
                grip = carry_climb(
                    self.bus, top_lift, self.goals, self.limits, self.sampler, self.hand, self.pinch, self.fcsv,
                    "lift", fold_floor,
                )
                self._stage(rec, "lift", t0, extra={"grip_err_deg": round(grip, 1)})
                rest(self.sampler, self.goals, p.hold_s, "hold")
                grip = pinch_sample(self.hand, self.pinch, self.fcsv, f"trial{number}", "top")
                self._stage(rec, "hold", t0, extra={"grip_err_deg": round(grip, 1)})
        except Stopped as e:
            aborted, stopped = str(e), e
            print(f"\nstopped before the pinch: {aborted}", flush=True)
        except Abort as e:
            aborted = str(e)
            print(f"\nABORT during trial {number}: {aborted}", flush=True)

        reached = self.stage
        if aborted is not None:
            outcome, labeled_by = ("unlabeled" if stopped else "disturb"), None
            notes.append(f"{'stopped' if stopped else 'abort'}: {aborted}")
        elif rehearse:
            outcome, labeled_by = "unlabeled", None
            notes.append("poses only (rehearse)" + ("; other two finger pairs closed" if self.extra_needed else ""))
        else:
            outcome, labeled_by, note = parse_label(self.label_fn(rec, reached) if self.label_fn else None)
            if note:
                notes.append(note)

        # Put the tweezers back on the table before letting go, unless the safety already stopped the trial.
        if aborted is None and not rehearse:
            try:
                # The fingers hold the tweezers, so they cannot reach their pinch goals: take where they
                # are now as the reference, and only a change from there counts as fouling the ground.
                held = finger_present_deg(self.hand)
                reference = [held[i - 1] for i in PINCH_SERVO_IDS]
                self.goals = descend_bottom_guarded(
                    self.bus, self.pose(p.touch_dlift), self.goals, self.limits, self.sampler, self.hand, self.fcsv, "lower", reference
                )
                rest(self.sampler, self.goals, p.settle_s, "lower_settle")
                self._stage(rec, "lower", t0)
            except Abort as e:
                aborted = str(e)
                notes.append(f"abort while lowering: {aborted}")
                print(f"\nABORT while lowering: {aborted}", flush=True)
        if aborted is None:
            try:
                if not rehearse:
                    self._set_fingers(self.ready, [HAND_OPEN_SPEED] * 4)
                    self._set_extra(self.extra_open, [HAND_OPEN_SPEED] * 4)
                    rest(self.sampler, self.goals, 1.5, "release")
                    self._stage(rec, "release", t0)
                self._go_home()
                self._stage(rec, "return", t0)
            except Abort as e:
                aborted = str(e)
                notes.append(f"abort on the way home: {aborted}")
                print(f"\nABORT on the way home: {aborted}", flush=True)
        if aborted is not None:
            # Let go of whatever the fingers hold, then home as well as it goes; close() does the rest.
            self.abort_event.clear()
            try:
                self._set_fingers(self.ready, [HAND_OPEN_SPEED] * 4)
                self._set_extra(self.extra_open, [HAND_OPEN_SPEED] * 4)
                rest(self.sampler, self.goals, 1.5, "release")
                self._go_home()
            except (Abort, ConnectionError) as e:
                print(f"  could not walk home ({type(e).__name__}: {e})", flush=True)
        if self.tuned:
            notes.append("tuned at the gate: " + " ".join(self.tuned))

        record = rec.finish(
            outcome,
            labeled_by=labeled_by,
            reached_stage=reached,
            seconds=time.perf_counter() - t0,
            params=p.to_dict(),
            notes="; ".join(notes),
        )
        self.trials_run = number
        self.outcomes.append(outcome)
        self.last_record = record
        print(f"trial {number}: {outcome} (reached {reached}, {record['seconds']:.1f} s)", flush=True)
        if stopped is not None:
            raise stopped
        if aborted is not None:
            raise Abort(aborted)
        return record

    def _stage(self, rec, name: str, t0: float, *, extra: dict | None = None) -> None:
        self.stage = name
        rec.stage(name, time.perf_counter() - t0, self.readings(), extra=extra)
        print(f"  at {name}: " + "  ".join(f"{j[:6]}={deg(self.goals[j]):+.1f}" for j in RAISE_JOINTS), flush=True)

    def readings(self) -> dict:
        """The joints and the fingers right now. Reads the bus once: only from the thread that drives the arm."""
        if self.sampler is None or self.sampler.last is None:
            return {}
        pos, load = self.sampler.cycle(self.stage, self.goals, {}, False, {})
        present = finger_present_deg(self.hand)
        goals = [self.finger_goals[i] for i in HAND_SERVO_IDS]
        errors = [abs(a - b) for a, b in zip(present, goals, strict=True)]
        self.finger_reading = (present, errors)
        return {
            "goals_deg": {j: round(deg(self.goals[j]), 2) for j in JOINTS},
            "present_deg": {j: round(deg(pos[j]), 2) for j in JOINTS},
            "load_pct": {j: round(abs(load[j]) / 10.0, 1) for j in JOINTS},
            "finger_goals_deg": _fingers(goals),
            "finger_present_deg": _fingers(present),
            "finger_err_deg": _fingers(errors),
        }

    # --- for the dora node: no hardware access ---------------------------------------------------

    def state_payload(self) -> dict:
        """The inner `state` of sim2rl's sim/state message, built only from the last sampler cycle and stage."""
        last = self.sampler.last if self.sampler is not None else None
        joints = []
        for j in JOINTS:
            lo, hi = self.limits[j] if self.limits else (None, None)
            joints.append(
                {
                    "name": j,
                    "unit": "deg",
                    "position": None if last is None else round(deg(last[0][j]), 2),
                    "target": None if self.goals is None else round(deg(self.goals[j]), 2),
                    "lower": None if lo is None else round(deg(lo), 2),
                    "upper": None if hi is None else round(deg(hi), 2),
                }
            )
        fingers = []
        for i, name in enumerate(FINGER_NAMES):
            reading = self.finger_reading
            fingers.append(
                {
                    "name": name,
                    "unit": "deg",
                    "position": None if reading is None else round(reading[0][i], 2),
                    "target": round(self.finger_goals[i + 1], 2),
                    "err": None if reading is None else round(reading[1][i], 2),
                }
            )
        outcome = self.last_record["outcome"] if self.last_record else None
        return {
            "joints": joints,
            "fingers": fingers,
            "obs": [j["position"] for j in joints] + [f["position"] for f in fingers],  # 13: as collect_demos.py
            "ee_pos": None,  # no forward kinematics on this path
            "ee_goal": None,
            "ee_dist": None,
            "success": outcome == "success",
            "steps": self.sampler.cycles if self.sampler is not None else 0,
            "stage": self.stage,
            "trial": self.trials_run,
            "outcome": outcome,
            "armed": self.sampler is not None and not self.closed,
        }

    def state_text(self) -> str:
        """The joint table for a text-only decision agent, in the layout of sim2rl's RobotCommander.state_text."""
        state = self.state_payload()
        lines = ["Joints (position / target, deg):"]
        for j in state["joints"]:
            pos = "-" if j["position"] is None else f"{j['position']:.1f}"
            lines.append(f"{j['name']}: {pos}/{j['target']} [{j['lower']}..{j['upper']}]")
        fingers = ", ".join(f"{f['name']} {f['position']}/{f['target']}" for f in state["fingers"])
        lines.append(f"Fingers (position / target, deg): {fingers}")
        where = "dry-run" if self.dry_run else "real arm"
        lines.append(f"Stage: {state['stage']}. Trials: {state['trial']}, last outcome {state['outcome']} ({where}).")
        return "\n".join(lines)


def parse_label(answer) -> tuple[str, str | None, str]:
    """(outcome, labeled_by, note) from what a label function returned: None, an outcome, or (outcome, note[, by])."""
    if answer is None:
        return "unlabeled", None, ""
    outcome = answer[0] if isinstance(answer, tuple) else answer
    note = str(answer[1]) if isinstance(answer, tuple) and len(answer) > 1 else ""
    by = answer[2] if isinstance(answer, tuple) and len(answer) > 2 else "operator"
    if outcome == "unlabeled":
        return "unlabeled", None, ""
    if outcome not in OUTCOMES:
        return "unlabeled", None, f"invalid label {answer!r}"
    return outcome, str(by), note


def keyboard_label(rec, reached_stage: str):
    """Ask the operator for the outcome: a key, then any free-text note. An unknown key asks again."""
    while True:
        try:
            answer = input(f"  [trial {rec.number}] 判定 ({LABEL_HELP}) → ").strip()
        except EOFError:
            return None
        if not answer:
            continue
        key, _, note = answer.partition(" ")
        outcome = LABEL_KEYS.get(key.lower())
        if outcome is None:
            print(f"  unknown key '{key}' -- {LABEL_HELP}", flush=True)
            continue
        return outcome, note.strip(), "operator"


def keyboard_place_gate(rec):
    """One turn at the pose before the pinch, fingers open.

    An adjustment ("4-10": wrist_flex 10 deg up; 2 is the lift, 3 the elbow) moves that joint and is asked again,
    so the pose can be fitted to the tweezers while the arm holds it. Enter closes the fingers; q / quit / abort
    ends the trial there.
    """
    try:
        return input(
            f"\n  [trial {rec.number}] ピンセットを指の間に置いたら Enter → つかむ"
            "（姿勢調整: 2/3/4 に ±度数、例 4-10 = 手首を 10° 上げる。中止は q）→ "
        ).strip().lower()
    except EOFError:
        raise Stopped("no confirmation (stdin is closed)") from None


def keyboard_support(off):
    """The arm could not be lowered all the way: it drops when the torque goes, so wait until somebody holds it."""
    try:
        input("  腕を支えてください。支えたら Enter → （トルク OFF になります）→ ")
    except EOFError:
        pass  # nobody there to hold it: nothing else is left to do


def make_runner(args) -> TrialRunner:
    """The runner for a CLI run: simulated hardware with --dry-run, the real arm otherwise."""
    overrides = {
        name: getattr(args, name)
        for name in (
            "hover_elbow", "hover_lift", "hover_wrist", "touch_dlift", "ready_index", "ready_thumb",
            "pinch_index", "pinch_thumb", "close_middle", "close_ring", "retract_wrist", "hold_s", "settle_s", "speed",
        )
        if getattr(args, name) is not None
    }
    params = TrialParams.load(args.config) if args.config else TrialParams()
    for name, value in overrides.items():
        setattr(params, name, value)
    params.check()

    if args.dry_run:
        import fake_hardware

        scratch = Path(args.out or Path(tempfile.gettempdir()) / "tweezer_trial_dryrun")
        return fake_hardware.make_runner(
            params,
            scratch,
            home_file=args.home_file,
            video=not args.no_video,
            realtime=args.realtime,
            touch_at=args.sim_touch_at,
        )

    cameras = Cameras({"front": args.front, "wrist": args.wrist})
    return TrialRunner(
        params,
        make_bus=lambda: FeetechMotorsBus(
            port=args.port, motors=so102_motors(MotorNormMode.DEGREES, with_gripper=False), calibration=None
        ),
        make_hand=lambda: Hand(args.hand_port),
        cameras=cameras,
        out_dir=args.out or DEFAULT_OUT,
        home_file=args.home_file,
        video=not args.no_video,
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("port", nargs="?", default=DEFAULT_PORT)
    ap.add_argument("--hand-port", default=DEFAULT_HAND_PORT)
    ap.add_argument("--front", default=DEFAULT_FRONT, help="front camera (RealSense colour), a stable by-path name")
    ap.add_argument("--wrist", default=DEFAULT_WRIST, help="wrist camera (Innomaker), a stable by-path name")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--rehearse", action="store_true", help="visit the poses only: no pinch, no label")
    ap.add_argument("--home-file", default=str(DEFAULT_HOME_FILE), metavar="JSON")
    ap.add_argument("--config", default=None, metavar="JSON", help="trial parameters saved earlier")
    ap.add_argument("--save-config", default=None, metavar="JSON", help="write the parameters here before the run")
    ap.add_argument("--out", default=None, help="session directory root (default local_tools/logs/trials)")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--gate", action="store_true", help="wait for Enter before each trial also in a dry run")
    ap.add_argument("--label-auto", default=None, metavar="OUTCOME", help="label every trial like this, no prompt")
    ap.add_argument("--dry-run", action="store_true", help="simulated arm, hand and cameras; no serial port")
    ap.add_argument("--realtime", action="store_true", help="dry run at the speed of the real arm")
    ap.add_argument(
        "--sim-touch-at",
        type=float,
        default=None,
        metavar="LIFT",
        help="dry run: the table is where shoulder_lift counts fall below this (the fingers are pushed open)",
    )
    for name in (
        "hover_elbow", "hover_lift", "hover_wrist", "touch_dlift", "ready_index", "ready_thumb",
        "pinch_index", "pinch_thumb", "close_middle", "close_ring", "retract_wrist", "hold_s", "settle_s", "speed",
    ):
        ap.add_argument(f"--{name.replace('_', '-')}", type=float, default=None)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    runner = make_runner(args)
    if args.save_config:
        runner.params.save(args.save_config)
        print(f"saved the trial parameters to {args.save_config}", flush=True)
    runner.label_fn = (lambda rec, reached: (args.label_auto, "")) if args.label_auto else keyboard_label
    gate = args.gate or not args.dry_run  # a dry run does not wait for Enter unless asked
    runner.gate_fn = keyboard_place_gate if (gate and not args.rehearse) else None
    runner.support_fn = keyboard_support if gate else None
    if not args.dry_run:
        print("Real arm. Nothing else on this Pi may have the serial ports open (LeLab, Web Remote, hand_teleop).")
        print("Keep a hand near the arm: it goes limp when the torque drops.", flush=True)
    status = 0
    drop_now = False
    try:
        runner.setup()
        for n in range(1, args.trials + 1):
            if gate:
                what = "ピンセットを置かなくてよい" if args.rehearse else "ピンセットを所定の位置に置いたら"
                try:
                    answer = input(f"\n[{n}/{args.trials}] {what} Enter → （中止するには q）").strip().lower()
                except EOFError:  # nobody can confirm (stdin is closed): end here, not with an unasked trial
                    print("\nno confirmation -- ending without this trial", flush=True)
                    break
                if answer in ("q", "quit", "abort"):  # the operator steps back: put the arm down the usual way
                    print("\nending here", flush=True)
                    break
            runner.run_trial(rehearse=args.rehearse)
    except Stopped as e:
        print(f"\nstopped: {e}", flush=True)
    except Abort as e:
        print(f"\nABORT: {e}", flush=True)
        status = 1
    except KeyboardInterrupt:
        print("\ninterrupted -- dropping torque now", flush=True)
        drop_now = True
        status = 130
    except Exception as e:  # noqa: BLE001 -- even on a bug, put the arm down before quitting
        print(f"\nERROR: {type(e).__name__}: {e}", flush=True)
        status = 1
    finally:
        runner.close(lower=not drop_now)
    if args.save_config and runner.tuned:  # the pose the pinch was made in, for the next run
        runner.params.save(args.save_config)
        print(f"saved the tuned parameters to {args.save_config}", flush=True)
    if runner.outcomes:
        print("\noutcomes: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(runner.outcomes).items())), flush=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
