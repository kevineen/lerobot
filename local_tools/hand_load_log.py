#!/usr/bin/env python
"""Log present_load AND present_current of the 8 AmazingHand finger servos at the same time.

T-01 of contact-juggling: the baseline recording the Stage 1 current model (T-04) and the
sim2real hand parameters (T-11) are built from. Three phases, in this order:

    still   torque ON, hold the middle pose for --still-s (default 10 s)
            -> the no-motion baseline: friction plus the fingers' own weight
    cycle   slow open/close rounds (--cycles, default 3, middle -20/+40 deg)
            -> motion over a range of goal positions, no contact
            -> servos in --skip-ids (e.g. a damaged finger) are never moved, only logged
    weight  hold while a known mass hangs from one finger
            -> maps the load/current units onto a real torque (mass x lever; the lever is the
            distance from the FIRST joint's rotation axis - the proximal servo's shaft - to the
            hang point)

All readings are taken back to back inside one sampling cycle (load and current are a few ms
apart on the bus - the closest the STS bus gets). Every logged row is the median of the last
three readings, like `arm_load_log.py`: the STS servos now and then answer with one wildly off
value, which must neither trip the guard nor reach the summary. The current register is logged
raw: its datasheet LSB is not trusted - the weight phase is what ties raw units to real torque.

Safety:
    * The arm is NOT connected here - the hand bus only. Park the arm first (torque OFF) and
      stop the other servo tools (console :8791, LeLab :8790) before starting this one.
    * Torque comes on only after you type 'yes', and goes off when the tool ends, however it
      ends (`kill` included; only `kill -9` leaves it on - the fingers go limp).
    * The tool never switches the torque off by itself: a bus failure holds the last goals and
      is reported, and a hot or low-voltage reading only pauses the cycling. You quit with `q`.

Usage:
    python hand_load_log.py none                    # dry run on a simulated hand
    python hand_load_log.py PORT --tag pre          # real hand, interactive console
    python hand_load_log.py none --yes --script "s5,c2,w50/25/3,q"   # scripted (tests)

Console, one command per line:
    s [SEC]     still phase: move to the middle and hold SEC seconds (default --still-s)
    c [N]       cycle phase: N slow open/close rounds (default --cycles)
    w M[,LEVER_MM[,SEC]]   weight trial: place the mass when asked, hold SEC (default 4 s)
                while the rows are tagged with the mass and lever; q during the phase ends it
    p           print the latest reading    ?  help      q  quit (torque off)

Outputs (local_tools/logs/, git-ignored): hand_load_<time>_<tag>.csv with one row per servo per
cycle, and hand_load_<time>_<tag>_summary.json with the per-phase distribution of load, current
and speed per servo, the protocol parameters and the guard pauses.
"""

import argparse
import csv
import json
import math
import re
import signal
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

from servo_common import decode_load, deg2rad, describe_servos, load_percent, open_rustypot, rad2deg

DEFAULT_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B90149675-if00"  # arm_support_test.DEFAULT_HAND_PORT
DEFAULT_LOG_DIR = Path(__file__).resolve().parent / "logs"

IDS = list(range(1, 9))
FINGERS = {1: "index", 2: "index", 3: "middle", 4: "middle", 5: "ring", 6: "ring", 7: "thumb", 8: "thumb"}
#: The hand's middle pose in deg, from `arm_support_test.py` (the same values every sibling tool drives).
HAND_MIDDLE = [-22.2, -18.5, -10.7, -15.7, -12.5, -0.9, 9.5, 16.4]
OPEN_SPEED = 10.0  # goal_speed units the sibling tools use for a slow finger move
STEP_TIMEOUT_S = 6.0  # most time an open/close step may take
SETTLE_ERR_DEG = 8.0  # a step is done when every servo is this close to its goal
DWELL_S = 1.0  # sampled pause at each end of a cycle round

#: (field, threshold, sense, seconds it must last) - the hand supply is 5 V (arm trips differ).
TRIPS = (
    ("volt_v", 4.7, "below", 0.3),
    ("temp_c", 60.0, "above", 0.3),
    ("load_pct", 85.0, "above", 1.0),
)
TRIP_UNITS = {"volt_v": " V", "temp_c": " C", "load_pct": " %"}

STATE_FIELDS = (
    "goal_deg",
    "present_deg",
    "err_deg",
    "speed_raw",
    "load",
    "load_pct",
    "current_raw",
    "temp_c",
    "volt_v",
)
CSV_COLUMNS = (
    "t_s",
    "phase",
    "servo",
    "finger",
    "goal_deg",
    "present_deg",
    "err_deg",
    "speed_raw",
    "load",
    "load_pct",
    "current_raw",
    "temp_c",
    "volt_v",
    "mass_g",
    "lever_mm",
)

HELP = """\
commands:
  s [SEC]   hold the middle for SEC seconds (default --still-s)
  c [N]     N slow open/close rounds (default --cycles)
  w M[,LEVER_MM[,SEC]]   hang a known mass: place it, Enter, hold, remove it, Enter
  p         print the latest reading
  ?         this help          q  quit (torque off)\
"""


def _numbers(values, ids, scale: float = 1.0) -> list[float]:
    """Controller readings -> per-id floats, nan where a value never came (or is junk)."""
    if values is None:
        return [math.nan] * len(ids)
    out = []
    for v in values:
        try:
            v = float(v)
            out.append(v * scale if math.isfinite(v) else math.nan)
        except (TypeError, ValueError):
            out.append(math.nan)
    return out


def _text(value: float, spec: str) -> str:
    return format(value, spec) if math.isfinite(value) else ""


def median_state(states) -> dict:
    """Per-servo median of the last readings. One off reading cannot pass (arm_load_log style)."""
    if not states:
        return None
    out = {"t_s": states[-1]["t_s"]}
    for field in STATE_FIELDS:
        out[field] = {}
        for sid in states[0][field]:
            values = [s[field][sid] for s in states if math.isfinite(s[field][sid])]
            out[field][sid] = _median(values)
    return out


def _median(values):
    if not values:
        return math.nan
    values = sorted(values)
    mid = len(values) // 2
    return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2


class Guard:
    """Reports a reading that stays over a threshold, until it has recovered (no torque touched)."""

    def __init__(self, trips=TRIPS):
        self.trips = trips
        self.tripped = None
        self.since = {}  # field -> time its readings first went over
        self.events = []  # (reason, started t_s, ended t_s or None)

    def update(self, sample, now: float) -> str | None:
        """Feed one sample. Returns the reason when a new trip starts, else None."""
        reasons = []
        for field, threshold, sense, hold_s in self.trips:
            over = [
                sid
                for sid, value in sample[field].items()
                if (sense == "above" and value >= threshold) or (sense == "below" and value <= threshold)
            ]
            if not over:
                self.since.pop(field, None)
                continue
            self.since.setdefault(field, now)
            if now - self.since[field] >= hold_s:
                reasons += [f"ID {sid} {field} {sample[field][sid]:g}{TRIP_UNITS[field]}" for sid in over]
        if not reasons:
            if self.tripped is not None:
                self.events[-1] = (self.events[-1][0], self.events[-1][1], now)
            self.tripped = None
            return None
        if self.tripped is None:
            self.tripped = reasons[0]
            self.events.append((self.tripped, now, None))
            return self.tripped
        return None


class SimHand:
    """The simulated hand behind `hand_load_log.py none`.

    Each finger tracks its goal at a fixed speed. Its load is highest at the open pose (the
    finger horizontal) and falls toward the middle - the weight phase adds extra load on the
    weighted servos, the supply voltage falls as the total load grows.
    """

    GRAVITY = {i: 250.0 for i in IDS}
    EXTENDED = {i: deg2rad(-40.0) for i in IDS}
    NEGATIVE = {2, 4, 6, 8}  # servos whose load pulls the other way (raw comes back as 1024+|load|)
    SPEED_RAD_S = deg2rad(90.0)

    def __init__(self):
        self.goal = {i: deg2rad(m) for i, m in zip(IDS, HAND_MIDDLE, strict=True)}
        self.present = dict(self.goal)
        self.speed = dict.fromkeys(IDS, 0.0)  # rad/s of the last advance
        self.torque = dict.fromkeys(IDS, False)
        self.temperature = dict.fromkeys(IDS, 28.0)
        self.extra_load = dict.fromkeys(IDS, 0.0)
        self.clock = time.perf_counter()
        self.writes = []
        self.fail_next_write = False  # a test flips this to stage a bus failure

    def scan(self):
        return {i: 521 for i in IDS}

    def load(self, sid):
        grav = self.GRAVITY[sid] * max(0.0, math.cos(self.present[sid] - self.EXTENDED[sid]))
        return grav + self.extra_load[sid]

    def _advance(self, dt=None):
        now = time.perf_counter()
        if dt is None:
            dt = min(now - self.clock, 0.1)
        self.clock = now
        for sid in IDS:
            held = self.goal[sid] if self.torque[sid] else self.present[sid]
            step = self.SPEED_RAD_S * dt
            before = self.present[sid]
            self.present[sid] += max(-step, min(step, held - self.present[sid]))
            self.speed[sid] = (self.present[sid] - before) / dt if dt else 0.0
            target = 30.0 + 20.0 * abs(self.load(sid)) / 1000.0
            self.temperature[sid] += (target - self.temperature[sid]) * dt / 3.0

    def settle(self, seconds=0.5):
        """Fast-forward `seconds` of simulated time (for the tests)."""
        for _ in range(int(seconds / 0.01)):
            self._advance(0.01)

    def sync_read_present_position(self, ids):
        self._advance()
        return [self.present[i] for i in ids]

    def sync_read_raw_present_speed(self, ids):
        # Arbitrary sim units: the real register's LSB is one of the things T-01 sorts out.
        return [int(round(self.speed[i] * 10.0)) for i in ids]

    def sync_read_present_load(self, ids):
        # Like the real servos: a negative load comes back as 1024 + |load|.
        return [1024 + round(self.load(i)) if i in self.NEGATIVE else round(self.load(i)) for i in ids]

    def sync_read_present_current(self, ids):
        return [int(round(abs(self.load(i)) * 1.1)) for i in ids]

    def sync_read_present_temperature(self, ids):
        return [int(round(self.temperature[i])) for i in ids]

    def sync_read_present_voltage(self, ids):
        volt = 50 - sum(abs(self.load(i)) for i in IDS) / 1500.0  # ~4.9 V resting, sagging under load
        return [int(round(volt)) for _ in ids]

    def sync_write_goal_position(self, ids, values):
        if self.fail_next_write:
            self.fail_next_write = False
            raise IOError("simulated bus failure")
        self.writes.append(("goal", list(ids), [float(v) for v in values]))
        for sid, value in zip(ids, values, strict=True):
            self.goal[sid] = float(value)

    def sync_write_goal_speed(self, ids, values):
        self.writes.append(("speed", list(ids), [float(v) for v in values]))

    def sync_write_torque_enable(self, ids, flags):
        self.writes.append(("torque", list(ids), [bool(f) for f in flags]))
        for sid, flag in zip(ids, flags, strict=True):
            self.torque[sid] = bool(flag)

    def close(self):
        pass


class HandLoadLog:
    """Samples all 8 servos in one cycle, writes one CSV row per servo, runs the phases."""

    def __init__(
        self,
        controller,
        *,
        csv_path,
        still_s=10.0,
        cycles=3,
        open_angle=20.0,
        close_angle=40.0,
        hold_s=4.0,
        hz=50.0,
        guard=None,
        skip_ids=(),
    ):
        self.c = controller
        self.ids = list(IDS)
        self.csv_path = Path(csv_path)
        self.still_s = still_s
        self.cycles = cycles
        self.open_angle = open_angle
        self.close_angle = close_angle
        self.hold_s = hold_s
        self.period = 1.0 / hz
        self.guard = guard or Guard()
        self.skip_ids = set(skip_ids or [])  # servos held where they are (e.g. a damaged finger, F-20261231-02)
        self.goal = dict.fromkeys(self.ids, 0.0)  # rad
        self.middle_deg = list(HAND_MIDDLE)
        self.phase = "idle"
        self.mass = ""
        self.lever = ""
        self.rows = 0
        self.samples = []  # (phase, state) for the summary
        self.fail_writes = 0
        self.recovery_max_s = 60.0  # most time a guard pause waits before continuing held
        self.read_fail_streak = {}  # register -> consecutive failed cycles (dropped at 10)
        self.t0 = time.perf_counter()
        self.broken_reads = set()

    # -- connect / disconnect

    def connect(self) -> None:
        found = self.c.scan()
        missing = [i for i in self.ids if i not in found]
        if missing:
            raise SystemExit(f"servo(s) {missing} do not answer. Found: {describe_servos(found)}")
        wrong = {i: m for i, m in found.items() if m != 521}
        if wrong:
            print(f"  not sts3032 (model {wrong}) - continuing, but check the hand is the right one")
        present = self._call("sync_read_present_position")
        if present is None or any(math.isnan(v) for v in _numbers(present, self.ids)):
            raise SystemExit("a servo did not say where it is; torque stays off")
        self.goal = dict(zip(self.ids, (float(v) for v in present), strict=True))
        # Hold where the fingers are before torque comes on, so they cannot run to a stale goal.
        self._send("sync_write_goal_position", self.ids, [float(v) for v in present])
        self._send("sync_write_torque_enable", self.ids, [True] * len(self.ids))

    def disconnect(self) -> None:
        try:
            self._send("sync_write_torque_enable", self.ids, [False] * len(self.ids))
            print("torque OFF")
        finally:
            self.c.close()

    def _call(self, method: str):
        """Controller read. A packet error on the bus is sporadic: retry once now, and only a
        register that keeps failing for 10 consecutive cycles is dropped (real session
        2026-12-31: three registers died of one-off checksum errors and the weight phase would
        have lost half its data). Until then the failing cycle just logs nan - the median of
        the last three readings bridges it."""
        if method in self.broken_reads:
            return None
        last = None
        for _ in (1, 2):
            try:
                values = list(getattr(self.c, method)(self.ids))
                self.read_fail_streak[method] = 0
                return values
            except Exception as exc:  # noqa: BLE001
                last = exc
        streak = self.read_fail_streak.get(method, 0) + 1
        self.read_fail_streak[method] = streak
        if streak >= 10:
            print(f"\n{method} keeps failing ({type(last).__name__}: {last}); not read any more")
            self.broken_reads.add(method)
        else:
            print(f"\n{method} failed once ({type(last).__name__}: {last}); retrying next cycles")
        return None

    def _send(self, method: str, ids, values) -> bool:
        """Controller write. A failure holds the last goals and is reported - torque untouched."""
        try:
            getattr(self.c, method)(ids, values)
            return True
        except Exception as e:  # noqa: BLE001
            self.fail_writes += 1
            print(
                f"\n{method} failed ({type(e).__name__}: {e}); holding the last goals "
                f"(failures so far {self.fail_writes})"
            )
            return False

    # -- sampling

    def sample(self) -> dict:
        """One bus round: position, speed, load, current, temperature, voltage, back to back."""
        present = _numbers(self._call("sync_read_present_position"), self.ids)
        state = {
            "t_s": time.perf_counter() - self.t0,
            "goal_deg": {i: rad2deg(self.goal[i]) for i in self.ids},
            "present_deg": dict(zip(self.ids, (rad2deg(v) for v in present), strict=True)),
            "speed_raw": dict(
                zip(self.ids, _numbers(self._call("sync_read_raw_present_speed"), self.ids), strict=True)
            ),
            "load": dict(
                zip(self.ids, map(decode_load, _numbers(self._call("sync_read_present_load"), self.ids)), strict=True)
            ),
            "current_raw": dict(
                zip(self.ids, _numbers(self._call("sync_read_present_current"), self.ids), strict=True)
            ),
            "temp_c": dict(
                zip(self.ids, _numbers(self._call("sync_read_present_temperature"), self.ids), strict=True)
            ),
            "volt_v": dict(
                zip(self.ids, _numbers(self._call("sync_read_present_voltage"), self.ids, 0.1), strict=True)
            ),
        }
        state["err_deg"] = {i: state["present_deg"][i] - state["goal_deg"][i] for i in self.ids}
        state["load_pct"] = {i: load_percent(state["load"][i]) for i in self.ids}
        return state

    def write_rows(self, state) -> None:
        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if f.tell() == 0:
                writer.writerow(CSV_COLUMNS)
            for i in self.ids:
                writer.writerow(
                    [
                        f"{state['t_s']:.3f}",
                        self.phase,
                        i,
                        FINGERS[i],
                        _text(state["goal_deg"][i], ".3f"),
                        _text(state["present_deg"][i], ".3f"),
                        _text(state["err_deg"][i], ".3f"),
                        _text(state["speed_raw"][i], "g"),
                        _text(state["load"][i], "g"),
                        _text(state["load_pct"][i], ".1f"),
                        _text(state["current_raw"][i], "g"),
                        _text(state["temp_c"][i], ".1f"),
                        _text(state["volt_v"][i], ".2f"),
                        self.mass,
                        self.lever,
                    ]
                )
            self.rows += len(self.ids)

    def record(self, seconds: float, latest: deque) -> None:
        """Sample at --hz for `seconds`, medians of the last three readings become rows."""
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            started = time.perf_counter()
            latest.append(self.sample())
            median = median_state(tuple(latest))
            self.write_rows(median)
            self.samples.append((self.phase, median))
            reason = self.guard.update(median, time.perf_counter() - self.t0)
            if reason:
                print(f"\nguard: {reason} - holding the goals until it recovers")
                self.wait_recovery(latest)
            wait = self.period - (time.perf_counter() - started)
            if wait > 0:
                time.sleep(wait)

    def wait_recovery(self, latest: deque, max_s: float | None = None) -> None:
        """Keep sampling (logged) until the guard clears or `max_s` pass. Goals are never touched."""
        if max_s is None:
            max_s = self.recovery_max_s
        end = time.perf_counter() + max_s
        while self.guard.tripped is not None and time.perf_counter() < end:
            latest.append(self.sample())
            self.write_rows(median_state(tuple(latest)))
            self.guard.update(median_state(tuple(latest)), time.perf_counter() - self.t0)
            time.sleep(max(self.period, 0.02))
        print("guard recovered" if self.guard.tripped is None else "guard still tripped - continuing held")

    # -- motion

    def move(self, offsets_deg, ids=None) -> str | None:
        """Ramp the servos in `ids` (default: all but --skip-ids) to middle+offsets [deg];
        freeze on a write failure, wait for settle. Skipped servos keep their goal."""
        ids = [i for i in self.ids if i not in self.skip_ids] if ids is None else list(ids)
        if not ids:
            return None
        goals = {
            i: deg2rad(self.middle_deg[k] + o) for k, (i, o) in enumerate(zip(self.ids, offsets_deg, strict=True))
        }
        goals_rad = [goals[i] for i in ids]
        if not self._send("sync_write_goal_speed", ids, [OPEN_SPEED] * len(ids)):
            return "goal speed could not be sent"
        for i, g in zip(ids, goals_rad, strict=True):
            self.goal[i] = g
        if not self._send("sync_write_goal_position", ids, [float(g) for g in goals_rad]):
            return "goal could not be sent"
        self.settle(SETTLE_ERR_DEG, STEP_TIMEOUT_S, ids)
        return None

    def settle(self, err_deg: float, timeout_s: float, ids=None) -> None:
        """Sleep until every servo in `ids` is within err_deg of its goal or `timeout_s` pass."""
        ids = list(self.ids if ids is None else ids)
        end = time.perf_counter() + timeout_s
        while time.perf_counter() < end:
            present = _numbers(self._call("sync_read_present_position"), self.ids)
            if all(
                abs(math.degrees(p) - rad2deg(self.goal[i])) <= err_deg
                for i, p in zip(self.ids, present, strict=True)
                if i in ids and math.isfinite(p)
            ):
                return
            time.sleep(0.05)

    # -- phases

    def phase_still(self, seconds: float | None = None) -> str:
        seconds = self.still_s if seconds is None else seconds
        print(f"still: moving to the middle, holding {seconds:g} s ...")
        if self.phase == "idle":
            reason = self.move([0.0] * len(self.ids))
            if reason:
                return f"still skipped: {reason}"
        self.phase = "still"
        self.record(seconds, deque(maxlen=3))
        return f"still done ({seconds:g} s)"

    def phase_cycle(self, rounds: int | None = None) -> str:
        rounds = self.cycles if rounds is None else rounds
        skipping = f" (skipping servos {sorted(self.skip_ids)})" if self.skip_ids else ""
        print(f"cycle: {rounds} open/close round(s), middle -{self.open_angle:g}/+{self.close_angle:g} deg{skipping} ...")
        self.phase = "cycle"
        for r in range(1, rounds + 1):
            for label, offs in (
                ("open", [-self.open_angle] * len(self.ids)),
                ("close", [self.close_angle] * len(self.ids)),
            ):
                reason = self.move(offs)
                if reason:
                    return f"cycle stopped at round {r} ({label}): {reason}"
                self.phase = f"cycle_{label}"
                self.record(DWELL_S, deque(maxlen=3))
                self.phase = "cycle"
            print(f"  round {r}/{rounds} done")
        return f"cycle done ({rounds} round(s))"

    def phase_weight(self, mass_g: float, lever_mm: float, seconds: float | None, ask) -> str:
        seconds = self.hold_s if seconds is None else seconds
        print(
            f"weight: {mass_g:g} g on the lever of {lever_mm:g} mm, holding {seconds:g} s "
            f"(torque stays on; keep the hand supported)"
        )
        ask(f"質量 {mass_g:g} g をかけたら Enter: ")
        self.phase = "weight"
        self.mass = f"{mass_g:g}"
        self.lever = f"{lever_mm:g}"
        self.record(seconds, deque(maxlen=3))
        ask("外したら Enter: ")
        self.mass = ""
        self.lever = ""
        return f"weight done ({mass_g:g} g x {lever_mm:g} mm)"

    # -- summary

    def summary(self) -> dict:
        """Per phase, per servo: n and the distribution of load, current, speed and |err|."""
        groups = defaultdict(list)
        for phase, state in self.samples:
            groups[phase].append(state)
        out = {}
        for phase, states in groups.items():
            out[phase] = {}
            for sid in self.ids:
                cells = {}
                for field in ("load_pct", "current_raw", "speed_raw"):
                    values = [s[field][sid] for s in states if math.isfinite(s[field][sid])]
                    if values:
                        cells[f"{field}_mean"] = _median(values) if len(values) == 1 else _mean(values)
                        cells[f"{field}_std"] = _std(values)
                        cells[f"{field}_min"] = min(values)
                        cells[f"{field}_max"] = max(values)
                errs = [abs(s["err_deg"][sid]) for s in states if math.isfinite(s["err_deg"][sid])]
                if errs:
                    cells["max_abs_err_deg"] = max(errs)
                cells["n"] = len(errs)
                out[phase][str(sid)] = cells
        return out

    def print_summary(self) -> str:
        lines = ["", "phase          ID finger   load % (mean+-std)   current_raw (mean+-std)   max|err| deg"]
        for phase, servos in self.summary().items():
            for sid, s in servos.items():
                load = s.get("load_pct_mean")
                cur = s.get("current_raw_mean")
                lines.append(
                    f"{phase:14s} {sid:>2s} {FINGERS[int(sid)]:7s}"
                    f"  {'' if load is None else format(load, '5.1f') + ' +- ' + format(s.get('load_pct_std', float('nan')), '4.1f'):>14s}"
                    f"    {'' if cur is None else format(cur, '6.0f') + ' +- ' + format(s.get('current_raw_std', float('nan')), '4.0f'):>18s}"
                    f"    {s.get('max_abs_err_deg', float('nan')):6.2f} (n={s['n']})"
                )
        return "\n".join(lines)


def _mean(values):
    return sum(values) / len(values)


def _std(values):
    if len(values) < 2:
        return 0.0
    m = _mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))


def parse_command(line: str) -> tuple[str, object]:
    """One console line -> (verb, argument). Unknown lines come back as ("unknown", line).

    Both spellings work: the console's `s 5` and the script's `s5` (no space), and the weight
    trial takes its fields space, comma, semicolon or slash separated (`w 50 25 3` = `w50/25/3`).
    """
    parts = line.split()
    if not parts:
        return "noop", None
    head, rest = parts[0][0], parts[0][1:]
    fields = []
    for chunk in ([rest] if rest else []) + parts[1:]:
        fields += [f for f in re.split(r"[,;/]", chunk) if f]
    if head == "q":
        return "quit", None
    if head == "p":
        return "print", None
    if head in ("?", "h", "help"):
        return "help", None
    if head == "s":
        try:
            return "still", float(fields[0]) if fields else None
        except ValueError:
            return "unknown", line
    if head == "c":
        try:
            return "cycle", int(fields[0]) if fields else None
        except ValueError:
            return "unknown", line
    if head == "w":
        if not fields:
            return "unknown", line
        try:
            mass = float(fields[0])
            lever = float(fields[1]) if len(fields) > 1 else 30.0
            hold = float(fields[2]) if len(fields) > 2 else None
        except (IndexError, ValueError):
            return "unknown", line
        return "weight", (mass, lever, hold)
    return "unknown", line


def execute(logger: HandLoadLog, line: str, ask, latest: deque) -> bool:
    """Run one console line. `ask` reads the user's confirmation (weight phase). False = quit."""
    verb, arg = parse_command(line)
    if verb == "quit":
        return False
    if verb == "noop":
        return True
    if verb == "help":
        print(HELP)
    elif verb == "print":
        print(latest_text(logger, latest))
    elif verb == "still":
        print(logger.phase_still(arg))
    elif verb == "cycle":
        print(logger.phase_cycle(arg))
    elif verb == "weight":
        print(logger.phase_weight(arg[0], arg[1], arg[2], ask))
    else:
        print(f"unknown command {line!r} - ? for help")
    return True


def latest_text(logger: HandLoadLog, latest: deque) -> str:
    if not latest:
        return "no reading yet"
    state = median_state(tuple(latest))
    rows = [
        f"  ID {i} {FINGERS[i]:7s} goal {state['goal_deg'][i]:+8.2f}  present {state['present_deg'][i]:+8.2f}"
        f"  err {state['err_deg'][i]:+6.2f} deg  load {state['load_pct'][i]:5.1f}%  current {state['current_raw'][i]:5.0f}"
        f"  {state['temp_c'][i]:.0f} C  {state['volt_v'][i]:.1f} V"
        for i in logger.ids
    ]
    return "\n".join([f"t={state['t_s']:6.1f}s  {logger.phase or '-'}  mass={logger.mass or '-'}", *rows])


def run(logger: HandLoadLog, script: str | None, ask) -> None:
    """Console loop. With `script` the comma separated commands run, then the tool returns."""
    print(HELP)
    latest = deque(maxlen=3)
    if script is not None:
        for line in script.split(","):
            print(f"hand> {line}")
            if not execute(logger, line, ask, latest):
                return
        return
    while True:
        try:
            line = input("hand> ")
        except EOFError:
            return
        if not execute(logger, line, ask, latest):
            return


def _terminated(signum, frame) -> None:
    raise KeyboardInterrupt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("port", help='serial port of the hand, or "none" for the simulated hand')
    ap.add_argument("--tag", default="", help="label for the file names")
    ap.add_argument("--script", help='commands to run, comma separated (e.g. "s5,c2,w50/25/3,q")')
    ap.add_argument("--yes", action="store_true", help="switch torque on without the confirmation")
    ap.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    ap.add_argument("--still-s", type=float, default=10.0, help="length of the still phase (default 10)")
    ap.add_argument("--cycles", type=int, default=3, help="open/close rounds of the cycle phase (default 3)")
    ap.add_argument("--open-angle", type=float, default=20.0, help="deg toward open from the middle (default 20)")
    ap.add_argument("--close-angle", type=float, default=40.0, help="deg toward close from the middle (default 40)")
    ap.add_argument("--hold-s", type=float, default=4.0, help="length of one weight trial (default 4)")
    ap.add_argument("--hz", type=float, default=50.0, help="sampling rate (default 50)")
    ap.add_argument(
        "--skip-ids",
        type=int,
        nargs="+",
        default=(),
        metavar="ID",
        help="servos to hold where they are (never moved): e.g. a damaged finger (--skip-ids 1 2). "
        "They are still read and logged at their held pose",
    )
    args = ap.parse_args(argv)

    real = args.port != "none"
    if real and not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("実機モードは対話ターミナルから実行してください。ドライランは `hand_load_log.py none` です。")
        return 2
    if args.script and not args.yes:
        print("scripted runs add --yes (there is no one to confirm the torque at the terminal)")
        return 2
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _terminated)  # run the shutdown below instead of dying with torque on
    stem = f"hand_load_{time.strftime('%Y%m%d_%H%M%S')}" + (f"_{args.tag}" if args.tag else "")
    logger = HandLoadLog(
        open_rustypot(args.port) if real else SimHand(),
        csv_path=args.log_dir / f"{stem}.csv",
        still_s=args.still_s,
        cycles=args.cycles,
        open_angle=args.open_angle,
        close_angle=args.close_angle,
        hold_s=args.hold_s,
        hz=args.hz,
        skip_ids=args.skip_ids,
    )

    def ask(prompt: str) -> str:
        if args.script is not None:
            return ""
        try:
            return input(prompt)
        except EOFError:
            return ""

    try:
        if real:
            print(f"  {describe_servos(logger.c.scan())}")
            print(
                "The hand is live: torque comes on and the fingers hold their present pose. "
                "They go limp when this tool ends."
            )
            if input("type 'yes' to switch torque on: ").strip().lower() != "yes":
                print("cancelled")
                return 0
        logger.connect()
        run(logger, args.script, ask)
    finally:
        logger.disconnect()
        print(logger.print_summary())
        args.log_dir.mkdir(parents=True, exist_ok=True)
        summary_path = logger.csv_path.with_name(f"{stem}_summary.json")
        summary_path.write_text(
            json.dumps(
                {
                    "csv": logger.csv_path.name,
                    "protocol": {
                        "still_s": logger.still_s,
                        "cycles": logger.cycles,
                        "open_angle_deg": logger.open_angle,
                        "close_angle_deg": logger.close_angle,
                        "weight_hold_s": logger.hold_s,
                        "hz": 1.0 / logger.period,
                        "middle_deg": HAND_MIDDLE,
                        "skip_ids": sorted(logger.skip_ids),
                    },
                    "phases": logger.summary(),
                    "guard_events": logger.guard.events,
                    "fail_writes": logger.fail_writes,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"log: {logger.csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
