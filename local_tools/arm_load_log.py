#!/usr/bin/env python
"""Log load, temperature and voltage of the SO-102 arm servos while you jog the arm (torque ON).

Measures, on the real arm, how far each joint sags under its own load and how the servos behave
near their torque limit - before and after a servo swap. Compare the numbers with the forecast
of sim2rl: `uv run python -I -m sim2rl.analysis.static_torque`.

    * The arm holds its present pose from the moment torque is on, and moves only when a command
      jogs one joint by `--step-deg`.
    * A command never moves a joint by more than `--max-step-deg`, past its position limits, or
      further than `--max-move-deg` from where the joint actually is.
    * Jogs are refused while a servo is too hot, too close to its torque limit, or the supply
      voltage is low. These thresholds are only watched here: the servo's own protection cuts the
      torque and the arm drops - keep a support under it.
    * Torque is switched off when the tool ends, however it ends - also when it is terminated
      (`kill`, a closed terminal). Only `kill -9` leaves it on. The arm goes limp.
    * Every logged row is the median of the last three readings. The STS servos now and then
      answer with one wildly off value (a real log of this arm shows 56 C between two readings
      of 33 C), which must neither trip the guard nor show up in the summary.

Usage:
    python arm_load_log.py none                              # dry run on a simulated arm
    python arm_load_log.py PORT --tag pre                    # real arm, interactive console
    python arm_load_log.py none --script "2+,2+,m up,q"      # dry run with scripted commands
    python arm_load_log.py PORT --poses poses_pre.yaml --tag post   # revisit a saved pose list

Console, one command per line:
    j N       select joint N (1-5)
    + [k]     jog the selected joint k steps positive (default 1);  - likewise
    N+ / N-   jog joint N ("4+ 2" = two steps)
    m [text]  hold for --hold-s and log it as one sample (the text names the pose)
    a NAME    append the present pose to the pose list
    w FILE    write the pose list to YAML
    l FILE    go to each pose of a YAML list and log a sample at each (Enter = next, q = stop)
    p         print the latest sample
    ?         help          q         quit (torque off)

Outputs (local_tools/logs/, git-ignored): arm_load_<time>_<tag>.csv with one row per servo per
sample, and arm_load_<time>_<tag>_summary.json with the extremes of each logged sample.

`arm_load_log.py` has not been run on the real arm yet: only the dry run and the unit tests
have, on the simulated arm.
"""

import argparse
import csv
import json
import math
import re
import signal
import statistics
import sys
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

import yaml
from servo_common import (
    ARM_JOINTS,
    decode_load,
    deg2rad,
    describe_servos,
    load_percent,
    open_rustypot,
    rad2deg,
)

DEFAULT_LOG_DIR = Path(__file__).resolve().parent / "logs"
LOG_COLUMNS = (
    "t_s",
    "marker",
    "id",
    "joint",
    "goal_deg",
    "present_deg",
    "err_deg",
    "load",
    "load_pct",
    "current",
    "temp_c",
    "volt_v",
)
#: (field, threshold, sense, seconds it must last). Voltage and temperature must last 0.3 s;
#: load a whole second, because a moving servo shows short load peaks.
DEFAULT_TRIPS = (
    ("volt_v", 10.5, "below", 0.3),
    ("temp_c", 60.0, "above", 0.3),
    ("load_pct", 85.0, "above", 1.0),
)
TRIP_UNITS = {"volt_v": " V", "temp_c": " C", "load_pct": " %"}

#: The per-servo readings of a sample (everything but its time).
STATE_FIELDS = ("goal_deg", "present_deg", "err_deg", "load", "current", "load_pct", "temp_c", "volt_v")


def _numbers(values, ids, scale: float = 1.0) -> list[float]:
    """Readings of `ids` as floats. A servo that did not answer, or a failed read, gives nan."""
    values = values or []
    return [scale * values[k] if k < len(values) and values[k] is not None else math.nan for k in range(len(ids))]


def _text(value: float, spec: str) -> str:
    """A reading for a CSV cell; nan (not read) is an empty cell."""
    return "" if math.isnan(value) else format(value, spec)


def median_state(states) -> dict:
    """Per-servo median of the last three samples, stamped with the time of the last one.

    One wildly off reading cannot pass it. A servo that did not answer (nan) is left out of the
    median, and stays nan when it answered none of the three.
    """
    newest = states[-1]
    out = {"t_s": newest["t_s"]}
    for field in STATE_FIELDS:
        out[field] = {}
        for sid in newest["goal_deg"]:
            read = [s[field][sid] for s in states if not math.isnan(s[field][sid])]
            out[field][sid] = statistics.median(read) if read else math.nan
    return out


def _readings(states, field: str, sid: int) -> list[float]:
    """One servo's readings over the samples of a hold; those not read (nan) are left out."""
    return [s[field][sid] for s in states if not math.isnan(s[field][sid])]


def _summarise(states, sid: int) -> dict:
    """The extremes of one servo over the samples of a hold (None when it answered none)."""
    err = _readings(states, "err_deg", sid)
    load = _readings(states, "load_pct", sid)
    temp = _readings(states, "temp_c", sid)
    volt = _readings(states, "volt_v", sid)
    return {
        "joint": ARM_JOINTS.get(sid),
        "samples": len(states),
        "max_abs_err_deg": round(max(map(abs, err)), 2) if err else None,
        "max_load_pct": round(max(load), 1) if load else None,
        "temp_c": [round(min(temp), 1), round(max(temp), 1)] if temp else None,
        "min_volt_v": round(min(volt), 2) if volt else None,
    }

HELP = """\
j N       select joint N
+ [k]     jog the selected joint k steps positive (default 1);  - likewise
N+ / N-   jog joint N ("4+ 2" = two steps)
m [text]  hold for --hold-s and log it as one sample (the text names the pose)
a NAME    append the present pose to the pose list
w FILE    write the pose list to YAML
l FILE    go to each pose of a YAML list and log a sample at each (Enter = next, q = stop)
p         print the latest sample
?         help          q         quit (torque off)"""


class SimArm:
    """Stand-in for the rustypot controller: five servos with a made-up gravity-like load.

    The load of joint i is WEIGHT[i] * 900 * cos(q_i - EXTENDED[i]), clipped at zero: small in the
    home pose and largest when the joint is about 70 deg from it. A joint sags by up to SAG_DEG
    under its load, warms towards 30 + 20 * load C, and the supply voltage falls as the total load
    grows (far enough out to trip the guard).
    """

    IDS = (1, 2, 3, 4, 5)
    WEIGHT = {1: 0.0, 2: 1.0, 3: 0.7, 4: 0.3, 5: 0.0}
    NEGATIVE = {3}  # joints whose load pulls the other way
    EXTENDED = {1: 0.0, 2: 1.2, 3: 1.2, 4: 1.2, 5: 0.0}
    SAG_DEG = 2.5
    SPEED_DEG_S = 240.0

    def __init__(self):
        self.goal = dict.fromkeys(self.IDS, 0.0)
        self.present = dict(self.goal)
        self.torque = dict.fromkeys(self.IDS, False)
        self.temperature = dict.fromkeys(self.IDS, 28.0)
        self.clock = time.perf_counter()
        self.writes = []

    def scan(self):
        return {1: 2057, 2: 2825, 3: 2825, 4: 2057, 5: 777}

    def load(self, sid):
        return self.WEIGHT[sid] * 900.0 * max(0.0, math.cos(self.present[sid] - self.EXTENDED[sid]))

    def _advance(self, dt=None):
        now = time.perf_counter()
        if dt is None:
            dt = min(now - self.clock, 0.1)
        self.clock = now
        for sid in self.IDS:
            if not self.torque[sid]:
                continue
            held = self.goal[sid] - deg2rad(self.SAG_DEG) * self.load(sid) / 900.0
            step = deg2rad(self.SPEED_DEG_S) * dt
            self.present[sid] += max(-step, min(step, held - self.present[sid]))
            target = 30.0 + 20.0 * abs(self.load(sid)) / 1000.0
            self.temperature[sid] += (target - self.temperature[sid]) * dt / 3.0

    def settle(self, seconds=0.5):
        """Fast-forward `seconds` of simulated time (for the tests)."""
        for _ in range(int(seconds / 0.01)):
            self._advance(0.01)

    def sync_read_present_position(self, ids):
        self._advance()
        return [self.present[i] for i in ids]

    def sync_read_present_load(self, ids):
        # Like the real servos: a negative load comes back as 1024 + |load|.
        return [1024 + round(self.load(i)) if i in self.NEGATIVE else round(self.load(i)) for i in ids]

    def sync_read_present_current(self, ids):
        return [int(round(abs(self.load(i)) * 1.1)) for i in ids]

    def sync_read_present_temperature(self, ids):
        return [int(round(self.temperature[i])) for i in ids]

    def sync_read_present_voltage(self, ids):
        volt = 124 - sum(abs(self.load(i)) for i in self.IDS) / 60.0
        return [int(round(volt)) for _ in ids]

    def sync_read_min_position_limit(self, ids):
        return [-2.0 for _ in ids]

    def sync_read_max_position_limit(self, ids):
        return [2.0 for _ in ids]

    def sync_read_torque_enable(self, ids):
        return [self.torque[i] for i in ids]

    def sync_write_goal_position(self, ids, values):
        self.writes.append(("goal", list(ids), [float(v) for v in values]))
        for sid, value in zip(ids, values, strict=True):
            self.goal[sid] = float(value)

    def sync_write_torque_enable(self, ids, flags):
        self.writes.append(("torque", list(ids), [bool(f) for f in flags]))
        for sid, flag in zip(ids, flags, strict=True):
            self.torque[sid] = bool(flag)

    def close(self):
        pass


class Guard:
    """Refuses jogs while a reading is over a threshold, until the reading has recovered."""

    def __init__(self, trips=DEFAULT_TRIPS):
        self.trips = trips
        self.tripped = None
        self.since = {}  # field -> time its readings first went over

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
            self.tripped = None
            return None
        if self.tripped is None:
            self.tripped = reasons[0]
            return self.tripped
        return None


def save_poses(path, ids, poses) -> None:
    Path(path).write_text(
        yaml.safe_dump({"ids": list(ids), "unit": "deg", "poses": poses}, sort_keys=False), encoding="utf-8"
    )


def load_poses(path, ids) -> list[dict]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if list(data.get("ids", [])) != list(ids):
        raise ValueError(f"{path} was recorded for servo ids {data.get('ids')}; this run uses {list(ids)}")
    poses = data.get("poses") or []
    for pose in poses:
        if len(pose["q_deg"]) != len(ids):
            raise ValueError(f"{path}: pose {pose.get('name')!r} has {len(pose['q_deg'])} values, expected {len(ids)}")
    return poses


def parse_command(line: str) -> tuple[str, object]:
    """One console line -> (verb, argument). Unknown lines come back as ("unknown", line)."""
    parts = line.split()
    if not parts:
        return "noop", None
    head, tail = parts[0], parts[1:]
    steps = int(tail[0]) if tail and tail[0].isdigit() else 1
    match = re.fullmatch(r"(\d)?([+-])", head)
    if match:
        return "jog", (int(match[1]) if match[1] else None, steps if match[2] == "+" else -steps)
    if head == "q":
        return "quit", None
    if head in ("?", "h", "help"):
        return "help", None
    if head == "p":
        return "print", None
    if head == "j" and tail and tail[0].isdigit():
        return "select", int(tail[0])
    if head == "m":
        return "mark", " ".join(tail)
    if head == "a":
        return "append", " ".join(tail)
    if head == "w" and tail:
        return "save", Path(tail[0])
    if head == "l" and tail:
        return "load", Path(tail[0])
    return "unknown", line


class LoadLogger:
    """Holds the arm, jogs it, and logs every servo while it does."""

    def __init__(
        self,
        controller,
        ids,
        *,
        csv_path,
        step_deg=2.0,
        max_step_deg=5.0,
        max_move_deg=30.0,
        hold_s=5.0,
        hz=10.0,
        ramp_deg_s=15.0,
        guard=None,
    ):
        self.c = controller
        self.ids = list(ids)
        self.csv_path = Path(csv_path)
        self.step_deg = step_deg
        self.max_step_deg = max_step_deg
        self.max_move_deg = max_move_deg
        self.hold_s = hold_s
        self.period = 1.0 / hz
        self.ramp_deg_s = ramp_deg_s
        self.guard = guard or Guard()
        self.lock = threading.Lock()
        self.selected = self.ids[0]
        self.marker = ""
        self.samples = []  # (marker, state)
        self.poses = []
        self.low = dict.fromkeys(self.ids, -math.pi)
        self.high = dict.fromkeys(self.ids, math.pi)
        self.goal = dict.fromkeys(self.ids, 0.0)
        self.t0 = time.perf_counter()
        self.stop_event = threading.Event()
        self.thread = None
        self.broken_reads = set()

    # -- connect / disconnect

    def connect(self) -> None:
        found = self.c.scan()
        missing = [i for i in self.ids if i not in found]
        if missing:
            raise SystemExit(f"servo(s) {missing} do not answer. Found: {describe_servos(found)}")
        self.low = self._limits("min_position_limit", -math.pi)
        self.high = self._limits("max_position_limit", math.pi)
        present = _numbers(self._call("sync_read_present_position"), self.ids)
        silent = [i for i, p in zip(self.ids, present, strict=True) if math.isnan(p)]
        if silent:
            raise SystemExit(f"servo(s) {silent} did not say where they are; torque stays off")
        self.goal = dict(zip(self.ids, present, strict=True))
        with self.lock:
            # Hold where the arm is before torque comes on, so it cannot run to a stale goal.
            self.c.sync_write_goal_position(self.ids, present)
            self.c.sync_write_torque_enable(self.ids, [True] * len(self.ids))

    def disconnect(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2.0)
        try:
            with self.lock:
                self.c.sync_write_torque_enable(self.ids, [False] * len(self.ids))
            print("torque OFF")
        except Exception as e:  # noqa: BLE001
            print(f"could not switch torque off: {type(e).__name__}: {e}")
        finally:
            self.c.close()

    def _limits(self, register: str, fallback: float) -> dict[int, float]:
        try:
            return dict(zip(self.ids, (float(v) for v in getattr(self.c, f"sync_read_{register}")(self.ids)), strict=True))
        except Exception:  # noqa: BLE001
            print(f"could not read {register}; using +-{rad2deg(fallback):.0f} deg as the limit")
            return dict.fromkeys(self.ids, fallback)

    def _call(self, method: str, ids=None):
        """Controller call under the lock. A read that fails once is not tried again (None)."""
        if method in self.broken_reads:
            return None
        try:
            with self.lock:
                return list(getattr(self.c, method)(self.ids if ids is None else ids))
        except Exception as e:  # noqa: BLE001
            print(f"{method} failed ({type(e).__name__}: {e}); not read any more")
            self.broken_reads.add(method)
            return None

    # -- sampling

    def sample(self) -> dict:
        present = self._call("sync_read_present_position")
        if present is None:
            raise RuntimeError("present position cannot be read")
        state = {
            "t_s": time.perf_counter() - self.t0,
            "goal_deg": {i: rad2deg(self.goal[i]) for i in self.ids},
            "present_deg": dict(zip(self.ids, _numbers(present, self.ids), strict=True)),
            "load": dict(
                zip(
                    self.ids,
                    map(decode_load, _numbers(self._call("sync_read_present_load"), self.ids)),
                    strict=True,
                )
            ),
            "current": dict(zip(self.ids, _numbers(self._call("sync_read_present_current"), self.ids), strict=True)),
            "temp_c": dict(zip(self.ids, _numbers(self._call("sync_read_present_temperature"), self.ids), strict=True)),
            "volt_v": dict(zip(self.ids, _numbers(self._call("sync_read_present_voltage"), self.ids, 0.1), strict=True)),
        }
        state["err_deg"] = {i: state["present_deg"][i] - state["goal_deg"][i] for i in self.ids}
        state["load_pct"] = {i: load_percent(state["load"][i]) for i in self.ids}
        return state

    def write_rows(self, state) -> None:
        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            for i in self.ids:
                writer.writerow(
                    [
                        f"{state['t_s']:.3f}",
                        self.marker,
                        i,
                        ARM_JOINTS.get(i, ""),
                        _text(state["goal_deg"][i], ".3f"),
                        _text(state["present_deg"][i], ".3f"),
                        _text(state["err_deg"][i], ".3f"),
                        _text(state["load"][i], "g"),
                        _text(state["load_pct"][i], ".1f"),
                        _text(state["current"][i], "g"),
                        _text(state["temp_c"][i], ".1f"),
                        _text(state["volt_v"][i], ".2f"),
                    ]
                )

    def _loop(self) -> None:
        latest = deque(maxlen=3)
        while not self.stop_event.is_set():
            started = time.perf_counter()
            try:
                latest.append(self.sample())
            except Exception as e:  # noqa: BLE001
                print(f"\nreading the servos failed ({type(e).__name__}: {e}); stopping the log")
                return
            if len(latest) < latest.maxlen:
                self.stop_event.wait(self.period)
                continue
            state = median_state(latest)
            self.samples.append((self.marker, state))
            self.write_rows(state)
            reason = self.guard.update(state, state["t_s"])
            if reason:
                print(f"\nGUARD: {reason} - jogs refused until it recovers")
            self.stop_event.wait(max(0.0, self.period - (time.perf_counter() - started)))

    def start(self) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self.csv_path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(LOG_COLUMNS)
        self.t0 = time.perf_counter()
        self.thread = threading.Thread(target=self._loop, name="telemetry", daemon=True)
        self.thread.start()

    # -- commands

    def jog(self, sid: int, k: int = 1) -> str:
        """Move joint `sid` by k steps (signed k). Returns what happened."""
        if sid not in self.ids:
            return f"no servo {sid}"
        if self.guard.tripped:
            return f"refused: {self.guard.tripped}"
        delta = deg2rad(math.copysign(min(abs(k) * self.step_deg, self.max_step_deg), k))
        target = max(self.low[sid], min(self.high[sid], self.goal[sid] + delta))
        if abs(target - self.goal[sid]) < 1e-9:
            return f"joint {sid} is at its limit"
        present = self._call("sync_read_present_position", [sid])
        there = _numbers(present, [sid])[0]
        if math.isnan(there) or abs(target - there) > deg2rad(self.max_move_deg):
            return f"refused: joint {sid} is not where its goal says"
        with self.lock:
            self.c.sync_write_goal_position([sid], [target])
        self.goal[sid] = target
        self.selected = sid
        return f"joint {sid} goal {rad2deg(target):+.1f} deg"

    def mark(self, text) -> str:
        used = {name for name, _ in self.samples if name}
        name = text if text else f"sample{1 + len(used)}"
        self.marker = name
        print(f"  holding {self.hold_s:.1f} s as {name!r} ...", end="", flush=True)
        time.sleep(self.hold_s)
        self.marker = ""
        print(" done")
        return name

    def mid_deg(self, sid: int) -> float:
        """Centre of the servo's range, in this tool's degrees. The SO-ARM102 model (MJCF) counts
        its joint angles from there; `calibrate_arm.py` counts them from the pose the arm was put
        in while it was calibrated, so the two zeros differ by this much."""
        return rad2deg((self.low[sid] + self.high[sid]) / 2)

    def append_pose(self, name) -> str:
        """Record the commanded pose (the goals), not the sagged one, so a replay asks for the same.

        `q_deg` is for replaying here, `q_model_deg` (range centre = 0) for the static_torque model.
        """
        q_deg = [round(rad2deg(self.goal[i]), 2) for i in self.ids]
        q_model = [round(rad2deg(self.goal[i]) - self.mid_deg(i), 2) for i in self.ids]
        self.poses.append({"name": name, "q_deg": q_deg, "q_model_deg": q_model})
        lift, elbow, flex = (f"{value:g}" for value in q_model[1:4])
        return f"pose {name!r} appended ({len(self.poses)} in the list); static_torque --pose {name}:{lift},{elbow},{flex}"

    def goto(self, q_deg) -> str | None:
        """Move every joint towards the pose at no more than `ramp_deg_s`.

        Returns the guard's reason when it tripped on the way: the arm then holds where it
        stopped. None when the pose was reached.
        """
        target = dict(zip(self.ids, map(deg2rad, q_deg), strict=True))
        step = deg2rad(self.ramp_deg_s) * 0.05
        while True:
            if all(abs(g - target[i]) < 1e-9 for i, g in self.goal.items()):
                return None
            if self.guard.tripped:
                return self.guard.tripped
            goals = [max(self.low[i], min(self.high[i], self.goal[i] + max(-step, min(step, target[i] - self.goal[i])))) for i in self.ids]
            with self.lock:
                self.c.sync_write_goal_position(self.ids, goals)
            self.goal = dict(zip(self.ids, goals, strict=True))
            time.sleep(0.05)

    def visit(self, poses, ask) -> str:
        """Go to each pose, hold a sample there, then ask() what to do ('q' stops)."""
        for pose in poses:
            print(f"  going to {pose['name']!r} ...", end="", flush=True)
            reason = self.goto(pose["q_deg"])
            if reason:
                print(f" stopped by the guard: {reason}")
                return f"stopped on the way to {pose['name']!r}"
            print(" there")
            self.mark(pose["name"])
            if ask().strip().lower() == "q":
                return "stopped"
        return f"visited {len(poses)} pose(s)"

    def latest_text(self) -> str:
        if not self.samples:
            return "no sample yet"
        marker, state = self.samples[-1]
        rows = [
            f"  ID {i} {ARM_JOINTS.get(i, ''):13s} goal {state['goal_deg'][i]:+8.2f}  present {state['present_deg'][i]:+8.2f}"
            f"  err {state['err_deg'][i]:+6.2f} deg  load {state['load_pct'][i]:5.1f}%  {state['temp_c'][i]:.0f} C  {state['volt_v'][i]:.1f} V"
            for i in self.ids
        ]
        return "\n".join([f"t={state['t_s']:6.1f}s  {marker or '-'}", *rows])

    # -- summary

    def summary(self) -> dict:
        """Per logged sample: the extremes of each servo over the samples logged under it."""
        groups = defaultdict(list)
        for marker, state in self.samples:
            if marker:
                groups[marker].append(state)
        return {
            marker: {str(i): _summarise(states, i) for i in self.ids} for marker, states in groups.items()
        }

    def print_summary(self) -> str:
        def cell(value, spec: str, width: int) -> str:
            return format(value, spec) if value is not None else "-".rjust(width)

        lines = ["", "sample            ID joint           max|err| deg  max load %   temp C       min V"]
        for marker, servos in self.summary().items():
            for sid, s in servos.items():
                temp = "-".rjust(11) if s["temp_c"] is None else f"{s['temp_c'][0]:5.1f}-{s['temp_c'][1]:<5.1f}"
                lines.append(
                    f"{marker:17s} {sid:>2s} {s['joint']:14s} {cell(s['max_abs_err_deg'], '10.2f', 10)}  "
                    f"{cell(s['max_load_pct'], '9.1f', 9)}  {temp}  {cell(s['min_volt_v'], '5.2f', 5)}"
                )
        if not self.summary():
            lines.append("(no samples: use `m` to hold and log one)")
        return "\n".join(lines)


def execute(logger: LoadLogger, line: str, ask) -> bool:
    """Run one console line. `ask` reads the next console line (used inside `l`). False = quit."""
    verb, arg = parse_command(line)
    if verb == "quit":
        return False
    if verb == "noop":
        return True
    if verb == "help":
        print(HELP)
    elif verb == "print":
        print(logger.latest_text())
    elif verb == "select":
        if arg in logger.ids:
            logger.selected = arg
            print(f"selected joint {arg}")
        else:
            print(f"no servo {arg}")
    elif verb == "jog":
        sid, k = arg
        print(logger.jog(logger.selected if sid is None else sid, k))
    elif verb == "mark":
        logger.mark(arg)
    elif verb == "append":
        print(logger.append_pose(arg or f"pose{len(logger.poses) + 1}"))
    elif verb == "save":
        save_poses(arg, logger.ids, logger.poses)
        print(f"wrote {len(logger.poses)} pose(s) to {arg}")
    elif verb == "load":
        try:
            poses = load_poses(arg, logger.ids)
        except (OSError, ValueError, KeyError) as e:
            print(f"cannot load {arg}: {e}")
        else:
            print(logger.visit(poses, ask))
    else:
        print(f"unknown command {arg!r} - ? for help")
    return True


def run(logger: LoadLogger, script: str | None) -> None:
    """Console loop. With `script` the commands come from that comma separated string."""
    print(HELP)
    if script is not None:
        for line in script.split(","):
            print(f"jog> {line}")
            if not execute(logger, line, lambda: ""):
                return
        return
    while True:
        try:
            line = input("jog> ")
        except EOFError:
            return
        if not execute(logger, line, input):
            return


def _terminated(signum, frame) -> None:
    raise KeyboardInterrupt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("port", help='serial port of the arm, or "none" for the simulated arm')
    ap.add_argument("--ids", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--tag", default="", help="label for the file names (e.g. pre / post)")
    ap.add_argument("--script", help='commands to run, comma separated, then exit (e.g. "2+,m up,q")')
    ap.add_argument("--poses", type=Path, help="pose list (YAML) to visit at start")
    ap.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    ap.add_argument("--step-deg", type=float, default=2.0, help="jog step in degrees (default 2)")
    ap.add_argument("--max-step-deg", type=float, default=5.0, help="most a single command may move a joint")
    ap.add_argument("--max-move-deg", type=float, default=30.0, help="a jog is refused when a joint is this far from its goal")
    ap.add_argument("--hold-s", type=float, default=5.0, help="length of a logged sample")
    ap.add_argument("--hz", type=float, default=10.0, help="sampling rate")
    ap.add_argument("--ramp-deg-s", type=float, default=15.0, help="speed of the pose list moves")
    args = ap.parse_args(argv)

    real = args.port != "none"
    if real and not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("実機モードは対話ターミナルから実行してください。ドライランは `arm_load_log.py none` です。")
        return 2
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _terminated)  # run the shutdown below instead of dying with torque on
    stem = f"arm_load_{time.strftime('%Y%m%d_%H%M%S')}" + (f"_{args.tag}" if args.tag else "")
    logger = LoadLogger(
        open_rustypot(args.port) if real else SimArm(),
        args.ids,
        csv_path=args.log_dir / f"{stem}.csv",
        step_deg=args.step_deg,
        max_step_deg=args.max_step_deg,
        max_move_deg=args.max_move_deg,
        hold_s=args.hold_s,
        hz=args.hz,
        ramp_deg_s=args.ramp_deg_s,
    )
    try:
        if real:
            print(f"  {describe_servos(logger.c.scan())}")
            print("The arm is live: torque comes on and it holds its present pose. It goes limp when this tool ends.")
            if input("type 'yes' to switch torque on: ").strip().lower() != "yes":
                print("cancelled")
                return 0
        logger.connect()
        logger.start()
        if args.poses:
            print(logger.visit(load_poses(args.poses, args.ids), lambda: ""))
        run(logger, args.script)
    finally:
        logger.disconnect()
        print(logger.print_summary())
        args.log_dir.mkdir(parents=True, exist_ok=True)
        summary_path = logger.csv_path.with_name(f"{stem}_summary.json")
        summary_path.write_text(
            json.dumps({"csv": logger.csv_path.name, "samples": logger.summary(), "poses": logger.poses}, indent=2),
            encoding="utf-8",
        )
        print(f"log: {logger.csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
