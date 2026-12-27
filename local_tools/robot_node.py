#!/usr/bin/env python
"""dora robot node: the SO-102 + AmazingHand (or its simulation) in a dataflow, with sim2rl's message contract.

The messages have the shape of sim2rl's sim_node (src/sim2rl/dora_nodes/sim_node.py), so the existing agent_node
(Jev-Omni and the other choice agents) needs no change:

    outputs  state        JSON: state / state_text / options / goal / sim / robot / task, plus phase and error
             image        JPEG: the front and wrist cameras side by side
             image_front, image_wrist   JPEG: each camera on its own
             log          JSON: one per command (cmd, executed, error) and one per finished trial
             events       JSON: the session's event lines as they are written to events.jsonl
    inputs   command      text, the agent_server grammar: help | status | home | skill tweezer_pick |
                          label <outcome> | abort. A bare outcome ("success") is a label too: that is what
                          agent_node sends back
             decision     JSON: agent_node's decision log. The probabilities of a label land in the trial record
             tick         timer: flushes what the trial thread produced (that thread never sends itself)

The arm is touched only by `home` and `skill tweezer_pick`, and put down by STOP: starting the dataflow moves
nothing. A trial runs in a thread; `abort` and STOP end it the safe way (home, down to the start pose, torque
off), and the node then has to be restarted before it moves the arm again. At the hold the node asks for a
label: `goal` carries the judge's question and `options` the outcomes, and the option the agent sends back
becomes the trial's label. No answer within ROBOT_LABEL_TIMEOUT seconds leaves it unlabeled.

Environment: ROBOT_DRY_RUN=1 (simulated hardware, fake_hardware.py), ROBOT_OUT (session root), ROBOT_CONFIG
(trial parameters), ROBOT_LABEL_TIMEOUT, and as the flags of tweezer_trial.py without the dashes:
ROBOT_PORT, ROBOT_HAND_PORT, ROBOT_FRONT, ROBOT_WRIST, ROBOT_NO_VIDEO, ROBOT_REALTIME, ROBOT_SIM_TOUCH_AT.
With agent_node, set JEVA_MAX_STEPS=0: it would otherwise stop deciding after 400 sampler cycles (20 s).
"""

from __future__ import annotations

import json
import os
import queue
import threading

import cv2
import numpy as np
import pyarrow as pa

import tweezer_trial
from arm_support_test import Abort
from tweezer_record import OUTCOMES
from tweezer_trial import TrialRunner

SKILL = "tweezer_pick"
IDLE_OPTIONS = [f"skill {SKILL}", "status", "home"]
#: The outcomes a judge can pick from at the hold (not "disturb" or "unlabeled": those are the node's own).
JUDGE_OPTIONS = ["success", "no_grasp", "no_reach", "slip"]
#: What a judge is asked at the hold. agent_node wraps it as "GOAL: ... Choose the single best next action".
JUDGE_GOAL = (
    "Judge the tweezer pick shown in the image (left: front camera, right: wrist camera; the arm is at its "
    "hold). success = the tweezers are held between the fingers, off the table. no_grasp = the fingers closed "
    "on nothing or next to the tweezers. no_reach = the hand did not get to the tweezers. slip = the tweezers "
    "were picked up but dropped on the way."
)
COMMANDS = [
    "help",
    "status",
    "home",
    f"skill {SKILL}",
    "label <outcome>   outcomes: " + " | ".join(OUTCOMES),
    "abort",
]
JPEG_QUALITY = 80  # as sim2rl's encode_jpeg


# --- Arrow, as sim2rl/dora_nodes/io_utils.py ------------------------------------------------------


def encode_text(text: str) -> pa.Array:
    return pa.array([text])


def encode_json(obj) -> pa.Array:
    return encode_text(json.dumps(obj, ensure_ascii=False))


def encode_binary(data: bytes) -> pa.Array:
    return pa.array([bytes(data)])


def _first(value):
    items = value.to_pylist() if hasattr(value, "to_pylist") else list(value)
    if len(items) != 1:
        msg = f"expected an Arrow array of length 1, got {len(items)}"
        raise ValueError(msg)
    return items[0]


def decode_text(value) -> str:
    first = _first(value)
    return first.decode() if isinstance(first, bytes) else str(first)


def decode_json(value):
    return json.loads(decode_text(value))


def encode_jpeg(frame) -> bytes | None:
    ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return buffer.tobytes() if ok else None


def side_by_side(front, wrist):
    """Both cameras in one frame, or whichever exists; None when neither does."""
    if front is None:
        return wrist
    if wrist is None:
        return front
    if front.shape[:2] != wrist.shape[:2]:  # keep it simple: no rescaling of a camera that delivers another size
        return front
    return np.hstack([front, wrist])


# --- the node's logic, without dora ----------------------------------------------------------------


class RobotLoop:
    """Commands in; messages out through `send(port, arrow_array)`.

    `on_command`, `on_decision` and `pump` run on the node's own thread, and only they call `send`. Everything
    that touches the arm runs on the trial thread.
    """

    def __init__(self, runner: TrialRunner, send, *, label_timeout_s: float = 120.0) -> None:
        self.runner = runner
        self.send = send
        self.label_timeout_s = label_timeout_s
        self.worker = None
        self.phase = "idle"  # idle | running | awaiting_label
        self.error = None  # why the last job with the arm ended
        self.last_decision = None  # agent_node's latest decision log
        self._state_wanted = False
        self._label_answer = None
        self._label_event = threading.Event()
        self._lock = threading.Lock()
        self._events = queue.Queue()
        self._logs = queue.Queue()
        runner.label_fn = self._wait_for_label

    # --- from the dataflow -----------------------------------------------------------------------

    def on_command(self, text: str) -> dict:
        cmd = " ".join(text.split())
        log = {"cmd": cmd, "executed": []}
        parts = cmd.split()
        verb = parts[0].lower() if parts else ""
        if not parts:
            log["error"] = "empty command"
        elif verb == "help":
            log["help"] = COMMANDS
        elif verb == "status":
            self._state_wanted = True
            log["executed"].append("status")
        elif verb == "abort":
            if self.busy():
                self.runner.request_abort()
                with self._lock:
                    self._label_event.set()
                log["executed"].append("abort requested")
            else:
                log["error"] = "nothing is running"
        elif verb == "label" and len(parts) == 2:
            self._label(parts[1].lower(), log)
        elif verb in OUTCOMES:  # agent_node sends the chosen option back as it is
            self._label(verb, log)
        elif verb == "home" and len(parts) == 1:
            self._start("home", log, self.runner.go_home)
        elif verb == "skill" and len(parts) == 2 and parts[1] == SKILL:
            self._start(cmd, log, self.runner.run_trial)
        else:
            log["error"] = f"unknown command {cmd!r}: help lists them"
        if "error" in log:
            print(f"[robot_node] {cmd!r}: {log['error']}", flush=True)
        self.send("log", encode_json(log))
        return log

    def on_decision(self, log) -> None:
        if isinstance(log, dict) and log.get("type") == "decision":
            self.last_decision = log

    def pump(self) -> None:
        """Send what piled up: event lines, trial logs, a state that was asked for."""
        self._drain(self._events, "events")
        self._drain(self._logs, "log")
        if self._state_wanted:
            self._state_wanted = False
            self.send_state()

    def shutdown(self, timeout: float = 180.0) -> None:
        """STOP, or the end of the dataflow: end a running trial the safe way, then put the arm down."""
        self.runner.request_abort()
        with self._lock:
            self._label_event.set()
        worker = self.worker
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout)
            if worker.is_alive():
                print("[robot_node] the trial thread did not stop in time -- leaving the arm to it", flush=True)
                return
        self._put_arm_down()

    # --- state -----------------------------------------------------------------------------------

    def busy(self) -> bool:
        return self.worker is not None and self.worker.is_alive()

    def state_payload(self) -> dict:
        awaiting = self.phase == "awaiting_label"
        return {
            "state": self.runner.state_payload(),
            "state_text": self.runner.state_text(),
            "options": list(JUDGE_OPTIONS) if awaiting else list(IDLE_OPTIONS),
            "goal": JUDGE_GOAL if awaiting else self.runner.task,
            "sim": "dry-run" if self.runner.dry_run else "real",
            "robot": "so102_amazinghand",
            "task": self.runner.task,
            "phase": self.phase,
            "error": self.error,
        }

    def send_state(self) -> None:
        self.send("state", encode_json(self.state_payload()))
        frames = self.runner.cameras.snapshot()
        front, wrist = frames.get("front"), frames.get("wrist")
        front_jpeg, wrist_jpeg = encode_jpeg(front), encode_jpeg(wrist)
        if front_jpeg:
            self.send("image_front", encode_binary(front_jpeg))
        if wrist_jpeg:
            self.send("image_wrist", encode_binary(wrist_jpeg))
        both = encode_jpeg(side_by_side(front, wrist))
        if both:
            self.send("image", encode_binary(both))

    # --- the trial thread ------------------------------------------------------------------------

    def _start(self, name: str, log: dict, job) -> None:
        if self.busy():
            log["error"] = "busy: the arm is busy (abort it first)"
            return
        self.worker = threading.Thread(target=self._work, args=(name, job), name="arm", daemon=True)
        self.worker.start()
        log["executed"].append("started")

    def _work(self, name: str, job) -> None:
        self.phase = "running"
        self.error = None
        log = {"cmd": name, "executed": []}
        try:
            self.runner.setup()
            self.runner.recorder.on_event = self._events.put
            job()
            log["executed"].append(name)
        except Abort as e:
            self.error = f"abort: {e}"
            self._put_arm_down()
        except Exception as e:  # noqa: BLE001 -- the arm goes down on a bug too
            self.error = f"{type(e).__name__}: {e}"
            self._put_arm_down()
        finally:
            self.phase = "idle"
            log["type"] = "trial" if name.startswith("skill") else "home"
            if self.error is not None:
                log["error"] = self.error
            record = self.runner.last_record
            if log["type"] == "trial" and record is not None:
                log["trial"] = {k: record[k] for k in ("trial", "outcome", "labeled_by", "reached_stage", "seconds")}
            self._logs.put(log)

    def _put_arm_down(self) -> None:
        try:
            self.runner.close()
        except Exception as e:  # noqa: BLE001
            self.error = (self.error or "") + f" | could not put the arm down: {type(e).__name__}: {e}"

    def _label(self, outcome: str, log: dict) -> None:
        if outcome not in OUTCOMES:
            log["error"] = f"unknown label {outcome!r}: " + " | ".join(OUTCOMES)
            return
        with self._lock:
            if self.phase != "awaiting_label":
                log["error"] = "no trial is waiting for a label"
                return
            self._label_answer = outcome
            self._label_event.set()
        log["executed"].append(f"label {outcome}")

    def _wait_for_label(self, record, reached_stage: str):
        """The runner's label function, called on the trial thread at the hold: ask the dataflow and wait."""
        with self._lock:
            self._label_answer = None
            self._label_event.clear()
        self._state_wanted = True  # the next pump sends the judge's question (set before the phase says so)
        self.phase = "awaiting_label"
        answered = self._label_event.wait(self.label_timeout_s if self.label_timeout_s > 0 else None)
        with self._lock:
            answer, self._label_answer = self._label_answer, None
        self.phase = "running"
        if not answered or answer is None:
            return None
        decision = self.last_decision
        if decision is not None and decision.get("cmd") == answer:
            record.judge = {k: decision.get(k) for k in ("agent", "options", "probs", "choice", "cmd")}
            return answer, "", f"agent:{decision.get('agent')}"
        return answer, "", "command"

    def _drain(self, pending: queue.Queue, port: str) -> None:
        while True:
            try:
                row = pending.get_nowait()
            except queue.Empty:
                return
            self.send(port, encode_json(row))


# --- wiring ----------------------------------------------------------------------------------------


def make_runner_from_env() -> TrialRunner:
    """The runner this node drives, from ROBOT_* (see the module docstring)."""
    env = os.environ

    def flag(name: str) -> bool:
        return env.get(name, "").strip().lower() in ("1", "true", "yes")

    argv = [env["ROBOT_PORT"]] if env.get("ROBOT_PORT") else []  # the serial port is a positional argument
    for name, option in (
        ("ROBOT_DRY_RUN", "--dry-run"),
        ("ROBOT_REALTIME", "--realtime"),
        ("ROBOT_NO_VIDEO", "--no-video"),
    ):
        if flag(name):
            argv.append(option)
    for name, flag in (
        ("ROBOT_OUT", "--out"),
        ("ROBOT_CONFIG", "--config"),
        ("ROBOT_HAND_PORT", "--hand-port"),
        ("ROBOT_FRONT", "--front"),
        ("ROBOT_WRIST", "--wrist"),
        ("ROBOT_SIM_TOUCH_AT", "--sim-touch-at"),
    ):
        if env.get(name):
            argv += [flag, env[name]]
    return tweezer_trial.make_runner(tweezer_trial.build_parser().parse_args(argv))


def main() -> None:
    from dora import Node

    runner = make_runner_from_env()
    node = Node()
    loop = RobotLoop(runner, node.send_output, label_timeout_s=float(os.environ.get("ROBOT_LABEL_TIMEOUT", "120")))
    print(
        f"[robot_node] {'dry run on simulated hardware' if runner.dry_run else 'REAL ARM: keep a hand near it'}; "
        f"records under {runner.out_dir}",
        flush=True,
    )
    try:
        for event in node:
            if event["type"] == "STOP":
                break
            if event["type"] != "INPUT":
                continue
            if event["id"].endswith("command"):
                loop.on_command(decode_text(event["value"]))
            elif event["id"].endswith("decision"):
                loop.on_decision(decode_json(event["value"]))
            loop.pump()
    finally:
        loop.shutdown()
        loop.pump()


if __name__ == "__main__":
    main()
