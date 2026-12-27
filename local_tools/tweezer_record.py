#!/usr/bin/env python
"""Record tweezer-pick trials for `tweezer_trial.py` and `robot_node.py`.

One directory per session (default local_tools/logs/trials/<YYYYmmdd_HHMMSS>/):

    session.json                            parameters, ports, cameras, start pose, limits
    trials.jsonl                            one line per trial: outcome, stage reached, readings at every stage boundary
    events.jsonl                            one line per stage and per trial start/end, in the shape of an LT-Mem event
    trial_<nnn>_<stage>_{front,wrist}.jpg   both cameras at every stage boundary
    trial_<nnn>_front.mp4                   the front camera for the whole trial (cv2 mp4v: ffmpeg is not on this Pi)

LT-Mem is a scene memory: its events are session / object / event / from / to / displacement_m. A trial here
knows stages but no positions, so from, to and displacement_m stay null until something estimates them.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2

RECORD_SCHEMA = "tweezer_trial/v1"
EVENT_SCHEMA = "tweezer_trial_event/v1"
OUTCOMES = ("success", "no_reach", "no_grasp", "slip", "disturb", "unlabeled")
JPEG_QUALITY = 85


def stamp() -> str:
    """Session and file names: local time to the second."""
    return time.strftime("%Y%m%d_%H%M%S")


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def save_jpeg(path: Path, frame) -> bool:
    ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if ok:
        buffer.tofile(str(path))
    return bool(ok)


class Cameras:
    """The two USB cameras, read by one thread so the control loop never waits for a frame.

    `snapshot` returns the latest frame of each camera (BGR, as OpenCV reads them). While a trial video is
    open, the thread writes every front frame to it. Only the thread touches the cameras and the writer.
    """

    def __init__(self, devices: dict[str, str], *, width: int = 640, height: int = 480, fps: float = 10.0) -> None:
        self.devices = dict(devices)
        self.width, self.height, self.fps = width, height, fps
        self.caps = {}
        self.latest = {}
        self.reads = {name: 0 for name in devices}  # frames read since start
        self.video = None
        self._lock = threading.Lock()
        self._thread = None
        self._running = False

    def open(self):
        for name, device in self.devices.items():
            cap = cv2.VideoCapture(device)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            if not cap.isOpened():
                cap.release()
                self.close()
                raise RuntimeError(f"cannot open camera {name} at {device}")
            self.caps[name] = cap

    def start(self):
        if self._thread is None:
            self._running = True
            self._thread = threading.Thread(target=self._run, name="cameras", daemon=True)
            self._thread.start()

    def _run(self):
        period = 1.0 / self.fps
        while self._running:
            tick = time.perf_counter()
            for name, cap in self.caps.items():
                ok, frame = cap.read()
                if not ok:
                    continue  # keep the last frame of that camera
                self.reads[name] += 1
                with self._lock:
                    self.latest[name] = frame
            with self._lock:
                front = self.latest.get("front")
                if self.video is not None and front is not None:
                    self.video.write(front)
            left = period - (time.perf_counter() - tick)
            if left > 0:
                time.sleep(left)

    def snapshot(self) -> dict:
        """The latest frame of every camera (a copy), or None for a camera that gave none yet."""
        with self._lock:
            return {name: None if frame is None else frame.copy() for name, frame in self.latest.items()}

    def start_trial(self, path, fps) -> bool:
        """Open the trial video at the size the camera really delivers. False when the writer did not open."""
        self.stop_trial()
        with self._lock:
            frame = self.latest.get("front")
            self.video = None
        size = (frame.shape[1], frame.shape[0]) if frame is not None else (self.width, self.height)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not writer.isOpened():
            print("  [record] cannot open the trial video -- recording without video", flush=True)
            return False
        with self._lock:
            self.video = writer
        return True

    def stop_trial(self):
        with self._lock:
            video, self.video = self.video, None
        if video is not None:
            video.release()

    def close(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self.stop_trial()
        for cap in self.caps.values():
            cap.release()
        self.caps = {}


class TrialRecorder:
    """Writes one session directory. Every call comes from the thread that drives the arm."""

    def __init__(self, root, cameras, *, session: str | None = None, video: bool = True, video_fps: float = 10.0):
        self.cameras = cameras
        self.video = video
        self.video_fps = video_fps
        self.session = session or stamp()
        self.dir = Path(root) / self.session
        for n in range(1, 100):  # two sessions within one second
            try:
                self.dir.mkdir(parents=True, exist_ok=False)
                break
            except FileExistsError:
                self.session = f"{self.session}_{n}"
                self.dir = Path(root) / self.session
        else:
            raise FileExistsError(self.dir)
        self._trials = open(self.dir / "trials.jsonl", "a", encoding="utf-8")
        self._events = open(self.dir / "events.jsonl", "a", encoding="utf-8")
        self.finished = 0  # trials written
        self.on_event = None  # optional: called with every event row, right after it is written

    def write_session(self, meta: dict) -> None:
        payload = {"schema": RECORD_SCHEMA, "session": self.session, "created": now_iso(), **meta}
        text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        (self.dir / "session.json").write_text(text, encoding="utf-8")

    def event(self, **fields) -> None:
        """One line in events.jsonl: LT-Mem's event fields (positions still unknown) plus the stage."""
        row = {
            "schema": EVENT_SCHEMA,
            "session": self.session,
            "object": "tweezers",
            "from": None,
            "to": None,
            "displacement_m": None,
            "source": "tweezer_trial",
        }
        row.update(fields)
        self._events.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._events.flush()
        if self.on_event is not None:
            self.on_event(dict(row))

    def begin_trial(self, number: int, task: str) -> TrialRecord:
        record = TrialRecord(self, number, task)
        if self.video and self.cameras is not None:
            name = f"trial_{number:03d}_front.mp4"
            if self.cameras.start_trial(self.dir / name, self.video_fps):
                record.video = name
        self.event(trial=number, event="TRIAL_START", stage=None, t=0.0)
        return record

    def _write_trial(self, record: dict) -> None:
        self._trials.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._trials.flush()
        self.finished += 1

    def close(self):
        for handle in (self._trials, self._events):
            handle.close()


class TrialRecord:
    """One trial while it runs. `finish` closes the video and writes the trial's line to trials.jsonl."""

    def __init__(self, recorder: TrialRecorder, number: int, task: str) -> None:
        self.recorder = recorder
        self.number = number
        self.task = task
        self.started = now_iso()
        self.stages = []
        self.video = None  # file name, or None
        self.outcome = None
        self.judge = None  # who labeled it, with the probabilities: set by the label function if it wants

    def stage(self, name: str, t: float, readings: dict, *, extra: dict | None = None) -> None:
        """Snapshot both cameras and remember the readings at a stage boundary."""
        shots = {}
        frames = self.recorder.cameras.snapshot() if self.recorder.cameras is not None else {}
        for cam, frame in frames.items():
            if frame is None:
                continue
            path = self.recorder.dir / f"trial_{self.number:03d}_{name}_{cam}.jpg"
            if save_jpeg(path, frame):
                shots[cam] = path.name
        row = {"name": name, "t": round(t, 2), "snapshot": shots, **readings}
        if extra:
            row.update(extra)
        self.stages.append(row)
        self.recorder.event(trial=self.number, event="STAGE", stage=name, t=round(t, 2))

    def finish(
        self,
        outcome: str,
        *,
        labeled_by: str | None,
        reached_stage: str,
        seconds: float,
        params: dict,
        notes: str,
    ) -> dict:
        if self.recorder.cameras is not None:
            self.recorder.cameras.stop_trial()
        self.outcome = outcome
        record = {
            "schema": RECORD_SCHEMA,
            "session": self.recorder.session,
            "trial": self.number,
            "task": self.task,
            "started": self.started,
            "ended": now_iso(),
            "seconds": round(seconds, 2),
            "reached_stage": reached_stage,
            "outcome": outcome,
            "labeled_by": labeled_by,
            "judge": self.judge,
            "params": params,
            "stages": self.stages,
            "video": self.video,
            "notes": notes,
        }
        self.recorder.event(
            trial=self.number,
            event="TRIAL_END",
            stage=reached_stage,
            t=round(seconds, 2),
            outcome=outcome,
            labeled_by=labeled_by,
        )
        self.recorder._write_trial(record)
        return record
