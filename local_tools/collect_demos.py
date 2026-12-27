#!/usr/bin/env python
"""Collect tweezer-pick demonstrations as a LeRobot v3.0 dataset (for TurboVLA route B).

Runs the scripted tweezer pick (home -> front -> bottom -> squeeze -> carry up -> release
-> home) --carry-cycles times per episode, while a capture thread owns a LeRobotDataset
and writes one frame per tick: the RealSense (front) and Innomaker (wrist) images, the
present joint positions (state, 13 dim: 5 arm joints in homed degrees + 8 finger servos
in degrees) and the current joint goals (action, same layout/order). Video encoding
happens per episode in the capture thread (the arm is at rest then).

The tweezer is mounted once at the start (--tool-mount window). A bean is placed before
each episode; the script waits for Enter.

Output: ~/.cache/huggingface/lerobot/local/<repo-id>  (the lab convention, so both the
TurboVLA route-A loader and lerobot-train find it; see so101-lab docs/20/23).

Usage:
    python collect_demos.py [--episodes 5] [--fps 20] [--carry-cycles 1]
                            [--front /dev/video8] [--wrist /dev/video0]
                            [--tool-mount 30] [--task "task sentence"]
"""

import argparse
import sys
import threading
import time

import cv2
import numpy as np
import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.motors import MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus, OperatingMode
from lerobot.motors.so_arm102 import so102_motors

from finger_cycle_test import (
    Abort,
    DEFAULT_HAND_PORT,
    DEFAULT_PORT,
    LOG_DIR,
    PINCH_SERVO_IDS,
    HAND_MIDDLE,
    HAND_OPEN_SPEED,
    Sampler,
    Hand,
    clamp_goal,
    deg,
    deg2counts,
    descend_bottom_guarded,
    carry_climb,
    rest,
    staged_ramp,
)

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
FINGER_IDS = list(range(1, 9))
RAW_TO_DEG = 360.0 / 4096.0
# the recorded home of the raise joints (matches the hand-tuned home pose)
HOME_POSE = {"shoulder_lift": 2783, "elbow_flex": 1321, "wrist_flex": 785}


def set_fingers(hand, goals_by_id, finger_goals, speeds):
    ids = sorted(goals_by_id)
    hand.go_servos(ids, [goals_by_id[i] for i in ids], speeds)
    finger_goals.update(goals_by_id)


class CaptureThread(threading.Thread):
    """Owns the dataset. While an episode is active, grabs both cameras, reads the joint
    states and adds one frame per tick. On episode end, encodes and saves it."""

    def __init__(self, dataset, fps, front_dev, wrist_dev, arm_bus, hand, arm_goals, finger_goals, task):
        super().__init__(daemon=True)
        self.dataset = dataset
        self.period = 1.0 / fps
        self.cap_f = cv2.VideoCapture(front_dev)
        self.cap_f.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap_f.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap_w = cv2.VideoCapture(wrist_dev)
        self.cap_w.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap_w.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not (self.cap_f.isOpened() and self.cap_w.isOpened()):
            raise RuntimeError(f"cannot open cameras {front_dev} / {wrist_dev}")
        self.arm_bus = arm_bus
        self.hand = hand
        self.arm_goals = arm_goals  # shared dict, raw counts
        self.finger_goals = finger_goals  # shared dict, degrees
        self.task = task
        self.active = False
        self.save_req = threading.Event()
        self.saved = threading.Event()
        self.running = True
        self.frames_written = 0

    def run(self):
        while self.running:
            tick = time.perf_counter()
            if self.save_req.is_set():
                self.dataset.save_episode()
                self.save_req.clear()
                self.saved.set()
            if self.active:
                ok_f, img_f = self.cap_f.read()
                ok_w, img_w = self.cap_w.read()
                if ok_f and ok_w:
                    state, action = self._state_action()
                    frame = {
                        "observation.images.front": cv2.cvtColor(img_f, cv2.COLOR_BGR2RGB),
                        "observation.images.wrist": cv2.cvtColor(img_w, cv2.COLOR_BGR2RGB),
                        "observation.state": torch.from_numpy(state),
                        "action": torch.from_numpy(action),
                        "task": self.task,
                    }
                    try:
                        self.dataset.add_frame(frame)
                        self.frames_written += 1
                    except Exception as e:  # noqa: BLE001 -- one bad frame must not kill the take
                        print(f"  [capture] add_frame failed: {type(e).__name__}: {e}", flush=True)
            dt = time.perf_counter() - tick
            if dt < self.period:
                time.sleep(self.period - dt)

    def _state_action(self):
        state, action = [], []
        for j in ARM_JOINTS:
            action.append(self.arm_goals[j] * RAW_TO_DEG)
            present = self.arm_bus.sync_read("Present_Position", j, normalize=False)[j]
            state.append(present * RAW_TO_DEG)
        for i in FINGER_IDS:
            action.append(self.finger_goals[i])
            present = self.hand.sync_read_present_position([i])[0]
            state.append(float(np.degrees(present)))
        return np.array(state, dtype=np.float32), np.array(action, dtype=np.float32)

    def start_episode(self):
        self.saved.clear()
        self.active = True

    def end_episode(self, timeout=300):
        self.active = False
        self.save_req.set()
        if not self.saved.wait(timeout=timeout):
            raise RuntimeError("episode encoding did not finish")
        print(f"  [capture] episode saved ({self.frames_written} frames total)", flush=True)

    def stop(self):
        self.running = False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("port", nargs="?", default=DEFAULT_PORT)
    ap.add_argument("--hand-port", default=DEFAULT_HAND_PORT)
    ap.add_argument("--front", default="/dev/video8", help="front camera device (RealSense RGB)")
    ap.add_argument("--wrist", default="/dev/video0", help="wrist camera device (Innomaker)")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--carry-cycles", type=int, default=1, help="pick cycles per episode")
    ap.add_argument("--carry-hold", type=float, default=2.0)
    ap.add_argument("--tool-mount", type=float, default=30.0)
    ap.add_argument("--tool-hold-index", type=float, default=15.0)
    ap.add_argument("--tool-hold-thumb", type=float, default=15.0)
    ap.add_argument("--pinch-index", type=float, default=40.0)
    ap.add_argument("--pinch-thumb", type=float, default=40.0)
    ap.add_argument("--front-elbow", type=float, default=136.0)
    ap.add_argument("--front-lift", type=float, default=-163.0)
    ap.add_argument("--front-wrist", type=float, default=76.0)
    ap.add_argument("--bottom-dlift", type=float, default=-8.0)
    ap.add_argument("--task", default="Pick up the bean with the tweezers and lift it up.")
    ap.add_argument("--repo-id", default=None, help="dataset repo id (default: local/tweezer_bean_pick_<ts>)")
    ap.add_argument("--vcodec", default="libx264")
    args = ap.parse_args()

    repo_id = args.repo_id or f"local/tweezer_bean_pick_{time.strftime('%Y%m%d_%H%M%S')}"
    names = ARM_JOINTS + [f"finger{i}" for i in FINGER_IDS]
    features = {
        "observation.images.front": {"dtype": "video", "shape": (480, 640, 3), "names": ["height", "width", "channels"]},
        "observation.images.wrist": {"dtype": "video", "shape": (480, 640, 3), "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": "float32", "shape": (13,), "names": names},
        "action": {"dtype": "float32", "shape": (13,), "names": names},
    }

    bus = FeetechMotorsBus(
        port=args.port, motors=so102_motors(MotorNormMode.DEGREES, with_gripper=False), calibration=None
    )
    sampler = None
    hand = None
    cap = None
    finger_goals = {i: HAND_MIDDLE[i] for i in FINGER_IDS}
    status = 1
    try:
        bus.connect()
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

        limits = {
            m: (bus.read("Min_Position_Limit", m, normalize=False), bus.read("Max_Position_Limit", m, normalize=False))
            for m in bus.motors
        }
        pos = bus.sync_read("Present_Position", normalize=False)
        print("start pose (deg): " + "  ".join(f"{j}={deg(pos[j]):+.1f}" for j in ARM_JOINTS), flush=True)
        sampler = Sampler(bus, str(LOG_DIR / f"collect_{time.strftime('%Y%m%d_%H%M%S')}.csv"))

        dataset = LeRobotDataset.create(
            repo_id=repo_id,
            fps=args.fps,
            features=features,
            robot_type="so102_amazinghand",
            vcodec=args.vcodec,
        )
        print(f"dataset: {dataset.root}", flush=True)

        hand = Hand(args.hand_port)
        goals = dict(pos)
        cap = CaptureThread(dataset, args.fps, args.front, args.wrist, bus, hand, goals, finger_goals, args.task)
        cap.start()
        bus.sync_write("Goal_Position", goals, normalize=False)
        bus.enable_torque()

        if not was_torqued:
            print("torque ON in 3 s -- keep a hand near the arm ...", flush=True)
            for i in (3, 2, 1):
                time.sleep(1)
                print(f"  {i}", flush=True)

        speeds = [3.0, 3.0, 4.0, 4.0]
        middle = [HAND_MIDDLE[i] for i in (0, 1, 6, 7)]
        finger_ref = [
            HAND_MIDDLE[0] + args.tool_hold_index,
            HAND_MIDDLE[1] - args.tool_hold_index,
            HAND_MIDDLE[6] + args.tool_hold_thumb,
            HAND_MIDDLE[7] - args.tool_hold_thumb,
        ]
        squeeze_g = [
            finger_ref[0] + args.pinch_index,
            finger_ref[1] - args.pinch_index,
            finger_ref[2] + args.pinch_thumb,
            finger_ref[3] - args.pinch_thumb,
        ]
        top_lift = clamp_goal("shoulder_lift", 4096, limits)
        front_elbow_raw = HOME_POSE["elbow_flex"] + deg2counts(args.front_elbow)
        fold_floor = front_elbow_raw - deg2counts(40)

        if args.tool_mount > 0:
            print(f"tool mount window: {args.tool_mount:.0f} s -- slide the tweezer between the fingertips", flush=True)
            set_fingers(hand, {i: HAND_MIDDLE[i] for i in FINGER_IDS}, finger_goals, [HAND_OPEN_SPEED] * 8)
            rest(sampler, goals, args.tool_mount, "tool_mount")
        set_fingers(hand, {i: g for i, g in zip(PINCH_SERVO_IDS, finger_ref)}, finger_goals, speeds)
        rest(sampler, goals, 2.0, "tool_grip")

        def pick_cycle(tag):
            front_t = {
                "shoulder_lift": goals["shoulder_lift"] + deg2counts(args.front_lift),
                "elbow_flex": goals["elbow_flex"] + deg2counts(args.front_elbow),
                "wrist_flex": goals["wrist_flex"] + deg2counts(args.front_wrist),
            }
            staged_ramp(bus, front_t, goals, limits, sampler, f"{tag}_front")
            rest(sampler, goals, 1.0, f"{tag}_front_settle")
            bottom_t = dict(front_t)
            bottom_t["shoulder_lift"] += deg2counts(args.bottom_dlift)
            descend_bottom_guarded(bus, bottom_t, goals, limits, sampler, hand, fcsv, f"{tag}_bottom", finger_ref)
            rest(sampler, goals, 1.0, f"{tag}_bottom_settle")
            set_fingers(hand, {i: g for i, g in zip(PINCH_SERVO_IDS, squeeze_g)}, finger_goals, speeds)
            rest(sampler, goals, 2.0, f"{tag}_pinch")
            carry_climb(bus, top_lift, goals, limits, sampler, hand, squeeze_g, fcsv, f"{tag}_carry", fold_floor)
            rest(sampler, goals, args.carry_hold, f"{tag}_top")
            set_fingers(hand, {i: g for i, g in zip(PINCH_SERVO_IDS, finger_ref)}, finger_goals, speeds)
            rest(sampler, goals, 1.5, f"{tag}_release")
            staged_ramp(bus, HOME_POSE, goals, limits, sampler, f"{tag}_home")
            rest(sampler, goals, 1.0, f"{tag}_home_settle")

        for ep in range(1, args.episodes + 1):
            input(f"\n[ep {ep}/{args.episodes}] 豆を白ボードの把持位置に置いたら Enter → ")
            cap.start_episode()
            try:
                for cycle in range(1, args.carry_cycles + 1):
                    pick_cycle(f"ep{ep}c{cycle}")
            except Abort as e:
                print(f"\nABORT during episode {ep}: {e}", flush=True)
                cap.end_episode()
                status = 1
                break
            cap.end_episode()
            print(f"[ep {ep}] done", flush=True)
        status = status if status == 1 else 0
        cap.stop()
        print(f"\ncollection done: {dataset.root} ({cap.frames_written} frames)", flush=True)
        return status
    except Abort as e:
        print(f"\nABORT: {e}", flush=True)
        return 1
    except KeyboardInterrupt:
        print("\ninterrupted", flush=True)
        return 130
    except Exception as e:  # noqa: BLE001 -- even on a bug, drop the torque before quitting
        print(f"\nERROR: {type(e).__name__}: {e}", flush=True)
        return 1
    finally:
        try:
            if hand is not None:
                hand.shutdown()
        except Exception:
            pass
        try:
            bus.disable_torque()
            bus.disconnect()
        except Exception:
            pass
        if sampler:
            sampler.close()


if __name__ == "__main__":
    sys.exit(main())
