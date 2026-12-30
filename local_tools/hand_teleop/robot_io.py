#!/usr/bin/env python
"""Robot side of the hand teleop: a sink that takes arm joint targets and finger curls.

`none` is a dry run: nothing is opened, the arm just follows its targets with a step limit, so the
console and the CSV log show what the real robot would do.

`so102_amazing_hand` drives the real SO-102 + AmazingHand Enhanced through the fork's robot class
(lerobot, and with it torch, is imported only in that mode). The fork's class takes a single
`gripper.pos` for the whole hand, so `move_fingers()` is added for the four fingers. Everything
else (calibration file, speed limit, torque handling) is reused as is.
"""

import logging

from mapping import ARM_JOINTS, FINGERS

logger = logging.getLogger(__name__)

ROBOT_ID = "amazing_hand_follower"
# Calibration file looked up for that id:
# ~/.cache/huggingface/lerobot/calibration/robots/so102_amazing_hand/amazing_hand_follower.json


class NullSink:
    """Dry run. The arm creeps toward its targets by at most `max_step` per tick, like the real
    `max_relative_target` limit does; the fingers follow immediately (the servos are slow anyway)."""

    name = "none"

    def __init__(self, max_step: float = 2.0):
        self.max_step = max_step
        self.present = dict.fromkeys(ARM_JOINTS, 0.0)
        self.fingers = dict.fromkeys(FINGERS, 0.0)

    def connect(self) -> None:
        pass

    def current_joints(self) -> dict[str, float]:
        return dict(self.present)

    def send_arm(self, targets: dict[str, float]) -> dict[str, float]:
        for joint, target in targets.items():
            low, high = self.present[joint] - self.max_step, self.present[joint] + self.max_step
            self.present[joint] = float(max(low, min(target, high)))
        return dict(self.present)

    def send_fingers(self, curls: dict[str, float]) -> dict[str, float]:
        self.fingers = {name: float(curls[name]) for name in FINGERS}
        return dict(self.fingers)

    def disconnect(self) -> None:
        pass


def release_bus_port(bus) -> None:
    """Clear the Feetech SDK `is_using` flag so the next packet is not stuck on "Port is in use!".

    Same recovery as so101-lab `web_remote/session.py` (`_release_bus_port`, F-20261023-01): the
    flag stays set when a sync read or write is interrupted.
    """
    port = getattr(bus, "port_handler", None)
    if port is None:
        return
    try:
        port.is_using = False
        if getattr(port, "is_open", False):
            port.clearPort()
    except Exception:  # noqa: BLE001
        logger.warning("could not release the bus port", exc_info=True)


def _fingers_class(base):
    class SO102AmazingHandFingers(base):
        """SO-102 + AmazingHand with one goal per finger."""

        def move_fingers(self, curls: dict[str, float]) -> None:
            """Servo i of finger f: open angle + curl * (close angle - open angle), as in the fork."""
            angles, speeds = [], []
            for i in range(8):
                ratio = float(curls[FINGERS[i // 2]])
                angles.append(self.OpenAngles[i] + ratio * (self.CloseAngles[i] - self.OpenAngles[i]))
                speeds.append(int(self.MaxSpeed + ratio * (self.CloseSpeeds[i] - self.MaxSpeed)))
            self._move_hand(angles, speeds)

    return SO102AmazingHandFingers


class ForkSink:
    """Real SO-102 arm + AmazingHand through the fork's `so102_amazing_hand` robot class."""

    name = "so102_amazing_hand"

    def __init__(
        self,
        arm_port: str,
        hand_port: str,
        max_relative_target: float,
        robot_id: str = ROBOT_ID,
        wrist_layout: str = "stock",
    ):
        self.arm_port = arm_port
        self.hand_port = hand_port
        self.max_relative_target = max_relative_target
        self.robot_id = robot_id
        self.wrist_layout = wrist_layout
        self.robot = None

    def make_robot(self):
        """The fork's robot object, built but not connected (the console patches its torque
        handling between this and connect())."""
        from lerobot.robots.so_amazing_hand.so102_amazing_hand import (
            SO102AmazingHandFollower,
            SO102AmazingHandFollowerConfig,
        )

        config = SO102AmazingHandFollowerConfig(
            port=self.arm_port,
            hand_port=self.hand_port,
            id=self.robot_id,
            max_relative_target=self.max_relative_target,
            wrist_layout=self.wrist_layout,
        )
        return _fingers_class(SO102AmazingHandFollower)(config)

    def connect(self) -> None:
        self.robot = self.make_robot()
        # Torque stays off while the motors are configured, then the arm holds its pose and the hand opens.
        self.robot.connect()

    def _with_bus_recovery(self, write):
        try:
            return write()
        except Exception:  # noqa: BLE001
            release_bus_port(self.robot.bus)
            logger.warning("bus write failed once, retried after releasing the port", exc_info=True)
            return write()

    def current_joints(self) -> dict[str, float]:
        obs = self._with_bus_recovery(self.robot.get_observation)
        return {joint: float(obs[f"{joint}.pos"]) for joint in ARM_JOINTS}

    def send_arm(self, targets: dict[str, float]) -> dict[str, float]:
        action = {f"{joint}.pos": float(targets[joint]) for joint in ARM_JOINTS}
        sent = self._with_bus_recovery(lambda: self.robot.send_action(action))
        return {key.removesuffix(".pos"): float(value) for key, value in sent.items() if key != "gripper.pos"}

    def send_fingers(self, curls: dict[str, float]) -> dict[str, float]:
        self._with_bus_recovery(lambda: self.robot.move_fingers(curls))
        return {name: float(curls[name]) for name in FINGERS}

    def disconnect(self) -> None:
        """Torque off on the hand and the arm (the arm goes limp), then release both ports."""
        robot, self.robot = self.robot, None
        if robot is None:
            return
        try:
            robot.disconnect()
        except Exception:  # noqa: BLE001
            logger.warning("disconnect failed, forcing the bus port closed", exc_info=True)
            release_bus_port(robot.bus)
            robot.bus.port_handler.closePort()


def make_sink(
    kind: str,
    max_step: float = 2.0,
    arm_port: str | None = None,
    hand_port: str | None = None,
    robot_id: str = ROBOT_ID,
    wrist_layout: str = "stock",
) -> "NullSink | ForkSink":
    if kind == "none":
        return NullSink(max_step)
    if kind == "so102_amazing_hand":
        missing = [name for name, value in (("--arm-port", arm_port), ("--hand-port", hand_port)) if not value]
        if missing:
            raise SystemExit(f"--robot so102_amazing_hand needs {' and '.join(missing)}")
        return ForkSink(arm_port, hand_port, max_step, robot_id, wrist_layout)
    raise SystemExit(f"Unknown --robot {kind!r}")
