#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.so_arm102 import SO102_LAYOUTS, so102_motors

from ..config import RobotConfig
from .config_so_amazing_hand import SO101AmazingHandFollowerConfig
from .so_amazing_hand import SO101AmazingHandFollower


@RobotConfig.register_subclass("so102_amazing_hand")
@dataclass
class SO102AmazingHandFollowerConfig(SO101AmazingHandFollowerConfig):
    """SO-ARM 102 follower arm with an AmazingHand Enhanced (8x Feetech STS3032) as end-effector."""

    # The Enhanced hand uses STS3032 servos (STS bus), not the SCS0009 of the standard hand.
    hand_servo_family: str = "sts"
    hand_max_speed: int = 10

    # Middle positions depend on how the servo horns were mounted. Measure them on your own hand
    # (torque off, fingers in the middle pose) and put the values here.
    # These were measured on 2026-12-11 with `local_tools/hand_pose_logger.py`.
    hand_middle_pos: list[float] = field(
        default_factory=lambda: [-22.2, -18.5, -10.7, -15.7, -12.5, -0.9, 9.5, 16.4]
    )

    # Angles of the official AmazingHand-Enhanced demo (`AmazingHand-Enhanced_Demo_R.py`).
    hand_open_angles: list[float] = field(default_factory=lambda: [-30.0, 30.0] * 4)
    hand_close_angles: list[float] = field(
        default_factory=lambda: [80.0, -80.0, 80.0, -80.0, 80.0, -80.0, 70.0, -70.0]
    )

    # Servo models of the arm bus: "stock", or "wrist_sts3250" once servos 4 and 5 are STS3250.
    # The swapped arm needs its own calibration: give it its own `id` too.
    wrist_layout: str = "stock"

    def __post_init__(self):
        super().__post_init__()
        if self.wrist_layout not in SO102_LAYOUTS:
            raise ValueError(
                f"Unknown wrist_layout {self.wrist_layout!r}; choose one of {', '.join(SO102_LAYOUTS)}"
            )


class SO102AmazingHandFollower(SO101AmazingHandFollower):
    """SO-ARM 102 follower where the gripper servo #6 is replaced by an AmazingHand Enhanced."""

    config_class = SO102AmazingHandFollowerConfig
    name = "so102_amazing_hand"

    def _arm_motors(self, norm_mode_body: MotorNormMode) -> dict[str, Motor]:
        return so102_motors(norm_mode_body, with_gripper=False, layout=self.config.wrist_layout)

    def configure(self) -> None:
        # Hold the arm and the fingers where they are before torque is enabled: after a power cycle the
        # goal position of the servos is 0, and they would run to it as soon as torque is on. The hold is
        # verified by a read-back with one retry — a hold write that silently failed (dropped status
        # packet) would let the servos run to their stale goals the moment the parent configure()'s
        # torque-disabled block re-enables torque.
        present = self.bus.sync_read("Present_Position", normalize=False)
        goals = None
        for _attempt in (1, 2):
            self.bus.sync_write("Goal_Position", present, normalize=False)
            goals = self.bus.sync_read("Goal_Position", normalize=False)
            if all(int(goals[motor]) == int(value) for motor, value in present.items()):
                break
        else:
            unmoved = [motor for motor, value in present.items() if int(goals[motor]) != int(value)]
            raise RuntimeError(f"Failed to hold the present pose before enabling torque on: {unmoved}")
        servo_ids = list(range(1, 9))
        self.hand.sync_write_goal_speed(servo_ids, [self.MaxSpeed] * 8)
        self.hand.sync_write_goal_position(servo_ids, self.hand.sync_read_present_position(servo_ids))
        super().configure()
