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

"""Servo layout of the SO-ARM 102, shared by its follower and leader.

Unlike the SO-100/101 (six STS3215), a SO-ARM 102 bus mixes three Feetech models. The bus checks
the model number of every motor at connect time, so each joint has to be declared with its real model.
"""

from .motors_bus import Motor, MotorNormMode

SO102_MOTOR_MODELS = {
    "shoulder_pan": "sts3235",
    "shoulder_lift": "sts3250",
    "elbow_flex": "sts3250",
    "wrist_flex": "sts3235",
    "wrist_roll": "sts3215",
    "gripper": "sts3215",
}


def so102_motors(norm_mode_body: MotorNormMode, with_gripper: bool = True) -> dict[str, Motor]:
    """Motors of a SO-ARM 102 bus: IDs 1-5 are the joints, ID 6 the gripper."""
    return {
        joint: Motor(id_, model, MotorNormMode.RANGE_0_100 if joint == "gripper" else norm_mode_body)
        for id_, (joint, model) in enumerate(SO102_MOTOR_MODELS.items(), 1)
        if with_gripper or joint != "gripper"
    }
