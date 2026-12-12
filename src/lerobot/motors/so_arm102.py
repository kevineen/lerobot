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

# Wrist flex and wrist roll replaced by STS3250. Only the model numbers differ: the three models
# share one control table, so a joint declared as "sts3250" behaves like the others.
SO102_MOTOR_MODELS_WRIST_STS3250 = SO102_MOTOR_MODELS | {"wrist_flex": "sts3250", "wrist_roll": "sts3250"}

SO102_LAYOUTS = {
    "stock": SO102_MOTOR_MODELS,
    "wrist_sts3250": SO102_MOTOR_MODELS_WRIST_STS3250,
}


def so102_motors(
    norm_mode_body: MotorNormMode, with_gripper: bool = True, layout: str = "stock"
) -> dict[str, Motor]:
    """Motors of a SO-ARM 102 bus: IDs 1-5 are the joints, ID 6 the gripper.

    `layout` names the servo models on the bus: "stock", or "wrist_sts3250" once wrist_flex and
    wrist_roll have been replaced by STS3250. A wrong layout fails at connect time.
    """
    if layout not in SO102_LAYOUTS:
        raise ValueError(f"unknown SO-ARM 102 layout {layout!r}; choose one of {', '.join(SO102_LAYOUTS)}")
    return {
        joint: Motor(id_, model, MotorNormMode.RANGE_0_100 if joint == "gripper" else norm_mode_body)
        for id_, (joint, model) in enumerate(SO102_LAYOUTS[layout].items(), 1)
        if with_gripper or joint != "gripper"
    }
