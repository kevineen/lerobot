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

from dataclasses import dataclass

from lerobot.motors import MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus
from lerobot.motors.so_arm102 import so102_motors

from ..config import TeleoperatorConfig
from ..teleoperator import Teleoperator
from .config_so_leader import SOLeaderConfig
from .so_leader import SOLeader


@TeleoperatorConfig.register_subclass("so102_leader")
@dataclass
class SO102LeaderTeleopConfig(TeleoperatorConfig, SOLeaderConfig):
    pass


class SO102Leader(SOLeader):
    """SO-ARM 102 leader: same joints as the SO-101 leader, with the SO-ARM 102 servo models."""

    config_class = SO102LeaderTeleopConfig
    name = "so102_leader"

    def __init__(self, config: SO102LeaderTeleopConfig):
        # Same as SOLeader.__init__, with the SO-ARM 102 motor layout on the bus.
        Teleoperator.__init__(self, config)
        self.config = config
        norm_mode_body = MotorNormMode.DEGREES if config.use_degrees else MotorNormMode.RANGE_M100_100
        self.bus = FeetechMotorsBus(
            port=self.config.port,
            motors=so102_motors(norm_mode_body),
            calibration=self.calibration,
        )
