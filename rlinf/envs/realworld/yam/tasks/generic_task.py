# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field

import numpy as np

from ..yam_env import YamEnv, YamRobotConfig


@dataclass
class YamGenericConfig(YamRobotConfig):
    """Config for a generic Yam task. Reward is always 0 (use external reward)."""

    task_name: str = "generic"
    reset_joint_pos: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.815, 0.877, -0.594, 0.0, 0.0, 0.988])
    )


class YamGenericTask(YamEnv):
    """Generic Yam task environment. Uses external reward (e.g., from VLM or human)."""

    def __init__(self, override_cfg, worker_info=None, hardware_info=None, env_idx=0):
        config = YamGenericConfig(**override_cfg)
        super().__init__(config, worker_info, hardware_info, env_idx)

    @property
    def task_description(self):
        return self.config.task_name if hasattr(self.config, "task_name") else "yam generic task"
