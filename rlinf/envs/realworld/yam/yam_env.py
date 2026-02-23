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

import copy
import queue
import time
from dataclasses import dataclass, field
from typing import Optional

import cv2
import gymnasium as gym
import numpy as np

from rlinf.envs.realworld.common.camera import Camera, CameraInfo
from rlinf.envs.realworld.common.video_player import VideoPlayer
from rlinf.scheduler import WorkerInfo, YamHWInfo
from rlinf.utils.logging import get_logger


@dataclass
class YamRobotConfig:
    """Configuration for a Yam robot arm environment."""

    can_channel: str = "can0"
    gripper_type: str = "crank_4310"
    camera_serials: Optional[list[str]] = None
    enable_camera_player: bool = True

    is_dummy: bool = False
    step_frequency: float = 10.0

    # Joint-space reset position (6 joints + gripper)
    reset_joint_pos: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.815, 0.877, -0.594, 0.0, 0.0, 0.988])
    )
    max_num_steps: int = 100
    action_scale: float = 0.05
    image_size: int = 128

    zero_gravity_mode: bool = True


class YamEnv(gym.Env):
    """Yam robot arm environment using i2rt SDK over CAN bus."""

    ARM_DOF = 6
    GRIPPER_DOF = 1

    def __init__(
        self,
        config: YamRobotConfig,
        worker_info: Optional[WorkerInfo],
        hardware_info: Optional[YamHWInfo],
        env_idx: int,
    ):
        self._logger = get_logger()
        self.config = config
        self.hardware_info = hardware_info
        self.env_idx = env_idx
        self.node_rank = 0
        self.env_worker_rank = 0
        if worker_info is not None:
            self.node_rank = worker_info.cluster_node_rank
            self.env_worker_rank = worker_info.rank

        self._num_steps = 0
        self._robot = None

        if not self.config.is_dummy:
            self._setup_hardware()

        self._init_action_obs_spaces()

        if self.config.is_dummy:
            return

        self._open_cameras()
        self.camera_player = VideoPlayer(self.config.enable_camera_player)

    def _setup_hardware(self):
        from i2rt.robots.get_robot import get_yam_robot
        from i2rt.robots.utils import GripperType

        if isinstance(self.hardware_info, YamHWInfo):
            hw_cfg = self.hardware_info.config
            if self.config.can_channel == "can0":
                self.config.can_channel = hw_cfg.can_channel
            if self.config.camera_serials is None:
                self.config.camera_serials = hw_cfg.camera_serials
            if self.config.gripper_type == "crank_4310":
                self.config.gripper_type = hw_cfg.gripper_type

        gripper_type = GripperType.from_string_name(self.config.gripper_type)
        self._robot = get_yam_robot(
            channel=self.config.can_channel,
            gripper_type=gripper_type,
            zero_gravity_mode=self.config.zero_gravity_mode,
        )
        self._logger.info(
            f"Yam robot initialized on CAN channel '{self.config.can_channel}' "
            f"with gripper type '{self.config.gripper_type}'"
        )

    def _init_action_obs_spaces(self):
        action_dim = self.ARM_DOF + self.GRIPPER_DOF
        self.action_space = gym.spaces.Box(
            low=-np.ones(action_dim, dtype=np.float32),
            high=np.ones(action_dim, dtype=np.float32),
        )

        num_cameras = len(self.config.camera_serials) if self.config.camera_serials else 1
        img_size = self.config.image_size

        self.observation_space = gym.spaces.Dict(
            {
                "state": gym.spaces.Dict(
                    {
                        "joint_pos": gym.spaces.Box(
                            -np.inf, np.inf, shape=(self.ARM_DOF,)
                        ),
                        "joint_vel": gym.spaces.Box(
                            -np.inf, np.inf, shape=(self.ARM_DOF + self.GRIPPER_DOF,)
                        ),
                        "gripper_pos": gym.spaces.Box(-1, 1, shape=(self.GRIPPER_DOF,)),
                    }
                ),
                "frames": gym.spaces.Dict(
                    {
                        f"wrist_{k + 1}": gym.spaces.Box(
                            0, 255, shape=(img_size, img_size, 3), dtype=np.uint8
                        )
                        for k in range(num_cameras)
                    }
                ),
            }
        )
        self._base_observation_space = copy.deepcopy(self.observation_space)

    def _open_cameras(self):
        self._cameras: list[Camera] = []
        if self.config.camera_serials is None:
            return
        camera_infos = [
            CameraInfo(name=f"wrist_{i + 1}", serial_number=n)
            for i, n in enumerate(self.config.camera_serials)
        ]
        for info in camera_infos:
            camera = Camera(info)
            if not self.config.is_dummy:
                camera.open()
            self._cameras.append(camera)

    def _close_cameras(self):
        for camera in self._cameras:
            camera.close()
        self._cameras = []

    def _crop_frame(self, frame: np.ndarray, reshape_size: tuple[int, int]) -> np.ndarray:
        h, w, _ = frame.shape
        crop_size = min(h, w)
        start_x = (w - crop_size) // 2
        start_y = (h - crop_size) // 2
        cropped_frame = frame[start_y : start_y + crop_size, start_x : start_x + crop_size]
        resized_frame = cv2.resize(cropped_frame, reshape_size)
        return cropped_frame, resized_frame

    def _get_camera_frames(self) -> dict[str, np.ndarray]:
        frames = {}
        display_frames = {}
        for camera in self._cameras:
            try:
                frame = camera.get_frame()
                reshape_size = self.observation_space["frames"][
                    camera._camera_info.name
                ].shape[:2][::-1]
                cropped_frame, resized_frame = self._crop_frame(frame, reshape_size)
                frames[camera._camera_info.name] = resized_frame[..., ::-1]
                display_frames[camera._camera_info.name] = resized_frame
                display_frames[f"{camera._camera_info.name}_full"] = cropped_frame
            except queue.Empty:
                self._logger.warning(
                    f"Camera {camera._camera_info.name} not producing frames. Retrying in 5s."
                )
                time.sleep(5)
                camera.close()
                self._open_cameras()
                return self._get_camera_frames()

        self.camera_player.put_frame(display_frames)
        return frames

    def _get_observation(self) -> dict:
        if not self.config.is_dummy:
            robot_obs = self._robot.get_observations()
            state = {
                "joint_pos": robot_obs["joint_pos"].astype(np.float32),
                "joint_vel": robot_obs["joint_vel"].astype(np.float32),
                "gripper_pos": robot_obs.get(
                    "gripper_pos", np.zeros(1, dtype=np.float32)
                ).astype(np.float32),
            }
            frames = self._get_camera_frames()
            return copy.deepcopy({"state": state, "frames": frames})
        else:
            return self._base_observation_space.sample()

    def step(self, action: np.ndarray):
        start_time = time.time()
        action = np.clip(action, self.action_space.low, self.action_space.high)

        if not self.config.is_dummy:
            current_pos = self._robot.get_joint_pos()
            arm_delta = action[: self.ARM_DOF] * self.config.action_scale
            target_pos = current_pos.copy()
            target_pos[: self.ARM_DOF] += arm_delta
            # Gripper: pass through directly (0..1 range mapped by SDK)
            target_pos[self.ARM_DOF] = (action[self.ARM_DOF] + 1.0) / 2.0
            self._robot.command_joint_pos(target_pos)

        self._num_steps += 1
        step_time = time.time() - start_time
        time.sleep(max(0, (1.0 / self.config.step_frequency) - step_time))

        observation = self._get_observation()
        reward = self._calc_step_reward(observation)
        terminated = reward == 1.0
        truncated = self._num_steps >= self.config.max_num_steps
        return observation, reward, terminated, truncated, {}

    def _calc_step_reward(self, observation: dict) -> float:
        return 0.0

    def reset(self, seed=None, options=None):
        if not self.config.is_dummy:
            self._move_to_reset()
        self._num_steps = 0
        observation = self._get_observation()
        return observation, {}

    def _move_to_reset(self):
        """Smoothly move to the reset joint position."""
        if self._robot is None:
            return
        self._robot.move_joints(
            np.array(self.config.reset_joint_pos, dtype=np.float32),
            time_interval_s=2.0,
        )

    @property
    def task_description(self):
        return "yam robot arm task"

    @property
    def num_steps(self):
        return self._num_steps

    def close(self):
        if self._robot is not None:
            self._robot.close()
            self._robot = None
        if hasattr(self, "_cameras"):
            self._close_cameras()
