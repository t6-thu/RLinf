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

import importlib
import warnings
from dataclasses import dataclass, field
from typing import Optional

from ..hardware import (
    Hardware,
    HardwareConfig,
    HardwareInfo,
    HardwareResource,
    NodeHardwareConfig,
)


@dataclass
class YamHWInfo(HardwareInfo):
    """Hardware information for a Yam robot arm system."""

    config: "YamConfig"


@Hardware.register()
class YamRobot(Hardware):
    """Hardware policy for Yam robot arm systems (CAN bus connected)."""

    HW_TYPE = "Yam"

    @classmethod
    def enumerate(
        cls, node_rank: int, configs: Optional[list["YamConfig"]] = None
    ) -> Optional[HardwareResource]:
        """Enumerate the Yam robot resources on a node.

        Args:
            node_rank: The rank of the node being enumerated.
            configs: The configurations for the hardware on a node.

        Returns:
            Optional[HardwareResource]: Hardware resources, or None if not found.
        """
        assert configs is not None, (
            "Yam hardware requires explicit configurations for CAN channel and camera serials."
        )
        yam_configs: list["YamConfig"] = []
        for config in configs:
            if isinstance(config, YamConfig) and config.node_rank == node_rank:
                yam_configs.append(config)

        if yam_configs:
            yam_infos = []
            cameras = cls.enumerate_cameras()

            for config in yam_configs:
                if config.camera_serials is None:
                    config.camera_serials = list(cameras)

                yam_infos.append(
                    YamHWInfo(
                        type=cls.HW_TYPE,
                        model=cls.HW_TYPE,
                        config=config,
                    )
                )

                if config.disable_validate:
                    continue

                # Validate CAN interface exists
                try:
                    import subprocess

                    result = subprocess.run(
                        ["ip", "link", "show", config.can_channel],
                        capture_output=True,
                        text=True,
                    )
                    if result.returncode != 0:
                        warnings.warn(
                            f"CAN interface '{config.can_channel}' not found on node rank {node_rank}. "
                            f"The robot may not be connected."
                        )
                except Exception as e:
                    warnings.warn(
                        f"Could not validate CAN interface '{config.can_channel}' on node rank {node_rank}: {e}"
                    )

                # Validate camera serials
                if config.camera_serials:
                    try:
                        importlib.import_module("pyrealsense2")
                    except ModuleNotFoundError:
                        warnings.warn(
                            f"pyrealsense2 is not installed on node rank {node_rank}. "
                            f"Camera validation skipped."
                        )
                        continue
                    for serial in config.camera_serials:
                        if serial not in cameras:
                            warnings.warn(
                                f"Camera with serial {serial} for Yam robot is not connected "
                                f"to node rank {node_rank}. Available cameras: {cameras}."
                            )

            return HardwareResource(type=cls.HW_TYPE, infos=yam_infos)
        return None

    @classmethod
    def enumerate_cameras(cls) -> set[str]:
        """Enumerate connected camera serial numbers."""
        cameras: set[str] = set()
        try:
            import pyrealsense2 as rs
        except ImportError:
            return cameras
        for device in rs.context().devices:
            cameras.add(device.get_info(rs.camera_info.serial_number))
        return cameras


@NodeHardwareConfig.register_hardware_config(YamRobot.HW_TYPE)
@dataclass
class YamConfig(HardwareConfig):
    """Configuration for a Yam robot arm system."""

    can_channel: str = "can0"
    """CAN bus channel for the robot (e.g., 'can0')."""

    camera_serials: Optional[list[str]] = None
    """List of camera serial numbers associated with the robot."""

    gripper_type: str = "crank_4310"
    """Gripper type (e.g., 'crank_4310', 'no_gripper', 'yam_teaching_handle')."""

    disable_validate: bool = False
    """Whether to disable validation of CAN interface and camera serials."""

    def __post_init__(self):
        """Post-initialization to validate the configuration."""
        assert isinstance(self.node_rank, int), (
            f"'node_rank' in yam config must be an integer. But got {type(self.node_rank)}."
        )
        assert isinstance(self.can_channel, str) and self.can_channel, (
            f"'can_channel' must be a non-empty string. But got {self.can_channel!r}."
        )
        if self.camera_serials:
            self.camera_serials = list(self.camera_serials)
