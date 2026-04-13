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
"""OpenPI transforms for the Yam robot arm (6-DOF arm + 1-DOF gripper, joint-space control)."""

import dataclasses

import einops
import numpy as np
from openpi import transforms
from openpi.models import model as _model


# Yam state layout after alphabetical sort in RealWorldEnv._wrap_obs:
#   gripper_pos (1) + joint_pos (6) + joint_vel (7) = 14 dims
YAM_STATE_DIM = 14
YAM_ACTION_DIM = 7  # 6 arm joints + 1 gripper


def make_yam_example() -> dict:
    """Creates a random input example for the Yam policy."""
    return {
        "observation/image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/state": np.random.rand(YAM_STATE_DIM).astype(np.float32),
        "prompt": "do something",
    }


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class YamInputs(transforms.DataTransformFn):
    """Transform env observations into the OpenPI model input format for Yam.

    Yam uses a single top/wrist camera and 14-D proprioceptive state in joint space.
    No wrist image is required; the second and third image slots are zero-padded.
    """

    action_dim: int
    model_type: _model.ModelType = _model.ModelType.PI0

    def __call__(self, data: dict) -> dict:
        state = data["observation/state"]
        if isinstance(state, np.ndarray):
            import torch

            state = torch.from_numpy(state).float()
        state = transforms.pad_to_dim(state, self.action_dim)

        base_image = _parse_image(data["observation/image"])

        if self.model_type == _model.ModelType.PI0:
            names = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
            images = (base_image, np.zeros_like(base_image), np.zeros_like(base_image))
            image_masks = (np.True_, np.False_, np.False_)
        elif self.model_type in (
            _model.ModelType.PI0_FAST,
            _model.ModelType.PI05,
        ):
            # RLinf OpenPI pipeline expects these canonical keys at preprocess time.
            # Keep key names aligned with openpi.models_pytorch.preprocessing_pytorch.
            names = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
            images = (base_image, np.zeros_like(base_image), np.zeros_like(base_image))
            image_masks = (np.True_, np.True_, np.True_)
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

        inputs = {
            "state": state,
            "image": dict(zip(names, images, strict=True)),
            "image_mask": dict(zip(names, image_masks, strict=True)),
        }

        if "actions" in data:
            actions = data["actions"]
            if hasattr(actions, "shape") and len(actions.shape) == 2:
                actions = transforms.pad_to_dim(actions, self.action_dim)
            inputs["actions"] = actions

        if "prompt" in data:
            if isinstance(data["prompt"], bytes):
                data["prompt"] = data["prompt"].decode("utf-8")
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class YamOutputs(transforms.DataTransformFn):
    """Trim padded model output actions back to Yam's 7 action dims."""

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, :YAM_ACTION_DIM])}
