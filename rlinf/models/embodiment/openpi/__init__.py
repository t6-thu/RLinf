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
# openpi model configs

import os

from omegaconf import DictConfig


def get_model(cfg: DictConfig, torch_dtype=None):
    import glob

    import openpi.shared.download as download
    import openpi.shared.normalize as _normalize
    import openpi.transforms as transforms
    import safetensors
    import torch

    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config
    from rlinf.models.embodiment.openpi.openpi_action_model import (
        OpenPi0Config,
        OpenPi0ForRLActionPrediction,
    )

    # config
    config_name = getattr(cfg.openpi, "config_name", None)
    actor_train_config = get_openpi_config(config_name, model_path=cfg.model_path)
    actor_model_config = actor_train_config.model
    actor_model_config = OpenPi0Config(**actor_model_config.__dict__)
    override_config_kwargs = cfg.openpi
    if override_config_kwargs is not None:
        for key, val in override_config_kwargs.items():
            actor_model_config.__dict__[key] = val
    # load model
    checkpoint_dir = download.maybe_download(str(cfg.model_path))
    weight_paths = sorted(glob.glob(os.path.join(checkpoint_dir, "*.safetensors")))
    pt_weight_path = os.path.join(checkpoint_dir, "full_weights.pt")

    model: OpenPi0ForRLActionPrediction = OpenPi0ForRLActionPrediction(
        actor_model_config
    )
    # train expert only
    if actor_model_config.train_expert_only:
        model.freeze_vlm()

    loaded = False
    for weight_path in weight_paths:
        try:
            safetensors.torch.load_model(model, weight_path, strict=False)
            loaded = True
        except Exception:
            # Some exported checkpoints may contain an invalid/incomplete safetensors file.
            # Fall back to loading full_weights.pt below.
            continue

    if not loaded:
        if not os.path.exists(pt_weight_path):
            raise FileNotFoundError(
                f"No valid OpenPI weights found in {checkpoint_dir}. "
                "Expected at least one *.safetensors or full_weights.pt."
            )
        state_dict = torch.load(pt_weight_path, map_location="cpu")
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        model.load_state_dict(state_dict, strict=False)
    # OpenPI's PI0Pytorch uses Pi0Config.dtype (default bfloat16) and
    # `to_bfloat16_for_selected_params("bfloat16")`, which keeps *some* weights in float32.
    # That mix can break SigLIP layer_norm (Float vs BFloat16). Full float32 fixes accuracy
    # but needs ~2× VRAM; full bfloat16 fits consumer GPUs and avoids the layernorm mismatch.
    use_bfloat16 = bool(getattr(cfg.openpi, "use_bfloat16", True))
    if use_bfloat16:
        model.paligemma_with_expert.to(dtype=torch.bfloat16)
    else:
        model.paligemma_with_expert.to_bfloat16_for_selected_params("float32")
    # fsdp replace
    # model.paligemma_with_expert.replace_gemma_decoder_layers()
    # load data stats
    data_config = actor_train_config.data.create(
        actor_train_config.assets_dirs, actor_model_config
    )
    norm_stats = None
    if norm_stats is None:
        # We are loading the norm stats from the checkpoint instead of the config assets dir to make sure
        # that the policy is using the same normalization stats as the original training process.
        if data_config.asset_id is None:
            raise ValueError("Asset id is required to load norm stats.")
        norm_stats_dir = os.path.join(checkpoint_dir, data_config.asset_id)
        try:
            norm_stats = _normalize.load(norm_stats_dir)
        except FileNotFoundError:
            # Some custom checkpoints only provide model weights without OpenPI norm_stats assets.
            # Allow loading to continue with empty stats so users can still run dry-runs / debugging.
            norm_stats = {}
    # wrappers
    repack_transforms = transforms.Group()
    default_prompt = None
    model.setup_wrappers(
        transforms=[
            *repack_transforms.inputs,
            transforms.InjectDefaultPrompt(default_prompt),
            *data_config.data_transforms.inputs,
            transforms.Normalize(
                norm_stats, use_quantiles=data_config.use_quantile_norm
            ),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(
                norm_stats, use_quantiles=data_config.use_quantile_norm
            ),
            *data_config.data_transforms.outputs,
            *repack_transforms.outputs,
        ],
    )

    return model
