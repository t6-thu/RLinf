#! /bin/bash

set -euo pipefail

export EMBODIED_PATH="$( cd "$(dirname "${BASH_SOURCE[0]}" )" && pwd )"
export REPO_PATH=$(dirname $(dirname "$EMBODIED_PATH"))
export SRC_FILE="${EMBODIED_PATH}/eval_embodied_agent.py"
export PYTHONPATH="${REPO_PATH}:${PYTHONPATH:-}"
export RAY_memory_usage_threshold="${RAY_memory_usage_threshold:-0.99}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
# Reduce allocator fragmentation on tight GPUs (PyTorch 2.x).
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Usage:
#   bash examples/embodiment/run_yam_openpi_infer.sh \
#       [config_name] \
#       [language_instruction]
#
# Example:
#   bash examples/embodiment/run_yam_openpi_infer.sh \
#       yam_rlpd_openpi_pi05_async \
#       "pick up the red block and place it in the tray"

if [ -z "${1:-}" ]; then
    CONFIG_NAME="yam_rlpd_openpi_pi05_async"
else
    CONFIG_NAME="$1"
fi

if [ -z "${2:-}" ]; then
    TASK_INSTRUCTION="yam manipulation"
else
    TASK_INSTRUCTION="$2"
fi

echo "Using Python at $(which python)"
echo "Config: ${CONFIG_NAME}"
echo "Instruction: ${TASK_INSTRUCTION}"

LOG_DIR="${REPO_PATH}/logs/$(date +'%Y%m%d-%H:%M:%S')-${CONFIG_NAME}-infer"
MEGA_LOG_FILE="${LOG_DIR}/infer.log"
mkdir -p "${LOG_DIR}"

CMD="python ${SRC_FILE} \
  --config-path ${EMBODIED_PATH}/config/ \
  --config-name ${CONFIG_NAME} \
  runner.only_eval=True \
  runner.max_epochs=1 \
  algorithm.eval_rollout_epoch=1 \
  rollout.enable_offload=True \
  rollout.enable_torch_compile=False \
  rollout.pipeline_stage_num=1 \
  env.train.total_num_envs=1 \
  env.eval.total_num_envs=1 \
  +env.train.override_cfg.enable_camera_player=False \
  +env.eval.override_cfg.enable_camera_player=False \
  env.train.override_cfg.step_frequency=5.0 \
  env.eval.override_cfg.step_frequency=5.0 \
  env.train.override_cfg.task_name='${TASK_INSTRUCTION}' \
  env.eval.override_cfg.task_name='${TASK_INSTRUCTION}' \
  runner.logger.log_path=${LOG_DIR}"

echo "${CMD}" > "${MEGA_LOG_FILE}"
eval "${CMD}" 2>&1 | tee -a "${MEGA_LOG_FILE}"
