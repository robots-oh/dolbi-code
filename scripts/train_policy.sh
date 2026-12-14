#!/bin/bash
# Train the multi-task policy on the RLBench bimanual tasks.
# Run from the repository root:  bash scripts/train_policy.sh [seed] [extra hydra overrides ...]
#   e.g. a quick smoke test:  bash scripts/train_policy.sh 7000 training.num_epochs=6 training.checkpoint_every=2
set -e

seed=${1:-7000}
exp_name=rlbench_multi
run_dir="data/outputs/${exp_name}_seed${seed}"
wandb_mode=${WANDB_MODE:-online}   # set WANDB_MODE=offline to disable syncing

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

python tools/train_dp3.py --config-name=simple_dp3.yaml \
    task=rlbench_multi \
    hydra.run.dir=${run_dir} \
    training.debug=False \
    training.seed=${seed} \
    training.device="cuda:0" \
    exp_name=${exp_name} \
    logging.mode=${wandb_mode} \
    checkpoint.save_ckpt=True \
    "${@:2}"
