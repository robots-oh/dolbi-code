#!/bin/bash
# Evaluate a trained multi-task policy on each RLBench bimanual task.
# Run from the repository root:  bash scripts/eval_policy.sh [seed] [eval_epoch]
# The seed must match the one used for training (it selects the run directory).
set -e

seed=${1:-7000}
eval_epoch=${2:-3000}
exp_name=rlbench_multi
run_dir="data/outputs/${exp_name}_seed${seed}"
use_fp=${USE_FP:-True}   # False: use ground-truth object poses instead of FoundationPose

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

# all ten tasks by default; override with e.g. TASKS="pour_water_to_cup hang_cup_top"
TASKS=${TASKS:-"pour_water_to_cup hang_cup_top cheers_coke_easy put_object_in_crate scan_the_bottle close_the_pot_lid wipe_dish_with_sponge place_the_figure vase_and_flower screw_the_bottle_cap"}

for task_name in ${TASKS}
do
    python tools/eval_dp3.py --config-name=simple_dp3.yaml \
        task=rlbench/${task_name} \
        hydra.run.dir=${run_dir} \
        training.debug=True \
        training.seed=${seed} \
        training.device="cuda:0" \
        exp_name=${exp_name} \
        logging.mode=offline \
        task.env_runner.use_fp=${use_fp} \
        evaluation.eval_epoch=${eval_epoch}
done
