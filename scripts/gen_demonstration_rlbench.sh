#!/bin/bash
# Generate RLBench demonstrations and convert them to zarr (training set),
# then generate the test episodes used for evaluation.
# Run from the repository root:  bash scripts/gen_demonstration_rlbench.sh
set -e

DATA_ROOT=${DATA_ROOT:-/data/DOLBi}
MESH_DIR=${MESH_DIR:-$(pwd)/assets/mesh}
TRAIN_EPISODES=${TRAIN_EPISODES:-100}
TEST_EPISODES=${TEST_EPISODES:-25}

TASKS=(
    pour_water_to_cup
    hang_cup_top
    cheers_coke_easy
    put_object_in_crate
    scan_the_bottle
    close_the_pot_lid
    wipe_dish_with_sponge
    place_the_figure
    vase_and_flower
    screw_the_bottle_cap
)

for task_name in "${TASKS[@]}"; do
    # training set (demonstrations + zarr)
    python env_rlbench_peract/data/collect_zarr_rlbench.py \
        --save_path=${DATA_ROOT} \
        --split=train \
        --task=${task_name} \
        --episodes_per_task=${TRAIN_EPISODES} \
        --image-size=256x256 \
        --fp_mesh_dir=${MESH_DIR}

    # test set (initial scenes for evaluation)
    python env_rlbench_peract/data/create_test_data.py \
        --save_path=${DATA_ROOT} \
        --split=test \
        --task=${task_name} \
        --episodes_per_task=${TEST_EPISODES}
done
