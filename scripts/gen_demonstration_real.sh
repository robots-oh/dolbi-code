#!/bin/bash
# Convert real-world human demonstrations (Record3D .r3d files) into a zarr dataset.
# Run from the repository root:  bash scripts/gen_demonstration_real.sh [task ...]
set -e

export DOLBI_REAL_DATA_ROOT=${DOLBI_REAL_DATA_ROOT:-/data/real}

if [ "$#" -gt 0 ]; then
    TASKS=("$@")
else
    TASKS=(put_truck_toy_in_basket pour_water_to_cup cheers wipe_dish_with_sponge)
fi

for task_name in "${TASKS[@]}"; do
    TASK_DATASET_PATH=${DOLBI_REAL_DATA_ROOT}/${task_name}/r3d/

    echo "=================================================="
    echo "Processing task: ${task_name}"
    echo "=================================================="

    echo "[1/3] Extracting RGB-D frames..."
    python env_real/data/prepare_rgbd.py ${task_name} ${TASK_DATASET_PATH}

    echo "[2/3] Segmenting objects and tracking poses..."
    python env_real/data/prepare_pose.py ${task_name}

    echo "[3/3] Collecting zarr dataset..."
    python env_real/data/collect_zarr_real.py ${task_name} ${TASK_DATASET_PATH}

    echo "Task [${task_name}] done."
done
