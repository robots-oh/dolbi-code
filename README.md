# DOLBi

Official code release for DOLBi. This repository contains:

- **Simulation (RLBench, bimanual)**: demonstration generation, policy training, and evaluation.
- **Real world**: the data pipeline that converts human demonstration videos into a training dataset.

Real-robot control and inference code is not part of this release.

## Repository layout

```
assets/mesh/            Object meshes for the simulation tasks
config/                 Hydra configs (policy, multi-task training, per-task evaluation)
diffusion_policy_3d/    Policy, model, and dataset code
env_rlbench/            RLBench evaluation runner and policies
env_rlbench_peract/     RLBench demonstration collection (zarr) and test-episode generation
env_real/               Real-world demonstration processing (RGB-D extraction, pose tracking, zarr)
foundation_pose/        FoundationPose wrapper and extensions for object pose tracking
tools/                  train_dp3.py / eval_dp3.py entry points
scripts/                Shell scripts for each stage
third_party/RLBench     RLBench fork with the DOLBi bimanual tasks (git submodule)
```

## Installation

Tested on Ubuntu 22.04 with CUDA 12.9, PyTorch 2.8, and Python 3.10.

### Docker (recommended)

```bash
git clone --recursive https://github.com/robots-oh/dolbi-code.git DOLBi
cd DOLBi
docker build -t dolbi .

docker run --name dolbi -it --runtime nvidia --privileged \
    --shm-size 16g \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    -v $HOME/.Xauthority:/root/.Xauthority:rw \
    -v $(pwd):/workspace \
    -v <YOUR_DATA_PATH>:/data \
    -e DISPLAY=$DISPLAY -e QT_X11_NO_MITSHM=1 \
    --net host \
    dolbi /bin/bash

# inside the container
conda activate dolbi
bash install.sh
```

The image installs CoppeliaSim v4.1.0, PyTorch, and the build toolchain. `install.sh` then installs
PyRep, YARR, the RLBench fork, PyTorch3D, the Python requirements, and builds the FoundationPose extensions.
`--shm-size` is required: training uses multi-process data loading, which fails with Docker's default 64 MB of shared memory.

### Without Docker

Create a Python 3.10 conda environment with PyTorch, install
[CoppeliaSim v4.1.0](https://github.com/stepjam/PyRep#install), export `COPPELIASIM_ROOT`, and run
`bash install.sh` from the repository root. See the `Dockerfile` for the exact system packages.

### Model weights

Download the FoundationPose weights from the
[FoundationPose repository](https://github.com/NVlabs/FoundationPose) and place them as:

```
data/model_weight/foundation_pose/2023-10-28-18-33-37/{config.yml,model_best.pth}
data/model_weight/foundation_pose/2024-01-11-20-02-45/{config.yml,model_best.pth}
```

## Simulation

All commands are run from the repository root.

Tasks: `pour_water_to_cup`, `hang_cup_top`, `cheers_coke_easy`, `put_object_in_crate`, `scan_the_bottle`,
`close_the_pot_lid`, `wipe_dish_with_sponge`, `place_the_figure`, `vase_and_flower`, `screw_the_bottle_cap`.

### 1. Object meshes

FoundationPose needs one mesh per manipulated object, stored as `<MESH_DIR>/<task_name>/<object_name>.obj`.
The meshes for the ten tasks are included in `assets/mesh`, which is the default `MESH_DIR`
(also set in `config/simple_dp3.yaml` as `pose_estimation.mesh_dir`).

### 2. Generate demonstrations

```bash
bash scripts/gen_demonstration_rlbench.sh
```

For each task this runs:

- `env_rlbench_peract/data/collect_zarr_rlbench.py`: rolls out scripted demonstrations, extracts keyframes,
  and writes the training zarr to `<DATA_ROOT>/train/<task>/all_variations/zarr`.
- `env_rlbench_peract/data/create_test_data.py`: writes the test episodes to
  `<DATA_ROOT>/test/<task>/all_variations/`.

`DATA_ROOT` defaults to `/data/DOLBi`; override it together with `MESH_DIR`, `TRAIN_EPISODES`, and
`TEST_EPISODES` through environment variables. If you change `DATA_ROOT`, also update `root_dir` in
`config/task/rlbench_multi.yaml` and `config/task/rlbench/*.yaml`.

Keyframes are selected from the object pose trajectories by combining two criteria
(`utils/collect_utils_rlbench.py`):

- dynamics-based: peaks in the change of linear / angular velocity of each object pose, and
- pose-difference-based: the relative pose between the two objects moved beyond a translation or rotation threshold.

When both fire within a few frames of each other, the dynamics-based keyframe is kept.

### 3. Train

```bash
bash scripts/train_policy.sh [seed]
```

Trains one multi-task policy on all ten tasks (`config/task/rlbench_multi.yaml`). Anything after the seed is
passed to Hydra, e.g. `bash scripts/train_policy.sh 7000 training.num_epochs=6 training.checkpoint_every=2`
for a quick smoke test. Checkpoints are written to
`data/outputs/rlbench_multi_seed<seed>/`. Logging uses Weights & Biases; set `WANDB_MODE=offline` to disable syncing.

### 4. Evaluate

```bash
bash scripts/eval_policy.sh [seed] [eval_epoch]
```

Evaluates the checkpoint of the given epoch on every task. Object poses are tracked with FoundationPose by
default; set `USE_FP=False` to use ground-truth poses from the simulator. To evaluate a subset, set
`TASKS`, e.g. `TASKS="pour_water_to_cup hang_cup_top" bash scripts/eval_policy.sh 7000 3000`.

Evaluation opens the CoppeliaSim window, so it needs a display (`DISPLAY` forwarded into the container as in
the `docker run` command above).

## Real-world data

The pipeline turns [Record3D](https://record3d.app/) captures of human demonstrations into a zarr dataset.

Expected layout (default root `/data/real`, override with `DOLBI_REAL_DATA_ROOT`):

```
<ROOT>/<task_name>/
├─ r3d/     *.r3d demonstration captures
└─ mesh/    <object_name>/<object_name>.obj for both objects
```

Object names and text prompts per task are defined in `env_real/utils/realworld_objects.py`, and language
descriptions in `env_real/utils/realworld_descriptions.py`.

```bash
bash scripts/gen_demonstration_real.sh [task ...]
```

1. `env_real/data/prepare_rgbd.py`: extracts RGB-D frames and point clouds from each `.r3d` file.
2. `env_real/data/prepare_pose.py`: segments both objects with SAM 3 and tracks their 6D poses with FoundationPose.
3. `env_real/data/collect_zarr_real.py`: builds the zarr dataset in `<ROOT>/<task_name>/zarr/`.

This pipeline needs two extra dependencies, [SAM 3](https://github.com/facebookresearch/sam3) and `lzfse`.
Install them once after `install.sh`:

```bash
bash install_real.sh
```

The SAM 3 checkpoint is downloaded from Hugging Face (`facebook/sam3`) on first use. Request access on its
model page and run `huggingface-cli login` beforehand.

## Acknowledgements

This codebase builds on [SPOT](https://github.com/NVlabs/object_centric_diffusion),
[3D Diffusion Policy](https://github.com/YanjieZe/3D-Diffusion-Policy),
[FoundationPose](https://github.com/NVlabs/FoundationPose), and the bimanual
[RLBench](https://github.com/markusgrotz/RLBench) / [PyRep](https://github.com/markusgrotz/PyRep) /
[YARR](https://github.com/markusgrotz/YARR) forks from PerAct2.

## License

Unless otherwise noted, this repository, including the DOLBi-specific additions and modifications, is derived
from SPOT and distributed under the same NVIDIA license. See [LICENSE](LICENSE) for the full terms, including
the restriction to non-commercial research and evaluation use.

Third-party components retain their own licenses and copyright notices: see the license files in
`diffusion_policy_3d/` (MIT), `foundation_pose/`, and `third_party/RLBench`.
