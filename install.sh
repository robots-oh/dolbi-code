#!/bin/bash
# Install simulation dependencies and build FoundationPose extensions.
# Run inside the `dolbi` conda environment from the repository root.
set -e

REPO_ROOT=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
THIRD_PARTY="${REPO_ROOT}/third_party"

if [ -z "${COPPELIASIM_ROOT}" ]; then
    echo "Error: COPPELIASIM_ROOT is not set (e.g. export COPPELIASIM_ROOT=\$HOME/CoppeliaSim)."
    exit 1
fi
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH}:${COPPELIASIM_ROOT}"

# Clone a dependency at the commit this release was tested with
clone_at() {  # <url> <dir> <commit>
    if [ ! -d "$2/.git" ]; then
        git clone "$1" "$2"
    fi
    git config --global --add safe.directory "$2"
    git -C "$2" checkout -q "$3"
}

cd "${REPO_ROOT}"
# Fetch the RLBench submodule if the repository was cloned without --recursive
if [ ! -f "${THIRD_PARTY}/RLBench/requirements.txt" ]; then
    # inside Docker the mounted repository is owned by another user, which git refuses by default
    git config --global --add safe.directory "${REPO_ROOT}"
    git submodule update --init --recursive
fi

echo ">>> Installing PyRep"
clone_at https://github.com/markusgrotz/PyRep.git "${THIRD_PARTY}/PyRep" b8bd1d7a3182adcd570d001649c0849047ebf197
cd "${THIRD_PARTY}/PyRep"
pip install --no-cache-dir -r requirements.txt
pip install -e . --no-build-isolation

echo ">>> Installing YARR"
clone_at https://github.com/markusgrotz/YARR.git "${THIRD_PARTY}/YARR" 6822ff78602c77878b27d4cfe759ce029c67bffb
cd "${THIRD_PARTY}/YARR"
# YARR imports PerAct's `helpers` package, which is not needed (or installed) here
sed -i 's/^from helpers.clip.core.clip import tokenize/# &/' yarr/envs/rlbench_env.py
pip install --no-cache-dir -r requirements.txt
pip install .

echo ">>> Installing RLBench (DOLBi fork)"
cd "${THIRD_PARTY}/RLBench"
pip install --no-cache-dir -r requirements.txt
pip install -e .

echo ">>> Installing PyTorch3D"
clone_at https://github.com/facebookresearch/pytorch3d.git "${THIRD_PARTY}/pytorch3d" fc6a6b895185a502c4064fc5ea7ecb760fd1a0d6
cd "${THIRD_PARTY}/pytorch3d"
# built against the PyTorch already installed in this environment
pip install --no-build-isolation -e .

echo ">>> Installing Python requirements"
cd "${REPO_ROOT}"
pip install --no-cache-dir -r fp_requirements.txt
# nvdiffrast must be built against the PyTorch already installed in this environment
python -m pip install --no-build-isolation --quiet --no-cache-dir git+https://github.com/NVlabs/nvdiffrast.git
pip install --no-cache-dir -r dp3_requirements.txt
# Dependencies above pull in the GUI build of OpenCV, whose bundled Qt plugins break CoppeliaSim.
# Keep only the headless build.
pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python
pip install --no-cache-dir opencv-python-headless==4.10.0.84

echo ">>> Building FoundationPose extensions"
pip install pybind11
PYBIND11_CMAKE_DIR=$(python -c "import pybind11; print(pybind11.get_cmake_dir())")
cd "${REPO_ROOT}/foundation_pose"
CMAKE_PREFIX_PATH="${PYBIND11_CMAKE_DIR}" bash build_all_conda.sh

echo "Installation finished."
