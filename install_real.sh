#!/bin/bash
# Extra dependencies for the real-world data pipeline (scripts/gen_demonstration_real.sh).
# Run after install.sh, inside the same environment. Not needed for the simulation experiments.
set -e

# Record3D (.r3d) depth decoding
pip install --no-cache-dir lzfse==0.4.2

# SAM 3 (text-prompted segmentation), at the commit this release was tested with.
# --no-deps keeps the package versions pinned by install.sh.
# SAM 3 imports pkg_resources, which setuptools>=81 no longer ships
pip install --no-cache-dir "setuptools<81" "timm>=1.0.17" "iopath>=0.1.10" regex pycocotools
pip install --no-cache-dir --no-deps git+https://github.com/facebookresearch/sam3.git@660a5e9e1b8b4c02c0ad97229b88a09a6e4ff5b7

echo "Real-world pipeline dependencies installed."
echo "The SAM 3 checkpoint is downloaded from Hugging Face (facebook/sam3) on first use;"
echo "request access on its model page and run 'huggingface-cli login' beforehand."
