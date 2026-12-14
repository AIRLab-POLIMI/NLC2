#!/bin/bash
# post_create.sh — the install steps that can't live in environment.yaml.
# Run ONCE, from the repository root, after the env exists:
#
#   conda env create -f environment.yaml   # one time
#   conda activate sgg_benchmark
#   ./post_create.sh                        # from repo root
#
set -e

# Guard: make sure the right env is active (mirrors setup_cuda_libs.sh's check).
if [ "$CONDA_DEFAULT_ENV" != "sgg_benchmark" ]; then
    echo "Error: activate the env first ->  conda activate sgg_benchmark"
    exit 1
fi

# --- Step 6 from install_uv.sh: editable install of the repo itself ---
# Must run from the repo root (where pyproject.toml / setup.py lives), which is
# exactly why this is here and not in the YAML.
echo "Installing sgg_benchmark in editable mode..."
pip install -e .

# --- Step 5d from install_uv.sh: optional TensorRT, with fallback message ---
echo "Attempting to install TensorRT Python bindings..."
if pip install tensorrt; then
    echo "Installed tensorrt"
else
    echo "Could not install 'tensorrt' via pip. If you need it, see:"
    echo "  https://docs.nvidia.com/deeplearning/tensorrt/install-guide/index.html"
fi

echo "Done. Environment 'sgg_benchmark' is ready."
