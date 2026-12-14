#!/bin/bash

source /opt/miniconda3/etc/profile.d/conda.sh
conda activate alphafold
# cuDNN 8.9 (needed by jaxlib) is in the conda env, not the system library path
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
python3 /opt/alphafold/run_alphafold.py "$@"
