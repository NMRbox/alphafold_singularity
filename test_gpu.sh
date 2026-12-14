#!/bin/bash

source /opt/miniconda3/etc/profile.d/conda.sh
conda activate alphafold
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export TF_CPP_MIN_LOG_LEVEL=0
# JAX runs the model and must see the GPU. TensorFlow (tensorflow-cpu) is only used for CPU-side data processing.
python3 -c 'import jax; print(jax.devices())'
# OpenMM runs the relaxation; with --use_gpu_relax it needs the CUDA platform
python3 -c 'import openmm; print([openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())]); print("Plugin load failures:", openmm.Platform.getPluginLoadFailures())'
