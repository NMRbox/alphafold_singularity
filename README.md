# AlphaFold Singularity Container

This repo provides definition files to build a singularity container of AlphaFold v2 
(https://github.com/deepmind/alphafold) that will run and be easy to invoke in the NMRbox
environment.

Build instructions from [non-docker setting](https://github.com/kalininalab/alphafold_non_docker) by kalininalab were used.

## Build container
```
./build.sh
```
This builds three images in turn: `base.sif` (the NGC TensorFlow image, which provides the CUDA toolkit),
`conda_base_alphafold.sif` (conda and the AlphaFold source), and `alphafold.sif`. After changing only
`alphafold.def`, just rebuild the last stage: `singularity build alphafold.sif alphafold.def`.

The AlphaFold source is pinned to a commit in `conda_base_alphafold.def`. There have been no AlphaFold 2 releases
since v2.3.2, so this is a commit from main, which carries fixes and dependency updates made since that release.
When changing the pin, compare `alphafold.def` with that commit's `docker/Dockerfile` and `requirements.txt`.

`stereo_chemical_props.txt` is from OpenStructure (LGPL-3.0), commit 7102c636, which upstream's Dockerfile downloads
from `git.scicore.unibas.ch`. Builds failed when that server was unreachable, so the file is kept here instead
(SHA-256 `24510899eeb49167cffedec8fa45363a4d08279c0c637a403b452f7d0ac09451`).

To check that an image can see the GPU: `singularity exec --nv alphafold.sif /opt/test_gpu.sh`

## Debian package

`debian/` builds `nmrbox-nmr-alphafold2`, which conflicts with and replaces the older `nmrbox-nmr-alphafold`.
It installs `alphafold.py`, `tests/` and `packaging/README` into `/usr/software/alphafold`, and the
`/usr/software/bin/alphafold` wrapper that runs `/reboxitory/data/alphafold/<version>/alphafold.sif`.
The version comes from the git branch name (branch `v2.3.2.2` gives version `2.3.2.2`); `make` (run by
`dh_auto_build`) fails if the branch isn't a version branch, generates the wrapper and
makes `XB-Nmrbox-Version` in `debian/control` match. It also fails if `alphafold.py --version` reports a different
version; that string (which includes the AlphaFold commit) is edited by hand. Requires `git` and `uv`.
```
dpkg-buildpackage -b -us -uc
```

## Run AlphaFold
```
./alphafold.py /path/to/fasta/file
```

### Notes

* The alphafold.py run script needs only the Python 3 standard library.
* It must be run from an HTCondor job; it logs the user and job ID to syslog.
* The database defaults to the directory containing the container. Call with `-h` to see all options.
* By default, this uses the `monomer` model for monomers and the `multimer` model for multimers,
  and uses the `full_dbs` option for better quality results. For more details, see https://github.com/deepmind/alphafold#running-alphafold
* The container brings its own CUDA toolkit; only the NVIDIA driver comes from the host (via `--nv`).
  Don't bind the host's CUDA directory over `/usr/local/cuda` in the container.
