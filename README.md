# AlphaFold Singularity Container

This repo builds a Singularity container of AlphaFold 3 (https://github.com/google-deepmind/alphafold3) and provides
a run script that makes it easy to invoke in the NMRbox environment.

Only AlphaFold 3.0.5 is supported.

## Build container
```
./build.sh
```

`build.sh` clones (or updates) the AlphaFold 3 repository into `alphafold3_src/`, builds the Docker image from its
`docker/Dockerfile` as described in the upstream installation instructions, and converts it to `alphafold3.sif`. It
requires docker or podman (set `CONTAINER_TOOL` to choose) and singularity or apptainer.

The container only runs on the architecture it was built on. To also use the GH200 (`grace`), which has an ARM CPU, run
`build.sh` there. This creates `alphafold3_aarch64.sif`, to be deployed next to `alphafold3.sif`. Without it, predictions
are never sent to ARM machines.

The model parameters must be requested from Google separately, see https://github.com/google-deepmind/alphafold3.

## Run AlphaFold 3

`alphafold3.py` submits predictions to HTCondor and shows their progress. It accepts a FASTA file of protein sequences
(converted automatically to an AlphaFold 3 input JSON), an AlphaFold 3 input JSON file, or a directory of JSON files,
each of which is a separate prediction.

```
./alphafold3.py /path/to/input.fasta -o ~/alphafold3_results
./alphafold3.py /path/to/input.json -o ~/alphafold3_results
./alphafold3.py                                                 # show the progress of your predictions
```

Each prediction gets its own directory in the output directory. The `STATUS` file there shows the progress, and the
reason if the prediction fails. It's updated by the jobs as they run, and whenever `alphafold3.py` is run without an
input, which also shows what HTCondor knows about jobs that are waiting or on hold.

The input can be anywhere, as it's copied when submitting. The output directory must be on a shared disk, such as the
home directory, because the jobs run on other machines. `/scratch` and `/tmp` are refused.

Run with `-h` for all options.

### How it runs

A prediction is an HTCondor DAG with two jobs: the MSA and template search, which only needs CPUs, and then the
inference, which needs a GPU. The search is skipped if the input already has the MSAs and templates for all chains. With
`--no_inference` or `--no_data_pipeline`, only one of the jobs is submitted.

| Job | Request |
|---|---|
| MSA and template search | 8 CPUs, and 32GB of memory (64GB with RNA or a chain over 1,000 residues). Prefers machines without a GPU. |
| Inference, up to 1,024 tokens | GPU with 30GB or more (V100, L40S, A100, H100), 32GB of memory |
| Inference, up to 2,048 tokens | GPU with 38GB or more and compute capability 8.0 (L40S, A100, H100), 60GB of memory |
| Inference, larger | GPU with 75GB or more (H100, GH200), 64GB of memory, and more above 5,120 tokens |

Tokens are about one per residue, plus one per ligand atom. See `alignment_resources()` and `inference_resources()` to
change these. A job that uses too much memory is started again with twice as much, up to three times. A job that fails
because of the machine, such as a broken GPU, is started again on another machine, also up to three times.

The submit files, HTCondor logs, and full AlphaFold 3 output of each prediction are in `~/.alphafold3/jobs`. The compiled
model is cached in `~/.alphafold3/jax_cache`, which saves about two minutes for each prediction of a similar size.

### Changing the submit files

To change what HTCondor is asked for, write the submit files to a directory of your choice instead of submitting them:

```
./alphafold3.py input.json -o ~/alphafold3_results --write-submit-files ~/my_prediction
# Edit alignment.sub and inference.sub in ~/my_prediction
./alphafold3.py --submit ~/my_prediction
```

The directory must be new or empty, on a shared disk, and have no spaces in its path. The files only work in the
directory they were written to, and each can be submitted once. The prediction then shows up like any other.

### Alignments from the OSG MSA library

If a library is set in the config file, `alphafold3.py` checks whether the [OSG MSA
library](https://github.com/osg-htc/msa-library) already has the alignment when submitting. If so, only the templates are
left to search for, which needs 4 CPUs and 16GB of memory. With `"templates": []` in the input JSON, the CPU job is
skipped completely. The `STATUS` file says where the alignment came from.

- It's only used for predictions with one unique protein sequence (any number of copies, and with any ligands or nucleic
  acids). The library doesn't have the paired MSAs that AlphaFold 3 uses to relate different proteins to each other, so
  predictions with several proteins always get the full search.
- The `_data.json` in the output of such a prediction has an empty paired MSA. Don't reuse it for a complex with other
  proteins. Run those from the sequences instead.
- Only a hash of the sequence is sent to the library. Nothing is ever uploaded to it.
- Only alignments made with the AlphaFold 3 databases are used. Their checksum and query sequence are verified.
- If the library can't be reached or doesn't have the sequence, the alignment is computed as usual.
- It isn't used with `--no_msa_library`, `--no_inference`, or from within your own HTCondor job.

### From your own HTCondor job

When called from within an HTCondor job, `alphafold3.py` runs AlphaFold 3 directly in that job, with both steps one after
the other, instead of submitting new jobs.

## Deployment

The script lives in the AlphaFold 3 database directory, next to `alphafold3.sif` and a `models` directory containing the
model parameters. For testing, copy `alphafold3.ini.example` to `alphafold3.ini` (or pass `--config`) to point at a
different container, database, and model directory.

To use the OSG MSA library, add an `[msa_library]` section with its `url` to `alphafold3.ini`, as shown in
`alphafold3.ini.example`. An `api_key` can be added if lookups require one, but everyone who runs `alphafold3.py` can read
that file. The key is never written to the job files or logs.

It needs:
- `python3.12` on all machines that submit or run jobs, with the HTCondor bindings (`htcondor2`) on those that submit.
- `/usr/bin/python3` (3.8 or newer) on the access point, which writes the final status.
- Home directories that are shared between all of these, including the access point.

The script logs the user and job ID to syslog. Before running inference it checks that the job's GPU actually works;
`--force` skips this check. It picks GPU-appropriate settings automatically: unified memory on GPUs with less than 80GB
of memory or for inputs over 5,120 tokens, and the XLA attention implementation (plus the required `XLA_FLAGS`) on
pre-Ampere GPUs such as the V100.

## Tests
```
python3 -m unittest discover tests
```
