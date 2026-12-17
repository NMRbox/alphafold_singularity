#!/usr/bin/env python3.12

import argparse
import collections
import configparser
import csv
import dataclasses
import datetime
import getpass
import hashlib
import http.client
import json
import logging
import logging.handlers
import os
import platform
import re
import shutil
import signal
import socket
import ssl
import string
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from io import StringIO
from os.path import abspath
from typing import Dict, List, Optional, Tuple, Union

logger = logging.getLogger('alphafold3')

# Production layout: this script lives in the AlphaFold 3 database directory, next to the container and the model
#  weights. Any of these can be overridden by a config file (for testing) or on the command line.
SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
DEFAULT_CONFIG_FILE = os.path.join(SCRIPT_DIR, 'alphafold3.ini')
DEFAULT_PATHS = {
    'singularity_container': os.path.join(SCRIPT_DIR, 'alphafold3.sif'),
    # Optional: only used on ARM machines (the GH200), which can't run the x86-64 container
    'singularity_container_arm': os.path.join(SCRIPT_DIR, 'alphafold3_aarch64.sif'),
    'database': SCRIPT_DIR,
    'models': os.path.join(SCRIPT_DIR, 'models'),
}

# XLA flag set by default in the AlphaFold 3 Dockerfile - it must be retained if we override XLA_FLAGS
DEFAULT_XLA_FLAGS = '--xla_gpu_enable_triton_gemm=false'
# Required by AlphaFold 3 on compute capability 7.x GPUs (e.g. V100)
CC7_XLA_FLAGS = '--xla_disable_hlo_passes=custom-kernel-fusion-rewriter'
# The largest input that fits in the memory of an 80GB GPU. Anything larger needs unified memory even there.
MAX_TOKENS_80GB = 5120

# Everything about the runs submitted to HTCondor, other than the results, is kept in the user's home directory. That is
#  a shared filesystem, so it's also visible to the access point and to the machines that run the jobs.
STATE_DIR = os.path.join(os.path.expanduser('~'), '.alphafold3')
JOBS_DIR = os.path.join(STATE_DIR, 'jobs')
# What users run, which is this script
COMMAND = 'alphafold3'
JAX_CACHE_DIR = os.path.join(STATE_DIR, 'jax_cache')
# Directories that only exist on one machine, so jobs on other machines can't write results to them
LOCAL_DIRS = ('/scratch', '/tmp', '/var/tmp', '/dev/shm', '/run')
# Where the results directory appears inside the container
CONTAINER_OUTPUT = '/af3_output'

ALIGNMENT, INFERENCE = 'alignment', 'inference'
STAGE_TITLES = {ALIGNMENT: 'Sequence alignment', INFERENCE: 'Structure prediction'}
TEMPLATES_TITLE = 'Template search'

# How many times a job is started again after a problem with the machine, or after using too much memory
MAX_RETRIES = 3
# Exit codes that mean the machine is at fault rather than the input, so the job is tried again on another machine.
#  2-5 are raised by check_gpu_requirements().
EXIT_MACHINE_PROBLEM = 6
RETRY_EXIT_CODES = (2, EXIT_MACHINE_PROBLEM)
# How long finished runs stay in the status listing
SHOW_FINISHED_DAYS = 7


class RunError(Exception):
    """A problem to explain to the user, without a traceback. The exit code says whether another machine may help."""

    def __init__(self, message: str, exit_code: int = 1):
        super().__init__(message)
        self.exit_code = exit_code


class QuietSysLogHandler(logging.handlers.SysLogHandler):
    """SysLogHandler that never prints tracebacks; a syslog problem shouldn't clutter or interrupt a run."""

    def handleError(self, record: logging.LogRecord) -> None:
        pass


def setup_logging(level: str) -> None:
    """Log to stderr at the requested level, and always send INFO and above to syslog."""
    console = logging.StreamHandler()
    console.setLevel(level)
    console.setFormatter(logging.Formatter('%(levelname)s:%(name)s:%(message)s'))
    logger.addHandler(console)
    # The logger itself must pass INFO through, or the syslog handler never sees the usage records
    logger.setLevel(min(console.level, logging.INFO))
    logger.propagate = False
    # Python 3.11+ only connects to /dev/log when logging, so check for it here to be able to warn
    if not os.path.exists('/dev/log'):
        print('Warning: unable to open syslog: /dev/log does not exist', file=sys.stderr)
        return
    try:
        syslog = QuietSysLogHandler(address='/dev/log')
        syslog.setLevel(logging.INFO)
        syslog.setFormatter(logging.Formatter('alphafold3[%(process)d]: %(message)s'))
        logger.addHandler(syslog)
    except OSError as e:
        print(f'Warning: unable to open syslog: {e}', file=sys.stderr)


def get_condor_job_id(job_ad_path: str) -> str:
    """Return 'ClusterId.ProcId' read from the HTCondor job ad file, or 'unknown'."""
    ids = {}
    try:
        with open(job_ad_path, 'r') as fp:
            for line in fp:
                match = re.match(r'\s*(ClusterId|ProcId)\s*=\s*(\d+)\s*$', line)
                if match:
                    ids[match.group(1)] = match.group(2)
    except OSError as e:
        logger.debug('Unable to read job ad %s: %s', job_ad_path, e)
        return 'unknown'
    logger.debug('Parsed job ad ids: %s', ids)
    if 'ClusterId' not in ids:
        return 'unknown'
    return ids['ClusterId'] + '.' + ids.get('ProcId', '0')


def running_in_condor() -> bool:
    return bool(os.environ.get('_CONDOR_JOB_AD'))


def log_condor_job() -> None:
    """Log the user and job id to syslog."""
    logger.info('user=%s condor_job_id=%s', getpass.getuser(), get_condor_job_id(os.environ['_CONDOR_JOB_AD']))


@dataclasses.dataclass
class GPUInfo:
    name: str = 'CPU'
    utilization_gpu: Union[int, float] = float('nan')
    memory_free: Union[int, float] = float('nan')
    memory_total: Union[int, float] = float('nan')
    index: Union[int, float] = None
    uuid: str = 'Unknown'
    compute_capability: Optional[float] = None


def query_nvidia_smi(fields: List[str]) -> List[List[str]]:
    result = subprocess.run(['/usr/bin/nvidia-smi', f'--query-gpu={",".join(fields)}', '--format=csv,nounits,noheader'],
                            check=True, capture_output=True)
    return [[_.strip() for _ in row] for row in csv.reader(StringIO(result.stdout.decode())) if row]


def get_gpu_information() -> GPUInfo:
    fields = ['name', 'utilization.gpu', 'memory.free', 'memory.total', 'index', 'uuid']
    try:
        try:
            csv_data = query_nvidia_smi(fields + ['compute_cap'])
        except subprocess.CalledProcessError:
            # Older drivers don't support querying the compute capability
            csv_data = query_nvidia_smi(fields)
        available_gpus = [GPUInfo(name=_[0],
                                  utilization_gpu=int(_[1]),
                                  memory_free=int(_[2]),
                                  memory_total=int(_[3]),
                                  index=int(_[4]),
                                  uuid=_[5],
                                  compute_capability=float(_[6]) if len(_) > 6 else None) for _ in csv_data]
        logger.debug('nvidia-smi reported %d GPU(s): %s', len(available_gpus), available_gpus)
        if len(available_gpus) == 0:
            logger.debug('No GPUs reported; using CPU placeholder')
            available_gpus.append(GPUInfo())

        # Find the GPU this job was assigned
        try:
            logger.debug('CUDA_VISIBLE_DEVICES=%r', os.environ.get('CUDA_VISIBLE_DEVICES'))
            gpu_in_use = os.environ['CUDA_VISIBLE_DEVICES'].split(',')[0].strip()
            if not gpu_in_use:
                # An empty CUDA_VISIBLE_DEVICES hides all GPUs
                return GPUInfo()
            try:
                gpu_in_use = int(gpu_in_use)
                for gpu in available_gpus:
                    if gpu.index == gpu_in_use:
                        return gpu
            except ValueError:
                # Need to look up the GPU by UUID
                for gpu in available_gpus:
                    if gpu.uuid.startswith(gpu_in_use):
                        return gpu
            raise ValueError(f'The GPU specified by CUDA_VISIBLE_DEVICES ({gpu_in_use}) doesn\'t appear to exist '
                             f'in the output of nvidia-smi. This may be a system misconfiguration issue.')
        except KeyError:
            return available_gpus[0]

    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        logger.debug('nvidia-smi failed (%s); assuming no GPU', e)
        return GPUInfo()


# Run in a separate process by check_gpu_works(). Starts CUDA on each visible GPU, as JAX will, and prints a JSON list
# of the problems found, or an empty list if at least one GPU works.
CUDA_PROBE = """
import ctypes, json, sys
try:
    cuda = ctypes.CDLL('libcuda.so.1')
except OSError as e:
    sys.exit(str(e))

def describe(code):
    name, text = ctypes.c_char_p(), ctypes.c_char_p()
    cuda.cuGetErrorName(code, ctypes.byref(name))
    cuda.cuGetErrorString(code, ctypes.byref(text))
    return f"{(name.value or b'CUDA error').decode()} ({(text.value or str(code).encode()).decode()})"

def finish(problems):
    print(json.dumps(problems))
    sys.exit(0)

count = ctypes.c_int()
code = cuda.cuInit(0) or cuda.cuDeviceGetCount(ctypes.byref(count))
if code:
    finish([describe(code)])
if count.value == 0:
    finish(['CUDA found no GPUs'])
problems = []
for i in range(count.value):
    device, context = ctypes.c_int(), ctypes.c_void_p()
    name, bus_id = ctypes.create_string_buffer(100), ctypes.create_string_buffer(32)
    code = cuda.cuDeviceGet(ctypes.byref(device), i)
    if not code:
        cuda.cuDeviceGetName(name, 100, device)
        cuda.cuDeviceGetPCIBusId(bus_id, 32, device)
        code = cuda.cuDevicePrimaryCtxRetain(ctypes.byref(context), device)
    if not code:
        finish([])
    problems.append(f'{name.value.decode()} at {bus_id.value.decode()}: {describe(code)}')
finish(problems)
"""


def check_gpu_works() -> List[str]:
    """Try to start CUDA on the GPU(s) this job can use. Returns the problems if none work, otherwise an empty list.

    nvidia-smi still lists GPUs that can't run anything, such as one with an uncorrectable memory error. If the check
    itself can't run, this returns an empty list, and AlphaFold 3 will raise an error if the GPU really doesn't work.
    """
    try:
        result = subprocess.run([sys.executable, '-c', CUDA_PROBE], capture_output=True, timeout=120)
    except subprocess.TimeoutExpired:
        return ['CUDA did not respond within 2 minutes']
    logger.debug('CUDA check: exit code %s, stdout=%r, stderr=%r', result.returncode, result.stdout, result.stderr)
    if result.returncode != 0:
        return []
    return json.loads(result.stdout)


def check_gpu_requirements(gpu_info: GPUInfo, force: bool) -> None:
    """Raise an explanation if the GPU isn't suitable for running inference.

    Inference never runs on the CPU, so a GPU is always required. Setting force skips all the other checks.
    """
    logger.debug('GPU check: %s force=%s', gpu_info, force)
    if gpu_info.name == 'CPU':
        raise RunError('AlphaFold 3 requires a GPU and none was detected - please re-run on a machine with a GPU.', 2)

    # Check that there is enough free GPU RAM to run
    if not force and gpu_info.memory_free < 10000:
        raise RunError('AlphaFold 3 requires a large amount of GPU ram available, and this machine has less than 10GB '
                       'free. Most likely this means that another user is already using this GPU. Please try again on '
                       'another machine. Available machines: https://nmrbox.org/hardware#details', 3)

    if not force and gpu_info.compute_capability is not None and gpu_info.compute_capability < 6.0:
        raise RunError(f'AlphaFold 3 requires a GPU with compute capability 6.0 or newer, and this machine\'s GPU '
                       f'({gpu_info.name}) has compute capability {gpu_info.compute_capability}. Please try again on '
                       'another machine. Available machines: https://nmrbox.org/hardware#details', 4)

    # Check that the GPU actually works, so that users get a clear message rather than a traceback from JAX
    if not force:
        gpu_problems = check_gpu_works()
        if gpu_problems:
            hostname = socket.gethostname()
            logger.info('user=%s GPU not working on %s: %s', getpass.getuser(), hostname, '; '.join(gpu_problems))
            raise RunError('\n  '.join([
                f'The GPU assigned to this job on {hostname} is not working, so AlphaFold 3 cannot run on it. This is '
                f'a problem with the machine, not with your input. Please try again on another machine, and report '
                f'this message to NMRbox support so that the GPU can be fixed.'] + gpu_problems), 5)


def read_fasta(file_path):
    with open(file_path, 'r') as fp:
        name, seq = None, []
        for line in fp:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name:
                    yield name, ''.join(seq)
                name, seq = line, []
            else:
                seq.append(line)
        if name:
            yield name, ''.join(seq)


def chain_ids():
    """ Generates A, B, ..., Z, AA, AB, ... as AlphaFold 3 chain IDs. """
    letters = string.ascii_uppercase
    length = 1
    while True:
        for i in range(len(letters) ** length):
            chain_id = ''
            for _ in range(length):
                i, remainder = divmod(i, len(letters))
                chain_id = letters[remainder] + chain_id
            yield chain_id
        length += 1


def fasta_to_alphafold3_json(fasta_file: str, num_seeds: int) -> Tuple[dict, int]:
    """ Converts a FASTA file of protein sequences into an AlphaFold 3 input dictionary. Identical sequences are
    combined into a single entity with multiple chain IDs, as AlphaFold 3 expects for homomers.

    Returns the AlphaFold 3 input dictionary and the number of chains. """

    sequences = list(read_fasta(fasta_file))
    if len(sequences) == 0:
        raise ValueError('Your FASTA file doesn\'t appear to be valid. Please consult documentation here: '
                         'https://en.wikipedia.org/wiki/FASTA_format')
    for _, sequence in sequences:
        if not sequence:
            raise ValueError('Your FASTA file contains an entry with no sequence.')
        if sequence.upper() != sequence:
            raise ValueError('Your FASTA file doesn\'t appear to be valid. All residues must be specified '
                             f'using capital letters. Problem in sequence: {sequence}')
        if not sequence.isalpha():
            raise ValueError('Your FASTA file doesn\'t appear to be valid. Sequences may only contain one-letter '
                             f'residue codes. Problem in sequence: {sequence}')

    id_generator = chain_ids()
    entities = {}
    for _, sequence in sequences:
        entities.setdefault(sequence, []).append(next(id_generator))

    job_name = os.path.splitext(os.path.basename(fasta_file))[0]
    af3_input = {
        'name': job_name,
        'modelSeeds': list(range(1, num_seeds + 1)),
        'sequences': [{'protein': {'id': ids if len(ids) > 1 else ids[0], 'sequence': sequence}}
                      for sequence, ids in entities.items()],
        'dialect': 'alphafold3',
        'version': 1,
    }
    return af3_input, len(sequences)


def smiles_heavy_atoms(smiles: str) -> int:
    """ Counts the non-hydrogen atoms in a SMILES string. """
    atoms = re.findall(r'\[[^\]]+\]|Cl|Br|[BCNOSPFI]|[bcnops]', smiles)
    return sum(1 for atom in atoms if not re.match(r'\[\d*H\d*[+-]?\d*(:\d+)?\]$', atom))


def ccd_tokens(ccd_code: str) -> int:
    """ Estimates the number of tokens (heavy atoms) of a chemical component. Looking it up needs the component
    dictionary, which is only available in the container, so this is a deliberately high guess, except for ions. """
    ions = {'NA', 'MG', 'K', 'CA', 'ZN', 'CL', 'MN', 'MN3', 'FE', 'FE2', 'CU', 'CU1', 'CO', 'NI', 'CD', 'HG', 'BR',
            'IOD', 'F', 'LI', 'SR', 'BA', 'CS', 'RB'}
    return 1 if ccd_code.upper().replace('CCD_', '') in ions else 45


def polymer_chains(af3_input: Union[dict, list]) -> List[Tuple[str, dict, int]]:
    """ Returns (type, entity, number of copies) for each protein, RNA and DNA entity, in either input dialect. """
    server_keys = {'proteinChain': 'protein', 'rnaSequence': 'rna', 'dnaSequence': 'dna'}
    found = []
    for job in af3_input if isinstance(af3_input, list) else [af3_input]:
        for entity in job.get('sequences', []):
            for key, value in entity.items():
                if key in server_keys:
                    found.append((server_keys[key], value, value.get('count', 1)))
                elif key in server_keys.values():
                    found.append((key, value, count_ids(value)))
    return found


def count_ids(entity: dict) -> int:
    chain_id = entity.get('id', 'A')
    return len(chain_id) if isinstance(chain_id, list) else 1


def estimate_tokens(af3_input: Union[dict, list]) -> int:
    """ Estimates the number of tokens for an AlphaFold 3 input: one per residue, and one per heavy atom of ligands and
    modified residues. """

    tokens = 0
    for _, chain, copies in polymer_chains(af3_input):
        tokens += copies * (len(chain.get('sequence', '')) + 20 * len(chain.get('modifications') or []))
    for job in af3_input if isinstance(af3_input, list) else [af3_input]:
        for entity in job.get('sequences', []):
            if 'ion' in entity:
                tokens += entity['ion'].get('count', 1)
            ligand = entity.get('ligand')
            if not ligand:
                continue
            if 'smiles' in ligand:
                tokens += count_ids(ligand) * smiles_heavy_atoms(ligand['smiles'])
            elif 'ccdCodes' in ligand:
                tokens += count_ids(ligand) * sum(ccd_tokens(code) for code in ligand['ccdCodes'])
            elif 'ligand' in ligand:
                tokens += ligand.get('count', 1) * ccd_tokens(ligand['ligand'])
    return tokens


def load_alphafold3_json(json_file: str) -> Union[dict, list]:
    try:
        with open(json_file, 'r') as fp:
            af3_input = json.load(fp)
    except json.JSONDecodeError as err:
        raise ValueError(f'Your input JSON file \'{json_file}\' is not valid JSON: {err}') from None

    if isinstance(af3_input, list):
        # AlphaFold Server dialect
        return af3_input
    if not isinstance(af3_input, dict):
        raise ValueError(f'Your input JSON file \'{json_file}\' doesn\'t appear to be an AlphaFold 3 input file.')
    for required in ('name', 'sequences', 'modelSeeds'):
        if required not in af3_input:
            raise ValueError(f'Your input JSON file \'{json_file}\' is missing the required \'{required}\' field. '
                             'Please consult the AlphaFold 3 input documentation here: '
                             'https://github.com/google-deepmind/alphafold3/blob/main/docs/input.md')
    if not af3_input['sequences']:
        raise ValueError(f'Your input JSON file \'{json_file}\' does not specify any sequences.')
    return af3_input


def max_supported_tokens(gpu_info: GPUInfo) -> int:
    """ Approximate maximum input sizes from the AlphaFold 3 performance documentation:
    https://github.com/google-deepmind/alphafold3/blob/main/docs/performance.md """
    if gpu_info.memory_total >= 70000:
        return MAX_TOKENS_80GB
    if gpu_info.memory_total >= 35000:
        return 4352
    if gpu_info.compute_capability is not None and gpu_info.compute_capability < 8.0:
        return 1280 if gpu_info.compute_capability >= 7.0 else 1024
    return 1024


def resolve_paths(arguments):
    """ Determine container, database, and model paths. Priority: command line, then config file, then the
    production defaults. """

    config = configparser.ConfigParser(interpolation=None)
    if arguments.config:
        if not os.path.isfile(arguments.config):
            raise IOError(f"The specified config file '{arguments.config}' does not exist.")
        config.read(arguments.config)
    elif os.path.isfile(DEFAULT_CONFIG_FILE):
        arguments.config = DEFAULT_CONFIG_FILE
        config.read(DEFAULT_CONFIG_FILE)
    config_section = config['alphafold3'] if config.has_section('alphafold3') else {}

    library_section = config['msa_library'] if config.has_section('msa_library') else {}
    for key in ('url', 'api_key', 'ca_certificate'):
        setattr(arguments, f'library_{key}', library_section.get(key, ''))

    # A container given on the command line is the only one to use
    arguments.singularity_container_arm = '' if arguments.singularity_container else None
    for key, default in DEFAULT_PATHS.items():
        if getattr(arguments, key) is None:
            setattr(arguments, key, config_section.get(key, default))
        if getattr(arguments, key):
            setattr(arguments, key, abspath(os.path.expanduser(getattr(arguments, key))))
    if arguments.cuda_dir:
        arguments.cuda_dir = abspath(os.path.expanduser(arguments.cuda_dir))


def container_for_this_machine(arguments) -> str:
    if platform.machine() in ('aarch64', 'arm64') and arguments.singularity_container_arm:
        return arguments.singularity_container_arm
    return arguments.singularity_container


def check_paths(arguments) -> None:
    container = container_for_this_machine(arguments)
    if not os.path.isfile(container):
        raise IOError(f"The AlphaFold 3 container '{container}' does not exist.")
    if not os.path.isdir(arguments.database):
        raise IOError(f"The AlphaFold 3 database directory '{arguments.database}' does not exist.")
    if not os.path.isdir(arguments.models):
        raise IOError(f"The AlphaFold 3 model parameter directory '{arguments.models}' does not exist.")
    if arguments.cuda_dir and not os.path.isdir(arguments.cuda_dir):
        raise IOError('The specified CUDA library directory does not exist.')


def make_output_dir(output: str) -> None:
    """ Ensure the output directory exists and is writeable. """
    try:
        os.makedirs(output, exist_ok=True)
        test_path = os.path.join(output, '.KD5cpxqYzBNqaBZ66guDuh33ns7JYz2jrKq')
        with open(test_path, 'w'):
            pass
        os.unlink(test_path)
    except OSError:
        raise IOError(f"Your specified output directory '{output}' is not writeable. Please choose a different "
                      f"output directory.") from None


def choose_gpu_settings(arguments, total_tokens: Optional[int]) -> GPUInfo:
    """ Check the GPU, and fill in the settings that depend on it and weren't specified. """

    # Only inference uses the GPU, so the data pipeline can run on a machine without one
    if arguments.run_inference:
        gpu_info = get_gpu_information()
        check_gpu_requirements(gpu_info, arguments.force)
    else:
        logger.debug('Not running inference; skipping the GPU checks')
        gpu_info = GPUInfo()

    # Use unified memory (allowing spill-over into system RAM) on GPUs with less than 80GB of memory, and for inputs
    #  that don't fit in 80GB either
    if arguments.unified_memory is None:
        arguments.unified_memory = not gpu_info.memory_total >= 70000 or (total_tokens or 0) > MAX_TOKENS_80GB

    # The Triton and cuDNN flash attention implementations require an Ampere (8.0) or newer GPU
    if arguments.flash_attention_implementation is None:
        if gpu_info.compute_capability is not None and gpu_info.compute_capability < 8.0:
            arguments.flash_attention_implementation = 'xla'
        else:
            arguments.flash_attention_implementation = 'triton'

    # Print run configuration
    if arguments.verbose:
        if arguments.run_inference:
            print(f"Detected GPU: {gpu_info.name} ({gpu_info.memory_free}MB free GPU RAM out of"
                  f" {gpu_info.memory_total}MB total, compute capability {gpu_info.compute_capability})")
            print(f"Unified memory: {arguments.unified_memory}")
            print(f"Flash attention implementation: {arguments.flash_attention_implementation}")
        print(f"Config file: {arguments.config}")
        print(f"Container: {container_for_this_machine(arguments)}")
        print(f"Database: {arguments.database}")
        print(f"Model parameters: {arguments.models}")
    return gpu_info


def find_singularity() -> str:
    for candidate in ('singularity', '/usr/software/singularity/bin/singularity', 'apptainer'):
        found = shutil.which(candidate)
        if found:
            return found
    raise RunError('Neither singularity nor apptainer was found on this machine.', EXIT_MACHINE_PROBLEM)


def build_command(arguments, gpu_info: GPUInfo, binds: List[str], alphafold_arguments: List[str]) -> List[str]:
    """ Build the command that runs AlphaFold 3 in the container. """

    command = [find_singularity(), 'exec']
    if arguments.run_inference:
        command.append('--nv')
    for bind in [f'{arguments.database}:{arguments.database}:ro', f'{arguments.models}:{arguments.models}:ro'] + binds:
        command.extend(['-B', bind])

    # Map the system cuda into the container
    if arguments.cuda_dir:
        command.extend(['-B', f'{arguments.cuda_dir}:/usr/local/cuda'])

    # Environment variables must be set with --env, as those set in the container (from the AlphaFold 3 Dockerfile)
    #  otherwise take precedence over the host environment
    xla_flags = DEFAULT_XLA_FLAGS
    if gpu_info.compute_capability is not None and 7.0 <= gpu_info.compute_capability < 8.0:
        xla_flags = CC7_XLA_FLAGS
    command.extend(['--env', f'XLA_FLAGS={xla_flags}'])
    if arguments.unified_memory:
        command.extend(['--env', 'XLA_PYTHON_CLIENT_PREALLOCATE=false',
                        '--env', 'TF_FORCE_UNIFIED_MEMORY=true',
                        '--env', 'XLA_CLIENT_MEM_FRACTION=3.2'])

    # HTCondor gives each job a directory for temporary files, on a local disk, and removes it afterwards. The
    #  alignment tools write several large temporary files.
    scratch = os.environ.get('_CONDOR_SCRATCH_DIR')
    if scratch and os.path.isdir(scratch):
        command.extend(['-B', scratch, '--env', f'TMPDIR={scratch}'])

    # Finish the singularity arguments. Beyond this line are the pass-through AlphaFold 3 arguments.
    command.extend([container_for_this_machine(arguments), 'python', '/app/alphafold/run_alphafold.py'])

    # Limit the MSA tools to the CPUs this process is allowed to use. AlphaFold 3 searches four databases at the same
    #  time, each with this many threads, and gains very little from more than 8 threads for each.
    try:
        num_cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        num_cpus = os.cpu_count() or 1
    threads = str(max(1, min(num_cpus // 4, 8)))

    command.extend(alphafold_arguments)
    command.extend([
        '--db_dir', arguments.database,
        '--model_dir', arguments.models,
        '--flash_attention_implementation', arguments.flash_attention_implementation,
        '--jackhmmer_n_cpu', threads,
        '--nhmmer_n_cpu', threads,
        '--run_data_pipeline' if arguments.run_data_pipeline else '--norun_data_pipeline',
        '--run_inference' if arguments.run_inference else '--norun_inference',
    ])

    # Optional pass-through arguments. AlphaFold 3 has its own defaults for these.
    for option in ('max_template_date', 'num_recycles', 'num_diffusion_samples', 'buckets'):
        value = getattr(arguments, option)
        if value is not None:
            command.extend([f'--{option}', str(value)])
    if arguments.save_embeddings:
        command.append('--save_embeddings')
    return command


def run_here(arguments):
    """ Run AlphaFold 3 on this machine. Used when the user calls this script from their own HTCondor job. """

    check_paths(arguments)
    logger.info('Selections: database=%s models=%s singularity_container=%s output=%s', arguments.database,
                arguments.models, container_for_this_machine(arguments), arguments.output)
    make_output_dir(arguments.output)
    binds = [arguments.output]

    # Determine the input - a FASTA file (converted to AlphaFold 3 JSON), an AlphaFold 3 JSON file, or a directory
    #  of AlphaFold 3 JSON files
    if os.path.isdir(arguments.input):
        print('Input is a directory - all AlphaFold 3 JSON files within will be processed.')
        input_arguments = ['--input_dir', arguments.input]
        binds.append(f'{arguments.input}:{arguments.input}:ro')
        total_tokens = None
    elif arguments.input.lower().endswith('.json'):
        total_tokens = estimate_tokens(load_alphafold3_json(arguments.input))
        input_arguments = ['--json_path', arguments.input]
        # Bind the containing directory, so that any MSA or template files referenced by relative path are available
        input_dir = os.path.dirname(arguments.input)
        binds.append(f'{input_dir}:{input_dir}:ro')
    else:
        af3_input = load_fasta(arguments)
        total_tokens = estimate_tokens(af3_input)
        input_arguments = ['--json_path', write_converted_input(af3_input, arguments.output)]

    gpu_info = choose_gpu_settings(arguments, total_tokens)
    if arguments.run_inference and total_tokens and total_tokens > max_supported_tokens(gpu_info):
        print(f'AlphaFold 3 uses memory in accordance with the number of tokens (approximately one per residue, '
              f'plus one per ligand atom) in all chains. Your input has approximately {total_tokens} tokens, which '
              f'is more than the {max_supported_tokens(gpu_info)} tokens that are known to work on this GPU '
              f'({gpu_info.name}), so you may run out of memory. Please try rerunning on a machine with an 80GB '
              f'A100 or H100 GPU. For machine details, please see: https://nmrbox.org/hardware#details')

    command = build_command(arguments, gpu_info, binds, input_arguments + ['--output_dir', arguments.output])
    print(f'Running AlphaFold 3, this will take a long time. All output following this line is from AlphaFold 3:')
    if arguments.verbose:
        print(f'Executing command: {" ".join(command)}')

    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(command[0], command)


def load_fasta(arguments) -> dict:
    af3_input, num_chains = fasta_to_alphafold3_json(arguments.input, arguments.num_seeds)
    if num_chains == 1:
        print('Found FASTA file with one sequence, treating as a monomer.')
    else:
        print(f'Found FASTA file with {num_chains} sequences, treating as a multimer.')
    return af3_input


def write_converted_input(af3_input: dict, directory: str) -> str:
    json_path = os.path.join(directory, f"{af3_input['name']}_alphafold3_input.json")
    write_json(json_path, af3_input)
    print(f'Wrote AlphaFold 3 input file: {json_path}. You can edit this file and provide it as input to '
          f'customize the run (e.g. to add ligands, DNA, RNA, or modifications).')
    return json_path


# ---------------------------------------------------------------------------------------------------------------------
# MSA library
#
# The OSG MSA library (https://github.com/osg-htc/msa-library) has alignments that others have already computed. This
# only looks them up, using a hash of the sequence. Nothing is uploaded, as that would make the user's sequence public.
# ---------------------------------------------------------------------------------------------------------------------

# Where the alignments themselves are, which the library refers to with osdf:///path
OSDF_URL = 'https://osdf-director.osg-htc.org'
# Only use alignments made with the AlphaFold 3 databases. The library also has some from the AlphaFold 2 pipeline.
LIBRARY_DB_PREFIX = 'af3-dbs-'
# In order of preference. Any others come after these.
LIBRARY_SOURCES = ('OSG-Generated',)
LIBRARY_MAX_BYTES = 500 * 1024 ** 2


class NoRedirects(urllib.request.HTTPRedirectHandler):
    """Refuses redirects, as urllib would send the API key along to wherever they point."""

    def redirect_request(self, *_):
        return None


class MsaLibrary:
    def __init__(self, url: str, api_key: str = '', ca_certificate: str = ''):
        if not url.startswith('https://'):
            raise ValueError('The URL of the MSA library in the config file must start with https://')
        # Python's own error for this would show the key
        if not re.fullmatch(r'[!-~]*', api_key):
            raise ValueError('The API key of the MSA library in the config file has spaces or unusual characters')
        self.url = url.rstrip('/')
        self.api_key = api_key
        self.context = ssl.create_default_context(cafile=ca_certificate or None)

    def find(self, sequences: List[str]) -> Dict[str, dict]:
        """ Look up sequences. Returns the best alignment for each of those that the library has. """
        by_hash = {hashlib.sha256(_.encode()).hexdigest(): _ for _ in sequences}
        headers = {'Content-Type': 'application/json'}
        if self.api_key:
            headers['X-API-Key'] = self.api_key
        request = urllib.request.Request(self.url + '/v1/query', headers=headers,
                                         data=json.dumps({'seq_hashes': list(by_hash)}).encode())
        opener = urllib.request.build_opener(NoRedirects, urllib.request.HTTPSHandler(context=self.context))
        with opener.open(request, timeout=20) as response:
            results = json.load(response)['results']
        found = {}
        for result in results:
            hits = [_ for _ in result['hits'] if _['db_version'].startswith(LIBRARY_DB_PREFIX) and _.get('a3m_sha256')
                    and _['osdf_uri'].startswith('osdf:///')]
            if hits and result['seq_hash'] in by_hash:
                # The newest databases, and then the preferred source
                hits.sort(key=lambda _: (_['db_version'], _['source'] in LIBRARY_SOURCES), reverse=True)
                found[by_hash[result['seq_hash']]] = hits[0]
        return found

    @staticmethod
    def download(hit: dict, sequence: str) -> str:
        """ Download an alignment, and check that it's intact and for this sequence. """
        data = read_from_osdf(hit['osdf_uri'][len('osdf://'):])
        if len(data) > LIBRARY_MAX_BYTES:
            raise ValueError('the alignment is too large')
        if hashlib.sha256(data).hexdigest() != hit['a3m_sha256']:
            raise ValueError('the alignment does not match its checksum')
        a3m = data.decode()
        check_a3m(a3m, sequence)
        return a3m


def read_from_osdf(path: str) -> bytes:
    """ Read a public file. Several servers have a copy, and those that don't work are skipped: some of them have a
    certificate that isn't trusted everywhere. """
    try:
        with urllib.request.build_opener(NoRedirects).open(OSDF_URL + urllib.parse.quote(path), timeout=20) as response:
            return response.read(LIBRARY_MAX_BYTES + 1)
    except urllib.error.HTTPError as e:
        if e.code not in (302, 307):
            raise
        # The director redirects to one server, and lists all of them in order of preference
        servers = re.findall(r'<(https://[^>]+)>', e.headers.get('Link', '')) or [e.headers.get('Location', '')]
    problem = OSError('no server has the alignment')
    for url in servers:
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read(LIBRARY_MAX_BYTES + 1)
        except OSError as e:
            logger.debug('Unable to download %s: %s', url, e)
            problem = e
    raise problem


def check_a3m(a3m: str, sequence: str) -> None:
    """ Check what AlphaFold 3 requires: the query comes first, and all rows have its length without insertions. """
    rows = []
    for line in a3m.splitlines():
        if line.startswith('>'):
            rows.append([])
        elif line.strip():
            if not rows:
                raise ValueError('the alignment is not in the A3M format')
            rows[-1].append(line.strip())
    rows = [''.join(_) for _ in rows]
    if not rows or rows[0] != sequence:
        raise ValueError('the alignment is for another sequence')
    for row in rows:
        if not re.match(r'[A-Za-z-]+$', row) or len(re.sub('[a-z]', '', row)) != len(sequence):
            raise ValueError('the alignment is not in the A3M format')


def library_chain(af3_input: Union[dict, list]) -> Optional[dict]:
    """ Returns the protein in this input that the library can be used for, if any.

    The library only has unpaired MSAs. AlphaFold 3 ignores the paired MSA when there is only one unique protein
    sequence, so nothing is lost then. With several, the paired MSA is what relates the proteins to each other, so those
    always get the full search. """
    if isinstance(af3_input, list):
        return None
    proteins = [chain for kind, chain, _ in polymer_chains(af3_input) if kind == 'protein']
    if len(proteins) != 1 or not proteins[0].get('sequence') or proteins[0].get('templates'):
        return None
    if any(proteins[0].get(_) is not None for _ in ('unpairedMsa', 'unpairedMsaPath', 'pairedMsa', 'pairedMsaPath')):
        return None
    return proteins[0]


def use_library(arguments, predictions: List[Tuple[Union[dict, list], str]]) -> Dict[int, str]:
    """ Add alignments from the library to the inputs that can use them.

    Returns a description of the alignment for each of these, by position. The library is only there to save time, so
    with any problem, the predictions continue with the normal search. """
    chains = {i: library_chain(af3_input) for i, (af3_input, _) in enumerate(predictions)}
    chains = {i: chain for i, chain in chains.items() if chain}
    # With --no_inference, the user wants the alignments themselves, which would be missing the paired MSA
    if not chains or not arguments.library_url or not arguments.use_msa_library:
        return {}
    if not (arguments.run_data_pipeline and arguments.run_inference):
        return {}

    used, downloaded = {}, {}
    try:
        library = MsaLibrary(arguments.library_url, arguments.library_api_key, arguments.library_ca_certificate)
        hits = library.find(sorted({chain['sequence'] for chain in chains.values()}))
        for i, chain in chains.items():
            sequence = chain['sequence']
            if sequence not in hits:
                continue
            if sequence not in downloaded:
                downloaded[sequence] = library.download(hits[sequence], sequence)
            chain.update(unpairedMsa=downloaded[sequence], pairedMsa='')
            used[i] = f'from the OSG MSA library ({hits[sequence]["source"]}, {hits[sequence]["db_version"]})'
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, AttributeError) as e:
        print(f'Note: the MSA library could not be used ({e}). Alignments it did not provide will be computed.')
    return used


# ---------------------------------------------------------------------------------------------------------------------
# Runs submitted to HTCondor
#
# Each prediction is one HTCondor DAG with up to two jobs: the alignment, which only needs CPUs, and then the structure
# prediction, which needs a GPU. Both run this script again, with --stage. A final step runs on the access point once
# the jobs are finished, whatever happened to them, so that the STATUS file always ends up with the outcome.
# ---------------------------------------------------------------------------------------------------------------------

def write_text(path: str, text: str) -> None:
    """ Replace a file in one step, so that nobody reads it half written. """
    temporary = f'{path}.{socket.gethostname()}.{os.getpid()}.tmp'
    with open(temporary, 'w') as fp:
        fp.write(text)
    os.replace(temporary, path)


def write_json(path: str, data: Union[dict, list]) -> None:
    write_text(path, json.dumps(data, indent=2))


def format_duration(seconds: float) -> str:
    minutes = int(seconds // 60)
    if minutes < 1:
        return 'less than a minute'
    if minutes < 60:
        return f'{minutes} min'
    if minutes < 48 * 60:
        return f'{minutes // 60} h {minutes % 60} min'
    return f'{minutes // (24 * 60)} days'


def format_time(timestamp: float) -> str:
    return time.strftime('%Y-%m-%d %H:%M', time.localtime(timestamp))


class Run:
    """ A prediction that was submitted to HTCondor, stored in a directory in JOBS_DIR, or prepared for that with
    --write-submit-files, and stored where the user chose.

    job.json is written once, when submitting. status.json is updated by whichever step is active, and rendered for the
    user as the STATUS file in the results directory. """

    FINISHED = ('done', 'failed', 'cancelled')

    def __init__(self, directory: str, job: dict, status: dict):
        self.directory = directory
        self.job = job
        self.status = status

    @classmethod
    def load(cls, directory: str) -> 'Run':
        with open(os.path.join(directory, 'job.json')) as fp:
            job = json.load(fp)
        run = cls(directory, job, {})
        run.reload_status()
        return run

    def reload_status(self) -> None:
        with open(self.path('status.json')) as fp:
            self.status = json.load(fp)

    def path(self, *names: str) -> str:
        return os.path.join(self.directory, *names)

    @property
    def finished(self) -> bool:
        return self.status['state'] in self.FINISHED

    def save_job(self) -> None:
        write_json(self.path('job.json'), self.job)

    def update(self, stage: Optional[str] = None, stage_values: Optional[dict] = None, **values) -> None:
        """ Change the status, and rewrite the STATUS file to match. """
        self.status.update(values, updated=time.time())
        if stage:
            if self.status['state'] == 'prepared':
                # It's running, so the user submitted it without this script
                self.status['state'] = 'active'
            self.status['stages'][stage].update(stage_values)
        write_json(self.path('status.json'), self.status)
        self.write_status_file()

    def write_status_file(self, live: Optional[Dict[str, str]] = None) -> None:
        try:
            write_text(os.path.join(self.job['results'], 'STATUS'), self.describe(live))
        except OSError as e:
            # Such as when the user removed the results directory. That's not a reason to stop.
            logger.warning('Unable to write the STATUS file: %s', e)

    def stage_summary(self, stage: str) -> str:
        info = self.status['stages'][stage]
        state, host = info['state'], info.get('host')
        if state == 'running':
            text = f'running on {host} since {format_time(info["started"])}'
            return f'{text} - {info["detail"]}' if info.get('detail') else text
        if state == 'done':
            return f'done, took {format_duration(info["ended"] - info["started"])} on {host}'
        if state == 'interrupted':
            return f'interrupted on {host}, and will start again on the next available machine'
        if state == 'retrying':
            return f'could not run on {host}, and will be tried on another machine'
        if state == 'failed':
            return f'failed on {host}' if host else 'failed'
        if self.status['state'] == 'prepared':
            return 'not submitted'
        index = self.job['stages'].index(stage)
        if index > 0 and self.status['stages'][self.job['stages'][index - 1]]['state'] != 'done':
            return 'waiting for the previous step'
        return f'in the queue, waiting for a machine with {self.job["needs"][stage]}'

    def title(self, stage: str) -> str:
        return self.job.get('titles', STAGE_TITLES)[stage]

    def headline(self) -> str:
        state = self.status['state']
        if state == 'active':
            return 'RUNNING' if any(_['state'] == 'running' for _ in self.status['stages'].values()) else 'WAITING'
        return 'NOT SUBMITTED' if state == 'prepared' else state.upper()

    def describe(self, live: Optional[Dict[str, str]] = None) -> str:
        """ The text of the STATUS file. live has what HTCondor reports now for each stage, where that says more. """
        live = live or {}
        lines = [f'AlphaFold 3 prediction: {self.job["name"]}',
                 f'Status:     {self.headline()}',
                 f'As of:      {format_time(time.time())}']
        if self.job['submitted']:
            lines.append(f'Submitted:  {format_time(self.job["submitted"])}')
        lines.append('')
        for number, stage in enumerate(self.job['stages'], 1):
            summary = self.stage_summary(stage)
            if not self.finished and stage in live:
                summary = live[stage]
            elif self.finished and self.status['stages'][stage]['state'] not in ('done', 'failed'):
                summary = 'not finished'
            lines.append(f'  {number}. {self.title(stage) + ":":<23}{summary}')
        if self.job.get('alignment_source'):
            lines.extend(['', f'The sequence alignment is {self.job["alignment_source"]}.'])
        if self.status.get('message'):
            lines.extend(['', self.status['message']])
        lines.extend(['',
                      f'Input:      {self.job["input"]} (about {self.job["tokens"]} tokens)',
                      f'Results:    {self.job["results"]}',
                      f'Full logs:  {self.path("logs")}'])
        if self.status['state'] == 'prepared':
            lines.append(f'To submit:  {COMMAND} --submit {self.directory}')
        elif not self.finished:
            lines.extend([f'To cancel:  condor_rm {self.job.get("cluster", "")}', '',
                          f'This file is updated as the prediction progresses. To check on it yourself, run '
                          f'\'{COMMAND}\'.'])
        return '\n'.join(lines) + '\n'


def condor_quote_args(arguments: List[str]) -> str:
    """ Quote arguments for a submit file, using HTCondor's new syntax. """
    quoted = []
    for argument in arguments:
        argument = argument.replace('"', '""')
        if not argument or re.search(r"[\s']", argument):
            argument = "'" + argument.replace("'", "''") + "'"
        quoted.append(argument)
    return '"' + ' '.join(quoted) + '"'


def job_path() -> str:
    """ The PATH for jobs: the usual places, followed by the user's own. """
    directories = ['/usr/local/bin', '/usr/bin', '/bin', '/usr/software/bin', '/usr/software/singularity/bin']
    for directory in os.environ.get('PATH', '').split(':'):
        if re.match(r'/[\w./+-]*$', directory) and directory not in directories:
            directories.append(directory)
    return ':'.join(directories)


PREFER_CPU_MACHINES = '''# Leave the machines with GPUs to the jobs that need them, if possible
rank = ifThenElse((TARGET.TotalGPUs ?: 0) == 0, 1000, 0)'''


def alignment_resources(af3_input: Union[dict, list]) -> dict:
    """ AlphaFold 3 recommends 64GB of memory, but that's for long chains. """
    if only_needs_templates(af3_input):
        return {
            'memory_gb': 16,
            'needs': '4 free CPUs and 16 GB of memory',
            'lines': ['request_cpus = 4', 'request_disk = 5GB', '', PREFER_CPU_MACHINES],
        }
    chains = [(kind, len(chain.get('sequence', ''))) for kind, chain, _ in polymer_chains(af3_input)]
    demanding = any(kind == 'rna' or length > 1000 for kind, length in chains if kind != 'dna')
    memory_gb = 64 if demanding else 32
    return {
        'memory_gb': memory_gb,
        'needs': f'8 free CPUs and {memory_gb} GB of memory',
        'lines': [
            'request_cpus = 8',
            'request_disk = 20GB',
            '',
            PREFER_CPU_MACHINES,
        ],
    }


def inference_resources(tokens: int) -> dict:
    """ The GPU and memory for a prediction. Memory use grows with the square of the number of tokens.

    The GPU memory limits are a little under the nominal sizes, as GPUs report slightly different amounts. The memory
    of 60GB lets all three GPUs of the L40S machines, which have 188GB, be used at the same time. """
    if tokens <= 1024:
        gpu_mb, gpu_text, capability, memory_gb = 30000, '30 GB', 7.0, 32
    elif tokens <= 2048:
        gpu_mb, gpu_text, capability, memory_gb = 38000, '40 GB', 8.0, 60
    else:
        gpu_mb, gpu_text, capability, memory_gb = 75000, '80 GB', 8.0, 64
        # What doesn't fit on the GPU spills over into the memory of the machine
        memory_gb += max(0, round(80 * (tokens / MAX_TOKENS_80GB) ** 2 - 80))
    return {
        'memory_gb': memory_gb,
        'needs': f'a free GPU with at least {gpu_text} of memory',
        'lines': [
            'request_cpus = 4',
            'request_disk = 5GB',
            'request_gpus = 1',
            f'gpus_minimum_memory = {gpu_mb}',
            f'gpus_minimum_capability = {capability}',
            '',
            '# Use the smallest GPU that is suitable, so that the largest stay available for the jobs that need them',
            'rank = 200000 - (TARGET.GPUs_GlobalMemoryMb ?: 200000)',
        ],
    }


def submit_description(run: Run, stage: str, resources: dict, architectures: List[str]) -> str:
    """ The HTCondor submit file for one stage. """
    memory = [resources['memory_gb'] * 1024 * 2 ** i for i in range(MAX_RETRIES + 1)]
    # The largest machines that run these jobs have about 500GB
    memory = [max(memory[0], min(_, 400 * 1024)) for _ in memory]
    memory_expression = str(memory[-1])
    for holds in reversed(range(MAX_RETRIES)):
        memory_expression = f'ifThenElse((NumHolds ?: 0) == {holds}, {memory[holds]}, {memory_expression})'
    architecture = ' || '.join(f'TARGET.Arch == "{_}"' for _ in architectures)
    first, last = RETRY_EXIT_CODES
    return '\n'.join([
        f'# {run.title(stage)} for {run.job["name"]}, written by alphafold3.py',
        'universe = vanilla',
        f'executable = {run.path("alphafold3.py")}',
        f'arguments = {condor_quote_args(["--job-dir", run.directory, "--stage", stage])}',
        f'environment = {condor_quote_args(["PATH=" + job_path(), "HOME=" + os.path.expanduser("~")])}',
        f'initialdir = {run.directory}',
        f'batch_name = alphafold3 {run.job["safe_name"]}',
        '',
        '# If the job is stopped for using too much memory, it is started again with twice as much',
        f'request_memory = {memory_expression}',
        *resources['lines'],
        '',
        '# If something is wrong with a machine, the job is started again on another one',
        f'requirements = ({architecture}) && (TARGET.Machine =!= MY.MachineAttrMachine1) && '
        f'(TARGET.Machine =!= MY.MachineAttrMachine2)',
        'job_machine_attrs = Machine',
        'job_machine_attrs_history_length = 2',
        '+Production = True',
        f'max_retries = {MAX_RETRIES}',
        f'retry_until = (ExitBySignal =!= true) && (ExitCode < {first} || (ExitCode > {last} && ExitCode < 126))',
        '',
        '# Release jobs held for memory use (34) or a problem with the machine, but not those held by the user (1)',
        f'periodic_release = (HoldReasonCode =!= 1) && (NumHolds <= {MAX_RETRIES}) && '
        f'(HoldReasonCode == 34 || time() - EnteredCurrentStatus > 300)',
        f'periodic_remove = (JobStatus == 5) && (HoldReasonCode =!= 1) && (NumHolds > {MAX_RETRIES})',
        '',
        f'output = logs/{stage}.out',
        f'error = logs/{stage}.err',
        'log = logs/condor.log',
        '',
        '# Home directories are shared between all machines',
        'transfer_executable = False',
        'should_transfer_files = NO',
        'queue',
        ''])


def dag_description(run: Run) -> str:
    stages = run.job['stages']
    lines = [f'# AlphaFold 3 prediction of {run.job["name"]}, written by alphafold3.py']
    lines.extend(f'JOB {stage} {stage}.sub' for stage in stages)
    if len(stages) == 2:
        lines.append(f'PARENT {stages[0]} CHILD {stages[1]}')
    lines.extend(['',
                  '# Record the outcome in the STATUS file. This runs on the access point, even if the jobs failed.',
                  'FINAL finish finish.sub NOOP',
                  f'SCRIPT POST finish /usr/bin/python3 {run.path("alphafold3.py")} --job-dir {run.directory} '
                  f'--stage finish --dag-status $DAG_STATUS',
                  ''])
    return '\n'.join(lines)


def safe_name(name: str) -> str:
    """ The name that AlphaFold 3 uses for directories and files (Input.sanitised_name). """
    allowed = set(string.ascii_letters + string.digits + '_-.')
    return ''.join(_ for _ in name.replace(' ', '_') if _ in allowed)


def new_directory(parent: str, name: str) -> str:
    """ Create a directory, adding the time to its name (as AlphaFold 3 does) if there already is one with files. """
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    candidates = [name, f'{name}_{stamp}'] + [f'{name}_{stamp}_{i}' for i in range(2, 10000)]
    for candidate in candidates:
        path = os.path.join(parent, candidate)
        if not os.path.exists(path) or (os.path.isdir(path) and not os.listdir(path)):
            os.makedirs(path, exist_ok=True)
            return path
    raise IOError(f'Unable to create a directory for {name} in {parent}.')


def load_predictions(arguments) -> List[Tuple[Union[dict, list], str]]:
    """ Returns the input of each prediction, and the file that it came from. """
    if os.path.isdir(arguments.input):
        files = sorted(os.path.join(arguments.input, _) for _ in os.listdir(arguments.input)
                       if _.endswith('.json') and os.path.isfile(os.path.join(arguments.input, _)))
        if not files:
            raise ValueError(f'There are no JSON files in the directory \'{arguments.input}\'.')
    elif arguments.input.lower().endswith('.json'):
        files = [arguments.input]
    else:
        return [(load_fasta(arguments), arguments.input)]

    predictions = []
    for file in files:
        af3_input = load_alphafold3_json(file)
        # A list is a set of AlphaFold Server jobs, each of which is a prediction of its own
        jobs = [[_] for _ in af3_input] if isinstance(af3_input, list) else [af3_input]
        if not jobs:
            raise ValueError(f'Your input JSON file \'{file}\' does not contain any jobs.')
        predictions.extend((_, file) for _ in jobs)
    return predictions


def input_name(af3_input: Union[dict, list]) -> str:
    job = af3_input[0] if isinstance(af3_input, list) else af3_input
    name = job.get('name') if isinstance(job, dict) else None
    if not isinstance(name, str) or not safe_name(name).strip('.'):
        raise ValueError('Each prediction needs a name with at least one letter or digit.')
    return name


def has_msas(kind: str, chain: dict) -> bool:
    """ Whether a chain in the AlphaFold 3 dialect has all the MSAs that are used for its type. """
    keys = {'protein': ('unpairedMsa', 'pairedMsa'), 'rna': ('unpairedMsa',)}.get(kind, ())
    return all(chain.get(_) is not None or chain.get(_ + 'Path') is not None for _ in keys)


def needs_alignment(af3_input: Union[dict, list]) -> bool:
    """ Whether there is anything to search for, or the input already has the alignments and templates. """
    if isinstance(af3_input, list):
        return True
    for kind, chain, _ in polymer_chains(af3_input):
        if kind == 'protein' and not (has_msas(kind, chain) and chain.get('templates') is not None):
            return True
        if kind == 'rna' and not has_msas(kind, chain):
            return True
    return False


def only_needs_templates(af3_input: Union[dict, list]) -> bool:
    """ Whether all that's left to search for is templates, which takes much less time than the alignments. """
    return (isinstance(af3_input, dict) and needs_alignment(af3_input)
            and all(has_msas(kind, chain) for kind, chain, _ in polymer_chains(af3_input)))


def copy_input(af3_input: Union[dict, list], source: str, destination: str) -> str:
    """ Write the input to the job's directory, with copies of any files that it refers to.

    The input may be on a disk that other machines can't see, and shouldn't change while the job is in the queue. """
    af3_input = json.loads(json.dumps(af3_input))
    copied = {}

    def copy_reference(container: dict, key: str) -> None:
        if not container.get(key):
            return
        path = os.path.join(source, container[key])
        if not os.path.isfile(path):
            raise ValueError(f'Your input refers to a file that does not exist: {path}')
        if path not in copied:
            # Keep the end of the name, as AlphaFold 3 uses the extension to recognize compressed files
            copied[path] = f'{len(copied) + 1}_{os.path.basename(path)}'
            shutil.copyfile(path, os.path.join(destination, copied[path]))
        container[key] = copied[path]

    if isinstance(af3_input, dict):
        copy_reference(af3_input, 'userCCDPath')
        for _, chain, _ in polymer_chains(af3_input):
            copy_reference(chain, 'unpairedMsaPath')
            copy_reference(chain, 'pairedMsaPath')
            for template in chain.get('templates') or []:
                copy_reference(template, 'mmcifPath')
    json_path = os.path.join(destination, 'input.json')
    write_json(json_path, af3_input)
    return json_path


# The options that the jobs need, stored in job.json
JOB_OPTIONS = ('database', 'models', 'singularity_container', 'singularity_container_arm', 'cuda_dir', 'unified_memory',
               'force', 'verbose', 'config', 'flash_attention_implementation', 'max_template_date', 'num_recycles',
               'num_diffusion_samples', 'buckets', 'save_embeddings')


def check_output_is_shared(output: str, option: str = '--output-dir') -> None:
    real_path = os.path.realpath(output)
    for directory in LOCAL_DIRS:
        if real_path == directory or real_path.startswith(directory + '/'):
            raise RunError(f"The directory '{output}' is on a disk that only this machine can see, and "
                           f"AlphaFold 3 will run on another machine. Please choose a directory in your home directory "
                           f"with {option}, for example:\n  {option} ~/alphafold3_results")


def create_run(arguments, af3_input: Union[dict, list], input_file: str, alignment_source: str = '',
               directory: Optional[str] = None) -> Run:
    """ Write everything needed to run a prediction to a new directory in JOBS_DIR.

    With a directory, it's written there instead, for the user to change before submitting it. """
    name = input_name(af3_input)
    results = new_directory(arguments.output, safe_name(name))
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    prepare_only = directory is not None
    if prepare_only:
        os.makedirs(directory, exist_ok=True)
    else:
        directory = new_directory(JOBS_DIR, f'{safe_name(name)}-{stamp}')
    try:
        tokens = estimate_tokens(af3_input)
        resources = {}
        if arguments.run_data_pipeline and needs_alignment(af3_input):
            resources[ALIGNMENT] = alignment_resources(af3_input)
        if arguments.run_inference:
            resources[INFERENCE] = inference_resources(tokens)

        job = {
            'name': name,
            'safe_name': safe_name(name),
            'input': input_file,
            'results': results,
            'tokens': tokens,
            'submitted': None if prepare_only else time.time(),
            'stages': list(resources),
            'titles': dict(STAGE_TITLES, **({ALIGNMENT: TEMPLATES_TITLE} if only_needs_templates(af3_input) else {})),
            'alignment_source': alignment_source,
            'needs': {stage: _['needs'] for stage, _ in resources.items()},
            'options': {option: getattr(arguments, option) for option in JOB_OPTIONS},
        }
        if prepare_only:
            job['prepared_in'] = directory
        stages = {stage: {'state': 'waiting'} for stage in job['stages']}
        state = 'prepared' if prepare_only else 'active'
        run = Run(directory, job, {'state': state, 'message': '', 'stages': stages})

        os.makedirs(run.path('logs'))
        os.makedirs(run.path('input'))
        copy_input(af3_input, os.path.dirname(input_file), run.path('input'))
        # The jobs use a copy of this script, so that installing a new version doesn't affect those in the queue
        shutil.copyfile(__file__, run.path('alphafold3.py'))
        os.chmod(run.path('alphafold3.py'), 0o755)
        for stage in job['stages']:
            # The ARM container is only for the GH200, where the GPU is the reason to use it
            arm = stage == INFERENCE and os.path.isfile(arguments.singularity_container_arm or '')
            architectures = ['X86_64', 'aarch64'] if arm else ['X86_64']
            write_text(run.path(f'{stage}.sub'), submit_description(run, stage, resources[stage], architectures))
        write_text(run.path('finish.sub'), '# Not run: alphafold3.dag only uses this step for its script\n'
                                           'executable = /bin/true\nqueue\n')
        write_text(run.path('alphafold3.dag'), dag_description(run))
        run.save_job()
        run.update()
    except BaseException:
        discard_run(directory, results)
        raise
    return run


def discard_run(directory: str, results: str) -> None:
    """ Remove what create_run() made, when it couldn't be submitted. """
    shutil.rmtree(directory, ignore_errors=True)
    try:
        status_file = os.path.join(results, 'STATUS')
        if os.path.exists(status_file):
            os.unlink(status_file)
        os.rmdir(results)
    except OSError as e:
        logger.debug('Not removing %s: %s', results, e)


def import_htcondor():
    try:
        import htcondor2
    except ImportError as e:
        raise RunError(f'The HTCondor Python library (htcondor2) is not available on this machine, so AlphaFold 3 jobs '
                       f'can\'t be submitted or checked from here: {e}. Please report this to NMRbox '
                       f'support.') from None
    return htcondor2


def submit_run(run: Run) -> None:
    htcondor = import_htcondor()
    # DAGMan runs on the access point, in the directory it's submitted from
    previous_directory = os.getcwd()
    os.chdir(run.directory)
    try:
        description = htcondor.Submit.from_dag('alphafold3.dag', {'BatchName': f'alphafold3 {run.job["safe_name"]}'})
        with warnings.catch_warnings():
            # The access point says this for every job. Only hide it if it's the only warning.
            warnings.filterwarnings('ignore', r'Submit succeeded with warning: [^|\n]*maximum runtime is set to '
                                              r'[^|\n]*$')
            result = htcondor.Schedd().submit(description)
    finally:
        os.chdir(previous_directory)
    run.job['cluster'] = result.cluster()
    run.save_job()
    run.write_status_file()
    logger.info('user=%s submitted cluster=%s tokens=%s stages=%s', getpass.getuser(), run.job['cluster'],
                run.job['tokens'], ','.join(run.job['stages']))


def check_submit_files_directory(directory: str) -> None:
    """ Check that the files for HTCondor can be written to and used from this directory. """
    if not re.fullmatch(r'[\w./+-]+', directory, re.ASCII):
        raise RunError(f"The directory '{directory}' can't be used with --write-submit-files, because HTCondor doesn't "
                       f"support spaces or special characters there.")
    if os.path.exists(directory) and (not os.path.isdir(directory) or os.listdir(directory)):
        raise RunError(f"'{directory}' already exists. Please choose a new or empty directory for "
                       f"--write-submit-files.")
    check_output_is_shared(directory, '--write-submit-files')


def submit_prepared(directory: str) -> None:
    """ Submit a prediction that was written with --write-submit-files, with the changes that the user made. """
    htcondor = import_htcondor()
    try:
        run = Run.load(directory)
    except (OSError, ValueError) as e:
        raise RunError(f"'{directory}' doesn't have a prediction that was written with --write-submit-files: "
                       f"{e}") from None
    if 'prepared_in' not in run.job:
        raise RunError(f"'{directory}' was not written with --write-submit-files.")
    if os.path.realpath(run.job['prepared_in']) != os.path.realpath(directory):
        raise RunError(f"The files in '{directory}' only work in the directory they were written to, which is "
                       f"'{run.job['prepared_in']}'. Please move them back, or use --write-submit-files again.")
    if 'cluster' in run.job or run.status['state'] != 'prepared':
        raise RunError(f"The prediction in '{directory}' was already submitted. To run it again, use "
                       f"--write-submit-files with a new directory.")

    run = Run(run.job['prepared_in'], run.job, run.status)
    os.makedirs(run.job['results'], exist_ok=True)
    os.makedirs(JOBS_DIR, mode=0o700, exist_ok=True)
    os.makedirs(JAX_CACHE_DIR, exist_ok=True)
    # The user may have changed what the jobs need
    original_needs = run.job['needs']
    run.job['needs'] = {stage: f'what {stage}.sub asks for' for stage in run.job['stages']}
    run.job['submitted'] = time.time()
    # This makes it show up with the other predictions. The directory may have been used before, and emptied since.
    for name in os.listdir(JOBS_DIR):
        link = os.path.join(JOBS_DIR, name)
        if os.path.islink(link) and os.path.realpath(link) == os.path.realpath(run.directory):
            os.unlink(link)
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    link = new_directory(JOBS_DIR, f'{run.job["safe_name"]}-{stamp}')
    os.rmdir(link)
    os.symlink(run.directory, link)
    try:
        run.save_job()
        run.update(state='active')
        submit_run(run)
    except (htcondor.HTCondorException, OSError, RuntimeError) as e:
        # Leave it as it was, so that the user can correct it
        os.unlink(link)
        if os.path.exists(run.path('alphafold3.dag.condor.sub')):
            os.unlink(run.path('alphafold3.dag.condor.sub'))
        run.job.update(needs=original_needs, submitted=None)
        run.save_job()
        run.update(state='prepared')
        raise RunError(f'HTCondor did not accept the job for {run.job["name"]}: {e}') from None
    print_submitted(run)


def print_submitted(run: Run) -> None:
    print(f'Submitted {run.job["name"]} to HTCondor as job {run.job["cluster"]}. You can log out, and it will '
          f'continue. Progress is written to {os.path.join(run.job["results"], "STATUS")}')


def print_prepared(run: Run) -> None:
    files = [f'{stage}.sub' for stage in run.job['stages']]
    print(f'\nWrote the HTCondor submit files for {run.job["name"]}, without submitting them:')
    for name in files:
        print(f'  {run.path(name)}')
    print(f'After making your changes, submit it with:\n  {COMMAND} --submit {run.directory}')


def submit(arguments) -> int:
    """ Submit the input to HTCondor, or only write the files for that. Returns the number of predictions. """
    prepare_only = arguments.submit_files is not None
    if prepare_only:
        check_submit_files_directory(arguments.submit_files)
    else:
        htcondor = import_htcondor()
    for path, kind in ((arguments.singularity_container, 'container'), (arguments.database, 'database'),
                       (arguments.models, 'model parameters')):
        if not os.path.exists(path):
            raise IOError(f"The AlphaFold 3 {kind} '{path}' does not exist.")
    check_output_is_shared(arguments.output)
    check_output_is_shared(STATE_DIR)

    # Check everything before submitting anything
    predictions = load_predictions(arguments)
    for af3_input, _ in predictions:
        name = input_name(af3_input)
        if not arguments.run_data_pipeline and needs_alignment(af3_input):
            raise ValueError(f'The input for \'{name}\' doesn\'t have alignments and templates for all of its chains, '
                             f'so it can\'t be used with --no_data_pipeline.')
        if not arguments.run_inference and not needs_alignment(af3_input):
            raise ValueError(f'The input for \'{name}\' already has alignments and templates for all of its chains, so '
                             f'there is nothing to do with --no_inference.')

    make_output_dir(arguments.output)
    os.makedirs(JOBS_DIR, mode=0o700, exist_ok=True)
    os.makedirs(JAX_CACHE_DIR, exist_ok=True)
    is_fasta = not os.path.isdir(arguments.input) and not arguments.input.lower().endswith('.json')
    fasta_input = json.loads(json.dumps(predictions[0][0])) if is_fasta else None
    from_library = use_library(arguments, predictions)
    for i, (af3_input, input_file) in enumerate(predictions):
        directory = arguments.submit_files
        if prepare_only and os.path.isdir(arguments.input):
            directory = new_directory(directory, safe_name(input_name(af3_input)))
        run = create_run(arguments, af3_input, input_file, from_library.get(i, ''), directory)
        if not prepare_only:
            try:
                submit_run(run)
            except (htcondor.HTCondorException, OSError, RuntimeError) as e:
                discard_run(run.directory, run.job['results'])
                raise RunError(f'HTCondor did not accept the job for {run.job["name"]}: {e}') from None
        if is_fasta:
            # Without the alignment, as that's only complete for this exact set of chains
            write_converted_input(fasta_input, run.job['results'])
        (print_prepared if prepare_only else print_submitted)(run)
        if run.job['tokens'] > MAX_TOKENS_80GB and arguments.run_inference:
            print(f'  Warning: this input has about {run.job["tokens"]} tokens. AlphaFold 3 is only known to work up '
                  f'to {MAX_TOKENS_80GB} tokens, so it may be very slow or run out of memory.')
    return len(predictions)


# The values of JobStatus in HTCondor
IDLE, RUNNING, REMOVED, COMPLETED, HELD, TRANSFERRING, SUSPENDED = range(1, 8)


def query_queue() -> Dict[int, dict]:
    """ Returns {DAG cluster: {'dag': job ad, 'stages': {stage: job ad}}} for the user's AlphaFold 3 runs. """
    htcondor = import_htcondor()
    attributes = ['ClusterId', 'JobStatus', 'JobUniverse', 'DAGManJobId', 'DAGNodeName', 'HoldReason',
                  'HoldReasonCode', 'EnteredCurrentStatus', 'NumHolds']
    queue = collections.defaultdict(lambda: {'dag': None, 'stages': {}})
    for ad in htcondor.Schedd().query(constraint=f'Owner == "{getpass.getuser()}"', projection=attributes):
        if ad.get('DAGManJobId') is not None and ad.get('DAGNodeName') in STAGE_TITLES:
            queue[ad['DAGManJobId']]['stages'][ad['DAGNodeName']] = ad
        else:
            queue[ad['ClusterId']]['dag'] = ad
    return queue


def live_summary(run: Run, stage: str, ad: dict) -> Optional[str]:
    """ Describe a job in the queue, if HTCondor knows more than the job itself could record. """
    waited = format_duration(time.time() - ad.get('EnteredCurrentStatus', time.time()))
    if ad['JobStatus'] == HELD:
        if ad.get('HoldReasonCode') == 1:
            return f'on hold. To continue, run: condor_release {ad["ClusterId"]}'
        if ad.get('NumHolds', 0) > MAX_RETRIES:
            return f'stopped by HTCondor, and won\'t be tried again: {ad.get("HoldReason")}'
        return f'stopped by HTCondor, and will be tried again: {ad.get("HoldReason")}'
    if ad['JobStatus'] == IDLE:
        return f'in the queue for {waited}, waiting for a machine with {run.job["needs"][stage]}'
    if ad['JobStatus'] == SUSPENDED:
        return f'suspended for {waited}, because the machine is busy'
    return None


def refresh(run: Run, entry: Optional[dict]) -> str:
    """ Bring the status of a run up to date with the queue. Returns the description. """
    if entry is None or entry['dag'] is None:
        # The jobs record the outcome before they leave the queue, so read it again before drawing conclusions
        run.reload_status()
        if not run.finished and time.time() - run.job['submitted'] > 60:
            run.update(state='failed', message='This prediction is no longer in the HTCondor queue, but did not '
                                               'finish. Please submit it again.')
        return run.describe()

    live = {}
    for stage, ad in entry['stages'].items():
        summary = live_summary(run, stage, ad)
        if summary:
            live[stage] = summary
    if entry['dag']['JobStatus'] != RUNNING:
        # What submits the jobs isn't running, so the next job won't start, even if a machine is free
        if entry['dag']['JobStatus'] == HELD:
            summary = f'on hold. To continue, run: condor_release {run.job["cluster"]}'
        else:
            summary = 'waiting for HTCondor to start this prediction'
        for stage in run.job['stages']:
            if run.status['stages'][stage]['state'] != 'done' and stage not in entry['stages']:
                live[stage] = summary
                break
    run.write_status_file(live)
    return run.describe(live)


def show_status() -> None:
    """ Print the status of the user's runs, and refresh their STATUS files. """
    queue, queue_error = {}, None
    runs = []
    for directory in sorted(os.listdir(JOBS_DIR)) if os.path.isdir(JOBS_DIR) else []:
        try:
            run = Run.load(os.path.join(JOBS_DIR, directory))
        except (OSError, ValueError, KeyError) as e:
            logger.debug('Skipping %s: %s', directory, e)
            continue
        # Without a job number, it's still being submitted
        if 'cluster' in run.job and not (run.finished and
                                         time.time() - run.status['updated'] > SHOW_FINISHED_DAYS * 24 * 3600):
            runs.append(run)
    runs.sort(key=lambda _: _.job['submitted'])

    if any(not run.finished for run in runs):
        try:
            queue = query_queue()
        except Exception as e:  # The library raises several unrelated types
            queue_error = e

    if not runs:
        print(f'You have no AlphaFold 3 predictions in progress, and none that finished in the last '
              f'{SHOW_FINISHED_DAYS} days.')
        return
    active = []
    for run in runs:
        if run.finished:
            continue
        description = run.describe() if queue_error else refresh(run, queue.get(run.job['cluster']))
        if not run.finished:
            active.append(description)
    for description in active:
        print('\n' + '-' * 80 + '\n' + '\n'.join(_ for _ in description.splitlines()
                                                 if not _.startswith('This file is updated')).rstrip())
    finished = [run for run in runs if run.finished]
    if finished:
        print('\n' + '-' * 80 + f'\nFinished in the last {SHOW_FINISHED_DAYS} days:')
        for run in finished:
            print(f'  {format_time(run.status["updated"])}  {run.headline():<10} {run.job["name"]}: '
                  f'{run.job["results"]}')
            if run.status['state'] == 'failed':
                print(f'{"":20}The reason is in the STATUS file in that directory.')
    if queue_error:
        print(f'\nWarning: HTCondor could not be reached, so this may be out of date: {queue_error}')


def print_how_to_check(count: int) -> None:
    print(f'\nTo check the status of {"this job" if count == 1 else "these jobs"}, run \'{COMMAND}\'.')


# What AlphaFold 3 prints at each step, and what to show for it
PROGRESS = (
    (re.compile(r'Running data pipeline for chain (\S+?)\.\.\.'), 'searching for sequences similar to chain {0}'),
    (re.compile(r'Getting protein templates for sequence'), 'searching for templates'),
    (re.compile(r'Checking that model parameters can be loaded'), 'loading the model'),
    (re.compile(r'Featurising data with'), 'preparing the input for the model'),
    (re.compile(r'Running model inference with seed (\d+)\.\.\.'), 'predicting with seed {0} ({count} of {seeds})'),
    (re.compile(r'Writing outputs with'), 'writing the results'),
)


def explain_failure(lines: List[str]) -> str:
    """ Turn the end of the AlphaFold 3 output into a message for the user. """
    text = '\n'.join(lines)
    if 'RESOURCE_EXHAUSTED' in text or 'CUDA_ERROR_OUT_OF_MEMORY' in text:
        message = 'AlphaFold 3 ran out of GPU memory. The input is probably too large.'
    else:
        message = 'AlphaFold 3 stopped with an error.'
    return message + ' The end of its output was:\n' + '\n'.join('  ' + _[:300] for _ in lines[-12:])


def stage_command(run: Run, stage: str, arguments) -> List[str]:
    """ Check this machine, and build the AlphaFold 3 command for a stage. """
    try:
        check_paths(arguments)
    except OSError as e:
        raise RunError(f'{e} This is a problem with the machine {socket.gethostname()}.',
                       EXIT_MACHINE_PROBLEM) from None
    gpu_info = choose_gpu_settings(arguments, run.job['tokens'])

    results, name = run.job['results'], run.job['safe_name']
    if stage == INFERENCE and ALIGNMENT in run.job['stages']:
        host_input = os.path.join(results, f'{name}_data.json')
        json_path = f'{CONTAINER_OUTPUT}/{name}/{name}_data.json'
    else:
        host_input = json_path = run.path('input', 'input.json')
    # It can take a moment for files written on another machine to show up
    for _ in range(12):
        if os.path.isfile(host_input):
            break
        time.sleep(5)
    else:
        raise RunError(f'The input file {host_input} is missing.')

    # AlphaFold 3 always writes to a directory named after the input, which may not be the name of our directory
    binds = [f'{results}:{CONTAINER_OUTPUT}/{name}', f'{run.directory}:{run.directory}:ro']
    alphafold_arguments = ['--json_path', json_path, '--output_dir', CONTAINER_OUTPUT, '--force_output_dir']
    if stage == INFERENCE:
        os.makedirs(JAX_CACHE_DIR, exist_ok=True)
        binds.append(JAX_CACHE_DIR)
        alphafold_arguments.extend(['--jax_compilation_cache_dir', JAX_CACHE_DIR])
    command = build_command(arguments, gpu_info, binds, alphafold_arguments)
    # Otherwise the output only arrives once there is a lot of it
    command[2:2] = ['--env', 'PYTHONUNBUFFERED=1']
    return command


def run_stage(run: Run, stage: str) -> int:
    """ Run one stage, from an HTCondor job. Returns the exit code, which decides whether HTCondor tries it again. """
    arguments = argparse.Namespace(**run.job['options'])
    arguments.run_data_pipeline = stage == ALIGNMENT
    arguments.run_inference = stage == INFERENCE
    host = socket.gethostname().split('.')[0]
    run.update(stage, {'state': 'running', 'host': host, 'started': time.time(), 'detail': '', 'error': ''})

    try:
        command = stage_command(run, stage, arguments)
    except (RunError, OSError) as e:
        exit_code = getattr(e, 'exit_code', 1)
        print(e)
        retry = RETRY_EXIT_CODES[0] <= exit_code <= RETRY_EXIT_CODES[1]
        run.update(stage, {'state': 'retrying' if retry else 'failed', 'ended': time.time(), 'error': str(e)})
        return exit_code

    print(f'Executing command on {socket.gethostname()}: {" ".join(command)}', flush=True)
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')

    def interrupted(*_):
        # HTCondor is removing the job from this machine. It stops everything that is still running shortly after this.
        run.update(stage, {'state': 'interrupted', 'ended': time.time()})
        process.terminate()
        os._exit(128 + signal.SIGTERM)

    signal.signal(signal.SIGTERM, interrupted)

    with open(run.path('input', 'input.json')) as fp:
        af3_input = json.load(fp)
    seeds = len((af3_input[0] if isinstance(af3_input, list) else af3_input).get('modelSeeds') or [1])
    seeds_started = 0
    last_lines = collections.deque(maxlen=40)
    container_results = f'{CONTAINER_OUTPUT}/{run.job["safe_name"]}'
    for line in process.stdout:
        line = line.rstrip('\n').replace(container_results, run.job['results'])
        print(line, flush=True)
        if line.strip():
            last_lines.append(line)
        for pattern, text in PROGRESS:
            match = pattern.search(line)
            if match:
                seeds_started += '{count}' in text
                run.update(stage, {'detail': text.format(*match.groups(), count=seeds_started, seeds=seeds)})
    exit_code = process.wait()
    signal.signal(signal.SIGTERM, signal.SIG_DFL)

    if exit_code == 0:
        run.update(stage, {'state': 'done', 'ended': time.time(), 'detail': ''})
        return 0
    error = explain_failure(list(last_lines))
    if exit_code == 255:
        # Singularity's own exit code for when it can't start the container
        run.update(stage, {'state': 'retrying', 'ended': time.time(), 'error': error})
        return EXIT_MACHINE_PROBLEM
    if exit_code in (-signal.SIGKILL, 128 + signal.SIGKILL):
        # HTCondor holds the job if it used more memory than it requested, and then starts it again with more
        run.update(stage, {'state': 'interrupted', 'ended': time.time(),
                           'error': 'AlphaFold 3 was killed, most likely because the machine ran out of memory.'})
        return 128 + signal.SIGKILL
    run.update(stage, {'state': 'failed', 'ended': time.time(), 'error': error})
    return 1


def give_up_reason(run: Run) -> str:
    """ Find why HTCondor last held a job of this run in its log, if it was held too often and removed for that. """
    try:
        with open(run.path('logs', 'condor.log')) as fp:
            lines = [_.strip() for _ in fp]
    except OSError:
        return ''
    reason = ''
    for line, following in zip(lines, lines[1:]):
        if re.match(r'012 \(', line):
            reason = following
    return reason if any('PeriodicRemove expression' in _ for _ in lines) else ''


def finish(run: Run, dag_status: int) -> int:
    """ Record the outcome, once all jobs are finished. Runs on the access point. """
    unfinished = [_ for _ in run.job['stages'] if run.status['stages'][_]['state'] != 'done']
    if dag_status == 0 and not unfinished:
        run.update(state='done', message='')
        return 0
    if dag_status == 4:
        run.update(state='cancelled', message='This prediction was removed from the HTCondor queue before it finished.')
        return 1
    stage = unfinished[0] if unfinished else run.job['stages'][-1]
    info = run.status['stages'][stage]
    hold_reason = give_up_reason(run)
    if hold_reason:
        message = f'HTCondor stopped the job {MAX_RETRIES + 1} times. The last time, the reason was:\n  {hold_reason}'
    elif info.get('error'):
        message = info['error']
    elif 'prepared_in' in run.job and info['state'] == 'waiting':
        message = (f'This job never started. If you changed {stage}.sub, please check it for mistakes. The messages '
                   f'from HTCondor about it are in:\n  {run.path("alphafold3.dag.dagman.out")}')
    else:
        message = 'The job stopped without an explanation. Please check the logs.'
    run.update(stage, {'state': 'failed'}, state='failed', message=message)
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Predict structures with AlphaFold 3. This submits the prediction '
                                                 'to HTCondor, which runs it on a suitable machine, and shows the '
                                                 'progress of all your predictions. Run it without an input to only '
                                                 'see the progress. The input may be a FASTA file of protein '
                                                 'sequences, an AlphaFold 3 input JSON file, or a directory of '
                                                 'AlphaFold 3 input JSON files, each of which is a separate '
                                                 'prediction. If called from within an HTCondor job, it runs '
                                                 'AlphaFold 3 directly.')
    parser.add_argument("--output-dir", "-o", action="store", default=".", dest='output',
                        help='The directory for the results. Each prediction gets its own directory in it, with a '
                             'STATUS file that shows the progress. It must be on a shared disk, such as your home '
                             'directory, and not in /scratch or /tmp. Defaults to the current directory.')
    parser.add_argument('-v', '--verbose', dest='verbose', action='store_true', help="Be verbose.")
    parser.add_argument('--version', action='version', version='%(prog)s 3.0.5')
    parser.add_argument('input', action="store", metavar='INPUT', nargs='?', default=None,
                        help='The FASTA file, AlphaFold 3 JSON file, or directory of AlphaFold 3 JSON files to use for '
                             'the calculation. JSON files must end in ".json". Leave this out to see the progress of '
                             'your predictions.')
    parser.add_argument('-l', '--loglevel', default='WARNING', type=str.upper,
                        choices=['DEBUG', 'INFO', 'WARNING', 'WARN', 'ERROR', 'CRITICAL'],
                        help="Python logging level")
    parser.add_argument('--num-seeds', dest='num_seeds', action='store', type=int, default=1,
                        help='When the input is a FASTA file, the number of model seeds to use. Each seed generates '
                             'a set of diffusion samples (5 by default). Ignored for JSON input, which specifies its '
                             'own model seeds. Defaults to 1.')

    advanced = parser.add_argument_group('advanced options')
    advanced.add_argument('--config', action='store', default=None,
                          help=f'A config file specifying the container, database, and model paths in an '
                               f'[alphafold3] section. Defaults to {DEFAULT_CONFIG_FILE} if it exists.')
    advanced.add_argument("--database", "-d", action="store", default=None,
                          help='The path to the AlphaFold 3 database to use for the calculation.')
    advanced.add_argument("--models", "-m", action="store", default=None,
                          help='The path to the directory containing the AlphaFold 3 model parameters.')
    advanced.add_argument("--cuda-dir", dest='cuda_dir', action="store", default=None,
                          help='The path to the CUDA library to use.')
    advanced.add_argument('--no_msa_library', dest='use_msa_library', action='store_false',
                          help='Always compute the sequence alignment, instead of first checking if the OSG MSA '
                               'library already has it. The check sends a hash of the sequence to the library, not the '
                               'sequence itself. Your sequences are never uploaded.')
    advanced.add_argument('--write-submit-files', dest='submit_files', action='store', default=None, metavar='DIR',
                          help='Write the HTCondor submit files to this new directory, instead of submitting the '
                               'prediction, so that you can change them. It must be on a shared disk, such as your '
                               'home directory. If the input is a directory, each prediction gets its own directory '
                               'in it.')
    advanced.add_argument('--submit', dest='submit_prepared', action='store', default=None, metavar='DIR',
                          help='Submit a prediction that was written with --write-submit-files. Use this without an '
                               'input or other options, as those were already set when the files were written.')
    advanced.add_argument("--singularity-container", action="store", default=None, help=argparse.SUPPRESS)
    advanced.add_argument('--unified-memory', dest='unified_memory', action='store_true', help=argparse.SUPPRESS)
    advanced.add_argument('--no-unified-memory', dest='unified_memory', action='store_false', help=argparse.SUPPRESS)
    advanced.set_defaults(unified_memory=None)
    # NMRbox ADMIN USE ONLY. Hidden option that bypasses the requirement to run AlphaFold 3 from HTCondor, for admins
    # testing a build or diagnosing a problem outside a job. Using it as an NMRbox user is a violation of NMRbox
    # policy, and every use is logged to syslog.
    advanced.add_argument('--admin-skip-condor-check', dest='admin_skip_condor_check', action='store_true',
                          default=False, help=argparse.SUPPRESS)
    # Used by the jobs that this script submits
    advanced.add_argument('--job-dir', action='store', default=None, help=argparse.SUPPRESS)
    advanced.add_argument('--stage', choices=[ALIGNMENT, INFERENCE, 'finish'], default=None, help=argparse.SUPPRESS)
    advanced.add_argument('--dag-status', type=int, default=0, help=argparse.SUPPRESS)
    advanced.add_argument('-f', '--force', dest='force', action='store_true', default=False,
                          help='Try to run even if the GPU has too little free memory, is too old, or fails the check '
                               'that it works. Not recommended, as either failure or extremely long run times are '
                               'expected. Inference always requires a GPU.')

    alphafold_group = parser.add_argument_group('advanced AlphaFold 3 pass-through options')
    alphafold_group.add_argument("--max_template_date", action="store", default=None,
                                 help='If you are predicting the structure of a protein that is already in PDB'
                                      ' and you wish to avoid using it as a template, then max_template_date must be'
                                      ' set to be before the release date of the structure. Format: YYYY-MM-DD. '
                                      'AlphaFold 3 defaults to 2021-09-30.')
    alphafold_group.add_argument("--no_data_pipeline", dest='run_data_pipeline', action="store_false",
                                 help='Skip the data pipeline (MSA and template search). Use this if your input JSON '
                                      'already contains MSAs and templates, such as the *_data.json file written by a '
                                      'previous AlphaFold 3 run.')
    alphafold_group.add_argument("--no_inference", dest='run_inference', action="store_false",
                                 help='Only run the data pipeline (MSA and template search), not the structure '
                                      'prediction. This doesn\'t need a GPU. The resulting *_data.json file can be '
                                      'used as input to a later run with --no_data_pipeline, which can be run on a '
                                      'different machine.')
    alphafold_group.add_argument("--flash_attention_implementation", action="store", default=None,
                                 choices=['triton', 'cudnn', 'xla'],
                                 help='Flash attention implementation to use. Defaults to triton on Ampere or newer '
                                      'GPUs, and xla otherwise.')
    alphafold_group.add_argument("--num_recycles", action="store", type=int, default=None,
                                 help='Number of recycles to use during inference. AlphaFold 3 defaults to 10.')
    alphafold_group.add_argument("--num_diffusion_samples", action="store", type=int, default=None,
                                 help='Number of diffusion samples to generate per seed. AlphaFold 3 defaults to 5.')
    alphafold_group.add_argument("--buckets", action="store", default=None,
                                 help='Comma-separated list of strictly increasing token sizes for the compilation '
                                      'buckets. Useful to avoid recompilation for inputs of similar sizes.')
    alphafold_group.add_argument("--save_embeddings", action="store_true", default=False,
                                 help='Save the final trunk single and pair embeddings in the output.')

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    setup_logging(args.loglevel)

    if args.stage:
        run = Run.load(args.job_dir)
        if args.stage == 'finish':
            return finish(run, args.dag_status)
        log_condor_job()
        return run_stage(run, args.stage)

    run_directly = running_in_condor() or args.admin_skip_condor_check
    if args.submit_files is not None or args.submit_prepared is not None:
        if run_directly:
            parser.error('--write-submit-files and --submit can\'t be used from within an HTCondor job.')
        if args.submit_prepared is not None and (args.input or args.submit_files is not None):
            parser.error('--submit can\'t be used with an input or --write-submit-files.')
        if args.submit_files is not None and not args.input:
            parser.error('--write-submit-files requires an input.')
    if args.submit_prepared is not None:
        submit_prepared(abspath(os.path.expanduser(args.submit_prepared)))
        show_status()
        print_how_to_check(1)
        return 0
    if not args.input:
        if run_directly:
            parser.error('An input is required.')
        show_status()
        return 0

    if args.num_seeds < 1:
        parser.error('--num-seeds must be at least 1.')
    if not args.run_data_pipeline and not args.run_inference:
        parser.error('--no_data_pipeline and --no_inference cannot both be specified, as there would be nothing to do.')

    # Get absolute paths (the container, database, and model paths are resolved later, as they may come from config)
    args.output = abspath(os.path.expanduser(args.output))
    args.input = abspath(os.path.expanduser(args.input))
    if not os.path.exists(args.input):
        parser.error(f"The input '{args.input}' does not exist.")
    if args.submit_files is not None:
        args.submit_files = abspath(os.path.expanduser(args.submit_files))
    if args.config:
        args.config = abspath(args.config)
    resolve_paths(args)

    if not run_directly:
        count = submit(args)
        if args.submit_files is None:
            show_status()
            print_how_to_check(count)
        return 0
    if running_in_condor():
        log_condor_job()
    else:
        # Leave a record in syslog of every bypass, since only NMRbox admins are permitted to use it
        logger.warning('user=%s bypassed HTCondor with --admin-skip-condor-check', getpass.getuser())
    run_here(args)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RunError, ValueError, OSError) as error:
        print(f'Error: {error}', file=sys.stderr)
        sys.exit(getattr(error, 'exit_code', 1))
