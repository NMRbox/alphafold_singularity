#!/usr/bin/env python3

import argparse
import csv
import dataclasses
import datetime
import getpass
import json
import logging
import logging.handlers
import os
import re
import socket
import subprocess
import sys
from io import StringIO
from os.path import abspath
from typing import List, Union


logger = logging.getLogger('alphafold')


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
        syslog.setFormatter(logging.Formatter('alphafold[%(process)d]: %(message)s'))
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


def verify_condor(skip_check: bool = False) -> None:
    """Exit unless running under HTCondor; log the user and job id to syslog."""
    if skip_check:
        # Leave a record in syslog of every bypass, since only NMRbox admins are permitted to use it
        logger.warning('user=%s bypassed the HTCondor check with --admin-skip-condor-check', getpass.getuser())
        return
    job_ad = os.environ.get('_CONDOR_JOB_AD')
    logger.debug('Checking HTCondor environment: _CONDOR_JOB_AD=%r', job_ad)
    if not job_ad:
        logger.debug('_CONDOR_JOB_AD is not set; not running under HTCondor')
        print('alphafold must be run from HTCondor')
        sys.exit(1)
    logger.debug('_CONDOR_JOB_AD is set; running under HTCondor')
    job_id = get_condor_job_id(job_ad)
    logger.info('user=%s condor_job_id=%s', getpass.getuser(), job_id)


@dataclasses.dataclass
class GPUInfo:
    name: str = 'CPU'
    utilization_gpu: Union[int, float] = float('nan')
    memory_free: Union[int, float] = float('nan')
    memory_total: Union[int, float] = float('nan')
    index: Union[int, float] = None
    uuid: str = 'Unknown'


def get_gpu_information() -> GPUInfo:
    try:
        logger.debug('Querying GPUs with nvidia-smi')
        result = subprocess.run(['/usr/bin/nvidia-smi',
                                 '--query-gpu=name,utilization.gpu,memory.free,memory.total,index,uuid',
                                 '--format=csv,nounits,noheader'],
                                check=True, capture_output=True)
        csv_io = StringIO(result.stdout.decode())
        csv_reader = csv.reader(csv_io)
        csv_data = [_ for _ in csv_reader]
        available_gpus = [GPUInfo(name=_[0],
                                  utilization_gpu=int(_[1]),
                                  memory_free=int(_[2]),
                                  memory_total=int(_[3]),
                                  index=int(_[4]),
                                  uuid=_[5].strip()) for _ in csv_data]
        logger.debug('nvidia-smi reported %d GPU(s): %s', len(available_gpus), available_gpus)
        if len(available_gpus) == 0:
            logger.debug('No GPUs reported; using CPU placeholder')
            available_gpus.append(GPUInfo())

        # Check that they have a GPU (or proceed with CPU if override turned on)
        try:
            gpu_in_use = os.environ['CUDA_VISIBLE_DEVICES']
            logger.debug('CUDA_VISIBLE_DEVICES=%r', gpu_in_use)
            try:
                gpu_in_use = int(gpu_in_use)
                # HTCondor sets CUDA_VISIBLE_DEVICES to 10000 for a job that didn't request a GPU, to hide the GPUs
                if not 0 <= gpu_in_use < len(available_gpus):
                    logger.debug('GPU index %d does not exist; this job was not assigned a GPU', gpu_in_use)
                    return GPUInfo()
                logger.debug('Selecting GPU by index %d', gpu_in_use)
                return available_gpus[gpu_in_use]
            except ValueError:
                # Need to look up the GPU by UUID
                logger.debug('CUDA_VISIBLE_DEVICES is not an index; matching by UUID prefix')
                for gpu in available_gpus:
                    if gpu.uuid.startswith(gpu_in_use):
                        logger.debug('Matched GPU %s', gpu)
                        return gpu
                raise ValueError(f'The GPU specified by CUDA_VISIBLE_DEVICES ({gpu_in_use}) doesn\'t appear to exist '
                                 f'in the output of nvidia-smi. This may be a system misconfiguration issue.')
        except KeyError:
            logger.debug('CUDA_VISIBLE_DEVICES not set; using first GPU')
            return available_gpus[0]

    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        logger.debug('nvidia-smi failed (%s); assuming no GPU', e)
        return GPUInfo()


# Run in a separate process by check_gpu_works(). Starts CUDA on each visible GPU, as JAX will, and prints a JSON list of
# the problems found, or an empty list if at least one GPU works.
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
    itself can't run, this returns an empty list, and JAX will raise an error if the GPU really doesn't work.
    """
    try:
        result = subprocess.run([sys.executable, '-c', CUDA_PROBE], capture_output=True, timeout=120)
    except subprocess.TimeoutExpired:
        return ['CUDA did not respond within 2 minutes']
    logger.debug('CUDA check: exit code %s, stdout=%r, stderr=%r', result.returncode, result.stdout, result.stderr)
    if result.returncode != 0:
        return []
    return json.loads(result.stdout)


def read_fasta(file_path):
    with open(file_path, 'r') as fp:
        name, seq = None, []
        for line in fp:
            line = line.rstrip()
            if line.startswith(">"):
                if name:
                    yield name, ''.join(seq)
                name, seq = line, []
            else:
                seq.append(line)
        if name:
            yield name, ''.join(seq)


def run(arguments):
    # Ensure output directory is writeable
    try:
        test_path = os.path.join(args.output, '.KD5cpxqYzBNqaBZ66guDuh33ns7JYz2jrKq')
        with open(test_path, 'w'):
            pass
        os.unlink(test_path)
    except (IOError, PermissionError):
        raise IOError(f"Your specified output directory '{args.output}' is not "
                      f"writeable. Please choose a different output directory.") from None

    gpu_info = get_gpu_information()
    logger.debug('GPU check: name=%s memory_free=%s force=%s', gpu_info.name, gpu_info.memory_free, arguments.force)
    if not arguments.force and gpu_info.name == 'CPU':
        logger.debug('No GPU detected and --force not given; exiting')
        print('AlphaFold requires a GPU, but this job was not given one. Add the line "request_gpus = 1" to your '
              'HTCondor submit file and submit the job again. If your submit file already has that line, please '
              f'report this message to NMRbox support, as the GPU on {socket.gethostname()} may not be working.')
        sys.exit(2)

    # Check that there is enough free GPU RAM to run
    if not arguments.force and gpu_info.memory_free < 10000:
        logger.debug('Only %sMB GPU memory free (< 10000MB) and --force not given; exiting', gpu_info.memory_free)
        print('AlphaFold requires a large amount of GPU ram available, and this machine has less than 10GB free. '
              'Most likely this means that another user is already using this GPU. Please try again on another '
              'machine. Available machines: https://nmrbox.org/hardware#details')
        sys.exit(3)

    # Check that the GPU actually works, so that users get a clear message rather than a traceback from JAX
    if not arguments.force:
        gpu_problems = check_gpu_works()
        if gpu_problems:
            hostname = socket.gethostname()
            logger.info('user=%s GPU not working on %s: %s', getpass.getuser(), hostname, '; '.join(gpu_problems))
            print(f'The GPU assigned to this job on {hostname} is not working, so AlphaFold cannot run on it. This is a '
                  f'problem with the machine, not with your input. Please try again on another machine, and report this '
                  f'message to NMRbox support so that the GPU can be fixed.')
            for problem in gpu_problems:
                print(f'  {problem}')
            sys.exit(4)

    # Only use GPU relaxation on the A100
    if arguments.gpu_relax is None:
        arguments.gpu_relax = gpu_info.name in ['A100-PCIE-40GB', 'NVIDIA A100-PCIE-40GB', 'NVIDIA A100-SXM4-80GB',
                                                'NVIDIA A100-SXM4-40GB', 'Tesla V100-PCIE-32GB', 'NVIDIA H100 PCIe']

    # Print run configuration
    if arguments.verbose:
        print(f"Detected GPU: {gpu_info.name} ({gpu_info.memory_free}MB free GPU RAM out of"
              f" {gpu_info.memory_total}MB total)")
        print(f"GPU relax setting: {args.gpu_relax}")

    sequences = list(read_fasta(arguments.FASTA_file))
    num_chains = len(sequences)

    if num_chains == 0:
        raise ValueError('Your FASTA file does\'t appear to be valid. Please consult documentation here: '
                         'https://en.wikipedia.org/wiki/FASTA_format')
    for chain in sequences:
        if chain[1].upper() != chain[1]:
            raise ValueError('Your FASTA file does\'t appear to be valid. All residues must be specified '
                             f'using capital letters. Problem in sequence: {chain[1]}')
        if 'X' in chain[1]:
            raise ValueError('You have an unknown residue in your sequence - that isn\'t allowed. Problem in sequence '
                             f'{chain[1]}')

    total_aa = sum([len(_[1]) for _ in sequences])
    if total_aa > 800:
        print('AlphaFold uses memory in accordance with the total number of amino acids in all chains. '
              f'As you have more than 800 amino acids in total ({total_aa}), you may run out of memory when running '
              f'AlphaFold. You can look at the VM dashboard in your user profile and select a machine with high '
              f'amounts of memory to try again, but ultimately very long sequences require more RAM than available '
              f'on any NMRbox machine. Furthermore, GPU memory may also be exhausted - if that happens, please try '
              f'rerunning on a machine with an A100 GPU which has 40GB of GPU RAM rather than the 15GB available in '
              f'the T4 machines. For machine details, please see: https://nmrbox.org/hardware#details')

    # Build the basics of the command
    command = ['singularity', 'exec', '--nv', '-B', arguments.database, '-B',
               arguments.output, '-B', arguments.FASTA_file]

    # Determine the template directory path - and add it to the singularity mounts if necessary
    if not arguments.template_mmcif_dir:
        arguments.template_mmcif_dir = os.path.join(arguments.database, 'pdb_mmcif/mmcif_files')
    else:
        command.extend(['-B', arguments.template_mmcif_dir])
    if arguments.custom_config_file:
        command.extend(['--bind', f"{arguments.custom_config_file}:/opt/alphafold/alphafold/model/config.py"])

    # Finish the singularity arguments. Beyond this line are the pass-through AlphaFold arguments.
    command.extend([arguments.singularity_container, '/opt/launcher.sh'])

    # Now add in things common to monomers and multimers
    command.extend([
        '--data_dir', arguments.database,
        '--fasta_paths', arguments.FASTA_file,
        '--output_dir', arguments.output,
        '--max_template_date', arguments.max_template_date,
        '--template_mmcif_dir', arguments.template_mmcif_dir,
        '--obsolete_pdbs_path', os.path.join(arguments.database, 'pdb_mmcif/obsolete.dat'),
        '--mgnify_database_path', os.path.join(arguments.database, 'mgnify/mgy_clusters_2022_05.fa'),
        '--uniref30_database_path', os.path.join(arguments.database, 'uniref30/UniRef30_2021_03'),
        '--uniref90_database_path', os.path.join(arguments.database, 'uniref90/uniref90.fasta'),
        '--bfd_database_path', os.path.join(arguments.database, 'bfd/bfd_metaclust_clu_complete_id30_c90_final_seq.sorted_opt'),
        "--models_to_relax", arguments.models_to_relax,
        "--use_gpu_relax" if arguments.gpu_relax else "--nouse_gpu_relax",
        "--use_precomputed_msas" if arguments.use_precomputed_msas else "--nouse_precomputed_msas",
        ])

    # Add monomer/multimer specific options
    if num_chains == 1:
        print('Found FASTA file with one sequence, treating as a monomer.')
        command.extend(['--pdb70_database_path', os.path.join(arguments.database, 'pdb70/pdb70')])
    elif num_chains > 1:
        print(f'Found FASTA file with {num_chains} sequences, treating as a multimer.')
        command.extend(['--pdb_seqres_database_path', os.path.join(arguments.database, 'pdb_seqres/pdb_seqres.txt'),
                        '--uniprot_database_path',  os.path.join(arguments.database, 'uniprot/uniprot.fasta'),
                        "--num_multimer_predictions_per_model", arguments.num_multimer_predictions_per_model,
                        '--model_preset', 'multimer'])

    print(f'Running AlphaFold, this will take a long time. All output following this line is from AlphaFold:')
    if arguments.verbose:
        print(f'Executing command: {" ".join(command)}')

    os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '4.0'
    os.environ['TF_FORCE_UNIFIED_MEMORY'] = '1'
    if not arguments.force:
        # Without this, JAX silently runs inference on the CPU if it can't initialize the GPU. Listing the platforms
        # makes it raise an error instead, and puts inference on the first one. "cpu" must stay in the list because
        # AlphaFold's relaxation code explicitly asks for JAX's CPU backend.
        os.environ['JAX_PLATFORMS'] = 'cuda,cpu'
    sys.stdout.flush()
    sys.stderr.flush()
    os.execvp('singularity', command)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", "-o", action="store", default=".", dest='output',
                        help='The path where the output data should be stored. Defaults to the current directory.')
    parser.add_argument('-v', '--verbose', dest='verbose', action='store_true', help="Be verbose.")
    parser.add_argument('--version', action='version', version='%(prog)s 2.3.2.2 (AlphaFold main c77e5d2)')
    parser.add_argument('FASTA_file', action="store", help='The FASTA file to use for the calculation.')
    parser.add_argument('-l', '--loglevel', default='WARNING', type=str.upper,
                        choices=['DEBUG', 'INFO', 'WARNING', 'WARN', 'ERROR', 'CRITICAL'],
                        help="Python logging level")

    advanced = parser.add_argument_group('advanced options')
    advanced.add_argument("--custom-config-file", action="store",
                          help='Completely replace the standard AlphaFold run configuration file with your own configuration file. '
                               'Provide a path to a configuration file to use rather than the standard one. It must be '
                               'based on alphafold/model/config.py from AlphaFold commit c77e5d2; the format has changed '
                               'since the v2.3.2 release.')
    advanced.add_argument('--gpu-relax', dest='gpu_relax', action='store_true', help=argparse.SUPPRESS)
    advanced.add_argument('--no-gpu-relax', dest='gpu_relax', action='store_false', help=argparse.SUPPRESS)
    advanced.set_defaults(gpu_relax=None)
    advanced.add_argument("-d", "--database", action="store", default=None,
                          help='The path to the AlphaFold database to use for the calculation. '
                               'Defaults to the parent directory of the Singularity container.')
    advanced.add_argument("--singularity-container", action="store",
                          default=os.path.join(os.path.dirname(os.path.realpath(__file__)), 'alphafold.sif'),
                          help=argparse.SUPPRESS)
    # NMRbox ADMIN USE ONLY. Hidden option that bypasses the requirement to run AlphaFold from HTCondor, for admins
    # testing a build or diagnosing a problem outside a job. Using it as an NMRbox user is a violation of NMRbox
    # policy, and every use is logged to syslog.
    advanced.add_argument('--admin-skip-condor-check', dest='admin_skip_condor_check', action='store_true',
                          default=False, help=argparse.SUPPRESS)
    advanced.add_argument('-f', '--force', dest='force', action='store_true', default=False,
                          help='Try to run even if no GPU is detected, or the memory is deemed insufficient. Not '
                               'recommended, as either failure or extremely long run times are expected.')

    alphafold_group = parser.add_argument_group('advanced AlphaFold pass-through options')
    alphafold_group.add_argument("--models_to_relax", action="store", default='best', choices=['best', 'all', 'none'],
                                 help='After structures are generated, relax only the best, all of them, or none of them?')
    alphafold_group.add_argument("--max_template_date", action="store", default=str(datetime.date.today()),
                                 help='If you are predicting the structure of a protein that is already in PDB'
                                      ' and you wish to avoid using it as a template, then max-template-date must be set to'
                                      ' be before the release date of the structure.')
    alphafold_group.add_argument("--template_mmcif_dir", action="store",
                                 help='Specify a template directory to use instead of the standard mmcif template directory.')
    alphafold_group.add_argument("--use_precomputed_msas", action="store_true", default=False,
                                 help='Whether to read MSAs that have been written to disk instead of running the MSA '
                                      'tools. The MSA files are looked up in the output directory, so it must stay the same between multiple '
                                      'runs that are to reuse the MSAs. WARNING: This will not check if the sequence, database or configuration have '
                                      'changed. You are recommended to specify an output directory if using this argument to avoid conflicts.')
    alphafold_group.add_argument("--num_multimer_predictions_per_model", action="store", default="5",
                                 help='How many predictions (each with a different random seed) will be generated per model. E.g. if this is 2 '
                                      'and there are 5 models then there will be 10 predictions per input. '
                                      'Note: this FLAG only applies if your input file is a multimer.')

    args = parser.parse_args()

    setup_logging(args.loglevel)

    verify_condor(skip_check=args.admin_skip_condor_check)

    # Get absolute paths
    args.singularity_container = abspath(args.singularity_container)
    if args.database is None:
        args.database = os.path.dirname(args.singularity_container)
        logger.info('--database not set; using parent of singularity container: %s', args.database)
    args.database = abspath(args.database)
    args.output = abspath(args.output)
    args.FASTA_file = abspath(args.FASTA_file)
    if args.custom_config_file:
        args.custom_config_file = abspath(args.custom_config_file)

    logger.info('Selections: database=%s singularity_container=%s output=%s',
                args.database, args.singularity_container, args.output)

    run(args)
