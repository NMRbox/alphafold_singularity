"""Tests for alphafold3.py that need neither HTCondor nor the container. Run with: python3 -m unittest discover tests"""

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import tempfile
import time
import unittest
import warnings
from unittest import mock

SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'alphafold3.py')
spec = importlib.util.spec_from_file_location('alphafold3_script', SCRIPT)
af3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(af3)

SEQUENCE = 'MRLVEIGRFG'


def af3_input(name='test', **protein):
    return {'name': name, 'modelSeeds': [1], 'dialect': 'alphafold3', 'version': 1,
            'sequences': [{'protein': {'id': ['A', 'B'], 'sequence': SEQUENCE, **protein}}]}


class InputTest(unittest.TestCase):
    def test_tokens(self):
        entry = af3_input()
        self.assertEqual(af3.estimate_tokens(entry), 20)
        entry['sequences'] += [{'ligand': {'id': ['C', 'D'], 'ccdCodes': ['MG']}},
                               {'ligand': {'id': 'E', 'smiles': 'CC(=O)[O-]'}},
                               {'dna': {'id': 'F', 'sequence': 'ACGT'}}]
        self.assertEqual(af3.estimate_tokens(entry), 20 + 2 + 4 + 4)

    def test_tokens_of_server_dialect(self):
        self.assertEqual(af3.estimate_tokens([{'name': 'x', 'sequences': [
            {'proteinChain': {'sequence': SEQUENCE, 'count': 3}}, {'ion': {'ion': 'MG', 'count': 2}}]}]), 32)

    def test_smiles(self):
        for smiles, atoms in (('CCO', 3), ('c1ccccc1Cl', 7), ('[H][H]', 0), ('[2H]OBr', 2), ('C[C@@H](N)C(=O)O', 6)):
            self.assertEqual(af3.smiles_heavy_atoms(smiles), atoms, smiles)

    def test_needs_alignment(self):
        self.assertTrue(af3.needs_alignment(af3_input()))
        self.assertTrue(af3.needs_alignment(af3_input(unpairedMsa='', pairedMsa='')))
        self.assertFalse(af3.needs_alignment(af3_input(unpairedMsa='', pairedMsa='', templates=[])))
        self.assertFalse(af3.needs_alignment(af3_input(unpairedMsaPath='x.a3m', pairedMsa='', templates=[])))

    def test_copy_input_includes_referenced_files(self):
        with tempfile.TemporaryDirectory() as source, tempfile.TemporaryDirectory() as destination:
            os.makedirs(os.path.join(source, 'msas'))
            with open(os.path.join(source, 'msas', 'a.a3m'), 'w') as fp:
                fp.write('>a\n')
            entry = af3_input(unpairedMsaPath='msas/a.a3m', pairedMsa='', templates=[])
            with open(af3.copy_input(entry, source, destination)) as fp:
                protein = json.load(fp)['sequences'][0]['protein']
            self.assertTrue(os.path.isfile(os.path.join(destination, protein['unpairedMsaPath'])))
            self.assertEqual(entry['sequences'][0]['protein']['unpairedMsaPath'], 'msas/a.a3m')
            with self.assertRaises(ValueError):
                af3.copy_input(af3_input(unpairedMsaPath='missing.a3m'), source, destination)

    def test_names(self):
        self.assertEqual(af3.safe_name('My first fold (TEST)'), 'My_first_fold_TEST')
        for name in (None, '', '..', '///'):
            with self.assertRaises(ValueError):
                af3.input_name({'name': name})

    def test_local_output_is_refused(self):
        with self.assertRaises(af3.RunError):
            af3.check_output_is_shared('/scratch/me')
        af3.check_output_is_shared('/home/me/scratch')


class ResourceTest(unittest.TestCase):
    def test_gpu_tiers(self):
        def gpu_memory(tokens):
            line = next(_ for _ in af3.inference_resources(tokens)['lines'] if _.startswith('gpus_minimum_memory'))
            return int(line.split('=')[1])
        self.assertEqual([gpu_memory(_) for _ in (100, 1024, 1025, 2048, 2049, 9000)],
                         [30000, 30000, 38000, 38000, 75000, 75000])
        self.assertEqual(af3.inference_resources(5120)['memory_gb'], 64)
        self.assertGreater(af3.inference_resources(7000)['memory_gb'], 100)

    def test_three_jobs_fit_on_an_l40s_machine(self):
        self.assertLess(3 * af3.inference_resources(2048)['memory_gb'] * 1024, 192757)

    def test_alignment_memory(self):
        self.assertEqual(af3.alignment_resources(af3_input())['memory_gb'], 32)
        self.assertEqual(af3.alignment_resources(af3_input(sequence='A' * 1500))['memory_gb'], 64)


class LibraryTest(unittest.TestCase):
    A3M = f'>query\n{SEQUENCE}\n>hit\nMRLV-IGabRFG\n'

    def setUp(self):
        self.arguments = argparse.Namespace(library_url='https://library', library_api_key='', use_msa_library=True,
                                            library_ca_certificate='', run_data_pipeline=True, run_inference=True)

    def use(self, *inputs, **library):
        library = {'find': mock.DEFAULT, 'download': mock.DEFAULT, **library}
        with mock.patch.multiple(af3.MsaLibrary, **library) as mocks:
            if 'find' in mocks:
                mocks['find'].return_value = {SEQUENCE: {'source': 'OSG-Generated', 'db_version': 'af3-dbs-2025-01'}}
            if 'download' in mocks:
                mocks['download'].return_value = self.A3M
            return af3.use_library(self.arguments, [(_, '') for _ in inputs]), mocks

    def test_hit_leaves_only_the_templates(self):
        entry = af3_input()
        used, _ = self.use(entry)
        self.assertIn('OSG-Generated', used[0])
        self.assertEqual(entry['sequences'][0]['protein']['unpairedMsa'], self.A3M)
        self.assertEqual(entry['sequences'][0]['protein']['pairedMsa'], '')
        self.assertTrue(af3.needs_alignment(entry))
        self.assertTrue(af3.only_needs_templates(entry))
        self.assertEqual(af3.alignment_resources(entry)['memory_gb'], 16)

    def test_hit_without_templates_needs_no_search(self):
        entry = af3_input(templates=[])
        self.use(entry)
        self.assertFalse(af3.needs_alignment(entry))

    def test_different_proteins_are_always_searched(self):
        entry = af3_input()
        entry['sequences'].append({'protein': {'id': 'C', 'sequence': 'GGGG'}})
        used, mocks = self.use(entry)
        self.assertEqual(used, {})
        mocks['find'].assert_not_called()

    def test_own_alignments_and_options_are_respected(self):
        self.assertEqual(self.use(af3_input(unpairedMsa='', pairedMsa=''))[0], {})
        for option, value in (('use_msa_library', False), ('library_url', ''), ('run_inference', False)):
            with mock.patch.object(self.arguments, option, value):
                self.assertEqual(self.use(af3_input())[0], {}, option)

    def test_problems_fall_back_to_the_search(self):
        for error in (OSError('down'), ValueError('bad checksum'), KeyError('results')):
            entry = af3_input()
            self.assertEqual(self.use(entry, download=mock.Mock(side_effect=error))[0], {})
            self.assertFalse(af3.only_needs_templates(entry))

    def test_download_is_checked(self):
        hit = {'osdf_uri': 'osdf:///x/a.a3m', 'a3m_sha256': hashlib.sha256(self.A3M.encode()).hexdigest()}
        with mock.patch.object(af3, 'read_from_osdf', return_value=self.A3M.encode()):
            self.assertEqual(af3.MsaLibrary.download(hit, SEQUENCE), self.A3M)
            with self.assertRaises(ValueError):
                af3.MsaLibrary.download(hit, 'OTHER')
            with self.assertRaises(ValueError):
                af3.MsaLibrary.download(dict(hit, a3m_sha256='0' * 64), SEQUENCE)

    def test_servers_that_fail_are_skipped(self):
        redirect = af3.urllib.error.HTTPError('', 307, '', {'Link': '<https://a/x>; pri=1, <https://b/x>; pri=2'}, None)
        response = mock.MagicMock()
        response.__enter__.return_value.read.return_value = b'data'
        with mock.patch.object(af3.urllib.request.OpenerDirector, 'open', side_effect=redirect), \
                mock.patch.object(af3.urllib.request, 'urlopen', side_effect=[OSError('certificate'), response]) as get:
            self.assertEqual(af3.read_from_osdf('/x'), b'data')
        self.assertEqual([_.args[0] for _ in get.call_args_list], ['https://a/x', 'https://b/x'])

    def test_a3m_format(self):
        for a3m in ('', SEQUENCE, f'>q\n{SEQUENCE}\n>h\nMRL\n', f'>q\n{SEQUENCE}\n>h\n'):
            with self.assertRaises(ValueError):
                af3.check_a3m(a3m, SEQUENCE)

    def test_key_is_not_shown_in_errors(self):
        self.arguments.library_api_key = 'secret\nkey'
        with mock.patch('builtins.print') as output:
            self.assertEqual(af3.use_library(self.arguments, [(af3_input(), '')]), {})
        self.assertNotIn('secret', str(output.call_args))

    def test_https_is_required(self):
        with self.assertRaises(ValueError):
            af3.MsaLibrary('http://library')


class SubmissionTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=os.path.dirname(SCRIPT))
        self.addCleanup(directory.cleanup)
        self.home = directory.name
        for name, value in (('JOBS_DIR', os.path.join(self.home, 'jobs')), ('STATE_DIR', self.home),
                            ('JAX_CACHE_DIR', os.path.join(self.home, 'jax'))):
            patcher = mock.patch.object(af3, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.arguments = argparse.Namespace(
            **{option: None for option in af3.JOB_OPTIONS}, input='/in/test.json',
            output=os.path.join(self.home, 'results'), run_data_pipeline=True, run_inference=True)

    def create(self, entry=None):
        run = af3.create_run(self.arguments, entry or af3_input(), '/in/test.json')
        run.job['cluster'] = 7
        return run

    def read(self, run, name):
        with open(run.path(name)) as fp:
            return fp.read()

    def status_file(self, run):
        with open(os.path.join(run.job['results'], 'STATUS')) as fp:
            return fp.read()

    def test_two_jobs(self):
        run = self.create()
        self.assertIn('PARENT alignment CHILD inference', self.read(run, 'alphafold3.dag'))
        self.assertNotIn('request_gpus', self.read(run, 'alignment.sub'))
        self.assertIn('request_gpus = 1', self.read(run, 'inference.sub'))
        self.assertNotIn('aarch64', self.read(run, 'inference.sub'))
        self.assertIn('WAITING', self.status_file(run))

    def test_alignment_is_skipped_when_provided(self):
        run = self.create(af3_input(unpairedMsa='', pairedMsa='', templates=[]))
        self.assertEqual(run.job['stages'], ['inference'])
        self.assertNotIn('PARENT', self.read(run, 'alphafold3.dag'))

    def test_template_search_after_a_library_hit(self):
        entry = af3_input(unpairedMsa='', pairedMsa='')
        run = af3.create_run(self.arguments, entry, '/in/test.json', 'from the library')
        self.assertIn('1. Template search:', self.status_file(run))
        self.assertIn('The sequence alignment is from the library.', self.status_file(run))
        self.assertNotIn('api_key', self.read(run, 'job.json'))

    def prepare(self):
        directory = os.path.join(self.home, 'mine')
        return af3.create_run(self.arguments, af3_input(), '/in/test.json', directory=directory)

    def submit_prepared(self, directory, error=None):
        def submit_run(run):
            if error:
                raise error
            run.job['cluster'] = 7
            run.save_job()

        library = mock.Mock(HTCondorException=KeyError)
        with mock.patch.object(af3, 'import_htcondor', return_value=library), mock.patch('builtins.print'), \
                mock.patch.object(af3, 'submit_run', submit_run):
            af3.submit_prepared(directory)
        return af3.Run.load(directory)

    def test_prepared_files_are_submitted_later(self):
        run = self.prepare()
        self.assertEqual(run.directory, os.path.join(self.home, 'mine'))
        self.assertFalse(os.path.exists(af3.JOBS_DIR))
        self.assertIn('NOT SUBMITTED', self.status_file(run))
        self.assertIn(f'alphafold3 --submit {run.directory}', self.status_file(run))
        submitted = self.submit_prepared(run.directory)
        self.assertIn('waiting for a machine with what alignment.sub asks for', self.status_file(submitted))
        link, = os.listdir(af3.JOBS_DIR)
        self.assertEqual(af3.Run.load(os.path.join(af3.JOBS_DIR, link)).job['submitted'], submitted.job['submitted'])
        with self.assertRaisesRegex(af3.RunError, 'already submitted'):
            self.submit_prepared(run.directory)

    def test_directory_can_be_reused_after_emptying_it(self):
        for _ in range(2):
            run = self.prepare()
            self.submit_prepared(run.directory)
            self.assertEqual(len(os.listdir(af3.JOBS_DIR)), 1)
            shutil.rmtree(run.directory)

    def test_prepared_files_can_be_corrected(self):
        run = self.prepare()
        with self.assertRaisesRegex(af3.RunError, 'bad syntax'):
            self.submit_prepared(run.directory, error=RuntimeError('bad syntax'))
        self.assertEqual(os.listdir(af3.JOBS_DIR), [])
        self.assertIn('NOT SUBMITTED', self.status_file(run))
        self.submit_prepared(run.directory)

    def test_mistake_in_a_submit_file_is_explained(self):
        run = self.prepare()
        self.assertEqual(af3.finish(run, 2), 1)
        self.assertIn('If you changed alignment.sub, please check it for mistakes', self.status_file(run))

    def test_prepared_files_do_not_work_elsewhere(self):
        run = self.prepare()
        moved = os.path.join(self.home, 'moved')
        os.rename(run.directory, moved)
        with self.assertRaisesRegex(af3.RunError, 'only work in the directory'):
            self.submit_prepared(moved)
        with self.assertRaises(af3.RunError):
            self.submit_prepared(self.home)

    def test_directory_for_submit_files(self):
        af3.check_submit_files_directory(os.path.join(self.home, 'new'))
        self.create()
        for directory in (self.home, SCRIPT, self.home + '/with space', '/tmp/new'):
            with self.assertRaises(af3.RunError):
                af3.check_submit_files_directory(directory)

    def test_only_the_runtime_warning_is_hidden(self):
        known = 'Submit succeeded with warning: SCHEDD:0:QMGMT:0:As of Mar 26th, maximum runtime is set to 2 days'
        for message, shown in ((known, 0), (known + '\nSomething else', 1), ('Something else', 1)):
            library = mock.Mock()
            library.Schedd().submit.side_effect = lambda _: warnings.warn(message) or mock.Mock(cluster=lambda: 7)
            with mock.patch.object(af3, 'import_htcondor', return_value=library), \
                    warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                af3.submit_run(self.create())
            self.assertEqual([str(_.message) for _ in caught if _.category is UserWarning], [message] * shown)

    def test_arm_only_with_its_container_and_for_inference(self):
        self.arguments.singularity_container_arm = SCRIPT
        run = self.create()
        self.assertIn('aarch64', self.read(run, 'inference.sub'))
        self.assertNotIn('aarch64', self.read(run, 'alignment.sub'))

    def test_existing_results_are_kept(self):
        first, second = self.create(), self.create()
        self.assertNotEqual(first.job['results'], second.job['results'])
        self.assertNotEqual(first.directory, second.directory)

    def test_outcomes(self):
        run = self.create()
        run.update('alignment', {'state': 'done', 'host': 'a', 'started': 0, 'ended': 600})
        self.assertIn('done, took 10 min on a', self.status_file(run))
        self.assertIn('waiting for a machine with a free GPU', self.status_file(run))
        run.update('inference', {'state': 'failed', 'host': 'b', 'error': 'It broke.'})
        self.assertEqual(af3.finish(run, 2), 1)
        self.assertIn('FAILED', self.status_file(run))
        self.assertIn('It broke.', self.status_file(run))
        run.update('inference', {'state': 'done', 'started': 0, 'ended': 60})
        self.assertEqual(af3.finish(run, 0), 0)
        self.assertIn('DONE', self.status_file(run))

    def test_run_missing_from_the_queue(self):
        run = self.create()
        self.assertIn('WAITING', af3.refresh(run, None))
        run.job['submitted'] = time.time() - 600
        self.assertIn('FAILED', af3.refresh(run, None))

    def test_held_and_idle_jobs(self):
        run = self.create()
        entry = {'dag': {'JobStatus': af3.RUNNING}, 'stages': {'alignment': {
            'ClusterId': 8, 'JobStatus': af3.HELD, 'HoldReasonCode': 34, 'HoldReason': 'Too much memory', 'NumHolds': 1}}}
        self.assertIn('will be tried again: Too much memory', af3.refresh(run, entry))
        entry['stages']['alignment'].update(JobStatus=af3.IDLE, EnteredCurrentStatus=time.time() - 3600)
        self.assertIn('in the queue for 1 h 0 min', af3.refresh(run, entry))


if __name__ == '__main__':
    unittest.main()
