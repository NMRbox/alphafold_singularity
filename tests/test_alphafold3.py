"""Tests for alphafold3.py that need neither HTCondor nor the container. Run with: python3 -m unittest discover tests"""

import argparse
import importlib.util
import json
import os
import tempfile
import time
import unittest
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
