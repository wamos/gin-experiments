"""Resume lifecycle tests use temporary files and mocked launches/SSH only."""
import copy
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run


class TestResume(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.runtime = self.root/'runtime'
        (self.runtime/'bin').mkdir(parents=True)
        (self.runtime/'bin/probe').write_bytes(b'retained CPU fixture, never executed')
        self.rows = [{'relative':'bin/probe', 'sha256':hashlib.sha256((self.runtime/'bin/probe').read_bytes()).hexdigest()}]
        (self.runtime/'stage-manifest.json').write_text(json.dumps(self.rows))
        self.cells = [dict(name='fixture', family='mproxy', mode='issue', binary='probe',
                           args=[], env={}, local=True, iters=10, warmup=1)]
        self.options = dict(suite='fifo', repeats=1, seed=7, peer='user@peer', interface='bond1',
                            nic='ibp3s0', gpu=0, cpu_base=8, cpu_mask='0-31',runtime=str(self.runtime),
                            timeout=300, keep_going=True, resume=True, out=self.root/'campaign')
        self.sources = {'Experiments/gb200/'+name:(run.HERE/name).read_bytes() for name in ('run.py','parse.py')}
        self.contract = run.measurement_contract(self.sources['Experiments/gb200/run.py'],self.sources['Experiments/gb200/parse.py'])
        self.previous = dict(cells=self.cells, repeats=1, options=self.options, stage_manifest=self.rows,
                             measurement_contract=self.contract)
    def tearDown(self):
        self.temp.cleanup()
    def test_timeout_and_stop_policy_change_only(self):
        current=copy.deepcopy(self.previous)
        current['options'].update(timeout=900,keep_going=False,resume=True)
        run.validate_resume(self.previous,current)
    def test_ras_explicit_zero_one_and_unset_environment(self):
        # Older Namespace callers omit this optional field entirely.
        self.assertNotIn('NCCL_RAS_ENABLE',run.environment(SimpleNamespace(**self.options),self.cells[0]))
        for value in (None,0,1):
            with self.subTest(value=value):
                options=SimpleNamespace(**dict(self.options,nccl_ras_enable=value))
                env=run.environment(options,self.cells[0])
                if value is None:self.assertNotIn('NCCL_RAS_ENABLE',env)
                else:self.assertEqual(env['NCCL_RAS_ENABLE'],str(value))
    def test_ras_resume_setting_cannot_change(self):
        # Missing legacy option and explicit None both leave the variable unset.
        current=copy.deepcopy(self.previous);current['options']['nccl_ras_enable']=None
        run.validate_resume(self.previous,current)
        for before,after in ((None,0),(0,1),(0,None)):
            with self.subTest(before=before,after=after):
                previous=copy.deepcopy(self.previous);previous['options']['nccl_ras_enable']=before
                current=copy.deepcopy(previous);current['options']['nccl_ras_enable']=after
                with self.assertRaisesRegex(ValueError,'nccl_ras_enable'):
                    run.validate_resume(previous,current)
        current=copy.deepcopy(self.previous);current['options']['nccl_ras_enable']=0
        run.validate_resume(current,copy.deepcopy(current))
    def test_matrix_change_rejected(self):
        current=copy.deepcopy(self.previous);current['cells'][0]['iters']+=1
        with self.assertRaisesRegex(ValueError,'measurement matrix'):
            run.validate_resume(self.previous,current)
    def test_manifest_artifact_change_rejected(self):
        current=copy.deepcopy(self.previous);current['stage_manifest'][0]['sha256']='f'*64
        with self.assertRaisesRegex(ValueError,'identical staged'):
            run.validate_resume(self.previous,current)
    def test_actual_local_artifact_change_rejected(self):
        (self.runtime/'bin/probe').write_bytes(b'changed after manifest generation')
        with self.assertRaisesRegex(ValueError,'Local staged artifact'):
            run.verify_staged_artifacts(SimpleNamespace(**self.options),self.rows,True)
    def test_actual_peer_artifact_change_rejected(self):
        with patch.object(run,'checked',return_value=json.dumps({'bin/probe':'f'*64})):
            with self.assertRaisesRegex(ValueError,'Peer staged artifact'):
                run.verify_staged_artifacts(SimpleNamespace(**self.options),self.rows,False)
    def test_measurement_code_change_rejected(self):
        current=copy.deepcopy(self.previous);current['measurement_contract']['environment']='f'*64
        with self.assertRaisesRegex(ValueError,'measurement or validation code'):
            run.validate_resume(self.previous,current)
    def test_held_lock_preserves_stop_and_all_evidence(self):
        campaign=self.options['out'];campaign.mkdir()
        for name in ('STOP','status.json','manifest.json'):(campaign/name).write_text('retained '+name)
        before={p.name:p.read_bytes() for p in campaign.iterdir()}
        lock_path=self.root/'lock'
        with lock_path.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with patch.object(run,'campaign_lock_path',return_value=lock_path),patch.object(run,'harness_snapshot') as snapshot:
                with self.assertRaises(BlockingIOError):run.run_campaign(SimpleNamespace(**self.options),self.cells)
                snapshot.assert_not_called()
        self.assertEqual(before,{p.name:p.read_bytes() for p in campaign.iterdir()})
    def test_archive_matches_frozen_bytes_and_legacy_guard(self):
        campaign=self.options['out'];campaign.mkdir()
        run.write_harness_archive(campaign/'harness-source.tar.gz',self.sources)
        previous=copy.deepcopy(self.previous);previous.pop('measurement_contract')
        previous['harness_hashes']={Path(n).name:hashlib.sha256(data).hexdigest() for n,data in self.sources.items()}
        self.assertEqual(run.archived_measurement_contract(campaign,previous),self.contract)
        with tarfile.open(campaign/'harness-source.tar.gz') as archive:
            for name,data in self.sources.items():self.assertEqual(archive.extractfile(name).read(),data)
        previous['harness_hashes']['run.py']='f'*64
        with self.assertRaisesRegex(ValueError,'source archive hash mismatch'):
            run.archived_measurement_contract(campaign,previous)
    def test_resume_keeps_completed_cells_and_prior_status(self):
        campaign=self.options['out'];campaign.mkdir()
        previous=copy.deepcopy(self.previous)
        (campaign/'manifest.json').write_text(json.dumps(previous,default=str))
        original_manifest=(campaign/'manifest.json').read_bytes()
        (campaign/'STOP').write_text('user requested stop')
        (campaign/'status.json').write_text('{"complete":false}')
        completed=campaign/'r01-fixture';completed.mkdir()
        (completed/'result.json').write_text('{"valid":true}')
        options=SimpleNamespace(**dict(self.options,timeout=900))
        with patch.object(run,'campaign_lock_path',return_value=self.root/'lock'), \
             patch.object(run,'harness_snapshot',return_value=self.sources), \
             patch.object(run,'checked',return_value='fixture git output'), \
             patch.object(run,'run_cell') as launch:
            run.run_campaign(options,self.cells)
            launch.assert_not_called()
        self.assertEqual((campaign/'manifest.json').read_bytes(),original_manifest)
        self.assertEqual((completed/'result.json').read_text(),'{"valid":true}')
        self.assertEqual(len(list(campaign.glob('STOP-resume-*'))),1)
        self.assertEqual(len(list(campaign.glob('status.json-resume-*'))),1)
        self.assertEqual(json.loads((campaign/'status.json').read_text()),{'complete':True,'completed_cells':1})
        new_manifest=json.loads(next(campaign.glob('manifest-resume-*.json')).read_text())
        self.assertEqual(new_manifest['options']['timeout'],900)
        self.assertEqual(new_manifest['verified_staged_hashes']['local'],{'bin/probe':self.rows[0]['sha256']})


if __name__=='__main__':unittest.main()
