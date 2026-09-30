import argparse
import copy
import fcntl
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO/'Experiments/gb200'))
import run_timer as runner

UUID = '00112233445566778899aabbccddeeff'
SNAPSHOT = {'local': {'host': 'fixture', 'gpus': {'rc': 0,
    'stdout': '0, GPU-00112233-4455-6677-8899-aabbccddeeff, 00000000:01:00.0, 0, 0, 2000, 0, 0, 30\n'},
    'processes': {'rc': 0, 'stdout': ''}, 'ports': {}}}
STDOUT = f'''CONTROL semantics=back_to_back_globaltimer_reads_lower_bound samples=10000 warmup=1000 blocks=1 threads=1 raw_csv=fixture.csv
DEVICE logical=0 name="Fixture GPU" pci_bus_id=0000:01:00.0 cc=10.0 uuid={UUID} driver_version=13000 runtime_version=13000
CALIBRATION method=clock64_over_globaltimer_measured_loop cycles=2000000 elapsed_ns=1000000 effective_sm_mhz=2000.000000
DELTA_NS quantile=nearest_rank samples=10000 zeros=5000 backwards=0 min=0 p10=0 p50=0 p90=32 p99=32 p999=32 max=32 mean=16.000000
COMPLETE samples_written=10000
'''


def samples(path):
    with path.open('w') as stream:
        stream.write('sample,t0_ns,t1_ns,delta_ns\n')
        for i in range(10000):
            t0 = 1000000 + 64*i
            delta = 0 if i < 5000 else 32
            stream.write(f'{i},{t0},{t0+delta},{delta}\n')


class FakeProcess:
    pid = 987654321
    def __init__(self, command, stdout, stderr, env, start_new_session):
        assert start_new_session
        assert command[:4] == ['taskset', '--cpu-list', '0-31', 'timeout']
        assert env['CUDA_VISIBLE_DEVICES'] == '0'
        assert env['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID'
        samples(Path(command[command.index('--dump')+1]))
        stdout.write(STDOUT)
        stdout.flush()
        self.returncode = None
    def wait(self, timeout=None):
        self.returncode = 0
        return 0
    def poll(self):
        return self.returncode


class TimerRunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='gb200-timer-runner-fixture-')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.raw = self.root/'samples.csv'
        samples(self.raw)
        runner.STOP_REQUESTED = False

    def options(self):
        return argparse.Namespace(binary=Path(runner.DEFAULT_BINARY), out=self.root/'campaign',
            repeats=3, runtime='/tmp/dissecting-gin-gb200', nic='ibp3s0',
            peer='user@192.0.2.2', gpu=0)

    def test_zeros_are_retained_in_all_statistics(self):
        result = runner.validate_samples(self.raw, STDOUT, 0, SNAPSHOT)
        self.assertTrue(result['valid'], result)
        self.assertEqual(result['metrics_ns']['zeros'], 5000)
        self.assertEqual(result['metrics_ns']['p50'], 0)
        self.assertEqual(result['metrics_ns']['p99'], 32)

    def test_wrong_quantile_and_uuid_are_invalid(self):
        for text in (STDOUT.replace('p99=32', 'p99=33'),
                     STDOUT.replace(UUID, 'f'*32), STDOUT.replace('COMPLETE', 'INCOMPLETE')):
            self.assertFalse(runner.validate_samples(self.raw, text, 0, SNAPSHOT)['valid'])
        self.assertFalse(runner.validate_samples(self.raw, STDOUT, 124, SNAPSHOT)['valid'])

    def test_corrupt_index_and_negative_delta_are_invalid(self):
        text = self.raw.read_text()
        for mutated in (text.replace('0,1000000,1000000,0', '9,1000000,1000000,0'),
                        text.replace('0,1000000,1000000,0', '0,1000000,999999,0'),
                        text.replace('0,1000000,1000000,0', '0,1000000,1000000,1'),
                        '\n'.join(text.splitlines()[:-1])+'\n'):
            self.raw.write_text(mutated)
            self.assertFalse(runner.validate_samples(self.raw, STDOUT, 0, SNAPSHOT)['valid'])

    def test_environment_isolates_instrumentation(self):
        with mock.patch.dict(runner.os.environ, {
                'NCCL_TEST': 'bad', 'NVSHMEM_TEST': 'bad', 'UCCL_TEST': 'bad',
                'ERINYES_TEST': 'bad', 'NVCC_TEST': 'bad', 'LD_PRELOAD': 'bad',
                'LD_LIBRARY_PATH': 'bad', 'CUDA_LAUNCH_BLOCKING': '1', 'CUPTI_TEST': 'bad'}):
            env, record = runner.clean_environment()
        for key in ('NCCL_TEST', 'NVSHMEM_TEST', 'UCCL_TEST', 'ERINYES_TEST', 'NVCC_TEST',
                    'LD_PRELOAD', 'LD_LIBRARY_PATH', 'CUDA_LAUNCH_BLOCKING', 'CUPTI_TEST'):
            self.assertNotIn(key, env)
            self.assertIn(key, record['removed_variable_names'])

    def test_mock_campaign_and_existing_output_rejection(self):
        options = self.options()
        with mock.patch.object(runner.campaign, 'campaign_lock_path', return_value=self.root/'lock'), \
             mock.patch.object(runner.campaign, 'snapshot', return_value=SNAPSHOT) as snapshots, \
             mock.patch.object(runner.subprocess, 'Popen', side_effect=FakeProcess) as process:
            self.assertEqual(runner.run_campaign(options), 0)
            self.assertEqual(process.call_count, 3)
            self.assertEqual(snapshots.call_count, 6)
            self.assertTrue(all(call.args[1] is True for call in snapshots.call_args_list))
            for rep in range(1, 4):
                self.assertTrue((options.out/f'r{rep:02d}'/'samples.csv').exists())
                self.assertTrue((options.out/f'r{rep:02d}'/'result.json').exists())
            with self.assertRaises(FileExistsError):
                runner.run_campaign(options)
            self.assertEqual(process.call_count, 3)

    def test_occupied_gpu_never_launches_and_retains_evidence(self):
        occupied = copy.deepcopy(SNAPSHOT)
        occupied['local']['processes']['stdout'] = 'GPU-00112233-4455-6677-8899-aabbccddeeff, 42, other-work, 100\n'
        options = self.options()
        with mock.patch.object(runner.campaign, 'campaign_lock_path', return_value=self.root/'lock'), \
             mock.patch.object(runner.campaign, 'snapshot', return_value=occupied), \
             mock.patch.object(runner.subprocess, 'Popen') as process:
            self.assertEqual(runner.run_campaign(options), 1)
            process.assert_not_called()
            self.assertTrue((options.out/'r01'/'before.json').exists())
            self.assertTrue((options.out/'r01'/'after.json').exists())
            self.assertTrue((options.out/'r01'/'result.json').exists())
            self.assertFalse((options.out/'r02').exists())

    def test_lock_collision_creates_no_campaign(self):
        options = self.options()
        lockpath = self.root/'lock'
        with lockpath.open('a') as lock, \
             mock.patch.object(runner.campaign, 'campaign_lock_path', return_value=lockpath), \
             mock.patch.object(runner.subprocess, 'Popen') as process:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                runner.run_campaign(options)
            self.assertFalse(options.out.exists())
            process.assert_not_called()

    def test_outer_timeout_cleans_only_owned_process(self):
        child = mock.Mock(pid=987654321)
        child.wait.side_effect = subprocess.TimeoutExpired('fixture', 1)
        child.poll.return_value = 124
        with mock.patch.object(runner.subprocess, 'Popen', return_value=child), \
             mock.patch.object(runner.time, 'monotonic', side_effect=[0, 41]), \
             mock.patch.object(runner, 'stop_process_group') as cleanup:
            self.assertEqual(runner.execute(['fixture'], {}, self.root), 124)
            cleanup.assert_called_once_with(child)

    def test_group_cleanup_never_uses_parent_or_broad_signal(self):
        child = mock.Mock(pid=987654321)
        child.wait.return_value = 1
        with mock.patch.object(runner.os, 'killpg') as kill:
            runner.stop_process_group(child)
            self.assertEqual([c.args[0] for c in kill.call_args_list], [987654321, 987654321])


if __name__ == '__main__':
    unittest.main(verbosity=2)
