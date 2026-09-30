#!/usr/bin/env python3
"""Run the standalone globaltimer control under the shared GPU-0 campaign lock.

Example: python3 Experiments/gb200/run_timer.py --out /tmp/timer-fresh --repeats 3
This runner launches GPU work. Unit/fixture tests must mock snapshot and Popen.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import subprocess
import sys
import time

import run as campaign

HERE = Path(__file__).resolve().parent
# Build output per timer-control.md; a copy of timer_control.cu beside it is hashed.
DEFAULT_BINARY = str(HERE.parents[1]/'build/gb200/timer_control/timer_control')
SAMPLES = 10000
WARMUP = 1000
STOP_REQUESTED = False


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str, allow_nan=False) + '\n')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean_environment():
    prefixes = ('NCCL_', 'NVSHMEM_', 'ERINYES_', 'NVCC_', 'UCCL_',
                'CUDA_', 'CUPTI_', 'NSYS_', 'NCU_')
    removed = ('LD_PRELOAD', 'LD_AUDIT', 'LD_LIBRARY_PATH')
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(prefixes) and k not in removed}
    env.update(CUDA_VISIBLE_DEVICES='0', CUDA_DEVICE_ORDER='PCI_BUS_ID')
    # Record the execution controls, not arbitrary inherited secrets/tokens.
    record = {
        'overrides': {k: env[k] for k in ('CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER')},
        'removed_variable_names': sorted(k for k in os.environ
                                         if k.startswith(prefixes) or k in removed),
        'inherited_variable_names': sorted(k for k in env if k not in (
            'CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER')),
        'inherited_runtime_values': {k: env[k] for k in (
            'PATH', 'LANG', 'LC_ALL', 'TMPDIR', 'CUDA_MODULE_LOADING',
            'CUDA_LAUNCH_BLOCKING', 'CUDA_FORCE_PTX_JIT', 'CUDA_DISABLE_PTX_JIT') if k in env},
        'cpu_mask': '0-31', 'timeout_seconds': 30,
    }
    return env, record


def normalized_uuid(value):
    value = value.strip().lower().removeprefix('gpu-').replace('-', '')
    if not re.fullmatch('[0-9a-f]{32}', value):
        raise ValueError('malformed GPU UUID: ' + value)
    return value


def snapshot_uuid(before):
    rows = list(csv.reader(before['local']['gpus']['stdout'].splitlines(), skipinitialspace=True))
    selected = [row for row in rows if int(row[0]) == 0]
    if len(selected) != 1:
        raise ValueError('expected one GPU 0 in local snapshot')
    return normalized_uuid(selected[0][1])


def printed_fields(stdout, label, errors):
    lines = [line for line in stdout.splitlines() if line.startswith(label + ' ')]
    if len(lines) != 1:
        errors.append(f'{label}:expected_one_line:got_{len(lines)}')
        return {}
    try:
        pairs = [part.split('=', 1) for part in shlex.split(lines[0])[1:]]
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError('duplicate field')
        return result
    except ValueError as error:
        errors.append(f'{label}:malformed:{error}')
        return {}


def validate_samples(path, stdout, rc, before):
    errors = []
    if rc != 0:
        errors.append(f'nonzero_exit:{rc}')
    complete = [line for line in stdout.splitlines() if line.startswith('COMPLETE')]
    if complete != [f'COMPLETE samples_written={SAMPLES}']:
        errors.append('missing_or_invalid_completion_line')
    device = printed_fields(stdout, 'DEVICE', errors)
    printed = printed_fields(stdout, 'DELTA_NS', errors)
    control = printed_fields(stdout, 'CONTROL', errors)
    calibration = printed_fields(stdout, 'CALIBRATION', errors)
    try:
        expected_uuid = snapshot_uuid(before)
        if normalized_uuid(device['uuid']) != expected_uuid or device['logical'] != '0':
            errors.append('runtime_device_does_not_match_snapshot_gpu0')
    except (KeyError, ValueError, IndexError) as error:
        errors.append(f'device_identity_unverified:{error}')
        expected_uuid = None
    if any(control.get(k) != v for k, v in {
        'semantics': 'back_to_back_globaltimer_reads_lower_bound', 'samples': str(SAMPLES),
        'warmup': str(WARMUP), 'blocks': '1', 'threads': '1',
    }.items()):
        errors.append('unexpected_control_shape')
    try:
        cycles, duration = int(calibration['cycles']), int(calibration['elapsed_ns'])
        mhz = float(calibration['effective_sm_mhz'])
        if (calibration.get('method') != 'clock64_over_globaltimer_measured_loop'
                or cycles <= 0 or duration <= 0 or not math.isfinite(mhz) or mhz <= 0
                or not math.isclose(mhz, 1000 * cycles / duration, rel_tol=1e-9, abs_tol=0.000001)):
            raise ValueError('invalid frequency or calibration interval')
    except (KeyError, ValueError, ZeroDivisionError) as error:
        errors.append(f'calibration_invalid:{error}')

    deltas, row_errors, row_count = [], [], 0
    try:
        with path.open(newline='') as stream:
            reader = csv.reader(stream)
            if next(reader, None) != ['sample', 't0_ns', 't1_ns', 'delta_ns']:
                errors.append('raw_header_mismatch')
            for expected_index, row in enumerate(reader):
                row_count += 1
                try:
                    if len(row) != 4 or not all(re.fullmatch(r'\d+', v) for v in row):
                        raise ValueError('four unsigned integers required')
                    index, t0, t1, delta = map(int, row)
                    if index != expected_index:
                        raise ValueError('sample index is not consecutive')
                    if max(t0, t1, delta) >= 2**64 or t1 < t0 or delta != t1 - t0:
                        raise ValueError('timestamp or delta mismatch')
                    deltas.append(delta)  # Zero is a valid observed interval.
                except ValueError as error:
                    row_errors.append({'csv_line': expected_index + 2, 'reason': str(error)})
        if row_count != SAMPLES:
            errors.append(f'raw_count:{row_count}:expected:{SAMPLES}')
    except (OSError, csv.Error) as error:
        errors.append(f'raw_samples_unreadable:{error}')
    if row_errors:
        errors.append(f'invalid_raw_rows:{len(row_errors)}')
    metrics = None
    if not row_errors and len(deltas) == SAMPLES:
        ordered = sorted(deltas)
        metrics = {'samples': len(deltas), 'zeros': deltas.count(0),
                   'min': ordered[0], 'max': ordered[-1], 'mean': sum(deltas) / len(deltas)}
        for key, numerator, denominator in (
                ('p10', 1, 10), ('p50', 1, 2), ('p90', 9, 10), ('p99', 99, 100), ('p999', 999, 1000)):
            metrics[key] = ordered[(numerator * len(deltas) + denominator - 1) // denominator - 1]
        for key in ('samples', 'zeros', 'min', 'max', 'p10', 'p50', 'p90', 'p99', 'p999'):
            if printed.get(key) != str(metrics[key]):
                errors.append(f'printed_{key}_does_not_match_raw')
        if printed.get('backwards') != '0' or printed.get('quantile') != 'nearest_rank':
            errors.append('printed_sample_contract_mismatch')
    return {'valid': not errors, 'errors': errors, 'metrics_ns': metrics,
            'raw_row_count': row_count, 'invalid_raw_rows': row_errors,
            'expected_gpu_uuid': expected_uuid, 'device': device, 'calibration': calibration,
            'printed_statistics': printed}


def stop_process_group(process):
    # Popen creates a fresh session. Signal only the group owned by this job.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass
        if sig == signal.SIGTERM:
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
    process.wait(timeout=5)


def execute(command, env, directory):
    process = None
    try:
        with (directory/'stdout.log').open('x') as stdout, (directory/'stderr.log').open('x') as stderr:
            process = subprocess.Popen(command, stdout=stdout, stderr=stderr,
                                       env=env, start_new_session=True)
            deadline = time.monotonic() + 40  # Outer bound if the timeout wrapper fails.
            while True:
                if STOP_REQUESTED:
                    raise InterruptedError('campaign stop requested')
                try:
                    rc = process.wait(timeout=1)
                    if rc != 0:
                        stop_process_group(process)
                    return rc
                except subprocess.TimeoutExpired:
                    if time.monotonic() >= deadline:
                        stop_process_group(process)
                        return 124
    finally:
        if process is not None and process.poll() is None:
            stop_process_group(process)


def run_repetition(options, rep, out, expected_binary_sha, env):
    directory = out / f'r{rep:02d}'
    directory.mkdir()
    command = ['taskset', '--cpu-list', '0-31', 'timeout', '--signal=TERM',
               '--kill-after=5s', '30s', str(options.binary), '--iters', str(SAMPLES),
               '--warmup', str(WARMUP), '--device', '0', '--dump', str(directory/'samples.csv')]
    write_json(directory/'command.json', {'argv': command, 'started_ns': time.time_ns(),
                                         'binary_sha256': expected_binary_sha})
    (directory/'command.txt').write_text(shlex.join(command) + '\n')
    result = {'rep': rep, 'valid': False, 'errors': [], 'launched': False, 'rc': None}
    before = None
    stop_campaign = False
    try:
        before = campaign.snapshot(options, True)
        write_json(directory/'before.json', before)
        campaign.occupancy(before, 0)
        if STOP_REQUESTED:
            raise InterruptedError('campaign stop requested')
        if sha256(options.binary) != expected_binary_sha:
            raise RuntimeError('binary changed during campaign')
        result['launched'] = True
        result['rc'] = execute(command, env, directory)
        result.update(validate_samples(directory/'samples.csv',
                                       (directory/'stdout.log').read_text(errors='replace'), result['rc'], before))
    except Exception as error:
        result['errors'].append(f'{type(error).__name__}:{error}')
        stop_campaign = True
    finally:
        try:
            after = campaign.snapshot(options, True)
            write_json(directory/'after.json', after)
            campaign.occupancy(after, 0)
            if before is not None and snapshot_uuid(after) != snapshot_uuid(before):
                raise RuntimeError('GPU identity changed between snapshots')
        except Exception as error:
            result['errors'].append(f'after_snapshot:{type(error).__name__}:{error}')
            stop_campaign = True
        result['valid'] = bool(result.get('valid')) and not result['errors']
        result['finished_ns'] = time.time_ns()
        result['artifact_sha256'] = {p.name: sha256(p) for p in sorted(directory.iterdir()) if p.is_file()}
        write_json(directory/'result.json', result)
    if result['rc'] not in (0, None):
        stop_campaign = True
    if any('device_identity_unverified' in error or 'runtime_device_does_not_match' in error
           for error in result['errors']):
        stop_campaign = True
    return result, stop_campaign


def run_campaign(options):
    options.binary = options.binary.resolve(strict=True)
    options.out = options.out.resolve()
    with campaign.campaign_lock_path(0).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # mkdir is deliberately exclusive; never resume or overwrite evidence.
        options.out.mkdir(parents=True, exist_ok=False)
        out = options.out
        env, env_record = clean_environment()
        write_json(out/'environment.json', env_record)
        binary_hash = sha256(options.binary)
        source = options.binary.parent/'timer_control.cu'
        source_relation = 'adjacent_build_source'
        if not source.is_file():
            source = HERE/'timer_control.cu'
            source_relation = 'repository_source_only_build_correspondence_unverified'
        sources = {'timer_control.cu': source,
                   'run_timer.py': Path(__file__).resolve(),
                   'run.py': Path(campaign.__file__).resolve(),
                   'snapshot.py': Path(options.runtime)/'snapshot.py'}
        (out/'source').mkdir()
        source_hashes = {}
        for name, path in sources.items():
            content = path.read_bytes()
            (out/'source'/name).write_bytes(content)
            source_hashes[name] = hashlib.sha256(content).hexdigest()
        write_json(out/'manifest.json', {
            'argv': sys.argv, 'host': socket.gethostname(), 'options': vars(options),
            'binary_sha256': binary_hash, 'source_sha256': source_hashes,
            'benchmark_source_origin': str(source), 'source_relation': source_relation,
            'lock': str(campaign.campaign_lock_path(0)), 'local_only': True,
            'semantics': 'back_to_back_globaltimer_reads_lower_bound',
            'started_ns': time.time_ns(),
        })
        results = []
        for rep in range(1, options.repeats + 1):
            if STOP_REQUESTED:
                break
            result, stop = run_repetition(options, rep, out, binary_hash, env)
            results.append(result)
            print(f'r{rep:02d}: valid={result["valid"]} errors={result["errors"]}', flush=True)
            if stop:
                break
        status = {'complete': len(results) == options.repeats and not STOP_REQUESTED,
                  'valid': len(results) == options.repeats and all(r['valid'] for r in results),
                  'requested_repeats': options.repeats, 'recorded_repeats': len(results),
                  'valid_repeats': sum(r['valid'] for r in results),
                  'stop_requested': STOP_REQUESTED, 'finished_ns': time.time_ns()}
        write_json(out/'status.json', status)
        return 0 if status['complete'] and status['valid'] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=Path(DEFAULT_BINARY))
    parser.add_argument('--out', type=Path, required=True, help='fresh output directory; must not exist')
    parser.add_argument('--repeats', type=int, default=3)
    options = parser.parse_args()
    if options.repeats < 1:
        parser.error('--repeats must be positive')
    options.runtime = '/tmp/dissecting-gin-gb200'
    options.nic = 'ibp3s0'
    options.peer = 'user@192.0.2.2'
    options.gpu = 0
    def request_stop(signum, frame):
        global STOP_REQUESTED
        STOP_REQUESTED = True
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    try:
        return run_campaign(options)
    except Exception as error:
        print(f'run_timer: {type(error).__name__}: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
