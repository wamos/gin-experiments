import collections
import csv
import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import statistics
import uuid

ROOT = Path('/home/user/dissecting_gin_dev/Dissecting-IBGDA-Experiments')
CAMPAIGN = ROOT/'results/gb200/20260913-timer'
OUTPUT = Path('/tmp/gb200-timer-independent-review')
OUTPUT.mkdir(exist_ok=True)
inputs = {}

def read(path):
    content = path.read_bytes()
    inputs[str(path)] = hashlib.sha256(content).hexdigest()
    return content.decode()

def data(path):
    return json.loads(read(path))

def need(condition, detail):
    if not condition:
        raise ValueError(detail)

def digest(path):
    value = hashlib.sha256(path.read_bytes()).hexdigest()
    inputs[str(path)] = value
    return value

def fields(stdout, prefix):
    rows = [line for line in stdout.splitlines() if line.startswith(prefix+' ')]
    need(len(rows) == 1, 'One '+prefix+' row required')
    pairs = [word.split('=',1) for word in shlex.split(rows[0])[1:]]
    values = dict(pairs)
    need(len(values) == len(pairs), 'Duplicate '+prefix+' field')
    return values

def normalized_uuid(value):
    return uuid.UUID(value.removeprefix('GPU-')).hex

def bdf(value):
    match = re.fullmatch(r'([0-9a-fA-F]+):([0-9a-fA-F]+):([0-9a-fA-F]+)\.([0-7])', value)
    need(match is not None, 'Malformed PCI address')
    return tuple(int(v,16) for v in match.groups())

manifest = data(CAMPAIGN/'manifest.json')
status = data(CAMPAIGN/'status.json')
env = data(CAMPAIGN/'environment.json')
need(status['complete'] is True and status['valid'] is True and status['valid_repeats'] == 3
     and status['recorded_repeats'] == 3 and status['requested_repeats'] == 3
     and not status['stop_requested'], 'Campaign status is not complete/valid3')
need(manifest['local_only'] is True and manifest['options']['gpu'] == 0
     and manifest['options']['repeats'] == 3, 'Unexpected topology/repeats')
need(manifest['semantics'] == 'back_to_back_globaltimer_reads_lower_bound', 'Wrong control semantics')
need(manifest['lock'] == '/tmp/dissecting-gin-gb200-gpu0.lock', 'Unexpected lock')
need(env['cpu_mask'] == '0-31' and env['timeout_seconds'] == 30
     and env['overrides'] == {'CUDA_VISIBLE_DEVICES':'0','CUDA_DEVICE_ORDER':'PCI_BUS_ID'},
     'Unexpected execution settings')
for name, expected in manifest['source_sha256'].items():
    need(digest(CAMPAIGN/'source'/name) == expected, 'Archived source hash mismatch: '+name)
binary = Path(manifest['options']['binary'])
need(digest(binary) == manifest['binary_sha256'], 'Retained binary hash mismatch')
need(digest(Path(manifest['benchmark_source_origin'])) == manifest['source_sha256']['timer_control.cu'],
     'Compiled adjacent source mismatch')
need(manifest['source_relation'] == 'adjacent_build_source', 'Build/source relation changed')
build = binary.parent
for line in read(build/'artifacts.sha256').splitlines():
    expected, relative = line.split('  ',1)
    need(digest(build/relative) == expected, 'Build artifact hash mismatch: '+relative)
sass = read(build/'timer_control.sass')
need('/*0130*/                   CS2R R2, SR_GLOBALTIMERLO' in sass
     and '/*0140*/                   CS2R R8, SR_GLOBALTIMERLO' in sass
     and '/*01b0*/                   BRA.U UP0, 0x110' in sass,
     'Expected inspected read loop missing')

summaries, snapshots = [], []
for rep in range(1,4):
    directory = CAMPAIGN/f'r{rep:02d}'
    result = data(directory/'result.json')
    command = data(directory/'command.json')
    need(result['valid'] is True and result['rc'] == 0 and result['launched'] is True
         and not result['errors'] and not result['invalid_raw_rows'], 'Invalid original repetition')
    need(command['binary_sha256'] == manifest['binary_sha256'], 'Command binary hash mismatch')
    expected_command = ['taskset','--cpu-list','0-31','timeout','--signal=TERM','--kill-after=5s','30s',
        str(binary),'--iters','10000','--warmup','1000','--device','0','--dump',str(directory/'samples.csv')]
    need(command['argv'] == expected_command, 'Command shape mismatch')
    need(shlex.split(read(directory/'command.txt')) == expected_command, 'Text command mismatch')
    for name, expected in result['artifact_sha256'].items():
        need(digest(directory/name) == expected, 'Raw artifact hash mismatch: '+name)
    stdout = read(directory/'stdout.log')
    need(read(directory/'stderr.log') == '', 'Nonempty stderr')
    need([line for line in stdout.splitlines() if line.startswith('COMPLETE')] ==
         ['COMPLETE samples_written=10000'], 'Missing completion marker')
    device, cal = fields(stdout,'DEVICE'), fields(stdout,'CALIBRATION')
    printed, control = fields(stdout,'DELTA_NS'), fields(stdout,'CONTROL')
    need(control == {'semantics':'back_to_back_globaltimer_reads_lower_bound','samples':'10000',
        'warmup':'1000','blocks':'1','threads':'1','raw_csv':str(directory/'samples.csv')}, 'Control differs')
    need(device['name'] == 'NVIDIA GB200' and device['logical'] == '0' and device['cc'] == '10.0',
         'Unexpected runtime device')
    need(device == result['device'] and cal == result['calibration'] and printed == result['printed_statistics'],
         'Result does not match stdout')
    snaprows = []
    for boundary in ('before','after'):
        snapshot = data(directory/(boundary+'.json'))
        need(set(snapshot) == {'local'}, 'Unexpected remote snapshot')
        local = snapshot['local']
        need(local['host'] == manifest['host'], 'Snapshot hostname mismatch')
        need(local['gpus']['rc'] == 0 and local['processes']['rc'] == 0, 'Snapshot query failed')
        rows = [row for row in csv.reader(local['gpus']['stdout'].splitlines(), skipinitialspace=True)
                if row[0] == '0']
        need(len(rows) == 1, 'GPU0 missing/duplicated')
        row = rows[0]
        need(normalized_uuid(row[1]) == normalized_uuid(device['uuid']) == result['expected_gpu_uuid'],
             'Runtime UUID mismatch')
        need(bdf(row[2]) == bdf(device['pci_bus_id']), 'Runtime PCI address mismatch')
        need(float(row[4]) == 0 and local['processes']['stdout'].strip() == '',
             'Nonempty GPU memory or process snapshot')
        snaprows.append({'boundary':boundary,'time_ns':local['time_ns'],'uuid':row[1],
                         'pci_bus_id':row[2],'utilization_percent':float(row[3]),
                         'memory_used_mib':float(row[4]),'sm_clock_mhz':float(row[5])})
    need(snaprows[0]['time_ns'] < snaprows[1]['time_ns'] < result['finished_ns'], 'Snapshot chronology')
    snapshots.append({'rep':rep, 'boundaries':snaprows})

    read(directory/'samples.csv')
    with (directory/'samples.csv').open(newline='') as stream:
        reader = csv.reader(stream)
        need(next(reader) == ['sample','t0_ns','t1_ns','delta_ns'], 'Wrong raw header')
        raw = list(reader)
    need(len(raw) == 10000, 'Wrong raw sample count')
    deltas, all_timestamps = [], []
    for index, row in enumerate(raw):
        need(len(row) == 4 and all(re.fullmatch(r'\d+',v) for v in row), 'Malformed raw sample')
        sample, begin, end, delta = map(int,row)
        need(sample == index and 0 <= begin <= end < 2**64 and delta == end-begin, 'Raw sample mismatch')
        deltas.append(delta)
        all_timestamps.extend((begin,end))
    ordered = sorted(deltas)
    metrics = {'samples':len(deltas),'zeros':deltas.count(0),'min':ordered[0],'max':ordered[-1],
               'mean':sum(deltas)/len(deltas)}
    for key, n, d in [('p10',1,10),('p50',1,2),('p90',9,10),('p99',99,100),('p999',999,1000)]:
        metrics[key] = ordered[(len(ordered)*n+d-1)//d-1]
    need(metrics == result['metrics_ns'], 'Independent raw statistics differ from result')
    need(printed['quantile'] == 'nearest_rank' and printed['backwards'] == '0', 'Wrong printed contract')
    for key in metrics:
        if key == 'mean': need(abs(float(printed[key])-metrics[key]) <= 0.0000005, 'Printed mean mismatch')
        else: need(int(printed[key]) == metrics[key], 'Printed statistic mismatch: '+key)
    cycles, elapsed = int(cal['cycles']), int(cal['elapsed_ns'])
    mhz = float(cal['effective_sm_mhz'])
    need(cycles > 0 and elapsed > 0 and math.isfinite(mhz) and
         abs(mhz - 1000*cycles/elapsed) <= 0.0000005, 'Clock calibration mismatch')
    histogram = dict(sorted(collections.Counter(deltas).items()))
    summaries.append({'rep':rep,'valid':True,'samples':10000,'warmup':1000,'zeros':metrics['zeros'],
        'zero_percent':metrics['zeros']/100,'nonzero_samples':10000-metrics['zeros'],
        'min_ns':metrics['min'],'p10_ns':metrics['p10'],'p50_ns':metrics['p50'],'p90_ns':metrics['p90'],
        'p99_ns':metrics['p99'],'p999_ns':metrics['p999'],'max_ns':metrics['max'],'mean_ns':metrics['mean'],
        'loop_cycles':cycles,'loop_elapsed_ns':elapsed,'effective_sm_mhz':mhz,
        'device_name':device['name'],'device_uuid':device['uuid'],'pci_bus_id':device['pci_bus_id'],
        'cuda_driver_api_version':device['driver_version'],'cuda_runtime_version':device['runtime_version'],
        'binary_sha256':manifest['binary_sha256'],'timer_source_sha256':manifest['source_sha256']['timer_control.cu'],
        'samples_sha256':inputs[str(directory/'samples.csv')],'delta_histogram':json.dumps(histogram),
        'all_timestamps_multiple_32_ns':all(t%32 == 0 for t in all_timestamps),
        'before_gpu_utilization_percent':snaprows[0]['utilization_percent'],
        'after_gpu_utilization_percent':snaprows[1]['utilization_percent'],
        'before_sm_clock_mhz':snaprows[0]['sm_clock_mhz'],'after_sm_clock_mhz':snaprows[1]['sm_clock_mhz'],
        'sample_path':f'r{rep:02d}/samples.csv','result_path':f'r{rep:02d}/result.json'})

with (OUTPUT/'timer-summary.csv').open('w',newline='') as stream:
    writer = csv.DictWriter(stream,fieldnames=list(summaries[0]))
    writer.writeheader();writer.writerows(summaries)
report = {'valid':True,'repetitions':summaries,'snapshots':snapshots,'inputs_sha256':inputs,
          'review_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          'review_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'gpu_execution_during_review':False}
(OUTPUT/'independent-review.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps({'valid':True,'repetitions':summaries,'snapshots':snapshots},indent=2))
