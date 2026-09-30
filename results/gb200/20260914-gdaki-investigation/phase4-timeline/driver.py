import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from types import SimpleNamespace

ROOT = Path('/home/user/dissecting_gin_dev/Dissecting-IBGDA-Experiments')
sys.path.insert(0, str(ROOT / 'Experiments/gb200'))
import run
import audit
import summarize

p = argparse.ArgumentParser()
p.add_argument('plan', type=Path)
p.add_argument('out', type=Path)
p.add_argument('--repeats', type=int, default=3)
p.add_argument('--runtime', default='/tmp/dissecting-gin-gb200')
args = p.parse_args()
out = args.out.resolve()
out.mkdir(parents=True, exist_ok=False)
plan = json.loads(args.plan.read_text())
shutil.copy2(__file__, out / 'driver.py')
(out / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
ssh = ['ssh', '-oBatchMode=yes', '-oConnectTimeout=10', '-oStrictHostKeyChecking=yes', 'user@192.0.2.2']
marker = '/tmp/gb200-gdaki-telemetry-' + uuid.uuid4().hex + '.stop'
query = 'timestamp,pstate,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,utilization.gpu,memory.used,clocks_throttle_reasons.active'
monitor_code = f'''
import os, pathlib, signal, subprocess, time
child = subprocess.Popen(['nvidia-smi','-i','0','--query-gpu={query}','--format=csv','-lms','100'])
end=time.monotonic()+1800
try:
    while child.poll() is None and time.monotonic()<end and not pathlib.Path({marker!r}).exists():
        time.sleep(.2)
finally:
    if child.poll() is None:
        child.terminate()
        try: child.wait(timeout=5)
        except subprocess.TimeoutExpired: child.kill(); child.wait()
'''
monitors = []
streams = []
try:
    for endpoint in ('local', 'peer'):
        stdout = (out / (endpoint + '-telemetry.csv')).open('w')
        stderr = (out / (endpoint + '-telemetry.stderr')).open('w')
        streams += [stdout, stderr]
        cmd = ['taskset', '-c', '72', 'python3', '-u', '-c', monitor_code]
        if endpoint == 'peer': cmd = ssh + [shlex.join(cmd)]
        monitors.append(subprocess.Popen(cmd, stdout=stdout, stderr=stderr))
    time.sleep(1)
    options = SimpleNamespace(suite='capacity', repeats=args.repeats, seed=20260914,
        peer='user@192.0.2.2', interface='bond1', nic='ibp3s0', gpu=0,
        cpu_base=8, cpu_mask='0-31', runtime=args.runtime,
        nccl_ras_enable=None, timeout=90, iters=None, warmup=None,
        out=out/'campaign', keep_going=False, resume=False, only='')
    (out / 'started.json').write_text(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'driver_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'plan_sha256':hashlib.sha256(args.plan.read_bytes()).hexdigest(),
        'telemetry_interval_ms':100,'options':vars(options)},default=str,indent=2)+'\n')
    run.run_campaign(options, plan)
    report = audit.audit_campaign(out/'campaign',write=True)
    expected = len(plan)*args.repeats
    assert report['completed_cells_audited'] == report['eligible_for_analysis'] == expected, report
    summary = summarize.summarize([out/'campaign'],out/'summary')
    assert summary['cells']==summary['valid']==expected, summary
    (out / 'completion.json').write_text(json.dumps({'audit_eligible':expected,'summary':summary},indent=2)+'\n')
    print('COMPLETE',out,'eligible',expected,flush=True)
finally:
    Path(marker).touch()
    subprocess.run(ssh+['touch',marker],timeout=20,check=True)
    for child in monitors:
        try: child.wait(timeout=10)
        except subprocess.TimeoutExpired: child.terminate(); child.wait(timeout=5)
    for stream in streams: stream.close()
