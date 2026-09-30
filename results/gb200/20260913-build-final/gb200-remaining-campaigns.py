import json, subprocess, sys, time
from pathlib import Path
repo=Path('/home/user/dissecting_gin_dev/Dissecting-IBGDA-Experiments')
load=repo/'results/gb200/20260913-load/status.json'
print('Waiting for the active load campaign to finish; no GPU work launched yet.',flush=True)
while not load.exists() or not json.loads(load.read_text()).get('complete'):
    time.sleep(10)
queue=[
 ('controls','20260913-controls',[]),
 ('capacity','20260913-capacity-gin-paper',['--only','gin-type2']),
 ('scope','20260913-scope',[]),
 ('ordering','20260913-ordering',[]),
 ('placement','20260913-placement',[]),
 ('payload','20260913-payload',[]),
 ('capacity','20260913-capacity-stability',['--only','T(4|8)R32B16|capacity-ibgda|gin-type3','--iters','10000','--warmup','1000']),
]
for suite,name,extra in queue:
    cmd=[sys.executable,'Experiments/gb200/run.py','--suite',suite,'--repeats','3','--out','results/gb200/'+name,'--keep-going',*extra]
    print('START',name,flush=True)
    rc=subprocess.run(cmd,cwd=repo).returncode
    if rc:raise SystemExit(f'Coordinator failed {name}: {rc}; later campaigns not started')
    rows=[json.loads(p.read_text()) for p in (repo/'results/gb200'/name).glob('*/result.json')]
    print('COMPLETE',name,len(rows),'valid',sum(r['valid'] for r in rows),flush=True)
    if not rows or not all(r['valid'] for r in rows):
        raise SystemExit(f'Investigate invalid cells in {name} before later campaigns')
print('Queued core campaigns complete. UCCL smoke and timer control remain root-scheduled.',flush=True)
