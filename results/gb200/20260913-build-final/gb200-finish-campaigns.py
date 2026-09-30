import fcntl,json,subprocess,sys,time
from pathlib import Path
repo=Path('/home/user/dissecting_gin_dev/Dissecting-IBGDA-Experiments')
root=repo/'results/gb200'
expected={'controls':36,'capacity-gin-paper':6,'scope':54,'ordering':42,'placement':12,'payload':48,'capacity-stability':12}
print('Waiting for all seven root-owned core campaigns to complete and pass; no GPU work launched yet.',flush=True)
while True:
    ready=True
    for name,n in expected.items():
        path=root/('20260913-'+name)
        status=path/'status.json'
        if not status.exists() or not json.loads(status.read_text()).get('complete'):
            ready=False
            continue
        rows=[json.loads(p.read_text()) for p in path.glob('*/result.json')]
        if len(rows)!=n or not all(r['valid'] for r in rows):
            raise SystemExit(f'Core campaign {name} incomplete or invalid; no follow-on GPU work started')
    if ready:break
    time.sleep(10)
with Path('/tmp/dissecting-gin-gb200-gpu0.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
print('Core measurements complete. Starting audited UCCL finite-completion smoke.',flush=True)
sys.path.insert(0,str(repo/'Experiments/gb200'))
import audit
for name,extra,n in [('20260913-ucclep-smoke',['--only','putc','--repeats','1','--iters','200','--warmup','20'],1),('20260913-ucclep',['--repeats','3'],12)]:
    subprocess.run([sys.executable,'Experiments/gb200/run.py','--suite','ucclep','--out','results/gb200/'+name,*extra],cwd=repo,check=True)
    report=audit.audit_campaign(root/name,write=True)
    print('AUDIT',name,'completed',report['completed_cells_audited'],'eligible',report['eligible_for_analysis'],'flags',report['flags'],flush=True)
    if report['eligible_for_analysis']!=n:raise SystemExit('UCCL audit failed; later jobs not started')
print('UCCL complete. Starting three local globaltimer controls.',flush=True)
subprocess.run([sys.executable,'Experiments/gb200/run_timer.py','--out','results/gb200/20260913-timer','--repeats','3'],cwd=repo,check=True)
print('All scheduled GPU measurements complete.',flush=True)
