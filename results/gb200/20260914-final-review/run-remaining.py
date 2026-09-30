import json,subprocess,sys
from pathlib import Path
repo=Path('/home/user/dissecting_gin_dev/Dissecting-IBGDA-Experiments')
sys.path.insert(0,str(repo/'Experiments/gb200'))
import audit
queue=[
 ('payload','20260914-payload-ras-off',['--nccl-ras-enable','0'],48),
 ('ucclep','20260914-ucclep-smoke',['--only','putc','--repeats','1','--iters','200','--warmup','20'],1),
 ('ucclep','20260914-ucclep',[],12),
 ('capacity','20260914-capacity-stability',['--only','T(4|8)R32B16|capacity-ibgda|gin-type3','--iters','10000','--warmup','1000','--nccl-ras-enable','0'],12),
]
for suite,name,extra,expected in queue:
 print('START',name,flush=True)
 cmd=[sys.executable,'Experiments/gb200/run.py','--suite',suite,'--repeats','3','--out','results/gb200/'+name,*extra]
 rc=subprocess.run(cmd,cwd=repo).returncode
 if rc:raise SystemExit(f'Coordinator stopped {name}: {rc}; later campaigns not launched.')
 d=repo/'results/gb200'/name
 status=json.loads((d/'status.json').read_text())
 if not status.get('complete'):raise SystemExit(f'{name} not complete; later campaigns not launched.')
 result=audit.audit_campaign(d,write=True)
 print('AUDIT',name,'completed',result['completed_cells_audited'],'eligible',result['eligible_for_analysis'],'flags',result['flags'],flush=True)
 if result['completed_cells_audited']!=expected or result['eligible_for_analysis']!=expected:
  raise SystemExit(f'Audit rejected {name}; evidence preserved; later campaigns not launched.')
print('Remaining 72 benchmark runs and UCCL smoke completed and audited.',flush=True)
