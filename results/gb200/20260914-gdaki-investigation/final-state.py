import concurrent.futures,json,shlex,subprocess,datetime,shutil
from pathlib import Path
out=Path('/home/user/dissecting_gin_dev/Dissecting-IBGDA-Experiments/results/gb200/20260914-gdaki-investigation')
commands={
'snapshot':['python3','/tmp/dissecting-gin-gb200/snapshot.py','--nic','ibp3s0'],
'gdrcopy_service':['systemctl','is-active','gdrcopy.service'],
'gdrdrv_version':['cat','/sys/module/gdrdrv/version'],
'driver':['nvidia-smi','--query-gpu=index,driver_version','--format=csv,noheader'],
}
def call(item):
    endpoint,name,cmd=item
    if endpoint=='peer':cmd=['ssh','-oBatchMode=yes','-oConnectTimeout=10','-oStrictHostKeyChecking=yes','user@192.0.2.2',shlex.join(cmd)]
    p=subprocess.run(cmd,capture_output=True,text=True,timeout=30)
    return endpoint,name,{'command':cmd,'rc':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
data={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'local':{},'peer':{}}
items=[(endpoint,n,c) for endpoint in ['local','peer'] for n,c in commands.items()]
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    for endpoint,name,r in pool.map(call,items):data[endpoint][name]=r
for endpoint in ['local','peer']:
    for r in data[endpoint].values():assert r['rc']==0,(endpoint,r)
    snap=json.loads(data[endpoint]['snapshot']['stdout'])
    assert snap['gpus']['rc']==0 and snap['processes']['rc']==0
    assert not snap['processes']['stdout'].strip(),(endpoint,snap['processes'])
    for line in snap['gpus']['stdout'].splitlines():
        fields=[s.strip() for s in line.split(',')]
        if fields[0]=='0':assert fields[3]=='0' and fields[4]=='0',(endpoint,line)
(out/'final-state.json').write_text(json.dumps(data,indent=2)+'\n')
shutil.copy2(__file__,out/'final-state.py')
print('Both nodes: selected GPU idle, no GPU compute processes, GDRCopy active')
