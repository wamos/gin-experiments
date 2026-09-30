import hashlib,json,shlex,shutil,subprocess
from pathlib import Path
root=Path('/home/user/dissecting_gin_dev/Dissecting-IBGDA-Experiments')
previous=root/'build/gb200/gdaki-state-20260914-v2'
out=root/'build/gb200/gdaki-sync-20260914'
out.mkdir(exist_ok=False)
s=(root/'Experiments/gin_bench.cu').read_text()
start=s.index('__global__ void k_msgrate(');end=s.index('/* v3: background load',start)
k=s[start:end]
anchor='        if (disc == 0 && (i + 1) % flush_every == 0) {'
assert k.count(anchor)==1
k=k.replace(anchor,'        __syncwarp();  // Diagnostic: keep the 32 producer lanes together.\n'+anchor)
s=s[:start]+k+s[end:]
(out/'gin_bench.cu').write_text(s)
shutil.copy2(__file__,out/'build.py')
subprocess.run(['diff','-u',str(root/'Experiments/gin_bench.cu'),str(out/'gin_bench.cu')],stdout=(out/'source.diff').open('w'))
cmd=shlex.split((previous/'command.txt').read_text())
cmd=[a.replace(str(previous),str(out)) for a in cmd]
(out/'command.txt').write_text(shlex.join(cmd)+'\n')
with (out/'build.log').open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
for name in ['ibgda_bench','ibgda_bench_int']:shutil.copy2(previous/name,out/name)
files=[p for p in out.rglob('*') if p.is_file()]
(out/'hashes.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2)+'\n')
print('Built',out)
