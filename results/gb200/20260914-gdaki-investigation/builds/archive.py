import hashlib,json,shutil,tarfile,zipfile
from pathlib import Path
root=Path('/home/user/dissecting_gin_dev/Dissecting-IBGDA-Experiments')
out=root/'results/gb200/20260914-gdaki-investigation/builds'
out.mkdir(exist_ok=True)
builds={
'gdaki-state-20260914':None,
'gdaki-state-20260914-v2':'/tmp/dissecting-gin-gb200-gdaki-state',
'gdaki-timeline-20260914':'/tmp/gb200-gdaki-timeline',
'gdaki-doorbells-20260914':'/tmp/gb200-gdaki-db',
'gdaki-stages-20260914':'/tmp/gb200-gdaki-stages',
'gdaki-sync-20260914':'/tmp/gb200-gdaki-sync',
}
for name,runtime in builds.items():
    src=root/'build/gb200'/name
    if not src.exists():continue
    dst=out/name;dst.mkdir(exist_ok=True)
    for p in src.iterdir():
        if p.is_file() and p.suffix in ['.py','.cu','.txt','.json','.log','.diff']:
            shutil.copy2(p,dst/p.name)
    if runtime and (Path(runtime)/'stage-manifest.json').exists():
        shutil.copy2(Path(runtime)/'stage-manifest.json',dst/'stage-manifest.json')
headers=Path('/tmp/erinyes-profiles/nccl-2.31.2/nvidia/nccl/include')
wheel=Path('/tmp/erinyes-profiles/nvidia_nccl_cu13-2.31.2-py3-none-manylinux_2_18_aarch64.whl')
checks={}
with zipfile.ZipFile(wheel) as z:
    for p in headers.rglob('*'):
        if not p.is_file():continue
        member='nvidia/nccl/include/'+str(p.relative_to(headers))
        data=p.read_bytes();assert z.read(member)==data,member
        checks[member]=hashlib.sha256(data).hexdigest()
with tarfile.open(out/'nccl-2.31.2-original-headers.tar.gz','w:gz') as t:t.add(headers,arcname='include')
(out/'released-headers.json').write_text(json.dumps({'wheel':str(wheel),'wheel_sha256':hashlib.sha256(wheel.read_bytes()).hexdigest(),'headers_verified_identical_to_wheel':len(checks),'sha256':checks},indent=2)+'\n')
shutil.copy2(__file__,out/'archive.py')
(out/'README.md').write_text('''# Diagnostic builds

The canonical `Experiments/gin_bench.cu` and original runtime are unchanged.
Each directory contains the complete diagnostic source, build command, build
log, patch, and output hashes. Successful staged runtimes also have their
two-node stage manifest. No executable or shared-library binary is added here.

Build order: state-v2 starts from the canonical source; timeline starts from
state-v2; doorbells starts from state-v2; stages starts from doorbells. The sync
control starts from the canonical source and adds just one `__syncwarp()` inside
the message-rate loop. Only the tested 32-thread CTA geometry is claimed for it.
Build scripts retain their original absolute paths and record their inputs.

The original 67 NCCL 2.31.2 headers were byte-compared with the released aarch64
wheel and are archived once. Doorbell and stage builds modify isolated copies
of the queue-pair header; their successive patches are in `header.diff`.
The state/timeline/sync builds use the unmodified released headers.

`gdaki-state-20260914` is a failed first compilation: a device-only include did
not expose queue structures to the host compiler pass. The v2 build fixes the
includes. No measurement used the failed build. The first phase4 launch was
also rejected before GPU work because the SSH control-socket path was too long;
the retry used the identical binary at a shorter runtime path.
''')
print('Archived diagnostic source and verified',len(checks),'released headers')
