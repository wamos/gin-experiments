#!/usr/bin/env python3
"""Stage exact binaries and stock runtimes in an isolated directory on two nodes.

Run between campaigns. Copies only the listed artifacts; never removes another
task's files, installs packages, changes drivers, or modifies library originals.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
import shlex
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--minimal-build', type=Path, default=REPO/'build/gb200')
    p.add_argument('--library-build', type=Path, default=REPO/'build/gb200')
    p.add_argument('--gdrcopy', type=Path, help='Optional GDRCopy installation prefix')
    p.add_argument('--ucclep', type=Path, help='Optional isolated UCCL-EP benchmark binary')
    p.add_argument('--nccl', type=Path, default=Path('/tmp/erinyes-profiles/nccl-2.31.2/nvidia/nccl'))
    p.add_argument('--nvshmem', type=Path, default=Path('/tmp/erinyes-profiles/nvshmem-3.7.2/nvidia/nvshmem'))
    p.add_argument('--runtime', type=Path, default=Path('/tmp/dissecting-gin-gb200'))
    p.add_argument('--peer', default='user@192.0.2.2')
    o = p.parse_args()
    if not o.runtime.is_absolute() or str(o.runtime) in ('/', '/tmp'):
        p.error('--runtime must be a dedicated absolute directory')
    files = {HERE/'rank.py': Path('rank.py'), HERE/'snapshot.py': Path('snapshot.py')}
    for name in ('mgda_o5p2d', 'mproxy_bench'):
        files[o.minimal_build/name] = Path('bin')/name
    for source in o.minimal_build.glob('mgda_o*p*'):
        if source.is_file() and re.fullmatch(r'mgda_o[0-9]+p[0-9]+d?', source.name): files[source] = Path('bin')/source.name
    for name in ('gin_bench', 'ibgda_bench', 'ibgda_bench_int'):
        files[o.library_build/name] = Path('bin')/name
    if o.ucclep:
        files[o.ucclep] = Path('bin/ucclep_bench_T1')
    for root, name in ((o.nccl,'nccl'), (o.nvshmem,'nvshmem')):
        for source in (root/'lib').glob('*.so.*'):
            files[source] = Path('deps')/name/'lib'/source.name
    if o.gdrcopy:
        files[o.gdrcopy/'lib/libgdrapi.so.2'] = Path('deps/gdrcopy/lib/libgdrapi.so.2')
    required = (o.nccl/'lib/libnccl.so.2', o.nvshmem/'lib/libnvshmem_host.so.3',
                o.nvshmem/'lib/nvshmem_bootstrap_mpi.so.3')
    for source in [*files, *required]:
        if not source.is_file(): raise FileNotFoundError(source)
    # Compare before copying so re-staging identical files does not touch an
    # executable. The caller must still wait for campaigns before changing it.
    manifest = []
    for source, relative in files.items():
        target = o.runtime/relative
        digest = sha(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or sha(target) != digest:
            shutil.copy2(source, target)
        manifest.append({'source':str(source.resolve()), 'relative':str(relative), 'sha256':digest})
    (o.runtime/'samples').mkdir(exist_ok=True)
    (o.runtime/'stage-manifest.json').write_text(json.dumps(manifest, indent=2))
    ssh = ['ssh','-oBatchMode=yes','-oConnectTimeout=10','-oStrictHostKeyChecking=yes',o.peer]
    subprocess.run([*ssh, shlex.join(['mkdir','-p',str(o.runtime)])], check=True)
    subprocess.run(['rsync','-a','--exclude','samples/*','--exclude','runs/*','--exclude','ssh-control/',
                    str(o.runtime)+'/', o.peer+':'+str(o.runtime)+'/'],check=True)
    # Both hosts hash their actual staged files; compare to source hashes.
    code = ('import hashlib,json,pathlib; r=pathlib.Path('+repr(str(o.runtime))+'); '
            'm=json.loads((r/"stage-manifest.json").read_text()); '
            'print(json.dumps({x["relative"]:hashlib.sha256((r/x["relative"]).read_bytes()).hexdigest() for x in m}))')
    reply = subprocess.run([*ssh, shlex.join(['python3','-c',code])],check=True,capture_output=True,text=True)
    actual = json.loads(reply.stdout)
    expected = {row['relative']:row['sha256'] for row in manifest}
    if actual != expected: raise RuntimeError('Peer staging hash mismatch')
    print(json.dumps({'runtime':str(o.runtime),'peer':o.peer,'files_verified':len(manifest)}))

if __name__ == '__main__': main()
