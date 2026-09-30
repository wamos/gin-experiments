#!/usr/bin/env python3
"""Serial, bounded GB200 runner for the one-operation and proxy design-space experiments.

Use --dry-run to inspect a matrix. Stage rank.py, snapshot.py, bin/ and deps/
at --runtime on both nodes first. No driver settings or GPU clocks are changed.
"""
import argparse
import ast
import base64
import csv
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import random
import shlex
import signal
import socket
import statistics
import subprocess
import sys
import time
import tarfile
from concurrent.futures import ThreadPoolExecutor

from parse import parse_log, parse_sample_dump

STOP_REQUESTED = False
def request_stop(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

def cell(name, family, mode, args=(), env=None, local=False, iters=5000, warmup=500):
    binary = {'mgda': 'mgda_o5p2d', 'mproxy': 'mproxy_bench',
              'gin': 'gin_bench', 'ibgda': 'ibgda_bench', 'ucclep': 'ucclep_bench_T1'}[family]
    if name.startswith('nv-internal'):
        binary = 'ibgda_bench_int'
    return dict(name=name, family=family, mode=mode, binary=binary, args=list(args),
                env=env or {}, local=local, iters=iters, warmup=warmup)

TUNED = ['--push', 'plain', '--inline', 'on', '--consumed-cache', 'on', '--producer', 'single']
IBRC = {'NVSHMEM_IB_ENABLE_IBGDA': '0', 'NVSHMEM_REMOTE_TRANSPORT': 'ibrc'}

def matrix(suite):
    cells = []
    if suite in ('smoke', 'oneop'):
        for mode in ('issue', 'lat', 'rtt'):
            for inline in ('on', 'off') if mode != 'rtt' else ('on',):
                opts = ['--inline', inline]
                if mode != 'rtt': opts += ['--stamp', 'on']
                cells.append(cell(f'mgda-{inline}-{mode}', 'mgda', mode, opts))
        for stack, typ in (('gdaki', '3'), ('gin-proxy', '2')):
            for mode in ('issue', 'putc', 'rtt'):
                for value in (True, False) if stack == 'gdaki' and mode != 'rtt' else ((False,) if stack == 'gin-proxy' else (True,)):
                    opts = ['--contexts', '1'] + (['--putvalue'] if value and mode != 'rtt' else [])
                    cells.append(cell(f'{stack}-{"inline" if value else "pointer"}-{mode}', 'gin', mode, opts, {'NCCL_GIN_TYPE': typ}))
        for stack, modes, env in (
                ('nv-public', ('wqecost', 'put_lat', 'rtt'), {}),
                ('nv-internal', ('internal_cost', 'internal_lat'), {}),
                ('nv-ibrc', ('wqecost', 'put_lat', 'rtt'), IBRC)):
            for mode in modes:
                opts = ['--inflight', '1'] if mode in ('wqecost', 'internal_cost') else []
                cells.append(cell(f'{stack}-{mode}', 'ibgda', mode, opts, env))
        for config, opts in (('base', []), ('tuned-hostack', TUNED)):
            for mode in ('issue', 'putc', 'rtt'):
                cells.append(cell(f'proxy-{config}-{mode}', 'mproxy', mode, opts))
        if suite == 'smoke':
            wanted = {'mgda-on-lat', 'gdaki-inline-putc', 'gin-proxy-pointer-putc',
                      'nv-public-put_lat', 'nv-internal-internal_lat', 'nv-ibrc-put_lat',
                      'proxy-base-putc', 'proxy-tuned-hostack-putc'}
            cells = [c for c in cells if c['name'] in wanted]
            for c in cells: c.update(iters=1000, warmup=100)
    elif suite == 'proxy-gpuack':
        for mode in ('issue', 'putc', 'rtt'):
            cells.append(cell(f'proxy-tuned-gpuack-{mode}', 'mproxy', mode,
                              [*TUNED, '--compl', 'gpu']))
    elif suite == 'ucclep':
        for mode in ('issue', 'putc', 'rtt', 'msgrate'):
            args = ['--probe-ring', 'same']
            if mode == 'msgrate': args += ['--ctas', '16', '--cta-threads', '256']
            cells.append(cell(f'ucclep-T1-hostatomics-{mode}', 'ucclep', mode, args,
                {'UCCL_ATOMICS_USE_HOST_MEMORY':'1'}, iters=1000 if mode == 'msgrate' else 5000))
    elif suite == 'fifo':
        for placement in ('pinned', 'system-host', 'managed-host'):
            for config, opts in (('base', []), ('tuned-hostack', TUNED)):
                for mode in ('issue', 'ack'):
                    cells.append(cell(f'fifo-{placement}-{config}-{mode}', 'mproxy', mode,
                        ['--local', '--worker', 'fifo-only', '--ring-loc', placement,
                         '--ack-loc', placement, *opts], local=True))
    elif suite == 'load':
        for bg in (0, 1, 4, 16, 64):
            for stack, env in (('ibgda', {'NVSHMEM_IBGDA_NUM_RC_PER_PE': '16'}), ('ibrc', IBRC)):
                cells.append(cell(f'load-{stack}-bg{bg}', 'ibgda', 'latload',
                    ['--bg-both', '--bg-ctas', str(bg)], env, iters=1000, warmup=100))
            for stack, typ, ctx, probe, threads, scope in (
                    ('gin-proxy-shared', '2', 1, 'same', 256, 'gpu'),
                    ('gin-proxy-private', '2', 2, 'other', 256, 'gpu'),
                    ('gdaki-private', '3', 65, 'other', 8, 'thread'),
                    ('gdaki-shared', '3', 1, 'same', 8, 'gpu')):
                cells.append(cell(f'load-{stack}-bg{bg}', 'gin', 'latload',
                    ['--bg-ctas', str(bg), '--bg-threads', str(threads), '--contexts', str(ctx),
                     '--probe-ctx', probe, '--probe-scope', scope, '--disc', '2'],
                    {'NCCL_GIN_TYPE': typ}, iters=1000, warmup=100))
            for config, threads, rings, chain, probe in (
                    ('shared-T1R1B1', 1, 1, 1, 'same'),
                    ('shared-T4R32B16', 4, 32, 16, 'same'),
                    ('private-T4R32B16', 4, 32, 16, 'other')):
                cells.append(cell(f'load-proxy-{config}-bg{bg}', 'mproxy', 'latload',
                    ['--threads', str(threads), '--rings', str(rings), '--chain', str(chain),
                     '--probe-ring', probe, '--bg-ctas', str(bg), *(['--allow-oversub'] if rings == 1 and bg >= 4 else [])], iters=1000, warmup=100))
    elif suite == 'capacity':
        for threads in (1, 2, 4, 8):
            for chain in (1, 16):
                cells.append(cell(f'capacity-proxy-T{threads}R32B{chain}', 'mproxy', 'msgrate',
                    ['--threads', str(threads), '--rings', '32', '--chain', str(chain),
                     '--ctas', '16', '--cta-threads', '256'], iters=1000, warmup=100))
        cells.append(cell('capacity-ibgda', 'ibgda', 'msgrate', ['--ctas', '16', '--threads', '256'],
                          {'NVSHMEM_IBGDA_NUM_RC_PER_PE': '16'}, iters=1000, warmup=100))
        for typ, workers in (('3', 1), ('2', 1), ('2', 4)):
            cells.append(cell(f'capacity-gin-type{typ}-T{workers}', 'gin', 'msgrate',
                ['--ctas', '16', '--threads', '32' if typ == '3' else '256',
                 '--contexts', '16' if typ == '3' else '4', '--disc', '2' if typ == '3' else '0'],
                {'NCCL_GIN_TYPE': typ, 'NCCL_GIN_PROXY_NTHREADS': str(workers)}, iters=1000, warmup=100))
    elif suite == 'payload':
        # Paper's finite-work payload shape, with GDAKI x8 iterations so its
        # 32 producers/CTA carry the same bytes as 256-producer arms.
        for size, ctas, iterations, warmup in ((8,16,1000,100), (4096,4,200,20),
                                             (65536,1,100,10), (1048576,1,100,10)):
            shapes = [
                ('proxy-T4R32B16', 'mproxy', ['--threads','4','--rings','32','--chain','16',
                    '--ctas',str(ctas),'--cta-threads','256'], {}, 1),
                ('ibgda-RC16', 'ibgda', ['--ctas',str(ctas),'--threads','256'],
                    {'NVSHMEM_IBGDA_NUM_RC_PER_PE':'16'}, 1),
                ('gdaki-private', 'gin', ['--ctas',str(ctas),'--threads','32',
                    '--contexts',str(ctas),'--disc','2'], {'NCCL_GIN_TYPE':'3'}, 8),
                ('gin-proxy-T4', 'gin', ['--ctas',str(ctas),'--threads','256',
                    '--contexts',str(ctas)], {'NCCL_GIN_TYPE':'2','NCCL_GIN_PROXY_NTHREADS':'4'}, 1)]
            for label, family, args, env, scale in shapes:
                c = cell(f'payload-{label}-bytes{size}', family, 'msgrate', args, env,
                         iters=iterations*scale, warmup=warmup*scale)
                c['bytes'] = size
                cells.append(c)
    elif suite in ('ordering', 'placement'):
        for variant in ('o5p2d', 'o5p2', 'o4p3', 'o3p1', 'o2p1', 'o1p1', 'o0p0') if suite == 'ordering' else ('o2p1',):
            for location in ('gpu',) if suite == 'ordering' else ('gpu', 'host'):
                for mode in ('issue', 'lat'):
                    c = cell(f'{suite}-{variant}-{location}-{mode}', 'mgda', mode,
                        ['--inline', 'on', '--stamp', 'on', '--sq-loc', location])
                    c['binary'] = 'mgda_' + variant
                    cells.append(c)
    elif suite == 'scope':
        for dci, rc in ((0,2), (1,2), (4,2), (16,2), (1,1), (1,16)):
            for stack, mode in (('public', 'put_lat'), ('internal', 'internal_lat')):
                cells.append(cell(f'nv-{stack}-scope-dci{dci}-rc{rc}', 'ibgda', mode, [],
                    {'NVSHMEM_IBGDA_NUM_DCI': str(dci), 'NVSHMEM_IBGDA_NUM_RC_PER_PE': str(rc)}))
        for dci in (0, 1):
            for stack, mode in (('public', 'wqecost'), ('internal', 'internal_cost'), ('public', 'rtt')):
                args = ['--inflight', '1'] if mode != 'rtt' else []
                cells.append(cell(f'nv-{stack}-scope-dci{dci}-rc2-{mode}', 'ibgda', mode, args,
                    {'NVSHMEM_IBGDA_NUM_DCI': str(dci)}))
    elif suite == 'controls':
        for family, name, mode, args, env in (
                ('mgda', 'mgda', 'rtt', ['--inline', 'on'], {}),
                ('mproxy', 'proxy', 'rtt', [], {}),
                ('gin', 'gdaki', 'rtt', ['--contexts', '1'], {'NCCL_GIN_TYPE': '3'}),
                ('gin', 'gin-proxy', 'rtt', ['--contexts', '1'], {'NCCL_GIN_TYPE': '2'}),
                ('ibgda', 'ibgda', 'rtt', [], {}),
                ('ibgda', 'ibrc', 'rtt', [], IBRC)):
            for delay in (0, 50000):
                cells.append(cell(f'control-{name}-hold{delay}', family, mode,
                    [*args, '--resp-delay-ns', str(delay)], env, iters=1000, warmup=100))
    else:
        raise ValueError(suite)
    return cells

def checked(cmd, **kwargs):
    return subprocess.run(cmd, check=True, text=True, capture_output=True, **kwargs).stdout

def ssh_options(o):
    # A private, expiring multiplexed connection removes repeated SSH startup
    # from collection. It does not carry measured RDMA traffic.
    return ['-oBatchMode=yes', '-oConnectTimeout=10', '-oStrictHostKeyChecking=yes',
            '-oControlMaster=auto', '-oControlPersist=300',
            '-oControlPath='+str(Path(o.runtime)/'ssh-control'/'%C')]

def snapshot(o, local):
    cmd = ['python3', str(Path(o.runtime) / 'snapshot.py'), '--nic', o.nic]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {'local': pool.submit(checked, cmd, timeout=25)}
        if not local:
            futures['peer'] = pool.submit(checked, ['ssh', *ssh_options(o), o.peer, shlex.join(cmd)], timeout=30)
        return {name: json.loads(future.result()) for name, future in futures.items()}

def occupancy(snap, gpu):
    for endpoint, data in snap.items():
        for field in ('gpus', 'processes'):
            if data[field]['rc']: raise RuntimeError(f'{endpoint}: cannot query {field}')
        rows = list(csv.reader(data['gpus']['stdout'].splitlines(), skipinitialspace=True))
        selected = [r for r in rows if int(r[0]) == gpu]
        if len(selected) != 1: raise RuntimeError(f'{endpoint}: GPU {gpu} absent')
        uuid = selected[0][1].strip()
        processes = data['processes']['stdout']
        if uuid in processes or float(selected[0][4]) > 64:
            raise RuntimeError(f'{endpoint}: GPU {gpu} occupied; stopping without disturbing it')

def wire(before, after, nic):
    results = {}
    for endpoint in before:
        a = before[endpoint]['ports'][nic + ':1']['counters']
        b = after[endpoint]['ports'][nic + ':1']['counters']
        delta = {k: b[k] - a[k] for k in a if k in b}
        delta['port_xmit_bytes'] = 4 * delta['port_xmit_data']
        delta['port_rcv_bytes'] = 4 * delta['port_rcv_data']
        results[endpoint] = delta
    return results

def environment(o, c):
    root = Path(o.runtime)
    env = dict(CUDA_VISIBLE_DEVICES=str(o.gpu), CUDA_HOME='/usr/local/cuda-13.0',
        PATH='/usr/local/cuda-13.0/bin:/usr/bin:/bin',
        LD_LIBRARY_PATH=f'{root}/deps/nvshmem/lib:{root}/deps/nccl/lib:/usr/local/cuda-13.0/lib64:/usr/lib/aarch64-linux-gnu/openmpi/lib',
        NCCL_DEBUG='INFO', NCCL_DEBUG_SUBSYS='INIT,NET,ENV,GIN',
        NCCL_SOCKET_IFNAME=o.interface, NCCL_IB_HCA='='+o.nic+':1', NCCL_NET='IB',
        NCCL_MNNVL_ENABLE='0', NCCL_P2P_DISABLE='1', NCCL_SHM_DISABLE='1',
        NCCL_GIN_ENABLE='1', NCCL_GIN_TYPE='3', NCCL_GIN_PROXY_NTHREADS='1',
        NVSHMEM_HOME=str(root/'deps/nvshmem'), NVSHMEM_BOOTSTRAP='MPI',
        NVSHMEM_BOOTSTRAP_MPI_PLUGIN=str(root/'deps/nvshmem/lib/nvshmem_bootstrap_mpi.so.3'),
        NVSHMEM_DEBUG='INFO', NVSHMEM_REMOTE_TRANSPORT='ibgda', NVSHMEM_IB_ENABLE_IBGDA='1',
        NVSHMEM_IBGDA_NIC_HANDLER='gpu', NVSHMEM_IBGDA_NUM_RC_PER_PE='2', NVSHMEM_IBGDA_NUM_DCI='1', NVSHMEM_IBGDA_NUM_SHARED_DCI='1',
        NVSHMEM_HCA_LIST=o.nic+':1', NVSHMEM_DISABLE_P2P='1', NVSHMEM_DISABLE_MNNVL='1',
        NVSHMEM_DISABLE_NVLS='1', NVSHMEM_DISABLE_DATA_DIRECT='1', NVSHMEM_SYMMETRIC_SIZE='1g',
        NVSHMEM_IB_ENABLE_RELAXED_ORDERING='1')
    if c['family'] == 'ucclep':
        env.update(UCCL_IB_HCA=o.nic, UCCL_SOCKET_IFNAME=o.interface, UCCL_ATOMICS_USE_HOST_MEMORY='1')
    env.update(c['env'])
    ras_enable = getattr(o, 'nccl_ras_enable', None)
    if ras_enable is not None:
        env['NCCL_RAS_ENABLE'] = str(ras_enable)
    return env

def run_cell(o, c, rep, out):
    ident = f'r{rep:02d}-{c["name"]}'
    cellout = out / ident
    cellout.mkdir()
    before = snapshot(o, c['local'])
    (cellout/'before.json').write_text(json.dumps(before, indent=2))
    occupancy(before, o.gpu)
    args = ['--mode', c['mode'], '--bytes', str(c.get('bytes',8)), '--iters', str(c['iters']), '--warmup', str(c['warmup'])]
    if c['family'] == 'mgda': args += ['--dev', o.nic, '--uar', 'nc']
    if c['family'] == 'ucclep': args += ['--dev', o.nic]
    if c['family'] == 'mproxy': args += ['--dev', o.nic, '--buf', 'gpu', '--cpu-base', str(o.cpu_base)]
    if c['family'] != 'mgda': args += ['--header']
    args += c['args']
    dump = Path(o.runtime) / 'samples' / f'{out.name}-{ident}.txt'
    if c['family'] != 'mgda' and c['mode'] != 'msgrate': args += ['--dump', str(dump)]
    settings = {'env': environment(o, c), 'timeout': o.timeout, 'cpu_mask': o.cpu_mask}
    encoded = base64.urlsafe_b64encode(json.dumps(settings).encode()).decode()
    cmd = ['python3', str(Path(o.runtime)/'rank.py'), encoded, str(Path(o.runtime)/'bin'/c['binary']), *args]
    if not c['local']:
        cmd = ['mpirun', '--host', 'localhost,'+o.peer.split('@')[-1], '--map-by', 'ppr:1:node',
               '--bind-to', 'none', '--tag-output', '--mca', 'plm_rsh_args',
               shlex.join(ssh_options(o)), '--mca', 'btl', 'self,tcp',
               '--mca', 'btl_tcp_if_include', o.interface, '--mca', 'oob_tcp_if_include', o.interface, *cmd]
    metadata = {'cell': c, 'rep': rep, 'settings': settings, 'command': cmd, 'started_ns': time.time_ns()}
    (cellout/'command.json').write_text(json.dumps(metadata, indent=2))
    cleanenv = {k:v for k,v in os.environ.items() if not k.startswith(('NVCC_', 'NVSHMEM_', 'NCCL_', 'ERINYES_', 'UCCL_')) and k != 'LD_PRELOAD'}
    with (cellout/'raw.log').open('w') as log:
        process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=cleanenv, start_new_session=True)
        try:
            rc = process.wait(timeout=o.timeout+25)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try: process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            rc = 124
    after = snapshot(o, c['local'])
    (cellout/'after.json').write_text(json.dumps(after, indent=2))
    delta = wire(before, after, o.nic)
    raw = (cellout/'raw.log').read_text(errors='replace')
    parsed = parse_log(raw, c['family'], c['mode'], c['iters'])
    extra_flags = []
    if rc != 0: extra_flags.append(f'nonzero_exit:{rc}')
    if not c['local'] and not all(d['port_xmit_packets'] > 0 and d['port_rcv_packets'] > 0 for d in delta.values()):
        extra_flags.append('no_physical_traffic')
    if not c['local']:
        # A minimum traffic bound, not proof of per-operation receipt. Include
        # setup/teardown in snapshots; require at least the payload of measured work.
        count = c['iters'] + c['warmup']
        if c['mode'] == 'msgrate' and parsed['rows']:
            count = int(parsed['rows'][0]['msgs'])
        if delta['local']['port_xmit_bytes'] < count * c.get('bytes',8) or delta['peer']['port_rcv_bytes'] < count * c.get('bytes',8):
            extra_flags.append('traffic_below_payload_lower_bound')
        if delta['local']['port_xmit_packets'] < count or delta['peer']['port_rcv_packets'] < count:
            extra_flags.append('traffic_below_operation_lower_bound')
        if parsed['metrics'].get('goodput_GB_per_second', 0) > 50.0 * 1.02:
            extra_flags.append('goodput_exceeds_400Gbps_link')
        for endpoint, counters in delta.items():
            if any(counters.get(k, 0) > 0 for k in ('port_rcv_errors', 'port_xmit_discards', 'port_rcv_constraint_errors', 'port_xmit_constraint_errors')):
                extra_flags.append('wire_errors:' + endpoint)
    if c['family'] == 'ibgda':
        if settings['env']['NVSHMEM_IB_ENABLE_IBGDA'] == '1':
            if raw.count('NIC handler will be GPU.') != 2 or raw.count('Successfully initialized the transport: IBGDA.') != 2:
                extra_flags.append('ibgda_backend_unconfirmed')
            parsed['observed_dci_counts'] = [int(v) for v in re.findall(r'Creating (\d+) DCI QPs', raw)]
            parsed['observed_rc_counts'] = [int(v) for v in re.findall(r'Creating (\d+) RC QPs', raw)]
        elif len(re.findall(r'Successfully initialized the transport: ibrc\b', raw, re.I)) != 2:
            extra_flags.append('ibrc_backend_unconfirmed')
    if c['family'] == 'gin':
        expected = settings['env']['NCCL_GIN_TYPE']
        if not re.search(r'ginType[=: ]+'+expected+r'\b', raw): extra_flags.append('gin_type_unconfirmed')
    if dump.exists():
        (cellout/'samples.txt').write_bytes(dump.read_bytes())
        parsed['sample_dump'] = parse_sample_dump(dump.read_text(), parsed['sample_validity']['expected_raw_count'])
        if not parsed['sample_dump']['valid']: extra_flags.append('invalid_sample_dump')
        dump.unlink()
    elif c['family'] != 'mgda' and c['mode'] != 'msgrate':
        extra_flags.append('missing_sample_dump')
    parsed['log_valid'] = parsed['valid']
    parsed['valid'] = parsed['valid'] and rc == 0 and not extra_flags
    parsed['exit_status_verified'] = True
    if c['family'] == 'mgda':
        parsed['sample_rows_in_raw_log'] = parsed.pop('rows')[:1]  # Full samples remain in raw.log.
    parsed.update(exit_code=rc, wire=delta, extra_flags=extra_flags, finished_ns=time.time_ns())
    (cellout/'result.json').write_text(json.dumps(parsed, indent=2))
    print(f'{ident}: exit={rc} valid={parsed["valid"]} flags={extra_flags + parsed["diagnostic_flags"]} p50_ns={parsed["metrics"].get("p50_ns")} log={cellout / "raw.log"}', flush=True)
    return parsed['valid']

def measurement_contract(run_source, parser_source):
    """Bind execution/validation semantics, excluding unrelated suite additions."""
    names = {'environment', 'run_cell', 'checked', 'ssh_options', 'snapshot', 'occupancy', 'wire'}
    functions = {node.name: hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
                 for node in ast.parse(run_source).body
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names}
    if set(functions) != names:
        raise ValueError('Cannot identify the archived measurement contract')
    functions['parse.py'] = hashlib.sha256(parser_source).hexdigest()
    return functions


def harness_snapshot():
    # Capture bytes once: an editor changing a file during archive creation
    # must not make its archived content disagree with the manifest hash.
    return {str(source.relative_to(REPO)): source.read_bytes()
            for source in sorted(HERE.rglob('*'))
            if source.is_file() and '__pycache__' not in source.parts}


def write_harness_archive(path, sources):
    with tarfile.open(path, 'w:gz') as archive:
        for relative, content in sorted(sources.items()):
            info = tarfile.TarInfo(relative)
            info.size = len(content)
            info.mode = 0o644
            archive.addfile(info, io.BytesIO(content))


def archived_measurement_contract(out, manifest):
    if manifest.get('measurement_contract'):
        return manifest['measurement_contract']
    # Older campaigns retained the original source archive plus per-file
    # hashes, before this explicit resume-contract field was introduced.
    with tarfile.open(out/'harness-source.tar.gz', 'r:gz') as archive:
        sources = {}
        for name in ('run.py', 'parse.py'):
            member = archive.extractfile('Experiments/gb200/'+name)
            if member is None: raise ValueError('Missing archived '+name)
            sources[name] = member.read()
            expected = manifest.get('harness_hashes', {}).get(name)
            if hashlib.sha256(sources[name]).hexdigest() != expected:
                raise ValueError('Original source archive hash mismatch: '+name)
    return measurement_contract(sources['run.py'], sources['parse.py'])


def staged_hashes(rows):
    result = {}
    for row in rows:
        relative = row['relative']
        path = Path(relative)
        digest = row['sha256']
        if path.is_absolute() or '..' in path.parts or relative in result or not re.fullmatch(r'[0-9a-f]{64}', digest):
            raise ValueError('Invalid or duplicate staged artifact: '+relative)
        result[relative] = digest
    if not result: raise ValueError('A nonempty staged manifest is required')
    return result


def verify_staged_artifacts(o, rows, local_only):
    """CPU-only hashing of files actually present, not just declared hashes."""
    expected = staged_hashes(rows)
    root = Path(o.runtime)
    actual = {relative: hashlib.sha256((root/relative).read_bytes()).hexdigest() for relative in expected}
    if actual != expected:
        raise ValueError('Local staged artifact content differs from manifest')
    verified = {'local': actual}
    if not local_only:
        code = ('import hashlib,json,pathlib; root=pathlib.Path('+repr(str(root))+'); '
                'names='+repr(sorted(expected))+'; '
                'print(json.dumps({name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}))')
        reply = checked(['ssh', *ssh_options(o), o.peer, shlex.join(['python3', '-c', code])], timeout=60)
        actual = json.loads(reply)
        if actual != expected:
            raise ValueError('Peer staged artifact content differs from manifest')
        verified['peer'] = actual
    return verified


def validate_resume(previous, current):
    """Only operational timeout/stop policy may change within a campaign."""
    if previous['cells'] != current['cells'] or previous['repeats'] != current['repeats']:
        raise ValueError('Resume would change the measurement matrix')
    stable = ('suite','seed','peer','interface','nic','gpu','cpu_base','cpu_mask','runtime','nccl_ras_enable')
    for key in stable:
        if previous['options'].get(key) != current['options'].get(key):
            raise ValueError('Resume would change '+key)
    if staged_hashes(previous.get('stage_manifest', [])) != staged_hashes(current.get('stage_manifest', [])):
        raise ValueError('Resume requires the identical staged binaries, libraries and wrappers')
    if not previous.get('measurement_contract') or previous['measurement_contract'] != current.get('measurement_contract'):
        raise ValueError('Resume would change the measurement or validation code')


def campaign_lock_path(gpu):
    return Path(f'/tmp/dissecting-gin-gb200-gpu{gpu}.lock')


def run_campaign(o, cells):
    # Acquire before creating/renaming any campaign evidence or clearing STOP;
    # keep ownership until the final status has been written.
    with campaign_lock_path(o.gpu).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out = (o.out or REPO/'results/gb200'/time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())).resolve()
        if o.resume and not (out/'manifest.json').is_file():
            raise ValueError('--resume requires an existing campaign manifest')
        if not o.resume and out.exists():
            raise FileExistsError(out)
        sources = harness_snapshot()
        prefix = str(HERE.relative_to(REPO))+'/'
        manifest = {'argv': sys.argv, 'host': socket.gethostname(), 'cells': cells,
                    'git_head': checked(['git', '-C', str(REPO), 'rev-parse', 'HEAD']).strip(),
                    'repeats': o.repeats, 'options': vars(o),
                    'harness_hashes': {Path(name).name: hashlib.sha256(content).hexdigest()
                                       for name, content in sources.items()
                                       if Path(name).parent == HERE.relative_to(REPO) and name.endswith('.py')},
                    'measurement_contract': measurement_contract(sources[prefix+'run.py'], sources[prefix+'parse.py']),
                    'stage_manifest': json.loads((Path(o.runtime)/'stage-manifest.json').read_text())}
        suffix = ''
        if o.resume:
            previous = json.loads((out/'manifest.json').read_text())
            previous['measurement_contract'] = archived_measurement_contract(out, previous)
            validate_resume(previous, manifest)
            # An interrupted invocation needs investigation; never overwrite it.
            for path in out.glob('r*'):
                if path.is_dir() and not (path/'result.json').exists():
                    raise ValueError('Incomplete cell requires investigation: '+str(path))
            suffix = '-resume-'+str(time.time_ns())
        (Path(o.runtime)/'ssh-control').mkdir(mode=0o700, exist_ok=True)
        manifest['verified_staged_hashes'] = verify_staged_artifacts(o, manifest['stage_manifest'], all(c['local'] for c in cells))
        out.mkdir(parents=True, exist_ok=o.resume)
        if o.resume:
            for name in ('STOP', 'status.json'):
                if (out/name).exists(): (out/name).rename(out/(name+suffix))
        (out/('manifest'+suffix+'.json')).write_text(json.dumps(manifest, default=str, indent=2))
        (out/('source'+suffix+'.diff')).write_text(checked(['git', '-C', str(REPO), 'diff', 'HEAD']))
        write_harness_archive(out/('harness-source'+suffix+'.tar.gz'), sources)
        completed = 0
        for rep in range(1, o.repeats+1):
            order = list(cells)
            if o.suite != 'smoke': random.Random(o.seed + rep).shuffle(order)
            for c in order:
                if STOP_REQUESTED or (out/'STOP').exists():
                    (out/'status.json').write_text(json.dumps({'complete':False,'reason':'requested_stop','completed_cells':completed}))
                    print('Stopped between cells; evidence retained.', flush=True)
                    return
                if o.resume and (out/f'r{rep:02d}-{c["name"]}'/'result.json').exists():
                    completed += 1
                    continue
                if not run_cell(o, c, rep, out) and not o.keep_going:
                    (out/'status.json').write_text(json.dumps({'complete':False,'reason':'failed_cell','completed_cells':completed+1}))
                    raise SystemExit('Cell failed; preserved evidence, stopped this campaign.')
                completed += 1
        (out/'status.json').write_text(json.dumps({'complete':True,'completed_cells':completed}))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite', choices=['smoke','oneop','fifo','load','capacity','controls','scope','ordering','placement','ucclep','payload','proxy-gpuack'], required=True)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--seed', type=int, default=20260913)
    p.add_argument('--only', default='')
    p.add_argument('--peer', default='user@192.0.2.2')
    p.add_argument('--interface', default='bond1')
    p.add_argument('--nic', default='ibp3s0')
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--cpu-base', type=int, default=8)
    p.add_argument('--cpu-mask', default='0-31')
    p.add_argument('--runtime', default='/tmp/dissecting-gin-gb200')
    p.add_argument('--nccl-ras-enable', type=int, choices=(0, 1), default=None,
                   help='Explicit NCCL RAS setting; omitted leaves the variable unset')
    p.add_argument('--timeout', type=int, default=90)
    p.add_argument('--iters', type=int)
    p.add_argument('--warmup', type=int)
    p.add_argument('--out', type=Path)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--keep-going', action='store_true')
    p.add_argument('--resume', action='store_true', help='Resume identical matrix; keep all completed cells and prior evidence')
    o = p.parse_args()
    if o.repeats < 1 or o.timeout < 1: p.error('positive repeats and timeout required')
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    cells = [c for c in matrix(o.suite) if re.search(o.only, c['name'])]
    for c in cells:
        if o.iters is not None: c['iters'] = o.iters
        if o.warmup is not None: c['warmup'] = o.warmup
    if not cells: p.error('no cells selected')
    if o.dry_run:
        print(json.dumps(cells, indent=2)); return
    run_campaign(o, cells)

if __name__ == '__main__': main()
