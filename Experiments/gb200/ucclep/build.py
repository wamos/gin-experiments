#!/usr/bin/env python3
"""Build the pinned UCCL-EP T1 GB200 harness; never execute a GPU workload."""
import argparse
import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

COMMIT = 'a3d520e050f34dabfa5830d3d9824b58c9d8a4e0'
UPSTREAM = 'https://github.com/uccl-project/uccl.git'
INPUT_HASHES = {
    'uccl.patch': '6ac2c51053a8dfc6565439b873a8c7ca95ca0af6c0c3b2a8cd60ea07ec762ac8',
    'harness.patch': '678cb6769957d60261d6e6bdb638c5aee1041b92d7156767288a1bcc1570b862',
}
HARNESS_SHA256 = 'ad44a94f660cab9fdcfa16b4aa2fee0839aae5a7cdad626f306a9d7179a094a0'
PATCHED_HARNESS_SHA256 = 'e7c39dd9677cd115bd4ac8435dc4e45b7b076fb4585592bf0ee0cfc18e9687f3'
OBJECTS = ('proxy', 'rdma', 'common', 'uccl_proxy', 'fifo', 'cxi_transport', 'adaptive_sleeper')
CLEAR_ENV = {
    'LD_PRELOAD', 'LD_AUDIT', 'LD_LIBRARY_PATH', 'CFLAGS', 'CXXFLAGS', 'CPPFLAGS',
    'LDFLAGS', 'CPATH', 'CPLUS_INCLUDE_PATH', 'C_INCLUDE_PATH', 'LIBRARY_PATH',
    'COMPILER_PATH', 'GCC_EXEC_PREFIX', 'CC', 'CXX', 'CUDAHOSTCXX', 'CUDACXX',
    'OMPI_CC', 'OMPI_CXX', 'MPICH_CC', 'MPICH_CXX',
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_hash(path, expected):
    actual = digest(path)
    if actual != expected:
        raise RuntimeError(f'Unexpected source hash: {path}: {actual}; expected {expected}')


def cpu_set(spec):
    result = set()
    for part in spec.split(','):
        ends = part.split('-')
        if len(ends) == 1:
            result.add(int(ends[0]))
        elif len(ends) == 2 and int(ends[0]) <= int(ends[1]):
            result.update(range(int(ends[0]), int(ends[1]) + 1))
        else:
            raise ValueError(f'Invalid CPU range: {part}')
    if not result or min(result) < 0:
        raise ValueError('CPU set must be nonempty and nonnegative')
    return result


def executable(name):
    found = shutil.which(str(name))
    if not found:
        raise RuntimeError(f'Required executable missing: {name}')
    return str(Path(found).absolute())


def manifest(path, files, base=None):
    paths = sorted(set(Path(p) for p in files if Path(p).is_file()))
    path.write_text(''.join(f'{digest(p)}  {p.relative_to(base) if base else p}\n' for p in paths))


def main():
    recipe = Path(__file__).resolve().parent
    repo = recipe.parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='New output directory; existing paths are rejected')
    parser.add_argument('--uccl-source', default=UPSTREAM,
                        help='Upstream URL or local Git checkout containing the pinned commit')
    parser.add_argument('--cuda', type=Path, help='CUDA toolkit root; defaults to CUDA_HOME or CUDA 13.0')
    parser.add_argument('--mpi-root', type=Path, help='OpenMPI prefix with include/ and lib/')
    parser.add_argument('--mpicxx', default='mpicxx', help='OpenMPI wrapper used for path discovery')
    parser.add_argument('--cxx', default='g++', help='Host compiler executable')
    parser.add_argument('--cpus', default='72-87', help='Compile CPU set, intersected with current affinity')
    parser.add_argument('--jobs', type=int, default=3, help='Parallel host compile processes')
    args = parser.parse_args()
    if Path(args.uccl_source).expanduser().exists():
        args.uccl_source = str(Path(args.uccl_source).expanduser().resolve())
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    env = {k: v for k, v in os.environ.items()
           if k not in CLEAR_ENV and not k.startswith(('NVCC_', 'ERINYES_'))}
    if not hasattr(os, 'sched_setaffinity'):
        raise RuntimeError('Linux CPU affinity is required for this GB200 build recipe')
    cpus = sorted(cpu_set(args.cpus) & os.sched_getaffinity(0))
    if not cpus:
        raise RuntimeError(f'No permitted CPUs in {args.cpus}; supply an explicit --cpus mask')
    os.sched_setaffinity(0, cpus)
    for name, expected in INPUT_HASHES.items():
        check_hash(recipe / name, expected)
    harness = repo / 'Experiments/ucclep_bench.cu'
    check_hash(harness, HARNESS_SHA256)
    cuda = args.cuda or Path(os.environ.get('CUDA_HOME', '/usr/local/cuda-13.0'))
    if not (cuda / 'bin/nvcc').is_file() and args.cuda is None and 'CUDA_HOME' not in os.environ:
        cuda = Path(executable('nvcc')).resolve().parents[1]
    cuda = cuda.resolve()
    nvcc = executable(cuda / 'bin/nvcc')
    cuobjdump = executable(cuda / 'bin/cuobjdump')
    cxx, git, ldd = executable(args.cxx), executable('git'), executable('ldd')
    if not (cuda / 'include/cuda_runtime.h').is_file() or not (cuda / 'lib64').is_dir():
        raise RuntimeError(f'CUDA include/lib64 layout missing under {cuda}')
    if args.out:
        out = args.out.expanduser().absolute()
        out.mkdir(parents=True, exist_ok=False)
    else:
        parent = repo / 'build/gb200'
        parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        out = Path(tempfile.mkdtemp(prefix=f'ucclep-T1-{stamp}.', dir=parent))
    logs = out / 'logs'
    logs.mkdir()
    commands = out / 'commands'
    commands.mkdir()
    source = out / 'source'
    source.mkdir()
    uccl = source / 'uccl'
    objects = out / 'objects'
    objects.mkdir()
    for name in ('build.py', 'uccl.patch', 'harness.patch'):
        shutil.copy2(recipe / name, out / name)
    provenance = {
        'upstream_url_or_path': args.uccl_source, 'upstream_commit': COMMIT,
        'invocation': sys.argv, 'repo': str(repo), 'output': str(out),
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'compile_cpus_requested': args.cpus, 'compile_cpus': cpus,
        'removed_environment_keys': sorted(set(os.environ) - set(env)),
        'worker_threads': 1, 'channels_per_worker': 8, 'cuda_architecture': 'sm_100',
        'ipc': 'unique prefix plus PID; EEXIST rejected; one rank per node only',
        'gpu_execution': False, 'status': 'building',
    }

    def save_provenance():
        (out / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')

    def run(name, command, cwd=None):
        command = [str(x) for x in command]
        (commands / f'{name}.json').write_text(json.dumps(
            {'argv': command, 'cwd': str(cwd or out)}, indent=2) + '\n')
        (commands / f'{name}.command').write_text(shlex.join(command) + '\n')
        completed = subprocess.run(command, cwd=cwd or out, env=env,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        (logs / f'{name}.log').write_bytes(completed.stdout)
        (logs / f'{name}.stderr.log').write_bytes(completed.stderr)
        if completed.returncode:
            raise RuntimeError(f'{name} failed ({completed.returncode}); see {logs / name}.log and .stderr.log')
        return completed.stdout.decode(errors='replace').strip()

    save_provenance()
    print(f'CPU-only build output: {out}', flush=True)
    try:
        provenance['compiler_versions'] = {
            'cxx': run('cxx-version', [cxx, '--version']),
            'nvcc': run('nvcc-version', [nvcc, '--version']),
        }
        if args.mpi_root:
            mpi = args.mpi_root.resolve()
            includes, libdirs = [mpi / 'include'], [mpi / 'lib']
        else:
            wrapper = executable(args.mpicxx)
            includes = [Path(p) for p in shlex.split(run('mpi-includes', [wrapper, '--showme:incdirs']))]
            libdirs = [Path(p) for p in shlex.split(run('mpi-libdirs', [wrapper, '--showme:libdirs']))]
            provenance['compiler_versions']['mpicxx'] = run('mpi-version', [wrapper, '--showme:version'])
        if not includes or not libdirs or any(not p.is_dir() for p in includes + libdirs):
            raise RuntimeError('OpenMPI include/library path discovery failed; use --mpi-root')
        run('uccl-init', [git, 'init', str(uccl)])
        run('uccl-remote', [git, '-C', uccl, 'remote', 'add', 'origin', args.uccl_source])
        run('uccl-fetch', [git, '-C', uccl, 'fetch', '--depth=1', 'origin', COMMIT])
        run('uccl-checkout', [git, '-C', uccl, 'checkout', '--detach', 'FETCH_HEAD'])
        actual = run('uccl-revision', [git, '-C', uccl, 'rev-parse', 'HEAD'])
        if actual != COMMIT:
            raise RuntimeError(f'Upstream commit mismatch: {actual}')
        run('uccl-patch-check', [git, '-C', uccl, 'apply', '--check', out / 'uccl.patch'])
        run('uccl-patch', [git, '-C', uccl, 'apply', out / 'uccl.patch'])
        benchmark = source / 'benchmark'
        (benchmark / 'Experiments').mkdir(parents=True)
        patched_harness = benchmark / 'Experiments/ucclep_bench.cu'
        shutil.copy2(harness, patched_harness)
        # Standalone Git directory confines patch application even when out is inside the repo.
        run('harness-init', [git, 'init', str(benchmark)])
        run('harness-patch-check', [git, '-C', benchmark, 'apply', '--check', out / 'harness.patch'])
        run('harness-patch', [git, '-C', benchmark, 'apply', out / 'harness.patch'])
        check_hash(patched_harness, PATCHED_HARNESS_SHA256)
        ep = uccl / 'ep'
        common = ['-O3', '-std=c++17', '-DUSE_DMABUF', '-DkNumProxyThs=1',
                  '-DUCCL_BENCH_ISOLATED_BARRIERS', f'-I{ep}/include', f'-I{uccl}/include',
                  *[f'-I{p}' for p in includes], f'-I{cuda}/include']

        def host_object(name):
            suffix = 'cc' if name == 'adaptive_sleeper' else 'cpp'
            run(name, [cxx, *common, '-Wno-interference-size', '-Wno-unused-function',
                       '-fPIC', '-pthread', '-c', ep / f'src/{name}.{suffix}',
                       '-o', objects / f'{name}.o'])
            print(f'{name}: compiled', flush=True)

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(host_object, name) for name in OBJECTS]
            # Retrieve every worker result before reporting a failed compilation.
            failures = []
            for future in futures:
                try:
                    future.result()
                except Exception as error:
                    failures.append(str(error))
            if failures:
                raise RuntimeError('\n'.join(failures))
        run('harness', [nvcc, '-arch=sm_100', '-ccbin', cxx, *common,
                        '--expt-relaxed-constexpr', '-Xcompiler', '-pthread -Wno-interference-size',
                        '-c', patched_harness, '-o', objects / 'ucclep_bench.o'])
        binary = out / 'ucclep_bench_T1'
        run('link', [cxx, '-o', binary, *[objects / f'{name}.o' for name in OBJECTS],
                     objects / 'ucclep_bench.o', *[f'-L{p}' for p in libdirs], '-lmpi',
                     f'-L{cuda}/lib64', '-lcudart', '-lcuda', '-libverbs', '-lnuma', '-lpthread'])
        runtime = run('runtime-libraries', [ldd, binary])
        if 'not found' in runtime:
            raise RuntimeError('A runtime dependency is missing; see runtime-libraries.log')
        run('device-sass', [cuobjdump, '--dump-sass', binary])
        tracked = run('uccl-tracked-files', [git, '-C', uccl, 'ls-files']).splitlines()
        manifest(out / 'source.sha256', [uccl / p for p in tracked] + [patched_harness], out)
        manifest(out / 'compiler-binaries.sha256', [Path(cxx), Path(nvcc), Path(cuobjdump),
                 *[cuda / 'bin' / p for p in ('ptxas', 'cudafe++', 'nvlink', 'fatbinary')],
                 cuda / 'nvvm/bin/cicc'])
        dependencies = [Path(m.group(1)) for line in runtime.splitlines()
                        if (m := re.search(r'(?:=> )?(/\S+) \(', line))]
        manifest(out / 'runtime-libraries.sha256', dependencies)
        provenance.update(status='complete', completed_utc=datetime.now(timezone.utc).isoformat(),
                          binary_sha256=digest(binary), patched_harness_sha256=digest(patched_harness))
        save_provenance()
        manifest(out / 'artifacts.sha256', [binary, out / 'build.py', out / 'uccl.patch',
                 out / 'harness.patch', out / 'provenance.json', *commands.iterdir(), *logs.iterdir()], out)
        print(f'Build complete: {binary}\nSHA256 {digest(binary)}\nNo GPU workloads executed.', flush=True)
    except Exception as error:
        provenance.update(status='failed', error=str(error))
        save_provenance()
        raise


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, ValueError, FileExistsError, FileNotFoundError) as error:
        sys.exit(f'Build failed: {error}')
