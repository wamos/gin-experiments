#!/usr/bin/env python3
"""Isolated rank entry point; transport settings override inherited shells."""
import base64
import hashlib
import json
import os
from pathlib import Path
import socket
import sys

settings = json.loads(base64.urlsafe_b64decode(sys.argv[1]))
binary, args = sys.argv[2], sys.argv[3:]
env = {k: v for k, v in os.environ.items()
       if not k.startswith(('NCCL_', 'NVSHMEM_', 'ERINYES_', 'NVCC_', 'UCCL_'))
       and k not in ('LD_PRELOAD', 'CUDA_VISIBLE_DEVICES', 'LD_LIBRARY_PATH')}
env.update(settings['env'])
print('[gb200-rank] ' + json.dumps({
    'host': socket.gethostname(), 'rank': env.get('OMPI_COMM_WORLD_RANK', '0'),
    'binary': binary, 'sha256': hashlib.sha256(Path(binary).read_bytes()).hexdigest(),
    'env': settings['env'], 'cpu_mask': settings['cpu_mask'],
}, sort_keys=True), file=sys.stderr, flush=True)
cmd = ['taskset', '--cpu-list', settings['cpu_mask'], 'timeout',
       '--signal=TERM', '--kill-after=10s', str(settings['timeout']), binary, *args]
os.execvpe(cmd[0], cmd, env)
