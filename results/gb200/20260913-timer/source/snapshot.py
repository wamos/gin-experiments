#!/usr/bin/env python3
"""Read-only occupancy, clocks and physical NIC counters (data units: 4 B)."""
import json
import argparse
from pathlib import Path
import socket
import subprocess
import time

def command(args):
    p = subprocess.run(args, capture_output=True, text=True, timeout=15)
    return {'rc': p.returncode, 'stdout': p.stdout, 'stderr': p.stderr}

parser = argparse.ArgumentParser()
parser.add_argument('--nic', help='Capture a selected NIC; omit for full inventory')
opts = parser.parse_args()
ports = {}
for nic in Path('/sys/class/infiniband').iterdir():
    if opts.nic and nic.name != opts.nic: continue
    for port in (nic / 'ports').iterdir():
        counters = {}
        for f in (port / 'counters').iterdir():
            try:
                counters[f.name] = int(f.read_text().strip())
            except (OSError, ValueError):
                pass
        ports[f'{nic.name}:{port.name}'] = {'counters': counters,
            'rate': (port / 'rate').read_text().strip(),
            'link_layer': (port / 'link_layer').read_text().strip(),
            'numa_node': (nic / 'device/numa_node').read_text().strip()}
print(json.dumps({'host': socket.gethostname(), 'time_ns': time.time_ns(), 'ports': ports,
    'gpus': command(['nvidia-smi', '--query-gpu=index,uuid,pci.bus_id,utilization.gpu,memory.used,clocks.sm,clocks.mem,power.draw,temperature.gpu', '--format=csv,noheader,nounits']),
    'processes': command(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory', '--format=csv,noheader,nounits'])}))
