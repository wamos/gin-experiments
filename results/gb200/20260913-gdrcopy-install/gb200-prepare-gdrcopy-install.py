import hashlib,json,os,shutil,subprocess
from pathlib import Path
src=Path('/tmp/gb200-gdrcopy-2.5.2-src')
bundle=Path('/tmp/gb200-gdrcopy-install')
bundle.mkdir(exist_ok=False)
files={'src/libgdrapi.so.2.5':'lib/libgdrapi.so.2.5','src/gdrdrv/gdrdrv.ko':'gdrdrv.ko','LICENSE':'LICENSE'}
for p in (src/'include').glob('*.h'):files[str(p.relative_to(src))]='include/'+p.name
for name in ['sanity','copybw','copylat','apiperf','pplat']:files['tests/gdrcopy_'+name]='bin/gdrcopy_'+name
for name,dest in files.items():
 p=bundle/dest;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src/name,p)
(bundle/'manifest.json').write_text(json.dumps({'version':'2.5.2','source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=src,text=True).strip(),'kernel':os.uname().release,'nvidia_driver':'580.159.03','flavor':'open','build_command':"taskset -c 72-79 make -j8 CUDA=/usr/local/cuda-13.0 NVCCFLAGS='-arch=sm_100 --std=c++17' NVIDIA_SRC_DIR=/usr/src/nvidia-580.159.03/nvidia all"},indent=2)+'\n')
(bundle/'load-driver.sh').write_text('''#!/bin/bash
set -euo pipefail
/sbin/modprobe nvidia
if [[ ! -d /sys/module/gdrdrv ]]; then
    /sbin/modprobe gdrdrv use_persistent_mapping=1
fi
gdr_major=$(awk '$2 == "gdrdrv" {print $1}' /proc/devices)
[[ "$gdr_major" =~ ^[0-9]+$ ]]
if [[ ! -e /dev/gdrdrv ]]; then
    /bin/mknod -m 0666 /dev/gdrdrv c "$gdr_major" 0
fi
[[ -c /dev/gdrdrv ]]
''')
(bundle/'gdrcopy.service').write_text('''[Unit]
Description=GDRCopy GPU memory mapping driver
After=systemd-modules-load.service

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/usr/local/gdrcopy-2.5.2/load-driver.sh

[Install]
WantedBy=multi-user.target
''')
paths=sorted(p for p in bundle.rglob('*') if p.is_file())
(bundle/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(bundle))+'\n' for p in paths))
print('Prepared',len(paths),'verified install artifacts')
