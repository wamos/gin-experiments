#!/bin/bash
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
