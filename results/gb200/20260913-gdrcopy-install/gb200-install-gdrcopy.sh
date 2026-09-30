#!/bin/bash
set -euo pipefail
[[ $(id -u) == 0 ]]
cd /tmp/gb200-gdrcopy-install
sha256sum --quiet -c SHA256SUMS
[[ $(uname -r) == 6.17.0-1026-nvidia-64k ]]
grep -q 'Open Kernel Module.*580.159.03' /proc/driver/nvidia/version
gdr_prefix=/usr/local/gdrcopy-2.5.2
[[ ! -e "$gdr_prefix" ]]
[[ ! -e /etc/systemd/system/gdrcopy.service ]]
install -d -m 0755 "$gdr_prefix/lib" "$gdr_prefix/include" "$gdr_prefix/bin"
install -m 0755 lib/libgdrapi.so.2.5 "$gdr_prefix/lib/"
ln -s libgdrapi.so.2.5 "$gdr_prefix/lib/libgdrapi.so.2"
ln -s libgdrapi.so.2 "$gdr_prefix/lib/libgdrapi.so"
install -m 0644 include/*.h "$gdr_prefix/include/"
install -m 0755 bin/gdrcopy_* "$gdr_prefix/bin/"
for gdr_exe in bin/gdrcopy_*; do
    [[ ! -e /usr/local/bin/$(basename "$gdr_exe") ]]
    ln -s "$gdr_prefix/$gdr_exe" /usr/local/bin/
done
install -m 0644 LICENSE manifest.json SHA256SUMS "$gdr_prefix/"
install -m 0755 load-driver.sh "$gdr_prefix/"
install -D -m 0644 gdrdrv.ko "/lib/modules/$(uname -r)/extra/gdrdrv.ko"
printf '%s\n' "$gdr_prefix/lib" > /etc/ld.so.conf.d/gdrcopy-2.5.2.conf
/sbin/ldconfig
/sbin/depmod -a "$(uname -r)"
/sbin/modprobe --show-depends gdrdrv
install -m 0644 gdrcopy.service /etc/systemd/system/gdrcopy.service
systemctl daemon-reload
systemctl enable --now gdrcopy.service
systemctl is-active gdrcopy.service
ls -l /dev/gdrdrv
/sbin/modinfo gdrdrv
ldconfig -p | grep gdrapi
