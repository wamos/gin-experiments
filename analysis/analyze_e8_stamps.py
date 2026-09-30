#!/usr/bin/env python3
"""analyze_e8_stamps.py <stamp> [<stamp> ...]

E8 (inline vs pointer across payload sizes) medians. Each stamp is one pass
(run_e8.sh has no repeat loop); several stamps are pooled as repeats: the
per-stamp p50 is taken first, then the median over stamps, so a stamp is one
repeat. Prints issue / put+completion per (payload, inline) and the batched
rate cells, and the inline-minus-pointer delta.
"""
import csv, os, statistics as st, sys, collections

stamps = sys.argv[1:]
lat = collections.defaultdict(lambda: collections.defaultdict(list))   # (mode,inline,bytes) -> stamp -> ns
rate = collections.defaultdict(lambda: collections.defaultdict(list))  # (cfg,inline,bytes) -> stamp -> mops
for s in stamps:
    d = f"results/e8_inline/{s}"
    for r in csv.DictReader(open(os.path.join(d, 'e8_lat.csv'))):
        if r['iter'] == '0': continue
        lat[(r['mode'], r['inline'], int(r['bytes']))][s].append(int(r['dev_ns']))
    for r in csv.DictReader(open(os.path.join(d, 'e8_rate.csv'))):
        rate[(r.get('cfg', ''), r['inline'], int(r['bytes']))][s].append(float(r['mops']))

def med(dd): return st.median(st.median(v) for v in dd.values())
print(f"# E8 stamps: {' '.join(stamps)}  (n = {len(stamps)} passes)")
print("mode | bytes | inline p50 us | pointer p50 us | inline - pointer")
for mode in ['issue', 'lat']:
    for b in sorted({k[2] for k in lat if k[0] == mode}):
        vi = lat.get((mode, '1', b)); vp = lat.get((mode, '0', b))
        mi = med(vi) / 1000 if vi else float('nan'); mp = med(vp) / 1000 if vp else float('nan')
        print(f"{mode} | {b} | {mi:.2f} | {mp:.2f} | {mi - mp:+.2f}")
print("\nrate cfg | bytes | inline M msg/s | pointer M msg/s")
for cfg in sorted({k[0] for k in rate}):
    for b in sorted({k[2] for k in rate if k[0] == cfg}):
        vi = rate.get((cfg, '1', b)); vp = rate.get((cfg, '0', b))
        print(f"{cfg} | {b} | {med(vi) if vi else float('nan'):.2f} | {med(vp) if vp else float('nan'):.2f}")
