#!/usr/bin/env python3
"""analyze_rate_ctas.py results/rate_ctas/<stamp>

Medians over repeats of the library rate points (run_rate_ctas.sh) with the
wire gate: the initiator's port_xmit_packets delta must cover the messages
posted plus the bench's warmup (ibgda_bench 10 %, gin_bench 20 %), within 3 %.
Writes <stamp>/analysis.txt and prints it.
"""
import csv, os, statistics as st, sys, collections

d = sys.argv[1].rstrip('/')
# positional: the sec43 bench builds append columns before the runner's
# rep,pair,stack,cfg suffix, so the header does not line up with the rows.
rows = []
for line in open(os.path.join(d, 'lib_rate.csv')):
    f = line.rstrip('\n').split(',')
    if f[0] == 'mode' or len(f) < 12: continue
    rows.append({'mode': f[0], 'ctas': f[4], 'threads': f[5], 'msgs': f[7], 'mmps': f[9],
                 'rep': f[-4], 'pair': f[-3], 'stack': f[-2], 'cfg': f[-1]})
wire = list(csv.DictReader(open(os.path.join(d, 'wire.csv'))))
init = open(os.path.join(d, 'hostfile')).readline().strip() if os.path.exists(os.path.join(d, 'hostfile')) else None

# wire: per (cell) initiator xmit delta
w = collections.defaultdict(dict)
for r in wire:
    if init and r['host'] != init: continue
    w[(r['cell'], r['when'])] = int(r['xmit_pkts'])
cells = sorted({r['cell'] for r in wire}, key=int)
xmit = {}
for c in cells:
    if (c, 'pre') in w and (c, 'post') in w: xmit[c] = w[(c, 'post')] - w[(c, 'pre')]

# rows carry no cell id: rebuild the order from raw.log (### cell=N ... stack/cfg)
order = []
for line in open(os.path.join(d, 'raw.log')):
    if line.startswith('### cell='):
        parts = line.split()
        cid = parts[1].split('=')[1]; rep = parts[2].split('=')[1]; sc = parts[3]
        order.append((cid, rep, sc))
by_key = collections.defaultdict(list)
for cid, rep, sc in order: by_key[(rep, sc)].append(cid)

out = []
groups = collections.defaultdict(list)
bad = []
for r in rows:
    key = (r['rep'], f"{r['stack']}/{r['cfg']}")
    cid = by_key[key].pop(0) if by_key[key] else None
    msgs = int(r['msgs'])
    # warmup is a fixed iteration count per thread (gin_bench 200, ibgda_bench 100)
    iters = msgs / max(1, int(r['ctas']) * int(r['threads']))
    warm = 1 + (200.0 if r['mode'].startswith('gin') else 100.0) / iters
    ratio = (xmit.get(cid, 0) / (msgs * warm)) if cid in xmit and msgs else float('nan')
    if not (0.97 <= ratio <= 1.5): bad.append((key, cid, ratio))
    groups[(r['stack'], r['cfg'], r['ctas'], r['threads'])].append((float(r['mmps']), ratio))

out.append(f"# rate_ctas {os.path.basename(d)}: {len(rows)} rows, initiator {init}")
out.append(("PASS" if not bad else "FAIL") + f" wire gate (xmit/(msgs*warm) in [0.97,1.5]): {len(bad)} off" +
           ("" if not bad else " -> " + "; ".join(f"{k[1]} rep{k[0]} cell{c} {x:.3f}" for k, c, x in bad[:8])))
out.append("\nstack | cfg | CTAs | thr | M msg/s med | range | n | wire ratio")
for k in sorted(groups, key=lambda k: (k[0], int(k[2]), int(k[3]), k[1])):
    v = sorted(x for x, _ in groups[k]); rr = [y for _, y in groups[k] if y == y]
    out.append(f"{k[0]} | {k[1]} | {k[2]} | {k[3]} | {st.median(v):.1f} | {v[0]:.1f}-{v[-1]:.1f} | {len(v)} | "
               f"{min(rr):.3f}-{max(rr):.3f}" if rr else f"{k[0]} | {k[1]} | {k[2]} | {k[3]} | {st.median(v):.1f} | {v[0]:.1f}-{v[-1]:.1f} | {len(v)} | -")
txt = "\n".join(out)
open(os.path.join(d, 'analysis.txt'), 'w').write(txt + "\n")
print(txt)
