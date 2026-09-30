#!/usr/bin/env python3
"""Tables for axis ICM (campaign A2) on MN5: the active-context knee search.

Reads results/axisICM_mn5/<stamp>/ and prints:
  stage 1a  rate vs active QPs (= #CTAs = RC/PE), per NIC-handler backend
  stage 1b  rate vs RC at a fixed 16x256 grid, map-by-warp (active = min(128, RC))
  stage 1p  rtt-probe p50/p99 vs co-scaled background CTAs
  stage 2   aggregate + per-PE rate and probe latency vs npes, full vs 2-peer
            control, per RC_PER_PE
  wire      bytes/message from port_xmit_data deltas (sanity: IB 8 B WRITE
            ~48 B + inter-PE variation; flags any point whose counters are off)

Engagement rule: rows whose handler column is not the expected backend, whose
validate_bad != 0, or whose rcode != 0 are listed under DISCARDED, not averaged.
"""
import csv, glob, os, re, sys
from collections import defaultdict

STAMP_DIRS = sorted(glob.glob(os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "results/axisICM_mn5/*"))) or sys.exit("no results/axisICM_mn5/<stamp>")


def rows(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [r for r in csv.DictReader(f)]


def ok(r, expect_handler=None):
    if r.get("rcode") not in ("0", None): return False
    if r.get("validate_bad") not in ("0", "na", None): return False
    if expect_handler and expect_handler not in (r.get("handler") or ""): return False
    return True


def f(r, k):
    try: return float(r[k])
    except (KeyError, TypeError, ValueError): return float("nan")


def xmit_delta(out, tag, host=None):
    """bytes on the wire between <tag>_pre and _post snapshots (all hosts,
    device mlx5_* summed per host; stage-1 files have one line, stage-2 four).
    Handles both layouts: per-host files ctr_<host>_<tag>_{pre,post}.txt and
    the XL single file ctr_<tag>_{pre,post}.txt with hostname-prefixed lines."""
    single = os.path.join(out, f"ctr_{tag}_pre.txt")
    if os.path.exists(single):
        tot = {}
        def parse(p):
            d = defaultdict(int)
            for line in open(p):
                parts = line.split()
                if len(parts) < 3: continue
                h = parts[0]
                m = re.search(r"xmit=(\d+)", line)
                if m: d[h] += int(m.group(1))
            return d
        try:
            a, b = parse(single), parse(single.replace("_pre.txt", "_post.txt"))
            for h in b:
                if host and h != host: continue
                tot[h] = (b[h] - a.get(h, 0)) * 4
        except FileNotFoundError:
            pass
        return tot
    tot = {}
    for pre in glob.glob(os.path.join(out, f"ctr_*_{tag}_pre.txt")):
        post = pre.replace("_pre.txt", "_post.txt")
        h = re.search(r"ctr_(.+?)_" + re.escape(tag), os.path.basename(pre)).group(1)
        if host and h != host: continue
        def parse(p):
            d = {}
            for line in open(p):
                dev = line.split(":")[0].strip() if ":" in line else "dev"
                for m in re.finditer(r"(port_)?xmit(_data)?=(\d+)", line):
                    d[dev] = d.get(dev, 0) + int(m.group(3))
            return d
        try:
            a, b = parse(pre), parse(post)
            tot[h] = sum((b[k] - a.get(k, 0)) * 4 for k in b)  # lanes: x4 octets
        except FileNotFoundError:
            pass
    return tot


for out in STAMP_DIRS:
    stamp = os.path.basename(out)
    print(f"\n{'='*74}\n=== {stamp} ===  ({out})")

    a = rows(os.path.join(out, "axisICM_a.csv"))
    if a:
        print("\n-- stage 1a: 8 B msgrate vs active QPs (= CTAs = RC/PE), per backend")
        print(f"{'active':>7} {'gdrcopy M/s':>12} {'%peak':>6} {'hostmem M/s':>12} {'%peak':>6}  wire B/msg")
        by = defaultdict(dict)
        for r in a:
            if not ok(r): continue
            by[int(f(r, 'ctas'))][r['handler']] = r
        peak = {h: max(f(r[h], 'mmps') for r in by.values() if h in r)
                for h in ("CPU_with_gdrcopy", "CPU_with_host_memory")}
        for n in sorted(by):
            g, m = by[n].get("CPU_with_gdrcopy"), by[n].get("CPU_with_host_memory")
            wl = xmit_delta(out, f"a_cpu_{n}")
            drv = max(wl.values()) if wl else float("nan")
            bpm = drv / f(g, 'msgs') if g else float("nan")
            print(f"{n:>7}"
                  f" {f(g,'mmps') if g else float('nan'):>12.1f}"
                  f" {100*f(g,'mmps')/peak['CPU_with_gdrcopy'] if g else float('nan'):>6.1f}"
                  f" {f(m,'mmps') if m else float('nan'):>12.1f}"
                  f" {100*f(m,'mmps')/peak['CPU_with_host_memory'] if m else float('nan'):>6.1f}"
                  f"  {bpm:>8.1f}")

    b = rows(os.path.join(out, "axisICM_b.csv"))
    if b:
        print("\n-- stage 1b: fixed 16x256 grid, map-by-warp, RC swept (active=min(128,RC))")
        print(f"{'RC/PE':>6} {'active':>7} {'M msg/s':>10} {'sm_mhz':>7}")
        for r in b:
            if not ok(r): continue
            rc = int(f(r, 'rc_per_pe'))
            print(f"{rc:>6} {min(128, rc):>7} {f(r,'mmps'):>10.1f} {f(r,'sm_mhz'):>7.0f}")

    p = rows(os.path.join(out, "axisICM_p.csv"))
    if p:
        print("\n-- stage 1p: rtt probe vs co-scaled background CTAs (active QPs ~= bg)")
        print(f"{'bg_ctas':>8} {'p50 us':>8} {'p99 us':>8} {'bg M/s':>8}")
        for r in p:
            if not ok(r): continue
            print(f"{int(f(r,'bg_ctas')):>8} {f(r,'p50_ns')/1e3:>8.1f}"
                  f" {f(r,'p99_ns')/1e3:>8.1f} {f(r,'bg_mmps'):>8.1f}")

    s2r = rows(os.path.join(out, "axisICM_s2_rate.csv"))
    if s2r:
        print("\n-- stage 2 rate: destination cycling, per (npes, RC), full vs 2-peer ctl")
        print("   active contexts/NIC ~= RC x cycle_peers")
        print(f"{'npes':>5} {'RC':>4} {'cycle':>6} {'ctx/NIC':>8} {'aggregate M/s':>14}"
              f" {'per-PE M/s':>11} {'PEs':>4}")
        grp = defaultdict(list)
        for r in s2r:
            if not ok(r): continue
            grp[(int(f(r,'npes')), int(f(r,'rc_per_pe')), int(f(r,'cycle_peers')))].append(r)
        for k in sorted(grp):
            np_, rc, cyc = k
            rates = [f(r, 'mmps') for r in grp[k]]
            print(f"{np_:>5} {rc:>4} {cyc:>6} {rc*cyc:>8} {sum(rates):>14.1f}"
                  f" {sum(rates)/len(rates):>11.1f} {len(rates):>4}")

    s2l = rows(os.path.join(out, "axisICM_s2_lat.csv"))
    if s2l:
        print("\n-- stage 2 latency: pairwise rtt probe under cycling background")
        print(f"{'npes':>5} {'RC':>4} {'cycle':>6} {'ctx/NIC':>8} {'p50 us':>8}"
              f" {'p99 us':>8} {'bg per-PE M/s':>14}")
        grp = defaultdict(list)
        for r in s2l:
            if not ok(r): continue
            grp[(int(f(r,'npes')), int(f(r,'rc_per_pe')), int(f(r,'cycle_peers')))].append(r)
        for k in sorted(grp):
            np_, rc, cyc = k
            probes = [r for r in grp[k] if f(r, 'p50_ns') > 0]
            bgs = [f(r, 'bg_mmps') for r in grp[k] if f(r, 'bg_mmps') > 0]
            p50 = sorted(f(r, 'p50_ns') for r in probes)[len(probes)//2] if probes else float('nan')
            p99 = max(f(r, 'p99_ns') for r in probes) if probes else float('nan')
            print(f"{np_:>5} {rc:>4} {cyc:>6} {rc*cyc:>8} {p50/1e3:>8.1f}"
                  f" {p99/1e3:>8.1f} {sum(bgs)/len(bgs) if bgs else float('nan'):>14.1f}")

    bad = []
    for name in ("axisICM_a", "axisICM_b", "axisICM_p", "axisICM_s2_rate", "axisICM_s2_lat"):
        for r in rows(os.path.join(out, name + ".csv")):
            if not ok(r):
                bad.append((name, r.get('tag'), r.get('handler'),
                            r.get('validate_bad'), r.get('rcode')))
    if bad:
        print("\n-- DISCARDED (engagement/validation/rc failures):")
        for t in bad:
            print("  ", t)
