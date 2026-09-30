#!/usr/bin/env python3
"""Tables for the knee runs (results/knee/<stamp>/):

  knee_rate.csv / knee_lat.csv   run_knee_mn5.sh (K1 hostmem, K3 DC, K4a depth,
                                 burst-cycling access-pattern control)
  k2_hostknee.csv / k2_serial_lat.csv   run_knee_k2_mn5.sh (host-verbs control)

Engagement rule (as in analyze_icm_s3.py): rcode 0, validate_bad 0/na, handler
CPU_with_gdrcopy; hostmem arms must additionally report nicbuf=host and DC arms
"16dci_shared0_excl16". Non-engaged cells are listed, never averaged.

Per-node rate = mean per-PE msgrate x PEs/node (4 at npes=128). Each arm is
normalized to its own series-C cell (cycle_peers=2, same offered load, same
transport/residency) so the knee position can be compared across arms whose
ceilings differ (hostmem's is ~2.3x lower). The base arm is also given per K
so hostmem/DC/burst cells can be read as a fraction of the stage-3 path at the
same active set.

Usage: venv/bin/python analyze_knee.py <stamp> [<stamp> ...]
"""
import csv, os, sys, math
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analyze_icm_s3 import fit_break, fit_at, bootstrap_break   # same model as stage 3

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results/knee")
PES_PER_NODE = 4


def engaged(r):
    if r.get("rcode") != "0" or r.get("validate_bad") not in ("0", "na"):
        return False
    if "CPU_with_gdrcopy" not in (r.get("handler") or ""):
        return False
    arm = r["arm"]
    if arm.startswith("hostmem") and r.get("nicbuf") != "host":
        return False
    if arm.startswith("dc"):   # NUM_DCI = CTAS, all exclusive
        n = r.get("ctas_cfg") or "16"
        if (r.get("dci_line") or "") != f"{n}dci_shared0_excl{n}":
            return False
    return True


def load(stamp, name):
    p = os.path.join(BASE, stamp, name)
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return list(csv.DictReader(f))


def mean(v):
    return sum(v) / len(v) if v else float("nan")


def rate_cells(rows):
    """tag -> dict(arm, K, ctx, rc, burst, depth, rep, per_node, npes, n_pes, cell_s)"""
    bad, byt = [], defaultdict(list)
    for r in rows:
        if r["mode"] != "msgrate":
            continue
        (bad if not engaged(r) else byt[r["tag"]]).append(r)
    cells = {}
    for tag, rs in byt.items():
        r0 = rs[0]
        rc = int(r0["rc_per_pe"]); K = int(r0["cycle_peers"])
        # dctsweep (K5): DC arms carry their NUM_DCT
        arm = r0["arm"] + (f"_dct{r0['num_dct']}" if r0.get("num_dct") and r0["arm"].startswith("dc") else "")
        cells[tag] = dict(arm=arm, K=K, rc=rc, ctx=rc * K, ctas_rc=(rc or int(r0["ctas_cfg"])),
                          burst=int(r0.get("burst", 0) or 0), depth=int(r0["qp_depth"]),
                          rep=int(r0["rep"]), npes=int(r0["npes"]), n_pes=len(rs),
                          per_pe=mean([float(r["mmps"]) for r in rs]),
                          cell_s=int(r0.get("cell_s", 0) or 0))
        cells[tag]["per_node"] = cells[tag]["per_pe"] * PES_PER_NODE
    return cells, bad


def arm_table(cells, arm, base_by_k):
    """One table per arm. Cells are keyed by (rc, K): the full schedule sweeps
    K at fixed RC, the rcsweep schedule sweeps RC at fixed K (=npes-1) -- in
    both, every RC level has its own K=2 control and is normalized to it."""
    cs = [c for c in cells.values() if c["arm"] == arm]
    if not cs:
        return
    byk = defaultdict(list)
    for c in cs:
        byk[(c["ctas_rc"], c["K"])].append(c)
    ctrl = {rc: mean([c["per_node"] for c in v]) for (rc, K), v in byk.items() if K == 2}
    print(f"\n== arm {arm}: burst={cs[0]['burst']} depth={cs[0]['depth']} npes={cs[0]['npes']}  "
          + "  ".join(f"ctrl[rc={rc}]={v:.1f}" for rc, v in sorted(ctrl.items())) + " M msg/s per node")
    print(f"{'rc':>4} {'K':>4} {'ctx':>5} {'per-node':>9} {'spread':>7} {'reps':>4} {'/ctrl':>6} {'/base':>6} {'cell_s':>6}")
    pts_by = {}
    for (rc, K) in sorted(byk):
        v = [c["per_node"] for c in byk[(rc, K)]]
        m = mean(v); spread = (max(v) - min(v)) / m * 100 if len(v) > 1 else 0.0
        ctx = byk[(rc, K)][0]["ctx"]
        b = base_by_k.get((rc, K))
        cr = ctrl.get(rc)
        print(f"{rc:>4} {K:>4} {ctx:>5} {m:>9.1f} {spread:>6.1f}% {len(v):>4} "
              f"{(m / cr if cr else float('nan')):>6.2f} {(m / b if b else float('nan')):>6.2f} "
              f"{mean([c['cell_s'] for c in byk[(rc, K)]]):>6.0f}")
        if K > 2 and cr:
            x = ctx if cs[0]["rc"] else rc * K      # DC: RC-equivalent active set
            pts_by[x] = [y / cr for y in v]
    if len(pts_by) >= 5:
        pts = [(x, mean(v)) for x, v in pts_by.items()]
        f = fit_break(pts)
        if f:
            c, L, slope, rss = f
            line = f"   fit (normalized to own control): break {c:.0f}, flat {math.exp(L):.2f}, slope {slope:.2f}"
            if any(len(v) > 1 for v in pts_by.values()):
                bs = bootstrap_break(pts_by, n=500)
                if bs:
                    line += f", 95% CI [{bs[int(0.025 * len(bs))]:.0f}, {bs[int(0.975 * len(bs)) - 1]:.0f}]"
            if rss > 0:
                line += f"; pinned@1344 rss x{fit_at(pts, 1344) / rss:.2f}"
            print(line)
        else:
            print("   fit: not enough points on both sides of any break")


def lat_cells(rows):
    bad, byt = [], defaultdict(list)
    for r in rows:
        if r["mode"] != "latload":
            continue
        (bad if not engaged(r) else byt[r["tag"]]).append(r)
    out = {}
    for tag, rs in byt.items():
        init = [r for r in rs if int(r["pe"]) % 2 == 0]   # even ranks initiate the probe
        r0 = rs[0]
        out[tag] = dict(arm=r0["arm"], K=int(r0["cycle_peers"]), ctx=int(r0["rc_per_pe"]) * int(r0["cycle_peers"]),
                        p50=mean([float(r["p50_ns"]) for r in init]) / 1e3,
                        p99=mean([float(r["p99_ns"]) for r in init]) / 1e3,
                        bg=mean([float(r["bg_mmps"]) for r in rs]) * PES_PER_NODE)
    return out, bad


def knee_tables(stamp):
    rows = load(stamp, "knee_rate.csv")
    if not rows:
        return
    cells, bad = rate_cells(rows)
    print(f"\n#### {stamp}: {len(cells)} engaged rate cells, {len(set(r['tag'] for r in bad))} non-engaged")
    for t in sorted(set(r["tag"] for r in bad)):
        r = [x for x in bad if x["tag"] == t][0]
        print(f"   !! {t}: rcode={r['rcode']} validate={r['validate_bad']} handler={r['handler']} nicbuf={r['nicbuf']} dci={r['dci_line']}")
    base_by_k = defaultdict(list)
    for c in cells.values():
        if c["arm"] == "base":
            base_by_k[(c["ctas_rc"], c["K"])].append(c["per_node"])
    base_by_k = {k: mean(v) for k, v in base_by_k.items()}
    arms = []
    for c in cells.values():
        if c["arm"] not in arms:
            arms.append(c["arm"])
    order = ["base", "base_b1", "base_b16", "hostmem", "hostmem_b1", "base32", "hostmem32",
             "dc", "dc_b1", "dc_b16", "depth512", "depth2048"]
    for arm in sorted(arms, key=lambda a: order.index(a) if a in order else 99):
        arm_table(cells, arm, base_by_k)
    lrows = load(stamp, "knee_lat.csv")
    if lrows:
        lc, lbad = lat_cells(lrows)
        print(f"\n== latency arm ({len(lc)} cells, {len(set(r['tag'] for r in lbad))} non-engaged): probe p50/p99 us, bg per-node M msg/s")
        for tag in sorted(lc, key=lambda t: (lc[t]["arm"], lc[t]["K"])):
            c = lc[tag]
            print(f"  {c['arm']:<11} K={c['K']:>3} ctx={c['ctx']:>5}  p50={c['p50']:>8.1f}  p99={c['p99']:>9.1f}  bg={c['bg']:>7.1f}")


def k2_tables(stamp):
    rows = load(stamp, "k2_hostknee.csv")
    if not rows:
        return
    print(f"\n#### {stamp} K2 host-verbs control: {len(rows)} rows (M msg/s, mean over reps)")
    grp = defaultdict(lambda: defaultdict(list))
    qs = set()
    for r in rows:
        key = (r["leg"], r["cq"], int(r["threads"]), int(r["post_list"]), int(r["inflight"]))
        grp[key][int(r["qps"])].append(float(r["mmps"]))
        qs.add(int(r["qps"]))
    qs = sorted(qs)
    print(f"{'leg':<7}{'cq':<15}{'T':>3}{'pl':>4}{'if':>4} " + " ".join(f"{q:>7}" for q in qs))
    for key in sorted(grp):
        leg, cq, T, pl, inf = key
        print(f"{leg:<7}{cq:<15}{T:>3}{pl:>4}{inf:>4} " +
              " ".join(f"{mean(grp[key][q]):>7.1f}" if q in grp[key] else f"{'-':>7}" for q in qs))
    lrows = load(stamp, "k2_serial_lat.csv")
    if lrows:
        print("\nserial probe (one WR outstanding, round-robin over q QPs): p50 / p99 us, mean over reps")
        g = defaultdict(lambda: defaultdict(list))
        for r in lrows:
            g[r["cq"]][int(r["qps"])].append((float(r["p50_ns"]) / 1e3, float(r["p99_ns"]) / 1e3))
        for cq in sorted(g):
            print(f"  {cq:<15} " + " ".join(f"{q}:{mean([a for a, b in g[cq][q]]):.2f}/{mean([b for a, b in g[cq][q]]):.2f}"
                                             for q in sorted(g[cq])))


if __name__ == "__main__":
    for stamp in sys.argv[1:] or sorted(os.listdir(BASE)):
        if not os.path.isdir(os.path.join(BASE, stamp)):
            continue
        knee_tables(stamp)
        k2_tables(stamp)
