#!/usr/bin/env python3
"""analyze_sec432.py --stamp <results/sec432_validation/STAMP> [--tags core,kib7,...]

Reads <stamp>/raw/<tag>_<leg>_p<pass>.csv (run_sec432.sh, seamv2.cuh rows) and
writes <stamp>/analysis/:
  cells.csv        one row per launch cell with every gate evaluated
  validation.md    gate failures and the traffic reconciliation summary
  paired.csv       within-pass throughput ratios (ms_ref / ms_var, median of the
                   15 timed launches) for every comparison, per pass, with
                   median/min/max over passes, the control bound and a verdict
  controls.csv     noise bounds: nev=0 same-binary controls per (impl, flavor,
                   opt, caller, bytes) and the pass spread
  old_vs_new.csv   earlier fig19 / r2_seam cells beside the new ones
  pc.csv           producer/consumer rows (if any), hash validation

Comparisons (reference -> variant; ratio < 1 = variant slower):
  dormant/absent     compiled-path (resident) cost
  empty/dormant      scheduled branch + warp sync + instrumentation, no network
  active/empty       executing communication
  wait/active        waiting (matched signaling for mini-proxy)
  active/dormant     the comparison used in r2_seam
  wait/absent, active/absent, dormant/absent: fig19's loss axis
  active_sig64/active  mini-proxy original vs matched signaling (policy label)
  absent_split<k>/absent  occupancy control (same work, k back-to-back sub-launches)
  dormant/absent_split<k> residency attribution
  flavor and opt pairs: lean vs inst, O2 vs O3 for the same state.
Verdict per comparison: RESOLVED when every pass lies beyond the bound
(max of the nev=0 control deviation for that series and 0.002) on the same side
of 1; UNRESOLVED otherwise.
"""
import argparse, collections, csv, glob, math, os, re, statistics as st, sys

ap = argparse.ArgumentParser()
ap.add_argument("--stamp", required=True)
ap.add_argument("--tags", default="")
ap.add_argument("--old", default=None, help="earlier r2_seam dir (regcost_review)")
ap.add_argument("--fig19", default=None, help="earlier fig19_kernelcost.csv to compare against (optional)")
ap.add_argument("--nic-slack", type=int, default=0, help="extra packets allowed beyond the idle bound")
a = ap.parse_args()
OUT = os.path.join(a.stamp, "analysis")
os.makedirs(OUT, exist_ok=True)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OLD = a.old or os.path.join(ROOT, "results/regcost_review/20260913T173550Z/r2_seam")
FIG19 = a.fig19
tags = set(filter(None, a.tags.split(",")))

INTCOLS = {"pass", "cell", "nlive", "tpb", "grid", "split", "regs", "lmem_bytes", "blocks_theor", "peak_blocks",
           "bytes", "nev", "iters", "warm_n", "warm_stable"}
rows, cfgs, pcs = [], {}, []
for fn in sorted(glob.glob(os.path.join(a.stamp, "raw", "*_p*.csv"))):
    base = os.path.basename(fn)
    m = re.match(r"(.+?)_(\w+?_(?:inst|lean)_O\d)(?:_(\w+))?_p(\d+)\.csv$", base)
    if not m:
        continue
    tag, leg, sub, p = m.group(1), m.group(2), m.group(3) or "", int(m.group(4))
    if tags and tag not in tags:
        continue
    hdr = pchdr = None
    for line in open(fn):
        line = line.rstrip("\n")
        if line.startswith("seam2cfg,"):
            cfgs[(tag, leg, sub, p)] = dict(kv.split("=", 1) for kv in line.split(",")[1:] if "=" in kv)
        elif line.startswith("seam2,impl,"):
            hdr = line.split(",")
        elif line.startswith("seam2,") and hdr:
            r = dict(zip(hdr, line.split(",")))
            for k in INTCOLS:
                r[k] = int(r[k])
            for k in list(r):
                if k.endswith(("_t", "_r")) or k.startswith(("rep_", "exp_")):
                    try: r[k] = int(r[k])
                    except ValueError: pass
            r["tag"], r["leg"], r["sub"] = tag, leg, sub
            # Separately compiled (372r) and inlined (372i) NVSHMEM are different series; keying both
            # as "nvshmem" would let one build overwrite the other in every paired comparison.
            if r["impl"] == "nvshmem":
                r["impl"] = "nvshmem_rdc" if r["build"].startswith("372r") else "nvshmem_inl"
            r["opt"] = leg.rsplit("_", 1)[1]
            r["ms"] = [float(x) for x in r["ms_per_launch"].split(";") if x]
            r["warm"] = [float(x) for x in r["warm_ms"].split(";") if x]
            r["msmed"] = st.median(r["ms"]) if r["ms"] else float("nan")
            r["series"] = (tag, sub, r["impl"], r["flavor"], r["opt"])
            r["drain_posts"] = int(cfgs.get((tag, leg, sub, p), {}).get("drain_posts", 0))
            r["sstate"] = r["state"] if r["split"] == 1 else f"absent_split{r['split']}"
            rows.append(r)
        elif line.startswith("pc,impl,"):
            pchdr = line.split(",")
        elif line.startswith("pc,") and pchdr:
            q = dict(zip(pchdr, line.split(","))); q["tag"], q["leg"], q["pass"] = tag, leg, p
            pcs.append(q)
if not rows and not pcs:
    print("no rows"); sys.exit(1)
print(f"[sec432] {len(rows)} cell rows, {len(pcs)} pc rows")

SENDING = {"active", "wait", "active_sig64"}
def ppm(b): return max(1, math.ceil(b / 4096))

# ---- idle traffic bound per series: packets seen in non-sending cells ----
idle = collections.defaultdict(list)
for r in rows:
    if r["state"] not in SENDING:
        for k in ("nic0_ixpk_t", "nic0_trpk_t"):
            if isinstance(r[k], int) and r[k] >= 0:
                idle[(r["impl"], k)].append(r[k])
IDLE = {k: max(v) for k, v in idle.items()}

hash_ref = collections.defaultdict(set)
for r in rows:
    hash_ref[(r["caller"], r["nev"])].add(r["work_hash"])

gate_fail = collections.Counter()
for r in rows:
    g = []
    send = r["state"] in SENDING
    if not r["warm_stable"]: g.append("warmup_unstable")
    if len(r["ms"]) != r["iters"] or not r["ms"]: g.append("timings_missing")
    if len(hash_ref[(r["caller"], r["nev"])]) != 1: g.append("work_hash_differs_across_cells")
    if r["replica_hash"] not in ("0000000000000000", r["work_hash"]) and r["nev"] > 0 and r["state"] != "absent":
        g.append("replica_hash_differs")
    exp_t = r["exp_msgs_t"] + (r["drain_posts"] if send else 0)
    exp_r = r["exp_msgs_r"] + (r["drain_posts"] if send and r["nev"] > 0 else 0)
    if r["acct_posted_t"] >= 0:
        if r["acct_posted_t"] != exp_t: g.append(f"acct_posted_t {r['acct_posted_t']}!={exp_t}")
        if r["acct_completed_t"] != r["acct_posted_t"]: g.append("acct_completed_t!=posted")
        if r["acct_err_t"] not in (0, -1): g.append("acct_errors_t")
        if r["impl"] == "mproxy" and r["acct_aux1_t"] >= 0 and (r["acct_aux1_t"] != exp_t or r["acct_aux2_t"] != exp_t):
            g.append(f"proxy_worker_t {r['acct_aux1_t']}/{r['acct_aux2_t']}!={exp_t}")
    if r["state"] != "absent" and r["nev"] > 0 and r["acct_posted_r"] >= 0:
        if r["acct_posted_r"] != exp_r: g.append(f"acct_posted_r {r['acct_posted_r']}!={exp_r}")
        if r["acct_completed_r"] != r["acct_posted_r"]: g.append("acct_completed_r!=posted")
    # port counters: initiator xmit and target rcv on the first NIC
    pk = r["exp_msgs_t"] * ppm(r["bytes"]) + (r["drain_posts"] if send else 0)
    for k in ("nic0_ixpk_t", "nic0_trpk_t"):
        v = r[k]
        if isinstance(v, int) and v >= 0:
            bound = IDLE.get((r["impl"], k), 0) + a.nic_slack
            if v < pk or v > pk + bound:
                g.append(f"{k} {v} not in [{pk},{pk + bound}]")
    if r["state"] != "absent" and r["nev"] > 0 and r["rep_checked"] >= 0:
        nw = max(1, r["bytes"] // 8)
        if send:
            if r["rep_bad"] != 0 or r["rep_present"] != r["exp_msgs_r"] * nw or r["rep_checked"] != r["exp_msgs_r"] * nw:
                g.append(f"replica bad={r['rep_bad']} present={r['rep_present']} checked={r['rep_checked']}")
            pkr = r["exp_msgs_r"] * ppm(r["bytes"]) + r["drain_posts"]
            if isinstance(r["nic0_ixpk_r"], int) and r["nic0_ixpk_r"] >= 0 and r["nic0_ixpk_r"] < pkr:
                g.append(f"nic0_ixpk_r {r['nic0_ixpk_r']}<{pkr}")
        elif r["rep_present"] != 0:
            g.append(f"replica non-sending state wrote {r['rep_present']} stamped words")
    if isinstance(r["nicx_ipk_t"], int) and r["nicx_ipk_t"] > 1000: g.append(f"other_nic_traffic_i {r['nicx_ipk_t']}")
    if isinstance(r["nicx_tpk_t"], int) and r["nicx_tpk_t"] > 1000: g.append(f"other_nic_traffic_t {r['nicx_tpk_t']}")
    if r["sm_mhz_pre"] and float(r["sm_mhz_pre"]) < 1500: g.append(f"sm_clock_low {r['sm_mhz_pre']}")
    r["gates"] = g
    r["valid"] = int(not g)
    for x in g:
        gate_fail[re.sub(r"[\d\[\],=!<>]+.*", "", x).strip()] += 1

with open(os.path.join(OUT, "cells.csv"), "w", newline="") as f:
    keys = ["tag", "sub", "impl", "build", "flavor", "opt", "pass", "cell", "caller", "nlive", "bytes", "nev", "sstate",
            "split", "regs", "blocks_theor", "peak_blocks", "iters", "warm_n", "warm_stable", "msmed", "batch_kernel_ms",
            "batch_drain_ms", "post_ns_p50", "post_ns_p90", "spins_max", "work_hash", "exp_msgs_t", "acct_posted_t",
            "acct_completed_t", "nic0_ixpk_t", "nic0_trpk_t", "nicx_ipk_t", "nicx_tpk_t", "exp_msgs_r", "acct_posted_r",
            "rep_checked", "rep_bad", "rep_present", "sm_mhz_pre", "sm_mhz_post", "utc", "valid", "gates", "ms_per_launch"]
    w = csv.writer(f); w.writerow(keys)
    for r in rows:
        w.writerow([";".join(r[k]) if k == "gates" else (f"{r[k]:.4f}" if k == "msmed" else r[k]) for k in keys])

# ---- paired comparisons ----
by = {}
for r in rows:
    by[(r["series"], r["caller"], r["bytes"], r["nev"], r["sstate"], r["pass"])] = r
def ratio(series, caller, b, nev, ref, var, p, field="msmed", series_var=None):
    x = by.get((series, caller, b, nev, ref, p)); y = by.get((series_var or series, caller, b, nev, var, p))
    if not x or not y:
        return None
    if field == "drain":
        xv, yv = float(x["batch_drain_ms"]) / max(1, x["iters"]), float(y["batch_drain_ms"]) / max(1, y["iters"])
    else:
        xv, yv = x["msmed"], y["msmed"]
    if not (xv > 0 and yv > 0):
        return None
    return (xv / yv, x["valid"] and y["valid"])

series_keys = sorted({(r["series"], r["caller"], r["bytes"]) for r in rows})
passes = sorted({r["pass"] for r in rows})
# control bound: nev=0 same-binary states vs dormant, per series/caller/bytes
controls = {}
ctl_rows = []
for s, c, b in series_keys:
    devs = []
    for var in ("empty", "active", "wait", "active_sig64"):
        for p in passes:
            q = ratio(s, c, b, 0, "dormant", var, p)
            if q: devs.append(abs(q[0] - 1))
    spread_dormant = []
    for nev in sorted({r["nev"] for r in rows}):
        v = [by[(s, c, b, nev, "dormant", p)]["msmed"] for p in passes if (s, c, b, nev, "dormant", p) in by]
        if len(v) > 1: spread_dormant.append((max(v) - min(v)) / st.median(v))
    bound = max(devs + [0.002]) if devs else None
    controls[(s, c, b)] = bound
    ctl_rows.append([*s, c, b, len(devs), f"{max(devs):.4f}" if devs else "", f"{bound:.4f}" if bound else "",
                     f"{max(spread_dormant):.4f}" if spread_dormant else ""])
with open(os.path.join(OUT, "controls.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["tag", "sub", "impl", "flavor", "opt", "caller", "bytes", "nev0_controls", "nev0_max_abs_dev",
                "bound", "dormant_pass_spread_max"])
    w.writerows(ctl_rows)

COMPS = [("dormant_vs_absent", "absent", "dormant"), ("empty_vs_dormant", "dormant", "empty"),
         ("active_vs_empty", "empty", "active"), ("wait_vs_active", "active", "wait"),
         ("active_vs_dormant", "dormant", "active"), ("wait_vs_empty", "empty", "wait"),
         ("active_vs_absent", "absent", "active"), ("wait_vs_absent", "absent", "wait"),
         ("sig64_vs_active", "active", "active_sig64"), ("wait_vs_sig64", "active_sig64", "wait"),
         ("split2_vs_absent", "absent", "absent_split2"), ("split4_vs_absent", "absent", "absent_split4"),
         ("dormant_vs_split2", "absent_split2", "dormant"), ("dormant_vs_split4", "absent_split4", "dormant")]
prow = []
def verdict(vals, bound):
    if not vals or bound is None:
        return "n/a"
    if all(v < 1 - bound for v in vals) or all(v > 1 + bound for v in vals):
        return "RESOLVED"
    return "UNRESOLVED"
for s, c, b in series_keys:
    nevs = sorted({r["nev"] for r in rows if r["series"] == s and r["caller"] == c and r["bytes"] == b})
    for nev in nevs:
        for name, ref, var in COMPS:
            for field in ("msmed", "drain"):
                if field == "drain" and name not in ("active_vs_empty", "wait_vs_active", "active_vs_dormant", "wait_vs_empty"):
                    continue
                per = [ratio(s, c, b, nev, ref, var, p, field) for p in passes]
                vals = [q[0] for q in per if q]
                if not vals:
                    continue
                valid = all(q[1] for q in per if q)
                bound = controls[(s, c, b)]
                prow.append([*s, c, b, nev, name + ("_withdrain" if field == "drain" else ""), len(vals),
                             ";".join(f"{v:.4f}" for v in vals), f"{st.median(vals):.4f}", f"{min(vals):.4f}",
                             f"{max(vals):.4f}", f"{(1 - st.median(vals)) * 100:.2f}",
                             f"{bound:.4f}" if bound else "", int(valid),
                             verdict(vals, bound) if valid else "INVALID"])
# flavor / opt pairs: same impl, caller, bytes, nev, state
for r0 in sorted({(r["tag"], r["sub"], r["impl"], r["caller"], r["bytes"], r["nev"], r["sstate"]) for r in rows}):
    tag, sub, impl, c, b, nev, stt = r0
    for name, sa, sb in (("lean_vs_inst_O3", (tag, sub, impl, "inst", "O3"), (tag, sub, impl, "lean", "O3")),
                         ("O2_vs_O3_inst", (tag, sub, impl, "inst", "O3"), (tag, sub, impl, "inst", "O2"))):
        per = []
        for p in passes:
            x = by.get((sa, c, b, nev, stt, p)); y = by.get((sb, c, b, nev, stt, p))
            if x and y and x["msmed"] > 0 and y["msmed"] > 0:
                per.append((x["msmed"] / y["msmed"], x["valid"] and y["valid"]))
        if per:
            vals = [q[0] for q in per]
            bound = max(filter(None, [controls.get((sa, c, b)), controls.get((sb, c, b))]), default=None)
            prow.append([tag, sub, impl, "pair", "pair", c, b, nev, f"{name}:{stt}", len(vals),
                         ";".join(f"{v:.4f}" for v in vals), f"{st.median(vals):.4f}", f"{min(vals):.4f}",
                         f"{max(vals):.4f}", f"{(1 - st.median(vals)) * 100:.2f}", f"{bound:.4f}" if bound else "",
                         int(all(q[1] for q in per)), verdict(vals, bound)])
with open(os.path.join(OUT, "paired.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["tag", "sub", "impl", "flavor", "opt", "caller", "bytes", "nev", "comparison", "passes", "ratio_per_pass",
                "ratio_med", "ratio_min", "ratio_max", "loss_pct_med", "control_bound", "all_cells_valid", "verdict"])
    w.writerows(prow)

# ---- old vs new ----
ov = []
IMPL_OLD = {"minigda": "mgda", "mproxy": "mproxy", "nvshmem": None, "nvshmem_rdc": "372r", "nvshmem_inl": "372i", "gin": "gin231"}
def old_leg(r):
    if r["impl"].startswith("nvshmem"):
        return "372r" if r["build"].startswith("372r") else "372i"
    return IMPL_OLD.get(r["impl"])
if FIG19 and os.path.exists(FIG19):
    fig = {(x["caller"], x["arm"], x["variant"]): x for x in csv.DictReader(open(FIG19))}
    for (s, c, b) in series_keys:
        if b != 8:
            continue
        smp = next((r for r in rows if r["series"] == s), None)
        leg = old_leg(smp)
        cal = {"c8": "compute8", "s16": "stream16"}.get(c)
        for var_new, var_old in (("dormant", "dormant"), ("active", "active"), ("wait", "activewait")):
            vals = [ratio(s, c, b, 16, "absent", var_new, p) for p in passes]
            vals = [q[0] for q in vals if q]
            o = fig.get((cal, leg, var_old))
            if vals and o:
                ov.append([*s, c, 16, var_new, "loss_vs_absent_pct", o["loss_pct"], f"{o['loss_min_pct']}..{o['loss_max_pct']}",
                           f"{(1 - st.median(vals)) * 100:.2f}", f"{(1 - max(vals)) * 100:.2f}..{(1 - min(vals)) * 100:.2f}"])
old_cells = {}
for sub_dir, work in (("analysis", "compute"), ("stream/analysis", "stream")):
    fn = os.path.join(OLD, sub_dir, "seam_cells.csv")
    if os.path.exists(fn):
        for x in csv.DictReader(open(fn)):
            if x.get("warpseam") in ("1", 1) and x.get("stagger") in ("0", 0):
                old_cells[(x["leg"].split(":")[0], work, int(x["nlive"]), int(x["bytes"]), int(x["nev"]), x["variant"])] = x
for (s, c, b) in series_keys:
    smp = next((r for r in rows if r["series"] == s), None)
    leg = old_leg(smp)
    work = "stream" if c.startswith("s") else "compute"
    nl = int(c[1:])
    for nev in (4, 16):
        for var_new, var_old, ref_new, fld in (("dormant", "dormant", "absent", "thr_vs_absent_med"),
                                               ("active", "active", "dormant", "thr_vs_dormant_med"),
                                               ("wait", "activewait", "active", "thr_vs_active_med")):
            o = old_cells.get((leg, work, nl, b, nev, var_old))
            vals = [ratio(s, c, b, nev, ref_new, var_new, p) for p in passes]
            vals = [q[0] for q in vals if q]
            if o and vals and o.get(fld):
                ov.append([*s, c, nev, var_new, f"thr_{var_new}_vs_{ref_new}", o[fld], "", f"{st.median(vals):.4f}",
                           f"{min(vals):.4f}..{max(vals):.4f}"])
with open(os.path.join(OUT, "old_vs_new.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["tag", "sub", "impl", "flavor", "opt", "caller", "nev", "state", "quantity", "old", "old_range", "new_med", "new_range"])
    w.writerows(ov)

# ---- producer/consumer ----
if pcs:
    with open(os.path.join(OUT, "pc.csv"), "w", newline="") as f:
        keys = ["tag", "leg", "pass", "impl", "build", "flavor", "nev", "dep", "rank", "ms_med", "hash", "loop_hash",
                "hash_match", "exp_msgs", "nic0_xpk", "nic0_rpk", "ms_per_launch"]
        w = csv.writer(f); w.writerow(keys)
        for q in pcs:
            w.writerow([q.get(k, "") for k in keys])

# ---- validation summary ----
V = ["# Validation summary\n", f"{len(rows)} cells, {sum(r['valid'] for r in rows)} valid.\n"]
V.append("| gate | cells failing |\n|---|---|")
for k, n in gate_fail.most_common():
    V.append(f"| {k} | {n} |")
V.append("\nIdle packet bounds (max over non-sending cells, per impl/counter): " +
         ", ".join(f"{k[0]}:{k[1]}={v}" for k, v in sorted(IDLE.items())))
bad = [r for r in rows if not r["valid"]]
if bad:
    V.append("\n## Invalid cells\n\n| tag | impl | flavor | opt | pass | caller | nev | state | gates |\n|---|---|---|---|---|---|---|---|---|")
    for r in bad[:200]:
        V.append(f"| {r['tag']} | {r['impl']} | {r['flavor']} | {r['opt']} | {r['pass']} | {r['caller']} | {r['nev']} | "
                 f"{r['sstate']} | {'; '.join(r['gates'])} |")
if pcs:
    V.append("\n## Producer/consumer hashes\n")
    for q in pcs:
        V.append(f"- {q['leg']} p{q['pass']} nev {q['nev']} dep {q['dep']} rank {q['rank']}: hash {q['hash']} "
                 f"loopback {q['loop_hash']} match {q['hash_match']} ms {q['ms_med']}")
open(os.path.join(OUT, "validation.md"), "w").write("\n".join(V) + "\n")
print(f"[sec432] valid {sum(r['valid'] for r in rows)}/{len(rows)}; gate failures: {dict(gate_fail)}")
print(f"[sec432] wrote cells.csv paired.csv controls.csv old_vs_new.csv validation.md in {OUT}")
