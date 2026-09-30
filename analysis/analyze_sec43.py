#!/usr/bin/env python3
"""analyze_sec43.py <results/sec43/STAMP> [...]

Aggregates a run_sec43.sh stamp (the proxy design-space campaign) into the
claim-ready tables. Repeats are aggregated as median over independent process
runs (min/max shown as the spread); a cell whose run failed validation, timed
out or produced no row is in cells.csv with valid=0 and never enters a table.

Writes into the stamp directory:
  r1_idle.csv / r1_idle.txt      issue | put+completion | rtt per stack/cfg (p50 us, n reps, spread)
  r2_load.csv / r2_load.txt      probe p50/p99 + carried bg rate per series x bg CTAs
  r3_handoff.txt                 enqueue / ack / put+completion for the mini-proxy handoff cells
  r4_rate.csv / r4_rate.txt      8 B message rate per worker/batch configuration; tradeoff cells
  r5_payload.csv / r5_payload.txt goodput + put+completion per stack per size, plateau, s90
  gates.txt                      G3 responder-delay deltas, validation, invalid cells, reps per cell
"""
import os
import sys
from collections import defaultdict

import pandas as pd

pd.set_option("display.width", 220)
pd.set_option("display.max_rows", 500)
pd.set_option("display.max_columns", 60)

ISSUE = {"issue", "wqecost", "pv_issue", "ptr_issue"}
PUTC = {"putc", "put_lat", "pv_putc", "ptr_putc", "lat", "putc_ctr"}
RTT = {"rtt"}


def load(stamp):
    cells = pd.read_csv(os.path.join(stamp, "cells.csv"))
    e2 = pd.read_csv(os.path.join(stamp, "e2.csv"))
    mg = pd.read_csv(os.path.join(stamp, "minigda_lat.csv"))
    mgr_p = os.path.join(stamp, "minigda_rate.csv")
    mgr = pd.read_csv(mgr_p) if os.path.getsize(mgr_p) > 200 else pd.DataFrame()
    cells["variant"] = cells["mode"].map(lambda m: {"pv_issue": "pv", "pv_putc": "pv", "ptr_issue": "ptr",
                                                    "ptr_putc": "ptr", "putc_ctr": "ctr"}.get(m, ""))
    cells["kind"] = cells["mode"].map(lambda m: "issue" if m in ISSUE else "putc" if m in PUTC else
                                      "rtt" if m in RTT else m)
    # mini-gda: per-sample rows -> one summary row per cell, in the e2 shape
    if len(mg):
        g = mg.groupby("cell")["dev_ns"]
        mgs = pd.DataFrame({"p50_ns": g.median(), "p99_ns": g.quantile(0.99), "min_ns": g.min(),
                            "max_ns": g.max(), "mean_ns": g.mean(), "n": g.size()}).reset_index()
        mgs = mgs.merge(mg.drop_duplicates("cell")[["cell", "rep", "stack", "cfg", "leg", "bytes", "sm_mhz"]], on="cell")
        for c in ("bg_ctas", "bg_mmps", "bg_win_mmps", "bg_peer_win_mmps", "mmps", "gbps"):
            mgs[c] = 0.0
        e2 = pd.concat([e2, mgs], ignore_index=True)
    if len(mgr):
        mgr = mgr.copy()
        mgr["mmps"] = mgr["mops"]
        mgr["gbps"] = mgr["mops"] * mgr["bytes"] / 1000.0
        for c in ("p50_ns", "p99_ns", "bg_ctas", "bg_mmps", "bg_win_mmps", "bg_peer_win_mmps"):
            mgr[c] = 0.0
        e2 = pd.concat([e2, mgr[["cell", "rep", "stack", "cfg", "leg", "bytes", "mmps", "gbps", "p50_ns", "p99_ns",
                                 "bg_ctas", "bg_mmps", "bg_win_mmps", "bg_peer_win_mmps"]]], ignore_index=True)
    e2 = e2.merge(cells[["cell", "mode", "kind", "variant", "valid", "bg"]].rename(columns={"mode": "rmode"}), on="cell", how="left")
    e2 = e2[e2["valid"] == 1]
    return cells, e2


def agg(df, keys, val):
    g = df.groupby(keys)[val]
    out = pd.DataFrame({"med": g.median(), "lo": g.min(), "hi": g.max(), "n": g.size()})
    return out


def fmt_us(row):
    if pd.isna(row["med"]):
        return "   --  "
    s = f"{row['med'] / 1000:7.2f}"
    if row["n"] > 1:
        s += f" [{(row['hi'] - row['lo']) / 1000:.2f}/{int(row['n'])}]"
    return s


def r1(e2, out):
    d = e2[(e2.leg == "r1") & (e2.kind.isin(["issue", "putc", "rtt"])) & (e2.rmode != "rtt_d50u")]
    d = d.assign(row=d["stack"] + " " + d.cfg + d.variant.map(lambda v: f" ({v})" if v else ""))
    tab = {}
    for kind in ("issue", "putc", "rtt"):
        a = agg(d[d.kind == kind], ["row"], "p50_ns")
        tab[kind] = a
    rows = sorted(set().union(*[set(t.index) for t in tab.values()]), key=lambda r: (r.split()[0], r))
    L = ["R1 idle latency, 8 B, one outstanding op -- p50 us, median over reps [max-min spread/n]",
         f"{'stack cfg':40s} {'issue':>18s} {'put+compl':>18s} {'rtt':>18s}"]
    recs = []
    for r in rows:
        cols = []
        rec = {"row": r}
        for kind in ("issue", "putc", "rtt"):
            if r in tab[kind].index:
                x = tab[kind].loc[r]
                cols.append(fmt_us(x))
                rec[kind + "_p50_us"] = x["med"] / 1000
                rec[kind + "_spread_us"] = (x["hi"] - x["lo"]) / 1000
                rec[kind + "_n"] = int(x["n"])
            else:
                cols.append("   --  ".rjust(18))
        L.append(f"{r:40s} " + " ".join(c.rjust(18) for c in cols))
        recs.append(rec)
    L.append("")
    L.append("protocol notes: NVSHMEM put+compl = put_lat (put + nvshmem_quiet over the whole RC pool; rc16 walks 16 QPs);")
    L.append("  GIN putc = flushAsync+wait, (ctr) = counter completion, (pv) = putValue inline, (ptr) = pointer put;")
    L.append("  mini-proxy/UCCL/MSCCL++ putc = completion counter/semaphore observed on the GPU; fabric-lib = CPU-side, no GPU enqueue;")
    L.append("  rtt: NVSHMEM signal wait, GIN signal wait, UCCL polling word, MSCCL++ putWithSignal+wait+flush, fabric-lib write_imm/imm counter.")
    open(os.path.join(out, "r1_idle.txt"), "w").write("\n".join(L) + "\n")
    pd.DataFrame(recs).to_csv(os.path.join(out, "r1_idle.csv"), index=False)
    print("\n".join(L))


def r2(e2, out):
    d = e2[(e2.leg == "r2") | ((e2.leg == "r4") & (e2.rmode == "latload"))]
    d = d.assign(series=d["stack"] + " " + d.cfg)
    a = d.groupby(["leg", "series", "bg"]).agg(p50=("p50_ns", "median"), p50_lo=("p50_ns", "min"), p50_hi=("p50_ns", "max"),
                                              p99=("p99_ns", "median"), p99_hi=("p99_ns", "max"),
                                              bg_win=("bg_win_mmps", "median"), bg_peer=("bg_peer_win_mmps", "median"),
                                              bg_total=("bg_mmps", "median"), n=("p50_ns", "size")).reset_index()
    a.to_csv(os.path.join(out, "r2_load.csv"), index=False)
    L = ["R2 loaded RTT (8 B probe, background CTAs on both endpoints unless noted) -- p50/p99 us median over reps, carried bg M msg/s (initiator / peer)",
         f"{'series':34s} {'bg':>3s} {'p50 us':>10s} {'[lo..hi]':>18s} {'p99 us':>10s} {'p99max':>9s} {'bg_win':>8s} {'peer':>8s} {'n':>2s}"]
    for _, r in a.sort_values(["leg", "series", "bg"]).iterrows():
        L.append(f"{r.series:34s} {int(r.bg):3d} {r.p50 / 1000:10.2f} {f'[{r.p50_lo / 1000:.2f}..{r.p50_hi / 1000:.2f}]':>18s} "
                 f"{r.p99 / 1000:10.2f} {r.p99_hi / 1000:9.1f} {r.bg_win:8.2f} {r.bg_peer:8.2f} {int(r.n):2d}")
    open(os.path.join(out, "r2_load.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def r3(e2, out):
    d = e2[(e2.leg == "r3")]
    if not len(d):
        return
    a = d.groupby(["stack", "cfg", "rmode"]).agg(p50=("p50_ns", "median"), lo=("p50_ns", "min"), hi=("p50_ns", "max"),
                                                 p99=("p99_ns", "median"), n=("p50_ns", "size")).reset_index()
    L = ["R3 GPU-CPU handoff (mini-proxy): enqueue (issue) | GPU-observed consumption ack from a FIFO-only worker | put+completion via the normal worker -- p50/p99 us",
         f"{'cfg':28s} {'mode':6s} {'p50':>8s} {'[lo..hi]':>16s} {'p99':>8s} {'n':>2s}"]
    for _, r in a.iterrows():
        L.append(f"{r.cfg:28s} {r.rmode:6s} {r.p50 / 1000:8.2f} {f'[{r.lo / 1000:.2f}..{r.hi / 1000:.2f}]':>16s} {r.p99 / 1000:8.2f} {int(r.n):2d}")
    open(os.path.join(out, "r3_handoff.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def r4(e2, out):
    d = e2[(e2.leg == "r4") & (e2.rmode.isin(["msgrate", "rate"]))]
    if not len(d):
        return
    a = d.groupby(["stack", "cfg", "ctas"] if "ctas" in d else ["stack", "cfg"]).agg(
        mmps=("mmps", "median"), lo=("mmps", "min"), hi=("mmps", "max"), n=("mmps", "size")).reset_index()
    a.to_csv(os.path.join(out, "r4_rate.csv"), index=False)
    L = ["R4 8 B message rate (M msg/s, median over reps [lo..hi]/n)", f"{'stack':10s} {'cfg':22s} {'ctas':>5s} {'M msg/s':>9s} {'[lo..hi]':>16s} {'n':>2s}"]
    for _, r in a.sort_values(["stack", "cfg", "ctas"]).iterrows():
        L.append(f"{r['stack']:10s} {r.cfg:22s} {int(r.ctas) if not pd.isna(r.ctas) else 0:5d} {r.mmps:9.2f} {f'[{r.lo:.2f}..{r.hi:.2f}]':>16s} {int(r.n):2d}")
    # best CTA count per (stack,cfg) after aggregating reps
    best = a.sort_values("mmps", ascending=False).drop_duplicates(["stack", "cfg"]).sort_values(["stack", "cfg"])
    L.append("\nbest CTA count per configuration (median over reps first, then max over CTA counts):")
    for _, r in best.iterrows():
        L.append(f"  {r['stack']:10s} {r.cfg:22s} ctas={int(r.ctas) if not pd.isna(r.ctas) else 0:3d}  {r.mmps:8.2f} M msg/s")
    open(os.path.join(out, "r4_rate.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def r5(e2, out):
    d = e2[(e2.leg == "r5")].copy()
    if not len(d):
        return
    # 2026-09-11: two mini-gda builds share the stamp (o5p2* main pass,
    # o5p2dcq* makeup without the CQ dbrec store); keep them apart.
    d["stack"] = [f"{st}:{cfg.split('_')[0]}" if st == "minigda" else st for st, cfg in zip(d["stack"], d["cfg"])]
    rate = d[d.rmode == "msgrate"].groupby(["stack", "bytes"]).agg(gbps=("gbps", "median"), lo=("gbps", "min"), hi=("gbps", "max"),
                                                                  mmps=("mmps", "median"), n=("gbps", "size")).reset_index()
    lat = d[d.kind == "putc"].groupby(["stack", "bytes"]).agg(putc=("p50_ns", "median"), putc_lo=("p50_ns", "min"),
                                                            putc_hi=("p50_ns", "max"), nl=("p50_ns", "size")).reset_index()
    m = rate.merge(lat, on=["stack", "bytes"], how="outer").sort_values(["stack", "bytes"])
    m.to_csv(os.path.join(out, "r5_payload.csv"), index=False)
    L = ["R5 payload sweep: pipelined goodput GB/s (median over reps) and single-op put+completion p50 us",
         f"{'stack':10s} {'bytes':>8s} {'GB/s':>7s} {'[lo..hi]':>15s} {'Mmsg/s':>8s} {'putc us':>8s} {'[lo..hi]':>15s} {'n':>3s}"]
    for _, r in m.iterrows():
        L.append(f"{r['stack']:10s} {int(r.bytes):8d} {r.gbps if not pd.isna(r.gbps) else 0:7.2f} "
                 f"{(f'[{r.lo:.2f}..{r.hi:.2f}]' if not pd.isna(r.lo) else '--'):>15s} {r.mmps if not pd.isna(r.mmps) else 0:8.2f} "
                 f"{r.putc / 1000 if not pd.isna(r.putc) else 0:8.2f} {(f'[{r.putc_lo / 1000:.2f}..{r.putc_hi / 1000:.2f}]' if not pd.isna(r.putc_lo) else '--'):>15s} "
                 f"{int(r.n) if not pd.isna(r.n) else 0:3d}")
    L.append("\nplateau (max goodput over sizes) and first sampled size at 90% / 99% of the stack's OWN plateau, and of the global plateau:")
    glob = rate.gbps.max()
    for st, g in rate.groupby("stack"):
        g = g.sort_values("bytes")
        peak = g.gbps.max()
        s90 = g[g.gbps >= 0.9 * peak].bytes.min()
        s99 = g[g.gbps >= 0.99 * peak].bytes.min()
        g90 = g[g.gbps >= 0.9 * glob].bytes.min()
        L.append(f"  {st:10s} plateau {peak:6.2f} GB/s  s90(own)={s90}  s99(own)={s99}  s90(global {glob:.2f})={g90 if not pd.isna(g90) else 'none'}")
    open(os.path.join(out, "r5_payload.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def gates(cells, e2, out):
    L = ["gates"]
    inv = cells[cells.valid == 0]
    L.append(f"cells: {len(cells)} total, {len(inv)} invalid/empty, {int((cells.attempts > 1).sum())} needed a retry")
    for _, r in inv.iterrows():
        L.append(f"   INVALID c{r.cell} r{r.rep} {r.leg}/{r['stack']}/{r.cfg}/{r['mode']} b={r.bytes} bg={r.bg} rc={r.rc} rows={r.rows} {r['flags'] if not pd.isna(r['flags']) else ''}")
    # reps per (leg,stack,cfg,mode,bytes,bg)
    per = cells[cells.valid == 1].groupby(["leg", "stack", "cfg", "mode", "bytes", "bg"]).size()
    L.append(f"valid cells with <3 reps: {int((per < 3).sum())} of {len(per)}")
    # G3: rtt_d50u - rtt (rep 1)
    d = e2[(e2.leg == "r1") & (e2.rmode.isin(["rtt", "rtt_d50u"]))]
    L.append("G3 responder-delay gate (p50 rtt_d50u - rtt, rep 1; must be +50.00 +- 0.1 us):")
    for (st, cfg), g in d.groupby(["stack", "cfg"]):
        a = g[(g.rmode == "rtt") & (g.rep == 1)].p50_ns
        b = g[g.rmode == "rtt_d50u"].p50_ns
        if len(a) and len(b):
            L.append(f"   {st:10s} {cfg:12s} {a.iloc[0] / 1000:7.2f} -> {b.iloc[0] / 1000:7.2f}  delta {(b.iloc[0] - a.iloc[0]) / 1000:+.2f}")
    open(os.path.join(out, "gates.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    for stamp in sys.argv[1:]:
        cells, e2 = load(stamp)
        print(f"=== {stamp}: {len(cells)} cells, {len(e2)} valid rows")
        r1(e2, stamp); print()
        r2(e2, stamp); print()
        r3(e2, stamp); print()
        r4(e2, stamp); print()
        r5(e2, stamp); print()
        gates(cells, e2, stamp)


if __name__ == "__main__":
    main()
