#!/usr/bin/env python3
"""K1: tables for results/knee_review/<stamp>/k1_rate.csv
(run_k1_mn5.sh). Engagement per row: rcode 0, validate_bad 0/na, handler
CPU_with_gdrcopy, and for activeqp cells the library's own per-QP counters
must say exactly the intended QPs were used (touched == active, no idle QP
touched, sum == expected posts). Fits reuse analyze_icm_s3's model (flat then
power law), reported next to the model-free bracket; a fit is a description
of the curve, not a hardware identification.
Usage: python analyze_k1.py <stamp> [<stamp>...]
"""
import csv, math, os, sys
from collections import defaultdict
from analyze_icm_s3 import fit_break, fit_at, bootstrap_break

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(stamp):
    """k1_rate.csv (or k4_rate.csv). Rows from the pre-SEC43 binary
    (ibgda_bench_mn5b, the preflight anchors) have 24 base columns instead
    of 29: pad them so the appended columns line up with the header."""
    d = os.path.join(HERE, "results", "knee_review", stamp)
    p = os.path.join(d, "k1_rate.csv")
    if not os.path.exists(p):
        p = os.path.join(d, "k4_rate.csv")
    with open(p) as f:
        rows = list(csv.reader(f))
    hdr, out = rows[0], []
    for r in rows[1:]:
        if len(r) == len(hdr) - 5:
            r = r[:24] + ["", "", "", "", ""] + r[24:]
        d = dict(zip(hdr, r))
        # run_k4's thread schedule passed its default cell list as one word
        # ("4096:4 1024:1"); the bench's atoi() read 4096 and 4, the CSV
        # carries the raw word. Keep the leading integer.
        for k in ("active", "peers"):
            if d.get(k):
                d[k] = d[k].split()[0].split(":")[0]
        out.append(d)
    return out


def fl(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def engaged(r):
    why = []
    if r["rcode"] != "0":
        why.append("rc=" + r["rcode"])
    if r["validate_bad"] not in ("0", "na", ""):
        why.append("validate_bad=" + r["validate_bad"])
    if r["handler"] not in ("CPU_with_gdrcopy", "CPU_with_host_memory", "GPU"):
        why.append("handler=" + r["handler"])
    if r["mode"] == "activeqp":
        if r["qpact_touched"] != r["active"]:
            why.append(f"touched={r['qpact_touched']}/{r['active']}")
        if r["qpact_idle_touched"] not in ("0",):
            why.append("idle_touched=" + r["qpact_idle_touched"])
        # NVSHMEM's own collectives (barrier/sync around the run) post 24
        # operations on RC QP 0 of each dissemination-barrier partner (ring
        # distance 1, 2, 4, ...): +24 per partner inside the K-peer ring
        # (measured: +24 at K=1, +48 at K=2, +72 at K=4 and K=7 with 8 PEs).
        try:
            extra = int(r["qpact_sum"]) - int(r["qpact_expect"])
        except ValueError:
            extra = -1
        peers = int(r.get("peers") or 1)
        partners = len([d for d in (1, 2, 4, 8, 16, 32, 64, 128) if d <= peers])
        if extra not in (0, 24 * partners):
            why.append(f"posts={r['qpact_sum']}!={r['qpact_expect']}(+24x{partners})")
    if r["err_delta"] not in ("0", "na"):
        why.append("err_delta=" + r["err_delta"])
    return why


def mean(v):
    return sum(v) / len(v) if v else float("nan")


def bracket(pts_by_ctx, ref_level, tol):
    """Model-free: last context whose mean is within tol of ref_level, first
    context clearly below (all repeats below ref*(1-tol))."""
    last_ok = None
    first_below = None
    for c in sorted(pts_by_ctx):
        m = mean(pts_by_ctx[c])
        if m >= ref_level * (1 - tol):
            last_ok = c
        elif first_below is None and max(pts_by_ctx[c]) < ref_level * (1 - tol):
            first_below = c
    return last_ok, first_below


def main(stamps):
    for stamp in stamps:
        rows = load(stamp)
        print("=" * 78)
        print(f"=== {stamp}: {len(rows)} rows")
        bad = [(r["tag"], engaged(r)) for r in rows if engaged(r)]
        good = [r for r in rows if not engaged(r)]
        print(f"    engaged {len(good)}, rejected {len(bad)}; handlers: {sorted(set(r['handler'] for r in good))}")
        for t, w in bad:
            print(f"    !! {t}: {' '.join(w)}")

        # -- preflight ------------------------------------------------------
        pf = [r for r in good if r["arm"] == "pf_anchor"]
        if pf:
            print("\n-- preflight (stock msgrate, fixed peer; stage-1 refs 257.4 @RC16, 234.2 @RC256)")
            for r in pf:
                print(f"   {r['tag']:<16} rc={r['pool']:>4} grid={r['ctas_cfg']}x{r['threads_cfg']}"
                      f"  {fl(r['mmps']):7.1f} M msg/s  wire={r['xmit_bpm']} B/msg  err={r['err_delta']}  {r['cell_s']}s")

        # -- activeqp arms --------------------------------------------------
        aq = [r for r in good if r["mode"] == "activeqp"]
        if not aq:
            continue

        def cellkey(r):
            return (r["arm"], int(r["pool"]), int(r["active"]), int(r["burst"]),
                    int(r["ctas_cfg"]), int(r["iters"]))

        cells = defaultdict(list)
        for r in aq:
            cells[cellkey(r)].append(r)

        def show(arm, title):
            ks = sorted(k for k in cells if k[0] == arm)
            if not ks:
                return
            print(f"\n-- {title}")
            print("   pool active burst  grid  iters      mean     min     max spread  post_ms drain_ms drain%  wire  n")
            for k in ks:
                rs = cells[k]
                v = [fl(r["mmps"]) for r in rs]
                post = mean([fl(r["post_ms"]) for r in rs]); drain = mean([fl(r["drain_ms"]) for r in rs])
                wire = mean([fl(r["xmit_bpm"]) for r in rs])
                sp = (max(v) - min(v)) / mean(v) * 100 if mean(v) else float("nan")
                print(f"   {k[1]:>4} {k[2]:>6} {k[3]:>5} {k[4]:>2}x256 {k[5]:>6} {mean(v):9.1f} {min(v):7.1f} {max(v):7.1f} {sp:5.1f}%"
                      f" {post:8.1f} {drain:8.1f} {100*drain/(post+drain) if post+drain else 0:5.1f}% {wire:5.1f} {len(v):>2}")

        show("pilot", "pilot: submitter grid (pool fixed, active 256 and pool)")
        show("sweep", "sweep: active QPs at fixed pool / grid / burst 1")
        show("burst", "burst per visit")
        show("idle", "allocated-but-idle: pool varies, active fixed")
        show("grid", "second fixed grid")
        show("dur", "run length")

        # -- sweep: plateau, model-free bracket, and a fit only if there is a decline
        sw = defaultdict(list)
        for k, rs in cells.items():
            if k[0] == "sweep":
                for r in rs:
                    sw[k[2]].append(fl(r["mmps"]))
        if len(sw) >= 5:
            ctxs = sorted(sw)
            # plateau = mean of the per-context medians over the cells at or above
            # 512 active (below that the fixed grid shares >= 8 threads per QP and
            # the per-thread posting path is contention-limited, not NIC-limited)
            def med(v):
                v = sorted(v); return v[len(v) // 2]
            plat_ctxs = [c for c in ctxs if c >= 512] or ctxs
            plateau = mean([med(sw[c]) for c in plat_ctxs])
            tol = max(0.04, mean([(max(v) - min(v)) / mean(v) for c, v in sw.items() if len(v) > 1 and c >= 512] or [0.04]))
            print(f"\n-- sweep against the plateau {plateau:.1f} M msg/s (mean of per-context medians, active >= 512); "
                  f"tolerance {100*tol:.1f}%")
            below = []
            for c in ctxs:
                m = med(sw[c])
                flag = "" if m >= plateau * (1 - tol) else "  <- below"
                print(f"   {c:>5}  median {m:7.1f}  ({m/plateau:5.3f})  reps ({' '.join(f'{x:.1f}' for x in sw[c])}){flag}")
                if c >= 512 and m < plateau * (1 - tol):
                    below.append(c)
            if not below:
                print(f"   no transition: every context count from 512 to {ctxs[-1]} holds the plateau within tolerance "
                      f"(medians {min(med(sw[c]) for c in plat_ctxs):.1f}-{max(med(sw[c]) for c in plat_ctxs):.1f})")
            else:
                pts = [(c, med(sw[c]) / plateau) for c in ctxs if c >= 512]
                lo, hi = bracket({c: [x / plateau for x in sw[c]] for c in ctxs if c >= 512}, 1.0, tol)
                print(f"   model-free: last within tolerance {lo}, first clearly below {hi}")
                f = fit_break(pts)
                if f:
                    c, L, s_, rss = f
                    print(f"   fit (flat -> power law): break {c:.0f}, flat {math.exp(L):.3f}, slope {s_:.2f}, rss {rss:.4f}")
            outl = [(c, x) for c in ctxs for x in sw[c] if c >= 512 and abs(x - med(sw[c])) > tol * med(sw[c])]
            if outl:
                print("   single-cell outliers (kept in the CSV, excluded by the median): " + ", ".join(f"{c}:{x:.1f}" for c, x in outl))


if __name__ == "__main__":
    main(sys.argv[1:] or ["k1"])
