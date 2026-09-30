#!/usr/bin/env python3
"""Tables + breakpoint fit for axis ICM stage 3 (A2 knee localization).

Reads results/axisICM_mn5/<stamp>/axisICM_s3_{rate,lat}.csv and answers the two
questions stage 3 was run for:

  1. Where exactly is the knee? Fits a flat-then-power-law break in log-log
     space by profiling the breakpoint over a grid, with a bootstrap CI taken
     over repeats. Stage 2's indirect estimate was 1,194-1,231 contexts.

  2. Is it a hard capacity boundary at 1,024 contexts (a power of two, i.e. an
     ICM cache that stops fitting) or the smooth min(wall, k/ctx) crossover the
     stage-2 fit implies? The dense cells at 976/992/1008/1024/1040/1056 are
     compared against the repeat noise floor, and the free-breakpoint fit is
     compared against a fit with the breakpoint pinned at 1,024.

  3. Do contexts govern, or fan-out? Series B holds the peer count fixed and
     raises QPs-per-peer, so matched context counts are reached at 2x different
     fan-out. Those pairs are tabulated directly.

Engagement rule as everywhere in A2: handler must be CPU_with_gdrcopy,
validate_bad == 0, rcode == 0. Non-engaged rows are listed, never averaged.

All stage-3 cells run at 4 PEs/node, so per-node rate = mean per-PE rate x 4
and the series-C (cycle_peers=2) cell is the node-wall normalizer.

Usage:  venv/bin/python analyze_icm_s3.py [stamp ...]
"""
import csv, glob, math, os, random, sys
from collections import defaultdict

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "results/axisICM_mn5")
PES_PER_NODE = 4


def ok(r):
    return (r.get("rcode") == "0" and r.get("validate_bad") in ("0", "na")
            and "CPU_with_gdrcopy" in (r.get("handler") or ""))


def load(stamp, arm):
    p = os.path.join(BASE, stamp, f"axisICM_s3_{arm}.csv")
    if not os.path.exists(p):
        return [], []
    rows = list(csv.DictReader(open(p)))
    return [r for r in rows if ok(r)], [r for r in rows if not ok(r)]


def cells(rows):
    """(series, ctx, rep) -> per-node rate, averaging the per-PE rows."""
    g = defaultdict(list)
    for r in rows:
        ctx = int(r["rc_per_pe"]) * int(r["cycle_peers"])
        g[(r["series"], ctx, int(r["rep"]),
           int(r["cycle_peers"]), int(r["rc_per_pe"]))].append(float(r["mmps"]))
    return {k: sum(v) / len(v) * PES_PER_NODE for k, v in g.items()}


def by_ctx(cl, series):
    out = defaultdict(list)
    for (s, ctx, rep, k, rc), v in cl.items():
        if s == series:
            out[(ctx, k, rc)].append(v)
    return out


# ---------------------------------------------------------------- breakpoint
def fit_break(pts, grid=None):
    """pts = [(ctx, rate)]. Model: flat at level L below breakpoint c, power law
    with free slope above. Returns (c, L, slope, rss). Profiles c over a grid of
    midpoints between observed context values."""
    xs = sorted(set(x for x, _ in pts))
    if grid is None:
        # observed values *and* midpoints: a hard capacity boundary puts the
        # break exactly at a sampled context count, a smooth crossover between.
        grid = sorted(set(xs) | {(a + b) / 2 for a, b in zip(xs, xs[1:])})
    best = None
    for c in grid:
        lo = [(x, y) for x, y in pts if x < c]
        hi = [(x, y) for x, y in pts if x >= c]
        if len(lo) < 2 or len(hi) < 3:
            continue
        L = sum(math.log(y) for _, y in lo) / len(lo)          # flat segment
        X = [math.log(x / c) for x, _ in hi]
        Y = [math.log(y) - L for _, y in hi]                   # continuous at c
        sxx = sum(x * x for x in X)
        s = sum(x * y for x, y in zip(X, Y)) / sxx if sxx else 0.0
        rss = (sum((math.log(y) - L) ** 2 for _, y in lo)
               + sum((y - s * x) ** 2 for x, y in zip(X, Y)))
        if best is None or rss < best[3]:
            best = (c, L, s, rss)
    return best


def fit_at(pts, c):
    """Same model with the breakpoint pinned at c; returns rss."""
    r = fit_break(pts, grid=[c])
    return r[3] if r else float("nan")


def bootstrap_break(reps_by_ctx, n=2000, seed=20260808):
    """Resample repeats within each context, refit, return the breakpoint
    distribution. Deterministic seed so the CI is reproducible."""
    rng = random.Random(seed)
    ctxs = sorted(reps_by_ctx)
    out = []
    for _ in range(n):
        pts = [(c, rng.choice(reps_by_ctx[c])) for c in ctxs]
        f = fit_break(pts)
        if f:
            out.append(f[0])
    return sorted(out)


def main(stamps):
    for stamp in stamps:
        rate, bad_r = load(stamp, "rate")
        lat, bad_l = load(stamp, "lat")
        if not rate:
            print(f"\n=== {stamp}: no stage-3 rate rows"); continue
        print(f"\n{'='*78}\n=== {stamp} ===")

        cl = cells(rate)
        wall_reps = [v for (s, _, _, _, _), v in cl.items() if s == "C"]
        wall = sum(wall_reps) / len(wall_reps) if wall_reps else float("nan")
        print(f"\n-- series C, node wall reference: {wall:.1f} M msg/s per node "
              f"({len(wall_reps)} passes, "
              f"spread {100*(max(wall_reps)-min(wall_reps))/wall:.1f}%)"
              if wall_reps else "\n-- series C missing")

        # ---- series A -----------------------------------------------------
        A = by_ctx(cl, "A")
        print("\n-- series A: dense scan, RC=CTAS=16, per-node M msg/s")
        print(f"{'ctx/NIC':>8} {'peers':>6} {'mean':>8} {'min':>8} {'max':>8}"
              f" {'spread%':>8} {'% wall':>7} {'n':>3}")
        for (ctx, k, rc) in sorted(A):
            v = A[(ctx, k, rc)]
            m = sum(v) / len(v)
            sp = 100 * (max(v) - min(v)) / m if len(v) > 1 else 0.0
            print(f"{ctx:>8} {k:>6} {m:>8.1f} {min(v):>8.1f} {max(v):>8.1f}"
                  f" {sp:>8.1f} {100*m/wall:>7.1f} {len(v):>3}")

        # ---- breakpoint ---------------------------------------------------
        reps_by_ctx = {ctx: v for (ctx, k, rc), v in A.items()}
        pts = [(ctx, sum(v) / len(v)) for ctx, v in reps_by_ctx.items()]
        f = fit_break(pts)
        if f and len(pts) >= 6:
            c, L, s, rss = f
            print(f"\n-- breakpoint fit (flat -> power law, log-log)")
            print(f"   breakpoint      {c:,.0f} contexts/NIC")
            print(f"   flat level      {math.exp(L):.1f} M msg/s per node "
                  f"({100*math.exp(L)/wall:.0f}% of the series-C wall)")
            print(f"   slope above     {s:+.3f}   (stage 2 fitted -0.970)")
            boot = bootstrap_break(reps_by_ctx)
            if boot:
                lo, hi = boot[int(.025*len(boot))], boot[int(.975*len(boot))]
                print(f"   95% CI          {lo:,.0f} - {hi:,.0f} contexts "
                      f"({len(boot)} bootstrap fits over repeats)")
                print(f"   1,024 in CI?    {'YES' if lo <= 1024 <= hi else 'NO'}"
                      f"    stage-2 estimate 1,194-1,231 in CI? "
                      f"{'YES' if lo <= 1231 and hi >= 1194 else 'NO'}")
            r_free, r_1024 = rss, fit_at(pts, 1024.0)
            ratio = r_1024 / r_free if r_free else float("nan")
            print(f"   RSS free break  {r_free:.5g}   RSS pinned at 1,024 "
                  f"{r_1024:.5g}   ratio {ratio:.2f}x")
            print("   1,024 is in the candidate grid, so the ratio is >= 1.00;"
                  " 1.00 means 1,024 IS the")
            print("   best-fitting breakpoint (capacity boundary), and a large"
                  " ratio rules it out.")

        # ---- the 1,024 neighbourhood vs the noise floor --------------------
        near = [(ctx, v) for ctx, v in sorted(reps_by_ctx.items())
                if 900 <= ctx <= 1200]
        if near:
            spreads = [100*(max(v)-min(v))/(sum(v)/len(v))
                       for _, v in reps_by_ctx.items() if len(v) > 1]
            floor = sum(spreads)/len(spreads) if spreads else float("nan")
            print(f"\n-- the 1,024 neighbourhood (repeat noise floor "
                  f"{floor:.1f}% mean within-cell spread)")
            print(f"{'ctx/NIC':>8} {'mean':>8} {'step vs prev':>13}")
            prev = None
            for ctx, v in near:
                m = sum(v)/len(v)
                d = f"{100*(m-prev)/prev:+.1f}%" if prev else "-"
                print(f"{ctx:>8} {m:>8.1f} {d:>13}")
                prev = m

            # Model-free bracket: the last context indistinguishable from the
            # flat level, and the first clearly below it. A hard capacity
            # boundary lies inside this interval; a smooth crossover makes it
            # wide and the "first degraded" point ill-defined.
            flat = [sum(v)/len(v) for ctx, v in sorted(reps_by_ctx.items())
                    if ctx <= 900]
            if flat and not math.isnan(floor):
                lvl = sorted(flat)[len(flat)//2]  # median: robust to outliers
                tol = max(floor, 1.0)          # never tighter than the noise
                pts = [(ctx, sum(v)/len(v))
                       for ctx, v in sorted(reps_by_ctx.items())]
                ok = [100*(lvl-m)/lvl <= tol for _, m in pts]
                # first_bad must be *sustained* -- every later point also below
                # tolerance -- so a single noisy dip cannot invert the bracket.
                first_bad = next((pts[i][0] for i in range(len(pts))
                                  if not any(ok[i:])), None)
                last_ok = max((c for (c, _), o in zip(pts, ok) if o),
                              default=None)
                print(f"   flat level below 900 ctx: {lvl:.1f} M msg/s per node"
                      f"; tolerance {tol:.1f}% (the noise floor)")
                print(f"   last context within tolerance: {last_ok}")
                print(f"   first context clearly below:   {first_bad}")
                if last_ok and first_bad:
                    print(f"   => model-free bracket: knee in ({last_ok},"
                          f" {first_bad}]"
                          f"{'  <-- contains 1,024' if last_ok < 1024 <= first_bad else ''}")

        # ---- series B -----------------------------------------------------
        B = by_ctx(cl, "B")
        if B:
            print("\n-- series B: contexts at constant fan-out (RC=CTAS raised"
                  " instead of peers)")
            print(f"{'ctx/NIC':>8} {'peers':>6} {'RC=CTAS':>8} {'mean':>8}"
                  f" {'% wall':>7} {'series':>7}")
            allc = {**{k: v for k, v in A.items()}, **B}
            for (ctx, k, rc) in sorted(allc, key=lambda t: (t[0], t[1])):
                v = allc[(ctx, k, rc)]
                tag = "A" if (ctx, k, rc) in A else "B"
                if tag == "A" and ctx not in {c for c, _, _ in B}:
                    continue
                m = sum(v)/len(v)
                print(f"{ctx:>8} {k:>6} {rc:>8} {m:>8.1f} {100*m/wall:>7.1f}"
                      f" {tag:>7}")
            print("   matched context counts should agree if contexts govern"
                  " and fan-out does not")

        # ---- latency ------------------------------------------------------
        if lat:
            print("\n-- latency arm (pass 1): probe p50 / p99 under the same"
                  " cycling background")
            g = defaultdict(list)
            for r in lat:
                ctx = int(r["rc_per_pe"]) * int(r["cycle_peers"])
                g[(r["series"], ctx)].append(r)
            print(f"{'ctx/NIC':>8} {'p50 us':>8} {'p99 us':>9} {'series':>7}")
            for (s, ctx) in sorted(g, key=lambda t: (t[0], t[1])):
                rs = [x for x in g[(s, ctx)] if float(x["p50_ns"]) > 0]
                if not rs:
                    continue
                p50 = sorted(float(x["p50_ns"]) for x in rs)[len(rs)//2]/1e3
                p99 = max(float(x["p99_ns"]) for x in rs)/1e3
                print(f"{ctx:>8} {p50:>8.1f} {p99:>9.1f} {s:>7}")

        for name, bad in (("rate", bad_r), ("lat", bad_l)):
            if bad:
                print(f"\n-- DISCARDED ({name}): {len(bad)} rows")
                for r in bad[:20]:
                    print("   ", r.get("tag"), r.get("handler"),
                          r.get("validate_bad"), r.get("rcode"))


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        args = [os.path.basename(d) for d in sorted(glob.glob(os.path.join(BASE, "mn5s3*")))]
    if not args:
        sys.exit("no stage-3 stamps found (results/axisICM_mn5/mn5s3*)")
    main(args)
