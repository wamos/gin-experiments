#!/usr/bin/env python3
"""K0: reanalysis of the archived knee data without
cluster time. Writes everything to results/knee_review/k0_<date>/.
  1. reproduces the two historical fits separately (stage-3 dense scan,
     stage-2 collapse tail) with residuals and raw per-pass points;
  2. compares the archived profile fit with a joint level/slope fit on a
     finer breakpoint grid and with a smooth crossover curve (RSS only --
     a fitted curve is a description, not a hardware identification);
  3. audits the bootstrap: per-context repeat resampling (archived), whole
     pass resampling, leave-one-pass-out, and per-pass fits;
  4. recomputes the tail statistics as mean / max / min of per-rank p99
     (pooled p99 needs raw samples, which the archive does not hold);
  5. per-PE spread of every published all-to-all cell.
Usage: venv/bin/python k0_audit.py [outdir]
"""
import csv, math, os, random, sys
from collections import defaultdict
from analyze_icm_s3 import fit_break, fit_at, bootstrap_break, load as s3_load, cells as s3_cells, by_ctx

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results", "knee_review", "k0_20260913")
os.makedirs(OUT, exist_ok=True)
S3 = "mn5s3_44420710"


def mean(v):
    return sum(v) / len(v)


def joint_fit(pts, c):
    """flat level L below c, power law L + s*log(x/c) above; L and s by joint
    least squares (the archived fit sets L to the mean of the flat segment
    first, then fits s with continuity)."""
    lo = [(x, y) for x, y in pts if x < c]
    hi = [(x, y) for x, y in pts if x >= c]
    if len(lo) < 2 or len(hi) < 3:
        return None
    # unknowns L, s: rows (1, 0) for lo, (1, log(x/c)) for hi
    a11 = len(lo) + len(hi); a12 = sum(math.log(x / c) for x, _ in hi); a22 = sum(math.log(x / c) ** 2 for x, _ in hi)
    b1 = sum(math.log(y) for _, y in lo) + sum(math.log(y) for _, y in hi)
    b2 = sum(math.log(x / c) * math.log(y) for x, y in hi)
    det = a11 * a22 - a12 * a12
    if abs(det) < 1e-12:
        return None
    L = (b1 * a22 - b2 * a12) / det
    s = (a11 * b2 - a12 * b1) / det
    rss = sum((math.log(y) - L) ** 2 for _, y in lo) + sum((math.log(y) - L - s * math.log(x / c)) ** 2 for x, y in hi)
    return c, L, s, rss


def smooth_fit(pts):
    """y = L / (1 + (x/c)^k): flat, then a power law of slope -k, with a
    smooth crossover of width set by k. Grid search over c and k."""
    best = None
    for c in range(800, 3200, 8):
        for k10 in range(5, 60):
            k = k10 / 10
            # L by least squares in log space given c, k
            z = [math.log(y) + math.log(1 + (x / c) ** k) for x, y in pts]
            L = mean(z)
            rss = sum((zz - L) ** 2 for zz in z)
            if best is None or rss < best[3]:
                best = (c, L, k, rss)
    return best


def main():
    log = open(os.path.join(OUT, "k0_audit.txt"), "w")

    def P(*a):
        s = " ".join(str(x) for x in a)
        print(s); log.write(s + "\n")

    # ------------------------------------------------------------ stage 3
    rate, bad = s3_load(S3, "rate")
    cl = s3_cells(rate)
    A = by_ctx(cl, "A")
    wall = mean([v for (s, *_), v in cl.items() if s == "C"])
    reps = {ctx: v for (ctx, k, rc), v in A.items()}
    ctxs = sorted(reps)
    pts = [(c, mean(reps[c])) for c in ctxs]
    P("=== K0.2 stage-3 dense scan (mn5s3_44420710), series A, per-node M msg/s; wall", f"{wall:.1f}")
    P("ctx  pass1 pass2 pass3  mean")
    with open(os.path.join(OUT, "s3_seriesA_points.csv"), "w") as f:
        f.write("ctx,pass,per_node_mmps\n")
        for c in ctxs:
            for i, v in enumerate(reps[c]):
                f.write(f"{c},{i+1},{v:.3f}\n")
            P(f"{c:>5} " + " ".join(f"{v:6.1f}" for v in reps[c]) + f"  {mean(reps[c]):6.1f}")
    c0, L0, s0, rss0 = fit_break(pts)
    P(f"\narchived profile fit: break {c0:.0f}, flat {math.exp(L0):.1f}, slope {s0:.3f}, rss {rss0:.5f}")
    P("residuals (log): " + " ".join(f"{c}:{(math.log(y) - (L0 if c < c0 else L0 + s0 * math.log(c / c0))):+.3f}" for c, y in pts))
    grid = sorted(set(list(range(1000, 2049, 8)) + ctxs))
    jf = [joint_fit(pts, c) for c in grid]
    jf = [j for j in jf if j]
    jb = min(jf, key=lambda t: t[3])
    P(f"joint level/slope fit, grid 1000..2048 step 8: break {jb[0]:.0f}, flat {math.exp(jb[1]):.1f}, slope {jb[2]:.3f}, rss {jb[3]:.5f}")
    near = sorted(jf, key=lambda t: t[3])[:8]
    P("  next-best breakpoints (rss within): " + ", ".join(f"{t[0]}:{t[3]:.5f}" for t in near))
    within = [t[0] for t in jf if t[3] <= jb[3] * 1.10]
    P(f"  breakpoints within 10% of the best rss: {min(within)}..{max(within)}")
    for pin in (1024, 1344, 1408, 1536, 1736):
        P(f"  archived model pinned at {pin}: rss x{fit_at(pts, pin)/rss0:.2f}")
    sm = smooth_fit(pts)
    P(f"smooth crossover y = L/(1+(x/c)^k): c {sm[0]}, L {math.exp(sm[1]):.1f}, k {sm[2]:.1f}, rss {sm[3]:.5f} (vs break model {rss0:.5f})")
    P(f"  read: the smooth curve fits {'worse' if sm[3] > rss0 else 'better'} (rss ratio {sm[3]/rss0:.2f}); a sharper transition describes these means better, but a curve shape is not a mechanism.")

    # bootstrap variants
    P("\n=== K0.3 bootstrap audit (stage-3 series A)")
    b1 = bootstrap_break(reps, n=2000)
    P(f"(i)  per-context repeat resampling (archived): 2.5..97.5% = {b1[int(0.025*len(b1))]:.0f}..{b1[int(0.975*len(b1))-1]:.0f}; "
      f"distinct values {sorted(set(int(x) for x in b1))}")
    rng = random.Random(20260913)
    npass = min(len(v) for v in reps.values())
    b2 = []
    for _ in range(2000):
        draw = [rng.randrange(npass) for _ in range(npass)]
        p2 = [(c, mean([reps[c][i] for i in draw])) for c in ctxs]
        f = fit_break(p2)
        if f: b2.append(f[0])
    b2.sort()
    P(f"(ii) whole-pass resampling ({npass} passes, mean of the drawn passes): 2.5..97.5% = {b2[int(0.025*len(b2))]:.0f}..{b2[int(0.975*len(b2))-1]:.0f}; "
      f"distinct {sorted(set(int(x) for x in b2))}")
    jk = []
    for leave in range(npass):
        p3 = [(c, mean([v for i, v in enumerate(reps[c]) if i != leave])) for c in ctxs]
        jk.append(fit_break(p3)[0])
    P(f"(iii) leave-one-pass-out breaks: {[int(x) for x in jk]}")
    pp = []
    for i in range(npass):
        p4 = [(c, reps[c][i]) for c in ctxs]
        pp.append(fit_break(p4))
    P("(iv) per-pass fits: " + "; ".join(f"pass {i+1}: break {f[0]:.0f} slope {f[2]:.2f}" for i, f in enumerate(pp)))
    P("  read: three passes of one job; the intervals are conditional on this job's fabric state and node set,")
    P("  and the breakpoint grid is discrete (observed counts and midpoints), so the CI edges are grid points.")

    # ------------------------------------------------------------ stage 2 slope
    P("\n=== K0.2 stage-2 collapse tail (a2_stage2.csv): the -0.970 fit")
    rows = list(csv.DictReader(open(os.path.join(HERE, "results/axisICM_mn5/a2_stage2.csv"))))
    sel = [r for r in rows if r["engaged"] == "1" and r["pes_per_node"] == "4" and r["cell"] == "full"
           and r["arm"] == "rate" and r["rc_per_pe"] in ("8", "16")]
    g = defaultdict(list)
    for r in sel:
        g[(int(r["rc_per_pe"]), int(r["npes"]), int(r["ctx_per_nic"]), r["stamp"])].append(float(r["mmps"]))
    P("rc npes   ctx  per-PE  stamp")
    for k in sorted(g):
        P(f"{k[0]:>2} {k[1]:>4} {k[2]:>5} {mean(g[k]):7.1f}  {k[3]}")
    post = [(k[2], mean(v)) for k, v in g.items() if k[2] > 1500]
    if len(post) >= 3:
        X = [math.log(x) for x, _ in post]; Y = [math.log(y) for _, y in post]
        mx, my = mean(X), mean(Y)
        sxx = sum((x - mx) ** 2 for x in X); sxy = sum((x - mx) * (y - my) for x, y in zip(X, Y))
        s = sxy / sxx; b = my - s * mx
        ssr = sum((y - (b + s * x)) ** 2 for x, y in zip(X, Y)); sst = sum((y - my) ** 2 for y in Y)
        P(f"log-log OLS over {len(post)} post-knee cells (ctx > 1500): slope {s:.3f}, R^2 {1 - ssr/sst:.3f}, "
          f"intersect with wall 131.2 M/PE at {math.exp((math.log(131.2) - b) / s):.0f} ctx")
    P("  read: this slope belongs to these cells (RC 8/16, 128-400 PEs, several jobs), not to the dense scan (-1.26).")

    # ------------------------------------------------------------ tails
    P("\n=== K0.4 tail statistics: stage-3 latency arm, per-rank p99 (us)")
    lat, _ = s3_load(S3, "lat")
    t = defaultdict(list)
    for r in lat:
        if int(r["pe"]) % 2 == 0 and float(r["p99_ns"]) > 0:
            t[(r["series"], int(r["rc_per_pe"]) * int(r["cycle_peers"]))].append(float(r["p99_ns"]) / 1e3)
    P("series   ctx   mean   max    min   ranks   (pooled p99 not available: no raw samples archived)")
    for k in sorted(t):
        v = t[k]
        P(f"{k[0]:>6} {k[1]:>5} {mean(v):6.0f} {max(v):6.0f} {min(v):6.0f} {len(v):>5}")
    P("  read: mean-of-p99 rises from ~1.2 ms at 640 to ~1.5 ms at 2,032 under load; the 2-peer control is 0.27 ms mean, 0.44 ms worst rank.")

    # ------------------------------------------------------------ spreads
    P("\n=== K0.5 per-PE spread (min over PEs / mean over PEs) of every stage-3 rate cell")
    g2 = defaultdict(list)
    for r in rate:
        g2[(r["series"], int(r["rc_per_pe"]) * int(r["cycle_peers"]), int(r["rep"]))].append(float(r["mmps"]))
    worst = sorted(((min(v) / mean(v), k) for k, v in g2.items()))[:6]
    P("  worst six: " + ", ".join(f"{k[0]}/{k[1]}/p{k[2]}={x:.2f}" for x, k in worst))
    P("  read: tight spreads do not exclude a fabric-wide slowdown; the three failed 32-node jobs were uniformly slow.")
    log.close()
    print("\nwritten", os.path.join(OUT, "k0_audit.txt"))


if __name__ == "__main__":
    main()
