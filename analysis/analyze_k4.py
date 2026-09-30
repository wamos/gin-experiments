#!/usr/bin/env python3
"""K4: tables for results/knee_review/<stamp>/k4_rate.csv
(run_k4_mn5.sh). One row per driver PE per cell. Arms: uni = PE0 drives its
K ring successors (sender-side active = A, each receiver serves A/K QPs from
one sender); all = every PE drives (each receiver serves K senders x A/K =
A responder QPs and sends at the same time). Engagement as in analyze_k1.
Usage: python analyze_k4.py <stamp>
"""
import csv, os, sys
from collections import defaultdict
from analyze_k1 import load, fl, engaged, mean

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def med(v):
    v = sorted(v); return v[len(v) // 2]


def main(stamps):
    for stamp in stamps:
        rows = load(stamp)
        print("=" * 78)
        print(f"=== {stamp}: {len(rows)} rows")
        bad = [(r["tag"], r["pe"], engaged(r)) for r in rows if engaged(r)]
        good = [r for r in rows if not engaged(r)]
        print(f"    engaged {len(good)}, rejected {len(bad)}")
        for t, pe, w in bad:
            print(f"    !! {t} pe{pe}: {' '.join(w)}")
        pf = [r for r in good if r["arm"] == "pf_anchor"]
        if pf:
            print("\n-- preflight anchors (stock msgrate, even -> odd pairs at once; stage-1 ref 257.4)")
            by = defaultdict(list)
            for r in pf:
                by[r["tag"]].append(fl(r["mmps"]))
            for t, v in by.items():
                print(f"   {t:<14} pairs={len(v)} min={min(v):.1f} med={med(v):.1f} max={max(v):.1f}")
        aq = [r for r in good if r["mode"] == "activeqp"]
        cells = defaultdict(list)
        for r in aq:
            cells[(r["arm"], int(r["active"]), int(r["peers"]), int(r["rep"]))].append(r)
        for arm in ("uni", "all", "half", "uni_thread", "all_thread"):
            ks = sorted(k for k in cells if k[0] == arm)
            if not ks:
                continue
            print(f"\n-- arm {arm}")
            print("   active peers per-peer rep  PE0    drivers(min/med/max)   sum   drain%  wire  n")
            agg = defaultdict(list)
            for k in ks:
                rs = cells[k]
                v = [fl(r["mmps"]) for r in rs]
                pe0 = [fl(r["mmps"]) for r in rs if r["pe"] == "0"]
                post = mean([fl(r["post_ms"]) for r in rs if r["pe"] == "0"] or [0]); drain = mean([fl(r["drain_ms"]) for r in rs if r["pe"] == "0"] or [0])
                wire = mean([fl(r["xmit_bpm"]) for r in rs if r["pe"] == "0"] or [float("nan")])
                print(f"   {k[1]:>6} {k[2]:>5} {k[1]//k[2]:>8} {k[3]:>3} {pe0[0] if pe0 else float('nan'):6.1f}   "
                      f"{min(v):6.1f}/{med(v):6.1f}/{max(v):6.1f} {sum(v):7.1f} {100*drain/(post+drain) if post+drain else 0:6.1f}% {wire:5.1f} {len(v):>2}")
                if pe0:
                    agg[(k[1], k[2])].append(pe0[0])
            if arm in ("half", "all"):
                print("   per-PE rate, mean over reps:")
                byk = defaultdict(lambda: defaultdict(list))
                for k in ks:
                    for r in cells[k]:
                        byk[(k[1], k[2])][int(r["pe"])].append(fl(r["mmps"]))
                for (A, K), d in sorted(byk.items()):
                    print(f"   {A:>6} K={K}: " + "  ".join(f"pe{pe}={mean(v):5.1f}" for pe, v in sorted(d.items())))
            print("   PE0 rate by (active, peers), mean over reps:")
            byA = defaultdict(dict)
            for (A, K), v in agg.items():
                byA[A][K] = mean(v)
            Ks = sorted({K for A in byA for K in byA[A]})
            print("   active " + " ".join(f"K={K:>2}" for K in Ks))
            for A in sorted(byA):
                print(f"   {A:>6} " + " ".join(f"{byA[A][K]:5.1f}" if K in byA[A] else "    -" for K in Ks))
        # the contrast: same (A, K) uni vs all (PE0 and per-driver median)
        uni = {(k[1], k[2]): cells[k] for k in cells if k[0] == "uni"}
        al = {(k[1], k[2]): cells[k] for k in cells if k[0] == "all"}
        common = sorted(set(uni) & set(al))
        if common:
            print("\n-- uni vs all at the same sender-side active set (PE0 rate, mean over reps; all: median over the 8 drivers)")
            print("   active peers    uni PE0    all PE0   all med   all/uni")
            u = defaultdict(list); a0 = defaultdict(list); am = defaultdict(list)
            for k in cells:
                A, K = k[1], k[2]
                pe0 = [fl(r["mmps"]) for r in cells[k] if r["pe"] == "0"]
                if k[0] == "uni" and pe0: u[(A, K)].append(pe0[0])
                if k[0] == "all":
                    if pe0: a0[(A, K)].append(pe0[0])
                    am[(A, K)].append(med([fl(r["mmps"]) for r in cells[k]]))
            for (A, K) in common:
                print(f"   {A:>6} {K:>5} {mean(u[(A,K)]):9.1f} {mean(a0[(A,K)]):9.1f} {mean(am[(A,K)]):9.1f} {mean(am[(A,K)])/mean(u[(A,K)]):8.2f}")


if __name__ == "__main__":
    main(sys.argv[1:])
