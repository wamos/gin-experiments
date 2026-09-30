#!/usr/bin/env python3
"""K5.1 (MN5): tables for results/knee_review/<stamp>/k51_rate.csv
(run_k51_mn5.sh). Rows are per driver PE per cell. Engagement: rcode 0,
validate_bad 0/na, handler CPU_with_gdrcopy, and for DC cells the DCI line
"<N>dci_shared0_excl<N>" with N = CTAs (one exclusive DCI per CTA).
Usage: python analyze_k51.py <stamp>
"""
import csv, os, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fl(x):
    try: return float(x)
    except (TypeError, ValueError): return float("nan")


def med(v):
    v = sorted(v); return v[len(v) // 2]


def engaged(r):
    why = []
    if r["rcode"] != "0": why.append("rc=" + r["rcode"])
    if r["validate_bad"] not in ("0", "na", ""): why.append("validate_bad=" + r["validate_bad"])
    if r["handler"] != "CPU_with_gdrcopy": why.append("handler=" + r["handler"])
    if r["tr"] == "dc" and r["dci_line"] != f"{r['ctas_cfg']}dci_shared0_excl{r['ctas_cfg']}":
        why.append("dci=" + r["dci_line"])
    if r["err_delta"] not in ("0", "na"): why.append("err=" + r["err_delta"])
    return why


def main(stamps):
    for stamp in stamps:
        p = os.path.join(HERE, "results", "knee_review", stamp, "k51_rate.csv")
        raw = list(csv.reader(open(p))); hdr = raw[0]; rows = []
        for r in raw[1:]:
            if len(r) == len(hdr) - 5:          # pre-SEC43 binary (mn5c): 24 base columns
                r = r[:24] + ["", "", "", "", ""] + r[24:]
            rows.append(dict(zip(hdr, r)))
        print("=" * 78); print(f"=== {stamp}: {len(rows)} rows")
        bad = [(r["tag"], r["pe"], engaged(r)) for r in rows if engaged(r)]
        good = [r for r in rows if not engaged(r)]
        print(f"    engaged {len(good)}, rejected {len(bad)}")
        for t, pe, w in bad: print(f"    !! {t} pe{pe}: {' '.join(w)}")
        cells = defaultdict(lambda: defaultdict(list))   # key -> rep -> per-PE rates
        wire = defaultdict(list)
        for r in good:
            k = (r["arm"], r["geom"], r["tr"], int(r["num_dct"]), int(r["ctas_cfg"]), int(r["threads_cfg"]),
                 int(r["peers"]), int(r["burst"]), int(r["stride"]), r["hca"])
            cells[k][r["rep"]].append(fl(r["mmps"]))
            if r["pe"] == "0": wire[k].append(fl(r["xmit_bpm"]))
        for arm in ("pf_anchor", "sw", "one", "nic"):
            ks = sorted(k for k in cells if k[0] == arm)
            if not ks: continue
            print(f"\n-- arm {arm}: per-PE M msg/s, median over PEs then over reps (min..max of the per-rep medians)")
            print("   geom tr  dct dci/ctas thr   K burst stride hca      median      min    max  reps  wire")
            for k in ks:
                reps = [med(v) for v in cells[k].values()]
                w = sum(wire[k]) / len(wire[k]) if wire[k] else float("nan")
                print(f"   {k[1]:<4} {k[2]:<3} {k[3]:>3} {k[4]:>8} {k[5]:>3} {k[6]:>3} {k[7]:>5} {k[8]:>6} {k[9]:<8} {med(reps):9.2f} {min(reps):8.2f} {max(reps):6.2f} {len(reps):>4} {w:5.1f}")
        # the switch cost: per-op vs fixed within the same setting
        print("\n-- per-WQE destination switch: K=3 per-op / K=1 fixed, same geometry and DCI count")
        for k in sorted(cells):
            if k[6] == 3 and k[7] == 0:
                k1 = (k[0], k[1], k[2], k[3], k[4], k[5], 1, 0, k[8], k[9])
                if k1 in cells:
                    a = med([med(v) for v in cells[k].values()]); b = med([med(v) for v in cells[k1].values()])
                    per_dci = a / k[4]
                    print(f"   {k[0]:<4} {k[2]} dct={k[3]} dci={k[4]:>2} thr={k[5]:>3} hca={k[9]:<7}: per-op {a:7.2f} vs fixed {b:7.2f} = {a/b:5.3f}; per DCI {per_dci:6.3f} M/s -> {1e3/per_dci if per_dci else 0:6.2f} us per switch-op")


if __name__ == "__main__":
    main(sys.argv[1:])
