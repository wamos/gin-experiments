#!/usr/bin/env python3
"""Message-rate ladder analyzer: gates + per-block tables for results/ladder/<stamp>.

Usage: analyze_ladder.py <stamp> [--tex]
Reads minigda_rate.csv, lib_rate.csv, wire.csv, raw.log. Prints, per block,
medians and ranges of M msg/s over repeats, per-QP and per-thread rates, and
the gate results (G1-G6). Stdlib only.
"""
import csv, os, re, sys, statistics as st
from collections import defaultdict

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
stamp = sys.argv[1]
OUT = os.path.join(HERE, "results", "ladder", stamp)

def rows(name):
    p = os.path.join(OUT, name)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []

mg = rows("minigda_rate.csv"); wire = rows("wire.csv")
# lib_rate.csv: the sec43 bench builds append extra CSV columns after the
# e3e9 header, so parse positionally: first 10 fields + sm_mhz (15th) and the
# trailing rep,pair,cell,cfg.
lib = []
for ln in open(os.path.join(OUT, "lib_rate.csv")).read().splitlines()[1:]:
    f = ln.split(",")
    if len(f) < 19: continue
    lib.append(dict(mode=f[0], host=f[1], transport=f[2], bytes=f[3], ctas=f[4], threads=f[5], iters=f[6],
                    msgs=f[7], ms=f[8], mmps=f[9], sm_mhz=f[14], rep=f[-4], pair=f[-3], cell=f[-2], cfg=f[-1]))
raw = open(os.path.join(OUT, "raw.log")).read() if os.path.exists(os.path.join(OUT, "raw.log")) else ""

# ---- cells: key = (cell, cfg) -> list of (rep, mops, threads, qps, posts, sm_mhz, host)
cells = defaultdict(list)
for r in mg:
    q = int(r["qps"]); s = int(r["submitters"])
    mode = r["mode"]
    if mode == "msgrate_rr":            thr = 1
    elif mode in ("msgrate_multi", "msgrate_warp"): thr = q * s
    else:                                thr = q          # one thread per QP (cta / packed)
    sms = 1 if mode in ("msgrate_packed", "msgrate_rr") else q
    mc = re.search(r"_c(\d+)_", r["cfg"])          # packed --ctas C (add-on blocks B5/B6/C5)
    if mode == "msgrate_packed" and mc: sms = int(mc.group(1))
    cells[(r["cell"], r["cfg"])].append(dict(rep=int(r["rep"]), mops=float(r["mops"]), thr=thr,
        qps=q, sms=sms, batch=int(r["batch"]), posts=int(r["posts"]), sm=float(r["sm_mhz"]),
        host=r["host"], stack="minigda"))
for r in lib:
    c = int(r["ctas"]); t = int(r["threads"])
    m = re.search(r"rc(\d+)|ctx(\d+)", r["cfg"]); q = int(next(g for g in m.groups() if g)) if m else c
    cells[(r["cell"], r["cfg"])].append(dict(rep=int(r["rep"]), mops=float(r["mmps"]), thr=c * t,
        qps=q, sms=c, batch=-1, posts=int(float(r["msgs"])), sm=float(r["sm_mhz"]), host=r["host"],
        stack=r["mode"].split("_")[0]))

def med(v): return st.median(v)
def fmt(v): return f"{v:.3g}" if v < 10 else f"{v:.1f}"

# ---- wire: per (cellno, rep) initiator xmit delta
wsnap = defaultdict(dict)
for w in wire:
    wsnap[(int(w["cellno"]), int(w["rep"]), w["host"])][w["when"]] = (int(w["xmit_pkts"]), int(w["rcv_pkts"]))
# map cell rows to cellno via raw.log order: "### cell=N rep=R cell/cfg"
order = re.findall(r"### cell=(\d+) rep=(\d+) (\S+?)/(\S+) \|", raw)
cellno = {(int(rp), c, cfg): int(n) for n, rp, c, cfg in order}

gates = []
def gate(name, ok, detail): gates.append((name, ok, detail)); return ok

# G1 validate
nval = len(re.findall(r"VALIDATE", raw)); nbad = len(re.findall(r"mismatched=[1-9]", raw))
ncells = sum(len(v) for v in cells.values())
gate("G1 validate", nbad == 0 and nval >= sum(len(v) for k, v in cells.items() if v[0]["stack"] == "minigda"),
     f"VALIDATE lines={nval} mismatched!=0: {nbad} (mini-gda rows={sum(len(v) for k,v in cells.items() if v[0]['stack']=='minigda')})")

# G2 wire delta = posts +-1% (initiator xmit)
wire_bad = []; wire_n = 0
for (c, cfg), rs in cells.items():
    for r in rs:
        n = cellno.get((r["rep"], c, cfg)); 
        if n is None: continue
        sn = wsnap.get((n, r["rep"], r["host"]))
        if not sn or "pre" not in sn or "post" not in sn: continue
        d = sn["post"][0] - sn["pre"][0]; wire_n += 1
        # mgda_bench runs an untimed warmup launch first: max(4096, 4*S) posts
        # per CTA (per QP), or in total for --rr. Library benches: none known.
        if r["stack"] == "minigda":
            s_ = r["thr"] // r["qps"] if r["qps"] else 1
            w = max(4096, 4 * s_); warm = w if cfg.startswith("rr") else w * r["qps"]
        else:
            # ibgda_bench: --warmup 100 of --iters 1000 (10 %); gin_bench: 200 of
            # 1000 (20 %), plus a little control traffic (tolerance 3 %).
            warm = int(r["posts"] * (0.1 if r["stack"] == "msgrate" else 0.2))
        exp = r["posts"] + warm
        r["wire"] = d / exp
        tol = 0.01 if r["stack"] == "minigda" else 0.03
        if abs(d - exp) > tol * exp + 2000: wire_bad.append((c, cfg, r["rep"], d, exp))
gate("G2 wire", not wire_bad, f"{wire_n} bracketed cells (initiator xmit vs posts+warmup); off by >1%: " + ("; ".join(f"{c}/{cfg} r{rp}: {d} vs {p}" for c, cfg, rp, d, p in wire_bad[:6]) or "none"))

def m(c, cfg): v = cells.get((c, cfg)); return med([x["mops"] for x in v]) if v else None
# G3 anchors
a1, a16 = m("B1", "packed_q32_b1"), m("B1", "packed_q32_b16")
# refs: old byte-copy writer 19.2 / 32.4 (results/sec62b/20260903T103228Z, stamp 20260910T201423Z);
# lean writer 30.5 / 89.8 (stamp 20260910T214725Z). Pass if within 5 % of either.
def near(x, r): return x is not None and abs(x - r) / r < .05
gate("G3 anchors", (near(a1, 19.2) and near(a16, 32.4)) or (near(a1, 30.5) and near(a16, 89.8)) or (near(a1, 41.0) and near(a16, 129.7)),
     f"packed_q32 b1={a1} b16={a16} (refs: byte-copy writer 19.2/32.4; lean writer 30.5/89.8; lean+no-division 41/129.7 audit)")
# G4 A3 K=1 == A1 b1; flat in K
r1 = m("A3", "rr_q1_b1")
b1 = next((med([x["mops"] for x in v]) for k, v in cells.items() if k[0] == "A1" and k[1].endswith("_q1_b1")), None)
rrs = [m("A3", f"rr_q{k}_b1") for k in (1, 2, 4, 8, 32)]
gate("G4 rr", r1 is not None and b1 and abs(r1 - b1) / b1 < .05 and all(x and abs(x - r1) / r1 < .05 for x in rrs),
     f"rr K=1 {r1} vs A1 b1 {b1}; rr over K: {rrs}")
# G5 rep spread
spread = []
for k, rs in cells.items():
    v = [x["mops"] for x in rs]
    if len(v) >= 2:
        mm = med(v); w = max(abs(x - mm) / mm for x in v)
        if w > .05: spread.append((k, w, v))
gate("G5 spread", not spread, "worst: " + ("; ".join(f"{c}/{cfg} {w*100:.1f}% {v}" for (c, cfg), w, v in sorted(spread, key=lambda t: -t[1])[:6]) or "all within 5%"))
# G6 NVSHMEM ceiling
nv16 = m("C4", "nv372_rc16_c16_t256")
gate("G6 nvshmem", nv16 is not None and 250 <= nv16 <= 258, f"rc16 = {nv16} (need 250-258)")

print(f"# ladder {stamp}: {ncells} rows in {len(cells)} cells")
for n, ok, d in gates: print(f"{'PASS' if ok else 'FAIL'} {n}: {d}")
print()

def block(title, keys, note=""):
    print(f"## {title}" + (f"  ({note})" if note else ""))
    print("cell | cfg | threads | QPs | SMs | WQE/db | M msg/s med | range | n | per QP | per thread | wire/(posts+warm)")
    for k in keys:
        rs = cells.get(k)
        if not rs: print(f"{k[0]} | {k[1]} | (missing)"); continue
        v = sorted(x["mops"] for x in rs); mm = med(v); r0 = rs[0]
        wr = [x.get("wire") for x in rs if "wire" in x]
        print(f"{k[0]} | {k[1]} | {r0['thr']} | {r0['qps']} | {r0['sms']} | {r0['batch'] if r0['batch']>0 else 'lib'} | "
              f"{fmt(mm)} | {fmt(v[0])}-{fmt(v[-1])} | {len(v)} | {fmt(mm/r0['qps'])} | {fmt(mm/r0['thr'])} | "
              f"{min(wr):.3f}-{max(wr):.3f}" if wr else
              f"{k[0]} | {k[1]} | {r0['thr']} | {r0['qps']} | {r0['sms']} | {r0['batch']} | {fmt(mm)} | {fmt(v[0])}-{fmt(v[-1])} | {len(v)} | {fmt(mm/r0['qps'])} | {fmt(mm/r0['thr'])} | -")
    print()

bykey = defaultdict(list)
for k in cells: bykey[k[0]].append(k)
def sortkey(k):
    nums = [int(x) for x in re.findall(r"\d+", k[1])]; return (k[1].split("_")[0], nums)
for b, title in [("A1", "A1 one thread, one QP, batch sweep (o5p2)"), ("A2", "A2 ordering builds + UAR control"),
                 ("A3", "A3 one thread round-robin over K QPs"), ("A4", "A4 S threads share one QP, per-WQE doorbell (thread-granular)"),
                 ("A5", "A5 GDAKI per-put doorbell control"),
                 ("B1", "B1 one warp, QP per lane, one SM (packed)"), ("B2", "B2 one thread per QP, one QP per CTA"),
                 ("B4", "B4 batch sweep at 16 QPs (one QP per CTA)"),
                 ("C1", "C1 one QP, warp-coalesced shared submission"), ("C2", "C2 QPs at 256 threads each, warp-coalesced"),
                 ("C3", "C3 512 threads fixed, warp-coalesced"), ("C4", "C4 NVSHMEM 3.7.2 reference"),
                 ("B5", "B5 64 QPs, one thread per QP, spread over 1..64 CTAs (packed --ctas)"),
                 ("B6", "B6 128/256 QPs on one SM, one thread per QP (cap raised to 256)"),
                 ("C5", "C5 1..8 CTAs of 32 QPs, one thread per QP (32..256 QPs)"),
                 ("C6", "C6 plateau check: warp-coalesced with a 4096-slot SQ (was 1024)"),
                 ("E2", "E2 thread-granular shared QP with deferred doorbell (negative control)")]:
    if bykey.get(b): block(title, sorted(bykey[b], key=sortkey))

# ---- tab:ladder rows (the paper reports per QP; per thread kept for the README)
ROWS = [  # (label, cell, cfg)
    ("one thread, one QP, per-WQE doorbell",            "A1", "*_q1_b1"),
    ("one thread, one QP, 16 WQEs per doorbell",        "A1", "*_q1_b16"),
    ("32 threads share one QP, lock per WQE",           "A4", "multi_q1_s32_b1"),
    ("one warp shares one QP, warp-coalesced, 32/db",   "C1", "warp_q1_s32_b32"),
    ("256 threads share one QP, warp-coalesced, 32/db", "C1", "warp_q1_s256_b32"),
    ("one warp, QP per lane, one SM, per-WQE doorbell", "B1", "packed_q16_b1"),
    ("16 threads, QP per CTA, 16 SMs, per-WQE doorbell","B2", "cta_q16_b1"),
    ("16 threads, QP per CTA, 16 SMs, 16/db",           "B2", "cta_q16_b16"),
    ("one warp, QP per lane, one SM, 16/db",            "B1", "packed_q32_b16"),
    ("64 threads, QP per CTA, 64 SMs, 16/db",           "B2", "cta_q64_b16"),
    ("16 CTAs x 256 threads, 16 QPs, warp-coalesced",   "C2", "warp_q16_s256_b32"),
    ("32 CTAs x 256 threads, 32 QPs, warp-coalesced",   "C2", "warp_q32_s256_b32"),
    ("NVSHMEM 3.7.2, 16 CTAs x 256 threads, 16 RC QPs", "C4", "nv372_rc16_c16_t256"),
    ("NVSHMEM 3.7.2, 32 CTAs x 256 threads, 32 RC QPs", "C4", "nv372_rc32_c32_t256"),
]
print("## tab:ladder rows")
print("row | threads | QPs | SMs | WQE/db | M msg/s | per QP | per thread | n")
for label, c, cfg in ROWS:
    if cfg.startswith("*"):
        cfg = next((k[1] for k in cells if k[0] == c and k[1].endswith(cfg[1:])), cfg)
    rs = cells.get((c, cfg))
    if not rs: print(f"{label} | (missing {c}/{cfg})"); continue
    v = [x["mops"] for x in rs]; mm = med(v); r0 = rs[0]
    print(f"{label} | {r0['thr']} | {r0['qps']} | {r0['sms']} | {r0['batch'] if r0['batch']>0 else '32 (lib)'} | {fmt(mm)} | {fmt(mm/r0['qps'])} | {fmt(mm/r0['thr'])} | {len(v)}")
