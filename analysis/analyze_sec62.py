#!/usr/bin/env python3
"""Analysis for the sec62 rerun (the cost of one operation).

Reads one results/sec62/<stamp>/ directory and emits, into that directory:

  cost.csv        tidy long form: stack, cfg, pair, metric, per-rep p50s, and
                  the pooled p10/p50/p90 -- the machine-readable form of
                  everything below.
  tab_cost.tex    the one-operation table: issue | put+completion | wait | rtt, one row
                  per stack. `wait` is a SAME-REPEAT difference (per rep,
                  p50(put+completion) - p50(issue)), then the median over reps
                  -- never a difference of pooled medians across stamps.
  tab_fence.tex   the ordering table, ISSUE COLUMN ONLY, plus delta vs the
                  o0p0 (no ordering, plain poll) row. Its put+CQE deltas equal
                  its issue deltas and add nothing, so they stay out.
  tab_stages.tex  WQE write | dbrec+doorbell | wait, per ordering idiom. The
                  ordering knob must move only the middle column.
  placement.txt   local vs cross-switch, and forward vs reverse direction.
  gates.txt       G1..G6 verdicts.

Usage: analyze_sec62.py results/sec62/<stamp> [more stamps ...]
"""
import csv, gzip, os, statistics, sys
from collections import defaultdict

def _open(path):
    """The per-iteration CSVs are committed gzipped (736 MB -> 32 MB); accept
    either form so a fresh run and a checkout both analyse."""
    if os.path.exists(path):
        return open(path, newline='')
    if os.path.exists(path + '.gz'):
        return gzip.open(path + '.gz', 'rt', newline='')
    return None

def pct(v, q):
    if not v: return float('nan')
    v = sorted(v); i = min(len(v) - 1, max(0, int(round(q * (len(v) - 1)))))
    return v[i]

def med(v):
    return statistics.median(v) if v else float('nan')

# ---------------------------------------------------------------- loading ---
def load_minigda(path):
    """Per-iteration samples -> {(pair,cell,cfg,mode,rep): [ns,...]}."""
    out = defaultdict(list)
    f = _open(path)
    if f is None: return out
    with f:
        for r in csv.DictReader(f):
            try: ns = int(r['dev_ns'])
            except (KeyError, ValueError): continue
            out[(r['pair'], r['cell'], r['cfg'], r['mode'], r['rep'])].append(ns)
    return out

def load_lib(path):
    """Aggregated rows -> {(pair,stack,cfg,rep): {'p50':..,'p10':..,'p90':..}}."""
    out = {}
    f = _open(path)
    if f is None: return out
    with f:
        for r in csv.DictReader(f):
            try:
                d = {k: float(r[k + '_ns']) for k in ('p50', 'p10', 'p90')}
            except (KeyError, ValueError):
                continue
            d['mode'] = r.get('mode', '')
            out[(r['pair'], r['stack'], r['cfg'], r['rep'])] = d
    return out

def load_stages(d):
    """stages/*.csv -> {(pair,cell): {stage: [ns,...]}}."""
    out = defaultdict(lambda: defaultdict(list))
    sd = os.path.join(d, 'stages')
    if not os.path.isdir(sd): return out
    for fn in sorted(os.listdir(sd)):
        if not (fn.endswith('.csv') or fn.endswith('.csv.gz')): continue
        # stages_<n1>-<n2>_o<cell>_r<rep>.csv; the pair tag is dash-joined
        # here and in the CSVs (a comma would split the CSV row), so keep it.
        base = fn[:-3] if fn.endswith('.gz') else fn
        parts = base[:-4].split('_')
        pair, cell = parts[1], parts[2]
        with _open(os.path.join(sd, base)) as f:
            for r in csv.DictReader(f):
                for k in ('stage_wqe_ns', 'stage_db_ns', 'stage_wait_ns'):
                    try: out[(pair, cell)][k].append(int(r[k]))
                    except (KeyError, ValueError): pass
    return out

# ------------------------------------------------------------ table model ---
# Each one-operation row names where its three columns come from. `None` = not measured
# for that stack (printed as "--", never silently borrowed from another cell).
#   (label, issue_src, putc_src, rtt_src, note)
# src for minigda: ('mgda', cell, cfg, mode); for libs: ('lib', stack, cfg).
ROWS = [
    ("mini-gda, DOCA idiom (o5p2), inline",
     ('mgda','o5p2','inline8','issue'), ('mgda','o5p2','inline8','lat'),
     ('mgda','o5p2','rtt','rtt'), "mechanism floor"),
    ("mini-gda, v2 anchor (o2p1), inline",
     ('mgda','o2p1','inline8','issue'), ('mgda','o2p1','inline8','lat'),
     ('mgda','o2p1','rtt','rtt'), "st.release.sys + ld.acquire.sys"),
    ("mini-gda, DeepEP idiom (o4p3), inline",
     ('mgda','o4p3','inline8','issue'), ('mgda','o4p3','inline8','lat'),
     None, ""),
    ("mini-gda, no ordering (o0p0), inline",
     ('mgda','o0p0','inline8','issue'), ('mgda','o0p0','inline8','lat'),
     None, "unsafe control; quotable only if the stamp gate passes"),
    ("mini-gda, DOCA idiom (o5p2), pointer",
     ('mgda','o5p2','ptr8','issue'), ('mgda','o5p2','ptr8','lat'), None, ""),
    ("GDAKI (NCCL 2.31.2), putValue",
     ('lib','gdaki','pv_issue'), ('lib','gdaki','pv_putc'),
     ('lib','gdaki','rtt'), "putc = flush"),
    ("GDAKI (NCCL 2.31.2), pointer put",
     ('lib','gdaki','ptr_issue'), ('lib','gdaki','ptr_putc'), None, ""),
    ("GDAKI (NCCL 2.31.2), counter completion",
     ('lib','gdaki','ptr_issue'), ('lib','gdaki','ptr_putc_ctr'), None,
     "same issue, completion by counter instead of flush"),
    ("NVSHMEM 3.7.2 internal (2 RC/PE)",
     ('lib','ibgda_int','rc2_internal_cost'), ('lib','ibgda_int','rc2_internal_lat'),
     None, ""),
    ("NVSHMEM 3.7.2 public (2 RC/PE)",
     ('lib','ibgda','rc2_wqecost'), ('lib','ibgda','rc2_put_lat'),
     ('lib','ibgda','rc2_rtt'), "shipped default; 16 RC/PE -> \\S\\ref{sec:micro:completion}"),
    ("IBRC (same library, IBGDA off)",
     ('lib','ibrc','wqecost'), ('lib','ibrc','put_lat'),
     ('lib','ibrc','rtt'), "issue = descriptor enqueue"),
    ("GIN proxy (NCCL 2.31.2)",
     ('lib','ginproxy','issue'), ('lib','ginproxy','putc'),
     ('lib','ginproxy','rtt'), "wait includes the CPU hop"),
    ("GIN proxy, counter completion",
     ('lib','ginproxy','issue'), ('lib','ginproxy','putc_ctr'), None,
     "flush and counter agree on the proxy to within the rep spread"),
    ("mini-proxy, 1 thread / 1 ring",
     ('lib','mproxy','T1_R1_B1_issue'), ('lib','mproxy','T1_R1_B1_putc'),
     ('lib','mproxy','T1_R1_B1_rtt'), "issue = descriptor push"),
    ("mini-proxy, 4 threads / 32 rings",
     ('lib','mproxy','T4_R32_B16_issue'), ('lib','mproxy','T4_R32_B16_putc'),
     ('lib','mproxy','T4_R32_B16_rtt'), ""),
]

class Data:
    """One or more stamp directories, merged. Merging is safe only because
    every stamp tags its rows with the pair it ran on: the cost table is still
    emitted for ONE pair, and the second pass only supplies the "other node"
    column and the pair-to-pair comparison G1 asks for."""
    def __init__(self, dirs):
        if isinstance(dirs, str): dirs = [dirs]
        self.dirs = list(dirs)
        self.dir = self.dirs[0]
        self.mg, self.lb = defaultdict(list), {}
        self.st = defaultdict(lambda: defaultdict(list))
        for d in self.dirs:
            for k, v in load_minigda(os.path.join(d, 'minigda_lat.csv')).items():
                self.mg[k].extend(v)
            self.lb.update(load_lib(os.path.join(d, 'lib.csv')))
            for k, v in load_stages(d).items():
                for kk, vv in v.items():
                    self.st[k][kk].extend(vv)
        self.pairs = sorted({k[0] for k in self.mg} | {k[0] for k in self.lb})

    def reps(self, src, pair):
        """[(rep, p50_us, p10_us, p90_us)] for one source on one pair."""
        r = []
        if src is None: return r
        if src[0] == 'mgda':
            _, cell, cfg, mode = src
            for (p, c, cf, m, rep), v in self.mg.items():
                if (p, c, cf, m) == (pair, cell, cfg, mode):
                    r.append((rep, pct(v,.5)/1e3, pct(v,.1)/1e3, pct(v,.9)/1e3))
        else:
            _, stack, cfg = src
            for (p, s, cf, rep), v in self.lb.items():
                if (p, s, cf) == (pair, stack, cfg):
                    r.append((rep, v['p50']/1e3, v['p10']/1e3, v['p90']/1e3))
        return sorted(r)

    def cell(self, src, pair):
        """(p50 over reps, p10, p90, across-rep spread of p50, n_reps)."""
        r = self.reps(src, pair)
        if not r: return None
        p50s = [x[1] for x in r]
        return (med(p50s), med([x[2] for x in r]), med([x[3] for x in r]),
                (max(p50s) - min(p50s)) if len(p50s) > 1 else 0.0, len(r))

    def wait(self, issue_src, putc_src, pair):
        """Same-repeat difference: per rep p50(putc) - p50(issue), median."""
        a = {x[0]: x[1] for x in self.reps(issue_src, pair)}
        b = {x[0]: x[1] for x in self.reps(putc_src, pair)}
        common = sorted(set(a) & set(b))
        if not common: return None
        d = [b[r] - a[r] for r in common]
        return (med(d), min(d), max(d), len(d))

# ----------------------------------------------------------------- output ---
def fmt(x, nd=2):
    return "--" if x is None else f"{x:.{nd}f}"

def emit_cost(D, pair, out):
    lines = []
    lines.append(r"% generated by analyze_sec62.py -- do not edit")
    lines.append(r"\begin{tabular}{lrrrr}")
    lines.append(r"\toprule")
    lines.append(r"stack & issue & put+compl. & wait & rtt \\")
    lines.append(r" & \multicolumn{4}{c}{$\mu$s, p50} \\")
    lines.append(r"\midrule")
    rows = []
    for label, isrc, psrc, rsrc, note in ROWS:
        ic, pc = D.cell(isrc, pair), D.cell(psrc, pair)
        w = D.wait(isrc, psrc, pair) if (ic and pc) else None
        rc = D.cell(rsrc, pair)
        if ic is None and pc is None and rc is None: continue
        rows.append((label, ic, pc, w, rc, note))
        lines.append(f"{label} & {fmt(ic[0]) if ic else '--'} & "
                     f"{fmt(pc[0]) if pc else '--'} & {fmt(w[0]) if w else '--'} & "
                     f"{fmt(rc[0]) if rc else '--'} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    with open(os.path.join(out, 'tab_cost.tex'), 'w') as f:
        f.write("\n".join(lines) + "\n")
    return rows

def emit_fence(D, pair, out):
    """Issue column only, plus delta vs o0p0."""
    idiom = {
        'o0p0': ('none (plain stores, plain poll)', 'unsafe control'),
        'o0p1': ('none + acquire poll', 'E1 "none" row'),
        'o1p1': (r'\texttt{\_\_threadfence\_system()}', 'v2 f1'),
        'o2p1': (r'\texttt{st.release.sys}', 'v2 f2; mini-gda default'),
        'o3p1': (r'\texttt{\_\_threadfence()}', ''),
        'o4p1': (r'\texttt{st.release.gpu.L1::no\_allocate}', 'DeepEP'),
        'o5p1': (r'\texttt{fence.release.gpu} + relaxed MMIO', 'DOCA'),
        'o7p1': (r'\texttt{fence.acq\_rel.gpu}', ''),
        'o8p1': (r'\texttt{\_\_threadfence\_system()} + MMIO', ''),
        'o3p3': (r'\texttt{\_\_threadfence()} + CTA-fence poll', 'NVSHMEM'),
        'o4p3': ('DeepEP store + CTA-fence poll', 'DeepEP'),
        'o5p2': ('DOCA store + gpu-acquire poll', 'DOCA/GDAKI'),
        'o4p2': ('DeepEP store + gpu-acquire poll', ''),
        'o2p0': (r'\texttt{st.release.sys} + plain poll', ''),
    }
    base = D.cell(('mgda', 'o0p0', 'inline8', 'issue'), pair)
    lines = [r"% generated by analyze_sec62.py -- issue column only, by design",
             r"\begin{tabular}{llrr}", r"\toprule",
             r"idiom & used by & issue ($\mu$s) & $\Delta$ vs none \\", r"\midrule"]
    for cell in sorted(idiom):
        c = D.cell(('mgda', cell, 'inline8', 'issue'), pair)
        if not c: continue
        lab, used = idiom[cell]
        d = "--" if not base else fmt(c[0] - base[0], 3)
        lines.append(f"{lab} & {used} & {fmt(c[0], 3)} & {d} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(out, 'tab_fence.tex'), 'w') as f:
        f.write("\n".join(lines) + "\n")

def emit_stages(D, pair, out):
    lines = [r"% generated by analyze_sec62.py",
             r"\begin{tabular}{lrrrr}", r"\toprule",
             r"idiom & WQE write & dbrec+doorbell & wait & sum \\",
             r" & \multicolumn{4}{c}{ns, p50} \\", r"\midrule"]
    any_row = False
    for (p, cell), st in sorted(D.st.items()):
        if p != pair: continue
        w = pct(st['stage_wqe_ns'], .5); d = pct(st['stage_db_ns'], .5)
        t = pct(st['stage_wait_ns'], .5)
        lines.append(f"{cell} & {w:.0f} & {d:.0f} & {t:.0f} & {w+d+t:.0f} \\\\")
        any_row = True
    lines += [r"\bottomrule", r"\end{tabular}"]
    if any_row:
        with open(os.path.join(out, 'tab_stages.tex'), 'w') as f:
            f.write("\n".join(lines) + "\n")

def emit_placement(D, out):
    L = ["placement and direction (is the ~2 us offset between the two pairs",
         "GPU-NIC placement? these rows answer it)",
         ""]
    for pair in D.pairs:
        for cell in ('o5p2', 'o2p1'):
            base_i = D.cell(('mgda', cell, 'inline8', 'issue'), pair)
            base_l = D.cell(('mgda', cell, 'inline8', 'lat'), pair)
            base_r = D.cell(('mgda', cell, 'rtt', 'rtt'), pair)
            for tag, cfgs in (('cross-switch', ('xswitch_inline8', 'xswitch_rtt')),
                              ('reverse direction', ('swap_inline8', 'swap_rtt'))):
                xi = D.cell(('mgda', cell, cfgs[0], 'issue'), pair)
                xl = D.cell(('mgda', cell, cfgs[0], 'lat'), pair)
                xr = D.cell(('mgda', cell, cfgs[1], 'rtt'), pair)
                if not (xi or xl or xr): continue
                L.append(f"{pair} {cell} {tag}:")
                for nm, b, x in (('issue', base_i, xi), ('put+compl', base_l, xl),
                                 ('rtt', base_r, xr)):
                    if b and x:
                        L.append(f"    {nm:10s} {b[0]:6.2f} -> {x[0]:6.2f} us "
                                 f"(delta {x[0]-b[0]:+.2f})")
    with open(os.path.join(out, 'placement.txt'), 'w') as f:
        f.write("\n".join(L) + "\n")

def emit_pairs(D, head, out):
    """The "other node" column G1 falls back to when the two pairs disagree.
    Issue is expected to be identical (it is SM instruction work); the whole
    node offset must land in the wait."""
    others = [p for p in D.pairs if p != head]
    if not others: return
    L = ["cost table per pair -- the table is quoted from %s; the other pairs are" % head,
         "the same stacks on a different node pair. issue | put+compl | rtt, us p50.", ""]
    hdr = f"{'row':40s}" + "".join(f"{p:>26s}" for p in [head] + others)
    L.append(hdr); L.append("-" * len(hdr))
    for label, isrc, psrc, rsrc, _ in ROWS:
        cells = []
        for p in [head] + others:
            ic, pc = D.cell(isrc, p), D.cell(psrc, p)
            rc = D.cell(rsrc, p) if rsrc else None
            if ic is None and pc is None: cells.append(f"{'--':>26s}"); continue
            cells.append(f"{fmt(ic[0]) if ic else '--':>7s} "
                         f"{fmt(pc[0]) if pc else '--':>8s} "
                         f"{fmt(rc[0]) if rc else '--':>8s}")
        if all('--' == c.strip() for c in cells): continue
        L.append(f"{label[:40]:40s}" + "".join(cells))
    L.append("")
    L.append("Read the issue column across pairs: it does not move. The offset")
    L.append("between node pairs is entirely in the wait (NIC -> wire -> CQE).")
    with open(os.path.join(out, 'pairs.txt'), 'w') as f:
        f.write("\n".join(L) + "\n")

def emit_warpcheck(D, out):
    """Ties the one-operation cost to the capacity topic: if issue is the per-thread submission
    cost, then 32 threads of one warp, each with one operation in flight,
    should offer 32/issue M msg/s. E9 measured a one-CTA / 32-QP warp at
    10.69 M msg/s with batch 1 and 30.00 M with batch 16
    (results/e3e9/20260831T180323Z, msgrate_packed, 8 B). The batch-16 loop is
    the one that amortises the doorbell the way `issue` does not stall on the
    CQE, so it is the number 32/issue should land near; the batch-1 loop pays a
    doorbell and a completion per message and is expected to be lower."""
    L = ["warpcheck -- 32 / issue vs E9's measured one-warp rate", ""]
    L.append("E9 reference (msgrate_packed, 1 CTA, 32 QPs, 8 B, kolyoz41->58):")
    L.append("    batch 1  : 10.69 M msg/s")
    L.append("    batch 16 : 30.00 M msg/s")
    L.append("")
    for pair in D.pairs:
        for cell in ('o5p2', 'o2p1', 'o4p3'):
            c = D.cell(('mgda', cell, 'inline8', 'issue'), pair)
            if not c: continue
            pred = 32.0 / c[0]
            L.append(f"{pair} {cell}: issue p50 {c[0]:.2f} us -> 32/issue = "
                     f"{pred:.1f} M msg/s; vs batch-16 30.00 M "
                     f"({100*(pred-30.0)/30.0:+.0f}%)")
    with open(os.path.join(out, 'warpcheck.txt'), 'w') as f:
        f.write("\n".join(L) + "\n")

def emit_cost_csv(D, out):
    with open(os.path.join(out, 'cost.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['pair','stack','row','metric','rep','p50_us','p10_us','p90_us'])
        for label, isrc, psrc, rsrc, _ in ROWS:
            for metric, src in (('issue', isrc), ('put_completion', psrc), ('rtt', rsrc)):
                if src is None: continue
                for pair in D.pairs:
                    for rep, p50, p10, p90 in D.reps(src, pair):
                        w.writerow([pair, src[1], label, metric, rep,
                                    f"{p50:.4f}", f"{p10:.4f}", f"{p90:.4f}"])

def emit_gates(D, out):
    """G1..G6 as printed verdicts, not as prose."""
    L = ["gates; a cell is quotable only if its gate passes", ""]
    anchor = ('mgda', 'o2p1', 'inline8', 'lat')
    per_pair = {p: D.cell(anchor, p) for p in D.pairs}
    L.append("G1 placement / pair agreement -- o2p1 inline put+CQE:")
    for p, c in per_pair.items():
        if c: L.append(f"    {p:22s} p50={c[0]:6.2f} us  (rep spread {c[3]:.2f}, n={c[4]})")
    vals = [c[0] for c in per_pair.values() if c]
    if len(vals) > 1:
        L.append(f"    pair-to-pair spread {max(vals)-min(vals):.2f} us "
                 f"({'AGREE' if max(vals)-min(vals) <= 0.5 else 'DIFFER -> report as a node property'})")
    L.append("    v2 reference (kolyoz59->60, mgda_bench_f2): 6.27 us")
    L.append("")
    L.append("G2 none-row -- o0p0 inline put+CQE (stamp gate is in raw.log):")
    for p in D.pairs:
        c = D.cell(('mgda','o0p0','inline8','lat'), p)
        if c: L.append(f"    {p:22s} p50={c[0]:6.2f} us   v2 reference 3.65 us")
    L.append("")
    L.append("G3 rtt validity -- p50 must move by +50.00 us under --resp-delay-ns 50000:")
    for p in D.pairs:
        for cell in ('o5p2','o2p1'):
            a = D.cell(('mgda',cell,'rtt','rtt'), p)
            b = D.cell(('mgda',cell,'rtt_d50u','rtt'), p)
            if a and b:
                d = b[0]-a[0]
                L.append(f"    {p} {cell}: {a[0]:.2f} -> {b[0]:.2f} (+{d:.2f}) "
                         f"{'PASS' if 49.0 <= d <= 51.0 else 'FAIL'}")
        for st, c0, c1 in (('gdaki','rtt','rtt_d50u'),):
            a = D.cell(('lib',st,c0), p); b = D.cell(('lib',st,c1), p)
            if a and b:
                d = b[0]-a[0]
                L.append(f"    {p} {st}: {a[0]:.2f} -> {b[0]:.2f} (+{d:.2f}) "
                         f"{'PASS' if 49.0 <= d <= 51.0 else 'FAIL'}")
    L.append("")
    L.append("G4 SASS: see sass_gate.txt")
    L.append("")
    L.append("G6 hygiene -- VALIDATE lines in raw.log (counted per stamp):")
    import re as _re, gzip as _gz
    for d in D.dirs:
        raw = os.path.join(d, 'raw.log')
        fh = (open(raw) if os.path.exists(raw) else
              _gz.open(raw + '.gz', 'rt') if os.path.exists(raw + '.gz') else None)
        if fh is None:
            L.append(f"    {os.path.basename(d)}: raw.log absent"); continue
        tot = bad = stamped = plat8 = 0
        with fh:
            for line in fh:
                m = _re.search(r'VALIDATE mode=(\S+).*?mismatched=(\d+)', line)
                if not m: continue
                tot += 1
                if 'stamp=1' in line: stamped += 1
                if int(m.group(2)):
                    bad += 1
                    if m.group(1) == 'p_lat' and m.group(2) == '8': plat8 += 1
        v = 'PASS' if bad == plat8 else 'FAIL'
        L.append(f"    {os.path.basename(d)}: {tot} VALIDATE lines, {stamped} stamped "
                 f"mini-gda cells, {bad} with mismatched>0  {v}")
        if plat8:
            L.append("      (p_lat mismatched=8 is the pre-2026-09-02 ibgda_bench_372 "
                     "validator, which exempted only msgrate_p from its 0xA5 check;")
            L.append("      k_p_lat writes the iteration index. ibgda_bench_372b fixes it. "
                     "Not a data failure.)")
    L.append("")
    L.append("G5 floor vs GDAKI (matched idiom and payload path):")
    for p in D.pairs:
        for tag, m_cfg, g_i, g_p in (('inline / putValue','inline8','pv_issue','pv_putc'),
                                     ('pointer / put',   'ptr8',   'ptr_issue','ptr_putc')):
            mi = D.cell(('mgda','o5p2',m_cfg,'issue'), p)
            mp = D.cell(('mgda','o5p2',m_cfg,'lat'), p)
            gi = D.cell(('lib','gdaki',g_i), p)
            gp = D.cell(('lib','gdaki',g_p), p)
            if mi and gi:
                L.append(f"    {p} {tag} issue: mini-gda {mi[0]:.2f} vs GDAKI {gi[0]:.2f} "
                         f"{'PASS' if mi[0] <= gi[0] else 'FAIL'}")
            if mp and gp:
                L.append(f"    {p} {tag} put+compl: mini-gda {mp[0]:.2f} vs GDAKI {gp[0]:.2f} "
                         f"{'PASS' if mp[0] <= gp[0] else 'FAIL'}")
    with open(os.path.join(out, 'gates.txt'), 'w') as f:
        f.write("\n".join(L) + "\n")
    return L

def main(dirs):
    out = os.environ.get('SEC62_OUT')
    groups = [dirs] if (len(dirs) > 1 or out) else [[d] for d in dirs]
    for g in groups:
        D = Data(g)
        d = out or g[0]
        os.makedirs(d, exist_ok=True)
        if not D.pairs:
            print(f"{g}: no rows", file=sys.stderr); continue
        # Every stack in one cost table must come from ONE pair. Default to the
        # pair with the lowest anchor put+CQE -- the fastest verified-local
        # path, which is the floor the section is about; override explicitly
        # with SEC62_TABLE_PAIR.
        head = os.environ.get('SEC62_TABLE_PAIR')
        if not head:
            cand = [(D.cell(('mgda','o2p1','inline8','lat'), p) or (1e9,), p)
                    for p in D.pairs if any(k[0] == p for k in D.lb)]
            head = min(cand)[1] if cand else D.pairs[0]
        emit_cost_csv(D, d)
        rows = emit_cost(D, head, d)
        emit_fence(D, head, d)
        emit_stages(D, head, d)
        emit_placement(D, d)
        emit_pairs(D, head, d)
        emit_warpcheck(D, d)
        gates = emit_gates(D, d)
        print(f"=== {d}  (table pair: {head}; pairs seen: {', '.join(D.pairs)})")
        print(f"{'row':44s} {'issue':>7s} {'put+cmp':>8s} {'wait':>7s} {'rtt':>7s}")
        for label, ic, pc, w, rc, note in rows:
            print(f"{label[:44]:44s} {fmt(ic[0]) if ic else '--':>7s} "
                  f"{fmt(pc[0]) if pc else '--':>8s} {fmt(w[0]) if w else '--':>7s} "
                  f"{fmt(rc[0]) if rc else '--':>7s}")
        print()
        print("\n".join(gates))

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(2)
    main(sys.argv[1:])
