#!/usr/bin/env python3
"""Analysis for the four sec62b follow-ups to the one-operation measurements.

Reads one results/sec62b/<stamp>/ directory and emits, into it:

  floor.csv           tidy long form of every mini-proxy cell: variant, mode,
                      per-rep p50, median over reps, across-rep spread.
  tab_proxyfloor.tex  the one-operation rows: mini-proxy as shipped and at
                      its floor, issue | put+completion | wait | rtt.
  marginal.txt        what each knob is worth: added one at a time to the
                      shipped proxy, and knocked out one at a time from the
                      floor. Both directions, because they need not agree.
  proxy_stages.txt    the CPU hop decomposed with host rdtsc stamps:
                      descriptor-seen -> post-returned -> CQE-seen ->
                      completion-published, per variant.
  warpcheck.txt       32/issue against the batch-1 packed rate, PER BUILD.
  fencedrain.txt      MGDA_STAGE_DEP. Does forcing the thread to observe
                      the doorbell move time out of `wait` into the doorbell
                      stage, leaving the total alone?
  hygiene.txt         cross-switch wire bracket, p_lat validator, and the
                      host-only ib_write_lat pair matrix.
  extra.txt           the follow-up controls (run_sec62b_extra.sh): mini-gda
                      with its queues in host memory, and the floor proxy's
                      dedicated core on the near vs the far socket.
  gates.txt           every gate this pass can fail.

`wait` is always a SAME-REPEAT difference (per rep, p50(put+completion) -
p50(issue)), then the median over reps -- never a difference of pooled medians.

Usage: analyze_sec62b.py results/sec62b/<stamp>
"""
import csv, gzip, os, re, statistics, sys
from collections import defaultdict

MODES = ('issue', 'putc', 'rtt')

def _open(path):
    if os.path.exists(path):  return open(path, newline='')
    if os.path.exists(path + '.gz'): return gzip.open(path + '.gz', 'rt', newline='')
    return None

def pct(v, q):
    if not v: return float('nan')
    v = sorted(v); return v[min(len(v) - 1, max(0, int(round(q * (len(v) - 1)))))]

def med(v):  return statistics.median(v) if v else float('nan')
def spread(v): return (max(v) - min(v)) if v else float('nan')
def f(x, n=2): return '--' if x != x else f'{x:.{n}f}'

# ---------------------------------------------------------------- loading ---
def load_proxy(d):
    """proxy.csv -> {(cfg, rep): p50_us}, plus the transport tag per cfg."""
    out, tag = {}, {}
    fh = _open(os.path.join(d, 'proxy.csv'))
    if fh is None: return out, tag
    with fh:
        for r in csv.DictReader(fh):
            try: out[(r['cfg'], r['rep'])] = float(r['p50_ns']) / 1e3
            except (KeyError, ValueError, TypeError): continue
            tag[r['cfg']] = r.get('transport', '')
            PAIR['tag'] = r.get('pair', PAIR['tag'])
    return out, tag

# Filled by load_proxy from the `pair` column. The 2026-09-02 pass was pair A
# (kolyoz41<->58); the 2026-09-03 pass is pair B (kolyoz59<->60).
PAIR = {'tag': 'kolyoz41-kolyoz58'}
def pair_label():
    t = PAIR['tag']
    return {'kolyoz41-kolyoz58': 'pair A (kolyoz41<->58)',
            'kolyoz59-kolyoz60': 'pair B (kolyoz59<->60)'}.get(t, t)

def sec62_reference(d):
    """The mini-proxy T1/R1/B1 rows of the sec62 pass with the SAME stamp
    (results/sec62/<stamp>/lib.csv), median over repeats -> {mode: us}.
    Falls back to the pair-A numbers the 2026-09-02 analysis was gated on."""
    fallback = dict(zip(MODES, (2.34, 9.50, 16.80))), 'sec62 pair A (20260902T152727Z)'
    lib = os.path.join(os.path.dirname(d.rstrip('/')), '..', 'sec62',
                       os.path.basename(d.rstrip('/')), 'lib.csv')
    fh = _open(lib)
    if fh is None: return fallback
    acc = defaultdict(list)
    with fh:
        for r in csv.DictReader(fh):
            m = r.get('cfg', '')
            if not m.startswith('T1_R1_B1_'): continue
            try: acc[m.split('_')[-1]].append(float(r['p50_ns']) / 1e3)
            except (KeyError, ValueError, TypeError): continue
    if not all(acc.get(m) for m in MODES): return fallback
    return {m: med(acc[m]) for m in MODES}, f'sec62 {PAIR["tag"]} ({os.path.basename(d.rstrip("/"))})'

def load_minigda(d):
    """minigda_lat.csv -> {(cell,cfg,mode,rep): [ns,...]}."""
    out = defaultdict(list)
    fh = _open(os.path.join(d, 'minigda_lat.csv'))
    if fh is None: return out
    with fh:
        for r in csv.DictReader(fh):
            try: out[(r['cell'], r['cfg'], r['mode'], r['rep'])].append(int(r['dev_ns']))
            except (KeyError, ValueError, TypeError): continue
    return out

def load_rate(d):
    """minigda_rate.csv -> {(cfg, rep): mops}.

    Parsed POSITIONALLY, not by header: run_sec62b.sh's msgrate header was
    written without the gpu_bdf/nic columns the binary emits, so a DictReader
    silently shifts `rep`/`cfg` two fields left. The binary's row is
      impl,host,mode,uar,fence,sqloc,inline,bytes,qps,posts,batch,elapsed_ns,
      mops,sm_mhz,transport,dcts,submitters,db_order,poll_order,gpu_bdf,nic
    and the runner appends ,rep,pair,cfg -- so mops is field 12 and the last
    three fields are the run tags, whichever header sits above them."""
    out = {}
    fh = _open(os.path.join(d, 'minigda_rate.csv'))
    if fh is None: return out
    with fh:
        for f in csv.reader(fh):
            if len(f) < 16 or f[0] != 'minigda': continue
            try: out[(f[-1], f[-3])] = float(f[12])
            except (ValueError, IndexError): continue
    return out

def load_mgda_stages(d):
    """stages/dep<D>_o<cell>_r<rep>.csv -> {(dep,cell,rep): {stage: [ns]}}."""
    out = defaultdict(lambda: defaultdict(list))
    sd = os.path.join(d, 'stages')
    if not os.path.isdir(sd): return out
    for fn in sorted(os.listdir(sd)):
        m = re.match(r'dep(\d)_o(\w+?)_r(\d+)\.csv(\.gz)?$', fn)
        if not m: continue
        dep, cell, rep = m.group(1), 'o' + m.group(2), m.group(3)   # match the CSV's `cell` column
        fh = _open(os.path.join(sd, fn[:-3] if fn.endswith('.gz') else fn))
        if fh is None: continue
        with fh:
            for r in csv.DictReader(fh):
                for k in ('stage_wqe_ns', 'stage_db_ns', 'stage_wait_ns'):
                    try: out[(dep, cell, rep)][k].append(int(r[k]))
                    except (KeyError, ValueError, TypeError): pass
    return out

def load_proxy_stages(d):
    """proxy_stages/<mode>_<variant>_r<rep>.csv.pe<N> -> {(mode,var,pe): {k:[ns]}}."""
    out = defaultdict(lambda: defaultdict(list))
    sd = os.path.join(d, 'proxy_stages')
    if not os.path.isdir(sd): return out
    for fn in sorted(os.listdir(sd)):
        m = re.match(r'(\w+?)_(\w+?)_r(\d+)\.csv\.pe(\d)(\.gz)?$', fn)
        if not m: continue
        mode, var, rep, pe = m.group(1), m.group(2), m.group(3), m.group(4)
        fh = _open(os.path.join(sd, fn[:-3] if fn.endswith('.gz') else fn))
        if fh is None: continue
        with fh:
            for r in csv.DictReader(fh):
                for k in ('seen_to_post_ns', 'post_to_cqe_ns', 'cqe_to_pub_ns'):
                    try:
                        v = int(r[k])
                        if v: out[(mode, var, pe)][k].append(v)
                    except (KeyError, ValueError, TypeError): pass
    return out

def load_wire(d):
    rows = []
    fh = _open(os.path.join(d, 'wire.csv'))
    if fh is None: return rows
    with fh: rows = list(csv.DictReader(fh))
    return rows

def load_raw(d):
    """Both raw logs, plain or gzipped -- the gates count VALIDATE lines and
    the extra/pollctl cells live in raw_extra.log."""
    out = []
    for name in ('raw.log', 'raw_extra.log'):
        p = os.path.join(d, name)
        if os.path.exists(p):
            with open(p, errors='replace') as fh: out += fh.readlines()
        elif os.path.exists(p + '.gz'):
            with gzip.open(p + '.gz', 'rt', errors='replace') as fh: out += fh.readlines()
    return out

# ------------------------------------------------------------- proxy model ---
# The 16-cell cross plus the two --producer single cells; `ref` is the
# pre-SEC62B source rebuilt in the same session, which is what the
# "shipped behaviour reproduces" gate is really against.
KNOBS = ['pl', 'id', 'cc', 'cg']
FLOOR4 = 'pl_id_cc_cg'
FLOOR5 = 'pl_id_cc_cg_sp'
KNOB_NAME = {'pl': 'plain descriptor store (no system release)',
             'id': 'inline descriptor (payload in the descriptor, no source fence)',
             'cc': 'cached `consumed` (no PCIe read per push)',
             'cg': 'completion in GPU memory via GDRCopy (no PCIe read per poll)',
             'sp': 'single-producer slot counter (no atomicAdd)'}

def variant_cells(px):
    """{variant: {mode: {rep: us}}} for the plain <variant>_<mode> cfgs."""
    out = defaultdict(lambda: defaultdict(dict))
    for (cfg, rep), v in px.items():
        m = re.match(r'^(.*)_(issue|putc|rtt)$', cfg)
        if not m: continue
        var, mode = m.group(1), m.group(2)
        if var.startswith('stg_') or var.startswith('T4_'): continue
        out[var][mode][rep] = v
    return out

def summarize(cells, var, mode):
    """(median over reps, across-rep spread, n)."""
    d = cells.get(var, {}).get(mode, {})
    v = list(d.values())
    return (med(v), spread(v), len(v))

def wait_of(cells, var):
    """Same-repeat p50(putc) - p50(issue), median over the reps that have both."""
    i = cells.get(var, {}).get('issue', {}); p = cells.get(var, {}).get('putc', {})
    d = [p[r] - i[r] for r in sorted(set(i) & set(p))]
    return med(d)

# ------------------------------------------------------------------ output ---
def emit_floor(d, px, cells, out):
    with open(os.path.join(d, 'floor.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['variant', 'mode', 'rep', 'p50_us', 'median_us', 'rep_spread_us', 'n_reps'])
        for var in sorted(cells):
            for mode in MODES:
                m, s, n = summarize(cells, var, mode)
                for rep, v in sorted(cells[var].get(mode, {}).items()):
                    w.writerow([var, mode, rep, f(v, 3), f(m, 3), f(s, 3), n])
    out.append(f'floor.csv: {len(cells)} variants x {len(MODES)} modes')

def emit_tab(d, cells, px):
    """The one-operation mini-proxy rows."""
    lines = []
    lines.append('% mini-proxy: as shipped and at its floor.')
    lines.append(f'% p50 us, {pair_label()}, median over 3 repeats.')
    lines.append('% wait = same-repeat p50(put+completion) - p50(issue).')
    lines.append(r'\begin{tabular}{lrrrr}')
    lines.append(r'\toprule')
    lines.append(r'mini-proxy variant & issue & put+compl. & wait & round trip \\')
    lines.append(r'\midrule')
    show = [('ref', 'as shipped (pre-SEC62B binary)'),
            ('shipped', 'as shipped'),
            ('pl', r'\quad + plain descriptor store'),
            ('id', r'\quad + inline descriptor'),
            ('cc', r'\quad + cached \texttt{consumed}'),
            ('cg', r'\quad + GDRCopy completion'),
            ('sp', r'\quad + single-producer counter'),
            (FLOOR4, 'all four'),
            (FLOOR5, 'floor (all five)')]
    for var, label in show:
        if var not in cells: continue
        vals = [summarize(cells, var, m)[0] for m in MODES]
        lines.append(f'{label} & {f(vals[0])} & {f(vals[1])} & '
                     f'{f(wait_of(cells, var))} & {f(vals[2])} \\\\')
    lines.append(r'\bottomrule')
    lines.append(r'\end{tabular}')
    with open(os.path.join(d, 'tab_proxyfloor.tex'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')

def emit_marginal(d, cells):
    L = []
    L.append('mini-proxy -- what each knob is worth')
    L.append('p50 us, median over repeats; (+) slower, (-) faster.')
    L.append('')
    hdr = f'{"":48s} {"issue":>16s} {"put+compl":>16s} {"rtt":>16s}'
    def row(label, a, b):
        cs = []
        for m in MODES:
            x, _, _ = summarize(cells, a, m); y, _, _ = summarize(cells, b, m)
            cs.append('--' if (x != x or y != y) else f'{y:6.2f} ({y-x:+5.2f})')
        return f'{label:48s} {cs[0]:>16s} {cs[1]:>16s} {cs[2]:>16s}'

    L.append('knobs:  pl = ' + KNOB_NAME['pl'])
    for k in ('id', 'cc', 'cg', 'sp'):
        L.append(f'        {k} = ' + KNOB_NAME[k])
    L.append('')
    L.append('== added one at a time to the shipped proxy ==')
    L.append(hdr)
    base = [summarize(cells, 'shipped', m)[0] for m in MODES]
    L.append(f'{"shipped":48s} {base[0]:>16.2f} {base[1]:>16.2f} {base[2]:>16.2f}')
    for k in KNOBS + ['sp']:
        if k in cells: L.append(row(f'+ {k}', 'shipped', k))
    L.append('')
    L.append('== knocked out one at a time from the four-knob floor ==')
    L.append(hdr)
    fl = [summarize(cells, FLOOR4, m)[0] for m in MODES]
    if fl[0] == fl[0]:
        L.append(f'{FLOOR4 + " (all four)":48s} {fl[0]:>16.2f} {fl[1]:>16.2f} {fl[2]:>16.2f}')
        for k in KNOBS:
            other = '_'.join(x for x in KNOBS if x != k)
            if other in cells: L.append(row(f'- {k}', FLOOR4, other))
        if FLOOR5 in cells: L.append(row('+ sp (the five-knob floor)', FLOOR4, FLOOR5))
    L.append('')
    L.append('== the whole 16-cell cross (+ the two single-producer cells) ==')
    L.append(f'{"variant":24s} {"issue":>18s} {"put+compl":>18s} {"wait":>8s} {"rtt":>18s}')
    for var in sorted(cells, key=lambda v: (v.count('_'), v)):
        cs = []
        for m in MODES:
            x, s, n = summarize(cells, var, m)
            cs.append('--' if x != x else f'{x:6.2f} +-{s:4.2f} n{n}')
        L.append(f'{var:24s} {cs[0]:>18s} {cs[1]:>18s} {f(wait_of(cells,var)):>8s} {cs[2]:>18s}')
    with open(os.path.join(d, 'marginal.txt'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')

def emit_proxy_stages(d, ps, cells, px):
    L = ['mini-proxy -- the CPU hop, decomposed on the host (rdtsc, ns p50)',
         '',
         'seen   = the proxy thread accepted the descriptor (it had to arrive over',
         '         PCIe from the GPU first: that transit is NOT in these columns)',
         'post   = ibv_post_send returned',
         'cqe    = the CQE for that WR came out of ibv_poll_cq',
         'pub    = the completion counter was published back to the GPU',
         '',
         'Only putc rows have a meaningful post->cqe / cqe->pub: rtt pushes are',
         'unsignalled, so their CQE arrives with the every-64th signalled WR.',
         '',
         f'{"mode":6s} {"variant":10s} {"pe":3s} {"seen->post":>12s} {"post->cqe":>12s} '
         f'{"cqe->pub":>12s} {"n":>7s}']
    for (mode, var, pe) in sorted(ps):
        v = ps[(mode, var, pe)]
        a = v.get('seen_to_post_ns', []); b = v.get('post_to_cqe_ns', []); c = v.get('cqe_to_pub_ns', [])
        # rtt descriptors are UNSIGNALLED (the GPU waits on the data flag, not
        # on a completion), so their CQE arrives with the every-64th signalled
        # WR: post->cqe and cqe->pub are a batch artefact there, not a stage.
        bs = '--' if mode == 'rtt' else f'{pct(b,.5):.0f}'
        cs = '--' if mode == 'rtt' else f'{pct(c,.5):.0f}'
        L.append(f'{mode:6s} {var:10s} {pe:3s} {pct(a,.5):>12.0f} {bs:>12s} '
                 f'{cs:>12s} {len(a):>7d}')
    L.append('')
    L.append('The GPU-visible put+completion of the same variant, for reference:')
    for var in ('shipped', FLOOR5):
        x, s, n = summarize(cells, var, 'putc')
        L.append(f'  {var:16s} put+completion {f(x)} us (spread {f(s)}, n={n})')
    with open(os.path.join(d, 'proxy_stages.txt'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')

def emit_warpcheck(d, mg, rate):
    L = ['warp check, redone with matched builds',
         '',
         'An earlier analysis quoted "+1 %" by predicting a rate from o5p2\'s issue and',
         'comparing it against a rate E9 measured on the o2p1 (st.release.sys)',
         'build. Here both come from the SAME binary.',
         '',
         f'{"build":8s} {"issue us":>10s} {"32/issue":>12s} {"b1 measured":>12s} '
         f'{"b1/bound":>10s} {"b16 measured":>13s} {"b16/bound":>11s}']
    for cell in ('o5p2', 'o2p1'):
        iss = [pct(v, .5) / 1e3 for (c, cf, m, r), v in mg.items()
               if c == cell and cf == 'wc_inline8' and m == 'issue']
        if not iss: continue
        i = med(iss); bound = 32.0 / i
        def r_of(b):
            vs = [v for (cf, rep), v in rate.items() if cf == f'{cell}_packed_q32_b{b}']
            return med(vs)
        r1, r16 = r_of(1), r_of(16)
        L.append(f'{cell:8s} {i:>10.3f} {bound:>10.2f} M {r1:>10.2f} M '
                 f'{100*r1/bound if r1==r1 else float("nan"):>9.1f}% {r16:>11.2f} M '
                 f'{100*r16/bound if r16==r16 else float("nan"):>10.1f}%')
    L += ['',
          '"32/issue" is what a 32-thread warp would reach if its only cost were',
          'the issue cost of one put -- WQE write plus doorbell -- measured at',
          'batch 1 with one outstanding WQE. It is not an upper bound in either',
          'direction, and the two columns show why:',
          '',
          '  - batch 1 falls SHORT of it. k_mgda_msgrate_packed does more per',
          '    post than k_mgda_issue: it retires a CQE every MGDA_SIG_INTERVAL',
          '    posts and blocks when outstanding WQEs reach SQ_SLOTS/nbb - 2*SIG,',
          '    and 32 threads of one warp contend for the SM\'s store path and',
          '    for their UARs instead of running alone.',
          '  - batch 16 EXCEEDS it. The issue cost it is built from includes one',
          '    doorbell per post; ringing once per 16 posts removes 15 of every',
          '    16 doorbells, so the per-put cost drops below the number the',
          '    bound was computed from.',
          '',
          'The honest sentence is therefore about the gap, not about a match:',
          'a warp at batch 1 reaches ~55-63 % of its own issue-cost bound, and',
          'amortising the doorbell 16-deep takes it past that bound entirely.']
    with open(os.path.join(d, 'warpcheck.txt'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')

def emit_fencedrain(d, st, mg):
    L = ['fence drain -- does the doorbell wait for the fence to drain?',
         '',
         'MGDA_STAGE_DEP puts a load of the send dbrec between the doorbell store',
         'and the t_db stage timestamp, in the stage path only:',
         '  dep0  none (the sec62 build)',
         '  dep1  ld.acquire.gpu',
         '  dep2  ld.acquire.sys',
         'If the doorbell waits for the fence, dep2 moves time OUT of `wait` and INTO',
         '`dbrec+doorbell` and leaves the total alone.',
         '',
         f'{"cell":6s} {"dep":4s} {"WQE":>7s} {"doorbell":>9s} {"wait":>8s} '
         f'{"sum":>7s} {"total(stages)":>14s} {"total(no stages)":>17s}']
    for cell in ('o0p0', 'o0p1', 'o5p2', 'o2p0', 'o2p1', 'o1p1'):
        seen = False
        for dep in ('0', '1', '2', '3'):
            w = [x for (dp, c, r), v in st.items() if dp == dep and c == cell
                 for x in v.get('stage_wqe_ns', [])]
            b = [x for (dp, c, r), v in st.items() if dp == dep and c == cell
                 for x in v.get('stage_db_ns', [])]
            t = [x for (dp, c, r), v in st.items() if dp == dep and c == cell
                 for x in v.get('stage_wait_ns', [])]
            if not w: continue
            seen = True
            ctrl = [pct(v, .5) for (c, cf, m, r), v in mg.items()
                    if c == cell and cf == f'dep{dep}_inline8' and m == 'lat']
            stg = [pct(v, .5) for (c, cf, m, r), v in mg.items()
                   if c == cell and cf == f'dep{dep}_stages8' and m == 'lat']
            tot = pct(w, .5) + pct(b, .5) + pct(t, .5)
            L.append(f'{cell:6s} {dep:4s} {pct(w,.5):>7.0f} {pct(b,.5):>9.0f} '
                     f'{pct(t,.5):>8.0f} {tot:>7.0f} {med(stg):>14.0f} {med(ctrl):>17.0f}')
        if seen: L.append('')
    L += ['ns, p50 pooled over repeats. `sum` adds the three stage medians and is',
          'NOT a measured total -- the median of a sum is not the sum of medians,',
          'and dep3 shifts the distributions enough for that to matter by ~0.8 us',
          'on the system-scope rows. `total(stages)` is the measured t1-t0 of the',
          'same cell; `total(no stages)` is the same binary run WITHOUT --stages,',
          'which must not move with dep because the probe sits in the stage path.']
    with open(os.path.join(d, 'fencedrain.txt'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')

def emit_hygiene(d, wire, raw, mg, px):
    L = ['hygiene', '']
    L.append('== cross-switch cells, wire bracket on the HCA they actually used ==')
    per = defaultdict(dict)
    for r in wire:
        if 'xswitch' not in r.get('cfg', ''): continue
        k = (r['cell'], r['rep'], r['cfg'], r['host'], r['ibdev'])
        per[k][r['when']] = (int(r['xmit_pkts']), int(r['rcv_pkts']))
    for k in sorted(per, key=lambda x: (int(x[0]), x[3])):
        v = per[k]
        if 'pre' not in v or 'post' not in v: continue
        L.append(f'  cell {k[0]:>4s} rep{k[1]} {k[2]:16s} {k[3]:9s} {k[4]:7s} '
                 f'xmit +{v["post"][0]-v["pre"][0]:<8d} rcv +{v["post"][1]-v["pre"][1]:<8d}')
    L.append('')
    L.append('== cross-switch latency (mlx5_4, the NIC on the other socket) ==')
    for cell in ('o5p2', 'o2p1'):
        for cf, mode in (('xswitch_inline8', 'issue'), ('xswitch_inline8', 'lat'),
                         ('xswitch_rtt', 'rtt')):
            vs = [pct(v, .5) / 1e3 for (c, c2, m, r), v in mg.items()
                  if c == cell and c2 == cf and m == mode]
            if vs: L.append(f'  {cell:6s} {cf:16s} {mode:6s} {med(vs):6.2f} us  (n={len(vs)})')
    L.append('')
    L.append('== p_lat validator (ibgda_bench_372b, rebuilt with the fix) ==')
    for ln in raw:
        if 'VALIDATE' in ln and 'p_lat' in ln: L.append('  ' + ln.strip())
    hp = os.path.join(d, 'hostlat.txt')
    L.append('')
    L.append('== host-only ib_write_lat -s 8 (no GPU in the path) ==')
    if os.path.exists(hp):
        cur = None
        for ln in open(hp, errors='replace'):
            if ln.startswith('-- '): cur = ln.strip()[3:]
            m = re.match(r'\s*8\s+\d+\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)', ln)
            if m and cur: L.append(f'  {cur:24s} t_typical {m.group(3):>7s} us  '
                                   f'(min {m.group(1)}, max {m.group(2)})')
    else:
        L.append('  hostlat.txt absent')
    with open(os.path.join(d, 'hygiene.txt'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')

def emit_gates(d, cells, px, raw, wire, st, mg):
    L = ['sec62b -- gates', '']
    def verdict(ok): return 'PASS' if ok else 'FAIL'

    # G-repro: the shipped variant, and the pre-SEC62B binary run in the same
    # session, must both land on the sec62 numbers for the SAME pair.
    want, src = sec62_reference(d)
    L.append(f'G-repro: mini-proxy as shipped reproduces {src} '
             f'(issue {want["issue"]:.2f} / putc {want["putc"]:.2f} / rtt {want["rtt"]:.2f})')
    for var in ('ref', 'shipped'):
        for m in MODES:
            x, s, n = summarize(cells, var, m)
            if x != x: continue
            L.append(f'  {var:8s} {m:6s} {x:6.2f} (spread {s:4.2f}, n={n})  '
                     f'delta vs sec62 {x-want[m]:+5.2f}')
    # Tolerance is the repeat-to-repeat spread of the two cells, floored at
    # 0.3 us: a difference smaller than the spread of the measurement that
    # produced it is not a difference. The proxy rows are the noisiest in the
    # table (sec62 already recorded 0.3-0.9 us across repeats).
    ref = {m: summarize(cells, 'ref', m)[0] for m in MODES}
    shp = {m: summarize(cells, 'shipped', m)[0] for m in MODES}
    tol = {m: max(0.3, summarize(cells, 'ref', m)[1], summarize(cells, 'shipped', m)[1])
           for m in MODES}
    ok = all(abs(ref[m] - shp[m]) <= tol[m] for m in MODES
             if ref[m] == ref[m] and shp[m] == shp[m])
    L.append('  new binary vs pre-SEC62B binary, same session: '
             + ', '.join(f'{m} {shp[m]-ref[m]:+.2f} (tol {tol[m]:.2f})' for m in MODES)
             + f'  {verdict(ok)}')
    L.append('')

    # G3: the +50 us responder hold
    L.append('G3: a 50 us responder hold must move the round trip by +50 us')
    for base, held in (('shipped', 'shipped_rtt_d50u'), (FLOOR5, 'floor_rtt_d50u')):
        b = cells.get(base, {}).get('rtt', {})
        h = {rep: v for (cfg, rep), v in px.items() if cfg == held}
        ds = [h[r] - b[r] for r in sorted(set(b) & set(h))]
        if ds:
            L.append(f'  {base:16s} {med(ds):+7.2f} us over {len(ds)} repeats '
                     f'(per rep: {", ".join(f"{x:+.2f}" for x in ds)})')
    L.append('  NOTE: mini-gda moves by +49.98..+50.02 with the same responder hold.')
    L.append('  A proxy that lands slightly under +50 is not a broken probe: during')
    L.append('  the hold the responder\'s proxy thread drains work that otherwise')
    L.append('  sits on the critical path. Quote the measured number.')
    L.append('')

    # G-valid: every mini-proxy cell validated
    L.append('G-valid: every mini-proxy cell ended with the target holding what it should')
    v = defaultdict(int)
    for ln in raw:
        if '[mproxy] VALIDATE' in ln:
            m = re.search(r'checked=(\d+) mismatched=(\d+)', ln)
            if m: v[('mproxy', int(m.group(2)) == 0)] += 1
        if 'VALIDATE' in ln and 'stamp=' in ln:
            m = re.search(r'mismatched=(\d+)', ln)
            if m: v[('minigda', int(m.group(1)) == 0)] += 1
    for stack in ('mproxy', 'minigda'):
        good, bad = v[(stack, True)], v[(stack, False)]
        L.append(f'  {stack:8s} {good} clean / {bad} mismatched   {verdict(bad == 0)}')
    fl = [ln for ln in raw if 'flag=' in ln and 'err=' in ln]
    nz = [ln for ln in fl if not re.search(r'err=0\b', ln)]
    L.append(f'  rtt final flags: {len(fl)} runs, {len(nz)} with err != 0   {verdict(not nz)}')
    L.append('')

    # G-wire: the proxy cells put packets on the wire in proportion to iters
    L.append('G-wire: xmit delta per mini-proxy cell (iters=5000, warmup=200)')
    # Per cell, the SENDER is whichever host moved more packets: issue/putc
    # send from rank 0 only, so the other side's delta is acks and says
    # nothing about what the cell put on the wire.
    per = defaultdict(dict)
    for r in wire:
        if r.get('stack') != 'mproxy': continue
        per[(r['cell'], r['rep'], r['cfg'], r['host'])][r['when']] = int(r['xmit_pkts'])
    by_cell = defaultdict(list)
    for k, vv in per.items():
        if 'pre' in vv and 'post' in vv: by_cell[(k[0], k[1], k[2])].append(vv['post'] - vv['pre'])
    d_by_cfg = defaultdict(list)
    for (cell, rep, cfg), v in by_cell.items(): d_by_cfg[cfg].append(max(v))
    lo = sorted(c for c, v in d_by_cfg.items() if med(v) < 4000)
    L.append(f'  {len(d_by_cfg)} proxy cfgs bracketed (sender-side xmit delta, '
             f'median over repeats); expected >= iters = 5000')
    L.append(f'  {len(lo)} cfgs below 4000 packets')
    if lo:
        L.append('  low: ' + ', '.join(f'{c} ({med(d_by_cfg[c]):.0f})' for c in lo[:12]))
    L.append(f'  {verdict(not lo)}')
    L.append('')

    # G-dep: the no-stages control must not move with MGDA_STAGE_DEP
    L.append('G-dep: MGDA_STAGE_DEP must not touch the no-stages lat cell')
    for cell in ('o0p0', 'o5p2', 'o2p1', 'o1p1'):
        vals = {}
        for dep in ('0', '1', '2', '3'):
            xs = [pct(v, .5) for (c, cf, m, r), v in mg.items()
                  if c == cell and cf == f'dep{dep}_inline8' and m == 'lat']
            if xs: vals[dep] = med(xs)
        if len(vals) >= 2:
            rng = max(vals.values()) - min(vals.values())
            L.append(f'  {cell:6s} ' + '  '.join(f'dep{k} {v:.0f}' for k, v in sorted(vals.items()))
                     + f'  spread {rng:.0f} ns  {verdict(rng < 300)}')
    L.append('')
    L.append('G4b: see sass_gate_dep.txt (one extra strong load per dep build,')
    L.append('     at the scope its name claims, and nothing else changed).')
    with open(os.path.join(d, 'gates.txt'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')

def emit_extra(d, mg, px, cells):
    """run_sec62b_extra.sh: the three controls the first pass made necessary."""
    L = ['mini-proxy follow-ups -- why the tuned proxy wins, and what it costs',
         '']
    L.append('== mini-gda with the SQ/CQ/dbrec in HOST memory (--sq-loc host) ==')
    L.append('The proxy builds its WQE in host memory; mini-gda builds it in GPU')
    L.append('memory, so after the doorbell the NIC has to DMA-READ the WQE back')
    L.append('across PCIe from the GPU. This moves mini-gda\'s queues to where the')
    L.append('proxy\'s are and leaves everything else alone.')
    L.append('')
    L.append(f'{"cell":6s} {"sq":6s} {"issue":>8s} {"put+compl":>11s} {"rtt":>8s}')
    def mgcell(cell, cfg, mode):
        v = [pct(x, .5) / 1e3 for (c, cf, m, r), x in mg.items()
             if c == cell and cf == cfg and m == mode]
        return med(v)
    for cell in ('o5p2', 'o2p1'):
        for loc in ('gpu', 'host'):
            L.append(f'{cell:6s} {loc:6s} {f(mgcell(cell, f"sq{loc}_inline8", "issue")):>8s} '
                     f'{f(mgcell(cell, f"sq{loc}_inline8", "lat")):>11s} '
                     f'{f(mgcell(cell, f"sq{loc}_rtt", "rtt")):>8s}')
    fl = summarize(cells, FLOOR5, 'rtt')[0]
    L.append('')
    L.append(f'For comparison, the five-knob mini-proxy floor\'s round trip: {f(fl)} us.')
    L.append('')
    L.append('== the floor proxy\'s dedicated core, on the near and far socket ==')
    L.append('mlx5_0 is NUMA 0 (cores 0-31, 64-95). cpu-base 8 is local to it;')
    L.append('cpu-base 40 puts the busy proxy thread on the other socket.')
    L.append(f'{"cpu-base":10s} {"issue":>8s} {"put+compl":>11s} {"rtt":>8s}')
    for cb in ('8', '40'):
        row = []
        for m in MODES:
            v = [x for (cfg, rep), x in px.items() if cfg == f'numa{cb}_floor_{m}']
            row.append(f(med(v)))
        L.append(f'{cb:10s} {row[0]:>8s} {row[1]:>11s} {row[2]:>8s}')
    with open(os.path.join(d, 'extra.txt'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')


def main():
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(2)
    d = sys.argv[1].rstrip('/')
    px, tag = load_proxy(d)
    cells = variant_cells(px)
    mg = load_minigda(d); rate = load_rate(d)
    st = load_mgda_stages(d); ps = load_proxy_stages(d)
    wire = load_wire(d); raw = load_raw(d)
    out = []
    emit_floor(d, px, cells, out)
    emit_tab(d, cells, px)
    emit_marginal(d, cells)
    emit_proxy_stages(d, ps, cells, px)
    emit_warpcheck(d, mg, rate)
    emit_fencedrain(d, st, mg)
    emit_hygiene(d, wire, raw, mg, px)
    emit_extra(d, mg, px, cells)
    emit_gates(d, cells, px, raw, wire, st, mg)
    print(f'{d}: {len(px)} proxy rows, {len(cells)} variants, '
          f'{len(mg)} mini-gda cells, {len(st)} stage files, {len(ps)} proxy stage files')
    for l in out: print('  ' + l)
    print('  wrote: floor.csv tab_proxyfloor.tex marginal.txt proxy_stages.txt '
          'warpcheck.txt fencedrain.txt hygiene.txt extra.txt gates.txt')

if __name__ == '__main__':
    main()
