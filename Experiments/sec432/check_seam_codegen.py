#!/usr/bin/env python3
"""check_seam_codegen.py --out DIR --bin PATH:EXPECT [--bin PATH:EXPECT ...]

Generated-code validation for the seam kernels.
Replaces the static gate of capture_seam_static.py, which matched only the
two-parameter k_seam<NLIVE, PRESENT> template and therefore logged
"0 kernels, 0 gates, 0 FAIL" for the k_seam<NLIVE, WORK, PRESENT> binaries.

EXPECT is a ';'-separated list of kernel families expected in that executable:
    k_seam2=8.0,16.1,16.0      (NLIVE.WORK pairs; both PRESENT=0 and =1 required)
    k_seam=8.0,16.0,48.0       (three-parameter historical template)
    k_seam=8,16,48             (two-parameter historical template, WORK=0)
    k_regcost=160.0,224.0      (resident-cost kernels <NLIVE, WORK, NET>; NET 1 and 0 required)
    k_pc=8                     (producer/consumer kernel, single instantiation)
    flavor=inst|lean           (instrumentation expectations for k_seam2)

Fails (exit 1) on: cuobjdump failure or empty output, an expected kernel missing
from resources or SASS, a missing baseline sibling (PRESENT/NET = 0), a present
kernel without communication machinery beyond its sibling, a communication
instruction inside a hot leaf work loop, an absent kernel with external calls or
MMIO, lean k_seam2 absent kernels with timer reads or atomics, instrumented
k_seam2 absent kernels without the occupancy atomics, instrumented present
kernels without the post timer.

Loop model: a loop is a backward-branch span. Leaf loops contain no other span;
they are classified by their instructions (work_fma: FFMA; work_float: float ops
with memory stores, the triad; comm; mixed; other). Non-leaf loops are "outer"
(the event loop that carries the seam). Every spill op (STL*/LDL*), external
call (CALL.ABS*), local subroutine call (CALL.REL*, compiler-outlined helpers)
and communication op is placed by its innermost loop. Leaf work loops of each
present kernel are compared with its baseline sibling structurally (length, FMA,
spill and memory ops per loop) and by normalized token sequence.

Writes: codegen_kernels.csv, codegen_loops.csv, codegen_spills.csv,
codegen_gate.csv, <bin>.res.txt, <bin>.sass.gz, hot_<bin>.txt, SUMMARY.txt.
"""
import argparse, collections, csv, gzip, hashlib, os, re, subprocess, sys

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--bin", action="append", required=True)
ap.add_argument("--cuobjdump", default=os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin", "cuobjdump"))
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

INS = re.compile(r"^\s*/\*([0-9a-f]{4,})\*/\s*(@!?P[T0-9]+\s+)?([A-Z][A-Z0-9_.]*)\s*(.*?)\s*;")
NAME = re.compile(r"\b(k_seam2|k_seam|k_pc|k_regcost)<([^>]*)>")

def is_ext_call(x): return x[2].startswith("CALL.ABS")
def is_local_call(x): return x[2].startswith("CALL.REL")
def is_atomic(x): return x[2].startswith(("ATOM", "CAS", "REDG"))
def is_mmio(x): return "MMIO" in x[2]
def is_timer(x): return "SR_GLOBALTIMER" in x[3]
def is_spill(x): return x[2].startswith(("STL", "LDL"))
def is_fma(x): return x[2].startswith(("FFMA", "VFFMA"))
def is_comm(x):
    m = x[2]
    return (is_ext_call(x) or is_mmio(x) or is_atomic(x) or is_timer(x) or m.startswith(("BAR.", "MEMBAR"))
            or ".STRONG" in m or ".SYS" in m or ".GPU" in m or ".VOLATILE" in m)
def is_mem(x): return x[2].startswith(("LDG", "ST", "LD.", "LDV")) and not is_spill(x)
def is_float(x): return bool(re.match(r"^V?F[A-Z0-9]*(\.|$)", x[2]))

def run(args):
    p = subprocess.run(args, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr

def demangle(names):
    if not names:
        return {}
    p = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True)
    return dict(zip(names, p.stdout.splitlines()))

def parse_key(dem):
    m = NAME.search(dem)
    if not m:
        return None
    fam, args = m.group(1), [int(x) for x in re.findall(r"-?\d+", m.group(2))]
    if fam == "k_pc" and len(args) == 1:
        return (fam, args[0], -1, -1)
    if fam == "k_seam" and len(args) == 2:
        return (fam, args[0], 0, args[1])
    if fam in ("k_seam", "k_seam2", "k_regcost") and len(args) == 3:
        return (fam, args[0], args[1], args[2])
    return None

def kname(k):
    return f"k_pc<{k[1]}>" if k[0] == "k_pc" else f"{k[0]}<{k[1]},{k[2]},{k[3]}>"

def parse_expect(s):
    exp, flavor = set(), None
    for part in filter(None, s.split(";")):
        k, v = part.split("=", 1)
        if k == "flavor":
            flavor = v; continue
        for item in filter(None, v.split(",")):
            if k == "k_pc":
                exp.add((k, int(item), -1, -1)); continue
            nl, _, wk = item.partition(".")
            wk = int(wk) if wk else 0
            exp.add((k, int(nl), wk, 1)); exp.add((k, int(nl), wk, 0))
    return exp, flavor

def normalize(mn, ops):
    return mn + " " + re.sub(r"\b(U?R|B|C|P)\d+\b", r"\1", re.sub(r"0x[0-9a-f]+", "X", ops))

kern_rows, loop_rows, spill_rows, gate_rows, summary = [], [], [], [], []
fails = 0

def fail(binname, kernel, reason):
    global fails
    fails += 1
    gate_rows.append([binname, kernel, "FAIL", reason])

def analyze(ins):
    """loops, innermost map, leaf flags, kinds"""
    idx = {addr: i for i, (addr, _, _, _) in enumerate(ins)}
    spans = set()
    for i, (addr, p, mn, ops) in enumerate(ins):
        if mn.startswith("BRA") or mn == "BSSY":
            t = re.findall(r"0x([0-9a-f]+)", ops)
            if t:
                tgt = int(t[-1], 16)
                if tgt <= addr and tgt in idx and idx[tgt] < i:
                    spans.add((idx[tgt], i))
    spans = sorted(spans, key=lambda s: (s[1] - s[0], s[0]))
    innermost = [-1] * len(ins)
    for j, (s, e) in enumerate(spans):
        for i in range(s, e + 1):
            if innermost[i] < 0:
                innermost[i] = j
    leaf = [not any(k != j and s <= s2 and e2 <= e for k, (s2, e2) in enumerate(spans)) for j, (s, e) in enumerate(spans)]
    kinds = []
    for j, (s, e) in enumerate(spans):
        body = ins[s:e + 1]
        if leaf[j]:
            c = any(is_comm(x) for x in body)
            f = any(is_fma(x) for x in body)
            fl = any(is_float(x) for x in body) and any(x[2].startswith("ST") for x in body)
            kinds.append("mixed" if c and (f or fl) else "comm" if c else "work_fma" if f else "work_float" if fl else "other")
        else:
            kinds.append("outer" + ("+comm" if any(is_comm(x) for x in body) else "") +
                         ("+work" if any(is_fma(x) or is_float(x) for x in body) else ""))
    return spans, innermost, leaf, kinds

for spec in a.bin:
    path, _, expect_s = spec.partition(":")
    binname = os.path.basename(path)
    exp, flavor = parse_expect(expect_s)
    if not os.path.exists(path):
        fail(binname, "-", "binary missing"); continue
    md5 = hashlib.md5(open(path, "rb").read()).hexdigest()
    rc1, res_txt, e1 = run([a.cuobjdump, "-res-usage", path])
    rc2, sass_txt, e2 = run([a.cuobjdump, "-sass", path])
    open(os.path.join(a.out, binname + ".res.txt"), "w").write(res_txt)
    with gzip.open(os.path.join(a.out, binname + ".sass.gz"), "wt") as g:
        g.write(sass_txt)
    if rc1 or not res_txt.strip():
        fail(binname, "-", f"cuobjdump -res-usage rc={rc1} bytes={len(res_txt)} {e1.strip()[:120]}")
    if rc2 or not sass_txt.strip():
        fail(binname, "-", f"cuobjdump -sass rc={rc2} bytes={len(sass_txt)} {e2.strip()[:120]}")

    res, cur = {}, None
    for line in res_txt.splitlines():
        m = re.match(r"\s*Function (\S+):", line)
        if m:
            cur = m.group(1); continue
        if cur and "REG:" in line:
            res[cur] = dict(re.findall(r"(\w+(?:\[\d\])?):(\d+)", line)); cur = None
    funcs, cur = {}, None
    for line in sass_txt.splitlines():
        m = re.match(r"\s*Function\s*:\s*(\S+)", line)
        if m:
            cur = m.group(1); funcs[cur] = []; continue
        if cur is None:
            continue
        m = INS.match(line)
        if m:
            funcs[cur].append((int(m.group(1), 16), (m.group(2) or "").strip(), m.group(3), m.group(4)))
    dem = demangle(sorted(set(res) | set(funcs)))
    # device runtime helpers linked into -rdc binaries (64-bit div/rem): a baseline
    # kernel may call them through CALL.ABS where other builds use CALL.REL
    helpers = sorted(d for d in dem.values() if d.startswith("__cuda_"))
    by_key = {}
    for mangled, d in dem.items():
        k = parse_key(d)
        if k:
            by_key.setdefault(k, {"mangled": mangled, "dem": d})
    found = set(by_key)
    for k in sorted(exp - found):
        fail(binname, kname(k), "expected kernel not found")
    for k in sorted(found):
        if k[0] != "k_pc" and k[3] != 0 and (k[0], k[1], k[2], 0) not in found:
            fail(binname, kname(k), "baseline sibling (PRESENT/NET=0) missing")
    if not found:
        fail(binname, "-", "no seam kernels parsed")

    metrics = {}
    hot = open(os.path.join(a.out, f"hot_{binname}.txt"), "w")
    for k in sorted(found):
        if exp and k[0] == "k_regcost" and k not in exp and (k[0], k[1], k[2], 1) not in exp:
            continue                                     # only the requested resident-cost kernels
        info = by_key[k]
        ins = funcs.get(info["mangled"], [])
        r = res.get(info["mangled"], {})
        kn = kname(k)
        if not ins:
            fail(binname, kn, "no SASS instructions (disassembly missing)"); continue
        if not r:
            fail(binname, kn, "no resource line")
        spans, innermost, leaf, kinds = analyze(ins)
        def region(i):
            j = innermost[i]
            if j >= 0:
                return kinds[j] if leaf[j] else "outer_body"
            return "straight"
        comm_idx = [i for i, x in enumerate(ins) if is_comm(x)]
        def near_comm(i): return min((abs(i - c) for c in comm_idx), default=10 ** 9)
        hot_work = [j for j in range(len(spans)) if leaf[j] and kinds[j].startswith("work")]
        comm_in_hot = [i for i in comm_idx if innermost[i] >= 0 and leaf[innermost[i]] and kinds[innermost[i]] in ("work_fma", "work_float", "mixed")]
        spills = [i for i, x in enumerate(ins) if is_spill(x)]
        ext_calls = [i for i, x in enumerate(ins) if is_ext_call(x)]
        loc_calls = [i for i, x in enumerate(ins) if is_local_call(x)]
        struct, tokens = [], []
        for j, (s, e) in enumerate(spans):
            body = ins[s:e + 1]
            tok = hashlib.md5("\n".join(normalize(x[2], x[3]) for x in body).encode()).hexdigest()[:10]
            st_ = (kinds[j], e - s + 1, sum(is_fma(x) for x in body), sum(is_spill(x) for x in body), sum(is_mem(x) for x in body))
            loop_rows.append([binname, kn, f"{ins[s][0]:#06x}", f"{ins[e][0]:#06x}", kinds[j], int(leaf[j]), e - s + 1,
                              st_[2], st_[3], st_[4], sum(is_ext_call(x) for x in body), sum(is_comm(x) for x in body), tok])
            if j in hot_work:
                struct.append(st_); tokens.append(tok)
        lengths = sorted(x[1] for x in struct)
        struct = [(x[0], x[2], x[3], x[4]) for x in struct]       # compare content, not loop-control length
        for i in spills:
            spill_rows.append([binname, kn, f"{ins[i][0]:#06x}", ins[i][2], ins[i][3], region(i),
                               near_comm(i) if comm_idx else "", f"{ins[spans[innermost[i]][0]][0]:#06x}" if innermost[i] >= 0 else ""])
        cnt = collections.Counter(
            ext_calls=len(ext_calls), local_calls=len(loc_calls), mmio=sum(is_mmio(x) for x in ins),
            strong=sum(".STRONG" in x[2] for x in ins), atomics=sum(is_atomic(x) for x in ins),
            bar=sum(x[2].startswith(("BAR.", "MEMBAR")) for x in ins), timer_reads=sum(is_timer(x) for x in ins),
            fma=sum(is_fma(x) for x in ins), spill=len(spills), comm=len(comm_idx))
        sreg = collections.Counter(region(i) for i in spills)
        creg = collections.Counter(region(i) for i in comm_idx)
        metrics[k] = dict(cnt=cnt, struct=sorted(struct), tokens=sorted(tokens), n=len(ins), lengths=lengths,
                          hot_fma=sum(x[1] for x in struct), comm_in_hot=len(comm_in_hot),
                          ext_calls_hot=sum(1 for i in ext_calls if region(i) in ("work_fma", "work_float", "mixed")))
        kern_rows.append([binname, md5[:12], kn, k[1], k[2], k[3], r.get("REG", ""), r.get("STACK", ""), r.get("LOCAL", ""),
                          r.get("SHARED", ""), len(ins), len(spans), len(hot_work), sum(1 for j in range(len(spans)) if not leaf[j]),
                          cnt["fma"], sum(x[1] for x in struct), cnt["ext_calls"],
                          sum(1 for i in ext_calls if region(i) in ("work_fma", "work_float", "mixed")),
                          cnt["local_calls"], ";".join(sorted({region(i) for i in loc_calls})),
                          cnt["mmio"], cnt["strong"], cnt["atomics"], cnt["bar"], cnt["timer_reads"], cnt["comm"],
                          len(comm_in_hot), creg["outer_body"], creg["straight"],
                          cnt["spill"], sreg["work_fma"] + sreg["work_float"] + sreg["mixed"], sreg["comm"],
                          sreg["outer_body"], sreg["straight"], sreg["other"]])
        hot.write(f"===== {kn}  ({info['dem']})  REG {r.get('REG')} STACK {r.get('STACK')} instructions {len(ins)}\n")
        for j in sorted(range(len(spans)), key=lambda j: spans[j][0]):
            s, e = spans[j]
            if not (leaf[j] and kinds[j] != "other") and not kinds[j].startswith("outer"):
                continue
            hot.write(f"--- loop {ins[s][0]:#06x}..{ins[e][0]:#06x} kind={kinds[j]} leaf={int(leaf[j])} len={e - s + 1}\n")
            if leaf[j]:
                for x in ins[s:min(e + 1, s + 48)]:
                    hot.write(f"    {x[0]:#06x} {x[1]:6s} {x[2]:26s} {x[3]}\n")
                if e - s + 1 > 48:
                    hot.write("    ...\n")
        hot.write("--- communication / timer / call instructions (region):\n")
        for i in sorted(set(comm_idx) | set(loc_calls)):
            x = ins[i]
            hot.write(f"    {x[0]:#06x} {x[1]:6s} {x[2]:26s} {x[3][:70]}  [{region(i)}]\n")
        hot.write("--- spills: " + (", ".join(f"{ins[i][0]:#06x} {ins[i][2]} [{region(i)}; {near_comm(i)} ins from comm]" for i in spills) or "none") + "\n")
    hot.close()

    for k in sorted(found):
        if k not in metrics:
            continue
        kn = kname(k)
        c = metrics[k]["cnt"]
        if metrics[k]["comm_in_hot"]:
            fail(binname, kn, f"{metrics[k]['comm_in_hot']} communication instructions inside hot leaf work loops")
        if k[0] == "k_pc":
            gate_rows.append([binname, kn, "PASS", f"present; ext_calls {c['ext_calls']} comm {c['comm']}"]); continue
        if k[3] == 0:
            helper_ok = bool(helpers) and metrics[k]["ext_calls_hot"] == 0
            if c["mmio"] or (c["ext_calls"] and not helper_ok):
                fail(binname, kn, f"baseline kernel has external calls={c['ext_calls']} mmio={c['mmio']} "
                                  f"(runtime helpers in binary: {helpers or 'none'})")
            elif k[0] == "k_seam2" and flavor == "lean" and (c["timer_reads"] or c["atomics"]):
                fail(binname, kn, f"lean absent kernel has timer_reads={c['timer_reads']} atomics={c['atomics']}")
            elif k[0] == "k_seam2" and flavor == "inst" and c["atomics"] < 2:
                fail(binname, kn, f"instrumented absent kernel lacks occupancy atomics ({c['atomics']})")
            else:
                gate_rows.append([binname, kn, "PASS", f"baseline; local_calls {c['local_calls']} "
                                                      f"runtime_helper_calls {c['ext_calls']} atomics {c['atomics']} "
                                                      f"timer_reads {c['timer_reads']} spills {c['spill']}"])
            continue
        sib = (k[0], k[1], k[2], 0)
        if sib not in metrics:
            continue
        s = metrics[sib]["cnt"]
        extra = c["comm"] - s["comm"]
        equiv = metrics[k]["struct"] == metrics[sib]["struct"]
        ident = metrics[k]["tokens"] == metrics[sib]["tokens"]
        dlen = max((abs(x - y) for x, y in zip(metrics[k]["lengths"], metrics[sib]["lengths"])), default=0) \
            if len(metrics[k]["lengths"]) == len(metrics[sib]["lengths"]) else -1
        note = (f"comm ops +{extra} (ext_calls {c['ext_calls']} = baseline {s['ext_calls']} + {c['ext_calls'] - s['ext_calls']}, "
                f"mmio {c['mmio']}, atomics {c['atomics']}); hot leaf work loops "
                f"{'equivalent' if equiv else 'DIFFER'}{' token-identical' if ident else ''} "
                f"(lengths present {metrics[k]['lengths']} baseline {metrics[sib]['lengths']}, max delta {dlen}) "
                f"(present {len(metrics[k]['struct'])} loops / {metrics[k]['hot_fma']} FMA, baseline "
                f"{len(metrics[sib]['struct'])} / {metrics[sib]['hot_fma']}); spills {c['spill']} vs {s['spill']}; "
                f"timer_reads {c['timer_reads']}")
        if metrics[k]["n"] <= metrics[sib]["n"] + 8 or extra <= 0:
            fail(binname, kn, "present kernel lacks communication machinery beyond its baseline: " + note)
        elif k[0] == "k_seam2" and flavor == "inst" and c["timer_reads"] < 2:
            fail(binname, kn, "instrumented present kernel lacks the post timer: " + note)
        elif k[0] == "k_seam2" and flavor == "lean" and c["timer_reads"] > s["timer_reads"]:
            gate_rows.append([binname, kn, "WARN", "lean present kernel reads the timer: " + note])
        else:
            gate_rows.append([binname, kn, "PASS" if equiv else "PASS-DIFF", note])
    summary.append(f"{binname} md5 {md5[:12]}: {len(found)} kernels parsed, {len(exp)} expected, "
                   f"{sum(1 for g in gate_rows if g[0] == binname and g[2] == 'FAIL')} FAIL, "
                   f"{sum(1 for g in gate_rows if g[0] == binname and g[2] == 'PASS-DIFF')} PASS-DIFF")

def wcsv(name, hdr, rows):
    with open(os.path.join(a.out, name), "w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)

wcsv("codegen_kernels.csv", ["binary", "md5", "kernel", "nlive", "work", "present", "regs", "stack", "lmem", "smem",
     "instructions", "loops", "hot_work_loops", "outer_loops", "fma_total", "fma_in_hot_loops", "ext_calls",
     "ext_calls_in_hot_loops", "local_calls", "local_call_regions", "mmio", "strong", "atomics", "bar", "timer_reads",
     "comm_ops", "comm_in_hot_loops", "comm_in_outer_body", "comm_straight", "spill_ops", "spill_in_hot_loops",
     "spill_in_comm_loops", "spill_in_outer_body", "spill_straight", "spill_other_loops"], kern_rows)
wcsv("codegen_loops.csv", ["binary", "kernel", "start", "end", "kind", "leaf", "length", "fma", "spill_ops", "mem_ops",
     "ext_calls", "comm_ops", "token_sig"], loop_rows)
wcsv("codegen_spills.csv", ["binary", "kernel", "addr", "opcode", "operands", "region", "ins_from_comm", "loop_start"], spill_rows)
wcsv("codegen_gate.csv", ["binary", "kernel", "gate", "detail"], gate_rows)
summary.append(f"TOTAL: {len(kern_rows)} kernels, {len(gate_rows)} gate rows, {fails} FAIL")
open(os.path.join(a.out, "SUMMARY.txt"), "w").write("\n".join(summary) + "\n")
print("\n".join(summary))
sys.exit(1 if fails else 0)
