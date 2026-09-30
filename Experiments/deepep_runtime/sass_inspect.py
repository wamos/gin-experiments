#!/usr/bin/env python3
"""sass_inspect.py <obj-or-.sass> <out_prefix> [mangled-substring ...]

For each selected function in `cuobjdump -sass` output:
  * instruction count, stack/spill ops (STL*/LDL*), and how many of those lie inside a loop span
    (from a backward branch target up to the branch) -- "hot" spill/stack ops;
  * every %globaltimer / %clock read with the preceding and following instructions, so each
    instrumentation stamp's position relative to syncs, CAS loops and doorbell stores can be checked.
Writes <out_prefix>.csv (one row per function) and <out_prefix>_timers.txt.
"""
import csv
import os
import re
import subprocess
import sys

src, out_prefix, *want = sys.argv[1:]
if src.endswith(".sass"):
    text = open(src).read()
else:
    env = dict(os.environ, PATH=os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin") + ":" + os.environ["PATH"])
    text = subprocess.run(["cuobjdump", "-sass", src], capture_output=True, text=True, env=env).stdout
want = want or ["8dispatchILb1ELb0ELi7168", "7combineILb0ELi7168"]

funcs, cur = {}, None
ins_re = re.compile(r"^\s*/\*([0-9a-f]{4,})\*/\s*(@!?P\d+\s+)?([A-Z][A-Z0-9_.]*)\s*(.*?)\s*;")
for line in text.splitlines():
    m = re.match(r"\s*Function\s*:\s*(\S+)", line)
    if m:
        cur = m.group(1) if any(w in m.group(1) for w in want) else None
        if cur:
            funcs[cur] = []
        continue
    if cur is None:
        continue
    m = ins_re.match(line)
    if m:
        funcs[cur].append((int(m.group(1), 16), (m.group(2) or "").strip(), m.group(3), m.group(4)))

rows = []
with open(out_prefix + "_timers.txt", "w") as tf:
    for name, ins in funcs.items():
        addr_idx = {a: i for i, (a, _, _, _) in enumerate(ins)}
        spans = []
        for i, (a, p, mn, ops) in enumerate(ins):
            if mn.startswith("BRA") or mn in ("BSSY",):
                t = re.findall(r"0x([0-9a-f]+)", ops)
                if t:
                    tgt = int(t[-1], 16)
                    if tgt <= a and tgt in addr_idx:
                        spans.append((addr_idx[tgt], i))
        in_loop = [False] * len(ins)
        for s, e in spans:
            for k in range(s, e + 1):
                in_loop[k] = True
        stack_ops = [i for i, x in enumerate(ins) if x[2].startswith(("STL", "LDL"))]
        timers = [i for i, x in enumerate(ins) if "SR_GLOBALTIMER" in x[3]]
        clocks = [i for i, x in enumerate(ins) if "SR_CLOCK" in x[3]]
        rows.append(dict(function=name, instructions=len(ins), stack_spill_ops=len(stack_ops),
                         stack_spill_ops_in_loops=sum(in_loop[i] for i in stack_ops), loops=len(spans),
                         globaltimer_reads=len(timers), clock_reads=len(clocks),
                         globaltimer_reads_in_loops=sum(in_loop[i] for i in timers)))
        tf.write(f"===== {name}\n")
        tf.write("hot stack/spill ops: " + ", ".join(f"{ins[i][0]:#06x} {ins[i][1]} {ins[i][2]} {ins[i][3]}" for i in stack_ops if in_loop[i]) + "\n")
        for i in timers:
            tf.write(f"--- timer read at {ins[i][0]:#06x}{' (in loop)' if in_loop[i] else ''}\n")
            for k in range(max(0, i - 8), min(len(ins), i + 6)):
                a, p, mn, ops = ins[k]
                tf.write(f"  {'>' if k == i else ' '} {a:#06x} {p:6s} {mn:28s} {ops}\n")
with open(out_prefix + ".csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["function"])
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(r)
