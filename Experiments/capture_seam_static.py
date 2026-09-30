#!/usr/bin/env python3
"""capture_seam_static.py <out_dir> <binary>... -> seam_static.csv, seam_gate.csv

Linked-binary resources (cuobjdump -res-usage) for every k_seam<NLIVE,PRESENT>
instantiation and the dormant-path SASS gate: the PRESENT=1 kernel must be
larger than its PRESENT=0 sibling and contain the submission machinery
(strong/MMIO store + MEMBAR for the inlined paths, CALL.ABS.NOINC for -rdc).
Exit 1 if any gate fails.
"""
import re, subprocess, sys, os, hashlib

out = sys.argv[1]; bins = sys.argv[2:]
os.makedirs(out, exist_ok=True)
def run(args): return subprocess.run(args, capture_output=True, text=True).stdout
def dem(n): return run(["c++filt", n]).strip()

res_rows, gate_rows, fails = [], [], 0
for b in bins:
    if not os.path.exists(b):
        print(f"[seam-static] MISSING {b}", file=sys.stderr); continue
    md5 = hashlib.md5(open(b, "rb").read()).hexdigest()[:12]
    cur = None
    for line in run(["cuobjdump", "-res-usage", b]).splitlines():
        m = re.match(r"\s*Function (\S+):", line)
        if m: cur = m.group(1); continue
        if cur and "REG:" in line:
            d = dict(re.findall(r"(\w+(?:\[\d\])?):(\d+)", line))
            dm = dem(cur)
            m = re.search(r"k_seam<(\d+), ?(\d+)>", dm)
            if m:
                res_rows.append([os.path.basename(b), md5, m.group(1), m.group(2), d.get("REG", "0"),
                                 d.get("STACK", "0"), d.get("LOCAL", "0"), d.get("SHARED", "0")])
            cur = None
    sass = run(["cuobjdump", "-sass", b])
    funcs = {}
    for chunk in re.split(r"\n\t\tFunction : ", sass)[1:]:
        name = chunk.split("\n", 1)[0]
        funcs[dem(name).split("(")[0]] = chunk
    for name, body in sorted(funcs.items()):
        m = re.search(r"k_seam<(\d+), ?1>", name)
        if not m: continue
        sib = funcs.get(name.replace(", 1>", ", 0>").replace(",1>", ",0>"), "")
        n_call = body.count("CALL.ABS.NOINC"); n_membar = body.count("MEMBAR")
        n_strong = len(re.findall(r"ST\w*\.E\S*\.STRONG", body)); n_mmio = body.count("MMIO")
        lines, sib_lines = body.count("\n"), sib.count("\n")
        ok = lines > sib_lines + 8 and (n_call > 0 or (n_membar > 0 and n_strong > 0) or n_mmio > 0)
        gate_rows.append([os.path.basename(b), m.group(1), str(n_call), str(n_membar), str(n_strong), str(n_mmio),
                          str(body.count("LDL")), str(body.count("STL")), str(lines), str(sib_lines), "PASS" if ok else "FAIL"])
        if not ok: fails += 1
with open(f"{out}/seam_static.csv", "w") as f:
    f.write("binary,md5,nlive,present,regs,stack,lmem,smem\n")
    for r in res_rows: f.write(",".join(r) + "\n")
with open(f"{out}/seam_gate.csv", "w") as f:
    f.write("binary,nlive,calls,membars,strong_stores,mmio,ldl,stl,present_sass_lines,absent_sass_lines,gate\n")
    for r in gate_rows: f.write(",".join(r) + "\n")
print(f"[seam-static] {len(res_rows)} kernels, {len(gate_rows)} gates, {fails} FAIL")
sys.exit(1 if fails else 0)
