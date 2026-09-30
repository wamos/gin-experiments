#!/usr/bin/env python3
"""make_resources.py --stamp results/deepep_runtime/<stamp>

resources.csv: compiled resources of the timed LL instantiations for the production build (variant A) and the
instrumented build (variants B/C/D/F share one binary), from the archived build artifacts:
  raw/build/tu/<build>/ptxas_internode_ll.csv   ptxas -v (registers, stack frame, spill stores/loads) of the TU compile
  raw/build/tu/<build>/sass_inspect.csv         SASS instruction counts, stack/spill ops, ops inside loops, timer reads
  raw/build/linked/resusage_<build>_so.csv      cuobjdump -res-usage of the linked _C.so (regs, stack, smem)
Blocks per SM follow the sm_90 occupancy rule used in Experiments/deepep_causal/occupancy.py (65,536 registers/SM,
registers rounded up to 8 and allocated per warp, 64 warps/SM) for the 960-thread launch blocks DeepEP uses at
288 experts on 132 SMs. A register count above 64 would make the 960-thread block infeasible.
"""
import argparse
import math
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "deepep_causal"))
from occupancy import occ  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--stamp", required=True)
args = ap.parse_args()
B = os.path.join(args.stamp, "raw", "build")
KERNELS = {"dispatch<fp8,false,7168>": "8dispatchILb1ELb0ELi7168", "combine<bf16,7168,11,4>": "7combineILb0ELi7168ELi11ELi4",
           "rt_qp_snapshot_kernel": "rt_qp_snapshot_kernel", "rt_timer_probe_kernel": "rt_timer_probe_kernel"}
LINKED = {"dispatch<fp8,false,7168>": ("dispatch", "true;false;7168"), "combine<bf16,7168,11,4>": ("combine", "false;7168;11;4"),
          "rt_qp_snapshot_kernel": ("rt_qp_snapshot_kernel", ""), "rt_timer_probe_kernel": ("rt_timer_probe_kernel", "")}
THREADS = {"dispatch<fp8,false,7168>": 960, "combine<bf16,7168,11,4>": 960, "rt_qp_snapshot_kernel": 32, "rt_timer_probe_kernel": 32}
rows = []
for build, variants in (("production", "A"), ("instrumented", "B,C,D<P>,DE<P>,CD<P>,F")):
    px = pd.read_csv(os.path.join(B, "tu", build, "ptxas_internode_ll.csv"))
    sa = pd.read_csv(os.path.join(B, "tu", build, "sass_inspect.csv"))
    ln = pd.read_csv(os.path.join(B, "linked", f"resusage_{build}_so.csv"))
    for name, pat in KERNELS.items():
        p = px[px["mangled"].str.contains(pat)]
        if p.empty:
            continue
        p = p.iloc[0]
        s = sa[sa["function"].str.contains(pat)]
        lk, tm = LINKED[name]
        l = ln[(ln["kernel"] == lk) & (ln["tmpl"].fillna("") == tm)]
        regs = int(p["regs"])
        blocks, warps, _ = occ(regs, THREADS[name])
        rows.append(dict(
            build=build, variants=variants, kernel=name, mangled=p["mangled"], threads_per_block=THREADS[name],
            tu_regs=regs, tu_stack_bytes=int(p["stack"]), tu_spill_store_bytes=int(p["spill_st"]), tu_spill_load_bytes=int(p["spill_ld"]),
            linked_regs=int(l["regs"].iloc[0]) if len(l) else None, linked_stack_bytes=int(l["stack"].iloc[0]) if len(l) else None,
            linked_smem_bytes=int(l["smem"].iloc[0]) if len(l) else None,
            sass_instructions=int(s["instructions"].iloc[0]) if len(s) else None,
            sass_stack_spill_ops=int(s["stack_spill_ops"].iloc[0]) if len(s) else None,
            sass_stack_spill_ops_in_loops=int(s["stack_spill_ops_in_loops"].iloc[0]) if len(s) else None,
            sass_loops=int(s["loops"].iloc[0]) if len(s) else None,
            globaltimer_reads=int(s["globaltimer_reads"].iloc[0]) if len(s) else 0,
            clock64_reads=int(s["clock_reads"].iloc[0]) if len(s) else None,
            blocks_per_sm_rule=blocks, launch_feasible_at_block=blocks >= 1,
            regs_rounded_8=int(math.ceil(regs / 8) * 8)))
df = pd.DataFrame(rows)
out = os.path.join(args.stamp, "resources.csv")
df.to_csv(out, index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print(df.drop(columns=["mangled"]).to_string(index=False))
print("->", out)
