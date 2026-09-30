#!/usr/bin/env python3
"""Extract per-call records (kinds 1 RDMA data put, 4 RDMA control atomic) for modes D8/D32 and census counts
(F_census) from the raw rank npz files. Mode mapping replicates analyze_rt_ops.py exactly (timed + kineto launches
carry their mode; census launches -> F_census). Output: one pickle with raw stamps per selected call.

Usage: extract_conditional.py OUT.pkl [STAMP_DIR] (default: the archived results/deepep_runtime stamp)."""
import glob
import os
import pickle
import re
import sys
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = sys.argv[1]
S = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "results/deepep_runtime/20260914T092939Z")
KEEP = ("D8", "D32")


def one(path):
    rdir = os.path.dirname(path)
    pair = rdir.split(os.sep)[-3]
    m = re.fullmatch(r"I_(nvl|rdma)_t(\d+)", rdir.split(os.sep)[-2])
    transport, tokens, rep = m.group(1), int(m.group(2)), int(os.path.basename(rdir)[1:])
    rank = int(re.search(r"rank(\d+)\.npz$", path).group(1))
    a = np.load(path)
    mode_of = dict(zip(a["timed_iter"].tolist(), a["timed_mode"].tolist()))
    if "kineto_iter" in a.files:
        mode_of.update(dict(zip(a["kineto_iter"].tolist(), a["kineto_mode"].tolist())))
    census = set(a["census_iter"].tolist()) if "census_iter" in a.files else set()
    for it in census:
        mode_of[it] = "F_census"
    put_iter = a["put_iter"]
    out = dict(pair=pair, transport=transport, tokens=tokens, rep=rep, rank=rank, recs={}, census={})
    for op in ("dispatch", "combine"):
        idx, rows = a[f"{op}_put_idx"], a[f"{op}_put_rows"]
        meta = rows[:, 5].view(np.uint64)
        kind = (meta & np.uint64(0xff)).astype(np.int64)
        pbyte = ((meta >> np.uint64(56)) & np.uint64(0xff)).astype(np.int64)
        launch = idx[:, 0]
        modes = np.array([mode_of.get(int(it), "?") for it in put_iter.tolist()])[launch]
        nbytes = (rows[:, 6].view(np.uint64) & np.uint64(0xffffffff)).astype(np.int64)
        for k in (1, 4):
            for md in KEEP:
                sel = (kind == k) & (modes == md)
                out["recs"][(op, k, md)] = dict(f=rows[sel, :5].copy(), posted=(pbyte[sel] & 1) > 0, rang=(pbyte[sel] & 2) > 0,
                                                valid=(pbyte[sel] & 0x80) > 0, launch=launch[sel].copy())
            sel = (kind == k) & (modes == "F_census")
            launches = np.unique(launch[modes == "F_census"])
            n_l = len(launches)
            out["census"][(op, k)] = dict(launches=n_l, transfers=int(sel.sum()), posted=int(((pbyte[sel] & 1) > 0).sum()),
                                          rang=int(((pbyte[sel] & 2) > 0).sum()), bytes=int(nbytes[sel].sum()),
                                          per_launch_rang=np.bincount(np.searchsorted(launches, launch[sel & ((pbyte & 2) > 0)]),
                                                                      minlength=n_l) if n_l else np.zeros(0),
                                          per_launch_transfers=np.bincount(np.searchsorted(launches, launch[sel]), minlength=n_l)
                                          if n_l else np.zeros(0))
    return out


if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(S, "raw", "runs", "*", "I_*_t*", "r*", "rank*.npz")))
    print(len(files), "rank files", flush=True)
    res = []
    with Pool(12) as p:
        for i, r in enumerate(p.imap_unordered(one, files, chunksize=1)):
            res.append(r)
            if i % 40 == 0:
                print(i, flush=True)
    pickle.dump(res, open(OUT, "wb"), protocol=4)
    print("done", len(res), flush=True)
