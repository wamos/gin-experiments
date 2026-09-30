#!/usr/bin/env python3
"""analyze_rt_ops.py --stamp results/deepep_runtime/<stamp>

Operation census and instrumented intervals from ll_runtime.py outputs (variant I runs).
Writes into the stamp directory:
  operations.csv   per run x rank x op x kind x destination: executed logical transfers per launch (census, mode F),
                   bytes, data/control WQEs, post decisions and doorbell writes, with route-derived expectations;
                   plus rows for device QP index deltas and per-NIC port/hw counter deltas over the census bracket
  intervals.csv    per run x rank x mode x op x interval: distribution of marker-derived intervals and sampled
                   per-call record intervals (microseconds), with the boundary definitions in `definition`
  raw/derived/put_samples_<pair>.csv.gz   every per-call record row (for figures)

Record layout (instrument_ll.py): put fields 0 entry, 1 WQE written, 2 ready-CAS exit, 3 post decision, 4 exit,
5 meta (kind | dst << 8 | qp << 16 | idx << 32 | num_wqes << 48 | (0x80|post_code) << 56), 6 bytes | base_wqe << 32,
7 empty-control stamp, 8 dispatch: after post-send warp sync / combine: copy end, 9 combine: copy start.
Kinds: 1 RDMA data put, 2 peer P2P copy, 3 same-rank local copy, 4 RDMA control atomic, 5 P2P control store,
6 local control store. Put slot 4 is the control slot.
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--stamp", required=True)
args = ap.parse_args()
RUNS = os.path.join(args.stamp, "raw", "runs")
os.makedirs(os.path.join(args.stamp, "raw", "derived"), exist_ok=True)

KIND = {1: "rdma_data", 2: "p2p_copy", 3: "local_copy", 4: "rdma_control", 5: "p2p_control", 6: "local_control"}
D_MARK = dict(ENTRY=0, SEND_LOOP_END=1, SEND_SYNCTHREADS=2, CNT_WAIT_START=3, CNT_WAIT_END=4, CNT_POST_END=5,
              SEND_PHASE_END=6, GRID_SYNC_END=7, RECV_WAIT_START=8, RECV_WAIT_END=9, RECV_GROUP_SYNC_END=10, END=11,
              CLK_ENTRY=15, CLK_END=16)
C_MARK = dict(ENTRY=0, MBAR_INIT_END=1, SEND_TOKENS_END=2, GROUP_SYNC_END=3, FLAG_WAIT_START=4, FLAG_WAIT_END=5,
              FLAG_POST_END=6, SEND_PHASE_END=7, RECV_WAIT_START=8, RECV_WAIT_END=9, PRE_GRID=10, GRID_SYNC_END=11,
              RECV_GROUP_SYNC_END=17, END=18, CLEAN_END=19, CLK_ENTRY=15, CLK_END=16)
# interval name -> (end mark, start mark, definition)
D_INT = {
    "warp_lifetime": ("END", "ENTRY", "lane-0 kernel-end stamp minus kernel-entry stamp of the same warp (end not warp-converged)"),
    "send_loop": ("SEND_LOOP_END", "ENTRY", "entry to end of the warp's send-role loop (token cast/issue or count reduce), lane 0"),
    "send_syncthreads_wait": ("SEND_SYNCTHREADS", "SEND_LOOP_END", "wait at the block __syncthreads after the send loops"),
    "count_wait": ("CNT_WAIT_END", "CNT_WAIT_START", "count role: busy wait until all local producers of the expert finished (finish-counter tag)"),
    "count_post": ("CNT_POST_END", "CNT_WAIT_END", "count role: address setup + count notification (RDMA atomic or P2P/local store)"),
    "send_phase_tail": ("SEND_PHASE_END", "SEND_SYNCTHREADS", "after syncthreads to the send-phase __syncwarp (includes count role)"),
    "grid_sync_wait": ("GRID_SYNC_END", "SEND_PHASE_END", "cg::this_grid().sync(): wait for every SM's send phase on this GPU"),
    "recv_wait": ("RECV_WAIT_END", "RECV_WAIT_START", "recv role: busy wait for the source rank's count notification"),
    "recv_group_wait": ("RECV_GROUP_SYNC_END", "GRID_SYNC_END", "grid sync to the warp-group bar.sync (includes the group's recv wait)"),
    "recv_copy": ("END", "RECV_GROUP_SYNC_END", "group sync to lane-0 end: token/scale copies into packed buffers"),
}
C_INT = {
    "warp_lifetime": ("END", "ENTRY", "lane-0 kernel-end stamp minus kernel-entry stamp of the same warp (end not warp-converged)"),
    "send_setup": ("MBAR_INIT_END", "ENTRY", "entry to m-barrier init sync (responsible warps)"),
    "send_tokens": ("SEND_TOKENS_END", "MBAR_INIT_END", "per-token TMA copy + RDMA issue loop of this sub-warp, lane 0"),
    "group_sync_wait": ("GROUP_SYNC_END", "SEND_TOKENS_END", "wait at the warp-group bar.sync for the other sub-warps' token loops"),
    "flag_wait": ("FLAG_WAIT_END", "FLAG_WAIT_START", "flag role: busy wait for the clean flag set by SM 0"),
    "flag_post": ("FLAG_POST_END", "FLAG_WAIT_END", "flag role: finish-flag notification (RDMA atomic or P2P/local store)"),
    "recv_wait": ("RECV_WAIT_END", "RECV_WAIT_START", "recv role: busy wait for the owner rank's finish flag"),
    "grid_sync_wait": ("GRID_SYNC_END", "PRE_GRID", "cg::this_grid().sync() before reduction: wait for all SMs incl. recv waits"),
    "recv_group_wait": ("RECV_GROUP_SYNC_END", "GRID_SYNC_END", "grid sync to the reduction group bar.sync"),
    "reduce": ("END", "RECV_GROUP_SYNC_END", "TMA load + weighted reduction + store, to lane-0 end"),
}
REC_INT = {  # (end field, start field, kinds, definition)
    "post_inclusive": (4, 0, (1,), "nvshmemi_ibgda_put_nbi_warp entry to exit (after its final __syncwarp), lane 0"),
    "post_wqe": (1, 0, (1,), "entry to WQE written (key lookup, reserve, WQE stores, first warp sync)"),
    "post_ready_wait": (2, 1, (1,), "WQE written to ready-head CAS exit (waits for earlier-reserved WQEs)"),
    "post_doorbell": (3, 2, (1,), "ready CAS exit to post decision done (post_send lock, DBR and doorbell when rung)"),
    "post_exit_sync": (4, 3, (1,), "post decision to the final __syncwarp"),
    "empty_stamp_control": (0, 7, (1, 2, 3), "two consecutive stamps (timer read + store) immediately before the call"),
    "dispatch_after_sync": (8, 4, (1,), "dispatch: put exit to the caller's post-send __syncwarp"),
    "copy_p2p_or_local": (8, 0, (2, 3), "dispatch: warp copy to peer/local buffer through the caller's __syncwarp"),
    "control_inclusive": (4, 0, (4, 5, 6), "count/flag notification: atomic WQE post or P2P/local store"),
    "control_doorbell": (3, 2, (4,), "control atomic: ready CAS exit to post done"),
}
DISPATCH_ONLY = {"dispatch_after_sync", "copy_p2p_or_local"}  # fields 8/9 mean copy end/start in combine
C_REC_INT = {"combine_copy": (8, 9, (1, 2, 3), "combine: token copy (TMA to send buffer or peer/local) start to flush sync")}


def stats(a):
    a = np.asarray(a, dtype=np.float64)
    if not len(a):
        return dict(n=0)
    return dict(n=len(a), p10=np.percentile(a, 10), median=np.median(a), p90=np.percentile(a, 90), p99=np.percentile(a, 99),
                 mean=a.mean(), max=a.max())


ops_rows, int_rows, samples = [], [], []
for rdir in sorted(glob.glob(os.path.join(RUNS, "*", "I_*_t*", "r*"))):
    pair = rdir.split(os.sep)[-3]
    m = re.fullmatch(r"I_(nvl|rdma)_t(\d+)", rdir.split(os.sep)[-2])
    transport, tokens, rep = m.group(1), int(m.group(2)), int(os.path.basename(rdir)[1:])
    metas = {}
    for j in sorted(glob.glob(os.path.join(rdir, "rank*.json"))):
        r = int(re.search(r"rank(\d+)", j).group(1))
        metas[r] = (json.load(open(j)), dict(np.load(j[:-5] + ".npz")))
    num_ranks = len(metas)
    key = dict(pair=pair, transport=transport, tokens=tokens, rep=rep)
    for r, (meta, arr) in sorted(metas.items()):
        host = meta["host"]
        E = meta["args"]["num_experts"] // num_ranks
        local = num_ranks // 2
        mark_iter = arr.get("mark_iter", np.zeros(0, dtype=np.int64))
        put_iter = arr.get("put_iter", np.zeros(0, dtype=np.int64))
        timed_mode = dict(zip(arr.get("timed_iter", []), arr.get("timed_mode", [])))
        timed_mode.update(dict(zip(arr.get("kineto_iter", []), arr.get("kineto_mode", []))))
        census_iters = set(arr.get("census_iter", np.zeros(0)).tolist())
        for it in census_iters:
            timed_mode[it] = "F_census"

        def path_kind(dst):
            if dst == r:
                return 3
            if transport == "nvl" and dst // local == r // local:
                return 2
            return 1

        # ---------------- census: executed operations per launch ----------------
        cen_launch_p = [k for k, it in enumerate(put_iter) if it in census_iters]
        n_cen = len(cen_launch_p)
        for op in ("dispatch", "combine"):
            idx, rows = arr.get(f"{op}_put_idx"), arr.get(f"{op}_put_rows")
            if idx is None or not len(idx):
                continue
            meta5 = rows[:, 5].astype(np.uint64)
            kind = (meta5 & np.uint64(0xff)).astype(int)
            dst = ((meta5 >> np.uint64(8)) & np.uint64(0xff)).astype(int)
            qp = ((meta5 >> np.uint64(16)) & np.uint64(0xffff)).astype(int)
            nwqe = ((meta5 >> np.uint64(48)) & np.uint64(0xff)).astype(int)
            pbyte = ((meta5 >> np.uint64(56)) & np.uint64(0xff)).astype(int)
            nbytes = (rows[:, 6].astype(np.uint64) & np.uint64(0xffffffff)).astype(np.int64)
            launch = idx[:, 0]
            df = pd.DataFrame(dict(launch=launch, sm=idx[:, 1], warp=idx[:, 2], slot=idx[:, 3], kind=kind, dst=dst, qp=qp,
                                   num_wqes=nwqe, posted=(pbyte & 1) > 0, rang=(pbyte & 2) > 0, valid=(pbyte & 0x80) > 0 | (kind != 1),
                                   bytes=nbytes))
            df["iter"] = [put_iter[k] for k in launch]
            df["mode"] = [timed_mode.get(it, "?") for it in df["iter"]]
            for name, (e, s, kinds, _) in list(REC_INT.items()) + (list(C_REC_INT.items()) if op == "combine" else []):
                if op == "combine" and name in DISPATCH_ONLY:
                    continue
                ok = np.isin(kind, kinds) & (rows[:, e] != 0) & (rows[:, s] != 0)
                df[name] = np.where(ok, (rows[:, e] - rows[:, s]) / 1e3, np.nan)
            samples.append(df.assign(op=op, rank=r, host=host, **key))
            cen = df[df["launch"].isin(cen_launch_p)]
            if n_cen:
                g = cen.groupby(["kind", "dst"]).agg(transfers=("kind", "size"), bytes=("bytes", "sum"), wqes=("num_wqes", "sum"),
                                                     posted=("posted", "sum"), doorbells=("rang", "sum")).reset_index()
                for _, row in g.iterrows():
                    ops_rows.append(dict(**key, rank=r, host=host, source="census_records", op=op, kind=KIND.get(int(row["kind"]), row["kind"]),
                                         dst=int(row["dst"]), launches=n_cen, per_launch_transfers=row["transfers"] / n_cen,
                                         per_launch_bytes=row["bytes"] / n_cen, per_launch_wqes=row["wqes"] / n_cen,
                                         per_launch_posted=row["posted"] / n_cen, per_launch_doorbells=row["doorbells"] / n_cen))
        # route-derived expectations (per launch)
        tk = arr["topk_idx"]
        for d in range(num_ranks):
            n_disp = int(((tk >= 0) & (tk // E == d)).sum())
            ops_rows.append(dict(**key, rank=r, host=host, source="expected_routes", op="dispatch", kind=KIND[path_kind(d)], dst=d,
                                 per_launch_transfers=n_disp))
            ops_rows.append(dict(**key, rank=r, host=host, source="expected_routes", op="dispatch",
                                 kind=KIND[path_kind(d) + 3], dst=d, per_launch_transfers=E))
            recv_from = meta.get("reference", {}).get("recv_per_src_rank", [0] * num_ranks)[d]
            ops_rows.append(dict(**key, rank=r, host=host, source="expected_recv_layout", op="combine", kind=KIND[path_kind(d)], dst=d,
                                 per_launch_transfers=recv_from))
            ops_rows.append(dict(**key, rank=r, host=host, source="expected_recv_layout", op="combine",
                                 kind=KIND[path_kind(d) + 3], dst=d, per_launch_transfers=E))
        # device QP management-index deltas over the census bracket
        for tag in ("idle", "census"):
            b, a = arr.get(f"{tag}_qp_before"), arr.get(f"{tag}_qp_after")
            if b is None:
                continue
            hdr = dict(num_rc_per_pe=int(a[0]), num_devices=int(a[1]), use_async_postsend=int(a[2]), log2_cumem_gran=int(a[3]), npes=int(a[4]))
            qb = b[8:].reshape(num_ranks, E, 8)
            qa = a[8:].reshape(num_ranks, E, 8)
            n_it = len(census_iters) if tag == "census" else 0
            for d in range(num_ranks):
                ops_rows.append(dict(**key, rank=r, host=host, source=f"device_qp_{tag}", op="both", kind="qp_indices", dst=d,
                                     launches=n_it, resv_head_delta=int((qa[d, :, 0] - qb[d, :, 0]).sum()),
                                     ready_head_delta=int((qa[d, :, 1] - qb[d, :, 1]).sum()),
                                     prod_idx_delta=int((qa[d, :, 2] - qb[d, :, 2]).sum()), qpn_nonzero=int((qa[d, :, 3] != 0).sum()),
                                     nwqes=int(qa[d, 0, 4]), **hdr))
        # port / hw counters (node level, recorded by local rank 0)
        for tag in ("idle", "census"):
            c = meta.get(f"{tag}_counters")
            if not c:
                continue
            for k, v in sorted(c["delta"].items()):
                nic, sub, name = k.split("/")
                ops_rows.append(dict(**key, rank=r, host=host, source=f"port_{tag}", op="node", kind=f"{sub}/{name}", nic=nic,
                                     launches=c["iterations"], counter_delta=v, active_s=c["active_s"]))

        # ---------------- marker intervals ----------------
        for op, MK, INT in (("dispatch", D_MARK, D_INT), ("combine", C_MARK, C_INT)):
            idx, val = arr.get(f"{op}_mark_idx"), arr.get(f"{op}_mark_val")
            if idx is None or not len(idx):
                continue
            SM, W = 132, 32
            L = int(idx[:, 0].max()) + 1
            dense = np.zeros((L, SM, W, 20), dtype=np.int64)
            dense[idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]] = val
            modes = np.array([timed_mode.get(it, "warm") for it in mark_iter[:L]])
            for mode in sorted(set(modes.tolist())):
                if mode in ("warm", "?"):
                    continue
                ls = np.nonzero(modes == mode)[0]
                sub = dense[ls]
                ent = sub[..., MK["ENTRY"]]
                if not (ent != 0).any():
                    continue  # no marks in this mode (D-only)
                for name, (e, s, definition) in INT.items():
                    a, b = sub[..., MK[e]], sub[..., MK[s]]
                    ok = (a != 0) & (b != 0)
                    v = (a[ok] - b[ok]) / 1e3
                    int_rows.append(dict(**key, rank=r, host=host, mode=mode, op=op, interval=name, source="marks", definition=definition,
                                         launches=len(ls), **stats(v), neg=int((v < 0).sum())))
                # per-launch progress spans on this GPU (same clock)
                endm = sub[..., MK["END"]]
                spans, send_spans, mhz = [], [], []
                for k in range(len(ls)):
                    e0 = ent[k][ent[k] != 0]
                    e1 = endm[k][endm[k] != 0]
                    sp = sub[k][..., MK["SEND_PHASE_END"]]
                    sp = sp[sp != 0]
                    if len(e0) and len(e1):
                        spans.append((e1.max() - e0.min()) / 1e3)
                    if len(e0) and len(sp):
                        send_spans.append((sp.max() - e0.min()) / 1e3)
                    ck0, ck1 = sub[k][..., MK["CLK_ENTRY"]], sub[k][..., MK["CLK_END"]]
                    okc = (ck0 != 0) & (ck1 != 0) & (ent[k] != 0) & (endm[k] != 0)
                    if okc.any():
                        dn = (endm[k][okc] - ent[k][okc]).astype(np.float64)
                        dc = (ck1[okc] - ck0[okc]).astype(np.float64)
                        mhz.append(np.median(dc[dn > 0] / dn[dn > 0]) * 1e3)
                int_rows.append(dict(**key, rank=r, host=host, mode=mode, op=op, interval="progress_span_entry_to_last_end", source="marks",
                                     definition="max lane-0 END minus min ENTRY over all warps of the launch (one GPU clock)", launches=len(ls), **stats(spans)))
                int_rows.append(dict(**key, rank=r, host=host, mode=mode, op=op, interval="progress_span_entry_to_last_send_phase_end",
                                     source="marks", definition="max SEND_PHASE_END minus min ENTRY over warps (includes preparation and scheduling)",
                                     launches=len(ls), **stats(send_spans)))
                int_rows.append(dict(**key, rank=r, host=host, mode=mode, op=op, interval="sm_mhz_in_kernel", source="marks",
                                     definition="clock64 cycles / globaltimer ns between a warp's entry and end, median over warps, MHz",
                                     launches=len(ls), **stats(mhz)))

samp = pd.concat(samples, ignore_index=True) if samples else pd.DataFrame()
if not samp.empty:
    for pair, g in samp.groupby("pair"):
        g.to_csv(os.path.join(args.stamp, "raw", "derived", f"put_samples_{pair}.csv.gz"), index=False)
    names = list(REC_INT) + list(C_REC_INT)
    for (pair, transport, tokens, rep, r, mode, op), g in samp.groupby(["pair", "transport", "tokens", "rep", "rank", "mode", "op"]):
        for name in names:
            if name not in g:
                continue
            v = g[name].dropna().values
            if not len(v):
                continue
            kinds = REC_INT.get(name, C_REC_INT.get(name))[2]
            int_rows.append(dict(pair=pair, transport=transport, tokens=tokens, rep=rep, rank=r, host=g["host"].iloc[0], mode=mode, op=op,
                                 interval=name, source="records", definition=REC_INT.get(name, C_REC_INT.get(name))[3],
                                 launches=g["launch"].nunique(), kinds=";".join(KIND[k] for k in kinds), **stats(v), neg=int((v < 0).sum())))
# ---------------- per-NIC reconciliation: census records vs responder hw counters and port packets ----------------
# GPU local rank i on a node uses HCA HCAS[i] (PXB pairing; NVSHMEM selects the nearest HCA). The reconciliation
# itself tests that assumption: responder request counts must match the census destined to that GPU.
HCAS = ["mlx5_0", "mlx5_1", "mlx5_4", "mlx5_5"]
MTU = 4096
ops_df = pd.DataFrame(ops_rows)
if not ops_df.empty and (ops_df["source"] == "census_records").any():
    cen = ops_df[ops_df["source"] == "census_records"]
    port = ops_df[ops_df["source"] == "port_census"]
    for (pair, transport, tokens, rep), g in cen.groupby(["pair", "transport", "tokens", "rep"]):
        p = port[(port["pair"] == pair) & (port["transport"] == transport) & (port["tokens"] == tokens) & (port["rep"] == rep)]
        if p.empty:
            continue
        hosts = g.groupby("rank")["host"].first()
        n_launch = int(p["launches"].iloc[0])
        for dst, dhost in hosts.items():
            nic = HCAS[dst % 4]
            to_dst = g[g["dst"] == dst]
            data_wqes = to_dst[to_dst["kind"] == "rdma_data"]["per_launch_wqes"].sum() * n_launch
            ctl_wqes = to_dst[to_dst["kind"] == "rdma_control"]["per_launch_wqes"].sum() * n_launch
            from_src = g[g["rank"] == dst]
            sent_data = from_src[from_src["kind"] == "rdma_data"]
            tx_pkts_lb = (np.ceil((sent_data["per_launch_bytes"] / sent_data["per_launch_wqes"].clip(lower=1)) / MTU)
                          * sent_data["per_launch_wqes"]).sum() * n_launch + \
                from_src[from_src["kind"] == "rdma_control"]["per_launch_wqes"].sum() * n_launch
            pn = p[(p["host"] == dhost) & (p["nic"] == nic)].set_index("kind")["counter_delta"]
            ops_rows.append(dict(pair=pair, transport=transport, tokens=tokens, rep=rep, rank=dst, host=dhost, nic=nic,
                                 source="reconciliation", op="both", kind="per_nic", launches=n_launch,
                                 expected_rx_write_requests=data_wqes, measured_rx_write_requests=pn.get("hw_counters/rx_write_requests", 0),
                                 expected_rx_atomic_requests=ctl_wqes, measured_rx_atomic_requests=pn.get("hw_counters/rx_atomic_requests", 0),
                                 expected_tx_packets_lower_bound=tx_pkts_lb, measured_port_xmit_packets=pn.get("counters/port_xmit_packets", 0),
                                 measured_port_rcv_packets=pn.get("counters/port_rcv_packets", 0),
                                 measured_port_xmit_octets=4 * pn.get("counters/port_xmit_data", 0),
                                 note="rx_* are responder hw_counters (lazily refreshed); port_xmit_data unit is 4 octets"))
pd.DataFrame(ops_rows).to_csv(os.path.join(args.stamp, "operations.csv"), index=False)
pd.DataFrame(int_rows).to_csv(os.path.join(args.stamp, "intervals.csv"), index=False)
print(f"operations rows {len(ops_rows)}, interval rows {len(int_rows)}, record rows {len(samp)}")
