#!/usr/bin/env python3
"""ll_runtime.py -- focused harness around the intact DeepEP legacy low-latency dispatch + combine.

One process per node (RANK = node rank, WORLD_SIZE = node count, like tests/legacy/test_low_latency.py),
spawning --num-processes local ranks. Every timed iteration is the unsplit operation pair

    dispatch(x, topk_idx, fp8, async_finish=False, return_recv_hook=False)
    combine(gemm_x, topk_idx, topk_weights, handle, bf16, zero_copy=False, return_recv_hook=False)

with no inserted GEMM, no per-rank host barrier inside the pair, and the original stream waits.

Timing contract (per iteration, all on the caller's current CUDA stream):
  ev0.record() -> dispatch host call -> ev1.record() -> combine host call -> ev2.record()
  dispatch event = ev1 - ev0, combine event = ev2 - ev1. Both include the DeepEP stream_wait handoffs,
  the comm-stream kernel, torch.empty allocations (no GPU kernels) and any GPU-idle host-launch gap.
  Outside the interval (identical for all variants/modes): tag writes, trace selection, flush_l2_cache,
  the alignment prelude (--align aligned: torch.cuda._sleep(2e7) + all_reduce, as bench_kineto), and the
  GPU-side validation queued after ev2. Host synchronization only at block boundaries.

Inputs: x/topk/weights are generated once per (tokens, rank) with the original seeds and masking policy
and saved to --routes; later runs load the identical tensors. Timed iterations overwrite the last 128
channels of x with an iteration/rank/token tag and the last 128 channels of the combine input with an
iteration/owner/source tag, so a stale buffer cannot pass validation.

Variants: A = production extension (no rt API); instrumented extension modes B (disabled), C (marks),
D<P> (per-call records on 1/P of SM-warps), DE<P> (+ empty stamp control), CD<P>, F (all records).
"""
import argparse
import hashlib
import json
import os
import random
import re
import socket
import sys
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist

import deep_ep
from deep_ep.utils.envs import init_dist
from deep_ep.utils.testing import flush_l2_cache

HCAS = ["mlx5_0", "mlx5_1", "mlx5_4", "mlx5_5"]
MODE_BITS = {"A": 0, "B": 0, "C": 1, "F": 3}


def parse_mode(tok):
    if tok in MODE_BITS:
        return dict(name=tok, bits=MODE_BITS[tok], period=1 if tok == "F" else 0)
    m = re.fullmatch(r"(CDE|CD|DE|D)(\d+)", tok)
    assert m, f"bad mode {tok}"
    return dict(name=tok, bits={"D": 2, "DE": 6, "CD": 3, "CDE": 7}[m.group(1)], period=int(m.group(2)))


def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tensor_sha(t):
    return hashlib.sha256(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


def read_counters():
    out = {}
    for h in HCAS:
        d = f"/sys/class/infiniband/{h}/ports/1"
        for sub in ("counters", "hw_counters"):
            try:
                for name in sorted(os.listdir(f"{d}/{sub}")):
                    try:
                        out[f"{h}/{sub}/{name}"] = int(open(f"{d}/{sub}/{name}").read().strip())
                    except Exception:
                        pass
            except FileNotFoundError:
                pass
    return out


def cast_back(fp8, scales):
    """Eager equivalent of deep_ep.utils.math.per_token_cast_back for [N, H] fp8 and [N, H/128] float scales."""
    n, h = fp8.shape
    return (fp8.to(torch.float32).view(n, -1, 128) * scales.view(n, -1, 1)).view(n, h)


def calc_diff_t(x, y):
    x, y = x.double() + 1, y.double() + 1
    return 1 - 2 * (x * y).sum() / (x * x + y * y).sum()


def gen_or_load_routes(args, rank):
    path = os.path.join(args.routes, f"t{args.num_tokens}_h{args.hidden}_k{args.num_topk}_e{args.num_experts}_r{rank}.pt")
    if os.path.exists(path):
        d = torch.load(path, map_location="cuda")
        return d, "loaded", path
    # Original test_main generation order and seeds (test_loop passes seed=1)
    seed = args.seed
    torch.manual_seed(seed + rank)
    random.seed(seed + rank)
    T, H = args.num_tokens, args.hidden
    rank_offset = 128
    x = torch.ones((T, H), dtype=torch.bfloat16, device="cuda") * (rank - rank_offset)
    x[:, -128:] = torch.arange(T, device="cuda").to(torch.bfloat16).view(-1, 1)
    x_perf = torch.randn((T, H), dtype=torch.bfloat16, device="cuda") * 0.1
    scores = torch.randn((T, args.num_experts), dtype=torch.float32, device="cuda").abs() + 1
    topk_idx = torch.topk(scores, args.num_topk, dim=-1, largest=True, sorted=True)[1].to(deep_ep.topk_idx_t)
    topk_weights = torch.randn((T, args.num_topk), dtype=torch.float32, device="cuda").abs()
    for _ in range(10):
        topk_idx[random.randint(0, T - 1), random.randint(0, args.num_topk - 1)] = -1
    d = dict(x_check=x, x_perf=x_perf, topk_idx=topk_idx, topk_weights=topk_weights)
    os.makedirs(args.routes, exist_ok=True)
    tmp = path + f".tmp{os.getpid()}"
    torch.save({k: v.cpu() for k, v in d.items()}, tmp)
    os.replace(tmp, path)
    return d, "generated", path


class Traces:
    """Per-launch GPU record arrays for one op (0 dispatch, 1 combine) and a shared flag array."""

    def __init__(self, C, dims, n_mark, n_put):
        self.C = C
        self.SM, self.W, self.NM, self.NS, self.NF, self.CTL = dims
        self.marks = [torch.zeros((max(n_mark, 1), self.SM, self.W, self.NM), dtype=torch.int64, device="cuda") for _ in range(2)]
        self.puts = [torch.zeros((max(n_put, 1), self.SM, self.W, self.NS, self.NF), dtype=torch.int64, device="cuda") for _ in range(2)]
        self.flags = torch.zeros((max(n_put, 1), self.SM, self.W), dtype=torch.int32, device="cuda")
        # rt_prepare requires non-null record pointers whenever rt_mode != 0; modes without bit 1 get these
        # zeroed dummies, which the kernel never dereferences (every put/flag access is gated on rt_mode & 2)
        self.dummy_put = torch.zeros((self.SM, self.W, self.NS, self.NF), dtype=torch.int64, device="cuda")
        self.dummy_flags = torch.zeros((self.SM, self.W), dtype=torch.int32, device="cuda")
        self.n_mark = self.n_put = 0
        self.mark_iter, self.put_iter = [], []
        sm = torch.arange(self.SM, device="cuda").view(-1, 1)
        w = torch.arange(self.W, device="cuda").view(1, -1)
        self._sm, self._w = sm, w

    def select(self, it, mode, offset):
        bits = mode["bits"]
        if bits == 0:
            for op in range(2):
                self.C.rt_set_trace(op, 0, 0, 0, 0)
            return None
        mk = pk = -1
        mark_ptr = put_ptr = flag_ptr = 0
        need_mark = bool(bits & 1) or bool(bits & 2)
        if need_mark:
            mk = self.n_mark
            assert mk < self.marks[0].shape[0], "mark capacity exceeded"
            self.n_mark += 1
            self.mark_iter.append(it)
        if bits & 2:
            pk = self.n_put
            assert pk < self.puts[0].shape[0], "put capacity exceeded"
            self.n_put += 1
            self.put_iter.append(it)
            P = mode["period"]
            sel = ((self._sm * 7 + self._w * 3 + pk * 5 + offset) % P) == 0 if P > 1 else torch.ones_like(self._sm * self._w, dtype=torch.bool)
            self.flags[pk] = sel.to(torch.int32) * 2
            flag_ptr = self.flags.data_ptr() + pk * self.flags[0].numel() * 4
        if pk < 0:
            flag_ptr = self.dummy_flags.data_ptr()
        for op in range(2):
            mp = self.marks[op].data_ptr() + mk * self.marks[op][0].numel() * 8 if mk >= 0 else 0
            pp = self.puts[op].data_ptr() + pk * self.puts[op][0].numel() * 8 if pk >= 0 else self.dummy_put.data_ptr()
            self.C.rt_set_trace(op, mp, pp, flag_ptr, bits)
        return (mk, pk)

    def export(self):
        out = {}
        for op, name in ((0, "dispatch"), (1, "combine")):
            m = self.marks[op][: self.n_mark]
            nz = m.nonzero()
            out[f"{name}_mark_idx"] = nz.to(torch.int32).cpu().numpy()
            out[f"{name}_mark_val"] = m[m != 0].cpu().numpy()
            p = self.puts[op][: self.n_put]
            rows = (p != 0).any(-1)
            out[f"{name}_put_idx"] = rows.nonzero().to(torch.int32).cpu().numpy()
            out[f"{name}_put_rows"] = p[rows].cpu().numpy()
        out["mark_iter"] = np.array(self.mark_iter, dtype=np.int64)
        out["put_iter"] = np.array(self.put_iter, dtype=np.int64)
        out["flags_sel_count"] = (self.flags[: self.n_put] != 0).sum((1, 2)).cpu().numpy() if self.n_put else np.zeros(0)
        return out


def test_loop(local_rank, num_local_ranks, args):
    rank, num_ranks, group = init_dist(local_rank, num_local_ranks)
    meta = dict(args=vars(args), rank=rank, local_rank=local_rank, num_ranks=num_ranks, host=socket.gethostname(), errors=[])
    out_prefix = os.path.join(args.out, f"rank{rank}")
    arrays = {}
    try:
        _run(rank, local_rank, num_ranks, group, args, meta, arrays)
    except Exception:
        meta["errors"].append(traceback.format_exc())
        print(f"[rank {rank}] ERROR\n{traceback.format_exc()}", flush=True)
        raise
    finally:
        np.savez_compressed(out_prefix + ".npz", **arrays)
        with open(out_prefix + ".json", "w") as f:
            json.dump(meta, f, indent=1, default=str)


def _run(rank, local_rank, num_ranks, group, args, meta, arrays):
    C = deep_ep._C
    T, H, K, NE = args.num_tokens, args.hidden, args.num_topk, args.num_experts
    E = NE // num_ranks
    S = num_ranks * T
    props = torch.cuda.get_device_properties(local_rank)
    meta.update(
        cuda_device=local_rank, gpu_name=props.name, gpu_uuid=str(getattr(props, "uuid", "")),
        pci_bus_id=getattr(props, "pci_bus_id", None), cpu_affinity=sorted(os.sched_getaffinity(0)),
        deep_ep_file=deep_ep.__file__, C_file=C.__file__, C_md5=md5_file(C.__file__), torch=torch.__version__,
        has_rt=hasattr(C, "rt_set_trace"), time_start=time.time())
    instrumented = meta["has_rt"]
    modes = [parse_mode(m) for m in args.modes.split(",")]
    if not instrumented:
        assert all(m["name"] == "A" for m in modes), "production extension only supports mode A"
    else:
        assert all(m["name"] != "A" for m in modes), "instrumented extension cannot run mode A"

    num_rdma_bytes = deep_ep.Buffer.get_low_latency_rdma_size_hint(T, H, num_ranks, NE)
    buffer = deep_ep.Buffer(group, num_rdma_bytes=num_rdma_bytes, low_latency_mode=True, num_qps_per_rank=E,
                            allow_nvlink_for_low_latency_mode=not args.disable_nvlink, explicitly_destroy=True)
    meta["num_rdma_bytes"] = num_rdma_bytes
    meta["env"] = {k: v for k, v in os.environ.items() if k.startswith(("NVSHMEM", "NCCL", "EP_", "CUDA", "SLURM_JOB", "SLURM_NODE"))}

    # ---------------- inputs
    d, src, path = gen_or_load_routes(args, rank)
    x_check, x_perf, topk_idx, topk_weights = d["x_check"], d["x_perf"], d["topk_idx"].to(deep_ep.topk_idx_t), d["topk_weights"]
    meta["routes"] = dict(source=src, path=path, x_check=tensor_sha(x_check), x_perf=tensor_sha(x_perf),
                          topk_idx=tensor_sha(topk_idx), topk_weights=tensor_sha(topk_weights),
                          masked_entries=int((topk_idx == -1).sum()), valid_routes=int((topk_idx >= 0).sum()))
    all_topk = torch.empty((num_ranks, T, K), dtype=topk_idx.dtype, device="cuda")
    dist.all_gather_into_tensor(all_topk, topk_idx, group=group)
    meta["routes"]["all_topk_sha"] = tensor_sha(all_topk)
    arrays["topk_idx"] = topk_idx.cpu().numpy()
    arrays["topk_weights"] = topk_weights.cpu().numpy()
    local_experts = torch.arange(E, device="cuda") + rank * E
    expected_count = (all_topk.view(num_ranks, -1, 1) == local_experts.view(1, 1, -1)).sum((0, 1)).to(torch.int32)  # [E]
    expected_layout_count = (all_topk.view(num_ranks, -1, 1) == local_experts.view(1, 1, -1)).sum(1).t().to(torch.int64)  # [E, R]
    # route-derived path expectation from this rank's own routes
    dst_rank = torch.where(topk_idx >= 0, topk_idx // E, torch.full_like(topk_idx, -1))
    per_dst = torch.stack([(dst_rank == j).sum() for j in range(num_ranks)]).cpu().tolist()
    meta["routes"]["routes_per_dst_rank"] = per_dst
    stats = torch.zeros((E,), dtype=torch.int32, device="cuda")

    def dispatch(x):
        return buffer.low_latency_dispatch(x, topk_idx, T, NE, cumulative_local_expert_recv_stats=stats,
                                           use_fp8=True, round_scale=False, use_ue8m0=False,
                                           async_finish=False, return_recv_hook=False)

    def combine(g, handle):
        return buffer.low_latency_combine(g, topk_idx, topk_weights, handle, use_logfmt=False, zero_copy=False,
                                          async_finish=False, return_recv_hook=False)

    wsum = topk_weights.masked_fill(topk_idx == -1, 0).sum(1, keepdim=True)  # [T,1]

    # ---------------- full validation (original check pattern) ----------------
    def full_validation(tag):
        res = {}
        stats.zero_()
        (fp8, scales), count, handle, _, _ = dispatch(x_check)
        layout = handle[1]
        begin, cnt = layout >> 32, layout & 0xFFFFFFFF
        res["count_eq_expected"] = bool(torch.equal(count, expected_count))
        res["stats_eq_count"] = bool(torch.equal(stats, count))
        res["layout_count_eq_expected"] = bool(torch.equal(cnt, expected_layout_count))
        s = torch.arange(S, device="cuda").view(1, 1, -1)
        inr = (s >= begin.unsqueeze(-1)) & (s < (begin + cnt).unsqueeze(-1))
        valid = inr.any(1)
        res["valid_eq_count"] = bool(torch.equal(valid.sum(1).to(torch.int32), count))
        src_r = inr.to(torch.int8).argmax(1)
        ve, vs = valid.nonzero(as_tuple=True)
        # exact checks in BF16, as the original test (per_token_cast_back returns bfloat16)
        rx = cast_back(fp8[ve, vs].contiguous(), scales[ve, vs].contiguous()).to(torch.bfloat16)
        body = rx[:, :-128]
        res["body_const"] = bool(torch.equal(body.amin(1), body.amax(1)))
        res["body_is_src_rank"] = bool(torch.equal(body[:, 0], (src_r[ve, vs] - 128).to(body.dtype)))
        res["tail_is_src_token"] = bool(((rx[:, -128:] - handle[0][ve, vs].view(-1, 1).to(rx.dtype)).abs().sum() == 0))
        g = torch.zeros((E, S, H), dtype=torch.bfloat16, device="cuda")
        g[ve, vs] = rx.to(torch.bfloat16)
        combined, _, _ = combine(g, handle)
        diff = float(calc_diff_t(x_check * wsum, combined))
        res["combine_diff"] = diff
        res["combine_ok"] = diff < 9e-4 and not bool(torch.isnan(combined).any())
        res["ok"] = all(v for k, v in res.items() if k not in ("combine_diff",))
        meta.setdefault("full_validation", {})[tag] = res
        return res

    for k in range(args.validate):
        full_validation(f"start{k}")

    # ---------------- reference perf dispatch ----------------
    # NOTE: the receive-slot order is not deterministic (per-(expert, source) blocks are placed by concurrent atomicAdd
    # on packed_recv_count, and senders assign slot indices by lane-0 atomics), so every per-slot comparison below is
    # keyed by (expert, source rank, token) through the *current* layout and src_info, with fixed shapes (no host sync).
    SENT = E * num_ranks * T + 1
    s_ar = torch.arange(S, device="cuda").view(1, 1, -1)
    e_ar = torch.arange(E, device="cuda").view(-1, 1)

    def slot_map(handle):
        layout = handle[1]
        begin, cnt = layout >> 32, layout & 0xFFFFFFFF
        inr = (s_ar >= begin.unsqueeze(-1)) & (s_ar < (begin + cnt).unsqueeze(-1))  # [E, R, S]
        valid = inr.any(1)
        src_r = inr.to(torch.int8).argmax(1).to(torch.int64)
        tokc = handle[0].to(torch.int64)
        key = torch.where(valid, (e_ar * num_ranks + src_r) * T + tokc, torch.full_like(tokc, SENT))
        return cnt, inr, valid, src_r, tokc, key

    def fingerprint(fp8, scales):
        # non-tag scale groups [E*S, 55] and sampled non-tag payload bytes [E*S, 64], flattened per slot
        # every non-tag payload byte, as exact int32 sums per 128-channel group (no advanced indexing on the payload:
        # indexed gathers of single byte columns gave inconsistent last columns in smoke tests)
        by = fp8.view(torch.uint8)[:, :, : H - 128].reshape(E * S, H // 128 - 1, 128).sum(-1, dtype=torch.int32)
        return scales[:, :, :-1].reshape(E * S, -1), by

    stats.zero_()
    (fp8, scales), count, handle, _, _ = dispatch(x_perf)
    cnt, inr, valid, src_r, tokc, key = slot_map(handle)
    ref_key_sorted, perm = torch.sort(key.view(-1))
    _sc, _by = fingerprint(fp8, scales)
    ref_sc_sorted, ref_by_sorted = _sc[perm].clone(), _by[perm].clone()
    ref_valid_sorted = ref_key_sorted < SENT
    ve, vs = valid.nonzero(as_tuple=True)
    gemm = torch.zeros((E, S, H), dtype=torch.bfloat16, device="cuda")
    gemm[ve, vs] = cast_back(fp8[ve, vs].contiguous(), scales[ve, vs].contiguous()).to(torch.bfloat16)
    ref_ok = bool(torch.equal(count, expected_count)) and bool(torch.equal(cnt, expected_layout_count))
    combined, _, _ = combine(gemm, handle)
    ref_diff = float(calc_diff_t((x_perf * wsum)[:, :-128], combined[:, :-128]))
    meta["reference"] = dict(count_ok=ref_ok, combine_body_diff=ref_diff, valid_slots=int(ve.numel()),
                             recv_per_src_rank=torch.bincount(src_r[ve, vs], minlength=num_ranks).cpu().tolist())
    # Timed combine keeps the original perf-test contract: a fixed combine input whose rows follow the reference layout
    # (same byte/copy/reduction work, but rows do not match the current slot order). Its tag block therefore depends only
    # on (iteration, owner rank), which the source can verify without knowing slots: tail(t) = sum_k w_k * f(it, owner_k).
    owners = torch.where(topk_idx >= 0, topk_idx // E, torch.zeros_like(topk_idx))
    wmask = topk_weights.masked_fill(topk_idx == -1, 0)
    tok = torch.arange(T, device="cuda")
    x_iter = x_perf.clone()

    def owner_tag(it, r_):
        return (it * 13 + r_ * 7) % 97 - 48

    checks = []  # per iteration GPU tensors

    def perf_validation(it, tag_name):
        """Untimed: dispatch x_iter, build the combine input from THIS dispatch output (cast back, as the original
        check loop), combine, and check body (original 9e-4 tolerance) and tags exactly keyed by the current layout."""
        x_iter[:, -128:] = ((it * 31 + rank * 5 + tok) % 127 - 63).to(torch.bfloat16).view(-1, 1)
        (fp8, scales), count, handle, _, _ = dispatch(x_iter)
        cnt, inr, valid, src_r, tokc, key = slot_map(handle)
        ks, pm = torch.sort(key.view(-1))
        sc_, by_ = fingerprint(fp8, scales)
        sc_mis = ((sc_[pm] != ref_sc_sorted) & ref_valid_sorted.view(-1, 1))
        by_mis = ((by_[pm] != ref_by_sorted) & ref_valid_sorted.view(-1, 1))
        diag = dict(scale_group_mismatch=sc_mis.sum(0).cpu().tolist(), byte_group_mismatch=by_mis.sum(0).cpu().tolist(),
                    slots_mismatch=int((sc_mis.any(1) | by_mis.any(1)).sum()), valid_slots=int(ref_valid_sorted.sum()),
                    max_scale_rel_diff=float(((sc_[pm] - ref_sc_sorted).abs() / ref_sc_sorted.abs().clamp_min(1e-30))[ref_valid_sorted].max()))
        ve_, vs_ = valid.nonzero(as_tuple=True)
        rx = cast_back(fp8[ve_, vs_].contiguous(), scales[ve_, vs_].contiguous()).to(torch.bfloat16)
        exp_tail = ((it * 31 + src_r[ve_, vs_] * 5 + tokc[ve_, vs_]) % 127 - 63).to(torch.bfloat16)
        g = torch.zeros((E, S, H), dtype=torch.bfloat16, device="cuda")
        g[ve_, vs_] = rx
        combined, _, _ = combine(g, handle)
        res = dict(count_ok=bool(torch.equal(count, expected_count)), layout_count_ok=bool(torch.equal(cnt, expected_layout_count)),
                   blocks_disjoint=bool(inr.sum(1).max() <= 1),
                   keys_ok=bool(torch.equal(torch.sort(key.view(-1))[0], ref_key_sorted)),
                   dispatch_tail_ok=bool(torch.equal(rx[:, -128:], exp_tail.view(-1, 1).expand(-1, 128))),
                   combine_body_diff=float(calc_diff_t((x_iter * wsum)[:, :-128], combined[:, :-128])),
                   combine_tail_rel=float(((combined[:, -128:].float() - x_iter[:, -128:].float() * wsum).abs() /
                                           (x_iter[:, -128:].float().abs() * wsum + 1)).max()))
        res["payload_diag"] = diag
        res["payload_ok"] = diag["slots_mismatch"] == 0
        res["ok"] = res["count_ok"] and res["layout_count_ok"] and res["blocks_disjoint"] and res["keys_ok"] and \
            res["dispatch_tail_ok"] and res["combine_body_diff"] < 9e-4 and res["combine_tail_rel"] < 0.02
        meta.setdefault("perf_validation", {})[tag_name] = res
        return res

    def run_iter(it, mode, tr_sel_offset, traces, align, record):
        # --- outside interval: tags, trace selection, cache flush, alignment prelude
        tag = ((it * 31 + rank * 5 + tok) % 127 - 63).to(torch.bfloat16)
        x_iter[:, -128:] = tag.view(-1, 1)
        gemm[:, :, -128:] = float(owner_tag(it, rank))
        sel = traces.select(it, mode, tr_sel_offset) if traces is not None else None
        flush_l2_cache(True)
        if align:
            torch.cuda._sleep(int(2e7))
            dist.all_reduce(dummy)
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        h0 = time.perf_counter_ns()
        ev[0].record()
        recv = dispatch(x_iter)
        ev[1].record()
        h1 = time.perf_counter_ns()
        combined, _, _ = combine(gemm, recv[2])
        ev[2].record()
        h2 = time.perf_counter_ns()
        # --- outside interval: GPU-side validation, no host sync
        (fp8, scales), count, handle = recv[0], recv[1], recv[2]
        cnt, inr, valid, src_r, tokc, key = slot_map(handle)
        ok_count = (count == expected_count).all() & (cnt == expected_layout_count).all() & (inr.sum(1).max() <= 1)
        key_sorted, perm = torch.sort(key.view(-1))
        ok_keys = (key_sorted == ref_key_sorted).all()
        sc_, by_ = fingerprint(fp8, scales)
        ok_body = ((sc_[perm] == ref_sc_sorted).all(1) & (by_[perm] == ref_by_sorted).all(1) | ~ref_valid_sorted).all()
        exp_tail = ((it * 31 + src_r * 5 + tokc) % 127 - 63).to(torch.float32)
        got_last = fp8[:, :, -1].to(torch.float32) * scales[:, :, -1]
        got_first = fp8[:, :, -128].to(torch.float32) * scales[:, :, -1]
        err_dtail = torch.where(valid, torch.maximum((got_last - exp_tail).abs(), (got_first - exp_tail).abs()),
                                torch.zeros_like(exp_tail)).max()
        exp_ctag = (wmask * owner_tag(it, owners).to(torch.float32)).sum(1, keepdim=True)
        rel_ctag = ((combined[:, -128:].to(torch.float32) - exp_ctag).abs() / (exp_ctag.abs() + 1.0)).max()
        nonfinite = ~torch.isfinite(combined.to(torch.float32)).all()
        checks.append(torch.stack([ok_count.double(), ok_keys.double(), ok_body.double(), err_dtail.double(),
                                   rel_ctag.double(), nonfinite.double()]))
        if record is not None:
            record.append((it, mode["name"], ev, h1 - h0, h2 - h1, sel))

    dummy = torch.ones(1, dtype=torch.float32, device="cuda")

    # ---------------- timer probe (instrumented only) ----------------
    if instrumented and args.timer_probe:
        n = 4096
        buf = torch.zeros(8 + n, dtype=torch.int64, device="cuda")
        C.rt_timer_probe(buf.data_ptr(), n, int(1e8))
        torch.cuda.synchronize()
        arrays["timer_probe_consecutive"] = buf[8:].cpu().numpy()
        arrays["timer_probe_spin"] = buf[:4].cpu().numpy()
        pair = []
        for _ in range(2):
            b = torch.zeros(8, dtype=torch.int64, device="cuda")
            C.rt_timer_probe(b.data_ptr(), 0, 0)
            torch.cuda.synchronize()
            pair.append((time.monotonic_ns(), int(b[1])))
            if len(pair) == 1:
                time.sleep(5.0)
        arrays["timer_probe_host_pair"] = np.array(pair, dtype=np.int64)

    dims = list(C.rt_dims()) if instrumented else None
    meta["rt_dims"] = dims

    # ---------------- plan: warmup, interleaved timed blocks, kineto blocks, census ----------------
    n_blocks = args.timed // args.block
    rec_modes = [m for m in modes if m["bits"]]
    n_mark = n_put = 0
    per_mode_launches = n_blocks * args.block + args.kineto_per_mode
    for m in rec_modes:
        if m["bits"] & 3:
            n_mark += per_mode_launches
        if m["bits"] & 2:
            n_put += per_mode_launches
    if instrumented and args.census:
        n_mark += args.census
        n_put += args.census
    traces = Traces(C, dims, n_mark, n_put) if instrumented else None
    meta["trace_capacity"] = dict(marks=n_mark, puts=n_put)

    it = 0
    for k in range(args.validate):
        perf_validation(it, f"start{k}")
        it += 1
    warm_mode = modes[0]
    for _ in range(args.warmup):
        run_iter(it, warm_mode, args.sample_offset, traces if warm_mode["bits"] == 0 else None, args.align == "aligned", None)
        it += 1
    torch.cuda.synchronize()
    n_warm_checks = len(checks)

    timed = []
    order = []
    for b in range(n_blocks):
        rot = modes[b % len(modes):] + modes[: b % len(modes)]
        for m in rot:
            for _ in range(args.block):
                run_iter(it, m, args.sample_offset, traces, args.align == "aligned", timed)
                order.append(it)
                it += 1
            torch.cuda.synchronize()
        perf_validation(it, f"block{b}")
        it += 1
    torch.cuda.synchronize()
    ev_ms = np.array([[r[2][0].elapsed_time(r[2][1]), r[2][1].elapsed_time(r[2][2]), r[2][0].elapsed_time(r[2][2])] for r in timed])
    arrays["timed_iter"] = np.array([r[0] for r in timed], dtype=np.int64)
    arrays["timed_mode"] = np.array([r[1] for r in timed])
    arrays["timed_event_ms"] = ev_ms
    arrays["timed_host_ns"] = np.array([[r[3], r[4]] for r in timed], dtype=np.int64)
    if instrumented:
        meta["geom_after_timed"] = [list(C.rt_get_geom(0)), list(C.rt_get_geom(1))]

    # ---------------- kineto kernel durations (separate profiled launches) ----------------
    if args.kineto_per_mode > 0:
        from torch.profiler import profile, ProfilerActivity
        kin = []
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for b in range(args.kineto_per_mode):
                for m in modes:
                    run_iter(it, m, args.sample_offset, traces, args.align == "aligned", kin)
                    it += 1
            torch.cuda.synchronize()
        tpath = args.out + f"/kineto_rank{rank}.json"
        prof.export_chrome_trace(tpath)
        data = json.load(open(tpath))
        evs = [e for e in data.get("traceEvents", []) if e.get("cat") == "kernel"]
        names = {}
        for e in evs:
            names[e["name"][:160]] = names.get(e["name"][:160], 0) + 1
        dk = sorted([e for e in evs if re.search(r"internode_ll::dispatch<", e["name"])], key=lambda e: e["ts"])
        ck = sorted([e for e in evs if re.search(r"internode_ll::combine<", e["name"])], key=lambda e: e["ts"])
        meta["kineto"] = dict(n_iter=len(kin), n_dispatch_kernels=len(dk), n_combine_kernels=len(ck),
                              kernel_names=dict(sorted(names.items(), key=lambda kv: -kv[1])[:40]),
                              dispatch_name=dk[0]["name"] if dk else None, combine_name=ck[0]["name"] if ck else None,
                              streams=sorted({str(e.get("args", {}).get("stream")) for e in dk + ck}))
        if len(dk) == len(kin) and len(ck) == len(kin):
            arrays["kineto_iter"] = np.array([r[0] for r in kin], dtype=np.int64)
            arrays["kineto_mode"] = np.array([r[1] for r in kin])
            arrays["kineto_kernel_us"] = np.array([[a["dur"], b["dur"]] for a, b in zip(dk, ck)], dtype=np.float64)
            arrays["kineto_event_ms"] = np.array([[r[2][0].elapsed_time(r[2][1]), r[2][1].elapsed_time(r[2][2]), r[2][0].elapsed_time(r[2][2])] for r in kin])
            arrays["kineto_kernel_ts_us"] = np.array([[a["ts"], b["ts"]] for a, b in zip(dk, ck)], dtype=np.float64)
        else:
            meta["errors"].append("kineto kernel count mismatch")
        if rank not in args.keep_kineto_ranks:
            os.remove(tpath)
        else:
            os.system(f"gzip -f {tpath}")

    # ---------------- focused CPU+CUDA trace for event-boundary inspection ----------------
    # every rank runs these iterations (the operation is collective); only kept ranks export the trace
    if args.focus > 0:
        from torch.profiler import profile, ProfilerActivity
        foc = []
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(args.focus):
                run_iter(it, modes[0], args.sample_offset, traces if modes[0]["bits"] == 0 else None, args.align == "aligned", foc)
                it += 1
            torch.cuda.synchronize()
        if rank in args.keep_kineto_ranks:
            fpath = args.out + f"/focus_rank{rank}.json"
            prof.export_chrome_trace(fpath)
            os.system(f"gzip -f {fpath}")
        arrays["focus_iter"] = np.array([r[0] for r in foc], dtype=np.int64)
        arrays["focus_event_ms"] = np.array([[r[2][0].elapsed_time(r[2][1]), r[2][1].elapsed_time(r[2][2]), r[2][0].elapsed_time(r[2][2])] for r in foc])

    # ---------------- census: known iteration count bracketed by counters (no NCCL inside) ----------------
    if args.census > 0:
        cen_mode = parse_mode("F") if instrumented else modes[0]
        qps = torch.zeros(8 + num_ranks * E * 8, dtype=torch.int64, device="cuda")
        for tag_ in ("idle", "census"):
            torch.cuda.synchronize()
            dist.barrier()
            time.sleep(args.settle)
            before = read_counters() if local_rank == 0 else {}
            if instrumented:
                qps.zero_()
                C.rt_qp_snapshot(qps.data_ptr(), num_ranks, E)
                torch.cuda.synchronize()
                arrays[f"{tag_}_qp_before"] = qps.cpu().numpy()
            t0 = time.monotonic()
            n_it = 0
            if tag_ == "census":
                cen = []
                for _ in range(args.census):
                    run_iter(it, cen_mode, 0, traces if instrumented else None, False, cen)
                    it += 1
                    n_it += 1
                torch.cuda.synchronize()
                arrays["census_iter"] = np.array([r[0] for r in cen], dtype=np.int64)
            else:
                torch.cuda.synchronize()
            dt = time.monotonic() - t0
            time.sleep(args.settle)
            after = read_counters() if local_rank == 0 else {}
            if instrumented:
                qps.zero_()
                C.rt_qp_snapshot(qps.data_ptr(), num_ranks, E)
                torch.cuda.synchronize()
                arrays[f"{tag_}_qp_after"] = qps.cpu().numpy()
            if local_rank == 0:
                meta[f"{tag_}_counters"] = dict(before=before, after=after, delta={k: after[k] - before[k] for k in after if k in before and after[k] != before[k]},
                                               iterations=n_it, active_s=dt, settle_s=args.settle)
            dist.barrier()

    # ---------------- final validation and export ----------------
    torch.cuda.synchronize()
    ch = torch.stack(checks).cpu().numpy() if checks else np.zeros((0, 6))
    arrays["checks"] = ch
    arrays["checks_iter_offset"] = np.array([n_warm_checks])
    for k in range(args.validate):
        full_validation(f"end{k}")
        perf_validation(it, f"end{k}")
        it += 1
    if traces is not None:
        arrays.update(traces.export())
        meta["geom_final"] = [list(C.rt_get_geom(0)), list(C.rt_get_geom(1))]
    bad = dict(count_layout=int((ch[:, 0] != 1).sum()), keys=int((ch[:, 1] != 1).sum()), payload_fingerprint=int((ch[:, 2] != 1).sum()),
               dispatch_tag=int((ch[:, 3] > 1e-3).sum()), combine_tag=int((ch[:, 4] > 0.02).sum()), nonfinite=int((ch[:, 5] != 0).sum()))
    meta["iteration_check_failures"] = bad
    meta["n_iterations"] = it
    meta["time_end"] = time.time()
    meta["valid"] = (not meta["errors"]) and all(v == 0 for v in bad.values()) and \
        all(r["ok"] for r in meta["full_validation"].values()) and meta["reference"]["count_ok"] and \
        all(r["ok"] for r in meta.get("perf_validation", {}).values())
    print(f"[rank {rank}] done it={it} valid={meta['valid']} fails={bad} C={meta['C_md5']}", flush=True)
    buffer.destroy()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--num-processes", type=int, default=4)
    p.add_argument("--num-tokens", type=int, default=128)
    p.add_argument("--hidden", type=int, default=7168)
    p.add_argument("--num-topk", type=int, default=8)
    p.add_argument("--num-experts", type=int, default=288)
    p.add_argument("--disable-nvlink", action="store_true")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--routes", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--modes", default="A")
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--timed", type=int, default=60, help="timed iterations per mode (rounded down to --block)")
    p.add_argument("--block", type=int, default=10)
    p.add_argument("--kineto-per-mode", type=int, default=30)
    p.add_argument("--focus", type=int, default=3)
    p.add_argument("--keep-kineto-ranks", type=lambda s: [int(x) for x in s.split(",") if x != ""], default=[0, 4])
    p.add_argument("--census", type=int, default=0)
    p.add_argument("--settle", type=float, default=2.0)
    p.add_argument("--sample-offset", type=int, default=0)
    p.add_argument("--validate", type=int, default=2)
    p.add_argument("--timer-probe", action="store_true")
    p.add_argument("--align", choices=["aligned", "free"], default="aligned")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.multiprocessing.spawn(test_loop, args=(args.num_processes, args), nprocs=args.num_processes)
