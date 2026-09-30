#!/usr/bin/env python3
"""instrument_ll.py <deepep checkout at dd758ca> -- apply the deepep_runtime instrumentation.

Every edit is an exact-anchor (or single-match regex) replacement; if any anchor is
missing or ambiguous the script exits without writing anything. The resulting
`git diff` is the archived instrumentation patch.

What is added (all inert unless the host enables it through `_C.rt_set_trace`):
  * ibgda_device.cuh: %globaltimer stamp helper; optional record pointer through
    nvshmemi_ibgda_put_nbi_warp / ibgda_submit_requests / nvshmemi_ibgda_amo_nonfetch_add
    (entry, WQE written, ready-CAS exit, post decision, exit; WQE/doorbell metadata).
    ibgda_post_send reports whether it rang the doorbell.
  * internode_ll.cu: lane-0 progress marks at existing sync points of dispatch and
    combine, per-token call records (sampled per SM/warp by a host flag array),
    control-operation records, recv-wait clock64 metadata, launch geometry, a
    device QP census kernel and a timer probe kernel.
  * api.cuh / buffer.hpp: declarations and pybind hooks (rt_dims, rt_set_trace,
    rt_get_geom, rt_qp_snapshot, rt_timer_probe).
"""
import pathlib
import re
import sys

root = pathlib.Path(sys.argv[1])
texts = {}


def load(rel):
    if rel not in texts:
        texts[rel] = (root / rel).read_text()
    return texts[rel]


def rep(rel, old, new):
    t = load(rel)
    n = t.count(old)
    if n != 1:
        sys.exit(f"[instrument] {rel}: anchor matched {n}x:\n{old}")
    texts[rel] = t.replace(old, new)


def resub(rel, pat, new):
    t, n = re.subn(pat, new, load(rel))
    if n != 1:
        sys.exit(f"[instrument] {rel}: regex {pat!r} matched {n}x")
    texts[rel] = t


# ---------------------------------------------------------------- compiled.cuh
CC = "csrc/kernels/legacy/compiled.cuh"
rep(CC, "#define LEGACY_NUM_TIMEOUT_CYCLES 200000000000ull  // 200G cycles ~= 100s\n",
    "#define LEGACY_NUM_TIMEOUT_CYCLES 200000000000ull  // 200G cycles ~= 100s\n"
    "\n"
    "// [deepep_runtime] instrumentation record geometry shared by host and device\n"
    "#define LEGACY_RT_MAX_SMS 132\n"
    "#define LEGACY_RT_MAX_WARPS 32\n"
    "#define LEGACY_RT_NUM_MARKS 20\n"
    "#define LEGACY_RT_NUM_PUT_SLOTS 5  // 4 token slots + 1 control slot\n"
    "#define LEGACY_RT_NUM_PUT_FIELDS 10\n"
    "#define LEGACY_RT_CTL_SLOT 4\n")

# ------------------------------------------------------------ ibgda_device.cuh
DEV = "csrc/kernels/legacy/ibgda_device.cuh"
rep(DEV, """__device__ static __forceinline__ nvshmemi_ibgda_device_state_t* ibgda_get_state() {
    return &nvshmemi_ibgda_device_state_d;
}
""", """__device__ static __forceinline__ nvshmemi_ibgda_device_state_t* ibgda_get_state() {
    return &nvshmemi_ibgda_device_state_d;
}

// [deepep_runtime] GPU-wide elapsed time (ns) and a private stamp store; instrumentation only, lane 0 only
__device__ static __forceinline__ uint64_t ll_rt_now() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

__device__ static __forceinline__ void ll_rt_stamp(uint64_t* slot) {
    st_na_global<int64_t>(reinterpret_cast<int64_t*>(slot), static_cast<int64_t>(ll_rt_now()));
}

// meta word: kind | dst_pe << 8 | qp << 16 | index/value << 32 | num_wqes << 48 | (0x80 | post code) << 56
__device__ static __forceinline__ uint64_t ll_rt_meta(int kind, int dst_pe, int qp_id, int idx, int num_wqes) {
    return static_cast<uint64_t>(kind & 0xff) | (static_cast<uint64_t>(dst_pe & 0xff) << 8) | (static_cast<uint64_t>(qp_id & 0xffff) << 16) |
        (static_cast<uint64_t>(idx & 0xffff) << 32) | (static_cast<uint64_t>(num_wqes & 0xff) << 48) | (1ull << 63);
}
""")

rep(DEV, "__device__ static __forceinline__ void ibgda_post_send(nvshmemi_ibgda_device_qp_t* qp, uint64_t new_prod_idx) {",
    "__device__ static __forceinline__ bool ibgda_post_send(nvshmemi_ibgda_device_qp_t* qp, uint64_t new_prod_idx) {")
rep(DEV, """    if (new_prod_idx > old_prod_idx) {
        ibgda_update_dbr(qp, new_prod_idx);""", """    const bool rang = new_prod_idx > old_prod_idx;
    if (rang) {
        ibgda_update_dbr(qp, new_prod_idx);""")
rep(DEV, """    ibgda_lock_release(&mvars->post_send_lock);
}""", """    ibgda_lock_release(&mvars->post_send_lock);
    return rang;
}""")

rep(DEV, "__device__ static __forceinline__ void ibgda_submit_requests(nvshmemi_ibgda_device_qp_t* qp,",
    "__device__ static __forceinline__ int ibgda_submit_requests(nvshmemi_ibgda_device_qp_t* qp,")
resub(DEV, r"(\n[ \t]*)int message_idx = 0\) \{", r"\1int message_idx = 0,\1uint64_t* rt_rec = nullptr) {")
rep(DEV, """    while (atomicCAS(ready_idx, base_wqe_idx, new_wqe_idx) != base_wqe_idx)
        ;

    // Always post, not in batch
    if (!state->use_async_postsend) {
        constexpr int kNumRequestInBatch = 4;
        if (kAlwaysDoPostSend or (message_idx + 1) % kNumRequestInBatch == 0)
            ibgda_post_send(qp, new_wqe_idx);
    }
}""", """    while (atomicCAS(ready_idx, base_wqe_idx, new_wqe_idx) != base_wqe_idx)
        ;
    if (rt_rec != nullptr)
        ll_rt_stamp(rt_rec + 2);

    // Always post, not in batch
    int rt_post_code = 0;
    if (!state->use_async_postsend) {
        constexpr int kNumRequestInBatch = 4;
        if (kAlwaysDoPostSend or (message_idx + 1) % kNumRequestInBatch == 0)
            rt_post_code = 1 | (ibgda_post_send(qp, new_wqe_idx) ? 2 : 0);
    }
    if (rt_rec != nullptr)
        ll_rt_stamp(rt_rec + 3);
    return rt_post_code;
}""")

rep(DEV, "    uint64_t req_rptr, uint64_t req_lptr, size_t bytes, int dst_pe, int qp_id, int lane_id, int message_idx) {\n",
    "    uint64_t req_rptr, uint64_t req_lptr, size_t bytes, int dst_pe, int qp_id, int lane_id, int message_idx, uint64_t* rt_rec = nullptr) {\n"
    "    // [deepep_runtime] inclusive-call entry (lane 0)\n"
    "    if (lane_id == 0 and rt_rec != nullptr)\n"
    "        ll_rt_stamp(rt_rec + 0);\n"
    "\n")
rep(DEV, """    uint64_t base_wqe_idx = 0;
    if (lane_id == 0)
        base_wqe_idx = ibgda_reserve_wqe_slots(qp, num_wqes);
    base_wqe_idx = __shfl_sync(0xffffffff, base_wqe_idx, 0);""", """    uint64_t base_wqe_idx = 0;
    if (lane_id == 0) {
        base_wqe_idx = ibgda_reserve_wqe_slots(qp, num_wqes);
        if (rt_rec != nullptr) {
            rt_rec[5] = ll_rt_meta(1, dst_pe, qp_id, message_idx, num_wqes);
            rt_rec[6] = (bytes & 0xffffffffull) | ((base_wqe_idx & 0xffffffffull) << 32);
        }
    }
    base_wqe_idx = __shfl_sync(0xffffffff, base_wqe_idx, 0);""")
rep(DEV, """    __syncwarp();

    // Submit
    if (lane_id == 0)
        ibgda_submit_requests<kAlwaysDoPostSend>(qp, base_wqe_idx, num_wqes, message_idx);
    __syncwarp();
}""", """    __syncwarp();
    if (lane_id == 0 and rt_rec != nullptr)
        ll_rt_stamp(rt_rec + 1);

    // Submit
    if (lane_id == 0) {
        const int rt_post_code = ibgda_submit_requests<kAlwaysDoPostSend>(qp, base_wqe_idx, num_wqes, message_idx, rt_rec);
        if (rt_rec != nullptr)
            reinterpret_cast<uint8_t*>(rt_rec + 5)[7] = static_cast<uint8_t>(0x80 | rt_post_code);
    }
    __syncwarp();
    if (lane_id == 0 and rt_rec != nullptr)
        ll_rt_stamp(rt_rec + 4);
}""")

rep(DEV, "    void* rptr, const int& value, int pe, int qp_id, bool is_local_copy = false) {",
    "    void* rptr, const int& value, int pe, int qp_id, bool is_local_copy = false, uint64_t* rt_rec = nullptr) {")
rep(DEV, "        nvshmemi_ibgda_device_qp_t* qp = ibgda_get_rc(pe, qp_id);\n",
    "        if (rt_rec != nullptr)\n"
    "            ll_rt_stamp(rt_rec + 0);\n"
    "        nvshmemi_ibgda_device_qp_t* qp = ibgda_get_rc(pe, qp_id);\n")
rep(DEV, """        ibgda_submit_requests<true>(qp, my_wqe_idx, 1);
    }
}""", """        if (rt_rec != nullptr) {
            ll_rt_stamp(rt_rec + 1);
            rt_rec[5] = ll_rt_meta(4, pe, qp_id, value, 1);
            rt_rec[6] = sizeof(int) | ((my_wqe_idx & 0xffffffffull) << 32);
        }
        const int rt_post_code = ibgda_submit_requests<true>(qp, my_wqe_idx, 1, 0, rt_rec);
        if (rt_rec != nullptr) {
            reinterpret_cast<uint8_t*>(rt_rec + 5)[7] = static_cast<uint8_t>(0x80 | rt_post_code);
            ll_rt_stamp(rt_rec + 4);
        }
    }
}""")

# ------------------------------------------------------------ internode_ll.cu
LL = "csrc/kernels/legacy/internode_ll.cu"
rep(LL, "namespace internode_ll {\n", """namespace internode_ll {

// [deepep_runtime] Instrumentation. Records live in caller-provided per-launch GPU arrays:
//   marks[sm][warp][LEGACY_RT_NUM_MARKS] and puts[sm][warp][LEGACY_RT_NUM_PUT_SLOTS][LEGACY_RT_NUM_PUT_FIELDS],
// written non-atomically by lane 0 of the owning warp. `rt_mode` bit 0: progress marks; bit 1: per-call records for
// warps whose `rt_flags[sm][warp]` has bit 1; bit 2: empty stamp control right before each recorded call.
// Put fields: 0 entry, 1 WQE written, 2 ready-CAS exit, 3 post decision, 4 exit, 5 meta, 6 bytes | base WQE << 32,
//   7 empty-control stamp, 8 dispatch: after the post-send warp sync / combine: copy end, 9 combine: copy start.
constexpr int RT_ENTRY = 0;
constexpr int RT_D_SEND_LOOP_END = 1, RT_D_SEND_SYNCTHREADS = 2, RT_D_CNT_WAIT_START = 3, RT_D_CNT_WAIT_END = 4,
              RT_D_CNT_POST_END = 5, RT_D_SEND_PHASE_END = 6, RT_D_GRID_SYNC_END = 7, RT_D_RECV_WAIT_START = 8,
              RT_D_RECV_WAIT_END = 9, RT_D_RECV_GROUP_SYNC_END = 10, RT_D_END = 11;
constexpr int RT_C_MBAR_INIT_END = 1, RT_C_SEND_TOKENS_END = 2, RT_C_GROUP_SYNC_END = 3, RT_C_FLAG_WAIT_START = 4,
              RT_C_FLAG_WAIT_END = 5, RT_C_FLAG_POST_END = 6, RT_C_SEND_PHASE_END = 7, RT_C_RECV_WAIT_START = 8,
              RT_C_RECV_WAIT_END = 9, RT_C_PRE_GRID = 10, RT_C_GRID_SYNC_END = 11, RT_C_RECV_GROUP_SYNC_END = 17,
              RT_C_END = 18, RT_C_CLEAN_END = 19;
constexpr int RT_META_RECV = 12, RT_META_GEOM = 13, RT_OVF = 14, RT_CLK_ENTRY = 15, RT_CLK_END = 16;

#define RT_WIDX() (sm_id * LEGACY_RT_MAX_WARPS + warp_id)
#define RT_MARK(slot)                                                                       \\
    do {                                                                                    \\
        if (lane_id == 0 and (rt_mode & 1))                                                 \\
            ll_rt_stamp(rt_mark + (RT_WIDX() * LEGACY_RT_NUM_MARKS + (slot)));              \\
    } while (0)
#define RT_MARK_VALUE(slot, value)                                                          \\
    do {                                                                                    \\
        if (lane_id == 0 and (rt_mode & 1))                                                 \\
            st_na_global<int64_t>(reinterpret_cast<int64_t*>(rt_mark + (RT_WIDX() * LEGACY_RT_NUM_MARKS + (slot))), \\
                                  static_cast<int64_t>(value));                             \\
    } while (0)

// Record pointer for token ordinal `k` (k < 0 selects the control slot), or nullptr when not recorded.
__device__ __forceinline__ uint64_t* rt_token_rec(uint64_t* rt_mark, uint64_t* rt_put, const int* rt_flags, int rt_mode, int widx, int lane_id, int k) {
    if (lane_id != 0 or (rt_mode & 2) == 0)
        return nullptr;
    if ((__ldg(rt_flags + widx) & 2) == 0)
        return nullptr;
    if (k >= LEGACY_RT_CTL_SLOT) {
        if (rt_mark != nullptr)
            rt_mark[widx * LEGACY_RT_NUM_MARKS + RT_OVF] += 1;
        return nullptr;
    }
    const int slot = k < 0 ? LEGACY_RT_CTL_SLOT : k;
    return rt_put + (widx * LEGACY_RT_NUM_PUT_SLOTS + slot) * LEGACY_RT_NUM_PUT_FIELDS;
}

struct RtConfig {
    uint64_t* mark = nullptr;
    uint64_t* put = nullptr;
    const int* flags = nullptr;
    int mode = 0;
};
static RtConfig g_rt_cfg[2];
static int64_t g_rt_geom[2][8] = {};

void rt_set_trace(int op, uint64_t* mark, uint64_t* put, const int* flags, int mode) {
    EP_HOST_ASSERT(op == 0 or op == 1);
    g_rt_cfg[op].mark = mark;
    g_rt_cfg[op].put = put;
    g_rt_cfg[op].flags = flags;
    g_rt_cfg[op].mode = mode;
}

void rt_get_geom(int op, int64_t* out) {
    EP_HOST_ASSERT(op == 0 or op == 1);
    for (int i = 0; i < 8; ++i)
        out[i] = g_rt_geom[op][i];
}

static const RtConfig& rt_prepare(int op, int num_sms, int num_threads, int num_warp_groups, int num_warps_per_group, int smem_size) {
    g_rt_geom[op][0] = num_sms;
    g_rt_geom[op][1] = num_threads;
    g_rt_geom[op][2] = num_warp_groups;
    g_rt_geom[op][3] = num_warps_per_group;
    g_rt_geom[op][4] = smem_size;
    g_rt_geom[op][5] += 1;
    const auto& cfg = g_rt_cfg[op];
    if (cfg.mode != 0)
        EP_HOST_ASSERT(num_sms <= LEGACY_RT_MAX_SMS and num_threads <= 32 * LEGACY_RT_MAX_WARPS and cfg.mark != nullptr and
                       cfg.put != nullptr and cfg.flags != nullptr);
    return cfg;
}
""")

# dispatch kernel
resub(LL, r"(bool round_scale,\s*\n\s*int phases)\) \{",
      r"\1,\n                                                    uint64_t* rt_mark,\n"
      r"                                                    uint64_t* rt_put,\n"
      r"                                                    const int* rt_flags,\n"
      r"                                                    int rt_mode) {")
rep(LL, """    __shared__ int shared_num_tokens_sent_per_expert[kNumMaxWarpGroups];

""", """    __shared__ int shared_num_tokens_sent_per_expert[kNumMaxWarpGroups];

    // [deepep_runtime] entry mark, in-kernel clock pairing and launch geometry
    RT_MARK(RT_ENTRY);
    RT_MARK_VALUE(RT_CLK_ENTRY, clock64());
    if (sm_id == 0 and warp_id == 0)
        RT_MARK_VALUE(RT_META_GEOM,
                      static_cast<uint64_t>(num_sms) | (static_cast<uint64_t>(blockDim.x) << 16) | (static_cast<uint64_t>(num_warp_groups) << 32) |
                          (static_cast<uint64_t>(num_warps_per_group) << 40) | (static_cast<uint64_t>(rank) << 48));

""")
rep(LL, """                slot_idx = __shfl_sync(0xffffffff, slot_idx, 0);
""", """                slot_idx = __shfl_sync(0xffffffff, slot_idx, 0);
                uint64_t* rt_rec = rt_token_rec(rt_mark, rt_put, rt_flags, rt_mode, RT_WIDX(), lane_id, token_idx / num_sms);
""")
rep(LL, """                if (not is_rank_masked<true>(mask_buffer_ptr, dst_rank)) {
                    if (dst_p2p_ptr == 0) {
                        nvshmemi_ibgda_put_nbi_warp(dst_ptr, src_ptr, num_bytes_per_msg, dst_rank, dst_expert_local_idx, lane_id, slot_idx);
                    } else {
""", """                if (not is_rank_masked<true>(mask_buffer_ptr, dst_rank)) {
                    if (rt_rec != nullptr and (rt_mode & 4))
                        ll_rt_stamp(rt_rec + 7);
                    if (dst_p2p_ptr == 0) {
                        nvshmemi_ibgda_put_nbi_warp(dst_ptr, src_ptr, num_bytes_per_msg, dst_rank, dst_expert_local_idx, lane_id, slot_idx, rt_rec);
                    } else {
                        if (rt_rec != nullptr) {
                            ll_rt_stamp(rt_rec + 0);
                            rt_rec[5] = ll_rt_meta(dst_rank == rank ? 3 : 2, dst_rank, dst_expert_local_idx, slot_idx, 0);
                            rt_rec[6] = num_bytes_per_msg;
                        }
""")
rep(LL, """                // Increase counter after finishing
                __syncwarp();
""", """                // Increase counter after finishing
                __syncwarp();
                if (rt_rec != nullptr)
                    ll_rt_stamp(rt_rec + 8);
""")
rep(LL, """    }
    __syncthreads();

    // Issue count sends
""", """    }
    RT_MARK(RT_D_SEND_LOOP_END);
    __syncthreads();
    RT_MARK(RT_D_SEND_SYNCTHREADS);

    // Issue count sends
""")
rep(LL, """        while (ld_acquire_global(atomic_finish_counter_per_expert + responsible_expert_idx) != LEGACY_FINISHED_SUM_TAG * 2)
            ;
""", """        RT_MARK(RT_D_CNT_WAIT_START);
        while (ld_acquire_global(atomic_finish_counter_per_expert + responsible_expert_idx) != LEGACY_FINISHED_SUM_TAG * 2)
            ;
        RT_MARK(RT_D_CNT_WAIT_END);
""")
rep(LL, """        if (not is_rank_masked(mask_buffer_ptr, dst_rank)) {
            if (dst_p2p_ptr == 0) {
                nvshmemi_ibgda_amo_nonfetch_add(reinterpret_cast<int*>(dst_ptr), -num_tokens_sent - 1, dst_rank, dst_expert_local_idx);
            } else {
                st_release_sys_global(reinterpret_cast<int*>(dst_p2p_ptr), -num_tokens_sent - 1);
            }
        }
""", """        if (not is_rank_masked(mask_buffer_ptr, dst_rank)) {
            uint64_t* rt_ctl = rt_token_rec(rt_mark, rt_put, rt_flags, rt_mode, RT_WIDX(), lane_id, -1);
            if (dst_p2p_ptr == 0) {
                nvshmemi_ibgda_amo_nonfetch_add(reinterpret_cast<int*>(dst_ptr), -num_tokens_sent - 1, dst_rank, dst_expert_local_idx, false, rt_ctl);
            } else {
                if (rt_ctl != nullptr) {
                    ll_rt_stamp(rt_ctl + 0);
                    rt_ctl[5] = ll_rt_meta(dst_rank == rank ? 6 : 5, dst_rank, dst_expert_local_idx, -num_tokens_sent - 1, 0);
                }
                st_release_sys_global(reinterpret_cast<int*>(dst_p2p_ptr), -num_tokens_sent - 1);
                if (rt_ctl != nullptr)
                    ll_rt_stamp(rt_ctl + 4);
            }
        }
        RT_MARK(RT_D_CNT_POST_END);
""")
rep(LL, """            packed_recv_count[dst_expert_local_idx] = 0;
    }
    __syncwarp();

// Receiving phase
LOW_LATENCY_DISPATCH_RECV:
    if ((phases & LEGACY_LOW_LATENCY_RECV_PHASE) == 0)
        return;

    // For send-and-recv kernels, we need a grid sync for making `packed_recv_count` visible
    if (phases & LEGACY_LOW_LATENCY_SEND_PHASE)
        cg::this_grid().sync();
""", """            packed_recv_count[dst_expert_local_idx] = 0;
    }
    __syncwarp();
    RT_MARK(RT_D_SEND_PHASE_END);

// Receiving phase
LOW_LATENCY_DISPATCH_RECV:
    if ((phases & LEGACY_LOW_LATENCY_RECV_PHASE) == 0) {
        RT_MARK(RT_D_END);
        RT_MARK_VALUE(RT_CLK_END, clock64());
        return;
    }

    // For send-and-recv kernels, we need a grid sync for making `packed_recv_count` visible
    if (phases & LEGACY_LOW_LATENCY_SEND_PHASE) {
        cg::this_grid().sync();
        RT_MARK(RT_D_GRID_SYNC_END);
    }
""")
rep(LL, """        if (sub_warp_id == 1 and lane_id == 0) {
            auto start_time = clock64();
""", """        if (sub_warp_id == 1 and lane_id == 0) {
            RT_MARK(RT_D_RECV_WAIT_START);
            auto start_time = clock64();
""")
rep(LL, """            // Do not receive tokens if rank timeout or masked
""", """            RT_MARK(RT_D_RECV_WAIT_END);
            // Do not receive tokens if rank timeout or masked
""")
rep(LL, """            num_recv_tokens = -num_recv_tokens - 1;
""", """            num_recv_tokens = -num_recv_tokens - 1;
            RT_MARK_VALUE(RT_META_RECV,
                          static_cast<uint64_t>(static_cast<uint32_t>(num_recv_tokens)) |
                              ((wait_recv_cost > 0xffffffffull ? 0xffffffffull : wait_recv_cost) << 32));
""")
rep(LL, """        asm volatile("bar.sync %0, %1;" ::"r"(warp_group_id + 2), "r"(num_warps_per_group * 32));
""", """        asm volatile("bar.sync %0, %1;" ::"r"(warp_group_id + 2), "r"(num_warps_per_group * 32));
        RT_MARK(RT_D_RECV_GROUP_SYNC_END);
""")
rep(LL, """    }
}

void dispatch(void* packed_recv_x,
""", """    }
    RT_MARK(RT_D_END);
    RT_MARK_VALUE(RT_CLK_END, clock64());
}

void dispatch(void* packed_recv_x,
""")
rep(LL, """    SETUP_LAUNCH_CONFIG(num_sms, num_warps * 32, stream);
    SWITCH_HIDDEN(DISPATCH_LAUNCH_CASE);
""", """    const auto& rt_cfg = rt_prepare(0, num_sms, num_warps * 32, num_warp_groups, num_warps_per_group, 0);
    SETUP_LAUNCH_CONFIG(num_sms, num_warps * 32, stream);
    SWITCH_HIDDEN(DISPATCH_LAUNCH_CASE);
""")
resub(LL, r"(round_scale,[ \t]*\\\n[ \t]*)phases\);", r"\1phases, rt_cfg.mark, rt_cfg.put, rt_cfg.flags, rt_cfg.mode);")

# combine kernel
resub(LL, r"(int num_warps_per_group,\s*\n\s*int phases,\s*\n\s*bool zero_copy)\) \{",
      r"\1,\n                                                   uint64_t* rt_mark,\n"
      r"                                                   uint64_t* rt_put,\n"
      r"                                                   const int* rt_flags,\n"
      r"                                                   int rt_mode) {")
rep(LL, """    // Sending phase
    if ((phases & LEGACY_LOW_LATENCY_SEND_PHASE) == 0)
        goto LOW_LATENCY_COMBINE_RECV;
""", """    // [deepep_runtime] entry mark, in-kernel clock pairing and launch geometry
    RT_MARK(RT_ENTRY);
    RT_MARK_VALUE(RT_CLK_ENTRY, clock64());
    if (sm_id == 0 and warp_id == 0)
        RT_MARK_VALUE(RT_META_GEOM,
                      static_cast<uint64_t>(num_sms) | (static_cast<uint64_t>(num_threads) << 16) | (static_cast<uint64_t>(num_warp_groups) << 32) |
                          (static_cast<uint64_t>(num_warps_per_group) << 40) | (static_cast<uint64_t>(rank) << 48));

    // Sending phase
    if ((phases & LEGACY_LOW_LATENCY_SEND_PHASE) == 0)
        goto LOW_LATENCY_COMBINE_RECV;
""")
rep(LL, """        if (lane_id == 0)
            atomic_add_release_global(atomic_clean_flag, num_experts);
    }
""", """        if (lane_id == 0)
            atomic_add_release_global(atomic_clean_flag, num_experts);
        RT_MARK(RT_C_CLEAN_END);
    }
""")
rep(LL, """        if (lane_id < kNumStages) {
            mbarrier_init(full_barriers[lane_id], 1);
            fence_barrier_init();
        }
        __syncwarp();
""", """        if (lane_id < kNumStages) {
            mbarrier_init(full_barriers[lane_id], 1);
            fence_barrier_init();
        }
        __syncwarp();
        RT_MARK(RT_C_MBAR_INIT_END);
""")
rep(LL, """                int num_send_bytes = hidden * sizeof(nv_bfloat16);
""", """                int num_send_bytes = hidden * sizeof(nv_bfloat16);
                uint64_t* rt_rec = rt_token_rec(rt_mark, rt_put, rt_flags, rt_mode, RT_WIDX(), lane_id, (token_idx - offset - sub_warp_id) / num_warps_per_group);
                if (rt_rec != nullptr)
                    ll_rt_stamp(rt_rec + 9);
""")
rep(LL, """                    // Flush all stores
                    tma_store_wait<0>();
                    __syncwarp();
                }

                // Issue RDMA
                // NOTES: for zero-copy mode, we assume the data is already in the send buffer
                if (dst_p2p_ptr == 0)
                    nvshmemi_ibgda_put_nbi_warp(dst_ptr, buf_ptr, num_send_bytes, dst_rank, local_expert_idx, lane_id, token_idx - offset);
""", """                    // Flush all stores
                    tma_store_wait<0>();
                    __syncwarp();
                }
                if (rt_rec != nullptr)
                    ll_rt_stamp(rt_rec + 8);

                // Issue RDMA
                // NOTES: for zero-copy mode, we assume the data is already in the send buffer
                if (dst_p2p_ptr == 0) {
                    if (rt_rec != nullptr and (rt_mode & 4))
                        ll_rt_stamp(rt_rec + 7);
                    nvshmemi_ibgda_put_nbi_warp(dst_ptr, buf_ptr, num_send_bytes, dst_rank, local_expert_idx, lane_id, token_idx - offset, rt_rec);
                } else if (rt_rec != nullptr) {
                    rt_rec[5] = ll_rt_meta(dst_rank == rank ? 3 : 2, dst_rank, local_expert_idx, token_idx - offset, 0);
                    rt_rec[6] = num_send_bytes;
                }
""")
rep(LL, """        asm volatile("bar.sync %0, %1;" ::"r"(warp_group_id + 1), "r"(num_warps_per_group * 32));
        if (sub_warp_id == 1 and lane_id == 0) {
            while (ld_acquire_global(atomic_clean_flag) == 0)
                ;
""", """        RT_MARK(RT_C_SEND_TOKENS_END);
        asm volatile("bar.sync %0, %1;" ::"r"(warp_group_id + 1), "r"(num_warps_per_group * 32));
        RT_MARK(RT_C_GROUP_SYNC_END);
        if (sub_warp_id == 1 and lane_id == 0) {
            RT_MARK(RT_C_FLAG_WAIT_START);
            while (ld_acquire_global(atomic_clean_flag) == 0)
                ;
            RT_MARK(RT_C_FLAG_WAIT_END);
""")
rep(LL, """                if (dst_p2p_ptr == 0) {
                    nvshmemi_ibgda_amo_nonfetch_add(reinterpret_cast<int*>(dst_ptr), 1, dst_rank, local_expert_idx);
                } else {
                    st_release_sys_global(reinterpret_cast<int*>(dst_p2p_ptr), 1);
                }
            }
            atomic_add_release_global(atomic_clean_flag, -1);
""", """                uint64_t* rt_ctl = rt_token_rec(rt_mark, rt_put, rt_flags, rt_mode, RT_WIDX(), lane_id, -1);
                if (dst_p2p_ptr == 0) {
                    nvshmemi_ibgda_amo_nonfetch_add(reinterpret_cast<int*>(dst_ptr), 1, dst_rank, local_expert_idx, false, rt_ctl);
                } else {
                    if (rt_ctl != nullptr) {
                        ll_rt_stamp(rt_ctl + 0);
                        rt_ctl[5] = ll_rt_meta(dst_rank == rank ? 6 : 5, dst_rank, local_expert_idx, 1, 0);
                    }
                    st_release_sys_global(reinterpret_cast<int*>(dst_p2p_ptr), 1);
                    if (rt_ctl != nullptr)
                        ll_rt_stamp(rt_ctl + 4);
                }
            }
            atomic_add_release_global(atomic_clean_flag, -1);
            RT_MARK(RT_C_FLAG_POST_END);
""")
rep(LL, """            mbarrier_inval(full_barriers[lane_id]);
            fence_barrier_init();
        }
        __syncwarp();
""", """            mbarrier_inval(full_barriers[lane_id]);
            fence_barrier_init();
        }
        __syncwarp();
        RT_MARK(RT_C_SEND_PHASE_END);
""")
rep(LL, """LOW_LATENCY_COMBINE_RECV:
    if ((phases & LEGACY_LOW_LATENCY_RECV_PHASE) == 0)
        return;
""", """LOW_LATENCY_COMBINE_RECV:
    if ((phases & LEGACY_LOW_LATENCY_RECV_PHASE) == 0) {
        RT_MARK(RT_C_END);
        RT_MARK_VALUE(RT_CLK_END, clock64());
        return;
    }
""")
rep(LL, """            const auto src_rank = responsible_expert_idx / num_local_experts;
            auto start_time = clock64();
""", """            const auto src_rank = responsible_expert_idx / num_local_experts;
            RT_MARK(RT_C_RECV_WAIT_START);
            auto start_time = clock64();
""")
rep(LL, """            // Mask rank if timeout
            if (wait_recv_cost > LEGACY_NUM_TIMEOUT_CYCLES) {
                printf("Warning: DeepEP timeout for combine receive""", """            RT_MARK(RT_C_RECV_WAIT_END);
            RT_MARK_VALUE(RT_META_RECV, (wait_recv_cost > 0xffffffffull ? 0xffffffffull : wait_recv_cost) << 32);
            // Mask rank if timeout
            if (wait_recv_cost > LEGACY_NUM_TIMEOUT_CYCLES) {
                printf("Warning: DeepEP timeout for combine receive""")
rep(LL, """    }
    cg::this_grid().sync();

    // Reassign warp groups
""", """    }
    RT_MARK(RT_C_PRE_GRID);
    cg::this_grid().sync();
    RT_MARK(RT_C_GRID_SYNC_END);

    // Reassign warp groups
""")
rep(LL, """        asm volatile("bar.sync %0, %1;" ::"r"(group_idx + 1), "r"((num_decode_warps + 1) * 32));
""", """        asm volatile("bar.sync %0, %1;" ::"r"(group_idx + 1), "r"((num_decode_warps + 1) * 32));
        RT_MARK(RT_C_RECV_GROUP_SYNC_END);
""")
rep(LL, """    }
}

void combine(void* combined_x,
""", """    }
    RT_MARK(RT_C_END);
    RT_MARK_VALUE(RT_CLK_END, clock64());
}

void combine(void* combined_x,
""")
rep(LL, """    SETUP_LAUNCH_CONFIG(num_sms, num_warps * 32, stream);
    SWITCH_HIDDEN(COMBINE_LAUNCH_CASE);
""", """    const auto& rt_cfg = rt_prepare(1, num_sms, num_warps * 32, num_warp_groups, num_warps_per_group, smem_size);
    SETUP_LAUNCH_CONFIG(num_sms, num_warps * 32, stream);
    SWITCH_HIDDEN(COMBINE_LAUNCH_CASE);
""")
resub(LL, r"(phases,[ \t]*\\\n[ \t]*)zero_copy\);", r"\1zero_copy, rt_cfg.mark, rt_cfg.put, rt_cfg.flags, rt_cfg.mode);")

rep(LL, """}  // namespace internode_ll

}  // namespace deep_ep::legacy""", """// [deepep_runtime] Device QP census: management indices of every RC entry visible from this PE.
// out[0..7]: num_rc_per_pe, num_devices_initialized, use_async_postsend, log2_cumem_granularity, npes;
// out[8 + (pe * num_qps + q) * 8 ..]: resv_head, ready_head, prod_idx, qpn, nwqes, dev_idx, cons_idx.
__launch_bounds__(32, 1) __global__ void rt_qp_snapshot_kernel(uint64_t* out, int num_pes, int num_qps) {
    if (threadIdx.x == 0) {
        auto state = ibgda_get_state();
        out[0] = state->num_rc_per_pe;
        out[1] = state->num_devices_initialized;
        out[2] = state->use_async_postsend ? 1 : 0;
        out[3] = state->log2_cumem_granularity;
        out[4] = nvshmemi_device_state_d.npes;
        const int qps_per_pe = state->num_rc_per_pe * state->num_devices_initialized;
        for (int pe = 0; pe < num_pes; ++pe) {
            for (int q = 0; q < num_qps and q < qps_per_pe; ++q) {
                auto qp = &state->globalmem.rcs[pe * qps_per_pe + q];
                auto rec = out + 8 + (pe * num_qps + q) * 8;
                rec[0] = qp->mvars.tx_wq.resv_head;
                rec[1] = qp->mvars.tx_wq.ready_head;
                rec[2] = qp->mvars.tx_wq.prod_idx;
                rec[3] = qp->qpn;
                rec[4] = qp->tx_wq.nwqes;
                rec[5] = qp->dev_idx;
                rec[6] = qp->mvars.tx_wq.cons_idx;
            }
        }
    }
}

void rt_qp_snapshot(uint64_t* out, int num_pes, int num_qps, cudaStream_t stream) {
    SETUP_LAUNCH_CONFIG(1, 32, stream);
    LAUNCH_KERNEL(&cfg, rt_qp_snapshot_kernel, out, num_pes, num_qps);
}

// [deepep_runtime] Timer probe: `n` consecutive stamps into out[8..] (resolution and stamp cost), then
// out[0..3] = clock64, globaltimer, clock64, globaltimer around a globaltimer busy spin of `spin_ns`.
__launch_bounds__(32, 1) __global__ void rt_timer_probe_kernel(uint64_t* out, int n, int64_t spin_ns) {
    if (threadIdx.x == 0) {
        for (int i = 0; i < n; ++i)
            ll_rt_stamp(out + 8 + i);
        out[0] = clock64();
        out[1] = ll_rt_now();
        const uint64_t t0 = out[1];
        while (static_cast<int64_t>(ll_rt_now() - t0) < spin_ns)
            ;
        out[2] = clock64();
        out[3] = ll_rt_now();
    }
}

void rt_timer_probe(uint64_t* out, int n, int64_t spin_ns, cudaStream_t stream) {
    SETUP_LAUNCH_CONFIG(1, 32, stream);
    LAUNCH_KERNEL(&cfg, rt_timer_probe_kernel, out, n, spin_ns);
}

}  // namespace internode_ll

}  // namespace deep_ep::legacy""")

# ------------------------------------------------------------------ api.cuh
API = "csrc/kernels/legacy/api.cuh"
rep(API, """namespace internode_ll {

void clean_low_latency_buffer(""", """namespace internode_ll {

// [deepep_runtime] instrumentation hooks
void rt_set_trace(int op, uint64_t* mark, uint64_t* put, const int* flags, int mode);
void rt_get_geom(int op, int64_t* out);
void rt_qp_snapshot(uint64_t* out, int num_pes, int num_qps, cudaStream_t stream);
void rt_timer_probe(uint64_t* out, int n, int64_t spin_ns, cudaStream_t stream);

void clean_low_latency_buffer(""")

# --------------------------------------------------------------- buffer.hpp
BUF = "csrc/legacy/buffer.hpp"
rep(BUF, "#include <torch/python.h>\n", "#include <torch/python.h>\n#include <pybind11/stl.h>\n")
rep(BUF, """    m.def("get_low_latency_rdma_size_hint", &get_low_latency_rdma_size_hint);
""", """    m.def("get_low_latency_rdma_size_hint", &get_low_latency_rdma_size_hint);

    // [deepep_runtime] instrumentation hooks
    m.def("rt_dims", []() {
        return std::vector<int64_t>{
            LEGACY_RT_MAX_SMS, LEGACY_RT_MAX_WARPS, LEGACY_RT_NUM_MARKS, LEGACY_RT_NUM_PUT_SLOTS, LEGACY_RT_NUM_PUT_FIELDS, LEGACY_RT_CTL_SLOT};
    });
    m.def("rt_set_trace", [](int op, int64_t mark, int64_t put, int64_t flags, int mode) {
        internode_ll::rt_set_trace(op, reinterpret_cast<uint64_t*>(mark), reinterpret_cast<uint64_t*>(put), reinterpret_cast<const int*>(flags), mode);
    });
    m.def("rt_get_geom", [](int op) {
        std::vector<int64_t> v(8);
        internode_ll::rt_get_geom(op, v.data());
        return v;
    });
    m.def("rt_qp_snapshot", [](int64_t out, int num_pes, int num_qps) {
        internode_ll::rt_qp_snapshot(reinterpret_cast<uint64_t*>(out), num_pes, num_qps, at::cuda::getCurrentCUDAStream());
    });
    m.def("rt_timer_probe", [](int64_t out, int n, int64_t spin_ns) {
        internode_ll::rt_timer_probe(reinterpret_cast<uint64_t*>(out), n, spin_ns, at::cuda::getCurrentCUDAStream());
    });
""")

for rel, t in texts.items():
    (root / rel).write_text(t)
    print(f"[instrument] wrote {rel}")
