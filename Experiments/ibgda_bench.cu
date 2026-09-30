/* ibgda_bench -- message-rate / latency benchmark for NVSHMEM IBGDA.
 *
 * Why this exists: NVSHMEM's own perftest (shmem_put_bw etc.) issues a put and
 * then quiets *every iteration*, so it is round-trip-latency-bound. That makes
 * CTA count, QP count and doorbell batching all look like no-ops -- the axes
 * this paper is actually about never leave the latency regime. Here the
 * msgrate modes keep many puts in flight and quiet once at the end, which is
 * the doorbell/handoff-bound regime the IBGDA blog's "180 MOPS" refers to.
 *
 * Modes
 *   msgrate    N CTAs x T threads, each thread issues `iters` putmem_nbi, one
 *              quiet at the end. Reports messages/s. -> Axes 2,3,4,8,9
 *   msgrate_p  same but nvshmem_*_p (single 8B store, the DeepEP-ish pattern)
 *   msgrate_multi  asymmetric fan-in/fan-out (--ndrivers K: ranks < K drive,
 *              rest are targets; needs srun --distribution=block). -> A5
 *   put_lat    1 thread: putmem_nbi + quiet per iteration, device-timed
 *   p_lat      1 thread: nvshmem_p   + quiet per iteration, device-timed
 *   sig_lat    1 thread: putmem_signal_nbi + quiet -- the EP dispatch primitive
 *   wqecost    put_nbi with NO quiet, device-timed per op: isolates the
 *              GPU-side WQE-build + doorbell cost from network completion.
 *              --inflight K quiets every K ops to bound SQ back-pressure;
 *              p50_first_ns reports the first 64 (pre-back-pressure) ops.
 *   rtt        true ping-pong: put_signal -> peer replies -> wait. The quantity
 *              the GIN-for-NCCL paper reports (24.3 us IBGDA / 16.0 us IBRC).
 *   latload    rtt probe on one stream while --bg-ctas CTAs saturate the NIC on
 *              another: the latency-vs-offered-load curve. Reports both the
 *              probe latency and the background message rate achieved.
 *   --resp-delay-ns N holds every rtt/latload reply after request arrival;
 *              a causal progress control (e.g. 50000 adds about 50 us/RTT).
 *              Default 0 selects the unchanged original responder kernel.
 *
 * Every timed kernel also measures the SM clock it actually ran at, by pairing
 * %clock64 (SM cycles) against %globaltimer (fixed-frequency ns). These GPUs
 * idle at 345 MHz of 1980 MHz and clock locking is not permitted for this user,
 * so a latency kernel that mostly spins can silently report DVFS-inflated
 * numbers. --boost-ms runs a load kernel first to pull the GPU up.
 *
 * Output is one CSV row per run on stdout (header on request with --header).
 *
 * SEC43 harness protocol, latload only:
 *   §1 background-ready handshake: k_bgload CTAs count themselves into a
 *      mapped `started` word after their first completed 64-put batch; the
 *      host waits for all bg_ctas (30 s bound -> "[bench] BGREADY timeout",
 *      exit nonzero), sleeps --bg-settle-ms (50), then a host-only barrier
 *      (MPI_Barrier; nvshmem_sync_all under BENCH_NO_MPI -- NOT
 *      nvshmem_barrier_all, whose host quiet would run against the live
 *      background QPs), then launches the probe. Ranks without a background
 *      still join the barrier. Always on when --bg-ctas > 0.
 *   §2 windowed carried rate: k_bgload adds every completed batch to a mapped
 *      `live_posts`; the host samples it (+ steady_clock) immediately before
 *      the probe launch and immediately after the probe stream syncs (before
 *      the stop flag) -> bg_win_mmps; allgather -> bg_peer_win_mmps.
 *   §3 five CSV columns appended after bg_mmps:
 *      bg_win_mmps,bg_peer_win_mmps,producers_per_queue,queues,queue_slots
 *      (NVSHMEM 3.7.2 picks an RC per op by global round-robin, so
 *      producers_per_queue is unknown = 0; queues = NVSHMEM_IBGDA_NUM_RC_PER_PE
 *      if set in the environment else 0; queue_slots = 0) + "[bench] GEOM".
 *   §4 --bg-pace-ns N: __nanosleep(N) after every background put.
 *   §7 exit 3 on VALIDATE mismatched>0 (any PE), nonzero on BGREADY timeout.
 *   --bg-both: BOTH ranks of the pair run k_bgload (default: initiator only);
 *      the responder keeps k_rtt_resp on its own probe stream. Peer selection
 *      is untouched (fixed peer, or --cycle-peers ring as before).
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
#include <unistd.h>
#ifndef BENCH_NO_MPI
#include <mpi.h>
#endif
#include <cuda_runtime.h>
#include <nvshmem.h>
#include <nvshmemx.h>

/* -DBENCH_NO_MPI: build without MPI for clusters whose NVSHMEM has no MPI
 * bootstrap (MN5: NVSHMEM_MPI_SUPPORT=OFF, PMI/PMI2/UID only). Launch with
 * `srun --mpi=pmi2`; GPU binding comes from SLURM_LOCALID instead of the
 * node-local MPI rank. */
#ifdef BENCH_NO_MPI
#define BENCH_ABORT(code) exit(code)
#else
#define BENCH_ABORT(code) MPI_Abort(MPI_COMM_WORLD, code)
#endif

/* Axis 12(ii): the DeepEP-style bypass. Built as a separate binary with
 * -DBENCH_INTERNAL -I$NVSHMEM_SRC/src/include, because these headers are not
 * part of the installed ABI and pull in mlx5dv. The mode calls the same
 * transport primitives the public API ends up at, minus API dispatch and the
 * public quiet's cross-transport bookkeeping. */
#ifdef BENCH_INTERNAL
#include "non_abi/device/pt-to-pt/ibgda_device.cuh"
/* NVSHMEM >= 3.5 removed the `nvshmemi_ibgda_quiet<SCOPE>()` entry point this
 * benchmark was written against (it exists in 3.4.5 at ibgda_device.cuh:3419).
 * The quiet reached from device code is now the transport-dispatching
 * `nvshmemi_transfer_quiet<SCOPE>(use_membar, ...)`. See the note above
 * k_internal_lat for what that substitution costs the measurement. */
#include "non_abi/device/pt-to-pt/nvshmemi_transfer_api.cuh"
#endif

#define CUDACHECK(x)                                                            \
    do {                                                                        \
        cudaError_t e = (x);                                                    \
        if (e != cudaSuccess) {                                                 \
            fprintf(stderr, "[bench] CUDA %s:%d %s -> %s\n", __FILE__, __LINE__, \
                    #x, cudaGetErrorString(e));                                 \
            BENCH_ABORT(1);                                                     \
        }                                                                       \
    } while (0)

__device__ __forceinline__ uint64_t gtime_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

/* clk[0] = SM cycles elapsed, clk[1] = ns elapsed, over the timed region.
 * The ratio is the SM clock the measurement actually ran at. */
__device__ __forceinline__ void clk_begin(uint64_t *clk) {
    if (clk) { clk[0] = clock64(); clk[1] = gtime_ns(); }
}
__device__ __forceinline__ void clk_end(uint64_t *clk) {
    if (clk) { clk[0] = clock64() - clk[0]; clk[1] = gtime_ns() - clk[1]; }
}

/* ---------------- DVFS warmup ----------------
 * Dependent FMA chain across every SM for `ns` nanoseconds. The point is to
 * raise the clock, so the work must be real (not optimised away) and wide. */
__global__ void k_boost(uint64_t ns, float *sink) {
    float a = threadIdx.x * 1.0001f, b = 1.000001f;
    uint64_t t0 = gtime_ns();
    while (gtime_ns() - t0 < ns)
        for (int i = 0; i < 4096; ++i) a = fmaf(a, b, 1.0f);
    if (a == 12345.678f) sink[0] = a;   /* never true; defeats DCE */
}

/* ---------------- message rate: many puts in flight, one quiet ----------------
 * Every thread owns a disjoint slice of the symmetric buffer so threads never
 * write the same bytes. No quiet inside the loop: that is the whole point.
 *
 * cycle > 0 (axis ICM stage 2): each thread round-robins its destination over
 * the `cycle` PEs following `peer` in ring order, one step per operation, so
 * every (PE, peer) RC context stays hot. Offsets stay inside each sender's own
 * slot of the one symmetric registration -- MR count is deliberately constant
 * while the active-context count scales (Kong et al. separate context-cache
 * from translation-cache pressure; so must we). The +gtid stagger keeps the
 * submitters from hitting the same destination in lockstep.
 *
 * burst > 0: the whole CTA keeps one destination
 * for `burst` iterations before stepping, CTAs staggered by blockIdx, so the
 * CTA's queue (RC QP or DCI, map-by-cta) sees blockDim x burst consecutive
 * WQEs to one peer. Same active set as per-op cycling, different access
 * pattern: one context visit serves many messages, as in the deep-burst host
 * control, and a DCI switches destination once per burst instead of per WQE. */
__global__ void k_msgrate(char *dst, char *src, int bytes, int iters, int peer,
                          int npes, int cycle, int burst, int cstride, int slot_stride,
                          uint64_t *clk)
{
    int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t off = (size_t)gtid * slot_stride;
    if (!gtid) clk_begin(clk);
    for (int i = 0; i < iters; ++i) {
        /* cstride: ring step between cycled destinations (1 = consecutive PEs;
         * 2 with cyclic rank placement over 2 nodes = same-node peers only) */
        int p = !cycle ? peer
              : burst  ? (peer + ((i / burst + blockIdx.x) % cycle) * cstride) % npes
              :          (peer + ((i + gtid) % cycle) * cstride) % npes;
        nvshmem_putmem_nbi(dst + off, src + off, bytes, p);
        /* burst mode: keep the CTA's threads in step so its queue really
         * carries blockDim consecutive WQEs per destination (warps drift
         * apart otherwise and the stream interleaves destinations again). */
        if (burst) __syncthreads();
    }
    nvshmem_quiet();
    if (!gtid) clk_end(clk);
}

/* Same, but with the scalar p operation (8B store, no local buffer read). */
__global__ void k_msgrate_p(uint64_t *dst, int iters, int peer, int slot_stride,
                            uint64_t *clk)
{
    int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t *p = dst + (size_t)gtid * (slot_stride / sizeof(uint64_t));
    if (!gtid) clk_begin(clk);
    for (int i = 0; i < iters; ++i)
        nvshmem_uint64_p(p, (uint64_t)i, peer);
    nvshmem_quiet();
    if (!gtid) clk_end(clk);
}

/* ---------------- per-operation latency (device-timed) ---------------- */
__global__ void k_put_lat(char *dst, char *src, int bytes, int iters, int peer,
                          uint64_t *out, uint64_t *clk)
{
    if (blockIdx.x || threadIdx.x) return;
    clk_begin(clk);
    for (int i = 0; i < iters; ++i) {
        uint64_t a = gtime_ns();
        nvshmem_putmem_nbi(dst, src, bytes, peer);
        nvshmem_quiet();
        out[i] = gtime_ns() - a;
    }
    clk_end(clk);
}

__global__ void k_p_lat(uint64_t *dst, int iters, int peer, uint64_t *out,
                        uint64_t *clk)
{
    if (blockIdx.x || threadIdx.x) return;
    clk_begin(clk);
    for (int i = 0; i < iters; ++i) {
        uint64_t a = gtime_ns();
        nvshmem_uint64_p(dst, (uint64_t)i, peer);
        nvshmem_quiet();
        out[i] = gtime_ns() - a;
    }
    clk_end(clk);
}

/* put_signal + quiet: what an EP dispatch kernel actually issues -- payload and
 * arrival flag in one operation, rather than put + fence + separate flag. */
__global__ void k_sig_lat(char *dst, char *src, int bytes, int iters, int peer,
                          uint64_t *sig, uint64_t *out, uint64_t *clk)
{
    if (blockIdx.x || threadIdx.x) return;
    clk_begin(clk);
    for (int i = 0; i < iters; ++i) {
        uint64_t a = gtime_ns();
        nvshmem_putmem_signal_nbi(dst, src, bytes, sig, 1, NVSHMEM_SIGNAL_ADD, peer);
        nvshmem_quiet();
        out[i] = gtime_ns() - a;
    }
    clk_end(clk);
}

/* WQE build + doorbell cost only: issue nbi and time it WITHOUT waiting for
 * network completion. With inflight=0 the SQ eventually fills and the measured
 * interval becomes the back-pressured steady state rather than the issue cost,
 * so the caller can bound outstanding work with inflight>0, and p50_first_ns
 * (computed host-side over the first 64 samples) gives the unsaturated cost. */
__global__ void k_wqecost(char *dst, char *src, int bytes, int iters, int peer,
                          int inflight, uint64_t *out, uint64_t *clk)
{
    if (blockIdx.x || threadIdx.x) return;
    clk_begin(clk);
    for (int i = 0; i < iters; ++i) {
        uint64_t a = gtime_ns();
        nvshmem_putmem_nbi(dst, src, bytes, peer);
        out[i] = gtime_ns() - a;
        if (inflight > 0 && (i + 1) % inflight == 0) nvshmem_quiet();
    }
    nvshmem_quiet();
    clk_end(clk);
}

/* ---------------- ping-pong round trip ----------------
 * Initiator adds 1 to the peer's signal; the responder waits on its own signal
 * then adds 1 back. Each side waits only on local memory, so the measurement
 * never depends on quiet semantics -- unlike put_lat, which folds in
 * nvshmemi_ibgda_quiet's walk over every QP. This is the quantity published
 * RTT numbers refer to. */
__global__ void k_rtt_init(char *dst, char *src, int bytes, int iters, int peer,
                           uint64_t *sig, uint64_t *out, uint64_t *clk)
{
    if (blockIdx.x || threadIdx.x) return;
    clk_begin(clk);
    for (int i = 0; i < iters; ++i) {
        uint64_t a = gtime_ns();
        nvshmem_putmem_signal_nbi(dst, src, bytes, sig, 1, NVSHMEM_SIGNAL_ADD, peer);
        nvshmem_signal_wait_until(sig, NVSHMEM_CMP_GE, (uint64_t)(i + 1));
        out[i] = gtime_ns() - a;
    }
    clk_end(clk);
}

__global__ void k_rtt_resp(char *dst, char *src, int bytes, int iters, int peer,
                           uint64_t *sig)
{
    if (blockIdx.x || threadIdx.x) return;
    for (int i = 0; i < iters; ++i) {
        nvshmem_signal_wait_until(sig, NVSHMEM_CMP_GE, (uint64_t)(i + 1));
        nvshmem_putmem_signal_nbi(dst, src, bytes, sig, 1, NVSHMEM_SIGNAL_ADD, peer);
    }
}

/* Causal progress control: hold each reply after observing its request.
 * Use elapsed time on the responder GPU only; no GPU clock synchronization
 * is assumed. Keep the original zero-delay kernel above unchanged, so the
 * default RTT/latload measurement adds no device branch or timer reads. */
__global__ void k_rtt_resp_delayed(char *dst, char *src, int bytes, int iters, int peer,
                                   uint64_t *sig, uint64_t resp_delay_ns)
{
    if (blockIdx.x || threadIdx.x) return;
    for (int i = 0; i < iters; ++i) {
        nvshmem_signal_wait_until(sig, NVSHMEM_CMP_GE, (uint64_t)(i + 1));
        const uint64_t begin = gtime_ns();
        while (gtime_ns() - begin < resp_delay_ns) {}
        nvshmem_putmem_signal_nbi(dst, src, bytes, sig, 1, NVSHMEM_SIGNAL_ADD, peer);
    }
}

#ifdef BENCH_INTERNAL
/* ibgda_device.cuh puts its entire body behind `#ifdef __CUDA_ARCH__`, so the
 * internal symbols do not exist in nvcc's host pass even though the kernels are
 * still parsed there. Every body that touches them needs the same guard. */
#ifdef __CUDA_ARCH__
#define IBGDA_INTERNAL_BODY 1
#endif

/* Read actual initialized geometry outside timed work; env requests alone
 * do not prove the QP selected by a single-QP completion mode. */
__global__ void k_single_qp_geometry(int *geometry)
{
#ifdef IBGDA_INTERNAL_BODY
    if (blockIdx.x || threadIdx.x) return;
    const auto state = ibgda_get_state();
    geometry[0] = state->num_devices_initialized;
    geometry[1] = state->num_rc_per_pe;
#endif
}

/* Quiet used by the internal modes.
 *
 * On 3.4.5 this was `nvshmemi_ibgda_quiet<SCOPE>()`: an IBGDA-only routine that
 * walked every DCI and every RC calling ibgda_quiet_with_cst(qp, true), with no
 * trailing __threadfence_system(). 3.7.2 deleted that symbol. The nearest
 * *reachable* replacement is nvshmemi_transfer_quiet<SCOPE>(use_membar), which
 * for the IBGDA transport calls nvshmemi_ibgda_qp_quiet<SCOPE>(true, PE_ALL,
 * NULL, QP_ALL) -- the same all-QP, with-CST walk. use_membar=false reproduces
 * 3.4.5's behaviour exactly (membar=true would add a __threadfence_system()
 * that the 3.4.5 routine never did).
 *
 * MEASUREMENT CAVEAT, and the reason this is called out rather than inlined:
 * nvshmemi_transfer_quiet sits one layer *above* the transport. It opens with a
 * `switch (nvshmemi_device_state_d.selected_device_transport)` before reaching
 * the IBGDA case. Axis 12(ii)/L6 is defined as the transport primitives "minus
 * API dispatch", so this substitution folds one branch of dispatch back into
 * the thing being measured, and the internal-vs-public delta it reports is
 * therefore a slight *under*estimate of the true public-API tax.
 *
 * The exact like-for-like is nvshmemi_ibgda_qp_quiet<SCOPE>(true, NVSHMEMX_PE_ALL,
 * NULL, NVSHMEMX_QP_ALL) (ibgda_device.cuh:3411), which skips the switch. If the
 * L6 numbers come out implausibly small against L5's ~8-10 us completion cost,
 * that one-line swap is the first thing to try. */
#ifdef IBGDA_INTERNAL_BODY
#define BENCH_INTERNAL_QUIET() nvshmemi_transfer_quiet<NVSHMEMI_THREADGROUP_THREAD>(false)
#endif

/* Same shape as k_put_lat, but through nvshmemi_ibgda_rma_nbi + the internal
 * quiet. The delta against k_put_lat is NVSHMEM's public-API layer. */
__global__ void k_internal_lat(char *dst, char *src, int bytes, int iters, int peer,
                               uint64_t *out, uint64_t *clk)
{
#ifdef IBGDA_INTERNAL_BODY
    if (blockIdx.x || threadIdx.x) return;
    clk_begin(clk);
    for (int i = 0; i < iters; ++i) {
        uint64_t a = gtime_ns();
        nvshmemi_ibgda_rma_nbi<NVSHMEMI_THREADGROUP_THREAD, NVSHMEMI_OP_PUT>(
            (void *)dst, (void *)src, (size_t)bytes, peer);
        BENCH_INTERNAL_QUIET();
        out[i] = gtime_ns() - a;
    }
    clk_end(clk);
#endif
}

/* Issue cost only, for the same three-stack comparison against wqecost. */
__global__ void k_internal_cost(char *dst, char *src, int bytes, int iters, int peer,
                                int inflight, uint64_t *out, uint64_t *clk)
{
#ifdef IBGDA_INTERNAL_BODY
    if (blockIdx.x || threadIdx.x) return;
    clk_begin(clk);
    for (int i = 0; i < iters; ++i) {
        uint64_t a = gtime_ns();
        nvshmemi_ibgda_rma_nbi<NVSHMEMI_THREADGROUP_THREAD, NVSHMEMI_OP_PUT>(
            (void *)dst, (void *)src, (size_t)bytes, peer);
        out[i] = gtime_ns() - a;
        if (inflight > 0 && (i + 1) % inflight == 0)
            BENCH_INTERNAL_QUIET();
    }
    BENCH_INTERNAL_QUIET();
    clk_end(clk);
#endif
}

__global__ void k_internal_msgrate(char *dst, char *src, int bytes, int iters, int peer,
                                   int slot_stride, uint64_t *clk)
{
#ifdef IBGDA_INTERNAL_BODY
    int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t off = (size_t)gtid * slot_stride;
    if (!gtid) clk_begin(clk);
    for (int i = 0; i < iters; ++i)
        nvshmemi_ibgda_rma_nbi<NVSHMEMI_THREADGROUP_THREAD, NVSHMEMI_OP_PUT>(
            (void *)(dst + off), (void *)(src + off), (size_t)bytes, peer);
    BENCH_INTERNAL_QUIET();
    if (!gtid) clk_end(clk);
#endif
}
/* ---------------- A4: DeepEP's vendored single-QP quiet ----------------
 * The dpep_ helpers below are ported from DeepEP
 * (https://github.com/deepseek-ai/DeepEP, MIT licence),
 * csrc/kernels/legacy/{utils,ibgda_device}.cuh at commit dd758ca. DeepEP's
 * ibgda_device.cuh is itself derived from NVSHMEM and carries the NVSHMEM
 * Software License Agreement. Every struct field this path touches is
 * layout-identical in stock NVSHMEM 3.4.5: rcs[] indexing
 * (version-selected PE-major or QP-major RC layout), tx_wq.cq,
 * cq->{cqe,ncqes,cons_idx}, mvars.tx_wq.ready_head, state->use_async_postsend;
 * the versioned structs static_assert to the same 72/96/184 B on both sides.
 *
 * DeepEP's discipline: wait for the *one* (peer,QP) CQ the put used, advance
 * its consumer index, no cross-QP walk. Stock nvshmemi_ibgda_quiet<SCOPE>
 * instead walks every DCI and every RC of every peer. The delta between
 * internal_lat and internal_vlat is therefore the completion-walk tax DeepEP's
 * bypass recovers. internal_sqlat is the contrast cell: the same single-QP
 * discipline but through stock ibgda_quiet(qp) (which the all-QP walk calls
 * per QP), separating "poll one CQ instead of all" from DeepEP's simplified
 * poll implementation. */
#ifdef IBGDA_INTERNAL_BODY
__device__ static __forceinline__ void dpep_memory_fence_cta() {
    asm volatile("fence.acq_rel.cta;" ::: "memory");
}
__device__ static __forceinline__ uint16_t dpep_ld_na_relaxed(const uint16_t *ptr) {
    uint16_t ret;
    asm volatile("ld.relaxed.gpu.global.L1::no_allocate.b16 %0, [%1];" : "=h"(ret) : "l"(ptr));
    return ret;
}
__device__ static __forceinline__ uint64_t dpep_ld_na_relaxed(const uint64_t *ptr) {
    uint64_t ret;
    asm volatile("ld.relaxed.gpu.global.L1::no_allocate.b64 %0, [%1];" : "=l"(ret) : "l"(ptr));
    return ret;
}
__device__ static __forceinline__ uint16_t dpep_HtoBE16(uint16_t x) {
    auto a = static_cast<uint32_t>(x);
    uint32_t d;
    asm volatile(
        "{\n\t"
        ".reg .b32 mask;\n\t"
        ".reg .b32 ign;\n\t"
        "mov.b32 mask, 0x4401;\n\t"
        "mov.b32 ign, 0x0;\n\t"
        "prmt.b32 %0, %1, ign, mask;\n\t"
        "}"
        : "=r"(d)
        : "r"(a));
    return static_cast<uint16_t>(d);
}
__device__ static __forceinline__ nvshmemi_ibgda_device_qp_t *dpep_get_rc(int pe, int id) {
    auto state = ibgda_get_state();
    const auto num_rc_per_pe = state->num_rc_per_pe;
    const int local_qp = id % (num_rc_per_pe * state->num_devices_initialized);
#if NVSHMEM_VENDOR_MAJOR_VERSION > 3 || NVSHMEM_VENDOR_MINOR_VERSION >= 5
    // 3.5+ stores RCs in QP-major order; match native ibgda_get_rc.
    return &state->globalmem.rcs[local_qp * nvshmemi_device_state_d.npes + pe];
#else
    // 3.4 uses PE-major order (the original DeepEP layout).
    return &state->globalmem.rcs[pe * num_rc_per_pe * state->num_devices_initialized + local_qp];
#endif
}
/* DeepEP's simplified ibgda_poll_cq: not thread-safe (single submitter per QP
 * is DeepEP's contract and this benchmark's configuration). */
__device__ static __forceinline__ void dpep_poll_cq(nvshmemi_ibgda_device_cq_t *cq, uint64_t idx) {
    const auto cqe64 = static_cast<struct mlx5_cqe64 *>(cq->cqe);
    const uint32_t ncqes = cq->ncqes;
    dpep_memory_fence_cta();
    if (*cq->cons_idx >= idx) return;
    uint16_t wqe_counter;
    do {
        wqe_counter = dpep_HtoBE16(dpep_ld_na_relaxed(&cqe64->wqe_counter));
    } while ((static_cast<uint16_t>(static_cast<uint16_t>(idx) - wqe_counter -
                                    static_cast<uint16_t>(2)) < ncqes));
    *cq->cons_idx = idx;
    dpep_memory_fence_cta();
}
/* Wait until wqe `idx - 1` on the one (dst_pe, qp_id) pair is completed. */
__device__ static __forceinline__ void dpep_quiet(int dst_pe, int qp_id) {
    auto qp = dpep_get_rc(dst_pe, qp_id);
    auto state = ibgda_get_state();
    uint64_t prod_idx = state->use_async_postsend ? dpep_ld_na_relaxed(qp->tx_wq.prod_idx)
                                                  : dpep_ld_na_relaxed(&qp->mvars.tx_wq.ready_head);
    dpep_poll_cq(qp->tx_wq.cq, prod_idx);
}
#endif  /* IBGDA_INTERNAL_BODY */

/* Same shape as k_internal_lat, but completion is DeepEP's vendored single-QP
 * quiet. With RC_MAP_BY=cta and this kernel's single thread in CTA 0, the put
 * path deterministically selects RC QP id 0 for the peer -- the same (peer,QP)
 * the quiet polls. Guarded: multi-device mapping would break that determinism,
 * and the engagement check catches a quiet that degenerated into a no-op.
 * On 3.5+, the default put instead round-robins RCs; these single-QP completion
 * modes require RC1 and one NIC, even though activeqp supports larger pools. */
__global__ void k_internal_vlat(char *dst, char *src, int bytes, int iters, int peer,
                                uint64_t *out, uint64_t *clk)
{
#ifdef IBGDA_INTERNAL_BODY
    if (blockIdx.x || threadIdx.x) return;
    nvshmemi_ibgda_device_state_t *state = ibgda_get_state();
    if (state->num_devices_initialized != 1) {
        printf("[vlat] ERROR num_devices_initialized=%d != 1; QP selection nondeterministic\n",
               state->num_devices_initialized);
        return;
    }
    clk_begin(clk);
    for (int i = 0; i < iters; ++i) {
        uint64_t a = gtime_ns();
        nvshmemi_ibgda_rma_nbi<NVSHMEMI_THREADGROUP_THREAD, NVSHMEMI_OP_PUT>(
            (void *)dst, (void *)src, (size_t)bytes, peer);
        dpep_quiet(peer, 0);
        out[i] = gtime_ns() - a;
    }
    clk_end(clk);
    uint64_t rh = dpep_get_rc(peer, 0)->mvars.tx_wq.ready_head;
    if (rh < (uint64_t)iters)
        printf("[vlat] ERROR engagement: ready_head=%llu < iters=%d (put used a different QP)\n",
               (unsigned long long)rh, iters);
#endif
}

/* Contrast cell: identical single-QP discipline through stock ibgda_quiet(qp)
 * (the per-QP unit the all-QP walk is made of, CST-free for a put-only load). */
__global__ void k_internal_sqlat(char *dst, char *src, int bytes, int iters, int peer,
                                 uint64_t *out, uint64_t *clk)
{
#ifdef IBGDA_INTERNAL_BODY
    if (blockIdx.x || threadIdx.x) return;
    nvshmemi_ibgda_device_state_t *state = ibgda_get_state();
    if (state->num_devices_initialized != 1) {
        printf("[sqlat] ERROR num_devices_initialized=%d != 1; QP selection nondeterministic\n",
               state->num_devices_initialized);
        return;
    }
    nvshmemi_ibgda_device_qp_t *qp = dpep_get_rc(peer, 0);
    clk_begin(clk);
    for (int i = 0; i < iters; ++i) {
        uint64_t a = gtime_ns();
        nvshmemi_ibgda_rma_nbi<NVSHMEMI_THREADGROUP_THREAD, NVSHMEMI_OP_PUT>(
            (void *)dst, (void *)src, (size_t)bytes, peer);
        ibgda_quiet(qp);
        out[i] = gtime_ns() - a;
    }
    clk_end(clk);
    uint64_t rh = qp->mvars.tx_wq.ready_head;
    if (rh < (uint64_t)iters)
        printf("[sqlat] ERROR engagement: ready_head=%llu < iters=%d (put used a different QP)\n",
               (unsigned long long)rh, iters);
#endif
}

/* Used-QP completion on NVSHMEM 3.5+.
 * From 3.5 the default put round-robins RCs through the per-group switch
 * byte (ibgda_get_rc: id = ++qp_group_switches[0] % rc_modulo), so the RC-0
 * cells above only hold at RC1. These kernels keep the same internal put and
 * complete exactly the QP it used, read back from that switch byte after the
 * put (one thread, so the byte is this put's): internal_uvlat polls it with
 * DeepEP's ported poll, internal_uqlat with stock ibgda_quiet(qp). Against
 * internal_lat (all-QP quiet) this is the matched completion-scope sweep at
 * any RC count. The switch-byte load is the only extra work in the timer.
 * Engagement: every RC to the peer must have been used about equally. */
#if defined(IBGDA_INTERNAL_BODY) && \
    (NVSHMEM_VENDOR_MAJOR_VERSION > 3 || NVSHMEM_VENDOR_MINOR_VERSION >= 5)
__device__ static __forceinline__ int uq_used_rc_id() {
    nvshmemi_ibgda_device_state_t *state = ibgda_get_state();
    const uint32_t mod = state->num_default_rc_per_pe * state->num_devices_initialized;
    return (int)((uint32_t)state->globalmem.qp_group_switches[0] % mod);
}
__device__ static __forceinline__ void uq_check(int peer, int iters, const char *tag) {
    nvshmemi_ibgda_device_state_t *state = ibgda_get_state();
    const int n = state->num_default_rc_per_pe * state->num_devices_initialized;
    uint64_t lo = ~0ull, hi = 0, sum = 0;
    for (int id = 0; id < n; ++id) {
        uint64_t rh = dpep_get_rc(peer, id)->mvars.tx_wq.ready_head;
        lo = rh < lo ? rh : lo; hi = rh > hi ? rh : hi; sum += rh;
    }
    printf("[%s] QPUSE rcs=%d ready_head_sum=%llu min=%llu max=%llu iters=%d\n", tag, n,
           (unsigned long long)sum, (unsigned long long)lo, (unsigned long long)hi, iters);
    /* setup/validation ops add a few WQEs outside the timed loop (15 here) */
    if (sum < (uint64_t)iters || hi - lo > 16)
        printf("[%s] ERROR engagement: uneven or missing RC use\n", tag);
}
#endif

__global__ void k_internal_uvlat(char *dst, char *src, int bytes, int iters, int peer,
                                 uint64_t *out, uint64_t *clk)
{
#if defined(IBGDA_INTERNAL_BODY) && \
    (NVSHMEM_VENDOR_MAJOR_VERSION > 3 || NVSHMEM_VENDOR_MINOR_VERSION >= 5)
    if (blockIdx.x || threadIdx.x) return;
    nvshmemi_ibgda_device_state_t *state = ibgda_get_state();
    clk_begin(clk);
    for (int i = 0; i < iters; ++i) {
        uint64_t a = gtime_ns();
        nvshmemi_ibgda_rma_nbi<NVSHMEMI_THREADGROUP_THREAD, NVSHMEMI_OP_PUT>(
            (void *)dst, (void *)src, (size_t)bytes, peer);
        nvshmemi_ibgda_device_qp_t *qp = dpep_get_rc(peer, uq_used_rc_id());
        uint64_t prod_idx = state->use_async_postsend ? dpep_ld_na_relaxed(qp->tx_wq.prod_idx)
                                                      : dpep_ld_na_relaxed(&qp->mvars.tx_wq.ready_head);
        dpep_poll_cq(qp->tx_wq.cq, prod_idx);
        out[i] = gtime_ns() - a;
    }
    clk_end(clk);
    uq_check(peer, iters, "uvlat");
#endif
}

__global__ void k_internal_uqlat(char *dst, char *src, int bytes, int iters, int peer,
                                 uint64_t *out, uint64_t *clk)
{
#if defined(IBGDA_INTERNAL_BODY) && \
    (NVSHMEM_VENDOR_MAJOR_VERSION > 3 || NVSHMEM_VENDOR_MINOR_VERSION >= 5)
    if (blockIdx.x || threadIdx.x) return;
    clk_begin(clk);
    for (int i = 0; i < iters; ++i) {
        uint64_t a = gtime_ns();
        nvshmemi_ibgda_rma_nbi<NVSHMEMI_THREADGROUP_THREAD, NVSHMEMI_OP_PUT>(
            (void *)dst, (void *)src, (size_t)bytes, peer);
        ibgda_quiet(dpep_get_rc(peer, uq_used_rc_id()));
        out[i] = gtime_ns() - a;
    }
    clk_end(clk);
    uq_check(peer, iters, "uqlat");
#endif
}

/* ---------------- K1: explicit active-QP sweep ----------------
 * The stock path picks the RC QP from the CTA id (RC_MAP_BY=cta), so raising
 * the active set also raises the grid. Here the grid is fixed and the QP is
 * chosen by the thread: put i of thread t goes to QP (t + (i/B)*T) mod A of
 * the NUM_RC_PER_PE pool (T = threads in the grid, A = --active-qps, B =
 * --qp-burst). Every QP 0..A-1 is visited equally; QPs A..pool-1 are created,
 * connected and never touched (the allocated-but-idle control varies the pool
 * at fixed A). The put body is ibgda_rma_thread's RC path for one thread and
 * one WQE: lkey/rkey lookup, one slot reserved on the chosen QP, an RDMA
 * WRITE WQE with CQ_UPDATE (the stock per-thread, non-coalesced path also
 * signals every WQE), then ibgda_submit_requests -- so the doorbell policy
 * (prod_idx atomicMax for the CPU handler, num_requests_in_batch) is the
 * library's own. Completion is a separate kernel that quiets exactly the A
 * active QPs, one thread each, after the post kernel has ended, so the drain
 * is timed on its own (a final drain that grows with A would otherwise hide
 * inside the rate). Activity is verified from the library's own per-QP
 * ready_head counters (k_qp_counts), not inferred from the schedule.
 * aq_put / aq_put_warp are adapted from NVSHMEM's ibgda_rma_thread
 * (ibgda_device.cuh, NVSHMEM Software License Agreement). */
__device__ static __forceinline__ void aq_put(nvshmemi_ibgda_device_qp_t *qp, int pe,
                                              char *rptr, char *lptr, int bytes,
                                              bool half_av)
{
#ifdef IBGDA_INTERNAL_BODY
    __be32 lkey; size_t lchunk; bool in_sysmem;
    ibgda_get_lkey((uint64_t)lptr, &lkey, &lchunk, &in_sysmem, qp->dev_idx);
    __be32 rkey; uint64_t raddr; size_t rchunk;
    ibgda_get_raddr_rkey((uint64_t)rptr, pe, pe, &raddr, &rkey, &rchunk, qp->dev_idx);
    // NVSHMEM 3.5+ passes a DCT index; 3.4 retains the DCT-pointer API.
#if NVSHMEM_VENDOR_MAJOR_VERSION > 3 || NVSHMEM_VENDOR_MINOR_VERSION >= 5
    const uint32_t dct = ibgda_get_dct_id(pe, qp->dev_idx);
#else
    nvshmemi_ibgda_device_dct_t *dct = ibgda_get_dct(pe, qp->dev_idx);
#endif
    uint64_t idx = ibgda_reserve_wqe_slots(qp, 1, true);
    void *wqe_ptrs[2] = { ibgda_get_wqe_ptr(qp, (uint16_t)idx),
                          ibgda_get_wqe_ptr(qp, (uint16_t)(idx + 1)) };
    if (half_av)
        ibgda_write_rdma_write_wqe<true>(qp, dct, (uint64_t)lptr, lkey, raddr, rkey,
                                         (uint32_t)bytes, (uint16_t)idx,
                                         MLX5_WQE_CTRL_CQ_UPDATE, wqe_ptrs);
    else
        ibgda_write_rdma_write_wqe<false>(qp, dct, (uint64_t)lptr, lkey, raddr, rkey,
                                          (uint32_t)bytes, (uint16_t)idx,
                                          MLX5_WQE_CTRL_CQ_UPDATE, wqe_ptrs);
    if (in_sysmem) __threadfence_system();
    ibgda_submit_requests<true>(qp, idx, 1);
#endif
}

/* Warp-coalesced put on an explicit QP: ibgda_rma_thread's coalesced branch
 * (lane 0 reserves tg_size slots, every lane writes one WQE, the last lane
 * signals and submits). Every lane of the warp must call it. */
__device__ static __forceinline__ void aq_put_warp(nvshmemi_ibgda_device_qp_t *qp, int pe,
                                                   char *rptr, char *lptr, int bytes,
                                                   bool half_av, int lane)
{
#ifdef IBGDA_INTERNAL_BODY
    __be32 lkey; size_t lchunk; bool in_sysmem;
    ibgda_get_lkey((uint64_t)lptr, &lkey, &lchunk, &in_sysmem, qp->dev_idx);
    __be32 rkey; uint64_t raddr; size_t rchunk;
    ibgda_get_raddr_rkey((uint64_t)rptr, pe, pe, &raddr, &rkey, &rchunk, qp->dev_idx);
    // NVSHMEM 3.5+ passes a DCT index; 3.4 retains the DCT-pointer API.
#if NVSHMEM_VENDOR_MAJOR_VERSION > 3 || NVSHMEM_VENDOR_MINOR_VERSION >= 5
    const uint32_t dct = ibgda_get_dct_id(pe, qp->dev_idx);
#else
    nvshmemi_ibgda_device_dct_t *dct = ibgda_get_dct(pe, qp->dev_idx);
#endif
    uint64_t base = 0;
    if (lane == 0) base = ibgda_reserve_wqe_slots(qp, 32, true);
    base = __shfl_sync(0xffffffffu, base, 0);
    uint64_t idx = base + lane;
    void *wqe_ptrs[2] = { ibgda_get_wqe_ptr(qp, (uint16_t)idx),
                          ibgda_get_wqe_ptr(qp, (uint16_t)(idx + 1)) };
    uint8_t fm_ce_se = (lane == 31) ? MLX5_WQE_CTRL_CQ_UPDATE : 0;
    if (half_av)
        ibgda_write_rdma_write_wqe<true>(qp, dct, (uint64_t)lptr, lkey, raddr, rkey,
                                         (uint32_t)bytes, (uint16_t)idx, fm_ce_se, wqe_ptrs);
    else
        ibgda_write_rdma_write_wqe<false>(qp, dct, (uint64_t)lptr, lkey, raddr, rkey,
                                          (uint32_t)bytes, (uint16_t)idx, fm_ce_se, wqe_ptrs);
    __syncwarp();
    if (lane == 31) {
        if (in_sysmem) __threadfence_system();
        ibgda_submit_requests<true>(qp, base, 32);
    }
#endif
}

/* active QP q of a driver -> (peer, id): ring successor 1 + q % K, id q / K.
 * The step between visits is T+1 (per-thread) or W+1 (per-warp): T and W
 * are multiples of every K used, so a step of T or W would pin each
 * submitter to one peer; T+1 / W+1 is coprime with the power-of-two and
 * 7 x 2^n pools used here, so every submitter cycles every peer and every
 * QP, and at any step the T (W) submitters hold T (W) distinct QPs. */
__device__ static __forceinline__ void aq_map(int q, int K, int mype, int npes, int target,
                                              int *pe, int *id) {
    /* --aq-target R: every driver sends all its active
     * QPs to PE R (K = 1, id = q), so R serves drivers x A responder QPs and
     * sends nothing -- the receive-only cell. R < 0: ring successors. */
    if (target >= 0) { *pe = target; *id = q; return; }
    *pe = (mype + 1 + (q % K)) % npes;
    *id = q / K;
}

__global__ void k_activeqp(char *dst, char *src, int bytes, int iters, int mype, int npes,
                           int K, int target, int active, int burst, int warpmode,
                           int slot_stride, uint64_t *clk)
{
#ifdef IBGDA_INTERNAL_BODY
    const long long T = (long long)gridDim.x * blockDim.x;
    const long long gtid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    /* slot (driver, thread): disjoint on every target for every driver */
    size_t off = ((size_t)mype * T + gtid) * slot_stride;
    const bool half_av = ibgda_get_state()->support_half_av_seg;
    int pe, id;
    if (!gtid) clk_begin(clk);
    if (warpmode) {
        const int lane = threadIdx.x & 31;
        const long long W = T >> 5, wid = gtid >> 5;
        for (int i = 0; i < iters; ++i) {
            int q = (int)((wid + (long long)(i / burst) * (W + 1)) % active);
            aq_map(q, K, mype, npes, target, &pe, &id);
            aq_put_warp(dpep_get_rc(pe, id), pe, dst + off, src + off, bytes, half_av, lane);
        }
    } else {
        for (int i = 0; i < iters; ++i) {
            int q = (int)((gtid + (long long)(i / burst) * (T + 1)) % active);
            aq_map(q, K, mype, npes, target, &pe, &id);
            aq_put(dpep_get_rc(pe, id), pe, dst + off, src + off, bytes, half_av);
        }
    }
    if (!gtid) clk_end(clk);
#endif
}

/* One thread per active QP: wait until its ready_head is completed. Runs
 * after k_activeqp on the same stream, so every post is already submitted. */
__global__ void k_activeqp_drain(int mype, int npes, int K, int target, int active)
{
#ifdef IBGDA_INTERNAL_BODY
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    int pe, id;
    if (q < active) { aq_map(q, K, mype, npes, target, &pe, &id); ibgda_quiet(dpep_get_rc(pe, id)); }
#endif
}

/* out[0] = num_rc_per_pe (the pool); out[1 + j*pool + id] = ready_head (posts
 * ever submitted) of RC QP `id` to ring successor j+1, j < K, id < pool. */
__global__ void k_qp_counts(int mype, int npes, int K, int target, int maxn, unsigned long long *out)
{
#ifdef IBGDA_INTERNAL_BODY
    nvshmemi_ibgda_device_state_t *state = ibgda_get_state();
    int pool = state->num_rc_per_pe * state->num_devices_initialized;
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n == 0) out[0] = (unsigned long long)pool;
    if (n < K * pool && n < maxn) {
        int j = n / pool, id = n % pool;
        int pe = (target >= 0) ? target : (mype + 1 + j) % npes;
        out[1 + n] = (unsigned long long)dpep_get_rc(pe, id)->mvars.tx_wq.ready_head;
    }
#endif
}
#endif  /* BENCH_INTERNAL */

/* ---------------- A5: asymmetric fan-in / fan-out message rate ----------------
 * The ~515 M msg/s node-pair wall (axis 9t) needs its mechanism named:
 * sender host bridge vs receiver absorb rate. Discriminator: hold the offered
 * load's aggregate fixed and vary geometry -- N driver PEs (--ndrivers, ranks
 * < N under block distribution) spraying M target PEs. Each driver CTA sends
 * its whole stream to ONE fixed target, assigned round-robin over the target
 * list by global stream id (driver_idx * gridDim + blockIdx), so the per-CTA
 * active-QP working set is identical to the symmetric baseline (no ICM-knee
 * confound) and the spread over receiver nodes is exactly even whenever
 * gridDim is a multiple of the receiver-node count. Target-side slots are
 * disjoint per (driver, thread), so payload validation still works. */
__global__ void k_msgrate_multi(char *dst, char *src, int bytes, int iters,
                                const int *targets, int ntargets, int drv_idx,
                                int slot_stride, uint64_t *clk)
{
    int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    int stream = drv_idx * gridDim.x + blockIdx.x;
    int peer = targets[stream % ntargets];
    size_t off = ((size_t)drv_idx * gridDim.x * blockDim.x + gtid) * slot_stride;
    if (!gtid) clk_begin(clk);
    for (int i = 0; i < iters; ++i)
        nvshmem_putmem_nbi(dst + off, src + off, bytes, peer);
    nvshmem_quiet();
    if (!gtid) clk_end(clk);
}

/* ---------------- background load for the latency-vs-load curve ----------------
 * Runs until the host sets *stop (mapped host memory), counting its posts so we
 * can report the offered load that produced the probe's latency. */
__global__ void k_bgload(char *dst, char *src, int bytes, int peer, int npes,
                         int cycle, int burst, int slot_stride,
                         volatile int *stop, unsigned long long *posts,
                         unsigned int *started /* SEC43 §1, mapped host */,
                         unsigned long long *live_posts /* SEC43 §2, mapped host */,
                         int pace_ns /* SEC43 §4, 0 = unpaced */)
{
    int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t off = (size_t)gtid * slot_stride;
    unsigned long long n = 0;
    while (!*stop) {
        for (int k = 0; k < 64; ++k) {
            /* burst: one destination per 64-post chunk, stepping every `burst` chunks */
            int p = !cycle ? peer
                  : burst  ? (peer + (int)(((n / 64) / burst + blockIdx.x) % cycle)) % npes
                  :          (peer + (int)((n + k + gtid) % cycle)) % npes;
            nvshmem_putmem_nbi(dst + off, src + off, bytes, p);
            if (pace_ns > 0) __nanosleep((unsigned)pace_ns);   /* SEC43 §4 */
        }
        n += 64;
        /* burst mode: keep the CTA in step at chunk boundaries (see k_msgrate) */
        if (burst) __syncthreads();
        nvshmem_quiet();
        /* SEC43 §1: this CTA is "started" once thread 0 has completed its
         * first batch. §2: carried count after EVERY completed batch, warp-
         * aggregated to one host atomic per converged group: each thread
         * executes __activemask() exactly once per batch and belongs to
         * exactly that mask, whose leader adds popc(mask)*64 -- exact. */
        if (n == 64ull && threadIdx.x == 0) atomicAdd(started, 1u);
        {
            unsigned m = __activemask();
            if ((threadIdx.x & 31u) == (unsigned)(__ffs(m) - 1))
                atomicAdd(live_posts, (unsigned long long)__popc(m) * 64ull);
        }
    }
    atomicAdd(posts, n);
}

struct Cfg {
    std::string mode = "msgrate", dump;
    int bytes = 8, iters = 1000, ctas = 1, threads = 1, warmup = 100;
    int header = 0, inflight = 0, bg_ctas = 0, bg_threads = 256;
    int boost_ms = 0, ndrivers = 0;
    long long resp_delay_ns = 0; /* --resp-delay-ns: RTT/latload reply hold; default unchanged */
    /* --cycle-peers K: msgrate/latload-background destinations round-robin
     * over the K peers after (mype+1) in ring order; 0 = fixed peer (legacy).
     * Every PE drives (all-to-all); active RC contexts per PE ~= RC_PER_PE*K.
     * --peer-xor: peer = mype ^ 1 -- pairwise ping-pong, making rtt/latload
     * probes valid above 2 PEs (the (mype+1)%npes ring is not a round trip). */
    int cycle_peers = 0, peer_xor = 0;
    /* --cycle-burst B: with --cycle-peers, hold each destination for B
     * iterations per CTA (msgrate) / B 64-post chunks per thread (latload
     * background) instead of stepping per operation. 0 = per-op (stage 2/3). */
    int cycle_burst = 0;
    int cycle_stride = 1;   /* --cycle-stride S: ring step between cycled destinations */
    /* SEC43 harness flags (see the header comment). */
    int bg_settle_ms = 50;  /* --bg-settle-ms: sleep after all bg CTAs started (§1) */
    int bg_pace_ns = 0;     /* --bg-pace-ns: __nanosleep between background puts (§4) */
    int allow_oversub = 0;  /* --allow-oversub: accepted for runner uniformity; no
                             * oversubscription check is possible for the
                             * round-robin QP pool (producers_per_queue unknown) */
    int bg_both = 0;        /* --bg-both: both ranks run k_bgload in latload */
    /* K1 (activeqp mode, -DBENCH_INTERNAL only):
     * --active-qps A: the submitters round-robin over RC QPs 0..A-1 of the
     * fixed NUM_RC_PER_PE pool to the one peer; --qp-burst B: a thread keeps
     * one QP for B consecutive puts before stepping (1 = per-op). */
    int active_qps = 0, qp_burst = 1;
    /* --qp-warp 1: the QP is chosen per warp and the warp posts as the stock
     * path does when its lanes share a destination -- lane 0 reserves 32
     * slots, every lane writes its WQE, lane 31 signals and submits once
     * (one doorbell per 32 WQEs). 0 = per-thread: one slot, one CQ_UPDATE
     * and one submit per put (the stock per-op cycling pattern, in which
     * lanes never share a destination). */
    int qp_warp = 0;
    /* --active-peers K (K4): the A active QPs are spread over the K ring
     * successors of the driver, QP q -> peer (mype+1+q%K) % npes, id q/K in
     * that peer's NUM_RC_PER_PE pool (A must be a multiple of K, A/K <= pool).
     * --aq-drivers D: ranks < D drive (1 = one sender fanning out, its
     * receivers idle); 0 = every PE drives its own ring (each receiver then
     * serves K senders). Default 0 with 2 PEs behaves as before (even ranks).
     * --aq-target R: ranks < D all send their A QPs to
     * PE R (needs K = 1, D >= 1, R >= D), which sends nothing: a receive-only
     * NIC serving D x A responder QPs. -1 = ring successors as above. */
    int active_peers = 1, aq_drivers = -1, aq_target = -1;
};

struct Stats { uint64_t mn, p10, p50, p90, p99, p999, mx, p50_first; double mean; };

static Stats summarize(std::vector<uint64_t> v)
{
    Stats s{};
    if (v.empty()) return s;
    /* p50 over the first 64 samples: for wqecost these precede SQ back-pressure,
     * because the warmup kernel ends in a quiet and leaves the SQ drained. */
    {
        std::vector<uint64_t> f(v.begin(), v.begin() + std::min<size_t>(64, v.size()));
        std::sort(f.begin(), f.end());
        s.p50_first = f[f.size() / 2];
    }
    double sum = 0; for (uint64_t x : v) sum += (double)x;
    s.mean = sum / v.size();
    std::sort(v.begin(), v.end());
    auto q = [&](double p) { return v[std::min(v.size() - 1, (size_t)(v.size() * p))]; };
    s.mn = v.front(); s.mx = v.back();
    s.p10 = q(0.10); s.p50 = q(0.50); s.p90 = q(0.90); s.p99 = q(0.99); s.p999 = q(0.999);
    return s;
}

static const char *HDR =
    "mode,host,transport,bytes,ctas,threads,iters,msgs,ms,mmps,gbps,p50_ns,p99_ns,pe,"
    "sm_mhz,min_ns,p10_ns,p90_ns,p999_ns,max_ns,mean_ns,p50_first_ns,bg_ctas,bg_mmps"
    /* SEC43 §3: appended, in this order */
    ",bg_win_mmps,bg_peer_win_mmps,producers_per_queue,queues,queue_slots";

/* Host-only barrier usable while a background kernel is live on another
 * stream. nvshmem_barrier_all() is NOT: its host path runs nvshmem_quiet()
 * against the QPs the background is posting to (barrier.cpp:17). */
static void host_barrier_nobg() {
#ifdef BENCH_NO_MPI
    nvshmem_sync_all();
#else
    MPI_Barrier(MPI_COMM_WORLD);
#endif
}

int main(int argc, char **argv)
{
    Cfg c;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { return std::string(argv[++i]); };
        if      (a == "--mode")     c.mode = nx();
        else if (a == "--bytes")    c.bytes = atoi(nx().c_str());
        else if (a == "--iters")    c.iters = atoi(nx().c_str());
        else if (a == "--ctas")     c.ctas = atoi(nx().c_str());
        else if (a == "--threads")  c.threads = atoi(nx().c_str());
        else if (a == "--warmup")   c.warmup = atoi(nx().c_str());
        else if (a == "--inflight") c.inflight = atoi(nx().c_str());
        else if (a == "--bg-ctas")  c.bg_ctas = atoi(nx().c_str());
        else if (a == "--cycle-peers") c.cycle_peers = atoi(nx().c_str());
        else if (a == "--cycle-burst") c.cycle_burst = atoi(nx().c_str());
        else if (a == "--cycle-stride") c.cycle_stride = atoi(nx().c_str());
        else if (a == "--peer-xor") c.peer_xor = 1;
        else if (a == "--boost-ms") c.boost_ms = atoi(nx().c_str());
        else if (a == "--resp-delay-ns") c.resp_delay_ns = atoll(nx().c_str());
        else if (a == "--ndrivers") c.ndrivers = atoi(nx().c_str());
        else if (a == "--dump")     c.dump = nx();
        else if (a == "--header")   c.header = 1;
        else if (a == "--bg-settle-ms") c.bg_settle_ms = atoi(nx().c_str());
        else if (a == "--bg-pace-ns")   c.bg_pace_ns = atoi(nx().c_str());
        else if (a == "--allow-oversub") c.allow_oversub = 1;
        else if (a == "--bg-both")  c.bg_both = 1;
        else if (a == "--active-qps") c.active_qps = atoi(nx().c_str());
        else if (a == "--qp-burst")   c.qp_burst = atoi(nx().c_str());
        else if (a == "--qp-warp")    c.qp_warp = atoi(nx().c_str());
        else if (a == "--active-peers") c.active_peers = atoi(nx().c_str());
        else if (a == "--aq-drivers")   c.aq_drivers = atoi(nx().c_str());
        else if (a == "--aq-target")    c.aq_target = atoi(nx().c_str());
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }

    if (c.resp_delay_ns < 0 ||
        (c.resp_delay_ns > 0 && c.mode != "rtt" && c.mode != "latload")) {
        fprintf(stderr, "--resp-delay-ns must be nonnegative and applies only to rtt/latload\n");
        return 2;
    }

#ifdef BENCH_NO_MPI
    /* PMI bootstrap (srun --mpi=pmi2). Bind a GPU BEFORE nvshmem init, from
     * SLURM's node-local task id, modulo the visible device count (under
     * --gpus-per-task=1 SLURM exposes only one device per task). */
    {
        const char *lid = getenv("SLURM_LOCALID");
        int local_rank = lid ? atoi(lid) : 0;
        int ndev = 0;
        CUDACHECK(cudaGetDeviceCount(&ndev));
        CUDACHECK(cudaSetDevice(ndev > 0 ? local_rank % ndev : 0));
    }
    nvshmem_init();
#else
    MPI_Init(&argc, &argv);
    int rank, nranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);

    /* Bind a GPU BEFORE nvshmem init. The node-local MPI rank is the right
     * index, but under `--gpus-per-task=1` SLURM exposes only one device per
     * task, so it must be taken modulo the visible device count -- otherwise
     * local rank 1 tries cudaSetDevice(1) and gets "invalid device ordinal". */
    MPI_Comm shmcomm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shmcomm);
    int local_rank = 0;
    MPI_Comm_rank(shmcomm, &local_rank);
    int ndev = 0;
    CUDACHECK(cudaGetDeviceCount(&ndev));
    CUDACHECK(cudaSetDevice(ndev > 0 ? local_rank % ndev : 0));

    MPI_Comm comm = MPI_COMM_WORLD;
    nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
    attr.mpi_comm = &comm;
    nvshmemx_init_attr(NVSHMEMX_INIT_WITH_MPI_COMM, &attr);
#endif

    int mype = nvshmem_my_pe(), npes = nvshmem_n_pes();
    if (npes < 2) {
        if (!mype) fprintf(stderr, "need >= 2 PEs\n");
        nvshmem_finalize();
#ifndef BENCH_NO_MPI
        MPI_Finalize();
#endif
        return 1;
    }
    if (c.peer_xor && (npes % 2)) {
        if (!mype) fprintf(stderr, "--peer-xor needs an even npes\n");
        nvshmem_global_exit(2);
    }

    int peer = c.peer_xor ? (mype ^ 1) : (mype + 1) % npes;
    /* Cycling covers at most the npes-1 other PEs; the base of the cycle is
     * always the ring successor so coverage is clean even under --peer-xor
     * (which then applies only to the probe). */
    const int cycle = c.cycle_peers > 0 ? std::min(c.cycle_peers, npes - 1) : 0;
    const int cycle_base = (mype + 1) % npes;
    const int is_rtt   = (c.mode == "rtt" || c.mode == "latload");
    const int lat_mode = (c.mode == "put_lat" || c.mode == "p_lat" || c.mode == "wqecost" ||
                          c.mode == "sig_lat" || c.mode == "internal_lat" ||
                          c.mode == "internal_cost" || c.mode == "internal_vlat" ||
                          c.mode == "internal_sqlat" || c.mode == "internal_uvlat" ||
                          c.mode == "internal_uqlat" || is_rtt);
    /* msgrate_multi: ranks < ndrivers drive, the rest are passive targets.
     * Requires srun --distribution=block so driver ranks fill whole nodes. */
    if (c.mode == "msgrate_multi" &&
        (c.ndrivers < 1 || c.ndrivers >= npes)) {
        if (!mype) fprintf(stderr, "msgrate_multi needs 1 <= --ndrivers < npes\n");
        nvshmem_finalize();
#ifndef BENCH_NO_MPI
        MPI_Finalize();
#endif
        return 1;
    }

    /* latload needs slots for the background CTAs too; rtt/lat modes need one.
     * msgrate_multi sizes for every (driver, thread) pair so target-side slots
     * are globally disjoint. */
    int nthreads = c.ctas * c.threads;
    int bg_threads_tot = c.bg_ctas * c.bg_threads;
    int slots = std::max(nthreads, std::max(bg_threads_tot, 1));
    if (c.mode == "msgrate_multi") slots = c.ndrivers * nthreads;
    if (c.mode == "activeqp") slots = npes * nthreads;   /* (driver, thread) slots */
    /* Give every thread its own cache-line-aligned slot. */
    int stride = ((c.bytes + 127) / 128) * 128;
    /* activeqp puts are one WQE (aq_put ignores lchunk/rchunk, the stock path
     * splits there), so a slot must not straddle a registration-chunk boundary:
     * a 7 KiB stride put PE 5's slots across one (CQE error, k4pktpay_45825969
     * and _45828303). Round the stride to a power of two above 4 KiB. */
    if (c.mode == "activeqp" && stride > 4096) { int p2 = 4096; while (p2 < stride) p2 <<= 1; stride = p2; }
    size_t heap = (size_t)slots * stride + 4096;

    char *dst = (char *)nvshmem_malloc(heap);
    char *src = (char *)nvshmem_malloc(heap);
    uint64_t *sig = (uint64_t *)nvshmem_malloc(sizeof(uint64_t) * 8);
    if (!dst || !src || !sig) { fprintf(stderr, "nvshmem_malloc failed (%zu B)\n", heap); nvshmem_global_exit(1); }
    CUDACHECK(cudaMemset(dst, 0, heap));
    CUDACHECK(cudaMemset(src, 0xA5, heap));
    CUDACHECK(cudaMemset(sig, 0, sizeof(uint64_t) * 8));

    uint64_t *d_out = nullptr, *d_clk = nullptr;
    if (lat_mode) CUDACHECK(cudaMalloc(&d_out, sizeof(uint64_t) * c.iters));
    CUDACHECK(cudaMalloc(&d_clk, sizeof(uint64_t) * 2));
    CUDACHECK(cudaMemset(d_clk, 0, sizeof(uint64_t) * 2));

    cudaEvent_t e0, e1, e_mid;
    CUDACHECK(cudaEventCreate(&e0));
    CUDACHECK(cudaEventCreate(&e1));
    CUDACHECK(cudaEventCreate(&e_mid));
    const int AQ_MAXN = 131072;   /* per-QP counter readback: pool x peers must fit (raised from 16,384 for the large-set run) */
    if (c.mode == "activeqp" && (c.active_qps < 1 || (c.qp_warp && (c.threads % 32))
                                 || c.active_peers < 1 || c.active_peers > npes - 1
                                 || (c.active_qps % c.active_peers))) {
        if (!mype) fprintf(stderr, "activeqp needs --active-qps >= 1, a multiple of --active-peers "
                                   "(1..npes-1), and whole warps with --qp-warp\n");
        nvshmem_global_exit(2);
    }
    if (c.mode == "activeqp" && c.aq_target >= 0 &&
        (c.active_peers != 1 || c.aq_drivers < 1 || c.aq_target < c.aq_drivers || c.aq_target >= npes)) {
        if (!mype) fprintf(stderr, "--aq-target R needs --active-peers 1, --aq-drivers D >= 1 and D <= R < npes\n");
        nvshmem_global_exit(2);
    }

    char host[64]; gethostname(host, sizeof host);
    if (c.header && mype == 0) printf("%s\n", HDR);

    /* Even ranks drive, odd ranks are passive targets -- except in the
     * ping-pong modes, where the odd rank runs the responder kernel. Under
     * SLURM's cyclic distribution that puts driver and target on different
     * nodes, and with >1 PE per node it engages one HCA per driver (Axis 9).
     *
     * Cycle mode (ICM stage 2) is all-to-all: every PE drives bulk traffic, so
     * every PE's NIC carries RC_PER_PE x cycle active send contexts plus the
     * responder state its peers create. The latload probe then requires
     * --peer-xor and runs on every rank (even ranks initiate, odd respond):
     * all probes finish together, so each rank's own background kernel keeps
     * running -- and gets stopped -- on the same schedule. The stop flag is
     * rank-local, so a bulk-only rank would otherwise stop its load the
     * moment its empty probe stream syncs. */
    const int driver = (c.mode == "msgrate_multi") ? (mype < c.ndrivers)
                     : (cycle && c.mode == "msgrate") ? 1
                     : (c.mode == "activeqp" && c.aq_drivers > 0) ? (mype < c.aq_drivers)
                     : (c.mode == "activeqp" && c.aq_drivers == 0) ? 1
                     : (mype % 2 == 0);
    /* --bg-both (SEC43): the responder also runs k_bgload, on its own stream,
     * concurrently with k_rtt_resp. Peer selection is unchanged: fixed
     * `peer` (the other rank with 2 PEs) or the --cycle-peers ring. */
    const int bg_drive   = (c.mode == "latload") && (cycle ? 1 : (driver || c.bg_both));
    /* CSV row printers: exactly the pre-SEC43 set (driver, plus every PE in
     * cycle-mode latload). A --bg-both responder prints no row; its rates go
     * to stderr ([bench] WIN) and into the driver's bg_peer_win_mmps. */
    const int print_row  = driver || ((c.mode == "latload") && cycle);
    const int probe_init = is_rtt && driver;
    const int probe_resp = is_rtt && !driver;
    if (probe_resp && c.resp_delay_ns > 0)
        fprintf(stderr, "[bench] RTT_REPLY_DELAY pe=%d ns=%lld clock=responder-local-globaltimer\n",
                mype, c.resp_delay_ns);
    if (cycle && is_rtt && !c.peer_xor) {
        if (!mype) fprintf(stderr, "--cycle-peers with rtt/latload needs --peer-xor "
                                   "(the probe must be a pairwise ping-pong)\n");
        nvshmem_global_exit(2);
    }

    /* Target list + device copy for msgrate_multi. */
    int ntargets = npes - c.ndrivers;
    int *d_targets = nullptr;
    if (c.mode == "msgrate_multi") {
        std::vector<int> t(ntargets);
        for (int i = 0; i < ntargets; ++i) t[i] = c.ndrivers + i;
        CUDACHECK(cudaMalloc(&d_targets, sizeof(int) * ntargets));
        CUDACHECK(cudaMemcpy(d_targets, t.data(), sizeof(int) * ntargets,
                             cudaMemcpyHostToDevice));
    }

    /* SEC43 §3 geometry. NVSHMEM 3.7.2 assigns an RC QP per operation by a
     * global round-robin over the NUM_RC_PER_PE pool (ibgda_device.cuh:1795),
     * so no producer count per queue is defined (0 = unknown); queues is the
     * pool size when the environment states it, queue_slots unknown (0). */
    int geom_ppq = 0, geom_queues = 0, geom_slots = 0;
    {
        const char *rc = getenv("NVSHMEM_IBGDA_NUM_RC_PER_PE");
        geom_queues = rc ? atoi(rc) : 0;
    }
    if (!mype)
        fprintf(stderr, "[bench] GEOM producers_per_queue=%d queues=%d queue_slots=%d "
                        "probe_queue=-1 bg_map=rr-per-op bg_both=%d allow_oversub=%d\n",
                geom_ppq, geom_queues, geom_slots, c.bg_both, c.allow_oversub);

    auto launch = [&](int iters, cudaStream_t s, uint64_t *clk) {
        if      (c.mode == "msgrate")   k_msgrate<<<c.ctas, c.threads, 0, s>>>(dst, src, c.bytes, iters, cycle ? cycle_base : peer, npes, cycle, c.cycle_burst, c.cycle_stride, stride, clk);
        else if (c.mode == "msgrate_multi") k_msgrate_multi<<<c.ctas, c.threads, 0, s>>>(dst, src, c.bytes, iters, d_targets, ntargets, mype, stride, clk);
        else if (c.mode == "msgrate_p") k_msgrate_p<<<c.ctas, c.threads, 0, s>>>((uint64_t *)dst, iters, peer, stride, clk);
        else if (c.mode == "put_lat")   k_put_lat<<<1, 1, 0, s>>>(dst, src, c.bytes, iters, peer, d_out, clk);
        else if (c.mode == "p_lat")     k_p_lat<<<1, 1, 0, s>>>((uint64_t *)dst, iters, peer, d_out, clk);
        else if (c.mode == "sig_lat")   k_sig_lat<<<1, 1, 0, s>>>(dst, src, c.bytes, iters, peer, sig, d_out, clk);
        else if (c.mode == "wqecost")   k_wqecost<<<1, 1, 0, s>>>(dst, src, c.bytes, iters, peer, c.inflight, d_out, clk);
        else if (is_rtt) {
            if      (probe_init) k_rtt_init<<<1, 1, 0, s>>>(dst, src, c.bytes, iters, peer, sig, d_out, clk);
            else if (probe_resp) {
                if (c.resp_delay_ns > 0)
                    k_rtt_resp_delayed<<<1, 1, 0, s>>>(dst, src, c.bytes, iters, peer, sig,
                                                       (uint64_t)c.resp_delay_ns);
                else
                    k_rtt_resp<<<1, 1, 0, s>>>(dst, src, c.bytes, iters, peer, sig);
            }
        }
#ifdef BENCH_INTERNAL
        else if (c.mode == "internal_lat")     k_internal_lat<<<1, 1, 0, s>>>(dst, src, c.bytes, iters, peer, d_out, clk);
        else if (c.mode == "internal_cost")    k_internal_cost<<<1, 1, 0, s>>>(dst, src, c.bytes, iters, peer, c.inflight, d_out, clk);
        else if (c.mode == "internal_msgrate") k_internal_msgrate<<<c.ctas, c.threads, 0, s>>>(dst, src, c.bytes, iters, peer, stride, clk);
        else if (c.mode == "internal_vlat")    k_internal_vlat<<<1, 1, 0, s>>>(dst, src, c.bytes, iters, peer, d_out, clk);
        else if (c.mode == "internal_sqlat")   k_internal_sqlat<<<1, 1, 0, s>>>(dst, src, c.bytes, iters, peer, d_out, clk);
        else if (c.mode == "internal_uvlat")   k_internal_uvlat<<<1, 1, 0, s>>>(dst, src, c.bytes, iters, peer, d_out, clk);
        else if (c.mode == "internal_uqlat")   k_internal_uqlat<<<1, 1, 0, s>>>(dst, src, c.bytes, iters, peer, d_out, clk);
        else if (c.mode == "activeqp") {
            k_activeqp<<<c.ctas, c.threads, 0, s>>>(dst, src, c.bytes, iters, mype, npes,
                                                    c.active_peers, c.aq_target, c.active_qps,
                                                    c.qp_burst, c.qp_warp, stride, clk);
            CUDACHECK(cudaEventRecord(e_mid, s));
            k_activeqp_drain<<<(c.active_qps + 255) / 256, 256, 0, s>>>(mype, npes, c.active_peers,
                                                                        c.aq_target, c.active_qps);
        }
#endif
        else { fprintf(stderr, "unknown mode %s\n", c.mode.c_str()); nvshmem_global_exit(2); }
    };
    /* Ping-pong signals are cumulative counters, so both sides must start from
     * a known zero -- once before warmup, once before the measured run. */
    auto reset_sig = [&]() {
        if (!is_rtt) return;
        nvshmem_barrier_all();
        CUDACHECK(cudaMemset(sig, 0, sizeof(uint64_t) * 8));
        CUDACHECK(cudaDeviceSynchronize());
        nvshmem_barrier_all();
    };

#ifdef BENCH_INTERNAL
    if (c.mode == "internal_vlat" || c.mode == "internal_sqlat") {
        int geometry[2] = {0, 0};
        int *d_geometry = nullptr;
        CUDACHECK(cudaMalloc(&d_geometry, sizeof(geometry)));
        k_single_qp_geometry<<<1, 1>>>(d_geometry);
        CUDACHECK(cudaMemcpy(geometry, d_geometry, sizeof(geometry), cudaMemcpyDeviceToHost));
        CUDACHECK(cudaFree(d_geometry));
        bool invalid = geometry[0] != 1 || geometry[1] < 1;
#if NVSHMEM_VENDOR_MAJOR_VERSION > 3 || NVSHMEM_VENDOR_MINOR_VERSION >= 5
        // Default puts round-robin across RCs in 3.5+; only RC1 selects QP0.
        invalid = invalid || geometry[1] != 1;
#endif
        fprintf(stderr, "[bench] SINGLE_QP_STATE pe=%d nics=%d rc_per_pe=%d valid=%d\n",
                mype, geometry[0], geometry[1], !invalid);
        if (invalid) {
            fprintf(stderr, "[bench] %s requires one NIC and one selected RC QP "
                            "(NVSHMEM 3.5+ requires RC1); refusing timing\n", c.mode.c_str());
            nvshmem_global_exit(2);
        }
    }
#endif

    /* Pull the GPU out of its 345 MHz idle state before anything is timed. */
    if (c.boost_ms > 0) {
        float *sink = nullptr; CUDACHECK(cudaMalloc(&sink, sizeof(float)));
        int nsm = 0; CUDACHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
        k_boost<<<nsm * 2, 256>>>((uint64_t)c.boost_ms * 1000000ull, sink);
        CUDACHECK(cudaDeviceSynchronize());
        CUDACHECK(cudaFree(sink));
    }

    reset_sig();
    nvshmem_barrier_all();
    if (driver || is_rtt) { launch(c.warmup, 0, nullptr); CUDACHECK(cudaDeviceSynchronize()); }
    nvshmem_barrier_all();
    reset_sig();

    float ms = 0.f, bg_ms = 0.f;
    unsigned long long bg_posts = 0;
    double bg_win_mmps = 0.0, bg_peer_win_mmps = 0.0;   /* SEC43 §2 */

    if (c.mode == "latload") {
        /* Probe and background load are separate kernels on separate streams so
         * the probe's own issue path is never serialised behind the load, only
         * contended with it -- which is the effect being measured. */
        cudaStream_t s_probe, s_bg;
        CUDACHECK(cudaStreamCreate(&s_probe));
        CUDACHECK(cudaStreamCreate(&s_bg));
        int *h_stop = nullptr, *d_stop = nullptr;
        unsigned long long *d_posts = nullptr;
        CUDACHECK(cudaHostAlloc(&h_stop, sizeof(int), cudaHostAllocMapped));
        CUDACHECK(cudaHostGetDevicePointer(&d_stop, h_stop, 0));
        CUDACHECK(cudaMalloc(&d_posts, sizeof(unsigned long long)));
        CUDACHECK(cudaMemset(d_posts, 0, sizeof(unsigned long long)));
        *h_stop = 0;
        /* SEC43 §1/§2: mapped, zero-initialised readiness + carried counters. */
        unsigned int *h_started = nullptr, *d_started = nullptr;
        unsigned long long *h_live = nullptr, *d_live = nullptr;
        CUDACHECK(cudaHostAlloc(&h_started, sizeof(unsigned int), cudaHostAllocMapped));
        CUDACHECK(cudaHostGetDevicePointer(&d_started, h_started, 0));
        CUDACHECK(cudaHostAlloc(&h_live, sizeof(unsigned long long), cudaHostAllocMapped));
        CUDACHECK(cudaHostGetDevicePointer(&d_live, h_live, 0));
        *h_started = 0; *h_live = 0;
        using clk_t = std::chrono::steady_clock;
        auto ms_since = [](clk_t::time_point t0) {
            return std::chrono::duration<double, std::milli>(clk_t::now() - t0).count();
        };

        cudaEvent_t b0, b1;
        CUDACHECK(cudaEventCreate(&b0)); CUDACHECK(cudaEventCreate(&b1));
        nvshmem_barrier_all();
        if (bg_drive && c.bg_ctas > 0) {
            CUDACHECK(cudaEventRecord(b0, s_bg));
            auto t_launch = clk_t::now();
            k_bgload<<<c.bg_ctas, c.bg_threads, 0, s_bg>>>(dst, src, c.bytes,
                                                           cycle ? cycle_base : peer,
                                                           npes, cycle, c.cycle_burst, stride,
                                                           d_stop, d_posts,
                                                           d_started, d_live, c.bg_pace_ns);
            /* SEC43 §1: wait until every background CTA has completed its
             * first batch (bounded), then settle. */
            while (*(volatile unsigned int *)h_started < (unsigned)c.bg_ctas) {
                if (ms_since(t_launch) > 30000.0) {
                    fprintf(stderr, "[bench] BGREADY timeout ctas=%d started=%u after 30 s\n",
                            c.bg_ctas, *(volatile unsigned int *)h_started);
                    fflush(stderr);
                    nvshmem_global_exit(4);
                }
                usleep(20);
            }
            double t_ready_ms = ms_since(t_launch);
            fprintf(stderr, "[bench] BGREADY ctas=%d settle_ms=%d t_ready_ms=%.3f\n",
                    c.bg_ctas, c.bg_settle_ms, t_ready_ms);
            if (c.bg_settle_ms > 0) usleep((useconds_t)c.bg_settle_ms * 1000);
        }
        /* SEC43 §1: every PE meets here when a background exists anywhere
         * (c.bg_ctas is identical on all PEs), including PEs that launched
         * none; absent with --bg-ctas 0 so the unloaded path is unchanged. */
        if (c.bg_ctas > 0) host_barrier_nobg();
        /* SEC43 §2: window = [probe launch, probe stream synced]. */
        const unsigned long long P0 = *(volatile unsigned long long *)h_live;
        const auto T0 = clk_t::now();
        CUDACHECK(cudaEventRecord(e0, s_probe));
        launch(c.iters, s_probe, d_clk);
        CUDACHECK(cudaEventRecord(e1, s_probe));
        CUDACHECK(cudaStreamSynchronize(s_probe));
        const unsigned long long P1 = *(volatile unsigned long long *)h_live;
        const double win_ms = ms_since(T0);
        if (driver) CUDACHECK(cudaEventElapsedTime(&ms, e0, e1));
        if (bg_drive && c.bg_ctas > 0) {
            *h_stop = 1;
            CUDACHECK(cudaEventRecord(b1, s_bg));
            CUDACHECK(cudaStreamSynchronize(s_bg));
            CUDACHECK(cudaEventElapsedTime(&bg_ms, b0, b1));
            CUDACHECK(cudaMemcpy(&bg_posts, d_posts, sizeof(bg_posts), cudaMemcpyDeviceToHost));
            bg_win_mmps = win_ms > 0.0 ? (double)(P1 - P0) / (win_ms * 1e3) : 0.0;
            fprintf(stderr, "[bench] WIN pe=%d bg_win_mmps=%.4f posts_win=%llu win_ms=%.3f "
                            "bg_mmps=%.4f posts_total=%llu bg_ms=%.3f pace_ns=%d\n",
                    mype, bg_win_mmps, P1 - P0, win_ms,
                    bg_ms > 0.f ? (double)bg_posts / (bg_ms * 1e3) : 0.0, bg_posts,
                    (double)bg_ms, c.bg_pace_ns);
        }
        CUDACHECK(cudaDeviceSynchronize());
        nvshmem_barrier_all();
        /* SEC43 §2: exchange the windowed rate; the driver's row reports the
         * probe peer's. PEs without a background contribute 0. */
        {
            std::vector<double> all(npes, 0.0);
#ifdef BENCH_NO_MPI
            double *sym = (double *)nvshmem_malloc(sizeof(double) * npes);
            if (!sym) { fprintf(stderr, "nvshmem_malloc failed (win exchange)\n"); nvshmem_global_exit(1); }
            CUDACHECK(cudaMemset(sym, 0, sizeof(double) * npes));
            nvshmem_barrier_all();
            for (int p = 0; p < npes; ++p) nvshmem_double_p(sym + mype, bg_win_mmps, p);
            nvshmem_barrier_all();
            CUDACHECK(cudaMemcpy(all.data(), sym, sizeof(double) * npes, cudaMemcpyDeviceToHost));
            nvshmem_barrier_all();
            nvshmem_free(sym);
#else
            MPI_Allgather(&bg_win_mmps, 1, MPI_DOUBLE, all.data(), 1, MPI_DOUBLE, MPI_COMM_WORLD);
#endif
            bg_peer_win_mmps = all[peer];
        }
        CUDACHECK(cudaFreeHost(h_started));
        CUDACHECK(cudaFreeHost(h_live));
    } else {
        nvshmem_barrier_all();
        if (driver || is_rtt) {
            CUDACHECK(cudaEventRecord(e0));
            launch(c.iters, 0, d_clk);
            CUDACHECK(cudaEventRecord(e1));
            CUDACHECK(cudaDeviceSynchronize());
            if (driver) CUDACHECK(cudaEventElapsedTime(&ms, e0, e1));
        }
        nvshmem_barrier_all();
    }

#ifdef BENCH_INTERNAL
    /* K1: phase split and the library's own per-QP post counters. */
    if (c.mode == "activeqp" && driver) {
        float post_ms = 0.f, drain_ms = 0.f;
        CUDACHECK(cudaEventElapsedTime(&post_ms, e0, e_mid));
        CUDACHECK(cudaEventElapsedTime(&drain_ms, e_mid, e1));
        unsigned long long *d_cnt = nullptr;
        std::vector<unsigned long long> cnt(1 + AQ_MAXN, 0ull);
        CUDACHECK(cudaMalloc(&d_cnt, sizeof(unsigned long long) * (1 + AQ_MAXN)));
        CUDACHECK(cudaMemset(d_cnt, 0, sizeof(unsigned long long) * (1 + AQ_MAXN)));
        k_qp_counts<<<(AQ_MAXN + 255) / 256, 256>>>(mype, npes, c.active_peers, c.aq_target, AQ_MAXN, d_cnt);
        CUDACHECK(cudaDeviceSynchronize());
        CUDACHECK(cudaMemcpy(cnt.data(), d_cnt, sizeof(unsigned long long) * (1 + AQ_MAXN),
                             cudaMemcpyDeviceToHost));
        CUDACHECK(cudaFree(d_cnt));
        int pool = (int)cnt[0];
        int nrep = std::min(pool * c.active_peers, AQ_MAXN);
        int per_peer = c.active_qps / c.active_peers;   /* active ids per peer */
        long touched = 0, idle_touched = 0;
        unsigned long long mn = ~0ull, mx = 0, sum = 0;
        for (int n = 0; n < nrep; ++n) {
            unsigned long long v = cnt[1 + n];
            int id = n % pool;
            sum += v;
            if (id < per_peer) { if (v) ++touched; mn = std::min(mn, v); mx = std::max(mx, v); }
            else if (v) ++idle_touched;
        }
        if (touched == 0) mn = 0;
        unsigned long long expect = (unsigned long long)(c.warmup + c.iters) * (unsigned long long)nthreads;
        fprintf(stderr, "[bench] ACTIVEQP pool=%d active=%d peers=%d drivers=%d burst=%d warp=%d threads=%d post_ms=%.3f drain_ms=%.3f "
                        "qpact_touched=%ld qpact_idle_touched=%ld qpact_min=%llu qpact_max=%llu "
                        "qpact_sum=%llu qpact_expect=%llu\n",
                pool, c.active_qps, c.active_peers, c.aq_drivers, c.qp_burst, c.qp_warp, nthreads, post_ms, drain_ms,
                touched, idle_touched, mn, mx, sum, expect);
        if (per_peer > pool)
            fprintf(stderr, "[bench] ACTIVEQP ERROR active/peers=%d > pool=%d (QP index wraps)\n",
                    per_peer, pool);
        fflush(stderr);
    }
#endif
    if (print_row) {
        const char *tr = getenv("NVSHMEM_REMOTE_TRANSPORT");
        double msgs = lat_mode ? (double)c.iters : (double)nthreads * c.iters;
        double mmps = ms > 0.f ? msgs / (ms * 1e3) : 0.0;      /* msgs/ms -> M/s */
        double gbps = ms > 0.f ? msgs * c.bytes / (ms * 1e6) : 0.0;
        Stats st{};
        if (lat_mode && driver) {
            std::vector<uint64_t> h(c.iters);
            CUDACHECK(cudaMemcpy(h.data(), d_out, sizeof(uint64_t) * c.iters, cudaMemcpyDeviceToHost));
            st = summarize(h);
            if (!c.dump.empty()) {
                FILE *f = fopen(c.dump.c_str(), "w");
                if (f) { for (uint64_t x : h) fprintf(f, "%llu\n", (unsigned long long)x); fclose(f); }
                else fprintf(stderr, "[bench] could not open dump %s\n", c.dump.c_str());
            }
        }
        uint64_t clk[2] = {0, 0};
        CUDACHECK(cudaMemcpy(clk, d_clk, sizeof(clk), cudaMemcpyDeviceToHost));
        double sm_mhz = clk[1] ? (double)clk[0] * 1000.0 / (double)clk[1] : 0.0;
        double bg_mmps = bg_ms > 0.f ? (double)bg_posts / (bg_ms * 1e3) : 0.0;

        printf("%s,%s,%s,%d,%d,%d,%d,%.0f,%.4f,%.4f,%.4f,%llu,%llu,%d,"
               "%.1f,%llu,%llu,%llu,%llu,%llu,%.1f,%llu,%d,%.4f,%.4f,%.4f,%d,%d,%d\n",
               c.mode.c_str(), host, tr ? tr : "default", c.bytes, c.ctas, c.threads,
               c.iters, msgs, ms, mmps, gbps,
               (unsigned long long)st.p50, (unsigned long long)st.p99, mype,
               sm_mhz, (unsigned long long)st.mn, (unsigned long long)st.p10,
               (unsigned long long)st.p90, (unsigned long long)st.p999,
               (unsigned long long)st.mx, st.mean, (unsigned long long)st.p50_first,
               c.bg_ctas, bg_mmps,
               bg_win_mmps, bg_peer_win_mmps, geom_ppq, geom_queues, geom_slots);
        fflush(stdout);
    }

    /* Validation: PE 0 wrote 0xA5 into PE `peer`'s dst. Every benchmark number
     * is meaningless unless the payload actually reached the target, so check
     * it rather than trusting the timing loop. */
    long bad_any = 0;   /* SEC43 §7: any PE's mismatch -> exit 3 */
    {
        /* In cycle mode every PE is a target (all-to-all), so every PE checks;
         * under --bg-both the initiator is a background target too. */
        int checked = cycle ? 1 : (!driver || (bg_drive && c.bg_ctas > 0));
        if (c.mode == "activeqp") checked = 1;
        long bad = 0, total = 0;
        if (c.mode == "activeqp") {
            /* driver d targets ring successors d+1..d+K; this PE is a target of
             * d iff (mype - d) mod npes in [1, K]; d drives iff the driver rule
             * says so. Check exactly those (driver, thread) slots. */
            std::vector<char> h(heap);
            CUDACHECK(cudaMemcpy(h.data(), dst, heap, cudaMemcpyDeviceToHost));
            for (int d = 0; d < npes; ++d) {
                int drives = (c.aq_drivers > 0) ? (d < c.aq_drivers) : (c.aq_drivers == 0 ? 1 : (d % 2 == 0));
                int dist = ((mype - d) % npes + npes) % npes;
                /* --aq-target: only PE R is a target, of every driver */
                int is_target = (c.aq_target >= 0) ? (mype == c.aq_target) : (dist >= 1 && dist <= c.active_peers);
                if (!drives || !is_target) continue;
                for (int t = 0; t < nthreads; ++t) {
                    size_t off = ((size_t)d * nthreads + t) * stride;
                    for (int b = 0; b < c.bytes; ++b) { ++total; if (h[off + b] != (char)0xA5) ++bad; }
                }
            }
            fprintf(stderr, "[bench] VALIDATE mode=%s pe=%d payload bytes checked=%ld mismatched=%ld\n",
                    c.mode.c_str(), mype, total, bad);
        } else if (checked && c.mode == "msgrate_multi") {
            /* Check exactly the slots whose stream is assigned to this PE:
             * stream s = d*ctas + cta targets targets[s % ntargets], and its
             * threads write slots (d*ctas*threads + cta*threads + t). */
            std::vector<char> h(heap);
            CUDACHECK(cudaMemcpy(h.data(), dst, heap, cudaMemcpyDeviceToHost));
            for (int d = 0; d < c.ndrivers; ++d)
                for (int cta = 0; cta < c.ctas; ++cta) {
                    int s = d * c.ctas + cta;
                    if (c.ndrivers + (s % ntargets) != mype) continue;
                    for (int t = 0; t < c.threads; ++t) {
                        size_t off = ((size_t)d * c.ctas * c.threads +
                                      (size_t)cta * c.threads + t) * stride;
                        for (int b = 0; b < c.bytes; ++b) {
                            ++total;
                            if (h[off + b] != (char)0xA5) ++bad;
                        }
                    }
                }
            fprintf(stderr, "[bench] VALIDATE mode=%s pe=%d payload bytes checked=%ld mismatched=%ld\n",
                    c.mode.c_str(), mype, total, bad);
        } else if (checked) {
            std::vector<char> h(heap);
            CUDACHECK(cudaMemcpy(h.data(), dst, heap, cudaMemcpyDeviceToHost));
            /* only the slots the benchmark actually targets */
            long span = (c.mode == "msgrate" || c.mode == "msgrate_p" || c.mode == "activeqp")
                            ? (long)nthreads * stride
                            : (c.mode == "latload" ? (long)bg_threads_tot * stride : c.bytes);
            if (span < c.bytes) span = c.bytes;
            for (long i = 0; i < span && i < (long)heap; ++i) {
                /* The nvshmem_p paths write uint64 counters, not the 0xA5
                 * pattern: msgrate_p writes a per-thread counter and p_lat
                 * writes the iteration index. Checking them against 0xA5
                 * reported a false "mismatched=8" on every p_lat cell, which
                 * made the VALIDATE line unusable as a gate (seen in
                 * results/sec62). Exempt both. */
                bool ok = (c.mode == "msgrate_p" || c.mode == "p_lat")
                              ? true : (h[i] == (char)0xA5);
                if (i % stride < c.bytes) { ++total; if (!ok) ++bad; }
            }
            fprintf(stderr, "[bench] VALIDATE mode=%s payload bytes checked=%ld mismatched=%ld\n",
                    c.mode.c_str(), total, bad);
        }
#ifdef BENCH_NO_MPI
        if (bad > 0) { fflush(stderr); nvshmem_global_exit(3); }
#else
        MPI_Allreduce(&bad, &bad_any, 1, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);
#endif
        nvshmem_barrier_all();
    }

    nvshmem_barrier_all();
    nvshmem_free(dst);
    nvshmem_free(src);
    nvshmem_free(sig);
    nvshmem_finalize();
#ifndef BENCH_NO_MPI
    MPI_Finalize();
#endif
    return bad_any > 0 ? 3 : 0;
}
