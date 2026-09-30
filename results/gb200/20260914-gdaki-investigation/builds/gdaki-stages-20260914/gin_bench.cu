/* gin_bench -- NCCL GIN (GDAKI) device-API microbenchmark for the A1 leg of
 * the implementation-tax decomposition (paper §6.10, tier-a A1).
 *
 * Drives an 8 B (and payload-swept) put from a single device thread through
 * NCCL 2.30.7's device API (ncclGin over the GDAKI backend -- the same
 * GPU-composes-WQE mechanism as IBGDA under its vendor-neutral name) and
 * measures the same three phases as the NVSHMEM stacks:
 *
 *   issue     put posted per iteration, timed WITHOUT completion; drain
 *             (flushAsync+wait) after the timestamp, so at most 1 WQE is in
 *             flight and SQ back-pressure cannot contaminate the number
 *             (the wqecost --inflight 1 analog).
 *   putc      put + GIN's per-peer local completion (flushAsync + wait) --
 *             the put_lat analog under GIN's own completion discipline.
 *   putc_ctr  put + counter completion (ncclGin_WeakCounterInc bundled at
 *             put time + waitCounter): the completion-object variant. Costs
 *             an extra WQE on a companion QP -- measured, not assumed.
 *   rtt       true ping-pong: putValue+WeakSignalInc -> peer waits its
 *             signal, replies the same way -> initiator waitSignal. The
 *             quantity the GIN-for-NCCL paper reports (16.7 us GDAKI).
 *
 * Semantics caveat recorded in a4/a1 RESULTS: GIN addresses memory via
 * registered windows + offsets and orders put->signal per (peer, context);
 * it has no quiet that walks all QPs. Its "put+completion" is structurally
 * closer to mini-gda's single-CQ discipline than to nvshmem_quiet.
 *
 * Timing follows ibgda_bench.cu exactly: %globaltimer per iteration,
 * clock64-vs-globaltimer sm_mhz per timed region, CSV row per run.
 *
 * Build (sm_90, CUDA 13, NCCL build tree):
 *   nvcc -O3 -std=c++17 -arch=sm_90 --expt-relaxed-constexpr \
 *     -I$NCCL/build/include -I$CUDA_HOME/include/cccl -I$MPI/include \
 *     gin_bench.cu -o gin_bench -L$NCCL/build/lib -lnccl \
 *     -L$MPI/lib -lmpi -lcuda -lcudart -Wl,-rpath,$NCCL/build/lib
 *
 * Run: NCCL_GIN_TYPE=3 (GDAKI) / 2 (proxy control); engagement is asserted
 * host-side via ncclCommQueryProperties and should also be grepped from
 * NCCL_DEBUG=INFO ("Assigned plugin GIN_IB_GDAKI type 3").
 *
 * v3 (branch dev, 2026-08-19), UNTESTED -- no GPU node here:
 *   msgrate   --ctas C --threads T --contexts K: every thread posts `iters`
 *             puts to its own slot, one flush+wait at the end (the
 *             ibgda_bench k_msgrate analog). CTA b uses GIN context b % K,
 *             so K is the number of QPs per peer in play (E3: submitters and
 *             QPs needed to saturate; GDAKI and GIN-proxy lines for Fig 6).
 *   latload   rtt probe on stream A while --bg-ctas x --bg-threads CTAs run
 *             64-put+flush rounds on stream B until the probe ends
 *             (ibgda_bench latload analog; E2(c): GDAKI / GIN-proxy lines for
 *             Fig 5). --probe-ctx same|other: probe shares context 0 with the
 *             load or uses the last context alone (isolation test).
 *   For the proxy backend: NCCL_GIN_TYPE=2 and, on NCCL >= 2.31,
 *   NCCL_GIN_PROXY_NTHREADS=T (run_proxies.sh sweeps it).
 *
 * SEC43 harness protocol (sec43-protocol, 2026-09-10), latload only:
 *   §1 background-ready handshake: k_bgload CTAs count themselves into a
 *      mapped `started` word after their first completed batch; the host
 *      waits for all bg_ctas (30 s bound -> "[bench] BGREADY timeout", exit
 *      nonzero), sleeps --bg-settle-ms (50), MPI_Barrier, then launches the
 *      probe. Always on when --bg-ctas > 0.
 *   §2 windowed carried rate: k_bgload adds every completed batch to a mapped
 *      `live_posts`; the host samples it (+ steady_clock) immediately before
 *      the probe launch and immediately after the probe stream syncs (before
 *      the stop flag) -> bg_win_mmps; MPI_Allgather -> bg_peer_win_mmps.
 *   §3 five CSV columns appended after bg_mmps:
 *      bg_win_mmps,bg_peer_win_mmps,producers_per_queue,queues,queue_slots
 *      (GIN: threads per context incl. the probe when it shares one, contexts
 *      the background is spread over, ginQueueDepth) + "[bench] GEOM" line.
 *      The oversubscription exit is N/A here: k_bgload bounds in-flight puts
 *      per context to ginQueueDepth by construction (bg_chunk sizing).
 *   §4 --bg-pace-ns N: __nanosleep(N) after every background put.
 *   §7 exit 3 on VALIDATE mismatched>0 (either rank), nonzero on BGREADY
 *      timeout.
 *   NOTE: the latload warmup phase (phase(warmup)) runs the probe with NO
 *   background, as before; only the measured run is loaded.
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
#include <unistd.h>
#include <mpi.h>
#include <cuda_runtime.h>
#include <nccl.h>
__device__ unsigned long long gb200_db_attempt[131072];
__device__ unsigned long long gb200_db_actual[131072];
__device__ unsigned long long gb200_stage_ns[131072][4];
__device__ __forceinline__ unsigned long long gb200_diag_ns() {
    unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t;
}
#include <nccl_device.h>

#define CUDACHECK(x)                                                             \
    do {                                                                         \
        cudaError_t e = (x);                                                     \
        if (e != cudaSuccess) {                                                  \
            fprintf(stderr, "[gin_bench] CUDA %s:%d %s -> %s\n", __FILE__,       \
                    __LINE__, #x, cudaGetErrorString(e));                        \
            MPI_Abort(MPI_COMM_WORLD, 1);                                        \
        }                                                                        \
    } while (0)
#define NCCLCHECK(x)                                                             \
    do {                                                                         \
        ncclResult_t r = (x);                                                    \
        if (r != ncclSuccess) {                                                  \
            fprintf(stderr, "[gin_bench] NCCL %s:%d %s -> %s\n", __FILE__,       \
                    __LINE__, #x, ncclGetErrorString(r));                        \
            MPI_Abort(MPI_COMM_WORLD, 1);                                        \
        }                                                                        \
    } while (0)

/* Window layout: dst region at 0, src region at SRC_OFF. One symmetric
 * window, registered once; offsets stay inside it for every payload.
 * v3: SRC_OFF grows with the number of submitter slots (msgrate/latload). */
static size_t SRC_OFF = 16384;
static size_t WIN_BYTES = 32768;
static const ncclGinSignal_t SIG_PING = 0;   /* each rank waits its own */
static const ncclGinCounter_t CTR = 0;
static const int GIN_QUEUE_DEPTH = 8192;     /* reqs.ginQueueDepth; SEC43 queue_slots */

__device__ __forceinline__ uint64_t gtime_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}
__device__ __forceinline__ void clk_begin(uint64_t *clk) {
    if (clk) { clk[0] = clock64(); clk[1] = gtime_ns(); }
}
__device__ __forceinline__ void clk_end(uint64_t *clk) {
    if (clk) { clk[0] = clock64() - clk[0]; clk[1] = gtime_ns() - clk[1]; }
}

/* DVFS warmup, identical to ibgda_bench. */
__global__ void k_boost(uint64_t ns, float *sink) {
    float a = threadIdx.x * 1.0001f, b = 1.000001f;
    uint64_t t0 = gtime_ns();
    while (gtime_ns() - t0 < ns)
        for (int i = 0; i < 4096; ++i) a = fmaf(a, b, 1.0f);
    if (a == 12345.678f) sink[0] = a;
}

/* Reset this rank's signal + counter state. Must not race with traffic; the
 * host brackets it with MPI_Barrier.
 * GDAKI/proxy signal+counter tables are PER CONTEXT
 * (gin_gdaki.h ncclGinApi_ResetSignal indexes ctx.handle[ctx.contextId]), so
 * the reset must walk every context. The 08-31/09-01 builds reset only ctx 0
 * ({dc, 0}): every latency kernel on ctx!=0 then waited on warmup-accumulated
 * signal/counter state and short-circuited. nctx=1
 * reproduces that bug for the falsification cells. */
__global__ void k_reset(struct ncclDevComm dc, int nctx) {
    for (int c = 0; c < nctx; ++c) {
        ncclGin gin{dc, c};
        gin.resetSignal(SIG_PING);
        gin.resetCounter(CTR);
    }
}

/* Read back per-context signal/counter values (out[2c]=sig, out[2c+1]=ctr).
 * After a clean rtt/latload run the probe ctx signal must equal exactly
 * warmup-or-iters of that phase on BOTH ranks; anything higher is stale
 * accumulation. */
__global__ void k_read_state(struct ncclDevComm dc, int nctx, uint64_t *out) {
    for (int c = 0; c < nctx; ++c) {
        ncclGin gin{dc, c, NCCL_GIN_RESOURCE_SHARING_THREAD};
        ncclGinSignal_t sid = SIG_PING;   /* local copies: ncclGinCall takes
                                             Arg&& and must not reference the
                                             host-side static consts */
        ncclGinCounter_t cid = CTR;
        auto sig = ncclGinCall<ncclGinApi_GetSignalPtr>(gin._makeCtx(), sid);
        auto ctr = ncclGinCall<ncclGinApi_GetCounterPtr>(gin._makeCtx(), cid);
        out[2 * c]     = *(volatile uint64_t *)sig.ptr - sig.offset;
        out[2 * c + 1] = *(volatile uint64_t *)ctr.ptr - ctr.offset;
    }
}


#include <nccl_device/gin/gdaki/gin_gdaki_device_host_common.h>
#include <nccl_device/gin/gdaki/doca_gpunetio/common/doca_gpunetio_verbs_dev.h>
// Diagnostic-only queue snapshots, outside all timed kernels.
__global__ void k_gb200_queue_state(ncclDevComm dc, int nctx, int peer,
                                   unsigned long long *out) {
    int c=threadIdx.x;
    if (c>=nctx) return;
    ncclGin gin{dc,c,NCCL_GIN_RESOURCE_SHARING_THREAD};
    ncclGinCtx ctx=gin._makeCtx();
    auto *gdaki=&((ncclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
    auto *qp=gdaki->gdqp+peer;
    auto *r=out+12*c;
    r[0]=qp->sq_wqe_num; r[1]=qp->cq_sq.cqe_num; r[2]=qp->cq_sq.cq_type;
    r[3]=qp->sq_rsvd_index; r[4]=qp->sq_ready_index; r[5]=qp->sq_wqe_pi;
    r[6]=qp->cq_sq.cqe_ci; r[7]=qp->cq_sq.cqe_rsvd; r[8]=qp->nic_handler;
    r[9]=__byte_perm(*qp->sq_dbrec,0,0x0123);
    r[10]=__byte_perm(*qp->cq_sq.dbrec,0,0x0123);
    r[11]=(unsigned long long)qp;
}
static void gb200_queue_state(ncclDevComm dc,int nctx,int peer,int rank,const char *phase) {
    if (!getenv("GB200_DIAG_QUEUE_STATE")) return;
    unsigned long long *d=nullptr;
    std::vector<unsigned long long> h(nctx*12);
    CUDACHECK(cudaMalloc(&d,h.size()*sizeof(*d)));
    k_gb200_queue_state<<<1,128>>>(dc,nctx,peer,d);
    CUDACHECK(cudaDeviceSynchronize());
    CUDACHECK(cudaMemcpy(h.data(),d,h.size()*sizeof(*d),cudaMemcpyDeviceToHost));
    CUDACHECK(cudaFree(d));
    for(int c=0;c<nctx;c++) {
        auto *r=h.data()+12*c;
        fprintf(stderr,"[gb200-qp] phase=%s rank=%d context=%d sq_size=%llu cq_size=%llu cq_type=%llu reserved=%llu ready=%llu posted=%llu consumed=%llu cq_reserved=%llu nic_handler=%llu sq_dbrec=%llu cq_dbrec=%llu qp=%llx\n",
            phase,rank,c,r[0],r[1],r[2],r[3],r[4],r[5],r[6],r[7],r[8],r[9],r[10],r[11]);
    }
}

/* Phase 1: issue only, <=1 in flight (drain after the timestamp). */
__global__ void k_issue(struct ncclDevComm dc, ncclWindow_t win, int peer,
                        int bytes, int iters, int use_pv, size_t src_off,
                        uint64_t *out, uint64_t *clk, int lat_ctx)
{
    if (blockIdx.x || threadIdx.x) return;
    ncclGin gin{dc, lat_ctx, NCCL_GIN_RESOURCE_SHARING_THREAD};
    ncclTeam world = ncclTeamWorld(dc);
    clk_begin(clk);
    for (int i = 0; i < iters; ++i) {
        uint64_t a = gtime_ns();
        if (use_pv)
            gin.putValue<uint64_t>(world, peer, win, 0, 0xA5A5A5A5A5A5A5A5ull,
                                   ncclGin_None{}, ncclCoopThread{});
        else
            gin.put(world, peer, win, 0, win, src_off, (size_t)bytes,
                    ncclGin_None{}, ncclGin_None{}, ncclCoopThread{});
        if (out) out[i] = gtime_ns() - a;
        ncclGinRequest_t req;
        gin.flushAsync(world, peer, &req, ncclCoopThread{});
        gin.wait(req, ncclCoopThread{});
    }
    clk_end(clk);
}

/* Phase 2: put + GIN local completion (flushAsync + wait, single peer). */
__global__ void k_putc(struct ncclDevComm dc, ncclWindow_t win, int peer,
                       int bytes, int iters, int use_pv, size_t src_off,
                       uint64_t *out, uint64_t *clk, int lat_ctx)
{
    if (blockIdx.x || threadIdx.x) return;
    ncclGin gin{dc, lat_ctx, NCCL_GIN_RESOURCE_SHARING_THREAD};
    ncclTeam world = ncclTeamWorld(dc);
    clk_begin(clk);
    for (int i = 0; i < iters; ++i) {
        uint64_t a = gtime_ns();
        if (use_pv)
            gin.putValue<uint64_t>(world, peer, win, 0, 0xA5A5A5A5A5A5A5A5ull,
                                   ncclGin_None{}, ncclCoopThread{});
        else
            gin.put(world, peer, win, 0, win, src_off, (size_t)bytes,
                    ncclGin_None{}, ncclGin_None{}, ncclCoopThread{});
        ncclGinRequest_t req;
        gin.flushAsync(world, peer, &req, ncclCoopThread{});
        gin.wait(req, ncclCoopThread{});
        if (out) out[i] = gtime_ns() - a;
    }
    clk_end(clk);
}

/* Phase 2 variant: completion via counter bundled at put time. Counter was
 * reset before the launch, so absolute targets are 1..iters. */
__global__ void k_putc_ctr(struct ncclDevComm dc, ncclWindow_t win, int peer,
                           int bytes, int iters, int use_pv, size_t src_off,
                           uint64_t *out, uint64_t *clk, int lat_ctx)
{
    if (blockIdx.x || threadIdx.x) return;
    ncclGin gin{dc, lat_ctx, NCCL_GIN_RESOURCE_SHARING_THREAD};
    ncclTeam world = ncclTeamWorld(dc);
    clk_begin(clk);
    for (int i = 0; i < iters; ++i) {
        uint64_t a = gtime_ns();
        if (use_pv)
            gin.putValue<uint64_t>(world, peer, win, 0, 0xA5A5A5A5A5A5A5A5ull,
                                   ncclGin_WeakCounterInc{CTR}, ncclCoopThread{});
        else
            gin.put(world, peer, win, 0, win, src_off, (size_t)bytes,
                    ncclGin_None{}, ncclGin_WeakCounterInc{CTR}, ncclCoopThread{});
        gin.waitCounter(ncclCoopThread{}, CTR, (uint64_t)(i + 1));
        if (out) out[i] = gtime_ns() - a;
    }
    clk_end(clk);
}

/* Phase 3: ping-pong. Signals were reset on both sides before launch, so
 * absolute targets are 1..iters; no base-read race. Initiator times. */
__global__ void k_rtt_init(struct ncclDevComm dc, ncclWindow_t win, int peer,
                           int iters, uint64_t *out, uint64_t *clk)
{
    if (blockIdx.x || threadIdx.x) return;
    ncclGin gin{dc, 0, NCCL_GIN_RESOURCE_SHARING_THREAD};
    ncclTeam world = ncclTeamWorld(dc);
    clk_begin(clk);
    for (int i = 1; i <= iters; ++i) {
        uint64_t a = gtime_ns();
        gin.putValue<uint64_t>(world, peer, win, 0, (uint64_t)i,
                               ncclGin_WeakSignalInc{SIG_PING}, ncclCoopThread{});
        gin.waitSignal(ncclCoopThread{}, SIG_PING, (uint64_t)i);
        if (out) out[i - 1] = gtime_ns() - a;
    }
    clk_end(clk);
}

/* resp_delay_ns: falsification knob. A real ping-pong's
 * p50 must track this delay; a short-circuited wait must not. */
__global__ void k_rtt_resp(struct ncclDevComm dc, ncclWindow_t win, int peer,
                           int iters, long long resp_delay_ns, uint64_t *clk)
{
    if (blockIdx.x || threadIdx.x) return;
    ncclGin gin{dc, 0, NCCL_GIN_RESOURCE_SHARING_THREAD};
    ncclTeam world = ncclTeamWorld(dc);
    clk_begin(clk);
    for (int i = 1; i <= iters; ++i) {
        gin.waitSignal(ncclCoopThread{}, SIG_PING, (uint64_t)i);
        if (resp_delay_ns > 0) {
            uint64_t t0 = gtime_ns();
            while (gtime_ns() - t0 < (uint64_t)resp_delay_ns) {}
        }
        gin.putValue<uint64_t>(world, peer, win, 0, (uint64_t)i,
                               ncclGin_WeakSignalInc{SIG_PING}, ncclCoopThread{});
    }
    clk_end(clk);
}

/* v3: message rate. Every thread owns slot gtid (stride bytes) in both the dst
 * and src regions, posts `iters` puts, then one flushAsync+wait. CTA b uses
 * GIN context b % nctx. ncclCoopThread: each thread is its own submitter, the
 * ibgda_bench k_msgrate discipline. VERIFY: with many threads per context the
 * GDAKI QP is shared under NCCL_GIN_RESOURCE_SHARING_THREAD; that sharing is
 * what the CTA-scaling curve measures.                                   */
/* knee-review (2026-09-13): --cycle-peers K > 0 makes put i of
 * thread g go to ring successor 1 + (i + g) % K of `mype` (the ibgda_bench
 * per-op cycling pattern), so every (context, peer) connection stays active;
 * slots are per (driver, thread) so any number of drivers can target one
 * rank. disc is forced to 1 (credit-checked puts, one flush per peer at the
 * end) because the double-buffered flush windows are per peer. */
__global__ void k_msgrate(struct ncclDevComm dc, ncclWindow_t win, int peer,
                          int bytes, int iters, int use_pv, int nctx,
                          size_t stride, size_t src_off, uint64_t *clk,
                          int flush_every, int disc, int ctxmap,
                          int mype, int npes, int cycle, size_t slot_base)
{
    int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    /* ctxmap 0: CTA b uses context b % nctx (the default above).
     * ctxmap 1 (--ctxmap thread): thread g uses context g % nctx, so every CTA spreads
     * over all nctx contexts and the contexts are shared GPU-wide. */
    int ctx = nctx > 0 ? ((ctxmap ? gtid : (int)blockIdx.x) % nctx) : 0;
    /* THREAD sharing mode is exclusive single-thread access (no locking);
     * many submitter threads need CTA scope (context private to this CTA)
     * or GPU scope (context shared across CTAs). */
    ncclGinResourceSharingMode sm = (!ctxmap && (int)gridDim.x <= nctx)
        ? NCCL_GIN_RESOURCE_SHARING_CTA : NCCL_GIN_RESOURCE_SHARING_GPU;
    ncclGin gin{dc, ctx, sm};
    ncclTeam world = ncclTeamWorld(dc);
    size_t off = slot_base + (size_t)gtid * stride;
    /* GDAKI is compiled with SKIP_AVAILABILITY_CHECK: put() never checks SQ
     * space, so an unbounded post loop wraps the ring and the NIC executes
     * only the tail (observed: ~97% of slots stale, "rates" past the NIC
     * ceiling). Bound in-flight with a double-buffered flush window: at most
     * 2*flush_every unacked puts per thread. flush_every is sized on the
     * host so that threads_per_context * 2 * flush_every <= ginQueueDepth. */
    /* disc 0: double-buffered flush windows (flush_every per thread).
     * disc 1: plain loop; the put's default credit check is the back-pressure
     *         (ncclGinOptFlagsMaySkipCreditCheck is NOT passed), one flush at
     *         the end -- the ibgda_bench discipline.
     * disc 2: as 1, plus doorbell aggregation: all but every 16th put pass
     *         ncclGinOptFlagsAggregateRequests (SKIP_DB_RINGING); the 16th
     *         and the final flush ring for the batch -- GDAKI's db batching. */
    ncclGinRequest_t reqs2[2]; int rp = 0, nflush = 0;
    if (!gtid) clk_begin(clk);
    for (int i = 0; i < iters; ++i) {
        uint32_t fl = (disc == 2 && ((i + 1) % 16 != 0) && (i + 1 != iters))
                          ? ncclGinOptFlagsAggregateRequests : ncclGinOptFlagsDefault;
        int p = cycle > 0 ? (mype + 1 + (i + gtid) % cycle) % npes : peer;
        if (use_pv)
            gin.putValue<uint64_t>(world, p, win, off, 0xA5A5A5A5A5A5A5A5ull,
                                   ncclGin_None{}, ncclCoopThread{});
        else
            gin.put(world, p, win, off, win, src_off + off, (size_t)bytes,
                    ncclGin_None{}, ncclGin_None{}, ncclCoopThread{}, ncclGin_None{},
                    cuda::thread_scope_thread, cuda::thread_scope_device, fl);
        if (disc == 0 && (i + 1) % flush_every == 0) {
            gin.flushAsync(world, peer, &reqs2[rp], ncclCoopThread{});
            if (++nflush >= 2) gin.wait(reqs2[rp ^ 1], ncclCoopThread{});
            rp ^= 1;
        }
    }
    if (cycle > 0) {
        for (int j = 1; j <= cycle; ++j) {
            ncclGinRequest_t req;
            int p = (mype + j) % npes;
            gin.flushAsync(world, p, &req, ncclCoopThread{});
            gin.wait(req, ncclCoopThread{});
        }
    } else {
        ncclGinRequest_t req;
        gin.flushAsync(world, peer, &req, ncclCoopThread{});
        gin.wait(req, ncclCoopThread{});
    }
    if (nflush >= 1) gin.wait(reqs2[rp ^ 1], ncclCoopThread{});
    if (!gtid) clk_end(clk);
}

/* v3: background load for latload. 64 puts + flush per round until *stop
 * (mapped host memory); counts posts so the offered load is reported.
 * CTA b uses context b % nctx_bg.                                         */
__global__ void k_bgload(struct ncclDevComm dc, ncclWindow_t win, int peer,
                         int bytes, int nctx_bg, size_t stride, size_t src_off,
                         volatile int *stop, unsigned long long *posts,
                         int chunk /* bounded as in k_msgrate */, int disc,
                         unsigned int *started /* SEC43 §1, mapped host */,
                         unsigned long long *live_posts /* SEC43 §2, mapped host */,
                         int pace_ns /* SEC43 §4, 0 = unpaced */,
                         int probe_shares_context /* a separate probe kernel uses a load context */)
{
    int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    int ctx = nctx_bg > 0 ? (blockIdx.x % nctx_bg) : 0;
    /* A context used by the concurrently running probe is shared beyond
     * this CTA even when only one background CTA runs. In that case both
     * the probe and background must use GPU-wide resource sharing. */
    ncclGinResourceSharingMode sm = (!probe_shares_context && (int)gridDim.x <= nctx_bg)
        ? NCCL_GIN_RESOURCE_SHARING_CTA : NCCL_GIN_RESOURCE_SHARING_GPU;
    ncclGin gin{dc, ctx, sm};
    ncclTeam world = ncclTeamWorld(dc);
    size_t off = (size_t)gtid * stride;
    unsigned long long n = 0;
    while (!*stop) {
        /* disc 2: aggregate doorbells within the chunk (every 16th put and
         * the round-ending flushAsync ring); rounds stay bounded, so the
         * msgrate livelock hazard does not apply here. */
        for (int k = 0; k < chunk; ++k) {
            uint32_t fl = (disc == 2 && ((k + 1) % 16 != 0) && (k + 1 != chunk))
                              ? ncclGinOptFlagsAggregateRequests : ncclGinOptFlagsDefault;
            gin.put(world, peer, win, off, win, src_off + off, (size_t)bytes,
                    ncclGin_None{}, ncclGin_None{}, ncclCoopThread{}, ncclGin_None{},
                    cuda::thread_scope_thread, cuda::thread_scope_device, fl);
            if (pace_ns > 0) __nanosleep((unsigned)pace_ns);   /* SEC43 §4 */
        }
        n += chunk;
        ncclGinRequest_t req;
        gin.flushAsync(world, peer, &req, ncclCoopThread{});
        gin.wait(req, ncclCoopThread{});
        /* SEC43 §1: this CTA is "started" once thread 0 has completed its
         * first batch. §2: carried count after EVERY completed batch, warp-
         * aggregated to one host atomic per converged group: each thread
         * executes __activemask() exactly once per batch and belongs to
         * exactly that mask, whose leader adds popc(mask)*chunk -- exact. */
        if (n == (unsigned long long)chunk && threadIdx.x == 0) atomicAdd(started, 1u);
        {
            unsigned m = __activemask();
            if ((threadIdx.x & 31u) == (unsigned)(__ffs(m) - 1))
                atomicAdd(live_posts, (unsigned long long)__popc(m) * (unsigned long long)chunk);
        }
    }
    atomicAdd(posts, n);
}

/* v3: rtt probe on a chosen context (latload). Same as k_rtt_init/resp but
 * the context index is a parameter and the ping slot sits above the load
 * slots (probe_off) so the probe never touches the background's bytes.   */
__global__ void k_rtt_init_ctx(struct ncclDevComm dc, ncclWindow_t win, int peer,
                               int ctx, size_t probe_off, int iters,
                               uint64_t *out, uint64_t *clk, int gpu_scope)
{
    if (blockIdx.x || threadIdx.x) return;
    /* --probe-scope gpu: the probe shares its context with background CTAs
     * (GPU-scope pushers), so it must declare GPU-wide sharing too
     *. */
    ncclGin gin{dc, ctx, gpu_scope ? NCCL_GIN_RESOURCE_SHARING_GPU : NCCL_GIN_RESOURCE_SHARING_THREAD};
    ncclTeam world = ncclTeamWorld(dc);
    clk_begin(clk);
    for (int i = 1; i <= iters; ++i) {
        uint64_t a = gtime_ns();
        gin.putValue<uint64_t>(world, peer, win, probe_off, (uint64_t)i,
                               ncclGin_WeakSignalInc{SIG_PING}, ncclCoopThread{});
        gin.waitSignal(ncclCoopThread{}, SIG_PING, (uint64_t)i);
        if (out) out[i - 1] = gtime_ns() - a;
    }
    clk_end(clk);
}
__global__ void k_rtt_resp_ctx(struct ncclDevComm dc, ncclWindow_t win, int peer,
                               int ctx, size_t probe_off, int iters,
                               long long resp_delay_ns, uint64_t *clk, int gpu_scope)
{
    if (blockIdx.x || threadIdx.x) return;
    ncclGin gin{dc, ctx, gpu_scope ? NCCL_GIN_RESOURCE_SHARING_GPU : NCCL_GIN_RESOURCE_SHARING_THREAD};
    ncclTeam world = ncclTeamWorld(dc);
    clk_begin(clk);
    for (int i = 1; i <= iters; ++i) {
        gin.waitSignal(ncclCoopThread{}, SIG_PING, (uint64_t)i);
        if (resp_delay_ns > 0) {
            uint64_t t0 = gtime_ns();
            while (gtime_ns() - t0 < (uint64_t)resp_delay_ns) {}
        }
        gin.putValue<uint64_t>(world, peer, win, probe_off, (uint64_t)i,
                               ncclGin_WeakSignalInc{SIG_PING}, ncclCoopThread{});
    }
    clk_end(clk);
}

struct Stats { uint64_t mn, p10, p50, p90, p99, p999, mx; double mean; };
static Stats summarize(std::vector<uint64_t> v)
{
    Stats s{};
    if (v.empty()) return s;
    double sum = 0; for (uint64_t x : v) sum += (double)x;
    s.mean = sum / v.size();
    std::sort(v.begin(), v.end());
    auto q = [&](double p) { return v[std::min(v.size() - 1, (size_t)(v.size() * p))]; };
    s.mn = v.front(); s.mx = v.back();
    s.p10 = q(0.10); s.p50 = q(0.50); s.p90 = q(0.90); s.p99 = q(0.99); s.p999 = q(0.999);
    return s;
}

int main(int argc, char **argv)
{
    std::string mode = "putc", dump, probe_ctx = "other", probe_scope = "thread";
    int bytes = 8, iters = 2000, warmup = 200, boost_ms = 0, header = 0, use_pv = 0;
    int ctas = 1, threads = 1, contexts = 1, bg_ctas = 0, bg_threads = 256;
    int gin_disc = 0;
   /* 0 flush-windows | 1 plain(credit check) | 2 db-aggregated */
    int gin_ctxmap = 0;   /* --ctxmap cta|thread */
    int lat_ctx = 0;    /* context for the single-thread latency kernels (ctx0 is
                         * ~10 us slower than a private ctx; see 2026-09-01 control) */
    int hostbuf = 0;   /* window in pinned host memory: fallback for nodes
                          without peermem/dmabuf (NIC cannot reach GPU mem) */
    long long resp_delay_ns = 0; /* rtt/latload responder holds each reply */
    int buggy_reset = 0; /* reproduce the ctx0-only reset */
    int bg_settle_ms = 50;   /* SEC43 §1: sleep after all bg CTAs started */
    int bg_pace_ns = 0;      /* SEC43 §4: __nanosleep between background puts */
    int allow_oversub = 0;
    int cycle_peers = 0;    /* --cycle-peers K: ring successors 1..K (needs > 2 ranks) */
    int drivers = -1;       /* --drivers D: ranks < D drive (0 = all); -1 = legacy rank 0 */
    int queue_depth = 0;    /* --queue-depth: ginQueueDepth override */   /* SEC43 §3: accepted for runner uniformity; the
                              * oversubscription exit is N/A for GIN (bounded
                              * bg_chunk keeps in-flight <= ginQueueDepth) */
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { return std::string(argv[++i]); };
        if      (a == "--mode")       mode = nx();
        else if (a == "--bytes")      bytes = atoi(nx().c_str());
        else if (a == "--iters")      iters = atoi(nx().c_str());
        else if (a == "--warmup")     warmup = atoi(nx().c_str());
        else if (a == "--boost-ms")   boost_ms = atoi(nx().c_str());
        else if (a == "--putvalue")   use_pv = 1;
        else if (a == "--dump")       dump = nx();
        else if (a == "--header")     header = 1;
        else if (a == "--ctas")       ctas = atoi(nx().c_str());
        else if (a == "--threads")    threads = atoi(nx().c_str());
        else if (a == "--contexts")   contexts = atoi(nx().c_str());
        else if (a == "--disc")       gin_disc = atoi(nx().c_str());
        else if (a == "--ctxmap")     gin_ctxmap = (nx() == "thread");
        else if (a == "--lat-ctx")    lat_ctx = atoi(nx().c_str());
        else if (a == "--bg-ctas")    bg_ctas = atoi(nx().c_str());
        else if (a == "--bg-threads") bg_threads = atoi(nx().c_str());
        else if (a == "--probe-ctx")  probe_ctx = nx();
        else if (a == "--probe-scope") probe_scope = nx();
        else if (a == "--hostbuf")    hostbuf = 1;
        else if (a == "--resp-delay-ns") resp_delay_ns = atoll(nx().c_str());
        else if (a == "--buggy-reset") buggy_reset = 1;
        else if (a == "--bg-settle-ms") bg_settle_ms = atoi(nx().c_str());
        else if (a == "--bg-pace-ns")  bg_pace_ns = atoi(nx().c_str());
        else if (a == "--allow-oversub") allow_oversub = 1;
        else if (a == "--cycle-peers") cycle_peers = atoi(nx().c_str());
        else if (a == "--drivers")     drivers = atoi(nx().c_str());
        else if (a == "--queue-depth") queue_depth = atoi(nx().c_str());
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (use_pv && bytes != 8) { fprintf(stderr, "--putvalue is 8 B only\n"); return 2; }
    const int is_msgrate = (mode == "msgrate");
    const int is_latload = (mode == "latload");
    /* Slots: one per submitter thread (msgrate) or per background thread
     * (latload) plus one probe slot; stride >= bytes, 8 B aligned. */
    const size_t stride = (size_t)((bytes + 7) / 8) * 8 < 64 ? 64 : (size_t)((bytes + 7) / 8) * 8;
    MPI_Init(&argc, &argv);
    int rank, nranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);
    if (cycle_peers > 0 && (nranks < 2 || cycle_peers > nranks - 1 || !is_msgrate)) {
        if (!rank) fprintf(stderr, "--cycle-peers needs msgrate and 1 <= K <= nranks-1\n");
        MPI_Finalize(); return 1;
    }
    /* cycling: slots per (driver, thread) on every rank */
    const size_t nslots = is_msgrate ? (size_t)(cycle_peers > 0 ? nranks : 1) * ctas * threads
                        : is_latload ? (size_t)bg_ctas * bg_threads + 1 : 1;
    if (nslots * stride > SRC_OFF) {
        SRC_OFF = (nslots * stride + 4095) / 4096 * 4096;
        WIN_BYTES = 2 * SRC_OFF;
    }
    if (bytes > (int)SRC_OFF) { fprintf(stderr, "bytes > %zu\n", SRC_OFF); return 2; }
    const size_t probe_off = is_latload ? (size_t)bg_ctas * bg_threads * stride : 0;

    if (nranks != 2 && cycle_peers == 0) { if (!rank) fprintf(stderr, "need exactly 2 ranks (or --cycle-peers)\n"); MPI_Finalize(); return 1; }

    MPI_Comm shm; MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shm);
    int lrank = 0; MPI_Comm_rank(shm, &lrank);
    int ndev = 0; CUDACHECK(cudaGetDeviceCount(&ndev));
    CUDACHECK(cudaSetDevice(ndev > 0 ? lrank % ndev : 0));

    ncclUniqueId id;
    if (!rank) NCCLCHECK(ncclGetUniqueId(&id));
    MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
    ncclComm_t comm;
    NCCLCHECK(ncclCommInitRank(&comm, nranks, id, rank));

    /* Engagement gate: this run counts only if the GIN backend is what we
     * asked for. GDAKI = 3, proxy = 2 (core.h:168). */
    ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
    NCCLCHECK(ncclCommQueryProperties(comm, &props));
    const char *want = getenv("NCCL_GIN_TYPE");
    if (!props.deviceApiSupport || props.ginType == NCCL_GIN_TYPE_NONE) {
        fprintf(stderr, "[gin_bench] rank %d: no device API / GIN (ginType=%d)\n",
                rank, (int)props.ginType);
        MPI_Abort(MPI_COMM_WORLD, 3);
    }
    fprintf(stderr, "[gin_bench] rank %d ginType=%d (want %s) deviceApi=%d\n",
            rank, (int)props.ginType, want ? want : "auto", props.deviceApiSupport);

    void *buf = nullptr;
    if (hostbuf) {
        CUDACHECK(cudaHostAlloc(&buf, WIN_BYTES, cudaHostAllocMapped));
        memset(buf, 0, WIN_BYTES);
        memset((char *)buf + SRC_OFF, 0xA5, WIN_BYTES - SRC_OFF);
    } else {
        NCCLCHECK(ncclMemAlloc(&buf, WIN_BYTES));
        CUDACHECK(cudaMemset(buf, 0, WIN_BYTES));
        CUDACHECK(cudaMemset((char *)buf + SRC_OFF, 0xA5, WIN_BYTES - SRC_OFF));
    }
    ncclWindow_t win;
    NCCLCHECK(ncclCommWindowRegister(comm, buf, WIN_BYTES, &win, NCCL_WIN_COLL_SYMMETRIC));

    ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    reqs.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
    reqs.ginContextCount = contexts; /* 1 QP per peer per context (v2: 1).
                                        VERIFY the upper bound accepted by
                                        ncclDevCommCreate for GDAKI (E3 wants
                                        up to 64 = one context per CTA). */
    reqs.ginSignalCount = 2;
    reqs.ginCounterCount = 1;      /* required: allocates GDAKI companion QPs */
    reqs.ginQueueDepth = queue_depth > 0 ? queue_depth : GIN_QUEUE_DEPTH; /* v3: room for many-submitter msgrate windows */
    reqs.worldGinBarrierCount = 1;
    ncclDevComm devComm;
    NCCLCHECK(ncclDevCommCreate(comm, &reqs, &devComm));
    fprintf(stderr, "[gin_bench] rank %d ginContextCount=%d ginConnectionCount=%d\n",
            rank, devComm.ginContextCount, devComm.ginConnectionCount);

    int peer = cycle_peers > 0 ? (rank + 1) % nranks : 1 - rank;
    const int driver = cycle_peers > 0 ? (drivers == 0 ? 1 : (drivers > 0 ? rank < drivers : rank == 0))
                                       : (rank == 0);
    const size_t slot_base = cycle_peers > 0 ? (size_t)rank * ctas * threads * stride : 0;
    if (cycle_peers > 0) gin_disc = 1;
    const int is_rtt = (mode == "rtt");

    uint64_t *d_out = nullptr, *d_clk = nullptr;
    CUDACHECK(cudaMalloc(&d_out, sizeof(uint64_t) * iters));
    CUDACHECK(cudaMemset(d_out, 0, sizeof(uint64_t) * iters));   /* msgrate writes no samples */
    CUDACHECK(cudaMalloc(&d_clk, sizeof(uint64_t) * 2));
    CUDACHECK(cudaMemset(d_clk, 0, sizeof(uint64_t) * 2));

    if (boost_ms > 0) {
        float *sink = nullptr; CUDACHECK(cudaMalloc(&sink, sizeof(float)));
        int nsm = 0; CUDACHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
        k_boost<<<nsm * 2, 256>>>((uint64_t)boost_ms * 1000000ull, sink);
        CUDACHECK(cudaDeviceSynchronize());
        CUDACHECK(cudaFree(sink));
    }

    const int nctx = devComm.ginContextCount;
    const int reset_nctx = buggy_reset ? 1 : nctx;
    const int probe_ctx_idx = (probe_ctx == "same" || nctx < 2) ? 0 : nctx - 1;
    /* Background CTAs use contexts [0, nctx_bg); "other" keeps the last one
     * for the probe. */
    const int nctx_bg = (probe_ctx == "same" || nctx < 2) ? nctx : nctx - 1;

    /* SEC43 §3 geometry. GIN: CTA b -> context b % nctx_bg (per-cta map), so
     * producers_per_queue = bg_threads * ceil(bg_ctas/nctx_bg) (+1 when the
     * probe's context is one the background uses); queues = contexts the
     * background actually covers; queue_slots = ginQueueDepth. msgrate rows
     * carry the analogous submitter geometry. Zeros for the other modes. */
    const int bg_cpc = (bg_ctas + nctx_bg - 1) / (nctx_bg > 0 ? nctx_bg : 1);
    const int bg_tpc = bg_threads * (bg_cpc > 0 ? bg_cpc : 1);
    int geom_ppq = 0, geom_queues = 0, geom_slots = 0, geom_probe_q = -1;
    if (is_latload) {
        geom_ppq = bg_ctas > 0 ? bg_tpc + (probe_ctx_idx < nctx_bg ? 1 : 0) : 1;
        geom_queues = std::min(bg_ctas, nctx_bg);
        geom_slots = GIN_QUEUE_DEPTH;
        geom_probe_q = probe_ctx_idx;
    } else if (is_msgrate) {
        int cpc = (ctas + nctx - 1) / (nctx > 0 ? nctx : 1);
        geom_ppq = threads * (cpc > 0 ? cpc : 1);
        geom_queues = std::min(ctas, nctx);
        geom_slots = GIN_QUEUE_DEPTH;
    }
    if (!rank)
        fprintf(stderr, "[bench] GEOM producers_per_queue=%d queues=%d queue_slots=%d "
                        "probe_queue=%d bg_map=per-cta allow_oversub=%d\n",
                geom_ppq, geom_queues, geom_slots, geom_probe_q, allow_oversub);

    /* reset (both ranks) -> barrier -> launch. Repeated for warmup and the
     * measured run so signal/counter targets are absolute in both. */
    auto launch = [&](int n, uint64_t *out, uint64_t *clk, cudaStream_t s) {
        if (is_rtt) {
            if (driver) k_rtt_init<<<1, 1, 0, s>>>(devComm, win, peer, n, out, clk);
            else        k_rtt_resp<<<1, 1, 0, s>>>(devComm, win, peer, n, resp_delay_ns, clk);
        } else if (is_latload) {
            if (driver) k_rtt_init_ctx<<<1, 1, 0, s>>>(devComm, win, peer, probe_ctx_idx, probe_off, n, out, clk, probe_scope == "gpu");
            else        k_rtt_resp_ctx<<<1, 1, 0, s>>>(devComm, win, peer, probe_ctx_idx, probe_off, n, resp_delay_ns, clk, probe_scope == "gpu");
        } else if (driver) {
            if      (mode == "issue")    k_issue<<<1, 1, 0, s>>>(devComm, win, peer, bytes, n, use_pv, SRC_OFF, out, clk, lat_ctx);
            else if (mode == "putc")     k_putc<<<1, 1, 0, s>>>(devComm, win, peer, bytes, n, use_pv, SRC_OFF, out, clk, lat_ctx);
            else if (mode == "putc_ctr") k_putc_ctr<<<1, 1, 0, s>>>(devComm, win, peer, bytes, n, use_pv, SRC_OFF, out, clk, lat_ctx);
            else if (is_msgrate) {
                /* threads sharing one context = threads * ceil(ctas/nctx);
                 * keep threads_per_ctx * 2 * flush_every <= ginQueueDepth. */
                int ctas_per_ctx = (ctas + nctx - 1) / (nctx > 0 ? nctx : 1);
                int tpc = threads * (ctas_per_ctx > 0 ? ctas_per_ctx : 1);
                int fe = 8192 / (2 * tpc); if (fe < 1) fe = 1; if (fe > 64) fe = 64;
                if (gin_ctxmap) { tpc = (ctas * threads + nctx - 1) / (nctx > 0 ? nctx : 1);
                                  fe = 8192 / (2 * (tpc > 0 ? tpc : 1)); if (fe < 1) fe = 1; if (fe > 64) fe = 64; }
                k_msgrate<<<ctas, threads, 0, s>>>(devComm, win, peer, bytes, n, use_pv, nctx, stride, SRC_OFF, clk, fe, gin_disc, gin_ctxmap,
                                                   rank, nranks, cycle_peers, slot_base);
            }
            else { fprintf(stderr, "unknown mode %s\n", mode.c_str()); MPI_Abort(MPI_COMM_WORLD, 2); }
        }
    };
    auto phase = [&](int n, uint64_t *out, uint64_t *clk) {
        k_reset<<<1, 1>>>(devComm, reset_nctx);
        CUDACHECK(cudaDeviceSynchronize());
        MPI_Barrier(MPI_COMM_WORLD);
        launch(n, out, clk, 0);
        CUDACHECK(cudaDeviceSynchronize());
        MPI_Barrier(MPI_COMM_WORLD);
    };

    if (is_msgrate) gb200_queue_state(devComm,nctx,peer,rank,"before-warmup");
    phase(warmup, nullptr, nullptr);
    if (is_msgrate) gb200_queue_state(devComm,nctx,peer,rank,"after-warmup");
    if (is_msgrate) {
        std::vector<unsigned long long> stage_zero(131072*4,0);
        CUDACHECK(cudaMemcpyToSymbol(gb200_stage_ns,stage_zero.data(),stage_zero.size()*sizeof(stage_zero[0])));
        std::vector<unsigned long long> zero(131072,0);
        CUDACHECK(cudaMemcpyToSymbol(gb200_db_attempt,zero.data(),zero.size()*sizeof(zero[0])));
        CUDACHECK(cudaMemcpyToSymbol(gb200_db_actual,zero.data(),zero.size()*sizeof(zero[0])));
    }
    cudaEvent_t e0, e1;
    CUDACHECK(cudaEventCreate(&e0)); CUDACHECK(cudaEventCreate(&e1));
    float ms = 0.f, bg_ms = 0.f;
    unsigned long long bg_posts = 0;
    double bg_win_mmps = 0.0, bg_peer_win_mmps = 0.0;   /* SEC43 §2 */
    {
        k_reset<<<1, 1>>>(devComm, reset_nctx);
        CUDACHECK(cudaDeviceSynchronize());
        MPI_Barrier(MPI_COMM_WORLD);
        if (is_latload) {
            /* Probe and load on separate streams: the probe's issue path is
             * contended with the load, never serialised behind it. Both ranks
             * drive load (symmetric) so the responder side is loaded too. */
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
            if (bg_ctas > 0) {
                CUDACHECK(cudaEventRecord(b0, s_bg));
                int bg_chunk = 8192 / (2 * bg_tpc); if (bg_chunk < 1) bg_chunk = 1; if (bg_chunk > 64) bg_chunk = 64;
                const int k_bgload_probe_shares_context = probe_ctx_idx < nctx_bg;
                if (k_bgload_probe_shares_context && probe_scope != "gpu") {
                    fprintf(stderr, "[gin_bench] shared background/probe context requires --probe-scope gpu\n");
                    MPI_Abort(MPI_COMM_WORLD, 2);
                }
                auto t_launch = clk_t::now();
                k_bgload<<<bg_ctas, bg_threads, 0, s_bg>>>(devComm, win, peer, bytes, nctx_bg,
                                                           stride, SRC_OFF, d_stop, d_posts, bg_chunk,
                                                           gin_disc, d_started, d_live, bg_pace_ns,
                                                           k_bgload_probe_shares_context);
                /* SEC43 §1: wait until every background CTA has completed its
                 * first batch (bounded), then settle. */
                while (*(volatile unsigned int *)h_started < (unsigned)bg_ctas) {
                    if (ms_since(t_launch) > 30000.0) {
                        fprintf(stderr, "[bench] BGREADY timeout ctas=%d started=%u after 30 s\n",
                                bg_ctas, *(volatile unsigned int *)h_started);
                        fflush(stderr);
                        MPI_Abort(MPI_COMM_WORLD, 4);
                    }
                    usleep(20);
                }
                double t_ready_ms = ms_since(t_launch);
                fprintf(stderr, "[bench] BGREADY ctas=%d settle_ms=%d t_ready_ms=%.3f\n",
                        bg_ctas, bg_settle_ms, t_ready_ms);
                if (bg_settle_ms > 0) usleep((useconds_t)bg_settle_ms * 1000);
            }
            /* SEC43 §1: both ranks meet here (bg_ctas is identical on both);
             * absent with --bg-ctas 0 so the unloaded path is unchanged. */
            if (bg_ctas > 0) MPI_Barrier(MPI_COMM_WORLD);
            /* SEC43 §2: window = [probe launch, probe stream synced]. */
            const unsigned long long P0 = *(volatile unsigned long long *)h_live;
            const auto T0 = clk_t::now();
            CUDACHECK(cudaEventRecord(e0, s_probe));
            launch(iters, d_out, d_clk, s_probe);
            CUDACHECK(cudaEventRecord(e1, s_probe));
            CUDACHECK(cudaStreamSynchronize(s_probe));
            const unsigned long long P1 = *(volatile unsigned long long *)h_live;
            const double win_ms = ms_since(T0);
            if (driver) CUDACHECK(cudaEventElapsedTime(&ms, e0, e1));
            if (bg_ctas > 0) {
                *h_stop = 1;
                CUDACHECK(cudaEventRecord(b1, s_bg));
                CUDACHECK(cudaStreamSynchronize(s_bg));
                CUDACHECK(cudaEventElapsedTime(&bg_ms, b0, b1));
                CUDACHECK(cudaMemcpy(&bg_posts, d_posts, sizeof(bg_posts), cudaMemcpyDeviceToHost));
                bg_win_mmps = win_ms > 0.0 ? (double)(P1 - P0) / (win_ms * 1e3) : 0.0;
                fprintf(stderr, "[bench] WIN pe=%d bg_win_mmps=%.4f posts_win=%llu win_ms=%.3f "
                                "bg_mmps=%.4f posts_total=%llu bg_ms=%.3f pace_ns=%d\n",
                        rank, bg_win_mmps, P1 - P0, win_ms,
                        bg_ms > 0.f ? (double)bg_posts / (bg_ms * 1e3) : 0.0, bg_posts,
                        (double)bg_ms, bg_pace_ns);
            }
            CUDACHECK(cudaDeviceSynchronize());
            /* SEC43 §2: exchange the windowed rate so rank 0 can print both. */
            {
                std::vector<double> all(nranks, 0.0);
                MPI_Allgather(&bg_win_mmps, 1, MPI_DOUBLE, all.data(), 1, MPI_DOUBLE, MPI_COMM_WORLD);
                bg_peer_win_mmps = all[peer];
            }
            CUDACHECK(cudaFreeHost(h_started));
            CUDACHECK(cudaFreeHost(h_live));
        } else {
            CUDACHECK(cudaEventRecord(e0));
            launch(iters, d_out, d_clk, 0);
            CUDACHECK(cudaEventRecord(e1));
            CUDACHECK(cudaDeviceSynchronize());
            if (driver) CUDACHECK(cudaEventElapsedTime(&ms, e0, e1));
        }
        MPI_Barrier(MPI_COMM_WORLD);
    }

    if (is_msgrate) gb200_queue_state(devComm,nctx,peer,rank,"after-measurement");

    if (is_msgrate && driver) {
        std::vector<unsigned long long> attempts(131072),actual(131072);
        CUDACHECK(cudaMemcpyFromSymbol(attempts.data(),gb200_db_attempt,attempts.size()*sizeof(attempts[0])));
        CUDACHECK(cudaMemcpyFromSymbol(actual.data(),gb200_db_actual,actual.size()*sizeof(actual[0])));
        std::vector<unsigned long long> stage_times(131072*4);
        CUDACHECK(cudaMemcpyFromSymbol(stage_times.data(),gb200_stage_ns,stage_times.size()*sizeof(stage_times[0])));
        unsigned long long st[4]={0};
        for(int t=0;t<ctas*threads;t++)for(int j=0;j<4;j++)st[j]+=stage_times[t*4+j];
        fprintf(stderr,"[gb200-stages] reserve_ns=%llu ready_ns=%llu lock_ns=%llu submit_ns=%llu\n",st[0],st[1],st[2],st[3]);
        unsigned long long total_attempts=0,total_actual=0;
        for (int b=0;b<ctas;b++) {
            unsigned long long a=0,r=0;
            for(int t=0;t<threads;t++){a+=attempts[b*threads+t];r+=actual[b*threads+t];}
            total_attempts+=a; total_actual+=r;
            fprintf(stderr,"[gb200-db] cta=%d attempts=%llu actual=%llu\n",b,a,r);
        }
        fprintf(stderr,"[gb200-db-total] attempts=%llu actual=%llu mmio_writes=%llu\n",total_attempts,total_actual,2*total_actual);
    }

    /* Post-run state audit: per-context signal +
     * counter values and both kernels' wall time. For rtt/latload the probe
     * ctx signal must be exactly `iters` on both ranks; higher = stale
     * accumulation (short-circuited waits). Initiator wall far below the
     * responder's = pipelining. */
    {
        uint64_t *d_st = nullptr;
        std::vector<uint64_t> st(2 * nctx);
        CUDACHECK(cudaMalloc(&d_st, sizeof(uint64_t) * 2 * nctx));
        k_read_state<<<1, 1>>>(devComm, nctx, d_st);
        CUDACHECK(cudaDeviceSynchronize());
        CUDACHECK(cudaMemcpy(st.data(), d_st, sizeof(uint64_t) * 2 * nctx, cudaMemcpyDeviceToHost));
        CUDACHECK(cudaFree(d_st));
        fprintf(stderr, "[gin_bench] SIGSTATE pe=%d iters=%d warmup=%d", rank, iters, warmup);
        for (int c = 0; c < nctx; ++c)
            fprintf(stderr, " ctx%d.sig=%llu ctx%d.ctr=%llu", c,
                    (unsigned long long)st[2 * c], c, (unsigned long long)st[2 * c + 1]);
        fprintf(stderr, "\n");
        if (is_rtt || is_latload) {
            uint64_t wclk[2] = {0, 0};
            CUDACHECK(cudaMemcpy(wclk, d_clk, sizeof(wclk), cudaMemcpyDeviceToHost));
            fprintf(stderr, "[gin_bench] WALL pe=%d role=%s kernel_ms=%.3f resp_delay_ns=%lld\n",
                    rank, driver ? "init" : "resp", (double)wclk[1] / 1e6, resp_delay_ns);
        }
    }

    if (driver) {
        std::vector<uint64_t> h(iters);
        CUDACHECK(cudaMemcpy(h.data(), d_out, sizeof(uint64_t) * iters, cudaMemcpyDeviceToHost));
        Stats st = summarize(h);
        if (!dump.empty()) {
            FILE *f = fopen(dump.c_str(), "w");
            if (f) { for (uint64_t x : h) fprintf(f, "%llu\n", (unsigned long long)x); fclose(f); }
        }
        uint64_t clk[2] = {0, 0};
        CUDACHECK(cudaMemcpy(clk, d_clk, sizeof(clk), cudaMemcpyDeviceToHost));
        double sm_mhz = clk[1] ? (double)clk[0] * 1000.0 / (double)clk[1] : 0.0;
        char host[64]; gethostname(host, sizeof host);
        const char *HDR =
            "mode,host,transport,bytes,ctas,threads,iters,msgs,ms,mmps,gbps,p50_ns,p99_ns,pe,"
            "sm_mhz,min_ns,p10_ns,p90_ns,p999_ns,max_ns,mean_ns,p50_first_ns,bg_ctas,bg_mmps"
            /* SEC43 §3: appended, in this order */
            ",bg_win_mmps,bg_peer_win_mmps,producers_per_queue,queues,queue_slots";
        if (header) printf("%s\n", HDR);
        const long msgs = is_msgrate ? (long)iters * ctas * threads : iters;
        const int  out_ctas = is_msgrate ? ctas : 1, out_thr = is_msgrate ? threads : 1;
        double mmps = msgs / (ms * 1e3), gbps = (double)msgs * bytes / (ms * 1e6);
        double bg_mmps = (bg_ms > 0.f) ? (double)bg_posts / (bg_ms * 1e3) : 0.0;
        /* transport column: gin_gdaki / gin_proxy from the engaged type. */
        const char *tr = (props.ginType == 3) ? "gin_gdaki" : "gin_proxy";
        printf("gin_%s%s,%s,%s,%d,%d,%d,%d,%ld,%.4f,%.4f,%.4f,%llu,%llu,%d,"
               "%.1f,%llu,%llu,%llu,%llu,%llu,%.1f,0,%d,%.4f,%.4f,%.4f,%d,%d,%d\n",
               mode.c_str(), use_pv ? "_pv" : "", host, tr, bytes, out_ctas, out_thr,
               iters, msgs, ms, mmps, gbps,
               (unsigned long long)st.p50, (unsigned long long)st.p99, rank, sm_mhz,
               (unsigned long long)st.mn, (unsigned long long)st.p10,
               (unsigned long long)st.p90, (unsigned long long)st.p999,
               (unsigned long long)st.mx, st.mean, bg_ctas, bg_mmps,
               bg_win_mmps, bg_peer_win_mmps, geom_ppq, geom_queues, geom_slots);
        fprintf(stderr, "[gin_bench] probe_scope=%s\n", probe_scope.c_str());
        fprintf(stderr, "[gin_bench] contexts=%d probe_ctx=%d nctx_bg=%d\n",
                nctx, probe_ctx_idx, nctx_bg);
        fflush(stdout);
    }

    /* Validation: the target's dst word/bytes must hold the payload.
     * SEC43 §7: a mismatch on either rank makes the process exit 3. */
    long bad_any = 0;
    {
        int checked = !driver || is_rtt || is_latload || cycle_peers > 0;   /* rtt/latload: both sides receive */
        long bad = 0;
        if (checked) {
            std::vector<char> h(SRC_OFF);
            CUDACHECK(cudaMemcpy(h.data(), buf, h.size(), cudaMemcpyDeviceToHost));
            long total = 0;
            if (is_rtt || is_latload) {
                uint64_t v; memcpy(&v, h.data() + probe_off, 8);
                total = 1;
                if (v != (uint64_t)iters) ++bad;
                /* latload: background slots on the target hold the pattern */
                if (is_latload && !driver)
                    for (size_t s = 0; s < (size_t)bg_ctas * bg_threads; ++s)
                        for (int b = 0; b < bytes; ++b) { ++total; if (h[s * stride + b] != (char)0xA5) ++bad; }
            } else if (is_msgrate && cycle_peers > 0) {
                /* slots of every driver d whose ring (d+1..d+K) covers me */
                for (int d = 0; d < nranks; ++d) {
                    int drv = drivers == 0 ? 1 : (drivers > 0 ? d < drivers : d == 0);
                    int dist = ((rank - d) % nranks + nranks) % nranks;
                    if (!drv || dist < 1 || dist > cycle_peers) continue;
                    for (size_t s = 0; s < (size_t)ctas * threads; ++s)
                        for (int b = 0; b < bytes; ++b) { ++total; if (h[((size_t)d * ctas * threads + s) * stride + b] != (char)0xA5) ++bad; }
                }
            } else if (is_msgrate) {
                for (size_t s = 0; s < (size_t)ctas * threads; ++s)
                    for (int b = 0; b < bytes; ++b) { ++total; if (h[s * stride + b] != (char)0xA5) ++bad; }
            } else if (use_pv) {
                uint64_t v; memcpy(&v, h.data(), 8);
                total = 1;
                if (v != 0xA5A5A5A5A5A5A5A5ull) ++bad;
            } else {
                for (int b = 0; b < bytes; ++b) { ++total; if (h[b] != (char)0xA5) ++bad; }
            }
            fprintf(stderr, "[gin_bench] VALIDATE mode=%s pe=%d checked=%ld mismatched=%ld\n",
                    mode.c_str(), rank, total, bad);
        }
        MPI_Allreduce(&bad, &bad_any, 1, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    NCCLCHECK(ncclDevCommDestroy(comm, &devComm));
    NCCLCHECK(ncclCommWindowDeregister(comm, win));
    NCCLCHECK(ncclMemFree(buf));
    NCCLCHECK(ncclCommFinalize(comm));
    NCCLCHECK(ncclCommDestroy(comm));
    MPI_Finalize();
    return bad_any > 0 ? 3 : 0;
}
