/* regcost_bench -- the resident cost of carrying the GPU network path.
 *
 * Successor to occ_bench.cu (kept for provenance of the old axis5b data).
 * The question: what does a compute kernel pay, at rest, for having
 * GPU-initiated communication compiled into it -- registers, spills,
 * occupancy, and finally throughput -- as a function of the kernel's own
 * baseline register pressure?
 *
 * Baseline pressure comes from genuinely live values, not --maxrregcount:
 * NLIVE floats seeded from runtime data, carried through a loop of runtime
 * trip count (loop-carried dependence, so the compiler can neither fold nor
 * rematerialize them), consumed once before the network call (store) and
 * once after it (an FMA against a value loaded after the call), so all
 * NLIVE values stay live across the communication code.
 *
 * Axes (one binary per implementation/build; see capture_static.sh):
 *   WORK  0=COMPUTE (FMA spin on the live array)
 *         1=STREAM  (grid-stride triad; the live array held across it)
 *         2=PERSIST (persistent shape: grid = SMs x max resident blocks,
 *                    work items pulled off a global counter)
 *   NET   0=none  1=dormant (put+quiet behind a runtime-false branch)
 *         2=live put, one per CTA, NO completion in-kernel (drained after
 *           the timed region by a separate kernel; the old 40-57% "cost"
 *           was the quiet wait, not the put)
 *         3=live put + in-kernel quiet (labeled: includes completion)
 *   NLIVE compile-time list; actual registers are read back at runtime with
 *         cudaFuncGetAttributes (under -rdc the per-TU ptxas view excludes
 *         the linked call graph) and everything is plotted against that.
 *
 * Achieved occupancy is measured in-kernel (%smid + atomic high-water mark
 * per SM): ncu is not permitted on this cluster (ERR_NVGPUCTRPERM probe,
 * Gate 0), and the built-in counter has no such dependency.
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <cuda_runtime.h>

#ifndef BUILD_TAG
#define BUILD_TAG "untagged"
#endif

#if defined(IMPL_NVSHMEM)
#include <mpi.h>
#include <nvshmem.h>
#include <nvshmemx.h>
#define IMPL_NAME "nvshmem"
#elif defined(IMPL_MGDA)
#include "mgda_device.cuh" /* header-only device path: the inlined floor */
#define IMPL_NAME "mgda"
#elif defined(IMPL_GIN)
#include <mpi.h>
#include <nccl.h>
#include <nccl_device.h>
#define IMPL_NAME "gin"
#define NCCLCHECK(x)                                                           \
    do {                                                                       \
        ncclResult_t r = (x);                                                  \
        if (r != ncclSuccess) {                                                \
            fprintf(stderr, "[regcost] NCCL %s:%d %s -> %d\n", __FILE__,       \
                    __LINE__, #x, (int)r);                                     \
            exit(1);                                                           \
        }                                                                      \
    } while (0)
/* window layout: [0, GIN_SRC_OFF) put destinations, one 128 B slot per CTA;
 * [GIN_SRC_OFF, ...) sources. Sized for grid_max = 8 x SMs CTAs. */
static const size_t GIN_SRC_OFF = 256 * 1024;
static const size_t GIN_WIN_BYTES = 512 * 1024;
#else
#error "define IMPL_NVSHMEM, IMPL_MGDA, or IMPL_GIN"
#endif

#define CUDACHECK(x)                                                           \
    do {                                                                       \
        cudaError_t e = (x);                                                   \
        if (e != cudaSuccess) {                                                \
            fprintf(stderr, "[regcost] CUDA %s:%d %s -> %s\n", __FILE__,       \
                    __LINE__, #x, cudaGetErrorString(e));                      \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

/* ---------------- network seam ---------------- */
/* One put per CTA into a CTA-private 128 B slot, exactly occ_bench's shape.
 * The seam is three functions so every implementation contributes the same
 * source lines to the kernel body and the difference is what they compile to. */
struct NetArgs {
    char *rdst, *rsrc; /* symmetric (NVSHMEM) or dummy (mgda/gin) */
    int bytes, peer;
#if defined(IMPL_MGDA)
    mgda_qp_t *qps; /* one per CTA; may be null while the path is dormant */
#elif defined(IMPL_GIN)
    ncclDevComm dc;
    ncclWindow_t win;
#endif
};

#if defined(IMPL_NVSHMEM)
__device__ __forceinline__ void net_put(const NetArgs &na)
{
    nvshmem_putmem_nbi(na.rdst + blockIdx.x * 128, na.rsrc + blockIdx.x * 128,
                       na.bytes, na.peer);
}
__device__ __forceinline__ void net_quiet(const NetArgs &) { nvshmem_quiet(); }
#elif defined(IMPL_MGDA)
__device__ __forceinline__ void net_put(const NetArgs &na)
{
    mgda_qp_t *qp = &na.qps[blockIdx.x];
    uint32_t pi = qp->sq_pi, idx = pi;
    pi += mgda_nbb(qp);
    mgda_write_wqe(qp, idx, na.bytes, 0, 0, true, 0);
    mgda_ring(qp, pi, idx, 0);
    qp->sq_pi = pi;
}
__device__ __forceinline__ void net_quiet(const NetArgs &) {} /* completion is
    per-QP; the dormant/live-CQ mgda legs are static-table only */
#elif defined(IMPL_GIN)
__device__ __forceinline__ void net_put(const NetArgs &na)
{
    ncclGin gin{na.dc, 0, NCCL_GIN_RESOURCE_SHARING_GPU};
    ncclTeam world = ncclTeamWorld(na.dc);
    gin.put(world, na.peer, na.win, (size_t)blockIdx.x * 128, na.win,
            GIN_SRC_OFF + (size_t)blockIdx.x * 128, (size_t)na.bytes,
            ncclGin_None{}, ncclGin_None{}, ncclCoopThread{});
}
__device__ __forceinline__ void net_quiet(const NetArgs &na)
{
    ncclGin gin{na.dc, 0, NCCL_GIN_RESOURCE_SHARING_GPU};
    ncclTeam world = ncclTeamWorld(na.dc);
    ncclGinRequest_t req;
    gin.flushAsync(world, na.peer, &req, ncclCoopThread{});
    gin.wait(req, ncclCoopThread{});
}
#endif

/* N_LIVE posting op: issue without waiting for completion. For NVSHMEM and
 * mini-gda the nonblocking put already rings the doorbell. GIN stages WQEs
 * per thread and only guarantees the doorbell at a flush by that thread --
 * a CTA that exits without flushing leaves its put unposted (validated
 * empirically: ~1% of slots land without this). flushAsync posts without
 * waiting, the GIN analog of put_nbi's doorbell. */
__device__ __forceinline__ void net_post(const NetArgs &na)
{
    net_put(na);
#if defined(IMPL_GIN)
    ncclGin gin{na.dc, 0, NCCL_GIN_RESOURCE_SHARING_GPU};
    ncclTeam world = ncclTeamWorld(na.dc);
    ncclGinRequest_t req;
    gin.flushAsync(world, na.peer, &req, ncclCoopThread{});
#endif
}

/* ---------------- regseam (--mode seam): library arms ----------------------
 * NVSHMEM: put_nbi per post (the QP is
 * chosen by the library from NVSHMEM_IBGDA_NUM_RC_PER_PE), wait = PE-wide
 * quiet. GDAKI: put + flushAsync per post on context cta % SEAM_GIN_NCTX
 * (GPU sharing), wait = gin.wait on that flush request. */
#if !defined(IMPL_MGDA) && !defined(SEAM_V2)
#define SEAM_GIN_NCTX 32     /* default; --seam-gin-nctx overrides at runtime */
static int g_seam_gin_nctx = SEAM_GIN_NCTX;
struct SeamNet {
    char* rdst; char* rsrc;   /* NVSHMEM symmetric regions */
    int bytes; uint32_t stride; int peer;
#if defined(IMPL_GIN)
    ncclDevComm dc; ncclWindow_t win; int nctx; uint64_t src_off; ncclGinRequest_t* reqs;
#endif
    __device__ __forceinline__ void post(int cta, int ev, uint32_t& spins, uint64_t&) const
    {
        const size_t off = ((size_t)cta * 16 + ev) * stride;
#if defined(IMPL_NVSHMEM)
        nvshmem_putmem_nbi(rdst + off, rsrc + off, (size_t)bytes, peer);
#else
        ncclGin gin{dc, cta % nctx, NCCL_GIN_RESOURCE_SHARING_GPU};
        ncclTeam world = ncclTeamWorld(dc);
        gin.put(world, peer, win, off, win, src_off + off, (size_t)bytes,
                ncclGin_None{}, ncclGin_None{}, ncclCoopThread{});
        ncclGinRequest_t req;
        gin.flushAsync(world, peer, &req, ncclCoopThread{});
        reqs[cta] = req;
#endif
        (void)spins;
    }
    __device__ __forceinline__ void wait(int cta, int) const
    {
#if defined(IMPL_NVSHMEM)
        nvshmem_quiet();
#else
        ncclGin gin{dc, cta % nctx, NCCL_GIN_RESOURCE_SHARING_GPU};
        gin.wait(reqs[cta], ncclCoopThread{});
#endif
    }
};
#include "regseam.cuh"
#if defined(IMPL_NVSHMEM)
__global__ void k_seam_drain_lib() { nvshmem_quiet(); }
#else
__global__ void k_seam_drain_lib(ncclDevComm dc, int peer)
{
    ncclGin gin{dc, (int)blockIdx.x, NCCL_GIN_RESOURCE_SHARING_GPU};
    ncclTeam world = ncclTeamWorld(dc);
    ncclGinRequest_t req;
    gin.flushAsync(world, peer, &req, ncclCoopThread{});
    gin.wait(req, ncclCoopThread{});
}
#endif

static void seam_mode(SeamHost& H, int peer, int driver
#if defined(IMPL_GIN)
                      , ncclDevComm dc, ncclWindow_t win, void* gin_buf
#endif
                      )
{
    const size_t region = seam_region_bytes(H.grid, seam_max_bytes(H));
    SeamNet net{};
    net.bytes = 8; net.stride = 64; net.peer = peer;
    void *dst_local, *src_local;
#if defined(IMPL_NVSHMEM)
    char* rdst = (char*)nvshmem_malloc(region);
    char* rsrc = (char*)nvshmem_malloc(region);
    if (!rdst || !rsrc) { fprintf(stderr, "[seam] nvshmem_malloc(%zu) failed\n", region); nvshmem_global_exit(1); }
    CUDACHECK(cudaMemset(rdst, 0, region));
    CUDACHECK(cudaMemset(rsrc, 0, region));
    net.rdst = rdst; net.rsrc = rsrc;
    dst_local = rdst; src_local = rsrc;
    H.impl = "nvshmem";
    H.notes = std::string("put_nbi;wait=quiet(PE-wide);rc_per_pe=") +
              (getenv("NVSHMEM_IBGDA_NUM_RC_PER_PE") ? getenv("NVSHMEM_IBGDA_NUM_RC_PER_PE") : "default");
#else
    ncclGinRequest_t* d_reqs;
    CUDACHECK(cudaMalloc(&d_reqs, sizeof(ncclGinRequest_t) * H.grid));
    CUDACHECK(cudaMemset(d_reqs, 0, sizeof(ncclGinRequest_t) * H.grid));
    net.dc = dc; net.win = win; net.nctx = g_seam_gin_nctx; net.src_off = region; net.reqs = d_reqs;
    dst_local = gin_buf; src_local = (char*)gin_buf + region;
    H.impl = "gin";
    H.notes = "gdaki put+flushAsync per post;wait=gin.wait(flush);ctx=cta%" + std::to_string(g_seam_gin_nctx) + ";gpu_sharing;qdepth=8192";
#endif
    H.build = BUILD_TAG; H.driver = driver;
    H.barrier = [&]() { CUDACHECK(cudaDeviceSynchronize()); MPI_Barrier(MPI_COMM_WORLD); };
    H.allreduce_min = [&](int v) { int o = v; MPI_Allreduce(&v, &o, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD); return o; };
    H.set_cell = [&](int bytes, int) { net.bytes = bytes; net.stride = seam_stride(bytes); };
    H.drain = [&]() {
#if defined(IMPL_NVSHMEM)
        k_seam_drain_lib<<<1, 1>>>();
#else
        k_seam_drain_lib<<<g_seam_gin_nctx, 1>>>(dc, peer);
#endif
        CUDACHECK(cudaDeviceSynchronize());
        CUDACHECK(cudaGetLastError());
    };
    H.stamp_src = [&](uint64_t s, int bytes) { seam_fill_src(src_local, H.grid, bytes, s); };
    H.check_dst = [&](uint64_t s, int bytes, int nev) {
        const long bad = seam_count_bad(dst_local, H.grid, nev, bytes, s);
        if (bad) fprintf(stderr, "[seam] %s VALIDATE bytes=%d mismatched=%ld\n", IMPL_NAME, bytes, bad);
        return bad == 0 ? 1 : 0;
    };
#if defined(IMPL_NVSHMEM)
    H.iters_bound = nullptr;   /* put_nbi waits for SQ space itself */
#else
    /* GDAKI never checks SQ space: keep (warmup drained) iters*grid/nctx*nev
     * under half the 8192-deep queue per context. */
    H.iters_bound = [&](int nev, int) {
        return nev ? (int)(4096ull * g_seam_gin_nctx / ((uint64_t)H.grid * nev)) : H.iters;
    };
#endif
    std::vector<SeamKern> K = SEAM_ALL_KERNS;
    seam_run(H, K, net, stdout);
#if defined(IMPL_NVSHMEM)
    nvshmem_barrier_all();
    nvshmem_free(rdst);
    nvshmem_free(rsrc);
#else
    CUDACHECK(cudaFree(d_reqs));
#endif
}
#endif /* !IMPL_MGDA */

/* ---------------- sec432 seam (--mode seam, -DSEAM_V2): library arms --------
 * The regseam library arms above with slot-addressed posts (sec432/seamv2.cuh).
 * NVSHMEM put_nbi, wait = PE-wide quiet; GDAKI put + flushAsync on context
 * cta % nctx, wait = gin.wait on that flush request (the flush request stays
 * in both sending states). Producer/consumer case: NVSHMEM only.          */
#if !defined(IMPL_MGDA) && defined(SEAM_V2)
#define SEAM_GIN_NCTX 32
static int g_seam_gin_nctx = SEAM_GIN_NCTX;
struct SeamNet {
    char* rdst; char* rsrc;
    int bytes; uint32_t stride; int peer;
#if defined(IMPL_GIN)
    ncclDevComm dc; ncclWindow_t win; int nctx; uint64_t src_off; ncclGinRequest_t* reqs;
#endif
    __device__ __forceinline__ void post(int cta, uint64_t slot, uint32_t& spins, uint64_t&) const
    {
        const size_t off = (size_t)slot * stride;
#if defined(IMPL_NVSHMEM)
        nvshmem_putmem_nbi(rdst + off, rsrc + off, (size_t)bytes, peer);
#else
        ncclGin gin{dc, cta % nctx, NCCL_GIN_RESOURCE_SHARING_GPU};
        ncclTeam world = ncclTeamWorld(dc);
        gin.put(world, peer, win, off, win, src_off + off, (size_t)bytes,
                ncclGin_None{}, ncclGin_None{}, ncclCoopThread{});
        ncclGinRequest_t req;
        gin.flushAsync(world, peer, &req, ncclCoopThread{});
        reqs[cta] = req;
#endif
        (void)spins;
    }
    __device__ __forceinline__ void wait(int cta, uint64_t) const
    {
#if defined(IMPL_NVSHMEM)
        nvshmem_quiet();
#else
        ncclGin gin{dc, cta % nctx, NCCL_GIN_RESOURCE_SHARING_GPU};
        gin.wait(reqs[cta], ncclCoopThread{});
#endif
    }
};
#include "sec432/seamv2.cuh"
#if defined(IMPL_NVSHMEM)
__global__ void k_seam_drain_lib() { nvshmem_quiet(); }
#else
__global__ void k_seam_drain_lib(ncclDevComm dc, int peer)
{
    ncclGin gin{dc, (int)blockIdx.x, NCCL_GIN_RESOURCE_SHARING_GPU};
    ncclTeam world = ncclTeamWorld(dc);
    ncclGinRequest_t req;
    gin.flushAsync(world, peer, &req, ncclCoopThread{});
    gin.wait(req, ncclCoopThread{});
}
#endif

static void seam_mode(SeamHost& H, int peer, int driver
#if defined(IMPL_GIN)
                      , ncclDevComm dc, ncclWindow_t win, void* gin_buf
#endif
                      )
{
    const int rank = driver ? 0 : 1;
    const size_t region = seam_region_bytes_host(H);
    SeamNet net{};
    net.bytes = 8; net.stride = 64; net.peer = peer;
    void *dst_local, *src_local;
#if defined(IMPL_NVSHMEM)
    char* rdst = (char*)nvshmem_malloc(region);
    char* rsrc = (char*)nvshmem_malloc(region);
    if (!rdst || !rsrc) { fprintf(stderr, "[seam2] nvshmem_malloc(%zu) failed\n", region); nvshmem_global_exit(1); }
    CUDACHECK(cudaMemset(rdst, 0, region));
    CUDACHECK(cudaMemset(rsrc, 0, region));
    net.rdst = rdst; net.rsrc = rsrc;
    dst_local = rdst; src_local = rsrc;
    H.impl = "nvshmem";
    H.notes = std::string("put_nbi;wait=quiet(PE-wide);rc_per_pe=") +
              (getenv("NVSHMEM_IBGDA_NUM_RC_PER_PE") ? getenv("NVSHMEM_IBGDA_NUM_RC_PER_PE") : "default");
#else
    ncclGinRequest_t* d_reqs;
    CUDACHECK(cudaMalloc(&d_reqs, sizeof(ncclGinRequest_t) * H.grid));
    CUDACHECK(cudaMemset(d_reqs, 0, sizeof(ncclGinRequest_t) * H.grid));
    CUDACHECK(cudaMemset(gin_buf, 0, 2 * region));
    net.dc = dc; net.win = win; net.nctx = g_seam_gin_nctx; net.src_off = region; net.reqs = d_reqs;
    dst_local = gin_buf; src_local = (char*)gin_buf + region;
    H.impl = "gin";
    H.notes = "gdaki put+flushAsync per post;wait=gin.wait(flush);ctx=cta%" + std::to_string(g_seam_gin_nctx) + ";gpu_sharing;qdepth=8192";
#endif
    static char btag[64];
    snprintf(btag, sizeof btag, "%s-%s", BUILD_TAG, SEAM_OPT_TAG);
    H.build = btag; H.driver = driver;
    H.barrier = [&]() { CUDACHECK(cudaDeviceSynchronize()); MPI_Barrier(MPI_COMM_WORLD); };
    H.allreduce_min = [&](int v) { int o = v; MPI_Allreduce(&v, &o, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD); return o; };
    H.allgather_u64 = [&](const uint64_t* in, uint64_t* o, int n) {
        MPI_Allgather(in, n, MPI_UINT64_T, o, n, MPI_UINT64_T, MPI_COMM_WORLD);
    };
    H.set_cell = [&](int, int) {};
    H.drain_launch = [&]() {
#if defined(IMPL_NVSHMEM)
        k_seam_drain_lib<<<1, 1>>>();
#else
        k_seam_drain_lib<<<g_seam_gin_nctx, 1>>>(dc, peer);
#endif
    };
    H.drain_finish = [&]() { CUDACHECK(cudaDeviceSynchronize()); CUDACHECK(cudaGetLastError()); };
    H.stamp_src = [&](uint32_t s, int bytes, int reps, int nev) { seam2_fill_src(src_local, H.grid, bytes, reps, nev, s); };
    H.check_dst = [&](uint32_t s, int bytes, int reps, int nev, long long* b, long long* p, long long* c) {
        seam2_check_dst(dst_local, H.grid, bytes, reps, nev, s, b, p, c);
    };
#if defined(IMPL_NVSHMEM)
    H.iters_bound = nullptr;   /* put_nbi waits for SQ space itself */
#else
    /* GDAKI never checks SQ space: keep iters*grid/nctx*nev under half the
     * 8192-deep queue per context (drained before every batch). */
    H.iters_bound = [&](int nev, int) {
        return nev ? (int)(4096ull * g_seam_gin_nctx / ((uint64_t)H.grid * nev)) : H.iters;
    };
#endif
    if (H.pc) {
#if defined(IMPL_NVSHMEM)
        H.pc_src = (uint64_t*)rsrc; H.pc_dst = (uint64_t*)rdst;
        H.pc_drain = [&]() { k_seam_drain_lib<<<1, 1>>>(); CUDACHECK(cudaDeviceSynchronize()); CUDACHECK(cudaGetLastError()); };
        seam2_pc_run<8>(H, net, rank, stdout);
#else
        fprintf(stderr, "[seam2] producer/consumer case is offered for NVSHMEM and mini-gda only\n");
        exit(2);
#endif
    } else {
        std::vector<SeamKern2> K = SEAM2_KERNS;
        seam2_run(H, K, net, stdout);
    }
#if defined(IMPL_NVSHMEM)
    nvshmem_barrier_all();
    nvshmem_free(rdst);
    nvshmem_free(rsrc);
#else
    CUDACHECK(cudaFree(d_reqs));
#endif
}
#endif /* SEAM_V2 */

/* ---------------- pressure generator ---------------- */
template <int NLIVE> struct Pressure {
    float acc[NLIVE];
    __device__ __forceinline__ void init(const float *seed, int tid)
    {
#pragma unroll
        for (int j = 0; j < NLIVE; ++j) acc[j] = seed[(tid + j) & 1023];
    }
    /* Loop-carried FMA chain of runtime trip count: the compiler must keep
     * all NLIVE values in registers (or spill them) for the whole loop. */
    __device__ __forceinline__ void spin(float s, float t, int rounds)
    {
        for (int r = 0; r < rounds; ++r)
#pragma unroll
            for (int j = 0; j < NLIVE; ++j) acc[j] = fmaf(acc[j], s, t);
    }
    __device__ __forceinline__ float reduce() const
    {
        float v = 0.f;
#pragma unroll
        for (int j = 0; j < NLIVE; ++j) v += acc[j];
        return v;
    }
    /* Post-net touch: nv is loaded after the network call, so every acc[j]
     * must survive it. */
    __device__ __forceinline__ void touch(float nv, float t)
    {
#pragma unroll
        for (int j = 0; j < NLIVE; ++j) acc[j] = fmaf(acc[j], nv, t);
    }
};

/* ---------------- achieved-occupancy counter ---------------- */
#define MAX_SM 256
__device__ int g_occ_cur[MAX_SM];
__device__ int g_occ_max[MAX_SM];
__device__ __forceinline__ uint32_t smid()
{
    uint32_t r;
    asm("mov.u32 %0, %%smid;" : "=r"(r));
    return r;
}

struct KArgs {
    const float *seed;
    float *out;
    float s, t;
    int pre_rounds;  /* pressure-establishing spin, small */
    int work_rounds; /* COMPUTE workload size */
    float *ta;
    const float *tb, *tc; /* STREAM triad: ta[i] = tb[i] + s*tc[i] */
    size_t n;
    unsigned long long *work_ctr; /* PERSIST */
    unsigned long long work_items;
    NetArgs na;
    int never; /* runtime 0: arms the dormant branch */
};

enum { W_COMPUTE = 0, W_STREAM = 1, W_PERSIST = 2 };
enum { N_NONE = 0, N_DORMANT = 1, N_LIVE = 2, N_LIVECQ = 3 };

template <int NLIVE, int WORK, int NET> __global__ void k_regcost(KArgs a)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t sm = smid() % MAX_SM;
    if (threadIdx.x == 0) {
        int c = atomicAdd(&g_occ_cur[sm], 1) + 1;
        atomicMax(&g_occ_max[sm], c);
    }
    __syncthreads();

    Pressure<NLIVE> p;
    p.init(a.seed, tid);
    p.spin(a.s, a.t, a.pre_rounds);

    float chk = 0.f;
    if (WORK == W_COMPUTE) {
        p.spin(a.s, a.t, a.work_rounds);
    } else if (WORK == W_STREAM) {
        for (size_t i = tid; i < a.n; i += (size_t)gridDim.x * blockDim.x) {
            float v = a.tb[i] + a.s * a.tc[i];
            a.ta[i] = v;
            chk += v;
        }
    } else { /* W_PERSIST */
        for (;;) {
            unsigned long long it = atomicAdd(a.work_ctr, 1ull);
            if (it >= a.work_items) break;
            float x = a.seed[it & 1023];
            for (int r = 0; r < a.work_rounds; ++r) x = fmaf(x, a.s, a.t);
            chk += x;
        }
    }
    /* Consume the live values once before the network code: anchors the
     * pressure loop on this side of the call. */
    a.out[tid] = p.reduce() + chk;

    if (NET == N_DORMANT) {
        if (a.never) {
            if (threadIdx.x == 0) {
                net_put(a.na);
                net_quiet(a.na);
            }
        }
    } else if (NET == N_LIVE) {
        if (threadIdx.x == 0) net_post(a.na); /* post, no completion wait */
    } else if (NET == N_LIVECQ) {
        if (threadIdx.x == 0) {
            net_put(a.na);
            net_quiet(a.na);
        }
    }

    /* Loaded after the network call (opaque call under RDC; volatile-asm
     * stores when inlined), so the whole live array must cross it. */
    float nv = *(volatile const float *)a.seed;
    p.touch(nv, a.t);
    a.out[tid] += p.reduce();

    __syncthreads();
    if (threadIdx.x == 0) atomicSub(&g_occ_cur[sm], 1);
}

#if defined(IMPL_NVSHMEM) || defined(IMPL_GIN)
__global__ void k_drain(NetArgs na) { net_quiet(na); }
__global__ void k_stamp(char *rsrc, int nslots, unsigned char v)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nslots * 128) rsrc[i] = v;
}
#endif

/* ---------------- instantiation registry ---------------- */
typedef void (*kfn_t)(KArgs);
struct Kern {
    int nlive, work, net;
    kfn_t fn;
};

/* Full pressure grid for COMPUTE; a shorter one for STREAM/PERSIST to bound
 * compile time (REGCOST_SMALL_GRID shrinks further if it ever bites). */
#define NLIVE_FULL(X)                                                          \
    X(8) X(16) X(24) X(32) X(48) X(64) X(80) X(96) X(128) X(160) X(192) X(224)
#define NLIVE_SHORT(X) X(16) X(48) X(96) X(128) X(160) X(224)
#ifdef REGCOST_SMALL_GRID
#undef NLIVE_FULL
#define NLIVE_FULL(X) X(16) X(48) X(96) X(160) X(224)
#endif

static Kern g_kerns[512];
static int g_nkerns = 0;
static void reg(int nlive, int work, int net, kfn_t fn)
{
    g_kerns[g_nkerns++] = {nlive, work, net, fn};
}
static void build_registry()
{
#define ROW(NL, W, N) reg(NL, W, N, (kfn_t)k_regcost<NL, W, N>);
#define C_ROWS(NL)                                                             \
    ROW(NL, W_COMPUTE, N_NONE)                                                 \
    ROW(NL, W_COMPUTE, N_DORMANT)                                              \
    ROW(NL, W_COMPUTE, N_LIVE)                                                 \
    ROW(NL, W_COMPUTE, N_LIVECQ)
#define S_ROWS(NL)                                                             \
    ROW(NL, W_STREAM, N_NONE)                                                  \
    ROW(NL, W_STREAM, N_DORMANT)                                               \
    ROW(NL, W_STREAM, N_LIVE)                                                  \
    ROW(NL, W_PERSIST, N_NONE)                                                 \
    ROW(NL, W_PERSIST, N_DORMANT)                                              \
    ROW(NL, W_PERSIST, N_LIVE)
    NLIVE_FULL(C_ROWS)
    NLIVE_SHORT(S_ROWS)
#undef ROW
}

static const char *work_name(int w)
{
    return w == W_COMPUTE ? "compute" : w == W_STREAM ? "stream" : "persist";
}
static const char *net_name(int n)
{
    return n == N_NONE     ? "none"
           : n == N_DORMANT ? "dormant"
           : n == N_LIVE    ? "live"
                            : "livecq";
}

int main(int argc, char **argv)
{
    std::string mode = "attrs"; /* attrs | run | seam */
#if !defined(IMPL_MGDA)
    SeamHost H;                 /* --seam-* (regseam.cuh) */
#endif
    size_t n = 1 << 26;
    int iters = 20, bytes = 8, tpb = 256, pre_rounds = 8, work_rounds = 20000;
    int only_work = -1, only_net = -1, only_nlive = -1;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { return std::string(argv[++i]); };
        if (a == "--mode") mode = nx();
        else if (a == "--n") n = strtoull(nx().c_str(), nullptr, 0);
        else if (a == "--iters") iters = atoi(nx().c_str());
        else if (a == "--bytes") bytes = atoi(nx().c_str());
        else if (a == "--tpb") tpb = atoi(nx().c_str());
        else if (a == "--work-rounds") work_rounds = atoi(nx().c_str());
        else if (a == "--work") only_work = atoi(nx().c_str());
        else if (a == "--net") only_net = atoi(nx().c_str());
        else if (a == "--nlive") only_nlive = atoi(nx().c_str());
#if !defined(IMPL_MGDA)
        else if (a == "--seam-gin-nctx") g_seam_gin_nctx = atoi(nx().c_str());
        else if (a.rfind("--seam-", 0) == 0) {
            std::string v = nx();
            if (!seam_parse(H, a, v)) { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
        }
#endif
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    build_registry();

    int mype = 0, peer = 0, driver = 1;
#if defined(IMPL_NVSHMEM)
    int npes = 1;
    if (mode == "run" || mode == "seam") {
        MPI_Init(&argc, &argv);
        MPI_Comm shmcomm;
        int local_rank = 0, ndev = 0;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0,
                            MPI_INFO_NULL, &shmcomm);
        MPI_Comm_rank(shmcomm, &local_rank);
        CUDACHECK(cudaGetDeviceCount(&ndev));
        CUDACHECK(cudaSetDevice(ndev > 0 ? local_rank % ndev : 0));
        MPI_Comm comm = MPI_COMM_WORLD;
        nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
        attr.mpi_comm = &comm;
        nvshmemx_init_attr(NVSHMEMX_INIT_WITH_MPI_COMM, &attr);
        mype = nvshmem_my_pe();
        npes = nvshmem_n_pes();
        if (npes < 2) {
            if (!mype) fprintf(stderr, "run mode needs >= 2 PEs\n");
            nvshmem_finalize();
            MPI_Finalize();
            return 1;
        }
        peer = (mype + 1) % npes;
        driver = (mype % 2 == 0);
    }
#elif defined(IMPL_GIN)
    ncclComm_t gin_comm = nullptr;
    void *gin_buf = nullptr;
    ncclWindow_t gin_win{};
    ncclDevComm gin_devcomm{};
    size_t gin_win_bytes = GIN_WIN_BYTES;
    if (mode == "seam") gin_win_bytes = 2 * seam_region_bytes(H.grid, seam_max_bytes(H));
    if (mode == "run" || mode == "seam") {
        MPI_Init(&argc, &argv);
        int rank = 0, nranks = 1;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &nranks);
        if (nranks != 2) {
            if (!rank) fprintf(stderr, "run mode needs exactly 2 ranks\n");
            MPI_Finalize();
            return 1;
        }
        MPI_Comm shm;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0,
                            MPI_INFO_NULL, &shm);
        int lrank = 0, ndev = 0;
        MPI_Comm_rank(shm, &lrank);
        CUDACHECK(cudaGetDeviceCount(&ndev));
        CUDACHECK(cudaSetDevice(ndev > 0 ? lrank % ndev : 0));
        ncclUniqueId id;
        if (!rank) NCCLCHECK(ncclGetUniqueId(&id));
        MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
        NCCLCHECK(ncclCommInitRank(&gin_comm, nranks, id, rank));
        /* engagement gate, as gin_bench: this run counts only on GIN */
        ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
        NCCLCHECK(ncclCommQueryProperties(gin_comm, &props));
        if (!props.deviceApiSupport || props.ginType == NCCL_GIN_TYPE_NONE) {
            fprintf(stderr, "[regcost] rank %d: no device API / GIN "
                            "(ginType=%d)\n", rank, (int)props.ginType);
            MPI_Abort(MPI_COMM_WORLD, 3);
        }
        fprintf(stderr, "[regcost] rank %d ginType=%d deviceApi=%d\n", rank,
                (int)props.ginType, props.deviceApiSupport);
        NCCLCHECK(ncclMemAlloc(&gin_buf, gin_win_bytes));
        CUDACHECK(cudaMemset(gin_buf, 0, gin_win_bytes));
        if (mode == "run")
            CUDACHECK(cudaMemset((char *)gin_buf + GIN_SRC_OFF, 0xA5,
                                 GIN_WIN_BYTES - GIN_SRC_OFF));
        NCCLCHECK(ncclCommWindowRegister(gin_comm, gin_buf, gin_win_bytes,
                                         &gin_win, NCCL_WIN_COLL_SYMMETRIC));
        ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
        reqs.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
        reqs.ginContextCount = (mode == "seam") ? g_seam_gin_nctx : 1;
        reqs.ginSignalCount = 2;
        reqs.ginCounterCount = 1;
        reqs.ginQueueDepth = 8192;
        reqs.worldGinBarrierCount = 1;
        NCCLCHECK(ncclDevCommCreate(gin_comm, &reqs, &gin_devcomm));
        mype = rank;
        peer = 1 - rank;
        driver = (rank == 0);
    }
#endif
    (void)mype;

    int nsm = 0;
    CUDACHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
    char host[64];
    gethostname(host, sizeof host);

    /* -------- attrs mode: the static story, no network, no second PE ----- */
    if (mode == "attrs") {
        printf("attrs,impl,build,host,work,net,nlive,tpb,regs,lmem_bytes,"
               "smem_bytes,cmem_bytes,blocks_theor\n");
        for (int k = 0; k < g_nkerns; ++k) {
            cudaFuncAttributes fa;
            CUDACHECK(cudaFuncGetAttributes(&fa, (const void *)g_kerns[k].fn));
            for (int t : {256, 512}) {
                int bl = 0;
                CUDACHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &bl, (const void *)g_kerns[k].fn, t, 0));
                printf("attrs,%s,%s,%s,%s,%s,%d,%d,%d,%zu,%zu,%zu,%d\n",
                       IMPL_NAME, BUILD_TAG, host, work_name(g_kerns[k].work),
                       net_name(g_kerns[k].net), g_kerns[k].nlive, t,
                       fa.numRegs, fa.localSizeBytes, fa.sharedSizeBytes,
                       fa.constSizeBytes, bl);
            }
        }
        fflush(stdout);
        return 0;
    }

    NetArgs na = {};
    if (mode == "seam") {
#if defined(IMPL_MGDA)
        fprintf(stderr, "seam mode: use mgda_bench_seam (mgda_host.cpp --mode seam)\n");
        return 2;
#elif defined(IMPL_NVSHMEM)
        seam_mode(H, peer, driver);
#else
        seam_mode(H, peer, driver, gin_devcomm, gin_win, gin_buf);
#endif
    } else {
    /* -------- run mode: the dynamic story ------------------------------- */
    float *seed, *out, *ta, *tb, *tc;
    unsigned long long *ctrs;
    CUDACHECK(cudaMalloc(&seed, 1024 * sizeof(float)));
    {
        float h[1024];
        for (int i = 0; i < 1024; ++i) h[i] = 1.0f + 1e-6f * i;
        CUDACHECK(cudaMemcpy(seed, h, sizeof h, cudaMemcpyHostToDevice));
    }
    CUDACHECK(cudaMalloc(&ta, n * sizeof(float)));
    CUDACHECK(cudaMalloc(&tb, n * sizeof(float)));
    CUDACHECK(cudaMalloc(&tc, n * sizeof(float)));
    CUDACHECK(cudaMemset(tb, 0, n * sizeof(float)));
    CUDACHECK(cudaMemset(tc, 0, n * sizeof(float)));
    CUDACHECK(cudaMalloc(&ctrs, (iters + 8) * sizeof(unsigned long long)));

    int grid_max = nsm * 8;
    CUDACHECK(cudaMalloc(&out, (size_t)grid_max * 1024 * sizeof(float)));

    na.bytes = bytes;
    na.peer = peer;
#if defined(IMPL_NVSHMEM)
    size_t rheap = (size_t)grid_max * 128 + 4096;
    na.rdst = (char *)nvshmem_malloc(rheap);
    na.rsrc = (char *)nvshmem_malloc(rheap);
    if (!na.rdst || !na.rsrc) {
        fprintf(stderr, "nvshmem_malloc failed\n");
        nvshmem_global_exit(1);
    }
    CUDACHECK(cudaMemset(na.rdst, 0, rheap));
    CUDACHECK(cudaMemset(na.rsrc, 0xA5, rheap));
#elif defined(IMPL_GIN)
    na.dc = gin_devcomm;
    na.win = gin_win;
    /* host-visible views of the window for stamping and validation; the
     * device path addresses the window by offset, not these pointers */
    na.rdst = (char *)gin_buf;
    na.rsrc = (char *)gin_buf + GIN_SRC_OFF;
#endif

    /* host-side barrier between configs and validation phases */
    auto net_host_barrier = [&]() {
#if defined(IMPL_NVSHMEM)
        nvshmem_barrier_all();
#elif defined(IMPL_GIN)
        MPI_Barrier(MPI_COMM_WORLD);
#endif
    };
    (void)net_host_barrier;

    cudaEvent_t e0, e1;
    CUDACHECK(cudaEventCreate(&e0));
    CUDACHECK(cudaEventCreate(&e1));

    if (driver)
        printf("run,impl,build,host,work,net,nlive,tpb,grid,regs,lmem_bytes,"
               "blocks_theor,blocks_achieved,ms,metric,valid\n");
    for (int k = 0; k < g_nkerns; ++k) {
        Kern &K = g_kerns[k];
        if (only_work >= 0 && K.work != only_work) continue;
        if (only_net >= 0 && K.net != only_net) continue;
        if (only_nlive >= 0 && K.nlive != only_nlive) continue;
#if defined(IMPL_MGDA)
        /* mini-gda's dynamic rows are compute-only and dormant: its live
         * footprint is a static-table quantity (capture_static.sh), and its
         * live timing is fig10/fig01 territory. No QP bring-up here. */
        if (K.net == N_LIVE || K.net == N_LIVECQ) continue;
#endif
        if (tpb != 256 && tpb != 512) {
            fprintf(stderr, "tpb must be 256 or 512\n");
            return 2;
        }

        cudaFuncAttributes fa;
        CUDACHECK(cudaFuncGetAttributes(&fa, (const void *)K.fn));
        int bl = 0;
        CUDACHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &bl, (const void *)K.fn, tpb, 0));
        if (bl == 0) {
            /* regs x tpb exceeds the register file: the kernel cannot launch
             * at this block size at all. That is a result, not an error. */
            if (driver) {
                printf("run,%s,%s,%s,%s,%s,%d,%d,0,%d,%zu,0,0,0,0,1\n",
                       IMPL_NAME, BUILD_TAG, host, work_name(K.work),
                       net_name(K.net), K.nlive, tpb, fa.numRegs,
                       fa.localSizeBytes);
                fflush(stdout);
            }
            continue;
        }
        /* PERSIST launches exactly the resident grid; others oversubscribe
         * by 8x so the in-kernel achieved-occupancy counter can observe the
         * full 8-blocks/SM ceiling of a 256-thread kernel. */
        int grid = (K.work == W_PERSIST) ? nsm * bl : nsm * 8;
        if (grid > grid_max) grid = grid_max;

        /* GDAKI's put never checks SQ space (SKIP_AVAILABILITY_CHECK, see
         * gin_bench k_msgrate): bound outstanding LIVE puts well under the
         * 8192-deep queue or the ring wraps and drops slots. */
        int iters_eff = iters;
#if defined(IMPL_GIN)
        if (K.net == N_LIVE) {
            iters_eff = 4096 / grid;
            if (iters_eff < 1) iters_eff = 1;
        }
#endif

        KArgs a = {};
        a.seed = seed;
        a.out = out;
        a.s = 0.999999f;
        a.t = 1e-7f;
        a.pre_rounds = pre_rounds;
        a.work_rounds = work_rounds;
        a.ta = ta;
        a.tb = tb;
        a.tc = tc;
        a.n = n;
        a.work_items = (unsigned long long)grid * 64;
        a.na = na;
        a.never = 0;

        net_host_barrier();
        float ms = 0.f;
        int achieved = 0, valid = 1;
        if (driver) {
            int zeros[MAX_SM] = {};
            CUDACHECK(cudaMemcpyToSymbol(g_occ_cur, zeros, sizeof zeros));
            CUDACHECK(cudaMemcpyToSymbol(g_occ_max, zeros, sizeof zeros));
            CUDACHECK(cudaMemset(ctrs, 0, (iters + 8) * sizeof(unsigned long long)));
            auto launch = [&](int i) {
                a.work_ctr = ctrs + (i % (iters + 8));
                K.fn<<<grid, tpb>>>(a);
            };
            for (int i = 0; i < 3; ++i) launch(i);
            CUDACHECK(cudaDeviceSynchronize());
            CUDACHECK(cudaGetLastError());
            CUDACHECK(cudaMemset(ctrs, 0, (iters + 8) * sizeof(unsigned long long)));
            CUDACHECK(cudaEventRecord(e0));
            for (int i = 0; i < iters_eff; ++i) launch(i);
            CUDACHECK(cudaEventRecord(e1));
            CUDACHECK(cudaDeviceSynchronize());
            CUDACHECK(cudaEventElapsedTime(&ms, e0, e1));
            ms /= iters_eff;
#if defined(IMPL_NVSHMEM) || defined(IMPL_GIN)
            if (K.net == N_LIVE || K.net == N_LIVECQ) {
                k_drain<<<1, 1>>>(na);
                CUDACHECK(cudaDeviceSynchronize());
            }
#endif
            int occ[MAX_SM];
            CUDACHECK(cudaMemcpyFromSymbol(occ, g_occ_max, sizeof occ));
            for (int s = 0; s < MAX_SM; ++s)
                if (occ[s] > achieved) achieved = occ[s];
        }

#if defined(IMPL_NVSHMEM) || defined(IMPL_GIN)
        /* Validation round, untimed: stamp the source, one launch, drain,
         * peer checks the landed bytes. Proves "live" was live. */
        if (K.net == N_LIVE || K.net == N_LIVECQ) {
            unsigned char stamp = (unsigned char)(0xC0 + (k & 0x3f));
            net_host_barrier();
            if (driver) {
                k_stamp<<<(grid * 128 + 255) / 256, 256>>>(na.rsrc, grid, stamp);
                CUDACHECK(cudaDeviceSynchronize());
                a.work_ctr = ctrs;
                CUDACHECK(cudaMemset(ctrs, 0, sizeof(unsigned long long)));
                K.fn<<<grid, tpb>>>(a);
                CUDACHECK(cudaDeviceSynchronize());
                k_drain<<<1, 1>>>(na);
                CUDACHECK(cudaDeviceSynchronize());
            }
            net_host_barrier();
            if (!driver) {
                /* this PE received the driver's puts */
                unsigned char *h = (unsigned char *)malloc((size_t)grid * 128);
                CUDACHECK(cudaMemcpy(h, na.rdst, (size_t)grid * 128,
                                     cudaMemcpyDeviceToHost));
                int bad = 0;
                for (int b = 0; b < grid; ++b)
                    for (int j = 0; j < bytes; ++j)
                        if (h[b * 128 + j] != stamp) bad++;
                free(h);
                valid = (bad == 0) ? 1 : 0;
                if (!valid)
                    fprintf(stderr, "[regcost] VALIDATION FAIL %s/%s nlive=%d "
                                    "bad=%d stamp=%02x\n",
                            work_name(K.work), net_name(K.net), K.nlive, bad,
                            stamp);
            }
            /* ship the verdict back to the driver row */
            int v = valid;
            MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_INT, MPI_MIN,
                          MPI_COMM_WORLD);
            valid = v;
            net_host_barrier();
        }
#endif

        if (driver) {
            double metric = 0;
            if (K.work == W_STREAM)
                metric = ms > 0 ? 3.0 * n * sizeof(float) / (ms * 1e6) : 0;
            else if (K.work == W_PERSIST)
                metric = ms > 0 ? a.work_items / (ms * 1e-3) : 0; /* items/s */
            else
                metric = ms > 0 ? (double)work_rounds * K.nlive / ms : 0;
            printf("run,%s,%s,%s,%s,%s,%d,%d,%d,%d,%zu,%d,%d,%.4f,%.2f,%d\n",
                   IMPL_NAME, BUILD_TAG, host, work_name(K.work),
                   net_name(K.net), K.nlive, tpb, grid, fa.numRegs,
                   fa.localSizeBytes, bl, achieved, ms, metric, valid);
            fflush(stdout);
        }
    }

    } /* run mode */

#if defined(IMPL_NVSHMEM)
    nvshmem_barrier_all();
    if (na.rdst) nvshmem_free(na.rdst);
    if (na.rsrc) nvshmem_free(na.rsrc);
    nvshmem_finalize();
    MPI_Finalize();
#elif defined(IMPL_GIN)
    MPI_Barrier(MPI_COMM_WORLD);
    NCCLCHECK(ncclDevCommDestroy(gin_comm, &gin_devcomm));
    NCCLCHECK(ncclCommWindowDeregister(gin_comm, gin_win));
    NCCLCHECK(ncclMemFree(gin_buf));
    NCCLCHECK(ncclCommFinalize(gin_comm));
    NCCLCHECK(ncclCommDestroy(gin_comm));
    MPI_Finalize();
#endif
    return 0;
}
