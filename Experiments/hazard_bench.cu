/* Axis 6b -- persistent-kernel consumer hazard.
 *
 * The producer publishes a payload and then a flag:
 *     putmem_nbi(payload) -> fence -> p(flag = seq)
 * The consumer spins on the flag and then reads the payload. The question is
 * whether the consumer's load ordering matters in practice on this hardware.
 * It plausibly does: PCIe relaxed ordering is ON here (and NVSHMEM sets
 * NVSHMEM_IB_ENABLE_RELAXED_ORDERING=1 in our base env), which permits the
 * small flag write to land ahead of the larger payload write even though the
 * fence orders their *issue*. A consumer using ld.relaxed can then observe the
 * new flag with stale payload bytes still in place.
 *
 * Three consumer disciplines, same producer:
 *   acquire      ld.acquire.sys on the flag              (expected: correct)
 *   relaxed      ld.relaxed.sys on the flag              (expected: stale reads)
 *   signal_wait  nvshmem_signal_wait_until + put_signal  (reference-correct)
 *
 * A stale read is a payload word that does not carry the sequence number the
 * flag just advertised. Every word of the payload is stamped with the sequence
 * number, so a stale word is unambiguous -- it holds an older sequence number,
 * not a random value.
 *
 * --bg-ctas adds background put traffic from the producer, because the hazard
 * needs the NIC's write pipeline to be deep enough for reordering to show.
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unistd.h>
#include <chrono>
#include <mpi.h>
#include <cuda_runtime.h>
#include <nvshmem.h>
#include <nvshmemx.h>

#define CUDACHECK(x)                                                             \
    do {                                                                         \
        cudaError_t e = (x);                                                     \
        if (e != cudaSuccess) {                                                  \
            fprintf(stderr, "[haz] CUDA %s:%d %s -> %s\n", __FILE__, __LINE__,   \
                    #x, cudaGetErrorString(e));                                  \
            MPI_Abort(MPI_COMM_WORLD, 1);                                        \
        }                                                                        \
    } while (0)

__device__ __forceinline__ uint64_t ld_acquire_sys(const uint64_t *p) {
    uint64_t v; asm volatile("ld.acquire.sys.b64 %0,[%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
/* .sys scope, relaxed ordering. Deliberately NOT .gpu scope: a GPU-scoped load
 * may not be guaranteed to observe a NIC DMA write at all, which would make the
 * consumer spin forever and would confound "wrong ordering" with "wrong scope".
 * Holding scope fixed isolates the one variable under test. */
__device__ __forceinline__ uint64_t ld_relaxed_sys(const uint64_t *p) {
    uint64_t v; asm volatile("ld.relaxed.sys.b64 %0,[%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint64_t hz_gtime_ns() {
    uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

/* Producer: stamp every payload word with the sequence number, publish it, then
 * publish the flag. `use_signal` swaps the two operations for the single fused
 * put_signal that NVSHMEM offers as the correct-by-construction path. */
__global__ void k_producer(uint64_t *dst, uint64_t *src, int words, int iters,
                           int peer, uint64_t *flag, int use_signal, int quiet_every,
                           uint64_t deadline_ns, unsigned long long *prog)
{
    if (blockIdx.x || threadIdx.x) return;
    uint64_t t0 = hz_gtime_ns();
    int dead = 0;
    for (int i = 1; i <= iters; ++i) {
        if (prog) *prog = (unsigned long long)i;
        /* B7 Cell 0: bail out cleanly at the deadline so partial progress is
         * reported instead of an external timeout. A run that STILL times out
         * externally was stuck inside a single operation (put slot
         * reservation or quiet), not merely starved between iterations --
         * the distinction is part of the measurement. */
        if (deadline_ns && (hz_gtime_ns() - t0) > deadline_ns) { dead = 1; break; }
        for (int w = 0; w < words; ++w) src[w] = (uint64_t)i;
        __threadfence();
        if (use_signal) {
            nvshmem_putmem_signal_nbi(dst, src, words * sizeof(uint64_t),
                                      flag, (uint64_t)i, NVSHMEM_SIGNAL_SET, peer);
        } else {
            nvshmem_putmem_nbi(dst, src, words * sizeof(uint64_t), peer);
            nvshmem_fence();
            nvshmem_uint64_p(flag, (uint64_t)i, peer);
        }
        /* nvshmem_quiet() drains every QP the calling scope maps to, not just
         * this operation, so with background traffic present a per-iteration
         * quiet never completes. --quiet-every 0 turns it off. Dropping it does
         * not corrupt the measurement: reusing `src` early can only stamp
         * payload words with a NEWER sequence number, and the metric counts
         * strictly older ones. */
        if (quiet_every > 0 && i % quiet_every == 0) nvshmem_quiet();
    }
    /* Skip the final drain if the deadline fired: with background traffic
     * refilling every QP, quiet may never complete, and the point of the
     * deadline is to come back with the progress count. */
    if (!dead) nvshmem_quiet();
}

/* Consumer: persistent kernel, one thread. mode 0 = acquire, 1 = relaxed,
 * 2 = signal_wait_until. Counts payload words that lag the flag. */
__global__ void k_consumer(uint64_t *dst, int words, int iters, uint64_t *flag,
                           int mode, unsigned long long *stale, unsigned long long *seen,
                           uint64_t deadline_ns, unsigned long long *prog)
{
    if (blockIdx.x || threadIdx.x) return;
    unsigned long long bad = 0, obs = 0;
    uint64_t t0 = hz_gtime_ns();
    int dead = 0;
    for (int i = 1; i <= iters && !dead; ++i) {
        if (prog) *prog = (unsigned long long)i;
        if (mode == 2) {
            /* signal_wait_until has no deadline hook; Cell 0 titration uses
             * the acquire/relaxed disciplines. */
            nvshmem_signal_wait_until(flag, NVSHMEM_CMP_GE, (uint64_t)i);
        } else if (mode == 0) {
            while (ld_acquire_sys(flag) < (uint64_t)i)
                if (deadline_ns && (hz_gtime_ns() - t0) > deadline_ns) { dead = 1; break; }
        } else {
            while (ld_relaxed_sys(flag) < (uint64_t)i)
                if (deadline_ns && (hz_gtime_ns() - t0) > deadline_ns) { dead = 1; break; }
        }
        if (dead) break;
        /* No fence here on purpose: the discipline above is the only ordering
         * the consumer gets, which is exactly what is under test.
         * The payload load is volatile so the compiler cannot satisfy it from a
         * register carried over from the previous iteration -- that would
         * manufacture "stale" reads that have nothing to do with the hardware. */
        volatile const uint64_t *vdst = dst;
        for (int w = 0; w < words; ++w) {
            uint64_t v = vdst[w];
            ++obs;
            if (v < (uint64_t)i) ++bad;   /* strictly older stamp = stale read */
        }
    }
    *stale = bad; *seen = obs;
}

/* Background put traffic, so the NIC write pipeline is not idle when the
 * payload/flag pair is issued. */
__global__ void k_bg(char *dst, char *src, int bytes, int peer, int stride,
                     volatile int *stop, volatile unsigned long long *pace_ns,
                     unsigned long long *posts, int skip_block0)
{
    /* With RC_MAP_BY=cta the QP id is blockIdx.x % RC *per grid*, so this
     * kernel's block 0 shares a QP with the producer kernel's block 0 --
     * they are different grids but both are ctaid 0. --bg-own-qp launches
     * one extra block and idles block 0, so background traffic occupies QP
     * ids 1..N and the producer keeps QP 0 exclusively. (run_extra.sh's
     * "RC=16 so the producer CTA has its own QP" assumed the mapping was
     * global across kernels; it is not.) */
    if (skip_block0 && blockIdx.x == 0) return;
    int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t off = (size_t)gtid * stride;
    unsigned long long n = 0;
    while (!*stop) {
        for (int k = 0; k < 64; ++k) {
            nvshmem_putmem_nbi(dst + off, src + off, bytes, peer);
            /* B7 Cell 0: per-op pacing to titrate offered load below one
             * unpaced CTA. Host-mapped so the hysteresis probe can change it
             * mid-run. */
            unsigned long long p = pace_ns ? *pace_ns : 0;
            if (p) { uint64_t t0 = hz_gtime_ns(); while (hz_gtime_ns() - t0 < p) { } }
        }
        n += 64;
        nvshmem_quiet();
    }
    atomicAdd(posts, n);
}

int main(int argc, char **argv)
{
    int words = 512, iters = 100000, bg_ctas = 0, bg_bytes = 8, quiet_every = 1;
    long bg_pace_ns = 0, bg_pace2_ns = -1;   /* -1: no mid-run switch */
    int pace_switch_s = 0, deadline_ms = 0, bg_own_qp = 0;
    std::string mode = "acquire";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { return std::string(argv[++i]); };
        if      (a == "--words")   words = atoi(nx().c_str());
        else if (a == "--iters")   iters = atoi(nx().c_str());
        else if (a == "--mode")    mode = nx();
        else if (a == "--bg-ctas") bg_ctas = atoi(nx().c_str());
        else if (a == "--quiet-every") quiet_every = atoi(nx().c_str());
        else if (a == "--bg-pace-ns")   bg_pace_ns = atol(nx().c_str());
        else if (a == "--bg-pace2-ns")  bg_pace2_ns = atol(nx().c_str());
        else if (a == "--pace-switch-s") pace_switch_s = atoi(nx().c_str());
        else if (a == "--deadline-ms")  deadline_ms = atoi(nx().c_str());
        else if (a == "--bg-own-qp")    bg_own_qp = 1;
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    int m = (mode == "relaxed") ? 1 : (mode == "signal_wait") ? 2 : 0;

    MPI_Init(&argc, &argv);
    MPI_Comm shmcomm; int local_rank = 0, ndev = 0;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shmcomm);
    MPI_Comm_rank(shmcomm, &local_rank);
    CUDACHECK(cudaGetDeviceCount(&ndev));
    CUDACHECK(cudaSetDevice(ndev > 0 ? local_rank % ndev : 0));

    MPI_Comm comm = MPI_COMM_WORLD;
    nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
    attr.mpi_comm = &comm;
    nvshmemx_init_attr(NVSHMEMX_INIT_WITH_MPI_COMM, &attr);
    int mype = nvshmem_my_pe(), npes = nvshmem_n_pes();
    if (npes < 2) { if (!mype) fprintf(stderr, "need >= 2 PEs\n"); nvshmem_finalize(); MPI_Finalize(); return 1; }
    int peer = (mype + 1) % npes;

    size_t pbytes = (size_t)words * sizeof(uint64_t);
    int bg_stride = 128;
    size_t bgheap = (size_t)(std::max(bg_ctas, 1) + bg_own_qp) * 256 * bg_stride + 4096;
    uint64_t *dst  = (uint64_t *)nvshmem_malloc(pbytes);
    uint64_t *src  = (uint64_t *)nvshmem_malloc(pbytes);
    uint64_t *flag = (uint64_t *)nvshmem_malloc(sizeof(uint64_t) * 8);
    char *bgd = (char *)nvshmem_malloc(bgheap);
    char *bgs = (char *)nvshmem_malloc(bgheap);
    if (!dst || !src || !flag || !bgd || !bgs) { fprintf(stderr, "nvshmem_malloc failed\n"); nvshmem_global_exit(1); }
    CUDACHECK(cudaMemset(dst, 0, pbytes));
    CUDACHECK(cudaMemset(src, 0, pbytes));
    CUDACHECK(cudaMemset(flag, 0, sizeof(uint64_t) * 8));
    CUDACHECK(cudaMemset(bgd, 0, bgheap));
    CUDACHECK(cudaMemset(bgs, 0xA5, bgheap));

    unsigned long long *d_stale, *d_seen;
    CUDACHECK(cudaMalloc(&d_stale, sizeof(*d_stale)));
    CUDACHECK(cudaMalloc(&d_seen, sizeof(*d_seen)));
    CUDACHECK(cudaMemset(d_stale, 0, sizeof(*d_stale)));
    CUDACHECK(cudaMemset(d_seen, 0, sizeof(*d_seen)));

    int *h_stop = nullptr, *d_stop = nullptr;
    CUDACHECK(cudaHostAlloc(&h_stop, sizeof(int), cudaHostAllocMapped));
    CUDACHECK(cudaHostGetDevicePointer(&d_stop, h_stop, 0));
    *h_stop = 0;

    unsigned long long *h_pace = nullptr, *d_pace = nullptr, *d_posts = nullptr, *d_prog = nullptr;
    CUDACHECK(cudaHostAlloc(&h_pace, sizeof(*h_pace), cudaHostAllocMapped));
    CUDACHECK(cudaHostGetDevicePointer(&d_pace, h_pace, 0));
    *h_pace = (unsigned long long)bg_pace_ns;
    CUDACHECK(cudaMalloc(&d_posts, sizeof(*d_posts)));
    CUDACHECK(cudaMemset(d_posts, 0, sizeof(*d_posts)));
    CUDACHECK(cudaMalloc(&d_prog, sizeof(*d_prog)));
    CUDACHECK(cudaMemset(d_prog, 0, sizeof(*d_prog)));
    uint64_t deadline_ns = (uint64_t)deadline_ms * 1000000ull;

    cudaStream_t s_main, s_bg;
    CUDACHECK(cudaStreamCreate(&s_main));
    CUDACHECK(cudaStreamCreate(&s_bg));
    cudaEvent_t e0, e1;
    CUDACHECK(cudaEventCreate(&e0)); CUDACHECK(cudaEventCreate(&e1));

    const int producer = (mype % 2 == 0);
    char host[64]; gethostname(host, sizeof host);

    nvshmem_barrier_all();
    cudaEvent_t b0, b1;
    CUDACHECK(cudaEventCreate(&b0)); CUDACHECK(cudaEventCreate(&b1));
    if (producer && bg_ctas > 0) {
        CUDACHECK(cudaEventRecord(b0, s_bg));
        k_bg<<<bg_ctas + bg_own_qp, 256, 0, s_bg>>>(bgd, bgs, bg_bytes, peer, bg_stride,
                                                    d_stop, d_pace, d_posts, bg_own_qp);
    }

    CUDACHECK(cudaEventRecord(e0, s_main));
    if (producer) k_producer<<<1, 1, 0, s_main>>>(dst, src, words, iters, peer, flag, m == 2,
                                                  quiet_every, deadline_ns, d_prog);
    else          k_consumer<<<1, 1, 0, s_main>>>(dst, words, iters, flag, m, d_stale, d_seen,
                                                  deadline_ns, d_prog);
    CUDACHECK(cudaEventRecord(e1, s_main));
    /* Hysteresis probe: drop (or raise) the background load mid-run and see
     * whether the main kernel then progresses. */
    if (producer && bg_ctas > 0 && pace_switch_s > 0 && bg_pace2_ns >= 0) {
        auto t0 = std::chrono::steady_clock::now();
        int switched = 0;
        while (cudaStreamQuery(s_main) == cudaErrorNotReady) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (!switched && el >= pace_switch_s) {
                *h_pace = (unsigned long long)bg_pace2_ns;
                fprintf(stderr, "[hazard] pace switch %ld -> %ld ns at %.1f s\n",
                        bg_pace_ns, bg_pace2_ns, el);
                switched = 1;
            }
            usleep(10000);
        }
    }
    CUDACHECK(cudaStreamSynchronize(s_main));
    float ms = 0.f; CUDACHECK(cudaEventElapsedTime(&ms, e0, e1));
    *h_stop = 1;
    float bg_ms = 0.f;
    if (producer && bg_ctas > 0) {
        CUDACHECK(cudaEventRecord(b1, s_bg));
        CUDACHECK(cudaStreamSynchronize(s_bg));
        CUDACHECK(cudaEventElapsedTime(&bg_ms, b0, b1));
    }
    CUDACHECK(cudaDeviceSynchronize());
    /* Report BEFORE the final barrier: under livelock the producer never
     * reaches it, and the consumer's partial-progress row (how far the flag
     * advanced) is the diagnostic that would otherwise be lost. */
    unsigned long long prog = 0;
    CUDACHECK(cudaMemcpy(&prog, d_prog, sizeof(prog), cudaMemcpyDeviceToHost));
    if (!producer) {
        unsigned long long stale = 0, seen = 0;
        CUDACHECK(cudaMemcpy(&stale, d_stale, sizeof(stale), cudaMemcpyDeviceToHost));
        CUDACHECK(cudaMemcpy(&seen, d_seen, sizeof(seen), cudaMemcpyDeviceToHost));
        printf("hazard,%s,%s,%d,%d,%d,%d,%llu,%llu,%.4f,%llu,%ld,%ld,%d\n", host, mode.c_str(),
               words, iters, bg_ctas, quiet_every, stale, seen, ms,
               prog, bg_pace_ns, bg_pace2_ns, pace_switch_s);
        fflush(stdout);
    } else {
        unsigned long long bp = 0;
        if (bg_ctas > 0) CUDACHECK(cudaMemcpy(&bp, d_posts, sizeof(bp), cudaMemcpyDeviceToHost));
        double bg_mmps = bg_ms > 0.f ? (double)bp / (bg_ms * 1e3) : 0.0;
        printf("hazardp,%s,%s,%d,%d,%d,%d,%.4f,%llu,%ld,%ld,%d,%llu,%.4f,%.4f\n", host,
               mode.c_str(), words, iters, bg_ctas, quiet_every, ms,
               prog, bg_pace_ns, bg_pace2_ns, pace_switch_s, bp, bg_ms, bg_mmps);
        fflush(stdout);
    }
    nvshmem_barrier_all();
    nvshmem_free(dst); nvshmem_free(src); nvshmem_free(flag);
    nvshmem_free(bgd); nvshmem_free(bgs);
    nvshmem_finalize();
    MPI_Finalize();
    return 0;
}
