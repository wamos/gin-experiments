/* mini-proxy host side: rings, proxy threads, verbs QPs, benchmark driver.
 *
 * GPU threads push 16 B descriptors into R host-pinned rings; T host threads
 * (thread t owns rings t, t+T, ...) turn them into RDMA WRITE WRs on one RC QP
 * per thread, chained up to B per ibv_post_send, and publish per-ring
 * completion counters that the GPU polls. This is the floor of the
 * "GPU -> host ring -> verbs" design that NVSHMEM IBRC, NCCL GIN proxy,
 * UCCL-EP and MSCCL++ all implement; it has no library policy in it.
 *
 * Experiment E2: knobs --threads T, --rings R,
 * --chain B; modes issue | putc | rtt | msgrate | latload. Output CSV matches
 * gin_bench / ibgda_bench (transport column = mproxy_T<T>_R<R>_B<B>...).
 *
 * Floor knobs. Each turns off one cost that the first version paid per
 * descriptor and that no shipped proxy pays:
 *   --push plain        no system-scope release on the descriptor store;
 *                       validity by lap parity in both words (NVSHMEM's
 *                       channel scheme) instead of by a release fence
 *   --inline on         the payload rides in the descriptor and the host
 *                       posts IBV_SEND_INLINE, so there is no source buffer
 *                       and the rtt/lat kernels drop __threadfence_system()
 *   --consumed-cache on one PCIe read of `consumed` per lap, not per push
 *   --producer single   thread-local slot counter, no atomicAdd on the head
 *   --compl gpu         the host publishes `completed` into GPU memory
 *                       through GDRCopy; the GPU polls it with a volatile
 *                       load instead of an ld.acquire.sys PCIe read
 * All five off == the shipped behaviour, which the pass reproduces as a gate.
 * --stages-file decomposes the CPU hop the way mini-gda's stage breakdown
 * decomposes the GPU path: rdtsc at descriptor-seen / post-returned / CQE-seen / published.
 *
 * Plain ibverbs (no DEVX): one RC QP + CQ per proxy thread, SQ in host memory,
 * GPU buffer registered with ibv_reg_dmabuf_mr (same as mgda_host.cpp).
 * Two MPI ranks, both run proxies (rtt/latload need both directions); rank 0
 * drives msgrate/issue/putc.
 *
 * SEC43 harness protocol (shared with the other latload benchmarks):
 *   §1 background-ready handshake ([bench] BGREADY, always on when bg_ctas>0)
 *   §2 windowed carried rate from worker-local posted/CQE counters
 *      ([mproxy] WIN), MPI_Allgather'ed so rank 0 prints the peer's too
 *   §3 five appended CSV columns + [bench] GEOM + oversubscription check
 *   §4 --bg-pace-ns N   __nanosleep between background puts
 *   §5 --dump writes iter,ns per probe sample
 *   §6 per-worker posted counters, producer=single downgrade on a shared
 *      ring, [mproxy] AFFINITY per worker
 *   §7 exit codes: 2 usage, 3 VALIDATE mismatch, 4 BGREADY timeout,
 *      5 GEOM OVERSUBSCRIBED (without --allow-oversub), 6 --compl gpu
 *      unavailable
 *   --worker fifo-only  workers consume descriptors and publish the
 *      completion counter without posting any WR (handoff-only CPU side)
 *   --mode ack  k_mp_ack: N producer threads on ring 0 time
 *      push -> observed acknowledgment (mproxy_ack row)
 *
 * Build: make mproxy_bench   (MPROXY_GDR=0 drops the GDRCopy dependency).
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <cctype>
#include <cinttypes>
#include <ctime>
#include <string>
#include <vector>
#include <thread>
#include <atomic>
#include <algorithm>
#include <unistd.h>
#include <sched.h>
#include <pthread.h>
#include <dirent.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <linux/mempolicy.h>
#include <mpi.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <infiniband/verbs.h>

#include "mproxy_device.cuh"

#ifdef SEAM_V2
/* ---------------- sec432 seam (--mode seam, -DSEAM_V2) ----------------------
 * The regseam hand-off arm below with slot-addressed posts. signal_all is set
 * per state: active and wait signal every descriptor (matched signaling), the
 * active_sig64 state keeps the original policy (worker --sig-every).      */
struct SeamNet {
    mproxy_ring_t* rings;
    int            nrings;
    mp_opts_t      o;
    int            bytes;
    uint32_t       stride;
    int            signal_all;
    uint64_t*      last_slot;    /* [grid] ring slot of the CTA's last push */
    __device__ __forceinline__ void post(int cta, uint64_t slot, uint32_t& spins, uint64_t& cache) const
    {
        mproxy_ring_t* r = &rings[cta % nrings];
        const uint64_t off = slot * stride;
        uint64_t ctr = 0;
        const uint64_t s = mp_push_ex2(r, o, (uint32_t)bytes, off,
                                       signal_all ? MPROXY_FLAG_SIGNAL : 0u, 0ull,
                                       &ctr, &cache, &spins);
        last_slot[cta] = s;
    }
    __device__ __forceinline__ void wait(int cta, uint64_t) const
    {
        mp_wait_completed_ex(&rings[cta % nrings], o, last_slot[cta]);
    }
};
#include "sec432/seamv2.cuh"
__global__ void k_seam_drain_mp(mproxy_ring_t* rings, mp_opts_t o, uint64_t scratch_off)
{
    mproxy_ring_t* r = &rings[blockIdx.x];
    uint64_t ctr = 0, cache = 0; uint32_t sp = 0;
    const uint64_t slot = mp_push_ex2(r, o, 8u, scratch_off, MPROXY_FLAG_SIGNAL, 0ull, &ctr, &cache, &sp);
    mp_wait_completed_ex(r, o, slot);
}
#else
/* ---------------- regseam (--mode seam): the proxy hand-off arm -----------
 * CTA b pushes into ring b % R (shared ring: atomic head); a post is one 16 B
 * pointer descriptor (bytes, off) the host worker turns into an RDMA WRITE
 * from the GPU source region. Queue-space waits (re-reads of `consumed`)
 * are counted per post. wait = poll the ring's `completed` counter for this
 * descriptor's slot, which the worker publishes on the signaled CQE.      */
struct SeamNet {
    mproxy_ring_t* rings;
    int            nrings;
    mp_opts_t      o;
    int            bytes;
    uint32_t       stride;
    int            signal_all;   /* 1 in the wait variant: every descriptor signaled */
    uint64_t*      last_slot;    /* [grid] slot of the CTA's last push */
    __device__ __forceinline__ void post(int cta, int ev, uint32_t& spins, uint64_t& cache) const
    {
        mproxy_ring_t* r = &rings[cta % nrings];
        const uint64_t off = ((uint64_t)cta * 16 + ev) * stride;
        uint64_t ctr = 0;
        const uint64_t slot = mp_push_ex2(r, o, (uint32_t)bytes, off,
                                          signal_all ? MPROXY_FLAG_SIGNAL : 0u, 0ull,
                                          &ctr, &cache, &spins);
        last_slot[cta] = slot;
    }
    __device__ __forceinline__ void wait(int cta, int) const
    {
        mp_wait_completed_ex(&rings[cta % nrings], o, last_slot[cta]);
    }
};
#include "regseam.cuh"
/* one signaled 8 B descriptor per ring to a scratch slot, then wait: in-order
 * completion per ring makes this a drain of everything pushed before it. */
__global__ void k_seam_drain_mp(mproxy_ring_t* rings, mp_opts_t o, uint64_t scratch_off)
{
    mproxy_ring_t* r = &rings[blockIdx.x];
    uint64_t ctr = 0, cache = 0; uint32_t sp = 0;
    const uint64_t slot = mp_push_ex2(r, o, 8u, scratch_off, MPROXY_FLAG_SIGNAL, 0ull, &ctr, &cache, &sp);
    mp_wait_completed_ex(r, o, slot);
}
#endif /* SEAM_V2 */

#if MPROXY_HAVE_GDR
#include <gdrapi.h>
#endif

/* --local runs the FIFO handoff without initializing MPI or opening a NIC. */
static bool g_mpi_initialized = false;
[[noreturn]] static void mp_abort(int status) {
    if (g_mpi_initialized) MPI_Abort(MPI_COMM_WORLD, status);
    exit(status);
}
static void mp_barrier() { if (g_mpi_initialized) MPI_Barrier(MPI_COMM_WORLD); }
static void mp_finalize() { if (g_mpi_initialized) { MPI_Finalize(); g_mpi_initialized = false; } }

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "[mproxy] FAIL %s:%d: %s (errno=%d %s)\n", \
    __FILE__, __LINE__, #x, errno, strerror(errno)); mp_abort(1); } } while (0)
#define CUCHECK(x) do { CUresult _r = (x); if (_r != CUDA_SUCCESS) { const char* s = "?"; \
    cuGetErrorString(_r, &s); fprintf(stderr, "[mproxy] CUDA FAIL %s:%d: %s -> %s\n", \
    __FILE__, __LINE__, #x, s); mp_abort(1); } } while (0)
#define CUDACHECK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    fprintf(stderr, "[mproxy] CUDART FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #x, \
    cudaGetErrorString(_e)); mp_abort(1); } } while (0)

/* ------------------------- config ------------------------- */
struct Cfg {
    std::string dev = "mlx5_0", mode = "putc", probe_ring = "other";
    std::string buf = "gpu";        /* gpu: cuMemAlloc + dmabuf MR; host: pinned host + ibv_reg_mr
                                       (fallback for nodes without peermem/dmabuf, e.g. proprietary
                                       kernel module: GPU writes payload over PCIe, NIC DMAs host mem) */
    int send_inline = 0;            /* host buf only: IBV_SEND_INLINE small payloads */
    int port = 1, gid_idx = -1;
    int threads = 1, rings = 1, chain = 1, sig_every = 64;
    int bytes = 8, iters = 2000, warmup = 200;
    int ctas = 1, cta_threads = 1, bg_ctas = 0, bg_threads = 256;
    int cpu_base = -1;              /* pin proxy thread t to cpu_base + t   */
    int inline_max = 64;            /* IBV_SEND_INLINE up to this size      */
    int header = 0;
    std::string dump;
    /* --- SEC62B floor knobs --- */
    int push_plain = 0;             /* --push {fenced,plain}                */
    int inline_desc = 0;            /* --inline {off,on}                    */
    int consumed_cache = 0;         /* --consumed-cache {off,on}            */
    int single_prod = 0;            /* --producer {atomic,single}           */
    int compl_gpu = 0;              /* --compl {host,gpu}                   */
    uint64_t resp_delay_ns = 0;     /* --resp-delay-ns (rtt responder hold) */
    std::string stages;             /* --stages-file <path>                 */
    /* --- SEC43 harness protocol --- */
    int bg_settle_ms = 50;          /* --bg-settle-ms: sleep after BGREADY  */
    int allow_oversub = 0;          /* --allow-oversub: GEOM check warns only */
    unsigned bg_pace_ns = 0;        /* --bg-pace-ns: __nanosleep between puts */
    int local = 0;                  /* --local: one process, FIFO-only, no MPI/NIC */
    std::string ring_loc = "pinned", ack_loc = "pinned";
    int fifo_only = 0;              /* --worker {normal,fifo-only}          */
    std::vector<std::pair<std::string, std::string>> seam_opts; /* --seam-* (regseam.cuh) */
};
static int onoff(const std::string& s, const char* on_word)
{ return (s == on_word || s == "on" || s == "1") ? 1 : 0; }

static void usage(FILE* f)
{
    fprintf(f,
"usage: mproxy_bench [--mode issue|putc|rtt|msgrate|latload|ack] [--dev mlx5_0] [--gid-idx N]\n"
"  --threads T --rings R --chain B --sig-every N --bytes B --iters N --warmup N\n"
"  --ctas N --cta-threads M          msgrate / ack producers (ack: all on ring 0)\n"
"  --bg-ctas N --bg-threads M        latload background (CTA b -> ring b %% nrings_bg)\n"
"  --probe-ring same|other           latload: probe on ring 0 (shared) or a reserved last ring\n"
"  --buf gpu|host [--send-inline on] --inline-max N --cpu-base C --header --dump <path>\n"
"  --push fenced|plain --inline off|on --consumed-cache off|on --producer atomic|single\n"
"  --compl host|gpu --resp-delay-ns N --stages-file <path>\n"
"  SEC43: --bg-settle-ms N (50) --bg-pace-ns N (0) --allow-oversub --worker normal|fifo-only\n"
"  GB200: --local (requires --worker fifo-only; no MPI or NIC initialization)\n"
"  --ring-loc LOC --ack-loc LOC  (LOC: pinned|system-host|managed-host|managed-gpu)\n"
"    ring-loc changes descriptors; ack-loc changes consumed and completed counters.\n"
"    Coherent modes require ATS; managed-gpu additionally requires direct host access. --compl gpu uses GDRCopy.\n"
"exit codes: 2 usage, 3 VALIDATE mismatch, 4 BGREADY timeout, 5 GEOM OVERSUBSCRIBED, 6 unavailable completion/mapping capability\n");
}

static void parse(Cfg& c, int argc, char** argv)
{
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { CHECK(i + 1 < argc); return std::string(argv[++i]); };
        if      (a == "--dev")        c.dev = nx();
        else if (a == "--mode")       c.mode = nx();
        else if (a == "--buf")        c.buf = nx();
        else if (a == "--send-inline") c.send_inline = (nx() == "on");
        else if (a == "--gid-idx")    c.gid_idx = atoi(nx().c_str());
        else if (a == "--threads")    c.threads = atoi(nx().c_str());
        else if (a == "--rings")      c.rings = atoi(nx().c_str());
        else if (a == "--chain")      c.chain = atoi(nx().c_str());
        else if (a == "--sig-every")  c.sig_every = atoi(nx().c_str());
        else if (a == "--bytes")      c.bytes = atoi(nx().c_str());
        else if (a == "--iters")      c.iters = atoi(nx().c_str());
        else if (a == "--warmup")     c.warmup = atoi(nx().c_str());
        else if (a == "--ctas")       c.ctas = atoi(nx().c_str());
        else if (a == "--cta-threads") c.cta_threads = atoi(nx().c_str());
        else if (a == "--bg-ctas")    c.bg_ctas = atoi(nx().c_str());
        else if (a == "--bg-threads") c.bg_threads = atoi(nx().c_str());
        else if (a == "--probe-ring") c.probe_ring = nx();
        else if (a == "--cpu-base")   c.cpu_base = atoi(nx().c_str());
        else if (a == "--inline-max") c.inline_max = atoi(nx().c_str());
        else if (a == "--header")     c.header = 1;
        else if (a == "--dump")       c.dump = nx();
        else if (a == "--push")           c.push_plain     = onoff(nx(), "plain");
        else if (a == "--inline")         c.inline_desc    = onoff(nx(), "on");
        else if (a == "--consumed-cache") c.consumed_cache = onoff(nx(), "on");
        else if (a == "--producer")       c.single_prod    = onoff(nx(), "single");
        else if (a == "--compl")          c.compl_gpu      = onoff(nx(), "gpu");
        else if (a == "--resp-delay-ns")  c.resp_delay_ns  = strtoull(nx().c_str(), nullptr, 10);
        else if (a == "--stages-file")    c.stages = nx();
        else if (a == "--bg-settle-ms")   c.bg_settle_ms = atoi(nx().c_str());
        else if (a == "--bg-pace-ns")     c.bg_pace_ns = (unsigned)strtoul(nx().c_str(), nullptr, 10);
        else if (a == "--allow-oversub")  c.allow_oversub = 1;
        else if (a == "--local")          c.local = 1;
        else if (a == "--ring-loc")       c.ring_loc = nx();
        else if (a == "--ack-loc")        c.ack_loc = nx();
        else if (a == "--worker")         c.fifo_only = onoff(nx(), "fifo-only");
        else if (a.rfind("--seam-", 0) == 0) { std::string v = nx(); c.seam_opts.emplace_back(a, v); }
        else if (a == "--help" || a == "-h") { usage(stdout); exit(0); }
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); usage(stderr); exit(2); }
    }
    auto valid_loc = [](const std::string& loc) {
        return loc == "pinned" || loc == "system-host" || loc == "managed-host" || loc == "managed-gpu";
    };
    CHECK(valid_loc(c.ring_loc) && valid_loc(c.ack_loc));
    CHECK(!c.local || c.fifo_only);
    CHECK(!c.compl_gpu || c.ack_loc == "pinned");
    CHECK(c.bytes >= 1 && c.iters >= 1 && c.warmup >= 0 && c.sig_every >= 1);
    CHECK(c.threads >= 1 && c.rings >= c.threads && c.chain >= 1 && c.chain <= 64);
    CHECK(c.ctas >= 1 && c.cta_threads >= 1 && c.bg_ctas >= 0 && c.bg_threads >= 1);
    /* fifo-only never reaches the NIC, so no mode that needs the peer to
     * observe anything (rtt, latload) can run on it. */
    CHECK(!c.fifo_only || c.mode == "issue" || c.mode == "putc" || c.mode == "ack" || c.mode == "msgrate");
    /* The inline descriptor carries the payload, not `bytes`: the host takes
     * the length from --bytes, so it must be a run-wide constant <= 8. */
    CHECK(!c.inline_desc || (c.bytes >= 1 && c.bytes <= 8));
}

/* ------------------------- tsc ------------------------- */
/* CPU stage timestamps are counter ticks, converted using a wall-clock
 * calibration. Arm's virtual counter runs at a fixed frequency, not CPU GHz.
 * ISB orders counter sampling with instruction execution; these stamps do
 * not establish CPU/GPU/NIC memory visibility or replace publication fences. */
static const char* cpu_clock_source() {
#if defined(__aarch64__)
    return "cntvct_el0";
#elif defined(__x86_64__) || defined(__i386__)
    return "rdtscp";
#else
    return "clock_monotonic_raw";
#endif
}
static inline uint64_t rdtsc_() {
#if defined(__aarch64__)
    uint64_t t;
    __asm__ __volatile__("isb; mrs %0, cntvct_el0; isb" : "=r"(t) :: "memory");
    return t;
#elif defined(__x86_64__) || defined(__i386__)
    unsigned a, d, x;
    __asm__ __volatile__("rdtscp" : "=a"(a), "=d"(d), "=c"(x) :: "memory");
    return ((uint64_t)d << 32) | a;
#else
    struct timespec t; CHECK(clock_gettime(CLOCK_MONOTONIC_RAW, &t) == 0);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
#endif
}
static double g_tsc_ghz = 0.0;
static void calibrate_tsc() {
    struct timespec a, b;
    CHECK(clock_gettime(CLOCK_MONOTONIC_RAW, &a) == 0); uint64_t t0 = rdtsc_();
    struct timespec req = {0, 50 * 1000 * 1000}; nanosleep(&req, nullptr);
    uint64_t t1 = rdtsc_(); CHECK(clock_gettime(CLOCK_MONOTONIC_RAW, &b) == 0);
    double ns = (double)(b.tv_sec - a.tv_sec) * 1e9 + (double)(b.tv_nsec - a.tv_nsec);
    CHECK(t1 > t0 && ns > 0);
    g_tsc_ghz = (double)(t1 - t0) / ns;
    fprintf(stderr, "[mproxy] CLOCK source=%s calibrated_ticks_per_ns=%.9f", cpu_clock_source(), g_tsc_ghz);
#if defined(__aarch64__)
    uint64_t hz; __asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(hz));
    fprintf(stderr, " nominal_hz=%llu", (unsigned long long)hz);
#endif
    fprintf(stderr, "\n");
}
static inline uint64_t tsc_to_ns(uint64_t d) { return (uint64_t)((double)d / g_tsc_ghz); }

/* NUMA node of a cpu, from sysfs (no libnuma dependency). */
static int cpu_numa_node(int cpu) {
    char p[256]; snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d", cpu);
    DIR* d = opendir(p); if (!d) return -1;
    int node = -1; struct dirent* e;
    while ((e = readdir(d))) if (!strncmp(e->d_name, "node", 4) && isdigit((unsigned char)e->d_name[4]))
        { node = atoi(e->d_name + 4); break; }
    closedir(d); return node;
}

/* ------------------------- GPU buffer + MR ------------------------- */
static long g_psz = sysconf(_SC_PAGESIZE);
static inline size_t round_up(size_t v, size_t a) { return (v + a - 1) / a * a; }
static CUdeviceptr gpu_alloc_aligned(size_t sz) {
    CUdeviceptr p = 0; CUCHECK(cuMemAlloc(&p, sz + g_psz));
    return (CUdeviceptr)round_up((size_t)p, (size_t)g_psz);
}
static struct ibv_mr* reg_gpu_dmabuf(struct ibv_pd* pd, CUdeviceptr addr, size_t sz)
{
    int fd = -1;
    CUCHECK(cuMemGetHandleForAddressRange(&fd, addr, sz, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0));
    struct ibv_mr* mr = ibv_reg_dmabuf_mr(pd, 0, sz, (uint64_t)addr, fd,
        IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ);
    if (!mr) fprintf(stderr, "[mproxy] ibv_reg_dmabuf_mr failed: %s\n", strerror(errno));
    close(fd);
    return mr;
}

/* ------------------------- verbs QPs (one per proxy thread) ------------------------- */
struct Wire { uint32_t qpn, psn, rkey; uint16_t lid; uint64_t raddr; uint8_t gid[16]; };
struct Qp {
    struct ibv_cq* cq = nullptr;
    struct ibv_qp* qp = nullptr;
};
static Qp create_rc_qp(struct ibv_context* ctx, struct ibv_pd* pd, int depth)
{
    Qp q;
    q.cq = ibv_create_cq(ctx, depth * 2, nullptr, nullptr, 0); CHECK(q.cq);
    struct ibv_qp_init_attr a = {};
    a.send_cq = q.cq; a.recv_cq = q.cq; a.qp_type = IBV_QPT_RC;
    a.cap.max_send_wr = depth; a.cap.max_recv_wr = 1;
    a.cap.max_send_sge = 1; a.cap.max_recv_sge = 1; a.cap.max_inline_data = 64;
    q.qp = ibv_create_qp(pd, &a); CHECK(q.qp);
    return q;
}
static void connect_rc_qp(Qp& q, const Cfg& cfg, const Wire& peer, uint32_t my_psn)
{
    struct ibv_qp_attr at = {};
    at.qp_state = IBV_QPS_INIT; at.pkey_index = 0; at.port_num = cfg.port;
    at.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_LOCAL_WRITE;
    CHECK(ibv_modify_qp(q.qp, &at, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) == 0);
    memset(&at, 0, sizeof at);
    at.qp_state = IBV_QPS_RTR; at.path_mtu = IBV_MTU_4096; at.dest_qp_num = peer.qpn;
    at.rq_psn = peer.psn; at.max_dest_rd_atomic = 1; at.min_rnr_timer = 12;
    at.ah_attr.dlid = peer.lid; at.ah_attr.sl = 0; at.ah_attr.src_path_bits = 0;
    at.ah_attr.port_num = cfg.port;
    if (cfg.gid_idx >= 0) {
        at.ah_attr.is_global = 1; at.ah_attr.grh.hop_limit = 64;
        memcpy(at.ah_attr.grh.dgid.raw, peer.gid, 16); at.ah_attr.grh.sgid_index = cfg.gid_idx;
    }
    CHECK(ibv_modify_qp(q.qp, &at, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                        IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) == 0);
    memset(&at, 0, sizeof at);
    at.qp_state = IBV_QPS_RTS; at.timeout = 14; at.retry_cnt = 7; at.rnr_retry = 7;
    at.sq_psn = my_psn; at.max_rd_atomic = 1;
    CHECK(ibv_modify_qp(q.qp, &at, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                        IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) == 0);
}

/* ------------------------- rings ------------------------- */
struct HostRing {
    uint64_t* slots;      /* host pinned, 16 B x MPROXY_RING_SLOTS */
    uint64_t* completed;  /* host pinned (--compl host) */
    void*     compl_bar;  /* GDRCopy mapping of the GPU-memory counter (--compl gpu) */
    uint64_t* consumed;   /* host pinned */
    uint64_t* head_dev;   /* GPU */
    uint64_t  tail = 0;   /* host: next slot to read */
};

/* Coherent placement uses CUDA managed or ordinary system allocations,
 * never assumes CPU access to a raw cudaMalloc address. Host allocations
 * require ATS and native host atomics; GPU managed allocations additionally
 * require direct CPU access without migration. Preferred location
 * and prefetch are allocation policy, not an observation of physical residency;
 * record migration/residency separately before making placement claims. */
static void check_shared_capabilities(const Cfg& cfg, int device) {
    int managed = 0, concurrent = 0, direct = 0, ats = 0, atomics = 0, pageable = 0;
    CUDACHECK(cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess, device));
    CUDACHECK(cudaDeviceGetAttribute(&managed, cudaDevAttrManagedMemory, device));
    CUDACHECK(cudaDeviceGetAttribute(&concurrent, cudaDevAttrConcurrentManagedAccess, device));
    CUDACHECK(cudaDeviceGetAttribute(&direct, cudaDevAttrDirectManagedMemAccessFromHost, device));
    CUDACHECK(cudaDeviceGetAttribute(&ats, cudaDevAttrPageableMemoryAccessUsesHostPageTables, device));
    CUDACHECK(cudaDeviceGetAttribute(&atomics, cudaDevAttrHostNativeAtomicSupported, device));
    fprintf(stderr, "[mproxy] SHARED_CAPS device=%d managed=%d concurrent=%d direct_host_access=%d"
                    " host_page_tables=%d native_host_atomics=%d pageable=%d ring_loc=%s ack_loc=%s\n",
            device, managed, concurrent, direct, ats, atomics, pageable, cfg.ring_loc.c_str(), cfg.ack_loc.c_str());
    if (cfg.ring_loc != "pinned" || cfg.ack_loc != "pinned") {
        if (!(managed && concurrent && pageable && ats && atomics)) {
            fprintf(stderr, "[mproxy] coherent placement requires managed/concurrent/pageable/ATS/native-atomic support;"
                            " this device does not advertise every required capability\n");
            mp_abort(6);
        }
    }
    if ((cfg.ring_loc == "managed-gpu" || cfg.ack_loc == "managed-gpu") && !direct) {
        fprintf(stderr, "[mproxy] managed-gpu requires directManagedMemAccessFromHost=1;"
                        " CPU access may migrate GPU-resident managed pages on this configuration\n");
        mp_abort(6);
    }
}
/* Query the NUMA node of an already-populated CPU page. This does not move
 * memory or establish HBM residency; -1 means the kernel query was unavailable. */
static int page_numa_node(void* p) {
    int node = -1;
    if (syscall(SYS_get_mempolicy, &node, nullptr, 0, p, MPOL_F_NODE | MPOL_F_ADDR) < 0) return -1;
    return node;
}
static void alloc_shared(uint64_t** host, uint64_t** device, size_t bytes,
                         const std::string& loc, const char* name, int ring) {
    void* p = nullptr;
    if (loc == "pinned") {
        CUDACHECK(cudaHostAlloc(&p, bytes, cudaHostAllocMapped));
        memset(p, 0, bytes);
        *host = (uint64_t*)p;
        CUDACHECK(cudaHostGetDevicePointer((void**)device, p, 0));
        return;
    }
    if (loc == "system-host") {
        const size_t allocated = round_up(bytes, (size_t)g_psz);
        p = mmap(nullptr, allocated, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(p != MAP_FAILED);
        memset(p, 0, allocated);  /* CPU first-touch, under the launcher's NUMA policy. */
        *host = *device = (uint64_t*)p;  /* ATS capability was checked before allocation. */
        fprintf(stderr, "[mproxy] SHARED_MAP ring=%d field=%s policy=system-host ptr=%p bytes=%zu allocated=%zu"
                        " allocator=mmap cpu_first_touch=%d first_page_numa=%d\n",
                ring, name, p, bytes, allocated, sched_getcpu(), page_numa_node(p));
        return;
    }
    /* Separate policy regions even when CUDA suballocates small requests. */
    const size_t allocated = round_up(bytes, std::max<size_t>((size_t)g_psz, 65536));
    CUDACHECK(cudaMallocManaged(&p, allocated, cudaMemAttachGlobal));
    memset(p, 0, allocated);
    const bool on_gpu = loc == "managed-gpu";
#if CUDART_VERSION >= 13000
    cudaMemLocation target{};
    target.type = on_gpu ? cudaMemLocationTypeDevice : cudaMemLocationTypeHost;
    target.id = 0;
    cudaMemLocation cpu{}; cpu.type = cudaMemLocationTypeHost;
    cudaMemLocation gpu{}; gpu.type = cudaMemLocationTypeDevice; gpu.id = 0;
    CUDACHECK(cudaMemAdvise(p, allocated, cudaMemAdviseSetPreferredLocation, target));
    CUDACHECK(cudaMemAdvise(p, allocated, cudaMemAdviseSetAccessedBy, cpu));
    CUDACHECK(cudaMemAdvise(p, allocated, cudaMemAdviseSetAccessedBy, gpu));
    CUDACHECK(cudaMemPrefetchAsync(p, allocated, target, 0, 0));
#else
    const int target = on_gpu ? 0 : cudaCpuDeviceId;
    CUDACHECK(cudaMemAdvise(p, allocated, cudaMemAdviseSetPreferredLocation, target));
    CUDACHECK(cudaMemAdvise(p, allocated, cudaMemAdviseSetAccessedBy, cudaCpuDeviceId));
    CUDACHECK(cudaMemAdvise(p, allocated, cudaMemAdviseSetAccessedBy, 0));
    CUDACHECK(cudaMemPrefetchAsync(p, allocated, target, 0));
#endif
    CUDACHECK(cudaDeviceSynchronize());
    *host = *device = (uint64_t*)p;
    cudaPointerAttributes attr{}; CUDACHECK(cudaPointerGetAttributes(&attr, p));
    CHECK(attr.type == cudaMemoryTypeManaged);
    int preferred = cudaInvalidDeviceId, prefetched = cudaInvalidDeviceId;
    CUDACHECK(cudaMemRangeGetAttribute(&preferred, sizeof preferred, cudaMemRangeAttributePreferredLocation, p, allocated));
    CUDACHECK(cudaMemRangeGetAttribute(&prefetched, sizeof prefetched, cudaMemRangeAttributeLastPrefetchLocation, p, allocated));
    CHECK(preferred == (on_gpu ? 0 : cudaCpuDeviceId));
    CHECK(prefetched == (on_gpu ? 0 : cudaCpuDeviceId));
    fprintf(stderr, "[mproxy] SHARED_MAP ring=%d field=%s policy=%s ptr=%p bytes=%zu allocated=%zu"
                    " preferred=%d last_prefetch=%d residency=unmeasured\n",
            ring, name, loc.c_str(), p, bytes, allocated, preferred, prefetched);
}

/* ------------------------- descriptor decode ------------------------- */
struct Desc { uint32_t bytes; uint64_t off; uint32_t flags; uint64_t payload; };
/* Returns false when slot `slot` has not been written for this lap yet.
 * `plain` pushes carry the lap parity in the top bit of BOTH words, so a
 * 16 B PCIe write torn into two 8 B halves is rejected rather than acted on;
 * the seq field is checked as well, which costs the host nothing. */
static inline bool read_desc(const uint64_t* d, uint64_t slot, const Cfg& c, Desc& o)
{
    /* w1 carries the validity field, so it is read FIRST and with acquire:
     * under the release store (--push fenced) that is what makes the later
     * read of w0 see the descriptor this seq belongs to. */
    /* These GCC atomics retain acquire/release ordering on Arm; replacing
     * them with volatile accesses would rely on x86 ordering accidentally.
     * The existing two-word validity/parity protocol remains unchanged. */
    uint64_t w1 = __atomic_load_n(d + 1, __ATOMIC_ACQUIRE);
    const uint64_t lap = slot / MPROXY_RING_SLOTS;
    if (c.push_plain && ((w1 >> 63) != ((lap + 1) & 1ull))) return false;
    uint64_t w0 = __atomic_load_n(d + 0, __ATOMIC_RELAXED);
    if (c.push_plain) {
        if ((w0 >> 63) != ((lap + 1) & 1ull)) return false;   /* torn 16 B write */
        w0 &= MP_MASK63; w1 &= MP_MASK63;
    }
    if (c.inline_desc) {
        if ((uint32_t)((w1 >> 48) & 0x7fffu) != (uint32_t)((lap + 1) & 0x7fffull)) return false;
        o.payload = w0;
        o.off     = w1 & 0xffffffffffull;
        o.flags   = (uint32_t)((w1 >> 40) & 0xffu);
        o.bytes   = (uint32_t)c.bytes;
    } else {
        if ((uint32_t)((w1 >> 32) & 0x7fffffffu) != (uint32_t)((lap + 1) & 0x7fffffffull)) return false;
        o.bytes   = (uint32_t)w0;
        o.off     = (w0 >> 32) | ((w1 & 0xffffull) << 32);
        o.flags   = (uint32_t)((w1 >> 16) & 0xffffu);
        o.payload = 0;
    }
    return true;
}

/* ------------------------- proxy thread ------------------------- */
struct Stage { uint64_t seen, posted, cqe, pub; };
/* Worker-local counters (SEC43 §6): one cache line per worker, written only
 * by that worker, read by the main thread at the window edges T0/T1 (and by
 * the debug thread). No shared fetch_add on the post path any more.
 *   posted  WRs handed to ibv_post_send (fifo-only: descriptors consumed)
 *   cqe     WRs retired by signaled CQEs (fifo-only: == posted)
 * Only rings [0, nrings_bg) -- the load rings -- are counted, so a reserved
 * probe ring does not leak into the carried rate; a probe that shares ring 0
 * is counted (unavoidable, and it is real traffic on that ring).          */
struct alignas(64) WorkerCtr {
    std::atomic<uint64_t> posted{0};
    std::atomic<uint64_t> cqe{0};
};
struct ProxyShared {
    const Cfg* cfg;
    struct ibv_mr* mr;
    CUdeviceptr lbase;
    uint64_t rbase; uint32_t rkey;
    size_t src_off;
    std::vector<HostRing>* rings;
    std::atomic<int> stop{0};
    std::vector<WorkerCtr> wctr;
    int nrings_bg = 0;            /* rings counted by wctr (== cfg.rings unless latload) */
    int rank = 0;
    /* --stages-file: per-descriptor CPU-hop stamps for ring 0 */
    Stage* stage = nullptr; size_t stage_cap = 0;
    uint64_t tsc0 = 0;
#if MPROXY_HAVE_GDR
    gdr_mh_t gmh{};
#endif
    int cpu[64]; int numa[64];
};
struct Pending { int ring; uint64_t slot; };

static inline void publish_completed(ProxyShared* S, HostRing& hr, uint64_t v)
{
#if MPROXY_HAVE_GDR
    if (S->cfg->compl_gpu) { gdr_copy_to_mapping(S->gmh, hr.compl_bar, &v, sizeof v); return; }
#else
    (void)S;
#endif
    __atomic_store_n(hr.completed, v, __ATOMIC_RELEASE);
}

static void proxy_thread(ProxyShared* S, Qp* q, int tid)
{
    const Cfg& cfg = *S->cfg;
    int aff_ok = 1, aff_req = -1;
    if (cfg.cpu_base >= 0) {
        aff_req = cfg.cpu_base + tid;
        cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(aff_req, &cs);
        int rc = pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
        aff_ok = (rc == 0);
        if (rc) fprintf(stderr, "[mproxy] pthread_setaffinity_np t=%d cpu=%d failed: %s\n",
                        tid, aff_req, strerror(rc));
    }
    const int my_cpu = sched_getcpu(), my_numa = cpu_numa_node(my_cpu);
    if (tid < 64) { S->cpu[tid] = my_cpu; S->numa[tid] = my_numa; }
    /* SEC43 §6: achieved affinity of EVERY worker. ok=1 also when no pin was
     * requested (req=-1): the line then records where the scheduler put it. */
    fprintf(stderr, "[mproxy] AFFINITY t=%d cpu=%d numa=%d ok=%d req=%d pe=%d\n",
            tid, my_cpu, my_numa, aff_ok, aff_req, S->rank);
    WorkerCtr& ctr = S->wctr[tid];
    std::vector<int> mine;
    for (int r = tid; r < cfg.rings; r += cfg.threads) mine.push_back(r);
    std::vector<Pending> pend; pend.reserve(4096);
    const int depth = 1024;               /* SQ depth (create_rc_qp)        */
    int outstanding = 0, since_sig = 0;
    struct ibv_send_wr wr[64]; struct ibv_sge sge[64];
    struct ibv_wc wc[64];
    uint64_t inl[64];                     /* host copy of an inline payload */
    Stage* stg = (tid == 0) ? S->stage : nullptr;

    /* --worker fifo-only: the CPU side of the handoff and
     * nothing else. Take up to `chain` ready descriptors from each ring in
     * slot order (a SIGNAL flag or --sig-every ends the batch, as it ends a
     * chain below), advance `consumed` exactly as the post path does, then
     * publish `completed` = tail exactly as the CQE path would -- but no WR
     * is built or posted and the QP/CQ are never touched. Both counters
     * count consumed descriptors. --stages-file: post/cqe/pub collapse onto
     * the publish stamp. */
    if (cfg.fifo_only) {
        while (!S->stop.load(std::memory_order_relaxed)) {
            for (int r : mine) {
                HostRing& hr = (*S->rings)[r];
                int nd = 0;
                while (nd < cfg.chain) {
                    const uint64_t slot = hr.tail;
                    const uint64_t* d = hr.slots + 2 * (slot & (MPROXY_RING_SLOTS - 1));
                    Desc de;
                    if (!read_desc(d, slot, cfg, de)) break;           /* not written yet */
                    if (stg && r == 0 && slot < S->stage_cap) stg[slot].seen = rdtsc_();
                    ++hr.tail; ++nd;
                    bool sig = (de.flags & MPROXY_FLAG_SIGNAL) || (++since_sig >= cfg.sig_every);
                    if (sig) { since_sig = 0; break; }
                }
                if (nd) {
                    __atomic_store_n(hr.consumed, hr.tail, __ATOMIC_RELEASE);
                    publish_completed(S, hr, hr.tail);
                    if (stg && r == 0) {
                        const uint64_t t = rdtsc_();
                        for (uint64_t s2 = hr.tail - nd; s2 < hr.tail && s2 < S->stage_cap; ++s2) {
                            stg[s2].posted = t; stg[s2].cqe = t; stg[s2].pub = t;
                        }
                    }
                    if (r < S->nrings_bg) {
                        ctr.posted.store(ctr.posted.load(std::memory_order_relaxed) + nd, std::memory_order_relaxed);
                        ctr.cqe.store(ctr.cqe.load(std::memory_order_relaxed) + nd, std::memory_order_relaxed);
                    }
                }
            }
        }
        return;
    }

    while (!S->stop.load(std::memory_order_relaxed)) {
        /* 1. completions: a signaled CQE retires every earlier WR on this QP */
        int n = ibv_poll_cq(q->cq, 64, wc);
        const uint64_t t_cqe = (n > 0 && stg) ? rdtsc_() : 0;
        for (int i = 0; i < n; ++i) {
            if (wc[i].status != IBV_WC_SUCCESS) {
                fprintf(stderr, "[mproxy] t%d WC error %d (%s)\n", tid, wc[i].status,
                        ibv_wc_status_str(wc[i].status));
                S->stop.store(2); return;
            }
            /* wr_id = ring << 48 | slot. WRs complete in order on one QP and a
             * signaled WR always ends a chain, so the prefix of `pend` up to
             * this (ring, slot) is exactly what completed. */
            const int up_ring = (int)(wc[i].wr_id >> 48);
            const uint64_t up_slot = wc[i].wr_id & ((1ull << 48) - 1);
            /* Proxy tail: the counter is monotonic, so one publish per ring
             * per CQE is what a proxy owes -- the earlier loop published every retired slot,
             * i.e. 64 GDRCopy BAR writes (~6.5 us) after each signaled WR of
             * an rtt run with --sig-every 64, one rtt sample in 64 at +15 us
             * (p99 21 us). Publish once per contiguous run of one ring.     */
            size_t k = 0; uint64_t ncq = 0;
            int pub_ring = -1; uint64_t pub_val = 0;
            const size_t k0 = 0;
            while (k < pend.size()) {
                if (pend[k].ring != pub_ring) {
                    if (pub_ring >= 0) publish_completed(S, (*S->rings)[pub_ring], pub_val);
                    pub_ring = pend[k].ring;
                }
                pub_val = pend[k].slot + 1;
                if (pend[k].ring < S->nrings_bg) ++ncq;
                bool last = (pend[k].slot == up_slot && pend[k].ring == up_ring);
                ++k; --outstanding;
                if (last) break;
            }
            if (pub_ring >= 0) publish_completed(S, (*S->rings)[pub_ring], pub_val);
            if (stg) {
                const uint64_t t_pub = rdtsc_();
                for (size_t j = k0; j < k; ++j)
                    if (pend[j].ring == 0 && pend[j].slot < S->stage_cap) {
                        stg[pend[j].slot].cqe = t_cqe; stg[pend[j].slot].pub = t_pub;
                    }
            }
            pend.erase(pend.begin(), pend.begin() + k);
            if (ncq) ctr.cqe.store(ctr.cqe.load(std::memory_order_relaxed) + ncq, std::memory_order_relaxed);
        }
        /* 2. descriptors: for each ring, take up to `chain` ready descriptors */
        for (int r : mine) {
            HostRing& hr = (*S->rings)[r];
            int nwr = 0;
            size_t first_pend = pend.size();
            while (nwr < cfg.chain && outstanding + nwr < depth - 1) {
                uint64_t slot = hr.tail;
                const uint64_t* d = hr.slots + 2 * (slot & (MPROXY_RING_SLOTS - 1));
                Desc de;
                if (!read_desc(d, slot, cfg, de)) break;               /* not written yet */
                if (stg && r == 0 && slot < S->stage_cap) stg[slot].seen = rdtsc_();
                ++hr.tail;
                bool sig = (de.flags & MPROXY_FLAG_SIGNAL) || (++since_sig >= cfg.sig_every);
                if (sig) since_sig = 0;
                if (cfg.inline_desc) {
                    /* No local source: the payload came in the descriptor and
                     * ibv_post_send copies it out of `inl` before returning. */
                    inl[nwr] = de.payload;
                    sge[nwr].addr = (uint64_t)&inl[nwr];
                } else {
                    sge[nwr].addr = (uint64_t)S->lbase + S->src_off + de.off;
                }
                sge[nwr].length = de.bytes;
                sge[nwr].lkey = S->mr->lkey;
                memset(&wr[nwr], 0, sizeof wr[nwr]);
                wr[nwr].wr_id = ((uint64_t)r << 48) | slot;
                wr[nwr].sg_list = &sge[nwr]; wr[nwr].num_sge = 1;
                wr[nwr].opcode = IBV_WR_RDMA_WRITE;
                wr[nwr].send_flags = (sig ? IBV_SEND_SIGNALED : 0);
                /* IBV_SEND_INLINE: always with --inline on (the source is a
                 * host word); with --buf host --send-inline on it is the old
                 * knob that inlines out of the host payload buffer.        */
                if (cfg.inline_desc || (cfg.send_inline && (int)de.bytes <= cfg.inline_max))
                    wr[nwr].send_flags |= IBV_SEND_INLINE;
                wr[nwr].wr.rdma.remote_addr = S->rbase + de.off;
                wr[nwr].wr.rdma.rkey = S->rkey;
                if (nwr) wr[nwr - 1].next = &wr[nwr];
                pend.push_back({r, slot});
                /* a signaled WR ends the chain so wr_id/ring tagging stays simple */
                ++nwr;
                if (sig) break;
            }
            if (nwr) {
                struct ibv_send_wr* bad = nullptr;
                int rc = ibv_post_send(q->qp, &wr[0], &bad);
                if (rc) { fprintf(stderr, "[mproxy] t%d ibv_post_send rc=%d\n", tid, rc); S->stop.store(2); return; }
                const uint64_t t_post = stg ? rdtsc_() : 0;
                if (stg) for (size_t k = first_pend; k < pend.size(); ++k)
                    if (pend[k].ring == 0 && pend[k].slot < S->stage_cap) stg[pend[k].slot].posted = t_post;
                outstanding += nwr;
                if (r < S->nrings_bg)
                    ctr.posted.store(ctr.posted.load(std::memory_order_relaxed) + nwr, std::memory_order_relaxed);
                __atomic_store_n(hr.consumed, hr.tail, __ATOMIC_RELEASE);
            }
        }
    }
}

/* ------------------------- stats ------------------------- */
struct Stats { uint64_t mn, p10, p50, p90, p99, p999, mx; double mean; };
static Stats summarize(std::vector<uint64_t> v) {
    Stats s{}; if (v.empty()) return s;
    double sum = 0; for (uint64_t x : v) sum += (double)x; s.mean = sum / v.size();
    std::sort(v.begin(), v.end());
    auto q = [&](double p) { return v[std::min(v.size() - 1, (size_t)(v.size() * p))]; };
    s.mn = v.front(); s.mx = v.back(); s.p10 = q(.1); s.p50 = q(.5); s.p90 = q(.9); s.p99 = q(.99); s.p999 = q(.999);
    return s;
}

/* ------------------------- main ------------------------- */
int main(int argc, char** argv)
{
    for (int i = 1; i < argc; ++i)                /* usage without MPI/GPU/NIC */
        if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) { usage(stdout); return 0; }
    Cfg cfg; parse(cfg, argc, argv);
    int rank = 0, nranks = 1;
    if (!cfg.local) {
        CHECK(MPI_Init(&argc, &argv) == MPI_SUCCESS);
        g_mpi_initialized = true;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &nranks);
        CHECK(nranks == 2);
    } else {
        fprintf(stderr, "[mproxy] LOCAL ranks=1 mpi=disabled nic=disabled worker=fifo-only\n");
    }
    const bool is_rtt = cfg.mode == "rtt", is_latload = cfg.mode == "latload",
               is_msgrate = cfg.mode == "msgrate", is_ack = cfg.mode == "ack",
               is_seam = cfg.mode == "seam";
    SeamHost H;                               /* --mode seam (regseam.cuh) */
    for (auto& kv : cfg.seam_opts) CHECK(seam_parse(H, kv.first, kv.second));
    const int driver = (rank == 0);
    calibrate_tsc();

    mp_opts_t opts;
    opts.push_plain = cfg.push_plain; opts.inline_desc = cfg.inline_desc;
    opts.consumed_cache = cfg.consumed_cache; opts.single_prod = cfg.single_prod;
    opts.compl_gpu = cfg.compl_gpu;

    /* --- SEC43 §3/§6: ring geometry, printed and checked BEFORE anything is
     * allocated. probe_ring / nrings_bg are the latload ring assignment
     * (CTA b -> ring b % nrings_bg; the probe takes the last ring unless
     * --probe-ring same or R < 2, in which case it shares ring 0). */
    const int probe_ring = (cfg.probe_ring == "same" || cfg.rings < 2) ? 0 : cfg.rings - 1;
    const int nrings_bg  = (cfg.probe_ring == "same" || cfg.rings < 2) ? cfg.rings : cfg.rings - 1;
    const int nprod = is_ack ? cfg.ctas * cfg.cta_threads : 1;   /* ack producers, all on ring 0 */
    int producers_per_queue = 1, queues = 1, probe_queue = 0; const char* bg_map = "per-cta";
    if (is_latload) {
        queues = nrings_bg; probe_queue = probe_ring;
        if (cfg.bg_ctas > 0) {
            producers_per_queue = ((cfg.bg_ctas + nrings_bg - 1) / nrings_bg) * cfg.bg_threads
                                + (probe_ring == 0 ? 1 : 0);
        }
    } else if (is_msgrate) {
        queues = cfg.rings; bg_map = "per-thread"; probe_queue = -1;
        producers_per_queue = (cfg.ctas * cfg.cta_threads + cfg.rings - 1) / cfg.rings;
    } else if (is_ack) {
        queues = 1; bg_map = "per-thread"; producers_per_queue = nprod;
    } else if (is_seam) {
        queues = cfg.rings; bg_map = "per-cta"; probe_queue = -1;
        producers_per_queue = (H.grid + cfg.rings - 1) / cfg.rings;
    }
    /* producer=single is a one-GPU-thread optimisation; on a shared ring the
     * head must stay atomic. opts_probe is what the
     * probe kernel gets; opts (the CSV knob tag) is unchanged. */
    mp_opts_t opts_probe = opts;
    const bool shared_probe = (is_latload && probe_ring == 0 && cfg.bg_ctas > 0) || (is_ack && nprod > 1);
    if (cfg.single_prod && shared_probe) {
        opts_probe.single_prod = 0;
        if (driver) fprintf(stderr, "[mproxy] producer=single downgraded to atomic (shared ring)\n");
    }
    if (driver) {
        fprintf(stderr, "[bench] GEOM producers_per_queue=%d queues=%d queue_slots=%d probe_queue=%d"
                        " bg_map=%s bg_pace_ns=%u worker=%s\n",
                producers_per_queue, queues, MPROXY_RING_SLOTS, probe_queue, bg_map,
                cfg.bg_pace_ns, cfg.fifo_only ? "fifo-only" : "normal");
        if (producers_per_queue > MPROXY_RING_SLOTS)
            fprintf(stderr, "[bench] GEOM OVERSUBSCRIBED producers_per_queue=%d > queue_slots=%d%s\n",
                    producers_per_queue, MPROXY_RING_SLOTS,
                    cfg.allow_oversub ? " (--allow-oversub: continuing)" : "");
    }
    if (producers_per_queue > MPROXY_RING_SLOTS && !cfg.allow_oversub) {
        mp_finalize(); return 5;                 /* both ranks decide identically */
    }

    CUCHECK(cuInit(0)); CUDACHECK(cudaSetDevice(0));
    CUdevice cudev; CUCHECK(cuDeviceGet(&cudev, 0));
    CUcontext cuctx; CUCHECK(cuDevicePrimaryCtxRetain(&cuctx, cudev)); CUCHECK(cuCtxSetCurrent(cuctx));
    check_shared_capabilities(cfg, 0);

    /* layout: dst region [0, src_off), src region [src_off, 2*src_off) */
    const size_t stride = std::max<size_t>(64, round_up(cfg.bytes, 8));
    const size_t nslots = (is_msgrate || is_ack) ? (size_t)cfg.ctas * cfg.cta_threads
                        : is_latload ? (size_t)cfg.bg_ctas * cfg.bg_threads + 1 : 1;
    const size_t src_off = is_seam ? round_up(seam_region_bytes(H.grid, seam_max_bytes(H)), (size_t)g_psz)
                                   : round_up(std::max<size_t>(nslots * stride, 1 << 20), (size_t)g_psz);
    const size_t buf_sz = 2 * src_off;
    const size_t flag_off = is_latload ? (size_t)cfg.bg_ctas * cfg.bg_threads * stride : 0;
    /* --push plain carries the lap parity in bit 63 of w0, which the pointer
     * descriptor shares with off bit 31. Offsets stay below 2 GiB here. */
    CHECK(!cfg.push_plain || cfg.inline_desc || src_off < (1ull << 31));

    /* --local keeps the benchmark's payload allocation for kernel compatibility,
     * but has no MR, QP, CQ, peer exchange, or dependency on a NIC device. */
    struct ibv_context* ctx = nullptr;
    struct ibv_pd* pd = nullptr;
    struct ibv_port_attr pattr = {};
    union ibv_gid gid = {};
    if (!cfg.local) {
        int ndev = 0; struct ibv_device** devs = ibv_get_device_list(&ndev); CHECK(devs);
        struct ibv_device* dev = nullptr;
        for (int i = 0; i < ndev; ++i) if (cfg.dev == ibv_get_device_name(devs[i])) dev = devs[i];
        CHECK(dev);
        ctx = ibv_open_device(dev); CHECK(ctx);
        ibv_free_device_list(devs);
        pd = ibv_alloc_pd(ctx); CHECK(pd);
        CHECK(ibv_query_port(ctx, cfg.port, &pattr) == 0);
        if (cfg.gid_idx >= 0) CHECK(ibv_query_gid(ctx, cfg.port, cfg.gid_idx, &gid) == 0);
    }
    const bool hostbuf = (cfg.buf == "host");
    CUdeviceptr buf; struct ibv_mr* mr = nullptr;
    if (hostbuf) {
        void* hp; CUDACHECK(cudaHostAlloc(&hp, buf_sz, cudaHostAllocMapped));
        memset(hp, 0, src_off); memset((char*)hp + src_off, 0xA5, src_off);
        buf = (CUdeviceptr)hp;  /* UVA: same address valid on the GPU */
        if (!cfg.local) mr = ibv_reg_mr(pd, hp, buf_sz,
                        IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ);
    } else {
        buf = gpu_alloc_aligned(buf_sz);
        CUCHECK(cuMemsetD8(buf, 0, src_off));
        CUCHECK(cuMemsetD8(buf + src_off, 0xA5, src_off));
        if (!cfg.local) mr = reg_gpu_dmabuf(pd, buf, buf_sz);
    }
    CHECK(cfg.local || mr);
    std::vector<Qp> qps(cfg.threads);
    std::vector<Wire> mine(cfg.threads), theirs(cfg.threads);
    if (!cfg.local) {
        for (int t = 0; t < cfg.threads; ++t) {
            qps[t] = create_rc_qp(ctx, pd, 1024);
            mine[t] = Wire{ qps[t].qp->qp_num, (uint32_t)(0x2000 + t), mr->rkey, pattr.lid, (uint64_t)buf, {} };
            if (cfg.gid_idx >= 0) memcpy(mine[t].gid, gid.raw, 16);
        }
        MPI_Sendrecv(mine.data(), sizeof(Wire) * cfg.threads, MPI_BYTE, 1 - rank, 7,
                     theirs.data(), sizeof(Wire) * cfg.threads, MPI_BYTE, 1 - rank, 7,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        for (int t = 0; t < cfg.threads; ++t) connect_rc_qp(qps[t], cfg, theirs[t], mine[t].psn);
    }

    /* --- completion counters: host-pinned, or GPU memory via GDRCopy --- */
    ProxyShared S;
#if MPROXY_HAVE_GDR
    gdr_t gdr = nullptr; gdr_mh_t gmh{}; void* gdr_va = nullptr; CUdeviceptr cbuf = 0;
    const size_t GPU_PAGE = 65536;
#endif
    if (cfg.compl_gpu) {
#if MPROXY_HAVE_GDR
        CHECK((size_t)cfg.rings * 128 <= GPU_PAGE);
        CUdeviceptr raw = 0; CUCHECK(cuMemAlloc(&raw, 2 * GPU_PAGE));
        cbuf = (CUdeviceptr)round_up((size_t)raw, GPU_PAGE);
        CUCHECK(cuMemsetD8(cbuf, 0, GPU_PAGE));
        gdr = gdr_open();
        if (!gdr) { fprintf(stderr, "[mproxy] gdr_open failed (%s): --compl gpu unavailable\n",
                            strerror(errno)); mp_abort(6); }
        CHECK(gdr_pin_buffer(gdr, (unsigned long)cbuf, GPU_PAGE, 0, 0, &gmh) == 0);
        CHECK(gdr_map(gdr, gmh, &gdr_va, GPU_PAGE) == 0);
        gdr_info_t info; CHECK(gdr_get_info_v2(gdr, gmh, &info) == 0);
        const size_t moff = (size_t)cbuf - (size_t)info.va;
        S.gmh = gmh;
        int gmaj = 0, gmin = 0; gdr_runtime_get_version(&gmaj, &gmin);
        if (driver) fprintf(stderr, "[mproxy] gdrcopy %d.%d mapping va=%p off=%zu type=%d\n",
                            gmaj, gmin, gdr_va, moff, (int)info.mapping_type);
        (void)moff;
#else
        fprintf(stderr, "[mproxy] built without gdrcopy: --compl gpu unavailable\n");
        mp_abort(6);
#endif
    }

    /* --- rings --- */
    std::vector<HostRing> rings(cfg.rings);
    std::vector<mproxy_ring_t> dring(cfg.rings);
    for (int r = 0; r < cfg.rings; ++r) {
        alloc_shared(&rings[r].slots, &dring[r].slots, MPROXY_RING_SLOTS * 16, cfg.ring_loc, "slots", r);
        alloc_shared(&rings[r].completed, &dring[r].completed, 128, cfg.ack_loc, "completed", r);
        alloc_shared(&rings[r].consumed, &dring[r].consumed, 128, cfg.ack_loc, "consumed", r);
        rings[r].compl_bar = nullptr;
        CUDACHECK(cudaMalloc(&rings[r].head_dev, 128)); CUDACHECK(cudaMemset(rings[r].head_dev, 0, 128));
        dring[r].head = rings[r].head_dev;
#if MPROXY_HAVE_GDR
        if (cfg.compl_gpu) {
            gdr_info_t info; CHECK(gdr_get_info_v2(gdr, gmh, &info) == 0);
            const size_t moff = (size_t)cbuf - (size_t)info.va;
            rings[r].compl_bar = (char*)gdr_va + moff + (size_t)r * 128;
            dring[r].completed = (uint64_t*)(cbuf + (CUdeviceptr)r * 128);
        }
#endif
    }
    mproxy_ring_t* d_rings; CUDACHECK(cudaMalloc(&d_rings, sizeof(mproxy_ring_t) * cfg.rings));
    CUDACHECK(cudaMemcpy(d_rings, dring.data(), sizeof(mproxy_ring_t) * cfg.rings, cudaMemcpyHostToDevice));

    /* --- proxy threads --- */
    S.cfg = &cfg; S.mr = mr; S.lbase = buf; S.rbase = theirs[0].raddr;
    S.rkey = theirs[0].rkey; S.src_off = src_off; S.rings = &rings;
    S.rank = rank; S.nrings_bg = is_latload ? nrings_bg : cfg.rings;
    S.wctr = std::vector<WorkerCtr>(cfg.threads);
    for (int t = 0; t < 64; ++t) { S.cpu[t] = -1; S.numa[t] = -1; }
    /* sum of the worker-local counters (debug line, window edges) */
    auto wsum = [&](uint64_t& posted, uint64_t& cqe) {
        posted = 0; cqe = 0;
        for (int t = 0; t < cfg.threads; ++t) {
            posted += S.wctr[t].posted.load(std::memory_order_relaxed);
            cqe    += S.wctr[t].cqe.load(std::memory_order_relaxed);
        }
    };
    std::vector<Stage> stagebuf;
    if (!cfg.stages.empty()) {
        S.stage_cap = (size_t)cfg.warmup + cfg.iters + 128;
        stagebuf.assign(S.stage_cap, Stage{0, 0, 0, 0});
        S.stage = stagebuf.data();
    }
    S.tsc0 = rdtsc_();
    std::vector<std::thread> th;
    for (int t = 0; t < cfg.threads; ++t) th.emplace_back(proxy_thread, &S, &qps[t], t);
    std::thread dbg;
    if (getenv("MPROXY_DEBUG")) dbg = std::thread([&]() {
        while (!S.stop.load()) {
            sleep(2);
            uint64_t head = 0; cuMemcpyDtoH(&head, (CUdeviceptr)rings[0].head_dev, 8);
            uint64_t wp, wc; wsum(wp, wc);
            fprintf(stderr, "[mproxy dbg] pe=%d head=%llu consumed=%llu completed=%llu posted=%llu cqe=%llu\n",
                    rank, (unsigned long long)head, (unsigned long long)*rings[0].consumed,
                    (unsigned long long)*rings[0].completed,
                    (unsigned long long)wp, (unsigned long long)wc);
        }
    });
    mp_barrier();

    /* --- seam (regseam.cuh) --- */
    if (is_seam) {
        CHECK(!hostbuf && !cfg.inline_desc && !cfg.fifo_only);
        static char btag[256];
        snprintf(btag, sizeof btag, "T%d_R%d_B%d%s%s%s%s%s%s%s%s", cfg.threads, cfg.rings, cfg.chain,
                 cfg.push_plain ? "_pl" : "", cfg.consumed_cache ? "_cc" : "",
                 cfg.single_prod ? "_sp(ignored)" : "", cfg.compl_gpu ? "_cg" : "",
                 cfg.ring_loc != "pinned" ? "_ring-" : "", cfg.ring_loc != "pinned" ? cfg.ring_loc.c_str() : "",
                 cfg.ack_loc != "pinned" ? "_ack-" : "", cfg.ack_loc != "pinned" ? cfg.ack_loc.c_str() : "");
        auto now_ns_static = []() { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
                                    return (double)t.tv_sec * 1e9 + (double)t.tv_nsec; };
        H.impl = "mproxy"; H.build = btag; H.driver = driver;
        {
            char nb[256];
            snprintf(nb, sizeof nb, "ring_per_cta_mod_R;atomic_head;cpu_base=%d;sig_every=%d;buf=gpu;worker_cpu0=%d;numa0=%d",
                     cfg.cpu_base, cfg.sig_every, S.cpu[0], S.numa[0]);
            H.notes = nb;
        }
#ifdef SEAM_V2
        {
            char tb2[300]; snprintf(tb2, sizeof tb2, "%s-%s", btag, SEAM_OPT_TAG);
            snprintf(btag, sizeof btag, "%s", tb2);
        }
        const size_t region = seam_region_bytes_host(H);
        CHECK(region <= src_off);
        CUCHECK(cuMemsetD8(buf, 0, buf_sz));                /* both ranks: clean slots */
        uint64_t* d_last; CUDACHECK(cudaMalloc(&d_last, sizeof(uint64_t) * H.grid));
        CUDACHECK(cudaMemset(d_last, 0, sizeof(uint64_t) * H.grid));
        SeamNet net{}; net.rings = d_rings; net.nrings = cfg.rings; net.o = opts;
        net.o.single_prod = 0;                              /* shared ring: atomic head */
        net.bytes = 8; net.stride = 64; net.signal_all = 1; net.last_slot = d_last;
        const uint64_t scratch_off = seam2_scratch_off(H.grid, seam_max_bytes(H), H.iters);
        H.drain_posts = cfg.rings;                          /* one signaled descriptor per ring */
        H.barrier = [&]() { CUDACHECK(cudaDeviceSynchronize()); mp_barrier(); };
        H.allreduce_min = [&](int v) { int o = v; MPI_Allreduce(&v, &o, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD); return o; };
        H.allgather_u64 = [&](const uint64_t* in, uint64_t* o, int n) {
            MPI_Allgather(in, n, MPI_UINT64_T, o, n, MPI_UINT64_T, MPI_COMM_WORLD);
        };
        H.set_cell = [&](int, int state) { net.signal_all = (state == S2_ACTIVE_SIG64) ? 0 : 1; };
        H.drain_launch = [&]() { k_seam_drain_mp<<<cfg.rings, 1>>>(d_rings, net.o, scratch_off); };
        H.drain_finish = [&]() {
            CUDACHECK(cudaDeviceSynchronize()); CUDACHECK(cudaGetLastError());
            if (S.stop.load() == 2) { fprintf(stderr, "[mproxy] seam: worker error during drain\n"); mp_abort(4); }
        };
        H.stamp_src = [&](uint32_t s, int bytes, int reps, int nev) {
            seam2_fill_src((void*)(buf + src_off), H.grid, bytes, reps, nev, s);
        };
        H.check_dst = [&](uint32_t s, int bytes, int reps, int nev, long long* b, long long* p, long long* c) {
            seam2_check_dst((void*)buf, H.grid, bytes, reps, nev, s, b, p, c);
        };
        H.iters_bound = nullptr;                            /* the push waits for ring space itself */
        H.acct = [&]() {
            SeamAcct A; long long hsum = 0, csum = 0;
            for (int r = 0; r < cfg.rings; ++r) {
                uint64_t hv = 0, cv = 0;
                CUDACHECK(cudaMemcpy(&hv, rings[r].head_dev, 8, cudaMemcpyDeviceToHost));
                if (rings[r].compl_bar) memcpy(&cv, rings[r].compl_bar, 8); else cv = *rings[r].completed;
                hsum += (long long)hv; csum += (long long)cv;
            }
            uint64_t wp, wc; wsum(wp, wc);
            A.posted = hsum; A.completed = csum; A.errors = S.stop.load() == 2 ? 1 : 0;
            A.aux1 = (long long)wp; A.aux2 = (long long)wc;
            return A;
        };
        std::vector<SeamKern2> K = SEAM2_KERNS;
        const double t_seam0 = now_ns_static();
        uint64_t wp0, wc0; wsum(wp0, wc0);
        seam2_run(H, K, net, stdout);
#else
        const size_t region = seam_region_bytes(H.grid, seam_max_bytes(H));
        CHECK(region <= src_off);
        CUCHECK(cuMemsetD8(buf, 0, buf_sz));                /* both ranks: clean slots */
        uint64_t* d_last; CUDACHECK(cudaMalloc(&d_last, sizeof(uint64_t) * H.grid));
        CUDACHECK(cudaMemset(d_last, 0, sizeof(uint64_t) * H.grid));
        SeamNet net{}; net.rings = d_rings; net.nrings = cfg.rings; net.o = opts;
        net.o.single_prod = 0;                              /* shared ring: atomic head */
        net.bytes = 8; net.stride = 64; net.signal_all = 0; net.last_slot = d_last;
        const uint64_t scratch_off = (uint64_t)H.grid * SEAM_MAX_EV * seam_stride(seam_max_bytes(H));
        H.barrier = [&]() { CUDACHECK(cudaDeviceSynchronize()); mp_barrier(); };
        H.allreduce_min = [&](int v) { int o = v; MPI_Allreduce(&v, &o, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD); return o; };
        H.set_cell = [&](int bytes, int wait) { net.bytes = bytes; net.stride = seam_stride(bytes); net.signal_all = wait; };
        H.drain = [&]() {
            k_seam_drain_mp<<<cfg.rings, 1>>>(d_rings, net.o, scratch_off);
            CUDACHECK(cudaDeviceSynchronize());
            if (S.stop.load() == 2) { fprintf(stderr, "[mproxy] seam: worker error during drain\n"); mp_abort(4); }
        };
        H.stamp_src = [&](uint64_t s, int bytes) { seam_fill_src((void*)(buf + src_off), H.grid, bytes, s); };
        H.check_dst = [&](uint64_t s, int bytes, int nev) {
            const long bad = seam_count_bad((void*)buf, H.grid, nev, bytes, s);
            if (bad) fprintf(stderr, "[mproxy] seam VALIDATE bytes=%d mismatched=%ld\n", bytes, bad);
            return bad == 0 ? 1 : 0;
        };
        H.iters_bound = nullptr;                            /* the push waits for ring space itself */
        std::vector<SeamKern> K = SEAM_ALL_KERNS;
        const double t_seam0 = now_ns_static();
        uint64_t wp0, wc0; wsum(wp0, wc0);
        seam_run(H, K, net, stdout);
#endif /* SEAM_V2 */
        uint64_t wp1, wc1; wsum(wp1, wc1);
        const double t_seam1 = now_ns_static();
        fprintf(stderr, "[mproxy] SEAMWORKER pe=%d threads=%d rings=%d chain=%d cpu0=%d numa0=%d posted=%llu cqe=%llu "
                        "elapsed_ms=%.1f (workers spin 100%% of it)\n",
                rank, cfg.threads, cfg.rings, cfg.chain, S.cpu[0], S.numa[0],
                (unsigned long long)(wp1 - wp0), (unsigned long long)(wc1 - wc0), (t_seam1 - t_seam0) / 1e6);
        mp_barrier();
        S.stop.store(1);
        for (auto& t : th) t.join();
        if (dbg.joinable()) dbg.join();
#if MPROXY_HAVE_GDR
        if (cfg.compl_gpu && gdr) { gdr_unmap(gdr, gmh, gdr_va, GPU_PAGE); gdr_unpin_buffer(gdr, gmh); gdr_close(gdr); }
#endif
        for (auto& q : qps) { if (q.qp) ibv_destroy_qp(q.qp); if (q.cq) ibv_destroy_cq(q.cq); }
        if (mr) ibv_dereg_mr(mr); if (pd) ibv_dealloc_pd(pd); if (ctx) ibv_close_device(ctx);
        mp_finalize();
        return 0;
    }

    const size_t nsamples = (size_t)cfg.iters * nprod;   /* ack: one row per producer x iter */
    uint64_t* d_out; CUDACHECK(cudaMalloc(&d_out, sizeof(uint64_t) * nsamples));
    CUDACHECK(cudaMemset(d_out, 0, sizeof(uint64_t) * nsamples));
    volatile uint64_t* flag = (volatile uint64_t*)(buf + flag_off);
    uint64_t* flag_src = (uint64_t*)(buf + src_off + flag_off);

    auto launch = [&](int n, uint64_t* out, cudaStream_t s) {
        if (is_rtt || is_latload)
            k_mp_rtt<<<1, 1, 0, s>>>(d_rings, opts_probe, is_latload ? probe_ring : 0, flag, flag_src,
                                     flag_off, n, driver, driver ? 0ull : cfg.resp_delay_ns, out);
        else if (!driver) return;
        else if (cfg.mode == "issue") k_mp_lat<<<1, 1, 0, s>>>(d_rings, opts, cfg.bytes, n, 0, out);
        else if (cfg.mode == "putc")  k_mp_lat<<<1, 1, 0, s>>>(d_rings, opts, cfg.bytes, n, 1, out);
        else if (is_ack) k_mp_ack<<<cfg.ctas, cfg.cta_threads, 0, s>>>(d_rings, opts_probe, cfg.bytes, n, stride, out);
        else if (is_msgrate) k_mp_msgrate<<<cfg.ctas, cfg.cta_threads, 0, s>>>(d_rings, opts, cfg.rings, cfg.bytes, n, stride);
        else { fprintf(stderr, "unknown mode %s\n", cfg.mode.c_str()); mp_abort(2); }
    };
    /* warmup. rtt flag values restart at 1 each launch: reset the flag words. */
    auto reset_flags = [&]() {
        if (hostbuf) memset((void*)(buf + flag_off), 0, 8);
        else CUCHECK(cuMemsetD8(buf + flag_off, 0, 8));
        CUDACHECK(cudaDeviceSynchronize()); mp_barrier(); };
    reset_flags();
    launch(cfg.warmup, nullptr, 0); CUDACHECK(cudaDeviceSynchronize()); mp_barrier();
    reset_flags();
    const uint64_t stage_first = (uint64_t)cfg.warmup;   /* rows before this are warmup */

    cudaEvent_t e0, e1; CUDACHECK(cudaEventCreate(&e0)); CUDACHECK(cudaEventCreate(&e1));
    float ms = 0.f, bg_ms = 0.f; unsigned long long bg_posts = 0;
    /* SEC43 §2 window: offered (live_posts), posted and CQE-retired WRs of
     * this rank's workers between T0 (just before the probe launch) and T1
     * (probe stream synchronised, stop flag not yet set). M msg/s. */
    double win_offered_mmps = 0.0, win_posted_mmps = 0.0, win_cqe_mmps = 0.0, win_ms = 0.0;
    double win_all[2] = {0.0, 0.0};               /* Allgather of win_cqe_mmps  */
    auto now_ns = []() { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
                         return (double)t.tv_sec * 1e9 + (double)t.tv_nsec; };
    if (is_latload) {
        cudaStream_t s_probe, s_bg; CUDACHECK(cudaStreamCreate(&s_probe)); CUDACHECK(cudaStreamCreate(&s_bg));
        int *h_stop, *d_stop; unsigned long long* d_posts;
        CUDACHECK(cudaHostAlloc(&h_stop, sizeof(int), cudaHostAllocMapped)); *h_stop = 0;
        CUDACHECK(cudaHostGetDevicePointer(&d_stop, h_stop, 0));
        CUDACHECK(cudaMalloc(&d_posts, 8)); CUDACHECK(cudaMemset(d_posts, 0, 8));
        /* SEC43 §1: host-mapped handshake counters (device: atomicAdd) */
        unsigned int *h_started, *d_started; unsigned long long *h_live, *d_live;
        CUDACHECK(cudaHostAlloc(&h_started, 128, cudaHostAllocMapped)); memset(h_started, 0, 128);
        CUDACHECK(cudaHostGetDevicePointer(&d_started, h_started, 0));
        CUDACHECK(cudaHostAlloc(&h_live, 128, cudaHostAllocMapped)); memset(h_live, 0, 128);
        CUDACHECK(cudaHostGetDevicePointer(&d_live, h_live, 0));
        cudaEvent_t b0, b1; CUDACHECK(cudaEventCreate(&b0)); CUDACHECK(cudaEventCreate(&b1));
        if (cfg.bg_ctas > 0) {
            CUDACHECK(cudaEventRecord(b0, s_bg));
            const double t_launch = now_ns();
            k_mp_bgload<<<cfg.bg_ctas, cfg.bg_threads, 0, s_bg>>>(d_rings, opts, nrings_bg, cfg.bytes, stride,
                                                                 d_stop, d_posts, d_started, d_live, cfg.bg_pace_ns);
            CUDACHECK(cudaGetLastError());
            /* wait until every background CTA has completed its first batch */
            while (__atomic_load_n(h_started, __ATOMIC_ACQUIRE) < (unsigned)cfg.bg_ctas) {
                if (now_ns() - t_launch > 30e9) {
                    fprintf(stderr, "[bench] BGREADY timeout started=%u/%d pe=%d\n",
                            __atomic_load_n(h_started, __ATOMIC_ACQUIRE), cfg.bg_ctas, rank);
                    mp_abort(4);
                }
            }
            const double t_ready_ms = (now_ns() - t_launch) / 1e6;
            fprintf(stderr, "[bench] BGREADY ctas=%d settle_ms=%d t_ready_ms=%.3f pe=%d\n",
                    cfg.bg_ctas, cfg.bg_settle_ms, t_ready_ms, rank);
            if (cfg.bg_settle_ms > 0) usleep((useconds_t)cfg.bg_settle_ms * 1000);
        }
        mp_barrier();              /* ranks without background too */
        /* T0 */
        const unsigned long long P0 = __atomic_load_n(h_live, __ATOMIC_ACQUIRE);
        uint64_t W0p, W0c; wsum(W0p, W0c);
        const double T0 = now_ns();
        CUDACHECK(cudaEventRecord(e0, s_probe));
        launch(cfg.iters, d_out, s_probe);
        CUDACHECK(cudaEventRecord(e1, s_probe));
        CUDACHECK(cudaStreamSynchronize(s_probe));
        /* T1: probe done, background still running */
        const double T1 = now_ns();
        uint64_t W1p, W1c; wsum(W1p, W1c);
        const unsigned long long P1 = __atomic_load_n(h_live, __ATOMIC_ACQUIRE);
        CUDACHECK(cudaEventElapsedTime(&ms, e0, e1));
        win_ms = (T1 - T0) / 1e6;
        if (T1 > T0) {                            /* msgs/ns * 1e3 == M msg/s */
            win_offered_mmps = (double)(P1 - P0) / (T1 - T0) * 1e3;
            win_posted_mmps  = (double)(W1p - W0p) / (T1 - T0) * 1e3;
            win_cqe_mmps     = (double)(W1c - W0c) / (T1 - T0) * 1e3;
        }
        fprintf(stderr, "[mproxy] WIN posted=%.4f cqe=%.4f offered=%.4f win_ms=%.3f bg_ctas=%d pe=%d\n",
                win_posted_mmps, win_cqe_mmps, win_offered_mmps, win_ms, cfg.bg_ctas, rank);
        MPI_Allgather(&win_cqe_mmps, 1, MPI_DOUBLE, win_all, 1, MPI_DOUBLE, MPI_COMM_WORLD);
        if (cfg.bg_ctas > 0) {
            __atomic_store_n(h_stop, 1, __ATOMIC_RELEASE);
            CUDACHECK(cudaEventRecord(b1, s_bg)); CUDACHECK(cudaStreamSynchronize(s_bg));
            CUDACHECK(cudaEventElapsedTime(&bg_ms, b0, b1));
            CUDACHECK(cudaMemcpy(&bg_posts, d_posts, 8, cudaMemcpyDeviceToHost));
        }
    } else {
        CUDACHECK(cudaEventRecord(e0));
        launch(cfg.iters, d_out, 0);
        CUDACHECK(cudaEventRecord(e1));
        CUDACHECK(cudaDeviceSynchronize());
        CUDACHECK(cudaEventElapsedTime(&ms, e0, e1));
    }
    mp_barrier();

    /* knob tag: the CSV must say which floor variant produced the row */
    char knobs[192]; knobs[0] = 0;
    snprintf(knobs, sizeof knobs, "%s%s%s%s%s%s%s%s%s%s",
             cfg.push_plain ? "_pl" : "", cfg.inline_desc ? "_id" : "",
             cfg.consumed_cache ? "_cc" : "", cfg.single_prod ? "_sp" : "",
             cfg.compl_gpu ? "_cg" : "", cfg.local ? "_local" : "",
             cfg.ring_loc != "pinned" ? "_ring-" : "", cfg.ring_loc != "pinned" ? cfg.ring_loc.c_str() : "",
             cfg.ack_loc != "pinned" ? "_ack-" : "", cfg.ack_loc != "pinned" ? cfg.ack_loc.c_str() : "");
    if (driver) {
        char host[64]; gethostname(host, sizeof host);
        fprintf(stderr, "[mproxy] OPTS push=%s inline=%s consumed-cache=%s producer=%s compl=%s"
                        " resp_delay_ns=%llu host=%s cpu=%d numa=%d dev=%s tsc_ghz=%.4f worker=%s ring_loc=%s ack_loc=%s local=%d clock=%s\n",
                cfg.push_plain ? "plain" : "fenced", cfg.inline_desc ? "on" : "off",
                cfg.consumed_cache ? "on" : "off", cfg.single_prod ? "single" : "atomic",
                cfg.compl_gpu ? "gpu" : "host", (unsigned long long)cfg.resp_delay_ns,
                host, S.cpu[0], S.numa[0], cfg.dev.c_str(), g_tsc_ghz,
                cfg.fifo_only ? "fifo-only" : "normal", cfg.ring_loc.c_str(), cfg.ack_loc.c_str(), cfg.local,
                cpu_clock_source());
        if (is_ack)
            fprintf(stderr, "[mproxy] ACK worker=%s poll=completed[0] where=%s producers=%d ring=0"
                            " event=%s\n",
                    cfg.fifo_only ? "fifo-only" : "normal",
                    cfg.compl_gpu ? "gpu-mem(gdrcopy,ld.volatile)" : cfg.ack_loc == "pinned" ? "host-pinned(ld.acquire.sys)" : cfg.ack_loc == "managed-gpu" ? "managed-gpu(ld.acquire.sys)" : cfg.ack_loc == "system-host" ? "system-host(ld.acquire.sys)" : "managed-host(ld.acquire.sys)",
                    nprod, cfg.fifo_only ? "descriptor-consumed" : "cqe(put+completion)");
    }

    if (driver) {
        std::vector<uint64_t> h(nsamples);
        CUDACHECK(cudaMemcpy(h.data(), d_out, sizeof(uint64_t) * nsamples, cudaMemcpyDeviceToHost));
        Stats st = summarize(h);
        /* SEC43 §5: one line per probe sample, "iter,ns". ack with several
         * producers: iter = gtid * iters + i (unique; i = iter % iters). */
        if (!cfg.dump.empty()) { FILE* f = fopen(cfg.dump.c_str(), "w");
            if (f) { for (size_t i = 0; i < h.size(); ++i) fprintf(f, "%zu,%llu\n", i, (unsigned long long)h[i]); fclose(f); }
            else fprintf(stderr, "[mproxy] cannot write %s: %s\n", cfg.dump.c_str(), strerror(errno)); }
        uint64_t clk[2] = {0, 0}; CUDACHECK(cudaMemcpyFromSymbol(clk, g_mp_clk, sizeof clk));
        double sm_mhz = clk[1] ? (double)clk[0] * 1000.0 / (double)clk[1] : 0.0;
        char host[64]; gethostname(host, sizeof host);
        /* 24 shared columns, then the five SEC43 §3 columns on every row:
         * bg_win_mmps = this rank's CQE-retired WR rate in the probe window
         * (carried, not offered), bg_peer_win_mmps = the peer's, then the ring
         * geometry. Zero where there was no window (non-latload rows). */
        const char* HDR = "mode,host,transport,bytes,ctas,threads,iters,msgs,ms,mmps,gbps,p50_ns,p99_ns,pe,"
                          "sm_mhz,min_ns,p10_ns,p90_ns,p999_ns,max_ns,mean_ns,p50_first_ns,bg_ctas,bg_mmps"
                          ",bg_win_mmps,bg_peer_win_mmps,producers_per_queue,queues,queue_slots";
        if (cfg.header) printf("%s\n", HDR);
        const bool multi = is_msgrate || is_ack;
        long msgs = multi ? (long)cfg.iters * cfg.ctas * cfg.cta_threads : cfg.iters;
        double mmps = msgs / (ms * 1e3), gbps = (double)msgs * cfg.bytes / (ms * 1e6);
        double bg_mmps = bg_ms > 0.f ? (double)bg_posts / (bg_ms * 1e3) : 0.0;
        printf("mproxy_%s,%s,mproxy_T%d_R%d_B%d%s%s%s%s,%d,%d,%d,%d,%ld,%.4f,%.4f,%.4f,%llu,%llu,%d,%.1f,"
               "%llu,%llu,%llu,%llu,%llu,%.1f,0,%d,%.4f,%.4f,%.4f,%d,%d,%d\n",
               cfg.mode.c_str(), host, cfg.threads, cfg.rings, cfg.chain,
               hostbuf ? "_hostbuf" : "", cfg.send_inline ? "_inl" : "", knobs,
               cfg.fifo_only ? "_fo" : "", cfg.bytes,
               multi ? cfg.ctas : 1, multi ? cfg.cta_threads : 1, cfg.iters, msgs, ms, mmps, gbps,
               (unsigned long long)st.p50, (unsigned long long)st.p99, rank, sm_mhz,
               (unsigned long long)st.mn, (unsigned long long)st.p10, (unsigned long long)st.p90,
               (unsigned long long)st.p999, (unsigned long long)st.mx, st.mean, cfg.bg_ctas, bg_mmps,
               win_all[0], win_all[1], producers_per_queue, queues, MPROXY_RING_SLOTS);
        fflush(stdout);
    }
    /* validation: with --inline on the payload is MP_STAMP(i) and the target's
     * dst word must hold the LAST iteration's stamp (WRs on one RC QP are
     * ordered), which catches a lost or replayed tail. Otherwise the target's
     * dst bytes must hold 0xA5 (putc/issue/msgrate). rtt: flag == iters. */
    long bad_any = 0;
    {
        std::vector<uint8_t> h(src_off);
        if (hostbuf) memcpy(h.data(), (void*)buf, src_off);
        else CUCHECK(cuMemcpyDtoH(h.data(), buf, src_off));
        long bad = 0, total = 0;
        if (cfg.fifo_only) {
            /* no WR was posted, so the target holds nothing: nothing to check */
            if (!driver) fprintf(stderr, "[mproxy] VALIDATE mode=%s pe=%d inline=%d checked=0 mismatched=0 (fifo-only: no NIC traffic)\n",
                                 cfg.mode.c_str(), rank, cfg.inline_desc);
        }
        else if (is_rtt || is_latload) { uint64_t v; memcpy(&v, h.data() + flag_off, 8); total = 1; if (v != (uint64_t)cfg.iters) ++bad; }
        else if (!driver && cfg.inline_desc) {
            size_t ns = (is_msgrate || is_ack) ? (size_t)cfg.ctas * cfg.cta_threads : 1;
            const uint64_t want = MP_STAMP(is_msgrate ? cfg.iters : cfg.iters - 1) & MP_MASK63;
            for (size_t s = 0; s < ns; ++s) {
                uint64_t v = 0; memcpy(&v, h.data() + s * stride, std::min<size_t>(8, cfg.bytes));
                ++total; if (v != (want & ((cfg.bytes >= 8) ? ~0ull : ((1ull << (8 * cfg.bytes)) - 1)))) ++bad;
            }
        }
        else if (!driver) {
            size_t ns = (is_msgrate || is_ack) ? (size_t)cfg.ctas * cfg.cta_threads : 1;
            for (size_t s = 0; s < ns; ++s) for (int b = 0; b < cfg.bytes; ++b) { ++total; if (h[s * stride + b] != 0xA5) ++bad; }
        }
        if (total) fprintf(stderr, "[mproxy] VALIDATE mode=%s pe=%d inline=%d checked=%ld mismatched=%ld\n",
                           cfg.mode.c_str(), rank, cfg.inline_desc, total, bad);
        /* SEC43 §7: a mismatch on either rank makes both exit 3 (after cleanup) */
        if (cfg.local) bad_any = bad;
        else MPI_Allreduce(&bad, &bad_any, 1, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);
    }
    mp_barrier();
    S.stop.store(1);
    for (auto& t : th) t.join();
    if (dbg.joinable()) dbg.join();

    /* Local FIFO runs have no remote payload to validate. After GPU and
     * workers stop, check the exact produced/consumed/acknowledged counts.
     * This checks accounting, not every descriptor's payload or memory-model
     * correctness. No extra checks enter the measured worker/kernel loops. */
    if (cfg.local) {
        for (int r = 0; r < cfg.rings; ++r) {
            uint64_t producers = 0;
            if (is_msgrate) {
                const uint64_t total_producers = (uint64_t)cfg.ctas * cfg.cta_threads;
                if ((uint64_t)r < total_producers)
                    producers = (total_producers - 1 - r) / cfg.rings + 1;
            } else if (r == 0) producers = is_ack ? (uint64_t)nprod : 1;
            const uint64_t expected = producers * ((uint64_t)cfg.warmup + cfg.iters + (is_msgrate ? 2 : 0));
            uint64_t head = 0, completed = 0;
            CUDACHECK(cudaMemcpy(&head, rings[r].head_dev, sizeof head, cudaMemcpyDeviceToHost));
            if (cfg.compl_gpu) CUDACHECK(cudaMemcpy(&completed, dring[r].completed, sizeof completed, cudaMemcpyDeviceToHost));
            else completed = __atomic_load_n(rings[r].completed, __ATOMIC_ACQUIRE);
            const uint64_t consumed = __atomic_load_n(rings[r].consumed, __ATOMIC_ACQUIRE);
            const int bad = head != expected || rings[r].tail != expected || consumed != expected || completed != expected;
            bad_any += bad;
            fprintf(stderr, "[mproxy] LOCAL_VALIDATE ring=%d expected=%llu head=%llu tail=%llu consumed=%llu completed=%llu mismatched=%d\n",
                    r, (unsigned long long)expected, (unsigned long long)head, (unsigned long long)rings[r].tail,
                    (unsigned long long)consumed, (unsigned long long)completed, bad);
            if (cfg.ring_loc == "system-host" || cfg.ack_loc == "system-host")
                fprintf(stderr, "[mproxy] SHARED_MAP_AFTER ring=%d slots_first_page_numa=%d completed_first_page_numa=%d consumed_first_page_numa=%d\n",
                        r, page_numa_node(rings[r].slots), page_numa_node(rings[r].completed), page_numa_node(rings[r].consumed));
        }
    }

    /* --- CPU-hop stage decomposition (ring 0, this rank's proxy thread) --- */
    if (!cfg.stages.empty()) {
        char path[1024];
        snprintf(path, sizeof path, "%s.pe%d", cfg.stages.c_str(), rank);
        FILE* f = fopen(path, "w");
        if (f) {
            char host[64]; gethostname(host, sizeof host);
            fprintf(f, "host,pe,mode,knobs,cpu,numa,slot,seen_ns,post_ns,cqe_ns,pub_ns,"
                       "seen_to_post_ns,post_to_cqe_ns,cqe_to_pub_ns\n");
            for (size_t s = stage_first; s < S.stage_cap; ++s) {
                const Stage& g = stagebuf[s];
                if (!g.seen || !g.posted) continue;
                fprintf(f, "%s,%d,%s,%s,%d,%d,%zu,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
                           ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "\n",
                        host, rank, cfg.mode.c_str(), knobs[0] ? knobs + 1 : "shipped",
                        S.cpu[0], S.numa[0], s,
                        tsc_to_ns(g.seen - S.tsc0), tsc_to_ns(g.posted - S.tsc0),
                        g.cqe ? tsc_to_ns(g.cqe - S.tsc0) : 0,
                        g.pub ? tsc_to_ns(g.pub - S.tsc0) : 0,
                        tsc_to_ns(g.posted - g.seen),
                        g.cqe ? tsc_to_ns(g.cqe - g.posted) : 0,
                        (g.cqe && g.pub) ? tsc_to_ns(g.pub - g.cqe) : 0);
            }
            fclose(f);
        } else fprintf(stderr, "[mproxy] cannot write %s: %s\n", path, strerror(errno));
    }
#if MPROXY_HAVE_GDR
    if (cfg.compl_gpu && gdr) {
        gdr_unmap(gdr, gmh, gdr_va, GPU_PAGE); gdr_unpin_buffer(gdr, gmh); gdr_close(gdr);
    }
#endif
    for (auto& q : qps) { if (q.qp) ibv_destroy_qp(q.qp); if (q.cq) ibv_destroy_cq(q.cq); }
    if (mr) ibv_dereg_mr(mr); if (pd) ibv_dealloc_pd(pd); if (ctx) ibv_close_device(ctx);
    mp_finalize();
    return bad_any ? 3 : 0;
}
