/* regseam.cuh -- R2 of regcost-deepep-review: the execution cost of a
 * communication seam inside fixed useful work.
 *
 * One kernel template, four hosts (mgda_host.cpp --mode seam, mini_proxy/
 * mproxy_host.cpp --mode seam, regcost_bench.cu --mode seam for NVSHMEM and
 * NCCL GIN). Each host defines `struct SeamNet` BEFORE including this header:
 *
 *   struct SeamNet {
 *       int bytes;                       // payload of one post (set by host)
 *       ...backend state (pointers, QPs, rings, window)...
 *       __device__ void post(int cta, int ev, uint32_t& spins, uint64_t& tstate) const;
 *       __device__ void wait(int cta, int ev) const;   // completion of that post
 *   };
 *   `tstate` is one register the posting thread keeps across the events of a
 *   launch (the proxy client's cached `consumed`); zero at kernel start.
 *
 * Kernel shape (fixed for every variant of a cell):
 *   grid x tpb blocks; every thread carries NLIVE live floats through a
 *   loop-carried FMA chain of work_rounds rounds. The rounds are cut into
 *   nev+1 equal chunks; after each of the first nev chunks, thread 0 of the
 *   CTA takes the seam: nothing (ABSENT instantiation: the code is not in the
 *   binary), a runtime-false branch (DORMANT: same binary as ACTIVE, a.active
 *   = 0), one post (ACTIVE), or one post followed by its completion wait
 *   (ACTIVE+WAIT). No block barrier sits at the seam: the other 255 threads
 *   keep computing, so the seam costs the CTA only what the posting warp
 *   loses. The live array is consumed after the seam (a volatile load feeds
 *   it), so all NLIVE values cross every seam.
 *
 * Instrumentation: %globaltimer around every post on the posting thread
 * (ns; includes any queue-space wait, which the backend also counts in
 * `spins`), the %smid high-water counter for PEAK observed concurrent blocks
 * per SM, per-launch CUDA-event times, an FNV hash of the kernel's output so
 * the host can prove every variant did the same arithmetic, and an untimed
 * stamped launch + drain + peer check that proves ACTIVE really delivered.
 */
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <functional>
#include <algorithm>
#include <unistd.h>
#include <cuda_runtime.h>

#define SEAM_MAX_EV 16
#ifndef SEAM_MAX_SM
#define SEAM_MAX_SM 256
#endif

#define SEAM_CUDACHECK(x)                                                      \
    do {                                                                       \
        cudaError_t e_ = (x);                                                  \
        if (e_ != cudaSuccess) {                                               \
            fprintf(stderr, "[seam] CUDA %s:%d %s -> %s\n", __FILE__, __LINE__, \
                    #x, cudaGetErrorString(e_));                               \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

/* ---------------- layout shared by every backend ---------------- */
/* slot (cta, ev) -> byte offset slot * stride; stride depends on the cell's
 * payload. The source region starts at src_off = region bytes of the LARGEST
 * payload, so one buffer serves every cell. */
__host__ __device__ __forceinline__ uint32_t seam_stride(int bytes)
{
    uint32_t s = (uint32_t)bytes;
    return s < 64u ? 64u : ((s + 63u) & ~63u);
}
static inline size_t seam_region_bytes(int grid, int max_bytes)
{
    return (size_t)grid * SEAM_MAX_EV * seam_stride(max_bytes) + 4096; /* +scratch */
}
static inline uint64_t seam_word(uint64_t stamp, uint64_t slot, uint64_t w)
{
    return (stamp << 32) | ((slot & 0xffffull) << 16) | (w & 0xffffull);
}

struct SeamArgs {
    const float* seed;
    float* out;
    float s, t;
    int pre_rounds, work_rounds;
    int nev;      /* events per CTA per launch */
    int active;   /* runtime 0: dormant branch; 1: post */
    int wait;     /* runtime 1: wait for completion after each post */
    int stagger;  /* runtime 1: CTA-dependent phase offset of the event schedule
                     (first chunk longer, last chunk shorter by the same amount),
                     so posts from different CTAs do not burst together */
    int warpseam; /* runtime 0: only thread 0 enters the seam while lanes 1-31 of
                     its warp keep computing (independent thread scheduling
                     splits the warp); 1: all 32 lanes of warp 0 enter, lane 0
                     posts, the warp reconverges with __syncwarp (the geometry
                     of a warp-cooperative library put) */
    uint64_t* samples; /* [grid * SEAM_MAX_EV] ns per post (posting thread) */
    uint32_t* spins;   /* [grid * SEAM_MAX_EV] queue-space spins per post */
    /* WORK=1 (streaming caller): grid-stride triad ta[i] = tb[i] + s*tc[i] over
     * n floats, `passes` times per kernel; the element range is cut into nev+1
     * chunks like the FMA rounds, the live array is held across every seam. */
    float* ta; const float* tb; const float* tc;
    size_t n; int passes;
};

/* ---------------- pressure generator (regcost_bench, unchanged) --------- */
template <int NLIVE> struct SeamPressure {
    float acc[NLIVE];
    __device__ __forceinline__ void init(const float* seed, int tid)
    {
#pragma unroll
        for (int j = 0; j < NLIVE; ++j) acc[j] = seed[(tid + j) & 1023];
    }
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
    __device__ __forceinline__ void touch(float nv, float t)
    {
#pragma unroll
        for (int j = 0; j < NLIVE; ++j) acc[j] = fmaf(acc[j], nv, t);
    }
};

__device__ int g_seam_occ_cur[SEAM_MAX_SM];
__device__ int g_seam_occ_max[SEAM_MAX_SM];
__device__ __forceinline__ uint32_t seam_smid()
{
    uint32_t r;
    asm("mov.u32 %0, %%smid;" : "=r"(r));
    return r;
}
__device__ __forceinline__ uint64_t seam_gtime()
{
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

/* ---------------- the kernel ---------------- */
template <int NLIVE, int WORK, int PRESENT> __global__ void k_seam(SeamArgs a, SeamNet net)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t sm = seam_smid() % SEAM_MAX_SM;
    if (threadIdx.x == 0) {
        int c = atomicAdd(&g_seam_occ_cur[sm], 1) + 1;
        atomicMax(&g_seam_occ_max[sm], c);
    }
    __syncthreads();

    SeamPressure<NLIVE> p;
    p.init(a.seed, tid);
    p.spin(a.s, a.t, a.pre_rounds);

    const int nev = a.nev;
    /* work units: FMA rounds (WORK=0) or triad elements per pass (WORK=1) */
    const long long total = WORK == 0 ? (long long)a.work_rounds : (long long)a.n;
    const long long chunk = total / (nev + 1);
    const long long extra = a.stagger ? (chunk * (blockIdx.x & 15)) / 16 : 0;
    const size_t gstride = (size_t)gridDim.x * blockDim.x;
    float chk = 0.f;
    uint64_t tstate = 0;
    for (int e = 0; e <= nev; ++e) {
        long long len = chunk;
        if (e == 0) len += extra;
        if (e == nev) len -= extra;
        if (WORK == 0) {
            p.spin(a.s, a.t, (int)len);
        } else {
            const long long lo = (long long)chunk * e + (e ? extra : 0);
            const long long hi = lo + len;
            for (int ps = 0; ps < a.passes; ++ps)
                for (size_t i = (size_t)lo + tid % gstride; i < (size_t)hi; i += gstride) {
                    const float v = a.tb[i] + a.s * a.tc[i];
                    a.ta[i] = v;
                    chk += v;
                }
        }
        if (PRESENT) {
            const bool take = a.warpseam ? (threadIdx.x < 32) : (threadIdx.x == 0);
            if (e < nev && a.active && take) {
                if (threadIdx.x == 0) {
                    uint32_t sp = 0;
                    const uint64_t t0 = seam_gtime();
                    net.post(blockIdx.x, e, sp, tstate);
                    if (a.wait) net.wait(blockIdx.x, e);
                    const uint64_t t1 = seam_gtime();
                    a.samples[blockIdx.x * SEAM_MAX_EV + e] = t1 - t0;
                    a.spins[blockIdx.x * SEAM_MAX_EV + e] = sp;
                }
                if (a.warpseam) __syncwarp();
            }
        }
    }
    p.spin(a.s, a.t, a.work_rounds - chunk * (nev + 1));

    /* loaded after the seam: the whole live array must survive it */
    const float nv = *(volatile const float*)a.seed;
    p.touch(nv, a.t);
    a.out[tid] = p.reduce() + chk;

    __syncthreads();
    if (threadIdx.x == 0) atomicSub(&g_seam_occ_cur[sm], 1);
}

/* ---------------- host runner ---------------- */
typedef void (*seam_kfn)(SeamArgs, SeamNet);
struct SeamKern { int nlive; int work; seam_kfn present, absent; };
/* every instantiation a host offers; seam_run filters by --seam-nlive/--seam-work */
#define SEAM_KERNS_FOR(NL) {NL, 0, k_seam<NL, 0, 1>, k_seam<NL, 0, 0>}, {NL, 1, k_seam<NL, 1, 1>, k_seam<NL, 1, 0>}
#define SEAM_ALL_KERNS { SEAM_KERNS_FOR(8), SEAM_KERNS_FOR(16), SEAM_KERNS_FOR(48) }

struct SeamHost {
    const char* impl = "?";
    const char* build = "?";
    std::string notes;                /* free text appended to every row */
    int driver = 1;
    int grid = 528, tpb = 256, iters = 20, warmup = 3;
    int work_rounds = 60000, pre_rounds = 8;
    size_t stream_n = (size_t)1 << 28;       /* WORK=1: floats per buffer (3 x 1 GiB) */
    int stream_passes = 2;                   /* WORK=1: triad passes per kernel */
    std::vector<int> works{0};               /* 0 compute (FMA), 1 streaming (triad) */
    std::vector<int> nlives{8, 16, 48}, bytes_list{8, 7168}, nev_list{0, 1, 4, 16};
    std::vector<int> variants{0, 1, 2, 3};   /* 0 absent 1 dormant 2 active 3 active+wait */
    std::vector<int> staggers{0, 1};         /* 0 synchronized schedule, 1 CTA-staggered */
    std::vector<int> warpseams{1, 0};        /* 1 warp-level seam (primary), 0 thread-level */
    std::string dump;                        /* --seam-dump <dir>: raw per-post samples of the last launch */
    /* backend hooks */
    std::function<void()> barrier;                  /* both ranks */
    std::function<int(int)> allreduce_min;          /* both ranks */
    std::function<void(int bytes, int wait)> set_cell;   /* both ranks: update net */
    std::function<void()> drain;                    /* driver: complete all posted work */
    std::function<void(uint64_t stamp, int bytes)> stamp_src;   /* driver */
    std::function<int(uint64_t stamp, int bytes, int nev)> check_dst;  /* target: 1 = ok */
    std::function<int(int nev, int bytes)> iters_bound;         /* driver: max timed launches */
};

/* parse --seam-* options out of an argv vector (host-specific parsers hand
 * these through untouched). */
static inline std::vector<int> seam_ilist(const std::string& s)
{
    std::vector<int> v; size_t p = 0;
    while (p < s.size()) {
        size_t q = s.find(',', p);
        if (q == std::string::npos) q = s.size();
        if (q > p) v.push_back(atoi(s.substr(p, q - p).c_str()));
        p = q + 1;
    }
    return v;
}
static inline bool seam_parse(SeamHost& H, const std::string& a, const std::string& v)
{
    if      (a == "--seam-grid")    H.grid = atoi(v.c_str());
    else if (a == "--seam-tpb")     H.tpb = atoi(v.c_str());
    else if (a == "--seam-iters")   H.iters = atoi(v.c_str());
    else if (a == "--seam-warmup")  H.warmup = atoi(v.c_str());
    else if (a == "--seam-rounds")  H.work_rounds = atoi(v.c_str());
    else if (a == "--seam-work")    H.works = seam_ilist(v);
    else if (a == "--seam-stream-n") H.stream_n = strtoull(v.c_str(), nullptr, 0);
    else if (a == "--seam-stream-passes") H.stream_passes = atoi(v.c_str());
    else if (a == "--seam-nlive")   H.nlives = seam_ilist(v);
    else if (a == "--seam-bytes")   H.bytes_list = seam_ilist(v);
    else if (a == "--seam-nev")     H.nev_list = seam_ilist(v);
    else if (a == "--seam-variants") H.variants = seam_ilist(v);
    else if (a == "--seam-stagger") H.staggers = seam_ilist(v);
    else if (a == "--seam-warpseam") H.warpseams = seam_ilist(v);
    else if (a == "--seam-dump")    H.dump = v;
    else return false;
    return true;
}
static inline int seam_max_bytes(const SeamHost& H)
{
    int m = 8;
    for (int b : H.bytes_list) m = std::max(m, b);
    return m;
}

/* host-side stamping / checking of the slot regions (device pointers,
 * runtime API; the driver-API hosts share the primary context). */
static inline void seam_fill_src(void* d_src, int grid, int bytes, uint64_t stamp)
{
    const uint32_t st = seam_stride(bytes);
    const size_t n = (size_t)grid * SEAM_MAX_EV;
    std::vector<uint8_t> h(n * st, 0);
    const int nw = bytes / 8;
    for (size_t i = 0; i < n; ++i) {
        uint64_t* w = (uint64_t*)(h.data() + i * st);
        for (int k = 0; k < nw; ++k) w[k] = seam_word(stamp, i, k);
    }
    SEAM_CUDACHECK(cudaMemcpy(d_src, h.data(), h.size(), cudaMemcpyHostToDevice));
    SEAM_CUDACHECK(cudaDeviceSynchronize());
}
/* Only slots (cta, ev < nev) were posted; the rest must be untouched by the
 * stamped launch (they hold whatever earlier cells left, so they are not
 * checked). Returns mismatched words among the posted slots. */
static inline long seam_count_bad(void* d_dst, int grid, int nev, int bytes, uint64_t stamp)
{
    const uint32_t st = seam_stride(bytes);
    const size_t n = (size_t)grid * SEAM_MAX_EV;
    std::vector<uint8_t> h(n * st);
    SEAM_CUDACHECK(cudaMemcpy(h.data(), d_dst, h.size(), cudaMemcpyDeviceToHost));
    const int nw = bytes / 8;
    long bad = 0;
    for (int c = 0; c < grid; ++c)
        for (int e = 0; e < nev; ++e) {
            const size_t i = (size_t)c * SEAM_MAX_EV + e;
            const uint64_t* w = (const uint64_t*)(h.data() + i * st);
            for (int k = 0; k < nw; ++k) if (w[k] != seam_word(stamp, i, k)) ++bad;
        }
    return bad;
}

static inline uint64_t seam_fnv(const void* p, size_t n)
{
    uint64_t h = 1469598103934665603ull;
    const uint8_t* b = (const uint8_t*)p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
static inline uint64_t seam_pct(std::vector<uint64_t> v, double q)
{
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t)(v.size() * q))];
}

static const char* seam_variant_name(int v)
{
    return v == 0 ? "absent" : v == 1 ? "dormant" : v == 2 ? "active" : "activewait";
}

/* Run the whole matrix; rows go to `out` (driver only). */
static inline void seam_run(SeamHost& H, const std::vector<SeamKern>& Kall, SeamNet& net, FILE* out)
{
    char host[64]; gethostname(host, sizeof host);
    std::vector<SeamKern> K;
    for (int wk : H.works) for (int nl : H.nlives) for (const SeamKern& k : Kall)
        if (k.nlive == nl && k.work == wk) K.push_back(k);
    if (K.empty()) { fprintf(stderr, "[seam] no kernel matches --seam-nlive/--seam-work\n"); exit(2); }
    float *ta = nullptr, *tb = nullptr, *tc = nullptr;
    if (std::any_of(K.begin(), K.end(), [](const SeamKern& k) { return k.work == 1; })) {
        const size_t nb = H.stream_n * sizeof(float);
        SEAM_CUDACHECK(cudaMalloc(&ta, nb)); SEAM_CUDACHECK(cudaMalloc(&tb, nb)); SEAM_CUDACHECK(cudaMalloc(&tc, nb));
        SEAM_CUDACHECK(cudaMemset(ta, 0, nb));
        SEAM_CUDACHECK(cudaMemset(tb, 0x3c, nb));   /* 0x3c3c3c3c = 0.0115 f: real arithmetic, real hash */
        SEAM_CUDACHECK(cudaMemset(tc, 0x3d, nb));
    }
    int nsm = 0; SEAM_CUDACHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
    float *seed, *d_out; uint64_t* d_samples; uint32_t* d_spins;
    SEAM_CUDACHECK(cudaMalloc(&seed, 1024 * sizeof(float)));
    {
        float h[1024];
        for (int i = 0; i < 1024; ++i) h[i] = 1.0f + 1e-6f * i;
        SEAM_CUDACHECK(cudaMemcpy(seed, h, sizeof h, cudaMemcpyHostToDevice));
    }
    const size_t nthr = (size_t)H.grid * H.tpb, nsl = (size_t)H.grid * SEAM_MAX_EV;
    SEAM_CUDACHECK(cudaMalloc(&d_out, nthr * sizeof(float)));
    SEAM_CUDACHECK(cudaMalloc(&d_samples, nsl * sizeof(uint64_t)));
    SEAM_CUDACHECK(cudaMalloc(&d_spins, nsl * sizeof(uint32_t)));
    std::vector<float> h_out(nthr);
    std::vector<uint64_t> h_samples(nsl);
    std::vector<uint32_t> h_spins(nsl);
    std::vector<cudaEvent_t> ev(H.iters + 1);
    for (auto& e : ev) SEAM_CUDACHECK(cudaEventCreate(&e));

    if (H.driver) {
        fprintf(out, "seamcfg,impl=%s,build=%s,host=%s,sms=%d,grid=%d,tpb=%d,iters=%d,warmup=%d,"
                     "work_rounds=%d,pre_rounds=%d,stream_n=%zu,stream_passes=%d,notes=%s\n",
                H.impl, H.build, host, nsm, H.grid, H.tpb, H.iters, H.warmup, H.work_rounds,
                H.pre_rounds, H.stream_n, H.stream_passes, H.notes.c_str());
        fprintf(out, "seam,impl,build,host,work,nlive,tpb,grid,regs,lmem_bytes,blocks_theor,peak_blocks,"
                     "bytes,nev,stagger,warpseam,variant,iters,ms_per_launch,ms_med,post_ns_p50,post_ns_p90,"
                     "post_ns_max,spins_p50,spins_max,work_hash,valid,launchable\n");
        fflush(out);
    }
    int cellidx = 0;
    for (const SeamKern& kern : K) {
        for (int bytes : H.bytes_list) {
            for (int nev : H.nev_list) {
                for (int stagger : H.staggers) {
                for (int warpseam : H.warpseams) {
                for (int var : H.variants) {
                    ++cellidx;
                    const int present = var >= 1, active = var >= 2, wait = var == 3;
                    seam_kfn fn = present ? kern.present : kern.absent;
                    H.set_cell(bytes, wait);
                    cudaFuncAttributes fa;
                    SEAM_CUDACHECK(cudaFuncGetAttributes(&fa, (const void*)fn));
                    int bl = 0;
                    SEAM_CUDACHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bl, (const void*)fn, H.tpb, 0));
                    int iters_eff = H.iters;
                    if (active && H.iters_bound) iters_eff = std::max(1, std::min(H.iters, H.iters_bound(nev, bytes)));

                    SeamArgs a = {};
                    a.seed = seed; a.out = d_out; a.s = 0.999999f; a.t = 1e-7f;
                    a.pre_rounds = H.pre_rounds; a.work_rounds = H.work_rounds;
                    a.nev = nev; a.active = active; a.wait = wait; a.stagger = stagger; a.warpseam = warpseam;
                    a.samples = d_samples; a.spins = d_spins;
                    a.ta = ta; a.tb = tb; a.tc = tc; a.n = H.stream_n; a.passes = H.stream_passes;

                    H.barrier();
                    std::vector<float> ms;
                    int peak = 0, valid = 1;
                    uint64_t whash = 0, p50 = 0, p90 = 0, pmax = 0, s50 = 0, smax = 0;
                    if (H.driver && bl > 0) {
                        int zeros[SEAM_MAX_SM] = {};
                        SEAM_CUDACHECK(cudaMemcpyToSymbol(g_seam_occ_cur, zeros, sizeof zeros));
                        SEAM_CUDACHECK(cudaMemcpyToSymbol(g_seam_occ_max, zeros, sizeof zeros));
                        SEAM_CUDACHECK(cudaMemset(d_samples, 0, nsl * sizeof(uint64_t)));
                        SEAM_CUDACHECK(cudaMemset(d_spins, 0, nsl * sizeof(uint32_t)));
                        for (int i = 0; i < H.warmup; ++i) fn<<<H.grid, H.tpb>>>(a, net);
                        SEAM_CUDACHECK(cudaDeviceSynchronize());
                        SEAM_CUDACHECK(cudaGetLastError());
                        if (active) H.drain();
                        for (int i = 0; i < iters_eff; ++i) {
                            SEAM_CUDACHECK(cudaEventRecord(ev[i]));
                            fn<<<H.grid, H.tpb>>>(a, net);
                        }
                        SEAM_CUDACHECK(cudaEventRecord(ev[iters_eff]));
                        SEAM_CUDACHECK(cudaDeviceSynchronize());
                        SEAM_CUDACHECK(cudaGetLastError());
                        for (int i = 0; i < iters_eff; ++i) {
                            float m = 0.f;
                            SEAM_CUDACHECK(cudaEventElapsedTime(&m, ev[i], ev[i + 1]));
                            ms.push_back(m);
                        }
                        if (active) H.drain();
                        int occ[SEAM_MAX_SM];
                        SEAM_CUDACHECK(cudaMemcpyFromSymbol(occ, g_seam_occ_max, sizeof occ));
                        for (int s = 0; s < SEAM_MAX_SM; ++s) peak = std::max(peak, occ[s]);
                        SEAM_CUDACHECK(cudaMemcpy(h_out.data(), d_out, nthr * sizeof(float), cudaMemcpyDeviceToHost));
                        whash = seam_fnv(h_out.data(), nthr * sizeof(float));
                        if (active && nev > 0) {
                            SEAM_CUDACHECK(cudaMemcpy(h_samples.data(), d_samples, nsl * sizeof(uint64_t), cudaMemcpyDeviceToHost));
                            SEAM_CUDACHECK(cudaMemcpy(h_spins.data(), d_spins, nsl * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                            std::vector<uint64_t> sv, pv;
                            for (int c = 0; c < H.grid; ++c)
                                for (int e = 0; e < nev; ++e) {
                                    sv.push_back(h_samples[c * SEAM_MAX_EV + e]);
                                    pv.push_back(h_spins[c * SEAM_MAX_EV + e]);
                                }
                            p50 = seam_pct(sv, .5); p90 = seam_pct(sv, .9); pmax = seam_pct(sv, 1.0);
                            s50 = seam_pct(pv, .5); smax = seam_pct(pv, 1.0);
                            if (!H.dump.empty()) {
                                char path[1024];
                                snprintf(path, sizeof path, "%s/%s_w%d_nl%d_b%d_nev%d_sg%d_ws%d_%s.txt", H.dump.c_str(),
                                         H.impl, kern.work, kern.nlive, bytes, nev, stagger, warpseam, seam_variant_name(var));
                                FILE* df = fopen(path, "w");
                                if (df) {
                                    fprintf(df, "cta,ev,post_ns,spins\n");
                                    for (int c = 0; c < H.grid; ++c)
                                        for (int e = 0; e < nev; ++e)
                                            fprintf(df, "%d,%d,%llu,%u\n", c, e,
                                                    (unsigned long long)h_samples[c * SEAM_MAX_EV + e],
                                                    h_spins[c * SEAM_MAX_EV + e]);
                                    fclose(df);
                                }
                            }
                        }
                    }
                    /* delivery check, untimed: fresh stamp, one launch, drain, peer reads */
                    if (active && nev > 0 && bl > 0) {
                        const uint64_t stamp = 0xC0DE0000ull | (uint64_t)cellidx;
                        H.barrier();
                        if (H.driver) {
                            H.stamp_src(stamp, bytes);
                            fn<<<H.grid, H.tpb>>>(a, net);
                            SEAM_CUDACHECK(cudaDeviceSynchronize());
                            SEAM_CUDACHECK(cudaGetLastError());
                            H.drain();
                        }
                        H.barrier();
                        int v = 1;
                        if (!H.driver) v = H.check_dst(stamp, bytes, nev);
                        valid = H.allreduce_min(v);
                        H.barrier();
                    }
                    if (H.driver) {
                        std::string msl;
                        for (size_t i = 0; i < ms.size(); ++i) {
                            char b[32]; snprintf(b, sizeof b, "%s%.4f", i ? ";" : "", ms[i]);
                            msl += b;
                        }
                        std::vector<float> sorted = ms; std::sort(sorted.begin(), sorted.end());
                        const float med = sorted.empty() ? 0.f : sorted[sorted.size() / 2];
                        fprintf(out, "seam,%s,%s,%s,%s,%d,%d,%d,%d,%zu,%d,%d,%d,%d,%d,%d,%s,%d,%s,%.4f,"
                                     "%llu,%llu,%llu,%llu,%llu,%016llx,%d,%d\n",
                                H.impl, H.build, host, kern.work ? "stream" : "compute", kern.nlive, H.tpb, H.grid, fa.numRegs,
                                fa.localSizeBytes, bl, peak, bytes, nev, stagger, warpseam, seam_variant_name(var),
                                (int)ms.size(), msl.c_str(), med,
                                (unsigned long long)p50, (unsigned long long)p90, (unsigned long long)pmax,
                                (unsigned long long)s50, (unsigned long long)smax,
                                (unsigned long long)whash, valid, bl > 0);
                        fflush(out);
                    }
                }
                }
                }
            }
        }
    }
    H.barrier();
    if (ta) { SEAM_CUDACHECK(cudaFree(ta)); SEAM_CUDACHECK(cudaFree(tb)); SEAM_CUDACHECK(cudaFree(tc)); }
}
