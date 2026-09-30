/* seamv2.cuh -- the seam experiment of regseam.cuh with the controls needed to
 * attribute enclosing-kernel cost to residency, branch, communication and wait.
 *
 * Hosts (mgda_host.cpp, mini_proxy/mproxy_host.cpp, regcost_bench.cu) include
 * this header instead of regseam.cuh when built with -DSEAM_V2, after defining
 *
 *   struct SeamNet {
 *       int bytes; uint32_t stride; ...backend state...
 *       __device__ void post(int cta, uint64_t slot, uint32_t& spins, uint64_t& tstate) const;
 *       __device__ void wait(int cta, uint64_t slot) const;
 *   };
 *   slot -> byte offset slot * stride in the destination region; the source of
 *   the same slot sits at src_off + slot * stride.
 *
 * Kernel k_seam2<NLIVE, WORK, PRESENT>: the useful work of k_seam (loop-carried
 * FMA chain, or grid-stride triad for WORK=1) cut into nev+1 equal chunks. After
 * each of the first nev chunks the first warp of the CTA takes the scheduled
 * branch (all 32 lanes enter, lane 0 posts, __syncwarp reconverges). Runtime
 * switches select the state without changing the binary:
 *   absent   PRESENT=0 instantiation (no communication code)
 *   dormant  take=0: branch compiled in, never taken
 *   empty    take=1, net=0: same branch, same warp synchronization, same
 *            instrumentation, no network call
 *   active   net=1: post and resume computation
 *   wait     net=1, wait=1: post, wait for its completion, resume
 *
 * Instrumentation (default; -DSEAM_LEAN removes all of it): %globaltimer around
 * the network part on lane 0, per-post sample and spin stores, and the %smid
 * atomic high-water counter of concurrent blocks per SM. CUDA events and the
 * output hash are host-side and present in both builds.
 *
 * Producer/consumer kernel k_pc<NLIVE> (mini-gda and NVSHMEM -rdc): both ranks
 * compute; at each event lane 0 publishes its current live values, sends them,
 * then waits for the peer's message, and all 32 lanes of the warp fold the
 * received values into their live state, so the rest of the work depends on the
 * delivered bytes. A single-GPU loopback launch of both ranks gives the
 * reference output; dep=0 folds zeros (same traffic) to prove the dependency.
 */
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <ctime>
#include <string>
#include <vector>
#include <fstream>
#include <functional>
#include <algorithm>
#include <unistd.h>
#include <cuda_runtime.h>

#define SEAM_MAX_EV 16
#ifndef SEAM_MAX_SM
#define SEAM_MAX_SM 256
#endif
#define SEAM2_WARP 32
#ifndef SEAM_OPT_TAG
#define SEAM_OPT_TAG "O?"
#endif
#ifdef SEAM_LEAN
#define SEAM2_INST 0
#define SEAM2_FLAVOR "lean"
#else
#define SEAM2_INST 1
#define SEAM2_FLAVOR "inst"
#endif

#define SEAM_CUDACHECK(x)                                                      \
    do {                                                                       \
        cudaError_t e_ = (x);                                                  \
        if (e_ != cudaSuccess) {                                               \
            fprintf(stderr, "[seam2] CUDA %s:%d %s -> %s\n", __FILE__, __LINE__, \
                    #x, cudaGetErrorString(e_));                               \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

/* ---------------- slot layout ---------------- */
__host__ __device__ __forceinline__ uint32_t seam_stride(int bytes)
{
    uint32_t s = (uint32_t)bytes;
    return s < 64u ? 64u : ((s + 63u) & ~63u);
}
/* iterations 0 (timed batch) .. reps (replica), grid x 16 slots each, + scratch */
static inline size_t seam2_slots(int grid, int reps) { return (size_t)grid * SEAM_MAX_EV * (size_t)(1 + reps); }
static inline size_t seam2_scratch_off(int grid, int max_bytes, int reps) { return seam2_slots(grid, reps) * seam_stride(max_bytes); }
static inline size_t seam2_region_bytes(int grid, int max_bytes, int reps) { return seam2_scratch_off(grid, max_bytes, reps) + 4096; }
/* word k of slot (iteration it, local slot ls = cta*16+ev) in the replica of cell `stamp24` */
static inline uint64_t seam2_word(uint32_t stamp24, int it, uint64_t ls, uint64_t k)
{
    return ((uint64_t)((stamp24 << 8) | (uint32_t)(it & 0xff)) << 32) | ((ls & 0xffffull) << 16) | (k & 0xffffull);
}

struct SeamArgs2 {
    const float* seed;
    float* out;
    float s, t;
    int pre_rounds, work_rounds;
    int nev;
    int take;       /* 1: enter the scheduled branch (empty, active, wait) */
    int net;        /* 1: call the network inside it (active, wait)        */
    int wait;       /* 1: wait for the post's completion (wait)            */
    int iter;       /* slot iteration: 0 timed batch, 1..reps replica      */
    int grid;       /* CTAs of one logical launch                          */
    int cta_base;   /* first CTA of this (sub-)launch                      */
#if SEAM2_INST
    uint64_t* samples; /* [grid * SEAM_MAX_EV] ns of the network part on lane 0 */
    uint32_t* spins;   /* [grid * SEAM_MAX_EV] queue-space spins per post       */
#endif
    float* ta; const float* tb; const float* tc;
    size_t n; int passes;
};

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

#if SEAM2_INST
__device__ int g_seam_occ_cur[SEAM_MAX_SM];
__device__ int g_seam_occ_max[SEAM_MAX_SM];
__device__ __forceinline__ uint32_t seam_smid()
{
    uint32_t r;
    asm("mov.u32 %0, %%smid;" : "=r"(r));
    return r;
}
#endif
__device__ __forceinline__ uint64_t seam_gtime()
{
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

/* ---------------- the kernel ---------------- */
template <int NLIVE, int WORK, int PRESENT> __global__ void k_seam2(SeamArgs2 a, SeamNet net)
{
    const int cta = a.cta_base + blockIdx.x;
    const int tid = cta * blockDim.x + threadIdx.x;
#if SEAM2_INST
    const uint32_t sm = seam_smid() % SEAM_MAX_SM;
    if (threadIdx.x == 0) {
        int c = atomicAdd(&g_seam_occ_cur[sm], 1) + 1;
        atomicMax(&g_seam_occ_max[sm], c);
    }
#endif
    __syncthreads();

    SeamPressure<NLIVE> p;
    p.init(a.seed, tid);
    p.spin(a.s, a.t, a.pre_rounds);

    const int nev = a.nev;
    const long long total = WORK == 0 ? (long long)a.work_rounds : (long long)a.n;
    const long long chunk = total / (nev + 1);
    const size_t gstride = (size_t)a.grid * blockDim.x;
    float chk = 0.f;
    uint64_t tstate = 0;
    for (int e = 0; e <= nev; ++e) {
        if (WORK == 0) {
            p.spin(a.s, a.t, (int)chunk);
        } else {
            const long long lo = chunk * e;
            const long long hi = lo + chunk;
            for (int ps = 0; ps < a.passes; ++ps)
                for (size_t i = (size_t)lo + (size_t)tid % gstride; i < (size_t)hi; i += gstride) {
                    const float v = a.tb[i] + a.s * a.tc[i];
                    a.ta[i] = v;
                    chk += v;
                }
        }
        if (PRESENT) {
            if (e < nev && a.take && threadIdx.x < SEAM2_WARP) {
                if (threadIdx.x == 0) {
                    const uint64_t slot = ((uint64_t)a.iter * (uint64_t)a.grid + (uint64_t)cta) * SEAM_MAX_EV + (uint64_t)e;
                    uint32_t sp = 0;
#if SEAM2_INST
                    const uint64_t t0 = seam_gtime();
#endif
                    if (a.net) {
                        net.post(cta, slot, sp, tstate);
                        if (a.wait) net.wait(cta, slot);
                    }
#if SEAM2_INST
                    const uint64_t t1 = seam_gtime();
                    a.samples[cta * SEAM_MAX_EV + e] = t1 - t0;
                    a.spins[cta * SEAM_MAX_EV + e] = sp;
#else
                    (void)sp;
#endif
                }
                __syncwarp();
            }
        }
    }
    p.spin(a.s, a.t, a.work_rounds - chunk * (nev + 1));

    /* loaded after the seam: the whole live array must survive it */
    const float nv = *(volatile const float*)a.seed;
    p.touch(nv, a.t);
    a.out[tid] = p.reduce() + chk;

    __syncthreads();
#if SEAM2_INST
    if (threadIdx.x == 0) atomicSub(&g_seam_occ_cur[sm], 1);
#endif
}

/* SM clock probe: cycles per ns over ~2 ms of spinning, one thread */
__global__ void k_seam2_clk(uint64_t* out)
{
    const uint64_t c0 = clock64();
    const uint64_t g0 = seam_gtime();
    uint64_t g = g0;
    while (g - g0 < 2000000ull) g = seam_gtime();
    out[0] = clock64() - c0;
    out[1] = g - g0;
}

/* ---------------- producer/consumer kernel ---------------- */
#define SEAM2_PC_WORDS 5          /* 4 payload words (8 quantized live values) + stamp */
__host__ __device__ __forceinline__ uint64_t seam2_pc_stamp(uint64_t launch, int rank, uint64_t slot)
{
    return 0xB0000000000000ull ^ (launch << 24) ^ ((uint64_t)rank << 20) ^ slot;
}
__device__ __forceinline__ uint64_t seam2_ldv(const uint64_t* p)
{
    uint64_t v;
    asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
struct PcArgs {
    const float* seed;
    float* out;
    float s, t, mix;
    int pre_rounds, work_rounds, nev;
    int grid;          /* CTAs per rank                                    */
    int rank;          /* networked: this rank                             */
    int loopback;      /* 1: both ranks in one launch (2*grid CTAs), copies */
    int dep;           /* 1: fold received values; 0: fold zeros (control) */
    uint64_t launch;
    uint32_t stride;
    uint64_t* src[2];  /* networked: [0] = my source region                */
    uint64_t* dst[2];  /* networked: [0] = my destination region           */
};
template <int NLIVE> __global__ void k_pc(PcArgs a, SeamNet net)
{
    const int gcta = blockIdx.x;
    const int r = a.loopback ? (gcta >= a.grid ? 1 : 0) : a.rank;
    const int cta = a.loopback ? gcta % a.grid : gcta;
    const int tid = cta * blockDim.x + threadIdx.x;
    const uint64_t* mysrc = a.src[a.loopback ? r : 0];
    const uint64_t* mydst = a.dst[a.loopback ? r : 0];

    SeamPressure<NLIVE> p;
    p.init(a.seed, tid + 509 * r);
    p.spin(a.s, a.t, a.pre_rounds);
    const long long chunk = (long long)a.work_rounds / (a.nev + 1);
    for (int e = 0; e <= a.nev; ++e) {
        p.spin(a.s, a.t, (int)chunk);
        if (e < a.nev && threadIdx.x < SEAM2_WARP) {
            const uint64_t slot = (uint64_t)cta * SEAM_MAX_EV + (uint64_t)e;
            const uint64_t w = slot * (a.stride / 8);
            if (threadIdx.x == 0) {
                /* produce: 8 live values, 20-bit fixed point, then the stamp word */
                uint64_t* s = (uint64_t*)mysrc + w;
                for (int j = 0; j < 4; ++j) {
                    const uint64_t q0 = (uint32_t)(int32_t)(p.acc[(2 * j) % NLIVE] * 1048576.0f);
                    const uint64_t q1 = (uint32_t)(int32_t)(p.acc[(2 * j + 1) % NLIVE] * 1048576.0f);
                    s[j] = q0 | (q1 << 32);
                }
                s[4] = seam2_pc_stamp(a.launch, r, slot);
                if (a.loopback) {
                    uint64_t* d = a.dst[1 - r] + w;
                    for (int j = 0; j < SEAM2_PC_WORDS; ++j) d[j] = s[j];
                    __threadfence_system();
                } else {
                    __threadfence_system();
                    uint32_t sp = 0;
                    uint64_t ts = 0;
                    net.post(cta, slot, sp, ts);
                }
                /* consume: wait for the peer's message of the same event */
                const uint64_t expect = seam2_pc_stamp(a.launch, 1 - r, slot);
                while (seam2_ldv(mydst + w + 4) != expect) { }
            }
            __syncwarp();
            for (int j = 0; j < 4; ++j) {
                const uint64_t v = a.dep ? seam2_ldv(mydst + w + j) : 0ull;
                const float f0 = (float)(int32_t)(uint32_t)v / 1048576.0f;
                const float f1 = (float)(int32_t)(uint32_t)(v >> 32) / 1048576.0f;
                const int j0 = (2 * j) % NLIVE, j1 = (2 * j + 1) % NLIVE;
                p.acc[j0] = fmaf(f0, a.mix, p.acc[j0]);
                p.acc[j1] = fmaf(f1, a.mix, p.acc[j1]);
            }
        }
    }
    p.spin(a.s, a.t, a.work_rounds - (int)(chunk * (a.nev + 1)));
    const float nv = *(volatile const float*)a.seed;
    p.touch(nv, a.t);
    a.out[(size_t)gcta * blockDim.x + threadIdx.x] = p.reduce();
}

/* ---------------- host runner ---------------- */
typedef void (*seam2_kfn)(SeamArgs2, SeamNet);
struct SeamKern2 { int nlive; int work; seam2_kfn present, absent; };
#define SEAM2_KERNS { {8, 0, k_seam2<8, 0, 1>, k_seam2<8, 0, 0>}, \
                      {16, 1, k_seam2<16, 1, 1>, k_seam2<16, 1, 0>}, \
                      {16, 0, k_seam2<16, 0, 1>, k_seam2<16, 0, 0>} }

enum { S2_ABSENT = 0, S2_DORMANT = 1, S2_EMPTY = 2, S2_ACTIVE = 3, S2_WAIT = 4, S2_ACTIVE_SIG64 = 5 };
static const char* seam2_state_name(int s)
{
    static const char* n[] = {"absent", "dormant", "empty", "active", "wait", "active_sig64"};
    return (s >= 0 && s <= 5) ? n[s] : "?";
}
static inline int seam2_state_parse(const std::string& s)
{
    for (int i = 0; i <= 5; ++i) if (s == seam2_state_name(i)) return i;
    return atoi(s.c_str());
}
static inline bool seam2_sending(int s) { return s == S2_ACTIVE || s == S2_WAIT || s == S2_ACTIVE_SIG64; }

struct SeamAcct { long long posted = -1, completed = -1, errors = -1, aux1 = -1, aux2 = -1; };

struct SeamHost2 {
    const char* impl = "?";
    const char* build = "?";
    std::string notes;
    int driver = 1;
    int grid = 528, tpb = 256, iters = 15;
    int warm_min = 10, warm_block = 5, warm_max = 60;
    double warm_tol = 0.01;
    int work_rounds = 60000, pre_rounds = 8;
    size_t stream_n = (size_t)1 << 28;
    int stream_passes = 2;
    int pass = 1;
    std::vector<std::pair<int, int>> callers{{0, 8}, {1, 16}};   /* (work, nlive) */
    std::vector<int> bytes_list{8}, nev_list{0, 4, 16};
    std::vector<int> states{S2_ABSENT, S2_DORMANT, S2_EMPTY, S2_ACTIVE, S2_WAIT};
    std::vector<int> splits;                                      /* absent-kernel occupancy controls */
    std::vector<std::string> nics{"mlx5_0", "mlx5_1", "mlx5_2", "mlx5_3", "mlx5_4", "mlx5_5"};
    long long drain_posts = 0;       /* messages one drain itself posts (proxy: one per ring) */
    int pc = 0;                      /* --seam-pc: run the producer/consumer case instead */
    std::vector<int> pc_nev{16};
    std::string dump;
    /* hooks */
    std::function<void()> barrier;
    std::function<int(int)> allreduce_min;
    std::function<void(const uint64_t*, uint64_t*, int)> allgather_u64;   /* n per rank -> 2n */
    std::function<void(int bytes, int state)> set_cell;
    std::function<void()> drain_launch;     /* driver: enqueue the drain kernel(s), no sync */
    std::function<void()> drain_finish;     /* driver: synchronize, check errors */
    std::function<void(uint32_t stamp24, int bytes, int reps, int nev)> stamp_src;       /* driver */
    std::function<void(uint32_t stamp24, int bytes, int reps, int nev, long long* bad,
                       long long* present, long long* checked)> check_dst;                /* target */
    std::function<int(int nev, int bytes)> iters_bound;
    std::function<SeamAcct()> acct;         /* driver: cumulative backend counters */
    /* producer/consumer */
    std::function<void()> pc_drain;         /* both ranks: complete own posts, sync */
    uint64_t* pc_src = nullptr; uint64_t* pc_dst = nullptr;
};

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
static inline std::vector<std::string> seam_slist(const std::string& s)
{
    std::vector<std::string> v; size_t p = 0;
    while (p < s.size()) {
        size_t q = s.find(',', p);
        if (q == std::string::npos) q = s.size();
        if (q > p) v.push_back(s.substr(p, q - p));
        p = q + 1;
    }
    return v;
}
/* hosts size their buffers with seam_region_bytes(grid, max_bytes) before the
 * seam block runs; the replica needs H.iters extra slot iterations */
typedef SeamHost2 SeamHost;
static int g_seam2_reps = 15;
static inline size_t seam_region_bytes(int grid, int max_bytes) { return seam2_region_bytes(grid, max_bytes, g_seam2_reps); }
static inline bool seam_parse(SeamHost2& H, const std::string& a, const std::string& v)
{
    if      (a == "--seam-grid")    H.grid = atoi(v.c_str());
    else if (a == "--seam-tpb")     H.tpb = atoi(v.c_str());
    else if (a == "--seam-iters")   { H.iters = atoi(v.c_str()); g_seam2_reps = H.iters; }
    else if (a == "--seam-warm-min") H.warm_min = atoi(v.c_str());
    else if (a == "--seam-warm-max") H.warm_max = atoi(v.c_str());
    else if (a == "--seam-warm-tol") H.warm_tol = atof(v.c_str());
    else if (a == "--seam-rounds")  H.work_rounds = atoi(v.c_str());
    else if (a == "--seam-stream-n") H.stream_n = strtoull(v.c_str(), nullptr, 0);
    else if (a == "--seam-stream-passes") H.stream_passes = atoi(v.c_str());
    else if (a == "--seam-pass")    H.pass = atoi(v.c_str());
    else if (a == "--seam-callers") {           /* c8,s16,c16 */
        H.callers.clear();
        for (auto& c : seam_slist(v)) H.callers.push_back({c[0] == 's' ? 1 : 0, atoi(c.c_str() + 1)});
    }
    else if (a == "--seam-bytes")   H.bytes_list = seam_ilist(v);
    else if (a == "--seam-nev")     H.nev_list = seam_ilist(v);
    else if (a == "--seam-states") {
        H.states.clear();
        for (auto& s : seam_slist(v)) H.states.push_back(seam2_state_parse(s));
    }
    else if (a == "--seam-splits")  H.splits = seam_ilist(v);
    else if (a == "--seam-nics")    H.nics = seam_slist(v);
    else if (a == "--seam-pc")      H.pc = atoi(v.c_str());
    else if (a == "--seam-pc-nev")  H.pc_nev = seam_ilist(v);
    else if (a == "--seam-dump")    H.dump = v;
    else return false;
    return true;
}
static inline int seam_max_bytes(const SeamHost2& H)
{
    int m = 64;
    for (int b : H.bytes_list) m = std::max(m, b);
    return m;
}
static inline int seam2_reps(const SeamHost2& H) { return H.iters; }
static inline size_t seam_region_bytes_host(const SeamHost2& H)
{
    return seam2_region_bytes(H.grid, seam_max_bytes(H), seam2_reps(H));
}

/* replica source: iterations 1..reps, every (cta, ev < nev) slot */
static inline void seam2_fill_src(void* d_src, int grid, int bytes, int reps, int nev, uint32_t stamp24)
{
    const uint32_t st = seam_stride(bytes);
    const size_t per = (size_t)grid * SEAM_MAX_EV * st;
    const int nw = bytes / 8;
    std::vector<uint64_t> h((per * reps + 7) / 8, 0);
    for (int it = 1; it <= reps; ++it)
        for (int c = 0; c < grid; ++c)
            for (int e = 0; e < nev; ++e) {
                const uint64_t ls = (uint64_t)c * SEAM_MAX_EV + e;
                uint64_t* w = h.data() + ((it - 1) * per + ls * st) / 8;
                for (int k = 0; k < nw; ++k) w[k] = seam2_word(stamp24, it, ls, k);
            }
    SEAM_CUDACHECK(cudaMemcpy((char*)d_src + per, h.data(), per * reps, cudaMemcpyHostToDevice));
    SEAM_CUDACHECK(cudaDeviceSynchronize());
}
/* bad = words that differ where a write is expected; present = words equal to
 * the replica stamp (must be 0 for non-sending states); checked = words read */
static inline void seam2_check_dst(void* d_dst, int grid, int bytes, int reps, int nev, uint32_t stamp24,
                                   long long* bad, long long* present, long long* checked)
{
    const uint32_t st = seam_stride(bytes);
    const size_t per = (size_t)grid * SEAM_MAX_EV * st;
    const int nw = bytes / 8;
    std::vector<uint64_t> h((per * reps + 7) / 8);
    SEAM_CUDACHECK(cudaMemcpy(h.data(), (char*)d_dst + per, per * reps, cudaMemcpyDeviceToHost));
    long long b = 0, pr = 0, ck = 0;
    for (int it = 1; it <= reps; ++it)
        for (int c = 0; c < grid; ++c)
            for (int e = 0; e < nev; ++e) {
                const uint64_t ls = (uint64_t)c * SEAM_MAX_EV + e;
                const uint64_t* w = h.data() + ((it - 1) * per + ls * st) / 8;
                for (int k = 0; k < nw; ++k) {
                    const bool ok = w[k] == seam2_word(stamp24, it, ls, k);
                    pr += ok; b += !ok; ++ck;
                }
            }
    *bad = b; *present = pr; *checked = ck;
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
/* pass order: 1 identity, 2 reversed, 3 rotated by half */
template <class T> static inline std::vector<T> seam2_order(std::vector<T> v, int pass)
{
    if (v.size() < 2) return v;
    const int m = ((pass - 1) % 3 + 3) % 3;
    if (m == 1) std::reverse(v.begin(), v.end());
    if (m == 2) std::rotate(v.begin(), v.begin() + v.size() / 2, v.end());
    return v;
}
/* port counters of every listed NIC: [xpk, rpk, xdata, rdata] per NIC */
static inline std::vector<uint64_t> seam2_nic_read(const std::vector<std::string>& nics)
{
    static const char* f[] = {"port_xmit_packets", "port_rcv_packets", "port_xmit_data", "port_rcv_data"};
    std::vector<uint64_t> v;
    for (auto& n : nics)
        for (int k = 0; k < 4; ++k) {
            std::ifstream in("/sys/class/infiniband/" + n + "/ports/1/counters/" + f[k]);
            uint64_t x = 0;
            if (!(in >> x)) x = ~0ull;
            v.push_back(x);
        }
    return v;
}
static inline std::string seam2_utc()
{
    char b[32]; time_t t = time(nullptr); struct tm g; gmtime_r(&t, &g);
    strftime(b, sizeof b, "%Y-%m-%dT%H:%M:%SZ", &g);
    return b;
}
static inline std::string seam2_join(const std::vector<float>& v)
{
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) { char b[32]; snprintf(b, sizeof b, "%s%.4f", i ? ";" : "", v[i]); s += b; }
    return s;
}
static inline double seam2_median(std::vector<float> v)
{
    if (v.empty()) return 0.;
    std::sort(v.begin(), v.end());
    return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}

struct SeamCellSpec { int state; int split; };

/* one bracket of port counters on both ranks: returns 2 * n deltas (rank 0 first) */
struct SeamNicWin {
    std::vector<uint64_t> pre;
    void begin(const SeamHost2& H) { pre = seam2_nic_read(H.nics); }
    std::vector<long long> end(SeamHost2& H)
    {
        std::vector<uint64_t> post = seam2_nic_read(H.nics), d(pre.size()), all(2 * pre.size());
        for (size_t i = 0; i < pre.size(); ++i) d[i] = post[i] - pre[i];
        H.allgather_u64(d.data(), all.data(), (int)d.size());
        return std::vector<long long>(all.begin(), all.end());
    }
};

static inline void seam2_run(SeamHost2& H, const std::vector<SeamKern2>& Kall, SeamNet& net, FILE* out)
{
    char host[64]; gethostname(host, sizeof host);
    const int reps = seam2_reps(H);
    int nsm = 0; SEAM_CUDACHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
    float *ta = nullptr, *tb = nullptr, *tc = nullptr;
    if (std::any_of(H.callers.begin(), H.callers.end(), [](const std::pair<int, int>& c) { return c.first == 1; })) {
        const size_t nb = H.stream_n * sizeof(float);
        SEAM_CUDACHECK(cudaMalloc(&ta, nb)); SEAM_CUDACHECK(cudaMalloc(&tb, nb)); SEAM_CUDACHECK(cudaMalloc(&tc, nb));
        SEAM_CUDACHECK(cudaMemset(ta, 0, nb));
        SEAM_CUDACHECK(cudaMemset(tb, 0x3c, nb));
        SEAM_CUDACHECK(cudaMemset(tc, 0x3d, nb));
    }
    float *seed, *d_out;
    SEAM_CUDACHECK(cudaMalloc(&seed, 1024 * sizeof(float)));
    {
        float h[1024];
        for (int i = 0; i < 1024; ++i) h[i] = 1.0f + 1e-6f * i;
        SEAM_CUDACHECK(cudaMemcpy(seed, h, sizeof h, cudaMemcpyHostToDevice));
    }
    const size_t nthr = (size_t)H.grid * H.tpb, nsl = (size_t)H.grid * SEAM_MAX_EV;
    SEAM_CUDACHECK(cudaMalloc(&d_out, nthr * sizeof(float)));
#if SEAM2_INST
    uint64_t* d_samples; uint32_t* d_spins;
    SEAM_CUDACHECK(cudaMalloc(&d_samples, nsl * sizeof(uint64_t)));
    SEAM_CUDACHECK(cudaMalloc(&d_spins, nsl * sizeof(uint32_t)));
    std::vector<uint64_t> h_samples(nsl);
    std::vector<uint32_t> h_spins(nsl);
#endif
    std::vector<float> h_out(nthr);
    const int evmax = std::max(H.iters, H.warm_block) + 2;
    std::vector<cudaEvent_t> ev(evmax);
    for (auto& e : ev) SEAM_CUDACHECK(cudaEventCreate(&e));
    uint64_t* d_clk; SEAM_CUDACHECK(cudaMalloc(&d_clk, 2 * sizeof(uint64_t)));
    auto sm_mhz = [&]() -> double {
        k_seam2_clk<<<1, 1>>>(d_clk);
        SEAM_CUDACHECK(cudaDeviceSynchronize());
        uint64_t c[2]; SEAM_CUDACHECK(cudaMemcpy(c, d_clk, sizeof c, cudaMemcpyDeviceToHost));
        return c[1] ? (double)c[0] * 1e3 / (double)c[1] : 0.;
    };

    if (H.driver) {
        fprintf(out, "seam2cfg,impl=%s,build=%s,flavor=%s,host=%s,sms=%d,grid=%d,tpb=%d,iters=%d,reps=%d,warm_min=%d,"
                     "warm_block=%d,warm_max=%d,warm_tol=%.4f,work_rounds=%d,pre_rounds=%d,stream_n=%zu,"
                     "stream_passes=%d,pass=%d,drain_posts=%lld,start=%s,notes=%s\n",
                H.impl, H.build, SEAM2_FLAVOR, host, nsm, H.grid, H.tpb, H.iters, reps, H.warm_min, H.warm_block,
                H.warm_max, H.warm_tol, H.work_rounds, H.pre_rounds, H.stream_n, H.stream_passes, H.pass,
                H.drain_posts, seam2_utc().c_str(), H.notes.c_str());
        fprintf(out, "seam2,impl,build,flavor,host,pass,cell,caller,work,nlive,tpb,grid,split,regs,lmem_bytes,blocks_theor,"
                     "peak_blocks,bytes,nev,state,iters,warm_n,warm_stable,warm_ms,ms_per_launch,ms_med,batch_kernel_ms,"
                     "batch_drain_ms,post_ns_p50,post_ns_p90,post_ns_max,spins_p50,spins_max,work_hash,replica_hash,"
                     "exp_msgs_t,acct_posted_t,acct_completed_t,acct_err_t,acct_aux1_t,acct_aux2_t,"
                     "nic0_ixpk_t,nic0_irpk_t,nic0_txpk_t,nic0_trpk_t,nic0_ixdata_t,nic0_trdata_t,nicx_ipk_t,nicx_tpk_t,"
                     "exp_msgs_r,acct_posted_r,acct_completed_r,acct_err_r,"
                     "nic0_ixpk_r,nic0_irpk_r,nic0_txpk_r,nic0_trpk_r,nicx_ipk_r,nicx_tpk_r,"
                     "rep_checked,rep_bad,rep_present,sm_mhz_pre,sm_mhz_post,utc\n");
        fflush(out);
    }

    int cellidx = 0;
    for (auto caller : seam2_order(H.callers, H.pass)) {
      const SeamKern2* kp = nullptr;
      for (const SeamKern2& k : Kall) if (k.work == caller.first && k.nlive == caller.second) kp = &k;
      if (!kp) { fprintf(stderr, "[seam2] no kernel for work=%d nlive=%d\n", caller.first, caller.second); exit(2); }
      const SeamKern2& kern = *kp;
      for (int bytes : H.bytes_list) {
        for (int nev : seam2_order(H.nev_list, H.pass)) {
          std::vector<SeamCellSpec> cells;
          for (int s : H.states) cells.push_back({s, 1});
          for (int k : H.splits) if (k > 1 && H.grid % k == 0) cells.push_back({S2_ABSENT, k});
          for (SeamCellSpec cs : seam2_order(cells, H.pass)) {
            ++cellidx;
            const int state = cs.state, split = cs.split;
            const bool present = state != S2_ABSENT, sending = seam2_sending(state);
            const seam2_kfn fn = present ? kern.present : kern.absent;
            H.set_cell(bytes, state);
            net.bytes = bytes; net.stride = seam_stride(bytes);
            cudaFuncAttributes fa;
            SEAM_CUDACHECK(cudaFuncGetAttributes(&fa, (const void*)fn));
            int bl = 0;
            SEAM_CUDACHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bl, (const void*)fn, H.tpb, 0));
            int iters_eff = H.iters;
            if (sending && nev > 0 && H.iters_bound) iters_eff = std::max(1, std::min(H.iters, H.iters_bound(nev, bytes)));
            const int block_eff = std::min(H.warm_block, iters_eff);

            SeamArgs2 a = {};
            a.seed = seed; a.out = d_out; a.s = 0.999999f; a.t = 1e-7f;
            a.pre_rounds = H.pre_rounds; a.work_rounds = H.work_rounds;
            a.nev = nev; a.take = state >= S2_EMPTY; a.net = sending; a.wait = state == S2_WAIT;
            a.iter = 0; a.grid = H.grid; a.cta_base = 0;
#if SEAM2_INST
            a.samples = d_samples; a.spins = d_spins;
#endif
            a.ta = ta; a.tb = tb; a.tc = tc; a.n = H.stream_n; a.passes = H.stream_passes;
            auto launch = [&](SeamArgs2 aa) {
                if (split <= 1) { aa.cta_base = 0; fn<<<H.grid, H.tpb>>>(aa, net); return; }
                const int g = H.grid / split;
                for (int s = 0; s < split; ++s) { aa.cta_base = s * g; fn<<<g, H.tpb>>>(aa, net); }
            };

            H.barrier();
            const std::string utc = seam2_utc();
            std::vector<float> warm_ms, ms;
            int peak = 0, warm_stable = 0;
            double mhz0 = 0, mhz1 = 0, batch_kernel = 0, batch_drain = 0;
            uint64_t whash = 0, rhash = 0, p50 = 0, p90 = 0, pmax = 0, s50 = 0, smax = 0;
            SeamAcct A0, A1, R0, R1;
            std::vector<long long> nt, nr;
            long long rep_bad = -1, rep_present = -1, rep_checked = -1;
            const bool run = bl > 0;
            if (H.driver && run) {
                mhz0 = sm_mhz();
#if SEAM2_INST
                int zeros[SEAM_MAX_SM] = {};
                SEAM_CUDACHECK(cudaMemcpyToSymbol(g_seam_occ_cur, zeros, sizeof zeros));
                SEAM_CUDACHECK(cudaMemcpyToSymbol(g_seam_occ_max, zeros, sizeof zeros));
                SEAM_CUDACHECK(cudaMemset(d_samples, 0, nsl * sizeof(uint64_t)));
                SEAM_CUDACHECK(cudaMemset(d_spins, 0, nsl * sizeof(uint32_t)));
#endif
                /* stable warmup: blocks of launches, drained between blocks */
                double prev = -1.;
                while ((int)warm_ms.size() < H.warm_max) {
                    for (int i = 0; i < block_eff; ++i) { SEAM_CUDACHECK(cudaEventRecord(ev[i])); launch(a); }
                    SEAM_CUDACHECK(cudaEventRecord(ev[block_eff]));
                    SEAM_CUDACHECK(cudaDeviceSynchronize());
                    SEAM_CUDACHECK(cudaGetLastError());
                    std::vector<float> blk;
                    for (int i = 0; i < block_eff; ++i) {
                        float m = 0.f; SEAM_CUDACHECK(cudaEventElapsedTime(&m, ev[i], ev[i + 1]));
                        blk.push_back(m); warm_ms.push_back(m);
                    }
                    if (sending) { H.drain_launch(); H.drain_finish(); }
                    const double med = seam2_median(blk);
                    if ((int)warm_ms.size() >= H.warm_min && prev > 0 && std::fabs(med - prev) / prev <= H.warm_tol) {
                        warm_stable = 1; break;
                    }
                    prev = med;
                }
            }
            /* timed batch, bracketed by port counters on both ranks */
            H.barrier();
            SeamNicWin wt; wt.begin(H);
            if (H.driver && run) {
                if (H.acct) A0 = H.acct();
                for (int i = 0; i < iters_eff; ++i) { SEAM_CUDACHECK(cudaEventRecord(ev[i])); launch(a); }
                SEAM_CUDACHECK(cudaEventRecord(ev[iters_eff]));
                if (sending) H.drain_launch();
                SEAM_CUDACHECK(cudaEventRecord(ev[iters_eff + 1]));
                SEAM_CUDACHECK(cudaDeviceSynchronize());
                SEAM_CUDACHECK(cudaGetLastError());
                if (sending) H.drain_finish();
                for (int i = 0; i < iters_eff; ++i) {
                    float m = 0.f; SEAM_CUDACHECK(cudaEventElapsedTime(&m, ev[i], ev[i + 1]));
                    ms.push_back(m);
                }
                float bk = 0.f, bd = 0.f;
                SEAM_CUDACHECK(cudaEventElapsedTime(&bk, ev[0], ev[iters_eff]));
                SEAM_CUDACHECK(cudaEventElapsedTime(&bd, ev[0], ev[iters_eff + 1]));
                batch_kernel = bk; batch_drain = bd;
                if (H.acct) A1 = H.acct();
            }
            H.barrier();
            nt = wt.end(H);
            if (H.driver && run) {
#if SEAM2_INST
                int occ[SEAM_MAX_SM];
                SEAM_CUDACHECK(cudaMemcpyFromSymbol(occ, g_seam_occ_max, sizeof occ));
                for (int s = 0; s < SEAM_MAX_SM; ++s) peak = std::max(peak, occ[s]);
                if (state >= S2_EMPTY && nev > 0) {
                    SEAM_CUDACHECK(cudaMemcpy(h_samples.data(), d_samples, nsl * sizeof(uint64_t), cudaMemcpyDeviceToHost));
                    SEAM_CUDACHECK(cudaMemcpy(h_spins.data(), d_spins, nsl * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                    std::vector<uint64_t> sv, pv;
                    for (int c = 0; c < H.grid; ++c)
                        for (int e = 0; e < nev; ++e) { sv.push_back(h_samples[c * SEAM_MAX_EV + e]); pv.push_back(h_spins[c * SEAM_MAX_EV + e]); }
                    p50 = seam_pct(sv, .5); p90 = seam_pct(sv, .9); pmax = seam_pct(sv, 1.0);
                    s50 = seam_pct(pv, .5); smax = seam_pct(pv, 1.0);
                }
#endif
                SEAM_CUDACHECK(cudaMemcpy(h_out.data(), d_out, nthr * sizeof(float), cudaMemcpyDeviceToHost));
                whash = seam_fnv(h_out.data(), nthr * sizeof(float));
            }
            /* replica: distinct stamps and destination slots per iteration, untimed */
            const uint32_t stamp24 = ((uint32_t)(H.pass & 0xf) << 20) | ((uint32_t)cellidx & 0xfffff);
            const bool do_rep = run && nev > 0 && present;
            if (do_rep) {
                if (H.driver) H.stamp_src(stamp24, bytes, iters_eff, nev);
                H.barrier();
                SeamNicWin wr; wr.begin(H);
                if (H.driver) {
                    if (H.acct) R0 = H.acct();
                    for (int i = 1; i <= iters_eff; ++i) { SeamArgs2 b = a; b.iter = i; launch(b); }
                    SEAM_CUDACHECK(cudaDeviceSynchronize());
                    SEAM_CUDACHECK(cudaGetLastError());
                    if (sending) { H.drain_launch(); H.drain_finish(); }
                    if (H.acct) R1 = H.acct();
                    SEAM_CUDACHECK(cudaMemcpy(h_out.data(), d_out, nthr * sizeof(float), cudaMemcpyDeviceToHost));
                    rhash = seam_fnv(h_out.data(), nthr * sizeof(float));
                }
                H.barrier();
                nr = wr.end(H);
                long long v[3] = {0, 0, 0};
                if (!H.driver) H.check_dst(stamp24, bytes, iters_eff, nev, &v[0], &v[1], &v[2]);
                uint64_t in3[3] = {(uint64_t)v[0], (uint64_t)v[1], (uint64_t)v[2]}, all3[6];
                H.allgather_u64(in3, all3, 3);
                const int t = H.driver ? 1 : 0;   /* target rank index in the allgather */
                rep_bad = (long long)all3[3 * t]; rep_present = (long long)all3[3 * t + 1]; rep_checked = (long long)all3[3 * t + 2];
                H.barrier();
            }
            if (H.driver && run) mhz1 = sm_mhz();
            if (H.driver) {
                /* NIC columns: rank 0 = initiator (the driver), rank 1 = target; nic 0 = first listed */
                const size_t nn = H.nics.size() * 4;
                auto nic = [&](const std::vector<long long>& d, int rank, int k) -> long long {
                    return d.empty() ? -1 : d[rank * nn + k];
                };
                auto nicx = [&](const std::vector<long long>& d, int rank) -> long long {
                    if (d.empty()) return -1;
                    long long s = 0;
                    for (size_t n = 1; n < H.nics.size(); ++n) s += d[rank * nn + n * 4] + d[rank * nn + n * 4 + 1];
                    return s;
                };
                const long long exp_t = sending ? (long long)iters_eff * H.grid * nev : 0;
                const long long exp_r = (do_rep && sending) ? (long long)iters_eff * H.grid * nev : 0;
                auto dl = [](long long x1, long long x0) { return (x1 < 0 || x0 < 0) ? -1LL : x1 - x0; };
                const char* cname = kern.work ? "stream" : "compute";
                char caller_s[16]; snprintf(caller_s, sizeof caller_s, "%c%d", kern.work ? 's' : 'c', kern.nlive);
                fprintf(out, "seam2,%s,%s,%s,%s,%d,%d,%s,%s,%d,%d,%d,%d,%d,%zu,%d,%d,%d,%d,%s,%d,%d,%d,%s,%s,%.4f,%.4f,%.4f,"
                             "%llu,%llu,%llu,%llu,%llu,%016llx,%016llx,"
                             "%lld,%lld,%lld,%lld,%lld,%lld,"
                             "%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,"
                             "%lld,%lld,%lld,%lld,"
                             "%lld,%lld,%lld,%lld,%lld,%lld,"
                             "%lld,%lld,%lld,%.1f,%.1f,%s\n",
                        H.impl, H.build, SEAM2_FLAVOR, host, H.pass, cellidx, caller_s, cname, kern.nlive, H.tpb, H.grid,
                        split, fa.numRegs, fa.localSizeBytes, bl, peak, bytes, nev, seam2_state_name(state),
                        (int)ms.size(), (int)warm_ms.size(), warm_stable, seam2_join(warm_ms).c_str(),
                        seam2_join(ms).c_str(), seam2_median(ms), batch_kernel, batch_drain,
                        (unsigned long long)p50, (unsigned long long)p90, (unsigned long long)pmax,
                        (unsigned long long)s50, (unsigned long long)smax,
                        (unsigned long long)whash, (unsigned long long)rhash,
                        exp_t, dl(A1.posted, A0.posted), dl(A1.completed, A0.completed), dl(A1.errors, A0.errors),
                        dl(A1.aux1, A0.aux1), dl(A1.aux2, A0.aux2),
                        nic(nt, 0, 0), nic(nt, 0, 1), nic(nt, 1, 0), nic(nt, 1, 1), nic(nt, 0, 2), nic(nt, 1, 3),
                        nicx(nt, 0), nicx(nt, 1),
                        exp_r, dl(R1.posted, R0.posted), dl(R1.completed, R0.completed), dl(R1.errors, R0.errors),
                        nic(nr, 0, 0), nic(nr, 0, 1), nic(nr, 1, 0), nic(nr, 1, 1), nicx(nr, 0), nicx(nr, 1),
                        rep_checked, rep_bad, rep_present, mhz0, mhz1, utc.c_str());
                fflush(out);
            }
          }
        }
      }
    }
    H.barrier();
    if (ta) { SEAM_CUDACHECK(cudaFree(ta)); SEAM_CUDACHECK(cudaFree(tb)); SEAM_CUDACHECK(cudaFree(tc)); }
}

/* ---------------- producer/consumer runner (both ranks launch) ---------------- */
template <int NLIVE> static inline void seam2_pc_run(SeamHost2& H, SeamNet& net, int rank, FILE* out)
{
    char host[64]; gethostname(host, sizeof host);
    const int grid = H.grid, tpb = H.tpb, bytes = SEAM2_PC_WORDS * 8;
    const uint32_t stride = seam_stride(bytes);
    net.bytes = bytes; net.stride = stride;
    float* seed; SEAM_CUDACHECK(cudaMalloc(&seed, 1024 * sizeof(float)));
    {
        float h[1024];
        for (int i = 0; i < 1024; ++i) h[i] = 1.0f + 1e-6f * i;
        SEAM_CUDACHECK(cudaMemcpy(seed, h, sizeof h, cudaMemcpyHostToDevice));
    }
    const size_t nthr = (size_t)grid * tpb;
    float* d_out;  SEAM_CUDACHECK(cudaMalloc(&d_out, nthr * sizeof(float)));
    float* d_out2; SEAM_CUDACHECK(cudaMalloc(&d_out2, 2 * nthr * sizeof(float)));
    const size_t region = (size_t)grid * SEAM_MAX_EV * stride + 4096;
    uint64_t* lb[4];
    for (auto& p : lb) { SEAM_CUDACHECK(cudaMalloc(&p, region)); SEAM_CUDACHECK(cudaMemset(p, 0, region)); }
    std::vector<float> h(2 * nthr);
    std::vector<cudaEvent_t> ev(H.iters + 1);
    for (auto& e : ev) SEAM_CUDACHECK(cudaEventCreate(&e));
    if (rank == 0)
        fprintf(out, "pc,impl,build,flavor,host,pass,nev,dep,rank,iters,ms_per_launch,ms_med,hash,loop_hash,hash_match,"
                     "exp_msgs,nic0_xpk,nic0_rpk,utc\n");
    uint64_t launch_id = 1;
    for (int nev : H.pc_nev) {
        for (int dep : seam2_order(std::vector<int>{1, 0}, H.pass)) {
            PcArgs a = {};
            a.seed = seed; a.s = 0.999999f; a.t = 1e-7f; a.mix = 1e-3f;
            a.pre_rounds = H.pre_rounds; a.work_rounds = H.work_rounds; a.nev = nev; a.grid = grid;
            a.dep = dep; a.stride = stride;
            /* loopback reference: both ranks in one launch on this GPU */
            a.loopback = 1; a.out = d_out2; a.launch = launch_id++; a.rank = 0;
            a.src[0] = lb[0]; a.src[1] = lb[1]; a.dst[0] = lb[2]; a.dst[1] = lb[3];
            k_pc<NLIVE><<<2 * grid, tpb>>>(a, net);
            SEAM_CUDACHECK(cudaDeviceSynchronize());
            SEAM_CUDACHECK(cudaGetLastError());
            SEAM_CUDACHECK(cudaMemcpy(h.data(), d_out2, 2 * nthr * sizeof(float), cudaMemcpyDeviceToHost));
            const uint64_t loop_hash = seam_fnv(h.data() + rank * nthr, nthr * sizeof(float));
            /* networked */
            a.loopback = 0; a.out = d_out; a.rank = rank;
            a.src[0] = H.pc_src; a.dst[0] = H.pc_dst; a.src[1] = nullptr; a.dst[1] = nullptr;
            H.barrier();
            for (int i = 0; i < H.warm_min; ++i) {
                a.launch = launch_id++;
                k_pc<NLIVE><<<grid, tpb>>>(a, net);
                if ((i + 1) % 5 == 0) H.pc_drain();
            }
            H.pc_drain();
            H.barrier();
            SeamNicWin w; w.begin(H);
            std::vector<float> ms;
            for (int i = 0; i < H.iters; ++i) {
                a.launch = launch_id++;
                SEAM_CUDACHECK(cudaEventRecord(ev[i]));
                k_pc<NLIVE><<<grid, tpb>>>(a, net);
            }
            SEAM_CUDACHECK(cudaEventRecord(ev[H.iters]));
            H.pc_drain();
            H.barrier();
            std::vector<long long> nd = w.end(H);
            for (int i = 0; i < H.iters; ++i) {
                float m = 0.f; SEAM_CUDACHECK(cudaEventElapsedTime(&m, ev[i], ev[i + 1]));
                ms.push_back(m);
            }
            SEAM_CUDACHECK(cudaMemcpy(h.data(), d_out, nthr * sizeof(float), cudaMemcpyDeviceToHost));
            const uint64_t hash = seam_fnv(h.data(), nthr * sizeof(float));
            /* both ranks report through rank 0: [ms_med*1e4, hash, loop_hash] + ms list */
            std::vector<uint64_t> mine(3 + H.iters), all(2 * (3 + H.iters));
            mine[0] = (uint64_t)(seam2_median(ms) * 1e4); mine[1] = hash; mine[2] = loop_hash;
            for (int i = 0; i < H.iters; ++i) mine[3 + i] = (uint64_t)(ms[i] * 1e4);
            H.allgather_u64(mine.data(), all.data(), (int)mine.size());
            if (rank == 0) {
                const size_t nn = H.nics.size() * 4;
                for (int r = 0; r < 2; ++r) {
                    const uint64_t* m = all.data() + r * (3 + H.iters);
                    std::vector<float> msr;
                    for (int i = 0; i < H.iters; ++i) msr.push_back((float)m[3 + i] / 1e4f);
                    fprintf(out, "pc,%s,%s,%s,%s,%d,%d,%d,%d,%d,%s,%.4f,%016llx,%016llx,%d,%lld,%lld,%lld,%s\n",
                            H.impl, H.build, SEAM2_FLAVOR, host, H.pass, nev, dep, r, H.iters,
                            seam2_join(msr).c_str(), (double)m[0] / 1e4, (unsigned long long)m[1],
                            (unsigned long long)m[2], (int)(m[1] == m[2]), (long long)H.iters * grid * nev,
                            nd.empty() ? -1LL : nd[r * nn + 0], nd.empty() ? -1LL : nd[r * nn + 1], seam2_utc().c_str());
                }
                fflush(out);
            }
        }
    }
    H.barrier();
    for (auto& p : lb) SEAM_CUDACHECK(cudaFree(p));
}
