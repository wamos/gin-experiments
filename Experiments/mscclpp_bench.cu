/* MSCCL++ mechanism harness (E2 protocol) — two ranks, one GPU + one NIC each.
 *
 * Drives real MSCCL++ ProxyServices (one host thread + one FIFO each) through
 * the PortChannel device API, same protocol/CSV as mproxy_bench/ucclep_bench:
 *   issue | putc | rtt | msgrate | latload.
 *
 * Design mapping vs mproxy:
 *   proxy threads = --services N   (runtime; one ProxyService = 1 thread+FIFO)
 *   rings         = N FIFOs (one per service; one PortChannel/QP per service)
 *   completion    = flush() (TriggerSync; proxy publishes flushDonePos after
 *                   its CQ drains) — the library's native fence.
 *   rtt           = putWithSignal + semaphore wait (the library's native
 *                   notification path), flush once per iteration as in their
 *                   own testPingPongPerf.
 *   probe-ring    : same = probe shares the load's service; other = probe has
 *                   a dedicated service the load never touches.
 *
 * Bootstrap: TcpBootstrap unique id shared over MPI.
 * Env: MSCCLPP_DEBUG=WARN recommended. IB device = Transport::IB0.
 *
 * SEC43 harness protocol (§1-§7 as in mini_proxy/mproxy_host.cpp):
 * background-ready handshake (--bg-settle-ms), windowed carried rate
 * exchanged over MPI, five appended CSV columns (bg_win_mmps,
 * bg_peer_win_mmps,producers_per_queue,queues,queue_slots), GEOM
 * oversubscription check against --fifo-size (Fifo::push
 * silently blocks when more producer threads than slots push; --allow-oversub),
 * --bg-pace-ns, --dump as `iter,ns`, exit codes 3 (VALIDATE) / 4 (GEOM) /
 * 5 (BGREADY).
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <unistd.h>
#include <dirent.h>
#include <cctype>
#include <chrono>
#include <thread>
#include <set>
#include <mpi.h>
#include <cuda_runtime.h>

#include <mscclpp/core.hpp>
#include <mscclpp/port_channel.hpp>
#include <mscclpp/port_channel_device.hpp>
#include <mscclpp/numa.hpp>          /* getDeviceNumaNode: the node ProxyService numaBind()s to */

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "[mscclpp] FAIL %s:%d: %s\n", \
    __FILE__, __LINE__, #x); MPI_Abort(MPI_COMM_WORLD, 1); } } while (0)
#define CUDACHECK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    fprintf(stderr, "[mscclpp] CUDA FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #x, \
    cudaGetErrorString(_e)); MPI_Abort(MPI_COMM_WORLD, 1); } } while (0)

using PortHandle = mscclpp::BasePortChannelDeviceHandle;
using ChanHandle = mscclpp::PortChannelDeviceHandle;

/* ------------------------- config ------------------------- */
struct Cfg {
    std::string mode = "putc", probe_ring = "other", dump;
    int services = 1, fifo_size = 2048;   /* library default is DEFAULT_FIFO_SIZE=512; 2048 matches UCCL kQueueSize */
    int wqsize = -1;                      /* EndpointConfig.maxWriteQueueSize; -1 = library default (maxCqSize=1024):
                                             the proxy inserts a blocking conn.flush() every wqsize writes */
    int bytes = 8, iters = 2000, warmup = 200;
    int ctas = 1, cta_threads = 1, bg_ctas = 0, bg_threads = 256;
    int header = 0;
    int bg_settle_ms = 50;      /* SEC43 §1: sleep after all bg CTAs started  */
    long bg_pace_ns = 0;        /* SEC43 §4: __nanosleep between bg puts      */
    int allow_oversub = 0;      /* SEC43 §3: run even if producers > slots    */
};
static void parse(Cfg& c, int argc, char** argv)
{
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { CHECK(i + 1 < argc); return std::string(argv[++i]); };
        if      (a == "--mode")        c.mode = nx();
        else if (a == "--services")    c.services = atoi(nx().c_str());
        else if (a == "--fifo-size")   c.fifo_size = atoi(nx().c_str());
        else if (a == "--wqsize")      c.wqsize = atoi(nx().c_str());
        else if (a == "--bytes")       c.bytes = atoi(nx().c_str());
        else if (a == "--iters")       c.iters = atoi(nx().c_str());
        else if (a == "--warmup")      c.warmup = atoi(nx().c_str());
        else if (a == "--ctas")        c.ctas = atoi(nx().c_str());
        else if (a == "--cta-threads") c.cta_threads = atoi(nx().c_str());
        else if (a == "--bg-ctas")     c.bg_ctas = atoi(nx().c_str());
        else if (a == "--bg-threads")  c.bg_threads = atoi(nx().c_str());
        else if (a == "--probe-ring")  c.probe_ring = nx();
        else if (a == "--header")      c.header = 1;
        else if (a == "--dump")        c.dump = nx();
        else if (a == "--bg-settle-ms") c.bg_settle_ms = atoi(nx().c_str());
        else if (a == "--bg-pace-ns")  c.bg_pace_ns = atol(nx().c_str());
        else if (a == "--allow-oversub") c.allow_oversub = 1;
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); exit(2); }
    }
    CHECK(c.services >= 1 && c.services <= 16);
    CHECK(c.fifo_size >= 1);
}

/* ------------------------- host helpers (SEC43) ------------------------- */
static double now_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
static std::set<int> list_tids() {
    std::set<int> t; DIR* d = opendir("/proc/self/task"); if (!d) return t;
    while (dirent* e = readdir(d)) if (e->d_name[0] != '.') t.insert(atoi(e->d_name));
    closedir(d); return t;
}
static std::string read_first_line(const std::string& path) {
    std::string r; FILE* f = fopen(path.c_str(), "r"); if (!f) return r;
    char b[4096]; if (fgets(b, sizeof b, f)) { r = b; while (!r.empty() && (r.back() == '\n' || r.back() == ' ')) r.pop_back(); }
    fclose(f); return r;
}
static std::string task_field(int tid, const char* key) {   /* from /proc/self/task/<tid>/status */
    char path[128]; snprintf(path, sizeof path, "/proc/self/task/%d/status", tid);
    FILE* f = fopen(path, "r"); if (!f) return "?";
    char b[4096]; std::string r = "?"; size_t kl = strlen(key);
    while (fgets(b, sizeof b, f)) if (!strncmp(b, key, kl)) { r = b + kl; while (!r.empty() && isspace((unsigned char)r.front())) r.erase(r.begin()); while (!r.empty() && isspace((unsigned char)r.back())) r.pop_back(); break; }
    fclose(f); return r;
}
static int task_cpu(int tid) {   /* field 39 of /proc/self/task/<tid>/stat */
    char path[128]; snprintf(path, sizeof path, "/proc/self/task/%d/stat", tid);
    std::string l = read_first_line(path); size_t rp = l.rfind(')'); if (rp == std::string::npos) return -1;
    int fld = 2, cpu = -1; const char* p = l.c_str() + rp + 1;
    for (; *p; ++p) { if (*p == ' ') { ++fld; if (fld == 39) { cpu = atoi(p + 1); break; } } }
    return cpu;
}
static int cpu_numa_node(int cpu) {
    if (cpu < 0) return -1;
    for (int n = 0; n < 64; ++n) {
        char path[128]; snprintf(path, sizeof path, "/sys/devices/system/node/node%d/cpulist", n);
        std::string l = read_first_line(path); if (l.empty()) continue;
        size_t i = 0;
        while (i < l.size()) { int a = atoi(l.c_str() + i), b = a; size_t j = l.find_first_of(",-", i);
            if (j != std::string::npos && l[j] == '-') { b = atoi(l.c_str() + j + 1); j = l.find(',', j); }
            if (cpu >= a && cpu <= b) return n; if (j == std::string::npos) break; i = j + 1; }
    }
    return -1;
}
/* Print the achieved placement of every thread created between `before` and
 * now (ProxyService threads: numaBind() to the GPU's node, no per-CPU pin).
 * Threads keep the process comm name; renamed CUDA/logger threads are skipped. */
static void print_affinity(const std::set<int>& before, int rank) {
    std::string mycomm = task_field(getpid(), "Name:");
    int i = 0;
    for (int tid : list_tids()) {
        if (before.count(tid)) continue;
        std::string comm = task_field(tid, "Name:");
        if (comm != mycomm) continue;
        int cpu = task_cpu(tid);
        fprintf(stderr, "[bench] AFFINITY thread=%d cpu=%d numa=%d pe=%d tid=%d allowed=%s\n",
                i++, cpu, cpu_numa_node(cpu), rank, tid, task_field(tid, "Cpus_allowed_list:").c_str());
    }
    if (!i) fprintf(stderr, "[bench] AFFINITY pe=%d none-found\n", rank);
}
static inline int ceil_div(int a, int b) { return b > 0 ? (a + b - 1) / b : 0; }

/* ------------------------- device helpers ------------------------- */
__device__ uint64_t g_ms_clk[2];
__device__ __forceinline__ uint64_t ms_gtime_ns() {
    uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t;
}
__device__ __forceinline__ void ms_clk_begin() { g_ms_clk[0] = clock64(); g_ms_clk[1] = ms_gtime_ns(); }
__device__ __forceinline__ void ms_clk_end()   { g_ms_clk[0] = clock64() - g_ms_clk[0]; g_ms_clk[1] = ms_gtime_ns() - g_ms_clk[1]; }

/* issue: put timed, flush untimed (<=1 in flight). putc: put+flush timed. */
__global__ void k_ms_lat(ChanHandle* chans, int bytes, int iters,
                         int with_completion, size_t src_off, uint64_t* out)
{
    if (threadIdx.x || blockIdx.x) return;
    ChanHandle& ch = chans[0];
    ms_clk_begin();
    for (int i = 0; i < iters; ++i) {
        uint64_t t0 = ms_gtime_ns();
        ch.put(/*dstOffset=*/0, /*srcOffset=*/src_off, bytes);
        if (with_completion) ch.flush();
        uint64_t t1 = ms_gtime_ns();
        if (!with_completion) ch.flush();
        if (out) out[i] = t1 - t0;
    }
    ms_clk_end();
}

/* rtt: library-native ping-pong — putWithSignal + semaphore wait, flush per
 * iteration after the wait (as in mscclpp's own testPingPongPerf). The 8 B
 * payload carries the iteration number for validation. */
__global__ void k_ms_rtt(ChanHandle* chans, int probe_ch, volatile uint64_t* my_flag,
                         uint64_t* my_flag_src, uint64_t flag_off, size_t src_off,
                         int iters, int initiator, uint64_t* out)
{
    if (threadIdx.x || blockIdx.x) return;
    ChanHandle& ch = chans[probe_ch];
    if (initiator) ms_clk_begin();
    for (uint64_t i = 1; i <= (uint64_t)iters; ++i) {
        uint64_t t0 = ms_gtime_ns();
        if (initiator) {
            *my_flag_src = i;
            __threadfence_system();
            ch.putWithSignal(flag_off, src_off + flag_off, 8);
            ch.wait();
            ch.flush();
        } else {
            ch.wait();
            *my_flag_src = i;
            __threadfence_system();
            ch.putWithSignal(flag_off, src_off + flag_off, 8);
            ch.flush();
        }
        if (initiator && out) out[i - 1] = ms_gtime_ns() - t0;
    }
    if (initiator) ms_clk_end();
}

/* msgrate: every GPU thread pushes `iters` puts on channel gtid % nch from its
 * own slot; k_ms_flush_all fences afterwards. */
__global__ void k_ms_msgrate(ChanHandle* chans, int nch, int bytes, int iters,
                             size_t stride, size_t src_off)
{
    int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    ChanHandle& ch = chans[gtid % nch];
    uint64_t off = (uint64_t)gtid * stride;
    if (!gtid) ms_clk_begin();
    for (int i = 0; i < iters; ++i)
        ch.put(off, src_off + off, bytes);
    if (!gtid) ms_clk_end();
}
__global__ void k_ms_flush_all(ChanHandle* chans, int nch)
{
    if (threadIdx.x || blockIdx.x) return;
    for (int c = 0; c < nch; ++c) chans[c].flush();
}

/* latload background: flood put() on the listed channels; flush every 64 to
 * bound outstanding WRs (their LL pingpong does the same).
 * SEC43 §1/§2/§4: thread 0 of each CTA bumps `started` once after its first
 * 64-put batch; after every batch the batch size is added to the host-mapped
 * `live_posts` (warp-aggregated, exact); `pace_ns` > 0 sleeps between puts.
 * The per-batch flush trigger is not counted as a post. */
__global__ void k_ms_bgload(ChanHandle* chans, const int* bg_ch, int nbg,
                            int bytes, size_t stride, size_t src_off,
                            volatile int* stop, unsigned long long* posts,
                            unsigned int* started, unsigned long long* live_posts,
                            unsigned int pace_ns)
{
    int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    ChanHandle& ch = chans[bg_ch[blockIdx.x % nbg]];
    uint64_t off = (uint64_t)gtid * stride;
    unsigned long long n = 0;
    while (!*stop) {
        for (int k = 0; k < 64; ++k) {
            ch.put(off, src_off + off, bytes);
            if (pace_ns) __nanosleep(pace_ns);
        }
        ch.flush();
        if (n == 0 && threadIdx.x == 0) atomicAdd(started, 1u);
        n += 64;
        unsigned m = __activemask();
        if ((__ffs(m) - 1) == (int)(threadIdx.x & 31)) atomicAdd(live_posts, 64ull * __popc(m));
    }
    atomicAdd(posts, n);
}

/* ------------------------- stats ------------------------- */
struct UStats { uint64_t mn, p10, p50, p90, p99, p999, mx; double mean; };
static UStats summarize(std::vector<uint64_t> v) {
    UStats s{}; if (v.empty()) return s;
    double sum = 0; for (uint64_t x : v) sum += (double)x; s.mean = sum / v.size();
    std::sort(v.begin(), v.end());
    auto q = [&](double p) { return v[std::min(v.size() - 1, (size_t)(v.size() * p))]; };
    s.mn = v.front(); s.mx = v.back(); s.p10 = q(.1); s.p50 = q(.5); s.p90 = q(.9); s.p99 = q(.99); s.p999 = q(.999);
    return s;
}
static inline size_t round_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

/* ------------------------- main ------------------------- */
int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    int rank, nranks; MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &nranks);
    CHECK(nranks == 2);
    Cfg cfg; parse(cfg, argc, argv);
    const bool is_rtt = cfg.mode == "rtt", is_latload = cfg.mode == "latload",
               is_msgrate = cfg.mode == "msgrate";
    const int driver = (rank == 0), peer = 1 - rank, nch = cfg.services;

    /* --- probe/bg channel sets --- */
    int probe_ch = 0;
    std::vector<int> bg;
    if (cfg.probe_ring == "same" || nch < 2) {
        probe_ch = 0; for (int c = 0; c < nch; ++c) bg.push_back(c);
    } else {
        probe_ch = nch - 1;
        for (int c = 0; c < nch - 1; ++c) bg.push_back(c);
    }

    /* --- SEC43 §3 queue geometry: one FIFO of --fifo-size slots per service ---
     * latload: CTA b pushes into bg[b % nbg] with all bg_threads threads, so the
     * busiest bg FIFO sees ceil(bg_ctas/nbg)*bg_threads producers; the probe
     * thread adds one when it shares that FIFO (probe-ring same, or nch<2).
     * msgrate: GPU thread g pushes into FIFO g % nch. Other modes: one producer.
     * Fifo::push spins (silently in a Release build) once more producer
     * threads than slots are in flight, so producers_per_queue > queue_slots
     * is refused unless --allow-oversub. */
    int producers_per_queue = 1, queues = 0, queue_slots = cfg.fifo_size;
    const char* bg_map = "per-cta";
    if (is_latload) {
        queues = (int)bg.size();
        int per_bg = ceil_div(cfg.bg_ctas, queues) * cfg.bg_threads;
        bool probe_shares = (cfg.probe_ring == "same" || nch < 2) && cfg.bg_ctas > 0;
        producers_per_queue = std::max(per_bg + (probe_shares ? 1 : 0), 1);
    } else if (is_msgrate) {
        queues = nch; bg_map = "per-thread";
        producers_per_queue = std::max(ceil_div(cfg.ctas * cfg.cta_threads, nch), 1);
    }
    if (driver) {
        fprintf(stderr, "[bench] PROTO rtt=signal-wait-flush\n");
        fprintf(stderr, "[bench] GEOM producers_per_queue=%d queues=%d queue_slots=%d probe_queue=%d bg_map=%s\n",
                producers_per_queue, queues, queue_slots, is_latload ? probe_ch : 0, bg_map);
    }
    if (producers_per_queue > queue_slots) {
        if (driver) fprintf(stderr, "[bench] GEOM OVERSUBSCRIBED producers_per_queue=%d > queue_slots=%d%s\n",
                            producers_per_queue, queue_slots, cfg.allow_oversub ? " (--allow-oversub)" : "");
        if (!cfg.allow_oversub) { MPI_Finalize(); return 4; }
    }

    CUDACHECK(cudaSetDevice(0));

    const long psz = sysconf(_SC_PAGESIZE);
    const size_t stride = std::max<size_t>(64, round_up(cfg.bytes, 16));
    const size_t nslots = is_msgrate ? (size_t)cfg.ctas * cfg.cta_threads
                        : is_latload ? (size_t)cfg.bg_ctas * cfg.bg_threads + 1 : 1;
    const size_t src_off = round_up(std::max<size_t>(nslots * stride, 1 << 20), (size_t)psz);
    const size_t buf_sz = 2 * src_off;
    const size_t flag_off = is_latload ? (size_t)cfg.bg_ctas * cfg.bg_threads * stride : 0;

    void* buf = nullptr; CUDACHECK(cudaMalloc(&buf, buf_sz));
    CUDACHECK(cudaMemset(buf, 0, src_off));
    CUDACHECK(cudaMemset((char*)buf + src_off, 0xA5, src_off));

    /* --- bootstrap + communicator --- */
    auto bootstrap = std::make_shared<mscclpp::TcpBootstrap>(rank, nranks);
    mscclpp::UniqueId uid;
    if (rank == 0) uid = mscclpp::TcpBootstrap::createUniqueId();
    MPI_Bcast(uid.data(), (int)uid.size(), MPI_BYTE, 0, MPI_COMM_WORLD);
    bootstrap->initialize(uid);
    mscclpp::Communicator comm(bootstrap);

    const mscclpp::Transport ib = mscclpp::Transport::IB0;
    mscclpp::RegisteredMemory localMem = comm.registerMemory(buf, buf_sz, ib);

    /* one ProxyService (thread+FIFO) + one connection/QP/semaphore per channel */
    std::vector<std::shared_ptr<mscclpp::ProxyService>> services;
    std::vector<mscclpp::PortChannel> channels;
    {
        std::vector<std::shared_future<mscclpp::Connection>> connF(nch);
        for (int s = 0; s < nch; ++s) {
            mscclpp::EndpointConfig ecfg;
            ecfg.transport = ib;
            ecfg.maxWriteQueueSize = cfg.wqsize;
            connF[s] = comm.connect(ecfg, peer);
        }
        comm.sendMemory(localMem, peer);
        auto remoteF = comm.recvMemory(peer);
        for (int s = 0; s < nch; ++s) {
            services.push_back(std::make_shared<mscclpp::ProxyService>(cfg.fifo_size));
            auto sema = comm.buildSemaphore(connF[s].get(), peer).get();
            mscclpp::SemaphoreId cid = services[s]->addSemaphore(sema);
            mscclpp::MemoryId dst = services[s]->addMemory(remoteF.get());
            mscclpp::MemoryId src = services[s]->addMemory(localMem);
            channels.push_back(services[s]->portChannel(cid, dst, src));
        }
        std::set<int> tids_before = list_tids();
        for (auto& s : services) s->startProxy();
        usleep(200000);                          /* let each service thread run numaBind() */
        { int numa = -1; try { numa = mscclpp::getDeviceNumaNode(0); } catch (...) { numa = -1; }
          fprintf(stderr, "[bench] AFFINITY numa=%d pe=%d services=%d\n", numa, rank, nch); }
        print_affinity(tids_before, rank);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    ChanHandle* d_chans;
    CUDACHECK(cudaMalloc(&d_chans, sizeof(ChanHandle) * nch));
    {
        std::vector<ChanHandle> h;
        for (auto& c : channels) h.push_back(c.deviceHandle());
        CUDACHECK(cudaMemcpy(d_chans, h.data(), sizeof(ChanHandle) * nch, cudaMemcpyHostToDevice));
    }

    int* d_bg = nullptr;
    if (is_latload) {
        CUDACHECK(cudaMalloc(&d_bg, sizeof(int) * bg.size()));
        CUDACHECK(cudaMemcpy(d_bg, bg.data(), sizeof(int) * bg.size(), cudaMemcpyHostToDevice));
    }

    uint64_t* d_out; CUDACHECK(cudaMalloc(&d_out, sizeof(uint64_t) * cfg.iters));
    CUDACHECK(cudaMemset(d_out, 0, sizeof(uint64_t) * cfg.iters));
    volatile uint64_t* flag = (volatile uint64_t*)((char*)buf + flag_off);
    uint64_t* flag_src = (uint64_t*)((char*)buf + src_off + flag_off);

    auto launch = [&](int n, uint64_t* out, cudaStream_t s) {
        if (is_rtt || is_latload)
            k_ms_rtt<<<1, 1, 0, s>>>(d_chans, is_latload ? probe_ch : 0, flag, flag_src,
                                     flag_off, src_off, n, driver, out);
        else if (!driver) return;
        else if (cfg.mode == "issue") k_ms_lat<<<1, 1, 0, s>>>(d_chans, cfg.bytes, n, 0, src_off, out);
        else if (cfg.mode == "putc")  k_ms_lat<<<1, 1, 0, s>>>(d_chans, cfg.bytes, n, 1, src_off, out);
        else if (is_msgrate) {
            k_ms_msgrate<<<cfg.ctas, cfg.cta_threads, 0, s>>>(d_chans, nch, cfg.bytes, n, stride, src_off);
            k_ms_flush_all<<<1, 1, 0, s>>>(d_chans, nch);
        }
        else { fprintf(stderr, "unknown mode %s\n", cfg.mode.c_str()); MPI_Abort(MPI_COMM_WORLD, 2); }
    };
    auto reset_flags = [&]() {
        CUDACHECK(cudaMemset((char*)buf + flag_off, 0, 8));
        CUDACHECK(cudaDeviceSynchronize()); MPI_Barrier(MPI_COMM_WORLD); };
    reset_flags();
    launch(cfg.warmup, nullptr, 0); CUDACHECK(cudaDeviceSynchronize()); MPI_Barrier(MPI_COMM_WORLD);
    reset_flags();

    cudaEvent_t e0, e1; CUDACHECK(cudaEventCreate(&e0)); CUDACHECK(cudaEventCreate(&e1));
    float ms = 0.f, bg_ms = 0.f; unsigned long long bg_posts = 0;
    double bg_win_mmps = 0.0, bg_peer_win_mmps = 0.0;
    if (is_latload) {
        cudaStream_t s_probe, s_bg; CUDACHECK(cudaStreamCreate(&s_probe)); CUDACHECK(cudaStreamCreate(&s_bg));
        int *h_stop, *d_stop; unsigned long long* d_posts;
        CUDACHECK(cudaHostAlloc(&h_stop, sizeof(int), cudaHostAllocMapped)); *h_stop = 0;
        CUDACHECK(cudaHostGetDevicePointer(&d_stop, h_stop, 0));
        CUDACHECK(cudaMalloc(&d_posts, 8)); CUDACHECK(cudaMemset(d_posts, 0, 8));
        /* SEC43 §1/§2: host-mapped readiness counter + live post counter */
        unsigned int *h_started, *d_started; unsigned long long *h_live, *d_live;
        CUDACHECK(cudaHostAlloc(&h_started, sizeof(*h_started), cudaHostAllocMapped)); *h_started = 0;
        CUDACHECK(cudaHostGetDevicePointer(&d_started, h_started, 0));
        CUDACHECK(cudaHostAlloc(&h_live, sizeof(*h_live), cudaHostAllocMapped)); *h_live = 0;
        CUDACHECK(cudaHostGetDevicePointer(&d_live, h_live, 0));
        cudaEvent_t b0, b1; CUDACHECK(cudaEventCreate(&b0)); CUDACHECK(cudaEventCreate(&b1));
        if (cfg.bg_ctas > 0) {
            CUDACHECK(cudaEventRecord(b0, s_bg));
            double t_launch = now_ms();
            k_ms_bgload<<<cfg.bg_ctas, cfg.bg_threads, 0, s_bg>>>(d_chans, d_bg, (int)bg.size(),
                cfg.bytes, stride, src_off, d_stop, d_posts, d_started, d_live,
                (unsigned int)std::max<long>(cfg.bg_pace_ns, 0));
            CUDACHECK(cudaGetLastError());
            /* background-ready handshake: every CTA has completed its first batch */
            while (*(volatile unsigned int*)h_started < (unsigned int)cfg.bg_ctas) {
                if (now_ms() - t_launch > 30000.0) {
                    fprintf(stderr, "[bench] BGREADY timeout pe=%d started=%u/%d after 30 s\n",
                            rank, *(volatile unsigned int*)h_started, cfg.bg_ctas);
                    MPI_Abort(MPI_COMM_WORLD, 5);
                }
                std::this_thread::yield();
            }
            double t_ready = now_ms() - t_launch;
            if (cfg.bg_settle_ms > 0) usleep((useconds_t)cfg.bg_settle_ms * 1000);
            fprintf(stderr, "[bench] BGREADY ctas=%d settle_ms=%d t_ready_ms=%.1f pe=%d pace_ns=%ld\n",
                    cfg.bg_ctas, cfg.bg_settle_ms, t_ready, rank, cfg.bg_pace_ns);
        }
        MPI_Barrier(MPI_COMM_WORLD);             /* both ranks, even with no background */
        unsigned long long P0 = *(volatile unsigned long long*)h_live; double T0 = now_ms();
        CUDACHECK(cudaEventRecord(e0, s_probe));
        launch(cfg.iters, d_out, s_probe);
        CUDACHECK(cudaEventRecord(e1, s_probe));
        CUDACHECK(cudaStreamSynchronize(s_probe));
        unsigned long long P1 = *(volatile unsigned long long*)h_live; double T1 = now_ms();
        CUDACHECK(cudaEventElapsedTime(&ms, e0, e1));
        if (cfg.bg_ctas > 0 && T1 > T0) bg_win_mmps = (double)(P1 - P0) / ((T1 - T0) * 1e3);
        if (cfg.bg_ctas > 0) {
            *h_stop = 1;
            CUDACHECK(cudaEventRecord(b1, s_bg)); CUDACHECK(cudaStreamSynchronize(s_bg));
            CUDACHECK(cudaEventElapsedTime(&bg_ms, b0, b1));
            CUDACHECK(cudaMemcpy(&bg_posts, d_posts, 8, cudaMemcpyDeviceToHost));
        }
        /* SEC43 §2: exchange the windowed carried rate with the peer */
        double wins[2] = {0.0, 0.0};
        MPI_Allgather(&bg_win_mmps, 1, MPI_DOUBLE, wins, 1, MPI_DOUBLE, MPI_COMM_WORLD);
        bg_peer_win_mmps = wins[peer];
        fprintf(stderr, "[bench] WIN pe=%d posts=%llu ms=%.3f bg_win_mmps=%.4f peer=%.4f\n",
                rank, P1 - P0, T1 - T0, bg_win_mmps, bg_peer_win_mmps);
    } else {
        CUDACHECK(cudaEventRecord(e0));
        launch(cfg.iters, d_out, 0);
        CUDACHECK(cudaEventRecord(e1));
        CUDACHECK(cudaDeviceSynchronize());
        CUDACHECK(cudaEventElapsedTime(&ms, e0, e1));
    }
    MPI_Barrier(MPI_COMM_WORLD);

    if (driver) {
        std::vector<uint64_t> h(cfg.iters);
        CUDACHECK(cudaMemcpy(h.data(), d_out, sizeof(uint64_t) * cfg.iters, cudaMemcpyDeviceToHost));
        UStats st = summarize(h);
        if (!cfg.dump.empty()) { FILE* f = fopen(cfg.dump.c_str(), "w");   /* SEC43 §5: iter,ns */
            if (f) { for (size_t i = 0; i < h.size(); ++i) fprintf(f, "%zu,%llu\n", i, (unsigned long long)h[i]); fclose(f); }
            else fprintf(stderr, "[bench] could not open dump %s\n", cfg.dump.c_str()); }
        uint64_t clk[2] = {0, 0}; CUDACHECK(cudaMemcpyFromSymbol(clk, g_ms_clk, sizeof clk));
        double sm_mhz = clk[1] ? (double)clk[0] * 1000.0 / (double)clk[1] : 0.0;
        char host[64]; gethostname(host, sizeof host);
        const char* HDR = "mode,host,transport,bytes,ctas,threads,iters,msgs,ms,mmps,gbps,p50_ns,p99_ns,pe,"
                          "sm_mhz,min_ns,p10_ns,p90_ns,p999_ns,max_ns,mean_ns,p50_first_ns,bg_ctas,bg_mmps"
                          ",bg_win_mmps,bg_peer_win_mmps,producers_per_queue,queues,queue_slots";
        if (cfg.header) printf("%s\n", HDR);
        long msgs = is_msgrate ? (long)cfg.iters * cfg.ctas * cfg.cta_threads : cfg.iters;
        double mmps = msgs / (ms * 1e3), gbps = (double)msgs * cfg.bytes / (ms * 1e6);
        double bg_mmps = bg_ms > 0.f ? (double)bg_posts / (bg_ms * 1e3) : 0.0;
        printf("mscclpp_%s,%s,mscclpp_svc%d,%d,%d,%d,%d,%ld,%.4f,%.4f,%.4f,%llu,%llu,%d,%.1f,"
               "%llu,%llu,%llu,%llu,%llu,%.1f,0,%d,%.4f,%.4f,%.4f,%d,%d,%d\n",
               cfg.mode.c_str(), host, nch, cfg.bytes,
               is_msgrate ? cfg.ctas : 1, is_msgrate ? cfg.cta_threads : 1, cfg.iters, msgs, ms, mmps, gbps,
               (unsigned long long)st.p50, (unsigned long long)st.p99, rank, sm_mhz,
               (unsigned long long)st.mn, (unsigned long long)st.p10, (unsigned long long)st.p90,
               (unsigned long long)st.p999, (unsigned long long)st.mx, st.mean, cfg.bg_ctas, bg_mmps,
               bg_win_mmps, bg_peer_win_mmps, producers_per_queue, queues, queue_slots);
        fflush(stdout);
    }
    /* validation: dst bytes hold 0xA5 on the target; rtt flag == iters both PEs */
    int exit_code = 0;
    {
        std::vector<uint8_t> h(src_off);
        CUDACHECK(cudaMemcpy(h.data(), buf, src_off, cudaMemcpyDeviceToHost));
        long bad = 0, total = 0;
        if (is_rtt || is_latload) {
            uint64_t v; memcpy(&v, h.data() + flag_off, 8); total = 1;
            if (v != (uint64_t)cfg.iters) ++bad;
        } else if (!driver) {
            size_t ns = is_msgrate ? (size_t)cfg.ctas * cfg.cta_threads : 1;
            for (size_t s = 0; s < ns; ++s) for (int b = 0; b < cfg.bytes; ++b) { ++total; if (h[s * stride + b] != 0xA5) ++bad; }
        }
        if (total) fprintf(stderr, "[mscclpp] VALIDATE mode=%s pe=%d checked=%ld mismatched=%ld\n",
                           cfg.mode.c_str(), rank, total, bad);
        long any_bad = 0; MPI_Allreduce(&bad, &any_bad, 1, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);
        if (any_bad) exit_code = 3;              /* SEC43 §7 */
    }
    MPI_Barrier(MPI_COMM_WORLD);
    for (auto& s : services) s->stopProxy();
    MPI_Finalize();
    return exit_code;
}
