// Host cost the TorchPass interceptor adds to kernel launches and copies (DevComm Stage 3e).
// Run once without the interceptor, then with LD_PRELOAD of each head's build.

#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

using CUresult = int;
using CUdevice = int;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using CUdeviceptr = unsigned long long;

using ncclResult_t = int;
using ncclComm_t = void*;
using ncclWindow_t = void*;
struct ncclUniqueId {
    char internal[128];
};

// ncclDevCommRequirements as NCCL 2.30.7 defines it (nccl_device/core.h).
struct DevCommRequirements {
    size_t size;
    unsigned int magic;
    unsigned int version;
    void* resource_requirements;
    void* team_requirements;
    bool lsa_multimem;
    int barrier_count;
    int lsa_barrier_count;
    int rail_gin_barrier_count;
    int lsa_ll_a2a_block_count;
    int lsa_ll_a2a_slot_count;
    bool gin_force_enable;
    int gin_context_count;
    int gin_signal_count;
    int gin_counter_count;
    int gin_connection_type;
    bool gin_exclusive_contexts;
    int gin_queue_depth;
    int gin_traffic_class;
    int world_gin_barrier_count;
    bool gin_strong_signals_required;
    bool gin_va_signals_required;
};
constexpr std::size_t kDevCommSize = 240; // ncclDevComm on 2.30.7
constexpr int kMaxRanks = 8;

using GetProcAddressFn = CUresult (*)(const char*, void**, int, uint64_t, int*);
using InitFn = CUresult (*)(unsigned);
using DeviceGetFn = CUresult (*)(CUdevice*, int);
using PrimaryCtxRetainFn = CUresult (*)(CUcontext*, CUdevice);
using CtxSetCurrentFn = CUresult (*)(CUcontext);
using ModuleLoadDataFn = CUresult (*)(CUmodule*, const void*);
using ModuleGetFunctionFn = CUresult (*)(CUfunction*, CUmodule, const char*);
using LaunchKernelFn = CUresult (*)(CUfunction, unsigned, unsigned, unsigned, unsigned,
                                    unsigned, unsigned, unsigned, CUstream, void**, void**);
using StreamCreateFn = CUresult (*)(CUstream*, unsigned);
using StreamSynchronizeFn = CUresult (*)(CUstream);
using MemAllocFn = CUresult (*)(CUdeviceptr*, size_t);
using MemcpyHtoDFn = CUresult (*)(CUdeviceptr, const void*, size_t);
using MemcpyDtoDFn = CUresult (*)(CUdeviceptr, CUdeviceptr, size_t);

using GetUniqueIdFn = ncclResult_t (*)(ncclUniqueId*);
using CommInitRankFn = ncclResult_t (*)(ncclComm_t*, int, ncclUniqueId, int);
using NcclMemAllocFn = ncclResult_t (*)(void**, size_t);
using WindowRegisterFn = ncclResult_t (*)(ncclComm_t, void*, size_t, ncclWindow_t*, int);
using DevCommCreateFn = ncclResult_t (*)(ncclComm_t, const DevCommRequirements*, void*);
using LsaPointerFn = ncclResult_t (*)(ncclWindow_t, size_t, int, void**);

// Empty kernels; the driver JITs the PTX, so no CUDA toolkit is needed.
const char kPtx[] = R"(
.version 8.0
.target sm_90
.address_size 64
.visible .entry k_plain(.param .u64 a, .param .u64 b) { ret; }
.visible .entry k_ptr(.param .u64 p) { ret; }
.visible .entry k_dc(.param .align 8 .b8 dc[240]) { ret; }
.visible .entry k_spin(.param .u64 ns, .param .u64 p) {
    .reg .u64 %t0, %t1, %d, %n;
    .reg .pred %q;
    ld.param.u64 %n, [ns];
    mov.u64 %t0, %globaltimer;
SPIN:
    mov.u64 %t1, %globaltimer;
    sub.u64 %d, %t1, %t0;
    setp.lt.u64 %q, %d, %n;
    @%q bra SPIN;
    ret;
}
.visible .entry k_spin_dc(.param .align 8 .b8 dc[240], .param .u64 ns) {
    .reg .u64 %t0, %t1, %d, %n;
    .reg .pred %q;
    ld.param.u64 %n, [ns];
    mov.u64 %t0, %globaltimer;
SPIN:
    mov.u64 %t1, %globaltimer;
    sub.u64 %d, %t1, %t0;
    setp.lt.u64 %q, %d, %n;
    @%q bra SPIN;
    ret;
}
)";

struct Driver {
    GetProcAddressFn get_proc = nullptr;
    InitFn init = nullptr;
    DeviceGetFn device_get = nullptr;
    PrimaryCtxRetainFn primary_retain = nullptr;
    CtxSetCurrentFn set_current = nullptr;
    ModuleLoadDataFn module_load = nullptr;
    ModuleGetFunctionFn get_function = nullptr;
    LaunchKernelFn launch = nullptr;
    StreamCreateFn stream_create = nullptr;
    StreamSynchronizeFn stream_sync = nullptr;
    MemAllocFn mem_alloc = nullptr;
    MemcpyHtoDFn memcpy_htod = nullptr;
    MemcpyDtoDFn memcpy_dtod = nullptr;
};

struct Nccl {
    GetUniqueIdFn get_unique_id = nullptr;
    CommInitRankFn comm_init_rank = nullptr;
    NcclMemAllocFn mem_alloc = nullptr;
    WindowRegisterFn window_register = nullptr;
    DevCommCreateFn devcomm_create = nullptr;
    LsaPointerFn lsa_pointer = nullptr;
};

[[noreturn]] void Die(const std::string& what) {
    std::fprintf(stderr, "BENCH FAILED: %s\n", what.c_str());
    std::fflush(stderr);
    _exit(3);
}

void Check(int rc, const char* what) {
    if (rc != 0) Die(std::string(what) + " rc=" + std::to_string(rc));
}

// Resolves through cuGetProcAddress, the path cudart takes, so interceptor wrappers apply.
template <typename Fn>
void Resolve(const Driver& d, const char* name, Fn* out) {
    void* fn = nullptr;
    int status = 0;
    Check(d.get_proc(name, &fn, 12080, 0, &status), name);
    if (fn == nullptr) Die(std::string("missing ") + name);
    *out = reinterpret_cast<Fn>(fn);
}

Driver LoadDriver() {
    void* lib = ::dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (lib == nullptr) Die("dlopen libcuda.so.1");
    Driver d;
    d.get_proc = reinterpret_cast<GetProcAddressFn>(::dlsym(lib, "cuGetProcAddress_v2"));
    if (d.get_proc == nullptr) Die("cuGetProcAddress_v2");
    Resolve(d, "cuInit", &d.init);
    Resolve(d, "cuDeviceGet", &d.device_get);
    Resolve(d, "cuDevicePrimaryCtxRetain", &d.primary_retain);
    Resolve(d, "cuCtxSetCurrent", &d.set_current);
    Resolve(d, "cuModuleLoadData", &d.module_load);
    Resolve(d, "cuModuleGetFunction", &d.get_function);
    Resolve(d, "cuLaunchKernel", &d.launch);
    Resolve(d, "cuStreamCreate", &d.stream_create);
    Resolve(d, "cuStreamSynchronize", &d.stream_sync);
    Resolve(d, "cuMemAlloc", &d.mem_alloc);
    Resolve(d, "cuMemcpyHtoD", &d.memcpy_htod);
    Resolve(d, "cuMemcpyDtoD", &d.memcpy_dtod);
    return d;
}

template <typename Fn>
void ResolveNccl(const char* name, Fn* out) {
    // RTLD_DEFAULT finds the preloaded interceptor's export before NCCL's own.
    *out = reinterpret_cast<Fn>(::dlsym(RTLD_DEFAULT, name));
    if (*out == nullptr) Die(std::string("missing ") + name);
}

Nccl LoadNccl() {
    if (::dlopen("libnccl.so.2", RTLD_NOW | RTLD_GLOBAL) == nullptr) Die("dlopen libnccl.so.2");
    Nccl n;
    ResolveNccl("ncclGetUniqueId", &n.get_unique_id);
    ResolveNccl("ncclCommInitRank", &n.comm_init_rank);
    ResolveNccl("ncclMemAlloc", &n.mem_alloc);
    ResolveNccl("ncclCommWindowRegister", &n.window_register);
    ResolveNccl("ncclDevCommCreate", &n.devcomm_create);
    ResolveNccl("ncclGetLsaDevicePointer", &n.lsa_pointer);
    return n;
}

struct Stats {
    double p50 = 0, avg = 0, p99 = 0;
};

Stats Summarize(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    Stats s;
    double total = 0;
    for (double x : v) total += x;
    s.avg = total / v.size();
    s.p50 = v[v.size() / 2];
    s.p99 = v[static_cast<std::size_t>(v.size() * 0.99)];
    return s;
}

int EnvInt(const char* name, int fallback) {
    const char* v = std::getenv(name);
    return v == nullptr ? fallback : std::atoi(v);
}

void Report(const char* phase, const std::string& name, int threads, const Stats& s) {
    std::printf("BENCH phase=%s case=%s threads=%d p50_ns=%.1f avg_ns=%.1f p99_ns=%.1f\n", phase,
                name.c_str(), threads, s.p50, s.avg, s.p99);
    std::fflush(stdout);
}

using Clock = std::chrono::steady_clock;

// BENCH_CPUS (e.g. "10,12,14"): CPUs on the GPU's NUMA node, one timing thread each.
std::vector<int> g_cpus;

void PinTo(int index) {
    if (g_cpus.empty()) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(g_cpus[index % g_cpus.size()], &set);
    if (::pthread_setaffinity_np(::pthread_self(), sizeof(set), &set) != 0) Die("pin");
}

void ParseCpus() {
    const char* v = std::getenv("BENCH_CPUS");
    for (const char* p = v; p != nullptr && *p != '\0';) {
        g_cpus.push_back(std::atoi(p));
        p = std::strchr(p, ',');
        if (p != nullptr) ++p;
    }
}

double ElapsedNs(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::nano>(t1 - t0).count();
}

struct Config {
    int batches = 2000;
    int per_batch = 128; // well under the launch queue depth, so launches never block
    int copy_iters = 2000;
};

// ns per launch for each batch; the batch is timed before the stream sync.
std::vector<double> TimeLaunches(const Driver& d, CUfunction f, void** args, CUstream stream,
                                 const Config& c) {
    std::vector<double> out;
    out.reserve(c.batches);
    for (int b = 0; b < c.batches + 10; ++b) {
        auto t0 = Clock::now();
        for (int i = 0; i < c.per_batch; ++i) {
            Check(d.launch(f, 1, 1, 1, 1, 1, 1, 0, stream, args, nullptr), "cuLaunchKernel");
        }
        auto t1 = Clock::now();
        Check(d.stream_sync(stream), "cuStreamSynchronize");
        if (b >= 10) out.push_back(ElapsedNs(t0, t1) / c.per_batch);
    }
    return out;
}

void RunLaunch(const Driver& d, CUcontext ctx, const char* phase, const char* name,
               CUfunction f, void** args, int threads, const Config& c) {
    std::vector<std::vector<double>> per_thread(threads);
    std::atomic<int> waiting{threads};
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) {
        pool.emplace_back([&, t] {
            PinTo(t);
            Check(d.set_current(ctx), "cuCtxSetCurrent");
            CUstream stream = nullptr;
            Check(d.stream_create(&stream, 1), "cuStreamCreate"); // non-blocking
            waiting.fetch_sub(1);
            while (waiting.load() > 0) {
            }
            per_thread[t] = TimeLaunches(d, f, args, stream, c);
        });
    }
    for (auto& th : pool) th.join();
    std::vector<double> all;
    for (auto& v : per_thread) all.insert(all.end(), v.begin(), v.end());
    Report(phase, name, threads, Summarize(all));
}

// Overlap: kernels that run for a set time, timed end to end (launches plus the final sync).
// Once a kernel outlasts the host cost of a launch, the GPU hides that cost.
void RunOverlap(const Driver& d, const char* name, CUfunction f, void** args,
                unsigned long long* spin_ns, CUstream stream) {
    constexpr int kLaunches = 2000;
    for (unsigned long long us : {2ULL, 5ULL, 10ULL, 20ULL, 50ULL}) {
        *spin_ns = us * 1000;
        std::vector<double> per_launch;
        for (int rep = 0; rep < 6; ++rep) {
            auto t0 = Clock::now();
            for (int i = 0; i < kLaunches; ++i) {
                Check(d.launch(f, 1, 1, 1, 1, 1, 1, 0, stream, args, nullptr), "cuLaunchKernel");
            }
            Check(d.stream_sync(stream), "cuStreamSynchronize");
            if (rep > 0) per_launch.push_back(ElapsedNs(t0, Clock::now()) / kLaunches);
        }
        Report("overlap", std::string(name) + "_" + std::to_string(us) + "us", 1,
               Summarize(per_launch));
    }
}

template <typename CopyFn>
void RunCopy(const char* phase, const std::string& name, int iters, CopyFn copy) {
    std::vector<double> ns;
    ns.reserve(iters);
    for (int i = 0; i < iters + 10; ++i) {
        auto t0 = Clock::now();
        copy();
        auto t1 = Clock::now();
        if (i >= 10) ns.push_back(ElapsedNs(t0, t1));
    }
    Report(phase, name, 1, Summarize(ns));
}

void RunHostCopies(const Driver& d, const char* phase, CUdeviceptr dst, const Config& c) {
    for (std::size_t size : {std::size_t{4} << 10, std::size_t{64} << 10, std::size_t{256} << 10}) {
        std::vector<unsigned char> host(size, 0xa5);
        RunCopy(phase, "htod_" + std::to_string(size >> 10) + "k", c.copy_iters,
                [&] { Check(d.memcpy_htod(dst, host.data(), size), "cuMemcpyHtoD"); });
    }
}

void WriteAll(int fd, const void* p, size_t n) {
    if (::write(fd, p, n) != static_cast<ssize_t>(n)) Die("pipe write");
}

void ReadAll(int fd, void* p, size_t n) {
    auto* c = static_cast<char*>(p);
    while (n > 0) {
        ssize_t r = ::read(fd, c, n);
        if (r <= 0) Die("pipe read");
        c += r;
        n -= static_cast<size_t>(r);
    }
}

struct Armed {
    void* lsa[kMaxRanks] = {}; // one LSA address per rank's slot of the window
    unsigned char devcomm[kDevCommSize] = {};
};

// Collective on every rank: communicator, one symmetric window, one DevComm.
Armed ArmRank(int rank, int ranks, const ncclUniqueId& id) {
    Nccl n = LoadNccl();
    ncclComm_t comm = nullptr;
    Check(n.comm_init_rank(&comm, ranks, id, rank), "ncclCommInitRank");
    void* buf = nullptr;
    const size_t bytes = size_t{8} << 20;
    Check(n.mem_alloc(&buf, bytes), "ncclMemAlloc");
    ncclWindow_t win = nullptr;
    Check(n.window_register(comm, buf, bytes, &win, /*NCCL_WIN_COLL_SYMMETRIC=*/1),
          "ncclCommWindowRegister");
    DevCommRequirements reqs{};
    reqs.size = sizeof(reqs);
    reqs.magic = 0xcafebeef; // NCCL_API_MAGIC
    reqs.version = 23007;
    reqs.gin_context_count = 4;
    reqs.gin_traffic_class = INT32_MIN; // NCCL_CONFIG_UNDEF_INT
    reqs.gin_strong_signals_required = true;
    reqs.gin_va_signals_required = true;
    alignas(16) unsigned char out[1024] = {};
    Check(n.devcomm_create(comm, &reqs, out), "ncclDevCommCreate");
    Armed a;
    std::memcpy(a.devcomm, out, kDevCommSize);
    for (int r = 0; r < ranks; ++r) {
        Check(n.lsa_pointer(win, 0, r, &a.lsa[r]), "ncclGetLsaDevicePointer");
    }
    return a;
}

CUcontext InitDevice(const Driver& d, int ordinal) {
    Check(d.init(0), "cuInit");
    CUdevice dev = 0;
    Check(d.device_get(&dev, ordinal), "cuDeviceGet");
    CUcontext ctx = nullptr;
    Check(d.primary_retain(&ctx, dev), "cuDevicePrimaryCtxRetain");
    Check(d.set_current(ctx), "cuCtxSetCurrent");
    return ctx;
}

// Starts peer rank r as a fresh process with its own LOCAL_RANK, so its interceptor gets its
// own identity and proxy; an inherited owner pid would make it a passive subprocess.
pid_t SpawnPeer(int r, int id_fd, int done_fd, int ready_fd) {
    pid_t pid = ::fork();
    if (pid != 0) return pid;
    const std::string rank = std::to_string(r);
    const std::string fds = std::to_string(id_fd) + "," + std::to_string(done_fd) + "," +
                            std::to_string(ready_fd);
    ::unsetenv("TORCHPASS_INTERCEPTOR_OWNER_PID");
    ::setenv("LOCAL_RANK", rank.c_str(), 1);
    ::setenv("RANK", rank.c_str(), 1);
    ::setenv("BENCH_PEER_RANK", rank.c_str(), 1);
    ::setenv("BENCH_PEER_FDS", fds.c_str(), 1);
    char* argv[] = {const_cast<char*>("launch_overhead_bench"), nullptr};
    ::execv("/proc/self/exe", argv);
    Die("execv /proc/self/exe");
}

[[noreturn]] void PeerMain(int rank, int ranks, int id_fd, int done_fd, int ready_fd) {
    Driver d = LoadDriver();
    InitDevice(d, rank);
    ncclUniqueId id;
    ReadAll(id_fd, &id, sizeof(id));
    ArmRank(rank, ranks, id);
    char c = 1;
    WriteAll(ready_fd, &c, 1);
    ReadAll(done_fd, &c, 1);
    _exit(0);
}

} // namespace

int main() {
    const int ranks = std::min(EnvInt("BENCH_RANKS", 2), kMaxRanks);
    if (const char* peer = std::getenv("BENCH_PEER_RANK")) {
        int id_fd = -1, done_fd = -1, ready_fd = -1;
        const char* fds = std::getenv("BENCH_PEER_FDS");
        if (fds == nullptr || std::sscanf(fds, "%d,%d,%d", &id_fd, &done_fd, &ready_fd) != 3) {
            Die("BENCH_PEER_FDS");
        }
        PeerMain(std::atoi(peer), ranks, id_fd, done_fd, ready_fd);
    }
    Config c;
    c.batches = EnvInt("BENCH_BATCHES", c.batches);
    c.per_batch = EnvInt("BENCH_PER_BATCH", c.per_batch);
    c.copy_iters = EnvInt("BENCH_COPY_ITERS", c.copy_iters);

    // Start the peer ranks before any CUDA call in this process.
    std::vector<int> id_w, done_w;
    int ready[2];
    if (::pipe(ready) != 0) Die("pipe");
    std::vector<pid_t> peers;
    for (int r = 1; r < ranks; ++r) {
        int id_p[2], done_p[2];
        if (::pipe(id_p) != 0 || ::pipe(done_p) != 0) Die("pipe");
        pid_t pid = SpawnPeer(r, id_p[0], done_p[0], ready[1]);
        if (pid < 0) Die("fork");
        id_w.push_back(id_p[1]);
        done_w.push_back(done_p[1]);
        peers.push_back(pid);
    }

    // Pinned after the peers start, so they do not inherit it; copies time on the first CPU.
    ParseCpus();
    PinTo(0);
    std::printf("BENCH cpus=%s\n", std::getenv("BENCH_CPUS") ? std::getenv("BENCH_CPUS") : "any");
    Driver d = LoadDriver();
    CUcontext ctx = InitDevice(d, 0);
    CUmodule mod = nullptr;
    Check(d.module_load(&mod, kPtx), "cuModuleLoadData");
    CUfunction k_plain = nullptr, k_ptr = nullptr, k_dc = nullptr, k_spin = nullptr,
               k_spin_dc = nullptr;
    Check(d.get_function(&k_plain, mod, "k_plain"), "k_plain");
    Check(d.get_function(&k_ptr, mod, "k_ptr"), "k_ptr");
    Check(d.get_function(&k_dc, mod, "k_dc"), "k_dc");
    Check(d.get_function(&k_spin, mod, "k_spin"), "k_spin");
    Check(d.get_function(&k_spin_dc, mod, "k_spin_dc"), "k_spin_dc");
    CUdeviceptr dst = 0, src = 0, table = 0, devcomm_copy = 0;
    Check(d.mem_alloc(&dst, size_t{256} << 10), "cuMemAlloc");
    Check(d.mem_alloc(&src, size_t{4} << 10), "cuMemAlloc");
    Check(d.mem_alloc(&table, kMaxRanks * sizeof(void*)), "cuMemAlloc");
    Check(d.mem_alloc(&devcomm_copy, kDevCommSize), "cuMemAlloc");

    unsigned long long a = 0x1234, b = 0;
    void* plain_args[] = {&a, &b};
    RunLaunch(d, ctx, "unarmed", "plain", k_plain, plain_args, 1, c);
    RunHostCopies(d, "unarmed", dst, c);

    // Arm: rank 0 makes the id, every rank builds the communicator, window and DevComm.
    Nccl n = LoadNccl();
    ncclUniqueId id;
    Check(n.get_unique_id(&id), "ncclGetUniqueId");
    for (int fd : id_w) WriteAll(fd, &id, sizeof(id));
    Armed armed = ArmRank(0, ranks, id);
    for (int r = 1; r < ranks; ++r) {
        char ch;
        ReadAll(ready[0], &ch, 1);
    }
    Check(d.set_current(ctx), "cuCtxSetCurrent");

    // Stage 3b Part A: by-value DevComm and LSA pointer parameters.
    void* lsa_args[] = {&armed.lsa[0]};
    void* dc_args[] = {armed.devcomm};

    // BENCH_PROFILE_CASE: repeat one armed case for BENCH_PROFILE_SECONDS while perf samples.
    if (const char* pc = std::getenv("BENCH_PROFILE_CASE")) {
        const std::string name = pc;
        const auto window = reinterpret_cast<CUdeviceptr>(armed.lsa[0]);
        std::vector<unsigned char> host(size_t{4} << 10, 0xa5);
        Check(d.memcpy_htod(table, armed.lsa, ranks * sizeof(void*)), "cuMemcpyHtoD");
        Check(d.memcpy_htod(devcomm_copy, armed.devcomm, kDevCommSize), "cuMemcpyHtoD");
        void* table_args[] = {&table};
        void* dc_ptr_args[] = {&devcomm_copy};
        Config p{200, 128, 200};
        const auto deadline =
            Clock::now() + std::chrono::seconds(EnvInt("BENCH_PROFILE_SECONDS", 20));
        std::printf("BENCH profile case=%s ready\n", name.c_str());
        std::fflush(stdout);
        while (Clock::now() < deadline) {
            if (name == "plain") RunLaunch(d, ctx, "profile", "plain", k_plain, plain_args, 1, p);
            else if (name == "plain8") RunLaunch(d, ctx, "profile", "plain", k_plain, plain_args, 8, p);
            else if (name == "lsa") RunLaunch(d, ctx, "profile", "lsa", k_ptr, lsa_args, 1, p);
            else if (name == "devcomm") RunLaunch(d, ctx, "profile", "devcomm", k_dc, dc_args, 1, p);
            else if (name == "devcomm8") RunLaunch(d, ctx, "profile", "devcomm", k_dc, dc_args, 8, p);
            else if (name == "via_table") RunLaunch(d, ctx, "profile", "via_table", k_ptr, table_args, 1, p);
            else if (name == "via_devcomm_copy") {
                RunLaunch(d, ctx, "profile", "via_devcomm_copy", k_ptr, dc_ptr_args, 1, p);
            } else if (name == "htod4k") {
                RunCopy("profile", "htod_4k", p.copy_iters, [&] {
                    Check(d.memcpy_htod(dst, host.data(), host.size()), "cuMemcpyHtoD");
                });
            } else if (name == "table_copy") {
                RunCopy("profile", "table_copy", p.copy_iters, [&] {
                    Check(d.memcpy_htod(table, armed.lsa, ranks * sizeof(void*)), "cuMemcpyHtoD");
                });
            } else if (name == "dtod_window") {
                RunCopy("profile", "dtod_window_4k", p.copy_iters, [&] {
                    Check(d.memcpy_dtod(window, src, size_t{4} << 10), "cuMemcpyDtoD");
                });
            } else {
                Die("unknown BENCH_PROFILE_CASE " + name);
            }
        }
        char ch = 1;
        for (int fd : done_w) WriteAll(fd, &ch, 1);
        for (pid_t pid : peers) ::waitpid(pid, nullptr, 0);
        _exit(0);
    }

    for (int threads : {1, 4, 8}) {
        RunLaunch(d, ctx, "armed", "plain", k_plain, plain_args, threads, c);
        RunLaunch(d, ctx, "armed", "lsa", k_ptr, lsa_args, threads, c);
        RunLaunch(d, ctx, "armed", "devcomm", k_dc, dc_args, threads, c);
    }
    RunHostCopies(d, "armed", dst, c);

    // Overlap: the same three launch kinds with kernels that take 2 to 50 us.
    {
        CUstream stream = nullptr;
        Check(d.stream_create(&stream, 1), "cuStreamCreate");
        PinTo(0);
        unsigned long long spin_ns = 0, none_ptr = 0;
        void* spin_plain[] = {&spin_ns, &none_ptr};
        void* spin_lsa[] = {&spin_ns, &armed.lsa[0]};
        void* spin_dc[] = {armed.devcomm, &spin_ns};
        RunOverlap(d, "plain", k_spin, spin_plain, &spin_ns, stream);
        RunOverlap(d, "lsa", k_spin, spin_lsa, &spin_ns, stream);
        RunOverlap(d, "devcomm", k_spin_dc, spin_dc, &spin_ns, stream);
    }

    // Stage 3a Part C: a table of peer LSA addresses, then a kernel given the table.
    RunCopy("armed", "table_copy", c.copy_iters, [&] {
        Check(d.memcpy_htod(table, armed.lsa, ranks * sizeof(void*)), "cuMemcpyHtoD");
    });
    void* table_args[] = {&table};
    RunLaunch(d, ctx, "armed", "via_table", k_ptr, table_args, 1, c);

    // Stage 3b Part B: a device-to-device copy into this rank's slot of the window.
    const auto window = reinterpret_cast<CUdeviceptr>(armed.lsa[0]);
    RunCopy("armed", "dtod_window_4k", c.copy_iters,
            [&] { Check(d.memcpy_dtod(window, src, size_t{4} << 10), "cuMemcpyDtoD"); });
    RunCopy("armed", "dtod_plain_4k", c.copy_iters,
            [&] { Check(d.memcpy_dtod(dst, src, size_t{4} << 10), "cuMemcpyDtoD"); });

    // Stage 3a Part D: the DevComm copied to device memory, then a kernel given its address.
    // Last: on 3a without Part D this copy marks the job declined.
    RunCopy("armed", "devcomm_copy", c.copy_iters, [&] {
        Check(d.memcpy_htod(devcomm_copy, armed.devcomm, kDevCommSize), "cuMemcpyHtoD");
    });
    void* dc_ptr_args[] = {&devcomm_copy};
    RunLaunch(d, ctx, "armed", "via_devcomm_copy", k_ptr, dc_ptr_args, 1, c);

    char ch = 1;
    for (int fd : done_w) WriteAll(fd, &ch, 1);
    for (pid_t pid : peers) ::waitpid(pid, nullptr, 0);
    std::printf("BENCH done ranks=%d\n", ranks);
    std::fflush(stdout);
    _exit(0);
}
