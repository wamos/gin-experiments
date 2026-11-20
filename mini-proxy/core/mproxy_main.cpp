/* mini-proxy core driver: two MPI ranks, one GPU and one NIC each. Rank 0's GPU thread pushes
 * descriptors and its proxy thread posts the RDMA WRITEs; rank 1 is the passive target. */
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <mpi.h>

#include "mproxy_host.h"
#include "mproxy_kernels.cuh"

#define CUDACHECK(x)                                                                \
    do {                                                                            \
        cudaError_t e_ = (x);                                                       \
        if (e_ != cudaSuccess) {                                                    \
            fprintf(stderr, "[mproxy] CUDART FAIL %s:%d: %s -> %s\n", __FILE__,     \
                    __LINE__, #x, cudaGetErrorString(e_));                          \
            MPI_Abort(MPI_COMM_WORLD, 1);                                           \
        }                                                                           \
    } while (0)

namespace {

struct Cfg {
    std::string dev = "mlx5_0";
    int port = 1, gid_idx = -1;
    std::string mode = "lat";  // lat | issue
    int bytes = 8, iters = 20000, warmup = 1000;
    bool inline_desc = false;  // --inline on: payload in the descriptor, posted with IBV_SEND_INLINE
    bool compl_gpu = false;    // --compl gpu: completion counter in GPU memory, written through GDRCopy
    int cpu = -1;              // --cpu N: pin the proxy thread
    bool stages = false;       // --stages on: per-iteration GPU and CPU stage CSV on stderr (lat only)
};

void usage_and_exit(const char* bad)
{
    fprintf(stderr, "unknown or bad arg %s\n"
                    "usage: mproxy [--dev mlx5_N] [--port N] [--gid-idx N] [--mode lat|issue]\n"
                    "              [--bytes N] [--iters N] [--warmup N] [--inline on|off]\n"
                    "              [--compl host|gpu] [--cpu N] [--stages on|off]\n", bad);
    exit(2);
}

Cfg parse(int argc, char** argv)
{
    Cfg c;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (i + 1 >= argc) usage_and_exit(argv[i]);
        const std::string v = argv[++i];
        if      (a == "--dev")     c.dev = v;
        else if (a == "--port")    c.port = atoi(v.c_str());
        else if (a == "--gid-idx") c.gid_idx = atoi(v.c_str());
        else if (a == "--mode")    c.mode = v;
        else if (a == "--bytes")   c.bytes = atoi(v.c_str());
        else if (a == "--iters")   c.iters = atoi(v.c_str());
        else if (a == "--warmup")  c.warmup = atoi(v.c_str());
        else if (a == "--inline")  c.inline_desc = (v == "on");
        else if (a == "--compl")   c.compl_gpu = (v == "gpu");
        else if (a == "--cpu")     c.cpu = atoi(v.c_str());
        else if (a == "--stages")  c.stages = (v == "on");
        else usage_and_exit(a.c_str());
    }
    if (c.mode != "lat" && c.mode != "issue") usage_and_exit(c.mode.c_str());
    if (c.inline_desc && (c.bytes < 1 || c.bytes > 8)) usage_and_exit("--bytes (inline: 1..8)");
    if (c.bytes < 1 || c.iters < 1 || c.warmup < 0) usage_and_exit("--bytes/--iters/--warmup");
    return c;
}

constexpr uint64_t kInlinePayload = 0x1122334455667788ull;  // bit 63 clear: fits the 63-bit inline field
constexpr size_t kSrcOff = 1u << 20;                        // dst region [0, 1 MiB), src region after it

}  // namespace

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    int rank = 0, nranks = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);
    if (nranks != 2) {
        fprintf(stderr, "[mproxy] needs exactly 2 ranks\n");
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    const Cfg cfg = parse(argc, argv);
    const bool is_init = (rank == 0);

    /* One GPU per rank: bind it with CUDA_VISIBLE_DEVICES. */
    if (cuInit(0) != CUDA_SUCCESS) MPI_Abort(MPI_COMM_WORLD, 1);
    CUDACHECK(cudaSetDevice(0));
    CUDACHECK(cudaFree(nullptr));  // make the primary context current for the driver API

    MproxyNet net;
    mproxy_net_open(net, cfg.dev, cfg.port, cfg.gid_idx, 2 * kSrcOff);
    /* The source holds a known pattern and the target's dst is zeroed, so the post-run check
     * can tell a landed write from a completed no-op. */
    CUDACHECK(cudaMemset((void*)net.buf, 0, kSrcOff));
    CUDACHECK(cudaMemset((void*)(net.buf + kSrcOff), 0xA5, kSrcOff));

    const MproxyWire mine = mproxy_net_wire(net, 0x2000u);
    MproxyWire peer = {};
    MPI_Sendrecv(&mine, sizeof mine, MPI_BYTE, 1 - rank, 7, &peer, sizeof peer, MPI_BYTE, 1 - rank, 7,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    mproxy_net_connect(net, peer, mine.psn);

    MproxyRing ring;
    int ok = 1;
    if (is_init) ok = mproxy_ring_create(ring, cfg.compl_gpu, cfg.inline_desc, (uint32_t)cfg.bytes) ? 1 : 0;
    int ok_all = 0;
    MPI_Allreduce(&ok, &ok_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (!ok_all) {
        MPI_Finalize();
        return 6;  // same code as the reference when the completion path is unavailable
    }
    MPI_Barrier(MPI_COMM_WORLD);

    int run_error = 0;
    if (is_init) {
        const int nmax = std::max(cfg.iters, cfg.warmup);
        const bool stages = cfg.stages && cfg.mode == "lat";
        std::vector<MproxyStage> cpu_stage;
        MproxyWorker w;
        w.net = &net;
        w.ring = &ring;
        w.rbase = peer.raddr;
        w.rkey = peer.rkey;
        w.src_off = kSrcOff;
        w.cpu = cfg.cpu;
        if (stages) {
            cpu_stage.assign((size_t)cfg.warmup + cfg.iters, MproxyStage{0, 0, 0, 0});
            w.stage = cpu_stage.data();
            w.stage_cap = cpu_stage.size();
        }
        const double ticks_per_ns = mproxy_ticks_per_ns();
        std::thread proxy(mproxy_worker_run, &w);

        mproxy_ring_t* dring = nullptr;
        mproxy_sample* ds = nullptr;
        uint64_t* dstage = nullptr;
        int* derr = nullptr;
        CUDACHECK(cudaMalloc(&dring, sizeof ring.view));
        CUDACHECK(cudaMemcpy(dring, &ring.view, sizeof ring.view, cudaMemcpyHostToDevice));
        CUDACHECK(cudaMalloc(&ds, sizeof(mproxy_sample) * nmax));
        CUDACHECK(cudaMalloc(&derr, sizeof(int)));
        CUDACHECK(cudaMemset(derr, 0, sizeof(int)));
        if (stages) CUDACHECK(cudaMalloc(&dstage, sizeof(uint64_t) * 3 * nmax));

        const bool issue = (cfg.mode == "issue");
        for (int pass = 0; pass < 2; ++pass) {  // warmup, then the timed run
            const int n = pass ? cfg.iters : cfg.warmup;
            if (n == 0) continue;
            if (issue) k_mproxy_issue<<<1, 1>>>(dring, n, kInlinePayload, ds, derr);
            else if (stages) k_mproxy_lat<true><<<1, 1>>>(dring, n, kInlinePayload, ds, dstage, derr);
            else k_mproxy_lat<false><<<1, 1>>>(dring, n, kInlinePayload, ds, nullptr, derr);
            CUDACHECK(cudaDeviceSynchronize());
        }
        w.stop.store(1);
        proxy.join();
        CUDACHECK(cudaMemcpy(&run_error, derr, sizeof run_error, cudaMemcpyDeviceToHost));
        if (run_error) fprintf(stderr, "[mproxy] kernel error rc=%d (completion timeout)\n", run_error);
        if (w.error.load()) {
            fprintf(stderr, "[mproxy] proxy thread error\n");
            run_error = 1;
        }

        std::vector<mproxy_sample> hs(cfg.iters);
        CUDACHECK(cudaMemcpy(hs.data(), ds, sizeof(mproxy_sample) * cfg.iters, cudaMemcpyDeviceToHost));
        char host[64] = {};
        gethostname(host, sizeof host - 1);
        const char* compl_name = cfg.compl_gpu ? "gpu" : "host";
        printf("impl,host,mode,compl,inline,bytes,iter,dev_ns,spins,nic\n");
        for (int i = 0; i < cfg.iters; ++i)
            printf("miniproxy_core,%s,%s,%s,%d,%d,%d,%llu,%u,%s\n", host, cfg.mode.c_str(), compl_name,
                   (int)cfg.inline_desc, cfg.bytes, i, (unsigned long long)(hs[i].t1 - hs[i].t0), hs[i].spins,
                   cfg.dev.c_str());
        if (stages) {
            /* GPU spans use globaltimer, CPU spans use the host counter; spans are not mixed across clocks.
             * Timed iteration i is slot warmup + i, since the ring position carries over from warmup. */
            std::vector<uint64_t> st(3 * (size_t)cfg.iters);
            CUDACHECK(cudaMemcpy(st.data(), dstage, sizeof(uint64_t) * st.size(), cudaMemcpyDeviceToHost));
            auto ns = [&](uint64_t a, uint64_t b) { return (unsigned long long)((double)(b - a) / ticks_per_ns); };
            fprintf(stderr, "impl,host,compl,inline,bytes,iter,gpu_push_ns,gpu_wait_ns,"
                            "cpu_seen_to_post_ns,cpu_post_to_cqe_ns,cpu_cqe_to_pub_ns\n");
            for (int i = 0; i < cfg.iters; ++i) {
                const uint64_t* t = &st[3 * (size_t)i];
                const MproxyStage& c = cpu_stage[(size_t)cfg.warmup + i];
                fprintf(stderr, "miniproxy_core,%s,%s,%d,%d,%d,%llu,%llu,%llu,%llu,%llu\n", host, compl_name,
                        (int)cfg.inline_desc, cfg.bytes, i, (unsigned long long)(t[1] - t[0]),
                        (unsigned long long)(t[2] - t[1]), ns(c.seen, c.posted), ns(c.posted, c.cqe),
                        ns(c.cqe, c.pub));
            }
            CUDACHECK(cudaFree(dstage));
        }
        CUDACHECK(cudaFree(dring));
        CUDACHECK(cudaFree(ds));
        CUDACHECK(cudaFree(derr));
    }
    MPI_Barrier(MPI_COMM_WORLD);

    int bad = 0;
    if (!is_init) {
        /* Every put wrote offset 0; check that the payload landed there. */
        std::vector<uint8_t> h(cfg.bytes);
        CUDACHECK(cudaMemcpy(h.data(), (void*)net.buf, h.size(), cudaMemcpyDeviceToHost));
        for (int b = 0; b < cfg.bytes; ++b) {
            const uint8_t want = cfg.inline_desc ? ((const uint8_t*)&kInlinePayload)[b] : 0xA5;
            if (h[b] != want) ++bad;
        }
        fprintf(stderr, "[mproxy] VALIDATE bytes=%d mismatched=%d\n", cfg.bytes, bad);
    }
    int bad_any = 0;
    MPI_Allreduce(&bad, &bad_any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    int err_any = 0;
    MPI_Allreduce(&run_error, &err_any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

    if (is_init) mproxy_ring_destroy(ring);
    mproxy_net_close(net);
    MPI_Finalize();
    return bad_any ? 3 : (err_any ? 1 : 0);
}
