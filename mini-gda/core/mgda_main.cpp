/* mini-gda core driver: two MPI ranks, one GPU and one NIC each. Rank 0 posts
 * RDMA WRITEs from a GPU thread; rank 1 is the passive target. */
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unistd.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <mpi.h>

#include "mgda_devx.h"
#include "mgda_kernels.cuh"

#define CUDACHECK(x)                                                               \
    do {                                                                           \
        cudaError_t e_ = (x);                                                      \
        if (e_ != cudaSuccess) {                                                   \
            fprintf(stderr, "[mgda] CUDART FAIL %s:%d: %s -> %s\n", __FILE__,      \
                    __LINE__, #x, cudaGetErrorString(e_));                         \
            MPI_Abort(MPI_COMM_WORLD, 1);                                          \
        }                                                                          \
    } while (0)

namespace {

struct Cfg {
    std::string dev = "mlx5_0";
    int port = 1;
    bool uar_bf = true;           /* --uar bf | nc */
    std::string mode = "lat";     /* lat | issue */
    int bytes = 8, iters = 20000, warmup = 1000;
    bool inline_data = false;
    bool stages = false;          /* --stages on: per-iteration stage CSV on stderr (lat only) */
};

void usage_and_exit(const char* bad)
{
    fprintf(stderr, "unknown or bad arg %s\n"
                    "usage: mgda [--dev mlx5_N] [--port N] [--uar bf|nc] [--mode lat|issue]\n"
                    "            [--bytes N] [--iters N] [--warmup N] [--inline on|off] [--stages on|off]\n", bad);
    exit(2);
}

Cfg parse(int argc, char** argv)
{
    Cfg c;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (i + 1 >= argc) usage_and_exit(argv[i]);
        const std::string v = argv[++i];
        if      (a == "--dev")    c.dev = v;
        else if (a == "--port")   c.port = atoi(v.c_str());
        else if (a == "--uar")    c.uar_bf = (v == "bf");
        else if (a == "--mode")   c.mode = v;
        else if (a == "--bytes")  c.bytes = atoi(v.c_str());
        else if (a == "--iters")  c.iters = atoi(v.c_str());
        else if (a == "--warmup") c.warmup = atoi(v.c_str());
        else if (a == "--inline") c.inline_data = (v == "on");
        else if (a == "--stages") c.stages = (v == "on");
        else usage_and_exit(a.c_str());
    }
    if (c.mode != "lat" && c.mode != "issue") usage_and_exit(c.mode.c_str());
    if (c.inline_data && (c.bytes < 1 || c.bytes > 8)) usage_and_exit("--bytes (inline: 1..8)");
    if (c.bytes < 1 || c.iters < 1 || c.warmup < 0) usage_and_exit("--bytes/--iters/--warmup");
    return c;
}

constexpr uint64_t kInlinePayload = 0x1122334455667788ull;
constexpr uint32_t kSourceFill = 0xA5A5A5A5u;

}  // namespace

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    int rank = 0, nranks = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);
    if (nranks != 2) {
        fprintf(stderr, "[mgda] needs exactly 2 ranks\n");
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    const Cfg cfg = parse(argc, argv);
    const bool is_init = (rank == 0);

    /* One GPU per rank: bind it with CUDA_VISIBLE_DEVICES. */
    if (cuInit(0) != CUDA_SUCCESS) MPI_Abort(MPI_COMM_WORLD, 1);
    CUDACHECK(cudaSetDevice(0));
    CUDACHECK(cudaFree(nullptr));   /* make the primary context current for the driver API */

    MgdaDev d;
    MgdaQp q;
    mgda_open(d, cfg.dev, cfg.port, cfg.uar_bf);
    /* The initiator's buffer holds a known pattern and the target's is zeroed, so the
     * post-run check can tell a landed write from a completed no-op. */
    mgda_alloc_data(d, 1u << 20, is_init ? kSourceFill : 0u);
    mgda_create_qp(d, q);
    mgda_qp_to_init(d, q);

    const MgdaWire mine = {q.qpn, 0x1000u, d.mr->rkey, d.lid, (uint64_t)d.data};
    MgdaWire peer = {};
    MPI_Sendrecv(&mine, sizeof mine, MPI_BYTE, 1 - rank, 7, &peer, sizeof peer, MPI_BYTE,
                 1 - rank, 7, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    mgda_qp_to_rts(d, q, peer, mine.psn);
    MPI_Barrier(MPI_COMM_WORLD);

    if (is_init) {
        mgda_qp_t hqp = {};
        hqp.sq_ring = (uint8_t*)q.sq_buf;
        hqp.dbrec   = (uint32_t*)q.db_buf;
        hqp.db_reg  = (uint64_t*)d.uar_dev;
        hqp.cq_ring = (uint8_t*)q.cq_buf;
        hqp.qpn     = q.qpn;
        hqp.lkey    = d.mr->lkey;
        hqp.rkey    = peer.rkey;
        hqp.laddr   = (uint64_t)d.data;
        hqp.raddr   = peer.raddr;
        mgda_qp_t* dqp = nullptr;
        mgda_sample* ds = nullptr;
        int* derr = nullptr;
        CUDACHECK(cudaMalloc(&dqp, sizeof hqp));
        CUDACHECK(cudaMemcpy(dqp, &hqp, sizeof hqp, cudaMemcpyHostToDevice));
        CUDACHECK(cudaMalloc(&ds, sizeof(mgda_sample) * std::max(cfg.iters, cfg.warmup)));
        CUDACHECK(cudaMalloc(&derr, sizeof(int)));
        CUDACHECK(cudaMemset(derr, 0, sizeof(int)));
        const bool stages = cfg.stages && cfg.mode == "lat";
        uint64_t* dstage = nullptr;
        if (stages) CUDACHECK(cudaMalloc(&dstage, sizeof(uint64_t) * 5 * std::max(cfg.iters, cfg.warmup)));

        const bool issue = (cfg.mode == "issue");
        for (int pass = 0; pass < 2; ++pass) {        /* warmup, then the timed run */
            const int n = pass ? cfg.iters : cfg.warmup;
            if (n == 0) continue;
            if (issue) k_mgda_issue<<<1, 1>>>(dqp, cfg.bytes, n, cfg.inline_data, kInlinePayload, ds, derr);
            else if (stages) k_mgda_lat<true><<<1, 1>>>(dqp, cfg.bytes, n, cfg.inline_data, kInlinePayload, ds, dstage, derr);
            else       k_mgda_lat<false><<<1, 1>>>(dqp, cfg.bytes, n, cfg.inline_data, kInlinePayload, ds, nullptr, derr);
            CUDACHECK(cudaDeviceSynchronize());
        }
        int herr = 0;
        CUDACHECK(cudaMemcpy(&herr, derr, sizeof herr, cudaMemcpyDeviceToHost));
        if (herr) fprintf(stderr, "[mgda] kernel error rc=%d (CQE error or timeout)\n", herr);

        std::vector<mgda_sample> hs(cfg.iters);
        CUDACHECK(cudaMemcpy(hs.data(), ds, sizeof(mgda_sample) * cfg.iters, cudaMemcpyDeviceToHost));
        char host[64] = {};
        gethostname(host, sizeof host - 1);
        printf("impl,host,mode,uar,inline,bytes,iter,dev_ns,wqe_ctr,spins,nic\n");
        for (int i = 0; i < cfg.iters; ++i)
            printf("minigda_core,%s,%s,%s,%d,%d,%d,%llu,%u,%u,%s\n", host, cfg.mode.c_str(),
                   cfg.uar_bf ? "bf" : "nc", (int)cfg.inline_data, cfg.bytes, i,
                   (unsigned long long)(hs[i].t1 - hs[i].t0), hs[i].wqe_ctr, hs[i].spins,
                   cfg.dev.c_str());
        if (stages) {
            /* Same columns as reference --stages; retire is ~0 because the CQ record is never written. */
            std::vector<uint64_t> st(5 * (size_t)cfg.iters);
            CUDACHECK(cudaMemcpy(st.data(), dstage, sizeof(uint64_t) * st.size(), cudaMemcpyDeviceToHost));
            fprintf(stderr, "impl,host,db_order,poll_order,inline,bytes,iter,"
                            "stage_wqe_ns,stage_db_ns,stage_wait_ns,stage_seen_ns,stage_retire_ns\n");
            for (int i = 0; i < cfg.iters; ++i) {
                const uint64_t* t = &st[5 * (size_t)i];
                fprintf(stderr, "minigda_core,%s,5,2,%d,%d,%d,%llu,%llu,%llu,%llu,%llu\n", host,
                        (int)cfg.inline_data, cfg.bytes, i, (unsigned long long)(t[1] - t[0]),
                        (unsigned long long)(t[2] - t[1]), (unsigned long long)(t[4] - t[2]),
                        (unsigned long long)(t[3] - t[2]), (unsigned long long)(t[4] - t[3]));
            }
            CUDACHECK(cudaFree(dstage));
        }
        CUDACHECK(cudaFree(dqp));
        CUDACHECK(cudaFree(ds));
        CUDACHECK(cudaFree(derr));
    }
    MPI_Barrier(MPI_COMM_WORLD);

    if (!is_init) {
        /* Every WQE wrote offset 0; check that the payload landed there. */
        std::vector<uint8_t> h(cfg.bytes);
        CUDACHECK(cudaMemcpy(h.data(), (void*)d.data, h.size(), cudaMemcpyDeviceToHost));
        long bad = 0;
        for (int b = 0; b < cfg.bytes; ++b) {
            const uint8_t want = cfg.inline_data ? ((const uint8_t*)&kInlinePayload)[b] : 0xA5;
            if (h[b] != want) ++bad;
        }
        fprintf(stderr, "[mgda] VALIDATE bytes=%d mismatched=%ld\n", cfg.bytes, bad);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    mgda_destroy(d, q);
    MPI_Finalize();
    return 0;
}
