/* mini-proxy core, host side: one RC QP on plain verbs, one ring, one proxy thread.
 * The data buffer is GPU memory registered as a dma-buf MR, so the NIC reads and writes it directly (GDR). */
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>

#include <cuda.h>
#include <gdrapi.h>
#include <infiniband/verbs.h>

#include "mproxy_ring.h"

/* What each rank sends its peer to connect the RC QP and target its buffer. */
struct MproxyWire {
    uint32_t qpn, psn, rkey;
    uint16_t lid;
    uint64_t raddr;
    uint8_t gid[16];
};

struct MproxyNet {
    ibv_context* ctx = nullptr;
    ibv_pd* pd = nullptr;
    ibv_cq* cq = nullptr;
    ibv_qp* qp = nullptr;
    ibv_mr* mr = nullptr;
    CUdeviceptr raw = 0, buf = 0;  // buf: page-aligned inside raw
    size_t bytes = 0;
    int port = 1, gid_idx = -1;
    uint16_t lid = 0;
    uint8_t gid[16] = {};
};

/* Opens the device, allocates and registers `buf_bytes` of GPU memory, creates the QP in RESET. */
void mproxy_net_open(MproxyNet& n, const std::string& dev, int port, int gid_idx, size_t buf_bytes);
MproxyWire mproxy_net_wire(const MproxyNet& n, uint32_t psn);
void mproxy_net_connect(MproxyNet& n, const MproxyWire& peer, uint32_t my_psn);
void mproxy_net_close(MproxyNet& n);

struct MproxyRing {
    uint64_t* slots = nullptr;           // host-pinned
    uint64_t* consumed = nullptr;        // host-pinned
    uint64_t* completed_host = nullptr;  // host-pinned (completion in host memory)
    CUdeviceptr completed_raw = 0, completed_dev = 0;  // GPU memory (completion through GDRCopy)
    gdr_t gdr = nullptr;
    gdr_mh_t mh = {};
    void* gdr_map = nullptr;
    uint64_t* completed_bar = nullptr;  // CPU mapping of completed_dev
    bool compl_gpu = false;
    mproxy_ring_t view = {};  // what the GPU gets, with device pointers
};

/* Returns false if --compl gpu was asked for and GDRCopy is unavailable (no /dev/gdrdrv). */
bool mproxy_ring_create(MproxyRing& r, bool compl_gpu, bool inline_desc, uint32_t bytes);
void mproxy_ring_destroy(MproxyRing& r);

/* CPU timestamps for one slot, in counter ticks: descriptor seen, WR posted, CQE seen, completion published. */
struct MproxyStage {
    uint64_t seen, posted, cqe, pub;
};

struct MproxyWorker {
    MproxyNet* net = nullptr;
    MproxyRing* ring = nullptr;
    uint64_t rbase = 0;
    uint32_t rkey = 0;
    size_t src_off = 0;  // local source region starts here in net->buf
    int cpu = -1;        // pin the proxy thread to this CPU, -1 to leave it
    MproxyStage* stage = nullptr;
    size_t stage_cap = 0;
    std::atomic<int> stop{0};
    std::atomic<int> error{0};
};

/* The proxy thread body: runs until w->stop, or sets w->error on a failed post or CQE. */
void mproxy_worker_run(MproxyWorker* w);

uint64_t mproxy_ticks();
double mproxy_ticks_per_ns();  // calibrated once, on first use
