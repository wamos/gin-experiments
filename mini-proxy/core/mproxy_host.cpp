/* mini-proxy core, host side. Steps follow reference mproxy_host.cpp: dma-buf MR, RC QP
 * on plain verbs, host-pinned ring, completion counter in host memory or GPU memory via GDRCopy. */
#include "mproxy_host.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#define MP_CHECK(x)                                                                    \
    do {                                                                               \
        if (!(x)) {                                                                    \
            fprintf(stderr, "[mproxy] CHECK FAIL %s:%d: %s (errno %d: %s)\n", __FILE__, \
                    __LINE__, #x, errno, strerror(errno));                             \
            exit(1);                                                                   \
        }                                                                              \
    } while (0)

#define MP_CU(x)                                                                         \
    do {                                                                                 \
        CUresult r_ = (x);                                                               \
        if (r_ != CUDA_SUCCESS) {                                                        \
            const char* s_ = nullptr;                                                    \
            cuGetErrorString(r_, &s_);                                                   \
            fprintf(stderr, "[mproxy] CU FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #x, \
                    s_ ? s_ : "?");                                                      \
            exit(1);                                                                     \
        }                                                                                \
    } while (0)

namespace {

constexpr int kSqDepth = 64;       // one WR in flight in this core; headroom only
constexpr size_t kGpuPage = 65536;  // GDRCopy pins whole 64 KiB GPU pages

size_t round_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

}  // namespace

/* ------------------------------- verbs ------------------------------- */

void mproxy_net_open(MproxyNet& n, const std::string& dev, int port, int gid_idx, size_t buf_bytes)
{
    int ndev = 0;
    ibv_device** devs = ibv_get_device_list(&ndev);
    MP_CHECK(devs);
    ibv_device* d = nullptr;
    for (int i = 0; i < ndev; ++i)
        if (dev == ibv_get_device_name(devs[i])) d = devs[i];
    MP_CHECK(d);
    n.ctx = ibv_open_device(d);
    ibv_free_device_list(devs);
    MP_CHECK(n.ctx);
    n.pd = ibv_alloc_pd(n.ctx);
    MP_CHECK(n.pd);
    n.port = port;
    n.gid_idx = gid_idx;
    ibv_port_attr pa = {};
    MP_CHECK(ibv_query_port(n.ctx, port, &pa) == 0);
    n.lid = pa.lid;
    if (gid_idx >= 0) {
        ibv_gid g = {};
        MP_CHECK(ibv_query_gid(n.ctx, port, gid_idx, &g) == 0);
        memcpy(n.gid, g.raw, 16);
    }

    // GPU buffer, page-aligned, registered through dma-buf so the NIC DMAs GPU memory directly.
    const size_t psz = (size_t)sysconf(_SC_PAGESIZE);
    n.bytes = round_up(buf_bytes, psz);
    MP_CU(cuMemAlloc(&n.raw, n.bytes + psz));
    n.buf = (CUdeviceptr)round_up((size_t)n.raw, psz);
    int fd = -1;
    MP_CU(cuMemGetHandleForAddressRange(&fd, n.buf, n.bytes, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0));
    n.mr = ibv_reg_dmabuf_mr(n.pd, 0, n.bytes, (uint64_t)n.buf, fd,
                             IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ);
    close(fd);
    MP_CHECK(n.mr);

    n.cq = ibv_create_cq(n.ctx, 2 * kSqDepth, nullptr, nullptr, 0);
    MP_CHECK(n.cq);
    ibv_qp_init_attr a = {};
    a.send_cq = n.cq;
    a.recv_cq = n.cq;
    a.qp_type = IBV_QPT_RC;
    a.cap.max_send_wr = kSqDepth;
    a.cap.max_recv_wr = 1;
    a.cap.max_send_sge = 1;
    a.cap.max_recv_sge = 1;
    a.cap.max_inline_data = 64;
    n.qp = ibv_create_qp(n.pd, &a);
    MP_CHECK(n.qp);
}

MproxyWire mproxy_net_wire(const MproxyNet& n, uint32_t psn)
{
    MproxyWire w = {n.qp->qp_num, psn, n.mr->rkey, n.lid, (uint64_t)n.buf, {}};
    memcpy(w.gid, n.gid, 16);
    return w;
}

void mproxy_net_connect(MproxyNet& n, const MproxyWire& peer, uint32_t my_psn)
{
    ibv_qp_attr at = {};
    at.qp_state = IBV_QPS_INIT;
    at.port_num = n.port;
    at.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_LOCAL_WRITE;
    MP_CHECK(ibv_modify_qp(n.qp, &at, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) == 0);

    at = {};
    at.qp_state = IBV_QPS_RTR;
    at.path_mtu = IBV_MTU_4096;
    at.dest_qp_num = peer.qpn;
    at.rq_psn = peer.psn;
    at.max_dest_rd_atomic = 1;
    at.min_rnr_timer = 12;
    at.ah_attr.dlid = peer.lid;
    at.ah_attr.port_num = n.port;
    if (n.gid_idx >= 0) {
        at.ah_attr.is_global = 1;
        at.ah_attr.grh.hop_limit = 64;
        at.ah_attr.grh.sgid_index = n.gid_idx;
        memcpy(at.ah_attr.grh.dgid.raw, peer.gid, 16);
    }
    MP_CHECK(ibv_modify_qp(n.qp, &at, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                                          IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) == 0);

    at = {};
    at.qp_state = IBV_QPS_RTS;
    at.timeout = 14;
    at.retry_cnt = 7;
    at.rnr_retry = 7;
    at.sq_psn = my_psn;
    at.max_rd_atomic = 1;
    MP_CHECK(ibv_modify_qp(n.qp, &at, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                                          IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) == 0);
}

void mproxy_net_close(MproxyNet& n)
{
    if (n.qp) ibv_destroy_qp(n.qp);
    if (n.cq) ibv_destroy_cq(n.cq);
    if (n.mr) ibv_dereg_mr(n.mr);
    if (n.pd) ibv_dealloc_pd(n.pd);
    if (n.ctx) ibv_close_device(n.ctx);
    if (n.raw) cuMemFree(n.raw);
    n = MproxyNet{};
}

/* ------------------------------- ring ------------------------------- */

namespace {

/* Host-pinned and mapped: the CPU and the GPU see the same words. */
uint64_t* pinned_alloc(size_t bytes, CUdeviceptr* dev)
{
    void* p = nullptr;
    MP_CU(cuMemHostAlloc(&p, bytes, CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE));
    memset(p, 0, bytes);
    MP_CU(cuMemHostGetDevicePointer(dev, p, 0));
    return (uint64_t*)p;
}

}  // namespace

bool mproxy_ring_create(MproxyRing& r, bool compl_gpu, bool inline_desc, uint32_t bytes)
{
    CUdeviceptr d_slots = 0, d_consumed = 0, d_completed = 0;
    r.slots = pinned_alloc(16 * kMproxyRingSlots, &d_slots);
    r.consumed = pinned_alloc(128, &d_consumed);
    r.compl_gpu = compl_gpu;
    if (!compl_gpu) {
        r.completed_host = pinned_alloc(128, &d_completed);
    } else {
        // One whole 64 KiB GPU page, pinned and mapped for CPU writes over the BAR (GDRCopy).
        MP_CU(cuMemAlloc(&r.completed_raw, 2 * kGpuPage));
        r.completed_dev = (CUdeviceptr)round_up((size_t)r.completed_raw, kGpuPage);
        MP_CU(cuMemsetD8(r.completed_dev, 0, kGpuPage));
        unsigned int sync = 1;  // GDRCopy's own tests set this so CPU writes and CUDA copies stay ordered
        MP_CU(cuPointerSetAttribute(&sync, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, r.completed_dev));
        r.gdr = gdr_open();
        if (!r.gdr) {
            fprintf(stderr, "[mproxy] gdr_open failed (is gdrdrv loaded?): --compl gpu unavailable\n");
            return false;
        }
        MP_CHECK(gdr_pin_buffer(r.gdr, (unsigned long)r.completed_dev, kGpuPage, 0, 0, &r.mh) == 0);
        MP_CHECK(gdr_map(r.gdr, r.mh, &r.gdr_map, kGpuPage) == 0);
        gdr_info_t info = {};
        MP_CHECK(gdr_get_info_v2(r.gdr, r.mh, &info) == 0);
        r.completed_bar = (uint64_t*)((char*)r.gdr_map + ((size_t)r.completed_dev - (size_t)info.va));
        d_completed = r.completed_dev;
        int maj = 0, min = 0;
        gdr_runtime_get_version(&maj, &min);
        fprintf(stderr, "[mproxy] gdrcopy %d.%d mapping_type=%d\n", maj, min, (int)info.mapping_type);
    }
    r.view.slots = (uint64_t*)d_slots;
    r.view.consumed = (uint64_t*)d_consumed;
    r.view.completed = (uint64_t*)d_completed;
    r.view.head = 0;
    r.view.consumed_cache = 0;
    r.view.bytes = bytes;
    r.view.inline_desc = inline_desc ? 1 : 0;
    r.view.compl_gpu = compl_gpu ? 1 : 0;
    return true;
}

void mproxy_ring_destroy(MproxyRing& r)
{
    if (r.gdr) {
        if (r.gdr_map) gdr_unmap(r.gdr, r.mh, r.gdr_map, kGpuPage);
        if (r.gdr_map) gdr_unpin_buffer(r.gdr, r.mh);
        gdr_close(r.gdr);
    }
    if (r.completed_raw) cuMemFree(r.completed_raw);
    if (r.completed_host) cuMemFreeHost(r.completed_host);
    if (r.consumed) cuMemFreeHost(r.consumed);
    if (r.slots) cuMemFreeHost(r.slots);
    r = MproxyRing{};
}

/* ------------------------------- clock ------------------------------- */

uint64_t mproxy_ticks()
{
#if defined(__x86_64__)
    unsigned a, d, c;
    __asm__ __volatile__("rdtscp" : "=a"(a), "=d"(d), "=c"(c)::"memory");
    return ((uint64_t)d << 32) | a;
#elif defined(__aarch64__)
    uint64_t t;
    __asm__ __volatile__("isb; mrs %0, cntvct_el0; isb" : "=r"(t)::"memory");
    return t;
#else
    timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
#endif
}

double mproxy_ticks_per_ns()
{
    static double cached = 0.0;
    if (cached > 0.0) return cached;
    timespec a, b;
    clock_gettime(CLOCK_MONOTONIC_RAW, &a);
    const uint64_t t0 = mproxy_ticks();
    const timespec nap = {0, 50 * 1000 * 1000};
    nanosleep(&nap, nullptr);
    const uint64_t t1 = mproxy_ticks();
    clock_gettime(CLOCK_MONOTONIC_RAW, &b);
    const double ns = (double)(b.tv_sec - a.tv_sec) * 1e9 + (double)(b.tv_nsec - a.tv_nsec);
    cached = (double)(t1 - t0) / ns;
    return cached;
}

/* ------------------------------- proxy thread ------------------------------- */

namespace {

void publish_completed(MproxyRing& r, uint64_t v)
{
    if (r.compl_gpu) gdr_copy_to_mapping(r.mh, r.completed_bar, &v, sizeof v);
    else __atomic_store_n(r.completed_host, v, __ATOMIC_RELEASE);
}

}  // namespace

void mproxy_worker_run(MproxyWorker* w)
{
    if (w->cpu >= 0) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(w->cpu, &cs);
        const int rc = pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
        if (rc) fprintf(stderr, "[mproxy] pinning the proxy to cpu %d failed: %s\n", w->cpu, strerror(rc));
    }
    fprintf(stderr, "[mproxy] proxy thread on cpu %d\n", sched_getcpu());

    MproxyRing& r = *w->ring;
    MproxyNet& n = *w->net;
    const bool inl = r.view.inline_desc != 0;
    uint64_t tail = 0;          // next slot to read
    bool in_flight = false;     // the GPU waits for each completion, so at most one WR is outstanding
    uint64_t flight_slot = 0;
    uint64_t inline_copy = 0;   // ibv_post_send copies an INLINE payload out of here before returning

    while (!w->stop.load(std::memory_order_relaxed)) {
        if (in_flight) {
            // Poll for the CQE, then tell the GPU: completed = slot + 1.
            ibv_wc wc;
            const int got = ibv_poll_cq(n.cq, 1, &wc);
            if (got < 0 || (got == 1 && wc.status != IBV_WC_SUCCESS)) {
                fprintf(stderr, "[mproxy] CQE error %d (%s)\n", got < 0 ? got : (int)wc.status,
                        got < 0 ? "poll failed" : ibv_wc_status_str(wc.status));
                w->error.store(1);
                return;
            }
            if (got == 0) continue;
            const uint64_t t_cqe = mproxy_ticks();
            publish_completed(r, flight_slot + 1);
            if (flight_slot < w->stage_cap) {
                w->stage[flight_slot].cqe = t_cqe;
                w->stage[flight_slot].pub = mproxy_ticks();
            }
            in_flight = false;
            continue;
        }

        // Read the next slot: w1 first with acquire, it carries the lap; then w0.
        const uint64_t* s = r.slots + 2 * (tail & (kMproxyRingSlots - 1));
        const uint64_t w1 = __atomic_load_n(s + 1, __ATOMIC_ACQUIRE);
        const uint64_t w0 = __atomic_load_n(s + 0, __ATOMIC_RELAXED);
        MproxyDesc d;
        if (!mproxy_decode(inl, tail, r.view.bytes, w0, w1, &d)) continue;  // not written yet
        const uint64_t t_seen = mproxy_ticks();

        // One RDMA WRITE per descriptor, every one signaled, as in the mini-gda core.
        ibv_sge sge = {};
        if (inl) {
            inline_copy = d.payload;
            sge.addr = (uint64_t)&inline_copy;
        } else {
            sge.addr = (uint64_t)n.buf + w->src_off + d.off;
        }
        sge.length = d.bytes;
        sge.lkey = n.mr->lkey;
        ibv_send_wr wr = {};
        wr.wr_id = tail;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE;
        wr.send_flags = IBV_SEND_SIGNALED | (inl ? IBV_SEND_INLINE : 0);
        wr.wr.rdma.remote_addr = w->rbase + d.off;
        wr.wr.rdma.rkey = w->rkey;
        ibv_send_wr* bad = nullptr;
        const int rc = ibv_post_send(n.qp, &wr, &bad);
        if (rc) {
            fprintf(stderr, "[mproxy] ibv_post_send rc=%d\n", rc);
            w->error.store(1);
            return;
        }
        if (tail < w->stage_cap) {
            w->stage[tail].seen = t_seen;
            w->stage[tail].posted = mproxy_ticks();
        }
        flight_slot = tail;
        in_flight = true;
        ++tail;
        // Free the slot for the producer; it rereads `consumed` only when the ring looks full.
        __atomic_store_n(r.consumed, tail, __ATOMIC_RELEASE);
    }
}
