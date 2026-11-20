/* mini-proxy core kernels: one thread, one ring, every put waits for its CQE.
 * Timing points match reference k_mp_lat (putc and issue modes). */
#pragma once

#include "mproxy_push.cuh"

struct mproxy_sample {
    uint64_t t0, t1;
    uint32_t spins, pad;
};

/* put + completion: t0 before the descriptor store, t1 once the proxy has published the CQE.
 * kStages also records t_push (after the store) into stage_out, 3 words per iteration. */
template <bool kStages>
__global__ void k_mproxy_lat(mproxy_ring_t* r, int iters, uint64_t payload, mproxy_sample* out,
                             uint64_t* stage_out, int* err)
{
    // One thread owns the ring: it is the only producer, so the head needs no atomics.
    if (threadIdx.x || blockIdx.x) return;
    // Resume the ring position from the last launch (warmup, then the timed run).
    uint64_t head = r->head, cache = r->consumed_cache;
    for (int i = 0; i < iters; ++i) {
        const uint64_t t0 = mproxy_gtime_ns();
        // Every put writes offset 0 of the peer's buffer; the proxy builds and posts the WQE.
        const uint64_t slot = mproxy_push(r, head, cache, 0, payload);
        const uint64_t t_push = kStages ? mproxy_gtime_ns() : 0;
        uint32_t spins = 0;
        // Wait for the proxy to see the CQE (remote ACK received) and publish completed = slot + 1.
        const int rc = mproxy_wait(r, slot, &spins);
        const uint64_t t1 = mproxy_gtime_ns();
        if (rc != 0) { *err = rc; break; }
        out[i] = {t0, t1, spins, 0};
        if (kStages) {
            uint64_t* s = stage_out + 3 * (size_t)i;
            s[0] = t0; s[1] = t_push; s[2] = t1;
        }
    }
    r->head = head;
    r->consumed_cache = cache;
}

/* issue only: t1 right after the descriptor store; the completion is waited for outside the timed span. */
__global__ void k_mproxy_issue(mproxy_ring_t* r, int iters, uint64_t payload, mproxy_sample* out, int* err)
{
    if (threadIdx.x || blockIdx.x) return;
    uint64_t head = r->head, cache = r->consumed_cache;
    for (int i = 0; i < iters; ++i) {
        const uint64_t t0 = mproxy_gtime_ns();
        const uint64_t slot = mproxy_push(r, head, cache, 0, payload);
        const uint64_t t1 = mproxy_gtime_ns();
        uint32_t spins = 0;
        const int rc = mproxy_wait(r, slot, &spins);
        if (rc != 0) { *err = rc; break; }
        out[i] = {t0, t1, spins, 0};
    }
    r->head = head;
    r->consumed_cache = cache;
}
