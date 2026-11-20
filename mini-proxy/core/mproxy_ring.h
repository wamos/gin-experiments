/* mini-proxy core ring layout, shared by the GPU producer and the host proxy thread.
 * One GPU thread writes 16 B descriptors; one proxy thread turns each into an RDMA WRITE. */
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define MPROXY_HD __host__ __device__ __forceinline__
#else
#define MPROXY_HD inline
#endif

constexpr uint64_t kMproxyRingSlots = 1024;  // per ring, power of two
constexpr uint64_t kMproxyMask63 = 0x7fffffffffffffffull;

/* What the GPU asks for: write `bytes` at `off` in the peer's buffer.
 * Pointer form reads the source at the same `off` in the local source region. */
struct MproxyDesc {
    uint32_t bytes;
    uint64_t off;
    uint64_t payload;  // inline form only
};

/* GPU view of one ring. The struct lives in GPU memory; head and consumed_cache persist across launches. */
struct mproxy_ring_t {
    uint64_t* slots;      // host-pinned, mapped into the GPU: kMproxyRingSlots x 16 B
    uint64_t* consumed;   // host-pinned: the proxy has read every slot below this
    uint64_t* completed;  // GPU memory written through GDRCopy, or host-pinned
    uint64_t head;        // next slot to write (one producer, so no atomics)
    uint64_t consumed_cache;
    uint32_t bytes;       // run-wide put size
    int inline_desc;      // 1: payload rides in the descriptor
    int compl_gpu;        // 1: `completed` is GPU memory
};

/* Same encodings as the reference (mproxy_device.cuh), always with lap parity in bit 63 of both words,
 * so a torn 16 B PCIe write is rejected. Pointer form needs off < 2^31 (w0 bit 63 is off bit 31). */
MPROXY_HD void mproxy_encode(bool inline_desc, uint64_t slot, const MproxyDesc& d, uint64_t* w0, uint64_t* w1)
{
    const uint64_t lap = slot / kMproxyRingSlots;
    const uint64_t par = ((lap + 1) & 1ull) << 63;
    if (inline_desc) {
        *w0 = (d.payload & kMproxyMask63) | par;
        *w1 = (d.off & 0xffffffffffull) | (((lap + 1) & 0x7fffull) << 48) | par;
    } else {
        *w0 = (uint64_t)d.bytes | ((d.off & 0xffffffffull) << 32) | par;
        *w1 = ((d.off >> 32) & 0xffffull) | (((lap + 1) & 0x7fffffffull) << 32) | par;
    }
}

/* Returns false until the GPU has written `slot` for its current lap. */
MPROXY_HD bool mproxy_decode(bool inline_desc, uint64_t slot, uint32_t run_bytes, uint64_t w0, uint64_t w1,
                             MproxyDesc* d)
{
    const uint64_t lap = slot / kMproxyRingSlots;
    const uint64_t par = (lap + 1) & 1ull;
    if ((w0 >> 63) != par || (w1 >> 63) != par) return false;
    w0 &= kMproxyMask63;
    w1 &= kMproxyMask63;
    if (inline_desc) {
        if (((w1 >> 48) & 0x7fffull) != ((lap + 1) & 0x7fffull)) return false;
        d->payload = w0;
        d->off = w1 & 0xffffffffffull;
        d->bytes = run_bytes;
    } else {
        if (((w1 >> 32) & 0x7fffffffull) != ((lap + 1) & 0x7fffffffull)) return false;
        d->bytes = (uint32_t)w0;
        d->off = (w0 >> 32) | ((w1 & 0xffffull) << 32);
        d->payload = 0;
    }
    return true;
}
