/* mini-proxy core, device side: push a descriptor, wait for its completion.
 * The GPU never touches the NIC; it only stores into a host ring and polls a counter. */
#pragma once

#include "mproxy_ring.h"

__device__ __forceinline__ uint64_t mproxy_gtime_ns()
{
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)::"memory");
    return t;
}

__device__ __forceinline__ uint64_t mproxy_ld_acquire_sys(const uint64_t* p)
{
    uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

/* GDRCopy writes land through the GPU's L2, so a volatile load sees them without a PCIe read. */
__device__ __forceinline__ uint64_t mproxy_ld_volatile(const uint64_t* p)
{
    uint64_t v;
    asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

/* One 16 B store, no fence: the lap parity in both words tells the proxy the slot is whole. */
__device__ __forceinline__ void mproxy_st_v2(uint64_t* p, uint64_t a, uint64_t b)
{
    asm volatile("st.global.v2.u64 [%0], {%1, %2};" ::"l"(p), "l"(a), "l"(b) : "memory");
}

/* Writes one descriptor and returns its slot. Spins only when the ring is full; one PCIe read
 * of `consumed` per lap at most, because `cache` remembers the last value seen. */
__device__ __forceinline__ uint64_t mproxy_push(const mproxy_ring_t* r, uint64_t& head, uint64_t& cache,
                                                uint64_t off, uint64_t payload)
{
    const uint64_t slot = head++;
    while (slot - cache >= kMproxyRingSlots) cache = mproxy_ld_acquire_sys(r->consumed);
    MproxyDesc d = {r->bytes, off, payload};
    uint64_t w0, w1;
    mproxy_encode(r->inline_desc != 0, slot, d, &w0, &w1);
    mproxy_st_v2(r->slots + 2 * (slot & (kMproxyRingSlots - 1)), w0, w1);
    return slot;
}

/* Spins until the proxy reports `slot` complete (its CQE arrived). Returns -1 after 2 s. */
__device__ __forceinline__ int mproxy_wait(const mproxy_ring_t* r, uint64_t slot, uint32_t* spins)
{
    const uint64_t start = mproxy_gtime_ns();
    for (;;) {
        const uint64_t done = r->compl_gpu ? mproxy_ld_volatile(r->completed) : mproxy_ld_acquire_sys(r->completed);
        if (done > slot) return 0;
        ++*spins;
        if ((*spins & 0xfffu) == 0 && mproxy_gtime_ns() - start > 2000000000ull) return -1;
    }
}
