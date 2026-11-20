/* mini-proxy device side: descriptor push, completion poll, benchmark kernels.
 *
 * The mechanism-level proxy: the GPU never touches the NIC. A device thread
 * writes a 16 B descriptor into a host-pinned ring with one 16 B store; a
 * host thread reads it, builds a verbs RDMA WRITE and posts it. Completion
 * comes back as a per-ring monotonic counter that the GPU polls. That is the
 * shape of every proxy we compare against:
 *   NVSHMEM IBRC   (32 B requests, one ring, one thread),
 *   NCCL GIN proxy (64/128 B descriptors, one ring per (context, peer)),
 *   UCCL-EP        (16 B descriptors, 4 threads x 8 FIFOs, WR chaining),
 *   MSCCL++        (16 B triggers, one FIFO + thread per ProxyService).
 * Knobs: rings R, host threads T, WR chain B (host side).
 * SEC43 harness (§1-§7 as in mproxy_host.cpp): k_mp_bgload has the
 * background-ready handshake (`started`), the windowed live_posts counter and
 * __nanosleep pacing; k_mp_ack (below) is the GPU->CPU handoff probe.
 *
 * ---------------------------------------------------------------- FLOOR ---
 * As first written, every push paid, per descriptor: an atomicAdd on a GPU-memory head; an `ld.acquire.sys` of
 * `consumed` in host-pinned memory (a PCIe read round trip, ~1 us); and an
 * `st.release.sys.v2.u64` (system-scope fence + store, ~1.1 us). k_mp_rtt
 * added a `__threadfence_system()` to publish the 8 B source word. The
 * completion poll was an `ld.acquire.sys` of a host-pinned word, i.e. a PCIe
 * read per poll. None of that is inherent to a proxy: NVSHMEM's IBRC channel
 * writes self-validating words with no fence and caches its counters; NCCL's
 * proxy writes flags into GPU memory through GDRCopy. The knobs below turn
 * each cost off one at a time, so the floor is measured, not inferred. The
 * shipped behaviour is opts == {0,0,0,0,0} and stays reproducible.
 *
 * Descriptor, pointer form (16 B, one v2.u64 store) -- unchanged:
 *   w0 = bytes (32) | off_lo (32)       w1 = off_hi (16) | flags (16) | seq (32)
 * `off` is the destination offset in the peer's buffer; the local source is
 * src_off + off (symmetric layout: dst region at 0, src region at src_off,
 * as in gin_bench). The host turns it into sge = {lbase+src_off+off, bytes},
 * rdma = {rbase+off, rkey}.
 *
 * Descriptor, inline form (opts.inline_desc, bytes <= 8):
 *   w0 = payload (63)                   w1 = off (40) | flags (8) | seq (15)
 * The payload travels in the descriptor and the host posts IBV_SEND_INLINE
 * from its own copy, so there is no local source buffer and the kernels drop
 * the `__threadfence_system()` that published one. `bytes` is a run-wide
 * constant in this form (the host takes it from --bytes), which is what a
 * real 8 B put channel does.
 *
 * Validity. `seq` = lap + 1: the host waits for seq == expected lap + 1
 * before reading the other fields (UCCL/MSCCL++ do the same with a 16 B
 * store). With opts.push_plain the store loses its release and the top bit of
 * *both* words carries the lap parity instead; the host accepts a slot only
 * when both parities match. That is the NVSHMEM channel scheme, and it is
 * what makes a plain 16 B store safe against a torn PCIe write.
 * flags bit0 = SIGNAL (host completes this descriptor with a signaled WR and
 * publishes completed[ring] = slot+1 when its CQE arrives).
 */
#pragma once
#include <cstdint>

#ifndef MPROXY_RING_SLOTS
#define MPROXY_RING_SLOTS 1024           /* per ring, power of two */
#endif
#define MPROXY_FLAG_SIGNAL 1u

#define MP_MASK63 0x7fffffffffffffffull
/* stamp carried by the inline path: identifies the iteration on the target */
#define MP_STAMP(i) (0x5A5A5A5A00000000ull | (uint64_t)(uint32_t)(i))

/* Runtime knobs; all zero == the original (shipped) behaviour. */
struct mp_opts_t {
    int push_plain;      /* 1: st.global.v2 + lap parity, no release fence   */
    int inline_desc;     /* 1: payload in the descriptor, host sends INLINE  */
    int consumed_cache;  /* 1: cache `consumed`, re-read only when near full */
    int single_prod;     /* 1: thread-local slot counter, no atomicAdd       */
    int compl_gpu;       /* 1: `completed` is GPU memory (host: GDRCopy)     */
};

struct mproxy_ring_t {
    uint64_t* slots;      /* mapped host or coherent managed: RING_SLOTS x 16 B     */
    uint64_t* completed;  /* host-written, GPU-polled: host-pinned, or GPU mem
                             written through GDRCopy when opts.compl_gpu      */
    uint64_t* consumed;   /* mapped host/coherent managed: host read up to here     */
    uint64_t* head;       /* GPU memory: next slot to reserve (atomicAdd)      */
};

__device__ __forceinline__ uint64_t mp_gtime_ns() {
    uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t;
}
__device__ __forceinline__ uint64_t mp_ld_acquire_sys(const uint64_t* p) {
    uint64_t v; asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v;
}
/* GPU-memory completion flag written by the host over the GDRCopy BAR
 * mapping. Inbound PCIe writes land through the GPU's L2, so a volatile load
 * is what NCCL polls such a flag with -- no system-scope acquire, no PCIe
 * read. G6 checks observed flag/stamp behavior; passing it is not a proof
 * of ordering for every mapping/platform. Managed coherent completion
 * experiments use ld.acquire.sys below and do not reuse the GDRCopy path. */
__device__ __forceinline__ uint64_t mp_ld_volatile(const uint64_t* p) {
    uint64_t v; asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void mp_st_release_sys_v2(uint64_t* p, uint64_t a, uint64_t b) {
    asm volatile("st.release.sys.global.v2.u64 [%0], {%1, %2};" :: "l"(p), "l"(a), "l"(b) : "memory");
}
__device__ __forceinline__ void mp_st_plain_v2(uint64_t* p, uint64_t a, uint64_t b) {
    asm volatile("st.global.v2.u64 [%0], {%1, %2};" :: "l"(p), "l"(a), "l"(b) : "memory");
}

/* Push one descriptor; returns the global slot number (monotonic). Spins while
 * the ring is full (host has not consumed slot - RING_SLOTS yet).
 * `ctr` is the caller's thread-local slot counter (opts.single_prod) and
 * `cache` its cached `consumed` (opts.consumed_cache); both are ignored when
 * the corresponding knob is off, so a caller that has neither may pass a
 * pointer to any scratch pair. */
__device__ __forceinline__ uint64_t
mp_push_ex2(mproxy_ring_t* r, mp_opts_t o, uint32_t bytes, uint64_t off, uint32_t flags,
            uint64_t payload, uint64_t* ctr, uint64_t* cache, uint32_t* nspin)
{
    uint64_t slot;
    if (o.single_prod) slot = (*ctr)++;
    else               slot = atomicAdd((unsigned long long*)r->head, 1ull);

    /* regseam: *nspin counts the `consumed` reads this push
     * needed (queue-space wait); the shipped mp_push_ex passes a dummy. */
    if (o.consumed_cache) {
        /* One PCIe read per RING_SLOTS descriptors instead of one per push. */
        while (slot - *cache >= MPROXY_RING_SLOTS) { *cache = mp_ld_acquire_sys(r->consumed); ++*nspin; }
    } else {
        while (slot - mp_ld_acquire_sys(r->consumed) >= MPROXY_RING_SLOTS) { ++*nspin; /* full */ }
    }

    const uint64_t lap = slot / MPROXY_RING_SLOTS;
    uint64_t w0, w1;
    if (o.inline_desc) {
        w0 = payload & MP_MASK63;
        w1 = (off & 0xffffffffffull) | ((uint64_t)(flags & 0xffu) << 40)
           | (((lap + 1) & 0x7fffull) << 48);
    } else {
        w0 = ((uint64_t)bytes) | ((off & 0xffffffffull) << 32);
        w1 = ((off >> 32) & 0xffffull) | ((uint64_t)(flags & 0xffffu) << 16)
           | (((lap + 1) & 0x7fffffffull) << 32);
    }
    uint64_t* dst = r->slots + 2 * (slot & (MPROXY_RING_SLOTS - 1));
    if (o.push_plain) {
        /* lap 0 carries parity 1, so the zero-filled ring is rejected. */
        const uint64_t par = ((lap + 1) & 1ull) << 63;
        mp_st_plain_v2(dst, w0 | par, w1 | par);
    } else {
        mp_st_release_sys_v2(dst, w0, w1);
    }
    return slot;
}
__device__ __forceinline__ uint64_t
mp_push_ex(mproxy_ring_t* r, mp_opts_t o, uint32_t bytes, uint64_t off, uint32_t flags,
           uint64_t payload, uint64_t* ctr, uint64_t* cache)
{
    uint32_t dummy = 0;
    return mp_push_ex2(r, o, bytes, off, flags, payload, ctr, cache, &dummy);
}
/* v1 signature: shipped behaviour, pointer descriptor, atomic head, PCIe
 * read of `consumed` per push, release store. */
__device__ __forceinline__ uint64_t
mp_push(mproxy_ring_t* r, uint32_t bytes, uint64_t off, uint32_t flags)
{
    mp_opts_t o = {0, 0, 0, 0, 0};
    uint64_t scratch[2] = {0, 0};
    return mp_push_ex(r, o, bytes, off, flags, 0ull, &scratch[0], &scratch[1]);
}

/* Wait until the host reports completion of `slot` (in-order per ring). */
__device__ __forceinline__ void mp_wait_completed_ex(mproxy_ring_t* r, mp_opts_t o, uint64_t slot)
{
    if (o.compl_gpu) { while (mp_ld_volatile(r->completed)     < slot + 1) { } }
    else             { while (mp_ld_acquire_sys(r->completed)  < slot + 1) { } }
}
__device__ __forceinline__ void mp_wait_completed(mproxy_ring_t* r, uint64_t slot)
{
    while (mp_ld_acquire_sys(r->completed) < slot + 1) { }
}

__device__ uint64_t g_mp_clk[2];
__device__ __forceinline__ void mp_clk_begin() { g_mp_clk[0] = clock64(); g_mp_clk[1] = mp_gtime_ns(); }
__device__ __forceinline__ void mp_clk_end()   { g_mp_clk[0] = clock64() - g_mp_clk[0]; g_mp_clk[1] = mp_gtime_ns() - g_mp_clk[1]; }

/* Busy-wait `ns` on the globaltimer -- the responder hold that makes the rtt
 * gate (G3) falsifiable: a real round trip moves by exactly this much. */
__device__ __forceinline__ void mp_delay_ns(uint64_t ns)
{
    if (!ns) return;
    const uint64_t t0 = mp_gtime_ns();
    while (mp_gtime_ns() - t0 < ns) { }
}

/* issue: descriptor push timed, completion waited after the timestamp (<= 1
 * in flight). putc: push + completion. One thread, ring 0.
 * With opts.inline_desc the payload is MP_STAMP(i), so the target's dst word
 * identifies the last iteration that reached it.                          */
__global__ void k_mp_lat(mproxy_ring_t* rings, mp_opts_t o, int bytes, int iters,
                         int with_completion, uint64_t* out)
{
    if (threadIdx.x || blockIdx.x) return;
    mproxy_ring_t* r = &rings[0];
    uint64_t ctr = 0, cache = 0;
    if (o.single_prod) ctr = *r->head;              /* resume across launches */
    mp_clk_begin();
    for (int i = 0; i < iters; ++i) {
        uint64_t t0 = mp_gtime_ns();
        uint64_t s = mp_push_ex(r, o, bytes, 0, MPROXY_FLAG_SIGNAL, MP_STAMP(i), &ctr, &cache);
        if (with_completion) mp_wait_completed_ex(r, o, s);
        uint64_t t1 = mp_gtime_ns();
        if (!with_completion) mp_wait_completed_ex(r, o, s);
        if (out) out[i] = t1 - t0;
    }
    mp_clk_end();
    if (o.single_prod) *r->head = ctr;
}

/* rtt: initiator writes value i to the peer's flag word (off = flag_off) and
 * spins on its own flag word (GPU memory, written by the peer's NIC) until it
 * reads i; the responder mirrors. Both sides use ring `ring`.
 * Pointer form: the source word must be published to the NIC before the push,
 * which costs a `__threadfence_system()` per iteration. Inline form: the
 * value travels in the descriptor, so there is no source word and no fence --
 * that difference is one of the FLOOR knobs.                              */
__global__ void k_mp_rtt(mproxy_ring_t* rings, mp_opts_t o, int ring, volatile uint64_t* my_flag,
                         uint64_t* my_flag_src, uint64_t flag_off, int iters,
                         int initiator, uint64_t resp_delay_ns, uint64_t* out)
{
    if (threadIdx.x || blockIdx.x) return;
    mproxy_ring_t* r = &rings[ring];
    uint64_t ctr = 0, cache = 0;
    if (o.single_prod) ctr = *r->head;
    if (initiator) mp_clk_begin();
    for (uint64_t i = 1; i <= (uint64_t)iters; ++i) {
        uint64_t t0 = mp_gtime_ns();
        if (initiator) {
            if (!o.inline_desc) { *my_flag_src = i; __threadfence_system(); }
            mp_push_ex(r, o, 8, flag_off, 0, i, &ctr, &cache);
            while (*my_flag != i) { }
        } else {
            while (*my_flag != i) { }
            mp_delay_ns(resp_delay_ns);
            if (!o.inline_desc) { *my_flag_src = i; __threadfence_system(); }
            mp_push_ex(r, o, 8, flag_off, 0, i, &ctr, &cache);
        }
        if (initiator && out) out[i - 1] = mp_gtime_ns() - t0;
    }
    if (initiator) mp_clk_end();
    if (o.single_prod) *r->head = ctr;
}

/* msgrate: every thread pushes `iters` descriptors to ring (gtid % nrings)
 * from its own slot, then one signaled descriptor and waits for it.
 * The head stays atomic here: rings are shared by many threads.           */
__global__ void k_mp_msgrate(mproxy_ring_t* rings, mp_opts_t o, int nrings, int bytes,
                             int iters, size_t stride)
{
    int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    mproxy_ring_t* r = &rings[gtid % nrings];
    uint64_t off = (uint64_t)gtid * stride;
    uint64_t ctr = 0, cache = 0;
    o.single_prod = 0;
    if (!gtid) mp_clk_begin();
    for (int i = 0; i < iters; ++i) mp_push_ex(r, o, bytes, off, 0, MP_STAMP(i), &ctr, &cache);
    uint64_t s = mp_push_ex(r, o, bytes, off, MPROXY_FLAG_SIGNAL, MP_STAMP(iters), &ctr, &cache);
    mp_wait_completed_ex(r, o, s);
    if (!gtid) mp_clk_end();
}

/* latload background: 64 pushes + one signaled + wait per round until *stop;
 * CTA b uses ring (b % nrings_bg) (rings [0, nrings_bg) are the load rings).
 * SEC43 §1/§2/§4:
 *   started    host-mapped u32: thread 0 of each CTA adds 1 after ITS first
 *              completed batch (the host waits for == bg_ctas before the probe)
 *   live_posts host-mapped u64: every thread adds 64 after every completed
 *              batch (the host differences it around the probe window)
 *   pace_ns    __nanosleep(pace_ns) after every put, before the next (0 = off)
 * Both adds are system-scope, fire-and-forget reductions (atomicAdd_system,
 * result unused -> red.global.add.sys),
 * so they cost one posted PCIe write per 64 puts per thread.
 * `posts` (GPU memory, added once at exit) is the whole-run count behind the
 * unchanged bg_mmps column.                                                */
__global__ void k_mp_bgload(mproxy_ring_t* rings, mp_opts_t o, int nrings_bg, int bytes,
                            size_t stride, volatile int* stop, unsigned long long* posts,
                            unsigned int* started, unsigned long long* live_posts,
                            unsigned int pace_ns)
{
    int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    mproxy_ring_t* r = &rings[blockIdx.x % nrings_bg];
    uint64_t off = (uint64_t)gtid * stride;
    uint64_t ctr = 0, cache = 0;
    unsigned long long n = 0;
    o.single_prod = 0;
    while (!*stop) {
        for (int k = 0; k < 63; ++k) {
            mp_push_ex(r, o, bytes, off, 0, MP_STAMP(k), &ctr, &cache);
            if (pace_ns) __nanosleep(pace_ns);
        }
        uint64_t s = mp_push_ex(r, o, bytes, off, MPROXY_FLAG_SIGNAL, MP_STAMP(63), &ctr, &cache);
        n += 64;
        mp_wait_completed_ex(r, o, s);
        atomicAdd_system(live_posts, 64ull);
        if (n == 64 && threadIdx.x == 0) atomicAdd_system(started, 1u);
        if (pace_ns) __nanosleep(pace_ns);
    }
    atomicAdd(posts, n);
}

/* ack (handoff acknowledgment): ctas x cta_threads
 * producer threads all push into ring 0; each thread times, per iteration,
 * one push and the wait until it observes the worker's acknowledgment of
 * that descriptor, i.e. the same completion counter putc polls:
 *   rings[0].completed  -- host-pinned mapped memory polled with
 *                          ld.acquire.sys (--compl host, a PCIe read per
 *                          poll), or GPU memory the host writes through the
 *                          GDRCopy BAR mapping, polled with ld.volatile
 *                          (--compl gpu). Nothing else is polled.
 * With --worker fifo-only the host publishes completed = tail as soon as it
 * has consumed the descriptor (no WR is posted), so the sample is enqueue ->
 * GPU-observed CPU consumption. With the normal worker it is put+completion
 * (CQE of a signaled RDMA WRITE), the same event as --mode putc.
 * Each descriptor carries FLAG_SIGNAL, so the normal worker's chain is 1 (as
 * in putc). off = gtid * stride: every producer writes its own 8 B target
 * slot, which the target-side VALIDATE checks per slot.
 * The head is shared: the host forces o.single_prod = 0 whenever more than
 * one producer thread runs (slot reservation must be atomic on a shared
 * ring). out[gtid * iters + i] = t1 - t0.                                 */
__global__ void k_mp_ack(mproxy_ring_t* rings, mp_opts_t o, int bytes, int iters,
                         size_t stride, uint64_t* out)
{
    int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    mproxy_ring_t* r = &rings[0];
    uint64_t off = (uint64_t)gtid * stride;
    uint64_t ctr = 0, cache = 0;
    if (o.single_prod) ctr = *r->head;              /* one producer only (host-checked) */
    if (!gtid) mp_clk_begin();
    for (int i = 0; i < iters; ++i) {
        uint64_t t0 = mp_gtime_ns();
        uint64_t s = mp_push_ex(r, o, bytes, off, MPROXY_FLAG_SIGNAL, MP_STAMP(i), &ctr, &cache);
        mp_wait_completed_ex(r, o, s);
        uint64_t t1 = mp_gtime_ns();
        if (out) out[(size_t)gtid * iters + i] = t1 - t0;
    }
    if (!gtid) mp_clk_end();
    if (o.single_prod) *r->head = ctr;
}
