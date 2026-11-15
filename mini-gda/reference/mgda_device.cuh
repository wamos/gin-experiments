/* mini-gda device side: WQE construction, doorbell ring, CQ polling, kernels.
 *
 * Semantics deliberately mirror NVSHMEM's ibgda_device.cuh (single-submitter
 * subset) for comparability:
 *   - WQE segments byte-swapped to big-endian on the GPU,
 *   - dbrec store then 8-byte doorbell store of the ctrl-seg head,
 *   - the ordering around those two stores is the experiment knob.
 * The mlx5 protocol steps follow rdma-core providers/mlx5/qp.c (post path)
 * and cq.c (get_sw_cqe ownership check), cited inline.
 *
 * v3: the single MGDA_FENCE knob is split into two independent compile-time
 * knobs, one (doorbell, poll) ordering cell per binary (experiment E1):
 *
 *   MGDA_DB_ORDER   ordering of the dbrec store and the doorbell store
 *     0  plain stores, nothing                         (hazard demonstration)
 *     1  __threadfence_system() before each store      (NVSHMEM, rings in host mem)
 *     2  st.release.sys for both                       (v2 default, "f2")
 *     3  __threadfence() before each store, plain st   (NVSHMEM default build:
 *                                                       IBGDA_MEMBAR + WRITE_ONCE)
 *     4  st.release.gpu.L1::no_allocate                (NVSHMEM GPUMEM_ONLY build,
 *                                                       DeepEP)
 *     5  fence.release.gpu + st.mmio.relaxed.sys       (DOCA GPUNetIO / GDAKI)
 *     6  st.mmio.release.sys                           (CUDA >= 13.3 only)
 *     7  fence.acq_rel.gpu + plain stores              (cheapest gpu-scope fence)
 *     8  __threadfence_system() + st.mmio.relaxed.sys  (sys fence + mmio store)
 *
 *   MGDA_POLL_ORDER ordering of the CQE read
 *     0  plain volatile load                           (v2 f0/f1)
 *     1  ld.acquire.sys                                (v2 f2)
 *     2  ld.relaxed.gpu.L1::no_allocate + fence.acquire.gpu   (DOCA GPUNetIO)
 *     3  plain volatile load + fence.acq_rel.cta       (NVSHMEM: READ_ONCE +
 *                                                       IBGDA_MFENCE)
 *     4  ld.mmio.relaxed.sys                           (reference only; CQ is in
 *                                                       GPU memory)
 *
 * Legacy MGDA_FENCE=0/1/2 still builds and maps to (0,0), (1,0), (2,1).
 *
 * Sources for the attributions: NVSHMEM src/include/non_abi/device/pt-to-pt/
 * ibgda_device.cuh (IBGDA_MEMBAR, ibgda_store_release, ibgda_update_dbr,
 * ibgda_ring_db, ibgda_poll_cq / ibgda_atomic_read, IBGDA_MFENCE), DeepEP
 * csrc/kernels/ibgda_device.cuh, DOCA doca_gpunetio_dev_verbs_qp.cuh.
 *
 * On a new system, run E1 cell (2,1) first: it must reproduce the v2 f2
 * numbers before any other cell is trusted.
 */
#pragma once
#include <cstdint>
#include "mlx5_defs.h"

/* ---------------- ordering knobs ---------------- */
#if defined(MGDA_FENCE) && !defined(MGDA_DB_ORDER)
#  if MGDA_FENCE == 0
#    define MGDA_DB_ORDER 0
#    define MGDA_POLL_ORDER 0
#  elif MGDA_FENCE == 1
#    define MGDA_DB_ORDER 1
#    define MGDA_POLL_ORDER 0
#  else
#    define MGDA_DB_ORDER 2
#    define MGDA_POLL_ORDER 1
#  endif
#endif
#ifndef MGDA_DB_ORDER
#define MGDA_DB_ORDER 2
#endif
#ifndef MGDA_POLL_ORDER
#define MGDA_POLL_ORDER 1
#endif
#ifndef MGDA_FENCE            /* legacy CSV column; derived for new builds */
#define MGDA_FENCE (MGDA_DB_ORDER == 0 ? 0 : MGDA_DB_ORDER == 1 ? 1 : 2)
#endif

/* ---------------- timing ---------------- */
__device__ __forceinline__ uint64_t mgda_gtime_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

/* ---------------- byte swaps ---------------- */
__device__ __forceinline__ uint32_t mgda_bswap32(uint32_t v) {
    return __byte_perm(v, 0, 0x0123);
}
__device__ __forceinline__ uint64_t mgda_bswap64(uint64_t v) {
    uint32_t lo = (uint32_t)v, hi = (uint32_t)(v >> 32);
    return ((uint64_t)mgda_bswap32(lo) << 32) | mgda_bswap32(hi);
}
__device__ __forceinline__ uint16_t mgda_bswap16(uint16_t v) {
    return (uint16_t)((v << 8) | (v >> 8));
}
#define HtoBE16(x) mgda_bswap16(x)
#define HtoBE32(x) mgda_bswap32(x)
#define HtoBE64(x) mgda_bswap64(x)

/* ---------------- ordered stores (doorbell path) ----------------
 * One helper per (DB_ORDER, width). The dbrec is a 32-bit store into
 * GPU (or host) memory; the doorbell is a 64-bit store into the UAR (MMIO,
 * mapped with cuMemHostRegister IOMEMORY). Both go through the same helper
 * so a cell of the table means "this ordering for both stores", exactly as
 * NVSHMEM's ibgda_update_dbr / ibgda_ring_db share IBGDA_MEMBAR.       */
__device__ __forceinline__ void mgda_db_store_u32(volatile uint32_t* p, uint32_t v) {
#if   MGDA_DB_ORDER == 0
    *p = v;
#elif MGDA_DB_ORDER == 1
    __threadfence_system(); *p = v;
#elif MGDA_DB_ORDER == 2
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#elif MGDA_DB_ORDER == 3
    __threadfence(); *p = v;
#elif MGDA_DB_ORDER == 4
    asm volatile("st.release.gpu.global.L1::no_allocate.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#elif MGDA_DB_ORDER == 5
    asm volatile("fence.release.gpu;" ::: "memory");
    asm volatile("st.mmio.relaxed.sys.global.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#elif MGDA_DB_ORDER == 6
    asm volatile("st.mmio.release.sys.global.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); /* needs CUDA >= 13.3 ptxas */
#elif MGDA_DB_ORDER == 7
    asm volatile("fence.acq_rel.gpu;" ::: "memory"); *p = v;
#elif MGDA_DB_ORDER == 8
    __threadfence_system();
    asm volatile("st.mmio.relaxed.sys.global.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
#error "MGDA_DB_ORDER out of range"
#endif
}
__device__ __forceinline__ void mgda_db_store_u64(volatile uint64_t* p, uint64_t v) {
#if   MGDA_DB_ORDER == 0
    *p = v;
#elif MGDA_DB_ORDER == 1
    __threadfence_system(); *p = v;
#elif MGDA_DB_ORDER == 2
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
#elif MGDA_DB_ORDER == 3
    __threadfence(); *p = v;
#elif MGDA_DB_ORDER == 4
    asm volatile("st.release.gpu.global.L1::no_allocate.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
#elif MGDA_DB_ORDER == 5
    asm volatile("fence.release.gpu;" ::: "memory");
    asm volatile("st.mmio.relaxed.sys.global.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
#elif MGDA_DB_ORDER == 6
    asm volatile("st.mmio.release.sys.global.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
#elif MGDA_DB_ORDER == 7
    asm volatile("fence.acq_rel.gpu;" ::: "memory"); *p = v;
#elif MGDA_DB_ORDER == 8
    __threadfence_system();
    asm volatile("st.mmio.relaxed.sys.global.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
#endif
}
/* Kept for callers that want the v2 names. */
#define mgda_store_release_sys_u32 mgda_db_store_u32
#define mgda_store_release_sys_u64 mgda_db_store_u64

/* ---------------- ordered CQE read ---------------- */
__device__ __forceinline__ uint32_t mgda_cqe_load_u8(volatile uint8_t* p) {
    uint32_t v;
#if   MGDA_POLL_ORDER == 0
    v = *p;
#elif MGDA_POLL_ORDER == 1
    asm volatile("ld.acquire.sys.global.u8 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#elif MGDA_POLL_ORDER == 2
    { uint16_t h;
      asm volatile("ld.relaxed.gpu.global.L1::no_allocate.b8 %0, [%1];" : "=h"(h) : "l"(p) : "memory");
      v = h; }
    asm volatile("fence.acquire.gpu;" ::: "memory");    /* PTX 8.x spelling; fence.acq_rel.gpu on older ptxas */
#elif MGDA_POLL_ORDER == 3
    v = *p;
    asm volatile("fence.acq_rel.cta;" ::: "memory");
#elif MGDA_POLL_ORDER == 4
    { uint16_t h;
      asm volatile("ld.mmio.relaxed.sys.global.b8 %0, [%1];" : "=h"(h) : "l"(p) : "memory");
      v = h; }
#else
#error "MGDA_POLL_ORDER out of range"
#endif
    return v;
}

/* Same ordering table, 64-bit, for a *data* flag the NIC DMAs into GPU memory
 * (the --mode rtt reply flag). The CQE poll above reads one byte of a CQE;
 * this reads the 8 B payload of an inline RDMA WRITE. Both go through the
 * MGDA_POLL_ORDER cell so an rtt cell inherits the build's poll idiom.   */
__device__ __forceinline__ uint64_t mgda_flag_load_u64(volatile uint64_t* p) {
    uint64_t v;
#if   MGDA_POLL_ORDER == 0
    v = *p;
#elif MGDA_POLL_ORDER == 1
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
#elif MGDA_POLL_ORDER == 2
    asm volatile("ld.relaxed.gpu.global.L1::no_allocate.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    asm volatile("fence.acquire.gpu;" ::: "memory");
#elif MGDA_POLL_ORDER == 3
    v = *p;
    asm volatile("fence.acq_rel.cta;" ::: "memory");
#elif MGDA_POLL_ORDER == 4
    asm volatile("ld.mmio.relaxed.sys.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
#endif
    return v;
}

/* ---------------- device-visible QP state ---------------- */
/* v2: one submitter (thread) per QP, no locks, no readiness CAS -- the
 * intrinsic-floor design point. v3 adds (a) DC: the QP may be a DCI and the
 * WQE then carries an address-vector segment selecting one of `ndct` DCTs,
 * (b) a multi-submitter kernel that shares one QP between S threads with the
 * reserve / publish / doorbell-lock protocol of NVSHMEM and DeepEP (see
 * k_mgda_msgrate_multi).                                                  */
struct mgda_av_t {            /* mlx5 "half" address vector, 16 B, = NVSHMEM
                                 ibgda_half_av_seg_t; all fields big-endian  */
    uint64_t dc_key;
    uint32_t dqp_dct;         /* bit31 = ext (full 48 B AV follows), low 24 = dctn */
    uint8_t  stat_rate_sl;
    uint8_t  fl_mlid;
    uint16_t rlid;
};
struct mgda_qp_t {
    uint8_t*  sq_ring;      /* SQ WQE ring, MGDA_SQ_SLOTS * 64B          */
    uint32_t* dbrec;        /* QP doorbell record, 2 x be32              */
    uint64_t* db_reg;       /* UAR doorbell/BF register (device pointer) */
    uint8_t*  cq_ring;      /* CQ ring, MGDA_CQ_SLOTS * 64B              */
    uint32_t* cq_dbrec;     /* CQ dbrec, 2 x be32                        */
    uint32_t  qpn;
    uint32_t  lkey;         /* local data MR                             */
    uint32_t  rkey;         /* remote data MR                            */
    uint64_t  laddr;        /* local data buffer VA                      */
    uint64_t  raddr;        /* remote data buffer VA                     */
    /* Ring positions persist ACROSS kernel launches. The QP/CQ are hardware
     * objects that outlive any one kernel, so a kernel must not restart its
     * producer/consumer indices at 0: after the warmup launch the CQ already
     * holds that launch's completions, and a restarted consumer index matches
     * them instantly (spins==0) -- yielding a "latency" that is really just
     * WQE-build + doorbell cost, independent of payload size.              */
    uint32_t  sq_pi;        /* next SQ slot (WQEBB index) to post (monotonic) */
    uint32_t  cq_ci;        /* next CQE to consume    (monotonic)        */
    /* v3: DC */
    int       is_dc;        /* 0 = RC (ds=3, 1 WQEBB), 1 = DCI             */
    int       half_av;      /* 1 = 16 B AV, ds=4, 1 WQEBB; 0 = 48 B AV, ds=6, 2 WQEBB */
    int       ndct;         /* number of DCTs in av[]                      */
    mgda_av_t* av;          /* device array of ndct half-AVs               */
};

/* mlx5dv.h struct shapes, restated for device use (identical layout):
 * mlx5_wqe_ctrl_seg  { be32 opmod_idx_opcode; be32 qpn_ds; u8 signature;
 *                      u8 rsvd[2]; u8 fm_ce_se; be32 imm; }        16B
 * mlx5_wqe_raddr_seg { be64 raddr; be32 rkey; be32 rsvd; }          16B
 * mlx5_wqe_data_seg  { be32 byte_count; be32 lkey; be64 addr; }     16B  */
struct mgda_ctrl_seg  { uint32_t opmod_idx_opcode, qpn_ds; uint8_t sig, r0, r1, fm_ce_se; uint32_t imm; };
struct mgda_raddr_seg { uint64_t raddr; uint32_t rkey, rsvd; };
struct mgda_data_seg  { uint32_t byte_count, lkey; uint64_t addr; };

/* WQEBBs per WQE and ds for this QP. RC: 48 B in 1 WQEBB, ds=3.
 * DCI half AV: ctrl+av16+raddr+data = 64 B, 1 WQEBB, ds=4 (NVSHMEM
 * ibgda_write_rdma_write_wqe<true>). DCI full AV: ctrl+av48+raddr+data =
 * 96 B, 2 WQEBBs, ds=6 (NVSHMEM <false>).                                 */
__device__ __forceinline__ uint32_t mgda_nbb(const mgda_qp_t* qp) {
    return (qp->is_dc && !qp->half_av) ? 2u : 1u;
}
__device__ __forceinline__ uint32_t mgda_ds(const mgda_qp_t* qp) {
    return qp->is_dc ? (qp->half_av ? 4u : 6u) : 3u;
}

/* Write the AV segment for DCT `dct` at `p`; returns bytes written. */
__device__ __forceinline__ uint32_t
mgda_write_av(const mgda_qp_t* qp, uint8_t* p, int dct)
{
    const mgda_av_t* a = &qp->av[dct];
    uint64_t* d = (uint64_t*)p;
    /* fields are pre-swapped on the host */
    d[0] = a->dc_key;
    d[1] = *(const uint64_t*)&a->dqp_dct;
    if (qp->half_av) return 16;
    /* full mlx5_wqe_av: reserved0[4] rmac[6] tclass hop_limit grh_gid_fl rgid[16] = 32 B more.
     * LID-routed (no GRH): all zero. RoCE would need rmac/rgid here. */
    d[2] = 0; d[3] = 0; d[4] = 0; d[5] = 0;
    return 48;
}

/* ---------------- WQE construction ---------------- */
/* RDMA WRITE, pointer payload. Field packing follows rdma-core qp.c / PRM:
 *   opmod_idx_opcode = BE32( (wqe_idx & 0xffff) << 8 | opcode )
 *   qpn_ds           = BE32( qpn << 8 | ds )
 * `idx` is the WQEBB index of the first block of this WQE.                */
__device__ __forceinline__ void
mgda_write_wqe(mgda_qp_t* qp, uint32_t idx, uint32_t bytes, uint64_t loff, uint64_t roff,
               bool signaled, int dct = 0)
{
    uint8_t* slot = qp->sq_ring + (size_t)(idx & (MGDA_SQ_SLOTS - 1)) * MGDA_WQEBB;
#ifndef MGDA_SLOW_INL8
    /* RC pointer WQE as three 16 B vector stores (same bytes). */
    if (!qp->is_dc) {
        uint4* v = (uint4*)slot; uint4 c4, r4, d4;
        c4.x = HtoBE32(((idx & 0xffff) << 8) | MLX5_OPCODE_RDMA_WRITE);
        c4.y = HtoBE32((qp->qpn << 8) | 3u);
        c4.z = signaled ? ((uint32_t)MLX5_WQE_CTRL_CQ_UPDATE << 24) : 0u; c4.w = 0;
        const uint64_t ra = HtoBE64(qp->raddr + roff);
        r4.x = (uint32_t)ra; r4.y = (uint32_t)(ra >> 32); r4.z = HtoBE32(qp->rkey); r4.w = 0;
        const uint64_t la = HtoBE64(qp->laddr + loff);
        d4.x = HtoBE32(bytes); d4.y = HtoBE32(qp->lkey); d4.z = (uint32_t)la; d4.w = (uint32_t)(la >> 32);
        v[0] = c4; v[1] = r4; v[2] = d4;
        return;
    }
#endif
    mgda_ctrl_seg*  c = (mgda_ctrl_seg*)slot;
    uint32_t avlen = qp->is_dc ? mgda_write_av(qp, slot + 16, dct) : 0;
    mgda_raddr_seg* r = (mgda_raddr_seg*)(slot + 16 + avlen);
    mgda_data_seg*  d = (mgda_data_seg*)(slot + 32 + avlen);

    c->opmod_idx_opcode = HtoBE32(((idx & 0xffff) << 8) | MLX5_OPCODE_RDMA_WRITE);
    c->qpn_ds           = HtoBE32((qp->qpn << 8) | mgda_ds(qp));
    c->sig = 0; c->r0 = 0; c->r1 = 0;
    c->fm_ce_se         = signaled ? MLX5_WQE_CTRL_CQ_UPDATE : 0;
    c->imm              = 0;
    r->raddr            = HtoBE64(qp->raddr + roff);
    r->rkey             = HtoBE32(qp->rkey);
    r->rsvd             = 0;
    d->byte_count       = HtoBE32(bytes);
    d->lkey             = HtoBE32(qp->lkey);
    d->addr             = HtoBE64(qp->laddr + loff);
}

/* RDMA WRITE, inline payload <= 12B (RC) / <= 12B (DC half AV): ctrl + [av] +
 * raddr + (4B inl hdr + data). Inline seg format: be32 byte_count =
 * MLX5_INLINE_SEG | len, then raw bytes. Source: rdma-core qp.c
 * set_data_inl_seg / mlx5dv.h mlx5_wqe_inl_data_seg.                      */
__device__ __forceinline__ void
mgda_write_wqe_inl(mgda_qp_t* qp, uint32_t idx, const void* src, uint32_t bytes,
                   uint64_t roff, bool signaled, int dct = 0)
{
    uint8_t* slot = qp->sq_ring + (size_t)(idx & (MGDA_SQ_SLOTS - 1)) * MGDA_WQEBB;
#ifndef MGDA_SLOW_INL8
    /* Lean 8 B RC path -- same 48 B WQE, written as three 16 B
     * vector stores with the payload read as one 64-bit value, so nothing
     * goes through local memory. The generic path below copies the payload
     * byte-wise through a stack array, which costs ~0.3 us per WQE (STL/LDL
     * round trip) and hid the doorbell saving of batching (2x instead of
     * 3.4x). Default; -DMGDA_SLOW_INL8 restores the byte-copy path.                  */
    if (bytes == 8 && !qp->is_dc) {
        uint4* v = (uint4*)slot; uint4 c4, r4, d4;
        const uint64_t pl = *(const uint64_t*)src;
        c4.x = HtoBE32(((idx & 0xffff) << 8) | MLX5_OPCODE_RDMA_WRITE);
        c4.y = HtoBE32((qp->qpn << 8) | 3u);
        c4.z = signaled ? ((uint32_t)MLX5_WQE_CTRL_CQ_UPDATE << 24) : 0u;
        c4.w = 0;
        const uint64_t ra = HtoBE64(qp->raddr + roff);
        r4.x = (uint32_t)ra; r4.y = (uint32_t)(ra >> 32); r4.z = HtoBE32(qp->rkey); r4.w = 0;
        d4.x = HtoBE32(MLX5_INLINE_SEG | 8u); d4.y = (uint32_t)pl; d4.z = (uint32_t)(pl >> 32); d4.w = 0;
        v[0] = c4; v[1] = r4; v[2] = d4;
        return;
    }
#endif
    mgda_ctrl_seg*  c = (mgda_ctrl_seg*)slot;
    uint32_t avlen = qp->is_dc ? mgda_write_av(qp, slot + 16, dct) : 0;
    mgda_raddr_seg* r = (mgda_raddr_seg*)(slot + 16 + avlen);
    uint32_t*     inl = (uint32_t*)(slot + 32 + avlen);

    c->opmod_idx_opcode = HtoBE32(((idx & 0xffff) << 8) | MLX5_OPCODE_RDMA_WRITE);
    c->qpn_ds           = HtoBE32((qp->qpn << 8) | mgda_ds(qp));
    c->sig = 0; c->r0 = 0; c->r1 = 0;
    c->fm_ce_se         = signaled ? MLX5_WQE_CTRL_CQ_UPDATE : 0;
    c->imm              = 0;
    r->raddr            = HtoBE64(qp->raddr + roff);
    r->rkey             = HtoBE32(qp->rkey);
    r->rsvd             = 0;
    inl[0]              = HtoBE32(MLX5_INLINE_SEG | bytes);   /* bytes <= 12 */
    uint32_t w[3] = {0, 0, 0};
    const uint8_t* s = (const uint8_t*)src;
    for (uint32_t i = 0; i < bytes; ++i) ((uint8_t*)w)[i] = s[i];
    inl[1] = w[0]; inl[2] = w[1]; inl[3] = w[2];              /* raw, not swapped */
}

/* v3 E8: RDMA WRITE, inline payload up to MGDA_MAX_INLINE bytes, spanning
 * multiple WQEBBs. WQE = ctrl(16) + [av] + raddr(16) + inl hdr(4) + data,
 * padded to a 16 B multiple; ds = total/16. The producer index advances by
 * the next power of two of the WQEBB count, so on the power-of-two ring a
 * WQE never straddles the ring edge. Payload is read from local memory
 * `src` (the same buffer the pointer path names), so the SM pays the loads
 * and stores that inlining actually costs. 220 B = 4 WQEBBs (ds=16).      */
#define MGDA_MAX_INLINE 220
__device__ __forceinline__ uint32_t mgda_inl_ds(const mgda_qp_t* qp, uint32_t bytes) {
    uint32_t avlen = qp->is_dc ? (qp->half_av ? 16u : 48u) : 0u;
    return (16u + avlen + 16u + ((4u + bytes + 15u) & ~15u)) >> 4;
}
__device__ __forceinline__ uint32_t mgda_inl_adv(const mgda_qp_t* qp, uint32_t bytes) {
    uint32_t nbb = (mgda_inl_ds(qp, bytes) * 16u + MGDA_WQEBB - 1u) / MGDA_WQEBB;
    uint32_t adv = 1; while (adv < nbb) adv <<= 1;
    return adv;
}
__device__ __forceinline__ void
mgda_write_wqe_inl_big(mgda_qp_t* qp, uint32_t idx, const uint8_t* src, uint32_t bytes,
                       uint64_t roff, bool signaled, int dct = 0)
{
    uint8_t* slot = qp->sq_ring + (size_t)(idx & (MGDA_SQ_SLOTS - 1)) * MGDA_WQEBB;
#ifndef MGDA_SLOW_INL8
    /* E8: the generic path below writes the header field by field and the
     * payload in 4 B stores through byte pointers, reloading qp fields per call -- the same artefact the 8 B
     * path had (+0.4 us at 16 B over the 8 B row, independent of the source
     * being warm). RC lean path: ctrl and raddr as two 16 B vector stores,
     * then {inline header, payload words} packed into 16 B chunks; the
     * payload is read as 32-bit words from the (4-aligned) source.       */
    if (!qp->is_dc && ((bytes & 3u) == 0) && ((((uintptr_t)src) & 3u) == 0)) {
        uint4* v = (uint4*)slot; uint4 c4, r4, d4;
        const uint32_t ds = mgda_inl_ds(qp, bytes);
        c4.x = HtoBE32(((idx & 0xffff) << 8) | MLX5_OPCODE_RDMA_WRITE);
        c4.y = HtoBE32((qp->qpn << 8) | ds);
        c4.z = signaled ? ((uint32_t)MLX5_WQE_CTRL_CQ_UPDATE << 24) : 0u;
        c4.w = 0;
        const uint64_t ra = HtoBE64(qp->raddr + roff);
        r4.x = (uint32_t)ra; r4.y = (uint32_t)(ra >> 32); r4.z = HtoBE32(qp->rkey); r4.w = 0;
        v[0] = c4; v[1] = r4;
        const uint32_t* s = (const uint32_t*)src; const uint32_t n = bytes >> 2;
        d4.x = HtoBE32(MLX5_INLINE_SEG | bytes);
        d4.y = (0 < n) ? s[0] : 0u; d4.z = (1 < n) ? s[1] : 0u; d4.w = (2 < n) ? s[2] : 0u;
        v[2] = d4;
        uint32_t k = 3, ch = 3;
        for (; k < n; k += 4, ++ch) {
            d4.x = s[k]; d4.y = (k + 1 < n) ? s[k + 1] : 0u;
            d4.z = (k + 2 < n) ? s[k + 2] : 0u; d4.w = (k + 3 < n) ? s[k + 3] : 0u;
            v[ch] = d4;
        }
        /* pad the pow2 ring advance with NOP WQEs, exactly as the generic path */
        const uint32_t nbb = (ds * 16u + MGDA_WQEBB - 1u) / MGDA_WQEBB;
        const uint32_t adv = mgda_inl_adv(qp, bytes);
        for (uint32_t j = nbb; j < adv; ++j) {
            uint4* pv = (uint4*)(qp->sq_ring + (size_t)((idx + j) & (MGDA_SQ_SLOTS - 1)) * MGDA_WQEBB);
            uint4 p4; p4.x = HtoBE32((((idx + j) & 0xffff) << 8) | 0x00 /* NOP */);
            p4.y = HtoBE32((qp->qpn << 8) | 1u); p4.z = 0; p4.w = 0;
            pv[0] = p4;
        }
        return;
    }
#endif
    mgda_ctrl_seg*  c = (mgda_ctrl_seg*)slot;
    uint32_t avlen = qp->is_dc ? mgda_write_av(qp, slot + 16, dct) : 0;
    mgda_raddr_seg* r = (mgda_raddr_seg*)(slot + 16 + avlen);
    uint8_t*      inl = slot + 32 + avlen;

    c->opmod_idx_opcode = HtoBE32(((idx & 0xffff) << 8) | MLX5_OPCODE_RDMA_WRITE);
    c->qpn_ds           = HtoBE32((qp->qpn << 8) | mgda_inl_ds(qp, bytes));
    c->sig = 0; c->r0 = 0; c->r1 = 0;
    c->fm_ce_se         = signaled ? MLX5_WQE_CTRL_CQ_UPDATE : 0;
    c->imm              = 0;
    r->raddr            = HtoBE64(qp->raddr + roff);
    r->rkey             = HtoBE32(qp->rkey);
    r->rsvd             = 0;
    *(uint32_t*)inl     = HtoBE32(MLX5_INLINE_SEG | bytes);
    uint8_t* d = inl + 4;
    if (((bytes & 3u) == 0) && ((((uintptr_t)src) & 3u) == 0)) {
#ifndef MGDA_SLOW_INL8
        if ((((uintptr_t)src) & 7u) == 0 && ((bytes & 7u) == 0)) {   /* 8 B copies */
            for (uint32_t k = 0; k < bytes; k += 8) {
                uint64_t w = *(const uint64_t*)(src + k);
                ((uint32_t*)d)[k >> 2] = (uint32_t)w; ((uint32_t*)d)[(k >> 2) + 1] = (uint32_t)(w >> 32);
            }
        } else
#endif
        for (uint32_t k = 0; k < (bytes >> 2); ++k)
            ((uint32_t*)d)[k] = ((const uint32_t*)src)[k];   /* d is 4-aligned: slot+36 */
    } else {
        for (uint32_t k = 0; k < bytes; ++k) d[k] = src[k];
    }
    /* The NIC consumes WQEBBs back to back by each WQE's ds; when the pow2
     * ring advance exceeds the WQE's WQEBB count (the 3-WQEBB sizes), pad the
     * gap with NOP WQEs (ds=1, no CQE) exactly as rdma-core/DOCA do --
     * otherwise the NIC parses the stale gap block as a WQE.               */
    uint32_t ds  = mgda_inl_ds(qp, bytes);
    uint32_t nbb = (ds * 16u + MGDA_WQEBB - 1u) / MGDA_WQEBB;
    uint32_t adv = mgda_inl_adv(qp, bytes);
    for (uint32_t k = nbb; k < adv; ++k) {
        uint8_t* pslot = qp->sq_ring + (size_t)((idx + k) & (MGDA_SQ_SLOTS - 1)) * MGDA_WQEBB;
        mgda_ctrl_seg* pc = (mgda_ctrl_seg*)pslot;
        pc->opmod_idx_opcode = HtoBE32((((idx + k) & 0xffff) << 8) | 0x00 /* NOP */);
        pc->qpn_ds           = HtoBE32((qp->qpn << 8) | 1u);
        pc->sig = 0; pc->r0 = 0; pc->r1 = 0;
        pc->fm_ce_se = 0; pc->imm = 0;
    }
}

/* ---------------- doorbell ---------------- */
/* Two-step post, exactly as rdma-core qp.c and NVSHMEM ibgda_ring_db:
 *  (1) dbrec[SND] = BE32(prod & 0xffff)   -- orders WQE stores first
 *  (2) 8-byte store of ctrl-seg head {opmod_idx_opcode, qpn_ds} to the UAR.
 * The ordering of both stores is MGDA_DB_ORDER (table above).
 * `prod_idx` is the WQEBB index of the next free block; `last_idx` is the
 * WQEBB index of the last posted WQE's first block (rdma-core rings with the
 * first 8 bytes of the *last posted* WQE's ctrl seg).                      */
__device__ __forceinline__ void
mgda_ring(mgda_qp_t* qp, uint32_t prod_idx, uint32_t last_idx, uint32_t ds_arg = 0)
{
#ifdef MGDA_DBREC_PLAIN
    /* The dbrec store needs no ordering of its own; the
     * release fence in front of the doorbell store covers it with the WQE
     * stores (one fence per doorbell instead of two).                    */
    *(volatile uint32_t*)&qp->dbrec[MGDA_SND_DBR] = HtoBE32(prod_idx & 0xffff);
#else
    mgda_db_store_u32((volatile uint32_t*)&qp->dbrec[MGDA_SND_DBR],
                      HtoBE32(prod_idx & 0xffff));
#endif
    mgda_ctrl_seg head;
    head.opmod_idx_opcode = HtoBE32(((last_idx & 0xffff) << 8) | MLX5_OPCODE_RDMA_WRITE);
    head.qpn_ds           = HtoBE32((qp->qpn << 8) | (ds_arg ? ds_arg : mgda_ds(qp)));
    mgda_db_store_u64((volatile uint64_t*)qp->db_reg, *(uint64_t*)&head);
}
/* v2 signature: one-WQEBB WQEs, last_idx = prod_idx - 1. */
__device__ __forceinline__ void mgda_ring(mgda_qp_t* qp, uint32_t prod_idx)
{
    mgda_ring(qp, prod_idx, prod_idx - mgda_nbb(qp));
}

/* Spin count of the most recent CQE wait (diagnostic only). */
__device__ uint64_t g_last_spins;

/* ---------------- CQ polling ---------------- */
/* Ownership protocol from rdma-core cq.c get_sw_cqe():
 *   valid  <=>  opcode != MLX5_CQE_INVALID
 *           &&  (op_own & OWNER_MASK) == ((ci >> log_cq_size) & 1)
 * mlx5_cqe64 is 64B; op_own is its last byte (offset 63); wqe_counter is the
 * be16 at offset 60. CQ ring is memset to 0xff at init (opcode INVALID).
 * Returns:  0 ok, -1 not ready, >0 error opcode.                          */
__device__ __forceinline__ int
mgda_poll_cq_once(mgda_qp_t* qp, uint32_t ci)
{
    volatile uint8_t* cqe = qp->cq_ring + (size_t)(ci & (MGDA_CQ_SLOTS - 1)) * MGDA_CQE_SZ;
    /* NOTE: op_own must be held in a 32-bit variable. The PTX "=r" constraint is
     * a 32-bit register, so binding it to a uint8_t via *(uint32_t*)&op_own
     * writes four bytes into a one-byte object (stack corruption / UB). */
    uint32_t op_own = mgda_cqe_load_u8(cqe + 63);
    uint32_t opcode = (op_own >> 4) & 0xf;
    if (opcode == MLX5_CQE_INVALID) return -1;
    uint32_t parity = (ci >> MGDA_LOG_CQ_SIZE) & 1;
    if ((op_own & MLX5_CQE_OWNER_MASK) != parity) return -1;
    if (opcode == MLX5_CQE_REQ_ERR) return (int)opcode;
    return 0;
}

/* CQE wqe_counter (be16 at byte offset 60 of mlx5_cqe64): the SQ index the
 * completion refers to. Used only by the diagnostic path.                  */
__device__ __forceinline__ uint32_t
mgda_cqe_wqe_counter(mgda_qp_t* qp, uint32_t ci)
{
    volatile uint8_t* cqe = qp->cq_ring + (size_t)(ci & (MGDA_CQ_SLOTS - 1)) * MGDA_CQE_SZ;
    uint32_t hi = cqe[60], lo = cqe[61];
    return (hi << 8) | lo;                       /* big-endian on the wire */
}

/* As in the libraries, the CQ consumer-index doorbell record is NOT
 * written. The CQ is created with overrun-ignore (create_cq: oi=1) and is
 * never armed, so the NIC never reads the record; NVSHMEM's device path keeps its consumer index in a
 * software counter and never writes the record either (ibgda_poll_cq,
 * cq.dbrec = NULL). The store cost 0.32 us per completion on the retiring
 * thread with the ordered store idiom (stage_retire_ns, sec62
 * 20260911T074822Z). -DMGDA_CQ_DBREC_STORE restores the rdma-core habit. */
#if defined(MGDA_CQ_DBREC_STORE)
#define MGDA_CQ_RETIRE(qp, ci) mgda_db_store_u32((volatile uint32_t*)&(qp)->cq_dbrec[MGDA_CQ_SET_CI], \
                                                 HtoBE32(((ci) + 1) & 0xffffff))
#elif defined(MGDA_CQ_DBREC_PLAIN)
/* A/B control: keep telling the NIC the consumer index, but with a plain
 * (unordered, weak) store -- the record needs no ordering of its own. */
#define MGDA_CQ_RETIRE(qp, ci) do { *(volatile uint32_t*)&(qp)->cq_dbrec[MGDA_CQ_SET_CI] = \
                                        HtoBE32(((ci) + 1) & 0xffffff); } while (0)
#else
#define MGDA_CQ_RETIRE(qp, ci) do { } while (0)
#endif

/* Spin until CQE #ci is valid; retire it (MGDA_CQ_RETIRE); bounded to avoid an
 * unrecoverable hang under weak orderings. Returns 0 ok / errcode / -2 timeout. */
__device__ __forceinline__ int
mgda_wait_cqe(mgda_qp_t* qp, uint32_t ci, uint64_t spin_limit = 2000000000ull)
{
    int rc; uint64_t spins = 0;
    while ((rc = mgda_poll_cq_once(qp, ci)) == -1) {
        if (++spins > spin_limit) return -2;
    }
    g_last_spins = spins;
    MGDA_CQ_RETIRE(qp, ci);
    return rc;
}

/* ---------------- benchmark kernels ---------------- */
struct mgda_sample { uint64_t t0, t1; uint32_t wqe_ctr, spins; };

/* --- stamped validation (--stamp on; 8 B inline or 8 B pointer) ---
 * Iteration i writes a payload that identifies i into remote slot
 * i % MGDA_STAMP_SLOTS.  MGDA_STAMP_SLOTS (4096) exceeds the SQ ring
 * (1024 WQEBBs), so a stale WQE re-executed from the ring after a wrap
 * carries an *older* stamp than the one the slot is expected to hold and the
 * host-side check fires.  The v2 check (constant 0x1122334455667788 into slot
 * 0 every iteration) cannot distinguish a replay, a lost write, or a write
 * that never happened after the first one landed.                        */
#define MGDA_STAMP_SLOTS 4096u
#define MGDA_STAMP_MAGIC 0x5A5A000000000000ull
__host__ __device__ __forceinline__ uint64_t mgda_stamp_val(uint64_t i) {
    return MGDA_STAMP_MAGIC | (i & 0x0000FFFFFFFFFFFFull);
}
/* Stamped validation for the msgrate kernels. With constant
 * payloads and 64 target slots, a WQE the NIC re-executes from a stale ring
 * position is invisible (same offset, same value). With --stamp on, QP q's
 * k-th WQE writes mgda_stamp_val(k) into slot q*4096 + k % 4096, so the
 * target holds, per QP, the stamp of the LAST k that hit each slot; a replay
 * (k - 1024) or a lost write leaves an older stamp. Host sets g_mgda_stamp_rate. */
__device__ int g_mgda_stamp_rate;
__device__ __forceinline__ uint64_t mgda_rate_off(int stampk, int qidx, uint32_t k, int bytes,
                                                  uint64_t* payload) {
    if (stampk) { *payload = mgda_stamp_val(k);
                  return ((uint64_t)qidx * MGDA_STAMP_SLOTS + (k % MGDA_STAMP_SLOTS)) * (uint64_t)bytes; }
    return (uint64_t)(k & 63) * (uint64_t)bytes;
}
/* drain/tail WQEs go to a scratch slot per QP so they cannot disturb a stamp */
#define MGDA_TAIL_OFF(q) (MGDA_RTT_FLAG_OFF + 8ull * (uint64_t)(q))

/* rtt reply flag: far past the stamp region (4096 * 8 B = 32 KiB) and past
 * the msgrate slots; the data buffer is >= 1 MiB.                         */
#define MGDA_RTT_FLAG_OFF 0x80000ull

/* SM cycles / ns over the timed region. These GPUs idle at 345 MHz of 1980 MHz
 * and clock locking is not permitted here, so a single-thread latency kernel
 * could in principle report DVFS-inflated times; the ratio settles it per run
 * instead of leaving it assumed. */
__device__ uint64_t g_mgda_clk[2];
__device__ __forceinline__ void mgda_clk_begin() {
    g_mgda_clk[0] = clock64(); g_mgda_clk[1] = mgda_gtime_ns();
}
__device__ __forceinline__ void mgda_clk_end() {
    g_mgda_clk[0] = clock64() - g_mgda_clk[0];
    g_mgda_clk[1] = mgda_gtime_ns() - g_mgda_clk[1];
}

/* ---------------- stage-dependency probe ----------------
 * The stage breakdown assumes the doorbell reaches the NIC only after the
 * ordering fence has drained, and that the thread's t_db timestamp does not wait for that -- the
 * store is posted and the thread runs on, so the drain is charged to `wait`
 * rather than to `dbrec+doorbell`. MGDA_STAGE_DEP makes that falsifiable: it
 * puts a load of the send dbrec between the doorbell store and the t_db
 * timestamp, in the stage path only, so the no-stages cells of the same
 * binary stay comparable.
 *   1 = ld.acquire.gpu   (GPU-scope acquire)
 *   2 = ld.acquire.sys   (system scope: it cannot be satisfied ahead of the
 *                         preceding system-scope release, so the thread does
 *                         observe the drain)
 * Prediction if that holds: the total (t1-t0) is unchanged and the
 * time simply moves from `wait` into `dbrec+doorbell`.
 * `asm volatile` with a memory clobber is never elided, so no sink is needed.
 */
#ifndef MGDA_STAGE_DEP
#define MGDA_STAGE_DEP 0
#endif
__device__ uint32_t g_mgda_dep_sink;
__device__ __forceinline__ uint32_t mgda_stage_dep(mgda_qp_t* qp)
{
#if MGDA_STAGE_DEP == 1
    uint32_t v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                             : "=r"(v) : "l"(&qp->dbrec[MGDA_SND_DBR]) : "memory");
    return v;
#elif MGDA_STAGE_DEP == 2
    uint32_t v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                             : "=r"(v) : "l"(&qp->dbrec[MGDA_SND_DBR]) : "memory");
    return v;
#elif MGDA_STAGE_DEP == 3
    /* The strong probe. A load of the dbrec is satisfied out of L2 and never
     * waits for the SEPARATE MMIO store to the UAR to reach the NIC, so dep1
     * and dep2 bound the thread's own stall but say nothing about when the
     * doorbell arrives. A system-scope fence after the doorbell does have to
     * wait for that store to become visible system-wide, which is the closest
     * the SM can come to observing the drain. It orders more than the row's
     * own idiom does -- that is the point: the extra time it takes IS the
     * drain the row was not paying for.                                    */
    __threadfence_system(); (void)qp; return 0u;
#else
    (void)qp; return 0u;
#endif
}

/* E8: the >12 B inline builder copies the payload out of
 * the local buffer; with --stamp on the source slot rotates over 4096 slots,
 * so the timed copy started with a cold L2 line (~0.4 us at 16 B, the E8
 * "inline step"). A library put of a value the kernel just produced reads a
 * warm line; touch the source before t0 so the timer brackets the build. */
__device__ __forceinline__ void mgda_touch(const void* p, uint32_t bytes)
{
    for (uint32_t k = 0; k < bytes; k += 8) {
        uint64_t v; asm volatile("ld.global.u64 %0, [%1];" : "=l"(v) : "l"((const char*)p + k) : "memory");
    }
}

/* End-of-iteration hook of the single-op kernels, a NO-OP by
 * default. History: once the CQ consumer-index store was dropped, issue rose
 * 0.58 -> 0.70 us and the WQE-construction stage 0.22 -> 0.35 for the builds
 * whose doorbell is a strong (mmio / .sys) store. The A/B of
 * results/sec62/cq_ab_20260911T170332Z + cq_ab2_*: a system fence here does
 * nothing (B = D), an untimed ordered store to any word restores 0.58 (G),
 * i.e. the previous doorbell's strong store retires at the START of the next
 * iteration and stalls its first stores by ~0.13 us; the old ordered CQ
 * store had absorbed that stall inside its own 0.32. Libraries pay the
 * same stall on the next op, so the loop stays as it is (D): the doorbell's
 * cost is 0.38 us on issue plus 0.13 us deferred to the next op. The
 * variants below reproduce the A/B and are opt-in. */
__device__ __forceinline__ void mgda_iter_drain(mgda_qp_t* qp, uint32_t ci)
{
#if defined(MGDA_ITER_DRAIN_SYS)
    (void)qp; (void)ci;
    __threadfence_system();                       /* A/B variant B */
#elif defined(MGDA_ITER_DRAIN_REL)
    (void)qp; (void)ci;
    asm volatile("fence.release.gpu;" ::: "memory");   /* A/B variant F */
#elif defined(MGDA_ITER_TAIL_MMIO_DUMMY)
    /* A/B variant G: the ordered-store idiom of the old CQ retire, aimed at a
     * scratch word in the local buffer instead of the CQ record. */
    (void)ci;
    asm volatile("fence.release.gpu;" ::: "memory");
    asm volatile("st.mmio.relaxed.sys.global.b32 [%0], %1;" :: "l"((uintptr_t)qp->laddr + MGDA_TAIL_OFF(0)), "r"(0u) : "memory");
#elif defined(MGDA_ITER_TAIL_MMIO_CQDBREC)
    /* A/B variant I: the CQ record written with the mmio store but no fence */
    asm volatile("st.mmio.relaxed.sys.global.b32 [%0], %1;" :: "l"(&qp->cq_dbrec[MGDA_CQ_SET_CI]), "r"(HtoBE32((ci + 1) & 0xffffff)) : "memory");
#else
    (void)qp; (void)ci;   /* default (variant D): nothing */
#endif
}

/* Per-put completion latency: one thread, one QP; every WQE signaled.
 * Optional stage timestamps (Axis 4 floor cross-check). DC: destination
 * DCT = i % ndct (ndct == 1 -> fixed target; K > 1 -> destination switching). */
__global__ void k_mgda_lat(mgda_qp_t* qps, int bytes, int iters, int use_inline,
                           mgda_sample* out, uint64_t* stage_out /* 5*iters or null */,
                           int* err, int stamp /* 0 = v2 constant payload, slot 0 */)
{
    if (threadIdx.x || blockIdx.x) return;
    mgda_qp_t* qp = &qps[0];
    uint64_t payload = 0x1122334455667788ull;
    const int inl_big = use_inline && bytes > 12 && bytes <= MGDA_MAX_INLINE;
    const uint32_t nbb = inl_big ? mgda_inl_adv(qp, bytes) : mgda_nbb(qp);
    const uint32_t ds_big = inl_big ? mgda_inl_ds(qp, bytes) : 0;
    const int ndct = qp->is_dc ? qp->ndct : 1;
    uint32_t pi = qp->sq_pi, ci = qp->cq_ci;
    uint32_t dep_acc = 0;                    /* MGDA_STAGE_DEP sink; 0 otherwise */
    mgda_clk_begin();
    for (int i = 0; i < iters; ++i) {
        uint32_t idx = pi; pi += nbb;
        int dct = (ndct == 1) ? 0 : i % ndct;   /* no runtime division on RC */
        /* --stamp on: slot i % 4096, payload identifies i (inline) or the slot
         * (pointer; the local buffer is pre-filled per slot on the host).   */
        uint64_t roff = stamp ? (uint64_t)((uint32_t)i % MGDA_STAMP_SLOTS) * (uint64_t)bytes : 0ull;
        if (stamp) payload = mgda_stamp_val((uint64_t)i);
        if (inl_big) mgda_touch((const uint8_t*)(uintptr_t)qp->laddr + roff, bytes);
        uint64_t t0 = mgda_gtime_ns();
        if (use_inline && bytes <= 12) mgda_write_wqe_inl(qp, idx, &payload, bytes, roff, true, dct);
        else if (use_inline && bytes <= MGDA_MAX_INLINE)
            mgda_write_wqe_inl_big(qp, idx, (const uint8_t*)(uintptr_t)qp->laddr + roff, bytes, roff, true, dct);
        else                           mgda_write_wqe(qp, idx, bytes, roff, roff, true, dct);
        uint64_t t_wqe = stage_out ? mgda_gtime_ns() : 0;
        mgda_ring(qp, pi, idx, ds_big);
        if (stage_out) dep_acc += mgda_stage_dep(qp);   /* MGDA_STAGE_DEP only */
        uint64_t t_db = stage_out ? mgda_gtime_ns() : 0;
        uint32_t my_ci = ci++;
        int rc; uint64_t t_seen = 0;
        if (stage_out) {
            /* Completion recorded separately: the
             * same wait as mgda_wait_cqe, with a timestamp between the first
             * valid CQE observation and the CQ consumer-index update. This
             * is the GPU's observation of completion, not CQE arrival.     */
            uint64_t spins = 0;
            while ((rc = mgda_poll_cq_once(qp, my_ci)) == -1) {
                if (++spins > 2000000000ull) { rc = -2; break; }
            }
            t_seen = mgda_gtime_ns();
            g_last_spins = spins;
            MGDA_CQ_RETIRE(qp, my_ci);
        } else {
            rc = mgda_wait_cqe(qp, my_ci);
        }
        uint64_t t1 = mgda_gtime_ns();
        if (rc != 0) { qp->sq_pi = pi; qp->cq_ci = ci; *err = rc; return; }
        out[i] = { t0, t1, mgda_cqe_wqe_counter(qp, my_ci), (uint32_t)g_last_spins };
        if (stage_out) { stage_out[5*i+0]=t0; stage_out[5*i+1]=t_wqe; stage_out[5*i+2]=t_db;
                         stage_out[5*i+3]=t_seen; stage_out[5*i+4]=t1; }
        mgda_iter_drain(qp, my_ci);
    }
    mgda_clk_end();
    /* A real use of the probe load: without it ptxas eliminates the dead
     * acquire and the SASS is byte-identical to the MGDA_STAGE_DEP=0 build. */
    if (stage_out) g_mgda_dep_sink = dep_acc;
    qp->sq_pi = pi; qp->cq_ci = ci;
}

/* Issue-only cost: one thread, one QP, WQE + doorbell timed, CQE waited
 * *after* the timestamp (<= 1 in flight). The GDAKI/NVSHMEM "issue" analog. */
__global__ void k_mgda_issue(mgda_qp_t* qps, int bytes, int iters, int use_inline,
                             mgda_sample* out, int* err, int stamp)
{
    if (threadIdx.x || blockIdx.x) return;
    mgda_qp_t* qp = &qps[0];
    uint64_t payload = 0x1122334455667788ull;
    const int inl_big = use_inline && bytes > 12 && bytes <= MGDA_MAX_INLINE;
    const uint32_t nbb = inl_big ? mgda_inl_adv(qp, bytes) : mgda_nbb(qp);
    const uint32_t ds_big = inl_big ? mgda_inl_ds(qp, bytes) : 0;
    const int ndct = qp->is_dc ? qp->ndct : 1;
    uint32_t pi = qp->sq_pi, ci = qp->cq_ci;
    mgda_clk_begin();
    for (int i = 0; i < iters; ++i) {
        uint32_t idx = pi; pi += nbb;
        int dct = (ndct == 1) ? 0 : i % ndct;   /* no runtime division on RC */
        uint64_t roff = stamp ? (uint64_t)((uint32_t)i % MGDA_STAMP_SLOTS) * (uint64_t)bytes : 0ull;
        if (stamp) payload = mgda_stamp_val((uint64_t)i);
        if (inl_big) mgda_touch((const uint8_t*)(uintptr_t)qp->laddr + roff, bytes);
        uint64_t t0 = mgda_gtime_ns();
        if (use_inline && bytes <= 12) mgda_write_wqe_inl(qp, idx, &payload, bytes, roff, true, dct);
        else if (use_inline && bytes <= MGDA_MAX_INLINE)
            mgda_write_wqe_inl_big(qp, idx, (const uint8_t*)(uintptr_t)qp->laddr + roff, bytes, roff, true, dct);
        else                           mgda_write_wqe(qp, idx, bytes, roff, roff, true, dct);
        mgda_ring(qp, pi, idx, ds_big);
        uint64_t t1 = mgda_gtime_ns();
        uint32_t my_ci = ci++;
        int rc = mgda_wait_cqe(qp, my_ci);
        if (rc != 0) { qp->sq_pi = pi; qp->cq_ci = ci; *err = rc; return; }
        out[i] = { t0, t1, mgda_cqe_wqe_counter(qp, my_ci), (uint32_t)g_last_spins };
        mgda_iter_drain(qp, my_ci);
    }
    mgda_clk_end();
    qp->sq_pi = pi; qp->cq_ci = ci;
}

/* Lean 8 B inline writer (batching looked small with the generic one).
 * mgda_write_wqe_inl reloads qp fields per call (every asm "memory" clobber
 * forces it), keeps the payload in local memory (its address is taken and
 * copied byte-wise), and issues ~12 narrow stores. This variant takes the
 * QP fields in registers and writes the 48 B WQE as three 16 B vector
 * stores. Selected by -DMGDA_FAST_INL8 for --inline on --bytes 8 in
 * k_mgda_msgrate only; the WQE bytes are identical.                       */
struct mgda_qp_regs { uint8_t* sq_ring; uint32_t qpn_ds_be; uint64_t raddr; uint32_t rkey_be; };
__device__ __forceinline__ mgda_qp_regs mgda_load_qp_regs(const mgda_qp_t* qp) {
    mgda_qp_regs r;
    r.sq_ring = qp->sq_ring; r.qpn_ds_be = HtoBE32((qp->qpn << 8) | 3u);
    r.raddr = qp->raddr; r.rkey_be = HtoBE32(qp->rkey);
    return r;
}
__device__ __forceinline__ void
mgda_write_wqe_inl8_fast(const mgda_qp_regs& q, uint32_t idx, uint64_t payload,
                         uint64_t roff, bool signaled)
{
    uint4* slot = (uint4*)(q.sq_ring + (size_t)(idx & (MGDA_SQ_SLOTS - 1)) * MGDA_WQEBB);
    uint4 c, r, d;
    c.x = HtoBE32(((idx & 0xffff) << 8) | MLX5_OPCODE_RDMA_WRITE);
    c.y = q.qpn_ds_be;
    c.z = signaled ? ((uint32_t)MLX5_WQE_CTRL_CQ_UPDATE << 24) : 0u;   /* sig,r0,r1,fm_ce_se: byte 3 */
    c.w = 0;
    uint64_t ra = HtoBE64(q.raddr + roff);
    r.x = (uint32_t)ra; r.y = (uint32_t)(ra >> 32); r.z = q.rkey_be; r.w = 0;
    d.x = HtoBE32(MLX5_INLINE_SEG | 8u);
    d.y = (uint32_t)payload; d.z = (uint32_t)(payload >> 32); d.w = 0;
    slot[0] = c; slot[1] = r; slot[2] = d;
}

/* v3 E9: same protocol as k_mgda_msgrate, but every submitter is a thread of
 * ONE CTA: thread t drives qps[t], one QP per thread, no sharing. Launch
 * <<<1, nqp>>>. Isolates SM footprint (1 SM) from submitter and QP count. */
__global__ void k_mgda_msgrate_packed(mgda_qp_t* qps, int nqp, int bytes, int posts,
                                      int batch, int use_inline, uint64_t* thr_ns, int* err)
{
    /* Ladder: --ctas C launches <<<C, nqp>>>; CTA b drives
     * qps[b*nqp .. b*nqp+nqp-1], one QP per thread as before, so a fixed QP
     * count can be spread over 1..C SMs (e.g. 64 QPs over 2--64 SMs).
     * C == 1 is the original kernel.                                     */
    if (threadIdx.x >= nqp) return;
    const int gt = blockIdx.x * nqp + threadIdx.x;
    mgda_qp_t* qp = &qps[gt];
    uint64_t payload = 0xdeadbeefcafef00dull;
    const int inl_big = use_inline && bytes > 12 && bytes <= MGDA_MAX_INLINE;
    const uint32_t nbb = inl_big ? mgda_inl_adv(qp, bytes) : mgda_nbb(qp);
    const uint32_t ds_big = inl_big ? mgda_inl_ds(qp, bytes) : 0;
    const int ndct = qp->is_dc ? qp->ndct : 1;
    const uint32_t max_out = MGDA_SQ_SLOTS / nbb - 2 * MGDA_SIG_INTERVAL;
    uint32_t pi = qp->sq_pi, ci = qp->cq_ci;
    uint32_t sig_done = 0; int bleft = batch; const int stampk = g_mgda_stamp_rate;
    if (!threadIdx.x && !blockIdx.x) mgda_clk_begin();
    uint64_t a = mgda_gtime_ns();
    for (int i = 0; i < posts; ++i) {
        while ((uint32_t)i - sig_done * MGDA_SIG_INTERVAL >= max_out) {
            int rc = mgda_wait_cqe(qp, ci++);
            if (rc) { qp->sq_pi = pi; qp->cq_ci = ci; *err = rc; return; }
            ++sig_done;
        }
        bool sig = ((i + 1) % MGDA_SIG_INTERVAL == 0) || (i + 1 == posts);
        uint64_t off = mgda_rate_off(stampk, gt, (uint32_t)i, bytes, &payload);
        uint32_t idx = pi; pi += nbb;
        int dct = (ndct == 1) ? 0 : i % ndct;   /* no runtime division on RC */
        if (use_inline && bytes <= 12) mgda_write_wqe_inl(qp, idx, &payload, bytes, off, sig, dct);
        else if (use_inline && bytes <= MGDA_MAX_INLINE)
            mgda_write_wqe_inl_big(qp, idx, (const uint8_t*)(uintptr_t)(qp->laddr + off), bytes, off, sig, dct);
        else                           mgda_write_wqe(qp, idx, bytes, off, off, sig, dct);
        if ((--bleft == 0) || (i + 1 == posts)) { mgda_ring(qp, pi, idx, ds_big); bleft = batch; }
    }
    uint32_t total_sig = (posts + MGDA_SIG_INTERVAL - 1) / MGDA_SIG_INTERVAL;
    while (sig_done < total_sig) {
        int rc = mgda_wait_cqe(qp, ci++);
        if (rc) { qp->sq_pi = pi; qp->cq_ci = ci; *err = rc; return; }
        ++sig_done;
    }
    qp->sq_pi = pi; qp->cq_ci = ci;
    if (!threadIdx.x && !blockIdx.x) mgda_clk_end();
    thr_ns[gt] = mgda_gtime_ns() - a;
}

/* Message rate: one submitter thread per CTA, one QP per CTA, `posts` WQEs,
 * signaled every MGDA_SIG_INTERVAL-th, doorbell every `batch` WQEs,
 * outstanding bounded to SQ_SLOTS/nbb - 2*SIG, final drain.
 * DC: destination DCT = i % ndct.                                          */
__global__ void k_mgda_msgrate(mgda_qp_t* qps, int bytes, int posts, int batch,
                               int use_inline, uint64_t* cta_ns, int* err)
{
    if (threadIdx.x) return;
    mgda_qp_t* qp = &qps[blockIdx.x];
    uint64_t payload = 0xdeadbeefcafef00dull;
    const int inl_big = use_inline && bytes > 12 && bytes <= MGDA_MAX_INLINE;
    const uint32_t nbb = inl_big ? mgda_inl_adv(qp, bytes) : mgda_nbb(qp);
    const uint32_t ds_big = inl_big ? mgda_inl_ds(qp, bytes) : 0;
    const int ndct = qp->is_dc ? qp->ndct : 1;
    const uint32_t max_out = MGDA_SQ_SLOTS / nbb - 2 * MGDA_SIG_INTERVAL;
    uint32_t pi = qp->sq_pi, ci = qp->cq_ci;   /* resume; see mgda_qp_t note */
    uint32_t sig_done = 0; int bleft = batch;  /* signaled CQEs this launch  */
    const int stampk = g_mgda_stamp_rate;
    if (!blockIdx.x) mgda_clk_begin();
    uint64_t a = mgda_gtime_ns();
    for (int i = 0; i < posts; ++i) {
        /* Bound outstanding WQEs. Each signaled CQE retires SIG_INTERVAL WQEs. */
        while ((uint32_t)i - sig_done * MGDA_SIG_INTERVAL >= max_out) {
            int rc = mgda_wait_cqe(qp, ci++);
            if (rc) { qp->sq_pi = pi; qp->cq_ci = ci; *err = rc; return; }
            ++sig_done;
        }
        bool sig = ((i + 1) % MGDA_SIG_INTERVAL == 0) || (i + 1 == posts);
        uint64_t off = mgda_rate_off(stampk, blockIdx.x, (uint32_t)i, bytes, &payload);
        uint32_t idx = pi; pi += nbb;
        int dct = (ndct == 1) ? 0 : i % ndct;   /* no runtime division on RC */
        if (use_inline && bytes <= 12) mgda_write_wqe_inl(qp, idx, &payload, bytes, off, sig, dct);
        else if (use_inline && bytes <= MGDA_MAX_INLINE)
            mgda_write_wqe_inl_big(qp, idx, (const uint8_t*)(uintptr_t)(qp->laddr + off), bytes, off, sig, dct);
        else                           mgda_write_wqe(qp, idx, bytes, off, off, sig, dct);
        if ((--bleft == 0) || (i + 1 == posts)) { mgda_ring(qp, pi, idx, ds_big); bleft = batch; }
    }
    /* Drain: total signaled CQEs = ceil(posts / SIG_INTERVAL). */
    uint32_t total_sig = (posts + MGDA_SIG_INTERVAL - 1) / MGDA_SIG_INTERVAL;
    while (sig_done < total_sig) {
        int rc = mgda_wait_cqe(qp, ci++);
        if (rc) { qp->sq_pi = pi; qp->cq_ci = ci; *err = rc; return; }
        ++sig_done;
    }
    qp->sq_pi = pi; qp->cq_ci = ci;
    if (!blockIdx.x) mgda_clk_end();
    cta_ns[blockIdx.x] = mgda_gtime_ns() - a;
}

/* v3. Message rate with one submitter thread round-robining over
 * `nqp` QPs (RC control for the DC destination-switching cell: K RC QPs vs
 * one DCI over K DCTs). Single CTA, thread 0 only, batch 1, signaled every
 * SIG_INTERVAL-th WQE per QP. nqp <= 32 (state in local arrays).          */
__global__ void k_mgda_msgrate_rr(mgda_qp_t* qps, int nqp, int bytes, int posts,
                                  int use_inline, uint64_t* cta_ns, int* err)
{
    if (threadIdx.x || blockIdx.x) return;
    uint64_t payload = 0xdeadbeefcafef00dull;
    uint32_t pi[32], ci[32], n[32], sig_done[32];
    for (int q = 0; q < nqp; ++q) { pi[q] = qps[q].sq_pi; ci[q] = qps[q].cq_ci; n[q] = 0; sig_done[q] = 0; }
    const uint32_t max_out = MGDA_SQ_SLOTS - 2 * MGDA_SIG_INTERVAL;   /* RC only: nbb == 1 */
    const int stampk = g_mgda_stamp_rate;
    mgda_clk_begin();
    uint64_t a = mgda_gtime_ns();
    int q = -1;
    for (int i = 0; i < posts; ++i) {
        q = (q + 1 == nqp) ? 0 : q + 1;             /* no runtime division */
        mgda_qp_t* qp = &qps[q];
        while (n[q] - sig_done[q] * MGDA_SIG_INTERVAL >= max_out) {
            int rc = mgda_wait_cqe(qp, ci[q]++);
            if (rc) { *err = rc; return; }
            ++sig_done[q];
        }
        uint32_t k = n[q]++;
        bool sig = ((k + 1) % MGDA_SIG_INTERVAL == 0);
        uint64_t off = mgda_rate_off(stampk, q, k, bytes, &payload);
        uint32_t idx = pi[q]++;
        if (use_inline && bytes <= 12) mgda_write_wqe_inl(qp, idx, &payload, bytes, off, sig);
        else                           mgda_write_wqe(qp, idx, bytes, off, off, sig);
        mgda_ring(qp, pi[q], idx);
    }
    /* Drain: force one signaled WQE per QP whose last WQE was unsignaled. */
    for (int q = 0; q < nqp; ++q) {
        mgda_qp_t* qp = &qps[q];
        if (n[q] % MGDA_SIG_INTERVAL != 0) {
            uint32_t idx = pi[q]++;
            mgda_write_wqe(qp, idx, bytes, MGDA_TAIL_OFF(q), MGDA_TAIL_OFF(q), true);
            mgda_ring(qp, pi[q], idx);
            ++n[q];
        }
        uint32_t total_sig = (n[q] + MGDA_SIG_INTERVAL - 1) / MGDA_SIG_INTERVAL;
        while (sig_done[q] < total_sig) {
            int rc = mgda_wait_cqe(qp, ci[q]++);
            if (rc) { *err = rc; return; }
            ++sig_done[q];
        }
        qps[q].sq_pi = pi[q]; qps[q].cq_ci = ci[q];
    }
    mgda_clk_end();
    cta_ns[0] = mgda_gtime_ns() - a;
}

/* v3. Multi-submitter message rate: S threads per CTA share one QP
 * (one QP per CTA). Protocol = NVSHMEM ibgda_reserve_wqe_slots /
 * ibgda_submit_requests / ibgda_post_send, and DeepEP's equivalent:
 *   1. reserve:  idx = atomicAdd(&resv, 1)       (back-pressure vs retired)
 *   2. build the WQE in slot idx
 *   3. publish:  spin until ready == idx, then ready = idx + 1
 *                (earlier slots are guaranteed written before later ones are
 *                 made visible to the doorbell path)
 *   4. doorbell: take the CTA lock, prod = max(prod, ready), dbrec+DB, unlock
 * Each thread posts `posts` WQEs (CTA total = S * posts). Signaled every
 * SIG_INTERVAL-th slot; the thread that wrote slot k*SIG-1 waits for CQE k
 * and advances `retired` by SIG. This is the cell that provokes the
 * publication hazard for weak MGDA_DB_ORDER values: a doorbell that races
 * ahead of another thread's WQE stores lets the NIC read a stale WQEBB.
 *
 * Ladder E2: the doorbell is DEFERRED, NVSHMEM-style
 * (ibgda_submit_requests / NVSHMEM_IBGDA_NUM_REQUESTS_IN_BATCH). Only the
 * thread that publishes slot k with (k+1) % batch == 0, or a signaled slot,
 * takes the lock and rings -- and it rings up to the CTA's current ready
 * head, announcing every slot published so far. batch == 1 is the original
 * per-WQE lock-serialized doorbell. Slots published after the last batch
 * boundary are announced by the drain.                                    */
__global__ void k_mgda_msgrate_multi(mgda_qp_t* qps, int bytes, int posts, int batch,
                                     int use_inline, uint64_t* cta_ns, int* err)
{
    __shared__ unsigned int s_resv, s_ready, s_lock, s_prod, s_retired, s_cq_ci;
    mgda_qp_t* qp = &qps[blockIdx.x];
    const int S = blockDim.x;
    const int ndct = qp->is_dc ? qp->ndct : 1;
    /* RC / half-AV DC only: one WQEBB per WQE (nbb == 1). */
    const uint32_t base_pi = qp->sq_pi;
    const uint32_t max_out = MGDA_SQ_SLOTS - 2 * MGDA_SIG_INTERVAL;
    if (threadIdx.x == 0) {
        s_resv = 0; s_ready = 0; s_lock = 0; s_prod = 0; s_retired = 0; s_cq_ci = qp->cq_ci;
        if (!blockIdx.x) mgda_clk_begin();
    }
    __syncthreads();
    uint64_t payload = 0xdeadbeefcafef00dull;
    const int stampk = g_mgda_stamp_rate;
    uint64_t a = mgda_gtime_ns();
    for (int i = 0; i < posts; ++i) {
        /* 1. reserve (with back-pressure) */
        uint32_t k = atomicAdd(&s_resv, 1u);                 /* WQE number in this launch */
        while (k - *(volatile unsigned int*)&s_retired >= max_out) { /* spin */ }
        uint32_t idx = base_pi + k;
        bool sig = ((k + 1) % MGDA_SIG_INTERVAL == 0);
        uint64_t off = mgda_rate_off(stampk, blockIdx.x, k, bytes, &payload);
        int dct = (ndct == 1) ? 0 : k % ndct;
        /* 2. build */
        if (use_inline && bytes <= 12) mgda_write_wqe_inl(qp, idx, &payload, bytes, off, sig, dct);
        else                           mgda_write_wqe(qp, idx, bytes, off, off, sig, dct);
        /* 3. publish in order */
        while (*(volatile unsigned int*)&s_ready != k) { /* spin */ }
        __threadfence_block();
        *(volatile unsigned int*)&s_ready = k + 1;
        /* 4. doorbell under lock, never backwards; deferred to batch
         *    boundaries (and to signaled slots, so the CQE wait below can
         *    never wait on an unannounced WQE whatever `batch` is). */
        if (((k + 1) % (uint32_t)batch == 0) || sig) {
            while (atomicCAS(&s_lock, 0u, 1u) != 0u) { /* spin */ }
            uint32_t rdy = *(volatile unsigned int*)&s_ready;   /* >= k + 1 */
            uint32_t old = atomicMax(&s_prod, rdy);
            if (rdy > old) mgda_ring(qp, base_pi + rdy, base_pi + rdy - 1);
            __threadfence_block();
            atomicExch(&s_lock, 0u);
        }
        /* completion: the writer of a signaled slot retires its SIG block */
        if (sig) {
            uint32_t my_ci = atomicAdd(&s_cq_ci, 1u);
            int rc = mgda_wait_cqe(qp, my_ci);
            if (rc) { *err = rc; return; }
            atomicAdd(&s_retired, (unsigned)MGDA_SIG_INTERVAL);
        }
    }
    __syncthreads();
    /* drain the tail (last block may be unsignaled; with a deferred doorbell
     * the slots after the last batch boundary may also be unannounced) */
    if (threadIdx.x == 0) {
        uint32_t total = s_resv;
        if (total % MGDA_SIG_INTERVAL != 0) {
            uint32_t idx = base_pi + total;
            mgda_write_wqe(qp, idx, bytes, MGDA_TAIL_OFF(blockIdx.x), MGDA_TAIL_OFF(blockIdx.x), true, 0);
            mgda_ring(qp, idx + 1, idx);
            ++total;
            uint32_t my_ci = atomicAdd(&s_cq_ci, 1u);
            int rc = mgda_wait_cqe(qp, my_ci);
            if (rc) { *err = rc; return; }
        } else if (s_prod < total) {
            /* cannot happen: slot total-1 was signaled and rang to ready ==
             * total; kept as a guard so a future batch rule cannot strand
             * published-but-unannounced WQEs. */
            mgda_ring(qp, base_pi + total, base_pi + total - 1);
        }
        qp->sq_pi = base_pi + total; qp->cq_ci = s_cq_ci;
        if (!blockIdx.x) mgda_clk_end();
        cta_ns[blockIdx.x] = mgda_gtime_ns() - a;
    }
}

/* Ladder E2b: warp-coalesced shared QP -- the structure
 * NVSHMEM uses when a whole warp issues puts on one QP (ibgda_rma_nbi with
 * can_coalesce_warp): lane 0 reserves 32 slots for the warp, every lane
 * builds its own WQE in lockstep, lane 0 publishes the 32 as ONE group (one
 * ready-head hop per warp instead of per thread) and rings when the group
 * crosses a `batch` boundary (batch % 32 == 0). Completions are retired
 * lazily as NVSHMEM does: no lane waits for a CQE inside the loop; a warp
 * that hits the outstanding bound polls the CQ (signaled every
 * SIG_INTERVAL-th slot) and retires, and thread 0 drains at the end.
 * k_mgda_msgrate_multi's thread-granular hand-off is flat at one thread's
 * batched rate (~2 M msg/s per QP) for any thread count because the lanes
 * diverge at the publish spin and then execute their builds one at a time;
 * this kernel keeps the warp converged.                                   */
__global__ void k_mgda_msgrate_warp(mgda_qp_t* qps, int bytes, int posts, int batch,
                                    int use_inline, uint64_t* cta_ns, int* err)
{
    __shared__ unsigned int s_resv, s_ready, s_lock, s_prod, s_retired, s_cq_ci, s_cqlock;
    mgda_qp_t* qp = &qps[blockIdx.x];
    const int lane = threadIdx.x & 31;
    const int ndct = qp->is_dc ? qp->ndct : 1;
    const uint32_t base_pi = qp->sq_pi;                /* RC / half-AV DC: nbb == 1 */
    const uint32_t max_out = MGDA_SQ_SLOTS - 2 * MGDA_SIG_INTERVAL;
    if (threadIdx.x == 0) {
        s_resv = 0; s_ready = 0; s_lock = 0; s_prod = 0; s_retired = 0;
        s_cq_ci = qp->cq_ci; s_cqlock = 0;
        if (!blockIdx.x) mgda_clk_begin();
    }
    __syncthreads();
    uint64_t payload = 0xdeadbeefcafef00dull;
    const int stampk = g_mgda_stamp_rate;
    uint64_t a = mgda_gtime_ns();
    for (int i = 0; i < posts; ++i) {
        uint32_t base = 0;
        if (lane == 0) {
            /* 1. reserve 32 slots for the warp; back-pressure with lazy retirement */
            base = atomicAdd(&s_resv, 32u);
            while (base + 32u - *(volatile unsigned int*)&s_retired > max_out) {
                if (atomicCAS(&s_cqlock, 0u, 1u) == 0u) {
                    uint32_t ci = s_cq_ci;
                    int rc = mgda_poll_cq_once(qp, ci);
                    if (rc == 0) {
                        MGDA_CQ_RETIRE(qp, ci);
                        s_cq_ci = ci + 1;
                        atomicAdd(&s_retired, (unsigned)MGDA_SIG_INTERVAL);
                    } else if (rc != -1) { *err = rc; }
                    __threadfence_block();
                    atomicExch(&s_cqlock, 0u);
                }
            }
        }
        base = __shfl_sync(0xffffffffu, base, 0);
        uint32_t k = base + (uint32_t)lane;
        uint32_t idx = base_pi + k;
        bool sig = ((k + 1) % MGDA_SIG_INTERVAL == 0);
        uint64_t off = mgda_rate_off(stampk, blockIdx.x, k, bytes, &payload);
        int dct = (ndct == 1) ? 0 : k % ndct;
        /* 2. build, all lanes in lockstep */
        if (use_inline && bytes <= 12) mgda_write_wqe_inl(qp, idx, &payload, bytes, off, sig, dct);
        else                           mgda_write_wqe(qp, idx, bytes, off, off, sig, dct);
        __threadfence_block();
        __syncwarp();
        /* 3. publish the group in order; 4. doorbell at batch boundaries */
        if (lane == 0) {
            while (*(volatile unsigned int*)&s_ready != base) { /* spin */ }
            __threadfence_block();
            *(volatile unsigned int*)&s_ready = base + 32u;
            if (((base + 32u) % (uint32_t)batch) == 0u) {
                while (atomicCAS(&s_lock, 0u, 1u) != 0u) { /* spin */ }
                uint32_t rdy = *(volatile unsigned int*)&s_ready;   /* >= base + 32 */
                uint32_t old = atomicMax(&s_prod, rdy);
                if (rdy > old) mgda_ring(qp, base_pi + rdy, base_pi + rdy - 1);
                __threadfence_block();
                atomicExch(&s_lock, 0u);
            }
        }
        __syncwarp();
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t total = s_resv;                       /* multiple of 32 */
        uint32_t nsig = total / MGDA_SIG_INTERVAL;     /* signaled slots so far */
        if (total % MGDA_SIG_INTERVAL != 0) {          /* tail: one more signaled WQE */
            uint32_t idx = base_pi + total;
            mgda_write_wqe(qp, idx, bytes, MGDA_TAIL_OFF(blockIdx.x), MGDA_TAIL_OFF(blockIdx.x), true, 0);
            ++total; ++nsig;
        }
        if (s_prod < total) mgda_ring(qp, base_pi + total, base_pi + total - 1);
        while (s_cq_ci - qp->cq_ci < nsig) {
            int rc = mgda_wait_cqe(qp, s_cq_ci);
            if (rc) { *err = rc; return; }
            ++s_cq_ci;
        }
        qp->sq_pi = base_pi + total; qp->cq_ci = s_cq_ci;
        if (!blockIdx.x) mgda_clk_end();
        cta_ns[blockIdx.x] = mgda_gtime_ns() - a;
    }
}

/* ---------------- round trip (--mode rtt) ----------------
 * Ping-pong on an 8 B flag in GPU memory, initiator-timed, responder replying
 * from the GPU -- the mechanism-level analog of gin_bench --mode rtt and
 * ibgda_bench --mode rtt, so the four stacks' round trips are comparable.
 *
 * Both ranks run a kernel. Iteration i uses the monotonically increasing flag
 * value i+1, so no reset is needed between warmup and the timed region and a
 * lost or reordered reply shows up as a final flag value != warmup+iters.
 * The wait uses the build's MGDA_POLL_ORDER idiom (mgda_flag_load_u64), the
 * post uses its MGDA_DB_ORDER idiom, so an rtt cell is the same cell of the
 * ordering table as its lat cell.
 *
 * The CQE of the outgoing write is drained *after* t1: the round trip is
 * "until the peer's reply is visible", not "until my own send completed".
 * --resp-delay-ns N holds the responder N ns before it replies; p50 must move
 * by +N (falsification gate G3).                                          */
#define MGDA_RTT_SPIN_LIMIT 4000000000ull

__global__ void k_mgda_rtt_init(mgda_qp_t* qps, int total, int warmup,
                                mgda_sample* out, uint64_t* final_flag, int* err)
{
    if (threadIdx.x || blockIdx.x) return;
    mgda_qp_t* qp = &qps[0];
    volatile uint64_t* flag = (volatile uint64_t*)((uintptr_t)qp->laddr + MGDA_RTT_FLAG_OFF);
    uint32_t pi = qp->sq_pi, ci = qp->cq_ci;
    const uint32_t nbb = mgda_nbb(qp);
    mgda_clk_begin();
    for (int i = 0; i < total; ++i) {
        uint64_t v = (uint64_t)i + 1;
        uint32_t idx = pi; pi += nbb;
        uint64_t t0 = mgda_gtime_ns();
        mgda_write_wqe_inl(qp, idx, &v, 8, MGDA_RTT_FLAG_OFF, true, 0);
        mgda_ring(qp, pi, idx);
        uint64_t spins = 0;
        while (mgda_flag_load_u64(flag) < v) {
            if (++spins > MGDA_RTT_SPIN_LIMIT) {
                *err = -3; *final_flag = *flag;
                qp->sq_pi = pi; qp->cq_ci = ci; return;
            }
        }
        uint64_t t1 = mgda_gtime_ns();
        uint32_t my_ci = ci++;                    /* own send CQE, untimed   */
        int rc = mgda_wait_cqe(qp, my_ci);
        if (rc != 0) { qp->sq_pi = pi; qp->cq_ci = ci; *err = rc; return; }
        if (i >= warmup)
            out[i - warmup] = { t0, t1, mgda_cqe_wqe_counter(qp, my_ci), (uint32_t)spins };
        mgda_iter_drain(qp, my_ci);
    }
    mgda_clk_end();
    *final_flag = *flag;
    qp->sq_pi = pi; qp->cq_ci = ci;
}

__global__ void k_mgda_rtt_resp(mgda_qp_t* qps, int total, uint64_t delay_ns,
                                uint64_t* final_flag, int* err)
{
    if (threadIdx.x || blockIdx.x) return;
    mgda_qp_t* qp = &qps[0];
    volatile uint64_t* flag = (volatile uint64_t*)((uintptr_t)qp->laddr + MGDA_RTT_FLAG_OFF);
    uint32_t pi = qp->sq_pi, ci = qp->cq_ci;
    const uint32_t nbb = mgda_nbb(qp);
    for (int i = 0; i < total; ++i) {
        uint64_t v = (uint64_t)i + 1;
        uint64_t spins = 0;
        while (mgda_flag_load_u64(flag) < v) {
            if (++spins > MGDA_RTT_SPIN_LIMIT) {
                *err = -3; *final_flag = *flag;
                qp->sq_pi = pi; qp->cq_ci = ci; return;
            }
        }
        if (delay_ns) {
            uint64_t d0 = mgda_gtime_ns();
            while (mgda_gtime_ns() - d0 < delay_ns) { }
        }
        uint32_t idx = pi; pi += nbb;
        mgda_write_wqe_inl(qp, idx, &v, 8, MGDA_RTT_FLAG_OFF, true, 0);
        mgda_ring(qp, pi, idx);
        uint32_t my_ci = ci++;
        int rc = mgda_wait_cqe(qp, my_ci);
        if (rc != 0) { qp->sq_pi = pi; qp->cq_ci = ci; *err = rc; return; }
        mgda_iter_drain(qp, my_ci);
    }
    *final_flag = *flag;
    qp->sq_pi = pi; qp->cq_ci = ci;
}
