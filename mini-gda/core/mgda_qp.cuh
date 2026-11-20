/* mini-gda core, device side: one RC QP driven by a GPU thread, slimmed from
 * reference/mgda_device.cuh and fixed at the paper's floor ordering (o5p2d). */
#pragma once

#include <cstdint>

#include "mlx5_defs.h"

/* ---------------- helpers ---------------- */
__device__ __forceinline__ uint64_t mgda_gtime_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

__device__ __forceinline__ uint32_t mgda_be32(uint32_t v) { return __byte_perm(v, 0, 0x0123); }
__device__ __forceinline__ uint64_t mgda_be64(uint64_t v) {
    return ((uint64_t)mgda_be32((uint32_t)v) << 32) | mgda_be32((uint32_t)(v >> 32));
}

/* ---------------- QP state the kernel sees ---------------- */
// Filled by the host (mgda_main.cpp); sq_pi and cq_ci persist across launches.
struct mgda_qp_t {
    uint8_t*  sq_ring;      /* MGDA_SQ_SLOTS x 64 B WQE basic blocks, GPU memory */
    uint32_t* dbrec;        /* QP doorbell record, 2 x be32, GPU memory          */
    uint64_t* db_reg;       /* UAR doorbell register, mapped into the GPU        */
    uint8_t*  cq_ring;      /* MGDA_CQ_SLOTS x 64 B CQEs, GPU memory             */
    uint32_t  qpn;
    uint32_t  lkey, rkey;   /* local and remote data MR keys                     */
    uint64_t  laddr, raddr; /* local and remote data buffer VAs                  */
    uint32_t  sq_pi;        /* next WQE basic block to post                      */
    uint32_t  cq_ci;        /* next CQE to consume                               */
};

/* ---------------- WQE construction: RDMA WRITE ----------------
 * RC WRITE = ctrl seg (16 B) + raddr seg (16 B) + data or inline seg (16 B),
 * one 64 B basic block, ds = 3. Written as three 16 B vector stores.       */
__device__ __forceinline__ uint4 mgda_ctrl_seg(const mgda_qp_t* qp, uint32_t idx, bool signaled) {
    uint4 c;
    c.x = mgda_be32(((idx & 0xffff) << 8) | MLX5_OPCODE_RDMA_WRITE);  /* opmod_idx_opcode */
    c.y = mgda_be32((qp->qpn << 8) | 3u);                              /* qpn_ds           */
    c.z = signaled ? ((uint32_t)MLX5_WQE_CTRL_CQ_UPDATE << 24) : 0u;  /* fm_ce_se: CQE    */
    c.w = 0;
    return c;
}

__device__ __forceinline__ uint4 mgda_raddr_seg(const mgda_qp_t* qp, uint64_t roff) {
    const uint64_t ra = mgda_be64(qp->raddr + roff);
    return make_uint4((uint32_t)ra, (uint32_t)(ra >> 32), mgda_be32(qp->rkey), 0u);
}

__device__ __forceinline__ uint8_t* mgda_slot(const mgda_qp_t* qp, uint32_t idx) {
    return qp->sq_ring + (size_t)(idx & (MGDA_SQ_SLOTS - 1)) * MGDA_WQEBB;
}

/* Payload named by pointer: the NIC reads `bytes` at laddr + loff. */
__device__ __forceinline__ void
mgda_write_wqe(mgda_qp_t* qp, uint32_t idx, uint32_t bytes, uint64_t loff, uint64_t roff,
               bool signaled)
{
    uint4* v = (uint4*)mgda_slot(qp, idx);
    const uint64_t la = mgda_be64(qp->laddr + loff);
    const uint4 d = make_uint4(mgda_be32(bytes), mgda_be32(qp->lkey),
                               (uint32_t)la, (uint32_t)(la >> 32));
    v[0] = mgda_ctrl_seg(qp, idx, signaled);
    v[1] = mgda_raddr_seg(qp, roff);
    v[2] = d;
}

/* Payload carried in the WQE (up to 8 B here): inline seg = be32(INLINE | len) + raw bytes. */
__device__ __forceinline__ void
mgda_write_wqe_inl(mgda_qp_t* qp, uint32_t idx, uint64_t payload, uint32_t bytes,
                   uint64_t roff, bool signaled)
{
    uint4* v = (uint4*)mgda_slot(qp, idx);
    const uint4 d = make_uint4(mgda_be32(MLX5_INLINE_SEG | bytes),
                               (uint32_t)payload, (uint32_t)(payload >> 32), 0u);
    v[0] = mgda_ctrl_seg(qp, idx, signaled);
    v[1] = mgda_raddr_seg(qp, roff);
    v[2] = d;
}

/* ---------------- doorbell ----------------
 * 1. doorbell record = new producer index (plain store; the fence below orders it).
 * 2. 8-byte doorbell = first 8 B of the last WQE's ctrl seg, into the UAR.   */
__device__ __forceinline__ void mgda_ring(mgda_qp_t* qp, uint32_t prod_idx)
{
    const uint32_t last_idx = prod_idx - 1;
    *(volatile uint32_t*)&qp->dbrec[MGDA_SND_DBR] = mgda_be32(prod_idx & 0xffff);
    const uint64_t head =
        (uint64_t)mgda_be32(((last_idx & 0xffff) << 8) | MLX5_OPCODE_RDMA_WRITE) |
        ((uint64_t)mgda_be32((qp->qpn << 8) | 3u) << 32);
    asm volatile("fence.release.gpu;" ::: "memory");
    asm volatile("st.mmio.relaxed.sys.global.b64 [%0], %1;" :: "l"(qp->db_reg), "l"(head) : "memory");
}

/* ---------------- completion ----------------
 * CQE #ci is valid when its opcode is not INVALID and its owner bit equals
 * the ring-pass parity (rdma-core cq.c get_sw_cqe). Returns 0, -1 (not yet), or the error opcode. */
__device__ __forceinline__ int mgda_poll_cq_once(const mgda_qp_t* qp, uint32_t ci)
{
    const uint8_t* cqe = qp->cq_ring + (size_t)(ci & (MGDA_CQ_SLOTS - 1)) * MGDA_CQE_SZ;
    uint16_t h;
    asm volatile("ld.relaxed.gpu.global.L1::no_allocate.b8 %0, [%1];"
                 : "=h"(h) : "l"(cqe + 63) : "memory");
    asm volatile("fence.acquire.gpu;" ::: "memory");
    const uint32_t op_own = h;
    const uint32_t opcode = (op_own >> 4) & 0xf;
    if (opcode == MLX5_CQE_INVALID) return -1;
    if ((op_own & MLX5_CQE_OWNER_MASK) != ((ci >> MGDA_LOG_CQ_SIZE) & 1)) return -1;
    return opcode == MLX5_CQE_REQ_ERR ? (int)opcode : 0;
}

/* SQ index the CQE completes (be16 wqe_counter at byte 60). */
__device__ __forceinline__ uint32_t mgda_cqe_wqe_counter(const mgda_qp_t* qp, uint32_t ci)
{
    const volatile uint8_t* cqe = qp->cq_ring + (size_t)(ci & (MGDA_CQ_SLOTS - 1)) * MGDA_CQE_SZ;
    return ((uint32_t)cqe[60] << 8) | cqe[61];
}

/* Spin until CQE #ci is valid. The CQ is never armed, so its consumer record is never written.
 * Returns 0, the error opcode, or -2 on timeout; *spins gets the poll count. */
__device__ __forceinline__ int
mgda_wait_cqe(const mgda_qp_t* qp, uint32_t ci, uint32_t* spins,
              uint64_t spin_limit = 2000000000ull)
{
    int rc;
    uint64_t n = 0;
    while ((rc = mgda_poll_cq_once(qp, ci)) == -1) {
        if (++n > spin_limit) { rc = -2; break; }
    }
    *spins = (uint32_t)n;
    return rc;
}
