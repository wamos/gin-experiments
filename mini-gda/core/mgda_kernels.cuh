/* mini-gda core kernels: one thread, one QP, every WQE signaled.
 * Timing points match reference k_mgda_lat / k_mgda_issue. */
#pragma once

#include "mgda_qp.cuh"

struct mgda_sample {
    uint64_t t0, t1;
    uint32_t wqe_ctr, spins;
};

__device__ __forceinline__ void
mgda_post(mgda_qp_t* qp, uint32_t idx, int bytes, bool use_inline, uint64_t payload)
{
    if (use_inline) mgda_write_wqe_inl(qp, idx, payload, (uint32_t)bytes, 0, true);
    else            mgda_write_wqe(qp, idx, (uint32_t)bytes, 0, 0, true);
}

/* put + completion: t0 before the WQE is written, t1 once its CQE is seen. kStages also records
 * t_wqe, t_db and t_seen into stage_out (5 per iteration), as reference --stages does. */
template <bool kStages>
__global__ void k_mgda_lat(mgda_qp_t* qp, int bytes, int iters, int use_inline,
                           uint64_t payload, mgda_sample* out, uint64_t* stage_out, int* err)
{
    // One thread owns the QP: it is the only submitter, so no locks or atomics are needed.
    if (threadIdx.x || blockIdx.x) return;
    // Resume the ring positions from the last launch; the QP and CQ outlive any one kernel.
    uint32_t pi = qp->sq_pi, ci = qp->cq_ci;
    for (int i = 0; i < iters; ++i) {
        const uint32_t idx = pi++;  // this WQE's slot in the send ring; pi is now the next free slot
        const uint64_t t0 = mgda_gtime_ns();
        // Build the 64 B RDMA WRITE WQE in the GPU-memory send ring (ctrl + raddr + inline payload).
        mgda_post(qp, idx, bytes, use_inline, payload);
        const uint64_t t_wqe = kStages ? mgda_gtime_ns() : 0;
        // Doorbell record = pi, release fence, then the 8 B MMIO doorbell: the NIC may now fetch the WQE.
        mgda_ring(qp, pi);
        const uint64_t t_db = kStages ? mgda_gtime_ns() : 0;
        uint32_t spins = 0;
        // Spin on CQE #ci: the NIC writes it into GPU memory after the remote side has ACKed the write.
        const int rc = mgda_wait_cqe(qp, ci, &spins);
        const uint64_t t_seen = kStages ? mgda_gtime_ns() : 0;
        const uint64_t t1 = mgda_gtime_ns();
        if (rc != 0) { *err = rc; break; }  // CQE error opcode or spin timeout: stop and report
        // One sample per put: timestamps, the WQE index the CQE reports, and the poll count.
        out[i] = { t0, t1, mgda_cqe_wqe_counter(qp, ci), spins };
        if (kStages) {
            uint64_t* s = stage_out + 5 * (size_t)i;
            s[0] = t0; s[1] = t_wqe; s[2] = t_db; s[3] = t_seen; s[4] = t1;
        }
        ++ci;  // consume the CQE; the CQ is never armed, so its consumer record is never written
    }
    // Save the ring positions so the next launch (warmup, then the timed run) continues from here.
    qp->sq_pi = pi; qp->cq_ci = ci;
}

/* issue only: t1 right after the doorbell; the CQE is waited for outside the timed span. */
__global__ void k_mgda_issue(mgda_qp_t* qp, int bytes, int iters, int use_inline,
                             uint64_t payload, mgda_sample* out, int* err)
{
    if (threadIdx.x || blockIdx.x) return;
    uint32_t pi = qp->sq_pi, ci = qp->cq_ci;
    for (int i = 0; i < iters; ++i) {
        const uint32_t idx = pi++;
        const uint64_t t0 = mgda_gtime_ns();
        mgda_post(qp, idx, bytes, use_inline, payload);
        mgda_ring(qp, pi);
        const uint64_t t1 = mgda_gtime_ns();
        uint32_t spins = 0;
        const int rc = mgda_wait_cqe(qp, ci, &spins);
        if (rc != 0) { *err = rc; break; }
        out[i] = { t0, t1, mgda_cqe_wqe_counter(qp, ci), spins };
        ++ci;
    }
    qp->sq_pi = pi; qp->cq_ci = ci;
}
