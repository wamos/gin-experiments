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

/* put + completion: t0 before the WQE is written, t1 once its CQE is seen. */
__global__ void k_mgda_lat(mgda_qp_t* qp, int bytes, int iters, int use_inline,
                           uint64_t payload, mgda_sample* out, int* err)
{
    if (threadIdx.x || blockIdx.x) return;
    uint32_t pi = qp->sq_pi, ci = qp->cq_ci;
    for (int i = 0; i < iters; ++i) {
        const uint32_t idx = pi++;
        const uint64_t t0 = mgda_gtime_ns();
        mgda_post(qp, idx, bytes, use_inline, payload);
        mgda_ring(qp, pi);
        uint32_t spins = 0;
        const int rc = mgda_wait_cqe(qp, ci, &spins);
        const uint64_t t1 = mgda_gtime_ns();
        if (rc != 0) { *err = rc; break; }
        out[i] = { t0, t1, mgda_cqe_wqe_counter(qp, ci), spins };
        ++ci;
    }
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
