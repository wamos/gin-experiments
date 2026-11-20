/* mini-gda core, host side: open an mlx5 device with DEVX and build one RC QP
 * whose SQ, CQ and doorbell records live in GPU memory. */
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include <cuda.h>

#include "mlx5_defs.h"

/* Per-process device state: DEVX context, PD, UAR and the data buffer. */
struct MgdaDev {
    struct ibv_context* ibctx = nullptr;
    struct ibv_pd* pd = nullptr;
    uint32_t pdn = 0;
    uint32_t eqn = 0;
    uint16_t lid = 0;
    int port = 1;
    struct mlx5dv_devx_uar* uar = nullptr;
    CUdeviceptr uar_dev = 0;       /* doorbell register, as a GPU pointer */
    CUdeviceptr data = 0, data_raw = 0;
    size_t data_sz = 0;
    struct ibv_mr* mr = nullptr;   /* data buffer, registered through dma-buf */
};

/* One RC QP and its CQ, all rings in GPU memory. */
struct MgdaQp {
    struct mlx5dv_devx_obj* qp_obj = nullptr;
    struct mlx5dv_devx_obj* cq_obj = nullptr;
    struct mlx5dv_devx_umem *sq_umem = nullptr, *cq_umem = nullptr, *db_umem = nullptr;
    CUdeviceptr sq_buf = 0, cq_buf = 0, db_buf = 0;   /* db_buf: QP dbrec at +0, CQ dbrec at +64 */
    CUdeviceptr sq_raw = 0, cq_raw = 0, db_raw = 0;
    uint32_t qpn = 0, cqn = 0;
};

/* What each side sends the other to connect. */
struct MgdaWire {
    uint32_t qpn, psn, rkey;
    uint16_t lid;
    uint64_t raddr;
};

/* Step 1: open `dev_name` with DEVX, allocate PD and UAR, map the UAR into the GPU. */
void mgda_open(MgdaDev& d, const std::string& dev_name, int port, bool uar_bf);

/* Step 1b: allocate and register the data buffer (GPU memory, dma-buf MR), filled with `fill32`. */
void mgda_alloc_data(MgdaDev& d, size_t bytes, uint32_t fill32);

/* Step 2: create the CQ and the RC QP (zero-size RQ) on GPU-memory umems. */
void mgda_create_qp(MgdaDev& d, MgdaQp& q);

/* Step 3: RST->INIT, then INIT->RTR and RTR->RTS against `peer` (IB LID routing only). */
void mgda_qp_to_init(MgdaDev& d, MgdaQp& q);
void mgda_qp_to_rts(MgdaDev& d, MgdaQp& q, const MgdaWire& peer, uint32_t my_psn);

void mgda_destroy(MgdaDev& d, MgdaQp& q);
