/* mini-gda: minimal PRM/DEVX definitions.
 *
 * Design rule: never re-type PRM mailbox layouts by hand. The bit-exact
 * struct mlx5_ifc_*_bits layouts are vendored from the NVSHMEM source tree
 * (src/modules/transport/common/mlx5_ifc.h) -- the very same definitions
 * NVSHMEM's IBGDA transport uses -- via `make vendor`. Fallback: rdma-core
 * providers/mlx5/mlx5_ifc.h. This header only adds:
 *   - the DEVX_SET/DEVX_GET accessor macro layer (guarded: the vendored
 *     header may already define them),
 *   - datapath constants not exported by <infiniband/mlx5dv.h>,
 *   - fallback defines for mlx5dv.h enums that vary across rdma-core versions.
 *
 * Datapath structs (WQE segments, CQE) come from <infiniband/mlx5dv.h>:
 *   struct mlx5_wqe_ctrl_seg / mlx5_wqe_raddr_seg / mlx5_wqe_data_seg,
 *   struct mlx5_cqe64, MLX5_OPCODE_*, MLX5_WQE_CTRL_*, MLX5_CQE_*.
 */
#pragma once

#include <stdint.h>
#include <stddef.h>
#include <endian.h>
#include <infiniband/verbs.h>
#include <infiniband/mlx5dv.h>

/* Two vendored headers are needed, both from the NVSHMEM source tree:
 *   mlx5_ifc.h  -- create_qp_in, qpc, ads, rst2init/init2rtr/rtr2rts, cmd opcodes
 *   mlx5_prm.h  -- cqc, create_cq_in  (NVSHMEM's IBGDA includes this one for its
 *                  own CQ creation; the trimmed mlx5_ifc.h carries neither)
 * They are disjoint -- no struct is defined by both.                       */
#include "vendor/mlx5_ifc.h"
#include "vendor/mlx5_prm.h"

/* ------------------------------------------------------------------ */
/* DEVX accessor macros.
 * mlx5_ifc.h structs describe layouts in BITS: every field is a u8 array
 * whose length is the field's bit width, so offsetof()/sizeof() on these
 * (never-instantiated) structs yield bit offsets / bit sizes. Mailbox
 * dwords are big-endian on the wire; DEVX_SET does the htobe32 swap.
 * Adapted from rdma-core providers/mlx5/mlx5dv.h (DEVX_SET family, dual
 * GPL-2.0/BSD-MIT); NVSHMEM's transport uses the same macros. Only used
 * when neither mlx5dv.h nor the vendored header defines DEVX_SET.       */
#ifndef DEVX_SET

#define __devx_nullp(typ) ((struct mlx5_ifc_##typ##_bits *)0)
#define __devx_st_sz_bits(typ) sizeof(struct mlx5_ifc_##typ##_bits)
#define DEVX_ST_SZ_BYTES(typ) (__devx_st_sz_bits(typ) / 8)
#define DEVX_ST_SZ_DW(typ)    (__devx_st_sz_bits(typ) / 32)

#define __devx_bit_sz(typ, fld)  sizeof(__devx_nullp(typ)->fld)
#define __devx_bit_off(typ, fld) offsetof(struct mlx5_ifc_##typ##_bits, fld)
#define __devx_dw_off(typ, fld)  (__devx_bit_off(typ, fld) / 32)
#define __devx_dw_bit_off(typ, fld) \
    (32 - __devx_bit_sz(typ, fld) - (__devx_bit_off(typ, fld) & 0x1f))
#define __devx_mask(typ, fld) \
    ((uint32_t)((1ull << __devx_bit_sz(typ, fld)) - 1))
#define __devx_dw_mask(typ, fld) \
    (__devx_mask(typ, fld) << __devx_dw_bit_off(typ, fld))

#define DEVX_SET(typ, p, fld, v)                                              \
    do {                                                                      \
        uint32_t *_p = (uint32_t *)(p) + __devx_dw_off(typ, fld);             \
        uint32_t _dw = be32toh(*_p);                                          \
        _dw &= ~__devx_dw_mask(typ, fld);                                     \
        _dw |= (((uint32_t)(v) & __devx_mask(typ, fld))                       \
                << __devx_dw_bit_off(typ, fld));                              \
        *_p = htobe32(_dw);                                                   \
    } while (0)

#define DEVX_GET(typ, p, fld)                                                 \
    ((be32toh(*((uint32_t *)(p) + __devx_dw_off(typ, fld)))                   \
      >> __devx_dw_bit_off(typ, fld)) & __devx_mask(typ, fld))

/* 64-bit PRM fields are 64-bit aligned. */
#define DEVX_SET64(typ, p, fld, v)                                            \
    do {                                                                      \
        *((uint64_t *)((uint8_t *)(p) + __devx_bit_off(typ, fld) / 8)) =      \
            htobe64((uint64_t)(v));                                           \
    } while (0)

#define DEVX_ADDR_OF(typ, p, fld)                                             \
    ((void *)((uint8_t *)(p) + __devx_bit_off(typ, fld) / 8))

#endif /* DEVX_SET */

/* ------------------------------------------------------------------ */
/* PRM command opcodes (mlx5_ifc.h enum mlx5_cmd_op). Guarded: the vendored
 * header normally provides MLX5_CMD_OP_*.                               */
#ifndef MLX5_CMD_OP_CREATE_QP
#define MLX5_CMD_OP_CREATE_QP    0x500  /* mlx5_ifc.h */
#endif
#ifndef MLX5_CMD_OP_RST2INIT_QP
#define MLX5_CMD_OP_RST2INIT_QP  0x502  /* mlx5_ifc.h */
#endif
#ifndef MLX5_CMD_OP_INIT2RTR_QP
#define MLX5_CMD_OP_INIT2RTR_QP  0x503  /* mlx5_ifc.h */
#endif
#ifndef MLX5_CMD_OP_RTR2RTS_QP
#define MLX5_CMD_OP_RTR2RTS_QP   0x504  /* mlx5_ifc.h */
#endif
#ifndef MLX5_CMD_OP_CREATE_CQ
#define MLX5_CMD_OP_CREATE_CQ    0x400  /* mlx5_ifc.h */
#endif

/* qpc field values (mlx5_ifc.h enums). */
#ifndef MLX5_QPC_ST_RC
#define MLX5_QPC_ST_RC               0x0   /* transport service: RC */
#endif
#ifndef MLX5_QPC_PM_STATE_MIGRATED
#define MLX5_QPC_PM_STATE_MIGRATED   0x3   /* path-migration state */
#endif
/* qpc.rq_type: 0=REGULAR 1=SRQ 2=CRQ 3=ZERO_SIZE_RQ.
 * We use ZERO_SIZE_RQ (send-only QP, RDMA WRITE traffic): value 3, as
 * MLX5_ZERO_LEN_RQ in the Linux kernel's mlx5 headers.                */
#ifndef MLX5_QPC_RQ_TYPE_ZERO_SIZE_RQ
#define MLX5_QPC_RQ_TYPE_ZERO_SIZE_RQ 0x3
#endif
#define MGDA_QPC_MTU_4096            0x5   /* IB MTU encoding: 4096 */
/* qpc.atomic_mode: NVSHMEM ibgda.cpp IBGDA_MLX5_QPC_ATOMIC_MODE_UP_TO_64BIT. */
#define MGDA_QPC_ATOMIC_MODE_UP_TO_64BIT 0x3

/* Doorbell record layout: 2 x be32; [0]=receive counter, [1]=send counter.
 * Source: rdma-core providers/mlx5/mlx5.h  enum { MLX5_RCV_DBR=0, MLX5_SND_DBR=1 }
 * and qp.c post-send: qp->db[MLX5_SND_DBR] = htobe32(qp->sq.cur_post & 0xffff). */
#define MGDA_RCV_DBR 0
#define MGDA_SND_DBR 1

/* CQ doorbell record: [0]=set_ci, [1]=arm. rdma-core cq.c:
 * cq->dbrec[MLX5_CQ_SET_CI] = htobe32(cq->cons_index & 0xffffff).           */
#define MGDA_CQ_SET_CI 0

/* WQE control-segment flag fallbacks (normally in mlx5dv.h).               */
#ifndef MLX5_WQE_CTRL_CQ_UPDATE
#define MLX5_WQE_CTRL_CQ_UPDATE 0x8    /* fm_ce_se: request CQE */
#endif
/* Inline-data marker in mlx5_wqe_inl_data_seg.byte_count (mlx5dv.h).       */
#ifndef MLX5_INLINE_SEG
#define MLX5_INLINE_SEG 0x80000000
#endif

/* CQE opcodes (mlx5dv.h enum): REQ=0, ..., REQ_ERR=13, RESP_ERR=14, INVALID=15. */
#ifndef MLX5_CQE_INVALID
#define MLX5_CQE_INVALID  15
#endif
#ifndef MLX5_CQE_REQ_ERR
#define MLX5_CQE_REQ_ERR  13
#endif
#ifndef MLX5_CQE_OWNER_MASK
#define MLX5_CQE_OWNER_MASK 1
#endif

/* Geometry. */
#define MGDA_WQEBB           64                  /* WQE basic block, bytes */
#ifndef MGDA_LOG_SQ_SIZE
#define MGDA_LOG_SQ_SIZE     10                  /* 1024 WQEBB slots (-D to override) */
#endif
#define MGDA_SQ_SLOTS        (1u << MGDA_LOG_SQ_SIZE)
#define MGDA_LOG_CQ_SIZE     12                  /* 4096 CQEs              */
#define MGDA_CQ_SLOTS        (1u << MGDA_LOG_CQ_SIZE)
#define MGDA_CQE_SZ          64
#define MGDA_SIG_INTERVAL    64                  /* CQE every 64th WQE in msgrate */
