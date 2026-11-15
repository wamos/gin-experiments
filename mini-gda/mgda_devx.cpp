/* mini-gda core, host side. Field sets follow reference/mgda_host.cpp, which mirrors
 * NVSHMEM ibgda.cpp and rdma-core's pyverbs test_mlx5_devx.py. */
#include "mgda_devx.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

#define MGDA_CHECK(x)                                                              \
    do {                                                                           \
        if (!(x)) {                                                                \
            fprintf(stderr, "[mgda] FAIL %s:%d: %s (errno=%d %s)\n", __FILE__,      \
                    __LINE__, #x, errno, strerror(errno));                         \
            exit(1);                                                               \
        }                                                                          \
    } while (0)

#define MGDA_CUCHECK(x)                                                            \
    do {                                                                           \
        CUresult r_ = (x);                                                         \
        if (r_ != CUDA_SUCCESS) {                                                  \
            const char* s_ = "?";                                                  \
            cuGetErrorString(r_, &s_);                                             \
            fprintf(stderr, "[mgda] CUDA FAIL %s:%d: %s -> %s\n", __FILE__,        \
                    __LINE__, #x, s_);                                             \
            exit(1);                                                               \
        }                                                                          \
    } while (0)

namespace {

const size_t kPage = (size_t)sysconf(_SC_PAGESIZE);

size_t round_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

/* PRM command outputs: status in dword0[31:24], syndrome in dword1. */
void fail_syndrome(const char* what, const uint8_t* out)
{
    const uint32_t* o = (const uint32_t*)out;
    fprintf(stderr, "[mgda] DEVX %s failed: status=0x%02x syndrome=0x%08x\n", what,
            be32toh(o[0]) >> 24, be32toh(o[1]));
    exit(1);
}

/* dma-buf export needs a page-aligned range, so over-allocate and round the base up. */
CUdeviceptr gpu_alloc(size_t sz, CUdeviceptr* raw)
{
    MGDA_CUCHECK(cuMemAlloc(raw, sz + kPage));
    return (CUdeviceptr)round_up((size_t)*raw, kPage);
}

int gpu_dmabuf_fd(CUdeviceptr addr, size_t sz)
{
    int fd = -1;
    MGDA_CUCHECK(cuMemGetHandleForAddressRange(&fd, addr, round_up(sz, kPage),
                                               CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0));
    return fd;
}

/* GPU memory the NIC reads or writes as a ring (umem), registered by dma-buf. */
struct mlx5dv_devx_umem* gpu_umem(MgdaDev& d, size_t sz, int fill, CUdeviceptr* buf,
                                  CUdeviceptr* raw)
{
    sz = round_up(sz, kPage);
    *buf = gpu_alloc(sz, raw);
    MGDA_CUCHECK(cuMemsetD8(*buf, (unsigned char)fill, sz));
    struct mlx5dv_devx_umem_in in = {};
    in.size = sz;
    in.access = IBV_ACCESS_LOCAL_WRITE;
    in.pgsz_bitmap = UINT64_MAX & ~((uint64_t)kPage - 1);
    in.comp_mask = MLX5DV_UMEM_MASK_DMABUF;
    in.dmabuf_fd = gpu_dmabuf_fd(*buf, sz);
    struct mlx5dv_devx_umem* u = mlx5dv_devx_umem_reg_ex(d.ibctx, &in);
    close(in.dmabuf_fd);
    MGDA_CHECK(u);
    return u;
}

/* Register the UAR page as CUDA I/O memory so a GPU store reaches the NIC's doorbell. */
CUdeviceptr map_uar_to_gpu(struct mlx5dv_devx_uar* uar)
{
    const uintptr_t reg = (uintptr_t)uar->reg_addr;
    const uintptr_t page = reg & ~(uintptr_t)(kPage - 1);
    MGDA_CUCHECK(cuMemHostRegister((void*)page, kPage,
                                   CU_MEMHOSTREGISTER_IOMEMORY | CU_MEMHOSTREGISTER_DEVICEMAP));
    CUdeviceptr dpage = 0;
    MGDA_CUCHECK(cuMemHostGetDevicePointer(&dpage, (void*)page, 0));
    return dpage + (reg - page);
}

void create_cq(MgdaDev& d, MgdaQp& q)
{
    /* 0xff = opcode INVALID with owner 1: no CQE looks valid on the first pass. */
    q.cq_umem = gpu_umem(d, (size_t)MGDA_CQ_SLOTS * MGDA_CQE_SZ, 0xff, &q.cq_buf, &q.cq_raw);

    uint8_t in[DEVX_ST_SZ_BYTES(create_cq_in)] = {};
    uint8_t out[DEVX_ST_SZ_BYTES(create_cq_out)] = {};
    DEVX_SET(create_cq_in, in, opcode, MLX5_CMD_OP_CREATE_CQ);
    DEVX_SET(create_cq_in, in, cq_umem_id, q.cq_umem->umem_id);
    DEVX_SET(create_cq_in, in, cq_umem_valid, 1);
    void* cqc = DEVX_ADDR_OF(create_cq_in, in, cq_context);
    DEVX_SET(cqc, cqc, log_cq_size, MGDA_LOG_CQ_SIZE);
    DEVX_SET(cqc, cqc, cqe_sz, 0);                     /* 64 B CQEs */
    DEVX_SET(cqc, cqc, uar_page, d.uar->page_id);
    DEVX_SET(cqc, cqc, c_eqn, d.eqn);
    DEVX_SET(cqc, cqc, oi, 1);                         /* overrun ignore: polled, never armed */
    DEVX_SET(cqc, cqc, log_page_size, 0);
    DEVX_SET(cqc, cqc, dbr_umem_id, q.db_umem->umem_id);
    DEVX_SET(cqc, cqc, dbr_umem_valid, 1);
    DEVX_SET64(cqc, cqc, dbr_addr, 64);                /* CQ dbrec at db_buf + 64 */
    q.cq_obj = mlx5dv_devx_obj_create(d.ibctx, in, sizeof(in), out, sizeof(out));
    if (!q.cq_obj) fail_syndrome("CREATE_CQ", out);
    q.cqn = DEVX_GET(create_cq_out, out, cqn);
}

}  // namespace

void mgda_open(MgdaDev& d, const std::string& dev_name, int port, bool uar_bf)
{
    int ndev = 0;
    struct ibv_device** devs = ibv_get_device_list(&ndev);
    MGDA_CHECK(devs && ndev > 0);
    struct ibv_device* dev = nullptr;
    for (int i = 0; i < ndev; ++i)
        if (dev_name == ibv_get_device_name(devs[i])) dev = devs[i];
    MGDA_CHECK(dev);
    struct mlx5dv_context_attr attr = {};
    attr.flags = MLX5DV_CONTEXT_FLAGS_DEVX;
    d.ibctx = mlx5dv_open_device(dev, &attr);
    ibv_free_device_list(devs);
    MGDA_CHECK(d.ibctx);
    d.port = port;

    d.pd = ibv_alloc_pd(d.ibctx);
    MGDA_CHECK(d.pd);
    struct mlx5dv_pd dvpd = {};
    struct mlx5dv_obj obj = {};
    obj.pd.in = d.pd;
    obj.pd.out = &dvpd;
    MGDA_CHECK(mlx5dv_init_obj(&obj, MLX5DV_OBJ_PD) == 0);
    d.pdn = dvpd.pdn;

    struct ibv_port_attr pattr;
    MGDA_CHECK(ibv_query_port(d.ibctx, port, &pattr) == 0);
    d.lid = pattr.lid;
    MGDA_CHECK(mlx5dv_devx_query_eqn(d.ibctx, 0, &d.eqn) == 0);

    d.uar = mlx5dv_devx_alloc_uar(d.ibctx, uar_bf ? MLX5DV_UAR_ALLOC_TYPE_BF
                                                  : MLX5DV_UAR_ALLOC_TYPE_NC);
    MGDA_CHECK(d.uar);
    d.uar_dev = map_uar_to_gpu(d.uar);
}

void mgda_alloc_data(MgdaDev& d, size_t bytes, uint32_t fill32)
{
    d.data_sz = round_up(bytes, kPage);
    d.data = gpu_alloc(d.data_sz, &d.data_raw);
    MGDA_CUCHECK(cuMemsetD32(d.data, fill32, d.data_sz / 4));
    const int fd = gpu_dmabuf_fd(d.data, d.data_sz);
    /* iova = the GPU VA, so remote addresses stay in GPU-VA terms. */
    d.mr = ibv_reg_dmabuf_mr(d.pd, 0, d.data_sz, (uint64_t)d.data, fd,
                             IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                                 IBV_ACCESS_REMOTE_READ);
    close(fd);
    MGDA_CHECK(d.mr);
}

void mgda_create_qp(MgdaDev& d, MgdaQp& q)
{
    q.db_umem = gpu_umem(d, 4096, 0, &q.db_buf, &q.db_raw);
    create_cq(d, q);
    q.sq_umem = gpu_umem(d, (size_t)MGDA_SQ_SLOTS * MGDA_WQEBB, 0, &q.sq_buf, &q.sq_raw);

    uint8_t in[DEVX_ST_SZ_BYTES(create_qp_in)] = {};
    uint8_t out[DEVX_ST_SZ_BYTES(create_qp_out)] = {};
    DEVX_SET(create_qp_in, in, opcode, MLX5_CMD_OP_CREATE_QP);
    DEVX_SET(create_qp_in, in, wq_umem_id, q.sq_umem->umem_id);
    DEVX_SET(create_qp_in, in, wq_umem_valid, 1);
    void* qpc = DEVX_ADDR_OF(create_qp_in, in, qpc);
    DEVX_SET(qpc, qpc, st, MLX5_QPC_ST_RC);
    DEVX_SET(qpc, qpc, pm_state, MLX5_QPC_PM_STATE_MIGRATED);
    DEVX_SET(qpc, qpc, pd, d.pdn);
    DEVX_SET(qpc, qpc, uar_page, d.uar->page_id);
    DEVX_SET(qpc, qpc, cqn_snd, q.cqn);
    DEVX_SET(qpc, qpc, cqn_rcv, q.cqn);
    DEVX_SET(qpc, qpc, log_sq_size, MGDA_LOG_SQ_SIZE);
    /* Send-only: a zero-size RQ puts the SQ at umem offset 0. */
    DEVX_SET(qpc, qpc, rq_type, MLX5_QPC_RQ_TYPE_ZERO_SIZE_RQ);
    DEVX_SET(qpc, qpc, log_rq_size, 0);
    DEVX_SET(qpc, qpc, cs_req, 0);
    DEVX_SET(qpc, qpc, cs_res, 0);
    DEVX_SET(qpc, qpc, dbr_umem_id, q.db_umem->umem_id);
    DEVX_SET(qpc, qpc, dbr_umem_valid, 1);
    DEVX_SET64(qpc, qpc, dbr_addr, 0);                 /* QP dbrec at db_buf + 0 */
    DEVX_SET(qpc, qpc, log_page_size, 0);
    DEVX_SET(qpc, qpc, ts_format, 0);
    q.qp_obj = mlx5dv_devx_obj_create(d.ibctx, in, sizeof(in), out, sizeof(out));
    if (!q.qp_obj) fail_syndrome("CREATE_QP", out);
    q.qpn = DEVX_GET(create_qp_out, out, qpn);
}

void mgda_qp_to_init(MgdaDev& d, MgdaQp& q)
{
    uint8_t in[DEVX_ST_SZ_BYTES(rst2init_qp_in)] = {};
    uint8_t out[DEVX_ST_SZ_BYTES(rst2init_qp_out)] = {};
    DEVX_SET(rst2init_qp_in, in, opcode, MLX5_CMD_OP_RST2INIT_QP);
    DEVX_SET(rst2init_qp_in, in, qpn, q.qpn);
    void* qpc = DEVX_ADDR_OF(rst2init_qp_in, in, qpc);
    DEVX_SET(qpc, qpc, rre, 1);
    DEVX_SET(qpc, qpc, rwe, 1);
    DEVX_SET(qpc, qpc, rae, 1);
    DEVX_SET(qpc, qpc, atomic_mode, MGDA_QPC_ATOMIC_MODE_UP_TO_64BIT);
    DEVX_SET(qpc, qpc, primary_address_path.vhca_port_num, d.port);
    DEVX_SET(qpc, qpc, primary_address_path.pkey_index, 0);
    /* pm_state and counter_set_id are required on CX-7 (RST2INIT fails with syndrome 0x69efe otherwise). */
    DEVX_SET(qpc, qpc, pm_state, MLX5_QPC_PM_STATE_MIGRATED);
    DEVX_SET(qpc, qpc, counter_set_id, 0x0);
    if (mlx5dv_devx_obj_modify(q.qp_obj, in, sizeof(in), out, sizeof(out)))
        fail_syndrome("RST2INIT_QP", out);
}

void mgda_qp_to_rts(MgdaDev& d, MgdaQp& q, const MgdaWire& peer, uint32_t my_psn)
{
    {
        uint8_t in[DEVX_ST_SZ_BYTES(init2rtr_qp_in)] = {};
        uint8_t out[DEVX_ST_SZ_BYTES(init2rtr_qp_out)] = {};
        DEVX_SET(init2rtr_qp_in, in, opcode, MLX5_CMD_OP_INIT2RTR_QP);
        DEVX_SET(init2rtr_qp_in, in, qpn, q.qpn);
        void* qpc = DEVX_ADDR_OF(init2rtr_qp_in, in, qpc);
        DEVX_SET(qpc, qpc, mtu, MGDA_QPC_MTU_4096);
        DEVX_SET(qpc, qpc, log_msg_max, 30);
        DEVX_SET(qpc, qpc, remote_qpn, peer.qpn);
        DEVX_SET(qpc, qpc, next_rcv_psn, peer.psn);
        DEVX_SET(qpc, qpc, min_rnr_nak, 12);
        DEVX_SET(qpc, qpc, log_rra_max, 2);
        DEVX_SET(qpc, qpc, primary_address_path.vhca_port_num, d.port);
        DEVX_SET(qpc, qpc, primary_address_path.rlid, peer.lid);
        if (mlx5dv_devx_obj_modify(q.qp_obj, in, sizeof(in), out, sizeof(out)))
            fail_syndrome("INIT2RTR_QP", out);
    }
    {
        uint8_t in[DEVX_ST_SZ_BYTES(rtr2rts_qp_in)] = {};
        uint8_t out[DEVX_ST_SZ_BYTES(rtr2rts_qp_out)] = {};
        DEVX_SET(rtr2rts_qp_in, in, opcode, MLX5_CMD_OP_RTR2RTS_QP);
        DEVX_SET(rtr2rts_qp_in, in, qpn, q.qpn);
        void* qpc = DEVX_ADDR_OF(rtr2rts_qp_in, in, qpc);
        DEVX_SET(qpc, qpc, retry_count, 7);
        DEVX_SET(qpc, qpc, rnr_retry, 7);
        DEVX_SET(qpc, qpc, next_send_psn, my_psn);
        DEVX_SET(qpc, qpc, log_sra_max, 2);
        DEVX_SET(qpc, qpc, primary_address_path.ack_timeout, 14);
        if (mlx5dv_devx_obj_modify(q.qp_obj, in, sizeof(in), out, sizeof(out)))
            fail_syndrome("RTR2RTS_QP", out);
    }
}

void mgda_destroy(MgdaDev& d, MgdaQp& q)
{
    if (q.qp_obj) mlx5dv_devx_obj_destroy(q.qp_obj);
    if (q.cq_obj) mlx5dv_devx_obj_destroy(q.cq_obj);
    if (q.sq_umem) mlx5dv_devx_umem_dereg(q.sq_umem);
    if (q.cq_umem) mlx5dv_devx_umem_dereg(q.cq_umem);
    if (q.db_umem) mlx5dv_devx_umem_dereg(q.db_umem);
    for (CUdeviceptr p : {q.sq_raw, q.cq_raw, q.db_raw}) if (p) cuMemFree(p);
    if (d.mr) ibv_dereg_mr(d.mr);
    if (d.data_raw) cuMemFree(d.data_raw);
    if (d.uar) mlx5dv_devx_free_uar(d.uar);
    if (d.pd) ibv_dealloc_pd(d.pd);
    if (d.ibctx) ibv_close_device(d.ibctx);
}
