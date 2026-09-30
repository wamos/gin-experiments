/* mini-gda host path: mlx5 DEVX QP/CQ lifecycle + UAR mapping into GPU address
 * space + MPI bootstrap + benchmark driver.
 *
 * Protocol references, cited per step:
 *   - rdma-core pyverbs tests/test_mlx5_devx.py: complete working DEVX QP
 *     RST->INIT->RTR->RTS example (field set mirrored here).
 *   - rdma-core providers/mlx5: qp.c (post/doorbell), cq.c (poll), mlx5.c (UAR).
 *   - NVSHMEM src/modules/transport/ibgda/ibgda.cpp: UAR alloc + CUDA mapping
 *     sequence (mlx5dv_devx_alloc_uar -> cuMemHostRegister(IOMEMORY) ->
 *     cuMemHostGetDevicePointer), which this file reproduces; DC objects
 *     (ibgda_create_dct_shared_objects, ibgda_create_dct, ibgda_create_qp for
 *     DCI, ibgda_qp_rst2init / ibgda_dci_init2rtr / ibgda_qp_rtr2rts).
 *
 * Roles: MPI rank 0 = initiator (runs kernels), rank 1 = passive target
 * (allocates data buffer + QP/DCTs, then waits in barrier). One-sided RDMA
 * WRITE only; the floor metric is initiator-side put+CQE completion.
 *
 * v3:
 *   --transport rc|dc   dc: initiator creates `--qps` DCIs (DEVX, st=DCI),
 *                       target creates `--dcts K` DCTs (mlx5dv_create_qp, the
 *                       same path NVSHMEM uses) on one SRQ; AV table on the GPU.
 *   --dcts K            number of DCTs on the target (DC only; K<=64). The
 *                       kernels alternate destinations DCT = i % K.
 *   --submitters S      msgrate only: S threads per CTA share one QP
 *   --ctas C            with --packed: spread the QPs over C CTAs (qps % C == 0)
 *   --coalesce on       with --submitters: warp-coalesced reserve/publish
 *                       (k_mgda_msgrate_warp, the NVSHMEM structure; S % 32 == 0)
 *                       (--batch B defers their shared doorbell to every
 *                       B-th published slot, NVSHMEM-style; E2)
 *                       (k_mgda_msgrate_multi). 1 = v2 one-thread-per-QP.
 *   --rr on             msgrate only: one thread round-robins over --qps QPs
 *                       (RC control for the DC destination-switching cell).
 *   --mode issue        issue-only cost (WQE+doorbell timed, CQE after).
 *   CSV gains columns transport,dcts,submitters,db_order,poll_order.
 *
 * sec62 rerun additions:
 *   --dev auto          pick the mlx5 device on the GPU's PCIe subtree; the
 *                       chosen gpu/nic BDFs are printed and land in the CSV.
 *   --stamp on          iteration i writes a payload identifying i into slot
 *                       i % 4096, so the target-side check sees a replayed or
 *                       lost write (8 B only; see the VALIDATE block).
 *   --mode rtt          GPU-to-GPU ping-pong on an 8 B flag, initiator-timed,
 *                       responder replies from its own kernel.
 *   --resp-delay-ns N   rtt: hold the responder N ns (falsification gate).
 *   --warmup N          warmup iterations for lat/issue/rtt (was a fixed 256).
 *   --stages-file P     per-iteration WQE / doorbell / wait stage CSV.
 *   CSV gains columns sm_mhz,gpu_bdf,nic.
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <string>
#include <vector>
#include <map>
#include <algorithm>
#include <unistd.h>
#include <limits.h>
#include <cctype>
#include <mpi.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include "mlx5_defs.h"
#include "mgda_device.cuh"

#ifdef SEAM_V2
/* ---------------- sec432 seam (--mode seam, -DSEAM_V2) ----------------------
 * The regseam arm below with slot-addressed posts (sec432/seamv2.cuh): one RC
 * QP per CTA, one signaled pointer-form RDMA WRITE + doorbell per post from
 * lane 0, wait = spin on that WQE's CQE.                                   */
struct SeamNet {
    mgda_qp_t* qps;
    uint64_t   src_off;
    int        bytes;
    uint32_t   stride;
    __device__ __forceinline__ void post(int cta, uint64_t slot, uint32_t& spins, uint64_t&) const
    {
        mgda_qp_t* qp = &qps[cta];
        const uint32_t idx = qp->sq_pi;
        const uint64_t off = slot * stride;
        mgda_write_wqe(qp, idx, (uint32_t)bytes, src_off + off, off, true);
        mgda_ring(qp, idx + 1);
        qp->sq_pi = idx + 1;
        (void)spins;
    }
    __device__ __forceinline__ void wait(int cta, uint64_t) const
    {
        mgda_qp_t* qp = &qps[cta];
        mgda_wait_cqe(qp, qp->sq_pi - 1);
    }
};
#include "sec432/seamv2.cuh"
__global__ void k_seam_drain_mgda(mgda_qp_t* qps, int* err)
{
    mgda_qp_t* qp = &qps[blockIdx.x];
    if (qp->sq_pi == 0) return;
    const int rc = mgda_wait_cqe(qp, qp->sq_pi - 1, 20000000000ull);
    if (rc) atomicExch(err, rc);
}
/* accounting: valid / error CQEs over [from[q], sq_pi) of each QP (CQ index ==
 * SQ index: every seam WQE is signaled). Untimed, after a drain.           */
__global__ void k_seam2_audit_mgda(mgda_qp_t* qps, const uint32_t* from, uint64_t* res)
{
    mgda_qp_t* qp = &qps[blockIdx.x];
    uint64_t ok = 0, bad = 0;
    for (uint32_t ci = from[blockIdx.x]; ci != qp->sq_pi; ++ci) {
        const int rc = mgda_poll_cq_once(qp, ci);
        if (rc == 0) ++ok; else if (rc > 0) ++bad;
    }
    res[2 * blockIdx.x] = ok;
    res[2 * blockIdx.x + 1] = bad;
}
#else
/* ---------------- regseam (--mode seam): the in-kernel submission arm ------
 * One RC QP per CTA (qps[cta]); every post is one pointer-form RDMA WRITE
 * WQE (signaled) + doorbell from the CTA's thread 0, ring positions kept in
 * the QP struct in GPU memory (the stateful put a library keeps as well).
 * wait = spin on that WQE's CQE. Source/destination slot (cta, ev) at
 * slot * stride in the src/dst regions of the data buffer.            */
struct SeamNet {
    mgda_qp_t* qps;
    uint64_t   src_off;
    int        bytes;
    uint32_t   stride;
    __device__ __forceinline__ void post(int cta, int ev, uint32_t& spins, uint64_t&) const
    {
        mgda_qp_t* qp = &qps[cta];
        const uint32_t idx = qp->sq_pi;
        const uint64_t off = ((uint64_t)cta * 16 + ev) * stride;
        mgda_write_wqe(qp, idx, (uint32_t)bytes, src_off + off, off, true);
        mgda_ring(qp, idx + 1);
        qp->sq_pi = idx + 1;
        (void)spins;
    }
    __device__ __forceinline__ void wait(int cta, int) const
    {
        mgda_qp_t* qp = &qps[cta];
        mgda_wait_cqe(qp, qp->sq_pi - 1);
    }
};
#include "regseam.cuh"
__global__ void k_seam_drain_mgda(mgda_qp_t* qps, int* err)
{
    mgda_qp_t* qp = &qps[blockIdx.x];
    if (qp->sq_pi == 0) return;
    const int rc = mgda_wait_cqe(qp, qp->sq_pi - 1, 20000000000ull);
    if (rc) atomicExch(err, rc);
}
#endif /* SEAM_V2 */

#define CHECK(x)                                                            \
    do {                                                                      \
        if (!(x)) {                                                           \
            fprintf(stderr, "[mgda] FAIL %s:%d: %s (errno=%d %s)\n",          \
                    __FILE__, __LINE__, #x, errno, strerror(errno));          \
            MPI_Abort(MPI_COMM_WORLD, 1);                                     \
        }                                                                     \
    } while (0)
#define CUCHECK(x)                                                            \
    do {                                                                      \
        CUresult _r = (x);                                                    \
        if (_r != CUDA_SUCCESS) {                                             \
            const char* s = "?"; cuGetErrorString(_r, &s);                    \
            fprintf(stderr, "[mgda] CUDA FAIL %s:%d: %s -> %s\n",             \
                    __FILE__, __LINE__, #x, s);                               \
            MPI_Abort(MPI_COMM_WORLD, 1);                                     \
        }                                                                     \
    } while (0)
#define CUDACHECK(x)                                                          \
    do {                                                                      \
        cudaError_t _e = (x);                                                 \
        if (_e != cudaSuccess) {                                              \
            fprintf(stderr, "[mgda] CUDART FAIL %s:%d: %s -> %s\n",           \
                    __FILE__, __LINE__, #x, cudaGetErrorString(_e));          \
            MPI_Abort(MPI_COMM_WORLD, 1);                                     \
        }                                                                     \
    } while (0)

/* Print PRM status/syndrome from a failed DEVX general-output mailbox.
 * Layout (all cmd *_out): dword0[31:24]=status, dword1=syndrome.            */
static void print_syndrome(const char* what, const void* out)
{
    const uint32_t* o = (const uint32_t*)out;
    fprintf(stderr, "[mgda] DEVX %s failed: status=0x%02x syndrome=0x%08x\n",
            what, be32toh(o[0]) >> 24, be32toh(o[1]));
}

/* ------------------------- config ------------------------- */
struct Cfg {
    std::string dev   = "mlx5_0";    /* "auto" = pick the NIC nearest the GPU */
    int gid_idx       = -1;          /* -1 = IB LID routing (default)        */
    std::string uar   = "bf";        /* bf | nc                              */
    std::string sqloc = "gpu";       /* gpu | host  (SQ/CQ/dbrec placement)  */
    std::string mode  = "lat";       /* lat | issue | msgrate                */
    std::string transport = "rc";    /* rc | dc                              */
    int bytes = 8, iters = 20000, posts = 65536, batch = 1, qps = 1;
    int dcts = 1, submitters = 1, ctas = 1;
    bool inline_data = false, stages = false, rr = false, packed = false, coalesce = false,
         uar_per_qp = false, stamp = false;
    int port = 1;
    int warmup = 1000;                    /* lat/issue/rtt warmup iterations */
    unsigned long long resp_delay_ns = 0; /* rtt: responder hold before reply */
    std::string stages_file;              /* --stages on: CSV path, else stderr */
    int init_rank = 0;                    /* --roles swap -> 1 (RC only)       */
    std::vector<std::pair<std::string, std::string>> seam_opts; /* --seam-* (regseam.cuh) */
};

static void parse(Cfg& c, int argc, char** argv)
{
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { CHECK(i + 1 < argc); return std::string(argv[++i]); };
        if      (a == "--dev")        c.dev = next();
        else if (a == "--gid-idx")    c.gid_idx = atoi(next().c_str());
        else if (a == "--uar")        c.uar = next();
        else if (a == "--sq-loc")     c.sqloc = next();
        else if (a == "--mode")       c.mode = next();
        else if (a == "--transport")  c.transport = next();
        else if (a == "--bytes")      c.bytes = atoi(next().c_str());
        else if (a == "--iters")      c.iters = atoi(next().c_str());
        else if (a == "--posts")      c.posts = atoi(next().c_str());
        else if (a == "--batch")      c.batch = atoi(next().c_str());
        else if (a == "--qps")        c.qps = atoi(next().c_str());
        else if (a == "--dcts")       c.dcts = atoi(next().c_str());
        else if (a == "--submitters") c.submitters = atoi(next().c_str());
        else if (a == "--rr")         c.rr = (next() == "on");
        else if (a == "--inline")     c.inline_data = (next() == "on");
        else if (a == "--packed")     c.packed = (next() == "on");
        else if (a == "--coalesce")   c.coalesce = (next() == "on");
        else if (a == "--ctas")       c.ctas = atoi(next().c_str());
        else if (a == "--uar-per-qp") c.uar_per_qp = (next() == "on");
        else if (a == "--stages")     c.stages = (next() == "on");
        else if (a == "--stages-file") c.stages_file = next();
        else if (a == "--stamp")      c.stamp = (next() == "on");
        else if (a == "--warmup")     c.warmup = atoi(next().c_str());
        else if (a == "--resp-delay-ns") c.resp_delay_ns = strtoull(next().c_str(), nullptr, 10);
        else if (a == "--roles")      c.init_rank = (next() == "swap") ? 1 : 0;
        else if (a.rfind("--seam-", 0) == 0) { std::string v = next(); c.seam_opts.emplace_back(a, v); }
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); exit(2); }
    }
}

/* ------------------------- exchanged endpoint info ------------------------- */
struct Wire {
    uint32_t qpn, psn, rkey;
    uint16_t lid;
    uint64_t raddr;
    uint8_t  gid[16];
};
/* DC: target -> initiator. */
#define MGDA_MAX_DCTS 64
struct DcWire {
    uint32_t ndct;
    uint16_t lid;
    uint32_t rkey;
    uint64_t raddr;
    uint64_t dc_key;
    uint32_t dctn[MGDA_MAX_DCTS];
};
#define MGDA_DC_ACCESS_KEY 0x5623CEAFull   /* NVSHMEM IBGDA_DC_ACCESS_KEY; any value works */

/* ------------------------- per-QP host state ------------------------- */
struct QpRes {
    struct mlx5dv_devx_obj* qp_obj = nullptr;
    struct mlx5dv_devx_obj* cq_obj = nullptr;
    struct mlx5dv_devx_umem *sq_umem = nullptr, *cq_umem = nullptr, *db_umem = nullptr;
    CUdeviceptr sq_buf = 0, cq_buf = 0, db_buf = 0;   /* device or mapped-host VAs */
    void *sq_hbuf = nullptr, *cq_hbuf = nullptr, *db_hbuf = nullptr; /* host mode  */
    uint32_t qpn = 0, cqn = 0;
    /* v3 E9: per-QP UAR (--uar-per-qp on). With the shared UAR, same-warp
     * submitters store their doorbells to one address and the GPU coalesces
     * them into one transaction -- doorbells are lost and the QP hangs.
     * NVSHMEM allocates one UAR per QP for this reason.                    */
    struct mlx5dv_devx_uar* uar = nullptr;
    CUdeviceptr uar_dev = 0;
};

struct Ctx {
    struct ibv_context* ibctx = nullptr;
    struct ibv_pd* pd = nullptr;
    uint32_t pdn = 0;
    struct mlx5dv_devx_uar* uar = nullptr;
    CUdeviceptr uar_dev = 0;             /* device pointer to doorbell reg    */
    struct ibv_mr* mr = nullptr;         /* data buffer MR (peermem path)     */
    CUdeviceptr data = 0;
    size_t data_sz = 0;
    uint16_t lid = 0;
    union ibv_gid gid;
    uint32_t eqn = 0;
    /* v3 DC */
    struct ibv_srq* srq = nullptr;       /* shared by DCIs (initiator) and DCTs (target) */
    uint32_t srqn = 0;
    struct ibv_cq *dct_scq = nullptr, *dct_rcq = nullptr;
    std::vector<struct ibv_qp*> dcts;
    int half_av = 0;                     /* HCA cap compact_address_vector     */
};

/* ---------------- GPU-memory registration: dma-buf ----------------
 * On this cluster (driver 580.95.05 / CUDA 13.0) the legacy nvidia-peermem
 * path fails: ibv_reg_mr() and mlx5dv_devx_umem_reg() on cuMemAlloc memory
 * return EFAULT even though the module is loaded. dma-buf is the supported
 * path and is what NVSHMEM's own IBGDA transport uses
 * (ibgda.cpp:ibgda_mobject_nic_map -> cuMemGetHandleForAddressRange +
 * mlx5dv_devx_umem_reg_ex with MLX5DV_UMEM_MASK_DMABUF).
 *
 * cuMemGetHandleForAddressRange requires the range to be page-aligned, so
 * every GPU allocation here is over-allocated and the base rounded up.     */
static long g_psz = sysconf(_SC_PAGESIZE);

static inline size_t round_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

/* Page-aligned cuMemAlloc. Returns the aligned VA; *raw receives the real
 * allocation base so it can be freed. */
static CUdeviceptr gpu_alloc_aligned(size_t sz, CUdeviceptr* raw)
{
    CUdeviceptr p = 0;
    CUCHECK(cuMemAlloc(&p, sz + g_psz));
    *raw = p;
    return (CUdeviceptr)round_up((size_t)p, (size_t)g_psz);
}

/* Export a GPU range as a dma-buf fd. Caller closes it. */
static int gpu_dmabuf_fd(CUdeviceptr addr, size_t sz)
{
    int fd = -1;
    CUCHECK(cuMemGetHandleForAddressRange(&fd, addr, round_up(sz, (size_t)g_psz),
                                          CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0));
    return fd;
}

/* DEVX umem registration of GPU memory via dma-buf. */
static struct mlx5dv_devx_umem* umem_reg_gpu_dmabuf(struct ibv_context* ctx,
                                                    CUdeviceptr addr, size_t sz,
                                                    uint32_t access)
{
    int fd = gpu_dmabuf_fd(addr, sz);
    struct mlx5dv_devx_umem_in in = {};
    in.addr        = 0;                 /* offset within the dma-buf */
    in.size        = sz;
    in.access      = access;
    in.pgsz_bitmap = UINT64_MAX & ~((uint64_t)g_psz - 1);
    in.comp_mask   = MLX5DV_UMEM_MASK_DMABUF;
    in.dmabuf_fd   = fd;
    struct mlx5dv_devx_umem* u = mlx5dv_devx_umem_reg_ex(ctx, &in);
    if (!u) fprintf(stderr, "[mgda] mlx5dv_devx_umem_reg_ex(dmabuf) failed: %s\n",
                    strerror(errno));
    close(fd);
    return u;
}

/* Allocate a NIC-visible buffer per --sq-loc and register it as a DEVX umem. */
static void alloc_umem(Ctx& C, const Cfg& cfg, size_t sz, CUdeviceptr* dptr,
                       void** hptr, struct mlx5dv_devx_umem** umem, bool zero,
                       int fill = -1)
{
    sz = round_up(sz, (size_t)g_psz);
    if (cfg.sqloc == "gpu") {
        CUdeviceptr raw = 0;
        *dptr = gpu_alloc_aligned(sz, &raw);
        if (fill >= 0) CUCHECK(cuMemsetD8(*dptr, (unsigned char)fill, sz));
        else if (zero) CUCHECK(cuMemsetD8(*dptr, 0, sz));
        *umem = umem_reg_gpu_dmabuf(C.ibctx, *dptr, sz, IBV_ACCESS_LOCAL_WRITE);
        CHECK(*umem);
        *hptr = nullptr;
    } else {
        CUDACHECK(cudaHostAlloc(hptr, sz, cudaHostAllocMapped));
        memset(*hptr, fill >= 0 ? fill : 0, sz);
        CUCHECK(cuMemHostGetDevicePointer(dptr, *hptr, 0));
        *umem = mlx5dv_devx_umem_reg(C.ibctx, *hptr, sz, IBV_ACCESS_LOCAL_WRITE);
        CHECK(*umem);
    }
}

/* ------------------------- CQ creation (DEVX) ------------------------- */
/* PRM: create_cq_in { opcode, cq_umem_id/valid, cq_context(cqc), pas }.
 * cqc fields set below mirror pyverbs test_mlx5_devx.py + NVSHMEM ibgda.cpp. */
static void create_cq(Ctx& C, const Cfg& cfg, QpRes& q)
{
    size_t cq_sz = (size_t)MGDA_CQ_SLOTS * MGDA_CQE_SZ;
    /* CQE init pattern 0xff: opcode=INVALID(0xf), owner=1 -> never valid for
     * the first sweep (parity 0). Assumed equivalent to NVSHMEM's init.  */
    alloc_umem(C, cfg, cq_sz, &q.cq_buf, &q.cq_hbuf, &q.cq_umem, false, 0xff);

    uint8_t in[DEVX_ST_SZ_BYTES(create_cq_in)] = {};
    uint8_t out[DEVX_ST_SZ_BYTES(create_cq_out)] = {};
    DEVX_SET(create_cq_in, in, opcode, MLX5_CMD_OP_CREATE_CQ);
    DEVX_SET(create_cq_in, in, cq_umem_id, q.cq_umem->umem_id);
    DEVX_SET(create_cq_in, in, cq_umem_valid, 1);
    void* cqc = DEVX_ADDR_OF(create_cq_in, in, cq_context);
    DEVX_SET(cqc, cqc, log_cq_size, MGDA_LOG_CQ_SIZE);
    DEVX_SET(cqc, cqc, cqe_sz, 0);                     /* 64B CQEs            */
    DEVX_SET(cqc, cqc, uar_page, C.uar->page_id);
    DEVX_SET(cqc, cqc, c_eqn, C.eqn);   /* c_eqn in the vendored header; newer
                                           headers: c_eqn_or_apu_element      */
    DEVX_SET(cqc, cqc, oi, 1);          /* overrun-ignore: polling-only CQ,
                                           no arming                          */
    DEVX_SET(cqc, cqc, log_page_size, 0);              /* umem-backed         */
    DEVX_SET(cqc, cqc, dbr_umem_id, q.db_umem->umem_id);
    DEVX_SET(cqc, cqc, dbr_umem_valid, 1);
    DEVX_SET64(cqc, cqc, dbr_addr, 64);                /* CQ dbrec at db_buf+64 */

    q.cq_obj = mlx5dv_devx_obj_create(C.ibctx, in, sizeof(in), out, sizeof(out));
    if (!q.cq_obj) { print_syndrome("CREATE_CQ", out); CHECK(false); }
    q.cqn = DEVX_GET(create_cq_out, out, cqn);
}

/* ------------------------- QP creation + transitions ------------------------- */
/* st: RC (0x0) or DCI (0x5). DCI follows NVSHMEM ibgda_create_qp: SRQ-type RQ
 * with the shared srqn (NVSHMEM does this for RC too; our RC keeps the tested
 * ZERO_SIZE_RQ).                                                           */
#ifndef MLX5_QPC_ST_DCI
#define MLX5_QPC_ST_DCI 0x5
#endif
#ifndef MLX5_QPC_RQ_TYPE_SRQ
#define MLX5_QPC_RQ_TYPE_SRQ 0x1
#endif
static void create_qp(Ctx& C, const Cfg& cfg, QpRes& q, bool dci)
{
    /* db_buf: one page holding QP dbrec (offset 0, 2xbe32) and CQ dbrec
     * (offset 64). Allocated first so create_cq can reference it.          */
    alloc_umem(C, cfg, 4096, &q.db_buf, &q.db_hbuf, &q.db_umem, true);
    create_cq(C, cfg, q);

    size_t sq_sz = (size_t)MGDA_SQ_SLOTS * MGDA_WQEBB;
    alloc_umem(C, cfg, sq_sz, &q.sq_buf, &q.sq_hbuf, &q.sq_umem, true);

    uint8_t in[DEVX_ST_SZ_BYTES(create_qp_in)] = {};
    uint8_t out[DEVX_ST_SZ_BYTES(create_qp_out)] = {};
    DEVX_SET(create_qp_in, in, opcode, MLX5_CMD_OP_CREATE_QP);
    DEVX_SET(create_qp_in, in, wq_umem_id, q.sq_umem->umem_id);
    DEVX_SET(create_qp_in, in, wq_umem_valid, 1);
    void* qpc = DEVX_ADDR_OF(create_qp_in, in, qpc);
    DEVX_SET(qpc, qpc, st, dci ? MLX5_QPC_ST_DCI : MLX5_QPC_ST_RC);
    DEVX_SET(qpc, qpc, pm_state, MLX5_QPC_PM_STATE_MIGRATED);
    DEVX_SET(qpc, qpc, pd, C.pdn);
    if (cfg.uar_per_qp) {
        uint32_t uf = (cfg.uar == "nc") ? MLX5DV_UAR_ALLOC_TYPE_NC
                                        : MLX5DV_UAR_ALLOC_TYPE_BF;
        q.uar = mlx5dv_devx_alloc_uar(C.ibctx, uf);
        if (!q.uar) q.uar = mlx5dv_devx_alloc_uar(C.ibctx, MLX5DV_UAR_ALLOC_TYPE_NC);
        CHECK(q.uar);
    }
    DEVX_SET(qpc, qpc, uar_page, cfg.uar_per_qp ? q.uar->page_id : C.uar->page_id);
    DEVX_SET(qpc, qpc, cqn_snd, q.cqn);
    DEVX_SET(qpc, qpc, cqn_rcv, q.cqn);
    DEVX_SET(qpc, qpc, log_sq_size, MGDA_LOG_SQ_SIZE);
    if (dci) {
        /* DCI with SRQ-type RQ as NVSHMEM (IBGDA_SRQ_TYPE_VALUE=1 +
         * srqn_rmpn_xrqn). If CREATE_QP rejects it, try ZERO_SIZE_RQ below. */
        DEVX_SET(qpc, qpc, rq_type, MLX5_QPC_RQ_TYPE_SRQ);
        DEVX_SET(qpc, qpc, srqn_rmpn_xrqn, C.srqn);
    } else {
        /* Send-only QP: zero-size RQ, so the SQ sits at wq umem offset 0.
         * With a REGULAR RQ the WQ buffer is RQ-then-SQ (rdma-core layout) and
         * the SQ would need an offset; ZERO_SIZE_RQ avoids that.            */
        DEVX_SET(qpc, qpc, rq_type, MLX5_QPC_RQ_TYPE_ZERO_SIZE_RQ);
    }
    DEVX_SET(qpc, qpc, log_rq_size, 0);
    DEVX_SET(qpc, qpc, cs_req, 0);
    DEVX_SET(qpc, qpc, cs_res, 0);
    DEVX_SET(qpc, qpc, dbr_umem_id, q.db_umem->umem_id);
    DEVX_SET(qpc, qpc, dbr_umem_valid, 1);
    DEVX_SET64(qpc, qpc, dbr_addr, 0);                 /* QP dbrec at db_buf+0 */
    DEVX_SET(qpc, qpc, log_page_size, 0);              /* umem-backed; log2 of
                                        the page size in 4 KiB units          */
    DEVX_SET(qpc, qpc, ts_format, 0);                  /* timestamp format 0;
                                        assumes the FW accepts it (CX-7)      */

    q.qp_obj = mlx5dv_devx_obj_create(C.ibctx, in, sizeof(in), out, sizeof(out));
    if (!q.qp_obj) { print_syndrome(dci ? "CREATE_QP(DCI)" : "CREATE_QP", out); CHECK(false); }
    q.qpn = DEVX_GET(create_qp_out, out, qpn);
}

/* State transitions mirror pyverbs tests/test_mlx5_devx.py field-for-field
 * (RC) and NVSHMEM ibgda_qp_rst2init (DCI: dc_access_key instead of rwe/rre/
 * rae/atomic_mode).                                                        */
static void qp_rst2init(Ctx& C, const Cfg& cfg, QpRes& q, bool dci)
{
    uint8_t in[DEVX_ST_SZ_BYTES(rst2init_qp_in)] = {};
    uint8_t out[DEVX_ST_SZ_BYTES(rst2init_qp_out)] = {};
    DEVX_SET(rst2init_qp_in, in, opcode, MLX5_CMD_OP_RST2INIT_QP);
    DEVX_SET(rst2init_qp_in, in, qpn, q.qpn);
    /* Field set mirrors NVSHMEM ibgda_qp_rst2init() exactly. The three fields
     * beyond rre/rwe/rae -- pm_state, counter_set_id, atomic_mode -- are not
     * optional on this firmware: omitting them makes RST2INIT_QP fail with
     * status=0x03 syndrome=0x69efe on CX-7 / MLNX_OFED 24.07.               */
    void* qpc = DEVX_ADDR_OF(rst2init_qp_in, in, qpc);
    if (dci) {
        DEVX_SET64(qpc, qpc, dc_access_key, MGDA_DC_ACCESS_KEY);
    } else {
        DEVX_SET(qpc, qpc, rre, 1);
        DEVX_SET(qpc, qpc, rwe, 1);
        DEVX_SET(qpc, qpc, rae, 1);
        DEVX_SET(qpc, qpc, atomic_mode, MGDA_QPC_ATOMIC_MODE_UP_TO_64BIT);
    }
    DEVX_SET(qpc, qpc, primary_address_path.vhca_port_num, cfg.port);
    DEVX_SET(qpc, qpc, primary_address_path.pkey_index, 0);
    DEVX_SET(qpc, qpc, pm_state, MLX5_QPC_PM_STATE_MIGRATED);
    DEVX_SET(qpc, qpc, counter_set_id, 0x0);   /* not attached to a counter set */
    if (mlx5dv_devx_obj_modify(q.qp_obj, in, sizeof(in), out, sizeof(out))) {
        print_syndrome("RST2INIT_QP", out); CHECK(false);
    }
}

static void qp_init2rtr(Ctx& C, const Cfg& cfg, QpRes& q, const Wire& peer)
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
    DEVX_SET(qpc, qpc, primary_address_path.vhca_port_num, cfg.port);
    if (cfg.gid_idx < 0) {                          /* IB LID routing        */
        DEVX_SET(qpc, qpc, primary_address_path.rlid, peer.lid);
    } else {                                        /* RoCE / GRH: rgid,
                          udp_sport and src_addr_index in ads are not set    */
        DEVX_SET(qpc, qpc, primary_address_path.rlid, peer.lid);
        fprintf(stderr, "[mgda] WARNING: RoCE path fields not fully wired; "
                        "use IB LID routing (--gid-idx -1) on this cluster\n");
    }
    if (mlx5dv_devx_obj_modify(q.qp_obj, in, sizeof(in), out, sizeof(out))) {
        print_syndrome("INIT2RTR_QP", out); CHECK(false);
    }
}

/* DCI INIT->RTR carries no peer: NVSHMEM ibgda_dci_init2rtr sets only mtu,
 * log_msg_max and sl. The destination is in every WQE's AV segment.        */
static void dci_init2rtr(Ctx& C, const Cfg& cfg, QpRes& q)
{
    uint8_t in[DEVX_ST_SZ_BYTES(init2rtr_qp_in)] = {};
    uint8_t out[DEVX_ST_SZ_BYTES(init2rtr_qp_out)] = {};
    DEVX_SET(init2rtr_qp_in, in, opcode, MLX5_CMD_OP_INIT2RTR_QP);
    DEVX_SET(init2rtr_qp_in, in, qpn, q.qpn);
    void* qpc = DEVX_ADDR_OF(init2rtr_qp_in, in, qpc);
    DEVX_SET(qpc, qpc, mtu, MGDA_QPC_MTU_4096);
    DEVX_SET(qpc, qpc, log_msg_max, 30);
    DEVX_SET(qpc, qpc, primary_address_path.sl, 0);
    if (mlx5dv_devx_obj_modify(q.qp_obj, in, sizeof(in), out, sizeof(out))) {
        print_syndrome("INIT2RTR_QP(DCI)", out); CHECK(false);
    }
}

static void qp_rtr2rts(Ctx& C, const Cfg& cfg, QpRes& q, uint32_t my_psn)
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
    if (mlx5dv_devx_obj_modify(q.qp_obj, in, sizeof(in), out, sizeof(out))) {
        print_syndrome("RTR2RTS_QP", out); CHECK(false);
    }
}

/* ------------------------- DC: shared objects ------------------------- */
/* SRQ (both roles) + the target's DCTs via the verbs path NVSHMEM uses
 * (ibgda_create_dct: mlx5dv_create_qp with MLX5DV_DCTYPE_DCT, then
 * ibv_modify_qp RST->INIT->RTR with ah_attr.dlid = own lid, is_global = 0). */
static void dc_create_srq(Ctx& C)
{
    struct ibv_srq_init_attr sattr = {};
    sattr.attr.max_wr = 1024;
    sattr.attr.max_sge = 1;
    C.srq = ibv_create_srq(C.pd, &sattr);
    CHECK(C.srq);
    struct mlx5dv_srq dvsrq = {};
    struct mlx5dv_obj dvobj = {};
    dvsrq.comp_mask = MLX5DV_SRQ_MASK_SRQN;   /* without this srqn stays 0 */
    dvobj.srq.in = C.srq; dvobj.srq.out = &dvsrq;
    CHECK(mlx5dv_init_obj(&dvobj, MLX5DV_OBJ_SRQ) == 0);
    C.srqn = dvsrq.srqn;
    CHECK(C.srqn != 0);
}

static void dc_create_dcts(Ctx& C, const Cfg& cfg, int n)
{
    C.dct_scq = ibv_create_cq(C.ibctx, 1024, nullptr, nullptr, 0);
    C.dct_rcq = ibv_create_cq(C.ibctx, 1024, nullptr, nullptr, 0);
    CHECK(C.dct_scq && C.dct_rcq);
    for (int i = 0; i < n; ++i) {
        struct ibv_qp_init_attr_ex ex = {};
        struct mlx5dv_qp_init_attr dv = {};
        dv.comp_mask = MLX5DV_QP_INIT_ATTR_MASK_DC;
        dv.dc_init_attr.dc_type = MLX5DV_DCTYPE_DCT;
        dv.dc_init_attr.dct_access_key = MGDA_DC_ACCESS_KEY;
        ex.pd = C.pd;
        ex.comp_mask = IBV_QP_INIT_ATTR_PD;
        ex.qp_type = IBV_QPT_DRIVER;
        ex.srq = C.srq;
        ex.send_cq = C.dct_scq;
        ex.recv_cq = C.dct_rcq;
        ex.cap.max_send_wr = 1; ex.cap.max_recv_wr = 1;
        ex.cap.max_send_sge = 1; ex.cap.max_recv_sge = 1;
        struct ibv_qp* qp = mlx5dv_create_qp(C.ibctx, &ex, &dv);
        if (!qp) fprintf(stderr, "[mgda] mlx5dv_create_qp(DCT) failed: %s\n", strerror(errno));
        CHECK(qp);
        struct ibv_qp_attr a = {};
        a.qp_state = IBV_QPS_INIT;
        a.pkey_index = 0;
        a.port_num = cfg.port;
        a.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ |
                            IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_ATOMIC;
        CHECK(ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT |
                                    IBV_QP_ACCESS_FLAGS) == 0);
        memset(&a, 0, sizeof a);
        a.qp_state = IBV_QPS_RTR;
        a.path_mtu = IBV_MTU_4096;
        a.min_rnr_timer = 12;
        a.ah_attr.is_global = 0;          /* IB LID routing only (half AV needs this) */
        a.ah_attr.dlid = C.lid;
        a.ah_attr.sl = 0;
        a.ah_attr.src_path_bits = 0;
        a.ah_attr.port_num = cfg.port;
        CHECK(ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                                    IBV_QP_MIN_RNR_TIMER) == 0);
        C.dcts.push_back(qp);
    }
}

/* HCA cap compact_address_vector -> 16 B "half" AV (ds=4) is legal. Same query
 * as NVSHMEM ibgda_create_dct_shared_objects.                              */
#ifndef MLX5_CMD_OP_QUERY_HCA_CAP
#define MLX5_CMD_OP_QUERY_HCA_CAP 0x100
#endif
static int dc_query_half_av(Ctx& C)
{
    uint8_t in[DEVX_ST_SZ_BYTES(query_hca_cap_in)] = {};
    uint8_t out[DEVX_ST_SZ_BYTES(query_hca_cap_out)] = {};
    DEVX_SET(query_hca_cap_in, in, opcode, MLX5_CMD_OP_QUERY_HCA_CAP);
    DEVX_SET(query_hca_cap_in, in, op_mod, 0x1);   /* GENERAL_DEVICE(0)<<1 | GET_CUR(1) */
    if (mlx5dv_devx_general_cmd(C.ibctx, in, sizeof(in), out, sizeof(out))) {
        print_syndrome("QUERY_HCA_CAP", out);
        return 0;
    }
    void* cap = DEVX_ADDR_OF(query_hca_cap_out, out, capability.cmd_hca_cap);
    return (int)DEVX_GET(cmd_hca_cap, cap, compact_address_vector);
}

/* ------------------------- UAR -> GPU mapping ------------------------- */
/* Reproduces NVSHMEM ibgda.cpp: register the page containing reg_addr as
 * I/O memory, get a device pointer, add the intra-page offset.
 * Requires driver PeerMappingOverride=1.                                  */
static CUdeviceptr map_uar_to_gpu(struct mlx5dv_devx_uar* uar)
{
    /* Per-QP UARs can land on an already-registered OS page (BF UARs come in
     * pairs per 4K page); cuMemHostRegister rejects overlap, so dedupe.     */
    static std::map<uintptr_t, CUdeviceptr> reg_cache;
    long psz = sysconf(_SC_PAGESIZE);
    uintptr_t reg  = (uintptr_t)uar->reg_addr;      /* doorbell register VA.
        NVSHMEM writes its 8-byte doorbell to uar->reg_addr directly
        (ibgda.cpp; assumed unchanged across versions).                   */
    uintptr_t page = reg & ~(uintptr_t)(psz - 1);
    auto it = reg_cache.find(page);
    if (it == reg_cache.end()) {
        CUCHECK(cuMemHostRegister((void*)page, psz,
                CU_MEMHOSTREGISTER_IOMEMORY | CU_MEMHOSTREGISTER_DEVICEMAP));
        CUdeviceptr dpage = 0;
        CUCHECK(cuMemHostGetDevicePointer(&dpage, (void*)page, 0));
        it = reg_cache.emplace(page, dpage).first;
    }
    return it->second + (reg - page);
}

/* ------------------------- GPU <-> NIC placement -------------------------
 * Earlier mini-gda runs hard-coded `--dev mlx5_0` while SLURM chose the GPU,
 * so no run recorded which PCIe switch the pair sat on -- a ~2 us
 * sender-side offset between two nodes was never attributable. `--dev auto` picks the mlx5 device whose sysfs PCI
 * path shares the longest prefix with the GPU's, which is what NVSHMEM's and
 * NCCL's topology detection do; the chosen pair goes into every CSV row.
 * An explicit `--dev mlx5_X` still forces a NIC, for the cross-switch cell. */
static std::string pci_realpath(const std::string& p)
{
    char buf[PATH_MAX];
    if (!realpath(p.c_str(), buf)) return std::string();
    return std::string(buf);
}
/* Longest common prefix of two sysfs paths, cut at a '/' boundary. */
static std::string common_pci_prefix(const std::string& a, const std::string& b)
{
    size_t n = std::min(a.size(), b.size()), cut = 0;
    for (size_t i = 0; i < n && a[i] == b[i]; ++i)
        if (a[i] == '/') cut = i;
    return a.substr(0, cut);
}
static std::string gpu_pci_bdf(int dev)
{
    char id[32] = {0};
    if (cudaDeviceGetPCIBusId(id, sizeof id, dev) != cudaSuccess) return std::string();
    for (char* c = id; *c; ++c) *c = (char)tolower((unsigned char)*c);
    return std::string(id);
}
/* Fills nic_bdf and common; returns the device name. */
static std::string pick_nic(const std::string& want, const std::string& gpu_bdf,
                            std::string& nic_bdf, std::string& common)
{
    const std::string gpath = pci_realpath("/sys/bus/pci/devices/" + gpu_bdf);
    int ndev = 0;
    struct ibv_device** devs = ibv_get_device_list(&ndev);
    CHECK(devs && ndev > 0);
    std::string best; size_t bestlen = 0;
    for (int i = 0; i < ndev; ++i) {
        const std::string name = ibv_get_device_name(devs[i]);
        if (want != "auto" && want != name) continue;
        const std::string npath =
            pci_realpath("/sys/class/infiniband/" + name + "/device");
        const std::string bdf = npath.empty() ? std::string()
                              : npath.substr(npath.rfind('/') + 1);
        const std::string c = (gpath.empty() || npath.empty())
                              ? std::string() : common_pci_prefix(gpath, npath);
        if (want != "auto") { nic_bdf = bdf; common = c; best = name; break; }
        if (best.empty() || c.size() > bestlen) {
            best = name; bestlen = c.size(); nic_bdf = bdf; common = c;
        }
    }
    ibv_free_device_list(devs);
    return best;
}

/* ------------------------- main ------------------------- */
int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    int rank, nranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);
    CHECK(nranks == 2);
    Cfg cfg; parse(cfg, argc, argv);
    SeamHost H;                               /* --mode seam (regseam.cuh) */
    for (auto& kv : cfg.seam_opts) CHECK(seam_parse(H, kv.first, kv.second));
    if (cfg.mode == "seam") cfg.qps = H.grid; /* one QP per CTA */
    CHECK(cfg.qps >= 1 && cfg.qps <= (cfg.mode == "seam" ? 4096 : 256));   /* ladder: was 64; only vectors depend on it */
    CHECK(cfg.batch >= 1);
    CHECK(cfg.dcts >= 1 && cfg.dcts <= MGDA_MAX_DCTS);
    CHECK(cfg.submitters >= 1 && cfg.submitters <= 1024);
    CHECK(cfg.ctas >= 1 && cfg.qps % cfg.ctas == 0 && (cfg.ctas == 1 || cfg.packed));
    if (cfg.coalesce) CHECK(cfg.submitters % 32 == 0 && cfg.batch % 32 == 0 && !cfg.packed && !cfg.rr);
    CHECK(cfg.transport == "rc" || cfg.transport == "dc");
    const bool dc = (cfg.transport == "dc");
    if (cfg.rr) CHECK(cfg.qps <= 32 && !dc && cfg.submitters == 1);
    if (cfg.stamp) CHECK(cfg.bytes == 8 && (cfg.mode == "lat" || cfg.mode == "issue" ||
                                            (cfg.mode == "msgrate" && cfg.inline_data)));
    /* --roles swap: rank 1 drives, rank 0 is the target. srun normalises the
     * -w node list, so this is the only way to measure the reverse direction
     * of a pair -- which is what separates a *sender-node* offset from a
     * *path* offset. */
    CHECK(cfg.init_rank == 0 || (cfg.init_rank == 1 && !dc));
    const int  init_rank = cfg.init_rank;
    const bool is_init   = (rank == init_rank);
    if (cfg.mode == "rtt") CHECK(cfg.qps == 1 && cfg.warmup >= 0 && cfg.iters >= 1);

    CUCHECK(cuInit(0));
    CUDACHECK(cudaSetDevice(0));  /* bind via CUDA_VISIBLE_DEVICES in SLURM  */
    CUdevice cudev; CUCHECK(cuDeviceGet(&cudev, 0));
    CUcontext cuctx; CUCHECK(cuDevicePrimaryCtxRetain(&cuctx, cudev));
    CUCHECK(cuCtxSetCurrent(cuctx));

    /* --- placement: which GPU did SLURM give us, and which NIC is nearest --- */
    char g_host[64]; gethostname(g_host, sizeof g_host);
    const std::string gpu_bdf = gpu_pci_bdf(0);
    std::string nic_bdf, pci_common;
    const std::string nic = pick_nic(cfg.dev, gpu_bdf, nic_bdf, pci_common);
    CHECK(!nic.empty());
    cfg.dev = nic;
    fprintf(stderr, "[mgda] host=%s rank=%d gpu=%s nic=%s %s common=%s\n",
            g_host, rank, gpu_bdf.c_str(), nic.c_str(), nic_bdf.c_str(),
            pci_common.empty() ? "(none)" : pci_common.c_str());

    /* --- device open (DEVX) --- */
    Ctx C;
    int ndev = 0;
    struct ibv_device** devs = ibv_get_device_list(&ndev);
    CHECK(devs && ndev > 0);
    struct ibv_device* dev = nullptr;
    for (int i = 0; i < ndev; ++i)
        if (cfg.dev == ibv_get_device_name(devs[i])) { dev = devs[i]; break; }
    CHECK(dev);
    struct mlx5dv_context_attr dvattr = {};
    dvattr.flags = MLX5DV_CONTEXT_FLAGS_DEVX;
    C.ibctx = mlx5dv_open_device(dev, &dvattr);
    CHECK(C.ibctx);
    ibv_free_device_list(devs);

    C.pd = ibv_alloc_pd(C.ibctx);
    CHECK(C.pd);
    /* pdn for the qpc: mlx5dv_init_obj(MLX5DV_OBJ_PD).                     */
    struct mlx5dv_pd dvpd = {};
    struct mlx5dv_obj dvobj = {};
    dvobj.pd.in = C.pd; dvobj.pd.out = &dvpd;
    CHECK(mlx5dv_init_obj(&dvobj, MLX5DV_OBJ_PD) == 0);
    C.pdn = dvpd.pdn;

    struct ibv_port_attr pattr;
    CHECK(ibv_query_port(C.ibctx, cfg.port, &pattr) == 0);
    C.lid = pattr.lid;
    if (cfg.gid_idx >= 0)
        CHECK(ibv_query_gid(C.ibctx, cfg.port, cfg.gid_idx, &C.gid) == 0);
    CHECK(mlx5dv_devx_query_eqn(C.ibctx, 0, &C.eqn) == 0);

    /* --- UAR: the 1b experiment axis --- */
    uint32_t uar_flag = (cfg.uar == "nc") ? MLX5DV_UAR_ALLOC_TYPE_NC
                                          : MLX5DV_UAR_ALLOC_TYPE_BF;
    C.uar = mlx5dv_devx_alloc_uar(C.ibctx, uar_flag);
    if (!C.uar && uar_flag == MLX5DV_UAR_ALLOC_TYPE_BF) {
        fprintf(stderr, "[mgda] BF UAR exhausted, falling back to NC\n");
        cfg.uar = "nc";
        C.uar = mlx5dv_devx_alloc_uar(C.ibctx, MLX5DV_UAR_ALLOC_TYPE_NC);
    }
    CHECK(C.uar);
    C.uar_dev = map_uar_to_gpu(C.uar);

    /* --- data buffer + MR (dma-buf path; peermem is broken on this driver) --- */
    {
        size_t need = std::max<size_t>((size_t)cfg.bytes * 64 * cfg.qps, 1u << 20);
        if (cfg.stamp)                                 /* 4096 stamped slots (per QP in msgrate) */
            need = std::max(need, (size_t)cfg.bytes * MGDA_STAMP_SLOTS *
                                  (cfg.mode == "msgrate" ? (size_t)cfg.qps : 1) + 4096);
        need = std::max(need, (size_t)MGDA_RTT_FLAG_OFF + 4096); /* rtt flag   */
        if (cfg.mode == "seam")                       /* dst region + src region */
            need = std::max(need, 2 * seam_region_bytes(H.grid, seam_max_bytes(H)));
        C.data_sz = round_up(need, (size_t)g_psz);
    }
    CUdeviceptr data_raw = 0;
    C.data = gpu_alloc_aligned(C.data_sz, &data_raw);
    /* Rank 0 (initiator) fills its source buffer with a recognisable pattern and
     * rank 1 (target) zeroes its buffer, so the post-run target probe can tell
     * "payload landed" from "nothing was written". With both sides zeroed the
     * probe is vacuous -- it cannot distinguish a working RDMA WRITE from a WQE
     * the NIC completed without moving any bytes. */
    CUCHECK(cuMemsetD32(C.data, is_init ? 0xA5A5A5A5u : 0u, C.data_sz / 4));
    /* --stamp on, pointer payload: the local slot the WQE names must carry a
     * value that identifies the slot, otherwise the target-side check cannot
     * tell a write that landed in the wrong slot from one that landed right.
     * (The inline path carries the iteration number itself and additionally
     * detects a replayed WQE; the pointer path cannot -- a stale WQE re-reads
     * the current contents of its local slot. Documented in the analysis.) */
    if (cfg.stamp && is_init && !(cfg.inline_data && cfg.bytes <= 12)) {
        std::vector<uint64_t> pre(MGDA_STAMP_SLOTS);
        for (uint32_t i = 0; i < MGDA_STAMP_SLOTS; ++i) pre[i] = MGDA_STAMP_MAGIC | i;
        CHECK(cfg.bytes == 8);
        CUCHECK(cuMemcpyHtoD(C.data, pre.data(), sizeof(uint64_t) * MGDA_STAMP_SLOTS));
    }
    /* rtt: both ranks poll a flag the peer's NIC writes; it must start below 1. */
    if (cfg.mode == "rtt")
        CUCHECK(cuMemsetD32(C.data + MGDA_RTT_FLAG_OFF, 0u, 4));
    {
        const uint32_t acc = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                             IBV_ACCESS_REMOTE_READ;
        int fd = gpu_dmabuf_fd(C.data, C.data_sz);
        /* ibv_reg_dmabuf_mr(pd, offset_in_dmabuf, length, iova, fd, access).
         * iova = the GPU VA, so remote raddr arithmetic stays in GPU-VA terms. */
        C.mr = ibv_reg_dmabuf_mr(C.pd, 0, C.data_sz, (uint64_t)C.data, fd, acc);
        if (!C.mr) fprintf(stderr, "[mgda] ibv_reg_dmabuf_mr failed: %s\n", strerror(errno));
        close(fd);
    }
    CHECK(C.mr);

    /* --- QPs + wire-up --- */
    std::vector<QpRes> qres;
    std::vector<Wire> mine(cfg.qps), theirs(cfg.qps);
    DcWire dcw = {};
    std::vector<mgda_av_t> hav;
    if (!dc) {
        qres.resize(cfg.qps);
        for (int i = 0; i < cfg.qps; ++i) {
            create_qp(C, cfg, qres[i], false);
            qp_rst2init(C, cfg, qres[i], false);
            mine[i] = Wire{ qres[i].qpn, (uint32_t)(0x1000 + i), C.mr->rkey,
                            C.lid, (uint64_t)C.data, {} };
            if (cfg.gid_idx >= 0) memcpy(mine[i].gid, C.gid.raw, 16);
        }
        MPI_Sendrecv(mine.data(),   sizeof(Wire) * cfg.qps, MPI_BYTE, 1 - rank, 7,
                     theirs.data(), sizeof(Wire) * cfg.qps, MPI_BYTE, 1 - rank, 7,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        for (int i = 0; i < cfg.qps; ++i) {
            qp_init2rtr(C, cfg, qres[i], theirs[i]);
            qp_rtr2rts(C, cfg, qres[i], mine[i].psn);
        }
    } else {
        /* DC: rank 1 = DCTs (target), rank 0 = DCIs (initiator). */
        CHECK(cfg.gid_idx < 0);      /* half AV = LID routing; RoCE needs full AV + GRH */
        dc_create_srq(C);
        if (rank == 1) {
            dc_create_dcts(C, cfg, cfg.dcts);
            dcw.ndct = cfg.dcts; dcw.lid = C.lid; dcw.rkey = C.mr->rkey;
            dcw.raddr = (uint64_t)C.data; dcw.dc_key = MGDA_DC_ACCESS_KEY;
            for (int i = 0; i < cfg.dcts; ++i) dcw.dctn[i] = C.dcts[i]->qp_num;
            MPI_Send(&dcw, sizeof dcw, MPI_BYTE, 0, 8, MPI_COMM_WORLD);
        } else {
            MPI_Recv(&dcw, sizeof dcw, MPI_BYTE, 1, 8, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            C.half_av = dc_query_half_av(C);
            fprintf(stderr, "[mgda] DC: %u DCTs on target lid %u, half_av=%d\n",
                    dcw.ndct, dcw.lid, C.half_av);
            qres.resize(cfg.qps);
            for (int i = 0; i < cfg.qps; ++i) {
                create_qp(C, cfg, qres[i], true);
                qp_rst2init(C, cfg, qres[i], true);
                dci_init2rtr(C, cfg, qres[i]);
                qp_rtr2rts(C, cfg, qres[i], 0x1000 + i);
            }
            /* AV table, pre-swapped for the WQE. NVSHMEM ibgda_get_device_dct:
             * dqp_dct = htobe32(((half_av ? 0 : 1) << 31) | dctn). */
            hav.resize(dcw.ndct);
            for (uint32_t i = 0; i < dcw.ndct; ++i) {
                hav[i].dc_key = htobe64(dcw.dc_key);
                hav[i].dqp_dct = htobe32(((C.half_av ? 0u : 1u) << 31) | dcw.dctn[i]);
                hav[i].stat_rate_sl = 0;
                hav[i].fl_mlid = 0;
                hav[i].rlid = htobe16(dcw.lid);
            }
        }
    }
    MPI_Barrier(MPI_COMM_WORLD);

    /* --- device-side QP array (initiator; target builds none in DC mode) --- */
    const int nq = (int)qres.size();
    std::vector<mgda_qp_t> hqp(nq);
    mgda_av_t* dav = nullptr;
    if (dc && is_init) {
        CUDACHECK(cudaMalloc(&dav, sizeof(mgda_av_t) * hav.size()));
        CUDACHECK(cudaMemcpy(dav, hav.data(), sizeof(mgda_av_t) * hav.size(),
                             cudaMemcpyHostToDevice));
    }
    for (int i = 0; i < nq; ++i) {
        hqp[i].sq_ring  = (uint8_t*)qres[i].sq_buf;
        hqp[i].dbrec    = (uint32_t*)qres[i].db_buf;         /* +0            */
        hqp[i].cq_dbrec = (uint32_t*)(qres[i].db_buf + 64);  /* +64           */
        if (qres[i].uar && !qres[i].uar_dev)
            qres[i].uar_dev = map_uar_to_gpu(qres[i].uar);
        hqp[i].db_reg   = (uint64_t*)(qres[i].uar_dev ? qres[i].uar_dev : C.uar_dev);
        hqp[i].cq_ring  = (uint8_t*)qres[i].cq_buf;
        hqp[i].qpn      = qres[i].qpn;
        hqp[i].lkey     = C.mr->lkey;
        hqp[i].rkey     = dc ? dcw.rkey  : theirs[i].rkey;
        hqp[i].laddr    = (uint64_t)C.data;
        hqp[i].raddr    = dc ? dcw.raddr : theirs[i].raddr;
        hqp[i].sq_pi    = 0;
        hqp[i].cq_ci    = 0;
        hqp[i].is_dc    = dc ? 1 : 0;
        hqp[i].half_av  = C.half_av;
        hqp[i].ndct     = dc ? (int)dcw.ndct : 1;
        hqp[i].av       = dav;
    }
    mgda_qp_t* dqp = nullptr;
    if (nq) {
        CUDACHECK(cudaMalloc(&dqp, sizeof(mgda_qp_t) * nq));
        CUDACHECK(cudaMemcpy(dqp, hqp.data(), sizeof(mgda_qp_t) * nq,
                             cudaMemcpyHostToDevice));
    }

    int* derr; CUDACHECK(cudaMalloc(&derr, sizeof(int)));
    CUDACHECK(cudaMemset(derr, 0, sizeof(int)));

    /* SM clock the timed region actually ran at (see g_mgda_clk). */
    auto sm_mhz = [&]() -> double {
        uint64_t clk[2] = {0, 0};
        CUDACHECK(cudaMemcpyFromSymbol(clk, g_mgda_clk, sizeof(clk)));
        return clk[1] ? (double)clk[0] * 1000.0 / (double)clk[1] : 0.0;
    };
    /* Common tail columns. */
    char tail[128];
    snprintf(tail, sizeof tail, "%s,%d,%d,%d,%d", cfg.transport.c_str(),
             dc ? (int)dcw.ndct : 0, cfg.submitters, (int)MGDA_DB_ORDER, (int)MGDA_POLL_ORDER);

#ifdef SEAM_V2
    /* --- seam v2 (sec432/seamv2.cuh) --- */
    if (cfg.mode == "seam") {
        CHECK(!dc);
        static char btag[64];
#ifdef MGDA_DBREC_PLAIN
        snprintf(btag, sizeof btag, "o%dp%dd-%s", (int)MGDA_DB_ORDER, (int)MGDA_POLL_ORDER, SEAM_OPT_TAG);
#else
        snprintf(btag, sizeof btag, "o%dp%d-%s", (int)MGDA_DB_ORDER, (int)MGDA_POLL_ORDER, SEAM_OPT_TAG);
#endif
        H.impl = "minigda"; H.build = btag; H.driver = is_init ? 1 : 0;
        H.notes = "qp_per_cta;signaled_every_wqe;uar=" + cfg.uar + ";sqloc=" + cfg.sqloc +
                  ";nic=" + nic + ";gpu=" + gpu_bdf;
        const size_t region = seam_region_bytes_host(H);
        CHECK(2 * region <= C.data_sz);
        CUCHECK(cuMemsetD8(C.data, 0, C.data_sz));         /* both ranks: clean slots */
        SeamNet net{}; net.qps = dqp; net.src_off = region; net.bytes = 8; net.stride = 64;
        H.barrier = [&]() { CUDACHECK(cudaDeviceSynchronize()); MPI_Barrier(MPI_COMM_WORLD); };
        H.allreduce_min = [&](int v) { int o = v; MPI_Allreduce(&v, &o, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD); return o; };
        H.allgather_u64 = [&](const uint64_t* in, uint64_t* o, int n) {
            MPI_Allgather(in, n, MPI_UINT64_T, o, n, MPI_UINT64_T, MPI_COMM_WORLD);
        };
        H.set_cell = [&](int, int) {};
        auto drain_check = [&]() {
            int herr = 0; CUDACHECK(cudaMemcpy(&herr, derr, sizeof(int), cudaMemcpyDeviceToHost));
            if (herr) { fprintf(stderr, "[mgda] seam drain error rc=%d\n", herr); MPI_Abort(MPI_COMM_WORLD, 4); }
        };
        H.drain_launch = [&]() { k_seam_drain_mgda<<<H.grid, 1>>>(dqp, derr); };
        H.drain_finish = [&]() { CUDACHECK(cudaDeviceSynchronize()); CUDACHECK(cudaGetLastError()); drain_check(); };
        H.stamp_src = [&](uint32_t s, int bytes, int reps, int nev) {
            seam2_fill_src((void*)(C.data + region), H.grid, bytes, reps, nev, s);
        };
        H.check_dst = [&](uint32_t s, int bytes, int reps, int nev, long long* b, long long* p, long long* c) {
            seam2_check_dst((void*)C.data, H.grid, bytes, reps, nev, s, b, p, c);
        };
        H.iters_bound = [&](int nev, int) { return nev ? (int)(MGDA_SQ_SLOTS / 2 / nev) : H.iters; };
        std::vector<uint32_t> pi_prev(H.grid, 0);
        std::vector<mgda_qp_t> hq(H.grid);
        std::vector<uint64_t> hres(2 * H.grid);
        uint32_t* d_from; CUDACHECK(cudaMalloc(&d_from, sizeof(uint32_t) * H.grid));
        uint64_t* d_res;  CUDACHECK(cudaMalloc(&d_res, sizeof(uint64_t) * 2 * H.grid));
        long long posted_cum = 0, ok_cum = 0, bad_cum = 0;
        H.acct = [&]() {
            CUDACHECK(cudaDeviceSynchronize());
            CUDACHECK(cudaMemcpy(d_from, pi_prev.data(), sizeof(uint32_t) * H.grid, cudaMemcpyHostToDevice));
            k_seam2_audit_mgda<<<H.grid, 1>>>(dqp, d_from, d_res);
            CUDACHECK(cudaDeviceSynchronize());
            CUDACHECK(cudaMemcpy(hq.data(), dqp, sizeof(mgda_qp_t) * H.grid, cudaMemcpyDeviceToHost));
            CUDACHECK(cudaMemcpy(hres.data(), d_res, sizeof(uint64_t) * 2 * H.grid, cudaMemcpyDeviceToHost));
            for (int q = 0; q < H.grid; ++q) {
                posted_cum += (uint32_t)(hq[q].sq_pi - pi_prev[q]);
                ok_cum += (long long)hres[2 * q];
                bad_cum += (long long)hres[2 * q + 1];
                pi_prev[q] = hq[q].sq_pi;
            }
            SeamAcct A; A.posted = posted_cum; A.completed = ok_cum; A.errors = bad_cum;
            return A;
        };
        if (H.pc) {
            H.pc_src = (uint64_t*)(C.data + region); H.pc_dst = (uint64_t*)C.data;
            H.pc_drain = [&]() {
                k_seam_drain_mgda<<<H.grid, 1>>>(dqp, derr);
                CUDACHECK(cudaDeviceSynchronize()); CUDACHECK(cudaGetLastError()); drain_check();
            };
            seam2_pc_run<8>(H, net, rank, stdout);
        } else {
            std::vector<SeamKern2> K = SEAM2_KERNS;
            seam2_run(H, K, net, stdout);
        }
    }
#else
    /* --- seam (regseam.cuh) --- */
    if (cfg.mode == "seam") {
        CHECK(!dc);
        static char btag[64];
#ifdef MGDA_DBREC_PLAIN
        snprintf(btag, sizeof btag, "o%dp%dd", (int)MGDA_DB_ORDER, (int)MGDA_POLL_ORDER);
#else
        snprintf(btag, sizeof btag, "o%dp%d", (int)MGDA_DB_ORDER, (int)MGDA_POLL_ORDER);
#endif
        H.impl = "minigda"; H.build = btag; H.driver = is_init ? 1 : 0;
        H.notes = "qp_per_cta;signaled_every_wqe;uar=" + cfg.uar + ";sqloc=" + cfg.sqloc +
                  ";nic=" + nic + ";gpu=" + gpu_bdf;
        const size_t region = seam_region_bytes(H.grid, seam_max_bytes(H));
        CHECK(2 * region <= C.data_sz);
        CUCHECK(cuMemsetD8(C.data, 0, C.data_sz));         /* both ranks: clean slots */
        SeamNet net{}; net.qps = dqp; net.src_off = region; net.bytes = 8; net.stride = 64;
        H.barrier = [&]() { CUDACHECK(cudaDeviceSynchronize()); MPI_Barrier(MPI_COMM_WORLD); };
        H.allreduce_min = [&](int v) { int o = v; MPI_Allreduce(&v, &o, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD); return o; };
        H.set_cell = [&](int bytes, int) { net.bytes = bytes; net.stride = seam_stride(bytes); };
        H.drain = [&]() {
            CUDACHECK(cudaMemset(derr, 0, sizeof(int)));
            k_seam_drain_mgda<<<H.grid, 1>>>(dqp, derr);
            CUDACHECK(cudaDeviceSynchronize());
            int herr = 0; CUDACHECK(cudaMemcpy(&herr, derr, sizeof(int), cudaMemcpyDeviceToHost));
            if (herr) { fprintf(stderr, "[mgda] seam drain error rc=%d\n", herr); MPI_Abort(MPI_COMM_WORLD, 4); }
        };
        H.stamp_src = [&](uint64_t s, int bytes) { seam_fill_src((void*)(C.data + region), H.grid, bytes, s); };
        H.check_dst = [&](uint64_t s, int bytes, int nev) {
            const long bad = seam_count_bad((void*)C.data, H.grid, nev, bytes, s);
            if (bad) fprintf(stderr, "[mgda] seam VALIDATE bytes=%d mismatched=%ld\n", bytes, bad);
            return bad == 0 ? 1 : 0;
        };
        H.iters_bound = [&](int nev, int) { return nev ? (int)(MGDA_SQ_SLOTS / 2 / nev) : H.iters; };
        std::vector<SeamKern> K = SEAM_ALL_KERNS;
        seam_run(H, K, net, stdout);
    }
#endif /* SEAM_V2 */
    else if (cfg.mode == "rtt") {
        CHECK(!dc);                       /* the responder needs its own QP   */
        char host[64]; gethostname(host, sizeof host);
        const int total = cfg.warmup + cfg.iters;
        mgda_sample* ds = nullptr;
        uint64_t* dflag; CUDACHECK(cudaMalloc(&dflag, sizeof(uint64_t)));
        CUDACHECK(cudaMemset(dflag, 0, sizeof(uint64_t)));
        if (is_init) CUDACHECK(cudaMalloc(&ds, sizeof(mgda_sample) * cfg.iters));
        MPI_Barrier(MPI_COMM_WORLD);
        if (is_init) k_mgda_rtt_init<<<1, 1>>>(dqp, total, cfg.warmup, ds, dflag, derr);
        else           k_mgda_rtt_resp<<<1, 1>>>(dqp, total, cfg.resp_delay_ns, dflag, derr);
        CUDACHECK(cudaDeviceSynchronize());
        int herr = 0; CUDACHECK(cudaMemcpy(&herr, derr, sizeof(int), cudaMemcpyDeviceToHost));
        uint64_t hflag = 0;
        CUDACHECK(cudaMemcpy(&hflag, dflag, sizeof(uint64_t), cudaMemcpyDeviceToHost));
        /* G3 hygiene: the flag must have advanced exactly warmup+iters times.
         * A short count means a reply was lost or the spin limit fired.      */
        fprintf(stderr, "[mgda] RTT host=%s rank=%d flag=%llu expect=%d err=%d "
                        "resp_delay_ns=%llu\n", host, rank,
                (unsigned long long)hflag, total, herr,
                (unsigned long long)cfg.resp_delay_ns);
        if (is_init) {
            std::vector<mgda_sample> hs(cfg.iters);
            CUDACHECK(cudaMemcpy(hs.data(), ds, sizeof(mgda_sample) * cfg.iters,
                                 cudaMemcpyDeviceToHost));
            fprintf(stderr, "[mgda] sm_mhz=%.1f\n", sm_mhz());
            printf("impl,host,mode,uar,fence,sqloc,inline,bytes,iter,dev_ns,wqe_ctr,spins,"
                   "transport,dcts,submitters,db_order,poll_order,sm_mhz,gpu_bdf,nic\n");
            for (int i = 0; i < cfg.iters; ++i)
                printf("minigda,%s,rtt,%s,%d,%s,%d,%d,%d,%llu,%u,%u,%s,%.1f,%s,%s\n", host,
                       cfg.uar.c_str(), MGDA_FENCE, cfg.sqloc.c_str(),
                       1, 8, i, (unsigned long long)(hs[i].t1 - hs[i].t0),
                       hs[i].wqe_ctr, hs[i].spins, tail, sm_mhz(),
                       gpu_bdf.c_str(), nic.c_str());
        }
        MPI_Barrier(MPI_COMM_WORLD);
    } else if (is_init) {
        char host[64]; gethostname(host, sizeof host);
        if (cfg.mode == "lat" || cfg.mode == "issue") {
            const bool issue = (cfg.mode == "issue");
            const int stamp = cfg.stamp ? 1 : 0;
            mgda_sample* ds; CUDACHECK(cudaMalloc(&ds, sizeof(mgda_sample) * cfg.iters));
            uint64_t* dst = nullptr;
            if (cfg.stages && !issue) CUDACHECK(cudaMalloc(&dst, sizeof(uint64_t) * 5 * cfg.iters));
            /* warmup */
            if (issue) k_mgda_issue<<<1, 1>>>(dqp, cfg.bytes, cfg.warmup, cfg.inline_data, ds, derr, stamp);
            else       k_mgda_lat<<<1, 1>>>(dqp, cfg.bytes, cfg.warmup, cfg.inline_data, ds, nullptr, derr, stamp);
            CUDACHECK(cudaDeviceSynchronize());
            if (issue) k_mgda_issue<<<1, 1>>>(dqp, cfg.bytes, cfg.iters, cfg.inline_data, ds, derr, stamp);
            else       k_mgda_lat<<<1, 1>>>(dqp, cfg.bytes, cfg.iters, cfg.inline_data, ds, dst, derr, stamp);
            CUDACHECK(cudaDeviceSynchronize());
            int herr = 0; CUDACHECK(cudaMemcpy(&herr, derr, sizeof(int), cudaMemcpyDeviceToHost));
            if (herr) fprintf(stderr, "[mgda] kernel error rc=%d (CQE err or timeout)\n", herr);
            std::vector<mgda_sample> hs(cfg.iters);
            CUDACHECK(cudaMemcpy(hs.data(), ds, sizeof(mgda_sample) * cfg.iters,
                                 cudaMemcpyDeviceToHost));
            fprintf(stderr, "[mgda] sm_mhz=%.1f\n", sm_mhz());
            printf("impl,host,mode,uar,fence,sqloc,inline,bytes,iter,dev_ns,wqe_ctr,spins,"
                   "transport,dcts,submitters,db_order,poll_order,sm_mhz,gpu_bdf,nic\n");
            for (int i = 0; i < cfg.iters; ++i)
                printf("minigda,%s,%s,%s,%d,%s,%d,%d,%d,%llu,%u,%u,%s,%.1f,%s,%s\n", host,
                       cfg.mode.c_str(), cfg.uar.c_str(), MGDA_FENCE, cfg.sqloc.c_str(),
                       (int)cfg.inline_data, cfg.bytes, i,
                       (unsigned long long)(hs[i].t1 - hs[i].t0),
                       hs[i].wqe_ctr, hs[i].spins, tail, sm_mhz(),
                       gpu_bdf.c_str(), nic.c_str());
            if (cfg.stages && !issue) {
                std::vector<uint64_t> st(5 * cfg.iters);
                CUDACHECK(cudaMemcpy(st.data(), dst, sizeof(uint64_t) * 5 * cfg.iters,
                                     cudaMemcpyDeviceToHost));
                /* --stages-file: a CSV of its own, so the per-iteration stage
                 * rows stop being an unparsed 20k-line stderr blob.          */
                FILE* sf = cfg.stages_file.empty() ? stderr
                                                   : fopen(cfg.stages_file.c_str(), "w");
                if (!sf) { perror("[mgda] stages-file"); sf = stderr; }
                /* stage_wait_ns keeps its meaning (doorbell -> wait returned);
                 * and is split into stage_seen_ns = doorbell -> first
                 * valid CQE observed, stage_retire_ns = that -> CQ dbrec stored. */
                fprintf(sf, "impl,host,db_order,poll_order,inline,bytes,iter,"
                            "stage_wqe_ns,stage_db_ns,stage_wait_ns,stage_seen_ns,stage_retire_ns\n");
                for (int i = 0; i < cfg.iters; ++i)
                    fprintf(sf, "minigda,%s,%d,%d,%d,%d,%d,%llu,%llu,%llu,%llu,%llu\n", host,
                        (int)MGDA_DB_ORDER, (int)MGDA_POLL_ORDER,
                        (int)cfg.inline_data, cfg.bytes, i,
                        (unsigned long long)(st[5*i+1] - st[5*i+0]),
                        (unsigned long long)(st[5*i+2] - st[5*i+1]),
                        (unsigned long long)(st[5*i+4] - st[5*i+2]),
                        (unsigned long long)(st[5*i+3] - st[5*i+2]),
                        (unsigned long long)(st[5*i+4] - st[5*i+3]));
                if (sf != stderr) fclose(sf);
            }
        } else if (cfg.mode == "msgrate") {
            const int nct = cfg.rr ? 1 : cfg.qps;
            uint64_t* dns; CUDACHECK(cudaMalloc(&dns, sizeof(uint64_t) * nct));
            { int st = cfg.stamp ? 1 : 0; CUDACHECK(cudaMemcpyToSymbol(g_mgda_stamp_rate, &st, sizeof(int))); }
            auto run = [&](int posts) {
                if (cfg.rr)
                    k_mgda_msgrate_rr<<<1, 1>>>(dqp, cfg.qps, cfg.bytes, posts,
                                                cfg.inline_data, dns, derr);
                else if (cfg.packed)
                    k_mgda_msgrate_packed<<<cfg.ctas, cfg.qps / cfg.ctas>>>(dqp, cfg.qps / cfg.ctas, cfg.bytes, posts,
                                                cfg.batch, cfg.inline_data, dns, derr);
                else if (cfg.coalesce)
                    k_mgda_msgrate_warp<<<cfg.qps, cfg.submitters>>>(dqp, cfg.bytes,
                                                posts / cfg.submitters, cfg.batch, cfg.inline_data, dns, derr);
                else if (cfg.submitters > 1)
                    k_mgda_msgrate_multi<<<cfg.qps, cfg.submitters>>>(dqp, cfg.bytes,
                                                posts / cfg.submitters, cfg.batch, cfg.inline_data, dns, derr);
                else
                    k_mgda_msgrate<<<cfg.qps, 32>>>(dqp, cfg.bytes, posts, cfg.batch,
                                                cfg.inline_data, dns, derr);
                CUDACHECK(cudaDeviceSynchronize());
            };
            run(4096 < cfg.submitters * 4 ? cfg.submitters * 4 : 4096);   /* warmup */
            run(cfg.posts);
            int herr = 0; CUDACHECK(cudaMemcpy(&herr, derr, sizeof(int), cudaMemcpyDeviceToHost));
            if (herr) fprintf(stderr, "[mgda] kernel error rc=%d\n", herr);
            std::vector<uint64_t> hns(nct);
            CUDACHECK(cudaMemcpy(hns.data(), dns, sizeof(uint64_t) * nct,
                                 cudaMemcpyDeviceToHost));
            uint64_t maxns = *std::max_element(hns.begin(), hns.end());
            /* total WQEs: rr = posts (one CTA); multi = qps * S * (posts/S);
             * plain = posts per CTA * qps. */
            double total = cfg.rr ? (double)cfg.posts
                         : (cfg.submitters > 1 || cfg.coalesce) ? (double)cfg.qps * cfg.submitters * (cfg.posts / cfg.submitters)
                         : (double)cfg.posts * cfg.qps;
            double mops = total / (double)maxns * 1e3;
            printf("impl,host,mode,uar,fence,sqloc,inline,bytes,qps,posts,batch,elapsed_ns,mops,sm_mhz,"
                   "transport,dcts,submitters,db_order,poll_order,gpu_bdf,nic\n");
            printf("minigda,%s,msgrate%s,%s,%d,%s,%d,%d,%d,%d,%d,%llu,%.3f,%.1f,%s,%s,%s\n", host,
                   cfg.rr ? "_rr" : cfg.packed ? "_packed" : cfg.coalesce ? "_warp" : cfg.submitters > 1 ? "_multi" : "",
                   cfg.uar.c_str(), MGDA_FENCE, cfg.sqloc.c_str(),
                   (int)cfg.inline_data, cfg.bytes, cfg.qps, (int)total, cfg.batch,
                   (unsigned long long)maxns, mops, sm_mhz(), tail,
                   gpu_bdf.c_str(), nic.c_str());
        } else {
            fprintf(stderr, "unknown mode %s\n", cfg.mode.c_str());
            MPI_Abort(MPI_COMM_WORLD, 2);
        }
    }
    MPI_Barrier(MPI_COMM_WORLD);

    if (!is_init && cfg.mode != "rtt" && cfg.mode != "seam") {
        /* Correctness probe on the target.
         *
         * v2 (--stamp off): lat/issue write offset 0 only, always the same
         * constant, so the probe can only answer "did anything land". It
         * cannot see a lost write after the first, nor a stale WQE replayed
         * from the ring writing the same constant to the same slot.
         *
         * --stamp on: iteration i wrote mgda_stamp_val(i) into slot
         * i % MGDA_STAMP_SLOTS, so every slot must hold the *last* stamp that
         * targeted it. A replay (older stamp), a lost write (older stamp),
         * and a misdirected write (wrong slot) all mismatch. With a pointer
         * payload the slot carries its own index instead (a replay re-reads
         * the current local slot, so only loss/misdirection is detectable). */
        long bad = 0;
        int nslots;
        uint64_t first = 0;
        if (cfg.stamp && cfg.mode == "msgrate") {
            /* per QP: posts_q WQEs numbered 0..posts_q-1 hit slot q*4096 + k%4096 */
            const int nq = cfg.qps;
            std::vector<long> pq(nq, 0);
            if (cfg.rr) for (int q = 0; q < nq; ++q) pq[q] = cfg.posts / nq + (q < cfg.posts % nq ? 1 : 0);
            else if (cfg.submitters > 1 || cfg.coalesce) for (int q = 0; q < nq; ++q) pq[q] = (long)cfg.submitters * (cfg.posts / cfg.submitters);
            else for (int q = 0; q < nq; ++q) pq[q] = cfg.posts;
            std::vector<uint64_t> h((size_t)MGDA_STAMP_SLOTS * nq);
            CUCHECK(cuMemcpyDtoH(h.data(), C.data, sizeof(uint64_t) * h.size()));
            nslots = 0;
            for (int q = 0; q < nq; ++q) {
                long ns = std::min<long>(MGDA_STAMP_SLOTS, pq[q]); nslots += (int)ns;
                for (long sl = 0; sl < ns; ++sl) {
                    uint64_t last = (uint64_t)sl + (uint64_t)((pq[q] - 1 - sl) / (long)MGDA_STAMP_SLOTS) * MGDA_STAMP_SLOTS;
                    if (h[(size_t)q * MGDA_STAMP_SLOTS + sl] != mgda_stamp_val(last)) ++bad;
                }
            }
            first = h[0];
        } else if (cfg.stamp) {
            const int iters = cfg.iters;
            nslots = (int)std::min<uint32_t>(MGDA_STAMP_SLOTS, (uint32_t)std::max(iters, 0));
            std::vector<uint64_t> h(nslots);
            CUCHECK(cuMemcpyDtoH(h.data(), C.data, sizeof(uint64_t) * nslots));
            const bool inl = (cfg.inline_data && cfg.bytes <= 12);
            for (int sl = 0; sl < nslots; ++sl) {
                /* last i < iters with i % MGDA_STAMP_SLOTS == sl */
                uint64_t last = (uint64_t)sl +
                    (uint64_t)((iters - 1 - sl) / (int)MGDA_STAMP_SLOTS) * MGDA_STAMP_SLOTS;
                uint64_t want = mgda_stamp_val(inl ? last : (uint64_t)sl);
                if (h[sl] != want) ++bad;
            }
            first = nslots ? h[0] : 0;
        } else {
            nslots = (cfg.mode == "msgrate") ? 64 : 1;
            std::vector<uint8_t> h((size_t)nslots * cfg.bytes);
            CUCHECK(cuMemcpyDtoH(h.data(), C.data, h.size()));
            uint64_t inl_lat = 0x1122334455667788ull, inl_rate = 0xdeadbeefcafef00dull;
            const uint8_t* inl = (const uint8_t*)((cfg.mode == "msgrate") ? &inl_rate : &inl_lat);
            for (int sl = 0; sl < nslots; ++sl)
                for (int b = 0; b < cfg.bytes; ++b) {
                    uint8_t want = (cfg.inline_data && cfg.bytes <= 12) ? inl[b] : 0xA5;
                    if (h[(size_t)sl * cfg.bytes + b] != want) ++bad;
                }
            first = *(uint64_t*)h.data();
        }
        fprintf(stderr, "[mgda] VALIDATE mode=%s stamp=%d slots=%d bytes=%d mismatched=%ld "
                        "first-qword=0x%016llx\n",
                cfg.mode.c_str(), (int)cfg.stamp, nslots, cfg.bytes, bad,
                (unsigned long long)first);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    /* teardown (reverse order; QPs are process-scoped -- NIC recovers on exit
     * even after a hang, which is the recovery story for weak-ordering runs). */
    for (auto& q : qres) {
        if (q.qp_obj) mlx5dv_devx_obj_destroy(q.qp_obj);
        if (q.cq_obj) mlx5dv_devx_obj_destroy(q.cq_obj);
        if (q.sq_umem) mlx5dv_devx_umem_dereg(q.sq_umem);
        if (q.cq_umem) mlx5dv_devx_umem_dereg(q.cq_umem);
        if (q.db_umem) mlx5dv_devx_umem_dereg(q.db_umem);
    }
    for (auto* q : C.dcts) ibv_destroy_qp(q);
    if (C.dct_scq) ibv_destroy_cq(C.dct_scq);
    if (C.dct_rcq) ibv_destroy_cq(C.dct_rcq);
    if (C.srq) ibv_destroy_srq(C.srq);
    ibv_dereg_mr(C.mr);
    mlx5dv_devx_free_uar(C.uar);
    ibv_dealloc_pd(C.pd);
    ibv_close_device(C.ibctx);
    MPI_Finalize();
    return 0;
}
