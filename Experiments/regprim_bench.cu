/* regprim_bench -- per-primitive resident footprint, by implementation.
 *
 * One minimal kernel per communication primitive. These kernels are never
 * launched with live traffic: the numbers of record are the linked-binary
 * resource usage (capture_static.sh: cuobjdump -res-usage) and the runtime
 * cudaFuncGetAttributes cross-check (--attrs mode, 1 process, no network
 * init). Each kernel calls its primitive unconditionally so nothing is
 * dead-code-eliminated; k_base is the empty-kernel baseline the deltas are
 * taken against.
 *
 * Implementations (one binary each, see build_regcost.sh):
 *   IMPL_NVSHMEM  public API: put, put_signal, signal_wait, qp_quiet
 *                 (3.5.19+; REGPRIM_NO_QPQUIET drops it for builds where the
 *                 remote transport is absent), pe_quiet
 *   IMPL_MGDA     mini-gda header: put (WQE+doorbell), put_cqe (put + CQ wait)
 *   IMPL_DEEPEP   DeepEP's vendored legacy ibgda_device.cuh (NVSHMEM 3.4.5
 *                 internals): put_warp, amo_add, qp_quiet
 *   IMPL_GIN      NCCL GIN device API: put, put_signal, signal_wait,
 *                 flush (per-(peer,ctx) completion), put_counter
 */
#include <cstdio>
#include <cstring>
#include <unistd.h>
#include <cuda_runtime.h>

#ifndef BUILD_TAG
#define BUILD_TAG "untagged"
#endif

#define CUDACHECK(x)                                                           \
    do {                                                                       \
        cudaError_t e = (x);                                                   \
        if (e != cudaSuccess) {                                                \
            fprintf(stderr, "[regprim] CUDA %s:%d %s -> %s\n", __FILE__,       \
                    __LINE__, #x, cudaGetErrorString(e));                      \
            return 1;                                                          \
        }                                                                      \
    } while (0)

__global__ void k_base(float *out)
{
    out[blockIdx.x * blockDim.x + threadIdx.x] = 1.f;
}

/* ------------------------------------------------------------------ */
#if defined(IMPL_NVSHMEM)
#include <nvshmem.h>
#include <nvshmemx.h>
#define IMPL_NAME "nvshmem"

__global__ void k_put(char *dst, char *src, int bytes, int pe)
{
    nvshmem_putmem_nbi(dst, src, bytes, pe);
}
__global__ void k_put_signal(char *dst, char *src, int bytes, uint64_t *sig,
                             uint64_t v, int pe)
{
    nvshmem_putmem_signal_nbi(dst, src, bytes, sig, v, NVSHMEM_SIGNAL_SET, pe);
}
__global__ void k_signal_wait(uint64_t *sig, uint64_t v, float *out)
{
    out[0] = (float)nvshmem_signal_wait_until(sig, NVSHMEM_CMP_EQ, v);
}
#ifndef REGPRIM_NO_QPQUIET
__global__ void k_qp_quiet(int pe, nvshmemx_qp_handle_t *h, int n)
{
    nvshmemx_qp_quiet(pe, h, n);
}
#endif
__global__ void k_pe_quiet() { nvshmem_quiet(); }

/* ------------------------------------------------------------------ */
#elif defined(IMPL_MGDA)
#include "mgda_device.cuh"
#define IMPL_NAME "mgda"

__global__ void k_put(mgda_qp_t *qps, int bytes)
{
    mgda_qp_t *qp = &qps[blockIdx.x];
    uint32_t pi = qp->sq_pi, idx = pi;
    pi += mgda_nbb(qp);
    mgda_write_wqe(qp, idx, bytes, 0, 0, true, 0);
    mgda_ring(qp, pi, idx, 0);
    qp->sq_pi = pi;
}
__global__ void k_put_cqe(mgda_qp_t *qps, int bytes, int *err)
{
    mgda_qp_t *qp = &qps[blockIdx.x];
    uint32_t pi = qp->sq_pi, idx = pi;
    pi += mgda_nbb(qp);
    mgda_write_wqe(qp, idx, bytes, 0, 0, true, 0);
    mgda_ring(qp, pi, idx, 0);
    uint32_t ci = qp->cq_ci;
    *err = mgda_wait_cqe(qp, ci);
    qp->sq_pi = pi;
    qp->cq_ci = ci + 1;
}

/* ------------------------------------------------------------------ */
#elif defined(IMPL_DEEPEP)
/* DeepEP's vendored device path (NVSHMEM 3.4.5-era internals). The header
 * hides device symbols behind __CUDA_ARCH__, hence the guards (see
 * Experiments/README.md on ibgda_bench_int345). */
#include "compiled.cuh" /* LEGACY_* constants utils.cuh expects */
#include "ibgda_device.cuh"
using namespace deep_ep::legacy;
#define IMPL_NAME "deepep"

__global__ void k_put_warp(uint64_t rptr, uint64_t lptr, int bytes, int pe,
                           int qp_id)
{
#ifdef __CUDA_ARCH__
    nvshmemi_ibgda_put_nbi_warp(rptr, lptr, bytes, pe, qp_id,
                                (int)(threadIdx.x % 32), 0);
#endif
}
__global__ void k_amo_add(void *rptr, int v, int pe, int qp_id)
{
#ifdef __CUDA_ARCH__
    nvshmemi_ibgda_amo_nonfetch_add(rptr, v, pe, qp_id);
#endif
}
__global__ void k_qp_quiet(int pe, int qp_id)
{
#ifdef __CUDA_ARCH__
    nvshmemi_ibgda_quiet(pe, qp_id);
#endif
}

/* ------------------------------------------------------------------ */
#elif defined(IMPL_GIN)
#include <nccl.h>
#include <nccl_device.h>
#define IMPL_NAME "gin"

static const ncclGinSignal_t SIG = 0;
static const ncclGinCounter_t CTR = 0;

__global__ void k_put(struct ncclDevComm dc, ncclWindow_t win, int peer,
                      int bytes)
{
    ncclGin gin{dc, 0, NCCL_GIN_RESOURCE_SHARING_THREAD};
    ncclTeam world = ncclTeamWorld(dc);
    gin.put(world, peer, win, 0, win, 4096, (size_t)bytes, ncclGin_None{},
            ncclGin_None{}, ncclCoopThread{});
}
__global__ void k_put_signal(struct ncclDevComm dc, ncclWindow_t win, int peer)
{
    ncclGin gin{dc, 0, NCCL_GIN_RESOURCE_SHARING_THREAD};
    ncclTeam world = ncclTeamWorld(dc);
    gin.putValue<uint64_t>(world, peer, win, 0, 1ull,
                           ncclGin_WeakSignalInc{SIG}, ncclCoopThread{});
}
__global__ void k_signal_wait(struct ncclDevComm dc, uint64_t v)
{
    ncclGin gin{dc, 0, NCCL_GIN_RESOURCE_SHARING_THREAD};
    gin.waitSignal(ncclCoopThread{}, SIG, v);
}
__global__ void k_flush(struct ncclDevComm dc, int peer)
{
    ncclGin gin{dc, 0, NCCL_GIN_RESOURCE_SHARING_THREAD};
    ncclTeam world = ncclTeamWorld(dc);
    ncclGinRequest_t req;
    gin.flushAsync(world, peer, &req, ncclCoopThread{});
    gin.wait(req, ncclCoopThread{});
}
__global__ void k_put_counter(struct ncclDevComm dc, ncclWindow_t win, int peer,
                              int bytes, uint64_t v)
{
    ncclGin gin{dc, 0, NCCL_GIN_RESOURCE_SHARING_THREAD};
    ncclTeam world = ncclTeamWorld(dc);
    gin.put(world, peer, win, 0, win, 4096, (size_t)bytes, ncclGin_None{},
            ncclGin_WeakCounterInc{CTR}, ncclCoopThread{});
    gin.waitCounter(ncclCoopThread{}, CTR, v);
}
#else
#error "define IMPL_NVSHMEM, IMPL_MGDA, IMPL_DEEPEP, or IMPL_GIN"
#endif

/* ------------------------------------------------------------------ */
int main()
{
    struct Row {
        const char *prim;
        const void *fn;
    } rows[] = {
        {"base", (const void *)k_base},
#if defined(IMPL_NVSHMEM)
        {"put", (const void *)k_put},
        {"put_signal", (const void *)k_put_signal},
        {"signal_wait", (const void *)k_signal_wait},
#ifndef REGPRIM_NO_QPQUIET
        {"qp_quiet", (const void *)k_qp_quiet},
#endif
        {"pe_quiet", (const void *)k_pe_quiet},
#elif defined(IMPL_MGDA)
        {"put", (const void *)k_put},
        {"put_cqe", (const void *)k_put_cqe},
#elif defined(IMPL_DEEPEP)
        {"put_warp", (const void *)k_put_warp},
        {"amo_add", (const void *)k_amo_add},
        {"qp_quiet", (const void *)k_qp_quiet},
#elif defined(IMPL_GIN)
        {"put", (const void *)k_put},
        {"put_signal", (const void *)k_put_signal},
        {"signal_wait", (const void *)k_signal_wait},
        {"flush", (const void *)k_flush},
        {"put_counter", (const void *)k_put_counter},
#endif
    };
    char host[64];
    gethostname(host, sizeof host);
    printf("prim,impl,build,host,primitive,regs,lmem_bytes,smem_bytes,"
           "blocks_theor_256\n");
    for (auto &r : rows) {
        cudaFuncAttributes fa;
        CUDACHECK(cudaFuncGetAttributes(&fa, r.fn));
        int bl = 0;
        CUDACHECK(
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bl, r.fn, 256, 0));
        printf("prim,%s,%s,%s,%s,%d,%zu,%zu,%d\n", IMPL_NAME, BUILD_TAG, host,
               r.prim, fa.numRegs, fa.localSizeBytes, fa.sharedSizeBytes, bl);
    }
    fflush(stdout);
    return 0;
}
