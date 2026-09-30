/* Axis 5b -- what GPU-initiated networking costs the compute kernel.
 *
 * IBGDA's device path is header-inlined: calling nvshmem_putmem_nbi from a
 * kernel pulls WQE construction, the QP-mapping lookup, the reservation atomic
 * and the doorbell sequence into that kernel's register allocation. That cost
 * is paid by every thread of the kernel whether or not the put executes, which
 * is invisible in any point-to-point benchmark but real for a fused
 * compute+communicate kernel of the kind EP libraries write.
 *
 * Three variants of the same stream triad:
 *   plain   triad only
 *   armed   triad + an IBGDA put behind a runtime-false branch. The put never
 *           executes, so any difference is purely register pressure/occupancy.
 *   live    triad + one real put per CTA, the realistic fused kernel
 *
 * Reported: ptxas register counts (build-time, see the Makefile rule),
 * cudaOccupancyMaxActiveBlocksPerMultiprocessor, and triad wall time.
 */
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>
#include <mpi.h>
#include <cuda_runtime.h>
#include <nvshmem.h>
#include <nvshmemx.h>

#define CUDACHECK(x)                                                             \
    do {                                                                         \
        cudaError_t e = (x);                                                     \
        if (e != cudaSuccess) {                                                  \
            fprintf(stderr, "[occ] CUDA %s:%d %s -> %s\n", __FILE__, __LINE__,   \
                    #x, cudaGetErrorString(e));                                  \
            MPI_Abort(MPI_COMM_WORLD, 1);                                        \
        }                                                                        \
    } while (0)

#define TPB 256

__global__ void k_triad_plain(float *c, const float *a, const float *b, float s, size_t n)
{
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x)
        c[i] = a[i] + s * b[i];
}

/* `never` is a runtime value the compiler cannot fold, so the put's code and
 * its register footprint stay in the kernel while never running. */
__global__ void k_triad_armed(float *c, const float *a, const float *b, float s, size_t n,
                              char *rdst, char *rsrc, int bytes, int peer, int never)
{
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x)
        c[i] = a[i] + s * b[i];
    if (never) {
        nvshmem_putmem_nbi(rdst + blockIdx.x * 128, rsrc + blockIdx.x * 128, bytes, peer);
        nvshmem_quiet();
    }
}

__global__ void k_triad_live(float *c, const float *a, const float *b, float s, size_t n,
                             char *rdst, char *rsrc, int bytes, int peer)
{
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x)
        c[i] = a[i] + s * b[i];
    if (threadIdx.x == 0)
        nvshmem_putmem_nbi(rdst + blockIdx.x * 128, rsrc + blockIdx.x * 128, bytes, peer);
    __syncthreads();
    if (threadIdx.x == 0) nvshmem_quiet();
}

int main(int argc, char **argv)
{
    size_t n = 1 << 26;          /* 64 Mi elements -> 768 MB of traffic */
    int iters = 20, bytes = 8;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { return std::string(argv[++i]); };
        if      (a == "--n")     n = strtoull(nx().c_str(), nullptr, 0);
        else if (a == "--iters") iters = atoi(nx().c_str());
        else if (a == "--bytes") bytes = atoi(nx().c_str());
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }

    MPI_Init(&argc, &argv);
    MPI_Comm shmcomm; int local_rank = 0, ndev = 0;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shmcomm);
    MPI_Comm_rank(shmcomm, &local_rank);
    CUDACHECK(cudaGetDeviceCount(&ndev));
    CUDACHECK(cudaSetDevice(ndev > 0 ? local_rank % ndev : 0));
    MPI_Comm comm = MPI_COMM_WORLD;
    nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
    attr.mpi_comm = &comm;
    nvshmemx_init_attr(NVSHMEMX_INIT_WITH_MPI_COMM, &attr);
    int mype = nvshmem_my_pe(), npes = nvshmem_n_pes();
    if (npes < 2) { if (!mype) fprintf(stderr, "need >= 2 PEs\n"); nvshmem_finalize(); MPI_Finalize(); return 1; }
    int peer = (mype + 1) % npes;

    int nsm = 0;
    CUDACHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
    int grid = nsm * 4;

    float *a, *b, *c;
    CUDACHECK(cudaMalloc(&a, n * sizeof(float)));
    CUDACHECK(cudaMalloc(&b, n * sizeof(float)));
    CUDACHECK(cudaMalloc(&c, n * sizeof(float)));
    CUDACHECK(cudaMemset(a, 0, n * sizeof(float)));
    CUDACHECK(cudaMemset(b, 0, n * sizeof(float)));
    size_t rheap = (size_t)grid * 128 + 4096;
    char *rdst = (char *)nvshmem_malloc(rheap);
    char *rsrc = (char *)nvshmem_malloc(rheap);
    if (!rdst || !rsrc) { fprintf(stderr, "nvshmem_malloc failed\n"); nvshmem_global_exit(1); }
    CUDACHECK(cudaMemset(rdst, 0, rheap));
    CUDACHECK(cudaMemset(rsrc, 0xA5, rheap));

    cudaEvent_t e0, e1;
    CUDACHECK(cudaEventCreate(&e0)); CUDACHECK(cudaEventCreate(&e1));
    char host[64]; gethostname(host, sizeof host);

    struct Row { const char *name; int regs, blocks; float ms; };
    Row rows[3] = {{"plain", 0, 0, 0}, {"armed", 0, 0, 0}, {"live", 0, 0, 0}};

    cudaFuncAttributes fa;
    CUDACHECK(cudaFuncGetAttributes(&fa, (const void *)k_triad_plain)); rows[0].regs = fa.numRegs;
    CUDACHECK(cudaFuncGetAttributes(&fa, (const void *)k_triad_armed)); rows[1].regs = fa.numRegs;
    CUDACHECK(cudaFuncGetAttributes(&fa, (const void *)k_triad_live));  rows[2].regs = fa.numRegs;
    CUDACHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&rows[0].blocks, (const void *)k_triad_plain, TPB, 0));
    CUDACHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&rows[1].blocks, (const void *)k_triad_armed, TPB, 0));
    CUDACHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&rows[2].blocks, (const void *)k_triad_live,  TPB, 0));

    /* Occupancy across block sizes. At 256 threads an SM's 64 warp slots bind
     * before its 65536 registers do, so the register cost is invisible there;
     * whether it costs occupancy at all depends on the block shape, and a
     * single block size would answer that question misleadingly. */
    if (mype == 0) {
        const void *ks[3] = {(const void *)k_triad_plain, (const void *)k_triad_armed,
                             (const void *)k_triad_live};
        printf("occupancy,host,threads_per_block,plain_blocks,armed_blocks,live_blocks,"
               "plain_warp_occ,armed_warp_occ,live_warp_occ\n");
        for (int tpb : {64, 128, 256, 512, 1024}) {
            int bl[3];
            for (int k = 0; k < 3; ++k)
                CUDACHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bl[k], ks[k], tpb, 0));
            printf("occupancy,%s,%d,%d,%d,%d,%.3f,%.3f,%.3f\n", host, tpb, bl[0], bl[1], bl[2],
                   bl[0] * tpb / 2048.0, bl[1] * tpb / 2048.0, bl[2] * tpb / 2048.0);
        }
    }

    const int driver = (mype % 2 == 0);
    for (int v = 0; v < 3; ++v) {
        nvshmem_barrier_all();
        if (!driver) continue;
        auto run = [&](int it) {
            for (int i = 0; i < it; ++i) {
                if (v == 0)      k_triad_plain<<<grid, TPB>>>(c, a, b, 2.0f, n);
                else if (v == 1) k_triad_armed<<<grid, TPB>>>(c, a, b, 2.0f, n, rdst, rsrc, bytes, peer, 0);
                else             k_triad_live<<<grid, TPB>>>(c, a, b, 2.0f, n, rdst, rsrc, bytes, peer);
            }
        };
        run(3); CUDACHECK(cudaDeviceSynchronize());
        CUDACHECK(cudaEventRecord(e0));
        run(iters);
        CUDACHECK(cudaEventRecord(e1));
        CUDACHECK(cudaDeviceSynchronize());
        CUDACHECK(cudaEventElapsedTime(&rows[v].ms, e0, e1));
        rows[v].ms /= iters;
    }
    nvshmem_barrier_all();

    if (driver) {
        printf("variant,host,regs,max_blocks_per_sm,triad_ms,gbps\n");
        for (int v = 0; v < 3; ++v)
            printf("%s,%s,%d,%d,%.4f,%.2f\n", rows[v].name, host, rows[v].regs,
                   rows[v].blocks, rows[v].ms,
                   rows[v].ms > 0 ? 3.0 * n * sizeof(float) / (rows[v].ms * 1e6) : 0.0);
        fflush(stdout);
    }
    nvshmem_barrier_all();
    nvshmem_free(rdst); nvshmem_free(rsrc);
    nvshmem_finalize();
    MPI_Finalize();
    return 0;
}
