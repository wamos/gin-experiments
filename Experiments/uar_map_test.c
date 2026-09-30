/* Does mapping a NIC UAR (doorbell BAR page) into the GPU address space work
 * WITHOUT NVreg_RegistryDwords="PeerMappingOverride=1;"?  This is the exact
 * sequence NVSHMEM's ibgda.cpp and mini-gda's map_uar_to_gpu() perform:
 *   mlx5dv_devx_alloc_uar -> cuMemHostRegister(IOMEMORY|DEVICEMAP)
 *   -> cuMemHostGetDevicePointer.
 * Registration is where the peer-mapping permission is enforced.
 *
 * Build:  gcc -O2 -o uar_map_test uar_map_test.c \
 *             -I/usr/local/cuda/include -libverbs -lmlx5 -lcuda
 * Run:    ./uar_map_test [mlx5_N]     (exit 0 = mapping works, 2 = regkey needed)
 *
 * Result on the GCP A4 B200 node, driver 590.48.01 open kernel module:
 * FAILED ("operation not permitted") -> PeerMappingOverride=1 is
 * still required there even though dma-buf GPU-memory registration works.   */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <unistd.h>
#include <stdint.h>
#include <infiniband/verbs.h>
#include <infiniband/mlx5dv.h>
#include <cuda.h>

int main(int argc, char **argv)
{
    const char *devname = argc > 1 ? argv[1] : "mlx5_0";
    int n = 0;
    struct ibv_device **list = ibv_get_device_list(&n);
    struct ibv_device *dev = NULL;
    for (int i = 0; i < n; i++)
        if (!strcmp(ibv_get_device_name(list[i]), devname)) dev = list[i];
    if (!dev) { fprintf(stderr, "device %s not found\n", devname); return 1; }

    struct mlx5dv_context_attr attr = { .flags = MLX5DV_CONTEXT_FLAGS_DEVX };
    struct ibv_context *ctx = mlx5dv_open_device(dev, &attr);
    if (!ctx) { fprintf(stderr, "mlx5dv_open_device(DEVX): %s\n", strerror(errno)); return 1; }
    printf("DEVX context on %s: OK\n", devname);

    struct mlx5dv_devx_uar *uar = mlx5dv_devx_alloc_uar(ctx, MLX5DV_UAR_ALLOC_TYPE_BF);
    const char *uartype = "BF";
    if (!uar) {
        fprintf(stderr, "BF UAR alloc failed (%s), trying NC\n", strerror(errno));
        uar = mlx5dv_devx_alloc_uar(ctx, MLX5DV_UAR_ALLOC_TYPE_NC);
        uartype = "NC";
    }
    if (!uar) { fprintf(stderr, "NC UAR alloc failed too: %s\n", strerror(errno)); return 1; }
    printf("UAR alloc (%s): OK  page_id=%u reg_addr=%p\n", uartype, uar->page_id, uar->reg_addr);

    CUresult r; const char *es = "?";
    if ((r = cuInit(0))) { cuGetErrorString(r, &es); fprintf(stderr, "cuInit: %s\n", es); return 1; }
    CUdevice cd; cuDeviceGet(&cd, 0);
    CUcontext cc; cuDevicePrimaryCtxRetain(&cc, cd); cuCtxSetCurrent(cc);

    long psz = sysconf(_SC_PAGESIZE);
    uintptr_t reg = (uintptr_t)uar->reg_addr, page = reg & ~(uintptr_t)(psz - 1);
    r = cuMemHostRegister((void *)page, psz,
                          CU_MEMHOSTREGISTER_IOMEMORY | CU_MEMHOSTREGISTER_DEVICEMAP);
    if (r) {
        cuGetErrorString(r, &es);
        printf("RESULT: cuMemHostRegister(IOMEMORY) FAILED: %s\n", es);
        printf("        -> PeerMappingOverride=1 IS still required on this driver\n");
        return 2;
    }
    CUdeviceptr dp = 0;
    r = cuMemHostGetDevicePointer(&dp, (void *)page, 0);
    if (r) {
        cuGetErrorString(r, &es);
        printf("RESULT: cuMemHostGetDevicePointer FAILED: %s\n", es);
        return 3;
    }
    printf("RESULT: UAR page mapped into GPU address space OK (device ptr %p)\n", (void *)dp);
    printf("        -> PeerMappingOverride NOT required on this driver/stack\n");
    cuMemHostUnregister((void *)page);
    mlx5dv_devx_free_uar(uar);
    ibv_close_device(ctx);
    return 0;
}
