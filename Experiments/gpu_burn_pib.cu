// gpu_burn_pib.cu -- warm ONE node's GPU without network traffic, using the same
// dependent FMA chain across every SM as ibgda_bench.cu's k_boost (--boost-ms), for --ms milliseconds.
// Prints the measured effective SM clock (clock64 over globaltimer) of thread 0.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

__device__ __forceinline__ uint64_t timer_ns() {
    uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t;
}
__device__ __forceinline__ uint64_t sm_cycles() {
    uint64_t t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) :: "memory"); return t;
}
__global__ void k_burn(uint64_t ns, float *sink, uint64_t *cal) {
    float a = threadIdx.x * 1.0001f, b = 1.000001f;
    const int first = !blockIdx.x && !threadIdx.x;
    uint64_t c0 = first ? sm_cycles() : 0;
    uint64_t t0 = timer_ns();
    while (timer_ns() - t0 < ns)
        for (int i = 0; i < 4096; ++i) a = a * b + 1.0f;
    if (first) { cal[0] = sm_cycles() - c0; cal[1] = timer_ns() - t0; }
    if (a == 12345.678f) sink[0] = a;   /* never true; defeats DCE */
}

int main(int argc, char **argv) {
    long ms = 20000;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ms" && i + 1 < argc) ms = std::atol(argv[++i]);
        else { std::fprintf(stderr, "usage: %s [--ms 20000]\n", argv[0]); return 2; }
    }
    if (cudaSetDevice(0) != cudaSuccess) { std::fprintf(stderr, "cudaSetDevice failed\n"); return 1; }
    int nsm = 0;
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0);
    float *sink = nullptr; uint64_t *cal = nullptr;
    if (cudaMallocManaged(&sink, sizeof(float)) != cudaSuccess || cudaMallocManaged(&cal, 2 * sizeof(uint64_t)) != cudaSuccess) {
        std::fprintf(stderr, "alloc failed\n"); return 1;
    }
    char bdf[32] = {}; cudaDeviceGetPCIBusId(bdf, sizeof bdf, 0);
    k_burn<<<nsm * 2, 256>>>((uint64_t)ms * 1000000ull, sink, cal);
    if (cudaDeviceSynchronize() != cudaSuccess) { std::fprintf(stderr, "sync failed: %s\n", cudaGetErrorString(cudaGetLastError())); return 1; }
    std::printf("BURN gpu=%s sms=%d ms=%ld effective_sm_mhz=%.1f\n", bdf, nsm, ms, 1000.0 * (double)cal[0] / (double)cal[1]);
    return 0;
}
