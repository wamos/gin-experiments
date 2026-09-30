// ladder_smid_probe.cu -- records the ACTUAL SM placement of a launch geometry.
//
// The ladder cells vary the SM placement of a fixed 64-QP set. mgda_bench has no %smid
// instrumentation and must not be modified (its numbers are the measurement), so this standalone probe launches the same grid geometry as a ladder cell and
// reports which SM each block landed on. It is run adjacent to the cell, never inside its timed
// path, so it answers "do C CTAs occupy C distinct SMs on this GPU" without perturbing the cell.
//
//   smid_probe <ctas> <threads_per_cta> [reps]
//   -> smid_probe,<ctas>,<tpb>,<rep>,<distinct_sms>,<smid list ';' separated>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <vector>
#include <cuda_runtime.h>

__global__ void k_smid(unsigned *out)
{
    if (threadIdx.x == 0) {
        unsigned s;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
        out[blockIdx.x] = s;
    }
}

int main(int argc, char **argv)
{
    const int ctas = argc > 1 ? atoi(argv[1]) : 1;
    const int tpb  = argc > 2 ? atoi(argv[2]) : 1;
    const int reps = argc > 3 ? atoi(argv[3]) : 3;
    unsigned *d = nullptr;
    if (cudaMalloc(&d, sizeof(unsigned) * ctas) != cudaSuccess) { fprintf(stderr, "cudaMalloc failed\n"); return 1; }
    std::vector<unsigned> h(ctas);
    for (int r = 1; r <= reps; ++r) {
        cudaMemset(d, 0xff, sizeof(unsigned) * ctas);
        k_smid<<<ctas, tpb>>>(d);
        if (cudaDeviceSynchronize() != cudaSuccess) { fprintf(stderr, "launch failed\n"); return 2; }
        cudaMemcpy(h.data(), d, sizeof(unsigned) * ctas, cudaMemcpyDeviceToHost);
        std::set<unsigned> u(h.begin(), h.end());
        printf("smid_probe,%d,%d,%d,%zu,", ctas, tpb, r, u.size());
        for (int i = 0; i < ctas; ++i) printf("%s%u", i ? ";" : "", h[i]);
        printf("\n");
        fflush(stdout);
    }
    cudaFree(d);
    return 0;
}
