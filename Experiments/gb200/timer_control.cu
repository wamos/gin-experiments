// Lower-bound back-to-back globaltimer-read control, not a latency correction.
#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct Sample {
    uint64_t t0_ns;
    uint64_t t1_ns;
};

struct Calibration {
    uint64_t cycles_begin, cycles_end;
    uint64_t ns_begin, ns_end;
};

// Keep this identical to mp_gtime_ns() in mini_proxy/mproxy_device.cuh.
__device__ __forceinline__ uint64_t timer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

__device__ __forceinline__ uint64_t sm_cycles() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) :: "memory");
    return t;
}

__global__ void collect_timer_control(Sample* samples, int count, Calibration* calibration) {
    if (blockIdx.x || threadIdx.x) return;
    const uint64_t cycles_begin = sm_cycles();
    const uint64_t ns_begin = timer_ns();
#pragma unroll 1
    for (int i = 0; i < count; ++i) {
        const uint64_t t0 = timer_ns();
        const uint64_t t1 = timer_ns();
        samples[i] = {t0, t1};
    }
    const uint64_t cycles_end = sm_cycles();
    const uint64_t ns_end = timer_ns();
    *calibration = {cycles_begin, cycles_end, ns_begin, ns_end};
}

static void cuda_check(cudaError_t result, const char* operation) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
}

#define CUDA_CHECK(call) cuda_check((call), #call)

template <class T> struct DeviceAllocation {
    T* ptr = nullptr;
    ~DeviceAllocation() { if (ptr) cudaFree(ptr); }
};

static int parse_integer(const char* text, const char* option, int minimum) {
    char* end = nullptr;
    errno = 0;
    const long value = std::strtol(text, &end, 10);
    if (errno || !*text || *end || value < minimum || value > INT_MAX)
        throw std::runtime_error(std::string("invalid ") + option + ": " + text);
    return static_cast<int>(value);
}

// Empirical nearest-rank quantile, retaining zero-valued samples.
static uint64_t quantile(const std::vector<uint64_t>& sorted, double probability) {
    const size_t rank = static_cast<size_t>(std::ceil(probability * sorted.size()));
    return sorted[std::max<size_t>(1, rank) - 1];
}

int main(int argc, char** argv) {
    try {
        int iters = 10000, warmup = 1000, device = 0;
        std::string dump = "timer-control.csv";
        for (int i = 1; i < argc; ++i) {
            const std::string arg(argv[i]);
            if (arg == "--help") {
                std::printf("Usage: %s [--iters 10000] [--warmup 1000] [--device 0] "
                            "[--dump timer-control.csv]\n"
                            "The raw CSV is created exclusively; existing paths are rejected.\n"
                            "CUDA_VISIBLE_DEVICES determines logical device numbering.\n", argv[0]);
                return 0;
            }
            if (arg != "--iters" && arg != "--warmup" && arg != "--device" && arg != "--dump")
                throw std::runtime_error("unknown option: " + arg);
            if (++i == argc) throw std::runtime_error("missing value for " + arg);
            if (arg == "--iters") iters = parse_integer(argv[i], "--iters", 1);
            if (arg == "--warmup") warmup = parse_integer(argv[i], "--warmup", 0);
            if (arg == "--device") device = parse_integer(argv[i], "--device", 0);
            if (arg == "--dump") dump = argv[i];
        }

        // Reserve the path before touching CUDA. Three repetitions need three paths.
        std::unique_ptr<FILE, decltype(&std::fclose)> output(std::fopen(dump.c_str(), "wx"), &std::fclose);
        if (!output) throw std::runtime_error("create raw CSV " + dump + ": " + std::strerror(errno));

        CUDA_CHECK(cudaSetDevice(device));
        cudaDeviceProp properties{};
        CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
        char pci_bus_id[32] = {};
        CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), device));
        int driver_version = 0, runtime_version = 0;
        CUDA_CHECK(cudaDriverGetVersion(&driver_version));
        CUDA_CHECK(cudaRuntimeGetVersion(&runtime_version));

        DeviceAllocation<Sample> device_samples;
        DeviceAllocation<Calibration> device_calibration;
        const size_t allocation_count = static_cast<size_t>(std::max(iters, warmup));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_samples.ptr), allocation_count * sizeof(Sample)));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_calibration.ptr), sizeof(Calibration)));
        if (warmup) {
            collect_timer_control<<<1, 1>>>(device_samples.ptr, warmup, device_calibration.ptr);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        collect_timer_control<<<1, 1>>>(device_samples.ptr, iters, device_calibration.ptr);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<Sample> samples(static_cast<size_t>(iters));
        Calibration calibration{};
        CUDA_CHECK(cudaMemcpy(samples.data(), device_samples.ptr, samples.size() * sizeof(Sample), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&calibration, device_calibration.ptr, sizeof(calibration), cudaMemcpyDeviceToHost));

        std::vector<uint64_t> deltas;
        deltas.reserve(samples.size());
        size_t zeros = 0, backwards = 0;
        long double sum = 0;
        if (std::fprintf(output.get(), "sample,t0_ns,t1_ns,delta_ns\n") < 0)
            throw std::runtime_error("write raw CSV header failed");
        for (size_t i = 0; i < samples.size(); ++i) {
            const Sample& s = samples[i];
            const uint64_t delta = s.t1_ns - s.t0_ns;
            backwards += s.t1_ns < s.t0_ns;
            zeros += delta == 0;
            sum += delta;
            deltas.push_back(delta);
            if (std::fprintf(output.get(), "%zu,%llu,%llu,%llu\n", i,
                             static_cast<unsigned long long>(s.t0_ns),
                             static_cast<unsigned long long>(s.t1_ns),
                             static_cast<unsigned long long>(delta)) < 0)
                throw std::runtime_error("write raw CSV sample failed");
        }
        if (std::fclose(output.release()) != 0) throw std::runtime_error("close raw CSV failed");
        if (backwards) throw std::runtime_error("globaltimer went backwards; inspect retained raw CSV");
        if (calibration.ns_end <= calibration.ns_begin || calibration.cycles_end <= calibration.cycles_begin)
            throw std::runtime_error("invalid SM-clock calibration interval; inspect retained raw CSV");
        std::sort(deltas.begin(), deltas.end());
        const uint64_t elapsed_ns = calibration.ns_end - calibration.ns_begin;
        const uint64_t elapsed_cycles = calibration.cycles_end - calibration.cycles_begin;
        const double effective_sm_mhz = 1000.0 * static_cast<double>(elapsed_cycles) / elapsed_ns;

        std::printf("CONTROL semantics=back_to_back_globaltimer_reads_lower_bound samples=%d warmup=%d "
                    "blocks=1 threads=1 raw_csv=%s\n", iters, warmup, dump.c_str());
        std::printf("DEVICE logical=%d name=\"%s\" pci_bus_id=%s cc=%d.%d uuid=", device, properties.name,
                    pci_bus_id, properties.major, properties.minor);
        for (unsigned char b : properties.uuid.bytes) std::printf("%02x", static_cast<unsigned int>(b));
        std::printf(" driver_version=%d runtime_version=%d\n", driver_version, runtime_version);
        std::printf("CALIBRATION method=clock64_over_globaltimer_measured_loop cycles=%llu elapsed_ns=%llu "
                    "effective_sm_mhz=%.6f\n", static_cast<unsigned long long>(elapsed_cycles),
                    static_cast<unsigned long long>(elapsed_ns), effective_sm_mhz);
        std::printf("DELTA_NS quantile=nearest_rank samples=%zu zeros=%zu backwards=%zu min=%llu "
                    "p10=%llu p50=%llu p90=%llu p99=%llu p999=%llu max=%llu mean=%.6Lf\n",
                    deltas.size(), zeros, backwards,
                    static_cast<unsigned long long>(deltas.front()),
                    static_cast<unsigned long long>(quantile(deltas, 0.10)),
                    static_cast<unsigned long long>(quantile(deltas, 0.50)),
                    static_cast<unsigned long long>(quantile(deltas, 0.90)),
                    static_cast<unsigned long long>(quantile(deltas, 0.99)),
                    static_cast<unsigned long long>(quantile(deltas, 0.999)),
                    static_cast<unsigned long long>(deltas.back()), sum / deltas.size());
        std::printf("COMPLETE samples_written=%zu\n", samples.size());
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "timer_control: %s\n", error.what());
        return 1;
    }
}
