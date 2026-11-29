#include "cuda_kernels.cuh"

#include <cuda_runtime.h>
#include <iomanip>
#include <iostream>
#include <vector>

int main() {
    using namespace accel;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        std::cerr << "No CUDA device available.\n";
        return 1;
    }
    std::cout << "GPU: " << prop.name << " | SMs=" << prop.multiProcessorCount << "\n";

    constexpr std::size_t N = 16 * 1024 * 1024;
    float *dx = nullptr, *dy = nullptr;
    cudaMalloc(&dx, N * sizeof(float));
    cudaMalloc(&dy, N * sizeof(float));
    cudaMemset(dx, 0, N * sizeof(float));

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    // Warmup
    cuda_lab::launch_vec_axpb_float4(dx, dy, 1.5f, 0.25f, N);
    cudaDeviceSynchronize();

    cudaEventRecord(ev0);
    for (int it = 0; it < 20; ++it) {
        cuda_lab::launch_vec_axpb_float4(dx, dy, 1.5f, 0.25f, N);
    }
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);

    float total_ms = 0.0f;
    cudaEventElapsedTime(&total_ms, ev0, ev1);
    const double avg_ms = total_ms / 20.0;
    const double gbps = (2.0 * N * sizeof(float) / (avg_ms * 1e-3)) / 1e9;
    std::cout << std::fixed << std::setprecision(2)
              << "vec_axpb_float4 (64MB R+W): " << avg_ms << " ms | Effective BW=" << gbps
              << " GB/s\n";

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(dx);
    cudaFree(dy);
    return 0;
}
