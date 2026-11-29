#include "cuda_kernels.cuh"
#include "accel/core/cpu_gemm.hpp"
#include "accel/core/types.hpp"
#include "accel/sim/quant_eval.hpp"
#include "accel/tensor/dispatcher.hpp"

#include <cuda_runtime.h>
#include <iostream>
#include <random>
#include <vector>

int main() {
    using namespace accel;

    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::cerr << "No CUDA device detected on this machine.\n";
        return 1;
    }

    // 1. Verify Tiled GEMM vs CPU reference on non-divisible dims
    const std::size_t M = 63, K = 37, N = 49;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> a(M * K), b(K * N), c_cpu(M * N), c_gpu(M * N);
    for (float &v : a) v = dist(rng);
    for (float &v : b) v = dist(rng);
    gemm_packed_4x4(a, b, c_cpu, M, K, N);

    float *da = nullptr, *db = nullptr, *dc = nullptr;
    cudaMalloc(&da, a.size() * sizeof(float));
    cudaMalloc(&db, b.size() * sizeof(float));
    cudaMalloc(&dc, c_gpu.size() * sizeof(float));
    cudaMemcpy(da, a.data(), a.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(db, b.data(), b.size() * sizeof(float), cudaMemcpyHostToDevice);

    cuda_lab::launch_tiled_gemm(da, db, dc, M, K, N);
    cudaDeviceSynchronize();
    cudaMemcpy(c_gpu.data(), dc, c_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);

    for (std::size_t i = 0; i < M * N; ++i) {
        expect(approx_equal(c_gpu[i], c_cpu[i], 1e-3, 1e-4), "CUDA GEMM vs CPU mismatch");
    }
    cudaFree(da);
    cudaFree(db);
    cudaFree(dc);

    // 2. Verify Weight-Only INT8 GEMV vs CPU reference
    const std::size_t GK = 256, GN = 128, GS = 32;
    std::vector<float> x(GK), w_nk(GN * GK), y_cpu(GN), y_gpu(GN);
    for (float &v : x) v = dist(rng);
    for (float &v : w_nk) v = dist(rng);
    auto q_w = quantize_sym_i8(w_nk, GS);
    linear_weight_only_i8(x, q_w, y_cpu, 1, GK, GN);

    float *dx = nullptr, *ds = nullptr, *dy = nullptr;
    std::int8_t *dw = nullptr;
    cudaMalloc(&dx, x.size() * sizeof(float));
    cudaMalloc(&dw, q_w.data.size() * sizeof(std::int8_t));
    cudaMalloc(&ds, q_w.group_scales.size() * sizeof(float));
    cudaMalloc(&dy, y_gpu.size() * sizeof(float));
    cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dw, q_w.data.data(), q_w.data.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(ds, q_w.group_scales.data(), q_w.group_scales.size() * sizeof(float),
               cudaMemcpyHostToDevice);

    cuda_lab::launch_dequant_gemv_i8(dx, dw, ds, dy, GK, GN, GS);
    cudaDeviceSynchronize();
    cudaMemcpy(y_gpu.data(), dy, y_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);

    for (std::size_t i = 0; i < GN; ++i) {
        expect(approx_equal(y_gpu[i], y_cpu[i], 1e-3, 1e-4), "CUDA INT8 GEMV vs CPU mismatch");
    }
    cudaFree(dx);
    cudaFree(dw);
    cudaFree(ds);
    cudaFree(dy);

    std::cout << "[M10] Real CUDA Tiled GEMM & Weight-Only INT8 GEMV passed!\n";
    return 0;
}
