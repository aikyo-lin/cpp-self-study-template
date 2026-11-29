#pragma once

#include <cstddef>
#include <cstdint>

namespace accel::cuda_lab {

// 1. Coalesced vectorized (float4) scale-add: y[i] = alpha * x[i] + beta
void launch_vec_axpb_float4(const float *d_x, float *d_y, float alpha, float beta,
                            std::size_t n);

// 2. Fused Online Softmax (per row: [rows, cols]) using Warp Shuffle reductions
void launch_online_softmax(const float *d_x, float *d_y, std::size_t rows,
                           std::size_t cols);

// 3. Fused RMSNorm (per row: [rows, cols]) using Warp Shuffle reductions
void launch_fused_rmsnorm(const float *d_x, const float *d_weight, float *d_y,
                          std::size_t rows, std::size_t cols, float eps);

// 4. Shared-Memory Tiled GEMM: C[m,n] = A[m,k] * B[k,n]
void launch_tiled_gemm(const float *d_a, const float *d_b, float *d_c, std::size_t m,
                       std::size_t k, std::size_t n);

// 5. Weight-Only INT8 Dequant GEMV (LLM Decode: [1, k] * [n, k]^T -> [1, n])
void launch_dequant_gemv_i8(const float *d_x, const std::int8_t *d_w_nk,
                            const float *d_scales, float *d_y, std::size_t k,
                            std::size_t n, std::size_t group_size);

} // namespace accel::cuda_lab
