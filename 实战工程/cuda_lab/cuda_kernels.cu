#include "cuda_kernels.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

#define ACCEL_CUDA_CHECK(call)                                                         \
    do {                                                                               \
        cudaError_t err__ = (call);                                                    \
        if (err__ != cudaSuccess) {                                                    \
            throw std::runtime_error(std::string("CUDA error: ") +                     \
                                     cudaGetErrorString(err__));                       \
        }                                                                              \
    } while (0)

namespace accel::cuda_lab {

namespace {

__inline__ __device__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__inline__ __device__ float warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}

__global__ void vec_axpb_float4_kernel(const float *__restrict__ x,
                                       float *__restrict__ y, float alpha, float beta,
                                       std::size_t n) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    const std::size_t n4 = n / 4;
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    float4 *y4 = reinterpret_cast<float4 *>(y);
    for (std::size_t i = tid; i < n4; i += stride) {
        float4 v = x4[i];
        v.x = alpha * v.x + beta;
        v.y = alpha * v.y + beta;
        v.z = alpha * v.z + beta;
        v.w = alpha * v.w + beta;
        y4[i] = v;
    }
    const std::size_t tail_start = n4 * 4;
    for (std::size_t i = tail_start + tid; i < n; i += stride) {
        y[i] = alpha * x[i] + beta;
    }
}

// 1 warp or block per row: computes Online Softmax (single pass for max+normalizer!)
template <int BLOCK_SIZE>
__global__ void online_softmax_kernel(const float *__restrict__ x, float *__restrict__ y,
                                      std::size_t rows, std::size_t cols) {
    const std::size_t row = blockIdx.x;
    if (row >= rows || cols == 0) return;

    const float *x_row = x + row * cols;
    float *y_row = y + row * cols;

    float thread_max = -1e30f;
    float thread_sum = 0.0f;
    for (std::size_t c = threadIdx.x; c < cols; c += BLOCK_SIZE) {
        const float val = x_row[c];
        if (val > thread_max) {
            thread_sum = thread_sum * expf(thread_max - val) + 1.0f;
            thread_max = val;
        } else {
            thread_sum += expf(val - thread_max);
        }
    }

    // Block-wide reduction of (max, sum) pairs via shared memory across warps
    __shared__ float smem_max[32];
    __shared__ float smem_sum[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = (BLOCK_SIZE + 31) / 32;

    // Combine inside each warp
    float w_max = thread_max;
    float w_sum = thread_sum;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float o_max = __shfl_xor_sync(0xffffffffu, w_max, offset);
        const float o_sum = __shfl_xor_sync(0xffffffffu, w_sum, offset);
        const float new_max = fmaxf(w_max, o_max);
        w_sum = w_sum * expf(w_max - new_max) + o_sum * expf(o_max - new_max);
        w_max = new_max;
    }
    if (lane == 0) {
        smem_max[warp] = w_max;
        smem_sum[warp] = w_sum;
    }
    __syncthreads();

    float global_max = -1e30f;
    float global_sum = 0.0f;
    if (warp == 0) {
        global_max = (lane < num_warps) ? smem_max[lane] : -1e30f;
        global_sum = (lane < num_warps) ? smem_sum[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float o_max = __shfl_xor_sync(0xffffffffu, global_max, offset);
            const float o_sum = __shfl_xor_sync(0xffffffffu, global_sum, offset);
            const float new_max = fmaxf(global_max, o_max);
            global_sum =
                global_sum * expf(global_max - new_max) + o_sum * expf(o_max - new_max);
            global_max = new_max;
        }
        if (lane == 0) {
            smem_max[0] = global_max;
            smem_sum[0] = global_sum;
        }
    }
    __syncthreads();

    global_max = smem_max[0];
    const float inv_sum = 1.0f / smem_sum[0];
    for (std::size_t c = threadIdx.x; c < cols; c += BLOCK_SIZE) {
        y_row[c] = expf(x_row[c] - global_max) * inv_sum;
    }
}

template <int BLOCK_SIZE>
__global__ void fused_rmsnorm_kernel(const float *__restrict__ x,
                                     const float *__restrict__ w, float *__restrict__ y,
                                     std::size_t rows, std::size_t cols, float eps) {
    const std::size_t row = blockIdx.x;
    if (row >= rows || cols == 0) return;

    const float *x_row = x + row * cols;
    float *y_row = y + row * cols;

    float sq_sum = 0.0f;
    for (std::size_t c = threadIdx.x; c < cols; c += BLOCK_SIZE) {
        const float v = x_row[c];
        sq_sum += v * v;
    }

    __shared__ float smem[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = (BLOCK_SIZE + 31) / 32;

    sq_sum = warp_reduce_sum(sq_sum);
    if (lane == 0) smem[warp] = sq_sum;
    __syncthreads();

    if (warp == 0) {
        float bsum = (lane < num_warps) ? smem[lane] : 0.0f;
        bsum = warp_reduce_sum(bsum);
        if (lane == 0) {
            smem[0] = rsqrtf(bsum / static_cast<float>(cols) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = smem[0];
    for (std::size_t c = threadIdx.x; c < cols; c += BLOCK_SIZE) {
        y_row[c] = x_row[c] * inv_rms * w[c];
    }
}

template <int TILE>
__global__ void tiled_gemm_kernel(const float *__restrict__ a,
                                  const float *__restrict__ b, float *__restrict__ c,
                                  std::size_t m, std::size_t k, std::size_t n) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE + 1]; // +1 padding avoids bank conflict on column reuse

    const std::size_t row = static_cast<std::size_t>(blockIdx.y) * TILE + threadIdx.y;
    const std::size_t col = static_cast<std::size_t>(blockIdx.x) * TILE + threadIdx.x;

    float acc = 0.0f;
    for (std::size_t t = 0; t < k; t += TILE) {
        const std::size_t a_col = t + threadIdx.x;
        const std::size_t b_row = t + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < m && a_col < k) ? a[row * k + a_col] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (b_row < k && col < n) ? b[b_row * n + col] : 0.0f;
        __syncthreads();

#pragma unroll
        for (int p = 0; p < TILE; ++p) {
            acc += As[threadIdx.y][p] * Bs[p][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < m && col < n) {
        c[row * n + col] = acc;
    }
}

// One warp (32 threads) computes one output element y[row] = dot(x, dequant(w[row,:]))
__global__ void dequant_gemv_i8_kernel(const float *__restrict__ x,
                                       const std::int8_t *__restrict__ w_nk,
                                       const float *__restrict__ scales,
                                       float *__restrict__ y, std::size_t k,
                                       std::size_t n, std::size_t group_size) {
    const std::size_t global_warp =
        (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (global_warp >= n) return;

    const std::size_t w_base = global_warp * k;
    float sum = 0.0f;
    for (std::size_t col = lane; col < k; col += 32) {
        const std::size_t g_idx = (w_base + col) / group_size;
        const float w_val = static_cast<float>(w_nk[w_base + col]) * scales[g_idx];
        sum += x[col] * w_val;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        y[global_warp] = sum;
    }
}

} // namespace

void launch_vec_axpb_float4(const float *d_x, float *d_y, float alpha, float beta,
                            std::size_t n) {
    if (n == 0) return;
    constexpr int kThreads = 256;
    const std::size_t work_items = std::max<std::size_t>(1, (n + 3) / 4);
    const int blocks = static_cast<int>(std::min<std::size_t>(1024, (work_items + kThreads - 1) / kThreads));
    vec_axpb_float4_kernel<<<blocks, kThreads>>>(d_x, d_y, alpha, beta, n);
    ACCEL_CUDA_CHECK(cudaGetLastError());
}

void launch_online_softmax(const float *d_x, float *d_y, std::size_t rows,
                           std::size_t cols) {
    if (rows == 0 || cols == 0) return;
    online_softmax_kernel<256><<<static_cast<unsigned int>(rows), 256>>>(d_x, d_y, rows, cols);
    ACCEL_CUDA_CHECK(cudaGetLastError());
}

void launch_fused_rmsnorm(const float *d_x, const float *d_weight, float *d_y,
                          std::size_t rows, std::size_t cols, float eps) {
    if (rows == 0 || cols == 0) return;
    fused_rmsnorm_kernel<256><<<static_cast<unsigned int>(rows), 256>>>(d_x, d_weight, d_y,
                                                                        rows, cols, eps);
    ACCEL_CUDA_CHECK(cudaGetLastError());
}

void launch_tiled_gemm(const float *d_a, const float *d_b, float *d_c, std::size_t m,
                       std::size_t k, std::size_t n) {
    if (m == 0 || k == 0 || n == 0) return;
    constexpr int TILE = 16;
    dim3 block(TILE, TILE);
    dim3 grid(static_cast<unsigned int>((n + TILE - 1) / TILE),
              static_cast<unsigned int>((m + TILE - 1) / TILE));
    tiled_gemm_kernel<TILE><<<grid, block>>>(d_a, d_b, d_c, m, k, n);
    ACCEL_CUDA_CHECK(cudaGetLastError());
}

void launch_dequant_gemv_i8(const float *d_x, const std::int8_t *d_w_nk,
                            const float *d_scales, float *d_y, std::size_t k,
                            std::size_t n, std::size_t group_size) {
    if (k == 0 || n == 0) return;
    constexpr int kWarpsPerBlock = 4; // 128 threads/block
    const unsigned int blocks =
        static_cast<unsigned int>((n + kWarpsPerBlock - 1) / kWarpsPerBlock);
    dequant_gemv_i8_kernel<<<blocks, kWarpsPerBlock * 32>>>(d_x, d_w_nk, d_scales, d_y, k, n,
                                                            group_size);
    ACCEL_CUDA_CHECK(cudaGetLastError());
}

} // namespace accel::cuda_lab
