#pragma once

#include <cstddef>
#include <span>

namespace accel {

// Row-major float32 GEMM: C[m, n] = A[m, k] * B[k, n]
// All implementations overwrite C with zeros before accumulating (or zero-initialize).
// Must validate a.size() == m*k, b.size() == k*n, c.size() == m*n (std::invalid_argument on mismatch).

void gemm_naive_ijk(std::span<const float> a, std::span<const float> b, std::span<float> c,
                    std::size_t m, std::size_t k, std::size_t n);

void gemm_ikj(std::span<const float> a, std::span<const float> b, std::span<float> c,
              std::size_t m, std::size_t k, std::size_t n);

void gemm_blocked(std::span<const float> a, std::span<const float> b, std::span<float> c,
                  std::size_t m, std::size_t k, std::size_t n, std::size_t tile_m = 64,
                  std::size_t tile_k = 64, std::size_t tile_n = 64);

// Cache-blocked + packed A/B panels + 4x4 register micro-kernel (SIMD vectorization friendly).
void gemm_packed_4x4(std::span<const float> a, std::span<const float> b, std::span<float> c,
                     std::size_t m, std::size_t k, std::size_t n);

} // namespace accel
