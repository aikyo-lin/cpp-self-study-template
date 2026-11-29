#include "accel/core/cpu_gemm.hpp"
#include "accel/core/types.hpp"

namespace accel {

void gemm_naive_ijk(std::span<const float> /*a*/, std::span<const float> /*b*/,
                    std::span<float> /*c*/, std::size_t /*m*/, std::size_t /*k*/,
                    std::size_t /*n*/) {
    throw NotImplementedError("M01", "gemm_naive_ijk");
}

void gemm_ikj(std::span<const float> /*a*/, std::span<const float> /*b*/,
              std::span<float> /*c*/, std::size_t /*m*/, std::size_t /*k*/,
              std::size_t /*n*/) {
    throw NotImplementedError("M01", "gemm_ikj");
}

void gemm_blocked(std::span<const float> /*a*/, std::span<const float> /*b*/,
                  std::span<float> /*c*/, std::size_t /*m*/, std::size_t /*k*/,
                  std::size_t /*n*/, std::size_t /*tile_m*/, std::size_t /*tile_k*/,
                  std::size_t /*tile_n*/) {
    throw NotImplementedError("M01", "gemm_blocked");
}

void gemm_packed_4x4(std::span<const float> /*a*/, std::span<const float> /*b*/,
                     std::span<float> /*c*/, std::size_t /*m*/, std::size_t /*k*/,
                     std::size_t /*n*/) {
    throw NotImplementedError("M01", "gemm_packed_4x4");
}

} // namespace accel
