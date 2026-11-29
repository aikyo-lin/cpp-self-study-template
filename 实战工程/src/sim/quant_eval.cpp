#include "accel/sim/quant_eval.hpp"
#include "accel/core/types.hpp"

namespace accel {

QuantizedI8 quantize_sym_i8(std::span<const float> /*src*/,
                            std::size_t /*group_size*/) {
    throw NotImplementedError("M08", "quantize_sym_i8");
}

std::vector<float> dequantize_sym_i8(const QuantizedI8 & /*q*/) {
    throw NotImplementedError("M08", "dequantize_sym_i8");
}

QuantizedI4Packed quantize_sym_i4(std::span<const float> /*src*/,
                                  std::size_t /*group_size*/) {
    throw NotImplementedError("M08", "quantize_sym_i4");
}

std::vector<float> dequantize_sym_i4(const QuantizedI4Packed & /*q*/) {
    throw NotImplementedError("M08", "dequantize_sym_i4");
}

void gemm_i8_fixed_point(std::span<const std::int8_t> /*a*/,
                         std::span<const std::int8_t> /*b*/,
                         std::span<std::int8_t> /*c_out*/, std::size_t /*m*/,
                         std::size_t /*k*/, std::size_t /*n*/,
                         std::int32_t /*requant_multiplier*/,
                         std::uint32_t /*right_shift*/) {
    throw NotImplementedError("M08", "gemm_i8_fixed_point");
}

void linear_weight_only_i8(std::span<const float> /*x*/, const QuantizedI8 & /*w_nk*/,
                           std::span<float> /*y_out*/, std::size_t /*m*/,
                           std::size_t /*k*/, std::size_t /*n*/) {
    throw NotImplementedError("M08", "linear_weight_only_i8");
}

QuantMetrics evaluate_quant_metrics(std::span<const float> /*reference*/,
                                    std::span<const float> /*quantized*/) {
    throw NotImplementedError("M08", "evaluate_quant_metrics");
}

} // namespace accel
