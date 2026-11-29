#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace accel {

struct QuantizedI8 {
    std::vector<std::int8_t> data;
    std::vector<float> group_scales; // one scale per group_size elements
    std::size_t group_size = 0;
};

struct QuantizedI4Packed {
    std::vector<std::uint8_t> packed; // 2 signed int4 [-8, 7] values per byte
    std::vector<float> group_scales;
    std::size_t num_elements = 0;
    std::size_t group_size = 0;
};

struct QuantMetrics {
    double mse = 0.0;
    double max_abs_error = 0.0;
    double cosine_similarity = 0.0;
    double sqnr_db = 0.0;
};

// Symmetric per-group INT8 quantization: q = clamp(round(x / scale), -127, 127)
QuantizedI8 quantize_sym_i8(std::span<const float> src, std::size_t group_size);
std::vector<float> dequantize_sym_i8(const QuantizedI8 &q);

// Symmetric per-group INT4 quantization packed 2 elements per byte (low nibble = even idx)
QuantizedI4Packed quantize_sym_i4(std::span<const float> src, std::size_t group_size);
std::vector<float> dequantize_sym_i4(const QuantizedI4Packed &q);

// Hardware-faithful integer MAC + fixed-point requantization:
// C_i8[i,j] = clamp(round_shift(sum_p A_i8[i,p] * B_i8[p,j], mult, shift), -127, 127)
// Intermediate accumulator uses exact 32-bit signed integer arithmetic (no floats inside MAC!).
void gemm_i8_fixed_point(std::span<const std::int8_t> a, std::span<const std::int8_t> b,
                         std::span<std::int8_t> c_out, std::size_t m, std::size_t k,
                         std::size_t n, std::int32_t requant_multiplier,
                         std::uint32_t right_shift);

// Weight-only INT8 linear (LLM decode pattern): FP32 activations * INT8 per-row/group weights -> FP32 out
void linear_weight_only_i8(std::span<const float> x, const QuantizedI8 &w_nk,
                           std::span<float> y_out, std::size_t m, std::size_t k,
                           std::size_t n);

QuantMetrics evaluate_quant_metrics(std::span<const float> reference,
                                    std::span<const float> quantized);

} // namespace accel
