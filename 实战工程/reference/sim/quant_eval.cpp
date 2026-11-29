#include "accel/sim/quant_eval.hpp"
#include "accel/core/types.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace accel {

QuantizedI8 quantize_sym_i8(std::span<const float> src, std::size_t group_size) {
    if (group_size == 0) {
        throw std::invalid_argument("quantize_sym_i8 group_size must be >= 1");
    }
    QuantizedI8 out;
    out.group_size = group_size;
    out.data.resize(src.size());
    const std::size_t num_groups =
        src.empty() ? 0 : (src.size() + group_size - 1) / group_size;
    out.group_scales.resize(num_groups);

    for (std::size_t g = 0; g < num_groups; ++g) {
        const std::size_t begin = g * group_size;
        const std::size_t end = std::min(src.size(), begin + group_size);
        float max_abs = 0.0f;
        for (std::size_t i = begin; i < end; ++i) {
            max_abs = std::max(max_abs, std::abs(src[i]));
        }
        const float scale = (max_abs == 0.0f) ? 1.0f : (max_abs / 127.0f);
        out.group_scales[g] = scale;
        const float inv_scale = 1.0f / scale;
        for (std::size_t i = begin; i < end; ++i) {
            const long q = std::lround(static_cast<double>(src[i] * inv_scale));
            const long clamped = std::clamp(q, -127L, 127L);
            out.data[i] = static_cast<std::int8_t>(clamped);
        }
    }
    return out;
}

std::vector<float> dequantize_sym_i8(const QuantizedI8 &q) {
    if (q.group_size == 0) {
        throw std::invalid_argument("invalid group_size 0");
    }
    std::vector<float> out(q.data.size());
    for (std::size_t i = 0; i < q.data.size(); ++i) {
        const std::size_t g = i / q.group_size;
        out[i] = static_cast<float>(q.data[i]) * q.group_scales[g];
    }
    return out;
}

QuantizedI4Packed quantize_sym_i4(std::span<const float> src, std::size_t group_size) {
    if (group_size == 0) {
        throw std::invalid_argument("quantize_sym_i4 group_size must be >= 1");
    }
    QuantizedI4Packed out;
    out.num_elements = src.size();
    out.group_size = group_size;
    out.packed.assign((src.size() + 1) / 2, 0);
    const std::size_t num_groups =
        src.empty() ? 0 : (src.size() + group_size - 1) / group_size;
    out.group_scales.resize(num_groups);

    for (std::size_t g = 0; g < num_groups; ++g) {
        const std::size_t begin = g * group_size;
        const std::size_t end = std::min(src.size(), begin + group_size);
        float max_abs = 0.0f;
        for (std::size_t i = begin; i < end; ++i) {
            max_abs = std::max(max_abs, std::abs(src[i]));
        }
        const float scale = (max_abs == 0.0f) ? 1.0f : (max_abs / 7.0f);
        out.group_scales[g] = scale;
        const float inv_scale = 1.0f / scale;
        for (std::size_t i = begin; i < end; ++i) {
            const long q = std::clamp(std::lround(static_cast<double>(src[i] * inv_scale)),
                                      -7L, 7L);
            const std::uint8_t nibble = static_cast<std::uint8_t>(q & 0x0F);
            if ((i & 1u) == 0) {
                out.packed[i / 2] |= nibble;
            } else {
                out.packed[i / 2] |= static_cast<std::uint8_t>(nibble << 4);
            }
        }
    }
    return out;
}

std::vector<float> dequantize_sym_i4(const QuantizedI4Packed &q) {
    if (q.group_size == 0) {
        throw std::invalid_argument("invalid group_size 0");
    }
    std::vector<float> out(q.num_elements);
    for (std::size_t i = 0; i < q.num_elements; ++i) {
        const std::uint8_t byte = q.packed[i / 2];
        const std::uint8_t nibble = ((i & 1u) == 0) ? (byte & 0x0Fu) : ((byte >> 4) & 0x0Fu);
        // Sign-extend 4-bit two's complement to int8_t
        const std::int8_t signed_val = static_cast<std::int8_t>(nibble << 4) >> 4;
        const std::size_t g = i / q.group_size;
        out[i] = static_cast<float>(signed_val) * q.group_scales[g];
    }
    return out;
}

void gemm_i8_fixed_point(std::span<const std::int8_t> a, std::span<const std::int8_t> b,
                         std::span<std::int8_t> c_out, std::size_t m, std::size_t k,
                         std::size_t n, std::int32_t requant_multiplier,
                         std::uint32_t right_shift) {
    if (a.size() != checked_mul(m, k) || b.size() != checked_mul(k, n) ||
        c_out.size() != checked_mul(m, n)) {
        throw std::invalid_argument("gemm_i8_fixed_point shape mismatch");
    }
    if (right_shift >= 62) {
        throw std::invalid_argument("right_shift out of range");
    }
    const std::int64_t round_bias =
        (right_shift > 0) ? (std::int64_t{1} << (right_shift - 1)) : 0;

    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            std::int32_t acc = 0;
            for (std::size_t p = 0; p < k; ++p) {
                acc += static_cast<std::int32_t>(a[i * k + p]) *
                       static_cast<std::int32_t>(b[p * n + j]);
            }
            const std::int64_t scaled =
                static_cast<std::int64_t>(acc) * requant_multiplier;
            const std::int64_t rounded =
                (scaled >= 0 ? (scaled + round_bias) : (scaled - round_bias)) >>
                right_shift;
            const std::int64_t clamped =
                std::clamp(rounded, std::int64_t{-127}, std::int64_t{127});
            c_out[i * n + j] = static_cast<std::int8_t>(clamped);
        }
    }
}

void linear_weight_only_i8(std::span<const float> x, const QuantizedI8 &w_nk,
                           std::span<float> y_out, std::size_t m, std::size_t k,
                           std::size_t n) {
    if (x.size() != checked_mul(m, k) || w_nk.data.size() != checked_mul(n, k) ||
        y_out.size() != checked_mul(m, n)) {
        throw std::invalid_argument("linear_weight_only_i8 shape mismatch");
    }
    if (w_nk.group_size == 0) {
        throw std::invalid_argument("group_size must be >= 1");
    }
    const std::size_t gs = w_nk.group_size;
    for (std::size_t i = 0; i < m; ++i) {
        const float *x_row = x.data() + i * k;
        for (std::size_t j = 0; j < n; ++j) {
            const std::size_t w_base = j * k;
            float sum = 0.0f;
            for (std::size_t p = 0; p < k; p += gs) {
                const std::size_t p_end = std::min(k, p + gs);
                float block_acc = 0.0f;
                for (std::size_t q = p; q < p_end; ++q) {
                    block_acc += x_row[q] * static_cast<float>(w_nk.data[w_base + q]);
                }
                const std::size_t g_idx = (w_base + p) / gs;
                sum += block_acc * w_nk.group_scales[g_idx];
            }
            y_out[i * n + j] = sum;
        }
    }
}

QuantMetrics evaluate_quant_metrics(std::span<const float> reference,
                                    std::span<const float> quantized) {
    if (reference.size() != quantized.size() || reference.empty()) {
        throw std::invalid_argument("evaluate_quant_metrics requires equal non-empty spans");
    }
    double sq_err = 0.0;
    double sig_pow = 0.0;
    double q_pow = 0.0;
    double dot = 0.0;
    double max_abs = 0.0;

    for (std::size_t i = 0; i < reference.size(); ++i) {
        const double r = reference[i];
        const double q = quantized[i];
        const double diff = r - q;
        sq_err += diff * diff;
        sig_pow += r * r;
        q_pow += q * q;
        dot += r * q;
        max_abs = std::max(max_abs, std::abs(diff));
    }

    QuantMetrics m;
    m.mse = sq_err / static_cast<double>(reference.size());
    m.max_abs_error = max_abs;
    const double denom = std::sqrt(sig_pow) * std::sqrt(q_pow);
    m.cosine_similarity = (denom > 0.0) ? (dot / denom) : 1.0;
    m.sqnr_db = (sq_err > 1e-18 && sig_pow > 0.0) ? (10.0 * std::log10(sig_pow / sq_err))
                                                  : 120.0;
    return m;
}

} // namespace accel
