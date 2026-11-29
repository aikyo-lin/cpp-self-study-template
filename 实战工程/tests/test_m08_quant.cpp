#include "accel/core/cpu_gemm.hpp"
#include "accel/core/types.hpp"
#include "accel/sim/quant_eval.hpp"

#include <iostream>
#include <random>
#include <vector>

int main() {
    using namespace accel;

    // 1. Symmetric INT8 & INT4 quantization fidelity check
    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> weights(256);
    for (float &w : weights) w = dist(rng);

    const auto q8 = quantize_sym_i8(weights, 32);
    const auto dq8 = dequantize_sym_i8(q8);
    const auto m8 = evaluate_quant_metrics(weights, dq8);
    expect(m8.cosine_similarity > 0.999, "INT8 group-32 cosine similarity > 0.999");
    expect(m8.sqnr_db > 35.0, "INT8 SQNR > 35 dB");

    const auto q4 = quantize_sym_i4(weights, 32);
    expect(q4.packed.size() == 128, "INT4 packs 2 elements per byte");
    const auto dq4 = dequantize_sym_i4(q4);
    const auto m4 = evaluate_quant_metrics(weights, dq4);
    expect(m4.cosine_similarity > 0.985, "INT4 group-32 cosine similarity > 0.985");

    // 2. Hardware-faithful INT8 * INT8 -> INT32 fixed-point requantization
    {
        // A[1,4] = [10, 20, -30, 40], B[4,1] = [1, 2, 3, 4] -> acc = 10+40-90+160 = 120
        // With mult=1, shift=1 -> round(120/2) = 60
        std::vector<std::int8_t> a{10, 20, -30, 40};
        std::vector<std::int8_t> b{1, 2, 3, 4};
        std::vector<std::int8_t> c(1);
        gemm_i8_fixed_point(a, b, c, 1, 4, 1, 1, 1);
        expect(c[0] == 60, "fixed-point requantization exact result == 60");

        // Overflow saturation clamp check
        std::vector<std::int8_t> big_a(4, 127);
        std::vector<std::int8_t> big_b(4, 127);
        gemm_i8_fixed_point(big_a, big_b, c, 1, 4, 1, 1, 0);
        expect(c[0] == 127, "fixed-point output clamps to +127");
    }

    // 3. Weight-only INT8 Linear vs FP32 reference (LLM Decode pattern)
    {
        const std::size_t M = 2, K = 64, N = 32;
        std::vector<float> x(M * K), w_nk(N * K), w_kn(K * N);
        for (float &v : x) v = dist(rng);
        for (float &v : w_nk) v = dist(rng);
        for (std::size_t n = 0; n < N; ++n)
            for (std::size_t k = 0; k < K; ++k) w_kn[k * N + n] = w_nk[n * K + k];

        std::vector<float> y_fp32(M * N), y_i8(M * N);
        gemm_packed_4x4(x, w_kn, y_fp32, M, K, N);
        const auto q_w = quantize_sym_i8(w_nk, 32);
        linear_weight_only_i8(x, q_w, y_i8, M, K, N);

        const auto ym = evaluate_quant_metrics(y_fp32, y_i8);
        expect(ym.cosine_similarity > 0.999, "Weight-only INT8 linear cosine > 0.999");
    }

    std::cout << "[M08] Quantization & Fixed-Point Evaluator tests passed (INT8 SQNR="
              << m8.sqnr_db << " dB, INT4 SQNR=" << m4.sqnr_db << " dB).\n";
    return 0;
}
