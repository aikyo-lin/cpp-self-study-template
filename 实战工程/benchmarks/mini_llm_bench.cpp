#include "accel/core/profiler.hpp"
#include "accel/llm/mini_llm.hpp"
#include "accel/sim/hw_simulator.hpp"
#include "accel/sim/quant_eval.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>

int main() {
    using namespace accel;

    MiniLlmConfig cfg;
    cfg.vocab_size = 512;
    cfg.hidden_dim = 256;
    cfg.intermediate_dim = 512;
    cfg.num_heads = 4;
    cfg.num_layers = 4;
    cfg.max_seq_len = 64;

    const auto weights = make_deterministic_mini_llm(cfg, 2026);

    auto run_decode_bench = [&](LlmExecMode mode, std::vector<float> &last_logits) {
        KVCache kv(cfg);
        constexpr std::size_t steps = 32;
        const auto t0 = std::chrono::steady_clock::now();
        for (std::size_t pos = 0; pos < steps; ++pos) {
            last_logits = llm_forward_token(weights, kv, (pos * 13 + 5) % cfg.vocab_size,
                                            pos, mode);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return std::pair<double, double>{ms, static_cast<double>(steps) / (ms * 1e-3)};
    };

    std::vector<float> logits_fp32, logits_i8;
    const auto [ms_f32, tps_f32] = run_decode_bench(LlmExecMode::CpuNaiveF32, logits_fp32);
    const auto [ms_i8, tps_i8] = run_decode_bench(LlmExecMode::CpuFastQuantI8, logits_i8);
    const auto qm = evaluate_quant_metrics(logits_fp32, logits_i8);

    // Also run HW simulator prediction for 1 decode Linear (1 x 256 x 256, memory-bound GEMV!)
    AcceleratorConfig hw_cfg;
    hw_cfg.pe_rows = 16;
    hw_cfg.pe_cols = 16;
    hw_cfg.dram_bytes_per_cycle = 16.0;
    HwSimulator hw_sim(hw_cfg);
    const auto linear_sim = hw_sim.simulate_gemm(1, cfg.hidden_dim, cfg.hidden_dim);

    std::cout << "=== Mini-LLM Decode Benchmark (4L, H=" << cfg.hidden_dim << ", 32 tokens) ===\n"
              << std::fixed << std::setprecision(2)
              << "CpuNaiveF32    : " << ms_f32 << " ms  (" << tps_f32 << " tok/s)\n"
              << "CpuFastQuantI8 : " << ms_i8 << " ms  (" << tps_i8 << " tok/s)\n"
              << "Logits Cosine  : " << std::setprecision(5) << qm.cosine_similarity
              << " (SQNR=" << std::setprecision(1) << qm.sqnr_db << " dB)\n"
              << "Sim Linear (1x" << cfg.hidden_dim << "x" << cfg.hidden_dim
              << "): " << linear_sim.total_cycles << " cyc, util="
              << (linear_sim.mac_utilization * 100.0) << "% (" << linear_sim.bottleneck
              << ")\n";
    return 0;
}
