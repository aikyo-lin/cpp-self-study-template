#include "accel/core/types.hpp"
#include "accel/llm/mini_llm.hpp"
#include "accel/sim/quant_eval.hpp"

#include <iostream>
#include <vector>

int main() {
    using namespace accel;

    MiniLlmConfig cfg;
    cfg.vocab_size = 128;
    cfg.hidden_dim = 64;
    cfg.intermediate_dim = 128;
    cfg.num_heads = 4;
    cfg.num_layers = 2;
    cfg.max_seq_len = 16;

    const auto weights = make_deterministic_mini_llm(cfg, 2026);
    KVCache kv_fp32(cfg);
    KVCache kv_i8(cfg);

    const std::vector<std::size_t> prompt{3, 17, 42, 99};
    std::vector<float> logits_fp32, logits_i8;
    for (std::size_t pos = 0; pos < prompt.size(); ++pos) {
        logits_fp32 =
            llm_forward_token(weights, kv_fp32, prompt[pos], pos, LlmExecMode::CpuNaiveF32);
        logits_i8 =
            llm_forward_token(weights, kv_i8, prompt[pos], pos, LlmExecMode::CpuFastQuantI8);
    }

    expect(logits_fp32.size() == cfg.vocab_size, "logits size matches vocab");
    const auto metrics = evaluate_quant_metrics(logits_fp32, logits_i8);
    expect(metrics.cosine_similarity > 0.995,
           "INT8 weight-only Mini-LLM decode logits closely match FP32");

    std::cout << "[M11] Mini-LLM End-to-End Decode passed (FP32 vs INT8 cosine="
              << metrics.cosine_similarity << ", SQNR=" << metrics.sqnr_db << " dB).\n";
    return 0;
}
