#pragma once

#include "accel/sim/quant_eval.hpp"
#include "accel/tensor/arena.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace accel {

struct MiniLlmConfig {
    std::size_t vocab_size = 256;
    std::size_t hidden_dim = 64;
    std::size_t intermediate_dim = 128;
    std::size_t num_heads = 4;
    std::size_t num_layers = 2;
    std::size_t max_seq_len = 64;
    float rms_eps = 1e-5f;
};

struct TransformerLayerWeights {
    std::vector<float> norm_attn; // [hidden_dim]
    std::vector<float> wq;        // [hidden_dim, hidden_dim]
    std::vector<float> wk;        // [hidden_dim, hidden_dim]
    std::vector<float> wv;        // [hidden_dim, hidden_dim]
    std::vector<float> wo;        // [hidden_dim, hidden_dim]

    std::vector<float> norm_ffn;  // [hidden_dim]
    std::vector<float> w_gate;    // [intermediate_dim, hidden_dim]
    std::vector<float> w_up;      // [intermediate_dim, hidden_dim]
    std::vector<float> w_down;    // [hidden_dim, intermediate_dim]

    // Optional quantized weights for fast INT8 weight-only decode
    QuantizedI8 wq_i8, wk_i8, wv_i8, wo_i8;
    QuantizedI8 w_gate_i8, w_up_i8, w_down_i8;
};

struct MiniLlmWeights {
    MiniLlmConfig cfg;
    std::vector<float> token_embedding; // [vocab_size, hidden_dim]
    std::vector<TransformerLayerWeights> layers;
    std::vector<float> final_norm;      // [hidden_dim]
    std::vector<float> lm_head;         // [vocab_size, hidden_dim]
};

// Pre-allocated KV-Cache Arena across all layers & sequence positions (zero runtime allocations).
class KVCache {
  public:
    explicit KVCache(const MiniLlmConfig &cfg);

    float *k_slot(std::size_t layer, std::size_t pos);
    float *v_slot(std::size_t layer, std::size_t pos);
    const float *k_slot(std::size_t layer, std::size_t pos) const;
    const float *v_slot(std::size_t layer, std::size_t pos) const;

    void clear() noexcept;

  private:
    MiniLlmConfig cfg_;
    ArenaAllocator arena_;
    float *k_base_ = nullptr;
    float *v_base_ = nullptr;
};

enum class LlmExecMode { CpuNaiveF32, CpuFastQuantI8 };

// Creates deterministic weights suitable for differential verification & inference benchmarks.
MiniLlmWeights make_deterministic_mini_llm(const MiniLlmConfig &cfg, std::uint32_t seed = 2026);

// Runs single-token autoregressive decode step at position `pos`, returning logits [vocab_size].
std::vector<float> llm_forward_token(const MiniLlmWeights &weights, KVCache &kv,
                                     std::size_t token_id, std::size_t pos,
                                     LlmExecMode mode = LlmExecMode::CpuNaiveF32);

} // namespace accel
