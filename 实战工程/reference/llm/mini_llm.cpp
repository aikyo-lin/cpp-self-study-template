#include "accel/llm/mini_llm.hpp"
#include "accel/core/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>

namespace accel {

KVCache::KVCache(const MiniLlmConfig &cfg)
    : cfg_(cfg),
      arena_(checked_mul(
                 2, checked_mul(cfg.num_layers,
                                checked_mul(cfg.max_seq_len,
                                            checked_mul(cfg.hidden_dim, sizeof(float))))),
             128) {
    const std::size_t half_bytes = checked_mul(
        cfg.num_layers,
        checked_mul(cfg.max_seq_len, checked_mul(cfg.hidden_dim, sizeof(float))));
    k_base_ = static_cast<float *>(arena_.allocate(half_bytes, 64));
    v_base_ = static_cast<float *>(arena_.allocate(half_bytes, 64));
    clear();
}

float *KVCache::k_slot(std::size_t layer, std::size_t pos) {
    if (layer >= cfg_.num_layers || pos >= cfg_.max_seq_len) {
        throw std::out_of_range("KVCache index out of range");
    }
    return k_base_ + (layer * cfg_.max_seq_len + pos) * cfg_.hidden_dim;
}

float *KVCache::v_slot(std::size_t layer, std::size_t pos) {
    if (layer >= cfg_.num_layers || pos >= cfg_.max_seq_len) {
        throw std::out_of_range("KVCache index out of range");
    }
    return v_base_ + (layer * cfg_.max_seq_len + pos) * cfg_.hidden_dim;
}

const float *KVCache::k_slot(std::size_t layer, std::size_t pos) const {
    if (layer >= cfg_.num_layers || pos >= cfg_.max_seq_len) {
        throw std::out_of_range("KVCache index out of range");
    }
    return k_base_ + (layer * cfg_.max_seq_len + pos) * cfg_.hidden_dim;
}

const float *KVCache::v_slot(std::size_t layer, std::size_t pos) const {
    if (layer >= cfg_.num_layers || pos >= cfg_.max_seq_len) {
        throw std::out_of_range("KVCache index out of range");
    }
    return v_base_ + (layer * cfg_.max_seq_len + pos) * cfg_.hidden_dim;
}

void KVCache::clear() noexcept {
    const std::size_t elems = cfg_.num_layers * cfg_.max_seq_len * cfg_.hidden_dim;
    if (k_base_) std::fill(k_base_, k_base_ + elems, 0.0f);
    if (v_base_) std::fill(v_base_, v_base_ + elems, 0.0f);
}

MiniLlmWeights make_deterministic_mini_llm(const MiniLlmConfig &cfg, std::uint32_t seed) {
    if (cfg.hidden_dim == 0 || cfg.num_heads == 0 ||
        cfg.hidden_dim % cfg.num_heads != 0 || (cfg.hidden_dim / cfg.num_heads) % 2 != 0) {
        throw std::invalid_argument(
            "hidden_dim must be divisible by num_heads with even head_dim for RoPE");
    }
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.08f);

    auto rand_vec = [&](std::size_t n) {
        std::vector<float> v(n);
        for (float &x : v) x = dist(rng);
        return v;
    };

    MiniLlmWeights w;
    w.cfg = cfg;
    w.token_embedding = rand_vec(cfg.vocab_size * cfg.hidden_dim);
    w.final_norm.assign(cfg.hidden_dim, 1.0f);
    w.lm_head = rand_vec(cfg.vocab_size * cfg.hidden_dim);

    const std::size_t gs = std::min<std::size_t>(32, cfg.hidden_dim);
    w.layers.resize(cfg.num_layers);
    for (auto &l : w.layers) {
        l.norm_attn.assign(cfg.hidden_dim, 1.0f);
        l.wq = rand_vec(cfg.hidden_dim * cfg.hidden_dim);
        l.wk = rand_vec(cfg.hidden_dim * cfg.hidden_dim);
        l.wv = rand_vec(cfg.hidden_dim * cfg.hidden_dim);
        l.wo = rand_vec(cfg.hidden_dim * cfg.hidden_dim);
        l.norm_ffn.assign(cfg.hidden_dim, 1.0f);
        l.w_gate = rand_vec(cfg.intermediate_dim * cfg.hidden_dim);
        l.w_up = rand_vec(cfg.intermediate_dim * cfg.hidden_dim);
        l.w_down = rand_vec(cfg.hidden_dim * cfg.intermediate_dim);

        l.wq_i8 = quantize_sym_i8(l.wq, gs);
        l.wk_i8 = quantize_sym_i8(l.wk, gs);
        l.wv_i8 = quantize_sym_i8(l.wv, gs);
        l.wo_i8 = quantize_sym_i8(l.wo, gs);
        l.w_gate_i8 = quantize_sym_i8(l.w_gate, gs);
        l.w_up_i8 = quantize_sym_i8(l.w_up, gs);
        l.w_down_i8 = quantize_sym_i8(l.w_down, std::min<std::size_t>(32, cfg.intermediate_dim));
    }
    return w;
}

namespace {

void rmsnorm_vec(const float *x, const float *weight, float *out, std::size_t dim,
                 float eps) {
    double sq = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        sq += static_cast<double>(x[i]) * x[i];
    }
    const float inv =
        static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(dim) + eps));
    for (std::size_t i = 0; i < dim; ++i) {
        out[i] = x[i] * inv * weight[i];
    }
}

void apply_rope(float *vec, std::size_t num_heads, std::size_t head_dim,
                std::size_t pos) {
    for (std::size_t h = 0; h < num_heads; ++h) {
        float *head = vec + h * head_dim;
        for (std::size_t i = 0; i < head_dim; i += 2) {
            const double freq =
                1.0 / std::pow(10000.0, static_cast<double>(i) / static_cast<double>(head_dim));
            const double angle = static_cast<double>(pos) * freq;
            const float c = static_cast<float>(std::cos(angle));
            const float s = static_cast<float>(std::sin(angle));
            const float x0 = head[i];
            const float x1 = head[i + 1];
            head[i] = x0 * c - x1 * s;
            head[i + 1] = x0 * s + x1 * c;
        }
    }
}

void matvec_f32(const float *x, const float *w_nk, float *y, std::size_t n,
                std::size_t k) {
    for (std::size_t row = 0; row < n; ++row) {
        const float *w_row = w_nk + row * k;
        float acc = 0.0f;
        for (std::size_t col = 0; col < k; ++col) {
            acc += x[col] * w_row[col];
        }
        y[row] = acc;
    }
}

} // namespace

std::vector<float> llm_forward_token(const MiniLlmWeights &weights, KVCache &kv,
                                     std::size_t token_id, std::size_t pos,
                                     LlmExecMode mode) {
    const auto &cfg = weights.cfg;
    if (token_id >= cfg.vocab_size || pos >= cfg.max_seq_len) {
        throw std::out_of_range("token_id or pos out of bounds");
    }
    const std::size_t H = cfg.hidden_dim;
    const std::size_t I = cfg.intermediate_dim;
    const std::size_t head_dim = H / cfg.num_heads;

    std::vector<float> x(H);
    std::memcpy(x.data(), weights.token_embedding.data() + token_id * H, H * sizeof(float));

    std::vector<float> norm_buf(H);
    std::vector<float> q(H);
    std::vector<float> attn_out(H);
    std::vector<float> proj(H);
    std::vector<float> gate(I);
    std::vector<float> up(I);
    std::vector<float> scores(pos + 1);

    auto run_linear = [&](const std::vector<float> &in, const std::vector<float> &w_f32,
                          const QuantizedI8 &w_i8, float *out, std::size_t out_n,
                          std::size_t in_k) {
        if (mode == LlmExecMode::CpuNaiveF32) {
            matvec_f32(in.data(), w_f32.data(), out, out_n, in_k);
        } else {
            linear_weight_only_i8(std::span<const float>(in.data(), in_k), w_i8,
                                  std::span<float>(out, out_n), 1, in_k, out_n);
        }
    };

    for (std::size_t layer_idx = 0; layer_idx < cfg.num_layers; ++layer_idx) {
        const auto &layer = weights.layers[layer_idx];

        // 1. Attention block
        rmsnorm_vec(x.data(), layer.norm_attn.data(), norm_buf.data(), H, cfg.rms_eps);
        float *k_dst = kv.k_slot(layer_idx, pos);
        float *v_dst = kv.v_slot(layer_idx, pos);

        run_linear(norm_buf, layer.wq, layer.wq_i8, q.data(), H, H);
        run_linear(norm_buf, layer.wk, layer.wk_i8, k_dst, H, H);
        run_linear(norm_buf, layer.wv, layer.wv_i8, v_dst, H, H);

        apply_rope(q.data(), cfg.num_heads, head_dim, pos);
        apply_rope(k_dst, cfg.num_heads, head_dim, pos);

        std::fill(attn_out.begin(), attn_out.end(), 0.0f);
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
        for (std::size_t h = 0; h < cfg.num_heads; ++h) {
            const float *qh = q.data() + h * head_dim;
            float max_s = -1e30f;
            for (std::size_t t = 0; t <= pos; ++t) {
                const float *kh = kv.k_slot(layer_idx, t) + h * head_dim;
                float s = 0.0f;
                for (std::size_t d = 0; d < head_dim; ++d) {
                    s += qh[d] * kh[d];
                }
                scores[t] = s * inv_sqrt_d;
                max_s = std::max(max_s, scores[t]);
            }
            double sum_exp = 0.0;
            for (std::size_t t = 0; t <= pos; ++t) {
                scores[t] = std::exp(scores[t] - max_s);
                sum_exp += scores[t];
            }
            const float inv_sum = static_cast<float>(1.0 / sum_exp);
            float *out_h = attn_out.data() + h * head_dim;
            for (std::size_t t = 0; t <= pos; ++t) {
                const float w_attn = scores[t] * inv_sum;
                const float *vh = kv.v_slot(layer_idx, t) + h * head_dim;
                for (std::size_t d = 0; d < head_dim; ++d) {
                    out_h[d] += w_attn * vh[d];
                }
            }
        }

        run_linear(attn_out, layer.wo, layer.wo_i8, proj.data(), H, H);
        for (std::size_t i = 0; i < H; ++i) {
            x[i] += proj[i];
        }

        // 2. SwiGLU FFN block
        rmsnorm_vec(x.data(), layer.norm_ffn.data(), norm_buf.data(), H, cfg.rms_eps);
        run_linear(norm_buf, layer.w_gate, layer.w_gate_i8, gate.data(), I, H);
        run_linear(norm_buf, layer.w_up, layer.w_up_i8, up.data(), I, H);
        for (std::size_t i = 0; i < I; ++i) {
            const float silu_g = gate[i] / (1.0f + std::exp(-gate[i]));
            gate[i] = silu_g * up[i];
        }
        run_linear(gate, layer.w_down, layer.w_down_i8, proj.data(), H, I);
        for (std::size_t i = 0; i < H; ++i) {
            x[i] += proj[i];
        }
    }

    rmsnorm_vec(x.data(), weights.final_norm.data(), norm_buf.data(), H, cfg.rms_eps);
    std::vector<float> logits(cfg.vocab_size, 0.0f);
    matvec_f32(norm_buf.data(), weights.lm_head.data(), logits.data(), cfg.vocab_size, H);
    return logits;
}

} // namespace accel
