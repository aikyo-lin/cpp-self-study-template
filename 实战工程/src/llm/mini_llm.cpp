#include "accel/llm/mini_llm.hpp"
#include "accel/core/types.hpp"

namespace accel {

KVCache::KVCache(const MiniLlmConfig &cfg)
    : cfg_(cfg), arena_(1024) {
    // TODO(M11): allocate contiguous K and V tensors in arena_
}

float *KVCache::k_slot(std::size_t /*layer*/, std::size_t /*pos*/) {
    throw NotImplementedError("M11", "KVCache::k_slot");
}

float *KVCache::v_slot(std::size_t /*layer*/, std::size_t /*pos*/) {
    throw NotImplementedError("M11", "KVCache::v_slot");
}

const float *KVCache::k_slot(std::size_t /*layer*/, std::size_t /*pos*/) const {
    throw NotImplementedError("M11", "KVCache::k_slot const");
}

const float *KVCache::v_slot(std::size_t /*layer*/, std::size_t /*pos*/) const {
    throw NotImplementedError("M11", "KVCache::v_slot const");
}

void KVCache::clear() noexcept {
    (void)k_base_;
    (void)v_base_;
}

MiniLlmWeights make_deterministic_mini_llm(const MiniLlmConfig & /*cfg*/,
                                           std::uint32_t /*seed*/) {
    throw NotImplementedError("M11", "make_deterministic_mini_llm");
}

std::vector<float> llm_forward_token(const MiniLlmWeights & /*weights*/,
                                     KVCache & /*kv*/, std::size_t /*token_id*/,
                                     std::size_t /*pos*/, LlmExecMode /*mode*/) {
    throw NotImplementedError("M11", "llm_forward_token");
}

} // namespace accel
