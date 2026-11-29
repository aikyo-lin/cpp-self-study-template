#include "accel/runtime/simt_engine.hpp"
#include "accel/core/types.hpp"

namespace accel {

SharedMemoryBanked::SharedMemoryBanked(std::size_t num_floats, std::uint32_t num_banks)
    : data_(num_floats, 0.0f), num_banks_(num_banks) {}

float SharedMemoryBanked::read(std::size_t /*index*/,
                               std::uint32_t /*warp_lane*/) const {
    (void)num_banks_;
    throw NotImplementedError("M06", "SharedMemoryBanked::read");
}

void SharedMemoryBanked::write(std::size_t /*index*/, float /*value*/,
                               std::uint32_t /*warp_lane*/) {
    throw NotImplementedError("M06", "SharedMemoryBanked::write");
}

std::size_t SharedMemoryBanked::count_warp_bank_conflicts(
    const std::vector<std::size_t> & /*word_indices*/, std::uint32_t /*num_banks*/) {
    throw NotImplementedError("M06", "SharedMemoryBanked::count_warp_bank_conflicts");
}

BlockBarrier::BlockBarrier(std::size_t num_threads)
    : threshold_(num_threads), count_(num_threads) {}

void BlockBarrier::arrive_and_wait() {
    std::unique_lock<std::mutex> lock(mu_);
    const std::size_t gen = generation_;
    if (--count_ == 0) {
        ++generation_;
        count_ = threshold_;
        cv_.notify_all();
    } else {
        cv_.wait(lock, [this, gen] { return gen != generation_; });
    }
}

void ThreadContext::sync_threads() { barrier_.arrive_and_wait(); }

void SimtEngine::launch(Dim3 /*grid*/, Dim3 /*block*/, std::size_t /*shared_floats*/,
                        const Kernel & /*kernel*/) {
    throw NotImplementedError("M06", "SimtEngine::launch");
}

} // namespace accel
