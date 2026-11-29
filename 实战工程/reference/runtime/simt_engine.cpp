#include "accel/runtime/simt_engine.hpp"
#include "accel/core/types.hpp"

#include <algorithm>
#include <stdexcept>
#include <thread>
#include <vector>

namespace accel {

SharedMemoryBanked::SharedMemoryBanked(std::size_t num_floats, std::uint32_t num_banks)
    : data_(num_floats, 0.0f), num_banks_(num_banks) {
    if (num_banks == 0) {
        throw std::invalid_argument("num_banks must be >= 1");
    }
}

float SharedMemoryBanked::read(std::size_t index, std::uint32_t /*warp_lane*/) const {
    (void)num_banks_;
    if (index >= data_.size()) {
        throw std::out_of_range("shared memory read out of bounds");
    }
    return data_[index];
}

void SharedMemoryBanked::write(std::size_t index, float value,
                               std::uint32_t /*warp_lane*/) {
    if (index >= data_.size()) {
        throw std::out_of_range("shared memory write out of bounds");
    }
    data_[index] = value;
}

std::size_t SharedMemoryBanked::count_warp_bank_conflicts(
    const std::vector<std::size_t> &word_indices, std::uint32_t num_banks) {
    if (num_banks == 0) {
        throw std::invalid_argument("num_banks must be >= 1");
    }
    if (word_indices.empty()) {
        return 0;
    }
    // Distinct word addresses mapping to the same bank cause serialization (N-way conflict = N-1 extra cycles).
    // Identical word addresses across lanes broadcast without conflict!
    std::vector<std::vector<std::size_t>> distinct_per_bank(num_banks);
    for (std::size_t addr : word_indices) {
        const std::size_t bank = addr % num_banks;
        auto &bucket = distinct_per_bank[bank];
        if (std::find(bucket.begin(), bucket.end(), addr) == bucket.end()) {
            bucket.push_back(addr);
        }
    }
    std::size_t max_ways = 1;
    for (const auto &bucket : distinct_per_bank) {
        max_ways = std::max(max_ways, bucket.size());
    }
    return max_ways > 0 ? (max_ways - 1) : 0;
}

BlockBarrier::BlockBarrier(std::size_t num_threads)
    : threshold_(num_threads), count_(num_threads) {
    if (num_threads == 0) {
        throw std::invalid_argument("BlockBarrier requires >= 1 thread");
    }
}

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

void SimtEngine::launch(Dim3 grid, Dim3 block, std::size_t shared_floats,
                        const Kernel &kernel) {
    if (!kernel) {
        throw std::invalid_argument("SimtEngine::launch requires non-null kernel");
    }
    const std::size_t total_blocks = grid.total();
    const std::size_t total_threads = block.total();
    if (total_blocks == 0 || total_threads == 0) {
        throw std::invalid_argument("grid and block dimensions must be non-zero");
    }
    if (total_threads > 256) {
        throw std::invalid_argument("CPU SIMT simulator caps threads per block at 256");
    }

    for (std::uint32_t bz = 0; bz < grid.z; ++bz) {
        for (std::uint32_t by = 0; by < grid.y; ++by) {
            for (std::uint32_t bx = 0; bx < grid.x; ++bx) {
                SharedMemoryBanked smem(shared_floats, 32);
                BlockBarrier block_barrier(total_threads);
                std::vector<std::jthread> workers;
                workers.reserve(total_threads);

                for (std::uint32_t tz = 0; tz < block.z; ++tz) {
                    for (std::uint32_t ty = 0; ty < block.y; ++ty) {
                        for (std::uint32_t tx = 0; tx < block.x; ++tx) {
                            const Dim3 bi{bx, by, bz};
                            const Dim3 ti{tx, ty, tz};
                            workers.emplace_back(
                                [grid, block, bi, ti, &smem, &block_barrier, &kernel] {
                                    ThreadContext ctx(grid, block, bi, ti, smem,
                                                      block_barrier);
                                    kernel(ctx);
                                });
                        }
                    }
                }
                // workers (~jthread) automatically join before moving to the next block
            }
        }
    }
}

} // namespace accel
