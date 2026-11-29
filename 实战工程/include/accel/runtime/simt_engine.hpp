#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <vector>

namespace accel {

struct Dim3 {
    std::uint32_t x = 1;
    std::uint32_t y = 1;
    std::uint32_t z = 1;

    std::size_t total() const noexcept {
        return static_cast<std::size_t>(x) * y * z;
    }
};

// Simulates per-block shared memory with 32-bank conflict detection (4 bytes per bank).
class SharedMemoryBanked {
  public:
    explicit SharedMemoryBanked(std::size_t num_floats, std::uint32_t num_banks = 32);

    float read(std::size_t index, std::uint32_t warp_lane) const;
    void write(std::size_t index, float value, std::uint32_t warp_lane);

    // Inspects bank conflict count for an arbitrary vector of word indices accessed simultaneously by a warp.
    static std::size_t count_warp_bank_conflicts(const std::vector<std::size_t> &word_indices,
                                                 std::uint32_t num_banks = 32);

    std::size_t size() const noexcept { return data_.size(); }

  private:
    std::vector<float> data_;
    std::uint32_t num_banks_;
};

// Sense-reversing reusable thread-block barrier (__syncthreads() equivalent).
class BlockBarrier {
  public:
    explicit BlockBarrier(std::size_t num_threads);
    void arrive_and_wait();

  private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::size_t threshold_;
    std::size_t count_;
    std::size_t generation_ = 0;
};

struct ThreadContext {
    Dim3 grid_dim;
    Dim3 block_dim;
    Dim3 block_idx;
    Dim3 thread_idx;
    SharedMemoryBanked &smem;

    std::uint32_t linear_tid() const noexcept {
        return thread_idx.x + block_dim.x * (thread_idx.y + block_dim.y * thread_idx.z);
    }

    void sync_threads();

  private:
    friend class SimtEngine;
    ThreadContext(Dim3 gd, Dim3 bd, Dim3 bi, Dim3 ti, SharedMemoryBanked &s,
                  BlockBarrier &b)
        : grid_dim(gd), block_dim(bd), block_idx(bi), thread_idx(ti), smem(s),
          barrier_(b) {}

    BlockBarrier &barrier_;
};

// Software SIMT execution simulator running CUDA-like kernels on CPU threads with __syncthreads() barrier.
class SimtEngine {
  public:
    using Kernel = std::function<void(ThreadContext &)>;

    static void launch(Dim3 grid, Dim3 block, std::size_t shared_floats, const Kernel &kernel);
};

} // namespace accel
