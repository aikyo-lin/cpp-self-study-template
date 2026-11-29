#pragma once

#include <cstddef>
#include <cstdint>

namespace accel {

// Bump/Arena allocator backed by a single aligned contiguous memory region.
// Eliminates heap fragmentation and malloc/free latency on inference hot paths.
class ArenaAllocator {
  public:
    explicit ArenaAllocator(std::size_t capacity_bytes, std::size_t base_alignment = 128);
    ~ArenaAllocator();

    ArenaAllocator(const ArenaAllocator &) = delete;
    ArenaAllocator &operator=(const ArenaAllocator &) = delete;
    ArenaAllocator(ArenaAllocator &&other) noexcept;
    ArenaAllocator &operator=(ArenaAllocator &&other) noexcept;

    void *allocate(std::size_t bytes, std::size_t alignment = 64);

    std::size_t save_checkpoint() const noexcept { return offset_; }
    void rewind(std::size_t checkpoint);
    void reset() noexcept { offset_ = 0; }

    std::size_t capacity_bytes() const noexcept { return capacity_; }
    std::size_t used_bytes() const noexcept { return offset_; }
    std::size_t peak_bytes() const noexcept { return peak_; }

  private:
    std::byte *buffer_ = nullptr;
    std::size_t capacity_ = 0;
    std::size_t base_alignment_ = 128;
    std::size_t offset_ = 0;
    std::size_t peak_ = 0;
};

class ScopedArenaScope {
  public:
    explicit ScopedArenaScope(ArenaAllocator &arena)
        : arena_(arena), checkpoint_(arena.save_checkpoint()) {}
    ~ScopedArenaScope() { arena_.rewind(checkpoint_); }

    ScopedArenaScope(const ScopedArenaScope &) = delete;
    ScopedArenaScope &operator=(const ScopedArenaScope &) = delete;

  private:
    ArenaAllocator &arena_;
    std::size_t checkpoint_;
};

} // namespace accel
