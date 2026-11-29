#include "accel/tensor/arena.hpp"
#include "accel/core/types.hpp"

#include <new>
#include <stdexcept>
#include <utility>

namespace accel {

ArenaAllocator::ArenaAllocator(std::size_t capacity_bytes, std::size_t base_alignment)
    : capacity_(capacity_bytes), base_alignment_(base_alignment) {
    if (base_alignment == 0 || (base_alignment & (base_alignment - 1)) != 0) {
        throw std::invalid_argument("Arena base alignment must be power of two");
    }
    if (capacity_bytes > 0) {
        buffer_ = static_cast<std::byte *>(
            ::operator new(capacity_bytes, std::align_val_t{base_alignment}));
    }
}

ArenaAllocator::~ArenaAllocator() {
    if (buffer_) {
        ::operator delete(buffer_, std::align_val_t{base_alignment_});
        buffer_ = nullptr;
    }
}

ArenaAllocator::ArenaAllocator(ArenaAllocator &&other) noexcept
    : buffer_(other.buffer_), capacity_(other.capacity_),
      base_alignment_(other.base_alignment_), offset_(other.offset_),
      peak_(other.peak_) {
    other.buffer_ = nullptr;
    other.capacity_ = 0;
    other.offset_ = 0;
    other.peak_ = 0;
}

ArenaAllocator &ArenaAllocator::operator=(ArenaAllocator &&other) noexcept {
    if (this != &other) {
        if (buffer_) {
            ::operator delete(buffer_, std::align_val_t{base_alignment_});
        }
        buffer_ = other.buffer_;
        capacity_ = other.capacity_;
        base_alignment_ = other.base_alignment_;
        offset_ = other.offset_;
        peak_ = other.peak_;
        other.buffer_ = nullptr;
        other.capacity_ = 0;
        other.offset_ = 0;
        other.peak_ = 0;
    }
    return *this;
}

void *ArenaAllocator::allocate(std::size_t bytes, std::size_t alignment) {
    if (alignment == 0 || (alignment & (alignment - 1)) != 0 ||
        alignment > base_alignment_) {
        throw std::invalid_argument(
            "Requested alignment must be a power of two <= base_alignment");
    }
    const std::size_t aligned_offset = align_up(offset_, alignment);
    if (aligned_offset > capacity_ || bytes > capacity_ - aligned_offset) {
        throw std::bad_alloc();
    }
    offset_ = aligned_offset + bytes;
    if (offset_ > peak_) {
        peak_ = offset_;
    }
    return buffer_ ? (buffer_ + aligned_offset) : nullptr;
}

void ArenaAllocator::rewind(std::size_t checkpoint) {
    if (checkpoint > offset_) {
        throw std::invalid_argument("Arena checkpoint exceeds current offset");
    }
    offset_ = checkpoint;
}

} // namespace accel
