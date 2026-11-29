#include "accel/tensor/arena.hpp"
#include "accel/core/types.hpp"

namespace accel {

ArenaAllocator::ArenaAllocator(std::size_t capacity_bytes, std::size_t base_alignment)
    : capacity_(capacity_bytes), base_alignment_(base_alignment) {
    // TODO(M03): allocate aligned contiguous buffer via ::operator new
}

ArenaAllocator::~ArenaAllocator() {
    // TODO(M03): release buffer_ via ::operator delete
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

void *ArenaAllocator::allocate(std::size_t /*bytes*/, std::size_t /*alignment*/) {
    throw NotImplementedError("M03", "ArenaAllocator::allocate");
}

void ArenaAllocator::rewind(std::size_t /*checkpoint*/) {
    throw NotImplementedError("M03", "ArenaAllocator::rewind");
}

} // namespace accel
