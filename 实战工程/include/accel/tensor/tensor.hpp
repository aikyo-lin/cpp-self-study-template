#pragma once

#include "accel/core/types.hpp"
#include "accel/tensor/arena.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace accel {

enum class DType { F32, I8, I32 };
enum class DeviceType { CPU, SIMT_SIM, CUDA };

inline std::size_t dtype_bytes(DType dtype) {
    switch (dtype) {
    case DType::F32:
        return 4;
    case DType::I8:
        return 1;
    case DType::I32:
        return 4;
    }
    throw std::invalid_argument("unknown DType");
}

// Physical byte storage (Handle-Body separation).
// Can own aligned heap memory or borrow an ArenaAllocator slab safely within Arena scope.
class Storage {
  public:
    static std::shared_ptr<Storage> create_aligned(std::size_t bytes,
                                                   std::size_t alignment = 64);
    static std::shared_ptr<Storage> from_arena(ArenaAllocator &arena, std::size_t bytes,
                                               std::size_t alignment = 64);
    ~Storage();

    Storage(const Storage &) = delete;
    Storage &operator=(const Storage &) = delete;

    std::byte *data() noexcept { return data_; }
    const std::byte *data() const noexcept { return data_; }
    std::size_t size_bytes() const noexcept { return bytes_; }

  private:
    Storage(std::byte *ptr, std::size_t bytes, bool owns_memory, std::size_t alignment)
        : data_(ptr), bytes_(bytes), owns_memory_(owns_memory), alignment_(alignment) {}

    std::byte *data_ = nullptr;
    std::size_t bytes_ = 0;
    bool owns_memory_ = true;
    std::size_t alignment_ = 64;
};

std::size_t compute_numel(std::span<const std::size_t> shape);
std::vector<std::size_t> compute_contiguous_strides(std::span<const std::size_t> shape);
std::vector<std::size_t> broadcast_shapes(std::span<const std::size_t> a,
                                          std::span<const std::size_t> b);

// Arbitrary-rank Tensor supporting zero-copy strided views, transpose, slice, and broadcast.
class Tensor {
  public:
    Tensor() = default;

    static Tensor zeros(std::vector<std::size_t> shape, DType dtype = DType::F32,
                        DeviceType device = DeviceType::CPU);
    static Tensor from_f32(std::vector<std::size_t> shape, std::vector<float> values,
                           DeviceType device = DeviceType::CPU);
    static Tensor from_i8(std::vector<std::size_t> shape, std::vector<std::int8_t> values,
                          DeviceType device = DeviceType::CPU);
    static Tensor empty_in_arena(ArenaAllocator &arena, std::vector<std::size_t> shape,
                                 DType dtype = DType::F32);

    std::size_t rank() const noexcept { return shape_.size(); }
    std::size_t numel() const;
    DType dtype() const noexcept { return dtype_; }
    DeviceType device() const noexcept { return device_; }
    std::size_t offset_elements() const noexcept { return offset_; }

    std::span<const std::size_t> shape() const noexcept { return shape_; }
    std::span<const std::size_t> strides() const noexcept { return strides_; }
    std::size_t dim(std::size_t axis) const;

    bool is_contiguous() const noexcept;
    bool shares_storage(const Tensor &other) const noexcept {
        return storage_ != nullptr && storage_ == other.storage_;
    }

    // Zero-copy view transforms (no data copy, O(rank) metadata updates)
    Tensor transpose(std::size_t dim0, std::size_t dim1) const;
    Tensor slice(std::size_t axis, std::size_t start, std::size_t end) const;
    Tensor broadcast_to(std::vector<std::size_t> target_shape) const;
    Tensor reshape(std::vector<std::size_t> new_shape) const; // throws if non-contiguous

    // Deep copy into fresh contiguous storage
    Tensor clone() const;
    Tensor contiguous() const;

    // Element access (handles arbitrary strides & offset)
    std::size_t linear_offset(std::span<const std::size_t> indices) const;

    template <typename T> T &at(std::span<const std::size_t> indices) {
        check_dtype<T>();
        auto *ptr = reinterpret_cast<T *>(storage_->data());
        return ptr[linear_offset(indices)];
    }

    template <typename T> const T &at(std::span<const std::size_t> indices) const {
        check_dtype<T>();
        const auto *ptr = reinterpret_cast<const T *>(storage_->data());
        return ptr[linear_offset(indices)];
    }

    // Raw typed spans (only valid when contiguous and offset == 0)
    std::span<float> f32_span();
    std::span<const float> f32_span() const;
    std::span<std::int8_t> i8_span();
    std::span<const std::int8_t> i8_span() const;

    std::vector<float> to_f32_vector() const; // Materializes logical order even for views

  private:
    Tensor(std::shared_ptr<Storage> storage, std::vector<std::size_t> shape,
           std::vector<std::size_t> strides, std::size_t offset, DType dtype,
           DeviceType device)
        : storage_(std::move(storage)), shape_(std::move(shape)),
          strides_(std::move(strides)), offset_(offset), dtype_(dtype), device_(device) {}

    template <typename T> void check_dtype() const {
        if (!storage_) {
            throw std::out_of_range("empty Tensor storage");
        }
        if constexpr (std::is_same_v<T, float>) {
            if (dtype_ != DType::F32) throw std::invalid_argument("dtype mismatch: expected F32");
        } else if constexpr (std::is_same_v<T, std::int8_t>) {
            if (dtype_ != DType::I8) throw std::invalid_argument("dtype mismatch: expected I8");
        } else if constexpr (std::is_same_v<T, std::int32_t>) {
            if (dtype_ != DType::I32) throw std::invalid_argument("dtype mismatch: expected I32");
        } else {
            static_assert(!sizeof(T *), "Unsupported Tensor element type");
        }
    }

    std::shared_ptr<Storage> storage_;
    std::vector<std::size_t> shape_;
    std::vector<std::size_t> strides_;
    std::size_t offset_ = 0;
    DType dtype_ = DType::F32;
    DeviceType device_ = DeviceType::CPU;
};

} // namespace accel
