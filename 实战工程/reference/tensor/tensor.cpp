#include "accel/tensor/tensor.hpp"

#include <algorithm>
#include <cstring>
#include <new>
#include <stdexcept>

namespace accel {

std::shared_ptr<Storage> Storage::create_aligned(std::size_t bytes,
                                                 std::size_t alignment) {
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        throw std::invalid_argument("Storage alignment must be power of two");
    }
    std::byte *ptr = nullptr;
    if (bytes > 0) {
        ptr = static_cast<std::byte *>(
            ::operator new(bytes, std::align_val_t{alignment}));
        std::memset(ptr, 0, bytes);
    }
    return std::shared_ptr<Storage>(new Storage(ptr, bytes, true, alignment));
}

std::shared_ptr<Storage> Storage::from_arena(ArenaAllocator &arena, std::size_t bytes,
                                             std::size_t alignment) {
    void *raw = arena.allocate(bytes, alignment);
    return std::shared_ptr<Storage>(
        new Storage(static_cast<std::byte *>(raw), bytes, false, alignment));
}

Storage::~Storage() {
    if (owns_memory_ && data_) {
        ::operator delete(data_, std::align_val_t{alignment_});
        data_ = nullptr;
    }
}

std::size_t compute_numel(std::span<const std::size_t> shape) {
    if (std::find(shape.begin(), shape.end(), 0) != shape.end()) {
        return 0;
    }
    std::size_t n = 1;
    for (std::size_t d : shape) {
        n = checked_mul(n, d);
    }
    return n;
}

std::vector<std::size_t> compute_contiguous_strides(std::span<const std::size_t> shape) {
    std::vector<std::size_t> strides(shape.size(), 1);
    if (shape.empty()) {
        return strides;
    }
    std::size_t acc = 1;
    for (std::size_t idx = shape.size(); idx > 0; --idx) {
        const std::size_t d = idx - 1;
        strides[d] = acc;
        acc = checked_mul(acc, shape[d]);
    }
    return strides;
}

std::vector<std::size_t> broadcast_shapes(std::span<const std::size_t> a,
                                          std::span<const std::size_t> b) {
    const std::size_t out_rank = std::max(a.size(), b.size());
    std::vector<std::size_t> out(out_rank, 1);
    for (std::size_t k = 0; k < out_rank; ++k) {
        const std::size_t da = (k < a.size()) ? a[a.size() - 1 - k] : 1;
        const std::size_t db = (k < b.size()) ? b[b.size() - 1 - k] : 1;
        if (da == db) {
            out[out_rank - 1 - k] = da;
        } else if (da == 1) {
            out[out_rank - 1 - k] = db;
        } else if (db == 1) {
            out[out_rank - 1 - k] = da;
        } else {
            throw std::invalid_argument("incompatible broadcast dimensions");
        }
    }
    return out;
}

Tensor Tensor::zeros(std::vector<std::size_t> shape, DType dtype, DeviceType device) {
    const std::size_t n = compute_numel(shape);
    const std::size_t bytes = checked_mul(n, dtype_bytes(dtype));
    auto strides = compute_contiguous_strides(shape);
    auto storage = Storage::create_aligned(bytes, 64);
    return Tensor(std::move(storage), std::move(shape), std::move(strides), 0, dtype,
                  device);
}

Tensor Tensor::from_f32(std::vector<std::size_t> shape, std::vector<float> values,
                        DeviceType device) {
    const std::size_t n = compute_numel(shape);
    if (values.size() != n) {
        throw std::invalid_argument("Tensor::from_f32 shape/data size mismatch");
    }
    const std::size_t bytes = checked_mul(n, sizeof(float));
    auto storage = Storage::create_aligned(bytes, 64);
    if (bytes > 0) {
        std::memcpy(storage->data(), values.data(), bytes);
    }
    auto strides = compute_contiguous_strides(shape);
    return Tensor(std::move(storage), std::move(shape), std::move(strides), 0, DType::F32,
                  device);
}

Tensor Tensor::from_i8(std::vector<std::size_t> shape, std::vector<std::int8_t> values,
                       DeviceType device) {
    const std::size_t n = compute_numel(shape);
    if (values.size() != n) {
        throw std::invalid_argument("Tensor::from_i8 shape/data size mismatch");
    }
    const std::size_t bytes = n;
    auto storage = Storage::create_aligned(bytes, 64);
    if (bytes > 0) {
        std::memcpy(storage->data(), values.data(), bytes);
    }
    auto strides = compute_contiguous_strides(shape);
    return Tensor(std::move(storage), std::move(shape), std::move(strides), 0, DType::I8,
                  device);
}

Tensor Tensor::empty_in_arena(ArenaAllocator &arena, std::vector<std::size_t> shape,
                              DType dtype) {
    const std::size_t n = compute_numel(shape);
    const std::size_t bytes = checked_mul(n, dtype_bytes(dtype));
    auto strides = compute_contiguous_strides(shape);
    auto storage = Storage::from_arena(arena, bytes, 64);
    return Tensor(std::move(storage), std::move(shape), std::move(strides), 0, dtype,
                  DeviceType::CPU);
}

std::size_t Tensor::numel() const { return compute_numel(shape_); }

std::size_t Tensor::dim(std::size_t axis) const {
    if (axis >= shape_.size()) {
        throw std::out_of_range("dim axis out of range");
    }
    return shape_[axis];
}

bool Tensor::is_contiguous() const noexcept {
    if (shape_.empty()) {
        return true;
    }
    for (std::size_t d : shape_) {
        if (d == 0) {
            return true;
        }
    }
    std::size_t expected = 1;
    for (std::size_t idx = shape_.size(); idx > 0; --idx) {
        const std::size_t d = idx - 1;
        if (shape_[d] > 1 && strides_[d] != expected) {
            return false;
        }
        expected *= shape_[d];
    }
    return true;
}

Tensor Tensor::transpose(std::size_t dim0, std::size_t dim1) const {
    if (!storage_) {
        throw std::invalid_argument("cannot transpose empty Tensor");
    }
    if (dim0 >= shape_.size() || dim1 >= shape_.size()) {
        throw std::out_of_range("transpose axis out of range");
    }
    auto new_shape = shape_;
    auto new_strides = strides_;
    std::swap(new_shape[dim0], new_shape[dim1]);
    std::swap(new_strides[dim0], new_strides[dim1]);
    return Tensor(storage_, std::move(new_shape), std::move(new_strides), offset_, dtype_,
                  device_);
}

Tensor Tensor::slice(std::size_t axis, std::size_t start, std::size_t end) const {
    if (!storage_) {
        throw std::invalid_argument("cannot slice empty Tensor");
    }
    if (axis >= shape_.size()) {
        throw std::out_of_range("slice axis out of range");
    }
    if (start > end || end > shape_[axis]) {
        throw std::out_of_range("slice bounds out of range");
    }
    auto new_shape = shape_;
    new_shape[axis] = end - start;
    const std::size_t new_offset = checked_add(offset_, checked_mul(start, strides_[axis]));
    return Tensor(storage_, std::move(new_shape), strides_, new_offset, dtype_, device_);
}

Tensor Tensor::broadcast_to(std::vector<std::size_t> target_shape) const {
    if (!storage_) {
        throw std::invalid_argument("cannot broadcast empty Tensor");
    }
    if (target_shape.size() < shape_.size()) {
        throw std::invalid_argument("cannot broadcast to lower rank");
    }
    const std::size_t pad = target_shape.size() - shape_.size();
    std::vector<std::size_t> new_strides(target_shape.size(), 0);
    for (std::size_t i = 0; i < shape_.size(); ++i) {
        const std::size_t src_dim = shape_[i];
        const std::size_t dst_dim = target_shape[pad + i];
        if (src_dim == dst_dim) {
            new_strides[pad + i] = strides_[i];
        } else if (src_dim == 1) {
            new_strides[pad + i] = 0; // stride-0 broadcasts seamlessly!
        } else {
            throw std::invalid_argument("incompatible dimension for broadcast_to");
        }
    }
    return Tensor(storage_, std::move(target_shape), std::move(new_strides), offset_,
                  dtype_, device_);
}

Tensor Tensor::reshape(std::vector<std::size_t> new_shape) const {
    if (!storage_) {
        throw std::invalid_argument("cannot reshape empty Tensor");
    }
    if (!is_contiguous()) {
        throw std::invalid_argument("cannot reshape non-contiguous Tensor without clone");
    }
    if (compute_numel(new_shape) != numel()) {
        throw std::invalid_argument("reshape element count mismatch");
    }
    auto new_strides = compute_contiguous_strides(new_shape);
    return Tensor(storage_, std::move(new_shape), std::move(new_strides), offset_, dtype_,
                  device_);
}

std::size_t Tensor::linear_offset(std::span<const std::size_t> indices) const {
    if (indices.size() != shape_.size()) {
        throw std::out_of_range("index rank mismatch");
    }
    std::size_t pos = offset_;
    for (std::size_t d = 0; d < shape_.size(); ++d) {
        if (indices[d] >= shape_[d]) {
            throw std::out_of_range("tensor index out of bounds");
        }
        pos = checked_add(pos, checked_mul(indices[d], strides_[d]));
    }
    const std::size_t max_elems = storage_->size_bytes() / dtype_bytes(dtype_);
    if (pos >= max_elems) {
        throw std::out_of_range("tensor linear offset exceeds storage capacity");
    }
    return pos;
}

std::vector<float> Tensor::to_f32_vector() const {
    check_dtype<float>();
    const std::size_t n = numel();
    std::vector<float> out;
    if (n == 0) {
        return out;
    }
    out.resize(n);
    const auto *src = reinterpret_cast<const float *>(storage_->data());
    if (shape_.empty()) {
        out[0] = src[offset_];
        return out;
    }
    std::vector<std::size_t> coords(shape_.size(), 0);
    for (std::size_t linear = 0; linear < n; ++linear) {
        std::size_t pos = offset_;
        for (std::size_t d = 0; d < shape_.size(); ++d) {
            pos += coords[d] * strides_[d];
        }
        out[linear] = src[pos];
        for (std::size_t idx = shape_.size(); idx > 0; --idx) {
            const std::size_t d = idx - 1;
            if (++coords[d] < shape_[d]) {
                break;
            }
            coords[d] = 0;
        }
    }
    return out;
}

Tensor Tensor::clone() const {
    if (!storage_) {
        return Tensor{};
    }
    if (dtype_ == DType::F32) {
        return Tensor::from_f32(shape_, to_f32_vector(), device_);
    }
    const std::size_t n = numel();
    const std::size_t elem_b = dtype_bytes(dtype_);
    auto dst_storage = Storage::create_aligned(checked_mul(n, elem_b), 64);
    if (n > 0) {
        const std::byte *src = storage_->data();
        std::byte *dst = dst_storage->data();
        if (shape_.empty()) {
            std::memcpy(dst, src + offset_ * elem_b, elem_b);
        } else {
            std::vector<std::size_t> coords(shape_.size(), 0);
            for (std::size_t linear = 0; linear < n; ++linear) {
                std::size_t pos = offset_;
                for (std::size_t d = 0; d < shape_.size(); ++d) {
                    pos += coords[d] * strides_[d];
                }
                std::memcpy(dst + linear * elem_b, src + pos * elem_b, elem_b);
                for (std::size_t idx = shape_.size(); idx > 0; --idx) {
                    const std::size_t d = idx - 1;
                    if (++coords[d] < shape_[d]) {
                        break;
                    }
                    coords[d] = 0;
                }
            }
        }
    }
    return Tensor(std::move(dst_storage), shape_, compute_contiguous_strides(shape_), 0,
                  dtype_, device_);
}

Tensor Tensor::contiguous() const {
    if (is_contiguous() && offset_ == 0) {
        return *this;
    }
    return clone();
}

std::span<float> Tensor::f32_span() {
    check_dtype<float>();
    if (!is_contiguous() || offset_ != 0) {
        throw std::invalid_argument("f32_span requires contiguous offset-0 Tensor");
    }
    return std::span<float>(reinterpret_cast<float *>(storage_->data()), numel());
}

std::span<const float> Tensor::f32_span() const {
    check_dtype<float>();
    if (!is_contiguous() || offset_ != 0) {
        throw std::invalid_argument("f32_span requires contiguous offset-0 Tensor");
    }
    return std::span<const float>(reinterpret_cast<const float *>(storage_->data()), numel());
}

std::span<std::int8_t> Tensor::i8_span() {
    check_dtype<std::int8_t>();
    if (!is_contiguous() || offset_ != 0) {
        throw std::invalid_argument("i8_span requires contiguous offset-0 Tensor");
    }
    return std::span<std::int8_t>(reinterpret_cast<std::int8_t *>(storage_->data()), numel());
}

std::span<const std::int8_t> Tensor::i8_span() const {
    check_dtype<std::int8_t>();
    if (!is_contiguous() || offset_ != 0) {
        throw std::invalid_argument("i8_span requires contiguous offset-0 Tensor");
    }
    return std::span<const std::int8_t>(
        reinterpret_cast<const std::int8_t *>(storage_->data()), numel());
}

} // namespace accel
