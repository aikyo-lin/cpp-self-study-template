#include "accel/tensor/tensor.hpp"

namespace accel {

std::shared_ptr<Storage> Storage::create_aligned(std::size_t /*bytes*/,
                                                 std::size_t /*alignment*/) {
    throw NotImplementedError("M03", "Storage::create_aligned");
}

std::shared_ptr<Storage> Storage::from_arena(ArenaAllocator & /*arena*/,
                                             std::size_t /*bytes*/,
                                             std::size_t /*alignment*/) {
    throw NotImplementedError("M03", "Storage::from_arena");
}

Storage::~Storage() {
    (void)owns_memory_;
    (void)alignment_;
}

std::size_t compute_numel(std::span<const std::size_t> /*shape*/) {
    throw NotImplementedError("M03", "compute_numel");
}

std::vector<std::size_t> compute_contiguous_strides(std::span<const std::size_t> /*shape*/) {
    throw NotImplementedError("M03", "compute_contiguous_strides");
}

std::vector<std::size_t> broadcast_shapes(std::span<const std::size_t> /*a*/,
                                          std::span<const std::size_t> /*b*/) {
    throw NotImplementedError("M03", "broadcast_shapes");
}

Tensor Tensor::zeros(std::vector<std::size_t> /*shape*/, DType /*dtype*/,
                     DeviceType /*device*/) {
    throw NotImplementedError("M03", "Tensor::zeros");
}

Tensor Tensor::from_f32(std::vector<std::size_t> /*shape*/,
                        std::vector<float> /*values*/, DeviceType /*device*/) {
    throw NotImplementedError("M03", "Tensor::from_f32");
}

Tensor Tensor::from_i8(std::vector<std::size_t> /*shape*/,
                       std::vector<std::int8_t> /*values*/, DeviceType /*device*/) {
    throw NotImplementedError("M03", "Tensor::from_i8");
}

Tensor Tensor::empty_in_arena(ArenaAllocator & /*arena*/,
                              std::vector<std::size_t> /*shape*/, DType /*dtype*/) {
    throw NotImplementedError("M03", "Tensor::empty_in_arena");
}

std::size_t Tensor::numel() const { return compute_numel(shape_); }

std::size_t Tensor::dim(std::size_t axis) const {
    if (axis >= shape_.size()) throw std::out_of_range("dim axis out of range");
    return shape_[axis];
}

bool Tensor::is_contiguous() const noexcept { return false; }

Tensor Tensor::transpose(std::size_t /*dim0*/, std::size_t /*dim1*/) const {
    throw NotImplementedError("M03", "Tensor::transpose");
}

Tensor Tensor::slice(std::size_t /*axis*/, std::size_t /*start*/,
                     std::size_t /*end*/) const {
    throw NotImplementedError("M03", "Tensor::slice");
}

Tensor Tensor::broadcast_to(std::vector<std::size_t> /*target_shape*/) const {
    throw NotImplementedError("M03", "Tensor::broadcast_to");
}

Tensor Tensor::reshape(std::vector<std::size_t> /*new_shape*/) const {
    throw NotImplementedError("M03", "Tensor::reshape");
}

Tensor Tensor::clone() const { throw NotImplementedError("M03", "Tensor::clone"); }

Tensor Tensor::contiguous() const {
    throw NotImplementedError("M03", "Tensor::contiguous");
}

std::size_t Tensor::linear_offset(std::span<const std::size_t> /*indices*/) const {
    throw NotImplementedError("M03", "Tensor::linear_offset");
}

std::span<float> Tensor::f32_span() {
    throw NotImplementedError("M03", "Tensor::f32_span");
}
std::span<const float> Tensor::f32_span() const {
    throw NotImplementedError("M03", "Tensor::f32_span");
}
std::span<std::int8_t> Tensor::i8_span() {
    throw NotImplementedError("M03", "Tensor::i8_span");
}
std::span<const std::int8_t> Tensor::i8_span() const {
    throw NotImplementedError("M03", "Tensor::i8_span");
}

std::vector<float> Tensor::to_f32_vector() const {
    throw NotImplementedError("M03", "Tensor::to_f32_vector");
}

} // namespace accel
