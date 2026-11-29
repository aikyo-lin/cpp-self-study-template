#include "accel/tensor/dispatcher.hpp"
#include "accel/core/cpu_gemm.hpp"
#include "accel/core/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <mutex>
#include <stdexcept>

namespace accel {

Dispatcher &Dispatcher::instance() {
    static Dispatcher inst;
    return inst;
}

void Dispatcher::register_kernel(DispatchKey key, std::string impl_name, KernelFn fn) {
    if (!fn) {
        throw std::invalid_argument("cannot register null kernel");
    }
    auto [it, inserted] =
        table_.emplace(key, Entry{std::move(impl_name), std::move(fn)});
    if (!inserted) {
        it->second = Entry{std::move(impl_name), std::move(fn)};
    }
}

bool Dispatcher::has_kernel(DispatchKey key) const {
    return table_.find(key) != table_.end();
}

std::string Dispatcher::kernel_name(DispatchKey key) const {
    auto it = table_.find(key);
    if (it == table_.end()) {
        throw std::out_of_range("kernel not registered");
    }
    return it->second.impl_name;
}

Tensor Dispatcher::call(OpKind op, std::span<const Tensor> inputs,
                        float scalar_param) const {
    if (inputs.empty()) {
        throw std::invalid_argument("Dispatcher::call requires at least one input");
    }
    const DeviceType dev = inputs[0].device();
    const DType dt = inputs[0].dtype();
    for (const auto &t : inputs) {
        if (t.device() != dev || t.dtype() != dt) {
            throw std::invalid_argument("all inputs to dispatched op must match device/dtype");
        }
    }
    auto it = table_.find(DispatchKey{op, dev, dt});
    if (it == table_.end()) {
        throw std::runtime_error("no kernel registered for requested (OpKind, Device, DType)");
    }
    return it->second.fn(inputs, scalar_param);
}

void register_builtin_cpu_kernels() {
    static std::once_flag flag;
    std::call_once(flag, [] {
        auto &d = Dispatcher::instance();

        d.register_kernel(
            {OpKind::Add, DeviceType::CPU, DType::F32}, "cpu_f32_broadcast_add",
            [](std::span<const Tensor> ins, float) -> Tensor {
                if (ins.size() != 2) throw std::invalid_argument("Add needs 2 inputs");
                auto out_shape = broadcast_shapes(ins[0].shape(), ins[1].shape());
                auto a = ins[0].broadcast_to(out_shape).to_f32_vector();
                auto b = ins[1].broadcast_to(out_shape).to_f32_vector();
                for (std::size_t i = 0; i < a.size(); ++i) a[i] += b[i];
                return Tensor::from_f32(std::move(out_shape), std::move(a));
            });

        d.register_kernel(
            {OpKind::Mul, DeviceType::CPU, DType::F32}, "cpu_f32_broadcast_mul",
            [](std::span<const Tensor> ins, float) -> Tensor {
                if (ins.size() != 2) throw std::invalid_argument("Mul needs 2 inputs");
                auto out_shape = broadcast_shapes(ins[0].shape(), ins[1].shape());
                auto a = ins[0].broadcast_to(out_shape).to_f32_vector();
                auto b = ins[1].broadcast_to(out_shape).to_f32_vector();
                for (std::size_t i = 0; i < a.size(); ++i) a[i] *= b[i];
                return Tensor::from_f32(std::move(out_shape), std::move(a));
            });

        d.register_kernel(
            {OpKind::Relu, DeviceType::CPU, DType::F32}, "cpu_f32_relu",
            [](std::span<const Tensor> ins, float) -> Tensor {
                if (ins.size() != 1) throw std::invalid_argument("Relu needs 1 input");
                auto v = ins[0].to_f32_vector();
                for (float &x : v) x = std::max(0.0f, x);
                return Tensor::from_f32(
                    std::vector<std::size_t>(ins[0].shape().begin(), ins[0].shape().end()),
                    std::move(v));
            });

        d.register_kernel(
            {OpKind::Silu, DeviceType::CPU, DType::F32}, "cpu_f32_silu",
            [](std::span<const Tensor> ins, float) -> Tensor {
                if (ins.size() != 1) throw std::invalid_argument("Silu needs 1 input");
                auto v = ins[0].to_f32_vector();
                for (float &x : v) x = x / (1.0f + std::exp(-x));
                return Tensor::from_f32(
                    std::vector<std::size_t>(ins[0].shape().begin(), ins[0].shape().end()),
                    std::move(v));
            });

        d.register_kernel(
            {OpKind::RmsNorm, DeviceType::CPU, DType::F32}, "cpu_f32_rmsnorm",
            [](std::span<const Tensor> ins, float eps) -> Tensor {
                if (ins.size() != 2) throw std::invalid_argument("RmsNorm needs x and weight");
                if (ins[0].rank() == 0 || ins[1].rank() != 1 ||
                    ins[0].dim(ins[0].rank() - 1) != ins[1].dim(0)) {
                    throw std::invalid_argument("RmsNorm shape mismatch");
                }
                const std::size_t hidden = ins[1].dim(0);
                auto x = ins[0].to_f32_vector();
                auto w = ins[1].to_f32_vector();
                if (hidden > 0) {
                    const std::size_t rows = x.size() / hidden;
                    for (std::size_t r = 0; r < rows; ++r) {
                        double sq_sum = 0.0;
                        for (std::size_t c = 0; c < hidden; ++c) {
                            const double v = x[r * hidden + c];
                            sq_sum += v * v;
                        }
                        const float inv_rms = static_cast<float>(
                            1.0 / std::sqrt(sq_sum / static_cast<double>(hidden) + eps));
                        for (std::size_t c = 0; c < hidden; ++c) {
                            x[r * hidden + c] = x[r * hidden + c] * inv_rms * w[c];
                        }
                    }
                }
                return Tensor::from_f32(
                    std::vector<std::size_t>(ins[0].shape().begin(), ins[0].shape().end()),
                    std::move(x));
            });

        d.register_kernel(
            {OpKind::Softmax, DeviceType::CPU, DType::F32}, "cpu_f32_softmax",
            [](std::span<const Tensor> ins, float) -> Tensor {
                if (ins.size() != 1 || ins[0].rank() == 0) {
                    throw std::invalid_argument("Softmax needs >= 1D tensor");
                }
                const std::size_t cols = ins[0].dim(ins[0].rank() - 1);
                auto x = ins[0].to_f32_vector();
                if (cols > 0) {
                    const std::size_t rows = x.size() / cols;
                    for (std::size_t r = 0; r < rows; ++r) {
                        float *row = x.data() + r * cols;
                        float max_v = row[0];
                        for (std::size_t c = 1; c < cols; ++c) {
                            max_v = std::max(max_v, row[c]);
                        }
                        double sum_exp = 0.0;
                        for (std::size_t c = 0; c < cols; ++c) {
                            row[c] = std::exp(row[c] - max_v);
                            sum_exp += row[c];
                        }
                        const float inv = static_cast<float>(1.0 / sum_exp);
                        for (std::size_t c = 0; c < cols; ++c) {
                            row[c] *= inv;
                        }
                    }
                }
                return Tensor::from_f32(
                    std::vector<std::size_t>(ins[0].shape().begin(), ins[0].shape().end()),
                    std::move(x));
            });

        d.register_kernel(
            {OpKind::MatMul, DeviceType::CPU, DType::F32}, "cpu_f32_packed_4x4",
            [](std::span<const Tensor> ins, float) -> Tensor {
                if (ins.size() != 2 || ins[0].rank() != 2 || ins[1].rank() != 2) {
                    throw std::invalid_argument("MatMul requires two 2D tensors");
                }
                const std::size_t m = ins[0].dim(0);
                const std::size_t k = ins[0].dim(1);
                if (ins[1].dim(0) != k) {
                    throw std::invalid_argument("MatMul inner dimension mismatch");
                }
                const std::size_t n = ins[1].dim(1);
                auto a = ins[0].contiguous();
                auto b = ins[1].contiguous();
                std::vector<float> c(checked_mul(m, n), 0.0f);
                gemm_packed_4x4(a.f32_span(), b.f32_span(), c, m, k, n);
                return Tensor::from_f32({m, n}, std::move(c));
            });
    });
}

Tensor op_add(const Tensor &a, const Tensor &b) {
    register_builtin_cpu_kernels();
    std::array<Tensor, 2> ins{a, b};
    return Dispatcher::instance().call(OpKind::Add, ins);
}
Tensor op_mul(const Tensor &a, const Tensor &b) {
    register_builtin_cpu_kernels();
    std::array<Tensor, 2> ins{a, b};
    return Dispatcher::instance().call(OpKind::Mul, ins);
}
Tensor op_relu(const Tensor &a) {
    register_builtin_cpu_kernels();
    std::array<Tensor, 1> ins{a};
    return Dispatcher::instance().call(OpKind::Relu, ins);
}
Tensor op_silu(const Tensor &a) {
    register_builtin_cpu_kernels();
    std::array<Tensor, 1> ins{a};
    return Dispatcher::instance().call(OpKind::Silu, ins);
}
Tensor op_rmsnorm(const Tensor &x, const Tensor &weight, float eps) {
    register_builtin_cpu_kernels();
    std::array<Tensor, 2> ins{x, weight};
    return Dispatcher::instance().call(OpKind::RmsNorm, ins, eps);
}
Tensor op_softmax(const Tensor &x) {
    register_builtin_cpu_kernels();
    std::array<Tensor, 1> ins{x};
    return Dispatcher::instance().call(OpKind::Softmax, ins);
}
Tensor op_matmul(const Tensor &a, const Tensor &b) {
    register_builtin_cpu_kernels();
    std::array<Tensor, 2> ins{a, b};
    return Dispatcher::instance().call(OpKind::MatMul, ins);
}

} // namespace accel
