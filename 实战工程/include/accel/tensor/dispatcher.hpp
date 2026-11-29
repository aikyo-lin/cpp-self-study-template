#pragma once

#include "accel/tensor/tensor.hpp"

#include <compare>
#include <functional>
#include <map>
#include <span>
#include <string>
#include <vector>

namespace accel {

enum class OpKind { Add, Mul, Relu, Silu, RmsNorm, Softmax, MatMul };

struct DispatchKey {
    OpKind op;
    DeviceType device;
    DType dtype;

    auto operator<=>(const DispatchKey &) const = default;
};

using KernelFn = std::function<Tensor(std::span<const Tensor> inputs, float scalar_param)>;

// Strategy + Self-Registering Factory Registry for (OpKind, DeviceType, DType) -> Kernel.
class Dispatcher {
  public:
    static Dispatcher &instance();

    void register_kernel(DispatchKey key, std::string impl_name, KernelFn fn);
    bool has_kernel(DispatchKey key) const;
    std::string kernel_name(DispatchKey key) const;

    Tensor call(OpKind op, std::span<const Tensor> inputs, float scalar_param = 0.0f) const;

  private:
    Dispatcher() = default;

    struct Entry {
        std::string impl_name;
        KernelFn fn;
    };
    std::map<DispatchKey, Entry> table_;
};

// Registers built-in CPU kernels once (idempotent).
void register_builtin_cpu_kernels();

// Convenience high-level operators routed through Dispatcher
Tensor op_add(const Tensor &a, const Tensor &b);
Tensor op_mul(const Tensor &a, const Tensor &b);
Tensor op_relu(const Tensor &a);
Tensor op_silu(const Tensor &a);
Tensor op_rmsnorm(const Tensor &x, const Tensor &weight, float eps = 1e-5f);
Tensor op_softmax(const Tensor &x);
Tensor op_matmul(const Tensor &a, const Tensor &b);

} // namespace accel
