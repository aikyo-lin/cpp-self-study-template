#include "accel/tensor/dispatcher.hpp"

#include <array>

namespace accel {

Dispatcher &Dispatcher::instance() {
    static Dispatcher inst;
    return inst;
}

void Dispatcher::register_kernel(DispatchKey /*key*/, std::string /*impl_name*/,
                                 KernelFn /*fn*/) {
    throw NotImplementedError("M04", "Dispatcher::register_kernel");
}

bool Dispatcher::has_kernel(DispatchKey /*key*/) const { return false; }

std::string Dispatcher::kernel_name(DispatchKey /*key*/) const { return {}; }

Tensor Dispatcher::call(OpKind /*op*/, std::span<const Tensor> /*inputs*/,
                        float /*scalar_param*/) const {
    throw NotImplementedError("M04", "Dispatcher::call");
}

void register_builtin_cpu_kernels() {}

Tensor op_add(const Tensor &a, const Tensor &b) {
    std::array<Tensor, 2> ins{a, b};
    return Dispatcher::instance().call(OpKind::Add, ins);
}
Tensor op_mul(const Tensor &a, const Tensor &b) {
    std::array<Tensor, 2> ins{a, b};
    return Dispatcher::instance().call(OpKind::Mul, ins);
}
Tensor op_relu(const Tensor &a) {
    std::array<Tensor, 1> ins{a};
    return Dispatcher::instance().call(OpKind::Relu, ins);
}
Tensor op_silu(const Tensor &a) {
    std::array<Tensor, 1> ins{a};
    return Dispatcher::instance().call(OpKind::Silu, ins);
}
Tensor op_rmsnorm(const Tensor &x, const Tensor &weight, float eps) {
    std::array<Tensor, 2> ins{x, weight};
    return Dispatcher::instance().call(OpKind::RmsNorm, ins, eps);
}
Tensor op_softmax(const Tensor &x) {
    std::array<Tensor, 1> ins{x};
    return Dispatcher::instance().call(OpKind::Softmax, ins);
}
Tensor op_matmul(const Tensor &a, const Tensor &b) {
    std::array<Tensor, 2> ins{a, b};
    return Dispatcher::instance().call(OpKind::MatMul, ins);
}

} // namespace accel
