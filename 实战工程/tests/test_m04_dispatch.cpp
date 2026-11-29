#include "accel/core/types.hpp"
#include "accel/tensor/dispatcher.hpp"
#include "accel/tensor/small_callable.hpp"

#include <array>
#include <iostream>
#include <vector>

int main() {
    using namespace accel;

    // 1. Hand-rolled SmallCallable Type Erasure (inline SBO vs heap fallback)
    {
        int x = 10;
        SmallCallable<int(int)> small([x](int y) noexcept { return x + y; });
        expect(!small.uses_heap(), "small capture fits inline without heap allocation");
        expect(small(5) == 15, "SmallCallable inline invoke");

        SmallCallable<int(int)> moved = std::move(small);
        expect(!small, "moved-from SmallCallable is empty");
        expect(moved(7) == 17, "moved SmallCallable works");

        std::array<double, 16> big_capture{};
        big_capture[0] = 42.0;
        SmallCallable<double()> large([big_capture]() { return big_capture[0]; });
        expect(large.uses_heap(), "oversized capture falls back to heap safely");
        expect(approx_equal(large(), 42.0), "large SmallCallable invoke");
    }

    // 2. Dispatcher + Broadcast Add + RmsNorm + Softmax + MatMul
    register_builtin_cpu_kernels();
    expect(Dispatcher::instance().has_kernel({OpKind::MatMul, DeviceType::CPU, DType::F32}),
           "CPU MatMul registered");

    Tensor x = Tensor::from_f32({2, 3}, {1.0f, 2.0f, 3.0f, -1.0f, 0.0f, 1.0f});
    Tensor b = Tensor::from_f32({3}, {10.0f, 20.0f, 30.0f});
    Tensor y = op_add(x, b);
    expect(approx_equal(y.at<float>(std::vector<std::size_t>{1, 2}), 31.0f),
           "dispatched broadcast add");

    Tensor w = Tensor::from_f32({3}, {1.0f, 1.0f, 1.0f});
    Tensor rn = op_rmsnorm(x, w, 1e-5f);
    // Row 0: rms = sqrt((1+4+9)/3) = sqrt(14/3) ≈ 2.1602469 -> x[0,2]/rms ≈ 1.38873
    expect(approx_equal(rn.at<float>(std::vector<std::size_t>{0, 2}), 1.38873f, 1e-3, 1e-3),
           "RMSNorm output");

    Tensor sm = op_softmax(x);
    const auto sm_v = sm.to_f32_vector();
    expect(approx_equal(sm_v[0] + sm_v[1] + sm_v[2], 1.0f, 1e-5, 1e-5), "Softmax row 0 sums to 1");
    expect(approx_equal(sm_v[3] + sm_v[4] + sm_v[5], 1.0f, 1e-5, 1e-5), "Softmax row 1 sums to 1");

    // MatMul with transposed view (non-contiguous input!)
    Tensor a = Tensor::from_f32({2, 3}, {1, 2, 3, 4, 5, 6});
    Tensor m = op_matmul(a, a.transpose(0, 1)); // [2,3] * [3,2]
    expect(approx_equal(m.at<float>(std::vector<std::size_t>{0, 0}), 14.0f), "A*A^T [0,0]==14");
    expect(approx_equal(m.at<float>(std::vector<std::size_t>{0, 1}), 32.0f), "A*A^T [0,1]==32");
    expect(approx_equal(m.at<float>(std::vector<std::size_t>{1, 1}), 77.0f), "A*A^T [1,1]==77");

    std::cout << "[M04] SmallCallable & Dispatcher tests passed.\n";
    return 0;
}
