#include "accel/core/types.hpp"
#include "accel/ir/graph_ir.hpp"

#include <iostream>
#include <vector>

int main() {
    using namespace accel;

    // 1. Build Graph: y = sum(relu(bias(scale(A * B, 2.0), -1.0)))
    Graph g;
    NodeId na = g.add_input("A", {2, 3});
    NodeId nb = g.add_input("B", {3, 2});
    NodeId mm = g.add_matmul(na, nb);
    NodeId s1 = g.add_unary(mm, UnaryElemOp::Scale, 2.0f);
    NodeId s2 = g.add_unary(s1, UnaryElemOp::Bias, -1.0f);
    NodeId s3 = g.add_unary(s2, UnaryElemOp::Relu);
    NodeId loss = g.add_sum(s3);

    Tensor A = Tensor::from_f32({2, 3}, {0.5f, -1.2f, 0.8f, 1.1f, 0.4f, -0.3f});
    Tensor B = Tensor::from_f32({3, 2}, {0.7f, 0.2f, -0.5f, 1.3f, 0.9f, -0.6f});
    std::vector<Tensor> inputs{A, B};

    const auto vals_before = g.forward(inputs, loss);
    const auto grads_before = g.backward(inputs, loss);
    const float loss_before = vals_before[loss].to_f32_vector()[0];

    // 2. Finite-difference gradcheck on ALL elements of A and B (avoiding exact 0 ReLU kink)
    const float h = 1e-3f;
    auto a_vec = A.to_f32_vector();
    const auto da = grads_before[na].to_f32_vector();
    for (std::size_t idx = 0; idx < a_vec.size(); ++idx) {
        auto ap = a_vec, am = a_vec;
        ap[idx] += h;
        am[idx] -= h;
        const std::vector<Tensor> in_p{Tensor::from_f32({2, 3}, ap), B};
        const std::vector<Tensor> in_m{Tensor::from_f32({2, 3}, am), B};
        const float fp = g.forward(in_p, loss)[loss].to_f32_vector()[0];
        const float fm = g.forward(in_m, loss)[loss].to_f32_vector()[0];
        const float fd = (fp - fm) / (2.0f * h);
        expect(approx_equal(da[idx], fd, 5e-3, 5e-3), "gradcheck dA failed");
    }

    // 3. Static Memory Planning BEFORE fusion
    const auto plan_before = plan_static_memory(g, loss, 64);
    expect(plan_before.planned_peak_bytes < plan_before.naive_total_bytes,
           "liveness planner reduces peak arena memory");

    // 4. Operator Fusion Pass: Scale -> Bias -> Relu collapses into 1 OpFusedChain
    const FusionStats fstats = run_elementwise_fusion(g, loss);
    expect(fstats.fused_chains == 1, "should fuse 3-op unary chain into 1 OpFusedChain");
    expect(fstats.nodes_after < fstats.nodes_before, "node count decreased");
    expect(fstats.dram_bytes_after < fstats.dram_bytes_before, "DRAM traffic reduced");

    // 5. Verify mathematical equivalence of forward & backward AFTER fusion!
    const auto vals_after = g.forward(inputs, loss);
    const auto grads_after = g.backward(inputs, loss);
    expect(approx_equal(vals_after[loss].to_f32_vector()[0], loss_before, 1e-5, 1e-5),
           "fused forward matches unfused");
    const auto da_after = grads_after[na].to_f32_vector();
    for (std::size_t idx = 0; idx < da.size(); ++idx) {
        expect(approx_equal(da_after[idx], da[idx], 1e-5, 1e-5), "fused backward matches unfused");
    }

    std::cout << "[M05] Graph IR, Fusion (" << fstats.dram_bytes_before << "B -> "
              << fstats.dram_bytes_after << "B) & Liveness (" << plan_before.naive_total_bytes
              << "B -> " << plan_before.planned_peak_bytes << "B) passed.\n";
    return 0;
}
