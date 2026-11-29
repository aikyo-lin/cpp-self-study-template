#include "accel/core/profiler.hpp"
#include "accel/ir/graph_ir.hpp"

#include <chrono>
#include <iostream>
#include <vector>

int main() {
    using namespace accel;

    constexpr std::size_t N = 1 << 20; // 1M elements (~4 MB per tensor)
    Graph g;
    NodeId x = g.add_input("x", {N});
    NodeId cur = x;
    cur = g.add_unary(cur, UnaryElemOp::Scale, 1.5f);
    cur = g.add_unary(cur, UnaryElemOp::Bias, 0.25f);
    cur = g.add_unary(cur, UnaryElemOp::Silu);
    cur = g.add_unary(cur, UnaryElemOp::Scale, 0.5f);
    cur = g.add_unary(cur, UnaryElemOp::Relu);

    Tensor tx = Tensor::from_f32({N}, std::vector<float>(N, 1.0f));
    std::vector<Tensor> ins{tx};

    auto bench = [&](const char *label) {
        g.forward(ins, cur);
        std::vector<double> samples;
        for (int it = 0; it < 5; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            auto res = g.forward(ins, cur);
            const auto t1 = std::chrono::steady_clock::now();
            do_not_optimize(res[cur].f32_span()[0]);
            samples.push_back(
                std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::cout << label << " median=" << summarize_samples(samples).median_ms << " ms\n";
    };

    bench("Unfused 5-op chain");
    const auto plan_unfused = plan_static_memory(g, cur, 64);
    const auto stats = run_elementwise_fusion(g, cur);
    const auto plan_fused = plan_static_memory(g, cur, 64);
    bench("Fused 1-op chain  ");

    std::cout << "Modeled DRAM traffic: " << stats.dram_bytes_before / (1024 * 1024)
              << " MB -> " << stats.dram_bytes_after / (1024 * 1024) << " MB\n"
              << "Static Arena peak:    " << plan_unfused.naive_total_bytes / (1024 * 1024)
              << " MB (naive) -> " << plan_fused.planned_peak_bytes / (1024 * 1024)
              << " MB (fused+planned)\n";
    return 0;
}
