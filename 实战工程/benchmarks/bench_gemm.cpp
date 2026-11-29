#include "accel/core/cpu_gemm.hpp"
#include "accel/core/profiler.hpp"
#include "accel/core/thread_pool.hpp"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

int main() {
    using namespace accel;

    constexpr std::size_t M = 256, K = 256, N = 256;
    std::vector<float> a(M * K), b(K * N), c(M * N);
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = std::sin(static_cast<float>(i));
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = std::cos(static_cast<float>(i));

    const double flops = 2.0 * M * K * N;
    ThreadPool pool;

    auto run_bench = [&](const char *name, auto &&fn) {
        fn(); // warmup
        std::vector<double> samples;
        for (int it = 0; it < 7; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            fn();
            const auto t1 = std::chrono::steady_clock::now();
            do_not_optimize(c[0]);
            samples.push_back(
                std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        const auto s = summarize_samples(std::move(samples), flops);
        std::cout << std::left << std::setw(22) << name << " median=" << std::fixed
                  << std::setprecision(3) << std::setw(8) << s.median_ms
                  << " ms   GFLOP/s=" << std::setprecision(2) << s.gflops << "\n";
    };

    std::cout << "=== GEMM Micro-Benchmark (" << M << "x" << K << "x" << N << ") ===\n";
    run_bench("naive_ijk", [&] { gemm_naive_ijk(a, b, c, M, K, N); });
    run_bench("loop_ikj", [&] { gemm_ikj(a, b, c, M, K, N); });
    run_bench("blocked_64", [&] { gemm_blocked(a, b, c, M, K, N, 64, 64, 64); });
    run_bench("packed_4x4", [&] { gemm_packed_4x4(a, b, c, M, K, N); });
    run_bench("parallel_packed_4x4", [&] { gemm_parallel(pool, a, b, c, M, K, N); });
    return 0;
}
