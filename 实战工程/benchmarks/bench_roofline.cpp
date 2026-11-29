#include "accel/core/cpu_gemm.hpp"
#include "accel/core/profiler.hpp"
#include "accel/core/thread_pool.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>

int main() {
    using namespace accel;
    ThreadPool pool;

    // 1. False Sharing Contrast Experiment
    std::vector<float> vals(1 << 20, 1.0f);
    auto bench_sum = [&](bool safe) {
        std::vector<double> samples;
        for (int it = 0; it < 5; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            const double s = parallel_sum_experiment(pool, vals, safe, 8);
            const auto t1 = std::chrono::steady_clock::now();
            do_not_optimize(s);
            samples.push_back(
                std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        return summarize_samples(std::move(samples)).median_ms;
    };

    const double ms_bad = bench_sum(false);
    const double ms_good = bench_sum(true);
    std::cout << "=== False Sharing Experiment (" << pool.num_workers() << " workers) ===\n"
              << "Contiguous slots (False Sharing): " << ms_bad << " ms\n"
              << "Cache-line padded slots:          " << ms_good << " ms\n"
              << "Speedup:                          " << (ms_bad / ms_good) << "x\n\n";

    // 2. Empirical Roofline Measurement
    const double bw_gbps = measure_memory_bandwidth_gbps(16 * 1024 * 1024, 6);
    constexpr std::size_t M = 512, K = 512, N = 512;
    std::vector<float> a(M * K, 1.0f), b(K * N, 0.5f), c(M * N, 0.0f);
    std::vector<double> gemm_ms;
    for (int it = 0; it < 5; ++it) {
        const auto t0 = std::chrono::steady_clock::now();
        gemm_parallel(pool, a, b, c, M, K, N);
        const auto t1 = std::chrono::steady_clock::now();
        do_not_optimize(c[0]);
        gemm_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    const double gemm_gflops =
        summarize_samples(std::move(gemm_ms), 2.0 * M * K * N).gflops;

    RooflineModel rf{gemm_gflops, bw_gbps};
    std::cout << "=== Empirical Host Roofline ===\n"
              << "Measured STREAM-like DRAM BW: " << std::fixed << std::setprecision(2)
              << bw_gbps << " GB/s\n"
              << "Measured Parallel GEMM Peak:  " << gemm_gflops << " GFLOP/s\n"
              << "Ridge Point (AI):             " << rf.ridge_point() << " FLOP/Byte\n";
    return 0;
}
