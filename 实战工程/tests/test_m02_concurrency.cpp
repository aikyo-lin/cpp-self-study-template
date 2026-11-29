#include "accel/core/cpu_gemm.hpp"
#include "accel/core/thread_pool.hpp"
#include "accel/core/types.hpp"

#include <iostream>
#include <numeric>
#include <random>
#include <vector>

int main() {
    using namespace accel;

    ThreadPool pool(4);
    expect(pool.num_workers() == 4, "ThreadPool worker count");

    // 1. Future return values & parallel reduction correctness (both modes)
    std::vector<float> vals(10003);
    std::iota(vals.begin(), vals.end(), 1.0f);
    const double expected_sum = 10003.0 * 10004.0 / 2.0;

    const double sum_fs = parallel_sum_experiment(pool, vals, false, 1);
    const double sum_ok = parallel_sum_experiment(pool, vals, true, 1);
    expect(approx_equal(sum_fs, expected_sum, 1e-1, 1e-5), "false-sharing sum mismatch");
    expect(approx_equal(sum_ok, expected_sum, 1e-1, 1e-5), "padded sum mismatch");

    // 2. Parallel GEMM differential check vs naive single-thread
    const std::size_t m = 73, k = 41, n = 59;
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> a(m * k), b(k * n), c_ref(m * n), c_par(m * n);
    for (float &v : a) v = dist(rng);
    for (float &v : b) v = dist(rng);

    gemm_naive_ijk(a, b, c_ref, m, k, n);
    gemm_parallel(pool, a, b, c_par, m, k, n);
    for (std::size_t i = 0; i < m * n; ++i) {
        expect(approx_equal(c_par[i], c_ref[i], 1e-3, 1e-4), "parallel GEMM mismatch");
    }

    // 3. Roofline model contracts
    RooflineModel rf{400.0, 50.0}; // 400 GFLOP/s peak, 50 GB/s bandwidth -> ridge = 8 FLOP/B
    expect(approx_equal(rf.ridge_point(), 8.0), "ridge point 8.0");
    expect(rf.is_memory_bound(2.0), "AI=2 is memory bound");
    expect(!rf.is_memory_bound(16.0), "AI=16 is compute bound");
    expect(approx_equal(rf.predict_gflops(2.0), 100.0), "AI=2 -> 100 GFLOP/s");
    expect(approx_equal(rf.predict_gflops(16.0), 400.0), "AI=16 -> capped at 400 GFLOP/s");

    const double bw = measure_memory_bandwidth_gbps(1024 * 1024, 3);
    expect(bw > 0.1, "measured bandwidth positive");

    std::cout << "[M02] ThreadPool, False Sharing & Roofline tests passed (measured BW ~ "
              << bw << " GB/s).\n";
    return 0;
}
