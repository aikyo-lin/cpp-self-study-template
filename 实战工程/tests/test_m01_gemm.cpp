#include "accel/core/cpu_gemm.hpp"
#include "accel/core/types.hpp"

#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

int main() {
    using namespace accel;

    // 1. Hand-calculated 2x3 * 3x2 check
    {
        const std::vector<float> a{1, 2, 3, 4, 5, 6};
        const std::vector<float> b{1, 2, 3, 4, 5, 6};
        const std::vector<float> expected{22, 28, 49, 64};
        std::vector<float> c(4, 999.0f);

        gemm_naive_ijk(a, b, c, 2, 3, 2);
        for (std::size_t i = 0; i < 4; ++i) expect(approx_equal(c[i], expected[i]), "ijk 2x3");

        gemm_ikj(a, b, c, 2, 3, 2);
        for (std::size_t i = 0; i < 4; ++i) expect(approx_equal(c[i], expected[i]), "ikj 2x3");

        gemm_blocked(a, b, c, 2, 3, 2, 2, 2, 2);
        for (std::size_t i = 0; i < 4; ++i) expect(approx_equal(c[i], expected[i]), "blocked 2x3");

        gemm_packed_4x4(a, b, c, 2, 3, 2);
        for (std::size_t i = 0; i < 4; ++i) expect(approx_equal(c[i], expected[i]), "packed 2x3");
    }

    // 2. Non-divisible edge dimensions (testing 4x4 tail handling & k=0)
    std::mt19937 rng(20261128);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (std::size_t m : {std::size_t{0}, std::size_t{1}, std::size_t{3}, std::size_t{5},
                          std::size_t{17}, std::size_t{65}}) {
        for (std::size_t k : {std::size_t{0}, std::size_t{1}, std::size_t{5}, std::size_t{37}}) {
            for (std::size_t n : {std::size_t{0}, std::size_t{1}, std::size_t{3}, std::size_t{7},
                                  std::size_t{67}}) {
                std::vector<float> a(m * k), b(k * n), ref(m * n), c1(m * n), c2(m * n), c3(m * n);
                for (float &v : a) v = dist(rng);
                for (float &v : b) v = dist(rng);

                gemm_naive_ijk(a, b, ref, m, k, n);
                gemm_ikj(a, b, c1, m, k, n);
                gemm_blocked(a, b, c2, m, k, n, 4, 4, 4);
                gemm_packed_4x4(a, b, c3, m, k, n);

                for (std::size_t i = 0; i < m * n; ++i) {
                    expect(approx_equal(c1[i], ref[i], 1e-4, 1e-4), "ikj tail mismatch");
                    expect(approx_equal(c2[i], ref[i], 1e-4, 1e-4), "blocked tail mismatch");
                    expect(approx_equal(c3[i], ref[i], 1e-4, 1e-4), "packed_4x4 tail mismatch");
                }
            }
        }
    }

    // 3. Error contracts
    bool threw = false;
    try {
        std::vector<float> bad_a(3), bad_b(6), bad_c(4);
        gemm_packed_4x4(bad_a, bad_b, bad_c, 2, 3, 2);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    expect(threw, "gemm_packed_4x4 must reject wrong span sizes");

    std::cout << "[M01] CPU GEMM (ijk / ikj / blocked / packed_4x4) tests passed.\n";
    return 0;
}
