#include "accel/core/cpu_gemm.hpp"
#include "accel/core/types.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace accel {

static void validate_gemm_shapes(std::span<const float> a, std::span<const float> b,
                                 std::span<float> c, std::size_t m, std::size_t k,
                                 std::size_t n) {
    const std::size_t mk = checked_mul(m, k);
    const std::size_t kn = checked_mul(k, n);
    const std::size_t mn = checked_mul(m, n);
    if (a.size() != mk || b.size() != kn || c.size() != mn) {
        throw std::invalid_argument("GEMM span size does not match (m, k, n)");
    }
}

void gemm_naive_ijk(std::span<const float> a, std::span<const float> b, std::span<float> c,
                    std::size_t m, std::size_t k, std::size_t n) {
    validate_gemm_shapes(a, b, c, m, k, n);
    std::fill(c.begin(), c.end(), 0.0f);
    if (m == 0 || k == 0 || n == 0) {
        return;
    }
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            float acc = 0.0f;
            for (std::size_t p = 0; p < k; ++p) {
                acc += a[i * k + p] * b[p * n + j];
            }
            c[i * n + j] = acc;
        }
    }
}

void gemm_ikj(std::span<const float> a, std::span<const float> b, std::span<float> c,
              std::size_t m, std::size_t k, std::size_t n) {
    validate_gemm_shapes(a, b, c, m, k, n);
    std::fill(c.begin(), c.end(), 0.0f);
    if (m == 0 || k == 0 || n == 0) {
        return;
    }
    for (std::size_t i = 0; i < m; ++i) {
        float *__restrict c_row = c.data() + i * n;
        for (std::size_t p = 0; p < k; ++p) {
            const float a_ip = a[i * k + p];
            const float *__restrict b_row = b.data() + p * n;
            for (std::size_t j = 0; j < n; ++j) {
                c_row[j] += a_ip * b_row[j];
            }
        }
    }
}

void gemm_blocked(std::span<const float> a, std::span<const float> b, std::span<float> c,
                  std::size_t m, std::size_t k, std::size_t n, std::size_t tile_m,
                  std::size_t tile_k, std::size_t tile_n) {
    validate_gemm_shapes(a, b, c, m, k, n);
    if (tile_m == 0 || tile_k == 0 || tile_n == 0) {
        throw std::invalid_argument("GEMM tile dimensions must be positive");
    }
    std::fill(c.begin(), c.end(), 0.0f);
    if (m == 0 || k == 0 || n == 0) {
        return;
    }

    for (std::size_t ii = 0; ii < m; ii += tile_m) {
        const std::size_t ie = std::min(m, ii + tile_m);
        for (std::size_t pp = 0; pp < k; pp += tile_k) {
            const std::size_t pe = std::min(k, pp + tile_k);
            for (std::size_t jj = 0; jj < n; jj += tile_n) {
                const std::size_t je = std::min(n, jj + tile_n);
                for (std::size_t i = ii; i < ie; ++i) {
                    float *__restrict c_row = c.data() + i * n;
                    for (std::size_t p = pp; p < pe; ++p) {
                        const float a_ip = a[i * k + p];
                        const float *__restrict b_row = b.data() + p * n;
                        for (std::size_t j = jj; j < je; ++j) {
                            c_row[j] += a_ip * b_row[j];
                        }
                    }
                }
            }
        }
    }
}

namespace {

inline void pack_panel_a_4(const float *a, std::size_t k, std::size_t i0,
                           std::size_t rows, std::size_t p0, std::size_t kc,
                           float *packed_a) {
    // Layout: for each p in [0, kc): 4 contiguous floats (padded with 0 for tail rows)
    for (std::size_t p = 0; p < kc; ++p) {
        for (std::size_t r = 0; r < 4; ++r) {
            packed_a[p * 4 + r] =
                (r < rows) ? a[(i0 + r) * k + (p0 + p)] : 0.0f;
        }
    }
}

inline void pack_panel_b_4(const float *b, std::size_t n, std::size_t p0, std::size_t kc,
                           std::size_t j0, std::size_t cols, float *packed_b) {
    // Layout: for each p in [0, kc): 4 contiguous floats (padded with 0 for tail cols)
    for (std::size_t p = 0; p < kc; ++p) {
        for (std::size_t c = 0; c < 4; ++c) {
            packed_b[p * 4 + c] =
                (c < cols) ? b[(p0 + p) * n + (j0 + c)] : 0.0f;
        }
    }
}

inline void microkernel_4x4(const float *__restrict pa, const float *__restrict pb,
                            std::size_t kc, float *__restrict c_block, std::size_t ldc,
                            std::size_t rows, std::size_t cols) {
    alignas(16) float acc[4][4] = {};

    for (std::size_t p = 0; p < kc; ++p) {
        const float *a4 = pa + p * 4;
        const float *b4 = pb + p * 4;
        for (std::size_t r = 0; r < 4; ++r) {
            const float ar = a4[r];
            for (std::size_t col = 0; col < 4; ++col) {
                acc[r][col] += ar * b4[col];
            }
        }
    }

    if (rows == 4 && cols == 4) {
        for (std::size_t r = 0; r < 4; ++r) {
            for (std::size_t col = 0; col < 4; ++col) {
                c_block[r * ldc + col] += acc[r][col];
            }
        }
    } else {
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t col = 0; col < cols; ++col) {
                c_block[r * ldc + col] += acc[r][col];
            }
        }
    }
}

} // namespace

void gemm_packed_4x4(std::span<const float> a, std::span<const float> b, std::span<float> c,
                     std::size_t m, std::size_t k, std::size_t n) {
    validate_gemm_shapes(a, b, c, m, k, n);
    std::fill(c.begin(), c.end(), 0.0f);
    if (m == 0 || k == 0 || n == 0) {
        return;
    }

    constexpr std::size_t MC = 64;
    constexpr std::size_t KC = 128;
    constexpr std::size_t NC = 64;

    const std::size_t num_m_panels = (MC + 3) / 4;
    const std::size_t num_n_panels = (NC + 3) / 4;
    std::vector<float> packed_a(num_m_panels * 4 * KC);
    std::vector<float> packed_b(num_n_panels * 4 * KC);

    for (std::size_t pp = 0; pp < k; pp += KC) {
        const std::size_t kc = std::min(KC, k - pp);
        for (std::size_t jj = 0; jj < n; jj += NC) {
            const std::size_t nc = std::min(NC, n - jj);
            for (std::size_t j = 0; j < nc; j += 4) {
                const std::size_t cols = std::min<std::size_t>(4, nc - j);
                pack_panel_b_4(b.data(), n, pp, kc, jj + j, cols,
                               packed_b.data() + (j / 4) * (4 * kc));
            }
            for (std::size_t ii = 0; ii < m; ii += MC) {
                const std::size_t mc = std::min(MC, m - ii);
                for (std::size_t i = 0; i < mc; i += 4) {
                    const std::size_t rows = std::min<std::size_t>(4, mc - i);
                    float *pa = packed_a.data() + (i / 4) * (4 * kc);
                    pack_panel_a_4(a.data(), k, ii + i, rows, pp, kc, pa);
                    for (std::size_t j = 0; j < nc; j += 4) {
                        const std::size_t cols = std::min<std::size_t>(4, nc - j);
                        const float *pb = packed_b.data() + (j / 4) * (4 * kc);
                        microkernel_4x4(pa, pb, kc, c.data() + (ii + i) * n + (jj + j), n,
                                        rows, cols);
                    }
                }
            }
        }
    }
}

} // namespace accel
