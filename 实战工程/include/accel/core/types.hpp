#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace accel {

inline constexpr std::size_t kDefaultCacheLineBytes = 128; // Apple Silicon 128B, x86 64B

class NotImplementedError : public std::logic_error {
  public:
    explicit NotImplementedError(std::string_view milestone, std::string_view fn)
        : std::logic_error(std::string(milestone) + " TODO: implement " + std::string(fn)) {}
};

inline std::size_t checked_mul(std::size_t a, std::size_t b) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error("size_t multiplication overflow");
    }
    return a * b;
}

inline std::size_t checked_add(std::size_t a, std::size_t b) {
    if (a > std::numeric_limits<std::size_t>::max() - b) {
        throw std::overflow_error("size_t addition overflow");
    }
    return a + b;
}

inline std::size_t align_up(std::size_t value, std::size_t alignment) {
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        throw std::invalid_argument("alignment must be a positive power of two");
    }
    const std::size_t mask = alignment - 1;
    if (value > std::numeric_limits<std::size_t>::max() - mask) {
        throw std::overflow_error("align_up overflow");
    }
    return (value + mask) & ~mask;
}

inline void expect(bool cond, std::string_view msg, const char *file = __FILE__, int line = __LINE__) {
    if (!cond) {
        std::ostringstream oss;
        oss << "Expectation failed (" << file << ":" << line << "): " << msg;
        throw std::runtime_error(oss.str());
    }
}

inline bool approx_equal(double a, double b, double abs_tol = 1e-4, double rel_tol = 1e-4) {
    if (!std::isfinite(a) || !std::isfinite(b)) {
        return false;
    }
    const double diff = std::abs(a - b);
    return diff <= abs_tol + rel_tol * std::max(std::abs(a), std::abs(b));
}

// Strong types prevent swapping dimensions/counts at call sites.
struct Rows {
    std::size_t value;
};
struct Cols {
    std::size_t value;
};
struct ByteSize {
    std::size_t value;
};

} // namespace accel
