#include "accel/core/types.hpp"
#include "accel/tensor/arena.hpp"
#include "accel/tensor/tensor.hpp"

#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

int main() {
    using namespace accel;

    // 1. ArenaAllocator alignment, checkpoint/rewind, and peak tracking
    {
        ArenaAllocator arena(4096, 128);
        void *p1 = arena.allocate(10, 64);
        expect(reinterpret_cast<std::uintptr_t>(p1) % 64 == 0, "64B alignment");
        const std::size_t cp = arena.save_checkpoint();
        {
            ScopedArenaScope scope(arena);
            void *p2 = arena.allocate(512, 128);
            expect(reinterpret_cast<std::uintptr_t>(p2) % 128 == 0, "128B alignment");
            expect(arena.used_bytes() >= 512, "arena used increased");
        }
        expect(arena.used_bytes() == cp, "ScopedArenaScope rewound");
        expect(arena.peak_bytes() >= 512, "peak retained");
    }

    // 2. Shape / numel edge cases (scalar=1, zero-dim=0, overflow)
    expect(compute_numel({}) == 1, "scalar numel == 1");
    expect(compute_numel(std::vector<std::size_t>{
               std::numeric_limits<std::size_t>::max(), 2, 0}) == 0,
           "zero-dim avoids spurious overflow");
    bool overflowed = false;
    try {
        (void)compute_numel(
            std::vector<std::size_t>{std::numeric_limits<std::size_t>::max(), 2});
    } catch (const std::overflow_error &) {
        overflowed = true;
    }
    expect(overflowed, "overflow throws overflow_error");

    // 3. Zero-copy transpose, slice, broadcast_to, and shared storage semantics
    Tensor a = Tensor::from_f32({2, 3}, {1, 2, 3, 4, 5, 6});
    Tensor t = a.transpose(0, 1);
    expect(t.shares_storage(a), "transpose shares storage");
    expect(!t.is_contiguous(), "transposed 2x3 is non-contiguous");
    expect(approx_equal(t.at<float>(std::vector<std::size_t>{2, 1}), 6.0f), "t[2,1] == 6");

    // Mutate through transposed view and observe in original
    t.at<float>(std::vector<std::size_t>{0, 1}) = 99.0f;
    expect(approx_equal(a.at<float>(std::vector<std::size_t>{1, 0}), 99.0f),
           "shared write visible in a");

    // Clone isolates storage & makes contiguous
    Tensor tc = t.clone();
    expect(!tc.shares_storage(t), "clone isolates storage");
    expect(tc.is_contiguous(), "clone is contiguous");
    tc.at<float>(std::vector<std::size_t>{0, 1}) = -5.0f;
    expect(approx_equal(a.at<float>(std::vector<std::size_t>{1, 0}), 99.0f),
           "clone write does not mutate original");

    // Slice + broadcast_to
    Tensor s = a.slice(1, 1, 3); // [2, 2]
    expect(s.dim(0) == 2 && s.dim(1) == 2, "slice shape [2,2]");
    expect(approx_equal(s.at<float>(std::vector<std::size_t>{0, 0}), 2.0f), "s[0,0]==2");

    Tensor bias = Tensor::from_f32({3}, {10.0f, 20.0f, 30.0f});
    Tensor bcast = bias.broadcast_to({2, 3});
    expect(bcast.strides()[0] == 0, "broadcast dim has stride 0");
    expect(approx_equal(bcast.at<float>(std::vector<std::size_t>{1, 2}), 30.0f),
           "broadcast access");

    std::cout << "[M03] ArenaAllocator & Strided Tensor tests passed.\n";
    return 0;
}
