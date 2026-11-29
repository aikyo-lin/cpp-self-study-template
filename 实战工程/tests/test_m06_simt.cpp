#include "accel/core/types.hpp"
#include "accel/runtime/simt_engine.hpp"

#include <iostream>
#include <numeric>
#include <vector>

int main() {
    using namespace accel;

    // 1. Bank conflict modeling: stride-1 = 0 conflicts, stride-32 = 31-way conflict, broadcast = 0 conflicts
    {
        std::vector<std::size_t> stride1(32);
        std::iota(stride1.begin(), stride1.end(), 0);
        expect(SharedMemoryBanked::count_warp_bank_conflicts(stride1, 32) == 0,
               "unit stride should have 0 bank conflicts");

        std::vector<std::size_t> stride32(32);
        for (std::size_t i = 0; i < 32; ++i) stride32[i] = i * 32;
        expect(SharedMemoryBanked::count_warp_bank_conflicts(stride32, 32) == 31,
               "stride-32 on 32 banks causes 31 extra cycles (32-way)");

        std::vector<std::size_t> bcast(32, 7);
        expect(SharedMemoryBanked::count_warp_bank_conflicts(bcast, 32) == 0,
               "same address broadcast has 0 bank conflicts");
    }

    // 2. Software SIMT block tree reduction using shared memory + sync_threads()
    {
        constexpr std::uint32_t BLOCK = 16;
        constexpr std::uint32_t GRID = 3;
        std::vector<float> input(GRID * BLOCK);
        std::iota(input.begin(), input.end(), 1.0f);
        std::vector<float> block_sums(GRID, 0.0f);

        SimtEngine::launch({GRID, 1, 1}, {BLOCK, 1, 1}, BLOCK, [&](ThreadContext &ctx) {
            const std::uint32_t tid = ctx.thread_idx.x;
            const std::uint32_t gid = ctx.block_idx.x * ctx.block_dim.x + tid;
            ctx.smem.write(tid, input[gid], tid);
            ctx.sync_threads();

            for (std::uint32_t stride = ctx.block_dim.x / 2; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    const float v =
                        ctx.smem.read(tid, tid) + ctx.smem.read(tid + stride, tid);
                    ctx.smem.write(tid, v, tid);
                }
                ctx.sync_threads();
            }
            if (tid == 0) {
                block_sums[ctx.block_idx.x] = ctx.smem.read(0, 0);
            }
        });

        float total = 0.0f;
        for (float s : block_sums) total += s;
        const float expected = static_cast<float>(GRID * BLOCK * (GRID * BLOCK + 1) / 2);
        expect(approx_equal(total, expected, 1e-3, 1e-4), "SIMT tree reduction sum");
    }

    std::cout << "[M06] Software SIMT Engine & Bank Conflict tests passed.\n";
    return 0;
}
