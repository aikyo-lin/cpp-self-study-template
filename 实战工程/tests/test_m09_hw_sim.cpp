#include "accel/core/types.hpp"
#include "accel/sim/hw_simulator.hpp"

#include <iostream>
#include <memory>

int main() {
    using namespace accel;

    // 1. Double-buffered vs Single-buffered accelerator simulation + Observer Perfetto trace
    AcceleratorConfig cfg_single;
    cfg_single.pe_rows = 16;
    cfg_single.pe_cols = 16;
    cfg_single.sram_a_bytes = 32 * 1024;
    cfg_single.sram_b_bytes = 32 * 1024;
    cfg_single.sram_c_bytes = 64 * 1024;
    cfg_single.dram_bytes_per_cycle = 8.0; // narrow DRAM to expose DMA latency
    cfg_single.double_buffered = false;

    AcceleratorConfig cfg_double = cfg_single;
    cfg_double.double_buffered = true;

    HwSimulator sim_single(cfg_single);
    HwSimulator sim_double(cfg_double);
    auto obs = std::make_shared<PerfettoSimObserver>();
    sim_double.add_observer(obs);

    const auto rep_single = sim_single.simulate_gemm(128, 256, 128);
    const auto rep_double = sim_double.simulate_gemm(128, 256, 128);

    expect(rep_double.total_cycles < rep_single.total_cycles,
           "double buffering hides DMA transfer under PE compute");
    expect(rep_double.mac_utilization > rep_single.mac_utilization,
           "double buffering improves MAC utilization");
    expect(!obs->events().empty(), "observer collected cycle events");
    const std::string json = obs->to_perfetto_json(cfg_double.clock_ghz);
    expect(json.find("Compute_Tile") != std::string::npos,
           "Perfetto JSON contains Compute_Tile events");

    // 2. Verify high-bandwidth vs low-bandwidth bottleneck diagnosis
    AcceleratorConfig cfg_fast_dram = cfg_double;
    cfg_fast_dram.dram_bytes_per_cycle = 128.0;
    HwSimulator sim_fast(cfg_fast_dram);
    const auto rep_fast = sim_fast.simulate_gemm(128, 256, 128);
    expect(rep_fast.bottleneck == "Compute-Bound",
           "high-BW 128x256x128 GEMM should be Compute-Bound");

    // 3. Dot4 test vector generation check (for Icarus Verilog co-verification)
    const auto vecs = generate_dot4_test_vectors(20, 42);
    expect(vecs.size() == 20, "generated 20 dot4 vectors");
    expect(vecs[0].expected_acc == 4 * 127 * 127, "corner case +127*+127 exact");
    expect(vecs[1].expected_acc == 4 * (-128) * (-128), "corner case -128*-128 exact");
    expect(vecs[2].expected_acc == 4 * (-128) * 127, "corner case -128*+127 exact");

    std::cout << "[M09] HW Simulator tests passed (single=" << rep_single.total_cycles
              << " cyc, double=" << rep_double.total_cycles << " cyc, util="
              << (rep_double.mac_utilization * 100.0) << "%).\n";
    return 0;
}
