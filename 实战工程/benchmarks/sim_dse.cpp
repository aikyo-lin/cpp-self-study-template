#include "accel/sim/hw_simulator.hpp"

#include <iomanip>
#include <iostream>
#include <memory>

int main() {
    using namespace accel;

    std::cout << "=== Hardware Design Space Exploration (GEMM 256x512x256, INT8) ===\n";
    for (std::size_t pe : {std::size_t{8}, std::size_t{16}, std::size_t{32}}) {
        for (std::size_t sram_kb : {std::size_t{16}, std::size_t{64}, std::size_t{256}}) {
            AcceleratorConfig cfg;
            cfg.pe_rows = pe;
            cfg.pe_cols = pe;
            cfg.sram_a_bytes = sram_kb * 1024;
            cfg.sram_b_bytes = sram_kb * 1024;
            cfg.sram_c_bytes = sram_kb * 2048;
            cfg.dram_bytes_per_cycle = 16.0;
            cfg.double_buffered = true;

            HwSimulator sim(cfg);
            auto obs = std::make_shared<PerfettoSimObserver>();
            if (pe == 16 && sram_kb == 64) {
                sim.add_observer(obs);
            }
            const auto r = sim.simulate_gemm(256, 512, 256);
            std::cout << "PE=" << std::setw(2) << pe << "x" << std::setw(2) << pe
                      << " SRAM=" << std::setw(3) << sram_kb << "KB"
                      << " | tile=(" << r.tile_m << "," << r.tile_k << "," << r.tile_n
                      << ") | cyc=" << std::setw(7) << r.total_cycles
                      << " | util=" << std::fixed << std::setprecision(1)
                      << (r.mac_utilization * 100.0) << "%"
                      << " | AI=" << std::setprecision(1) << r.arithmetic_intensity
                      << " | " << r.bottleneck << "\n";

            if (pe == 16 && sram_kb == 64) {
                obs->write_json_file("sim_trace_16x16.json", cfg.clock_ghz);
                std::cout << "  -> Wrote Perfetto timeline to sim_trace_16x16.json\n";
            }
        }
    }
    return 0;
}
