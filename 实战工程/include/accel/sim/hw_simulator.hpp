#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace accel {

struct AcceleratorConfig {
    std::size_t pe_rows = 16;
    std::size_t pe_cols = 16;
    std::size_t sram_a_bytes = 64 * 1024;
    std::size_t sram_b_bytes = 64 * 1024;
    std::size_t sram_c_bytes = 128 * 1024;
    double dram_bytes_per_cycle = 32.0; // e.g., 32B/cycle @ 1GHz = 32 GB/s
    double clock_ghz = 1.0;
    std::size_t element_bytes = 1;      // 1 for INT8, 2 for FP16, 4 for FP32
    bool double_buffered = true;
};

struct SimCycleEvent {
    std::string unit; // "DMA_A", "DMA_B", "PE_ARRAY", "DMA_C"
    std::string label;
    std::uint64_t start_cycle = 0;
    std::uint64_t end_cycle = 0;
    std::size_t bytes = 0;
};

// Observer interface for decoupled telemetry / waveform collection.
class ISimObserver {
  public:
    virtual ~ISimObserver() = default;
    virtual void on_event(const SimCycleEvent &event) = 0;
};

struct SimReport {
    std::uint64_t total_cycles = 0;
    std::uint64_t compute_cycles = 0;
    std::uint64_t dma_stall_cycles = 0;
    std::size_t dram_bytes_read = 0;
    std::size_t dram_bytes_written = 0;
    std::size_t tile_m = 0;
    std::size_t tile_k = 0;
    std::size_t tile_n = 0;
    double mac_utilization = 0.0;      // [0.0, 1.0]
    double arithmetic_intensity = 0.0; // OPs / DRAM Byte
    double predicted_latency_us = 0.0;
    std::string bottleneck;            // "Compute-Bound" or "Memory-Bound"
};

// Cycle-approximate tiled systolic/vector accelerator simulator.
// Evaluates tile selection, double-buffered DMA/PE overlap, SRAM capacity constraints, and Roofline utilization.
class HwSimulator {
  public:
    explicit HwSimulator(AcceleratorConfig cfg);

    void add_observer(std::shared_ptr<ISimObserver> observer);
    SimReport simulate_gemm(std::size_t m, std::size_t k, std::size_t n);

    const AcceleratorConfig &config() const noexcept { return cfg_; }

  private:
    AcceleratorConfig cfg_;
    std::vector<std::shared_ptr<ISimObserver>> observers_;
};

// Exports collected SimCycleEvents to Chrome Tracing / Perfetto JSON (cycles mapped to microseconds).
class PerfettoSimObserver final : public ISimObserver {
  public:
    void on_event(const SimCycleEvent &event) override;
    std::string to_perfetto_json(double clock_ghz = 1.0) const;
    void write_json_file(const std::string &path, double clock_ghz = 1.0) const;
    const std::vector<SimCycleEvent> &events() const noexcept { return events_; }

  private:
    std::vector<SimCycleEvent> events_;
};

// Exports deterministic INT8 dot4 test vectors for Icarus Verilog co-verification.
struct Dot4TestCase {
    std::int8_t a[4];
    std::int8_t b[4];
    std::int32_t expected_acc;
};

std::vector<Dot4TestCase> generate_dot4_test_vectors(std::size_t count, std::uint32_t seed = 42);
void write_dot4_vectors_hex(const std::vector<Dot4TestCase> &cases, const std::string &path);

} // namespace accel
