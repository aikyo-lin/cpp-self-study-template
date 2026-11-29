#include "accel/sim/hw_simulator.hpp"
#include "accel/core/types.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <stdexcept>

namespace accel {

HwSimulator::HwSimulator(AcceleratorConfig cfg) : cfg_(cfg) {
    if (cfg.pe_rows == 0 || cfg.pe_cols == 0 || cfg.dram_bytes_per_cycle <= 0.0 ||
        cfg.clock_ghz <= 0.0 || cfg.element_bytes == 0) {
        throw std::invalid_argument("invalid AcceleratorConfig");
    }
}

void HwSimulator::add_observer(std::shared_ptr<ISimObserver> observer) {
    if (observer) {
        observers_.push_back(std::move(observer));
    }
}

static std::size_t ceil_div(std::size_t a, std::size_t b) {
    return (a + b - 1) / b;
}

SimReport HwSimulator::simulate_gemm(std::size_t m, std::size_t k, std::size_t n) {
    if (m == 0 || k == 0 || n == 0) {
        throw std::invalid_argument("GEMM dimensions must be non-zero for simulation");
    }
    const std::size_t banks = cfg_.double_buffered ? 2 : 1;
    const std::size_t a_elems_cap = cfg_.sram_a_bytes / (banks * cfg_.element_bytes);
    const std::size_t b_elems_cap = cfg_.sram_b_bytes / (banks * cfg_.element_bytes);
    // Output accumulator commonly uses 4 bytes (INT32 or FP32)
    const std::size_t c_elems_cap = cfg_.sram_c_bytes / (banks * 4);
    if (a_elems_cap == 0 || b_elems_cap == 0 || c_elems_cap == 0) {
        throw std::invalid_argument("SRAM too small for even 1 element");
    }

    // Choose tile sizes aligned to PE array dimensions that fit inside all three SRAM budgets
    std::size_t tm = std::min(m, std::max(cfg_.pe_rows, std::size_t{1}));
    std::size_t tn = std::min(n, std::max(cfg_.pe_cols, std::size_t{1}));
    while (tm * tn > c_elems_cap && tm > 1) {
        tm = std::max<std::size_t>(1, tm / 2);
    }
    while (tm * tn > c_elems_cap && tn > 1) {
        tn = std::max<std::size_t>(1, tn / 2);
    }
    if (tm * tn > c_elems_cap) {
        throw std::invalid_argument("SRAM C cannot hold minimum tile");
    }
    // Expand tm / tn up to 4x PE if SRAM C allows, maximizing K-reuse
    while (tm * 2 <= m && (tm * 2) * tn <= c_elems_cap &&
           (tm * 2) <= a_elems_cap && tm < cfg_.pe_rows * 4) {
        tm *= 2;
    }
    while (tn * 2 <= n && tm * (tn * 2) <= c_elems_cap &&
           (tn * 2) <= b_elems_cap && tn < cfg_.pe_cols * 4) {
        tn *= 2;
    }
    const std::size_t tk_max_a = a_elems_cap / tm;
    const std::size_t tk_max_b = b_elems_cap / tn;
    const std::size_t tk = std::min(k, std::max<std::size_t>(1, std::min(tk_max_a, tk_max_b)));
    if (tm * tk > a_elems_cap || tk * tn > b_elems_cap) {
        throw std::invalid_argument("SRAM A/B too small for minimum k=1 tile");
    }

    struct TileJob {
        std::size_t cur_m;
        std::size_t cur_k;
        std::size_t cur_n;
        bool is_last_k;
    };
    std::vector<TileJob> jobs;
    for (std::size_t ii = 0; ii < m; ii += tm) {
        const std::size_t cur_m = std::min(tm, m - ii);
        for (std::size_t jj = 0; jj < n; jj += tn) {
            const std::size_t cur_n = std::min(tn, n - jj);
            for (std::size_t pp = 0; pp < k; pp += tk) {
                const std::size_t cur_k = std::min(tk, k - pp);
                const bool is_last_k = (pp + tk >= k);
                jobs.push_back(TileJob{cur_m, cur_k, cur_n, is_last_k});
            }
        }
    }

    auto emit = [&](std::string unit, std::string label, std::uint64_t s, std::uint64_t e,
                    std::size_t b) {
        for (const auto &obs : observers_) {
            obs->on_event(SimCycleEvent{std::move(unit), std::move(label), s, e, b});
        }
    };

    std::uint64_t dma_free = 0;
    std::uint64_t pe_free = 0;
    std::uint64_t total_compute_cycles = 0;
    std::uint64_t total_dma_stall_cycles = 0;
    std::size_t bytes_read = 0;
    std::size_t bytes_written = 0;

    if (!cfg_.double_buffered) {
        for (const auto &job : jobs) {
            const std::size_t a_bytes = job.cur_m * job.cur_k * cfg_.element_bytes;
            const std::size_t b_bytes = job.cur_k * job.cur_n * cfg_.element_bytes;
            bytes_read += a_bytes + b_bytes;
            const std::uint64_t cyc_a = std::max<std::uint64_t>(
                1, static_cast<std::uint64_t>(
                       std::ceil(static_cast<double>(a_bytes) / cfg_.dram_bytes_per_cycle)));
            const std::uint64_t cyc_b = std::max<std::uint64_t>(
                1, static_cast<std::uint64_t>(
                       std::ceil(static_cast<double>(b_bytes) / cfg_.dram_bytes_per_cycle)));

            const std::uint64_t dma_start = std::max(dma_free, pe_free);
            const std::uint64_t a_end = dma_start + cyc_a;
            const std::uint64_t b_end = a_end + cyc_b;
            total_dma_stall_cycles += (b_end - dma_start);
            emit("DMA_A", "Load_A", dma_start, a_end, a_bytes);
            emit("DMA_B", "Load_B", a_end, b_end, b_bytes);

            const std::uint64_t compute_cyc =
                static_cast<std::uint64_t>(ceil_div(job.cur_m, cfg_.pe_rows)) *
                    static_cast<std::uint64_t>(ceil_div(job.cur_n, cfg_.pe_cols)) *
                    job.cur_k +
                (cfg_.pe_rows + cfg_.pe_cols - 1);
            const std::uint64_t pe_end = b_end + compute_cyc;
            total_compute_cycles += compute_cyc;
            emit("PE_ARRAY", "Compute_Tile", b_end, pe_end,
                 job.cur_m * job.cur_n * job.cur_k * 2);

            dma_free = pe_end;
            pe_free = pe_end;

            if (job.is_last_k) {
                const std::size_t c_bytes = job.cur_m * job.cur_n * 4;
                bytes_written += c_bytes;
                const std::uint64_t cyc_c = std::max<std::uint64_t>(
                    1, static_cast<std::uint64_t>(
                           std::ceil(static_cast<double>(c_bytes) / cfg_.dram_bytes_per_cycle)));
                const std::uint64_t store_end = pe_end + cyc_c;
                total_dma_stall_cycles += cyc_c;
                emit("DMA_C", "Store_C", pe_end, store_end, c_bytes);
                dma_free = store_end;
                pe_free = store_end;
            }
        }
    } else {
        // Double-buffered discrete scheduler:
        // - Up to 2 A/B buffer banks (slot = idx % 2) allow DMA prefetch of job idx+1 while PE computes job idx.
        // - Pending Store_C is scheduled when its PE finishes; prefetch runs whenever DMA is idle before next Store_C ready time.
        std::uint64_t buf_free[2] = {0, 0};
        std::vector<std::uint64_t> ready_time(jobs.size(), 0);
        std::size_t next_load = 0;
        std::size_t next_pe = 0;
        struct PendingStore {
            std::uint64_t ready_cycle;
            std::size_t bytes;
        };
        std::vector<PendingStore> pending_stores;
        std::size_t next_store = 0;

        while (next_pe < jobs.size() || next_store < pending_stores.size()) {
            // Drain any Store_C that is already ready on the DMA bus before/at dma_free
            if (next_store < pending_stores.size() &&
                (pending_stores[next_store].ready_cycle <= dma_free ||
                 next_load >= jobs.size())) {
                const auto &st = pending_stores[next_store++];
                const std::uint64_t cyc_c = std::max<std::uint64_t>(
                    1, static_cast<std::uint64_t>(std::ceil(static_cast<double>(st.bytes) /
                                                            cfg_.dram_bytes_per_cycle)));
                const std::uint64_t st_start = std::max(dma_free, st.ready_cycle);
                const std::uint64_t st_end = st_start + cyc_c;
                dma_free = st_end;
                emit("DMA_C", "Store_C", st_start, st_end, st.bytes);
                continue;
            }

            // Issue Load for next tile if double-buffer slot is available (at most 1 tile ahead of PE!)
            if (next_load < jobs.size() && next_load <= next_pe + 1) {
                const auto &job = jobs[next_load];
                const std::size_t slot = next_load % 2;
                const std::size_t a_bytes = job.cur_m * job.cur_k * cfg_.element_bytes;
                const std::size_t b_bytes = job.cur_k * job.cur_n * cfg_.element_bytes;
                bytes_read += a_bytes + b_bytes;
                const std::uint64_t cyc_a = std::max<std::uint64_t>(
                    1, static_cast<std::uint64_t>(std::ceil(static_cast<double>(a_bytes) /
                                                            cfg_.dram_bytes_per_cycle)));
                const std::uint64_t cyc_b = std::max<std::uint64_t>(
                    1, static_cast<std::uint64_t>(std::ceil(static_cast<double>(b_bytes) /
                                                            cfg_.dram_bytes_per_cycle)));
                const std::uint64_t load_start = std::max(dma_free, buf_free[slot]);
                const std::uint64_t a_end = load_start + cyc_a;
                const std::uint64_t b_end = a_end + cyc_b;
                dma_free = b_end;
                ready_time[next_load] = b_end;
                emit("DMA_A", "Load_A", load_start, a_end, a_bytes);
                emit("DMA_B", "Load_B", a_end, b_end, b_bytes);
                ++next_load;
            }

            // Advance PE computation for next_pe if its data is loaded
            if (next_pe < next_load) {
                const auto &job = jobs[next_pe];
                const std::size_t slot = next_pe % 2;
                const std::uint64_t pe_start = std::max(pe_free, ready_time[next_pe]);
                if (ready_time[next_pe] > pe_free) {
                    total_dma_stall_cycles += (ready_time[next_pe] - pe_free);
                }
                const std::uint64_t compute_cyc =
                    static_cast<std::uint64_t>(ceil_div(job.cur_m, cfg_.pe_rows)) *
                        static_cast<std::uint64_t>(ceil_div(job.cur_n, cfg_.pe_cols)) *
                        job.cur_k +
                    (cfg_.pe_rows + cfg_.pe_cols - 1);
                const std::uint64_t pe_end = pe_start + compute_cyc;
                pe_free = pe_end;
                buf_free[slot] = pe_end;
                total_compute_cycles += compute_cyc;
                emit("PE_ARRAY", "Compute_Tile", pe_start, pe_end,
                     job.cur_m * job.cur_n * job.cur_k * 2);

                if (job.is_last_k) {
                    const std::size_t c_bytes = job.cur_m * job.cur_n * 4;
                    bytes_written += c_bytes;
                    pending_stores.push_back(PendingStore{pe_end, c_bytes});
                }
                ++next_pe;
            }
        }
    }

    const std::uint64_t total_cycles = std::max(dma_free, pe_free);
    const double total_macs =
        static_cast<double>(m) * static_cast<double>(k) * static_cast<double>(n);
    const double peak_macs = static_cast<double>(total_cycles) *
                             static_cast<double>(cfg_.pe_rows) *
                             static_cast<double>(cfg_.pe_cols);

    SimReport rep;
    rep.total_cycles = total_cycles;
    rep.compute_cycles = total_compute_cycles;
    rep.dma_stall_cycles = total_dma_stall_cycles;
    rep.dram_bytes_read = bytes_read;
    rep.dram_bytes_written = bytes_written;
    rep.tile_m = tm;
    rep.tile_k = tk;
    rep.tile_n = tn;
    rep.mac_utilization = (peak_macs > 0.0) ? std::min(1.0, total_macs / peak_macs) : 0.0;
    const double total_dram_bytes = static_cast<double>(bytes_read + bytes_written);
    rep.arithmetic_intensity =
        (total_dram_bytes > 0.0) ? (2.0 * total_macs / total_dram_bytes) : 0.0;
    // cycles / (GHz * 1e9) * 1e6 = cycles / (clock_ghz * 1000) microseconds
    rep.predicted_latency_us = static_cast<double>(total_cycles) / (cfg_.clock_ghz * 1000.0);
    rep.bottleneck =
        (total_dma_stall_cycles > total_compute_cycles / 2) ? "Memory-Bound"
                                                            : "Compute-Bound";
    return rep;
}

void PerfettoSimObserver::on_event(const SimCycleEvent &event) {
    events_.push_back(event);
}

std::string PerfettoSimObserver::to_perfetto_json(double clock_ghz) const {
    if (clock_ghz <= 0.0) {
        throw std::invalid_argument("clock_ghz must be positive");
    }
    auto unit_tid = [](const std::string &u) -> int {
        if (u == "DMA_A") return 1;
        if (u == "DMA_B") return 2;
        if (u == "PE_ARRAY") return 3;
        if (u == "DMA_C") return 4;
        return 5;
    };

    std::ostringstream oss;
    oss << "{\"traceEvents\":[\n";
    for (std::size_t i = 0; i < events_.size(); ++i) {
        const auto &e = events_[i];
        // Map cycles to nanoseconds (or microseconds) at clock_ghz for clean Perfetto zoom
        const double ts_us = static_cast<double>(e.start_cycle) / clock_ghz / 1000.0;
        const double dur_us =
            static_cast<double>(e.end_cycle - e.start_cycle) / clock_ghz / 1000.0;
        oss << "  {\"name\":\"" << e.label << "\",\"cat\":\"" << e.unit
            << "\",\"ph\":\"X\",\"ts\":" << std::fixed << std::setprecision(4) << ts_us
            << ",\"dur\":" << dur_us << ",\"pid\":0,\"tid\":" << unit_tid(e.unit)
            << ",\"args\":{\"bytes\":" << e.bytes << "}}";
        if (i + 1 < events_.size()) {
            oss << ",";
        }
        oss << "\n";
    }
    oss << "]}\n";
    return oss.str();
}

void PerfettoSimObserver::write_json_file(const std::string &path,
                                          double clock_ghz) const {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        throw std::runtime_error("failed to write Perfetto JSON");
    }
    ofs << to_perfetto_json(clock_ghz);
}

std::vector<Dot4TestCase> generate_dot4_test_vectors(std::size_t count,
                                                     std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(-128, 127);
    std::vector<Dot4TestCase> cases;
    cases.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        Dot4TestCase tc{};
        std::int32_t acc = 0;
        for (std::size_t lane = 0; lane < 4; ++lane) {
            if (i == 0) {
                tc.a[lane] = 127;
                tc.b[lane] = 127;
            } else if (i == 1) {
                tc.a[lane] = -128;
                tc.b[lane] = -128;
            } else if (i == 2) {
                tc.a[lane] = -128;
                tc.b[lane] = 127;
            } else {
                tc.a[lane] = static_cast<std::int8_t>(dist(rng));
                tc.b[lane] = static_cast<std::int8_t>(dist(rng));
            }
            acc += static_cast<std::int32_t>(tc.a[lane]) *
                   static_cast<std::int32_t>(tc.b[lane]);
        }
        tc.expected_acc = acc;
        cases.push_back(tc);
    }
    return cases;
}

void write_dot4_vectors_hex(const std::vector<Dot4TestCase> &cases,
                            const std::string &path) {
    std::ofstream ofs(path);
    if (!ofs) {
        throw std::runtime_error("failed to open dot4 vector output file");
    }
    for (const auto &c : cases) {
        for (int i = 0; i < 4; ++i) {
            ofs << std::hex << std::setw(2) << std::setfill('0')
                << (static_cast<unsigned>(static_cast<std::uint8_t>(c.a[i]))) << " ";
        }
        for (int i = 0; i < 4; ++i) {
            ofs << std::hex << std::setw(2) << std::setfill('0')
                << (static_cast<unsigned>(static_cast<std::uint8_t>(c.b[i]))) << " ";
        }
        ofs << std::hex << std::setw(8) << std::setfill('0')
            << static_cast<std::uint32_t>(c.expected_acc) << "\n";
    }
}

} // namespace accel
