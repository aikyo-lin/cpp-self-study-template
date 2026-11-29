#pragma once

#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace accel {

struct TraceEvent {
    std::string name;
    std::string category;
    std::uint64_t ts_ns = 0;  // start timestamp (nanoseconds or cycles)
    std::uint64_t dur_ns = 0; // duration
    std::uint32_t pid = 0;
    std::uint32_t tid = 0;
};

// Thread-safe Chrome Tracing / Perfetto JSON exporter (open at https://ui.perfetto.dev).
class TraceRecorder {
  public:
    TraceRecorder();

    void reset();
    void record(std::string name, std::string category, std::uint64_t ts_ns,
                std::uint64_t dur_ns, std::uint32_t pid = 0, std::uint32_t tid = 0);

    std::uint64_t now_ns() const;
    std::size_t size() const;
    std::string to_perfetto_json() const;
    void write_json_file(std::string_view path) const;

  private:
    std::chrono::steady_clock::time_point origin_;
    mutable std::mutex mu_;
    std::vector<TraceEvent> events_;
};

class ScopedTrace {
  public:
    ScopedTrace(TraceRecorder &recorder, std::string name, std::string category = "cpu",
                std::uint32_t tid = 0);
    ~ScopedTrace();

    ScopedTrace(const ScopedTrace &) = delete;
    ScopedTrace &operator=(const ScopedTrace &) = delete;

  private:
    TraceRecorder &recorder_;
    std::string name_;
    std::string category_;
    std::uint32_t tid_;
    std::uint64_t start_ns_;
};

struct BenchmarkSummary {
    double min_ms = 0.0;
    double median_ms = 0.0;
    double p95_ms = 0.0;
    double gflops = 0.0;
    double gbps = 0.0;
};

BenchmarkSummary summarize_samples(std::vector<double> ms_samples, double flops = 0.0,
                                   double bytes = 0.0);

// Prevents compiler dead-code elimination in benchmarks without changing observable math.
template <typename T> inline void do_not_optimize(const T &value) {
#if defined(__clang__) || defined(__GNUC__)
    asm volatile("" : : "r,m"(value) : "memory");
#else
    volatile const T *p = &value;
    (void)p;
#endif
}

} // namespace accel
