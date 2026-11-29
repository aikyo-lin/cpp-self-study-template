#include "accel/core/profiler.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace accel {

TraceRecorder::TraceRecorder() : origin_(std::chrono::steady_clock::now()) {}

void TraceRecorder::reset() {
    std::lock_guard<std::mutex> lock(mu_);
    origin_ = std::chrono::steady_clock::now();
    events_.clear();
}

std::uint64_t TraceRecorder::now_ns() const {
    const auto elapsed = std::chrono::steady_clock::now() - origin_;
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
}

void TraceRecorder::record(std::string name, std::string category, std::uint64_t ts_ns,
                           std::uint64_t dur_ns, std::uint32_t pid, std::uint32_t tid) {
    std::lock_guard<std::mutex> lock(mu_);
    events_.push_back(
        TraceEvent{std::move(name), std::move(category), ts_ns, dur_ns, pid, tid});
}

std::size_t TraceRecorder::size() const {
    std::lock_guard<std::mutex> lock(mu_);
    return events_.size();
}

static std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
        }
        out.push_back(c);
    }
    return out;
}

std::string TraceRecorder::to_perfetto_json() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::ostringstream oss;
    oss << "{\"traceEvents\":[\n";
    for (std::size_t i = 0; i < events_.size(); ++i) {
        const auto &e = events_[i];
        const double ts_us = static_cast<double>(e.ts_ns) / 1000.0;
        const double dur_us = static_cast<double>(e.dur_ns) / 1000.0;
        oss << "  {\"name\":\"" << json_escape(e.name) << "\",\"cat\":\""
            << json_escape(e.category) << "\",\"ph\":\"X\",\"ts\":" << ts_us
            << ",\"dur\":" << dur_us << ",\"pid\":" << e.pid << ",\"tid\":" << e.tid
            << "}";
        if (i + 1 < events_.size()) {
            oss << ",";
        }
        oss << "\n";
    }
    oss << "]}\n";
    return oss.str();
}

void TraceRecorder::write_json_file(std::string_view path) const {
    std::ofstream ofs(std::string(path), std::ios::binary);
    if (!ofs) {
        throw std::runtime_error("Failed to open trace output file");
    }
    ofs << to_perfetto_json();
}

ScopedTrace::ScopedTrace(TraceRecorder &recorder, std::string name, std::string category,
                         std::uint32_t tid)
    : recorder_(recorder), name_(std::move(name)), category_(std::move(category)),
      tid_(tid), start_ns_(recorder.now_ns()) {}

ScopedTrace::~ScopedTrace() {
    const std::uint64_t end_ns = recorder_.now_ns();
    const std::uint64_t dur = end_ns >= start_ns_ ? (end_ns - start_ns_) : 0;
    recorder_.record(std::move(name_), std::move(category_), start_ns_, dur, 0, tid_);
}

BenchmarkSummary summarize_samples(std::vector<double> ms_samples, double flops,
                                   double bytes) {
    if (ms_samples.empty()) {
        throw std::invalid_argument("summarize_samples requires at least one sample");
    }
    std::sort(ms_samples.begin(), ms_samples.end());
    const std::size_t n = ms_samples.size();
    BenchmarkSummary out;
    out.min_ms = ms_samples.front();
    out.median_ms = (n % 2 == 1)
                        ? ms_samples[n / 2]
                        : (0.5 * ms_samples[n / 2 - 1] + 0.5 * ms_samples[n / 2]);
    const std::size_t p95_idx =
        std::min(n - 1, static_cast<std::size_t>(0.95 * static_cast<double>(n - 1)));
    out.p95_ms = ms_samples[p95_idx];

    const double sec = out.median_ms * 1e-3;
    if (sec > 0.0) {
        if (flops > 0.0) {
            out.gflops = (flops / sec) / 1e9;
        }
        if (bytes > 0.0) {
            out.gbps = (bytes / sec) / 1e9;
        }
    }
    return out;
}

} // namespace accel
