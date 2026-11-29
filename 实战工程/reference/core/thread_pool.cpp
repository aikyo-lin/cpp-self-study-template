#include "accel/core/thread_pool.hpp"
#include "accel/core/cpu_gemm.hpp"
#include "accel/core/profiler.hpp"
#include "accel/core/types.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <vector>

namespace accel {

ThreadPool::ThreadPool(std::size_t num_workers) {
    if (num_workers == 0) {
        num_workers = 1;
    }
    workers_.reserve(num_workers);
    for (std::size_t i = 0; i < num_workers; ++i) {
        workers_.emplace_back(&ThreadPool::worker_loop, this);
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    for (auto &w : workers_) {
        if (w.joinable()) {
            w.join();
        }
    }
}

void ThreadPool::enqueue(std::function<void()> fn) {
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (stop_) {
            throw std::runtime_error("cannot submit to stopped ThreadPool");
        }
        queue_.push(std::move(fn));
    }
    cv_.notify_one();
}

void ThreadPool::worker_loop() {
    while (true) {
        std::function<void()> task;
        {
            std::unique_lock<std::mutex> lock(mu_);
            cv_.wait(lock, [this] { return stop_ || !queue_.empty(); });
            if (stop_ && queue_.empty()) {
                return;
            }
            task = std::move(queue_.front());
            queue_.pop();
        }
        task();
    }
}

namespace {
struct alignas(kDefaultCacheLineBytes) PaddedDouble {
    double value = 0.0;
};
} // namespace

double parallel_sum_experiment(ThreadPool &pool, std::span<const float> values,
                               bool avoid_false_sharing, std::size_t repeat_writes) {
    if (repeat_writes == 0) {
        throw std::invalid_argument("repeat_writes must be >= 1");
    }
    if (values.empty()) {
        return 0.0;
    }

    const std::size_t workers = std::min(pool.num_workers(), values.size());
    std::vector<std::future<void>> futs;
    futs.reserve(workers);

    if (!avoid_false_sharing) {
        // Deliberate False Sharing: all partial slots sit back-to-back in one cache line.
        std::vector<double> packed_slots(workers, 0.0);
        std::size_t begin = 0;
        for (std::size_t t = 0; t < workers; ++t) {
            const std::size_t count =
                values.size() / workers + (t < values.size() % workers ? 1u : 0u);
            const std::size_t end = begin + count;
            futs.push_back(pool.submit([values, begin, end, t, repeat_writes, &packed_slots] {
                for (std::size_t r = 0; r < repeat_writes; ++r) {
                    volatile double *slot = &packed_slots[t];
                    double acc = 0.0;
                    for (std::size_t i = begin; i < end; ++i) {
                        acc += static_cast<double>(values[i]);
                        *slot = acc;
                    }
                }
            }));
            begin = end;
        }
        for (auto &f : futs) {
            f.get();
        }
        double total = 0.0;
        for (double v : packed_slots) {
            total += v;
        }
        return total;
    } else {
        std::vector<PaddedDouble> padded_slots(workers);
        std::size_t begin = 0;
        for (std::size_t t = 0; t < workers; ++t) {
            const std::size_t count =
                values.size() / workers + (t < values.size() % workers ? 1u : 0u);
            const std::size_t end = begin + count;
            futs.push_back(pool.submit([values, begin, end, t, repeat_writes, &padded_slots] {
                double final_val = 0.0;
                for (std::size_t r = 0; r < repeat_writes; ++r) {
                    double acc = 0.0;
                    for (std::size_t i = begin; i < end; ++i) {
                        acc += static_cast<double>(values[i]);
                    }
                    final_val = acc;
                }
                padded_slots[t].value = final_val;
            }));
            begin = end;
        }
        for (auto &f : futs) {
            f.get();
        }
        double total = 0.0;
        for (const auto &s : padded_slots) {
            total += s.value;
        }
        return total;
    }
}

void gemm_parallel(ThreadPool &pool, std::span<const float> a, std::span<const float> b,
                   std::span<float> c, std::size_t m, std::size_t k, std::size_t n) {
    const std::size_t mk = checked_mul(m, k);
    const std::size_t kn = checked_mul(k, n);
    const std::size_t mn = checked_mul(m, n);
    if (a.size() != mk || b.size() != kn || c.size() != mn) {
        throw std::invalid_argument("gemm_parallel shape mismatch");
    }
    std::fill(c.begin(), c.end(), 0.0f);
    if (m == 0 || k == 0 || n == 0) {
        return;
    }

    const std::size_t workers = std::min(pool.num_workers(), m);
    if (workers <= 1 || m * k * n < 32768) {
        gemm_packed_4x4(a, b, c, m, k, n);
        return;
    }

    std::vector<std::future<void>> futs;
    futs.reserve(workers);
    std::size_t r0 = 0;
    for (std::size_t t = 0; t < workers; ++t) {
        const std::size_t rows = m / workers + (t < m % workers ? 1u : 0u);
        const std::size_t r1 = r0 + rows;
        futs.push_back(pool.submit([a, b, c, r0, rows, k, n] {
            gemm_packed_4x4(a.subspan(r0 * k, rows * k), b,
                            c.subspan(r0 * n, rows * n), rows, k, n);
        }));
        r0 = r1;
    }
    for (auto &f : futs) {
        f.get();
    }
}

double RooflineModel::ridge_point() const {
    if (peak_gflops <= 0.0 || dram_bandwidth_gbps <= 0.0) {
        throw std::invalid_argument("RooflineModel parameters must be positive");
    }
    return peak_gflops / dram_bandwidth_gbps;
}

double RooflineModel::predict_gflops(double arithmetic_intensity) const {
    if (arithmetic_intensity < 0.0 || peak_gflops <= 0.0 || dram_bandwidth_gbps <= 0.0) {
        throw std::invalid_argument("invalid Roofline inputs");
    }
    return std::min(peak_gflops, arithmetic_intensity * dram_bandwidth_gbps);
}

bool RooflineModel::is_memory_bound(double arithmetic_intensity) const {
    return arithmetic_intensity < ridge_point();
}

double measure_memory_bandwidth_gbps(std::size_t num_floats, int iters) {
    if (num_floats == 0 || iters <= 0) {
        throw std::invalid_argument("invalid STREAM benchmark parameters");
    }
    std::vector<float> src(num_floats, 1.25f);
    std::vector<float> dst(num_floats, 0.0f);

    // Warmup
    for (std::size_t i = 0; i < num_floats; ++i) {
        dst[i] = src[i] * 1.0001f + 0.5f;
    }
    do_not_optimize(dst[0]);

    std::vector<double> samples_ms;
    samples_ms.reserve(static_cast<std::size_t>(iters));
    for (int it = 0; it < iters; ++it) {
        const auto t0 = std::chrono::steady_clock::now();
        float *__restrict d = dst.data();
        const float *__restrict s = src.data();
        for (std::size_t i = 0; i < num_floats; ++i) {
            d[i] = s[i] * 1.0001f + 0.5f;
        }
        const auto t1 = std::chrono::steady_clock::now();
        do_not_optimize(dst[num_floats - 1]);
        const double ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        samples_ms.push_back(ms);
    }

    // 1 read + 1 write = 2 * num_floats * 4 bytes
    const double bytes_moved = 2.0 * static_cast<double>(num_floats) * sizeof(float);
    return summarize_samples(std::move(samples_ms), 0.0, bytes_moved).gbps;
}

} // namespace accel
