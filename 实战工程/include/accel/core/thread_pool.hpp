#pragma once

#include <condition_variable>
#include <cstddef>
#include <functional>
#include <future>
#include <mutex>
#include <queue>
#include <span>
#include <thread>
#include <type_traits>
#include <vector>

namespace accel {

// Fixed-size RAII ThreadPool with graceful drain-and-join shutdown.
class ThreadPool {
  public:
    explicit ThreadPool(std::size_t num_workers = std::thread::hardware_concurrency());
    ~ThreadPool();

    ThreadPool(const ThreadPool &) = delete;
    ThreadPool &operator=(const ThreadPool &) = delete;
    ThreadPool(ThreadPool &&) = delete;
    ThreadPool &operator=(ThreadPool &&) = delete;

    std::size_t num_workers() const noexcept { return workers_.size(); }

    template <typename F, typename R = std::invoke_result_t<F>>
    std::future<R> submit(F &&fn) {
        auto task = std::make_shared<std::packaged_task<R()>>(std::forward<F>(fn));
        std::future<R> fut = task->get_future();
        enqueue([task]() { (*task)(); });
        return fut;
    }

  private:
    void enqueue(std::function<void()> fn);
    void worker_loop();

    std::vector<std::thread> workers_;
    std::queue<std::function<void()>> queue_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false;
};

// Parallel reduction demonstrating False Sharing vs Cache-Line Padding.
// If avoid_false_sharing == false, threads repeatedly update adjacent doubles in one cache line.
double parallel_sum_experiment(ThreadPool &pool, std::span<const float> values,
                               bool avoid_false_sharing, std::size_t repeat_writes = 1);

// Parallelize M-tiles across ThreadPool workers using the packed 4x4 micro-kernel.
void gemm_parallel(ThreadPool &pool, std::span<const float> a, std::span<const float> b,
                   std::span<float> c, std::size_t m, std::size_t k, std::size_t n);

struct RooflineModel {
    double peak_gflops = 0.0;
    double dram_bandwidth_gbps = 0.0;

    double ridge_point() const; // FLOP/Byte where compute and bandwidth meet
    double predict_gflops(double arithmetic_intensity) const;
    bool is_memory_bound(double arithmetic_intensity) const;
};

// Measures sustainable copy/triad DRAM bandwidth in GB/s using large aligned arrays.
double measure_memory_bandwidth_gbps(std::size_t num_floats = 16 * 1024 * 1024, int iters = 8);

} // namespace accel
