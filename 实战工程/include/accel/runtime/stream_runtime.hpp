#pragma once

#include "accel/core/profiler.hpp"

#include <condition_variable>
#include <cstddef>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace accel {

// RAII device buffer handle (simulated VRAM on CPU, or cudaMalloc/cudaFree on CUDA backend).
class DeviceBuffer {
  public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(std::size_t bytes);
    ~DeviceBuffer();

    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    DeviceBuffer(DeviceBuffer &&other) noexcept;
    DeviceBuffer &operator=(DeviceBuffer &&other) noexcept;

    std::size_t size_bytes() const noexcept { return bytes_; }
    std::byte *raw_ptr() noexcept { return ptr_; }
    const std::byte *raw_ptr() const noexcept { return ptr_; }

  private:
    std::byte *ptr_ = nullptr;
    std::size_t bytes_ = 0;
};

class Stream;

// Cross-stream synchronization event (non-blocking record, wait_event / synchronize).
class Event {
  public:
    Event();

    void record(Stream &stream);
    void synchronize();
    bool is_completed() const;
    std::uint64_t recorded_timestamp_ns() const;

  private:
    friend class Stream;
    struct State {
        mutable std::mutex mu;
        std::condition_variable cv;
        bool signaled = false;
        std::uint64_t timestamp_ns = 0;
    };
    std::shared_ptr<State> state_;
};

// Asynchronous command stream backed by a dedicated FIFO worker thread.
// Ensures safe async resource lifetime via shared_ptr capture and propagates task exceptions.
class Stream {
  public:
    explicit Stream(std::string name = "default", TraceRecorder *tracer = nullptr);
    ~Stream();

    Stream(const Stream &) = delete;
    Stream &operator=(const Stream &) = delete;

    std::future<void> submit_h2d(DeviceBuffer &dst, std::shared_ptr<const std::vector<std::byte>> src,
                                 std::uint64_t simulated_copy_us = 0);
    std::future<void> submit_d2h(std::shared_ptr<std::vector<std::byte>> dst, const DeviceBuffer &src,
                                 std::uint64_t simulated_copy_us = 0);
    std::future<void> submit_kernel(std::string label, std::function<void()> fn);

    void record_event(Event &ev);
    void wait_event(const Event &ev);
    void synchronize();

    const std::string &name() const noexcept { return name_; }

  private:
    void worker_loop();
    std::future<void> enqueue(std::string label, std::function<void()> fn);

    struct Task {
        std::string label;
        std::function<void()> fn;
        std::shared_ptr<std::promise<void>> done;
    };

    std::string name_;
    TraceRecorder *tracer_ = nullptr;
    std::mutex mu_;
    std::condition_variable cv_;
    std::queue<Task> queue_;
    bool stop_ = false;
    std::thread worker_;
};

} // namespace accel
