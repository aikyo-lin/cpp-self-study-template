#include "accel/runtime/stream_runtime.hpp"
#include "accel/core/types.hpp"

#include <chrono>
#include <cstring>
#include <new>
#include <stdexcept>
#include <utility>

namespace accel {

DeviceBuffer::DeviceBuffer(std::size_t bytes) : bytes_(bytes) {
    if (bytes > 0) {
        ptr_ = static_cast<std::byte *>(
            ::operator new(bytes, std::align_val_t{64}));
        std::memset(ptr_, 0, bytes);
    }
}

DeviceBuffer::~DeviceBuffer() {
    if (ptr_) {
        ::operator delete(ptr_, std::align_val_t{64});
        ptr_ = nullptr;
    }
}

DeviceBuffer::DeviceBuffer(DeviceBuffer &&other) noexcept
    : ptr_(other.ptr_), bytes_(other.bytes_) {
    other.ptr_ = nullptr;
    other.bytes_ = 0;
}

DeviceBuffer &DeviceBuffer::operator=(DeviceBuffer &&other) noexcept {
    if (this != &other) {
        if (ptr_) {
            ::operator delete(ptr_, std::align_val_t{64});
        }
        ptr_ = other.ptr_;
        bytes_ = other.bytes_;
        other.ptr_ = nullptr;
        other.bytes_ = 0;
    }
    return *this;
}

Event::Event() : state_(std::make_shared<State>()) {}

void Event::record(Stream &stream) { stream.record_event(*this); }

void Event::synchronize() {
    std::unique_lock<std::mutex> lock(state_->mu);
    state_->cv.wait(lock, [this] { return state_->signaled; });
}

bool Event::is_completed() const {
    std::lock_guard<std::mutex> lock(state_->mu);
    return state_->signaled;
}

std::uint64_t Event::recorded_timestamp_ns() const {
    std::lock_guard<std::mutex> lock(state_->mu);
    return state_->timestamp_ns;
}

Stream::Stream(std::string name, TraceRecorder *tracer)
    : name_(std::move(name)), tracer_(tracer) {
    worker_ = std::thread(&Stream::worker_loop, this);
}

Stream::~Stream() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
}

std::future<void> Stream::enqueue(std::string label, std::function<void()> fn) {
    auto done = std::make_shared<std::promise<void>>();
    auto fut = done->get_future();
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (stop_) {
            throw std::runtime_error("Stream already stopped");
        }
        queue_.push(Task{std::move(label), std::move(fn), std::move(done)});
    }
    cv_.notify_one();
    return fut;
}

void Stream::worker_loop() {
    while (true) {
        Task task;
        {
            std::unique_lock<std::mutex> lock(mu_);
            cv_.wait(lock, [this] { return stop_ || !queue_.empty(); });
            if (stop_ && queue_.empty()) {
                return;
            }
            task = std::move(queue_.front());
            queue_.pop();
        }
        try {
            if (tracer_) {
                ScopedTrace trace(*tracer_, task.label, name_, 0);
                task.fn();
            } else {
                task.fn();
            }
            task.done->set_value();
        } catch (...) {
            task.done->set_exception(std::current_exception());
        }
    }
}

std::future<void> Stream::submit_h2d(DeviceBuffer &dst,
                                     std::shared_ptr<const std::vector<std::byte>> src,
                                     std::uint64_t simulated_copy_us) {
    if (!src) {
        throw std::invalid_argument("submit_h2d requires non-null host buffer");
    }
    if (src->size() > dst.size_bytes()) {
        throw std::invalid_argument("submit_h2d source exceeds device buffer capacity");
    }
    std::byte *dst_ptr = dst.raw_ptr();
    return enqueue("H2D", [dst_ptr, src = std::move(src), simulated_copy_us] {
        if (simulated_copy_us > 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(simulated_copy_us));
        }
        if (!src->empty()) {
            std::memcpy(dst_ptr, src->data(), src->size());
        }
    });
}

std::future<void> Stream::submit_d2h(std::shared_ptr<std::vector<std::byte>> dst,
                                     const DeviceBuffer &src,
                                     std::uint64_t simulated_copy_us) {
    if (!dst) {
        throw std::invalid_argument("submit_d2h requires non-null host buffer");
    }
    if (dst->size() > src.size_bytes()) {
        throw std::invalid_argument("submit_d2h destination exceeds device buffer size");
    }
    const std::byte *src_ptr = src.raw_ptr();
    return enqueue("D2H", [dst = std::move(dst), src_ptr, simulated_copy_us] {
        if (simulated_copy_us > 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(simulated_copy_us));
        }
        if (!dst->empty()) {
            std::memcpy(dst->data(), src_ptr, dst->size());
        }
    });
}

std::future<void> Stream::submit_kernel(std::string label, std::function<void()> fn) {
    if (!fn) {
        throw std::invalid_argument("submit_kernel requires non-null kernel");
    }
    return enqueue(std::move(label), std::move(fn));
}

void Stream::record_event(Event &ev) {
    auto state = ev.state_;
    {
        std::lock_guard<std::mutex> lock(state->mu);
        state->signaled = false;
    }
    TraceRecorder *tr = tracer_;
    (void)enqueue("record_event", [state, tr] {
        const auto now_ns = tr ? tr->now_ns()
                               : static_cast<std::uint64_t>(
                                     std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now().time_since_epoch())
                                         .count());
        {
            std::lock_guard<std::mutex> lock(state->mu);
            state->timestamp_ns = now_ns;
            state->signaled = true;
        }
        state->cv.notify_all();
    });
}

void Stream::wait_event(const Event &ev) {
    auto state = ev.state_;
    (void)enqueue("wait_event", [state] {
        std::unique_lock<std::mutex> lock(state->mu);
        state->cv.wait(lock, [&state] { return state->signaled; });
    });
}

void Stream::synchronize() {
    auto fut = enqueue("sync", [] {});
    fut.get();
}

} // namespace accel
