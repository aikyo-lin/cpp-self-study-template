#include "accel/runtime/stream_runtime.hpp"
#include "accel/core/types.hpp"

namespace accel {

DeviceBuffer::DeviceBuffer(std::size_t /*bytes*/) {
    throw NotImplementedError("M07", "DeviceBuffer::DeviceBuffer");
}

DeviceBuffer::~DeviceBuffer() = default;

DeviceBuffer::DeviceBuffer(DeviceBuffer &&other) noexcept
    : ptr_(other.ptr_), bytes_(other.bytes_) {
    other.ptr_ = nullptr;
    other.bytes_ = 0;
}

DeviceBuffer &DeviceBuffer::operator=(DeviceBuffer &&other) noexcept {
    if (this != &other) {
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
    throw NotImplementedError("M07", "Event::synchronize");
}

bool Event::is_completed() const { return false; }

std::uint64_t Event::recorded_timestamp_ns() const { return 0; }

Stream::Stream(std::string name, TraceRecorder *tracer)
    : name_(std::move(name)), tracer_(tracer) {
    // TODO(M07): launch worker_ thread
}

Stream::~Stream() {
    // TODO(M07): graceful shutdown
    (void)tracer_;
    (void)stop_;
}

std::future<void> Stream::enqueue(std::string /*label*/, std::function<void()> /*fn*/) {
    throw NotImplementedError("M07", "Stream::enqueue");
}

void Stream::worker_loop() {}

std::future<void> Stream::submit_h2d(DeviceBuffer & /*dst*/,
                                     std::shared_ptr<const std::vector<std::byte>> /*src*/,
                                     std::uint64_t /*simulated_copy_us*/) {
    throw NotImplementedError("M07", "Stream::submit_h2d");
}

std::future<void> Stream::submit_d2h(std::shared_ptr<std::vector<std::byte>> /*dst*/,
                                     const DeviceBuffer & /*src*/,
                                     std::uint64_t /*simulated_copy_us*/) {
    throw NotImplementedError("M07", "Stream::submit_d2h");
}

std::future<void> Stream::submit_kernel(std::string /*label*/,
                                        std::function<void()> /*fn*/) {
    throw NotImplementedError("M07", "Stream::submit_kernel");
}

void Stream::record_event(Event & /*ev*/) {
    throw NotImplementedError("M07", "Stream::record_event");
}

void Stream::wait_event(const Event & /*ev*/) {
    throw NotImplementedError("M07", "Stream::wait_event");
}

void Stream::synchronize() {
    throw NotImplementedError("M07", "Stream::synchronize");
}

} // namespace accel
