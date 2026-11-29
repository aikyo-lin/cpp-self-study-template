#include "accel/core/profiler.hpp"
#include "accel/core/types.hpp"
#include "accel/runtime/stream_runtime.hpp"

#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

int main() {
    using namespace accel;

    TraceRecorder tracer;
    Stream stream_copy("H2D_Stream", &tracer);
    Stream stream_compute("Compute_Stream", &tracer);

    // 1. Async lifetime pinning: host shared_ptr goes out of scope immediately after submit!
    DeviceBuffer d_buf(16 * sizeof(float));
    {
        auto host_src = std::make_shared<std::vector<std::byte>>(16 * sizeof(float));
        std::vector<float> vals(16, 3.5f);
        std::memcpy(host_src->data(), vals.data(), host_src->size());
        (void)stream_copy.submit_h2d(d_buf, host_src, 500);
    } // caller drops host_src here; Stream task still safely retains shared_ptr!

    Event copy_done;
    stream_copy.record_event(copy_done);

    // Compute stream waits for H2D event without blocking host thread
    stream_compute.wait_event(copy_done);
    (void)stream_compute.submit_kernel("ScaleByTwo", [&d_buf] {
        auto *p = reinterpret_cast<float *>(d_buf.raw_ptr());
        for (std::size_t i = 0; i < 16; ++i) p[i] *= 2.0f;
    });

    auto host_dst = std::make_shared<std::vector<std::byte>>(16 * sizeof(float));
    auto d2h_fut = stream_compute.submit_d2h(host_dst, d_buf, 0);
    d2h_fut.get();

    std::vector<float> out(16);
    std::memcpy(out.data(), host_dst->data(), host_dst->size());
    for (float v : out) expect(approx_equal(v, 7.0f), "stream pipeline result == 7.0");
    expect(copy_done.is_completed(), "H2D event signaled");

    // 2. Exception propagation from background stream task to future
    auto bad_fut = stream_compute.submit_kernel(
        "FailingKernel", [] { throw std::runtime_error("simulated device OOM"); });
    bool caught = false;
    try {
        bad_fut.get();
    } catch (const std::runtime_error &e) {
        caught = (std::string(e.what()).find("simulated device OOM") != std::string::npos);
    }
    expect(caught, "async exception propagated via std::future");
    expect(tracer.size() >= 2, "TraceRecorder captured async stream spans");

    std::cout << "[M07] Async Stream/Event Runtime tests passed.\n";
    return 0;
}
