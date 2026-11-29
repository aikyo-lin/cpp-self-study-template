#include "accel/core/profiler.hpp"
#include "accel/core/types.hpp"

#include <iostream>
#include <vector>

int main() {
    accel::expect(accel::checked_mul(3, 4) == 12, "checked_mul basic");
    accel::expect(accel::align_up(1, 64) == 64, "align_up 1->64");
    accel::expect(accel::align_up(64, 64) == 64, "align_up 64->64");
    accel::expect(accel::align_up(65, 64) == 128, "align_up 65->128");

    accel::TraceRecorder tracer;
    {
        accel::ScopedTrace t(tracer, "smoke_span", "m00", 1);
    }
    accel::expect(tracer.size() == 1, "ScopedTrace recorded event");
    const auto json = tracer.to_perfetto_json();
    accel::expect(json.find("smoke_span") != std::string::npos, "Perfetto JSON contains event");

    const auto summary = accel::summarize_samples({3.0, 1.0, 2.0, 50.0, 4.0}, 1e6, 4e6);
    accel::expect(accel::approx_equal(summary.median_ms, 3.0), "median is 3.0 ms");

    std::cout << "[M00] Toolchain & profiler infrastructure OK.\n";
    return 0;
}
