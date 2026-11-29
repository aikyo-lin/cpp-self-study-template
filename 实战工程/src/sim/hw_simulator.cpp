#include "accel/sim/hw_simulator.hpp"
#include "accel/core/types.hpp"

namespace accel {

HwSimulator::HwSimulator(AcceleratorConfig cfg) : cfg_(cfg) {}

void HwSimulator::add_observer(std::shared_ptr<ISimObserver> observer) {
    observers_.push_back(std::move(observer));
}

SimReport HwSimulator::simulate_gemm(std::size_t /*m*/, std::size_t /*k*/,
                                     std::size_t /*n*/) {
    throw NotImplementedError("M09", "HwSimulator::simulate_gemm");
}

void PerfettoSimObserver::on_event(const SimCycleEvent &event) {
    events_.push_back(event);
}

std::string PerfettoSimObserver::to_perfetto_json(double /*clock_ghz*/) const {
    throw NotImplementedError("M09", "PerfettoSimObserver::to_perfetto_json");
}

void PerfettoSimObserver::write_json_file(const std::string & /*path*/,
                                          double /*clock_ghz*/) const {
    throw NotImplementedError("M09", "PerfettoSimObserver::write_json_file");
}

std::vector<Dot4TestCase> generate_dot4_test_vectors(std::size_t /*count*/,
                                                     std::uint32_t /*seed*/) {
    throw NotImplementedError("M09", "generate_dot4_test_vectors");
}

void write_dot4_vectors_hex(const std::vector<Dot4TestCase> & /*cases*/,
                            const std::string & /*path*/) {
    throw NotImplementedError("M09", "write_dot4_vectors_hex");
}

} // namespace accel
