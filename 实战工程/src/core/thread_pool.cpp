#include "accel/core/thread_pool.hpp"
#include "accel/core/types.hpp"

namespace accel {

ThreadPool::ThreadPool(std::size_t /*num_workers*/) {
    // TODO(M02): spawn worker threads running worker_loop()
}

ThreadPool::~ThreadPool() {
    // TODO(M02): signal stop_, wake all workers, and join every thread
    (void)stop_;
}

void ThreadPool::enqueue(std::function<void()> /*fn*/) {
    throw NotImplementedError("M02", "ThreadPool::enqueue");
}

void ThreadPool::worker_loop() {
    // TODO(M02): wait for tasks or stop_ under mutex, pop FIFO, execute outside lock
}

double parallel_sum_experiment(ThreadPool & /*pool*/, std::span<const float> /*values*/,
                               bool /*avoid_false_sharing*/,
                               std::size_t /*repeat_writes*/) {
    throw NotImplementedError("M02", "parallel_sum_experiment");
}

void gemm_parallel(ThreadPool & /*pool*/, std::span<const float> /*a*/,
                   std::span<const float> /*b*/, std::span<float> /*c*/,
                   std::size_t /*m*/, std::size_t /*k*/, std::size_t /*n*/) {
    throw NotImplementedError("M02", "gemm_parallel");
}

double RooflineModel::ridge_point() const {
    throw NotImplementedError("M02", "RooflineModel::ridge_point");
}

double RooflineModel::predict_gflops(double /*arithmetic_intensity*/) const {
    throw NotImplementedError("M02", "RooflineModel::predict_gflops");
}

bool RooflineModel::is_memory_bound(double /*arithmetic_intensity*/) const {
    throw NotImplementedError("M02", "RooflineModel::is_memory_bound");
}

double measure_memory_bandwidth_gbps(std::size_t /*num_floats*/, int /*iters*/) {
    throw NotImplementedError("M02", "measure_memory_bandwidth_gbps");
}

} // namespace accel
