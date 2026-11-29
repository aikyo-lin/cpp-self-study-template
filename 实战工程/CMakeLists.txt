cmake_minimum_required(VERSION 3.20)
project(accel_lab VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(ACCEL_ENABLE_SANITIZERS "Enable ASan and UBSan (not compatible with TSan)" OFF)
option(ACCEL_ENABLE_TSAN "Enable ThreadSanitizer (Clang/GCC on macOS/Linux)" OFF)
option(ACCEL_USE_REFERENCE "Build against reference implementations instead of student src/" OFF)
option(ACCEL_ENABLE_CUDA "Enable NVIDIA CUDA kernels and benchmarks (Windows/Linux GPU)" OFF)

if(ACCEL_ENABLE_SANITIZERS AND ACCEL_ENABLE_TSAN)
    message(FATAL_ERROR "ACCEL_ENABLE_SANITIZERS and ACCEL_ENABLE_TSAN cannot both be ON.")
endif()

# ==============================================================================
# Shared C++20 compiler flags (AppleClang / Clang / GCC / MSVC)
# ==============================================================================
add_library(accel_options INTERFACE)
target_compile_features(accel_options INTERFACE cxx_std_20)

if(MSVC)
    target_compile_options(accel_options INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:/W4;/utf-8;/permissive->
    )
else()
    target_compile_options(accel_options INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wconversion;-Werror=return-type>
    )
endif()

if(ACCEL_ENABLE_SANITIZERS)
    if(MSVC)
        target_compile_options(accel_options INTERFACE /fsanitize=address)
    else()
        target_compile_options(accel_options INTERFACE
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all
        )
        target_link_options(accel_options INTERFACE -fsanitize=address,undefined)
    endif()
endif()

if(ACCEL_ENABLE_TSAN)
    if(MSVC)
        message(WARNING "ThreadSanitizer is not supported on MSVC.")
    else()
        target_compile_options(accel_options INTERFACE -fsanitize=thread -fno-omit-frame-pointer)
        target_link_options(accel_options INTERFACE -fsanitize=thread)
    endif()
endif()

find_package(Threads REQUIRED)

if(ACCEL_USE_REFERENCE)
    set(ACCEL_IMPL_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/reference")
    message(STATUS "accel_lab: Building REFERENCE implementations (verification mode)")
else()
    set(ACCEL_IMPL_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/src")
    message(STATUS "accel_lab: Building STUDENT workspace in src/")
endif()

# ==============================================================================
# Core Library: accel_lib
# ==============================================================================
add_library(accel_lib STATIC
    src/common/profiler.cpp
    "${ACCEL_IMPL_ROOT}/core/cpu_gemm.cpp"
    "${ACCEL_IMPL_ROOT}/core/thread_pool.cpp"
    "${ACCEL_IMPL_ROOT}/tensor/arena.cpp"
    "${ACCEL_IMPL_ROOT}/tensor/tensor.cpp"
    "${ACCEL_IMPL_ROOT}/tensor/dispatcher.cpp"
    "${ACCEL_IMPL_ROOT}/ir/graph_ir.cpp"
    "${ACCEL_IMPL_ROOT}/runtime/simt_engine.cpp"
    "${ACCEL_IMPL_ROOT}/runtime/stream_runtime.cpp"
    "${ACCEL_IMPL_ROOT}/sim/quant_eval.cpp"
    "${ACCEL_IMPL_ROOT}/sim/hw_simulator.cpp"
    "${ACCEL_IMPL_ROOT}/llm/mini_llm.cpp"
)

target_include_directories(accel_lib PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(accel_lib PUBLIC
    accel_options
    Threads::Threads
)

# ==============================================================================
# Optional Real CUDA Backend (Windows / Linux NVIDIA GPU)
# ==============================================================================
if(ACCEL_ENABLE_CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
            set(CMAKE_CUDA_ARCHITECTURES "native")
        else()
            set(CMAKE_CUDA_ARCHITECTURES "75")
        endif()
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)

    add_library(accel_cuda STATIC
        cuda_lab/cuda_kernels.cu
    )
    target_include_directories(accel_cuda PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/cuda_lab"
    )
    target_link_libraries(accel_cuda PUBLIC accel_lib)
    target_compile_definitions(accel_lib PUBLIC ACCEL_HAS_CUDA=1)

    add_executable(bench_cuda cuda_lab/bench_cuda.cu)
    target_link_libraries(bench_cuda PRIVATE accel_cuda)
endif()

# ==============================================================================
# Benchmarks & Tools
# ==============================================================================
add_executable(bench_gemm benchmarks/bench_gemm.cpp)
target_link_libraries(bench_gemm PRIVATE accel_lib)

add_executable(bench_roofline benchmarks/bench_roofline.cpp)
target_link_libraries(bench_roofline PRIVATE accel_lib)

add_executable(bench_fusion benchmarks/bench_fusion.cpp)
target_link_libraries(bench_fusion PRIVATE accel_lib)

add_executable(sim_dse benchmarks/sim_dse.cpp)
target_link_libraries(sim_dse PRIVATE accel_lib)

add_executable(mini_llm_bench benchmarks/mini_llm_bench.cpp)
target_link_libraries(mini_llm_bench PRIVATE accel_lib)

# ==============================================================================
# CTest Unit & Differential Suites (Milestone 00 - 11)
# ==============================================================================
enable_testing()

function(accel_add_test target_name source_file label_name)
    add_executable(${target_name} "${source_file}")
    target_link_libraries(${target_name} PRIVATE accel_lib)
    add_test(NAME ${target_name} COMMAND ${target_name})
    set_tests_properties(${target_name} PROPERTIES LABELS "${label_name}")
endfunction()

accel_add_test(test_m00_smoke       tests/test_m00_smoke.cpp       "m00")
accel_add_test(test_m01_gemm        tests/test_m01_gemm.cpp        "m01")
accel_add_test(test_m02_concurrency tests/test_m02_concurrency.cpp "m02")
accel_add_test(test_m03_tensor      tests/test_m03_tensor.cpp      "m03")
accel_add_test(test_m04_dispatch    tests/test_m04_dispatch.cpp    "m04")
accel_add_test(test_m05_graph_ir    tests/test_m05_graph_ir.cpp    "m05")
accel_add_test(test_m06_simt        tests/test_m06_simt.cpp        "m06")
accel_add_test(test_m07_runtime     tests/test_m07_runtime.cpp     "m07")
accel_add_test(test_m08_quant       tests/test_m08_quant.cpp       "m08")
accel_add_test(test_m09_hw_sim      tests/test_m09_hw_sim.cpp      "m09")
accel_add_test(test_m11_mini_llm    tests/test_m11_mini_llm.cpp    "m11")

if(ACCEL_ENABLE_CUDA)
    add_executable(test_m10_cuda cuda_lab/test_cuda.cu)
    target_link_libraries(test_m10_cuda PRIVATE accel_cuda)
    add_test(NAME test_m10_cuda COMMAND test_m10_cuda)
    set_tests_properties(test_m10_cuda PROPERTIES LABELS "m10")
endif()
