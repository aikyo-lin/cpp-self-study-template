# 实战工程：`accel_lab`（跨平台 AI 计算运行时与硬件仿真器）

本工程贯穿全套课程的所有 **11 个里程碑（M01–M11）**，原生支持 **Apple Silicon Mac（开发、ASan/UBSan/TSan 调试、微架构仿真与 Icarus Verilog 对拍）** 以及 **Windows NVIDIA GPU 笔记本（CUDA 内核与 PyTorch C++/CUDA 扩展）**。

## 整体架构与目录说明

![accel_lab 演进式跨平台 C++20 工程架构](assets/fig00_project_arch.png)

| 目录 / 文件 | 职责与学习用法 |
| :--- | :--- |
| `CMakeLists.txt` | 跨平台 CMake 构建（Clang/MSVC + Sanitizers + 可选 CUDA） |
| `include/accel/` | 清晰分层的对外头文件（接口契约与强类型定义） |
| `src/` | **【你的主战场】** 按里程碑 M01–M11 逐步实现各模块 |
| `reference/` | 完整参考实现（仅在自己写完并通过测试后对照架构） |
| `tests/` | M00–M11 单元测试与数值差分测试（CTest 分标签运行） |
| `benchmarks/` | 真实硬件测量、Roofline、算子融合、DSE 探索、Mini-LLM 测速 |
| `hw_verilog/` | M09：SystemVerilog INT8 MAC PE 与反压测试台（`iverilog`） |
| `cuda_lab/` | M10–M11：真实 NVIDIA CUDA 内核与 PyTorch 自定义算子 |
| `scripts/` | NumPy 数值对拍脚本、Verilog 联合仿真驱动与插图生成脚本 |

## 快速构建命令

### 1. macOS（日常开发与单里程碑测试）

```sh
# 首次配置（默认编译你正在写的 src/ 目录）
cmake -S 实战工程 -B 实战工程/build/debug -G Ninja -DCMAKE_BUILD_TYPE=Debug

# 编译并先跑 M00 冒烟测试验证环境
cmake --build 实战工程/build/debug -j4
ctest --test-dir 实战工程/build/debug -L m00 --output-on-failure

# 学到第 N 个专题时，单独运行对应里程碑测试（如 M01、M02...）
ctest --test-dir 实战工程/build/debug -L m01 --output-on-failure
```

### 2. 开启内存与并发检查（ASan / UBSan / TSan）

```sh
# 地址与未定义行为检查（M01–M11 通用）
cmake -S 实战工程 -B 实战工程/build/asan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DACCEL_ENABLE_SANITIZERS=ON
cmake --build 实战工程/build/asan -j4
ctest --test-dir 实战工程/build/asan -L m03 --output-on-failure

# 线程数据竞争检查（重点用于 M02 ThreadPool、M06 SIMT、M07 异步流）
cmake -S 实战工程 -B 实战工程/build/tsan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DACCEL_ENABLE_TSAN=ON
cmake --build 实战工程/build/tsan -j4
ctest --test-dir 实战工程/build/tsan -L m07 --output-on-failure
```

### 3. Release 性能基准 & 硬件仿真波形

> **重要**：永远不要用 Debug 模式跑性能 Benchmark！

```sh
cmake -S 实战工程 -B 实战工程/build/release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build 实战工程/build/release -j4

./实战工程/build/release/bench_gemm
./实战工程/build/release/bench_roofline
./实战工程/build/release/bench_fusion
./实战工程/build/release/sim_dse        # 生成 sim_trace_16x16.json，拖入 ui.perfetto.dev 查看波形
./实战工程/build/release/mini_llm_bench
```

### 4. Icarus Verilog 软硬联合对拍（M09）

```sh
python3 实战工程/scripts/run_verilog_cov.py
```

### 5. 真卡 CUDA 与 PyTorch（Google Colab T4 远程 / Windows 笔记本二选一）

#### 方式 A：Mac 本机直接调用 Google Colab 免费 T4 GPU（推荐，无需随身带 Windows）

本机已装好 `colab`（`google-colab-cli`）与全局 MCP `colab-mcp`。首次使用先在终端执行 `colab sessions` 完成一次浏览器 Google OAuth2 登录，然后随时在仓库根目录一键上传并开跑：

```sh
# 1. 申请云端 T4 GPU，打包上传当前 实战工程 源码（不到 1 MB）
colab new -s cuda --gpu T4
tar -czf /tmp/accel_src.tgz 实战工程/CMakeLists.txt 实战工程/include 实战工程/src 实战工程/reference 实战工程/tests 实战工程/benchmarks 实战工程/cuda_lab
colab upload -s cuda /tmp/accel_src.tgz /content/accel_src.tgz

# 2. 在云端 T4 上编译测试 M10 CUDA 内核与 M11 PyTorch 扩展（%%bash 无需配置 SSH 密钥）
colab exec -s cuda << 'EOF'
%%bash
set -e
rm -rf /content/proj && mkdir -p /content/proj
tar -xzf /content/accel_src.tgz -C /content/proj --strip-components=1
cmake -S /content/proj -B /content/build -DCMAKE_BUILD_TYPE=Release -DACCEL_ENABLE_CUDA=ON -DACCEL_USE_REFERENCE=ON
cmake --build /content/build -j4
ctest --test-dir /content/build -L m10 --output-on-failure
/content/build/bench_cuda
python3 /content/proj/cuda_lab/pytorch_ext/test_op.py --cuda
EOF

# 3. 测完务必释放云端算力
colab stop -s cuda
```

#### 方式 B：Windows NVIDIA 笔记本本地

在 Windows **x64 Native Tools Command Prompt for VS**（或配置好 MSVC + CUDA Toolkit 的终端）中：

```bat
cmake -S 实战工程 -B 实战工程\build\cuda -DCMAKE_BUILD_TYPE=Release -DACCEL_ENABLE_CUDA=ON
cmake --build 实战工程\build\cuda --config Release -j
ctest --test-dir 实战工程\build\cuda -C Release -L m10 --output-on-failure
实战工程\build\cuda\Release\bench_cuda.exe
python 实战工程\cuda_lab\pytorch_ext\test_op.py --cuda
```

### 6. 对照参考实现（卡住或做完复盘时）

如果你完成了某一章想对照架构取舍，可以临时用 `-DACCEL_USE_REFERENCE=ON` 在独立构建目录里运行参考版本与全部测试：

```sh
cmake -S 实战工程 -B 实战工程/build/ref -G Ninja -DCMAKE_BUILD_TYPE=Release -DACCEL_USE_REFERENCE=ON
cmake --build 实战工程/build/ref -j4
ctest --test-dir 实战工程/build/ref --output-on-failure
```
