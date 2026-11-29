# 从零构建 AI 计算系统：现代 C++ 架构、类 CUDA 运行时与软硬件协同

本教程专为**已经完成现代 C++ 基础与 `chip8-emu` 工程实践**的学习者重构编导。彻底告别“48 课碎片打卡与单函数填空”，聚焦**底层硬件原理、工业级 C++ 设计模式、画 RTL 前的 C++ 仿真定量评估，以及真实 NVIDIA GPU 大模型推理加速**。

![accel_lab 演进式跨平台 C++20 工程架构](实战工程/assets/fig00_project_arch.png)

## 课程总览（6 阶段 · 11 专题）

| 阶段 | 专题教程 | 工程里程碑 | 核心底层原理与设计模式 |
|---|---|---|---|
| **一、硬件真相与 CPU 算子** | [01 · Cache、SIMD 与矩阵乘极限优化](课程教程/01-硬件真相与CPU算子/01-Cache与矩阵乘优化.md) | `M01`: 4 阶递进 GEMM | Cache Line (128B/64B)、局部性、指针别名、Data Packing、4x4 寄存器微内核 |
| | [02 · 多线程底层、伪共享与 Roofline](课程教程/01-硬件真相与CPU算子/02-多线程伪共享与Roofline.md) | `M02`: ThreadPool + 带宽压测 | MESI 协议、False Sharing、Acquire/Release 内存序、ThreadPool 模式、Roofline |
| **二、Tensor 与设计模式** | [03 · Strided 视图、Arena 与强类型](课程教程/02-Tensor内核与设计模式/03-Strided视图与Arena内存池.md) | `M03`: Arena + N 维 Tensor | 步长索引与零拷贝广播、内存对齐、Bump/Arena 分配器、Handle-Body 与 Strong Types |
| | [04 · 算子分发、注册表与类型擦除](课程教程/02-Tensor内核与设计模式/04-算子分发与类型擦除.md) | `M04`: Dispatcher + SmallCallable | vtable 开销 vs 静态分发、自注册 Factory、Strategy、手写 SBO 类型擦除 |
| **三、计算图与编译优化** | [05 · 静态 IR、算子融合与 Liveness 规划](课程教程/03-计算图与算子融合/05-静态IR融合与Liveness内存规划.md) | `M05`: Index DAG + 融合 + Autograd | Memory Wall、Index-based Arena IR、`std::variant` 访问者、算子融合、静态内存复用 |
| **四、类 CUDA 运行时** | [06 · SIMT 执行模型与软件模拟器](课程教程/04-类CUDA运行时与SIMT抽象/06-SIMT执行模型与软模拟器.md) | `M06`: SimtEngine + Bank 检测 | SIMT vs MIMD、Warp Divergence、Shared Memory Bank Conflict、Block 屏障模拟 |
| | [07 · 异步 Stream、Event 与流水线](课程教程/04-类CUDA运行时与SIMT抽象/07-异步Stream与Event依赖引擎.md) | `M07`: Mini-CUDA 异步运行时 | H2D/D2H 传输重叠、异步生命周期保活、并发任务队列、Event DAG 与 `future` 异常传播 |
| **五、硬件前仿真评估** | [08 · 量化定点通路与精度退化评估](课程教程/05-硬件前仿真与协同评估/08-量化定点通路与精度退化评估.md) | `M08`: INT8/INT4 定点评估器 | 对称分组量化、INT8×INT8→INT32 位宽传播、定点 Requant、SQNR 与余弦相似度 |
| | [09 · 加速器微架构仿真与 Verilog 对拍](课程教程/05-硬件前仿真与协同评估/09-加速器微架构周期仿真与Verilog对拍.md) | `M09`: HwSimulator + RTL 对拍 | PE 阵列 vs SRAM 双缓冲、DSE 设计空间探索、Observer 模式 + Perfetto 波形、`iverilog` 对拍 |
| **六、真实 GPU 与大模型** | [10 · CUDA 核心算子压榨与 Warp 原语](课程教程/06-真实GPU与大模型推理加速/10-CUDA核心算子压榨与Warp原语.md) | `M10`: Windows GPU CUDA 内核 | 合并访存 `float4`、Warp Shuffle Online Softmax & RMSNorm、Tiled GEMM、Weight-Only INT8 GEMV |
| | [11 · PyTorch 扩展与 Mini-LLM 端到端加速](课程教程/06-真实GPU与大模型推理加速/11-PyTorch算子扩展与MiniLLM端到端加速.md) | `M11`: PyTorch Op + Mini-LLM 推理 | `TORCH_LIBRARY` 注册与 `gradcheck`、KV-Cache Arena、RoPE + SwiGLU 解码与跨端性能评估 |

---

## 日常跨平台工作流（Mac 开发与仿真 + Windows 跑真卡 CUDA）

1. **教程阅读与实现**：按序号打开 `课程教程/` 中的专题长文，随后在 [实战工程](实战工程/README.md) 的 `include/accel/` 和 `src/` 中动手编写对应里程碑代码，并通过 `ctest -L m01`（或 `-L m02` 等）与 Sanitizer 检查。
2. **Mac 本机（日常主战）**：完成专题 `01`–`09` 及 `11` 的纯 CPU / 软硬件仿真 / Icarus Verilog 对拍部分。
3. **Windows 笔记本（NVIDIA GPU 实测）**：将整个仓库同步到 Windows 笔记本后，开启 `-DACCEL_ENABLE_CUDA=ON` 编译运行 `cuda_lab/` 中的真实 CUDA 内核、Benchmark 与 PyTorch 自定义算子。
4. **延伸工程读本**：[读本目录](读本/README.md) 中的 6 册深度 PDF（SmallVector、Eigen、PyTorch Tensor/Dispatcher、CUDA、FlashAttention、MLIR/TVM、TPU/Gemmini）已按专题对应，可在读完对应专题后作为拓展视野材料。
