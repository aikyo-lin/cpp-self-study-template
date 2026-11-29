# 专题 11 · PyTorch 自定义算子接入 & Mini-LLM 端到端推理加速闭环

走到最后一章，我们要把前面十个专题积累的所有积木——**CPU Cache 分块优化、Arena 内存池、Quantization 仅权重量化、Cycle-Approximate 硬件仿真器、以及真实 NVIDIA CUDA 内核**——全部拼装进两项工业级毕业成果里：

1. **接入真实 PyTorch 生态**：把你手写的融合 `RMSNorm` 注册为 PyTorch 原生 C++/CUDA 自定义算子（`torch.ops.study_accel.fused_rmsnorm`），打通 Dispatcher 注册、FakeTensor 元数据推导、解析反向梯度以及 `opcheck` / `gradcheck` 契约验证；
2. **端到端 Mini-LLM 推理引擎与跨端性能评估**：在纯 C++ 下跑通一个完整的自回归 Transformer 解码闭环（Embedding → RMSNorm → Q/K/V 投影 → RoPE 旋转位置编码 → Arena 预分配 KV-Cache → Causal Attention → SwiGLU FFN → LM Head），并把 **FP32 朴素版**、**INT8 量化加速版** 与 **硬件仿真器预测周期** 放到同一张报告桌面上对照分析。

---

## 一、PyTorch 是如何把你的 CUDA 内核接进 Python 训练/推理图的？

平时在 Python 里调用 `torch.nn.functional.rms_norm`，背后其实穿过四道清晰的分层边界（建议对照 [cuda_lab/pytorch_ext/op_study.cpp](../../实战工程/cuda_lab/pytorch_ext/op_study.cpp)、[op_study_cuda.cu](../../实战工程/cuda_lab/pytorch_ext/op_study_cuda.cu) 与 [test_op.py](../../实战工程/cuda_lab/pytorch_ext/test_op.py) 逐行对照阅读）：

![PyTorch C++/CUDA 扩展分派链与 Mini-LLM 自回归解码闭环](../assets/fig11_pytorch_mini_llm.png)

看清楚这里和你专题 04 自己手写的 `Dispatcher` 如出一辙的设计思想！尤其留意 `RMSNorm` 反向梯度的解析推导（这是面试和写手写融合算子反向的高频硬核公式）：

设输入行向量 $x \in \mathbb{R}^D$，缩放权重 $w \in \mathbb{R}^D$，前向 $r = \left(\frac{1}{D}\sum_{j=1}^D x_j^2 + \epsilon\right)^{-1/2}$，$y_i = r x_i w_i$。给定上游梯度 $g_i = \frac{\partial L}{\partial y_i}$，令 $m_i = g_i w_i$：

$$\frac{\partial L}{\partial w_i} = \sum_{\text{rows}} g_i \cdot r x_i, \qquad \frac{\partial L}{\partial x_i} = r \left(m_i - \frac{r^2}{D}\left(\sum_{j=1}^D m_j x_j\right) x_i\right)$$

在 `test_op.py` 中，PyTorch 会同时用两套严苛的工具审讯你的自定义算子：
- `torch.autograd.gradcheck`：对每个输入元素用有限差分验证你的解析反向公式有没有漏项或符号写反；
- `torch.library.opcheck`：检查你的 Schema 声明、FakeTensor 形状推导、非连续张量处理是否满足 `torch.compile` 的全部框架契约。

---

## 二、大模型自回归推理的完整 C++ 系统解剖

打开 [include/accel/llm/mini_llm.hpp](../../实战工程/include/accel/llm/mini_llm.hpp) 与 [reference/llm/mini_llm.cpp](../../实战工程/reference/llm/mini_llm.cpp)，看看一个真实的 Llama / Qwen 风格 Decoder 模型在单 Token 解码（Decode Step）时究竟在做什么：

### 1. Arena 预分配 KV-Cache（消灭推理过程中的任何动态扩容）

在自回归生成第 `pos` 个 token 时，第 `l` 层 Attention 的 Query 只需要算当前这 1 个 token，但 Key 和 Value 必须回看历史 `0 .. pos` 全部 token！如果每生成一个字就给历史 `K/V` 做 `vector::push_back` 扩容搬家，延迟会彻底不可控。

因此我们在模型加载时直接用 **专题 03 写的 `ArenaAllocator`** 一次性按 `num_layers × max_seq_len × hidden_dim × 2` 申请一块 128 字节对齐的连续静态池（`class KVCache`），每个 token 到来时只需做一次 $O(1)$ 指针偏移定位 `k_slot(layer, pos)` 直接原地写入。

### 2. RoPE（旋转位置编码）与 SwiGLU 前馈网络

- **RoPE**：按 head 内相邻偶数/奇数维度成对旋转 $(x_{2i}, x_{2i+1}) \mapsto (x_{2i}\cos\theta - x_{2i+1}\sin\theta,\; x_{2i}\sin\theta + x_{2i+1}\cos\theta)$，把相对位置信息无参数地编码进 $Q \cdot K^T$ 内积里；
- **SwiGLU**：现代开源大模型标配的门控 MLP：$\text{out} = W_{\text{down}}\big(\text{SiLU}(W_{\text{gate}} x) \odot (W_{\text{up}} x)\big)$，包含三次大矩阵向量乘，刚好直接受益于我们在专题 08 实现的 **`linear_weight_only_i8`**！

---

## 三、本章工程实战（M11 毕业系统验收）

### 第一部分：完成 C++ Mini-LLM 解码系统（Mac & Windows 通用）

打开以下文件完成里程碑 11：
- 接口声明：[include/accel/llm/mini_llm.hpp](../../实战工程/include/accel/llm/mini_llm.hpp)
- 实现文件：[src/llm/mini_llm.cpp](../../实战工程/src/llm/mini_llm.cpp)
- 测试与基准：[tests/test_m11_mini_llm.cpp](../../实战工程/tests/test_m11_mini_llm.cpp) · [benchmarks/mini_llm_bench.cpp](../../实战工程/benchmarks/mini_llm_bench.cpp)

1. 实现 `KVCache`（基于 `ArenaAllocator` 一次性分配、精确计算 `(layer, pos)` 偏移并做边界检查）。
2. 实现 `make_deterministic_mini_llm`（生成 FP32 权重的同时，调用你 M08 的 `quantize_sym_i8` 预量化每一层的线性层权重）。
3. 实现 `llm_forward_token` 的完整 Decode 前向链路，同时支持 `CpuNaiveF32` 和 `CpuFastQuantI8` 两条执行路径。
4. 运行单元测试、ASan 和 Release 端到端吞吐对比：
   ```sh
   cmake --build 实战工程/build/debug -j4
   ctest --test-dir 实战工程/build/debug -L m11 --output-on-failure

   cmake --build 实战工程/build/asan -j4
   ctest --test-dir 实战工程/build/asan -L m11 --output-on-failure

   cmake --build 实战工程/build/release -j4
   ./实战工程/build/release/mini_llm_bench
   ```
   观察 `CpuNaiveF32` 与 `CpuFastQuantI8` 的 Token/s 差距、最终 Logits 的 Cosine Similarity 与 SQNR，以及 `HwSimulator` 对其中单层 Decode `GEMV (1 x H x H)` 给出的 MAC 利用率诊断（为什么在硬件阵列下 `M=1` Decode 的利用率会极低？如果做成 **Continuous Batching ($M = 16$ 或 $32$)**，仿真器的利用率会怎么飙升？你可以改一行 `simulate_gemm(16, H, H)` 验证猜想！）。

### 第二部分：在真卡（Google Colab T4 或 Windows NVIDIA）上跑通 PyTorch 自定义算子

**如果使用 Google Colab T4**：确保已在 `colab new -s cuda --gpu T4` 会话上传过 `实战工程`（方式同专题 10），直接在 Colab 执行：

```sh
colab exec -s cuda << 'EOF'
%%bash
python3 /content/proj/cuda_lab/pytorch_ext/test_op.py --cuda
EOF
```

**如果使用 Windows 本地 NVIDIA GPU**：在配置好 PyTorch（带 CUDA 版）和 Ninja 的终端中执行：

```bat
python 实战工程\cuda_lab\pytorch_ext\test_op.py --cuda
```

确认输出 `[cpu] forward, gradcheck, and opcheck PASSED!` 与 `[cuda] forward, gradcheck, and opcheck PASSED!`（使用 Colab 时跑完记得执行 `colab stop -s cuda` 释放资源）。

### 毕业思考与下一步延伸

走到这里，你已经亲手用 C++20 搭起了从 **Cache/SIMD 微内核 → 并发线程池与 Roofline → Strided Tensor 与 Arena 内存池 → 自注册 Dispatcher 与 SBO 类型擦除 → 静态图融合与 Liveness 内存复用 → 软件 SIMT 模拟器 → 异步 Stream/Event 运行时 → INT8/INT4 定点量化评估 → Cycle 级硬件仿真器与 Verilog 对拍 → 真卡 CUDA 与 Mini-LLM 解码闭环** 的完整 AI 系统软硬件栈。

如果你打算继续往硬件设计或推理框架深耕，最自然的三条下一步自研课题是：
1. **接入真实开源权重**：用 Python 把 HuggingFace `TinyLlama-1.1B` 或 `Qwen2.5-0.5B` 的权重按二进制导出，喂给你的 `mini_llm_bench` 真正吐出流畅的英文/中文续写，并加上你在专题 02 写的 `ThreadPool` + `gemm_parallel` / CUDA Backend 跑出实际 Token/s；
2. **把硬件仿真器接进 `Dispatcher`**：为 `HwSimulator` 扩展注意力分块（FlashAttention SRAM Tile 调度），在写哪怕一行 Attention 硬件加速器 RTL 之前，用你的仿真器算出最优片上 SRAM 大小和流水线利用率；
3. **扩展 SystemVerilog 硬件阵列**：把 `pe_mac_array.sv` 从 4 通道一维点积扩展成真正的 4×4 或 8×8 二维脉动阵列，继续用你的 C++ `HwSimulator` 自动吐出激励与 Perfetto 波形，一拍一拍和 `iverilog` 差分对拍到底。
