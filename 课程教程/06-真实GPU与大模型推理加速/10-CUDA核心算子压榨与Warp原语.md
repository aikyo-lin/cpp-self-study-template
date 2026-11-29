# 专题 10 · 真实 CUDA 内核压榨与 Warp 原语（Windows NVIDIA GPU）

前面九章我们在 Mac 上已经打通了性能心智、现代 C++ 架构、SIMT 软件模型和硬件前仿真评估。现在把战场切换到你另一台 **配备 NVIDIA GPU 的 Windows 笔记本** 上——把我们在专题 06/07 抽象出来的“类 CUDA”执行与存储层次模型，直接写进真卡硅片（Silicon）里运行！

这一章围绕大模型推理部署中最核心的四类真实 CUDA 内核展开：**合并向量化访存 (`float4`)**、**Warp Shuffle 单遍融合算子 (`Online Softmax` & `Fused RMSNorm`)**、**Shared Memory 消 Bank 冲突的分块 GEMM**，以及专为 LLM Decode 设计的 **Weight-Only INT8 反量化 GEMV**。

---

## 一、大模型加速的核心真相：Prefill 与 Decode 是两种完全不同的物理瓶颈

很多初学者优化大模型时把全部精力都砸在 GEMM（矩阵×矩阵）上，结果上线实测单用户逐字生成的速度（Tokens/s）根本没怎么涨。用你在专题 02 学过的 Roofline 模型算一算就立刻明白为什么：

1. **Prefill 阶段（首字提示词并行处理，Prompt 长度 $M = 512$）**：
   - 计算形态是 **GEMM**：$C[512, 4096] = A[512, 4096] \times B[4096, 4096]$；
   - 算术强度高达几百 FLOP/Byte，属于 **Compute-Bound（算力受限）**——瓶颈在 Tensor Core / Shared Memory Tiled GEMM 能否喂饱算力单元。
2. **Decode 阶段（自回归每步只生成 1 个新 Token，$M = 1$）**：
   - 计算形态退化成 **GEMV（矩阵×向量）**：$y[1, 4096] = x[1, 4096] \times W[4096, 4096]$；
   - 每读取 1 个权重元素，只做 2 次乘加！FP16 下算术强度只有 $1$ FLOP/Byte（FP32 只有 $0.5$），而现代笔记本 GPU 显存带宽只有 ~200–400 GB/s，算力却高达几十 TFLOP/s——**Decode 阶段 95% 以上的时间都在等把权重从显存搬进 SM，是彻头彻尾的 Memory-Bound！**

因此，大模型部署加速的三大杀器在 CUDA 层面全部直指 **减少 Global Memory 搬运字节数**：
1. **`float4` 向量化访存**：把 4 个连续 `float` 打包成一条 128-bit `LDG.E.128` 显存读取指令，最大化显存总线事务效率；
2. **Warp Shuffle (`__shfl_xor_sync`) + Online Softmax 单遍融合**：传统 Softmax 要扫描输入行 3 遍（读一遍求 `max`，读一遍算 `exp` 求和，读一遍归一化写回）；利用在线递推公式 $(m, d)$ 合并，以及寄存器直接跨线程交换数据的 Warp Shuffle 原语，不需要反复读写 Global Memory 甚至省去部分 Shared Memory 同步；
3. **Weight-Only INT8 反量化 GEMV**：显存里只存 1 字节的 `int8_t` 权重（比 FP32 少搬 4 倍字节、比 FP16 少搬 2 倍字节！），Warp 内 32 个线程协作沿 $K$ 维合并读取同一行权重，直接在寄存器里乘以 `scale` 还原成 `float` 并做 Warp 归约——用极其廉价的几条寄存器乘法指令，白嫖几倍的显存带宽！

![真实 CUDA 优化：Decode 带宽瓶颈突破与 Online Softmax](../assets/fig10_cuda_decode_softmax.png)

---

## 二、逐个剖开四个真卡 CUDA 内核的实现细节

请对照阅读已为你准备好的真卡源码：[cuda_lab/cuda_kernels.cu](../../实战工程/cuda_lab/cuda_kernels.cu) 与头文件 [cuda_lab/cuda_kernels.cuh](../../实战工程/cuda_lab/cuda_kernels.cuh)：

### 1. Warp Shuffle 归约（为什么不用写 Shared Memory 也能跨线程求和？）

在同一个 Warp 的 32 个线程之间，NVIDIA GPU 提供了寄存器级直接交叉读取指令 `__shfl_xor_sync(0xffffffffu, val, offset)`：

```cpp
__inline__ __device__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}
```

5 次蝶形交换（`offset = 16, 8, 4, 2, 1`）不需要碰一次 Shared Memory，也不需要 `__syncthreads()`（Warp 内天然锁步，通过掩码 `0xffffffffu` 同步），几个周期就能把 32 个线程各自手里的局部和汇总出来！

### 2. Online Softmax（FlashAttention 的数学心脏）

传统 Softmax 需要先扫完一整行才知道全局最大值 $m$，再算 $\sum e^{x_i - m}$。Online Softmax 边扫边维护当前见过的最大值 `m_cur` 和缩放后的指数和 `d_cur`。当遇到一个更大的 `val > m_cur` 时，无需回头重扫已经加过的旧项，只需把旧和乘以一个修正因子重新缩放：

$$d_{\text{new}} = d_{\text{cur}} \cdot e^{m_{\text{cur}} - m_{\text{new}}} + e^{\text{val} - m_{\text{new}}}$$

而且令人惊叹的是，**这条 `(max, sum)` 合并律满足结合律**！这意味着各个线程先各自扫描自己的列分片得到局部 `(w_max, w_sum)`，再用 Warp Shuffle 蝶形两两合并，最后整行只需要读 1 遍求完归一化常数、第 2 遍写回结果即可（对短行甚至全部缓存在 L1 / 寄存器里）。

### 3. Shared Memory Tiled GEMM 中的 Bank Conflict 消除

回顾专题 06 在软件模拟器里算过的 32-Bank 规律，看 `tiled_gemm_kernel` 里的一行声明：

```cpp
__shared__ float As[TILE][TILE];
__shared__ float Bs[TILE][TILE + 1]; // 注意这 +1 列填充！
```

在内层计算循环 `for (int p = 0; p < TILE; ++p)` 中，同一个 Warp 的线程沿 `threadIdx.x` 横向展开计算同一行 `C[row][col]`：
- 读 `As[threadIdx.y][p]`：32 个线程读同一个地址，触发硬件广播（0 冲突）；
- 读 `Bs[p][threadIdx.x]`：32 个线程横向读连续列，落在连续 Bank 上（0 冲突）；但如果后续做矩阵转置写回或换个布局沿列读，把第二维设成 `TILE + 1` 能彻底打散跨列访问的 32-Bank 冲突！

### 4. 用 `cudaEvent_t` 精确测量真实瓶颈

CUDA Kernel 启动默认是**异步**的！千万不要用主机侧 `std::chrono` 围住 `kernel<<<...>>>()` 就以为测到了执行时间——那测到的只是 CPU 往驱动命令队列里发射启动指令的几微秒开销。必须像 [cuda_lab/bench_cuda.cu](../../实战工程/cuda_lab/bench_cuda.cu) 那样用设备端硬件事件 `cudaEventRecord` / `cudaEventElapsedTime`，把纯 Kernel 耗时和 H2D/D2H 拷贝耗时严格拆开报告。

---

## 三、本章工程实战（M10：Google Colab T4 / Windows NVIDIA GPU）

### 第一步：在真卡环境配置并验证 CUDA 编译

#### 方案 A：Mac 本机通过 `colab` CLI 调动云端 T4（无需携带 Windows）

首次使用先在终端运行一次 `colab sessions` 完成 Google 账号 OAuth 授权，随后执行：

```sh
colab new -s cuda --gpu T4
tar -czf /tmp/accel_src.tgz 实战工程/CMakeLists.txt 实战工程/include 实战工程/src 实战工程/reference 实战工程/tests 实战工程/benchmarks 实战工程/cuda_lab
colab upload -s cuda /tmp/accel_src.tgz /content/accel_src.tgz

colab exec -s cuda << 'EOF'
%%bash
set -e
rm -rf /content/proj && mkdir -p /content/proj
tar -xzf /content/accel_src.tgz -C /content/proj --strip-components=1
cmake -S /content/proj -B /content/build -DCMAKE_BUILD_TYPE=Release -DACCEL_ENABLE_CUDA=ON -DACCEL_USE_REFERENCE=ON
cmake --build /content/build -j4
ctest --test-dir /content/build -L m10 --output-on-failure
/content/build/bench_cuda
EOF

colab stop -s cuda
```

#### 方案 B：Windows NVIDIA 笔记本本地

打开 Windows **x64 Native Tools Command Prompt for VS**（确保已安装 Visual Studio C++ 组件及 NVIDIA CUDA Toolkit，先运行 `nvcc --version` 和 `nvidia-smi` 确认驱动与工具链正常）：

```bat
cmake -S 实战工程 -B 实战工程\build\cuda -DCMAKE_BUILD_TYPE=Release -DACCEL_ENABLE_CUDA=ON -DACCEL_USE_REFERENCE=ON
cmake --build 实战工程\build\cuda --config Release -j
ctest --test-dir 实战工程\build\cuda -C Release -L m10 --output-on-failure
实战工程\build\cuda\Release\bench_cuda.exe
```

*(提示：如果你正在逐步完成前面 `src/` 的 CPU 章节，可以先传 `-DACCEL_USE_REFERENCE=ON` 把 CPU 对比基线连上专门测 CUDA，或者等你自己写完 M01/M08 后去掉该开关全用你自己的 CPU 代码做差分对拍！)*

### 第二步：实测显存有效带宽与拓展实验

1. 从上面的 `bench_cuda` 输出中，记录显卡型号（如 Colab Tesla T4，带宽理论峰值 ~320 GB/s）、SM 数量以及 `vec_axpb_float4` 测得的实际有效显存带宽（GB/s）；
2. **动手改写实验（强烈建议亲自做一次对比）**：
   - **实验 A（合并 vs 非合并）**：在 `cuda_kernels.cu` 里临时把 `vec_axpb_float4` 改成普通标量逐元素读取，甚至故意加上一个跨步偏移 `x[(i * 32) % n]`，重跑 `bench_cuda`（Colab 上重新上传编译或用 `colab-mcp` 在 Notebook 里改 cell 重跑），亲眼观察显存带宽如何从几百 GB/s 暴跌到一个零头；
   - **实验 B（Bank 冲突实验）**：把 `tiled_gemm_kernel`（或者将 `TILE` 改为 `32`）测试加与不加 `+ 1` padding 的差异；
   - **实验 C（INT8 GEMV vs FP32 GEMM）**：把 [cuda_lab/test_cuda.cu](../../实战工程/cuda_lab/test_cuda.cu) 中的 `launch_dequant_gemv_i8` 接进 `bench_cuda.cu`，在典型大模型维度（例如 `K = 4096, N = 4096`）上实测 Batch=1 Weight-Only INT8 GEMV 的延迟与有效带宽，验证它到底接近你显卡理论显存带宽的百分之多少！
3. 延伸选读：[读本 03 · CUDA如何把硬件变成编程平台](../../读本/工程巡礼_03_CUDA如何把硬件变成编程平台.pdf) 与 [读本 04 · FlashAttention 与 Triton Fused Softmax](../../读本/工程巡礼_04_AI算子怎样围绕瓶颈设计.pdf)。
