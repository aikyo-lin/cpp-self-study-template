# 专题 01 · Cache、TLB、SIMD 与矩阵乘法的极限优化

你在第 13–15 课已经写过一维行主序偏移和纳秒计时器。从这一章起，我们彻底脱离“单个函数填空”，转而进入真实计算系统的第一道物理铁律：**现代处理器上，绝大多数算子并不是被乘法器拖慢的，而是被“把数据从主存搬进寄存器”的速度拖慢的。**

在设计任何 AI 加速器或写任何 CUDA 内核之前，你必须先在自己的 CPU 上亲手打通一条完整的矩阵乘法（GEMM）优化阶梯——从每秒不到几个 GFLOP/s 的朴素三重循环，一步步压榨到逼近单核硬件极限的 **Packed 4×4 寄存器微内核**。你会发现，后面我们在 GPU 上学 Shared Memory Tiling、在硬件仿真器里算 SRAM 双缓冲，本质上全都是这里“数据重用”原理在不同硬件层次上的翻版。

---

## 一、底层物理真相：CPU 眼里的内存不是数组

写 C 语言时我们习惯把 `float A[M][K]` 想象成一块均匀的方格纸：访问 `A[i][j]` 和访问 `A[i+1][j]` 看起来都是“一次数组下标读取”。但在真实的物理硬件上，这两次读取的延迟可能相差 **上百倍**。

现代 CPU 核心并不是按“单个 `float`（4 字节）”向内存要数据，而是以 **Cache Line（缓存行）** 为最小搬运单位：

- 在 x86（含你的 Windows 笔记本 CPU）上，一条 Cache Line 通常是 **64 字节**（16 个 `float`）；
- 在 Apple Silicon（你的 Mac M 系列芯片）上，L1/L2 Cache Line 高达 **128 字节**（32 个 `float`）。

![CPU 存储层次与矩阵乘访存局部性对比](../assets/fig01_cache_hierarchy.png)

当你读 `B[0][0]` 时，硬件不仅把 `B[0][0]` 拿上来，还顺手把紧挨着的 `B[0][1] ... B[0][31]` 一起拉进了 L1 Cache。如果下一条指令恰好要用 `B[0][1]`（**空间局部性**），这次读取几乎免费；但如果下一条指令跳去读下一行的 `B[1][0]`（列跨步访问），当矩阵宽度 $N$ 较大时，刚搬上来的另外 31 个 `float` 还没摸热就被新行挤出 L1 Cache——这就是 **Cache Thrashing（缓存抖动）**。

此外还有一层容易被忽略的开销：**TLB（Translation Lookaside Buffer）**。操作系统用虚拟内存页（macOS arm64 为 16 KB/页，Windows x86 为 4 KB/页）管理地址映射。如果跨步步长刚好跨越多个内存页，不仅 L1 Cache 失效，连虚拟地址到物理地址的页表快表也会跟着缺失。

---

## 二、从 `ijk` 到 `Packed 4x4`：四阶演进的本质

给定行主序矩阵乘 $C[M, N] = A[M, K] \times B[K, N]$，总浮点运算次数是固定的 $2MKN$（每次乘加算 2 FLOPs）。四版实现的数学结果完全相同，差别全在 **数据移动次数与寄存器驻留**：

### 第一阶：`ijk` 朴素循环为什么慢？

```cpp
for (size_t i = 0; i < m; ++i)
    for (size_t j = 0; j < n; ++j) {
        float acc = 0.0f;
        for (size_t p = 0; p < k; ++p)
            acc += a[i * k + p] * b[p * n + j]; // 灾难在这里！
        c[i * n + j] = acc;
    }
```

最内层沿着 `p` 前进：`a[i * k + p]` 步长为 1，非常友好；但 `b[p * n + j]` 每次跳跃 `n` 个 `float`！如果 `n = 1024`，每次跳 4 KB，几乎**每一次读 `B` 都打穿 L1 Cache**，编译器也极难对 `b[p * n + j]` 生成连续向量加载指令。

### 第二阶：`ikj` 循环重排改变了什么？

仅仅把 `j` 和 `p` 两层交换：

```cpp
for (size_t i = 0; i < m; ++i) {
    float *__restrict c_row = c.data() + i * n;
    for (size_t p = 0; p < k; ++p) {
        const float a_ip = a[i * k + p];        // 循环外提进标量寄存器
        const float *__restrict b_row = b.data() + p * n;
        for (size_t j = 0; j < n; ++j)
            c_row[j] += a_ip * b_row[j];        // A 不动，B 和 C 全是步长 1 顺序流！
    }
}
```

注意这里一个非常关键的 C++ 底层细节——**指针别名（Pointer Aliasing）**。如果不写 `__restrict`（或者不把 `c` 指针明确告诉编译器它与 `a`/`b` 互不重叠），编译器在编译最内层 `c_row[j] += ...` 时，必须保守假设 `c_row` 和 `b_row` 可能指向同一块重叠内存，从而**放弃部分激进向量化或被迫每次回写主存**。加上 `__restrict`（C++ 非标准但 Clang/GCC 广泛支持的扩展，MSVC 对应 `__restrict`）并配合连续下标 `j`，编译器就能放心地把内层编译成 ARM NEON (`FMLA v0.4s, v1.4s, v2.s[0]`) 或 x86 AVX2 (`VFMADD`) 指令，一条指令同时完成 4 个或 8 个 `float` 的乘加！

### 第三阶：为什么单纯 Cache Tiling（分块）还不够快？

在 `ikj` 中，虽然内层是顺序流，但如果 $N = 1024$、$K = 1024$，整行 `B` 占 $4\text{ KB}$，整块 `B` 占 $4\text{ MB}$。扫完 `i = 0` 的整个 `p = 0..1023` 时，前面用过的 `B` 行已经被冲刷出 L1 Cache，等到 `i = 1` 回来时还得从 L2/L3 重新拉。

分块（`gemm_blocked`）把三重循环切成长宽为 `(tile_m, tile_k, tile_n)` 的小立方体，试图让一块 `A[tile_m, tile_k]`、一块 `B[tile_k, tile_n]` 和一块 `C[tile_m, tile_n]` 同时驻留在 L1/L2 Cache 中被反复重用。

但即使做了 Cache Tiling，如果直接写三层标量循环，仍然会撞上两个微架构瓶颈：
1. **L1 Cache 写回压力**：每次内层累加都在读改写 `c[i * n + j]` 内存位置；
2. **跨步与尾块分支阻碍向量化**：`a` 的行和 `b` 的行在内存里相隔 `k * 4` 和 `n * 4` 字节，容易在同一组 Cache Set 上发生关联度冲突（Set-Associative Conflict Miss）。

### 第四阶：工业级真相——Data Packing + 4×4 寄存器微内核（Micro-Kernel）

真正高性能的 BLAS（OpenBLAS / BLIS / Eigen）以及推理引擎（`llama.cpp`）采用同一套结构：**把“数据重排（Packing）”和“寄存器微内核（Micro-Kernel）”拆开**：

![Data Packing 与 4x4 寄存器微内核实测性能跃迁](../assets/fig01_gemm_packing.png)

微内核主循环（`4x4 Register Blocking`）的核心计算完全在寄存器里进行，整个 `KC` 归约过程对 `C` 内存 **零次写回**：

```cpp
// acc[4][4] 全程驻留寄存器，仅在 KC 循环结束后一次性写回 C[4x4]
for (int p = 0; p < kc; ++p) {
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            acc[r][c] += pa[r] * pb[c];
    pa += 4;
    pb += 4;
}
```

算一笔账：对一个 $4 \times 4$ 微内核，每沿着 $K$ 走一步，我们只读入 $4 + 4 = 8$ 个 `float`（32 字节），却做了 $4 \times 4 \times 2 = 32$ 次浮点运算，且 **0 次写入内存**！而当边界维度不是 4 的倍数时，Packing 阶段顺手补 `0.0f`（Zero-padding），微内核主体完全不用写 `if (col < n)` 分支，只在写回阶段处理边缘块。

---

## 三、工程落地：建立你的 `accel_lab` 底座并验证 M01

请打开 [实战工程/README.md](../../实战工程/README.md) 熟悉构建方式，然后阅读本次需要实现的契约接口：

- 头文件：[include/accel/core/cpu_gemm.hpp](../../实战工程/include/accel/core/cpu_gemm.hpp)
- 你的实现文件：[src/core/cpu_gemm.cpp](../../实战工程/src/core/cpu_gemm.cpp)
- 单元测试与边缘差分：[tests/test_m01_gemm.cpp](../../实战工程/tests/test_m01_gemm.cpp)
- 性能对比程序：[benchmarks/bench_gemm.cpp](../../实战工程/benchmarks/bench_gemm.cpp)

### 动手步骤

1. 先运行 M00 冒烟测试确认整个工程编译与 `CTest` 正常：
   ```sh
   cmake -S 实战工程 -B 实战工程/build/debug -G Ninja -DCMAKE_BUILD_TYPE=Debug
   cmake --build 实战工程/build/debug -j4
   ctest --test-dir 实战工程/build/debug -L m00 --output-on-failure
   ```
2. 在 [src/core/cpu_gemm.cpp](../../实战工程/src/core/cpu_gemm.cpp) 中依次实现：
   - `gemm_naive_ijk`
   - `gemm_ikj`
   - `gemm_blocked`
   - `gemm_packed_4x4`（注意处理任意非 4 倍数维度如 `1x1`, `3x5`, `65x37x67` 以及 `k = 0` 空收缩情况，并用 `checked_mul` 校验形状防溢出）。
3. 跑通正确性与 ASan/UBSan 检查：
   ```sh
   cmake --build 实战工程/build/debug -j4
   ctest --test-dir 实战工程/build/debug -L m01 --output-on-failure

   cmake -S 实战工程 -B 实战工程/build/asan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DACCEL_ENABLE_SANITIZERS=ON
   cmake --build 实战工程/build/asan -j4
   ctest --test-dir 实战工程/build/asan -L m01 --output-on-failure
   ```
4. 切换到 **Release (-O3)** 编译并运行 `bench_gemm`（注意第 5 项 `parallel_packed_4x4` 等专题 02 实现后再一起看）：
   ```sh
   cmake -S 实战工程 -B 实战工程/build/release -G Ninja -DCMAKE_BUILD_TYPE=Release
   cmake --build 实战工程/build/release -j4
   ./实战工程/build/release/bench_gemm
   ```

### 实验观察与思考（不用写八股文，用实测数字回答）

- 记录你本机 `naive_ijk`、`loop_ikj`、`blocked_64`、`packed_4x4` 在 Release 下的中位耗时与 GFLOP/s。
- 试着改一下 `bench_gemm` 的矩阵大小（例如从 `256` 改成 `512` 或 `1024`）：为什么在 `256`（总共仅 256 KB，能装进 M 系列芯片的 L2 Cache）时 `ikj` 和 `packed_4x4` 差距相对温和，而矩阵变大超出 L2 Cache 后差距会急剧拉大？
- 课外延伸阅读（可选）：[读本 04 · AI算子怎样围绕瓶颈设计](../../读本/工程巡礼_04_AI算子怎样围绕瓶颈设计.pdf) 中关于数据重用与分块层次的章节。
