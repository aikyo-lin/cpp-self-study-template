# 专题 06 · SIMT 执行模型与类 CUDA 软件模拟器

从这一阶段开始，我们正式切入你的核心目标之一：**理解并亲手建造一套“类 CUDA”执行抽象与运行时。**

很多同学在第一次用 CUDA 时最大的障碍，是脑子里还套着 CPU 多线程的思维惯性：把 `threadIdx.x` 当成一个普通 `std::thread`，把 `__shared__` 当成一个普通数组，把 `__syncthreads()` 当成随便加的保险锁。结果写出来的 kernel 要么在条件分支里死锁，要么触发 32-way Shared Memory Bank Conflict 把带宽打残到 1/32。

这一章我们**不先靠背 CUDA 语法，而是直接剖析 GPU 硬件执行模型（SIMT）的底层机制**，然后在你的 Mac 上用纯 C++20 写出一个可单步调试、支持 Block 内 `__syncthreads()` 屏障同步、带 **32-Bank 冲突定量检测器** 的 **软件 SIMT 模拟器（`SimtEngine`）**。

---

## 一、底层硬件原理：SIMT 不是“一万个 CPU 核心”

### 1. Warp 锁步执行与分支发散（Warp Divergence）

CPU 核心擅长单线程低延迟：每个核心有独立复杂的分支预测器、乱序执行引擎和巨大的私有 Cache。而 GPU 把绝大多数芯片面积省下来铺满成千上万个简单 ALU，把调度单位从“单线程”放大成 **Warp（NVIDIA GPU 上固定 32 个线程为一组）**：

- **同一个 Warp 里的 32 个线程共享同一个指令译码器和 PC（程序计数器）**，在同一拍时钟下对不同数据执行**同一条指令**（SIMT：Single Instruction, Multiple Threads）。
- 如果你写了条件分支：
  ```cpp
  if (tid % 2 == 0) {
      work_A(); // 偶数线程走这里
  } else {
      work_B(); // 奇数线程走这里
  }
  ```
  GPU 硬件通过一个 32-bit **Active Mask（活动掩码）** 处理分支：**整个 Warp 先把掩码设为 `0x55555555` 跑一遍 `work_A()`（此时另一半线程空转等在原地！），然后再把掩码翻转成 `0xAAAAAAAA` 跑一遍 `work_B()`**。分支不仅没变并行，反而让整组时间变成两段串行之和！

### 2. Global Memory 合并访存（Coalescing）

当一个 Warp 的 32 个线程同时读全局显存 `float *ptr` 时，内存控制器同样按 **32B / 128B 缓存扇区（Sector）** 搬运：
- 如果线程 `t` 读 `ptr[base + t]`（相邻线程访问相邻地址），32 个 `float`（128 字节）恰好落进 **1 次合并事务**，有效带宽利用率 100%；
- 如果线程 `t` 跨步读 `ptr[t * 32]`，每次只用扇区里的 4 字节却要搬回整个扇区，显存有效带宽直接跌成 **1/8 到 1/32**！

### 3. Shared Memory 32-Bank 冲突与“广播免费”铁律

片上 Shared Memory（每 SM 数十至上百 KB，延迟约 20–30 周期，带宽高达 TB/s）在硬件上被切成 **32 个独立物理内存条（Bank）**，连续的 4 字节字（Word / `float`）按轮转（Round-Robin）映射到不同 Bank：

$$\text{bank}(w) = w \bmod 32$$

同一个时钟周期内，如果同一个 Warp 的 32 个线程访问 Shared Memory：
- **不同线程访问不同 Bank**（如 `smem[tid]`）：32 个 Bank 同时吐数据，**1 个周期完成（0 次 Bank Conflict）**；
- **多个线程访问同一个地址**（如大家同时读 `smem[0]`）：硬件触发 **Broadcast（广播）**，依然 **0 次 Bank Conflict**！
- **多个线程访问同一个 Bank 的不同地址**（如跨步 32 访问矩阵一列 `smem[tid * 32]`，所有地址都模 32 余 0，全撞在 Bank 0 上！）：Bank 0 一次只能服务 1 个地址，**32 个请求被迫串行排成 32 拍完成（31 次额外冲突周期）**！

在工程上（包括我们专题 10 要写的 CUDA Tiled GEMM），最经典的消除方法就是声明 Shared Memory 时多垫一列 **`__shared__ float tile[32][32 + 1]`**——这短短的 `+1` 把列步长从 `32` 错开成 `33`，立刻让同一列的 32 个元素落进 32 个互不冲突的 Bank！

![GPU SIMT 执行模型：Warp 分支发散与 Shared Memory Bank 冲突](../assets/fig06_simt_banks.png)

---

## 二、为什么不能在 `if` 分支里写 `__syncthreads()`？

Block 内的线程靠 `__syncthreads()`（对应我们模拟器里的 `ctx.sync_threads()`）做栅栏同步：**整个 Block 内的所有线程都必须抵达同一个同步点，才能一起放行继续往下跑。**

C++20 标准库新增的 **`std::barrier<>`** 恰好精准建模了这一语义（内部通过原子计数 + 阶段翻转 Sense-Reversing 实现跨轮次可复用屏障）。如果你在自己的核函数里写了：

```cpp
if (ctx.thread_idx.x < 8) {
    ctx.sync_threads(); // 灾难！另一半线程永远进不来，整个 Block 死锁！
}
```

在我们的 CPU 软件模拟器 `SimtEngine` 上跑一遍，你会立刻在本地看见这个 Block 永远挂起卡死——先在 Mac 上把这种并行同步的心智模型练到零失误，等上真卡时调试时间会减少十倍。

---

## 三、本章工程实战（M06）

打开以下文件完成里程碑 06：
- SIMT 引擎接口：[include/accel/runtime/simt_engine.hpp](../../实战工程/include/accel/runtime/simt_engine.hpp)
- 实现文件：[src/runtime/simt_engine.cpp](../../实战工程/src/runtime/simt_engine.cpp)
- 测试文件：[tests/test_m06_simt.cpp](../../实战工程/tests/test_m06_simt.cpp)

### 动手要点与验证

1. 在 `SharedMemoryBanked::count_warp_bank_conflicts` 中实现准确的硬件 Bank 冲突统计模型：
   - 遍历 `word_indices`，按 `bank = addr % num_banks` 归组；
   - **去重同一地址**（多个 lane 读同一个 `addr` 是硬件广播，不增加冲突数！）；
   - 找出单个 Bank 中**不同地址的最大数量 `max_ways`**，冲突额外周期数为 `max_ways - 1`。
2. 实现 `SimtEngine::launch(grid, block, shared_floats, kernel)`：
   - 对 `grid` 中的每个 Block，创建一个独立的 `SharedMemoryBanked` 和一个线程数为 `block.total()` 的 `std::barrier<>`；
   - 用 `std::jthread` 启动 Block 内所有虚拟线程执行 `kernel(ctx)`，确保该 Block 全部线程 `join` 完成后再推进下一波（或并发）。
3. 读懂 [tests/test_m06_simt.cpp](../../实战工程/tests/test_m06_simt.cpp) 里的 **Shared Memory 树形并行归约（Tree Reduction）**：
   - 第 1 步：每个线程把自己负责的全局输入写进 `ctx.smem` 后调用 `ctx.sync_threads()`；
   - 第 2 步：折半归约 `for (stride = block_dim.x / 2; stride > 0; stride >>= 1)`，注意**每轮读写之间必须插 `ctx.sync_threads()`**，否则快线程会把慢线程还没读走的旧值提前覆盖掉！
4. 运行 Debug、ASan 和 ThreadSanitizer 验证（TSan 能帮你检验软件模拟器的多核内存屏障是否完全合规）：
   ```sh
   cmake --build 实战工程/build/debug -j4
   ctest --test-dir 实战工程/build/debug -L m06 --output-on-failure

   cmake --build 实战工程/build/tsan -j4
   ctest --test-dir 实战工程/build/tsan -L m06 --output-on-failure
   ```
5. 延伸选读：[读本 03 · 线程、块与 warp & 存储层次与数据复用](../../读本/工程巡礼_03_CUDA如何把硬件变成编程平台.pdf)。
