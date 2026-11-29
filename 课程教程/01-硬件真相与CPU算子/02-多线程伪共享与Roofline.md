# 专题 02 · 多线程底层、伪共享、线程池与 Roofline 建模

上一个专题我们把单核矩阵乘喂到了接近 SIMD 吞吐的极限，但现代 Apple Silicon 和桌面处理器都有 8–16 个物理核心。初学者写多线程最常踩两个坑：第一，每次调用算子就现造一堆 `std::thread / std::jthread`，线程创建销毁直接吃掉几十微秒；第二，看似每个线程只写自己的数组槽位、毫无数据竞争，性能却比单核还慢好几倍。

这一章我们从硬件缓存一致性协议讲起，亲手设计一个工业级 **RAII ThreadPool**，用对照实验现场制造一次 **False Sharing（伪共享）性能雪崩**，最后实测你这台电脑的内存带宽与算力天花板，建立整套课程贯穿使用的 **Roofline 定量评估模型**。

---

## 一、底层原理：为什么“各写各的变量”也会相互拖死？

### 1. MESI 缓存一致性与 False Sharing（伪共享）

每个 CPU 核心都有自己私有的 L1 数据缓存。假设我们起 4 个线程做并行归约，把每个线程的结果放在相邻的 `double partials[4]` 里（共 `4 × 8 = 32` 字节）：

![MESI 伪共享与 Roofline 定量性能模型](../assets/fig02_false_sharing_roofline.png)

虽然从 C++ 语言视角看，线程 0 只写 `partials[0]`，线程 1 只写 `partials[1]`，**没有任何数据竞争（Data Race），ThreadSanitizer 也不会报警**；但从硬件 MESI 协议来看，缓存一致性的管理粒度是 **Cache Line**，不是单个 `double`！两个核心频繁写入同一条缓存行的不同偏移，会导致整条缓存行在核心之间像乒乓球一样疯狂失效、回写、重传——这就是 **False Sharing（伪共享）**。

解决办法在 C++11/17/20 中非常直接：
1. **计算过程中只写局部寄存器/栈变量**，线程结束前只写一次结果槽位；
2. 若多个线程必须高频写入各自状态，用 **`alignas(128)`**（覆盖 Apple Silicon 的 128B 缓存行与 x86 的 64B 缓存行）把每个槽位强行隔开到不同的物理缓存行。

### 2. 原子操作与内存序（`acquire` / `release` 在硬件上是什么？）

很多教材把 `std::memory_order_acquire / release` 讲成玄学，其实在硬件微架构上它非常朴素：
- 现代 CPU 为了隐藏写缓存延迟，核心与 L1 之间有一个 **Store Buffer（写缓冲）**，并且允许乱序执行与读提前；
- **`release` 写**（对应 ARM64 的 `STLR` 指令）：告诉核心“在我之前的所有普通读写必须先对其他核心可见，才能把这次原子写提交出去”；
- **`acquire` 读**（对应 ARM64 的 `LDAR` 指令）：告诉核心“必须等这次原子读完成后，后面的普通读写才能执行”。

在大多数控制路径（如 `ThreadPool` 任务队列）里，`std::mutex` + `std::condition_variable` 已经自动替你隐含了完整的 `acquire/release` 同步语义；但在理解了这层物理机制后，后面写无锁标志位、GPU `__threadfence()` 和并发状态机时，你就能一眼分清什么是“编译器重排”、什么是“CPU 乱序可见性”。

---

## 二、C++ 设计模式与工程化：RAII 线程池

对照你在 `chip8-emu` 里用 `unique_ptr` 管理 SDL 资源，在多线程编程里，线程本身就是最危险的系统资源——**忘记 `join()` 会导致进程直接 `std::terminate` 崩溃，或者在线程池析构时后台线程还在访问已销毁的成员变量**。

因此一个工程级 `ThreadPool`（见 [include/accel/core/thread_pool.hpp](../../实战工程/include/accel/core/thread_pool.hpp)）必须遵守三条铁律：

1. **禁止拷贝与移动**（`ThreadPool` 的工作线程持有 `this` 指针，一旦地址搬家就会悬空！）。
2. **条件变量防虚假唤醒（Spurious Wakeup）**：永远用带谓词的 `cv_.wait(lock, [this] { return stop_ || !queue_.empty(); });`，绝不要用 `if` 代替 `while`/谓词。
3. **RAII 优雅关闭与异常透传**：
   - `submit(F &&fn)` 利用 `std::packaged_task` 包装任务并返回 `std::future<R>`——这样工作线程里抛出的异常不会悄悄杀死后台线程，而是被自动捕获并封存进 `future`，等主线程调用 `.get()` 时原样重抛！
   - 析构函数 `~ThreadPool()` 必须在锁内设 `stop_ = true`，释放锁后 `cv_.notify_all()`，随后对所有 `workers_` 执行 `join()`，确保队列中已提交任务干净排空再退出。

---

## 三、Roofline 定量性能建模（硬件评估的第一把尺子）

既然你的终极目标是在设计硬件前用 C++ 评估性能，**Roofline 模型**就是最核心的数学工具：

$$\text{Arithmetic Intensity (AI)} = \frac{\text{总浮点运算数 (FLOPs)}}{\text{跨指定存储层搬运的字节数 (Bytes)}}$$

$$\text{Perf}_{\text{upper}}(AI) = \min\Big(\text{Peak Compute (GFLOP/s)},\; AI \times \text{Bandwidth (GB/s)}\Big)$$

两条线的交点叫做 **Ridge Point（拐点）**：$\text{AI}_{\text{ridge}} = \frac{\text{Peak Compute}}{\text{Bandwidth}}$。
- 对于矩阵乘 $C[N, N] = A[N, N] \times B[N, N]$，假设完全装进 Cache，搬运 $3 N^2 \times 4$ 字节做 $2 N^3$ 次运算，当 $N=512$ 时 $AI \approx 85$ FLOP/Byte —— 远高于拐点，属于 **Compute-Bound（算力受限）**；
- 对于大模型推理 Decode 阶段（Batch=1 的矩阵向量乘 GEMV $y = W x$，以及 RMSNorm / Softmax），每个权重 `float` 读进来看一眼只做 2 次乘加就扔掉了：$AI = \frac{2KN}{4KN} = 0.5$ FLOP/Byte —— 死死卡在屋顶线左边的斜坡上，属于 **Memory-Bound（带宽受限）**！

**这就是为什么大模型推理必须做 INT8/INT4 量化和算子融合**：算子本身根本不缺算力，减半权重字节数直接让带宽斜坡上的性能翻倍！

---

## 四、本章工程实战（M02）

打开以下文件完成里程碑 02：
- 接口声明：[include/accel/core/thread_pool.hpp](../../实战工程/include/accel/core/thread_pool.hpp)
- 实现文件：[src/core/thread_pool.cpp](../../实战工程/src/core/thread_pool.cpp)
- 测试与基准：[tests/test_m02_concurrency.cpp](../../实战工程/tests/test_m02_concurrency.cpp) · [benchmarks/bench_roofline.cpp](../../实战工程/benchmarks/bench_roofline.cpp)

### 动手步骤

1. 实现 `ThreadPool`（构造、析构、`enqueue`、`worker_loop`）。注意 `worker_loop` 在从 `queue_` 取出任务后，**一定要先释放 `unique_lock` 再执行 `task()`**，否则多个工作线程会退化成串行抢锁！
2. 实现 `parallel_sum_experiment`：
   - `avoid_false_sharing == false` 时，用连续 `std::vector<double>` 让所有线程反复高频写入相邻槽位（注意配合局部 `volatile double *` 防止编译器把循环写优化掉，用于真实观测硬件缓存行冲突）；
   - `avoid_false_sharing == true` 时，全过程在栈局部 `double acc` 上累加，最后写入用 `alignas(kDefaultCacheLineBytes)` 隔开的独立槽位。
3. 实现 `gemm_parallel`（按行切分 `M` 交给线程池并行调用 `gemm_packed_4x4`）、`RooflineModel` 以及 `measure_memory_bandwidth_gbps`。
4. **必须跑通 ThreadSanitizer（TSan）检查**，确保 0 数据竞争：
   ```sh
   cmake --build 实战工程/build/debug -j4
   ctest --test-dir 实战工程/build/debug -L m02 --output-on-failure

   cmake -S 实战工程 -B 实战工程/build/tsan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DACCEL_ENABLE_TSAN=ON
   cmake --build 实战工程/build/tsan -j4
   ctest --test-dir 实战工程/build/tsan -L m02 --output-on-failure
   ```
5. Release 模式下运行实验，记录你本机的物理参数：
   ```sh
   cmake --build 实战工程/build/release -j4
   ./实战工程/build/release/bench_gemm
   ./实战工程/build/release/bench_roofline
   ```
   对比 `False Sharing` 实验的加速比，并把你测出来的 **本机 DRAM 带宽 (GB/s)** 和 **并行 GEMM 峰值 (GFLOP/s)** 记下来——后面我们做计算图融合与硬件仿真时要反复对照这个数字。
