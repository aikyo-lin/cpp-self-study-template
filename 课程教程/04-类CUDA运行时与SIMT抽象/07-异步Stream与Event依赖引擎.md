# 专题 07 · 异步 Stream、Event 依赖引擎与生命周期保活

上一章我们解决了“单个 Kernel 内部怎么跑”，现在把视野往上抬一层：在真实深度学习加速器和 GPU 上，CPU 主机（Host）和加速器（Device）是两个**各自独立运转的异步世界**。

如果你每发起一次 H2D 数据拷贝或 Kernel 计算，主机就傻傻站在原地等它算完（同步阻塞），你会立刻浪费掉两项巨大红利：
1. **CPU 准备下一批任务 / 调度开销**无法与设备算力重叠；
2. **DMA 引擎拷贝下一块权重（Stream 0）** 无法与 **计算单元算当前块（Stream 1）** 同时并行（Double-Buffered Ping-Pong Pipeline）。

但异步一旦引入，C++ 工程里最致命的三类 Bug 立刻现形：**主机局部变量提前析构导致设备读到悬空内存、跨流依赖乱序读写脏数据、后台任务抛异常却静默消失**。这一章我们亲手实现一套迷你的 CUDA Runtime（`DeviceBuffer`、`Stream`、`Event`），用 **Producer-Consumer + Event DAG + 异步生命周期保活 + Future 异常通道** 彻底驯服异步并发。

---

## 一、底层与并发设计：异步流（Stream）和事件（Event）到底怎么工作？

### 1. Stream 的 FIFO 语义与多线程执行

在 CUDA 和类 CUDA 硬件架构里，**同一个 Stream 内的操作严格按提交顺序（FIFO）依次执行**；**不同 Stream 之间的操作彼此并发，没有任何隐含顺序保证**。

在我们的 C++ 运行时（[include/accel/runtime/stream_runtime.hpp](../../实战工程/include/accel/runtime/stream_runtime.hpp)）中：
- 每个 `Stream` 对象持有一个**专属后台工作线程 `worker_`** 和一个由 `mutex + condition_variable` 保护的 **FIFO 任务队列 `queue_`**；
- 主机线程调用 `submit_h2d`、`submit_kernel`、`submit_d2h` 时，只是把命令打包进队列就**在微秒内立刻返回**（异步非阻塞发射！），并返回一个 `std::future<void>` 让调用者按需等待结果或异常；
- 后台工作线程还可以结合 `TraceRecorder` 自动把每次 `H2D`、`Kernel`、`D2H` 耗时写进 Perfetto JSON 时间线，让你用肉眼验证两个 Stream 有没有真正重叠。

### 2. 跨流同步的灵魂：`Event`（无需拖死 CPU 的非阻塞依赖）

假设 `Stream_Copy` 负责把下一层权重从 Host 拷到 `DeviceBuffer`，`Stream_Compute` 负责执行矩阵乘。主机怎么在不阻塞自己的前提下，确保 `Stream_Compute` 一定要等到这次拷贝完成才启动？

答案是 **`Event`**：

![Mini-CUDA 异步 Stream、Event 跨流依赖与生命周期保活](../assets/fig07_async_stream_event.png)

看清楚这里的设计精妙之处：`stream_compute.wait_event(ev)` **并没有让主机 CPU 线程阻塞等待**！主机只是往 `stream_compute` 的任务队列里塞入了一个轻量级的 `wait_event` 命令就立即继续往下跑了；真正等到将来轮到这个命令时，**只有 `stream_compute` 自己的工作线程**会在 `ev.state_->cv` 上小睡片刻，直到 `stream_copy` 把 `ev.state_->signaled` 翻为 `true` 并唤醒它！

还要注意一个极隐蔽的并发状态 Bug：如果同一个 `Event` 被反复调用 `record_event(ev)`，必须在 `record_event` **入队的那一刻**（而不是等后台线程真正跑到那一刻！）在锁内先把 `ev.state_->signaled` 复位为 `false`！否则紧接着入队的 `wait_event(ev)` 可能误看到上次遗留的 `true` 而提前偷跑！

---

## 二、异步场景下最致命的 C++ 陷阱：生命周期悬空

想象这段看似正常的 C++ 代码：

```cpp
DeviceBuffer d_buf(1024);
{
    std::vector<std::byte> host_vec(1024, std::byte{7});
    stream.submit_h2d_raw(d_buf, std::span<const std::byte>(host_vec)); // 危险！
} // <--- host_vec 在这里就已经被销毁释放了！！
stream.synchronize(); // 后台线程此时才刚要 memcpy(d_buf, host_vec.data()) -> UAF 崩溃！
```

`std::span` 只是裸指针加长度，它不能阻止宿主 `vector` 离开花括号被销毁！在普通单线程程序里，`span` 借用在调用返回时结束，安全得很；但到了异步 Runtime，**“函数返回”和“真正执行”之间隔着整条任务队列的时间差**。

解决办法就是强制执行 **异步资源保活契约**：
- 我们的 `Stream::submit_h2d` 接收 **`std::shared_ptr<const std::vector<std::byte>>`**，并在入队 Lambda 中**按值捕获**这份 `shared_ptr`（`[dst_ptr, src = std::move(src)]`）；
- 即使调用者离开局部作用域把自己的 `host_src` 变量扔掉，队列里的闭包依然握着最后一份引用计数，确保底层内存在 `memcpy` 彻底结束之前绝对活着；任务执行完闭包析构时自动释放。
- 同理，设备端 `DeviceBuffer` 也要作为 RAII 资源由调用者保证活到 `Stream::synchronize()` 之后（或同样通过 `shared_ptr<DeviceBuffer>` 托管）。

### 异常不能死在后台线程里

如果后台工作线程运行 `task.fn()` 时抛出了 `std::runtime_error("simulated device OOM")`，不捕获的话整个进程会直接 `std::terminate()` 死给你看！因此 `worker_loop` 必须用 `try { ... task.done->set_value(); } catch (...) { task.done->set_exception(std::current_exception()); }` 把异常安全地转运到 `std::future<void>` 上，等上层读取 `.get()` 时原样抛出。

---

## 三、本章工程实战（M07）

打开以下文件完成里程碑 07：
- 接口声明：[include/accel/runtime/stream_runtime.hpp](../../实战工程/include/accel/runtime/stream_runtime.hpp)
- 实现文件：[src/runtime/stream_runtime.cpp](../../实战工程/src/runtime/stream_runtime.cpp)
- 测试文件：[tests/test_m07_runtime.cpp](../../实战工程/tests/test_m07_runtime.cpp)

### 动手步骤与验证

1. 实现 `DeviceBuffer`（64B 对齐分配/释放、禁止拷贝、正确实现移动语义防止 double-free）。
2. 实现 `Event`（注意 `State` 用 `shared_ptr` 持有，即使 `Event` 对象和 `Stream` 生命周期交错也不会让等待中的线程访问野指针）。
3. 实现 `Stream`（后台工作线程 `worker_loop`、FIFO 队列、`submit_h2d`、`submit_d2h`、`submit_kernel`、`record_event`、`wait_event`、`synchronize`、异常转运与析构排空）。
4. 跑通 **ASan/UBSan + ThreadSanitizer** 双重严格校验：
   ```sh
   cmake --build 实战工程/build/asan -j4
   ctest --test-dir 实战工程/build/asan -L m07 --output-on-failure

   cmake --build 实战工程/build/tsan -j4
   ctest --test-dir 实战工程/build/tsan -L m07 --output-on-failure
   ```
5. 实验验证：试着写一个小测试，用两个 `Stream` 分别连接 `TraceRecorder`，让 `stream_copy` 模拟拷贝 `1000 us` 的同时 `stream_compute` 模拟算另一个块 `1000 us`，导出 `tracer.write_json_file("stream_overlap.json")`，拖进 `https://ui.perfetto.dev` 亲眼看看两个线程的异步流水线是否真的并行重叠！
6. 延伸选读：[读本 03 · Streams 与 Events：异步为何需要清楚的依赖关系](../../读本/工程巡礼_03_CUDA如何把硬件变成编程平台.pdf)。
