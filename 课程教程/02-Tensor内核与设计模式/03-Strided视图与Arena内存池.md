# 专题 03 · Strided Tensor 视图、Arena 内存池与强类型设计

在你写过的 `chip8-emu` 里，内存是一块编译期固定尺寸的 `std::array<uint8_t, 4096>`，所有指令都在这 4 KB 里打转。但在深度学习系统与推理运行时里，张量（Tensor）既要支持任意维度、零拷贝转置、切片与广播，又绝不能每次算子调用就去 `new / malloc` 一大块内存。

这一章我们从底层存储与现代 C++ 设计模式两条线切入：
1. **底层视图数学**：把“物理存储（`Storage`）”与“逻辑坐标映射（`Shape + Strides + Offset`）”彻底剥离，理解为什么转置、切片和广播可以是 $O(1)$ 零拷贝操作；
2. **内存工程**：手写一个 64/128 字节对齐的 **Bump / Arena 分配器** 与 RAII 回滚守卫，解决热路径上的堆碎片与分配延迟；
3. **C++ 设计模式**：通过 **Handle-Body（句柄-实体分离）**、**Strong Types（强类型防呆）** 和 **显式深浅拷贝语义**，让你的代码从“能跑”升级到“接口很难被误用”。

---

## 一、底层原理：为什么 `transpose` 和 `broadcast` 不需要搬动一个字节？

真实框架（PyTorch ATen / NumPy / GGML）里的 `Tensor` 对象本身极小，它不直接包含浮点数组，而是一个指向底层 `Storage` 的轻量句柄（Handle）：

![零拷贝 Strided 视图共享存储与 Arena 内存池](../assets/fig03_strided_tensor_arena.png)

任意多维坐标 $(i_0, i_1, \dots, i_{R-1})$ 对应的物理一维元素偏移，完全由一条通用公式决定：

$$\text{linear\_offset}(i_0, \dots, i_{R-1}) = \text{offset} + \sum_{d=0}^{R-1} i_d \cdot \text{stride}_d$$

这条简单的线性映射瞬间解锁了三种零拷贝视图变换：
1. **转置（`transpose(d0, d1)`）**：只交换 `shape_[d0]` 与 `shape_[d1]`、交换 `strides_[d0]` 与 `strides_[d1]`，时间复杂度 $O(1)$。
2. **切片（`slice(axis, start, end)`）**：把 `shape_[axis]` 改成 `end - start`，把 `offset_` 加上 `start * strides_[axis]`，不动任何元素。
3. **广播（`broadcast_to(target_shape)`）**：当某一维原长度为 `1` 而目标长度为 $N$ 时，只需把该维的步长设成 **`stride = 0`**！无论访问这一维的第 0 个还是第 99 个元素，`i_d * 0 == 0`，所有逻辑行自动共享同一份物理行，**内存开销为零**。

### 连续性（Contiguity）的精确判定与陷阱

共享视图带来的最大陷阱是：当你把一个转置后的非连续 Tensor 直接强制当成连续一维数组传给 `gemm` 或 `memcpy` 时，读出来的元素顺序是错的！

怎样精确判断一个张量是否“C-Contiguous（行主序连续）”？从最后一维往前推演预期步长 `expected = 1`：
- 若某维长度为 `0`（空张量）或标量（rank 0），它天然连续；
- 对每一维 `d` 从右往左：如果 `shape[d] > 1` 且 `strides[d] != expected`，则非连续！（注意 `shape[d] == 1` 时该维步长是多少都不影响唯一坐标 `0`，这也是真实 PyTorch 判定的精妙细节）；随后令 `expected *= shape[d]`。
- `reshape()` 只能在连续张量上零拷贝完成；非连续张量必须先显式调用 `.contiguous()`（即 `.clone()` 重排成紧凑内存）才能做一维化处理。

---

## 二、内存工程：为什么热路径上要禁止裸 `malloc/new`？

在大模型单次 Token 解码中，每一层 Transformer 会产生十几个中间激活张量（Norm 输出、Q/K/V、Attention Score、SwiGLU Gate/Up 等）。如果在推理循环里每次都 `std::vector<float>` 动态 `new` 再 `delete`：
1. 系统分配器需要加锁、查空闲链表、甚至触发 `mmap/munmap` 系统调用，单次分配就会抖动微秒级延迟；
2. 不同大小张量反复申请释放会导致内存碎片，甚至在嵌入式/显存受限场景下明明总占用没超标却分配失败；
3. SIMD（NEON/AVX）与 GPU/DMA 引擎通常要求首地址按 **64 字节或 128 字节对齐**，普通 `new` 只保证 `16` 字节对齐。

### Arena（Bump）分配器 + RAII 回滚守卫

解决之道是启动时一次性向操作系统申请一大块对齐好的连续内存（`::operator new(capacity, std::align_val_t{base_alignment})` —— 注意用 C++17 标准对齐 `operator new`，这比 C11 的 `std::aligned_alloc` 更具可移植性，Windows MSVC 也能原生编译通过！）。如本节插图下半部分所示，Arena 用一根单调递增的偏移指针 `offset_` 从前向后线性切割：

每次 `allocate(bytes, alignment)` 只需用位运算向上对齐 `offset_` 并做一次整数加法，耗时 **O(1) 几纳秒**！配合 `ScopedArenaScope`（RAII 模式）：

```cpp
{
    ScopedArenaScope scope(arena); // 记录当前 checkpoint
    auto tmp1 = Tensor::empty_in_arena(arena, {1, 2048});
    auto tmp2 = Tensor::empty_in_arena(arena, {1, 2048});
    ...
} // 离开作用域自动 rewind(checkpoint)，零次系统 free！
```

特别注意生命周期契约：`Storage::from_arena` 借用的是 Arena 里的指针，因此 `ArenaAllocator` 必须比使用它的临时 `Tensor` 活得更久（和你在 `chip8-emu` 里用 `std::span` 借用 `Machine::framebuffer()` 是一样的所有权边界意识）。

---

## 三、C++ 设计模式：防呆强类型与 Handle-Body

对照 [include/accel/core/types.hpp](../../实战工程/include/accel/core/types.hpp) 和 [include/accel/tensor/tensor.hpp](../../实战工程/include/accel/tensor/tensor.hpp)，这里沉淀了两个极其常用的 C++ 系统工程模式：

1. **Strong Types（强类型包装）**：原始教程里经常出现 `matmul(a, b, m, k, n, tile)` 六个参数全都是 `std::size_t`，调用者把 `m` 和 `n` 写反编译器毫无察觉。用 `struct Rows { std::size_t value; };`、`struct Cols { std::size_t value; };` 把语义编码进类型系统，在编译期直接消灭参数传反的低级 bug。
2. **Handle-Body（句柄-实体模式）**：`Tensor` 是轻量的值语义句柄，默认拷贝只复制 `std::shared_ptr<Storage>` 和元数据（共享底层存储，满足转置/切片视图需求）；需要彻底隔离写入时显式提供 `.clone()` 深拷贝。千万不要把“默认赋值就隐式深拷贝”和“视图共享存储”混成一团浆糊。

---

## 四、本章工程实战（M03）

打开以下文件完成里程碑 03：
- 分配器接口与实现：[include/accel/tensor/arena.hpp](../../实战工程/include/accel/tensor/arena.hpp) · [src/tensor/arena.cpp](../../实战工程/src/tensor/arena.cpp)
- Tensor 接口与实现：[include/accel/tensor/tensor.hpp](../../实战工程/include/accel/tensor/tensor.hpp) · [src/tensor/tensor.cpp](../../实战工程/src/tensor/tensor.cpp)
- 测试文件：[tests/test_m03_tensor.cpp](../../实战工程/tests/test_m03_tensor.cpp)

### 动手要点与验证

1. 实现 `ArenaAllocator` 时务必正确处理 **移动语义**（移动后把源对象的 `buffer_` 置为 `nullptr` 避免双重释放）以及 `align_up` 整数溢出防护。
2. 实现 `compute_numel` 时，记住先检查形状中是否含 `0`——`{SIZE_MAX, 2, 0}` 的元素数是 `0`，不能还没判零就先乘 `SIZE_MAX * 2` 错报溢出。
3. 在 `Tensor::to_f32_vector()` 和 `Tensor::clone()` 中实现通用的 **N 维坐标里程表遍历（Coordinate Odometer）**，这样无论张量经过多少次 `transpose`、`slice` 和 `broadcast_to` 叠加，都能按逻辑行主序正确物化。
4. 编译并同时运行 Debug 和 ASan/UBSan 测试（重点验证对齐内存释放与共享存储无悬空/无越界）：
   ```sh
   cmake --build 实战工程/build/debug -j4
   ctest --test-dir 实战工程/build/debug -L m03 --output-on-failure

   cmake --build 实战工程/build/asan -j4
   ctest --test-dir 实战工程/build/asan -L m03 --output-on-failure
   ```
5. 延伸选读：[读本 02 · PyTorch如何组织深度学习计算](../../读本/工程巡礼_02_PyTorch如何组织深度学习计算.pdf)（第 1 篇 Tensor View）与 [读本 01 · LLVM SmallVector & PyTorch Tensor](../../读本/工程巡礼_01_C++怎样支撑庞大系统.pdf)。
