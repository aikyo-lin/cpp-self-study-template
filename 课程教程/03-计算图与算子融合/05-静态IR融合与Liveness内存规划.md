# 专题 05 · 静态计算图 IR、算子融合与 Liveness 内存复用

你在专题 02 里算过 Roofline 拐点：矩阵乘可以达到几十 FLOP/Byte，但像 `Scale -> Bias -> SiLU -> ReLU` 这样的逐元素算子链，或者大模型里的 `Residual Add -> RMSNorm`，算术强度往往只有 **0.25–1 FLOP/Byte**，完全被卡死在 DRAM 带宽斜坡上。

更糟的是，如果用我们在 PyTorch 里最熟悉的动态图模式（每一步立刻执行并 `malloc` 一份输出张量），不仅会反复触发内存分配，还会把每一个中间结果写回主存、下一个算子再从主存读出来。**算子本身 90% 的时间不是在算数，而是在无意义地搬运垃圾数据。**

这一章我们自己造一个轻量级的 **静态计算图中间表示（Graph IR）**，一口气解决三个工业编译器（MLIR / XLA / TVM / TensorRT）最核心的问题：
1. 用 **Index-based Arena DAG + `std::variant`** 彻底淘汰脆弱的 `shared_ptr` 图节点；
2. 编写 **Elementwise Fusion Pass（算子融合遍）**，把多趟内存读写压成寄存器内一次穿行；
3. 编写 **Liveness Analysis + 静态缓冲区复用规划器（Static Memory Planner）**，并把自动求导（Autograd）与有限差分 `gradcheck` 集成进图里，保证融合前后的前向与反向数值严格等价。

---

## 一、C++ 架构模式：为什么真实编译器不用 `shared_ptr<Node>` 建图？

很多入门级教程教你写计算图时，喜欢定义 `struct Node { vector<shared_ptr<Node>> inputs; }`。一旦图规模变大、或者你想写图优化 Pass（遍历、删除、替换、融合子图），这种“指针织网”结构会暴露出三重缺陷：
1. **缓存局部性极差**：每个节点独立 `make_shared`，散布在堆的各个角落，遍历图就是一连串指针追逐（Pointer Chasing）；
2. **所有权与生命周期隐患**：双向引用一不小心就会产生引用环泄漏，删节点需要小心翼翼处理析构顺序；
3. **Mode/Pass 扩展困难**：如果用继承体系（`AddNode : Node`、`MatMulNode : Node`），每次写新优化 Pass 都要去基类加虚函数或强转 `dynamic_cast`。

工业级 IR（如 LLVM / MLIR / GGML `cgraph`）采用的设计模式完全不同：**Index-based Arena Graph + `std::variant` 封闭代数类型（Algebraic Data Type）**！

| NodeId | 算子节点 | 语义与拓扑引用（`parent < id` 天然无环） |
| :--- | :--- | :--- |
| `[0]` | `OpInput` | `{"A", shape=[2,3]}` |
| `[1]` | `OpInput` | `{"B", shape=[3,2]}` |
| `[2]` | `OpMatMul` | `{lhs=0, rhs=1}` |
| `[3]` | `OpUnary` | `{src=2, Scale, 2.0}` |
| `[4]` | `OpUnary` | `{src=3, Bias, -1.0}` |
| `[5]` | `OpUnary` | `{src=4, Relu}` |
| `[6]` | `OpSum` | `{src=5}` |

![Index-Arena 计算图算子融合与 Liveness 静态内存规划](../assets/fig05_ir_fusion_liveness.png)

看看这种设计（见 [include/accel/ir/graph_ir.hpp](../../实战工程/include/accel/ir/graph_ir.hpp)）有多优雅：
- **零内存泄漏、天然无环**：`NodeId` 只是 `nodes_` 数组的下标，新建节点只能引用已有下标（`parent < id`），图天然满足拓扑序且不可能成环；
- **封闭式模式匹配**：`OpPayload` 是一个 `std::variant<OpInput, OpAddNode, ...>`，编译优化 Pass 只需用 `std::visit(overloaded{...}, node.payload)` 处理。如果你以后新增了一种算子类型却忘了在 `forward` / `backward` 里处理它，**编译器会直接报错拒绝编译**，比运行时 `dynamic_cast` 返回空指针安全一百倍。

---

## 二、核心编译优化 1：算子融合（Operator Fusion）

假设有一条 3 步逐元素链：`y = relu(scale(x, 2.0) + (-1.0))`，元素数量为 $N$（占 $B = 4N$ 字节）：

- **未融合（Unfused）执行**：
  - `Scale` 读 `x`（$B$），写 `t1`（$B$）
  - `Bias` 读 `t1`（$B$），写 `t2`（$B$）
  - `Relu` 读 `t2`（$B$），写 `y`（$B$）
  - 总外部访存流量：**$6 B = 24 N$ 字节**，而且需要 3 份中间缓冲、发起 3 次核函数启动！
- **融合（Fused）执行**：
  - 编译器发现 `t1` 和 `t2` 的 **消费者引用计数 `use_count == 1`**（没有任何分支还用到这两个中间张量），于是把三步坍缩成一个 `OpFusedChain{src=x, steps=[Scale(2), Bias(-1), Relu]}`，把中间节点标为 `dead = true`；
  - 执行时对每个元素 `x[i]` 读进寄存器，一口气做完三步算术，最后直接写回 `y[i]`！
  - 总外部访存流量：**$2 B = 8 N$ 字节**（带宽节省 **3 倍**，算子链越长省得越狠）！

### 融合的合法性边界（什么时候**不能**随便融？）

1. **多消费者分支（`use_count > 1`）**：如果中间节点 `t1` 同时被后续两条路径引用，强行删掉 `t1` 会导致另一条路径没输入（或被迫重复计算）；
2. **数学与浮点语义边界**：融合后的 `OpFusedChain` 必须**严格按原始顺序**依次施加每个 `ElemStep`——不能擅自把 `Scale` 和 `Bias` 交换顺序，也不能不声明精度契约就强行重排浮点结合律；
3. **反向传播必须同步支持融合节点**：不能融合完图优化就让自动求导失效！对于复合函数 $y = f_k(\dots f_1(x))$，链式法则要求从里到外按顺序累乘局部导数：$\frac{dy}{dx} = f_1'(x) \cdot f_2'(f_1(x)) \cdots$。

---

## 三、核心编译优化 2：Liveness Analysis 与静态内存规划

在动态图里，即使只有 10 个中间张量，如果全部各自申请缓冲区，峰值内存占用是所有张量大小之和 `naive_total_bytes`。但在静态图里，每个张量都有明确的生命周期区间 **`[def_step, last_use_step]`**（对照本节插图下半部分）：

| 拓扑步 | 节点 | 生命周期区间 | Arena 物理偏移 | 复用原理 |
| :--- | :--- | :--- | :--- | :--- |
| `step 0` | `T0` | `[0, 1]` | `0 KB` | 首次分配 |
| `step 1` | `T1` | `[1, 2]` | `4 KB` | `step 1` 同时读 `T0` 并写 `T1`，不可重叠 |
| `step 2` | `T2` | `[2, 3]` | **`0 KB`** | `T0` 在 `step 1` 后死亡，`T2` 零成本复用 `0 KB` 槽位 |
| `step 3` | `Out` | `[3+]` | **`4 KB`** | 复用 `T1` 腾出的 `4 KB` 槽位 |

上面这个算法叫 **活跃期分析（Liveness Analysis）+ 贪心区间装箱（Greedy First-Fit Interval Packing）**：
- 只要两个张量的活跃区间 `[def_step, last_use_step]` **严格不相交**（`a.last_use < b.def || b.last_use < a.def`），它们就绝对不会同时存在于计算过程中，完全可以映射到同一块 Arena 物理地址偏移上！
- 这正是 TFLite Micro、TensorRT 以及现代大模型推理框架能在有限 SRAM / 显存里塞下巨大模型的秘密。

---

## 四、本章工程实战（M05）

打开以下文件完成里程碑 05：
- 图 IR 与优化接口：[include/accel/ir/graph_ir.hpp](../../实战工程/include/accel/ir/graph_ir.hpp)
- 实现文件：[src/ir/graph_ir.cpp](../../实战工程/src/ir/graph_ir.cpp)
- 测试与基准：[tests/test_m05_graph_ir.cpp](../../实战工程/tests/test_m05_graph_ir.cpp) · [benchmarks/bench_fusion.cpp](../../实战工程/benchmarks/bench_fusion.cpp)

### 动手步骤与验证

1. 实现 `Graph` 节点构造（校验下标合法与矩阵乘形状兼容性）、`forward` 与 `backward`（特别注意 `OpMatMulNode` 反向时 `dA = G * B^T`、`dB = A^T * G`，并用 `+=` 累加梯度以兼容共享输入节点 `x * x + x`！）。
2. 实现 `run_elementwise_fusion`：统计每个节点的被引用次数 `use_count`，反向合并 `use_count == 1` 的连续 `OpUnaryNode` 链，重写为 `OpFusedChain` 并计算融合前后的 `dram_bytes`。
3. 实现 `plan_static_memory`：计算所有可达非输入节点的 `[def_step, last_use_step]`，注意 **如果 node B 在 step `s` 读取 node A，即使 step `s` 是 A 的 `last_use_step`，在 step `s` 计算 B 时 A 依然在被读取，因此必须用 `last_use_step < def_step` 判定不重叠，不能把 A 和 B 叠在同一偏移上**。
4. 运行全套验证（含 **全元素有限差分 `gradcheck`** + 融合前后前/反向一致性对比 + ASan）：
   ```sh
   cmake --build 实战工程/build/debug -j4
   ctest --test-dir 实战工程/build/debug -L m05 --output-on-failure

   cmake --build 实战工程/build/asan -j4
   ctest --test-dir 实战工程/build/asan -L m05 --output-on-failure
   ```
5. 在 Release 下运行融合带宽对照实验：
   ```sh
   cmake --build 实战工程/build/release -j4
   ./实战工程/build/release/bench_fusion
   ```
   观察一条 5 算子链（约 4 MB 张量）融合前后的实测延迟与 Static Arena 峰值内存对比。
6. 延伸选读：[读本 05 · 编译器如何连接模型与设备](../../读本/工程巡礼_05_编译器如何连接模型与设备.pdf) 与 [读本 02 · Autograd](../../读本/工程巡礼_02_PyTorch如何组织深度学习计算.pdf)。
