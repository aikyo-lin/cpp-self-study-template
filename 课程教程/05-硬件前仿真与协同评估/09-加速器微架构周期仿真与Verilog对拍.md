# 专题 09 · 加速器微架构周期仿真、Perfetto 波形分析与 Verilog 对拍

现在你已经拥有：
- 用 C++ 精确建模和评估定点/低比特量化误差的能力（专题 08）；
- 用 C++ 抽象计算图、融算子和异步流的能力（专题 05–07）。

这一章我们将完成你最核心的硬件前仿真工具：**Cycle-Approximate AI 加速器微架构仿真器（`HwSimulator`）**，并在最后加上一道 **SystemVerilog (`iverilog`) 软硬联合差分对拍**。

为什么在写大段 RTL 之前必须先用 C++ 写一个微架构仿真器？因为当你要做一个 16×16 或 32×32 的脉动阵列（Systolic Array）或矢量 MAC 加速器时，最容易导致芯片流片后“跑不出标称算力”的根源不是乘法器电路慢，而是 **片上 SRAM 容量、Tile 切分粒度、DRAM 突发带宽、双缓冲 Ping-Pong 调度** 这四者没有匹配好——结果几百个 PE 算力单元 80% 的时间都在干等 DMA 把数据搬进来。用 C++ 跑一次 **Design Space Exploration（设计空间探索，DSE）** 只需 10 毫秒，而改一次 RTL 综合跑一次要几个小时。

---

## 一、底层微架构真相：PE 阵列、片上 SRAM 与 DMA 双缓冲

一个典型的边缘/端侧 AI 矩阵计算加速器通常由四大物理部件组成：

![AI 加速器微架构抽象与单/双缓冲 Perfetto 时序波形对比](../assets/fig09_hw_sim_dse.png)

### 1. 为什么“片上 SRAM 翻倍”有时比“PE 算力翻倍”提速更大？

假设外部 DRAM 带宽固定为 $16\text{ B/cycle}$，你要算 $256 \times 512 \times 256$ 的 INT8 矩阵乘：
- 如果片上 SRAM 很小（比如 `16 KB`），单个 Tile $(T_m, T_k, T_n)$ 就被迫切得很碎。Tile 越小，同一份 $A$ 和 $B$ 数据被切出来重用的次数越少，同样的元素被迫从 DRAM 反复搬运很多遍！此时就算你把 PE 阵列从 `16x16` 加倍到 `32x32`（面积和功耗翻 4 倍！），PE 利用率（MAC Utilization）反而掉到 10% 以下——**算力全在空转等数据**；
- 相反，如果适当扩大 SRAM 让 Tile 变大、计算强度提高，同时开启 **Double Buffering（双缓冲）**：把 SRAM 物理切成 Bank 0 和 Bank 1 两份。当 PE 正在用 Bank 0 做计算时，DMA 引擎在后台同时把下一个 Tile 提前搬进 Bank 1（**用 2 倍片上缓存换取 DMA 延迟完全隐藏在计算周期下面**）。

但注意一个真实的硬件权衡（我们的 `HwSimulator` 已经如实建模了它）：开启双缓冲时，每半边 Bank 能装下的最大 Tile 体积会减半！当 SRAM 极其充裕时，双缓冲带来近 **2 倍**加速；当 SRAM 极小时，双缓冲缩小 Tile 带来的额外 DRAM 重取可能会抵消一部分并行收益——**量化算出这个拐点，正是硬件前期 C++ 仿真的意义所在。**

---

## 二、C++ 设计模式：Observer 观察者模式与 Perfetto 时序波形

仿真的核心价值不仅在于吐出几个汇总数字，更在于**像逻辑分析仪一样看见每一个周期硬件内部到底有没有气泡（Bubble）**。

如果把日志打印或 JSON 拼装直接硬编码塞进 `HwSimulator::simulate_gemm()` 的调度循环里，模拟器源码很快就会沦为一团混杂调度逻辑和文件 I/O 的浆糊。这里我们采用经典的 **Observer（观察者）模式**（见 [include/accel/sim/hw_simulator.hpp](../../实战工程/include/accel/sim/hw_simulator.hpp)）：

- **被观察者（Subject）**：`HwSimulator` 只在每次调度 `DMA_A`、`DMA_B`、`PE_ARRAY`、`DMA_C` 时发射一条轻量事件 `SimCycleEvent{unit, label, start_cycle, end_cycle, bytes}`；如果没挂任何观察者，仿真高速纯跑；
- **观察者（Observer）**：`PerfettoSimObserver` 继承抽象接口 `ISimObserver`，把周期事件映射成 Chrome Tracing / Perfetto JSON 格式的时间片。把输出的 `sim_trace_16x16.json` 直接拖进浏览器 `https://ui.perfetto.dev`，你就能亲眼看到四条泳道（`DMA_A`、`DMA_B`、`PE_ARRAY`、`DMA_C`）的重叠、停顿和排空全过程！

---

## 三、从 C++ 仿真到 SystemVerilog RTL 对拍

在验证完架构调度与量化位宽之后，下一步就是向真实硬件模块（RTL）交接。我们完全不需要上来就写复杂串口或烧板卡，而是用行业标准做法——**Differential Co-Verification（差分联合验证）**：

1. **硬件行为设计**：打开 [hw_verilog/pe_mac_array.sv](../../实战工程/hw_verilog/pe_mac_array.sv)，这是一个带标准 AXI-Stream 风格 **`valid / ready` 握手机制** 的 4 通道 INT8 乘加 PE（`pe_mac_dot4`）：
   - 四个 `signed [7:0]` 并行相乘后汇入 `signed [31:0] acc_out`；
   - 通过 `assign in_ready = (!out_valid) || out_ready;` 处理下游反压（Backpressure）——只有下游消费完结果或当前寄存器空闲时才接收下一拍新数据。
2. **激励驱动与反压测试**：C++ 生成包含极端边界（`127*127`、`(-128)*(-128)`、`(-128)*127`）及 200 组随机补码的十六进制向量文件 `dot4_vectors.hex`；[hw_verilog/tb_pe_mac.sv](../../实战工程/hw_verilog/tb_pe_mac.sv) 每隔 3 拍故意拉低 `out_ready = 0` 制造下游拥堵反压，检查 Verilog 硬件模块在时钟沿上输出的结果是否与 C++ 整数模型 **Bit-Exact 一字不差**。

---

## 四、本章工程实战（M09）

打开以下文件完成里程碑 09：
- 硬件仿真器接口：[include/accel/sim/hw_simulator.hpp](../../实战工程/include/accel/sim/hw_simulator.hpp)
- 实现文件：[src/sim/hw_simulator.cpp](../../实战工程/src/sim/hw_simulator.cpp)
- 测试与 DSE 扫描工具：[tests/test_m09_hw_sim.cpp](../../实战工程/tests/test_m09_hw_sim.cpp) · [benchmarks/sim_dse.cpp](../../实战工程/benchmarks/sim_dse.cpp)
- RTL 与联合仿真脚本：[hw_verilog/pe_mac_array.sv](../../实战工程/hw_verilog/pe_mac_array.sv) · [hw_verilog/tb_pe_mac.sv](../../实战工程/hw_verilog/tb_pe_mac.sv) · [scripts/run_verilog_cov.py](../../实战工程/scripts/run_verilog_cov.py)

### 动手步骤与验证

1. 在 [src/sim/hw_simulator.cpp](../../实战工程/src/sim/hw_simulator.cpp) 中实现：
   - **SRAM 容量受限的 Tile 选择**：注意双缓冲开启时，每片 SRAM 容量要除以 `2`（Ping-Pong 两份）；从 `pe_rows × pe_cols` 出发在不超过 A/B/C SRAM 容量的前提下尽量放大 `tm, tn, tk` 以提升数据复用；
   - **双缓冲离散事件调度器**：跟踪 `dma_free`、`pe_free`、`buf_free[2]` 以及挂起的 `Store_C` 写回任务，实现当 `PE_ARRAY` 正在算当前 Tile 时 `DMA` 提前预取下一个 Tile 的并发流水线；
   - `PerfettoSimObserver::to_perfetto_json` 与 `generate_dot4_test_vectors` / `write_dot4_vectors_hex`。
2. 运行单元测试与 ASan：
   ```sh
   cmake --build 实战工程/build/debug -j4
   ctest --test-dir 实战工程/build/debug -L m09 --output-on-failure
   ```
3. 运行 **Design Space Exploration（DSE）** 并用浏览器看波形：
   ```sh
   cmake --build 实战工程/build/release -j4
   ./实战工程/build/release/sim_dse
   ```
   打开 `https://ui.perfetto.dev`，把生成的 `sim_trace_16x16.json` 拖进去，放大观察前几个 Tile 的波形：你能清晰看到第一个 Tile 存在冷启动等待（Cold-start DMA Stall），而从第二个 Tile 开始，PE 计算与下一次 DMA 预取完美上下重叠！再从终端表格对比不同 `PE` 尺寸与 `SRAM` 容量组合下的 MAC 利用率，思考如果你的带宽固定在 `16 B/cycle`，为什么 `32x32` PE + `16 KB` SRAM 是纯粹的面积浪费？
4. 运行本机 **Icarus Verilog** 软硬差分联合验证：
   ```sh
   python3 实战工程/scripts/run_verilog_cov.py
   ```
   确认输出 `Verilog co-verification PASSED: 200 dot4 vectors matched bit-exact!`。也可以试着在 `pe_mac_array.sv` 里故意把 `acc_out` 位宽写窄成 `16` 位，重跑一遍脚本亲眼看硬件溢出是如何被 C++ 差分向量当场抓出来的（测完改回 32 位）。
5. 延伸选读：[读本 06 · TPU 与 Gemmini：阵列之外还需要什么](../../读本/工程巡礼_06_加速器如何成为可用系统.pdf)。
