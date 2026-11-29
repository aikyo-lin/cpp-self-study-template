#!/usr/bin/env python3
"""Generate publication-grade high-DPI technical diagrams for 课程教程 and 实战工程."""
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = pathlib.Path(__file__).resolve().parents[2]
COURSE_ASSETS = ROOT / "课程教程" / "assets"
PROJECT_ASSETS = ROOT / "实战工程" / "assets"
COURSE_ASSETS.mkdir(parents=True, exist_ok=True)
PROJECT_ASSETS.mkdir(parents=True, exist_ok=True)

C = {
    "bg": "#FFFFFF",
    "panel": "#F8FAFC",
    "border": "#CBD5E1",
    "ink": "#0F172A",
    "muted": "#475569",
    "blue": "#2563EB",
    "blue_bg": "#EFF6FF",
    "blue_bd": "#93C5FD",
    "teal": "#0D9488",
    "teal_bg": "#F0FDFA",
    "teal_bd": "#5EEAD4",
    "amber": "#B45309",
    "amber_bg": "#FFFBEB",
    "amber_bd": "#FCD34D",
    "red": "#DC2626",
    "red_bg": "#FEF2F2",
    "red_bd": "#FCA5A5",
    "purple": "#7C3AED",
    "purple_bg": "#F5F3FF",
    "purple_bd": "#C4B5FD",
    "slate_bg": "#F1F5F9",
    "slate_bd": "#94A3B8",
}

plt.rcParams["font.sans-serif"] = [
    "Hiragino Sans GB",
    "PingFang SC",
    "Microsoft YaHei",
    "Arial Unicode MS",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"

W_BOLD = "semibold"


def make_canvas(w=12.4, h=6.4):
    fig, ax = plt.subplots(figsize=(w, h), dpi=220)
    fig.patch.set_facecolor(C["bg"])
    ax.set_facecolor(C["bg"])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title="", sub="", fc=C["panel"], ec=C["border"],
        lw=1.5, title_size=11.0, sub_size=9.0, title_color=C["ink"],
        sub_color=C["muted"], rounding=1.5, bold=True, align="center", pad_x=2.0, z=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={rounding}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z
    )
    ax.add_patch(p)
    tx = x + w / 2 if align == "center" else x + pad_x
    ha = "center" if align == "center" else "left"
    fw = W_BOLD if bold else "normal"
    if title and sub:
        ax.text(tx, y + h * 0.65, title, ha=ha, va="center",
                fontsize=title_size, fontweight=fw, color=title_color, zorder=z + 1)
        ax.text(tx, y + h * 0.30, sub, ha=ha, va="center",
                fontsize=sub_size, color=sub_color, zorder=z + 1)
    elif title:
        ax.text(tx, y + h / 2, title, ha=ha, va="center",
                fontsize=title_size, fontweight=fw, color=title_color, zorder=z + 1)
    return p


def arrow(ax, x0, y0, x1, y1, color=C["muted"], lw=1.8, style="-|>", rad=0.0, ls="-", z=4):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle=style, mutation_scale=13,
        linewidth=lw, color=color, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=z
    )
    ax.add_patch(arr)
    return arr


def title_banner(ax, title, subtitle=""):
    ax.text(50, 95.5, title, ha="center", va="center", fontsize=14.2,
            fontweight=W_BOLD, color=C["ink"])
    if subtitle:
        ax.text(50, 90.5, subtitle, ha="center", va="center", fontsize=9.8,
                color=C["muted"])


def save(fig, path: pathlib.Path):
    fig.savefig(path, dpi=220, bbox_inches="tight", pad_inches=0.22, facecolor=C["bg"])
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 00: Project Architecture (实战工程/README.md)
# ---------------------------------------------------------------------------
def gen_fig00_arch():
    fig, ax = make_canvas(12.2, 6.2)
    title_banner(ax, "accel_lab 演进式跨平台 C++20 工程架构",
                 "统一 CMake 工程：Mac 开发与硬件仿真 (Clang/ASan/TSan/iverilog) + Windows 真卡加速 (CUDA/PyTorch)")

    # Bottom layer: Core
    box(ax, 4, 10, 92, 14, "阶段一 · Core & Concurrency (M01–M02)",
        "cpu_gemm (ijk / ikj / blocked / packed_4x4)   |   ThreadPool (RAII)   |   Profiler & Roofline",
        fc=C["slate_bg"], ec=C["slate_bd"], title_size=11, sub_size=9.2)

    # Layer 2: Tensor + Dispatcher
    box(ax, 4, 29, 44, 15, "阶段二 · Strided Tensor & Arena (M03)",
        "零拷贝视图 / 广播 / 128B 对齐 ArenaAllocator / 强类型",
        fc=C["blue_bg"], ec=C["blue_bd"], title_size=10.5, sub_size=8.8, title_color=C["blue"])
    box(ax, 52, 29, 44, 15, "阶段二 · Dispatcher & SBO 类型擦除 (M04)",
        "(OpKind, Device, DType) 路由表   |   手写 SmallCallable",
        fc=C["blue_bg"], ec=C["blue_bd"], title_size=10.5, sub_size=8.8, title_color=C["blue"])

    # Layer 3: Graph IR + SIMT/Stream Runtime
    box(ax, 4, 49, 44, 15, "阶段三 · 静态计算图 IR & 融合 (M05)",
        "Index DAG + std::variant | 算子融合 Pass | Liveness 复用",
        fc=C["teal_bg"], ec=C["teal_bd"], title_size=10.5, sub_size=8.8, title_color=C["teal"])
    box(ax, 52, 49, 44, 15, "阶段四 · 类 CUDA 运行时 (M06–M07)",
        "SimtEngine (32-Bank 检测)   |   异步 Stream + Event DAG",
        fc=C["teal_bg"], ec=C["teal_bd"], title_size=10.5, sub_size=8.8, title_color=C["teal"])

    # Layer 4: Pre-RTL Sim + Real GPU & LLM
    box(ax, 4, 69, 44, 16, "阶段五 · 硬件前仿真与 Verilog 对拍 (M08–M09)",
        "INT8/INT4 定点误差 | Cycle 级 DSE + Perfetto | iverilog PE 对拍",
        fc=C["amber_bg"], ec=C["amber_bd"], title_size=10.5, sub_size=8.8, title_color=C["amber"])
    box(ax, 52, 69, 44, 16, "阶段六 · 真实 GPU 与 Mini-LLM 加速 (M10–M11)",
        "CUDA INT8 GEMV / Online Softmax  |  PyTorch Op  |  Mini-LLM",
        fc=C["purple_bg"], ec=C["purple_bd"], title_size=10.5, sub_size=8.2, title_color=C["purple"])

    for x in [26, 74]:
        arrow(ax, x, 24, x, 29, color=C["muted"])
        arrow(ax, x, 44, x, 49, color=C["muted"])
        arrow(ax, x, 64, x, 69, color=C["muted"])
    arrow(ax, 48, 77, 52, 77, color=C["amber"], ls="--")

    save(fig, PROJECT_ASSETS / "fig00_project_arch.png")


# ---------------------------------------------------------------------------
# Fig 01a: Memory Hierarchy & Cache Line Locality
# ---------------------------------------------------------------------------
def gen_fig01_cache():
    fig, ax = make_canvas(12.4, 6.4)
    title_banner(ax, "CPU 存储层次与矩阵乘访存局部性对比",
                 "Apple Silicon L1/L2 Cache Line = 128 B (32 floats) | x86 = 64 B (16 floats)")

    box(ax, 3, 9, 40, 75, fc=C["panel"], ec=C["border"], rounding=2.0)
    ax.text(23, 80, "存储金字塔 (越往下越快但容量越小)", ha="center", va="center",
            fontsize=11, fontweight=W_BOLD, color=C["ink"])

    levels = [
        (5.5, 63, 35, 11.5, "主存 DRAM (数十 GB)", "延迟 ~80-100 ns | 每次 Miss 整条搬 128 B", C["red_bg"], C["red_bd"], C["red"]),
        (7.5, 47, 31, 11.5, "L2 / L3 共享缓存 (数~数十 MB)", "延迟 ~3-15 ns", C["amber_bg"], C["amber_bd"], C["amber"]),
        (9.0, 31, 28, 11.5, "L1 数据缓存 (每核数十~128 KB)", "延迟 ~1 ns | 按 128 B 缓存行对齐", C["blue_bg"], C["blue_bd"], C["blue"]),
        (8.0, 14, 30, 12.0, "SIMD 向量寄存器", "NEON 128-bit / AVX2 256-bit (零延迟)", C["teal_bg"], C["teal_bd"], C["teal"]),
    ]
    for x, y, w, h, t, s, fc, ec, tc in levels:
        box(ax, x, y, w, h, t, s, fc=fc, ec=ec, title_size=9.8, sub_size=8.1, title_color=tc)
    for y_top, y_bot in [(63, 58.5), (47, 42.5), (31, 26)]:
        arrow(ax, 23, y_top, 23, y_bot, color=C["muted"], lw=1.6)

    box(ax, 46, 48, 51, 36, fc=C["red_bg"], ec=C["red_bd"], rounding=2.0)
    ax.text(71.5, 80, "朴素 ijk 内层：B[p][j] 按列跨步 (Cache 灾难)", ha="center", va="center",
            fontsize=10.5, fontweight=W_BOLD, color=C["red"])
    gx0, gy0, cw, ch = 48.5, 53, 5.2, 4.7
    for r in range(4):
        for c in range(6):
            is_hit = (c == 1)
            fc = C["red"] if is_hit else "#FEE2E2"
            tc = "#FFFFFF" if is_hit else C["muted"]
            box(ax, gx0 + c * cw, gy0 + (3 - r) * ch, cw - 0.45, ch - 0.45,
                f"B[{r},{c}]" if (c == 1 or r == 0) else "浪费",
                fc=fc, ec=C["red_bd"], lw=0.9, title_size=7.6, title_color=tc, rounding=0.4)
        ax.text(gx0 + 6 * cw + 0.8, gy0 + (3 - r) * ch + ch / 2 - 0.2,
                "← 搬整行只用1个!", va="center", fontsize=8.0, color=C["red"])

    box(ax, 46, 9, 51, 35, fc=C["teal_bg"], ec=C["teal_bd"], rounding=2.0)
    ax.text(71.5, 40, "重排 ikj 内层：B 与 C 全步长-1 连续流 (SIMD 友好)", ha="center", va="center",
            fontsize=10.5, fontweight=W_BOLD, color=C["teal"])
    box(ax, 48.5, 28.5, 14.5, 7.5, "A[i,p] 常量", "锁在标量寄存器", fc=C["amber_bg"], ec=C["amber_bd"], title_size=8.8, sub_size=7.6)
    ax.text(65.0, 32.2, "×", ha="center", va="center", fontsize=14, fontweight=W_BOLD, color=C["ink"])
    for c in range(4):
        box(ax, 67.5 + c * 6.9, 28.5, 6.4, 7.5, f"B[p,{c}]", "连续", fc=C["teal"], ec=C["teal"],
            title_size=8.2, sub_size=7.0, title_color="#FFF", sub_color="#CCFBF1", rounding=0.6)
    box(ax, 48.5, 13, 46, 10, "C[i, 0..3]  +=  A[i,p] * B[p, 0..3]   (__restrict__ 消除别名)",
        "1 条 NEON FMLA 指令同时算 4 个 float，空间局部性 100% 命中",
        fc=C["blue_bg"], ec=C["blue_bd"], title_size=9.2, sub_size=8.1, title_color=C["blue"])
    arrow(ax, 71.5, 28.5, 71.5, 23, color=C["teal"], lw=1.8)

    save(fig, COURSE_ASSETS / "fig01_cache_hierarchy.png")


# ---------------------------------------------------------------------------
# Fig 01b: Data Packing + 4x4 Micro-Kernel + Real Mac Benchmark Bar Chart
# ---------------------------------------------------------------------------
def gen_fig01_packing():
    fig = plt.figure(figsize=(12.6, 5.6), dpi=220)
    fig.patch.set_facecolor(C["bg"])
    gs = fig.add_gridspec(1, 2, width_ratios=[1.24, 1.0], wspace=0.28)

    ax = fig.add_subplot(gs[0])
    ax.set_facecolor(C["bg"])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.text(50, 95, "Data Packing + 4×4 寄存器微内核", ha="center", va="center",
            fontsize=13, fontweight=W_BOLD, color=C["ink"])
    ax.text(50, 89, "打包消除跨步，16 个累加器全程驻留寄存器 (K 步内 0 次写回 C)",
            ha="center", va="center", fontsize=9.2, color=C["muted"])

    box(ax, 2, 53, 44, 30, "packed_a (4×KC 连续条带)",
        "按 p=0..KC-1 紧密排布 4 行\n缺行自动补 0.0f，零边缘分支",
        fc=C["amber_bg"], ec=C["amber_bd"], title_size=9.6, sub_size=8.4, title_color=C["amber"])
    box(ax, 52, 53, 46, 30, "packed_b (KC×4 连续条带)",
        "按 p=0..KC-1 紧密排布 4 列\n每步 1 次 128-bit 向量加载",
        fc=C["blue_bg"], ec=C["blue_bd"], title_size=9.6, sub_size=8.4, title_color=C["blue"])

    box(ax, 10, 12, 80, 31, fc=C["teal_bg"], ec=C["teal_bd"], rounding=2.0)
    ax.text(50, 38.5, "4×4 寄存器累加阵列 acc[4][4] (16 个 float 寄存器)",
            ha="center", va="center", fontsize=10.2, fontweight=W_BOLD, color=C["teal"])
    for r in range(4):
        for c in range(4):
            box(ax, 19 + c * 15.8, 15 + (3 - r) * 5.0, 14.2, 4.2,
                f"acc[{r}][{c}]", fc="#FFFFFF", ec=C["teal_bd"], lw=1.0,
                title_size=7.8, title_color=C["teal"], rounding=0.5)
    ax.text(50, 6.2, "每步 K：只读 4+4=8 个 float (32B)，做 32 次浮点运算，最后一次性写回 C[4x4]",
            ha="center", va="center", fontsize=8.8, color=C["muted"])
    arrow(ax, 24, 53, 35, 43, color=C["amber"], lw=1.8)
    arrow(ax, 75, 53, 64, 43, color=C["blue"], lw=1.8)

    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor(C["panel"])
    names = ["naive_ijk", "blocked_64", "loop_ikj", "packed_4x4", "parallel_4x4"]
    gflops = [1.43, 10.23, 14.33, 23.93, 56.99]
    colors = [C["red"], C["amber"], C["blue"], C["teal"], C["purple"]]
    y_pos = np.arange(len(names))
    bars = ax2.barh(y_pos, gflops, height=0.56, color=colors, edgecolor="none", zorder=3)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(names, fontsize=9.5, fontweight=W_BOLD, color=C["ink"])
    ax2.tick_params(axis="y", pad=10)
    ax2.set_xlabel("实测吞吐量 (GFLOP/s, Release -O3, 256×256×256)", fontsize=9.2, color=C["muted"])
    ax2.set_title("Apple Silicon 实测性能跃迁 (~40× 加速)", fontsize=11.8, fontweight=W_BOLD, color=C["ink"], pad=12)
    ax2.set_xlim(0, 68)
    ax2.grid(axis="x", linestyle="--", alpha=0.45, color=C["border"], zorder=0)
    for bar, val in zip(bars, gflops):
        ax2.text(val + 1.2, bar.get_y() + bar.get_height() / 2,
                 f"{val:.2f}", va="center", fontsize=9.2, fontweight=W_BOLD, color=C["ink"])
    for spine in ["top", "right"]:
        ax2.spines[spine].set_visible(False)

    save(fig, COURSE_ASSETS / "fig01_gemm_packing.png")


# ---------------------------------------------------------------------------
# Fig 02: False Sharing (MESI) + Empirical Roofline
# ---------------------------------------------------------------------------
def gen_fig02_false_sharing_roofline():
    fig = plt.figure(figsize=(12.6, 5.8), dpi=220)
    fig.patch.set_facecolor(C["bg"])
    gs = fig.add_gridspec(1, 2, width_ratios=[1.18, 1.02], wspace=0.22)

    ax = fig.add_subplot(gs[0])
    ax.set_facecolor(C["bg"])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.text(50, 95.5, "MESI 伪共享 (False Sharing) 与缓存行隔离",
            ha="center", va="center", fontsize=12.5, fontweight=W_BOLD, color=C["ink"])

    box(ax, 2, 51, 96, 39, fc=C["red_bg"], ec=C["red_bd"], rounding=2.0)
    ax.text(50, 86, "错误：4 个线程高频写同一条 128 B Cache Line (无数据竞争但慢 1.66x)",
            ha="center", va="center", fontsize=9.2, fontweight=W_BOLD, color=C["red"])
    for i in range(4):
        box(ax, 5 + i * 23.5, 73, 19.5, 8.2, f"Core {i}", fc="#FFFFFF", ec=C["red_bd"], title_size=8.8)
        arrow(ax, 14.7 + i * 23.5, 73, 21.5 + i * 16.5, 65.5, color=C["red"], lw=1.4)
    box(ax, 13, 57.5, 74, 8.0, "", fc="#FFFFFF", ec=C["red"], lw=1.8, rounding=0.8)
    for i in range(4):
        box(ax, 14.5 + i * 18.0, 58.6, 16.5, 5.8, f"slot[{i}]", fc="#FEE2E2", ec=C["red_bd"], title_size=8.2, rounding=0.5)
    ax.text(50, 53.8, "MESI 整行不断 Modified <-> Invalid 乒乓作废", ha="center", va="center", fontsize=8.3, color=C["red"])

    box(ax, 2, 6, 96, 40, fc=C["teal_bg"], ec=C["teal_bd"], rounding=2.0)
    ax.text(50, 42, "正确：局部变量累加 + alignas(128) 缓存行独占隔离",
            ha="center", va="center", fontsize=9.2, fontweight=W_BOLD, color=C["teal"])
    for i in range(4):
        box(ax, 4 + i * 24.0, 28, 21.0, 8.5, f"Core {i} (寄存器)", fc="#FFFFFF", ec=C["teal_bd"], title_size=8.2)
        arrow(ax, 14.5 + i * 24.0, 28, 14.5 + i * 24.0, 20.5, color=C["teal"], lw=1.4)
        box(ax, 4 + i * 24.0, 10, 21.0, 10.0, f"Line {i}", "128B 独占", fc=C["teal"], ec=C["teal"],
            title_size=8.5, sub_size=7.3, title_color="#FFF", sub_color="#CCFBF1", rounding=0.8)

    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor(C["panel"])
    ai = np.logspace(-1.2, 2.3, 300)
    bw = 24.17
    peak = 56.99
    ridge = peak / bw
    roof = np.minimum(peak, ai * bw)

    ax2.loglog(ai, roof, color=C["blue"], linewidth=2.6, label="本机实测 Roofline 屋顶线")
    ax2.axvline(ridge, color=C["muted"], linestyle="--", linewidth=1.2)
    ax2.text(ridge * 1.15, 2.5, f"拐点 Ridge\nAI = {ridge:.2f}", fontsize=8.5, color=C["muted"])

    ai_decode, p_decode = 0.5, min(peak, 0.5 * bw)
    ai_gemm, p_gemm = 42.6, peak
    ax2.scatter([ai_decode, ai_gemm], [p_decode, p_gemm], color=[C["red"], C["teal"]], s=65, zorder=5)
    ax2.annotate("LLM Decode GEMV\n(AI=0.5, 带宽受限)", xy=(ai_decode, p_decode),
                 xytext=(0.08, 28.0), arrowprops=dict(arrowstyle="->", color=C["red"], lw=1.4),
                 fontsize=8.5, fontweight=W_BOLD, color=C["red"])
    ax2.annotate("分块并行 GEMM\n(AI≈43, 算力受限)", xy=(ai_gemm, p_gemm),
                 xytext=(7.5, 22.0), arrowprops=dict(arrowstyle="->", color=C["teal"], lw=1.4),
                 fontsize=8.5, fontweight=W_BOLD, color=C["teal"])

    ax2.set_title("Roofline 定量性能模型 (对数坐标)", fontsize=11.8, fontweight=W_BOLD, color=C["ink"], pad=10)
    ax2.set_xlabel("算术强度 AI (FLOP / Byte)", fontsize=9.2, color=C["muted"])
    ax2.set_ylabel("性能上限 (GFLOP/s)", fontsize=9.2, color=C["muted"])
    ax2.set_ylim(1.5, 115)
    fmt = matplotlib.ticker.FuncFormatter(lambda x, _pos: f"{x:g}")
    ax2.set_xticks([0.1, 1, 10, 100])
    ax2.set_yticks([2, 5, 10, 20, 50, 100])
    ax2.xaxis.set_major_formatter(fmt)
    ax2.yaxis.set_major_formatter(fmt)
    ax2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.grid(True, which="both", linestyle=":", alpha=0.45, color=C["border"])
    ax2.legend(loc="lower right", fontsize=8.5, frameon=True)
    for spine in ["top", "right"]:
        ax2.spines[spine].set_visible(False)

    save(fig, COURSE_ASSETS / "fig02_false_sharing_roofline.png")


# ---------------------------------------------------------------------------
# Fig 03: Strided Tensor Views & Arena Bump Allocator
# ---------------------------------------------------------------------------
def gen_fig03_tensor_arena():
    fig, ax = make_canvas(12.4, 6.6)
    title_banner(ax, "零拷贝 Strided 视图共享存储与 Arena 内存池",
                 "Handle-Body 模式：metadata O(1) 改写 vs 128B 对齐连续 Bump 分配")

    # Top: Strided Views
    box(ax, 3, 47, 94, 40, fc=C["panel"], ec=C["border"], rounding=2.0)
    ax.text(50, 83.5, "1. 多个 Tensor 句柄共享同一份物理 Storage（Transpose / Slice / Broadcast 均零拷贝）",
            ha="center", va="center", fontsize=10.8, fontweight=W_BOLD, color=C["ink"])

    box(ax, 6, 65, 27, 14, "Tensor A (原视图)", "shape=[2,3]  strides=[3,1]  off=0",
        fc=C["blue_bg"], ec=C["blue_bd"], title_size=9.5, sub_size=8.2, title_color=C["blue"])
    box(ax, 36.5, 65, 27, 14, "T = A.transpose(0,1)", "shape=[3,2]  strides=[1,3]  off=0",
        fc=C["teal_bg"], ec=C["teal_bd"], title_size=9.5, sub_size=8.2, title_color=C["teal"])
    box(ax, 67, 65, 27, 14, "B = row.broadcast_to({2,3})", "shape=[2,3]  strides=[0,1] (步长0!)",
        fc=C["purple_bg"], ec=C["purple_bd"], title_size=9.5, sub_size=8.2, title_color=C["purple"])

    box(ax, 12, 50, 76, 9, "", fc="#FFFFFF", ec=C["slate_bd"], lw=1.5, rounding=1.0)
    ax.text(24, 54.5, "Storage (64B 对齐连续物理块):", ha="center", va="center", fontsize=9.0, fontweight=W_BOLD, color=C["ink"])
    for i in range(6):
        box(ax, 40 + i * 7.6, 51.3, 6.8, 6.4, f"{i+1}.0", fc=C["slate_bg"], ec=C["border"], title_size=8.8, rounding=0.5)

    arrow(ax, 19.5, 65, 43, 59, color=C["blue"], lw=1.6)
    arrow(ax, 50, 65, 55, 59, color=C["teal"], lw=1.6)
    arrow(ax, 80.5, 65, 68, 59, color=C["purple"], lw=1.6)

    # Bottom: ArenaAllocator + ScopedArenaScope
    box(ax, 3, 6, 94, 36, fc=C["panel"], ec=C["border"], rounding=2.0)
    ax.text(50, 39.2, "2. ArenaAllocator 线性 Bump 分配 + ScopedArenaScope RAII 自动回滚",
            ha="center", va="center", fontsize=10.8, fontweight=W_BOLD, color=C["ink"])

    box(ax, 6, 19.5, 88, 11, "", fc="#FFFFFF", ec=C["slate_bd"], lw=1.6, rounding=1.0)
    box(ax, 7, 20.4, 20, 9.2, "常驻权重 / KV", "Checkpoint前", fc=C["blue_bg"], ec=C["blue_bd"], title_size=8.8, sub_size=7.6)
    box(ax, 28, 20.4, 22, 9.2, "临时 Tensor 1", "64B 对齐", fc=C["amber_bg"], ec=C["amber_bd"], title_size=8.8, sub_size=7.6)
    box(ax, 51, 20.4, 18, 9.2, "临时 Tensor 2", "64B 对齐", fc=C["amber_bg"], ec=C["amber_bd"], title_size=8.8, sub_size=7.6)
    box(ax, 70, 20.4, 23, 9.2, "空闲区域", "offset_ 只需一次加法", fc=C["slate_bg"], ec=C["border"], title_size=8.8, sub_size=7.6)

    arrow(ax, 27.5, 34.0, 27.5, 30.5, color=C["teal"], lw=1.8)
    ax.text(27.5, 35.6, "checkpoint", ha="center", va="center", fontsize=8.8, fontweight=W_BOLD, color=C["teal"])
    arrow(ax, 69.5, 34.0, 69.5, 30.5, color=C["red"], lw=1.8)
    ax.text(69.5, 35.6, "当前 offset_", ha="center", va="center", fontsize=8.8, fontweight=W_BOLD, color=C["red"])
    arrow(ax, 69.5, 16.5, 27.5, 16.5, color=C["teal"], lw=2.0, rad=-0.08)
    ax.text(48.5, 9.5, "离开作用域 ~ScopedArenaScope() 自动 rewind(checkpoint)，零次 free 系统调用",
            ha="center", va="center", fontsize=9.0, fontweight=W_BOLD, color=C["teal"])

    save(fig, COURSE_ASSETS / "fig03_strided_tensor_arena.png")


# ---------------------------------------------------------------------------
# Fig 04: SmallCallable SBO Type Erasure + Dispatcher Table
# ---------------------------------------------------------------------------
def gen_fig04_dispatch():
    fig, ax = make_canvas(12.4, 6.2)
    title_banner(ax, "现代 C++ 系统模式：手写 SBO 类型擦除与算子 Dispatcher",
                 "消除高频闭包的隐式堆分配 + 将上层算子语义与底层硬件实现彻底解耦")

    # Left: SmallCallable
    box(ax, 3, 8, 45, 77, fc=C["panel"], ec=C["border"], rounding=2.0)
    ax.text(25.5, 81, "SmallCallable<Sig, 48> 内存布局 (共 56 B)",
            ha="center", va="center", fontsize=10.8, fontweight=W_BOLD, color=C["ink"])

    box(ax, 6, 57, 27, 16, "storage_[48]", "alignas(max_align_t)", fc=C["teal_bg"], ec=C["teal_bd"], title_size=10, sub_size=8.4, title_color=C["teal"])
    box(ax, 34, 57, 11, 16, "vtable_*", "8 字节", fc=C["purple_bg"], ec=C["purple_bd"], title_size=9.5, sub_size=8.2, title_color=C["purple"])

    box(ax, 6, 33, 39, 17, "路径 A · 小闭包 (<=48B 且 noexcept 移动)",
        "直接 placement new 进 storage_ 栈内缓冲\n零次堆 malloc/free，缓存极佳",
        fc="#FFFFFF", ec=C["teal_bd"], title_size=9.2, sub_size=8.2, title_color=C["teal"])
    box(ax, 6, 12, 39, 17, "路径 B · 大闭包 (>48B)",
        "堆上 new Fn，storage_ 仅存一个 8B 指针\n静态 VTable 提供 {invoke, move, destroy}",
        fc="#FFFFFF", ec=C["amber_bd"], title_size=9.2, sub_size=8.2, title_color=C["amber"])
    arrow(ax, 39.5, 57, 39.5, 50, color=C["purple"], lw=1.6)

    # Right: Dispatcher
    box(ax, 52, 8, 45, 77, fc=C["panel"], ec=C["border"], rounding=2.0)
    ax.text(74.5, 81, "PyTorch 同款三维路由表 Dispatcher",
            ha="center", va="center", fontsize=10.8, fontweight=W_BOLD, color=C["ink"])

    box(ax, 56, 65, 37, 10, "统一接口: op_matmul(A, B) / op_rmsnorm(x, w)",
        "Fail-Fast 检查所有输入设备与 dtype 一致性",
        fc=C["blue_bg"], ec=C["blue_bd"], title_size=9.3, sub_size=8.0, title_color=C["blue"])
    box(ax, 56, 49, 37, 10, "DispatchKey {OpKind, Device, DType}",
        "C++20 operator<=> 自动路由查表",
        fc=C["amber_bg"], ec=C["amber_bd"], title_size=9.3, sub_size=8.0, title_color=C["amber"])
    arrow(ax, 74.5, 65, 74.5, 59, color=C["blue"], lw=1.6)

    ax.plot([74.5, 74.5, 55.5, 55.5], [49, 44, 44, 15], linestyle="--", color=C["muted"], lw=1.4, zorder=3)
    routes = [
        (59, 31, "CPU · F32", "cpu_f32_packed_4x4", C["teal_bg"], C["teal_bd"], C["teal"]),
        (59, 21, "SIMT · F32", "simt_tiled_gemm", C["purple_bg"], C["purple_bd"], C["purple"]),
        (59, 11, "CUDA · F32/I8", "cuda_tiled / i8_gemv", C["red_bg"], C["red_bd"], C["red"]),
    ]
    for rx, ry, k, impl, fc, ec, tc in routes:
        box(ax, rx, ry, 36, 8, f"{k}  →  {impl}", fc=fc, ec=ec, title_size=8.5, title_color=tc)
        arrow(ax, 55.5, ry + 4, rx, ry + 4, color=C["muted"], lw=1.3)

    save(fig, COURSE_ASSETS / "fig04_small_callable_dispatcher.png")


# ---------------------------------------------------------------------------
# Fig 05: Index Arena Graph Fusion & Liveness Memory Planner
# ---------------------------------------------------------------------------
def gen_fig05_ir_fusion():
    fig, ax = make_canvas(12.4, 6.6)
    title_banner(ax, "Index-Arena 计算图：算子融合与 Liveness 静态内存规划",
                 "bench_fusion 实测：DRAM 流量 40 MB -> 8 MB (5×) | Arena 峰值 20 MB -> 4 MB | 耗时 7.21 ms -> 5.68 ms")

    # Top: Fusion Pass
    box(ax, 3, 49, 94, 37, fc=C["panel"], ec=C["border"], rounding=2.0)
    ax.text(50, 82.5, "1. 算子融合 Pass (仅当中间节点 use_count == 1 时可合法折叠)",
            ha="center", va="center", fontsize=10.6, fontweight=W_BOLD, color=C["ink"])

    # Unfused chain
    ax.text(7, 73, "融合前\n(24N B):", ha="center", va="center", fontsize=9.0, fontweight=W_BOLD, color=C["red"])
    unfused = ["Input x", "Scale(2)", "Bias(-1)", "Relu", "Sum"]
    for idx, name in enumerate(unfused):
        fc = C["slate_bg"] if idx in (0, 4) else C["red_bg"]
        ec = C["slate_bd"] if idx in (0, 4) else C["red_bd"]
        box(ax, 13 + idx * 17, 68.5, 14, 9, name, f"id={idx}", fc=fc, ec=ec, title_size=9.0, sub_size=7.6)
        if idx < 4:
            arrow(ax, 27 + idx * 17, 73, 30 + idx * 17, 73, color=C["red"], lw=1.5)

    # Fused chain
    ax.text(7, 56.5, "融合后\n(8N B):", ha="center", va="center", fontsize=9.0, fontweight=W_BOLD, color=C["teal"])
    box(ax, 13, 52, 14, 9, "Input x", "id=0", fc=C["slate_bg"], ec=C["slate_bd"], title_size=9.0, sub_size=7.6)
    box(ax, 32, 52, 43, 9, "OpFusedChain { Scale(2) -> Bias(-1) -> Relu }",
        "L1 缓存分块 1024-float 寄存器内穿行，0 次中间写回",
        fc=C["teal_bg"], ec=C["teal_bd"], title_size=9.2, sub_size=7.8, title_color=C["teal"])
    box(ax, 81, 52, 14, 9, "Sum", "id=4", fc=C["slate_bg"], ec=C["slate_bd"], title_size=9.0, sub_size=7.6)
    arrow(ax, 27, 56.5, 32, 56.5, color=C["teal"], lw=1.8)
    arrow(ax, 75, 56.5, 81, 56.5, color=C["teal"], lw=1.8)

    # Bottom: Liveness Analysis Gantt
    box(ax, 3, 6, 94, 38, fc=C["panel"], ec=C["border"], rounding=2.0)
    ax.text(50, 40.5, "2. 活跃期分析 (Liveness Analysis) 与 Arena 偏移复用",
            ha="center", va="center", fontsize=10.6, fontweight=W_BOLD, color=C["ink"])

    steps = ["Step 0", "Step 1", "Step 2", "Step 3"]
    for s_idx, s_txt in enumerate(steps):
        sx = 27.5 + s_idx * 14.5
        ax.text(sx, 35.5, s_txt, ha="center", va="center", fontsize=9.2, fontweight=W_BOLD, color=C["muted"])
        ax.plot([sx, sx], [12, 33.5], linestyle=":", color=C["border"], linewidth=1.1)

    rows = [
        ("T0 [0..1] → Offset 0 KB", 27.5, 42.0, 27, C["blue_bg"], C["blue_bd"], C["blue"]),
        ("T1 [1..2] → Offset 4 KB", 42.0, 56.5, 20.5, C["amber_bg"], C["amber_bd"], C["amber"]),
        ("T2 [2..3] → 复用 0 KB!", 56.5, 71.0, 14, C["teal_bg"], C["teal_bd"], C["teal"]),
    ]
    for label, x0, x1, ry, fc, ec, tc in rows:
        ax.text(25.8, ry + 2.4, label, ha="right", va="center", fontsize=8.5, fontweight=W_BOLD, color=tc)
        box(ax, x0, ry, x1 - x0, 4.8, "", fc=fc, ec=ec, lw=1.8, rounding=0.7)
    ax.text(73.5, 28, "注意 Step 1 读 T0 写 T1\n因此 T0 与 T1 不可重叠", ha="left", va="center", fontsize=8.2, color=C["muted"])
    ax.text(73.5, 16, "T0 在 Step 1 后死亡\nT2 安全零成本复用 0 KB!", ha="left", va="center", fontsize=8.2, fontweight=W_BOLD, color=C["teal"])

    save(fig, COURSE_ASSETS / "fig05_ir_fusion_liveness.png")


# ---------------------------------------------------------------------------
# Fig 06: SIMT Warp Divergence & 32-Bank Shared Memory Conflict
# ---------------------------------------------------------------------------
def gen_fig06_simt_banks():
    fig, ax = make_canvas(12.4, 6.4)
    title_banner(ax, "GPU SIMT 执行模型：Warp 分支发散与 Shared Memory Bank 冲突",
                 "理解 GPU 硬件限制后再用 SimtEngine (M06) 在 Mac 上做并发与冲突验证")

    # Top: Warp Divergence
    box(ax, 3, 52, 94, 34, fc=C["panel"], ec=C["border"], rounding=2.0)
    ax.text(50, 82.5, "1. Warp 锁步执行 (32 线程共享 1 个 PC)：if/else 会让两段路串行执行",
            ha="center", va="center", fontsize=10.6, fontweight=W_BOLD, color=C["ink"])
    box(ax, 6, 62, 18, 13, "if (tid % 2 == 0)", "共 32 个线程同时抵达", fc=C["blue_bg"], ec=C["blue_bd"], title_size=9.2, sub_size=8.0)
    box(ax, 30, 62, 29, 13, "Pass 1: 执行 work_A()", "Active Mask = 0x55555555 (奇数空闲)", fc=C["amber_bg"], ec=C["amber_bd"], title_size=9.2, sub_size=8.0, title_color=C["amber"])
    box(ax, 65, 62, 29, 13, "Pass 2: 执行 work_B()", "Active Mask = 0xAAAAAAAA (偶数空闲)", fc=C["red_bg"], ec=C["red_bd"], title_size=9.2, sub_size=8.0, title_color=C["red"])
    arrow(ax, 24, 68.5, 30, 68.5, color=C["muted"])
    arrow(ax, 59, 68.5, 65, 68.5, color=C["muted"])
    ax.text(50, 55.5, "总耗时 = T(work_A) + T(work_B)，只有避免 Warp 内分支或使用 Warp 原语才能满载吞吐",
            ha="center", va="center", fontsize=8.8, color=C["muted"])

    # Bottom: 32-Bank Shared Memory
    box(ax, 3, 6, 94, 41, fc=C["panel"], ec=C["border"], rounding=2.0)
    ax.text(50, 43.5, "2. Shared Memory 32-Bank 并行条带：bank(addr) = addr % 32",
            ha="center", va="center", fontsize=10.6, fontweight=W_BOLD, color=C["ink"])

    # Bad stride-32
    box(ax, 6, 10, 42, 29, fc=C["red_bg"], ec=C["red_bd"], rounding=1.5)
    ax.text(27, 35.5, "跨步 32 访问 smem[tid * 32] (32-Way 冲突!)",
            ha="center", va="center", fontsize=9.3, fontweight=W_BOLD, color=C["red"])
    for t in range(4):
        box(ax, 8.5 + t * 9.5, 25, 8.0, 6, f"T{t}", fc="#FFF", ec=C["red_bd"], title_size=8.5)
        arrow(ax, 12.5 + t * 9.5, 25, 13.0, 18.5, color=C["red"], lw=1.3)
    for b in range(4):
        fc = C["red"] if b == 0 else "#FFF"
        tc = "#FFF" if b == 0 else C["muted"]
        box(ax, 8.5 + b * 9.5, 12, 8.0, 6.2, f"Bank {b}", fc=fc, ec=C["red_bd"], title_size=8.2, title_color=tc)

    # Good +1 padding
    box(ax, 52, 10, 42, 29, fc=C["teal_bg"], ec=C["teal_bd"], rounding=1.5)
    ax.text(73, 35.5, "加 +1 填充 tile[32][33] (零冲突并行 + 同址广播免费)",
            ha="center", va="center", fontsize=9.3, fontweight=W_BOLD, color=C["teal"])
    for t in range(4):
        box(ax, 54.5 + t * 9.5, 25, 8.0, 6, f"T{t}", fc="#FFF", ec=C["teal_bd"], title_size=8.5)
        arrow(ax, 58.5 + t * 9.5, 25, 58.5 + t * 9.5, 18.5, color=C["teal"], lw=1.4)
        box(ax, 54.5 + t * 9.5, 12, 8.0, 6.2, f"Bank {t}", fc=C["teal"], ec=C["teal"], title_size=8.2, title_color="#FFF")

    save(fig, COURSE_ASSETS / "fig06_simt_banks.png")


# ---------------------------------------------------------------------------
# Fig 07: Async Stream, Event DAG & Lifetime Pinning
# ---------------------------------------------------------------------------
def gen_fig07_async_stream():
    fig, ax = make_canvas(12.4, 6.0)
    title_banner(ax, "Mini-CUDA 异步流（Stream）、Event 跨流依赖与生命周期保活",
                 "Producer-Consumer 队列 + Event 非阻塞等待 + shared_ptr 防悬空 + future 异常透传")

    lanes = [
        (68, "Host CPU\n(主线程)", C["slate_bg"], C["slate_bd"]),
        (42, "Stream_Copy\n(H2D DMA)", C["blue_bg"], C["blue_bd"]),
        (16, "Stream_Compute\n(Kernel + D2H)", C["teal_bg"], C["teal_bd"]),
    ]
    for ly, lbl, fc, ec in lanes:
        box(ax, 3, ly, 16, 15, lbl, fc=fc, ec=ec, title_size=9.5, z=3)
        arrow(ax, 20, ly + 7.5, 96, ly + 7.5, color=C["border"], lw=1.4, z=1)

    # Host actions
    box(ax, 21.5, 69.5, 17, 12, "submit_h2d(src)", "传 shared_ptr 保活", fc="#FFF", ec=C["blue_bd"], title_size=8.6, sub_size=7.4, z=3)
    box(ax, 40.5, 69.5, 15, 12, "record(ev)", "主线程零阻塞", fc="#FFF", ec=C["amber_bd"], title_size=8.6, sub_size=7.4, z=3)
    box(ax, 57.5, 69.5, 20.5, 12, "wait(ev) + kernel", "微秒级非阻塞入队", fc="#FFF", ec=C["teal_bd"], title_size=8.6, sub_size=7.4, z=3)
    box(ax, 80, 69.5, 14, 12, "future.get()", "同步取回异常/结果", fc="#FFF", ec=C["purple_bd"], title_size=8.6, sub_size=7.3, z=3)

    # Stream Copy
    box(ax, 23.5, 43.5, 23, 12, "执行 H2D memcpy", "即使调用者已销毁 src 仍安全", fc=C["blue"], ec=C["blue"], title_size=8.8, sub_size=7.3, title_color="#FFF", sub_color="#DBEAFE", z=3)
    box(ax, 49, 43.5, 13, 12, "Event", "Signaled", fc=C["amber_bg"], ec=C["amber_bd"], title_size=8.8, sub_size=7.8, title_color=C["amber"], z=3)

    # Stream Compute
    box(ax, 49, 17.5, 13, 12, "wait_event", "仅本流挂起", fc=C["amber_bg"], ec=C["amber_bd"], title_size=8.6, sub_size=7.5, title_color=C["amber"], z=3)
    box(ax, 64.5, 17.5, 22, 12, "执行 Kernel & D2H", "异常通过 promise 转发给 future", fc=C["teal"], ec=C["teal"], title_size=8.6, sub_size=7.3, title_color="#FFF", sub_color="#CCFBF1", z=3)

    arrow(ax, 30, 69.5, 34, 55.5, color=C["blue"], lw=1.5, ls="--", z=5)
    arrow(ax, 55.5, 43.5, 55.5, 29.5, color=C["amber"], lw=2.0, z=5)
    arrow(ax, 78, 29.5, 87, 69.5, color=C["purple"], lw=1.5, ls="--", z=5)

    ax.text(50, 6, "关键不变量：record_event(ev) 入队时立刻复位 signaled=false；不同 Stream 可并发重叠，同 Stream 内严格 FIFO",
            ha="center", va="center", fontsize=9.0, color=C["muted"])

    save(fig, COURSE_ASSETS / "fig07_async_stream_event.png")


# ---------------------------------------------------------------------------
# Fig 08: Quantization Bit-Width & SQNR Comparison
# ---------------------------------------------------------------------------
def gen_fig08_quant():
    fig = plt.figure(figsize=(12.6, 5.8), dpi=220)
    fig.patch.set_facecolor(C["bg"])
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 0.95], wspace=0.22)

    ax = fig.add_subplot(gs[0])
    ax.set_facecolor(C["bg"])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.text(50, 95, "硬件定点数据通路：位宽传播与零浮点 Requant",
            ha="center", va="center", fontsize=12.2, fontweight=W_BOLD, color=C["ink"])

    # Top: INT4 packing
    box(ax, 3, 66, 94, 22, fc=C["purple_bg"], ec=C["purple_bd"], rounding=1.6)
    ax.text(50, 84, "INT4 二合一字节打包 (2 个权重塞进 1 个 uint8_t，节省 8× 存储与带宽)",
            ha="center", va="center", fontsize=9.5, fontweight=W_BOLD, color=C["purple"])
    box(ax, 8, 70, 26, 9, "高 4 位: q[2i+1]", "[-7, 7] 有符号补码", fc="#FFF", ec=C["purple_bd"], title_size=8.8, sub_size=7.6)
    box(ax, 35, 70, 26, 9, "低 4 位: q[2i]", "[-7, 7] 有符号补码", fc="#FFF", ec=C["purple_bd"], title_size=8.8, sub_size=7.6)
    box(ax, 65, 70, 28, 9, "C++ 解包符号扩展", "int8_t(nibble << 4) >> 4", fc="#FFF", ec=C["purple"], title_size=8.8, sub_size=8.0, title_color=C["purple"])

    # Bottom: INT8 MAC pipeline
    box(ax, 3, 8, 94, 52, fc=C["panel"], ec=C["border"], rounding=1.6)
    ax.text(50, 56, "纯整数 MAC 累加与定点反量化（PE 阵列内部 0 个浮点单元）",
            ha="center", va="center", fontsize=9.8, fontweight=W_BOLD, color=C["ink"])

    stages = [
        (7, 36, 19, 14, "A_i8 × B_i8", "8b × 8b -> int16", C["blue_bg"], C["blue_bd"], C["blue"]),
        (31, 36, 22, 14, "K=4096 累加器", "必须 int32 (防27b溢出)", C["teal_bg"], C["teal_bd"], C["teal"]),
        (58, 36, 35, 14, "int64 乘法 + 算术右移", "(acc * M + round) >> shift", C["amber_bg"], C["amber_bd"], C["amber"]),
    ]
    for sx, sy, sw, sh, st, ss, fc, ec, tc in stages:
        box(ax, sx, sy, sw, sh, st, ss, fc=fc, ec=ec, title_size=9.2, sub_size=7.8, title_color=tc)
    arrow(ax, 26, 43, 31, 43, color=C["muted"])
    arrow(ax, 53, 43, 58, 43, color=C["muted"])

    box(ax, 10, 13, 80, 14, "饱和钳位 clamp([-127, 127]) -> 输出 INT8 激活",
        "与第 09 课 hw_verilog/pe_mac_array.sv 做到 32-bit 逐拍 Bit-Exact 一致",
        fc=C["teal_bg"], ec=C["teal_bd"], title_size=9.3, sub_size=8.0, title_color=C["teal"])
    arrow(ax, 75, 36, 56, 27, color=C["amber"], lw=1.6)

    # Right: SQNR chart
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor(C["panel"])
    labels = ["INT4\n(g=32)", "INT8\n(Per-Tensor)", "INT8\n(g=32)"]
    sqnrs = [18.5, 36.2, 42.8]
    cols = [C["purple"], C["amber"], C["teal"]]
    bars = ax2.bar(labels, sqnrs, width=0.48, color=cols, zorder=3)
    ax2.set_ylabel("实测信噪比 SQNR (dB)", fontsize=9.5, color=C["muted"])
    ax2.set_title("量化精度定律：+1 bit ≈ +6.02 dB", fontsize=11.8, fontweight=W_BOLD, color=C["ink"], pad=10)
    ax2.set_ylim(0, 52)
    ax2.set_xlim(-0.58, 2.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.45, color=C["border"], zorder=0)
    for b, v in zip(bars, sqnrs):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f} dB",
                 ha="center", fontsize=9.2, fontweight=W_BOLD, color=C["ink"])
    ax2.annotate("4 bit 差距 ≈ 24 dB\n(分组越小越抗离群值)", xy=(0, 23.2), xytext=(0.0, 38.5),
                 ha="center", va="center",
                 bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFFFF", edgecolor=C["purple_bd"], lw=1.1),
                 arrowprops=dict(arrowstyle="->", color=C["purple"], lw=1.5),
                 fontsize=8.2, fontweight=W_BOLD, color=C["purple"], zorder=6)
    for spine in ["top", "right"]:
        ax2.spines[spine].set_visible(False)

    save(fig, COURSE_ASSETS / "fig08_quant_pipeline.png")


# ---------------------------------------------------------------------------
# Fig 09: Hardware Microarchitecture + Double-Buffered Gantt Timeline
# ---------------------------------------------------------------------------
def gen_fig09_hw_sim():
    fig = plt.figure(figsize=(12.6, 6.0), dpi=220)
    fig.patch.set_facecolor(C["bg"])
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.15], wspace=0.20)

    ax = fig.add_subplot(gs[0])
    ax.set_facecolor(C["bg"])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.text(50, 95, "AI 加速器微架构抽象 (HwSimulator)",
            ha="center", va="center", fontsize=12.2, fontweight=W_BOLD, color=C["ink"])

    box(ax, 4, 76, 91, 12, "外部主存 DRAM / HBM",
        "带宽受限 (e.g. 16 B/cycle) | 按 Tile 突发传输",
        fc=C["red_bg"], ec=C["red_bd"], title_size=10, sub_size=8.2, title_color=C["red"])

    box(ax, 4, 12, 83, 55, fc=C["panel"], ec=C["border"], rounding=2.0)
    ax.text(45.5, 63, "芯片内部 (On-Chip)", ha="center", va="center", fontsize=9.5, fontweight=W_BOLD, color=C["muted"])
    box(ax, 7, 46, 36.5, 12, "SRAM_A (Bank 0 / 1)", "双缓冲 Ping-Pong", fc=C["blue_bg"], ec=C["blue_bd"], title_size=9.1, sub_size=7.8, title_color=C["blue"])
    box(ax, 47.5, 46, 36.5, 12, "SRAM_B (Bank 0 / 1)", "双缓冲 Ping-Pong", fc=C["blue_bg"], ec=C["blue_bd"], title_size=9.1, sub_size=7.8, title_color=C["blue"])
    box(ax, 12.5, 28, 66, 12, "PE 乘加阵列 (e.g. 16×16 = 256 MACs)", "支持脉动/矢量流水填充", fc=C["teal_bg"], ec=C["teal_bd"], title_size=9.4, sub_size=8.0, title_color=C["teal"])
    box(ax, 13.5, 14, 64, 9.5, "SRAM_C Accumulator (INT32/FP32)", fc=C["amber_bg"], ec=C["amber_bd"], title_size=9.0, title_color=C["amber"])

    arrow(ax, 25.2, 76, 25.2, 58, color=C["blue"], lw=1.6)
    arrow(ax, 65.8, 76, 65.8, 58, color=C["blue"], lw=1.6)
    arrow(ax, 25.2, 46, 35, 40, color=C["teal"], lw=1.6)
    arrow(ax, 65.8, 46, 56, 40, color=C["teal"], lw=1.6)
    arrow(ax, 45.5, 28, 45.5, 23.5, color=C["amber"], lw=1.6)
    ax.plot([77.5, 91.5, 91.5], [18.5, 18.5, 72], color=C["red"], lw=1.6, ls="--", zorder=4)
    arrow(ax, 91.5, 70, 91.5, 76, color=C["red"], lw=1.6)
    ax.text(95.8, 46, "DMA Store_C", rotation=90, ha="center", va="center", fontsize=8.2, fontweight=W_BOLD, color=C["red"])
    ax.text(47, 6, "Observer 模式无侵入输出 Perfetto JSON + 200组 iverilog 差分对拍",
            ha="center", va="center", fontsize=8.8, color=C["muted"])

    # Right: Gantt comparison (Single vs Double Buffering)
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor(C["bg"])
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 100)
    ax2.axis("off")
    ax2.text(50, 95, "单缓冲串行 vs 双缓冲 Ping-Pong 波形 (Perfetto 视图)",
            ha="center", va="center", fontsize=11.8, fontweight=W_BOLD, color=C["ink"])

    # Single buffered
    box(ax2, 2, 58, 96, 29, fc=C["red_bg"], ec=C["red_bd"], rounding=1.6)
    ax2.text(50, 83, "Single-Buffered：DMA 搬运时 PE 完全空闲等待", ha="center", va="center", fontsize=9.3, fontweight=W_BOLD, color=C["red"])
    segs_s = [(6, 15, "Load T0", C["blue"]), (21, 16, "PE T0", C["teal"]), (37, 8, "St0", C["amber"]),
              (45, 15, "Load T1", C["blue"]), (60, 16, "PE T1", C["teal"]), (76, 8, "St1", C["amber"])]
    for sx, sw, sl, sc in segs_s:
        box(ax2, sx, 64, sw, 11, sl, fc=sc, ec=sc, title_size=8.0, title_color="#FFF", rounding=0.5)

    # Double buffered
    box(ax2, 2, 12, 96, 40, fc=C["teal_bg"], ec=C["teal_bd"], rounding=1.6)
    ax2.text(50, 48, "Double-Buffered：预取 Tile 1 与计算 Tile 0 完全重叠 (~1.8x 提速)",
             ha="center", va="center", fontsize=9.3, fontweight=W_BOLD, color=C["teal"])
    ax2.text(8, 36.5, "DMA:", ha="center", va="center", fontsize=8.8, fontweight=W_BOLD, color=C["blue"])
    ax2.text(8, 21.5, "PE:", ha="center", va="center", fontsize=8.8, fontweight=W_BOLD, color=C["teal"])

    box(ax2, 14, 32, 15, 9, "Load T0", fc=C["blue"], ec=C["blue"], title_size=8.0, title_color="#FFF", rounding=0.5)
    box(ax2, 29.5, 32, 17, 9, "Prefetch T1", fc=C["blue"], ec=C["blue"], title_size=8.0, title_color="#FFF", rounding=0.5)
    box(ax2, 47, 32, 8, 9, "St0", fc=C["amber"], ec=C["amber"], title_size=8.0, title_color="#FFF", rounding=0.5)
    box(ax2, 55.5, 32, 17, 9, "Prefetch T2", fc=C["blue"], ec=C["blue"], title_size=8.0, title_color="#FFF", rounding=0.5)
    box(ax2, 73, 32, 8, 9, "St1", fc=C["amber"], ec=C["amber"], title_size=8.0, title_color="#FFF", rounding=0.5)

    ax2.text(21.5, 21.5, "冷启动\n等待", ha="center", va="center", fontsize=7.8, color=C["red"])
    box(ax2, 29.5, 17, 17, 9, "PE T0", fc=C["teal"], ec=C["teal"], title_size=8.2, title_color="#FFF", rounding=0.5)
    box(ax2, 47, 17, 17, 9, "PE T1", fc=C["teal"], ec=C["teal"], title_size=8.2, title_color="#FFF", rounding=0.5)
    box(ax2, 73, 17, 17, 9, "PE T2", fc=C["teal"], ec=C["teal"], title_size=8.2, title_color="#FFF", rounding=0.5)

    save(fig, COURSE_ASSETS / "fig09_hw_sim_dse.png")


# ---------------------------------------------------------------------------
# Fig 10: CUDA Prefill vs Decode & Online Softmax + Warp Shuffle
# ---------------------------------------------------------------------------
def gen_fig10_cuda_softmax():
    fig, ax = make_canvas(12.4, 6.2)
    title_banner(ax, "真实 CUDA 优化：Decode 带宽瓶颈突破与 Online Softmax",
                 "Warp Shuffle (__shfl_xor_sync) 免 Shared Memory 蝶形归约 + 单遍在线归一化")

    # Left: Prefill vs Decode + Warp Shuffle
    box(ax, 3, 8, 46, 77, fc=C["panel"], ec=C["border"], rounding=2.0)
    ax.text(26, 81, "1. Prefill (GEMM) vs Decode (INT8 GEMV)", ha="center", va="center", fontsize=10.5, fontweight=W_BOLD, color=C["ink"])

    box(ax, 6, 62, 40, 13, "Prefill (M=512)：Compute-Bound",
        "Tiling GEMM + Shared Memory (+1 消 Bank 冲突)",
        fc=C["blue_bg"], ec=C["blue_bd"], title_size=9.2, sub_size=8.0, title_color=C["blue"])
    box(ax, 6, 45, 40, 13, "Decode (M=1)：Memory-Bound (AI=0.5)",
        "Weight-Only INT8 GEMV: 显存少搬 4x，寄存器内反量化",
        fc=C["teal_bg"], ec=C["teal_bd"], title_size=9.2, sub_size=8.0, title_color=C["teal"])

    box(ax, 6, 12, 40, 28, fc="#FFFFFF", ec=C["purple_bd"], rounding=1.4)
    ax.text(26, 36.5, "Warp Shuffle 蝶形归约 (__shfl_xor_sync)", ha="center", va="center", fontsize=9.3, fontweight=W_BOLD, color=C["purple"])
    for lane in range(4):
        box(ax, 9 + lane * 9, 25, 7.5, 6.5, f"L{lane}", fc=C["purple_bg"], ec=C["purple_bd"], title_size=8.5)
    arrow(ax, 12.7, 25, 21.7, 19.5, color=C["purple"], lw=1.3)
    arrow(ax, 21.7, 25, 12.7, 19.5, color=C["purple"], lw=1.3)
    arrow(ax, 30.7, 25, 39.7, 19.5, color=C["purple"], lw=1.3)
    arrow(ax, 39.7, 25, 30.7, 19.5, color=C["purple"], lw=1.3)
    ax.text(26, 15.5, "offset = 16 -> 8 -> 4 -> 2 -> 1 (纯寄存器直连)", ha="center", va="center", fontsize=8.3, color=C["muted"])

    # Right: 3-Pass vs Online Softmax
    box(ax, 52, 8, 45, 77, fc=C["panel"], ec=C["border"], rounding=2.0)
    ax.text(74.5, 81, "2. 传统 3 遍 Softmax vs 单遍 Online Softmax", ha="center", va="center", fontsize=10.5, fontweight=W_BOLD, color=C["ink"])

    box(ax, 55, 53, 39, 22, fc=C["red_bg"], ec=C["red_bd"], rounding=1.4)
    ax.text(74.5, 71, "传统 Softmax：3 次全量读显存 (带宽杀手)", ha="center", va="center", fontsize=9.2, fontweight=W_BOLD, color=C["red"])
    for idx, txt in enumerate(["Pass1: 求 max", "Pass2: exp+sum", "Pass3: 归一化"]):
        box(ax, 56.5 + idx * 12.3, 56, 11.2, 10, txt, fc="#FFF", ec=C["red_bd"], title_size=7.8)

    box(ax, 55, 13, 39, 34, fc=C["teal_bg"], ec=C["teal_bd"], rounding=1.4)
    ax.text(74.5, 43, "Online Softmax：1 趟合并统计 (m, d) 状态", ha="center", va="center", fontsize=9.2, fontweight=W_BOLD, color=C["teal"])
    box(ax, 58, 28, 33, 10.5, "新值 val 更新局部 (m_cur, d_cur)",
        "d = d * exp(m_old - m_new) + exp(val - m_new)",
        fc="#FFF", ec=C["teal_bd"], title_size=8.6, sub_size=7.6)
    box(ax, 58, 15.5, 33, 9.5, "Warp 内用可结合律直接蝶形合并写回",
        "也是 FlashAttention 分块注意力的数学核心",
        fc=C["teal"], ec=C["teal"], title_size=8.6, sub_size=7.6, title_color="#FFF", sub_color="#CCFBF1")
    arrow(ax, 74.5, 28, 74.5, 25, color=C["teal"], lw=1.6)

    save(fig, COURSE_ASSETS / "fig10_cuda_decode_softmax.png")


# ---------------------------------------------------------------------------
# Fig 11: PyTorch Custom Op Dispatch & Mini-LLM Decode Loop
# ---------------------------------------------------------------------------
def gen_fig11_pytorch_llm():
    fig, ax = make_canvas(12.4, 6.6)
    title_banner(ax, "PyTorch C++/CUDA 扩展分派链 & Mini-LLM 自回归解码闭环",
                 "mini_llm_bench 实测：CpuNaiveF32 439 tok/s -> CpuFastQuantI8 1009 tok/s (Cosine=0.99954)")

    # Top: PyTorch Custom Op 4 layers
    box(ax, 3, 49, 94, 37, fc=C["panel"], ec=C["border"], rounding=2.0)
    ax.text(50, 82.5, "1. PyTorch 自定义融合算子接入架构 (study_accel::fused_rmsnorm)",
            ha="center", va="center", fontsize=10.6, fontweight=W_BOLD, color=C["ink"])

    layers = [
        (6, 55, 19, 20, "Python 调用", "torch.ops.\nstudy_accel.\nfused_rmsnorm", C["slate_bg"], C["slate_bd"], C["ink"]),
        (29, 55, 20, 20, "Schema + Fake", "TORCH_LIBRARY\nregister_fake\n(shape/dtype推导)", C["blue_bg"], C["blue_bd"], C["blue"]),
        (53, 55, 20, 20, "Autograd 梯度", "register_autograd\n解析求导 (dx, dw)\ngradcheck 验证", C["amber_bg"], C["amber_bd"], C["amber"]),
        (77, 55, 17, 20, "硬件后端实现", "CPU: ATen 循环\nCUDA: Warp Shuffle\n单遍融合内核", C["purple_bg"], C["purple_bd"], C["purple"]),
    ]
    for lx, ly, lw, lh, lt, ls, fc, ec, tc in layers:
        box(ax, lx, ly, lw, lh, lt, ls, fc=fc, ec=ec, title_size=9.2, sub_size=7.6, title_color=tc)
    for x0, x1 in [(25, 29), (49, 53), (73, 77)]:
        arrow(ax, x0, 65, x1, 65, color=C["muted"], lw=1.6)

    # Bottom: Mini-LLM Decode Pipeline
    box(ax, 3, 6, 94, 38, fc=C["panel"], ec=C["border"], rounding=2.0)
    ax.text(50, 40.5, "2. 纯 C++ Mini-LLM Transformer 单 Token 自回归解码流水线",
            ha="center", va="center", fontsize=10.6, fontweight=W_BOLD, color=C["ink"])

    nodes = [
        (5, 22, 11, 12, "Token ID", "Embed 查表", C["slate_bg"], C["slate_bd"]),
        (18, 22, 13, 12, "RMSNorm", "M04/M10 融合", C["blue_bg"], C["blue_bd"]),
        (33, 22, 15, 12, "QKV + RoPE", "INT8 GEMV", C["teal_bg"], C["teal_bd"]),
        (50, 22, 16, 12, "Causal Attn", "读取 KV-Cache", C["amber_bg"], C["amber_bd"]),
        (68, 22, 15, 12, "SwiGLU MLP", "INT8 门控乘", C["teal_bg"], C["teal_bd"]),
        (85, 22, 10, 12, "Logits", "LM Head", C["purple_bg"], C["purple_bd"]),
    ]
    for nx, ny, nw, nh, nt, ns, fc, ec in nodes:
        box(ax, nx, ny, nw, nh, nt, ns, fc=fc, ec=ec, title_size=8.8, sub_size=7.5)
    for x0, x1 in [(16, 18), (31, 33), (48, 50), (66, 68), (83, 85)]:
        arrow(ax, x0, 28, x1, 28, color=C["muted"], lw=1.5)

    box(ax, 33, 8.5, 33, 8.5, "ArenaAllocator 预分配静态 KV-Cache",
        "128B 对齐，O(1) 槽位偏移写入，推理全程 0 次扩容",
        fc=C["amber_bg"], ec=C["amber_bd"], title_size=8.8, sub_size=7.5, title_color=C["amber"])
    arrow(ax, 40.5, 22, 45, 17, color=C["amber"], lw=1.5)
    arrow(ax, 54, 17, 58, 22, color=C["amber"], lw=1.5)

    save(fig, COURSE_ASSETS / "fig11_pytorch_mini_llm.png")


if __name__ == "__main__":
    gen_fig00_arch()
    gen_fig01_cache()
    gen_fig01_packing()
    gen_fig02_false_sharing_roofline()
    gen_fig03_tensor_arena()
    gen_fig04_dispatch()
    gen_fig05_ir_fusion()
    gen_fig06_simt_banks()
    gen_fig07_async_stream()
    gen_fig08_quant()
    gen_fig09_hw_sim()
    gen_fig10_cuda_softmax()
    gen_fig11_pytorch_llm()
    print("Generated all 13 PNG diagrams cleanly!")
