在 CS149 的模块 II（L09–L13）中，我们先后剖析了深度神经网络的计算与访存特征（L09）、专用矩阵加速器与片上 SRAM 硬件架构（L10）、面向 Tile 抽象的 NKI/Triton 编程模型（L11）以及大规模数据中心集群映射（L12）。本讲（Lecture 13）作为整个性能优化模块的方法论收官，回答一个决定 AI 基础设施长期演进的核心工程问题：**面对层出不穷的新算子形态与快速迭代的异构硬件（CPU/GPU/TPU/Trainium），如何跳出“全靠顶尖工程师手写汇编与 CUDA”的低效陷阱，建立高抽象、可搜索、可自动进化的编译器与 AI 性能优化栈？**

本精学指南将完整展开原讲义中高度浓缩的四条硬核主线：
1. **纵向与横向算子融合（Vertical & Horizontal Fusion）的精确访存流量与算术强度推导**；
2. **Halide/TVM `compute_at` 黄金三角权衡（局部性 vs 并行度 vs 冗余重算）与全套调度原语的底层循环映射**；
3. **自动调度搜索空间的组合爆炸、束搜索剪枝与学习代价模型排序机制**；
4. **现代 AI 编译器降级流水线（`FX Graph -> Inductor/Triton/TVM -> PTX`）与基于 H100 Profiling 反馈的 LLM Agent 反思闭环**。

---

## 1. 全栈定位：为什么性能优化必须走向“高阶抽象 + 自动搜索”？

从硬件演进的底层规律看，性能调优的难度随硬件异构化呈指数上升。正如 Pat Hanrahan 的经典编程语言权衡三角（Slide 6）所揭示的：在**异构并行性能（Performance）**、**开发生产力（Productivity）**与**通用性（Generality）**三者中，任何通用语言都只能二选一。

![Slide 6：Pat Hanrahan 编程语言权衡三角——DSL 放弃完全通用性，换取异构高性能与高开发生产力的统一](/assets/images/aiperfoptimization_s06.png)

* **通用高性能语言（C++ / CUDA / Rust）的根本困境**：程序语义（“算什么”）与硬件执行策略（“如何分块、何时同步、用哪级缓存、哪套 SIMD/Tensor Core 指令”）在源码中**强耦合**。一旦芯片从 SSE 升级到 AVX-512，或从 Ampere 升级到 Hopper/Trainium2，整套代码往往必须推倒重写。
* **领域专用语言（DSL）的破局逻辑**：将问题域限制在规则张量/多维网格与可编译期分析的 DAG 上（例如图像处理、矩阵乘法、Attention、Stencil 运算），从而使编译器能够**在保证数学语义严格等价的前提下，系统性地重写内存层级与并行映射**。

<div class="callout" markdown="1">
**核心系统洞见（贯穿全讲的主线）**：
一个优秀的 DSL 抽象不仅让人类专家少写 10 倍代码，更深远的价值在于**它定义了合法优化变换的结构化搜索空间**。无论是传统基于束搜索 + MLP 代价模型的自动调度器（Halide/TVM），还是前沿的 LLM Code Generation Agent（面向 Triton/CuTe/TileLang），**搜索与生成的效率都直接取决于目标表示空间的约束强度与正确性边界**。
</div>

---

## 2. 算子融合（Operator Fusion）的精确访存与算术强度推导

无论是图像处理中的 $3 \times 3$ 模糊，还是深度学习中的 `Linear + Bias + GELU` 或 FlashAttention，底层性能的第一杀手都是**多余的片外主存（DRAM / HBM）往返流量**。理解算子融合必须从精确的字节账本开始。

### 2.1 从 $3 \times 3$ 盒式模糊看“算法工作量减少 ≠ 性能提升”

![Slide 14：3x3 盒式模糊原图与输出效果对比——看似简单的 9 点加权平均，在内存受限机器上隐藏着深刻的计算—访存权衡](/assets/images/aiperfoptimization_s14.png)

考虑一幅尺寸为 $W \times H$ 的 `float32` 图像（每个像素 $4\text{ B}$），忽略边界常数项（$W, H \gg 2$），设每个乘加（MAC）计为 $2\text{ FLOPs}$（1 次乘 + 1 次加，讲义用“乘加次数 / work”度量，二者仅差常数因子 2）。假设图像体积 $4WH$ 远大于最后一级缓存（LLC）容量，无法跨 Pass 驻留。我们来逐一核算 4 种实现的精确账本：

1. **原始 2D 单遍模糊（Slide 15）**
   * 计算量（MACs）：$9WH$（一般 $N \times N$ 为 $N^2 WH$），即 $18WH\text{ FLOPs}$。
   * 主存流量：只要 L1/L2 能容纳 3 行 `input`（$3 \times 4W \approx 12\text{ KB}$ 当 $W=1024$），每个 `input` 元素仅从 DRAM 读 1 次，每个 `output` 元素写 1 次（若开启写分配 Write-Allocate 则为读+写，这里按最小理论传输计为 $1\text{ read} + 1\text{ write}$）：
     $$B_{\text{2D}} = (1 + 1) \cdot 4WH = 8WH\ \text{Bytes}$$
   * 算术强度（以 MAC/Byte 计）：
     $$\text{AI}_{\text{2D}} = \frac{9WH}{8WH} = 1.125\ \text{MAC/Byte}\quad (2.25\ \text{FLOP/Byte})$$

2. **朴素双遍可分离模糊（Two-Pass Blur，Slides 17–18）**
   * Pass 1（水平 1D）：读 `input`（$4WH$），写 `tmp_buf`（$4WH$），计算 $3WH$ MACs。
   * Pass 2（垂直 1D）：由于整张 `tmp_buf` 溢出缓存，必须重新从 DRAM 读 `tmp_buf`（$4WH$），再写 `output`（$4WH$），计算 $3WH$ MACs。
   * 总计算量降至 $6WH$ MACs（一般 $N \times N$ 降至 $2NWH$），**但总主存流量翻倍**：
     $$B_{\text{2-pass}} = 4 \cdot 4WH = 16WH\ \text{Bytes}$$
   * 算术强度骤降：
     $$\text{AI}_{\text{2-pass}} = \frac{6WH}{16WH} = 0.375\ \text{MAC/Byte}\quad (0.75\ \text{FLOP/Byte})$$
   * **这正是 Slide 17 提问“Why lower arithmetic intensity?”的精确答案**：计算量从 $9$ 降为 $6$（降为 $2/3$），而 DRAM 流量从 $2$ 增至 $4$（翻了 $2$ 倍），导致**整体算术强度跌至原来的 $1/3$**（即便单看访存放大也损失 $2\times$ 带宽效率）！在内存带宽受限（Memory-Bound）的处理器上，双遍分离算法虽然省了 $33\%$ 算力，实测耗时反而可能变慢近 $2$ 倍。

3. **分块融合版本 1（逐行融合 `CHUNK_SIZE = 1`，Slide 19）**
   * 仅分配 $3 \times W$ 临时数组（$12\text{ KB}$，稳居 L1 Cache），完全消除了 `tmp_buf` 的 DRAM 往返，流量恢复至固有下界 $B_{\text{chunk1}} = 8WH\ \text{Bytes}$。
   * 代价是每算 1 行输出必须重算 3 行 `tmp_buf`：总计算量暴涨至 $(3 \times 3 + 3)WH = 12WH$ MACs（**冗余重算率 $+100\%$**，甚至高于原始 2D 模糊的 $9WH$）。

4. **分块融合版本 2（按 $C = \text{CHUNK\_SIZE}$ 行融合，Slide 20）**
   * 分配 $(C + 2) \times W$ 临时数组驻留片上缓存，DRAM 流量保持固有最优 $8WH\ \text{Bytes}$。
   * 每产出 $C$ 行输出，Pass 1 需计算 $C+2$ 行水平模糊，Pass 2 计算 $C$ 行垂直模糊，总工作量为：
     $$W_{\text{total}}(C) = \frac{(C+2) \cdot 3W + C \cdot 3W}{C} \cdot H = \left(6 + \frac{6}{C}\right) WH\ \text{MACs}$$
   * 代入讲义的 $C = 16$：$6 + 6/16 = 6.375 \approx 6.4 WH$ MACs（冗余仅 $6.25\%$），同时算术强度恢复到 $\frac{6.375}{8} \approx 0.80\ \text{MAC/Byte}$，并彻底消除了 `tmp_buf` 的主存瓶颈。

### 2.2 推广到现代 AI 加速器：纵向融合 vs 横向融合

上述 `blurx -> blury` 的片上缓存驻留原理，正是现代深度学习编译器（TorchInductor、TVM、Triton、XLA）中**算子融合（Operator Fusion）**的数学本质。

#### （1）纵向融合（Vertical / Producer-Consumer Fusion）
当算子 $A$ 的输出张量 $T \in \mathbb{R}^{M \times N}$（元素字节数为 $b$）直接被后续算子 $B, C, \dots$ 消费时：
* **未融合（Eager 模式，如逐算子调用 PyTorch）**：
  * 每个中间张量 $T_k$ 都必须经历 `SRAM/寄存器 -> 写回 HBM -> 下一个 Kernel 启动 -> 从 HBM 读回 SRAM`。
  * 若一条链包含 $K$ 个等形状逐元素/归约算子（例如 `MatMul -> +Bias -> GELU -> Dropout -> +Residual -> LayerNorm`），假设权重/偏置远小于激活或已摊销，未融合需要 $2K \cdot M N b$ 的激活 HBM 流量（每次算子读一次写一次）。
* **纵向融合（单 Kernel 片上寄存器/SRAM 驻留）**：
  * 在 GPU 的同一个 Thread Block 内，前序算子（如 GEMM 的 Epilogue 或第一个逐元素算子）的结果**不落盘 HBM**，而是留在 **Register File / Shared Memory（或 Trainium SBUF）** 中直接喂给后续算子，最终仅写出一次最终结果到 HBM。
  * 节省的 HBM 流量为每消除一个中间物化张量减少 $2 M N b$（1 次写 + 1 次读）。对于 $K$ 个纯内存受限的逐元素算子链：
    $$\text{HBM 流量压缩比} = \frac{2K \cdot M N b}{2 \cdot M N b} = K\times \implies \text{Roofline 理论加速比} \approx K\times$$
  * **特例（Online Tiling Fusion，如 FlashAttention）**：对于 `QK^T -> Softmax -> @V` 这种包含全局归约（行 `max` 与行 `sum`）的生产者—消费者链，通过分块增量更新（Online Softmax）将 $N \times N$ 注意力矩阵完全消除于片上 SRAM 中，把 HBM 访存从 $O(N^2)$ 降至 $O(N d)$。

#### （2）横向融合（Horizontal / Sibling Fusion）
当多个无相互依赖的并行算子共享同一个输入张量 $X$，或单个算子规模太小无法填满 GPU 所有 SM 时：
* **典型案例**：Transformer 中的 `Q = X W_Q`、`K = X W_K`、`V = X W_V`（共享输入 $X \in \mathbb{R}^{B \cdot S \times D}$），或并行分支中的多个小逐元素算子。
* **融合收益**：
  1. **输入复用**：将三个独立的矩阵乘合并为一次 `QKV = X [W_Q, W_K, W_V]`，输入激活 $X$ 从 HBM **读取 3 次降为 1 次**（节省 $2 \cdot B S D b$ 字节）；
  2. **消除 Kernel Launch 延迟与 Wave Quantization（尾波效应）**：合并为一个更大的 Grid，提高 SM 占用率，避免多个小 Kernel 串行排队时 GPU 处于半空闲状态。

#### （3）图级优化 vs 核级优化的分工边界

| 优化层级 | 典型代表 | 优化视角与输入表示 | 核心变换手段 |
| :--- | :--- | :--- | :--- |
| **图级优化（Graph-Level）** | PyTorch FX / AOTAutograd、TVM Relay/Relax、XLA HLO | 全局计算图 DAG（算子为节点、张量为边） | 算子融合决策（纵向/横向融合分组）、常量折叠、死代码消除（DCE）、代数化简（如 Conv+BN 吸收）、全局内存布局选择（NCHW vs NHWC）与张量生命周期内存复用 |
| **核级优化（Kernel-Level）** | Halide Schedule、TVM TIR/MetaSchedule、Triton、CUTLASS/CuTe | 单个（或已融合的）算子内部的多重循环嵌套与片上硬件层级 | Tile 分块尺寸、循环重排（`reorder`）、片上内存缓存（Shared Memory/SBUF）、双缓冲异步预取、SIMD/Warp 向量化、寄存器分块与 Bank Conflict 消除 |

---

## 3. Halide / TVM 调度解耦与 `compute_at` 黄金三角权衡

### 3.1 为什么手写底层代码不可持续？拆解 Slide 22 的 SSE 黑魔法

回头细看 Slide 22 展示的手写 C++ SSE `fast_blur` 实现：

![Slide 22：四核提速 10 倍的手工 SSE C++ 代码——四种优化全部硬编码纠缠在 30 行嵌套指针运算中](/assets/images/aiperfoptimization_s22.png)

工程师为了榨干 CPU 性能，在代码里埋入了大量高度脆弱的微架构假设：
* **定点乘法代替除法**：`__m128i one_third = _mm_set1_epi16(21846);` 配合 `_mm_mulhi_epi16(sum, one_third)` 利用的是 $\left\lfloor \frac{\text{sum} \cdot 21846}{2^{16}} \right\rfloor \approx \frac{\text{sum}}{3}$（因为 $65536 / 3 = 21845.33$），这强绑定于 `uint16_t` 位宽且隐含不溢出前提；
* **对齐与非对齐向量加载混用**：`inPtr - 1` 与 `inPtr + 1` 跨越 16 字节边界，被迫调用 `_mm_loadu_si128`（unaligned），而 `inPtr` 假定对齐调用 `_mm_load_si128`（aligned）——一旦图像宽度或 Tile 起点不是 8 像素对齐就会触发段错误（SegFault）；
* **零可移植性**：想迁移到 AVX2（256-bit，16 路 `int16`）或 ARM NEON 或 NVIDIA GPU，几乎所有内层代码都要重写。

Halide 用 **2 行声明式算法 + 2 行调度** 彻底拆解了这团乱麻：
```cpp
// Algorithm (What to compute)
blurx(x, y) = (in(x-1, y) + in(x, y) + in(x+1, y)) / 3.0f;
out(x, y)   = (blurx(x, y-1) + blurx(x, y) + blurx(x, y+1)) / 3.0f;

// Schedule (How to execute)
out.tile(x, y, xi, yi, 256, 32).vectorize(xi, 8).parallel(y);
blurx.compute_at(out, x).vectorize(x, 8);
```

### 3.2 `compute_at` 的黄金三角权衡（Locality vs Parallelism vs Recomputation）

在所有调度原语中，决定生产者 `blurx` 与消费者 `out` 之间耦合粒度的 `compute_at` / `compute_root` / `store_at` 是最核心的杠杆。它受制于并行计算中一个无法同时取极值的**黄金三角权衡**：

```text
                    [ 局部性 Locality ]
                 (片上缓冲区尺寸小、零 DRAM 溢出)
                        /\
                       /  \
      compute_at(xi)  /    \  store_at(y) + compute_at(yi)
      (极小缓冲,       /      \  (滑动循环缓冲区: 零重算 + 高局部性,
       严重重算)      /   ★    \   但跨行存在串行状态依赖, 限制并行!)
                    /compute_at\
                   /  (out, x)  \
                  / (256x32 Tile)\
                 /________________\
 [ 无冗余计算 Zero Recomputation ] ---- [ 高并行度 Parallelism ]
                     compute_root()
                (零重算 + 独立并行, 但整图溢出 DRAM!)
```

下面通过三种循环嵌套树（Slides 31–33）外加经典的“滑动窗口（`store_at` + `compute_at`）”，对 $1024 \times 1024$ `float32` 图像（Tile $T_x = 256, T_y = 32$）做精确的硬件定量对比：

```text
(1) compute_root()          (2) compute_at(out, xi)       (3) compute_at(out, x)
<root>                      <root>                        <root>
 ├─ Alloc blurx(1024,1026)   ├─ out_y (parallel)           ├─ out_y (parallel, 32 tiles)
 ├─ blurx_y -> blurx_x       │  └─ out_x                   │  └─ out_x (4 tiles)
 └─ out_y   -> out_x         │     └─ out_yi               │     ├─ Alloc blurx(256, 34)
                             │        └─ out_xi            │     ├─ blurx_yi(0..34) -> xi
                             │           ├─ Alloc (1,3)    │     └─ out_yi(0..32)   -> xi
                             │           ├─ blurx_y(0..3)
                             │           └─ out(xi,yi)
```

| 调度策略 | `blurx` 缓冲区尺寸（单线程） | 总工作量（MACs） | 冗余重算率 | DRAM 访存量（`float32`） | 线程并行度与局限 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`blurx.compute_root()`**（Slide 31） | $1024 \times 1026 \times 4\text{ B} \approx \mathbf{4.01\text{ MB}}$（溢出 L1/L2） | $6WH$ | **$0\%$** | $16WH\text{ B}$（含 `blurx` 写+读） | 两阶段各自拥有最大 $H$ 行并行度，但全局屏障同步且内存墙严重 |
| **`blurx.compute_at(out, xi)`**（Slide 32，等价于内联） | $1 \times 3 \times 4\text{ B} = \mathbf{12\text{ B}}$（纯寄存器） | $(3 \times 3 + 3)WH = \mathbf{12WH}$ | **$+100\%$** | **$8WH\text{ B}$**（固有下界） | 完全独立并行，但计算量翻倍（甚至比 2D Blur 更差） |
| **`blurx.compute_at(out, x)`**（Slides 33–34，Tile $256 \times 32$） | $256 \times 34 \times 4\text{ B} = \mathbf{34\text{ KB}}$（稳居 L1/L2） | $\left(3 \cdot \frac{34}{32} + 3\right)WH = \mathbf{6.1875WH}$ | **仅 $+3.125\%$** | **$8WH\text{ B}$**（固有下界） | 外层 `y` 有 $1024/32 = 32$ 个独立并行条带，内层 8-wide SIMD 满载 |
| **`store_at(out, y)` + `compute_at(out, yi)`**（滑动行缓冲扩展） | $1024 \times 3 \times 4\text{ B} = \mathbf{12\text{ KB}}$（环形缓冲） | $6.1875WH$（仅跨线程块边界重算 2 行） | **$+3.125\%$**（若单线程则 $0\%$） | **$8WH\text{ B}$** | 块内 `yi` 存在跨迭代状态复用，无法在块内沿 `yi` 再做并行，但块间仍可沿 `y` 并行 |

> **工程细节提醒（Slide 34 的 `258 x 34` 边界现象）**：如果下游需要水平和垂直双向 Halo（或因向量对齐填充），Tile 宽度变为 $256 + 2 = 258$，不能被 SIMD 宽度 $8$ 整除。手写 intrinsics 必须手写繁琐的标量尾循环（epilogue）或掩码加载（masked load），极易写错越界；而 Halide 编译器能够根据依赖域推导自动生成安全的边界条件代码。

### 3.3 Halide 与 TVM 核心调度原语工程速查表

Halide 的调度原语体系被 TVM（`te.Schedule` / `TIR Schedule`）完整继承并扩展至 GPU Shared Memory 与 Tensor Core 领域：

| 调度原语 | 语义与循环变换机制 | 目标硬件优化目的 |
| :--- | :--- | :--- |
| **`split(var, factor)`** | 将循环 `var` 拆分为外层 `outer` 与步长为 `factor` 的内层 `inner` | 为分块缓存（Blocking）、向量化与 GPU Block/Thread 绑定提供粒度 |
| **`reorder(v1, v2, ...)`** | 改变多重循环嵌套的内外顺序 | 优化空间局部性（使最内层步长为 1，实现连续 Cache Line / GPU 合并访存） |
| **`tile(x, y, xi, yi, Tx, Ty)`** | 对两维执行 `split` 后再 `reorder` 为 `(y, x, yi, xi)` | 二维 Cache Blocking，最大化二维 Stencil / GEMM 数据复用 |
| **`fuse(v1, v2)`** | 将相邻两层循环合并为一维循环（迭代次数为乘积） | 增大单层并行迭代数，以便映射到更多 CPU 线程或 GPU Grid/Block |
| **`unroll(var)`** | 编译期展开循环体 | 消除循环控制分支与索引计算开销，暴露指令级并行（ILP）与寄存器复用 |
| **`vectorize(var, width)`** | 将最内层循环映射为宽度 `width` 的 SIMD 向量指令 | 利用 CPU SSE/AVX2/AVX-512/NEON 数据级并行 |
| **`parallel(var)`** / **`bind(var, blockIdx.x)`** | 将循环迭代分配给多核线程池（CPU）或线程块/线程（GPU） | 开发多核/多 SM 级粗粒度并行 |
| **`compute_at(consumer, level)`** | 将生产者计算循环嵌入消费者指定循环层 `level` 内部（并自动推导所需最小域边界） | 控制生产者—消费者融合粒度，平衡片上局部性与冗余重算 |
| **`compute_root()`** | 将生产者置于全局最外层独立求值 | 彻底消除重算，适用于高扇出或计算极其昂贵的共享前置阶段 |
| **`store_at(consumer, level)`** | 将生产者的存储分配放在较外层 `level`，而计算放在更内层 | 实现滑动窗口循环缓冲区，以极小片上内存换取零重算 |

---

## 4. 搜索空间组合爆炸与学习代价模型（Learned Cost Model）

为什么 Google 有 80 多名 Halide 算法开发者，却只有寥寥数人被信任写调度（Slide 38）？因为一旦 DAG 规模从 2 个函数增长到 30～2000 个函数（Slide 26），人类大脑已无法在脑中模拟多级缓存容量、寄存器溢出与重算摊销的耦合效应。

### 4.1 调度空间的组合规模估算

假设一个计算图 DAG 包含 $N$ 个函数节点。在 Adams et al. (SIGGRAPH 2019) 的反向构造模型中（Slide 39），从输出节点倒序处理每个节点 $i \in \{1, \dots, N\}$：
* **放置决策（`compute_at` / `compute_root` / `inline`）**：节点 $i$ 可嵌入已调度循环树中的任意合法公共祖先循环层（设为 $L_i$ 种选择，随深度增加常为 $5 \sim 20$ 种）；
* **分块与循环参数决策（Tile sizes + 向量化/并行轴）**：即便只从 2 的幂次等离散集合中选择二维/三维 Tile 尺寸，每个节点仍有 $|T_i| \approx 10 \sim 50$ 种组合。

因此整个 DAG 的合法调度空间规模约为：
$$|\mathcal{S}| \approx \prod_{i=1}^{N} \left(L_i \cdot |T_i|\right)$$
即便对于一个中等规模的 $N = 20$ 节点管线（例如相机 RAW 处理），取 $L_i \cdot |T_i| \approx 50$，总空间即达到 $50^{20} \approx 9.5 \times 10^{33}$！显然，逐一编译并在硬件上实测（单次编译+运行耗时约 $0.1 \sim 2\text{ s}$）完全不可行。

### 4.2 束搜索（Beam Search）+ 轻量级混合学习代价模型

Adams 2019 给出了兼顾速度与精度的经典范式（Slides 40–41）：

1. **反向增量束搜索（Beam Search）**：
   * 在搜索树的第 $k$ 层（已调度 $k$ 个节点），仅保留代价估计排名前 $B$（Beam Width，例如 $B = 32$）的部分调度状态，对其展开下一个节点的候选分支，再剪枝保留前 $B$ 个，避免指数爆炸。
2. **微秒级学习代价模型（MLP + 结构化硬件先验）**：
   * 直接用黑盒神经网络回归运行时间往往在未见过的图像尺寸或大循环次数上泛化极差；
   * Halide 自动调度器的关键创新（Slide 41 脚注）是**混合建模（Hybrid Cost Model）**：先对候选部分调度提取数十维硬件相关特征（如工作集字节数、Cache Line 跨步数、SIMD 向量数、并行任务数、冗余计算比、内存分配次数），再通过一个小型 MLP 预测 **27 个权重系数**，代入手工构建的物理代价公式（将计算代价、内存层级访存代价与并行开销按结构化形式求和）。
   * **吞吐量**：单次评估仅需几十微秒，实测可在 **166 秒内评估 140 万个候选调度**（平均约 $118\ \mu\text{s}$/个，含特征提取与树搜索开销）。
   * **训练数据生成**：无需依赖稀缺的真实业务程序，而是自动合成海量**随机 Halide DAG 程序**，对其采样多种调度并真机编译执行以获取真实耗时标签。

> **与 TVM AutoTVM / Ansor / MetaSchedule 的对比**：TVM 生态同样遵循“搜索空间构造 + 学习代价模型 + 进化搜索/束搜索”范式（常用 XGBoost 或基于循环特征的 MLP/Attention 模型），且在训练损失函数上高度强调**排序损失（Pairwise Ranking Loss / LambdaRank）**：对于自动调度器而言，把一个 $1.2\text{ ms}$ 的内核精准预测成 $1.21\text{ ms}$ 并不重要，真正决定最终性能的是**能否正确判断候选调度 A 严格快于候选调度 B**。

### 4.3 深度解读 Slide 43：自动调度器 vs 人类专家的边界

![Slide 43：Mullapudi 2016 自动调度器与两位人类专家（Dillon、Andrew）在三项任务上的吞吐量—时间演化曲线](/assets/images/aiperfoptimization_s43.png)

观察 Slide 43 三张曲线可以提炼出极具实战价值的工程规律：
1. **复杂多阶段长管线（Non-local means denoising、Lens blur）**：函数依赖交织、缓存容量平衡极难靠人脑心算，自动调度器在几秒到几分钟内就能找到人类专家耗时 50～120 分钟都难以超越的帕累托最优点；
2. **特定算子的非线性突破（Max filter 中 Andrew 25 分钟后实现 $2\times$ 反超）**：自动调度器受限于**固定的调度原语模板空间**（如规则分块、标准缓存放置），而顶尖人类专家可以发掘**超出标准调度空间的微架构/算法级洞见**（例如针对滑动窗口最大值利用单调队列/Van Herk–Gil–Werman 分解降低每像素比较次数，或手工构造特殊的寄存器轮转复用）。这恰恰解释了为什么下一代系统开始引入具备推理与代码改写能力的 LLM Agent！

---

## 5. 现代 AI 编译器降级流水线与 LLM Agentic 性能优化闭环

### 5.1 从 PyTorch 到硬件指令：现代 AI 编译器降级全景图

将本讲的 Halide、TVM 思想与现代深度学习编译栈（`torch.compile` / TorchInductor、Triton、CUTLASS/CuTe、TileLang）放在同一张架构图下，可以清晰看到所有优化技术如何层层衔接：

```text
+-------------------------------------------------------------------------+
|  前端声明式程序 (High-Level Declarative Algorithm)                      |
|  PyTorch nn.Module / Halide Func DAG / TVM Relax                        |
+------------------------------------+------------------------------------+
                                     | 1. 计算图捕获 (TorchDynamo / FX Graph)
                                     v
+-------------------------------------------------------------------------+
|  图级优化 (Graph-Level Optimization)                                    |
|  - 纵向算子融合 (Linear+Bias+GELU / Softmax 融合组划分)                  |
|  - 横向算子融合 (QKV 合并 / 并行小算子聚合)                              |
|  - 布局变换、公共子表达式消除 (CSE)、激活重计算 (Checkpoint)             |
+------------------------------------+------------------------------------+
                                     | 2. 调度与核级降级 (Lowering)
             +-----------------------+-----------------------+
             v                       v                       v
  +---------------------+ +---------------------+ +---------------------+
  | TorchInductor       | | Halide / TVM        | | CUTLASS / CuTe /    |
  | -> Triton Kernel    | | Schedule + Autosch. | | TileLang / NKI      |
  | (Tile 级隐式并行,    | | (split/tile/reorder | | (显式张量布局、     |
  |  自动 Coalescing/   | |  compute_at + MLP   | |  TMA 异步搬运、     |
  |  Shared Mem 调度)   | |  Cost Model Search) | |  WGMMA / 脉动阵列)   |
  +----------+----------+ +----------+----------+ +----------+----------+
             |                       |                       |
             +-----------------------+-----------------------+
                                     | 3. 后端代码生成 (LLVM / NVVM / MLIR)
                                     v
+-------------------------------------------------------------------------+
|  目标指令集与硬件执行 (PTX -> SASS on H100 / AVX-512 on CPU / Neuron)    |
+------------------------------------+------------------------------------+
                                     | 4. 硬件性能计数器反馈 (NCU / Profiler)
                                     v
+-------------------------------------------------------------------------+
|  [前沿闭环] LLM Optimization Agent (Reflection / DB / Prompt Opt / Search)|
|  读取 Profiling (SM util, DRAM util, L2 hit) -> 定位瓶颈 -> 改写 DSL/CUDA|
+-------------------------------------------------------------------------+
```

### 5.2 实战剖析 Slide 46：根据 H100 Profiling 数据做精准瓶颈反思

在 Slide 46 的 LLM 反思闭环中，Profiler 对生成的一段初始 CUDA 代码在 H100 上给出了极具代表性的真实诊断数据：
* `Correct: Y`
* `Timing: 32 ms`
* `SM util: 42%`（计算单元吞吐利用率偏低）
* `DRAM util: 89%`（HBM 显存带宽接近饱和！）
* `L2 cache hit rate: 68%`

**一个合格的 CS149 工程师（以及优秀的 LLM Reflection Agent）应如何推理这份报告？**
1. **瓶颈定性**：`DRAM util = 89%` 而 `SM util = 42%`，这是教科书级别的 **HBM Memory Bandwidth-Bound（显存带宽受限）** 特征——计算单元有一半以上时间在等待数据从 HBM 抵达。
2. **根因假设排查**：
   * 是否存在**未融合的中间张量**反复读写 HBM？（应执行纵向算子融合，将中间结果驻留在寄存器/Shared Memory）；
   * 是否存在**片上复用不足**，导致同样的数据在 `L2` 被频繁驱逐（命中率仅 $68\%$）并多次回源 HBM？（应引入或增大 Shared Memory Tile 分块，或调整 Grid Swizzling 改善 L2 空间局部性）；
   * 是否存在**非合并访存（Uncoalesced Global Memory Access）**或向量加载宽度不足（未使用 `float4` / 128-bit LDG.128）导致有效带宽浪费？
3. **定向代码改写**：基于上述诊断，LLM 不再盲目随机改代码，而是有针对性地实施“算子融合 + Shared Memory 分块 + `float4` 向量化加载 + 异步拷贝（`cp.async` / TMA）”，随后再次运行 Profiler 验证 `DRAM util` 下降或有效算术强度上升、总耗时 `Timing` 缩短。

### 5.3 四种 LLM Agent 自进化路线的系统权衡（Slides 48–54）

| 演进路线 | 核心机制 | 主要优势 | 工程瓶颈与适用场景 |
| :--- | :--- | :--- | :--- |
| **DSL 降维赋能（Slide 48）** | 让 LLM 生成 **Triton / CuTe / TileLang** 而非裸 CUDA | 屏蔽底层线程同步、Bank Conflict 与越界细节，显著降低幻觉与 Bug 率 | 新兴 DSL 预训练语料稀缺，短期需靠 Few-Shot 或文档检索补齐 |
| **Idea 1：经验微调（Slide 50）** | 用大量“问题—优化轨迹—性能提升”数据 SFT/RL 微调专用模型 | 将硬件直觉内化进模型权重，推理时延迟低、Token 开销小 | 需要大规模高质量评测沙箱与高昂训练算力 |
| **Idea 2：范例轨迹库检索（Slides 51–52）** | 存储优秀 Kernel（如 ThunderKittens/CuTe）及**完整优化决策序列**，遇新题检索复用 | 无需更新权重即可持续自进化，冷门硬件/DSA 泛化能力强（Slide 52 显著提升解题数） | 依赖检索相关性；若新算子与历史模式差异过大，泛化受限 |
| **Idea 3：Prompt Optimizer（Slide 53）** | 汇总多轮优化轨迹，提炼硬件规律与避坑原则反写进系统 Prompt | 沉淀出人类可读、可审计的通用性能工程法则，跨任务迁移好 | Prompt 长度与上下文窗口受限，难以承载极细粒度的微架构数值参数 |
| **Idea 4：搜索 + LLM 混合（Slide 54）** | LLM 负责高层算法重构、融合策略与新模板生成；Autotuner（束搜索/进化搜索）负责精细 Tile 与超参穷举 | 结合 LLM 的“跳出模板创新能力”与编译器的“微秒级海量数值搜索能力”，产出 SOTA 性能 | 编译/搜索 Token 与 GPU 实测成本极高，适合高频热点核心算子（如 FlashAttention、主流 GEMM） |

<div class="callout" markdown="1">
**终极思考（Slide 55 的开放辩论）**：
“真正决定成败的价值，究竟在于 **DSL 抽象设计**，还是在于 **LLM Agent**？”
从系统演进史看，两者并非零和博弈，而是**乘数关系**：没有 Halide/Triton/CuTe/TileLang 这类良构 DSL 提供的抽象边界与安全不变量，LLM 在原始 PTX/CUDA 空间里极易陷入正确性泥潭；而没有 LLM Agent 的跨层语义推理与反思能力，传统静态自动调度器又难以突破预设调度模板的上限。未来的高性能 AI 系统架构师，既要精通硬件微架构与 Roofline 分析，更要善于**设计能同时被编译器和 AI Agent 高效驾驭的编程抽象**。
</div>

---

## 6. 深度推导与工程自测题

{% details 自测题 1：Halide 二维分块 `compute_at` 的精确重算率、L1 缓存边界与算术强度推导 %}
**题目**：
考虑一幅 $W = 4096, H = 4096$ 的 `float32` 图像，执行两遍 $5 \times 5$ 可分离高斯模糊（Pass 1 为 $1 \times 5$ 水平滤波 `blurx`，Pass 2 为 $5 \times 1$ 垂直滤波 `blury`）。
采用 Halide 调度：`blury.tile(x, y, xi, yi, Tx, Ty)` 且 `blurx.compute_at(blury, x)`。
1. 推导 `blurx` 在每个 Tile 内需要分配的缓冲区大小（字节）以及整幅图像的总乘加工作量（MACs）和冗余重算率；
2. 若单个 CPU 核心的 L1 数据缓存容量为 $32\text{ KB}$，为确保 `blurx` 临时缓冲区（加上少量活跃输入/输出行，保留 $24\text{ KB}$ 给 `blurx`）完全驻留 L1 Cache，同时将冗余重算率严格控制在 $10\%$ 以内，固定 $T_x = 128$ 时，$T_y$ 应满足什么取值范围？是否存在可行解？
3. 若进一步改用 `blurx.store_at(blury, y).compute_at(blury, yi)`（按行滑动缓冲），缓冲区大小和重算率会发生什么变化？

**解答与推导**：
1. **缓冲区大小与重算率公式**：
   * `blury` 计算一个 $T_x \times T_y$ 的 Tile 时，因垂直滤波核宽为 $5$（半径为 $2$，上下各需多 $2$ 行），所需 `blurx` 区域为 $T_x \times (T_y + 4)$。
   * 缓冲区字节数（`float32` 为 $4\text{ B}$）：
     $$S_{\text{buf}}(T_x, T_y) = 4 \cdot T_x \cdot (T_y + 4)\ \text{Bytes}$$
   * 每产出 $T_x \cdot T_y$ 个输出像素：Pass 1 计算 $T_x(T_y + 4)$ 个 `blurx` 像素（每个 $5$ 次 MAC），Pass 2 计算 $T_x T_y$ 个 `blury` 像素（每个 $5$ 次 MAC）。整图总工作量为：
     $$W_{\text{total}} = \frac{5 T_x (T_y + 4) + 5 T_x T_y}{T_x T_y} WH = \left(10 + \frac{20}{T_y}\right) WH\ \text{MACs}$$
   * 对比无重算理论下界 $10 WH$，**相对冗余重算率**为：
     $$r = \frac{20 / T_y}{10} = \frac{2}{T_y}$$

2. **L1 缓存与重算率联合约束求解（$T_x = 128$）**：
   * 重算率约束：$r = \frac{2}{T_y} \le 0.10 \implies T_y \ge 20$。
   * L1 缓存约束：$4 \times 128 \times (T_y + 4) \le 24 \times 1024 = 24576\ \text{B}$，即：
     $$512 (T_y + 4) \le 24576 \implies T_y + 4 \le 48 \implies T_y \le 44$$
   * **可行解存在**：$20 \le T_y \le 44$。工程上通常选取 2 的幂次 **$T_y = 32$**：此时缓冲区为 $4 \times 128 \times 36 = 18.432\text{ KB}$（安全驻留 $32\text{ KB}$ L1 Cache），重算率仅为 $2/32 = 6.25\%$，总工作量 $10.625 WH$ MACs，且 $H = 4096$ 可被 $32$ 整除（$128$ 个并行条带，无尾块）。

3. **改用 `store_at(blury, y).compute_at(blury, yi)` 滑动窗口**：
   * 在每个并行行条带 `y`（高 $T_y$）内部，分配一个尺寸为 $T_x \times 5$（或者按整行宽 $W \times 5$，若 `store_at` 置于 `x` 则仅需 $T_x \times 5$）的循环缓冲区（Ring Buffer）。以置于 `x` 为例：缓冲区降至仅 $4 \times 128 \times 5 = 2.56\text{ KB}$（远小于 $18.4\text{ KB}$），此时你可以大幅拉大 $T_y$（例如 $T_y = 128$ 甚至 $256$），将跨线程块边界的重算率压缩至 $2/256 = 0.78\%$，同时依然保持极低的 L1 占用！代价是每个 Tile 内部循环逻辑略复杂（取模寻址）且块内 `yi` 必须串行推进。
{% enddetails %}

{% details 自测题 2：GPU 上纵向算子融合的精确 HBM 流量节省与 Roofline 加速比计算 %}
**题目**：
在 NVIDIA H100 SXM GPU（FP16/BF16 Tensor Core 峰值算力 $989\text{ TFLOP/s}$，HBM3 带宽 $3.35\text{ TB/s}$）上，有一个 Transformer MLP 尾部逐元素算子链，输入张量形状均为 $M \times N = 8192 \times 16384$，数据类型为 `BF16`（$2\text{ B}$）：
1. `T1 = X + Bias`（`Bias` 长度为 $N$，广播相加，1 FLOP/elem）
2. `T2 = GELU(T1)`（近似计为 8 FLOPs/elem）
3. `T3 = T2 * Gate`（`Gate` 形状为 $M \times N$，1 FLOP/elem）
4. `Y = T3 + Residual`（`Residual` 形状为 $M \times N$，1 FLOP/elem）

忽略 `Bias` 的极小带宽开销：
1. 分别计算 **未融合（Eager 4 个独立 Kernel）** 与 **TorchInductor/Triton 纵向融合为 1 个 Kernel** 的 HBM 总访存字节数、算术强度（FLOP/Byte）；
2. 根据 H100 的 Roofline 拐点判断两者是 Compute-Bound 还是 Memory-Bound，并估算融合带来的理论加速比。

**解答与推导**：
* 单张张量体积：$V = M \times N \times 2\text{ B} = 8192 \times 16384 \times 2 = 268{,}435{,}456\text{ B} = 256\text{ MiB} \approx 0.2684\text{ GB}$。
* 总计算量：每个元素共 $1 + 8 + 1 + 1 = 11\text{ FLOPs}$，全张量总计算量为：
  $$F = 11 \times 8192 \times 16384 \approx 1.476 \times 10^{12}\text{ FLOPs} = 1.476\text{ TFLOPs}$$

1. **HBM 流量与算术强度**：
   * **未融合（4 个独立 Kernel）**：
     * Kernel 1（`+Bias`）：读 `X`，写 `T1` $\rightarrow 2V$；
     * Kernel 2（`GELU`）：读 `T1`，写 `T2` $\rightarrow 2V$；
     * Kernel 3（`*Gate`）：读 `T2`、`Gate`，写 `T3` $\rightarrow 3V$；
     * Kernel 4（`+Residual`）：读 `T3`、`Residual`，写 `Y` $\rightarrow 3V$；
     * 总 HBM 流量：$B_{\text{unfused}} = (2 + 2 + 3 + 3)V = 10V = 2.684\text{ GB}$。
     * 算术强度：$\text{AI}_{\text{unfused}} = \frac{11\text{ FLOPs}}{10 \times 2\text{ B}} = 0.55\ \text{FLOP/Byte}$。
   * **纵向融合（1 个 Triton/Inductor Kernel）**：
     * 仅需从 HBM 读 `X`、`Gate`、`Residual`（共 $3V$），中间值 `T1, T2, T3` 全程驻留在线程寄存器中，最后写出 `Y`（$1V$）。
     * 总 HBM 流量：$B_{\text{fused}} = 4V = 1.074\text{ GB}$（**节省了 $6V = 60\%$ 的 HBM 流量**）。
     * 算术强度：$\text{AI}_{\text{fused}} = \frac{11\text{ FLOPs}}{4 \times 2\text{ B}} = 1.375\ \text{FLOP/Byte}$。

2. **Roofline 判定与理论加速比**：
   * H100 FP16/BF16 的计算—带宽拐点（即便是普通 FP32/FP16 CUDA Core 约 $67\text{ TFLOP/s}$，拐点也达 $67 / 3.35 = 20\ \text{FLOP/Byte}$；Tensor Core 拐点更高达 $989 / 3.35 \approx 295\ \text{FLOP/Byte}$）。
   * 两种方案的算术强度（$0.55$ 与 $1.375$）均远低于 $20\ \text{FLOP/Byte}$，**两者均为极度 Memory-Bound**。
   * 执行时间完全由 HBM 流量决定：
     * $t_{\text{unfused}} \approx \frac{2.684\text{ GB}}{3350\text{ GB/s}} \approx 0.801\text{ ms}$（外加 4 次 Kernel Launch 开销）；
     * $t_{\text{fused}} \approx \frac{1.074\text{ GB}}{3350\text{ GB/s}} \approx 0.321\text{ ms}$。
   * **理论加速比**：
     $$\text{Speedup} = \frac{B_{\text{unfused}}}{B_{\text{fused}}} = \frac{10V}{4V} = \mathbf{2.5\times}$$
   * 若进一步将此融合链作为前驱 `GEMM` 的 Epilogue 融合，还可再省去 `X` 的写回与重读（再省 $2V$），实现更大收益。
{% enddetails %}

{% details 自测题 3：诊断自动调度器代价模型与 LLM Agent 反思迭代策略 %}
**题目**：
某团队尝试在 H100 上自动优化一个包含 15 个算子的自定义视觉+注意力混合网络。他们对比了两种系统方案：
* **方案 A（纯传统 Halide/TVM 风格自动调度器）**：使用 MLP 代价模型配合束搜索优化现有算子图；
* **方案 B（LLM Reflection Agent，直接生成裸 CUDA 代码）**：采用 Slide 46 的 `生成 -> Profile -> 反思` 闭环，首轮 Profile 给出：`Correct: Y, Timing: 18.4 ms, SM util: 28%, DRAM util: 92%, L2 hit rate: 41%`。

请回答：
1. 根据方案 B 首轮的 Profiling 数据，指出至少两个明确的硬件瓶颈原因，并写出下一轮 Reflection 应当执行的两个具体改写动作；
2. 为什么在实际生产中，直接让方案 B 生成裸 CUDA 往往在复杂 Kernel 上失败率高？若改用 **Triton / CuTe + 范例轨迹库 + 混合自动调优（Idea 2 + Idea 4）**，各自解决了什么核心痛点？

**解答与推导**：
1. **Profiling 瓶颈诊断与定向改写**：
   * **瓶颈 1（严重显存带宽饱和）**：`DRAM util = 92%` 远高于 `SM util = 28%`，说明程序处于严重的 Memory-Bound 状态，SM 大量周期因等待访存而停顿。
   * **瓶颈 2（缓存复用失效 / 非合并访存）**：`L2 hit rate = 41%` 极低，表明存在大量跨步（Strided）访存、未对齐加载，或者缺乏 Shared Memory 分块导致相同数据被反复驱逐并重读 HBM，亦或存在多余中间结果频繁落盘。
   * **下一轮 Reflection 定向改写动作**：
     1. 将相邻逐元素/归一化阶段融合进同一 Kernel，并引入 **Shared Memory Tile 分块**提高片上数据复用率（先消除多余 HBM 往返，再提升有效 L2/SMEM 命中率）；
     2. 检查最内层线程索引（`threadIdx.x`）是否映射到内存最内层连续维度，强制实现 **128-bit 向量化合并访存（`float4` / `int4`）**，必要时调整 Shared Memory 布局并加入 Padding 消除 Bank Conflict。

2. **裸 CUDA 生成的缺陷与混合方案价值**：
   * **裸 CUDA 的失败根源**：裸 CUDA 暴露了过多极易出错的底层状态——线程越界条件、Warp Shuffle/Shared Memory 同步屏障（`__syncthreads()` 放进条件分支导致死锁）、寄存器溢出到 Local Memory、Bank Conflict 以及异步流水线双缓冲索引错位。LLM 在长上下文下极易产生细微幻觉，导致要么结果错误（`Correct: N`），要么陷入局部性能低谷。
   * **Triton / CuTe（DSL 降维）**：将编程粒度提升到 Tile/张量原语层级，由编译器自动保证合并访存、Shared Memory 分配与同步安全，大幅压缩出错空间；
   * **范例轨迹库（Idea 2，如 ThunderKittens / CuTe 经验库）**：解决新兴 DSL 预训练语料不足的问题，并且检索“优化决策序列”能让 LLM 学会从瓶颈指标到特定改写动作的因果路径；
   * **混合自动调优（Idea 4）**：LLM 擅长高层结构决策（例如决定如何把 Attention 与自定义偏置做 Online Tiling 融合），但不擅长精确估算 `BLOCK_M=64/128`、`num_warps=4/8`、`num_stages=2/3/4` 哪组数值在 H100 上最不溢出寄存器；把结构生成交给 LLM、把离散超参与 Tile 尺寸交给 Autotuner/束搜索，正好形成能力互补。
{% enddetails %}
