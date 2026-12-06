本讲围绕 **“如何将大规模 AI 应用高效映射到现代 AI 数据中心”** 展开，串联了硬件架构栈的三个关键层次：首先从高带宽内存（HBM）与**可重构数据流架构（RDA / SambaNova SN40L RDU）**出发，阐释如何通过 **Metapipelining** 与激进算子融合突破单芯片的访存与调度开销瓶颈；随后上升至**数据中心集群层面**，系统剖析 Scale-Up（节点内 NVLink/NVSwitch）与 Scale-Out（节点间 InfiniBand 胖树网络）互连层级、DGX SuperPOD 架构、核心集合通信原语（AllReduce / ReduceScatter / AllGather / All-to-All）、多维并行策略（DP / TP / PP / EP / SP / CP）以及计算-通信重叠的量化收益；最后回归硅片物理底层，剖析数据搬运的能耗壁垒、**DRAM 物理微架构与内存控制器调度机制**，以及面向未来的 **HBM4 定制逻辑底层（Custom Logic Die）** 演进方向。

---

## 1. 本讲主题：面向深度神经网络的专用硬件与编程模型（Slides 1–2）

本讲从两个核心问题切入：**如何为深度神经网络（DNN）设计专用硬件？** 以及 **如何对这些专用硬件进行高效编程？** 现代主流 AI 加速器呈现出三条典型技术路线：

- **Google TPU**：针对稠密矩阵乘法（Dense Matrix Multiply）进行极致优化，核心计算阵列采用**脉动阵列（Systolic Array）**。
- **NVIDIA H100 与 B100 GPU**：引入了高度异步的计算与访存执行机制（Asynchronous Compute and Memory Mechanisms），虽然释放了极高硬件潜力，但也带来极高的底层编程复杂度；工程上常需要借助 **ThunderKittens** 等领域特定语言（DSL）来简化异步张量内核的开发。
- **SambaNova SN40L RDU**：采用**可重构数据流架构（Dataflow Architecture）**，其核心编程模型建立在**分块（Tiling）**、**流式传输（Streaming）**与**元流水线（Metapipelining）**之上。

---

## 2. 内存子系统快速导论与 HBM 技术演进（Slides 3–8）

### 2.1 CPU 与 GPU 内存接口的带宽鸿沟

通用处理器与 AI 加速器的首要差异体现在片外存储接口宽度上：

- **CPU**：通常通过 **64-bit 内存总线**连接常规 DRAM。
- **GPU**：通过高达 **1024-bit（每堆叠）的宽内存总线**连接高带宽内存（HBM），通过极宽并行接口实现数量级的带宽跃升。

### 2.2 3D 堆叠 DRAM：提升带宽与降低功耗的关键技术

为了在有限封装面积内同步提升带宽并降低功耗，现代加速器采用 **DRAM 芯片 3D 堆叠（3D Stacking）** 技术：

- **硅通孔（Through-Silicon Vias, TSVs）**：垂直贯穿多层 DRAM 裸片（Die），在底层逻辑层与上层 DRAM 阵列之间建立超高并行度的垂直互连。
- **基础逻辑层（Base Logic Layer）**：位于 3D 堆叠最底层，充当内存控制器，负责管理和调度来自处理器的访存请求。
- **硅中介层（Silicon Interposer）**：作为高密度、高带宽的底层硅基板互连，在 DRAM 堆叠与计算处理器之间提供短距离、超宽位宽的数据通道。

该方向的代表性工业标准包括 Micron/Intel 的 **Hybrid Memory Cube（HMC）** 以及已成为 GPU/AI 芯片事实标准的 **High-Bandwidth Memory（HBM，单堆叠提供 1024-bit 位宽接口）**。

### 2.3 HBM 的三大核心优势与 GPU 采纳演进

HBM 相比传统 GDDR/DDR 具备三项决定性优势：**更高的带宽（More Bandwidth）**、**更高的能效（High Power Efficiency）** 以及 **更小的物理封装尺寸（Small Form Factor）**。GPU 历代产品持续扩大 HBM 堆叠数量与总位宽：

| GPU 型号（年份） | HBM 代际与堆叠配置 | 总内存接口位宽 | 峰值内存带宽 | 总显存容量 |
| :--- | :--- | :--- | :--- | :--- |
| **AMD Radeon Fury（2015）** | 4 颗 HBM 堆叠 × 1024-bit/堆叠 | 4096-bit | 512 GB/s | — |
| **NVIDIA P100（2016）** | 4 颗 HBM2 堆叠 × 1024-bit/堆叠 | 4096-bit | 720 GB/s | 16 GB（4 × 4 GB） |
| **NVIDIA H100（2022）** | 6 颗 HBM3 堆叠 × 1024-bit/堆叠 | 6144-bit | 3.2 TB/s | 80 GB |

随着 NVIDIA HBM 路线图的持续演进（向 HBM3e 及 HBM4 推进），单芯片带宽与容量进一步成为驱动大模型训练与推理扩展的基石。

---

## 3. 可重构数据流架构（RDA）与 SambaNova SN40L RDU（Slides 9–15）

### 3.1 数据中心视角：从 AI 计算图到数据流处理器

面对 GPU 异步编程的高复杂度，一个根本性的架构追问是：**我们能否在保持高度异步执行的同时，拥有一个更简洁的编程模型？** 答案的切入点是**以数据为中心的视角（Data-Centric View）**。

回顾 AI 模型的数学本质：任何神经网络（如由 Weights、Sample 输入，依次流经 GEMM 1、Pool、GEMM 2、SoftMax、Sum 的前向计算）天然就是一张**数据流图（Dataflow Graph）**。

2017 年在 ISCA 上提出的 **Plasticine 可重构数据流架构（Reconfigurable Dataflow Architecture, RDA）**（Prabhakar, Zhang et al., ISCA 2017）直接将 AI 模型的数据流图（即 `GEMM` 加上 `map`、`filter`、`reduce` 等**并行模式 Parallel Patterns**）空间映射到由三类基础模块构成的二维网格硬件上：

- **PCU（Pattern Compute Unit，模式计算单元）**：执行算术与矩阵运算的计算节点。
- **PMU（Pattern Memory Unit，模式存储单元）**：提供本地片上 SRAM 缓冲与灵活地址生成。
- **S（Switch，片上路由开关）**：连接 PCU 与 PMU 的可配置网格互连。

![Slide 11：从 PyTorch AI 模型计算图到 GEMM 与并行模式（map、filter、reduce、GEMM）数据流图，再到 Plasticine 可重构数据流架构（由 Switch、PMU 与 PCU 组成的空间网格）的硬件映射](/assets/images/aidatacenter_s11.png)

### 3.2 可重构数据流架构 vs 理想 AI 加速器

与传统指令驱动架构不同，RDA 在硬件层面上**没有指令流（No Instructions）**，从而彻底消除了取指与译码开销（No instruction fetch/decode overhead），并具备**极致异步性（Extreme Asynchrony）**——不再依赖顺序指令执行，计算、访存与通信三者天然解耦并发：

| 理想加速器特征（Feature） | 设计动因（Why?） | RDA 架构实现机制 |
| :--- | :--- | :--- |
| **分块张量（Tiled Tensors，如 $16\times 16$、$32\times 32$）** | 最大化 GEMM 的 TFLOPS，降低控制/指令开销 | 空间数据流原语直接面向 Tile 粒度处理 |
| **异步计算（Asynchronous Compute）** | 重叠计算与内存访问 | 空间展开的 PCU 按数据令牌触发执行 |
| **异步内存访问（Asynchronous Memory Access）** | 重叠计算与内存访问 | 专用 AGCU 与 PMU 独立生成访存流 |
| **异步片间通信（Asynchronous Chip-to-Chip Comm.）** | 同时重叠计算、访存与片间通信 | 片上网格直连片间链路，无需绕行片外 HBM |
| **计算单元间直接通信（CU-to-CU Comm.）** | 支持算子融合与流水线化 | **流式数据流（Streaming Dataflow）**，中间结果直接流过片上网络 |

### 3.3 SambaNova SN40L RDU 硬件架构规格

**SambaNova SN40L RDU（Reconfigurable Dataflow Unit）** 是 RDA 思想的商用旗舰实现，其核心规格与组件如下：

- **片上规模**：集成 **1,040 个 PCU 与 PMU**。
- **峰值算力**：**638 TFLOPS（BF16）**。
- **三级存储体系**：**520 MB 片上 SRAM**、**64 GB HBM** 以及 **1.5 TB DDR**。
- **四大核心硬件单元**：
  1. **PCU（Pattern Compute Unit）**：同时支持脉动阵列与 SIMD 计算，单单元包含 $16\times 8$ BF16 矩阵/向量计算阵列。
  2. **PMU（Pattern Memory Unit）**：每个 PMU 配备 **0.5 MB** 片上 SRAM，具备高带宽与高度灵活的地址生成能力。
  3. **S（Mesh Switches）**：片上二维网格开关，提供极高的片上互连带宽与路由灵活性。
  4. **AGCU（Address Generator and Coalescing Unit）**：地址生成与请求合并单元，充当访问片外存储（HBM / DDR）与外部 I/O 的门户。

### 3.4 基于数据并行模式的编程与空间执行

在数据流编程模型下，开发者使用可组合的计算原语——包括 `MM`（矩阵乘）、`Map`、`Zip`、`Reduce`、`Gather`、`Scatter` 等——来描述算法。以**简化版 Softmax** 为例：

1. 输入向量 $x$ 经 `Map (exp)` 计算逐元素指数得到中间向量 $m$；
2. 经 `Reduce (+)` 对 $m$ 求和得到标量归约值 $r$；
3. 将 $m$ 与 $r$ 经 `Zip (/)` 逐元素相除得到最终输出 $o$。

编译器随后依次完成五个阶段：**分块（Tiling）$\to$ 并行化（Parallelization）$\to$ 元流水化（Metapipelining）$\to$ 布局布线（Place & Route）$\to$ 代码生成（Codegen）**，实现计算在**空间与时间上的灵活调度（Spatial Execution）**。当这一流式数据流范式应用于 **Attention 算法**时，相邻算子间无需写回片外内存，通过粗粒度流水线直接实现深度的**算子融合（Kernel Fusion）**。

---

## 4. Metapipelining 与 Llama 3.1 全解码器算子融合（Slides 16–27）

### 4.1 Metapipelining 核心原理

**Metapipelining（元流水线）**是一种**层次化的粗粒度流水线（Hierarchical Coarse-Grained Pipeline）**，本质上是“流水线的流水线（A pipeline of pipelines）”，专门用于挖掘嵌套循环中的并行性：

- **循环转流式流水线**：将并行模式（循环）转换为流式流水线，在循环体内部划分出多个流水级（Pipe Stages），各流水级在空间上并行执行，从而在时间上**重叠多个循环迭代（Overlap Execution of Multiple Loop Iterations）**。
- **双缓冲机制（Double Buffers）**：相邻流水级之间的中间数据存储在双缓冲区（由 PMU 提供）中；这不仅解耦了生产者与消费者，还能有效**吸收不同流水级之间执行时间不均衡（Imbalanced Stages）**的波动。
- **分块、融合与访存重排**：Metapipelining 与 Tiling 高度契合；阶段间的 PMU 缓冲区还可用于动态改变数据访问模式（例如在流经过程中完成**矩阵转置**）；更重要的是，在传统逐元素算子融合无法直接生效的场景（如存在规约依赖或维度重排）下，Metapipelining 依然能够建立跨阶段流水并发。

### 4.2 高斯判别分析（GDA）4 级 Metapipeline 直观示例

以**高斯判别分析（Gaussian Discriminant Analysis, GDA）**的嵌套循环为例，原始并行模式代码如下：

```scala
map(N) { r =>
  row = matrix.slice(r)
  diff = map(D) { i =>
    row(i) - sub(i)
  }
  vprod = map(D, D) { (i, j) =>
    diff(i) * diff(j)
  }
  vprod
}
```

编译器将其映射为一个 **4 级 Metapipeline**：
- **Pipe 1（AGCU）**：从片外读取第 $r$ 行切片 `row` 写入 PMU 双缓冲；
- **Pipe 2（PCU）**：从 PMU 加载 `row` 与 `sub` 执行减法，将结果 `diff` 存入下一级 PMU 双缓冲；
- **Pipe 3（PCU）**：读取 `diff` 计算外积 `diff(i) * diff(j)` 得到 `vprod`，存入输出 PMU 双缓冲；
- **Pipe 4（AGCU）**：将 `vprod` 写回片外内存。

借助 PMU 的双缓冲（图中每一级中间缓冲区 `row`、`diff`、`vprod` 均拆分为双槽位），当 Pipe 4 正在写出迭代 $r=1$ 的 `vprod` 时，Pipe 3 同时计算 $r=2$，Pipe 2 计算 $r=3$，Pipe 1 预取 $r=4$，四级硬件全部满载并行。

![Slide 17：高斯判别分析（GDA）在 RDU 上的 4 级 Metapipelining 映射示意，对比单缓冲串行执行与引入 PMU 双缓冲后四个流水级（AGCU Pipe1、PCU Pipe2、PCU Pipe3、AGCU Pipe4）重叠多个迭代 r 并行执行的机制](/assets/images/aidatacenter_s17.png)

### 4.3 矩阵乘法（Matmul）Metapipeline 代码与硬件映射

下面展示完整的 C++ 风格 **Matmul Metapipeline** 编程示例（Slide 18）：将 $C[M, N] = A[M, K] \times B[K, N]$ 按外层分块 $MM=256$、内层分块 $NN=64$ 组织为两层嵌套 `METAPIPE`：

```cpp
auto format = DataFormat::kBF16;
int64_t M = args::M.getValue();
int64_t N = args::N.getValue();
int64_t K = args::K.getValue();

auto A = INPUT_REGION("A", (M, K), format);
auto B = INPUT_REGION("B", (K, N), format);
auto C = OUTPUT_REGION("C", (M, N), format);

auto MM = 256; // Tile size along M, assumes to evenly divide M
auto NN =  64; // Tile size along N, assumes to evenly divide N

auto a_tile_shape = std::vector<int64_t>({MM, K});
auto b_tile_shape = std::vector<int64_t>({K, NN});
auto c_tile_shape = std::vector<int64_t>({MM, NN});

METAPIPE(M / MM, [&]() {
  auto a_tile = LOAD_TILE(A, a_tile_shape);
  METAPIPE(N / NN, [&]() {
    auto b_tile = LOAD_TILE(B, b_tile_shape, row_par = 4);
    auto c = MAT_MUL(a_tile, b_tile);
    auto c_tile = BUFFER(c);
    STORE_TILE(C, c_tile);
  });
});
```

在数据流图与芯片物理资源映射（Slides 19–20）中：
- **Off-chip Buffer（$A, B, C$）**：经由三组 **AGCU** 与芯片内部相连。
- **On-chip Buffer（`a_tile`, `b_tile`, `c_tile`）**：分别映射到三组 **PMU** 上，其中 `a_tile` 在内层 `METAPIPE(N/NN)` 期间驻留片上被多次复用，避免重复访存。
- **并行计算阵列（`MAT_MUL`）**：配置 `row_par = 4`，映射到 4 个并行工作的 **PCU** 单元，持续消费 `a_tile` 与 `b_tile` 并将结果流向 `c_tile` PMU，再由出口 AGCU 写回片外 $C$。

### 4.4 FlashAttention Metapipeline（Slide 21）

在 RDU 上，**FlashAttention** 被直接映射为一条跨多组 PMU 与 PCU 的空间流式元流水线（`MetaPipeline = Streaming Dataflow`）：
- 将输入切分为多个分块（Tile 0 至 Tile 15），在硬件上依次串联 `QKT` $\to$ `Mask` $\to$ `Softmax` $\to$ `Dropout` $\to$ `×V` 五个计算阶段，各级之间由 PMU 作为片上流缓冲区衔接。
- 当 Tile 0 正在执行 `×V` 时，Tile 1 处于 `Dropout`，Tile 2 处于 `Softmax`，Tile 3 处于 `Mask`，Tile 4 正在计算 `QKT`。
- 整个执行过程由**令牌控制的数据流（Dataflow Execution with Token Control）**驱动，完全**不需要基于锁的同步原语（No Lock-Based Synchronization）**。

### 4.5 Llama 3.1 8B 解码器映射：GPU（TensorRT-LLM）vs RDU（Slides 22–26）

以 **Llama 3.1 8B** 为典型大模型，其完整推理计算图包含：`Embedding` $\to$ 32 层 `Decoder 0 .. Decoder 31` $\to$ `Classifier` $\to$ `Sampling`。单个 Decoder 层内部包含两条主路径：
1. **Attention 块**：`RMSNorm` $\to$ `Q/K/V GEMM`（权重 $W_q, W_k, W_v$）$\to$ `QK Matmul` $\to$ `Transpose` $\to$ `Scale` $\to$ `Maskfill` $\to$ `Softmax` $\to$ `PV Matmul` $\to$ `O GEMM`（$W_o$）$\to$ `AllReduce` $\to$ 残差相加。
2. **FFN（SwiGLU）块**：`RMSNorm` $\to$ `Gate GEMM`（$W_{\text{gate}}$）与 `Up GEMM`（$W_{\text{up}}$）$\to$ `SiLU` $\to$ `Mul` $\to$ `Down GEMM`（$W_{\text{down}}$）$\to$ `AllReduce` $\to$ 残差相加 `Add` 输出 $x_d$。

将该模型分别映射到 GPU 与 RDU，展现出截然不同的执行特征：

- **GPU 映射（TensorRT-LLM，Slide 23）**：
  - 受限于 GPU 核函数执行模型与片上缓存容量，即便引入 FlashAttention，单层 Decoder 仍需拆分为 `K1` 至 `K10` 等大量独立核函数。
  - **融合度低（Low Kernel Fusion）**、**数据局部性差（Low Data Locality）**（相邻内核间必须经由片外 HBM 读写中间激活）、**内核启动与同步开销高（High Launch and Synchronization Overheads）**。
  - 生成单个 Token 累计需要约 **800 次内核调用（~800 calls per token）**。

- **RDU 激进算子融合与 Kernel Loop（Slides 24–26）**：
  - **单核融全层（K0）**：整个 Decoder 层被融合为单个内核调用，带来极高数据局部性与零额外内核启动开销。
  - **5 倍片上 SRAM 优势**：SN40L 拥有 **520 MB** 片上 SRAM，约为 H100（~100 MB 级别片上 L2/SRAM）的 **5 倍**；数据流融合消除了数 GB 规模的片外中间结果搬运流量。
  - **跨层 Kernel Loop**：进一步将全部 32 个 Decoder 放入一个统一的硬件 Kernel Loop 中，生成单个 Token 仅需 **3 次内核调用（Embedding、All Decoders、Classifier/Sampling）**，相比 GPU 减少了 **100 倍以上**的内核启动开销。
  - **计算、访存与通信三重全重叠**：推理性能受限于 HBM 权重加载带宽，RDU 通过异步流式执行将权重加载（Weight Load）与计算（Compute）完全重叠，让 HBM 始终满载运转；同时将片间 **AllReduce** 与权重加载及计算完全重叠，且 **AllReduce 直接经由片上数据流与片间链路完成，完全不占用 HBM 容量或 HBM 带宽**。

### 4.6 专用 AI 硬件与编程模型阶段总结（Slide 27）

高效 AI 专用硬件的共性设计原则可归纳为四点：
1. **大规模矩阵计算引擎**：通常基于脉动阵列实现；
2. **定制化/可配置数据通路**：允许中间数据在处理单元之间直接流转（通过在芯片上进行空间布局来调度计算）；
3. **大容量片上存储**：为中间结果提供极速低能耗访问；
4. **最小化同步开销**：对实现高硬件利用率至关重要。

从编程复杂度维度对比：Google TPU v3 超算（1,024 颗芯片）依赖 XLA 等整图编译栈；NVIDIA H100 的底层异步计算与访存机制导致编程复杂，催生了 ThunderKittens 等新型 DSL；SambaNova SN40L 借助数据流模型与 Metapipelining 提供了更简洁的编程抽象，并将复杂的空间布局布线与调度优化交由先进编译器完成。

---

## 5. 将大规模 AI 工作负载映射到数据中心集群（Slides 28–44）

### 5.1 AI 算力跃迁与 Tensor Core 的统治地位（Slides 28–29）

现代 AI 能力的突破由**硬件算力进步（Compute）**与**算法创新（Algorithm）**共同驱动。在硬件端，过去近十年 GPU 峰值算力暴涨约 **$5\times 10^2$ 倍**，而其中绝大部分算力增长全部来自专用矩阵引擎 **Tensor Cores**——Tensor Core 占 GPU 总 TFLOPS 的比重从 2016 年的 **0%** 迅猛攀升至：
- **2018 年**：89%
- **2020 年**：94%
- **2022 年**：96%
- **2024 年**：98%

### 5.2 AI 集群规模、Scale-Up 与 Scale-Out 互连层级（Slides 30–32）

随着前沿模型规模远超单颗芯片的显存与算力极限，AI 计算已演变为由数千至数万颗加速器构成的数据中心级集群。数据中心互连严格划分为两个物理层次：

- **Scale-Up（纵向扩展 / 节点内互连）**：在单个计算节点或超节点域内，通过极高带宽、极低延迟的专有互连（如 **NVLink / NVSwitch**）将多颗 GPU 全互连构成紧耦合共享高速域。
- **Scale-Out（横向扩展 / 节点间互连）**：跨越多个计算节点与机架，采用 **InfiniBand** 或 **RoCE（RDMA over Converged Ethernet）** 组成大规模**胖树（Fat-Tree）**交换网络，实现数千节点的无阻塞或低收敛比通信。

以 **NVIDIA DGX SuperPOD（1K GPU 集群）模块化架构**（Slide 32）为例，其典型工程配置如下：

- **集群总体规模**：单个 GPU POD 包含 **140 台 DGX A100 节点（共 1,120 块 GPU）**，并可经由分布式核心交换机（Distributed Core Switches）进一步扩展至多个 POD。
- **单节点配置（DGX A100 Node）**：
  - 2 颗 AMD 7742 EPYC CPU + **8 块 NVIDIA A100 GPU**；
  - 节点内通过 **NVLink 3.0 全互连交换机（NVSwitch）** 互联；
  - 节点外配备 **8 个计算网络端口 + 2 个存储网络端口**（均为 Mellanox HDR 200 Gb/s InfiniBand 网卡）。
- **高速互连网络拓扑**：
  - 采用模块化 **InfiniBand 满带宽胖树（Full Fat-Tree）**，自底向上包含接入层 **Leaf Switches**、汇聚层 **Spine Switches** 与顶层 **Distributed Core Switches**；
  - **计算网与存储网物理隔离（Separate Network for Compute vs Storage）**，一级高速存储采用配备 Lustre 并行文件系统的 **DDN AI400x** 集群，拥有独立的 Storage Leaf 与 Storage Spine 交换层；
  - 支持**自适应路由（Adaptive Routing）**以及 **SHARP v2** 在网集合通信硬件卸载（In-Network Computing Offload）。

### 5.3 消息传递集合通信原语（Slides 33–34）

在大规模分布式 AI 系统中，每个加速器节点抽象为一个 **rank**，节点间协同依赖以下核心消息传递集合通信原语：

1. **ReduceScatter（规约散播）**：对所有 rank 上的向量执行逐元素规约（如求和），并将结果按切片均匀分散到各个 rank，每个 rank 仅保留属于自己的 $1/N$ 分片。
2. **AllGather（全收集）**：将每个 rank 上持有的 $1/N$ 分片收集并拼接，最终使所有 rank 都拥有完整的全局张量。
3. **AllReduce（全规约）**：对所有 rank 的张量执行规约，并将完整规约结果分发给所有 rank。在数学与通信实现上存在核心恒等分解：
   $$\text{AllReduce} = \text{ReduceScatter} + \text{AllGather}$$
4. **All-to-All（全对全交换）**：每个 rank 将其本地数据切分为 $N$ 份，分别发送给不同的目标 rank（等价于分布式矩阵转置）。下表完整展示了 4 个 rank 上的 `All-to-All` 前后数据分布（Slide 34）：

| 加速器节点 | 执行 `All-to-All` 前的数据分片 | 执行 `All-to-All` 后的数据分片 |
| :--- | :--- | :--- |
| **rank 0** | `A0`, `A1`, `A2`, `A3` | `A0`, `B0`, `C0`, `D0` |
| **rank 1** | `B0`, `B1`, `B2`, `B3` | `A1`, `B1`, `C1`, `D1` |
| **rank 2** | `C0`, `C1`, `C2`, `C3` | `A2`, `B2`, `C2`, `D2` |
| **rank 3** | `D0`, `D1`, `D2`, `D3` | `A3`, `B3`, `C3`, `D3` |

### 5.4 Transformer 模型中的多维并行性与通信原语映射（Slides 35–37）

审视 Transformer 架构中的张量维度与计算结构——激活张量具备 `Batch_dim`、`sequence_dim`、`Hidden_dim` 三个轴，模型纵向堆叠多层（`Layer 0`, `Layer 1`, `Layer 2`, …），而在混合专家模型（MoE）中层内还存在多个并行专家（`E0`, `E1`, …）——可以切分出六大并行维度：

- **数据并行（Data Parallel, DP）**：沿 `Batch_dim` 切分输入样本，每份副本持有完整（或分片）模型参数，迭代结束时同步梯度。
- **张量并行（Tensor Parallel, TP）**：沿权重矩阵的行/列及激活的 `Hidden_dim` 切分层内矩阵乘法，要求高频低延迟通信。
- **流水线并行（Pipeline Parallel, PP）**：沿网络深度（`Layer 0, 1, 2, …`）切分不同层到不同设备，阶段间传递激活与梯度。
- **专家并行（Expert Parallel, EP）**：将 MoE 层中的不同专家（`E0, E1, …`）分布到不同设备，按 Token 路由动态分发数据。
- **序列并行（Sequence Parallel, SP）**：沿 `sequence_dim` 切分 LayerNorm、Dropout 等非张量并行区域，将 TP 中的 AllReduce 拆解为 ReduceScatter 与 AllGather 以减少激活显存。
- **上下文并行（Context Parallel, CP）**：针对超长上下文（Long Context）沿 `sequence_dim` 跨卡切分 Attention 的 KV 计算与存储。

各主流模型/数据并行维度与底层集合通信原语的对应关系如下（Slide 37）：

| 并行维度（Parallelism） | 核心通信原语（Communication Primitives） | 典型部署网络域 |
| :--- | :--- | :--- |
| **张量并行（TP）** | `Reduce-Scatter (RS) + All-Gather (AG)` 或 `All-Reduce (AR)` | **Scale-Up**（节点内 NVLink / NVSwitch） |
| **流水线并行（PP）** | 点对点 `Send-Receive` | **Scale-Out**（跨节点 InfiniBand / RoCE） |
| **专家并行（EP）** | `All-to-All` | 高带宽 Scale-Up 域或低延迟 Scale-Out 域 |
| **数据并行（DP）** | `Reduce-Scatter (RS) + All-Gather (AG)` 或 `All-Reduce (AR)` | **Scale-Out**（跨机架 Fat-Tree 网络） |

> 注：在现代大模型推理服务集群中，由于 **Prefill（预填充，计算密集型）** 与 **Decode（自回归解码，访存带宽密集型）** 具有截然不同的算术强度与延迟约束（TTFT vs TPOT），工业界常采用 **Prefill / Decode 分离式部署（Disaggregated Serving）**，分别在不同子集群配置独立的 TP/DP/EP 并行拓扑，并通过高速 RDMA 网络传递 KV Cache。

### 5.5 分布式矩阵乘法与计算-通信重叠（Slides 38–41）

以 **Scale-Up 分布式矩阵乘法**（Slide 38）为例，考虑大尺寸 GEMM：
$$\text{inputA}[M \times K] \times \text{inputB}[K \times N] = \text{out}[M \times N]$$
给定张量尺寸：`BS = 16`，`M = 24576`，`K = 131072`，`N = 8192`。映射策略为沿归约维 **$K$ 维度**均匀切分到 $S$ 颗 RDU（图中以 $S=4$ 为例）：
- 每颗芯片执行局部矩阵乘法：$[M \times K/S] \times [K/S \times N] = [M \times N]$，在 $S$ 颗芯片上各自产生一份局部和（`out0` 至 `out3`）；
- 随后执行一次 **$S$ 路 Reduce-Scatter**，对所有局部和求和并分发得到最终输出 `out`。

在 **Llama 3.1 8B** 的多卡映射（Slide 39）中，RDU 将全部 Decoder 融合成单个内核（`K0`），并在 `Down GEMM` 与残差 `Add` 执行期间，直接通过片上数据流与片间链路**流水化重叠 AllReduce**，全程无多余同步屏障且零 HBM 读写流量。

从概念上对比（Slide 40）：在无重叠的 GPU 执行模式下，随着扩展到 8、16、32 颗芯片（Sockets），单卡计算时间缩短而通信时间上升，通信迅速沦为系统瓶颈，迫使 GPU 高度依赖昂贵的超高带宽互连；而在采用计算-通信重叠的 RDU 上，通信时间被隐藏在计算背后。

Slide 41 给出了该分布式矩阵乘法基准在 **8 / 16 / 32 颗 RDU** 上的实测定量对比（基准参数：`BS = 16, M = 24576, K = 131074, N = 8192`，总计算量 **844.44 TFLOPs**）：

| 评估指标 | 8 RDUs | 16 RDUs | 32 RDUs |
| :--- | :--- | :--- | :--- |
| **系统总峰值算力（Total System TFLOPs）** | 12,744 | 25,488 | 50,976 |
| **100% 算力利用率下的屋顶线计算时间（ms）** | 66.3 | 33.1 | 16.5 |
| **100% 链路利用率下的 Reduce-Scatter 时间（ms）** | 8.6 | 9.7 | 15.0 |
| **无重叠时的理论峰值利用率（Theoretical Peak w/o Overlap）** | **88.5%** | **77%** | **52%** |
| **开启计算-通信重叠后的实测利用率（Measured w/ Overlap）** | **72%** | **75%** | **79%** |

关键结论：若无重叠，32 芯片扩展时的理论上限已跌至 52%；而依托片上数据流与片间通信的深度重叠，RDU 在 32 颗芯片上实测取得了 **79% 的持续硬件利用率**（跨 32 芯片维持 70%+ 高利用率），直接突破了无重叠架构的理论天花板。

### 5.6 流水线并行（PP）与 3D 并行大模型训练扩展表（Slides 42–44）

当模型深度跨越多个设备采用**朴素流水线并行（Naive Pipeline Parallelism）**时，同一时刻仅有单个设备在执行前向或反向传播，其余设备全部闲置等待，导致严重的**计算资源欠利用（Under-utilization）**与极低吞吐（Slide 42）。

解决之道是**细粒度流水线并行（Fine-Grained Pipeline Parallelism，Slide 43）**：
- **Mini-batch**：每次权重更新迭代所处理的样本总数。
- 将一个 Mini-batch 切分为多个更小的 **Micro-batch（微批次）**，让不同 Micro-batch 的前向（Forward）与反向（Backward）计算在各流水级之间交错流水执行，大幅压缩流水线空泡（Pipeline Bubble）。

在实际超大规模训练中，必须联合编排 **Tensor Parallel（TP）**、**Pipeline Parallel（PP）** 与 **Data Parallel（DP）**（即 **3D 并行**）。下表完整呈现了 Megatron-LM 从 **1.7B 到 1T 参数**的经典 3D 并行扩展配置（Slide 44，序列长度 `Sequence length = 2048`，词表大小 `Vocabulary size = 51,200`）：

| 模型规模（参数量） | 注意力头数 | 隐藏维度 | 层数 | TP 并行度 | PP 并行度 | 模型并行度（MP=TP×PP） | DP 并行度 | GPU 总数 | 全局 Batch Size | 峰值 FLOPs 利用率 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1.7B** | 24 | 2304 | 24 | 1 | 1 | 1 | 32 | 32 | 512 | 44% |
| **3.6B** | 32 | 3072 | 30 | 2 | 1 | 2 | 32 | 64 | 512 | 42% |
| **7.5B** | 32 | 4096 | 36 | 4 | 1 | 4 | 32 | 128 | 512 | 41% |
| **18B** | 48 | 6144 | 40 | 8 | 1 | 8 | 32 | 256 | 1024 | 41% |
| **39B** | 64 | 8192 | 48 | 8 | 2 | 16 | 32 | 512 | 1536 | 41% |
| **76B** | 80 | 10240 | 60 | 8 | 4 | 32 | 32 | 1024 | 1792 | 43% |
| **145B** | 96 | 12288 | 80 | 8 | 8 | 64 | 24 | 1536 | 2304 | 44% |
| **291B** | 128 | 16384 | 90 | 8 | 18 | 144 | 15 | 2160 | 2430 | 45% |
| **530B** | 128 | 20480 | 105 | 8 | 35 | 280 | 9 | 2520 | 2520 | 49% |
| **1T** | 160 | 25600 | 128 | 8 | 64 | 512 | 6 | 3072 | 3072 | **49%** |

从该表可观察到一个标志性的工程定律：**无论模型扩大到 1 万亿参数，TP 并行度始终锁定在 8（单机 NVLink 域边界）**，而模型并行扩展完全交由 PP（从 1 增至 64）跨节点承担。工程调优的核心自由度包括四大旋钮：**TP/PP/DP 并行度**、**全局 Batch Size**、**流水线调度策略（Pipelining Schedule）** 与 **Microbatch Size**——它们共同决定了通信开销、流水线空泡比例与单卡显存占用。

---

## 6. 数据搬运的能耗代价与 DRAM / HBM4 微架构深度剖析（Slides 45–72）

### 6.1 降低能耗的两大核心原则与定量基准（Slides 45–47）

在现代计算系统（从移动端到超大规模数据中心）中，降低能耗遵循两条基本思想：
1. **思想 1：采用专用处理单元（Use Specialized Processing）**——为特定计算匹配最高效的硬件架构；
2. **思想 2：减少数据搬运（Move Less Data）**——在课程前半段，减少通信是为了消除访存停顿（提升性能）；而在能耗视角下，减少数据移动更是决定系统功耗的生死线。

以下汇总了行业权威的能耗数量级估算（Bill Dally / NVIDIA 与 Tom Olson / ARM，Slide 46）：

| 操作类型 | 单次操作能耗（Ballpark） | 备注 |
| :--- | :--- | :--- |
| 整数运算（Integer op） | ~1 pJ | 仅计逻辑运算本身，不含取指、译码、寄存器读写 |
| 浮点运算（Floating point op） | ~20 pJ | 仅计逻辑运算本身 |
| 从片上近距小容量 SRAM（1 mm 处）读取 64 bits | ~26 pJ | 片上局部访问 |
| 从低功耗移动 DRAM（LPDDR）读取 64 bits | **~1200 pJ** | 约为片上 SRAM 的 46 倍、整数运算的 1200 倍 |

**能耗推导的直接工程推论**：
- 仅以 **10 GB/s** 的速率从移动内存读取数据，功耗就高达约 **1.6 W**；
- 一整颗移动 GPU 的总功耗预算仅约 **1 W**（手机同时还要驱动 CPU、屏幕与射频模块）；
- iPhone 16 电池总能量约 **14 Wh**（作为对照，MacBook Pro 笔记本电池约 **99 Wh**）。
- **核心启示**：极致挖掘访存局部性至关重要；当面向能效优化代码时，**现场重新计算中间值（Recomputing Values）往往远比将其存回主存再重新加载更节能**！

在 45 nm CMOS 工艺假设下（Han, ICLR 2016，Slide 47），数据搬运同样同时主宰性能与能耗：多核并发推高了整体访存请求率，导致内存总线成为带宽受限执行（Bandwidth-Limited Execution）的瓶颈；能耗上，单次 32-bit 浮点运算仅需 **~0.9 pJ**，片上局部 SRAM 访问需 **~5 pJ**，而从 LPDDR 加载 32 bits 高达 **~640 pJ**（约为单次浮点计算的 700 倍以上）。

![Slide 47：数据搬运的高昂性能与能耗代价示意，左侧展示多核 CPU 共享内存总线引发的带宽瓶颈，右侧列出 45 nm CMOS 工艺下 32-bit 浮点计算（0.9 pJ）、片上 SRAM 访问（5 pJ）与 LPDDR 加载（640 pJ）的能耗悬殊差距](/assets/images/aidatacenter_s47.png)

### 6.2 DRAM 物理结构与访问时序教程（Slides 48–56）

为了从根本上理解内存瓶颈与 HBM 演进，本讲系统拆解了 DRAM 的底层工作机理：

- **系统访存链路（Slide 49）**：CPU 核心（Core）执行 Load/Store 指令 $\to$ 未命中末级缓存（LLC）时向**内存控制器（Memory Controller）**发出访存请求 $\to$ 内存控制器通过 **64-bit 内存总线**向 DRAM 发送底层物理命令。
- **单颗 DRAM 芯片微架构（Slide 50）**：
  - **DRAM 存储阵列（DRAM Array）**：每个比特由 **1 个晶体管 + 1 个电容（1T1C）**构成，依靠电容存储电荷；每行包含 **2 Kbits**。
  - **行缓冲区（Row Buffer）**：容量为 **2 Kbits**，暂存当前被激活的整行数据。
  - **数据引脚（Data Pins）**：单颗芯片通常仅引出 **8 bits** 宽度的数据引脚连接内存控制器。
- **读取 1 字节的完整四步流程（Slide 51，以 DDR3-1600 时钟延迟估算）**：
  1. **预充电（Precharge, PRE，~10 ns）**：将位线充电至就绪电平（同时因为 DRAM 读取是**破坏性读取 Destructive Read**，Precharge 负责将当前 Row Buffer 中的内容写回原 DRAM 阵列）；
  2. **行激活（Row Activation, RAS，~10 ns）**：将目标整行（2 Kbits）读入 Row Buffer；
  3. **列选通（Column Selection, CAS）**：从已打开的 Row Buffer 中选出目标列对应的字节；
  4. **总线传输（Transfer onto Bus，~10 ns）**：将数据驱动到 8-bit 数据引脚上。
- **行命中 vs 行未命中（Slides 52–53）**：
  - **最佳情况（Row Hit，目标字节位于当前已激活的行）**：直接跳过 PRE 与 RAS，仅需列选通 + 传输（**CAS，~10 ns**）。
  - **最坏情况（Row Miss，需切换新行且位线未就绪）**：必须串行经历 **PRE + RAS + CAS（~30 ns）**。
  - 因此 **DRAM 访问延迟不是固定常量**，内存控制器需权衡预充电策略（每次列访问后立即预充电的 Close-Page 策略，还是仅在切换新行时预充电的 Open-Page 策略）。
- **突破数据引脚低利用率的三大机制（Slides 54–56）**：
  - **问题本质（Slide 54）**：由于 PRE/RAS/CAS 的长准备延迟，最稀缺的硬件资源——芯片数据引脚（Data Pins）在绝大部分时间内处于空闲状态。
  - **突发模式（DRAM Burst Mode，Slide 55）**：将单次命令扩展为批量连续传输，在连续时钟周期内把多个相邻列的数据源源不断放到输出引脚上，从而**将行激活延迟摊薄到更大的传输量上**。
  - **多 Bank 并行架构（Multiple Banks，Slide 56）**：单颗 DRAM 芯片内部划分为多个独立的 **Bank**（所有 Bank 共享同一组外部 8-bit 数据引脚，同一时刻仅允许一个 Bank 占用引脚传输）。控制器可以在从 Bank 0 经引脚传输数据的同时，并行向 Bank 1 和 Bank 2 发送 PRE、RAS 或 CAS 命令，通过**跨 Bank 访存流水化**实现极高的数据引脚利用率。

### 6.3 DIMM 模组、Cache Line 交织映射与内存控制器调度（Slides 57–66）

- **将多颗 DRAM 芯片组织为 DIMM（Slide 57）**：典型的内存条（DIMM）将 **8 颗 8-bit 数据引脚的 DRAM 芯片**并联接入 **64-bit 内存总线**。对内存控制器而言，整个 DIMM 呈现为一个更大容量、更宽位宽的统一模块：总聚合带宽提升 8 倍，但单次最小传输粒度也同步变为 **64 bits**。

![Slide 57：8 颗 DRAM 芯片并联构成 64-bit 内存总线 DIMM 模组的组织结构，内存控制器向全部 8 颗芯片同步下发读 Bank B、Row R、Column 0 命令以实现 64-bit 并行读取](/assets/images/aidatacenter_s57.png)

- **读取一个 64-Byte（512-bit）缓存行的错误映射 vs 正确映射（Slides 58–62）**：
  - **错误方式（Slides 58–60）**：若将连续的物理地址全部映射到同一颗 DRAM 芯片的同一行，当发生地址 $X$ 的 Cache Miss 时，整条 64 字节缓存行只能由**单颗芯片的 8 根引脚**逐字节串行吐出（`bits 0:7` $\to$ `bits 8:15` $\to$ `bits 16:23` $\dots$），另外 7 颗芯片与 56 根总线彻底闲置！
  - **正确方式（Slides 61–62）**：内存控制器将物理地址按**字节粒度跨 8 颗 DRAM 芯片交织映射（Byte-Granularity Interleaving）**。第一拍 8 颗芯片同步输出 `bits 0:7` 至 `bits 56:63` 共 **64 bits 并行传输**；下一拍请求新列（结合现代 DRAM 的 **Burst Mode** 自动连续输出后续列）并行传出 `bits 64:127`，仅需 8 拍即可填满整条 64-Byte 缓存行。
- **内存控制器作为访存请求调度器（Slide 63）**：
  - 内存控制器内部为每个 Bank 维护独立的请求队列（`bank 0..3 request queue`），需要在**最大化吞吐、最小化延迟、最小化能耗**三大相互冲突的目标间折中。
  - 主流工业调度策略为 **FR-FCFS（First-Ready, First-Come-First-Serve）**：优先服务命中当前已打开行（Row Hit）的就绪请求以最大化行局部性，对其余请求则按先到先服务（FIFO）顺序调度；同时可将多个小访存请求**合并（Coalesce）**为连续大块请求以充分利用 Burst Mode。
- **双通道系统与 DDR4-2400 实测带宽核算（Slides 64–65）**：
  - 增加内存通道（如双通道 Dual-Channel，配备独立的 Channel 0 与 Channel 1 内存控制器）可等效拓宽总线宽度，各通道可独立读取不同的行与列（较简单实现也可由单控制器同步驱动双通道）。
  - 以 Stanford Myth 集群使用的 **Intel Core i7-7700K + DDR4-2400** 为例：
    - 单通道带宽：$64\text{-bit 总线} \times 1.2\text{ GHz} \times 2\text{ 次传输/周期（Double Data Rate）} = 19.2\text{ GB/s}$；
    - 双通道总带宽：$2 \times 19.2 = 38.4\text{ GB/s}$，CAS 延迟约 **13 ns**。
- **DRAM 阶段总结（Slide 66）**：DRAM 实际访问延迟受芯片当前状态（Row Hit/Miss、是否需要 Precharge）与内存控制器缓冲/重排序机制的深刻影响；现代多核处理器中相当大比例的架构复杂度已转移至内存控制器（同时追踪调度数十至数百个在途访存请求并完成物理地址到 DRAM 几何坐标的映射），这也是计算机体系结构持续活跃的研究前沿。

### 6.4 应对内存墙的架构演进与 HBM4 展望（Slides 67–72）

现代体系结构应对内存性能瓶颈的核心方向是**缩短数据搬运距离**——通过将存储器布置在更靠近处理器的位置，换取**更短且更宽的物理接口**（重温 Slides 68–70 的 3D 堆叠 TSV、硅中介层与 Fury / P100 / H100 的 HBM 演进）。

面向下一代 AI 数据中心，**HBM4 定制逻辑底层（HBM4 Custom Logic Die，Slide 71）**正在把底层控制芯片升级为功能丰富的异构枢纽：
- 向下/向外集成 **LPDDR 扩展接口** 以及高速 **I/O 接口（Ethernet / PCIe）**；
- 在逻辑底层直接集成**近存计算能力（Near-Memory Compute）**，例如片上 **SRAM 缓存** 以及硬件加速的 **KV Cache 压缩（KV Cache Compression）**。

最终，本讲总结了攻克内存墙的**三大普适系统原则（Slide 72）**——无论是应用程序员（通过调度计算最大化局部性）还是硬件架构师（智能 DRAM 调度、深层缓存与 3D 堆叠、更宽接口、近存/存内计算与硬件压缩），一切优化均归结于：
1. **将存储移近处理器（Locate Data Storage Near Processor）**；
2. **将计算移向存储器（Move Computation to Data Storage）**；
3. **数据压缩（Data Compression）**——以廉价的额外计算换取昂贵数据搬运量的削减。
