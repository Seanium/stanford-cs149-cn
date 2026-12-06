本讲围绕“如何将大规模 AI 应用高效映射到现代 AI 数据中心”展开，横跨从单芯片微架构到千卡级集群互连、再到物理存储底层与未来封装演进的完整技术栈。课程首先通过高带宽内存（HBM）的演进引出带宽瓶颈，继而深入剖析以 SambaNova SN40L RDU 为代表的可重构数据流架构（RDA）如何利用元流水线（Metapipelining）与激进算子融合突破异步编程与核函数启动开销的桎梏；随后上升至数据中心尺度，系统梳理 Scale-Up 与 Scale-Out 互连层级、DGX SuperPOD 集群拓扑、核心集合通信原语、多维并行切分（DP / TP / PP / EP / SP / CP）以及计算-通信重叠的量化收益；最后回归硅片与电路物理本质，阐明数据搬运的能耗壁垒、DRAM 阵列与内存控制器调度机制，以及面向下一代大模型的 3D 堆叠与 HBM4 定制逻辑底层演进方向。

---

## 一、课程导言与专用 AI 硬件概览（Slides 01–02）

### Slide 01 · 课程标题：将 AI 应用映射到 AI 数据中心

![Slide 01：将 AI 应用映射到 AI 数据中心](/assets/slides/lec12/slide-01.jpg)

- **第 12 讲（Lecture 12）**：将 AI 应用映射到 AI 数据中心（Mapping AI Applications to the AI Datacenter）
- **课程名称**：并行计算（Parallel Computing）
- **开课信息**：Stanford CS149, Fall 2025

---

### Slide 02 · 本讲主题：专用 AI 硬件设计与编程模型

![Slide 02：本讲主题——专用 AI 硬件设计与编程模型](/assets/slides/lec12/slide-02.jpg)

本讲围绕两个核心问题展开：

- **如何为深度神经网络（DNN）设计专用硬件？**（How do you design specialized HW for DNNs?）
- **如何对专用硬件进行高效编程？**（How do you program specialized hardware?）

针对这两大问题，现代 AI 硬件生态呈现出三条典型技术路线：

- **Google TPU**
  - 高效稠密矩阵乘法（Efficient dense matrix multiply）$\Rightarrow$ **脉动阵列**（Systolic Array）
- **NVIDIA H100 与 B100**
  - 异步计算与访存机制（Asynchronous compute and memory mechanisms）$\Rightarrow$ **复杂的底层编程**（Complex programming）
  - 借助 **ThunderKittens DSL**（领域特定语言）简化开发复杂度
- **SambaNova SN40L**
  - **数据流架构**（Dataflow architecture）
  - 编程模型：结合**元流水线**（Metapipelining）的**分块**（Tiling）与**流式传输**（Streaming）

---

## 二、内存子系统快速导论与 HBM 技术演进（Slides 03–08）

### Slide 03 · 章节导入：内存子系统简明导论

![Slide 03：内存子系统简明导论](/assets/slides/lec12/slide-03.jpg)

- **内存简明导论**（Short Primer on Memory）
- 在深入探讨 AI 加速器与数据中心映射之前，先快速建立对处理器片外内存接口与高带宽内存（HBM）物理基础的认知。

---

### Slide 04 · CPU 与 GPU 内存接口带宽对比

![Slide 04：CPU 与 GPU 内存接口位宽对比及 Roofline 示意](/assets/slides/lec12/slide-04.jpg)

本页以左右对照结构直观展示 CPU 与 GPU 在片外存储接口上的根本差异，并在左下角附带屋顶线（Roofline）性能模型示意图：

- **左侧（CPU + DRAM）**：CPU 通过 **64-bit 内存总线**（64 bit memory bus）连接传统 DRAM。
- **右侧（GPU + HBM）**：GPU 通过 **1024-bit 宽内存总线**（1024 bit memory bus，单堆叠位宽）连接高带宽内存（HBM），在物理通道宽度上实现数量级跨越。
- **图示解析（Roofline 模型）**：左下角坐标系以**算术强度**（Arithmetic Intensity，单位 $\text{OPs/byte}$，范围 $0\text{–}600$）为横轴、**性能**（Performance，单位 $\text{OPS}$，纵轴峰值约 $1.5 \times 10^{14}\text{ OPS}$）为纵轴。在拐点（turning point，约 $200\text{ OPs/byte}$）左侧的粉色区域为**访存受限区**（memory-bound），右侧的绿色平台为**算力受限区**（compute-bound）。由于现代 AI 加速器的峰值算力极高，提升内存带宽以左移或抬高斜坡至关重要。

---

### Slide 05 · 通过芯片 3D 堆叠提升带宽并降低功耗

![Slide 05：利用 3D DRAM 芯片堆叠提升带宽与降低功耗](/assets/slides/lec12/slide-05.jpg)

- **核心使能技术**：DRAM 芯片的三维堆叠（3D stacking of DRAM chips）
  - 多层 DRAM 裸片之间通过垂直贯穿芯片的**硅通孔**（Through-Silicon Vias, TSVs）互连。
  - TSV 在底层逻辑层与各层 DRAM 之间提供极高并行度的垂直连接。
  - 堆叠最底部的“**逻辑层**”（base layer of stack "logic layer"）充当内存控制器，负责管理来自处理器的访存请求。
  - **硅中介层**（Silicon "interposer"）作为高带宽底层互连基板，将 DRAM 堆叠与计算处理器（GPU/CPU/SoC Die）紧密连接。
- **图示解析（AMD 封装剖面图）**：自上而下依次为 4 层堆叠的 `HBM DRAM Die`，层间通过微凸点（`Microbump`）与垂直贯穿的 `TSV` 相连；其下方为带有物理层接口（`PHY`）的 `Logic Die`，并通过 `Interposer` 内部高密度微走线与右侧的 `GPU/CPU/SoC Die` 的 `PHY` 直连；最底层为封装基板（`Package Substrate`）及焊球阵列。
- **代表性技术标准**：
  - 美光/英特尔混合内存立方体（Micron/Intel Hybrid Memory Cube，原页标注缩写为 HBC，业界常称 HMC）
  - **高带宽内存**（High-Bandwidth Memory, HBM）——每个堆叠提供 1024-bit 宽接口
- **图片来源**：Image credit: AMD

---

### Slide 06 · HBM 的核心优势与主流内存规格对比

![Slide 06：HBM 的三大优势及与 DDR4、LPDDR4(X)、GDDR6 的规格对比表](/assets/slides/lec12/slide-06.jpg)

HBM 相比传统片外内存具备三大核心优势：

- **更高带宽**（More Bandwidth）
- **更高能效**（High Power Efficiency）
- **更小封装体积**（Small Form Factor）

**主流内存技术参数对比表**（原页图示表格完整转录）：

| 性能指标 | DDR4 | LPDDR4(X) | GDDR6 | HBM2 | HBM2E (JEDEC) | HBM3 (TBD) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **数据速率**（Data rate） | $3200\text{ Mbps}$ | $3200\text{ Mbps}$（最高 $4266\text{ Mbps}$） | $14\text{ Gbps}$（最高 $16\text{ Gbps}$） | $2.4\text{ Gbps}$ | $2.8\text{ Gbps}$ | $>3.2\text{ Gbps}$（TBD） |
| **引脚位宽**（Pin count） | $\times 4 / \times 8 / \times 16$ | $\times 16/\text{ch}$（每裸片 2 通道） | $\times 16 / \times 32$ | $\times 1024$ | $\times 1024$ | $\times 1024$ |
| **单封装带宽**（Bandwidth） | $5.4\text{ GB/s}$ | $12.8\text{ (}17\text{) GB/s}$ | $56\text{ GB/s}$ | $307\text{ GB/s}$ | $358\text{ GB/s}$ | $>500\text{ GB/s}$ |
| **单封装密度**（Density per package） | $4\text{ Gb} / 8\text{ Gb}$ | $8 / 16 / 24 / 32\text{ Gb}$ | $8\text{ Gb} / 16\text{ Gb}$ | $4\text{ GB} / 8\text{ GB}$ | $8\text{ GB} / 16\text{ GB}$ | $8 / 16 / 24\text{ GB}$（TBD） |

从表中可见，HBM 并不依赖极端拉高单引脚频率（如 GDDR6 的 $14\text{–}16\text{ Gbps}$），而是以中等频率配合 **$\times 1024$ 超宽引脚**，在显著降低单比特传输能耗的同时实现数倍乃至数十倍的带宽跃升。

---

### Slide 07 · GPU 全面采纳 HBM 技术的演进案例

![Slide 07：AMD Radeon Fury、NVIDIA P100 与 H100 采纳 HBM 的演进历程](/assets/slides/lec12/slide-07.jpg)

本页展示了三代标志性 GPU 的实物封装图及 2.5D 中介层集成示意图（图中标注 `Stacked Memory`、`Logic Die`、`CPU/GPU`、`Interposer` 与 `Package Substrate`）：

- **AMD Radeon Fury GPU（2015）**
  - **4096-bit 总接口**：4 颗 HBM 芯片 $\times$ 每颗 1024-bit 接口
  - **512 GB/s** 内存带宽
- **NVIDIA P100 GPU（2016）**
  - **4096-bit 总接口**：4 颗 HBM2 芯片 $\times$ 每颗 1024-bit 接口
  - **720 GB/s** 峰值带宽
  - **$4 \times 4\text{ GB} = 16\text{ GB}$** 显存容量
- **NVIDIA H100 GPU（2022）**
  - **6144-bit 总接口**：6 颗 HBM3 堆叠 $\times$ 每堆叠 1024-bit 接口
  - **3.2 TB/s** 峰值带宽
  - **80 GB** 显存容量

---

### Slide 08 · NVIDIA HBM 架构演进路线图

![Slide 08：NVIDIA 从 A100 到 VR300 的 HBM 显存容量与带宽路线图](/assets/slides/lec12/slide-08.jpg)

本页完整呈现了 NVIDIA 数据中心 GPU/超节点从 Ampere（A100）到 Hopper（H100/H200）、Blackwell（GB200/GB300）再到 Vera Rubin（VR200/VR300）的 HBM 代际演进路线图：

| 规格指标 | A100 80GB | H100 | H200 | GB200 NVL72 | GB300 NVL72 | VR200 NVL144 | VR300 NVL576 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **HBM 类型**（HBM Type） | 2E | 3 | 3E | 3E | 3E | 4-24Gb | 4E |
| **单层容量**（Gb per Layer）$^{(1)}$ | 16 | 16 | 24 | 24 | 24 | 24 | 32 |
| **每堆叠层数**（Layers per Stack） | 8 | 8 | 8 | 8 | 12 | 12 | 16 |
| **单堆叠容量**（GB per Stack） | 16 | 16 | 24 | 24 | 36 | 36 | 64 |
| **HBM 堆叠数量**（HBM Stacks） | 5 | 5 | 6 | 8 | 8 | 8 | 16 |
| **总显存容量**（Total Capacity, GB） | **80** | **80** | **144** | **192** | **288** | **288** | **1,024** |
| **相对 A100 容量倍数**（Increase vs A100） | $1.0\times$ | $1.0\times$ | $1.8\times$ | $2.4\times$ | $3.6\times$ | $3.6\times$ | $12.8\times$ |
| **内存带宽**（Memory BW, TB/s） | **2.0** | **3.4** | **4.8** | **8.0** | **8.0** | **13.0** | **32.0** |
| **相对 A100 带宽倍数**（Increase vs A100） | $1.0\times$ | $1.6\times$ | $2.4\times$ | $3.9\times$ | $3.9\times$ | $6.4\times$ | $15.7\times$ |

- **脚注**：$(1)\ 8\text{ Gb} = 1\text{ GB}$。
- **核心趋势**：通过同步提升单层 DRAM 密度（$16\text{ Gb} \to 32\text{ Gb}$）、堆叠高度（$8\text{ 层} \to 16\text{ 层}$）、芯片周围 HBM 堆叠颗数（$5 \to 16$）以及代际接口带宽（HBM2E $\to$ HBM4E），单系统/封装级别的容量与带宽相对 A100 分别扩张至 $12.8\times$ 与 $15.7\times$。

---

## 三、可重构数据流架构（RDA）与 SambaNova SN40L RDU（Slides 09–15）

### Slide 09 · 架构追问：能否兼得异步执行与简洁编程？

![Slide 09：能否用更简洁的编程模型获得异步执行能力](/assets/slides/lec12/slide-09.jpg)

- **核心问题**：我们能否在拥有高度异步执行能力的同时，采用一种更简洁的编程模型？（Can we have asynchrony with a simpler programming model?）
- **提示**：采取**以数据为中心的视角**（Hint: Take a data-centric view）。

---

### Slide 10 · 回顾：AI 模型本质上是数据流图

![Slide 10：各类 AI 应用均可抽象为数据流图](/assets/slides/lec12/slide-10.jpg)

- **回顾：AI 模型是数据流图**（Recall: AI Models are Dataflow Graphs）
- **图示解析**：
  - 上方展示三类代表性 AI 应用场景：多语言机器翻译（自然语言处理）、医疗影像/多模态分析（计算机视觉）以及工业机械臂控制（机器人与自动化）。
  - 这些上层应用向下汇聚为统一的底层计算表示——一条由权重（`Weights`）与输入样本（`Sample`）驱动的有向数据流图：`Sample` 与第一组 `Weights` 输入 `GEMM 1`，经 `Pool`（池化）后，一路与第二组 `Weights` 送入 `GEMM 2` $\to$ `SoftMax`，另一路通过残差/跳跃连接直接送入末端的 `Sum`（求和）节点。

---

### Slide 11 · 从 AI 模型到可重构数据流处理器（Plasticine）

![Slide 11：从 PyTorch AI 模型到并行模式数据流图，再到 Plasticine 可重构数据流架构的映射](/assets/slides/lec12/slide-11.jpg)

本页展示了从高层框架到底层数据流芯片的三级抽象映射：

1. **AI 模型**（AI Models）：以 `PyTorch` 为代表的深度学习框架表达的神经网络计算图（`Weights`、`Sample`、`GEMM 1`、`Pool`、`GEMM 2`、`SoftMax`、`Sum`）。
2. **数据流图：GEMM + 并行模式**（Dataflow graph: GEMM + Parallel Patterns）：将计算图拆解为 `GEMM`（通用矩阵乘法）与基础数据并行原语的组合，包括：
   - `map`（逐元素映射）
   - `filter`（条件筛选）
   - `reduce`（规约汇总）
   - `GEMM`（分块矩阵乘）
3. **Plasticine 可重构数据流架构**（Plasticine Reconfigurable Dataflow Architecture, Prabhakar, Zhang et al., ISCA 2017）：将上述数据流图直接空间展开在由三类模块组成的二维棋盘格阵列上：
   - **S（Switch，开关）**：网格路由节点，负责连接相邻计算与存储单元。
   - **PMU（Pattern Memory Unit，模式存储单元）**：蓝色方块，提供片上暂存与灵活访存模式。
   - **PCU（Pattern Compute Unit，模式计算单元）**：橙色方块，执行矩阵与向量算术流水计算。

---

### Slide 12 · 可重构数据流架构与理想 AI 加速器的对照

![Slide 12：可重构数据流架构与理想加速器特性对照表](/assets/slides/lec12/slide-12.jpg)

本页左侧展示了包含地址生成单元（`AG`，Address Generation Unit）、开关（`S`）、模式存储单元（`PMU`）与模式计算单元（`PCU`）的网格拓扑，并以三组循环箭头标注了三大独立并发环路——**通信**（Communication，左侧网络端口）、**计算**（Compute，PCU 内部）与**访存**（Memory，PMU 与 AG 之间）；右侧以表格逐项对照理想加速器的核心特性：

| 理想加速器特性（Feature） | 设计动因（Why?） |
| :--- | :--- |
| **分块张量**（Tiled tensors，例如 $16\times 16$、$32\times 32$） | 在 GEMM 上最大化 TFLOPS；降低指令/控制开销（Low instr. overhead） |
| **异步计算**（Asynchronous compute） | 重叠计算与内存访问（Overlap compute and memory access） |
| **异步内存访问**（Asynchronous memory access） | 重叠计算与内存访问（Overlap compute and memory access） |
| **异步片间通信**（Asynchronous chip-to-chip communication） | 同时重叠计算、内存访问与片间通信（Overlap compute, memory and communication） |
| **计算单元间直接通信**（Compute unit to compute unit comm.） | 实现算子融合与流水线化（Fusion and pipelining）；**流式数据流**（Streaming Dataflow） |

底部总结了 RDA 实现上述特性的根源：

- **无指令流**（No instructions）$\Rightarrow$ **无取指/译码开销**（No instruction fetch/decode overhead）
- **极致异步性**（Extreme asynchrony）：不存在顺序指令执行流（no sequential instruction execution）

---

### Slide 13 · SambaNova SN40L RDU 硬件架构详解

![Slide 13：SambaNova SN40L RDU 芯片封装、片上网格布局与核心硬件规格](/assets/slides/lec12/slide-13.jpg)

本页展示了商用可重构数据流单元 **SambaNova SN40L RDU** 的芯片实物封装图与内部二维阵列拓扑（由 `PMU`+`PCU` 成对排布，周围环绕绿色网格开关 `S`，左右两侧分布紫色 `AGCU` 端口）：

**芯片关键规格**：

- **1,040 个 PCU 与 PMU**（1,040 PCUs and PMUs）
- **638 TFLOPS**（BF16 峰值算力）
- **520 MB** 片上 SRAM（on-chip SRAM）
- **64 GB** HBM 高带宽显存
- **1.5 TB** DDR 大容量内存

**四大基础硬件组件**：

- **PCU（Pattern Compute Unit，模式计算单元）**
  - 支持脉动阵列（systolic）与 SIMD 计算，单单元规模为 $16 \times 8$ BF16
- **PMU（Pattern Memory Unit，模式存储单元）**
  - 具备高度灵活的地址生成能力与极高带宽，单单元容量为 **0.5 MB**
- **S（Mesh switches，网格互连开关）**
  - 提供极高的片上互连路由灵活性与带宽
- **AGCU（Address Generator and Coalescing Unit，地址生成与合并单元）**
  - 作为芯片访问片外存储（HBM / DDR）与外部 I/O 的统一门户

---

### Slide 14 · 基于数据并行模式的数据流编程与编译流程

![Slide 14：以简化版 Softmax 为例演示数据并行模式到空间数据流硬件的编译映射](/assets/slides/lec12/slide-14.jpg)

本页以**简化版 Softmax**（SIMPLIFIED SOFTMAX）为例，完整演示从数学公式到片上空间布局（Spatial Execution）的编译变换路径：

$$\text{Softmax}(x_i) = \frac{\exp(x_i)}{\sum_j \exp(x_j)}$$

1. **逻辑数据流图表达**：
   - 输入向量 $x$ 经 `Map (exp)` 逐元素求指数，产生中间向量 $m$；
   - $m$ 一路进入 `Reduce (+)` 求和得到标量 $r$，另一路直接跨接至下游；
   - `Zip (/)` 将 $m$ 与 $r$ 逐元素相除，输出最终结果 $o$。
2. **编译器优化变换**：依次执行**分块**（Tiling）、**并行化**（Parallelization）与**元流水化**（Metapipelining），将向量 $x$、$m$、$o$ 切分为块流式流经各个计算与缓冲节点。
3. **布局布线与代码生成**（Place & Route, Codegen）：右图展示编译器将 `x`、`exp`、`m`、`+`、`/`、`o` 静态映射至芯片上的具体 `PMU` 与 `PCU` 单元，并通过绿色开关 `S` 路由互连。

页面底部核心要点：

- **可组合计算原语**（Composable Compute Primitives）：`MM`、`Map`、`Zip`、`Reduce`、`Gather`、`Scatter` 等。
- **时空灵活调度**（Flexible scheduling in space and time）$\Rightarrow$ **空间执行**（spatial execution）。

---

### Slide 15 · 流式数据流实现粗粒度算子融合（Attention 示例）

![Slide 15：Attention 算法及其在 RDA 上通过粗粒度流水线实现算子融合的映射示意](/assets/slides/lec12/slide-15.jpg)

- **流式数据流 $\Rightarrow$ 算子融合**（Streaming Dataflow $\Rightarrow$ Kernel Fusion）
- **上方图示（Attention 算法）**：
  - `Query` 与 `Key` 首先做矩阵乘（`X`），生成尺寸为 $SS \times SS$（序列长度 $\times$ 序列长度）的注意力分数矩阵；
  - 随后依次流经 `Mask` $\to$ `Softmax` $\to$ `Dropout`（各阶段间均传递 $SS \times SS$ 中间矩阵），最后与 `Value` 做矩阵乘（`X`）生成输出 `O`。
- **下方图示（RDA 上的 Attention 算法）**：
  - 芯片上的多个 `PMU`/`PCU` 区域被静态划分为流水线上的不同功能区（橙色、深蓝、深灰等色块），使 `Sample 1`、`Sample 2`、`Sample 3`、`Sample 4`、`Sample 5` 在同一时刻分别处于流水线的不同阶段并发执行，中间数据直接经片上网络流转而无需落盘至片外 HBM。
- **底部核心机制**：**粗粒度流水线**（Coarse-grained pipelining）。

---

## 四、元流水线（Metapipelining）与大模型全解码器算子融合（Slides 16–27）

### Slide 16 · 元流水线（Metapipelining）核心原理

![Slide 16：Metapipelining 的层次化粗粒度流水线、双缓冲与分块融合原理](/assets/slides/lec12/slide-16.jpg)

- **层次化的粗粒度流水线：“流水线的流水线”**（Hierarchical coarse-grained pipeline: A "pipeline of pipelines"）
  - 用于挖掘嵌套循环中的并行性（Exploits nested-loop parallelism）。
- **将并行模式（循环）转化为流式流水线**（Convert parallel pattern (loop) into a streaming pipeline）
  - 在循环体内部插入多个流水级（Insert pipe stages in the body of the loop）；
  - 各流水级并行执行（Pipe stages execute in parallel）；
  - 重叠多个循环迭代的执行过程（Overlap execution of multiple loop iterations）。
- **流水级之间的中间数据存储在双缓冲区中**（Intermediate data between stages stored in double buffers）
  - 能够平滑处理各阶段执行时间不均衡的情况（Handles imbalanced stages with varying execution times）。
- **分块与融合**（Tiling and fusion）
  - 与分块（tiling）高度契合；
  - 阶段间缓冲区可用于改变数据访问模式（例如在片上完成数据转置，transpose data）；
  - 在传统算子融合无法奏效的场景下，Metapipelining 依然能够有效工作（Metapipelining can work when fusion does not）。

---

### Slide 17 · 元流水线直观示例：高斯判别分析（GDA）

![Slide 17：高斯判别分析（GDA）从顺序执行到 4 级双缓冲 Metapipeline 的映射对照](/assets/slides/lec12/slide-17.jpg)

本页以**高斯判别分析**（Gaussian Discriminant Analysis, GDA）为例，直观对比单缓冲顺序执行与 4 级双缓冲元流水线。

**左侧伪代码**：

```scala
map(N) { r =>
  row = matrix.slice(r)
  diff = map(D) { i =>
    row(i) - sub(i)
  }
  vprod = map(D,D) { (i,j) =>
    diff(i) * diff(j)
  }
  vprod
}
```

**中间与右侧硬件流水线对照**（橙框表示 `PCU`，蓝框表示 `PMU`）：

- 整个循环体被切分为 4 个流水级：
  1. **Pipe 1（`AGCU`）**：从片外读入 `row = matrix.slice(r)`，写入 `row` 所在的 `PMU`。
  2. **Pipe 2（`PCU` `-`）**：从 `PMU` 加载（`ld`）`row` 与 `sub`，在 `PCU` 中执行逐元素减法 `-`，再存回（`st`）`diff` 所在的 `PMU`。
  3. **Pipe 3（`PCU` `*`）**：从 `diff` 的 `PMU` 两次加载（`ld`）元素，在 `PCU` 中计算外积乘法 `*`，并存回（`st`）`vprod` 所在的 `PMU`。
  4. **Pipe 4（`AGCU`）**：将 `vprod` 写回片外内存。
- **单缓冲 vs 双缓冲（Metapipeline – 4 stages）**：
  - 中间列（$r = 1, 2$）仅在阶段间配置单个 `PMU` 缓冲区（单个 `row`、`diff`、`vprod`），同一时刻只能串行推进单个迭代；
  - 右侧蓝色背景框（Metapipeline – 4 stages，$r = 1, 2, 3, 4, 5$ 迭代重叠推进）将阶段间的 `row`、`diff`、`vprod` 均升级为**双缓冲**（两个并排的 `row`、`diff`、`vprod` 槽位），使 4 个流水级得以同时处理相邻的不同迭代 $r$。

---

### Slide 18 · 矩阵乘法元流水线（Matmul Metapipeline）代码实现

![Slide 18：采用 C++ 风格的 Matmul Metapipeline 完整编程示例](/assets/slides/lec12/slide-18.jpg)

本页给出在数据流编程框架下编写 BF16 矩阵乘法元流水线的完整代码：

```cpp
auto format = DataFormat::kBF16;
int64_t M = args::M.getValue();
int64_t N = args::N.getValue();
int64_t K = args::K.getValue();

auto A = INPUT_REGION("A", (M, K), format);
auto B = INPUT_REGION("B", (K, N), format);
auto C = OUTPUT_REGION("C", (M, N), format);

auto MM = 256; // Tile size along M, assumes to evenly divide M
auto NN = 64;  // Tile size along N, assumes to evenly divide N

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

- **代码含义**：外层 `METAPIPE` 沿 $M$ 维度以分块大小 $MM = 256$ 遍历并加载矩阵 $A$ 的行带 `a_tile`（形状 $MM \times K$）；内层 `METAPIPE` 沿 $N$ 维度以分块大小 $NN = 64$ 流式加载矩阵 $B$ 的列带 `b_tile`（形状 $K \times NN$），复用已在片上的 `a_tile` 完成分块矩阵乘 `MAT_MUL`，经 `BUFFER(c)` 缓存输出分块 `c_tile`（形状 $MM \times NN$）后由 `STORE_TILE` 写回 $C$。

---

### Slide 19 · 矩阵乘法元流水线的逻辑数据流图

![Slide 19：Matmul Metapipe 的嵌套代码、矩阵分块几何与片内外缓冲区数据流图](/assets/slides/lec12/slide-19.jpg)

本页将矩阵乘法的嵌套 `METAPIPE` 代码与矩阵几何切分、逻辑数据流图一一对应：

```cpp
METAPIPE(M, MM) {
  a_tile = LOAD_TILE(A, a_tile_shape)
  METAPIPE(N, NN) {
    b_tile = LOAD_TILE(B, b_tile_shape)
    c = MAT_MUL(a_tile, b_tile, row_par = 4)
    c_tile = BUFFER(c)
    STORE_TILE(C, c_tile)
  }
}
```

- **左下矩阵分块示意**：矩阵 $A$ 取高 $MM$、宽 $K$ 的水平红虚线分块，矩阵 $B$ 取高 $K$、宽 $NN$ 的垂直红虚线分块，两者相乘生成输出矩阵 $C$ 中 $MM \times NN$ 的子块。
- **右侧逻辑数据流图**：
  - 深蓝色方块代表**片外缓冲区**（Off-chip Buffer：$A$、$B$、$C$）；
  - 浅蓝色方块代表**片上缓冲区**（On-chip Buffer：`a_tile`、`b_tile`、`c_tile`）；
  - 外层浅橙色阴影对应外层 `METAPIPE(M, MM)`，将 `A` 通过 `LOAD_TILE` 载入 `a_tile`；内层灰色阴影对应内层 `METAPIPE(N, NN)`，将 `B` 经 `LOAD_TILE` 载入 `b_tile`，与 `a_tile` 共同输入 `MAT_MUL`，结果存入 `c_tile` 并经 `STORE_TILE` 写回片外 `C`。

---

### Slide 20 · 矩阵乘法元流水线的物理硬件映射

![Slide 20：Matmul Metapipe 映射到 AGCU、PMU 与 4 个并行 PCU 的物理结构图](/assets/slides/lec12/slide-20.jpg)

本页展示上一页的逻辑数据流图如何精确落地为 SN40L RDU 上的物理硬件单元（代码与左下矩阵切分示意与 Slide 19 相同，保留 `row_par = 4` 参数）：

- **片外访存门户（`AGCU`）**：
  - 读入 $A$ 的 `LOAD_TILE` 映射为外层 `AGCU`；
  - 读入 $B$ 的 `LOAD_TILE` 与写回 $C$ 的 `STORE_TILE` 分别映射为内层读写 `AGCU`。
- **片上缓冲（`PMU`）**：`a_tile`、`b_tile`、`c_tile` 各自映射为片上 `PMU` 双缓冲区。
- **并行计算阵列（4 个 `PCU`）**：参数 `row_par = 4` 将 `MAT_MUL` 展开为 4 个并行的 `PCU` 单元——`a_tile` 从左侧流式分发进入 4 个 `PCU`，`b_tile` 同时广播到这 4 个 `PCU`，各 `PCU` 计算结果汇总写入 `c_tile` 对应的 `PMU`，再由底部的 `AGCU` 写回片外缓冲区 `C`。

---

### Slide 21 · FlashAttention 元流水线空间映射

![Slide 21：FlashAttention 分块计算、PMU/PCU 空间布局与多 Tile 流水时空图](/assets/slides/lec12/slide-21.jpg)

本页展示了 **FlashAttention** 在可重构数据流架构上如何被编译为完整的元流水线（**MetaPipeline = Streaming Dataflow**）：

- **上方计算流程（FlashAttention）**：
  - 输入 $Q\ (N \times d)$ 与 $K\ (N \times d)$ 相乘形成注意力矩阵 $A = QK^T\ (N \times N)$，在逻辑上被切分为 `Tile 0` 至 `Tile 15` 共 16 个分块；
  - 依次流经 `Mask`（$A = \text{mask}(A)$）、`Softmax`（$A = \text{sm}(A)$）、`Dropout`（$A = \text{do}(A)$），最后与 $V\ (N \times d)$ 相乘输出 $O = AV\ (N \times d)$。
- **左下硬件空间布局**：
  - 芯片网格被划分为首尾相连的专用功能区域：`QK^T`（橙色框）、`Mask`（浅蓝框）、`Softmax`（浅绿框）、`Dropout`（浅蓝框）与 `× V`（橙红框）。
  - 图中红色路径清晰展示了不同分块在同一时刻占据不同片上区域：`Tile 4` 正处于 `QK^T`，`Tile 3` 位于 `Mask`，`Tile 2` 位于 `Softmax`，`Tile 1` 位于 `Dropout`，`Tile 0` 位于 `× V`。
  - **关键机制**：**基于令牌控制的数据流执行 $\Rightarrow$ 无需基于锁的同步**（Dataflow execution with token control $\Rightarrow$ no lock-based synchronization）。
- **右下时空流水线图**：
  - 纵轴列出 `Tile 0` 至 `Tile 4`，每个 Tile 依次经过 `QK^T` $\to$ `PMU` $\to$ `Mask` $\to$ `PMU` $\to$ `Softmax` $\to$ `PMU` $\to$ `Dropout` $\to$ `PMU` $\to$ `× V`。
  - 黄色垂直高亮切片表明，在流水线满载的任一时间窗口内，5 个连续分块（Tile 0 到 Tile 4）分别在 5 个计算级上完全并行执行。

---

### Slide 22 · Llama 3.1 8B 完整计算图剖析

![Slide 22：Llama 3.1 8B 整体流水结构及单个解码器层的完整算子展开图](/assets/slides/lec12/slide-22.jpg)

本页以 **Llama 3.1 8B** 为实际工业级大模型案例，展开其端到端推理计算图：

- **顶层模型结构**：`Embedding` $\to$ `Decoder 0` $\to$ `Decoder 1` $\to$ `Decoder 2` $\to \cdots \to$ `Decoder 31`（共 32 层解码器）$\to$ `Classifier` $\to$ `Sampling`。
- **单个解码器层展开**（输入 $x_{d-1}$，输出 $x_d$）：
  1. **注意力子层**：$x_{d-1}$ 经 `RMS Norm` 后，分别与权重 $W_q$、$W_k$、$W_v$ 执行 `Q GEMM`、`K GEMM`（接 `transpose`）与 `V GEMM`；随后经过 `QK matmul` $\to$ `Scale Maskfill` $\to$ `Softmax` $\to$ `PV matmul` $\to$ `O GEMM`（权重 $W_o$）$\to$ 跨卡 `AllReduce`。
  2. **前馈网络子层（SwiGLU MLP）**：输出一路走残差连接直接到达后方 `Add`，另一路经第二个 `RMS Norm` 后，分别与 $W_{\text{gate}}$ 和 $W_{\text{up}}$ 执行 `Gate GEMM`（接 `SilU`）与 `Up GEMM`，两者经逐元素乘法 `Mul` 汇合，再经 `Down GEMM`（权重 $W_{\text{down}}$）$\to$ 残差相加 `Add` $\to$ 第二个 `AllReduce`，得到本层输出 $x_d$。

---

### Slide 23 · GPU 上受限的算子融合（TensorRT-LLM 剖析）

![Slide 23：Llama 3.1 8B 在 GPU（TensorRT-LLM）上被切分为 K1–K10 共 10 个独立核函数](/assets/slides/lec12/slide-23.jpg)

- **GPU 上的有限算子融合：基于 TensorRT-LLM 运行 Llama 3.1 8B**（Limited Kernel Fusion on GPUs: Llama3.1 8B with Tensor-RT LLM）
- **核函数切分现状**：即便经过高度优化的 TensorRT-LLM，单个解码器层仍被迫拆分为 `K1` 至 `K10` 共 **10 个独立核函数**（绿色竖条分段）：
  - `K1`：`RMS Norm`
  - `K2`：`Q / K / V GEMM`
  - `K3`：`FlashAttention`（融合 `transpose`、`QK matmul`、`Scale Maskfill`、`Softmax`、`PV matmul`）
  - `K4`：`O GEMM`
  - `K5`：`AllReduce`
  - `K6`：`RMS Norm`
  - `K7`：`Gate GEMM` + `Up GEMM`
  - `K8`：`SilU` + `Mul`
  - `K9`：`Down GEMM` + `Add`
  - `K10`：`AllReduce`
- **三大性能痛点**（原页红字强调）：
  - **低算子融合度**（Low kernel fusion）
  - **低数据局部性**（Low data locality）——相邻核函数之间必须将中间激活写回 HBM 再重新读出
  - **高核函数启动与同步开销**（High Launch and Synchronization Overheads）

---

### Slide 24 · RDU 将整个解码器融合为单个核函数

![Slide 24：SambaNova SN40L RDU 利用 5 倍片上 SRAM 优势将整个 Llama 3.1 解码器融合为单个核函数 K0](/assets/slides/lec12/slide-24.jpg)

- **RDU 将整个解码器融合进一个核函数！**（RDU Fuses Entire Decoder into One Kernel!）
- **Llama 3.1 8B 激进算子融合**（Llama3.1 8B with aggressive kernel fusion）：整个解码器层（从入口 `RMS Norm` 到末尾 `AllReduce`）全部装入单个数据流核函数 **`K0`** 中。
- **5 倍片上 SRAM 优势**（5x SRAM Advantage）：
  - **SN40L：520 MB** vs **H100：100 MB**
  - 数据流算子融合消除了数 GB 规模的片外中间结果搬运流量（Dataflow fusion eliminates GBs of off-chip intermediate result traffic）。
- **三大核心收益**（原页绿字强调）：
  - **高算子融合度**：每个解码器仅需一次核函数调用（High kernel fusion: One kernel call per decoder）$\Rightarrow$
  - **高数据局部性**（High data locality）
  - **零额外核函数启动开销**（Zero Kernel extra launch overheads）

---

### Slide 25 · 核函数循环（Kernel Loop）与 HBM 带宽利用率跃升

![Slide 25：Kernel Loop 实现跨解码器层的权重加载与计算完全重叠，并对比 8xH100 与 SN40L-16 的 HBM 带宽利用率](/assets/slides/lec12/slide-25.jpg)

- **异步内存访问与计算**（Asynchronous memory and compute）
  - HBM 带宽是自回归推理性能的核心瓶颈（HBM BW limits inference performance）；
  - 将权重加载与计算完全重叠（Completely overlap weight load and compute）；
  - 让 HBM 始终处于满载工作状态（Keep HBM busy all the time）。
- **所有解码器合并为一次核函数调用**（One kernel call for all decoders）
  - RDU 上生成每个 token 仅需 **3 次** 核函数调用（3 calls per token on RDU）；
  - GPU 上生成每个 token 需要约 **800 次** 核函数调用（~800 calls per token on GPU）；
  - 核函数调用次数减少超过 **100 倍**（100x fewer kernel calls）。
- **左下时序图解析（Kernel Loop）**：
  - **单解码器模式（1 Decoder）**：`Launch Overhead` $\to$ `Weight Load` $\to$ `Compute` $\to$ `Sync`，串行执行且每次都伴随启动与同步开销。
  - **4 解码器核循环（4 Decoders）**：整个 `K0` 通过闭环 `Kernel Loop` 连续遍历多层解码器；仅在开头付出一次 `Launch Overhead` 和末尾一次 `Sync`，同时第 $i$ 层的 `Compute` 与第 $i+1$ 层的 `Weight Load` 完全重叠，彻底消除 HBM 空泡。
- **右下柱状图解析（`% HBM bandwidth utilized`，越高越好）**：

| 工作负载配置 | 8×H100（绿色） | SN40L-16（橙色） |
| :--- | :--- | :--- |
| `Llama3.1-8B-4K-BS1` | 20% | **72%** |
| `Llama3.1-8B-4K-BS8` | 19% | **63%** |
| `Llama3.1-70B-4K-BS1` | 48% | **88%** |
| `Llama3.1-70B-4K-BS8` | 44% | **82%** |

---

### Slide 26 · 数据流带来高性能：端到端吞吐与时延拆解

![Slide 26：2x/4x/8x H100 与 SN40L-8/16 的推理吞吐量（Tokens/s）及单 Token 时延拆解对比](/assets/slides/lec12/slide-26.jpg)

- **数据流 $\Rightarrow$ 高性能**（Dataflow $\Rightarrow$ High Performance）
- **重叠计算、内存访问与片间通信**（Overlap compute, memory access, chip-to-chip communication）
  - 将 `AllReduce` 与权重加载和计算完全重叠（Fully overlap allreduce with weight load and compute）；
  - `AllReduce` 不占用任何 HBM 容量或带宽（Allreduce does not consume HBM capacity or bandwidth）。
- **上方柱状图：推理生成速率**（`Tokens / s`，越高越好）：
  - `2× H100`：205 tokens/s
  - `4× H100`：265 tokens/s
  - `8× H100`：293 tokens/s
  - `SN40L-8`：**584 tokens/s**
  - `SN40L-16`：**1140 tokens/s**（呈现近乎完美的线性扩展）
- **下方堆叠柱状图：单输出 Token 时延拆解**（`Time per Output Token (us)`，越低越好）：
  - `2× H100`：**4462.4 μs**（蓝色 `GEMMs` 占主导，叠加红色 `SDPA`、黄色 `RMSNorm/SilU/Mul`、绿色 `AllReduce` 与橙色 `Non-decoder ops`）
  - `4× H100`：**3353.6 μs**（随着卡数增加，`GEMMs` 缩短，但 `AllReduce` 占比上升）
  - `8× H100`：**2863.5 μs**（`AllReduce` 与非解码器开销成为显著瓶颈，扩展收益递减）
  - `SN40L-8`：**1666.7 μs**（青色 `Fused Decoder` 将所有解码器计算与 `AllReduce` 高度融合重叠，几乎看不到独立的 `AllReduce` 或小算子碎片开销，其余仅为橙色 `Non-decoder ops` 与极薄的紫色 `Synchronization`）

---

### Slide 27 · 阶段小结：面向 AI 模型的专用硬件与编程范式

![Slide 27：专用 AI 硬件与编程模型阶段总结（附 H100、SN40L 与 1024 芯片 TPU v3 超算配图）](/assets/slides/lec12/slide-27.jpg)

本页对前半讲的专用 AI 硬件与编程模型进行系统回顾，并配以 NVIDIA `H100`、SambaNova `SN40L` 以及 `TPU supercomputer (1024 TPU v3 chips)` 实物照片：

- **专用硬件高效执行核心 AI 计算**（Specialized hardware for executing key AI computations efficiently）：
  - 配备大规模/大量的矩阵乘法单元，通常以**脉动阵列**（systolic arrays）实现；
  - 定制化/可配置的数据通路，可在处理单元之间直接传递中间计算结果——即通过在芯片上进行**空间排布**（laying it out spatially on the chip）来调度计算；
  - 配备大容量片上存储（on-chip storage），以支持对中间结果的超高速访问。
- **H100 路线**：异步计算与内存机制 $\Rightarrow$ **复杂的编程模型**
  - 需要借助 **ThunderKittens** 及其他 DSL 来管理底层并发复杂度。
- **SN40L 路线**：结合元流水线的数据流模型 $\Rightarrow$ **更简洁的编程模型**
  - 依赖高度精密的编译器对计算图进行优化并映射到数据流硬件。
- **共同的底层铁律**：必须最大限度降低同步开销，才能释放极致的硬件性能（Minimizing synchronization overheads required for high performance）。

---

## 五、AI 算力趋势、集群架构与集合通信原语（Slides 28–34）

### Slide 28 · AI 进步高度依赖硬件算力的指数级演进

![Slide 28：Epoch AI 统计——2014 年以来算力扩展（1.7e7 倍）与算法进步（2.2e4 倍）对有效算力的相对贡献](/assets/slides/lec12/slide-28.jpg)

- **AI 进步依赖硬件提升**（AI Progress Relies on Hardware Improvement）
- **图表解析（Epoch AI：算力扩展与算法进步的相对贡献）**：
  - 纵轴为相对 2014 年的**有效算力**（Effective compute, Relative to 2014，对数刻度 $10^0$ 至 $10^{12}$），横轴为年份（2014–2023）。
  - 下方青绿色区域代表**算力扩展**（Compute scaling），贡献了高达 **$1.7 \times 10^7$ 倍**的增长（图中标注了 `LSTM`、`GPT-2`、`Turing-NLG`、`OPT-175B`、`Chinchilla` 等里程碑模型）；
  - 上方淡蓝色区域代表**算法进步**（Algorithmic progress），叠加贡献了 **$2.2 \times 10^4$ 倍**的等效提升。
  - 两者共同推动前沿 AI 的有效算力跨越超过 11 个数量级，其中底层硬件与集群算力规模是占比最大的驱动引擎。

---

### Slide 29 · 几乎全部算力（TFLOPS）都集中在张量核心中

![Slide 29：2016–2024 年 NVIDIA GPU（P100 至 B200）张量核心与通用计算单元算力占比演进](/assets/slides/lec12/slide-29.jpg)

- **全部 TFLOPS 都来自 Tensor Core**（All the TFLOPS are in the Tensor Cores）
- **图表解析**：纵轴为峰值算力（`TFLOPs`，0 至 5000），横轴为 2016–2024 年五代 NVIDIA 数据中心 GPU，对比蓝线（`Tensor core`）与红线（`General` 通用标量/向量算力）：

| GPU 型号（发布年份） | Tensor Core 占总算力比例 | 趋势解读 |
| :--- | :--- | :--- |
| **P100（2016）** | **0%** | 尚未引入专用 Tensor Core |
| **V100（2018）** | **89%** | 首次引入 Tensor Core，算力重心瞬间迁移 |
| **A100（2020）** | **94%** | 低精度矩阵算力进一步主导芯片面积与功耗 |
| **H100（2022）** | **96%** | Tensor Core 逼近 2000 TFLOPs，通用算力近乎贴底 |
| **B200（2024）** | **98%** | Tensor Core 跃升至 ~5000 TFLOPs，相比 2016 年整体提升约 **$5 \times 10^2$ 倍**（约 500 倍） |

---

### Slide 30 · AI 训练集群规模的指数级扩张

![Slide 30：Epoch AI 统计——2016 至 2026 年前沿 AI 模型训练所用硬件数量散点图](/assets/slides/lec12/slide-30.jpg)

- **AI 集群规模**（AI Cluster Size）
- **图表解析（Epoch AI：硬件数量 vs 发布日期，`Hardware quantity vs publication date`）**：
  - 纵轴为训练所使用的加速器数量（对数刻度：1、10、100、1k、10k、100k），横轴为模型发布年份（2016–2026），粉色圆点标识各时期规模前 3 的前沿训练任务（`Top 3`），青色圆点为其他模型（`Other models`）。
  - 图中清晰勾勒出十年间的集群跃迁轨迹：2017 年 `NASv3 (CIFAR-10)` 接近 1k 芯片；2018 年 `AlphaZero` 约 5k；2019–2020 年 `RoBERTa Large`（1k）、`OpenAI Five`、`GPT-3`（~10k）；2021–2022 年 `ViT-G/14`、`Megatron-Turing NLG 530B`、`PaLM (540B)`；2023–2024 年 `GPT-4`、`Amazon Titan`、`Gemini 1.0 Ultra`、`Llama 3.1-405B` 迈入数万卡级；至 2025 年最新前沿训练集群已突破 **10 万卡（100k+）** 大关。
  - 来源：`epoch.ai`（CC-BY）。

---

### Slide 31 · 纵向扩展（Scale Up）与横向扩展（Scale Out）

![Slide 31：GPU 数据中心网络基础——节点内 Scale Up 与跨节点 Scale Out 架构对比](/assets/slides/lec12/slide-31.jpg)

- **Scale Up 与 Scale Out**（Scale Up and Scale Out）
- **左侧图示（SCALE UP，纵向扩展）**：
  - 在单个服务器节点（`Node 0`、`Node 1` 等虚线框）内部，将多颗 GPU（如单机 8 颗 GPU）通过超高带宽、低延迟的局部互连（如 NVLink/NVSwitch）紧耦合为一个共享高带宽域；各节点再向上接入叶交换机（`Leaf Network Switch`）与脊交换机（`Spine Network Switch`）。
- **右侧图示（SCALE OUT，横向扩展）**：
  - 当单节点（或单个 Scale-Up 域）算力与显存不足时，通过多级叶-脊数据中心网络（如 InfiniBand 或高速以太网）横向连接成百上千个计算节点，构建超大规模 AI 集群。
- **图片来源**：Both figures from `https://creativestrategies.com/gpu-networking-basics/`

---

### Slide 32 · NVIDIA DGX SuperPOD 模块化集群架构

![Slide 32：千卡级 NVIDIA DGX SuperPOD 模块化架构及计算/存储双胖树网络拓扑](/assets/slides/lec12/slide-32.jpg)

本页以 **1K GPU DGX SuperPOD** 为蓝本，展示现代 AI 数据中心的典型模块化工程架构：

- **1K GPU SuperPOD 集群**（1K GPU SuperPOD Cluster）
  - 单个 GPU POD 包含 **140 个 DGX A100 节点**（总计 **1,120 颗 GPU**）；
  - 一级高速存储：配备 Lustre 并行文件系统的 **DDN AI400x**；
  - 网络：Mellanox HDR **200 Gb/s InfiniBand** 全胖树（Full Fat-tree）拓扑；
  - 面向 AI 与 HPC 工作负载深度优化的网络架构。
- **DGX A100 计算节点**（DGX A100 Nodes）
  - 2 颗 AMD 7742 EPYC CPU + 8 颗 A100 GPU；
  - 节点内采用 **NVLINK 3.0 全互连交换芯片**（Fully Connected Switch）；
  - 配备 **8 个计算用 + 2 个存储用 HDR InfiniBand 端口**。
- **高速互连网络**（A Fast Interconnect）
  - 模块化 InfiniBand 胖树架构（Modular IB Fat-tree）；
  - **计算网络与存储网络物理分离**（Separate network for Compute vs Storage）；
  - 支持自适应路由（Adaptive routing）与 **SHARP v2** 在网计算卸载（support for offload）。
- **右侧拓扑图解析**：顶部标识 `1K GPU POD`，内部并列两大独立三层胖树网络——左侧计算网由 `Leaf Switches` $\leftrightarrow$ `Spine Switches` $\leftrightarrow$ `Distributed Core Switches` 连接 `DGX A100 #1` 至 `#140` 的 8 个计算口；右侧存储网由 `Storage Leaf Switches` $\leftrightarrow$ `Storage Spine Switches` $\leftrightarrow$ `Distributed Core Switches` 连接各节点的 2 个存储口与 `Storage` 阵列。

---

### Slide 33 · 消息传递集合通信原语：AllReduce、ReduceScatter 与 AllGather

![Slide 33：AllReduce 等价于 ReduceScatter 加 AllGather 的集合通信语义图解](/assets/slides/lec12/slide-33.jpg)

- **基本记号**：`rank` = 加速器节点（rank = accelerator node），图中以 4 个节点（`rank 0` 到 `rank 3`）为例。
- **AllReduce（全局归约）**：
  - 初始时各节点分别持有完整长度的输入数组 `in0`（蓝）、`in1`（红）、`in2`（绿）、`in3`（黄）；
  - 执行完成后，每个节点都获得相同的完整归约输出 `out`，满足 $\text{out}[i] = \sum_X \text{in}X[i]$。
- **等价分解**：$$\text{AllReduce} = \text{ReduceScatter} + \text{AllGather}$$
  - **ReduceScatter（归约散射）**：将每个节点的输入均分为 4 份，对第 $Y$ 份执行跨节点求和并仅存放到 `rank Y` 上，即 $\text{out}Y[i] = \sum_X \text{in}X[Y \times \text{count} + i]$。
  - **AllGather（全局收集）**：每个节点将自己持有的分片 `in0`、`in1`、`in2`、`in3` 广播拼接给所有节点，使每个节点都获得完整数组 $\text{out}[Y \times \text{count} + i] = \text{in}Y[i]$。

---

### Slide 34 · 消息传递集合通信原语：All-to-All

![Slide 34：4 个 Rank 之间执行 All-to-All 分布式矩阵转置式数据重排的示意图](/assets/slides/lec12/slide-34.jpg)

- **All-to-All（全对全通信）**：所有节点两两之间互相发送不同的专属数据块，在语义上等价于跨节点的**分布式矩阵转置**。
- **图示数据变换对照**：

| 节点 | 通信前持有的数据块 | 通信后持有的数据块 |
| :--- | :--- | :--- |
| **rank 0** | `A0` `A1` `A2` `A3` | `A0` `B0` `C0` `D0` |
| **rank 1** | `B0` `B1` `B2` `B3` | `A1` `B1` `C1` `D1` |
| **rank 2** | `C0` `C1` `C2` `C3` | `A2` `B2` `C2` `D2` |
| **rank 3** | `D0` `D1` `D2` `D3` | `A3` `B3` `C3` `D3` |

`All-to-All` 是混合专家模型（MoE）中**专家并行**（Expert Parallelism）将不同 token 动态路由至对应专家芯片的核心通信原语。

---

## 六、大模型多维并行映射与计算-通信重叠（Slides 35–44）

### Slide 35 · Transformer 架构回顾（LLaMA 层结构）

![Slide 35：LLaMA Transformer 模型的整体堆叠及单个 Transformer 层（MHA + MLP）结构图](/assets/slides/lec12/slide-35.jpg)

本页回顾大语言模型的核心骨架——**LLaMA 风格的 Transformer 层**：

- **左侧整体链路**：`Input Tokens` $\to$ `Embedding` $\to$ `Transformer Layer 1` $\to$ `Transformer Layer 2` $\to \cdots \to$ `Transformer Layer L` $\to$ `Prediction Head` $\to$ `Next Token`。
- **右侧单层展开（`Transformer Layer (LLaMA)`）**：
  - **MHA（多头注意力）子块**：`Hidden States` 经 `Normalization` 后分别通过 $W_Q$、$W_K$（追加至 `Kcache`）、$W_V$（追加至 `Vcache`）投影；$Q$ 与 $K$ 经批量矩阵乘（方框 `×`，`Batched Matrix Matmul`）和 `Softmax` 后，再与 $V$ 做批量矩阵乘并经输出投影 $W_O$，最后通过逐元素加法（圆圈 `+`，`Elementwise Add`）完成残差连接。
  - **MLP（前馈网络）子块**：经第二个 `Normalization` 后，一路通过 `Gate`（$W_G$）接 `SiLU` 激活，另一路通过 `Up`（$W_U$），两路经逐元素乘法（圆圈 `×`，`Elementwise Multiply`）融合后送入 `Down`（$W_D$），最后经残差 `Elementwise Add` 输出至下一层。

---

### Slide 36 · AI 模型中的多维并行空间在哪里？

![Slide 36：在权重张量、激活张量三维空间及模型层级上划分 EP、TP、SP、CP、DP、PP 六类并行方式](/assets/slides/lec12/slide-36.jpg)

本页从**权重张量**、**激活张量**与**网络层深度**三个视角，全景展示大模型中的六大并行维度：

1. **权重张量切分（Weight Tensor）**：将不同专家权重（`E0`、`E1`）分配到不同设备 $\Rightarrow$ **专家并行**（Expert Parallel, EP）。
2. **激活张量三维立方体切分（Activation Tensor）**：
   - 沿隐藏层维度（`Hidden_dim`）切分 $\Rightarrow$ **张量并行**（Tensor Parallel, TP）；
   - 沿序列长度维度（`sequence_dim`）切分 $\Rightarrow$ **序列并行**（Sequence Parallel, SP）与**上下文并行**（Context Parallel, CP）；
   - 沿批大小维度（`Batch_dim`）切分 $\Rightarrow$ **数据并行**（Data Parallel, DP）。
3. **模型层间切分**：将串行堆叠的 `Layer0` $\to$ `Layer1` $\to$ `Layer2` 分配到不同设备 $\Rightarrow$ **流水线并行**（Pipeline Parallel, PP）。

---

### Slide 37 · 并行策略与底层集合通信原语的对应关系

![Slide 37：四种核心模型/数据并行策略及其对应的集合通信原语对照表](/assets/slides/lec12/slide-37.jpg)

不同的并行切分方式决定了芯片间截然不同的通信模式：

| 并行策略（Model Parallelism） | 对应通信原语（Communication Primitives） |
| :--- | :--- |
| **张量并行**（Tensor Parallel, TP） | `Reduce-Scatter (RS)` + `All-Gather (AG)`，或 `All-Reduce (AR)` |
| **流水线并行**（Pipeline Parallel, PP） | 点对点 `Send-Receive`（发送-接收） |
| **专家并行**（Expert Parallel, EP） | `All-to-All`（全对全通信） |
| **数据并行**（Data Parallel, DP） | `Reduce-Scatter (RS)` + `All-Gather (AG)`，或 `All-Reduce (AR)` |

---

### Slide 38 · 分布式矩阵乘法映射示例（沿 $K$ 维切分）

![Slide 38：分布式 GEMM 将归约维度 K 切分到 4 颗 RDU 并经 Reduce-Scatter 合并的示意图](/assets/slides/lec12/slide-38.jpg)

本页以一个具体的大规模分布式矩阵乘法为例，阐释张量并行的底层映射：

- **运算定义**：$\text{inputA}[M \times K] \times \text{inputB}[K \times N] = \text{out}[M \times N]$
- **张量尺寸**：$\text{BS} = 16,\ M = 24576,\ K = 131072,\ N = 8192$
- **映射方案**：将归约维度 $K$ 均匀切分到 $S$ 颗 RDU 上（Mapping: Distribute $K$ dimension across $S$ RDUs）：
  - 每颗芯片上的局部矩阵乘法尺寸为：$[M \times K/S] \times [K/S \times N] = [M \times N]$；
  - $S$ 颗芯片各自产生一个尺寸为 $[M \times N]$ 的部分和结果（partial results）；
  - 通过 **$S$ 路 Reduce-Scatter** 合并各芯片的部分和结果。
- **图示解析（以 4 颗 RDU 为例，Scale-up mapping）**：
  - 左侧单一 `GEMM`（`inA [M×K]` $\times$ `inB [K×N]` $\to$ `out [M×N]`）被映射到右侧 4 颗 RDU；
  - 每颗 RDU 持有 `inA [M×K/4]` 与对应的 `inB_0..3 [K/4×N]`，各自独立执行本地 `GEMM` 生成部分和 `out0` 至 `out3`（尺寸均为 `[M×N]`），随后底部跨 4 颗芯片的紫色 `Reduce-scatter` 条将其规约合并为最终输出 `out`。

---

### Slide 39 · 计算与通信重叠（Llama 3.1 8B 流水线化 AllReduce）

![Slide 39：Llama 3.1 8B 在双 RDU 上通过 AGCU/PCU/PMU 直接流水化重叠 Down GEMM、Add 与 AllReduce，全程零 HBM 通信流量](/assets/slides/lec12/slide-39.jpg)

- **计算-通信重叠：流水线化 AllReduce 与计算并行，零 HBM 流量！**（Pipelined AllReduce with Compute, no HBM traffic!）
- **图示解析（以 Llama 3.1 8B 解码器末端 `Down GEMM` $\to$ `Add` $\to$ `AllReduce` 为例，局部放大双卡 `RDU 0` 与 `RDU 1` 的数据流）**：
  - 底部图例：紫色方块为 `AGCU`，白色方块为 `PCU`，蓝色方块为 `PMU`，绿色竖条为片外 `HBM`。
  - 在 `RDU 0` 与 `RDU 1` 上，权重由 `HBM` 经 `AGCU` 流式送入 `PMU` 和执行 `Down GEMM` 的 `PCU`，计算结果直接经片上 `PMU` 送入 `Add` 单元与残差相加；
  - 紧接着，`Add` 输出的分块数据**不写回 HBM**，而是立即送入 `AllReduce` 区域——一方面留存在本地路径，另一方面通过紫色 `AGCU` 跨芯片直发给对端 RDU；对端传来的数据经 `AGCU` 接收后直接与本地数据在 `+` 节点完成规约，写入下游 `PMU`。
- **底层背景总结**：
  - **高算子融合度**：所有解码器合并为一次核函数调用（`K0`）$\Rightarrow$ **零核函数启动与同步开销**（图中 `sync` 节点均被打上红色禁止符号）与**高数据局部性**。

---

### Slide 40 · 计算-通信重叠的重要性：概念性扩展分析

![Slide 40：8、16、32 芯片规模下无重叠（GPU）与有重叠（RDU）的计算与通信时间占比对比](/assets/slides/lec12/slide-40.jpg)

本页以概念性甘特图对比随着芯片插槽数（sockets）从 8 增至 16、32 时，**无重叠**（GPU）与**有重叠**（RDU）的扩展特性（浅灰条表示 `Computation`，深灰条表示 `Communication`）：

- **无重叠（Without Overlap, GPU）**：
  - `8 sockets`：计算时间占主体，通信时间较短；
  - `16 sockets`：计算时间减半，但通信时间略有增加，占比大幅抬升；
  - `32 sockets`：计算时间进一步减半，此时串行执行的**通信时间反而超过计算时间**，成为决定总延时的绝对瓶颈。
- **有重叠（With Overlap, RDU）**：
  - 在 8、16、32 sockets 规模下，细粒度的分块通信（下方密集竖条）几乎完全隐藏在并行推进的计算时间条之下，整体端到端时延几乎随芯片数线性缩短。
- **页面核心结论**：
  - 在 GPU 上，随着插槽数增加，通信时间随之增长（Communication time increases on GPUs with more sockets）；
  - 若缺乏重叠机制，通信将演变为核心瓶颈（Communication becomes the bottleneck without overlap）；
  - GPU 必须依赖极高带宽的片间互连，才能维持高算力利用率（GPUs need large interconnect bandwidth to get high utilization）。

---

### Slide 41 · 计算-通信重叠的量化收益（RDU 实测数据）

![Slide 41：8、16、32 颗 RDU 集群上计算-通信重叠的量化吞吐与硬件利用率实测表](/assets/slides/lec12/slide-41.jpg)

本页给出分布式矩阵乘基准测试在 8、16、32 颗 RDU 规模下的完整量化评估：

- **基准张量维度**（Benchmark Tensor Dimensions）：$\text{BS} = 16,\ M = 24576,\ K = 131074,\ N = 8192$（注：原页表格写为 131074，对应 Slide 38 中的 $K = 131072$）
- **基准测试总计算量**（Total Benchmark TFLOPs）：**844.44 TFLOPs**

| 性能指标 | 8 颗 RDU | 16 颗 RDU | 32 颗 RDU |
| :--- | :--- | :--- | :--- |
| **系统总峰值算力**（Total System TFLOPs） | 12,744 | 25,488 | 50,976 |
| **100% 利用率下的计算屋顶线时间**（Compute roofline time @100% utilization, ms） | 66.3 | 33.1 | 16.5 |
| **100% 链路利用率下的 Reduce-Scatter 时间**（Reduce-scatter time @100% link utilization, ms） | 8.6 | 9.7 | 15.0 |
| **无重叠时的理论峰值利用率上限**（Theoretical Peak utilization without overlap） | 88.5% | 77% | **52%** |
| **开启重叠后的实测利用率**（Measured Utilizations with overlap） | **72%** | **75%** | **79%** |

- **核心结论**：得益于计算与通信的深度重叠，即便扩展至 **32 颗芯片**（此时无重叠的理论利用率天花板已骤降至 52%），系统仍能持续保持 **70% 以上（实测 79%）** 的有效硬件利用率（Sustained 70+% utilization across 32 sockets due to compute-communication overlap）。

---

### Slide 42 · 流水线并行与训练中的“流水线气泡”问题

![Slide 42：朴素流水线并行在 4 个 Worker 上前向与反向传播导致严重空闲气泡的时序图](/assets/slides/lec12/slide-42.jpg)

- **流水线并行与训练**（Pipeline Parallelism and Training）
- **朴素流水线并行的两大缺陷**：
  - **计算资源严重利用不足**（Under-utilization of compute resources）
  - **整体训练吞吐率低下**（Low overall throughput）
- **图示解析**：
  - **左侧依赖图**：模型被按层切分至 `Worker 1`（`op1`）至 `Worker 4`（`op4`）。蓝色方块表示**前向传播**（Forward Pass，自上而下依次流向 `loss`），绿色方块表示**反向传播**（Backward Pass，从 `loss` 自下而上依次回传梯度，通常耗时约为前向的 2 倍）。
  - **右侧时空甘特图**：以批次 1 为例，任意时刻 4 个 Worker 中只有 1 个处于工作状态（蓝格或绿格），其余 3 个全部处于斜线阴影所示的**空闲**（`Idle`）状态，直到批次 1 的反向传播完全返回 `Worker 1` 后，批次 2 才能启动，造成了极为庞大的流水线气泡（bubble）。

---

### Slide 43 · 细粒度流水线并行（Micro-batch 流水调度）

![Slide 43：将 Mini-batch 切分为多个 Micro-batch 以大幅压缩流水线气泡的 GPipe 式调度对比图](/assets/slides/lec12/slide-43.jpg)

- **细粒度流水线并行**（Fine-grained Pipeline Parallelism）
  - **小批次**（Mini-batch）：每次参数更新迭代中处理的样本总数（the number of samples processed in each iteration）。
  - 将一个 Mini-batch 进一步切分为多个**微批次**（Divide a mini-batch into multiple micro-batches）。
  - 在多个微批次之间对前向传播与反向传播计算进行流水线化调度（Pipeline the forward and backward computations across micro-batches）。
- **右侧上下时序图对比**：
  - **上方**：未切分微批次的朴素流水线，绝大多数时隙为灰色斜线 `Idle` 气泡。
  - **下方**：将单个 Mini-batch 切分为 4 个微批次（编号 `1`、`2`、`3`、`4`）。所有输入均使用上一次流水线刷新后的同一套权重（`All inputs use weights from last flush`），微批次 1–4 紧接进入前向流水线，随后连续执行反向流水线；当所有微批次反向完成后执行一次**流水线刷新并累加梯度**（`Pipeline flush: add gradients`），更新权重并开启下一轮微批次 `5`、`6`……由此显著压缩了空闲气泡比例。

---

### Slide 44 · 张量、数据与流水线混合并行（3D 并行）的千卡级扩展

![Slide 44：从 1.7B 到 1T 参数大模型在 32 至 3072 颗 GPU 上的 3D 并行配置表与近线性扩展曲线](/assets/slides/lec12/slide-44.jpg)

本页展示了 Megatron-LM 经典的大规模 3D 并行扩展实验数据（固定配置：**序列长度 Sequence length: 2048，词表大小 Vocabulary size: 51,200**）：

| 模型参数量 | 注意力头数 | 隐藏层维度 | 层数 | 张量并行度（TP） | 流水线并行度（PP） | 模型并行度（TP×PP） | 数据并行度（DP） | GPU 总数 | 批大小（Batch size） | 峰值算力利用率（% peak flops） |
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

- **右侧曲线图解析**：双对数坐标下，横轴为 GPU 数量（50 至 5000），纵轴为实测聚合算力（`Achieved petaFLOPs per second`，5 至 1000）。从 1.7B（32 GPU）到 1T（3072 GPU）呈现出一条极其平滑的直线，最终在 3072 颗 GPU 上逼近 **500 PetaFLOPs/s**，且在模型越大、批大小越充分时，峰值利用率反而攀升至 **49%**。注意 TP 始终严格限制在单机 8 卡以内（充分利用节点内 NVLink 带宽），跨节点扩展主要交给 PP 与 DP。
- **下方设计权衡框架**：以下四个超参数共同决定了**通信总量**（amount of communication）、**流水线气泡大小**（size of pipeline bubble）以及**显存占用**（memory footprint）：
  - 流水线并行、张量并行与数据并行的并行度（Degree of pipeline, tensor, and data parallelism）
  - 流水线调度策略（Pipelining schedule）
  - 全局批大小（Global batch size）
  - 微批大小（Microbatch size）

---

## 七、能耗壁垒与 DRAM 物理微架构原理（Slides 45–66）

### Slide 45 · 降低能耗的两大核心思想

![Slide 45：降低系统能耗的两大核心原则——专用计算与减少数据搬运](/assets/slides/lec12/slide-45.jpg)

- **降低能耗思路 1**：使用**专用处理单元**——为特定任务匹配最合适的处理器（use specialized processing / use the right processor for the job）。
- **降低能耗思路 2**：**减少数据搬运**（move less data）。

---

### Slide 46 · 数据访问的高昂能耗代价

![Slide 46：计算与各级存储访问的能耗量级对比及移动端功耗预算分析](/assets/slides/lec12/slide-46.jpg)

- **移动系统设计的黄金法则**：始终竭力减少从内存中传输的数据量（Rule of thumb in mobile system design: always seek to reduce amount of data transferred from memory）。
  - 课程早先讨论减少通信是为了降低停顿（解决性能瓶颈）；现在，我们同样需要减少通信以降低**能量消耗**（energy consumption）。
- **能耗量级估算（“Ballpark” numbers）**[来源：Bill Dally (NVIDIA), Tom Olson (ARM)]：
  - 一次整数运算（Integer op）：约 **$1\text{ pJ}$** $^*$
  - 一次浮点运算（Floating point op）：约 **$20\text{ pJ}$** $^*$
  - 从片上 $1\text{ mm}$ 外的小型局部 SRAM 读取 64 bits：约 **$26\text{ pJ}$**
  - 从低功耗移动 DRAM（LPDDR）读取 64 bits：约 **$1200\text{ pJ}$**
- **右侧红字洞察**：这一悬殊对比表明，在以能效为优化目标编写代码时，**重新计算数值**往往比将其写回内存后再重新加载划算得多（Suggests that recomputing values, rather than storing and reloading them, is a better answer when optimizing code for energy efficiency!）。
- **现实推论**（Implications）：
  - 以 $10\text{ GB/s}$ 的速率从内存读取数据，仅访存功耗就高达约 **$1.6\text{ W}$**；
  - 而一部手机移动 GPU 的**全部功耗预算**仅为约 **$1\text{ W}$**（手机同时还要为 CPU、屏幕、射频基带等供电）；
  - 作为参照：iPhone 16 电池容量约为 **$14\text{ Wh}$**（注：讲者所用 MacBook Pro 笔记本电池为 **$99\text{ Wh}$**）；
  - 结论：**充分挖掘数据局部性至关重要！！！**（Exploiting locality matters!!!）
- **脚注**：$^*$ 仅指执行逻辑算术操作本身的能耗，尚未计入指令译码、从寄存器堆读取操作数等周边控制开销。

---

### Slide 47 · 搬运数据极其昂贵（性能与能耗双重瓶颈）

![Slide 47：数据搬运同时制约多核处理器性能（带宽受限）与系统能耗（Han ICLR 2016 数据）](/assets/slides/lec12/slide-47.jpg)

- **数据搬运限制性能**（Data movement limits performance）：
  - 更多处理单元（Many processing elements）
  - $=$ 更高的总体内存请求速率（higher overall rate of memory requests）
  - $=$ 对更高内存带宽的渴求（need for more memory bandwidth）
  - 结果：**带宽受限执行**（bandwidth-limited execution）。
- **数据搬运带来高昂能耗**（Data movement has high energy cost）：
  - 一次 32-bit 浮点数学运算：约 **$0.9\text{ pJ}$** $^*$
  - 一次片上局部 SRAM 访问：约 **$5\text{ pJ}$**
  - 从 LPDDR 内存加载 32 bits：约 **$640\text{ pJ}$**（超过单次浮点运算的 700 倍！）
- **右侧架构简图**：多颗 CPU `Core` 共享一条狭窄的 `Memory bus` 访问片外 `Memory`，形成天然的数据汇流瓶颈。
- **脚注**：$^*$ 来源：`[Han, ICLR 2016]`，基于 $45\text{ nm}$ CMOS 工艺假设。

---

### Slide 48 · 章节导入：如何访问 DRAM

![Slide 48：访问 DRAM——DRAM 工作原理基础教程](/assets/slides/lec12/slide-48.jpg)

- **访问 DRAM**（Accessing DRAM）
- **副标题**：关于 DRAM 工作机制的基础教程（a basic tutorial on how DRAM works）。

---

### Slide 49 · 现代计算机内存子系统层级概览

![Slide 49：从 CPU 核心、末级缓存（LLC）、内存控制器经 64-bit 总线到 DRAM 的系统结构图](/assets/slides/lec12/slide-49.jpg)

本页以自底向上的层级框图梳理访存请求的完整链路：

1. **核心**（`Core`，位于 `CPU` 内部）：发出加载与存储指令（issues loads and store instructions）。
2. **末级缓存**（`Last-level cache (LLC)`）：缓存缺失时，向内存控制器发出访存请求（issues memory requests to memory controller）。
3. **内存控制器**（`Memory Controller`）：将访存请求翻译并调度为底层 DRAM 命令（sends commands to DRAM）。
4. **64-bit 内存总线**（`64 bit memory bus`）：连接 CPU 内存控制器与片外 **`DRAM`**。

---

### Slide 50 · DRAM 存储阵列物理结构

![Slide 50：DRAM 1T1C 存储单元、2 Kbits 行宽、行缓冲区与 8-bit 数据引脚结构图](/assets/slides/lec12/slide-50.jpg)

- **存储单元物理构成**：每个比特（“bit”）由 **1 个晶体管 + 1 个电容**（1 transistor + capacitor per "bit"）组成（回顾：电容器通过存储电荷来保存二进制状态）。
- **图示核心结构**：
  - **二维存储阵列**：每一行包含 **2 Kbits**（`2 Kbits per row`），按行列网格排布；
  - **行缓冲区**（`Row buffer`，容量 `2 Kbits`）：紧贴阵列底部，通过位线（bit lines）与上方各列相连，用于锁存当前被激活的整行数据；
  - **数据引脚**（`Data pins`，位宽 `8 bits`）：从行缓冲区引出，通往内存控制器（to memory controller…）。

---

### Slide 51 · DRAM 读取操作全流程（加载单个字节）

![Slide 51：在 DDR3-1600 时序下 DRAM 完成单字节读取的预充电、行激活、列选择与数据传输四步骤](/assets/slides/lec12/slide-51.jpg)

本页以 **DDR3-1600** 内存时钟估算延迟为例，分四步拆解从 DRAM 阵列中读取目标红框字节（`We want to read this byte`）的完整过程：

1. **预充电（Precharge）**：使位线（bit lines）进入就绪状态，耗时约 **$10\text{ ns}$**。
2. **行激活（Row activation）**：选中目标行，将整行 2 Kbits 的电荷读出并传输（`Transfer row`）至底部的 `Row buffer`，耗时约 **$10\text{ ns}$**。
3. **列选择**（Column selection）与 **4. 将数据送上总线**（Transfer data onto bus）：从行缓冲区中选出目标字节（图中 8 个红色比特格），经 `8 bits` 数据引脚传往内存控制器，两步合计耗时约 **$10\text{ ns}$**。

可见，一次“冷行”读取的总延迟约为 $30\text{ ns}$，但其中前三分之二的时间都花费在预充电与行激活准备上。

---

### Slide 52 · 从已激活行中读取下一个字节（行命中）

![Slide 52：行命中时跳过预充电与行激活，直接执行列选择并将数据送上总线（约 10 ns）](/assets/slides/lec12/slide-52.jpg)

- **加载（已激活）行中的下一个字节**（Load next byte from (already active) row）
- **更低延迟的操作**：由于目标数据所在的整行 2 Kbits 已经缓存在 `Row buffer` 中，可以直接**跳过预充电（precharge）与行激活（row activation）步骤**。
- 此时仅需执行两步，总延迟降至约 **$10\text{ ns}$**：
  1. **列选择**（Column selection）
  2. **将数据送上总线**（Transfer data onto bus，经 8-bit 数据引脚传往内存控制器）

---

### Slide 53 · DRAM 访问延迟并非恒定值

![Slide 53：DRAM 最佳情况（CAS）与最差情况（PRE+RAS+CAS）延迟分析及两个关键架构问题](/assets/slides/lec12/slide-53.jpg)

- **最佳情况延迟**（Best case latency）：从已激活行读取（行命中）
  - 仅需 **列访问时间**（Column access time, **CAS**）。
- **最差情况延迟**（Worst case latency）：位线尚未就绪，且需要读取新行（行冲突）
  - 必须依次经历 **预充电（PRE）+ 行激活（RAS）+ 列访问（CAS）**。
- **预充电的物理作用**：预充电不仅使位线准备就绪，还会将行缓冲区中的内容**写回 DRAM 阵列**——因为 DRAM 读出电容电荷的过程是**破坏性读取**（read was destructive）。
- **由此引出两个核心架构问题**：
  - **问题 1**：何时执行预充电（PRE）？是在每次列访问后立即执行（闭页策略），还是仅当需要访问新行时再执行（开页策略）？
  - **问题 2**：如何有效隐藏/应对 DRAM 的高访问延迟？

---

### Slide 54 · 核心问题：访存延迟导致数据引脚利用率极低

![Slide 54：四次连续 DRAM 访问中数据引脚仅在红色 CAS 阶段忙碌的时序浪费示意图](/assets/slides/lec12/slide-54.jpg)

- **问题：访问延迟导致数据引脚利用率低下**（Problem: low pin utilization due to latency of access）
- **时序与阵列图示解析**：
  - 展示了连续四次单字节访问：`Access 1`（蓝色，需 `PRE + RAS + CAS`）、`Access 2`（橙色，与 Access 1 位于同一行，行命中仅需 `CAS`）、`Access 3`（绿色，新行，需 `PRE + RAS + CAS`）以及 `Access 4`（紫色，又一新行，需 `PRE + RAS + CAS`）。
  - 只有标注为**红色**的 `CAS` 区间，8-bit 数据引脚才真正在传输数据（`red = data pins busy`）。
- **严重后果**：数据引脚只在极小比例的时间内处于有效工作状态——这非常糟糕，因为**芯片封装的数据引脚是最稀缺的物理资源！**（This is bad since they are the scarcest resource!）

---

### Slide 55 · 优化机制一：DRAM 突发传输模式（Burst Mode）

![Slide 55：DRAM 突发模式通过单条命令连续输出多列数据以均摊 PRE 与 RAS 延迟](/assets/slides/lec12/slide-55.jpg)

- **核心思想**：用更大块的数据传输来**均摊**前置访问延迟（Idea: amortize latency over larger transfers）。
- **工作机制**：
  - 每条 DRAM 命令描述一次**批量传输**（bulk transfer）；
  - 只需经历一次 `PRE` + `RAS` + `CAS` 启动，随后连续多个时钟周期内（图中红色虚框 `rest of transfer`），同一行中连续地址的比特流源源不断地被送上 8-bit 输出引脚（Bits placed on output pins in consecutive clocks）。
- 图中 `Access 1`（长蓝条）与 `Access 2`（长橙条）显著拉长了红色有效传输时段，大幅提升了引脚占空比。

---

### Slide 56 · 优化机制二：DRAM 芯片内部多 Bank 流水线

![Slide 56：DRAM 芯片内多个 Bank 共享数据引脚并通过交错 PRE/RAS/CAS 实现高引脚利用率](/assets/slides/lec12/slide-56.jpg)

- **多存储体（Multiple Banks）结构**：单颗 DRAM 芯片内部包含多个独立的 `Bank`（图示 `Banks 0–2`），所有 Bank **共享同一组 8-bit 数据引脚**（同一时刻仅能有一个 Bank 进行数据传输）。
- **核心优势**：多 Bank 支持**访存请求的流水线化**（pipelining of memory requests）：
  - 当一个 Bank 正在通过数据引脚传输数据（红色 `CAS`）时，控制器可以同时对另一个 Bank 执行预充电（`PRE`）、激活行（`RAS`）或发送列地址；
  - 如右侧交错时序图所示：`Bank 0` 的 `CAS`、`Bank 1` 的 `CAS`、`Bank 2` 的 `CAS` 首尾无缝衔接，从而实现**极高的数据引脚利用率**（Achieves high data pin utilization）。

---

### Slide 57 · 将多颗 DRAM 芯片组织为一条内存条（DIMM）

![Slide 57：8 颗 8-bit DRAM 芯片并联组成 64-bit 总线宽度的 DIMM 内存模块](/assets/slides/lec12/slide-57.jpg)

- **示例**：8 颗 8-bit DRAM 芯片并联构成一条 **64-bit 内存总线** 的 DIMM（Dual In-line Memory Module，配右上角真实 DIMM 内存条照片）。
- **关键说明**：在内存控制器眼中，整条 DIMM 表现为一个容量更大、接口更宽的单一 DRAM 模块。它提供了更高的聚合带宽，但代价是**最小传输粒度也随之变为 64 bits**（Higher aggregate bandwidth, but minimum transfer granularity is now 64 bits）。
- **图示工作方式**：当 `Memory controller` 发出单条命令 `Read bank B, row R, column 0` 时，8 颗芯片同步激活各自的 Bank B、Row R（黄色高亮行），并同时准备输出各自第 0 列的 8-bit 数据（底部红色块），汇合构成 64-bit 总线数据。

---

### Slide 58 · 读取 64 字节（512-bit）缓存行：错误映射方式（第 1 拍）

![Slide 58：错误地址映射示意（步骤 1）——仅第 1 颗芯片传输 bits 0:7，其余 7 颗芯片闲置](/assets/slides/lec12/slide-58.jpg)

- **错误映射假设**：假设连续的物理地址被映射到**同一颗芯片的同一行**（Assume: consecutive physical addresses mapped to same row of same chip）。
- 内存控制器将 LLC 发出的请求（`Request line /w physical address X`）转换为 DRAM 的 `bank, row, column`（`Read bank B, row R, column 0`）。
- **第 1 拍现象**：只有最左侧第 1 颗芯片输出缓存行的 **`bits 0:7`**，其余 7 颗芯片对应的 56 根总线引脚全部处于闲置浪费状态。

---

### Slide 59 · 读取 64 字节缓存行：错误映射方式（第 2 拍）

![Slide 59：错误地址映射示意（步骤 2）——继续由同一颗芯片串行输出 bits 8:15](/assets/slides/lec12/slide-59.jpg)

- 该缓存行的全部数据都由**同一颗 DRAM 芯片**提供服务（All data for cache line serviced by the same chip）；
- 字节只能沿着同一组 8-bit 引脚逐拍串行发送（Bytes sent consecutively over same pins）：本拍由第 1 颗芯片送出 **`bits 8:15`**，其余 7 颗芯片依然闲置。

---

### Slide 60 · 读取 64 字节缓存行：错误映射方式（第 3 拍）

![Slide 60：错误地址映射示意（步骤 3）——继续由同一颗芯片串行输出 bits 16:23](/assets/slides/lec12/slide-60.jpg)

- 与前两拍相同，所有字节仍由最左侧芯片串行服务：本拍送出 **`bits 16:23`**。
- 若按此错误方式映射，读取一条 64 字节（512-bit）的缓存行需要多达 **64 次串行 8-bit 传输**，64-bit 宽内存总线有 $7/8$ 的带宽被白白浪费。

---

### Slide 61 · 读取 64 字节缓存行：正确的字节交错映射（第 1 拍）

![Slide 61：正确的字节粒度跨芯片交错映射（步骤 1）——8 颗芯片并行输出前 64 bits（bits 0:63）](/assets/slides/lec12/slide-61.jpg)

- 当 LLC 发生缓存行 `X` 缺失（`Cache miss of line X`），内存控制器将其物理地址转换为 DRAM 的 `bank, row, column`（`Read bank B, row R, column 0`）。
- **正确映射**：物理地址以**字节粒度跨 8 颗 DRAM 芯片交错分布**（physical addresses are **interleaved** across DRAM chips at byte granularity）。
- **第 1 拍并行传输**：8 颗 DRAM 芯片同步并行传回缓存行的前 64 bits：
  - 芯片 0：`bits 0:7`，芯片 1：`bits 8:15`，芯片 2：`bits 16:23`，芯片 3：`bits 24:31`，芯片 4：`bits 32:39`，芯片 5：`bits 40:47`，芯片 6：`bits 48:55`，芯片 7：`bits 56:63`，**64-bit 总线实现 100% 满载利用**。

---

### Slide 62 · 读取 64 字节缓存行：正确的字节交错映射（第 2 拍）

![Slide 62：正确的字节粒度跨芯片交错映射（步骤 2）——8 颗芯片并行输出接下来的 64 bits（bits 64:127）](/assets/slides/lec12/slide-62.jpg)

- DRAM 控制器向下一列发起读取（`Read bank B, row R, column 8`）$^*$，8 颗 DRAM 芯片立即并行送出接下来的 64 bits：
  - 芯片 0：`bits 64:71`，芯片 1：`bits 72:79`，芯片 2：`bits 80:87`，芯片 3：`bits 88:95`，芯片 4：`bits 96:103`，芯片 5：`bits 104:111`，芯片 6：`bits 112:119`，芯片 7：`bits 120:127`。
- 如此仅需 **8 次 64-bit 并行突发传输**（$8 \times 64\text{ bits} = 512\text{ bits} = 64\text{ bytes}$），即可完整取回整条缓存行。
- **脚注**：$^*$ 回顾：现代 DRAM 支持对多个连续列执行**突发模式**（burst mode）传输，实际硬件在此处正是利用单条突发命令自动连续送出这 8 拍数据。

---

### Slide 63 · 内存控制器本质上是访存请求调度器

![Slide 63：内存控制器内部按 Bank 组织的请求队列及 FR-FCFS 调度策略结构图](/assets/slides/lec12/slide-63.jpg)

- **职责**：接收来自系统末级缓存（LLC，如 L3）的加载/存储（load/store）请求，并通过 64-bit 内存总线驱动片外 DRAM。
- **相互制约的调度目标**（Conflicting scheduling goals）：
  - 最大化吞吐量（Maximize throughput）、最小化延迟（minimize latency）、最小化能耗（minimize energy consumption）。
- **常见调度策略：FR-FCFS**（First-Ready, First-Come-First-Serve，先就绪优先、先来先服务）：
  - **优先服务命中当前已打开行（open row）的请求**，以最大化行局部性（maximize row locality）；
  - 对指向其他行的请求，按先入先出（FIFO）顺序调度。
- **请求合并（Coalescing）**：内存控制器可将多个零碎的小访存请求合并为大的连续请求，以充分利用 DRAM 的突发模式（burst modes）。
- **图示结构**：内存控制器内部为每个存储体维护独立的请求队列（`bank 0 request queue`、`bank 1 request queue`、`bank 2 request queue`、`bank 3 request queue`），以便跨 Bank 乱序重排与并行流水调度。

---

### Slide 64 · 双通道内存系统（Dual-Channel Memory System）

![Slide 64：双通道独立内存控制器分别驱动两组 64-bit DIMM 以翻倍系统带宽的架构图](/assets/slides/lec12/slide-64.jpg)

- **核心思路**：通过增加内存通道数量来提升总吞吐量，等效于加宽内存总线（Increase throughput by adding memory channels, effectively widen bus）。
- **如图所示（独立双通道）**：CPU 内置 `Memory controller (channel 0)` 与 `Memory controller (channel 1)`，各通道可以发出**相互独立的命令**：
  - 两个通道可以同时读取各自不同的行与列（Different row/column is read in each channel）。
- **更简化的替代设计**：使用单个内存控制器向多个通道驱动完全相同的命令（即锁步宽总线模式，Simpler setup: use single controller to drive same command to multiple channels）。

---

### Slide 65 · 实例计算：DDR4 内存带宽与规格参数

![Slide 65：Intel Core i7-7700K（Myth 集群）双通道 DDR4-2400 带宽计算及 Intel ARK 官方规格截图](/assets/slides/lec12/slide-65.jpg)

- **处理器实例**：Intel® Core™ i7-7700K 处理器（斯坦福 Myth 教学集群所用机型）
- **DDR4-2400 带宽计算**：
  - 单通道峰值带宽：
    $$64\text{-bit 内存总线} \times 1.2\text{ GHz} \times 2\text{ 次传输/时钟}^* = 8\text{ B} \times 2.4 \times 10^9\text{ /s} = 19.2\text{ GB/s}$$
  - 双通道（2 channels）聚合峰值带宽：$$2 \times 19.2\text{ GB/s} = 38.4\text{ GB/s}$$
  - 列访问延迟（CAS）：约 **$13\text{ ns}$**
- **Intel 官方网站内存系统规格详情**（图示表格转录）：
  - 最大内存容量（取决于内存类型）：`64 GB`
  - 支持内存类型：`DDR4-2133/2400, DDR3L-1333/1600 @ 1.35V`
  - 最大内存通道数：`2`
  - 是否支持 ECC 内存：`No`
- **脚注**：$^*$ DDR 即“双倍数据速率”（double data rate），在时钟信号的上升沿与下降沿各传输一次数据。
- **参考链接**：`https://ark.intel.com/content/www/us/en/ark/products/97129/intel-core-i7-7700k-processor-8m-cache-up-to-4-50-ghz.html`

---

### Slide 66 · DRAM 底层原理小结

![Slide 66：DRAM 访问延迟的底层影响因素与现代多核内存控制器复杂度总结](/assets/slides/lec12/slide-66.jpg)

- **DRAM 访问延迟取决于众多底层因素**：
  - 本讲已涵盖的关键因素：
    - DRAM 芯片当前状态：是否发生行命中/行缺失（row hit/miss）？是否需要先执行预充电（precharge，原页写为 recharge）？
    - 内存控制器对访存请求的缓冲与重排调度（Buffering/reordering of requests in memory controller）。
- **现代多核处理器中相当大一部分架构复杂度已经迁移至内存控制器设计中**：
  - 负责同时调度数十至上百条在途未完成（outstanding）的内存请求；
  - 负责将物理地址精巧地映射到 DRAM 的多通道/多芯片/多 Bank/行列物理几何结构中；
  - 至今仍是计算机体系结构领域极为活跃的研究方向。

---

## 八、面向未来的 3D 堆叠与 HBM4 定制逻辑底层（Slides 67–72）

### Slide 67 · 现代体系结构挑战：缩短数据搬运距离

![Slide 67：现代体系结构核心挑战——通过将内存靠近处理器来缩短搬运距离并实现更短更宽的接口](/assets/slides/lec12/slide-67.jpg)

- **现代体系结构的核心挑战：提升内存性能**（Modern architecture challenge: improving memory performance）：
- **根本之道**：将存储器部署在离处理器更近的物理位置，以缩短数据必须搬运的距离——从而使构建**更短但位宽更宽**的互连接口成为可能（Decrease distance data must move by locating memory closer to processors — enables shorter, but wider interfaces）。

---

### Slide 68 · 回归 3D 芯片堆叠：从底层 DRAM 视角的再审视

![Slide 68：结合 DRAM 底层微架构再审视 3D 堆叠（TSV、Logic Die 与硅中介层）如何打破带宽与功耗墙](/assets/slides/lec12/slide-68.jpg)

在掌握了 DRAM 行缓冲、引脚稀缺性与总线宽度限制后，本页呼应 Slide 05，再次从物理底层审视 3D 堆叠技术如何根治前述痛点：

- **核心使能技术**：DRAM 芯片的三维堆叠（3D stacking of DRAM chips）
  - 多层 DRAM 裸片之间通过垂直贯穿的**硅通孔**（TSVs）直接互连；
  - TSV 在基础逻辑层与多层 DRAM 之间提供高度并行的垂直通道；
  - 堆叠底部的“**逻辑层**”（logic layer）作为内存控制器管理来自处理器的访存请求；
  - **硅中介层**（Silicon "interposer"）在 DRAM 堆叠与处理器之间提供短距、超宽的高带宽互连。
- **代表性技术**：
  - 美光/英特尔混合内存立方体（Micron/Intel Hybrid Memory Cube，原页注为 HBC）
  - **高带宽内存（HBM）**——单堆叠提供 1024-bit 宽接口，突破传统 DIMM 64-bit 引脚瓶颈。
- **图片来源**：Image credit: AMD

---

### Slide 69 · 回归 HBM 核心优势与内存代际对比

![Slide 69：从物理引脚与能效视角复盘 HBM 相比 DDR4/LPDDR4(X)/GDDR6 的代际跃升](/assets/slides/lec12/slide-69.jpg)

承接 DRAM 引脚利用率与多通道加宽总线的分析，本页再次以完整参数对照表强调 HBM 的三大优势——**更高带宽**（More Bandwidth）、**更高能效**（High Power Efficiency）与**更小封装尺寸**（Small Form Factor）：

| 性能指标 | DDR4 | LPDDR4(X) | GDDR6 | HBM2 | HBM2E (JEDEC) | HBM3 (TBD) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **数据速率** | $3200\text{ Mbps}$ | $3200\text{ Mbps}$（最高 $4266\text{ Mbps}$） | $14\text{ Gbps}$（最高 $16\text{ Gbps}$） | $2.4\text{ Gbps}$ | $2.8\text{ Gbps}$ | $>3.2\text{ Gbps}$（TBD） |
| **引脚位宽** | $\times 4 / \times 8 / \times 16$ | $\times 16/\text{ch}$（每裸片 2 通道） | $\times 16 / \times 32$ | $\times 1024$ | $\times 1024$ | $\times 1024$ |
| **单封装带宽** | $5.4\text{ GB/s}$ | $12.8\text{ (}17\text{) GB/s}$ | $56\text{ GB/s}$ | $307\text{ GB/s}$ | $358\text{ GB/s}$ | $>500\text{ GB/s}$ |
| **单封装密度** | $4\text{ Gb} / 8\text{ Gb}$ | $8 / 16 / 24 / 32\text{ Gb}$ | $8\text{ Gb} / 16\text{ Gb}$ | $4\text{ GB} / 8\text{ GB}$ | $8\text{ GB} / 16\text{ GB}$ | $8 / 16 / 24\text{ GB}$（TBD） |

通过将单封装引脚从 DDR4 的 $\times 4/\times 8/\times 16$ 暴增至 HBM 的 $\times 1024$，HBM 直接在芯片封装内部实现了传统板级多通道难以企及的带宽与每焦耳能效。

---

### Slide 70 · 回归 GPU 采纳 HBM 技术的演进脉络

![Slide 70：回顾 AMD Radeon Fury、NVIDIA P100 至 H100 将总接口位宽扩展至 6144-bit 的工业演进](/assets/slides/lec12/slide-70.jpg)

本页再次回顾 GPU 工业界全面转向 2.5D 硅中介层与多堆叠 HBM 封装的历程，作为过渡至下一代 HBM4 的铺垫：

- **AMD Radeon Fury GPU（2015）**：4096-bit 接口（4 颗 HBM $\times$ 1024-bit），512 GB/s 带宽；
- **NVIDIA P100 GPU（2016）**：4096-bit 接口（4 颗 HBM2 $\times$ 1024-bit），720 GB/s 峰值带宽，$4 \times 4\text{ GB} = 16\text{ GB}$ 容量；
- **NVIDIA H100 GPU（2022）**：6144-bit 接口（6 颗 HBM3 堆叠 $\times$ 1024-bit），3.2 TB/s 峰值带宽，80 GB 容量。

---

### Slide 71 · 前沿演进：HBM4 定制逻辑底层（Custom Logic Die）

![Slide 71：HBM4 将底部 Logic Die 升级为定制逻辑裸片，集成 LPDDR 接口、以太网/PCIe I/O 及近存 SRAM 缓存与 KV Cache 压缩计算](/assets/slides/lec12/slide-71.jpg)

本页展望下一代 **HBM4** 最具颠覆性的架构革新——允许芯片设计厂商高度定制 HBM 堆叠最底层的 **`Logic Die`**（图中绿色基础逻辑层经黄色硅中介层 `Interposer` 与粉色 `CPU/GPU/SoC Die` 相连，上方附六堆叠芯片俯视封装图，箭头指向 HBM 堆叠底部逻辑层）：

在 HBM4 定制逻辑底层中，可以就近集成以下超越传统内存控制器的功能模块：

- **LPDDR 接口**（LPDDR interface）：就近扩展更大容量的低功耗外部存储层级；
- **高速 I/O 接口**（I/O interfaces）：
  - **以太网**（Ethernet）
  - **PCI / PCIe** 接口
- **近存计算能力？**（Compute?）：
  - **SRAM 缓存**（SRAM cache）：在 HBM 堆叠底部提供超低延迟片上缓存；
  - **KV Cache 压缩**（KV cache compression）：直接在 HBM 逻辑层对大模型推理中的键值缓存进行在线硬件压缩与解压，成倍放大有效显存容量与带宽。

---

### Slide 72 · 全讲总结：多管齐下攻克内存瓶颈

![Slide 72：应用程序员、新型硬件架构与三大通用原则共同攻克内存墙的全面总结](/assets/slides/lec12/slide-72.jpg)

**总结：业界正通过多种途径协同应对内存瓶颈**（Summary: the memory bottleneck is being addressed in many ways）

- **应用程序员层面**（By the application programmer）
  - 精心调度计算顺序以最大化数据局部性，从源头减少所需的数据搬运量（Schedule computation to maximize locality / minimize required data movement）。
- **新型硬件架构层面**（By new hardware architectures）
  - 智能化的 DRAM 访存请求调度（Intelligent DRAM request scheduling）；
  - 将数据拉近至处理器身旁——更深的缓存层级（deep cache hierarchies）与 3D 芯片堆叠（3D stacking）；
  - 持续扩大内存带宽——更宽的内存接口与多通道系统（wider memory systems）；
  - 持续推进的**存内计算 / 近存计算**研究：在存储器内部或近旁部署有限形式的计算能力（locating limited forms of computation "in" or near memory）；
  - 持续推进的**硬件加速数据压缩**研究（hardware accelerated compression，本讲未深入展开）。
- **三大通用指导原则**（General principles）
  1. **将存储移近计算**（Locate data storage near processor）
  2. **将计算移近存储**（Move computation to data storage）
  3. **数据压缩**——用额外的廉价计算换取更少的数据传输（Data compression: trade-off extra computation for less data transfer）
