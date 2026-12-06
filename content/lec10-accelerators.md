本讲系统剖析**硬件专用化（Hardware Specialization）**的第一性原理与现代 AI 加速器的架构演进（对应 Stanford CS149 Fall 2025 Lecture 10：`10_Specialized.pdf`，共 71 页讲义）。我们将从功耗与能耗约束出发，量化分析通用多核 CPU 与 GPU 在指令流控制和数据搬运上的固有开销，梳理从 DSP、FPGA、ASIC 到领域专用加速器（DSA）的效率与可编程性权衡谱系，深入拆解 **NVIDIA Tensor Core（A100 / H100 / B100）**、**Google TPU 脉动阵列（Systolic Array）**、**AWS Trainium / NeuronCore**（衔接第 11 讲与 Asst 4）以及 **Plasticine 可重构数据流架构**的核心微架构机制。

---

## 一、能耗受限的计算时代（Slides 1–5）

现代计算系统的核心瓶颈早已从单纯的晶体管数量转向**能量（Energy = 功率 Power × 时间 Time）约束**：

- **移动与端侧设备受限于能量**：电池容量有限，且缺乏主动风扇散热（无风扇被动散热限制了持续热设计功耗 TDP）。
- **超级计算机与数据中心同样受限于能量**：由于机器规模极其庞大（部署数十万颗 CPU 与 GPU），数据中心的**供电容量**与**冷却基础设施**成为最刚性的物理上限。
- **AI 算力正面临严峻的能耗墙**：AI 模型的计算需求呈指数级增长，而数据中心整体处于高度能耗受限状态。

性能、功率与能效之间满足如下基本物理恒等式：

$$\text{Power} = \frac{\text{Ops}}{\text{second}} \times \frac{\text{Joules}}{\text{Op}}$$

在**功率（Power）固定**的前提下，若想持续提升系统**性能（$\text{Ops}/\text{second}$）**，唯一途径就是大幅降低单次操作的能量消耗（$\text{Joules}/\text{Op}$），即提升**能效（Energy Efficiency，$\text{Ops}/\text{Joule}$）**。追求更高能效的根本手段正是**硬件专用化（Specialization / Fixed-Function Hardware）**——超越通用多核 CPU 与 GPU，针对特定计算模式裁减非必要硬件。那么，硬件专用化究竟能带来多大数量级的效率提升？

---

## 二、通用处理器为何低效？指令控制与访存开销剖析（Slides 6–10）

前几讲一直在探讨如何充分压榨多核 CPU 与 GPU 的性能，为何现在反而称它们是“低效”的？答案隐藏在现代通用处理器执行单条指令所需的庞大微架构开销之中。

### 1. 现代通用处理器执行一条指令的完整流水线开销（Slide 8）

在现代超标量通用处理器上执行哪怕一条最简单的算术指令，硬件都必须经历以下复杂步骤（图源：Eric Chung）：

1. **取指（Read instruction）**：涉及虚实地址转换（TLB）、与指令缓存（I-Cache）通信、访问 I-Cache 等。
2. **译码（Decode instruction）**：将复杂指令翻译为微操作（uops）、访问 uop 缓存（uop cache）等。
3. **依赖与冒险检测（Check for dependencies / pipeline hazards）**：检测数据相关、结构冒险与控制冒险。
4. **调度与资源分配（Identify available execution resource）**：识别当前空闲的执行端口与功能单元。
5. **读寄存器堆控制（Control register file SRAM）**：用译码后的源操作数索引控制寄存器堆 SRAM 读取数据。
6. **数据搬运至执行单元（Move data RF → FU）**：通过片上连线与旁路网络将数据从寄存器堆送到选定执行单元。
7. **执行算术运算（Perform arithmetic operation）**：真正产生有效计算结果的 ALU 运算。
8. **结果回传（Move data FU → RF）**：将运算结果从执行单元搬回寄存器堆。
9. **写寄存器堆控制（Control write to register file SRAM）**：用译码后的目的操作数索引控制写回寄存器堆 SRAM。

> **课堂回顾思考（Review Question）**：SIMD 执行机制如何降低特定类型计算的上述开销？这些计算必须具备哪些性质？（提示：SIMD 让一条指令在多条数据通道上执行相同操作，将取指、译码、发射等前端控制开销摊销到 $W$ 个数据元素上；前提是计算具备规则的数据并行性且分支发散极少。）

### 2. 实证案例一：H.264 视频编码能耗拆解（Slide 9）

根据 Hameed 等人（ISCA 2010）对通用处理器执行 H.264 视频编码的能耗拆解研究，**即便算法已经使用 SIMD 指令进行了向量化优化，真正用于功能单元（FU）计算的能耗占比依然微乎其微**。在 H.264 的四个核心阶段——整数运动估计（Integer Motion Estimation）、亚像素运动估计（Fractional/Subpixel Motion Estimation）、帧内预测/DCT/量化（Intra-frame Prediction, DCT, Quantization）以及算术编码（Arithmetic Encoding）——绝大部分能量都消耗在非计算部件上：

| 能耗组件缩写 | 对应硬件微架构部件 | 角色与能耗特征 |
| :--- | :--- | :--- |
| **FU** | Functional Units（功能单元） | 唯一执行有效算术/逻辑运算的部件，能耗占比极小 |
| **RF** | Register Fetch（寄存器堆读取） | 频繁读写多端口通用寄存器堆的 SRAM 能量开销 |
| **Ctrl** | Misc Pipeline Control（流水线杂项控制） | 分支预测、冒险检测、调度逻辑 |
| **Pip** | Pipeline Registers（级间流水线寄存器） | 维持深度流水线每级锁存状态的时钟与翻转能耗 |
| **IF** | Instruction Fetch + Instruction Cache（取指与指令缓存） | 持续读取并译码指令流的能耗 |
| **D-\$** | Data Cache（数据缓存） | 缓存标签（Tag）比对、组相联访问与数据搬运能耗 |

### 3. 实证案例二：快速傅里叶变换（FFT）专用化收益（Slide 10）

Chung 等人（MICRO 2010）在不同数据集规模 $\log_2(N)$ 下，对比了 CPU、GPU、FPGA 与定制 ASIC 执行 FFT 的吞吐、芯片面积与功耗效率：

- **GPU 核心**：相比 CPU 核心，面积效率提升约 **$5\text{–}7\times$**。
- **ASIC（专用集成电路）**：达到与单颗 CPU 核心相同性能时，仅需约 **$1/1000$ 的芯片面积**与约 **$1/100$ 的功耗**。
- **FPGA**：在面积效率与能效上位于 GPU 与 ASIC 之间。

---

## 三、硬件专用化谱系：DSP、定制超算、FPGA 与 ASIC（Slides 11–19）

在通用 CPU 与完全固化逻辑的 ASIC 之间，计算机体系结构演化出了一条连续的专用化谱系。

### 1. 数字信号处理器（DSP）与 VLIW 架构（Slide 11）

**DSP（Digital Signal Processor）** 仍是可编程处理器，但大幅简化了指令流控制路径，并采用复杂指令（如 SIMD 与 VLIW）让单条指令触发大量操作，从而摊销控制开销：

- **VLIW（Very-Long Instruction Word，超长指令字）**：单条指令显式编码**多个彼此不同的操作**并在同一周期并行执行（与 SIMD“单条指令对多份数据执行相同操作”形成鲜明对比）。
- **工程实例：Qualcomm Hexagon DSP**——集成于高通 Snapdragon SoC（例如 Google Pixel 手机），广泛用于调制解调器、音频及越来越多的图像处理任务。在 FFT 最内层循环中，Hexagon DSP **每个时钟周期可执行高达 29 条等效“RISC”操作**。

### 2. 专用科学计算超算：Anton 分子动力学系统（Slide 12）

由 D. E. Shaw Research 研制的 **Anton** 超级计算机专为蛋白质分子动力学时间演化模拟而生：

- **Anton 1（2008）**：整机包含 **512 颗定制 ASIC**，专门加速粒子间相互作用计算；配备吞吐导向的高效 FFT 子系统；内置针对 $N$-body 模拟通信模式定制的低延迟互联网络。
- **Anton 3（2025）**：相比同期最先进的 GPU，性能领先约 **$20\times$**。

### 3. 深度神经网络专用处理器（Slide 13）

面向深度学习推理与训练的专用处理器成为近十年体系结构领域最活跃的方向。最具代表性的范例是 **Google TPU（Tensor Processing Unit，张量处理单元）**，直接催生了顶级体系结构顶会（ISCA / MICRO / HPCA / ASPLOS）上数以千计的 DNN 加速器与 ASIC 论文。

### 4. 现场可编程门阵列（FPGA，Slides 14–17）

**FPGA（Field Programmable Gate Array）** 处于 ASIC 与通用处理器之间的中间地带：

- **基本硬件组织（Slide 14，图源 Bai et al. 2014）**：芯片由规则排列的可编程逻辑块阵列与可编程片上互连网络组成，程序员定义的数字电路逻辑可直接映射到 FPGA 硬件上执行。逻辑块核心由**可编程查找表（LUT，Lookup Table）**与**触发器（Flip-Flop，即寄存器）**构成。
- **用 LUT 实现组合逻辑（Slide 15，图源 Zia 2013）**：以 Xilinx Virtex-7 FPGA 中的 **LUT6（6 输入、1 输出查找表）** 为例，可将其视为一张包含 $2^6 = 64$ 个表项的真值表（输入 `in0`–`in5` 作为 6 位地址索引，输出对应表项 `out0`）：
  - **6 输入与门（6-input AND）**：仅地址 `63`（二进制 `111111`）存 `1`，其余 `0`–`62` 全存 `0`，单个 LUT6 即可实现。
  - **40 输入与门（40-input AND）**：通过将 **8 个 LUT6** 级联为树状结构实现（第一级覆盖输入，逐级归约，总逻辑延迟 `delay = 3` 级 LUT）。
- **现代 FPGA 的硬化模块（Slide 16）**：现代 FPGA 将大量芯片面积分配给固定功能的**硬核门电路（Hard Gates）**以弥补纯 LUT 的效率损失，包括：
  - 片上存储块（SRAM / BRAM）
  - DSP 硬核模块（专用乘法器/乘加器）
  - 嵌入式 CPU 硬核（ARM、RISC-V）
  - 通常采用硬件描述语言（HDL，如 Verilog，对应 Stanford EE108）进行编程。
- **云端 FPGA（Slide 17）**：Amazon EC2 F1 / F2 实例已将 FPGA 作为云基础设施对外开放。

### 5. 计算专用化的经验法则与效率-可编程性权衡（Slides 18–19）

以运行在 CPU 上的高质量 C 代码为基准，硬件专用化的能效（Perf/Watt）提升经验法则如下：

- **吞吐最大化处理器架构（如 GPU 核心）**：能效提升约 **$10\times$**（前提：代码良好映射到宽数据并行执行，且属于计算密集型 Compute-Bound）。
- **固定功能 ASIC（Application-Specific Integrated Circuit）**：能效提升可达 **$100\text{–}1000\times$ 甚至更高**（前提：计算密集型，且核心运算并非高精度浮点数学）。

![效率与可编程性权衡谱系（Slide 19，Pat Hanrahan 设计）：从最左侧最易编程的能效优化 CPU，依次过渡到约 10 倍能效的吞吐导向 GPU、可编程 DSP（Hexagon）、约 20 倍能效且通过 DSL 实现有限领域可编程的领域专用加速器（Google TPU）、约 50 倍能效（尚存争议）但编程困难的 FPGA 可重构逻辑，直至最右侧不可编程、设计验证与流片成本高达数千万至上亿美元但能效提升达 100–1000 倍的专用 ASIC（如视频编解码、音频回放、相机 RAW 处理等）。](/assets/images/accelerators_s19.png)

| 架构类别 | 典型代表 | 相对 CPU 能效（Perf/Watt） | 可编程性与研发成本特征 |
| :--- | :--- | :--- | :--- |
| **能效优化 CPU** | ARM 等通用处理器 | $1\times$（基准） | 最易编程，通用软件生态最完整 |
| **吞吐导向处理器（GPU）** | NVIDIA H100 等 | $\sim 10\times$ | 面向宽数据并行，通过 CUDA 等可编程 |
| **可编程 DSP** | Qualcomm Hexagon | 介于 GPU 与 DSA 之间 | 面向信号处理，VLIW/SIMD 指令集 |
| **领域专用加速器（DSA）** | Google TPU、AWS Trainium | $\sim 20\times$ | 领域受限可编程，借助 DSL（如 DNN 框架/编译器）编程 |
| **FPGA / 可重构逻辑** | Xilinx Virtex 系列 | $\sim 50\times$？（学界与工业界尚无定论） | 编程困难（降低编程门槛仍是活跃研究方向） |
| **固定功能 ASIC** | 视频编解码、音频、相机 RAW、未来专用神经网络？ | $\sim 100\text{–}1000\times$ | 不可编程；设计、验证与流片成本高达数千万至上亿美元 |

---

## 四、理想 AI 模型加速器的设计准则（Slides 20–28）

AI 能力的跃升高度依赖**算法（Algorithm）**与**算力（Compute）**的双轮硬件演进（Slide 20）。

### 1. 为何 GPU 统治了早期 AI，却仍非绝对最优？（Slides 21–22）

大量高性能 AI 模型部署在 GPU（如 NVIDIA H100）上，原因有三：
1. AI 核心算子具有极高的**算术强度（Arithmetic Intensity）**，其计算特征与稠密矩阵-矩阵乘法（GEMM）高度相似；
2. 充分受益于 GPU 丰富的浮点算力（Flop-Rich）微架构；
3. GPU 拥有高度优化的底层算子库生态（如 cuDNN）。

**核心追问（Slide 22）**：尽管如此，GPU 为何对于 AI 模型加速仍可能是次优（Sub-optimal）平台？（提示：执行高度规则的张量计算时，真的需要保留完整的通用 SIMT 处理器前端、动态线程调度和庞大通用寄存器堆吗？）

### 2. 理想 AI 模型加速器的五大特征（Slides 23–28）

一颗**理想的 AI 模型加速器**应当满足（Slide 23）：
- 极高的峰值 TFLOPs 与能效；
- 极高的显存带宽；
- 易于编程即可触及高性能；
- 在计算密集型（Compute-Bound）模型上逼近算力上限；
- 在带宽密集型（BW-Bound）模型上逼近访存带宽上限。

#### 关键机制一：异步（非阻塞）执行（Asynchronous / Nonblocking Execution，Slide 24）

为了消除长延迟访存对计算单元的阻塞，硬件必须支持**在较早操作尚未完成之前就启动后续操作**。相比串行阻塞执行 `LD0 → AO0 → ST0 → LD1 → AO1 → ST1 → LD2 → AO2 → ST2`，异步非阻塞流水线可将加载（LD）、算术运算（AO）与写回（ST）在时间轴上重叠并发执行。

#### 关键机制二：将 AI 模型视为数据流图（Dataflow Graphs，Slide 25）

![AI 模型本质上是数据流图（Slide 25）：无论是自然语言翻译、多路视频分析还是工业机器人控制等上层应用，在底层均可统一表示为张量数据流图——输入样本（Sample）与权重（Weights）依次流经 GEMM 1、Pool、GEMM 2、SoftMax，并结合跳跃残差连接进入 Sum 算子。](/assets/images/accelerators_s25.png)

#### 关键机制三：正视“计算廉价、搬运昂贵”，建立分块与片上直连（Slides 26–28）

现代芯片设计中，**GEMM 计算本身极其廉价，而数据搬运（Data Movement）在硅片面积、功耗（Watts）与延迟（Nanoseconds）三个维度上都极为昂贵**。围绕这一原则，现代 AI 编程模型已全面转向**分块张量（Tiled AI Accelerator）抽象**——代表框架包括 **CUTLASS**、**Triton** 与 **ThunderKittens**。

汇总“最小化数据搬运成本”与“避免片外访存”的理想 AI 加速器五大硬件特性清单如下：

| 理想硬件特性（Feature） | 架构设计动机（Why?） |
| :--- | :--- |
| **分块张量原语（Tiled tensors，如 $16\times 16$、$32\times 32$）** | 最大化 GEMM 峰值 TFLOPS；大幅降低指令流开销 |
| **异步计算（Asynchronous compute）** | 将计算与访存重叠（Overlap compute and memory access） |
| **异步访存（Asynchronous memory access）** | 将数据搬运与计算重叠（Overlap compute and memory access） |
| **异步片间通信（Asynchronous chip-to-chip communication）** | 将计算、访存与多卡/片间通信三者全面重叠 |
| **计算单元间直接通信（Compute unit to compute unit comm.）** | 支持算子融合（Fusion）与流水线化（Pipelining），实现流式数据流（Streaming Dataflow），避免中间结果落盘至片外显存 |

---

## 五、专用指令、数值格式与 NVIDIA Tensor Core 演进（Slides 29–47）

### 1. 数据搬运与指令控制的能量账本（Slides 30–32）

现代计算机系统设计的铁律是**始终千方百计减少数据搬运量**（数据源：Bill Dally [NVIDIA]、Tom Olson [ARM]，与 Mark Horowitz ISSCC 2014 的 45nm 工艺经典能效基准一致）：

| 基础操作（仅计逻辑操作本身，不含译码与寄存器堆开销） | 典型能量消耗（Ballpark） | 相对单次整数运算倍数 |
| :--- | :--- | :--- |
| 整数运算（Integer op） | $\sim 1\text{ pJ}$ | $1\times$ |
| 浮点运算（Floating-point op） | $\sim 20\text{ pJ}$ | $\sim 20\times$ |
| 从局部小容量 SRAM（片上距离 1 mm）读取 64 bit | $\sim 26\text{ pJ}$ | $\sim 26\times$ |
| 从低功耗移动 DRAM（LPDDR）读取 64 bit | $\sim 1200\text{ pJ}$ | $\sim 1200\times$ |

与此同时，利用**更粗粒度的复杂指令**可将指令流控制的可编程性开销摊销到海量算术操作上（Slide 32）：

| 半精度（FP16）指令粒度 | 估算的可编程性额外开销（指令流、控制等占比） | 单条指令包含的计算量 |
| :--- | :--- | :--- |
| **标量 FMA**（Fused Multiply-Add） | **2000%** | 1 次乘加（2 FLOPs） |
| **DP4**（4 维向量点积） | **500%** | 4 次乘加（8 FLOPs） |
| **$4\times 4$ MMA**（矩阵乘加，Matrix-Matrix Multiply + Accumulate） | **27%** | 64 次乘加（128 FLOPs） |

> **核心原则**：通过将单条复杂指令的语义从“单个标量乘加”提升到“整个矩阵块乘加（MMA）”，指令取指、译码与调度的控制开销从计算能耗的 **20 倍**断崖式下降至仅 **27%**。

### 2. 低精度数值数据格式与能耗/面积缩放（Slides 33–34）

IEEE 754 单精度浮点数（FP32）的表示公式为：

$$\text{Value} = (-1)^S \times \left(1 + M \times 2^{-23}\right) \times 2^{E - 127}$$

深度神经网络对噪声与舍入误差具有天然鲁棒性，这使硬件可以激进压缩数据位宽，在成倍降低访存带宽占用的同时，以平方级速率缩减乘法器的面积与能耗（Slide 34 展示不同整数与浮点位宽的计算能量与芯片面积对比：乘法器核心面积与动态能耗近似随尾数有效位宽的平方缩放，且定点整数远比宽尾数浮点省电）。

![数值数据格式位宽、动态范围与精度对比（Slide 33，Bill Dally）：系统对比 FP32、FP16、Int32/Int16/Int8、BF16 及 FP8（E4M3 与 E5M2）的符号位（S）、指数位（E）、尾数位（M）布局及其表示范围与精度；BF16 保留了与 FP32 一致的 8 位指数动态范围，仅缩减尾数精度，兼顾训练数值稳定性与硬件效率。](/assets/images/accelerators_s33.png)

| 数据格式 | 符号位 $S$ | 指数位 $E$ | 尾数/数值位 $M$ | 数值表示范围（正半轴量级） | 精度特征 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **FP32** | 1 | 8 | 23 | $10^{-38} \text{ – } 10^{38}$ | $0.000006\%$ |
| **FP16** | 1 | 5 | 10 | $6\times 10^{-5} \text{ – } 6\times 10^{4}$ | $0.05\%$ |
| **Int32** | 1 | — | 31 | $0 \text{ – } 2\times 10^{9}$ | 精确（Exact） |
| **Int16** | 1 | — | 15 | $0 \text{ – } 6\times 10^{4}$ | 精确（Exact） |
| **Int8** | 1 | — | 7 | $0 \text{ – } 127$ | 精确（Exact） |
| **BF16** | 1 | 8 | 7 | 同 FP32（$10^{-38} \text{ – } 10^{38}$） | 低于 FP16，但动态范围与 FP32 相同 |
| **BF8 / FP8 E4M3** | 1 | 4 | 3 | $0 \text{ – } 448$ | 更高尾数精度，适合权重与前向激活 |
| **BF8 / FP8 E5M2** | 1 | 5 | 2 | $0 \text{ – } 57344$ | 更大指数范围，适合反向传播梯度 |

### 3. NVIDIA Ampere A100（Slide 35）与 Hopper H100（Slides 36–41）

#### Ampere GPU（GA100 / A100，Slide 35）
- **单 SM 配置**：64 个 FP32 乘加 ALU、32 个 INT32 ALU、**4 个 Tensor Core**。
- **Tensor Core 原语**：单条指令执行 $8\times 4$ 乘以 $4\times 8$ 的矩阵乘加 $A \times B + D$（$A, B$ 为 FP16，累加器 $D$ 为 FP32；或 $8\times 4 \times 4\times 8$ FP16 + $8\times 8$ TF32 运算）。
- **整芯片规模**：GA100 包含 **108 个 SM**，共计 **6,912 个 FP32 ALU** 与 **432 个 Tensor Core**，在 $1.4\text{ GHz}$ 最高频率下提供 **19.5 TFLOPs FP32** 算力，以及高达 **312 TFLOPs（FP16/FP32 混合精度）** 的 Tensor Core 算力。

#### Hopper GPU（NVIDIA H100，2022，Slides 36–41）
- **工艺与核心特性（Slide 36）**：台积电（TSMC）4nm 工艺，**800 亿晶体管**，高达 **80 GB HBM3** 显存，引入第四代 Tensor Core、**Tensor Memory Accelerator（TMA）** 单元以及 **CUDA Thread Block Cluster（线程块簇）** 能力。
- **CUDA、计算与存储三级映射层级（Slide 38）**：

| CUDA 软件层级 | 硬件计算层级 | 硬件存储层级 |
| :--- | :--- | :--- |
| **Grid（网格）** | GPU（整芯） | 80 GB HBM3 / 50 MB L2 Cache |
| **Cluster（线程块簇）** | CPC（GPC 内集群） | 每 SM 256 KB 共享内存（支持跨 SM 分布式共享内存访问） |
| **Thread Block（线程块）** | SM（流式多处理器） | 256 KB Shared Memory / L1 Cache |
| **Threads（线程）** | SIMD Lanes | 每线程至多 1 KB 寄存器堆（每 SM 分区/子核 64 KB） |

> **Thread Block Cluster 保证**：一个 Cluster 最多包含 16 个 Thread Block，硬件保证每个 Thread Block 分配在**彼此独立的 SM** 上且**同时并发执行**，从而支持 SM 之间通过片上网络直接交换共享内存数据。

- **H100 SM 微架构细节（Slide 39）**：
  - 共享存储：256 KB 可配置 Shared Memory / L1 Cache；
  - 寄存器堆：每 SM 总计 **256 KB**，均分为 **4 个 Sub-core（子核）**，每个 Sub-core 拥有 64 KB 寄存器堆、独立的 Warp Selector 与 Fetch/Decode 单元（每周期发射 1 个 Warp），全 SM 最多驻留 64 个 Warp；
  - 功能单元配置（每 Sub-core）：SIMD FP32 单元（16 个物理单元共享控制，每时钟周期完成 32 次 MUL-ADD，即每周期 1 次 32 宽 SIMD 操作）、SIMD INT 单元（16 个单元，每 2 周期 1 次 32 宽 SIMD）、SIMD FP64 单元（8 个单元，每 2 周期 1 次 32 宽 SIMD）、Load/Store 单元，以及 1 个执行 **$16\times 16\times 16$（FP16/FP16/FP32）** 的第四代 Tensor Core 单元；全 SM 配备 **Tensor Memory Accelerator（TMA）**。
- **Tensor Memory Accelerator（TMA，Slide 40）**：
  - 面向高效张量搬运的专用硬件指令单元，可从全局显存（Global Memory）异步加载/写回多维张量的指定区域至共享内存（Shared Memory）；
  - 通过 **Copy Descriptor（拷贝描述符）** 描述张量形状、步长与边界区域；
  - 仅需**单个线程**即可发起 `cuda::memcpy_async` 形式的 TMA 操作，由**专用硬件完成地址生成与数据搬运**，拷贝完成后自动触发 **Barrier（同步屏障）** 通知计算线程。
- **全芯片算力对比（Slide 41）**：完整 H100 芯片包含 **144 个 SM**，其中 Tensor Core（基于脉动阵列 MMA）提供 **989 TFLOPS（FP16）**，而传统 SIMD 单元仅提供 **134 TFLOPS（FP16）** 与 **67 TFLOPS（FP32）**。

### 4. Tensor Core 算力主导趋势、Blackwell B100 与 GPU 理想度评估（Slides 42–47）

- **“所有 TFLOPS 都在 Tensor Core 里”（Slides 42–43）**：随架构代际演进，Tensor Core 在 GPU 总算力中的占比一路飙升：**50% $\to$ 89% $\to$ 94% $\to$ 96% $\to$ 98%**。
- **NVIDIA 芯片持续走向专用化（Slide 44）**：

| 架构代际 | 新增专用化硬件特性 |
| :--- | :--- |
| **V100** | 第一代 Tensor Core |
| **A100** | 第三代 Tensor Core、Tensor Core 结构化稀疏（Sparsity）、异步拷贝（Asynchronous Copy）、L2 缓存驻留控制（L2 Cache Residency） |
| **H100** | 第四代 Tensor Core、稀疏支持、**FP8 数据格式**、Transformer Engine、异步执行、**分布式共享内存（Distributed SHMEM）**、DPX 动态规划指令、异步拷贝与 L2 驻留 |
| **B100** | 下一代（第五代）Tensor Core、稀疏支持、第二代 Transformer Engine、**FP4 数据格式**、硬件解压缩引擎（Decompression Engine） |

- **Blackwell B100 中的 Tensor Core 范式剧变（Slide 45）**：
  - 随着 Tensor Core 吞吐持续暴涨，传统**寄存器堆带宽（Register Bandwidth）**已成为核心瓶颈；
  - B100 将张量操作数直接驻留在 **SMEM（共享内存）** 与新增的专用 **TMEM（Tensor Memory，张量内存）** 中；
  - **单线程即可发射 MMA 指令 $\Rightarrow$ 不再依赖整个 Warp 协同（No more warps!）**；
  - 编程模型彻底脱离传统 CUDA（“Not your father's CUDA”），底层 PTX 流程变为：
    1. 分配 TMEM 与描述符：`tcgen05.alloc`；
    2. 使用 TMA 异步预取/流式搬运 Tile：`cp.async.bulk.tensor`，配合 `mbarrier` 同步；
    3. 批量发射异步 MMA：`tcgen05.mma` 配合 `tcgen05.commit`；
    4. 定序与退役：`tcgen05.fence`。
- **面向 GPU AI 算子的领域专用语言（DSL，Slide 46）**：硬件高度复杂化催生了 **Mosaic GPU**、**CuTe-DSL（Python 版 CUTLASS）**、Triton、ThunderKittens 等新一代高抽象 Kernel DSL。
- **GPU 距离“理想 AI 加速器”还有多远？（Slide 47）**：

| 理想 AI 加速器特性 | 设计目标 | NVIDIA GPU（H100/B100）支持现状 |
| :--- | :--- | :--- |
| 分块张量（$16\times 16$ / $32\times 32$） | 最大化 GEMM TFLOPS，低指令开销 | ✅ 支持（Tensor Core） |
| 异步计算 | 计算与访存重叠 | ✅ 支持（`mma_async` / `tcgen05.mma`） |
| 异步访存 | 计算与访存重叠 | ✅ 支持（TMA + TMEM） |
| 异步片间通信 | 计算、访存、通信重叠 | 尚未完全原语化无缝融合 |
| 计算单元间直接通信 | 算子融合、流水线、流式数据流 | ❓ 部分探索（Thread Block Cluster） |

---

## 六、专用 AI 芯片、Google TPU 脉动阵列与 AWS Trainium 架构（Slides 48–66）

AI 已成为驱动新型芯片架构、编译器与系统设计的核心引擎，整个产业界都在定制专用 AI 硅片（Slides 48–49）：**Google TPU3**、**Apple Neural Engine**、**AWS Trainium 2**、**NVIDIA Ampere/Hopper Tensor Core GPU**、**Intel Deep Learning Inference Accelerator**、**Cerebras Wafer Scale Engine（晶圆级引擎）** 与 **SambaNova Cardinal SN10**。

### 1. Google TPU v1 架构与面积占比（Slides 50–51，图源 Jouppi et al. 2017）

- **芯片面积比例（Area Proportionality）**：在 TPU v1 芯片上，**算术计算单元占据约 30% 的芯片面积**（远高于通用 CPU 中 ALU 仅占个位数百分比的比例），而**控制逻辑所占面积微乎其微**。
- **极简粗粒度 CISC 指令集（仅 5 条核心指令）**：
  1. `read host memory`（读取主机内存）
  2. `write host memory`（写回主机内存）
  3. `read weights`（预加载权重至脉动阵列）
  4. `matrix_multiply / convolve`（执行矩阵乘或卷积）
  5. `activate`（执行非线性激活函数）

### 2. 脉动阵列（Systolic Array）逐拍执行机制（Slides 52–58）

以一个 $4\times 4$ 的**权重驻留（Weight-Stationary）脉动阵列**为例，核心由 16 个处理单元（PE）、顶部的 **Weights FIFO** 以及底部的 4 个 **32-bit Accumulators（累加器）** 组成。

#### 示例一：矩阵-向量乘法 $y = W x$（Slides 52–57）

首先，权重矩阵 $W$ 通过 Weights FIFO 预加载并**驻留**在 $4\times 4$ PE 阵列中：第 $c$ 列（$c \in \{0,1,2,3\}$）自上而下依次保存 $W$ 第 $c$ 行的 4 个权重 $(w_{c0}, w_{c1}, w_{c2}, w_{c3})$；输入向量 $x = [x_0, x_1, x_2, x_3]^T$ 按行从左侧错位（Skewed）泵入阵列并逐拍向右传递，部分和则沿每列自上而下逐拍累加并汇入底部 32 位累加器：

| 时钟周期（对应 Slide） | 左侧新输入元素 | 阵列内横向传递的 $x$ | 第 0 列向下流动的部分和（计算 $y_0$） | 其他列形成的部分和 |
| :--- | :--- | :--- | :--- | :--- |
| **初始（Slide 52）** | 无 | 权重 $w_{ck}$ 驻留于 PE $(k, c)$ | $0$ | 全部待命 |
| **第 1 拍（Slide 53）** | $x_0$ 进入第 0 行 | $x_0 \to \text{PE}(0,0)$ | 启动 $x_0 w_{00}$ | — |
| **第 2 拍（Slide 54）** | $x_1$ 进入第 1 行 | $x_0 \to (0,1)$，$x_1 \to (1,0)$ | $x_0 w_{00}$ 向下传至 $(1,0)$ | 第 1 列启动 $x_0 w_{10}$ |
| **第 3 拍（Slide 55）** | $x_2$ 进入第 2 行 | $x_0 \to (0,2)$，$x_1 \to (1,1)$，$x_2 \to (2,0)$ | $x_0 w_{00} + x_1 w_{01}$ 传至 $(2,0)$ | 第 1 列：$x_0 w_{10}$ 传至 $(1,1)$ |
| **第 4 拍（Slide 56）** | $x_3$ 进入第 3 行 | $x_0 \to (0,3)$，$x_1 \to (1,2)$，$x_2 \to (2,1)$，$x_3 \to (3,0)$ | $x_0 w_{00} + x_1 w_{01} + x_2 w_{02}$ 传至 $(3,0)$ | 第 1 列：$x_0 w_{10} + x_1 w_{11}$；第 2 列：$x_0 w_{20}$ |
| **第 5 拍（Slide 57）** | 无 | 剩余元素继续右移 | **完整输出 $y_0 = \sum_{k=0}^3 x_k w_{0k}$ 抵达累加器 0！** | 第 1 列：$x_0 w_{10}+x_1 w_{11}+x_2 w_{12}$；第 2 列：$x_0 w_{20}+x_1 w_{21}$；第 3 列：$x_0 w_{30}$ |

此后每过 1 拍，累加器 1、2、3 依次收到完整的 $y_1, y_2, y_3$。

#### 示例二：流水化矩阵-矩阵乘法 $Y = W X$（Slide 58）

当单向量 $x$ 扩展为包含多列的矩阵 $X$（列向量记为 $x^{(0)}, x^{(1)}, x^{(2)}, x^{(3)}$，元素记为 `x00..x03`, `x10..x13`, `x20..x23`, `x30..x33`）时，无需等待前一列算完，只需将后续输入列以同样对角错位的方式**背靠背连续泵入阵列**。稳态下全部 16 个 PE 每个周期都在满负荷执行乘加，每拍都在底部产出新的输出元素。**关键硬件需求**：底部必须配备**多组 $4\times 32\text{-bit}$ 累加器存储体**，用以暂存矩阵 $Y$ 的各个输出列。

### 3. SIMD 与脉动阵列对比及大矩阵分块映射（Slides 59–65）

#### SIMD vs. Systolic Array 架构对比（Slide 59）

| 架构维度（Feature） | SIMD | 脉动阵列（Systolic Array） |
| :--- | :--- | :--- |
| **数据流驱动方式（Dataflow）** | 控制驱动（Control-driven，依赖指令流） | 数据驱动（Data-driven，波前 Wavefront 推进） |
| **局部性与数据复用（Locality / Reuse）** | 有限（Limited） | 同时具备时间局部性与空间局部性（Temporal & Spatial） |
| **通信方式（Communication）** | 全局通信（经由寄存器堆/内存） | 局部邻近通信（Neighbor PEs 点对点直连） |
| **控制逻辑（Control）** | 集中式控制（Centralized） | 分布式控制（Distributed） |
| **面积与能效（perf/$\text{mm}^2$, perf/Watt）** | 中等（Medium） | 极高（Very high） |

#### 将更大矩阵乘法分块映射到小型脉动阵列（Slides 60–63）

假设要在 $4\times 4$ 脉动阵列上计算 $C_{8\times 4096} = A_{8\times 8} \times B_{8\times 4096}$，且硬件底部拥有 **4096 组累加器**（每组可存 4 个 32 位累加值）：
1. **Pass 1（Slide 60）**：将 $A$ 的左上 $4\times 4$ 块加载进阵列，流式输入 $B$ 的上半部分（$4\times 4096$），结果写入 4096 组累加器（对应 $C$ 的前 4 行部分和）；
2. **Pass 2（Slide 61）**：将 $A$ 的右上 $4\times 4$ 块加载进阵列，流式输入 $B$ 的下半部分（$4\times 4096$），**直接累加**到同一批 4096 组累加器上——至此 $C$ 的前 4 行（$4\times 4096$）计算完毕并写出；
3. **Pass 3（Slide 62）**：将 $A$ 的左下 $4\times 4$ 块加载进阵列，再次流式输入 $B$ 的上半部分，写入累加器（对应 $C$ 的后 4 行部分和）；
4. **Pass 4（Slide 63）**：将 $A$ 的右下 $4\times 4$ 块加载进阵列，流式输入 $B$ 的下半部分并累加，最终产出 $C$ 的后 4 行（$4\times 4096$）。

#### TPU 能效表现与代际演进（Slides 64–65）

- **TPU v1 Perf/Watt（Slide 64，图源 Jouppi et al. 2017）**：论文采用所有测试应用的几何平均（GM，Geometric Mean）与加权平均（WM，Weighted Mean），并区分**整机总功耗（Total = 主机 + CPU + TPU）**与**增量功耗（Incremental = 仅计 TPU 自身）**，结果显示 TPU v1 相比同期服务器 CPU（Haswell）与 GPU（K80）实现了数十倍的能效优势。
- **Google TPU 代际演进（Slide 65，来源 The Next Platform）**：从 TPU v1（纯推理、INT8）演进至 v2/v3/v4/v5p/v6（引入 BF16/FP8 训练、高带宽 HBM、多维 Torus 片间光/电高速互联 ICI 与多核架构）。

### 4. 课程延伸：AWS Trainium / NeuronCore 专用架构（衔接 Slide 49 与 Lec 11 / Asst 4）

Slide 49 将 **AWS Trainium 2** 列为与 Google TPU、NVIDIA GPU 并列的代表性云端 AI 加速器，同时它也是 CS149 Fall 2025 第 11 讲编程实战与 Asst 4 的核心实验平台。Trainium 的基本计算核心 **NeuronCore** 完美体现了本讲“异构专用计算引擎 + 显式软件管理片上 SRAM”的设计范式：

- **四大异步专用计算引擎**：
  1. **Tensor Engine（张量引擎）**：$128 \times 128$ 权重驻留脉动阵列，专攻稠密矩阵乘法（BF16/FP16/FP8 输入，FP32 累加）；
  2. **Vector Engine（向量引擎）**：128 通道并行 SIMD 单元，负责逐元素运算、归约、LayerNorm/RMSNorm 及布局变换；
  3. **Scalar Engine（标量/激活引擎）**：128 通道专用非线性计算单元，硬件加速 `exp`、`tanh`、`sigmoid`、`GELU`、`rsqrt` 等超越函数与标量-张量融合操作；
  4. **GpSimd Engine**：通用可编程 SIMD 引擎，用于处理无法直接映射至上述固定管线的自定义算子。
- **两级显式软件管理片上 SRAM（无硬件 Cache）**：
  - **SBUF（State Buffer，状态缓冲区）**：每核 24 MB（NeuronCore-v2）/ 28 MB（Trainium2 NeuronCore-v3），物理划分为 **128 个独立分区（Partition）**，直接对齐 128 行脉动阵列与 128 通道向量/标量引擎，通过异步 **DMA 引擎**在 HBM 与 SBUF 间搬运多维张量块；
  - **PSUM（Partial Sum Buffer，部分和缓冲区）**：每核 2 MB、按 128 分区 × 8 Bank 组织的高精度 FP32 累加器 SRAM，专供 Tensor Engine 原地累加矩阵乘输出，同时允许 Vector/Scalar 引擎并行读取已完成 Bank 的结果进行后处理融合。

### 5. 硬件彩票（Hardware Lottery，Slide 66）

学者 **Sara Hooker** 提出了一个发人深省的系统现象——**硬件彩票（Hardware Lottery）**：

> **定义**：当某项研究构想之所以胜出，是因为它恰好契合当前可用的软件栈与硬件架构，而非它在所有替代研究方向中具有普适的理论优越性时，便发生了“硬件彩票”。

在现代 AI 发展史中，这一现象形成了强大的**正反馈闭环**：

$$\text{TPU / 稠密矩阵乘（算术强度 } \text{OI} \propto n\text{）} \longrightarrow \text{设计 Transformer 模型} \longrightarrow \text{Transformer 统治 AI} \longrightarrow \text{进一步针对矩阵乘特化硬件}$$

---

## 七、可重构数据流架构（Plasticine）与全讲总结（Slides 67–71）

### 1. Plasticine：从 AI 数据流图直接映射到空间硬件（Slides 67–68）

回顾 AI 模型本质上是包含 `GEMM` 与并行模式（`map`、`filter`、`reduce` 等）的数据流图。Stanford Kunle Olukotun 团队提出的 **Plasticine 可重构数据流架构（Reconfigurable Dataflow Architecture，Prabhakar, Zhang, et al., ISCA 2017，亦为 SambaNova 架构的学术源头）** 将数据流图直接空间铺展（Spatially Layout）在芯片上：

- **PCU（Pattern Compute Unit，模式计算单元）**：执行流水化 SIMD / 矩阵向量计算模式；
- **PMU（Pattern Memory Unit，模式存储单元）**：高度分体（Banked）的片上多缓冲 SRAM，专为规则访存模式与生产-消费者流式传递设计；
- **S（Switch，片上交换开关）**：静态/动态可配置互连网络，将 PCU 与 PMU 直接互联构成流式通道。

![AI 模型向可重构数据流架构的映射（Slide 68，Prabhakar, Zhang 等，ISCA 2017）：上层 PyTorch AI 模型被编译为由 map、filter、reduce 与 GEMM 组成的并行模式数据流图，进而直接映射到 Plasticine 芯片的棋盘状 PCU（模式计算单元）、PMU（模式存储单元）与片上交换开关（Switch）阵列上。](/assets/images/accelerators_s68.png)

### 2. 可重构数据流架构 vs. 理想 AI 加速器（Slide 69）

相比指令集处理器（CPU/GPU），可重构数据流架构实现了范式级的开销消除：
- **无指令（No Instructions） $\Rightarrow$ 零取指与译码开销**；
- **极致异步性（Extreme Asynchrony）**：摆脱顺序指令流束缚，**计算（Compute）、访存（Memory）与通信（Communication）**三者天然全异步并发；
- **全面满足理想 AI 加速器的全部五项指标**：分块张量高算力、异步计算、异步访存、异步片间通信以及计算单元间直接流式通信（融合与流水线）。

### 3. 数据流算子融合案例：FlashAttention MetaPipeline（Slide 70）

以大语言模型的核心算子 **FlashAttention** 为例，其计算链为：

$$Q K^T \longrightarrow \text{Mask} \longrightarrow \text{Softmax} \longrightarrow \text{Dropout} \longrightarrow (\times V)$$

在数据流架构上，上述 5 个算子不再作为彼此孤立的 Kernel 逐个写回片外显存，而是直接空间映射到芯片上相邻的 **PCU 与 PMU 阵列**中，形成一条多阶段 **MetaPipeline（元流水线）**：当 `Tile 0` 推进至 $\times V$ 阶段时，`Tile 1` 正在执行 `Dropout`，`Tile 2` 正在执行 `Softmax`，`Tile 3` 正在执行 `Mask`，`Tile 4` 正在执行 $Q K^T$。所有中间激活与注意力分数矩阵始终在片上 PMU 之间流式传递，彻底消除了中间结果的片外 HBM 往返读写。

### 4. 全讲核心总结（Slide 71）

面向 AI 模型高效处理的专用硬件共同具备三大核心支柱：
1. **海量的算术计算单元**（将绝大部分晶体管面积与功耗预算投入到有效 MAC 运算，而非复杂控制逻辑）；
2. **定制化或可配置的空间数据通路（Datapaths）**：在多个粒度上将中间计算结果直接在处理单元之间传递——通过在芯片上**空间排布计算（Spatially Laying Out Computation）**来调度执行；
3. **大容量的片上存储（On-Chip Storage）**：为中间张量与复用权重提供超高带宽、超低能耗的本地快速访问，最大限度压减昂贵的片外显存搬运。
