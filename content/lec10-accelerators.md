本讲系统剖析**硬件专用化**（Hardware Specialization）的第一性原理与现代 AI 加速器的架构演进（对应 Stanford CS149 Fall 2025 Lecture 10，共 71 页讲义）。从移动设备与超大规模数据中心的能量约束出发，讲义先量化拆解通用多核 CPU 与 GPU 在指令流控制和数据搬运上的固有开销，再梳理从 DSP、定制分子动力学超算、FPGA、ASIC 到领域专用加速器（DSA）的效率与可编程性权衡谱系；随后提炼出理想 AI 加速器的五大架构特征，并以此为标尺深入解剖 **NVIDIA Tensor Core**（A100 / H100 / B100）的演进路径、**Google TPU** 与脉动阵列（Systolic Array）的波前数据流机制，以及 **Plasticine** 可重构数据流架构与 FlashAttention 元流水线融合。

---

## 一、能耗受限的计算时代（Slides 1–5）

### Slide 01 · 第 10 讲：硬件专用化

![Slide 01：第 10 讲 硬件专用化](/assets/slides/lec10/slide-01.jpg)

- **课程主题**：第 10 讲——硬件专用化（Lecture 10: Hardware Specialization）。
- **课程信息**：并行计算（Parallel Computing），Stanford CS149, Fall 2025。

### Slide 02 · 能耗受限的计算

![Slide 02：能耗受限的计算](/assets/slides/lec10/slide-02.jpg)

- **章节标题**：能耗受限的计算（Energy-constrained computing）。
- **核心主题**：引出硬件专用化的根本物理驱动力——无论是边缘移动设备还是超大规模数据中心，能量与功率已成为决定计算性能上限的首要约束。

### Slide 03 · 能量（功率 × 时间）受限的计算

![Slide 03：能量（功率 × 时间）受限的计算](/assets/slides/lec10/slide-03.jpg)

现代计算系统在两端尺度上均处于**能量**（Energy = 功率 Power × 时间 Time）受限状态：

- **移动设备受限于能量**（Mobile devices are energy constrained）：
  - 电池续航能力有限（Limited battery life）；
  - 无风扇被动散热条件下的热耗散限制（Heat dissipation without fan）。
- **超级计算机与数据中心同样受限于能量**（Supercomputers and data centers are energy constrained）：
  - 源于机器极其庞大的部署规模——包含数十万颗 CPU 与 GPU（Due to sheer scale of machine: 100,000s of CPUs and GPUs）；
  - 数据中心供电容量限制（Power for datacenter）；
  - 数据中心冷却系统容量限制（Cooling for the data center）。

### Slide 04 · AI 正受限于能源

![Slide 04：AI 正受限于能源](/assets/slides/lec10/slide-04.jpg)

- **核心论断**：AI 正受到能源的刚性制约（AI is Constrained by Energy）：
  - AI 算力需求正呈**指数级增长**（AI demands are growing exponentially）；
  - 数据中心处于**高度能耗受限**状态（Data centers are heavily energy constrained）。
- **产业实证**（讲义中汇总的六则科技与财经媒体报道）：
  - *Hyperscale*：《吉瓦级数据中心园区即将到来》（*The Gigawatt Data Center Campus is Coming*）——超大规模科技公司正积极寻找可承载 1 GW 电力的园区选址，超级园区也在催生新技术与更多可再生能源部署；
  - *The Wall Street Journal*：《极度渴求电力的 AI 数据中心正在自建发电厂》（*AI Data Centers, Desperate for Electricity, Are Building Their Own Power Plants*）——科技公司正暂时绕开公共电网自建燃气轮机等发电设施，催生出“能源西部大开发”；
  - *News（Aaron Klotz, 2024 年 10 月 14 日）*：《埃隆·马斯克在 19 天内建成了 100,000 颗 NVIDIA H200 GPU 集群——黄仁勋称该流程通常需要 4 年》（这些 GPU 隶属于 xAI 超级计算机）；
  - *The Register*：《Oracle 计划用三座小型核反应堆为 1 GW 数据中心供电》（*Oracle wants to power 1GW datacenter with trio of tiny nuclear reactors*，尚未披露成本与投运时间）；
  - *新闻报道（Ross Kelly, 2024 年 3 月 5 日）*：《AWS 斥资 6.5 亿美元购入紧邻 2.5 GW 核电站的数据中心——但仍可能不足以跟上激增的未来能源需求》；
  - *媒体报道*：《Meta 下一代 Llama AI 模型正在“史无前例之大”的 GPU 集群上训练》（生成式 AI 竞赛本质上也是算力竞赛）。

### Slide 05 · 性能、功率与能效恒等式

![Slide 05：性能、功率与能效恒等式](/assets/slides/lec10/slide-05.jpg)

性能（Performance）、功率（Power）与能效（Energy efficiency）之间由如下基本恒等式紧密耦合：

$$\text{Power} = \frac{\text{Ops}}{\text{second}} \times \frac{\text{Joules}}{\text{Op}}$$

- **左侧** $\text{Power}$：在给定散热或供电预算下为**固定上限**（FIXED，红字标出）；
- **中间项** $\frac{\text{Ops}}{\text{second}}$：代表**性能**（Performance），蓝色向上箭头表示我们期望算力吞吐持续提升；
- **右侧项** $\frac{\text{Joules}}{\text{Op}}$：代表单次操作能耗（其倒数衡量**能效**，Energy efficiency），蓝色向下箭头表示在固定功率下，要提升性能就必须持续压低每次运算消耗的焦耳数。
- **核心推论**：更高的能效 $\Longrightarrow$ **专用化 / 固定功能硬件**（Better energy efficiency $\Rightarrow$ Specialization (fixed function)）。
- **关键设问**（右侧红框）：硬件专用化究竟能带来多大数量级的效率提升？（What is the magnitude of improvement from specialization?）

---

## 二、通用处理器为何低效？指令控制与访存开销剖析（Slides 6–10）

### Slide 06 · 追求高能效处理

![Slide 06：追求高能效处理](/assets/slides/lec10/slide-06.jpg)

- **章节标题**：追求高能效处理……（Pursuing highly efficient processing…）。
- **核心指向**：超越通用并行 CPU 与 GPU，进一步走向硬件专用化（specializing hardware beyond just parallel CPUs and GPUs）。

### Slide 07 · 为何“通用处理器”如此低效？

![Slide 07：为何“通用处理器”如此低效？](/assets/slides/lec10/slide-07.jpg)

- **核心问题**：为何“通用处理器”如此低效？（Why is a "general-purpose processor" so inefficient?）
- **课堂追问**：等等……整门课以来我们一直在讨论如何充分压榨多核 CPU 和 GPU 的性能……现在你却告诉我这些平台是“低效”的？（Wait… this entire class we've been talking about making efficient use out of multi-core CPUs and GPUs… and now you're telling me these platforms are "inefficient"?）

### Slide 08 · 现代处理器执行单条指令的复杂度

![Slide 08：现代处理器执行单条指令的复杂度](/assets/slides/lec10/slide-08.jpg)

审视在现代通用处理器上执行**单条指令**所需经历的完整微架构流水线（图源：Eric Chung；能耗饼图源自 Dally et al. 2008, *Efficient Embedded Computing*）：

1. **取指**（Read instruction）：包含虚实地址转换、与指令缓存（icache）通信、访问 icache 等；
2. **译码**（Decode instruction）：将指令翻译为微操作（uops）、访问微操作缓存（uop cache）等；
3. **检查数据依赖与流水线冒险**（Check for dependencies / pipeline hazards）；
4. **识别可用执行资源**（Identify available execution resource）；
5. **用译码后的操作数控制寄存器堆 SRAM 以读取数据**（Use decoded operands to control register file SRAM (retrieve data)）；
6. **将数据从寄存器堆搬运至选定的执行资源**（Move data from register file to selected execution resource）；
7. **执行算术运算**（Perform arithmetic operation）；
8. **将运算结果从执行资源搬回寄存器堆**（Move data from execution resource to register file）；
9. **用译码后的操作数控制写回寄存器堆 SRAM**（Use decoded operands to control write to register file SRAM）。

- **右下角能耗拆解饼图**（*Efficient Embedded Computing*, Dally et al. 2008）：
  - **指令供给**（Instruction supply）：**42%**
  - **数据供给**（Data supply）：**28%**
  - **时钟与控制**（Clock and Control）：**24%**
  - **真正用于算术运算**（Arithmetic）：仅 **6%**！
- **复习思考题**（Review question）：
  - SIMD 执行是如何降低特定类型计算的开销的？（How does SIMD execution reduce overhead of certain types of computations?）
  - 这些计算必须满足哪些性质？（What properties must these computations have?）

### Slide 09 · H.264 视频编码：即便使用 SIMD，功能单元能耗占比仍然极小

![Slide 09：H.264 视频编码功能单元能耗占比](/assets/slides/lec10/slide-09.jpg)

本页引用 Hameed 等人（ISCA 2010）对 H.264 视频编码器四个关键阶段的能耗拆解柱状图（Energy Consumption Breakdown）：

- **四大编码阶段**（横轴分组）：
  1. **IME**：整像素运动估计（integer motion estimation）；
  2. **FME**：亚像素运动估计（fractional / subpixel motion estimation）；
  3. **IP**：帧内预测、离散余弦变换与量化（intra-frame prediction, DCT/DTC, quantization）；
  4. **CABAC**：上下文自适应二进制算术编码（arithmetic encoding）。
- **每组对比四种实现级别**：基础 `RISC`、启用向量与超长指令字的 `SIMD+VLIW`、算子融合指令扩展 `OP Fus`，以及高度定制的融合复合指令 `Magic`。
- **纵轴堆叠图例**（从上到下）：
  - **FU**（红框重点标出）：功能单元（functional units）
  - **RF**：寄存器堆读取（register fetch）
  - **Ctrl / Ctl**：各类流水线控制逻辑（misc pipeline control）
  - **Pip**：流水线级间寄存器（pipeline registers (interstage)）
  - **D-$**：数据缓存（data cache）
  - **IF**：取指与指令缓存（instruction fetch + instruction cache）
- **核心发现**：图中红色箭头与红框特别标出 `SIMD+VLIW` 列顶端的 `FU` 区块——**即便视频编码已用 SIMD+VLIW 指令高度向量化实现，功能单元本身消耗的能量仍仅占总能耗的极小一部分**（约 5%–12%），绝大部分能量依然耗散在取指（IF）、数据缓存（D-$）、流水线寄存器（Pip）与寄存器堆读写（RF）上；只有引入针对应用定制的融合指令（`Magic`）后，控制与访存开销才显著压缩，FU 占比才上升至 40% 左右。

### Slide 10 · 快速傅里叶变换（FFT）：专用化的吞吐率与能效收益

![Slide 10：快速傅里叶变换专用化的吞吐率与能效收益](/assets/slides/lec10/slide-10.jpg)

本页引用 Chung 等人（MICRO 2010）在统一 40 nm 工艺下对不同规模 $\log_2(N)$（数据规模 $N$ 从 $2^4$ 到 $2^{20}$）的 FFT 计算在五类平台上的实测基准对比（比较对象：`Core i7` CPU、`LX760` FPGA、`GTX285` 与 `GTX480` GPUs，以及专用 `ASIC`）：

- **上图：面积归一化 FFT 性能**（Area-normalized FFT Performance (40nm)，纵轴为对数坐标 $\text{Pseudo-GFLOP/s per mm}^2$）：
  - `Core i7` CPU 位于最底部（约 $0.1\text{–}0.4\text{ GFLOP/s/mm}^2$）；
  - `GTX285`、`GTX480` GPU 与 `LX760` FPGA 聚集在中间带（约 $0.6\text{–}1.5\text{ GFLOP/s/mm}^2$）；
  - `ASIC` 高居顶部（超过 $200\text{ GFLOP/s/mm}^2$）。
  - **右侧结论**：
    - **ASIC 仅需约 $1/1000$ 的芯片面积即可提供与单颗 CPU 核心相同的性能**（ASIC delivers same performance as one CPU core with $\sim 1/1000\text{th}$ the chip area）；
    - **GPU 核心的面积效率约比 CPU 核心高 5–7 倍**（GPU cores: $\sim 5\text{–}7$ times more area efficient than CPU cores）。
- **下图：FFT 能效对比**（FFT Energy Efficiency (40nm)，纵轴为对数坐标 $\text{Pseudo-GFLOPs per J}$）：
  - `Core i7` 位于最底部（$< 1\text{ GFLOPs/J}$）；
  - `GTX285` / `GTX480` GPU 约为 $2\text{–}4\text{ GFLOPs/J}$；
  - `LX760` FPGA 约为 $7\text{–}9\text{ GFLOPs/J}$；
  - `ASIC` 接近 $100\text{ GFLOPs/J}$。
  - **右侧结论**：**ASIC 仅消耗约 $1/100$ 的功耗即可提供与单颗 CPU 核心相同的性能**（ASIC delivers same performance as one CPU core using only $\sim 1/100\text{th}$ the power）。

---

## 三、专用化硬件谱系：DSP、定制超算、FPGA 与 ASIC（Slides 11–19）

### Slide 11 · 数字信号处理器（DSPs）

![Slide 11：数字信号处理器（DSPs）](/assets/slides/lec10/slide-11.jpg)

- **架构特征**：
  - 依然属于可编程处理器，但采用更简洁的指令流控制路径（Programmable processors, but simpler instruction stream control paths）；
  - 通过复杂指令（如 SIMD / VLIW）在单条指令内执行大量操作，从而**摊薄控制逻辑的开销**（Complex instructions (e.g., SIMD/VLIW): perform many operations per instruction (amortize cost of control)）。
- **代表实例：高通 Hexagon DSP**（Qualcomm Hexagon DSP）：
  - 广泛应用于高通骁龙（Snapdragon）SoC 的调制解调器（modem）、音频处理以及日益增长的图像处理任务；
  - 搭载于 Google Pixel 手机中（右下角图示）。
- **超长指令字（VLIW）概念**：VLIW 即 “very-long instruction word”——**单条指令包同时指定多个彼此不同的操作并发执行**（与 SIMD 对多份数据执行相同操作形成对比）。
- **右上角 Hexagon 微架构框图**：
  - 支持可变长度指令包（每包 1–4 条指令，经由指令缓存与指令单元分发）；
  - 连接片外 DDR 内存与片上 L2 Cache / TCM（紧耦合存储器）及数据缓存；
  - 包含**双 64 位访存/ALU 数据单元**（Dual 64-bit load/store units，兼作 32 位 ALU）与**双 64 位向量执行单元**（支持标准 8/16/32/64 位数据类型、SIMD 向量化乘加/移位/重排/位运算，每周期最高 8 次 16 位 MAC 或 2 次单精度 FMA）；
  - 统一寄存器堆（每线程 32 个 32 位通用寄存器，无独立地址或累加寄存器，更利于编译器调度）。
- **左下角 FFT 最内层循环单包指令剖析**（Hexagon DSP 每周期可等效执行 **29 条 “RISC” 操作**）：

```text
{ R17:16 = MEMD(R0++M1)                  // 64 位加载（带后自增寻址）
  MEMD(R6++M1) = R25:24                  // 64 位存储（带后自增寻址）
  R20 = CMPY(R20, R8):<<1:rnd:sat        // 复数乘法（含左移 1 位、舍入与饱和）
  R11:10 = VADDH(R11:10, R13:12)         // 向量 4×16 位加法
}:endloop0                               // 零开销硬件循环（自动计数递减、比较并跳回循环头）
```

### Slide 12 · 用于分子动力学的 Anton 超级计算机

![Slide 12：用于分子动力学的 Anton 超级计算机](/assets/slides/lec10/slide-12.jpg)

- **研发机构**：DE Shaw Research 研发的极致专用超级计算机。
- **核心架构特性**：
  - **Anton 1（2008 年）**：专用于模拟蛋白质的时间演化过程（simulates time evolution of proteins）；
  - 定制 **ASIC** 专门计算粒子间相互作用力（整机部署 512 颗该专用 ASIC）；
  - 配备面向吞吐率优化的专用子系统，用于高效执行快速傅里叶变换（FFT）；
  - 定制低延迟片间通信网络，专门契合 $N$ 体模拟（N-body simulations）的通信模式。
- **右侧粒子相互作用流水线框图**：
  - 顶部输入 `Tower Particles` 与 `Plate Particles`，分别存入 `Plate Particle Position and Parameter FIFO` 与 `Tower Particle Position and Parameter RAM`，由 `Plate and Tower Particle Match Units` 与 `Pair Queue and Select` 筛选需计算的粒子对；
  - 随后进入两条并行的专用硬件求值流水线：左侧经 `Particle Distance Calculations` 计算距离平方 $r^2$ 并送入 `Electrostatic Function Evaluator`（结合电荷 $q_p, q_t$ 计算静电力），右侧经 `Combining Rule Calculations` 计算 $1/\sigma^2$ 与 $\varepsilon$ 并送入 `Van der Waals Function Evaluator`（计算范德华力）；
  - 经 `Adder` 与 `Multiplier` 输出三维力向量 $\text{Force}(x, y, z)$、势能（Potentials）与能量（Energy），最后在 `Tower and Plate Force Reduction` 模块完成归约输出 `Tower Forces` 与 `Plate Forces`。
- **最新代际对比**（底部文字）：**Anton 3（2025 年）的速度大约是同期 GPU 的 20 倍**（Anton 3 (2025) is approximately 20 times faster than a contemporary GPU）。

### Slide 13 · 面向深度神经网络推理的专用处理器

![Slide 13：面向深度神经网络推理的专用处理器](/assets/slides/lec10/slide-13.jpg)

- **里程碑案例**：Google 张量处理单元 **TPU**（Tensor Processing Unit），专为加速深度学习运算而设计。左侧展示了第一代 TPU 散热板卡照片与 Norm Jouppi（Google Fellow）于 2016 年 5 月 18 日发表的官宣博文《Google 以定制 TPU 芯片强力加速机器学习任务》（*Google supercharges machine learning tasks with TPU custom chip*）。
- **学术界井喷**：紧随其后，顶级计算机体系结构会议（ISCA / MICRO 等）涌现出海量关于深度学习 ASIC 与神经网络加速器的论文，讲义右侧列举了 2016 年的代表作清单：
  - *Cambricon: an Instruction set architecture for neural networks*, Liu et al., ISCA 2016
  - *EIE: Efficient Inference Engine on Compressed Deep Neural Network*, Han et al., ISCA 2016
  - *Cnvlutin: Ineffectual-Neuron-Free Deep Neural Network Computing*, Albericio et al., ISCA 2016
  - *Minerva: Enabling Low-Power, Highly-Accurate Deep Neural Network Accelerators*, Reagen et al., ISCA 2016
  - *vDNN: Virtualized Deep Neural Networks for Scalable, Memory-Efficient Neural Network Design*, Rhu et al., MICRO 2016
  - *Fused-Layer CNN Architectures*, Alwani et al., MICRO 2016
  - *Eyeriss: A Spatial Architecture for Energy-Efficient Dataflow for Convolutional Neural Network*, Chen et al., ISCA 2016
  - *PRIME: A Novel Processing-in-memory Architecture for Neural Network Computation in ReRAM-based Main Memory*, Chi et al., ISCA 2016
  - *DNNWEAVER: From High-Level Deep Network Models to FPGA Acceleration*, Sharma et al., MICRO 2016

### Slide 14 · 现场可编程门阵列（FPGAs）

![Slide 14：现场可编程门阵列（FPGAs）](/assets/slides/lec10/slide-14.jpg)

- **定位**：介于固定功能 ASIC 与通用处理器之间的中间形态（Middle ground between an ASIC and a processor）。
- **核心组成**：FPGA 芯片内部提供由可编程互连网络连接的逻辑块阵列（array of logic blocks, connected by interconnect），由程序员定义的数字电路逻辑直接由 FPGA 硬件阵列实现（Programmer-defined logic implemented directly by FPGA）。
- **图解说明**（图源：Bai et al. 2014；右上角为 Altera Cyclone IV 芯片实物图）：
  - **图 (a) 芯片整体架构**：二维网格排布的**逻辑块**（Logic Block）、纵横交错的可编程**布线结构**（Routing Fabric），以及四周的 **I/O 块**（I/O Block）；
  - **图 (b) 单个逻辑块内部结构**：输入信号 $x_1, x_2, x_3, x_4$ 与进位链 $C_{\text{in}} \to C_{\text{out}}$ 接入核心的**可编程查找表**（Programmable lookup table, LUT），其输出既可直接经多路选择器（MUX）作为组合逻辑输出 $y$，也可先打入**触发器 / 寄存器**（Flip flop, FF，标注 $D/Q$）再经 MUX 作为时序逻辑输出。

### Slide 15 · 使用查找表（LUT）描述组合逻辑

![Slide 15：使用查找表（LUT）描述组合逻辑](/assets/slides/lec10/slide-15.jpg)

- **实例**：Xilinx Virtex-7 FPGA 中的 **6 输入、1 输出查找表**（LUT6）——可将 `LUT6` 视为一张包含 $2^6 = 64$ 个表项的真值表（Think of a LUT6 as a 64 element table）。
- **左侧示例：用单个 LUT6 实现 6 输入与门（6-input AND）**：输入为 `in0`–`in5`，输出为 `out0`：

| 输入编码（In） | 输出值（Out） |
| :---: | :---: |
| `0` | `0` |
| `1` | `0` |
| `2` | `0` |
| `3` | `0` |
| $\vdots$ | $\vdots$ |
| `63`（全 1） | `1` |

- **右侧示例**（图源：Zia 2013）：通过将 **8 个 LUT6 级联成树状结构**，可构造一个 **40 输入与门**（40-input AND），关键路径逻辑级数（延迟）为 **delay = 3**（第一级 5 个 LUT6 并行归并，第二级 2 个 LUT6 接力汇聚，第三级 1 个 LUT6 汇总所有中间输出与剩余直连输入并输出 `out`）。

### Slide 16 · 现代 FPGA 的异构硬核化

![Slide 16：现代 FPGA 的异构硬核化](/assets/slides/lec10/slide-16.jpg)

- **现代 FPGA 的核心演进**：大量芯片面积被专门分配给固定功能的**硬核门电路**（A lot of area devoted to hard gates），以弥补纯软逻辑在面积、频率与能耗上的损耗：
  - **存储块**（Memory blocks, SRAM）；
  - **数字信号处理块**（DSP blocks，内置硬件乘法器）；
  - **嵌入式 CPU 硬核**（ARM、RISC-V 等）。
- **开发方式**：通常使用硬件描述语言进行编程，例如 **Verilog**（对应 Stanford EE108 课程内容）。
- **左侧架构示意图**：外围为 `I/O pins`，内部通过 `Interconnect Network` 与菱形 `Switch Matrix`（开关矩阵）将灰色的 `Logic Block`、紫色的 `DSP Block` 与粉色的 `Memory Block` 混合排布并互联。

### Slide 17 · 云端 FPGA：Amazon EC2 F1 / F2

![Slide 17：云端 FPGA：Amazon EC2 F1 与 F2](/assets/slides/lec10/slide-17.jpg)

- **云端普及**：FPGA 现已作为标准云服务资源部署于亚马逊云服务（Amazon EC2 F1 / F2）。
- **图解：F1 实例内部 FPGA 硬件规格**（What's Inside the F1 FPGA?，基于 Xilinx UltraScale+ 架构）：
  - **系统逻辑块**（System Logic Block，黄色）：单颗 F1 FPGA 提供超过 **200 万**（2M）个逻辑块；
  - **DSP 数学运算块**（DSP (Math) Block，蓝色）：单颗 FPGA 内置超过 **5000** 个专用乘法累加 DSP 块；
  - **I/O 块**（I/O Blocks）：用于对外高速通信，例如连接 4 组 **DDR-4** 内存通道、**PCIe** 主机总线或片间互联环（**FPGA Link** / ring）；
  - **块状内存**（Block RAM）：单颗 FPGA 拥有超过 **60 Mb** 的片内 Block RAM，以及超过 **230 Mb** 的嵌入式 **UltraRAM**。

### Slide 18 · 计算专用化的能效收益经验法则

![Slide 18：计算专用化的能效收益经验法则](/assets/slides/lec10/slide-18.jpg)

以 CPU 上高质量优化的 C 代码为基准，硬件专用化带来的经验能效收益（Rules of thumb: compared to high-quality C code on CPU…）如下：

- **吞吐率最大化处理器架构**（例如 GPU 核心，Throughput-maximized processor architectures: e.g., GPU cores）：
  - 性能功耗比（perf / watt）约提升 **10 倍**（Approximately 10x improvement in perf / watt）；
  - **前提假设**：代码能够良好映射到宽数据并行执行模型，且属于**计算受限**（compute bound）任务。
- **固定功能 ASIC**（专用集成电路，Fixed-function ASIC, "application-specific integrated circuit"）：
  - 性能功耗比可逼近 **100–1000 倍甚至更高**（Can approach 100-1000x or greater improvement in perf/watt）；
  - **前提假设**：代码属于**计算受限**任务，且**并非以高精度浮点运算为主**（Assuming code is compute bound and is not floating-point math——因为单次浮点算术本身的物理能耗下限较高，会限制相对加速倍数的天花板）。

### Slide 19 · 能效与可编程性的权衡谱系

![Slide 19：能效与可编程性的权衡谱系](/assets/slides/lec10/slide-19.jpg)

本页展示了 Pat Hanrahan 设计的经典“**能效 vs. 可编程性**”（Efficiency vs. Programmability）连续谱系（从左至右，能效由低到高，可编程难度由易到难）：

| 硬件类别 | 代表形态 / 实例 | 相对能效提升 | 可编程性与成本特征 |
| :--- | :--- | :---: | :--- |
| **能效优化 CPU** | ARM 等低功耗通用处理器 | 基准（$1\times$） | **最易于编程**（Easiest to program） |
| **面向吞吐率的处理器** | GPU | **约 $10\times$ 更高能效** | 通用数据并行编程（如 CUDA） |
| **可编程 DSP** | Qualcomm Hexagon | 介于 GPU 与 DSA 之间 | 面向信号处理的 VLIW / SIMD 指令编程 |
| **领域专用加速器**（DSA） | Google TPU | **约 $20\times$** | **借助领域特定语言（DSL，如 DNN 框架）实现受限领域的可编程性** |
| **FPGA / 可重构逻辑** | Xilinx Virtex-5 等 | **约 $50\times$？？？**（学界与业界尚无定论，jury still out） | **难以编程**（降低编程门槛仍是活跃研究领域） |
| **固定功能 ASIC** | 视频编解码、音频播放、相机 RAW 处理、未来神经网络芯片？ | **约 $100\text{–}1000\times$ 更高能效** | **不可编程，且设计、验证与流片成本高达数千万至数亿美元**（10-100's millions of dollars） |

---

## 四、AI 算力演进与理想 AI 加速器模型（Slides 20–28）

### Slide 20 · AI 进步高度依赖硬件算力提升

![Slide 20：AI 进步高度依赖硬件算力提升](/assets/slides/lec10/slide-20.jpg)

本页引用 **Epoch AI** 的统计图表《算力扩展与算法进步的相对贡献》（*Relative contribution of compute scaling and algorithmic progress*），纵轴为相对于 2014 年的**有效算力**（Effective compute, Relative to 2014，对数刻度 $10^0$ 至 $10^{12}$），横轴为年份（2014–2023）：

- **算力规模扩展**（Compute scaling，下方青绿色区域）：贡献了约 **$1.7 \times 10^7$ 倍**的增长，图中标出了 `LSTM`、`GPT-2`、`Turing-NLG`、`OPT-175B` 与 `Chinchilla` 等里程碑模型的位置；
- **算法效率进步**（Algorithmic progress，上方浅蓝色叠加区域）：在同期贡献了约 **$2.2 \times 10^4$ 倍**的额外有效算力乘数；
- **核心洞察**：尽管算法进步贡献惊人，但过去十年推动 AI 能力跃升的首要乘法引擎依然是硬件算力的数量级扩张（超千万倍）。

### Slide 21 · GPU 上的 AI 模型

![Slide 21：GPU 上的 AI 模型](/assets/slides/lec10/slide-21.jpg)

许多高性能 AI 模型实现都以 GPU（图示为 **NVIDIA H100** SXM 模组）为主要目标平台，原因有三：

- **高算术强度计算**（High arithmetic intensity computations）：深度神经网络核心算子的计算特征与**稠密矩阵-矩阵乘法**（dense matrix-matrix multiplication）高度相似；
- **受益于算力充沛的 GPU 架构**（Benefit from flop-rich GPU architectures）；
- **成熟的极致优化内核库生态**（Highly-optimized library of kernels exist for GPUs，如 `cuDNN`）。

### Slide 22 · 为何 GPU 对 AI 模型加速而言可能并非最优平台？

![Slide 22：为何 GPU 对 AI 模型加速而言可能并非最优平台](/assets/slides/lec10/slide-22.jpg)

- **核心发问**：为什么 GPU 对于 AI 模型加速而言可能是一个次优平台？（Why might a GPU be a sub-optimal platform for AI Model Acceleration?）
- **提示**：我们真的需要一颗通用处理器吗？（Hint: is a general purpose processor needed?）

### Slide 23 · 理想 AI 模型加速器的五大特征

![Slide 23：理想 AI 模型加速器的五大特征](/assets/slides/lec10/slide-23.jpg)

一颗**理想的 AI 模型加速器**（Ideal AI Model Accelerator）应同时具备以下五大特征：

1. **高峰值 TFLOPs 与高能效**（High peak TFLOPs and energy efficiency）；
2. **高内存带宽**（High memory bandwidth）；
3. **易于编写高性能程序**（Simple to program for high-performance）；
4. **在计算受限模型上达到性能上限**（Reaches performance bound on compute-bound models）；
5. **在带宽受限模型上同样达到性能上限**（Reaches performance bound on BW-bound models）。

- **底部 Roofline 模型图示**：横轴为算术强度 `Arithmetic Intensity (Ops/BW)`（刻度 `1/4, 1/2, 1, 2, 4, 8, 16`），纵轴为吞吐率 `Throughput (Ops/sec)`；左侧蓝色斜坡区为**带宽受限区**（BW-bound regime），右侧粉色平台区为**计算受限区**（Compute bound regime）。理想加速器应在两个区间均能紧贴屋顶线运行。

### Slide 24 · 异步（非阻塞）执行

![Slide 24：异步（非阻塞）执行](/assets/slides/lec10/slide-24.jpg)

- **核心理念**：**在较早操作尚未完成之前就启动后续操作**（Start later operations before earlier operations are complete）。
- **时序流水线图示**：
  - 左侧列出了顺序程序视角下的操作序列：`LD0`, `AO0`, `ST0`, `LD1`, `AO1`, `ST1`, `LD2`, `AO2`, `ST2`；
  - 右侧图例区分三类操作：蓝色 = 加载数据（`Load data`, `LD`）、橙色 = 算术运算（`Arithmetic operations`, `AO`）、绿色 = 写回结果（`Store result`, `ST`）；
  - 通过非阻塞异步执行，硬件将不同批次的加载、计算与写回错拍重叠：在执行 `AO0` 的同时发起 `LD1`，在写回 `ST0` 与执行 `AO1` 的同时发起 `LD2`，以此类推，从而最大化硬件单元利用率并隐藏访存延迟。

### Slide 25 · AI 模型本质上是数据流图

![Slide 25：AI 模型本质上是数据流图](/assets/slides/lec10/slide-25.jpg)

- **上层多模态应用**（顶部三幅配图）：自然语言翻译（Translate）、视觉监控/医学影像分析、工业机器人控制等形态各异的 AI 任务；
- **底层统一抽象**（底部数据流图）：所有这些应用均可归约为由张量算子构成的**有向数据流图**（Dataflow Graph）：
  - 输入样本 `Sample` 与第一层权重 `Weights` 送入 `GEMM 1`（通用矩阵乘法） $\to$ 池化层 `Pool` $\to$ 结合第二层权重 `Weights` 执行 `GEMM 2` $\to$ `SoftMax` $\to$ `Sum`；
  - 图中特别绘有一条从 `Pool` 绕过 `GEMM 2` 与 `SoftMax` 直连 `Sum` 的跳跃边（典型残差连接 / skip connection），体现数据流图中的生产者-消费者复用关系。

### Slide 26 · 理想 AI 模型加速器（一）：分块张量与数据搬运代价

![Slide 26：理想 AI 模型加速器与分块张量](/assets/slides/lec10/slide-26.jpg)

- **基于分块的 AI 加速器编程模型**（Tiled AI accelerator programming model）：
  - `CUTLASS`
  - `Triton`
  - `Thunderkittens`
- **特性对照表（第 1 项）**：

| 特性（Feature） | 原因（Why?） |
| :--- | :--- |
| **分块张量**（Tiled tensors，例如 $16\times 16$、$32\times 32$） | 在 GEMM 上最大化 TFLOPS；降低指令开销（Low instr. overhead） |

- **关键瓶颈洞察**：**GEMM 计算本身很廉价，但数据搬运非常昂贵**（GEMM computation is cheap, but data movement is expensive），其代价体现在三个物理维度：
  - **芯片面积**（Silicon area）；
  - **功耗瓦数**（Watts）；
  - **访问延迟纳秒数**（Nanoseconds）。

### Slide 27 · 理想 AI 模型加速器（二）：最小化数据搬运代价

![Slide 27：理想 AI 模型加速器：最小化数据搬运代价](/assets/slides/lec10/slide-27.jpg)

为掩盖并摊薄数据搬运代价，在理想加速器特性表中进一步加入三项**异步重叠**机制：

| 特性（Feature） | 原因（Why?） |
| :--- | :--- |
| **分块张量**（Tiled tensors，例如 $16\times 16$、$32\times 32$） | 在 GEMM 上最大化 TFLOPS；降低指令开销 |
| **异步计算**（Asynchronous compute） | 重叠计算与内存访问（Overlap compute and memory access） |
| **异步内存访问**（Asynchronous memory access） | 重叠计算与内存访问（Overlap compute and memory access） |
| **异步片间通信**（Asynchronous chip-to-chip communication） | 重叠计算、内存访问与芯片间通信（Overlap compute, memory and communication） |

### Slide 28 · 理想 AI 模型加速器（三）：避免片外数据访问

![Slide 28：理想 AI 模型加速器：避免片外数据访问](/assets/slides/lec10/slide-28.jpg)

在前述四项基础上，理想 AI 模型加速器还需要第五项终极能力——**避免不必要的片外数据访问**（Avoid Off-chip Data Access）：

| 特性（Feature） | 原因（Why?） |
| :--- | :--- |
| **分块张量**（Tiled tensors，例如 $16\times 16$、$32\times 32$） | 在 GEMM 上最大化 TFLOPS；降低指令开销 |
| **异步计算**（Asynchronous compute） | 重叠计算与内存访问 |
| **异步内存访问**（Asynchronous memory access） | 重叠计算与内存访问 |
| **异步片间通信**（Asynchronous chip-to-chip communication） | 重叠计算、内存访问与芯片间通信 |
| **计算单元到计算单元的直接通信**（Compute unit to compute unit comm.） | 实现**算子融合与流水化**（Fusion and pipelining），支持**流式数据流**（Streaming Dataflow） |

---

## 五、专用指令、低精度格式与 NVIDIA GPU 架构演进（Slides 29–47）

### Slide 29 · 专用指令支持

![Slide 29：专用指令支持](/assets/slides/lec10/slide-29.jpg)

- **章节标题**：专用指令支持（Special instruction support）。
- **核心过渡**：本节探讨如何通过更粗粒度的矩阵指令、更低位宽的数值格式以及专用数据搬运引擎，将通用 GPU 一步步特化为极高吞吐的 AI 计算引擎。

### Slide 30 · 回顾：计算专用化 = 高能效

![Slide 30：回顾：计算专用化等于高能效](/assets/slides/lec10/slide-30.jpg)

本页将 Slide 08 的能耗饼图与 Slide 18 的经验法则合并回顾（来源：Chung et al. 2010；Dally et al. 2008，图源 Eric Chung）：

- **经验法则**（相较于 CPU 上高质量 C 代码）：
  - **吞吐率最大化处理器架构**（如 GPU 核心）：性能功耗比提升约 **10 倍**（前提：代码契合宽数据并行且计算受限）；
  - **固定功能 ASIC**：性能功耗比可达 **100–1000 倍以上**（前提：代码计算受限且非高精度浮点运算）。
- **右侧饼图重申**：通用嵌入式处理器中，指令供给占 **42%**、数据供给占 **28%**、时钟与控制占 **24%**，真正用于算术运算的能耗仅占 **6%**。

### Slide 31 · 回顾：数据搬运具有极高能耗代价

![Slide 31：回顾：数据搬运具有极高能耗代价](/assets/slides/lec10/slide-31.jpg)

- **现代系统设计铁律**：永远致力于减少计算机中的数据搬运量（Rule of thumb in modern system design: always seek to reduce amount of data movement in a computer）。
- **数量级估算**（“Ballpark” numbers，来源：Bill Dally [NVIDIA]、Tom Olson [ARM]）：
  - **整数运算**（Integer op）：约 **1 pJ** \*
  - **浮点运算**（Floating point op）：约 **20 pJ** \*
  - **从片上 1 mm 外的小型本地 SRAM 读取 64 位**（红字突出显示）：约 **26 pJ**
  - **从低功耗移动 DRAM（LPDDR）读取 64 位**：约 **1200 pJ**
- **脚注说明**（\*）：上述算术能耗仅指执行逻辑运算本身的能量开销，**尚未计入指令译码、从寄存器堆加载数据等控制与数据供给开销**。由此可见，一次片外 DRAM 读取的能耗高达整数运算的上千倍、浮点运算的数十倍。

### Slide 32 · 用更复杂的指令摊薄指令流控制开销

![Slide 32：用更复杂的指令摊薄指令流控制开销](/assets/slides/lec10/slide-32.jpg)

单条指令封装的算术工作量越大，可编程性开销（指令流、控制逻辑等）相对于纯算术能耗的比例就越低：

| 复杂指令粒度 | 估算的可编程性开销（指令流、控制等） |
| :--- | :---: |
| **半精度乘加**（Half-precision FMA, fused multiply-add） | **2000%** |
| **半精度 4 维向量点积**（Half-precision DP4, vec4 dot product） | **500%** |
| **半精度 $4\times 4$ 矩阵乘加**（Half-precision 4×4 MMA, matrix-matrix multiply + accumulate） | **27%** |

- **核心原则**：将指令流处理的固定开销摊薄到单条复杂指令所包含的大量算术操作上（Key principle: amortize cost of instruction stream processing across many operations of a single complex instruction）。

### Slide 33 · 数值数据格式对比

![Slide 33：数值数据格式对比](/assets/slides/lec10/slide-33.jpg)

本页系统对比深度学习常用的浮点与整数格式（Slide credit: Bill Dally）。复习 IEEE-754 标准 FP32 数值表示公式：

$$(-1)^{S} \times \left(1 + M \times 2^{-23}\right) \times 2^{(E - 127)}$$

各数据格式位宽分配（符号位 $S$、指数位 $E$、尾数/数值位 $M$）、动态范围与相对精度汇总如下：

| 格式 | 符号位 $S$ | 指数位 $E$ | 尾数/数值位 $M$ | 表示范围（Range） | 精度（Accuracy） |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **FP32** | 1 | 8 | 23 | $10^{-38} \text{–} 10^{38}$ | `0.000006%` |
| **FP16** | 1 | 5 | 10 | $6\times 10^{-5} \text{–} 6\times 10^{4}$ | `0.05%` |
| **Int32** | 1 | — | 31 | $0 \text{–} 2\times 10^{9}$ | 精确（Exact） |
| **Int16** | 1 | — | 15 | $0 \text{–} 6\times 10^{4}$ | 精确（Exact） |
| **Int8** | 1 | — | 7 | $0 \text{–} 127$ | 精确（Exact） |
| **BF16** | 1 | 8 | 7 | 与 FP32 相同的动态范围 | 低于 FP32 的尾数精度 |
| **BF8 E4M3** | 1 | 4 | 3 | `0 – 448` | 更高尾数精度，范围较窄 |
| **BF8 E5M2** | 1 | 5 | 2 | `0 – 57344` | 与 FP16 同指数位，范围更宽 |

- **设计要点**：`BF16`（Brain Floating Point）保留了与 `FP32` 相同的 8 位指数，因此具备与 `FP32` 相同的动态范围、不易梯度溢出，仅缩减尾数至 7 位，大幅降低乘法器硬件面积与功耗；8 位浮点进一步衍生出偏重精度的 `E4M3` 与偏重范围的 `E5M2` 两种变体。

### Slide 34 · 计算与访存的能耗及芯片面积代价

![Slide 34：计算与访存的能耗及芯片面积代价](/assets/slides/lec10/slide-34.jpg)

本页展示了 TSMC 45 nm 工艺下不同位宽与数据类型的算术运算及访存的相对能耗与相对芯片面积对数条形图（能耗数据源自 Mark Horowitz, *"Computing's Energy Problem (and what we can do about it)"*, ISSCC 2014；面积数据源自使用 Design Compiler 与 DesignWare 浮点库在 TSMC 45 nm 节点下的综合结果）：

| 操作类型（Operation） | 单次能耗（pJ） | 芯片面积（$\mu\text{m}^2$） |
| :--- | :---: | :---: |
| **8b Add**（8 位整数加） | `0.03` | `36` |
| **16b Add**（16 位整数加） | `0.05` | `67` |
| **32b Add**（32 位整数加） | `0.1` | `137` |
| **16b FP Add**（16 位浮点加） | `0.4` | `1360` |
| **32b FP Add**（32 位浮点加） | `0.9` | `4184` |
| **8b Mult**（8 位整数乘） | `0.2` | `282` |
| **32b Mult**（32 位整数乘） | `3.1` | `3495` |
| **16b FP Mult**（16 位浮点乘） | `1.1` | `1640` |
| **32b FP Mult**（32 位浮点乘） | `3.7` | `7700` |
| **32b SRAM Read (8KB)** | `5` | N/A |
| **32b DRAM Read** | `640` | N/A |

- **关键对比**：
  - 将乘法从 **32 位浮点**（3.7 pJ, $7700\ \mu\text{m}^2$）降至 **8 位整数**（0.2 pJ, $282\ \mu\text{m}^2$），单次运算能耗骤降 **18.5 倍**，硬件面积缩小 **27.3 倍**；
  - 一次 **32 位 DRAM 读取**（640 pJ）的能耗是 **8 位整数加法**（0.03 pJ）的 **21,000 余倍**，是 **32 位浮点乘法**（3.7 pJ）的 **173 倍**。

### Slide 35 · Ampere 架构 GPU 流多处理器：A100 SM

![Slide 35：Ampere 架构 GPU SM（A100）](/assets/slides/lec10/slide-35.jpg)

- **单个 A100 SM 核心硬件配置**（图示为 GA100 SM 内部四大子分区框图，顶部共享 L1 指令缓存，每个分区内含 L0 指令缓存、Warp Scheduler、Dispatch Unit、$16384\times 32\text{-bit}$ 寄存器堆、INT32/FP32/FP64 流水线、LD/ST 与 SFU 单元以及大型绿色 `TENSOR CORE` 阵列，底部共享 192 KB L1 数据缓存/共享内存与 4 个纹理单元）：
  - **64 个 FP32 ALU**（乘加单元，mul-add）；
  - **32 个 INT32 ALU**；
  - **4 个张量核心**（“tensor cores”，红字标注）：
    - 单条指令执行 $8\times 4$ 乘以 $4\times 8$ 的矩阵乘加运算 $A \times B + D$；
    - 矩阵 $A, B$ 以 `FP16` 存储，累加矩阵 $D$ 使用 `FP32`（右侧红字亦注明：单条指令执行 $8\times 4 \times 4\times 8$ FP16 加 $8\times 8$ TF32/累加运算）。
- **整颗 GA100 GPU 规格汇总**（共 **108 个 SM 核心**）：
  - **6,912 个 FP32 乘加 ALU**；
  - **432 个 Tensor Core**；
  - **1.4 GHz 最高时钟频率**；
  - $= \mathbf{19.5\text{ TFLOPs}}$ **FP32 通用算力**；
  - $+ \mathbf{312\text{ TFLOPs}}$ **FP16/FP32 混合精度 Tensor Core 算力**（红字突出显示，约为常规 FP32 算力的 16 倍）。

### Slide 36 · NVIDIA H100 GPU（2022）

![Slide 36：NVIDIA H100 GPU（2022）](/assets/slides/lec10/slide-36.jpg)

右侧展示 H100 SXM 模组实物图，左侧列出 Hopper 架构 H100 的六大核心规格特性：

- **第四代 Tensor Core**（Fourth-generation Tensor Core）；
- **张量内存加速器单元**（Tensor Memory Accelerator, TMA）；
- **CUDA 线程块簇能力**（CUDA cluster capability）；
- **最高 80 GB HBM3 高带宽显存**（HBM3 with up to 80 GB）；
- **台积电 4 nm 制程工艺**（TSMC 4nm）；
- **800 亿颗晶体管**（80 Billion transistors）。

### Slide 37 · A100 与 H100 的 Tensor Core 吞吐演进

![Slide 37：A100 与 H100 的 Tensor Core 吞吐演进](/assets/slides/lec10/slide-37.jpg)

本页通过三维乘加阵列示意图直观对比 **A100 FP16**（左）与 **H100 FP16**（右）的 Tensor Core 矩阵计算规模：

- 输入矩阵块 $A$（青色）与 $B$（紫色）分别从正交两侧送入中间的三维乘加立方体计算阵列，向下汇总生成绿色输出累加矩阵 $D$；
- 相较于 A100，H100 单颗 SM 内的第四代 Tensor Core 在指令粒度与计算阵列深度上大幅扩张，实现了 **3 倍单周期吞吐率**（图中绿色输出矩阵 $D$ 上方醒目标注 **3X THROUGHPUT**）。

### Slide 38 · H100 的 CUDA、计算与存储层级对应关系

![Slide 38：H100 的 CUDA、计算与存储层级对应关系](/assets/slides/lec10/slide-38.jpg)

- **上方架构层次框图**：整颗 `GPU` 内部包含多个 `GPC`（图形处理簇），每个 GPC 内聚多个 `SM`（每个 SM 内设 4 个分区的 `RF` 寄存器堆与共享的 `Shared Memory`）；同一 GPC 内的 SM 通过新增的 **SM-to-SM Network** 直接互联（支撑 Distributed Shared Memory），所有 GPC 下方共同连接片上 **L2 Cache** 与片外 **HBM3 Memory**。
- **中间三层对照表**：

| CUDA 编程层级（CUDA Hierarchy） | 物理计算层级（Compute Hierarchy） | 物理存储层级（Memory Hierarchy） |
| :--- | :--- | :--- |
| **Grid**（网格） | **GPU** | 80 GB HBM / 50 MB L2 缓存 |
| **Cluster**（线程块簇） | **CPC / GPC**（注：原表写为 CPC，框图标注为 GPC） | 每个 SM 拥有 256 KB 共享内存（簇内 SM 可跨 SM 互访） |
| **Thread Block**（线程块） | **SM** | 256 KB 共享内存 |
| **Threads**（线程） | **SIMD Lanes**（SIMD 通道） | 每线程 1 KB 寄存器堆（RF），每个 SM 分区 64 KB |

- **底部要点**：
  - **线程块簇**（Thread block cluster）是由最多 **16 个线程块**组成的协同集合；
  - 硬件保证簇内的每一个线程块都**调度在彼此独立的 SM 上并同时运行**（Each thread block is guaranteed to execute on a separate SM and to run at the same time），从而允许它们通过 SM 间直连网络直接交换共享内存数据。

### Slide 39 · H100 GPU 流多处理器（SM）微架构详解

![Slide 39：H100 GPU SM 微架构详解](/assets/slides/lec10/slide-39.jpg)

本页完整剖析单个 H100 SM 的内部微架构布局：

- **4 个对称子核**（Sub-cores / SM Partitions）：
  - 每个子核顶部配有一个 **Warp Selector**（线程束选择器）与 **Fetch/Decode**（每周期取指/译码 1 个 warp）；
  - 每个子核的计算执行阵列包含：
    - 黄色双框 = **SIMD FP32 功能单元**（16 个单元共享控制逻辑，每周期执行 $32\times\text{MUL-ADD}$，即每周期完成 1 次 32 宽 SIMD 运算<sup>∗</sup>）；
    - 橙色方块 = **SIMD INT 功能单元**（16 个单元共享控制逻辑，每周期执行 $16\times\text{MUL/ADD}$，即每 2 周期完成 1 次 32 宽 SIMD 运算<sup>∗∗</sup>）；
    - 暗红/棕色方块 = **SIMD FP64 功能单元**（8 个单元共享控制逻辑，每周期执行 $16\times\text{MUL/ADD}$，即每 2 周期完成 1 次 32 宽 SIMD 运算<sup>∗∗</sup>）；
    - 深红竖条 = **Tensor Core 单元**（标注 `16 × 16 × 16 [fp16 fp16 fp32]`）；
    - 绿色小块 = **Load/Store 单元**（每子核 8 个）。
  - 每个子核下方配有一块 **64 KB 寄存器堆**（4 个子核共 **256 KB 寄存器/SM**），在最多 **64 个并发 Warp**（Warp 0–63，每 Warp 32 线程，按模 4 交错分配到四个子核：`Warp 0, 4, ..., 60` 等）之间划分。
- **全 SM 共享底座**：
  - 绿色横条：**Tensor Memory Accelerator**（TMA 硬件单元）；
  - 浅蓝横条：**“Shared” memory / L1 cache 存储**（共 **256 KB**）。
- **脚注**：
  - <sup>∗</sup> 每 1 个时钟周期完成一次 32 宽 SIMD 操作；
  - <sup>∗∗</sup> 每 2 个时钟周期完成一次 32 宽 SIMD 操作。

### Slide 40 · 张量内存加速器（TMA）

![Slide 40：张量内存加速器（TMA）](/assets/slides/lec10/slide-40.jpg)

- **右侧核心功能说明**：
  - 面向高效数据搬运的**专用指令**（Special purpose instructions for efficient data movement）；
  - 将全局内存（Global Memory）中张量的某个多维区域**异步加载/存储**到共享内存（Shared Memory）；
  - 通过**拷贝描述符**（Copy descriptor）描述目标区域形状；
  - **单个线程即可发起**整个张量块的 TMA 拷贝操作（`cuda::memcpy_async`，原片写作 `cuda:memcpy_async`）；
  - 拷贝完成后自动**触发同步屏障信号**（Signal barrier when copy is complete）；
  - 由**专用硬件完成地址生成与数据搬运**（Hardware address generation and data movement），彻底解放计算线程与寄存器。
- **左上示意图：Copy Descriptor**：展示内存中的二维张量（`2D Tensor in Mem`），描述符编码了基址（`base addr`）、张量总宽（`Tensor width`）、张量总高（`Tensor height`）以及待拷贝子块区域（`Region to copy`）的 `block width` 与 `block height`。
- **左下对比图：A100 vs. H100 异步拷贝机制**：
  - **A100（Using `LDGSTS` instr）**：需由所有 CUDA 线程消耗寄存器逐元素计算地址（`Addr gen by threads`），发起全局内存读取并将数据写入 `SMEM`；
  - **H100（Using `TMA` Unit）**：专用红色 `TMA` 硬件模块接管全部多维地址计算（`Addr gen by TMA`），独立从 `Global Memory` 批量搬运数据并携带传输字节计数（`Data + TransCnt`）写入 `SMEM`，无需占用普通线程指令与寄存器。

### Slide 41 · 整颗 H100 芯片全貌

![Slide 41：整颗 H100 芯片全貌](/assets/slides/lec10/slide-41.jpg)

上方展示完整 **GH100 GPU 架构框图**（顶部为 `PCI Express 5.0 Host Interface` 与 `GigaThread Engine with MIG Control`；左右两侧各分布 6 组 `Memory Controller` 与 3 颗 `HBM3` 堆叠接口；芯片上下两半对称排布共 8 个 GPC，中间由两大块浅蓝色 `L2 Cache` 隔开；底部为 `High-Speed Hub` 与 18 条绿色 `NVLink` 通道）：

- **总计 144 个 SM**（完整 GH100 硅片规格）；
- **Tensor Core 算力**（脉动阵列矩阵乘加，systolic array MMA）：**989 TFLOPS（FP16）**；
- **传统 SIMD 算力**：**134 TFLOPS（FP16）**、**67 TFLOPS（FP32）**。

### Slide 42 · GPU 峰值 TFLOPS 随时间的演进

![Slide 42：GPU 峰值 TFLOPS 随时间的演进](/assets/slides/lec10/slide-42.jpg)

本页引用 **SemiAnalysis** 绘制的《NVIDIA 单颗 GPU 稠密算力吞吐演进》（*NVIDIA Single GPU Dense Throughput*，横轴 2015–2025 年，纵轴 0–16,000 TFLOP/s），按精度分为四条折线：

- **FP32**（蓝色底线）：从 P100（2016）到 GB200/GB300（2024–2025）几乎贴近纵轴底部缓慢爬升；
- **FP16 / F16**（橙色）：从 V100、A100 逐步抬升，H100（2022）达到约 1,000 TFLOP/s，GB200 / GB300 达到约 2,500 TFLOP/s；
- **INT8 / FP8**（灰色）：从 A100 起步，H100 约 2,000 TFLOP/s，GB200 / GB300 跃升至约 5,000 TFLOP/s；
- **FP4**（红色陡升线）：在 Blackwell 世代强势登场，**GB200（2024）达到 10,000 TFLOP/s，GB300（2025）进一步飙升至 15,000 TFLOP/s**。
- **核心趋势**：GPU 算力爆发的主要引擎并非传统 FP32 通用单元，而是**不断引入更低精度格式（FP16 $\to$ FP8 $\to$ FP4）的专用矩阵核心**。

### Slide 43 · 几乎所有 TFLOPS 都集中在 Tensor Core 中

![Slide 43：几乎所有 TFLOPS 都集中在 Tensor Core 中](/assets/slides/lec10/slide-43.jpg)

本页折线图对比了历代 NVIDIA 旗舰 GPU 的 **Tensor Core 算力**（蓝线）与 **通用 SIMD 算力**（红线）及 Tensor Core 占全片总算力的百分比：

| GPU 世代 | Tensor Core 占全片总算力比例 |
| :--- | :---: |
| **P100**（无 Tensor Core，此处为半精度/基准对照） | **50%** |
| **V100** | **89%** |
| **A100** | **94%** |
| **H100**（约 2,000 TFLOPs） | **96%** |
| **B200**（约 5,000 TFLOPs） | **98%** |

- **核心结论**：在现代旗舰 GPU（如 B200）中，高达 **98%** 的峰值算力全部位于专用 Tensor Core 中，传统通用算术流水线仅占 2%。

### Slide 44 · NVIDIA 芯片正变得日益专用化

![Slide 44：NVIDIA 芯片正变得日益专用化](/assets/slides/lec10/slide-44.jpg)

- **灵魂发问**：这对程序员意味着什么？（What are implications for programmers?）
- **四代 GPU 专用硬件特性堆叠图**：
  - **V100**：`Tensor Core`；
  - **A100**：`Tensor Core 3rd gen` + `Tensor Core sparsity`（结构化稀疏）+ `Asynchronous Copy`（异步拷贝）+ `L2 Cache Residency`（L2 驻留控制）；
  - **H100**：在 `Tensor Core 4th gen`、`Tensor Core sparsity`、`Asynchronous Copy`、`L2 Cache Residency` 之上，一口气新增 `Transformer Engine`、`Asynchronous Exec`（异步执行）、`Distributed SHMEM`（分布式共享内存）、`DPX Instruction`（动态规划专用指令）、`FP8 Data Format`；
  - **B100**：演进至 `Tensor Core Next gen`、`Tensor Core sparsity`、`Transformer Engine 2nd gen`、`Decompression Engine`（硬件解压引擎）、`FP4 Data Format`，上方更有大片带有巨大问号 `?` 的浅蓝占位槽位——预示未来还将不断堆叠更多领域专用硬件模块，编程模型的复杂度持续飙升。

### Slide 45 · B100 中的第五代 Tensor Core

![Slide 45：B100 中的第五代 Tensor Core](/assets/slides/lec10/slide-45.jpg)

- **架构动因**：在 Blackwell（B100）中，**寄存器堆带宽已成为 Tensor Core 的核心瓶颈**（Register bandwidth limits for tensor cores in B100）。
- **突破性微架构变化**：
  - 张量数据直接存放于 **SMEM**（共享内存）与新增的专用 **TMEM**（张量内存，Tensor Memory）中，彻底绕开通用寄存器堆（RF）；
  - **单线程即可发射 MMA 指令 $\Longrightarrow$ 不再需要整个 Warp 协同发射！**（Single threads execute MMA $\Rightarrow$ No more warps!）
- **左侧数据通路图**（源自 SemiAnalysis）：单个 `thread` 发射 `tcgen05.mma` 指令驱动 `Tensor Cores`；计算阵列直接从 `TMEM` 读取矩阵 `A` 并写回结果矩阵 `D`，同时从 `SMEM` 读取矩阵 `B`，通用 `RF`（粉色阴影）完全被旁路。
- **B100 Tensor Core 四步编程模型**：
  1. **分配 TMEM 与描述符**（Allocate TMEM and descriptors）：调用 `tcgen05.alloc`；
  2. **使用 TMA 异步预取/流式传输分块**（Prefetch/stream tiles with TMA (async)）：调用 `cp.async.bulk.tensor`，并用 `mbarrier` 协调同步；
  3. **发射异步 MMA 矩阵乘加**（Launch async MMAs）：用 `tcgen05.mma` 批量发射，并配合 `tcgen05.commit` 提交；
  4. **定序与提交退役**（Order & retire）：调用 `tcgen05.fence`。
- **右下角绿色戏语**：“**这早已不是你父辈的 CUDA 了！**”（Not your father's CUDA）——揭示现代 GPU 底层编程已从传统 SIMT 线程模型演化为高度异步的专用张量流水线编排。

### Slide 46 · 面向 GPU AI 内核的领域特定语言（DSLs）

![Slide 46：面向 GPU AI 内核的领域特定语言（DSLs）](/assets/slides/lec10/slide-46.jpg)

正因底层硬件日益专用化与异步化，社区涌现出一批专为编写高效 GPU AI 内核设计的现代 DSL（本页展示四个代表性项目与代码片段）：

- **ThunderKittens**（左上，Stanford University：Benjamin F. Spector, Simran Arora, Aaryan Singhal, Daniel Y. Fu, Christopher Ré）：论文标题 *ThunderKittens: Simple, Fast, and Adorable AI Kernels*，以分块（tile）为一等公民封装底层 Tensor Core 与异步搬运原语；
- **Cute-DSL（Python 中的 CUTLASS）**（右上）：通过 `@cute.jit` 装饰器在 Python 中编写高性能块级归约与分块内核（示例代码展示 `block_reduce`，调用 `cute.arch.lane_idx()`、`cute.arch.warp_idx()`、`cute.arch.barrier()` 与 `warp_reduce`）；
- **Mojo**（左下）：支持编译期元编程（`@parameter` 循环展开与硬件目标分派 `if is_nvidia_gpu()` / `elif is_amd_gpu()`），精准控制矩阵片段行列映射；
- **Mosaic GPU**（右下，JAX / Pallas GPU 生态）：通过多缓冲环形队列（`buffers = 3`）显式编排 `plgpu.copy_gmem_to_smem` 异步预取、`plgpu.barrier_wait` 屏障等待与 `plgpu.wgmma` 异步矩阵乘加，并在 `jax.lax.fori_loop` 中实现流水重叠。

### Slide 47 · 现代 GPU 距离“理想 AI 加速器”有多近？

![Slide 47：现代 GPU 距离理想 AI 加速器有多近](/assets/slides/lec10/slide-47.jpg)

用第四节建立的五大理想特征对现代 NVIDIA GPU 逐项打分：

| 理想特性（Feature） | 原因（Why?） | NVIDIA GPU 支持度 |
| :--- | :--- | :---: |
| **分块张量**（Tiled tensors，如 $16\times 16$、$32\times 32$） | 最大化 GEMM TFLOPS；低指令开销 | ✅ |
| **异步计算**（Asynchronous compute） | 重叠计算与内存访问 | ✅（`mma_async`） |
| **异步内存访问**（Asynchronous memory access） | 重叠计算与内存访问 | ✅（`TMA + TMEM`） |
| **异步片间通信**（Asynchronous chip-to-chip communication） | 重叠计算、内存访问与通信 | （空白——原生硬件与编程抽象仍欠缺） |
| **计算单元间直接通信**（Compute unit to compute unit comm.） | 算子融合与流水化、流式数据流 | ❓（`TB Cluster` 仅提供有限支持） |

- **关键结论**：NVIDIA GPU 通过 Tensor Core、异步 MMA 与 TMA+TMEM 已完美兑现前三项能力，但在**片间异步通信**与**跨计算单元的细粒度流式数据流融合**上，仍存在明显短板或局限。

---

## 六、专用 AI 芯片与 Google TPU 脉动阵列架构（Slides 48–66）

### Slide 48 · AI 正在重新定义计算，所有人都在为此造芯

![Slide 48：AI 正在重新定义计算](/assets/slides/lec10/slide-48.jpg)

- **全球造芯浪潮**（配图在世界地图背景上列出各大科技巨头与独角兽的标识）：**NVIDIA**、**AMD**、**Google**、**Apple**、**Amazon**、**Tesla（Dojo）**、**Cerebras**、**Groq**、**Tenstorrent**、**SambaNova**。
- **底部总结**：
  - 所有人都在为 AI 打造定制硅片！（And everyone is building silicon for it!）
  - AI 是驱动新一代计算机体系结构、编译器与系统设计的核心原动力（AI is the driving force behind new architectures, compilers, and system design）。

### Slide 49 · 面向 AI 推理与训练的各类硬件加速器巡礼

![Slide 49：面向 AI 推理与训练的各类硬件加速器巡礼](/assets/slides/lec10/slide-49.jpg)

本页集中展示了七款极具代表性的 AI 推理/训练硬件实物：

- **Google TPU v3**（液冷双芯加速板卡）；
- **AWS Trainium 2**（亚马逊云定制双芯训练芯片）；
- **Apple Neural Engine**（集成于苹果 A11 等 SoC 中的神经网络引擎）；
- **Intel Deep Learning Inference Accelerator**（DLIA，英特尔深度学习推理加速卡）；
- **SambaNova Cardinal SN10**（可重构数据流芯片）；
- **Cerebras Wafer Scale Engine**（晶圆级巨型芯片）；
- **Ampere GPU with Tensor Cores**（搭载张量核心的 NVIDIA A100 SXM 模组）。

### Slide 50 · Google TPU（v1）微架构框图

![Slide 50：Google TPU（v1）微架构框图](/assets/slides/lec10/slide-50.jpg)

本页展示了第一代 Google TPU 完整的片上数据通路与带宽规格（Figure credit: Jouppi et al. 2017）。图例颜色区分为：绿色 = **片外 I/O**（Off-Chip I/O）、浅蓝色 = **数据缓冲**（Data Buffer）、淡黄色 = **计算单元**（Computation）、红色 = **控制逻辑**（Control）：

- **主机互联通路**：通过 **PCIe Gen3 ×16 接口**（双向 **14 GiB/s**）连接 **Host Interface**；主控指令流从 Host Interface 进入指令队列（`Instr`）驱动全芯片的红色控制模块（`Control`）；激活数据以 **10 GiB/s** 在 Host Interface 与片上 **Unified Buffer**（本地激活存储）之间传输；权重初始化经 Host Interface 以 **14 GiB/s** 写入外部 DDR3。
- **权重供给通路**：片外 **DDR3 DRAM Chips** 以 **30 GiB/s** 通过 **DDR3-2133 Interfaces** 送入 **Weight FIFO（Weight Fetcher）**，再以 **30 GiB/s** 灌入核心矩阵乘法单元。
- **核心计算流水线**：
  - **Unified Buffer**（本地激活缓存）经 **Systolic Data Setup**（脉动数据编排单元）以高达 **167 GiB/s** 的极高片上带宽送入 **Matrix Multiply Unit**（矩阵乘法单元，**每周期执行 64K 次乘加操作**）；
  - 矩阵乘结果向下流入 **Accumulators**（累加器） $\to$ **Activation**（激活函数单元） $\to$ **Normalize / Pool**（归一化与池化单元），最后再以 **167 GiB/s** 回写至 **Unified Buffer**，构成闭合的高带宽片上循环。

### Slide 51 · TPU v1 芯片面积占比与精简指令集

![Slide 51：TPU v1 芯片面积占比与精简指令集](/assets/slides/lec10/slide-51.jpg)

本页展示了 TPU v1 的真实芯片平面面积占比（Figure credit: Jouppi et al. 2017）：

- **各模块硅片面积比例**：
  - **本地统一激活缓冲**（Local Unified Buffer for Activations，`96K × 256 × 8b = 24 MiB`）：**29%**；
  - **矩阵乘法单元**（Matrix Multiply Unit，`256 × 256 × 8b = 64K MAC`）：**24%**；
  - **累加器**（Accumulators，`4K × 256 × 32b = 4 MiB`）：**6%**；
  - **激活流水线**（Activation Pipeline）：**6%**；
  - **片外 DDR3 内存端口**（DRAM port ddr3，左右各 3%）：共 **6%**；
  - **PCIe 接口**：**3%**；
  - **主机接口**（Host Interf.）：**2%**；
  - **控制逻辑**（Control，红色区域）：仅占 **2%**！
  - **杂项 I/O**（Misc. I/O）：**1%**。
- **核心设计亮点**（右上角标注）：
  - **算术计算单元合计占据约 30% 的芯片面积**（红色箭头指向 24% 的 MXU 与 6% 的 Activation Pipeline）；
  - **控制逻辑的面积占比极低**（仅 2%，与通用 CPU/GPU 形成鲜明反差）。
- **五条核心粗粒度 CISC 指令**（Key instructions）：
  - `read host memory`（读主机内存）
  - `write host memory`（写主机内存）
  - `read weights`（读权重）
  - `matrix_multiply / convolve`（执行矩阵乘或卷积）
  - `activate`（执行非线性激活）

### Slide 52 · 脉动阵列（一）：初始结构与权重驻留

![Slide 52：脉动阵列（一）：初始结构与权重驻留](/assets/slides/lec10/slide-52.jpg)

本页开始以 $4\times 4$ 矩阵-向量乘法 $y = Wx$ 为例，逐步动画演示 **权重驻留型脉动阵列**（Weight-Stationary Systolic Array）的内部执行过程：

- **阵列结构**：由 $4\times 4$ 共 16 个处理单元（PE）组成网格。顶部为 **Weights FIFO**，在计算开始前已将权重矩阵 $W$ 的 16 个元素预先加载并驻留在各 PE 内部：第 0 列从上至下存放 $w_{00}, w_{01}, w_{02}, w_{03}$（对应输出 $y_0$ 的权重），第 1 列存放 $w_{10}\text{–}w_{13}$（对应 $y_1$），第 2 列存放 $w_{20}\text{–}w_{23}$（对应 $y_2$），第 3 列存放 $w_{30}\text{–}w_{33}$（对应 $y_3$）；
- **局部互连**：每个 PE 仅与右侧邻居（水平传递输入激活值 $x$）及下方邻居（垂直向下传递部分和）相连；
- **底部累加器**：4 个 32 位 **Accumulators (32-bit)**，各自带有自反馈加法器（`+`），用于收集并跨分块累加每一列输出的点积结果。

### Slide 53 · 脉动阵列（二）：周期 0，$x_0$ 进入左上角 PE

![Slide 53：脉动阵列（二）：周期 0，x0 进入左上角 PE](/assets/slides/lec10/slide-53.jpg)

- **执行状态**（$y = Wx$ 第 1 拍）：输入向量的第一个分量 $x_0$ 从阵列第 0 行最左侧送入左上角 `PE(w00)`，其余输入行此时为空（输入向量按行依次错拍延迟进入，形成对角波前）。

### Slide 54 · 脉动阵列（三）：周期 1，$x_0$ 右传与 $x_1$ 错拍进入

![Slide 54：脉动阵列（三）：周期 1，x0 右传与 x1 错拍进入](/assets/slides/lec10/slide-54.jpg)

- **执行状态**（$y = Wx$ 第 2 拍）：
  - `PE(w00)` 完成乘法后，一方面将激活值 $x_0$ **向右传递**给同行的 `PE(w10)`，另一方面将乘积部分和 $x_0 \cdot w_{00}$ **向下传递**给第 1 行的 `PE(w01)`；
  - 与此同时，输入向量的第二个分量 $x_1$ 从第 1 行最左侧进入 `PE(w01)`，恰好与上方落下的 $x_0 \cdot w_{00}$ 同步汇合。

### Slide 55 · 脉动阵列（四）：周期 2，对角波前向右下扩展

![Slide 55：脉动阵列（四）：周期 2，对角波前向右下扩展](/assets/slides/lec10/slide-55.jpg)

- **执行状态**（$y = Wx$ 第 3 拍）：
  - 第 0 行：$x_0$ 从 `PE(w10)` 继续右传至 `PE(w20)`，同时向下输出部分和 $x_0 \cdot w_{10}$ 给 `PE(w11)`；
  - 第 1 行：`PE(w01)` 计算完成，将 $x_1$ 右传至 `PE(w11)`，并将两项累加后的部分和 $x_0 \cdot w_{00} + x_1 \cdot w_{01}$ 向下传给 `PE(w02)`；
  - 第 2 行：输入分量 $x_2$ 从最左侧错拍进入 `PE(w02)`，准备与上方落下的部分和汇合。

### Slide 56 · 脉动阵列（五）：周期 3，全部四行激活就绪

![Slide 56：脉动阵列（五）：周期 3，全部四行激活就绪](/assets/slides/lec10/slide-56.jpg)

- **执行状态**（$y = Wx$ 第 4 拍）：
  - 第 0 行：$x_0$ 从 `PE(w20)` 右传至最右列的 `PE(w30)`，并向下输出 $x_0 \cdot w_{20}$；
  - 第 1 行：$x_1$ 从 `PE(w11)` 右传至 `PE(w21)`，并向下输出 $x_0 \cdot w_{10} + x_1 \cdot w_{11}$；
  - 第 2 行：$x_2$ 从 `PE(w02)` 右传至 `PE(w12)`，并向下输出三项部分和 $x_0 \cdot w_{00} + x_1 \cdot w_{01} + x_2 \cdot w_{02} +$；
  - 第 3 行：最后一个分量 $x_3$ 从最左侧进入 `PE(w03)`。

### Slide 57 · 脉动阵列（六）：周期 4，首个完整点积抵达累加器

![Slide 57：脉动阵列（六）：周期 4，首个完整点积抵达累加器](/assets/slides/lec10/slide-57.jpg)

- **执行状态**（$y = Wx$ 第 5 拍）：
  - 第 0 列最底端 `PE(w03)` 完成乘加，将完整的第 0 个输出元素 $y_0 = x_0 \cdot w_{00} + x_1 \cdot w_{01} + x_2 \cdot w_{02} + x_3 \cdot w_{03}$ 向下送入最左侧的 32 位累加器；
  - 同一拍中，对角波前继续向右下推进：`PE(w30)` 向下输出 $x_0 \cdot w_{30}$；`PE(w21)` 将 $x_1$ 右传至 `PE(w31)` 并向下输出 $x_0 \cdot w_{20} + x_1 \cdot w_{21}$；`PE(w12)` 将 $x_2$ 右传至 `PE(w22)` 并向下输出 $x_0 \cdot w_{10} + x_1 \cdot w_{11} + x_2 \cdot w_{12} +$；`PE(w03)` 将 $x_3$ 右传至 `PE(w13)`。
  - **利用率启示**：执行单次矩阵-向量乘 $y = Wx$ 时，同一时刻每条对角线上最多只有 4 个 PE 处于活跃状态，阵列大部分时间处于空闲；要填满全部 16 个 PE，必须连续流式送入多列输入向量——即升级为**矩阵-矩阵乘法**。

### Slide 58 · 脉动阵列（七）：矩阵-矩阵乘法 $Y = WX$ 满载流水

![Slide 58：脉动阵列（七）：矩阵-矩阵乘法 Y = WX 满载流水](/assets/slides/lec10/slide-58.jpg)

当将输入从单个向量 $x$ 扩展为连续多列组成的矩阵 $X$（计算 $Y = WX$，其中第 $j$ 列记为 $x_{j0}, x_{j1}, x_{j2}, x_{j3}$）时，阵列可连续不断地背靠背送入多个错拍对角波前，实现 **100% 满载流水执行**：

- **全阵列同步计算**：
  - 左侧输入端口当前时刻同时灌入下一批次的元素：$x_{31}$（第 1 行）、$x_{22}$（第 2 行）、$x_{13}$（第 3 行）；
  - 阵列内部同时推进着 4 个独立输出列的波前：第 0 行自左向右分别传递 $x_{30}, x_{20}, x_{10}$，分别产生部分和 $x_{30}\cdot w_{00}$、$x_{20}\cdot w_{10}$、$x_{10}\cdot w_{20}$ 及最右列 $x_{00}\cdot w_{30}$；
  - 中间各行同步向下累加各输出列的部分和（注：原讲义第 1 列中间两处标签 `w20/w21/w22` 为笔误，逻辑上对应第 1 列权重 `w10/w11/w12`），最左下角 `PE(w03)` 正将完整结果 $y_{00} = x_{00}\cdot w_{00} + x_{01}\cdot w_{01} + x_{02}\cdot w_{02} + x_{03}\cdot w_{03}$ 送入累加器。
- **左下角重要提示**（Notice）：由于输出矩阵 $Y$ 包含多个输出列，硬件**需要多组 $4\times 32\text{-bit}$ 累加器来暂存多个输出列**（need multiple 4×32bit accumulators to hold output columns）。这正是 Slide 51 中 TPU v1 配备多达 4K 行 32 位累加器（共 4 MiB）的原因。

### Slide 59 · SIMD 与脉动阵列的系统对比

![Slide 59：SIMD 与脉动阵列的系统对比](/assets/slides/lec10/slide-59.jpg)

| 架构特征（Feature） | SIMD | 脉动阵列（Systolic Array） |
| :--- | :--- | :--- |
| **数据流模式**（Dataflow） | 控制驱动——依赖指令流（Control-driven, instructions） | 数据驱动——波前推进（Data-driven, wavefront） |
| **局部性 / 数据复用**（Locality / data reuse） | 有限（Limited） | 同时具备时间与空间局部性（Temporal and spatial） |
| **通信方式**（Communication） | 全局通信——经由寄存器堆/内存（Global, register/memory） | 局部通信——仅限相邻 PE（Local, neighbor PEs） |
| **控制机制**（Control） | 集中式控制（Centralized） | 分布式控制（Distributed） |
| **效率**（$\text{perf}/\text{mm}^2$, $\text{perf}/\text{Watt}$） | 中等（Medium） | **极高**（Very high） |

### Slide 60 · 构造更大规模矩阵乘（分块第 1 步）

![Slide 60：构造更大规模矩阵乘（分块第 1 步）](/assets/slides/lec10/slide-60.jpg)

当矩阵尺寸超过 $4\times 4$ 脉动阵列硬件规模时，如何通过分块调度与累加器完成大矩阵乘法？讲义以 $C = A \times B$ 为例（其中 $A$ 为 $8\times 8$，$B$ 为 $8\times 4096$，$C$ 为 $8\times 4096$，假设片上拥有 **4096 组累加器**）：

- **第 1 步**（红块高亮）：
  - 将 $A$ 的左上 $4\times 4$ 子块（$A_{00}$）作为驻留权重加载入 $4\times 4$ 脉动阵列；
  - 将 $B$ 的上半部分 $4\times 4096$ 条带（$B_0$）连续流式送入阵列；
  - 计算乘积 $A_{00} B_0$，将得到的 $4\times 4096$ 部分结果写入片上累加器（对应 $C$ 的上半部分 $C_0$）。

### Slide 61 · 构造更大规模矩阵乘（分块第 2 步）

![Slide 61：构造更大规模矩阵乘（分块第 2 步）](/assets/slides/lec10/slide-61.jpg)

- **第 2 步**（红块高亮）：
  - 将 $A$ 的右上 $4\times 4$ 子块（$A_{01}$）换入脉动阵列作为新的驻留权重；
  - 将 $B$ 的下半部分 $4\times 4096$ 条带（$B_1$）连续流式送入阵列；
  - 脉动阵列输出 $A_{01} B_1$，**直接原地累加**（`+=`）到同一组 4096 个累加器中，至此得出完整的输出上半部分 $C_0 = A_{00}B_0 + A_{01}B_1$，并可写回统一缓存。

### Slide 62 · 构造更大规模矩阵乘（分块第 3 步）

![Slide 62：构造更大规模矩阵乘（分块第 3 步）](/assets/slides/lec10/slide-62.jpg)

- **第 3 步**（红块高亮）：
  - 清空/复用累加器以计算输出矩阵 $C$ 的下半部分（$C_1$）；
  - 将 $A$ 的左下 $4\times 4$ 子块（$A_{10}$）加载入脉动阵列，流式输入 $B$ 的上半部分 $4\times 4096$ 条带（$B_0$）；
  - 计算乘积 $A_{10} B_0$ 并写入累加器，形成 $C_1$ 的第一段部分和。

### Slide 63 · 构造更大规模矩阵乘（分块第 4 步）

![Slide 63：构造更大规模矩阵乘（分块第 4 步）](/assets/slides/lec10/slide-63.jpg)

- **第 4 步**（红块高亮）：
  - 将 $A$ 的右下 $4\times 4$ 子块（$A_{11}$）加载入脉动阵列，流式输入 $B$ 的下半部分 $4\times 4096$ 条带（$B_1$）；
  - 将乘积 $A_{11} B_1$ **原地累加**到累加器中，完成输出矩阵下半部分 $C_1 = A_{10}B_0 + A_{11}B_1$ 的计算。
- **架构要点**：在 $B$ 的 4096 列连续流过阵列期间，每次仅需加载一次 $4\times 4$ 权重块，即可被复用 4096 次，极大摊薄了权重加载带宽开销（且大尺寸片上累加器省去了部分和的片外读写）。

### Slide 64 · TPU v1 性能功耗比（Performance/Watt）实测对比

![Slide 64：TPU v1 性能功耗比实测对比](/assets/slides/lec10/slide-64.jpg)

本页引用 Jouppi 等人（ISCA 2017）的实测数据，对比第一代 **TPU** 与同期服务器 CPU（Intel Haswell）及 GPU（NVIDIA K80）的能效倍数；其中 **TPU'** 为论文推演的改进版 TPU（保持相同微架构，仅将 DDR3 替换为与 K80 同等级的高带宽 GDDR5 显存）：

- **指标释义**：
  - **GM**：跨全部生产应用的几何平均（geometric mean over all apps）；
  - **WM**：按实际数据中心负载权重计算的加权平均（weighted mean over all apps）；
  - **total**：包含整台宿主服务器与 CPU 在内的系统总功耗（cost of host machine + CPU）；
  - **incremental**：仅计算加速卡自身引入的增量功耗（only cost of TPU）。
- **柱状图实测倍率**（Performance/Watt Relative to CPU or GPU）：

| 统计口径 | GPU / CPU | TPU / CPU | TPU / GPU | TPU' / CPU | TPU' / GPU |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Total Perf./Watt GM** | `1.2×` | `17×` | `14×` | `31×` | `25×` |
| **Total Perf./Watt WM** | `2.1×` | `34×` | `16×` | `86×` | `41×` |
| **Incremental Perf./Watt GM** | `1.7×` | `41×` | `25×` | `69×` | `42×` |
| **Incremental Perf./Watt WM** | `2.9×` | `83×` | `29×` | `196×` | `68×` |

- **核心结论**：按真实负载加权增量能效计算，TPU v1 达到同期 CPU 的 **83 倍**、GPU 的 **29 倍**；若消除 DDR3 内存带宽瓶颈（TPU'），更可飙升至 CPU 的 **196 倍**与 GPU 的 **68 倍**。

### Slide 65 · Google TPU 全代际演进（v1 至 v7p “Ironwood”）

![Slide 65：Google TPU 全代际演进](/assets/slides/lec10/slide-65.jpg)

本页引用 *The Next Platform* 汇总的 **Google TPU 计算引擎完整代际规格表**（横跨 2015 年 Q2 的 TPU v1 至 2025 年 Q4 的 TPU v7p “Ironwood”）：

| 规格指标 | TPU v1 | TPU v2 | TPU v3 | TPU v4i | TPU v4 | TPU v5p | TPU v5e | TPU v6e (“Trillium”) | TPU v7p (“Ironwood”) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **首次部署** | Q2 2015 | Q3 2017 | Q4 2018 | Q1 2020 | Q4 2021 | Q4 2023 | Q3 2023 | Q4 2024 | Q4 2025 |
| **支持 ML 推理** | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| **支持 ML 训练** | No | Yes | Yes | No | Yes | Yes | Yes | Yes | Yes |
| **制程工艺** | 28 nm | 16 nm | 16 nm | 7 nm | 7 nm | 5 nm | 5 nm | 4 nm | 3 nm |
| **晶体管数量** | 3.0 B | 9.0 B | 10.0 B | 16.0 B | 31.2 B | 54.9 B | 27.4 B | 86.7 B | 274.4 B |
| **芯片面积** | $330\ \text{mm}^2$ | $625\ \text{mm}^2$ | $700\ \text{mm}^2$ | $400\ \text{mm}^2$ | $780\ \text{mm}^2$ | $700\ \text{mm}^2$ | $350\ \text{mm}^2$ | $790\ \text{mm}^2$ | $2\times 445\ \text{mm}^2$ |
| **时钟频率** | 700 MHz | 700 MHz | 940 MHz | 1,050 MHz | 1,050 MHz | 2,040 MHz | 1,750 MHz | 2,060 MHz | 1,633 MHz |
| **TensorCore / 芯** | 1 | 2 | 2 | 1 | 2 | 2 | 1 | 1 | 2 |
| **SparseCore / 芯** | — | — | — | — | — | 4 | — | 2 | 4 |
| **MXU 矩阵规模/核** | $1\times 256^2$ | $1\times 128^2$ | $2\times 128^2$ | $4\times 128^2$ | $4\times 128^2$ | $4\times 128^2$ | $4\times 128^2$ | $4\times 256^2$ | $4\times 256^2$ |
| **数据流 SparseCore** | — | — | — | — | 4 | 4 | 2 | 4 | 4 |
| **片上缓存容量** | 28 MB | 32 MB | 32 MB | 144 MB | 32 MB | 48 MB | 112 MB | `???` | `???` |
| **片外 HBM 容量** | 8 GB | 16 GB | 32 GB | 8 GB | 32 GB | 95 GB | 16 GB | 32 GB | 192 GB |
| **HBM 内存带宽** | 300 Gb/sec | 700 GB/sec | 900 GB/sec | 300 GB/sec | 1,228 GB/sec | 2,765 GB/sec | 819 GB/sec | 1,640 GB/sec | 7,372 GB/sec |
| **数值精度** | INT8 | BF16 | BF16 | BF16, INT8 | BF16, INT8 | BF16, INT8 | BF16, INT8 | BF16, INT8 | BF16, INT8, FP8 |
| **INT8 峰值（TOPS）** | 92 | — | — | 138 | 275 | 918 | 393 | 1,836 | 4,614 |
| **BF16 峰值（TFLOPS）** | — | 46 | 123 | 69 | 137.5 | 459 | 196.5 | 918 | 2,307 |
| **FP8 峰值（TFLOPS）** | — | — | — | — | — | — | — | — | 4,614 |
| **ICI 链路 × 速率（Gb/s）** | — | $4\times 496$ | $4\times 656$ | $2\times 400$ | $6\times 448$ | $6\times 800$ | $4\times 400$ | $4\times 896$ | $4\times 1,344$ |
| **ICI 总带宽** | — | 1,984 Gb/s | 2,624 Gb/s | 800 Gb/s | 2,668 Gb/s | 4,800 Gb/s | 1,600 Gb/s | 3,584 Gb/s | 5,378 Gb/s |
| **互联拓扑** | — | 2D Torus | 2D Torus | — | 3D Torus | 3D Torus | 2D Torus | 2D Torus | 3D Torus |
| **芯片空闲功耗（W）** | 28 | 53 | 84 | 55 | 170 | `???` | `???` | `???` | `???` |
| **最高实测功耗（W）** | `???` | `???` | 262 | `???` | 192 | `???` | `???` | `???` | `???` |
| **芯片 TDP 功耗（W）** | 75 | 280 | 450 | 175 | 300 | 537 | 225 | 383 | 959 |
| **每 CPU 主机芯片数** | 4 | 4 | 4 | 8 | 4 | 8 | 8 | 8 | 8 |
| **单 Pod 最大芯片数** | — | 256 | 1,024 | — | 4,096 | 8,960 | 256 | 256 | 9,216 |
| **单 Pod 峰值算力（PetaOps / PetaFlops）** | — | 12 | 126 | — | 1,126 | 8,225 | 101 | 470 | 42,523 |
| **单 Pod All-Reduce 带宽** | — | 120 TB/s | 340 TB/s | — | 1,100 TB/s | 4,325 TB/s | 51.2 TB/s | 102.4 TB/s | 4,981 TB/s |
| **单 Pod 对分带宽** | — | 2 TB/s | 6.4 TB/s | — | 24 TB/s | 94.5 TB/s | 1.6 TB/s | 3.2 TB/s | 108.9 TB/s |

- **演进趋势一览**：十年间（2015 $\to$ 2025），TPU 从 28 nm / 30 亿晶体管 / 75 W 的单卡推理加速器，演进为 3 nm 双芯封装 / 2,744 亿晶体管 / 959 W / 192 GB HBM / 7.37 TB/s 带宽的超级芯片，单 Pod 规模达 9,216 颗芯片、峰值算力突破 **42.5 ExaFLOPS（FP8/INT8）**，片间 3D Torus 互联支撑近 5 PB/s 的全归约带宽。

### Slide 66 · 硬件彩票（Hardware Lottery）

![Slide 66：硬件彩票（Hardware Lottery）](/assets/slides/lec10/slide-66.jpg)

- **核心定义**（Sara Hooker，左侧展示其发表于 *Communications of the ACM* 的封面文章 *THE HARDWARE LOTTERY*）：
  > “当某项研究构想之所以胜出，是因为它恰好契合当前可用的软件与硬件，而非因为该构想在普适意义上优于其他替代研究方向时，便发生了**硬件彩票**（Hardware Lottery）。”
- **右侧四步正反馈闭环图**：
  1. **TPU / 稠密矩阵乘（Dense MM）**：算术强度随矩阵维数线性增长（$\text{OI} \propto n$）；
  2. $\longrightarrow$ **设计 Transformer 模型**（Design Transformer models，将核心计算表达为大规模稠密矩阵乘）；
  3. $\longrightarrow$ **Transformer 模型称霸 AI**（Transformer models dominate）；
  4. $\longrightarrow$ **进一步针对矩阵乘特化硬件**（Specialize HW even more for MM） $\longrightarrow$ 回到第 1 步，持续锁定并放大软硬件协同演化的路径依赖。

---

## 七、可重构数据流架构（Plasticine）与全讲总结（Slides 67–71）

### Slide 67 · 回顾：AI 模型本质上是数据流图

![Slide 67：回顾：AI 模型本质上是数据流图](/assets/slides/lec10/slide-67.jpg)

- **章节过渡回顾**：再次呼应 Slide 25——多模态 AI 任务（语言翻译、视觉监控、机器人控制）在底层统一抽象为张量算子数据流图（`Sample` + `Weights` $\to$ `GEMM 1` $\to$ `Pool` $\to$ `GEMM 2` $\to$ `SoftMax` $\to$ `Sum`，含 `Pool` 到 `Sum` 的残差跳跃边）。既然 AI 模型本质上就是数据流图，为何不直接构建原生的**数据流硬件架构**？

### Slide 68 · 从 AI 模型到可重构数据流架构（Plasticine）

![Slide 68：从 AI 模型到可重构数据流架构（Plasticine）](/assets/slides/lec10/slide-68.jpg)

本页展示了从高层 AI 框架直接映射到空间数据流硬件的三段式编译链（AI Models $\Rightarrow$ Dataflow Architecture）：

1. **左：AI 模型**（以 `PyTorch` 为代表）：先表示为张量计算数据流图；
2. **中：并行模式数据流图**（Dataflow graph: GEMM + Parallel Patterns）：将所有神经网络算子统一分解为四种基本并行计算原语——`map`（逐元素映射）、`filter`（条件筛选）、`reduce`（归约）以及 `GEMM`（分块矩阵乘）；
3. **右：Plasticine 可重构数据流架构**（Reconfigurable Dataflow Architecture，Prabhakar, Zhang, et al., ISCA 2017，亦为 SambaNova 架构的学术源头）：
   - 芯片由三类基本模块呈棋盘状交替排布构成空间网格：
     - **PCU**（Pattern Compute Unit，模式计算单元，橙色）：直接以流水化硬件数据通路执行 `map` / `reduce` / `GEMM` 等并行模式；
     - **PMU**（Pattern Memory Unit，模式存储单元，深蓝色）：高度多体化、支持多缓冲的片上 SRAM 存储单元，为相邻 PCU 提供高带宽本地数据供给与生产者-消费者缓冲；
     - **S**（Switch，片上交换开关，浅灰色）：可静态/动态配置的互连路由网络，将 PCU 与 PMU 连成任意流式数据通路。

### Slide 69 · 可重构数据流架构 vs. 理想 AI 加速器

![Slide 69：可重构数据流架构 vs. 理想 AI 加速器](/assets/slides/lec10/slide-69.jpg)

- **左侧空间并发机制图**：在由地址生成单元（`AG`, Address Generation Unit）、片上开关（`S`）、模式存储单元（`PMU`）与模式计算单元（`PCU`）构成的空间阵列中，**通信**（Communication）、**计算**（Compute）与**访存**（Memory）各自形成三个相互独立、全异步自驱动的循环流（图中以三组蓝色环形箭头分别标注在互连边界、PCU 与 PMU 上）。
- **右侧理想加速器对照表**：可重构数据流架构在体系结构层面原生地契合第四节提出的全部五项理想 AI 加速器特征：
  - **分块张量**（如 $16\times 16$、$32\times 32$） $\to$ 最大化 GEMM TFLOPS、极低指令开销；
  - **异步计算** $\to$ 重叠计算与内存访问；
  - **异步内存访问** $\to$ 重叠计算与内存访问；
  - **异步片间通信** $\to$ 重叠计算、内存访问与片间通信；
  - **计算单元到计算单元的直接通信** $\to$ 算子融合、流水化与流式数据流。
- **底部两大本质优势**：
  - **无指令 $\Longrightarrow$ 零取指与译码开销**（No instructions $\Rightarrow$ No instruction fetch/decode overhead）；
  - **极致异步性**：彻底告别顺序指令执行模型（Extreme asynchrony: no sequential instruction execution）。

### Slide 70 · 数据流算子融合案例：FlashAttention MetaPipeline

![Slide 70：数据流算子融合案例：FlashAttention MetaPipeline](/assets/slides/lec10/slide-70.jpg)

本页以现代大模型最核心的 **FlashAttention** 算子为例，演示可重构数据流架构如何实现跨多算子的**数据流内核融合**（Dataflow Kernel Fusion）：

- **上方计算链与分块划分**（输入 $Q, K, V \in \mathbb{R}^{N\times d}$，中间 $N\times N$ 注意力矩阵划分为 `Tile 0` 至 `Tile 15` 共 $4\times 4$ 分块）：

$$A = QK^T\ (N\times N) \longrightarrow A = \text{mask}(A)\ (N\times N) \longrightarrow A = \text{sm}(A)\ (N\times N) \longrightarrow A = \text{do}(A)\ (N\times N) \longrightarrow O = AV\ (N\times d)$$

- **左下：空间数据流映射**（Dataflow execution）：
  - 芯片上的 `PCU` 与 `PMU` 阵列表面被划分为相邻的功能区域块，分别常驻执行 $QK^T$（橙框，本地 PMU 存放 $Q$ 与 $K^T$）、`Mask`（蓝框）、`Softmax`（绿框）、`Dropout`（紫框）以及 $\times V$（红框，本地 PMU 存放 $V$）；
  - 不同分块（`Tile 0`–`Tile 4`）沿片上红色连线在相邻功能区域间直接接力穿梭，庞大中间注意力矩阵 $A$ 全程驻留在片上 `PMU` 中，彻底避免写回片外 HBM。
- **右下：元流水线执行时序**（MetaPipeline）：
  - 各个分块（`Tile 0` 到 `Tile 4`）沿五级宏流水阶段错拍并发推进，任意两个计算阶段之间由 `PMU` 充当乒乓缓冲；
  - 如黄色竖向高亮窗口所示，在同一稳态时刻：`Tile 0` 正执行末尾的 `× V`，`Tile 1` 正执行 `Dropout`，`Tile 2` 正执行 `Softmax`，`Tile 3` 正执行 `Mask`，而 `Tile 4` 正执行 `QK^T`——全链条五个融合算子在同一硅片上同时满载运转。

### Slide 71 · 全讲总结：面向 AI 模型处理的专用硬件

![Slide 71：全讲总结：面向 AI 模型处理的专用硬件](/assets/slides/lec10/slide-71.jpg)

面向高效执行关键深度神经网络（DNN）计算的专用硬件（Specialized hardware for executing key DNN computations efficiently）归结为三大核心架构支柱：

1. **海量的算术运算单元**（Feature many arithmetic units）：将绝大部分芯片面积与能量预算集中投入有效矩阵/张量计算，而非指令供给与复杂控制逻辑；
2. **定制化或可配置的数据通路**（Customized/configurable datapaths）：在多种粒度上直接将中间数据值在处理单元之间传递——通过在芯片上**空间排布计算**（schedule computation by laying it out spatially on the chip）来调度执行；
3. **大容量的片上存储**（Large amounts of on-chip storage）：为中间结果提供极高带宽、极低能耗的快速本地访问（for fast access to intermediates），最大程度消除高昂的片外访存瓶颈。
