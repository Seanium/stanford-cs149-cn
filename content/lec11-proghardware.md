本讲系统探讨**面向 AI 的专用硬件编程**（Programming Specialized Hardware for AI，对应 Stanford CS149 Fall 2025 Lecture 11，共 60 页讲义）。承接上一讲（[第 10 讲：硬件专用化](../lec10-accelerators/)）关于能耗约束与硬件专用化第一性原理的讨论，本讲聚焦一个更具工程挑战性的问题：**当 AI 硬件日益专用化后，我们应当如何对其进行高效编程？** 讲义首先回顾能效与可编程性的根本权衡以及同步与异步执行模型的本质差异，随后依次深度剖析三条工业界代表性硬件与编程路线：**Google TPU** 的脉动阵列架构与分块矩阵乘法、**NVIDIA H100 / B100** 的异步张量计算与访存机制及 **ThunderKittens** 嵌入式 Tile DSL、以及 **SambaNova SN40L** 的可重构数据流架构（RDU）与**元流水线**（Metapipelining）编译映射，最终以 **Llama 3.1 8B** 的端到端算子融合与计算-访存-通信三重重叠收束全讲。

---

## 一、专用 AI 硬件的动机、能效谱系与异步执行模型（Slides 1–7）

### Slide 01 · 第 11 讲：面向 AI 的专用硬件编程

![Slide 01：Lecture 11 面向 AI 的专用硬件编程](/assets/slides/lec11/slide-01.jpg)

- **本讲标题**：第 11 讲——面向 AI 的专用硬件编程（Lecture 11: Programming Specialized Hardware for AI）。
- **课程信息**：并行计算（Parallel Computing），Stanford CS149, Fall 2025。

### Slide 02 · 今日主题：三大代表性 AI 硬件与编程范式

![Slide 02：今日主题——Google TPU、NVIDIA H100/B100 与 SambaNova SN40L](/assets/slides/lec11/slide-02.jpg)

本讲围绕两个核心设问展开：**为什么要面向 AI 构建专用硬件？**（Specialized HW for AI?）以及**如何对专用硬件进行编程？**（How do you program specialized hardware?）全讲选取三大代表性平台展开横向对比：

- **Google TPU**
  - 高效执行稠密矩阵乘法 $\Longrightarrow$ **脉动阵列**（Efficient dense matrix multiply $\Rightarrow$ systolic array）。
- **NVIDIA H100 与 B100**
  - 异步计算与异步访存机制 $\Longrightarrow$ 编程极为复杂（Asynchronous compute and memory mechanisms $\Rightarrow$ complex programming）；
  - 借助 **ThunderKittens DSL** 简化底层 Kernel 开发（Simplify with ThunderKittens DSL）。
- **SambaNova SN40L**
  - **数据流体系结构**（Dataflow architecture）；
  - 编程模型：基于**元流水线**的分块与流式执行（Programming model: tiling and streaming with metapipelining）。

### Slide 03 · 回顾：能效与可编程性的权衡谱系

![Slide 03：处理器能效与可编程性的权衡谱系](/assets/slides/lec11/slide-03.jpg)

- **核心规律**：**可编程性会引入额外开销，进而降低硬件能效**（Programmability adds overhead $\Rightarrow$ reduces efficiency）。
- **嵌入式处理器能耗拆解饼图**（左上角，来源：*Efficient Embedded Computing*, Dally et al. 08）：在传统可编程处理器中，真正消耗在**算术运算**（Arithmetic）上的能量仅占 **6%**，其余 94% 全部消耗在可编程性开销上——**指令供给**（Instruction supply）占 **42%**、**数据供给**（Data supply）占 **28%**、**时钟与控制**（Clock and Control）占 **24%**。
- **从左至右的硬件能效与可编程性光谱**：

| 硬件类别 | 相对能效（以节能 CPU 为基准） | 可编程性与工程成本特征 | 图中示例芯片 / 应用场景 |
| :--- | :--- | :--- | :--- |
| **节能优化 CPU**（Energy-optimized CPU） | $1\times$（基准） | **最易于编程**（Easiest to program） | ARM 处理器 |
| **面向吞吐的处理器**（Throughput-oriented processor, GPU） | $\sim 10\times$ 更高效 | 通用并行编程（CUDA / 各类 DSL） | NVIDIA GPU |
| **可编程 DSP**（Programmable DSP） | 介于 GPU 与 DSA 之间 | 面向信号处理的专用指令架构 | Qualcomm Hexagon DSP |
| **领域专用加速器**（Domain Specific Accelerator） | $\sim 20\times$ 更高效 | 借助领域专用语言（如 DNN DSL）提供**受限领域内的可编程性**（Limited domain of programmability with DSLs, e.g. DNN） | Google TPU |
| **FPGA / 可重构逻辑**（FPGA / reconfigurable logic） | $\sim 50\times$???（尚无定论，jury still out） | **难以编程**，降低其编程难度仍是活跃研究领域（Difficult to program; making it easier is active area of research） | Xilinx Virtex-5 FPGA |
| **专用集成电路**（ASIC） | $\sim 100\text{–}1000\times$ 更高效 | **不可编程**，且设计、验证与制造需耗资数千万至上亿美元（Not programmable + costs 10–100's millions of dollars to design / verify / create） | 视频编解码、音频回放、相机 RAW 图像处理、未来固化的神经网络（neural nets (future?)） |

- **版面致谢**：本页幻灯片设计归功于 Pat Hanrahan（Credit: Pat Hanrahan for this slide design）。

### Slide 04 · 同步（阻塞）执行模型

![Slide 04：同步阻塞执行时间线示意](/assets/slides/lec11/slide-04.jpg)

- **核心定义**：**在前序操作完全完成之后，才启动后续操作**（Start later operations **after** earlier operations are complete）。
- **图示说明**（蓝色块 = 加载数据 `Load data`；橙色块 = 算术运算 `Arithmetic operations`；绿色块 = 写回结果 `Store result`）：
  - 左侧按程序顺序列出三组加载-计算-存储指令序列：`LD0`, `AO0`, `ST0`, `LD1`, `AO1`, `ST1`, `LD2`, `AO2`, `ST2`。
  - 在同步阻塞时间线上，所有操作严格首尾相接、串行排队执行：`LD0` $\to$ `AO0` $\to$ `ST0` $\to$ `LD1` $\to$ `AO1` $\to$ `ST1` $\to$ `LD2` $\to$ `AO2` $\to$ `ST2`。
  - 任意时刻只有单一硬件单元处于忙碌状态，访存延迟完全暴露，硬件资源利用率极低。

### Slide 05 · 异步（非阻塞）执行模型

![Slide 05：异步非阻塞执行时间线示意](/assets/slides/lec11/slide-05.jpg)

- **核心定义**：**在前序操作尚未完成之前，即提前启动后续操作**（Start later operations **before** earlier operations are complete）。
- **图示说明**（颜色图例与 Slide 04 相同，操作标记为异步版本 `LD_a0`, `AO_a0`, `ST_a0`, `LD_a1`, `AO_a1`, `ST_a1`, `LD_a2`, `AO_a2`, `ST_a2` 及后续多组持续流水的无标签任务）：
  - 在异步时间线上，当第 0 组任务进入算术阶段 `AO_a0` 时，第 1 组任务的异步加载 `LD_a1` 立即并发启动；随后 `ST_a0`、`AO_a1` 与后续的 `LD_a2` 等形成阶梯状流水重叠，使加载、计算与写回单元同时处于高效工作状态。
- **实现异步执行的两条技术路径**：
  - **软硬件协同**（Software + Hardware）：通过**异步指令与显式同步原语**（asynchronous instructions, synchronization）由软件编排并行重叠——这是现代 GPU 与 AI 加速器的核心机制。
  - **纯硬件机制**（Hardware）：传统 CPU 的**乱序执行**（out-of-order execution），依赖复杂高能耗的硬件动态调度逻辑。

### Slide 06 · AI 正在重新定义计算

![Slide 06：各大厂商竞相打造定制 AI 芯片](/assets/slides/lec11/slide-06.jpg)

- **主标题**：**AI 正在重新定义计算**（AI Is Redefining Computing）。
- **行业全景图**：几乎所有科技巨头与芯片新锐都在为 AI 打造定制硅片（And everyone is building custom silicon for it!），图中列出了 **NVIDIA**、**AMD**、**Google**、**Apple**、**Amazon**、**Tesla**、**Cerebras**、**Groq**、**Tenstorrent** 与 **SambaNova**。
- **核心判断**：AI 是推动新一代计算机体系结构、编译器与系统设计演进的根本驱动力（AI is the driving force behind new architectures, compilers, and system design）。

### Slide 07 · AI 推理与训练的硬件加速方案巡礼

![Slide 07：代表性 AI 推理与训练专用加速硬件实物图](/assets/slides/lec11/slide-07.jpg)

幻灯片集中展示了 7 款极具代表性的 AI 推理与训练专用加速硬件实物：

- **Google TPU3**：谷歌第三代云端张量处理器板卡（采用双芯片与液冷铜板散热设计）；
- **AWS Trainium 2**：亚马逊自研云端 AI 训练加速芯片（双计算芯片封装，也是 CS149 [Asst 4](../lab-asst4-trainium2/) 的实验平台）；
- **Apple Neural Engine**：集成在苹果 A11 等自研 SoC 芯片上的端侧神经网络引擎；
- **Intel Deep Learning Inference Accelerator**：英特尔面向深度学习推理的加速卡（DLIA）；
- **SambaNova Cardinal SN10**：SambaNova 第一代可重构数据流处理器芯片；
- **Cerebras Wafer Scale Engine**：整片晶圆级集成的巨型片上 AI 加速引擎；
- **Ampere GPU with Tensor Cores**：搭载第三代张量核心的 NVIDIA Ampere 架构 SXM 模块 GPU。

---

## 二、Google TPU 架构与脉动阵列（Slides 8–26）

### Slide 08 · Google TPU v1 系统架构框图

![Slide 08：Google TPU v1 系统架构框图](/assets/slides/lec11/slide-08.jpg)

Google 第一代张量处理器 **TPU v1** 的微架构框图（图源：Jouppi et al., 2017）用四种颜色清晰划分功能域：**绿色 = 片外 I/O**（Off-Chip I/O）、**蓝色 = 数据缓冲**（Data Buffer）、**黄色 = 计算单元**（Computation）、**红色 = 控制逻辑**（Control）：

- **主机接口与指令通路**：
  - 外部主机经由 `PCIe Gen3 x16 Interface`（双向 $14\text{ GiB/s}$）接入 `Host Interface`（双向 $14\text{ GiB/s}$）；
  - `Host Interface` 一方面以 $10\text{ GiB/s}$ 的带宽与片上 **Unified Buffer**（统一缓冲区，用于本地激活存储）交换激活数据，另一方面以 $14\text{ GiB/s}$ 与 `DDR3-2133 Interfaces` 交互，并将主机发来的粗粒度 CISC 指令压入指令队列 `Instr` 交由红色 `Control` 模块译码分发。
- **权重供给通路**：
  - 片外 `DDR3 DRAM Chips` 经由 `DDR3-2133 Interfaces` 以 $30\text{ GiB/s}$ 将权重读入 **Weight FIFO**（权重取指器，Weight Fetcher），再以 $30\text{ GiB/s}$ 持续馈入矩阵乘法单元顶部。
- **高带宽片上计算闭环**：
  - 激活数据从 `Unified Buffer` 经由 `Systolic Data Setup`（脉动数据重排/错拍单元），以高达 **$167\text{ GiB/s}$** 的超高片上带宽送入 **Matrix Multiply Unit**（矩阵乘法单元，每周期完成 64K 次 MAC 运算）；
  - 矩阵乘法结果向下流入 **Accumulators**（累加器），继而流经 **Activation**（激活函数单元）与 **Normalize / Pool**（归一化/池化单元），最后沿 $167\text{ GiB/s}$ 的片上回写总线存回 `Unified Buffer`，形成零片外访存开销的片上数据闭环。

### Slide 09 · TPU v1 芯片面积占比与核心指令集

![Slide 09：TPU v1 芯片面积占比分布与 5 条核心指令](/assets/slides/lec11/slide-09.jpg)

TPU v1 的硅片版图面积分布（图源：Jouppi et al., 2017）揭示了专用加速器与通用处理器截然不同的资源配比：

- **算术单元约占芯片总面积的 30%**（Arithmetic units ~ 30% of chip）：
  - **Matrix Multiply Unit**（$256 \times 256 \times 8\text{b} = 64\text{K MAC}$）：占 **24%**；
  - **Activation Pipeline**（激活流水线）：占 **6%**。
- **大容量片上缓冲存储**：
  - **Local Unified Buffer for Activations**（$96\text{K} \times 256 \times 8\text{b} = 24\text{ MiB}$）：占 **29%**；
  - **Accumulators**（$4\text{K} \times 256 \times 32\text{b} = 4\text{ MiB}$）：占 **6%**。
- **极低的控制逻辑面积占比**（Note low area footprint of control）：
  - **Control** 仅占整颗芯片面积的 **2%**！
- **片外 I/O 与接口**：
  - 左右两侧 `DRAM port ddr3` 各占 **3%**（合计 6%），`PCIe Interface` 占 **3%**，`Host Interf.` 占 **2%**，`Misc. I/O` 占 **1%**。
- **五条核心指令**（Key instructions）：TPU 采用极简粗粒度 CISC 指令集，每条指令可驱动硬件连续执行数千个时钟周期：
  1. `read host memory`（从主机内存读入数据）
  2. `write host memory`（向主机内存写回数据）
  3. `read weights`（将权重预取至 Weight FIFO）
  4. `matrix_multiply / convolve`（启动矩阵乘法或卷积计算）
  5. `activate`（执行激活函数及后续流水线处理）

### Slide 10 · 脉动阵列初始布局（矩阵-向量乘法 $y = Wx$ 示例）

![Slide 10：4x4 权重驻留脉动阵列初始布局](/assets/slides/lec11/slide-10.jpg)

本页起连续 6 页以一个 $4 \times 4$ 的**权重驻留**（Weight-Stationary）脉动阵列为例，逐拍演示矩阵-向量乘法 $y = Wx$ 的空间数据流过程：

- **顶部 Weights FIFO**：预先将 $4 \times 4$ 权重矩阵 $W$ 的各元素垂直载入下方 16 个处理单元（PE）并驻留其中：
  - 第 0 列自上而下驻留 $w_{00}, w_{01}, w_{02}, w_{03}$；
  - 第 1 列自上而下驻留 $w_{10}, w_{11}, w_{12}, w_{13}$；
  - 第 2 列自上而下驻留 $w_{20}, w_{21}, w_{22}, w_{23}$；
  - 第 3 列自上而下驻留 $w_{30}, w_{31}, w_{32}, w_{33}$。
- **互连拓扑与数据流向**：
  - 输入向量 $x$ 的元素沿水平箭头从左向右逐拍传递；
  - 每个 PE 将左侧传入的输入元素与本地驻留权重相乘，并与上方传入的部分和相加，再沿垂直箭头向下传递给相邻 PE；
  - 阵列底部连接 4 个 **32-bit 累加器**（Accumulators (32-bit)），每个累加器配备带 `+` 号的反馈环路，支持多轮分块累加。

### Slide 11 · 脉动阵列执行第 1 拍：$x_0$ 进入左上角 PE

![Slide 11：脉动阵列执行第 1 拍——x0 进入左上角 PE](/assets/slides/lec11/slide-11.jpg)

- **第 1 拍状态**：输入向量的第一个分量 $x_0$ 从第 0 行最左侧送入，进入持有权重 $w_{00}$ 的左上角处理单元 $\text{PE}(0,0)$。
- 其余三行（第 1、2、3 行）尚未注入输入元素——这是因为脉动阵列要求输入向量的各维度按行递增延迟 1 拍（错拍倾斜输入），以确保水平传播的输入元素与垂直下落的部分和在精确的时钟节拍相遇。

### Slide 12 · 脉动阵列执行第 2 拍：$x_0$ 右传、部分和下传且 $x_1$ 进入

![Slide 12：脉动阵列执行第 2 拍——x0 右移、部分和下传且 x1 进入](/assets/slides/lec11/slide-12.jpg)

- **第 2 拍状态**：
  - 第 0 行：$x_0$ 从 $\text{PE}(0,0)$ 水平右移至 $\text{PE}(0,1)$（持有权重 $w_{10}$）；
  - 第 0 列：$\text{PE}(0,0)$ 算出的乘积 $x_0 \cdot w_{00}$ 沿垂直链路下传至 $\text{PE}(1,0)$（持有权重 $w_{01}$）；
  - 第 1 行：输入分量 $x_1$ 从左侧进入 $\text{PE}(1,0)$，与刚抵达的部分和 $x_0 \cdot w_{00}$ 汇合。

### Slide 13 · 脉动阵列执行第 3 拍：对角波前继续推进

![Slide 13：脉动阵列执行第 3 拍——三条通路同步计算与传递](/assets/slides/lec11/slide-13.jpg)

- **第 3 拍状态**：
  - 第 0 行：$x_0$ 继续右传至第 2 列的 $\text{PE}(0,2)$（权重 $w_{20}$）；
  - 第 1 行：$x_1$ 从 $\text{PE}(1,0)$ 右传至 $\text{PE}(1,1)$（权重 $w_{11}$），同时 $\text{PE}(0,1)$ 向下输出部分和 $x_0 \cdot w_{10}$ 至 $\text{PE}(1,1)$；
  - 第 2 行：第 0 列累计出的部分和 $x_0 \cdot w_{00} + x_1 \cdot w_{01}$ 下传至 $\text{PE}(2,0)$（权重 $w_{02}$），与此同时输入分量 $x_2$ 从第 2 行左侧进入 $\text{PE}(2,0)$。

### Slide 14 · 脉动阵列执行第 4 拍：波前覆盖全对角线

![Slide 14：脉动阵列执行第 4 拍——x3 进入最后一行](/assets/slides/lec11/slide-14.jpg)

- **第 4 拍状态**：
  - 第 0 行：$x_0$ 右移抵达最右侧第 3 列的 $\text{PE}(0,3)$（权重 $w_{30}$）；
  - 第 1 行：$x_1$ 右移至 $\text{PE}(1,2)$（权重 $w_{21}$），与第 2 列下传的 $x_0 \cdot w_{20}$ 汇合；
  - 第 2 行：$x_2$ 右移至 $\text{PE}(2,1)$（权重 $w_{12}$），与第 1 列下传的 $x_0 \cdot w_{10} + x_1 \cdot w_{11}$ 汇合；
  - 第 3 行：最后一个输入分量 $x_3$ 从第 3 行左侧进入 $\text{PE}(3,0)$（权重 $w_{03}$），与第 0 列累计的 $x_0 \cdot w_{00} + x_1 \cdot w_{01} + x_2 \cdot w_{02}$ 汇合。

### Slide 15 · 脉动阵列执行第 5 拍：首个完整输出写入累加器

![Slide 15：脉动阵列执行第 5 拍——y0 流入底部第 0 个 32-bit 累加器](/assets/slides/lec11/slide-15.jpg)

- **第 5 拍状态**：
  - **第 0 列产出完整结果**：完整点积 $y_0 = x_0 \cdot w_{00} + x_1 \cdot w_{01} + x_2 \cdot w_{02} + x_3 \cdot w_{03}$ 从 $\text{PE}(3,0)$ 底部流出，写入最左侧第 0 个 32-bit 累加器！
  - **其余三列沿对角线同步前移**：
    - 第 3 行：$x_3$ 右移至 $\text{PE}(3,1)$，迎接第 1 列下传的部分和 $x_0 \cdot w_{10} + x_1 \cdot w_{11} + x_2 \cdot w_{12}$；
    - 第 2 行：$x_2$ 右移至 $\text{PE}(2,2)$，迎接第 2 列下传的部分和 $x_0 \cdot w_{20} + x_1 \cdot w_{21}$；
    - 第 1 行：$x_1$ 右移至 $\text{PE}(1,3)$，迎接第 3 列下传的部分和 $x_0 \cdot w_{30}$。
  - 在接下来的第 6、7、8 拍中，第 1、2、3 个累加器将依次每拍产出 $y_1, y_2, y_3$。

### Slide 16 · 推广至矩阵-矩阵乘法（$Y = WX$）

![Slide 16：矩阵-矩阵乘法 Y=WX 的连续倾斜波前执行与多列累加器](/assets/slides/lec11/slide-16.jpg)

将单一输入向量 $x$ 推广为多列输入矩阵 $X$，即可在同一个脉动阵列上高效执行**矩阵-矩阵乘法** $Y = WX$：

- **背靠背连续注入填满阵列**：在注入第 0 列输入 $(x_{00}, x_{01}, x_{02}, x_{03})$ 的下一拍，紧接着按同样错拍规则注入第 1 列 $(x_{10}, x_{11}, x_{12}, x_{13})$、第 2 列 $(x_{20}, x_{21}, x_{22}, \dots)$ 与第 3 列 $(x_{30}, x_{31}, \dots)$。在图中所示时刻：
  - 第 0 列底部已产出第 0 列的完整结果 $y_{00} = x_{00} w_{00} + x_{01} w_{01} + x_{02} w_{02} + x_{03} w_{03}$ 并送入第 0 个累加器；
  - 与此同时，第 1、2、3 列输入波前正紧随其后穿行于网格内部（例如第 0 行水平依次传递 `x30`、`x20`、`x10`，第 1 行左侧刚进入 `x31`、内部传递 `x21`、`x11`、`x01`，第 2 行左侧刚进入 `x22`、内部传递 `x12`、`x02`，第 3 行左侧刚进入 `x13`、内部传递 `x03`；注：原图第 1 列中部的垂直标注印作 `w20/w21/w22`，按该列驻留权重实际对应 `w10/w11/w12`）。
  - 一旦流水线填满，**每个时钟周期全部 $N \times N$ 个 PE 都在并发执行乘累加运算**，权重在片内被反复复用而无需重新读取！
- **多组累加器需求**（Notice）：由于不同输入列依次产出输出矩阵 $Y$ 的不同列，因此底部**需要配备多组 $4 \times 32\text{-bit}$ 累加器来保存各个输出列**（Notice: need multiple 4x32bit accumulators to hold output columns）。

### Slide 17 · 脉动阵列的三种数据流模式

![Slide 17：脉动阵列三种数据流对比表（WS / OS / IS）](/assets/slides/lec11/slide-17.jpg)

根据计算期间驻留在每个 PE 内部的张量类别不同，脉动阵列可分为三种典型数据流：

| 数据流类型（Dataflow Type） | 每个 PE 中驻留的数据（What stays in each PE） | 流经阵列的数据（What streams through） | 核心优化目标（Main goal） |
| :--- | :--- | :--- | :--- |
| **权重驻留**（Weight-Stationary, WS） | 权重值（Weight values） | 输入激活与部分和（Inputs (activations) and partial sums） | 最小化权重的重复加载开销（Minimize reloading of weights） |
| **输出驻留**（Output-Stationary, OS） | 部分和 / 输出（Partial sums (outputs)） | 输入与权重（Inputs and weights） | 最小化累加结果的片上搬运开销（Minimize movement of accumulated results） |
| **输入驻留**（Input-Stationary, IS） | 输入激活（Input activations） | 权重与部分和（Weights and partial sums） | 最小化输入激活的重复加载开销（Minimize reloading of inputs） |

### Slide 18 · SIMD 向量处理器 vs 脉动阵列

![Slide 18：SIMD 与脉动阵列体系结构对比表](/assets/slides/lec11/slide-18.jpg)

从五个体系结构维度全面对比传统 SIMD 与脉动阵列：

| 特性（Feature） | SIMD | 脉动阵列（Systolic Array） |
| :--- | :--- | :--- |
| **数据流**（Dataflow） | 控制驱动，依赖指令逐拍调度（Control-driven (instructions)） | 数据驱动，波前自动推进（Data-driven (wavefront)） |
| **局部性与数据复用**（Locality (data reuse)） | 有限（Limited） | 兼具**时间与空间局部性**（Temporal and spatial） |
| **通信模式**（Communication） | 全局通信，需经过中央寄存器/内存（Global (register/memory)） | **局部通信**，仅在相邻 PE 间直连传递（Local (neighbor PEs)） |
| **控制方式**（Control） | 集中式控制（Centralized） | 分布式控制（Distributed） |
| **效率**（Efficiency: $\text{perf/mm}^2,\ \text{perf/Watt}$） | 较低（low） | **极高**（high） |

### Slide 19 · 构造更大规模矩阵乘法（第 1 步：$A_{00} \cdot B_0$）

![Slide 19：大矩阵分块乘法第 1 步——A00 乘以 B0 写入 C 上半部](/assets/slides/lec11/slide-19.jpg)

当问题规模远大于物理脉动阵列（此处以 $4 \times 4$ 阵列计算 $C = A \cdot B$，其中 $A$ 为 $8 \times 8$、$B$ 为 $8 \times 4096$、$C$ 为 $8 \times 4096$，并**假设拥有 4096 组累加器**，Assume 4096 accumulators）时，通过分块映射拆解为 4 步执行：

- 将 $A$ 切分为 $2 \times 2$ 个 $4 \times 4$ 权重子块；将 $B$ 和 $C$ 沿行方向各切分为上下两个 $4 \times 4096$ 条带。
- **第 1 步**（图中红色高亮区域）：将 $A$ 的左上 $4 \times 4$ 子块（$A_{00}$）加载到 $4 \times 4$ 脉动阵列中驻留，然后连续流式送入 $B$ 的上半条带（$4 \times 4096$，记作 $B_0$），将乘积结果 $A_{00} B_0$ 存入 4096 组累加器中（对应 $C$ 的上半 $4 \times 4096$ 条带）。

### Slide 20 · 构造更大规模矩阵乘法（第 2 步：原地累加 $A_{01} \cdot B_1$）

![Slide 20：大矩阵分块乘法第 2 步——A01 乘以 B1 原地累加至 C 上半部](/assets/slides/lec11/slide-20.jpg)

- **第 2 步**（图中红色高亮区域）：将 $A$ 的右上 $4 \times 4$ 子块（$A_{01}$）载入脉动阵列替换原权重，随后流式送入 $B$ 的下半 $4 \times 4096$ 条带（$B_1$），并将输出结果**直接累加至同一组 4096 个累加器中**，从而完整算出 $C$ 的上半条带 $C_0 = A_{00} B_0 + A_{01} B_1$ 并写回内存。

### Slide 21 · 构造更大规模矩阵乘法（第 3 步：$A_{10} \cdot B_0$）

![Slide 21：大矩阵分块乘法第 3 步——A10 乘以 B0 写入 C 下半部](/assets/slides/lec11/slide-21.jpg)

- **第 3 步**（图中红色高亮区域）：重置累加器以计算 $C$ 的下半条带，将 $A$ 的左下 $4 \times 4$ 子块（$A_{10}$）载入脉动阵列，再次流式送入 $B$ 的上半条带（$B_0$），将中间结果 $A_{10} B_0$ 存入 4096 组累加器中。

### Slide 22 · 构造更大规模矩阵乘法（第 4 步：原地累加 $A_{11} \cdot B_1$）

![Slide 22：大矩阵分块乘法第 4 步——A11 乘以 B1 原地累加得出 C 下半部](/assets/slides/lec11/slide-22.jpg)

- **第 4 步**（图中红色高亮区域）：将 $A$ 的右下 $4 \times 4$ 子块（$A_{11}$）载入脉动阵列，再次流式送入 $B$ 的下半条带（$B_1$），在 4096 组累加器中原地完成最终累加，得到完整的下半条带 $C_1 = A_{10} B_0 + A_{11} B_1$。
- **工程启示**：每加载一次 $4 \times 4$ 权重子块，即可连续冲刷 4096 列输入激活，将权重读取的访存开销摊薄了三个数量级。

### Slide 23 · TPU 性能功耗比（Performance/Watt）

![Slide 23：TPU v1 相对于同期 CPU 与 GPU 的能效比柱状图](/assets/slides/lec11/slide-23.jpg)

柱状图（图源：Jouppi et al., 2017）对比了 TPU（以及配备更高内存带宽的假设增强版 TPU'）相对于同期服务器 CPU 和 GPU 的**性能功耗比**（Performance/Watt Relative to CPU or GPU）。

- **统计口径定义**：
  - **GM**：全部应用上的几何平均值（geometric mean over all apps）；
  - **WM**：按实际生产负载占比计算的加权平均值（weighted mean over all apps）；
  - **total**：包含宿主服务器与 CPU 的整机总功耗（cost of host machine + CPU）；
  - **incremental**：仅计算加速芯片本身的增量功耗（only cost of TPU）。

| 统计口径 | GPU / CPU | TPU / CPU | TPU / GPU | TPU' / CPU | TPU' / GPU |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Total Perf./Watt GM** | $1.2\times$ | $17\times$ | $14\times$ | $31\times$ | $25\times$ |
| **Total Perf./Watt WM** | $2.1\times$ | $34\times$ | $16\times$ | $86\times$ | $41\times$ |
| **Incremental Perf./Watt GM** | $1.7\times$ | $41\times$ | $25\times$ | $69\times$ | $42\times$ |
| **Incremental Perf./Watt WM** | $2.9\times$ | $83\times$ | $29\times$ | **$196\times$** | **$68\times$** |

### Slide 24 · Google TPU 十年演进全景（v1 至 v7p "Ironwood"）

![Slide 24：Google TPU v1 到 v7p Ironwood 历代规格演进表](/assets/slides/lec11/slide-24.jpg)

本页引用 *The Next Platform* 整理的历代 **Google TPU Compute Engines** 核心规格对比表，完整呈现了 2015 年至 2025 年间 TPU 从初代推理加速卡演进为超大规模 AI 超级计算机的轨迹（表中红色斜体代表外媒推算或估算值）：

| 规格指标 | TPU v1 | TPU v2 | TPU v3 | TPU v4i | TPU v4 | TPU v5p | TPU v5e | TPU v6e "Trillium" | TPU v7p "Ironwood" |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **首次部署** | 2015 Q2 | 2017 Q3 | 2018 Q4 | 2020 Q1 | 2021 Q4 | 2023 Q4 | 2023 Q3 | 2024 Q4 | 2025 Q4 |
| **推理 / 训练** | 是 / 否 | 是 / 是 | 是 / 是 | 是 / 否 | 是 / 是 | 是 / 是 | 是 / 是 | 是 / 是 | 是 / 是 |
| **芯片制程** | 28 nm | 16 nm | 16 nm | 7 nm | 7 nm | 5 nm | 5 nm | 4 nm | 3 nm |
| **晶体管数** | 3.0 B | 9.0 B | 10.0 B | 16.0 B | 31.2 B | 54.9 B | 27.4 B | 86.7 B | 274.4 B |
| **裸片面积** | $330\text{ mm}^2$ | $625\text{ mm}^2$ | $700\text{ mm}^2$ | $400\text{ mm}^2$ | $780\text{ mm}^2$ | $700\text{ mm}^2$ | $350\text{ mm}^2$ | $790\text{ mm}^2$ | $2 \times 445\text{ mm}^2$ |
| **主频** | 700 MHz | 700 MHz | 940 MHz | 1,050 MHz | 1,050 MHz | 2,040 MHz | 1,750 MHz | 2,060 MHz | 1,633 MHz |
| **每芯片 TensorCore / SparseCore** | 1 / — | 2 / — | 2 / — | 1 / — | 2 / — | 2 / 4 | 1 / — | 1 / 2 | 2 / 4 |
| **每核 MXU 规模** | $1 \times 256^2$ | $1 \times 128^2$ | $2 \times 128^2$ | $4 \times 128^2$ | $4 \times 128^2$ | $4 \times 128^2$ | $4 \times 128^2$ | $4 \times 256^2$ | $4 \times 256^2$ |
| **Dataflow SparseCores** | — | — | — | — | 4 | 4 | 2 | 4 | 4 |
| **片上缓存** | 28 MB | 32 MB | 32 MB | 144 MB | 32 MB | 48 MB | 112 MB | ??? | ??? |
| **片外 HBM 容量** | 8 GB（DDR3） | 16 GB | 32 GB | 8 GB | 32 GB | 95 GB | 16 GB | 32 GB | 192 GB |
| **片外内存带宽** | 300 Gb/s | 700 GB/s | 900 GB/s | 300 GB/s | 1,228 GB/s | 2,765 GB/s | 819 GB/s | 1,640 GB/s | 7,372 GB/s |
| **支持精度** | INT8 | BF16 | BF16 | BF16, INT8 | BF16, INT8 | BF16, INT8 | BF16, INT8 | BF16, INT8 | BF16, INT8, FP8 |
| **INT8 峰值 TOPS** | 92 | — | — | 138 | 275 | 918 | 393 | 1,836 | 4,614 |
| **BF16 峰值 TFLOPS** | — | 46 | 123 | 69 | 137.5 | 459 | 196.5 | 918 | 2,307 |
| **FP8 峰值 TFLOPS** | — | — | — | — | — | — | — | — | 4,614 |
| **ICI 链路与带宽** | — | $4 \times 496$（1,984 Gb/s） | $4 \times 656$（2,624 Gb/s） | $2 \times 400$（800 Gb/s） | $6 \times 448$（2,668 Gb/s） | $6 \times 800$（4,800 Gb/s） | $4 \times 400$（1,600 Gb/s） | $4 \times 896$（3,584 Gb/s） | $4 \times 1,344$（5,378 Gb/s） |
| **互连拓扑** | — | 2D Torus | 2D Torus | — | 3D Torus | 3D Torus | 2D Torus | 2D Torus | 3D Torus |
| **芯片待机 / TDP 功耗** | 28 W / 75 W | 53 W / 280 W | 84 W / 450 W | 55 W / 175 W | 170 W / 300 W | ??? / 537 W | ??? / 225 W | ??? / 383 W | ??? / 959 W |
| **每 CPU 宿主芯片数** | 4 | 4 | 4 | 8 | 4 | 8 | 8 | 8 | 8 |
| **单 Pod 最大芯片数** | — | 256 | 1,024 | — | 4,096 | 8,960 | 256 | 256 | **9,216** |
| **单 Pod 峰值 POPS/PFLOPS** | — | 12 | 126 | — | 1,126 | 8,225 | 101 | 470 | **42,523** |
| **单 Pod All-Reduce 带宽** | — | 120 TB/s | 340 TB/s | — | 1,100 TB/s | 4,325 TB/s | 51.2 TB/s | 102.4 TB/s | **4,981 TB/s** |
| **单 Pod 对分带宽** | — | 2 TB/s | 6.4 TB/s | — | 24 TB/s | 94.5 TB/s | 1.6 TB/s | 3.2 TB/s | **108.9 TB/s** |

### Slide 25 · 硬件彩票（Hardware Lottery）效应

![Slide 25：Sara Hooker 提出的硬件彩票概念与软硬件正反馈闭环](/assets/slides/lec11/slide-25.jpg)

左侧展示 *Communications of the ACM* 封面文章《*The Hardware Lottery*》以及作者 **Sara Hooker** 的经典定义：

> “当某项研究想法之所以胜出，是因为它契合当前可用的软件与硬件，而不是因为它在普适意义上优于其他替代研究方向时，就发生了‘硬件彩票’现象。”（*When a research idea wins because it is suited to the available software and hardware and not because the idea is universally superior to alternative research directions.* — Sara Hooker）

右侧的环形因果图揭示了 AI 模型与专用矩阵硬件之间的**正反馈强化循环**：

1. **TPU 擅长稠密矩阵乘法**（Dense MM），且矩阵乘法的算术强度随维数线性增长（$\text{OI} \propto n$）；
2. $\longrightarrow$ 激励研究者**设计 Transformer 模型**（Design Transformer models），将绝大多数计算表达为大尺寸稠密 GEMM；
3. $\longrightarrow$ **Transformer 模型主导 AI 领域**（Transformer models dominate）；
4. $\longrightarrow$ 反过来驱动芯片厂商**将硬件针对矩阵乘法进一步极致专用化**（Specialize HW even more for MM），回到起点不断放大这一协同锁死效应。

### Slide 26 · 小结：AI 模型处理专用硬件的共性特征

![Slide 26：AI 模型处理专用硬件的四大共性特征总结](/assets/slides/lec11/slide-26.jpg)

本页归纳了以 TPU 为代表的 AI 专用硬件（Specialized hardware for AI model processing）之所以高效的四大核心共性：

- **面向关键 DNN 计算高度专用化**（Specialized hardware for executing key DNN computations efficiently）；
- **集成海量算术运算单元**（Feature many arithmetic units）；
- **具备多粒度定制化/可配置的数据通路**，能够直接在处理单元之间传递中间数据值——本质上是**通过在芯片上进行空间排布来调度计算**（Customized/configurable datapaths to directly move intermediate data values between processing units — schedule computation by laying it out spatially on the chip — at multiple granularities）；
- **配备大容量片上存储**，确保中间结果能够得到高速、低延迟的片上访问（Large amounts of on-chip storage for fast access to intermediates）。

---

## 三、NVIDIA H100 / B100 异步张量核与 ThunderKittens DSL（Slides 27–41）

### Slide 27 · Blackwell B100 中的 Tensor Core 变革

![Slide 27：NVIDIA Blackwell B100 Tensor Core、TMEM 与单线程异步指令流](/assets/slides/lec11/slide-27.jpg)

随着矩阵算力暴涨，传统 GPU 依赖通用寄存器堆（RF）和 Warp 协同的编程范式遭遇根本瓶颈。NVIDIA Blackwell **B100** 对 Tensor Core 实施了激进重构（右下角绿色标语戏称：*“Not your father's CUDA”*——这早已不是父辈时代的 CUDA）：

- **三大微架构突破**：
  - **寄存器带宽成为 B100 Tensor Core 的瓶颈**（Register bandwidth limits for tensor cores in B100）；
  - **张量数据驻留在 SMEM 与 TMEM 中**（Tensor data in SMEM and TMEM）：如左侧数据通路图（源自 SemiAnalysis）所示，通用寄存器堆（`RF`）被彻底旁路，Tensor Cores 直接从专用片上**张量内存**（TMEM）读取操作数 `A` 并向 TMEM 写回累加输出 `D`，同时从共享内存（`SMEM`）读取操作数 `B`；
  - **单线程即可发射 MMA 指令 $\Longrightarrow$ 告别 Warp 协同！**（Single threads execute MMA $\Rightarrow$ No more warps!）：图中顶部的单个 `thread` 即可直接发射 `tcgen05.mma` 驱动整个 Tensor Core 阵列。
- **B100 Tensor Core 编程四步底层指令流**（Programming Tensor Cores）：
  1. **分配 TMEM 与张量描述符**（Allocate TMEM and descriptors）：`tcgen05.alloc`；
  2. **利用 TMA 异步预取/流式搬运 Tile**（Prefetch/stream tiles with TMA (async)）：`cp.async.bulk.tensor`，配合 `mbarrier` 完成同步协调；
  3. **批量发射异步 MMA**（Launch async MMAs）：`tcgen05.mma` 配合 `tcgen05.commit` 批量提交；
  4. **定序与引退**（Order & retire）：`tcgen05.fence`。

### Slide 28 · 张量内存加速器（Tensor Memory Accelerator, TMA）

![Slide 28：TMA 拷贝描述符与 A100 LDGSTS 对比 H100 TMA 数据通路](/assets/slides/lec11/slide-28.jpg)

**TMA** 是 Hopper（H100）及后续架构引入的异步张量块搬运引擎：

- **核心特性**：
  - 专为高效数据搬运打造的专用指令集（Special purpose instructions for efficient data movement）；
  - 在全局内存（Global Memory）与共享内存（Shared Memory）之间**异步加载/存储多维张量区域**（Asynchronously load/store a region of a tensor from global to shared memory）；
  - **拷贝描述符**（Copy Descriptor）：如中上部绿色示意图所示，描述符完整刻画了内存中 2D 张量的基址（`base addr`）、总宽度（`Tensor width`）、总高度（`Tensor height`）以及待拷贝子块（`Region to copy`）的 `block width` 与 `block height`；
  - **单线程发起 TMA 操作**（Single thread issue TMA operation）：如 `cuda::memcpy_async`（幻灯片中写作 `cuda:memcpy_async`）；
  - **拷贝完成后自动通知同步屏障**（Signal barrier when copy is complete）；
  - **全硬件地址生成与数据搬运**（Hardware address generation and data movement）。
- **A100 `LDGSTS` 与 H100 `TMA` 数据通路对比**（底部左右两图）：
  - **A100（使用 `LDGSTS` 指令）**：必须由 SM 中的线程逐个计算访存地址（`Addr gen by threads`），且数据路径必须依次穿过 `DRAM -> L2 -> L1 -> RF | RF -> SMEM`，消耗大量线程指令槽、L1 带宽与寄存器资源；
  - **H100（使用 TMA 单元）**：完全由专用硬件单元 `TMA` 生成多维地址（`Addr gen by TMA`），数据与事务计数（`Data + TransCnt`）走专线 `DRAM -> L2 -> SMEM` 直达共享内存，**彻底绕过 L1 缓存（Bypass L1）与寄存器堆**。

### Slide 29 · 专用化如何显著提升效率

![Slide 29：Tensor Core 规模演进表与 Warpgroup / PTX / TMA 解析](/assets/slides/lec11/slide-29.jpg)

本页从计算单元（Tensor Cores）与数据搬运单元（TMA）双维度量化专用化红利：

- **Tensor Cores：专用 MMA 计算**（Specialized MMA compute）
  - 嵌入表格 *Tensor Core Size Increases*（源自 SemiAnalysis）对比了从 Volta 到 Blackwell 单条 PTX 指令所能驱动的算力爆发式增长：

| 架构代际 | 每 SM 每周期 Tensor Core FLOPs | 最大 MMA 形状（Max MMA Shape） | 单条 PTX 指令最大 FLOPs（$2 \cdot m \cdot n \cdot k$） |
| :--- | :--- | :--- | :--- |
| **Volta** | F16: `1024` | `m8n8k4` | `512` |
| **Ampere** | F16: `2048` | `m16n8k16` | `4,096` |
| **Hopper**（Warpgroup 级） | F16: `4096`，F8: `8192` | F16: `m64n256k16`，F8: `m64n256k64` | F16: `524,288`，F8: `2,097,152` |
| **Blackwell**（2 SM 级） | F16: `8192`，F8: `16384`，F4: `32768` | F16: `m256n256k16`，F8: `m256n256k32`，F4: `m256n256k96` | F16: `2,097,152`，F8: `4,191,304`（注：按公式 $2\times 256\times 256\times 32 = 4,194,304$），F4: **`12,582,912`** |

- **关键概念定义**（表右侧）：
  - **Warpgroup**：128 个连续线程（128 consecutive threads，即 4 个 Warp）；
  - **PTX**（Parallel Thread Execution）：NVIDIA 的虚拟指令集架构（NVIDIA's virtual instruction set architecture）。
- **TMA：专用块级数据搬运单元**（Specialized block data movement unit）：
  - 消除成千上万条标量指令与内存地址计算开销（Eliminates 1000's of instructions and memory addressing overhead）；
  - 消除数据流经 L1 缓存与寄存器堆的不必要搬运（Eliminates unnecessary data movement through L1 and registers）。

### Slide 30 · NVIDIA GPU 距离“理想 AI 加速器”有多理想？

![Slide 30：按理想 AI 加速器五大特性评估 NVIDIA GPU](/assets/slides/lec11/slide-30.jpg)

以理想 AI 加速器的 5 项核心硬件特性为标尺，逐项检验现代 NVIDIA GPU 的支持程度：

| 特性（Feature） | 为何关键（Why?） | NVIDIA GPU 支持现状 |
| :--- | :--- | :--- |
| **分块张量**（Tiled tensors，如 $16 \times 16,\ 32 \times 32$） | 最大化 GEMM TFLOPS，降低指令开销（Max TFLOPS on GEMM; Low instr. overhead） | ✅ 已支持 |
| **异步计算**（Asynchronous compute） | 重叠计算与访存（Overlap compute and memory access） | ✅ 已支持（`mma_async`） |
| **异步内存访问**（Asynchronous memory access） | 重叠计算与访存（Overlap compute and memory access） | ✅ 已支持（`TMA + TMEM`） |
| **异步片间通信**（Asynchronous chip-to-chip communication） | 重叠计算、访存与通信（Overlap compute, memory and communication） | （表中留白，硬件原语级全异步集成仍不完善） |
| **计算单元间直连通信**（Compute unit to compute unit comm.） | 算子融合与流水线化、流式数据流（Fusion and pipelining; Streaming Dataflow） | ❓ 存疑/受限（仅靠 `TB Cluster` 有限支持） |

### Slide 31 · 为什么高性能 GPU Kernel 至关重要？

![Slide 31：2025 年 H100 集群部署规模与 FlashAttention-2/3 利用率对比](/assets/slides/lec11/slide-31.jpg)

- **万亿级算力市场的巨大杠杆**：2025 年 GPU 市场规模极其庞大 $\Longrightarrow$ NVIDIA 2025 年单季度营收超过 **470 亿美元**（`>$47B`）。
- **超大规模长时运行**：GPU AI Kernel 往往持续运行在价值数亿美元的 GPU 集群上长达数月（如大规模模型预训练、海量在线推理服务等）。
- **硬件代际跃迁引发的惨痛利用率断崖**：**FlashAttention-2** 在 A100 上可达到 **~70%** 的硬件利用率，但迁移至 H100 后利用率骤降至 **~35%**！整个社区足足耗费了 **2 年**时间，才通过深度重写异步流水线的 **FlashAttention-3** 将利用率拉回 **~65%**。
- **核心结论**：低效的 Kernel 会白白浪费价值数十亿美元的宝贵算力（Poor kernels underutilize billions of dollars worth of compute）。
- **底部图表——全球主流机构 H100 部署规模**（H100 Deployments，图例：红橙 = Public Cloud 公有云，深蓝 = Private Cloud 私有云，黄 = National HPC 国家超算）：
  - Meta (US)：**350,000**（Private Cloud）；xAI/X (US)：**100,000**（Private Cloud）；Tesla (US)：**35,000**（Private Cloud）；
  - Lambda (US)：**30,000**（Public Cloud）；Google A3 (US)：**26,000**（Public Cloud）；Oracle Cloud (US)：**16,000**（Public Cloud）；Poolside (US)：**10,000**（Public Cloud）；Magic (US)：**8,000**（Public Cloud）；
  - Andromeda (US)：**3,632**（Private Cloud）；Scaleway (FR)：**1,016**；Hugging Face (US)：**768**；DeepL (DE)：**544**；Recursion (US)：**504**；Princeton (US)：**300**；Photoroom (FR)：**256**；CZI (US)：**48**。

### Slide 32 · 几乎所有 TFLOPS 都集中在 Tensor Core 中

![Slide 32：P100 至 B200 历代 GPU 中 Tensor Core 算力占比曲线](/assets/slides/lec11/slide-32.jpg)

折线图对比了从 P100 到 B200 五代 NVIDIA GPU 中，**Tensor core**（蓝线）与通用计算单元 **General**（红线）的峰值 TFLOPs 演进及 Tensor Core 占整芯总算力的百分比：

- **P100**：$50\%$（红蓝起点几乎重合）；
- **V100**：$89\%$；
- **A100**：$94\%$；
- **H100**：$96\%$（蓝线跃升至约 2,000 TFLOPs）；
- **B200**：**$98\%$**（蓝线飙升至约 5,000 TFLOPs，而通用算力红线仍贴近横轴底部）。

这一趋势清楚表明：在现代 GPU 上，几乎全部有效算力都集中在 Tensor Core 中，任何无法映射到 Tensor Core 的计算都只能触及芯片 $2\%$ 的残余算力。

### Slide 33 · NVIDIA 芯片正变得越来越专用化

![Slide 33：V100 到 B100 专用硬件特性叠层演进图](/assets/slides/lec11/slide-33.jpg)

核心追问：**这对程序员意味着什么？**（What are implications for programmers?）图中以逐代堆叠的蓝色积木直观展示了 NVIDIA GPU 专用硬件特性的急剧膨胀：

- **V100**（1 层）：`Tensor Core`；
- **A100**（4 层）：`Tensor Core 3rd gen`、`Tensor Core sparsity`、`Asynchronous Copy`、`L2 Cache Residency`；
- **H100**（9 层）：在 `Tensor Core 4th gen`、`Tensor Core sparsity`、`Asynchronous Copy`、`L2 Cache Residency` 基础上，新增 `Transformer Engine`、`Asynchronous Exec`、`Distributed SHMEM`、`DPX Instruction`、`FP8 Data Format`；
- **B100**（5 个已公布层 + 上方 5 层带 `?` 问号的未完待续特性）：`Tensor Core Next gen`、`Tensor Core sparsity`、`Transformer Engine 2nd gen`、`Decompression Engine`、`FP4 Data Format`，以及未来仍在持续叠加的更多专用硬件模块。

硬件复杂度的指数级累积使手工编写原生 CUDA/PTX 变得难以为继，直接催生了高层 AI Kernel 领域专用语言。

### Slide 34 · 面向 GPU AI Kernel 的新兴 DSL 生态

![Slide 34：ThunderKittens、CuTe-DSL、Mojo 与 Mosaic GPU 四大 DSL](/assets/slides/lec11/slide-34.jpg)

本页展示了四款面向现代 GPU AI Kernel 的代表性 DSL 及其代码风格截图：

1. **ThunderKittens**（*Simple, Fast, and Adorable AI Kernels*）：由斯坦福大学 Benjamin F. Spector、Simran Arora、Aaryan Singhal、Daniel Y. Fu 与 Christopher Ré 研发的嵌入式 CUDA C++ 模板库（配小猫机甲吉祥物图）；
2. **Cute-DSL**（CUTLASS in Python）：NVIDIA 推出的 Python 版 CUTLASS 前端，图中展示了使用 `@cute.jit`、`cute.arch.lane_idx()`、`cute.arch.warp_idx()` 与 `cute.arch.barrier()` 编写 `block_reduce` 的示例；
3. **Mojo**：Modular 推出的高性能异构编程语言，图中展示了利用 `@parameter` 编译期分支（`if is_nvidia_gpu(): ... elif is_amd_gpu(): ...`）跨 NVIDIA 与 AMD GPU 映射 MMA 片段索引的代码；
4. **Mosaic GPU**：Google JAX 团队面向 Hopper GPU 设计的底层 DSL，图中展示了显式使用 `plgpu.copy_gmem_to_smem`、`plgpu.barrier_wait`、`plgpu.wgmma` 与多槽环形缓冲区（`buffers = 3`）编排流水线的代码。

### Slide 35 · 从 H100 榨取峰值性能的关键法则

![Slide 35：H100 峰值性能三大要点与 Tile 处理数据通路图](/assets/slides/lec11/slide-35.jpg)

编写能够让 H100 Tensor Cores 保持高忙碌度（**$>90\%$ 峰值 TFLOPS**）的高性能 Kernel 必须满足三大条件：

- **使用 $16 \times 16$ 的 FP16 数据 Tile** $\Longrightarrow$ 精准匹配 Tensor Core 的底层计算粒度（Use 16 x 16 tiles of fp16 data $\Rightarrow$ matches Tensor core compute）；
- **确保计算单元永不闲置**（Make sure compute is never idle）；
- **重叠内存访问与计算** $\Longrightarrow$ 充分利用异步机制（Overlap memory access and compute $\Rightarrow$ use asynchrony）。

下方给出了标准的 **Tile 处理流水线**（A tile processing pipeline）片内外双向数据通路：

$$\text{Global Memory (HBM/L2)} \underset{\text{Store tiles}}{\overset{\text{Load tiles}}{\rightleftarrows}} \text{Shared Memory} \rightleftarrows \text{Registers} \rightleftarrows \text{Tensor cores (Tile compute)}$$

### Slide 36 · ThunderKittens：简洁的嵌入式 AI Kernel DSL

![Slide 36：ThunderKittens 三大设计原则与模板化数据类型/操作](/assets/slides/lec11/slide-36.jpg)

**ThunderKittens**（Ben Spector et al.）是一个**嵌入式 CUDA DSL 模板库**（Embedded CUDA DSL template library），建立在三大核心设计原则之上：

- **设计原则 #1：将 $16 \times 16$ 的 Tile 作为基本数据类型**（tile of 16x16 as primitive data type）
  - TK 自动管理复杂的内存排布与布局变换（TK manages layouts）；
  - TK 内置常见基础张量操作（TK provides basic operations）。
- **设计原则 #2：无处不在的异步性**（Asynchrony, everywhere）
  - 当需要追求极致性能时，向用户直接暴露异步原语以进行精细调度（Expose primitives for user to manage, if top performance needed）。
- **设计原则 #3：高层 GPU 协同模式**（High-level GPU coordination patterns）
  - 提供面向现代 GPU 的**生产者-消费者处理范式**（Producer-consumer processing）。

右侧详细列出其类型系统与操作原语：

- **模板化数据类型**（Templated Data Types）：
  - **Register tiles**：寄存器堆上的二维张量（由 `height`、`width` 和 `layout` 参数化）；
  - **Register vectors**：寄存器堆上的一维张量（由 `length` 和 `layout` 参数化）；
  - **Shared memory tiles**：共享内存中的二维张量（由 `height`、`width` 和 `layout` 参数化）；
  - **Shared memory vectors**：共享内存中的一维张量（由 `length` 参数化）。
- **基础操作**（Operations）：
  - **初始化器**（Initializers）：例如将共享内存向量清零；
  - **一元运算**（Unary ops）：如 `exp`；
  - **二元运算**（Binary ops）：如 `mul`；
  - **行 / 列运算**（Row / column ops）：如 `row_sum`。

### Slide 37 · 基于 ThunderKittens 的三阶段 Tile 处理流水线

![Slide 37：ThunderKittens Producer-Consumer-Finish 三阶段流水线示意图](/assets/slides/lec11/slide-37.jpg)

ThunderKittens 将 Slide 35 的双向存储计算通路解耦为单向流动、职责清晰的三段式协同流水线：

1. **Producer**（生产者）：负责 `Global Memory (HBM/L2)` $\xrightarrow{\text{Load tiles}}$ `Shared Memory`，专职异步预取输入 Tile；
2. **Consumer**（消费者）：负责 `Shared Memory` $\to$ `Registers` $\to$ `Tensor cores (Tile compute)` $\to$ `Registers` $\to$ `Shared Memory`，专职全速喂饱张量核心并将结果写回共享内存；
3. **Finish**（收尾写回）：负责 `Shared Memory` $\xrightarrow{\text{Store tiles}}$ `Global Memory (HBM/L2)`，将共享内存中重排好的输出 Tile 合并写回全局内存。

### Slide 38 · ThunderKittens 矩阵乘法 Step 1：定义布局与缓冲

![Slide 38：TK Matmul 第一步——定义 TMA 全局布局、共享内存块与寄存器累加器](/assets/slides/lec11/slide-38.jpg)

使用 `kittens::prototype::lcf` 框架编写 H100 BF16 矩阵乘法的第一步，是在 `matmul_layout` 中定义全局内存 TMA 描述符、共享内存 Tile 以及寄存器累加器状态：

```cpp
#include "kittens.cuh"
#include "prototype.cuh"

using namespace kittens;
using namespace kittens::prototype;
using namespace kittens::prototype::lcf;

struct matmul_layout {
    using  a_global_layout = gl<bf16, 1, 1, -1, -1, st_bf<64, 64>>; // create a TMA descriptor for a 64x64 tile
    using  b_global_layout = gl<bf16, 1, 1, -1, -1, st_bf<64, 256>>; // create a TMA descriptor for a 64x256 tile
    using  c_global_layout = gl<bf16, 1, 1, -1, -1>; // no TMA descriptor needed for C
    struct globals        { a_global_layout A; b_global_layout B; c_global_layout C; };
    struct input_block    { st_bf<64, 64> a[2]; st_bf<64, 256> b; }; // shared memory tile for input
    struct finish_block   { st_bf<64, 256> c[2]; }; // shared memory tiles for result
    struct consumer_state { rt_fl<16, 256> accum; }; // register tile
};
```

- **代码解析**：
  - `a_global_layout` 与 `b_global_layout` 分别自动创建 $64 \times 64$ 与 $64 \times 256$ 的 TMA 拷贝描述符；输出矩阵 `C` 无需 TMA 描述符；
  - `input_block` 在共享内存中为两个 Consumer Warpgroup 各自配置一块 `st_bf<64, 64>`（`a[2]`），并配置一块两者共享的 `st_bf<64, 256>`（`b`）；
  - `finish_block` 在共享内存中配置两块结果缓冲区 `c[2]`；`consumer_state` 则在寄存器堆中维护 FP32 高精度累加 Tile `rt_fl<16, 256> accum`。

### Slide 39 · ThunderKittens 矩阵乘法 Step 2：定义流水线与 Producer

![Slide 39：TK Matmul 第二步——定义 4 级流水线参数与 Producer 异步 TMA 加载](/assets/slides/lec11/slide-39.jpg)

第二步配置流水线参数、迭代步数以及 Producer Warpgroup 的寄存器缩减与 TMA 异步加载逻辑：

```cpp
struct matmul_template {
    using layout = matmul_layout;
    static constexpr int NUM_CONSUMER_WARPS=8, INPUT_PIPE_STAGES=4; // 8 active consumer warps, 4 active producer warps (default), and a 4-stage pipeline
    static constexpr int PRODUCER_BARRIER_ARRIVALS=1, CONSUMER_BARRIER_ARRIVALS=2; // Producers need to arrive just once, and each consumer wargroups arrives.
    __device__ static inline void common_setup(common_setup_args<layout> args) {
        args.num_iters = args.task_iter == 0 ? args.globals.A.cols/64 : -1; // Tell the template we have a single task of (reduce dim) / 64 tiles to handle.
    }
    struct producer {
        __device__ static void setup(producer_setup_args<layout> args) {
            warpgroup::decrease_registers<40>(); // decrease registers for producers, to leave more for the consumers.
        }
        __device__ static void load(producer_load_args<layout> args) { // Template waits for the input block to be ready to write before launching
            if(warpgroup::warpid() == 0) { // We only actually need one warp (in fact, one thread) to tell TMA to go launch loads
                tma::expect(args.inputs_arrived, args.input); // Tell the mbarrier sempahore how many bytes to expect (inferred from the input struct type)
                for(int i = 0; i < 2; i++) { // Load the A tiles -- one per consumer wargroup -- for this input phase. Each is 64x64, strided vertically.
                    tma::load_async(args.input.a[i], args.globals.A, {blockIdx.x*2+i, args.iter}, args.inputs_arrived);
                }
                // Load the B tile for this input phase (just one 64x256 tile, shared by all consumer wargroups)
                tma::load_async(args.input.b, args.globals.B, {args.iter, blockIdx.y}, args.inputs_arrived);
            }
        }
    };
```

- **核心要点**：
  - **Warp 角色特化与寄存器让渡**：配备 8 个活跃 Consumer Warp（2 个 Warpgroup）与默认 4 个 Producer Warp（1 个 Warpgroup），以及 4 级输入环形流水线（`INPUT_PIPE_STAGES=4`）。Producer 调用 `warpgroup::decrease_registers<40>()` 缩减寄存器占用，把宝贵的寄存器资源留给 Consumer；
  - **单 Warp/单线程触发 TMA**：仅需 `warpid() == 0` 即可调用 `tma::expect`（自动按 `input_block` 结构体字节数设置 `mbarrier` 期望值），随后异步发射两块 `A` Tile 与一块共享 `B` Tile 的 `tma::load_async`；模板框架会在启动 `load` 前自动等待目标共享内存槽位就绪。

### Slide 40 · ThunderKittens 矩阵乘法 Step 3：实现 Consumer 计算与写回

![Slide 40：TK Matmul 第三步——Consumer 寄存器扩容、异步 MMA 计算与重排写回](/assets/slides/lec11/slide-40.jpg)

第三步编写 Consumer 的初始化、异步张量乘累加与收尾写回逻辑：

```cpp
    struct consumer {
        __device__ static void setup(consumer_setup_args<layout> args) {
            warpgroup::increase_registers<232>(); // increase registers for consumers
            zero(args.state.accum); // zero the matrix accumulators
        }
        __device__ static void compute(consumer_compute_args<layout> args) { // Template waits for input block to be ready to use first
            warpgroup::mma_AB(args.state.accum, args.input.a[warpgroup::groupid()], args.input.b);
            warpgroup::mma_async_wait();
            if(warpgroup::laneid() == 0) arrive(args.inputs_finished); // A single thread marks that the memory is now finished.
        }
        __device__ static void finish(consumer_finish_args<layout> args) {
            int wg = warpgroup::groupid(); // Which consumer warpgroup worker am I?
            warpgroup::store(args.finish.c[wg], args.state.accum);
            warpgroup::sync(); // storing to shared memory first reorganizes for better coalescing to HBM
            warpgroup::store(args.globals.C, args.finish.c[wg], args.state.accum, {blockIdx.x*2+wg, blockIdx.y});
        }
    };
};
```

- **核心要点**：
  - **高配额寄存器与零初始化**：`warpgroup::increase_registers<232>()` 为每个 Consumer 线程扩容至 232 个寄存器，`zero(args.state.accum)` 清零累加器；
  - **异步矩阵乘与单线程释放屏障**：模板自动等待输入块抵达后再进入 `compute`；`warpgroup::mma_AB` 发射 Warpgroup 级矩阵乘累加，`mma_async_wait()` 等待完成，随后仅需每个 Warpgroup 的 0 号通道（`laneid() == 0`）调用 `arrive(args.inputs_finished)` 通知 Producer 该共享内存槽位已消费完毕；
  - **经由共享内存重排实现合并写回**：在 `finish` 阶段，先将寄存器累加结果存入 `args.finish.c[wg]` 并调用 `warpgroup::sync()` 完成布局重排，从而在写回 HBM 全局内存 `args.globals.C` 时实现最佳的合并访存（coalescing）。

### Slide 41 · ThunderKittens 矩阵乘法实测性能

![Slide 41：ThunderKittens vs cuBLAS 方阵乘法 TFLOPs/s 性能实测柱状图](/assets/slides/lec11/slide-41.jpg)

柱状图对比了在方阵乘法（$M = N = K$）基准上，**CuBLAS**（橙柱）与仅用上述数十行代码写就的 **ThunderKittens**（青柱）的实测计算速率（纵轴：Speed, TFLOPs/s；横轴：矩阵边长 Size）：

| 矩阵规模（$M = N = K$） | CuBLAS（TFLOPs/s） | ThunderKittens（TFLOPs/s） | 性能对比 |
| :---: | :---: | :---: | :--- |
| **1024** | `176` | **`247`** | ThunderKittens 领先约 $40.3\%$ |
| **2048** | `562` | **`658`** | ThunderKittens 领先约 $17.1\%$ |
| **4096** | `757` | **`771`** | ThunderKittens 小幅领先 $1.8\%$ |
| **8192** | **`855`** | `810` | 达到 CuBLAS 的 $94.7\%$ |
| **16384** | **`804`** | `793` | 达到 CuBLAS 的 $98.6\%$ |

实验结果表明，ThunderKittens 极大降低了 H100 异步编程复杂度，同时在中小尺寸上显著反超 CuBLAS，在超大尺寸上几乎追平官方极致汇编调优库。

---

## 四、可重构数据流架构（RDA）与 SambaNova SN40L 元流水线（Slides 42–54）

### Slide 42 · 核心追问：能否用更简单的编程模型获得异步性？

![Slide 42：追问——能否用更简单的以数据为中心的编程模型获得异步性](/assets/slides/lec11/slide-42.jpg)

即便借助 ThunderKittens，开发者仍须显式处理寄存器配额分配、Warpgroup 角色划分、环形缓冲级数与屏障同步语义。讲义在此提出根本性的架构追问：

- **我们能否在享受极致异步性的同时，拥有一个更简洁的编程模型？**（Can we have asynchrony with a simpler programming model?）
- **提示**（Hint）：**转向以数据为中心的视角**（Take a data-centric view）。

### Slide 43 · 回顾：AI 模型本质上就是数据流图

![Slide 43：多模态 AI 应用对应的数据流计算图](/assets/slides/lec11/slide-43.jpg)

上方展示了机器翻译、医疗影像诊断与工业机械臂控制三大领域的 AI 应用，三者汇聚到底部同一张抽象结构——**AI 模型本质上就是数据流图**（Recall: AI Models are Dataflow Graphs）：

- 图中计算流依次为：`Sample` 与第一组 `Weights` 共同进入 `GEMM 1` $\to$ `Pool` $\to$ 与第二组 `Weights` 共同进入 `GEMM 2` $\to$ `SoftMax` $\to$ `Sum`（同时 `Pool` 的输出经由一条残差旁路直接汇入末端的 `Sum` 节点）。

### Slide 44 · 从 AI 模型到可重构数据流架构（Plasticine）

![Slide 44：PyTorch 计算图到数据流并行模式与 Plasticine 硬件阵列的映射](/assets/slides/lec11/slide-44.jpg)

本页展示了从高层神经网络直接映射到空间可重构硬件的完整三步演进（AI Models $\Rightarrow$ Dataflow Architecture）：

1. **AI Models**（左侧）：使用 **PyTorch** 等框架构建的神经网络计算图；
2. **Dataflow graph：GEMM + Parallel Patterns**（中间）：将计算图分解为稠密矩阵乘法（`GEMM`）与经典数据并行模式（`map`、`filter`、`reduce`）构成的数据流图；
3. **Plasticine 可重构数据流架构**（右侧，Reconfigurable Dataflow Architecture，Prabhakar, Zhang, et al., ISCA 2017）：由三类模块呈二维棋盘格互连构成空间执行阵列：
   - **PCU**（Pattern Compute Unit，橙色）：模式计算单元，执行并行算术流水线；
   - **PMU**（Pattern Memory Unit，深蓝色）：模式存储单元，提供高带宽片上可配置缓冲；
   - **S**（Switch，灰色）：网格互连开关，直接在 PCU 与 PMU 之间路由流式数据。

### Slide 45 · 流式数据流天然实现算子融合

![Slide 45：Attention 算法在 RDA 上的流式数据流与粗粒度流水线映射](/assets/slides/lec11/slide-45.jpg)

核心论断：**流式数据流 $\Longrightarrow$ 算子融合**（Streaming Dataflow $\Rightarrow$ Kernel Fusion）：

- **顶部——Attention 算法数据流**（Attention Algorithm）：`Query`、`Key`、`Value` 输入后，经由矩阵乘 `X` $\to$ `Mask` $\to$ `Softmax` $\to$ `Dropout` $\to$ 矩阵乘 `X` 产出最终输出 `O`，各算子之间以 `SSxSS`（序列长度 $\times$ 序列长度）中间张量串联；
- **底部——Attention 算法在 RDA 上的空间映射**（Attention Algorithm on RDA）：整条算子链被一次性空间展开在不同的 PCU/PMU 功能群组中（如左侧 `Sample 5` 所在的橙色矩阵乘区、下方青蓝色 `Sample 4` 所在的 `Mask` 区、中部橙色 `Sample 3` 所在的 `Softmax` 区、深灰 `Sample 2` 所在的 `Dropout` 区，以及右上浅灰 `Sample 1` 所在的输出投影区）。
- **粗粒度流水线化**（Coarse-grained pipelining）：5 个不同样本（`Sample 1` 至 `Sample 5`）在同一时刻并发驻留在芯片上不同阶段的计算群组中，中间数据直接通过片上开关流向下一级算子而无需落盘片外内存。

### Slide 46 · 可重构数据流架构 vs 理想 AI 加速器

![Slide 46：RDA 消除取指译码并实现全线极致异步，全面契合理想加速器](/assets/slides/lec11/slide-46.jpg)

左侧 RDA 阵列图（含边界 `AG` 地址生成单元、片上 `S` 开关、`PMU` 与 `PCU`）用三个蓝色循环箭头标注出芯片内部同时独立运转的三大异步环路——**Compute**（PCU 计算）、**Memory**（PMU 访存）与 **Communication**（AG/Switch 通信）；右侧列出理想加速器的全部五大特征：

| 理想特性（Feature） | 为何关键（Why?） |
| :--- | :--- |
| **分块张量**（Tiled tensors，如 $16 \times 16,\ 32 \times 32$） | 最大化 GEMM TFLOPS，低指令开销（Max TFLOPS on GEMM; Low instr. overhead） |
| **异步计算**（Asynchronous compute） | 重叠计算与内存访问（Overlap compute and memory access） |
| **异步内存访问**（Asynchronous memory access） | 重叠计算与内存访问（Overlap compute and memory access） |
| **异步片间通信**（Asynchronous chip-to-chip communication） | 重叠计算、访存与通信（Overlap compute, memory and communication） |
| **计算单元间直连通信**（Compute unit to compute unit comm.） | 算子融合与流水线化、流式数据流（Fusion and pipelining; Streaming Dataflow） |

底部点出 RDA 相对指令驱动架构的两大本质优势：

- **无指令执行 $\Longrightarrow$ 零取指/译码开销**（No instructions $\Rightarrow$ No instruction fetch/decode overhead）；
- **极致异步性：不存在顺序指令执行束缚**（Extreme asynchrony: no sequential instruction execution）。

### Slide 47 · SambaNova SN40L RDU 硬件架构与核心规格

![Slide 47：SambaNova SN40L RDU 硬件芯片照片、微架构图与核心规格](/assets/slides/lec11/slide-47.jpg)

**SambaNova SN40L RDU**（Reconfigurable Dataflow Unit）将可重构数据流架构带入商业化大规模部署：

- **芯片核心参数**（左侧实物图下方）：
  - **1,040 个 PCU 与 PMU**；
  - **638 TFLOPS**（BF16）；
  - **520 MB 片上 SRAM**（on-chip SRAM）；
  - **64 GB HBM**；
  - **1.5 TB DDR**。
- **四大硬件构建模块**（右侧微架构拓扑图展示成对排布的蓝色 `PMU` + 浅橙 `PCU`、周围环绕的绿色网格交换机 `S`，以及分布于阵列左右两侧的紫色 `AGCU`）：
  - **PCU**（Pattern Compute Unit）：支持脉动阵列计算与 SIMD 计算（$16 \times 8$ BF16）；
  - **PMU**（Pattern Memory Unit）：单单元容量 **0.5 MB**，具备极高的地址生成灵活性与片上访问带宽；
  - **S**（Mesh switches）：网格交换开关，提供高灵活性、高带宽的片上互连网络；
  - **AGCU**（Address Generator and Coalescing Unit）：地址生成与合并访存单元，作为通往片外内存与 I/O 的门户（Portal to off-chip memory and IO）。

### Slide 48 · 基于数据并行模式的数据流编程

![Slide 48：基于可组合数据并行模式的 Softmax 编译与空间布局布线流程](/assets/slides/lec11/slide-48.jpg)

在数据流编程模型中，开发者无需操心底层线程与寄存器，而是通过高层函数式数据并行模式组合算法。图中以**简化版 Softmax**（SIMPLIFIED SOFTMAX）为例展示完整编译流程：

$$\text{Softmax}(x_i) = \frac{\exp(x_i)}{\sum_j \exp(x_j)}$$

1. **模式计算图表达**：输入向量 `x` $\to$ `Map(exp)` 生成中间向量 `m` $\to$ `Reduce(+)` 归约求和得到标量 `r` $\to$ `Zip(/)` 将 `m` 与 `r` 逐元素相除输出向量 `o`；
2. **分块、并行化与元流水线变换**（Tiling / Parallelization / Metapipelining）：将向量 `x`、`m`、`o` 切分为多段片上缓冲块，并插入级间缓冲以流水化执行；
3. **布局布线与代码生成**（Place & Route / Codegen）：如右侧芯片局部拓扑所示，编译器自动将 `x`、`m`、`o` 映射到对应 `PMU`，将 `exp`、`+`、`/` 映射到对应 `PCU`，并配置周围绿色 `S` 交换机形成片上直连路由。

- **两大核心特征**（底部要点）：
  - **可组合计算原语**（Composable Compute Primitives）：`MM`、`Map`、`Zip`、`Reduce`、`Gather`、`Scatter` 等；
  - **灵活的时空调度 $\Longrightarrow$ 空间执行**（Flexible scheduling in space and time $\Rightarrow$ spatial execution）。

### Slide 49 · 元流水线（Metapipelining）核心机制

![Slide 49：Metapipelining 分层粗粒度流水线与双缓冲机制解析](/assets/slides/lec11/slide-49.jpg)

**元流水线**（Metapipelining）是将高层循环转化为空间流式硬件并发的关键技术：

- **层次化粗粒度流水线：“流水线中的流水线”**（Hierarchical coarse-grained pipeline: A "pipeline of pipelines"）
  - 充分挖掘**嵌套循环并行性**（Exploits nested-loop parallelism）。
- **将并行模式（循环）转换为流式流水线**（Convert parallel pattern (loop) into a streaming pipeline）
  - 在循环体内部插入多个流水级（Insert pipe stages in the body of the loop）；
  - 各流水级并行执行（Pipe stages execute in parallel）；
  - 重叠执行多个不同的循环迭代（Overlap execution of multiple loop iterations）。
- **流水级之间的中间数据存放在双缓冲中**（Intermediate data between stages stored in double buffers）
  - 能够平滑吸收执行耗时不均的各个流水级（Handles imbalanced stages with varying execution times）。
- **与分块和算子融合协同工作**（Tiling and fusion）
  - 与分块（Tiling）契合度极高（Works well with tiling）；
  - 级间缓冲区可用于透明改变数据访问模式，例如原地实现**数据转置**（Buffers can be used to change access pattern, e.g. transpose data）；
  - **当传统算子融合无法奏效时，元流水线依然能够正常工作**（Metapipelining can work when fusion does not）。

### Slide 50 · 元流水线直觉：高斯判别分析（GDA）4 级流水线

![Slide 50：高斯判别分析（GDA）代码的单缓冲串行 vs 四级双缓冲 Metapipeline 对比](/assets/slides/lec11/slide-50.jpg)

以**高斯判别分析**（Gaussian Discriminant Analysis, GDA）的嵌套 `map` 代码建立对元流水线的直观认识：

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

右侧两栏硬件映射图（橙框 = `PCU`，蓝框 = `PMU`）将循环体划分为 4 个粗粒度流水级——`Pipe1`（`AGCU` 切片读取 `row`）、`Pipe2`（`PCU` 执行减法 `-` 产出 `diff`）、`Pipe3`（`PCU` 执行外积乘法 `*` 产出 `vprod`）与 `Pipe4`（`AGCU` 写回 `vprod`）：

- **中间栏（单缓冲）**：`row`、`diff`、`vprod` 各自仅分配单个 PMU 缓冲槽，因此一次只能容纳一个外层迭代（$r=1$ 完成后才轮到 $r=2$），各级硬件被迫交替等待；
- **最右栏（Metapipeline – 4 stages，双缓冲）**：将 `row`、`diff`、`vprod` 的片上 PMU 扩展为**双缓冲**（图中每组蓝框内出现两个并排深灰槽位），使多轮外层迭代（$r = 1, 2, 3, 4, 5$）得以在 4 个流水级之间同时推进、互不阻塞。

### Slide 51 · SambaNova 矩阵乘法元流水线代码实现

![Slide 51：Matmul Metapipeline 完整 C++ 实现代码](/assets/slides/lec11/slide-51.jpg)

在 SambaNova 编程模型中，实现高性能分块异步矩阵乘法仅需如下简洁的两层嵌套 `METAPIPE` 代码（对比 Slides 38–40 的底层 CUDA/ThunderKittens 显式屏障控制，抽象层级大幅简化）：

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

### Slide 52 · Matmul Metapipe 逻辑数据流与分块几何

![Slide 52：Matmul Metapipe 嵌套伪代码、矩阵分块与片内外数据流结构图](/assets/slides/lec11/slide-52.jpg)

本页将 Slide 51 的代码提炼为嵌套伪代码、矩阵分块几何图与片内外数据流图三视图对照：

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

- **矩阵分块几何**（左下）：外层 `METAPIPE(M, MM)` 每次从矩阵 `A` 取出一块 $MM \times K$ 的横向条带；内层 `METAPIPE(N, NN)` 每次从矩阵 `B` 取出一块 $K \times NN$ 的纵向条带，相乘得出输出矩阵 `C` 中 $MM \times NN$ 的子块；
- **片内外逻辑数据流**（右侧，深蓝 = **Off-chip Buffer** 片外缓冲，浅蓝 = **On-chip Buffer** 片上缓冲）：
  - 外层浅橙色区域对应 `METAPIPE(M, MM)`，包含 `A -> LOAD_TILE -> a_tile` 以及整个内层浅灰色区域；
  - 内层浅灰色区域对应 `METAPIPE(N, NN)`，包含 `B -> LOAD_TILE -> b_tile`、`MAT_MUL(a_tile, b_tile)`、`c_tile` 与 `STORE_TILE -> C`。外层与内层自动构成跨层级双缓冲流水重叠。

### Slide 53 · Matmul Metapipe 到 SN40L 物理硬件的空间映射

![Slide 53：Matmul Metapipe 到 AGCU、PMU 与 4 个并行 PCU 的硬件映射](/assets/slides/lec11/slide-53.jpg)

编译器将 Slide 52 的逻辑数据流图直接映射到 SN40L 的物理硬件资源上（右侧映射图）：

- **片外访存门户（3 个 `AGCU`）**：分别承接从片外 `A` 加载 `a_tile`、从片外 `B` 加载 `b_tile` 以及将 `c_tile` 写回片外 `C` 的合并访存；
- **片上双缓冲（3 组 `PMU`）**：分别为 `a_tile PMU`、`b_tile PMU` 与 `c_tile PMU`，由编译器自动配置双缓冲以解耦加载、计算与写回；
- **算力并行展开（4 个 `PCU`）**：根据 `row_par = 4`，单个 `MAT_MUL` 节点被空间展开为 **4 个并行工作的 PCU**，共享来自 `a_tile PMU` 和 `b_tile PMU` 的数据流，计算结果汇聚至 `c_tile PMU` 后由下游 `AGCU` 异步写回 `C`。

### Slide 54 · FlashAttention 元流水线：无锁令牌控制流式数据流

![Slide 54：FlashAttention 在 RDU 上的空间映射与 Tile 0-4 级联元流水线](/assets/slides/lec11/slide-54.jpg)

本页全景展示了如何在 RDU 上将完整的 **FlashAttention** 编译为空间元流水线：

- **算法分块与计算链路**（顶部）：输入 $Q \in \mathbb{R}^{N \times d}$、$K \in \mathbb{R}^{N \times d}$、$V \in \mathbb{R}^{N \times d}$，将 $N \times N$ 注意力矩阵 $A = QK^T$ 划分为 $4 \times 4$ 共 16 个分块（`Tile 0` 至 `Tile 15`），依次经过 `Attention Matrix`（$A = QK^T$）$\to$ `Mask`（$A = \text{mask}(A)$）$\to$ `Softmax`（$A = \text{sm}(A)$）$\to$ `Dropout`（$A = \text{do}(A)$）$\to$ 乘以 $V$ 得到最终输出 $O = AV \in \mathbb{R}^{N \times d}$。
- **芯片空间布局与无锁令牌路由**（左下）：芯片网格划分为五个专用空间区域——`QK^T`（浅橙）、`Mask`（浅蓝）、`Softmax`（浅绿）、`Dropout`（淡灰蓝）与 `x V`（浅红），每个区域由若干 `PCU` 与 `PMU` 组成，且可在芯片其余空间复制多份实例并发处理不同注意力头或批次。各 Tile 沿着红色片上路由接力前进：**基于令牌控制的数据流执行 $\Longrightarrow$ 无需基于锁的同步开销**（Dataflow execution with token control $\Rightarrow$ no lock-based synchronization）。
- **时空流水线甘特图**（右下）：黄色垂直高亮带清晰显示，在稳态下的同一时刻，`Tile 0` 处于 `x V`、`Tile 1` 处于 `Dropout`、`Tile 2` 处于 `Softmax`、`Tile 3` 处于 `Mask`、`Tile 4` 处于 `QK^T`，相邻阶段间以 `PMU` 双缓冲衔接——由此印证核心等式：**MetaPipeline = Streaming Dataflow**（元流水线即流式数据流）。

---

## 五、Llama 3.1 8B 端到端算子融合、通信重叠与全讲总结（Slides 55–60）

### Slide 55 · Llama 3.1 8B 全网架构与单层 Decoder 算子图

![Slide 55：Llama 3.1 8B 整网拓扑与单层 Decoder 详细算子图](/assets/slides/lec11/slide-55.jpg)

本页展开 **Llama 3.1 8B** 的完整前向计算图，为后续 GPU 与 RDU 算子融合对比建立基准：

- **顶层网络结构**：`Embedding` $\to$ 连续 32 个解码器层（`Decoder 0`、`Decoder 1`、`Decoder 2` $\cdots$ `Decoder 31`）$\to$ `Classifier` $\to$ `Sampling`。
- **单层 Decoder 内部算子数据流**（输入 $x_{d-1}$，输出 $x_d$）：
  1. **自注意力子层**：输入经 `RMS Norm` 后分三路执行 `Q GEMM`（权重 $W_q$）、`K GEMM`（权重 $W_k$）$\to$ `transpose`、`V GEMM`（权重 $W_v$）；随后依次执行 `QK matmul` $\to$ `Scale Maskfill` $\to$ `Softmax` $\to$ `PV matmul` $\to$ `O GEMM`（权重 $W_o$）$\to$ `All Reduce`；
  2. **前馈 MLP 子层**：接续 `RMS Norm`（同时引出一条残差跨接连线直达末端 `Add`），分两路执行 `Gate GEMM`（权重 $W_{\text{gate}}$）$\to$ `SiLU` 与 `Up GEMM`（权重 $W_{\text{up}}$），两者在 `Mul` 汇合，经 `Down GEMM`（权重 $W_{\text{down}}$）与残差 `Add`，最后经 `All Reduce` 输出 $x_d$。

### Slide 56 · GPU 上受限的算子融合（Llama 3.1 8B + TensorRT-LLM）

![Slide 56：TensorRT-LLM 在 GPU 上将单个 Decoder 切分为 K1 至 K10 十个独立 Kernel](/assets/slides/lec11/slide-56.jpg)

在 GPU 上使用高度优化的 **TensorRT-LLM** 执行 Llama 3.1 8B 时，即便注意力核心已融合为 FlashAttention（`K3`），**单个 Decoder 层仍然被迫切分为 `K1` 至 `K10` 共 10 个独立 Kernel**：

- `K1`：`RMS Norm`
- `K2`：`Q / K / V GEMM`
- `K3`：`FlashAttention`（含 `transpose`、`QK matmul`、`Scale Maskfill`、`Softmax`、`PV matmul`）
- `K4`：`O GEMM`
- `K5`：`All Reduce`
- `K6`：`RMS Norm`
- `K7`：`Gate / Up GEMM`
- `K8`：`SiLU` + `Mul`
- `K9`：`Down GEMM` + 残差 `Add`
- `K10`：`All Reduce`

- **三大性能制约**（图中红字标出）：
  - **低算子融合度**（**Low** kernel fusion）；
  - **低数据局部性**（**Low** data locality，每个 Kernel 边界都要经 HBM 落地中转）；
  - **高昂的启动与同步开销**（**High** Launch and Synchronization Overheads）。

### Slide 57 · RDU 将整层 Decoder 融合为单个 Kernel（`K0`）

![Slide 57：SambaNova SN40L RDU 将整层 Decoder 融合成单一 Kernel K0](/assets/slides/lec11/slide-57.jpg)

凭借激进的算子融合策略（Llama3.1 8B with aggressive kernel fusion），**RDU 将整个 Decoder 层（包括全部 GEMM、Attention、SwiGLU 以及两次 AllReduce）融合为单一 Kernel `K0`**（RDU Fuses Entire Decoder into One Kernel!）：

- **$5\times$ 片上 SRAM 容量优势**（5x SRAM Advantage）：
  - **SN40L 拥有 520 MB 片上 SRAM，对比 H100 仅 100 MB**（SN40L: 520MB vs. H100: 100MB）；
  - **数据流融合彻底消除了 GB 级别的片外中间结果读写流量**（Dataflow fusion eliminates GBs of off-chip intermediate result traffic）。
- **三大核心收益**（图中绿字标出）：
  - **极高算子融合度**：每个 Decoder 仅需 1 次 Kernel 调用（**High** kernel fusion: One kernel call per decoder）$\Longrightarrow$
  - **极高数据局部性**（**High** data locality）；
  - **零额外 Kernel 启动开销**（**Zero** Kernel extra launch overheads）。

### Slide 58 · Kernel Loop：跨多层单次启动与 HBM 带宽利用率实测

![Slide 58：Kernel Loop 跨多层融合与 8xH100 vs SN40L-16 的 HBM 带宽利用率实测对比](/assets/slides/lec11/slide-58.jpg)

在单层融合为 `K0` 的基础上，SN40L 进一步引入 **Kernel Loop** 机制，在片上连续循环迭代执行全部 Decoder 层：

- **异步访存与计算深度重叠**（Asynchronous memory and compute）：
  - LLM 推理性能受限于 HBM 带宽（HBM BW limits inference performance）；
  - 将权重加载（Weight Load）与计算（Compute）完全重叠（Completely overlap weight load and compute）；
  - 让 HBM 带宽每时每刻都处于满载工作状态（Keep HBM busy all the time）。
- **单次 Kernel 调用覆盖所有 Decoder 层**（One kernel call for all decoders）：
  - 如图左下时间线对比所示：独立执行 `1 Decoder` 需要经历 `Launch Overhead -> Weight Load -> Compute -> Sync`；而在 `Kernel Loop` 下连续执行 `5 Decoders` 时，首尾仅需 1 次 `Launch Overhead` 与 1 次 `Sync`，中间 5 段 `Weight Load` 紧挨排列填满 HBM 总线，每层的 `Compute`（下方亮绿条）与下一层的 `Weight Load` 完全重叠！
  - **RDU 每生成一个 Token 仅需 3 次 Kernel 调用**（3 calls per token on RDU）；
  - **GPU 每生成一个 Token 约需 800 次 Kernel 调用**（~800 calls per token on GPU）；
  - **Kernel 调用次数减少超过 $100\times$**（100x fewer kernel calls）。
- **右下角实测柱状图——HBM 带宽利用率对比**（`% HBM bandwidth utilized`，越高越好）：

| 工作负载配置 | 8xH100（绿柱） | SN40L-16（橙柱） |
| :--- | :---: | :---: |
| **Llama3.1-8B-4K-BS1** | `20%` | **`72%`** |
| **Llama3.1-8B-4K-BS8** | `19%` | **`63%`** |
| **Llama3.1-70B-4K-BS1** | `48%` | **`88%`** |
| **Llama3.1-70B-4K-BS8** | `44%` | **`82%`** |

### Slide 59 · 数据流带来极致性能：计算、访存与片间通信三重重叠

![Slide 59：计算/访存/AllReduce 三重重叠与 H100 vs SN40L 吞吐及延迟分解实测](/assets/slides/lec11/slide-59.jpg)

主标题：**数据流 $\Longrightarrow$ 高性能**（Dataflow $\Rightarrow$ High Performance）。在多芯片分布式推理下，数据流架构实现了**计算、访存与片间通信的三重重叠**（Overlap compute, memory access, chip-to-chip communication）：

- **将 AllReduce 与权重加载及计算完全重叠**（Fully overlap allreduce with weight load and compute）；
- **AllReduce 在片上直连通道中流式执行，不消耗任何 HBM 容量或 HBM 带宽**（Allreduce does not consume HBM capacity or bandwidth）。

右侧两张实测对比图展示了端到端吞吐与延迟构成：

- **上方柱状图——生成吞吐率**（Tokens / s，越高越好）：
  - `2x H100`：`205` Tokens/s；
  - `4x H100`：`265` Tokens/s；
  - `8x H100`：`293` Tokens/s；
  - `SN40L-8`：`584` Tokens/s；
  - `SN40L-16`：**`1140`** Tokens/s。
- **下方堆叠柱状图——单输出 Token 延迟分解**（Time per Output Token, us，越低越好；图例包含 `Non-decoder ops`、`AllReduce`、`RMSNorm, SiLU, Mul`、`Fused Decoder`、`SDPA`、`GEMMs` 与 `Synchronization`）：
  - `2xH100`：**`4462.4` us**（其中 `GEMMs` 占最大比重，其余依次为 `SDPA`、`RMSNorm/SiLU/Mul`、`AllReduce` 与 `Non-decoder ops`）；
  - `4xH100`：**`3353.6` us**；
  - `8xH100`：**`2863.5` us**（尽管多卡并行进一步压低了 `GEMMs` 时间，但 `AllReduce` 与 `Non-decoder ops` 成为显著瓶颈，导致从 4 卡扩到 8 卡收益大幅衰减）；
  - `SN40L-8`：**`1666.7` us**（绝大部分 Decoder 计算与片间 AllReduce 都被无缝吸收进蓝绿色的 `Fused Decoder` 中，仅剩极小的 `Synchronization` 顶条与 `Non-decoder ops`）。

### Slide 60 · 全讲总结：AI 模型的专用硬件与编程范式

![Slide 60：全讲总结——H100、SN40L 与 1024 颗 TPU v3 超级计算机](/assets/slides/lec11/slide-60.jpg)

本页系统收束全讲核心观点（右侧配图展示 **H100**、**SN40L** 与由 1,024 颗 TPU v3 芯片互联而成的 **TPU supercomputer**）：

1. **面向核心 AI 计算的专用硬件**：高效执行神经网络主导算子（Specialized hardware for executing key AI computations efficiently）；
2. **基于脉动阵列的大型/海量矩阵乘法单元**：将晶体管与能效集中投入矩阵计算（Feature large/many matrix multiply units implemented with systolic arrays）；
3. **定制化/可配置直连数据通路**：直接在处理单元之间搬运中间结果，本质上是通过**芯片上的空间排布来调度计算**（Customized/configurable datapaths to directly move intermediate data values between processing units — schedule computation by laying it out spatially on the chip）；
4. **大容量片上存储**：实现中间激活的高速低延迟片上访问（Large amounts of on-chip storage for fast access to intermediates）；
5. **NVIDIA H100 路线**：拥有强大的异步计算与异步访存机制 $\Longrightarrow$ 带来高度复杂的底层编程，**需要 ThunderKittens 等领域专用语言（DSLs）来驯服复杂性**（H100: Asynchronous compute and memory mechanisms $\Rightarrow$ complex programming; Need ThunderKittens and other DSLs to manage complexity）；
6. **SambaNova SN40L 路线**：采用基于元流水线的数据流编程模型 $\Longrightarrow$ 为程序员提供更简洁的表达方式，但**背后依赖高度精密复杂的编译器**将数据流图自动优化并映射到空间数据流硬件（SN40L: Dataflow model with metapipelining $\Rightarrow$ simpler programming model; Sophisticated compiler to optimize and map to dataflow hardware）；
7. **高性能的共同底线**：**最小化同步开销**是在任何专用 AI 硬件上释放峰值性能的必备条件（Minimizing synchronization overheads required for high performance）。
