本讲（Stanford CS149 Fall 2025 Lecture 11：*Programming Specialized Hardware for AI*）聚焦 AI 专用加速器的硬件演进与编程模型变革。随着通用处理器能效触顶，AI 芯片纷纷引入脉动阵列、大容量片上 SRAM（Shared Memory / TMEM / SBUF / PMU）以及异步 DMA 搬运引擎，导致传统的同步 SIMT 线程级编程逐渐失效。本讲依次深入剖析三大代表性架构与编程栈——**Google TPU 脉动阵列**、**NVIDIA H100/B100 异步张量核与 ThunderKittens Tile DSL**、以及**SambaNova SN40L 可重构数据流架构（RDU）与元流水线（Metapipelining）**，并以 Llama 3.1 8B 端到端算子融合为收束，同时贯通现代 Tile 级编程生态（含 Triton 与 CS149 Asst 4 所用的 AWS Trainium2 NKI）。

## 1. 专用 AI 硬件的动机、能效谱系与异步执行模型（Slides 1–7）

### 1.1 本讲主题与三大代表性架构（Slide 2）

为什么 AI 需要专用硬件？面对高度专用化的芯片，软件工程师又该如何编程？本讲围绕三条工业界主线展开：

1. **Google TPU**：针对高效稠密矩阵乘法（Dense Matrix Multiply）定制的**脉动阵列（Systolic Array）**架构。
2. **NVIDIA H100 与 B100**：引入了高度复杂的**异步计算（Asynchronous Compute）与异步访存（Asynchronous Memory）**硬件机制，直接编写原生 CUDA/PTX 代码门槛极高，需要借助 **ThunderKittens** 等领域专用语言（DSL）进行 Tile 级抽象简化。
3. **SambaNova SN40L**：以数据为中心的**可重构数据流架构（Dataflow Architecture）**，采用分块（Tiling）、流式传输（Streaming）与**元流水线（Metapipelining）**作为核心编程模型。

### 1.2 回顾：能效与可编程性的根本权衡（Slide 3）

在处理器体系结构谱系中（图示设计归功于 Pat Hanrahan），硬件能效与编程易用性之间存在根深蒂固的反比关系——**可编程性必然引入取指、译码、调度与动态控制开销，从而降低能效（Programmability adds overhead $\Rightarrow$ reduces efficiency）**：

| 硬件类别 | 相对能效（以节能 CPU 为基准） | 可编程性与工程成本特征 | 典型应用场景 |
| :--- | :--- | :--- | :--- |
| **节能优化 CPU（Energy-optimized CPU）** | $1\times$（基准） | **最易于编程**，通用控制流与完整生态 | 通用计算、控制密集型逻辑 |
| **面向吞吐的处理器（GPU）** | $\sim 10\times$ 更高效 | 较易编程（CUDA / OpenCL / DSL），兼顾通用并行与张量计算 | 图形渲染、科学计算、AI 训练与推理 |
| **领域专用加速器（Domain Specific Accelerator, DSA）** | $\sim 20\times$ 更高效 | 依赖特定领域 DSL（如 DNN 计算图、NKI/Pallas）提供**受限范围的可编程性** | Google TPU、AWS Trainium 等 AI 加速器 |
| **可编程 DSP / FPGA（可重构逻辑）** | FPGA 约 $\sim 50\times$？（学界与工业界尚无定论） | **难以编程**（如何降低 FPGA 编程门槛仍是活跃研究方向） | 通信基带、硬件原型验证、定制流处理 |
| **专用集成电路（ASIC）** | $\sim 100\text{–}1000\times$ 更高效 | **不可编程**，且设计、验证与流片成本高达数千万至上亿美元 | 视频编解码、音频回放、相机 RAW 图像管线、未来固化神经网络 |

### 1.3 同步阻塞执行 vs 异步非阻塞执行（Slides 4–5）

专用 AI 加速器能否打满算力，核心取决于能否打破**同步（阻塞）执行**的串行等待：

- **同步（Blocking）执行（Slide 4）**：后续操作必须等待前序操作完全结束后才能启动。例如在第 0 轮迭代的加载（`LD0`）、算术运算（`AO0`）和写回（`ST0`）全部依次完成后，才能开始第 1 轮迭代的 `LD1`、`AO1`、`ST1`，再接着执行第 2 轮 `LD2`、`AO2`、`ST2`。访存引擎与计算引擎在绝大部分时间相互空等。
- **异步（Nonblocking）执行（Slide 5）**：在前序操作尚未完成时即提前启动后续操作，使不同迭代的异步加载（`LD_a0`, `LD_a1`, `LD_a2`）、异步算术运算（`AO_a0`, `AO_a1`, `AO_a2`）与异步写回（`ST_a0`, `ST_a1`, `ST_a2`）在时间轴上高度重叠。实现异步执行有两条技术路径：
  1. **纯硬件路径**：如现代 CPU 的乱序执行（Out-of-Order Execution），但硬件记分牌与重排序缓冲区代价高昂。
  2. **软硬件协同路径**：硬件提供**异步指令与显式同步原语**（如 DMA/TMA 拷贝、异步 MMA、硬件 Barrier/Token），由编译器或内核程序员显式编排流水线重叠——这正是现代 AI 加速器采用的主流范式。

### 1.4 AI 重塑定制芯片生态（Slides 6–7）

AI 正成为驱动新型计算机体系结构、编译器与系统设计的核心引擎，各大科技公司与芯片厂商纷纷打造定制硅片加速 AI 训练与推理，典型代表包括：

- **Google TPU v3**（脉动阵列 + 大容量片上存储 + 专有 ICI 互联）
- **Apple Neural Engine（ANE）**（端侧高能效矩阵加速引擎）
- **AWS Trainium 2**（NeuronCore-v3 架构，显式 SBUF/PSUM 片上存储与 DMA，亦为 CS149 Asst 4 实验平台）
- **NVIDIA Ampere / Hopper / Blackwell GPU with Tensor Cores**（通用 SIMT 核心深度融合专用张量核）
- **Intel Deep Learning Inference Accelerator**
- **Cerebras Wafer Scale Engine（WSE）**（晶圆级巨型片上计算与存储阵列）
- **SambaNova Cardinal SN10 / SN40L**（可重构数据流架构 RDU）

---

## 2. Google TPU 与脉动阵列体系结构（Slides 8–26）

### 2.1 Google TPU v1 架构与面积占比（Slides 8–9）

Google TPU v1（Jouppi et al., ISCA 2017）展示了极简控制、极致算力密度的经典设计理念：

- **面积比例（Area Proportionality）**：芯片上**算术运算单元（256×256 8-bit 矩阵乘法单元 MXU）占据约 30% 的硅片面积**，而控制逻辑（Control）所占面积微乎其微（对比传统 CPU 上大量面积消耗在分支预测、乱序调度与多级缓存标签上）。
- **粗粒度 CISC 指令集**：TPU 并不以单条标量指令驱动每个乘法器，而是仅提供 5 条核心高层指令（单条指令可驱动数千个周期的块级矩阵运算或 DMA 传输）：
  1. `read host memory`（从主机内存读入激活至片上 Unified Buffer）
  2. `write host memory`（将片上结果写回主机内存）
  3. `read weights`（经由专用权重通道预取权重至 Weight FIFO）
  4. `matrix_multiply / convolve`（在脉动阵列上执行大规模矩阵乘或卷积）
  5. `activate`（在非线性激活单元中执行 ReLU/Sigmoid 等激活与池化）

### 2.2 脉动阵列（Systolic Array）逐周期执行剖析（Slides 10–16）

以一个 $4 \times 4$ 的**权重驻留（Weight-Stationary, WS）**脉动阵列执行矩阵-向量乘法 $y = Wx$ 为例（其中 $W \in \mathbb{R}^{4 \times 4}$，$x \in \mathbb{R}^4$）。阵列由 16 个处理单元（Processing Element, PE）构成二维网格，上方连接 Weights FIFO，底部连接 4 个 32-bit 累加器（Accumulators）：

- **初始化阶段（Slide 10）**：Weights FIFO 将权重矩阵 $W$ 预加载并驻留在 $4 \times 4$ PE 阵列中。具体地，第 $r$ 行、第 $c$ 列的 PE 持有权重 $w_{c,r}$（按列对应输出分量 $y_0, y_1, y_2, y_3$）：
  - 第 0 列（自上而下）：$w_{00}, w_{01}, w_{02}, w_{03}$
  - 第 1 列（自上而下）：$w_{10}, w_{11}, w_{12}, w_{13}$
  - 第 2 列（自上而下）：$w_{20}, w_{21}, w_{22}, w_{23}$
  - 第 3 列（自上而下）：$w_{30}, w_{31}, w_{32}, w_{33}$
- **逐拍波前推进（Slides 11–15）**：输入向量元素 $x_0, x_1, x_2, x_3$ 随周期从阵列左侧按阶梯错拍（skewed）水平向右广播传递，而乘累加得到的**部分和（Partial Sums）**在每个周期自上而下传递给下方相邻 PE：
  - **Cycle 1（Slide 11）**：$x_0$ 进入左上角 $\text{PE}(0,0)$，计算 $x_0 \cdot w_{00}$。
  - **Cycle 2（Slide 12）**：$x_0$ 右移至 $\text{PE}(0,1)$ 计算 $x_0 \cdot w_{10}$；与此同时，部分和 $x_0 \cdot w_{00}$ 下传至 $\text{PE}(1,0)$，而 $x_1$ 从左侧进入 $\text{PE}(1,0)$，完成累加 $x_0 \cdot w_{00} + x_1 \cdot w_{01}$。
  - **Cycle 3（Slide 13）**：$x_0$ 继续右移至 $\text{PE}(0,2)$；$x_1$ 右移至 $\text{PE}(1,1)$，与下传的 $x_0 \cdot w_{10}$ 累加；第 0 列部分和下传至 $\text{PE}(2,0)$ 并与新进入的 $x_2$ 结合。
  - **Cycle 4（Slide 14）**：$x_0$ 抵达第 0 行最右侧，同时第 0 列已累算出 $x_0 w_{00} + x_1 w_{01} + x_2 w_{02}$ 并进入最底行 $\text{PE}(3,0)$，与刚进入的 $x_3$ 相乘累加；第 1 列计算至 $x_0 w_{10} + x_1 w_{11}$；第 2 列计算出 $x_0 w_{20}$。
  - **Cycle 5（Slide 15）**：第 0 列完整内积 $y_0 = x_0 w_{00} + x_1 w_{01} + x_2 w_{02} + x_3 w_{03}$ 流入底部第 0 个 32-bit 累加器！与此同时，第 1 列推进至 $x_0 w_{10} + x_1 w_{11} + x_2 w_{12}$，第 2 列推进至 $x_0 w_{20} + x_1 w_{21}$，第 3 列计算出 $x_0 w_{30}$。此后每拍依次产出 $y_1, y_2, y_3$。
- **推广至矩阵-矩阵乘法 $Y = WX$（Slide 16）**：当输入从单向量 $x$ 扩展为多列矩阵 $X = [x_{0\cdot}, x_{1\cdot}, x_{2\cdot}, x_{3\cdot}]$ 时，不同输入列紧随前一列形成连续的倾斜波前，在阵列被填满后**每个周期全部 16 个 PE 同时执行 MAC 运算**。此时需要特别注意：**底部必须配备多组 $4 \times 32\text{-bit}$ 累加器**，分别用于暂存与累加输出矩阵 $Y$ 的不同列。

### 2.3 脉动阵列三大数据流与 SIMD 对比（Slides 17–18）

根据哪类张量在计算期间固定驻留在 PE 局部寄存器中，脉动阵列的数据流分为三种经典模式（Slide 17）：

| 数据流类型（Dataflow Type） | 每个 PE 中驻留的数据 | 流经 PE 阵列的数据 | 核心优化目标 |
| :--- | :--- | :--- | :--- |
| **权重驻留（Weight-Stationary, WS）** | 权重值（Weights） | 输入激活（Activations）与部分和（Partial Sums） | 最小化权重的重复加载开销（Google TPU 采用） |
| **输出驻留（Output-Stationary, OS）** | 部分和 / 输出（Partial Sums） | 输入激活与权重 | 最小化高精度累加结果的片上搬运开销 |
| **输入驻留（Input-Stationary, IS）** | 输入激活（Input Activations） | 权重与部分和 | 最小化输入激活的重复读取开销 |

将传统向量处理器（SIMD）与脉动阵列进行体系结构级对比（Slide 18）：

| 体系结构特性 | SIMD 向量引擎 | 脉动阵列（Systolic Array） |
| :--- | :--- | :--- |
| **数据流驱动方式** | 控制驱动（Control-driven，依赖指令流逐拍驱动） | 数据驱动（Data-driven，波前自动推进） |
| **局部性（数据复用）** | 有限（依赖显式寄存器/缓存读写） | 兼具**时间局部性与空间局部性**（极高数据复用） |
| **通信模式** | 全局通信（往返中央寄存器文件或共享内存） | **局部近邻通信**（仅与相邻 PE 点对点直连） |
| **控制方式** | 集中式控制（Centralized） | 分布式简化控制（Distributed） |
| **能效与面积效率（$\text{perf/mm}^2,\ \text{perf/Watt}$）** | 较低 | **极高** |

### 2.4 构造更大规模矩阵乘法：分块与片上累加（Slides 19–22）

当待计算矩阵的尺寸大于物理脉动阵列（如仍假设使用 $4 \times 4$ 脉动阵列，计算 $C = A \cdot B$，其中 $A \in \mathbb{R}^{8 \times 8}$、$B \in \mathbb{R}^{8 \times 4096}$、$C \in \mathbb{R}^{8 \times 4096}$，且底部假设拥有 4096 组累加器）时，硬件通过**时空分块（Blocking / Tiling）**将大矩阵拆解为阵列原生尺寸：

1. 将 $A$ 划分为 $2 \times 2$ 个 $4 \times 4$ 子块：$A_{00}, A_{01}, A_{10}, A_{11}$；将 $B$ 按行划分为上下两个 $4 \times 4096$ 条带 $B_0, B_1$；将 $C$ 按行划分为上下两个 $4 \times 4096$ 条带 $C_0, C_1$。
2. **阶段 1（Slide 19）**：装载权重块 $A_{00}$ 至脉动阵列，流式输入 $B_0$（4096 列），将部分结果 $A_{00} B_0$ 写入 4096 组累加器。
3. **阶段 2（Slide 20）**：切换权重块为 $A_{01}$，流式输入 $B_1$，在**同一批 4096 组累加器中原地累加**，得到最终上半输出 $C_0 = A_{00} B_0 + A_{01} B_1$ 并写出。
4. **阶段 3–4（Slides 21–22）**：同理依次装载 $A_{10}$（配合 $B_0$）与 $A_{11}$（配合 $B_1$），原地累加得出下半输出 $C_1 = A_{10} B_0 + A_{11} B_1$。

这种“单次装权重、长流过输入、片上累加器原地规约”的模式极大摊销了权重加载延迟与片外带宽压力。

### 2.5 TPU 能效演进与“硬件彩票”（Slides 23–26）

- **性能功耗比（Slide 23，Jouppi et al., 2017）**：在几何平均（GM）和加权平均（WM）指标下，无论计入整机含宿主 CPU 的总功耗（Total）还是仅计入加速卡增量功耗（Incremental），TPU v1 相对同期 CPU 与 GPU 均展现出数量级的 Performance/Watt 优势。
- **Google TPU 持续演进（Slide 24，Source: The Next Platform）**：从 TPU v1（纯整数推理）演进至 v2/v3/v4/v5p 等多代训练与推理芯片，不断扩大脉动阵列规模、引入 BF16 浮点支持、集成 HBM 与高速 3D Torus 片间互联（ICI）。
- **硬件彩票（Hardware Lottery，Slide 25）**：Sara Hooker 在 *Communications of the ACM* 封面文章中指出：

> “当一项研究想法胜出是因为它契合现有的软件和硬件，而非因为它在普适意义上优于其他替代研究方向时，便发生了‘硬件彩票’现象。” —— Sara Hooker

![Hardware Lottery（硬件彩票）正反馈循环与 Sara Hooker 的定义：左侧展示 CACM 封面及定义，右侧展示四节点正反馈闭环——TPU 稠密矩阵乘法（算术强度 OI ∝ n）促使研究者设计 Transformer 模型，Transformer 统治生态后又反向推动硬件针对矩阵乘法进一步专用化](/assets/images/proghardware_s25.png)

右侧闭环深刻揭示了软硬件协同演进的锁定效应：TPU 擅长高算术强度（$\text{OI} \propto n$）的稠密矩阵乘法（Dense MM） $\to$ 研究者设计出高度依赖稠密 GEMM 的 Transformer 架构 $\to$ Transformer 模型全面主导 AI 生态 $\to$ 芯片厂商将硬件进一步围绕矩阵乘法极致专用化 $\to$ 进一步强化该闭环。

- **专用 AI 硬件核心特征小结（Slide 26）**：
  1. 集成海量算术运算单元（高计算密度）；
  2. 提供定制化/可配置数据通路，在多个粒度上将中间计算值直接在处理单元之间传递（即通过芯片上的**空间布局**来调度计算）；
  3. 配备大容量片上存储（On-chip Storage），确保中间结果的高速低延迟访问。

---

## 3. NVIDIA H100 / B100 异步张量架构与 ThunderKittens DSL（Slides 27–41）

### 3.1 从 Hopper H100 到 Blackwell B100：告别传统 SIMT 编程（Slides 27–29）

传统 CUDA 采用 SIMT 线程级编程，由每个线程独立管理寄存器与访存地址。然而在 H100 与 B100 时代，**几乎全部算力集中在 Tensor Cores 中**，传统寄存器文件带宽已成为瓶颈：

- **Blackwell B100 Tensor Cores 架构变革（Slide 27）**：
  - 寄存器带宽限制了 B100 Tensor Cores 的吞吐供给；
  - 张量数据不再经由通用寄存器流转，而是直接驻留在 **Shared Memory（SMEM）** 与新增的专用片上存储 **Tensor Memory（TMEM）** 中；
  - **单线程即可发起 MMA 指令（Single threads execute MMA $\Rightarrow$ No more warps!）**，彻底打破以往必须整条 Warp（32 线程）或 Warpgroup（128 线程）步调一致协同发起矩阵乘法的限制。
  - 原生编程 B100 Tensor Cores 的典型 PTX 指令流极为繁琐（*“Not your father's CUDA”*）：
    1. 分配 TMEM 与张量描述符：`tcgen05.alloc`；
    2. 利用 **TMA** 异步预取/流式搬运 Tile：`cp.async.bulk.tensor`，并配合 `mbarrier` 异步屏障进行协同；
    3. 批量发起异步矩阵乘累加：`tcgen05.mma` 配合 `tcgen05.commit`；
    4. 内存定序与指令引退：`tcgen05.fence`。

- **Tensor Memory Accelerator（TMA，Slide 28）**：
  - 专为高效块状数据搬运设计的硬件引擎，支持将 Global Memory 中的多维张量区域**异步加载/存储**到 Shared Memory。
  - 通过 **Copy Descriptor** 描述张量形状、步长与边界；**仅需单个线程**发起一次 TMA 操作（如 `cuda::memcpy_async`），硬件即自动接管所有地址生成、越界填充与批量数据搬运，并在拷贝完成后自动触发 Barrier 信号。
  - 对比 A100 的 `LDGSTS` 指令与 H100 的 TMA：TMA 不仅消除了数千条标量地址计算与循环控制指令，还能直接 **Bypass L1 缓存与寄存器文件**，彻底消除不必要的数据中转路径。

- **专用化带来的效率红利与核心术语（Slide 29）**：
  - **Tensor Cores**：专用矩阵乘累加（MMA）计算引擎；
  - **TMA**：专用块状数据搬运单元，消除数千条指令与寻址开销，避免数据经由 L1 和寄存器往返；
  - **Warpgroup**：128 个连续线程（4 个 Warp）构成的 Hopper 张量协同执行单位；
  - **PTX（Parallel Thread Execution）**：NVIDIA 的虚拟指令集架构。

### 3.2 GPU 距离“理想 AI 加速器”还有多远？经济动因与演进史（Slides 30–34）

从理想 AI 加速器的 5 项核心能力来评估现代 NVIDIA GPU（Slide 30）：

| 理想加速器特性 | 为何关键？ | NVIDIA GPU 支持现状 |
| :--- | :--- | :--- |
| **分块张量原生支持**（如 $16\times 16,\ 32\times 32$） | 最大化 GEMM TFLOPS，降低指令发射开销 | ✅ 支持（Tensor Cores） |
| **异步计算** | 实现计算与访存时间重叠 | ✅ 支持（`mma_async` / `tcgen05.mma`） |
| **异步访存** | 实现计算与片外/片上访存重叠 | ✅ 支持（TMA + TMEM） |
| **异步片间通信** | 实现计算、访存与多卡通信三者重叠 | 部分支持（持续演进中） |
| **计算单元间直连通信**（融合与流水化 / 流式数据流） | 实现跨算子算子融合与流式流水线 | ❓ 受限（依赖 Thread Block Cluster 与有限分布式 SMEM） |

**为何高效 GPU Kernel 至关重要（Slides 31–32）？**

- 2025 年 GPU 市场规模极其庞大，NVIDIA 单季度营收已超过 **470 亿美元**；
- 生产级 AI Kernel 常常在价值数亿美元的万卡集群上持续运行数月（大规模预训练与海量推理服务）；
- **FlashAttention 的惨痛教训**：在 A100 上硬件利用率高达 **~70%** 的 FlashAttention-2，直接迁移到异步架构大变的 H100 上后，利用率骤降至 **~35%**；工业界与学界耗费了整整 **2 年**时间才通过重写底层异步流水线（FlashAttention-3）将利用率恢复到 **~65%**。低效 Kernel 意味着数十亿美元算力的白白空转！
- **全部算力都在 Tensor Core 中（Slide 32）**：随着代际演进，Tensor Core 占芯片总峰值算力的比例一路攀升（从 50% $\to$ 89% $\to$ 94% $\to$ 96% $\to$ **98%**），未能映射到 Tensor Core 的非矩阵代码几乎只能触及芯片 $2\%$ 的算力。

**NVIDIA GPU 持续走向高度专用化（Slide 33）**：

| 架构代际 | 核心专用化新增特性 |
| :--- | :--- |
| **V100** | 第一代 Tensor Core |
| **A100** | 第三代 Tensor Core、结构化稀疏（Tensor Core Sparsity）、异步拷贝（Asynchronous Copy / `LDGSTS`）、L2 Cache 驻留控制（L2 Cache Residency） |
| **H100** | 第四代 Tensor Core、Tensor Core 稀疏、**FP8 数据格式**、**Transformer Engine**、**异步执行（TMA / WGMMA）**、分布式共享内存（Distributed SHMEM）、DPX 指令、异步拷贝与 L2 驻留 |
| **B100** | 下一代 Tensor Core（第 5 代 + TMEM）、Tensor Core 稀疏、**第二代 Transformer Engine**、**FP4 数据格式**、硬件解压缩引擎（Decompression Engine） |

硬件日益复杂给程序员提出了严峻挑战，由此催生了一批面向 GPU AI Kernel 的高层 **DSL（Domain-Specific Languages，Slide 34）**，例如 **Mosaic GPU**、**CuTe-DSL（Python 版 CUTLASS）**、**OpenAI Triton** 以及斯坦福提出的 **ThunderKittens**。

### 3.3 榨干 H100 峰值性能与 ThunderKittens 设计哲学（Slides 35–37）

要编写能够让 H100 Tensor Cores 持续忙碌（**$>90\%$ 峰值 TFLOPS**）的高性能 Kernel（Slide 35），必须同时满足三条铁律：
1. 采用 **$16 \times 16$ 的 FP16/BF16 Tile** 作为核心计算粒度，精准匹配 Tensor Core 硬件原语；
2. 绝不让计算单元空闲等待；
3. 借助异步硬件机制实现**访存与计算的完全重叠**。

**ThunderKittens（Ben Spector et al.，Slide 36）** 是一个轻量级嵌入式 CUDA C++ 模板库 DSL，围绕三大设计原则构建：

1. **设计原则 #1：将 $16 \times 16$ Tile 作为一等基础数据类型**——ThunderKittens 自动管理底层复杂的 Swizzle 内存布局，并提供完备的基础张量操作。
2. **设计原则 #2：无处不在的异步性（Asynchrony, everywhere）**——向上封装默认流水线，同时向追求极限性能的专家暴露异步原语。
3. **设计原则 #3：高层 GPU 协同模式**——内建**生产者-消费者（Producer-Consumer）**模板化执行框架。

其核心抽象包含四大模板化数据类型与四类操作：
- **模板化数据类型**：
  - Register Tiles（寄存器文件上的 2D 张量：指定高度、宽度与布局）
  - Register Vectors（寄存器文件上的 1D 张量：指定长度与布局）
  - Shared Memory Tiles（共享内存中的 2D 张量：指定高度、宽度与布局）
  - Shared Memory Vectors（共享内存中的 1D 张量：指定长度）
- **基础操作**：初始化（如将共享向量清零）、一元运算（如 `exp`）、二元运算（如 `mul`）、行/列归约运算（如 `row_sum`）。

![ThunderKittens 的三阶段 Tile 处理流水线：Producer 负责通过 TMA 从 Global Memory (HBM/L2) 异步加载 Tile 至 Shared Memory，Consumer 负责在 Shared Memory、寄存器与 Tensor Cores 间执行 Tile 级矩阵计算，Finish 阶段负责将计算结果从寄存器经 Shared Memory 重排后合并写回 HBM/L2](/assets/images/proghardware_s37.png)

### 3.4 完整代码实战：ThunderKittens H100 矩阵乘法三步实现（Slides 38–41）

以下完整保留讲义中使用 ThunderKittens `lcf`（Load-Compute-Finish）生产者-消费者模板编写高性能 BF16 矩阵乘法的全部三段核心代码：

#### Step 1：定义全局 TMA 描述符、共享内存 Tile 与寄存器状态（Slide 38）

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

#### Step 2：定义 4 级流水线参数与 Producer（异步 TMA 加载，Slide 39）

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

#### Step 3：定义 Consumer（寄存器扩容、异步 Tensor Core 计算与重排写回，Slide 40）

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

代码核心机制解读：
- **动态寄存器重分配（Warp Specialization）**：Producer 仅需单线程向 TMA 提交拷贝描述符，因此调用 `warpgroup::decrease_registers<40>()` 将自身配额压低至每线程 40 个寄存器，把腾出的寄存器文件全部让渡给 2 个 Consumer Warpgroup（`warpgroup::increase_registers<232>()`），使其得以在片上寄存器中驻留庞大的 FP32 累加器 Tile `rt_fl<16, 256>`。
- **4 级环形异步流水线**：通过 `INPUT_PIPE_STAGES=4` 与 `mbarrier` 信号量（`args.inputs_arrived` 与 `args.inputs_finished`），Producer 可超前预取后续最多 4 轮迭代的 $A, B$ Tile，完全隐藏 HBM 读取延迟。
- **共享内存中转合并写回**：在 `finish` 阶段，先将寄存器中的累加器写回 Shared Memory（`args.finish.c[wg]`）并执行 `warpgroup::sync()` 完成布局重排，再高效合并写回 HBM，避免跨步非合并写入导致 HBM 带宽崩塌。
- **实测性能（Slide 41）**：如此仅数十行的模板化代码，在 H100 上即可获得与高度手工汇编优化的 cuBLAS 相当的极致 GEMM 吞吐。

---

## 4. 可重构数据流架构（RDA）与 SambaNova SN40L 元流水线（Slides 42–54）

### 4.1 转向以数据为中心的视角：AI 模型即数据流图（Slides 42–45）

尽管 ThunderKittens 已经大幅降低了 H100 编程难度，但程序员仍需显式操心寄存器配额、Barrier 到达计数与异步等待。本讲提出一个更根本的问题（Slide 42）：**我们能否在拥有极致异步能力的同时，获得一个更简单的编程模型？**

答案是采用**以数据为中心（Data-Centric）的视角**：AI 模型本质上就是由权重（Weights）、输入样本（Sample）以及 `GEMM`、`Pool`、`SoftMax`、`Sum` 等算子连接而成的**数据流图（Dataflow Graph，Slide 43）**。

**Plasticine 可重构数据流架构（Reconfigurable Dataflow Architecture, RDA，Prabhakar, Zhang et al., ISCA 2017，Slide 44）** 将 PyTorch 等 AI 计算图直接抽象为 **GEMM + 数据并行模式（`map`、`filter`、`reduce` 等）**，再将其**空间映射**到由三类硬件模块棋盘格排布构成的二维片上阵列：
- **PCU（Pattern Compute Unit）**：模式计算单元，执行向量/脉动计算；
- **PMU（Pattern Memory Unit）**：模式存储单元，充当高速可配置片上 SRAM 与地址生成器；
- **S（Switch）**：高带宽可重构片上网格交换机，直接在单元之间路由流式数据。

![AI 模型到 Plasticine 可重构数据流架构的映射：左侧 PyTorch 模型计算图首先表示为 GEMM 与 map/filter/reduce 等并行模式组成的数据流图，右侧直接空间映射至由 PCU（橙色）、PMU（深蓝）与片上网格交换机 Switch（灰色）组成的二维可重构阵列](/assets/images/proghardware_s44.png)

在 RDA 上执行 Attention 算法时（Slide 45），**流式数据流（Streaming Dataflow）天然实现了粗粒度流水化与深度算子融合（Kernel Fusion）**——上游算子产出的中间 Tile 直接通过片上交换网流入下游算子的 PMU 与 PCU，无需落盘回写 HBM。

### 4.2 可重构数据流架构 vs 理想加速器与 SN40L 硬件规格（Slides 46–47）

在理想 AI 加速器评估维度下（Slide 46），RDA 消除了传统指令流架构的两大桎梏：**无指令（No instructions $\Rightarrow$ 无取指与译码开销）**，以及**极致异步（Extreme asynchrony：不再受限于顺序指令执行，计算、访存与通信全线数据驱动并行）**，在全部 5 项维度（Tiled Tensors、异步计算、异步访存、异步片间通信、计算单元直连通信/融合流水线）均契合理想设计。

**SambaNova SN40L RDU（Reconfigurable Dataflow Unit）核心硬件规格（Slide 47）**：
- **计算与存储阵列规模**：**1,040 个 PCU 与 PMU**
- **算力**：**638 TFLOPS（BF16）**
- **三级存储体系**：**520 MB 片上 SRAM** + **64 GB HBM** + **1.5 TB DDR**
- **四大微架构组件**：
  - **PCU（Pattern Compute Unit）**：支持脉动与 $16 \times 8$ BF16 SIMD 计算；
  - **PMU（Pattern Memory Unit）**：单个容量 **0.5 MB**，具备极高地址生成灵活性与片上访问带宽；
  - **S（Mesh Switches）**：高灵活性、高带宽片上互联交换网络；
  - **AGCU（Address Generator and Coalescing Unit）**：片外内存（HBM/DDR）与 IO 的地址生成及合并访存门户。

### 4.3 数据并行模式编译栈与 Metapipelining 核心思想（Slides 48–50）

在 RDU 编程模型中（Slide 48），开发者使用可组合的高层计算原语——`MM`、`Map`、`Zip`、`Reduce`、`Gather`、`Scatter` 等描述算法（例如简化版 Softmax 即由 `Map(exp)` $\to$ `Reduce(+)` $\to$ `Zip(/)` 串联构成），随后的**五阶段编译器流水线**自动将其映射为空间执行（Spatial Execution）：
$$\text{Tiling} \longrightarrow \text{Parallelization} \longrightarrow \text{Metapipelining} \longrightarrow \text{Place \& Route} \longrightarrow \text{Codegen}$$

**元流水线（Metapipelining，Slide 49）** 是其中最关键的调度变换：
- **层次化粗粒度流水线（“流水线的流水线”，Pipeline of pipelines）**：专门挖掘嵌套循环并行性；
- **将并行模式（循环）转换为流式流水线**：在循环体内部划分多个流水级（Pipe Stages），各流水级在硬件上**同时并行执行**，实现多轮循环迭代的跨级重叠；
- **级间采用双缓冲（Double Buffers）存储中间数据**：有效吸收各流水级执行时间不均衡带来的波动；
- **与分块和融合深度协同**：不仅与 Tiling 天然契合，缓冲区还可在读写间无缝改变访存模式（例如自动完成数据转置），且**在传统算子融合无法生效的场景（如存在归约依赖或访存重排）下依然能够流畅流水化**。

**直觉案例：高斯判别分析（GDA）4 级元流水线（Slide 50）**：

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

![高斯判别分析（GDA）的四级 Metapipelining 直觉示意：左侧给出外层 map(N) 嵌套内层向量减法与外积代码；中间展示单缓冲顺序执行（r=1, 2 依次穿行 Pipe1–Pipe4）；右侧将级间的 row、diff、vprod 所在的 PMU 均扩展为双缓冲槽位，使 Pipe1（AGCU 读入）、Pipe2（PCU 减法）、Pipe3（PCU 外积）与 Pipe4（AGCU 写出）对连续多轮迭代 r 实现完全重叠执行](/assets/images/proghardware_s50.png)

### 4.4 矩阵乘法元流水线代码与硬件映射（Slides 51–53）

以下保留讲义中在 SambaNova 编程框架下编写 **Matmul Metapipeline** 的完整 C++ 代码（Slide 51）：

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

其简化结构与数据流映射如下（Slides 52–53）：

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

- **硬件空间映射（Slide 53）**：
  - 三个片外矩阵缓冲区 `A`、`B`、`C` 分别通过独立的 **AGCU** 门户接入芯片；
  - 片上张量 `a_tile`（形状 $MM \times K$）、`b_tile`（形状 $K \times NN$）与 `c_tile`（形状 $MM \times NN$）分别映射到独立的双缓冲 **PMU**；
  - `MAT_MUL(..., row_par = 4)` 沿行维度展开为 **4 个并行工作的 PCU**，流式消费 `a_tile` 与 `b_tile` 并将结果注入 `c_tile` PMU，同时下游 AGCU 将上一轮的 `c_tile` 写回片外 `C`。

### 4.5 FlashAttention 元流水线（Slide 54）

将上述思想推广至复杂的 **FlashAttention** 算法：将 $QK^T \to \text{Mask} \to \text{Softmax} \to \text{Dropout} \to \times V$ 整条算子链在空间上展开为多组级联的 PMU 与 PCU 流水级。当 Tile 0 至 Tile 15 依次流经阵列时，Tile 0 正在执行 $\times V$ 的同时，Tile 1 正在执行 Dropout，Tile 2 正在执行 Softmax，Tile 3 正在执行 Mask，Tile 4 正在计算 $QK^T$。

整个过程采用**基于 Token 控制的数据流驱动执行（Dataflow execution with token control $\Rightarrow$ no lock-based synchronization）**，彻底消除锁同步开销——**Metapipeline 即流式数据流（MetaPipeline = Streaming Dataflow）**。

---

## 5. Llama 3.1 8B 端到端算子融合与通信重叠（Slides 55–60）

### 5.1 GPU TensorRT-LLM 的融合瓶颈 vs RDU 单 Kernel 整层融合（Slides 55–57）

以 **Llama 3.1 8B**（32 层 Decoder，每层包含 `RMS Norm`、`Q/K/V GEMM`、`QK Matmul / Transpose / Scale / Maskfill / Softmax / PV Matmul`、`O GEMM`、`AllReduce`、`RMS Norm`、`Gate/Up GEMM`、`SiLU`、`Mul`、`Down GEMM`、`Add`、`AllReduce`）为例对比两类硬件的端到端映射：

- **GPU（TensorRT-LLM）的受限算子融合（Slide 56）**：即便引入了 FlashAttention 融合，单个 Decoder 层仍不得不切分为 `K1` 至 `K10` 等十余个独立 Kernel 依次启动。这导致三大瓶颈：
  1. 算子融合度低（Low kernel fusion）；
  2. 数据局部性差（Low data locality，相邻 Kernel 间的中间激活必须反复写回并重读 HBM）；
  3. 高昂的 Kernel 启动与全局同步开销（High Launch and Synchronization Overheads）。
- **SambaNova SN40L RDU 将整个 Decoder 融合为单个 Kernel `K0`（Slide 57）**：
  - **极高算子融合度**：每层 Decoder 仅需 1 次 Kernel 调用 $\Rightarrow$ 高数据局部性、零额外 Kernel 启动开销；
  - **$5\times$ 片上 SRAM 容量优势**：SN40L 拥有 **520 MB** 片上 SRAM，对比 H100 约 **100 MB**（含 L2 与 SMEM）；
  - **消除 GB 级片外中间流量**：整个 Decoder 内部的所有中间激活完全驻留在片上 PMU 中流式传递，彻底消除数 GB 级的片外 HBM 读写流量。

### 5.2 跨层 Kernel Loop 与片间 AllReduce 完全重叠（Slides 58–59）

- **异步访存与计算重叠 + 跨多层 Kernel Loop（Slide 58）**：
  - LLM 推理（尤其是 Decode 阶段）的核心瓶颈是 **HBM 带宽（HBM BW limits inference performance）**；
  - 通过异步数据流机制将**权重加载（Weight Load）与计算（Compute）完全重叠**，使 HBM 总线时刻处于 100% 满载状态；
  - 进一步使用单个 **Kernel Loop** 一次性贯穿执行全部多层 Decoder（而无需逐层返回宿主 CPU 调度）：
    - RDU 每生成一个 Token 仅需 **3 次 Kernel 调用**；
    - GPU 每生成一个 Token 约需 **~800 次 Kernel 调用**；
    - Kernel 启动次数锐减超过 **$100\times$**！
- **数据流实现计算、访存与片间通信三者完全重叠（Slide 59）**：
  - 在多芯片张量并行部署中，芯片间的 **AllReduce** 集合通信通过专用互联与权重加载（Weight Load）及计算（Compute）**完全重叠**；
  - 关键硬件优势：**AllReduce 直接在片上数据流网络中完成，完全不消耗宝贵的 HBM 容量或 HBM 带宽**。

### 5.3 全讲核心总结（Slide 60）

1. 面向 AI 模型的专用硬件以三大支柱实现极致效率：基于脉动阵列的大规模矩阵乘法单元、支持空间布局调度的可定制/可配置直连数据通路、以及大容量片上存储。
2. **NVIDIA H100/B100** 通过复杂的异步计算（WGMMA / `tcgen05`）与异步访存（TMA / TMEM）逼近硬件极限，但也显著抬高了编程门槛，必须依赖 **ThunderKittens** 等 Tile 级 DSL 管理复杂性。
3. **SambaNova SN40L** 借助以数据为中心的流式数据流与 **Metapipelining** 提供了更简洁的前端编程模型，但相应需要极其精密的编译器完成自动分块、双缓冲、布局布线与代码生成。
4. 无论采用何种架构，**最小化同步开销**都是释放专用 AI 硬件峰值性能的必要条件。

---

## 6. 延伸桥接：现代 Tile 级编程生态（Triton 与 AWS Trainium2 NKI）

将本讲揭示的架构原理横向延展至当前工业界与 CS149 课程实验（尤其是 **Asst 4：AWS Trainium2**），可以看到所有现代 AI 加速器编程栈都收敛到了同一套核心范式——**用 Tile 级（块级）张量抽象取代 SIMT 线程级抽象，用显式异步 DMA 取代隐式硬件缓存，用软件流水线/双缓冲隐藏访存延迟**：

- **OpenAI Triton（面向 GPU 的 Block 级 Python DSL）**：程序员不再编写单线程标量索引，而是以程序实例（Program ID）为单位操作 2D 块张量（如 `tl.load` / `tl.store` / `tl.dot`），由编译器自动推断 Shared Memory 分配、Swizzle 防 Bank 冲突、向量化访存以及向 TMA/异步拷贝的底层降级。
- **AWS Neuron Kernel Interface（NKI，面向 Trainium2 NeuronCore-v3）**：与 ThunderKittens 和 SambaNova 一脉相承，NKI 向程序员直接暴露 Trainium2 的物理片上存储层级——128 分区 **SBUF（State Buffer）** 与矩阵累加器 **PSUM（Partial Sum Buffer）**。开发者必须遵循分块硬件维度约束（如分区维 $P \le 128$），显式调用 `nisa.dma_copy` 在 `HBM ↔ SBUF` 之间搬运 Tile，调用 `nisa.nc_matmul` 驱动脉动矩阵引擎将结果累加至 `PSUM`，并利用 `nl.affine_range` 告知编译器与硬件引擎无循环携带依赖，从而自动展开 DMA 与计算的**双缓冲异步重叠**。

关于 SBUF/PSUM 分块尺寸的数学推导、DMA-计算重叠条件 $T_{\text{DMA}} \le T_{\text{compute}}$ 以及面向 CS149 Asst 4 的实战推导习题，请参阅本讲**交互精学版**。
