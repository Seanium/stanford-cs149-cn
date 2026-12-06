本精学导读面向 **Stanford CS149 Lecture 13: Domain-Specific Programming Systems and Automatic Performance Optimization**（完整 55 页官方幻灯片逐页精译见 [讲义精译版 →](../../lec13-aiperfopt/)）。在模块 II（[L09 推理特征](../lec09-dnninference/)、[L10 专用芯片](../lec10-accelerators/)、[L11 编程模型](../lec11-proghardware/)、[L12 数据中心集群](../lec12-aidatacenter/)）系统拆解了 AI 硬件与大规模集群之后，本讲作为整个性能优化模块的方法论收官，直击一个决定 AI 基础设施长期演进的终极命题：**面对层出不穷的算子形态与快速迭代的异构芯片，如何摆脱“全靠顶尖工程师手写汇编与裸 CUDA”的低效陷阱，构建高抽象、可搜索、可自主进化的自动性能优化栈？**

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">抽象解耦 · DSL 与算法—调度分离</div>
    <p>透视 Pat Hanrahan 编程语言权衡三角，剖析 Halide 如何将 30 行脆弱的 SSE 指针黑魔法拆解为 2 行算法 + 2 行调度。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">访存账本 · 算子融合与黄金三角</div>
    <p>从 3×3 模糊严格推导双遍分离为何令算术强度暴跌 3 倍，量化局部性、并行度与冗余重算的 <code>compute_at</code> 边界。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">智能搜索 · 束搜索与学习代价模型</div>
    <p>估算 10³³ 级 DAG 调度空间爆炸，拆解 Adams 2019 反向顺序决策、Beam Search 与微秒级 27 系数混合 MLP 模型。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">自主进化 · 编译栈与 LLM 反思闭环</div>
    <p>贯通 FX/Inductor/Triton/CuTe 全栈降级，实战拆解 H100 Profiling 反思诊断、KernelBench 与四条 Agent 自进化路径。</p>
  </div>
</div>

---

## 一、核心脉络与直觉建立：为何性能优化必须走向“高阶抽象 + 自动搜索 + 智能体”？

### 1.1 手工调优的生产力死结与 Pat Hanrahan 权衡三角

任何亲手完成过 CS149 编程作业（ISPC、多核 C++、CUDA、NKI）的工程师都有切肤之痛（Slide 3）：在通用底层语言中榨干硬件性能不仅门槛极高、极其耗时，更致命的是**不可复用与不可移植**。芯片从 SSE 换代到 AVX-512，或从 Hopper 演进到 Blackwell 与 Trainium2，乃至算子只微调了一个融合维度，大量手工调优的底层代码就必须推倒重来。与此同时，头部科技企业每年在 AI 算力上的投入高达数千万至数亿美元（Slide 55），每多压榨出 10% 的硬件利用率都意味着数千万美元的真金白银——这构成了**自动化性能优化**最强劲的经济与工程驱动力。

Pat Hanrahan 的经典编程语言权衡三角（Slide 6）从第一性原理揭示了困局的根源：在 **异构并行性能**（Performance）、**开发生产力**（Productivity）与 **通用性**（Generality）三者之间，任何通用语言都只能在其中两条边上妥协：

- **高性能 + 通用性（牺牲生产力）**：C/C++、Rust、Java、CUDA 位于右侧边。它们允许表达任意算法并直达底层硬件，但算法逻辑（“算什么”）与硬件执行策略（“怎么分块、何时同步、用哪套 SIMD/Tensor Core 指令”）在源码中**强耦合**，写对已经很难，写快且可维护近乎奢望。
- **高生产力 + 通用性（牺牲性能）**：Python、JavaScript、Ruby、PHP 位于底边。开发效率极高，但动态类型、解释开销与缺乏显式并行内存语义使其远离异构硬件峰值性能。
- **高性能 + 高生产力（主动放弃完全通用性）**：位于左侧边的 **领域专用语言**（Domain-Specific Languages，DSL，如 SQL、MATLAB、PyTorch、Halide、Triton）通过收敛问题域，换取编译器与运行时在特定领域内提供接近甚至超越手写汇编的性能。

![Pat Hanrahan 编程语言权衡三角（Slide 6）：在异构并行性能、开发生产力与通用性三者之中，DSL 通过主动放弃完全通用性，在左侧边同时赢得高性能与高生产力。](/assets/images/aiperfoptimization_s06.png)

围绕“如何系统性地提升性能优化生产力（既赋能人类专家，又推进全自动化）”，Lecture 13 搭建起 **三大递进支柱**：

1. **Key Idea 1 · 提高抽象层级（Raise Level of Abstraction）**：用声明式 DSL 把算法意图与硬件执行解耦（以 Halide 为代表）；
2. **Key Idea 2 · 智能搜索（Intelligent Search）**：在良构调度空间中用树搜索与学习代价模型自动寻优（以 Halide Autoscheduler / TVM 为代表）；
3. **Emerging Idea 3 · 大模型推理与代码生成（LLM Agentic Optimization）**：利用现代 LLM 的语义理解、Profiling 反思与自进化能力，突破固定调度模板的天花板（以 KernelBench、反思闭环与混合搜索 Agent 为代表）。

<div class="intuition-box" markdown="1">
<div class="box-label">第一性原理直觉 · 好抽象的双重杠杆</div>

初学者常以为 DSL 的价值仅仅是“语法糖，少写几行代码”。站在系统架构师的视角，一个真正优秀的 DSL 表示同时撬动了两个更深层的杠杆：

1. **定义合法的优化搜索空间**：编译器或自动调优器无法在任意 C++ 指针代码的等价变换全集中安全搜索（别名分析与数据竞争判定在一般情况下不可判定）；但把计算限制在规则多维域与静态可分析的 DAG 上，就等于把无限混乱的代码空间，折叠成了一个**保证数学语义严格等价、且可被程序化枚举的结构化搜索空间**（Slide 44）。
2. **引导软硬件协同演化**：优化远不止把软件映射到现有芯片——一旦领域原语稳定下来（如 SQL 的关系代数、PyTorch 的 GEMM/Attention、Halide 的 Stencil 管线），硬件平台本身也可以直接围绕这套抽象来定制硅片（Slide 8，衔接 [Lecture 10 专用硬件](../lec10-accelerators/)）。

</div>

### 1.2 领域专用语言的契约：以受限表达力换取系统服务

衡量任何系统表示（Representation）是否优秀，有两个核心标尺（Slide 28）：对人而言，是否**契合问题本身的自然思维方式**；对机器而言，是否能**让系统向应用提供可靠的高价值服务**（例如类型与边界验证、正确性保证、自动多核并行化、SIMD 向量化与专用加速器代码生成）。

以 Halide 为例，为了换取编译器在保证 100% 数值等价前提下自由重排循环、融合作业并生成平台特定指令，它与程序员签下了一份明确的 **语言约束契约**（Slide 36）：

- **规则 $N$ 维域**：计算定义在规则的离散整数坐标网格（如二维图像、四维张量）上，而非任意指针图结构；
- **前馈管线为主**：计算图构成有向无环图（DAG），仅在受控范围内提供归约（Reduction）与固定深度递归的专门支持；
- **编译期可推断依赖**：任意下游像素（或张量块）依赖上游哪些坐标区间，编译器都能在编译期静态精确推导（Bounds Inference）。

### 1.3 本讲在 CS149 全栈知识图谱中的坐标

本讲是 CS149 模块 II（AI 加速器与集群优化）的收官总结：向上承接 [Lecture 05](../lec05-perfopt1/) 与 [Lecture 06](../lec06-perfopt2/) 的局部性/算术强度方法论，以及 [Lecture 09](../lec09-dnninference/)–[Lecture 12](../lec12-aidatacenter/) 揭示的 AI 访存墙与异构硬件复杂度；横向直通 [Asst 4：AWS Trainium2 NKI](../lab-asst4-trainium2/) 与 [Asst 5：自定义高性能 GPU Kernel 实战](../lab-asst5-kernels/)；完成软件自动优化闭环后，课程将从 [Lecture 14：多核缓存一致性](../lec14-coherence/) 正式转入模块 III（并发同步与共享内存硬件协议）。

---

## 二、关键机制、数学推导与代码剖析

### 2.1 从 3×3 盒式模糊到算子融合：精确字节账本与算术强度推导

无论是图像处理中的 $3\times 3$ 盒式模糊（Box Blur），还是深度学习中的 `Linear + Bias + GELU` 与 FlashAttention，现代处理器上吞噬性能的第一杀手都是**非固有的片外主存（DRAM / HBM）往返流量**。Lecture 13 用一个看似朴素的 $3\times 3$ 模糊案例（Slides 13–20），极其干净地推导出了整个算子融合领域的数学基石。

![3×3 盒式模糊效果与局部放大对比（Slide 14）：看似平凡的 9 点邻域平均，在内存带宽受限的现代处理器上暗藏深刻的“算力—访存—重算”三元权衡。](/assets/images/aiperfoptimization_s14.png)

考虑一幅尺寸为 $W \times H$ 的 `float32` 图像（每个像素 $4\text{ Bytes}$），忽略边界常数项（$W, H \gg 2$），并假设整幅图像体积 $4WH$ 远超最后一级缓存（LLC）容量，无法跨 Pass 驻留片上。我们以讲义中的乘加工作量（MACs，1 MAC = 2 FLOPs）和最小理论主存流量（按写直达/无冗余写分配的下界计，读 `input` 1 次 + 写 `output` 1 次）逐一核算四种演进实现的精确账本：

<div class="formula-card" markdown="1">
<div class="box-label">核心推导 · 3×3 模糊四种实现的精确字节账本与算术强度（Slides 15–20）</div>

1. **版本 A · 原始 2D 单遍模糊（Slide 15）**
   - 单个输出像素直接累加 $3\times 3$ 邻域，总计算量 $W_{\text{2D}} = 9WH\text{ MACs}$（一般 $N\times N$ 滤波器为 $N^2 WH$）。
   - 只要 L1/L2 缓存能容纳 **3 行** `input`（$W=1024$ 时仅 $3 \times 1024 \times 4\text{ B} = 12\text{ KB}$），每个输入像素仅从 DRAM 读 1 次，每个输出像素写回 DRAM 1 次：
     $$
     B_{\text{2D}} = (1 + 1) \cdot 4WH = 8WH\;\text{Bytes}
     $$
   - 算术强度（Arithmetic Intensity）：
     $$
     \text{AI}_{\text{2D}} = \frac{9WH}{8WH} = \mathbf{1.125\;\text{MAC/Byte}} \quad (2.25\;\text{FLOP/Byte})
     $$

2. **版本 B · 朴素双遍可分离模糊（Slides 17–18）**
   - 利用盒式滤波器的可分离性，拆为 Pass 1（1D 水平 $1\times 3$，写入中间数组 `tmp_buf`）与 Pass 2（1D 垂直 $3\times 1$，读 `tmp_buf` 写入 `output`）。
   - 总计算量从 $9WH$ 锐减至 $W_{\text{2-pass}} = (3 + 3)WH = \mathbf{6WH\;\text{MACs}}$（一般 $N\times N$ 降至 $2NWH$）。
   - **致命代价**：虽然 Pass 1 对 `input`、Pass 2 对 `tmp_buf` 各自具备完美的缓存行利用与 3 次复用（前提是缓存装得下 3 行），但由于整幅 `tmp_buf` 溢出 LLC，必须完整写回 DRAM 再重新读回 DRAM，总主存流量翻倍：
     $$
     B_{\text{2-pass}} = (\underbrace{1}_{\text{read in}} + \underbrace{1}_{\text{write tmp}} + \underbrace{1}_{\text{read tmp}} + \underbrace{1}_{\text{write out}}) \cdot 4WH = \mathbf{16WH\;\text{Bytes}}
     $$
   - 算术强度骤降为原来的 **$1/3$**：
     $$
     \text{AI}_{\text{2-pass}} = \frac{6WH}{16WH} = \mathbf{0.375\;\text{MAC/Byte}} \quad (0.75\;\text{FLOP/Byte})
     $$
   - **直击 Slide 17 核心提问**：“Why lower arithmetic intensity?”——因为计算量降至 $2/3$，而 DRAM 流量反而因 `tmp_buf` 落盘扩大了 $2\times$！正如 Slide 18 强调，读写 `tmp_buf` 的流量并非算法固有需求（固有下界仅为 $8WH\text{ B}$），而是双遍实现人为制造的副产品。在 Memory-Bound 处理器上，省下 $33\%$ 算力的双遍版反而会因为带宽翻倍而**慢将近 2 倍**。

3. **版本 C · 分块融合版本 1（逐行生产—消费，`CHUNK_SIZE = 1`，Slide 19）**
   - 仅分配 $3 \times W$ 的微型 `tmp_buf`（$12\text{ KB}$，稳居 L1 Cache），每算 1 行输出就现算它所需的 3 行水平模糊，彻底消灭 `tmp_buf` 的主存流量：$B_{\text{chunk1}} = \mathbf{8WH\;\text{Bytes}}$。
   - **反直觉崩塌**：相邻输出行本应共享 2 行水平结果，逐行重算导致每行输出要花 $3\times 3W$ 做 Pass 1 再花 $3W$ 做 Pass 2，整图总工作量暴涨至：
     $$
     W_{\text{chunk1}} = (9 + 3)WH = \mathbf{12WH\;\text{MACs}} \quad (\text{冗余重算率 } +100\%)
     $$
     计算量不仅翻倍，甚至比未分离的原始 2D 模糊（$9WH$）还要高！

4. **版本 D · 分块融合版本 2（批量生产—消费，`CHUNK_SIZE = C`，Slide 20）**
   - 分配 $(C + 2) \times W$ 大小的 `tmp_buf`（尺寸控制在缓存容量内，完整捕获生产者—消费者局部性），一次生产 $C + 2$ 行水平模糊，随即消费产出 $C$ 行最终输出。
   - 主存流量稳守固有下界 $B_{\text{chunk}}(C) = \mathbf{8WH\;\text{Bytes}}$，总工作量与冗余重算率为：
     $$
     W_{\text{total}}(C) = \frac{(C+2)\cdot 3W + C\cdot 3W}{C} \cdot H = \left(6 + \frac{6}{C}\right)WH\;\text{MACs}, \qquad r(C) = \frac{6/C}{6} = \frac{1}{C}
     $$
   - 代入讲义的 $C = 16$：$W_{\text{total}}(16) = \frac{34}{16}\times 3WH = \mathbf{6.375WH \approx 6.4WH\;\text{MACs}}$（冗余仅 $6.25\%$），算术强度跃升回 $0.797\;\text{MAC/Byte}$。随着 $C$ 在缓存允许范围内增大，计算量平滑逼近双遍理论最优值 $6WH$，同时零 DRAM 中间流量！

</div>

#### 推广至现代 AI 加速器：纵向融合、横向融合与图/核分层边界

上述 `blurx -> blury` 将中间数组锁死在片上缓存的思想，正是现代深度学习编译器（TorchInductor、TVM、Triton、XLA）执行 **算子融合**（Operator Fusion）的数学本质：

- **纵向融合（Vertical / Producer-Consumer Fusion）**：当一串 $K$ 个等形状逐元素算子（如 `MatMul Epilogue -> +Bias -> GELU -> Dropout -> +Residual`）依次消费前驱输出 $T \in \mathbb{R}^{M\times N}$（元素字节数 $b$）时，未融合的 Eager 执行会产生 $2K \cdot MNb$ 的激活 HBM 流量；而纵向融合让所有中间值全程驻留于 GPU **Register File / Shared Memory**（或 Trainium **SBUF**），最终只写回 HBM 一次，每消除 1 个物化中间张量就净省 $2MNb$ 字节（1 写 + 1 读）。对于纯内存受限的 $K$ 算子链，理论 HBM 流量压缩比与 Roofline 加速比直逼 $K\times$。更高阶的 **在线分块融合**（Online Tiling Fusion，如 FlashAttention）更将包含全局归约的 `QK^T -> Softmax -> @V` 链全部封入片上 SRAM，把注意力矩阵的 HBM 流量从 $O(N^2)$ 压降至 $O(Nd)$。
- **横向融合（Horizontal / Sibling Fusion）**：当多个无依赖的兄弟算子共享同一输入张量 $X$（最典型的是 Transformer 中的 `Q = X W_Q`、`K = X W_K`、`V = X W_V`），或单个小算子无法打满所有 SM 时，将其合并为单一 Kernel（如 `QKV = X [W_Q, W_K, W_V]`），不仅把输入 $X$ 的 HBM 读取次数从 3 次压缩为 1 次，还能大幅减少 Kernel Launch 调度开销并缓解 GPU 尾波效应（Wave Quantization）。

在现代 AI 编译栈中，优化明确划分为 **图级** 与 **核级** 两个互补层面：

| 优化层级 | 典型代表 | 优化视角与中间表示 | 核心变换手段 |
| :--- | :--- | :--- | :--- |
| **图级优化（Graph-Level）** | PyTorch FX / AOTAutograd、TVM Relax、XLA HLO | 全局计算图 DAG（节点为算子、边为张量） | 纵向/横向融合分区决策、代数化简（如 Conv+BN 吸收）、常量折叠、死代码消除（DCE）、全局布局选择（NCHW/NHWC）与显存缓冲区复用 |
| **核级优化（Kernel-Level）** | Halide Schedule、TVM TIR/MetaSchedule、Triton、CUTLASS/CuTe | 单个或已融合算子内部的多重循环嵌套与片上存储层级 | 多维 Tile 分块、循环重排（`reorder`）、片上 SRAM/SMEM 缓存与 Bank Conflict 消除、双缓冲异步预取（`cp.async`/TMA）、SIMD/Warp 向量化 |

---

### 2.2 拆解手写 SSE 黑魔法与 Halide 算法—调度分离哲学

即便完成了 2.1 节的分块融合，距离榨干真实 CPU 性能仍差三步（Slide 21）：多核线程并行、SIMD 向量指令与循环展开。Slide 22 展示了手写极致的 C++ SSE `fast_blur` 代码——它在四核 CPU 上比原始双遍代码快了 **约 10 倍**，却是一份教科书级的“性能—可维护性灾难”样本：

![四核提速约 10 倍的手工优化 C++ SSE 代码（Slide 22）：多核切分、256×32 分块、片上栈缓存融合与 128-bit SSE 向量内建指令四重优化死死纠缠在 30 行底层指针运算中。](/assets/images/aiperfoptimization_s22.png)

逐行解剖图中标注的四重硬编码优化，可以看到为什么手写底层代码毫无扩展性可言：

1. **多核垂直切分**：外层 `#pragma omp parallel for` 沿 `yTile`（步长 32）把图像条带分发到多个 CPU 核心；
2. **二维分块迭代**：按 `256 × 32` 遍历 Tile，把单线程工作集锁进 L1 缓存；
3. **双遍片上栈融合**：局部栈数组 `__m128i tmp[(256/8)*(32+2)]` 共占 $32 \times 34 \times 16\text{ B} = \mathbf{17{,}408\;\text{Bytes}} \approx 17\text{ KB}$（对 `uint16_t` 像素而言稳居 32 KB L1D Cache），Pass 1 写入栈数组后，Pass 2 直接从 L1 命中读取；
4. **脆性极高的微架构黑魔法**：
   - **定点乘法代替除法**：`__m128i one_third = _mm_set1_epi16(21846);` 配合 `_mm_mulhi_epi16(sum, one_third)` 利用的是 $\lfloor \text{sum} \cdot 21846 / 2^{16} \rfloor \approx \text{sum}/3$（因 $\lceil 65536/3 \rceil = 21846$），这强绑定于 16 位定点表示，且隐含 `sum` 不越界溢出的脆弱前提；
   - **对齐与非对齐加载混用的段错误炸弹**：`inPtr - 1` 与 `inPtr + 1` 跨越 16 字节边界，被迫调用 `_mm_loadu_si128`（非对齐加载），而 `inPtr` 却假设严格对齐并调用 `_mm_load_si128`（对齐加载）——只要图像宽度或 Tile 起点不是 8 像素对齐就会直接触发硬件异常；
   - **零架构可移植性**：想把这段代码迁移到 AVX2（256-bit，16 路 `int16`）、ARM NEON 或 NVIDIA GPU，几乎所有内层代码都必须重写。

#### Halide 的破局：声明式纯函数 DAG + 独立调度语言

Halide（Ragan-Kelley & Adams et al., SIGGRAPH 2012 / PLDI 2013）用一种极其优雅的抽象彻底劈开了这团乱麻（Slides 23–25）：

- **算法描述（What to compute）**：每个 `Func` 数学上是一个定义在无限离散 $N$ 维整数坐标域上的**无副作用纯函数**，采用局部“逐点（point-wise）”声明视角，**不写任何显式循环，也不规定计算顺序或存储位置**。整个应用自然形成一张有向无环图（DAG），例如 Slide 23–24 的 4 阶段管线 `in -> blurx -> blury -> bright -> out`（搭配 1D 对比度查找表 `lookup`）。
- **现实工业规模（Slide 26）**：真实视觉与 AI 管线绝非 2 个函数那么简单——Harris 角点检测含 13 个函数、相机 RAW 管线含 30 个、VGG-16 推理含 64 个、合成景深含 74 个、Local Laplacian 含 103 个，而 **Google 手机的 HDR+ 相机管线包含超过 2000 个 Halide 函数**。
- **调度描述（How to execute）**：用第二套高阶调度语言描述循环分块、并行轴、向量宽度与生产者—消费者放置位置。正如 Slide 35 总结的 Halide 设计哲学：**编译器本身并不“聪明”（is not smart），它只负责机械且零失误地将程序员的调度草图翻译为底层 pthreads、SIMD intrinsics、缓存分配与边界掩码**。

```cpp
// 1. Algorithm (What to compute): 纯数学声明，无任何硬件与循环细节
Func blurx, out;
Var x, y, xi, yi;
blurx(x, y) = (in(x - 1, y) + in(x, y) + in(x + 1, y)) / 3.0f;
out(x, y)   = (blurx(x, y - 1) + blurx(x, y) + blurx(x, y + 1)) / 3.0f;

// 2. Schedule (How to execute): 仅 2 行即复现 Slide 22 的全部四重优化，且可自由切换架构
out.tile(x, y, xi, yi, 256, 32).vectorize(xi, 8).parallel(y);
blurx.compute_at(out, x).vectorize(x, 8);

Halide::Buffer<uint8_t> result = out.realize(1024, 1024);
```

早期学术评估（Slide 37，Ragan-Kelley 2012）立刻证明了这套哲学的惊人威力：

- **相机 RAW 处理管线**（`Denoise -> Demosaic -> Color correct -> Tone curve`）：原基线为 **463 行手工调优的 ARM NEON 汇编**；Halide 版本**代码量减少 2.75 倍，运行速度反超 5%**。
- **双边滤波**（`Grid construction (reduction) -> Blurring -> Slicing`）：原基线为 **122 行 C++**；Halide 仅需 **34 行算法 + 6 行调度**，**CPU 实现提速 5.9 倍，GPU 实现甚至比手写 CUDA 还快 2 倍**。

---

### 2.3 `compute_at` 黄金三角权衡、循环树降级与调度原语体系

在 Halide（及继承其范式的 TVM）所有调度原语中，控制生产者 `blurx` 与消费者 `out` 耦合粒度的 **`compute_at` / `compute_root` / `store_at`** 是最核心的性能杠杆。这一选择受制于并行计算中一个无法三者同时取极值的 **黄金三角权衡**：

```text
                       [ 局部性 Locality ]
                  (片上缓冲极小、零 DRAM 溢出)
                            /\
                           /  \
      compute_at(out,xi)  /    \  store_at(y) + compute_at(yi)
       (12B 寄存器缓冲,    /      \  (滑动环形缓冲: 零重算 + 极小内存,
        +100% 严重重算)   /   ★    \   但跨行存在串行状态依赖, 限制块内并行!)
                        /compute_at\
                       /  (out, x)  \
                      / (256×32 Tile)\
                     /________________\
 [ 零冗余计算 Zero Recomputation ] ---- [ 高并行度 Parallelism ]
                       compute_root()
                 (零重算 + 独立并行, 但整图溢出 DRAM!)
```

下面把 Slides 31–33 展示的三种经典循环嵌套树并排对照，直观看到仅仅改动一行 `blurx` 调度指令，编译器生成的 C 循环嵌套与内存分配会发生怎样翻天覆地的变化：

```text
(1) blurx.compute_root()        (2) blurx.compute_at(out, xi)     (3) blurx.compute_at(out, x)
<root>                          <root>                            <root>
 ├─ Alloc in(1026,1026)          ├─ Alloc in, Alloc out            ├─ Alloc in, Alloc out
 ├─ Alloc blurx(1024,1026)       └─ out_y (parallel)               └─ out_y (parallel, 32 strips)
 ├─ Alloc out(1024,1024)            └─ out_x                          └─ out_x (4 tiles/strip)
 ├─ blurx_y -> blurx_x                 └─ out_yi                         ├─ Alloc blurx(256, 34)
 └─ out_y   -> out_x                      └─ out_xi                      ├─ blurx_yi(0..34) -> xi
                                             ├─ Alloc blurx(1,3)         └─ out_yi(0..32)   -> xi
                                             ├─ blurx_y(0..3)
                                             └─ out(idx_x, idx_y)
```

针对 $1024 \times 1024$ `float32` 图像（Tile $T_x = 256, T_y = 32$），四种调度的精确硬件量化对比如下：

| 调度策略 | 单线程 `blurx` 缓冲区体积 | 总工作量（MACs） | 冗余重算率 | DRAM 总访存量 | 并行度与工程特征 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`blurx.compute_root()`**（Slide 31） | $1024 \times 1026 \times 4\text{ B} \approx \mathbf{4.01\;\text{MB}}$（溢出 L1/L2） | $6WH$ | **$0\%$** | $16WH\;\text{B}$ | 两阶段各自并行度最大，但存在全局屏障且内存带宽翻倍 |
| **`blurx.compute_at(out, xi)`**（Slide 32，等价逐像素内联） | $1 \times 3 \times 4\text{ B} = \mathbf{12\;\text{B}}$（纯寄存器） | $(3\times 3 + 3)WH = \mathbf{12WH}$ | **$+100\%$** | **$8WH\;\text{B}$** | 完全无依赖并行，但计算量翻倍、反不如 2D 朴素版 |
| **`blurx.compute_at(out, x)`**（Slides 33–34，Tile $256\times 32$） | $256 \times 34 \times 4\text{ B} = \mathbf{34\;\text{KB}}$（驻留 L1/L2） | $\left(3\cdot\frac{34}{32} + 3\right)WH = \mathbf{6.1875WH}$ | **仅 $+3.125\%$** | **$8WH\;\text{B}$** | 外层 `y` 含 32 条独立并行条带，内层 8-wide SIMD 满载 |
| **`store_at(out, y)` + `compute_at(out, yi)`**（滑动环形缓冲） | $1024 \times 3 \times 4\text{ B} = \mathbf{12\;\text{KB}}$（3 行环形缓冲） | $6.1875WH$（仅跨条带边界重算 2 行） | **$+3.125\%$**（单线程 $0\%$） | **$8WH\;\text{B}$** | 条带内 `yi` 存在跨行状态复用而必须串行，条带间沿 `y` 仍可并行 |

<div class="callout" markdown="1">
**编译器自动边界推导的隐性价值（Slide 34 的 `258 × 34` 细节）**：
注意 Slide 34 生成的并行循环中，`blur_x` 缓冲区宽度若因水平 Halo 或对齐需求扩展为 $256 + 2 = 258$，而内层向量化步长是 `BY 8`，由于 $258 \bmod 8 = 2 \neq 0$，手写 SIMD intrinsics 时工程师必须手工编写极其容易越界或写错的标量尾循环（Epilogue）或掩码加载。而在 Halide 中，编译器根据依赖边界自动推导并生成 100% 安全的尾部边界条件代码，彻底消灭此类低级 Bug。
</div>

#### Halide 与 TVM 核心调度原语工程速查表

Halide 的调度原语体系被深度学习编译器 **TVM**（`te.Schedule` / `TIR Schedule`）完整继承并扩展至 GPU Shared Memory、Warp 绑定与 Tensor Core 领域：

| 调度原语 | 语义与循环树变换机制 | 核心硬件优化目标 |
| :--- | :--- | :--- |
| **`split(var, factor)`** | 将循环 `var` 拆分为外层 `outer` 与定长内层 `inner` | 为 Cache 分块、SIMD 向量化与 GPU Block/Thread 映射提供粒度 |
| **`reorder(v1, v2, ...)`** | 调换多重循环嵌套的内外次序 | 优化空间局部性，确保最内层单位步长（连续 Cache Line / GPU 合并访存） |
| **`tile(x, y, xi, yi, Tx, Ty)`** | 两维执行 `split` 后重排为 `(y, x, yi, xi)` | 二维 Cache Blocking，最大化二维 Stencil 与 GEMM 片上复用 |
| **`fuse(v1, v2)`** | 将相邻两层循环合并为一维循环（总迭代为乘积） | 扩大单层并行迭代空间，更好填满多核 CPU 线程或 GPU SM Grid |
| **`unroll(var)`** | 编译期静态展开循环体 | 消除循环分支与地址索引开销，暴露指令级并行（ILP）与寄存器复用 |
| **`vectorize(var, width)`** | 将最内层循环映射为宽度 `width` 的向量指令 | 驱动 CPU SSE / AVX2 / AVX-512 / ARM NEON 数据级并行 |
| **`parallel(var)`** / **`bind(...)`** | 将外层循环迭代绑定至线程池或 GPU `blockIdx`/`threadIdx` | 开发多核 CPU 与多 SM 粗粒度并行 |
| **`compute_at(consumer, level)`** | 将生产者计算嵌入消费者指定循环层并自动推导最小边界 | 在片上缓冲局部性与冗余重算之间精准调节融合粒度 |
| **`compute_root()`** | 将生产者提升至全局根层级独立求值 | 彻底消除重算，适用于高扇出或计算极度昂贵的共享前置阶段 |
| **`store_at(consumer, level)`** | 将存储分配置于较外层，计算触发置于更内层 | 构造滑动窗口环形缓冲区，以极小片上容量实现近零重算 |

---

### 2.4 搜索空间组合爆炸、束搜索与混合学习代价模型

Halide 落地 Google 后暴露出一个耐人寻味的工程现实（Slide 38）：**Google 有 80 多名工程师用 Halide 写算法，却只有极少数专家被信任去写调度**。原因很直接——当 DAG 从 2 个函数膨胀到 30～2000 个函数时，人脑根本无法在脑中精确推演多级缓存容量、寄存器压力、重算摊销与并行负载的耦合平衡。

#### 反向顺序决策建模与组合规模爆炸

Adams 等人（SIGGRAPH 2019，Slide 39）将整张 DAG 的调度生成建模为一个**从输出端向输入端反向推进的顺序决策过程**（例如对 $h \to g \to f$，先调度末端 $f$、再调度 $g$，再决定 $h$）。在已调度好下游节点后，针对当前节点 $h$，系统考虑两类决策：一是确定放置策略（包含 Slide 39 展示的 **6 种典型后继状态**：在 `<root>` 计算、嵌入已有 Tile、在 $f$ 的新外层 Tile 计算、在 $g$ 的新子 Tile 计算、存储于 $f$ 的 Tile 但计算于 $g$ 的子 Tile、存储于 $f$ 的新外层 Tile 但计算于 $f$ 的子 Tile）；二是确定 Tile 尺寸（默认外层线程并行、内层 SIMD 向量化）。

<div class="formula-card" markdown="1">
<div class="box-label">核心推导 · DAG 调度空间组合爆炸与束搜索复杂度（Slides 39–41）</div>

设计算图包含 $N$ 个函数节点。在反向构造过程中，第 $i$ 个节点有 $L_i$ 种合法循环树放置位置（随循环深度增长常为 $5 \sim 20$ 种）以及 $|T_i|$ 种候选分块与向量化参数组合（常为 $10 \sim 50$ 种），则合法调度空间总规模为：

$$
|\mathcal{S}| \approx \prod_{i=1}^{N} \left(L_i \cdot |T_i|\right)
$$

即便是一个仅含 $N = 20$ 个节点的中等管线，取每节点平均分支因子 $K = L_i |T_i| \approx 50$，总候选数也达到：

$$
|\mathcal{S}| \approx 50^{20} \approx \mathbf{9.5 \times 10^{33}}
$$

单次真机编译加评测耗时约 $0.1 \sim 2\;\text{s}$，暴力真机搜索完全不可行。采用宽度为 $B$ 的 **束搜索**（Beam Search，Slide 40）后，每一层仅对代价最优的前 $B$ 个部分调度 DAG 展开子分支，总评估次数从指数级 $O(K^N)$ 压缩至线性级：

$$
N_{\text{eval}} = O(N \cdot B \cdot K)
$$

例如在 Slide 40 的示意图中，取 $B = 2$ 时，第 1 层从 `{19, 16, 25}` 仅保留最优的两个 `{19, 16}`；第 2 层展开后仅保留 `{10, 11}`；第 3 层仅保留 `{23, 26}`——用极小的搜索宽度即可避开绝大多数劣质分支。

</div>

#### 微秒级混合学习代价模型（Slide 41）

束搜索虽然将空间压缩到了数十万至数百万级，但依然不可能对每个候选状态都编译上机实测。Adams 2019 的破局点是引入一个 **轻量级混合 MLP 代价模型**（Slide 41）：

- **双分支网络结构**：
  - 调度特征分支：提取 **39 维**调度特征（工作集大小、内存步长、SIMD 向量数、并行任务数、重算比等）$\xrightarrow{\log}$ `FC(39 → 24)` $\xrightarrow{\text{ReLU}}$ 24 维调度嵌入；
  - 算法特征分支：提取 **$40 \times 7$ 维**算法特征 $\to$ `FC(280 → 8)` $\to$ 8 维算法嵌入；
  - 融合输出层：拼接为 32 维向量 $\to$ `FC(32 → 27)` $\xrightarrow{\text{ReLU}}$ **输出 27 个系数**。
- **为何不直接黑盒回归运行时间？** 这正是 Slide 41 脚注隐藏的架构精华：网络并不直接输出标量毫秒值，而是把预测出的 **27 个系数代入一个手工构建的物理硬件代价公式**（按计算项、多级内存搬运项与并行调度项的解析结构求和）。这种“神经网络拟合系数 + 物理结构保底”的混合建模，使其在面对训练集中从未见过的大图像尺寸与复杂循环时，依然保持极强的对数尺度外推泛化能力（在 $1 \sim 10^4\;\text{ms}$ 跨度上高度贴合实测对角线）。
- **无人工数据瓶颈 + 极速吞吐**：训练数据来自海量**自动随机生成的 Halide DAG 程序**，通过真机编译运行采集真实耗时标签。模型单次评估仅需几十微秒，实测可在 **166 秒内评估 140 万个调度**（平均约 $118\;\mu\text{s}$/个，含特征提取与树搜索开销）。
- **与 TVM AutoTVM / Ansor / MetaSchedule 的共鸣**：TVM 自动调度体系同样采用“搜索空间 + 学习代价模型 + 进化/束搜索”架构，并在训练目标上强调 **排序损失**（Pairwise Ranking Loss / LambdaRank）——对搜索器而言，把 $1.20\;\text{ms}$ 预测成 $1.21\;\text{ms}$ 毫无意义，真正决定搜索质量的是**能否准确判断调度 A 严格快于调度 B**。

#### 实测战果与自动调度器的结构性边界（Slides 42–43）

在 Adams 2019 的 16 个 CPU 基准评测中（Slide 42，覆盖 `stencil chain`、`resnet 50`、`camera pipe`、`non-local means`、`lens blur`、`matrix multiply`、`local laplacian`、`conv + relu` 等），相对 `Halide master` 基线的吞吐提升呈现清晰阶梯：

- 贪心搜索 `Ours, greedy`：**+50%**；
- 束搜索 `Ours, beam search`：**+75%**（已经超越人类专家 `Human` 的 **+70%**！）；
- 加入真机微调 `Ours, autotuned`：**+95%**；
- 结合实测数据再训练代价模型 `Ours, autotuned and retrained`：**+135%**。

再回头深度对比早期 Mullapudi 2016 的人类专家耗时曲线（Slide 43），可以提炼出自动编译优化最重要的分界线：

![自动调度器与两位人类专家（Dillon 与 Andrew）随调优时间演化的吞吐量对比（Slide 43，Mullapudi 2016）：在复杂多阶段长管线上自动调度器大幅领先，而在 Max filter 上专家 Andrew 凭借跳出标准调度模板的洞见实现了 2 倍反超。](/assets/images/aiperfoptimization_s43.png)

1. **复杂多阶段长管线（Non-local means denoising、Lens blur）**：数十个函数节点交织耦合，缓存容量与重算权衡彻底超出人脑工作记忆；自动调度器瞬间给出的基线，两位顶尖专家（其中 Andrew 正是 Halide 共同发明人 Andrew Adams！）耗费 50～110 分钟依然难以企及。
2. **特定算子的非线性跃迁（Max filter 中 Andrew 第 25 分钟后反超 $2\times$）**：传统自动调度器永远被锁死在**预设的调度原语模板空间**内；而人类专家能够跳出固定模板，引入**算法级或非常规微架构改写**（例如针对滑动窗口最大值利用 Van Herk–Gil–Werman 分解或单调队列减少每像素比较次数，或构造手工寄存器轮转）。这也精准解释了：为什么行业必须引入具备跨层推理与源码重写能力的 **LLM Agent**！

---

### 2.5 现代 AI 编译器降级流水线与 LLM Agentic 性能优化闭环

#### 现代 AI 编译器全栈降级全景图

将 Halide/TVM 的思想与现代深度学习编译栈（`torch.compile` / TorchInductor、Triton、CUTLASS/CuTe、TileLang、NKI）统一到同一张垂直降级视图中，可以看到各层抽象如何严丝合缝地咬合：

```text
+---------------------------------------------------------------------------+
|  1. 声明式前端算法 (High-Level Declarative Algorithm)                     |
|     PyTorch nn.Module  /  Halide Func DAG  /  TVM Relax                   |
+-------------------------------------+-------------------------------------+
                                      | 计算图捕获 (TorchDynamo / FX Graph)
                                      v
+---------------------------------------------------------------------------+
|  2. 图级优化 (Graph-Level Optimization)                                   |
|     纵向算子融合 (Linear+Bias+GELU) · 横向融合 (QKV 合并)                 |
|     常量折叠 · 代数化简 · 全局布局 (NHWC) · 张量显存生命周期复用          |
+-------------------------------------+-------------------------------------+
                                      | 核级调度与降级 (Lowering)
             +------------------------+------------------------+
             v                        v                        v
  +----------------------+ +----------------------+ +----------------------+
  | TorchInductor        | | Halide / TVM         | | CUTLASS / CuTe /     |
  | -> Triton Kernel     | | Schedule + Autosch.  | | ThunderKittens / NKI |
  | (Tile 级隐式并行,     | | (split/tile/reorder  | | (显式张量布局,       |
  |  自动合并访存与 SMEM) | |  compute_at + 27系数 | |  TMA 异步拷贝,       |
  |                      | |  MLP + Beam Search)  | |  WGMMA / 脉动阵列)   |
  +----------+-----------+ +----------+-----------+ +----------+-----------+
             |                        |                        |
             +------------------------+------------------------+
                                      | 后端代码生成 (LLVM / NVVM / MLIR)
                                      v
+---------------------------------------------------------------------------+
|  3. 目标指令与真实硬件执行 (PTX -> SASS on H100 / AVX-512 / NeuronCore)   |
+-------------------------------------+-------------------------------------+
                                      | 硬件性能计数器反馈 (NCU / Profiler)
                                      v
+---------------------------------------------------------------------------+
|  4. [前沿闭环] LLM Optimization Agent (Reflection / DB / Prompt / Search) |
|     读取 SM util, DRAM util, L2 hit -> 定位物理瓶颈 -> 改写 DSL / CUDA    |
+---------------------------------------------------------------------------+
```

#### 实战拆解 Slide 46：像顶尖 CS149 工程师一样读懂 H100 Profiling 反思闭环

单靠一次性 Zero-shot 生成，LLM 很难写出接近硬件极限的 GPU Kernel。Slide 46 给出的核心范式是 **基于硬件剖析反馈的反思试错闭环**（Trial and Error via Reflection）：

1. **初始转换**：输入 PyTorch 模块（如 `nn.Linear -> Scale -> BatchNorm1d`），令 LLM 结合 CS149 优化原则生成初版 CUDA 代码；
2. **真机编译与 H100 Profiling**：返回客观的正确性检验与硬件计数器报告：
   - `Correct: Y`
   - `Timing: 32 ms`
   - `SM util: 42%`（计算吞吐利用率不足一半）
   - `DRAM util: 89%`（HBM3 显存带宽接近物理饱和！）
   - `L2 cache hit rate: 68%`
3. **定向瓶颈诊断与反思改写**：
   - **第一性原理定性**：`DRAM util = 89%` 而 `SM util = 42%` 是教科书级的 **HBM 显存带宽受限**（Memory-Bound）信号——SM 超过一半的周期都在空等数据从片外 HBM 抵达。
   - **三层根因排查**：① `Linear`、缩放与 `BatchNorm` 之间是否存在未融合的中间张量反复读写 HBM？② `L2 hit rate` 仅 68%，说明跨 Thread Block 缺乏 Shared Memory 分块或 Grid Swizzling，相同权重/激活被反复驱逐并重读 HBM；③ 全局访存是否未对齐、非合并（Uncoalesced），或仍使用 32-bit 标量加载而非 128-bit 向量加载（`float4` / `LDG.128`）？
   - **定向改写动作**：下一轮不再盲目重写，而是精准执行 **“Epilogue 纵向融合消除中间落盘 + Shared Memory Tile 分块提升复用 + 128-bit 向量化合并访存 + `cp.async`/TMA 异步双缓冲”**，再送入 Profiler 验证耗时下降。

#### KernelBench 现实挑战与 DSL 降维赋能（Slides 47–48）

**KernelBench**（Slide 47）构建了涵盖四个难度层级的评测体系：Level 1（100 道单算子，如卷积、矩阵乘、LayerNorm）、Level 2（100 道简单融合，如 `Conv + Bias + ReLU`）、Level 3（50 道完整模型，如 MobileNet、MiniGPT、Mamba）以及 Level 4（Hugging Face 级完整架构）。实测显示，即便是最强前沿模型（GPT-4o、o1、DeepSeek-V3/R1、Claude 3.5 Sonnet、Llama 3.1-405B），在直接编写裸 CUDA 时仍存在高比例的 NVCC 编译报错、CUDA 显存越界与输出数值不匹配。

解决之道与十年前的 Halide 如出一辙——**用面向 DNN 的高层 DSL 为 LLM 降维赋能**（Slide 48）：

- 让 LLM 面向 **Triton、ThunderKittens、CUTLASS/CuTe、TileLang** 编程，等于把任务从“手操成百上千条易出错的底层线程同步、指针偏移与 Bank Conflict”降维为“组装经过验证的高性能 Tile 级原语”，**幻觉率与正确性错误大幅下降**。
- **短期挑战**：新兴 DSL（如 TileLang、ThunderKittens、CuTe）在模型预训练语料中占比极低，模型容易编造不存在的 API；这一痛点恰恰驱动了后续四条自进化 Agent 路线的发展。

#### 四条 LLM Agent 自进化演进路径对比（Slides 49–54）

面对开放问题“LLM Agent 能否成为顶尖的 CS149 学生？需要付出多大的 Token 成本？”（Slide 49），讲义系统梳理了四条前沿技术路线：

| 演进路线 | 核心机制 | 核心优势 | 实测证据与工程瓶颈 |
| :--- | :--- | :--- | :--- |
| **Idea 1 · 经验微调**（Slide 50） | 收集海量“问题—优化轨迹—收益”数据对定制 LLM 做 SFT / RL | 将硬件直觉内化入模型权重，推理阶段延迟低、Token 开销小 | 高度依赖大规模可验证沙箱任务与昂贵的大模型训练算力 |
| **Idea 2 · 范例轨迹库检索**（Slides 51–52） | 持续沉淀优质 Kernel（如 ThunderKittens / CuTe）及其**完整优化决策序列**，遇新题检索复用 | 无需更新权重即可持续自进化，精准弥补冷门新兴 DSL 语料缺口 | Slide 52 实测：DSA 库函数 `Pass@n` 跨 4 款主流模型提升 **1.3×–3.9×**；数据库任务随训练增至 800 题成功率从 `0.746` 升至 `>0.82`（注：该图衡量正确解题数而非速度） |
| **Idea 3 · Prompt 自动优化**（Slide 53） | 引入 `Prompt Optimizer` 复盘多轮轨迹，自动提炼通用硬件原则、模板与避坑法则（如 ACE Playbook） | 知识沉淀为人类可读、可审计、可跨任务迁移的系统工程法则 | 受上下文窗口长度约束，难以承载极细粒度的微架构数值参数 |
| **Idea 4 · 穷举搜索 + LLM 混合**（Slide 54） | 每步树搜索由 LLM 并行提出多个高层优化假设（如异步双缓冲 vs `half2` 向量化 SMEM 写）并交由 Autotuner 精调超参 | 兼具 LLM “跳出固定模板的算法创造力”与传统搜索器“微秒级数值穷举力”，产出 SOTA 性能 | 编译验证、真机 Profiling 与多分支 Token 成本极高，适合高频核心算子（如主流 GEMM、FlashAttention） |

<div class="intuition-box" markdown="1">
<div class="box-label">终极架构辩论（Slide 55） · 决定成败的是 DSL 还是 LLM Agent？</div>

讲义最后抛出了业界最火热的辩论：**在自动性能优化的成功中，真正的决定性价值究竟在于精妙的 DSL 设计，还是在于强大的 LLM Agent？**

从第一性原理看，二者绝非替代关系，而是 **乘数关系**：
- **没有良构 DSL**：把再聪明的 LLM 扔进原始 PTX/CUDA 空间，也会被海量非法同步、越界与微架构细节拖入正确性泥潭；
- **没有 LLM Agent**：把再完美的传统自动调度器留在静态原语空间里，也无法像 Slide 43 中 `Max filter` 的人类专家那样，通过跨层语义理解与算法重写突破模板天花板。

未来的顶尖 CS149 工程师将与自动化 Agent 协同工作（work in tandem）——既精通 Roofline 与片上硬件物理规律，更善于**设计能同时被编译器和 AI Agent 高效驾驭的编程抽象**。

</div>

---

### 2.6 五大高频工程误区与反直觉陷阱（Pitfalls）

在将自动优化方法论落地到真实 CPU/GPU/DSA 生产系统时，务必警惕以下五个极具欺骗性的工程陷阱：

1. **误区 1：算法 FLOPs 越少，程序一定跑得越快**。
   双遍可分离 $3\times 3$ 模糊将计算量从 $9WH$ 削减至 $6WH$（降幅 33%），但若不配合分块融合，中间数组 `tmp_buf` 落盘会让主存带宽流量翻倍、算术强度跌至原来的 $1/3$，在 Memory-Bound 处理器上反而更慢。**任何削减计算量的变换，只要引入了新的片外中间物化，都必须先算字节账本再下结论**。
2. **误区 2：`compute_at` 放得越内层、片上缓冲区越小，局部性就越好**。
   把 `blurx` 放进最内层像素循环 `compute_at(out, xi)` 确实把缓冲压到了 12 B 寄存器，却让相邻像素无法共享水平滤波结果，诱发 $+100\%$ 冗余重算（$12WH$）。真正的最优解永远在 **缓冲区恰好不溢出目标缓存层级、且 Tile 尽可能大以摊薄边界 Halo 重算** 的拐点上。
3. **误区 3：学习代价模型只要训练集上的均方误差（MSE）够低就是好模型**。
   对于自动调度器，把 1.20 ms 精准预测为 1.21 ms 并无实际意义，核心要求有二：**排序准确度**（Ranking Accuracy，能正确区分快调度与慢调度）以及**跨尺寸/跨深度的外推稳定性**（这正是 Adams 2019 宁可用 MLP 预测 27 个物理公式系数，也不直接端到端回归毫秒值的原因）。
4. **误区 4：让 LLM 直接生成最底层的裸 CUDA / PTX 自由度最高、性能上限也最高**。
   自由度与出错概率呈指数正相关。在 KernelBench 上，裸 CUDA 暴露的同步死锁、越界与 Bank Conflict 导致极高失败率。先通过 Triton / CuTe / ThunderKittens 把正确性不变量收口到编译器层，再用 LLM 做高层融合与策略创新，才是工业界可行路径。
5. **误区 5：把正确通过率（Pass@n）等同于高性能，或单看 `SM util` 盲目调优**。
   Slide 52 特别注明柱状图评估的是“成功解出的题目数（Pass@n）”而非运行速度——写出正确但比 cuBLAS 慢 10 倍的 Kernel 在生产中毫无意义。同样，看到 `SM util = 42%` 绝不能条件反射地增大 Block 数量：若同时看到 `DRAM util = 89%`，盲目增加并发线程反而会压榨每线程缓存配额、打低 L2 命中率，让带宽瓶颈雪上加霜。

---

## 三、互动推演实验与高阶工程自测题

### 3.1 纸笔互动推演工作台：验证重算拐点与 Profiler 诊断直觉

在展开下方自测题之前，建议花 3 分钟在草稿纸上完成这两组微推演，将本讲最核心的定量权衡化为工程直觉：

1. **融合块大小 `CHUNK_SIZE` 敏感度扫频**：
   对于一般 $N \times N$ 可分离模糊（水平 $1\times N$ + 垂直 $N\times 1$），设融合块高度为 $C$ 行，验证通用重算率公式为 $r(N, C) = \frac{N - 1}{2C}$。代入 $N = 3$ 与 $N = 9$，分别计算 $C \in \{1, 4, 16, 64\}$ 时的冗余重算率——体会为什么滤波器核宽 $N$ 越大，逐行融合越灾难，也越需要较大的 Tile 或改用 `store_at` 滑动环形缓冲。
2. **双场景 H100 Profiler 反思语句演练**：
   对照以下两组完全相反的 H100 Profiler 读数，各自用一句话写出给 LLM Reflection Agent 的核心优化指令：
   - **报告 A**：`SM util = 35%, DRAM util = 91%, L2 hit = 52%`（提示：内存带宽墙 + 缓存未命中）；
   - **报告 B**：`SM util = 29%, DRAM util = 19%, Achieved Occupancy = 16%, Registers/thread = 128`（提示：既不碰带宽顶也不碰算力顶，瓶颈是寄存器压力压垮了活跃 Warp 占用率，导致延迟无法隐藏！）。

### 3.2 高阶工程自测题（含完整定量推导）

<details class="problem-details">
<summary>自测题 1：5×5 可分离高斯模糊的 Halide compute_at 边界约束与 store_at 滑动缓冲推导</summary>
<div class="details-body" markdown="1">

**题目**：考虑一幅 $W = 4096,\; H = 4096$ 的 `float32` 图像（单像素 $4\text{ B}$），执行两遍 $5 \times 5$ 可分离高斯模糊（Pass 1 为 $1\times 5$ 水平滤波 `blurx`，Pass 2 为 $5\times 1$ 垂直滤波 `blury`）。采用 Halide 调度：`blury.tile(x, y, xi, yi, Tx, Ty)` 且 `blurx.compute_at(blury, x)`。

1. 推导每个 Tile 内 `blurx` 所需缓冲区字节数 $S_{\text{buf}}(T_x, T_y)$、整幅图像的总乘加工作量 $W_{\text{total}}$ 以及相对无重算理论下界的冗余重算率 $r$。
2. 若单个 CPU 核心的 L1 数据缓存容量为 $32\text{ KB}$，为给活跃输入/输出行留足空间，限定 `blurx` 缓冲区不超过 $24\text{ KB}$，同时要求冗余重算率严格控制在 $10\%$ 以内。固定 $T_x = 128$ 时，$T_y$ 的可行取值范围是什么？工程上应选哪一个值？
3. 若进一步改用 `blurx.store_at(blury, x).compute_at(blury, yi)`（Tile 内按行滑动环形缓冲），缓冲区体积、Tile 高度上限与重算率会发生怎样的变化？代价是什么？

**解析与推导**：

1. **缓冲区大小、总工作量与重算率**：
   - `blury` 产出 $T_x \times T_y$ 个输出像素时，因垂直核宽为 $5$（半径 $2$，上下各需多 $2$ 行 Halo），所需 `blurx` 区域尺寸为 $T_x \times (T_y + 4)$。
   - 缓冲区字节数：
     $$
     S_{\text{buf}}(T_x, T_y) = 4 \cdot T_x \cdot (T_y + 4)\;\text{Bytes}
     $$
   - 每个 Tile 产出 $T_x T_y$ 像素：Pass 1 计算 $T_x(T_y+4)$ 个 `blurx` 像素（每像素 $5$ MACs），Pass 2 计算 $T_x T_y$ 个 `blury` 像素（每像素 $5$ MACs）。整图总工作量为：
     $$
     W_{\text{total}} = \frac{5 T_x (T_y + 4) + 5 T_x T_y}{T_x T_y} \cdot WH = \left(10 + \frac{20}{T_y}\right) WH\;\text{MACs}
     $$
   - 对比无重算理论下界 $10 WH$，相对冗余重算率为：
     $$
     r = \frac{20 / T_y}{10} = \frac{2}{T_y}
     $$

2. **L1 容量与重算率联合约束求解（$T_x = 128$）**：
   - 重算率约束：
     $$
     r = \frac{2}{T_y} \le 0.10 \implies T_y \ge 20
     $$
   - L1 缓存约束（$24\text{ KB} = 24{,}576\text{ B}$）：
     $$
     4 \times 128 \times (T_y + 4) \le 24{,}576 \implies T_y + 4 \le 48 \implies T_y \le 44
     $$
   - **可行区间**：$20 \le T_y \le 44$。工程上优选 2 的幂次 **$T_y = 32$**：此时缓冲区为 $4 \times 128 \times 36 = \mathbf{18.432\;\text{KB}} < 24\;\text{KB}$（安全驻留 L1），重算率仅为 $2/32 = \mathbf{6.25\%}$，总工作量 $10.625 WH$ MACs，且 $H = 4096$ 恰好整除 $32$（得到 $128$ 条零尾块并行条带）。

3. **切换为 `store_at(blury, x).compute_at(blury, yi)` 滑动环形缓冲**：
   - 每个 Tile 内只需维护一个 $T_x \times 5$ 的环形缓冲区（仅保留当前垂直窗口所需的 5 行），体积骤降至 $4 \times 128 \times 5 = \mathbf{2.56\;\text{KB}}$（不到原先的 $1/7$）！
   - 因为缓冲体积不再随 $T_y$ 增长，我们可以把 $T_y$ 大幅拉大到 $T_y = 128$ 或 $256$（例如 $T_y = 256$ 时仍有 $4096/256 = 16$ 条并行条带供 16 核并行），将跨 Tile 边界的重算率压缩至 $2/256 = \mathbf{0.78\%}$。
   - **代价**：Tile 内部 `yi` 维度存在跨行状态复用，因此无法在 Tile 内部再沿 `yi` 展开多线程并行，且引入了环形缓冲的取模/折叠索引逻辑（不过由 Halide 编译器自动生成）。

</div>
</details>

<details class="problem-details">
<summary>自测题 2：H100 SXM 上纵向算子融合的精确 HBM 流量、算术强度与 Roofline 加速比</summary>
<div class="details-body" markdown="1">

**题目**：在 NVIDIA H100 SXM GPU（FP16/BF16 Tensor Core 峰值 $989\text{ TFLOP/s}$，FP32/FP16 CUDA Core 峰值约 $67\text{ TFLOP/s}$，HBM3 带宽 $3.35\text{ TB/s}$）上，有一个 Transformer MLP 尾部逐元素算子链，输入与中间张量形状均为 $M \times N = 8192 \times 16384$，数据类型为 `BF16`（$2\text{ B}$）：

1. `T1 = X + Bias`（`Bias` 长度为 $N$，广播相加，1 FLOP/elem）
2. `T2 = GELU(T1)`（近似计为 8 FLOPs/elem）
3. `T3 = T2 * Gate`（`Gate` 形状为 $M \times N$，1 FLOP/elem）
4. `Y  = T3 + Residual`（`Residual` 形状为 $M \times N$，1 FLOP/elem）

忽略 `Bias` 的极小带宽开销：

1. 分别计算 **未融合（4 个独立 Eager Kernel）** 与 **TorchInductor/Triton 纵向融合为 1 个 Kernel** 的 HBM 总访存量与算术强度（FLOP/Byte）；
2. 根据 H100 的 Roofline 脊点判断两者受限类型，计算理论执行时间与加速比；
3. 若进一步将整条融合链吸收为前驱 `GEMM` 的 **Epilogue 融合**，HBM 流量与加速比还将如何提升？

**解析与推导**：

- 单张全尺寸张量体积：
  $$
  V = 8192 \times 16384 \times 2\;\text{B} = 268{,}435{,}456\;\text{B} = 256\;\text{MiB} \approx 0.2684\;\text{GB}
  $$
- 全张量总计算量（每元素 $1 + 8 + 1 + 1 = 11\text{ FLOPs}$）：
  $$
  F = 11 \times 8192 \times 16384 \approx \mathbf{1.476\;\text{TFLOPs}}
  $$

1. **HBM 流量与算术强度对比**：
   - **未融合（4 个独立 Kernel）**：
     - Kernel 1（`+Bias`）：读 `X`、写 `T1` $\to 2V$；
     - Kernel 2（`GELU`）：读 `T1`、写 `T2` $\to 2V$；
     - Kernel 3（`*Gate`）：读 `T2` 与 `Gate`、写 `T3` $\to 3V$；
     - Kernel 4（`+Residual`）：读 `T3` 与 `Residual`、写 `Y` $\to 3V$；
     - 总流量 $B_{\text{unfused}} = (2 + 2 + 3 + 3)V = \mathbf{10V \approx 2.684\;\text{GB}}$；
     - 算术强度 $\text{AI}_{\text{unfused}} = \frac{11\text{ FLOPs}}{10 \times 2\text{ B}} = \mathbf{0.55\;\text{FLOP/Byte}}$。
   - **纵向融合（1 个 Triton/Inductor Kernel）**：
     - 仅需从 HBM 读 `X`、`Gate`、`Residual`（共 $3V$），中间结果 `T1, T2, T3` 全程驻留线程寄存器，最终写出 `Y`（$1V$）；
     - 总流量 $B_{\text{fused}} = \mathbf{4V \approx 1.074\;\text{GB}}$（**净省 $60\%$ HBM 流量**）；
     - 算术强度 $\text{AI}_{\text{fused}} = \frac{11\text{ FLOPs}}{4 \times 2\text{ B}} = \mathbf{1.375\;\text{FLOP/Byte}}$。

2. **Roofline 判定与加速比**：
   - 即使仅按普通 CUDA Core 计算，H100 的 Roofline 脊点也高达 $I_{\text{ridge}} = \frac{67\text{ TFLOP/s}}{3.35\text{ TB/s}} = \mathbf{20.0\;\text{FLOP/Byte}}$（Tensor Core 脊点更高达 $295\text{ FLOP/Byte}$）。
   - 两者算术强度（$0.55$ 与 $1.375$）均远低于 $20$，**全部处于极度 Memory-Bound 区域**，耗时由 HBM 带宽唯一决定：
     $$
     t_{\text{unfused}} \approx \frac{2.684\;\text{GB}}{3350\;\text{GB/s}} \approx \mathbf{0.801\;\text{ms}}, \qquad t_{\text{fused}} \approx \frac{1.074\;\text{GB}}{3350\;\text{GB/s}} \approx \mathbf{0.321\;\text{ms}}
     $$
   - 理论加速比（未计额外消除的 3 次 Kernel Launch 延迟）：
     $$
     \text{Speedup} = \frac{B_{\text{unfused}}}{B_{\text{fused}}} = \frac{10V}{4V} = \mathbf{2.5\times}
     $$

3. **进阶 · 吸收为 GEMM Epilogue 融合**：
   - 若将整条链直接接在产生 `X` 的前驱 `GEMM` 累加器写回阶段执行，就不必把 `X` 先写入 HBM 再重新读出，可再省去 $2V$ 流量！此时后处理附加的纯访存代价降至仅读 `Gate`、`Residual`（$2V$，而写出 `Y` 替代了原本 GEMM 写出 `X` 的 $1V$），附加耗时再压缩近一半，同时彻底省掉整个逐元素 Kernel 的启动开销。

</div>
</details>

<details class="problem-details">
<summary>自测题 3：自动调度器组合空间、Beam Search 预算与混合 27 系数代价模型外推分析</summary>
<div class="details-body" markdown="1">

**题目**：某工业级视觉管线包含 $N = 15$ 个 Halide 函数节点。在反向顺序调度决策中，每个节点平均有 $L = 6$ 种合法循环树放置位置与 $|T| = 12$ 种 Tile/向量化参数组合（每节点分支因子 $K = L \cdot |T| = 72$）。现采用 Adams 2019 的自动调度框架（Beam Width $B = 32$，混合 MLP 单次评估含搜索平均耗时 $t_{\text{eval}} = 120\;\mu\text{s}$；若真机编译并运行一次基准测试耗时 $t_{\text{hw}} = 0.5\;\text{s}$）。

1. 分别估算完整调度空间规模 $|\mathcal{S}|$、束搜索总评估次数 $N_{\text{beam}}$，以及采用学习代价模型评估这 $N_{\text{beam}}$ 个候选调度所需的总时间；若改用真机实测评估同样数量的候选调度，需要多长时间？
2. 若模型架构改为“黑盒 MLP 直接回归绝对运行时间（ms）”而非 Slide 41 的“预测 27 个系数代入手工物理硬件代价公式”，在遇到一张尺寸放大 $16\times$ 的高分辨率测试图像时会出现什么典型失效？为什么混合模型能避免？

**解析与推导**：

1. **空间规模与评估耗时定量对比**：
   - 完整合法调度空间规模：
     $$
     |\mathcal{S}| \approx K^N = 72^{15} \approx \mathbf{7.24 \times 10^{27}}
     $$
   - 束搜索总评估次数（第 1 层展开 $K$ 个，其余 $N-1$ 层每层最多对 $B$ 个父状态各展开 $K$ 个子节点）：
     $$
     N_{\text{beam}} \approx K + (N - 1) \cdot B \cdot K = 72 + 14 \times 32 \times 72 = \mathbf{32{,}328\;\text{次评估}}
     $$
   - **采用微秒级学习代价模型**：
     $$
     T_{\text{model}} = 32{,}328 \times 120\;\mu\text{s} \approx \mathbf{3.88\;\text{秒}}
     $$
     只需不到 4 秒即可遍历超过 3.2 万个完整/部分调度候选！
   - **改用真机编译实测同样数量**：
     $$
     T_{\text{hw}} = 32{,}328 \times 0.5\;\text{s} = 16{,}164\;\text{秒} \approx \mathbf{4.49\;\text{小时}}
     $$
     慢了超过 **$4166\times$**——而且实际多阶段搜索往往会进行多轮重排与微调，真机耗时将膨胀至数天。

2. **黑盒回归外推失效 vs 混合 27 系数模型优势**：
   - **黑盒 MLP 失效机理**：标准 ReLU MLP 实质是分段线性插值器，当测试图像的像素数与循环次数放大 $16\times$（超出随机训练程序的数值分布域）时，网络极易给出严重失真的时间预测，甚至连“计算受限 vs 内存带宽受限”的相对缩放比例都无法保持，导致束搜索选出严重缓存溢出或过度重算的调度。
   - **混合结构化模型的物理护栏**：在 Adams 2019 的设计中，手工代价公式已经显式编码了“总指令数 $\propto$ 像素数”、“缓存未命中字节数 $\propto$ 工作集溢出项”、“并行加速 $\propto 1/\text{核心数}$”等尺度不变的物理结构，MLP 只需输出代表目标微架构特性（如每条 SIMD 指令周期、各级缓存惩罚权重、线程同步开销）的 **27 个非负系数**。即使输入图像尺寸放大 $16\times$，这些微架构硬件系数依然保持稳定，从而在跨 4 个数量级（$1 \sim 10^4\;\text{ms}$）的运行时间跨度上维持高精度排序。

</div>
</details>

<details class="problem-details">
<summary>自测题 4：H100 双场景 Profiler 深度反思诊断与 LLM + DSL 混合优化系统设计</summary>
<div class="details-body" markdown="1">

**题目**：某团队在 NVIDIA H100 上用 LLM Reflection Agent 自动优化两个自定义融合 Kernel，分别拿到首轮 NCU Profiling 报告：

- **Kernel A（自定义视觉+注意力融合）**：`Correct: Y, Timing: 18.4 ms, SM util: 28%, DRAM util: 92%, L2 cache hit rate: 41%`
- **Kernel B（复杂逐块归约与非线性激活）**：`Correct: Y, Timing: 11.2 ms, SM util: 31%, DRAM util: 22%, Achieved Occupancy: 18%, Registers/thread: 128, Shared Mem/block: 96 KB`

请回答：

1. 对比 Kernel A 与 Kernel B：两者 `SM util` 都只有约 30%，但物理瓶颈截然不同。请分别定性瓶颈根源，并为 LLM 下一轮 Reflection 各写出两条精准、可执行的代码改写动作。
2. 若团队此前让 LLM 直接生成裸 CUDA 导致 45% 的迭代因编译报错或越界失败（`Correct: N`），现决定升级为 **Triton / CuTe + 范例轨迹库检索（Idea 2）+ 混合自动调优（Idea 4）** 架构，请逐一说明这三个模块各自解决什么工程痛点。

**解析与推导**：

1. **双场景硬件瓶颈定性与定向 Reflection 动作**：
   - **Kernel A（严重 HBM 带宽受限 + 缓存局部性失效）**：
     - **诊断**：`DRAM util = 92%` 逼近物理上限，而 `L2 hit rate = 41%` 极低，说明 SM 停顿源于反复从片外 HBM 拉取未被复用的数据（典型成因：中间结果落盘、跨步非合并访存、缺乏片上分块）。
     - **定向改写动作**：
       1. 引入 **Shared Memory Tile 分块与纵向融合**，将注意力分数或相邻算子中间结果锁死在 SMEM/寄存器中，消除 HBM 往返；
       2. 将 `threadIdx.x` 对齐至最内层连续内存轴并强制采用 **128-bit 向量化合并访存**（`float4` / `int4`），配合 Grid Swizzling 提升 L2 跨块复用率。
   - **Kernel B（片上资源受限导致的低占用率延迟暴露 / Latency-Bound）**：
     - **诊断**：`SM util = 31%` 且 `DRAM util = 22%` 双双极低！硬件既没打满算力也没打满显存，真正的罪魁祸首是 `Registers/thread = 128` 与 `Shared Mem/block = 96 KB` 吃光了单个 SM 的片上资源配额，导致 **Achieved Occupancy 暴跌至 18%**——每个 SM 上同时驻留的活跃 Warp 太少，无法通过 Warp 切换来隐藏算术指令延迟与访存延迟（Latency Hiding 失效）。
     - **定向改写动作**：
       1. 缩小单线程寄存器Tile 粒度或施加 `__launch_bounds__` / 减小循环展开深度，把每线程寄存器用量从 128 压降至 64 以下（甚至 32–48），同时适度缩减单 Block 的 SMEM 占用（如从 96 KB 降至 48 KB），让每 SM 并发活跃 Block/Warp 数翻倍以上以恢复延迟隐藏能力；
       2. 排查是否存在不必要的 `__syncthreads()` 同步屏障或 Warp 内分支发散，采用 Warp Shuffle（`__shfl_xor_sync`）替代部分 Shared Memory 归约以同步释放 SMEM 压力。

2. **升级混合架构三大模块的精准分工**：
   - **Triton / CuTe（DSL 降维）**：把 LLM 的生成目标从“线程级裸指针与显式同步”抬升至“Tile 级张量原语”，由编译器自动保障合并访存、Shared Memory 布局与边界掩码，直接将 `Correct: N` 的幻觉与越界失败率压低一个数量级；
   - **范例轨迹库检索（Idea 2）**：解决 Triton/CuTe 等较新 DSL 预训练语料不足的问题；更重要的是库中保存了 **“瓶颈指标 $\to$ 优化决策序列”** 的完整因果轨迹，使 LLM 检索后能学会针对特定硬件指标实施正确的组合改写，而非照搬表面语法；
   - **混合自动调优（Idea 4）**：实现“结构创新”与“参数精调”的最优解耦——LLM 擅长跨层结构决策（例如设计 Online Softmax 融合结构、引入双缓冲异步流水线），但不擅长靠文本直觉猜测 `BLOCK_M=64/128`、`num_warps=4/8`、`num_stages=2/3/4` 哪组离散参数刚好不触发寄存器溢出；把高层结构交给 LLM、把离散超参与分块尺寸交给 Autotuner 穷举或束搜索，即可兼得高上限与高稳定性。

</div>
</details>

<div class="next-section" markdown="1">

至此，CS149 模块 II（AI 推理、专用芯片、Tile 编程、数据中心集群与自动性能优化）完整收官！你可以前往 [Asst 5：自定义高性能 GPU Kernel 实战导读](../lab-asst5-kernels/) 亲手演练极限优化，或继续进入模块 III [Lecture 14：多核缓存一致性——Snooping（MSI/MESI）与 Directory 协议 →](../lec14-coherence/)，探索多核共享内存背后的硬件一致性世界。

</div>
