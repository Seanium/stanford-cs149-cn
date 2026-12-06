本精学导读面向 **Stanford CS149 Lecture 10: Hardware Specialization**（完整 71 页官方幻灯片逐页精译见 [讲义精译版 →](../../lec10-accelerators/)）。在前面 9 讲极力压榨多核 CPU、SIMD 与通用 GPU 的软件性能之后，本讲抛出一个直击体系结构命门的追问：**当软件侧的分块、融合与量化均已逼近极限时，为什么通用 CPU 乃至传统 GPU 依然天生低效？** 我们将从物理功率恒等式出发，穿透 **指令控制摊销**、**浮点尾数平方缩放**、**NVIDIA Hopper / Blackwell 异步张量微架构**、**Google TPU 脉动阵列时空波前方程**、**AWS Trainium 显式片上 SRAM（SBUF / PSUM）** 以及 **Plasticine 可重构数据流** 六大核心维度，构建现代 AI 芯片设计的第一性原理心智模型。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">物理根因 · 功耗墙与双重能耗税</div>
    <p>拆解 Dally 与 Horowitz 能耗账本：为何纯算术仅占 6% 能耗，而指令供给与片外 DRAM 搬运吞噬了 90% 以上的能量。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">GPU 演进 · Tensor Core 到 TMEM</div>
    <p>追踪 A100 → H100 → B100：Tensor Core 算力占比升至 98%，TMA 与 TMEM 如何瓦解传统 32 线程 Warp 编程模型。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">专用硅片 · 脉动阵列与显式 SRAM</div>
    <p>严格推导权重驻留阵列的错位方程与利用率公式，剖析 TPU 与 AWS Trainium 抛弃硬件 Cache 改用显式 SRAM 的物理必然。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">空间数据流 · Plasticine 与硬件彩票</div>
    <p>理解无指令流 PCU/PMU 阵列如何以 MetaPipeline 原生融合 FlashAttention，并审视“硬件彩票”带来的算法-硬件耦合边界。</p>
  </div>
</div>

---

## 一、核心脉络与直觉建立：为何专用硬件是能效墙下的唯一出路？

### 1.1 能耗受限时代的物理铁律

无论是电池供电、无风扇被动散热的移动终端，还是动辄部署数十万颗加速卡、逼近吉瓦级（1 GW）供电与制冷极限的 AI 超级数据中心，现代计算系统的硬约束早已从“晶体管数量”转移为 **能量**（$\text{Energy} = \text{Power} \times \text{Time}$）与 **固定功耗上限**（TDP）。将功率写成性能与单操作能耗的乘积：

$$
\text{Power}_{\text{fixed}} = \frac{\text{Ops}}{\text{second}} \times \frac{\text{Joules}}{\text{Op}} \implies \text{Performance}\;\left(\frac{\text{Ops}}{\text{s}}\right) = \frac{\text{Power}_{\text{fixed}}}{E_{\text{op}}}
$$

这一恒等式直指体系结构演进的唯一杠杆：**当芯片与数据中心的功率上限被锁定，持续提升算力的唯一物理路径，就是把完成单次有效操作的能耗 $E_{\text{op}}$ 压低一到三个数量级。** 这正是硬件设计超越多核 CPU 与通用 GPU、全面走向 **硬件专用化**（Hardware Specialization）的根本动因。

<div class="intuition-box" markdown="1">
<div class="box-label">第一性原理直觉 · 专用化的两步“减法”</div>

通用处理器之所以昂贵，并非因为加法器或乘法器本身费电，而是为了支持 **任意不可预测的控制流与访存模式**，芯片被迫维持庞大的“行政官僚机构”（取指、TLB、乱序重命名、记分牌、多端口寄存器堆与带 Tag 比较器的多级 Cache）。硬件专用化本质上是两步持续的“减法”：

1. **做大算术原语粒度，摊薄控制税**：用单条粗粒度指令（如 $4\times 4$ MMA、$16\times 16$ WGMMA、$128\times 128$ 脉动阵列指令，直至彻底取消指令流）驱动成百上千次乘加；
2. **空间化数据通路，消除搬运税**：把多级隐式缓存替换为软件显式管理的片上 SRAM 与相邻计算单元间的硬连线直传，让数据留在原地或沿固定物理链路流式复用。

</div>

### 1.2 从通用 CPU 到固定功能 ASIC：效率与可编程性权衡谱系

硬件架构并非非黑即白的二元选择，而是一条连续的 **能效—可编程性帕累托前沿**。沿这条谱系向右移动，芯片不断放弃通用灵活性，以换取数量级的 $\text{Perf/Watt}$ 与 $\text{Perf/mm}^2$ 跃升：

- **通用多核 CPU**（1x 基准）：拥有最高可编程性与最强单线程延迟优化，但控制与缓存逻辑占据过半硅片面积。
- **吞吐导向 GPU**（约 10x 能效）：通过 SIMT 宽数据并行摊销取指译码成本，前提是负载具备规则宽并行且处于计算受限区（详见 [Lecture 07：GPU 架构与 CUDA](../lec07-gpuarch/)）。
- **可编程 DSP**（如 Qualcomm Hexagon）：精简指令流控制路径，采用 **VLIW**（超长指令字，单条指令并行编码多个异构操作，区别于 SIMD 的同构操作），例如 Hexagon 在 FFT 最内层循环中每周期可发射 29 个等价 RISC 操作。
- **领域专用加速器 DSA**（约 20x 起步，如 Google TPU、AWS Trainium）：将核心数据通路固化为巨型矩阵乘单元与显式片上缓冲，仅通过高层领域语言（如 XLA、NKI、Triton）暴露有限编程接口。
- **可重构逻辑 FPGA**（约 50x 潜力，争论犹存）：介于处理器与 ASIC 之间的中间形态。底层由可编程 **查找表**（LUT，如 Xilinx Virtex-7 的 6 输入 LUT6 本质是一个 64 项真值表，8 个 LUT6 级联即可在 3 级延迟内构造 40 输入与门）、触发器（Flip-Flop）及可编程互连构成；现代云端 FPGA（如 AWS EC2 F1/F2）还大量集成硬核 SRAM、DSP 乘法块与 ARM/RISC-V 核，但使用 Verilog 等硬件描述语言开发门槛高昂。
- **固定功能 ASIC**（100x–1000x 能效）：针对单一算法完全固化数据通路与状态机（如视频 H.264 编解码、相机 RAW 管线、或 D. E. Shaw 专为蛋白质分子动力学打造的 Anton 超算——Anton 1 集成了 512 颗定制粒子互作 ASIC 与定制低延迟网络，Anton 3 相比同期 GPU 快约 20 倍）。代价是零通用可编程性，且流片设计、验证与掩膜成本高达数千万至数亿美元。

![效率与可编程性权衡谱系（Slide 19，Pat Hanrahan 设计）：横向对比从能效优化 CPU、吞吐导向 GPU（约 10 倍）、可编程 DSP、领域专用加速器如 Google TPU（约 20 倍）、FPGA 可重构逻辑（约 50 倍待定）到固定功能 ASIC（100–1000 倍）的能效跃迁与编程难度权衡。](/assets/images/accelerators_s19.png)

### 1.3 AI 模型的统一本质：数据流图与“理想 AI 加速器”五大准则

无论上层应用是机器翻译、视觉目标检测还是具身机器人控制，现代深度学习模型在底层都统一规约为一张由 **GEMM、Pooling、SoftMax 与残差 Sum** 组成的有向无环 **数据流图**（Dataflow Graph）。

![AI 模型本质上是数据流图（Slide 25）：上层多模态 AI 应用底层统一映射为 GEMM、Pooling、SoftMax 与残差 Sum 组成的张量计算数据流图。](/assets/images/accelerators_s25.png)

基于“GEMM 算术本身极其廉价，而数据搬运在硅片面积、功耗瓦数与纳秒延迟三个维度都极其昂贵”这一观察，Lecture 10 提炼出衡量一切现代 AI 芯片的 **理想 AI 加速器五项架构准则**：

| 理想架构特性 | 核心工程动机 | 解决的物理瓶颈 |
| :--- | :--- | :--- |
| **分块张量原语**（Tiled Tensors，如 $16\times 16$、$32\times 32$） | 最大化 GEMM 峰值 TFLOPS，极度压低指令控制开销 | 突破取指/译码/调度前端能耗墙 |
| **异步计算**（Asynchronous Compute） | 非阻塞发射后续计算操作，避免同步停顿气泡 | 重叠计算延迟与片上数据准备 |
| **异步片外访存**（Asynchronous Memory Access） | 专用硬件 DMA 后台搬运下一块 Tile | 隐藏数百纳秒 HBM 延迟，达成计算-访存重叠 |
| **异步片间通信**（Asynchronous Chip-to-Chip Comm.） | 非阻塞执行跨卡集合通信与点对点传输 | 重叠计算、访存与多卡集群通信（衔接 [L12](../lec12-aidatacenter/)） |
| **计算单元间直接通信**（CU-to-CU Comm.） | 算子融合与硬件流水化（Streaming Dataflow） | 彻底消除中间张量往返片外 HBM 的带宽与能耗税 |

### 1.4 本讲在 CS149 全栈知识图谱中的坐标

本讲承接 [Lecture 09：深度神经网络推理特征](../lec09-dnninference/) 提出的 Roofline 访存墙与算子融合需求，向下揭示通用硬件无法靠软件突破的物理天花板，并直接为 [Lecture 11：专用 AI 加速器编程（Tile / NKI / Triton）](../lec11-proghardware/)、[Written Assignment 3（Line Buffer 与 Meta-Pipelining）](../written3/) 以及 [Asst 4：AWS Trainium2 NKI 实战](../lab-asst4-trainium2/) 铺设完整的微架构底座。

---

## 二、关键机制、数学推导与代码剖析

### 2.1 双重能耗税定量拆解与指令控制摊销公式

在现代超标量 CPU 上执行单条标量指令，必须依次经历 **9 步繁重开销**：虚实地址转换与 I-Cache 取指 → 指令译码为 uop → 依赖与流水线冒险检查 → 仲裁可用执行资源 → 控制寄存器堆 SRAM 读操作数 → 搬运至 ALU → **真正执行算术** → 搬回寄存器堆 → 控制寄存器堆 SRAM 写回。

Dally 等人（2008）的经典嵌入式处理器能耗剖面表明，**指令供给占 42%、数据供给占 28%、时钟与控制占 24%，真正消耗在算术逻辑本身上的能量仅占 6%**。Hameed 等人（ISCA 2010）对 H.264 视频编码（覆盖 IME、FME、帧内预测/DCT/量化与 CABAC 四个阶段）的实测更给出了残酷结论：**即便已经使用 SIMD+VLIW 向量化，功能单元（FU）的能耗占比依然微乎其微**，绝大多数能量仍被取指缓存（IF）、寄存器堆（RF）、流水线控制（Ctrl）、级间寄存器（Pip）与数据缓存（D-Cache）吞噬。在 FFT 基准上（Chung et al., MICRO 2010），GPU 核的面积效率仅比 CPU 高约 5–7 倍，而定制 ASIC 以仅约 **1/1000 的芯片面积** 与 **1/100 的功耗** 即可达到同等性能。

结合 Mark Horowitz（ISSCC 2014，TSMC 45nm 工艺）与 Bill Dally / Tom Olson 在讲义 Slides 31 & 34 给出的权威量级数据，可以列出一张硬件工程师必须烂熟于心的 **硅片能耗与面积账本**：

| 硬件操作类别 | 典型能耗（45nm / 讲义量级） | 典型硅片面积（45nm） | 相对 8-bit 整数加法能耗倍数 | 架构工程含义 |
| :--- | :---: | :---: | :---: | :--- |
| **8b 整数加法**（8b Add） | $0.03\text{ pJ}$ | $36\;\mu\text{m}^2$ | $1\times$ | 算术成本的物理下界 |
| **8b 整数乘法**（8b Mult） | $0.2\text{ pJ}$ | $282\;\mu\text{m}^2$ | $\sim 6.7\times$ | INT8 高密度推理阵列基石 |
| **16b 浮点加法**（FP16 Add） | $0.4\text{ pJ}$ | $1360\;\mu\text{m}^2$ | $\sim 13\times$ | 对阶移位与规格化推高面积 |
| **16b 浮点乘法**（FP16 Mult） | $1.1\text{ pJ}$ | $1640\;\mu\text{m}^2$ | $\sim 37\times$ | 较 FP32 乘法节能 $3.3\times$、省面积 $4.7\times$ |
| **32b 浮点加法**（FP32 Add） | $0.9\text{ pJ}$ | $4184\;\mu\text{m}^2$ | $30\times$ | 面积超过 32b 整数加法的 $30\times$ |
| **32b 浮点乘法**（FP32 Mult） | $3.7\text{ pJ}$ | $7700\;\mu\text{m}^2$ | $\sim 123\times$ | 算术部件中最昂贵的硅片消费者 |
| **读 32-bit 局部 SRAM**（8 KB） | $5\text{ pJ}$ | — | $\sim 167\times$ | 一次小缓存读已贵过 25 次 8b 乘法 |
| **读 64-bit 局部 SRAM**（1 mm） | $\sim 26\text{ pJ}$ | — | $\sim 867\times$ | 片上 1 mm 走线与灵敏放大器开销 |
| **读 32-bit / 64-bit DRAM** | $640\text{ pJ}$ / $1200\text{ pJ}$ | — | $>20000\times$ | **片外访存比算术贵 3–4 个数量级** |

<div class="formula-card" markdown="1">
<div class="box-label">核心推导 · 指令控制开销摊销定律（Slide 32）</div>

设单条指令前端取指、译码、发射与操作数调度的固定控制开销为 $E_{\text{ctrl}}$，单次半精度（FP16）乘加逻辑本身耗能为 $E_{\text{FMA}}$。当单条指令触发 $N_{\text{FMA}}$ 次融合乘加运算时，可编程性控制开销相对于纯算术能耗的比值为：

$$
R_{\text{ctrl}}(N_{\text{FMA}}) = \frac{E_{\text{ctrl}}}{N_{\text{FMA}} \cdot E_{\text{FMA}}}
$$

代入讲义 Slide 32 的实测估算值（以标量 FP16 FMA 测得 $E_{\text{ctrl}} \approx 20\,E_{\text{FMA}}$）：

1. **标量 FP16 FMA**（$N_{\text{FMA}} = 1$）：$R_{\text{ctrl}} = \mathbf{2000\%}$——每花 1 焦耳做算术，就要白烧 20 焦耳用于解释和调度指令；
2. **4 维点积 DP4**（$N_{\text{FMA}} = 4$）：$R_{\text{ctrl}} = 2000\% / 4 = \mathbf{500\%}$——控制税缩小 4 倍，但依然是计算本身的 5 倍；
3. **$4\times 4$ 矩阵乘加 MMA**（$N_{\text{FMA}} = 4^3 = 64$）：理论摊销 $2000\% / 64 = 31.25\%$，叠加局部矩阵块寄存器复用后降至仅 **$\mathbf{27\%}$**；
4. **$128\times 128$ 脉动阵列指令**（如 TPU / Trainium 单条 `matrix_multiply` 触发数百万次 MAC）：控制开销直接跌破 **$0.1\%$**。

</div>

### 2.2 数值数据格式与尾数位宽的平方级硬件红利

回顾 IEEE 754 标准浮点数编码公式（单精度 FP32 为例，$W_M = 23$）：

$$
\text{Value} = (-1)^S \times \left(1 + M \times 2^{-W_M}\right) \times 2^{(E - \text{bias})}
$$

在 CMOS 数字电路中，浮点乘法的核心瓶颈是一个 $(W_M + 1) \times (W_M + 1)$ 位无符号定点乘法器阵列（含隐含前导位 `1`），其晶体管面积与翻转功耗近似按 **有效尾数位宽的平方** 缩放：

$$
\text{Area}_{\text{mult}} \propto (W_M + 1)^2, \qquad E_{\text{mult}} \propto (W_M + 1)^2
$$

这一平方律直接解释了现代 AI 加速器为何围绕 **指数位 $E$（动态范围）** 与 **尾数位 $M$（相对精度）** 疯狂创新：

| 数值格式 | 位宽分配（S / E / M） | 乘法器相对规模 $(W_M+1)^2$ | 相对 FP32 面积缩减 | 动态范围与 AI 工程定位 |
| :--- | :---: | :---: | :---: | :--- |
| **FP32** | 1 / 8 / 23 | $24^2 = 576$ | $1\times$ | $10^{-38}\text{–}10^{38}$；高精度主权重与矩阵乘累加器基准 |
| **FP16** | 1 / 5 / 10 | $11^2 = 121$ | $\sim 4.8\times$ | $6\times 10^{-5}\text{–}6\times 10^{4}$；指数窄，训练极易梯度下溢，需 Loss Scaling |
| **BF16** | 1 / 8 / 7 | $8^2 = 64$ | **$9\times$** | **保留完整 FP32 指数范围**，砍掉低位尾数换取 9 倍乘法器红利，成为训练事实标准 |
| **FP8 E4M3** | 1 / 4 / 3 | $4^2 = 16$ | **$36\times$** | $0\text{–}448$；牺牲范围保 3 位尾数精度，专攻前向传播权重与激活 |
| **FP8 E5M2** | 1 / 5 / 2 | $3^2 = 9$ | **$64\times$** | $0\text{–}57344$；复用 FP16 级 5 位指数范围，专攻动态跨度极大的反向梯度 |
| **INT8** | 1 / 0 / 7 | $8^2 = 64$（无对阶逻辑） | $>15\times$（含加法器） | $0\text{–}127$ 精确整数；省去浮点指数对齐与规格化，支撑极高密度推理 |

![数值数据格式位宽、动态范围与精度对比（Slide 33，Bill Dally）：展示 FP32、FP16、Int32/16/8、BF16 以及 FP8（E4M3 与 E5M2）的符号位、指数位与尾数位切分，直观呈现精度与动态范围的硬件工程权衡。](/assets/images/accelerators_s33.png)

> **关键工程实践——混合精度累加**：矩阵乘法 $D = A \times B + C$ 几乎总是采用 **低精度输入（FP16 / BF16 / FP8）+ 高精度累加（FP32）**。原因在于，点积规约长度 $K$ 可达数千，若用 FP16/BF16 直接累加，微小增量会被“大数吃小数”截断（Swamping）；而浮点加法器面积远小于宽位乘法器，且在矩阵分块内多个乘积可经融合树累加到 FP32，以极小面积代价换取数值稳定性。

### 2.3 NVIDIA GPU 专用化跃迁（A100 → H100 → B100）与底层代码剖析

回顾 2015–2025 年 NVIDIA 单卡稠密算力演进（Slides 42–43）：通用 FP32 算力增长趋于平缓，而 **Tensor Core 在整卡算力中的占比已从 V100 的 89%、A100 的 94%、H100 的 96% 一路飙升至 B200 的 98%**（至 GB200/GB300 的 FP4 更冲上 10,000–15,000 TFLOP/s）。在 H100 全芯片（144 SM 满血架构、TSMC 4nm、800 亿晶体管、80 GB HBM3）上，Tensor Core 提供 **989 TFLOPS（FP16）**，而传统 SIMD 单元仅剩 **134 TFLOPS（FP16）与 67 TFLOPS（FP32）**。这迫使 GPU 微架构发生三代剧烈重构：

1. **A100（Ampere，108 SM，1.4 GHz）**：每 SM 配备 4 个第三代 Tensor Core（单指令 $8\times 4 \times 4\times 8$ FP16/FP32 MMA），全卡 312 TFLOPS（相对 FP32 19.5 TFLOPS 达 16 倍）；支持结构化稀疏、`cp.async` 异步拷贝（但多维地址仍需全部 Warp 线程在寄存器中逐一计算）与 L2 Residency 控制。
2. **H100（Hopper，第四代 Tensor Core，单 SM 吞吐较 A100 提升 3 倍）**：
   - **三级硬件层级扩张**：在 Thread Block（对应 SM，256 KB Shared Memory / 256 KB RF 分属 4 个 64 KB 子核）与 Grid（GPU，80 GB HBM / 50 MB L2）之间，新增 **Thread Block Cluster**（最多 16 个 Block，硬件保证并发驻留于独立 SM 并可通过 SM-to-SM 网络直接访问 **Distributed Shared Memory**）。
   - **TMA（Tensor Memory Accelerator）**：彻底取代 A100 时代消耗大量线程整数指令的 `LDGSTS`。仅需 **单个线程** 传入包含基址、张量宽高与块尺寸的 **Copy Descriptor**，TMA 硬件即自主完成多维地址生成、边界处理、异步 Global→SMEM 搬运，并在完成后自动更新硬件同步屏障（`mbarrier`）。
3. **Blackwell B100（第五代 Tensor Core）——为什么宣告“No More Warps”？**
   - 在 H100 上，Tensor Core 仍与 SIMD 共享每 SM 256 KB 通用寄存器堆（RF）。到了 B100，Tensor Core 算力与低精度（FP4/FP8）吞吐再度暴涨，**多端口通用寄存器堆的读写带宽与动态功耗成为死锁瓶颈**。
   - Blackwell 干脆将 Tensor Core 数据通路与通用 RF 解耦：引入独立专用片上累加存储 **TMEM（Tensor Memory）**，Tensor Core 直接从 **TMEM 读写 $A/D$**、从 **SMEM 读取 $B$**，完全绕开 RF！
   - 更具颠覆性的是执行模型剧变：**发射一条异步矩阵乘指令不再需要 32 个线程以 Warp 锁步拼凑操作数，仅需单个线程即可发射**（Slide 45：“Not your father's CUDA”）。

下面这段浓缩自 Slide 45 的 **Blackwell B100 底层 PTX 异步张量核编程四步曲**，直观展示了现代 GPU 如何从“多线程 SIMT 标量编程”演化为“单线程异步描述符 + 硬件屏障编排”：

```ptx
// Blackwell B100 Tensor Core 底层异步执行四步曲（单线程发射，绕过通用 RF）
// Step 1: 分配专用片上 Tensor Memory (TMEM) 与张量描述符
tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [tmem_addr], 128;

// Step 2: 仅由单线程调用 TMA 异步将 HBM 多维 Tile 流式预取至 SMEM，并绑定 mbarrier
cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes
    [smem_tile_b], [tma_desc_b, {coord_x, coord_y}], [mbar_load];
// 等待本轮 DMA 事务字节数到达阈值（可与上一轮 MMA 双缓冲重叠）
mbarrier.try_wait.parity.shared::cta.b64 [mbar_load], phase;

// Step 3: 单线程非阻塞发射异步 MMA（操作数直驻 TMEM 与 SMEM，无需 32 线程 Warp 协作！）
tcgen05.mma.cta_group::1.kind::f16
    [tmem_d], [tmem_a], smem_desc_b, idesc, enable_accum;
tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [mbar_mma];

// Step 4: 显式定序与退役，确保异步流水全部落定后再将结果从 TMEM 写回
tcgen05.fence::after_thread_sync;
```

正因底层硬件如此高度异步化与碎片化，手写裸 CUDA / PTX 已难以维系，产业界迅速收敛至 **分块张量 DSL**（Slide 46）：**ThunderKittens**（Stanford 极简 16x16 Tile CUDA 原语）、**CuTe-DSL**（Python 版 CUTLASS）、**OpenAI Triton**、**Mojo**（编译期元编程适配异构 GPU）与 **Mosaic GPU**（JAX 显式多缓冲流水接口）。

用 1.3 节的五项理想准则检验现代 NVIDIA GPU（Slide 47）：GPU 已全面补齐 **分块张量**、**异步计算**（`mma_async`）与 **异步访存**（`TMA + TMEM`）三项，但在 **原生硬件异步片间通信融合** 与 **任意计算单元间流式直连**（目前仅由 Thread Block Cluster 部分探索）上，仍背负着通用架构的历史包袱。

### 2.4 脉动阵列（Systolic Array）时空波前方程与大矩阵分块映射

为了彻底甩掉 Warp 调度器与通用寄存器堆的硅片包袱，Google TPU（Jouppi et al., ISCA 2017）与 AWS Trainium 直接以 **二维权重驻留脉动阵列**（2D Weight-Stationary Systolic Array）作为绝对核心。观察 Google TPU v1 芯片面积账本（Slide 51）：**24 MiB 局部激活统一缓冲区（Unified Buffer）占 29%、$256\times 256$ 矩阵乘法单元（64K MAC/周期）占 24%、4 MiB 32-bit 累加器占 6%、激活流水线占 6%，而全部控制逻辑仅占区区 2%！** 整颗芯片只靠 5 条极简粗粒度 CISC 指令驱动：`read host memory`、`write host memory`、`read weights`、`matrix_multiply / convolve`、`activate`。

#### 1. 权重驻留（WS）微架构与逐拍波前图解

以 Slides 52–58 的 $4\times 4$ 阵列计算 $Y = W X$ 为例：每个处理单元 $\text{PE}(r, c)$（$0 \le r, c < N$）仅含 1 个权重寄存器（配后台预加载用的影子寄存器）、1 个乘加器、1 个东向激活流水寄存器和 1 个南向部分和流水寄存器——**无取指器、无译码器、无分支单元、无多端口 RF**。

```text
                    Weights FIFO（预加载权重，可借影子寄存器后台双缓冲）
                       │           │           │           │
                       ▼           ▼           ▼           ▼
   t=0: x0 ────►┌──────────┐┌──────────┐┌──────────┐┌──────────┐
                │ PE(0,0)  ││ PE(0,1)  ││ PE(0,2)  ││ PE(0,3)  │
                │ [ w00 ] ─┼► [ w10 ] ─┼► [ w20 ] ─┼► [ w30 ]  │ ──► 激活 x 逐拍右移
                └────┬─────┘└────┬─────┘└────┬─────┘└────┬─────┘
                     ▼ psum      ▼ psum      ▼ psum      ▼ psum
   t=1: x1 ────►┌──────────┐┌──────────┐┌──────────┐┌──────────┐
                │ PE(1,0)  ││ PE(1,1)  ││ PE(1,2)  ││ PE(1,3)  │
                │ [ w01 ] ─┼► [ w11 ] ─┼► [ w21 ] ─┼► [ w31 ]  │
                └────┬─────┘└────┬─────┘└────┬─────┘└────┬─────┘
                     ▼ psum      ▼ psum      ▼ psum      ▼ psum
   t=2: x2 ────►┌──────────┐┌──────────┐┌──────────┐┌──────────┐
                │ PE(2,0)  ││ PE(2,1)  ││ PE(2,2)  ││ PE(2,3)  │
                │ [ w02 ] ─┼► [ w12 ] ─┼► [ w22 ] ─┼► [ w32 ]  │
                └────┬─────┘└────┬─────┘└────┬─────┘└────┬─────┘
                     ▼ psum      ▼ psum      ▼ psum      ▼ psum
   t=3: x3 ────►┌──────────┐┌──────────┐┌──────────┐┌──────────┐
                │ PE(3,0)  ││ PE(3,1)  ││ PE(3,2)  ││ PE(3,3)  │
                │ [ w03 ] ─┼► [ w13 ] ─┼► [ w23 ] ─┼► [ w33 ]  │
                └────┬─────┘└────┬─────┘└────┬─────┘└────┬─────┘
                     ▼           ▼           ▼           ▼
                ┌──────────┐┌──────────┐┌──────────┐┌──────────┐
                │  Acc 0   ││  Acc 1   ││  Acc 2   ││  Acc 3   │ ◄── 多组 32-bit 累加器 SRAM
                │ (y0 汇入)││ (y1 汇入)││ (y2 汇入)││ (y3 汇入)│     容纳连续流出的多列输出
                └──────────┘└──────────┘└──────────┘└──────────┘

   【单个 PE(r,c) 极简硬件数据通路】
                  psum_in (from North)
                          │
                          ▼
       x_in ──►[Reg]──►(× w_{c,r})──►(+)──►[Reg]──► psum_out (to South)
                 │
                 └─────────────────────────► x_out (to East)
```

#### 2. 精确错位方程、利用率公式与权重加载隐藏边界

<div class="formula-card" markdown="1">
<div class="box-label">核心推导 · 脉动阵列波前对齐与硬件利用率方程</div>

考察 $N \times N$ 权重驻留阵列计算 $Y = W X$，其中 $W \in \mathbb{R}^{N\times N}$，$X \in \mathbb{R}^{N\times M}$（$M$ 为输入列数，即 Batch 或 Token 数）。第 $c$ 列负责累加输出元素 $y_{c, m} = \sum_{r=0}^{N-1} w_{c, r}\, x_{r, m}$：

1. **时空相遇条件（推导输入错位 Skew）**：
   设第 $m$ 列的首元素 $x_{0, m}$ 在周期 $t = m$ 注入 $\text{PE}(0, 0)$。它逐拍右移至 $\text{PE}(0, c)$ 的时刻为 $t = c + m$；随后首项部分和逐拍下移 $r$ 行抵达 $\text{PE}(r, c)$ 的时刻必然为：
   $$
   t_{\text{meet}}(r, c, m) = r + c + m
   $$
   为了使第 $r$ 行的激活值 $x_{r, m}$ 横跨 $c$ 列后 **精准在同一时钟周期** 与部分和相遇，其左边界注入时刻必须满足 $t_{\text{inject}}(r, m) + c = r + c + m$，即：
   $$
   t_{\text{inject}}(r, m) = r + m
   $$
   这严格证明了：**第 $r$ 行输入必须比第 $0$ 行延迟 $r$ 拍（形成对角线波前）**，这正是 TPU 中 `Systolic Data Setup` 硬件单元的职责。

2. **纯计算总周期与有效硬件利用率 $\eta_{\text{WS}}$**：
   最早有效乘加发生在 $(0,0,0) \Rightarrow t_{\text{start}} = 0$；最晚有效乘加发生在 $(N-1, N-1, M-1) \Rightarrow t_{\text{end}} = 2N + M - 3$。因此包含 $N-1$ 拍启动灌满（Ramp-up）与 $N-1$ 拍排空（Drain）的总计算周期为：
   $$
   T_{\text{compute}} = (t_{\text{end}} - t_{\text{start}}) + 1 = 2N + M - 2
   $$
   总有效 MAC 数为 $N^2 M$，而 $N^2$ 个 PE 在 $T_{\text{compute}}$ 拍的理论峰值 MAC 数为 $N^2 (2N + M - 2)$，故有效硬件利用率为：
   $$
   \eta_{\text{WS}}(N, M) = \frac{M}{M + 2N - 2}
   $$

3. **后台影子权重寄存器的完全隐藏条件**：
   若无影子寄存器，每次切换 $N\times N$ 权重块必须额外串联 $N$ 拍移位加载，总耗时退化为 $T_{\text{no-shadow}} = 3N + M - 2$。配备双缓冲影子寄存器后，背靠背流式计算中发射完当前 $M$ 列激活需要 $M$ 拍，后台加载下一权重块需要 $N$ 拍，因此完全隐藏权重加载开销的充要条件为：
   $$
   M \ge N
   $$

</div>

以标准 $N = 128$（TPU v2–v5 / AWS Trainium）代入即可看穿大模型推理的物理真相：单请求自回归 Decode（$M=1$）的阵列利用率仅 $\frac{1}{255} = \mathbf{0.39\%}$；中等批量（$M=128$）仅 $33.5\%$；而长序列 Prefill（$M=4096$）高达 **$\mathbf{94.2\%}$**！

#### 3. SIMD vs 脉动阵列 & 三类数据流横评

| 对比维度 | 传统 SIMD 向量单元 | 权重驻留脉动阵列（WS，如 TPU / Trainium） | 输出驻留脉动阵列（OS） |
| :--- | :--- | :--- | :--- |
| **执行驱动机制** | 控制驱动（依赖集中指令流） | **数据驱动（分布式波前推进）** | 数据驱动（分布式波前推进） |
| **驻留与流动操作数** | 无固定驻留，反复读写中央寄存器堆 | 权重 $W$ 驻留 PE；激活 $X$ 横流，部分和 $P$ 纵流 | 输出部分和 $Y_{ij}$ 驻留 PE；$W$ 与 $X$ 双向流过 |
| **通信拓扑** | 全局通信（经多端口 RF / Cache） | **局部邻近 PE 点对点短连线直连** | 局部邻近 PE 点对点短连线直连 |
| **累加器设计** | 占用通用矢量寄存器 | 集中放置于阵列底部的 32-bit 累加器 SRAM | 必须分散塞入每个 PE（增大单 PE 面积，且排空耗拍） |
| **最优适用负载** | 通用规则向量算子 | $M \gg N$（大 Batch/Prefill）与跨 $K$ 维原地累加 | 归约维 $K \gg N$ 且 $M$ 较小场景 |

#### 4. 大矩阵分块映射与循环次序的生死抉择（Slides 60–63）

当目标计算 $C_{8\times 4096} = A_{8\times 8} \times B_{8\times 4096}$ 远超 $4\times 4$ 阵列规模时，硬件将 $A$ 切为 $2\times 2$ 个 $4\times 4$ 块（$A_{00}, A_{01}, A_{10}, A_{11}$），将 $B$ 切为上下两长条（$B_0, B_1$，各 $4\times 4096$），并借助底部 4096 组累加器分 4 趟完成：

- **Pass 1 & Pass 2（优先归约 $K$ 维完成 $C_0$）**：先加载 $A_{00}$ 流过 $B_0$ 写入累加器，紧接着加载 $A_{01}$ 流过 $B_1$ **直接原地累加到同一批累加器中**，产出最终完整的 $C_0 = A_{00}B_0 + A_{01}B_1$ 并一次性写回片上缓冲；
- **Pass 3 & Pass 4（复用累加器完成 $C_1$）**：清空累加器后依次加载 $A_{10}$ 乘 $B_0$、$A_{11}$ 乘 $B_1$ 原地累加，产出 $C_1$。

**为什么不能先用 $B_0$ 连续算完 $A_{00}B_0$ 和 $A_{10}B_0$？** 若那样排布循环，算完 $A_{00}B_0$ 时 $C_0$ 尚未完成，必须把 4096 列 **32-bit 高精度中间部分和** 刷回 Unified Buffer，等算 $A_{01}B_1$ 时再读回累加，白白付出双倍高位宽读写流量与额外缓冲容量！

#### 5. TPU 能效实测与十年演进规律（Slides 64–65）

在 Jouppi 等人（ISCA 2017）的实测中，TPU v1 相对同期 CPU 的增量能效比（Incremental Perf/Watt）加权平均高达 **$83\times$**（相对 K80 GPU 达 **$29\times$**）；若换装高带宽显存（TPU'），更是飙升至 **$196\times$ CPU / $68\times$ GPU**。回顾 Google TPU 从 2015 年 v1（28nm、3B 晶体管、92 TOPS INT8、75 W）到 2025 年 Q4 **TPU v7p "Ironwood"**（3nm 双芯封装、274.4B 晶体管、4 组 $256^2$ MXU + 8 SparseCores、192 GB HBM、7372 GB/s 带宽、4614 TFLOPS FP8、单 Pod 9216 芯片达 42.5 ExaFLOPS）的十年狂飙，可以读出两条清晰趋势：**一方面矩阵引擎规模回归 $256\times 256$ 并全面引入 FP8 与原生 3D Torus 片间互连；另一方面专门加入数据流 SparseCores，以补齐脉动阵列在 Embedding 稀疏查表上的短板。**

### 2.5 AWS Trainium 显式 SRAM、Plasticine 数据流与硬件彩票

#### 1. AWS Trainium / NeuronCore：为何显式软件管理 SRAM 击败硬件 Cache？

作为 CS149 第 11 讲与 Asst 4 的实战芯片，AWS Trainium / Trainium2 的核心计算单元 **NeuronCore** 将“异构专用引擎 + 显式片上存储”做到了极致：内部集成异步并发的 **Tensor Engine**（$128\times 128$ 脉动阵列）、**Vector Engine**（128 通道 SIMD，专攻 Reduce/Norm）、**Scalar Engine**（128 通道硬件超越函数 `exp`/`GELU`/`rsqrt`）与 **GpSimd Engine**，并彻底移除传统硬件数据缓存，改用两级软件显式控制的片上 SRAM：

```text
  ┌─────────────────────────────────────────────────────────────────────┐
  │                       Off-Chip HBM3 / HBM2e                         │
  └──────────────────────────────▲──────────────────────────────────────┘
                                 │ 异步多维 DMA 引擎（nisa.dma_copy 双缓冲）
  ┌──────────────────────────────▼──────────────────────────────────────┐
  │        SBUF (State Buffer) —— 24 MB (v2) / 28 MB (v3) 显式 SRAM     │
  │     物理硬切为 128 个 Partition (P = 0..127) × 扁平 Free 维         │
  │    【零 Tag 阵列 · 零冲突缺失 · 物理一对一硬连线至 128 行引擎】       │
  └───┬──────────────────────▲──────────────────────▲───────────────▲───┘
      │ 128 行直连            │                      │               │
      ▼ (BF16/FP16/FP8)      │ 写回/读取             │ 写回/读取      │
 ┌────────────────────┐      │                      │               │
 │   Tensor Engine    │      │                      │               │
 │  128×128 脉动阵列   │      │                      │               │
 │ (nc_matmul / GEMM) │      │                      │               │
 └─────────┬──────────┘      │                      │               │
           │ FP32 累加       │                      │               │
           ▼                 │                      │               │
 ┌────────────────────┐      │               ┌──────┴───────┐ ┌─────┴───────┐
 │ PSUM (2 MB, FP32)  ├──────┴──────────────►│Vector Engine │ │Scalar Engine│
 │ 128 Partitions ×   │ Bank i 累加的同时     │128 通道 SIMD │ │128 通道非线性│
 │ 8 Banks (512 FP32) │ Bank i-1 并行排空融合 │(Reduce/Norm) │ │(Exp/GeLU)   │
 └────────────────────┘                      └──────────────┘ └─────────────┘
```

为何 TPU（Unified Buffer）、Trainium（SBUF / PSUM）与 Blackwell（SMEM / TMEM）不约而同地用 **显式片上 Scratchpad SRAM** 取代硬件 Cache？根本原因来自四项硬物理优势：

1. **消除 Tag 与相联比较器的面积/能耗税**：硬件多路组相联 Cache 需为每条 Cache Line 维护 Tag SRAM、状态位与并行比较器，额外消耗 **15%–30% 面积与动态功耗**；显式 SRAM 零 Tag、直接物理寻址，同等硅片可塞入更大容量。
2. **100% 周期确定性，零 Conflict Miss**：矩阵跨步常为 2 的幂次（如 1024、4096），在组相联 Cache 中极易映射到同一 Set 引发灾难性抖动；AI 张量分块访问模式在编译期完全静态已知，软件规划地址即可保证零冲突缺失。
3. **拓扑硬连线直达与高维异步 DMA**：SBUF 的 128 个物理 Partition 与 128 行 Tensor/Vector/Scalar 引擎一对一硬连线，无需耗电的全互联 Crossbar 即可释放数十 TB/s 本地带宽；多维 DMA 引擎精准搬运 2D/4D Tile 到双缓冲槽位，远胜只会猜测线性步长的硬件预取器。
4. **读写与累加物理分离**：SBUF 存放输入与中间激活，独立多 Bank 的 PSUM 专供 FP32 累加。当 Tensor Engine 向 Bank $i$ 写入当前 GEMM 累加值时，Vector/Scalar Engine 可并行从 Bank $i-1$ 排空上一块结果并就地做 Bias + GeLU 融合。

#### 2. Plasticine 可重构数据流架构：彻底取消指令流与 MetaPipeline

即便在 TPU 与 Trainium 上，算子间仍需经由指令队列驱动并在大块片上缓冲中倒手。Stanford 提出的 **Plasticine 可重构数据流架构**（Prabhakar, Zhang et al., ISCA 2017，亦为 SambaNova 架构学术源头）迈出了最激进的一步：**完全取消指令流，将 AI 计算图拆解为 `map`、`filter`、`reduce`、`GEMM` 等并行模式，直接空间铺展到芯片的棋盘状硬件阵列中。**

![AI 模型向可重构数据流架构的映射（Slide 68，Prabhakar, Zhang 等，ISCA 2017）：展示 PyTorch 计算图经由 map、filter、reduce、GEMM 并行模式降级并空间映射到 Plasticine 芯片的 PCU（模式计算单元）、PMU（模式存储单元）与 Switch（片上交换开关）阵列的全流程。](/assets/images/accelerators_s68.png)

Plasticine 的三大硬件构件——**PCU**（模式计算单元）、**PMU**（高度分体的片上多缓冲模式存储单元）与 **Switch**（可配置片上开关）——天然满足“理想 AI 加速器”的全部五项准则，带来两大质变：**零取指译码开销**（无指令）与 **极致异步性**（无顺序指令流）。

以 LLM 核心算子 **FlashAttention** 为例（Slide 70）：在数据流架构上，计算链 $QK^T \to \text{Mask} \to \text{Softmax} \to \text{Dropout} \to \times V$ 被空间映射为跨越相邻 PCU/PMU 的 **MetaPipeline（元流水线）**——同一时钟窗口内，Tile 4 正在算 $QK^T$、Tile 3 正在算 Mask、Tile 2 正在算 Softmax、Tile 1 正在算 Dropout、Tile 0 正在乘 $V$，所有 $O(N^2)$ 中间注意力分数仅在相邻 PMU 间经片上开关流式穿梭，全程零 HBM 落盘、零内核启动同步开销！

#### 3. 四大 AI 计算平台架构全景对比

| 架构维度 | 通用多核 CPU | 现代 GPU（H100 / B100） | 脉动阵列 DSA（TPU / Trainium） | 可重构数据流（Plasticine / SambaNova） |
| :--- | :--- | :--- | :--- | :--- |
| **执行驱动模型** | 乱序标量 + 宽 SIMD 指令流 | SIMT Warp + 异步张量指令（B100 单线程 MMA） | 粗粒度张量指令驱动波前脉动阵列 | **无指令流**：纯空间配置 + 数据驱动 |
| **片上存储哲学** | 硬件全自动 L1/L2/L3 Cache | 混合：L1/L2 Cache + 显式 SMEM / TMEM | **纯显式 SRAM**（UB/SBUF + 独立累加器 PSUM） | 分布式细粒度多缓冲 PMU 阵列 |
| **算子融合方式** | 依赖大 Cache 隐式命中 | 手写或编译生成融合 Kernel（如 FlashAttention） | 跨引擎（TE → PSUM → VE/SE）片上流水 | **硬件原生 MetaPipeline 空间直连** |
| **可编程性挑战** | 最低（标准 C/C++） | 中高（依赖 Triton / CUTLASS / ThunderKittens） | 高（依赖 XLA / Neuron 编译器或 NKI） | 最高（依赖数据流图编译器空间布局布线） |

#### 4. 系统架构师的冷思考：硬件彩票（Hardware Lottery）与五大工程误区

Sara Hooker 提出的 **硬件彩票**（Slide 66）揭示了一个发人深省的反馈闭环：TPU 与 Tensor Core 为稠密矩阵乘法（算术强度 $\text{OI} \propto n$）提供了断层式算力红利 → 研究者设计出以稠密 GEMM 为核心的 Transformer → Transformer 统治整个 AI 生态 → 芯片厂商投入千亿美元进一步为稠密矩阵乘特化硬件。这意味着，一个算法在当下胜出，未必因为它具有绝对的数学优越性，而可能只是它买中了当前软硬件栈的“算力头彩”。

在实战设计与调优中，务必警惕以下 **五大高频工程误区（Pitfalls）**：

- **误区 1：以为只要用上 SIMD 就能逼近硬件能效极限**。H.264 与 Dally 能耗账本明确证伪了这一点：即使做了 SIMD，标量/窄向量指令流控制与片外 DRAM 搬运仍吞噬超过 85%–95% 的功耗。
- **误区 2：忽视脉动阵列尺寸 $N$ 对小批量延迟的惩罚**。$256\times 256$ 阵列虽在 Prefill 中极具面积优势，但在 $M=1$ 的单请求 Decode 下仅启动/排空气泡就会将算力利用率压至 $<0.2\%$，因此小 Batch 推理高度依赖 Continuous Batching 或更细粒度的矩阵分块单元。
- **误区 3：用通用 CPU 的“大缓存好”直觉去设计 AI 核循环序**。在 TPU/Trainium 显式 SRAM 上，外层循环若未优先完成 $K$ 维归约，就会被迫把高位宽 FP32 部分和反复刷出读回，瞬间把 Compute-Bound 算子拖垮为 Memory-Bound。
- **误区 4：认为低精度量化只省带宽或只提算力**。W4A16 仅削减片外权重字节流量（在 Roofline 上把算术强度右推 $4\times$），不抬高 FP16 算力顶；而原生 FP8/FP4 同时减半/四分之一化数据搬运 **并** 翻倍/四倍化 Tensor Core 算力峰值，代价是脊点 $I_{\text{ridge}}$ 同步右移，对算子融合要求更严苛。
- **误区 5：盲目迷信“纯定制硬件永远胜出”**。ASIC 极高的 NRE 研发费用（数千万至数亿美元）与数年流片周期使其对算法演化极其脆弱；一旦模型范式转向细粒度非结构化稀疏、动态路由或长上下文检索，缺乏可编程性的死板硬件反而会被淘汰（这也是 TPU v4+ 新增可编程 SparseCores、GPU 维持混合架构的根本原因）。

---

## 三、互动推演实验与深度自测思考题

### 3.1 纸笔互动推演工作台：验证脉动阵列波前与能耗红利

在展开下方自测题之前，建议拿出一张草稿纸完成这两组 3 分钟微推演，将本讲最核心的两个物理方程刻入肌肉记忆：

1. **波前时空坐标追踪**：画一个 $4\times 4$ 脉动阵列，标出每个 $\text{PE}(r, c)$ 的坐标 $(r, c)$。验证当第 $0$ 列输入 $x_{\cdot, 0}$ 按 $t_{\text{inject}}(r, 0) = r$ 注入时：
   - 周期 $t=3$ 时，哪 4 个 PE 同时处于活跃计算状态？（提示：满足 $r + c = 3$ 的反对角线！）
   - 紧接着在 $t=1$ 从第 0 行背靠背注入第 1 列输入 $x_{\cdot, 1}$，检查何时整个 $4\times 4$ 阵列的 **全部 16 个 PE** 首次同时满载，以及为何底部必须配备多组累加器。
2. **能效杠杆敏感度扫频**：在控制开销公式 $R_{\text{ctrl}} = 2000\% / N_{\text{FMA}}$ 中，依次代入 $N_{\text{FMA}} \in \{1, 4, 16, 64, 1024\}$，感受为什么从“向量点积（DP4）”跨入“二维矩阵乘（MMA）”是能效曲线上的真正相变拐点。

### 3.2 高质量工程自测题（含完整定量推导）

<details class="problem-details">
<summary>自测题 1：128×128 脉动阵列的 LLM Decode vs Prefill 利用率与权重加载隐藏条件</summary>
<div class="details-body" markdown="1">

**题目**：某 AI 加速器（类 Google TPU v2–v5 / AWS Trainium Tensor Engine）采用 $N \times N = 128 \times 128$ 的权重驻留（Weight-Stationary）脉动阵列，计算矩阵乘法 $Y = W X$，其中权重块 $W \in \mathbb{R}^{128\times 128}$，输入激活矩阵 $X \in \mathbb{R}^{128\times M}$（$M$ 对应推理 Batch 大小或 Prefill Token 数）。

1. 假设硬件具备 **影子权重寄存器**（Shadow Weight Registers），权重预加载完全被隐藏，推导 $M = 1$（单请求 LLM Decode）、$M = 32$ 与 $M = 2048$（长序列 Prefill）三种场景下的纯计算周期数 $T_{\text{compute}}$ 与硬件有效利用率 $\eta$。
2. 若硬件 **没有** 影子权重寄存器（每次计算前必须停顿 $N = 128$ 周期串行移入 $W$），重新计算 $M = 128$ 与 $M = 2048$ 时的利用率，并量化停顿损失。
3. 在连续处理多个背靠背权重块（具备影子寄存器）的稳态流水下，$M$ 至少需要多大才能完全隐藏下一权重块的加载时间？

**解析与推导**：

1. **带影子寄存器的纯计算周期与利用率**：
   由 2.4 节推导的波前时空相遇方程 $t_{\text{meet}}(r, c, m) = r + c + m$，单块计算总周期数为：
   $$
   T_{\text{compute}} = 2N + M - 2 = 254 + M
   $$
   硬件有效利用率为：
   $$
   \eta = \frac{N^2 M}{N^2 (2N + M - 2)} = \frac{M}{M + 254}
   $$
   代入三个 $M$ 值：
   - **$M = 1$**（单请求 Decode）：$T_{\text{compute}} = 255\text{ cycles}$，$\eta = \frac{1}{255} \approx \mathbf{0.392\%}$；
   - **$M = 32$**（小批量 Decode）：$T_{\text{compute}} = 286\text{ cycles}$，$\eta = \frac{32}{286} \approx \mathbf{11.19\%}$；
   - **$M = 2048$**（长序列 Prefill）：$T_{\text{compute}} = 2302\text{ cycles}$，$\eta = \frac{2048}{2302} \approx \mathbf{88.97\%}$。

   *工程启示*：即便片外显存带宽无限大，只要 Batch 太小，仅凭 $128\times 128$ 脉动阵列自身的启动/排空气泡就会让算力利用率跌破 1%。这解释了为何大尺寸脉动阵列高度依赖 Continuous Batching，而面向低延迟推理的架构往往倾向采用更小粒度的矩阵块组合。

2. **无影子寄存器时的停顿代价**：
   每次切换权重需额外串联 $N = 128$ 拍加载，总周期变为 $T_{\text{no-shadow}} = 3N + M - 2 = 382 + M$：
   - **$M = 128$**：$\eta_{\text{no-shadow}} = \frac{128}{510} = \mathbf{25.10\%}$（对比带影子寄存器的 $\frac{128}{382} = 33.51\%$，有效吞吐直接损失超过四分之一）；
   - **$M = 2048$**：$\eta_{\text{no-shadow}} = \frac{2048}{2430} = \mathbf{84.28\%}$（对比 $88.97\%$ 损失约 $5.3\%$）。

3. **稳态背靠背流水下的最小隐藏长度 $M_{\min}$**：
   在连续切换权重块时，上一块的排空与下一块的灌满可在阵列不同反对角线上重叠；发射完当前 $M$ 列激活需 $M$ 拍，而后台向影子寄存器逐行移入下一块 $128\times 128$ 权重需 $N = 128$ 拍。因此不产生额外停顿气泡的最小输入列数为：
   $$
   M_{\min} = N = \mathbf{128}
   $$

</div>
</details>

<details class="problem-details">
<summary>自测题 2：指令控制摊销与数据搬运能效账本四档定量对决</summary>
<div class="details-body" markdown="1">

**题目**：基于讲义 Slides 31–32 的能耗基准：单次 FP16 FMA 纯逻辑运算耗能 $E_{\text{FMA}} = 1.5\text{ pJ}$，单条标量指令前端控制开销为计算能耗的 $2000\%$（即 $E_{\text{ctrl}} = 30\text{ pJ}/\text{instr}$）；从局部 SRAM 读/写 64 bit 耗能 $26\text{ pJ}$（折合每 FP16 元素 $6.5\text{ pJ}$，每 FP32 元素 $13\text{ pJ}$）；从 LPDDR DRAM 读/写 64 bit 耗能 $1200\text{ pJ}$（折合每 FP16 元素 $300\text{ pJ}$）。计算以下四种架构执行方式下 **每次 FP16 MAC 的总能耗** 与 **ALU 有效能耗占比**：

1. 标量 CPU 执行 FP16 FMA（$d = a \cdot b + c$），4 次操作数读写全部落在 LPDDR DRAM；
2. 标量 CPU 执行 FP16 FMA，4 次操作数读写全部命中局部 SRAM；
3. GPU Tensor Core 执行单条 $4\times 4$ MMA 指令（$64$ 次 MAC），控制开销按 Slide 32 取 $27\%$，输入 $A, B, C$ 与输出 $D$（共 $4 \times 16 = 64$ 个 FP16 元素）均从局部 SRAM 读写；
4. $128\times 128$ 权重驻留脉动阵列对 $M = 1024$ 列激活执行矩阵乘：权重从 SRAM 读入一次后复用 1024 次，激活每行从 SRAM 读入一次后经相邻 PE 短连线（每次跳传耗能 $0.15\text{ pJ}$）横向复用 128 次，最终输出列按 FP32 写回累加器 SRAM，粗粒度指令控制开销可忽略（$\approx 0.01\text{ pJ}/\text{MAC}$）。

**解析与推导**：

1. **标量 FMA + LPDDR DRAM**：
   $$
   E_1 = E_{\text{FMA}} + E_{\text{ctrl}} + 4 \times E_{\text{DRAM,16b}} = 1.5 + 30 + 4 \times 300 = \mathbf{1231.5\text{ pJ/MAC}}
   $$
   ALU 有效占比仅 $\frac{1.5}{1231.5} \approx \mathbf{0.12\%}$，超过 $97\%$ 的电能烧在了片外 DRAM 搬运上。

2. **标量 FMA + 局部 SRAM**：
   $$
   E_2 = 1.5 + 30 + 4 \times 6.5 = \mathbf{57.5\text{ pJ/MAC}}
   $$
   ALU 有效占比仍仅 $\frac{1.5}{57.5} \approx \mathbf{2.61\%}$——即便彻底消灭片外访存，标量控制税与标量寄存器/SRAM 读写依然吃掉了 $97.4\%$ 的能量。

3. **Tensor Core $4\times 4$ MMA + 局部 SRAM**：
   - 摊销后控制开销：$27\% \times 1.5 \approx 0.405\text{ pJ/MAC}$（与 $2000\% / 64 = 31.25\%$ 量级吻合）；
   - 摊销后 SRAM 访存开销：64 次 MAC 共读写 64 个 FP16 元素，平均每 MAC 仅 1 次 FP16 SRAM 访问（较标量缩减 $4\times$），耗能 $6.5\text{ pJ/MAC}$；
   $$
   E_3 = 1.5 + 0.405 + 6.5 = \mathbf{8.41\text{ pJ/MAC}}
   $$
   ALU 有效占比跃升至 $\frac{1.5}{8.41} \approx \mathbf{17.8\%}$，相比 (1) 节能 **$146\times$**，相比 (2) 节能 **$6.8\times$**。

4. **$128\times 128$ 脉动阵列（$M = 1024$）**：
   总 MAC 数 $= 128^2 \times 1024$：
   - 权重 SRAM 摊销：$\frac{6.5}{1024} \approx 0.006\text{ pJ/MAC}$；
   - 激活 SRAM 摊销：$\frac{6.5}{128} \approx 0.051\text{ pJ/MAC}$；
   - FP32 输出写回累加器 SRAM 摊销：$\frac{13}{128} \approx 0.102\text{ pJ/MAC}$；
   - 邻近 PE 寄存器跳传与微薄控制开销：$0.15 + 0.01 = 0.16\text{ pJ/MAC}$；
   $$
   E_4 \approx 1.5 + 0.006 + 0.051 + 0.102 + 0.16 = \mathbf{1.82\text{ pJ/MAC}}
   $$
   **ALU 有效能耗占比一举跃升至 $\frac{1.5}{1.82} \approx \mathbf{82.4\%}$**，相比片上标量执行再省电 **$31.6\times$**，相比 DRAM 标量执行总计节能高达 **$677\times$**！

</div>
</details>

<details class="problem-details">
<summary>自测题 3：AWS Trainium NeuronCore 的 SBUF/PSUM 显式分块与 Roofline 跃迁</summary>
<div class="details-body" markdown="1">

**题目**：某 AWS Trainium 级别的单颗 NeuronCore 硬件参数如下：
- **Tensor Engine（TE）**：$128 \times 128$ 脉动阵列，主频 $2.5\text{ GHz}$，BF16 峰值算力 $2 \times 128^2 \times 2.5\text{ GHz} = 81.92\text{ TFLOPS}$（BF16 输入，FP32 累加）；
- **SBUF**：总容量 **24 MB**，物理划分为 128 个 Partition（每 Partition 192 KB）；
- **PSUM**：总容量 **2 MB**，物理划分为 128 个 Partition $\times$ 8 个独立 Bank（每 Bank 尺寸为 $128 \times 512$ 个 FP32 元素，即 256 KB）；
- **单核可用 HBM 带宽**：$410\text{ GB/s}$。

现需计算 BF16 矩阵乘法 $C_{1024 \times 2048} = A_{1024 \times 4096} \times B_{4096 \times 2048}$（结果经 Vector Engine 转回 BF16 写回 HBM）。

1. 若选取输出分块为 $(M_t, N_t) = (128, 512)$，验证单块输出与 **双缓冲输出**（TE 累加当前块的同时 VE 排空上一已完成块）分别占用多少个 PSUM Bank，是否满足约束？
2. 若希望在 24 MB SBUF 中 **彻底消除矩阵 $A$ 与 $B$ 的重复 HBM 读取**，如何设计常驻驻留与双缓冲分块策略？请精确核算 SBUF 总容量与每 Partition 占用。
3. 定量对比“优化后的驻留方案”与“未利用 SBUF 复用导致 $B$ 被反复重读 8 次的朴素分块方案”的总 HBM 流量、DMA 耗时及 Roofline 状态。

**解析与推导**：

1. **PSUM Bank 容量核算**：
   - 单个 $(128, 512)$ FP32 输出块大小：
     $$
     128 \times 512 \times 4\text{ Bytes} = 262{,}144\text{ Bytes} = \mathbf{256\text{ KB}} = \mathbf{1\text{ 个 PSUM Bank}}
     $$
   - 采用双缓冲（TE 向 Bank 0 累加当前输出块 $C_{\text{tile}}[i]$ 的 32 步 $K_t = 128$ 归约时，VE 同步从 Bank 1 读取已完成块 $C_{\text{tile}}[i-1]$ 并转为 BF16 写入 SBUF）仅需 **2 个 PSUM Bank**（总计 $512\text{ KB}$，仅占 8 Bank 的 25%），完全满足硬件约束。

2. **SBUF 显式驻留与双缓冲方案**：
   先核算三张矩阵的总体积（BF16 = 2 Bytes/元素）：
   - 完整 $A_{1024 \times 4096}$：$1024 \times 4096 \times 2\text{ B} = \mathbf{8\text{ MB}}$；
   - 完整 $B_{4096 \times 2048}$：$4096 \times 2048 \times 2\text{ B} = \mathbf{16\text{ MB}}$；
   - 完整 $C_{1024 \times 2048}$：$1024 \times 2048 \times 2\text{ B} = \mathbf{4\text{ MB}}$。

   策略：**$A$ 全量常驻 SBUF + $B$ 按 $4096 \times 512$ 列条带双缓冲流式扫描**（外层遍历 $B$ 的 4 个条带，内层遍历 $A$ 的 8 个 $128\times 4096$ 行块并完成 $K$ 维原地归约）：
   - $A$ 全量常驻 SBUF（组织为 $8 \times 32$ 个 $128\times 128$ 块）：占 **$8.0\text{ MB}$**（每 Partition $64\text{ KB}$）；
   - $B$ 单条带大小 $4096 \times 512 \times 2\text{ B} = 4.0\text{ MB}$，双缓冲 DMA 预取（计算条带 $j$ 时异步搬运条带 $j+1$）：占 $2 \times 4.0 = \mathbf{8.0\text{ MB}}$（每 Partition $64\text{ KB}$）；
   - $C$ 输出双缓冲暂存区（$2 \times 128 \times 512 \times 2\text{ B}$）：占 **$0.25\text{ MB}$**（每 Partition $2\text{ KB}$）；
   - **SBUF 总占用** $= 8.0 + 8.0 + 0.25 = \mathbf{16.25\text{ MB}} < 24\text{ MB}$（每 Partition $130\text{ KB} < 192\text{ KB}$），余量充足，且实现 **$A$ 仅读 1 次、$B$ 仅读 1 次、$C$ 仅写 1 次** 的理论 HBM 流量下界！

3. **Roofline 脊点与双缓冲重叠定量对比**：
   - 总计算量与理想计算耗时：
     $$
     \text{FLOPs} = 2 \times 1024 \times 2048 \times 4096 = 17.18\text{ GFLOPs}
     $$
     $$
     T_{\text{compute}} = \frac{17.18 \times 10^9}{81.92 \times 10^{12}} = \mathbf{209.7\;\mu\text{s}}, \qquad I_{\text{ridge}} = \frac{81{,}920\text{ GFLOP/s}}{410\text{ GB/s}} = \mathbf{199.8\text{ FLOP/Byte}}
     $$
   - **优化方案（显式常驻 + 双缓冲）**：
     - 总 HBM 流量 $= 8 + 16 + 4 = \mathbf{28\text{ MB}}$，有效算术强度 $I_{\text{opt}} = \frac{17.18\text{ GFLOPs}}{28\text{ MB}} = \mathbf{613.6\text{ FLOP/Byte}} \gg 199.8$；
     - HBM DMA 耗时 $T_{\text{DMA,opt}} = \frac{28\text{ MB}}{410\text{ GB/s}} = \mathbf{68.3\;\mu\text{s}} \ll 209.7\;\mu\text{s}$ $\implies$ **稳居 Compute-Bound**，DMA 延迟可被双缓冲 100% 隐藏。
   - **朴素方案（外层按 $M_t=128$ 切 8 份，每份重复从 HBM 读取 16 MB 的 $B$）**：
     - 总 HBM 流量 $= 8 + 8 \times 16 + 4 = \mathbf{140\text{ MB}}$，算术强度暴跌至 $I_{\text{naive}} = \mathbf{122.7\text{ FLOP/Byte}} < 199.8$；
     - DMA 耗时飙升至 $T_{\text{DMA,naive}} = \frac{140\text{ MB}}{410\text{ GB/s}} = \mathbf{341.5\;\mu\text{s}} > 209.7\;\mu\text{s}$ $\implies$ **退化为 Memory-Bound**，TE 利用率跌至 $209.7 / 341.5 = \mathbf{61.4\%}$。

</div>
</details>

<details class="problem-details">
<summary>自测题 4：Blackwell B100 TMEM 带宽墙诊断与 Plasticine FlashAttention MetaPipeline 流水分析</summary>
<div class="details-body" markdown="1">

**题目**：结合本讲关于 NVIDIA Blackwell B100（Slide 45）与 Plasticine FlashAttention MetaPipeline（Slide 70）的架构剖析，回答以下两个系统工程问题：

1. **寄存器堆带宽墙定量诊断**：假设某新一代 GPU 的单个 SM 拥有 4 个 Tensor Core，每个 Tensor Core 每周期可执行一次 $16 \times 16 \times 16$ 的 FP8 矩阵乘加（即每周期每 Tensor Core 完成 $16^3 = 4096$ 次 MAC，输入块 $A_{16\times 16}$、$B_{16\times 16}$ 为 FP8，累加块 $D_{16\times 16}$ 为 FP32）。若不引入专用 TMEM，要求通用寄存器堆（RF）每周期向这 4 个 Tensor Core 提供完整的输入读取与 FP32 累加器读-写带宽（暂不计块内跨周期复用），每周期仅寄存器堆就需要提供多少字节的读写总带宽？在 $1.8\text{ GHz}$ 主频下折合单 SM 多少 TB/s？由此解释 B100 引入 TMEM 与单线程 `tcgen05.mma` 的微架构必然性。
2. **Plasticine MetaPipeline 吞吐与片外流量收益**：考虑 Slide 70 的 5 阶段 FlashAttention 数据流（$QK^T \to \text{Mask} \to \text{Softmax} \to \text{Dropout} \to \times V$），输入序列被切分为 $K = 16$ 个 Tile，假设每个硬件阶段处理单个 Tile 的耗时已均衡为 $t_{\text{stage}} = 1\;\mu\text{s}$。对比“未流水化（依次在片上/片外串联跑完所有阶段）”与“5 级空间 MetaPipeline 流水”的总执行时间与理论加速比；并说明为何 PMU 的乒乓双缓冲是 MetaPipeline 不停顿的必要条件。

**解析与推导**：

1. **通用 RF 带宽墙量化**：
   - 单个 Tensor Core 每周期数据需求：
     - 读 $A$（FP8）：$16 \times 16 \times 1\text{ B} = 256\text{ B}$；
     - 读 $B$（FP8）：$16 \times 16 \times 1\text{ B} = 256\text{ B}$；
     - 读并写回累加器 $D$（FP32，每次 4 B）：$2 \times (16 \times 16 \times 4\text{ B}) = 2048\text{ B}$；
     - 单 Tensor Core 合计：$256 + 256 + 2048 = \mathbf{2560\text{ B/cycle}}$（其中 **80%** 竟然消耗在 FP32 累加器 $D$ 的反复读写上！）。
   - 4 个 Tensor Core 并行需求：$4 \times 2560 = \mathbf{10{,}240\text{ B/cycle}}$。在 $1.8\text{ GHz}$ 主频下，仅单 SM 寄存器堆就需要 **$18.43\text{ TB/s}$** 的惊人本地带宽！
   - **架构必然性**：通用 RF 必须支持 32 线程任意标量索引与高度多端口仲裁，继续扩容其位宽和端口数会导致面积与动态功耗爆炸。Blackwell 将占比最高、访存高度规则的 **FP32 累加器与矩阵输入 $A$ 剥离至专用低端口开销的 TMEM**，同时让 $B$ 直接来自 SMEM，并取消 32 线程 Warp 协同改为单线程异步发射，从根源上解开了通用 RF 带宽与指令发射的双重死锁。

2. **Plasticine MetaPipeline 吞吐与加速比**：
   - **未流水化顺序执行**：每个 Tile 串联走完 5 阶段需 $5 \times 1 = 5\;\mu\text{s}$，$K = 16$ 个 Tile 总耗时 $T_{\text{seq}} = 16 \times 5 = \mathbf{80\;\mu\text{s}}$；
   - **5 级空间 MetaPipeline**：首个 Tile 在 $5\;\mu\text{s}$ 时流出，此后每 $1\;\mu\text{s}$ 产出 1 个新 Tile，总耗时为：
     $$
     T_{\text{pipe}} = (5 + 16 - 1) \times 1\;\mu\text{s} = \mathbf{20\;\mu\text{s}}
     $$
     端到端加速比达到 $80 / 20 = \mathbf{4.0\times}$（当 $K \to \infty$ 时趋近理想流水线级数 $5\times$），且 $QK^T$、Mask、Softmax、Dropout 产出的全部 $O(N^2)$ 中间注意力矩阵完全留在相邻 PMU 片上传递，片外 HBM 流量降至 $O(Nd)$ 下界。
   - **PMU 乒乓双缓冲的必要性**：在稳态下（例如 Slide 70 高亮拍），上游 PCU（如 `Mask`）正在向中间 PMU 写入 Tile 3 的结果，而同一拍下游 PCU（如 `Softmax`）正在从同一 PMU 读取 Tile 2 的完整输出。若 PMU 只有单缓冲区，必然发生读写覆盖（WAR/RAW 冒险），迫使流水线隔拍停顿、吞吐直接腰斩；配置双缓冲（Double-Buffered PMU）后，读写分驻两个物理 Bank 并在 Tile 边界原子翻转，方可维持每拍推进的满载吞吐。

</div>
</details>

<div class="next-section" markdown="1">

理解了专用 AI 芯片的硅片微架构与物理边界之后，前往 [Lecture 11：专用 AI 加速器编程模型（Tile 抽象、NKI、Triton 与显式 DMA）→](../lec11-proghardware/)，看看软件抽象如何从传统 SIMT 全面转向 Tile 级显式编排，并直通 [Asst 4：AWS Trainium2 NKI 实战导读](../lab-asst4-trainium2/)。

</div>
