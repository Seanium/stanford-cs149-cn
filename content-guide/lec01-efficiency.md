本精学指南围绕 Stanford CS149 第 1 讲的核心命题——**为什么算力增长必须从“单核提频 + 挖 ILP”转向“大规模并行 + 硬件专用化 + 局部性优化”**——进行底层物理与数学推导展开。你将从 CMOS 晶体管功耗方程、指令依赖图临界路径、Amdahl / Gustafson 扩展定律以及 Roofline 带宽与能耗界四个维度，建立贯穿整门并行计算课程的定量性能分析框架。

---

## 1. 定位与知识地图：第一讲在全栈并行系统中的作用

CS149 全课分为三大技术模块（多核/SIMD/GPU、AI 加速器与集群优化、缓存一致性与并发同步），而 Lecture 01 是整个系统的**物理第一性原理（First Principles）起点**。如果忽略底层物理瓶颈，并行编程会沦为盲目堆线程的试错过程；理解了本讲的四道物理墙，后续 17 讲的所有软硬件设计都能水到渠成：

| 物理约束 / 核心瓶颈 | 底层根源（本讲定量分析） | 催生的硬件演进 | 对应的软件优化范式（后续课程） |
| :--- | :--- | :--- | :--- |
| **ILP 墙（指令级并行墙）** | 真数据依赖临界路径 $T_\infty$ + 乱序逻辑面积 $O(W^2)$ | 停止无限制加宽单核发射宽度（止步于 4–8 宽） | 显式暴露线程级与数据级并行（L02–L04） |
| **功耗墙（Power Wall）** | Dennard 缩放终结，$P_{\text{dyn}} = \alpha C V^2 f \propto f^3$ | 多核 CPU、SIMD 向量单元、异构大小核、GPU/TPU/NPU | 多核 + AVX/ISPC + CUDA + NKI 编程（L03, L07, L10–L11） |
| **扩展墙（Scalability Wall）** | 串行残余 $(1-p)$、负载不均、跨核通信/同步开销 | 片上互连、硬件缓存一致性协议、原子操作/TM | 任务图调度、Work-Stealing、无锁同步（L05, L14–L17） |
| **内存与能耗墙（Memory / Energy Wall）** | DRAM 延迟 ~248 cycles，读 64b LPDDR 耗时耗能 $1200\text{ pJ}$（算术运算的 $60\text{–}1200\times$） | L1/L2/L3 多级缓存、片上 Scratchpad（Shared Mem / SBUF） | Cache Blocking、算子融合、提升算术强度（L06, L09, L13） |

![Slide 16：CS149 五大编程作业演进路线——从多核 CPU（ISPC）、多线程任务图调度，一路延伸至 GPU CUDA 渲染器、AI 加速器 DNN 优化与前沿 CUDA Kernel 极限调优](/assets/images/efficiency_s16.png)

<div class="callout" markdown="1">
<strong>核心工程原则：<code>FAST != EFFICIENT</code></strong><br/>
在并行计算工程中，“比单核快”绝不是合格标准。真正衡量并行软件质量的标尺是<strong>硬件利用率（Hardware Utilization）</strong>与<strong>并行效率（Parallel Efficiency $E(P) = S(P)/P$）</strong>：在 4 核 + 8 宽 AVX2 的机器上（如 Assignment 1），硬件理论并行度高达 $4 \times 8 = 32\times$（计入超线程与 FMA 更高）；若你的并行程序仅获得 $4\times$ 加速，说明超过 $87\%$ 的晶体管与功耗预算正在空转浪费。
</div>

---

## 2. 硬件演进全景与 ILP 临界路径定量分析

### 2.1 处理器微架构的四代演进（ASCII 结构图）

为了直观理解为什么单核微架构优化会撞墙、进而迫使全行业转向多核与专用硬件，下面给出从顺序标量处理器到现代异构片上系统（SoC）的硬件微架构演进图：

```text
[阶段 1: 顺序单发射标量核]            [阶段 2: 宽发射超标量乱序核 (OoO)]
  +------------------+                +-------------------------------------+
  | Fetch / Decode   | (1 instr/clk)  | Fetch/Dec 1 | Fetch/Dec 2 | ... | W |
  +--------+---------+                +------------------+------------------+
           v                                             v
  +------------------+                +-------------------------------------+
  | Register File    |                | 乱序调度 / 重命名 / 依赖检测逻辑 O(W^2) |
  +--------+---------+                +--------+-----------------+----------+
           v                                   v                 v
  +------------------+                +----------------+ +----------------+
  |   Single ALU     |                |   Exec Unit 1  | |   Exec Unit W  |
  +------------------+                +----------------+ +----------------+
  瓶颈: CPI >= 1                      瓶颈: ILP 在 W≈4 饱和，面积与功耗失控

                 ||  Dennard 缩放失效 + 功耗墙 (P = a*C*V^2*f)  ||
                 vv                                              vv

[阶段 3: 同构多核 + SIMD 向量核]       [阶段 4: 异构并行 + 领域专用加速器 (DSA)]
  +--------------+ +--------------+   +----------+ +----------+ +------------+
  | Core 0       | | Core 1       |   | Big Core | |LittleCore| |  GPU SMs   |
  | [ALU][SIMD8] | | [ALU][SIMD8] |   | (高单核)  | | (高能效)  | | (大吞吐)    |
  | L1 (32 KB)   | | L1 (32 KB)   |   +----+-----+ +----+-----+ +-----+------+
  | L2 (256 KB)  | | L2 (256 KB)  |        |            |             |
  +------+-------+ +------+-------+   +----+------------+-------------+------+
         |                |           |       片上高带宽互连 (NoC / Ring)      |
  +------+----------------+-------+   +----+------------+-------------+------+
  |    Shared L3 Cache (20 MB)    |        v            v             v
  +---------------+---------------+   +----------+ +----------+ +------------+
                  v                   | NPU/TPU  | |  Video   | |  HBM/LPDDR |
          [ DRAM (64 GB) ]            | 脉动阵列  | | 编解码引擎 | |   主存系统  |
                                      +----------+ +----------+ +------------+
```

### 2.2 用 DAG 模型证明超标量 ILP 的上限（Span 与 Work 定理）

回顾讲义中 `a = x*x + y*y + z*z` 的 5 指令汇编程序，我们可以将其抽象为一个**指令依赖有向无环图（Instruction Dependency DAG）**，并引入并行算法分析中两个最基本的不变量：
- **总工作量（Work，$T_1$）**：单执行单元顺序完成全部指令所需的总周期数；本例中 $T_1 = 5$。
- **关键路径长度（Span / Critical Path，$T_\infty$）**：即使拥有**无限多个执行单元**，受限于真数据依赖（RAW, Read-After-Write）链条，完成程序所需的最少周期数。

```text
Cycle 1 (ILP = 3):   [1: mul R0=x*x]     [2: mul R1=y*y]     [3: mul R2=z*z]
                            \                  /                    |
                             \                /                     |
Cycle 2 (ILP = 1):            [4: add R0=R0+R1]                     |
                                      \                            /
                                       \                          /
Cycle 3 (ILP = 1):                      [5: add R3 = R0 + R2]
```

由此可直接得到任意 $W$ 发射宽度超标量处理器的执行时间下界（Work-Span 下界）：

$$
T_W \ge \max\!\left(\frac{T_1}{W},\; T_\infty\right)
$$

代入本例 $T_1 = 5,\; T_\infty = 3$：
- 当 $W = 1$：$T_1 = 5$ cycles；
- 当 $W = 2$：$T_2 \ge \max(5/2, 3) = 3$ cycles（第 1 周期执行 `{1, 2}`，第 2 周期执行 `{3, 4}`，第 3 周期执行 `{5}`，**恰好达到理论下界 3 cycles**）；
- 当 $W = 3$：$T_3 \ge \max(5/3, 3) = 3$ cycles。

这直接从数学上解释了 Slide 41–42 的现象：**该程序的平均指令级并行度仅为 $\overline{\text{ILP}} = \frac{T_1}{T_\infty} = \frac{5}{3} \approx 1.67$**。一旦硬件发射宽度超过 $\lceil T_1 / T_\infty \rceil$，多出来的执行单元必然处于空闲状态。在通用控制密集型程序（如 Slide 47 含条件分支的图）中，分支预测失误（Control Dependency）与指针解引用链进一步压缩了有效 $T_1/T_\infty$，导致硬件设计遵循经验性的**波拉克法则（Pollack's Rule）**：

$$
\text{Single-Core Performance} \propto \sqrt{\text{Core Area}}
$$

即把单核面积与晶体管数量翻倍（构建更宽的乱序超标量核心），只能换来约 $\sqrt{2} \approx 1.41\times$ 的单核加速，却让动态与静态功耗成倍飙升。

---

## 3. 深度推导：Dennard 缩放终结与 CMOS 功耗墙

### 3.1 CMOS 晶体管总功耗方程

现代 CMOS 集成电路的总功耗由**动态开关功耗（Dynamic Switching Power）**与**静态漏电功耗（Static Leakage Power）**之和决定：

$$
P_{\text{total}} = P_{\text{dyn}} + P_{\text{static}} = \alpha \cdot C \cdot V_{\text{dd}}^2 \cdot f + V_{\text{dd}} \cdot I_{\text{leak}}
$$

其中各物理量的精确含义为：
- $\alpha \in [0, 1]$：**翻转活动因子（Activity Factor）**，表示每个时钟周期内实际发生 $0 \to 1$ 充放电翻转的晶体管比例；
- $C$：**等效负载电容（Switched Capacitance）**，与晶体管栅极面积及金属互连线电容成正比；
- $V_{\text{dd}}$：**核心供电电压（Supply Voltage）**；
- $f$：**时钟频率（Clock Frequency）**；
- $I_{\text{leak}}$：**亚阈值漏电流（Subthreshold Leakage Current）**，与晶体管阈值电压 $V_{\text{th}}$ 呈指数反比关系：

$$
I_{\text{leak}} \propto \exp\!\left(-\frac{V_{\text{th}}}{n \cdot V_T}\right), \qquad V_T = \frac{k_B T}{q} \approx 26\text{ mV}\;(\text{室温 } 300\text{ K})
$$

### 3.2 Dennard 缩放定律（1974–2005）为何失效？

假设工艺制程节点将晶体管的线性特征尺寸（沟道长度 $L$、宽度 $W$、栅氧化层厚度 $t_{\text{ox}}$）按比例因子 $\kappa > 1$ 等比缩小（例如每次节点换代 $\kappa \approx \sqrt{2} \approx 1.414$）：

| 物理参数 | 黄金时代：Dennard 缩放（$V_{\text{dd}}$ 等比缩放） | 后 Dennard 时代（$V_{\text{dd}}$ 触底停滞） |
| :--- | :---: | :---: |
| 线性尺寸 $L, W, t_{\text{ox}}$ | $1/\kappa$ | $1/\kappa$ |
| 单位面积晶体管数量（密度） | $\kappa^2$ | $\kappa^2$ |
| 单个晶体管电容 $C_{\text{tx}}$ | $1/\kappa$ | $1/\kappa$ |
| 供电电压 $V_{\text{dd}}$ | $1/\kappa$ | **$\approx 1$（无法继续降压）** |
| 时钟频率 $f$ | $\kappa$ | 若强行提频 $\kappa$，功耗密度暴增 |
| 单晶体管动态功耗 $\alpha C_{\text{tx}} V_{\text{dd}}^2 f$ | $(1/\kappa)(1/\kappa^2)(\kappa) = 1/\kappa^2$ | 若 $f$ 不变：$1/\kappa$；若 $f \propto \kappa$：$1$ |
| **芯片功率密度 $P / \text{Area}$** | **$\kappa^2 \times (1/\kappa^2) = 1$（恒定！）** | **$\kappa$（同频）或 $\kappa^2$（提频）$\to$ 触发功耗墙！** |

**物理失效机制链条**：
1. 早期每一代工艺等比降低 $V_{\text{dd}}$ 与 $V_{\text{th}}$，单位面积功耗密度奇迹般保持不变，芯片可以一边塞入 $2\times$ 晶体管、一边把主频拉高 $1.4\times$ 而不烧毁；
2. 2005 年前后（约 90 nm / 65 nm 节点），$V_{\text{th}}$ 降至极限附近。若继续压低 $V_{\text{th}}$，由指数公式 $I_{\text{leak}} \propto e^{-V_{\text{th}}/(n V_T)}$ 可知，哪怕晶体管完全不工作，静态漏电功耗也会瞬间吞噬整个芯片的热设计功耗（TDP）；
3. 既然 $V_{\text{th}}$ 无法再降，为了维持足够的开关驱动电流与噪声容限，$V_{\text{dd}}$ 也被锁死在约 $0.7\text{–}1.0\text{ V}$ 附近无法继续等比缩放。

### 3.3 频率-功耗立方定律与“多核降频”的数学优势

在给定工艺节点下，晶体管的最大稳定翻转频率近似与过驱动电压 $(V_{\text{dd}} - V_{\text{th}})$ 成正比（一阶近似 $f_{\max} \propto V_{\text{dd}}$）。因此，想把单核频率提升至 $k$ 倍，就必须同步把核心电压提升约 $k$ 倍，导致动态功耗呈**三次方（立方）暴涨**：

$$
f \propto V_{\text{dd}} \implies P_{\text{dyn}} = \alpha C V_{\text{dd}}^2 f \propto f^3
$$

这正是 Slide 52 中 AnandTech 实测功耗曲线随主频急剧上翘的物理根源。反过来看，如果我们放弃单核拉高频率，改用**多核并行 + 适度降频降压**，会发生什么奇迹？

![Slide 54：Intel “Comet Lake” 第 10 代 Core i9 10 核 CPU（2020）晶圆解剖图——利用摩尔定律持续增长的晶体管预算横向复制 10 个独立核心，而非无止境拉高单核频率](/assets/images/efficiency_s54.png)

{% details 深度推导 1：为什么 2 个半频核心比 1 个全频核心省电高达 75%？ %}
**问题**：假设基准单核处理器工作在频率 $f_0$、电压 $V_0$、有效电容 $C_0$，吞吐率记为 $1\text{ unit}$，动态功耗为 $P_0 = \alpha C_0 V_0^2 f_0$。现在考虑用 **2 个完全相同的核心** 并行工作（总有效电容 $C = 2 C_0$），为了维持与原单核相同的峰值总吞吐率（$2 \times 0.5 = 1\text{ unit}$），将每个核心的频率降至 $f_1 = 0.5 f_0$。

**推导步骤**：
1. **理想线性降压情形（$V_1 = 0.5 V_0$）**：
   $$
   P_{\text{2-core}} = \alpha (2 C_0) (0.5 V_0)^2 (0.5 f_0) = 2 \times 0.25 \times 0.5 \cdot (\alpha C_0 V_0^2 f_0) = 0.25\, P_0
   $$
   **总动态功耗直降 $75\%$**！
2. **考虑阈值电压下限的实际情形（例如仅能降压至 $V_1 = 0.7 V_0$）**：
   $$
   P_{\text{2-core}} = 2 \times (0.7)^2 \times 0.5 \cdot P_0 = 0.49\, P_0
   $$
   依然**节省 $51\%$ 功耗**！
3. **反向推论（等功耗预算下的性能增益）**：在相同功耗上限 $P_0$ 下，多核（以及功耗更低的专用硬件单元）可以在不突破散热红线的前提下，将有效计算吞吐率成倍放大。但前提条件只有一个：**软件必须具备足够的并行度，能够同时喂饱这 2 个（乃至 64 个、18,432 个）执行单元！**
{% enddetails %}

进一步地，当多核 CPU 仍因通用取指/译码/分支预测/缓存一致性开销触及能效天花板时，架构师便走向了**领域专用加速器（DSA, Domain-Specific Accelerators）**——剔除通用控制逻辑，把绝大多数晶体管与功耗预算直接投入高密度的矩阵乘加阵列（如 Tensor Core、TPU 脉动阵列、Apple Neural Engine、AWS Trainium）。

![Slide 69：现代专用 AI 硬件生态全景——Google TPU v3、GraphCore IPU、Apple Neural Engine、AWS Trainium、NVIDIA Ampere Tensor Cores、Cerebras 晶圆级引擎与 SambaNova Cardinal SN10，展示“并行 + 专用化”的能效跃升路线](/assets/images/efficiency_s69.png)

---

## 4. 并行加速比定量模型：Amdahl 定律 vs. Gustafson 定律

### 4.1 Amdahl 定律（强扩展：固定问题规模）

设一个给定规模的程序在单核上的总执行时间为 $T_1 = 1$，其中可完全并行的工作量占比为 $p \in [0, 1]$，不可并行的串行部分（如初始化、全局归约同步、串行尾处理）占比为 $(1 - p)$。当使用 $P$ 个处理单元（在现代多核 CPU 上，若同时利用 $C$ 个物理核心与宽度为 $W$ 的 SIMD 向量单元，则联合理论并行度 $P = C \times W$）时，总执行时间为：

$$
T_P = (1 - p) + \frac{p}{P}
$$

由此得到 **Amdahl 定律（Amdahl's Law）** 与对应的**并行效率 $E(P)$**：

$$
S_{\text{Amdahl}}(P) = \frac{T_1}{T_P} = \frac{1}{(1 - p) + \dfrac{p}{P}}, \qquad \lim_{P \to \infty} S_{\text{Amdahl}}(P) = \frac{1}{1 - p}
$$

$$
E(P) = \frac{S_{\text{Amdahl}}(P)}{P} = \frac{1}{P(1 - p) + p}
$$

**关键工程警示**：即使程序已有 $95\%$ 实现了完美并行（$p = 0.95$），剩下仅 $5\%$ 的串行瓶颈也彻底锁死了上限——哪怕动用 10,000 颗核心，理论最大加速比也绝不可能超过 $\frac{1}{1 - 0.95} = 20\times$！

### 4.2 交互实验室：探索多核 × SIMD 联合加速与 Amdahl 瓶颈

拖动下方交互控件中的**可并行比例 $p$**、**CPU 核心数 $C$** 与 **SIMD 向量宽 $W$**，直观观察两个核心现象：
1. 固定 $C=8,\; W=8$（总硬件并行度 $64\times$），将 $p$ 从 $95\%$ 调至 $99\%$ 再调至 $100\%$，观察实际加速比与硬件并行效率的剧烈跃变；
2. 固定 $p=90\%$，把 $C$ 从 $4$ 猛增到 $64$，感受“砸硬件不除串行瓶颈”时，硬件并行效率如何暴跌至个位数（验证 `FAST != EFFICIENT`）。

<div data-widget="cs149-amdahl-simd"></div>

### 4.3 Gustafson 定律（弱扩展：固定运行时间、放大问题规模）

Amdahl 定律假设**问题规模固定（Strong Scaling，强扩展）**，这往往让大规模集群（例如拥有 606,208 个 CPU 核心和 37,888 颗 GPU 的 Frontier 超算）显得“毫无意义”。1988 年 John Gustafson 指出：在科学计算、图形渲染与大模型训练中，人们配备更大规模的并行机器，通常不是为了把一个小问题从 10 秒压到 0.001 秒，而是为了在**相同的可接受时间预算 $T_P = 1$ 内，求解规模放大 $P$ 倍的更大、更精细的问题（Weak Scaling，弱扩展）**。

设在 $P$ 处理器上运行放大后的大问题时，串行耗时占比为 $(1 - p')$、并行耗时占比为 $p'$（满足 $(1 - p') + p' = 1$）。若把这同一个大问题放回单核机器上运行，其串行部分仍耗时 $(1 - p')$，而并行部分将耗时 $P \cdot p'$：

$$
T_1^{\text{scaled}} = (1 - p') + P \cdot p' \implies S_{\text{Gustafson}}(P) = \frac{T_1^{\text{scaled}}}{T_P} = (1 - p') + p' \cdot P = P - (1 - p')(P - 1)
$$

| 维度 | Amdahl 定律（强扩展 Strong Scaling） | Gustafson 定律（弱扩展 Weak Scaling） |
| :--- | :--- | :--- |
| **保持不变的量** | **总问题规模（Work）固定** | **目标执行时间（Wall-clock Time）固定** |
| **参数含义** | $p$：单核运行原问题时的并行比例 | $p'$：$P$ 核运行放大问题时的并行时间比例 |
| **加速比公式** | $S(P) = \dfrac{1}{(1-p) + p/P}$ | $S(P) = (1-p') + p' \cdot P$ |
| **$P \to \infty$ 趋势** | 渐近饱和于常数上限 $\dfrac{1}{1-p}$ | 随 $P$ **线性增长**（斜率为 $p'$） |
| **典型工程场景** | 降低单帧渲染延迟、缩短单条查询推理延迟（Latency） | 提高流体仿真网格分辨率、增大训练 Batch / 模型参数量（Throughput） |

{% details 自测推导 2：Assignment 1 多核 × SIMD 加速上限与超标量关键路径综合题 %}
**题目**：
1. 考虑一台 4 核 CPU（每核支持 8-wide AVX2 SIMD 向量运算，总硬件并行度 $P = 4 \times 8 = 32$）。若某图像处理程序在单核标量下运行耗时 $100\text{ ms}$，其中文件解析与结果回写耗时 $2\text{ ms}$（纯串行），像素计算耗时 $98\text{ ms}$（可完美数据并行）。求该程序在该机器上的 Amdahl 理论最大加速比与硬件并行效率。若想让实际加速比达到 $25\times$ 以上，串行耗时必须压低至多少毫秒以内？
2. 考察 Slide 47 的复杂依赖图程序（PC 00–10，假设每条指令均为 1 周期且不进行跨分支投机执行）：若执行路径进入 `if (tmp3 > 7)` 分支并执行 `print tmp3`，在不计算无关的 `tmp4..tmp7` 之前提下，求出最小关键路径 $T_\infty$。

**解答**：
1. **Amdahl 计算**：
   - 可并行比例 $p = \frac{98}{100} = 0.98$，串行比例 $1 - p = 0.02$；
   - 理论加速比：
     $$
     S(32) = \frac{1}{0.02 + \frac{0.98}{32}} = \frac{1}{0.02 + 0.030625} = \frac{1}{0.050625} \approx 19.75\times
     $$
   - 硬件并行效率：$E(32) = \frac{19.75}{32} \approx 61.7\%$。
   - 若要 $S(32) \ge 25$，设串行比例为 $s = 1 - p$，要求：
     $$
     s + \frac{1 - s}{32} \le \frac{1}{25} = 0.04 \implies \frac{31}{32} s \le 0.04 - 0.03125 = 0.00875 \implies s \le 0.00903
     $$
     因此串行耗时必须压低至 **$0.90\text{ ms}$ 以内**（原串行时间需优化超过一半！）。
2. **Slide 47 关键路径（执行真分支）**：
   - 关键依赖链为：`00: a=2` / `01: b=4`（第 1 周期并行） $\to$ `02: tmp2=a+b`（第 2 周期） $\to$ `03: tmp3=tmp2+a`（第 3 周期） $\to$ `08: if (tmp3 > 7)`（第 4 周期） $\to$ `09: print tmp3`（第 5 周期）。
   - 故有效计算的关键路径长度为 **$T_\infty = 5$ 个周期**；而 `04/05/06/07` 即使在乱序窗口中被提前计算，其结果在真分支下会被丢弃，反而白白消耗动态功耗。
{% enddetails %}

---

## 5. 访存墙与能耗墙：AMAT、Roofline 带宽界与能耗屋顶线

### 5.1 为什么数据访问主导现代计算性能与功耗？

本讲最后部分（Slides 70–84）揭示了现代体系结构最核心的矛盾：**算力越来越廉价，而数据搬运既慢又耗电。**

![Slide 82：多级缓存层级硬件实现——从处理器出发经由 L1（32 KB）、L2（256 KB）、L3（20 MB）再到 DRAM（64 GB），层层过滤主存访问以同时隐藏延迟与降低片外带宽消耗](/assets/images/efficiency_s82.png)

#### 定量模型 1：平均访存时间（AMAT, Average Memory Access Time）

基于 Slide 83 给出的 Intel Kaby Lake（4 GHz）各级命中延迟（$t_{L1} = 4,\; t_{L2} = 12,\; t_{L3} = 38,\; t_{\text{DRAM}} = 248$ cycles），三级缓存系统的平均访存延迟由递归公式给出：

$$
\text{AMAT} = t_{L1} + m_{L1} \cdot \Big( \Delta t_{L2} + m_{L2} \cdot \big( \Delta t_{L3} + m_{L3} \cdot \Delta t_{\text{DRAM}} \big) \Big)
$$

其中 $m_{Li}$ 表示第 $i$ 级缓存的**局部缺失率（Local Miss Rate）**，$\Delta t$ 为进入下一层级的增量缺失惩罚（Miss Penalty，若以绝对访问时间近似则 $\Delta t_{L2} \approx 8,\; \Delta t_{L3} \approx 26,\; \Delta t_{\text{DRAM}} \approx 210$ cycles）。
- **高局部性程序**（$m_{L1} = 2\%,\; m_{L2} = 10\%,\; m_{L3} = 10\%$）：
  $$
  \text{AMAT} \approx 4 + 0.02 \times (8 + 0.1 \times (26 + 0.1 \times 210)) = 4 + 0.02 \times 12.7 = 4.25\text{ cycles}
  $$
- **随机访存/容量缺失程序**（工作集远超 L3 且无空间局部性，$m_{L1} = 50\%,\; m_{L2} = 80\%,\; m_{L3} = 80\%$）：
  $$
  \text{AMAT} \approx 4 + 0.5 \times (8 + 0.8 \times (26 + 0.8 \times 210)) \approx 85.6\text{ cycles}
  $$
仅仅因为访存模式破坏了空间与时间局部性，单次访存的平均等待时间就恶化了 **$20\times$ 以上**！

### 5.2 算术强度与 Roofline 性能屋顶线（带宽界）

当处理器通过多核、SIMD 与延迟隐藏（硬件多线程/乱序执行）把延迟藏住之后，系统性能便撞上**内存带宽屋顶（Memory Bandwidth Ceiling）**。定义算法的**算术强度（Arithmetic Intensity, AI）**：

$$
I = \frac{\text{Total Floating-Point Operations (FLOPs)}}{\text{Total Bytes Transferred between Processor and DRAM (Bytes)}} \quad \left[\text{单位：FLOP/Byte}\right]
$$

对于峰值算力为 $P_{\text{peak}}$（FLOP/s）、主存带宽为 $B_{\text{mem}}$（Bytes/s）的硬件平台，任意核函数所能达到的实际性能 $\text{Perf}$ 严格受限于 **Roofline 不等式**：

$$
\text{Perf} \le \min\!\Big( P_{\text{peak}},\;\; I \times B_{\text{mem}} \Big)
$$

两条屋顶的交点称为**机器平衡点（Ridge Point / Machine Balance）**：

$$
I^* = \frac{P_{\text{peak}}}{B_{\text{mem}}}
$$

- 当 $I < I^*$ 时，程序处于 **Memory-Bound（访存受限区）**——此时即便把核心数或主频翻倍，性能也纹丝不动，唯一出路是**提升缓存复用率（增大 $I$）或压缩数据类型**；
- 当 $I > I^*$ 时，程序处于 **Compute-Bound（计算受限区）**——此时优化指令吞吐、SIMD 向量化与 FMA 流水线才能直接换取性能。

### 5.3 从 Slide 84 推导“能耗屋顶线（Energy Roofline）”

Bill Dally 与 Tom Olson 的能效数据（Slide 84）同样可以严格量化为一条**能耗屋顶线**。先将 64-bit（8 字节）访存能耗折算为**每字节能耗**：

| 操作类型 | 单次操作能耗 | 折算单位能耗 |
| :--- | :---: | :---: |
| 浮点逻辑运算（FP Op） | $20\text{ pJ / FLOP}$ | $20\text{ pJ / FLOP}$ |
| 本地片上 SRAM（1 mm）读 64 bit | $26\text{ pJ / 8 B}$ | **$3.25\text{ pJ / Byte}$** |
| 低功耗移动 DRAM（LPDDR）读 64 bit | $1200\text{ pJ / 8 B}$ | **$150\text{ pJ / Byte}$** |

1. **验证 Slide 84 的 $10\text{ GB/s}$ 功耗结论**：
   持续以 $B = 10\text{ GB/s} = 10^{10}\text{ Bytes/s}$ 从 LPDDR 读取数据时，仅访存一项消耗的功率为：
   $$
   P_{\text{LPDDR}} = B \times e_{\text{LPDDR}} = \left(10^{10}\text{ B/s}\right) \times \left(150 \times 10^{-12}\text{ J/B}\right) = 1.5\text{ W} \approx 1.6\text{ W（计入控制器开销）}
   $$
   对比智能手机 GPU 仅 **$1\text{ W}$** 的整模块热功耗预算，**单是维持 $10\text{ GB/s}$ 的片外读流量就已经超额 $50\%$**！
2. **推导能效平衡算术强度 $I_{\text{energy}}^*$**：
   每完成 1 次浮点运算（$e_{\text{op}} = 20\text{ pJ}$）伴随搬运 $1/I$ 字节 LPDDR 数据（$e_{\text{DRAM}} = 150\text{ pJ/B}$），总单位运算能耗为：
   $$
   E_{\text{per-FLOP}}(I) = e_{\text{op}} + \frac{e_{\text{DRAM}}}{I} = 20 + \frac{150}{I} \quad [\text{pJ/FLOP}]
   $$
   若希望**计算本身消耗的能量不低于数据搬运消耗的能量**，必须满足：
   $$
   \frac{e_{\text{DRAM}}}{I} \le e_{\text{op}} \implies I \ge I_{\text{energy}}^* = \frac{150\text{ pJ/B}}{20\text{ pJ/FLOP}} = 7.5\text{ FLOP/Byte}
   $$
   如果把原本去片外 LPDDR 读的数据通过**缓存分块（Cache Blocking / Tiling）**留在片上 SRAM 中复用，单位字节读取能耗直降 $\frac{150}{3.25} \approx 46\times$！

<div class="callout" markdown="1">
<strong>工程实战视角：为什么 Lecture 01 要同时讲“缓存案例”与“pJ 能耗表”？</strong><br/>
在后续的 Assignment 1（CPU SIMD）、Assignment 3（CUDA Shared Memory）、Assignment 4（Trainium2 SBUF）和 Assignment 5（FlashAttention）中，所有顶级优化几乎都在做同一件事：<strong>把工作集切分成能装入片上高速缓存/SRAM 的 Tile，消除 Capacity Miss（Slide 80），把每一次昂贵的 $1200\text{ pJ}$ / $248\text{ cycles}$ 片外读取摊销到数十甚至上百次片上计算之中</strong>。这既突破了性能 Roofline，也突破了能耗 Roofline。
</div>

{% details 自测推导 3：缓存容量缺失追踪与移动端 GPU 能耗屋顶线实战计算 %}
**题目**：
1. 延续 Slide 79–80 的 8 字节全相联 LRU 缓存（2 行 × 4 字节/行），考虑对一个 16 字节数组 `A[0..15]` 执行两轮顺序遍历：`for (pass = 0; pass < 2; pass++) for (i = 0; i < 16; i++) sum += A[i];`。统计总访存次数、命中次数、冷缺失（Cold Miss）与容量缺失（Capacity Miss）次数，并给出**不改变计算结果但能消除全部容量缺失的循环分块改写方案**。
2. 某移动 GPU 功耗上限严格限定为 $P_{\max} = 1.0\text{ W}$，忽略静态漏电与控制开销，假设每次浮点运算耗能 $20\text{ pJ}$，从 LPDDR 读每字节耗能 $150\text{ pJ/B}$。如果当前正在运行一个逐元素向量加法核函数 `C[i] = A[i] + B[i]`（每个元素为 4 字节 `float`，忽略写回或假设读 8 字节 + 写 4 字节共搬运 12 字节/次加法），该核函数在 $1\text{ W}$ 功耗墙下**最高能维持多大的浮点吞吐率（GFLOP/s）**？其中有多少比例的能量花在了真正有用的浮点运算上？

**解答**：
1. **缓存行为与分块改写**：
   - 总访存次数：$2 \times 16 = 32$ 次；
   - 第 1 轮（`pass = 0`）：访问 `0x0, 0x4, 0x8, 0xC` 时发生 **4 次 Cold Miss**，其余 12 次因空间局部性 **Hit**；第 1 轮结束时缓存驻留 `{Line 0x8, Line 0xC}`；
   - 第 2 轮（`pass = 1`）：重新访问 `0x0` 时已被驱逐，触发 **Capacity Miss**（驱逐 `0x8`）；随后 `0x4` 触发 **Capacity Miss**（驱逐 `0xC`）；`0x8` 触发 **Capacity Miss**（驱逐 `0x0`）；`0xC` 触发 **Capacity Miss**（驱逐 `0x4`）——共计 **4 次 Capacity Miss**、12 次 Hit；
   - 合计：**24 次 Hit，4 次 Cold Miss，4 次 Capacity Miss**（总缺失率 $8/32 = 25\%$）。
   - **消除容量缺失的循环分块（Blocking）改写**：将数组按缓存总容量（8 字节 = 2 行）分块，对每一块完成全部 2 轮累加后再切换下一块：
     ```c
     for (int block = 0; block < 16; block += 8) {
         for (int pass = 0; pass < 2; pass++) {
             for (int i = block; i < block + 8; i++) {
                 sum += A[i];
             }
         }
     }
     ```
     此时每个块仅触发 2 次 Cold Miss，第 2 轮全部命中缓存——**Capacity Miss 从 4 次彻底降至 0 次**，片外 DRAM 流量直接减半！
2. **移动 GPU 能耗屋顶线计算**：
   - 核函数每执行 1 次浮点加法（$1\text{ FLOP}$），需通过 LPDDR 搬运 $12\text{ Bytes}$（算术强度 $I = \frac{1}{12} \approx 0.0833\text{ FLOP/B}$）；
   - 单次浮点加法的总能耗：
     $$
     E_{\text{total}} = 20\text{ pJ} + 12\text{ B} \times 150\text{ pJ/B} = 20 + 1800 = 1820\text{ pJ/FLOP}
     $$
   - 在 $P_{\max} = 1.0\text{ W} = 1.0\text{ J/s}$ 功耗墙下的最高吞吐率：
     $$
     \text{Throughput}_{\max} = \frac{1.0\text{ J/s}}{1820 \times 10^{-12}\text{ J/FLOP}} \approx 0.549 \times 10^9\text{ FLOP/s} \approx \mathbf{0.55\text{ GFLOP/s}}
     $$
   - 有效算术计算能量占比：
     $$
     \frac{20}{1820} \approx \mathbf{1.1\%}
     $$
   **震撼结论**：对于低算术强度的逐元素操作，近 **$98.9\%$ 的电池电量都消耗在了芯片与内存之间搬运数据上**！这也是为什么现代深度学习框架（PyTorch `torch.compile`、Triton、FlashAttention）必须不遗余力地做**算子融合（Kernel Fusion）**——将多个逐元素算子合并在片上寄存器/SRAM 内一次完成，彻底消灭无谓的片外 DRAM 往返。
{% enddetails %}

---

## 6. 本讲核心速查表（工程复盘清单）

- **并行计算机核心定义**：协同工作的处理单元集合，同时追求**性能（Speedup $= T_1/T_P$）**与**效率（$E(P) = S(P)/P$）**。
- **三大并行瓶颈（课堂 Demo 1–3）**：通信开销（Communication）、负载不均（Load Imbalance）、过高的通信-计算比（Communication-to-Computation Ratio）。
- **单核性能停滞双因**：ILP 挖掘触顶（4-wide 左右饱和、控制逻辑呈 $O(W^2)$ 扩张）+ Dennard 缩放失效引发的 CMOS 功耗墙（$P_{\text{dyn}} = \alpha C V^2 f \propto f^3$）。
- **现代硬件应对之道**：多核 CPU + SIMD 向量单元 + 大规模 GPU（RTX 4090：18,432 FP32 单元）+ 领域专用 AI 加速器（TPU / NPU / Trainium / Tensor Core）。
- **访存与能耗第一性原理**：L1/L2/L3/DRAM 延迟横跨 $4 \to 12 \to 38 \to 248$ cycles，片外 LPDDR 读取能耗（$1200\text{ pJ}/64\text{b}$）是浮点运算（$20\text{ pJ}$）的 $60\times$、整数运算（$1\text{ pJ}$）的 $1200\times$；**高效并行计算的终极落脚点是最大化数据局部性、最小化片外数据搬运**。
