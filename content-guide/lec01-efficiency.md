Stanford CS149 第 1 讲（Kayvon Fatahalian & Kunle Olukotun）并不急于介绍某种具体并行语言或 API，而是先回答整门课程最底层的第一性原理问题：**为什么现代算力演进被迫放弃“单核提频 + 自动挖掘指令级并行”，全面转向“显式大规模并行 + 硬件专用化 + 访存局部性优化”？** 本精学导读将从三场课堂 Demo 揭示的并行三大瓶颈出发，依次打通超标量 ILP 依赖图、CMOS 功耗墙与 Dennard 缩放失效、Amdahl / Gustafson 扩展定律，以及由多级缓存与皮焦（pJ）能耗账本构成的访存与能耗屋顶线。

---

## 核心脉络与直觉建立：并行计算的第一性原理与全课地图

### 并行计算机的定义与三场课堂 Demo 的底层启示

CS149 开篇给出的并行计算机定义极为精炼：**并行计算机是一组协同工作以快速求解问题的处理单元集合**（a collection of processing elements that cooperate to solve problems quickly）。这句话包含两个同等重要的目标——既追求**性能**（Performance），也追求**效率**（Efficiency）。衡量性能最直接的指标是给定问题规模下的**加速比**（Speedup）：

$$
\text{Speedup}(P) = \frac{T_1}{T_P} = \frac{\text{使用 } 1 \text{ 个处理器的执行时间}}{\text{使用 } P \text{ 个处理器的执行时间}}
$$

课堂上的三场人工并行 Demo（让现场学生扮演“处理器”协作求和与传值）直接把后续 17 讲所有性能故障压缩成了三条普适物理规律：

1. **Demo 1（通信开销瓶颈）**：局部求和完成后，学生之间相互通报部分和的“通信耗时”压低了总加速比；当把“处理器”移得更近（降低物理延迟）或改为大声广播（提升通信带宽）后，加速比显著改善。
2. **Demo 2（4 处理器扩展与负载不均）**：扩展到 4 人后，部分学生提前算完进入空闲等待，而分配到重任务的同学仍在苦算。**同步栅栏的总耗时由最慢的那一个处理单元决定**，重新均衡切分工作量后加速比才得以释放。
3. **Demo 3（大规模并行下的通信-计算比失控）**：当任务本身的计算量极小、但需要频繁跨人传递数据时，**通信成本彻底淹没计算收益**，投入再多处理单元也无法换来有效加速。

<div class="callout" markdown="1">
<strong>贯穿全课的铁律：<code>FAST != EFFICIENT</code></strong><br/>
在并行工程中，“比单核跑得快”绝不是合格线。假设一台机器有 10 个处理器，你的并行程序只拿到了 $2\times$ 加速比，这并不是成功，而是说明<strong>并行效率</strong> $E(P) = S(P)/P = 20\%$，高达 $80\%$ 的硅片面积与功耗预算被白白浪费。更现实的例子来自本课 Assignment 1：在一台 4 核、支持 8 宽 AVX2 向量指令和超线程的 Intel CPU 上，单线程 <code>-O3</code> 基准与充分榨干硬件的并行代码之间存在 <strong>32×–40×</strong> 的差距；如果你只用多线程拿到 $4\times$ 加速，依然浪费了近 $90\%$ 的片上算力。
</div>

### CS149 三大核心主线与四道物理墙知识图谱

从本讲建立的物理边界出发，整门 CS149 的课程内容被清晰地组织为三条主线：**写出可扩展的并行程序**（分解任务、分配工作、管理通信与同步）、**理解并行硬件实现及其代价**（性能 vs 编程便利性 vs 硅片与功耗成本），以及**从程序员与架构师双视角审视效率**。以下知识图谱汇总了本讲剖析的四道物理墙及其在后续课程与 5 个官方实验中的映射关系：

| 物理约束 / 核心瓶颈 | 底层根源（本讲定量机理） | 催生的现代硬件演进 | 对应的软件抽象与后续章节 |
| :--- | :--- | :--- | :--- |
| **ILP 墙**（指令级并行墙） | 真数据依赖临界路径 $T_\infty$ + 乱序发射逻辑复杂度呈 $O(W^2)$ 扩张 | 单核发射宽度止步于 4–8 宽，不再盲目做宽乱序核 | 显式暴露线程级与数据级并行（[L02](../lec02-multicore1/)–[L04](../lec04-thoughtprocess/)） |
| **功耗墙**（Power Wall） | Dennard 缩放终结，$P_{\text{dyn}} = \alpha C V^2 f \propto f^3$ | 多核 CPU、SIMD 向量单元、异构大小核、GPU 与 AI 加速器（TPU / NPU / Trainium） | 多核 + ISPC + CUDA + NKI 编程（[L03](../lec03-multicore2/)、[L07](../lec07-gpuarch/)、[L10](../lec10-accelerators/)–[L11](../lec11-proghardware/)） |
| **扩展墙**（Scalability Wall） | 串行残余 $(1-p)$、负载不均、跨核同步与通信延迟 | 片上互连、硬件缓存一致性协议、原子原语与事务内存 | 任务图调度、Work-Stealing、无锁同步（[L05](../lec05-perfopt1/)、[L14](../lec14-coherence/)–[L18](../lec18-wrapup/)） |
| **访存与能耗墙**（Memory / Energy Wall） | Kaby Lake DRAM 延迟 ~248 cycles；读 64b LPDDR 耗能 $1200\text{ pJ}$（为 FP 运算的 $60\times$） | L1/L2/L3 多级缓存、GPU Shared Memory、AI 芯片片上 SRAM（SBUF） | Cache Blocking、算子融合、提升算术强度（[L06](../lec06-perfopt2/)、[L09](../lec09-dnninference/)、[L13](../lec13-aiperfopt/)） |

![Slide 16：CS149 五大编程作业全栈路线图——从 Assignment 1 多核 CPU（ISPC）、Assignment 2 异步任务图调度，进阶至 Assignment 3 GPU CUDA 渲染器、Assignment 4 AI 加速器 DNN 优化与 Assignment 5 极限 CUDA Kernel 调优](/assets/images/efficiency_s16.png)

---

## 关键机制、数学推导与代码剖析

### 机制一：指令流执行、依赖 DAG 与超标量 ILP 墙

#### 1. 从处理器视角重新认识“程序”

从高级语言写下的 C 循环（如 Slide 25–26 将 `x` 连续翻倍 10 次）到真正运行在硅片上的机器码，处理器眼中并不存在 `for` 循环或高级抽象——**程序只是一串顺序排列的指令序列**，每条指令读取并修改计算机的**状态**（寄存器文件与主存中的字节值）。

在最简顺序标量处理器（Professor Kayvon's Very Simple Processor，Slide 29–35）中，硬件由三大部件组成：**取指/译码单元**（Fetch/Decode）、**执行上下文**（寄存器 `R0..R3` 等程序状态）和**算术逻辑单元**（ALU）。执行一条 `add R0 <- R0, R1` 历经四步：取指译码 → 读源寄存器 → ALU 运算 → 写回目标寄存器，每周期推进 1 条指令。

#### 2. Work-Span 下界与超标量（Superscalar）ILP 上限证明

2005 年以前，软件工程师之所以可以坐享“免费午餐”（单核性能约每 18 个月翻倍，Slide 22），靠的是两大硬件红利：**挖掘指令级并行（ILP）**与**提高时钟频率**。超标量处理器在硬件层面配备多套取指/译码器和多个执行单元，并加入复杂的**乱序控制逻辑**（Out-of-Order Control Logic），自动在单条指令流中寻找互不依赖的指令并发执行（或由编译器静态编码依赖）。

考察 Slide 37–44 的 5 指令汇编程序 `a = x*x + y*y + z*z`（初始 `R0=x, R1=y, R2=z`）：

```asm
1: mul R0, R0, R0    ; R0 = x * x
2: mul R1, R1, R1    ; R1 = y * y
3: mul R2, R2, R2    ; R2 = z * z
4: add R0, R0, R1    ; R0 = x*x + y*y      (真数据依赖 RAW: 依赖指令 1, 2)
5: add R3, R0, R2    ; R3 = x*x + y*y + z*z (真数据依赖 RAW: 依赖指令 4, 3)
```

将其抽象为**指令依赖有向无环图**（Instruction Dependency DAG），立即得到并行计算最核心的两个不变量：
- **总工作量**（Work，$T_1$）：单执行单元顺序跑完所有指令所需的总周期数，此处 $T_1 = 5$。
- **关键路径长度**（Span / Critical Path，$T_\infty$）：即便拥有无限多个执行单元，受限于不可打破的真数据依赖链（Read-After-Write, RAW），完成程序所需的最少周期数，此处 $T_\infty = 3$。

```text
Cycle 1 (ILP = 3):   [1: mul R0=x*x]     [2: mul R1=y*y]     [3: mul R2=z*z]
                            \                  /                    |
                             \                /                     |
Cycle 2 (ILP = 1):            [4: add R0=R0+R1]                     |
                                      \                            /
                                       \                          /
Cycle 3 (ILP = 1):                      [5: add R3 = R0 + R2]
```

对于任意发射宽度为 $W$ 的超标量处理器，程序执行时间严格受限于 **Work-Span 下界定理**：

$$
T_W \ge \max\!\left(\frac{T_1}{W},\; T_\infty\right)
$$

代入 $T_1 = 5,\; T_\infty = 3$ 逐一检验：
- **$W = 1$（单发射）**：顺序执行 5 周期，$T_1 = 5$。
- **$W = 2$（双发射）**：第 1 周期发射 `{1, 2}`，第 2 周期发射 `{3, 4}`，第 3 周期发射 `{5}`，总耗时 $T_2 = 3 = \max(5/2, 3)$，**已触及理论下界**。
- **$W = 3$（三发射）**：第 1 周期发射 `{1, 2, 3}`，但第 2 周期只能执行 `{4}`（2 个单元闲置），第 3 周期只能执行 `{5}`（2 个单元闲置），总耗时依然是 $T_3 = 3$！

该程序的平均指令级并行度仅为 $\overline{\text{ILP}} = T_1 / T_\infty = 5/3 \approx 1.67$。同时，Slide 40 提出了一个极其关键的架构语义问题：**并行乱序调度“尊重程序序（respects program order）”究竟意味着什么？** 它并不要求指令在物理时间上严格按源代码行号依次执行，而是要求**最终对外可观测的架构状态（寄存器与内存输出）与严格顺序执行完全一致**——即任意真数据依赖（以及精确异常、分支控制语义）必须被严格遵守。

#### 3. 分支控制依赖与超标量收益递减

在真实通用代码中，情况比纯算术表达式严峻得多。观察 Slide 47 的含分支程序（PC `00`–`10`）：

```c
00: a = 2;
01: b = 4;
02: tmp2 = a + b;      // 6
03: tmp3 = tmp2 + a;   // 8
04: tmp4 = b + b;      // 8
05: tmp5 = b * b;      // 16
06: tmp6 = tmp2 + tmp4;// 14
07: tmp7 = tmp5 + tmp6;// 30
08: if (tmp3 > 7)
09:     print tmp3;
10: else print tmp7;
```

这段代码清晰暴露了超标量挖掘 ILP 的双重硬伤：第一，真依赖链（`00/01 -> 02 -> 03 -> 08 -> 09`）天然拉长了 $T_\infty$；第二，硬件在 `08` 处遭遇条件分支，若为了凑足发射宽度而提前投机计算 `04..07` 或错误路径，一旦分支走向 `print tmp3`，大量计算出的中间结果会被作废，徒耗动态功耗。

Johnson（1991）与 Culler & Singh 的经典实测曲线（Slide 48）给出了最终判决：**绝大部分通用程序可用的 ILP 在发射宽度 $W \approx 4$ 时即已基本榨干**；将发射宽度继续扩张到 8、12、16，换来的加速微乎其微，而乱序调度窗口、寄存器重命名和依赖比较器的硅片面积与布线功耗却随宽度呈 $O(W^2)$ 飙升。工业界将其总结为**波拉克法则**（Pollack's Rule）：

$$
\text{Single-Core Performance} \propto \sqrt{\text{Core Area}}
$$

把单核面积翻倍，只能换来约 $\sqrt{2} \approx 1.41\times$ 的性能，却要付出翻倍的晶体管与功耗代价——继续做大单核在工程上彻底破产。

---

### 机制二：CMOS 功耗方程、Dennard 缩放终结与硬件专用化

#### 1. 晶体管总功耗方程与亚阈值漏电

单核提频的终结源于半导体物理底层的**功耗墙**（Power Wall，Slides 50–52）。CMOS 芯片的总功耗由动态开关功耗与静态漏电功耗两部分组成：

$$
P_{\text{total}} = P_{\text{dyn}} + P_{\text{static}} = \alpha \cdot C \cdot V_{\text{dd}}^2 \cdot f + V_{\text{dd}} \cdot I_{\text{leak}}
$$

- $\alpha \in [0, 1]$：**活动翻转因子**（每个周期发生 $0 \to 1$ 翻转的电路比例）；
- $C$：**等效开关电容**（与晶体管尺寸和金属互连长度相关）；
- $V_{\text{dd}}$：**核心供电电压**；
- $f$：**时钟频率**；
- $I_{\text{leak}}$：**静态漏电流**，晶体管即使处于非激活状态也在持续漏电发热，其幅值随阈值电压 $V_{\text{th}}$ 下降呈指数级恶化：

$$
I_{\text{leak}} \propto \exp\!\left(-\frac{V_{\text{th}}}{n \cdot V_T}\right), \qquad V_T = \frac{k_B T}{q} \approx 26\text{ mV}\;(\text{室温 } 300\text{ K})
$$

#### 2. Dennard 缩放黄金时代的终结（2005 拐点）

当工艺制程将晶体管线性尺寸（沟道长度 $L$、宽度 $W$、栅氧厚度 $t_{\text{ox}}$）按因子 $\kappa > 1$（通常每代 $\kappa \approx \sqrt{2}$）等比微缩时，两代物理规律的对比一目了然：

| 物理量 | Dennard 缩放时代（1974–2005） | 后 Dennard 时代（2005 至今，$V_{\text{dd}}$ 触底） |
| :--- | :---: | :---: |
| 晶体管线性尺寸 $L, W, t_{\text{ox}}$ | $1/\kappa$ | $1/\kappa$ |
| 单位面积晶体管密度 | $\kappa^2$ | $\kappa^2$ |
| 单晶体管电容 $C_{\text{tx}}$ | $1/\kappa$ | $1/\kappa$ |
| 供电电压 $V_{\text{dd}}$ | $1/\kappa$ | **$\approx 1$（被漏电锁定在 0.7–1.0 V）** |
| 时钟频率 $f$ | $\kappa$ | 若强行拉高 $\kappa$，热密度直接失控 |
| 单晶体管动态功耗 $\alpha C_{\text{tx}} V_{\text{dd}}^2 f$ | $(1/\kappa)(1/\kappa^2)(\kappa) = 1/\kappa^2$ | 同频时 $1/\kappa$；提频时 $1$ |
| **单位面积功耗密度 $P / \text{Area}$** | **$\kappa^2 \times (1/\kappa^2) = 1$（恒定）** | **$\kappa$（同频）或 $\kappa^2$（提频）$\to$ 撞上功耗墙** |

2005 年前后，$V_{\text{th}}$ 逼近物理极限——再降 $V_{\text{th}}$ 会让 $I_{\text{leak}}$ 指数爆炸，芯片哪怕空转也会过热烧毁。$V_{\text{th}}$ 降不动，为了维持可靠开关速度与抗噪容限，$V_{\text{dd}}$ 也被锁死。与此同时，在给定工艺下，芯片能稳定运行的最高频率近似与供电电压线性正相关（Slide 52 指出 *Maximum allowed frequency determined by processor's core voltage*），由此导出严酷的**频率-功耗立方定律**：

$$
f \propto V_{\text{dd}} \implies P_{\text{dyn}} = \alpha C V_{\text{dd}}^2 f \propto f^3
$$

这就是 AnandTech 实测功耗曲线随主频陡峭上翘的物理根源。Herb Sutter 在 2005 年的著名论断 *The Free Lunch is Over*（Slides 50, 53）成为分水岭：**晶体管密度仍在随摩尔定律增长，但时钟频率与 ILP 双双停滞，性能提升只能依靠将多余晶体管变成更多并行执行单元或专用硬件。**

#### 3. 架构师的破局之道：多核降频、异构并行与领域专用加速器（DSA）

理解了 $P_{\text{dyn}} \propto C V^2 f$ 与 $f \propto V$，就能从数学上立刻看懂现代芯片的演进逻辑：用 **2 个半频核心**（$C' = 2C_0,\; f' = 0.5 f_0$）替代 **1 个全频核心**维持同等峰值吞吐率时，只要电压能相应下调（例如理想降至 $0.5 V_0$ 或实际受限降至 $0.7 V_0$），总动态功耗就能骤降 **$51\%$ 至 $75\%$**！把省下的热设计功耗（TDP）重新投入更多核心，就能在不烧毁芯片的前提下让总算力倍增。

![Slide 54：Intel “Comet Lake” 第 10 代 Core i9 10 核桌面 CPU（2020，95 W TDP）晶圆解剖图——利用持续增长的晶体管预算横向铺设 10 个独立处理器核，取代不可持续的单核高频竞赛](/assets/images/efficiency_s54.png)

现代计算系统沿着**能耗约束与并行规模**分化出完整的硬件谱系（Slides 51–69）：
- **同构多核 + SIMD 向量 CPU**：如 Intel 10 核 Core i9-10900K（95 W）、AMD Ryzen Threadripper 3990X（64 核、4.3 GHz Chiplet 架构），通过“多核线程并行 × 单核 AVX 向量并行”压榨通用算力。
- **大规模吞吐型 GPU 与超算**：如 NVIDIA GeForce RTX 4090（AD102，760 亿晶体管，144 个 SM 共 18,432 个 FP32 乘法器，450 W TDP）；Oak Ridge 国家实验室的 Frontier 超算聚合了 9,472 颗 64 核 AMD CPU（606,208 CPU 核）与 37,888 颗 Radeon GPU，整机功耗高达 **21 兆瓦**（MW）。
- **移动端功耗优先与异构 SoC**：手机处理器功耗上限仅 **0.5–2 W**（iPhone 13 电池容量 3227 mAh / 12.4 Wh；Apple M1 笔记本整芯约 13 W）。Slide 64 点出了省电的两重价值：一是**功耗 = 发热**（省电即可避免降频热节流，在固定时间内跑出更高性能，并降低数据中心制冷成本）；二是**功耗 = 续航**（在足够性能下延长移动设备工作时间）。因此 Apple A15 Bionic（150 亿晶体管）采用 2 大核 + 4 小核 CPU、多核 GPU，并集成专用 Neural Engine（NPU）、音视频编解码与运动协处理器。
- **领域专用加速器**（DSA, Domain-Specific Accelerators）：当通用核心的取指、译码、分支预测与缓存一致性本身成为能效累赘时，架构师彻底剥离通用控制逻辑，将硅片面积集中投入高密度矩阵引擎与片上高速缓冲（如 Google TPU Pod、NVIDIA Tensor Core、AWS Trainium、Cerebras 晶圆级引擎、GraphCore IPU、SambaNova SN10、Apple Neural Engine 与华为 Kirin NPU）。

![Slide 69：现代专用 AI 硬件生态全景——Google TPU v3、华为 Kirin NPU、Apple Neural Engine、GraphCore IPU、NVIDIA Ampere Tensor Cores、Cerebras 晶圆级引擎、SambaNova Cardinal SN10 与 AWS Trainium，展示“大规模并行 + 领域专用化”的能效跃升路线](/assets/images/efficiency_s69.png)

---

### 机制三：并行扩展定律——Amdahl 强扩展 vs Gustafson 弱扩展

硬件给了成百上千个执行单元，软件到底能跑多快？本讲的量化分析离不开两条互补的扩展定律。

#### 1. Amdahl 定律（Strong Scaling，强扩展：固定问题规模）

设单核执行给定规模程序的总时间为 $T_1 = 1$，其中可完美并行的工作量占比为 $p \in [0, 1]$，不可并行的串行残余（文件解析、内存分配、线程派发、全局归约同步等）占比为 $(1 - p)$。当硬件提供联合并行度 $P$（例如 $C$ 个物理核 × $W$ 宽 SIMD，即 $P = C \times W$）时，理想总耗时为 $T_P = (1 - p) + p/P$，由此导出 **Amdahl 加速比**与**硬件并行效率**：

$$
S_{\text{Amdahl}}(P) = \frac{1}{(1 - p) + \dfrac{p}{P}}, \qquad \lim_{P \to \infty} S_{\text{Amdahl}}(P) = \frac{1}{1 - p}
$$

$$
E(P) = \frac{S_{\text{Amdahl}}(P)}{P} = \frac{1}{P(1 - p) + p}
$$

**工程警示**：串行比例哪怕只有 $5\%$（$p = 0.95$），无论砸入多少核心，加速比绝对上限都被锁死在 $1 / 0.05 = 20\times$。此时盲目把并行度 $P$ 从 64 扩到 512，加速比几乎原地踏步，而并行效率 $E(P)$ 会断崖式暴跌。

#### 2. Gustafson 定律（Weak Scaling，弱扩展：固定运行时间、放大问题规模）

如果只看 Amdahl 定律，拥有 60 万核心的 Frontier 超算似乎毫无意义。Gustafson（1988）给出了另一半真相：在气象仿真、电影级光线追踪和万亿参数大模型训练中，我们购买更庞大的并行集群，通常不是为了把一个小任务从 10 秒压到 1 毫秒，而是为了在**相同的可接受墙钟时间 $T_P = 1$ 内，求解问题规模随 $P$ 同步放大的超大规模任务**。

设在 $P$ 处理器上运行放大后的问题时，串行耗时占比为 $(1 - p')$、并行耗时占比为 $p'$。若把这同一个大问题放回单核机器，其串行部分仍耗时 $(1 - p')$，并行部分则需耗时 $P \cdot p'$，因此**缩放加速比**为：

$$
S_{\text{Gustafson}}(P) = \frac{(1 - p') + P \cdot p'}{1} = (1 - p') + p' \cdot P = P - (1 - p')(P - 1)
$$

| 对比维度 | Amdahl 定律（强扩展 Strong Scaling） | Gustafson 定律（弱扩展 Weak Scaling） |
| :--- | :--- | :--- |
| **固定不变量** | 总工作量（问题规模）固定 | 目标运行时间（时间预算）固定 |
| **参数定义** | $p$：单核跑原问题时的并行占比 | $p'$：$P$ 核跑放大问题时的并行时间占比 |
| **$P \to \infty$ 行为** | 渐近锁死于常数天花板 $\dfrac{1}{1 - p}$ | 随 $P$ 呈斜率为 $p'$ 的**线性增长** |
| **典型工程目标** | 压缩单帧渲染延迟、压低单条请求推理延迟（Latency） | 加密流体网格分辨率、扩大训练 Batch 与模型参数量（Throughput） |

---

### 机制四：访存墙、多级缓存状态机与皮焦（pJ）能耗屋顶线

Slide 70 给出了全讲最具实战价值的一句箴言：**“实现高效计算几乎总是归结为高效访问数据。”**（Achieving efficient processing almost always comes down to accessing data efficiently.）

#### 1. 访存延迟停顿（Memory Stall）与缓存的本质

在编程抽象层，主存是一块按字节编址的线性数组，通过 `ld R0 <- mem[R2]` 将 4 字节载入寄存器（Slides 72–73）。但在真实硅片上，一次片外 DRAM 读取需要 **上百个时钟周期**。观察 Slide 75 的三指令片段：

```asm
ld  r0, mem[r2]    ; 若缺失于缓存，需等待 ~248 个周期才能返回 DRAM 数据
ld  r1, mem[r3]    ; 同样面临数百周期延迟
add r0, r0, r1     ; 真数据依赖！必须干等上述两条 load 全部返回才能执行（Processor Stall）
```

**缓存**（Cache）是不改变程序语义、却彻底改写性能的片上硬件实现细节：它以**缓存行**（Cache Line）为最小搬运粒度，利用 **LRU**（最近最少使用）等替换策略，把最近访问过的数据副本留在紧邻 ALU 的高速 SRAM 中，同时达到两个目的——**压缩访存停顿延迟**，以及**提供远超片外 DRAM 的高聚合带宽**（Slide 81）。

#### 2. 逐拍追踪 Slide 79–80：空间局部性、时间局部性与 Capacity Miss

假设一个极简教学缓存：总容量 8 字节，每条缓存行 4 字节（共容纳 **2 条缓存行**），采用全相联 LRU 替换策略，访存面向 16 字节数组 `0x0..0xF`（划分为 `Line 0x0`、`Line 0x4`、`Line 0x8`、`Line 0xC` 四行）：

- **模式 A（Slide 79：局部性命中典范）**：访问序列 `0x0 → 0x1 → 0x2 → 0x3 → 0x2 → 0x1 → 0x4 → 0x1`。
  - 访问 `0x0` 触发 **Cold Miss**（强制冷缺失），硬件整行载入 `Line 0x0`（包含 `0x0..0x3`）；
  - 随后的 `0x1, 0x2, 0x3` 全部借**空间局部性**（Spatial Locality）命中；
  - 折返访问 `0x2, 0x1` 借**时间局部性**（Temporal Locality）命中；
  - 访问 `0x4` 触发第二次 Cold Miss，载入 `Line 0x4`，此时缓存恰存 `{Line 0x0, Line 0x4}`，再访问 `0x1` 依然命中！8 次访存仅 2 次缺失（缺失率 25%）。
- **模式 B（Slide 80：工作集溢出的容量缺失）**：顺序扫描整块 16 字节数组 `0x0..0xF` 后，立刻回头访问 `0x0`。
  - 扫到 `0x8` 时，2 个槽位已满，LRU 被迫驱逐 `Line 0x0`；
  - 扫到 `0xC` 时，LRU 被迫驱逐 `Line 0x4`，扫描结束时缓存仅剩 `{Line 0x8, Line 0xC}`；
  - 当第二轮重新访问 `0x0` 时，明明刚刚读过的数据已被挤出缓存，触发 **Capacity Miss**（容量缺失）并驱逐 `Line 0x8`！如果继续顺序扫完第二轮，后续 `0x4, 0x8, 0xC` 会产生灾难性的**全盘颠簸（Thrashing）**，每一行都发生容量缺失。

#### 3. 多级缓存层级与 AMAT 定量模型

现代处理器采用容量逐级增大、延迟逐级上升的多级缓存金字塔（Slide 82–83，4 GHz Intel Kaby Lake 基线）：

![Slide 82：现代处理器多级缓存层级硬件实现——从核心出发依次经过 L1（32 KB）、L2（256 KB）、L3（20 MB）直达 DRAM（64 GB），用容量换延迟，逐层过滤昂贵的片外主存访问](/assets/images/efficiency_s82.png)

| 存储层级 | 典型容量（Slide 82） | 命中延迟（4 GHz Kaby Lake，Slide 83） | 绝对时间换算 | 相对 L1 延迟倍数 |
| :--- | :---: | :---: | :---: | :---: |
| **L1 Cache** | 32 KB | **4 cycles** | ~1.0 ns | $1\times$ |
| **L2 Cache** | 256 KB | **12 cycles** | ~3.0 ns | $3\times$ |
| **L3 Cache** | 20 MB | **38 cycles** | ~9.5 ns | $9.5\times$ |
| **DRAM（最佳情形）** | 64 GB | **~248 cycles** | ~62.0 ns | **$62\times$** |

三级缓存系统的**平均访存时间**（AMAT, Average Memory Access Time）由递归公式精确刻画：

$$
\text{AMAT} = t_{L1} + m_{L1} \cdot \Big( \Delta t_{L2} + m_{L2} \cdot \big( \Delta t_{L3} + m_{L3} \cdot \Delta t_{\text{DRAM}} \big) \Big)
$$

其中 $m_{Li}$ 为第 $i$ 级缓存的局部缺失率，增量缺失惩罚取 $\Delta t_{L2} = 8,\; \Delta t_{L3} = 26,\; \Delta t_{\text{DRAM}} = 210$ cycles：
- **高局部性程序**（$m_{L1} = 2\%,\; m_{L2} = 10\%,\; m_{L3} = 10\%$）：
  $$\text{AMAT} = 4 + 0.02 \times \big(8 + 0.1 \times (26 + 0.1 \times 210)\big) \approx \mathbf{4.25\text{ cycles}}$$
- **跨步随机访存/容量颠簸程序**（$m_{L1} = 50\%,\; m_{L2} = 80\%,\; m_{L3} = 80\%$）：
  $$\text{AMAT} = 4 + 0.5 \times \big(8 + 0.8 \times (26 + 0.8 \times 210)\big) = \mathbf{85.6\text{ cycles}}$$

同样一段硬件，仅仅因为访存局部性崩坏，单次访存的平均等待成本就恶化了 **$20\times$ 以上**。

#### 4. 带宽 Roofline 与皮焦（pJ）能耗屋顶线

当程序借助多核、SIMD 或 GPU 大量线程把访存延迟隐藏掉之后，真正决定性能上限的是**算术强度**（Arithmetic Intensity, $I$）与硬件的 **Roofline 性能不等式**：

$$
I = \frac{\text{Total FLOPs}}{\text{Total DRAM Bytes Transferred}}\;\left[\text{FLOP/Byte}\right], \qquad \text{Perf} \le \min\!\Big( P_{\text{peak}},\;\; I \times B_{\text{mem}} \Big)
$$

当 $I < I^* = P_{\text{peak}} / B_{\text{mem}}$ 时，核函数落入 **Memory-Bound（带宽受限区）**——增加再多核心也无法提速，唯一解药是提升片上数据复用（提高 $I$）；只有 $I > I^*$ 时，程序才进入 **Compute-Bound（算力受限区）**。

更震撼的物理现实藏在 Slide 84（Bill Dally 与 Tom Olson 的能效基准数据）中——**数据搬运不仅慢，而且极其耗电**：

| 操作类型（Slide 84 基准） | 单次操作能耗（不含取指译码开销） | 折算单位字节能耗 | 相对单次 FP 运算倍数 |
| :--- | :---: | :---: | :---: |
| 整数逻辑运算（Integer Op） | **~1 pJ** | — | $0.05\times$ |
| 浮点逻辑运算（FP Op） | **~20 pJ** | — | $1\times$ |
| 片上本地 SRAM（1 mm）读 64 bit | **~26 pJ** | **$3.25\text{ pJ/B}$** | $1.3\times$ |
| 移动低功耗 DRAM（LPDDR）读 64 bit | **~1200 pJ** | **$150\text{ pJ/B}$** | **$60\times$（为整数运算的 $1200\times$！）** |

直接代入这套物理账本，立刻推出两个改变系统设计范式的硬核结论：
1. **验证 10 GB/s 访存功耗红线**：以 $B = 10\text{ GB/s}$ 持续读取 LPDDR，仅片外读写功耗即达 $10^{10}\text{ B/s} \times 150\text{ pJ/B} = 1.5\text{ W}$（计入内存控制器与 PHY 约 **$1.6\text{ W}$**）。而整颗手机 GPU 的总功耗预算只有 **$1\text{ W}$**（手机还要同时驱动 CPU、屏幕与射频）！单单维持 10 GB/s 的片外数据流就会直接击穿移动端热功耗上限。
2. **推导能效平衡算术强度**（Energy Roofline Ridge Point）：完成 1 次浮点运算的综合能耗为 $E_{\text{per-FLOP}}(I) = e_{\text{op}} + e_{\text{DRAM}}/I = 20 + 150/I\text{ pJ}$。要让**算术计算能耗不低于片外数据搬运能耗**，必须满足：

$$
\frac{150\text{ pJ/B}}{I} \le 20\text{ pJ/FLOP} \implies I \ge I_{\text{energy}}^* = \mathbf{7.5\text{ FLOP/Byte}}
$$

只要通过 **Cache Blocking（缓存分块）** 或 **Kernel Fusion（算子融合）** 将数据留在片上 SRAM 中反复使用，单字节读取能耗就能从 $150\text{ pJ/B}$ 骤降至 $3.25\text{ pJ/B}$——**直降 $46\times$**！这正是后续 [Assignment 3](../lab-asst3/)（CUDA Shared Memory）、[Assignment 4](../lab-asst4-trainium2/)（Trainium2 SBUF）与 [Assignment 5](../lab-asst5-kernels/)（FlashAttention）所有顶级优化的共同物理原点。

---

### 常见工程误区（Pitfalls）速查

1. **误区一：“线程数开得越多、核心买得越多，程序就一定越快”**
   - **真相**：在存在串行残余（Amdahl 瓶颈）、负载失衡（Demo 2）、高频同步（Demo 3）或已触及 DRAM 带宽墙（Memory-Bound）时，盲目增加核心数不仅无法提速，还会因为缓存颠簸、总线争用与线程切换引发**负扩展**（Negative Scaling）。
2. **误区二：“单核代码本来就不慢，先直接并行化再说”**
   - **真相**：`FAST != EFFICIENT`。如果单核基准代码本身充满不必要的内存拷贝、低效数学库调用或缓存缺失，哪怕在 8 核上跑出“漂亮”的 $7.5\times$ 相对加速比，绝对性能依然远落后于经过局部性与向量化打磨的高效实现。正如 Amdahl 定律所揭示，优化未被并行化的串行段往往比盲目加核收益大得多。
3. **误区三：“算法的时间复杂度（FLOPs 数量）越低，实测运行一定越快、越省电”**
   - **真相**：在现代硬件上，一次 LPDDR 64-bit 读取（$1200\text{ pJ}$、$248\text{ cycles}$）的代价相当于 60 次浮点运算。**算子重计算**（Recomputation，如 FlashAttention 舍弃写回中间注意力矩阵，改在片上重算）虽然增加了 FLOPs，但大幅削减了片外 HBM/DRAM 往返流量，反而同时实现数倍提速与巨幅节能。
4. **误区四：“硬件乱序执行和编译器 `-O3` 会自动帮我挖出全部并行度”**
   - **真相**：单核超标量硬件只能在一个有限的指令窗口内挖掘 2–4 宽的局部 ILP，无法跨越复杂指针别名、控制流与大规模循环结构去自动调度多核线程或跨 SM 的数据并行；程序员必须通过合理的并行抽象与数据结构布局显式暴露并行性与局部性。

---

## 互动实验与高阶工程自测题

### 互动实验室：探索多核 × SIMD 联合加速与 Amdahl 瓶颈

下方交互计算器将现代 CPU 的两个正交硬件并行维度——**CPU 核心数 $C$**（1–64）与 **SIMD 向量宽 $W$**（1–16 lanes）——结合**可并行比例 $p$**（50%–100%）联动建模，实时给出理论硬件并行度 $P = C \times W$、Amdahl 实际加速比 $S(P)$ 与硬件并行效率 $E(P)$。请按以下三组对照实验亲手拖动滑块验证本讲核心定律：

<div data-widget="cs149-amdahl-simd"></div>

1. **实验 A（感受 1% 串行残余的杀伤力）**：固定 $C = 8,\; W = 8$（理论并行度 $64\times$），将 $p$ 依次拨到 `95%`、`99%`、`100%`。观察实际加速比从 **$15.42\times$**（效率仅 $24.1\%$）跃升至 **$39.26\times$**（效率 $61.3\%$）再跳到 **$64.00\times$**——最后 $1\%$ 的串行同步或尾处理，竟能吃掉将近 $40\%$ 的硬件算力！
2. **实验 B（验证 `FAST != EFFICIENT`）**：固定 $p = 90\%,\; W = 1$，把核心数 $C$ 从 `4` 一路拉满到 `64`。你会看到硬件投入暴涨 $16\times$，但加速比仅从 **$3.08\times$** 艰难爬升到 **$8.77\times$**，并行效率从 $76.9\%$ 崩塌至 **$13.7\%$**。如果再把 $W$ 拉到 `8`（$P = 512$），效率更会惨跌至 **$1.92\%$**。
3. **实验 C（对应 Assignment 1 四核 AVX2 实战预期）**：设定 $C = 4,\; W = 8$（理论 $32\times$），观察为了拿到 $25\times$ 以上的实测加速比，$p$ 至少需要推高到多少？（提示：调至 `99%` 看看是否刚好跨线！）

### 高阶工程自测思考题

<details class="problem-details">
<summary>自测题 1（CMOS 功耗物理推导）：为什么 2 个半频核心比 1 个全频核心维持相同峰值吞吐时，最多可省电高达 75%？</summary>
<div class="details-body" markdown="1">

设基准单核工作在频率 $f_0$、供电电压 $V_0$、等效开关电容 $C_0$，吞吐率为 $1\text{ unit}$，动态功耗为 $P_0 = \alpha C_0 V_0^2 f_0$。现改为 **2 个同构核心并行**（总电容 $C = 2 C_0$），并将每个核心频率降至 $f_1 = 0.5 f_0$，维持相同总吞吐率 $2 \times 0.5 = 1\text{ unit}$：

1. **理想线性降压情形（$V_1 = 0.5 V_0$）**：
   $$
   P_{\text{2-core}} = \alpha (2 C_0) (0.5 V_0)^2 (0.5 f_0) = 2 \times 0.25 \times 0.5 \cdot P_0 = 0.25\, P_0
   $$
   总动态功耗直降 **$75\%$**！
2. **受限于阈值电压下限的实际情形（仅降压至 $V_1 = 0.7 V_0$）**：
   $$
   P_{\text{2-core}} = 2 \times (0.7)^2 \times 0.5 \cdot P_0 = 0.49\, P_0
   $$
   依然节省 **$51\%$** 功耗。

**核心前提**：上述能效红利**完全依赖于软件存在足够并行度去同时喂饱两个核心**；如果代码是纯串行的，第二个核心处于空闲漏电状态，单核降频反而会让程序慢一倍。

</div>
</details>

<details class="problem-details">
<summary>自测题 2（超标量 DAG 与控制依赖）：考察 Slide 47 含分支程序（PC 00–10），假设每条指令延迟 1 周期且不跨分支投机执行，求真分支（<code>tmp3 &gt; 7</code>）下的最小关键路径 $T_\infty$，并解释为何提前计算 <code>04..07</code> 会拉低能效。</summary>
<div class="details-body" markdown="1">

回溯输出 `09: print tmp3` 所需的全部真数据依赖（RAW）链条：
- **第 1 周期**：`00: a = 2` 与 `01: b = 4` 无依赖，可并发执行；
- **第 2 周期**：`02: tmp2 = a + b`（依赖 `00, 01`）；
- **第 3 周期**：`03: tmp3 = tmp2 + a`（依赖 `02, 00`）；
- **第 4 周期**：`08: if (tmp3 > 7)`（依赖 `03`）；
- **第 5 周期**：`09: print tmp3`（控制依赖于 `08`，数据依赖于 `03`）。

因此有效计算的关键路径长度为 **$T_\infty = 5$ 周期**。

**为何提前执行 `04..07` 损害能效**：在乱序超标量引擎中，由于 `04: tmp4 = b + b`、`05: tmp5 = b * b`、`06`、`07` 在指令序列中位于 `if` 之前且不依赖 `tmp3`，硬件会在第 2–4 周期利用空闲 ALU 将它们全部算出。然而当 `08` 判定进入真分支后，`tmp4..tmp7` 的结果完全无用，这部分电路翻转消耗的动态功耗 $\alpha C V^2 f$ 全部沦为浪费。这正是通用乱序核在控制密集型代码上能效低下的典型写照。

</div>
</details>

<details class="problem-details">
<summary>自测题 3（Amdahl 强扩展反解）：某 4 核 × 8 宽 AVX2 机器（理论并行度 $P = 32$）运行单核耗时 100 ms 的图像处理程序，其中 2 ms 为纯串行 I/O 解析、98 ms 可完美并行。求理论最大加速比与并行效率；若要求实测加速比突破 $25\times$，串行部分必须压缩至多少毫秒以内？</summary>
<div class="details-body" markdown="1">

1. **当前理论上限与效率**：
   - 可并行比例 $p = 98 / 100 = 0.98$，串行比例 $1 - p = 0.02$；
   - Amdahl 加速比：
     $$
     S(32) = \frac{1}{0.02 + \dfrac{0.98}{32}} = \frac{1}{0.02 + 0.030625} = \frac{1}{0.050625} \approx \mathbf{19.75\times}
     $$
   - 硬件并行效率：$E(32) = 19.75 / 32 \approx \mathbf{61.7\%}$。
2. **反解 $S(32) \ge 25$ 所需的串行预算**：
   设优化后的串行比例为 $s = 1 - p$，要求总归一化时间不超过 $1/25 = 0.04$：
   $$
   s + \frac{1 - s}{32} \le 0.04 \implies \frac{31}{32} s \le 0.04 - 0.03125 = 0.00875 \implies s \le 0.00903
   $$
   因此串行耗时必须压低至 **$0.90\text{ ms}$ 以内**——也就是说，仅仅 2 ms 的“小串行段”也必须砍掉一半以上，才能让 32 路硬件真正跑出 $25\times$ 加速！

</div>
</details>

<details class="problem-details">
<summary>自测题 4（缓存状态机与循环分块代码改写）：沿用 Slide 80 的 8 字节全相联 LRU 缓存（2 行 × 4 字节/行），对 16 字节数组 <code>A[0..15]</code> 执行两轮顺序累加。统计命中、Cold Miss 与 Capacity Miss 次数，并写出消除全部 Capacity Miss 的 C 语言分块改写。</summary>
<div class="details-body" markdown="1">

原始双层循环 `for (pass = 0; pass < 2; pass++) for (i = 0; i < 16; i++) sum += A[i];` 共产生 $2 \times 16 = 32$ 次字节读取：
- **第 1 轮（`pass = 0`）**：访问 `0x0, 0x4, 0x8, 0xC` 触发 **4 次 Cold Miss**，同缓存行其余 12 次全部 Hit；轮末缓存驻留 `{Line 0x8, Line 0xC}`。
- **第 2 轮（`pass = 1`）**：访问 `0x0` 发生 **Capacity Miss**（驱逐 `0x8`），随后 `0x4`（驱逐 `0xC`）、`0x8`（驱逐 `0x0`）、`0xC`（驱逐 `0x4`）逐一引发 **Capacity Miss**，共 **4 次 Capacity Miss** 与 12 次 Hit。
- **总计**：24 次 Hit、4 次 Cold Miss、4 次 Capacity Miss（片外搬运 8 条缓存行，共 32 字节）。

**消除全部 Capacity Miss 的循环分块（Cache Blocking）改写**：按缓存容量（8 字节 = 2 行）切分外层块，对每个工作集块在驱逐前一次性完成全部 2 轮复用：

```c
for (int block = 0; block < 16; block += 8) {
    for (int pass = 0; pass < 2; pass++) {
        for (int i = block; i < block + 8; i++) {
            sum += A[i];
        }
    }
}
```

改写后，每个 8 字节块在 `pass = 0` 触发 2 次 Cold Miss 后完整常驻缓存，`pass = 1` 达到 **100% 命中**——**Capacity Miss 从 4 次清零至 0 次**，片外 DRAM 流量直接减半（32 B → 16 B）。

</div>
</details>

<details class="problem-details">
<summary>自测题 5（移动端 GPU 1 W 能耗屋顶线实战）：某手机 GPU 功耗墙严格限定为 1.0 W（忽略漏电与控制开销），按 Slide 84 数据（FP 运算 20 pJ，LPDDR 读写 150 pJ/B）执行逐元素向量加法 <code>C[i] = A[i] + B[i]</code>（FP32，每次加法读 8 B + 写 4 B 共搬运 12 B）。求最高可持续浮点吞吐率（GFLOP/s）及有效算术能耗占比。</summary>
<div class="details-body" markdown="1">

1. **核算单次浮点加法的总能耗**：
   每次有效计算为 $1\text{ FLOP}$，伴随 $12\text{ Bytes}$ 片外 LPDDR 搬运（算术强度仅 $I = 1/12 \approx 0.0833\text{ FLOP/B}$）：
   $$
   E_{\text{total}} = 20\text{ pJ} + 12\text{ B} \times 150\text{ pJ/B} = 20 + 1800 = \mathbf{1820\text{ pJ/FLOP}}
   $$
2. **1.0 W 功耗墙下的最高浮点吞吐率**：
   $$
   \text{Throughput}_{\max} = \frac{1.0\text{ J/s}}{1820 \times 10^{-12}\text{ J/FLOP}} \approx 0.549 \times 10^9\text{ FLOP/s} \approx \mathbf{0.55\text{ GFLOP/s}}
   $$
3. **有效计算能耗占比**：
   $$
   \eta_{\text{compute}} = \frac{20\text{ pJ}}{1820\text{ pJ}} \approx \mathbf{1.10\%}
   $$

**工程启示**：在低算术强度逐元素算子上，高达 **$98.9\%$ 的电池能量全部烧在了芯片与主存之间搬运数据上**！无论给 GPU 塞入多少万个 FP32 乘法器，1 W 功耗墙下都只能跑出可怜的 0.55 GFLOP/s。这就是现代深度学习编译器（PyTorch `torch.compile`、Triton）与 FlashAttention 必须执行**算子融合**（把多次逐元素操作合并到片上寄存器/SRAM 内一趟完成）的根本物理原因。

</div>
</details>

---

### 延伸阅读与下一站衔接

- **体系结构与硬件演进**：下一讲 [Lecture 02：现代多核处理器——超标量、SIMD 与硬件多线程](../lec02-multicore1/) 将把本讲的抽象“非常简单的处理器”逐步演进为真实的多核 + SIMD + 硬件多线程（SMT）微架构，定量推导隐藏访存延迟所需的硬件上下文数量。
- **编程模型与实战落地**：掌握硬件边界后，可经由 [Lecture 03：并行编程抽象与 ISPC](../lec03-multicore2/) 进入 [Assignment 1 源码精解](../lab-asst1/)，亲手在四核 AVX2 处理器上复现并突破 32×–40× 加速比，并结合 [书面作业 1（WA1）](../written1/) 强化 DAG 关键路径与峰值算力推导。
- **局部性与专用化纵深**：本讲播下的“局部性”与“硬件专用化”两颗种子，将在 [Lecture 06：访存局部性、通信界与伪共享](../lec06-perfopt2/) 与 [Lecture 10：硬件专用化与 AI 芯片](../lec10-accelerators/) 中全面展开。
