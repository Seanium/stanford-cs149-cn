如果说 [Lecture 01](../lec01-efficiency/) 至 [Lecture 03](../lec03-multicore2/) 建立了一套现代并行处理器的物理世界观，那么 **Stanford CS149 书面作业 1（Written Assignment 1，简称 WA1）** 就是检验你能否把这套世界观真正落到“时钟周期”上的第一场压力测试。全卷包含 **5 道正式计分题**与 **12 道课后强化练习题**，反复锤炼并行系统工程师最核心的能力：**不跑 Benchmark，仅凭硬件参数与代码结构，在草稿纸上把真实性能瓶颈精确算出来。**

本精学导读基于 WA1 官方原版 48 页全集重构（原版逐页对照翻译与完整题干见 **[讲义精译版](../../written1/)**），按“核心脉络与直觉建立 → 五大维度机理、推导与全 17 题精解 → 交互实验与综合自测”三层推进，建议先结合原理自主推导，再展开每题折叠解析核对细节。

---

## 一、核心脉络与直觉建立：WA1 的五大性能建模维度

### 1.1 第一性原理：把“代码”翻译成“硅片上的时钟周期”

并行编程中最昂贵的错误，往往不是写出语法 Bug，而是**在错误的性能瓶颈上盲目堆硬件或改代码**：给严重带宽受限的算子加 4 宽 SIMD、给工作集恰好装入缓存的循环盲目加线程导致 LRU 颠簸、或在存在循环携带数据依赖的累加器上浪费 4 路超标量发射槽位。

WA1 全部 17 道题看似形态各异（试卷批改流水线、NBA2K 虚拟 GPU、Lagunita 处理器架构设计、ISPC 图像分化与树搜索），本质上都在围绕**五条底层硬件铁律**做正交推演：

1. **算力上限律（Peak Throughput）**：理论峰值仅由芯片的物理执行单元决定，与硬件线程上下文数量无关。
2. **依赖关键路径律（ILP & Critical Path）**：单线程指令流的最短时间受制于真数据依赖（RAW）最长路径与功能单元约束，宽发射无法凭空创造不存在的 ILP。
3. **木桶流水律（Pipeline Bottleneck）**：稳态吞吐量由最慢阶段决定；只要入口速率不高于后续各级处理能力，下游零排队积压。
4. **延迟隐藏与缓存临界律（Latency Hiding vs. Cache Capacity）**：硬件多线程通过切换上下文隐藏长访存停顿，但同时会放大并发工作集；一旦并发工作集越过缓存容量红线，LRU 颠簸会令多线程不升反降。
5. **SIMD 相干律（Execution Coherence & Memory Layout）**：向量硬件要求同 Gang 内各通道同指令、同分支、连续访存；分支分化与跨步 Gather/Scatter 会以 $1/W_{\text{SIMD}}$ 的量级吞噬向量吞吐。

<div class="intuition-box" markdown="1">
<div class="box-label">WA1 全局心智模型 · 四问定位法</div>

面对任意一段并行代码与一台目标机器，严格按以下四步自顶向下盘点，绝不会被题目表象迷惑：
1. **先算理论天花板**：核数 × 主频 × SIMD 宽度 × 同周期并发发射数 = 峰值算力（记住：绝不乘硬件线程数）。
2. **再查数据住在哪里**：计算活跃工作集字节数并与缓存容量对比，判断稳态下是 **100% 命中**还是 **LRU 100% 颠簸缺失**；再结合算术强度（AI）核对是否撞上内存带宽墙。
3. **三看停顿谁来填补**：若有真数据依赖链看 ILP；若有长访存延迟，用 $T_{\text{needed}} = 1 + \lceil L / T_{\text{comp}} \rceil$ 检查硬件线程数够不够填满空档。
4. **四算通道是否齐步**：在 ISPC / SIMD 代码中，检查同 Gang 通道是否走同一分支、访问连续地址，按有效标量运算除以总通道-周期数核算真实利用率。

</div>

### 1.2 全卷 17 题知识作战图

下面这张作战图将 WA1 的全部 **5 道正式计分题（P1–P5）** 与 **12 道课后练习题（PP1–PP12）** 精确映射到五大核心维度，便于你按专题串联复习或逐题查漏补缺：

```text
                       Stanford CS149 Written Assignment 1 (17 题全景)
                                            │
    ┌───────────────────┬───────────────────┼───────────────────┬───────────────────┐
    ▼                   ▼                   ▼                   ▼                   ▼
[维度 1: 峰值与墙]  [维度 2: DAG 与 ILP] [维度 3: 流水线]   [维度 4: 多线程与缓存] [维度 5: ISPC 与 SIMD]
• P1(A-D) 峰值拆解  • P2(A-C) 3路全MUL  • P3(A-B) 助教批改  • P4(A-B) 16MB 拐点  • P5(A-B) 13行斜带分化
• PP2A    峰值复核  • PP2C 异构2路调度  • 稳态吞吐与零排队  • PP2B/2D SIMD vs MT • PP1(A-B) 编译器翻译
• PP5A-B  Roofline  • PP3(A-E) NBA2K    • 延迟叠加下界      • PP4(A-E) 384KB颠簸 • PP7(A-D) 转置消分化
• PP11    Lagunita  • PP6(A-D) ILP+MT                       • PP5C/PP8 缓存边界  • PP10     三款CPU选型
  Amdahl与带宽墙    • PP9(A-D) 标量+向量                                          • PP12     SPMD树搜索
```

| 知识维度 | 对应正式题 | 对应练习题 | 高频核心公式与判定准则 | 衔接课程与实验 |
| :--- | :--- | :--- | :--- | :--- |
| **峰值算力、Roofline 与 Amdahl** | Problem 1 | PP 2A、PP 5A–B、PP 11 | $\text{Peak} = C \cdot f \cdot W \cdot N_{\text{issue}}$；$S(P) = \frac{1}{s + (1-s)/P}$ | [Lec 01](../lec01-efficiency/)、[Lec 02](../lec02-multicore1/) |
| **DAG 依赖图、ILP 与超标量** | Problem 2 | PP 2C、PP 3、PP 6、PP 9 | 关键路径下界；消除循环携带 RAW 依赖以喂满发射宽度 | [Lec 02](../lec02-multicore1/) |
| **流水线吞吐与延迟** | Problem 3 | — | $\Theta = \min_i (k_i / t_i)$；入口最慢则下游零排队 | [Lec 02](../lec02-multicore1/)、[WA3](../written3/) |
| **硬件多线程与 LRU 缓存临界** | Problem 4 | PP 2B/D、PP 4、PP 5C、PP 8 | $T_{\text{needed}} = 1 + \lceil L / T_{\text{comp}} \rceil$；$W \le C_{\text{cache}} < 2W$ 颠簸崖 | [Lec 02](../lec02-multicore1/)、[Lec 06](../lec06-perfopt2/) |
| **ISPC 编译、分化与布局重排** | Problem 5 | PP 1、PP 7、PP 10、PP 12 | $U_{\text{SIMD}} = \frac{\sum W_{\text{useful}}}{W_{\text{SIMD}} \cdot T}$；分块改交错；转置与重汇合屏障 | [Lec 03](../lec03-multicore2/)、[Asst 1](../lab-asst1/) |

---

## 二、关键机制、数学推导与代码剖析

### 2.1 维度一：多核峰值算力模型、Roofline 拐点与 Amdahl 串行天花板

#### 核心数学模型

一颗现代多核处理器的理论峰值浮点吞吐量完全由**每时钟周期可完成的物理执行槽位总量**决定：

$$\text{Peak FLOPS} = N_{\text{cores}} \times f_{\text{clk}} \times \left(\sum_{u \in \text{units/core}} W_u \cdot \text{ops/clk}_u\right)$$

当程序在片外内存带宽为 $B$（单位：GB/s）的系统上运行时，记程序的 **算术强度**（Arithmetic Intensity）为每字节主存流量对应的浮点运算数 $I = \frac{\text{FLOPs}}{\text{Bytes}}$，则 Roofline 性能上界为：

$$\text{Perf}_{\text{attainable}} \le \min\Big(\text{Peak FLOPS},\; B \times I\Big)$$

而当程序存在不可并行的串行比例 $s$（并行比例 $p = 1 - s$）时，在 $X$ 个计算受限核心上的 Amdahl 加速比受限于：

$$S(X) = \frac{1}{s + \frac{1 - s}{X}} < \frac{1}{s}$$

<div class="callout" markdown="1">
<strong>维度一高频考场陷阱（Pitfalls）</strong>
<ul>
<li><strong>陷阱 1：把硬件线程数乘进峰值算力</strong>。硬件多线程（SMT / IMT）只复制寄存器上下文，<strong>不增加 ALU 数量</strong>；它的使命是通过隐藏停顿让实际吞吐逼近峰值，绝不会抬高理论峰值。</li>
<li><strong>陷阱 2：漏算写回流量导致算术强度高估一倍</strong>。如 <code>A[j] = A[j] / total</code> 在数组远超缓存时，每元素需<strong>读 4 字节 + 写 4 字节 = 8 字节</strong>，算术强度为 $1/8 = 0.125\text{ FLOP/B}$ 而非 $0.25\text{ FLOP/B}$。</li>
<li><strong>陷阱 3：忽略核心数扩展后的“瓶颈相变”</strong>。Lagunita 处理器在 9 核时完全计算受限（带宽需求 72 GB/s &lt; 100 GB/s），扩展到 32 核后却猛烈撞上 100 GB/s 带宽墙（最高仅支撑 12.5 GFLOPS），此时继续加 SIMD 毫无意义。</li>
</ul>
</div>

<details class="problem-details">
<summary>Problem 1（A–D）精解：多核、8 宽 SIMD、4 路多线程与异构超标量的峰值拆解</summary>
<div class="details-body" markdown="1">

**核心题意**：3 核心 1 GHz 处理器，依次叠加单标量、8 宽 SIMD、每核 4 硬件上下文、以及“每周期同线程并发 1 标量 + 1 条 8 宽 SIMD”的超标量能力，求各阶段峰值浮点吞吐量。

- **A（3 核标量基准）**：每核每周期 1 次单精度浮点运算：
  $$\text{Peak}_A = 3\text{ cores} \times 1\text{ GHz} \times 1\text{ FLOP/clk} = \mathbf{3\text{ GFLOPS}} \quad (3 \times 10^9\text{ FLOP/s})$$
- **B（升级为 8 宽 SIMD）**：每核每周期完成 1 条 8 宽向量指令，等价 8 次标量浮点运算：
  $$\text{Peak}_B = 3 \times 1\text{ GHz} \times 8 = \mathbf{24\text{ GFLOPS}}$$
- **C（每核增加 4 个硬件线程上下文）**：**仍为 $\mathbf{24\text{ GFLOPS}}$**。核心内部仍只有 1 套 8 宽 SIMD 执行单元，每周期至多发射 1 条 8 宽指令；4 个上下文用于掩盖访存或分支停顿，不能叠加出 $4 \times 24 = 96\text{ GFLOPS}$。
- **D（叠加异构双发射超标量）**：同周期内可从同一线程并发执行 1 条标量浮点与 1 条 8 宽 SIMD，单核每周期峰值升至 $1 + 8 = 9\text{ FLOP/clk}$：
  $$\text{Peak}_D = 3 \times 1\text{ GHz} \times (1 + 8) = \mathbf{27\text{ GFLOPS}}$$

</div>
</details>

<details class="problem-details">
<summary>Practice Problem 2A &amp; Practice Problem 5（A–B）精解：峰值复核与 Roofline 瓶颈判定</summary>
<div class="details-body" markdown="1">

**Practice Problem 2A**：2 核、3 GHz、每核每周期 1 条 8 宽 SIMD、支持 4 路硬件多线程。
- 忽略 4 路多线程干扰项：
  $$\text{Peak} = 2\text{ cores} \times 3\text{ GHz} \times 8 = \mathbf{48\text{ GFLOPS}}$$

**Practice Problem 5A**：4 核、2 GHz、每核每周期 1 条 8 宽 SIMD、每核 4 硬件上下文。
- 峰值算术吞吐量：
  $$\text{Peak} = 4\text{ cores} \times 2\text{ GHz} \times 8 = \mathbf{64\text{ GFLOPS}}$$

**Practice Problem 5B**：若程序算术强度 $I = 4\text{ FLOP/B}$，系统主存带宽 $B = 64\text{ GB/s}$（按 $10^9\text{ B/s}$ 计），判定计算受限还是带宽受限。
- **方法一（算力天花板对比）**：内存带宽允许的最大算力为 $64\text{ GB/s} \times 4\text{ FLOP/B} = 256\text{ GFLOPS} > 64\text{ GFLOPS}$。
- **方法二（机器平衡点对比）**：处理器 Roofline 拐点为 $I_{\text{ridge}} = \frac{64\text{ GFLOPS}}{64\text{ GB/s}} = 1\text{ FLOP/B}$，因程序 $I = 4 > 1$，程序严格处于 **计算受限（Compute-bound）** 区域。

</div>
</details>

<details class="problem-details">
<summary>Practice Problem 11（A–C）精解：Lagunita 处理器——Amdahl 9 核下界、代码重构与 32 核带宽墙</summary>
<div class="details-body" markdown="1">

**背景参数**：单核 1 GHz、1 FLOP/clk、1 MB LRU 缓存、全芯片共享 100 GB/s 总线、完美预取隐藏延迟。数组 `A[N]` 含 $N = 10^8$ 个 `float`，占用 **$400\text{ MB} \gg 1\text{ MB}$ 缓存**。代码包含 1 趟串行求和 `total += A[i]`（$1N$ 次浮点运算）和 9 趟并行的 `A[j] = A[j] / total`（共 $9N$ 次浮点运算）。

**A. 不改代码能否达成 $5\times$ 加速？需要几核？**
1. **核验单核基准**：单核在串行段需读 4 B/FLOP（$4\text{ GB/s}$），在除法段需读 4 B + 写 4 B = 8 B/FLOP（$8\text{ GB/s}$），均远小于 100 GB/s，故单核严格计算受限，总耗时 $T_1 = 10N\text{ cycles} = 1.0\text{ s}$。
2. **Amdahl 方程求解**：串行比例 $s = \frac{1N}{10N} = 0.1$，并行比例 $1 - s = 0.9$。设核心数为 $X$：
   $$\frac{1}{0.1 + 0.9 / X} \ge 5 \implies 0.1 + \frac{0.9}{X} \le 0.2 \implies X \ge \mathbf{9\text{ 个核心}}$$
3. **关键校验（绝不能漏掉带宽核验！）**：9 核同时执行除法循环时，每周期 9 次浮点运算产生 $9 \times 8\text{ B} = 72\text{ B/clk}$ 流量，对应总带宽需求 **$72\text{ GB/s} < 100\text{ GB/s}$**，带宽未饱和。
4. **结论**：**能（Yes），最少需要 9 个核心**。

**B. 允许改代码时的重构与新加速比**
- **重构方案**：将第 1 个串行求和循环改写为**并行规约（Parallel Reduction）**——每个线程在各自数据块上计算局部和 `local_sum`，循环结束后仅将 9 个局部和汇总到 `total`，彻底消除 10% 串行瓶颈。
- **带宽复验**：9 核求和阶段仅需 $9 \times 4 = 36\text{ GB/s} < 100\text{ GB/s}$，9 核除法阶段需 $72\text{ GB/s} < 100\text{ GB/s}$，全程仍为计算受限。
- **新加速比**：9 核全程满载，加速比从 $5\times$ 跃升至接近 **$\mathbf{9\times}$**。

**C. 升级至 32 核芯片时，三选一硬件投资推荐**
- 先重新核算 32 核的系统瓶颈：32 核理论算力为 $32\text{ GFLOPS}$，但占总工作量 90% 的除法阶段算术强度仅 $I = \frac{1}{8}\text{ FLOP/B}$，在 100 GB/s 总线下最高仅能维持：
  $$\text{Perf}_{\text{div}} = 100\text{ GB/s} \times 0.125\text{ FLOP/B} = \mathbf{12.5\text{ GFLOPS}} \ll 32\text{ GFLOPS}$$
  即便求和阶段（$I = 0.25\text{ FLOP/B}$）也仅能达到 $25\text{ GFLOPS} < 32\text{ GFLOPS}$！整段程序在 32 核上 **彻底进入带宽受限**（Memory-Bandwidth Bound）状态。
- 逐项评估三个等成本选项：
  - **缓存翻倍至 2 MB**：相对 400 MB 数组仍是杯水车薪，每趟扫描依然 100% 缺失，收益为 **0%**；
  - **加 4 宽 SIMD**：把原本就闲置的算力从 32 GFLOPS 推高到 128 GFLOPS，总线依旧卡死在 100 GB/s，收益为 **0%**；
  - **内存带宽提升 50%（至 150 GB/s）**：直接将求和阶段与除法阶段的吞吐上限同步拉高 50%（分别至 32 GFLOPS 与 18.75 GFLOPS），带来接近 **50% 的端到端性能提升**！
- **结论**：毫不犹豫推荐 **将内存带宽提升 50%**。

</div>
</details>

---

### 2.2 维度二：指令依赖图（DAG）、ILP 极限与受限超标量调度

#### 真数据依赖与发射宽度之间的鸿沟

在静态指令序列中，只有 **真数据依赖**（Read-After-Write，RAW）构成不可逾越的因果边；现代乱序超标量处理器通过 **寄存器重命名**（Register Renaming）自动消除反依赖（WAR）与输出依赖（WAW）。因此，程序本身的 **指令级并行度**（ILP）完全由 RAW 依赖图（DAG）决定，与目标机器的发射宽度无关。

决定最短执行时钟周期数的有两个硬下界，实际调度必须同时满足两者：
1. **关键路径下界（Span / Critical Path）**：DAG 中任意路径上各指令延迟之和的最大值；
2. **功能单元资源下界（Work / Resource Bound）**：某类专用执行单元（如向量单元或乘法器）所需总发射周期数，再加上该单元首个指令之前的前置延迟与最后指令之后的后置延迟。

#### 代码级 ILP 剖析：为何单累加器让 4 路超标量闲置 75%

观察 Practice Problem 3C 与 3D 的两段 ISPC 内层循环，它们做完全相同的加法，却在 4 路超标量 32 宽 SIMD 处理器（NBA2K）上差出 **4 倍吞吐**：

```cpp
// [低 ILP 写法 · PP 3C] 循环携带 RAW 依赖：第 j+1 次迭代死等第 j 次写回 accum
for (int j = 0; j < 4096; j++) {
    accum += val;          // ILP = 1 → 4 路超标量每周期仅发射 1 条，利用率 25%
}

// [高 ILP 写法 · PP 3D] 4 路独立累加器展开：打破依赖链，单周期喂满 4 路发射槽
for (int j = 0; j < 4096; j++) {
    accum[0] += val[0];    // 4 条 32 宽向量加法互不依赖
    accum[1] += val[1];    // ILP = 4 → 4 路超标量同周期全速发射，利用率 ~100%
    accum[2] += val[2];
    accum[3] += val[3];
}
```

<div class="callout" markdown="1">
<strong>维度二高频考场陷阱（Pitfalls）</strong>
<ul>
<li><strong>陷阱 1：贪心把“短延迟指令”塞进第 1 周期，拖垮整条长延迟关键路径</strong>。在 Problem 2B 中，同周期并发必须全为 <code>MUL</code>；如果在 Clock 1 先跑了 1 周期的 <code>ADD(1)</code>，就会把 2 周期延迟的 <code>MUL(2)</code> 挤到 Clock 2，直接让 5 级 <code>MUL</code> 关键路径整体延后 1 周期（10 → 11 周期）。正确策略是 <strong>Clock 1 优先发射 3 条关键 MUL，把 ADD 塞进 Clock 2 的空档中</strong>！</li>
<li><strong>陷阱 2：混淆“最后一条指令发射周期”与“指令流完成总周期”</strong>。若最后一条 2 周期延迟的 <code>MUL</code> 在 Clock 9 开始执行，它需要占用 Clock 9 与 Clock 10 两拍，因此完成所需最少周期为 <strong>10 周期</strong>而非 9 周期。</li>
</ul>
</div>

<details class="problem-details">
<summary>Problem 2（A–C）精解：9 指令 RAW DAG、3 路全 MUL 受限超标量调度与 ILP 分析</summary>
<div class="details-body" markdown="1">

**A. 9 条指令的真数据依赖（RAW）图**

逐条追踪每个源操作数最近一次被写入的指令编号（硬件通过寄存器重命名消除 WAR/WAW 伪依赖，仅保留 RAW 真依赖边）：
- `1: ADD R2 <- R0, R1`（无前驱）
- `2: MUL R3 <- R0, R1`（无前驱）
- `3: MUL R3 <- R2(1), R3(2)` $\implies 1 \to 3,\; 2 \to 3$
- `4: SUB R4 <- R0, R1`（无前驱）
- `5: MUL R2 <- R2(1), R3(3)` $\implies 1 \to 5,\; 3 \to 5$
- `6: MUL R3 <- R3(3), R4(4)` $\implies 3 \to 6,\; 4 \to 6$
- `7: MUL R2 <- R2(5), R3(6)` $\implies 5 \to 7,\; 6 \to 7$
- `8: MUL R4 <- R4(4), R1` $\implies 4 \to 8$
- `9: MUL R0 <- R2(7), R4(8)` $\implies 7 \to 9,\; 8 \to 9$

```text
  [1] ──┬──────────────> [5] ──┐
        ├──> [3] ──┬───>       ├──> [7] ──┐
  [2] ──┘          └───> [6] ──┘          ├──> [9]
  [4] ─────────────┬───>                  │
                   └──────────────> [8] ──┘
```

（注：边 $1 \to 5$ 是指令 `5` 读取指令 `1` 所写 `R2` 的直接真依赖边，虽存在传递路径 $1 \to 3 \to 5$，明确标出更为严谨。）

**B. 3 路受限超标量最优调度（最短 10 周期完成）**

题干 DAG 边集为：$1\text{(ADD)}\to 3$，$2\to 3$，$3\to 6$，$4\to 6$，$4\to 7$，$5\to 9$，$6\to 9$，$6\to 8$，$7\to 8$，$8\to 10$，$9\to 10$（节点 2–10 均为 `MUL`）。
- **关键路径下界**：路径 `2(MUL) -> 3(MUL) -> 6(MUL) -> 9(MUL) -> 10(MUL)`（及经 `8` 的对称路径）包含 **5 条串联 `MUL`**。由于每条 `MUL` 延迟为 2 周期（在周期 $c$ 发射则后继最早在 $c + 2$ 发射），5 条串联 `MUL` 的发射拍最早只能落在 **Clock 1、3、5、7、9**，指令 `10` 在 Clock 9 发射并于 **Clock 10 末完成**，因此绝对下界为 **10 周期**。
- **反直觉关键调度**：在 Clock 1 同时发射 `2, 4, 5`（3 条独立 `MUL`），将唯一的 `ADD` 指令 `1` 延迟到 **Clock 2** 单独发射。由于 `ADD` 延迟仅 1 周期，`1` 在 Clock 2 末恰好与 Clock 1 发射的 `2`（2 周期延迟）**同时就绪**，使指令 `3` 与 `7` 能在 Clock 3 零延迟发射！

| Clock 1 | Clock 2 | Clock 3 | Clock 4 | Clock 5 | Clock 6 | Clock 7 | Clock 8 | Clock 9 | Clock 10 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2, 4, 5` | `1` | `3, 7` | 空闲（等 MUL） | `6` | 空闲（等 MUL） | `8, 9` | 空闲（等 MUL） | `10` | `10` 第 2 拍完成 |

- **结论**：最少需要 **10 个时钟周期**（最后一条指令 `10` 在 Clock 9 开始，在 Clock 10 结束时完成）。

**C. 仅运行该 DAG 时，是否应升级为 5 路超标量？**
- **不建议（No）**。该指令流自身的 **指令级并行度（ILP）极其有限**：整个 DAG 在任一时刻最多只有 4 条相互独立的指令（起始层 `{1, 2, 4, 5}`），且受“同周期并发须全为 `MUL`”约束，单周期最多仅能发射 3 条；进入中后段后每周期可用 ILP 更跌至 1–2 条。执行时间被 10 周期的 `MUL` 串联关键路径死锁，盲目加宽至 5 路超标量不会带来任何加速，只会徒增译码与调度硬件的面积和功耗。

</div>
</details>

<details class="problem-details">
<summary>Practice Problem 2C &amp; Practice Problem 6（A–D）精解：异构 2 路超标量与 25 周期延迟多线程</summary>
<div class="details-body" markdown="1">

**Practice Problem 2C（1 ADD + 1 MUL 异构 2 路超标量）**
- RAW 依赖边：$1\to \{2,3,5\}$；$2\to \{4,5\}$；$3\to 4$；$4\to \{6,7\}$；$5\to \{6,7,8\}$；$6\to 8$；$\{7,8\}\to 9$。
- 关键洞察：`2` 与 `3` 均为 `ADD` 不能并行，必须串行；但 `4(MUL)` 与 `5(ADD)` 类型互补且独立，可在 Clock 4 双发射！同理 `7(ADD)` 与 `8(MUL)` 在 Clock 6 双发射！
- 最优调度（共 **7 个时钟周期**）：
  - Clock 1：`1 (ADD)`
  - Clock 2：`2 (ADD)`
  - Clock 3：`3 (ADD)`
  - Clock 4：`4 (MUL)` + `5 (ADD)`（双发射）
  - Clock 5：`6 (ADD)`
  - Clock 6：`7 (ADD)` + `8 (MUL)`（双发射）
  - Clock 7：`9 (MUL)`

**Practice Problem 6（A–D）**
- **A（依赖图）**：$1\text{(LD)} \to \{2,3,4\}\text{(ADD)}$；$2\to 5\text{(MUL)}$，$3\to 6\text{(MUL)}$，$4\to 7\text{(MUL)}$；$\{5,6\}\to 8\text{(ADD)}$；$\{8,7\}\to 9\text{(ADD)}$；$9\to 10\text{(ST)}$。
- **B（程序最大 ILP）**：指令 `{2, 3, 4}` 与 `{5, 6, 7}` 各自构成 3 条完全独立的并行分支，因此程序本身的最大 ILP 为 **3**。
- **C（1 非乘 ALU + 1 乘法 ALU 的 2 路超标量最短周期）**：
  - 关键技巧：不要等 `{2,3,4}` 全做完再做 `{5,6,7}`！Clock 2 完成 `2(ADD)` 后，Clock 3 立刻将 `5(MUL)` 与 `3(ADD)` 拼单双发射，实现跨层级流水重叠：
    - Clock 1：`1 (LD)`
    - Clock 2：`2 (ADD)`
    - Clock 3：`3 (ADD)` + `5 (MUL)`
    - Clock 4：`4 (ADD)` + `6 (MUL)`
    - Clock 5：`8 (ADD)` + `7 (MUL)`（`5, 6` 已就绪，`8` 可立刻与 `7` 并发）
    - Clock 6：`9 (ADD)`
    - Clock 7：`10 (ST)`
  - 最少周期数：**7 个时钟周期**。
- **D（每周期 1 指令单发射核，LD 延迟 25 周期所需交错线程数）**：
  - 单线程每轮共执行 **10 条指令**：在 Clock $c$ 占用核心发射 `LD`，随后必须空等 **24 个周期**（从 $c+1$ 到 $c+24$），最早于 $c+25$ 开始执行指令 2–10（共 9 周期）。
  - 要在某线程的 24 个等待空档内让核心 100% 满载，其余 $T - 1$ 个线程每轮各能贡献 **10 周期**的指令发射（1 条 `LD` + 9 条后续指令），需满足：
    $$(T - 1) \times 10 \ge 24 \implies T - 1 \ge 3 \implies T = \mathbf{4\text{ 个线程}}$$
  - 精确检验：$T = 4$ 时，4 个线程每轮总工作量为 40 周期，大于单线程跨度 $1 + 24 + 9 = 34$ 周期（每线程发射 `LD` 后，其余 3 个线程提供 $30 > 24$ 周期工作，核心永不空闲）；而 $T = 3$ 仅提供 $20 < 24$ 周期，核心每轮空转 4 周期。故最少需要 **4 个硬件线程**。

</div>
</details>

<details class="problem-details">
<summary>Practice Problem 3（A–E）精解：NBA2K 处理器——超标量 ILP 瓶颈与高算术强度延迟隐藏</summary>
<div class="details-body" markdown="1">

**硬件规格**：16 核 × 2 GHz × 64 硬件线程/核（IMT，每拍单线程发射）× 4 路超标量 × 32 宽显式 SIMD，初始设定 0 访存延迟、无限带宽。

- **A（峰值吞吐量）**：
  $$\text{Peak} = 16 \times 2\text{ GHz} \times 4\text{ instr/clk} \times 32\text{ lanes} = \mathbf{4096\text{ GFLOPS}} \quad (4.096 \times 10^{12}\text{ ops/s})$$
- **B（最大并发线程数）**：同时驻留执行上下文于片上的线程总数为：
  $$16\text{ cores} \times 64\text{ threads/core} = \mathbf{1024\text{ threads}}$$
- **C（单累加器 `accum += val` 获得的峰值占比）**：
  - 16 个 ISPC Task 填满 16 核，Gang = 32 填满 32 宽 SIMD，0 访存停顿。
  - **唯一但致命的瓶颈**：内层 `for (j=0; j<4096; j++) accum += val;` 存在严格的循环携带真依赖，单线程可用 ILP 仅为 **1**。因为核心要求同周期 4 条 SIMD 指令必须来自**同一线程**，每拍只能发射 1 条向量加法，其余 3 路超标量槽位全部空转。
  - 峰值占比 $= \frac{1}{4} = \mathbf{25\%}$。
- **D（4 路独立累加器 `accum[0..3]` 获得的峰值占比）**：
  - 将内层循环改写为 4 条互不依赖的向量累加链，单线程 ILP 提升至 **4**，恰好在每拍填满 4 条 32 宽 SIMD 发射宽度（外层汇总与存储占比低于 $10^{-3}$）。
  - 峰值占比 $\approx \mathbf{100\%}$。
- **E（降配为 1 路 32 宽 SIMD、2 硬件线程/核、256 周期访存延迟，跑 C 问代码能否逼近峰值？）**：
  - **能（Yes）！** 此时每核只需单发射（ILP = 1 已足够喂满），而每次触发 256 周期 `input[i]` 加载后，紧接着要执行 **4096 个周期**的连续算术加法（$T_{\text{comp}} = 4096 \gg L = 256$）。
  - 所需隐藏线程数为 $1 + \lceil 256 / 4096 \rceil = \mathbf{2\text{ 个硬件线程}}$！当线程 0 因访存停顿时，切换到线程 1 执行 4096 周期计算，256 周期延迟在几百分之一的时间内就被彻底覆盖，稳态利用率逼近 **100%**。

</div>
</details>

<details class="problem-details">
<summary>Practice Problem 9（A–D）精解：标量 + 向量双单元超标量调度与多线程满载证明</summary>
<div class="details-body" markdown="1">

**指令分类核点**（共 12 条）：
- **标量单元 [S]（5 条）**：`1(LD)`, `3(MUL)`, `4(ADD)`, `11(MUL)`, `12(ST)`
- **向量单元 [V]（7 条）**：`2(VSPLAT)`, `5(VSPLAT)`, `6(VMUL)`, `7(VADD)`, `8(VMUL)`, `9(VMUL)`, `10(VRED)`

**A. 真数据依赖图**
- `1(LD R1)` $\to$ `2(VSPLAT V0)`, `3(MUL R2)`
- `2(V0)` $\to$ `6(VMUL V2)`, `7(VADD V3)`
- `3(R2)` $\to$ `4(ADD R2)` $\to$ `5(VSPLAT V1)`, `11(MUL R1)`
- `5(V1)`, `7(V3)` $\to$ `8(VMUL V3)`
- `6(V2)`, `8(V3)` $\to$ `9(VMUL V3)` $\to$ `10(VRED R1)` $\to$ `11(MUL R1)` $\to$ `12(ST)`

**B. 1 标量 + 1 向量双单元单线程最短周期（严格 10 周期）**
- **下界证明**：`1(LD)` 必须严格早于全部 7 条向量指令（1 拍前置）；7 条向量指令只能由唯一的向量单元串行执行（至少 7 拍）；`11(MUL)` 与 `12(ST)` 依次依赖最后一条向量指令 `10(VRED)`（至少 2 拍后置）。因此任何合法调度都无法低于 $1 + 7 + 2 = \mathbf{10\text{ 周期}}$！
- **达到下界的最优调度**：
  - Clock 1：`1 (LD)` [S]
  - Clock 2：`3 (MUL)` [S] + `2 (VSPLAT)` [V]
  - Clock 3：`4 (ADD)` [S] + `6 (VMUL)` [V]
  - Clock 4：`7 (VADD)` [V]（此时 `5` 亦已就绪，但同为向量指令，只能与 `7` 错拍）
  - Clock 5：`5 (VSPLAT)` [V]
  - Clock 6：`8 (VMUL)` [V]
  - Clock 7：`9 (VMUL)` [V]
  - Clock 8：`10 (VRED)` [V]
  - Clock 9：`11 (MUL)` [S]
  - Clock 10：`12 (ST)` [S]
- **结论**：最少需要 **10 个时钟周期**。

**C. 循环执行、单线程、LD 延迟 20 周期时的向量单元利用率**
- `1(LD)` 在 Clock 1 占用标量单元发射，随后等待 **19 个空档周期**（Clocks 2–20），依赖它的 `2` 与 `3` 最早在 Clock 21 启动，整个迭代延续至 Clock 29 结束（总长 $10 + 19 = \mathbf{29\text{ 周期}}$）。
- 在这 29 周期内，向量单元仅在 Clocks 21–27 忙碌 **7 周期**（其余 22 周期中，19 周期在等 `LD`，1 周期在发射 `LD`，2 周期在执行收尾的 `11, 12`）。
- 向量单元利用率 $= \mathbf{\frac{7}{29} \approx 24.14\%}$。

**D. 支持跨线程 1 标量 + 1 向量并发时，能否让向量单元达到 100%？需要几线程？**
- **能（Yes），最少需要 5 个硬件线程**。
- **双条件严格验证**：
  1. **资源配比可行性**：每轮迭代需要 7 周期向量单元与 5 周期标量单元（$5 < 7$），因此当向量单元 100% 满载时，标量单元负载仅 $5/7 \approx 71.4\%$，标量单元绝不会拖后腿。
  2. **跨度覆盖下界**：单个线程从本轮 `LD` 到 `ST` 完成至少需要 **29 周期**，期间最多为向量单元贡献 7 周期工作。欲使向量单元在任意 29 周期窗口内零空闲，总线程数 $T$ 必须满足：
     $$7T \ge 29 \implies T \ge \left\lceil \frac{29}{7} \right\rceil = \mathbf{5\text{ 个线程}}$$
  3. **边界反证**：若只有 $T = 4$ 线程，每 29 周期至多提供 $4 \times 7 = 28$ 拍向量指令，向量利用率封顶 $28/29 \approx 96.6\%$；而 $T = 5$ 线程每 35 周期轮转一圈（单线程两次向量窗口间隔 28 拍 $\ge 22$ 拍非向量开销），可以无缝将向量单元打满至 **100%**。（注：若假设硬件或编译器允许跨迭代乱序提前发射下轮 `LD` 重叠 `11, 12`，则最小回环跨度缩至 27 周期，对应 $\lceil 27/7 \rceil = 4$ 线程；按标准循环顺序迭代执行则为 **5 线程**。）

</div>
</details>

---

### 2.3 维度三：流水线稳态吞吐、木桶瓶颈与排队延迟

把多级硬件指令流水线抽象为工厂装配线或助教批改试卷流水线，其稳态性能由两条简洁但极具威力的定律支配：

1. **稳态吞吐量（Steady-State Throughput）**：若第 $i$ 级拥有 $k_i$ 个并行工作单元、单个任务服务时间为 $t_i$，则该级最大吞吐能力为 $\Theta_i = k_i / t_i$，全流水线稳态吞吐为木桶短板：
   $$\Theta_{\text{pipeline}} = \min_{1 \le i \le S} \frac{k_i}{t_i}$$
2. **单任务端到端延迟（End-to-End Latency）**：
   $$L_{\text{total}} = \sum_{i=1}^{S} \big(t_i + t_{\text{wait}, i}\big)$$
   **关键边界判定**：如果**第 1 级（入口级）恰好是整条流水线的全局瓶颈**（即 $\Theta_1 \le \Theta_i,\; \forall i \ge 2$），则下游各级收到的任务速率严格不超过自身处理速率，**稳态下所有下游缓冲区零排队等待（$t_{\text{wait}, i} = 0$）**，延迟直接退化为纯服务时间之和 $\sum t_i$！反之，如果瓶颈位于中游（如第 4 级最慢），则上游送来的任务会在第 4 级门口无限堆积，端到端延迟随时间发散。

<details class="problem-details">
<summary>Problem 3（A–B）精解：10 名 CS149 助教 7 级批改流水线的稳态吞吐与单份延迟</summary>
<div class="details-body" markdown="1">

先逐级核算各阶段的并发能力（单位：份试卷/分钟）：
- **Stage 1（Q1）**：2 名助教并行，每人 3 分钟/份 $\implies \Theta_1 = \frac{2}{3}\text{ 份/分钟}$；
- **Stage 2（Q2）**：3 名助教并行，每人 1 分钟/份 $\implies \Theta_2 = \frac{3}{1} = 3\text{ 份/分钟}$；
- **Stage 3–7（Q3–Q7）**：各 1 名助教，每人 1 分钟/份 $\implies \Theta_3 = \dots = \Theta_7 = 1\text{ 份/分钟}$。

- **A（稳态吞吐量）**：受限于最慢的第 1 级（Q1）：
  $$\Theta_{\text{steady}} = \min\!\left(\frac{2}{3},\; 3,\; 1,\; 1,\; 1,\; 1,\; 1\right) = \mathbf{\frac{2}{3}\text{ 份/分钟}}$$
- **B（单份试卷延迟）**：由于入口级输出速率 $\Theta_1 = \frac{2}{3}\text{ 份/分钟}$ 严格低于下游每一级的服务能力（$\ge 1\text{ 份/分钟}$），任何试卷离开 Q1 后到达 Q2–Q7 时，对应助教必定处于空闲状态并立即接手，**全程零排队等待**。因此总延迟恰好等于 7 道题批改时间之和：
  $$L = 3 + 1 + 1 + 1 + 1 + 1 + 1 = \mathbf{9\text{ 分钟}}$$
  （延伸思考：如果把 1 名 Q2 助教调去支援 Q1，让 Q1 变成 3 人、Q2 变成 2 人，则 $\Theta_1 = 1,\; \Theta_2 = 2,\; \Theta_{3..7} = 1$，整条流水线吞吐立刻暴涨 **50%** 至 $1\text{ 份/分钟}$，而单份延迟仍维持 9 分钟不变！）

</div>
</details>

---

### 2.4 维度四：硬件多线程延迟隐藏与 LRU 缓存容量颠簸临界点

#### 两大定量工具：延迟隐藏公式与 LRU 颠簸红线

假设单核每轮在执行 $T_{\text{comp}}$ 周期有效计算后触发一次耗时 $L$ 周期的访存缺失停顿（系统具备无限内存带宽），则在交错多线程（IMT）下：
- 使核心达到 100% 利用率所需的最小硬件线程数为：
  $$T_{\text{needed}} = \left\lceil \frac{T_{\text{comp}} + L}{T_{\text{comp}}} \right\rceil = 1 + \left\lceil \frac{L}{T_{\text{comp}}} \right\rceil$$
- 当实际硬件线程数 $K < T_{\text{needed}}$ 时，每 $T_{\text{comp}} + L$ 周期内核心仅工作 $K \cdot T_{\text{comp}}$ 周期，稳态核心利用率为：
  $$U(K) = \min\!\left(1,\; \frac{K \cdot T_{\text{comp}}}{T_{\text{comp}} + L}\right)$$

但上述公式成立的前提是**缓存行为不随线程数改变**！一旦引入共享 L1/L2 LRU 缓存（容量 $C_{\text{cache}}$，4 字节缓存行无空间局部性），且每个线程循环顺序扫描大小为 $W$ 的私有数组，系统就会出现戏剧性的**三段相变**：

| 工作集与缓存容量关系 | 稳态缓存命中率 | 性能瓶颈本质 | 增加第 2 个硬件线程的效果 |
| :--- | :--- | :--- | :--- |
| **Zone 1：$2W \le C_{\text{cache}}$**（如 PP 4D 的 1 MB 缓存） | 1 线程、2 线程均 **~100% 命中** | 单核计算受限（无长停顿） | **几乎无加速（~1×）**，单线程已近满载 |
| **Zone 2：$W \le C_{\text{cache}} < 2W$**（如 PP 4E 的 384 KB 缓存） | 1 线程 **~100% 命中**；2 线程 **0% 命中（颠簸）** | 共享缓存容量争用崖 | **灾难性倒退！** 1 线程反杀 2 线程约 **2.45×** |
| **Zone 3：$C_{\text{cache}} < W$**（如 P4A、PP 4A 的 32 KB 缓存） | 1 线程、2 线程均 **0% 命中** | 长访存延迟受限（核心大量空转） | **显著加速（~2×）**，多线程有效隐藏延迟 |

<div class="intuition-box" markdown="1">
<div class="box-label">直觉铁律 · 为何 LRU 顺序扫描会触发“零命中悬崖”</div>

当数组长度哪怕只比全相联 LRU 缓存多出 **1 条缓存行**（例如 32 KB 缓存扫 33 KB 数组），第 1 趟扫描末尾新载入的元素会刚好把最开头尚未再次访问的 `A[0]` 驱逐出去；于是第 2 趟回到 `A[0]` 时必然缺失，载入 `A[0]` 又立刻驱逐即将访问的 `A[1]`……如此多米诺骨牌式连锁驱逐，导致**第 2 趟至第 1000 趟的命中率直接从 100% 断崖跌落至 0%**！这就是 Practice Problem 4E（384 KB 缓存跑双 256 KB 线程）中“多开一个线程，吞吐反跌 60%”的物理根源。

</div>

<details class="problem-details">
<summary>Problem 4（A–B）精解：16 MB 缓存下双线程利用率时序追踪与工作集相变抉择</summary>
<div class="details-body" markdown="1">

**A. $N = 10^9$、`ITERS = 10` 时的稳态核心利用率**
1. **工作集判定**：数组 `in` 占 $10^9 \times 4\text{ B} = 4\text{ GB}$（每线程扫描 $2\text{ GB} \gg 16\text{ MB}$ 缓存），且缓存行为 4 字节（无空间局部性），因此**每次读 `in[j]` 必为缓存缺失**，触发 **50 周期**读延迟（写延迟为 0）。
2. **双线程稳态时序追踪**（每轮迭代 = 10 周期浮点计算 + 50 周期读等待 = 60 周期循环）：

```text
时钟周期:  0..9   10..19  20..............59  60..69  70..79  80.............119
线程 T0:  [算10][---- 读缺失等待 50 周期 ----][算10][---- 读缺失等待 50 周期 ----]
线程 T1:  [就绪][算10][---- 读缺失等待 50 周期 ----][算10][---- 读缺失等待 50 ----]
核心状态:  [ T0 ][ T1 ][     核心完全空闲 40 周期    ][ T0 ][ T1 ][   空闲 40   ]
```

3. **稳态利用率**：每 60 周期内核心有效工作 $10 + 10 = 20$ 周期：
   $$U = \frac{20}{60} = \frac{1}{3} \approx \mathbf{33.3\%}$$

**B. $N = 10^6$ 时：主频提升 25% vs 内存读延迟降至 20 周期**
- **关键尺寸核算**：$N = 10^6$ 个 `float` 仅占 $4\text{ MB}$，输入数组 `in`（4 MB）与输出数组 `out`（4 MB）总工作集为 **$8\text{ MB} < 16\text{ MB}$ 缓存容量**！
- **执行相变**：仅外层循环第 1 轮（`i = 0`，占全部 1000 轮的 0.1%）发生冷缺失；此后整个 `in` 与 `out` 常驻缓存，其余 **999 轮（99.9%）缓存命中率达 100%（0 延迟）**，程序彻底转为**计算受限**。
- **方案对比**：
  - 将内存读延迟从 50 降至 20 周期，只加速占比 0.1% 的冷启动阶段，端到端提速微乎其微（$< 0.5\%$）；
  - **将主频提升 25%** 直接加速占比 99.9% 的计算主体，带来接近 **25% 的整体性能跃升**。
- **结论**：选择 **将处理器主频提高 25%**。

</div>
</details>

<details class="problem-details">
<summary>Practice Problem 4（A–E）精解：任务队列在 32 KB / 1 MB / 384 KB 缓存下的完整相变图谱</summary>
<div class="details-body" markdown="1">

**核心参数**：单核 2 线程交错执行（仅在访存停顿时切换），L1 缓存 4 B 行 + LRU + 无预取，命中 1 周期、缺失 200 周期。每个 `TASK_A` 扫描 64K 个 `float` = **$256\text{ KB}$**，外层重复 1000 轮，每元素 1 次加载 + 50 条非访存指令。

- **A（32 KB 缓存，内层 50 指令：2 线程 vs 1 线程）**：
  - 单任务 256 KB 远超 32 KB 缓存，无论 1 线程还是 2 线程，全部 1000 轮均 **100% 缺失**（每轮等待 200 周期）。
  - 1 线程稳态利用率 $\approx \frac{50}{50 + 200} = 20\%$；2 线程交错后在每 250 周期内共执行 100 周期计算，利用率升至 $40\%$。
  - **结论**：**显著加快，约快 $2\times$**。
- **B（达到 100% 峰值吞吐所需硬件线程数）**：
  - 需满足 $T \times 50 \ge 50 + 200 = 250 \implies T = 1 + \frac{200}{50} = \mathbf{5\text{ 个硬件线程}}$。
- **C（内层改为 100,000 条指令：2 线程 vs 1 线程）**：
  - 单线程利用率已高达 $\frac{100000}{100000 + 200} \approx 99.8\%$，核心早已接近饱和，增加第 2 线程仅带来约 $1.002\times$ 微弱提升，**无实质加速**。
- **D（缓存扩至 1 MB，内层 50 指令：2 线程 vs 1 线程）**：
  - 双线程合并工作集 $2 \times 256\text{ KB} = 512\text{ KB} < 1\text{ MB}$！除第 1 轮（0.1%）冷启动外，后续 999 轮全部缓存命中（1 周期），单线程已几乎不停顿，因此双线程**无实质加速（约 $1\times$）**。
- **E（核心陷阱！缓存改为 384 KB，选 1 线程还是 2 线程？吞吐差几倍？）**：
  - **必须选择 1 个工作线程！**
  - **1 线程**：工作集 $256\text{ KB} < 384\text{ KB}$，后 999 轮 **100% 缓存命中**，平均每元素耗时 $50 + 1 = \mathbf{51\text{ 周期}}$。
  - **2 线程**：合并工作集 $512\text{ KB} > 384\text{ KB}$，双线程在共享 LRU 缓存中互相驱逐对方尚未复用的数据行，引发 **100% 缓存颠簸缺失**！每 250 周期两线程共完成 2 个元素（各自 50 拍计算 + 200 拍等待），平均每元素耗时 $250 / 2 = \mathbf{125\text{ 周期}}$。
  - **吞吐优势**：单线程池吞吐量是双线程池的 $\frac{125}{51} \approx \mathbf{2.45\times}$（若忽略 1 拍命中开销则为 $2.5\times$）。

</div>
</details>

<details class="problem-details">
<summary>Practice Problem 2B/2D、5C 与 8（A–C）精解：缓存驻留、LRU 缺失率与流式访存选型</summary>
<div class="details-body" markdown="1">

- **Practice Problem 2B（`float A[1024]` 外层重复 10000 轮，32 KB 缓存，32 路多线程 vs 4 宽 SIMD）**：
  - 数组 `A` 仅占 $1024 \times 4\text{ B} = \mathbf{4\text{ KB}} \ll 32\text{ KB}$ 缓存！第 1 轮冷启动后，其余 9999 轮（99.99%）**100% 命中**（1 周期延迟，几乎无 16 周期主存停顿）。
  - 因此 32 路硬件多线程几乎无停顿可隐藏（加速比 $\approx 1\times$）；而 **4 宽 SIMD** 可将内层累加改造为 4 路向量累加并末尾规约，带来接近 **$4\times$ 加速**。
  - **结论**：选择 **4 宽 SIMD**，比 32 路多线程快约 **$4\times$**。
- **Practice Problem 2D（2 线程核，1 Load + 10 算术，90 周期延迟）**：
  - 单线程周期长度为 $10 + 90 = 100$ 周期；2 个线程在每 100 周期内共完成 $2 \times 10 = 20$ 周期算术运算，稳态利用率为 $\frac{20}{100} = \mathbf{20\%}$。
- **Practice Problem 5C &amp; Practice Problem 8A（64K `float` 数组 = 256 KB，32 KB 全相联 LRU 缓存，4 B 缓存行）**：
  - 缓存仅能容纳 $32\text{ KB} / 4\text{ B} = 8192$ 个元素；当顺序遍历到 `A[8192]` 时即按 LRU 驱逐 `A[0]`，至本轮末尾缓存中仅残留最后 8192 个元素。因此下一轮重头访问 `A[0]` 起**每一次访问均已不在缓存中**，全程序缓存缺失率为 **100%（$1.0$）**。
- **Practice Problem 8B（数组缩至 `SIZE = 2048`）**：
  - 数组仅占 $2048 \times 4\text{ B} = \mathbf{8\text{ KB}} < 32\text{ KB}$！仅第 1 轮（`i = 0`）发生 2048 次冷缺失，后续 99 轮全部命中，总缺失率暴降至 **$\frac{1}{100} = 1\%$**。
- **Practice Problem 8C（单趟 100 万元素流式计算：32 KB 数据缓存 vs 硬件多线程）**：
  - **选择硬件多线程**。代码仅对 `myarray[i]` 做一次单趟遍历，**完全不存在时间局部性**，32 KB 缓存无法带来任何跨轮次复用命中（若缓存行极小亦无空间复用）；而硬件多线程配合并行拆分循环，可在某线程等待内存加载返回时切换到其他线程执行浮点乘加，切实隐藏长访存延迟。

</div>
</details>

---

### 2.5 维度五：ISPC 编译模型（SPMD on SIMD）、执行分化与数据布局重排

#### 从 ISPC 到向量内联函数：掩码执行与访存步长陷阱

ISPC 允许程序员按“单实例顺序思维（SPMD）”编写代码，再由编译器把 `programCount` 个逻辑实例编译为单条硬件 SIMD 指令：
- **`if / else` 翻译机制**：编译器维护当前活跃掩码 `activeMask`；进入 `if` 分支时用 `branchMask = andVec(activeMask, cond)` 屏蔽不满足条件的通道，随后用 `elseMask = andVec(activeMask, notVec(cond))` 执行 `else` 分支。只要同一 Gang 中**至少 1 条通道为真且至少 1 条通道为假**，两段分支必须**串行先后执行**，总周期为两分支之和！
- **分块（Blocked）vs 交错（Interleaved）访存鸿沟**：这是 Practice Problem 1 揭示的核心编译器原理——当每个实例执行 `start = programIndex * chunkSize` 时，同一时刻各 SIMD 通道的索引相隔 `chunkSize`，地址高度离散，编译器被迫生成极慢的 `gatherVec` / `scatterVec` 指令；改写为步长为 `programCount` 的交错循环（即 `idx = i + programIndex` 或 ISPC 原生 `foreach`）后，同周期内所有通道恰好命中连续内存块，一步升级为单条打包向量指令 `loadVec` / `storeVec`。

#### 量化指标：平均 SIMD 利用率与布局重排的带宽盈亏账

跨多组 Gang 或整张图像计算时，切忌“把各 Gang 利用率简单求算术平均”，必须回到**总有效标量工作除以总硬件通道-周期槽位**的第一性定义：

$$\text{Avg SIMD Utilization} = \frac{\displaystyle\sum_{\text{all pixels / items}} W_{\text{useful}}}{W_{\text{SIMD}} \times T_{\text{total clocks}}}$$

当数据在行方向剧烈分化、而在列方向高度相干时（如 Practice Problem 7B 的垂直条纹图像），工程师可以主动引入 **两次矩阵转置（`transpose → myfunction → transpose`）**，用确定性的内存搬运带宽去换取 100% SIMD 算力相干性——只要**消除分化节省的计算周期 > 两次转置消耗的内存传输周期**，这笔交易就是净赚！

#### 架构选型实证：宽 SIMD 单核 vs 窄 SIMD 多核 vs 高频标量核

理解 SIMD 分化的终极考题是 Practice Problem 10：面对完全相同的预算与同一份 ISPC 亮度增强代码，下面三款 CPU 在两类不同 Mask 图像下的排名会发生彻底反转：

![书面作业 1 Practice Problem 10 官方原图：三款候选 CPU 规格及 Mask Image 1 与 Mask Image 2 示意图](/assets/images/written_s40.png)

观察图中两类 Mask 的本质差异：
- **Mask Image 1（每 4 列出现 1 列白色重负载，iters=1000 vs 10）**：CPU (A) 的 32 宽 SIMD 把整行 8 白 24 黑全部绑死在 1 个 Gang 中，24 个黑像素被迫陪跑 1000 拍，利用率暴跌；而 CPU (B) 用 **12 核 × 2 宽窄 SIMD** 将 32 像素切成 16 个细粒度小 Gang，一半的 `(黑, 黑)` Gang 仅 10 拍即可提前收工，凭借 **MIMD 多核独立控制流 + 窄 SIMD 低分化惩罚** 反超峰值更高的 CPU (A)！
- **Mask Image 2（整行全白或整行全黑）**：行内零分化，三款处理器均实现 100% SIMD 满载，此时回归纯峰值算力比拼，CPU (A)（32 GFLOPS）重新夺冠压制 CPU (B)（24 GFLOPS）。

<details class="problem-details">
<summary>Problem 5（A–B）精解：13 行周期斜带图像的精确时钟周期与平均 SIMD 利用率</summary>
<div class="details-body" markdown="1">

每行宽 16 像素，`programCount = 4`，划分为 4 个固定 Gang：`[0..3], [4..7], [8..11], [12..15]`。
- 纯白 Gang（4 个 `1.0`）：仅跑 `foo()` $\implies$ **1 周期**；
- 纯黑 Gang（4 个 `0.0`）：仅跑 `bar()` $\implies$ **10 周期**；
- 混合分化 Gang（白黑混杂）：串行跑 `foo()` + `bar()` $\implies 1 + 10 = \mathbf{11\text{ 周期}}$。

**A. 整张 $N$ 行图像的总时钟周期**

统计一个完整 13 行周期（$r = 0, 1, \dots, 12$，每行 4 个连续黑像素占据列区间 $[r, r + 3]$）：
- **对齐行（共 4 行：$r \in \{0, 4, 8, 12\}$）**：4 个黑像素严丝合缝落入 1 个纯黑 Gang，其余 3 个 Gang 全白：
  $$T_{\text{aligned}} = 10 + 1 + 1 + 1 = \mathbf{13\text{ clocks/row}}$$
- **跨界分化行（共 9 行：$r \in \{1,2,3,\; 5,6,7,\; 9,10,11\}$）**：4 个黑像素横跨相邻 2 个 Gang（产生 2 个混合分化 Gang），其余 2 个 Gang 全白：
  $$T_{\text{diverged}} = 11 + 11 + 1 + 1 = \mathbf{24\text{ clocks/row}}$$
- **每 13 行总周期**：$T_{13} = 4 \times 13 + 9 \times 24 = 52 + 216 = \mathbf{268\text{ clocks}}$。
- **整张 $N$ 行图像总周期**（$N$ 为 13 的倍数，注意单核 8 硬件线程与本题零访存开销前提无关）：
  $$T_{\text{total}}(N) = \mathbf{\frac{268}{13} N \text{ clocks}}$$

**B. 总体平均 SIMD 利用率**
- 每一行恒有 4 个黑像素（各需 10 次标量运算）与 12 个白像素（各需 1 次标量运算），因此每行有效标量工作恒为：
  $$W_{\text{row}} = 4 \times 10 + 12 \times 1 = \mathbf{52\text{ scalar ops}}$$
- 每 13 行总有效工作 $= 13 \times 52 = 676$；4 宽 SIMD 提供的总通道-周期槽位 $= 4 \times 268 = 1072$：
  $$\text{Avg SIMD Utilization} = \frac{13 \times 52}{4 \times 268} = \frac{676}{1072} = \mathbf{\frac{169}{268} \approx 63.06\%}$$

</div>
</details>

<details class="problem-details">
<summary>Practice Problem 1（A–B）精解：化身 ISPC 编译器（掩码与 Gather/Scatter）及交错重写</summary>
<div class="details-body" markdown="1">

**A. 等价向量内联函数实现（注意边界钳位与 `gatherVec` / `scatterVec`）**

```cpp
void my_vector_function(uniform int N, uniform float* in, uniform float* out) {
    intVec programIndex; // {0, 1, ..., PROGRAM_COUNT-1}
    maskVec allOn       = initMaskVec(true);
    intVec programCount = initVec(PROGRAM_COUNT, allOn);
    intVec nVec         = initVec(N, allOn);
    intVec chunkSize    = divVec(
                              addVec(nVec, addVec(programCount, initVec(-1, allOn), allOn), allOn),
                              programCount, allOn);
    intVec start        = mulVec(programIndex, chunkSize, allOn);
    intVec end          = addVec(start, chunkSize, allOn);

    // 对应 if (end > N) end = N;
    maskVec clampMask   = lessThanVec(nVec, end, allOn); // N < end
    end                 = copyVec(nVec, clampMask);      // 仅覆盖越界通道

    // 对应 for (int i = start; i < end; i++) { output[i] = 2 * input[i]; }
    intVec i            = copyVec(start, allOn);
    intVec one          = initVec(1, allOn);
    floatVec two        = initVec(2.0f, allOn);
    maskVec loopMask    = lessThanVec(i, end, allOn);

    while (countOnesVec(loopMask, allOn) > 0) {
        // 关键：各通道的 i 步长为 chunkSize，非连续地址！只能用 gather/scatter
        floatVec val    = gatherVec(in, i, loopMask);
        floatVec res    = mulVec(two, val, loopMask);
        scatterVec(out, i, res, loopMask);

        i               = addVec(i, one, loopMask);
        loopMask        = lessThanVec(i, end, allOn);
    }
}
```

**B. 性能瓶颈诊断与交错（Interleaved）优化重写**
- **性能缺陷**：原代码把数组按 **分块**（Blocked）方式分配给各通道，同一拍内通道 $0, 1, \dots, W-1$ 访问的地址为 `0, chunkSize, 2*chunkSize, ...`，跨步极大，迫使编译器退化为昂贵的 `gatherVec`/`scatterVec`，且严重破坏缓存行空间局部性；此外当 `N` 不能被 `programCount` 整除时，末通道提前结束还会引发尾部循环分化。
- **优化重写（交错映射，允许编译为连续打包 `loadVec`/`storeVec`）**：

```cpp
void my_ispc_function(uniform int N, uniform float* input, uniform float* output) {
    for (uniform int i = 0; i < N; i += programCount) {
        int idx = i + programIndex;
        if (idx < N) {
            output[idx] = 2.0f * input[idx]; // 连续打包向量加载/存储！
        }
    }
    // 使用 ISPC 原生 foreach 可写出更简洁且完全等价的实现：
    // foreach (i = 0 ... N) { output[i] = 2.0f * input[i]; }
}
```

</div>
</details>

<details class="problem-details">
<summary>Practice Problem 7（A–D）精解：对角线与垂直条纹分化、转置消除及 8 B/clk 带宽盈亏核算</summary>
<div class="details-body" markdown="1">

- **A（仅主对角线为灰，其余为白，4 宽 SIMD）**：
  - 每行 16 像素拆成 4 个 Gang：3 个纯白 Gang（各仅跑 `foo3`，10 周期），1 个含 1 灰 3 白的分化 Gang（先后跑 `foo1` 与 `foo3`，共 20 周期）。
  - 每行总周期 $= 3 \times 10 + 20 = 50$ 周期；每行有效标量工作 $= 16 \times 10 = 160$；总槽位 $= 4 \times 50 = 200$。
  - SIMD 效率 $= \frac{160}{200} = \mathbf{80\%}$。
- **B（垂直条纹图像，4 宽 SIMD）**：
  - 每行 4 个 Gang 颜色依次为：`[灰, 黑, 灰, 白]`（含 3 种颜色，串行跑 `foo1/foo2/foo3` = 30 周期）、`[灰, 白, 白, 白]`（2 种颜色 = 20 周期）、`[灰, 黑, 灰, 白]`（30 周期）、`[灰, 白, 白, 白]`（20 周期）。
  - 每行总周期 $= 30 + 20 + 30 + 20 = \mathbf{100\text{ 周期}}$，整张 16 行图共耗时 $16 \times 100 = \mathbf{1600\text{ 周期}}$。
  - SIMD 效率 $= \frac{160}{4 \times 100} = \mathbf{40\%}$。
- **C（利用 `transpose` 彻底消除执行分化）**：

```cpp
void myNewFunction(float* input, float* output) {
    float tmp1[16 * 16];
    float tmp2[16 * 16];
    transpose(input, tmp1);   // 垂直纯色列 → 水平纯色行！
    myfunction(tmp1, tmp2);   // 每个 4 宽 Gang 同色，零分化，SIMD 效率 100%！
    transpose(tmp2, output);  // 转置还原为原图像布局
}
```

- **D（带宽 8 B/clk 下的端到端周期对比）**：
  - 单张 $16 \times 16$ `float` 图像体积 $= 256 \times 4\text{ B} = 1024\text{ B}$。
  - **两次转置的带宽代价**：单次 `transpose` 需读 1024 B + 写 1024 B = 2048 B，耗时 $\frac{2048}{8} = 256\text{ clocks}$；两次转置合计 **$512\text{ clocks}$**。
  - **无分化计算耗时**：16 行 × 4 Gang/行 × 10 周期 = **$640\text{ clocks}$**。
  - **总账对比**：C 问方案总耗时 $= 512 + 640 = \mathbf{1152\text{ clocks}}$，相比 B 问直接执行的 1600 clocks **更快**，净省 $1600 - 1152 = \mathbf{448\text{ clocks}}$（整体提速约 $1.39\times$）！

</div>
</details>

<details class="problem-details">
<summary>Practice Problem 10（A–B）精解：三款 CPU 在两类 Mask 下的逐行纳秒核算与排名反转</summary>
<div class="details-body" markdown="1">

**A. Mask Image 1（宽 32 像素，每 4 列有 1 个白像素，即每行 8 白 24 黑；白 1000 次加法，黑 10 次加法）**

逐一核算三款 CPU 处理**单行图像**的平均时间（单位：ns）：
1. **CPU (A)**（1 GHz，1 核，32 宽 SIMD，`programCount = 32`）：
   - 整行 32 像素落入唯一 1 个 Gang，因含白像素被迫全体跑满 1000 周期：
     $$t_A = \frac{1000\text{ cycles}}{1\text{ GHz}} = \mathbf{1000\text{ ns/row}}$$
2. **CPU (B)**（1 GHz，12 核，2 宽 SIMD，`programCount = 2`）：
   - 每行切分为 16 个 2 宽 Gang：其中 8 个为 `(白, 黑)` 混合 Gang（各跑 1000 周期），8 个为 `(黑, 黑)` 纯黑 Gang（各仅跑 10 周期），单核处理一行需 $8 \times 1000 + 8 \times 10 = 8080\text{ cycles}$。
   - 128 个 ISPC Task 完美均衡分摊到 12 核：
     $$t_B = \frac{8080\text{ cycles}}{12 \times 1\text{ GHz}} \approx \mathbf{673.3\text{ ns/row}}$$
3. **CPU (C)**（4 GHz，1 核，标量，`programCount = 1`）：
   - 完全无 SIMD 分化，每行需 $8 \times 1000 + 24 \times 10 = 8240\text{ cycles}$：
     $$t_C = \frac{8240\text{ cycles}}{4\text{ GHz}} = \mathbf{2060\text{ ns/row}}$$
- **Mask Image 1 性能排序（快 → 慢）**：**B > A > C**。

**B. Mask Image 2（整行全白或整行全黑，行内完全相干）**
- 此时任何宽度的 SIMD 均实现 **100% 通道利用率（零分化）**，性能排名直接等价于各芯片的峰值浮点吞吐量：
  - **CPU (A)**：$1 \times 1\text{ GHz} \times 32 = \mathbf{32\text{ GFLOPS}}$
  - **CPU (B)**：$12 \times 1\text{ GHz} \times 2 = \mathbf{24\text{ GFLOPS}}$
  - **CPU (C)**：$1 \times 4\text{ GHz} \times 1 = \mathbf{4\text{ GFLOPS}}$
- **Mask Image 2 性能排序（快 → 慢）**：**A > B > C**。

</div>
</details>

<details class="problem-details">
<summary>Practice Problem 12（A–B）精解：SPMD 树搜索四通道逐拍追踪与重汇合屏障权衡</summary>
<div class="details-body" markdown="1">

**A. `find_segment_1` vs `find_segment_2` 在 `points = {0.15, 0.35, 0.75, 0.95}` 上的 SIMD 逐拍对比**

二叉树拓扑：`N0[0,1]` $\to$ `N1[0,0.4]`（`N2[0,0.3]` $\to$ `N3[0,0.1]`, `N4[0.1,0.3]` $\to$ `N5[0.1,0.25]`, `N6[0.2,0.3]`；右子叶 `N7[0.35,0.4]`）与 `N8[0.5,1]`（`N9[0.5,0.9]` $\to$ `N10[0.5,0.8]` $\to$ `N11[0.5,0.8]`, `N12[0.6,0.8]`；右子叶 `N13[0.7,0.9]`；右子叶 `N14[0.95,1]`）。

1. **`find_segment_1`（外层 `while` + 内层 `while (!node->leaf)`）首轮追踪**：

| 拍次 | 阶段 | Lane 0 ($p=0.15$) | Lane 1 ($p=0.35$) | Lane 2 ($p=0.75$) | Lane 3 ($p=0.95$) | 活跃通道 |
| :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| 1 | 内层 `while` | `I-hit N0` $\to$ `N1` | `I-hit N0` $\to$ `N1` | `I-hit N0` $\to$ `N1` | `I-hit N0` $\to$ `N1` | 4 / 4 |
| 2 | 内层 `while` | `I-hit N1` $\to$ `N2` | `I-hit N1` $\to$ `N2` | `I-miss N1` $\to$ `N8` | `I-miss N1` $\to$ `N8` | 4 / 4 |
| 3 | 内层 `while` | `I-hit N2` $\to$ **`N3`(叶)** | `I-miss N2` $\to$ **`N7`(叶)** | `I-hit N8` $\to$ `N9` | `I-hit N8` $\to$ `N9` | 4 / 4 |
| 4 | 内层 `while` | *屏蔽空等* | *屏蔽空等* | `I-hit N9` $\to$ `N10` | `I-miss N9` $\to$ **`N14`(叶)** | **2 / 4** |
| 5 | 内层 `while` | *屏蔽空等* | *屏蔽空等* | `I-hit N10` $\to$ **`N11`(叶)** | *屏蔽空等* | **1 / 4** |
| 6 | 退出内层，统一 `[S-test]` | `S-test N3` (miss) | **`S-hit N7`** | **`S-hit N11`** | **`S-hit N14`** | **4 / 4 同步汇合！** |

2. **`find_segment_2`（单层 `while` + `if (!node->leaf) ... else ...`）追踪差异**：
   - 在第 4 轮迭代中，`L0(N3)` 与 `L1(N7)` 已弹出叶节点，而 `L2(N9)`、`L3(N9)` 仍在内部节点，导致同轮必须先后执行 `if`（内部测试，2/4 活跃）与 `else`（叶测试，2/4 活跃，仅 `L1` 触发 `S-hit`）；
   - 第 5 轮中，`L0, L1, L2` 立刻弹出栈中下一个内部节点继续推进，而 `L3` 独自进入 `else` 触发 `S-hit N14`（1/4 活跃）；第 6 轮 `L0(N5)` 与 `L2(N11)` 再共同进入 `S-hit`。
3. **本质权衡与不平衡树分化机理**：
   - **`find_segment_1` 的分化短板**：在**深度悬殊的大型不平衡树**中，只要 1 条通道钻入深层子树，其余已早早抵达浅层叶节点的通道就会被死死困在内层 `while` 循环外空等数十拍，无法提前弹出栈中其余内部节点继续工作。
   - **`find_segment_2` 的分化特征**：拆掉了内层屏障，浅层通道完成叶测试后可立刻继续遍历其他内部节点，在深度极不均匀且叶操作轻量的树上吞吐更高；代价是内部节点与叶节点在每轮迭代中交错混合，且 `[S-hit]` 被打散到不同轮次零星执行。

**B. 若 `[S-hit]` 内包含极其昂贵的函数，应选哪一种？**
- **坚决选择 `find_segment_1`！**
- **核心原理**：`find_segment_1` 的内层 `while (!node->leaf)` 实质上在叶测试之前构造了一道**显式重汇合屏障（Reconvergence Barrier）**。它用廉价的内部包围盒测试空等作为极小代价，换取**所有通道同时携带叶节点齐步进入 `[S-test]` 与昂贵的 `[S-hit]`**（如上表第 6 拍 3 条通道同时执行 `S-hit`），最大化昂贵函数的 SIMD 通道利用率；而在 `find_segment_2` 中，不同通道会在不同外层迭代中零散触发 `[S-hit]`，最坏情况下每次仅 1 条通道激活昂贵函数，性能退化高达 $W_{\text{SIMD}}\times$。

</div>
</details>

---

## 三、互动实验与综合工程自测题

### 3.1 交互实验：复现 Lagunita 处理器（PP 11）的多核 × SIMD × Amdahl 敏感性

利用下方交互计算器，亲手验证 WA1 中最反直觉的“串行比例与硬件并行度耦合效应”：

<div data-widget="cs149-amdahl-simd"></div>

建议依次拨动滑块完成三组对照实验：
1. **复现 Practice Problem 11A**：将可并行比例 `p` 调至 **90%**、SIMD 宽度 `W` 设为 **1**，缓慢增加核心数 `C`——观察 `C = 9` 时加速比恰好跨过 **5.00×**；再继续把 `C` 拉爆至 **64 核**，你会发现即使砸入 7 倍硅片面积，加速比也死死卡在 **8.77×**（渐近天花板 10×），硬件并行效率骤降至 **13.7%**！
2. **复现 Practice Problem 11B 收益**：保持 `C = 9, W = 1`，把 `p` 从 90% 推向 **100%**（并行规约消除串行求和），加速比瞬间跃升至 **9.00×**，并行效率回归 **100%**。
3. **对比多核 × SIMD 叠装的放大惩罚**：把 `C = 32, W = 4`（总硬件并行度 128×），仅保留 **5% 串行代码（`p = 95%`）**——观察 128 倍硬件算力被 5% 串行代码压缩到仅剩 **17.41×**（效率仅 13.6%）；而在真实的 Lagunita 32 核芯片上，内存带宽墙甚至比 Amdahl 串行墙更早拦截性能。

### 3.2 进阶工程自测思考题

以下 3 道原创综合题把 WA1 的五大维度交叉融合，考察你是否真正掌握了脱离题干模板的逆向定量建模能力。建议先纸笔推演，再展开参考解析核对。

<details class="problem-details">
<summary>自测题 1（逆向容量相变）：缓存颠簸悬崖下的最优线程数与延迟掩盖盈亏平衡点</summary>
<div class="details-body" markdown="1">

**题目**：
延续 Practice Problem 4E 的硬件模型（单核交错多线程，共享 L1 缓存容量 $C = 384\text{ KB}$，4 B 缓存行 LRU 策略，命中 1 周期，缺失 200 周期，无预取）。假设每个独立任务的私有工作集大小为 $W = 256\text{ KB}$，每加载一个 `float` 后执行 $M$ 条非访存计算指令（每条 1 周期），外层循环重复 1000 轮：
1. 当 $M = 50$ 时，我们已知 1 线程（命中）以 $2.45\times$ 完胜 2 线程（颠簸）。现在假设该单核支持足够多的硬件上下文 $K$，如果强行忍受缓存颠簸并不断增加线程数 $K$，最多需要多少个线程才能让多核吞吐**重新反超** 1 线程（命中态），最终稳态上限又能比 1 线程快多少？
2. 保持只有 **2 个硬件线程**不变，单元素计算量 $M$ 至少需要压缩或扩大到多少，才会让 2 线程（颠簸态）的吞吐反而低于 1 线程超过 $3\times$，或者在什么 $M$ 条件下 2 线程的颠簸损失几乎可以忽略（吞吐差异小于 5%）？

**参考解析**：

1. **无限增加线程数能否反超 1 线程命中态？**
   - **1 线程（命中态）**：每元素总耗时 $T_{1,\text{hit}} = M + 1 = 51\text{ cycles}$，稳态每元素吞吐为 $\frac{1}{51}$ 元素/周期（核心有效计算占比 $\frac{50}{51} \approx 98.04\%$）。
   - **$K$ 线程（颠簸态，$K \ge 2$）**：无论 $K$ 多大，每个元素仍然必须执行 $M = 50$ 周期有效计算！在 $K \ge 5$ 时（$5 \times 50 = 250 \ge 50 + 200$），200 周期缺失延迟被完全隐藏，核心有效计算占比达到 **100%**，每元素均摊耗时降至 $50\text{ cycles}$。
   - **令人惊讶的结论**：开启 **5 个硬件线程**虽能以极其微弱的优势（$51/50 = \mathbf{1.02\times}$，仅快 2%）勉强反超 1 线程命中态，但代价是**片外主存流量暴涨 1000 倍**（如果内存总线带宽有限，5 线程瞬间死于带宽墙，根本不可能反超）！在真实系统里，**保住缓存工作集几乎总是压倒性地优于靠海量线程硬扛缺失**。
2. **固定 2 线程颠簸态 vs 1 线程命中态的 $M$ 敏感性边界**：
   - 1 线程每元素耗时 $t_1 = M + 1$；2 线程颠簸态每元素均摊耗时 $t_2 = \frac{M + 200}{2}$（假设 $M \le 200$，两线程未打满 200 周期空档；若 $M \ge 200$ 则 2 线程已完全隐藏 200 周期延迟，$t_2 = M$）。
   - **何时 1 线程快过 2 线程超过 $3\times$**：要求 $\frac{(M+200)/2}{M+1} > 3 \implies M + 200 > 6M + 6 \implies 5M < 194 \implies \mathbf{M \le 38\text{ 条指令}}$（计算越轻，缓存颠簸惩罚越致命）。
   - **何时 2 线程颠簸损失小于 5%**：当 $M \ge 200$ 时，双线程已完全掩盖 200 周期延迟，此时 $t_2 = M$ 反而略优于 $t_1 = M + 1$（忽略 1 拍命中成本后完全持平）；即便在 $M < 200$ 区间，要求 $\frac{(M+200)/2}{M+1} \le 1.05 \implies M + 200 \le 2.1M + 2.1 \implies 1.1M \ge 197.9 \implies \mathbf{M \ge 180\text{ 条指令}}$。也就是说，只有当单元素算术强度高到接近 200 指令时，双线程交错才能靠“自给自足的延迟隐藏”抵消掉缓存颠簸之痛。

</div>
</details>

<details class="problem-details">
<summary>自测题 2（转置消分化的带宽临界点）：从 $16 \times 16$ 推广到任意大图 $N \times N$</summary>
<div class="details-body" markdown="1">

**题目**：
回顾 Practice Problem 7B–D（$16 \times 16$ 垂直条纹图像，4 宽 SIMD，每元素 4 字节）：直接执行 `myfunction` 的平均 SIMD 效率为 $40\%$（每 16 像素耗 100 周期），两次 `transpose` 后计算效率提升至 $100\%$（每 16 像素耗 40 周期）。
1. 在原题假设下，内存总线带宽 $B$（单位：bytes/clock）至少需要大于多少，才能使“转置 → 计算 → 转置”方案严格快于直接分化执行？
2. 若图像尺寸放大至 $2048 \times 2048$（约 16 MB，远超 L1/L2 缓存），但垂直条纹周期模式不变，上述带宽临界值 $B_{\min}$ 会随图像尺寸 $N$ 变大而改变吗？如果现实中的大矩阵转置本身容易触发严重的 Cache Conflict Miss，工程上应如何修改转置算子？

**参考解析**：

1. **最低带宽临界值 $B_{\min}$ 推导**：
   - 每处理 $16 \times 16 = 256$ 个像素，消除分化节省的计算时间为：
     $$\Delta T_{\text{comp}} = 1600 - 640 = \mathbf{960\text{ clocks}}$$
   - 两次转置的总内存搬运字节数为 $2 \times (2 \times 256 \times 4\text{ B}) = \mathbf{4096\text{ B}}$（折合每像素搬运 **16 字节**）。
   - 要求转置耗时严格小于节省的计算时间：
     $$\frac{4096}{B} < 960 \implies B > \frac{4096}{960} = \frac{64}{15} \approx \mathbf{4.27\text{ bytes/clock}}$$
   - 当总线带宽 $B = 8\text{ B/clk} > 4.27\text{ B/clk}$ 时稳赚 448 周期；而若总线缩水至 $4\text{ B/clk}$，转置耗时飙升至 1024 周期，反而比直接分化执行慢了 64 周期！
2. **尺寸缩放不变性与工程分块优化**：
   - **缩放不变性**：计算节省量 $\Delta T_{\text{comp}} = 3.75 N^2$ 周期与转置总数据量 $16 N^2$ 字节均严格与 $N^2$ 成正比，因此理论带宽门槛 $B_{\min} = \frac{16}{3.75} \approx 4.27\text{ B/clk}$ **与图像尺寸 $N$ 完全无关**。
   - **现实工程陷阱与对策**：对 $2048 \times 2048$ 大图做朴素逐行读、逐列写转置，写方向步长高达 $2048 \times 4\text{ B} = 8\text{ KB}$（2 的幂次！），会触发剧烈的组相联 **Cache Conflict Miss（缓存集冲突）** 与 TLB 抖动，使有效带宽远低于硬件标称带宽。工程正解是采用 **分块转置（Cache-Blocked / Tiled Transpose）**（如 $32 \times 32$ 分块在 L1 内就地转置后再整行写回，详见 [Lecture 06](../lec06-perfopt2/)）。

</div>
</details>

<details class="problem-details">
<summary>自测题 3（三墙联立诊断）：异构双单元 × 硬件多线程 × 有限内存带宽</summary>
<div class="details-body" markdown="1">

**题目**：
将 Practice Problem 9D 的处理器升级为更贴近现实的芯片：主频 **2 GHz**，单核具备 **1 个标量单元**与 **1 个 8 宽向量单元**，每轮迭代执行 5 条标量指令（含 1 条加载 4 B 的 `LD` 与 1 条写回 4 B 的 `ST`，共 8 B 内存流量）与 7 条向量指令（每条 8 宽浮点指令完成 8 次标量浮点运算，共 56 次向量浮点运算），`LD` 延迟 20 周期。现将该单核连接至一条带宽为 **4 GB/s** 的低速片外内存总线，并开启 **5 个硬件线程**运行超大规模数组循环：
1. 忽略带宽限制时，5 个硬件线程驱动下的标量单元利用率、向量单元利用率与浮点吞吐量（以向量算术计）各是多少？
2. 计入 **4 GB/s** 有限内存带宽约束后，系统的真正瓶颈转移到了哪里？此时向量单元的实际稳态利用率跌至多少？

**参考解析**：

1. **无限带宽基准（由 PP 9D 结论直接推演）**：
   - 5 个线程已满足 $7 \times 5 = 35 \ge 29$，因此 **向量单元利用率 = 100%**，每 7 周期完成 1 次迭代；
   - 标量单元每 7 周期执行 5 条标量指令，**标量单元利用率 $= 5/7 \approx 71.4\%$**；
   - 向量浮点吞吐量 $= 2\text{ GHz} \times 8\text{ lanes} = \mathbf{16\text{ GFLOPS}}$（每 7 周期执行 56 次向量浮点运算，均值 8 FLOP/clk）。
2. **引入 4 GB/s 有限带宽后的三墙联立判定**：
   - 先算 100% 向量满载所需的带宽：每 7 周期完成 1 次迭代、产生 8 B 访存流量，在 2 GHz 主频下每秒迭代次数为 $\frac{2 \times 10^9}{7}\text{ iter/s}$，所需主存带宽为：
     $$B_{\text{req}} = \frac{2 \times 10^9}{7} \times 8\text{ B} \approx \mathbf{2.286\text{ GB/s}} < 4\text{ GB/s}$$
   - **反直觉检验结果**：4 GB/s 总线竟然**完全够用**！因为每次迭代虽只读写 8 字节，却在其上执行了 7 条 8 宽向量运算（向量算术强度高达 $56 / 8 = 7\text{ FLOP/B}$，而硬件单核平衡点为 $16 / 4 = 4\text{ FLOP/B}$）！因此系统**依然保持向量单元计算受限**，向量单元稳态利用率稳稳保持在 **100%**。
   - （延伸校验：只有当总线带宽进一步跌破 $2.286\text{ GB/s}$——例如降至 $1.6\text{ GB/s}$ 时，系统才会跨越 Roofline 拐点转为带宽受限，届时向量单元利用率按比例跌至 $\frac{1.6}{2.286} = \mathbf{70\%}$。）

</div>
</details>

---

至此，你已经把现代多核 CPU 的微架构账本（算力、ILP、流水线、缓存与多线程、ISPC/SIMD 分化）彻底算通。下一步，建议立即将这套定量方法论带入 **[Asst 1 源码精解（多核 CPU、手写 SIMD 与 ISPC 实战）](../lab-asst1/)** 亲手调优真实代码，或进入 **[Lecture 04：并行编程思维与任务分解](../lec04-thoughtprocess/)** 与 **[书面作业 2（WA2）精学导读](../written2/)**，继续攻克任务调度、算子融合与 GPU CUDA 架构。
