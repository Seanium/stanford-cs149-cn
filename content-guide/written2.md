<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">算子融合与重计算</div>
    <p>量化 Amdahl 串行天花板，突破全局规约依赖边界，在带宽受限场景下以冗余计算换取主存流量压缩。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">SIMD / CUDA 分化剖析</div>
    <p>构造最坏 Gang 分化输入，区分循环长尾分化、统一条件零分化与树遍历的真实访存瓶颈。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">同步、锁序与负载平衡</div>
    <p>拆解粗粒度锁争用、伪共享填充、单屏障直方图、锁外提无死锁全序证明与三角循环交错调度。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">Roofline、流水线与延迟隐藏</div>
    <p>贯通 Cardinal 四级流水线、Kayvon 芯片、CUDA Warp 占用率与 PKPU2.0 GPU 的定量瓶颈诊断。</p>
  </div>
</div>

**Stanford CS149 书面作业 2（WA2）** 是全课前半程（[L01 并行效率](../lec01-efficiency/) 至 [L08 数据并行与 Scan 原语](../lec08-dataparallel/)）的定量性能诊断总考场。它不再孤立地询问“某条指令怎么写”，而是把**算子融合、SIMD/SIMT 分支发散、锁争用与负载均衡、CSR 数据并行图算法、指令流水线以及 GPU 带宽/延迟建模**放进同一套硬核工程坐标系里，训练你在看到任意并行代码和硬件规格表时，第一时间给出精确的瓶颈判定与最高 ROI 的改造方案。如需逐页查阅英文原题翻译，可随时对照 [书面作业 2 讲义精译版 →](../../written2/)。

---

## 一、核心脉络与直觉建立：WA2 五维性能诊断图谱

### 1.1 第一性原理：为什么并行代码总是跑不满硬件峰值？

一块现代多核 CPU 或 GPU 的标称峰值算力，建立在五个近乎苛刻的理想假设之上：**零串行残余、无限主存带宽、100% 向量通道激活、零同步等待且负载完全均衡、零流水线与访存停顿**。现实中的并行程序只要撞上其中任意一道物理墙，实际吞吐量就会断崖式跌落。

WA2 的 6 道正式计分题（Problem 1–6）与 14 道官方练习题（Practice Problem 1–14），本质上构成了一套完整的**并行性能五步排障流水线**：

```text
                待诊断的并行程序 + 目标硬件规格（核数 / 主频 / SIMD 宽 / 带宽 / 延迟 / 缓存）
                                                 │
         ┌───────────────────────────────────────┼───────────────────────────────────────┐
         ▼                                       ▼                                       ▼
 [1] Amdahl 串行与负载墙                 [2] Roofline 带宽与缓存墙                [3] SIMD / SIMT 分化墙
  • 串行规约锁死加速上限 (P1A, PP3D)      • I = FLOPs / Bytes vs Ridge Point      • 跨通道条件分支 (P2A, PP1)
  • 上三角静态划分失衡 (P5B)              • 算子融合 + 重计算 (P1B, PP7B, PP13)   • 统一条件零分化陷阱 (P6A, PP2, PP14B)
  • 任务粒度过粗致尾效应 (PP9G)           • 缓存容量颠簸与列分块 (PP3C, PP5C)     • 树深一致 vs 非合并访存 (P2B)
         │                                       │                                       │
         └───────────────────────────────────────┼───────────────────────────────────────┘
                                                 ▼
         ┌───────────────────────────────────────┴───────────────────────────────────────┐
         ▼                                                                               ▼
 [4] 同步争用与数据并行表达墙                                                    [5] 流水线与延迟隐藏墙
  • 全局锁串行化 + Cache Ping-Pong → 私有桶 + 单 Barrier (P3)                     • 4 级流水线数据相关 → 展开 / SMT (PP8)
  • 锁外提的 i < j 严格全序无死锁证明 (P5A)                                       • 多周期读延迟 → 最小 Warp / Context 数 (P6C, PP9C-D, PP14D)
  • 异步消息缓冲区竞态与阻塞屏障 (PP4B, PP10)                                     • 多级流水线瓶颈迁移 (PP6)
  • 用 gather / scatter / segmentedScan 表达不规则图计算 (P4)
```

<div class="intuition-box" markdown="1">
<div class="box-label">核心直觉 · 瓶颈迁移与“加错资源零收益”原则</div>

性能优化不是做加法，而是做**短板木桶的最小项最大化**：在带宽受限（Memory-bound）的内核上加核、加宽 SIMD 或翻倍硬件线程上下文，吞吐量纹丝不动（甚至如 PP14F 中把 Warp 从 32 加宽到 64 反而引入 50% 分支分化）；反过来，在算力富余而带宽吃紧时，故意**增加算术运算量**来消除中间数组写回主存（P1B 重计算），端到端速度反而暴涨。WA2 每一道题都在反复强化一个工程师本能：**动手改代码或买硬件之前，先用算术强度、延迟周期数和工作量积分把真正的短板算出来**。

</div>

### 1.2 贯穿 WA2 的五大定量铁律

<div class="formula-card" markdown="1">
<div class="box-label">WA2 定量公式与工程判据速查卡</div>

1. **算子融合边界与重计算判定**（P1, PP7B, PP13）：
   相邻循环可融合为单趟，当且仅当不存在**跨越全局所有元素的规约依赖**（如全局 `max` / `sum`）。遇到全局规约必须至少拆为两趟；若融合后依然处于带宽受限区且算力时间远小于访存时间，可放弃将中间结果写入主存、在第二趟**重计算**（Rematerialization），只要重算后算力耗时仍不超过压缩后的带宽耗时，端到端时间即严格缩短。
2. **Roofline 脊点与带宽等待占比**（P1B, P6B, PP4A, PP7A, PP13, PP14E）：
   $$
   I_{\text{ridge}} = \frac{P_{\text{peak}}}{B_{\text{mem}}}, \qquad \text{Util} = \min\!\left(1,\; \frac{I_{\text{prog}}}{I_{\text{ridge}}}\right) = \min\!\left(1,\; \frac{B_{\text{mem}}}{B_{\text{req}}}\right), \qquad \text{Stall\%} = 1 - \text{Util}
   $$
3. **SIMD / SIMT 平均通道利用率**（P2A, P2B, P6A, PP2, PP14B）：
   $$
   \eta_{\text{SIMD}} = \frac{\sum_{\ell=1}^{W} \text{Ops}_{\text{useful}}(\ell)}{W \times \text{Cycles}_{\text{total}}}
   $$
   **零分化快速判据**：若条件表达式在同 Gang / Warp 内所有活跃通道上取值恒同（例如循环变量 `i < 2`、`depth % 2 == 0` 或按 Warp 宽度 32 严格对齐的正负号块），则**零分支分化**。
4. **延迟隐藏的最小上下文 / Warp 数量**（P6C, PP8G, PP9C–D, PP14D）：
   设单个线程或 Warp 每轮执行总占用核心 $T_{\text{exec}}$ 周期，期间触发不可用计算掩盖的净停顿为 $L_{\text{stall}}$ 周期（单周期总跨度 $T_{\text{span}} = T_{\text{exec}} + L_{\text{stall}}$），则消除核心空闲所需最小驻留上下文数为：
   $$
   W_{\min} = \left\lceil \frac{T_{\text{exec}} + L_{\text{stall}}}{T_{\text{exec}}} \right\rceil = 1 + \left\lceil \frac{L_{\text{stall}}}{T_{\text{exec}}} \right\rceil
   $$
5. **锁全序防死锁与上三角负载均衡**（P3, P5）：
   只要任意线程同时持有两把锁 $(l_i, l_j)$ 时严格满足 $i < j$ 的**全局偏序**，循环等待条件就不可能成立（绝无死锁）。对 $0 \le i < j < N$ 的上三角双层循环，连续切分两半会导致 $75\% : 25\%$ 负载失衡，必须采用**交错分配**（Cyclic）或**首尾折叠分配**实现 $50\% : 50\%$ 均衡。

</div>

---

## 二、关键机制、数学推导与代码剖析（正式计分题 P1–P6）

以下逐一拆解 WA2 全部 6 道正式计分题，重点剖析每道题背后的体系结构机制、完整数学推导、最优重写代码以及考场/生产环境中最容易踩中的隐蔽陷阱。

### 2.1 算子融合、Amdahl 上界与重计算（Problem 1）

**问题背景**：给定 5 个连续循环处理 $N = 10^9$ 个 `float`（每个数组占 **4 GB**），依次为 `parallel_for`（`f1`, 5 ops）、`parallel_for`（`f2`, 4 ops）、**串行** `for`（`max`, 1 op）、`parallel_for`（`/`, 1 op）、`parallel_for`（`f3`, 4 ops）。

#### A 问：无限核心、无限带宽、零延迟机器能否不改代码实现 $20\times$ 加速？

逐个循环核算单元素的浮点运算量：
$$
W_{\text{total}} = \underbrace{5}_{\texttt{f1}} + \underbrace{4}_{\texttt{f2}} + \underbrace{1}_{\text{串行 }\texttt{max}} + \underbrace{1}_{\texttt{/}} + \underbrace{4}_{\texttt{f3}} = 15\text{ FLOPs/elem}
$$

其中本质串行部分为第 3 个循环的 `max`（1 FLOP），串行占比 $s = \frac{1}{15}$。由 Amdahl 定律，即便核数 $C \to \infty$、带宽 $B \to \infty$、延迟 $L \to 0$，加速比仍存在不可逾越的绝对上限：
$$
S_{\max} = \frac{1}{s} = \frac{1}{1/15} = 15\times < 20\times
$$
因此结论为 **不可能（No）**，无论投入多少硬件资源都无法在不修改代码的前提下达成 $20\times$ 目标。

#### B 问：10 核（10 GFLOPS）、4 GB/s 带宽、256 KB 共享缓存下的极限重写

先计算硬件的 Roofline 平衡点与数据规模：
- **峰值算力**：$P_{\text{peak}} = 10 \times 1\text{ GHz} \times 1 = 10\text{ GFLOPS}$；
- **机器脊点**：$I_{\text{ridge}} = \frac{10\text{ GFLOPS}}{4\text{ GB/s}} = 2.5\text{ FLOPs/Byte}$；
- **数组尺寸 vs 缓存**：单数组 $4\text{ GB} \gg 256\text{ KB}$ 共享缓存，任何写入数组的中间结果都会立刻被驱逐出缓存，后续循环再读必须走 4 GB/s 的主存总线。
- **数据依赖边界**：第 4 个循环 `d[i] = c[i] / maxValue` 依赖全部 $N$ 个 `c[i]` 的全局最大值，因此**无法融合成单趟**，最少必须执行**两趟扫描**。

以下横向对比原代码与两种两趟融合方案的定量性能（$N = 10^9$）：

| 实现方案 | 主存流量明细（每元素） | 总主存流量 | 算术强度 AI | 带宽耗时 $T_{\text{mem}}$ | 算力耗时 $T_{\text{comp}}$ | 端到端总时间 | 相对原版加速 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **原始 5 循环代码** | 读 `a` 写 `b`；读 `a,b` 写 `c`；读 `c`；读 `c` 写 `d`；读 `d` 写 `e`（10 次传输 = 40 B） | 40 GB | 0.375 | 10.0 s | 2.4 s（含串行 1 s） | **10.0 s** | $1.00\times$ |
| **方案 1 · 标准两趟融合**（物化 `c[]`） | Pass 1 读 `a` 写 `c`（8 B）；Pass 2 读 `c` 写 `e`（8 B） | 16 GB | 0.9375 | 4.0 s | 1.5 s | **4.0 s** | $2.50\times$ |
| **方案 2 · 极限融合 + 重计算**（不写 `c[]`） | Pass 1 读 `a`（4 B）；Pass 2 重读 `a` + 重算 `f1/f2` + 写 `e`（8 B） | **12 GB** | **2.00** | **3.0 s** | 2.4 s | **3.0 s** | **$3.33\times$** |

**为什么方案 2（重计算）合法且严格更优？** 逐趟校验计算时间与访存时间（每趟耗时为 $\max(T_{\text{mem}}, T_{\text{comp}})$）：
- **Pass 1**：流量 4 GB $\implies T_{\text{mem},1} = 1.0\text{ s}$；计算量 $(5 + 4 + 1)N = 10\text{ GFLOPs} \implies T_{\text{comp},1} = 1.0\text{ s}$。算力与带宽恰好 100% 平衡，耗时 **1.0 s**。
- **Pass 2**：流量 8 GB $\implies T_{\text{mem},2} = 2.0\text{ s}$；计算量 $(5 + 4 + 1 + 4)N = 14\text{ GFLOPs} \implies T_{\text{comp},2} = 1.4\text{ s} < 2.0\text{ s}$。仍由带宽主导，耗时 **2.0 s**。
- **两趟合计**：$1.0 + 2.0 = \mathbf{3.0\text{ s}}$！（若题目隐含要求保留最终数组 `b[], c[], d[]` 供外部继续读取，则方案 1 为 **4.0 s**；若仅需最终输出 `e[]`，重计算方案达到理论极限 **3.0 s**。）

```cpp
// Problem 1B 极限最优实现：两趟算子融合 + 重计算（总耗时 3.0 s）
// 关键工程点：按核心/块显式做局部规约，每个并发任务末尾仅调用 1 次 atomicMax！
const int NUM_CHUNKS = 10;                  // 匹配 10 个核心，也可设为更细块数
const int CHUNK_SIZE = N / NUM_CHUNKS;
float maxValue = 0.0f;

// Pass 1: 仅读 a[i] (4 GB)，消除 b[] 和 c[] 的主存写回；用局部最大值避免 10^9 次原子争用
parallel_for (int t = 0; t < NUM_CHUNKS; t++) {
    int start = t * CHUNK_SIZE;
    int end   = start + CHUNK_SIZE;
    float localMax = 0.0f;
    for (int i = start; i < end; i++) {
        float ai = a[i];                    // 4 B 读
        float bi = f1(ai);                  // 5 FLOPs，驻留寄存器
        float ci = f2(ai, bi);              // 4 FLOPs，驻留寄存器
        localMax = max(localMax, ci);       // 1 FLOP
    }
    atomicMax(&maxValue, localMax);         // 全程仅 10 次原子操作，开销可忽略
}

// Pass 2: 重读 a[i] (4 GB)，片上寄存器重算 c_i，直接写出 e[i] (4 GB)
parallel_for (int i = 0; i < N; i++) {
    float ai = a[i];                        // 4 B 读
    float ci = f2(ai, f1(ai));              // 9 FLOPs 重计算，换取省掉 4 GB 写 c[]
    float di = ci / maxValue;               // 1 FLOP
    e[i] = f3(di);                          // 4 FLOPs + 4 B 写
}
```

> **高频误区（Pitfalls）**：切忌把 `atomicMax(&maxValue, ci)` 直接放进 `parallel_for (int i = 0; i < N; i++)` 循环体内！10 个核心对同一内存地址发起 $10^9$ 次原子修改，会引发惨烈的硬件总线原子锁串行化与缓存行失效风暴，性能比单线程还慢。先用寄存器变量 `localMax` 规约再在块尾调用一次 `atomicMax`，是并行规约的标准范式。

---

### 2.2 SPMD/SIMD 最坏分化构造与 CUDA 满二叉树遍历（Problem 2）

#### A 问：8 宽 ISPC Gang 的最差输入与最低 SIMD 利用率

先将 `myFunc` 拆解为三条互斥路径，并精确统计每条路径的浮点运算量（其余加载、存储、比较视为免费）：
- **路径 1**（`input[i] <= 0.0`）：执行 `x *= -1.0` $\implies$ **1 FLOP**；
- **路径 2**（`0.0 < input[i] < 10.0`）：执行 `x *= 2.0`（1）+ `x -= 6.0`（1）$\implies$ **2 FLOPs**；
- **路径 3**（`input[i] >= 10.0`）：执行 `x *= 2.0`（1）+ `x = x * x + x`（2）$\implies$ **3 FLOPs**。

为了严格证明全局最小值，必须枚举一个 8 宽 Gang 内**被激活的路径子集**的所有可能情形（因为少激活一条路径会同时减小分子和分母，不能凭直觉断言“三路全开一定最差”，必须逐一验算！）：

| 激活的路径组合 | 硬件串行执行的 SIMD 指令序列 | 总 SIMD 周期数 | 最小有效标量操作数（最优分配） | SIMD 利用率 $\eta_{\text{SIMD}}$ |
| :--- | :--- | :---: | :--- | :---: |
| **路径 1 + 2 + 3（三路全开）** | `*=2` (1) → `-=6` (1) → `x*x+x` (2) → `*=-1` (1) | **5 周期**（40 通道周期） | 6 通道走路径 1 + 1 走路径 2 + 1 走路径 3 $= 6 + 2 + 3 = \mathbf{11}$ | **$\mathbf{11/40 = 27.5\%}$** |
| **路径 1 + 3** | `*=2` (1) → `x*x+x` (2) → `*=-1` (1) | 4 周期（32 通道周期） | 7 通道走路径 1 + 1 走路径 3 $= 7 + 3 = 10$ | $10/32 = 31.25\%$ |
| **路径 1 + 2** | `*=2` (1) → `-=6` (1) → `*=-1` (1) | 3 周期（24 通道周期） | 7 通道走路径 1 + 1 走路径 2 $= 7 + 2 = 9$ | $9/24 = 37.5\%$ |
| **路径 2 + 3** | `*=2` (1) → `-=6` (1) → `x*x+x` (2) | 4 周期（32 通道周期） | 7 通道走路径 2 + 1 走路径 3 $= 14 + 3 = 17$ | $17/32 = 53.13\%$ |

结论严格成立：让输入数组按每 8 个元素为一组重复 **`{-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 5.0, 10.0}`**（每 Gang 含 6 个 $\le 0$、1 个 $(0,10)$、1 个 $\ge 10$），即可触发全局最差 SIMD 利用率 **$\mathbf{11/40 = 27.5\%}$**。

#### B 问：深度为 10 的满二叉树随机路径遍历 CUDA Kernel

分析 1 个 Block（1024 线程 = 32 个 32-lane Warp）在深度 10 满二叉树上的 SIMT 执行特征：
1. **循环迭代次数完全一致（零长尾分化）**：满二叉树从根节点到任意叶节点的路径长度**严格等于 10**。同一 Warp 内全部 32 个线程在每一层同步检查 `!n->isLeaf`，同步迭代满 10 轮，并在第 10 轮结束时同时退出 `while` 循环——完全不存在“1 个深节点拖死 31 个已结束线程”的循环分化。
2. **循环体内的指令级分化极小**：每轮循环中的 `value = max(value, n->value)`、`randBool()` 以及循环后的 `results[threadIdx.x] = value` 均以 100% 满通道执行；唯一的潜在分化点是 `if (x) n = n->left; else n = n->right;`。
   - 若硬件按传统条件分支串行执行 `if` 与 `else` 两个子句，平均一半线程（16/32）走左子树、一半走右子树，仅这**单条指针选择语句**表现为 50% 利用率（占据整轮指令的一小部分，整体 SIMD 利用率依然很高）；
   - 在现代 NVIDIA GPU 编译器（NVCC → PTX / SASS）中，这种无副作用的简单赋值通常直接编译为无分支的**谓词选择指令**（`SEL` / Predicated Move），使指令级 SIMD 利用率逼近 **100%**。

> **高频误区（Pitfalls）**：很多初学者看到“每个线程走一条随机路径”就条件反射回答“SIMD 利用率极低”，混淆了**控制流分化**（Control-Flow Divergence，由不同线程执行不同指令序列引起）与**数据访问发散**（Memory Divergence / 非合并访存）。满二叉树随机下探虽然几乎没有控制流分化，但随着深度增加，同一 Warp 内 32 个线程指向的 `Node` 散落在完全不同的内存地址上，无法触发 128 B 合并访存，真正的实际瓶颈在于**非合并的随机指针追踪访存延迟与带宽浪费**。

---

### 2.3 同步原语重构：从全局锁争用到单屏障无锁直方图（Problem 3）

#### A 问：为什么 4 核版本负载均衡却几乎没有加速比？

原代码在循环体最内层对**全局唯一互斥锁 `myLock`** 执行了 $N$ 次加锁与解锁：
1. **完全串行化**：4 个线程每处理 1 个数组元素就必须排队抢占同一把锁，把本可并行化的核心统计彻底退化为单线程执行；
2. **锁开销与缓存行乒乓（Cache Line Ping-Pong）**：每次 `lock`/`unlock` 都伴随原子指令（如 `LOCK CMPXCHG`），同时 `myLock` 与 40 字节的 `bins[10]` 落在极少数 64 B 缓存行内，4 个核心持续互相发送 MESI 失效消息（详见 [L14 缓存一致性协议](../lec14-coherence/)），导致 4 核执行往往**显著慢于单线程版本**。

#### B 问：零锁 + 单次 `barrier()` 的高性能重构

核心思想是利用题目给出的关键尺度条件 **$N \gg 10$**：将高并发的 $N$ 次共享写转化为线程私有局部直方图写，用**空间换零同步**；主循环结束后仅执行 **1 次 `barrier()`**，再把 `NUM_THREADS × 10` 个局部计数值归约到全局 `bins[10]`。

```cpp
const int N = VERY_LARGE_NUMBER;
const int NUM_THREADS = 4;
int data[N];
int bins[10]; // 假设已初始化为 0

// 关键细节：每行按 64 字节（16 个 int）对齐填充，彻底消除不同线程写 local_bins 时的伪共享！
alignas(64) int local_bins[NUM_THREADS][16]; // 假设已初始化为 0

void run(int threadId) {
    int elsPerThread = N / NUM_THREADS;
    int start = threadId * elsPerThread;
    int end   = start + elsPerThread;

    // 阶段 1：完全并行、零锁、零跨核一致性流量
    for (int i = start; i < end; i++) {
        int binId = data[i] / 10;
        local_bins[threadId][binId]++;
    }

    barrier(); // 全程唯一一次全局屏障，确保所有线程完成局部统计

    // 阶段 2：按桶并行归约（每个桶由唯一线程写回，无需加锁，且仅 10 个桶开销可忽略）
    for (int b = threadId; b < 10; b += NUM_THREADS) {
        int sum = 0;
        for (int t = 0; t < NUM_THREADS; t++) {
            sum += local_bins[t][b];
        }
        bins[b] = sum;
    }
}
```

> **高频误区（Pitfalls）**：如果写成 `int local_bins[NUM_THREADS][10]`，每行仅占 $40\text{ B} < 64\text{ B}$ 缓存行宽度，导致 `local_bins[0]` 与 `local_bins[1]` 共享同一条 64 B 缓存行！虽然代码完全无锁且无数据竞争，仍会触发严重的 **False Sharing（伪共享）**。将第二维填充至 16 个 `int`（64 B）并 `alignas(64)` 对齐，才能真正释放满额 4 核线性加速。

---

### 2.4 数据并行图计算原语：CSR 邻接均值（Problem 4）

在多核 SIMD 或 GPU 上处理不规则图（如 PageRank）时，直接写“外层遍历顶点、内层遍历变长邻接边”会因顶点度数高度偏斜（幂律图）产生严重的 SIMD 分化与负载不均。CS149 在 [L08 数据并行与 Scan 原语](../lec08-dataparallel/) 中给出了一套完全扁平化的解法：**将不规则图压平为 CSR（Compressed Sparse Row）数组，用 `gather`、`scatter`、`segmentedScan`、`shiftLeft` 与 `map` 组合完成全部计算**。

以题目 4 顶点、8 条边的示例图全流程追踪验证：
- `vertValues = [1.5, 3.1, 5.0, 4.2]`（长度 4）
- `edgeStarts = [0, 3, 5, 7, 8]`（长度 `NUM_VERTS + 1 = 5`，末尾哨兵值 `8 = NUM_EDGES`）
- `edges      = [1, 2, 3,  0, 3,  1, 3,  2]`（长度 8）

#### 完整三问代码与中间张量状态演进

```cpp
// ==================== Part A: 构造分段起点标志 segmentStarts[NUM_EDGES] ====================
bool ones[NUM_VERTS];
allOnes(ones, NUM_VERTS);                      // [1, 1, 1, 1]
bool segmentStarts[NUM_EDGES];
allZeros(segmentStarts, NUM_EDGES);            // [0, 0, 0, 0, 0, 0, 0, 0]
// 仅用 edgeStarts 的前 NUM_VERTS 个元素 [0, 3, 5, 7] 做散射（自动忽略末尾哨兵 8）
scatter(ones, edgeStarts, segmentStarts, NUM_VERTS);
// segmentStarts = [1, 0, 0,  1, 0,  1, 0,  1]

// ==================== Part B: 计算各顶点邻居值之和 vertSums[NUM_VERTS] ====================
int subOne(int x) { return x - 1; }

float edgeVals[NUM_EDGES];
gather(vertValues, edges, edgeVals, NUM_EDGES);
// edgeVals    = [3.1, 5.0, 4.2,   1.5, 4.2,   3.1, 4.2,   5.0]

float scannedVals[NUM_EDGES];
segmentedScan(edgeVals, segmentStarts, scannedVals, NUM_EDGES);
// scannedVals = [3.1, 8.1, 12.3,  1.5, 5.7,   3.1, 7.3,   5.0]
// 关键不变量：每个顶点 v 所属分段的最后一个元素（下标 edgeStarts[v+1] - 1）正是其邻居之和！

int edgeEnds[NUM_VERTS];
shiftLeft(edgeStarts, edgeEnds, NUM_VERTS + 1); // [3, 5, 7, 8]
int lastEdgeIdx[NUM_VERTS];
lastEdgeIdx = map(subOne, edgeEnds);            // [2, 4, 6, 7]

float vertSums[NUM_VERTS];
gather(scannedVals, lastEdgeIdx, vertSums, NUM_VERTS);
// vertSums    = [12.3, 5.7, 7.3, 5.0]

// ==================== Part C: 计算各顶点邻居均值 newVertValues[NUM_VERTS] ====================
// 利用数组截断规则：edgeEnds(长度 N) - edgeStarts(长度 N+1) 产出长度 N 的出度数组
int degrees[NUM_VERTS];
degrees = edgeEnds - edgeStarts;                // [3-0, 5-3, 7-5, 8-7] = [3, 2, 2, 1]

float newVertValues[NUM_VERTS];
newVertValues = vertSums / degrees;             // [4.1, 2.85, 3.65, 5.0]
```

> **边界条件剖析**：上述简洁写法依赖“每个顶点至少有 1 条出边”的前提（这与 Part C 直接除以 `numEdges` 的原 C 代码语义一致）。若现实图数据中存在出度为 0 的悬挂顶点（Dangling Node，`edgeStarts[v] == edgeStarts[v+1]`），一方面 `scatter` 会把两个 `1` 写到同一位置，另一方面 `lastEdgeIdx[v] = edgeStarts[v+1] - 1` 会错指向前一个顶点的末尾边且除法触发 `0/0`。工程实现中通常在预处理阶段过滤或标记 `degrees[v] == 0` 的顶点，再用掩码将对应输出置零。

---

### 2.5 粒子模拟：锁外提无死锁证明与三角负载不均（Problem 5）

双核处理器、无限带宽，对 $N$ 个粒子计算对称引力（$0 \le i < j < N$，共 $\frac{N(N-1)}{2} \approx \frac{N^2}{2}$ 对）。原代码每算一对就对 `particles[i]` 与 `particles[j]` 各加解锁一次，共耗时约 $N^2$ 次锁操作。

#### A 问：不新增变量、不改变循环映射，将加解锁次数减半（$N^2 \to N^2/2$）

观察发现，外层索引 `i` 在整个内层 `j` 循环期间保持不变，原本反复加解锁 `particles[i].l` 共 $N-1-i$ 次完全冗余。直接将其**外提至内层 `j` 循环之外**：

```cpp
for (int i = start; i < end; i++) {
    lock(particles[i].l);               // 每轮外层 i 仅加锁 1 次
    for (int j = i + 1; j < N; j++) {
        float force = gravity(i, j);
        particles[i].force += force;
        lock(particles[j].l);           // 仅对 j 加锁，严格满足 i < j
        particles[j].force += force;
        unlock(particles[j].l);
    }
    unlock(particles[i].l);
}
```

**核心验证三连问**：
1. **锁次数**：外层共 $N$ 次，内层共 $\frac{N(N-1)}{2}$ 次，合计 $\frac{N^2 + N}{2} \approx \frac{N^2}{2}$，严格比原版 $N^2$ 减少 **$2\times$**。
2. **会死锁吗？绝对不会！** 线程同时持有两把锁时，第一把永远是 `particles[i].l`，第二把永远是 `particles[j].l`，且循环不变量保证严格不等式 **$i < j$**。按照死锁的四个必要条件，对全系统所有锁建立严格全序（升序获取）即可从根源上打破**循环等待**（Circular Wait）条件，数学上保证无死锁。
3. **会严重加剧线程阻塞吗？几乎不会！** 在题目给定的连续对半切分下，Thread 0 的 $i \in [0, N/2)$，而 Thread 1 的 $j > i \ge N/2$，也就是说 **Thread 1 永远不会去锁编号小于 $N/2$ 的粒子**，Thread 0 长期持有 `particles[i].l` 完全不会阻塞 Thread 1！

#### B 问：与锁次数无关的致命性能缺陷与修复

**缺陷诊断：严重的静态负载不均衡（Static Load Imbalance）**。内层循环 `for (int j = i + 1; j < N; j++)` 的迭代次数随 `i` 线性递减，构成一个直角三角形的工作量分布：
- **Thread 0**（$i \in [0, N/2)$）：
  $$
  W_0 = \sum_{i=0}^{N/2 - 1} (N - 1 - i) \approx \int_0^{N/2} (N - x)\,\mathrm{d}x = \frac{3}{8}N^2 \quad (\text{占总工作量的 }\mathbf{75\%})
  $$
- **Thread 1**（$i \in [N/2, N)$）：
  $$
  W_1 = \sum_{i=N/2}^{N - 1} (N - 1 - i) \approx \int_{N/2}^{N} (N - x)\,\mathrm{d}x = \frac{1}{8}N^2 \quad (\text{仅占总工作量的 }\mathbf{25\%})
  $$

Thread 1 跑完 1/3 的时间就陷入闲置，双核加速比被死死压在：
$$
S = \frac{W_{\text{total}}}{\max(W_0, W_1)} = \frac{\frac{1}{2}N^2}{\frac{3}{8}N^2} = \frac{4}{3} \approx \mathbf{1.33\times} \quad (\text{而非理想 } 2\times)
$$

**修复策略**（均可将两核负载拉平至精确 $50\% : 50\%$，且与 Part A 锁外提兼容、依然保持 $i < j$ 无死锁）：
1. **交错分配（Interleaved / Cyclic Assignment）**：`for (int i = threadId; i < N; i += 2)`，Thread 0 处理偶数 `i`，Thread 1 处理奇数 `i`（零动态调度开销，实现最简）；
2. **首尾折叠配对（Folded Static Pairing）**：Thread 0 处理 $[0, N/4) \cup [3N/4, N)$，Thread 1 处理 $[N/4, 3N/4)$（既严格均衡又保留大块连续局部性）；
3. **细粒度动态任务队列 / Work-Stealing**：以小步长（如每次动态领取 64 个外层 `i`）分配，可推广到任意不均匀计算负载（详见 [L05 性能优化 I：负载均衡与工作窃取](../lec05-perfopt1/)）。

---

### 2.6 CUDA 性能全链路建模：指令周期、带宽墙与延迟隐藏（Problem 6）

`sortOfExp` 在 1 GHz、8 SM、32 宽 Warp 的 GPU 上运行，$1024^3$ 个线程批量启动，`inputExps` 取值 $1\dots 8$ 且每 8 个连续元素中至少有一个 `8`。每条指令（算术、加载、存储）占 1 周期。

#### A 问：单个 Warp 完成执行所需的总时钟周期数

1. **初始加载**：`expValue = inputExps[threadId]`（1 周期）+ `baseValue = inputValues[threadId]`（1 周期）$= \mathbf{2\text{ 周期}}$；
2. **循环体迭代与零分化陷阱**：
   - 每个 32 宽 Warp 覆盖 4 组连续的 8 元素，因此每个 Warp 内**必然至少存在 4 个线程满足 `expValue == 8`**，整个 Warp 的 `for` 循环必须跑满 **8 轮**（`i = 0..7`）；
   - **关键防坑点**：循环体内的 `if (i < 2)` 判定的是**所有线程完全同步递增的循环变量 `i`**！在 `i = 0, 1` 两轮，全部活跃线程统一执行 `result *= 2.0f`（1 周期）；在 `i = 2..7` 六轮，全部活跃线程统一执行 `result *= 4.0f`（1 周期）。**`if (i < 2)` 不会引起任何分支分化！**
   - 因此每轮仅执行 2 条算术指令（`result *= baseValue` 与 `2.0f/4.0f` 乘法），8 轮共计 $8 \times 2 = \mathbf{16\text{ 周期}}$；
3. **结果写回**：`resultValues[threadId] = result` $= \mathbf{1\text{ 周期}}$。
- **总计**：$2 + 16 + 1 = \mathbf{19\text{ 周期/Warp}}$。

#### B 问：假设 30 周期/Warp、0 延迟、32 GB/s 带宽时的瓶颈判定与等待占比

- **单 Warp 访存流量**：32 线程 $\times$（读 4 B `int` + 读 4 B `float` + 写 4 B `float`）$= 32 \times 12 = \mathbf{384\text{ B/Warp}}$；
- **8 个 SM 满速计算时的 Warp 完成率**：$8 \times \frac{10^9\text{ clk/s}}{30\text{ clk/Warp}} = \frac{8}{30} \times 10^9\text{ Warp/s}$；
- **满载所需内存带宽**：
  $$
  B_{\text{req}} = \frac{8 \times 10^9}{30} \times 384\text{ B} = \frac{3072}{30}\text{ GB/s} = \mathbf{102.4\text{ GB/s}} > 32\text{ GB/s}
  $$
- **判定与等待时间占比**：严重 **Memory-Bandwidth-Bound（带宽受限）**！核心计算利用率仅为 $\frac{32}{102.4} = \frac{5}{16} = 31.25\%$，故 GPU 等待内存的时间占比为：
  $$
  \text{Stall\%} = 1 - \frac{5}{16} = \mathbf{\frac{11}{16} = 68.75\%}
  $$

#### C 问：30 周期/Warp、无限带宽、75 周期读延迟下，消除核心停顿的最小 Warp 数

对单个 Warp 进行精确到周期的指令发射与依赖追踪：
- **Cycle 0**：发射 Load 1（`inputExps`），数据在 **Cycle 75** 就绪；
- **Cycle 1**：发射 Load 2（`inputValues`，与 Load 1 独立），数据在 **Cycle 76** 就绪；
- **Cycle 2 至 Cycle 75**：循环判定需要 `expValue`（Cycle 75 就绪），首条乘法 `result *= baseValue` 需要 `baseValue`（Cycle 76 就绪），因此该 Warp 至少陷入 **73–74 个空闲等待周期**（即便忽略 Load 2 的 1 周期差按 73 周期计，结论完全一致）；
- **Cycle 76 起**：连续执行剩余 28 周期指令（27 算术 + 1 存储），单 Warp 总生命周期跨度 $T_{\text{span}} = 30 + 74 = 104$ 周期（或按 73 计为 103 周期）。

设每 SM 驻留 $W$ 个 Warp。稳态下当某 Warp 进入 73–74 周期的访存等待窗口时，其余 $W - 1$ 个 Warp 每轮最多能向核心贡献 $(W - 1) \times 30$ 个指令发射周期：
$$
(W - 1) \times 30 \ge 74 \implies W - 1 \ge \left\lceil \frac{74}{30} \right\rceil = 3 \implies W_{\min} = \mathbf{4\text{ 个 Warp（128 个 CUDA 线程执行上下文）}}
$$
（用 Little's Law 交叉验算：$W \times 30 \ge 104 \implies W \ge \lceil 104/30 \rceil = 4$。当 $W=3$ 时，其余 2 个 Warp 仅填补 $60 < 74$ 周期，核心必然停顿；$W=4$ 时，其余 3 个 Warp 提供 $90 > 74$ 周期，核心实现 **100% 零停顿满载**。）

---

## 三、经典微架构与系统专题精讲（Practice Problems 1–14 全覆盖）

官方 WA2 练习题共 14 题（其中原版 PDF 中 `PP11A` 与 `PP3B` 重复，`PP12A/B/C` 分别与 `PP7A / PP3C / PP7B` 重复，以下已按工程专题去重并显式标注对应题号，确保 43 页原题零遗漏）。

### 3.1 指令流水线、循环展开与多线程隐藏（PP8, PP6, PP9）

在进入复杂 GPU 之前，先看最经典的 **Practice Problem 8（Cardinal 四级流水线）**——它用最简化的 4 级硬件直观揭示了 **指令级并行（ILP）、软件流水（循环展开）与硬件多线程（SMT）** 三者的等价替换关系：

![书面作业 2 Practice Problem 8 官方原图：Cardinal 处理器四级流水线（IF/D/EX/WB）执行 6 条独立指令的时序示意图](/assets/images/written_s25.png)

<details class="problem-details">
<summary>PP8（A–G）完整推演：Cardinal 四级流水线、`4/13` 易错陷阱与 4 路展开/多线程</summary>
<div class="details-body" markdown="1">

规则重申：四级流水线 `IF → D → EX → WB` 各占 1 周期，无旁路转发（若指令 B 依赖指令 A，B 必须等到 A 的 `WB` 完成后的下一周期才能启动 `IF`，即启动间隔为 4 周期）。

- **A（全独立指令吞吐量）**：流水线满载后每周期有 1 条指令退出 `WB` $\implies \mathbf{1\text{ instr/clk}}$。
- **B（全串行依赖指令吞吐量）**：每条指令必须等前一条走完 4 级后才进 `IF` $\implies \mathbf{0.25\text{ instr/clk}}$（每 4 周期完成 1 条）。
- **C（单条指令延迟）**：从 `IF` 进入到 `WB` 完成 $\implies \mathbf{4\text{ clocks}}$。
- **D（仅把 `IF` 翻倍至 2 条/周期）**：`D`、`EX`、`WB` 仍是 1 条/周期，受最慢阶段限制，最大吞吐量仍为 **$\mathbf{1\text{ instr/clk}}$**。
- **E（4 指令循环体的平均吞吐量——高频失分点！）**：
  单次迭代 `i` 内 4 条指令构成串行 RAW 链 `LD(i) → MUL(i) → ADD(i) → ST(i)`，相邻间隔 4 周期：
  - `LD(i)` 在 Clock 0 进 `IF`；`MUL(i)` 在 Clock 4；`ADD(i)` 在 Clock 8；`ST(i)` 在 Clock 12。
  - **致命细节**：下一次迭代的 **`LD(i+1)` 与 `ST(i)` 毫无数据依赖**！因此在按序发射下，`LD(i+1)` 无需等 `ST(i)` 走完 4 级，在 **Clock 13** 即可立刻进入 `IF`！
  - 故每迭代发射间隔 $= 4 + 4 + 4 + 1 = \mathbf{13\text{ clocks}}$，发射 4 条指令 $\implies$ 平均吞吐量 $= \mathbf{\frac{4}{13} \approx 0.308\text{ instr/clk}}$！（切勿误算成 $4/16 = 0.25$！）
- **F（C 伪代码改造达到 1.0 instr/clk 峰值）**：将循环 **4 路展开并按操作阶段交错排布**，使任意两条存在依赖的指令之间恰好间隔 3 条来自其他迭代的独立指令：

```cpp
for (int i = 0; i < 500000; i += 4) {
    float x1_0 = A[i],     x1_1 = A[i+1],   x1_2 = A[i+2],   x1_3 = A[i+3];   // Clock 0..3
    float x2_0 = 6 * x1_0, x2_1 = 6 * x1_1, x2_2 = 6 * x1_2, x2_3 = 6 * x1_3; // Clock 4..7 (x1_0 已 WB!)
    float x3_0 = 4 + x2_0, x3_1 = 4 + x2_1, x3_2 = 4 + x2_2, x3_3 = 4 + x2_3; // Clock 8..11
    B[i] = x3_0;           B[i+1] = x3_1;   B[i+2] = x3_2;   B[i+3] = x3_3;   // Clock 12..15
}
```

- **G（OpenMP 原代码 + 硬件多线程）**：单线程每发射 1 条指令后需空等 3 周期才能发下一条依赖指令，因此最少需要 **4 个硬件线程**轮流发射（T0, T1, T2, T3, T0, ...），即可填满全部流水线气泡达到 100% 利用率。

</div>
</details>

<details class="problem-details">
<summary>PP6（A–C）与 PP9（A–G）完整推演：批改流水线瓶颈迁移 & Kayvon 多项式处理器</summary>
<div class="details-body" markdown="1">

**Practice Problem 6（五助教批改流水线：Q1=5m, Q2=6m, Q3=15m, Q4=5m, Q5=5m）**
- **A（单份试卷延迟）**：$5 + 6 + 15 + 5 + 5 = \mathbf{36\text{ 分钟}}$。
- **B（稳态吞吐量）**：瓶颈在 Raj（Q3，15 分钟/份）$\implies 60 / 15 = \mathbf{4\text{ 份/小时}}$。
- **C（增派 Pranil 和 Drew 两人）**：两人都应去并行协助瓶颈 **Q3**（3 人批 Q3 $\implies$ 平均每 $15/3 = 5$ 分钟产出 1 份，能力升至 12 份/小时）。此时系统瓶颈迁移至 **Arden（Q2，6 分钟/份）**，新稳态吞吐量 $= 60 / 6 = \mathbf{10\text{ 份/小时}}$（若错把 1 人分给 Q3、1 人分给 Q2，则 Q3 仍需 7.5 分钟，吞吐量仅 8 份/小时，严格劣于全投 Q3！）。

**Practice Problem 9（Prof. Kayvon 多项式处理器：4 核 @ 1 GHz, 32-wide SIMD, 2 上下文/核, 512 GB/s, 95 周期读延迟）**
- **A（峰值算力）**：$4 \times 1\text{ GHz} \times 32 = \mathbf{128\text{ GFLOPS}}$。
- **B（ISPC Gang 大小）**：设为 **32**，与 32 宽 SIMD 精确对齐。
- **C（实际性能占比与根因）**：每次 32 宽迭代包含 1 次 128 B 缓存行加载（95 周期停顿）+ 5 周期算术运算，单线程周期长度 $95 + 5 = 100$ 周期。每核仅有 **2 个硬件上下文**，每 100 周期只能执行 $2 \times 5 = 10$ 周期有效计算 $\implies$ 仅达峰值的 **$\mathbf{10\%}$**！注意带宽完全不是瓶颈（即便跑满 100% 峰值，4 核每 5 ns 读写 $4 \times 256\text{ B} = 1024\text{ B}$，仅需 $204.8\text{ GB/s} < 512\text{ GB/s}$），真正瓶颈是**硬件上下文过少，无法隐藏 95 周期读延迟**。
- **D（不加核达到 100% 峰值的架构改造）**：将每核硬件执行上下文数增至至少 $\frac{95 + 5}{5} = \mathbf{20\text{ 个/核}}$（或增设硬件流式预取器，提前至少 95 周期 / 19 条缓存行发起连续预取）。验证带宽需求 $204.8\text{ GB/s} < 512\text{ GB/s}$，完全可支撑 128 GFLOPS 峰值！
- **E（第二代升级至 64 上下文/核）**：峰值算力依然是 **128 GFLOPS**（增加线程上下文不增加 ALU 数量）。
- **F（`expensive_poly` 数百次算术运算，$N = 8\times 1024$ vs $64\times 1024$）**：`elementsPerTask = 1024`，两种规模分别生成 **8 个 Task（每核 2 个）**与 **64 个 Task（每核 16 个）**。由于 `expensive_poly` 每元素执行数百周期算术运算，远远超过 95 周期读延迟，每核只需 **2 个线程**就足以 100% 掩盖访存延迟且任务数均被 4 核整除——因此**两者都能达到接近 100% 峰值利用率**！
- **G（$N = 9\times 1024$ 时的性能退化与修复）**：仅生成 **9 个 Task**，分给 4 个核心只能按 `3, 2, 2, 2` 分配，产生严重**尾部负载不均**（1 核跑 3 份，其余 3 核跑完 2 份空转，利用率上限跌至 $9 / 12 = 75\%$）。**修复**：将 `elementsPerTask` 调小（如设为 256 或 128，生成 36 或 72 个细粒度任务，均分 4 核且大幅缩小尾效应）。

</div>
</details>

---

### 3.2 Roofline 瓶颈、缓存局部性与算子融合选型（PP4A, PP5, PP7/PP12, PP13, PP14）

这一组题目集中锤炼**存储层级定量核算**，覆盖从 CPU 缓存行分块到 GPU 硬件升级 ROI 评估的完整链路：

| 题号 | 核心场景 | 关键定量结论 | 核心洞察与避坑要点 |
| :--- | :--- | :--- | :--- |
| **PP4A** | Roofline 读图求带宽 | 左侧斜坡 $20\text{ GOps/s} \div 1.0\text{ op/B} = \mathbf{20\text{ GB/s}}$ | 左斜坡受带宽线性制约，右平台（40 GOps/s）受算力封顶，脊点 $\text{AI}=2.0$ |
| **PP5A–C** | 64 B 缓存行与 2D 列分块 | A: $\mathbf{1/16}$；B: $\mathbf{0\%}$；C: 列分块 `B=1024` 访存减半 | 2D 单行占 32 KB 恰好撑满 32 KB 缓存，同时读两行致 `input[j+1]` 刚加载即被驱逐，必须沿列 `i` 做 Strip-mining |
| **PP7A / PP12A** | 绘制 2 核 4 宽 Roofline | 峰值 **8 GOps/s**，带宽 4 GB/s，脊点 **2.0 ops/B** | 关键坐标点：`(0.5, 2) → (1.0, 4) → (2.0, 8) → (4.0, 8) → (8.0, 8)` |
| **PP7B / PP12C** | 三循环融合消中间数组 | 流量 $36\text{ B} \to 12\text{ B}$，AI $1/12 \to 1/4$，加速 **$3\times$** | 仅需输出 `E`，单趟 `E[i] = (A[i]*B[i] + B[i]) - A[i]` 彻底消除 `C`、`D` 读写 |
| **PP13** | `cs149_math` 融合与选机 | 两趟融合 AI $= 7/28 = \mathbf{0.25}$；选 **Computer B（$2\times$）** | A 机（16 GFLOPS, 192 GB/s）在算力封顶；B 机（32 GFLOPS, 128 GB/s）恰居脊点满载！ |
| **PP14A–F** | PKPU2.0 GPU 6 问全解 | 512 GFLOPS；0 分化；$1/16\text{ cyc/B}$；50% 带宽受限；选 **(b) 3× BW 得 $2\times$** | 选项 (d) 64 宽 Warp 跨越 32 正 + 32 负，**反而制造 50% 分支分化** |

<details class="problem-details">
<summary>PP5C、PP13 与 PP14（A–F）完整推导与参考代码</summary>
<div class="details-body" markdown="1">

**Practice Problem 5C（32 KB 缓存下的 2D 数组列分块 Strip-mining）**
- **诊断**：单行 `input[j]` 含 $8192$ 个 `float` $= \mathbf{32\text{ KB}}$，已占满整个 32 KB 缓存。内层 `i = 0..8191` 同时读取 `input[j]` 与 `input[j+1]`（共 64 KB）并写 `output[j]`，导致 `input[j+1]` 刚读入缓存就在行尾前被 LRU 驱逐；到了下一行 `j+1` 仍需重新从主存加载，每行都被加载 2 次。
- **优化重写**：沿列维度 `i` 按块大小 `B = 1024`（每块每行仅占 4 KB，输入两行 + 输出一行共 12 KB $\ll 32\text{ KB}$）分块，使 `input[j+1][ii..ii+B-1]` 完美留在缓存供下一轮 `j+1` 直接命中，输入主存加载量减半：

```cpp
const int B = 1024; // 4 KB/行，工作集 ~12 KB << 32 KB 缓存
for (int ii = 0; ii < SIZE_2; ii += B) {
    for (int j = 0; j < SIZE_1 - 1; j++) {
        for (int i = ii; i < ii + B; i++) {
            output[j][i] = input[j+1][i] + input[j][i];
        }
    }
}
```

**Practice Problem 13（`cs149_math` 算子融合与 Computer A/B 选型）**
- 单数组 $N = 10^7$ floats $= 40\text{ MB} \gg 16\text{ MB}$ 缓存；`if (x > 10.0)` 依赖 `tmp2` 的全局均值 `x`，必须拆为两趟（多核 + SIMD 并行）：
  - **Pass 1**（融合步骤 1, 2, 3, 4）：读 `src1[i], src2[i], src3[i]`（12 B），在寄存器中计算 `t1 = s1+s2`、`t2 = t1*s3`、`t3 = t2*s1` 及线程局部累加 `localSum += t2`（共 **4 FLOPs**），仅写回 `tmp3[i]`（4 B）。总计 16 B、4 FLOPs。
  - **Pass 2**（按 `x = totalSum / N > 10.0` 分支，融合步骤 5–7 或 8–10）：读 `tmp3[i]` 与 `src1[i]`（或 `src2[i]`）（8 B），连续完成 3 次运算（**3 FLOPs**），写出 `dst[i]`（4 B）。总计 12 B、3 FLOPs。
  - **合并核算**：每元素 $4 + 3 = \mathbf{7\text{ FLOPs}}$，总流量 $16 + 12 = \mathbf{28\text{ B}}$ $\implies \text{AI} = \frac{7}{28} = \mathbf{0.25\text{ FLOPs/Byte}}$。（注：即便放弃写 `tmp3` 而在 Pass 2 重读 `src1, src2, src3` 重算，总流量仍为 $12 + (12 + 4) = 28\text{ B}$ 且多做冗余计算，严格不如写 `tmp3`。）
- **机器对比**：
  - **Computer A**（4 核 × 1 GHz × 4 宽 = 16 GFLOPS，192 GB/s）：带宽支撑上限 $= 192 \times 0.25 = 48\text{ GFLOPS} > 16\text{ GFLOPS} \implies$ **算力封顶于 16 GFLOPS**；
  - **Computer B**（4 核 × 1 GHz × 8 宽 = 32 GFLOPS，128 GB/s）：带宽支撑上限 $= 128 \times 0.25 = 32\text{ GFLOPS} = 32\text{ GFLOPS} \implies$ **恰好在脊点满载 32 GFLOPS**！
  - 结论：**选择 Computer B（端到端速度为 Computer A 的 $2\times$）**。

**Practice Problem 14（PKPU2.0 GPU 完整 6 问推导）**
- **A（峰值算力）**：$16\text{ SM} \times 1\text{ GHz} \times 32 = \mathbf{512\text{ GFLOPS}}$。
- **B（是否指令分化）**：**NO！** 输入以 32 个正数、32 个负数交替排列，恰好与 32 宽 Warp 边界严格对齐；每个 Warp 内 32 个线程要么全走 `f1`，要么全走 `f2`，**零分化**。
- **C（算术强度，按 Warp 浮点算术周期 / 字节）**：每个 Warp 执行 `2.0 * val`（1）+ `val2 > 0.0`（1）+ `f1`/`f2`（14）$= \mathbf{16\text{ cycles}}$，读写 $32 \times (4 + 4) = \mathbf{256\text{ B}}$：
  $$
  \text{AI}_{\text{warp}} = \frac{16\text{ cycles}}{256\text{ B}} = \mathbf{\frac{1}{16}\text{ cycles/byte}} \qquad (\text{等价标量 }\text{AI} = \frac{512\text{ FLOPs}}{256\text{ B}} = 2\text{ FLOPs/B})
  $$
- **D（能否隐藏 50 周期读延迟）**：**YES！** 每 SM 驻留 8 个 Warp；当 1 个 Warp 等待 50 周期读延迟时，其余 7 个 Warp 提供 $7 \times 16 = \mathbf{112\text{ cycles}} > 50\text{ cycles}$，100% 隐藏读延迟。
- **E（128 GB/s 带宽：瓶颈与利用率）**：16 SM 满载需带宽 $16\text{ Gcycles/s} \div (1/16\text{ cyc/B}) = \mathbf{256\text{ GB/s}} > 128\text{ GB/s}$（标量等价：$512\text{ GFLOPS} / 2 = 256\text{ GB/s}$）。故**带宽受限**，核心利用率 $= \frac{128}{256} = \mathbf{50\%}$。
- **F（4 选 1 硬件升级）**：
  - (a) 上下文翻倍：延迟早已被隐藏，加速 **$1\times$**；
  - **(b) 内存带宽增至 3 倍（384 GB/s）**：$384 > 256\text{ GB/s}$，彻底解除带宽瓶颈转为计算受限，利用率 $50\% \to 100\%$，获得 **$\mathbf{2\times}$ 加速比**；
  - (c) 加入可存一半数据的缓存：单趟流式读写，数据初始全在主存且无时间重用，加速 **$1\times$**；
  - (d) Warp 翻倍至 64 宽：既未解决 128 GB/s 带宽瓶颈，还让每个 64 宽 Warp 同时跨过 32 个正数与 32 个负数，**制造 50% 指令分化**！
  - 结论：选择 **(b)**，预期加速比 **$2\times$**。

</div>
</details>

---

### 3.3 数据并行去分化、运行时抽象与消息传递同步（PP1, PP2, PP3/PP11, PP4B, PP10）

<details class="problem-details">
<summary>PP1、PP2、PP3（含 PP11/PP12B）、PP4B 与 PP10 完整解答</summary>
<div class="details-body" markdown="1">

- **PP1（用 `doubleSort` + `scatter` 消除 ISPC 分支分化）**：
  构造原始索引数组 `idx = {0, 1, ..., 16*N - 1}`，调用 `doubleSort(input, idx, sortedIn, sortedIdx, 16*N)` 按像素值排序，使相同分支的数据连续成片；对 `sortedIn` 调用 `myfunction(sortedIn, sortedOut, N)`（仅在 0/1 交界处的最多 1 个 Gang 发生分化，整体趋近零分化）；最后用 `scatter(sortedOut, sortedIdx, output, 16*N)` 将输出精准还原回原始位置。
- **PP2（深度 16 满二叉树 CUDA `traverse` 是否分化？）**：
  **不会（No）！** 满二叉树所有叶节点深度严格为 16（同步结束 `while`）；`if (depth % 2 == 0)` 只依赖 Warp 内完全相同的 `depth`；题目假定 line A 三目运算符无分化。故指令级 SIMD 利用率 **100%**（与 P2B 一致，真实瓶颈在深层节点的非合并随机内存读取）。
- **PP3A（ISPC `foreach` vs Cilk `cilk_spawn` 抽象与实现对比）**：
  - **语义相似点**：二者都在编程抽象层向系统声明**迭代之间彼此独立、无先后顺序依赖**，允许并发或乱序执行。
  - **底层实现差异**：ISPC `foreach` 由编译器静态打包映射到**单线程上下文内的 SIMD 向量指令通道**（共享 PC 锁步执行）；Cilk `cilk_spawn` 由运行时动态生成细粒度任务，通过**多核 Work-Stealing 线程池**调度到不同核心的独立硬件线程上下文上异步执行。
- **PP3B / PP11A（为何 Cilk 只说“可以异步”而不强制并行？）**：
  允许运行时采用 **Work-First / 惰性任务创建（Lazy Task Creation）**：当所有工作线程都繁忙时，直接把 `cilk_spawn` 退化为零开销的普通栈上函数调用，既避免高昂的线程创建与队列入队开销，又将栈内存占用严格控制在串行上界，并天然兼容任意核心数。
- **PP3C / PP12B（32 KB LRU 缓存、4 B 行、`float A[64K]` 100% 未命中）**：
  数组占 $256\text{ KB} \gg 32\text{ KB}$（仅容 8192 个 `float`），且 4 B 缓存行无空间局部性；顺序扫描到 `A[8192]` 时 LRU 就已驱逐 `A[0]`，因此每轮外层 `reps` 再次访问时目标元素均已被驱逐，未命中率恒为 **100%**。
- **PP3D（RoboCup 机器人“Neymar”能否在 3 ms 内完成？）**：
  原机（2 GHz 单核）耗时 20 ms = 串行 **4 ms**（20%）+ 并行 **16 ms**（80%）：
  - **Processor A（64 核 @ 1 GHz，单核时钟减半 $\implies$ 耗时翻倍）**：
    $$
    T_A = 4 \times 2 + \frac{16 \times 2}{64} = 8 + 0.5 = \mathbf{8.5\text{ ms}} > 3\text{ ms}\quad (\text{失败！})
    $$
  - **Processor B（8 核 @ 4 GHz，单核时钟翻倍 $\implies$ 耗时减半）**：
    $$
    T_B = \frac{4}{2} + \frac{16 / 2}{8} = 2 + 1 = \mathbf{3.0\text{ ms}} \le 3\text{ ms}\quad (\text{成功达标！})
    $$
  - 结论：**可以，选用 Processor B**。面对 20% 串行占比，高单核主频直接砍半串行耗时，完胜盲目堆核！
- **PP4B（非阻塞 `async_send` 的竞态 Bug）**：
  **缓冲区覆写竞态（Buffer Overwrite Race）**！第一次 `async_send` 立刻返回并在后台异步读取 `mydata`，主线程未等其传输完成就执行 `update_data_2(mydata)` 覆盖了同一内存区域，导致接收方收到被破坏的混杂数据。必须使用**双缓冲**（如 `buf1` / `buf2`）或在修改前调用 `wait()` 确认首次发送完成。
- **PP10（仅用阻塞 `blockingSend` / `blockingRecv` 实现任意 $P$ 线程的 `barrier()`）**：
  采用**两阶段集中式协调协议**（Thread 0 先收齐所有到达信号再统一广播放行；切忌让所有线程同时向彼此先 `blockingSend`，在同步 Rendezvous 语义下会立刻死锁！）：

```cpp
void barrier() {
    int tid = getThreadId();
    int P   = getNumThreads();
    int dummyId, dummyVal;
    if (tid == 0) {
        // 阶段 1：收集所有其他线程的到达通知
        for (int i = 1; i < P; i++)
            blockingRecv(i, &dummyId, &dummyVal);
        // 阶段 2：全部到达后统一广播放行
        for (int i = 1; i < P; i++)
            blockingSend(i, 0, 0);
    } else {
        blockingSend(0, 0, 0);                 // 通知主节点我已到达
        blockingRecv(0, &dummyId, &dummyVal);  // 阻塞等待全局放行信号
    }
}
```

</div>
</details>

---

## 四、互动实验与工程自测思考题

### 4.1 互动实验：Amdahl 串行瓶颈与异构扩容沙盒

使用下方多核 × SIMD 联合加速沙盒，亲手复现 WA2 中的两组反直觉量化现象：
1. **复现 Problem 1A**：将可并行比例调至 `p = 93%`（逼近 $14/15 \approx 93.3\%$），分别把硬件拉到 `C = 8, W = 1` 与 `C = 64, W = 16`（理论并行度暴涨至 $1024\times$），观察实测加速比如何被 $1/(1-p) \approx 14.3\times$ 死死锁死，无法触及 $20\times$。
2. **复现 Practice Problem 3D（同频对照）**：将 `p = 80%`（20% 串行），对比 `C = 8, W = 1` 与 `C = 64, W = 1`——即便核心数暴涨 $8\times$，加速比也仅从 **$3.33\times$** 微升至 **$4.71\times$**（远低于 $5\times$ 上限），直观解释为何单核主频翻倍的 8 核处理器 B 能碾压降频的 64 核处理器 A。

<div data-widget="cs149-amdahl-simd"></div>

### 4.2 工程自测思考题

尝试脱离答案独立推演以下三道综合迁移题，检验是否真正掌握 WA2 的定量建模方法：

<details class="problem-details">
<summary>自测题 1：算子融合中的“重计算盈亏平衡点”推导（Problem 1B 进阶）</summary>
<div class="details-body" markdown="1">

**题目**：回到 Problem 1B 的硬件（10 核、峰值 $10\text{ GFLOPS}$、主存带宽 $4\text{ GB/s}$）。假设 `f1` 的计算量不再是 5 FLOPs，而是未知数 $k$ FLOPs（其余 `f2=4, max=1, /=1, f3=4` 不变）。
1. 当 $k$ 取多大范围时，“Pass 1 不写 `c[]`、Pass 2 重算 `f1 + f2`”的重计算方案依然严格快于“Pass 1 写 `c[]`、Pass 2 读 `c[]`”的标准两趟方案？
2. 当 $k$ 超过该临界阈值后，最优策略应如何切换？

**解析与推导**：
1. 分别列出两种方案两趟的总时间（单位：秒，按 $N = 10^9$ 计）：
   - **标准两趟方案**（Pass 1 流量 8 GB = 2.0 s，算力 $(k+5)$ GFLOPs = $(k+5)/10$ s；Pass 2 流量 8 GB = 2.0 s，算力 5 GFLOPs = 0.5 s）：
     $$
     T_{\text{std}}(k) = \max\!\left(2.0,\; \frac{k+5}{10}\right) + 2.0
     $$
   - **重计算两趟方案**（Pass 1 流量 4 GB = 1.0 s，算力 $(k+5)/10$ s；Pass 2 流量 8 GB = 2.0 s，算力 $(k+9)/10$ s）：
     $$
     T_{\text{remat}}(k) = \max\!\left(1.0,\; \frac{k+5}{10}\right) + \max\!\left(2.0,\; \frac{k+9}{10}\right)
     $$
   - 分段比较：
     - 当 $k \le 5$ 时：$T_{\text{remat}} = 1.0 + 2.0 = 3.0\text{ s} < T_{\text{std}} = 4.0\text{ s}$；
     - 当 $5 < k \le 11$ 时：$T_{\text{remat}} = \frac{k+5}{10} + 2.0$，始终严格小于 $T_{\text{std}} = 4.0\text{ s}$（$k=11$ 时 $T_{\text{remat}} = 3.6\text{ s}$）；
     - 当 $11 < k \le 15$ 时：$T_{\text{remat}} = \frac{k+5}{10} + \frac{k+9}{10} = \frac{2k + 14}{10}$，令其等于 $T_{\text{std}} = 4.0$：
       $$
       \frac{2k + 14}{10} = 4.0 \implies 2k = 26 \implies \mathbf{k = 13}
       $$
   - 结论：当 **$k < 13\text{ FLOPs}$** 时，重计算方案严格更快；当 $k = 13$ 时二者持平（均为 4.0 s）；一旦 **$k > 13$**，重计算反而成为算力瓶颈导致倒退！
2. **工程启示**：重计算（类似深度学习训练中的 Activation Checkpointing / FlashAttention 重算）本质上是用**空闲算力补贴紧缺带宽**；一旦算子本身变重进入 Compute-bound 区（$k > 13$），必须切回物化中间结果的标准两趟融合。

</div>
</details>

<details class="problem-details">
<summary>自测题 2：在 Problem 5A 中如果同时采用交错分配（Cyclic）与锁外提，还会保持无死锁吗？</summary>
<div class="details-body" markdown="1">

**题目**：在 Problem 5 中，某工程师同时采纳了 Part A 的优化（把 `lock(particles[i].l)` 提到内层 `j` 循环之外）和 Part B 的优化（将双核任务分配改为交错分配：Thread 0 处理偶数 `i`，Thread 1 处理奇数 `i`）。请问合并后的程序是否存在死锁风险？与原本的连续切分相比，锁争用特性发生了什么变化？

**解析与推导**：
1. **死锁判定：依然严格无死锁！** 无论外层 `i` 如何分配给线程，内层循环依然是 `for (int j = i + 1; j < N; j++)`。因此任何线程在持有 `particles[i].l` 的同时去申请第二把锁 `particles[j].l` 时，锁编号严格满足 $i < j$ 的全局偏序，循环等待依然不可能形成。
2. **争用特性变化（关键工程权衡）**：
   - 在原连续切分下，Thread 1 的 $j > i \ge N/2$，完全不碰 Thread 0 的外层锁 $[0, N/2)$；
   - 改为交错分配后，当 Thread 0 正在处理偶数 `i = 0`（长时间持有 `particles[0].l`）且 Thread 1 处理奇数 `i = 1`（长时间持有 `particles[1].l`）时，Thread 0 的内层循环第一步 `j = 1` 就会立刻撞上 Thread 1 持有的 `particles[1].l` 并被**阻塞整整一轮 `i = 1` 的内层循环**！
   - **更优工程解**：不要在持有 `particles[i].l` 期间做整个 `j` 循环；只需引入一个**局部寄存器累加器** `float force_i = 0.0f` 累计所有 `i` 的受力，内层只对 `j` 加锁（或彻底改用无锁的私有力数组 `local_forces[tid][N]` + 单 `barrier()` 归约，彻底消除全部 $N^2$ 次锁！）。这也是为什么 Problem 5A 刻意限制“不许增加额外变量”。

</div>
</details>

<details class="problem-details">
<summary>自测题 3：当 GPU 读延迟翻倍但核内算术指令同时支持双发射时，最小 Warp 数如何变化？</summary>
<div class="details-body" markdown="1">

**题目**：参考 Problem 6C（原设定：单 Warp 共 30 周期指令 = 2 Load + 27 算术 + 1 Store，每周期发射 1 条指令，读延迟 75 周期，无限带宽，算出 $W_{\min} = 4$ 个 Warp）。现在硬件架构升级：每 SM 每周期可发射 **2 条**同 Warp 独立指令，但片外显存读延迟翻倍至 **150 周期**（假设 `sortOfExp` 展开后指令总周期减半为 15 周期 = 1 周期双发射 2 Load + 14 周期算术与存储）。求新的最小驻留 Warp 数 $W_{\min}$。

**解析与推导**：
- Cycle 0：Warp 0 单周期双发射两个独立 Load，数据在 **Cycle 150** 就绪；
- Cycle 1 至 Cycle 149：Warp 0 陷入 **$L_{\text{stall}} = 149$ 周期** 的停顿窗口；
- 单个 Warp 每轮占用核心执行周期为 $T_{\text{exec}} = 1 + 14 = 15$ 周期（总生命周期跨度 $15 + 149 = 164$ 周期）。
- 代入延迟隐藏公式：
  $$
  (W - 1) \times 15 \ge 149 \implies W - 1 \ge \left\lceil \frac{149}{15} \right\rceil = 10 \implies W_{\min} = \mathbf{11\text{ 个 Warp（352 个 CUDA 线程执行上下文）}}
  $$
- **体系结构洞察**：随着单核发射宽度翻倍（执行速度加快 $2\times$）叠加主存延迟翻倍（等待时间拉长 $2\times$），隐藏延迟所需的并发 Warp 数暴涨了近 **$3\times$**（$4 \to 11$）！这正是现代 GPU（如 NVIDIA Hopper / Blackwell）每 SM 必须配备高达 64 个 Warp 并发容量与巨型寄存器文件的物理根源（详见 [L07 GPU 架构与 CUDA](../lec07-gpuarch/)）。

</div>
</details>

<div class="next-section" markdown="1">

攻克 WA2 的通用多核与 GPU 定量建模后，下一步进入专用硬件与片上存储优化的主战场：[书面作业 3（WA3）：专用硬件局部性、Line Buffer 与 Meta-Pipelining（精学版）→](../written3/)；若需回顾底层原理，可随时返回 [L06 性能优化 II：局部性](../lec06-perfopt2/)、[L07 GPU 架构与 CUDA](../lec07-gpuarch/) 与 [L08 数据并行与 Scan 原语](../lec08-dataparallel/)。

</div>
