在 [Lecture 14（缓存一致性协议）](../lec14-coherence/) 中，我们剖析了多核处理器为对抗主存延迟而引入的**私有缓存数据复制**机制。进入 **Stanford CS149 Lecture 15: Memory Coherency and Consistency**，视角将完成一次关键跃升：除了数据复制引发的**缓存一致性**（Cache Coherence）及其程序员性能代价（AMAT 退化与伪共享），现代硬件与编译器为了隐藏百余周期的访存延迟，还引入了另一类更深邃的优化——**访存指令重排**（Memory Reordering），从而引出**内存一致性模型**（Memory Consistency Models）与语言级 **SC-for-DRF** 契约。本精学导读将以第一性原理打通“MESI/目录一致性收官 → AMAT 与伪共享量化 → SC 环路证明 → FIFO Store Buffer 逐周期追踪 → TSO/PC/PSO/ARM 弱序谱系 → C++11 内存序硬件映射”的完整软硬件全链路。

---

## 一、核心脉络与直觉建立：单地址一致性与跨地址内存模型

### 1.1 两条绝对正交的硬件轴线：Coherence vs. Consistency

理解 Lecture 15 的首要前提，是彻底区分两个在中文语境下极易混淆、但在体系结构中**完全正交**的概念（Slides 22–26, 46）：

1. **缓存一致性**（Cache Coherence）只管**单个内存地址** $X$：
   它的存在完全是因为硬件采用了**在多个处理器私有缓存中复制数据**这一性能优化。一致性协议的唯一目标，是让整个多核存储系统对外表现得**仿佛根本不存在缓存**——就像单核缓存对单线程透明一样。如果一台多核机器没有私有缓存，就根本不存在缓存一致性问题。
2. **内存一致性**（Memory Consistency）专管**跨多个不同地址**（如地址 $X$ 与地址 $Y$）的读写相对可见顺序：
   缓存一致性仅保证对地址 $X$ 的写操作“终将”按单一序列传播给其他处理器，但**不规定对 $X$ 的写入相对于对其他地址 $Y$ 的读写何时可见**。内存一致性问题根源于硬件（写缓冲区、乱序执行引擎）与编译器为隐藏访存延迟而实施的**访存操作重排**。**即便一台并行机器彻底取消所有缓存**，只要允许重排不同地址的 Load/Store，内存一致性问题依然完整存在。

| 对比维度 | 缓存一致性（Cache Coherence） | 内存一致性（Memory Consistency） |
| :--- | :--- | :--- |
| **约束作用域** | **单一内存地址** $X$ 上所有核的读写序列 | **多个不同地址**（$X, Y, \dots$）之间的跨线程相对可见顺序 |
| **物理/微架构根源** | 私有 L1/L2 缓存的**数据复制**（Data Replication） | 写缓冲区、乱序执行与编译优化引发的**指令重排**（Reordering） |
| **若系统完全无缓存** | 问题彻底消失，无需一致性协议 | **问题依然存在**，仍必须定义内存一致性模型 |
| **核心正确性契约** | 单写多读（SWMR）不变量 + 数据值（写序列化）不变量 | 四类程序序约束的取舍（SC / TSO / PC / PSO / 弱序）+ SC-for-DRF |
| **典型硬件落地** | MSI / MESI 监听协议、包容式 L3 目录协议 | FIFO Store Buffer、Memory Fence、ARMv8 `LDAR`/`STLR` |

<div class="intuition-box" markdown="1">
<div class="box-label">第一性原理直觉 · 谁必须真正理解内存一致性？（Slides 23, 26）</div>

Lecture 15 给出了极其务实的工程定位：现代多处理器会以反直觉甚至“诡异”的方式重排访存操作，而且这是换取性能的刚需。普通应用开发者之所以很少撞见这些幽灵现象，是因为他们通过标准锁、条件变量与屏障编写**无数据竞争程序**，将复杂性全部封装进了同步库。但只要你涉足以下三类系统工程岗位，就必须透彻掌握内存一致性：

1. **编写并发同步原语库**（自旋锁、读写锁、屏障、原子通道）；
2. **操作系统内核、虚拟机监控器与设备驱动开发**；
3. **设计与验证无锁并发数据结构**（参见下一讲 [Lecture 16（细粒度同步与无锁结构）](../lec16-finegrained/)）。

</div>

### 1.2 从微架构到语言契约的全栈知识图谱

本讲上承硬件缓存协议，下启同步库与无锁数据结构，将整个共享内存并发栈收束到同一张坐标系中：

```text
  [ 应用层程序 ] ──────── 无数据竞争 (DRF) ─────────▶ 享有严格顺序一致 (SC) 语义
        │
        ▼  语言级内存模型契约 (C11 / C++11 / Java 5：禁止破坏同步语义的编译器重排)
  [ 同步库与原语层 ] ──── 互斥锁 / 屏障 / std::atomic (acquire, release, seq_cst)
        │
        ▼  ISA 同步屏障指令 (x86: MFENCE / LOCK; ARMv8: DMB / LDAR / STLR)
  [ 硬件微架构层 ]
    ├── 正交轴 A（数据复制 → 单地址 Coherence）
    │     └── 私有 L1/L2 Cache ──▶ MSI / MESI / Core i7 目录 ──▶ AMAT 退化与伪共享治理
    └── 正交轴 B（指令重排 → 跨地址 Consistency）
          └── FIFO Store Buffer + OoO 流水线 ──▶ SC / TSO / PC / PSO / WO-RC 内存模型
```

---

## 二、关键机制、数学推导与代码剖析

### 2.1 缓存一致性闭环：MSI → MESI、目录扩展与程序员性能契约

本讲前半段（Slides 3–20）从协议不变量收束到程序员必须直面的性能现实。首先重申一条反直觉铁律（Slide 3）：在写回缓存多核系统中，当 P1 写入 `X = 1`、P3 写入 `X = 2`、P2 命中本地旧值 `0`，最后 P1 驱逐 `X` 将过期值 `1` 覆写主存时，**给代码加互斥锁根本无法修复该错误**——锁只能保证时间上的互斥执行，无法作废 P2 私有缓存中的陈旧副本，也无法阻止 P1 的过期脏行回写。

#### 1. 双不变量、MESI 静默升级与 Core i7 包容式 L3 目录

缓存一致性要求对任意单地址 $X$ 存在与各核程序序兼容的假想串行序（Slide 4），硬件通过两条实时不变量落地（Slide 8）：**单写多读不变量**（SWMR：任意时刻至多一个核处于独占可写 `M` 态，或若干核共享只读 `S` 态）与**数据值不变量**（写序列化：总线或目录串行化所有事务，`M` 态核负责在读/写请求时交出最新脏数据）。

- **为什么 MSI 必须升级到 MESI？**（Slides 5–10）
  在基础 **MSI** 写回失效协议下，即使是**完全无共享的单线程**执行一次常见的“先读后写”（如 `x++`），也必须经历两次昂贵的互连总线事务：先发 `BusRd` 将缓存行从 `I` 态拉入 `S` 态，紧接着写入时再发 `BusRdX` 将行从 `S` 态升级到 `M` 态。**MESI** 协议引入了第四种状态 **`E`**（Exclusive Clean，独占干净）：当某核冷读且总线上**没有其他缓存声明共享**时，缓存行直接进入 `E` 态——这把**独占权**与**脏所有权**彻底解耦（主存仍为最新）。此后该核若发起写入，直接执行 **`E → M` 静默升级**，**零总线事务**。
- **为什么监听总线无法扩展，以及 Intel Core i7 的目录落地**（Slides 11–12）：
  监听协议要求每次一致性事件都向全芯片广播，核心数增加后互连带宽与远端标签查表干扰呈 $O(P)$ 恶化。**目录协议**（Directory Coherence）将每条缓存行的共享位向量集中登记于目录中，通过**点对点消息**仅通知真正持有该行副本的核心，并由**目录本身取代总线成为全局串行化点**。
  在 **Intel Core i7** 架构中（Slide 12），4 个核心并非挂接共享总线，而是通过**环形互连**（Ring Interconnect）连接分布式共享 **L3 缓存**（每核 1 Bank）。因为 L3 是**包容式缓存**（Inclusive Cache，任何驻留于私有 L2 的行必然同时存在于 L3），L3 的标签阵列天然充当全局目录（规模为 $P = 4$ 核、$M$ 条 L3 缓存行），精准追踪哪些 L2 持有副本，彻底避免无意义的广播失效。

#### 2. 多核 AMAT 退化定量模型与 PMU 性能剖面

对软件工程师而言，一致性协议的硬件通信开销最终直接折算为**平均访存时间**（Average Memory Access Time, AMAT）的剧烈抬头（Slide 14）：

$$
\text{AMAT} = \sum_{i=0}^{n} f_i \times L_i, \qquad \text{AMAT}_{\text{Multiprocessor}} > \text{AMAT}_{\text{Uniprocessor}}
$$

观察 Lecture 15 给出的 **Intel Core i7 Xeon 5500** 实测延迟阶梯，可以看到跨核通信与 NUMA 跃迁的惊人数量级断层：

| 数据物理来源 | 典型访问延迟（周期 / 时间） | 相对 L1 命中的放大倍数 | 一致性 / 架构归因 |
| :--- | :---: | :---: | :--- |
| **本地 L1 Cache 命中** | $\sim 4\text{ cycles}$ | $1\times$ | 核内私有 SRAM，零一致性流量 |
| **本地 L2 Cache 命中** | $\sim 10\text{ cycles}$ | $2.5\times$ | 核内私有统一缓存 |
| **共享 L3 命中（未共享行）** | $\sim 40\text{ cycles}$ | $10\times$ | 核外环形互连访问，无远端核干扰 |
| **共享 L3 命中（他核 `S` 态共享）** | $\sim 65\text{ cycles}$ | $16.3\times$ | 需穿透共享目录校验副本状态 |
| **共享 L3 命中（他核 `M` 态脏行）** | $\sim 75\text{ cycles}$ | $18.8\times$ | 触发远端核 `HITM` 脏行转发与降级 |
| **本地节点 DRAM** | $\sim 30\text{ ns}$ ($\sim 120\text{ cycles}$) | $30\times$ | 本插槽内存控制器主存访问 |
| **远端 NUMA 节点 DRAM** | $\sim 100\text{ ns}$ ($\sim 400\text{ cycles}$) | $100\times$ | 跨插槽互连访问远端主存 |

<div class="formula-card" markdown="1">
<div class="box-label">定量警示 · 为什么“仅 2% 的通信缺失”就能让整机访存延迟翻倍？</div>

设单核理想执行下 $99\%$ 访存命中 L1（$4\text{ cycles}$），$1\%$ 命中 L2（$10\text{ cycles}$）：

$$
\text{AMAT}_{\text{uni}} = 0.99 \times 4 + 0.01 \times 10 = 4.06\text{ cycles}
$$

若多线程版本仅仅引入 $1\%$ 的跨核 `M` 态脏行转发（$75\text{ cycles}$）与 $1\%$ 的远端 NUMA 缺失（$400\text{ cycles}$），其余 $98\%$ 依然完美命中 L1：

$$
\text{AMAT}_{\text{mp}} = 0.98 \times 4 + 0.01 \times 75 + 0.01 \times 400 = 8.67\text{ cycles}
$$

哪怕只有 **$2\%$** 的高延迟跨核/远端缺失，也直接将全局平均访存时间拉高至 **$2.14\times$**！因此 Slide 15 强调，多核调优绝不可凭直觉猜测，必须依赖基于硬件 PMU 的剖面工具（如 **Intel VTune** 的 Memory Access Analysis 与 **Apple Xcode Instruments**）定位 L2/L3 缺失与跨核远程访存热点。

</div>

![Slide 15 精读：Apple Xcode Instruments 与 Intel VTune Profiler 的多核缓存与内存访问剖面——工程排障时应直接量化 Memory Bound 拆解（L1/L2/L3/Local DRAM/Remote DRAM）及热点函数的缓存缺失率](/assets/images/sync_consistency_s15.png)

#### 3. 伪共享源码实测与缓存行尺寸权衡

**伪共享**（False Sharing，Slides 16–18）是缓存一致性给程序员设下的头号隐蔽陷阱：两个核心读写**完全不同的逻辑地址**，但因地址间距小于缓存行宽度（通常 $64\text{ B}$）而落入**同一条缓存行**。由于一致性协议以整行为粒度授予写权，该缓存行在核心间高频乒乓弹跳（Ping-Pong），产生大量本不存在的**人为通信**（Artifactual Communication）。

对照 Slide 17 的官方 `pthread` 实验源码（4 核处理器运行 8 线程，各线程循环自增自己的计数器）：

```cpp
// 工作线程：高频原地递增各自独立的计数器（逻辑上零共享）
void* worker(void* arg) {
    volatile int* counter = (int*)arg;
    for (int i = 0; i < MANY_ITERATIONS; i++)
        (*counter)++;
    return NULL;
}

// [反例 test1] 紧凑数组：counter[0..15] 共 64 B 全部挤在同一条缓存行内！
// 4 核 8 线程实测耗时：14.2 秒（高频 BusRdX + 缓存行乒乓失效风暴）
void test1(int num_threads) {
    pthread_t threads[MAX_THREADS];
    int counter[MAX_THREADS];
    for (int i = 0; i < num_threads; i++)
        pthread_create(&threads[i], NULL, &worker, &counter[i]);
    for (int i = 0; i < num_threads; i++)
        pthread_join(threads[i], NULL);
}

// [正例 test2] 按缓存行填充隔离：每个线程独占一条 64 B 缓存行，持续保持本地 M 态 4 周期命中
// 4 核 8 线程实测耗时：4.7 秒（零同步改动即获 3.02x 加速！）
struct padded_t {
    int counter;
    char padding[CACHE_LINE_SIZE - sizeof(int)];
};

void test2(int num_threads) {
    pthread_t threads[MAX_THREADS];
    padded_t counter[MAX_THREADS];
    for (int i = 0; i < num_threads; i++)
        pthread_create(&threads[i], NULL, &worker, &(counter[i].counter));
    for (int i = 0; i < num_threads; i++)
        pthread_join(threads[i], NULL);
}
```

进一步追问：既然 $64\text{ B}$ 缓存行会引发伪共享，为什么硬件不把缓存行缩回 $4\text{ B}$ 或 $8\text{ B}$？Slide 19 给出的 1 MB 缓存模拟（Culler, Singh & Gupta）揭示了**空间局部性预取收益**与**伪共享膨胀惩罚**之间的经典帕累托权衡：

![Slide 19 精读：1 MB 缓存下缓存行尺寸（8B–256B）对四类并行应用缺失率的拆解——Ocean Sim 规则网格访问受益于宽行空间局部性，缺失率单调骤降；而 Radix Sort 在 64B 处达到极小值，行宽增至 128B/256B 后浅灰色的 False Sharing 缺失急剧爆发反噬收益](/assets/images/sync_consistency_s19.png)

- **规则流式访问**（如 `Ocean Sim`、`Barnes-Hut`）：加大行宽能摊薄冷缺失与容量缺失，空间局部性收益占主导；
- **细粒度散射写**（如 `Radix Sort` 桶统计）：行宽超过 $64\text{ B}$ 后，单行容纳过多无关线程的写目标，**False Sharing** 缺失急剧恶化并推高总缺失率。现代通用 CPU 普遍锁定 $64\text{ B}$ 缓存行，正是跨工作负载折中后的工程甜点。

---

### 2.2 顺序一致性（SC）与 Happens-Before 有向图环路证明

正式进入内存一致性模型（Slides 27–36）。任意单线程程序都规定了一条访存指令序列，称为**程序序**（Program Order）。任意两条相邻访存操作按读写类型可穷举为**四类定序约束**（Slide 27）：

- **$W_X \to R_Y$**：对 $X$ 的写必须先提交（结果全局可见），随后对 $Y$ 的读才可生效；
- **$R_X \to R_Y$**：对 $X$ 的读必须先完成，随后对 $Y$ 的读才可生效；
- **$R_X \to W_Y$**：对 $X$ 的读必须先完成，随后对 $Y$ 的写才可提交；
- **$W_X \to W_Y$**：对 $X$ 的写必须先提交，随后对 $Y$ 的写才可提交。

#### 1. Lamport 顺序一致性与随机开关隐喻

**顺序一致性**（Sequential Consistency, SC，Leslie Lamport 1976 / 2013 图灵奖，Slide 30）是程序员最直觉的多核内存模型：所有处理器的全部访存操作在结果上等价于**按某一个全局串行顺序**操作单一共享内存，且每个处理器自身的操作严格保持程序序——也就是说，SC 强制维护上述**全部四类定序约束**。

最直观的物理模型是 **随机开关隐喻**（Switch Metaphor，Slides 31–36）：

```text
   Core 0 (程序序)     Core 1 (程序序)     Core 2 (程序序)     Core 3 (程序序)
    (1) A = 1           (3) B = 1               ...                 ...
    (2) r1 = B          (4) r2 = A
        │                   │                    │                   │
        └─────────┬─────────┴──────────┬─────────┴─────────┬─────────┘
                  ▼                    ▼                   ▼
                       [  随机单刀多掷开关 (每次只选 1 个核)  ]
                                        │ 原子完成单条 Load/Store 后再切换
                                        ▼
                            [  单一全局共享内存 (A, B)  ]
```

#### 2. 反证法与 Happens-Before 环路判定（Dekker / Store Buffering Litmus Test）

考察经典的 **Store Buffering（SB / Dekker）** 试金石测试（Slides 28–29，初始主存 `A = 0, B = 0`）：

```text
Initially A = 0, B = 0

Core 0                 Core 1
(1) A = 1              (3) B = 1
(2) r1 = B             (4) r2 = A
```

**定理**：在严格 SC 模型下，执行结束时绝不可能观测到 `r1 == 0 && r2 == 0`。

**证明（Happens-Before 有向图反证法）**：
假设存在一个合法的 SC 全局全序 $\prec$ 产生 `r1 = 0, r2 = 0`：
1. 由 Core 0 程序序（Program Order, `po`），必有 $(1)\; A = 1 \prec (2)\; r_1 = B$；
2. 由 Core 1 程序序（`po`），必有 $(3)\; B = 1 \prec (4)\; r_2 = A$；
3. 因为 $(2)$ 读到了 `B` 的初始值 `0` 而非 `1`，在单一全序中该读必须早于写 `B = 1`（From-Read 边 `fr`），故 $(2)\; r_1 = B \prec (3)\; B = 1$；
4. 同理，因为 $(4)$ 读到了 `A` 的初始值 `0`，必有 $(4)\; r_2 = A \prec (1)\; A = 1$。

合并四条严格偏序边，构成封闭有向环：

$$
(1) \xrightarrow{\text{po}} (2) \xrightarrow{\text{fr}} (3) \xrightarrow{\text{po}} (4) \xrightarrow{\text{fr}} (1)
$$

有向环意味着事件 $(1)$ 必须发生在自身之前，违背全序的反自反性！故 SC 下 `(r1 = 0, r2 = 0)` 绝对不可达。

<div class="formula-card" markdown="1">
<div class="box-label">Slide 29 精密辨析 · 为什么 Slide 29 说程序既不能打印 "00" 也不能打印 "10"？</div>

许多读者第一次看 Slide 29 时会产生疑惑：如果 Core 0 先完整跑完 `(1) A = 1; (2) r1 = B`，再由 Core 1 跑完 `(3) B = 1; (4) r2 = A`，那么 `r1 = 0, r2 = 1`；反之如果 Core 1 先跑完，则是 `r1 = 1, r2 = 0`——为什么幻灯片却断定 **“The program should not print `00` or `10`”**？

关键在于 Slide 28–29 写的不是把结果存入各自寄存器 `(r1, r2)`，而是向**同一个共享控制台输出流**执行 `(2) print B` 与 `(4) print A`！控制台打印出的两个字符是**按实际打印时间先后排列**的（第一字符 = 先打印者输出，第二字符 = 后打印者输出）：
- 欲在屏幕上看到 `"10"`，意味着**先打印的线程输出了 `1`**，而**后打印的线程输出了 `0`**；
- 不失一般性，设 Core 0 的 `(2) print B` 先打印出 `1`。读到新值 `1` 推出 `(3) B = 1 ≺ (2) print B`；控制台输出先后推出 `(2) print B ≺ (4) print A`；结合 Core 0 程序序 `(1) A = 1 ≺ (2) print B`，由传递性必有 `(1) A = 1 ≺ (4) print A`！因此后打印的 `(4) print A` 只能看到 `A = 1` 并打印 `1`，绝无可能打印 `0`。对称地，若 Core 1 先打印 `1`，Core 0 也必然打印 `1`。
- **结论**：对于共享输出流，两个线程任意交错在 SC 下只可能打印出 **`"01"`** 或 **`"11"`**，**`"00"` 与 `"10"` 均因环路矛盾而不可达**！

</div>

---

### 2.3 放松一致性的微架构根源：FIFO Store Buffer 与写延迟隐藏

既然 SC 如此清晰优雅，为什么几乎所有商用处理器（x86、ARM、RISC-V）都放弃了硬件默认 SC？答案直指微架构经济学（Slides 37–42）：

在多核缓存一致性系统中，执行一条 Store 指令（如 `A = 1`）绝不是 1 个周期就能完成的廉价操作——如果 `A` 缺失或处于 `S` 态，核心必须等待 `BusRdX` 赢得互连仲裁、失效所有远端副本乃至访问主存，耗时可达**上百个周期**（Slide 39）。在严格 SC 下，紧随其后的无冲突读指令 `r1 = B` 即使在本地 L1 命中，也必须傻等 `A = 1` 全局提交后才能发射！

#### 1. 硬件破局：私有 FIFO Store Buffer 与本地存储转发

为隐藏漫长的写延迟，现代处理器在每个核心的流水线与 L1 缓存之间插入了私有的 **FIFO Store Buffer**（写缓冲区，Slides 40–41）：
- 当核心执行 Store 时，只需将 `(地址, 新值)` 压入本地 Store Buffer 即可**立刻退休该指令**并继续执行后续 Load，而 Store Buffer 在后台按 FIFO 顺序异步向 L1 缓存与一致性互连排空；
- 为保证**单线程语义正确性**，后续 Load 会先检索本地 Store Buffer（称为 **Store Forwarding** / 本地存储转发）：若地址命中（如先写 `A = 1` 再读 `A`），直接从缓冲读取最新值 `1`；若地址未命中（如先写 `A = 1` 再读不同地址 `B`），则**直接绕过 Store Buffer 读取 L1 缓存**！

```text
  ┌──────────────────────────┐                ┌──────────────────────────┐
  │          Core 0          │                │          Core 1          │
  │  (1) A = 1   (2) r1 = B  │                │  (3) B = 1   (4) r2 = A  │
  └─────┬──────────────┬─────┘                └─────┬──────────────┬─────┘
        │ Store A=1    │ Load B                     │ Store B=1    │ Load A
        ▼              │ (查 SB0 未命中 B，         ▼              │ (查 SB1 未命中 A，
  ┌──────────────┐     │  直接绕过 SB0 读 L1!) ┌──────────────┐     │  直接绕过 SB1 读 L1!)
  │ FIFO Store   │     │                      │ FIFO Store   │     │
  │ Buffer 0     │     │                      │ Buffer 1     │     │
  │ [ A ← 1 ]    │     │                      │ [ B ← 1 ]    │     │
  └──────┬───────┘     │                      └──────┬───────┘     │
         │ 异步排空    ▼                             │ 异步排空    ▼
  ┌──────────────────────────┐                ┌──────────────────────────┐
  │ Core 0 L1 Cache (MESI)   │                │ Core 1 L1 Cache (MESI)   │
  │  A=0 (S), B=0 (S)        │                │  A=0 (S), B=0 (S)        │
  └────────────┬─────────────┘                └────────────┬─────────────┘
               └──────────────▶ 一致性互连 / L3 ◀──────────┘
```

#### 2. 周期级硬件追踪：MESI 完好无损下如何必然跑出 `r1 = 0, r2 = 0`

假设初始 `A = 0, B = 0` 均以 `S` 态驻留在双核 L1 中，逐周期追踪如下：

| 周期 | Core 0 动作 | Core 1 动作 | Store Buffer 0 | Store Buffer 1 | 全局一致性缓存视图 `(A, B)` |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **T1** | 执行 `A = 1`：写入 `SB0`，后台发起 `BusRdX(A)` | 执行 `B = 1`：写入 `SB1`，后台发起 `BusRdX(B)` | `[A ← 1]` | `[B ← 1]` | `(0, 0)` |
| **T2** | 不等 `BusRdX(A)` 完成，执行 `r1 = B`：查 `SB0` 无 `B`，直接命中 L1 读得 **`r1 = 0`** | 不等 `BusRdX(B)` 完成，执行 `r2 = A`：查 `SB1` 无 `A`，直接命中 L1 读得 **`r2 = 0`** | `[A ← 1]` | `[B ← 1]` | `(0, 0)` |
| **T3** | `BusRdX(A)` 完成，`SB0` 排空提交 `A ← 1` 至 L1（作废 Core 1 的 `A`） | `BusRdX(B)` 完成，`SB1` 排空提交 `B ← 1` 至 L1（作废 Core 0 的 `B`） | 空 | 空 | `(1, 1)` |

**核心洞见**：整个 T1–T3 过程中，**MESI 缓存一致性协议没有违背任何一条规则**；但因为两个核心的读操作合法地越过了各自写缓冲区中尚未全局提交的写操作（打破了 $W_A \to R_B$ 与 $W_B \to R_A$），程序最终稳健地观测到了 SC 下不可能出现的 **`r1 = 0, r2 = 0`**！

Slide 42 的真实微架构仿真数据直接解释了为什么所有现代 CPU（Intel x86、ARM、RISC-V）都不惜引入更弱的内存模型来换取写缓冲区：

![Slide 42 精读：写缓冲区性能收益对比——在 Base 严格 SC 基线下每次写均需停顿等待全局完成，灰色 Write 停顿占据可观比重；放开 W→R 约束引入写缓冲区后，写停顿几乎彻底消失，端到端执行时间显著压缩](/assets/images/sync_consistency_s42.png)

---

### 2.4 松弛内存模型全谱系：TSO、PC、PSO 与弱序模型（WO / RC / ARM）

松弛内存一致性模型的本质，就是**选择性地放开四类定序约束中的某几条**，以换取更大的硬件并行重叠空间（Slides 43–51）：

| 内存一致性模型 | 放开 $W_X \to R_Y$ | 放开 $W_X \to W_Y$ | 放开 $R_X \to R_Y$ | 放开 $R_X \to W_Y$ | 读自身写转发 | 非写者多拷贝原子性 | 典型硬件架构 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **SC**（顺序一致） | 否 | 否 | 否 | 否 | — | 是 | 理论理想模型 |
| **TSO**（全存储序） | **是** | 否（严格 FIFO SB） | 否 | 否 | 是 | **是** | **Intel x86 / x86-64**、SPARC TSO |
| **PC**（处理器一致） | **是** | 否 | 否 | 否 | 是 | **否** | 早期多端口共享存储变体 |
| **PSO**（部分存储序） | **是** | **是**（非 FIFO SB） | 否 | 否 | 是 | 是 | SPARC PSO |
| **WO / RC / 弱序** | **是** | **是** | **是** | **是** | 是 | 依架构（ARMv8.2+ 为是） | **ARMv7/v8、RISC-V RVWMO、POWER** |

#### 架构演进中的三大关键分水岭

1. **TSO vs. PC 的微妙差别**（Slide 45）：
   两者都仅放开 $W_X \to R_Y$ 且严格保持同线程 $W_X \to W_Y$（同核写入不重排）。区别在于**写原子性**：在 **TSO** 下，除写者自己可通过本地 Store Buffer 抢先读到新值外，**任何其他核心都不能在该写入对全系统所有核心可见之前读到新值**；而在 **PC** 下，其他核心可以在该写入尚未传播至全系统时就读到新值（例如不同核共享部分缓存层级时），导致不同观察者对两个独立写入的先后顺序产生分歧。
2. **PSO 放开 $W_X \to W_Y$ 如何击穿标志位同步（Message Passing）**（Slides 47–48）：
   若硬件允许写缓冲区打破 FIFO 顺序——例如当 `A = 1` 遭遇缓存缺失而紧随其后的 `flag = 1` 命中本地 `M` 态缓存行时，硬件让 `flag = 1` 优先刷入共享存储——就会击穿最常见的生产者-消费者标志同步代码：
   ```cpp
   // Initially: A = 0, flag = 0
   // Thread 1 (Core 0)            // Thread 2 (Core 1)
   A = 1;                          while (flag == 0) {}
   flag = 1;                       print(A);   // 在 PSO 下可能打印 0！
   ```
   在 x86 TSO 上（暂不考虑编译器重排），因 FIFO Store Buffer 保证 $W_A \to W_{\text{flag}}$ 且禁止 $R_{\text{flag}} \to R_A$，硬件确保打印 `1`；但在 **PSO** 下，`flag = 1` 可能先于 `A = 1` 对 Core 1 可见，导致打印旧值 `0`。
3. **WO / RC（ARMv8 / RISC-V）放开全部四类重排**（Slides 48–49）：
   为了给乱序超标量核心释放最大并行度（**尽早发射读、尽晚提交写**），弱序架构同时允许 $R_X \to R_Y$ 与 $R_X \to W_Y$ 重排。在上述 Message Passing 中，即使 Thread 1 的写入有序，Thread 2 的乱序引擎也可能投机地把 `load A` 提前到 `while (flag == 0)` 之前执行，同样读到旧值 `0`！请注意：**所有四类重排在单线程程序视角下都是完全合法的等价优化**（Slide 48），只在多核共享内存通信时才暴露出语义裂缝。

#### 硬件内存屏障（Memory Fence）的救赎

为了在需要严格序的关键节点“锁死”重排，每套指令集都提供了昂贵但可靠的**内存屏障**指令（Slides 50–51）：屏障保证**其前所有指定类型的访存操作全部全局完成，其后任何访存操作方能开始**。

- **x86-64**：提供 `_mm_lfence()`（Load Fence）、`_mm_sfence()`（Store Fence）与 **`_mm_mfence()`**（Full Memory Fence，强制排空本地 FIFO Store Buffer 并阻塞后续读写，彻底修复 Dekker 测试）。此外，带 `LOCK` 前缀的原子指令（如 `LOCK CMPXCHG`、`LOCK XADD`）与 `XCHG` 在硬件上隐含完整的 `MFENCE` 语义。
- **ARMv8 (AArch64)**：提供显式全局屏障 `DMB ISH`（全屏障）、`DMB ISHLD`（读屏障）、`DMB ISHST`（写屏障），并专门引入了更高效的单向半屏障指令 **`LDAR`**（Load-Acquire）与 **`STLR`**（Store-Release）以精准匹配现代编程语言内存模型。

---

### 2.5 编译器重排、数据竞争与 SC-for-DRF 语言契约

硬件内存模型只是故事的一半。即便你拥有一台严格顺序一致（SC）的理想硬件，**现代优化编译器（GCC/Clang `-O2/-O3`）同样会为了单线程性能而大举重排或消除内存读写**（Slides 56–59）！

#### 1. 编译器如何“合法地”摧毁多线程程序

观察 Slide 58 展示的经典**循环不变代码外提**（Loop-Invariant Code Motion, LICM）反例：

![Slide 58 精读：编译器单线程优化在并发下暴露为可见错误——将循环内的 X=1 外提至循环之前在单线程下完全等价，但与 Thread 2 的 X=0 并发时，原程序被覆盖后下一轮会重新写回 1（至多打印一个 0），而优化后的代码一旦 X 被改写为 0 便会持续打印 0](/assets/images/sync_consistency_s58.png)

另一个在 C/C++ 实战中几乎必踩的编译器优化是**寄存器提升**（Register Promotion）：

```cpp
// 程序员源码：等待另一线程置位共享标志（flag 为普通非原子 int）
int flag = 0;
void wait_for_ready() {
    while (flag == 0) {}
}

// 编译器 -O2/-O3 单线程视角下的完全合法转换：
// 判定循环体内无人修改 flag，直接将 flag 提升到寄存器只读一次 -> 永久死循环！
void wait_for_ready_compiled() {
    int tmp = flag;
    if (tmp == 0) {
        while (true) {}   // 再也不会重新加载内存中的 flag！
    }
}
```

#### 2. 数据竞争定义与 SC-for-DRF 契约

为了同时管住**编译器**与**硬件微架构**，同时避免让每一次普通内存访问都付出昂贵的屏障代价（“为常见无冲突情况优化”，Slide 55），现代编程语言（**C11、C++11、Java 5**，Slide 59）共同确立了并发编程的基石契约——**SC-for-DRF**（Sequential Consistency for Data-Race-Free Programs，Slides 52–54, 59–60）：

1. **冲突访存**（Conflicting Accesses）：两个不同线程访问同一内存地址，且其中**至少一个是写操作**。
2. **数据竞争**（Data Race）：若一对冲突访存**没有被任何同步操作**（锁、屏障、带 Acquire-Release 或更强语义的原子操作）建立严格的 Happens-Before 顺序，则程序存在数据竞争。
3. **SC-for-DRF 契约承诺**：
   - 如果程序是**无数据竞争**（DRF）的，编译器会自动禁止破坏同步语义的重排，并按目标 ISA 插入精确的最小硬件屏障，保证程序在真实弱序机器上的全部执行结果**严格等价于理想 SC 机器**；
   - 如果程序**包含数据竞争**，C/C++11 标准将其直接界定为**未定义行为**（Undefined Behavior），编译器与硬件不提供任何正确性保证。

#### 3. C++11 内存序到 x86-64 与 ARMv8 汇编的精确映射

在编写高性能无锁代码或同步库时，工程师必须清楚每一种 `std::memory_order` 落到真实 CPU 上究竟生成什么指令：

| C++11 原子操作与内存序 | x86-64（TSO）生成指令 | ARMv8（AArch64）生成指令 | 跨架构性能与语义深度剖析 |
| :--- | :--- | :--- | :--- |
| `load(relaxed)` | `MOV` | `LDR` | 仅保证单地址原子性，零硬件屏障开销 |
| `store(relaxed)` | `MOV` | `STR` | 仅保证单地址原子性，零硬件屏障开销 |
| `load(acquire)` | `MOV`（仅约束编译器） | `LDAR`（Load-Acquire） | x86 硬件天然保 $R \to R, R \to W$，零额外硬件代价 |
| `store(release)` | `MOV`（仅约束编译器） | `STLR`（Store-Release） | x86 硬件天然保 $W \to W, R \to W$，零额外硬件代价 |
| `load(seq_cst)` | `MOV` | `LDAR` | 配合 `store(seq_cst)` 端强屏障共同维持全局全序 |
| `store(seq_cst)` | **`XCHG`**（或 `MOV` + **`MFENCE`**） | `STLR`（与 `LDAR` 协同保序） | **x86 性能悬崖**：强制排空 Store Buffer，比 `release` 写慢一个数量级 |
| `fetch_add` / `CAS` | `LOCK XADD` / `LOCK CMPXCHG` | `LDXR`/`STXR`（或 LSE `LDADDAL`） | x86 `LOCK` 指令天然隐含全屏障 |

用这套映射重写跨平台绝对正确的 **Message Passing** 无锁通信（在 x86 上零额外硬件指令，在 ARM64 上精准生成 `STLR`/`LDAR`）：

```cpp
#include <atomic>

int payload = 0;                     // 普通非原子共享数据
std::atomic<int> flag{0};            // 同步发布标志

// Core 0 (Producer)
void producer() {
    payload = 42;
    // Release 写：禁止 payload = 42 下移到本句之后（防编译器重排 + ARMv8 发射 STLR 防 W->W）
    flag.store(1, std::memory_order_release);
}

// Core 1 (Consumer)
int consumer() {
    // Acquire 读：与 producer 的 Release 写配对建立 Synchronizes-With / Happens-Before
    // 禁止下方读 payload 上移到本循环之前（防编译器寄存器提升 + ARMv8 发射 LDAR 防 R->R）
    while (flag.load(std::memory_order_acquire) == 0) {}
    return payload;                  // DRF 严格保证必返回 42！
}
```

#### 4. 五大高频工程误区（Pitfalls）

- **误区 1：误把 `volatile` 当作线程同步原语**。C/C++ 的 `volatile` 是为内存映射 I/O（MMIO）设计的，它仅阻止编译器消除对该变量的读写，**既不保证读-改-写原子性，也不阻止编译器把周围普通变量的读写跨过 `volatile` 重排，更不会生成任何 CPU 内存屏障**。
- **误区 2：误以为 `release` + `acquire` 可以修复 Dekker（SB）测试**。`store(release)` 仅阻止**其前**操作下移，`load(acquire)` 仅阻止**其后**操作上移；当写成 `x.store(1, release); r1 = y.load(acquire);` 时，紧邻的 `store(release)` 与 `load(acquire)` 之间**依然允许发生 $W_x \to R_y$ 跨越**！Dekker 必须使用 `memory_order_seq_cst`（或在两者间插入全屏障 `std::atomic_thread_fence(std::memory_order_seq_cst)`）。
- **误区 3：在 x86 热点写路径上默认使用 `memory_order_seq_cst`**。C++11 原子操作默认参数为 `seq_cst`，这在 x86 上会把简单的 `flag.store(1)` 编译成强制排空 Store Buffer 的 `XCHG` 或 `MOV + MFENCE`。对于典型的标志发布（Message Passing），降级为 `release`/`acquire` 即可省去全部硬件写停顿且保持 DRF 正确性。
- **误区 4：“在 x86 上压测一万次没崩 = 代码无内存序 Bug”**。x86 的强 TSO 模型天然屏蔽了 $W \to W$、$R \to R$、$R \to W$ 重排，极易掩盖缺失 `acquire`/`release` 的隐患；一旦部署到 ARM64 服务器（如 AWS Graviton / Apple Silicon），此类代码会在高并发下随机读到半初始化对象。
- **误区 5：修复了内存序却放任伪共享**。即使严格满足 SC-for-DRF、零数据竞争，只要将高频率写入的生产者/消费者私有字段塞进同一条 $64\text{ B}$ 缓存行，底层 MESI 协议仍会制造剧烈的 `BusRdX` 乒乓风暴，抹平并发优化的全部收益。

---

## 三、互动实验与工程自测思考题

### 3.1 互动实验：MESI 状态机、静默升级与写失效风暴沙盒

在下方交互式 MESI 模拟器中依次执行四步操作，亲手观察协议状态转移与互连总线事务的因果链：

1. **验证 `E` 态存在的意义**：让单核 `P0` 对空地址执行一次 **Read**，观察其跳过 `S` 态直接进入 `E`（Exclusive Clean）；紧接着让 `P0` 执行 **Write**，观察其完成 **`E → M` 静默升级**，总线上**零 `BusRdX` 事务**——这就是 MESI 相对 MSI 消除单核无共享“读后写”双重事务的核心机制。
2. **观察共享降级与写升级代价**：重置后先让 `P0` Read（进 `E`），再让 `P1` Read，观察 `P0` 监听到 `BusRd` 后将状态从 `E` 降级为 `S`（双核共享）；此时再让 `P0` Write，验证其必须广播 **`BusRdX`** 将 `P1` 置为 `I` 才能晋升为 `M`。
3. **验证脏行转发（Cache-to-Cache Transfer）**：在 `P0` 处于 `M` 态（脏数据尚未写回主存）时，让 `P1` 发起 Read，观察 `P0` 监听到 `BusRd` 后主动截获请求提供最新脏数据（`BusWB` / 转发）并退回 `S` 态，严格捍卫 Data-Value 不变量。
4. **复现 False Sharing 乒乓风暴**：让 `P0` 与 `P1` 交替点击 **Write**，观察该缓存行在两核间陷入 `M ↔ I` 高频乒乓，每次写入都伴随昂贵的 `BusRdX` 与脏行移交——这正是 Slide 17 中未填充计数器慢了 $3\times$ 的硬件真相。

<div data-widget="cs149-mesi-sim"></div>

<div class="takeaway" markdown="1">

**实验核心结论**：MESI 协议通过 `E` 态把“无共享私有读写”的总线开销压到了理论下界（零升级流量），但它对**跨核交替写同一缓存行**束手无策——无论是真共享的锁竞争，还是伪共享的紧凑计数器数组，只要写入落入同一条 $64\text{ B}$ 行，硬件就必须按 SWMR 不变量反复仲裁 `BusRdX` 并转移所有权。硬件协议负责保正确，内存布局对齐与局部归约负责保吞吐。

</div>

### 3.2 高阶工程自测思考题

独立推演以下三道覆盖“AMAT 定量建模、三大 Litmus Test 内存模型判定、跨平台并发代码排障”的硬核工程题，再展开核对完整解析。

<details class="problem-details">
<summary>自测题 1：Xeon 5500 延迟阶梯下的 AMAT 退化与伪共享临界点定量分析</summary>
<div class="details-body" markdown="1">

**题目**：在 Slide 14 给出的 **Intel Xeon 5500** 架构上（L1 命中 $4\text{ cycles}$、L2 命中 $10\text{ cycles}$、他核 L3 脏行转发 `HITM` $75\text{ cycles}$、本地 DRAM $120\text{ cycles}$、远端 NUMA DRAM $400\text{ cycles}$），考察某并行统计程序：

1. 单核运行时，访存分布为 $96\%$ 命中 L1、$3.5\%$ 命中 L2、$0.5\%$ 访问本地 DRAM。计算单核 $\text{AMAT}_{\text{uni}}$。
2. 扩展到 4 核后，由于开发者将 4 个线程的局部计数器放进紧凑数组 `int cnt[4]` 引发伪共享，每次循环中有比例 $p_{\text{fs}}$ 的原 L1 命中访存退化为跨核 `HITM` 脏行转发（$75\text{ cycles}$），其余 L2 与本地 DRAM 比例保持不变。试求：当 $p_{\text{fs}} = 10\%$ 时，多核 $\text{AMAT}_{\text{mp}}$ 变为多少？若该程序的执行时间完全由访存延迟主导，4 核并行（理想 $4\times$ 算力）的实际端到端加速比还剩多少？
3. 若程序改为跨双插槽 8 核运行，且所有数据数组错误地分配在 Socket 0 内存上（导致 Socket 1 上 4 个核心原本 $0.5\%$ 的本地 DRAM 缺失全部退化为 $400\text{ cycles}$ 的远端 NUMA 访存，假设已用 `alignas(64)` 消除伪共享），计算 Socket 1 核心的 AMAT 相对单核膨胀了多少？

**解析与推导**：

1. **单核基准 AMAT**：
   $$
   \text{AMAT}_{\text{uni}} = 0.96 \times 4 + 0.035 \times 10 + 0.005 \times 120 = 3.84 + 0.35 + 0.60 = \mathbf{4.79\text{ cycles}}
   $$

2. **引入 $10\%$ 伪共享后的多核 AMAT 与实际加速比**：
   原 L1 命中率从 $96\%$ 降至 $86\%$，多出 $10\%$ 的 $75\text{ cycles}$ 跨核脏行转发：
   $$
   \text{AMAT}_{\text{mp}} = 0.86 \times 4 + 0.10 \times 75 + 0.035 \times 10 + 0.005 \times 120 = 3.44 + 7.50 + 0.35 + 0.60 = \mathbf{11.89\text{ cycles}}
   $$
   单核有效访存速度下降倍数为 $11.89 / 4.79 \approx 2.48\times$。即使 4 核完美平摊工作量，在访存主导场景下实际加速比仅剩：
   $$
   S_{\text{actual}} = \frac{4}{11.89 / 4.79} \approx \mathbf{1.61\times} \quad (\text{并行效率从 } 100\% \text{ 暴跌至 } 40.3\%)
   $$
   如果循环体内几乎只有计数器自增（如 Slide 17 的测试，`p_fs` 远超 $10\%$），多核甚至会比单核更慢！

3. **远端 NUMA 分配对 Socket 1 核心的惩罚**：
   仅将 $0.5\%$ 的本地 DRAM（$120\text{ cycles}$）替换为远端 NUMA DRAM（$400\text{ cycles}$）：
   $$
   \text{AMAT}_{\text{numa}} = 0.96 \times 4 + 0.035 \times 10 + 0.005 \times 400 = 3.84 + 0.35 + 2.00 = \mathbf{6.19\text{ cycles}}
   $$
   仅仅 **$0.5\%$** 的远端 NUMA 缺失，就令 Socket 1 核心的平均访存延迟凭空暴涨 **$29.2\%$**（从 $4.79$ 增至 $6.19\text{ cycles}$），在同步屏障处拖慢整个双插槽集群。工程上应遵循 **First-Touch 内存分配策略**，让各线程在自身绑定插槽上初始化私有内存页。

</div>
</details>

<details class="problem-details">
<summary>自测题 2：三大经典 Litmus Test（SB / MP / IRIW）在五种内存模型下的完备判定</summary>
<div class="details-body" markdown="1">

**题目**：初始所有共享内存变量均为 `0`。判断下列三个经典 Litmus Test 中的异常观测结果，在 **SC、x86 TSO、PC、PSO、ARMv8（无屏障普通读写）** 五种硬件模型下是否可能发生，并给出修复所需的**最小代价 C++11 内存序**。

- **测试 A（Store Buffering / Dekker）**：
  T0: `x = 1; r1 = y;` ｜ T1: `y = 1; r2 = x;`
  目标异常：`r1 == 0 && r2 == 0`
- **测试 B（Message Passing / MP）**：
  T0: `data = 42; flag = 1;` ｜ T1: `r1 = flag; r2 = data;`
  目标异常：`r1 == 1 && r2 == 0`
- **测试 C（IRIW，Independent Reads of Independent Writes）**：
  T0: `x = 1;` ｜ T1: `y = 1;` ｜ T2: `r1 = x; r2 = y;` ｜ T3: `r3 = y; r4 = x;`
  目标异常：`r1 == 1 && r2 == 0 && r3 == 1 && r4 == 0`（T2 认为 `x` 先于 `y` 写入，T3 认为 `y` 先于 `x` 写入）

**解析与推导**：

| Litmus Test | 目标异常 | SC | x86 TSO | PC | PSO | ARMv8 (无屏障) | 最小代价 C++11 修复方案 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **A. SB (Dekker)** | `r1=0, r2=0` | 不可能 | **可能** | **可能** | **可能** | **可能** | 四个操作均升级为 `memory_order_seq_cst`（或中间插入 `seq_cst` Fence） |
| **B. MP** | `r1=1, r2=0` | 不可能 | 不可能 | 不可能 | **可能** | **可能** | `flag.store(1, release)` 配对 `flag.load(acquire)`；`data` 保持普通变量 |
| **C. IRIW** | `1,0,1,0` | 不可能 | 不可能 | **可能** | 不可能 | **可能** | 全部四个变量操作使用 `memory_order_seq_cst` |

**三大核心机制精解**：
1. **为什么测试 A（Dekker）不能用 `release`/`acquire` 修复？**
   若写成 `x.store(1, release); r1 = y.load(acquire);`，`release` 只阻止其前操作下沉，`acquire` 只阻止其后操作上浮，二者合并后**不构成双向全屏障**，硬件依然允许 `load(acquire)` 越过未排空 Store Buffer 中的 `store(release)`！必须使用 `memory_order_seq_cst` 强迫全序（在 x86 上插入 `XCHG` 或 `MFENCE`）。
2. **为什么测试 C（IRIW）精准区分了 TSO 与 PC？**（Slide 45 核心考点）
   - 在 **x86 TSO** 下，一方面硬件保证**非写者多拷贝原子性**（`x = 1` 一旦对 T2 可见，就必然已全局提交并对 T3 可见），另一方面硬件禁止 $R \to R$ 重排。若 T2 看到 `r1 = x = 1` 且 `r2 = y = 0`，说明全局提交顺序必为 `x = 1` 早于 `y = 1`；此时 T3 一旦顺序读到 `r3 = y = 1`，随后读 `x` 必然看到 `r4 = 1`，绝不可能为 `0`。
   - 而在 **PC** 下，缺少全局写原子性：T2 可能提前读到 T0 的新值 `x = 1`（而该写入尚未传播到 T3），同时 T3 提前读到 T1 的新值 `y = 1`（而该写入尚未传播到 T2），从而直接触发 `1, 0, 1, 0`！
3. **为什么测试 C 在无屏障 ARMv8 上依然可能？**
   即便 ARMv8.2+ 架构规范强化了多拷贝原子性，但无屏障普通 `LDR` **允许核心乱序执行 $R \to R$**：T2 可先投机执行 `r2 = y (0)` 再执行 `r1 = x (1)`，T3 对称地先执行 `r4 = x (0)` 再执行 `r3 = y (1)`，因此异常结果在弱序 ARM 处理器上真实可复现。

</div>
</details>

<details class="problem-details">
<summary>自测题 3：实战代码审计——诊断从 x86 迁至 ARM64 -O3 后死锁、数据陈旧且吞吐暴跌的 SPSC 通道</summary>
<div class="details-body" markdown="1">

**题目**：某低延迟通信库实现了一个单生产者-单消费者（SPSC）无锁通道。该代码在 x86-64 `-O0` 调试构建下通过了单元测试，但开启 `-O3` 并迁移到 ARM64 服务器后，同时出现**永久死循环、偶发读到旧 `payload` 以及高并发吞吐暴跌**三大故障。请精准诊断全部 **3 类系统级缺陷**，并给出满足 **SC-for-DRF** 且消除伪共享的工业级 C++11 修复方案。

```cpp
struct Channel {
    int payload;
    int ready;       // 0 = empty, 1 = full
    long tx_count;   // 生产者私有统计
    long rx_count;   // 消费者私有统计
};

// Producer (Core 0)
void produce(Channel* ch, int val) {
    while (ch->ready == 1) {}
    ch->payload = val;
    ch->ready = 1;
    ch->tx_count++;
}

// Consumer (Core 1)
int consume(Channel* ch) {
    while (ch->ready == 0) {}
    int v = ch->payload;
    ch->ready = 0;
    ch->rx_count++;
    return v;
}
```

**完整诊断与工业级修复**：

1. **缺陷 1（编译器优化重排 + 数据竞争 UB → `-O3` 死循环）**：
   `ready` 是普通非原子 `int`，两线程读写 `ready` 与 `payload` 构成标准数据竞争（C++11 UB）。在 `-O3` 下，编译器依据单线程语义将 `while (ch->ready == 0) {}` 中的 `ch->ready` 提升到寄存器只加载一次，若首次读到 `0` 则直接编译为无限死循环。
2. **缺陷 2（ARM64 弱序模型重排 → 读到陈旧或被覆写的 `payload`）**：
   即使仅把 `ready` 改成 `volatile` 或 `memory_order_relaxed`，在 ARM64 上仍存在三条致命重排路径：
   - 生产者端 `ch->payload = val` 与 `ch->ready = 1` 发生 **$W \to W$ 重排**，导致消费者看到 `ready == 1` 却读到旧 `payload`；
   - 消费者端 `int v = ch->payload` 提前越过 `while (ch->ready == 0)`（**$R \to R$ 重排**），同样读到旧值；
   - 消费者端 `ch->ready = 0` 提前越过 `int v = ch->payload`（**$R \to W$ 重排**），导致生产者误以为消费完毕并提前覆写 `payload`！
3. **缺陷 3（紧凑布局伪共享 → 吞吐暴跌）**：
   整个 `Channel` 仅占 $24\text{ B}$，`payload`、`ready`、`tx_count`、`rx_count` 全部挤在**同一条 $64\text{ B}$ 缓存行**内。Core 0 每执行一次 `tx_count++` 就通过 `BusRdX` 作废 Core 1 的缓存行；Core 1 每执行一次 `rx_count++` 又把缓存行抢回，制造严重的 `M ↔ I` 乒乓风暴。

**工业级修复（C++11 Acquire-Release 同步链 + 64B 缓存行隔离）**：

```cpp
#include <atomic>
#include <cstddef>

constexpr std::size_t CACHE_LINE = 64;

struct alignas(CACHE_LINE) Channel {
    // 共享握手区：由 Acquire-Release 严格定序
    int payload = 0;
    std::atomic<int> ready{0};

    // 独立缓存行隔离双端私有热点统计，彻底消灭伪共享
    alignas(CACHE_LINE) long tx_count = 0;
    alignas(CACHE_LINE) long rx_count = 0;
};

// Producer (Core 0)
void produce(Channel* ch, int val) {
    // Acquire：与消费端 ready.store(0, release) 同步，确保消费端读完旧 payload 后才覆写
    while (ch->ready.load(std::memory_order_acquire) == 1) {}
    ch->payload = val;
    // Release：确保 payload 写入全局可见后再发布 ready = 1（禁止 W->W 重排）
    ch->ready.store(1, std::memory_order_release);
    ch->tx_count++;   // 独占缓存行，本地 L1 M 态 4 周期命中
}

// Consumer (Core 1)
int consume(Channel* ch) {
    // Acquire：与生产端 ready.store(1, release) 同步，禁止读 payload 提前（防 R->R 重排）
    while (ch->ready.load(std::memory_order_acquire) == 0) {}
    int v = ch->payload;
    // Release：确保读完 payload 后再置 ready = 0（防 R->W 重排）
    ch->ready.store(0, std::memory_order_release);
    ch->rx_count++;   // 独占缓存行，本地 L1 M 态 4 周期命中
    return v;
}
```

**SC-for-DRF 正确性闭环验证**：
上述代码建立了一条无缝的跨线程 Happens-Before 同步链：

$$
\text{写 } \texttt{payload} \xrightarrow{\text{po}} \texttt{ready.store(1, rel)} \xrightarrow{\text{sw}} \texttt{ready.load(acq)==1} \xrightarrow{\text{po}} \text{读 } \texttt{payload} \xrightarrow{\text{po}} \texttt{ready.store(0, rel)} \xrightarrow{\text{sw}} \texttt{ready.load(acq)==0} \xrightarrow{\text{po}} \text{下一次写 } \texttt{payload}
$$

所有对 `payload` 的冲突读写都被严格全序隔离，程序完全无数据竞争（DRF）。在 x86-64 上 `acquire`/`release` 零额外屏障指令，在 ARM64 上精准编译为单指令 `LDAR`/`STLR`，同时借助 `alignas(64)` 消除了私有统计字段的伪共享干扰。

</div>
</details>

---

<div class="next-section" markdown="1">

至此，我们彻底厘清了单地址硬件缓存一致性与跨地址内存一致性模型的双轴契约。接下来，我们将站在这套硬件与语言契约之上，亲手构建低争用自旋锁、可扩展屏障、细粒度手递手锁链表以及具备严格无锁进展保证的并发数据结构：继续前往 [Lecture 16：细粒度同步与无锁数据结构（精学版）→](../lec16-finegrained/)，或同步挑战 [书面作业 4（WA4）](../written4/) 中的 MSI 总线追踪与 SC/TSO 内存序证明题。

</div>
