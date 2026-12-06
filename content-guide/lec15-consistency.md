在多核并行系统中，硬件为了逼近算力峰值同时引入了两类根本性微架构优化：**用私有缓存复制数据（Data Replication）**以缩短读延迟，以及**用写缓冲区与乱序流水线重排访存（Memory Reordering）**以隐藏写延迟。前者催生了**缓存一致性（Cache Coherence）**与高争用同步原语的总线风暴问题，后者直接引出了**内存一致性模型（Memory Consistency Models）**与编译器 **SC-for-DRF** 契约。本精学指南将以硬件周期级视角打通“MESI 一致性 → 锁/屏障总线流量证明 → Store Buffer 与 Dekker Litmus Test → C++11 内存序硬件映射”的完整知识链。

---

## 一、系统栈定位与全局学习地图

在 CS149 课程体系中，Lecture 15 处于**多核硬件协议（Lecture 14）**与**细粒度无锁并发数据结构（Lecture 16）**的承上启下枢纽位置：

```text
  [ 应用层 / 并发算法 ]  ─── 无数据竞争程序 (DRF) ──▶ 期望严格顺序一致 (SC) 语义
            │
            ▼  C++11 / C11 / Java 内存模型契约 (禁止破坏同步语义的编译器重排)
  [ 同步库层 (L15/L16) ] ─── 自旋锁 (TS/TTS/Ticket/MCS)、屏障 (Sense-Rev/Tree)、原子原语
            │
            ▼  ISA 同步与屏障指令 (x86: LOCK/MFENCE; ARMv8: LDXR/STXR, DMB, LDAR/STLR)
  [ 硬件微架构层 (L14/L15) ]
      ├── 正交轴 A（数据复制）：私有 L1/L2 Cache ──▶ MSI / MESI / Directory 协议（单地址一致性）
      └── 正交轴 B（指令重排）：FIFO Store Buffer + OoO ──▶ TSO / PSO / Relaxed（跨地址可见序）
```

<div class="callout" markdown="1">
**核心架构认知（两条绝对正交的轴线）**
1. **Cache Coherence（缓存一致性）只管单个地址**：解决“多核私有缓存复制同一地址副本导致观测值分裂”的问题，目标是让存储系统表现得**如同不存在缓存**。若系统没有缓存，就不存在缓存一致性问题。
2. **Memory Consistency（内存一致性）专管跨多个地址的相对可见顺序**：解决“硬件写缓冲区、乱序执行及编译器优化重排不同地址的 Load/Store 指令”带来的跨线程观测语义问题。**即便系统彻底取消缓存，只要存在写缓冲或指令重排，内存一致性问题依然存在。**
</div>

---

## 二、缓存一致性工程深潜：MESI、AMAT 与伪共享量化

### 2.1 交互实验：MESI 状态机与 Ping-Pong 总线风暴

使用下方交互状态机逐步触发单核冷读、双核共享读、写升级以及双核交替写同一 64B 缓存行，重点观察 `E → M` 的**零总线静默升级**与 `M ↔ I` 交替写触发的 `BusRdX` 写失效风暴：

<div data-widget="cs149-mesi-sim"></div>

### 2.2 多核 AMAT 退化与 Xeon 5500 延迟阶梯量化

平均访存时间满足各级存储访问频率与延迟的加权和：

$$\text{AMAT} = \sum_{i=0}^{n} f_i \times L_i$$

对比 Lecture 15 给出的 **Intel Core i7 Xeon 5500** 延迟阶梯（L1 命中 **4 周期**、L2 命中 **10 周期**、L3 未共享 **40 周期**、L3 共享 **65 周期**、L3 远端核脏行 **75 周期**、本地 DRAM **120 周期**、远端 NUMA DRAM **400 周期**），可以量化看出哪怕 **1% 的访存退化为跨核脏行转发或远端 NUMA 访存**，就会严重抬高 AMAT：

- 假设单核理想工作负载 99% 命中 L1（4 周期）、1% 命中 L2（10 周期）：
  $$\text{AMAT}_{\text{local}} = 0.99 \times 4 + 0.01 \times 10 = 4.06\text{ 周期}$$
- 若多线程引入 1% 的跨核 M 态一致性传输（75 周期）和 1% 的远端 NUMA DRAM 缺失（400 周期），其余 98% 命中 L1：
  $$\text{AMAT}_{\text{mp}} = 0.98 \times 4 + 0.01 \times 75 + 0.01 \times 400 = 8.67\text{ 周期}$$
  仅仅 **2% 的高代价通信缺失**，就使整个程序的平均访存时间直接**翻倍（2.14×）**。

在实际工程调优中，需依赖硬件性能监控单元（PMU）驱动的分析器——如 **Intel VTune Profiler**（统计 LLC Miss、Remote Cache/DRAM Bound）与 **Apple Xcode Instruments**（追踪函数调用树的 IPC 与 L2 Miss Rate）——而非靠肉眼猜测瓶颈：

![Slide 15 精读：Intel VTune Memory Access Analysis 与 Apple Xcode Instruments 性能剖面界面——工程排障时应优先关注 Memory Bound 拆解（L1/L2/L3/DRAM/NUMA Remote）与热点函数的 L2 缺失率异常](/assets/images/sync_consistency_s15.png)

### 2.3 伪共享（False Sharing）与缓存行尺寸权衡

在 Slide 17 的 `pthread` 实验中，8 个线程在 4 核上各自循环递增 `int counter[tid]`，逻辑上零共享，但紧凑数组使 `counter[0..15]` 共 64 字节全部落在**同一个 64 B 缓存行**中：

- 每次 `(*counter)++` 都要求目标核心通过 `BusRdX` 独占该 64 B 缓存行（状态转为 `M`），同时使其他 3 个活跃核心的 L1 副本瞬间置为 `I`；
- 下一个时钟窗口其他核心执行递增时又立即发起 `BusRdX`，迫使持有者执行 `BusWB`/缓存到缓存转发（约 65–75 周期），整条缓存行在核心间高频乒乓弹跳；
- 将结构体按缓存行对齐填充为 `struct alignas(64) padded_t { int counter; char padding[60]; };` 后，每个线程的计数器独占独立缓存行，核心 L1 始终保持在 `M` 态本地 4 周期命中，实测耗时从 **14.2 秒骤降至 4.7 秒（3.02× 加速）**。

缓存行尺寸本身并非越大越好，而是**空间局部性收益**与**伪共享惩罚**的帕累托权衡：

![Slide 19 精读：1 MB 缓存下 8B–256B 缓存行对四类应用缺失率的影响——Ocean Sim 规则网格访问受益于大缓存行单调下降；Radix Sort 在 64B 处达到极小值，行宽扩大至 128B/256B 后 False Sharing（浅灰段）剧烈膨胀反超收益](/assets/images/sync_consistency_s19.png)

---

## 三、硬件同步原语、自旋锁总线流量数学证明与可扩展屏障

### 3.1 硬件原子原语对比：`TS` vs `CAS` vs `LL/SC`

| 原子原语 | 硬件典型指令 | 底层一致性实现机制 | 核心优缺点与工程陷阱 |
| :--- | :--- | :--- | :--- |
| **`test_and_set`（TS）** | x86 `XCHG` / `LOCK BTS` | 获取目标行 `M` 态并锁住缓存行（Cache Locking），期间延迟响应外部探测 | 语义简单，但**每次调用无条件触发写操作（`BusRdX`）**，高争用下灾难性放大总线流量 |
| **`compare_and_swap`（CAS）** | x86 `LOCK CMPXCHG` | 读-比-写单指令原子完成，同样依赖缓存行锁定机制 | 通用无锁基石（支持任意多字比较变体 `CMPXCHG16B`），但易受 **ABA 问题**影响（值从 $A \to B \to A$ 时 CAS 误判未变化） |
| **`LL/SC`** | ARMv8 `LDXR`/`STXR`、RISC-V `LR`/`SC` | `LL` 在本地独占监视器登记缓存行地址；若 `SC` 前该行收到任何失效/驱逐/中断，则 `SC` 失败返回 0 | **天然规避 ABA 问题**（中间任何写入均触发监听失效），硬件流水线开销低于全局总线锁；但 `LL` 与 `SC` 之间不可执行复杂访存，否则易因伪失效（Spurious Failure）引发活锁 |

### 3.2 数学证明：为何 `TS` 触发 $O(P^2)$ 失效风暴，而 `TTS` / `MCS` 降至 $O(P)$ / $O(1)$

设系统有 $P$ 个处理器核心在高度竞争下同时争抢同一把锁，当前 1 个核心持有锁，其余 $P - 1$ 个核心正在自旋等待。下面严格追踪**一次锁释放交接**以及**全部 $P$ 个核心依次完成临界区（共 $P$ 次交接）**所产生的一致性总线事务数量：

#### 1. 朴素 Test-and-Set（`TS`）锁：持续拥塞 + 每轮 $O(P)$ 竞争 $\implies$ 整体 $O(P^2)$ 以上风暴

- **自旋等待期间（锁尚未释放）**：即使锁仍被占用，其余 $P-1$ 个核仍在死循环中反复执行 `atomic_test_and_set(lock)`。每一次 `TS` 都是**写操作**，必须向总线广播 `BusRdX`，强迫上一刻刚拿到 `M` 态的核心将缓存行失效并写回！设单次临界区持续 $T_{\text{cs}}$ 周期、单次 `BusRdX` 耗时 $L_{\text{bus}}$，仅等待期间就会持续打满互连带宽，产生 $\Theta(T_{\text{cs}} / L_{\text{bus}})$ 次完全无用的失效事务，甚至拖慢持锁核的普通访存与解锁操作！
- **锁释放交接期间**：解锁写入 `*lock = 0` 也需竞争总线发起 `BusRdX`；随后所有 $P-1$ 个核并发发起 `BusRdX` 抢锁，单次交接即产生 $\Omega(P)$ 次独占写失效，且失败核心立刻继续轰炸总线。在 $P$ 个核依次拿到锁的完整周期内，仅争抢交接就产生：
  $$\sum_{k=1}^{P} \Omega(k) = \Omega(P^2)\text{ 次全总线写失效事务（外加临界区内的持续饱和流量）}$$

#### 2. Test-and-Test-and-Set（`TTS`）锁：静默等待 + 单次释放 $O(P)$ 惊群突发

- **自旋等待期间**：$P-1$ 个等待核都在内层 `while (*lock == 1)` 循环中读取。每个等待核仅在首次缺失时发送 1 次 `BusRd` 进入 `S` 态，此后全部在本地 L1 命中，**自旋期间总线流量严格为 $0$**。
- **锁释放交接瞬间（关键瓶颈）**：
  1. 持锁核执行 `unlock`（写 `*lock = 0`）：广播 **1 次 `BusRdX`**，瞬间将全部 $P-1$ 个等待核的 `S` 态副本置为 `I`（产生 $P-1$ 个本地失效事件）；
  2. $P-1$ 个等待核在下一次读 `*lock` 时全部遭遇 **Read Miss**，纷纷发出 `BusRd`（共 **$O(P)$ 次读缺失**）读到 `0`；
  3. 这 $P-1$ 个核心**同时跳出内层循环**，蜂拥调用 `atomic_test_and_set(lock)`，发起 **$O(P)$ 次 `BusRdX`**！其中仅 1 个核成功将锁置为 `1`（获胜），其余 $P-2$ 个核虽然 `TS` 失败，却仍然把刚刚获胜核心的 `M` 态缓存行反复夺走并失效！
  4. 失败的 $P-2$ 个核退回内层读循环，再次产生 $O(P)$ 次 `BusRd` 才重新稳定在 `S` 态。
- **结论**：`TTS` 彻底消除了持锁期间的总线污染，但**每次锁释放交接仍产生 $O(P)$ 次一致性事务**；全部 $P$ 个核心依次完成临界区时，累计总失效流量仍为 $\sum_{k=1}^{P} O(k) = O(P^2)$。加入**指数退避（Exponential Backoff）**可打散步骤 3 的 `BusRdX` 峰值，但无法保证 FIFO 公平性。

#### 3. Ticket Lock 与 MCS Queue Lock：从广播唤醒到 $O(1)$ 点对点交接

- **Ticket Lock**：通过 `fetch_and_inc(&next_ticket)` 分配严格递增票号实现 FIFO 公平性，避免了 `TTS` 在释放瞬间的 `BusRdX` 惊群（只有一个核的 `my_ticket == now_serving`，其余核不会发起写竞争）。**但是**，因为所有等待核仍共享监听同一个 `now_serving` 缓存行，解锁执行 `now_serving++` 依然会触发 1 次 `BusRdX` 失效全部 $P-1$ 个核的缓存行，进而引起 $P-1$ 次 `BusRd` 重载——即**单次交接仍为 $O(P)$ 读缺失流量**。
- **MCS Queue Lock（队列锁）的根本突破**：每个等待线程在自己的栈/私有内存（独立缓存行）上分配节点 `mcs_node_t`，并在**自身私有变量 `my_node->locked`** 上自旋：
  1. 入队时执行 1 次原子 `exchange(tail, my_node)`（$O(1)$ 事务）并链接 `pred->next = my_node`（$O(1)$ 事务）；
  2. 等待期间在本地私有缓存行自旋，**完全不与其他等待核共享任何缓存行**；
  3. 持锁核解锁时，仅向直接后继核心的 `my_node->next->locked` 写入 `0`——在目录协议或点对点互连中，**仅失效唯一下一个获锁核心的那 1 条缓存行**！
- **结论**：MCS 锁将**每次锁交接的远端一致性事务严格降至 $O(1)$**，使 $P$ 个核心依次通过临界区的总一致性流量从 $O(P^2)$ 降至最优的 **$O(P)$**。

| 自旋锁类型 | 自旋等待期总线流量 | 单次释放交接流量 | $P$ 次完整交接总流量 | 公平性（FIFO） | 存储空间开销 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Naive `TS`** | 持续打满总线（极差） | $O(P)$+ 写失效风暴 | $\Omega(P^2)$+ | 否（易饥饿） | $O(1)$ |
| **`TTS`** | $0$（本地 `S` 态命中） | $O(P)$（含 `BusRdX` 惊群） | $O(P^2)$ | 否 | $O(1)$ |
| **`TTS` + Backoff** | $0$ | 近似 $O(P)$ 读 + 少量写 | $O(P^2)$（常数大幅降低） | 否（高概率偏向近期核） | $O(1)$ |
| **Ticket Lock** | $0$ | $O(P)$（1 写 + $P-1$ 读，无写惊群） | $O(P^2)$ | **是（严格 FIFO）** | $O(1)$ |
| **MCS Queue Lock** | $0$（私有缓存行自旋） | **$O(1)$（点对点唤醒后继）** | **$O(P)$（理论最优）** | **是（严格 FIFO）** | $O(P)$（每线程一节点） |

### 3.3 屏障（Barrier）的硬件扩展性：感知翻转与组合树拓扑

集中式屏障（Centralized Barrier）必须解决两大问题：**连续调用的重入竞态**与**大规模核心的单点争用**：

1. **为何需要 Sense-Reversing（感知翻转）？**
   若朴素屏障用 `while (counter != 0)` 等待，当最后到达的核心将 `counter` 重置为 `0` 后，如果某个快线程立刻越过屏障并飞快进入**下一轮屏障**执行 `++counter`（将其改为 `1`），尚未读取到 `0` 的慢线程就会永远卡死在第一轮屏障的 `while (counter != 0)` 中！
   引入每线程私有 `local_sense` 与全局 `flag` 后，第一轮等待 `flag == 1`，第二轮快线程立即将自己的 `local_sense` 翻转为 `0` 并阻塞在第二轮的 `flag == 0` 上——因为慢线程尚未离开第一轮，第二轮凑不齐 $P$ 个线程，全局 `flag` 绝不会被提前翻回 `0`，从而在数学上彻底杜绝重入死锁。
2. **集中式屏障 vs 组合树屏障（Combining Tree Barrier）**：

```text
  [集中式屏障：单点 O(P) 串行瓶颈]            [组合树屏障 (叉数 k=2)：O(log P) 树深分散争用]
                                                          ┌──────────────┐
    Core 0 ─┐                                             │ Root Counter │ (独立 Cache Line)
    Core 1 ─┤                                             └──────┬───────┘
    Core 2 ─┼──▶ [ 单一 counter 锁竞争 ]                   ┌─────┴─────┐
    ...     ┤     串行执行 P 次递增                 ┌──────┴───┐ ┌─────┴────┐
    Core P-1┘     + 释放时 O(P) 广播失效            │ Node L0  │ │ Node L1  │ (独立 Cache Line)
                                                    └──┬────┬──┘ └──┬────┬──┘
                                                      C0   C1      C2   C3
                                               (向上归约仅最后到达者汇报；向下唤醒逐层广播)
```

---

## 四、内存一致性模型深度推导：Store Buffer 与 Dekker Litmus Test

### 4.1 SC 下的 Happens-Before 环路不可能证明

首先考察经典的 **Dekker / Store Buffering（SB）Litmus Test**（初始主存 `x = 0, y = 0`）：

```text
Initially x = 0, y = 0

Core 0                Core 1
(a) x = 1             (c) y = 1
(b) r1 = y            (d) r2 = x
```

**定理**：在严格**顺序一致性（SC）**下，执行结束后绝不可能观测到 `r1 = 0` 且 `r2 = 0`。

**证明（反证法 + Happens-Before 有向图）**：
假设存在一种合法的 SC 全局串行顺序 $\prec$ 使得 `r1 = 0` 且 `r2 = 0`：
1. 由 Core 0 程序序（Program Order, `po`），必有 $(a)\ x=1 \prec (b)\ r_1=y$；
2. 由 Core 1 程序序（`po`），必有 $(c)\ y=1 \prec (d)\ r_2=x$；
3. 因为 $(b)$ 读到了 `y` 的初始值 `0` 而非 `1`，在单一全局串行顺序中，该读操作必须发生在写操作 `y = 1` 之前（From-Read 边 `fr`），即 $(b)\ r_1=y \prec (c)\ y=1$；
4. 同理，因为 $(d)$ 读到了 `x` 的初始值 `0`，必有 $(d)\ r_2=x \prec (a)\ x=1$。

合并上述四条边，得到严格有向环：

$$(a) \prec (b) \prec (c) \prec (d) \prec (a)$$

任何全序关系不可能包含环路（否则事件 $(a)$ 发生在自身之前），矛盾！故 SC 下 `(r1 = 0, r2 = 0)` 不可达。

> **关于 Slide 29“不应打印 `"00"` 或 `"10"`”的精确说明**：
> 若程序不是写入本地寄存器 `(r1, r2)`，而是向**单一共享标准输出流**依次执行 `(2) print B` 与 `(4) print A`：
> - 欲输出 `"10"`，必然是**先打印者输出了 `1`**，随后**后打印者输出了 `0`**；
> - 不失一般性，设 Core 0 的 `(2) print B` 先打印出 `1`，则由读新值知 `(3) B = 1 ≺ (2) print B`；又因为 Core 0 先打印、Core 1 后打印，输出流全序给出 `(2) print B ≺ (4) print A`；结合程序序 `(1) A = 1 ≺ (2) print B`，由传递性必有 `(1) A = 1 ≺ (4) print A`——因此 `(4) print A` 只能打印 `1`，绝不可能打印 `0`！对称地，若 Core 1 先打印 `1`，则 Core 0 也只能打印 `1`。因此共享顺序流下仅有 `"01"` 与 `"11"` 合法，`"00"` 与 `"10"` 均不可达。

### 4.2 周期级硬件追踪：x86 TSO 的 FIFO Store Buffer 如何产生 `r1 = 0, r2 = 0`

现代 x86-64 处理器（TSO 模型）在每个核心的加载/存储单元与 L1 数据缓存之间配置了私有的 **FIFO Store Buffer（写缓冲区）**，并支持**本地存储转发（Store Forwarding）**（核心读自己刚刚写入但尚未刷入 L1 的地址时，直接从本地 Store Buffer 返回新值，保障单线程正确性）：

```text
  ┌──────────────────────────┐                ┌──────────────────────────┐
  │          Core 0          │                │          Core 1          │
  │  (a) x = 1   (b) r1 = y  │                │  (c) y = 1   (d) r2 = x  │
  └─────┬──────────────┬─────┘                └─────┬──────────────┬─────┘
        │ Store x=1    │ Load y                     │ Store y=1    │ Load x
        ▼              │ (查本地SB未命中，          ▼              │ (查本地SB未命中，
  ┌──────────────┐     │  直接绕过SB读L1!)    ┌──────────────┐     │  直接绕过SB读L1!)
  │ FIFO Store   │     │                      │ FIFO Store   │     │
  │ Buffer 0     │     │                      │ Buffer 1     │     │
  │ [ x ← 1 ]    │     │                      │ [ y ← 1 ]    │     │
  └──────┬───────┘     │                      └──────┬───────┘     │
         │ 异步排空    ▼                             │ 异步排空    ▼
  ┌──────────────────────────┐                ┌──────────────────────────┐
  │ Core 0 L1 Cache (MESI)   │                │ Core 1 L1 Cache (MESI)   │
  │  x=0 (S), y=0 (S)        │                │  x=0 (S), y=0 (S)        │
  └────────────┬─────────────┘                └────────────┬─────────────┘
               └──────────────► 一致性互连 / L3 ◄──────────┘
```

**逐周期执行轨迹（假设初始 `x=0, y=0` 在两核 L1 均处于 `S` 态）**：

| 周期 | Core 0 动作 | Core 1 动作 | Store Buffer 0 | Store Buffer 1 | 一致性缓存视图 `(x, y)` |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **T1** | 执行 `x = 1`：压入 `SB0`，并发出 `BusRdX(x)` 请求升级 | 执行 `y = 1`：压入 `SB1`，并发出 `BusRdX(y)` 请求升级 | `[x ← 1]` | `[y ← 1]` | `(0, 0)` |
| **T2** | 不等待 `BusRdX(x)` 完成，提前执行 `r1 = y`：检索 `SB0` 无 `y`，直接命中本地 L1 读得 **`r1 = 0`** | 不等待 `BusRdX(y)` 完成，提前执行 `r2 = x`：检索 `SB1` 无 `x`，直接命中本地 L1 读得 **`r2 = 0`** | `[x ← 1]` | `[y ← 1]` | `(0, 0)` |
| **T3** | `BusRdX(x)` 完成，`SB0` 将 `x ← 1` 排空提交至 L1（Core 1 的 `x` 失效） | `BusRdX(y)` 完成，`SB1` 将 `y ← 1` 排空提交至 L1（Core 0 的 `y` 失效） | `[]`（空） | `[]`（空） | `(1, 1)` |

**关键结论**：
- 整个过程中，缓存一致性协议（MESI）**100% 正常工作、毫无违规**！但是因为两个核心的读操作各自合法地越过了本地写缓冲区中未提交的写操作（即发生了 **$W_x \to R_y$** 与 **$W_y \to R_x$** 重排），最终稳健地观测到了 **`r1 = 0, r2 = 0`**。
- **使用 `MFENCE` 修复**：在 `x = 1` 与 `r1 = y` 之间（以及 `y = 1` 与 `r2 = x` 之间）插入 x86 `MFENCE`（或使用带隐含全屏障的 `XCHG` / `LOCK` 前缀写指令）。`MFENCE` 强制处理器**阻塞后续所有 Load/Store 的发射，直到本地 FIFO Store Buffer 完全排空并获得全局一致性提交确认**。如此一来，T2 阶段两核绝不可能绕过未排空的 `SB` 读取旧值，`r1 = r2 = 0` 被彻底杜绝。

为什么硬件架构师宁愿承受这种编程复杂度也要在所有现代 CPU 上标配写缓冲区？Slide 42 的真实微架构模拟数据给出了定量答案：

![Slide 42 精读：写缓冲区将 MP3D 的归一化执行时间从 100 压缩至 71（总加速 1.41×），将 PTHOR 从 100 压缩至 80（总加速 1.25×），灰色 Write 停顿几乎完全消失——这正是现代处理器普遍放弃严格 SC 的硬件经济学根源](/assets/images/sync_consistency_s42.png)

### 4.3 硬件内存模型全谱系与 Message Passing（MP）Litmus Test

对比不同一致性模型所松弛的四类定序约束与典型实机架构：

| 内存一致性模型 | 放开 $W_X \to R_Y$ | 放开 $W_X \to W_Y$ | 放开 $R_X \to R_Y$ | 放开 $R_X \to W_Y$ | 读自身写转发 | 全局写原子性（多核统一观测序） | 典型架构代表 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **SC（顺序一致）** | 否 | 否 | 否 | 否 | — | 是 | 理论理想模型 / MIPS R10k（投机） |
| **TSO（全存储序）** | **是** | 否（FIFO SB） | 否 | 否 | 是 | 是 | **x86 / x86-64**、SPARC TSO |
| **PC（处理器一致）** | **是** | 否 | 否 | 否 | 是 | **否** | 早期共享总线变体 |
| **PSO（部分存储序）** | **是** | **是**（非 FIFO SB） | 否 | 否 | 是 | 是 | SPARC PSO |
| **WO / RC / Relaxed** | **是** | **是** | **是** | **是** | 是 | 通常否（ARMv8.2+ 为多拷贝原子） | **ARMv7/v8、RISC-V RVWMO、POWER** |

再考察经典的 **Message Passing（MP，标志位发布）Litmus Test**（Slide 47）：

```text
Initially data = 0, flag = 0

Core 0 (Producer)         Core 1 (Consumer)
(a) data = 42             (c) while (flag == 0) {}
(b) flag = 1              (d) r1 = data
```

- **在 x86 TSO 上（不考虑编译器重排）**：因为 TSO 严格禁止 $W \to W$（`SB` 严格 FIFO 排空，确保 `data = 42` 先于 `flag = 1` 全局可见）且禁止 $R \to R$（`r1 = data` 不得提前到读取 `flag == 1` 之前），所以硬件保证 `r1 == 42`。
- **在 PSO 上**：允许非 FIFO 写缓冲将缓存命中的 `flag = 1` 提前越过缓存缺失的 `data = 42` 刷入主存（$W \to W$ 重排），导致 Core 1 退出循环却读到 `r1 = 0`！需在 Core 0 的 `(a)` 与 `(b)` 之间插入写屏障（`SFENCE` / `STBAR`）。
- **在 ARMv8 / RISC-V 弱序架构上**：不仅 Producer 端可能发生 $W_{\text{data}} \to W_{\text{flag}}$ 重排，Consumer 端的乱序执行引擎还可能投机地把 `r1 = data` 提前到 `while (flag == 0)` 之前执行（$R_{\text{flag}} \to R_{\text{data}}$ 重排）！因此必须**双端配对同步**：Producer 端在 `flag = 1` 使用 **Release 语义**（ARMv8 `STLR` 或前插 `DMB ISH`），Consumer 端在读 `flag` 使用 **Acquire 语义**（ARMv8 `LDAR` 或后插 `DMB ISHLD`）。

---

## 五、编译器重排、SC-for-DRF 契约与 C++11 内存序硬件映射

### 5.1 编译器同样破坏顺序一致性

即使底层运行在假设的严格 SC 硬件上，缺乏语言级内存模型约束的优化编译器仍会打破多线程正确性。例如 Slide 58 展示的**循环不变代码外提（Loop-Invariant Code Motion, LICM）**：

![Slide 58 精读：编译器单线程优化对并发语义的破坏——单线程视角下 `for i=0..100 { X=1; print X; }` 与把 `X=1` 提到循环前完全等价；但与 Thread 2 的 `X=0` 并发时，前者至多打印一个 `0`（`11111011111...`），后者一旦被覆盖就会持续打印 `0`（`11111000000...`）](/assets/images/sync_consistency_s58.png)

更常见的实战陷阱是**寄存器提升（Register Promotion）**：对于无锁轮询 `while (flag == 0) {}`，若 `flag` 是普通非原子变量，编译器会判定循环体内无人修改 `flag`，直接将其优化为只加载一次寄存器：

```c
// 编译器 -O2 合法的单线程优化结果：若初始 flag == 0，直接变成死循环！
int tmp = flag;
if (tmp == 0) {
    while (true) {}
}
```

### 5.2 SC-for-DRF 契约与 C++11 内存序编译映射

为了同时约束**编译器重排**与**硬件微架构重排**，C11 / C++11 / Java 5 引入了现代并发编程的基石定理——**SC-for-DRF（Sequential Consistency for Data-Race-Free Programs）**：

- **定义**：若程序的每一次顺序一致执行中，任意一对来自不同线程的**冲突访问**（访问同一内存地址且至少其一为写）都通过同步操作建立了严格的 **Happens-Before** 偏序关系，则称该程序为**无数据竞争程序（DRF）**。
- **契约保证**：编译器与硬件联合承诺——所有 DRF 程序在真实弱序机器上的全部可能执行结果，严格等价于在理想 SC 机器上的执行结果；反之，含数据竞争的程序在 C/C++11 中属于**未定义行为（UB）**，不提供任何保证。

下表展示了工程师在编写高性能同步库时最核心的对照关系：**C++11 原子操作在 x86-64（TSO）与 ARMv8（弱序）上的真实汇编指令映射**：

| C++11 原子操作与内存序 | x86-64（TSO）编译指令 | ARMv8（AArch64）编译指令 | 跨架构性能差异剖析 |
| :--- | :--- | :--- | :--- |
| `load(relaxed)` | `MOV` | `LDR` | 两者均零屏障开销 |
| `store(relaxed)` | `MOV` | `STR` | 两者均零屏障开销 |
| `load(acquire)` | `MOV`（仅抑制编译器重排） | `LDAR`（Load-Acquire） | x86 硬件天然保 $R \to R, R \to W$，零额外指令 |
| `store(release)` | `MOV`（仅抑制编译器重排） | `STLR`（Store-Release） | x86 硬件天然保 $W \to W, R \to W$，零额外指令 |
| `load(seq_cst)` | `MOV` | `LDAR` | 借助 `store(seq_cst)` 端强屏障共同保序 |
| `store(seq_cst)` | **`XCHG`**（或 `MOV` + **`MFENCE`**） | `STLR`（与 `LDAR` 交互保序） | **x86 上 `seq_cst` 写比 `release` 写昂贵一个数量级**（强制排空 Store Buffer！） |
| `fetch_add` / `CAS` | `LOCK XADD` / `LOCK CMPXCHG`（天然全屏障） | `LDXR`/`STXR`（或 LSE `LDADDAL`/`CASAL`） | ARMv8.1 LSE 扩展提供单指令原子以减少循环重试 |

<div class="callout" markdown="1">
**高频工程陷阱与最佳实践**
1. **切勿用 `volatile` 替代 `std::atomic`**：C/C++ 中的 `volatile` 仅禁止编译器消除/合并对该变量的访存（专为内存映射 I/O 设计），**既不保证读-改-写原子性，也不阻止编译器重排其与周围普通变量的访问，更不发射任何硬件内存屏障**。
2. **慎用默认的 `memory_order_seq_cst` 写热点**：在 x86 上，将生产者发布标志的 `flag.store(1, std::memory_order_seq_cst)` 精确降级为 `std::memory_order_release`（配对消费者 `flag.load(std::memory_order_acquire)`），可完全省去昂贵的 `MFENCE`/`XCHG` Store Buffer 排空停顿，同时依然严格满足 DRF 同步契约。
</div>

---

## 六、深度推导与实战自测题

{% details 深度推导题 1：高竞争下 TS / TTS / Ticket / MCS 自旋锁的总线一致性流量估算 %}
**题目**：假设在拥有共享监听总线与 MESI 协议的 $P = 16$ 核处理器上，16 个核心同时调用同一个临界区（每核心执行 1 次），锁变量初始为 `0`。假设临界区极短且总线按事务逐一串行化，请定量估算以下四种锁在完成**一轮完整 16 次锁交接**过程中产生的**主要一致性总线事务数量级与来源**：
1. Naive `TS` 锁
2. `TTS` 锁（无退避）
3. `Ticket` 锁
4. `MCS` 队列锁（假设运行在点对点目录互连架构上）

**完整推导与解答**：

1. **Naive `TS` 锁**：
   - 第 $k$ 个核心持锁期间（还有 $P - k$ 个核心在等待），这 $P - k$ 个核心在 `while (atomic_test_and_set(lock) == 1)` 中持续发射 `BusRdX`。即使保守假设在每次临界区期间每个等待核仅轮到执行 $c$ 次 `TS`（$c \ge 1$ 取决于临界区长度与总线延迟比值），仅等待阶段就产生：
     $$\sum_{k=1}^{16} c \cdot (16 - k) = 120c \text{ 次纯浪费的 } \texttt{BusRdX}\text{（连带大量 } \texttt{BusWB}\text{）}$$
   - 解锁写 `0` 与新一轮竞争又叠加至少 $16 + 120 = 136$ 次 `BusRdX`。总流量随临界区时长与核数平方双重恶化，达 $\Omega(c P^2)$。

2. **`TTS` 锁（无退避）**：
   - 持锁期间，等待核在本地 `S` 态只读命中，**零总线流量**。
   - 但在第 $k$ 个核释放锁瞬间（还剩 $m = 16 - k$ 个等待核）：
     - 解锁核写 `*lock = 0`：**1 次 `BusRdX`**，失效全部 $m$ 个等待核；
     - $m$ 个等待核读 `*lock` 缺失：产生 **$m$ 次 `BusRd`**；
     - $m$ 个等待核同时发起 `TS` 争抢：产生 **$m$ 次 `BusRdX`**（仅 1 个获胜，其余 $m-1$ 个失败并顺带失效获胜核）；
     - 失败的 $m-1$ 个核退回读循环再次缺失：约 **$m - 1$ 次 `BusRd`**。
   - 单次交接约产生 $3m \approx 3(16 - k)$ 次总线事务，完成全部 16 轮交接累计约：
     $$\sum_{k=1}^{15} \bigl(3(16 - k) + 1\bigr) = 3 \times 120 + 15 = 375 \text{ 次事务（严格 } \Theta(P^2)\text{）}$$

3. **`Ticket` 锁**：
   - 假设 `next_ticket` 与 `now_serving` 位于不同缓存行（避免两者间伪共享）。
   - 全部 16 核初始取票：`fetch_and_inc(&next_ticket)` 共产生 **16 次 `BusRdX`**（$O(P)$）。
   - 第 $k$ 个核解锁执行 `now_serving++`（剩余 $m = 16 - k$ 个等待核）：
     - 发起 **1 次 `BusRdX`** 失效全部 $m$ 个等待核的 `now_serving` 缓存行；
     - $m$ 个等待核重新读取 `now_serving` 产生 **$m$ 次 `BusRd`**，但**仅票号匹配的 1 个核进入临界区，其余 $m-1$ 个核绝不发起 `BusRdX`**！
   - 总事务数约 $16 + \sum_{k=1}^{15}(1 + (16 - k)) = 16 + 15 + 120 = 151$ 次。虽然相比 `TTS` 消除了写惊群且常数降了一半以上，但渐近复杂度仍为 $\Theta(P^2)$。

4. **`MCS` 队列锁（目录点对点互连）**：
   - 16 核各自入队：每次执行 1 次 `atomic_exchange(tail, my_node)` 与 1 次链接 `pred->next = my_node`，共约 $2 \times 16 = 32$ 次点对点事务。
   - 第 $k$ 个核解锁：仅点对点修改 `my_node->next->locked = 0`（1 次独占写 + 后继核 1 次读缺失感知变化 = **2 次点对点事务**），完全不惊动队列中其他 $m - 1$ 个核心！
   - 16 轮完整交接总事务数仅约 $32 + 2 \times 15 = 62$ 次，严格为 **$\Theta(P)$**（每次交接 **$O(1)$**），当扩展到 $P = 64$ 或 $128$ 核时优势呈数量级放大。
{% enddetails %}

{% details 深度推导题 2：三大经典 Litmus Test（SB / MP / IRIW）在 SC、x86 TSO、PSO、ARMv8 下的行为判定 %}
**题目**：初始所有共享内存变量均为 `0`。判断下列三个经典 Litmus Test 中的“目标异常结果”在 **SC、x86 TSO、PSO、ARMv8（Relaxed）** 四种模型下**是否可能发生**，并给出修复所需的最小 C++11 内存序。

**(A) Store Buffering（SB / Dekker）**：
- T0: `x = 1; r1 = y;` | T1: `y = 1; r2 = x;`
- 目标异常结果：`r1 == 0 && r2 == 0`

**(B) Message Passing（MP）**：
- T0: `data = 1; flag = 1;` | T1: `r1 = flag; r2 = data;`
- 目标异常结果：`r1 == 1 && r2 == 0`

**(C) Independent Reads of Independent Writes（IRIW，测试多拷贝写原子性）**：
- T0: `x = 1;` | T1: `y = 1;`
- T2: `r1 = x; r2 = y;` | T3: `r3 = y; r4 = x;`
- 目标异常结果：`r1 == 1 && r2 == 0 && r3 == 1 && r4 == 0`（即 T2 认为 `x` 先于 `y` 写入，而 T3 认为 `y` 先于 `x` 写入）

**完整推导与解答**：

| Litmus Test | 异常结果 | SC | x86 TSO | PSO | ARMv8 (Relaxed) | 最小 C++11 修复方案 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **(A) SB (Dekker)** | `r1=0, r2=0` | 不可能 | **可能** | **可能** | **可能** | 四个操作全部升级为 **`memory_order_seq_cst`**（仅用 `release`/`acquire` **不足以**禁止 `W → R` 重排！） |
| **(B) MP** | `r1=1, r2=0` | 不可能 | 不可能 | **可能** | **可能** | `flag.store(1, memory_order_release)` 配对 `flag.load(memory_order_acquire)`；`data` 可保持普通变量 |
| **(C) IRIW** | `r1=1,r2=0,r3=1,r4=0` | 不可能 | 不可能 | 不可能（多拷贝原子） | **可能**（若无屏障导致 $R \to R$ 重排） | 全部四个变量操作使用 **`memory_order_seq_cst`**（仅用 `acquire`/`release` 无法强迫 T2 与 T3 对两个无关写达成全局一致序） |

**核心原理拆解**：
1. **为何 (A) 中 `release`/`acquire` 无法修复 Dekker？**
   `release` 仅阻止**其前**操作下移，`acquire` 仅阻止**其后**操作上移；而在 `x.store(1, release); r1 = y.load(acquire);` 中，`store(release)` 与随后的 `load(acquire)` 之间**允许发生 $W \to R$ 跨越**（两者合并后不构成全屏障！）。因此 Dekker 必须使用 `memory_order_seq_cst`（或在两者之间插入 `std::atomic_thread_fence(std::memory_order_seq_cst)`）。
2. **为何 (C) 在 x86 TSO 上不可能但在无屏障 ARMv8 上可能？**
   - 在 x86 TSO 上，一方面硬件保证**多拷贝原子性（Multi-Copy Atomicity）**（某核的写一旦离开 Store Buffer 对任一其他核可见，即对所有其他核可见），另一方面硬件严格禁止 $R \to R$ 重排；假设 `r1=1, r2=0` 说明 `x=1` 全局提交早于 `y=1`，则 T3 读到 `r3=y=1` 后再顺序读 `x` 必然看到 `r4=1`，不可能为 `0`。
   - 而在 ARMv8 上（尽管 ARMv8.2+ 架构规范已转向多拷贝原子，但**不加屏障的普通 `LDR`** 允许核心乱序执行 $R_x \to R_y$）：T2 可先投机执行 `r2 = y (0)` 再执行 `r1 = x (1)`，T3 可先投机执行 `r4 = x (0)` 再执行 `r3 = y (1)`，因此异常结果在无屏障 ARMv8 上真实可见！
{% enddetails %}

{% details 深度推导题 3：实战排障——修复同时存在弱序漏洞与伪共享的生产者-消费者队列 %}
**题目**：某工程师编写了如下单生产者-单消费者（SPSC）无锁标志传递与计数代码，在 x86 调试构建下勉强通过测试，但迁移到 ARM64 服务器并开启 `-O3` 后频繁发生**死循环、偶发读到旧数据且多队列并发吞吐暴跌**。请诊断代码中的**全部 3 类系统级缺陷**，并给出零数据竞争、无伪共享的工业级 C++11 修复实现。

```cpp
struct Channel {
    int payload;
    int ready;       // 0 = empty, 1 = full
    long rx_count;   // 消费者私有统计计数
    long tx_count;   // 生产者私有统计计数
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

1. **缺陷 1（编译器重排与寄存器提升导致 `-O3` 死循环 + 数据竞争 UB）**：
   `ready` 是普通非原子 `int`。在 `-O3` 下，编译器会将 `while (ch->ready == 0) {}` 中的 `ch->ready` 提升至寄存器只读一次，直接变成永久死循环；同时两线程对 `ready` 与 `payload` 构成 C++11 未定义行为（Data Race）。
2. **缺陷 2（ARM64 弱内存一致性重排导致读到陈旧 `payload`）**：
   即便把 `ready` 改成 `volatile` 或 `memory_order_relaxed`，在 ARM64 上：
   - 生产者端 `ch->payload = val` 与 `ch->ready = 1` 可发生 $W \to W$ 重排；
   - 消费者端 `int v = ch->payload` 可被乱序引擎提前到 `while (ch->ready == 0)` 之前（$R \to R$ 重排），而且 `ch->ready = 0` 也可能提前越过 `int v = ch->payload`（$R \to W$ 重排），导致生产者覆盖尚未读完的 `payload`！
3. **缺陷 3（结构体紧凑布局导致的严重伪共享）**：
   `payload`、`ready`、`rx_count`、`tx_count` 全部挤在同一个 64 字节缓存行内！生产者高频更新 `tx_count++` 会不断将消费者正在读取/写入的 `rx_count` 与 `ready` 缓存行失效，引发剧烈 `M ↔ I` 乒乓效应。

**修复方案（C++11 Acquire-Release 同步 + 64B 缓存行隔离）**：

```cpp
#include <atomic>
#include <cstddef>

constexpr std::size_t CACHE_LINE = 64;

struct alignas(CACHE_LINE) Channel {
    // 共享通信区：仅由 Acquire-Release 严格定序
    int payload = 0;
    std::atomic<int> ready{0};

    // 按独立缓存行隔离生产者与消费者的私有热点计数器，彻底消除伪共享
    alignas(CACHE_LINE) long tx_count = 0;
    alignas(CACHE_LINE) long rx_count = 0;
};

// Producer (Core 0)
void produce(Channel* ch, int val) {
    // Acquire：确保在确认消费者已读完上一条 payload 后，再写入新 payload（禁止向下重排）
    while (ch->ready.load(std::memory_order_acquire) == 1) {}
    ch->payload = val;
    // Release：确保 payload 写入全局可见后，再将 ready 置 1 发布（禁止向上重排）
    ch->ready.store(1, std::memory_order_release);
    ch->tx_count++; // 独占缓存行，L1 M 态 4 周期命中，不干扰 Core 1
}

// Consumer (Core 1)
int consume(Channel* ch) {
    // Acquire：与生产者的 store(1, release) 建立 Happens-Before，确保看到最新 payload
    while (ch->ready.load(std::memory_order_acquire) == 0) {}
    int v = ch->payload;
    // Release：确保本地读完 payload 后，再置 ready = 0 通知生产者可覆写
    ch->ready.store(0, std::memory_order_release);
    ch->rx_count++; // 独占缓存行，L1 M 态 4 周期命中，不干扰 Core 0
    return v;
}
```

**正确性验证（SC-for-DRF）**：
- `produce` 写 `payload` $\xrightarrow{\text{po}}$ `ready.store(1, release)` $\xrightarrow{\text{sw}}$ `ready.load(acquire) == 1` $\xrightarrow{\text{po}}$ `consume` 读 `payload` $\xrightarrow{\text{po}}$ `ready.store(0, release)` $\xrightarrow{\text{sw}}$ 下一轮 `produce` 的 `ready.load(acquire) == 0` $\xrightarrow{\text{po}}$ 下一次写 `payload`。
- 所有对 `payload` 的冲突访问均被严格的 Happens-Before 同步链隔离，**零 Data Race**；在 x86-64 上 `acquire`/`release` 编译为普通 `MOV` 零硬件屏障代价，在 ARM64 上精准编译为 `LDAR`/`STLR`，兼具最高性能与跨平台绝对正确性。
{% enddetails %}
