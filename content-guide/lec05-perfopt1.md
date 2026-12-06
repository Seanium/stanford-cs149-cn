在 [Lecture 04](../lec04-thoughtprocess/) 建立的并行化四步方法论（**分解 → 分配 → 编排 → 映射**）中，前一步解决了“如何重构算法暴露独立任务”的问题；本讲则正式进入性能调优的深水区，直面多核并行程序最常见也最隐蔽的失速根源：**工作分配（Work Distribution）与运行时任务调度（Scheduling）**。

本精学导读基于 **Stanford CS149 Lecture 05（Performance Optimization Part 1: Work Distribution and Scheduling）** 原版讲义从第一性原理彻底重构，贯通“优化三元博弈与负载均衡直觉 → 分配谱系与粒度最优闭式推导 → Fork-Join 与 Work-Span 理论 → Cilk Plus 无锁工作窃取微架构剖析 → 互动实验与硬核自测”五层脉络，并直接衔接 [Asst 1（Mandelbrot 调度实战）](../lab-asst1/)、[Asst 2（DAG 任务运行时）](../lab-asst2/) 与 [Lecture 06（访存局部性与通信界）](../lec06-perfopt2/)。

---

## 一、核心脉络与直觉建立：并行优化的三元博弈

### 1.1 第一性原理：三个相互拮抗的硬件优化目标

写出一个无数据竞争、无死锁的并行程序只是起点。在真实多核处理器上，并行程序的有效加速比几乎总被三个相互牵制的物理维度同时拉扯（Slide 3）：

```text
                        [ 1. 负载均衡 Load Balance ]
                        让全部硬件核心始终有活可干，消除末尾空转
                               /              \
       拆分更细粒度、引入      /                \      引入中心队列、互斥锁、
       动态调度以削平长尾     /                  \     跨核窃取，增加同步与调度开销
                            /                    \
  [ 2. 降低通信与保持局部性 ] -------------------- [ 3. 最小化额外工作 Overhead ]
  减少 Cache Miss 与跨核流量                        削减队列管理、锁争用与 Spawn 成本
```

这三项目标构成并行性能工程的**三元不可能三角**：
- **过度追求静态零开销**：虽然同步成本为零、局部性最好，但一旦任务耗时不均匀，就会在末尾形成严重的单核长尾拖尾（Straggler），让绝大多数核心闲置；
- **过度追求极细粒度动态均衡**：虽然末尾残差极小，但频繁进出共享任务队列会引入串行锁争用、跨核缓存行乒乓（Cache Line Ping-Pong）与额外指令开销，按 Amdahl 定律直接扼杀扩展性；
- **盲目跨核搬运任务**：虽然把空闲核心填满了，却打碎了热数据在 L1/L2 缓存中的时间与空间局部性，导致每条算术指令都在等待访存停顿。

本讲（PerfOpt Part I）专攻**负载均衡与调度管理开销之间的定量权衡**，下一讲 [Lecture 06](../lec06-perfopt2/) 则专攻**通信与访存局部性**。

<div class="intuition-box" markdown="1">
<div class="box-label">工程第一法则 · Tip #1（Slide 4）</div>

**永远先实现最简单的静态方案，实测剖析后再决定是否引入复杂调度。** 切忌在没有性能剖析数据（如分线程墙钟时间、核心利用率时间线、`perf` 采样）的情况下，一上来就手写锁队列或工作窃取框架。只有当实测明确呈现出“前段多核齐跑、尾段单核拖尾”的负载不均特征时，动态调度带来的额外复杂度才具备工程正收益。

</div>

### 1.2 负载不均如何按 Amdahl 定律截断加速比？

理想并行执行要求所有 $P$ 个处理器同时开工、同时收工（Slide 5）。设总工作量为 $W$，实际落到处理器 $i$ 上的工作量为 $W_i$（满足 $\sum_{i=1}^P W_i = W$）。忽略同步开销时，并行总耗时由最慢的那个核心决定：

$$T_P = \max_{1 \le i \le P} W_i$$

定义**负载不均因子**（Imbalance Factor）$\alpha = \frac{\max_i W_i}{W / P} \ge 1$，则加速比与并行效率立刻被钉死在：

$$\text{Speedup} = \frac{W}{\max_i W_i} = \frac{P}{\alpha}, \qquad \text{Efficiency} = \frac{1}{\alpha}$$

回到 Slide 5 的 4 核经典算例：$P_1, P_2, P_3$ 各承担 $1$ 份工作，$P_4$ 承担 $2$ 份工作。

- 总工作量 $W = 1 + 1 + 1 + 2 = 5$，平均负载 $W/P = 1.25$，最慢核心负载 $\max_i W_i = 2$，不均因子 $\alpha = 2 / 1.25 = 1.6$；
- 并行耗时 $T_4 = 2$：前 $1$ 单位时间 4 核满载，后 $1$ 单位时间只有 $P_4$ 独自运行——**整个并行程序有 50% 的运行时间退化为单核串行**；
- 实际加速比仅为 $S_4 = 5 / 2 = 2.5\times$，并行效率跌至 $62.5\%$；
- 映射到 [Lecture 04](../lec04-thoughtprocess/) 的 Amdahl 定律：拖尾部分无法被其余核心分摊的那 $1$ 份工作占总工作量 $W = 5$ 的比例为 $S = 1/5 = 0.2$，代入验证完全吻合：

$$\text{Speedup} = \frac{1}{S + (1 - S)/P} = \frac{1}{0.2 + 0.8/4} = 2.5\times$$

**第一性原理结论**：区区 20% 的全局额外串行工作量，就能让 4 核机器损失近 40% 算力；若是 64 核服务器，$S = 0.2$ 会把加速比死锁在 $4.7\times$ 以下，超过 92% 的硅片算力白白空转。

### 1.3 全讲知识图谱：从零开销静态映射到全分布式无锁调度

整讲内容沿“**先验知识递减 → 调度器自治度递增**”的主轴逐级演进：

| 演进层级 | 核心机制 | 解决的痛点 | 付出的代价与边界 | 对应讲义 |
| :--- | :--- | :--- | :--- | :--- |
| **L1 · 静态分配** | 连续分块（Blocked）/ 交错分块（Interleaved） | 零同步开销、纯下标算术映射 | 要求单任务成本可预测或统计均值一致 | Slides 6–9 |
| **L2 · 半静态分配** | 周期性剖析 + 重分区（Re-partition） | 应对缓慢漂移的物理/网格负载 | 重分区与数据迁移开销需跨多步摊销 | Slide 10 |
| **L3 · 中心动态队列** | 共享计数器 / 共享任务队列 + 粗化粒度 $G$ + LPT | 解决单任务耗时不可预测与末尾长尾 | 核数增大后临界区锁争用与缓存行乒乓饱和 | Slides 11–19 |
| **L4 · 分布式队列与 DAG** | 每核私有队列 + 工作窃取 + 显式依赖句柄 | 消除中心锁瓶颈，支持非独立任务图 | 需管理窃取协议与依赖拓扑就绪队列 | Slides 20–21 |
| **L5 · Fork-Join 运行时** | Cilk Plus 固定线程池 + 延续窃取 + Chase-Lev Deque + 贪心连接 | 高效调度动态递归分治树，保证 $S_P \le P \cdot S_1$ 与渐近最优时间 | 需编译器/运行时协同支持延续捕获与仙人掌栈 | Slides 23–63 |

---

## 二、工作分配策略谱系与任务粒度定量建模

### 2.1 静态分配的真实边界与统计均衡原理

首先纠正一个高频概念误区（Slide 6）：**静态分配（Static Assignment）绝不等于“编译期硬编码”**。只要工作到线程的映射规则在任务启动时仅根据输入规模 $N$ 与线程数 $P$ 等已知参数一次性决定，且**不依赖运行时各任务的动态完成快慢**，它就属于静态分配。其核心优势是运行时分配开销近乎为零（只需几条索引算术指令）。

静态分配在三种场景下均可获得极佳负载均衡（Slides 7–8）：
1. **等成本确定型**：所有任务耗时相同且数量已知（如 12 个等时任务分配给 4 核，每核 3 个）；
2. **异成本确定型**：各任务耗时不同但事先精确已知，启动前即可通过贪心装箱使各核总耗时持平；
3. **统计均衡型**：单个任务耗时存在波动，但统计分布可预测、相邻元素相关性规律清晰，给每核分配足量同分布样本即可借大数定律实现近似均衡。

![Slide 8：单个任务耗时参差不齐，但只要成本已知或统计均值可预测，静态分配给每个处理器分配等量任务即可在累计耗时上实现高度均衡](/assets/images/perfopt1_s08.png)

#### 深度解析：为何 PA1 Program 1（Mandelbrot）用静态交错分配就能接近线性加速？

在 [Asst 1](../lab-asst1/) 的 Mandelbrot 图像渲染中（Slide 9），高迭代白色区域集中在图像中部行，上下边缘几乎瞬间完成：
- 若采用**连续分块（Blocked）**，中间线程吃满高迭代行，上下边缘线程早早空转，4 核加速比常跌破 $2.5\times$；
- 若改为**按行交错（Interleaved / Cyclic）**，线程 $t$ 负责所有满足 $y \equiv t \pmod P$ 的扫描行。由于图像几何连续性，相邻行计算量高度相关，即 $C(y+1) \approx C(y)$。对任意两线程 $t_1, t_2$，其总工作量之差被相邻行的一阶差分严格压制：

$$\left| \sum_{k} C(kP + t_1) - \sum_{k} C(kP + t_2) \right| \le \sum_{k} \left| C(kP + t_1) - C(kP + t_2) \right| \ll \frac{W}{P}$$

与此同时，交错粒度保持在**整行**（数千像素，远大于 64 字节缓存行）而非单个像素，因此每条线程内部依然享有完整的横向 L1 空间局部性与连续 SIMD 向量访存，且彻底规避跨核伪共享（False Sharing）。

### 2.2 半静态分配：短期可预测负载的最优重平衡周期

在自适应网格加密（AMR，Adaptive Mesh Refinement）与分子动力学/粒子模拟中（Slide 10），网格密度或粒子空间分布随仿真时间演化，但每一步变化缓慢——**最近的过去是近期未来的高置信预测器**。此时采用**半静态分配**（Semi-Static Assignment）：在连续 $K$ 个仿真步内沿用静态分区（享受零调度开销与极佳缓存局部性），每隔 $K$ 步执行一次剖析与重分区。

<div class="formula-card" markdown="1">
<div class="box-label">定量推导 · 半静态最优重分区周期</div>

设每推进一个仿真步，负载漂移导致的最慢核额外拖尾时间以线性速率 $\delta$ 累积（第 $k$ 步拖尾损失约为 $(k-1)\delta$），而执行一次全局重剖析与数据重映射的固定开销为 $C_{\text{rebal}}$。若每 $K$ 步重平衡一次，则均摊到单步的额外总开销为：

$$\overline{\text{Overhead}}(K) = \frac{C_{\text{rebal}}}{K} + \frac{1}{K}\sum_{k=1}^{K}(k-1)\delta = \frac{C_{\text{rebal}}}{K} + \frac{K - 1}{2}\delta$$

对 $K$ 求导置零，得到**最优重平衡步数**与最小均摊开销：

$$K^* = \sqrt{\frac{2\,C_{\text{rebal}}}{\delta}}, \qquad \overline{\text{Overhead}}(K^*) \approx \sqrt{2\,C_{\text{rebal}}\,\delta}$$

**工程含义**：粒子/流场变化越缓慢（$\delta$ 越小）或跨核/跨节点迁移代价越高（$C_{\text{rebal}}$ 越大），重分区周期应按平方根拉长，切忌每步重排。

</div>

### 2.3 动态共享队列、临界区饱和与最优粒度 $G^*$ 闭式解

当单个任务的耗时彻底不可预测（例如 Slide 11 的素性检测 `test_primality(x[i])`：偶数一步返回，大素数需试除至 $\sqrt{x_i}$），或任务数量在运行时动态生成时，静态映射失效，必须引入**动态分配**（Dynamic Assignment）。

考察 Slide 14–15 的共享计数器工作分配代码（已修正原幻灯片细节）：

```cpp
// Slide 15 粗粒度动态任务分配（已修正原幻灯片内层下标与变量名笔误）
const int N = 1024;
const int GRANULARITY = 10;
int* x = new int[N];
bool* is_prime = new bool[N];

LOCK counter_lock;
int counter = 0;

// 所有工作线程执行同一 SPMD 循环
while (true) {
    int i;
    lock(counter_lock);          // --- 串行临界区开始（耗时 c_sync）---
    i = counter;
    counter += GRANULARITY;      // 一次原子领取 G 个元素（工程中可用 fetch_add）
    unlock(counter_lock);        // --- 串行临界区结束 ---

    if (i >= N) break;
    int end = std::min(i + GRANULARITY, N);
    for (int j = i; j < end; j++) {
        is_prime[j] = test_primality(x[j]);
    }
}
```

<div class="callout" markdown="1">
**原讲义代码细节纠偏（Slide 14–15）**：原幻灯片中存在三处小笔误——Slide 14–15 把待测整数数组类型写成了 `float* x`、声明数组为 `bool* prime` 却在循环内写 `is_prime`；最关键的是 Slide 15 内层循环写成了 `for (int j=i; j<end; j++) is_prime[i] = test_primality(x[i]);`（未将下标改为 `j`）。实战编码时务必注意循环索引为 `j`，否则会对 `x[i]` 重复计算 10 次并遗漏其余 9 个元素。
</div>

Slide 14 抛出一个极为关键的系统提问：**细粒度（`GRANULARITY = 1`）的锁开销到底是不是问题？** 答案不是拍脑袋的“是”或“否”，而取决于定量边界。

设总元素数 $N$、单元素平均耗时 $t_e$（总计算量 $W = N t_e$）、核数 $P$、每块粒度 $G$（总任务数 $M = N/G$），每次进出临界区领取任务的串行开销为 $c_{\text{sync}}$（包含锁获取/释放或 `atomic::fetch_add` 引发的 MESI 独占缓存行跨核迁移延迟）。

1. **临界区吞吐饱和硬边界（Serialization Wall）**：
   全部 $M = N/G$ 次领取必须在单一共享变量上**严格串行**执行，耗时 $T_{\text{crit}} = \frac{N}{G} c_{\text{sync}}$。只有当单任务平均计算时间严格大于 $P$ 倍临界区开销时，队列才不会成为全系统的吞吐瓶颈：

   $$G \cdot t_e > P \cdot c_{\text{sync}} \iff G > \frac{P \cdot c_{\text{sync}}}{t_e}$$

   **硬件洞见**：核数 $P$ 翻倍不仅让请求队列的并发线程翻倍，还会因跨 Core/Socket 互连跳数增加而推高单次缓存行迁移延迟 $c_{\text{sync}}$。这也是为什么中心共享队列在 4 核上表现良好，一到 64 核服务器上就彻底崩盘。

2. **尾部残差不均（Trailing Slop）**：
   假设临界区未饱和，最后一个大小为 $G$ 的任务被某核领走，其余 $P-1$ 个核心最坏情况下刚好完工只能干等。由列表调度平均/最坏残差可得末尾浪费时间约为：

   $$T_{\text{slop}} \approx \frac{P - 1}{P} \cdot G \cdot t_e$$

3. **最优固定粒度 $G^*$ 闭式解**：
   将理想并行计算时间、串行同步开销与尾部残差相加：

   $$T(G) \approx \frac{N t_e}{P} + \underbrace{\frac{N}{G}\,c_{\text{sync}}}_{\text{随 } G \text{ 缩小而激增}} + \underbrace{\frac{P - 1}{P}\,G\,t_e}_{\text{随 } G \text{ 增大而激增}}$$

   令 $\frac{dT}{dG} = -\frac{N c_{\text{sync}}}{G^2} + \frac{P-1}{P} t_e = 0$，解得精确的“甜蜜点”粒度：

   $$G^* = \sqrt{\frac{P}{P - 1} \cdot \frac{N \cdot c_{\text{sync}}}{t_e}}$$

   代回目标函数，此时同步项与尾部残差项恰好相等，最小总额外开销为 $2\sqrt{\frac{P-1}{P} N t_e c_{\text{sync}}}$。这从数学上严格证明了 Slide 16 的核心原则：**粒度选择必须同时认识负载（$N, t_e$）与机器（$P, c_{\text{sync}}$）**——单元素计算越轻、锁竞争越贵，最优块粒度 $G^*$ 必须越大。

> **工程进阶 · OpenMP 动态调度的三种武器**：固定块 `schedule(dynamic, G)` 只能在全程折中；而 **Guided Self-Scheduling（`schedule(guided)`）** 在剩余迭代数 $R$ 很大时派发大块（典型块大小 $\lceil R / (2P) \rceil$）以最小化同步次数，临近收尾时将块大小指数级缩小至下限，把同步开销与尾部残差同时压低。这也是 [Asst 1 Program 3](../lab-asst1/)（Slide 13）中将问题切分为远多于核心数的 ISPC Task 能显著提速的底层原理。

### 2.4 长任务优先调度（LPT）与 Graham 列表调度界

即使任务粒度已经确定，如果队列中潜伏着耗时极长的“长杆任务（Long Pole）”，派发顺序本身就足以决定加速比生死。

![Slide 17：共享工作队列中的 16 个任务，最右侧包含一个极长的任务；若调度器按从左到右的顺序依次派发，该超长任务将在最后阶段启动，导致其余核心严重空转](/assets/images/perfopt1_s17.png)

Slide 17–19 展示了面对偏斜任务分布时的两条解决路径：
- **路径 A · 继续切分长任务**（Slide 18）：把长任务拆细，缩短长杆相对总耗时的占比。但受双重限制：一是抬高同步与调度开销，二是**某些长任务本质上是强依赖串行链，物理上无法再拆**；
- **路径 B · 长任务优先调度（Longest Processing Time first，LPT）**（Slide 19）：利用先验耗时估计按降序排列任务，**第一时间把最长任务派发出去**，随后用大量短任务不断填补其余核心的空隙，把结尾的“锯齿残差（Slop）”抹平。

调度理论中的 **Graham 列表调度定理**给出了这一直觉的严格性能保证（设离线最优完工时间为 $T^*$）：

| 队列派发策略 | 最坏情况完工时间上界 | 极限退化（$P \to \infty$） | 先验信息需求 |
| :--- | :--- | :--- | :--- |
| **任意顺序列表调度（FIFO / 随机，Slide 18）** | $T_{\text{list}} \le \left(2 - \dfrac{1}{P}\right) T^*$ | 最坏慢至最优解的 **$2\times$**（损失 50% 性能） | 无 |
| **长任务优先调度（LPT，Slide 19）** | $T_{\text{LPT}} \le \left(\dfrac{4}{3} - \dfrac{1}{3P}\right) T^*$ | 最坏不超过最优解的 **$1.33\times$** | 需要任务相对耗时估计或启发式排序 |

### 2.5 走向分布式队列与显式 DAG 任务依赖图

当核心数达到数十甚至上百时，单一中心队列即使调大粒度 $G$ 仍会遭遇总线争用与局部性丧失。Slide 20–21 引出两大现代并行运行时核心基础设施：
1. **每线程私有队列 + 工作窃取**（Slide 20）：每个工作线程默认从**自己的本地队列**推入和弹出任务（无跨核同步）；仅当本地队列耗尽变空时，才去其他线程的队列中**窃取**（Steal）任务。
2. **显式任务依赖图（DAG）调度**（Slide 21）：真实计算中的任务往往并非彼此独立。任务系统通过返回任务句柄（Handle）建立有向边：
   ```cpp
   foo_handle = enqueue_task(foo);             // 无前置依赖，立刻进入就绪队列
   bar_handle = enqueue_task(bar, foo_handle); // 仅当 foo 完成后，bar 才解锁就绪
   ```
   这套“依赖计数器 + 就绪队列 + 拓扑解锁”机制，正是 [Asst 2](../lab-asst2/) 中 `runAsyncWithDeps()` 异步任务图执行引擎的直接蓝本。

---

## 三、Fork-Join 抽象、Work-Span 理论与并行松弛度

### 3.1 Cilk Plus 编程抽象：解耦“可并行性”与“硬件调度”

面对快速排序、归并排序、树遍历、稀疏求解等**动态递归分治算法**（Slide 26），传统数据并行（如 `omp parallel for`、ISPC `foreach`）和手写静态线程池（`std::thread`）都显得笨拙。**Fork-Join 并行模型**（本讲以 MIT 发起的 **Cilk Plus** 为例）仅用两个关键字就能精准表达嵌套递归并行性（Slides 27–30）：

- `cilk_spawn foo(args);`：**派生（Fork）**——声明子函数 `foo()` **可以**与调用者后续代码（延续，Continuation）并发执行；
- `cilk_sync;`：**汇合（Join）**——阻塞当前函数的后续推进，直到当前函数内**全部已派生的子调用**均执行完毕（注意：每个包含 `cilk_spawn` 的函数在返回前都有一条**隐式 `cilk_sync`**，保证函数返回时所有子工作均已收敛）。

<div class="intuition-box" markdown="1">
<div class="box-label">核心概念辨析 · 串行消除性质（Serial Elision，Slide 30）</div>

**课堂必考问题**：如果某个 Cilk 实现把 `cilk_spawn foo()` 完全等价地编译为普通同步函数调用 `foo()`，该实现是否**语义正确**？
**答案：100% 正确！** 因为 `cilk_spawn` 表达的是**许可（may run concurrently）**而非**强制并行（must run concurrently）**；把一个合法 Cilk 程序中的所有 `cilk_spawn` 和 `cilk_sync` 删去后得到的普通 C++ 程序（称为 Serial Elision），永远是它的一种合法执行序。反之，`cilk_sync` 则是**强约束（must complete before proceeding）**，运行时绝不能违反。这一特性极大地简化了程序调试——先用串行版本验证逻辑正确性，再开启并行调度。

</div>

#### 代码风格陷阱（Slide 29）：切忌冗余双 Spawn

比较下面两段逻辑完全等价的代码：

```cpp
// 推荐写法：1 次 spawn，当前线程直接执行 bar()
cilk_spawn foo();
bar();
cilk_sync;

// 反模式：2 次 spawn，额外浪费 1 次派生与压栈管理开销，并行度却毫无增加！
cilk_spawn foo();
cilk_spawn bar();
cilk_sync;
```

同理，在 $k$ 路并发分支（`foo`, `bar`, `fizz`, `buzz`）中，只需派生前 $k-1$ 个分支，最后一个分支永远直接由调用线程同步执行。

### 3.2 DAG 上的 Work-Span 模型、Brent 定理与 Parallel Slack ≈ 8 证明

要严格衡量任意 Fork-Join 程序的并行上限，需要将动态执行过程建模为有向无环图（DAG）：每个节点代表单位指令，边代表顺序、派生与同步依赖。定义三个核心不变量：

- **总工作量（Work，$T_1$）**：全图所有节点耗时之和，等于单核串行执行总时间；
- **关键路径长度（Span / Depth，$T_\infty$）**：从入口到出口的最长依赖路径耗时，等于拥有无穷多核时的物理最短耗时；
- **平均并行度（Parallelism，$\bar{P}$）**：$\bar{P} = T_1 / T_\infty$，代表算法能有效喂饱的最大平均核数。

任何调度器在 $P$ 核上都无法突破两条物理下界：

$$T_P \ge \frac{T_1}{P} \quad (\text{Work Law}), \qquad T_P \ge T_\infty \quad (\text{Span Law})$$

而只要调度器满足**贪心性**（只要存在就绪任务就不允许核心空闲），经典的 **Brent 定理**保证其完工时间存在严格上界；进一步，Blumofe 与 Leiserson 证明了 **Cilk 随机工作窃取调度器**在完全分布式无全局锁的条件下，依然能达到渐近最优的期望运行时间与极低窃取通信次数：

$$T_P \le \frac{T_1}{P} + T_\infty \quad (\text{Brent 定理}), \qquad \mathbb{E}[T_P] = \frac{T_1}{P} + O(T_\infty), \qquad \mathbb{E}[\text{Steals}] = O(P \cdot T_\infty)$$

<div class="formula-card" markdown="1">
<div class="box-label">定量证明 · 为何 Parallel Slack ≈ 8 是黄金经验值？（Slide 32）</div>

Slide 32 将**并行松弛度**（Parallel Slack）定义为程序暴露的独立并行度与机器硬件并发能力之比，即 $\text{Slack} = \frac{\bar{P}}{P} = \frac{T_1}{P \cdot T_\infty}$。将其直接代入 Brent 上界：

$$T_P \le \frac{T_1}{P} + T_\infty = \frac{T_1}{P}\left(1 + \frac{P \cdot T_\infty}{T_1}\right) = \frac{T_1}{P}\left(1 + \frac{1}{\text{Slack}}\right)$$

由此立得并行效率的严格下界：

$$\text{Efficiency} = \frac{T_1}{P \cdot T_P} \ge \frac{1}{1 + 1/\text{Slack}}$$

- 当 $\text{Slack} = 1$ 时，最坏耗时高达理想时间的 $2\times$（效率保底仅 $50\%$）；
- 当 **$\text{Slack} = 8$** 时，最坏耗时不超过理想时间的 $1.125\times$，**并行效率稳稳守住 $\ge 88.9\%$**；
- 若盲目把 $\text{Slack}$ 推到 $1000$，理论效率上限仅从 $88.9\%$ 挤到 $99.9\%$，但单任务粒度缩小了 $125\times$，`cilk_spawn` 调度开销与缓存冷启动代价反而让实测时间反超！

</div>

### 3.3 实战代码剖析：并行快排的关键路径天花板与分治 Work 生成

#### 案例一：Cilk Plus 并行快速排序与隐形 Span 瓶颈（Slide 31）

![Slide 31：带 PARALLEL_CUTOFF 串行截断的 Cilk Plus 并行快速排序代码及其动态递归分治 DAG；问题规模小到阈值以下时回退至 std::sort 以避免 spawn 管理开销压倒并行收益](/assets/images/perfopt1_s31.png)

剖析 Slide 31 的代码实现与性能边界（注：原幻灯片右分支实参写为 `last`，实际应为函数形参 `end`）：

```cpp
void quick_sort(int* begin, int* end) {
    if (begin >= end - PARALLEL_CUTOFF) {
        std::sort(begin, end);        // 粒度截断：小区间回退串行排序，省去 spawn 开销
    } else {
        int* middle = partition(begin, end); // <-- 串行划分：耗时 Theta(n)！
        cilk_spawn quick_sort(begin, middle);
        quick_sort(middle + 1, end);  // 右分支直接由本线程执行，避免双 spawn
    }                                 // 函数末尾存在隐式 cilk_sync
}
```

这段优雅的 10 行代码隐藏着两个极具深度的系统工程洞见：
1. **粒度截断（`PARALLEL_CUTOFF`）是性能生命线**：若一直递归派生到单个元素，叶节点数量高达 $O(n)$，每次排序几个整数却要付出 `cilk_spawn` 与分治栈帧代价，并行版甚至比单核 `std::sort` 还慢；将阈值设为几千元素（如 2048–8192），既保证了足够的 Parallel Slack，又把绝大多数叶节点工作交给了缓存极友好的串行 `std::sort`。
2. **串行 `partition()` 是不可逾越的 Span 天花板**：尽管左右递归子调用完全并行，但顶层那一次串行 `partition(begin, end)` 必须完整扫描全部 $n$ 个元素后，左右子任务才能启动！因此在理想均分下，Span 满足递推式：

$$T_\infty(n) = T_\infty(n/2) + \Theta(n) \implies T_\infty(n) = \Theta(n)$$

总工作量 $T_1(n) = \Theta(n \log n)$，于是平均并行度被死锁在：

$$\bar{P} = \frac{T_1(n)}{T_\infty(n)} = \Theta(\log n)$$

即使 $n = 10^7$，$\log_2 n \approx 23$，这意味着一旦部署到 64 核或 GPU 上，顶层串行划分就会彻底限制加速比！要想突破这一天花板，必须在 [Lecture 08（数据并行与 Scan 原语）](../lec08-dataparallel/) 中用**并行 Prefix Sum / Filter** 重写 `partition()`，将单层划分的 Span 从 $\Theta(n)$ 压至 $\Theta(\log n)$，把整棵快排树的 Span 降至 $\Theta(\log^2 n)$（或期望 $\Theta(\log^3 n)$）。

#### 案例二：为何并行循环必须用二分分治而非线性 `for` Spawn？（Slide 50）

![Slide 50：左侧线性循环每次只派生一个任务，Span 高达 Theta(N)，工作生成彻底串行；右侧二分分治 recursive_for 并行分裂区间，Span 降至 Theta(log N)，能在对数轮窃取内瞬间填满全部核心](/assets/images/perfopt1_s50.png)

对比 Slide 50 中功能完全相同的两段代码（假设执行 $N$ 次 `foo(i)`，单次耗时 $t_f$，派生开销 $t_s$，叶粒度截断为 $G$）：

- **左侧反模式（线性 `for` Spawn）**：
  - 每次循环必须先完成上一次 `cilk_spawn` 才能推进到下一个 `i`，整个循环控制流是一条长为 $N$ 的串行链；
  - Work：$T_1 = N(t_f + t_s)$；**Span**：$T_\infty = N t_s + t_f = \Theta(N)$；
  - 平均并行度 $\bar{P} = \frac{N(t_f + t_s)}{N t_s + t_f} \approx 1 + \frac{t_f}{t_s}$——**完全不随数据规模 $N$ 增长**！若 `foo(i)` 很轻量（如 $t_f = 5 t_s$），哪怕 $N = 10^8$、64 核满配，理论加速比也永远卡死在 $6\times$ 以下！
- **右侧工业标准（二分分治 `recursive_for`）**：
  - 这正是 Cilk 的 `cilk_for` 编译器底层展开成的真实代码结构！空闲核心窃取右半区间 `[mid, end)` 后，自己立刻也能继续二分派生，**工作生成速率按 $2^k$ 指数级并行扩张**；
  - Work：$T_1 = N t_f + (N/G - 1) t_s$；**Span**：$T_\infty = \log_2(N/G) \cdot t_s + G \cdot t_f = \Theta(\log N)$；
  - 只需 $O(\log_2 P)$ 轮窃取即可瞬间填满全部 $P$ 个处理器核心。

<div class="callout" markdown="1">
**原讲义致命 Bug 纠偏（Slide 50 `mid` 写法）**：Slide 50 右侧代码片段将中点写作 `int mid = (end - start) / 2;`。只要 `start > 0`（例如右半区 `[N/2, N)`），`(end - start) / 2` 会算出 `N/4 < start`，直接导致区间错位与无限死循环！生产代码必须写作 **`int mid = start + (end - start) / 2;`**，既保证 `start < mid < end` 恒成立，又防止 `(start + end) / 2` 的有符号整数溢出。
</div>

---

## 四、Cilk Plus 工作窃取运行时：硬件级微架构剖析

### 4.1 固定工作线程池 vs 朴素 `pthread_create`（Slides 33–34）

为什么不能把每个 `cilk_spawn` 简单翻译成一次 `pthread_create()`、把 `cilk_sync` 翻译成 `pthread_join()`？在真实操作系统与 CPU 硬件上，这种朴素实现会遭遇四重灾难（Slide 33）：
1. **重量级创建开销**：每次 `pthread_create` 陷入内核分配线程控制块与数 MB 虚拟栈空间，耗时数万周期；
2. **严重超额订阅（Oversubscription）**：百万次递归派生会制造远超物理核数的 OS 线程；
3. **频繁内核上下文切换**：时间片抢占保存/恢复全套架构寄存器，吞噬有效算力；
4. **缓存工作集膨胀**：大量并发活跃线程互相驱逐彼此的 L1/L2/L3 缓存行，彻底毁掉局部性。

**Cilk 的解法**（Slide 34）：运行时维护一个大小严格等于**机器硬件执行上下文数**（例如 4 核超线程笔记本为 8 线程）的**固定工作线程池**（通常在首次 `cilk_spawn` 时惰性初始化，ISPC 任务池采用相同策略）。操作系统层面永不超额订阅，成千上万个逻辑 `cilk_spawn` 全部在用户态轻量级地复用这 $P$ 个工作线程：

```cpp
// 每个固定工作线程的主调度循环
while (work_exists()) {
    Task work = get_local_or_steal_work();
    work.run();
}
```

### 4.2 Continuation Stealing vs Child Stealing：为何空间界生死攸关？

当 Thread 0 执行到 `cilk_spawn foo(); bar(); cilk_sync;` 时，眼前有两份可并发执行的工作：**派生子任务（Spawned Child）**`foo()` 与**调用者延续（Continuation）**`bar()`。本地线程先执行哪一个，把哪一个压入工作队列等待窃取（Slides 41–44）？

| 对比维度 | Continuation Stealing（先跑子任务，Cilk 采用） | Child Stealing（先跑延续，常见简易线程池采用） |
| :--- | :--- | :--- |
| **入队对象与本地动作** | 将**延续 `bar()`** 入队，本地线程立刻执行 **`foo()`** | 将**子任务 `foo()`** 入队，本地线程立刻推进 **`bar()`** |
| **调用图遍历序** | **DFS（深度优先）**，无窃取时与串行消除版执行序完全一致 | **BFS（广度优先）**，先一口气展开全树所有子任务 |
| **循环 `for(0..N) spawn` 队列占用** | 队内始终仅有 **1 个延续项**（`cont: i=k`） | 一次性向队列塞满 **$N$ 个任务对象**（$O(N)$ 内存） |
| **最坏空间上界** | 严格证明 **$S_P \le P \cdot S_1$**（$S_1$ 为单核串行最大栈深） | 可能达到 **$O(N)$ 甚至指数级队列爆炸**（极易 OOM） |
| **L1/L2 缓存局部性** | **极佳**：紧邻处理当前热栈帧与刚分区完毕的子数组 | **较差**：频繁堆分配闭包并不断在树宽方向跳跃 |
| **实现门槛** | 较高（需编译器介入保存延续寄存器状态与仙人掌栈） | 较低（纯用户态 C++/Rust 库打包 Lambda 即可实现） |

**$S_P \le P \cdot S_1$ 空间界的直觉证明**（Slide 44）：在 Continuation Stealing 策略下，任意时刻系统内恰好只有 $P$ 个活跃工作线程。每个线程都像一台独立的单核串行机一样，沿递归树做**深度优先**探索——它在任意时刻持有的活跃调用栈与待窃取延续链深度，绝不会超过单核串行执行整棵树时的最大栈深 $S_1$。将 $P$ 个工作线程的栈空间求和，全系统活跃存储空间严格受限于 $P \cdot S_1$。

### 4.3 Chase-Lev 无锁双端队列与顶部窃取三大黄金法则

跟踪 Slide 45–49 中对 200 元素执行并行快排的过程：Thread 0 持续沿左子树深度下潜，正在处理 `0–25`，此时其私有队列自顶向下依次躺着 `cont: 101-200`（最浅层最大右子树）、`cont: 51-100`、`cont: 26-50`（最深层最新右子树）。

当空闲的 Thread 1 和 Thread 2 前来窃取时，应该偷哪一端？Cilk 将每个工作线程的私有队列实现为**无锁双端队列（Chase-Lev Work-Stealing Deque）**：
- **本地线程（Owner）**：只在**尾部**（Bottom）做 **LIFO** 压入与弹出；
- **远端窃取线程（Thief）**：随机挑选一名受害者（Random Victim Selection），只从其**头部**（Top）做 **FIFO** 窃取。

```text
  Thread 0 私有双端队列（Chase-Lev Lock-Free Deque）内存布局
  ================================================================================

    Remote Thieves（远端随机窃取者）                     Local Owner（Thread 0 本尊）
    ┌──────────────────────────────┐                   ┌──────────────────────────────┐
    │  FIFO steal()：从 top 窃取     │                   │ LIFO push() / pop()：操作 bottom│
    │  必须用 atomic CAS 仲裁竞争    │                   │ 常规路径仅需普通读写，零锁！    │
    └──────────────┬───────────────┘                   └──────────────┬───────────────┘
                   │ steal()                                          │ push() / pop()
                   ▼                                                  ▼
          +--------+----------------+----------------+----------------+--------+
    环形槽 |  ...   |  cont: 101-200 |  cont: 51-100  |  cont: 26-50   |  空位   |
          +--------+----------------+----------------+----------------+--------+
                   ▲                                                  ▲
                   │                                                  │
                top (head)                                      bottom (tail)
          [递归树最浅层 · 最大工作块]                          [递归树最深层 · 最热 L1 数据]

  ================================================================================
  硬件缓存一致性与无锁同步边界剖析（衔接 Lecture 14 / 15 / 16）：
  1. 队列元素数 >= 2（bottom - top >= 2）：
     - Owner 只改 bottom，Thief 只改 top，两者物理分离；
     - 用 64B Cache Line Padding 隔离 top 与 bottom，彻底消除 False Sharing！
     - Owner 的 push() 仅需写入数组槽位 + release-store(bottom + 1)，零 CAS 开销。
  2. 队列元素数 == 1（bottom - top == 1，唯一临界冲突点）：
     - Owner 执行 pop() 先递减 bottom，再插 StoreLoad 内存屏障（x86 mfence / seq_cst）
       后读取 top；若发现 bottom == top，必须与潜在 Thief 通过 atomic CAS(top, t, t+1)
       一决胜负，保证这最后 1 个任务绝不会被两核重复执行！
```

这张底层微架构图一次性揭示了 Slide 49 总结的**顶部窃取三大黄金优势**：
1. **单次窃取最大工作量（最小化全系统窃取次数）**：留在 `top` 端的一定是递归树最浅层的最大子树（如 `101-200`）。窃取者偷走后能就地分裂出大量本地子任务自给自足，将全程序期望窃取总数压制在极低的 $O(P \cdot T_\infty)$；
2. **最大化缓存局部性**：Thread 0 刚做完 `partition(0, 50)` 得到 `0-25` 和 `26-50`，排完 `0-25` 立刻从 `bottom` 弹出 `26-50`，此时 `26-50` 仍在当前核心的 L1/L2 缓存中温热驻留；
3. **最小化跨核同步与缓存一致性流量**：绝大多数时间里，Owner 在私有独占（MESI **M** 状态）的 `bottom` 端自由出入，与远端窃取者互不碰面；仅当队列仅剩最后 1 个元素时才需要原子 CAS 裁决。

### 4.4 `cilk_sync` 惰性描述符、贪心连接与 Work-First 原则

传统 `pthread_join()` 一旦遇到未完成的子线程就会阻塞休眠，带来内核切换甚至在固定线程池上引发死锁（若 $P$ 个线程全卡在 `join` 上等待队列里无人执行的子任务）。Cilk 如何用固定 $P$ 个工作线程实现**永不阻塞、永不死锁且快路径零开销**的 `cilk_sync`？（Slides 51–62）

答案是两条精妙机制的协同：

1. **无窃取零开销快路径（Slide 52）**：
   如果代码块 `A` 内派生的任务从未被其他线程偷走，运行时**根本不在堆上创建任何同步数据结构**。本地线程执行完所有子任务抵达 `cilk_sync` 时，只需一次极廉价的检查确认未被窃取，`cilk_sync` 直接退化为 **no-op（空操作）**！
2. **窃取慢路径：惰性描述符与贪心连接（Slides 53–61）**：
   只有当某空闲线程（如 Thread 1）真正成功窃取了块 `A` 的延续时，运行时才**惰性分配**块 `A` 的同步描述符（Descriptor），记录两个原子计数器 `spawn`（已派生未回收数）与 `done`（已完成数），并在原线程队列槽位打上 `STOLEN (id=A)` 标记：
   - **永不原地等待**：当 Thread 0 跑完 `foo(0)` 回退看到槽位已被标记为 `STOLEN`，它将描述符 `done` 加 1；只要发现 `done < spawn`，Thread 0 **绝不阻塞或自旋等待**，而是立刻释放当前执行帧，化身空闲 Worker 继续去偷别的任务（Slide 57–58）；
   - **最后完工者接管（Last-Man-Out / Greedy Join）**：每当某个线程完成该块的最后一个未决子任务、使 `done == spawn`（如 Slide 60–61 中 Thread 2 完成 `foo(9)` 使 `spawn: 10, done: 10`）时，**就由这最后完工的线程（Thread 2，而非当初发起循环的 Thread 0！）直接恢复延续、跨越 `cilk_sync` 执行后续 `bar()` 并释放描述符**！

<div class="takeaway" markdown="1">
**系统架构铁律 · 工作优先原则（Work-First Principle）**：Cilk 将全部设计复杂度倾泻在**极罕见的窃取慢路径**上（堆分配描述符、维护仙人掌栈帧、原子计数仲裁），从而换取**占据 99%+ 执行时间的本地无窃取快路径**几乎零开销（通常仅比原生 C++ 函数调用多几条指令）。在高性能运行时设计中，“让慢路径扛重担、让快路径如飞”是跨越 Cilk、Intel TBB、Go GMP 调度器与 Rust Tokio 的通用设计圣经。
</div>

---

## 五、高频工程误区（Pitfalls）与性能诊断清单

在 CS149 作业、面试与工业级并发调优中，以下六类误区出现频率最高：

1. **误区一：把“静态分配”误解为“编译期写死”**
   只要映射公式在任务开始前由 `N` 和 `P` 确定且不随运行时耗时动态调整，就属于静态分配。只要负载具备统计均匀性或相邻空间相关性（如 Mandelbrot 行交错），静态分配往往以零开销击败复杂的动态线程池。
2. **误区二：忽视临界区饱和阈值，盲目追求细粒度动态调度**
   若 $G \cdot t_e \le P \cdot c_{\text{sync}}$，加大核数不仅不会提速，反而会因多核 L1 缓存行乒乓导致总耗时倒退。调优时务必先估算单元素耗时 $t_e$ 与临界区开销 $c_{\text{sync}}$，将粒度设在 $G^* \approx \sqrt{\frac{P}{P-1}\frac{N c_{\text{sync}}}{t_e}}$ 附近。
3. **误区三：在 Fork-Join 中用线性 `for` 循环做细粒度 Spawn**
   线性循环把工作生成锁死在单线程关键路径上，导致 Span 为 $\Theta(N)$、平均并行度与 $N$ 无关。务必改写为带叶节点截断的二分分治（或直接使用 `cilk_for` / `tbb::parallel_for`），将 Span 压低至 $\Theta(\log N)$。
4. **误区四：对所有并发分支一律加 `cilk_spawn`（冗余双 Spawn）**
   `cilk_spawn foo(); cilk_spawn bar(); cilk_sync;` 比只派生 `foo()` 多出一次无意义的延续保存与出队检查，却不会增加一丝并行度。永远让调用线程直接执行最后一个分支。
5. **误区五：在 `cilk_spawn` / `cilk_sync` 跨越边界时依赖 `thread_local` 或 `pthread_self()`**
   由于 Cilk 采用 **Greedy Join**，进入 `cilk_sync` 前的发起线程与跨越 `cilk_sync` 后继续执行 `bar()` 的线程**很可能是两个不同的物理 OS 线程**！如果代码在 `cilk_spawn` 前获取某把只能由持有者解锁的互斥锁，或在 `cilk_sync` 后读取先前写入的 `thread_local` 变量，将触发隐蔽的数据错乱或未定义行为。
6. **误区六：忘记为递归分治设置 `PARALLEL_CUTOFF` 或写错区间中点 `mid`**
   缺少截断会导致叶节点同步与压栈开销淹没计算收益；而将中点写成 `(end - start) / 2`（漏加 `start`）会直接造成右半区间死循环，必须严格写作 `start + (end - start) / 2`。

---

## 六、互动实验与硬核自测思考题

### 6.1 交互实验：量化负载不均与临界区串行化如何扼杀多核扩展

在下方交互计算器中（将 **SIMD 向量宽 $W$ 调至 `1`** 以单纯观察多核 CPU 调度扩展性），依次完成两组定量对照实验：

1. **实验 A · 复现 Slide 5 的负载不均塌缩**：设 `W = 1`、`C = 4 cores`，将可并行比例 `p` 调至 **`80%`**（对应 Slide 5 中 $P_4$ 多出 $1/5 = 20\%$ 不可分摊负载的等效串行度 $S = 0.2$）。验证实测加速比是否精确停在 **`2.50×`**（效率 `62.5%`）；随后把 `C` 拉到 **`64 cores`**，观察同一份 20% 的末尾长尾如何把 64 核集群效率压垮至不到 `8%`。
2. **实验 B · 检验中心队列临界区瓶颈**：保持 `W = 1`、`C = 64 cores`，对比 `p = 99%`（临界区串行占比 1%）与 `p = 95%`（临界区串行占比 5%）：仅增加 4% 的锁串行开销，64 核加速比便从 `39.26×` 断崖跌落至 `15.42×`。这也是高核数系统必须转向分布式工作窃取的硬性物理动因。

<div data-widget="cs149-amdahl-simd"></div>

### 6.2 工程推导与硬核自测题

<details class="problem-details">
<summary>自测题 1：集中式队列临界区饱和判定与最优粒度 G* 定量求解</summary>
<div class="details-body" markdown="1">

**题目**：假设你在一台 $P = 32$ 核服务器上并行处理 $N = 10^6$ 个独立元素，单个元素平均耗时 $t_e = 2\,\mu\text{s}$。程序采用全局共享计数器（加互斥锁），每次进出临界区领取一个包含 $G$ 个元素的任务块需串行耗时 $c_{\text{sync}} = 0.5\,\mu\text{s}$。

1. 若采用细粒度划分 $G = 1$，队列临界区是否会发生饱和？此时的总执行时间、实际加速比与并行效率各是多少？
2. 利用第 2.3 节推导的最优粒度闭式解，求出最小化总执行时间的最优粒度 $G^*$，并计算该粒度下的同步总耗时、尾部残差耗时、预计总时间与并行效率。

**解析与推导**：

1. **判定 $G = 1$ 的临界区饱和**：
   - 总纯计算工作量：$W = N \cdot t_e = 10^6 \times 2\,\mu\text{s} = 2.0\,\text{s}$；
   - 32 核理想并行计算时间：$W / P = 2.0 / 32 = 62.5\,\text{ms}$；
   - 当 $G = 1$ 时，临界区必须串行进入 $M = 10^6$ 次，串行锁总耗时高达：
     $$T_{\text{crit}} = M \cdot c_{\text{sync}} = 10^6 \times 0.5\,\mu\text{s} = 500\,\text{ms}$$
   - 校验饱和条件：$G \cdot t_e = 2\,\mu\text{s} \ll P \cdot c_{\text{sync}} = 32 \times 0.5\,\mu\text{s} = 16\,\mu\text{s}$，临界区**严重饱和**！总耗时完全被锁吞吐钉死在约 $500\,\text{ms}$；实际加速比仅为 $2000 / 500 = \mathbf{4.0\times}$，32 核并行效率暴跌至 **$12.5\%$**（平均约 28 个核心同时在自旋等锁）。

2. **求解最优粒度 $G^*$**：
   - 代入闭式最优粒度公式：
     $$G^* = \sqrt{\frac{P}{P - 1} \cdot \frac{N \cdot c_{\text{sync}}}{t_e}} = \sqrt{\frac{32}{31} \cdot \frac{10^6 \times 0.5}{2}} \approx \sqrt{1.0323 \times 250{,}000} \approx \mathbf{508}$$
   - 取 $G^* = 508$（总任务数 $M = \lceil 10^6 / 508 \rceil = 1969$，平均每核执行约 61 个任务）：
     - 临界区同步总开销：$T_{\text{crit}} = 1969 \times 0.5\,\mu\text{s} \approx 0.985\,\text{ms}$；
     - 尾部残差不均：$T_{\text{slop}} = \frac{31}{32} \times 508 \times 2\,\mu\text{s} \approx 0.984\,\text{ms}$；
     - 预计总耗时：$T(G^*) \approx 62.5 + 0.985 + 0.984 \approx \mathbf{64.47\,\text{ms}}$；
     - 实际加速比飙升至 $2000 / 64.47 \approx \mathbf{31.02\times}$，并行效率高达 **$96.9\%$**！

</div>
</details>

<details class="problem-details">
<summary>自测题 2：线性 for Spawn vs 二分分治 recursive_for 的 Work-Span 与 Slack 对比</summary>
<div class="details-body" markdown="1">

**题目**：在一台 $P = 64$ 核服务器上，用 Cilk Plus 并行调用 $N = 10^6$ 次独立函数 `foo(i)`。已知单次 `foo(i)` 耗时 $t_f = 100\,\text{ns}$，单次 `cilk_spawn` 耗时 $t_s = 20\,\text{ns}$。

1. 若采用 Slide 50 左侧的线性循环写法（`for (int i=0; i<N; i++) cilk_spawn foo(i);`），计算 $T_1$、$T_\infty$、平均并行度 $\bar{P}$ 以及相对纯串行程序（$T_{\text{serial}} = 100\,\text{ms}$）的理论绝对加速比天花板。
2. 若改用修正后的二分分治 `recursive_for(0, N)`，且设定叶节点截断粒度 $G = 64$，重新计算 $T_1$、$T_\infty$、$\bar{P}$、Parallel Slack，以及按 Brent 定理估算的 64 核运行时间上界与并行效率。

**解析与推导**：

1. **线性循环 Spawn**：
   - 总工作量：$T_1 = 10^6 \times (100 + 20)\,\text{ns} = \mathbf{120\,\text{ms}}$（spawn 引入了高达 20% 的额外工作量）；
   - 关键路径长度（Span）：$T_\infty = 10^6 \times 20\,\text{ns} + 100\,\text{ns} \approx \mathbf{20\,\text{ms}}$；
   - 平均并行度：$\bar{P} = T_1 / T_\infty = 120 / 20 = \mathbf{6.0}$；
   - 由 Span Law，$T_{64} \ge T_\infty = 20\,\text{ms}$，相对纯串行程序 $100\,\text{ms}$ 的**理论最高加速比仅为 $100 / 20 = \mathbf{5.0\times}$**！64 核中近 59 个核心长期饥饿。

2. **二分分治 `recursive_for`（$G = 64$）**：
   - 叶任务数：$L = \lceil 10^6 / 64 \rceil = 15{,}625$，内部节点（`cilk_spawn` 次数）共 $L - 1 = 15{,}624$ 次；
   - 分治树深度：$D = \lceil \log_2(15{,}625) \rceil = 14$；
   - 总工作量：$T_1 = 100\,\text{ms} + 15{,}624 \times 20\,\text{ns} = \mathbf{100.312\,\text{ms}}$（spawn 额外开销骤降至 $0.31\%$）；
   - 关键路径长度：$T_\infty = 14 \times 20\,\text{ns} + 64 \times 100\,\text{ns} = 280 + 6{,}400 = \mathbf{6.68\,\mu\text{s}}$；
   - 平均并行度：$\bar{P} = \frac{100.312 \times 10^3\,\mu\text{s}}{6.68\,\mu\text{s}} \approx \mathbf{15{,}017}$；
   - 并行松弛度：$\text{Slack} = \bar{P} / P = 15{,}017 / 64 \approx \mathbf{234.6} \gg 8$；
   - Brent 上界耗时：$T_{64} \le \frac{100.312\,\text{ms}}{64} + 0.00668\,\text{ms} \approx \mathbf{1.574\,\text{ms}}$；
   - 相对纯串行程序的加速比跃升至 $100 / 1.574 \approx \mathbf{63.5\times}$，并行效率高达 **$99.3\%$**！同时期望窃取次数 $O(P \cdot T_\infty)$ 也缩小了三个数量级。

</div>
</details>

<details class="problem-details">
<summary>自测题 3：Chase-Lev 双端队列并发竞争、x86 TSO 内存屏障与仙人掌栈剖析</summary>
<div class="details-body" markdown="1">

**题目**：
1. 在 Chase-Lev 无锁双端队列中，为什么当队列元素数 $\ge 2$ 时本地线程 `pop()` 无需原子 CAS，但当队列仅剩最后 1 个元素（`bottom - top == 1`）时必须用 CAS 仲裁？如果在 `bottom--` 之后忘记插入硬件 `StoreLoad` 内存屏障，在 x86 TSO 处理器上会发生什么严重错误？
2. 在 Cilk 的 Continuation Stealing + Greedy Join 下，假设 Thread 0 在栈上分配局部变量 `int buf[1024]` 后执行 `cilk_spawn child(buf);`，其延续被 Thread 1 窃取；随后 Thread 0 先跑完 `child(buf)` 变成空闲去偷其他任务，最后由 Thread 1 跨越 `cilk_sync` 继续访问 `buf` 并返回父函数。为何传统的连续线性 OS 栈会直接崩溃？Cilk 运行时如何解决？

**解析与推导**：

1. **单元素临界 CAS 与 x86 TSO Store-Load 乱序漏洞**：
   - 当队列仅剩 1 个元素（例如 `top = 5, bottom = 6`，槽位 `A[5]` 有效）时，Owner 的 `pop()` 与 Thief 的 `steal()` 同时瞄准**同一个槽位 `A[5]`**，必须借助 `CAS(&top, 5, 6)` 选出唯一胜者（胜者拿走 `A[5]`，败者视队列为空）。
   - **x86 TSO 乱序灾难**（详参 [Lecture 15](../lec15-consistency/)）：x86 核心配备 **Store Buffer**，允许写操作（`Store bottom = 5`）与后续对不同地址的读操作（`Load top`）发生重排！
     - 若 Owner 在 `bottom = 5` 与 `t = top` 之间漏掉 `mfence`（或 `std::memory_order_seq_cst`），写 `bottom = 5` 可能仍滞留在本地 Store Buffer 中尚未对其他核可见，Owner 却提前读到了旧值 `top = 5`；
     - 同一瞬间，远端 Thief 读到旧值 `bottom = 6` 与 `top = 5`，顺利执行 `CAS(&top, 5, 6)` 抢走 `A[5]`；
     - 若 Owner 未察觉竞争直接返回 `A[5]`，将导致**同一任务被两个核重复执行（Double Execution）**，彻底破坏程序正确性！因此 Chase-Lev 算法在 `pop()` 递减 `bottom` 后必须施加 `StoreLoad` 全屏障再读 `top`，一旦发现 `t == b` 即强制走 `CAS(&top, t, t+1)` 仲裁。

2. **线性栈破坏与仙人掌栈（Cactus Stack）解法**：
   - 在传统线性连续调用栈上，Thread 0 跑完 `child(buf)` 后若直接在自己原栈上运行窃取来的新任务，新栈帧会向下覆写父函数栈帧里的 `buf[1024]`——但此时 Thread 1 正在并行引用 `buf`，且最终还需跨越 `cilk_sync` 访问并销毁该父栈帧！直接复用线性栈必然触发栈内存覆写与悬空指针崩溃。
   - **Cilk 的解法（Cactus Stack / 仙人掌栈）**：无窃取时沿用普通线性栈；一旦发生窃取，运行时将父函数栈帧挂起保留在堆分配的独立栈块（Fiber / Stacklet）中，并给窃取分支分配新的栈块，使各分支栈块通过父指针共享指向祖先栈帧的视图（形态如多叉分枝的仙人掌）。直到 `done == spawn` 时，最后完工的线程切回该父栈块恢复执行 `cilk_sync` 之后的代码，并在函数返回时统一释放父栈帧。这既 100% 兼容 C/C++ 向子函数传递栈变量指针的语义，又严格守住 $S_P \le P \cdot S_1$ 的空间上界。

</div>
</details>

<details class="problem-details">
<summary>自测题 4：并行快排核数扩展拐点与 Greedy Join 下的 thread_local 隐蔽 Bug</summary>
<div class="details-body" markdown="1">

**题目**：
1. 对 $n = 2^{20}$（约 100 万）个整数运行 Slide 31 的 Cilk Plus 并行快速排序（串行 `partition`，理想均分）。忽略常数因子差异，设每次 `partition(k)` 耗时 $k$ 单位，叶节点规模 $1$ 时耗时 $0$。计算总工作量 $T_1(n)$、关键路径 $T_\infty(n)$ 与平均并行度 $\bar{P}$，判断在 64 核机器上能否达到 50% 以上的并行效率？
2. 某工程师为了统计并行任务中各线程的局部计数器，写出了如下 Cilk 代码。请指出其中的致命隐患并给出符合 Cilk 模型的正确替代方案：
   ```cpp
   thread_local int local_hits = 0;

   int search_and_report() {
       int before = local_hits;
       cilk_spawn sub_search(left);
       sub_search(right);
       cilk_sync;
       return local_hits - before; // 试图计算本次调用在当前线程上新增的命中数
   }
   ```

**解析与推导**：

1. **串行 `partition` 快排的精确 Work-Span 核算**：
   - 总工作量（每层总计扫描 $n$ 个元素，共 $\log_2 n = 20$ 层）：
     $$T_1(n) = n \log_2 n = 20 n$$
   - 关键路径长度（沿一条根到叶的路径，各层串行划分长度成等比数列）：
     $$T_\infty(n) = n + \frac{n}{2} + \frac{n}{4} + \dots + 2 = 2n - 2 \approx 2n$$
   - 平均并行度仅为：
     $$\bar{P} = \frac{T_1(n)}{T_\infty(n)} \approx \frac{20 n}{2 n} = \mathbf{10}$$
   - 由 Span Law，在 64 核机器上加速比**绝对不可能超过 $10\times$**（并行效率上限仅 $10 / 64 = 15.6\% \ll 50\%$）！哪怕再怎么调优 `PARALLEL_CUTOFF` 或换更好的工作窃取队列，都无法突破串行 `partition` 造成的 $T_\infty = 2n$ 物理硬墙；唯一出路是采用 [Lecture 08](../lec08-dataparallel/) 的并行 Scan/Filter 实现并行划分。

2. **`thread_local` 在 Greedy Join 下的致命失效与解法**：
   - **隐患诊断**：在 Cilk 的 Greedy Join 机制下，若 `cilk_spawn sub_search(left)` 的延续被其他工作线程窃取，且另一个线程最后触发 `done == spawn`，那么执行 `return local_hits - before;` 的 OS 线程**与读取 `before = local_hits` 时的 OS 线程完全不同**！此时 `local_hits` 读取的是**另一个工作线程**的 `thread_local` 变量，减法结果毫无意义，甚至可能算出负数！此外，`sub_search` 内部如果在同一 OS 线程被窃取并穿插执行其他任务，也会污染同一个 `local_hits`。
   - **正确解法**：
     1. **纯函数式返回值归约（最推荐）**：让 `int l = cilk_spawn sub_search(left); int r = sub_search(right); cilk_sync; return l + r;`，完全消除对线程身份的隐式状态依赖；
     2. **Cilk Reducer（超对象 Hyperobject）**：当归约逻辑分布在深层调用栈不便逐层回传时，使用运行时原生的 **Reducer**（为每个并行分支维护独立的局部视图，在 `cilk_sync` 时按结合律确定性合并），既保持无锁高性能，又与串行消除版结果严格一致。

</div>
</details>

---

打通了工作分配、粒度建模与 Cilk 无锁工作窃取之后，优化三元博弈中还剩下最关键的一角：**当全部核心都已满载却依然跑不满理论算力时，如何从缓存局部性、Cache Blocking、通信-计算比与伪共享消除中榨出最后一滴硬件带宽？** 请继续前往 [Lecture 06：并行性能优化 II——访存局部性、通信界与伪共享 →](../lec06-perfopt2/)，或结合 [Asst 1 源码精解](../lab-asst1/) 与 [Asst 2 源码精解](../lab-asst2/) 亲手验证静态交错、动态队列与 DAG 调度器的真实性能曲线。
