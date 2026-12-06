在并行程序四步设计流程（**分解 → 分配 → 编排 → 映射**）中，第 4 讲解决了“如何拆出可并行任务”的问题，而第 5 讲正式切入**并行性能调优的核心战场：工作分配（Work Distribution）与运行时调度（Scheduling）**。本精学指南将讲义中高度浓缩的工程直觉全面展开为**定量性能模型、硬件缓存争用机制、Work-Span 调度理论与无锁双端队列微架构**，帮助你建立从静态分块到 Cilk/TBB 工作窃取调度器的完整工程掌控力。

---

## 1. 全栈定位与学习地图：并行优化的三元博弈

一个在逻辑上完全正确的并行程序，在真实多核 CPU 上往往只能跑出远低于核数 $P$ 的加速比。性能损失几乎全部源于以下三个相互拮抗的硬件级维度：

```text
                        [ 负载均衡 Load Balance ]
                        (最小化末尾 Straggler 空转)
                              /            \
      拆分更细、动态调度     /              \     引入中心队列/锁/窃取
      提升均衡性            /                \    破坏局部性、增加同步
                           /                  \
  [ 降低通信与保持局部性 ] -------------------- [ 最小化管理与同步开销 ]
  (减少 Cache Miss 与跨核流量)                  (减少锁争用、原子指令与 Spawn 代价)
```

本讲（PerfOpt Part I）聚焦**左侧顶部与右侧底部之间的权衡（负载均衡 vs 调度同步开销）**，下一讲（PerfOpt Part II）则聚焦**局部性与通信界（Cache Blocking、伪共享与通信-计算比）**。

<div class="callout" markdown="1">
**工程第一法则（Measure Before Optimizing）**：在写第一行锁队列或工作窃取代码之前，务必先实现**最简单的静态分配版本**并运行 Profiler（如 `perf`、VTune 或分线程计时）。只有当你明确观测到核心利用率曲线呈现“先齐头并进、后长尾跌落”的负载不均特征时，才值得引入动态队列与更复杂的调度器。
</div>

---

## 2. 负载均衡与分配策略谱系：静态、半静态与动态的数学边界

### 2.1 负载不均如何截断加速比？

设程序总工作量为 $W$，均匀分配在 $P$ 个同构核心上时理想耗时为 $T_{\text{ideal}} = W / P$。若实际分配给核心 $i$ 的工作量为 $W_i$（满足 $\sum_{i=1}^P W_i = W$），则不计同步开销时的并行执行时间由最慢核心（Straggler）决定：

$$
T_P = \max_{1 \le i \le P} W_i
$$

定义**负载不均因子（Imbalance Factor）** $\alpha = \frac{\max_i W_i}{W / P} \ge 1$，则实际加速比与并行效率立即被截断为：

$$
\text{Speedup} = \frac{W}{\max_i W_i} = \frac{P}{\alpha}, \qquad \text{Efficiency} = \frac{1}{\alpha}
$$

回到讲义 Slide 5 的 4 核经典案例：$P_1, P_2, P_3$ 各承担 1 份工作，$P_4$ 承担 2 份工作。

- 总工作量 $W = 1 + 1 + 1 + 2 = 5$，平均负载 $W/P = 1.25$，最大负载 $\max_i W_i = 2$；
- 并行耗时 $T_4 = 2$，其中前 $1$ 单位时间 4 核满载，后 $1$ 单位时间仅 $P_4$ 独自执行（占总并行时间的 **50%**）；
- 加速比仅为 $S_4 = 5 / 2 = 2.5\times$（效率骤降至 $62.5\%$）；
- 从 Amdahl 定律 $\text{Speedup} = \frac{1}{S_{\text{eff}} + (1 - S_{\text{eff}})/P}$ 反解等效串行比例：$P_4$ 多出的那 1 份无法分摊的工作占总工作量 $W=5$ 的 $1/5 = 0.2$，代入验证：

$$
\frac{1}{0.2 + 0.8 / 4} = \frac{1}{0.2 + 0.2} = 2.5\times
$$

**核心结论**：只需一个核多承担 $20\%$ 的全局多余负载，4 核机器就会直接丢失近 $40\%$ 的算力；核数 $P$ 越大，微小的尾部不均造成的效率塌缩越剧烈。

### 2.2 静态分配（Blocked vs Interleaved）与统计均衡原理

静态分配的本质是：**在任务启动前，仅凭输入规模 $N$ 与线程数 $P$，用纯算术公式（如 `start = tid * N / P` 或 `i = tid + k * P`）确定每个线程的归属集合**。它在运行时**零锁、零原子指令、零队列读写**。

![Slide 8：任务开销各不相同但统计特征可预测时，静态分配通过给每个处理器分配等量任务实现统计意义上的负载均衡](/assets/images/perfopt1_s08.png)

为何在 PA1 Program 1（Mandelbrot 集合渲染）中，连续分块（Blocked）静态分配严重失衡，而**按行交错（Interleaved / Cyclic）静态分配**却能接近线性加速？从统计学与空间相关性角度看：

- Mandelbrot 图像的高迭代区（白色主体）集中在图像中央行。连续分块会把中央行全部压给中间的少数线程（如 `T1, T2`），而边缘线程（`T0, T3`）极早结束；
- 相邻扫描行 $y$ 与 $y+1$ 的计算量高度相关（$C(y+1) \approx C(y)$）。当采用步长为 $P$ 的行交错映射（线程 $t$ 负责所有满足 $y \equiv t \pmod P$ 的行）时，每连续 $P$ 行中，各线程拿到的单行计算量差值仅为局部梯度级别：

$$
\left| \sum_{k} C(kP + t_1) - \sum_{k} C(kP + t_2) \right| \le \sum_{k} \left| C(kP + t_1) - C(kP + t_2) \right| \ll \frac{W}{P}
$$

与此同时，每行包含数千像素，横向遍历依然具备完美的 L1 空间局部性与 SIMD 向量化效率（连续行交错的块宽只要是一整行或多倍 Cache Line，就不会引入跨核伪共享）。

### 2.3 静态、半静态与动态分配决策矩阵

讲义强调静态与动态并非二元对立，而是由**先验确定性**与**负载变化时间尺度**共同决定的连续谱系：

| 策略类型 | 适用负载特征 | 分配/调度开销 | 局部性特征 | 典型硬件/应用实例 |
| :--- | :--- | :--- | :--- | :--- |
| **静态连续分块（Blocked Static）** | 均匀负载、成本完全已知 | 零运行时开销 | **极佳**（连续内存块、边界最小） | 稠密矩阵乘法（GEMM）、规则 Stencil |
| **静态交错分块（Interleaved Static）** | 负载空间非均匀但相邻元素强相关、统计均值一致 | 零运行时开销 | **良**（行级/Tile 级交错可保空间局部性） | Mandelbrot 图像渲染、三角矩阵 LU 分解 |
| **半静态（Semi-Static）** | 负载随时间缓慢漂移，短期局部可预测 | 周期性重分区开销 $C_{\text{rebal}}$ 按 $K$ 步摊销 | **优**（两次重平衡之间保持固定数据归属） | 自适应有限元网格（AMR）、分子动力学/粒子模拟 |
| **动态中心队列（Central Dynamic）** | 单任务耗时不可预测或任务动态生成，任务较粗 | 高（全局锁/原子变量触发缓存行跨核迁移） | **中/差**（任务落核随机） | 中小核数粗粒度任务池、ISPC 大块 Task |
| **分布式工作窃取（Work-Stealing）** | 不规则递归/分治、任务树动态展开、高核数 | **极低**（绝大多数操作纯本地无锁） | **优**（LIFO 本地执行保持 L1/L2 热数据） | Cilk Plus、Intel TBB、OpenMP Task、Rayon/Tokio |

对于**半静态分配**，何时应该触发一次重分区？设单步不平衡带来的每步时间损失增长率为 $\delta$，一次全局重剖析+数据迁移成本为 $C_{\text{rebal}}$，若每 $K$ 个时间步重平衡一次，则 $K$ 步的平均每步额外开销为 $\frac{C_{\text{rebal}}}{K} + \frac{K-1}{2}\delta$，最优重平衡周期满足 $K^* \approx \sqrt{\frac{2 C_{\text{rebal}}}{\delta}}$。

---

## 3. 任务粒度定量优化：同步开销与尾部不均的精确权衡

### 3.1 集中式工作队列的硬件争用与最优粒度 $G^*$ 推导

考察讲义 Slide 14–15 的共享计数器动态调度循环：

```cpp
// Slide 15 核心调度框架（注：已修正原幻灯片内层循环下标笔误 j 与数组名）
while (1) {
  int i;
  lock(counter_lock);       // <-- 串行临界区：耗时 c_sync
  i = counter;
  counter += GRANULARITY;
  unlock(counter_lock);
  if (i >= N) break;
  int end = min(i + GRANULARITY, N);
  for (int j = i; j < end; j++)
     prime[j] = test_primality(x[j]);
}
```

<div class="callout" markdown="1">
**代码细节纠偏（原讲义小笔误提示）**：在原版讲义 Slide 15 中，内层循环写作 `for (int j=i; j<end; j++) is_prime[i] = test_primality(x[i]);`（未将下标改为 `j`，且数组声明名为 `prime`）。实际编写生产或作业代码时务必写为 `prime[j] = test_primality(x[j])`，否则会反复对同一元素 `x[i]` 计算 `GRANULARITY` 次并遗漏其余元素。
</div>

现在我们对**粒度 $G$（`GRANULARITY`，即每个任务打包的元素个数）**建立精确的定量性能模型。设：

- 总元素数为 $N$，单个元素的平均计算时间为 $t_e$，总纯计算工作量 $W = N \cdot t_e$；
- 处理器核数为 $P$；
- 每个任务包含 $G$ 个元素，因此总任务数（即临界区总进入次数）为 $M = N / G$，单任务平均耗时为 $T_{\text{task}} = G \cdot t_e$；
- 线程每次获取锁、修改共享 `counter` 并释放锁（或执行一次跨核 `fetch_add` 原子指令）所需的串行临界区时间为 $c_{\text{sync}}$。

这一模型暴露出两道截然不同却彼此牵制的性能约束：

1. **临界区吞吐饱和硬边界（Serialization Bottleneck）**：
   所有 $P$ 个核心必须**串行**通过同一个临界区（在硬件底层，`counter_lock` 与 `counter` 所在缓存行在多核 L1 之间剧烈 MESI 失效乒乓，即 Cache Line Ping-Pong）。因此总执行时间绝不可能低于全部 $M$ 次临界区串行耗时之和：

   $$
   T_{\text{crit}} = M \cdot c_{\text{sync}} = \frac{N}{G} \cdot c_{\text{sync}}
   $$

   要避免队列锁彻底饱和（即要求 $T_{\text{crit}} < W / P$），单个任务的平均耗时必须严格大于 $P$ 倍临界区开销：

   $$
   G \cdot t_e > P \cdot c_{\text{sync}} \iff G > \frac{P \cdot c_{\text{sync}}}{t_e}
   $$

   **硬件洞见**：核数 $P$ 翻倍时，不仅需要更多的并发任务，临界区本身面临的请求频率也翻倍，且多核互连下缓存行迁移延迟 $c_{\text{sync}}$ 往往随 $P$ 增大而上升！这是集中式队列在大核数机器上必然失效的根本原因。

2. **尾部残差不均（Tail Straggler / Slop）**：
   假设临界区未饱和，最后一个任务在临近结束时被某个核领走。在最坏情况下，其余 $P-1$ 个核心都刚好结束，只能等待该核完成这最后一个大小为 $G$ 的任务。根据列表调度上界，最后一个任务引入的期望/最坏尾部多余时间约为：

   $$
   T_{\text{slop}} \approx \frac{P - 1}{P} \cdot G \cdot t_e
   $$

将理想并行时间、同步开销与尾部不均相加，得到总执行时间的近似优化目标函数：

$$
T(G) \approx \frac{N t_e}{P} + \underbrace{\frac{N}{G} c_{\text{sync}}}_{\text{随 } G \text{ 减小而激增}} + \underbrace{\frac{P - 1}{P} G t_e}_{\text{随 } G \text{ 增大而激增}}
$$

对 $G$ 求导并令 $\frac{dT}{dG} = 0$：

$$
-\frac{N c_{\text{sync}}}{G^2} + \frac{P - 1}{P} t_e = 0 \implies G^* = \sqrt{\frac{P}{P - 1} \cdot \frac{N \cdot c_{\text{sync}}}{t_e}}
$$

带回可得最小额外开销约为 $2 \sqrt{\frac{P-1}{P} N t_e c_{\text{sync}}}$。这个闭式解清晰揭示了 Slide 16 的核心定性结论：**粒度 $G$ 存在一个精确的“甜蜜点”**——太小则同步项爆炸，太大则尾部残差爆炸；而 $G^*$ 随 $\sqrt{c_{\text{sync}} / t_e}$ 缩放，因此越轻量的元素计算（$t_e$ 小）或越昂贵的同步机制（$c_{\text{sync}}$ 大），就需要越大的块粒度。

> **工程进阶：Guided Self-Scheduling（GSS）**：在 OpenMP 中，`schedule(guided)` 进一步打破了固定粒度 $G$ 的限制——在执行初期剩余任务很多时，每次派发大块（如 $\lceil R / (2P) \rceil$，极小化同步次数）；随着剩余任务数 $R$ 减少，动态缩小块粒度直至最小下限，从而在结尾阶段把尾部残差压到极低。

### 3.2 长任务优先调度（LPT）与 Graham 界

即便选好了粒度，若任务本身耗时极度偏斜且无法进一步拆分，队列顺序将直接决定成败。

![Slide 17：共享工作队列中的 16 个任务，最右侧存在超长任务；若按从左到右 FIFO 顺序派发，将在末尾造成严重长尾空转](/assets/images/perfopt1_s17.png)

用经典调度理论（**Graham 列表调度定理**）可以精准刻画 Slide 17–19 的现象。设最优离线调度的最短完工时间（Makespan）为 $T^*$：

- **任意顺序列表调度（Arbitrary List Scheduling）**：当最慢任务被放到最后执行时（Slide 18），完工时间最坏可达：

  $$
  T_{\text{FIFO}} \le \left(2 - \frac{1}{P}\right) T^*
  $$

  也就是说，在最坏情况下可能损失近一半的并行性能！
- **长任务优先调度（Longest Processing Time first, LPT，Slide 19）**：若事先按估计耗时降序排列队列，先派发长任务、后用短任务填平末尾缝隙，Graham 证明完工时间上界立刻收紧为：

  $$
  T_{\text{LPT}} \le \left(\frac{4}{3} - \frac{1}{3P}\right) T^*
  $$

  在常见多核系统中，LPT 能够把最坏情况的尾部长尾不均压缩到极小区间。

---

## 4. Fork-Join 理论基石：Work-Span 模型与并行松弛度

当问题规模与核数继续扩大，集中式任务队列成为扩展性死穴，我们需要转向**分布式工作队列 + Fork-Join 调度器（如 Cilk Plus、Intel TBB）**。为了科学评估任意 Fork-Join 程序的并行上限，必须掌握 **DAG（有向无环计算图）上的 Work-Span 模型**。

### 4.1 $T_1$、$T_\infty$、Brent 定理与工作窃取上界

将一次 Fork-Join 执行抽象为一个节点表示单位计算、边表示依赖关系（spawn 边、continue 边、sync 边）的 DAG：

- **总工作量（Work，$T_1$）**：图中所有节点的计算时间总和，等于单核串行执行的总耗时；
- **关键路径长度（Span / Critical Path，$T_\infty$）**：从起点到终点的最长依赖路径长度，等于拥有**无穷多处理器**时程序的最短理论耗时；
- **平均并行度（Parallelism，$\bar{P}$）**：定义为 $\bar{P} = T_1 / T_\infty$，代表程序在不产生冗余等待前提下能有效利用的最大平均核数。

任何调度器在 $P$ 核上都必须服从两条物理下界：

$$
T_P \ge \frac{T_1}{P} \quad (\text{Work Law}), \qquad T_P \ge T_\infty \quad (\text{Span Law})
$$

而对于任意**贪心调度器（Greedy Scheduler，只要存在就绪任务就不允许核心空闲）**，**Brent 定理**给出了严格的上界保证：

$$
T_P \le \frac{T_1}{P} + T_\infty
$$

更进一步，Blumofe 与 Leiserson 证明了 **Cilk 随机工作窃取调度器**在全分布式环境下无需全局视图，依然能达到渐近最优的期望运行时间与极低通信（窃取）次数：

$$
\mathbb{E}[T_P] = \frac{T_1}{P} + O(T_\infty), \qquad \mathbb{E}[\text{Steals}] = O(P \cdot T_\infty)
$$

### 4.2 用公式证明为何“Parallel Slack $\approx 8$”是黄金经验值

Slide 32 提到：**并行松弛度（Parallel Slack）** $= \bar{P} / P = \frac{T_1}{P \cdot T_\infty}$ 在工程中取 $\approx 8$ 往往效果极佳。代入 Brent 上界立刻真相大白：

$$
T_P \le \frac{T_1}{P} + T_\infty = \frac{T_1}{P} \left( 1 + \frac{P \cdot T_\infty}{T_1} \right) = \frac{T_1}{P} \left( 1 + \frac{1}{\text{Slack}} \right)
$$

当 $\text{Slack} = 8$ 时：

- 最坏运行时间不超过理想线性加速时间 $T_1 / P$ 的 $1 + 1/8 = 1.125$ 倍，**并行效率稳稳保证在 $\ge 88.9\%$**；
- 如果把 Slack 盲目提到 $1000$，理论效率上限仅从 $88.9\%$ 微涨到 $99.9\%$，但单个任务粒度缩小了 $125\times$，函数调用/spawn 调度开销与缓存冷启动代价反而会让真实耗时反超！

### 4.3 实例计算：线性 Spawn vs 分治 Spawn 与并行快排

![Slide 50：左侧线性 for-loop spawn 串行生成工作，Span 高达 Theta(N)；右侧二分 recursive_for 并行生成工作，Span 骤降至 Theta(log N)](/assets/images/perfopt1_s50.png)

对比 Slide 50 中两段执行相同 $N$ 次 `foo(i)`（设单次 `foo` 耗时 $t_f$，单次 `cilk_spawn` 耗时 $t_s$，粒度截断为 $G$）的代码：

1. **左侧线性循环 `for (int i=0; i<N; i++) cilk_spawn foo(i);`**：
   - 第 $i$ 次迭代的延续必须等到第 $i-1$ 次迭代完成 spawn 后才产生，形成一条长度为 $N$ 的串行依赖链；
   - Work：$T_1 = N(t_f + t_s)$；
   - **Span**：$T_\infty = N \cdot t_s + t_f = \Theta(N)$！
   - 平均并行度 $\bar{P} = \frac{N(t_f + t_s)}{N t_s + t_f} \approx 1 + \frac{t_f}{t_s}$——**与问题规模 $N$ 完全无关**！如果 `foo(i)` 很轻量（如 $t_f \approx 5 t_s$），即使 $N = 10^8$、机器有 64 核，也永远跑不出超过 $6\times$ 的加速比！

2. **右侧二分分治 `recursive_for(0, N)`**：
   - 每次将区间一分为二，递归树深度仅为 $\log_2(N / G)$；
   - Work：$T_1 = N t_f + (N/G - 1) t_s$；
   - **Span**：$T_\infty = \log_2(N / G) \cdot t_s + G \cdot t_f = \Theta(\log N)$；
   - 平均并行度随 $N / \log N$ 呈指数级爆发，只需 $O(\log P)$ 轮窃取就能瞬间喂饱所有 $P$ 个核心！

<div class="callout" markdown="1">
**代码细节纠偏（Slide 50 `mid` 计算陷阱）**：原幻灯片 Slide 50 右侧代码中写的是 `int mid = (end - start) / 2;`。当 `start > 0`（例如递归进入右半区间 `[N/2, N)`）时，`(end - start) / 2` 会算出 `N/4 < start`，导致区间错乱甚至死循环！正确写法必须加上基址偏移：`int mid = start + (end - start) / 2;`（既避免整数溢出，又保证 `start < mid < end`）。
</div>

再看 Slide 31 的 **Cilk Plus 并行快速排序**：

![Slide 31：Cilk Plus 并行快速排序代码（带 PARALLEL_CUTOFF 截断）与递归分治同步 DAG](/assets/images/perfopt1_s31.png)

- 串行 `partition(begin, end)` 的耗时为 $\Theta(n)$。尽管左右两个 `quick_sort` 递归调用可以并行，但**顶层那一次串行 `partition` 本身就位于关键路径上**！
- 因此，如果 `partition` 是串行的，整个并行快排的 Span 满足递推式 $T_\infty(n) = T_\infty(n/2) + \Theta(n) \implies T_\infty(n) = \Theta(n)$，导致其渐近并行度只有 $\bar{P} = \frac{\Theta(n \log n)}{\Theta(n)} = \Theta(\log n)$（在 $n = 10^7$ 时 $\log_2 n \approx 23$，核数超过 16–32 核后性能就会受限于顶层串行划分，这也是为何超大规模并行快排需要用第 8 讲的**并行 Scan/Filter** 来实现并行 `partition`，把 Span 进一步降到 $\Theta(\log^3 n)$）。

---

## 5. Cilk / TBB 工作窃取双端队列的硬件级微架构剖析

### 5.1 Continuation Stealing vs Child Stealing：为何空间界生死攸关？

在 `cilk_spawn foo(); bar();` 处，究竟该让当前线程先跑 `foo()`（Continuation Stealing）还是先跑 `bar()`（Child Stealing）？

| 维度 | Continuation Stealing（先跑子任务，Cilk 采用） | Child Stealing（先跑延续，部分简单线程池采用） |
| :--- | :--- | :--- |
| **本地执行顺序** | 与去除 `cilk_spawn` 后的串行程序完全一致（**DFS 深度优先**） | 广度优先展开整棵任务树（**BFS 广度优先**） |
| **最坏空间占用** | 严格满足 **$S_P \le P \cdot S_1$**（$S_1$ 为串行栈深） | 可能达到 **$O(N)$ 甚至指数级队列爆炸**（OOM 风险） |
| **L1/L2 缓存局部性** | **极佳**：紧接着处理子问题刚刚触碰的热栈帧与热数组 | **差**：不断在堆上分配闭包对象，冲刷缓存 |
| **实现复杂度** | 较高（需编译器配合支持延续捕获与 **Cactus Stack 仙人掌栈**） | 较低（纯库函数打包 lambda/closure 即可，如 TBB/Rayon 常见变体） |

**$S_P \le P \cdot S_1$ 空间界的直觉证明**：在 Continuation Stealing 下，任意时刻每个活跃工作线程都像一个独立的串行执行器一样沿着 DAG 向下做深度优先探索。每个线程最多维护一条从根到当前叶子的活跃调用路径，其栈帧深度绝不会超过单线程串行执行的最大栈深 $S_1$。由于全系统恰好只有 $P$ 个工作线程，活跃栈帧总和严格受限于 $P \cdot S_1$。

### 5.2 Chase-Lev 无锁双端队列（Work-Stealing Deque）微架构图解

为了把本地操作开销压低到接近普通函数调用，Cilk 和 TBB 将每个工作线程的私有任务队列实现为**固定/可扩容环形数组的无锁双端队列（Chase-Lev Deque）**。其内存布局与并发访问协议如下图所示：

```text
  Thread 0 私有双端队列（Deque）内存布局（数组索引随 push 递增）
  ================================================================================

    Remote Thieves (其他空闲线程)                      Local Owner (Thread 0 本尊)
    ┌──────────────────────────┐                    ┌───────────────────────────┐
    │  FIFO Steal（顶部窃取）    │                    │  LIFO Push / Pop（底部操作）│
    │  必须使用 atomic CAS 竞争  │                    │  常规情况仅需普通读/写！     │
    └────────────┬─────────────┘                    └─────────────┬─────────────┘
                 │  steal()                                       │ push() / pop()
                 ▼                                                ▼
        +--------+----------------+----------------+----------------+--------+
  索引:  |  ...   |  cont: 101-200 |  cont: 51-100  |  cont: 26-50   |  空位   |
        +--------+----------------+----------------+----------------+--------+
                 ▲                                                  ▲
                 │                                                  │
                top (head)                                     bottom (tail)
       [递归树最浅层 · 最大子树]                            [递归树最深层 · 最新热数据]

  ================================================================================
  并发同步与硬件缓存一致性边界分析：
  1. 队列元素数 >= 2（bottom - top >= 2）：
     - Owner 修改 bottom，Thief 修改 top；两者位于不同边界，且可通过 Cache Line
       Padding（64B 对齐填充）将 top 与 bottom 隔离在不同缓存行，彻底消除 False Sharing！
     - Owner 的 push() 只需写数组 + release-store(bottom + 1)，零 CAS 开销。
  2. 队列元素数 == 1（bottom - top == 1，唯一临界竞争点）：
     - Owner 执行 pop() 递减 bottom 后需插入 StoreLoad 内存屏障（x86 mfence / seq_cst），
       再读取 top；若发现 bottom == top，必须与潜在 Thief 通过 atomic CAS(top, t, t+1)
       一决胜负，确保这最后 1 个任务绝不会被两个线程重复执行！
```

这张微架构图一次性解释了 Slide 49 提出的**顶部窃取三大黄金优势**：

1. **最大工作量（最小窃取频次）**：由于本地线程做 DFS 不断将新生成的较小右子树压入 `bottom`，留在 `top` 的必然是递归树最顶层的最大子树（如 `101-200`）。一次窃取换来海量后续本地工作，全程序总窃取数被压制在 $O(P \cdot T_\infty)$；
2. **最强空间/时间局部性**：本地线程刚做完 `partition(0, 50)` 得到 `0-25` 和 `26-50`，完成 `0-25` 后立刻从 `bottom` 弹出 `26-50`，此时数组元素 `26-50` 依然温热地躺在当前核的 L1/L2 缓存中；
3. **最低缓存一致性流量**：正常运行时本地线程只需操作私有独占（MESI **M** 状态）的 `bottom` 端，仅在罕见的窃取瞬间才产生跨核读与 `top` 端 CAS 事务。

### 5.3 `cilk_sync` 惰性描述符与贪心连接（Greedy Join）机制

为什么传统多线程遇到 `pthread_join` 会导致线程阻塞休眠（引入昂贵的 OS 内核上下文切换甚至死锁风险），而 Cilk 的 `cilk_sync` 却能在固定 $P$ 个工作线程上**永不阻塞、永不死锁**？

答案在于两大精巧机制的耦合：

1. **零窃取零开销快路径（Zero-Overhead Fast Path）**：
   绝大多数 `cilk_spawn` 根本不会被其他线程偷走。在无窃取情况下，运行时**根本不会分配堆上的同步描述符（Descriptor / Full Frame）**；本地线程返回时只需检查自己双端队列的 `bottom` 指针是否被盗走（一次极便宜的整数比较）。若未被窃取，直接弹出栈帧继续执行，`cilk_sync` 退化为 **no-op**！
2. **惰性描述符与所有权移交（Lazy Descriptor & Last-Man-Out）**：
   只有当某个空闲线程真正成功窃取了延续时（Slide 54），运行时才在堆上为该同步块分配描述符（维护原子计数器 `spawn` 与 `done`），并在原线程队列槽位打上 `STOLEN` 标记。此后：
   - 任何先完成自己子任务的线程（发现 `done < spawn`）**绝不原地等待**，而是立刻释放当前栈并作为空闲 Worker 投入新的窃取循环（**Greedy Join**）；
   - **最后一个递增 `done` 使其满足 `done == spawn` 的线程**（无论它是不是当初发起 `cilk_spawn` 的原始线程！）接管该同步块的延续，跨越 `cilk_sync` 继续执行后续代码（如 `bar()`）并销毁描述符。

<div class="callout" markdown="1">
**系统架构启示（Work-First Principle）**：Cilk 的设计哲学称为**“工作优先原则”（Work-First Principle）**——不惜让**罕见的窃取路径（Steal Path / Slow Path）**承担较重的堆分配、描述符初始化与原子操作开销，换取**高频的本地串行执行路径（Fast Path）**近乎零开销（通常仅比原生 C++ 函数调用多几条指令）。这一原则同样是现代高性能并发运行时（TBB、Go Scheduler、Tokio）的通用设计范式。
</div>

---

## 6. 深度推导与硬核自测题

{% details 自测题 1：集中式队列临界区饱和判定与最优粒度 $G^*$ 计算 %}

**题目**：假设你需要在一台 $P = 32$ 核 CPU 上并行处理 $N = 10^6$ 个独立元素。单个元素的平均计算时间为 $t_e = 2\ \mu\text{s}$。程序采用单一全局共享队列（加互斥锁），每次进出临界区领取一个包含 $G$ 个元素的任务块需要串行耗时 $c_{\text{sync}} = 0.5\ \mu\text{s}$。

1. 如果采用细粒度划分 $G = 1$（每个元素为一个任务），程序是否会发生临界区饱和？此时总执行时间与实际加速比是多少？
2. 根据第 3.1 节推导的闭式模型，求最小化总执行时间的最优粒度 $G^*$ 以及该粒度下的预计总耗时与并行效率。

**完整解答**：

1. **检验 $G = 1$ 时的临界区饱和**：
   - 总纯计算工作量 $W = N \cdot t_e = 10^6 \times 2\ \mu\text{s} = 2.0\ \text{s}$；
   - 32 核理想并行计算时间 $W / P = 2.0 / 32 = 0.0625\ \text{s} = 62.5\ \text{ms}$；
   - 当 $G = 1$ 时，共有 $M = 10^6$ 次临界区进入，全部串行临界区总耗时为：

   $$
   T_{\text{crit}} = M \cdot c_{\text{sync}} = 10^6 \times 0.5\ \mu\text{s} = 0.5\ \text{s} = 500\ \text{ms}
   $$

   由于 $G \cdot t_e = 2\ \mu\text{s} \ll P \cdot c_{\text{sync}} = 32 \times 0.5\ \mu\text{s} = 16\ \mu\text{s}$，临界区**严重饱和**！总执行时间完全受限于串行锁吞吐，约为 $T \approx 500\ \text{ms}$；实际加速比仅为 $2.0 / 0.5 = \mathbf{4.0\times}$（32 核的并行效率暴跌至 $12.5\%$，绝大多数核心都在自旋等锁）。

2. **求解最优粒度 $G^*$**：
   - 代入最优粒度闭式解公式：

   $$
   G^* = \sqrt{\frac{P}{P - 1} \cdot \frac{N \cdot c_{\text{sync}}}{t_e}} = \sqrt{\frac{32}{31} \cdot \frac{10^6 \times 0.5}{2}} \approx \sqrt{1.0323 \times 250{,}000} \approx \mathbf{508}
   $$

   - 取 $G^* \approx 508$（约 $M \approx 1969$ 个任务，每个核平均执行约 61 个任务，满足良好松弛度）：
     - 同步总开销：$T_{\text{crit}} = 1969 \times 0.5\ \mu\text{s} \approx 0.985\ \text{ms}$；
     - 尾部残差不均：$T_{\text{slop}} = \frac{31}{32} \times 508 \times 2\ \mu\text{s} \approx 0.984\ \text{ms}$；
     - 预计总执行时间：$T(G^*) \approx 62.5 + 0.985 + 0.984 \approx \mathbf{64.47\ \text{ms}}$；
     - 实际加速比跃升至 $2000 / 64.47 \approx \mathbf{31.02\times}$，并行效率高达 **$96.9\%$**！

{% enddetails %}

{% details 自测题 2：线性 `for` Spawn vs 分治 `recursive_for` 的 Work-Span 与窃取次数定量对比 %}

**题目**：在一台 $P = 64$ 核服务器上，需要用 Cilk Plus 并行执行 $N = 10^6$ 次独立函数调用 `foo(i)`。已知每次 `foo(i)` 耗时 $t_f = 100\ \text{ns}$，每次 `cilk_spawn` 开销 $t_s = 20\ \text{ns}$。

1. 若采用 Slide 50 左侧的线性循环写法（`for (int i=0; i<N; i++) cilk_spawn foo(i);`），计算其 $T_1$、$T_\infty$、平均并行度 $\bar{P}$ 以及在 64 核上所能达到的理论最高加速比上限。
2. 若改用 Slide 50 右侧的二分分治写法 `recursive_for(0, N)`，且设定叶节点截断粒度 `GRANULARITY` $G = 64$，重新计算 $T_1$、$T_\infty$、平均并行度 $\bar{P}$、并行松弛度（Parallel Slack），以及按 Brent 上界估算的 64 核运行时间与并行效率。

**完整解答**：

1. **线性循环 Spawn**：
   - 总工作量：$T_1 = 10^6 \times (100 + 20)\ \text{ns} = 120\ \text{ms}$（注意纯串行工作量为 $T_{\text{serial}} = 100\ \text{ms}$，spawn 引入了 $20\%$ 额外开销）；
   - 关键路径长度：$T_\infty = 10^6 \times 20\ \text{ns} + 100\ \text{ns} \approx \mathbf{20\ \text{ms}}$；
   - 平均并行度：$\bar{P} = T_1 / T_\infty = 120 / 20 = \mathbf{6.0}$；
   - 根据 Span Law，$T_{64} \ge T_\infty = 20\ \text{ms}$，因此相对纯串行程序（$100\ \text{ms}$）的**理论绝对加速比天花板仅为 $100 / 20 = 5.0\times$**！64 核中近 59 个核心长期饥饿。

2. **二分分治 `recursive_for`（$G = 64$）**：
   - 叶子任务数：$L = \lceil 10^6 / 64 \rceil = 15{,}625$，总 spawn 次数为 $L - 1 = 15{,}624$；
   - 递归树深度：$D = \lceil \log_2(15{,}625) \rceil = 14$；
   - 总工作量：$T_1 = 10^6 \times 100\ \text{ns} + 15{,}624 \times 20\ \text{ns} = 100\ \text{ms} + 0.312\ \text{ms} = \mathbf{100.312\ \text{ms}}$（spawn 开销从 $20\%$ 暴跌至 $0.31\%$）；
   - 关键路径长度：$T_\infty = 14 \times 20\ \text{ns} + 64 \times 100\ \text{ns} = 280\ \text{ns} + 6{,}400\ \text{ns} = \mathbf{6.68\ \mu\text{s}}$；
   - 平均并行度：$\bar{P} = \frac{100.312 \times 10^3\ \mu\text{s}}{6.68\ \mu\text{s}} \approx \mathbf{15{,}017}$；
   - 并行松弛度：$\text{Slack} = \bar{P} / P = 15{,}017 / 64 \approx \mathbf{234.6} \gg 8$；
   - Brent 上界运行时间：$T_{64} \le \frac{100.312\ \text{ms}}{64} + 0.00668\ \text{ms} = 1.567 + 0.007 \approx \mathbf{1.574\ \text{ms}}$；
   - 相对纯串行程序的加速比高达 $100 / 1.574 \approx \mathbf{63.5\times}$，并行效率高达 **$99.3\%$**！同时，期望窃取次数 $O(P \cdot T_\infty)$ 也从百万级骤降到数百次级别。

{% enddetails %}

{% details 自测题 3：Work-Stealing Deque 并发竞争与贪心连接下的栈帧安全问题 %}

**题目**：
1. 在 Chase-Lev 双端队列中，为什么当队列元素数 $\ge 2$ 时，本地线程的 `pop()` 无需原子 CAS，但当队列**仅剩最后 1 个元素**（`bottom - top == 1`）时，本地线程 `pop()` 必须与远端线程 `steal()` 使用原子 CAS 仲裁？如果在 `bottom--` 之后忘记插入硬件内存屏障（`StoreLoad` fence），在 x86 TSO 处理器上会发生什么严重错误？
2. 在 Cilk 的 Continuation Stealing + Greedy Join 机制下，假设 `Thread 0` 在栈上分配了一个局部变量 `int buf[1024]`，随后 `cilk_spawn child(buf);` 并被 `Thread 1` 窃取延续，接着 `Thread 0` 先跑完 `child(buf)` 变成空闲去偷别的任务，最后由 `Thread 1` 跨越 `cilk_sync` 返回父函数。为什么普通的线性连续操作系统调用栈无法支撑这种执行？Cilk 运行时是如何解决的？

**完整解答**：

1. **单元素边界 CAS 与 x86 TSO Store-Load 重排漏洞**：
   - 当队列仅剩 1 个元素（假设 `top = 5, bottom = 6`，槽位 `A[5]` 有效）时，本地线程 `pop()` 欲拿走 `A[5]`，远端窃取线程 `steal()` 也同时瞄准 `A[5]`。双方操作的是**同一个槽位**，必须通过 `CAS(&top, 5, 6)` 选出唯一胜者（胜者拿走 `A[5]`，败者视队列为空）。
   - **x86 TSO 重排缺陷**：在 x86 内存模型（第 15 讲详述）下，核心拥有 **Store Buffer**，允许写操作（Store `bottom = 5`）与后续对不同地址的读操作（Load `top`）发生乱序重排！
     - 若本地线程未在 `bottom = 5` 与 `t = top` 之间插入 `mfence`（或 `std::memory_order_seq_cst`），本地线程的 `bottom = 5` 可能仍滞留在本地 Store Buffer 中尚未对其他核可见，而它却提前读到了旧值 `top = 5`；
     - 与此同时，远端线程的 `steal()` 读到旧值 `bottom = 6` 与 `top = 5`，并成功执行 `CAS(top, 5, 6)` 拿走 `A[5]`；
     - 若本地线程误判队列仍有元素直接返回 `A[5]`，则**同一个任务被两个线程重复执行（Double Execution）**，破坏程序正确性！因此 Chase-Lev 算法在 `pop()` 递减 `bottom` 后必须施加 `StoreLoad` 全屏障再读 `top`，一旦 `t == b` 则强制走 `CAS(top, t, t+1)` 仲裁。

2. **线性调用栈崩溃与仙人掌栈（Cactus Stack）解决方案**：
   - 在传统线性栈上，`Thread 0` 完成 `child(buf)` 后若继续运行其他窃取来的新任务，就会向下覆盖自己原来的栈空间——然而父函数的栈帧（包含 `buf[1024]`）仍在被 `Thread 1` 引用，且最终要由 `Thread 1` 在 `cilk_sync` 后继续访问并销毁！如果直接复用 `Thread 0` 的线性栈，必然导致父函数栈帧被覆写或产生悬空指针。
   - **Cilk 的解法（Cactus Stack / 仙人掌栈）**：当发生窃取时，运行时将父函数栈帧“提升/挂起”保留在堆分配的栈块（Fiber / Stacklet）上，并让窃取者在新分配的独立栈块上执行子分支，使得各分支栈帧共享指向祖先栈帧的父指针（形似多叉分支的仙人掌）。直到 `done == spawn` 时，最后一个完成任务的线程切换到父栈块恢复执行 `bar()`，并在函数返回时统一释放父栈帧。这既保持了 C/C++ 指针指向父栈局部变量的完全合法性，又维持了 $S_P \le P \cdot S_1$ 的严格空间上界。

{% enddetails %}
