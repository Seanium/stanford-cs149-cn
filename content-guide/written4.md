**Stanford CS149 书面作业 4**（Written Assignment 4, WA4）是整门课程模块 III 并发核心的综合压力测试场，横向贯通了 [Lecture 14（缓存一致性协议）](../lec14-coherence/)、[Lecture 15（内存一致性模型）](../lec15-consistency/)、[Lecture 16（细粒度同步与并发数据结构）](../lec16-finegrained/) 与 [Lecture 17（事务内存）](../lec17-transactions/) 四大硬核主题。本精学导读以第一性原理重构全卷 **4 道正式计分题**与 **12 道官方练习题**，打通“MSI 监听总线逐拍核算 → LL/SC 与 CAS 硬件耦合 → 弱内存序击穿互斥证明 → 并发链表/图/哈希表/边锁 BST 无死锁设计”的完整工程闭环。

---

## 一、核心脉络与直觉建立：从单条缓存行到并发数据结构的安全闭环

### 1.1 为什么多核并发编程会同时在四个层级“失控”？

在单核顺序执行的世界里，程序员只需要关心逻辑正确性与算法复杂度。一旦进入多核共享内存处理器，**性能**与**正确性**会在四层抽象上同时撕裂，而 WA4 的 16 道题目正是对这四道裂缝的精准解剖：

1. **硬件复制层（Cache Coherence）**：每个核心的私有 L1/L2 写回缓存让同一份数据存在多个物理副本。哪怕两个线程操作的是**逻辑上完全独立的变量**，只要它们不幸落入同一条 64 字节缓存行，写失效协议（MSI）就会强行将两条写流串行化为总线乒乓风暴（**伪共享**，False Sharing）。
2. **原子原语层（LL/SC 与 CAS 的总线语义）**：高级语言里的“一次原子比较交换”在一致性总线眼里绝非免费的只读判断——**每一次 `CAS`（无论成功还是失败）都被硬件视为一次写操作（`PrWr`）**，必须广播 `BusRdX` 强抢 `M` 态。这直接决定了“低争用直接 `CAS`（TAS）最快、高争用必须先只读过滤（TTAS / Read-before-CAS）”的反直觉性能分水岭。
3. **跨地址重排层（Memory Consistency）**：即便单个地址的 MSI 协议完美无瑕，现代微架构的写缓冲区（Store Buffer）与乱序执行引擎仍会重排**不同地址**的读写顺序。只要硬件放松了 `W→W`（写后写）或 `W→R`（写后读，即读越过前序写）中的任意一条，朴素的自旋锁就会在**不违反单地址一致性**的前提下彻底丧失互斥性。
4. **并发结构层（Fine-Grained Locking）**：为了把粗粒度大锁拆成高并发细粒度锁（链表节点锁、像素锁、图邻居锁、哈希桶锁、BST 边锁），程序员必须同时守住三条底线：**不破坏结构不变量**（防丢失更新与悬空指针）、**不存在锁依赖环**（防死锁与自死锁）、**不陷入对称互让**（防活锁）。

```text
                       [ WA4 共享内存并发全栈知识图谱 ]
                                       │
       ┌───────────────────────────────┼───────────────────────────────┐
       ▼                               ▼                               ▼
 1. 硬件缓存一致性 (MSI)        2. 原子原语与内存序              3. 细粒度并发数据结构
 ├── 状态机与 BusRd/RdX/WB      ├── LL/SC 链接失效与 O(P^2)      ├── 双向链表无锁交错破坏
 │   (Prob 1, Prac 1)           │   仲裁串行化 (Prob 2A/2B)      │   与双向交替锁死锁 (Prob 4)
 ├── 伪共享周期精确核算         ├── CAS 隐式写语义与争用临界     ├── 非回退 trylock 与不对称
 │   (Prac 4: 4B vs 8B;         │   * 持锁核 != M 态核 (Prob 3A) │   退让防活锁 (Prob 4D, Prac 6)
 │    Prac 5: ISPC 交错 vs 分块) │   * atomicMin1 vs 2 (Prac 7)   ├── 全局锁序与自死锁边界
 └── 内存布局与 Amdahl 调优     │   * 低争用 TAS > TTAS (Prac 8B)│   * 像素双锁/事务 (Prac 8)
     * AoS → SoA (Prac 2)       │   * 局部归约与双检锁 (Prac 9)  │   * 图邻居锁 (Prac 10)
     * 64B 对齐与归约并行       └── 弱内存序击穿互斥证明         │   * 双键哈希表 idx1==idx2
       (Prac 3: Bad Bunny)          W→W 与 R→W 重排 (Prob 3B)    │     (Prac 11)
                                                                 └── 边锁 BST 提前解锁漏洞
                                                                     与自顶向下交替锁 (Prac 12)
```

### 1.2 全卷 16 题考点与核心模型速查表

| 题目编号 | 主题场景 | 核心考察机制 | 标志性定量 / 工程结论 |
| :--- | :--- | :--- | :--- |
| **Problem 1** | MSI 缓存状态热身 | `S→M` 升级未命中、`M→I`/`M→S` 回写 | 写权限缺失触发 `BusRdX`；远端 `M` 遇读降 `S`、遇写降 `I` 且均发 `BusWB` |
| **Problem 2** | LL/SC 读写锁与总线追踪 | 合作等待 vs 强制失效；3 核冲突仲裁 | $P$ 核并发 `read_unlock` 需 $P(P+1)/2$ 次 LL/SC；低编号胜出打断他核 LL |
| **Problem 3** | CAS 锁所有权与弱内存序 | `CAS` 恒为 `PrWr`；`W→W` 与 `R→W` 重排 | 持锁核常为 `I` 态；两条重排路径均可让后入线程读到 `x == 0` |
| **Problem 4** | 无锁/交替锁有序双向链表 | 区间竞态、对向死锁、非回退 `trylock` | 无删除操作保证 `cur` 永不失效，但重锁后**必须重读 `cur->next`** |
| **Practice 1** | MSI 状态机进阶追踪 | 连续 `M` 态本地命中与跨核写回接管 | `M` 态下的所有读写均 0 总线事务，换核写必触发 `BusRdX + BusWB` |
| **Practice 2** | Angry Students 游戏更新 | 8 B 结构体打包引发 64 B 行伪共享 | 线程分工不可变时必须用 **AoS → SoA** 彻底物理隔离数组 |
| **Practice 3** | Bad Bunny / Kayvon 投票 | 32 B 伪共享对齐 + Amdahl 串行归约 | `NUM_SONGS: 8→16` 恰好满 64 B；大桶数时必须并行化 `barrier` 后归约 |
| **Practice 4** | 计数器 4 B vs 8 B 缓存行 | MSI 精确周期建模（1 / 10 / 21 / 32 cyc） | 行宽翻倍引发每轮伪共享：单核耗时从 $2N+20$ 暴涨至 $32N-10$（$16\times$） |
| **Practice 5** | ISPC `sinx` 单核 vs 4 核 | 单核 SIMD 无一致性开销；交错 vs 分块 | 32 次写入从 632 周期（交错）骤降至 48 周期壁钟 / 72 核周期（分块） |
| **Practice 6** | 含删除的并发双向链表 | 对向交替锁死锁 + **无活锁**修复 | 正向操作永不退让，仅 `insert_tail` 用 `trylock` 且失败回退至 `tail` |
| **Practice 7** | `atomicMin1` vs `atomicMin2` | 递增 vs 递减数组下的只读短路优化 | 递增数组下 `0` 瞬间锁定，只读短路让全核稳居 `S` 态、0 总线失效 |
| **Practice 8** | Eras Tour 舞台像素渲染 | 单锁无死锁、低争用 TAS>TTAS、双锁排序 | 百万像素 4 线程近零争用：`LOCK_A` 仅 1 次总线事务，优于 `LOCK_B` 的 2 次 |
| **Practice 9** | Harry Kane 点球模拟 | 同步占比、局部归约、`lowest_vid` 双重 Bug | 轻计算用线程局部 `local_min`；双字段更新须锁保护且配合双检锁减耗 |
| **Practice 10** | 无向图邻域均值更新 | 邻接表乱序加锁引发环路死锁 | Graph A 与 B 均在 `(0,1)` 处死锁；须对 `{id} ∪ neighbors` 升序加锁 |
| **Practice 11** | 三锁死锁与双键哈希表 | 全局锁序 + 哈希碰撞自死锁边界 | 每桶独立锁 + 桶号升序加锁，**必须特判 `idx1 == idx2`** 防自死锁 |
| **Practice 12** | 边锁并发 BST | 提前释放父边致节点丢失 / UAF 漏洞 | `insert_sync` 改先锁子边再解锁父边；`remove_max` 独占根锁锁死并发插入 |

<div class="intuition-box" markdown="1">
<div class="box-label">第一性原理铁律 · 攻克 WA4 与并发系统面试的五条黄金判据</div>

1. **MSI 状态跃迁判据**：只要某核在 `I` 或 `S` 态发起写操作（包括**失败的 `CAS`**），必发 `BusRdX`；只要远端核在 `M` 态嗅探到任何总线事务，必发 `BusWB`（遇 `BusRd` 降为 `S`，遇 `BusRdX` 降为 `I`）。
2. **伪共享几何判据**：检查两个并发写入地址的偏移差是否小于 **缓存行宽** $B$（通常 64 B）且跨过同一对齐边界；若两线程写入交织在同一数组结构体中，优先考虑 **AoS → SoA** 或 **`alignas(64)` 填充**。
3. **TAS vs TTAS 争用判据**：在无 E 态的 MSI 协议下，**无争用冷锁**时直接 `CAS`（`I→M`，1 次总线事务）快于先读后 `CAS`（`I→S→M`，2 次总线事务）；一旦存在多核争用，先只读检查（`S` 态本地自旋）立刻带来数量级优势。
4. **弱内存序双面破局判据**：看到允许 `W→W` 和 `W→R`（Read-After-Write）重排的题目，立即分别检查写者（临界区写是否晚于 `unlock` 写可见）与读者（临界区读是否早于 `lock` 写提前投机执行）。
5. **多锁正确性三问**：① 持锁期间是否绝不出现“先解锁当前再锁下一跳”的空窗？② 同时持有多把锁时是否存在**全局严格全序**（且排除 `id1 == id2` 自死锁）？③ 引入 `trylock` 打破死锁时，是否通过**不对称退让**避免活锁，且在无锁重入后**重新校验已失效的指针/条件**？

</div>

---

## 二、关键机制、数学推导与代码剖析

### 2.1 监听一致性协议（MSI）的精确状态机与周期核算模型

WA4 的全部缓存一致性定量题均建立在 **写回、写失效 MSI 监听协议**（Write-Back, Write-Invalidate Snooping MSI）之上。做题前必须将两张转移表刻入肌肉记忆：

| 当前状态 | 本地处理器事件（Processor Action） | 发出总线事务 | 下一状态 | 远端嗅探事件（Bus Snoop） | 响应总线动作 | 下一状态 |
| :---: | :--- | :---: | :---: | :--- | :---: | :---: |
| **`I`** | `PrRd`（读缺失） | `BusRd` | `S` | `BusRd` / `BusRdX` | 无（`--`） | `I` |
| **`I`** | `PrWr`（写缺失） | `BusRdX` | `M` | `BusRd` / `BusRdX` | 无（`--`） | `I` |
| **`S`** | `PrRd`（本地读命中） | 无（`--`） | `S` | `BusRd` | 无（`--`） | `S` |
| **`S`** | `PrWr`（**升级写缺失**） | `BusRdX` | `M` | `BusRdX` | 无（`--`） | **`I`** |
| **`M`** | `PrRd` / `PrWr`（本地读写命中） | 无（`--`） | `M` | `BusRd` | **`BusWB`** | **`S`** |
| **`M`** | — | — | — | `BusRdX` | **`BusWB`** | **`I`** |

在 WA4 的总线延时模型中（处理器动作 $t_{\text{proc}} = 1\text{ cycle}$，每次总线事务 $t_{\text{bus}} = 10\text{ cycles}$），每一次访存操作精确落入四档耗时：

$$
T_{\text{hit}} = 1,\qquad
T_{\text{miss, clean}} = 1 + 10 = 11,\qquad
T_{\text{miss, dirty-owner}} = 1 + 10\text{ (BusRd/RdX)} + 10\text{ (远程 BusWB)} = 21
$$

由此导出伪共享场景下一次 `(*counter)++`（1 次 `PrRd` + 1 次 `PrWr`）的**稳态周期对比**：
- **无伪共享**（稳态留在 `M`）：$1 + 1 = \mathbf{2\text{ cycles/iter}}$；
- **每轮伪共享**（每次启动时对方在 `M`、自己在 `I`）：`PrRd` 触发 `BusRd + 远程 BusWB`（21 cyc）+ `PrWr` 触发 `BusRdX` 使对方 `S→I`（11 cyc）$= \mathbf{32\text{ cycles/iter}}$，单核访存延迟直接暴涨 **$16\times$**！

#### 1. 正式题 Problem 1 & 练习题 Practice 1：MSI 状态追踪全表

在 **Problem 1** 中，P0 与 P1 各自缓存可容纳 2 条缓存行（X 与 Y 互不驱逐）。逐行追踪全部 9 步操作如下（第 1–4 步为题干示例，第 5–9 步为待填解答）：

| # | 操作 | 触发总线事务与远端嗅探动作 | P0 X | P1 X | P0 Y | P1 Y |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | `P0 LOAD X` | P0 `I→S`（`BusRd`） | `S [MISS]` | `I` | `I` | `I` |
| 2 | `P0 LOAD Y` | P0 `I→S`（`BusRd`） | `S` | `I` | `S [MISS]` | `I` |
| 3 | `P1 LOAD Y` | P1 `I→S`（`BusRd`） | `S` | `I` | `S` | `S [MISS]` |
| 4 | `P1 LOAD Y` | P1 本地读命中（无总线事务） | `S` | `I` | `S` | **`S [HIT]`** |
| 5 | `P1 STORE Y` | P1 `S→M`（`BusRdX` 权限升级）；P0 嗅探 `BusRdX` 失效 `S→I` | `S` | `I` | **`I`** | **`M [MISS]`** |
| 6 | `P0 STORE Y` | P0 `I→M`（`BusRdX`）；P1 嗅探 `BusRdX` 触发 `BusWB` 并 `M→I` | `S` | `I` | **`M [MISS]`** | **`I`** |
| 7 | `P0 LOAD X` | P0 本地读命中（无总线事务） | **`S [HIT]`** | `I` | `M` | `I` |
| 8 | `P1 STORE X` | P1 `I→M`（`BusRdX`）；P0 嗅探 `BusRdX` 失效 `S→I` | **`I`** | **`M [MISS]`** | `M` | `I` |
| 9 | `P0 LOAD X` | P0 `I→S`（`BusRd`）；P1 嗅探 `BusRd` 触发 `BusWB` 并 `M→S` | **`S [MISS]`** | **`S`** | `M` | `I` |

> **高频易错点**：第 5 行 `P1 STORE Y` 虽然数据已在 P1 缓存中，但 P1 仅处于 `S` 态、没有独占写权限，必须发出 `BusRdX` 作废 P0 的副本，在一致性统计中记为一次 **写权限未命中（Upgrade Miss / Coherence Miss）**。

同理，**Practice Problem 1** 在给定前 4 行（执行完 `P0 LOAD X`, `P0 LOAD X`, `P1 STORE Y`, `P1 STORE X` 后状态为 `I | M | I | M`）之后，后 5 行结果极其干脆：
- Row 5–7（`P1 LOAD Y`、`P1 STORE Y`、`P1 LOAD Y`）：P1 已独占 Y 的 `M` 态，连续三次全部 **`M [HIT]`**，零总线事务，状态保持 `I | M | I | M`；
- Row 8（`P0 STORE X`）：P0 `I→M [MISS]`（`BusRdX`），P1 嗅探触发 `BusWB` 并 `M→I` → 状态 **`M [MISS] | I | I | M`**；
- Row 9（`P0 STORE Y`）：P0 `I→M [MISS]`（`BusRdX`），P1 嗅探触发 `BusWB` 并 `M→I` → 状态 **`M | I | M [MISS] | I`**。

#### 2. 练习题 Practice 4 & Practice 5：伪共享周期精确核算

**Practice Problem 4（`(*counter)++` 在 4 B vs 8 B 缓存行下的对比）**
双核各自在 16 B 全相联私有缓存上交替执行 `NUM_ITERS` 轮 `(*counter)++`（每轮 1 次 `PrRd` + 1 次 `PrWr`，所有缓存行在 `barrier()` 后清空为 `I`）：

- **Part A（4 B 缓存行——零伪共享）**：`counter[0]` 与 `counter[1]` 分属两条独立缓存行。
  - 第 0 轮：`I→S`（11 cyc）+ `S→M`（11 cyc）$= 22\text{ cyc}$；
  - 第 $1 \dots N-1$ 轮：每轮 `M→M` 读命中（1 cyc）+ `M→M` 写命中（1 cyc）$= 2\text{ cyc}$；
  - 单线程内存系统耗时：
    $$T_{\text{4B}} = 22 + 2(\text{NUM\_ITERS} - 1) = \mathbf{2 \cdot \text{NUM\_ITERS} + 20}\text{ cycles}$$
  - 单核状态转移统计：`I→S` 1 次，`S→M` 1 次，`M→M (PrRd)` $\text{NUM\_ITERS}-1$ 次，`M→M (PrWr)` $\text{NUM\_ITERS}-1$ 次。
- **Part B（8 B 缓存行——每轮惨烈伪共享）**：`counter[0]` 与 `counter[1]` 挤进同一条 8 B 缓存行，双核严格交替执行。
  - Core 0 第 0 轮：双方皆为 `I`，耗 $11 + 11 = 22\text{ cyc}$ 后 Core 0 处于 `M`；
  - Core 1 第 0 轮：嗅探驱逐 Core 0 的 `M` 态——`PrRd` 耗 $1 + 10 + 10 = 21\text{ cyc}$（Core 0 `M→S` 并 `BusWB`），`PrWr` 耗 $1 + 10 = 11\text{ cyc}$（Core 0 `S→I`），合计 **32 cyc**；
  - 此后两核每一轮都在 `I` 态起步、抢夺对方的 `M` 态，恒耗 **32 cyc/轮**！
  - 单线程自身内存服务周期：先手 Core 0 为 $22 + 32(\text{NUM\_ITERS}-1) = \mathbf{32 \cdot \text{NUM\_ITERS} - 10}$，后手 Core 1 为 $\mathbf{32 \cdot \text{NUM\_ITERS}}$（较 4 B 行恶化 **$16\times$**）；若计入两核串行总线等待的总壁钟时间，则高达 $\mathbf{64 \cdot \text{NUM\_ITERS} - 10}$ 周期（恶化 **$32\times$**）。
  - 状态转移统计（以先手 Core 0 为例）：`I→S` 共 $\text{NUM\_ITERS}$ 次，`S→M` 共 $\text{NUM\_ITERS}$ 次，被动 `M→S (BusRd/BusWB)` 共 $\text{NUM\_ITERS}$ 次，被动 `S→I (BusRdX)` 共 $\text{NUM\_ITERS}$ 次，本地命中 **`M→M` 为 0 次**（后手 Core 1 最后收尾，故被动 `M→S` 与 `S→I` 各为 $\text{NUM\_ITERS}-1$ 次）。

**Practice Problem 5（ISPC `ispc_sinx` 在 4 核 32 B 缓存行下的交错 vs 分块写入）**
- **Part A（原生 ISPC 单 Gang 为何几乎不涉及缓存一致性）**：ISPC 编译器将同一个 Gang 内的所有程序实例编译为**单核单线程的 SIMD 向量指令**，共享同一核心的私有 L1 缓存，不涉及跨核私有缓存副本同步。
- **Part B（4 核交错写入 `result[0..31]`）**：32 个 `float`（128 B）共占 **4 条 32 B 缓存行**（每行 8 个 `float`）。在严格交错序列 `P0, P1, P2, P3, P0, P1, P2, P3` 下，每条缓存行的第 1 次写入（`P0`）为冷写缺失（`I→M`，11 cyc），其余 7 次写入全部撞上上一核的 `M` 态（`I→M` + 远端 `M→I` `BusWB`，每次 21 cyc）：
  $$T_{\text{interleaved}} = 4 \times (11 + 7 \times 21) = 4 \times 158 = \mathbf{632\text{ cycles}}$$
  全核总转移：`I→M` **32 次**（4 次无回写、28 次伴随远端 `BusWB`），`M→I` **28 次**，`M→M` **0 次**。
- **Part C（4 核分块写入：每核独占 8 个连续 `float` = 整条 32 B 缓存行）**：
  每核仅第 1 次写触发 `I→M`（11 cyc），后 7 次写全部本地 `M→M` 命中（各 1 cyc）！
  全核总转移：`I→M` **4 次**，`M→M` **28 次**，`M→I` **0 次**！
  - 四核累计工作周期 $= 4 \times (11 + 7) = \mathbf{72\text{ core-cycles}}$；
  - 考虑 4 次 `BusRdX` 在总线上串行化而各核本地 `M→M` 命中完全并行，壁钟时间仅需 $4 \times 10\text{ (串行总线)} + 1 + 7 = \mathbf{48\text{ cycles}}$（若首拍 `PrWr` 也串行排布则为 51 cycles），较交错模式提速超过 **$13\times$**！

#### 3. 练习题 Practice 2 & Practice 3：伪共享内存布局重构与 Amdahl 陷阱

**Practice Problem 2（Angry Students：为什么不能随便改按索引分块？）**
- **A（性能雪崩根因）**：`struct Student { float position; float angriness; };` 仅占 8 B，一条 64 B 缓存行密集打包了 **8 名连续学生的两个字段**。Thread 0 写 `position`、Thread 1 写 `angriness` 同速推进 `i = 0..N-1`，在每一条缓存行上疯狂互毁对方的 `M` 状态，引发严重伪共享。
- **B（严格满足约束的修复）**：注意题干明确限制 **“不允许改变每个线程所执行的计算任务（not allowed to change what computations are performed by each thread），且不得显著增加内存占用”**！因此不能简单改成“Thread 0 算前半学生的双字段、Thread 1 算后半学生的双字段”，也不可用结构体 `padding[60]` 把内存膨胀 8 倍。唯一零内存膨胀且严格满足分工约束的正解是将 **AoS（Array of Structures）重构为 SoA（Structure of Arrays）**：

```cpp
// AoS -> SoA：零额外内存占用，彻底消除双线程伪共享，且严格保留两线程原有计算分工
alignas(64) float positions[N];
alignas(64) float angriness[N];

void update_positions() {
    for (int i = 0; i < N; i++) positions[i] = compute_new_position(i);
}
void update_angriness() {
    for (int i = 0; i < N; i++) angriness[i] = compute_new_angriness(i);
}
```

**Practice Problem 3（Bad Bunny & Olivia 粉丝投票 + Prof. Kayvon 幻灯片投票）**
- **A（Olivia 为什么反直觉地完胜 Bad Bunny？）**：
  - 当 `NUM_SONGS = 8` 时，`partial_counts[0][0..7]` 仅占 $8 \times 4 = \mathbf{32\text{ B}}$。由于数组按 64 B 对齐，`partial_counts[0]` 与 `partial_counts[1]` **严丝合缝地挤在同一条 64 B 缓存行内**！双核在 $10^7$ 次投票累加中陷入 100% 伪共享，而负载均衡完全不是问题（两线程各扫 $5\times 10^6$ 条记录）。
  - **Olivia 胜出**：将 `NUM_SONGS` 从 8 增大到 **16** 后，`partial_counts[0][0..15]` 恰好撑满一整条 **64 B 缓存行**，`partial_counts[1]` 自动对齐到下一条独立缓存行！伪共享归零，尽管统计的歌曲数翻倍，实际运行速度反而跃升至近 $2\times$ 线性加速！（生产代码中应声明 `partial_counts[2][16]` 做显式 64 B 行填充，而非改变业务统计范围。）
- **B（Prof. Kayvon：`N = 5,000`，`NUM_SLIDES = 2,000` 扩展失效的诊断与修复）**：
  - **诊断（Amdahl 串行瓶颈）**：当票数骤降至 $N = 5000$ 而桶数暴涨至 $2000$ 时，并行计数阶段每线程仅迭代 $2500$ 次，但 `barrier()` 之后由 Thread 0 **独自串行归约 2000 个桶**，串行比例高达 $\sim 28\%$–$40\%$，彻底卡死双核加速比。
  - **修复**：在 `barrier()` 之后把归约循环也平分给两个线程并行完成。顺带注意一个精妙的硬件细节：`NUM_SLIDES / 2 = 1000` 对应 $4000\text{ B} = 62.5$ 条缓存行，`counts[999]` 与 `counts[1000]` 恰好共处同一条 64 B 缓存行——若将切分点取为 16 的倍数（如 `SPLIT = 1008`），连这最后 1 条边界缓存行的伪共享也能一并消除！

```cpp
const int SPLIT = ((NUM_SLIDES / 2 + 15) / 16) * 16; // 对齐 64B 边界（1008），彻底消除边界伪共享

// Thread 0:
for (int i = 0; i < N / 2; i++)
    if (votes[i] < NUM_SLIDES) partial_counts[0][votes[i]]++;
barrier();
for (int i = 0; i < SPLIT; i++)
    counts[i] = partial_counts[0][i] + partial_counts[1][i];

// Thread 1:
for (int i = N / 2; i < N; i++)
    if (votes[i] < NUM_SLIDES) partial_counts[1][votes[i]]++;
barrier();
for (int i = SPLIT; i < NUM_SLIDES; i++)
    counts[i] = partial_counts[0][i] + partial_counts[1][i];
```

---

### 2.2 原子原语（LL/SC & CAS）与硬件一致性的深层耦合

![书面作业 4 Problem 2B 官方原图：三处理器并发执行 read_unlock（LL/SC）的 MSI 总线事务追踪表与 MSI 协议状态机图](/assets/images/written_s04.png)

#### 1. 正式题 Problem 2A：软件读写锁 vs 硬件 MSI 的本质分野

表面上看，软件读写锁（`read_write_lock`）与硬件 MSI 协议都在维护“单写多读（SWMR）”不变量，但二者的**并发控制哲学截然相反**：

- **核心差异（被动合作等待 vs 主动抢占失效）**：
  - 在题干的 `read_write_lock` 中，写者通过把 `is_write_locked` 置 1 挡住新读者后，只能**被动自旋等待**（`while (l->num_readers > 0);`），直到所有既有读者**自愿调用 `read_unlock` 释放读权**；
  - 在写失效 MSI 协议中，写者广播 `BusRdX` **主动强制驱逐**全芯片所有读者的共享副本（`S → I`），根本不需要征求读者同意，也无需追踪当前有多少个读者。
- **为什么硬件缓存一致性几乎不可能采用读写锁风格（三大工程死穴）**：
  1. **缺少“读结束”语义，引发饥饿与死锁**：CPU 指令集里普通 `LOAD` 指令没有配对的 `unlock_read` 指令，硬件控制器无从知晓核心何时不再读取某缓存行；若写者傻等读者主动释放，系统极易永久饿死或死锁。
  2. **把本地只读命中变成全局原子写**：为每条 64 B 缓存行维护全局 `num_readers` 与 `is_write_locked` 不仅带来庞大存储元数据开销，更致命的是**每次读缓存都必须原子递增/递减共享计数**，彻底摧毁多核并发读的局部命中扩展性。
  3. **多缓存行交错升级死锁**：一旦两条指令同时持有两张不同缓存行的读权并交叉申请写权，硬件微架构层面就会直接锁死。

> **代码细节点睛**：留意 `read_lock` 为何在递增 `num_readers` 之前还要先抢占 `is_write_locked`？如果不抢锁而只判断 `if (l->is_write_locked == 0)`，就会产生经典的 **TOCTOU 竞态**：读者刚看到 `0`，写者就把 `is_write_locked` 改为 `1` 并看到 `num_readers == 0` 冲进临界区，随后读者才把 `num_readers` 加成 `1`，导致读写同时进入临界区！

#### 2. 正式题 Problem 2B：三处理器并发 `read_unlock`（LL/SC）全时序推演

硬件实现 **LL/SC**（Load-Linked / Store-Conditional）直接复用了一致性协议的监听机制：`LL` 发出 `PrRd` 并在本核 Link Register 登记目标地址；只要本核嗅探到针对该缓存行的 `BusRdX`（被其他核写入失效），Link Register 立即清零，随后该核的 `SC` 必然返回 `false` 并重跑 `while` 循环。

当 P0、P1、P2 同步执行 `read_unlock`（且总线冲突时**编号最小的核心胜出**）时，6 拍完整追踪表如下：

| 步序 | P0 | P1 | P2 | Bus transactions（总线事务） | Cache States（缓存状态） | Data comes from（数据来源） |
| :-: | :-: | :-: | :-: | :--- | :--- | :--- |
| 1 | `LL` | `LL` | `LL` | `P0:BusRd, P1:BusRd, P2:BusRd`（兼容并发读） | `P0:S, P1:S, P2:S` | Memory |
| 2 | `SC` | `SC` | `SC` | **`P0:BusRdX`**（冲突，P0 胜出；P1/P2 链接断裂、SC 失败） | **`P0:M, P1:I, P2:I`** | **P0 Cache**（本地已有数据，仅 `S→M` 权限升级，无总线数据传送） |
| 3 | | `LL` | `LL` | **`P1:BusRd, P2:BusRd, P0:BusWB`**（P0 嗅探读请求回写脏行） | **`P0:S, P1:S, P2:S`** | **P0 Cache**（经由 `BusWB` 供给） |
| 4 | | `SC` | `SC` | **`P1:BusRdX`**（冲突，P1 胜出；P0 与 P2 失效、P2 的 SC 失败） | **`P0:I, P1:M, P2:I`** | **P1 Cache**（仅 `S→M` 权限升级，无总线数据传送） |
| 5 | | | `LL` | **`P2:BusRd, P1:BusWB`**（P1 嗅探读请求回写脏行） | **`P0:I, P1:S, P2:S`** | **P1 Cache**（经由 `BusWB` 供给） |
| 6 | | | `SC` | **`P2:BusRdX`**（P2 升级成功，P1 失效） | **`P0:I, P1:I, P2:M`** | **P2 Cache**（仅 `S→M` 权限升级，无总线数据传送） |

推而广之，当 $P$ 个处理器同步争用同一个 LL/SC 计数器时，每轮只有 1 个核心胜出、其余所有核心全部重跑 `LL`，累计执行的总 `LL/SC` 对数为**二次方膨胀**：

$$
N_{\text{LL/SC}}(P) = \sum_{k=1}^{P} k = \frac{P(P+1)}{2} = \Theta(P^2)
$$

#### 3. 正式题 Problem 3A：为什么“持锁核”往往并不持有锁的 `M` 态？

考察朴素自旋锁 `while (CAS(lock, 0, 1) == 1) {}`：
1. 核心 A 成功执行 `CAS(lock, 0, 1)` 将 `*lock` 从 `0` 改为 `1` 后，核心 A 的缓存行进入 **`M` 态**，随即离开锁循环、进入临界区执行业务代码（不再访问 `lock`）。
2. 与此同时，核心 B、核心 C 等等待线程仍在自旋循环里疯狂调用 `CAS(lock, 0, 1)`。
3. **致命真相**：在缓存一致性硬件眼中，**每一次 `CAS` 无论比较成功还是失败（写回原值 `1`），都是一次不折不扣的写操作（`PrWr`）**！核心 B 发起失败的 `CAS` 时照常向总线广播 **`BusRdX`**，强迫核心 A 对 `lock` 所在缓存行执行 `BusWB` 并**失效（`M → I`）**，转由核心 B 持有 **`M` 态**；下一微秒核心 C 的失败 `CAS` 又从核心 B 夺走 `M` 态……
4. 于是出现极其反直觉的硬件图景：**锁的逻辑持有者（Core A）对锁变量的缓存状态反而是 `I`（Invalid），而锁的物理独占 `M` 态正在一群拿不到锁的失败等待核之间剧烈乒乓！**

#### 4. 争用分水岭全景：Practice 7、Practice 8B 与 Practice 9 联合剖析

将三道练习题放在同一条“争用强度坐标轴”上，就能看穿原子操作优化的全部精髓：

- **高争用 + 高无用写比例 → Read-before-CAS 完胜（Practice 7：`atomicMin2` vs `atomicMin1`）**
  - `atomicMin1` 不管 `val` 是否小于当前值，每次迭代都盲目调用 `atomicCAS`（触发 `BusRdX`）；`atomicMin2` 先做只读判断 `if (new == old) return old;`。
  - 在 **第二种初始化 `values[i] = i`（单调递增）** 下，`atomicMin2` 的相对加速优势**压倒性地更大**！因为全局最小值 `0` 在第 0 次迭代就被写入 `globalMin`，此后近 100% 的迭代都满足 `values[i] >= globalMin`：`atomicMin2` 直接只读短路返回，全芯片所有核心的 `globalMin` 缓存行永久稳定在 **`S` 态（零总线失效）**；而 `atomicMin1` 仍在制造全核 `BusRdX` 失效风暴！
  - 在第一种递减初始化 `VERY_LARGE - i` 下，最小值随迭代不断刷新，两个版本都需要频繁真正执行 `CAS` 更新，相对差距大幅缩小。
- **极低争用 + 冷锁（MSI 无 E 态）→ 直接 TAS 反超 TTAS（Practice 8B：Taylor Swift Eras Tour）**
  - 舞台画面有数百万像素而仅有 4 条随机线段并行绘制，任意两核撞上同一像素的概率趋近于 0，且每次访问的像素锁大概率处于冷态 **`I`**。
  - `LOCK_A`（纯 TAS：`while (CAS(lk, 0, 1) == 1);`）直接发起写操作，**只需 1 次总线事务**（`I → M` via `BusRdX`）即可拿到锁；
  - `LOCK_B`（TTAS：先 `while (*lk != 0);` 再 `CAS`，注：原版 PDF 第 30 页此处有一处笔误写成了 `CAS(...) == 1`，逻辑本意为 `== 0`）先做一次读操作触发**第 1 次总线事务**（`I → S` via `BusRd`），紧接着 `CAS` 升级再触发**第 2 次总线事务**（`S → M` via `BusRdX`），平白付出翻倍的总线开销！
- **计算粒度决定通信瓶颈 + 双字段非原子陷阱（Practice 9：Harry Kane 点球模拟）**
  - **A（`barrier()` 的必要性）**：缺少 `barrier()` 时，Thread 0 可能在其他线程尚未跑完 100 万次模拟前就提前打印 `lowest_so_far`，输出不完整的错误结果。
  - **B（单次模拟 $> 1\text{ s}$）**：计算耗时比 `atomicCAS`（$\sim 100\text{ ns}$）高出 7 个数量级，锁争用占比趋近于 0，**可获得近乎完美的线性加速**。
  - **C（单次模拟仅几条指令）**：**完全无法扩展（甚至慢于单线程）**！所有核心每几纳秒就向同一 `lowest_so_far` 缓存行狂发 `atomicCAS`（且没有只读短路！）。优化之道是**循环内纯线程私有规约 `local_min`，循环外仅同步 1 次**：
    ```cpp
    int local_min = INT_MAX;
    for (int i = 0; i < 1000000; i++) {
        simulate_random_kick(&ball_height);
        if (ball_height < local_min) local_min = ball_height;
    }
    while (local_min < lowest_so_far) { // 先只读过滤，再 CAS！
        int old = lowest_so_far;
        if (local_min >= old) break;
        if (atomicCAS(&lowest_so_far, old, local_min) == old) break;
    }
    ```
  - **D（Slide 35 `lowest_vid` 代码的双重致命 Bug）**：细读原代码会发现它同时踩了**两个坑**：
    1. **控制流 Bug**：`if (ball_height == min_height) lowest_vid = vid;` 被错误地塞进了 `while (atomicCAS(...) != old_lowest)` 重试循环体内！若第一次 `CAS` 无争用直接成功，`while` 循环体根本不执行，`lowest_vid` 压根不会被写入；而若 `CAS` 失败，它反而在没赢下 `CAS` 时就抢先覆写了 `lowest_vid`！
    2. **跨字段非原子竞态**：即便把写入移到 `while` 之后，更新 `lowest_so_far` 与拷贝 `lowest_vid` 仍是两步分离操作——T1 刚把 `lowest_so_far` 改成 `50` 就被抢占，T2 把 `lowest_so_far` 改成 `30` 并写好 `vid2`，随后 T1 恢复执行 `lowest_vid = vid1`，最终打印出 `30 cm` 却保存了 `50 cm` 的视频（甚至两线程并发写 `Video` 结构体导致数据撕裂）！
  - **E（普通互斥锁最小化临界区——Double-Checked Locking）**：在仅重写 `for` 循环体的约束下，将模拟放在锁外，先无锁只读过滤再入锁二次校验（若允许改循环外代码，则同样用线程私有 `(local_min, local_vid)` 做到每线程至多加锁 1 次）：
    ```cpp
    simulate_random_kick(&ball_height, &vid);
    if (ball_height < lowest_so_far) {      // 无锁快速过滤（生产中应用 atomic relaxed/acquire 读）
        lock(&my_lock);
        if (ball_height < lowest_so_far) {  // 持锁后二次确认，防止 TOCTOU 覆盖更优解
            lowest_so_far = ball_height;
            lowest_vid = vid;
        }
        unlock(&my_lock);
    }
    ```

---

### 2.3 弱内存一致性模型如何击穿互斥锁（正式题 Problem 3B）

在 **Problem 3B** 中，两线程通过朴素 CAS 锁保护共享计数器 `x = x + 1`（初始 `x = 0, l = 0`），运行在一台同时放松了 **写后写**（`Write-After-Write`，即 `Store → Store`）与 **写后读**（`Read-After-Write`，即后序 `Load` 可越过前序 `Store`）的弱内存序多核处理器上。假设 Thread 1 先拿到锁，展开两线程的底层访存轨迹：

```text
Thread 1（先持锁执行 x++ 与 unlock）        Thread 2（后抢锁执行 x++）
──────────────────────────────────        ──────────────────────────────
(1) CAS(&l, 0, 1)  [Write l = 1]          (a) CAS(&l, 0, 1)  [Write l = 1]
(2) LOAD  x        [读得 0]                (b) LOAD  x        [读共享变量 x]
(3) STORE x = 1    [Write x]  ──┐         (c) STORE x = ...
(4) STORE l = 0    [Write l]  ◄─┘ W→W重排  (d) STORE l = 0
```

以下**两条完全独立的重排路径**（任一发生即可）都会导致 Thread 2 合法进入临界区却读到过期值 **`x == 0`**：

1. **路径一：Thread 1 发生 `W → W` 重排（释放锁越过临界区写入）**
   - Thread 1 末尾依次发出 `(3) STORE x = 1` 与 `(4) STORE l = 0`。由于硬件放松了写后写顺序（例如非 FIFO 写缓冲区或无序写合并），`(4) STORE l = 0` 可以比 `(3) STORE x = 1` **更早到达全局一致存储并被其他核观测到**。
   - Thread 2 观测到 `l == 0`，立即通过 `CAS(&l, 0, 1)` 获取锁并执行 `(b) LOAD x`。此时 Thread 1 的 `STORE x = 1` 仍滞留在其本地写缓冲区中尚未全局可见，Thread 2 直接读到旧值 **`x == 0`**！
2. **路径二：Thread 2 发生 `R → W`（Write-to-Read）重排（临界区读取越过加锁写操作）**
   - 题干明确 `CAS(&l, 0, 1)` 在一致性协议中被视作一次 **Write** 操作，而紧随其后的 `(b) LOAD x` 是一次 **Read** 操作。
   - 由于硬件放松了写后读顺序，Thread 2 的乱序引擎允许将 `(b) LOAD x` **提前投机执行到 `(a) CAS(&l, 0, 1)` 完成之前**（此时 Thread 1 甚至还没写完 `x = 1` 或还未释放锁），抢先读入 `x == 0`；随后 Thread 1 完成更新并释放锁，Thread 2 的 `CAS` 成功进入临界区，却继续使用早已提前读入的过期值 **`x == 0`**！

> **体系结构到 C++11 的直接映射**：Problem 3B 亲手证明了为什么工业级互斥锁必须在底层的两个端点精确植入内存序约束——**`lock()` 必须携带 Acquire 屏障**（禁止临界区内的后续 Load/Store 向上越过加锁操作），**`unlock()` 必须携带 Release 屏障**（禁止临界区内的前序 Load/Store 向下越过解锁写操作）。

---

### 2.4 细粒度并发数据结构：竞态、死锁、活锁与边界陷阱全剖析

#### 1. 正式题 Problem 4（A–D）：双向链表从无锁崩溃到非回退 `trylock`

给定有序双向链表 `0 <-> 10 <-> 25 <-> 30 <-> 75`，仅存在两个线程：Thread 1 执行 `insert_head`（从头向右），Thread 2 执行 `insert_tail`（从尾向左），**且系统绝无删除操作（NO DELETES）**。

- **Part A（无锁并发 `insert_head(8)` 与 `insert_tail(27)`）：永远正确（Yes）**
  - Thread 1 的遍历与修改完全局限于区间 `[0, 10]`（只改 `0->next` 与 `10->prev`），绝不触及节点 `25` 与 `30`；
  - Thread 2 的遍历与修改完全局限于区间 `[25, 30, 75]`（只改 `25->next` 与 `30->prev`），绝不触及节点 `0` 与 `10`；
  - 两线程读写内存集合**完全不相交**，任何指令交错下结果均精确无误。
- **Part B（无锁并发 `insert_head(27)` 与 `insert_tail(26)`）：必然出错（No）**
  - 两线程撞进同一个目标区间 `(25, 30)`，并发竞争 `25->next` 与 `30->prev`，典型错误有两种：
    1. **节点丢失**：T1 停在 `27->next = 30; 27->prev = 25;` 处；T2 完整插完 `26` 得到 `25 <-> 26 <-> 30`；T1 恢复执行 `30->prev = 27; 25->next = 27;`，直接把节点 `26` 从链表中**覆写抹除**！
    2. **前后指针撕裂（破坏双向不变量）**：若两线程交替写完 `30->prev` 与 `25->next`，会形成如下分裂结构——正向遍历只能看到 `27`，反向遍历只能看到 `26`：
       ```text
       正向 next 链：  ... ──▶ 25 ──▶ 27 ──▶ 30 ──▶ ...
       反向 prev 链：  ... ◀── 25 ◀── 26 ◀── 30 ◀── ...
       ```
- **Part C（1-2-1 交替持锁并发 `insert_head(27)` 与 `insert_tail(26)`）：经典死锁（Deadlock）**
  - T1 从左向右步进，已持有 **`lock(25)`**，正阻塞等待 **`lock(30)`**；
  - T2 从右向左步进，已持有 **`lock(30)`**，正阻塞等待 **`lock(25)`**；
  - 形成 `T1 → lock(30) → T2 → lock(25) → T1` 的循环等待，永久卡死。
- **Part D（使用 `trylock` 且禁止从头重遍历的 `insert_head` 修复）**
  - **关键不变量**：正因为题干保证**没有删除操作**，一旦 T1 推进到节点 `cur`（满足 `cur->value < value`），哪怕临时释放 `cur` 的锁，节点 `cur` 永不从内存消失，且正确的插入点**必然仍在 `cur` 之后**——因此彻底无需回退到 `head`！
  - **致命陷阱（Hint 2）**：当 T1 释放 `cur` 再重新锁回 `cur` 期间，T2 可能已经在 `cur` 后面插入了新节点（例如插入了 `26`）！因此重新拿回 `lock(&cur->lock)` 后，**绝对禁止复用旧的 `next` 指针，必须重新读取 `cur->next`**！

```cpp
void insert_head(Node* head, int value) {
    Node* n = new Node;
    n->value = value;
    Node* cur = head;
    lock(&cur->lock);                  // 始终维持循环不变量：cur->value < value 且持有 cur 锁

    while (true) {
        Node* next = cur->next;        // 【铁律】每次循环必须重读 cur->next，捕捉无锁空窗内的新增节点！
        if (!trylock(&next->lock)) {
            unlock(&cur->lock);        // 立即释放 cur 打破死锁，保留局部指针 cur 不回退到 head
            // 因无 delete，cur 永不悬空且仍满足 cur->value < value
            lock(&cur->lock);          // 重新阻塞获取 cur 锁，待对向线程安全通过后再续推
            continue;
        }
        // 此刻同时持有 cur 与 next 两把锁
        if (value <= next->value) {
            n->next = next;
            n->prev = cur;
            next->prev = n;
            cur->next = n;
            unlock(&next->lock);
            unlock(&cur->lock);
            return;
        } else {
            unlock(&cur->lock);        // 1-2-1 交替持锁前进一步
            cur = next;
        }
    }
}
```

#### 2. 练习题 Practice 6：当链表引入 `delete_head` 且禁止活锁时

对比 Problem 4D，**Practice Problem 6** 新增了两个硬条件：存在 `delete_head` 删除操作，且方案**必须杜绝活锁（允许饥饿）**。
- **Part A**：Test 1 与 Test 2 中的两个操作均严格从表头同向推进（单调锁序），绝不死锁；**Test 3**（`insert_head(13)` 与 `insert_tail(4)`）在链表 `0 <-> 3 <-> 6 <-> 7 <-> 14` 上相向而行，会在相邻节点（如 `6` 与 `7`）处各持一锁互等对方，发生**死锁（永久挂起）**。
- **Part B（不对称退让策略 + 回退至 `tail`）**：
  - **避免活锁**：强制**所有正向操作（`insert_head`、`delete_head`）坚持阻塞 `lock()` 永不退让**；仅让反向操作 **`insert_tail`** 在获取 `cur->prev` 锁时使用 `trylock()`。因为正向线程享有绝对优先权，系统全局永远向前推进，彻底杜绝双方同时退让重试的活锁！
  - **避免悬空指针**：与 Problem 4D 不同，此处存在 `delete_head`！一旦 `insert_tail` 释放 `cur` 的锁，`cur` 随时可能被并发的 `delete_head` 删除释放，因此 `insert_tail` 在 `trylock` 失败释放 `cur` 后**必须从 `tail` 重新开始遍历**（不能原地重锁 `cur`）。

#### 3. 练习题 Practice 8（A/C/D）、Practice 10 与 Practice 11：全局锁序与自死锁边界

这三道题共同验证了多锁编程的同一条铁律——**用严格全序消灭环路，用相等特判消灭自死锁**：

- **Practice 8（Eras Tour 舞台渲染）**：
  - **A（单像素锁）**：**No（不会死锁）**。每线程任意时刻至多持有 1 把锁，不满足死锁的“占有并等待”条件。
  - **C（Travis Kelce 双像素锁）**：**Yes（会死锁）**！线段方向随机，线程 1 可能从像素 $A$ 走向 $B$（先锁 $A$ 再锁 $B$），线程 2 恰好从 $B$ 走向 $A$（先锁 $B$ 再锁 $A$）。修复方式是将二维坐标映射为一维全局编号 `id(x, y) = y * WIDTH + x`，始终先锁小编号再锁大编号：
    ```cpp
    int id1 = ycur * WIDTH + xcur, id2 = ynext * WIDTH + xnext;
    Lock* first  = (id1 < id2) ? &pixelLocks[xcur][ycur] : &pixelLocks[xnext][ynext];
    Lock* second = (id1 < id2) ? &pixelLocks[xnext][ynext] : &pixelLocks[xcur][ycur];
    LOCK(first); LOCK(second);
    if (fabs(pixels[xcur][ycur] - pixels[xnext][ynext]) < 0.5f) pixels[xcur][ycur] -= 0.1f;
    else                                                        pixels[xcur][ycur] += 0.1f;
    UNLOCK(second); UNLOCK(first);
    ```
    （相邻像素必有 `id1 != id2`，因此无自死锁风险。）
  - **D（单 `atomic { ... }` 事务块）**：为最大化并发度、降低事务冲突中止率，事务块应**仅包裹对两个像素的读-改-写 4 行核心逻辑**，绝不可将无共享状态的 `nextPixel()` 或整个 `while` 循环卷入事务：
    ```cpp
    atomic {
        if (fabs(pixels[xcur][ycur] - pixels[xnext][ynext]) < 0.5f)
            pixels[xcur][ycur] -= 0.1f;
        else
            pixels[xcur][ycur] += 0.1f;
    }
    ```
- **Practice 10（Graph A 与 Graph B 并行 `update(0)` 和 `update(1)`）**：
  - **Graph A**：`update(0)` 锁序 `0 → 3 → 4 → 2 → 1`，`update(1)` 锁序 `1 → 0 → 2 → 3 → 4`。**会死锁！** T0 锁 `0`、T1 锁 `1` 后，T1 卡在 `0`，T0 扫完 `3, 4, 2` 后卡在 `1`。
  - **Graph B**：`update(0)` 锁序 `0 → 1 → 4`，`update(1)` 锁序 `1 → 0 → 2`。**同样会死锁！** T0 持 `0` 等 `1`，T1 持 `1` 等 `0`。
  - **统一修复**：将集合 `{id} ∪ neighbor_ids` 按节点 ID 升序排序后依次加锁。
- **Practice 11（三锁死锁与高并发双键哈希表 `tableInsert`）**：
  - **A**：T0 按 `l1 → l2 → l3`、T1 按 `l3 → l2 → l1` 加锁，在 `l2` 两侧形成循环等待死锁；修复为双线程统一按 `l1 → l2 → l3` 加锁。
  - **B（高并发双字符串原子插入）**：给每个桶配备独立锁 `binLocks[NUM_BINS]` 实现跨桶完全并发，按桶下标升序加锁消灭跨线程死锁，并**显式特判 `idx1 == idx2` 防止同一把非重入锁连续加锁两次引发自死锁**：
    ```cpp
    struct HashTable {
        Node* bins[NUM_BINS];
        Lock  binLocks[NUM_BINS]; // 每桶独立锁，最大化不同桶之间的并发度
    };

    bool tableInsert(HashTable* table, string s1, string s2) {
        int idx1 = hashFunction(s1);
        int idx2 = hashFunction(s2);
        bool result = false;

        if (idx1 == idx2) {
            // 关键边界：哈希碰撞或 s1 == s2 时仅加锁一次，杜绝自死锁！
            lock(&table->binLocks[idx1]);
            if (!findInList(table->bins[idx1], s1) && !findInList(table->bins[idx1], s2)) {
                insertInList(table->bins[idx1], s1);
                if (s1 != s2) insertInList(table->bins[idx1], s2);
                result = true;
            }
            unlock(&table->binLocks[idx1]);
        } else {
            // 全局升序锁序：杜绝两线程交叉持桶锁死锁！
            int lo = min(idx1, idx2), hi = max(idx1, idx2);
            lock(&table->binLocks[lo]);
            lock(&table->binLocks[hi]);
            if (!findInList(table->bins[idx1], s1) && !findInList(table->bins[idx2], s2)) {
                insertInList(table->bins[idx1], s1);
                insertInList(table->bins[idx2], s2);
                result = true;
            }
            unlock(&table->binLocks[hi]);
            unlock(&table->binLocks[lo]);
        }
        return result;
    }
    ```

#### 4. 练习题 Practice 12（A–E）：并发边锁 BST 的竞态解构与修复

初始 BST `t` 结构为：`E1 → 35`，`35.L = E2 → 10 (E4, E5)`，`35.R = E3 → 100`，`100.L = E6 → 50 (E8, E9)`，`100.R = E7 → 150 (E10, E11)`。

- **A（`t.insert(40)` 的加解锁序列）**：路径 `35 → 100 → 50 → NULL`（边 `E1 → E3 → E6 → E8`）。因为原版 `insert_sync` 在锁下一条子边前就过早执行了 `e->unlock()`：
  $$\mathbf{L1,\; U1,\; L3,\; U3,\; L6,\; U6,\; L8,\; U8}$$
- **B（`t.remove_max()` 的加解锁序列）**：`remove_max_sync` 沿最右路径一路持有全部祖先边锁不放，直至抵达 `E11 → NULL` 返回 `false`；回溯到节点 `150`（父边 `E7`）时加锁左子边 `E10`、执行 `E7->set(E10->get())`、解锁 `E10` 并 `delete 150`，随后自底向上依次解锁 `E7, E3, E1`：
  $$\mathbf{L1,\; L3,\; L7,\; L11,\; U11,\; L10,\; U10,\; U7,\; U3,\; U1}$$
- **C（`T1: t.insert(140)` 与 `T2: t.remove_max(&v)`，T1 先得 `E1`，最终树仅剩 4 个节点）**：
  - **(a) 精确交错与关键胜负分叉**：
    1. T1 执行 `L1, U1, L3, U3, L7` 读取 `n = 150`，随即**过早执行 `U7`**（释放 `E7`，但手里仍攥着裸指针 `n = 150`，尚未调用 `E10->lock()`）！
    2. T2 乘虚而入，一路执行 `L1, L3, L7, L11, U11`，并**抢在 T1 之前拿到 `L10`**，读到 `E10->get() == NULL`，执行 **`E7->set(NULL)`** 将节点 `150` 从树中彻底摘除，再执行 `U10`。
    3. 随后 T1 拿到 `L10` 向已脱离整棵树的孤立节点 `150` 的左子边 `E10` 写入 `new Node(140)` 并 `U10`（若 T2 此时已执行 `delete 150`，更会触发致命 **Use-After-Free** 内存破坏！）；T2 最终完成 `delete 150, U7, U3, U1`。结果节点 `140` 随 `150` 一起凭空蒸发！
    - *思考分叉*：如果步骤 2 中是 **T1 抢先拿到 `L10`** 并把 `140` 挂上 `E10` 后再解锁 `U10`，那么 T2 随后锁 `E10` 时会读到 `Node(140)` 并通过 `E7->set(140)` 把 `140` 接回 `100` 的右子边，最终会得到合法的 **5 个节点**。因此要构造出“仅剩 4 节点”的错误，**T2 必须先于 T1 获取 `L10`**！
  - **(b) 最终仅剩 4 个节点的残缺树**：
    ```text
             | E1
            (35)
         E2 /   \ E3
        (10)    (100)
       E4/\E5  E6/  \E7 (NULL)
              (50)
             E8/\E9
    ```
- **D（`T1: t.remove_max(&v)` 与 `T2: t.insert(200)`，T1 先得 `E1`，求 `v` 的所有可能值）**：
  - **唯一可能值：`v = 150`**！
  - **证明**：`T1` 先锁住了根边 `E1`，而 `remove_max_sync` 在整个递归摘除最大值并写完 `*val = 150` 返回顶层之前**绝不释放 `E1`**。`T2` 调用 `insert(200)` 第一步就被 `root.lock()` 死死挡在树外，绝无可能在 `T1` 删完 `150` 之前把 `200` 插进树里。
- **E（修正 `BST::insert_sync`——标准边级交替持锁）**：
  - 将 `e->unlock()` 移至 `next->lock()` **之后**（并在重复值早退分支补齐 `e->unlock()`）。由于 `insert_sync` 与 `remove_max_sync` 的所有加锁方向都严格遵守**自顶向下、同层先右后左**的 DAG 偏序，系统既彻底消除悬空节点竞态，又严格保证**无死锁**！

```cpp
bool BST::insert_sync(Edge *e, int val) {
    Node *n = e->get();
    if (n == NULL) {
        e->set(new Node(val));
        e->unlock();
        return true;
    }
    if (n->value == val) {
        e->unlock();               // 重复值早退前必须释放当前边锁
        return false;
    }
    Edge *next = (val < n->value) ? &n->left : &n->right;
    next->lock();                  // 先锁子边（顺树自顶向下单调锁序，无死锁）
    e->unlock();                   // 再解父边：彻底锁死 remove_max 摘除节点 n 的空窗！
    return insert_sync(next, val);
}
```

---

## 三、互动实验与工程自测题

### 3.1 互动实验：直观对比 MESI 静默升级与 WA4 伪共享乒乓

点击下方交互状态机的 4 个事件按钮，按顺序观察双核 64 B 缓存行在 **MESI 协议** 下的跃迁，并与 WA4 的 **MSI 协议** 做两项关键对照实验：

1. **冷读独享对照（事件 1）**：注意 Core 0 冷读后进入了 **`E`（Exclusive）态** 而非 WA4 中的 `S` 态——如果此刻 Core 0 紧接着执行写入（如 Practice 4A 第 0 轮或 Practice 8B 的 `LOCK_B`），MESI 可直接 **`E → M` 静默升级（0 总线事务）**，而 MSI 必须多发一次 `BusRdX`！
2. **伪共享乒乓对照（事件 3 → 事件 4）**：当两核交替写入同一条 64 B 缓存行的不同字节（如 Practice 2 的 `position`/`angriness`、Practice 3 的 `NUM_SONGS=8` 或 Practice 4B 的 8 B 缓存行）时，无论 MSI 还是 MESI 都会退化为无休止的 **`BusRdX` + 远程 `Flush/BusWB`** 互毁风暴！

<div data-widget="cs149-mesi-sim"></div>

### 3.2 高阶工程自测题（点击展开完整推导）

<details class="problem-details">
<summary>自测题 1（跨题变体）：如果 Practice 4A 与 Practice 8B 的处理器从 MSI 升级为 MESI，定量结果会如何反转？</summary>
<div class="details-body" markdown="1">

**题目**：保持所有延迟参数（`PrRd/PrWr = 1 cycle`，`BusRd/BusRdX/BusWB = 10 cycles`）与工作负载不变，仅将缓存一致性协议从 **MSI** 升级为 **MESI**：
1. 重新计算 **Practice 4A**（4 B 缓存行、无伪共享）中单线程执行 `NUM_ITERS` 轮 `(*counter)++` 的总周期数；
2. 重新分析 **Practice 8B**（Eras Tour 极低争用场景）下 `LOCK_A`（TAS）与 `LOCK_B`（TTAS）的总线事务数差异是否依然存在？

**解析与推导**：

1. **Practice 4A 周期缩短 10 周期**：
   - 第 0 轮 `PrRd` 时，由于另一个核心并未缓存该 4 B 缓存行，总线上无共享信号响应，本核直接从 `I` 跃迁至 **`E` 态**（`BusRd`，耗时 $1 + 10 = 11\text{ cycles}$）；
   - 紧接着第 0 轮 `PrWr` 触发 **`E → M` 静默升级**，**零总线事务**，仅耗 $1\text{ cycle}$！
   - 后续 $\text{NUM\_ITERS} - 1$ 轮每轮仍耗 $2\text{ cycles}$，因此总周期数从 $2N + 20$ 降至：
     $$T_{\text{4B, MESI}} = 12 + 2(\text{NUM\_ITERS} - 1) = \mathbf{2 \cdot \text{NUM\_ITERS} + 10}\text{ cycles}$$
   - （而在 **Practice 4B** 的 8 B 缓存行伪共享下，除 Core 0 第 0 轮省 10 cyc 变成 12 cyc 外，此后每一轮对方都处于 `M` 态，本核 `PrRd` 只能进入 `S` 态而非 `E` 态，稳态仍为 **32 cyc/轮**——**MESI 救不了伪共享！**）

2. **Practice 8B 总线事务打平，但 `LOCK_A` 仍有指令/延迟微弱优势**：
   - 在 MESI 下，无争用冷锁 `LOCK_B` 的第一次只读 `while (*lk != 0);` 会将锁缓存行直接拉入 **`E` 态**（1 次 `BusRd`），随后 `CAS` 执行 `E → M` 静默升级（0 次总线事务），总总线事务数从 MSI 下的 **2 次** 降至 **1 次**，与 `LOCK_A`（1 次 `BusRdX`）持平；
   - 不过 `LOCK_B` 仍多执行了一次独立的条件读指令与分支判断，因此在绝对无争用场景下 `LOCK_A` 仍略微精简；一旦出现任何轻度争用（导致行落入 `S` 态），`LOCK_B` 则迅速反超。

</div>
</details>

<details class="problem-details">
<summary>自测题 2（Problem 2B 推广）：若 $P$ 个处理器同步执行 <code>read_unlock</code>，精确计算总线事务总数与 <code>BusWB</code> 次数</summary>
<div class="details-body" markdown="1">

**题目**：沿用 **Problem 2B** 的规则（所有核心初始缓存均为 `I`，同步发起 `LL` / `SC`，冲突时最低编号胜出）。当 $P = 4$（进而推广到一般核心数 $P \ge 2$）时，全部核心完成 `read_unlock` 共产生多少次 `BusRd`、多少次 `BusRdX`、多少次 `BusWB`？

**解析与推导**：

1. **逐轮拆解（第 $k$ 轮剩 $P - k + 1$ 个未完成核心，$k = 1, \dots, P$）**：
   - **第 $k$ 轮 `LL` 阶段**：所有剩余的 $P - k + 1$ 个核心并发发出 `BusRd`；
     - 当 $k = 1$ 时数据来自主存，**无 `BusWB`**；
     - 当 $k \ge 2$ 时，上一轮胜出的核心 $P_{k-2}$ 处于 `M` 态，嗅探到本轮 `BusRd` 必须触发 **1 次 `BusWB`**（只需写回 1 次即可同时满足本轮所有兼容 `BusRd` 读请求）。
   - **第 $k$ 轮 `SC` 阶段**：剩余核心争抢总线，仅有编号最小的 1 个核心成功发出 **1 次 `BusRdX`**，其余核心失效重来。
2. **闭式计数公式**：
   - `BusRd` 总次数 $= \sum_{m=1}^{P} m = \mathbf{\frac{P(P+1)}{2}}$（当 $P = 4$ 时为 **10 次**）；
   - `BusRdX` 总次数 $= \mathbf{P}$（当 $P = 4$ 时为 **4 次**）；
   - `BusWB` 总次数 $= \mathbf{P - 1}$（当 $P = 4$ 时为 **3 次**）。
3. **工程启示**：即使总线能够把同拍多个 `BusRd` 合并服务，由于每轮 `SC` 只能放行 1 个核且打断其余所有核的 LL 链接，总串行延迟轮数为 $2P$ 拍，而核心侧的缓存与总线 `BusRd` 请求总量仍按 $\Theta(P^2)$ 膨胀——这正是高核数下集中式原子计数器必须改用 **分层归约（Combining Tree）** 或 **每核分片计数器（Per-Core Sharded Counter）** 的根本原因。

</div>
</details>

<details class="problem-details">
<summary>自测题 3（Problem 3B 架构落地）：在 x86-TSO 机器上，Problem 3B 的朴素自旋锁还会出错吗？</summary>
<div class="details-body" markdown="1">

**题目**：已知 **x86-64（TSO 内存模型）** 仅放松 **写后读（`W → R`）**，但严格保持 **`W → W`**（Store Buffer 严格 FIFO）、`R → R` 与 `R → W` 顺序，且 `LOCK CMPXCHG` 指令本身自带隐式全内存屏障（Full Fence）。那么将 Problem 3B 的代码直接编译到 x86-64 上（假设编译器未做重排），Thread 2 还有可能读到 `x == 0` 吗？如果把 `unlock` 换成弱序 ARMv8 上的普通 `STR` 指令呢？

**解析与推导**：

1. **在 x86-64（TSO）上不会出错**：
   - **路径一（T1 的 `W→W`）被硬件封死**：TSO 的 Store Buffer 严格遵循 FIFO 排空顺序，T1 的 `STORE x = 1` 必然先于 `STORE l = 0` 全局可见，因此普通 `MOV [l], 0` 在 x86 上天然满足 Release 语义！
   - **路径二（T2 的 `W→R`）被 `LOCK` 前缀封死**：虽然 TSO 允许普通 Store 后方的 Load 提前越过，但 x86 实现 `CAS` 必须使用带 **`LOCK` 前缀的 `LOCK CMPXCHG`**，该指令强行排空 Store Buffer 并充当全屏障，彻底禁止后方的 `LOAD x` 投机越过 `CAS`！
2. **迁移到 ARMv8 / Apple Silicon（弱序模型）立即暴雷**：
   - ARMv8 同时放松了 `W → W` 与 `W → R`！如果 `unlock` 只编译为普通 `STR` 而非 **Store-Release（`STLR`）**，或者 `lock` 中的 CAS 未使用 **Load-Acquire（`LDAXR`/`CASAL`）**，Problem 3B 的两条击穿路径都会在真机上高频复现！
   - 这也是为何 C++11/C11 代码绝不可依赖“在我 x86 笔记本上跑通了”，而必须显式标注 `std::memory_order_acquire` 与 `std::memory_order_release`。

</div>
</details>

<details class="problem-details">
<summary>自测题 4（Problem 4D 破局测试）：如果给双向链表新增 <code>delete</code>，Problem 4D 的非回退代码会怎样崩溃？</summary>
<div class="details-body" markdown="1">

**题目**：假设某工程师直接把 **Problem 4D** 中 `trylock` 失败后“释放 `cur` 再原地 `lock(&cur->lock)`”的代码复制到支持并发 `delete` 的生产双向链表库中。请构造一个具体的 2 线程交错，说明程序会出现哪两类灾难性故障。

**解析与推导**：

构造如下两线程交错（初始 `0 <-> 10 <-> 25 <-> 30 <-> 75`，T1 执行 `insert_head(27)`，T2 执行 `delete_tail(25)` 或另一线程删除 `25`）：
1. T1 推进至 `cur = 25`，持有 `lock(25)`，调用 `trylock(30)` 失败（因为 T2 正持有 `lock(30)` 准备向左删除节点 `25`）。
2. T1 执行 `unlock(&cur->lock)` 释放 `25`，正准备执行下一行 `lock(&cur->lock)`。
3. **灾难发生**：在 T1 无锁的瞬间，T2 成功获取 `lock(25)`，将节点 `25` 从链表中摘除（修改 `10->next = 30; 30->prev = 10;`）并调用 `delete cur;` 释放内存！
4. **两类致命故障**：
   - **故障 1（Use-After-Free 内存崩溃）**：T1 醒来对已经被 `free/delete` 的悬空指针 `cur` 调用 `lock(&cur->lock)`，直接触发段错误或静默破坏堆分配器元数据；
   - **故障 2（幽灵孤岛插入）**：即便采用延迟回收（如 GC / Hazard Pointer）使 `cur` 未立即释放，T1 重锁 `cur` 后把新节点 `27` 挂到了早已脱离主链表的僵尸节点 `25` 后面，`27` 在整个数据结构中永久丢失！
- **正确解法**：只要存在并发删除，无锁退让后绝不可原地重锁 `cur`——必须如 **Practice 6B** 所示采用不对称退让并从受保护的哨兵端点（`head` 或 `tail`）重新遍历，或引入版本校验 + 乐观锁验证协议（Optimistic Validation）。

</div>
</details>

<details class="problem-details">
<summary>自测题 5（Practice 12 扩展）：如果在边锁 BST 中再新增一个 <code>remove_min</code>，系统是否依然绝对无死锁？</summary>
<div class="details-body" markdown="1">

**题目**：基于 **Practice 12E** 修复后的 `insert_sync`（自顶向下交替边锁）与原版 `remove_max_sync`（一路持右脊边锁到底，回溯时锁 `left` 边），现在对称地新增一个 `remove_min_sync`（一路持左脊边锁到底，回溯时锁 `right` 边）。请证明这三个操作并发执行时**是否存在死锁风险**。

**解析与推导**：

**结论：依然绝对无死锁（Deadlock-Free）！**

**严谨偏序证明（构造无环锁依赖图）**：
考察树中任意时刻任意两把被同时持有的边锁 $(e_a, e_b)$ 的加锁先后顺序：
1. **跨层级边（父边 → 子边）**：无论是 `insert_sync`、`remove_max_sync` 还是 `remove_min_sync`，都**严格只允许在持有父边的前提下申请子边**，绝不会从子边向上申请父边。因此任意跨层依赖都是严格沿树深度递增的单向边，不可能形成跨层环路。
2. **同节点双子边（`n->left` 与 `n->right`）**：检查唯一会触及同一节点两条子边的时刻：
   - `insert_sync` 对每个节点至多只选择 `left` 或 `right` 中的**一条**进入，绝不锁同节点的另一条子边；
   - `remove_max_sync` 在锁 `n->left` 之前，**已经先调用了 `n->right.unlock()`**（即 `E11` 是在返回 `false` 时解锁 `U11` 之后，才在父调用栈中执行 `L10` 的！）；
   - 同理，`remove_min_sync` 在锁 `n->right` 之前，**已经先解锁了 `n->left`**！
   - 更进一步，两个删除线程要进入同一节点 `n`，必须先竞争获取该节点唯一的父边锁 `e`，这本身就把同节点上的 `remove_max` 与 `remove_min` 彻底串行化了！
3. 综上，系统中任意时刻持有两把锁的关系必为**严格的父边 → 子边偏序关系**（有向无环图 DAG），不可能构成循环等待，故三者并发**绝对无死锁**！

</div>
</details>

---

<div class="next-section" markdown="1">

完成 WA4 的全链路演练后，你已经打通了共享内存多核并行最核心的硬件-软件契约：如需回溯协议与内存模型的完整理论推导，可精读 [Lecture 14：缓存一致性协议](../lec14-coherence/)、[Lecture 15：内存一致性模型](../lec15-consistency/) 与 [Lecture 16：细粒度同步与无锁并发](../lec16-finegrained/)；如需进一步探索硬件/软件事务内存如何用 `atomic { ... }` 替代脆弱的手工锁序，请前往 [Lecture 17：事务内存（Transactional Memory）→](../lec17-transactions/)。

</div>
