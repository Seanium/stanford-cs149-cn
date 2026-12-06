本精学指南面向多核体系结构与高并发系统工程实践，深度拆解 Stanford CS149 第 16 讲的核心主线：**如何从硬件缓存一致性协议（MSI/MESI）与原子指令（CAS / LL-SC）出发，系统性地设计低争用锁、可证明无死锁的细粒度并发数据结构，以及具备严格进展保证的无锁（Lock-Free）数据结构**。我们将重点展开幻灯片中高度凝练的四大硬核推导：自旋锁总线流量复杂度、手递手锁的严格全序无死锁证明、无锁链表省略逻辑标记位的精确竞态反例，以及 ABA 问题的逐周期追踪与安全内存回收架构对比。

## 1. 系统栈全景定位与并发同步演进图谱

在 Stanford CS149 的后半程体系中，第 14–17 讲构成了完整的共享内存并发技术栈：
- **Lecture 14（缓存一致性）**：硬件通过 MSI/MESI 与目录协议保证**同一内存地址**在多核私有缓存间的一致视图；
- **Lecture 15（内存一致性模型）**：硬件与编译器规定**跨不同内存地址**读写操作的全局可见顺序（SC / TSO / Relaxed 与 Memory Fence）；
- **Lecture 16（本讲：细粒度同步与无锁编程）**：在一致性硬件原语之上构建正确、可扩展的并发锁与并发数据结构；
- **Lecture 17（事务内存 TM）**：将本讲中手工编排的“乐观读取 + CAS 冲突检测”抽象为通用的声明式原子事务。

### 1.1 并发异常状态与非阻塞进展层级

在形式化并发验证中，必须严格区分**活性故障（Liveness Failures）**与**非阻塞进展保证（Progress Guarantees）**：

1. **死锁（Deadlock）**：等待图（Wait-For Graph）中出现有向环，环上所有线程永久阻塞（同时满足 Coffman 四条件：互斥、占有并等待、不可抢占、循环等待）。属于**正确性缺陷**。
2. **活锁（Livelock）**：线程持续消耗 CPU 周期执行指令（如反复冲突中止并重试），但状态机无法跨越进展边界。属于**正确性缺陷**。
3. **饥饿（Starvation）**：系统整体吞吐持续推进，但特定线程因调度策略或抢占不公长期无法获取资源。属于**公平性缺陷**。

![Slide 6：死锁（Deadlock）的循环资源依赖图示——双方同时占有对方推进所需的排他性资源且互不释放](/assets/images/finegrainedsync_s06.png)

![Slide 13：饥饿（Starvation）的不公平调度图示——垂直方向车流持续推进代表系统整体有进展，水平方向车流被迫无限礼让而局部停滞](/assets/images/finegrainedsync_s13.png)

对于不使用锁的非阻塞算法，学术界与工业界按严格强弱关系划分为三个层级（$\text{Wait-Free} \subset \text{Lock-Free} \subset \text{Obstruction-Free}$）：

| 进展层级 | 形式化条件 | 允许单线程被抢占/崩溃 | 防止活锁 | 防止单线程饥饿 | 实现代价与代表结构 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Obstruction-Free（无障碍）** | 任意线程在**孤立执行**（其他线程暂停）时可在有限步内完成 | 是 | 否 | 否 | 需外部竞争管理器；基础乐观 STM |
| **Lock-Free（无锁）** | 在任意并发调度下，有限步内**至少一个线程**完成操作（全局进展） | 是 | 是 | 否 | CAS 循环 + 协作（Helping）；Treiber 栈、MS 队列、Harris 链表 |
| **Wait-Free（无等待）** | **每个线程**均在有界步数内完成操作，与其他线程调度无关 | 是 | 是 | 是 | 硬件原子指令（`fetch_add`）、SPSC 队列、Lazy 链表 `contains()` |

### 1.2 有序并发链表的六代同步范式演进

以有序单链表（`insert` / `delete` / `contains`）为基准测试对象，并发同步策略呈现清晰的“以复杂度换并行度与局部性”演进光谱：

| 同步范式 | 遍历阶段是否产生内存写 | 单次操作加锁次数 | `contains()` 是否无锁 | 内存安全回收难度 | 核心瓶颈 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. 粗粒度全局锁** | 否（持锁后只读） | $1$ | 否 | 极低（直接 `delete`） | 所有操作完全串行化 |
| **2. 细粒度手递手锁** | **是（每步加锁写缓存行）** | $O(L)$ | 否 | 极低（直接 `delete`） | 遍历每步触发 `BusRdX` 写失效风暴 |
| **3. 乐观同步（Optimistic）** | 否（无锁定位 + 锁后重验） | $2$ | 否 | 中（需防遍历踩中已释放节点） | 需二次全表扫描验证 |
| **4. 惰性同步（Lazy）** | 否（逻辑标记 `marked`） | $2$（仅写操作） | **是（Wait-Free）** | 中（延迟回收 / GC） | 写操作仍阻塞 |
| **5. 无锁链表（Harris 2001）** | 否（CAS 仅在修改点） | $0$ | **是（Lock-Free）** | **高（Hazard Ptr / EBR）** | 逻辑标记位指针打包 + 协作物理摘除 |
| **6. 事务内存（HTM / STM）** | 硬件缓存集合追踪 | $0$（推测执行） | 乐观并发 | 低（与运行时协同） | L1 Cache 容量溢出会导致硬件中止 |

---

## 2. 硬件级锁机制与缓存一致性流量定量推导

在多核总线监听（Snooping）架构下，锁的性能瓶颈往往不在临界区计算，而在**锁变量所在缓存行的所有权乒乓（Cache Line Ping-Pong）**。下面定量推导 $P$ 个核心同时竞争同一把锁时，单次锁交接在互连总线上引发的一致性事务复杂度。

### 2.1 T&S vs TTAS vs Ticket vs MCS 流量复杂度推导

假设 $P$ 个核心均在等待同一把锁（当前 P0 持锁，其余 $P-1$ 个核心自旋等待）：

1. **Test-and-Set（T&S）锁**：
   - 等待循环中的每条 `ts` 指令都是原子读-改-写（RMW），硬件必须先获取缓存行的独占写权（**M** 状态），因此**每次循环迭代**必然发出一次 `BusRdX`。
   - 若临界区持续 $T_{\text{cs}}$ 周期、单次 `BusRdX` 耗时 $T_{\text{bus}}$，则在临界区期间总线上产生 $\Theta(T_{\text{cs}} / T_{\text{bus}})$ 次无效的 `BusRdX` 饱和流量，甚至将持锁者 P0 的缓存行不断失效（Slide 20 思考题核心结论：**P0 在持锁期间几乎一直没有该锁缓存行的有效副本**），迫使 P0 在 `unlock` 时也必须重新排队抢夺总线。

2. **Test-and-Test-and-Set（TTAS）锁（为什么是 $O(P^2)$ 流量？）**：
   - **持锁等待期**：$P-1$ 个等待核各发 1 次 `BusRd` 将锁缓存行拉入 **S** 状态，随后 `while (*lock != 0)` 全部命中本地 L1 Cache，**总线流量为 $0$**。
   - **锁释放瞬间的惊群风暴（Thundering Herd）**：
     - P0 执行 `*lock = 0`，发出 1 次 `BusRdX`，使 $P-1$ 个等待核的缓存行全部失效；
     - 所有 $P-1$ 个核立即发生 Read Miss，各自发出 `BusRd` 读到 `0`（计 $P-1$ 次读事务）；
     - 紧接着，所有 $P-1$ 个核几乎同时跳出内循环并执行 `test_and_set`，**集体向总线发出 `BusRdX`**！
     - 设核 $k_1$ 最先赢得总线仲裁，将锁设为 `1`；随后核 $k_2$ 赢得总线（`BusRdX` 使 $k_1$ 失效，读到 `1` 失败）；接着核 $k_3$ 使 $k_2$ 失效并失败……这 $P-1$ 次串行化的 `BusRdX` 导致锁缓存行在 $P-1$ 个核之间连续转移，且每次 `BusRdX` 都会向其他已重新进入 `BusRd` 的核广播失效。
     - 设第 $j$ 个失败者回到 `while (*lock != 0)` 重新 `BusRd` 后，会被尚未完成 `BusRdX` 的剩余 $(P - 1 - j)$ 个核反复失效，从而累计触发的失效/重取总流量为：
       $$\sum_{j=1}^{P-1} O(j) = O(P^2)$$
   - 即便仅统计每次释放触发的直接原子写失效，也是 $O(P)$ 次 `BusRdX` 串行排队，总交接延迟随 $P$ 线性恶化，总总线流量在全缓存场景下呈 **$O(P^2)$** 增长（Slide 25）。

3. **Ticket Lock（票号锁，如何降至 $O(P)$？）**：
   - 每个等待核仅在入队时执行 1 次 `atomic_increment(&next_ticket)`，随后在 `while (my_ticket != l->now_serving)` 上只读自旋（缓存行保持 **S** 状态）。
   - 当持锁者执行 `l->now_serving++` 时，仅发出 **1 次 `BusRdX`** 失效其余 $P-1$ 个核的 `now_serving` 缓存行；随后 $P-1$ 个核各自发出 **1 次 `BusRd`** 重新加载新值——**其中唯一票号匹配的核直接进入临界区，无需任何原子写操作！**
   - 因此，单次锁交接的总线事务严格为 $1 \text{ 次 } \text{BusRdX} + (P-1) \text{ 次 } \text{BusRd} = O(P)$，彻底消除了释放时的写失效风暴，并天然实现 FIFO 公平性。
   - **工程进阶（MCS Lock）**：若将等待标志分散到每个线程私有节点（不同 Cache Line）构成队列，前驱解锁时仅定点写后继节点的私有标志，则单次锁交接的跨核总线流量可进一步降至最优的 **$O(1)$**。

### 2.2 LL/SC 硬件监视器机制与 `std::atomic` 内存序

Slide 30 提问：**如何在缓存一致性处理器上实现 Load-Linked / Store-Conditional（ARM `LDREX` / `STREX`）？**

```text
  Core 0 (CPU Pipeline)                   Coherence Bus / Directory
  +------------------------------------+
  | Reservation Addr Reg: [0x1040]     | <--- 1. LDREX [0x1040]: 加载值并置 Valid=1
  | Reservation Valid   : [  1   ]     |
  +------------------------------------+
           ^
           | 2. Snoop 监听到任意远端核对 0x1040 所在缓存行的 BusRdX / Invalidate
           |    (或本地发生缓存驱逐 / 中断 / 上下文切换)
           +-----> 硬件立即将 Reservation Valid 清零 (0) !
  +------------------------------------+
  | 3. STREX [0x1040], new_val         | ---> 若 Valid==1 则提交写入并返回 0 (成功)
  +------------------------------------+      若 Valid==0 则丢弃写入并返回 1 (失败重试)
```

因为 LL/SC 监测的是**缓存行是否被写过**（物理写入事件），而不是比较读回的数值是否相等，所以**硬件级 LL/SC 在单个缓存行上天然免疫 ABA 问题**；但其工程约束在于：同一缓存行上的**伪共享（False Sharing）**写入、中断或上下文切换都会导致 `STREX` 出现**虚假失败（Spurious Failure）**，因此 C++11 专门区分了允许虚假失败的 `compare_exchange_weak`（适合循环重试，在 ARM 上少一层内嵌循环）与 `compare_exchange_strong`。

<div class="callout" markdown="1">
<strong>硬件工程黄金法则：自旋锁绝不能只做原子写自旋，也绝不能忽略内存序</strong><br>
1. 在 `Lock()` 中，即使基于 `atomicCAS` 实现（Slide 29），也必须先用普通只读循环 `while (l->load(std::memory_order_relaxed) == 1)` 吸收等待流量，再在锁释放瞬间尝试 CAS（TTAS 模式），并配合 x86 `pause` / ARM `yield` 指令降低流水线内存序违规惩罚与功耗。<br>
2. 在 C++11 中，实现互斥锁的最小正确内存序为：加锁成功使用 `std::memory_order_acquire`（禁止临界区读写越界提前到加锁之前），解锁释放使用 `std::memory_order_release`（确保临界区的所有修改在解锁对其他核可见之前全部刷出）。
</div>

---

## 3. 有序并发链表演进与手递手锁的无死锁形式化证明

### 3.1 无锁保护下的双线程指针破坏追踪

在初始有序链表 `3 -> 5 -> 10 -> 11 -> 18` 中，观察两种典型的非原子指针修改竞态（Slides 34–36）：

```text
[竞态 1：并发 insert(6) 与 insert(7) —— 更新丢失]
初始快照：T1 与 T2 均定位到 prev = [5], cur = [10]

  T1: n6->next = [10]          T2: n7->next = [10]
  T1: [5]->next = n6           (此时 5 -> 6 -> 10)
                               T2: [5]->next = n7    <-- 覆盖 [5]->next!
最终结果: [3] -> [5] -> [7] -> [10] -> [11] -> [18]    (节点 [6] 永久孤立泄漏!)

[竞态 2：并发 insert(6) 与 delete(10) —— 悬空指针与断链]
初始快照：T1(insert 6) 与 T2(delete 10) 均定位到 prev = [5], cur = [10]

                               T2: [5]->next = [11]
                               T2: delete [10]       <-- 节点 [10] 已释放!
  T1: n6->next = [10] (悬空!)
  T1: [5]->next = n6           <-- 覆盖 [5]->next，丢失 [11]->[18]!
最终结果: [3] -> [5] -> [6] -> [FREED 10]   (段错误 + 链表后半段丢失!)
```

### 3.2 手递手锁（Hand-over-Hand / Lock Coupling）窗口滑移机制

细粒度手递手锁维护一个**长度恒为 2 的排他锁滑动窗口** `(prev, cur)`：在任何推进步骤中，线程必须先锁定后继节点，才能解锁旧前驱节点，确保在 `prev -> cur` 这条边上绝无其他线程能并发插入或摘除节点：

```text
时间步 t0:  [3] --> [5] --> [10] --> [11] --> [18]
                             ^        ^
                          T0(prev) T0(cur)       T0 持有 lock(10) & lock(11)

时间步 t1:  [3] --> [5] --> [10] --> [11] --> [18]
             ^       ^       ^        ^
          T1(prev) T1(cur) T0(prev) T0(cur)      T1 并行推进，持有 lock(3) & lock(5)

时间步 t2:  T0 执行 [10]->next = [18], unlock(10), unlock(11), delete [11]
            T1 推进至 prev=[5], 释放 lock(3), 立即获得已被 T0 释放的 lock(10)!

时间步 t3:  [3] --> [5] --> [10] --> [18]
                     ^       ^
                  T1(prev) T1(cur)               T1 安全观测到 [10]->next == [18]
```

### 3.3 定理证明：手递手锁的死锁无关性（Strict Total Lock Ordering）

**定理（Slide 46 自检题严谨证明）**：在 Slide 45 给出的有序单链表手递手锁实现（包含 `insert` 与 `delete`）中，**死锁永远不可能发生**。

**证明**：
根据 Coffman 四条件，若能证明系统运行过程中**锁等待图（Wait-For Graph, WFG）永远不可能形成有向环**，即可打破第 4 条件“循环等待（Circular Wait）”，从而彻底排除死锁。

1. **构造全局严格偏序 / 全序关系 $\prec$**：
   定义所有锁对象的集合为 $\mathcal{L} = \{ L_{\text{list}} \} \cup \{ L(u) \mid u \in \text{List} \}$，其中 $L_{\text{list}}$ 为 `list->lock`，$L(u)$ 为节点 $u$ 的锁。按以下规则赋予每把锁一个逻辑序值 $\text{rank}(\cdot)$：
   - 令 $\text{rank}(L_{\text{list}}) = -\infty$；
   - 对于链表中的任意节点 $u$，由于链表维持严格递增有序（或在允许重复键时以物理拓扑从头至尾的位置序作为次级键），令其序值沿链表指针方向严格单调递增：
     $$L_{\text{list}} \prec L(\text{head}) \prec L(u_1) \prec L(u_2) \prec \dots \prec L(u_k)$$
     即对任意存活在链表中的相邻节点对 $(u, v)$（满足 $u\text{->next} = v$），恒有 $L(u) \prec L(v)$。

2. **验证加锁单调性不变式**：
   检视 Slide 45 中 `insert()` 与 `delete()` 的每一处 `lock(...)` 调用：
   - 初始阶段：未持有任何锁 $\to$ 获取 $L_{\text{list}}$；持有 $\{L_{\text{list}}\}$ $\to$ 获取 $L(\text{head})$（满足 $L_{\text{list}} \prec L(\text{head})$）；随后释放 $L_{\text{list}}$。
   - 窗口初始化：持有 $\{L(\text{prev})\}$ $\to$ 读取 `cur = prev->next` 并获取 $L(\text{cur})$。由于当前线程持有 $L(\text{prev})$，`prev->next` 不会在此期间被其他线程修改，故必然满足 $L(\text{prev}) \prec L(\text{cur})$。
   - 循环推进阶段：释放 $L(\text{old\_prev})$ 后，当前仅持有 $\{L(\text{cur}_{\text{old}})\}$（即新的 `prev`），再沿 `next` 指针获取下一个节点的锁 $L(\text{cur}_{\text{new}})$，同样严格满足 $L(\text{prev}) \prec L(\text{cur}_{\text{new}})$。
   - 动态修改保持序关系：
     - `insert` 插入的新节点 $n$ 在 `prev->next = n` 发布之前，其锁 $L(n)$ 不可被任何其他线程访问；发布时满足 $L(\text{prev}) \prec L(n) \prec L(\text{cur})$，不破坏已有节点的相对偏序；
     - `delete` 摘除节点 `cur` 时，原顺序 $L(\text{prev}) \prec L(\text{cur}) \prec L(\text{cur->next})$ 缩减为 $L(\text{prev}) \prec L(\text{cur->next})$，严格单调性依然成立。

3. **反证法排除循环等待**：
   假设某时刻系统陷入死锁，则等待图中必然存在一个包含 $m \ge 2$ 个线程的等待环：
   $$T_0 \xrightarrow{\text{waits for } l_1} T_1 \xrightarrow{\text{waits for } l_2} \dots \xrightarrow{\text{waits for } l_{m-1}} T_{m-1} \xrightarrow{\text{waits for } l_0} T_0$$
   其中线程 $T_i$ 当前持有锁 $l_i$，并阻塞在等待获取锁 $l_{(i+1)\bmod m}$。由上述加锁单调性不变式可知，任一线程只有在已持有序值更小的锁时才会去请求序值更大的锁，因此必然推出：
   $$l_0 \prec l_1 \prec l_2 \prec \dots \prec l_{m-1} \prec l_0$$
   由严格全序关系的传递性与反自反性，可得 $l_0 \prec l_0$，**产生逻辑矛盾**！故等待环永不存在，系统严格无死锁。$\blacksquare$

> **关于 Slide 45 课堂思考题（如何优化 `insert()`？）**：
> 在 Slide 45 的 `insert()` 代码中，当循环因 `cur->value > value` 退出后，线程持有 `prev->lock` 和 `cur->lock` 直到链表指针修改完成才一起释放。但实际上，**一旦确认需要插入在 `prev` 与 `cur` 之间，当前线程已经持有 `prev->lock`**，而任何试图删除 `cur` 或在 `prev` 之后插入的竞争线程都**必须先获取 `prev->lock`**！因此，只要节点 `value` 字段是不可变的（immutable），线程在确认 `cur->value > value` 后即可**立即 `unlock(cur->lock)`**，无需在执行 `n->next = cur; prev->next = n;` 时继续阻塞在 `cur` 后方推进的其他线程；进一步地，引入一个永不删除的哨兵头节点（Sentinel Head, `value = INT_MIN`），还能彻底消除所有操作入口处的全局 `list->lock` 串行瓶颈！

---

## 4. Harris (2001) 无锁链表深度拆解：省略逻辑标记的精确竞态反例

为什么 Slide 60 强调单靠一个 CAS 只能实现“仅支持插入”的无锁链表，而一旦加入“无锁删除”就会彻底崩溃（Slide 61）？下面我们给出**精确的指令级并发交错反例**，直观揭示单字 CAS 的根本局限性，并完整推导 Harris (2001) 的两阶段标记修复方案。

### 4.1 精确并发交错 Bug：省略逻辑标记位导致节点静默丢失

假设有序链表当前状态为 `A -> B -> C -> D`，并且我们天真地尝试直接用单次 `CAS(&prev->next, cur, cur->next)` 来实现无锁 `delete(B)`，同时允许另一个线程并发调用 `insert_after(B, E)`（使用 Slide 60 的 `CAS(&prev->next, old_next, n)`）。

考虑如下精确的时序交错：

| 周期 | 线程 1：`delete(B)` | 线程 2：`insert_after(B, E)` | 内存中的指针状态 |
| :---: | :--- | :--- | :--- |
| $t_1$ | 遍历定位 `prev = A`, `cur = B`, `succ = C` | 遍历定位 `prev = B`, `old_next = C` | `A->next = B`, `B->next = C` |
| $t_2$ | 准备执行 `CAS(&A->next, B, C)` | 创建新节点 `E`，设置 `E->next = C` | `E->next = C`（尚未链接） |
| $t_3$ | 执行 `CAS(&A->next, B, C)` —— **成功！** | 被调度器短暂延迟，尚未执行 CAS | `A->next = C`（`B` 已从主链表摘除） |
| $t_4$ | `delete(B)` 返回成功 | 恢复执行 `CAS(&B->next, C, E)` —— **成功！** | `B->next = E`, `E->next = C` |

**为什么两条 CAS 都能成功？**
因为硬件单字 CAS 只能原子验证**一个内存地址**的值：
- 线程 1 校验并修改的是地址 **`&A->next`**（期望值 `B` 确实匹配，修改为 `C`）；
- 线程 2 校验并修改的是地址 **`&B->next`**（期望值 `C` 确实匹配，修改为 `E`）！

两个地址完全互不相交，硬件完全无法察觉节点 `B` 在 $t_3$ 已经脱离主链表。最终内存拓扑如下所示：

```text
执行前:
  [A] -----> [B] -----> [C] -----> [D]

执行后 (双 CAS 均返回成功!):
  主链表:   [A] ------------------> [C] -----> [D]
                                    ^
  孤立分支: [B] -----> [E] ---------+
             ^
     (B 已脱离链表，导致新插入的 E 永久丢失且不可达！)
```

同理，若线程 1 执行 `delete(B)` 与线程 2 执行 `delete(C)` 并发，线程 1 执行 `CAS(&A->next, B, C)` 而线程 2 执行 `CAS(&B->next, C, D)`，也会导致 **`C` 虽然被“删除”却依然留在主链表 `A -> C -> D` 中**（删除失效）！

### 4.2 Harris (2001) 解决方案：指针最低位偷窃 + 两阶段删除与协作（Helping）

根本矛盾在于：**一旦节点 `B` 决定被删除，必须禁止任何其他线程再修改 `B->next`**。由于无法用单字 CAS 同时更新 `&A->next` 和 `&B->next`，Harris (2001) 将 `B` 的“已删除状态”直接编码进 **`B->next` 这个指针字本身**！

在 32 位或 64 位系统中，动态分配的 `Node` 对象至少按 4 字节或 8 字节对齐，因此所有合法指针的最低有效位（LSB, Bit 0）恒为 `0`。Harris 算法将其复用来存储逻辑删除标志 `MARKED`：

```text
64-bit Node* next 指针布局:
+-----------------------------------------------------------+---+
|                高 63 位：真实的后继节点物理地址              | M |
+-----------------------------------------------------------+---+
                                                              ^
  M = 0 (Unmarked): 节点存活，允许对其 next 字段执行 CAS 插入/修改
  M = 1 (Marked)  : 节点已逻辑删除，其 next 字段永久冻结（Immutable）!
```

**Harris 两阶段无锁删除协议**：
1. **阶段 1 — 逻辑删除（线性化点）**：
   - 删除 `B` 的线程执行 `CAS(&B->next, <C, 0>, <C, 1>)`。
   - 一旦此 CAS 成功，节点 `B` 在逻辑上已被删除，且 `B->next` 的最低位变为 `1`。
   - **拦截并发插入**：此时若线程 2 试图在 `B` 后插入 `E`，其 `CAS(&B->next, <C, 0>, <E, 0>)` 的期望值是未标记的 `<C, 0>`，与当前内存值 `<C, 1>` **严格不匹配，必然失败**！线程 2 失败后重新从头搜索，发现 `B` 已被标记，从而正确地在有效前驱位置重试。
2. **阶段 2 — 物理摘除与无锁协作（Helping）**：
   - 逻辑标记成功后，线程 1 尝试执行 `CAS(&A->next, <B, 0>, <C, 0>)` 将 `B` 物理跳过。
   - **为什么必须引入协作（Helping）？** 如果线程 1 在完成阶段 1 后、执行阶段 2 前被操作系统挂起，其他线程若仅傻等阶段 2 完成就会违反无锁性。因此在 Harris 算法的 `search()` 窗口查找函数中，**任何遍历线程只要发现节点 `B` 的 `next` 带有 `M = 1` 标记，就会主动顺手执行 `CAS(&A->next, <B, 0>, <C, 0>)` 帮它完成物理摘除**，再继续前进！
   - 由此，任何已逻辑删除的节点绝不会阻塞其他线程，整个有序链表严格满足 **Lock-Free（无锁）** 性质。

---

## 5. ABA 问题逐周期追踪与安全内存回收架构对比

### 5.1 ABA 问题的逐周期指令级剖析

在 Treiber 无锁栈（Slide 54）中，`pop()` 的逻辑看似严密，却依赖一个隐藏的错误假设：**“如果 `s->top` 的地址值仍然是 `A`，那么 `A->next` 就仍然指向我刚才读到的 `B`”**。当堆内存分配器（`malloc`/`free` 或对象池）复用刚释放的地址时，该假设立即瓦解。

![Slide 55：Treiber 无锁栈中的 ABA 问题完整交错时序（A、B、C、D 均为虚拟内存地址）](/assets/images/finegrainedsync_s55.png)

下表按 CPU 调度周期精确追踪栈状态、局部变量与分配器自由链表（Freelist）的演化：

| 周期 | 线程 0（执行 `pop()`） | 线程 1（并发 `pop` / `push`） | 共享栈顶 `s->top` 与链表拓扑 |
| :---: | :--- | :--- | :--- |
| $t_0$ | — | — | `top = 0xA`：`[0xA] -> [0xB] -> [0xC] -> NULL` |
| $t_1$ | 读 `old_top = 0xA` | — | 同上 |
| $t_2$ | 读 `new_top = 0xA->next = 0xB` | — | 同上 |
| $t_3$ | **被 OS 抢占暂停（在 CAS 前）** | 开始执行 `pop()`，CAS 成功弹出 `0xA` | `top = 0xB`：`[0xB] -> [0xC] -> NULL`（`0xA` 归 T1 或归还分配器） |
| $t_4$ | 暂停中 | 分配新节点 `0xD`，执行 `push(0xD)` | `top = 0xD`：`[0xD] -> [0xB] -> [0xC] -> NULL` |
| $t_5$ | 暂停中 | 复用地址 `0xA`（如设 `value=42`），执行 `push(0xA)`，置 `0xA->next = 0xD` | `top = 0xA`：`[0xA] -> [0xD] -> [0xB] -> [0xC] -> NULL` |
| $t_6$ | 恢复执行 `CAS(&s->top, 0xA, 0xB)`：<br>硬件比对 `s->top == 0xA` **为真！** 强行写入 `0xB` | — | `top = 0xB`：`[0xB] -> [0xC] -> NULL`<br>**节点 `0xD` 彻底丢失！** |

**本质根源**：单字 CAS 比较的是**位模式（虚拟地址 `0xA`）**，而非**对象的逻辑版本（Epoch / Generation）**。只要 `0xA` 的物理内存被重用并再次回到栈顶，即使栈内部结构已经天翻地覆（`0xA->next` 已从 `0xB` 变成了 `0xD`），CAS 依然会错误通过。

### 5.2 Tagged Pointer CAS vs Hazard Pointers vs Epoch-Based Reclamation（EBR）深度对比

除了 ABA 问题，C/C++ 无锁数据结构还面临 Slide 58 揭示的**释放后使用（Use-After-Free, UAF）**难题：线程 0 刚读出 `old.top = s->top`，在解引用 `old.top->next` 之前，线程 1 就弹出并 `delete` 了该节点，导致线程 0 触发段错误。

工业界针对 ABA 与安全内存回收（Safe Memory Reclamation, SMR）形成了三大主流技术路线，其核心取舍如下表所示：

| 对比维度 | Tagged Pointer / 双宽 CAS（`cmpxchg16b`） | 风险指针（Hazard Pointers, Michael 2004） | 基于纪元的回收（Epoch-Based Reclamation, EBR / RCU） |
| :--- | :--- | :--- | :--- |
| **核心机制** | 将 64 位指针与 64 位单调版本号打包为 128 位结构体，用 `cmpxchg16b` 原子更新；或在 48 位有效地址的指针高 16 位嵌入 Tag | 每个线程维护 $K$ 个全局可读的 `HP` 槽位；访问节点前先**发布指针 + 内存屏障 + 二次验证**；`retire` 时扫描全线程 `HP` 集合，未被引用才 `delete` | 维护全局纪元 `global_epoch` 与每线程局部纪元 `local_epoch`；已摘除节点放入当前纪元 limbo 袋；当所有活跃线程跨过纪元 $e$ 后，批量释放 $e-2$ 袋中的所有节点 |
| **能否解决 ABA** | **能**（除非版本号溢出回绕，64 位版本需数百年才可能回绕） | **能**（节点在被任何线程 `HP` 保护期间绝不会被 `delete` 重分配，故地址不会复用） | **能**（延迟至所有可能持有旧引用的线程退出临界读区后才释放重用） |
| **能否解决 Use-After-Free** | **不能！**（Slide 58：双宽 CAS 仅保护提交瞬间，无法阻止读 `old.top->next` 前节点被 `delete`） | **能**（节点受 `HP` 保护期间绝对存活） | **能**（读区内的任何可达节点在当前纪元内绝不被释放） |
| **读路径开销** | 极低（1 次双宽读，无写操作） | **较高**（每次加载节点需写 `HP` + 一次 `StoreLoad` 全内存屏障 `mfence`） | **极低**（进入/退出操作各 1 次原子写/读，遍历中间**零屏障、零写操作**） |
| **未回收内存上界** | N/A（需配合对象池或永不释放） | **严格有界** $O(T \cdot K)$，单个线程挂起最多钉住 $K$ 个节点 | **无界风险**：若任一活跃线程在读区内被 OS 无限期挂起，全局纪元停滞，待回收内存持续增长 |
| **是否保持严格 Lock-Free** | 是 | **是**（内存回收本身也是无锁且有界的） | 否（回收阶段受阻塞线程影响，实际工程常用于高频读场景如 Linux RCU、Rust `crossbeam-epoch`） |

<div class="callout" markdown="1">
<strong>为什么 Java / Go 写无锁栈不用 Hazard Pointers，但依然可能遇到 ABA？</strong><br>
1. 带垃圾回收（GC）的运行时自动保证了：只要任意线程的栈帧寄存器仍持有对 `old_top` 的引用，GC 绝不会回收并重用其内存地址，因此天然消除了 Use-After-Free 与堆分配器导致的 ABA。<br>
2. <strong>但警惕对象池（Object Pool / FreeList）！</strong>如果在 Java/Go 中为了减少 GC 压力而手工复用 `Node` 对象，同样的对象引用 `A` 仍会被 `pop -> recycle -> push` 再次压回栈顶，从而在 GC 语言中照样精准复现 ABA 数据损坏！此时必须借助 `AtomicStampedReference`（等价于 Tagged Pointer）破局。
</div>

---

## 6. 真实硬件性能基准解读与工程选型决策

回到 Slide 62 引用的 Hunt (2011) 实测基准数据（以 `pthread_mutex` 全局互斥锁的运行时间为基准 `1.0`，纵轴越低性能越好）：

![Slide 62：Hunt (2011) 在 Queue、Dequeue 与 Linked List 上对比无锁（lf）、细粒度锁（fg）与 pthread_mutex 的归一化运行时间曲线](/assets/images/finegrainedsync_s62.png)

从三张曲线图中可以提炼出三条极具反直觉价值的系统性能规律：

1. **链表（Linked List）：细粒度手递手锁（`fg`）为何在 32–128 线程下彻底崩塌？**
   - 在 1–2 线程时，`fg` 比全局锁慢约 $2.7\times$，因为遍历链表每个节点都要执行昂贵的加锁/解锁原子指令；
   - 在 16 线程时，虽然不同区段的并行性短暂将 `fg` 拉低至 $0.6\times$；
   - 但超过 16 线程后，`fg` 曲线垂直反弹至 $3.0\times - 3.5\times$！原因是**所有线程每次操作都必须从链表头节点出发**，手递手锁把头部的只读遍历变成了高频写操作，导致链表前几个节点的缓存行在 64–128 个核之间爆发剧烈的 `BusRdX` 写失效争用，吞吐量反不如操作系统休眠调度的全局锁；
   - 反观无锁链表（`lf`），遍历阶段**纯只读（缓存行保持在 S 状态共享，零写流量）**，仅在目标插入/删除点执行一次 CAS，因此在 8–128 线程下稳定压低至 $0.1\times - 0.2\times$，获得超过 $10\times$ 的加速比。

2. **队列与双端队列（Queue / Dequeue）：无锁为何在低并发下反而更慢？**
   - 队列的所有竞争高度集中在 `head` 和 `tail` 这两个热点指针上（不存在链表中“不同区段并行遍历”的空间局部性红利）。
   - 在 1–16 线程下，无锁队列的每次操作都伴随多次 CAS、内存屏障及失败重试，耗时高达 `pthread_mutex` 的 $1.1\times - 2.3\times$；直到 32–128 线程、内核态互斥锁的上下文切换与锁护航开销爆发时，无锁队列才凭借非阻塞优势反超至 $0.4\times - 0.7\times$。

3. **系统工程选型矩阵（Slide 63 核心结论）**：
   - **独占计算密集型场景（科学计算、AI 训练/推理算子、渲染器）**：线程数通常等于物理核数（无超卖），优先采用**粗粒度锁、分段锁（Lock Striping）、线程局部累加（Thread-Local Reduction）或 SPSC 无锁环形队列**；手写复杂 MPMC 无锁结构往往得不偿失。
   - **高超卖多租户系统（数据库索引、操作系统内核、高并发网络运行时）**：线程数远超核数，临界区内极易发生缺页中断、时钟抢占、优先级反转与锁护航；此时 **Lazy 同步、Harris 无锁链表、Michael-Scott 队列、RCU/EBR** 才是保证尾延迟（P99 Latency）与系统韧性的基石。

---

## 7. 并发正确性证明与硬核自测题（Worked Exercises）

{% details 证明与设计题 1：手递手锁破坏严格全序时的死锁构造，以及二叉搜索树（Slide 47）细粒度删除难点 %}
**题目**：
1. 假设我们把有序单链表改成**双向链表**，线程 A 沿 `next` 从头到尾手递手遍历，线程 B 沿 `prev` 从尾到头手递手遍历。请构造一个仅需 2 个节点就能必然触发死锁的交错序列。
2. 针对 Slide 47 的二叉搜索树（BST）细粒度锁练习，为什么用类似于链表的自顶向下手递手锁实现 `insert()` 相对简单，但实现 `delete()` 时如果删除“同时拥有左右子树的节点”会遭遇棘手的锁序挑战？应当如何维持无死锁？

**完整推导与解答**：
1. **双向手递手死锁反例**：
   设链表仅含两个相邻节点 `N1 <-> N2`。
   - $t_1$：线程 A 从左向右推进，获得 `lock(N1)`；
   - $t_2$：线程 B 从右向左推进，获得 `lock(N2)`；
   - $t_3$：线程 A 尝试沿 `N1->next` 获取 `lock(N2)` —— **阻塞等待 B**；
   - $t_4$：线程 B 尝试沿 `N2->prev` 获取 `lock(N1)` —— **阻塞等待 A**。
   此时等待图形成环 $A \to B \to A$，因为线程 A 按 $L(N_1) \prec L(N_2)$ 加锁，而线程 B 按相反顺序 $L(N_2) \prec L(N_1)$ 加锁，破坏了全局严格全序。修复方法包括：强制所有方向均按统一全序加锁（如始终按节点内存地址升序或键升序加锁），或在反方向采用 `trylock` 失败回退（注意引入退避防活锁）。

2. **BST 细粒度 `delete()` 的锁序分析**：
   - 在 BST 中，`insert()` 只需自顶向下从 `root` 向叶节点进行手递手锁（按树深度严格递增，父节点 $\prec$ 子节点），找到空槽即可安全挂接新节点，绝无死锁。
   - 在 `delete(target)` 中，若 `target` 同时拥有左、右子树，标准做法是在其右子树中寻找最小节点（中序后继 `succ`，即沿 `target->right` 一直向左走到底），用 `succ->value` 覆盖 `target->value`，再物理删除 `succ`。
   - **关键点**：整个寻找 `succ` 的过程**依然是严格自顶向下的**！只需保持 `lock(target)` 不释放（防止其他线程修改或删除 `target`），同时从 `target->right` 开始继续手递手向下锁定 `(succ_prev, succ)`。由于树是无环有向图（DAG），锁序严格满足：
     $$L(\text{target}) \prec L(\text{target->right}) \prec \dots \prec L(\text{succ\_prev}) \prec L(\text{succ})$$
     所有线程始终严格沿“祖先 $\prec$ 后代”的方向加锁，因此依然**严格无死锁**！唯一需要注意的边界是：若 `target` 需要支持节点旋转（如 AVL/红黑树），旋转会颠倒父子拓扑关系，此时普通手递手锁不再安全，需结合全局版本号验证或自底向上重构协议。
{% enddetails %}

{% details 证明与除错题 2：构造 Slide 59 简化版 Hazard Pointer 代码的精确 Use-After-Free 反例并修复 %}
**题目**：
仔细审视 Slide 59 给出的课堂演示版 Hazard Pointer `pop()` 代码片段：
```cpp
Stack old;
old.pop_count = s->pop_count;
old.top = hazard = s->top;       // Line A
if (old.top == NULL) return NULL;
Stack new_stack;
new_stack.top = old.top->next;   // Line B
```
请问：即使在严格顺序一致性（SC）硬件上，仅凭 `hazard = s->top` 这一行赋值而**不做二次验证（Re-validation）**，是否能完全防止 `Line B` 发生 Use-After-Free？请构造精确的双线程交错反例，并给出工业级修复代码（含弱序硬件所需的内存屏障）。

**完整推导与解答**：
**结论：不能！Slide 59 的简化代码存在经典的“读取-发布窗口竞态（Read-Publish Race Window）”！**

1. **精确 Use-After-Free 反例构造**：
   将 `old.top = hazard = s->top;` 拆解为两条不可分割的底层机器操作：
   - `(A1)`：`tmp = s->top;`（加载共享栈顶到线程私有寄存器）
   - `(A2)`：`hazard = tmp;`（将地址发布到全局可见的风险指针槽位）

   假设初始栈顶为节点 `X`（且线程 1 的 `retireListSize` 恰好已达 `THRESHOLD`）：
   - $t_1$：**线程 0** 执行 `(A1)`，从 `s->top` 读入 `tmp = X`，随后在执行 `(A2)` 之前被抢占（此时线程 0 的全局 `hazard` 仍为 `NULL`！）；
   - $t_2$：**线程 1** 执行完整的 `pop()`，CAS 成功将 `s->top` 从 `X` 改为 `Y`，并调用 `retire(X)`；
   - $t_3$：**线程 1** 在 `retire()` 中扫描所有线程的 `hazard` 指针——此时线程 0 的 `hazard` 为 `NULL`，线程 1 误判无人引用 `X`，于是**立即执行 `delete X`**（将内存归还操作系统）！
   - $t_4$：**线程 0** 恢复执行 `(A2)`，迟到地将已释放的地址写入 `hazard = X`，紧接着执行 `Line B` 解引用 `old.top->next`（即 `X->next`）——**触发致命的 Use-After-Free / 段错误！**

2. **工业级修复协议（发布 + 全内存屏障 + 二次验证）**：
   必须保证在 `hazard` 对所有其他核全局可见之后，重新核验 `s->top` 仍未改变：
   ```cpp
   Node* top_ptr;
   do {
     top_ptr = s->top.load(std::memory_order_acquire);
     if (top_ptr == nullptr) {
       hazard.store(nullptr, std::memory_order_relaxed);
       return EMPTY;
     }
     // 1. 发布风险指针
     hazard.store(top_ptr, std::memory_order_seq_cst);
     // 2. seq_cst 保证先写 hazard、再重读 s->top (防止 StoreLoad 重排)
     // 3. 二次验证：若此时 s->top 仍等于 top_ptr，则说明在 hazard 生效之后
     //    该节点尚未被弹出，从而绝不可能在此前已被 retire 并 delete！
   } while (s->top.load(std::memory_order_seq_cst) != top_ptr);
   ```
   **正确性证明（Happens-Before 视角）**：
   - 若线程 0 的二次验证看到 `s->top == top_ptr`，说明线程 1 弹出 `top_ptr` 的 CAS 操作必然发生在线程 0 的 `hazard.store(top_ptr, seq_cst)` 之后；
   - 因此当线程 1 后续在 `retire()` 中（同样带有 `seq_cst` 栅栏）扫描所有线程的 `hazard` 槽位时，必然能观测到线程 0 发布的 `top_ptr`，从而跳过 `delete`；
   - 反之，若线程 1 在 `hazard` 发布前就已弹出 `top_ptr`，则线程 0 的二次验证必然读到不同的栈顶并重新循环，绝不会解引用已失效的 `top_ptr`。同时，`pop()` 返回前必须清除 `hazard.store(nullptr, std::memory_order_release)`，避免已弹出节点被永久钉住。
{% enddetails %}

{% details 证明与优化题 3：SPSC 有界无锁队列（Slide 51）的弱内存序失效证明与缓存行伪共享消除 %}
**题目**：
观察 Slide 51 的单生产者单消费者（SPSC）有界无锁队列代码：
```cpp
bool push(Queue* q, int value) {
  if (q->tail == MOD_N(q->head - 1)) return false;
  q->data[q->tail] = value;           // W1: 写入数据槽
  q->tail = MOD_N(q->tail + 1);       // W2: 发布新 tail
  return true;
}
bool pop(Queue* q, int* value) {
  if (q->head != q->tail) {           // R1: 读取 tail
    *value = q->data[q->head];        // R2: 读取数据槽
    q->head = MOD_N(q->head + 1);     // W3: 发布新 head
    return true;
  }
  return false;
}
```
1. 在 ARM / RISC-V 等弱内存序架构（或开启编译器优化 `-O2`）下，如果不使用 `std::atomic` 与内存序，请构造导致消费者读到**未初始化脏数据**的精确乱序执行序列。
2. 证明保障正确性所需的**最小** C++11 内存序配对（无需昂贵的 `memory_order_seq_cst`）。
3. 从 L1 Cache 一致性角度指出 `struct Queue` 原始布局的隐藏性能杀手，并给出修复方案。

**完整推导与解答**：
1. **弱内存序脏读失效构造**：
   - 在生产者核（Core 0）上，写操作 `W1`（写 `data[tail]`）与 `W2`（写 `tail`）访问两个不同地址，无数据依赖。弱序处理器（或编译器）可能将 `W2` 重排到 `W1` 之前刷入全局内存（Store-Store 重排）；
   - 消费者核（Core 1）执行 `R1` 观测到更新后的 `tail`，判定队列非空，随即执行 `R2` 读取 `data[head]`，此时 `W1` 尚未对 Core 1 可见，消费者直接读到旧值或未初始化垃圾数据！
   - 同理，在消费者端若 `W3`（更新 `head`）被重排到 `R2`（读取 `data[head]`）之前（Load-Store 重排），生产者可能误以为槽位已空而提前覆盖消费者尚未读完的 `data[head]`！

2. **最小正确内存序证明（Acquire-Release 配对）**：
   - 生产者发布 `tail` 使用 **`store(next_tail, std::memory_order_release)`**，消费者读取 `tail` 使用 **`load(std::memory_order_acquire)`**：
     - 当消费者 `R1(acquire)` 读到生产者 `W2(release)` 写入的新 `tail` 时，建立 **Synchronizes-With** 关系，进而推出 $\text{W1} \xrightarrow{\text{sequenced-before}} \text{W2} \xrightarrow{\text{synchronizes-with}} \text{R1} \xrightarrow{\text{sequenced-before}} \text{R2}$，严格保证 `W1` 发生在 `R2` 之前（Happens-Before），彻底杜绝脏读。
   - 对称地，消费者更新 `head` 使用 **`store(next_head, std::memory_order_release)`**，生产者读取 `head` 使用 **`load(std::memory_order_acquire)`**，确保 `R2` 严格发生在生产者下一轮覆写同一槽位之前。
   - 线程读取**自己独占写入的索引**（如生产者读 `tail`、消费者读 `head`）仅需 **`std::memory_order_relaxed`**，完全零栅栏开销！

3. **隐藏性能杀手：伪共享（False Sharing）与缓存行填充**：
   - 在 Slide 51 的原始结构体中，`int head` 与 `int tail` 仅相距 4 字节，必然落在**同一条 64 字节缓存行**内！
   - 结果：生产者每次 `push` 写 `tail` 都会通过 `BusRdX` 使消费者的 `head` 缓存行失效；消费者每次 `pop` 写 `head` 又会反过来使生产者的 `tail` 缓存行失效，导致高吞吐 SPSC 队列退化为持续的跨核缓存行乒乓。
   - **工业级修复布局**（对齐填充至独立 64 字节缓存行，并可进一步在线程本地缓存对方索引的副本以减少跨核读）：
     ```cpp
     struct alignas(64) SPSCQueue {
       alignas(64) std::atomic<size_t> head{0}; // 消费者独占写，独立缓存行
       alignas(64) std::atomic<size_t> tail{0}; // 生产者独占写，独立缓存行
       alignas(64) int data[N];                 // 数据区与控制索引隔离
     };
     ```
{% enddetails %}
