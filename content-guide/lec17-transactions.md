在模块 III 前三讲中，我们沿着硬件到软件的抽象阶梯逐级攀升：[Lecture 14（缓存一致性）](../lec14-coherence/) 用 MESI/目录协议维护**单个地址**的全局一致视图；[Lecture 15（内存一致性模型）](../lec15-consistency/) 用内存屏障驯服跨地址访存重排；[Lecture 16（细粒度同步与无锁结构）](../lec16-finegrained/) 用 CAS、手递手锁与无锁算法榨取高并发吞吐，却也让程序员深陷死锁、ABA 与极高心智负担的泥潭。进入 **Stanford CS149 Lecture 17: Transactional Memory**，我们将同步抽象再抬升一个维度——告别命令式的显式加锁，转向**声明式原子事务**（`atomic { ... }`）。本精学导读从第一性原理出发，打通“锁的结构性困境 → ACI 语义与组合性形式化证明 → 2×2 版本与冲突检测设计矩阵 → HTM 复用 MESI 硬件原理与 STM（TL2 / Opacity）内核剖析”的完整知识链。

---

## 一、核心脉络与直觉建立：跨越锁的困境，迈向声明式原子内存

### 1.1 同步抽象的跃迁：从单地址一致性到多地址集合事务

回顾 CS149 模块 III 的全栈脉络，事务内存（Transactional Memory, TM）并非凭空发明的“语法糖”，而是缓存一致性思想在**多地址复合操作**上的自然推广（Slides 2, 9）：

```text
[Lec 14] 缓存一致性 (MESI/Directory)  ──► 维护「单个内存地址」的 SWMR 与写串行化
[Lec 15] 内存一致性模型 (SC/TSO)       ──► 约束「跨地址」访存可见性顺序，依赖显式 Fence
[Lec 16] 原子指令与细粒度锁            ──► 用 CAS / LL-SC 构造锁与无锁结构，极易死锁或撕裂
──────────────────────────────────────────────────────────────────────────────────────────
[Lec 17] 事务内存 (TM) 语义与设计空间  ──► 将单地址原子性推广为「多地址读写集合」的 ACI 事务
[Lec 18] HTM 硬件落地与全课收官        ──► 复用 L1 缓存与 MESI 探测实现硬件事务及容量边界处理
```

在一致的多核缓存系统中，硬件已经保证了针对单个地址 `X` 的读写具备原子可见性；但在真实并发程序里，业务逻辑往往要求**一整组分散的内存读写**（例如 `Reads: {X, Y, Z}` 与 `Writes: {A, X}`）作为一个不可分割的整体生效——要么全部被其他核心同时观测到，要么全部不生效（Slide 9）。

实现这种多地址原子性存在两种截然不同的编程范式（Slides 6–7）：

| 抽象维度 | 命令式同步（Imperative，如显式锁） | 声明式同步（Declarative，如 `atomic { }`） |
| :--- | :--- | :--- |
| **核心分工** | 程序员既要声明目标，又要手写**如何实现**（申请哪把锁、按什么顺序加锁、何时释放） | 程序员仅声明**做什么**（此代码块需原子执行），运行时或硬件决定**如何同步** |
| **并发哲学** | 默认**悲观互斥**（Pessimistic）：假设冲突必然发生，先加锁阻塞，再执行临界区 | 默认**乐观并发**（Optimistic）：先放行并发执行，仅在发生真实 R-W 或 W-W 冲突时串行化 |
| **工程类比** | 手动创建 $N$ 个工作线程并亲自从共享队列取任务分配 | 声明“这 1000 个任务相互独立，由调度系统并行执行” |
| **底层实现自由度** | 锁协议与业务代码强耦合，4 核最优锁方案迁到 64 核常性能崩塌 | 同一段 `atomic` 代码可由全局锁、STM 或硬件 HTM 透明支撑，具备**性能可移植性** |

以银行存款为例，对比命令式锁与声明式事务的代码差异（Slides 5–6）：

```c
// 命令式：程序员显式管理锁粒度与加解锁生命周期
void deposit_lock(Acct account, int amount) {
    lock(account.lock);
    int tmp = bank.get(account);
    tmp += amount;
    bank.put(account, tmp);
    unlock(account.lock);
}

// 声明式：仅声明该读-改-写序列需要原子性，零显式锁管理
void deposit_tm(Acct account, int amount) {
    atomic {
        int tmp = bank.get(account);
        tmp += amount;
        bank.put(account, tmp);
    }
}
```

---

### 1.2 为什么锁把程序员逼入两难（Between a Lock and a Hard Place）

传统锁机制强迫工程师在**并发性能**与**程序正确性**之间做残酷的二选一（Slide 4）：
- **粗粒度锁**（Coarse-Grained Locking，如 Java 1.4 的 `synchronized (myHashMap)` 整表一把大锁，Slide 12）：编程简单、极易保证正确，但把所有读操作和互不相关的桶更新全部串行化，多核扩展性近乎为零；
- **细粒度锁**（Fine-Grained Locking，如每桶一锁或树上的手递手锁 Hand-over-Hand Locking，Slides 13, 17–22）：并发度高，但不仅极易引发竞态与死锁，而且即便在**零竞争的单线程场景**下，也会因为频繁获取与释放锁背负沉重的指令与缓存一致性开销。

观察 CS149 讲义中极具冲击力的两组性能实测曲线（Slides 14 & 27）：

![Slide 14 精读：粗粒度锁与细粒度锁在 Hash-Table 与 Balanced Tree 上的多核执行时间曲线（1 至 16 核）。Hash-Table 上细粒度锁随核数线性下降，但在 Balanced Tree 上，细粒度锁因沿树逐节点加解锁，1 核基准时间暴涨至粗粒度锁的 4 倍（4.0 vs 1.0），直到超过 4 核后才勉强反超粗粒度锁。](/assets/images/transactions_s14.png)

![Slide 27 精读：粗粒度锁、细粒度锁与硬件事务内存 Stanford TCC 在 HashMap 与 Balanced Tree 上的实测对比。TCC 用接近粗粒度锁的编程复杂度，在 HashMap 上追平甚至微超细粒度锁；在 Balanced Tree 上 1 核即优于粗粒度锁（约 0.87 vs 1.0），16 核降至约 0.15，较细粒度锁提速近 4 倍。](/assets/images/transactions_s27.png)

<div class="intuition-box" markdown="1">
<div class="box-label">核心直觉 · 读懂 Slide 14 与 Slide 27 中 Balanced Tree 的 4 倍鸿沟</div>

为什么细粒度锁在 Hash-Table 上表现出色（1 核基线均为 `1.0`），到了 Balanced Tree 上却在单核暴跌至 `4.0`（慢 4 倍），连 16 核也远落后于硬件事务内存 TCC（`~0.58` vs `~0.15`）？背后叠加了**两层硬件物理代价**：

1. **只读遍历路径上的原子写风暴**：Hash-Table 查一次桶只需获取 1 把桶锁；但深度为 $h$ 的平衡树采用手递手交替锁（Hand-over-Hand Locking），每下降一层都要对节点锁执行原子 RMW 指令（如 `LOCK CMPXCHG`）加锁，再释放父节点锁。单次查找/修改高达 $\approx 2h$ 次锁操作！更致命的是，在 MESI 协议下，哪怕两个线程只是**只读经过**根节点 `1` 与中间节点 `2`，获取排他锁本身就是一次**内存写操作**，会强行把热点根节点的缓存行从 `S` 态升级为 `M` 态，在多核间引发灾难性的 `BusRdX` 乒乓串行化。
2. **遍历路径上的虚假阻塞**（Slides 16–26）：考察一棵含节点 `1 → 2 → {3, 4}` 的树，线程 A 要修改叶节点 `3`，线程 B 要修改叶节点 `4`。手递手锁中，线程 A 锁住 `1`、`2` 向下推进的过程会直接阻塞同样路过 `1`、`2` 的线程 B；而换成事务内存后：
   - **Transaction A**：$\text{Read-Set} = \{1, 2, 3\}$，$\text{Write-Set} = \{3\}$；
   - **Transaction B**：$\text{Read-Set} = \{1, 2, 4\}$，$\text{Write-Set} = \{4\}$。
   
   检验冲突条件：$W_A \cap (R_B \cup W_B) = \emptyset$ 且 $W_B \cap (R_A \cup W_A) = \emptyset$。共享路径 `1, 2` 仅发生**只读共享**（在缓存中和平共存于 `S` 态），零总线升级、零路径阻塞！只有当两事务同时修改节点 `3`（Slide 26：$W_A \cap W_B = \{3\}$）时，系统才会介入将它们串行化。

</div>

**工程代码微调细节（Slide 28：双向链表 `PushLeft`）**：用 `atomic` 改造数据结构时，绝不是无脑把整个函数包起来。对比 Slide 28 给出的标准写法：

```c
void PushLeft(DQueue *q, int val) {
    QNode *qn = malloc(sizeof(QNode));   // 放在 atomic 外部！
    qn->val = val;                       // 私有初始化放在 atomic 外部！
    atomic {
        QNode *leftSentinel = q->left;
        QNode *oldLeftNode  = leftSentinel->right;
        qn->left            = leftSentinel;
        qn->right           = oldLeftNode;
        leftSentinel->right = qn;
        oldLeftNode->left   = qn;
    }
}
```

把 `malloc()` 与局部字段初始化剥离到 `atomic` 块之外，蕴含着两条黄金工程准则：① 缩小事务的读写集覆盖范围与持续时间窗口，显著降低冲突概率；② 避免将内存分配器内部隐藏的全局锁或 `brk/mmap` 系统调用卷入事务（系统调用与外部副作用无法在事务中止时回滚）。

---

### 1.3 事务内存的 ACI 语义、四大承诺与不可逾越的语义红线

#### 严格语义定义：ACI 与可串行化（Slide 8）

借鉴数据库事务（ACID），内存事务面向易失性主存，舍弃了磁盘持久性（Durability），严格保证 **ACI + Serializability**：
1. **原子性**（Atomicity，全有或全无）：事务提交（Commit）时，其全部内存写操作仿佛在同一瞬间生效；事务中止（Abort）时，所有写操作仿佛从未发生。
2. **隔离性**（Isolation）：事务提交之前，任何其他处理器都绝对无法观测到该事务的中间写入。
3. **可串行化**（Serializability）：全系统所有已提交事务的最终效果，等价于它们按某一个**全局单一串行顺序**逐个执行的结果（但语义本身不承诺具体哪一个事务排在前面）。

关于 Slide 9 末尾抛出的思考题——**“事务内存的内存一致性模型是什么？”**：在事务边界粒度上，可串行化为程序员呈现了类似**粗粒度顺序一致性**（Transaction-Level SC）的直觉模型，程序员无需再为事务内部跨地址重排插入繁琐的 Memory Fence；但一旦出现“同一地址同时被事务代码与非事务代码访问”的混合场景，则衍生出**强原子性**（Strong Atomicity，非事务读写也受事务隔离保护，HTM 天然容易满足）与**弱原子性**（Weak Atomicity，仅事务之间相互隔离，多数 STM 的折中方案）的语义分水岭。

#### 超越性能的另外两大杀手级优势：失败原子性与可组合性

除了“粗粒度锁的易用性 + 接近细粒度锁的性能”（Slide 34），事务内存从根本上解决了锁机制难以逾越的两大软件工程顽疾：

1. **失败原子性**（Failure Atomicity，Slides 29–30）：
   用 `synchronized(bank)` 实现 `transfer(A, B, amount)` 时，一旦 `withdraw(A, amount)` 成功而 `deposit(B, amount)` 抛出异常，程序员必须针对每一种异常手写 `catch` 回滚逻辑；漏掉任何异常都会导致资金凭空蒸发、状态损坏甚至锁泄漏。在事务内存中，任何未被显式捕获的异常直接触发**事务中止与自动回滚**，不暴露半成品状态，也绝不会因线程异常留下“孤儿锁”。

2. **软件可组合性**（Composability，Slides 31–33）——**形式化死锁图论证明**：
   假设 `withdraw` 与 `deposit` 各自线程安全，现将二者组合成基于细粒度锁的转账函数：
   ```java
   void transfer(Account A, Account B, int amount) {
       synchronized(A) {           // 占锁 L_A
           synchronized(B) {       // 争锁 L_B
               withdraw(A, amount);
               deposit(B, amount);
           }
       }
   }
   ```
   当 `Thread 0` 调用 `transfer(A, B, 100)` 且 `Thread 1` 并发调用 `transfer(B, A, 200)` 时，考察资源**等待图**（Wait-For Graph）$G = (V, E)$：`Thread 0` 持有 $L_A$ 并阻塞等待 `Thread 1` 持有的 $L_B$（有向边 $T_0 \to T_1$），`Thread 1` 持有 $L_B$ 并阻塞等待 `Thread 0` 持有的 $L_A$（有向边 $T_1 \to T_0$）。系统同时满足 **Coffman 死锁四条件**（互斥、占有并等待、不可抢占、循环等待），必然死锁！
   
   要打破循环等待，锁方案必须引入跨模块的**全局严格加锁顺序** $\prec$（例如强制按账户 ID 升序加锁）。这意味着调用方必须刺穿封装、知晓所有底层库内部私有锁的获取顺序——**锁的正确性是破坏模块化的全局性质**。
   
   改用事务内存后，外层 `atomic` 通过**闭合嵌套扁平化**（Closed Nesting / Subsumption，Slide 33）直接吸收内层子事务的读写集：
   $$R_{\text{transfer}} = R_{\text{withdraw}(A)} \cup R_{\text{deposit}(B)}, \qquad W_{\text{transfer}} = W_{\text{withdraw}(A)} \cup W_{\text{deposit}(B)}$$
   事务运行时直接击碎了 Coffman 条件中的**不可抢占**与**占有并等待**：当 `transfer(A, B)` 与 `transfer(B, A)` 发生冲突（$W_0 \cap W_1 = \{A, B\} \neq \emptyset$）时，系统可无损中止并回滚一方，让另一方提交后再重放；而当 `transfer(A, B)` 与 `transfer(C, D)` 并发执行时，读写集完全不相交，实现零阻塞并行！

#### 语义红线：`atomic { }` 绝对不等价于 `lock()` + `unlock()`（Slides 35–37）

这是 CS149 考试与面试的最高频失分点，必须清晰界定三道语义红线：

1. **红线一：事务内禁止跨线程双向握手通信**（Slide 36）：
   ```c
   // 用不同锁 lock1 / lock2 可以正常通过；但一旦换成 atomic { } 必然永久死锁！
   // Thread 1                         // Thread 2
   atomic {                            atomic {
       flagA = true;                       flagB = true;
       while (flagB == 0);                 while (flagA == 0);
   }                                   }
   ```
   **根因**：锁只是阻塞式互斥原语，持有 `lock1` 的线程写 `flagA = true` 会立刻对持有 `lock2` 的线程可见；而 `atomic` 的**隔离性**严格禁止在提交前对外暴露 `flagA = true`，导致两线程互等对方提交，陷入无解死锁。因此，锁能用于条件同步、信号通知等超出原子性的用途，**不能机械地将所有锁替换为 `atomic`**。
2. **红线二：`atomic` 不能消灭“拆块”引发的高层逻辑原子性违背**（Slide 37）：
   ```c
   // Thread 1                                 // Thread 2
   atomic { ptr = A; }                         atomic { ptr = NULL; }
   // <--- Thread 2 在此处插入执行！
   atomic { B = ptr->field; } // 空指针崩溃 SIGSEGV！
   ```
   程序员错误地将一个逻辑上不可分割的序列拆成了两个独立 `atomic` 块。事务内存只保护单个块内部的原子性，无法猜测程序员遗漏的跨块不变量。
3. **红线三：不可逆外部副作用限制**：网络发包、磁盘写入、`printf` 等 I/O 操作无法在 Abort 时撤回，因此常规事务块内不允许执行不可回滚的外部 I/O（除非退化为全系统串行的不可逆模式 Irrevocable Mode）。

---

## 二、关键机制、数学推导与代码剖析

### 2.1 事务内存 2×2 设计空间矩阵：版本管理 × 冲突检测

实现一个兼顾 ACI 正确性与高并发的 TM 系统，所有底层架构决策都围绕两个正交核心问题展开（Slide 40）：
1. **数据版本管理策略**（Data Versioning）：并发事务执行期间，如何同时保存“已提交旧版本”与“未提交新版本”？
2. **冲突检测策略**（Conflict Detection）：何时以及如何发现两个并发事务之间发生了 R-W 或 W-W 冲突？

#### 轴 1：数据版本管理（Eager Undo-Log vs. Lazy Write-Buffer，Slides 41–44）

![Slide 42 精读：Eager Versioning（Undo-Log）四阶段状态演进。执行 Write x←15 时，直接原地覆写主存为 X:15，同时把旧值 X:10 记入私有 Undo Log；Commit 时仅需丢弃日志（O(1) 极速提交）；Abort 时必须逆序回放 Undo Log 将主存恢复为 X:10（O(|W|) 慢速回滚）。](/assets/images/transactions_s42.png)

- **急切版本管理**（Eager Versioning / Undo-Log，Slides 42, 44）：哲学是“先直接写入主存，赌事务不会中止”。优点是 Commit 极快（$O(1)$，数据已在位，直接丢弃日志）且事务内读自身写入无需查额外缓冲；缺点是每次 Store 都要额外写 Undo Log、Abort 需要 $O(|W|)$ 回放日志，且一旦线程在事务中途崩溃，主存会残留脏数据，存在严重的容错隐患。
- **延迟版本管理**（Lazy Versioning / Write-Buffer，Slides 43–44）：哲学是“不到提交绝不碰主存”。所有写入暂存于线程私有 **Write Buffer**，主存保持旧值 `X: 10`。优点是 Abort 仅需 $O(1)$ 清空私有缓冲、主存永不被未提交数据污染、天然容错；缺点是 Commit 必须以 $O(|W|)$ 将缓冲原子刷回主存，且事务内每次 Load 都必须先检索私有 Write Buffer 以维持**读己之所写**（Read-Your-Own-Writes）语义。

#### 轴 2：冲突检测时机（Pessimistic/Eager vs. Optimistic/Lazy，Slides 45–50）

系统为每个活跃事务追踪**读集**（Read-Set，$R$）与**写集**（Write-Set，$W$）。两事务 $T_i, T_j$ 存在真冲突的充要条件为：
$$\text{Conflict}(T_i, T_j) \iff (R_i \cap W_j \neq \emptyset) \;\lor\; (W_i \cap R_j \neq \emptyset) \;\lor\; (W_i \cap W_j \neq \emptyset)$$
纯读-读重叠（$R_i \cap R_j \neq \emptyset$ 且无写入交集）**绝不构成冲突**。

![Slide 47 精读：Pessimistic（Eager）冲突检测在“写者优先”激进争用管理器下的四类执行时序。Case 1 访问不相交地址全部成功；Case 2 提前发现 R-W 冲突并将 T1 转为 Stall 避免中止浪费；Case 3 写者 T1 激进杀掉读者 T0 引发中止；Case 4 暴露出悲观检测最致命的软肋——双方交替写 A 引发无尽互杀活锁（Livelock）。](/assets/images/transactions_s47.png)

对比 Slide 47（悲观检测）与 Slide 49（乐观检测）在相同四组访存序列下的命运分化，可以一眼看穿两种策略的深层权衡：

| 测试场景 | 访问模式 | 悲观/急切检测（Eager，Slide 47 写者优先） | 乐观/延迟检测（Lazy，Slide 49 提交者优先） | 核心工程洞察 |
| :--- | :--- | :--- | :--- | :--- |
| **Case 1** | $T_0$: `rd A`, `wr C`<br>$T_1$: `wr B` | **双双成功**（但每次读写均在关键路径上查表通信） | **双双成功**（批量提交校验，关键路径零通信） | 无冲突时，乐观检测通信粒度更粗、开销更低 |
| **Case 2** | $T_0$: `wr A` → `commit`<br>$T_1$: `rd A` → `commit` | **早期检测并 Stall**：$T_1$ 在 `rd A` 时暂停，等 $T_0$ 提交后继续，**0 次中止** | **晚期中止**：$T_1$ 跑完才在 Commit 发现读集过期被迫重启 | 悲观检测擅长把部分冲突转化为 Stall，减少无效计算 |
| **Case 3** | $T_0$: `rd A` → (先) `commit`<br>$T_1$: `wr A` → (后) `commit` | **过度反应引发中止**：$T_1$ 写 `A` 瞬间杀掉 $T_0$；重启后 $T_0$ 再 Stall | **双双零中止成功！** $T_0$ 先提交合法快照，$T_1$ 后提交覆盖 `A`（等价 $T_0 \prec T_1$） | 悲观检测过早扼杀了原本合法的串行化交错 |
| **Case 4** | $T_0$: `wr A`<br>$T_1$: `wr A` | **活锁（No Progress）**：双方轮流执行 `wr A` 互杀，永不前进 | **严格前向进展**：先到 `commit` 者必胜出提交，另一方重跑后亦成功 | 乐观检测天然无活锁，但长事务易被高频短事务饿死（Fairness） |

#### 完整 2×2 设计空间矩阵与“不可行象限”的架构证明

将版本管理与冲突检测正交组合，构成事务内存的全景设计空间：

| 设计象限（版本管理 × 冲突检测） | 代表系统 | Commit 开销 | Abort 开销 | 活锁风险 | 架构可行性与工程评价 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Eager Versioning + Eager Detection**<br>（原地写 + Undo Log + 访存即检） | LogTM（HTM）、McRT-STM | **极快 $O(1)$**<br>丢弃日志、释放写权 | **慢 $O(\lvert W\rvert)$**<br>逆序回放 Undo Log | **高**<br>需争用管理器破除互杀 | **可行且经典**。靠写前 Eager 独占拦截阻止他核读脏；适合冲突率极低的负载，但 Store 路径沉重且不耐中途崩溃。 |
| **2. Lazy Versioning + Lazy Detection**<br>（Write Buffer + 提交期批量校验） | Stanford TCC（HTM）、TL2（STM） | **较慢 $O(\lvert R\rvert + \lvert W\rvert)$**<br>读集校验 + 刷写缓冲 | **极快 $O(1)$**<br>清空私有写缓冲即可 | **无活锁**<br>保证全局前向进展 | **高吞吐主流方案**。支持批量一致性通信，Abort 零负担；需查写缓冲（Read-Your-Own-Writes），且长事务存在饥饿风险。 |
| **3. Lazy Versioning + Eager Detection**<br>（Write Buffer + 访存即检） | Bartok-STM（部分模式）、投机 L1 缓存 HTM（如 Intel TSX） | **中等 $O(\lvert W\rvert)$**<br>刷回缓冲或 L1 投机位转正 | **极快 $O(1)$**<br>直接丢弃缓冲或作废投机行 | **中**<br>依赖争用策略与退避 | **黄金折中象限**。兼得 Eager 的早期止损（避免长事务白干）与 Lazy 的 $O(1)$ 零回滚成本及故障安全；代价是关键路径需逐次检测。 |
| **4. Eager Versioning + Lazy Detection**<br>（原地写 + 推迟至提交才检测） | **无实用系统（结构性不可行）** | — | — | — | **根本违背隔离性！** 见下方证明：允许未提交脏数据直接泄漏给并发事务，触发级联中止与非法状态崩溃。 |

**为何第 4 象限（Eager Versioning + Lazy Detection）在结构上被淘汰？**
假设事务 $T_A$ 采用 Eager Versioning，不经过任何写前独占拦截就直接原地改写主存 `X: 10 → 15`；而并发事务 $T_B$ 采用 Lazy Detection，在提交前不做冲突检查直接从主存读 `X`。此时 $T_B$ 会立刻读到 $T_A$ **尚未提交的脏值 `15`**——直接撕毁 **Isolation**！随后若 $T_A$ 中止回滚将 `X` 恢复为 `10`，$T_B$ 已经基于非法值 `15` 执行了计算甚至衍生写入，迫使系统追踪级联中止（Cascading Aborts）。因此得到一条硬约束：**只要采用 Eager Versioning，至少对写操作必须配套 Eager 独占保护；只有采用 Lazy Versioning 将脏写关进私有隔离区，才能安全启用 Lazy Detection**。

<div class="formula-card" markdown="1">
<div class="box-label">定量建模 · Eager vs. Lazy 版本管理的期望开销与盈亏平衡点</div>

设某事务平均写入 $W$ 个字，单次尝试的独立中止概率为 $p \in [0, 1)$（平均发生冲突于写入进度过半即 $W/2$ 处）。在独立重试模型下，单次成功提交前期望经历 $N_{\text{abort}} = \frac{p}{1 - p}$ 次中止与 $1$ 次最终成功执行：

- **Eager Versioning**：每次写附加日志开销 $c_{\text{log}}$，Commit 固定开销 $C_{\text{cmt}}^E$，半程中止需回放 $W/2$ 条日志（每条耗时 $c_{\text{undo}}$）：
  $$\mathbb{E}[\text{Cost}_E] = \frac{p}{1 - p}\left(\frac{W}{2}\,c_{\text{log}} + \frac{W}{2}\,c_{\text{undo}}\right) + \left(W\,c_{\text{log}} + C_{\text{cmt}}^E\right)$$
- **Lazy Versioning**：每次写缓冲开销 $c_{\text{buf}}$，Abort 仅需常数清缓冲 $C_{\text{abt}}^L$，Commit 需刷写全部 $W$ 项（每项耗时 $c_{\text{flush}}$，附加固定开销 $C_{\text{cmt}}^L$）：
  $$\mathbb{E}[\text{Cost}_L] = \frac{p}{1 - p}\left(\frac{W}{2}\,c_{\text{buf}} + C_{\text{abt}}^L\right) + \left(W(c_{\text{buf}} + c_{\text{flush}}) + C_{\text{cmt}}^L\right)$$

令 $\mathbb{E}[\text{Cost}_L] < \mathbb{E}[\text{Cost}_E]$，得到 Lazy 反超 Eager 的临界冲突率条件：
$$\frac{p}{1 - p} > \frac{W\,(c_{\text{buf}} + c_{\text{flush}} - c_{\text{log}}) + (C_{\text{cmt}}^L - C_{\text{cmt}}^E)}{\frac{W}{2}\,(c_{\text{log}} + c_{\text{undo}} - c_{\text{buf}}) - C_{\text{abt}}^L}$$

**体系结构含义**：当冲突率 $p \to 0$ 时，前项趋近于零，Eager 凭借省去提交刷写 $W \cdot c_{\text{flush}}$ 胜出；一旦竞争加剧（$p$ 越过盈亏平衡阈值），Eager 每次中止都要承担 $\frac{W}{2}\,c_{\text{undo}}$ 的昂贵主存回放代价，Lazy 凭借 $O(1)$ 极速中止迅速反超。

</div>

---

### 2.2 冲突检测粒度、伪冲突概率与 HTM 的 MESI 复用机制

#### 检测粒度的三维权衡（Slide 3）

冲突检测必须在**元数据体积**与**伪冲突（False Conflict）误杀率**之间求平衡：

| 检测粒度 | 典型尺寸 | 元数据追踪开销 | 伪冲突风险 | 典型代表系统 |
| :--- | :---: | :--- | :--- | :--- |
| **字级（Word）** | 4 B / 8 B | 高（按字地址映射全局版本锁表） | **极低**（仅真实同字碰撞才冲突） | 细粒度 STM（TL2、TinySTM） |
| **对象级（Object）** | 变长 | 低（复用对象头内嵌元数据指针） | **中至高**（修改大数组/大对象不同字段互相撞车） | 托管语言 STM（Java / C#） |
| **缓存行级（Cache Line）** | 64 B | **极低**（每条 L1 缓存行仅加 `R`/`W` 各 1 bit） | **高**（机制等同 Lec 14 的 False Sharing） | 硬件事务内存 HTM（Intel TSX、LogTM） |

考察下面这段在 64 B 缓存行 HTM 上的经典伪冲突代码：

```c
struct Metrics {
    int64_t read_ops;   // 偏移 0..7   ──► 位于 Cache Line K
    int64_t write_ops;  // 偏移 8..15  ──► 同样位于 Cache Line K！
};
```

若 `Core 0` 执行 `atomic { m->read_ops++; }` 而 `Core 1` 并发执行 `atomic { m->write_ops++; }`，逻辑上两者的字级写集完全不相交（$W_0^{\text{word}} \cap W_1^{\text{word}} = \emptyset$），但在缓存行粒度上却同属一条行 $K$（$W_0^{\text{CL}} \cap W_1^{\text{CL}} = \{K\}$）——结果触发虚假冲突中止！治本之策与 [Lecture 14](../lec14-coherence/) 消除伪共享完全同源：对高频并发事务独立修改的字段施加 `alignas(64)` 缓存行隔离填充。

#### 硬件事务内存（HTM）如何近零开销复用 MESI 缓存一致性？（Slide 3 考点）

为什么 Slide 27 中硬件事务内存 Stanford TCC 能在 Balanced Tree 上实现 1 核优于粗粒度锁、16 核领先细粒度锁近 4 倍的惊人性能？答案就藏在 [Lecture 14](../lec14-coherence/) 讲透的**私有 L1 写回缓存 + MESI 监听/目录协议**之中！硬件几乎不需要从零搭建新机制，只需对现有 L1 Data Cache 做三处轻量扩展：

```text
+==================================================================================+
|                    典型 Best-Effort HTM（如 Intel TSX）L1 缓存行扩展               |
+==================================================================================+
|  Tag (物理地址高位) | MESI 状态 (M/E/S/I) | R-bit (事务读) | W-bit (事务写) | 64B Data |
+==================================================================================+
|  1. 数据版本管理 (Lazy Versioning):                                                |
|     - 事务写仅修改私有 L1 中的缓存行并置 W-bit = 1，绝不写回 L2/L3/主存！            |
|     - 原子 Commit: 硬件在 1 个周期内「批量清零」全 L1 的 R-bit 和 W-bit（瞬间生效）! |
|     - 极速 Abort:  硬件「批量作废」所有 W-bit = 1 的行（MESI -> I），恢复架构寄存器!  |
|                                                                                  |
|  2. 冲突检测 (复用 MESI 一致性探测消息):                                           |
|     - 监听到远端 BusRd  命中本地 W-bit = 1 行 ──► R-W 冲突！触发 Abort / NACK      |
|     - 监听到远端 BusRdX 命中本地 R-bit = 1 行 ──► R-W 冲突！触发 Abort             |
|     - 监听到远端 BusRdX 命中本地 W-bit = 1 行 ──► W-W 冲突！触发 Abort             |
|     - 监听到远端 BusRd  命中本地 R-bit = 1 行 ──► 纯读共享，和平共存于 S 态！       |
+==================================================================================+
```

这个设计美得令人惊叹：
- **零额外软件指令**：事务内的读/写依然是原生 CPU `LOAD`/`STORE` 指令，顺手把 L1 Tag 里的 `R-bit`/`W-bit` 置 `1` 即可；
- **瞬时原子提交**：因为所有脏行本就以 `M` 态（或投机态）攥在本地 L1 里，且外部一直未观测到它们，只要没有外部冲突打断，Commit 瞬间只需把全 L1 的 `R/W` 标志位一起清零（Flash-Clear），所有投机写就在同一个时钟周期变成对全系统合法可见的普通 MESI 脏行！
- **硬件天然边界**（将在 [Lecture 18](../lec18-wrapup/) 展开）：一旦事务读写集超出 L1 Cache 容量（或某组 8 路相联满溢），被迫驱逐带有 `R-bit` 或 `W-bit` 的缓存行时，硬件会立刻触发**容量中止**（Capacity Abort）；发生时钟中断、缺页异常或系统调用也会强制中止。因此商用 HTM（如 Intel TSX）必须配备软件回退路径（Fallback Lock）。

---

### 2.3 软件事务内存（STM）底层架构：僵尸事务、Opacity 与 TL2 代码剖析

在没有 HTM 支持或事务工作集远超 L1 缓存容量时，必须用纯软件实现 STM。但看似直观的“Lazy Write-Buffer + 提交期乐观校验”在软件层面潜伏着一个足以击穿整个进程的致命漏洞。

#### 致命陷阱：僵尸事务（Zombie Transaction）与不透明性（Opacity）

设全局共享变量满足程序不变量 `x == y`（初始 `x = 1, y = 1`）。若一个朴素乐观 STM 只在 `commit()` 时验证读集，而在执行中途盲目把主存值返回给用户代码，就会上演如下崩溃戏码：

```text
全局共享内存初始状态: x = 1, y = 1   (全局不变量: 任何一致状态下恒有 x == y)

t1:  Tx2 (读事务) 执行 a = stm_read(&x)          ──► 读到旧值 a = 1
t2:  Tx1 (写事务) 执行 x = 2; y = 2; commit()    ──► 成功提交！主存变为 x = 2, y = 2
t3:  Tx2 继续执行 b = stm_read(&y)               ──► 读到新值 b = 2 ！
     (此时 Tx2 注定在未来 commit() 失败——它已沦为「僵尸事务 Zombie Transaction」)
t4:  Tx2 在抵达 commit() 前运行用户逻辑:
     int denom = (b - a) - 1;                    ──► denom = (2 - 1) - 1 = 0
     int res   = 100 / denom;                    ──► 硬件除零 SIGFPE，整个进程瞬间崩溃！
     // 若为 while (a != b) {}                   ──► 陷入死循环，永远走不到 commit()！
     // 若为 *(table[b - a])                     ──► 越界野指针解引用 SIGSEGV！
```

为了根除僵尸事务，Guerraoui 与 Kapalka 提出了现代 STM 的黄金正确性准则——**不透明性**（Opacity）：

> **Opacity（不透明性）定义**：不仅所有**已提交事务**必须满足严格可串行化，而且每一个**正在执行或最终中止的事务**，在其生命周期内的任意时刻所读到的全部内存值，都必须严格对应于某一个**全局一致的快照状态**。

#### TL2（Transactional Locking II）算法架构与核心代码路径

经典的 **TL2 算法**（Dice, Shalev, Shavit）用三个极简组件同时达成了 **Lazy Versioning + Optimistic Detection + 严格 Opacity**：
1. **全局版本时钟**（`GVC`）：单个 64-bit 单调递增原子整数，每次写事务提交时原子加 1；
2. **版本锁哈希表**（Ownership Records，`Orec[]`）：按字地址哈希映射（`h(addr) = (addr >> 3) & MASK`），每项 64-bit 包含 `1-bit lock` + `63-bit version`；
3. **线程私有事务上下文**：记录事务启动时抓取的读快照版本号 `rv`、私有 `Read-Set` 与私有 `Write-Buffer`。

```c
// TL2 核心执行路径伪代码（突出 Opacity 即时拦截与两阶段无死锁提交）
void stm_begin(Tx *tx) {
    tx->rv = atomic_load_acquire(&GVC);  // 锁定本次事务的一致性快照时间点 rv
    clear(tx->read_set);
    clear(tx->write_buf);
}

void stm_write(Tx *tx, word_t *addr, word_t val) {
    // Lazy Versioning：不触碰主存、不加锁，仅记录入私有写缓冲
    write_buf_put(tx->write_buf, addr, val);
}

word_t stm_read(Tx *tx, word_t *addr) {
    // 1. Read-Your-Own-Writes：优先命中私有写缓冲
    if (write_buf_lookup(tx->write_buf, addr, &val)) return val;

    // 2. Post-Validation 读取，现场捍卫 Opacity！
    Orec *orec = &OrecTable[hash(addr)];
    uint64_t v1 = atomic_load_acquire(orec);
    if (IS_LOCKED(v1) || VERSION(v1) > tx->rv) {
        stm_abort_and_retry(tx);         // 版本超越快照点：当场截杀僵尸事务！
    }
    word_t val = *addr;                  // 读取主存数据
    atomic_thread_fence(memory_order_acquire);
    uint64_t v2 = atomic_load_relaxed(orec);
    if (v2 != v1) {                      // 读数据期间被他人抢锁或提交改写
        stm_abort_and_retry(tx);
    }
    read_set_add(tx->read_set, orec);
    return val;
}

bool stm_commit(Tx *tx) {
    if (empty(tx->write_buf)) return true; // 只读事务零加锁、零原子写，完美扩展！

    // Step 1: 按地址升序非阻塞 CAS 锁定写集所有 Orec（任一失败即全部解锁并 Abort，绝不死锁）
    if (!try_lock_write_set_sorted(tx->write_buf)) {
        unlock_acquired(tx); return false;
    }
    // Step 2: 原子推进全局版本时钟，获取本次提交版本号 wv
    uint64_t wv = atomic_fetch_add(&GVC, 1) + 1;

    // Step 3: 若期间有他人提交 (wv != rv + 1)，二次校验读集均未加锁且 ver <= rv
    if (wv != tx->rv + 1) {
        for (Orec *o : tx->read_set) {
            uint64_t v = atomic_load_acquire(o);
            if ((IS_LOCKED(v) && !owned_by(o, tx)) || VERSION(v) > tx->rv) {
                unlock_all(tx); return false;
            }
        }
    }
    // Step 4: 将私有 Write-Buffer 刷回主存，并将写集 Orec 版本更新为 wv 且解锁
    flush_write_buf_to_memory(tx->write_buf);
    for (Orec *o : tx->write_buf.orecs) {
        atomic_store_release(o, MAKE_UNLOCKED_REC(wv));
    }
    return true;
}
```

**追踪 TL2 如何消灭前述僵尸事务**：当 `Tx1` 成功提交时，它将 `GVC` 推进至 `rv + 1` 并把 `&x` 与 `&y` 的 `Orec` 版本号全部更新为 `rv + 1`。紧接着 `Tx2` 执行 `stm_read(&y)` 时，在 `VERSION(v1) > tx->rv` 这一行被当场拦下并 `longjmp` 重启，根本没有机会把 `b = 2` 返回给用户层的除零运算！

同时，这段代码也直白揭示了 **STM 相对 HTM 的根本性能瓶颈**：每一条原本只需 1 条机器指令（4 cycles）的 L1 读操作，在 STM 中被插桩膨胀为“查写缓冲 + 哈希寻址 + 两次 `Orec` 原子加载 + 内存屏障 + 读集追加”（约 15–40 条指令），外加多核写密集负载下全局唯一 `GVC` 计数器上的 `fetch_add` 缓存行乒乓争用。这就是为什么纯软件 STM 往往比原生单核代码慢 $2\times \sim 5\times$，而硬件 HTM（如 TCC / TSX）却能跑出近乎零开销的扩展曲线。

<div class="callout" markdown="1">
<strong>高频工程误区（Pitfalls）检查清单</strong>
<ul>
  <li><strong>误区 1：直接把跨线程条件等待的锁替换成 <code>atomic { }</code></strong>。如 Slide 36 的 <code>flagA/flagB</code> 双向自旋握手，在隔离性约束下 100% 死锁；凡依赖事务内中间状态唤醒另一线程的模式，都不适用事务语义。</li>
  <li><strong>误区 2：把 <code>malloc</code>、日志打印或网络 I/O 塞进 <code>atomic { }</code></strong>。除了触发不可回滚副作用导致中止失败，<code>malloc</code> 内部隐藏的全局分配器锁也会把原本独立的并发事务全部拖入冲突泥潭（牢记 Slide 28 将 <code>malloc</code> 提至块外的示范）。</li>
  <li><strong>误区 3：以为所有代码都包了 <code>atomic</code> 就没有并发 Bug</strong>。如 Slide 37 所示，把逻辑上必须原子的操作拆进两个相邻 <code>atomic</code> 块，依然会在块间隙遭遇其他线程修改，引发空指针解引用或不变量破坏。</li>
  <li><strong>误区 4：忽略 HTM 64 B 缓存行伪冲突与容量上限</strong>。在硬件事务内存下，同一条 64 B 缓存行内相邻字段的并发修改会触发与 False Sharing 完全等价的虚假中止；且事务工作集一旦溢出 L1 相联度即反复触发容量中止，必须做好 <code>alignas(64)</code> 对齐与短事务拆分。</li>
  <li><strong>误区 5：在悲观检测下选用无状态激进争用策略而不防活锁</strong>。单纯的“写者优先”在 Case 4 场景下会产生无限互杀活锁，生产级争用管理器必须引入单调保留时间戳（Oldest-Wins）或随机指数退避。</li>
</ul>
</div>

---

## 三、互动推演与工程自测思考题

### 3.1 四场景时序对比速查推演（Slide 47 vs. Slide 49）

在进入自测题前，建议遮住右侧答案，对照 Slide 47 图片，自己用笔在草稿纸上分别按**悲观检测**（写者优先）与**乐观检测**（提交者优先）推演以下四组并发时序的状态跃迁：

```text
时序推演控制台（设初始共享内存 A = 0, B = 0, C = 0）：

[实验 1 · 无交集]   T0: rd A ─────────► wr C ───► commit
                    T1: ────► wr B ─────────────► commit
  ► 检验点：悲观检测多付出了什么代价？乐观检测何时检查？

[实验 2 · 先写后读] T0: wr A ───────────────────► commit
                    T1: ────────► rd A ─────────► commit
  ► 检验点：悲观检测如何避免 T1 中止（转 Stall）？乐观检测为何反而中止 T1？

[实验 3 · 先读后写] T0: rd A ─────────► commit
                    T1: ────► wr A ─────────────► commit
  ► 检验点：为何悲观检测误杀 T0，而乐观检测达成 0 中止（等价串行序 T0 ≺ T1）？

[实验 4 · 双写竞速] T0: wr A ───────────────────► commit
                    T1: ────► wr A ─────────────► commit
  ► 检验点：悲观检测为何陷入永久活锁？乐观检测如何保证至少一方必胜出？
```

<div class="takeaway" markdown="1">
<strong>推演核心结论</strong>：悲观（Eager）检测以<strong>关键路径逐次检查 + 活锁风险 + 误杀 Case 3</strong>为代价，换取了<strong>Case 2 早期止损与转 Stall</strong>的能力；乐观（Lazy）检测以<strong>延迟发现冲突（长事务白干）+ 潜在长事务饥饿</strong>为代价，换取了<strong>零活锁前向进展 + 批量校验通信 + 放行 Case 3 合法串行序</strong>。工程上常将 <strong>Lazy Versioning</strong> 与不同强度的检测/争用策略组合（象限 2 与象限 3），彻底规避 Eager Versioning 的慢回滚与容错泥潭。
</div>

---

### 3.2 高阶工程自测思考题

合上正文，尝试独立推导以下四道覆盖时序机制、语义边界、STM 内核拦截与定量性能建模的工程自测题，完成后点击展开核对严密解答。

<details class="problem-details">
<summary>自测题 1：悲观检测 vs. 乐观检测的 Case 3/4 机理剖析与活锁破局证明</summary>
<div class="details-body" markdown="1">

**题目**：
对照 Slide 47 与 Slide 49 的 Case 3 与 Case 4：
1. 在 **Case 3**（`T0` 先 `rd A` 并先到 `commit`，`T1` 在 `T0` 提交前执行 `wr A` 但在 `T0` 之后到达 `commit`）中，为什么**悲观检测**（写者优先）会引发一次中止，而**乐观检测**却能令两个事务以 **0 次中止**全部成功提交？如果 `T1` 在 `wr A` 之前也执行过一次 `rd A`，乐观检测下的结果会改变吗？
2. 在 **Case 4**（`T0` 与 `T1` 均反复执行 `wr A`）的悲观检测中，写者优先为何触发活锁？请设计两种工程级**争用管理器**（Contention Manager）策略，并论证它们如何恢复系统前向进展。

**解析与推导**：

1. **Case 3 的合法串行序与反例延伸**：
   - **悲观检测（写者优先）**：当 `T1` 执行 `wr A` 时，检测器瞬间发现 $A \in R_{T_0} \cap W_{T_1}$。此时系统无法预知 `T0` 很快就会先提交，在激进“写者优先”规则下立刻强杀 `T0`；`T0` 重启后再次 `rd A` 又撞上 `T1` 的写集而被迫 Stall 至 `T1` 提交。
   - **乐观检测（提交者优先）**：`T0` 率先到达 `commit`，此时 `T1` 的写入尚隔离在私有写缓冲中未生效，`T0` 的读集 $\{A\}$ 完全有效，故 `T0` 顺利提交。随后 `T1` 到达 `commit`，由于 `T1` **并未读取过 `A`**（$R_{T_1} = \emptyset$），`T0` 的提交未破坏 `T1` 的任何读集假设，`T1` 也顺利提交！最终结果严格等价于串行序 $T_0 \prec T_1$，总中止数为 **0**。
   - **关键变体**：如果 `T1` 在 `wr A` 之前也执行了 `rd A`（即 `T1` 做的是 `A++` 读-改-写），那么 `T0` 的提交仅修改了 `C`（若 `T0` 未写 `A`），`T1` 的读集 `{A}` 依然有效，仍为 **0 次中止**！只有当 `T0` 也写了 `A` 时，`T0` 先提交才会令 `T1` 的读集 `{A}` 失效，迫使 `T1` 中止重启。

2. **Case 4 活锁根因与两种破局策略**：
   - **活锁成因**：“后写者杀先写者”是一种**完全对称且无状态**（Stateless）的抢占策略。两核心的 `wr A` 只要在时间上错位重叠，就会形成“$T_1$ 杀 $T_0 \to T_0$ 重启杀 $T_1 \to T_1$ 重启杀 $T_0$”的无限死循环。
   - **策略一：最老事务优先（Timestamp / Oldest-Wins）**。每个事务在**首次创建**时获取唯一单调递增时间戳 `ts`，**中止重启时必须沿用原时间戳（绝不重新分配）**。发生冲突时，恒定由 `ts` 更小（更老）的事务胜出，年轻事务中止或 Stall。由于全系统中当前最老事务的 `ts` 严格最小，没有任何事务能抢占或中止它，它必然在有限步内提交，从而在理论上**严格保证无活锁且无饥饿**（Starvation-Free）。
   - **策略二：随机指数退避（Randomized Exponential Backoff）**。事务第 $k$ 次中止后，在重启前休眠随机周期 $d \sim \text{Uniform}(0, 2^{\min(k, k_{\max})} \cdot \Delta)$。指数扩大的随机窗口以概率 $1$ 打破双方的对称步调，让其中一方在另一方退避期间独立走完 `wr A → commit` 全程。

</div>
</details>

<details class="problem-details">
<summary>自测题 2：语义红线与组合性诊断——证明标志位握手死锁并解剖 PushLeft 的 malloc 陷阱</summary>
<div class="details-body" markdown="1">

**题目**：
1. 针对 Slide 36 的跨线程同步代码（初始 `flagA = 0, flagB = 0`）：
   ```c
   // Thread 1                    // Thread 2
   atomic {                       atomic {
       flagA = 1;                     flagB = 1;
       while (flagB == 0);            while (flagA == 0);
   }                              }
   ```
   请直接依据事务内存的**可串行化**（Serializability）与**隔离性**（Isolation）公理，用反证法严格证明：在任何合法的 TM 实现（无论是 STM 还是 HTM）下，该程序都不可能正常终止。
2. 回顾 Slide 28 的双向链表 `PushLeft` 实现。假设一名工程师图省事，把 `QNode *qn = malloc(sizeof(QNode));` 也放进了 `atomic { ... }` 内部。请从**并发性能**与**底层回滚语义**两个维度指出这会引发哪两类灾难。

**解析与推导**：

1. **反证法严格证明不可能终止**：
   - 假设存在某个合法执行，使事务 $T_1$ 与 $T_2$ 均能结束循环并成功提交。
   - 根据**可串行化**公理，该执行必须等价于两种全序串行历史之一：$T_1 \prec T_2$ 或 $T_2 \prec T_1$。
   - 若等价于 $T_1 \prec T_2$：在 $T_1$ 的整个执行过程中，$T_2$ 尚未执行，主存中 `flagB` 恒为 `0`。于是 $T_1$ 将永远停留在 `while (flagB == 0);`，根本无法抵达提交点，导出矛盾。
   - 若等价于 $T_2 \prec T_1$：同理，$T_2$ 执行期间 `flagA` 恒为 `0`，$T_2$ 永远卡死在 `while (flagA == 0);`，同样导出矛盾。
   - 从机制层面验证：**隔离性**要求提交前任何写入均对外部不可见，因此两线程永远互相看不到对方的 `flag = 1`。结论：`atomic` 不能表达事务内部的双向屏障通信。

2. **将 `malloc()` 放入 `atomic` 内部的两大灾难**：
   - **灾难一（不可逆系统调用与堆元数据损坏）**：当用户态内存池耗尽时，`malloc()` 会触发内核系统调用 `brk` / `mmap` 向操作系统申请新虚拟页。在 HTM（如 Intel TSX）中，系统调用指令会**立刻强制中止事务**；在 STM 中，内核态页表变更无法被用户态回滚日志撤销，且若中止未能正确归还内存块，重复重试将造成严重的**内存泄漏**。
   - **灾难二（隐藏全局锁引发虚假串行化）**：`malloc` 内部需要维护全局或线程局部的空闲链表（Free List）与分配器锁。将其包进 `atomic` 后，不同线程原本操作不同数据结构节点的事务，会因为共同修改 `malloc` 内部元数据缓存行而频繁发生 W-W 冲突，彻底摧毁乐观并发度。

</div>
</details>

<details class="problem-details">
<summary>自测题 3：STM 内核追踪——构造僵尸事务除零崩溃并定位 TL2 拦截指令</summary>
<div class="details-body" markdown="1">

**题目**：
某并发程序维护共享变量 `x` 与 `y`，全局不变量为 `x + y != 0`（任何一致状态下 `x` 与 `y` 同号；初始 `x = 1, y = 1`，初始 `GVC = 10`，`Orec[h(x)]` 与 `Orec[h(y)]` 均未加锁且版本号为 `10`）。
- 写事务 $T_W$ 原子翻转两者符号：`atomic { x = -1; y = -1; }`
- 只读事务 $T_R$ 执行：`atomic { int a = x; int b = y; int z = 100 / (a + b); }`

请回答：
1. 在一个仅在 `commit()` 时校验读集、**不保证 Opacity** 的朴素乐观 STM 中，写出导致进程触发除零异常 `SIGFPE` 的精确并发交错时序；
2. 换成 **TL2 算法** 后，逐行追踪 `GVC`、`tx->rv`、`Orec[h(x)]` 与 `Orec[h(y)]` 的取值变化，精准指出 TL2 在哪一条判断语句上截杀该僵尸事务。

**解析与推导**：

1. **朴素乐观 STM 的僵尸事务崩溃时序**：
   - **$t_1$**：$T_R$ 开始执行，`a = stm_read(&x)` 从主存读到 `a = 1`。
   - **$t_2$**：$T_W$ 执行 `stm_write(&x, -1)`、`stm_write(&y, -1)` 并成功调用 `stm_commit()`，将主存原子更新为 `x = -1, y = -1`（此时全局不变量 `x + y = -2 != 0` 仍然严格成立）。
   - **$t_3$**：$T_R$ 继续执行 `b = stm_read(&y)`。由于朴素 STM 在 `stm_read` 期间不做一致性快照校验，直接从主存返回了新值 `b = -1`！此时 $T_R$ 观测到了历史上从未存在过的撕裂状态 `(a = 1, b = -1)`。
   - **$t_4$**：$T_R$ 尚未抵达 `stm_commit()`，先执行用户代码 `100 / (a + b) = 100 / (1 + (-1)) = 100 / 0`，CPU 立即抛出硬件除零异常 **`SIGFPE`**，整个进程崩溃！

2. **TL2 精准拦截全过程**：
   - **$t_1$**：$T_R$ 调用 `stm_begin()`，抓取快照版本 `tx->rv = GVC = 10`。随后调用 `stm_read(&x)`：读得 `v1 = Orec[h(x)] = (lock=0, ver=10)`，满足 `!IS_LOCKED(v1)` 且 `10 <= tx->rv (10)`；读主存 `a = 1`；二次复核 `v2 == v1` 通过，将 `&Orec[h(x)]` 记入读集并返回 `a = 1`。
   - **$t_2$**：$T_W$ 提交：锁定 `Orec[h(x)]` 与 `Orec[h(y)]` → 原子递增 `GVC` 得到新写版本号 `wv = 11` → 刷写主存 `x = -1, y = -1` → 释放两把锁并将 `Orec[h(x)]` 与 `Orec[h(y)]` 的版本号统一更新为 **`11`**。
   - **$t_3$**：$T_R$ 调用 `stm_read(&y)`，第一步读取 `v1 = atomic_load_acquire(&Orec[h(y)])` 得到 `(lock=0, ver=11)`。紧接着进入判定：
     ```c
     if (IS_LOCKED(v1) || VERSION(v1) > tx->rv)   // 11 > 10 为真！
         stm_abort_and_retry(tx);                 // 当场 longjmp 中止并重启！
     ```
   - **结论**：TL2 在把 `b = -1` 交给用户层除法指令之前，就在 `stm_read(&y)` 内部当场拦截并重启 $T_R$。重启后 $T_R$ 抓取新的 `tx->rv = 11`，稳定读到 `a = -1, b = -1`，顺利算出 `z = -50`，完美捍卫 Opacity。

</div>
</details>

<details class="problem-details">
<summary>自测题 4：定量工程计算——Eager vs. Lazy 中止盈亏平衡与 64 B 缓存行伪冲突率</summary>
<div class="details-body" markdown="1">

**题目**：
1. **版本管理盈亏平衡点**：某事务平均执行 $W = 20$ 次内存写，单次尝试的冲突中止概率为 $p$（冲突平均发生在事务完成一半写操作即 $W/2$ 处）。
   - **Eager Versioning（Undo-Log）**：每次写记录日志耗费 $c_{\text{log}} = 4$ 周期；Commit 耗费 $C_{\text{cmt}}^E = 10$ 周期；中止时回放已写的 $W/2$ 条日志，每条耗费 $c_{\text{undo}} = 8$ 周期。
   - **Lazy Versioning（Write-Buffer）**：每次写缓冲耗费 $c_{\text{buf}} = 3$ 周期（忽略读缓冲查表额外耗时）；Commit 刷写全部 $W$ 项耗费 $C_{\text{cmt}}^L + W \cdot c_{\text{flush}} = 10 + 6W$ 周期；Abort 清缓冲耗费 $C_{\text{abt}}^L = 5$ 周期。
   - 求两种策略单次成功提交的期望版本管理额外开销 $\mathbb{E}[\text{Cost}_E]$ 与 $\mathbb{E}[\text{Cost}_L]$，并计算当 $p$ 超过多少时 Lazy Versioning 更优？
2. **HTM 64 B 缓存行伪冲突率**：在一个 64 字节对齐、紧密排列的 `int64_t counters[1024]` 数组上，两个并发 HTM 事务各自独立均匀随机挑选一个下标执行自增。计算：
   - 字粒度的**真实冲突概率** $P_{\text{true}}$；
   - 64 B 缓存行粒度的**总冲突概率** $P_{\text{CL}}$、**纯伪冲突概率** $P_{\text{false}}$，以及硬件触发的全部中止中“冤枉中止”的占比。

**解析与推导**：

1. **Eager vs. Lazy 期望开销与盈亏平衡**：
   设单次成功提交前期望中止次数为 $\frac{p}{1 - p}$，加上最终 $1$ 次成功提交：
   - **Eager Versioning**（代入 $W = 20$）：
     - 单次中止开销（半程记日志 + 半程回放）：$\frac{W}{2}(4 + 8) = 6W = 120\text{ cycles}$；
     - 成功提交开销（全程记日志 + Commit）：$4W + 10 = 90\text{ cycles}$；
     $$\mathbb{E}[\text{Cost}_E] = 120\,\frac{p}{1 - p} + 90$$
   - **Lazy Versioning**（代入 $W = 20$）：
     - 单次中止开销（半程写缓冲 + 清缓冲）：$\frac{W}{2}\cdot 3 + 5 = 1.5W + 5 = 35\text{ cycles}$；
     - 成功提交开销（全程写缓冲 + 刷写主存）：$3W + (10 + 6W) = 9W + 10 = 190\text{ cycles}$；
     $$\mathbb{E}[\text{Cost}_L] = 35\,\frac{p}{1 - p} + 190$$
   - **求解盈亏平衡阈值**（令 $\mathbb{E}[\text{Cost}_L] < \mathbb{E}[\text{Cost}_E]$）：
     $$35\,\frac{p}{1 - p} + 190 < 120\,\frac{p}{1 - p} + 90 \implies 85\,\frac{p}{1 - p} > 100 \implies \frac{p}{1 - p} > \frac{20}{17}$$
     $$p > \frac{20}{37} \approx \mathbf{54.1\%}$$
   - **结论**：低争用区（$p < 54.1\%$）Eager 凭快提交占优；高争用区（$p > 54.1\%$）Lazy 凭 $O(1)$ 极速中止大幅反超（且免于崩溃污染主存）。

2. **64 B 缓存行伪冲突定量分析**：
   - 每个 `int64_t` 占 $8\text{ B}$，每条 $64\text{ B}$ 缓存行紧密容纳 $64 / 8 = 8$ 个元素；1024 个元素恰好横跨 $1024 / 8 = 128$ 条缓存行。
   - **真实冲突概率**（抽中同一元素）：
     $$P_{\text{true}} = \frac{1}{1024} \approx \mathbf{0.098\%}$$
   - **64 B 缓存行总冲突概率**（落入同一条缓存行的 8 个槽位之一）：
     $$P_{\text{CL}} = \frac{8}{1024} = \frac{1}{128} \approx \mathbf{0.781\%}$$
   - **纯伪冲突概率与误报占比**：
     $$P_{\text{false}} = P_{\text{CL}} - P_{\text{true}} = \frac{7}{1024} \approx \mathbf{0.684\%}$$
     $$\frac{P_{\text{false}}}{P_{\text{CL}}} = \frac{7}{8} = \mathbf{87.5\%}$$
   - **工程结论**：如果不做缓存行对齐填充，HTM 中高达 **$87.5\%$ 的中止都是纯粹的缓存行伪冲突误杀**！对高频独立更新的事务计数数组，务必施加 `alignas(64)` 填充，直接将 $P_{\text{false}}$ 压至 $0$。

</div>
</details>

---

<div class="next-section" markdown="1">

我们已经在软件与硬件架构层面彻底拆解了事务内存的语义红线、2×2 设计空间与 STM/HTM 核心机理。然而在真实商用芯片（如 Intel TSX）上，硬件事务内存为何依然可能因 L1 缓存容量溢出、时钟中断或系统调用而“永远无法提交”？工业界又如何用混合回退锁兜底？继续前往收官之讲 [Lecture 18：事务内存 II（硬件 HTM 边界）与 CS149 全课总结 →](../lec18-wrapup/)，或回顾前序基础 [Lecture 16：细粒度同步与无锁数据结构](../lec16-finegrained/) 与 [Lecture 14：缓存一致性协议](../lec14-coherence/)。

</div>
