在并行计算课程栈中，Lecture 17 是同步机制从“底层硬件原语与显式锁”（Lec 14–16）跃迁到**声明式并发控制（Declarative Concurrency Control）**的关键转折点。本精学指南在完整保留全部课程图示与语义定义的基础上，系统构建 **2×2 事务内存设计空间矩阵**，从形式化图论角度证明锁为何破坏软件可组合性，深度剖析软件事务内存（STM）中的**僵尸事务（Zombie Transaction）与不透明性陷阱（Opacity）**，给出 TL2 风格版本表（Orec）与读写集元数据的硬件级架构图解，并配备 3 道完整的定量与时序推导自测题。

---

## 1. 全栈定位：事务内存究竟解决什么系统瓶颈？

回顾 CS149 模块 III 的技术主线：

```text
[Lec 14] 缓存一致性（MESI）       ──► 维护「单个内存地址」的写传播与写串行化
[Lec 15] 内存一致性模型（SC/TSO） ──► 定义「跨地址」访存可见性顺序，需显式 Fence
[Lec 16] 原子指令与细粒度锁       ──► 用 CAS/LL-SC 构造互斥与无锁结构，极易死锁/撕裂
─────────────────────────────────────────────────────────────────────────────
[Lec 17] 事务内存（TM）抽象与设计 ──► 将单地址一致性推广为「多地址读写集合」的原子 ACI 语义
[Lec 18] STM 与 HTM 底层架构实现  ──► 利用版本锁表（软件）或 MESI 缓存行扩展位（硬件）落地
```

传统锁机制的核心矛盾并非“锁指令本身太慢”，而是**悲观互斥与软件工程模块化的结构性冲突**：
- **悲观串行化浪费硬件并行度**：即使两个线程仅读取共享路径并写入不相交叶节点，手递手锁（Hand-over-Hand Locking）也会沿路径逐层获取排他锁，引入巨额单线程指令开销与虚假阻塞；
- **全局锁序要求破坏模块化封装**：组合两个独立线程安全的模块时，必须知晓其内部持锁顺序才能避免死锁。

![transactions Slide 14：粗粒度锁与细粒度锁在 Hash-Table 与 Balanced Tree 上的多核扩展曲线。细粒度锁虽在 16 核大幅降低 Hash-Table 执行时间，但在 Balanced Tree 上因沿树逐节点加锁/解锁，导致 1 核基准执行时间暴涨至粗粒度锁的 4 倍（4.0 vs. 1.0），直至 8 核以上才收回同步开销。](/assets/images/transactions_s14.png)

![transactions Slide 27：粗粒度锁、细粒度锁与硬件事务内存（Stanford TCC）在 HashMap 和 Balanced Tree 上的性能对比。TCC 在 Balanced Tree 单核即优于粗粒度锁（~0.87 vs. 1.0），16 核降至 ~0.15，较细粒度锁提速约 4 倍——证明乐观并发同时消除了逐节点软件锁指令开销与遍历路径上的虚假阻塞。](/assets/images/transactions_s27.png)

<div class="callout" markdown="1">
**核心性能洞察（读懂 Slide 14 与 Slide 27 的 4 倍差距）**

在 Balanced Tree 中，细粒度交替锁（Hand-over-Hand Locking）每下降一层都必须执行一次原子 RMW 指令（如 `LOCK CMPXCHG`）获取子节点锁并释放父节点锁。对于深度为 $h$ 的树，单次查找/更新需要约 $2h$ 次缓存一致性所有权迁移（即使全为只读遍历，获取排他锁也会将缓存行从 `S` 态强制升级为 `M` 态，引发总线 `BusUpgr` 风暴！）。而事务内存（如 TCC）在只读路径节点 `1, 2` 上仅产生普通共享读（维持 `S` 态），仅在真正修改的叶节点 `3` 或 `4` 上写入，因此**天然具备读-读并发且免除路径锁开销**。
</div>

---

## 2. 形式化证明：为何锁无法组合，而 `atomic {}` 可以？

### 2.1 锁组合失败的死锁图论证明

考察模块 $M_1$（`withdraw(acct, amt)`）与模块 $M_2$（`deposit(acct, amt)`），现需组合成原子转账 `transfer(A, B, amount)`：

```java
void transfer(Account A, Account B, int amount) {
    synchronized(A) {          // 获取锁 L_A
        synchronized(B) {      // 请求锁 L_B
            withdraw(A, amount);
            deposit(B, amount);
        }
    }
}
```

当 `Thread 0` 调用 `transfer(A, B, 100)` 与 `Thread 1` 调用 `transfer(B, A, 200)` 并发交错执行时，考察系统资源分配的**等待图（Wait-For Graph, WFG）** $G = (V, E)$：

1. $t_1$：`Thread 0` 获取 $L_A$；`Thread 1` 获取 $L_B$。
2. $t_2$：`Thread 0` 请求 $L_B$，因 $L_B$ 被 `Thread 1` 独占，产生有向边 $T_0 \to T_1$。
3. $t_3$：`Thread 1` 请求 $L_A$，因 $L_A$ 被 `Thread 0` 独占，产生有向边 $T_1 \to T_0$。

此时系统同时满足 **Coffman 死锁四条件**：
- **互斥（Mutual Exclusion）**：$L_A, L_B$ 为排他锁；
- **占有并等待（Hold and Wait）**：持有一把锁的同时阻塞等待另一把锁；
- **不可抢占（No Preemption）**：锁不能被运行时强制剥夺并回滚已执行操作；
- **循环等待（Circular Wait）**：等待图中出现有向环 $T_0 \to T_1 \to T_0$。

**为何这破坏了软件模块化？** 要打破循环等待，工程上必须强制规定一个全系统严格偏序（Strict Total Order）$\prec$（例如按对象内存地址或全局 ID 排序：`lock(min(A,B)); lock(max(A,B))`）。但如果 `Module X` 内部封装了私有锁 $L_X$，`Module Y` 封装了私有锁 $L_Y$，调用者既无法观测也无法重排模块内部的私锁顺序——**锁的正确性不是局部性质（Non-Local Property），而是全局性质**。

### 2.2 事务的扁平化包容（Subsumption / Flattening）机制

改用事务内存编写：

```java
void transfer(Account A, Account B, int amount) {
    atomic {
        withdraw(A, amount); // 内部可能也含 atomic { ... }
        deposit(B, amount);  // 内部可能也含 atomic { ... }
    }
}
```

在标准闭合嵌套事务（Closed Nesting / Flattening）模型下，外层 `atomic` 直接包容内层子事务：
- 合并读集与写集：
$$R_{\text{transfer}} = R_{\text{withdraw}(A)} \cup R_{\text{deposit}(B)}, \qquad W_{\text{transfer}} = W_{\text{withdraw}(A)} \cup W_{\text{deposit}(B)}$$
- **为何消除死锁？** 事务机制直接打破了 Coffman 条件中的**不可抢占（No Preemption）**与**占有并等待**！当 `transfer(A, B, 100)` 与 `transfer(B, A, 200)` 发生读写/写写冲突（$W_0 \cap W_1 = \{A, B\} \neq \emptyset$）时，运行时系统（或硬件冲突检测器）可以**无损中止并回滚其中一个事务**，释放其占有的资源（或放弃其写缓冲），让另一事务先提交，再重放被中止的事务。
- **并发度保持**：若 `Thread 0` 执行 `transfer(A, B, 100)` 而 `Thread 1` 执行 `transfer(C, D, 200)`，由于 $(R_0 \cup W_0) \cap W_1 = \emptyset$ 且 $W_0 \cap (R_1 \cup W_1) = \emptyset$，两笔转账零阻塞完全并行。

### 2.3 语义铁律：`atomic {}` $\neq$ `lock()` + `unlock()`

必须深刻理解两类经典反例，切勿将 `atomic` 等同于“更快的互斥锁”：

| 对比维度 | `synchronized` / `lock()` | `atomic { }` |
| :--- | :--- | :--- |
| **语义本质** | 阻塞式互斥原语（控制谁能进入代码段） | 声明式 ACI 事务（控制内存读写集合的可见性与全有/全无） |
| **块内跨线程通信（如 `flagA=1; while(!flagB);`）** | 若使用不同锁 `lock1`/`lock2`，两线程可互相观测中间写入，**正常通过** | **严格死锁！** 隔离性禁止提交前暴露 `flagA=1`，而未等到 `flagB==1` 又无法提交 |
| **不可回滚的外部副作用（I/O、系统调用）** | 临界区内可安全执行 `printf` / 网络发包 | 事务中止无法撤销已发出的网络包或打印输出（需不可逆事务模式 Irrevocable Mode） |
| **逻辑拆分错误（如 `ptr=A` 与 `ptr->field` 分处两个块）** | 拆成两段锁同样存在原子性撕裂 | 拆成两个 `atomic` 块仍允许其他线程在间隙执行 `ptr=NULL`，同样引发空指针崩溃 |

---

## 3. 核心架构：事务内存的 2×2 设计空间矩阵

事务内存的实现核心由两个正交策略轴构成：**数据版本管理（Data Versioning）**与**冲突检测时机（Conflict Detection）**。先回顾 Eager Versioning 与 Pessimistic Detection 的官方图解，再展开完整的 2×2 工程权衡矩阵。

![transactions Slide 42：Eager Versioning（Undo-Log）工作流。写入 X←15 直接覆盖主存并将旧值 X:10 记入 Undo Log；Commit 只需丢弃日志（O(1)）；Abort 必须回放 Undo Log 恢复主存（O(|W|)）。](/assets/images/transactions_s42.png)

![transactions Slide 47：Pessimistic（Eager）冲突检测在“写者优先”争用管理器下的四类执行时序。Case 2 通过早期检测将冲突转化为 Stall 避免浪费；Case 3 触发 T0 中止重启；Case 4 暴露出悲观检测最致命的缺陷——双方交替写 A 引发相互中止活锁（Livelock）。](/assets/images/transactions_s47.png)

### 3.1 完整 2×2 设计矩阵（Versioning × Conflict Detection）

将 **Data Versioning（Eager vs. Lazy）** 与 **Conflict Detection（Eager/Pessimistic vs. Lazy/Optimistic）** 交叉组合，得到四个设计象限：

| 设计象限（版本管理 × 冲突检测） | 代表系统 | 提交延迟（Commit） | 中止开销（Abort） | 活锁风险（Livelock） | 隔离性可行性与核心工程评析 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Eager Versioning + Eager Detection**<br>（原地写 + Undo Log + 访存即检） | LogTM（HTM）、McRT-STM | **极快 $O(1)$**<br>数据已在主存，仅丢弃日志并释放写权限 | **慢 $O(\lvert W\rvert)$**<br>需逆序回放 Undo Log 逐字恢复主存 | **高**<br>双方写同一地址易相互中止（需争用管理器/退避缓解） | **可行且经典**。因写入前即通过 Eager 检测抢占独占写权，其他事务无法读到未提交脏数据；但每次 Store 均背负 Undo Log 写入与一致性检查开销，且线程中途崩溃会污染主存。 |
| **2. Lazy Versioning + Lazy Detection**<br>（Write Buffer + 提交期批量校验） | Stanford TCC（HTM）、TL2（STM，写缓冲+提交验证） | **较慢 $O(\lvert R\rvert + \lvert W\rvert)$**<br>需校验读集并原子将写缓冲刷回主存 | **极快 $O(1)$**<br>主存从未被改写，直接清空私有写缓冲即可 | **无活锁（保证前向进展）**<br>先到达 Commit 者必胜出，至少一个事务向前推进 | **高吞吐主流范式**。支持批量通信与校验，但冲突发现滞后（长事务已做工作全部作废），且事务内 Load 必须查询 Write Buffer 以保证读到自身写入（Read-Your-Own-Writes），长事务可能被短事务饿死（Fairness 问题）。 |
| **3. Lazy Versioning + Eager Detection**<br>（Write Buffer + 访存即检） | Bartok-STM（部分模式）、带早期冲突检测的投机缓存 HTM（如 Intel TSX 的部分实现机制） | **中等 $O(\lvert W\rvert)$**<br>需将写缓冲刷入主存（或将 L1 投机位转为正式提交） | **极快 $O(1)$**<br>直接丢弃写缓冲或无效化投机缓存行，无需回放日志 | **中等（取决于争用策略）**<br>若采用激进中止仍有活锁风险；若采用 Stall + 时间戳优先可规避 | **兼具早期止损与零回滚成本**。一方面靠 Eager 检测尽早止损（并可将 Case 2 转为 Stall）；另一方面靠 Lazy 写缓冲确保主存不被污染、故障安全、Abort 为 $O(1)$。代价是仍需承担关键路径上的逐次检查与写缓冲查询开销。 |
| **4. Eager Versioning + Lazy Detection**<br>（原地写 + 推迟至提交才检测） | **无实用通用系统（结构性不可行）** | — | — | — | **破坏隔离性（Violates Isolation）！** 若事务 $T_A$ 不做立即冲突拦截就直接原地改写主存 `X`，而并发事务 $T_B$ 在提交前不做检测直接读取主存 `X`，则 $T_B$ 会直接读到 $T_A$ **尚未提交的脏值**！一旦 $T_A$ 后续中止回滚，$T_B$ 的计算已建立在非法脏数据之上，触发级联中止（Cascading Aborts）甚至崩溃。 |

<div class="callout" markdown="1">
**关键体系结构推导：为何第 4 象限（Eager Versioning + Lazy Detection）在工程上被淘汰？**

**数据版本管理**与**冲突检测**并非完全毫无约束的独立开关：**Eager Versioning 隐含了必须在写入前阻断其他事务读取该地址的前提**——也就是至少对写操作必须实施 **Eager/Pessimistic 独占拦截**（例如立即获取写锁或将缓存行置为受保护的排他态并 NACK 外部探测）。只有使用 **Lazy Versioning（将脏写隔离在线程私有 Write Buffer 或私有投机 L1 Cache 中）**，系统才具备采用 **Lazy/Optimistic Detection** 的安全前提。
</div>

### 3.2 冲突检测粒度与缓存行级伪冲突（False Conflict）

无论在 STM 还是 HTM 中，追踪读写集的粒度直接决定“元数据开销”与“并发度”之间的平衡：

| 检测粒度 | 元数据存储开销 | 误报冲突（False Conflict）风险 | 典型适用架构 |
| :--- | :--- | :--- | :--- |
| **字级（Word，4B / 8B）** | 高（每个字或地址哈希槽均需独立版本锁记录） | **极低**（仅真实访问同一字时冲突） | 细粒度字级 STM（如 TL2、TinySTM） |
| **对象级（Object）** | 低（每个对象头嵌入 1 个事务元数据字） | **中至高**（修改大数组或大对象的不同独立字段会互相冲突） | 托管语言对象型 STM（Java/C#） |
| **缓存行级（Cache Line，64B）** | **极低（硬件复用）**（仅需在每个 64B L1 Cache Tag 增加 `R-bit` 与 `W-bit` 各 1 bit！） | **高（类似 False Sharing）** | 硬件事务内存 HTM（Intel TSX、AMD ASF、LogTM） |

**缓存行级伪冲突的硬件机制分析**：
假设结构体中有两个逻辑完全独立的计数器紧邻排布在同一条 64B Cache Line 内：

```c
struct Metrics {
    int64_t read_ops;   // Offset 0..7   (Cache Line K)
    int64_t write_ops;  // Offset 8..15  (Cache Line K)
};
```

- `Tx 0` 执行 `atomic { m->read_ops++; }` $\rightarrow$ 硬件将 Cache Line $K$ 标记为 `W-bit = 1`；
- `Tx 1` 执行 `atomic { m->write_ops++; }` $\rightarrow$ 硬件请求独占写 Cache Line $K$（发送 `BusRdX`）。
- 尽管在字节/字粒度上 $W_0^{\text{word}} \cap W_1^{\text{word}} = \emptyset$，但在 64B 缓存行粒度上 $W_0^{\text{CL}} \cap W_1^{\text{CL}} = \{K\} \neq \emptyset$！Core 0 嗅探到 `BusRdX` 命中自己带 `W-bit` 的投机缓存行，**立即触发虚假冲突中止**。
- **工程对策**：与 Lec 06/14 消除伪共享（False Sharing）的方法一致——对高频独立事务更新字段施加 `alignas(64)` 缓存行对齐填充，以换取零伪冲突（代价是工作集内存膨胀与 L1 缓存容量压力增加）。

---

## 4. 软件事务内存（STM）深度剖析：僵尸事务、Opacity 与 TL2 元数据架构

在没有 HTM 硬件支持时，如何纯软件实现高性能、强安全的 STM？这是本讲最容易踩坑的深度工程问题。

### 4.1 为何单纯的“提交期验证”不够？——僵尸事务（Zombie Transaction）致命漏洞

假设某系统采用简单的 **Lazy Versioning + Optimistic Detection**：事务执行期间直接读主存，不检查冲突，只在 `commit()` 时校验读集是否被修改。请看下面这个满足程序不变量 `x == y`（初始 `x = 1, y = 1`）的并发反例：

```text
全局共享内存初始状态: x = 1, y = 1   （全局不变量：任何一致状态下必有 x == y）

时刻 t1:  Tx 2（读事务）执行 a = stm_read(&x)     ──► 读到 a = 1
时刻 t2:  Tx 1（写事务）执行 x = 2; y = 2; commit() ──► 成功提交！主存变为 x = 2, y = 2
时刻 t3:  Tx 2 继续执行 b = stm_read(&y)          ──► 读到 b = 2 ！
          （此时 Tx 2 已经注定在未来 commit 时校验失败——它变成了一个「僵尸事务」！）
时刻 t4:  Tx 2 在到达 commit() 之前执行用户代码：
          int denom = (b - a) - 1;                ──► denom = (2 - 1) - 1 = 0
          int res = 100 / denom;                  ──► 触发硬件除零异常 SIGFPE，整个进程直接崩溃！
          // 或者执行：while (a != b) { /* 死循环，永远走不到 commit()！*/ }
          // 或者执行：*(ptr_table[b - a])        ──► 越界野指针解引用 SIGSEGV！
```

上述现象暴露了纯提交期校验的致命漏洞：即便最终能保证所有**已提交事务**满足可串行化（Serializability），一个注定中止的**僵尸事务（Zombie Transaction）**在运行途中观测到了不可能存在于任何真实串行历史中的混合快照 `(a=1, b=2)`，从而引发**除零崩溃、内存越界或无限死循环**！

### 4.2 黄金安全属性：不透明性（Opacity）

由 Guerraoui & Kapalka（PPoPP 2008）提出的 **Opacity（不透明性）** 成为现代 STM（如 TL2、NOrec、TinySTM）的严格正确性标准：

> **Opacity 定义**：不仅所有**已提交事务**满足严格可串行化，而且每一个**正在执行或最终中止的事务**在其生命周期的任意时刻所观测到的内存值集合，都必须对应于某一个**全局一致的快照状态（Consistent Snapshot）**。

换言之，任何事务一旦发现当前读取的地址版本号超越了自身的一致性快照点，必须**立刻在 `stm_read` 内部中止回滚**，绝不允许将不一致的值返回给用户代码！

### 4.3 TL2（Transactional Locking II）STM 元数据与版本表架构图解

经典的 **TL2 算法**（Dice, Shalev, Shavit, DISC 2006）巧妙结合了**全局版本时钟（Global Version Clock, `GVC`）**、**锁-版本哈希表（Ownership Records / `Orec[]`）**与 **Lazy Write-Buffer**，以极低开销同时实现了 **Lazy Versioning + Optimistic Detection + Opacity**：

```text
+=============================================================================+
|                      TL2 STM 全局与线程私有元数据架构                         |
+=============================================================================+
|  [全局共享元数据]                                                             |
|  +----------------------------+                                             |
|  | Global Version Clock (GVC) | ──► 单调递增 64-bit 原子计数器 (当前 = 42)    |
|  +----------------------------+                                             |
|                                                                             |
|  Lock / Version Table (Orec[] 数组，按 addr >> 3 哈希映射，每项 64-bit):       |
|  +-------+-------+-----------------------------------+                      |
|  | Index | Lock  | Version Timestamp (63-bit)        |   映射地址示例        |
|  +-------+-------+-----------------------------------+                      |
|  |  ...  |   0   |  ver = 38                         | ◄── hash(&x)         |
|  |  h(y) |   0   |  ver = 42   (刚被 Tx1 提交更新!)   | ◄── hash(&y)         |
|  |  h(z) |   1   |  owner = Tx3 (正在 Commit 写锁中)  | ◄── hash(&z)         |
|  +-------+-------+-----------------------------------+                      |
+-----------------------------------------------------------------------------+
|  [线程 Thread T2 私有事务上下文 (Thread-Local)]                               |
|  +---------------------------------+                                        |
|  | Read-Version Snapshot: rv = 40  | ◄── Tx2 开始时读取 GVC = 40             |
|  +---------------------------------+                                        |
|  | Read-Set (记录访问过的 Orec 指针): [ &Orec[h(x)] ]                        |
|  +---------------------------------+                                        |
|  | Lazy Write-Buffer (addr -> val): [ (&w -> 99) ]  (私有缓冲，不污染主存)    |
|  +---------------------------------+                                        |
+=============================================================================+
```

**TL2 四步执行协议（逐行追踪如何消灭僵尸事务）**：

1. **`stm_begin()`**：
   - 读取全局版本时钟：`rv = atomic_load(&GVC)`（例如 `rv = 40`），清空私有 `Read-Set` 与 `Write-Buffer`。
2. **`stm_write(addr, val)`（Lazy Versioning）**：
   - **不修改主存，也不加锁**，仅将 `(addr, val)` 记录到私有 `Write-Buffer` 中。
3. **`stm_read(addr)`（含 Opacity 即时验证）**：
   - **步骤 A（Read-Your-Own-Writes）**：先查私有 `Write-Buffer`；若命中，直接返回缓冲中的最新值。
   - **步骤 B（Post-Validation 读取）**：
     1. 读 `Orec` 快照：`v1 = Orec[h(addr)]`；若锁位 `v1.lock == 1` 或 `v1.ver > rv`，**立即 Abort**！
     2. 读主存数据：`val = *addr`（加读内存屏障）。
     3. 重读 `Orec`：`v2 = Orec[h(addr)]`；若 `v2 != v1`（说明读数据期间正好被其他事务改写并提交），**立即 Abort**！
   - 将 `&Orec[h(addr)]` 加入 `Read-Set`，返回 `val`。
   - **回顾僵尸事务反例**：当 `Tx 1` 提交将 `GVC` 推进至 `42` 并把 `x, y` 的版本号都标为 `42` 时，`Tx 2`（持有 `rv = 40`）执行 `stm_read(&y)` 看到 `ver = 42 > rv = 40`，**当场在 `stm_read` 内部中止**，根本不会将 `b = 2` 返回给用户代码，彻底杜绝除零崩溃与死循环！
4. **`stm_commit()`（乐观校验 + 原子刷回）**：
   - 若为只读事务（`Write-Buffer` 为空）：直接成功返回（**零加锁、零原子写，完美读扩展性！**）。
   - 若为写事务：
     1. **按地址排序**锁定 `Write-Buffer` 中所有地址对应的 `Orec`（采用非阻塞 `CAS` 加锁，任一失败则释放已获锁并 Abort——绝不死锁）；
     2. 原子递增全局时钟获取写版本号：`wv = atomic_fetch_add(&GVC, 1) + 1`；
     3. **读集二次校验**（若 `wv != rv + 1`）：遍历 `Read-Set` 中每个 `Orec`，确认均未被他人锁定且 `ver <= rv`；若任一失效则解锁并 Abort；
     4. **刷写主存**：将 `Write-Buffer` 中的新值写入主存；
     5. **原子发布与解锁**：将所有被锁 `Orec` 的版本更新为 `wv` 并清零锁位 `lock = 0`。

<div class="callout" markdown="1">
**STM 与 HTM 的根本性能分水岭**

从上述 TL2 协议可见，纯软件 STM 每执行一条普通内存读指令，都被编译器插桩膨胀为：**查写缓冲 + 哈希计算 + 两次 Orec 加载 + 内存屏障 + 读集追加**（约 15–40 条额外 CPU 指令，外加 `GVC` 全局原子递增在多核写密集负载下引发的缓存行 Ping-Pong 瓶颈）。因此 STM 的单核开销常高达原生代码的 $2\times\sim 5\times$。这正是 Stanford TCC、LogTM 与 Intel TSX 等**硬件事务内存（HTM，Lecture 18 主题）**诞生的根本驱动力：将读写集追踪直接下沉至 L1 Cache 硬件状态位，利用现有缓存一致性总线实现近零开销的冲突检测！
</div>

---

## 5. 深度推导与自测思考题

{% details 自测题 1：悲观检测 vs. 乐观检测的时序对比与活锁破局方案 %}
**题目**：
考虑两个并发事务 $T_0$ 与 $T_1$ 访问共享地址 $A$：
- 场景 $\alpha$：$T_0$ 执行 `rd A` 后较快到达 `commit`；$T_1$ 在 $T_0$ 尚未提交时执行 `wr A`，并在 $T_0$ 提交之后才到达 `commit`（对应 Slide 47/49 Case 3）。
- 场景 $\beta$：$T_0$ 与 $T_1$ 均执行 `wr A` 后尝试提交（对应 Slide 47/49 Case 4）。

请回答：
1. 在场景 $\alpha$ 中，为何**悲观冲突检测（写者优先）**会触发一次中止，而**乐观冲突检测**却能让两个事务零中止全部成功提交？
2. 在场景 $\beta$ 的悲观检测中，写者优先策略为何导致活锁？请给出两种工程级**争用管理器（Contention Manager）**策略，证明它们如何恢复前向进展。

---

**完整解答**：

1. **场景 $\alpha$ 的本质差异（过早扼杀合法串行序）**：
   - 在**悲观检测**中，当 $T_1$ 执行 `wr A` 时，系统立即检测到 $A \in R_{T_0} \cap W_{T_1}$。此时系统并不知道 $T_0$ 即将先提交，在“写者优先”规则下立即中止 $T_0$，造成一次本可避免的回滚与重启。
   - 在**乐观检测**中，$T_0$ 率先到达 `commit`，此时 $T_1$ 尚未提交（其写缓冲未生效），$T_0$ 的读集 $R_{T_0}=\{A\}$ 依然完全有效，因此 $T_0$ 成功提交！随后 $T_1$ 到达 `commit`，由于 $T_1$ 只写了 $A$ 而未读取 $A$（$R_{T_1}=\emptyset$），$T_0$ 的提交未破坏 $T_1$ 的读集，$T_1$ 也顺利提交。整个执行严格等价于合法串行顺序 $T_0 \prec T_1$，**中止次数为 0**。

2. **场景 $\beta$ 活锁成因与两种破局策略**：
   - **活锁成因**：写者优先是**对称且无状态（Stateless）**的抢占规则——新执行 `wr A` 的一方总是能杀掉尚未提交的另一方，导致两事务生命周期永远错峰互杀。
   - **策略一：最老事务优先（Timestamp / Oldest-Wins Policy）**。每个事务在**首次启动**时获得一个全局唯一且单调递增的时间戳 `ts`（重启时**保留原始时间戳**，不重新分配！）。当 $T_0$ 与 $T_1$ 冲突时，强制 `ts` 更小（更老）的事务胜出，年轻事务中止或 Stall。由于系统中最老事务的时间戳严格最小，它绝不会被任何其他事务中止，必然在有限步内提交，从而**严格保证无活锁且无饥饿（Starvation-Free）**。
   - **策略二：随机指数退避（Randomized Exponential Backoff）**。当事务第 $k$ 次被中止时，在重启前等待随机延迟 $t \sim \text{Uniform}(0, 2^{\min(k, k_{\max})} \cdot \Delta)$。指数退避以概率 $1$ 打破对称同步节奏，使其中一方在另一方退避窗口内完成 `wr A` 至 `commit` 的全部执行。
{% enddetails %}

{% details 自测题 2：语义边界诊断——为何 `atomic` 破坏标志位同步？并用 TL2 验证防僵尸机制 %}
**题目**：
1. 考虑 Slide 36 的跨线程同步代码：
```c
// Thread 1                    // Thread 2
atomic {                       atomic {
    flagA = 1;                     flagB = 1;
    while (flagB == 0);            while (flagA == 0);
}                              }
```
假设初始 `flagA = 0, flagB = 0`。请从事务内存的**隔离性（Isolation）**与**可串行化（Serializability）**定义出发，严格证明上述代码在任何合法的 TM 实现下都不可能正常终止。
2. 在不具备 Opacity 的朴素乐观 STM 中，设全局不变量为 `x + y == 0`（初始 `x = 5, y = -5`）。请构造一个并发交错时序，使只读事务执行 `int z = 100 / (a + b)` 崩溃；并说明 TL2 如何在哪一条指令上拦截该崩溃。

---

**完整解答**：

1. **不可能终止的严格证明（反证法）**：
   - 假设存在某个合法的串行化执行顺序，使 $T_1$ 和 $T_2$ 都能正常终止并提交。
   - 根据**可串行化（Serializability）**，必然存在两种全局串行等价次序之一：$T_1 \prec T_2$ 或 $T_2 \prec T_1$。
   - 若为 $T_1 \prec T_2$：在 $T_1$ 的整个执行期间，$T_2$ 尚未开始，因此主存中 `flagB` 恒为 `0`。于是 $T_1$ 中的 `while (flagB == 0);` 永远无法退出，$T_1$ 永远不能到达提交点，矛盾！
   - 若为 $T_2 \prec T_1$：同理，$T_2$ 执行期间 `flagA` 恒为 `0`，$T_2$ 永远卡死在 `while (flagA == 0);`，矛盾！
   - 从底层实现看，无论是 Lazy Write-Buffer 还是带排他保护的 Eager Versioning，**隔离性**都禁止对方在提交前看到未提交写入。结论：**事务块内部不能包含依赖其他并发事务中间副作用的双向屏障通信**。

2. **僵尸事务除零构造与 TL2 拦截点**：
   - **崩溃交错**：
     - 初始 `x = 5, y = -5`（版本号均为 `ver = 10`，`GVC = 10`）。
     - 只读事务 $T_R$ 开始（TL2 中记录 `rv = 10`），执行 `a = stm_read(&x)`，读到 `a = 5`。
     - 写事务 $T_W$ 执行 `stm_write(&x, 8); stm_write(&y, -8);` 并成功提交——主存更新为 `x = 8, y = -8`，`GVC` 增至 `11`，`Orec[h(x)]` 与 `Orec[h(y)]` 版本均更新为 `11`。
     - 此时若无 Opacity 校验，$T_R$ 继续执行 `b = stm_read(&y)` 读到 `b = -8`，接着计算 `a + b = 5 + (-8) = -3`（注：若改为 `int z = 100 / (a + b + 3)` 或设 $T_W$ 写为 `x = 0, y = 0` 使 `a = 5, b = 0`，或初始 `x = 1, y = -1`、$T_W$ 改 `x = 2, y = -2` 则 `a + b = -1`，具体令代码为 `if (a + b != 0) abort_panic()` 或 `100 / (a + b + 1)` 即立刻触发除零 `SIGFPE`！若严格针对 `100 / (a + b)`：只需让不变量为 `x + y != 0`，初始 `x = 1, y = 1`，写事务更新为 `x = -1, y = -1`，则 $T_R$ 读到旧 `x = 1` 与新 `y = -1`，立即算出 `a + b = 0` 触发 `100 / 0` 除零崩溃！）。
   - **TL2 拦截点**：在 $T_R$ 调用 `stm_read(&y)` 时，TL2 检查 `Orec[h(y)].ver` 为 `11`，满足 `11 > rv (10)`，因此 `stm_read(&y)` **当场中止并长跳转（`longjmp`）重启 $T_R$**，永远不会把不一致的 `b` 返回给除法指令。
{% enddetails %}

{% details 自测题 3：定量工程计算——Eager vs. Lazy 中止盈亏平衡与 64B 缓存行伪冲突率 %}
**题目**：
1. **版本管理盈亏平衡推导**：某事务平均包含 $W = 20$ 次内存写操作，冲突中止概率为 $p$。
   - **Eager Versioning（Undo-Log）**：每次写操作需多花 $c_{\text{log}} = 4$ 周期记录 Undo Log；提交开销 $C_{\text{commit}}^E = 10$ 周期；一旦中止，回放 Undo Log 需耗费 $C_{\text{abort}}^E = 8W$ 周期（假设冲突平均发生在事务执行到一半时，已写入 $W/2$ 项，即回放开销 $4W$ 周期）。
   - **Lazy Versioning（Write-Buffer）**：每次写操作写入私有缓冲需 $c_{\text{buf}} = 3$ 周期（且忽略写缓冲对读的少量查表额外开销）；提交时需将全部 $W$ 项刷回主存，耗费 $C_{\text{commit}}^L = 10 + 6W$ 周期；中止时清空缓冲仅需 $C_{\text{abort}}^L = 5$ 周期。
   - 忽略事务内纯计算时间（设单次成功提交的期望重试次数为 $\frac{1}{1-p}$，即期望中止次数为 $\frac{p}{1-p}$），求 **Eager 与 Lazy 单次成功提交的期望额外版本管理开销**，并计算当 $p$ 超过多少时 Lazy Versioning 更具优势？
2. **64B 缓存行伪冲突概率估算**：在一个连续分配的 `int64_t counters[N]` 数组（共 $N = 1024$ 个 8 字节计数器，紧密排列且 64 字节对齐）上，两个并发 HTM 事务各自独立均匀随机挑选一个索引进行自增。求：
   - 字粒度下的**真实冲突概率** $P_{\text{true}}$；
   - 64B 缓存行粒度下的**总冲突概率** $P_{\text{CL}}$ 与**纯伪冲突概率** $P_{\text{false}}$（即硬件中止中有多少比例是“冤枉”的？）。

---

**完整解答**：

1. **Eager vs. Lazy 版本管理期望开销推导**：
   对于任意一次最终成功的事务，平均经历 $\frac{p}{1-p}$ 次中止（每次平均执行一半写操作即 $W/2$ 次）以及 $1$ 次完整成功执行（执行全部 $W$ 次写操作并提交）：
   - **Eager Versioning 期望版本管理开销** $E[\text{Cost}_E]$：
     - 每次中止开销（半程记日志 + 回放日志）：$\frac{W}{2}\cdot c_{\text{log}} + 4W = 2W + 4W = 6W$；
     - 成功那一次开销（全程记日志 + 提交）：$W \cdot c_{\text{log}} + 10 = 4W + 10$；
     - 代入 $W = 20$：
     $$E[\text{Cost}_E] = \frac{p}{1-p}(6W) + (4W + 10) = 120\frac{p}{1-p} + 90$$
   - **Lazy Versioning 期望版本管理开销** $E[\text{Cost}_L]$：
     - 每次中止开销（半程写缓冲 + 清空缓冲）：$\frac{W}{2}\cdot c_{\text{buf}} + 5 = 1.5W + 5$；
     - 成功那一次开销（全程写缓冲 + 刷回主存）：$W \cdot c_{\text{buf}} + (10 + 6W) = 9W + 10$；
     - 代入 $W = 20$：
     $$E[\text{Cost}_L] = \frac{p}{1-p}(1.5W + 5) + (9W + 10) = 35\frac{p}{1-p} + 190$$
   - **盈亏平衡点求解**（令 $E[\text{Cost}_L] < E[\text{Cost}_E]$）：
     $$35\frac{p}{1-p} + 190 < 120\frac{p}{1-p} + 90 \implies 100 < 85\frac{p}{1-p} \implies \frac{p}{1-p} > \frac{20}{17} \approx 1.176$$
     $$p > \frac{20}{37} \approx 54.1\%$$
   - **工程结论**：在**低冲突负载**下，Eager Versioning 凭借快速 Commit 胜出；当冲突率较高（或写入日志与回放代价高于提交刷写代价时），Lazy Versioning 凭借 $O(1)$ 极速 Abort 显著反超。

2. **64B 缓存行伪冲突定量分析**：
   - 每个 `int64_t` 占 $8\text{ B}$，每条 $64\text{ B}$ 缓存行可容纳 $64 / 8 = 8$ 个连续计数器。因此 $N = 1024$ 个元素恰好分布在 $1024 / 8 = 128$ 条缓存行中。
   - **真实字级冲突概率**：两事务抽中完全相同索引的概率为：
     $$P_{\text{true}} = \frac{1}{1024} \approx 0.098\%$$
   - **64B 缓存行级总冲突概率**：两事务落入同一条缓存行（含 8 个槽位）的概率为：
     $$P_{\text{CL}} = \frac{8}{1024} = \frac{1}{128} \approx 0.781\%$$
   - **纯伪冲突概率与误报占比**：
     $$P_{\text{false}} = P_{\text{CL}} - P_{\text{true}} = \frac{7}{1024} \approx 0.684\%$$
     $$\frac{P_{\text{false}}}{P_{\text{CL}}} = \frac{7}{8} = 87.5\%$$
   - **工程结论**：在不做缓存行对齐填充的情况下，HTM 触发的冲突中止中有高达 **$87.5\%$ 是由缓存行粒度引入的纯伪冲突**！因此对高并发热点计数数组，必须采用 `alignas(64)` 填充（将 $P_{\text{false}}$ 压至 $0$）。
{% enddetails %}
