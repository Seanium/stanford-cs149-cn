本讲对应 Stanford CS149 Fall 2025 Lecture 18（**Transactional Memory Part II + Course Wrap Up**，共 62 页幻灯片），由两大部分构成：前半部分（Slides 01–50）承接[第 17 讲：事务内存（一）](../lec17-transactions/)，从事务内存的核心语义与承诺出发，系统剖析事务内存实现的两大设计维度（数据版本管理策略与冲突检测策略），深入讲解软件事务内存（STM）的编译器插桩、运行时数据结构、Intel McRT STM 时间戳算法、分解式屏障编译器优化及其单线程开销瓶颈，进而过渡到硬件事务内存（HTM）如何复用高速缓存与缓存一致性协议实现高速版本管理与冲突检测，并通过逐指令微架构追踪、Stanford TCC 多核调度实例以及 Intel Haswell 架构受限事务内存（RTM）展示真实硬件落地的工程权衡；后半部分（Slides 51–62）进行 **CS149 全课总复盘**（Course Wrap Up），从并行化与专用化并进的硬件演进趋势、现代软件与峰值算力之间的巨大效率鸿沟出发，高度凝练全学期跨越六大硬件尺度的核心工程命题与并行编程抽象，并展望后续进阶课程与斯坦福并行计算科研的参与路径。

---

## 一、事务内存语义回顾与实现设计空间（Slides 01–12）

### Slide 01 · 第 18 讲：事务内存（二）与全课总结

![Slide 01：Lecture 18 课程封面——Transactional Memory Part II + Course Wrap Up](/assets/slides/lec18/slide-01.jpg)

- **课程讲次**：第 18 讲（Lecture 18）——**事务内存（第二部分）与全课总结**（Transactional Memory Part II + Course Wrap Up）。
- **课程信息**：并行计算（Parallel Computing），Stanford CS149, Fall 2025。

---

### Slide 02 · 事务内存（TM）核心语义回顾

![Slide 02：Transactional Memory (TM) Review——内存事务的原子性、隔离性与可串行化语义](/assets/slides/lec18/slide-02.jpg)

本页回顾上一讲引入的**事务内存**（Transactional Memory, TM）基本概念与语义保证：

- **内存事务**（Memory transaction）：
  - 一段具备**原子性**（atomic）与**隔离性**（isolated）的内存访问序列；
  - 其思想直接源自**数据库事务**（database transactions）。
- **原子性**（Atomicity，全有或全无 / all or nothing）：
  - 当事务**提交**（commit）时，事务内的所有内存写操作在逻辑上**一次性同时生效**（take effect at once）；
  - 当事务**中止**（abort）时，事务内的所有写操作均表现为完全未发生（none of the writes appear to take effect，仿佛该事务从未执行过）。
- **隔离性**（Isolation）：
  - 在事务正式提交之前，任何其他处理器都无法观察到该事务的写入结果。
- **可串行化**（Serializability）：
  - 所有并发执行的事务在外部效果上等价于按照**某一个全局单一串行顺序**（a single serial order）依次提交；
  - 但是，事务语义本身**并不保证**具体的提交先后顺序。

---

### Slide 03 · 事务内存的核心优势与承诺

![Slide 03：Advantages (promise) of transactional memory——易用性、高性能、故障原子性与可组合性](/assets/slides/lec18/slide-03.jpg)

事务内存之所以在并发编程领域极具吸引力，源于其所承诺的四大核心优势：

1. **简单易用的同步构造**（Easy to use synchronization construct）：
   - 程序员很难通过手工编写获得完全正确的并发同步代码；
   - 使用事务时，程序员只需**声明**需要原子性的代码区域，由底层系统负责高效实现；
   - 核心主张：事务的使用简便程度堪比**粗粒度锁**（coarse-grain locks）。
2. **性能常能媲美细粒度锁**（Often performs as well as fine-grained locks）：
   - 自动提供**读-读并发**（read-read concurrency）以及无冲突数据上的细粒度并发；
   - **性能可移植性**（Performance portability）：针对 4 颗 CPU 精心调优的加锁方案，未必是 64 颗 CPU 上的最优方案，而事务系统可自动适配底层并行规模；
   - **开发效率论点**（Productivity argument）：对事务内存的系统级支持有望以 **10% 的开发时间**，换取专家手写细粒度锁 **90% 的性能收益**。
3. **故障原子性与恢复**（Failure atomicity and recovery）：
   - 线程发生故障异常退出时，不会遗留未释放的锁（no lost locks）；
   - 故障恢复天然等价于“**事务中止 + 重启**”（transaction abort + restart）。
4. **可组合性**（Composability）：
   - 支持多个独立软件模块之间安全且可扩展的组合，避免传统锁机制因嵌套加锁顺序不一致而破坏模块化或引发死锁。

---

### Slide 04 · 章节过渡：实现事务内存

![Slide 04：Implementing transactional memory 章节过渡页](/assets/slides/lec18/slide-04.jpg)

- 本页为章节过渡页：**实现事务内存**（Implementing transactional memory）。接下来系统剖析如何在软件与硬件层面实现前文定义的原子性、隔离性与可串行化语义。

---

### Slide 05 · TM 实现基础：两大核心决策

![Slide 05：TM implementation basics——数据版本管理策略与冲突检测策略](/assets/slides/lec18/slide-05.jpg)

- 任何事务内存系统都必须同时提供**原子性**与**隔离性**，并且在此前提下**尽可能维持高并发度**（maintaining concurrency as much as possible）。
- 所有 TM 实现架构都围绕**两个核心实现问题**展开：
  1. **数据版本管理策略**（Data versioning policy）：系统如何为并发事务同时管理**未提交（新）版本**（uncommitted / new）与**此前已提交（旧）版本**（previously committed / old）的数据？
  2. **冲突检测策略**（Conflict detection policy）：系统在**何时、以何种方式**判定两个并发事务之间发生了冲突？

---

### Slide 06 · 数据版本管理策略：激进 vs. 延迟

![Slide 06：Data Versioning Policy——激进版本管理（基于撤销日志）与延迟版本管理（基于写缓冲区）](/assets/slides/lec18/slide-06.jpg)

为并发事务管理未提交（新）版本与已提交（旧）版本数据，共有两种基础策略：

1. **激进版本管理**（Eager versioning，基于撤销日志 / undo-log based）：
   - 事务执行写操作时直接将新值原地写入内存，同时将覆盖前的旧值记入**撤销日志**（undo log）。若事务提交，新值已在原地（提交极快）；若事务中止，则需回放撤销日志逐一还原旧值（中止较慢）。
2. **延迟版本管理**（Lazy versioning，基于写缓冲区 / write-buffer based）：
   - 事务执行写操作时将新值暂存于私有的**写缓冲区**（write buffer）中，主存仍保持已提交的旧值。若事务中止，只需直接丢弃写缓冲区（中止极快）；若事务提交，则需将写缓冲区的新值刷写生效（提交较慢，且事务内后续读操作需检查自身写缓冲区）。

---

### Slide 07 · 冲突检测与读写集追踪

![Slide 07：Conflict Detection——读写冲突、写写冲突以及读集与写集追踪](/assets/slides/lec18/slide-07.jpg)

事务内存系统必须检测并妥善处理并发事务之间的两类数据冲突：

- **读-写冲突**（Read-write conflict）：事务 $A$ 读取了内存地址 $X$，而地址 $X$ 已被尚未提交的在途（pending）事务 $B$ 写入（对称地，写-读冲突亦然）。
- **写-写冲突**（Write-write conflict）：在途事务 $A$ 与在途事务 $B$ 同时对同一地址 $X$ 执行了写操作。

为了判定冲突，系统必须追踪每个事务的**读集**（read set）与**写集**（write set）：

- **读集**（Read-set）：事务执行期间读取过的所有内存地址集合；
- **写集**（Write-set）：事务执行期间写入过的所有内存地址集合。

---

### Slide 08 · 悲观冲突检测

![Slide 08：Pessimistic Detection——在 Load/Store 期间立即检查冲突与争用管理器](/assets/slides/lec18/slide-08.jpg)

- **核心机制**：在执行 Load 或 Store 指令期间**立即检查冲突**（check for conflicts immediately during loads or stores）。
- **设计哲学**：“我怀疑冲突很可能会发生，因此每次内存操作之后都先检查一遍是否已经产生冲突……既然最终注定要回滚，不如现在就回滚，免得白白浪费后续工作。”
- **争用管理器**（Contention manager）：当检测到冲突时，由争用管理器决定让冲突事务**停顿等待**（stall）还是**中止**（abort），并可通过多种策略优化常见执行路径，使常见情况尽可能快地完成（handle common case fast）。

---

### Slide 09 · 悲观冲突检测执行示例（Case 1–Case 4）

![Slide 09：Pessimistic Detection Examples——激进写者优先争用管理器下的四组并发时序图](/assets/slides/lec18/slide-09.jpg)

幻灯片上方注明前提假设：**图示假设写操作采用“激进”（aggressive）争用管理器——写者胜出，其他冲突事务中止**（writer wins, so other transactions abort）。下方四组时序图纵轴 `Time` 自上而下推进，蓝色竖条代表事务 `T0`，绿色竖条代表事务 `T1`，灰色箭头表示每次访存后的即时 `check` 冲突检查：

| 案例 | 并发操作序列（`T0` vs. `T1`） | 底部结论标注 | 详细执行时序解析 |
| :---: | :--- | :--- | :--- |
| **Case 1** | `T0`: `rd A`, `wr C`；`T1`: `wr B` | **Success**（成功） | `T0` 读 `A` 并 `check` 通过；`T1` 写 `B` 并 `check` 通过；`T0` 写 `C` 并 `check` 通过。访问地址完全不相交，最后 `T0` 与 `T1` 均顺利 `commit`。 |
| **Case 2** | `T0`: `wr A`；`T1`: `rd A` | **Early detect (and stall)**（早期检测并停顿） | `T0` 先执行 `wr A` 并 `check` 通过；随后 `T1` 执行 `rd A` 并 `check`，立即检测到 `A` 正被 `T0` 写入，争用管理器令 `T1` 虚线 **stall** 停顿等待；待 `T0` 完成 `commit` 后，`T1` 恢复执行并顺利 `commit`。 |
| **Case 3** | `T0`: `rd A`；`T1`: `wr A` | **Abort**（中止） | `T0` 先执行 `rd A` 并 `check` 通过；随后 `T1` 执行 `wr A` 并 `check`。按照“写者胜出”的激进策略，已读 `A` 的 `T0` 被迫中止（红虚线）并 **restart**；`T0` 重启后再次 `rd A` 并 `check`，此时 `T1` 仍持有 `A` 的写权限，触发与 Case 2 相同的 **stall (case 2)**；待 `T1` 提交后，`T0` 恢复并最终 `commit`。 |
| **Case 4** | `T0`: `wr A`；`T1`: `wr A` | **No progress (question: how to avoid livelock?)**（无进展：如何避免活锁？） | `T0` 写 `A` 并 `check`；随后 `T1` 写 `A` 并 `check`，按“写者胜出”迫使 `T0` 中止并 **restart**；`T0` 重启后立即写 `A` 并 `check`，又反过来迫使 `T1` 中止并 **restart**；`T1` 重启后再写 `A` 再次中止 `T0`……双方陷入互相踢出的**活锁**（livelock）。课堂思考：**如何避免活锁？**（工程上常采用指数退避 / 随机延迟，或为较老事务赋予更高时间戳优先级。） |

---

### Slide 10 · 乐观冲突检测

![Slide 10：Optimistic detection——推迟至提交时刻检测冲突并优先保障提交者](/assets/slides/lec18/slide-10.jpg)

- **核心机制**：将冲突检测推迟到事务**尝试提交的时刻**（when a transaction attempts to commit）。
- **设计直觉**：“先怀抱最好的期望，等事务真正尝试提交时再一并理清所有冲突。”（Let’s hope for the best and sort out all the conflicts only when the transaction tries to commit.）
- **冲突裁决原则**：一旦发生冲突，**优先保障正在提交的事务成功**（give priority to committing transaction）；与之冲突的其他在途事务将在稍后被中止。

---

### Slide 11 · 乐观冲突检测执行示例（Case 1–Case 4）

![Slide 11：Optimistic Detection Examples——乐观冲突检测下四组并发场景与前向进展保障](/assets/slides/lec18/slide-11.jpg)

本页将与 Slide 09 对应的四类并发场景置于**乐观冲突检测**下进行对比（`Time` 自上而下，仅在 `commit` 时发送灰色 `check` 箭线）：

| 案例 | 并发操作序列（`T0` vs. `T1`） | 底部结论标注 | 详细执行时序解析与悲观方案对比 |
| :---: | :--- | :--- | :--- |
| **Case 1** | `T0`: `rd A`, `wr C`；`T1`: `wr B` | **Success**（成功） | 执行期间不做检查；`T1` 先到达 `commit` 并向 `T0` 发出 `check` 无冲突，提交成功；随后 `T0` 到达 `commit` 并 `check` 无冲突，提交成功。 |
| **Case 2** | `T0`: `wr A`；`T1`: `rd A` | **Abort**（中止） | `T0` 与 `T1` 在执行期间分别执行 `wr A` 与 `rd A` 且不阻塞；当 `T0` 先抵达 `commit` 并发出 `check` 时，发现 `T1` 读了 `A`。由于**提交者优先**，`T0` 提交成功，而 `T1` 被中止并 **restart**，重启后重新 `rd A` 并在 `commit` 时 `check` 通过。 |
| **Case 3** | `T0`: `rd A`；`T1`: `wr A` | **Success**（成功） | `T0` 执行 `rd A` 后抢先于 `T1` 完成 `commit`（此时 `T1` 的 `wr A` 尚未提交，故 `T0` 的 `check` 无冲突）；随后 `T1` 抵达 `commit` 时 `T0` 已退出，`T1` 同样 `check` 通过并提交。两者等价于串行顺序 `T0 → T1`，**零中止**（显著优于悲观检测 Case 3 中 `T0` 被迫中止）。 |
| **Case 4** | `T0`: `rd A, wr A`；`T1`: `rd A, wr A` | **Forward progress**（前向进展） | 双方同时读写 `A`；率先到达 `commit` 的 `T1` 在提交优先原则下**必然成功提交**，其 `check` 迫使 `T0` 中止并 **restart**；随后 `T0` 重跑 `rd A, wr A` 并顺利 `commit`。每次竞争至少有一个事务完成提交，从而**天然消除活锁、保障前向进展**。 |

---

### Slide 12 · TM 实现设计空间与代表系统

![Slide 12：TM implementation space (examples)——软硬件事务内存经典系统设计矩阵](/assets/slides/lec18/slide-12.jpg)

将数据版本管理策略与冲突检测策略正交组合，学术界与工业界提出了多种经典的软硬件事务内存实现：

| 系统类别 | 数据版本管理 | 冲突检测策略 | 代表系统 |
| :--- | :--- | :--- | :--- |
| **软件 TM 系统**（STM） | Lazy（延迟） | Optimistic（读 / 写均乐观） | **Sun TL2** |
| **软件 TM 系统**（STM） | Lazy（延迟） | Optimistic（读）/ Pessimistic（写） | **MS OSTM** |
| **软件 TM 系统**（STM） | Eager（激进） | Optimistic（读）/ Pessimistic（写） | **Intel STM** |
| **软件 TM 系统**（STM） | Eager（激进） | Pessimistic（读 / 写均悲观） | **Intel STM** |
| **硬件 TM 系统**（HTM） | Lazy（延迟） | Optimistic（乐观） | **Stanford TCC** |
| **硬件 TM 系统**（HTM） | Lazy（延迟） | Pessimistic（悲观） | **MIT LTM**、**Intel VTM** |
| **硬件 TM 系统**（HTM） | Eager（激进） | Pessimistic（悲观） | **Wisconsin LogTM**（最容易与传统缓存一致性协议协同） |

- **开放问题**（Open question）：究竟哪种策略组合是“最优设计”至今仍是开放问题——硬件（HW）、软件（SW）与混合（Hybrid）系统受限于不同成本模型，各自的最优解往往并不相同。

---

## 二、软件事务内存（STM）架构、算法与编译器优化（Slides 13–30）

### Slide 13 · 软件事务内存（STM）与编译器插桩

![Slide 13：Software Transactional Memory——编译器将 atomic 代码块改写为软件屏障调用](/assets/slides/lec18/slide-13.jpg)

在**软件事务内存**（Software Transactional Memory, STM）中，编译器将程序员书写的 `atomic { ... }` 事务块自动转换为一系列 STM 运行时函数调用（图中左侧源代码经黑色粗箭头转换为右侧插桩代码）：

```c
// 原始事务代码                        // 编译器插桩后的 STM 代码
atomic {                                tmTxnBegin()
    a.x = t1                            tmWr(&a.x, t1)
    a.y = t2                            tmWr(&a.y, t2)
    if (a.z == 0) {                     if (tmRd(&a.z) != 0) {   // 注：原讲义右侧条件笔误写作 != 0
        a.x = 0                             tmWr(&a.x, 0);
        a.z = t3                            tmWr(&a.z, t3)
    }                                   }
}                                       tmTxnCommit()
```

- **软件屏障**（Software barriers，即 STM 函数调用）用于承担全部事务记账工作（TM bookkeeping）：
  - 涵盖版本管理（versioning）、读/写集追踪（read/write-set tracking）、提交（commit）等；
  - 底层借助锁（locks）、时间戳（timestamps）、数据拷贝（data copying）等机制实现。
- **需要函数克隆或动态翻译**（Requires function cloning or dynamic translation）：
  - 当同一个函数既可能在事务内部被调用、也可能在事务外部被调用时，必须为其维护带屏障插桩的事务版与无插桩的普通版，或在运行时动态翻译。

---

### Slide 14 · STM 运行时核心数据结构

![Slide 14：STM Runtime Data Structures——每线程事务描述符与每数据事务记录](/assets/slides/lec18/slide-14.jpg)

STM 运行时系统围绕两类核心数据结构组织状态：

1. **事务描述符**（Transaction descriptor，每线程私有一份 / per-thread）：
   - 用于驱动冲突检测、提交与中止等运行时控制逻辑；
   - 内部包含该线程当前事务的**读集**（read set）、**写集**（write set），以及**撤销日志**（undo log）或**写缓冲区**（write buffer）。
2. **事务记录**（Transaction record，每数据项对应一份 / per data）：
   - 一个指针大小（pointer-sized）的元数据记录，用于守护共享数据并追踪其事务状态：
     - **共享态**（Shared）：允许多个读者同时访问，使用**版本号**（version number）或共享读锁（shared reader lock）表示；
     - **独占态**（Exclusive）：仅允许单个写者访问，使用指向拥有者事务描述符的**写锁**（writer lock that points to owner）表示。
   - **顺带一提**（BTW）：这种“多读者共享 / 单写者独占”的状态管理方式，与**硬件缓存一致性**（HW cache coherence）的工作原理完全一致。

---

### Slide 15 · 将数据映射到事务记录（TxR）

![Slide 15：Mapping Data to Transaction Records——Java/C# 对象嵌入与全局哈希映射 vs C/C++ 地址哈希表](/assets/slides/lec18/slide-15.jpg)

**每一个数据项都必须关联一个事务记录**（Every data item has an associated transaction record, `TxR`）。幻灯片对比了托管语言与非托管语言的典型映射方案：

- **Java / C#**（以 `class Foo { int x; int y; }` 为例，两种方案二选一）：
  1. **直接嵌入每个对象**（Embed in each object）：对象内存布局为 `[vtbl | TxR | x | y]`，紧邻虚函数表指针 `vtbl` 内嵌一个 `TxR` 字段（对象级粒度）；
  2. **将字段或数组元素哈希映射到全局表**（Hash fields or array elements to global table）：对象内存布局为 `[vtbl | hash | x | y]`，通过哈希函数 `f(obj.hash, field.index)` 将不同字段（如 `x`、`y`）分别映射到全局事务记录表 `[TxR1, TxR2, ..., TxRn]` 中的不同表项。
- **C / C++**（以 `struct Foo { int x; int y; }` 为例）：
  - 结构体内存布局固定为 `[x | y]`（不能随意插入额外对象头字段），因此采用**基于内存地址的哈希映射进入全局表**（Address-based hash into global table），以**缓存行粒度或字粒度**（Cache-line or word granularity）将地址映射到全局表 `[TxR1, TxR2, ..., TxRn]`。
- **课堂思考**（What’s the tradeoff?）：内嵌对象头无需哈希计算且无哈希碰撞，但会增大每个对象的内存开销并受限于对象粒度；全局哈希表不改变数据结构布局、可控制总元数据容量并支持细粒度并发，但每次访问多一次哈希寻址，且哈希冲突会引入额外的伪冲突。

---

### Slide 16 · 冲突检测粒度权衡

![Slide 16：Conflict Detection Granularity——对象粒度、字段/字粒度、缓存行粒度与按类型混用策略](/assets/slides/lec18/slide-16.jpg)

幻灯片右侧深灰框给出对照场景：`Txn 1` 执行 `a.x = ...; a.y = ...`，而并发事务 `Txn 2` 仅执行 `... = ... a.z ...`（读写同一对象 `a` 的不同字段）。不同冲突检测粒度的权衡如下：

| 冲突检测粒度 | 核心优势 | 局限与典型表现 |
| :--- | :--- | :--- |
| **对象粒度**（Object granularity） | 映射操作开销低；为编译器暴露更多优化机会 | 容易引发**伪冲突**（False conflicts，例如右侧 `Txn 1` 与 `Txn 2` 访问对象 `a` 的不同字段却被误判为冲突） |
| **元素 / 字段粒度（字粒度）**（Element/field granularity, word） | 减少伪冲突；提升并发度（例如右侧 `Txn 1` 与 `Txn 2` 可真正并发执行） | 时间与空间开销显著增加（increased overhead in time/space） |
| **缓存行粒度（多字）**（Cache line granularity, multiple words） | 与硬件 TM（HTM）的检测粒度天然匹配；降低事务记录的存储开销 | 程序员与编译器均难以静态分析不同字段是否落在同一缓存行 |
| **按类型混合搭配**（Mix & match per type basis） | 兼顾内存开销与并发度 | 例如：对数组采用**元素级**（element-level）粒度，对非数组对象采用**对象级**（object-level）粒度 |

---

### Slide 17 · 典型 STM 算法：Intel McRT STM

![Slide 17：An Example STM Algorithm——Intel McRT STM 的时间戳机制与 32 位事务记录位布局](/assets/slides/lec18/slide-17.jpg)

本页以经典工业级研究系统 **Intel McRT STM**（发表于 PPoPP’06、PLDI’06、CGO’07）为例，剖析 STM 的具体算法设计：

- **总体策略组合**：**激进版本管理**（Eager versioning）、**乐观读**（optimistic reads）、**悲观写**（pessimistic writes）。
- **基于时间戳的版本追踪**（Based on timestamp for version tracking）：
  - **全局时间戳**（Global timestamp）：每当一个执行过写操作的事务（writing xaction）提交时递增；
  - **每事务局部时间戳**（Local timestamp per xaction）：记录该事务最近一次验证通过时的全局时间戳值。
- **32 位事务记录**（Transaction record, 32-bit）位编码：
  - **最低有效位**（LS bit）：`0` 表示处于写锁定状态（writer-locked），`1` 表示未加锁（not locked）；
  - **其余高位**（MS bits）：
    - 未加锁时：存放该数据最近一次提交的**时间戳（版本号）**（timestamp / version number of last commit）；
    - 已加锁时：存放指向锁拥有者事务描述符的**指针**（pointer to owner xaction，由于描述符地址按字对齐，指针最低位天然为 `0`）。

---

### Slide 18 · STM 核心操作：乐观读与悲观写

![Slide 18：STM Operations——STM 乐观读与 STM 悲观写的详细步骤](/assets/slides/lec18/slide-18.jpg)

在 Intel McRT STM 协议下，事务内每一次读与写分别按以下流程执行：

1. **STM 读操作**（`STM read`，乐观）：
   - 直接读取目标内存位置的值（因为采用激进版本管理，最新提交值位于原地）；
   - **验证所读数据**（Validate read data）：
     - 检查该数据的事务记录是否**未加锁**，且 `数据版本号 <= 局部时间戳`（$\text{data version} \le \text{local timestamp}$）；
     - 若不满足条件，则触发**全读集一致性验证**（validate all data in read set for consistency）；
   - 将该数据项插入当前事务的读集（read set）；
   - 返回读取到的值。
2. **STM 写操作**（`STM write`，悲观）：
   - **验证数据**：检查该数据是否未加锁且 $\text{data version} \le \text{local timestamp}$；
   - **获取写锁**（Acquire lock）；
   - 将该数据项插入写集（write set）；
   - 创建一条**撤销日志表项**（undo log entry），保存覆写前的旧值；
   - 将新数据**原地写入内存**（Write data in place, eager）。

---

### Slide 19 · STM 核心操作（续）：读集验证与提交

![Slide 19：STM Operations (cont)——读集验证与 STM 提交的原子递增步长 2](/assets/slides/lec18/slide-19.jpg)

1. **读集验证**（Read-set validation）：
   - 读取当前的全局时间戳（Get global timestamp）；
   - 遍历读集中的每一项：
     - 若该项已被其他事务加锁（locked by other），或者 $\text{data version} > \text{local timestamp}$，立即**中止**（abort）；
   - 若全部校验通过，将本事务的局部时间戳更新为第一步获取到的全局时间戳。
2. **STM 提交**（`STM commit`）：
   - 将全局时间戳**原子递增 2**（因为最低有效位 `LSb` 被用作写锁标志位，每次加 2 可保持未锁状态版本号的最低位恒为 `1`）；
   - 若递增前的旧全局时间戳满足 $\text{old global timestamp} > \text{local timestamp}$，说明期间存在其他已提交的写事务，需再次执行**读集验证**以检查最近提交的事务是否与本事务读集冲突；
   - 遍历写集中的每一项：释放写锁，并将其版本号更新为本次提交获得的全局时间戳。

---

### Slide 20 · STM 执行示例：并发对象复制与一致性要求

![Slide 20：STM Example——并发事务 X1 复制 foo 到 bar 与 X2 读取 bar 的一致性要求](/assets/slides/lec18/slide-20.jpg)

考虑内存中两个对象：`foo`（版本号 `3`，头部 `hdr`，字段 `x = 9, y = 7`）与 `bar`（版本号 `5`，头部 `hdr`，字段 `x = 0, y = 0`）。两个并发事务 `X1` 与 `X2` 如下：

```c
// 事务 X1                              // 事务 X2
atomic {                                atomic {
    t = foo.x;                              t1 = bar.x;
    bar.x = t;                              t2 = bar.y;
    t = foo.y;                          }
    bar.y = t;
}
```

- **语义目标**：
  - `X1` 将对象 `foo` 完整复制到对象 `bar`；
  - `X2` 看到的 `bar` 只能是复制前的 `[0, 0]` 或复制后的 `[9, 7]`，绝不能观测到半更新的撕裂状态（`[9, 0]` 或 `[0, 7]`）。

---

### Slide 21 · STM 执行示例追踪：交错执行与中止机制

![Slide 21：STM Example——X1 与 X2 在每对象时间戳变体下的交错追踪与 X2 中止](/assets/slides/lec18/slide-21.jpg)

本页在幻灯片底部方框特别说明了简化的追踪模型：**无局部或全局时间戳，每个对象各自维护一个时间戳**（No local or global time stamps; Each object has a time stamp）。图中清晰展示了 `X1` 与 `X2` 并发交错直至 `X1` 绿色星标 `Commit`、`X2` 红色星标 `Abort` 的全过程：

1. **初始读取与交错**：
   - `X1` 执行 `t = foo.x`（读到 `9`），读集记入 `<foo, 3>`；
   - 与此同时，`X2` 先行执行 `t1 = bar.x`（读到旧值 `0`），读集记入 `<bar, 5>`。
2. **`X1` 悲观加锁写 `bar.x`，`X2` 被迫等待**：
   - `X1` 执行 `bar.x = t`：将 `bar` 的事务记录由版本号 `5` 置为写锁 `X1`（写集记入 `<bar, 5>`），在撤销日志记录 `Undo <bar.x, 0>`，并将 `bar.x` 原地改写为 `9`；
   - 此时 `X2` 试图执行 `t2 = bar.y`，发现 `bar` 正被 `X1` 持有写锁，于是 **`X2 waits`**（图中三行水平箭头表示 `X2` 在此处等待）。
3. **`X1` 完成写入并提交**：
   - `X1` 读取 `t = foo.y`（读集再记 `<foo, 3>`，确认 `foo` 版本未变），执行 `bar.y = t`（记入 `Undo <bar.y, 0>` 并原地写入 `y = 7`）；
   - `X1` 抵达结尾执行 **`Commit`**（绿色爆炸星标）：释放 `bar` 的写锁，并将 `bar` 的对象版本号由 `5` 递增为 **`7`**（此时 `bar` 状态为 `x = 9, y = 7`，版本 `7`）。
4. **`X2` 恢复读取并检测版本冲突而中止**：
   - `X1` 提交释放锁后，`X2` 解除等待继续读取 `bar.y`，但此时读到的 `bar` 版本号为 **`<bar, 7>`**；
   - 与 `X2` 读集中此前记录的 `<bar, 5>` 发生版本不一致，STM 立即触发 **`Abort`**（红色爆炸星标），迫使 `X2` 中止重跑，彻底杜绝读出 `[0, 7]` 撕裂结果。

---

### Slide 22 · TM 实现阶段小结（一）

![Slide 22：TM Implementation Summary 1——TM 核心维度与 STM 基础组件阶段小结](/assets/slides/lec18/slide-22.jpg)

本页对前半段 TM 实现基础与 STM 机制进行阶段性总结：

- **TM 实现三大维度**（TM implementation）：
  - **数据版本管理**（Data versioning）：激进（eager）或延迟（lazy）；
  - **冲突检测**（Conflict detection）：乐观（optimistic）或悲观（pessimistic）；
  - **检测粒度**（Granularity）：对象（object）、字（word）、缓存行（cache-line）等。
- **软件 TM 系统**（Software TM systems）：
  - 编译器自动插入用于版本管理与冲突检测的运行时代码；
  - 注：**STM 屏障 = 编译器插桩代码**（STM barrier = instrumentation code）；
  - 两类基础数据结构：
    - 每线程一份的**事务描述符**（Transactional descriptor，含状态、读/写集等）；
    - 每数据项一份的**事务记录**（Transactional record，含锁状态 / 版本号）。

---

### Slide 23 · STM 系统面临的四大挑战

![Slide 23：Challenges for STM Systems——软件屏障开销、函数克隆、争用管理与强弱原子性内存模型](/assets/slides/lec18/slide-23.jpg)

纯软件实现的 STM 系统在工程实践中面临四大核心挑战：

1. **软件屏障开销**（Overhead of software barriers）：每次事务内读写都引入额外函数调用与元数据操作，拖累单线程与多线程性能。
2. **函数克隆**（Function cloning）：跨越事务边界复用的函数必须克隆多份版本，推高代码体积与指令缓存压力。
3. **鲁棒的争用管理**（Robust contention management）：在高冲突场景下防止活锁、饥饿与性能雪崩。
4. **内存模型抉择：强原子性 vs. 弱原子性**（Memory model: strong vs. weak atomicity）：弱原子性仅保证事务与事务之间的隔离，而强原子性还要求事务与普通非事务访存之间彼此隔离，后者在纯软件 STM 中需要连普通代码一并插桩，代价极高。

---

### Slide 24 · 优化软件事务：整体式屏障的局限

![Slide 24：Optimizing Software Transactions——整体式屏障向编译器隐藏了冗余的日志记录与加锁操作](/assets/slides/lec18/slide-24.jpg)

```c
// 原始事务代码                        // 整体式屏障（Monolithic barriers）
atomic {                                tmTxnBegin()
    a.x = t1                            tmWr(&a.x, t1)
    a.y = t2                            tmWr(&a.y, t2)
    if (a.z == 0) {                     if (tmRd(&a.z) != 0) {   // 注：原讲义右侧条件笔误写作 != 0
        a.x = 0                             tmWr(&a.x, 0);
        a.z = t3                            tmWr(&a.z, t3)
    }                                   }
}                                       tmTxnCommit()
```

- **核心瓶颈**：**整体式屏障将冗余的日志记录与加锁操作向编译器隐藏了起来**（Monolithic barriers hide redundant logging & locking from the compiler）。由于 `tmWr` 与 `tmRd` 是不透明的运行时黑盒调用，即便同一对象 `a` 被反复加锁、同一字段 `a.x` 被重复写日志，常规编译器优化器也无从识别与消去。

---

### Slide 25 · 优化软件事务：分解式屏障暴露冗余

![Slide 25：Optimizing Software Transactions——分解式屏障显式拆分对象打开与日志记录以暴露冗余](/assets/slides/lec18/slide-25.jpg)

将整体式黑盒屏障拆解为细粒度的**分解式屏障**（Decomposed barriers）——把“为读/写打开对象”（`txnOpenForWrite` / `txnOpenForRead`）与“记录整型字段撤销日志”（`txnLogObjectInt`）显式暴露在编译器中间表示（IR）中：

```c
// 原始事务代码                        // 分解式屏障（优化前，冗余一目了然）
atomic {                                txnOpenForWrite(a)
    a.x = t1                            txnLogObjectInt(&a.x, a)
    a.y = t2                            a.x = t1
    if (a.z == 0) {                     txnOpenForWrite(a)           // 冗余：a 已为写打开
        a.x = 0                         txnLogObjectInt(&a.y, a)
        a.z = t3                        a.y = t2
    }                                   txnOpenForRead(a)            // 冗余：已持有 a 的写权限
}                                       if(a.z != 0) {
                                            txnOpenForWrite(a)       // 冗余：a 已为写打开
                                            txnLogObjectInt(&a.x, a) // 冗余：a.x 的事务前旧值已记录
                                            a.x = 0
                                            txnOpenForWrite(a)       // 冗余：a 已为写打开
                                            txnLogObjectInt(&a.z, a)
                                            a.z = t3
                                        }
```

- **关键收益**：**分解式屏障显式暴露了代码中的冗余操作**（Decomposed barriers expose redundancies）。

---

### Slide 26 · 优化软件事务：编译器冗余消除结果

![Slide 26：Optimizing Software Transactions——经编译器优化消除冗余后的精简 STM 代码](/assets/slides/lec18/slide-26.jpg)

经过常规编译器数据流分析与冗余消除后，Slide 25 的 10 次屏障调用被大幅精简为仅剩 **4 次**（1 次写打开 + 3 次字段日志）：

```c
// 原始事务代码                        // 编译器优化后的 STM 代码
atomic {                                txnOpenForWrite(a)
    a.x = t1                            txnLogObjectInt(&a.x, a)
    a.y = t2                            a.x = t1
    if (a.z == 0) {                     txnLogObjectInt(&a.y, a)
        a.x = 0                         a.y = t2
        a.z = t3                        if (a.z != 0) {
    }                                       a.x = 0
}                                           txnLogObjectInt(&a.z, a)
                                            a.z = t3
                                        }
```

- **优化效果**：
  - 允许编译器直接对 STM 代码执行标准优化（Allows compiler to optimize STM code）；
  - 生成**更少且开销更低**的 STM 操作（Produces fewer & cheaper STM operations）。

---

### Slide 27 · 编译器优化的实测性能收益

![Slide 27：Effect of Compiler Optimizations——HashMap 与 TreeMap 上单线程 STM 额外开销柱状图](/assets/slides/lec18/slide-27.jpg)

幻灯片展示了单线程下相对于线程不安全基线（`1 thread overheads over thread-unsafe baseline`）的实测开销对比柱状图（纵轴为单处理器额外开销百分比 `% Overhead on 1P`，范围 `0%`–`90%`；横轴为两个典型数据结构基准 `HashMap` 与 `TreeMap`）：

| 优化配置（自左向右累加） | `HashMap` 单线程开销（约） | `TreeMap` 单线程开销（约） | 说明 |
| :--- | :---: | :---: | :--- |
| `Synchronized`（基于锁同步基线） | ~16% | ~10% | 传统锁同步单线程开销参考线 |
| `No STM Opt`（无 STM 编译优化） | ~84% | ~73% | 未经优化的原始 STM 屏障开销极高 |
| `+Base STM Opt`（基础 STM 冗余消除） | ~63% | ~42% | 分解式屏障冗余消除带来最大单步降幅 |
| `+Immutability`（不可变性优化） | ~50% | ~41% | 消除对只读/不可变字段的屏障 |
| `+Txn Local`（事务局部对象优化） | ~49% | ~41% | 消除对事务内新分配局部对象的屏障 |
| `+Fast Path Inlining`（快速路径内联） | ~38% | ~38% | 内联热路径进一步压低函数调用税负 |

- **综合优化结论**（With compiler optimizations）：
  - 相对于无任何并发控制的串行版本，单线程额外开销降至 **`<40%`**（`<40% over no concurrency control`）；
  - 相对于基于锁的同步版本，额外开销降至 **`<30%`**（`<30% over lock-based synchronization`）。

---

### Slide 28 · STM 随堂练习：激进版本下的写操作步骤

![Slide 28：STM Question——乐观读、悲观写、激进版本管理 STM 中实现 obj.f1 = 42 的执行步骤](/assets/slides/lec18/slide-28.jpg)

- **随堂问题**（STM Question）：给定一个采用**乐观读**（optimistic read）、**悲观写**（pessimistic write）、**激进版本管理**（eager versioning）的 STM，实现如下原子代码块需要哪些具体步骤？

```c
atomic {
    obj.f1 = 42;
}
```

- **参考解答步骤**：

```c
tx = GetTxDescriptor();           // 假设已有获取当前线程事务描述符的方法
OpenForWriteTx(tx, obj);          // 验证对象状态、获取 obj 的悲观写锁并加入写集
LogForUndoIntTx(tx, obj, offset); // 在撤销日志中记录 obj.f1 写入前的旧值
obj.f1 = 42;                      // 直接将新值原地写入内存（激进版本管理）
```

---

### Slide 29 · 引入硬件支持的动机：STM 性能退化与弱原子性

![Slide 29：Motivation for Hardware Support——Vacation 基准上 STM 扩展曲线远低于理想线及硬件支持动机](/assets/slides/lec18/slide-29.jpg)

尽管编译器优化能显著压低简单微基准的开销，但在真实复杂工作负载上纯软件 STM 仍举步维艰。幻灯片顶部折线图展示了 `3-tier Server (Vacation)` 基准随处理器核数（横轴 `Processors`：`1, 2, 4, 8, 16`）增加的加速比（纵轴 `Speedup`：`0`–`16`）：

- 绿色虚线 `Ideal` 呈理想线性增长（16 核达到 `16×`）；
- 蓝色实线 `STM` 在单核起点远低于 `1×`（约 `0.2×`），直至用到 8 核才勉强超过 `1×`（约 `1.5×`），16 核时也仅约 **`2.5×`**。

由此引出引入硬件事务支持的两个根本动机：

1. **STM 减速严重**：软件屏障带来**每线程 `2–8×` 的性能退化**（2-8x per thread overhead due to barriers）：
   - **短期问题**（Short term issue）：严重打击程序员采用并行编程的积极性（需要消耗多颗核才刚追平单核串行速度）；
   - **长期问题**（Long term issue）：造成严重的**能源浪费**（energy wasteful）。
2. **缺乏强原子性**（Lack of strong atomicity）：
   - 纯软件方案要为所有非事务内存访问提供强原子性隔离，开销高到难以承受（Costly to provide purely in software）。

---

### Slide 30 · 为何 STM 依然缓慢？单线程时间开销分解

![Slide 30：Why is STM Slow?——kmeans 与 vacation 单线程 STM 执行时间分解柱状图](/assets/slides/lec18/slide-30.jpg)

幻灯片对 `kmeans` 与 `vacation` 两个应用的单线程实测 STM 执行时间（归一化至串行版本：`Execution Time normalized to sequential`）进行了细粒度剖析，每个堆叠柱状图由四部分组成——绿色 `Busy`（有效计算）、蓝色 `STMcommit`（提交开销）、白色 `STMread`（读屏障开销）、黑色 `STMwrite`（写屏障开销），并用橙色方框醒目标出了高于 `Busy` 的纯 STM 额外开销区间：

- **`kmeans`**：总归一化耗时约 **`1.85×`**，其中 `Busy` 约 `1.18×`，`STMcommit` 约 `0.41×`，`STMread` 约 `0.14×`，`STMwrite` 约 `0.12×`；
- **`vacation`**：总归一化耗时高达 **`5.6×`**，其中 `Busy` 约 `1.5×`，`STMcommit` 约 `1.6×`，`STMread` 独占约 `2.5×`，而 `STMwrite` 仅占极小比例（约 `0.05×`）。

核心实测结论：
- 相对串行版本慢 **`1.8× – 5.6×`**（1.8x – 5.6x slowdown over sequential）；
- **绝大部分额外时间消耗在读屏障（`STMread`）与提交阶段（`STMcommit`）**；
- 根源在于**绝大多数应用程序读取的数据量远大于写入的数据量**（Most apps read more data than they write）。

---

## 三、硬件事务内存（HTM）、TCC 调度实例与 Intel Haswell RTM（Slides 31–50）

### Slide 31 · 事务内存硬件支持的三类路线

![Slide 31：Types of Hardware Support——硬件加速 STM、纯硬件 TM 与混合 TM 三类路线及软硬件分工表](/assets/slides/lec18/slide-31.jpg)

围绕硬件在版本管理与冲突检测中承担的职责范围，事务内存的硬件支持分为三条技术路线：

1. **硬件加速 STM 系统**（Hardware-accelerated STM systems，代表：HASTM、SigTM、USTM 等）：
   - 从现有 STM 系统出发，识别关键性能瓶颈；
   - 提供（相对简单的）硬件原语加速瓶颈环节（如冲突检测），但**仍然保留软件屏障**。
2. **纯硬件 TM 系统**（Hardware-based TM systems，代表：TCC、LTM、VTM、LogTM 等）：
   - 数据版本管理与冲突检测**完全在硬件中直接实现**；
   - **彻底消除软件屏障**（No SW barriers）。
3. **混合 TM 系统**（Hybrid TM systems，代表：Sun Rock 等）：
   - 将 HTM 与 STM 相结合，根据具体事务的特征及当前可用硬件资源（如硬件缓存容量限制）在运行模式间动态切换。

幻灯片底部的软硬件职责分工对照表：

| 核心机制 | HTM（纯硬件 TM） | STM（纯软件 TM） | HW-STM（硬件加速 STM） |
| :--- | :---: | :---: | :---: |
| **写版本管理**（Write versioning） | HW | SW | SW |
| **冲突检测**（Conflict detection） | HW | SW | HW |

---

### Slide 32 · 硬件事务内存（HTM）核心机制

![Slide 32：Hardware transactional memory (HTM)——复用高速缓存实现版本管理、复用一致性协议实现冲突检测](/assets/slides/lec18/slide-32.jpg)

硬件事务内存（HTM）之所以高效，是因为它直接复用了现代多核 CPU 本就具备的两大核心微架构设施：

- **数据版本管理在高速缓存中实现**（Data versioning is implemented in caches）：
  - 直接利用处理器私有高速缓存暂存写缓冲区（write buffer）或撤销日志（undo log）；
  - 在缓存行中扩充新的元数据位，用以追踪事务的读集与写集。
- **冲突检测通过缓存一致性协议实现**（Conflict detection through cache coherence protocol）：
  - 利用一致性查询（coherence lookups）直接发现并发事务之间的读写冲突；
  - 对**监听式**（snooping）与**目录式**（directory）一致性协议均适用。
- **注意**（Note）：
  - 事务开启时还必须对**寄存器状态创建检查点**（register checkpoint），以便在事务中止时完整恢复执行上下文（restore execution context state on abort）。

---

### Slide 33 · HTM 微架构设计：缓存行 R/W 位与一致性冲突判定

![Slide 33：HTM design——缓存行 M/R/W/Tag/Data 结构图与一致性请求冲突判定规则](/assets/slides/lec18/slide-33.jpg)

本页给出 HTM 缓存行扩展布局与冲突判定逻辑：

- **扩展缓存行标注以追踪读集与写集**（Cache lines annotated to track read set and write set）：
  - **`R` 位**（Read bit）：指示该数据被当前事务读取过（在 Load 指令执行时置位）；
  - **`W` 位**（Write bit）：指示该数据被当前事务写入过（在 Store 指令执行时置位）；
  - `R/W` 位可按**字粒度**（word）或**缓存行粒度**（cache-line）设置；
  - 事务提交或中止时，硬件将所有 `R/W` 位**批量清零**（gang-cleared）；
  - 若采用激进版本管理（eager versioning），还需执行**第二次缓存写入**以维护撤销日志。

图中示意的缓存行粒度布局如下（标红批注指出：`M` 为 MESI 状态位，`R` 与 `W` 用于追踪该行是否属于在途事务的读/写集，图示按缓存行粒度追踪）：

```text
+---+---+---+-------+--------------------------+
| M | R | W |  Tag  | Line Data (e.g., 64 B)   |
+---+---+---+-------+--------------------------+
  ^   ^   ^
  |   +---+-- 追踪该缓存行是否位于在途事务的读集/写集中
  +-- 该缓存行的 MESI 一致性状态位（如 M 态）
```

- **缓存一致性请求通过检查 `R/W` 位检测冲突**（Coherence requests check R/W bits to detect conflicts）：
  - 观测到针对 **`W` 标记数据**的**共享读请求**（shared request） $\implies$ **读-写冲突**（read-write conflict）；
  - 观测到针对 **`R` 标记数据**的**独占（写意图）请求**（exclusive / intent to write request） $\implies$ **写-读冲突**（write-read conflict）；
  - 观测到针对 **`W` 标记数据**的**独占（写意图）请求**（exclusive / intent to write request） $\implies$ **写-写冲突**（write-write conflict）。

---

### Slide 34 · 延迟-乐观型 HTM 实现示例：CPU 侧硬件改动

![Slide 34：Example HTM implementation: lazy-optimistic——CPU 侧新增寄存器检查点与 TM State 寄存器](/assets/slides/lec18/slide-34.jpg)

接下来（Slides 34–41）以一个**延迟版本管理 + 乐观冲突检测**（lazy-optimistic）的 HTM 处理器为例，逐步拆解其硬件改造与事务执行全流程。首先看 **CPU 侧改动**（CPU changes）：

- **寄存器状态检查点能力**（Ability to checkpoint register state）：许多现代 CPU 为支持推测执行与精确异常本就内置了该能力（图中 `Registers` 框后方的橙色阴影即表示寄存器检查点副本）；
- **TM 状态寄存器**（TM state registers）：图中 CPU 底部新增的橙色 `TM State` 模块，用于记录事务当前状态、指向中止处理程序的指针（pointers to abort handlers）等。
- 此时下方的 `Cache` 尚未改造，仅包含常规的 `V`（有效位）、`Tag` 与 `Data` 三列。

---

### Slide 35 · 延迟-乐观型 HTM 实现示例：Cache 侧硬件改动

![Slide 35：Example HTM implementation: lazy-optimistic——Cache 侧为每条缓存行新增 R 位与 W 位](/assets/slides/lec18/slide-35.jpg)

紧接着展示 **Cache 侧改动**（Cache changes）：在缓存原有的脏位 `D`、有效位 `V`、`Tag`、`Data` 左侧，为每一条缓存行新增两列橙色事务状态位：

- **`R` 位**：指示该缓存行是否属于当前事务的**读集**（membership to read set）；
- **`W` 位**：指示该缓存行是否属于当前事务的**写集**（membership to write set）。

---

### Slide 36 · HTM 事务执行追踪（1）：Xbegin 事务开启

![Slide 36：HTM transaction execution——Xbegin 初始化 CPU 与 Cache 状态并创建寄存器检查点](/assets/slides/lec18/slide-36.jpg)

接下来逐条指令追踪如下 5 步事务代码在延迟-乐观型 HTM 上的硬件状态演化：

```text
Xbegin           <-- 当前执行指令
    Load A
    Load B
    Store C ⇐ 5
Xcommit
```

- **事务开启**（Transaction begin）：
  - **初始化 CPU 与 Cache 状态**（Initialize CPU and cache state）：图中缓存行的 `R` 与 `W` 位均初始化为 `0 0`；
  - **保存寄存器检查点**（Take register checkpoint）：冻结并备份当前寄存器堆状态以备中止回滚。

---

### Slide 37 · HTM 事务执行追踪（2）：Load A 读操作

![Slide 37：HTM transaction execution——Load A 加载缓存行 A 并将 R 位置 1](/assets/slides/lec18/slide-37.jpg)

```text
Xbegin
    Load A       <-- 当前执行指令
    Load B
    Store C ⇐ 5
Xcommit
```

- **读操作**（Load operation）：
  - 如有必要，通过常规共享读一致性协议服务缓存缺失（Serve cache miss if needed），将 `A` 载入缓存（图中该行 `V = 1, Tag = A`）；
  - **将数据标记为读集成员**（Mark data as part of read set）：置该行 **`R = 1, W = 0`**（脏位 `D` 为空）。

---

### Slide 38 · HTM 事务执行追踪（3）：Load B 读操作

![Slide 38：HTM transaction execution——Load B 加载缓存行 B 并将 R 位置 1](/assets/slides/lec18/slide-38.jpg)

```text
Xbegin
    Load A
    Load B       <-- 当前执行指令
    Store C ⇐ 5
Xcommit
```

- **读操作**（Load operation）：
  - 如有必要，服务缓存缺失，将 `B` 载入缓存（`V = 1, Tag = B`）；
  - **将数据标记为读集成员**：置该行 **`R = 1, W = 0`**。此时缓存中 `B` 与 `A` 两行均处于 `R = 1, W = 0, V = 1` 状态。

---

### Slide 39 · HTM 事务执行追踪（4）：Store C ⇐ 5 写操作

![Slide 39：HTM transaction execution——Store C ⇐ 5 将 C 标入写集（W=1）且暂不升级为独占脏态](/assets/slides/lec18/slide-39.jpg)

```text
Xbegin
    Load A
    Load B
    Store C ⇐ 5  <-- 当前执行指令
Xcommit
```

- **写操作**（Store operation）：
  - 如有必要，服务缓存缺失（Service cache miss if needed），将 `C` 载入本地缓存（`V = 1, Tag = C`）并在本地写入推测新值 `5`；
  - **将数据标记为写集成员**（Mark data as part of write set）：置 **`R = 0, W = 1`**。
- **关键思考**（note: this is not a load into exclusive state. Why?）：
  - 观察图中 `C` 行的 `D`（脏位）仍保持为空——硬件在执行 `Store` 时**并没有立刻以独占态（Exclusive / Modified）加载 `C`**。
  - **原因**：在延迟-乐观型 HTM 中，未提交的写入在 `Xcommit` 之前必须对其他核心严格隔离。延迟发送独占写请求既可避免过早失效其他核心正在合法读取的 `C` 副本（从而提高并发度、减少误杀），又确保一旦本地事务中止，只需简单令 `W = 1` 的行失效即可瞬间抛弃未提交写入，无需向主存写回旧值。

---

### Slide 40 · HTM 事务执行追踪（5）：Xcommit 快速两阶段提交

![Slide 40：HTM transaction execution: commit——Validate 发出 upgradeX C 与 Commit 批量清零 R/W 位](/assets/slides/lec18/slide-40.jpg)

```text
Xbegin
    Load A
    Load B
    Store C ⇐ 5
Xcommit          <-- 当前执行指令
```

- **快速两阶段提交**（Fast two-phase commit）：
  1. **验证阶段**（Validate）：如有需要，对写集中的所有缓存行请求独占写权限（`RdX` / `upgradeX`）。图中橙色向右箭头发出 **`upgradeX C`**，结果使 `C` 正式转为脏状态（`result: C is now in dirty state`，图中 `C` 行 **`D = 1, V = 1`**），同时该一致性请求会广播至其他核心以检测是否撞毁其他在途事务的读/写集；
  2. **提交阶段**（Commit）：硬件在单周期内**批量复位所有 `R` 位与 `W` 位**（gang-reset R and W bits，图中 `B, A, C` 三行的 `R W` 全部变为 `0 0`），瞬间将写集中的未提交缓冲数据转正为普通的合法脏数据（valid dirty data），事务原子提交完成。

---

### Slide 41 · HTM 事务执行追踪（6）：冲突检测与快速中止

![Slide 41：HTM transaction execution: detect/abort——远程核提交写入 A 与 D，upgradeX A 命中本地读集触发中止](/assets/slides/lec18/slide-41.jpg)

假设本地核心刚执行到 `Store C ⇐ 5`（缓存状态为 `B`: `R=1, W=0`，`A`: `R=1, W=0`，`C`: `R=0, W=1`），尚未执行 `Xcommit`；此时**另一颗远程处理器提交了一个写入 `A` 与 `D` 的事务**（Assume remote processor commits transaction with writes to A and D），并在一致性互连上发出 `upgradeX A` 与 `upgradeX D` 请求（图中橙色向左箭头进入本地 Cache）：

- **快速冲突检测与中止**（Fast conflict detection and abort）：
  1. **检测**（Check）：本地缓存控制器在读集与写集中查找来自其他核提交阶段的独占写请求（lookup exclusive requests in the read set and write set）：
     - `upgradeX D`（黑框）：本地缓存无此行，无冲突；
     - **`upgradeX A`**（红框高亮）：命中本地 `Tag = A` 且 **`R = 1`** 的读集缓存行——**远程核对 `A` 的写提交与本地对 `A` 的读操作发生冲突，立即触发本地在途事务中止**（remote core’s write of A conflicts with local read of A: triggers abort of pending local transaction）。
  2. **中止**（Abort）：
     - **令写集全部失效**（invalidate write set，即直接丢弃本地 `W = 1` 的未提交行 `C`）；
     - **批量清零所有 `R` 位与 `W` 位**（gang-reset R and W bits）；
     - **恢复寄存器检查点**（restore to register checkpoint），跳转至中止处理程序或重新执行事务。

---

### Slide 42 · HTM 性能实测对比（Vacation 基准）

![Slide 42：HTM Performance Example——Vacation 基准上 HTM 相对 STM 提升 2x-7x 并高效扩展](/assets/slides/lec18/slide-42.jpg)

回到与 Slide 29 相同的 `3-tier Server (Vacation)` 基准图，新增黑色实线 **`HTM`** 与绿色虚线 `Ideal`、蓝色实线 `STM` 同屏对比：

- 在 `1, 2, 4, 8, 16` 核上，`HTM` 分别达到约 **`1×, 2×, 3.8×, 6.8×, 11.6×`** 加速比，紧追理想线性扩展曲线，彻底甩开 16 核仅约 `2.5×` 的 `STM` 曲线。
- 幻灯片总结的三项关键性能指标：
  - **相比 STM 取得 `2×` 至 `7×` 的性能提升**（2x to 7x over STM performance）；
  - **单线程性能控制在串行基线的 `10%` 以内**（Within 10% of sequential for one thread）；
  - **随处理器数量高效扩展**（Scales efficiently with number of processors）。

---

### Slide 43 · 事务内存阶段性回顾

![Slide 43：Review: Transactional Memory——atomic 语义、TM 实现维度、STM 与 HTM 核心回顾](/assets/slides/lec18/slide-43.jpg)

在进入综合例题前，本页对事务内存的核心知识点进行系统梳理：

- **`atomic` 构造**：向系统声明必须维护原子行为的代码块；核心动机是在不（显著）牺牲性能的前提下，大幅降低并发同步的编程复杂度。
- **事务内存实现**（Transactional memory implementation）：学术界与工业界提出了软件（SW）、硬件（HW）及软硬混合（SW+HW）等多种变体，核心差异在于三个维度：
  - 数据版本管理策略（eager vs. lazy）；
  - 冲突检测策略（pessimistic vs. optimistic）；
  - 冲突检测粒度（object、word、cache line）。
- **软件 TM 系统**（STM）：
  - 编译器自动插入版本管理与冲突检测代码（注：STM 屏障即插桩代码，如 `StmRead`、`StmWrite`）；
  - 基础数据结构：每线程一份的**事务描述符**（status、rd/wr set 等）与每数据一份的**事务记录**（locked / version）。
- **硬件事务内存**（HTM）：
  - 版本化数据直接驻留在高速缓存中；
  - 冲突检测机制直接扩展并复用缓存一致性协议。

---

### Slide 44 · HTM 专题实例：Stanford TCC 模型与问题设定

![Slide 44：HTM Example: Transactional Coherence and Consistency——TCC 模型假设与三核四事务负载](/assets/slides/lec18/slide-44.jpg)

本页引入斯坦福提出的经典架构——**事务一致性与连贯性**（Transactional Coherence and Consistency, TCC）：

- **核心理念**：直接将事务内存作为多核系统的缓存一致性机制，即“**一切执行皆事务**”（Use TM as the coherence mechanism $\implies$ all transactions all the time）；
- 每次成功提交的事务都会原子更新主存以及系统中的所有高速缓存（Successful transaction commits update memory and all caches in the system）。

**三处理器（`P1`, `P2`, `P3`）待执行事务列表**（假设所有内存变量初始值为 `0`）：

| 处理器 `P1`（事务 `T1`） | 处理器 `P2`（依次执行 `T2` 与 `T3`） | 处理器 `P3`（事务 `T4`） |
| :--- | :--- | :--- |
| `Begin T1` | `Begin T2` | `Begin T4` |
| `Read A` | `Read A` | `Read E` |
| `Write A, 1` | `Write E, 3` | `Write B, 6` |
| `Write C, 2` | `Commit T2` | `Write C, 7` |
| `Read D` | `Begin T3` | `Read F` |
| `Commit T1` | `Write C, 4` | `Commit T4` |
| | `Read A` | |
| | `Write E, 5` | |
| | `Commit T3` | |

**建模假设**（Assumptions）：
- 采用 **延迟版本管理 + 乐观冲突检测**（Lazy and optimistic）；
- 每个执行步（execution step）在整个系统所有处理器范围内**最多允许 1 个事务执行 `commit`**；
- 当一个事务提交导致另一个事务中止并重新执行时，假设前者的 **`commit` 步可以与后者的重新 `begin` 步重叠在同一周期**；
- **优化目标**：**最小化总执行步数**（Minimize the number of execution steps）。

---

### Slide 45 · TCC 调度追踪（步 1–4）：T2 提交与 T4 中止重开

![Slide 45：HTM Example: TCC 追踪步 1-4——T2 第 4 步提交触发 T4 中止并在同周期重新 Begin](/assets/slides/lec18/slide-45.jpg)

下表呈现幻灯片第 1–4 步的完整追踪过程（简写：`B` = Begin，`R` = Read，`W` = Write，`C` = Commit）：

| 步数 | `P1` Action | `P1` Read set / Write set | `P2` Action | `P2` Read set / Write set | `P3` Action | `P3` Read set / Write set | 关键事件与冲突分析 |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | `B T1` | — / — | `B T2` | — / — | `B T4` | — / — | 三核并发启动 `T1`、`T2`、`T4` |
| **2** | `R A` | `A:0` / — | `R A` | `A:0` / — | `R E` | `E:0` / — | 均读取内存初始值 `0` |
| **3** | `W A, 1` | `A:0` / `A:1` | `W E`（即 `W E, 3`） | `A:0` / `E:3` | `W B, 6` | `E:0` / `B:6` | 写入均缓存在各自延迟写集中，互不可见 |
| **4** | `W C, 2` | `A:0` / `A:1, C:2` | **`C T2`** | `A:0` / `E:3` | **`B T4`**（中止并重叠重开） | — / — | `T2` 提交广播写集 `{E:3}`，命中 `T4` 读集 `{E}` 迫使 `T4` 中止，按假设与 `C T2` 同周期重开 `B T4`；`T1` 读集 `{A}` 无交集，安全继续 |

---

### Slide 46 · TCC 调度追踪（步 5–6）：T4 重读与 T1 无冲突提交

![Slide 46：HTM Example: TCC 追踪步 5-6——T4 读到新值 E=3，T1 在第 6 步安全提交](/assets/slides/lec18/slide-46.jpg)

在步 1–4 基础上继续推进第 5–6 步（注：原幻灯片追踪表第 6 步将 `T3` 题目中的 `Write C, 4` 笔误印为 `W C, 5` / `C:5`，不影响地址级冲突判定）：

| 步数 | `P1` Action | `P1` Read set / Write set | `P2` Action | `P2` Read set / Write set | `P3` Action | `P3` Read set / Write set | 关键事件与冲突分析 |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **5** | `R D` | `A:0, D:0` / `A:1, C:2` | `B T3` | — / — | `R E` | `E:3` / — | `P2` 开启新事务 `T3`；重开后的 `T4` 读到 `T2` 已提交的 `E = 3` |
| **6** | **`C T1`** | `A:0, D:0` / `A:1, C:2` | `W C, 5`（原题为 `4`） | — / `C:5` | `W B, 6` | `E:3` / `B:6` | `T1` 提交广播 `{A:1, C:2}`；此时 `T3` 读集为空（写 `C` 不与 `T1` 提交冲突，后提交者覆盖）、`T4` 读集为 `{E}`，均不冲突，双双继续 |

---

### Slide 47 · TCC 调度追踪（步 7–9）：关键调度——T4 优先于 T3 提交

![Slide 47：HTM Example: TCC 追踪步 7-9——第 9 步必须优先提交 T4 以避免破坏 T4 读集中的 E](/assets/slides/lec18/slide-47.jpg)

继续推进第 7–9 步（注：原幻灯片本页第 6 步写集印为 `C:4`、第 7–9 步印为 `C:5`，且第 8 步将题目中的 `Write E, 5` 笔误印为 `W E, 6` / `E:6`，均不影响地址冲突判定）：

| 步数 | `P1` Action | `P1` Read set / Write set | `P2` Action | `P2` Read set / Write set | `P3` Action | `P3` Read set / Write set | 关键事件与冲突分析 |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **7** | 已完成 | — | `R A` | `A:1` / `C:5` | `W C, 7` | `E:3` / `B:6, C:7` | `T3` 读到 `T1` 已提交的新值 `A = 1` |
| **8** | 已完成 | — | `W E, 6`（原题为 `5`） | `A:1` / `C:5, E:6` | `R F` | `E:3, F:0` / `B:6, C:7` | 至此 `T3` 与 `T4` 均准备在第 9 步提交 |
| **9** | 已完成 | — | （等待提交槽位） | `A:1` / `C:5, E:6` | **`C T4`** | `E:3, F:0` / `B:6, C:7` | **决定总步数的关键调度**：每步仅允许 1 个提交，必须让 **`T4` 先于 `T3` 提交**！因为 `T4` 写集 `{B, C}` 与 `T3` 读集 `{A}` 互不相交，`T3` 不会中止；反之若先提交 `T3`，其写集 `{C, E}` 将命中 `T4` 读集 `{E}`，导致 `T4` 再次中止并多耗 5 步重跑 |

---

### Slide 48 · TCC 调度追踪（步 10）：T3 顺利提交，10 步全部完成

![Slide 48：HTM Example: TCC 追踪步 10——T3 在第 10 步顺利提交，四事务仅用 10 步全部完成](/assets/slides/lec18/slide-48.jpg)

第 10 步收尾，全部四个事务达到最优完成步数：

| 步数 | `P1` Action | `P1` Read set / Write set | `P2` Action | `P2` Read set / Write set | `P3` Action | `P3` Read set / Write set | 关键事件与最终结果 |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **10** | 已完成 | — | **`C T3`** | `A:1` / `C:5, E:6` | 已完成 | — | `T3` 无冲突提交（覆盖 `C` 与 `E` 的最终值）；全局等价串行提交次序为 `T2 → T1 → T4 → T3`，总计仅耗时 **10 步** |

---

### Slide 49 · 商用硬件实例：Intel Haswell 架构受限事务内存（RTM）

![Slide 49：Hardware transactional memory support in Intel Haswell architecture——RTM 指令集与 L1 缓存 Best-Effort 约束](/assets/slides/lec18/slide-49.jpg)

Intel 在 Haswell 处理器微架构中正式面向商用 x86 生态引入了硬件事务内存支持——**受限事务内存**（Restricted Transactional Memory, RTM）：

- **新增指令集**：
  - **`xbegin`**：开启硬件事务，并接收一个指向**回退地址**（fallback address）的指针，用于在事务中止时跳转执行软件回退路径（例如回退至基于自旋锁 `spin-lock` 的传统同步代码路径）；
  - **`xend`**：尝试提交当前硬件事务；
  - **`xabort`**：由软件显式触发事务中止。
- **硬件实现机制**：在处理器核心私有的 **L1 高速缓存**（L1 cache）中追踪事务的读集与写集。
- **语义保证与 Best-Effort（尽最大努力）边界**：
  - 处理器保证：一旦事务成功提交，其所有内存操作必定**原子生效**；
  - 但是，处理器可能出于**多种非逻辑冲突原因**自动中止事务（例如：**读集或写集中的任意一条缓存行因容量或组相联冲突被从 L1 缓存驱逐 / eviction**，就会立刻触发事务中止）；
  - 因此，该硬件实现**不保证前向进展**（does not guarantee progress），软件必须提供可靠的回退路径（见 `xbegin` 的 fallback address）；
  - 《Intel 优化手册》第 12 章（Intel optimization guide ch 12）专门提供了一系列工程指导原则，帮助开发者提高硬件事务成功提交、不发生中止的概率。

---

### Slide 50 · 事务内存全章总结

![Slide 50：Summary: transactional memory——原子构造、TM 设计维度、STM 与 HTM 全章总结](/assets/slides/lec18/slide-50.jpg)

- **`atomic` 构造**：声明必须由系统维持的原子行为；核心动机是在不（显著）牺牲性能的前提下提高并发同步的简便性。
- **事务内存实现**：已提出 SW、HW、SW+HW 等多种实现变体，其核心差异体现在：
  - 版本管理策略（eager vs. lazy）；
  - 冲突检测策略（pessimistic vs. optimistic）；
  - 检测粒度（object、word、cache line）。
- **软件 TM 系统**（Software TM systems）：
  - 编译器插入版本管理与冲突检测代码（注：STM 屏障即插桩代码）；
  - 基础数据结构：每线程一份的**事务描述符**（status、rd/wr set 等）与每数据一份的**事务记录**（locked / version）。
- **硬件事务内存**（Hardware transactional memory）：
  - 版本化数据保存在高速缓存中；
  - 冲突检测机制建立在缓存一致性协议之上。

---

## 四、CS149 全课总复盘、后续进阶课程与科研展望（Slides 51–62）

### Slide 51 · 全课总结开场（Course Wrap Up）

![Slide 51：Course Wrap Up 全课总结开场页](/assets/slides/lec18/slide-51.jpg)

- 本页为课程尾声 **全课总结**（Course Wrap Up）的过渡开场页，配以一组欢呼起舞的表情图标（😎 😂 💃 🕺）并标注 `(Students)`，向圆满修完 CS149 全部 18 讲的同学们致意。

---

### Slide 52 · 未来硬件性能演进：更高并行度与硬件专用化

![Slide 52：更高并行度与硬件专用化——Intel i7+Gen9 GPU、NVIDIA SMM、FPGA、Apple A11、Google TPU、AWS Trainium](/assets/slides/lec18/slide-52.jpg)

本页给出对未来计算硬件演进的核心判断：**在可预见的未来，获得更高性能计算硬件的首要途径，必然是“不断提升的并行度”与“硬件专用化”二者的结合**（For the foreseeable future, the primary way to obtain higher performance computing hardware is through a combination of increased parallelism and hardware specialization）。

幻灯片配图展示了当今计算生态中六类最具代表性的并行与专用硬件形态：

1. **Intel Core i7 CPU + 集成 GPU 与媒体引擎**（Intel Core i7 CPU + integrated GPU and media）：同一芯片裸片上集成 4 颗通用 `CPU core` 以及大面积的 `Integrated Gen9 GPU (graphics + media)`；
2. **NVIDIA GPU（单颗 SMM 核心）**：具备 **32 宽 SIMD**、每 SMM 高达 **2048 个 CUDA/core 并发线程**，以及面向矩阵乘加的专用 **Tensor Cores**（配图为 Maxwell GM204 SMM 架构示意图，由 4 个对称的 32-CUDA-core 处理块、PolyMorph Engine、独立 Warp 调度器、寄存器文件、纹理/L1 缓存与共享内存构成）；
3. **FPGA（可重构逻辑 / reconfigurable logic）**：配图为 Altera Cyclone IV 可编程逻辑开发板；
4. **Apple A11 异构片上系统**（Heterogeneous SoC）：单芯片集成多核 CPU + 多核 GPU + 媒体专用 ASIC + AI 基础加速模块（AI basics）；
5. **Google TPU**：面向张量计算的专用 **AI 加速器**（AI Accelerator）；
6. **AWS Trainium**：面向云端大规模深度学习训练的专用 **AI 加速器**（AI Accelerator）。

---

### Slide 53 · 现代软件的效率鸿沟与并行硬件底层原理的价值

![Slide 53：现代软件相对于现代机器峰值能力显得惊人地低效](/assets/slides/lec18/slide-53.jpg)

- **核心命题**：**与现代机器的峰值硬件能力相比，现代软件显得惊人地低效**（Modern software is surprisingly inefficient compared to the peak capability of modern machines）。
- 大量唾手可得的计算性能目前被“白白留在桌面上”（left on the table）——而且随着机器微架构越来越复杂、并行处理能力持续膨胀，这种性能浪费正变得愈发严重。
- 充分榨取这部分性能潜能，不仅能对众多计算密集型领域产生深远影响，**更重要的是能够催生全新的计算应用形态**（enable new applications of computing!）。
- 就当前的软件编程系统与编译工具链水平而言，**深入理解并行机器底层的运行原理，依然是实现高性能不可或缺的关键**。

---

### Slide 54 · 面向未来的效率敏感型前沿计算应用全景

![Slide 54：下一代效率敏感型前沿计算应用——Sora、ChatGPT、自动驾驶、AR/VR 眼镜、智能家居边缘设备与 AI 数据中心](/assets/slides/lec18/slide-54.jpg)

- **核心观点**：鉴于下一代计算应用将极其令人兴奋（且**对效率极度敏感** / efficiency-critical），充分释放并行硬件潜能显得尤为重要。
- 幻灯片拼贴展示了横跨云、边、端的下一代效率敏感型计算应用生态：
  - **生成式视觉与语言大模型**：OpenAI **Sora** 视频生成、**ChatGPT**（图中展示了官方博客标题 *ChatGPT: Optimizing Language Models for Dialogue* 及其对话式微调与 InstructGPT 姐妹模型简介）；
  - **自动驾驶**：顶部中央的 Google/Waymo 自动驾驶测试车（车顶搭载激光雷达感知套件）；
  - **可穿戴与空间计算**：Ray-Ban Meta 智能眼镜、VR 头戴显示器，以及 Microsoft HoloLens 全息增强现实交互场景；
  - **边缘智能终端与物联网**：智能手表、Nest 智能恒温器、智能安防摄像头、Amazon Echo 智能音箱与智能手机语音助手 Siri；
  - **大规模计算基础设施**：Titan 级超级计算机、超大规模视觉数据集马赛克，以及现代超大规模 AI 数据中心机房集群。

---

### Slide 55 · 本课程核心工程命题与多尺度计算语境

![Slide 55：Key issues we have addressed in this course——识别并行性、高效调度工作、发掘局部性与六大硬件尺度](/assets/slides/lec18/slide-55.jpg)

回顾整门 CS149 课程，所有算法、架构与性能调优技术都紧扣以下**三大核心工程命题**：

1. **识别并行性**（Identifying parallelism）——从反面来看，即精准**识别依赖关系**（identifying dependencies）。
2. **高效调度工作**（Efficiently scheduling work）：
   - **实现良好的负载均衡**（Achieving good workload balance）；
   - **克服通信约束**（Overcoming communication constraints）：包括带宽上限（bandwidth limits）、隐藏或应对延迟（dealing with latency）以及同步开销（synchronization）。
3. **发掘数据与计算局部性**（Exploiting data/computation locality）——本质上就是**高效地管理状态**（efficiently managing state!）。

我们在以下**六个不同硬件尺度与计算语境**中反复演练并验证了上述核心原则：
- **异构移动片上系统**（Heterogeneous mobile SoC）
- **单芯片多核 CPU**（Single chip, multi-core CPU）
- **多核 GPU**（Multi-core GPU）
- **CPU + GPU 异构协同系统**
- **多机分布式集群**（Clusters of machines）
- **专用 AI 加速器硬件**（AI accelerator hardware）

---

### Slide 56 · 本课程两大核心支柱：吞吐量硬件原理与高效编程抽象

![Slide 56：Key issues we have addressed in this course——吞吐量导向硬件工作原理与五大高效并行编程抽象](/assets/slides/lec18/slide-56.jpg)

CS149 为并行系统工程师构建的两大核心知识支柱：

1. **吞吐量导向硬件的工作原理**（How throughput-oriented hardware works）：
   - 多核（Multiple cores）、硬件多线程（hardware-threads）、SIMD 向量执行；
   - 专用 AI 加速器（Specialized AI accelerators）。
2. **有助于组织出高效代码的编程抽象**（Abstractions that help structure code to be efficient）：
   - **数据并行思维**（Data parallel thinking）
   - **函数式并行**（Functional parallelism）
   - **事务**（Transactions）
   - **任务**（Tasks）
   - **单程序多数据**（SPMD）

---

### Slide 57 · 下一步展望（Next Steps）

![Slide 57：Next steps 结课进阶展望过渡页](/assets/slides/lec18/slide-57.jpg)

- 本页为结课后的进阶路径过渡页：**下一步**（Next steps），引导同学们了解斯坦福后续并行系统与架构进阶课程及实验室科研机会。

---

### Slide 58 · 推荐后续进阶课程（CS 217、CS/EE 282、CS 348K）

![Slide 58：Other relevant classes——CS 217、CS/EE 282 与 CS 348K 进阶课程推荐及视觉计算系统示例](/assets/slides/lec18/slide-58.jpg)

授课教师推荐了三门紧接 CS149 的斯坦福高阶相关课程：

- **CS 217：机器学习硬件加速器**（Hardware Accelerators for Machine Learning，冬季学期，Kunle Olukotun 主讲）；
- **CS/EE 282：计算机系统架构**（Computer Systems Architecture）；
- **CS 348K：视觉计算系统**（Visual Computing Systems，春季学期，Kayvon Fatahalian 主讲）：
  - 聚焦图像与视频处理的高性能软硬件系统设计，涵盖光线追踪（ray tracing）、视频分析（video analysis）、智能手机相机成像处理（smartphone camera processing）、NeRF 与基于 AI 的图形学（NeRF / AI-based graphics）、高速数据标注（fast data labeling）等前沿主题。
  - 右下方配图展示了典型视觉计算系统案例：Halide 算法与调度分离代码（`blur_3x3` 中将算法定义与 `tile` / `vectorize` / `parallel` / `compute_at` 调度解耦）及对应硬件流水线图（`Convolve(4,4)`）、智能手机计算摄影、可穿戴相机眼镜（Spectacles）与移动端实时 3D 游戏渲染。

---

### Slide 59 · 欢迎加入斯坦福并行计算前沿科研

![Slide 59：参与斯坦福并行计算科研寄语——Kunle Olukotun 与 Kayvon Fatahalian 教授合影](/assets/slides/lec18/slide-59.jpg)

- **教授寄语**：“修完这门课程之后，你或许已经具备能力在斯坦福正在开展的并行计算前沿研究中发挥重要作用！欢迎来找我们聊聊！”（After taking this course, you might be able to play a role in ongoing Stanford research in parallel computing! Come talk to us!）
- 幻灯片下方展示了两位主讲教授的肖像：左侧为 **Kunle Olukotun** 教授，右侧为 **Kayvon Fatahalian** 教授。

---

### Slide 60 · 如何开始科研：导师视角与团队匹配信号

![Slide 60：HOW TO GET STARTED——导师评估学生加入并行系统实验室匹配度的核心考察点](/assets/slides/lec18/slide-60.jpg)

本页以坦诚务实的视角介绍**如何迈出科研第一步**（HOW TO GET STARTED）：

- **常见沟通场景**（Common scenario）：
  - 学生问：“我对并行系统研究非常感兴趣，请问您的实验室有什么我可以参与的项目吗？”
  - Kayvon 的第一反应：这位同学与实验室课题组是否彼此契合（will this be a good fit for the student）？
- **在科研实验室取得成功的三项基本前提**：学生必须同时具备**强烈的内驱力**（highly motivated）、一定的**领域背景积累**（background in the area to help them succeed），以及愿意在当季投入**实打实的时间精力**（willing to put real time into it for the quarter）。
- **导师评估匹配度最看重的三个信号**：
  1. 是否修读过 CS149？（Have they taken CS149?）
  2. 在 CS149 编程作业中，是否有**超越基本要求**（going beyond expectations）的突出表现与主动探索案例？
  3. 是否在相关课程或既往实习经历中从事过类似的系统级工程研究工作？

---

### Slide 61 · Kayvon 课题组在研项目示例

![Slide 61：Example ongoing projects in my lab——Kayvon 课题组六大在研并行与 AI 系统项目](/assets/slides/lec18/slide-61.jpg)

Kayvon 教授列举了其实验室当前正在推进的**六类代表性在研项目**（Example ongoing projects in my lab）：

1. **无需模型微调即可大幅提升 LLM Agent 执行效率的算法技术**（敏捷 Agent 优化与开发 / agile agent optimization and development）；
2. **并行编译器抽象研究**：设计全新的编译器抽象，使程序员能够更轻松地探索将并行工作调度到线程（threads）、线程块（thread blocks）与线程束（warps）上的不同策略；
3. **超高吞吐量世界仿真引擎**：面向 AI Agent 训练、以最大化吞吐量为目标的 **100 万帧/秒**（1M fps）级世界仿真引擎；
4. **高性能虚拟人类运动员仿真器**（high performance virtual human athlete simulator）；
5. **AI Agent 自动化游戏测试员**（“play testers”）：利用 AI Agent 辅助人类设计师构建满足特定游玩体验目标（如难度曲线、公平性等）的游戏与虚拟环境；
6. **CS149 智能课程助教 Agent**（The CS149 assistant agent, a virtual CA for CS149）。

---

### Slide 62 · 课程尾声与自由问答（Ask Us Anything!）

![Slide 62：In the time remaining... Ask us anything! 结课自由问答](/assets/slides/lec18/slide-62.jpg)

- **课程尾声**：在剩下的课堂时间里……欢迎随便提问（**In the time remaining… Ask us anything!**）。
- 幻灯片中央再次展示 Kunle Olukotun 与 Kayvon Fatahalian 两位教授的合影，Stanford CS149 Fall 2025 全部 18 讲至此圆满收官。
