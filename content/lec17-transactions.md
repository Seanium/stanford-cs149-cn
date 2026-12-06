本讲（Stanford CS149 Fall 2025, Lecture 17）系统介绍**事务内存（Transactional Memory, TM）**的核心抽象、语义模型与底层实现设计空间。课程从硬件级原子指令与锁机制的工程困境出发，剖析为何需要将并发同步抽象提升至声明式 `atomic` 事务块；通过 HashMap、平衡树、双向链表、账户转账等典型数据结构与并发场景，展示事务内存在**并发度、故障原子性（Failure Atomicity）与可组合性（Composability）**方面的核心优势，同时厘清 `atomic {}` 与 `lock()/unlock()` 的本质语义差异；最后深入事务内存实现的两大核心维度——**数据版本管理策略（Eager Undo-Log vs. Lazy Write-Buffer）**与**冲突检测策略（Pessimistic/Eager vs. Optimistic/Lazy）**，并探讨粒度选择及软件事务内存（STM）与硬件事务内存（HTM）的工程权衡。

---

## 1. 提升并发同步的抽象层次

在之前的课程中，我们自底向上构建了并行同步原语：

- **机器级原子操作（Machine-Level Atomic Operations）**：如 Test-and-Set、Fetch-and-Op、Compare-and-Swap（CAS）以及 Load-Linked / Store-Conditional（LL/SC）。
- **软件级高层同步原语**：基于上述硬件原子指令构造出锁（Locks）、屏障（Barriers）以及无锁数据结构（Lock-Free Data Structures）。

然而工程实践表明，直接使用锁和无锁原语编写完全正确的并发程序极具挑战性——极易引入破坏原子性的竞态条件（Data Race / Atomicity Violation）或死锁（Deadlock）。本讲旨在**将同步的抽象层次进一步提升**，引入**事务内存（Transactional Memory）**。

### 本讲核心学习目标

1. 理解什么是**内存事务（Memory Transaction）**及其核心语义。
2. 明确 **`atomic` 代码块**与 **`lock()` / `unlock()` 原语**在语义上的本质差异。
3. 掌握事务内存实现的基本设计空间：
   - **数据版本管理策略（Data Versioning Policy）**
   - **冲突检测策略（Conflict Detection Policy）**
   - **冲突检测粒度（Granularity of Detection）**
4. 掌握**软件事务内存（STM）**实现的基本原理与权衡。
5. 掌握**硬件事务内存（HTM）**实现的基本思路（思考它与前序课程所讲缓存一致性协议实现的内在关联）。

---

## 2. 锁的困境与声明式事务抽象

### 2.1 “进退两难”的锁粒度权衡

使用锁进行并发控制时，程序员往往被迫在**性能**与**正确性**之间做艰难折衷（Between a Lock and a Hard Place）：

- **并发度（Degree of Concurrency）$\Rightarrow$ 决定性能**
- **竞态与死锁风险（Chance of Races, Deadlock）$\Rightarrow$ 决定正确性**

| 锁策略 | 并发度与性能 | 正确性与开发难度 | 典型示例 |
| :--- | :--- | :--- | :--- |
| **粗粒度锁（Coarse-Grained Locking）** | 并发度低，多核扩展性差 | 较容易保证正确性 | 整个数据结构或全局共享内存共用一把大锁 |
| **细粒度锁（Fine-Grained Locking）** | 并发度高，理论上扩展性好 | 极易出错（死锁、锁序违背、原子性撕裂） | 树/链表上的交替锁（Hand-over-Hand Locking） |

那么，是否存在一种更好的同步抽象，能够兼得粗粒度锁的易用性与细粒度锁的高并发？

### 2.2 回顾：通过锁保证原子性 vs. 使用事务编程

以银行账户存款 `deposit` 为例，这是一次典型的**读-改-写（Read-Modify-Write）**操作，必须保证它相对于同一账户上的其他操作是原子的。

**基于锁的实现（通过互斥保证账户更新的原子性）：**

```c
void deposit(Acct account, int amount)
{
    lock(account.lock);
    int tmp = bank.get(account);
    tmp += amount;
    bank.put(account, tmp);
    unlock(account.lock);
}
```

**基于事务内存的实现：**

```c
void deposit(Acct account, int amount)
{
    atomic {
        int tmp = bank.get(account);
        tmp += amount;
        bank.put(account, tmp);
    }
}
```

`atomic` 构造是**声明式（Declarative）**的：
- 程序员只声明**要做什么**（保持这段代码的原子性），而无需指定**具体如何做到**；
- 无需显式申请、管理或释放锁；
- 由运行时系统或硬件按需实现同步以保障原子性：
  - 系统底层既可以用锁来实现 `atomic { }`；
  - 更重要的是，本讲讨论的事务内存采用**乐观并发（Optimistic Concurrency）**：仅在真正发生数据争用（**读-写冲突 R-W** 或 **写-写冲突 W-W**）时才强制串行化执行，无冲突时充分并行。

### 2.3 声明式抽象 vs. 命令式抽象

回顾整门 CS149 课程，可以清晰看到抽象层次从命令式向声明式演进的统一脉络：

| 维度 | 声明式（Declarative）：定义“做什么（What）” | 命令式（Imperative）：指定“怎么做（How）” |
| :--- | :--- | :--- |
| **任务并行** | “执行这 1000 个彼此独立的任务” | “启动 $N$ 个工作线程，让各线程从共享任务队列中取出任务执行” |
| **并发同步** | “以原子方式执行这一组操作（`atomic { ... }`）” | “获取锁 $\rightarrow$ 执行操作 $\rightarrow$ 释放锁” |

---

## 3. 事务内存的核心语义（ACI 与可串行化）

**内存事务（Memory Transaction）**是指一段**原子且隔离的内存访问序列**，其思想直接借鉴自数据库事务（Database Transactions，对应 ACID 中面向易失内存的 **ACI** 核心语义）：

1. **原子性（Atomicity，全有或全无 / All or Nothing）**：
   - 当事务**提交（Commit）**时，事务内的所有内存写操作看起来在某一时刻**同时生效**；
   - 当事务**中止（Abort）**时，事务内的所有写操作均不产生任何可见效果（仿佛该事务从未执行过）。
2. **隔离性（Isolation）**：
   - 在事务提交之前，任何其他处理器（线程）都**无法观测到**该事务的中间写结果。
3. **一致性与可串行化（Consistency / Serializability）**：
   - 所有并发执行的事务看起来按照**某一个全局串行顺序（Single Serial Order）**依次提交生效；
   - 但事务语义本身并不保证具体的提交先后次序。

### 从单地址缓存一致性到多地址事务语义

换言之，此前在缓存一致性系统（Coherent Memory System）中，硬件针对**单个内存地址**维护了写传播与写串行化等不变量；而事务内存希望将这些性质推广至事务内的**一组读操作与写操作集合**：

```text
Transaction:
  Reads:  X, Y, Z
  Writes: A, X
```

对其他处理器而言，这组内存写入要么**全部同时被观测到**，要么**完全不可见**（等效于所有操作在同一逻辑时刻瞬间完成）。这也引出了一个深入的体系结构问题：**事务内存的全局内存一致性模型（Consistency Model for TM）应如何定义**（例如强隔离 Strong Atomicity vs. 弱隔离 Weak Atomicity，这将在后续实现部分进一步体现）。

---

## 4. 事务内存的四大工程动机

### 4.1 动机一：并发数据结构（以 Java `HashMap` 为例）

`Map: Key -> Value` 通常实现为“桶数组 + 每桶链表”的哈希表。

**原始非线程安全实现（Java `HashMap`）：**

```java
public Object get(Object key) {
    int idx = hash(key);        // compute hash
    HashEntry e = buckets[idx]; // find bucket
    while (e != null) {         // find element in bucket
        if (equals(key, e.key))
            return e.value;
        e = e.next;
    }
    return null;
}
```

- **缺点**：当需要多线程并发同步时，不是线程安全的；
- **优点**：在不需要同步的单线程场景下，没有任何加锁开销。

**Java 1.4 粗粒度同步封装（Synchronized HashMap）：**

利用程序员显式指定的粗粒度互斥锁，将任意 `Map` 包装为线程安全版本：

```java
public Object get(Object key) {
    synchronized (myHashMap) {
        // per-hashmap lock guards all
        // accesses to hashMap
        return myHashMap.get(key);
    }
}
```

- **优点**：线程安全，编码极其简单；
- **缺点**：所有读写操作都被同一把全局锁串行化，严重限制并发度，多核扩展性极差。

**细粒度锁方案（回顾细粒度同步课程）：**

为每个桶（Bucket）分配独立锁（Per-Bucket Lock）可以实现线程安全并降低争用，但即便在无实际冲突的情况下，每次访问依然需要承担显式的加锁与解锁开销。

![transactions Slide 14：粗粒度锁与细粒度锁在哈希表（Hash-Table）和平衡树（Balanced Tree）上随处理器核数（1 至 16 核）变化的执行时间对比。哈希表中细粒度锁近线性加速；平衡树中细粒度交替锁在单核时引入了高达约 4 倍的加锁开销，直到 8 核以上才反超粗粒度锁。](/assets/images/transactions_s14.png)

上图展示了粗粒度锁与细粒度锁在 **Hash-Table** 与 **Balanced Tree** 上的实测性能对比：
- 在**哈希表**上，粗粒度锁在 1 至 16 核几乎无加速（归一化执行时间维持在 $0.87\sim 1.00$），而细粒度锁通过降低争用实现了近线性加速（16 核降至约 $0.09$）。
- 在**平衡树**上，虽然细粒度锁在 8 核与 16 核时优于粗粒度锁，但在单核时由于沿树路径逐层加锁/解锁，其执行时间竟高达粗粒度锁的 **4 倍**（$4.0$ vs. $1.0$），直到 8 核才真正超越粗粒度锁。

**事务型哈希表（Transactional HashMap）：**

只需将整个操作直接包裹在 `atomic` 块中，由系统保障块内逻辑的原子性：

```java
public Object get(Object key) {
    atomic {
        // system guarantees atomicity
        return m.get(key);
    }
}
```

- **优点**：线程安全，且编程复杂度与粗粒度同步层一样简单；
- **性能与扩展性**：取决于实际工作负载的冲突率以及底层 `atomic` 事务系统的实现方式。

### 4.2 动机二：无虚假阻塞的动态并发（以树节点更新为例）

考虑一棵包含节点 `1`（根）、`2`（中间节点）以及两个子节点 `3`、`4` 的树结构，目标是由两个线程安全地分别修改节点 `3` 和节点 `4`（Slide 16–26，Credit: Austen McDonald）：

1. **细粒度交替锁（Hand-over-Hand Locking）的局限**：
   - 线程 0 为了安全抵达并修改节点 `3`，必须先锁住根节点 `1`，再锁住节点 `2` 并释放 `1`，接着锁住节点 `3` 并释放 `2`；
   - 在此期间，只要节点 `1` 或节点 `2` 上的锁被持有，试图修改节点 `4` 的线程 1 就会被**阻塞延迟**。尽管节点 `3` 和节点 `4` 的修改本质上互不干扰，锁机制仍然阻止了并发！
2. **事务内存的乐观执行（无冲突场景）**：
   - **Transaction A**：`READ: 1, 2, 3`，`WRITE: 3`
   - **Transaction B**：`READ: 1, 2, 4`，`WRITE: 4`
   - 两个事务仅共同**读取**了节点 `1` 和 `2`，没有任何事务向另一事务访问过的节点写入数据——**不存在 Read-Write 或 Write-Write 冲突**！因此两者可以完全并行执行并同时成功提交。
3. **事务内存的冲突处理（真实冲突场景）**：
   - 若两个事务均修改同一节点 `3`：
     - **Transaction A**：`READ: 1, 2, 3`，`WRITE: 3`
     - **Transaction B**：`READ: 1, 2, 3`，`WRITE: 3`
   - 此时存在真实数据冲突，系统自动将其**串行化**，确保数据结构一致性。

![transactions Slide 27：粗粒度锁、细粒度锁与硬件事务内存系统 TCC（Transactional Coherence and Consistency）在 HashMap 和 Balanced Tree 上 1 至 16 核的执行时间对比。TCC 在 HashMap 上与细粒度锁持平，而在 Balanced Tree 上既消除了细粒度锁 4 倍的单核加锁开销，又实现了平滑的多核加速，16 核性能远超两种锁方案。](/assets/images/transactions_s27.png)

如图所示，硬件事务内存系统 **TCC** 在 HashMap 上取得了与手工优化细粒度锁几乎完全一致的扩展性；而在 Balanced Tree 上，由于免去了逐节点加锁/解锁的软件指令开销并释放了只读遍历路径上的并发度，TCC 从 1 核（约 $0.87$）一路平滑扩展至 16 核（约 $0.15$），全面超越粗粒度锁与细粒度锁。

### 4.3 实战示例：使用 `atomic` 保护双向链表 `PushLeft`

如何利用 `atomic` 使双向链表的左端插入 `PushLeft` 线程安全？

**原始非线程安全版本：**

```c
void PushLeft(DQueue *q, int val) {
    QNode *qn = malloc(sizeof(QNode));
    qn->val = val;
    QNode *leftSentinel = q->left;
    QNode *oldLeftNode = leftSentinel->right;
    qn->left = leftSentinel;
    qn->right = oldLeftNode;
    leftSentinel->right = qn;
    oldLeftNode->left = qn;
}
```

**使用 `atomic` 改造后的线程安全版本：**

```c
void PushLeft(DQueue *q, int val) {
    QNode *qn = malloc(sizeof(QNode));
    qn->val = val;
    atomic {
        QNode *leftSentinel = q->left;
        QNode *oldLeftNode = leftSentinel->right;
        qn->left = leftSentinel;
        qn->right = oldLeftNode;
        leftSentinel->right = qn;
        oldLeftNode->left = qn;
    }
}
```

> **工程细节提示**：注意 `malloc` 和私有节点字段 `qn->val = val` 保留在 `atomic` 块之外！因为堆内存分配器可能涉及不可回滚的系统调用或内部共享元数据，缩小事务范围既避免不必要冲突，又防止事务中止时引发内存泄漏。

### 4.4 动机三：故障原子性（Failure Atomicity）

当临界区内发生异常时，基于锁的代码必须由程序员针对每种异常手动编写复杂的回滚（Undo）逻辑：

```java
void transfer(A, B, amount) {
    synchronized(bank)
    {
        try {
            withdraw(A, amount);
            deposit(B, amount);
        }
        catch(exception1) { /* undo code 1 */ }
        catch(exception2) { /* undo code 2 */ }
        ...
    }
}
```

手动处理异常面临三重风险：
- 必须精确追踪需要撤销哪些状态以及如何撤销，复杂度极高；
- 部分副作用（例如 `withdraw(A, amount)` 已扣款）可能在异常抛出前或处理不当后对其他线程可见；
- 未捕获的异常可能导致锁未释放，进而使整个系统死锁。

**使用事务的故障原子性：**

```java
void transfer(A, B, amount)
{
    atomic {
        withdraw(A, amount);
        deposit(B, amount);
    }
}
```

在事务模型下，系统自动接管所有未被程序员显式捕获的异常：
- 一旦异常逃逸出 `atomic` 块，**事务自动中止（Abort），所有已执行的内存更新被完全撤销**；
- 由于“全有或全无”语义，不会有任何部分更新暴露给其他线程；
- 也不会因线程失败而遗留“无人释放的锁”。

### 4.5 动机四：可组合性（Composability）

基于锁的代码极难安全组合——保证多模块组合不死锁通常需要**全局约定（System-Wide Policies，如全局锁获取顺序）**，这直接破坏了软件工程的**模块化封装（Modularity）**。

**反例：基于细粒度锁的账户转账死锁**

```java
void transfer(A, B, amount)
{
    synchronized(A) {
        synchronized(B) {
            withdraw(A, amount);
            deposit(B, amount);
        }
    }
}
```

当两个线程并发执行反向转账时：
- **Thread 0**：`transfer(A, B, 100)` $\rightarrow$ 获取锁 `A`，等待锁 `B`；
- **Thread 1**：`transfer(B, A, 200)` $\rightarrow$ 获取锁 `B`，等待锁 `A`；
- **结果：DEADLOCK（死锁）！**

即使分别展开两个函数调用，只要加锁顺序相反，同样瞬间死锁：

```java
void transfer(A, B, amount) {
    synchronized(A) {
        synchronized(B) {
            withdraw(A, amount);
            deposit(B, amount);
        }
    }
}

void transfer(B, A, amount) {
    synchronized(B) {
        synchronized(A) {
            withdraw(A, 2*amount);
            deposit(B, 2*amount);
        }
    }
}
```

**事务的优雅可组合性：**

```java
void transfer(A, B, amount) {
    atomic {
        withdraw(A, amount);
        deposit(B, amount);
    }
}
```

- 程序员只需声明高层意图（整个 `transfer` 原子执行），无需了解 `withdraw` 与 `deposit` 内部的并发实现细节；
- 外层 `transfer` 的事务会自动**包容合并（Subsumption）** `withdraw` 与 `deposit` 内部定义的子事务，由**最外层事务**定义原子性边界；
- 系统自动最大化并发且永不死锁：
  - `Thread 0: transfer(A, B, 100)` 与 `Thread 1: transfer(B, A, 200)` 发生冲突时自动串行化；
  - `Thread 0: transfer(A, B, 100)` 与 `Thread 1: transfer(C, D, 200)` 访问不相交账户，自动并发执行。

### 4.6 事务内存的愿景总结

1. **易用的同步构造**：正确编写并发同步极具挑战；程序员声明原子性需求、系统负责实现，理想情况下**易用性堪比粗粒度锁**。
2. **媲美细粒度锁的性能**：自动提供**读-读并发（Read-Read Concurrency）**与细粒度并发；具备**性能可移植性（Performance Portability）**——针对 4 核调优的锁方案在 64 核上可能不再最优，而事务内存可随硬件自动扩展；以远低于专家级细粒度锁的开发成本获得大部分并行加速收益。
3. **故障原子性与恢复**：线程故障不会导致锁丢失，错误恢复直接等价于“事务中止 + 重启”。
4. **可组合性**：实现软件模块之间安全、可扩展的并发组合。

---

## 5. 语义辨析：`atomic { }` $\neq$ `lock()` + `unlock()`

在深入实现之前，必须严格区分 `atomic` 代码块与锁原语的语义：

- **`atomic`**：高层**原子性声明**，不规定底层实现方式；
- **`lock`**：底层**阻塞互斥原语**，本身并不自动提供原子性或隔离性（例如未持锁的线程仍可直接读写共享变量）。

必须牢记两条工程事实：
1. 锁可以用于实现 `atomic` 块，但锁的用途**不仅限于保证原子性**，因此**不能机械地将所有锁替换为 `atomic` 区域**；
2. `atomic` 虽能消除大量数据竞争，但**不能消灭程序员逻辑错误导致的原子性违背（Atomicity Violation）**。

### 5.1 反例一：为何不能将跨线程信号同步的 `synchronized` 替换为 `atomic`？

考察以下两线程通过标志位相互等待的代码：

```c
// Thread 1
synchronized(lock1)
{
    ...
    flagA = true;
    while (flagB == 0);
    ...
}

// Thread 2
synchronized(lock2)
{
    ...
    flagB = true;
    while (flagA == 0);
    ...
}
```

- **使用 `synchronized(lock1)` / `synchronized(lock2)` 时**：由于两把锁互不相同，Thread 1 与 Thread 2 可同时进入临界区。Thread 1 写入 `flagA = true` 后立即对 Thread 2 可见，Thread 2 写入 `flagB = true` 后立即对 Thread 1 可见，双方的 `while` 循环均可正常退出！
- **若替换为 `atomic { ... }`**：根据事务的**隔离性（Isolation）**，Thread 1 在提交之前其写入的 `flagA = true` 对 Thread 2 **不可见**；同理，Thread 2 提交前 `flagB = true` 对 Thread 1 **不可见**。双方都会永远卡死在 `while` 循环中，永远无法到达事务结尾完成提交——导致彻底死锁！

### 5.2 反例二：程序员误拆分导致的原子性违背

如果程序员将逻辑上必须保持原子的代码错误地拆分成了两个独立的 `atomic` 块，仍会产生并发 Bug：

```c
// Thread 1
atomic
{
    ...
    ptr = A;
    ...
}
atomic
{
    B = ptr->field;
}

// Thread 2
atomic
{
    ...
    ptr = NULL;
}
```

尽管每一处访问都被 `atomic` 包裹（无低级数据竞争），但 Thread 2 的 `atomic { ptr = NULL; }` 完全可能合法地调度插入在 Thread 1 的两个 `atomic` 块之间，导致 Thread 1 在第二个 `atomic` 块中对空指针解引用崩溃。

---

## 6. 实现事务内存：核心设计空间

事务内存系统必须在尽可能保持高并发的同时，严格满足**原子性**、**隔离性**与**可串行化**。实现的核心归结为两大策略决策（以及检测粒度）：

1. **数据版本管理策略（Data Versioning Policy）**：系统如何为并发事务同时管理**未提交的新版本（Uncommitted / New）**与**已提交的旧版本（Committed / Old）**数据？
2. **冲突检测策略（Conflict Detection Policy）**：系统在**何时、以何种方式**判定两个并发事务发生了数据冲突？

---

## 7. 数据版本管理策略（Data Versioning Policy）

数据版本管理主要有两种流派：**激进版本管理（Eager Versioning，基于 Undo Log）**与**惰性版本管理（Lazy Versioning，基于 Write Buffer）**。

### 7.1 激进版本管理（Eager Versioning / Undo-Log Based）

**核心思想**：写操作**立即原地更新主存**，同时在私有的 **Undo Log（撤销日志）**中记录被覆盖前的旧值，以备中止时回滚。

- **事务开始（Begin Transaction）**：内存初始值 `X: 10`，Undo Log 为空。
- **执行写入（Write `x <- 15`）**：将旧值 `X: 10` 记入 Undo Log，同时直接将主存原地改写为 `X: 15`。
- **提交事务（Commit Transaction）**：新值 `X: 15` 已经在主存就位，直接丢弃 Undo Log 即可（提交极快）。
- **中止事务（Abort Transaction）**：读取 Undo Log 将旧值 `X: 10` 写回主存恢复原状，再清空 Undo Log（中止较慢）。

![transactions Slide 42：激进版本管理（Eager Versioning）的四阶段工作流程——事务开始时内存 X=10、Undo Log 为空；写入 X←15 时同步原地改写内存并向 Undo Log 备份旧值 X=10；提交时仅需丢弃 Undo Log；中止时则需通过 Undo Log 将内存回滚恢复为 X=10。](/assets/images/transactions_s42.png)

### 7.2 惰性版本管理（Lazy Versioning / Write-Buffer Based）

**核心思想**：事务执行期间的所有写入都暂存于私有的 **Write Buffer（写缓冲区）**中，主存保持旧值不动；仅当事务成功提交时，才将写缓冲区刷入主存。

- **事务开始（Begin Transaction）**：内存初始值 `X: 10`，Write Buffer 为空。
- **执行写入（Write `x <- 15`）**：仅向 Write Buffer 写入 `X: 15`，内存仍保持 `X: 10` 不变（后续同一事务内若再次读取 `X`，需先查 Write Buffer 以保证读到自身写入）。
- **提交事务（Commit Transaction）**：将 Write Buffer 中的 `X: 15` 刷回主存，清空 Write Buffer（提交较慢）。
- **中止事务（Abort Transaction）**：主存从未被污染，只需直接丢弃 Write Buffer 即可（中止极快）。

### 7.3 Eager vs. Lazy 版本管理权衡对比

| 维度 | Eager Versioning（Undo-Log） | Lazy Versioning（Write-Buffer） |
| :--- | :--- | :--- |
| **设计哲学** | “立即写入内存，赌事务不会中止；真中止时再处理回滚” | “不到万不得已（提交时），绝不修改内存” |
| **写入开销** | 每次 Store 需额外写 Undo Log（Per-Store Overhead） | 写入私有缓冲，事务内后续 Load 需查 Write Buffer（转发查找开销） |
| **提交（Commit）延迟** | **快**：数据已在主存，仅丢弃日志 | **慢**：必须将 Write Buffer 原子刷入主存 |
| **中止（Abort）延迟** | **慢**：需逆序回放 Undo Log 恢复主存 | **快**：直接清空 Write Buffer |
| **容错性（Fault Tolerance）** | **存在风险**：若线程在事务中途崩溃，主存中会残留未提交的脏数据 | **良好**：崩溃不会污染主存中已提交的一致状态 |

---

## 8. 冲突检测策略（Conflict Detection Policy）

### 8.1 读写集合追踪与冲突定义

为了维护事务隔离性与可串行化，系统必须为每个活跃事务追踪两个地址集合：
- **读集（Read-Set, $R_T$）**：事务执行期间读取的所有内存地址集合；
- **写集（Write-Set, $W_T$）**：事务执行期间写入的所有内存地址集合。

两个并发活跃事务 $A$ 与 $B$ 之间存在冲突，当且仅当发生以下两类访问之一：
- **读-写冲突（Read-Write Conflict）**：事务 $A$ 读取地址 `X`，而地址 `X` 已被尚未提交（Pending）的事务 $B$ 写入（即 $R_A \cap W_B \neq \emptyset$ 或 $W_A \cap R_B \neq \emptyset$）；
- **写-写冲突（Write-Write Conflict）**：未提交事务 $A$ 与 $B$ 同时写入同一地址 `X`（即 $W_A \cap W_B \neq \emptyset$）。

> 注意：**读-读（Read-Read）访问从不冲突**，这是事务内存自动提供读并发的根本原因。

### 8.2 悲观冲突检测（Pessimistic / Eager Conflict Detection）

**核心思想**：在**每次 Load 或 Store 指令执行时立即检测冲突**。
- 哲学：“我怀疑冲突随时可能发生，因此每次访存后立刻检查；如果注定要回滚，不如尽早发现，避免做无用功。”
- 当检测到冲突时，由**争用管理器（Contention Manager）**决定是**停顿等待（Stall）**还是**中止重启（Abort & Restart）**其中一个事务，以针对常见场景优化吞吐。

![transactions Slide 47：悲观冲突检测（Pessimistic Detection）的四种典型执行时序（假设写操作采用“写者优先”的激进争用管理策略）。Case 1 访问不相交地址均成功；Case 2 早期检测到读写冲突并 Stall 规避中止；Case 3 读后遇写导致 T0 中止重启后转入 Case 2；Case 4 双方同时写 A 导致相互反复中止的活锁（Livelock）。](/assets/images/transactions_s47.png)

结合上图（Slide 47，假设写操作采用激进的“写者优先 / Writer Wins”争用策略），分析悲观冲突检测的四种情形：

1. **Case 1（无冲突成功 / Success）**：
   - `T0` 执行 `rd A`（检查 `T1`）、`T1` 执行 `wr B`（检查 `T0`）、`T0` 执行 `wr C`（检查 `T1`）。三者地址互不重叠，均顺利提交。
2. **Case 2（早期检测并停顿 / Early Detect & Stall）**：
   - `T0` 先执行 `wr A`（检查通过）；随后 `T1` 执行 `rd A`（检查发现 `T0` 正持有 `A` 的未提交写），争用管理器让 `T1` **停顿（Stall）**而非直接中止。待 `T0` 提交后，`T1` 恢复执行并提交。
3. **Case 3（冲突中止与重启 / Abort）**：
   - `T0` 先执行 `rd A`（检查通过）；随后 `T1` 执行 `wr A`（检查发现与 `T0` 的读集冲突）。在“写者优先”策略下，`T1` 胜出，迫使 `T0` **中止并重启（Restart）**。重启后的 `T0` 再次尝试 `rd A`，此时 `T1` 仍在写 `A`，于是退化为 Case 2，`T0` Stall 等待 `T1` 提交后再完成提交。
4. **Case 4（无前向进展 / Livelock 活锁）**：
   - `T0` 执行 `wr A`；`T1` 随即执行 `wr A` 并凭“写者优先”中止了 `T0`；`T0` 重启后立刻再次执行 `wr A`，反过来又中止了尚未提交的 `T1`；`T1` 重启后再中止 `T0`……双方陷入无限相互中止循环，**系统零前向进展（No Progress / Livelock）**！
   - 思考题：如何避免活锁？（例如引入随机指数退避 Exponential Backoff、时间戳优先 Timestamp / Oldest-Wins 争用策略，或限制单写者提交权。）

### 8.3 乐观冲突检测（Optimistic / Lazy / Commit-Time Detection）

**核心思想**：事务执行期间不立即逐条检查冲突，而是推迟至**事务尝试提交（Commit）时集中校验**。
- 哲学：“先乐观假设没有冲突并全速执行，等到准备提交时再统一清算冲突。”
- 冲突仲裁规则：**正在提交的事务优先（Priority to Committing Transaction）**，其他与该提交写集相冲突的活跃事务将在后续被标记中止。

对照同样的四种访问模式（Slide 49），观察乐观冲突检测的行为：

1. **Case 1（无冲突成功 / Success）**：
   - `T0` 执行 `rd A`、`wr C`，`T1` 执行 `wr B`，双方在提交时校验均无冲突，顺利提交。
2. **Case 2（提交期中止 / Abort）**：
   - `T0` 执行 `wr A` 并率先校验提交；随后 `T1`（此前执行过 `rd A`）在提交前校验发现其读集 `A` 已被提交的 `T0` 修改，因此 `T1` 中止并重启，重读新值 `A` 后成功提交。
3. **Case 3（反而无中止成功 / Success）**：
   - `T0` 执行 `rd A` 并先于 `T1` 到达提交点并校验通过提交；之后 `T1` 执行 `wr A` 并校验提交。等效串行顺序为 `T0 -> T1`——**两个事务均无需中止**！这说明悲观检测在某些交错时序下会触发**本可避免的多余中止**。
4. **Case 4（保证前向进展 / Forward Progress）**：
   - `T0` 和 `T1` 均执行 `wr A`。由于提交者优先，先到达提交点的 `T0` 必然校验通过并成功提交；`T1` 在提交校验时失败并重启，随后成功提交。**彻底消除了 Case 4 的活锁问题！**

### 8.4 冲突检测策略与软件/硬件实现权衡总结

| 维度 | 悲观冲突检测（Pessimistic / Eager） | 乐观冲突检测（Optimistic / Lazy / Commit） |
| :--- | :--- | :--- |
| **优势（Pros）** | 尽早发现冲突，减少中止时浪费的计算量；可将部分中止转化为 Stall 等待 | **保证前向进展（Forward Progress）**，无相互中止活锁；支持**批量通信与批量冲突检测（Bulk Communication）** |
| **劣势（Cons）** | **无前向进展保证**（存在活锁风险）；在部分交错场景（如 Case 3）下中止更多；每次 Load/Store 均需细粒度通信检查，**检测直接落在访存关键路径上** | 冲突发现滞后，已执行的大量工作可能全部作废；仍可能存在**公平性/饥饿问题（Fairness）**（如长事务不断被短事务抢先提交而反复中止） |

### 8.5 检测粒度与软件事务内存（STM）实现权衡概览

除了数据版本管理与冲突检测时机，**冲突检测粒度（Granularity of Detection）**直接决定系统的误报冲突率与元数据开销：

- **对象级（Object Granularity）**：逻辑贴合面向对象的软件抽象，元数据开销小，但多个线程访问同一大对象的不同独立字段时会产生**伪冲突（False Conflict）**；
- **字级（Word Granularity）**：最大限度消除伪冲突，但在软件事务内存（STM）中需要维护庞大且高频查表的地址-版本号哈希映射（Ownership Records / Lock Table）；
- **缓存行级（Cache-Line Granularity，如 64 B）**：天然契合硬件事务内存（HTM）复用现有 CPU L1 缓存标签与缓存一致性协议的设计（无需为每个字节单独建表），但会引入类似缓存一致性中伪共享（False Sharing）的**缓存行级伪冲突**。

在**软件事务内存（STM）**实现中，由于没有硬件缓存一致性嗅探的零开销支持，每一次事务内读/写都必须由编译器插桩转化为运行时库调用（如 `stm_read` / `stm_write`）：
- 采用 **Lazy Versioning + Optimistic Detection**（如 TL2 算法）可以避免在每次写操作上抢占锁并减少临界路径争用，但在事务内读操作时需扫描 Write Buffer 并校验全局版本时钟以防读取到不一致快照；
- 采用 **Eager Versioning + Pessimistic Detection** 虽然提交快、读取无需查写缓冲，但每次写操作都必须立即获取写锁并写 Undo Log，在多核高争用下会导致昂贵的原子指令开销与回滚延迟。

下一讲（Lecture 18）将进一步深入 STM 与硬件事务内存（HTM，如结合 MESI 缓存一致性协议扩展读写集状态位）的具体架构实现细节。
