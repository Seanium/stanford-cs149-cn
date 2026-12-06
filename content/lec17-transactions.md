本讲（Stanford CS149 Fall 2025, Lecture 17）系统讲授**事务内存**（Transactional Memory, TM）的编程抽象、核心语义与底层实现设计空间。课程从机器级原子指令与显式锁机制的工程困境出发，剖析为何需要将并发同步抽象进一步提升至声明式 `atomic` 事务块；通过 `HashMap`、多叉搜索树、双向链表与银行转账等典型案例，全面论证事务内存在**并发性能、故障原子性与模块可组合性**方面的优势，同时严格辨析 `atomic { }` 与 `lock()` / `unlock()` 的语义鸿沟；最后进入事务内存实现的两大核心维度——**数据版本管理策略**（Eager Undo-Log 与 Lazy Write-Buffer）和**冲突检测策略**（Pessimistic 与 Optimistic），为下一讲深入软件事务内存（STM）与硬件事务内存（HTM）奠定坚实基础。

---

## 1. 提升同步抽象层次与锁的困境（Slides 01–04）

### Slide 01 · Lecture 17：事务内存（Transactional Memory）

![Slide 01：Lecture 17 事务内存封面](/assets/slides/lec17/slide-01.jpg)

**Stanford CS149（2025 年秋季）第 17 讲：并行计算——事务内存（Transactional Memory）**。本讲承接前序关于缓存一致性、内存一致性模型与细粒度并发同步的课程内容，正式引入面向共享内存并行程序的高层声明式同步抽象——事务内存。

### Slide 02 · 提升并发同步的抽象层次

![Slide 02：提升并发同步的抽象层次](/assets/slides/lec17/slide-02.jpg)

本页梳理了课程在并行同步机制上自底向上的抽象演进脉络：

- **前序主题：机器级原子操作**（Machine-Level Atomic Operations）
  - 包括测试并设置（Test-and-Set）、取并运算（Fetch-and-Op）、比较并交换（Compare-and-Swap, CAS）以及加载链接/条件存储（Load-Linked / Store-Conditional, LL/SC）。
- **随后，我们基于这些原子指令在软件层面构建了更高层次的同步原语：**
  - **锁**（Locks）与**屏障**（Barriers）；
  - **无锁数据结构**（Lock-Free Data Structures）；
  - 正如我们在[前序课程](../lec16-finegrained/)中所看到的，利用这些原语编写完全正确的并发程序往往相当困难——程序员极易引入破坏原子性的竞态 Bug 或引发死锁（Deadlock）。
- **本讲目标：进一步提升同步的抽象层次**
  - 核心思想：**事务内存**（Transactional Memory）。

### Slide 03 · 本讲学习目标（What You Should Know）

![Slide 03：本讲核心学习目标](/assets/slides/lec17/slide-03.jpg)

完成本讲学习后，应当清晰掌握以下五大知识要点：

1. 什么是**事务**（Transaction）；
2. `atomic` 代码块与 `lock` / `unlock` 原语在**语义上**的本质差异；
3. 事务内存实现的基本设计空间：
   - **数据版本管理策略**（Data Versioning Policy）；
   - **冲突检测策略**（Conflict Detection Policy）；
   - **冲突检测粒度**（Granularity of Detection）；
4. **软件事务内存**（Software Transactional Memory, STM）实现的基本原理；
5. **硬件事务内存**（Hardware Transactional Memory, HTM）实现的基本原理——请思考它与课程此前讨论的[缓存一致性协议](../lec14-coherence/)实现之间存在怎样的紧密联系。

### Slide 04 · 进退两难的锁机制（Between a Lock and a Hard Place）

![Slide 04：粗粒度锁与细粒度锁的两难权衡](/assets/slides/lec17/slide-04.jpg)

本页以英文双关语 *"Between a Lock and a Hard Place"*（化用 "between a rock and a hard place"，意为进退维谷）点出锁同步的根本矛盾。锁迫使程序员在以下两个维度之间做出艰难权衡：

- **并发度**（Degree of Concurrency）$\Rightarrow$ 决定**性能**（Performance）；
- **竞态与死锁的发生概率**（Chance of Races, Deadlock）$\Rightarrow$ 决定**正确性**（Correctness）。

| 锁策略 | 并发度与正确性特征 | 典型示例 |
| :--- | :--- | :--- |
| **粗粒度锁**（Coarse-Grain Locking） | 并发度低，但程序正确的把握更高 | 为整个数据结构或全部共享内存只分配一把全局锁 |
| **细粒度锁**（Fine-Grain Locking） | 并发度高，但保证程序正确性的难度大得多 | 链表或树结构上的**交替锁**（Hand-over-Hand Locking） |

核心发问：**是否存在一种更好的同步抽象？**

---

## 2. 事务内存编程模型与核心语义（Slides 05–09）

### Slide 05 · 回顾：通过锁保证原子性

![Slide 05：通过锁保证存款操作的原子性](/assets/slides/lec17/slide-05.jpg)

回顾使用显式互斥锁保护银行账户存款操作 `deposit` 的标准写法：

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

- 存款（`deposit`）是一次典型的**读-改-写**（Read-Modify-Write）操作：我们希望 `deposit` 相对于针对同一账户的其他银行操作而言具有**原子性**（Atomic）。
- **锁**是一种线程同步机制，通过对目标账户强制实施**互斥访问**（Mutual Exclusion），从而保障账户余额更新的原子性。

### Slide 06 · 使用事务编程（Programming with Transactions）

![Slide 06：使用 atomic 代码块改写存款操作](/assets/slides/lec17/slide-06.jpg)

图中用红色箭头直观展示了将显式加锁代码转换为事务内存代码的过程——只需把 `lock(account.lock)` / `unlock(account.lock)` 替换为声明式的 `atomic { ... }` 代码块：

```c
// 左侧：基于显式锁的实现
void deposit(Acct account, int amount)
{
    lock(account.lock);
    int tmp = bank.get(account);
    tmp += amount;
    bank.put(account, tmp);
    unlock(account.lock);
}
```

```c
// 右侧：基于事务内存的实现
void deposit(Acct account, int amount)
{
    atomic {
        int tmp = bank.get(account);
        tmp += amount;
        bank.put(account, tmp);
    }
}
```

- **`atomic` 构造是声明式的**（Declarative）：
  - 程序员只需声明**要做什么**（`what`：维持这段代码的原子性），而无需规定**如何去做**（`how`）；
  - 无需显式申请、持有或管理任何锁。
- **由系统按需实现同步以确保原子性**：
  - 系统底层**完全可以**借助锁来实现 `atomic { }`（后文将进一步讨论）；
  - 本讲重点讨论的实现机制采用**乐观并发**（Optimistic Concurrency）：仅在真正出现数据争用——即发生**读-写（R-W）冲突**或**写-写（W-W）冲突**——的情况下，才强制事务串行化执行。

### Slide 07 · 声明式抽象与命令式抽象对比

![Slide 07：声明式与命令式抽象对比](/assets/slides/lec17/slide-07.jpg)

本页将事务内存放回整门 CS149 课程的抽象设计脉络中（幻灯片中以红色字体高亮了本讲新增的同步维度）：

- **声明式**（Declarative）：程序员定义**应当做什么**（*what* should be done）
  - 并行任务示例：执行这 1000 个彼此独立的任务；
  - 同步操作示例（红字高亮）：**以原子方式执行这一组操作**。
- **命令式**（Imperative）：程序员规定**具体如何去做**（*how* it should be done）
  - 并行任务示例：创建 $N$ 个工作线程，通过从共享任务队列中取出任务来为各线程分配工作；
  - 同步操作示例（红字高亮）：**获取锁、执行操作、释放锁**。

### Slide 08 · 事务内存（TM）核心语义

![Slide 08：事务内存的原子性、隔离性与可串行化语义](/assets/slides/lec17/slide-08.jpg)

- **内存事务**（Memory Transaction）
  - 一段**原子且隔离的内存访问序列**；
  - 其核心思想直接启发自**数据库事务**（Database Transactions）。
- **原子性**（Atomicity，全有或全无 / All or Nothing）
  - 事务**提交**（Commit）时，事务内所有的内存写入一次性全部生效；
  - 事务**中止**（Abort）时，所有内存写入看起来均未发生（仿佛该事务从未执行过）。
- **隔离性**（Isolation）
  - 在事务正式提交之前，任何其他处理器都无法观测到该事务产生的写入结果。
- **可串行化**（Serializability）
  - 并发执行的事务看起来如同按照**某一个单一的全局串行顺序**（Single Serial Order）依次提交；
  - 但事务语义本身并不保证各个事务最终提交的精确先后次序。

### Slide 09 · 从单地址缓存一致性到事务内存

![Slide 09：将缓存一致性性质推广到事务的读写集合](/assets/slides/lec17/slide-09.jpg)

换言之，此前在[缓存一致性内存系统](../lec14-coherence/)中我们为**单个内存地址**所维护的诸多核心性质，如今希望将其推广并维护到单个事务内部的**一组读操作与写操作集合**之上。

幻灯片中部以灰色方框示意了一个包含多地址访问的事务，并配以红色箭头标注：

```text
Transaction:
    Reads:  X, Y, Z
    Writes: A, X
```

- **图示红字标注**：这些内存事务操作要么**全部被其他处理器观测到**，要么**全部不被观测到**（效果上等价于它们在同一时刻瞬间发生）。
- **延伸思考问题**：**事务内存（TM）的一致性模型（Consistency Model）应当是什么？**（对应[Lecture 15](../lec15-consistency/)对内存一致性模型的探讨，涉及事务间排序及事务代码与非事务代码混合访存时的语义边界。）

---

## 3. 事务内存的四大工程动机（Slides 10–34）

### Slide 10 · 动机篇导引

![Slide 10：动机篇导引页](/assets/slides/lec17/slide-10.jpg)

**引入事务内存的工程动机**（Motivating Transactional Memory）。接下来通过并发哈希表、树节点并发更新、双向链表、异常故障恢复与跨模块组合等一系列具体案例，系统展示事务内存相较传统锁方案的独特价值。

### Slide 11 · Java `HashMap`：无锁基线实现

![Slide 11：非线程安全的 Java HashMap 查找代码](/assets/slides/lec17/slide-11.jpg)

考察标准的键值映射 `Map: Key -> Value`，底层采用“桶数组 + 每桶一条链表”的哈希表实现：

```java
public Object get(Object key) {
    int idx = hash(key);        // compute hash（计算哈希值）
    HashEntry e = buckets[idx]; // find bucket（定位对应桶）
    while (e != null) {         // find element in bucket（在桶链表中查找元素）
        if (equals(key, e.key))
            return e.value;
        e = e.next;
    }
    return null;
}
```

- **缺点**（Bad）：在需要多线程同步的场景下**不是线程安全的**（Not Thread Safe）；
- **优点**（Good）：在不需要并发同步的场景下，**没有任何加锁开销**。

### Slide 12 · 粗粒度同步 `HashMap`（Synchronized HashMap）

![Slide 12：Java 1.4 粗粒度同步包装层实现](/assets/slides/lec17/slide-12.jpg)

**Java 1.4 的解决方案：同步包装层**（Synchronized Layer）——利用程序员显式指定的粗粒度互斥锁，将任意 `Map` 封装为线程安全版本：

```java
public Object get(Object key) {
    synchronized (myHashMap) { // per-hashmap lock guards all
                               // accesses to hashMap（整表单锁保护全部访问）
        return myHashMap.get(key);
    }
}
```

- **粗粒度同步 `HashMap` 的权衡**：
  - **优点**（Good）：线程安全，编程极为简便；
  - **缺点**（Bad）：所有并发请求被串行化，严重限制并发度，多核扩展性差。

### Slide 13 · 回顾：细粒度同步方案

![Slide 13：回顾细粒度锁改造 Java HashMap 的方案](/assets/slides/lec17/slide-13.jpg)

回顾此前[细粒度同步一讲](../lec16-finegrained/)讨论的问题：**有哪些方案能让 Java 的 `HashMap` 变得线程安全？**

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

- **一种常见方案**：采用更细粒度的同步机制（例如**每个桶配一把锁**，lock per bucket）。
  - 此时数据结构已具备线程安全性；**但即便在无需同步（无真实并发冲突）的情况下，每次操作仍须付出额外的加锁开销**。

### Slide 14 · 回顾：细粒度锁的性能表现

![Slide 14：粗粒度锁与细粒度锁在哈希表与平衡树上的性能对比曲线](/assets/slides/lec17/slide-14.jpg)

**通过细粒度锁降低锁争用，通常能够带来更好的多核性能**。幻灯片给出了两组实测折线图（横轴均为处理器核数 `1, 2, 4, 8, 16`，纵轴为归一化执行时间 `Execution Time`，越低越好；深蓝色曲线代表 `coarse locks`，紫红色曲线代表 `fine locks`）：

- **上图：哈希表**（Hash-Table，纵轴范围 `0.0000` 至 `1.0000`）
  - `coarse locks` 几乎无法随处理器核数扩展（从 1 核的 `1.00` 仅略降至 4 核约 `0.87`，16 核又反弹至约 `0.94`）；
  - `fine locks` 将锁争用分散到各个桶，执行时间随核数增长近似线性下降（2 核约 `0.55`、4 核约 `0.29`、8 核约 `0.16`、16 核降至约 `0.09`）。
- **下图：平衡树**（Balanced Tree，纵轴范围 `0.0000` 至 `5.0000`）
  - `coarse locks` 随核数从约 `1.0` 缓慢上升至 16 核约 `1.35`；
  - `fine locks` 因沿树向下遍历时必须频繁执行细粒度加锁与解锁，在 1 核时的执行时间高达约 `4.0`（为粗粒度锁的 **4 倍**）；直到处理器核数超过 4 核（在 4 核处两条曲线交汇于约 `1.25`，8 核降至约 `0.75`，16 核降至约 `0.60`），细粒度锁的并发收益才真正反超其庞大的同步指令开销。

### Slide 15 · 事务型 `HashMap`（Transactional HashMap）

![Slide 15：使用 atomic 代码块实现的事务型 HashMap](/assets/slides/lec17/slide-15.jpg)

**只需将全部操作直接放进 `atomic` 代码块中**（`atomic` 块的语义保证由系统负责维持块内全部逻辑的原子性）：

```java
public Object get(Object key) {
    atomic { // system guarantees atomicity（由系统保证原子性）
        return m.get(key);
    }
}
```

- **优点**（Good）：既线程安全，又像粗粒度同步版本一样易于编写；
- **那么性能与可扩展性如何？**
  - 取决于具体的工作负载特征以及底层 `atomic` 事务系统的实现方式（后文将继续展开讨论）。

### Slide 16 · 另一示例：双线程并发更新树结构

![Slide 16：双线程并发修改树中节点 3 与节点 4 的目标示意图](/assets/slides/lec17/slide-16.jpg)

**另一个案例：两个线程并发更新同一棵树**（Slide credit: Austen McDonald）。

- **目标**：以线程安全的方式修改节点 `3` 和节点 `4`。
- **图示结构**：一棵 3 层搜索树——顶层为根节点 `1`，根节点下方连接 4 个中间层子节点（其中右数第 2 个标记为节点 `2`），每个中间节点下方各有 2 个叶节点（共 8 个叶节点），节点 `2` 的两个子节点分别为目标叶节点 `3` 和 `4`。

### Slide 17 · 细粒度交替锁演示（1/6）：锁定根节点 1

![Slide 17：交替锁第 1 步——锁定根节点 1](/assets/slides/lec17/slide-17.jpg)

**细粒度锁示例：交替锁**（Hand-over-Hand Locking / 锁耦合，Slide credit: Austen McDonald），目标仍是以线程安全的方式修改节点 `3` 和 `4`。

- **第 1 步**：为了安全地从树根向下遍历至目标叶节点 `3`，线程首先获取**根节点 `1`** 的锁（图中节点 `1` 以粗红色圆圈标出，表示已被当前线程锁定）。

### Slide 18 · 细粒度交替锁演示（2/6）：同时锁定节点 1 与节点 2

![Slide 18：交替锁第 2 步——获取节点 2 的锁同时仍持有节点 1](/assets/slides/lec17/slide-18.jpg)

- **第 2 步**：在释放根节点 `1` 的锁之前，线程必须先获取下一层**节点 `2`** 的锁（图中节点 `1` 与节点 `2` 同时以红色粗圈高亮）。这样才能保证在指针交接期间不会有其他线程修改节点 `1` 到节点 `2` 的链接关系。（Slide credit: Austen McDonald）

### Slide 19 · 细粒度交替锁演示（3/6）：释放节点 1，仅持有节点 2

![Slide 19：交替锁第 3 步——释放节点 1 的锁](/assets/slides/lec17/slide-19.jpg)

- **第 3 步**：安全拿到节点 `2` 的锁后，线程释放根节点 `1` 的锁（节点 `1` 恢复黑色边框），此时仅持有中间**节点 `2`** 的红圈锁。（Slide credit: Austen McDonald）

### Slide 20 · 细粒度交替锁演示（4/6）：同时锁定节点 2 与节点 3

![Slide 20：交替锁第 4 步——锁定目标叶节点 3](/assets/slides/lec17/slide-20.jpg)

- **第 4 步**：继续沿路径向下执行锁交接，在持有节点 `2` 的锁的前提下获取目标叶**节点 `3`** 的锁（此时节点 `2` 与节点 `3` 同时被红圈锁定）。（Slide credit: Austen McDonald）

### Slide 21 · 细粒度交替锁演示（5/6）：释放节点 2，独占节点 3

![Slide 21：交替锁第 5 步——释放节点 2 并独占修改节点 3](/assets/slides/lec17/slide-21.jpg)

- **第 5 步**：释放节点 `2` 的锁，线程此刻仅持有目标叶**节点 `3`**（红圈高亮）的排他锁，可以安全地修改节点 `3` 的内容。（Slide credit: Austen McDonald）

### Slide 22 · 细粒度交替锁演示（6/6）：锁机制阻碍潜在并发

![Slide 22：交替锁沿共享遍历路径加锁会阻塞另一线程对节点 4 的更新](/assets/slides/lec17/slide-22.jpg)

- **第 6 步图示**：图中红色弧形箭头（`1 -> 2 -> 3`）与黄色弧形箭头（`1 -> 2 -> 4`）分别标示两个线程前往节点 `3` 与节点 `4` 的遍历路径，两条路径在节点 `1` 和节点 `2` 上完全重合。
- **核心结论**：**加锁可能会阻碍并发**（Locking can prevent concurrency）——在此例中，尽管两个线程最终修改的是互不相交的叶节点 `3` 和 `4`，但在更新节点 `3` 期间对路径上节点 `1` 和节点 `2` 施加的锁，依然会延迟甚至阻塞另一线程对节点 `4` 的更新。（Slide credit: Austen McDonald）

### Slide 23 · 事务示例（1/3）：事务 A 读取节点 1, 2, 3

![Slide 23：事务 A 读取路径节点 1、2、3](/assets/slides/lec17/slide-23.jpg)

下面改用事务内存执行同样的树更新任务（图示说明：图中高亮圆圈标示作为事务一部分被触及的数据节点，Slide credit: Austen McDonald）：

- **Transaction A**（橙黄色圆圈高亮节点 `1`、`2`、`3`）：
  - `READ: 1, 2, 3`
- 事务无需在遍历路径上显式申请排他锁，系统只需追踪事务访问过哪些节点。

### Slide 24 · 事务示例（2/3）：事务 A 写入节点 3

![Slide 24：事务 A 修改写入叶节点 3](/assets/slides/lec17/slide-24.jpg)

- **Transaction A**（橙黄色）到达目标叶节点 `3` 后对其执行写操作（图中节点 `3` 内部出现红色写入标记，Slide credit: Austen McDonald）：
  - `READ: 1, 2, 3`
  - `WRITE: 3`

### Slide 25 · 事务示例（3/3）：双事务无冲突并行提交

![Slide 25：事务 A 与事务 B 共享只读节点 1 和 2，无读写或写写冲突](/assets/slides/lec17/slide-25.jpg)

现在考察第二个并发事务 **Transaction B**（蓝色）同时修改叶节点 `4` 的情形（Slide credit: Austen McDonald）：

- **Transaction A**（橙黄色）：`READ: 1, 2, 3`，`WRITE: 3`；
- **Transaction B**（蓝色）：`READ: 1, 2, 4`，`WRITE: 4`；
- **图示细节**：根节点 `1` 与中间节点 `2` 的边框显示为蓝橙交替虚线圆环，代表两者同时被事务 A 与事务 B **只读共享**；节点 `3`（橙圈 + 红标）仅由 A 写入，节点 `4`（蓝圈 + 红标）仅由 B 写入。
- **核心结论**：**不存在读-写（READ-WRITE）或写-写（WRITE-WRITE）冲突！**（没有任何一个事务向另一事务访问过的数据执行写入。）因此，两个事务完全可以无阻塞地并发执行并各自提交。

### Slide 26 · 事务示例 #2：存在真实冲突时自动串行化

![Slide 26：事务 A 与事务 B 同时修改节点 3 产生冲突，必须串行化](/assets/slides/lec17/slide-26.jpg)

再看另一种并发情形——**两个事务同时尝试修改同一个节点 `3`**（Slide credit: Austen McDonald）：

- **Transaction A**（橙黄色）：`READ: 1, 2, 3`，`WRITE: 3`；
- **Transaction B**（蓝色）：`READ: 1, 2, 3`，`WRITE: 3`；
- **图示细节**：节点 `1`、`2` 与 `3` 全部呈现蓝橙交替虚线圆环，且节点 `3` 内部带有红色写入标记。
- **核心结论**：**存在冲突——事务必须被串行化**（Conflicts exist: transactions must be serialized），因为两个事务都在写入节点 `3`。此时事务内存系统会自动检测冲突并确保两者按某一串行等效次序提交。

### Slide 27 · 性能实测：锁 vs. 硬件事务内存 TCC

![Slide 27：粗粒度锁、细粒度锁与硬件事务内存 TCC 在 HashMap 和平衡树上的性能对比](/assets/slides/lec17/slide-27.jpg)

本页在 Slide 14 的两组实测曲线中加入了第三条曲线——**TCC**（图中右上角箭头注释指出：*"TCC" is a TM system implemented in hardware*，即斯坦福提出的 Transactional Coherence and Consistency 硬件事务内存系统，黄色曲线）：

- **上图：HashMap**（纵轴 `0.0000` 至 `1.0000`，横轴 `1, 2, 4, 8, 16` 处理器）
  - `TCC` 曲线几乎与手工精调的 `fine locks` 完全重合（甚至略优），随处理器核数从 `1.0` 近线性下降至 16 核不足 `0.10`，远胜无法扩展的 `coarse locks`。
- **下图：Balanced Tree**（纵轴 `0.0000` 至 `4.0000`，横轴 `1, 2, 4, 8, 16` 处理器）
  - 差距更为悬殊：`fine locks` 在单核上背负沉重的逐节点锁开销（归一化时间高达 `4.0`），而 `TCC` 既彻底免除了软件显式加解锁开销（单核执行时间仅约 `0.87`，甚至低于 `coarse locks` 的 `1.0`），又能在遍历共享只读路径时释放全部多核并发度——2 核降至约 `0.50`，4 核约 `0.30`，8 核约 `0.20`，16 核低至约 `0.15`，全面领先 `coarse locks` 与 `fine locks`。

### Slide 28 · 实战练习：`atomic` 与双向链表 `PushLeft`

![Slide 28：双端队列双向链表结构与 PushLeft 代码](/assets/slides/lec17/slide-28.jpg)

**任务要求**：使用 `atomic()` 让双向链表（Double-ended queue）上的 `PushLeft` 方法成为线程安全。

- **图示结构**：`Double-ended queue` 对象分别持有指向左哨兵节点（`Left sentinel`）与右哨兵节点（`Right sentinel`）的指针；中间数据节点 `10`、`20`、`...`、`90` 与两侧哨兵通过双向箭头首尾相连。
- **幻灯片展示的原始非线程安全实现：**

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

- **课程参考解答（幻灯片动画揭晓的 `atomic` 改造版本）：**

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

> **工程细节**：注意 `malloc(sizeof(QNode))` 与 `qn->val = val` 刻意保留在 `atomic` 块**外部**。新分配的节点 `qn` 在挂入链表前对其他线程完全私有，将其移出事务既能缩小事务边界、减少不必要的冲突，也能避免将堆分配器的内部全局状态或不可回滚副作用卷入事务回滚流程。

### Slide 29 · 动机三：故障原子性——手动异常处理的复杂性

![Slide 29：基于锁的转账代码中手动捕获异常与撤销的复杂性](/assets/slides/lec17/slide-29.jpg)

**另一项重要动机：故障原子性**（Failure Atomicity）。考察使用锁实现的银行转账操作：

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

**手动捕获并处理异常的复杂性体现在：**

- 程序员必须针对每一种可能发生的异常逐一编写“撤销（Undo）”代码；
- 逻辑极其复杂：必须精确追踪哪些状态已经被改写，以及应当如何正确回滚；
- 在异常恢复完成之前（甚至恢复失败时），部分副作用（例如已执行的扣款 `withdraw`）可能已经对其他线程可见；
- 一旦出现某个未被捕获的异常情形，甚至可能导致整个系统陷入死锁。

### Slide 30 · 故障原子性：事务自动回滚

![Slide 30：使用事务内存自动处理异常并回滚更新](/assets/slides/lec17/slide-30.jpg)

改用事务内存编写同一个 `transfer` 函数：

```java
void transfer(A, B, amount)
{
    atomic {
        withdraw(A, amount);
        deposit(B, amount);
    }
}
```

**现在由系统统一负责异常处理：**

- 涵盖所有异常（程序员显式自行捕获管理的异常除外）；
- 一旦异常逃逸出事务块，**事务自动中止，其全部内存更新均被自动撤销**；
- 回顾事务语义：一个事务要么完整提交，要么完全不提交——绝不会有任何“部分更新”暴露给其他线程；
- 例如，不会出现因执行失败的线程依然持有锁而拖垮其他线程的情况。

### Slide 31 · 动机四：可组合性难题（Composability）

![Slide 31：嵌套加锁转账引发双向并发死锁](/assets/slides/lec17/slide-31.jpg)

**另一项关键动机：可组合性**（Composability）。若为了提高并发度而不锁住整个 `bank`，改用账户级细粒度锁：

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

当两个线程同时发起反向转账时：

- **Thread 0**：`transfer(A, B, 100)`
- **Thread 1**：`transfer(B, A, 200)`
- **结果（红字警告）：`DEADLOCK!`（死锁！）**

**组合基于锁的代码极为棘手：**

- 需要依靠**系统级全局策略**（System-Wide Policies，如全系统统一的锁获取排序规则）才能确保正确；
- 而系统级全局策略往往直接破坏了软件的**模块化**（Software Modularity）。

**程序员再次陷入锁的两难境地！**（Caught between a lock and a hard place!）

- 粗粒度锁：性能低下；
- 细粒度锁：有利于性能，但稍有差池便会引发死锁。

### Slide 32 · 可组合性反例：细粒度锁的交叉顺序死锁

![Slide 32：两个并发转账调用因加锁顺序相反形成交叉死锁](/assets/slides/lec17/slide-32.jpg)

本页将两个反向转账调用的内部加锁次序左右并排展示，并用两条交叉的红色双向箭头标示 `DEADLOCK!`（左侧先锁 `A` 再锁 `B`，右侧先锁 `B` 再锁 `A`；注：幻灯片右侧代码片段字面写作 `withdraw(A, 2*amount); deposit(B, 2*amount);`）：

```java
// 左侧调用                                  // 右侧调用
void transfer(A, B, amount) {                void transfer(B, A, amount) {
    synchronized(A) {                            synchronized(B) {
        synchronized(B) {     <-- DEADLOCK! -->      synchronized(A) {
            withdraw(A, amount);                         withdraw(A, 2*amount);
            deposit(B, amount);                          deposit(B, 2*amount);
        }                                            }
    }                                            }
}                                            }
```

幻灯片重申了基于锁组合的根本困境：

- 组合基于锁的代码十分棘手——需要系统级全局策略保证正确，却会破坏软件模块化；
- 程序员始终困在粗粒度锁（性能低）与细粒度锁（性能好但容易写出错并导致死锁）的两难夹缝之中。

### Slide 33 · 可组合性：事务的优雅组合

![Slide 33：基于 atomic 实现无死锁的事务可组合性](/assets/slides/lec17/slide-33.jpg)

采用事务内存改写 `transfer` 后：

```java
void transfer(A, B, amount) {
    atomic {
        withdraw(A, amount);
        deposit(B, amount);
    }
}

// 并发执行：
// Thread 0: transfer(A, B, 100)
// Thread 1: transfer(B, A, 200)
```

- **事务在理论上能够优雅地组合**（Transactions compose gracefully, in theory）
  - 程序员只需声明全局意图（整个 `transfer` 应当原子执行），而无需关心被调用模块的全局底层同步实现策略；
  - `transfer` 中的外层事务会自动**包容并吸收**（Subsumes）`withdraw` 与 `deposit` 内部定义的任何子事务；
  - 由**最外层事务**（Outermost Transaction）统一界定原子性边界。
- **系统尽可能高效地自动管理并发**
  - 当操作涉及相同账户——如 `transfer(A, B, 100)` 与 `transfer(B, A, 200)`——系统自动将其**串行化**执行，杜绝死锁；
  - 当操作涉及互不相交的账户——如 `transfer(A, B, 100)` 与 `transfer(C, D, 200)`——系统自动让两者**并行执行**。

### Slide 34 · 事务内存的优势与愿景总结

![Slide 34：事务内存的四大核心优势总结](/assets/slides/lec17/slide-34.jpg)

总结事务内存所承诺（Promise）的四大核心优势：

1. **易于使用的同步构造**（Easy to Use Synchronization Construct）
   - 程序员手工把并发同步完全写对十分困难；
   - 程序员只需声明对原子性的需求，由系统负责高效实现；
   - 核心主张：事务用起来像粗粒度锁一样简单。
2. **通常具备媲美细粒度锁的性能**（Often Performs as Well as Fine-Grained Locks）
   - 自动提供**读-读并发**（Read-Read Concurrency）与细粒度并发；
   - **性能可移植性**（Performance Portability）：针对 4 核 CPU 设计的加锁方案，迁移到 64 核 CPU 时未必仍是最优方案；
   - **开发效率论据**（Productivity Argument）：系统对事务的支持只需远少于专家级细粒度锁编程的开发投入，即可收获绝大部分细粒度锁的性能收益。
3. **故障原子性与恢复**（Failure Atomicity and Recovery）
   - 不会因为某个线程失败而丢失锁；
   - 故障恢复直接等价于“事务中止 + 重启”（Transaction Abort + Restart）。
4. **可组合性**（Composability）
   - 支持软件模块之间安全且可扩展的并发组合。

---

## 4. 语义自检：`atomic { }` 与 `lock()` / `unlock()` 的本质区别（Slides 35–37）

### Slide 35 · 语义自检：`atomic { }` $\neq$ `lock()` + `unlock()`

![Slide 35：atomic 与 lock/unlock 的语义差异自检](/assets/slides/lec17/slide-35.jpg)

幻灯片右侧以醒目的红色文字强调：**务必彻底理解两者在语义上的本质差异！**（*Make sure you understand this difference in semantics!*）

- **本质区别**（The Difference）
  - **`atomic`**：高层次的**原子性声明**（High-Level Declaration of Atomicity），不指定原子性的具体实现方式；
  - **`lock`**：底层的**阻塞同步原语**（Low-Level Blocking Primitive），其本身并不自动提供原子性或隔离性。
- **牢记要点**（Keep in Mind）
  - 锁可以用来实现 `atomic` 代码块，但是……
  - 锁还能用于**原子性之外的其他同步目的**——因此**不能把程序中所有使用锁的地方都简单替换为 `atomic` 区域**；
  - `atomic` 能消除大量数据竞争（Data Races），但使用 `atomic` 块编程**依然可能出现原子性违背**（Atomicity Violations）：例如，程序员错误地将本**应当**保持原子的代码序列拆成了两个独立的 `atomic` 块。

### Slide 36 · 反例一：不可用 `atomic` 替代跨线程信号握手

![Slide 36：两把独立锁内部进行标志位握手等待的示例](/assets/slides/lec17/slide-36.jpg)

**思考题：如果把下面这段代码中的 `synchronized` 替换为 `atomic`，会发生什么？**

```c
// Thread 1                          // Thread 2
synchronized(lock1)                  synchronized(lock2)
{                                    {
    ...                                  ...
    flagA = true;                        flagB = true;
    while (flagB == 0);                  while (flagA == 0);
    ...                                  ...
}                                    }
```

- **原代码（两把不同的锁 `lock1` 与 `lock2`）**：两个线程可以并发进入各自的临界区。Thread 1 写入 `flagA = true` 后对 Thread 2 可见，Thread 2 写入 `flagB = true` 后对 Thread 1 可见，因此双方的 `while` 忙等循环都能退出并继续前进（这里锁并不是用来保护两个标志位之间的隔离性）。
- **若机械替换为 `atomic { ... }`**：根据事务的**隔离性**（Isolation）与**原子性**语义，在 Thread 1 的事务结束提交之前，`flagA = true` 对 Thread 2 完全不可见；同理，在 Thread 2 的事务结束提交之前，`flagB = true` 对 Thread 1 也完全不可见。双方互相等待对方尚未提交的写入，永远无法走出 `while` 循环完成提交——**程序必然死锁！**

### Slide 37 · 反例二：程序员误拆分导致的原子性违背

![Slide 37：因错误拆分为两个 atomic 块引发的原子性违背](/assets/slides/lec17/slide-37.jpg)

**因程序员失误导致的原子性违背**（Atomicity Violation due to Programmer Error）：

```c
// Thread 1                          // Thread 2
atomic                               atomic
{                                    {
    ...                                  ...
    ptr = A;                             ptr = NULL;
    ...                              }
}

atomic
{
    B = ptr->field;
}
```

- **程序员失误剖析**：Thread 1 中一段在逻辑上必须原子的操作序列（先将 `ptr` 设为 `A`，随后解引用 `ptr->field`），被错误地拆分成了两个独立的 `atomic` 代码块。这允许 Thread 2 的 `atomic { ptr = NULL; }` 在两个块之间合法插入执行，导致 Thread 1 在第二个 `atomic` 块中解引用空指针而崩溃。

---

## 5. 实现事务内存：数据版本管理与冲突检测（Slides 38–50）

### Slide 38 · 实现篇导引

![Slide 38：实现事务内存导引页](/assets/slides/lec17/slide-38.jpg)

**实现事务内存**（Implementing Transactional Memory）。本节从高层编程抽象转入系统底层架构与算法实现，剖析事务内存系统必须做出的核心机制决策。

### Slide 39 · 回顾事务语义

![Slide 39：回顾事务内存的三大语义不变量](/assets/slides/lec17/slide-39.jpg)

在展开底层实现设计之前，再次确认系统必须严格捍卫的三条事务语义：

- **原子性**（Atomicity，全有或全无）
  - 提交时，事务中的所有内存写入一次性生效；
  - 发生中止时，所有写入看起来均未生效。
- **隔离性**（Isolation）
  - 在提交之前，其他任何代码都无法观测到当前事务的写入。
- **可串行化**（Serializability）
  - 事务看起来按某一个单一串行顺序依次提交，但并不保证具体的提交先后次序。

### Slide 40 · 事务内存实现基础（TM Implementation Basics）

![Slide 40：事务内存实现的两大核心问题](/assets/slides/lec17/slide-40.jpg)

事务内存系统必须在确保**原子性**与**隔离性**的同时，尽可能维持最高的并发度。其底层实现归结为**两大核心设计问题**：

1. **数据版本管理策略**（Data Versioning Policy）：系统如何为并发执行的事务同时管理**未提交的新版本**（Uncommitted / New）与**先前已提交的旧版本**（Previously Committed / Old）数据？
2. **冲突检测策略**（Conflict Detection Policy）：系统在**何时、以何种方式**判定两个并发事务之间发生了冲突？

### Slide 41 · 数据版本管理策略分类

![Slide 41：数据版本管理策略的两种基本路径](/assets/slides/lec17/slide-41.jpg)

为了在并发事务期间同时维护未提交（新）版本与已提交（旧）版本的数据，业界主要有两类基本策略：

1. **激进版本管理**（Eager Versioning，基于撤销日志 / Undo-Log Based）；
2. **惰性版本管理**（Lazy Versioning，基于写缓冲区 / Write-Buffer Based）。

### Slide 42 · 激进版本管理（Eager Versioning）

![Slide 42：激进版本管理（Eager Versioning）四象限工作流程](/assets/slides/lec17/slide-42.jpg)

**核心思想**：写入操作**立即原地更新内存**，同时维护一份 **Undo Log**（撤销日志）以备事务中止时回滚恢复。对照图中四个象限的状态演变：

1. **Begin Transaction**（左上，事务开始）：主存（Memory）初始状态为 `X: 10`，当前事务的 `Undo log` 为空。
2. **Write `x <- 15`**（右上，执行写入）：执行事务的线程同时发出两条红色写路径——直接将主存原地更新为 `X: 15`，并将旧值 `X: 10` 备份记录至 `Undo log`。
3. **Commit Transaction**（左下，提交事务）：由于新值 `X: 15` 早已位于主存中，提交时只需将 `Undo log` 直接作废清除即可（图中红色大叉划掉日志）。
4. **Abort Transaction**（右下，中止事务）：将 `Undo log` 中保存的旧值 `X: 10` 沿红色弧形箭头**回写覆盖**到主存，使主存恢复为 `X: 10`，同时清除 `Undo log`。

### Slide 43 · 惰性版本管理（Lazy Versioning）

![Slide 43：惰性版本管理（Lazy Versioning）四象限工作流程](/assets/slides/lec17/slide-43.jpg)

**核心思想**：将事务期间的所有内存更新记录在私有的**事务写缓冲区**（Write Buffer）中，直到事务提交时才将缓冲区内容刷入真实内存。对照图中四个象限的状态演变：

1. **Begin Transaction**（左上，事务开始）：主存（Memory）初始状态为 `X: 10`，当前事务的 `Write buffer` 为空。
2. **Write `x <- 15`**（右上，执行写入）：执行事务的线程仅沿红色箭头把新值 `X: 15` 写入私有的 `Write buffer`，主存依然保持已提交的旧值 `X: 10` 不变（注：本事务后续若再次读取 `X`，须先查询写缓冲以读到自身最新写入）。
3. **Commit Transaction**（左下，提交事务）：将 `Write buffer` 中的 `X: 15` 沿红色弧形箭头**刷写**（Flush）到主存使其正式生效，并清除 `Write buffer`。
4. **Abort Transaction**（右下，中止事务）：主存从未被触动过，只需用红色大叉直接丢弃 `Write buffer` 即可完成回滚，主存自然保持一致的 `X: 10`。

### Slide 44 · 数据版本管理策略权衡（Data Versioning Trade-Offs）

![Slide 44：激进版本管理与惰性版本管理的哲学与优缺点对比](/assets/slides/lec17/slide-44.jpg)

**共同目标**：为并发事务妥善管理数据的未提交（新）版本与已提交（旧）版本。

- **激进版本管理**（Eager Versioning，基于 Undo-Log）
  - **右侧红字哲学**：*“立即写入内存，寄希望于事务不会中止（但一旦中止就负责收拾残局）。”*（write to memory immediately, hoping transaction won't abort, but deal with aborts when you have to）
  - 写操作发生时直接原地更新内存地址；
  - 在日志中维护撤销信息（带来**每次 Store 操作的额外开销**）；
  - **优点**（Good）：**提交更快**（新数据已经在内存中）；
  - **缺点**（Bad）：**中止较慢**，且存在**容错性问题**（试想线程在事务执行到一半时意外崩溃，内存中便会遗留未提交的脏数据）。
- **惰性版本管理**（Lazy Versioning，基于 Write-Buffer）
  - **右侧红字哲学**：*“不到非写不可的时候，绝不写入真实内存。”*（only write to memory when you have to）
  - 在提交之前将更新缓存在写缓冲区中；
  - 仅在提交时更新真实的内存地址；
  - **优点**（Good）：**中止更快**（只需清空缓冲区/日志），且不存在中途崩溃污染主存的容错问题；
  - **缺点**（Bad）：**提交较慢**。

| 对比维度 | 激进版本管理（Eager / Undo-Log） | 惰性版本管理（Lazy / Write-Buffer） |
| :--- | :--- | :--- |
| **写操作路径** | 直接写主存，同时将旧值记入 Undo Log（每次 Store 有日志开销） | 写入私有 Write Buffer，主存不变；本事务内后续读需查写缓冲 |
| **提交（Commit）速度** | **快**（数据已在主存，丢弃日志即可） | **慢**（需将写缓冲批量刷入主存） |
| **中止（Abort）速度** | **慢**（需逐条回放 Undo Log 还原主存） | **快**（直接清空写缓冲即可） |
| **容错能力** | 事务中途崩溃可能破坏主存一致性 | 中途崩溃不污染主存，无脏写遗留 |

### Slide 45 · 冲突检测与读写集合（Conflict Detection）

![Slide 45：读写冲突、写写冲突与读写集定义](/assets/slides/lec17/slide-45.jpg)

事务内存系统**必须准确检测并处理并发事务之间的冲突**：

- **读-写冲突**（Read-Write Conflict）：事务 $A$ 读取了地址 `X`，而地址 `X` 已被某个处于挂起状态（Pending，尚未提交）的事务 $B$ 写入（即 $R_A \cap W_B \neq \emptyset$ 或 $W_A \cap R_B \neq \emptyset$）；
- **写-写冲突**（Write-Write Conflict）：事务 $A$ 与事务 $B$ 均处于挂起状态，且两者都向同一地址 `X` 执行了写入（即 $W_A \cap W_B \neq \emptyset$）。

因此，**系统必须追踪每个事务的读集与写集**：

- **读集**（Read-Set，$R_T$）：事务执行期间读取过的所有地址集合；
- **写集**（Write-Set，$W_T$）：事务执行期间写入过的所有地址集合。

> **关键性质**：两个事务同时只读同一地址（读-读访问）绝不构成冲突，这正是事务内存自动释放读并发的理论基础。

### Slide 46 · 悲观冲突检测（Pessimistic Detection）

![Slide 46：悲观冲突检测原理与争用管理器](/assets/slides/lec17/slide-46.jpg)

**在每次 Load 或 Store 操作执行期间（立即）检查冲突**：

- **核心哲学**：*“我怀疑冲突随时可能发生，因此每次内存操作之后都立刻检查一遍是否已经产生冲突……既然迟早要回滚，不如现在就停手，免得继续浪费无用功。”*
- 当检测到冲突时，由**争用管理器**（Contention Manager）决策应当**停顿等待**（Stall）还是**中止**（Abort）相关事务：
  - 可依据不同场景定制多种管理策略，以确保常见路径保持高速。

### Slide 47 · 悲观冲突检测时序示例

![Slide 47：悲观冲突检测的四种执行时序（Case 1 至 Case 4）](/assets/slides/lec17/slide-47.jpg)

*注：本页四幅时序图的时间轴均自上而下推进，蓝色竖条代表事务 `T0`，绿色竖条代表事务 `T1`。所有示例均假设在写冲突上采用“激进”（Aggressive）争用管理策略：**写者获胜（Writer Wins），与之冲突的其他事务将被中止**。*

1. **Case 1：成功**（Success）
   - `T0` 执行 `rd A` 并向 `T1` 发起 `check`（无冲突）；`T1` 执行 `wr B` 并向 `T0` 发起 `check`（无冲突）；`T0` 执行 `wr C` 并向 `T1` 发起 `check`（无冲突）。随后 `T0` 与 `T1` 均顺利 `commit`。
2. **Case 2：早期检测并停顿**（Early Detect and Stall）
   - `T0` 先执行 `wr A` 并向 `T1` 执行 `check`（无冲突）；随后 `T1` 尝试 `rd A` 并向 `T0` 执行 `check`，立刻发现与 `T0` 的未提交写入冲突。争用管理器选择让 `T1` 进入 **stall**（图中黑色虚线段）而非直接中止；待 `T0` 完成 `commit` 后，`T1` 解除停顿、读取新值并最终 `commit`。
3. **Case 3：冲突中止与重启**（Abort）
   - `T0` 先执行 `rd A` 并检查通过；随后 `T1` 执行 `wr A` 并发起 `check`，检测到 `T0` 的读集包含 `A`。在“写者优先”策略下，`T1` 胜出而 `T0` 被中止并 **restart**（红色虚线段）；重启后的 `T0` 再次尝试 `rd A` 并发起 `check`，此时 `T1` 尚未提交，情况退化为 `Case 2`，于是 `T0` 进入 **stall (case 2)**（黑色虚线段），待 `T1` 完成 `commit` 后，`T0` 恢复执行并最终 `commit`。
4. **Case 4：无前向进展**（No Progress — 活锁）
   - `T0` 执行 `wr A` 检查通过；`T1` 随即执行 `wr A` 并发起 `check`，在“写者优先”下迫使 `T0` **restart**；`T0` 重启后再次执行 `wr A` 并 `check`，反过来迫使尚未提交的 `T1` **restart**；`T1` 重启后再执行 `wr A` 又迫使 `T0` **restart**……双方不断互相打断、陷入死循环，整个系统**没有任何前向进展（活锁 Livelock）**！
   - **幻灯片思考题**：*如何避免活锁？*（常见对策包括引入随机指数退避 Exponential Backoff、基于时间戳的“最老事务优先”策略 Oldest-Wins，或在连续重试失败后切换为保守仲裁/回退锁。）

### Slide 48 · 乐观冲突检测（Optimistic Detection）

![Slide 48：乐观冲突检测原理](/assets/slides/lec17/slide-48.jpg)

**仅当事务尝试提交（Commit）时才检测冲突**：

- **核心直觉**：*“先抱最好的希望全速执行，等到事务真正准备提交时再统一解决所有冲突。”*
- **冲突裁决原则**：一旦发生冲突，**优先保障正在提交的事务**（Give priority to committing transaction）
  - 与之存在冲突的其他活跃事务将在之后被中止。

### Slide 49 · 乐观冲突检测时序示例

![Slide 49：乐观冲突检测在四种访问交错模式下的执行时序](/assets/slides/lec17/slide-49.jpg)

对比与 Slide 47 相同的四类并发访存模式（时间轴自上而下，蓝色为 `T0`，绿色为 `T1`），观察乐观冲突检测的显著变化：

1. **Case 1：成功**（Success）
   - 执行期间无任何逐条访存检查：`T0` 执行 `rd A`、`wr C`，`T1` 执行 `wr B`。`T1` 先到达 `commit` 点并向 `T0` 发送 `check`（无冲突，提交成功）；`T0` 随后到达 `commit` 点并发送 `check`（无冲突，提交成功）。
2. **Case 2：中止与重启**（Abort）
   - `T0` 执行 `wr A`，`T1` 并发执行 `rd A`。`T0` 率先到达 `commit` 点，向 `T1` 发送提交 `check`——在“提交者优先”下 `T0` 直接提交成功，而读集包含 `A` 的活跃事务 `T1` 被立即触发中止并 **restart**（红色虚线段）；重启后 `T1` 重新执行 `rd A`、到达 `commit` 点并经 `check` 成功提交。
3. **Case 3：无中止全部成功**（Success）
   - `T0` 执行 `rd A`，与此同时 `T1` 也已并发执行了 `wr A`。随后 `T0` 率先到达 `commit` 点并向 `T1` 发送 `check`——因为 `T0` 只读取了 `A`（未写入 `A`），且 `T1` 的写入尚未提交（在惰性版本管理下仍在 `T1` 写缓冲中），`T0` 可以直接提交，逻辑上序列化在 `T1` 之前！接着 `T1` 到达 `commit` 点并经 `check` 成功提交。**两个事务零中止、全部成功**（对比 Slide 47 的 Case 3，可见悲观检测在某些交错时序下会引入多余的中止）。
4. **Case 4：保证前向进展**（Forward Progress）
   - `T0` 与 `T1` 均并发执行了 `rd A` 与 `wr A`。率先到达提交点的 `T1` 向 `T0` 发送 `check` 并凭借“提交者优先”必然成功 `commit`，同时触发 `T0` 中止并 **restart**（红色虚线段）；随后 `T0` 重新执行 `rd A`、`wr A` 并顺利 `commit`。由于每次提交冲突时必定有一方完成提交，**乐观检测从根本上消除了活锁，保证了系统级前向进展**！

### Slide 50 · 冲突检测策略权衡（Conflict Detection Trade-Offs）

![Slide 50：悲观冲突检测与乐观冲突检测的权衡总结](/assets/slides/lec17/slide-50.jpg)

本页系统归纳了两种冲突检测策略的工程优缺点：

- **悲观冲突检测**（Pessimistic Conflict Detection，又称“Eager”检测）
  - **优点**（Good）：尽早发现冲突（回滚时所需撤销的无效工作更少，且能把一部分中止转化为停顿等待 Stall）；
  - **缺点**（Bad）：**没有前向进展保证**（可能出现活锁），并且在某些交错情形（如 Case 3）下会产生更多不必要的中止；
  - **缺点**（Bad）：需要**细粒度通信**（每次 Load / Store 操作都要执行检查）；
  - **缺点**（Bad）：冲突检测直接位于**访存关键路径**（Critical Path）上。
- **乐观冲突检测**（Optimistic Conflict Detection，又称“Lazy”或“Commit”检测）
  - **优点**（Good）：**提供前向进展保证**（Forward Progress Guarantees）；
  - **优点**（Good）：支持**批量通信与批量冲突检测**（Bulk Communication and Conflict Detection）；
  - **缺点**（Bad）：冲突发现较晚（已完成的大量计算可能白白作废），且仍可能面临**公平性问题**（Fairness Problems，例如耗时较长的事务反复被短事务抢先提交而不断重启、陷入饥饿）。

| 对比维度 | 悲观冲突检测（Pessimistic / Eager） | 乐观冲突检测（Optimistic / Lazy / Commit） |
| :--- | :--- | :--- |
| **检测时机** | 每次 Load / Store 指令执行时立即检测 | 事务尝试 Commit 时统一检测 |
| **前向进展保证** | 无保证（Case 4 易发活锁，需依赖争用管理器退避或优先级策略） | **有保证**（先到提交点者必定推进，无相互中止活锁） |
| **通信与关键路径** | 细粒度高频通信，检测处于访存关键路径上 | 批量通信与批量校验，常规访存路径无远端检测开销 |
| **主要工程代价** | 部分本可串行化的交错（Case 3）会被过早中止 | 冲突发现滞后导致无效功增加；长事务易出现饥饿与公平性问题 |

---

> **延伸导引**：在确定了数据版本管理策略（Eager vs. Lazy）与冲突检测时机（Pessimistic vs. Optimistic）后，事务内存设计空间的第三个关键维度——**检测粒度**（对象级、字级与缓存行级）——以及上述策略在**软件事务内存**（STM）与**硬件事务内存**（HTM，复用 MESI 缓存一致性协议追踪读写集）中的具体架构落地，将在下一讲 [Lecture 18：事务内存 II 与 CS149 全课总结](../lec18-wrapup/) 中继续深入展开。
