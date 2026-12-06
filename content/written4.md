本页完整收录并忠实翻译 **Stanford CS149（Parallel Computing）书面作业 4（Written Assignment 4）** 的全部正式计分题（Graded Problems，Slides 01–10）与全部课后练习题（Practice Problems 1–12，Slides 11–47），共 **47 页**，按原版作业 PDF 逐页顺序对照呈现。每页均保留原版页面图像、全部题干文本、代码清单、状态机图示、数据结构图示与追踪表，便于逐页对照原题推演与自测；如需查看完整解答推导与考场陷阱剖析，可切换至 **[交互精学版 →](../guide/written4/)**。

---

## Problem 1：MSI 缓存一致性协议热身（计正确性，25 分）

### Slide 01 · Problem 1：MSI 缓存一致性协议状态图与双核追踪表

![Slide 01：MSI 缓存一致性协议状态图与双核缓存状态追踪表](/assets/slides/written4/slide-01.jpg)

**Stanford CS149：并行计算（Parallel Computing）——书面作业 4（Written Assignment 4）**

**MSI 缓存一致性协议热身**（MSI Coherence Protocol Warmup）

**Problem 1（计正确性，25 分）**

下面给出了 **MSI 协议**（MSI Protocol）的状态转移图。

- **MSI 状态转移图详述**（图中绿色实线代表本地处理器动作及其触发的总线事务，红色虚线代表从总线上监听到的远端总线事务及本地响应；每条转移标注旁均留有空白下划线供统计转换次数使用）：
  - **`M`（Modified，已修改）**：
    - 绿色自环：`PrRd / --`、`PrWr / --`（本地读或写均命中，无需发出总线事务）；
    - 红色虚线 `M -> S`：`BusRd / BusWB`（监听到其他处理器读，将脏数据写回总线并降级为共享状态）；
    - 红色虚线 `M -> I`：`BusRdX / BusWB`（监听到其他处理器独占读，将脏数据写回总线并将本地行置为无效）。
  - **`S`（Shared，共享）**：
    - 自环：`PrRd / --`（本地读命中，无总线事务）、`BusRd / --`（监听到其他处理器读，保持共享，无响应）；
    - 绿色实线 `S -> M`：`PrWr / BusRdX`（本地写命中共享行，发起独占读/升级请求以使其他副本失效）；
    - 红色虚线 `S -> I`：`BusRdX / --`（监听到其他处理器独占读，本地副本直接失效）。
  - **`I`（Invalid，无效）**：
    - 绿色实线 `I -> S`：`PrRd / BusRd`（本地读缺失，向总线发起读请求）；
    - 绿色实线 `I -> M`：`PrWr / BusRdX`（本地写缺失，向总线发起独占读请求）。

考虑处理器 1 和处理器 2（下表中记为 `P0` 与 `P1`）执行的如下操作序列。假设每个处理器都拥有一个运行 MSI 协议的本地缓存，且每个缓存可以存储两个缓存行的数据（足以同时容纳 `X` 和 `Y`）。为简化起见，请假设变量 `X` 和 `Y` 各自占据一整个缓存行。

请填写下表，标明每次操作后 `P0` 和 `P1` 本地缓存中缓存行 `X` 和 `Y` 的状态。我们已给出前几行作为示例（注：原题文字写为“前四行”，表格中实际填出了前 3 行示例）：

| Operation | P0 X state | P1 X state | P0 Y state | P1 Y state |
| :--- | :---: | :---: | :---: | :---: |
| `P0 LOAD X` | `S [MISS]` | `I` | `I` | `I` |
| `P0 LOAD Y` | `S` | `I` | `S [MISS]` | `I` |
| `P1 LOAD Y` | `S` | `I` | `S` | `S [MISS]` |
| `P1 LOAD Y` | | | | |
| `P1 STORE Y` | | | | |
| `P0 STORE Y` | | | | |
| `P0 LOAD X` | | | | |
| `P1 STORE X` | | | | |
| `P0 LOAD X` | | | | |

---

## Problem 2：LL-SC 与缓存一致性（计正确性，25 分）

### Slide 02 · Problem 2：LL/SC 原子原语与读写锁写端实现

![Slide 02：Load Linked / Store Conditional 原语语义与读写锁 write_lock/write_unlock 实现](/assets/slides/written4/slide-02.jpg)

**加载链接 / 条件存储与缓存一致性**（Load Linked / Store Conditional and Cache Coherence）

**Problem 2（计正确性，25 分）**

支持原子执行的一组常见指令是**加载链接-条件存储**（Load Linked - Store Conditional，简称 LL-SC）。其核心思想是：当处理器使用 `load_linked`（LL）操作从某个地址加载数据时，对应的向该地址写入的 `store_conditional`（SC）操作**仅在期间没有任何其他处理器向该地址执行过写操作时**才会成功。如果 SC 成功，则意味着 LL 与 SC 整体以原子方式完成了执行。

请注意，与 `test_and_set` 或 `compare_and_swap` 这类单一原子操作不同，加载链接（LL）与条件存储（SC）是两条不同的操作——**每一条指令本身都是原子的，但处理器可以在一次 LL 与随后的 SC 之间执行其他指令**。这两条指令的伪代码如下所示：

```cpp
int load_linked(int* addr) {
    return *addr;
}

// atomically perform this sequence
bool store_conditional(int* addr, int new_val) {
    if ( /* data in addr has not been written to by any processor
            since the last load_linked on addr */ ) {
        *addr = new_val;
        return true;
    } else {
        return false;
    }
}
```

**读写锁**（Read-Write Lock）具有如下性质：多个线程可以同时持有读锁，但**同一时刻只能有一个线程持有写锁。如果某个线程正持有写锁，则其他任何线程都不能持有读锁**。下面给出一种使用 LL 与 SC 原语实现的简单读写锁（它应当会让你联想到基于失效的缓存一致性协议的工作方式）：

```cpp
struct read_write_lock {
    int is_write_locked;
    int num_readers;
};

void write_lock(read_write_lock *l) {

    // Need to make sure there are no other writers.
    // This also prevents new readers
    while (true) {
        if (load_linked(&l->is_write_locked) == 0 && store_conditional(&l->is_write_locked, 1))
            break;
    }

    // wait until all the readers are clear
    while (l->num_readers > 0);

    // now we have the writer lock and can proceed
}

void write_unlock(read_write_lock *l) {
    l->is_write_locked = 0;
}
```

---

### Slide 03 · Problem 2A：读写锁读端实现与 MSI 协议对比

![Slide 03：读写锁 read_lock/read_unlock 实现与 Problem 2A 简答题](/assets/slides/written4/slide-03.jpg)

下面是读锁（Read-Lock）的实现代码：

```cpp
void read_lock(read_write_lock *l) {

    // need to make sure there is not a current writer
    while (true) {
        if (load_linked(&l->is_write_locked) == 0 && store_conditional(&l->is_write_locked, 1))
            break;
    }

    // atomic increment count
    while (true) {
        int val = load_linked(&l->num_readers);
        if (store_conditional(&l->num_readers, val+1))
            break;
    }

    l->is_write_locked = 0;
}

void read_unlock(read_write_lock *l) {

    // atomic decrement count
    while (true) {
        int val = load_linked(&l->num_readers);
        if (store_conditional(&l->num_readers, val-1))
            break;
    }
}
```

**A.**（5 分）上述读写锁的实现方式与基于失效（Invalidation-based）的缓存一致性协议（例如 MSI）的工作方式之间的**关键区别**是什么？请重点思考二者分别采取什么策略来确保读者和写者不会同时访问同一份数据。请给出**两条理由**，说明为什么用类似读写锁的方式来实现缓存一致性会非常困难？

---

### Slide 04 · Problem 2B：三处理器并发 `read_unlock` 的总线与缓存状态追踪表

![Slide 04：三处理器并发执行 read_unlock（LL/SC）总线事务表与 MSI 状态图](/assets/slides/written4/slide-04.jpg)

**B.**（20 分）下表表示三个处理器（`P0`、`P1`、`P2`）对同一个锁变量执行 `read_unlock` 函数时的内存访问序列。请补全表格其余部分。假设在每一步中，每个处理器要么执行一次 `LL`、要么执行一次 `SC`，要么什么都不执行。假设“Bus transactions（总线事务）”一栏表示来自所有处理器的“兼容”（compatible）总线事务集合；如果总线事务发生冲突，则编号最小的处理器胜出，并将其事务放到总线上。

| P0 | P1 | P2 | Bus transactions（总线事务） | Cache States（缓存状态） | Data comes from（数据来源） |
| :---: | :---: | :---: | :--- | :--- | :--- |
| `LL` | `LL` | `LL` | `P0:RD, P1:RD, P2:RD` | `P0:S, P1:S, P2:S` | `Memory` |
| `SC` | `SC` | `SC` | | | |
| | `LL` | `LL` | | | |
| | `SC` | `SC` | | | |
| | | `LL` | | | |
| | | `SC` | | | |

下方附有 MSI 缓存一致性协议状态图作为解题辅助参考（`The MSI coherence protocol is given below as a student aid:`，图形结构与 Slide 01 完全一致）：

- **绿色实线（本地处理器动作 / 发出总线请求）**：`M` 自环 `PrRd / --`、`PrWr / --`；`I -> S` 为 `PrRd / BusRd`；`I -> M` 与 `S -> M` 均为 `PrWr / BusRdX`。
- **红色虚线（监听到的远端总线事务 / 本地响应）**：`S` 自环 `BusRd / --`（及本地 `PrRd / --`）；`S -> I` 为 `BusRdX / --`；`M -> S` 为 `BusRd / BusWB`；`M -> I` 为 `BusRdX / BusWB`。

---

## Problem 3：缓存一致性、内存一致性模型与锁（计完成度，25 分）

### Slide 05 · Problem 3A：CAS 自旋锁与 `M` 状态归属分析

![Slide 05：Problem 3A 基于 CAS 的自旋锁实现与 M 状态归属问题](/assets/slides/written4/slide-05.jpg)

**缓存一致性、内存一致性模型与锁**（Coherence, Consistency, and Locks）

**Problem 3（计完成度，25 分）**

**A.**（10 分）在关于实现锁与细粒度同步的课堂讲授中，我们讨论过如下基本的锁实现：

```cpp
void lock(int* lock) {
    while (CAS(lock, 0, 1) == 1) {}
}

void unlock(int* lock) {
    *lock = 0;
}

// As a reminder CAS() performs this logic atomically
int CAS(int* addr, int compare, int val) {
    int old = *addr;
    *addr = (old == compare) ? val : old;
    return old;
}
```

考虑这样一种情形：在一个**使用 MSI 协议实现缓存一致性**的系统中，许多线程分别运行在不同的核心上，并同时尝试获取该锁。请解释**为什么当前正在执行持有该锁的线程的那个处理器，可能并不是把包含变量 `lock` 的缓存行保持在 `M` 状态的处理器**。请牢记：从缓存一致性的视角来看，`CAS()` 始终被视为一次写操作。

---

### Slide 06 · Problem 3B：放松 WAW 与 RAW 内存序下的 CAS 锁失效分析

![Slide 06：Problem 3B 放松写后写与写后读内存序下的 CAS 锁问题](/assets/slides/written4/slide-06.jpg)

**B.**（15 分）考虑下面这段代码，其中使用基于比较并交换（CAS）实现的锁，来使变量 `x` 的自增操作变为原子操作：

```cpp
void lock(int* l) {
    while (CAS(l, 0, 1) == 1);
}

void unlock(int*) {
    *l = 0;
}

int x; // shared counter variable
int l; // lock variable

// per-thread code
lock(&l);
x = x + 1;
unlock(&l);
```

设想这段代码运行在一个**同时放松了写后写（WRITE AFTER WRITE）与写后读（READ AFTER WRITE）内存序**的系统上。考虑 `x` 初始化为 `0`，且线程 1 和线程 2 都尝试使用上述代码原子地递增 `x` 的情形。假设线程 1 先获取了锁。为什么线程 2 在随后获取锁并进入临界区时，有可能观察到 `x = 0`？（你可以假设每次调用 `CAS` 都被一致性协议视为一次写操作。）

---

## Problem 4：双线程 + 双向链表 = 麻烦（计完成度，25 分）

### Slide 07 · Problem 4：无锁有序双向链表与双端并发插入代码

![Slide 07：Problem 4 有序双向链表示意图与无锁 insert_head 代码](/assets/slides/written4/slide-07.jpg)

**两个线程 + 一个双向链表 = 麻烦**（Two threads + a doubly Linked List = trouble）

**Problem 4（计完成度，25 分）**

考虑一个**有序双向链表**（SORTED doubly-linked list），它支持以下操作：

- `insert_head`：从表头开始遍历链表并插入节点。
- `insert_tail`：从表尾开始**反向**遍历链表并插入节点。

**插入是该数据结构上唯一的操作，且没有任何删除操作（NO DELETES）。** 此外，你可以假设同一时刻最多只有两个线程在操作该数据结构：线程 1 调用 `insert_head`，线程 2 调用 `insert_tail`。（注意：这些简化条件非常重要！）

- **双向链表初始图示**：五个圆角矩形节点按升序通过双向弧形箭头（上方为 `next` 指针，下方为 `prev` 指针）依次相连：`0 <-> 10 <-> 25 <-> 30 <-> 75`。

下面给出了 `insert_head` 的代码，你可以假设 `insert_tail` 的代码与之对称相似。**注意：代码中没有任何锁！（NOTE THERE ARE NO LOCKS!）**

```cpp
struct Node {
    int value;
    Node* next, *prev;
};

void insert_head(Node* head, int value) {
    Node* n = new Node;
    n->value = value;

    Node* cur = head;

    // ignore insert at front of list case
    while ( /* position in list not found */ ) {

        if (n->value > cur->value &&
            n->value <= cur->next->value) {

            // link the new node forward/backward
            n->next = cur->next;
            n->prev = cur;

            cur->next->prev = n; // link next back to n
            cur->next = n;       // link cur forward to n
            return;
        } else {
            cur = cur->next;     // step forward
        }
    }
}
```

**问题见下一页……**

---

### Slide 08 · Problem 4A & 4B：无锁双向链表并发插入的交错分析

![Slide 08：Problem 4A 与 4B 无锁双向链表并发插入指令交错问题](/assets/slides/written4/slide-08.jpg)

**A.**（6 分）考虑线程 1 调用 `insert_head(8)`、同时线程 2 并发调用 `insert_tail(27)` 的情况。该代码对于所有可能的指令交错（Instruction Interleavings）是否都能生成正确的输出？请解释原因。如果不能，请画出一种可能产生的错误数据结构，并简要描述导致该结果的指令交错。

**B.**（6 分）考虑线程 1 调用 `insert_head(27)`、同时线程 2 并发调用 `insert_tail(26)` 的情况。该代码对于所有可能的指令交错是否都能生成正确的输出？请解释原因。如果不能，请画出一种可能产生的错误数据结构，并简要描述导致该结果的指令交错。

---

### Slide 09 · Problem 4C：1-2-1 交替持锁引发的并发问题

![Slide 09：Problem 4C 1-2-1 交替持锁双向遍历的并发问题](/assets/slides/written4/slide-09.jpg)

**C.**（6 分）考虑一种采用类似课堂所讲的 **1-2-1 交替持锁**（Hand-over-Hand Locking）策略的方案（线程先获取链表中下一个待遍历节点的锁，此时同时持有两把锁，然后再释放刚刚离开的那个节点的锁）。假设向链表中插入节点时，线程必须同时持有待插入新节点**之前与之后两个节点**的锁。与上一问（注：原题笔误写作 part C，实际指 part B）相同，考虑线程 1 调用 `insert_head(27)`、线程 2 调用 `insert_tail(26)` 的情况。现在线程开始加锁之后，会出现什么问题？请描述导致该问题的线程 1 与线程 2 的状态（例如：两个线程各自持有哪些锁？）。

---

### Slide 10 · Problem 4D：使用 `trylock` 解决交替持锁问题

![Slide 10：Problem 4D 使用 trylock 解决死锁问题的要求与提示](/assets/slides/written4/slide-10.jpg)

**D.**（6 分）假设你拥有一个函数 `trylock(Lock* l)`：如果锁 `l` 空闲，则获取锁并返回 `true`；如果锁 `l` 已被占用，则立即返回 `false`（它不会像普通的 `lock(l)` 那样阻塞直到获得锁）。请说明一种使用 `trylock` 实现 `insert_head` 的方案，以解决你在上一问中指出的问题。要获得满分，你的实现必须满足以下要求：

- 插入新节点 `n` 时，必须同时持有两把锁：一把对应新节点 `n` 之前的节点，一把对应新节点 `n` 之后的节点；
- **不能**反复从头遍历链表（例如，如果获取所需锁失败，不能重新从链表开头重走一遍）；
- **你不需要担心活锁**（YOU DO NOT NEED TO WORRY ABOUT LIVELOCK）。

**提示 1**：请记住该数据结构上只有插入操作，因此一个指针绝不会在线程脚下“凭空消失”。

**提示 2**：请记住如果一个线程没有持有任何节点的锁，它就无法保证自上次检查以来数据结构发生了什么变化——在它后面可能已经插入了新的节点！

你的答案可以用伪代码或文字描述，只需清楚说明具体操作并覆盖所有重要情况即可。

---

## Practice Problem 1：MSI 缓存一致性协议（补充示例）

### Slide 11 · Practice Problem 1：MSI 协议状态图与另一组双核操作序列

![Slide 11：Practice Problem 1 MSI 缓存一致性协议状态图与状态追踪表](/assets/slides/written4/slide-11.jpg)

**MSI 缓存一致性协议（另一示例）**（MSI Coherence Protocol (Another Example)）

**PRACTICE PROBLEM 1：**

下面给出 **MSI 协议**的状态转移图（图形与 Slide 01 完全一致：绿色实线表示本地处理器操作 `PrRd` / `PrWr` 及发起的总线事务 `BusRd` / `BusRdX`；红色虚线表示总线监听到的远端事务 `BusRd` / `BusRdX` 及本地响应 `BusWB` / `--`）。

考虑处理器 1 和处理器 2（表格中记为 `P0` 与 `P1`）执行的如下操作序列。假设每个处理器都拥有一个运行 MSI 协议的本地缓存，且每个缓存可以存储两个缓存行的数据（足以同时容纳 `X` 和 `Y`）。为简化起见，请假设变量 `X` 和 `Y` 各自占据一整个缓存行。

请填写下表，标明每次操作后 `P0` 和 `P1` 本地缓存中缓存行 `X` 和 `Y` 的状态。我们已给出前四行作为示例：

| Operation | P0 X state | P1 X state | P0 Y state | P1 Y state |
| :--- | :---: | :---: | :---: | :---: |
| `P0 LOAD X` | `S [MISS]` | `I` | `I` | `I` |
| `P0 LOAD X` | `S [HIT]` | `I` | `I` | `I` |
| `P1 STORE Y` | `S` | `I` | `I` | `M [MISS]` |
| `P1 STORE X` | `I` | `M [MISS]` | `I` | `M` |
| `P1 LOAD Y` | | | | |
| `P1 STORE Y` | | | | |
| `P1 LOAD Y` | | | | |
| `P0 STORE X` | | | | |
| `P0 STORE Y` | | | | |

---

## Practice Problem 2：愤怒的学生（Angry Students）

### Slide 12 · Practice Problem 2：结构体数组 `students` 与双线程模拟代码

![Slide 12：Practice Problem 2 愤怒的学生（Angry Students）程序代码](/assets/slides/written4/slide-12.jpg)

**愤怒的学生**（Angry Students）

**PRACTICE PROBLEM 2：**

你的朋友正在开发一款游戏，游戏里有一大群愤怒的学生因为教授出太长的考试卷而追着教授跑。由于模拟学生的计算开销很大，你的朋友决定并行化这部分计算：用一个线程计算并更新学生的位置（position），用另一个线程模拟学生的愤怒值（angriness）。游戏中 `N` 名学生的状态存储在下方代码的全局数组 `students` 中：

```cpp
struct Student {
    float position;   // assume position is 1D for simplicity
    float angriness;
};

Student students[N];

////////////////////////////////

void update_positions() {
    for (int i=0; i<N; i++) {
        students[i].position = compute_new_position(i);
    }
}

void update_angriness() {
    for (int i=0; i<N; i++) {
        students[i].angriness = compute_new_angriness(i);
    }
}

////////////////////////////////

// ... initialize students here

std::thread t0, t1;
t0 = std::thread(update_positions);
t1 = std::thread(update_angriness);
t0.join();
t1.join();
```

问题见下一页……

---

### Slide 13 · Practice Problem 2A & 2B：伪共享成因分析与程序修改

![Slide 13：Practice Problem 2A 性能问题分析与 2B 内存布局改进要求](/assets/slides/written4/slide-13.jpg)

**A.** 由于线程 0 和线程 1 之间没有任何同步，你的朋友期望在采用 **64 字节缓存行**、基于失效（Invalidation-based）缓存一致性的双核处理器上获得接近完美的 $2\times$ 加速比。当程序没有达到这一加速比时，她大为震惊。为什么会出现这种情况？（本题假设内存带宽足以让两个核心保持忙碌——“代码受限于带宽”不是本题寻找的答案。）**提示**：请思考 C 结构体在内存中的布局方式。

**B.** 修改程序以解决这一性能问题。你可以自由修改代码与数据结构，但**不允许改变每个线程执行的计算内容**，且你的方案**不应显著增加程序占用的内存总量**。你只需用伪代码描述解决方案即可（不要求是可编译代码）。

---

## Practice Problem 3：统计粉丝投票（Counting Fan Votes）

### Slide 14 · Practice Problem 3：Bad Bunny 与 Olivia Rodrigo 的并行计票程序

![Slide 14：Practice Problem 3 统计粉丝投票背景描述与双线程计票代码](/assets/slides/written4/slide-14.jpg)

**统计粉丝投票**（Counting Fan Votes）

**PRACTICE PROBLEM 3：**

Bad Bunny 和 Olivia Rodrigo 合作编写了一个程序，用于统计粉丝对 Bad Bunny 2023 年专辑《*Nadie Sabe Lo Que Va a Pasar Mañana*》（《没人知道明天会发生什么》）中最佳歌曲的投票。Bad Bunny 实现了如下并行代码，从输入数组 `votes` 中统计每首歌的得票数，其中 `votes[i]` 表示投给专辑中第 `votes[i]` 首歌的一票（`votes[i] = 0` 表示投给专辑的第一首歌）。为简单起见，他将代码限制为仅统计专辑的前 `NUM_SONGS` 首歌。

Bad Bunny 的代码面向一台仅有**两个核心**的小型笔记本电脑，每个核心配有 **64 KB 私有缓存**。**这台机器采用 64 字节缓存行（提示：`sizeof(int) = 4` 字节）并使用 MSI 基于失效的缓存一致性协议。** Bad Bunny 的实现刻意采用屏障（Barrier）来避免使用细粒度锁，具体代码如下：

```cpp
int votes[N];                     // assume votes is initialized and N is a very large
int counts[NUM_SONGS];            // per-song counts
int partial_counts[2][NUM_SONGS]; // assume all counts are initialized to 0
                                  // assume partial_counts is 64-byte aligned.
                                  // (partial_counts[0][0] is at the start of a line)

////////////////////////// Code executed by thread 0 //////////////////////////
for (int i=0; i<N/2; i++)
    if (votes[i] < NUM_SONGS) // don't count vote if it's not in range
        partial_counts[0][votes[i]]++;

barrier(); // wait for both threads to reach this point

for (int i=0; i<NUM_SONGS; i++)
    counts[i] = partial_counts[0][i] + partial_counts[1][i];

////////////////////////// Code executed by thread 1 //////////////////////////
for (int i=N/2; i<N; i++)
    if (votes[i] < NUM_SONGS) // don't count vote if it's not in range
        partial_counts[1][votes[i]]++;

barrier(); // wait for both threads to reach this point
```

**问题从下一页开始……**

---

### Slide 15 · Practice Problem 3A：`NUM_SONGS = 8` 对比 `NUM_SONGS = 16`

![Slide 15：Practice Problem 3A Bad Bunny 与 Olivia 的性能优化思路对比](/assets/slides/written4/slide-15.jpg)

**A.**（4 分）Bad Bunny 在 1000 万条粉丝投票的输入上运行他的代码（`N = 10,000,000`），以计算专辑前 8 首歌的得票统计（`NUM_SONGS = 8`）。当他发现程序获得的加速比远低于线性加速时大吃一惊，沮丧地看着 Olivia 说：“糟了，我为了避免用锁反倒把自己坑了。我觉得我得彻底重构代码来消除负载不均（Load Imbalance）。”Olivia 看了一眼说：“这主意不太对吧？我觉得提升性能最简单的办法，就是改为统计专辑前 16 首歌的结果（`NUM_SONGS = 16`）。那样你应该就能获得接近线性的加速比了。”在这台电脑上，**谁的方案会带来更好的性能？为什么？**

- **圈选其一**：`Bad Bunny` / `Olivia`
- **解释**：

---

### Slide 16 · Practice Problem 3B：Kayvon 教授的 2000 页幻灯片投票扩展

![Slide 16：Practice Problem 3B Kayvon 教授的幻灯片投票场景与伪代码答题框架](/assets/slides/written4/slide-16.jpg)

**B.**（8 分）几周后，Kayvon 教授偶遇 Bad Bunny 并说道：“*嗨 Bunny 先生，Olivia 告诉我你有一段统计粉丝投票的代码，而且你们俩修好了它，让它在双核上实现了线性扩展。我想在我的 Twitter 上搞个小投票，看看我的 CS149 课程幻灯片哪一页最受欢迎。能把那段代码发给我吗？*”Kayvon 教授发起了 Twitter 投票，但由于人气不高，只收集到了 5,000 张粉丝投票（`N = 5,000`），而他的 CS149 幻灯片共有 2000 页（他在 Bad Bunny 的代码中把 `NUM_SONGS` 重命名为 `NUM_SLIDES`）。当 Kayvon 教授以 `NUM_SLIDES = 2000` 运行该代码时，获得的加速比远不到 2。请改进现有代码，使其在较大的幻灯片数量下也能实现接近线性的扩展。（请提供伪代码作为回答的一部分——**不要求是可编译的 C 代码，但必须清楚标明屏障的位置以及线程 0 和线程 1 各自执行的操作。**）

```cpp
float votes[N];                    // assume input is initialized and N is a very large
int   counts[NUM_SLIDES];          // output counts
int   partial_counts[2][NUM_SLIDES]; // assume partial_counts are initialized to 0
                                   // assume partial_counts is 64-byte aligned.

////////////////////////// Code executed by thread 0 //////////////////////////


////////////////////////// Code executed by thread 1 //////////////////////////
```

---

## Practice Problem 4：缓存一致性与伪共享（Cache Coherence and False Sharing）

### Slide 17 · Practice Problem 4：双核 `counter[i]` 自增测试程序

![Slide 17：Practice Problem 4 缓存一致性与伪共享代码与双核平台设定](/assets/slides/written4/slide-17.jpg)

**缓存一致性与伪共享**（Cache Coherence and False Sharing）

**PRACTICE PROBLEM 4：**

考虑以下程序：

```cpp
void worker(int* counter) { // each thread runs this function

    barrier();

    // <--- invalidate caches: assume all lines in all caches are
    //      invalidated here after leaving barrier --->

    for (int i=0; i<NUM_ITERS; i++)
        (*counter)++; // work here (load + incr + store)
}

void test(int num_threads) {
    std::thread threads[MAX_THREADS];
    int         counter[MAX_THREADS]; // Assume this is aligned on a cache line boundary

    for (int i=0; i<num_threads; i++)
        threads[i] = std::thread(worker, &counter[i]); // spawn thread
    for (int i=0; i<num_threads; i++)
        threads[i].join(); // wait for thread to terminate
}
```

考虑以 `num_threads = 2` 调用 `test()`。

假设代码运行在一台满足如下条件的双核处理器上：

- 每个核心拥有自己的私有缓存；
- 缓存使用 **MSI 协议**来实现一致性。参考用 MSI 状态转移图见下一页。

**题目在下一页继续……**

---

### Slide 18 · Practice Problem 4：MSI 状态机与内存周期计费假设

![Slide 18：Practice Problem 4 MSI 状态图与周期计费规则](/assets/slides/written4/slide-18.jpg)

页面上方给出了完整的 **MSI 状态转移图**（与 Slide 01 相同：绿色实线标注本地处理器操作 `PrRd` / `PrWr` 及发起的总线事务 `BusRd` / `BusRdX`，红色虚线标注远端总线事务及本地写回 `BusWB` / `--`，各转换旁留有下划线供填写发生次数）。

在回答接下来的问题时，请遵循以下假设：

- 你只需分析对 `counter` 数组的内存引用；
- 假设所有算术运算均免费，本题只需考虑内存操作；
- **假设总线访问协议保证：一个核心先完整执行包含内存读与随后内存写的整条 C 语句（见注释 `// work here`），然后才允许另一个核心发起总线事务；**
- **假设在一个核心执行 `for` 循环相邻两次迭代之间，另一个核心也能够执行其 `for` 循环的 1 次迭代；**
- 每次处理器动作（图中以绿色标注的 `PrRd`、`PrWr`）耗时 **1 个周期**（例如：一次命中的 `PrWr` 耗时 1 个周期）；
- 每次总线事务（图中以红色标注的 `BusRd`、`BusRdX`、`BusWB`）耗时 **10 个周期**。（具体而言：产生 `BusRdX` 的 `PrWr` 总共耗时 $1 + 10 = 11$ 个周期；产生 `BusRdX` 且触发远端缓存 `BusWB` 写回的 `PrWr` 需要 $1 + 10 + 10 = 21$ 个周期。）
- 没有其他操作会修改缓存状态；
- 仅考虑在 `<invalidate caches>` 之后发生的操作。

**题目在下一页继续……**

---

### Slide 19 · Practice Problem 4A & 4B：4 字节 vs 8 字节缓存行周期与状态转换统计

![Slide 19：Practice Problem 4A（4 字节缓存行）与 4B（8 字节缓存行）题目要求](/assets/slides/written4/slide-19.jpg)

**A.**（13 分）在采用如下缓存组织方式时，内存系统执行其中一个线程的 `worker` `for` 循环需要多少个周期？并在状态图上列出各类一致性协议状态转换各自发生的次数：

- 16 字节缓存容量；
- 全相联缓存（任意缓存行可放置在任意位置，无冲突缺失）；
- **4 字节缓存行大小**。

**B.**（12 分）在采用如下缓存组织方式时，内存系统执行其中一个线程的 `worker` `for` 循环需要多少个周期？并在状态图上列出各类一致性协议状态转换各自发生的次数：

- 16 字节缓存容量；
- 全相联缓存（任意缓存行可放置在任意位置，无冲突缺失）；
- **8 字节缓存行大小**。

---

## Practice Problem 5：ISPC 在多核 MSI 下的缓存一致性（Cache Coherence）

### Slide 20 · Practice Problem 5：`ispc_sinx()` 源码与四核 MSI 平台设定

![Slide 20：Practice Problem 5 ispc_sinx 源码与四核 32 字节缓存行 MSI 平台设定](/assets/slides/written4/slide-20.jpg)

**缓存一致性**（Cache Coherence）

**PRACTICE PROBLEM 5：**

你对下面这段 `ispc_sinx()` 的 ISPC 代码已经非常熟悉（它就是课堂上讲过的例子）：

```cpp
export void ispc_sinx(
    uniform int N,
    uniform int terms,
    uniform float* x,
    uniform float* result) // Assume result is aligned on a cache line boundary
{
    foreach (i = 0 ... N)
    {
        float value = x[i];

        // compute first 'terms' terms of sin(value) here...

        result[i] = value;
    }
}
```

假设该代码运行在一台四核处理器上，满足以下条件：

- 每个核心拥有自己的私有缓存；
- 缓存容量无限大；
- **32 字节缓存行大小**；
- 缓存使用 **MSI 协议**来实现一致性。参考用 MSI 状态图见下一页。

**题目在下一页继续……**

---

### Slide 21 · Practice Problem 5A：MSI 状态图与单 Gang 执行无一致性问题分析

![Slide 21：Practice Problem 5A MSI 状态图与单 Gang ISPC 映射分析](/assets/slides/written4/slide-21.jpg)

页面上方附有参考用的 **MSI 协议状态转移图**（与 Slide 01 相同，包含 `M`、`S`、`I` 三个状态间的本地绿色实线与远端红色虚线转移）。

**A.** 根据你对 ISPC 编译器如何将一组（Gang）程序实例（Program Instances）映射到硬件资源的了解，并假设程序仅运行**单个 Gang** 的程序实例，请解释为什么在当前问题设定下缓存一致性并不是一个特别相关的问题。换句话说，为什么无需担心不同核心之间维持数组 `result` 各部分的一致性？

---

### Slide 22 · Practice Problem 5B：4 核交错写入 `result` 数组的周期与状态转换统计

![Slide 22：Practice Problem 5B 四核线程交错执行 ISPC 实例的周期核算题](/assets/slides/written4/slide-22.jpg)

**B.** 现在设想你重新实现了 ISPC 编译器，使得每个程序实例的逻辑由四核处理器上**不同核心上的不同线程**分别执行。（**ISPC Gang 大小为 4。**）

请采用以下假设：

- 核心上的每次处理器动作（图中绿色显示的 `PrRd`、`PrWr`）耗时 **1 个周期**（例如：一次命中的 `PrWr` 耗时 1 个周期）；
- 每次总线事务（图中红色显示的 `BusRd`、`BusRdX`、`BusWB`）耗时 **10 个周期**。（具体而言：产生 `BusRdX` 的 `PrWr` 总耗时为 $1 + 10 = 11$ 个周期；产生 `BusRdX` 并触发远端缓存 `BusWB` 写回的 `PrWr` 需要 $1 + 10 + 10 = 21$ 个周期。）
- 跨核心的总线事务与写回刷新（Flushes）完全串行化；
- 没有其他操作会修改缓存状态；
- 仅考虑对 `result` 数组的写操作；
- 所有缓存行初始均处于无效状态（`I`）。

考虑程序实例执行以下将数组元素**交错（Interleaves）分配给各程序实例**的循环（注意我们已将 `foreach` 改写为普通 `for` 循环）：

```cpp
// Assume N = 32, programCount = 4
for (uniform int loop_i=0; loop_i<N; loop_i+=programCount)
{
    int i = loop_i + programIndex;
    // do work for iteration i here...

    result[i] = ...
}
```

请假设尽管这些程序实例位于并行运行的不同线程上，它们在循环中以相同速度推进，且它们的写操作严格交错进行（实例 0 写入 `result[0]`，接着实例 1 写入 `result[1]`，接着实例 2 写入 `result[2]`，接着实例 3 写入 `result[3]`，接着实例 0 写入 `result[4]`，依此类推）。

在这些假设下，给定上述代码，处理器访问 `result` 数组总共需要多少个周期？**请记住 `result` 的每个元素占 4 字节，缓存行大小为 32 字节，且缓存容量无限大。** 请列出各种一致性协议状态转换各自发生的次数（例如：“发生 X 次 `I->M` 转换，Y 次 `S->M` 转换”等）。你的答案应当涵盖**所有核心在全部迭代中完成整个 Gang 工作**的总开销。

---

### Slide 23 · Practice Problem 5C：4 核分块写入 `result` 数组的周期与状态转换统计

![Slide 23：Practice Problem 5C 四核分块分配执行 ISPC 实例的代码与统计题](/assets/slides/written4/slide-23.jpg)

**C.** 现在设想将程序改为对数组元素采用**分块分配**（Blocked Assignment）给各个程序实例。在与 B 问相同的假设下（即改写 ISPC 为每个实例对应一个独立线程），给定下方代码，处理器访问 `result` 数组总共需要多少个周期？请列出各种一致性协议状态转换各自发生的次数。你的答案同样应当涵盖所有核心在全部迭代中完成整个 Gang 工作的总开销。

```cpp
// Assume N = 32, programCount = 4;
uniform int count = N / programCount;
int start = programIndex * count;
for (uniform int loop_i=0; loop_i<count; loop_i++)
{
    int i = start + loop_i;
    // do work for iteration i here...
    result[i] = ...
}
```

---

## Practice Problem 6：并发双向链表（Concurrent Linked Lists）

### Slide 24 · Practice Problem 6A：有序双向链表与三组并发单元测试

![Slide 24：Practice Problem 6A 并发有序双向链表示意图与三组单元测试](/assets/slides/written4/slide-24.jpg)

**并发链表**（Concurrent Linked Lists）

**PRACTICE PROBLEM 6：**

考虑一个**有序双向链表**（SORTED doubly-linked list），支持以下操作：

- `insert_head`：从表头开始遍历链表。其实现采用与课堂所讲相同的**交替持锁**（Hand-over-Hand Locking）。
- `delete_head`：从表头开始遍历并删除节点，同样采用与课堂所讲相同的交替持锁。
- `insert_tail`：从表尾开始**反向**遍历链表并插入节点，采用与 `insert_head` **相反方向**的交替持锁顺序。

- **双向链表初始图示**：五个圆角矩形节点按升序通过双向弧形指针依次相连：`0 <-> 3 <-> 6 <-> 7 <-> 14`。

**A.** 你的朋友编写了三个单元测试，每个测试都在上图所示链表上并发执行一对操作：

- Test 1：`insert_head(2), delete_head(14)`
- Test 2：`insert_head(12), delete_head(6)`
- Test 3：`insert_head(13), insert_tail(4)`

前两个单元测试都无误完成，但第三个测试出了严重问题，无法以正确答案终止。请描述观察到的行为，并解释该问题为何发生。（所有单元测试都从上图所示的链表状态开始执行。）

---

### Slide 25 · Practice Problem 6B：使用 `trylock()` 修复并避免活锁

![Slide 25：Practice Problem 6B 基于 trylock 修复并发双向链表问题并避免活锁](/assets/slides/written4/slide-25.jpg)

**B.** 设想该系统中的锁不仅支持 `lock()` 和 `unlock()`，还支持通过调用 `trylock()` 查询并尝试获取锁的状态（如果锁空闲，该调用获取锁并返回 `true`；如果锁当前已被占用，则立即返回 `false`——不会阻塞）。借助这一功能，请描述如何修复你在 A 问中指出的问题？你的答案必须**避免活锁**（Livelock），但可以允许存在饥饿（Starvation）的可能性。

---

## Practice Problem 7：深入思考 `atomicMin`（Thinking About AtomicMin）

### Slide 26 · Practice Problem 7：`atomicMin1` 与 `atomicMin2` 两种实现对比

![Slide 26：Practice Problem 7 CAS 定义与 atomicMin1/atomicMin2 代码清单](/assets/slides/written4/slide-26.jpg)

**深入思考 `atomicMin`**（Thinking About AtomicMin）

**PRACTICE PROBLEM 7：**

考虑下面实现的两个 `atomicMin` 版本。作为参考，下面也给出了 `atomicCAS()` 的定义。

```cpp
// As a reminder CAS() performs this logic atomically
int CAS(int* addr, int compare, int val) {
    int old = *addr;
    *addr = (old == compare) ? val : old;
    return old;
}

int atomicMin1(int* addr, int val) {
    int old = *addr;
    int new = min(old, val);
    while (atomicCAS(addr, old, new) != old) {
        old = *addr;
        new = min(old, val);
    }
}

int atomicMin2(int *addr, int val) {
    while (1) {
        int old = *addr;
        int new = min(old, val);
        if (new == old)
            return old;
        if (atomicCAS(addr, old, new) == old)
            return new;
    }
}
```

（注：原页印刷版在 `atomicMin2` 末尾多出一个 `}` 排版笔误，上文代码已保持正确的大括号匹配。）

**问题见下一页……**

---

### Slide 27 · Practice Problem 7：递减 vs 递增输入下 `atomicMin2` 相对 `atomicMin1` 的性能对比

![Slide 27：Practice Problem 7 两种初始化方式下 atomicMin2 与 atomicMin1 相对性能分析](/assets/slides/written4/slide-27.jpg)

考虑下面这段使用 `atomicMin` 操作的代码。现在我们暂不告诉你它底层实现为 `atomicMin1` 还是 `atomicMin2()`——由你马上来判断！

```cpp
int globalMin = VERY_LARGE; // initial to very big number
int values[VERY_LARGE];

// initialize values here...

// assume this code is parallelized across many threads with
// iterations of the loop INTERLEAVED across the threads.
for (int i=0; i<VERY_LARGE; i++) {
    atomicMin(&globalMin, values[i]);
}
```

考虑在数组 `values` 的两种可能初始化方式上运行这段代码：第一种初始化假设 `values[i] = VERY_LARGE - i`；第二种初始化假设 `values[i] = i`。假设该代码运行在一台拥有大量核心的处理器上，每个核心都有自己的私有缓存，且运行 **MSI 缓存一致性协议**。考察使用 `atomicMin2` 相对于使用 `atomicMin1` 的相对性能。

你预期 `atomicMin2` 相对于 `atomicMin1` 的性能优势在**第一种**数据初始化下更大，还是在**第二种**数据初始化下更大？为什么或为什么不是？

---

## Practice Problem 8：The Eras Tour 来到斯坦福（The Eras Tour Comes to Stanford）

### Slide 28 · Practice Problem 8：并行半透明线段渲染程序代码

![Slide 28：Practice Problem 8 The Eras Tour 并行像素线段渲染源码](/assets/slides/written4/slide-28.jpg)

**The Eras Tour 来到斯坦福**（The Eras Tour Comes to Stanford）

**PRACTICE PROBLEM 8：**

Taylor Swift 决定为她的 Eras Tour 巡演增加最后一站——在 NVIDIA 礼堂为 CS149 的学生举办一场专场演出。受 Assignment 3 的启发，制作团队决定编写一个并行程序，在 Taylor 身后的大屏幕上渲染方向随机的半透明线段。**在下面的代码中，假设函数 `renderImage` 中的循环体被并行化到四个线程上，并运行在一台四核处理器上。**

```cpp
// global variables
float pixels[HEIGHT][WIDTH];      // pixels initialized to 0.0
Lock  pixelLocks[HEIGHT][WIDTH];  // per-pixel locks

// draws semi-transparent line connecting the pixels
// xstart, ystart are the starting pixel for the line
// xend, yend are the ending pixel for the line
//
// *** IMPORTANT *** there is no guarantee that xstart <= xend or ystart <= yend
void renderLine(int xstart, int ystart, int xend, int yend) {
    int xcur = xstart;
    int ycur = ystart;

    while (xcur != xend && ycur != yend) {

        LOCK(&pixelLocks[xcur][ycur]);    // lock the lock
        pixels[xcur][ycur] += 0.1f;       // read-modify write
        UNLOCK(&pixelLocks[xcur][ycur]);  // unlock the lock

        // get next pixel to paint in the line
        int xnext, ynext;
        nextPixel(xcur, ycur, &xnext, &next); // 注：原题印刷如此，意图为 &ynext

        xcur = xnext;
        ycur = ynext;
    }
}

void renderImage() {

    // **** assume the body of this loop is parallelized across threads
    // (local variables defined in the loop body are per-thread variables) ****
    for (int i=0; i<NUM_LINES; i++) {
        int xstart, ystart, xend, yend;

        // assume this method generates random line endpoints (xstart, ystart)
        // and (xend, yend) within (0,0) and (WIDTH,HEIGHT)
        createRandomLine(&xstart, &ystart, &xend, &yend);
        renderLine(xstart, ystart, xend, yend);
    }
}
```

**问题从下一页开始……**

---

### Slide 29 · Practice Problem 8A：单像素加锁版本是否会死锁？

![Slide 29：Practice Problem 8A 单像素加锁版本死锁判定题](/assets/slides/written4/slide-29.jpg)

**A.** 就在演出开始前，一名工作人员跑来对 Taylor 说：“我们可能有麻烦了，我觉得舞台背景的渲染算法会发生死锁。”这名工作人员说得对吗？为什么对或为什么不对？如果工作人员说得对（即确实可能发生死锁），请描述你会如何修改代码以消除死锁，同时保留代码的细粒度加锁特性。

- **圈选其一**：`Yes` / `No`
- **解释**：

---

### Slide 30 · Practice Problem 8B：低竞争场景下 `LOCK_A`（TS）与 `LOCK_B`（TTS）性能对比

![Slide 30：Practice Problem 8B 百万级像素图像下 LOCK_A 与 LOCK_B 效率对比](/assets/slides/written4/slide-30.jpg)

**B.** 请假设你已经正确解决了 A 问。现在进一步假设所生成的图像非常大（包含数百万像素），且运行这四个线程的四核处理器采用 **MSI 缓存一致性协议**来保持各核心私有缓存的一致性。

回忆 A 问中的设定：所有 `NUM_LINES` 条线段的端点都是随机生成的，且有四个线程并行执行 `renderImage` 中的循环迭代。在这些条件下，请给出**一条理由**，说明为什么在此工作负载上运行该程序时，使用下方的 `LOCK_A` 很可能比 `LOCK_B` **更高效**。请结合当前工作负载的特性来论证你的答案。

```cpp
// standard atomic compare-and-swap operation from class
// assume this entire function is carried out atomically as a single operation
int CAS(int* mem, int compare, int val) {
    int old = *mem;
    *mem = (old == compare) ? val : old;
    return old;
}

void LOCK_A(int* lk) {
    while (CAS(lk, 0, 1) == 1);
}

void LOCK_B(int* lk) {
    while (true) {
        while (*lk != 0);
        if (CAS(lk, 0, 1) == 1) // 注：原题印刷如此，标准 TTS 逻辑意图为 == 0
            return;
    }
}
```

---

### Slide 31 · Practice Problem 8C：Travis Kelce 修改为双像素加锁后的死锁分析

![Slide 31：Practice Problem 8C 双像素加锁 renderLine 修改版与死锁判定题](/assets/slides/written4/slide-31.jpg)

**C.** 假设 A 问中的问题已经妥善解决，演出顺利进行，CS149 的同学们嗨翻了全场！中场休息时，Taylor 的男友 Travis Kelce 溜进后台，希望能为演出出一份力，于是修改了程序中的 `renderLine()` 函数，以改变大屏幕上的线条图案，修改后的代码如下：

```cpp
// *** IMPORTANT *** there is no guarantee that xstart <= xend or ystart <= yend
void renderLine(int xstart, int ystart, int xend, int yend) {
    int xcur = xstart;
    int ycur = ystart;

    while (xcur != xend && ycur != yend) {
        // get next pixel to paint in the line
        int xnext, ynext;
        nextPixel(xcur, ycur, &xnext, &ynext);

        LOCK(&pixelLocks[xcur][ycur]);
        LOCK(&pixelLocks[xnext][ynext]);

        // fabs() is floating-point absolute value
        if (fabs(pixels[xcur][ycur] - pixels[xnext][ynext]) < 0.5)
            pixels[xcur][ycur] -= 0.1f; // read-modify write
        else
            pixels[xcur][ycur] += 0.1f; // read-modify write

        UNLOCK(pixelLocks[xcur][ycur]);
        UNLOCK(pixelLocks[xnext][ynext]);

        xcur = xnext;
        ycur = ynext;
    }
}
```

就在下半场开演前，工作人员再次跑来对 Taylor 说：“*很抱歉又打扰您，Taylor，但 Travis Kelce 改了渲染算法，现在它可能会死锁。*”这名工作人员说得对吗？为什么对或为什么不对？如果工作人员说得对（即确实可能死锁），请精确描述你会如何修改代码来消除死锁，同时保留代码的细粒度加锁特性。

- **圈选其一**：`Yes` / `No`
- **解释**：

---

### Slide 32 · Practice Problem 8D：用单个 `atomic { ... }` 事务块替代显式锁

![Slide 32：Practice Problem 8D 使用单个 atomic 块改写 renderLine](/assets/slides/written4/slide-32.jpg)

**D.** 临近演出尾声，Taylor 停下来告诉台下的 CS149 观众，今晚我们要做点特别的事：“*我有一个问题……（I have a Question...?）设想你无法使用锁 API，但可以在 C 问的代码中添加单个 `atomic` 代码块。请在下方 `renderLine` 代码中加入 `atomic {...}`，使其完成与 C 问相同的逻辑，同时支持最大并发度、保证线程安全且无死锁。*”

```cpp
void renderLine(int xstart, int ystart, int xend, int yend) {
    int xcur = xstart;
    int ycur = ystart;

    while (xcur != xend && ycur != yend) {

        // get next pixel to paint in the line
        int xnext, ynext;
        nextPixel(xcur, ycur, &xnext, &ynext);

        if (fabs(pixels[xcur][ycur] - pixels[xnext][ynext]) < .5) {

            pixels[xcur][ycur] -= 0.1f; // read-modify write

        } else {

            pixels[xcur][ycur] += 0.1f; // read-modify write

        }

        xcur = xnext;

        ycur = ynext;
    }
}
```

---

## Practice Problem 9：细粒度同步（Fine Grained Synchronization）

### Slide 33 · Practice Problem 9A：Harry Kane 点球模拟与 `barrier()` 正确性作用

![Slide 33：Practice Problem 9A Harry Kane 点球模拟 CAS 代码与屏障作用题](/assets/slides/written4/slide-33.jpg)

**细粒度同步**（Fine Grained Synchronization）

**PRACTICE PROBLEM 9：**

英格兰足球巨星 Harry Kane 开始备战下一届世界杯，他开发了一个用于模拟点球射门的算法。该算法通过在每个线程中运行函数 `simulate_random_kick()` 来并行模拟大量点球。程序运行结束后，会打印出找到的最低射门高度，好让 Harry 在今后的训练中有一个明确的目标。

下面的代码使用了课堂上讨论过的函数 `atomicCAS`。为方便起见，下面给出了 `atomicCAS` 的定义，但**请牢记这是一个在缓存一致性协议中被视为写操作的原子操作**。

```cpp
// REMEMBER THIS IS EXECUTED ATOMICALLY
int atomicCAS(int* addr, int compare, int val) {
    int old = *addr;
    *addr = (old == compare) ? val : old;
    return old;
}

int lowest_so_far; // shared global variable among threads,
                   // holds lowest height so far in centimeters

void thread_main() { // assume this code is run by many threads

    float ball_height;

    for (int i=0; i<1000000; i++) {
        simulate_random_kick(&ball_height); // runs a sim that fills in ball height
        int old_lowest = lowest_so_far;
        int min_height = min(ball_height, old_lowest);
        while (atomicCAS(&lowest_so_far, old_lowest, min_height) != old_lowest) {
            old_lowest = lowest_so_far;
            min_height = min(ball_height, old_lowest);
        }
    }

    barrier(); // a regular barrier across all threads

    if (get_thread_id() == 0) { // assume get_thread_id() behaves as expected
        printf("The lowest height is %d cm\n", lowest_so_far);
    }
}
```

**A.** 请用自己的语言描述程序中存在 `barrier()` 的**正确性原因**。（如果没有这个屏障，程序可能会怎样给出错误的结果？）

---

### Slide 34 · Practice Problem 9B & 9C：重计算 vs 轻计算负载下的扩展性与优化

![Slide 34：Practice Problem 9B（重计算模拟）与 9C（轻量模拟）的加速比分析与改进](/assets/slides/written4/slide-34.jpg)

**B.** 设想 `simulate_random_kick()` 是一个计算开销极其高昂的函数，单次调用需要超过 1 秒钟，且所有调用耗时相同。请说明你认为该程序在采用基于失效的缓存一致性协议的多核处理器上能否获得接近完美的加速比？为什么能或为什么不能？如果你认为有办法显著提高其加速比，请描述你会如何改进代码（粗略伪代码即可）。

**C.** 现在设想 `simulate_random_kick()` 是一个非常轻量的函数，仅需区区几条指令即可完成，且所有调用耗时相同。请说明你认为该程序在采用基于失效的缓存一致性协议的高核心数多核处理器上能否获得接近完美的加速比？为什么能或为什么不能？如果你认为有办法显著提高其加速比，请描述你会如何改进代码（粗略伪代码即可）。

---

### Slide 35 · Practice Problem 9D：同步保存最低射门高度与对应视频时的正确性缺陷

![Slide 35：Practice Problem 9D 更新最低射门高度及对应视频 lowest_vid 的竞态问题](/assets/slides/written4/slide-35.jpg)

**D.** 现在考虑 `simulate_random_kick` 同时输出最低球高和该次模拟射门视频（供 Harry 观看）的情形。**Harry 实现了如下程序，意图与之前一样打印最低射门高度，同时还将对应的视频保存到磁盘。** 更新后的代码如下：

```cpp
int lowest_so_far; // shared global variable among threads,
                   // holds lowest height so far in centimeters

Video lowest_vid;

void thread_main() { // assume this code is run by many threads

    float ball_height;
    Video vid;

    for (int i=0; i<1000000/num_threads(); i++) {
        // runs a sim that fills in ball height and corresponding video
        simulate_random_kick(&ball_height, &vid);

        int old_lowest = lowest_so_far;
        int min_height = min(ball_height, old_lowest);

        while (atomicCAS(&lowest_so_far, old_lowest, min_height) != old_lowest) {
            old_lowest = lowest_so_far;
            min_height = min(ball_height, old_lowest);
        }

        if (ball_height == min_height) {
            lowest_vid = vid;
        }
    }

    barrier(); // a regular barrier across all threads

    if (get_thread_id() == 0) { // assume get_thread_id() behaves as expected
        printf("The lowest height is %d cm\n", lowest_so_far);
        saveFile(lowest_vid);
    }
}
```

**请描述这段代码中存在的正确性问题。**

---

### Slide 36 · Practice Problem 9E：用普通互斥锁实现并最小化临界区时间

![Slide 36：Practice Problem 9E 使用 lock/unlock 最小化临界区时间的伪代码题](/assets/slides/written4/slide-36.jpg)

**E.**（5 分）设想你要解决与上一问（注：原题编号沿用旧试卷写作 3D，实际指本大题 D 问）相同的问题，但你没有 `atomicCAS`，而是可以通过 `lock()` 和 `unlock()` 使用普通互斥锁。请用伪代码写出一个能够正确得到结果的方案，同时**尽量减少处于临界区内的时间**。你的答案不需要重写整个算法，只需给出 `for` 循环的循环体即可。

---

## Practice Problem 10：棘手的小图（Tricky Little Graphs）

### Slide 37 · Practice Problem 10：无向图邻域加锁更新与 Graph A / Graph B 死锁判定

![Slide 37：Practice Problem 10 无向图邻域更新代码与 Graph A / Graph B 邻接表图示](/assets/slides/written4/slide-37.jpg)

**棘手的小图**（Tricky Little Graphs）

**PRACTICE PROBLEM 10：**

```cpp
struct Graph_node {
    Lock  lock;
    float value;
    int   num_edges;    // number of edges connecting to node (its degree)
    int*  neighbor_ids; // array of indices of adjacent nodes
};

// a graph is a list of nodes, just like in assignment 3
Graph_node graph[MAX_NODES];
```

考虑上方代码所示的无向图表示结构。

你的老板要求你编写一个程序，以原子方式更新每个图节点的 `value` 字段，将其设为所有相邻节点 `value` 的平均值。为了执行该更新，程序必须获取当前节点及所有相邻节点的锁。代码实现如下：

```cpp
void update(int id) {
    Graph_node* n = &graph[id];
    LOCK(n->lock);
    for (int i=0; i<n->num_edges; i++)
        LOCK(graph[n->neighbor_ids[i]].lock);
    // now perform computation...
```

考虑在下方两张图上对**节点 0 和节点 1** 并行运行上述 `update` 代码。针对每一张图，判断是否会发生死锁，并说明原因。（注意：本题不要求你写出死锁的解决方案，但可以思考在仍然只能使用锁的前提下如何避免死锁——例如考虑改变获取锁的顺序。）

- **Graph A 图示与邻接数组**：
  - 图中包含 5 个顶点 `0, 1, 2, 3, 4`，绘出的无向边连接了 `(0,1), (0,2), (0,3), (0,4), (1,2), (1,3), (1,4), (3,4)`。
  - 图中标注的 `Values in neighbor_ids[]:`（注意顺序即加锁循环遍历顺序）：
    - `0: 3 4 2 1`
    - `1: 0 2 3 4`
    - `2: 0 1`
    - `3: 0 4 1`
    - `4: 0 3`
- **Graph B 图示与邻接数组**：
  - 图中包含 5 个顶点 `0, 1, 2, 3, 4`，构成一个五元环，无向边为 `(0,1), (1,2), (2,3), (3,4), (4,0)`。
  - 图中标注的 `Values in neighbor_ids[]:`：
    - `0: 1 4`
    - `1: 0 2`
    - `2: 1 3`
    - `3: 2 4`
    - `4: 0 3`

---

## Practice Problem 11：哈希表并行化（Hash Table Parallelization）

### Slide 38 · Practice Problem 11A：双线程逆序获取三把锁的正确性问题

![Slide 38：Practice Problem 11A 双线程 T0 与 T1 逆序获取三把锁的加锁序列](/assets/slides/written4/slide-38.jpg)

**哈希表并行化**（Hash Table Parallelization）

**PRACTICE PROBLEM 11：**

**A.** 考虑两个线程执行的如下加锁 / 解锁操作序列：

```cpp
        T0                                T1
==================                ==================

lock(l1);                         lock(l3);
lock(l2);                         lock(l2);
lock(l3);                         lock(l1);

// critical section               // critical section

unlock(l3);                       unlock(l1);
unlock(l2);                       unlock(l2);
unlock(l1);                       unlock(l3);
```

假设两个线程在进入临界区之前都必须同时获取全部三把锁，请描述运行这两个线程时可能发生的**正确性问题**。并请描述一种代码修改方案，在保持互斥性（继续保护临界区）的前提下修复该问题。

---

### Slide 39 · Practice Problem 11B：高并发双字符串原子插入 `tableInsert` 设计

![Slide 39：Practice Problem 11B 哈希表双字符串条件插入 tableInsert 代码模板](/assets/slides/written4/slide-39.jpg)

**B.** 下面给出了一个哈希表的实现（每个桶是一条链表）。该哈希表提供了一个名为 `tableInsert` 的函数，接收两个字符串，并且**仅当这两个字符串目前都不存在于哈希表中时**才将两者同时插入表中。请以**支持最大并发度**的方式实现下方的 `tableInsert`。你可以在任何需要的地方添加锁（按需修改结构体）。为简化起见，你的实现**不应**尝试在单条链表内部实现并发（注意我们并未给出 `findInList` 和 `insertInList` 的内部实现）。**小心，事情比看起来要复杂一点。除了 `hashFunction` 会将字符串均匀分布到 `0` 到 `NUM_BINS` 范围内之外，不要对它做任何其他假设。（提示：死锁！）**

```cpp
struct Node {
    string value;
    Node* next;
};

struct HashTable {
    Node* bins[NUM_BINS]; // each bin is a singly-linked list
};

int  hashFunction(string str);           // maps strings uniformly to [0-NUM_BINS]
bool findInList(Node* n, string str);    // return true is str is in the list
void insertInList(Node* n, string str);  // insert str into the list

bool tableInsert(HashTable* table, string s1, string s2) {
    int idx1 = hashFunction(s1);
    int idx2 = hashFunction(s2);
    bool result = false;


    if (!findInList(table->bins[idx1], s1) &&
        !findInList(table->bins[idx2], s2)) {

        insertToList(table->bins[idx1], s1);

        insertToList(table->bins[idx2], s2);

        result = true;
    }


    return result;
}
```

---

## Practice Problem 12：并发二叉搜索树（A Concurrent Binary Search Tree）

### Slide 40 · Practice Problem 12：边加锁（Edge-Locked）并发 BST 类定义

![Slide 40：Practice Problem 12 并发二叉搜索树 Edge / Node / BST 类声明](/assets/slides/written4/slide-40.jpg)

**一棵并发二叉搜索树**（A Concurrent Binary Search Tree）

**PRACTICE PROBLEM 12：**

在本题中，你将研究一种**将锁关联到树的边而不是节点**（Edges rather than Nodes）的二叉搜索树（BST）实现。边用 C++ 类 `Edge` 表示，声明如下：

```cpp
class Edge {
  private:
    Node *n;              // Pointer to BST node reachable along edge (or NULL)
    Lock plock;           // Lock associated with arc
  public:
    Node *get();          // Retrieve node pointer
    void set(Node *n);    // Set node pointer
    void lock();          // Acquire lock
    void unlock();        // Release lock
};
```

节点数据结构包含每个节点的值，以及通往其左右两棵子树的边：

```cpp
class Node {              // Nodes in BST
  public:
    Edge left, right;     // Edges to subtrees
    int value;            // Node value

    Node(int v) {         // constructor
        value = v;
        left.set(NULL);
        right.set(NULL);
    }
};
```

而树本身包含一条通往根节点的“边”（对于空树，根边的 `n` 字段为 `NULL`）：

```cpp
class BST {               // BST representation
  private:
    Edge root;
  public:
    // Insert value into BST
    bool insert(int val);

    // Remove maximum value node from BST, and assign its value to *val.
    // Return false if empty.
    bool remove_max(int *val);
};
```

---

### Slide 41 · Practice Problem 12：示例 BST `t` 及其插入与删除最大值的参考树形图

![Slide 41：Practice Problem 12 原始 BST t 与插入 140、删除最大值一次/两次后的边标号树形图](/assets/slides/written4/slide-41.jpg)

下面这棵我们称为 `t` 的 BST 标注了其所有弧（边）的编号。请注意，在二叉搜索树中，节点 $n$ 的左子树包含值**小于** $n$ 的节点，节点 $n$ 的右子树包含值**大于** $n$ 的节点。

作为参考：向 `t` 中正确插入值 `140` 会得到左下角的树；从 `t` 中正确移除最大值会得到正下方的树（注：原题文字写作“右下角”，实际排版中移除一次最大值位于下方中间，连续移除两次位于右下角）；同时我们也展示了连续两次移除最大元素后的结果。

四幅 BST 树形结构与边标号详述如下：

1. **原始 BST `t`**（`original BST t:`，共 5 个节点、11 条边）：
   - 根边 `E1` 指向根节点 `35`；
   - 节点 `35`：左连 `E2 -> 10`，右连 `E3 -> 100`；
   - 节点 `10`：左连 `E4 -> NULL`，右连 `E5 -> NULL`；
   - 节点 `100`：左连 `E6 -> 50`，右连 `E7 -> 150`；
   - 节点 `50`：左连 `E8 -> NULL`，右连 `E9 -> NULL`；
   - 节点 `150`：左连 `E10 -> NULL`，右连 `E11 -> NULL`。
2. **向 `t` 插入 `140` 后**（`after inserting 140 to t:`，左下角）：
   - 在原始 `t` 的基础上，节点 `150` 的左连边 `E10` 指向新节点 `140`，且节点 `140` 拥有两条空子边 `E12`（左）与 `E13`（右）。
3. **从 `t` 移除最大值后**（`after removing max from t:`，下方中间）：
   - 最大值节点 `150`（及其空边 `E10`、`E11`）被删除，节点 `100` 的右连边 `E7` 指向 `NULL`；其余结构不变（`E1->35`、`E2->10`、`E3->100`、`E6->50`）。
4. **从 `t` 移除最大值后再移除一次最大值后**（`after removing max from t, and then removing max again:`，右下角）：
   - 节点 `100` 被移除并由其左子树节点 `50` 替代：节点 `35` 的右连边 `E3` 直接指向 `50`，节点 `50` 的左右空边在图中标为 `E6`（左）与 `E7`（右）；左分支 `E2 -> 10`（含空边 `E4`、`E5`）不变。

---

### Slide 42 · Practice Problem 12：`BST::insert` 与 `BST::insert_sync` 源码

![Slide 42：Practice Problem 12 BST::insert 与 BST::insert_sync 实现代码](/assets/slides/written4/slide-42.jpg)

下面是向树中插入元素的函数。**它意图实现线程安全（但实际上可能安全，也可能不安全）。**

```cpp
// Top level insertion code (insert val into BST)
bool BST::insert(int val) {
    bool result = false;

    root.lock();
    result = insert_sync(&root, val);

    return result;
}

// insertion subroutine
bool BST::insert_sync(Edge *e, int val) {
    Node *n = e->get();
    if (n == NULL) {
        e->set(new Node(val));
        e->unlock();
        return true;
    }
    e->unlock();
    if (n->value == val) {
        return false;
    }
    Edge *next = (val < n->value) ? &n->left : &n->right;
    next->lock();
    return insert_sync(next, val);
}
```

---

### Slide 43 · Practice Problem 12：`BST::remove_max` 与 `BST::remove_max_sync` 源码

![Slide 43：Practice Problem 12 BST::remove_max 与 BST::remove_max_sync 实现代码](/assets/slides/written4/slide-43.jpg)

下面是移除树中最大元素的函数。（注意它始终向右孩子遍历，直到不再有右孩子为止。）**它意图实现线程安全（但实际上可能安全，也可能不安全）。**

```cpp
// Top level remove code. Returns true if a node exists, and fills in val
bool BST::remove_max(int* val) {
    root.lock();
    return remove_max_sync(root, *val); // 注：原题印刷如此，意图为 remove_max_sync(&root, val)
}

// removal subroutine
bool BST::remove_max_sync(Edge *e, int *val) {
    Node *n = e->get();
    if (n == NULL) {
        e->unlock();
        return false;
    }
    Edge *next = &n->right;
    next->lock();

    bool found = remove_max_sync(next, val);

    if (!found) {
        // Current node holds the maximum value since there
        // is no right child

        *val = n->value;

        // Replace this node with its left subtree
        Edge *left = &n->left;
        left->lock();
        e->set(left->get());
        left->unlock();
        delete n;
    }
    e->unlock();
    return true;
}
```

---

### Slide 44 · Practice Problem 12A & 12B：单线程 `insert(40)` 与 `remove_max()` 加锁/解锁序列

![Slide 44：Practice Problem 12A 与 12B 边加锁和解锁序列追踪题](/assets/slides/written4/slide-44.jpg)

**A.** 对于 BST `t`，假设一个线程执行调用 `t.insert(40)`。它会触发怎样的加锁与解锁序列？（请使用记号 `L1` 表示对边 `E1` 加锁，`U2` 表示对边 `E2` 解锁，依此类推。）

**B.** 对于原始的 BST `t`（未做任何额外插入），假设一个线程执行调用 `t.remove_max()`。它会触发怎样的加锁与解锁序列？

---

### Slide 45 · Practice Problem 12C：并发 `insert(140)` 与 `remove_max(&v)` 导致节点丢失

![Slide 45：Practice Problem 12C 并发插入 140 与删除最大值导致结果树仅剩四个节点](/assets/slides/written4/slide-45.jpg)

**C.** 从 BST `t` 出发，假设两个线程并发执行如下操作：

- **Thread 1**：`t.insert(140);`
- **Thread 2**：`int v; t.remove_max(&v);`

假设 Thread 1 先获取了边 `E1` 上的锁。请找出一组会导致最终生成的树**只包含四个节点**的双线程操作序列，并回答以下两小问：

- **(a)** 描述具体的加锁、解锁以及更新操作序列：
- **(b)** 画出（或用文字描述）最终得到的树。

---

### Slide 46 · Practice Problem 12D：并发 `remove_max(&v)` 与 `insert(200)` 的返回值集合

![Slide 46：Practice Problem 12D 并发删除最大值与插入 200 的所有可能结果分析](/assets/slides/written4/slide-46.jpg)

**D.** 从 BST `t` 出发，假设两个线程并发执行如下操作：

- **Thread 1**：`int v; t.remove_max(&v);`
- **Thread 2**：`t.insert(200);`

假设 Thread 1 先获取了边 `E1` 上的锁。请列出所有可能被赋给 `v` 的值，并解释为什么这就是全部可能结果的完整集合。

---

### Slide 47 · Practice Problem 12E：修复 `BST::insert_sync` 的并发缺陷

![Slide 47：Practice Problem 12E 修改 BST::insert_sync 消除并发缺陷并保持细粒度并发](/assets/slides/written4/slide-47.jpg)

**E.** 修改下面的插入代码，以消除你在前面找出的问题，**同时仍然允许细粒度并发**。

```cpp
bool BST::insert_sync(Edge *e, int val) {

    Node *n = e->get();

    if (n == NULL) {

        e->set(new Node(val));

        e->unlock();

        return true;
    }

    e->unlock();

    if (n->value == val) {

        return false;

    }

    Edge *next = val < n->value ? &n->left : &n->right;

    next->lock();

    return insert_sync(next, val);
}
```
