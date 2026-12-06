本页完整收录并忠实翻译 **Stanford CS149（Parallel Computing）书面作业 4（Written Assignment 4）** 的全部正式计分题（Graded Problems）与全部课后练习题（Practice Problems）。所有代码片段、指令序列、数据表、架构参数及官方原图均严格保留，便于逐题对照原版 PDF 进行推演与自测；如需查看全套推导解答与考场陷阱剖析，可随时切换至右上角 **[交互精学版 →](../guide/written4/)**。

---

## 书面作业 4（Written Assignment 4）：缓存一致性（MSI）、LL/SC、内存模型与细粒度并发数据结构

### Problem 1：MSI 缓存一致性协议热身（计正确性，25 分）

考虑双核处理器（P0、P1），每个核心配备遵循 **MSI 协议**的私有缓存，容量足以同时容纳缓存行 X 与 Y（假设变量 X 与 Y 各占一整个缓存行，MSI 状态机参考下方 Problem 2B 官方原图）。请填写下表中每次操作后 P0 与 P1 缓存中 X 与 Y 的状态及命中/未命中标记（前 3 行为官方示例，其余 6 行待填）：

| 操作 | P0 X 状态 | P1 X 状态 | P0 Y 状态 | P1 Y 状态 |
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

### Problem 2：LL-SC（Load Linked / Store Conditional）与缓存一致性（计正确性，25 分）

LL-SC（加载链接 / 条件存储）由两条独立原语构成：当处理器用 `load_linked(addr)` 读取某地址后，后续对该地址的 `store_conditional(addr, new_val)` 仅在“自上次 LL 以来**没有任何处理器向该地址写入过**”时才会成功写入并返回 `true`，否则返回 `false`。下面给出基于 LL-SC 实现的读写锁（Read-Write Lock）：

```cpp
struct read_write_lock {
    int is_write_locked;
    int num_readers;
};

void write_lock(read_write_lock *l) {
    while (true) {
        if (load_linked(&l->is_write_locked) == 0 && store_conditional(&l->is_write_locked, 1))
            break;
    }
    while (l->num_readers > 0); // wait until all the readers are clear
}

void write_unlock(read_write_lock *l) {
    l->is_write_locked = 0;
}

void read_lock(read_write_lock *l) {
    while (true) {
        if (load_linked(&l->is_write_locked) == 0 && store_conditional(&l->is_write_locked, 1))
            break;
    }
    while (true) {
        int val = load_linked(&l->num_readers);
        if (store_conditional(&l->num_readers, val+1))
            break;
    }
    l->is_write_locked = 0;
}

void read_unlock(read_write_lock *l) {
    while (true) {
        int val = load_linked(&l->num_readers);
        if (store_conditional(&l->num_readers, val-1))
            break;
    }
}
```

**A.（5 分）** 上述读写锁与基于失效（Invalidation-based）的缓存一致性协议（如 MSI）在“保证读者与写者不同时访问同一数据”的策略上有何本质区别？请给出两条理由说明为何采用读写锁风格来实现硬件缓存一致性会非常困难。

**B.（20 分）** 下图（官方原图）展示了 3 个处理器（P0、P1、P2）并发执行 `read_unlock` 时对锁变量 `num_readers` 的访存序列。每步中每个处理器执行 LL、SC 或空操作；总线事务栏记录所有处理器发出的“兼容”总线事务，若总线事务冲突则编号最小的处理器胜出并占用总线。请补全表中的总线事务（Bus transactions）、缓存状态（Cache States）与数据来源（Data comes from）。

![书面作业 4 Problem 2B 官方原图：三处理器并发执行 read_unlock（LL/SC）的 MSI 总线事务追踪表与 MSI 协议状态机图](/assets/images/written_s04.png)

---

### Problem 3：一致性、内存模型与锁（计完成度，25 分）

**A.（10 分）** 考虑基于 `CAS` 实现的基本自旋锁：

```cpp
void lock(int* lock) { while (CAS(lock, 0, 1) == 1) {} }
void unlock(int* lock) { *lock = 0; }
```

在多核 MSI 系统中，当多个不同核心上的线程同时争抢该锁时，请解释**为什么当前实际持有锁的线程所在的核心，其私有缓存中未必将该锁变量所在缓存行保持在 `M` 状态**？（提示：从缓存一致性视角看，`CAS()` 始终是一次写操作。）

**B.（15 分）** 考虑如下用 CAS 锁保护共享计数器自增的代码：

```cpp
int x; // shared counter variable, initialized to 0
int l; // lock variable
// per-thread code
lock(&l);
x = x + 1;
unlock(&l);
```

假设该代码运行在同时放松了 **写后写（Write-After-Write）** 与 **写后读（Read-After-Write）** 内存序的弱一致性系统上。若线程 1 先获取锁并执行临界区，请解释为何线程 2 随后获取锁并进入临界区时仍可能读到 `x == 0`？（假设每次 `CAS` 在一致性协议中视作写操作。）

---

### Problem 4：双线程 + 双向链表 = 麻烦（计完成度，25 分）

考虑一个**有序双向链表**（示例状态：`0 <-> 10 <-> 25 <-> 30 <-> 75`），仅支持两个操作（**无删除操作**），且始终只有两个线程同时操作：线程 1 调用从表头正向遍历的 `insert_head`，线程 2 调用从表尾反向遍历的 `insert_tail`：

```cpp
struct Node {
    int value;
    Node *next, *prev;
};

void insert_head(Node* head, int value) {
    Node* n = new Node;
    n->value = value;
    Node* cur = head;
    // ignore insert at front of list case
    while ( /* position in list not found */ ) {
        if (n->value > cur->value && n->value <= cur->next->value) {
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

**A.（6 分）** 在无锁版本中，线程 1 调用 `insert_head(8)`、线程 2 并发调用 `insert_tail(27)`。该代码对所有指令交错是否都能产生正确结果？若否，画出一种错误结构并说明导致它的交错。

**B.（6 分）** 若线程 1 调用 `insert_head(27)`、线程 2 并发调用 `insert_tail(26)`，无锁版本对所有交错是否都能产生正确结果？若否，给出一种错误结构及交错序列。

**C.（6 分）** 现改用 1-2-1 交替持锁（Hand-over-Hand Locking）：向下一节点移动前先获取下一节点的锁（同时持两把锁），再释放上一节点的锁；插入时必须同时持有新节点前后两个节点的锁。在线程 1 调用 `insert_head(27)` 与线程 2 调用 `insert_tail(26)` 时会出现什么问题？描述导致该问题的双线程持锁状态。

**D.（6 分）** 若提供非阻塞的 `trylock(Lock* l)`（空闲则加锁并返回 `true`，否则立即返回 `false`），请给出使用 `trylock` 解决 C 问问题的 `insert_head` 实现说明或伪代码，要求：
- 插入新节点 `n` 时必须同时持有前后两节点的锁；
- 失败时**不得**从表头重新遍历链表；
- 暂无需担心活锁（Livelock）。（提示：仅有插入操作不会删除节点，但未持锁期间后方可能被插入新节点。）

---

### Practice Problem 1：MSI 缓存一致性协议（补充状态追踪表）

与 Problem 1 相同双核 MSI 环境（每核可容下 X、Y 两条缓存行），请补全后 5 行状态：

| 操作 | P0 X 状态 | P1 X 状态 | P0 Y 状态 | P1 Y 状态 |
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

### Practice Problem 2：愤怒的学生（Angry Students）

游戏中用结构体数组 `Student students[N]` 存储 $N$ 名学生状态。线程 0 执行 `update_positions()`，线程 1 执行 `update_angriness()`：

```cpp
struct Student {
    float position;   // assume position is 1D for simplicity
    float angriness;
};
Student students[N];

void update_positions() {
    for (int i=0; i<N; i++)
        students[i].position = compute_new_position(i);
}
void update_angriness() {
    for (int i=0; i<N; i++)
        students[i].angriness = compute_new_angriness(i);
}

std::thread t0(update_positions), t1(update_angriness);
t0.join(); t1.join();
```

**A.** 两线程间无任何显式同步且带宽充足，但在 64 字节缓存行、写失效一致性双核 CPU 上远未达到 $2\times$ 加速。原因是什么？

**B.** 请用伪代码修改数据结构或并行方式消除该问题（不改变每线程计算内容，且不显著增加内存开销）。

---

### Practice Problem 3：统计粉丝投票（Bad Bunny & Olivia Rodrigo）

在双核笔记本（每核 64 KB 私有缓存、64 字节缓存行、`sizeof(int) = 4`、MSI 协议）上统计投票：

```cpp
int votes[N];
int counts[NUM_SONGS];
int partial_counts[2][NUM_SONGS]; // 64-byte aligned, initialized to 0

// Thread 0:
for (int i=0; i<N/2; i++)
    if (votes[i] < NUM_SONGS) partial_counts[0][votes[i]]++;
barrier();
for (int i=0; i<NUM_SONGS; i++)
    counts[i] = partial_counts[0][i] + partial_counts[1][i];

// Thread 1:
for (int i=N/2; i<N; i++)
    if (votes[i] < NUM_SONGS) partial_counts[1][votes[i]]++;
barrier();
```

**A.（4 分）** 当 $N = 10{,}000{,}000$、`NUM_SONGS = 8` 时加速比远低于 2。Bad Bunny 认为需要重构代码消除负载不均，Olivia 认为只需把 `NUM_SONGS` 改成 **16** 即可获得近线性加速。谁的方案在当前机器上性能更好？为什么？

**B.（8 分）** Prof. Kayvon 借用该代码对 `NUM_SLIDES = 2000` 页幻灯片统计 `N = 5,000` 张投票，但加速比依然远不到 2。请修改伪代码使其在更大 `NUM_SLIDES` 下实现近线性扩展（清晰标出 `barrier()` 位置与两线程各自工作）。

---

### Practice Problem 4：缓存一致性与伪共享周期精确核算

双核私有缓存 MSI 系统执行 2 线程 `worker(&counter[i])`（`counter` 按缓存行边界对齐，`barrier()` 后清空所有缓存行，两核交替逐次迭代完成 `(*counter)++` 中的读+写）：

```cpp
void worker(int* counter) {
    barrier(); // invalidate all lines in all caches
    for (int i=0; i<NUM_ITERS; i++)
        (*counter)++; // load + incr + store
}
```

假设算术运算免费；每次处理器本地操作（`PrRd`/`PrWr`）耗时 **1 周期**；每次总线事务（`BusRd`/`BusRdX`/`BusWB`）耗时 **10 周期**（例：`PrWr` 引发 `BusRdX` 耗 $1+10=11$ 周期；若同时触发远端 `BusWB` 则耗 $1+10+10=21$ 周期）。

**A.（13 分）** 缓存容量 16 字节、全相联、**4 字节缓存行**：单个线程完成 `for` 循环的内存系统总耗时是多少周期？列出各类一致性状态转换的发生次数。

**B.（12 分）** 缓存容量 16 字节、全相联、**8 字节缓存行**：单个线程完成 `for` 循环的内存系统总耗时是多少周期？列出各类一致性状态转换的发生次数。

---

### Practice Problem 5：ISPC 在多核 MSI 下的缓存一致性开销

考虑 `ispc_sinx` 在 4 核 MSI 处理器（无限容量私有缓存、**32 字节缓存行**、`result` 缓存行对齐）上的执行：

```cpp
export void ispc_sinx(uniform int N, uniform int terms,
                      uniform float* x, uniform float* result) {
    foreach (i = 0 ... N) {
        float value = x[i];
        // compute first 'terms' terms of sin(value) here...
        result[i] = value;
    }
}
```

**A.** 根据 ISPC 编译器将单个 Gang 映射到硬件的方式，解释为何单个 Gang 执行时几乎无需担心跨核缓存一致性。

**B.** 现改写 ISPC 编译器，令 Gang 大小 4 中的每个程序实例分别由 4 个不同核心上的 4 个独立线程执行，且以**交错方式**写入 `result[0..31]`（`N = 32`，依次由核心 0 写 `result[0]`、核心 1 写 `result[1]`、核心 2 写 `result[2]`、核心 3 写 `result[3]`、核心 0 写 `result[4]`……）。沿用 Practice Problem 4 的周期模型（Pr=1，Bus=10，总线与回写完全串行化，仅计对 `result` 的写，初始全 `I`），整个 Gang 访问 `result` 共需多少周期？列出各状态转换次数：

```cpp
// Assume N = 32, programCount = 4
for (uniform int loop_i=0; loop_i<N; loop_i+=programCount) {
    int i = loop_i + programIndex;
    // do work for iteration i here...
    result[i] = ...
}
```

**C.** 将映射改为**分块（Blocked）分配**（每个实例连续写 8 个 `float`），在相同假设下共需多少周期？列出各状态转换次数：

```cpp
// Assume N = 32, programCount = 4
uniform int count = N / programCount;
int start = programIndex * count;
for (uniform int loop_i=0; loop_i<count; loop_i++) {
    int i = start + loop_i;
    // do work for iteration i here...
    result[i] = ...
}
```

---

### Practice Problem 6：并发有序双向链表与死锁消除

有序双向链表 `0 <-> 3 <-> 6 <-> 7 <-> 14` 支持交替持锁的 `insert_head`、`delete_head` 与反向交替持锁的 `insert_tail`。并发执行三组单元测试：
- Test 1：`insert_head(2)` 与 `delete_head(14)`
- Test 2：`insert_head(12)` 与 `delete_head(6)`
- Test 3：`insert_head(13)` 与 `insert_tail(4)`

**A.** Test 1 与 Test 2 正常通过，而 Test 3 异常且无法正确终止。请描述观察到的现象及其原因。

**B.** 若锁支持非阻塞 `trylock()`，请设计修复方案解决 A 问的问题，要求**避免活锁（Livelock）**（允许存在饥饿 Starvation 的可能）。

---

### Practice Problem 7：深入思考 `atomicMin`

对比如下两种基于 `atomicCAS` 的 `atomicMin` 实现：

```cpp
int atomicMin1(int* addr, int val) {
    int old = *addr;
    int new_val = min(old, val);
    while (atomicCAS(addr, old, new_val) != old) {
        old = *addr;
        new_val = min(old, val);
    }
}

int atomicMin2(int *addr, int val) {
    while (1) {
        int old = *addr;
        int new_val = min(old, val);
        if (new_val == old)
            return old;
        if (atomicCAS(addr, old, new_val) == old)
            return new_val;
    }
}
```

多线程以**交错方式**并行执行 `for (int i=0; i<VERY_LARGE; i++) atomicMin(&globalMin, values[i]);`（大规模多核 MSI 处理器）。对比两种初始化：(1) `values[i] = VERY_LARGE - i`（单调递减）；(2) `values[i] = i`（单调递增）。在哪一种初始化下，`atomicMin2` 相对 `atomicMin1` 的性能优势更大？为什么？

---

### Practice Problem 8：Eras Tour 来到斯坦福（Taylor Swift & Travis Kelce）

4 线程在 4 核 MSI 处理器上并行渲染随机方向的半透明线段（注意：不保证 `xstart <= xend` 或 `ystart <= yend`）：

```cpp
float pixels[HEIGHT][WIDTH];
Lock  pixelLocks[HEIGHT][WIDTH];

void renderLine(int xstart, int ystart, int xend, int yend) {
    int xcur = xstart, ycur = ystart;
    while (xcur != xend && ycur != yend) {
        LOCK(&pixelLocks[xcur][ycur]);
        pixels[xcur][ycur] += 0.1f;
        UNLOCK(&pixelLocks[xcur][ycur]);
        int xnext, ynext;
        nextPixel(xcur, ycur, &xnext, &ynext);
        xcur = xnext; ycur = ynext;
    }
}
```

**A.** 工作人员担心该渲染算法会发生死锁。他说得对吗？（选 Yes 或 No 并解释；若会死锁，给出保留细粒度锁的修复方法。）

**B.** 图像有数百万像素，4 线程随机绘制线段。比较下面两种自旋锁（`LOCK_A` 为 TAS，`LOCK_B` 为 TTAS，注：原题 `LOCK_B` 代码第 3 行有笔误写成 `== 1`，语义指标准的 TTAS 锁），请结合当前负载特征给出一个 `LOCK_A` 比 `LOCK_B` 更高效的理由：

```cpp
void LOCK_A(int* lk) { while (CAS(lk, 0, 1) == 1); }
void LOCK_B(int* lk) {
    while (true) {
        while (*lk != 0);
        if (CAS(lk, 0, 1) == 0) return; // 原题笔误写作 == 1，意为标准 TTAS
    }
}
```

**C.** 中场休息时 Travis Kelce 将 `renderLine` 改为同时对 `(xcur, ycur)` 与 `(xnext, ynext)` 加锁后根据像素差更新 `pixels[xcur][ycur]`：

```cpp
LOCK(&pixelLocks[xcur][ycur]);
LOCK(&pixelLocks[xnext][ynext]);
if (fabs(pixels[xcur][ycur] - pixels[xnext][ynext]) < 0.5)
    pixels[xcur][ycur] -= 0.1f;
else
    pixels[xcur][ycur] += 0.1f;
UNLOCK(&pixelLocks[xcur][ycur]);
UNLOCK(&pixelLocks[xnext][ynext]);
```

此时是否可能发生死锁？（选 Yes 或 No；若可能，给出保留细粒度锁的精确修复方法。）

**D.** 若无锁 API，仅允许在 C 问的 `renderLine` 中加入**一个 `atomic { ... }` 事务块**，请标出应放置的位置以实现相同逻辑、最大并发度、线程安全且无死锁。

---

### Practice Problem 9：细粒度同步——Harry Kane 点球模拟

多线程并行模拟点球寻找最低球高 `lowest_so_far`：

```cpp
int lowest_so_far;
void thread_main() {
    float ball_height;
    for (int i=0; i<1000000; i++) {
        simulate_random_kick(&ball_height);
        int old_lowest = lowest_so_far;
        int min_height = min(ball_height, old_lowest);
        while (atomicCAS(&lowest_so_far, old_lowest, min_height) != old_lowest) {
            old_lowest = lowest_so_far;
            min_height = min(ball_height, old_lowest);
        }
    }
    barrier();
    if (get_thread_id() == 0)
        printf("The lowest height is %d cm\n", lowest_so_far);
}
```

**A.** 说明程序中 `barrier()` 对正确性的必要性（若无屏障会出现什么错误）。

**B.** 若 `simulate_random_kick()` 非常耗时（每次超过 1 秒且各次耗时相同），在写失效多核处理器上能否获得近乎完美的加速比？为什么？能否进一步优化？

**C.** 若 `simulate_random_kick()` 极其轻量（仅几条指令），在多核写失效处理器上能否获得近乎完美的加速比？为什么？请用伪代码大幅优化。

**D.** 现同时保存最低球高对应的视频 `lowest_vid`：在 `while (atomicCAS(...))` 之后增加 `if (ball_height == min_height) lowest_vid = vid;`。指出其中的正确性缺陷。

**E.（5 分）** 用普通 `lock()`/`unlock()` 重写 D 问的 `for` 循环体，保证结果完全正确且**最小化临界区停留时间**。

---

### Practice Problem 10：棘手的小图（Graph Locking）

无向图节点包含 `Lock lock`、`float value`、`int num_edges` 和 `int* neighbor_ids`。更新函数 `update(int id)` 先锁自身，再按 `neighbor_ids[]` 数组顺序依次锁所有邻居：

```cpp
void update(int id) {
    Graph_node* n = &graph[id];
    LOCK(n->lock);
    for (int i=0; i<n->num_edges; i++)
        LOCK(graph[n->neighbor_ids[i]].lock);
    // now perform computation...
}
```

在以下两张图上分别对节点 0 和节点 1 **并行调用 `update(0)` 和 `update(1)`**，判断每张图是否可能发生死锁并说明理由：
- **Graph A 邻接表**：`0: [3, 4, 2, 1]`，`1: [0, 2, 3, 4]`，`2: [0, 1]`，`3: [0, 4, 1]`，`4: [0, 3]`
- **Graph B 邻接表**：`0: [1, 4]`，`1: [0, 2]`，`2: [1, 3]`，`3: [2, 4]`，`4: [0, 3]`

---

### Practice Problem 11：哈希表并发化

**A.** 线程 T0 与线程 T1 的加锁/解锁序列如下。指出其正确性问题并给出保持互斥的修复方案：

```cpp
// T0                   // T1
lock(l1);               lock(l3);
lock(l2);               lock(l2);
lock(l3);               lock(l1);
// critical section     // critical section
unlock(l3);             unlock(l1);
unlock(l2);             unlock(l2);
unlock(l1);             unlock(l3);
```

**B.** 为如下拉链法哈希表的 `tableInsert(HashTable* table, string s1, string s2)`（仅当 `s1` 与 `s2` 均不在表中时同时插入两者）设计支持**最大并发度**的并发版本（可更新结构体添加锁，不在单个链表内部做并发，注意处理死锁与哈希碰撞！）：

```cpp
struct Node { string value; Node* next; };
struct HashTable { Node* bins[NUM_BINS]; };
int  hashFunction(string str); // maps strings uniformly to [0, NUM_BINS)
bool findInList(Node* n, string str);
void insertInList(Node* n, string str);

bool tableInsert(HashTable* table, string s1, string s2) {
    int idx1 = hashFunction(s1);
    int idx2 = hashFunction(s2);
    bool result = false;
    if (!findInList(table->bins[idx1], s1) &&
        !findInList(table->bins[idx2], s2)) {
        insertInList(table->bins[idx1], s1);
        insertInList(table->bins[idx2], s2);
        result = true;
    }
    return result;
}
```

---

### Practice Problem 12：基于边锁的并发二叉搜索树（Concurrent BST）

一棵以**边（`Edge`）**为加锁单位的二叉搜索树 `t`（根指针也是边 `E1`）：

```text
           | E1
          (35)
       E2 /   \ E3
      (10)    (100)
     E4/\E5  E6/  \E7
            (50)  (150)
           E8/\E9 E10/\E11
```

其中 `Edge`、`Node`、`BST` 类及 `insert_sync` / `remove_max_sync` 的完整代码如下：

```cpp
class Edge {
private:
    Node *n; Lock plock;
public:
    Node *get(); void set(Node *n); void lock(); void unlock();
};
class Node {
public:
    Edge left, right; int value;
    Node(int v) { value = v; left.set(NULL); right.set(NULL); }
};
class BST {
private:
    Edge root;
public:
    bool insert(int val);
    bool remove_max(int *val);
};

bool BST::insert(int val) {
    root.lock();
    return insert_sync(&root, val);
}
bool BST::insert_sync(Edge *e, int val) {
    Node *n = e->get();
    if (n == NULL) {
        e->set(new Node(val));
        e->unlock();
        return true;
    }
    e->unlock();
    if (n->value == val) return false;
    Edge *next = (val < n->value) ? &n->left : &n->right;
    next->lock();
    return insert_sync(next, val);
}

bool BST::remove_max(int* val) {
    root.lock();
    return remove_max_sync(&root, val);
}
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
        *val = n->value;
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

**A.** 在原始 BST `t` 上执行 `t.insert(40)`，写出发生的加锁（`Lx`）与解锁（`Ux`）完整序列。

**B.** 在原始 BST `t` 上执行 `t.remove_max()`，写出发生的加锁与解锁完整序列。

**C.** 从原始 BST `t` 出发，线程 1 执行 `t.insert(140)`，线程 2 执行 `t.remove_max(&v)`，且线程 1 先获取边 `E1` 的锁。找出一种双线程交错序列，使最终树中**仅剩 4 个节点**：(a) 给出具体的加锁、解锁与更新操作序列；(b) 画出或描述最终树结构。

**D.** 从原始 BST `t` 出发，线程 1 执行 `t.remove_max(&v)`，线程 2 执行 `t.insert(200)`，且线程 1 先获取边 `E1` 的锁。列出 `v` 所有可能被赋的值并证明为何这是完整集合。

**E.** 修改 `BST::insert_sync` 消除上述并发缺陷，同时保持细粒度并发能力。
