本讲是 Stanford CS149（Fall 2025）第 16 讲，围绕**锁的底层实现、细粒度同步与无锁（Lock-Free）数据结构导论**展开。课程从并发编程中的核心异常状态（死锁、活锁、饥饿）出发，回顾 MSI 缓存一致性协议并深入分析 Test-and-Set、Test-and-Test-and-Set、Ticket Lock 等锁实现在片上互连网络上产生的缓存一致性流量；随后以有序链表为核心载体，系统展示从单全局锁（粗粒度同步）演进到“手递手”锁（细粒度同步）的并发正确性与性能权衡，并进一步延伸至乐观同步、惰性同步与无锁数据结构（SPSC 队列、无锁栈、ABA 问题、双宽 CAS、风险指针与无锁链表），最后结合实测数据讨论无锁与锁机制在真实系统中的工程取舍。

## 1. 并发基础术语：死锁、活锁与饥饿（Slides 1–13）

本讲的核心议程包含两大主线：
1. **锁的实现机制（Lock implementations）**：如何在多核缓存一致性硬件上高效实现互斥锁。
2. **锁的使用与替代方案（Using locks）**：
   - 细粒度锁（Fine-grained locking）设计实例；
   - 无锁（Lock-free）数据结构设计导论。

在进入具体实现前，需要明确区分并发系统中的三个基础术语：
- **死锁（Deadlock）**与**活锁（Livelock）**关乎**程序正确性（Correctness）**；
- **饥饿（Starvation）**本质上是一个**公平性（Fairness）**问题。

### 1.1 死锁（Deadlock）

**定义（Slide 4）**：死锁是指系统中存在尚未完成的操作，但没有任何操作能够继续取得进展的状态。当每个操作都已持有一个共享资源、同时又在等待另一个操作所持有的资源时，就会引发死锁。在死锁状态下，除非某个线程主动放弃已持有的资源（“回退”），否则没有任何线程能够向前推进。

幻灯片第 5–6 页通过十字路口四向车流互相堵死以及自然界中互相咬住/扼住对方的捕食场景直观展示了死锁：每一方都占用了对方前进所必需的排他性资源，且谁也不主动释放。

![Slide 6：死锁的更多直观示例——双方各自持有对方完成动作所必需的资源且互不释放，构成循环等待（图源：David Maitland, National Geographic）](/assets/images/finegrainedsync_s06.png)

**计算机系统中的死锁实例（Slide 7）**：

- **示例 1（有限容量双向工作队列）**：线程 A 为线程 B 的工作队列生产任务，线程 B 同时为线程 A 的工作队列生产任务。两个队列的容量均为有限值，当输出队列已满时，生产者线程必须阻塞等待空位。若此时 A 与 B 的工作队列同时填满，A 等待 B 消费自己的队列，B 等待 A 消费自己的队列，系统陷入死锁。
- **示例 2（阻塞式环形消息传递）**：每个线程先调用阻塞发送（`MsgSend`）向编号高一位的线程（`threadId + 1`）发送消息，随后再从编号低一位的线程（`threadId - 1`）接收消息（`MsgRecv`）。若所有线程同步阻塞在 `MsgSend` 等待接收方就绪，则没有任何线程能执行到 `MsgRecv`，导致全局死锁：

```cpp
const int numEl = 1024;
float msgBuf1[numEl];
float msgBuf2[numEl];
int threadId = getThreadId();

// ... do work ...

MsgSend(msgBuf1, numEl * sizeof(int), threadId + 1, ...);
MsgRecv(msgBuf2, numEl * sizeof(int), threadId - 1, ...);
```

**死锁的四个必要条件（Slide 8，Coffman 条件）**：
1. **互斥（Mutual exclusion）**：同一时刻只能有一个处理器/线程持有给定的共享资源；
2. **占有并等待（Hold and wait）**：处理器在等待完成操作所需的其他资源时，继续持有已获取的资源；
3. **不可抢占（No preemption）**：处理器在完成其预期操作之前不会被迫放弃已持有的资源；
4. **循环等待（Circular wait）**：等待中的处理器之间存在相互依赖关系（资源依赖图中存在环路）。

### 1.2 活锁（Livelock）

**定义（Slides 9–12）**：活锁是指系统正在持续执行大量操作，但没有任何线程取得实质性进展的状态。

在计算机系统中，活锁的典型例子是：**多个并发操作在冲突检测后不断中止（Abort）并重试（Retry）**——例如两个乐观并发事务或退避算法持续互相触发冲突与回滚，CPU 利用率极高但有效吞吐量为零。

### 1.3 饥饿（Starvation）

**定义（Slide 13）**：饥饿是指整个系统在宏观上持续取得进展，但其中某些特定进程/线程长期无法取得进展的状态。饥饿通常不是永久性状态（只要高优先级或持续抢占资源的竞争者结束，被饿死的线程即可恢复推进）。

![Slide 13：饥饿示意图——假设左右方向行驶的黄色车辆必须礼让上下方向行驶的绿色车辆，系统整体（绿车）持续取得进展，但黄车因缺乏公平调度机制而被持续阻塞](/assets/images/finegrainedsync_s13.png)

---

## 2. 缓存一致性回顾与硬件锁实现（Slides 14–31）

要理解自旋锁的性能瓶颈，必须从底层多核缓存一致性协议出发。

### 2.1 MSI 缓存一致性状态机回顾（Slides 15–16）

在基于总线监听（Snooping）的 MSI 协议中，每个缓存行处于三种状态之一：**I（Invalid，无效）**、**S（Shared，共享只读）**、**M（Modified，独占已修改）**。所有核的缓存控制器均独立执行同一套状态机逻辑以维护全局一致性。记号 `A / B` 表示：当缓存控制器观测到事件 `A` 时，执行动作 `B`（`flush` 表示将脏缓存行刷回主存或提供给请求方）：

| 当前状态 | 触发事件（本地处理器 / 远端总线） | 触发动作 | 下一状态 |
| :--- | :--- | :--- | :--- |
| **I (Invalid)** | 本地读 `PrRd` | 发出 `BusRd` | **S** |
| **I (Invalid)** | 本地写 `PrWr` | 发出 `BusRdX` | **M** |
| **I (Invalid)** | 远端 `BusRd` / `BusRdX` | 无动作 `--` | **I** |
| **S (Shared)** | 本地读 `PrRd` | 无动作 `--`（缓存命中） | **S** |
| **S (Shared)** | 本地写 `PrWr` | 发出 `BusRdX` | **M** |
| **S (Shared)** | 远端 `BusRd` | 无动作 `--` | **S** |
| **S (Shared)** | 远端 `BusRdX` | 无动作 `--`（本行失效） | **I** |
| **M (Modified)** | 本地读 `PrRd` / 本地写 `PrWr` | 无动作 `--`（缓存命中） | **M** |
| **M (Modified)** | 远端 `BusRd` | `flush` 脏行 | **S** |
| **M (Modified)** | 远端 `BusRdX` | `flush` 脏行（本行失效） | **I** |

**理解检验示例（Slide 16）**：假设地址 `X` 与 `Y` 位于不同的缓存行中，初始值均为 `0`，且初始时两核缓存均为空（状态 `I`）。处理器 `P0` 与 `P1` 依次执行以下 12 条访存指令，两核缓存控制器的响应如下表所示：

| 步骤 | 访存指令 | Cache 0 的动作与状态 | Cache 1 的动作与状态 |
| :---: | :--- | :--- | :--- |
| 1 | `P0: LD X` | 发出 `BusRd`，以 **S** 状态加载行 `X` | 观测到 `BusRd`，无动作（行 `X` 处于 **I**） |
| 2 | `P0: LD X` | 缓存命中（保持 **S**） | 无动作 |
| 3 | `P0: ST X <- 1` | 发出 `BusRdX`，以 **M** 状态持有行 `X` | 观测到 `BusRdX`，无动作（行 `X` 处于 **I**） |
| 4 | `P0: ST X <- 2` | 缓存命中（保持 **M**） | 无动作 |
| 5 | `P1: ST X <- 3` | 观测到 `BusRdX`，`flush` 行 `X`，转为 **I** | 发出 `BusRdX`，以 **M** 状态加载行 `X` |
| 6 | `P1: LD X` | 无动作 | 缓存命中（保持 **M**） |
| 7 | `P0: LD X` | 发出 `BusRd`，以 **S** 状态加载行 `X` | 观测到 `BusRd`，`flush` 行 `X`，转为 **S** |
| 8 | `P0: ST X <- 4` | 发出 `BusRdX`，以 **M** 状态持有行 `X` | 观测到 `BusRdX`，将行 `X` 转为 **I** |
| 9 | `P1: LD X` | 观测到 `BusRd`，`flush` 行 `X`，转为 **S** | 发出 `BusRd`，以 **S** 状态加载行 `X` |
| 10 | `P0: LD Y` | 发出 `BusRd`，以 **S** 状态加载行 `Y` | 观测到 `BusRd`，无动作（行 `Y` 处于 **I**） |
| 11 | `P0: ST Y <- 1` | 发出 `BusRdX`，以 **M** 状态持有行 `Y` | 观测到 `BusRdX`，无动作（行 `Y` 处于 **I**） |
| 12 | `P1: ST Y <- 2` | 观测到 `BusRdX`，`flush` 行 `Y`，转为 **I** | 发出 `BusRdX`，以 **M** 状态加载行 `Y` |

### 2.2 Test-and-Set（T&S）自旋锁与 x86 `cmpxchg`（Slides 17–22）

原子测试并置位（Test-and-Set）指令 `ts R0, mem[addr]` 原子性地将 `mem[addr]` 加载到寄存器 `R0`，且若 `mem[addr]` 为 `0` 则将其置为 `1`。基于该指令可构造最简单的自旋锁（Slide 17）：

```asm
; Atomic test-and-set instruction:
; ts R0, mem[addr]       // load mem[addr] into R0
;                        // if mem[addr] is 0, set mem[addr] to 1

lock:
    ts   R0, mem[addr]   // load word into R0
    bnz  R0, lock        // if 0, lock obtained

unlock:
    st   mem[addr], #0   // store 0 to address
```

在 x86 架构中，原子比较并交换指令为带 `lock` 前缀的 `cmpxchg`（Slide 18）：

```asm
; Compare and exchange (atomic when used with lock prefix)
lock cmpxchg dst, src    ; dst 通常是内存地址，src 为源操作数，lock 前缀声明原子性
```

其等价语义如下（其中 `EAX` 为 x86 寄存器，`ZF` 为标志寄存器中的零标志位）：

```cpp
if (dst == EAX) {
    ZF = 1;
    dst = src;
} else {
    ZF = 0;
    EAX = dst;
}
```

**T&S 锁的缓存一致性流量分析（Slides 19–20）**：

假设处理器 P1、P2、P3 竞争同一把 T&S 锁。由于 `ts` 指令本身包含**写操作意图**，即使锁已被 P1 持有（内存值为 1），P2 与 P3 在自旋循环中每一次执行 `T&S` 都必须发出 `BusRdX` 事务以获取该缓存行的独占所有权（**M** 状态），从而导致以下连锁反应：
1. P1 执行 `T&S`，发出 `BusRdX`，将锁变量所在缓存行置为 `1`（进入临界区，持有锁）；
2. P2 执行 `T&S`，发出 `BusRdX`，**使 P1 的缓存行失效（Invalidate）**，尝试更新失败；
3. P3 执行 `T&S`，发出 `BusRdX`，**使 P2 的缓存行失效**，尝试更新失败；
4. P2、P3 在整个临界区期间不断交替发起 `BusRdX`，持续在总线上引发缓存行乒乓（Cache Line Ping-Pong）；
5. 当 P1 完成临界区准备执行 `unlock`（写 `0`）时，由于其本地缓存行早已被 P2/P3 失效，P1 必须重新竞争总线发出 `BusRdX`，将缓存行置为 `0`（再次失效其他核）；
6. 随后 P2 或 P3 再次发出 `BusRdX`，成功将锁置为 `1` 并获得锁。

> **课堂理解自检（Slide 20）**：
> 1. 在上述时间线中，P1 上的线程持有锁的持续时间是从 P1 成功将锁写为 `1` 开始，直到 P1 执行 `unlock` 将锁写为 `0` 结束。
> 2. 在这段持锁期间，P1 的缓存仅在“成功获取锁之后、直到 P2/P3 首次发起 `T&S` 的 `BusRdX` 之前”的极短瞬间拥有该锁变量缓存行的有效副本！在其余绝大多数持锁时间内，该缓存行在 P1 中处于 **Invalid** 状态。

**T&S 锁的性能特征与锁设计五大指标（Slides 21–22）**：

在 Culler、Singh 与 Gupta 的经典基准测试中，$P$ 个处理器累计执行总共 $N$ 次 `lock(L); critical-section(c); unlock(L);` 序列（绘图中已扣除临界区执行时间，仅统计加锁/解锁开销）。随着处理器数量 $P$ 增加，T&S 锁的耗时急剧飙升，因为：
- 互连总线争用大幅延长了锁所有权交接的时间（持锁者甚至必须排队等待总线才能执行 `unlock`）；
- 图中未展示但同样致命的是：总线拥塞还会显著拖慢临界区内部正常访存指令的执行速度。

因此，一把高性能锁应当具备以下五项理想特征（Slide 22）：
1. **低延迟（Low latency）**：无竞争时，处理器能够以极低开销快速获得空闲锁；
2. **低互连流量（Low interconnect traffic）**：所有处理器同时争抢锁时，应以尽可能少的总线流量依次完成锁交接；
3. **可扩展性（Scalability）**：延迟与互连流量应随处理器规模 $P$ 合理扩展；
4. **低存储开销（Low storage cost）**：锁数据结构占用尽量少的内存空间；
5. **公平性（Fairness）**：避免饥饿或严重不公，理想情况下处理器按请求顺序（FIFO）获取锁。

对照这五项指标，简单 **Test-and-Set 锁**表现为：无竞争时延迟低、存储开销极低（仅 1 个 `int`），但**互连流量极高、可扩展性极差、且无任何公平性保障**。

### 2.3 Test-and-Test-and-Set（TTAS）自旋锁（Slides 23–25）

为消除等待期间无休止的 `BusRdX` 写失效风暴，**Test-and-Test-and-Set（TTAS）锁**先通过普通读操作在本地缓存中自旋检测，仅当观测到锁变为 `0` 时才执行原子 `test_and_set`（Slide 23）：

```cpp
void Lock(int* lock) {
  while (1) {
    // while another processor has the lock...
    // (assume *lock is NOT register allocated)
    while (*lock != 0);

    // when lock is released, try to acquire it
    if (test_and_set(*lock) == 0)
      return;
  }
}

void Unlock(int* lock) {
  *lock = 0;
}
```

**TTAS 锁的一致性流量特征（Slides 24–25）**：
- 当 P1 持锁时，P2 与 P3 首次读取 `*lock` 各触发一次 `BusRd`，将锁缓存行拉入各自本地缓存并置于 **S（Shared）** 状态；此后在 `while (*lock != 0)` 循环中的大量读取**全部命中本地缓存，零总线流量**；
- 当 P1 执行 `Unlock` 写 `0` 时，发出 `BusRdX` 使 P2、P3 的缓存行失效；
- 随后 P2、P3 的下一次读取触发 `BusRd` 读到 `0`，立即同时执行 `test_and_set`，各自发出 `BusRdX`：其中一个核（如 P2）成功将锁置为 `1` 并使 P3 失效，另一个核（P3）的 `BusRdX` 随后使 P2 失效但尝试失败，之后 P3 再次发出 `BusRd` 回归本地自旋。

**TTAS 锁综合评价（Slide 25）**：
- **无竞争延迟**：略高于简单 T&S（需先普通读 `test`，再执行 `test_and_set`）；
- **互连流量**：大幅低于 T&S——每次锁释放仅触发每个等待处理器约 1 次失效（$O(P)$ 次失效）；若全部 $P$ 个处理器均缓存了该锁行，则每次交接产生 $O(P^2)$ 级别的互连流量（对比 T&S 每次测试都触发 $O(P)$ 次失效）；
- **可扩展性**：因流量减少而优于 T&S；
- **存储开销**：不变（仍为 1 个 `int`）；
- **公平性**：依然无任何公平性保障。

### 2.4 Ticket Lock（票号锁）（Slide 26）

TTAS 类锁的核心瓶颈在于：**一旦锁被释放，所有等待的处理器同时扑上去执行 `test_and_set`，引发争用风暴**。**票号锁（Ticket Lock）**通过发放递增序号彻底消除释放时的原子写竞争：

```cpp
struct lock {
  int next_ticket;
  int now_serving;
};

void Lock(lock* l) {
  int my_ticket = atomic_increment(&l->next_ticket);   // take a "ticket"
  while (my_ticket != l->now_serving);                 // wait for number to be called
}

void unlock(lock* l) {
  l->now_serving++;
}
```

票号锁的关键性质：
- 获取锁时在取号之后**不再需要执行原子写操作**（仅需普通读取 `l->now_serving`）；
- 每次锁释放（`l->now_serving++`）仅触发**一次写失效**，所有等待核随后通过普通 `BusRd` 读取最新叫号，总互连流量降至 **$O(P)$**（消除了 TTAS 释放时的 $O(P)$ 轮 `BusRdX` 写争用）；
- 天然保证了严格的 **FIFO 公平性**（无饥饿）。

### 2.5 硬件原子原语：CUDA Atomics、CAS 构造、LL/SC 与 C++11 `std::atomic`（Slides 27–31）

**CUDA 提供的硬件原子操作（Slide 27）**（省略 64 位与无符号整型重载版本）：

```cpp
int          atomicAdd(int* address, int val);
float        atomicAdd(float* address, float val);
int          atomicSub(int* address, int val);
int          atomicExch(int* address, int val);
float        atomicExch(float* address, float val);
int          atomicMin(int* address, int val);
int          atomicMax(int* address, int val);
unsigned int atomicInc(unsigned int* address, unsigned int val);
unsigned int atomicDec(unsigned int* address, unsigned int val);
int          atomicCAS(int* address, int compare, int val);
int          atomicAnd(int* address, int val);  // bitwise
int          atomicOr(int* address, int val);   // bitwise
int          atomicXor(int* address, int val);  // bitwise
```

**利用 `atomicCAS()` 构造任意原子 `fetch-and-op`（Slide 28）**：

`atomicCAS` 的原子语义与基于其实现的 `atomic_min` 如下：

```cpp
// atomicCAS: ("compare and swap")
// performs the following logic atomically
int atomicCAS(int* addr, int compare, int val) {
  int old = *addr;
  *addr = (old == compare) ? val : old;
  return old;
}

void atomic_min(int* addr, int x) {
  int old = *addr;
  int new = min(old, x);
  while (atomicCAS(addr, old, new) != old) {
    old = *addr;
    new = min(old, x);
  }
}
```

> 课堂练习（Slide 28）：如何用同样模式实现有符号增量 `int atomic_increment(int* addr, int x)` 与互斥锁 `void lock(int* addr)`？

**基于 `atomicCAS()` 构造自旋锁（Slide 29）**：

```cpp
typedef int lock;

// 简单 CAS 自旋锁（类似 T&S）
void lock(Lock* l) {
  while (atomicCAS(l, 0, 1) == 1);
}

void unlock(Lock* l) {
  *l = 0;
}

// 争用下更高效的实现（类似 TTAS：先本地读自旋，再尝试 CAS）
void lock(Lock* l) {
  while (1) {
    while (*l == 1);
    if (atomicCAS(l, 0, 1) == 0)
      return;
  }
}
```

后者在争用条件下效率更高，原因与 TTAS 完全相同：内层 `while (*l == 1)` 仅执行本地缓存读，避免在锁被占用期间反复执行 `atomicCAS` 产生写失效总线风暴。

**Load-Linked / Store-Conditional（LL/SC，Slide 30）**：
- LL/SC 是一对配对使用的指令（而非像 CAS 那样的单条读-改-写原子指令）：
  - `load_linked(x)`：从地址 `x` 加载数值，并在硬件上建立对该地址（通常为所在缓存行）的独占监视标记；
  - `store_conditional(x, value)`：仅当自对应的 `load_linked` 以来**没有任何其他处理器写入过 `x`** 时，才将 `value` 写入 `x` 并返回成功，否则写入失败并需重试。
- 在 ARM 架构中，对应指令为 `LDREX` 与 `STREX`。
- **硬件实现思考（Slide 30）**：在缓存一致性处理器上，每个核维护一个“链接地址寄存器（Link Register / Reservation Register）”。执行 `LL` 时记录缓存行地址；若总线监听器观测到对该地址的远端 `BusRdX`/写失效（或发生上下文切换/缓存替换），则清除该标记；执行 `SC` 时检查标记是否仍有效。

**C++11 `std::atomic<T>`（Slide 31）**：

```cpp
atomic<int> i;
i++; // atomically increment i
int a = i;
// do stuff
i.compare_exchange_strong(a, 10);   // if i has same value as a, set i to 10
bool b = i.is_lock_free();          // true if implementation of atomicity
                                    // is lock free
```

- 提供针对完整对象的原子读、原子写与原子读-改-写（RMW）操作：若 `T` 为基本类型，编译器可将其高效映射为处理器硬件原子指令；若 `T` 较大，底层可能回退到内部互斥锁实现；
- 同时定义了原子操作前后的**内存序语义（Memory Ordering）**：默认为**顺序一致性（Sequential Consistency）**，也可通过 `std::memory_order` 进行更细粒度的控制。

---

## 3. 使用锁：从粗粒度锁到细粒度“手递手”锁（Slides 32–47）

### 3.1 有序单链表及其并发竞争缺陷（Slides 33–36）

考虑一个维护升序整数集合的单链表，其顺序版本实现如下（Slide 33，为简化幻灯片篇幅，假设在头节点之前插入/删除头节点的边界情况已另行处理）：

```cpp
struct Node {
  int value;
  Node* next;
};

struct List {
  Node* head;
};

void insert(List* list, int value) {
  Node* n = new Node;
  n->value = value;
  // assume case of inserting before head of
  // of list is handled here (to keep slide simple)
  Node* prev = list->head;
  Node* cur = list->head->next;
  while (cur) {
    if (cur->value > value)
      break;

    prev = cur;
    cur = cur->next;
  }
  n->next = cur;
  prev->next = n;
}

void delete(List* list, int value) {
  // assume case of deleting first node in list
  // is handled here (to keep slide simple)
  Node* prev = list->head;
  Node* cur = list->head->next;
  while (cur) {
    if (cur->value == value) {
      prev->next = cur->next;
      delete cur;
      return;
    }
    prev = cur;
    cur = cur->next;
  }
}
```

当多个线程并发操作链表 `3 -> 5 -> 10 -> 11 -> 18` 时，会出现严重的数据竞争与结构损坏：

- **竞态案例 1：并发插入导致更新丢失（Slides 34–35）**
  - Thread 1 尝试 `insert(6)`，Thread 2 同时尝试 `insert(7)`。
  - 两个线程均定位到相同的 `prev = Node(5)` 和 `cur = Node(10)`。
  - 双方都将各自新节点的 `next` 指向 `Node(10)`，随后先后覆盖 `prev->next`（即 `Node(5)->next`）。若 Thread 1 先更新，Thread 2 后更新，最终链表变为 `3 -> 5 -> 7 -> 10 -> 11 -> 18`，**节点 `6` 彻底丢失并泄漏**！

- **竞态案例 2：并发插入与删除导致指针悬空/断链（Slide 36）**
  - Thread 1 尝试 `insert(6)`，定位到 `prev = Node(5)`、`cur = Node(10)`。
  - Thread 2 同时尝试 `delete(10)`，定位到 `prev = Node(5)`、`cur = Node(10)`。
  - 若 Thread 2 先完成删除：令 `Node(5)->next = Node(11)` 并 `delete Node(10)`；随后 Thread 1 执行 `Node(6)->next = Node(10)`（指向已被释放的内存！）以及 `Node(5)->next = Node(6)`，最终链表变为 `3 -> 5 -> 6 -> [已释放的 10]`，不仅丢失了 `11 -> 18`，还引入了致命的悬空指针。

### 3.2 方案 1：单全局锁 / 粗粒度同步（Slides 37–38）

最直接的修复方案是为整个链表配备一把全局互斥锁（Per-list lock），在进入 `insert` 和 `delete` 前加锁、退出前解锁（Slide 37）：

```cpp
struct Node {
  int value;
  Node* next;
};

struct List {
  Node* head;
  Lock  lock;
};

void insert(List* list, int value) {
  Node* n = new Node;
  n->value = value;
  lock(list->lock);
  // assume case of inserting before head of
  // of list is handled here (to keep slide simple)
  Node* prev = list->head;
  Node* cur = list->head->next;
  while (cur) {
    if (cur->value > value)
      break;
    prev = cur;
    cur = cur->next;
  }
  n->next = cur;
  prev->next = n;
  unlock(list->lock);
}

void delete(List* list, int value) {
  lock(list->lock);
  // assume case of deleting first element is
  // handled here (to keep slide simple)
  Node* prev = list->head;
  Node* cur = list->head->next;
  while (cur) {
    if (cur->value == value) {
      prev->next = cur->next;
      delete cur;
      unlock(list->lock);
      return;
    }
    prev = cur;
    cur = cur->next;
  }
  unlock(list->lock);
}
```

**单全局锁的优缺点（Slide 38）**：
- **优点**：极易保证操作互斥与并发正确性；
- **缺点**：数据结构上的所有操作被完全**串行化（Serialized）**，即使两个线程访问链表中相距甚远的不同区段也无法并行，严重制约并行应用的可扩展性。

### 3.3 方案 2：细粒度“手递手”锁 / Lock Coupling（Slides 39–47）

为了允许多个线程在链表的不同区段并发遍历与修改，可为每个节点分配一把独立互斥锁，采用**手递手锁（Hand-over-Hand Locking，又称锁耦合 Lock Coupling）**策略：线程在遍历时始终同时持有相邻两个节点 `prev` 与 `cur` 的锁，只有先获取下一个节点的锁之后，才释放前驱节点 `old_prev` 的锁。

**双线程并发推进示例（Slides 41–44）**：
在链表 `3 -> 5 -> 10 -> 11 -> 18` 中，Thread 0 执行 `delete(11)`，Thread 1 随后执行 `delete(10)`：
1. Thread 0 沿着链表手递手前进，先后锁住 `(3, 5)` -> `(5, 10)` -> `(10, 11)`；此时 Thread 0 释放了 `3` 和 `5` 的锁；
2. Thread 1 启动 `delete(10)`，得以与 Thread 0 并行地在链表前半段推进，锁住 `(3, 5)`，接着尝试获取 `Node(10)` 的锁并在此处短暂等待 Thread 0；
3. Thread 0 将 `Node(10)->next` 改指 `Node(18)`，释放 `Node(10)` 和 `Node(11)` 的锁并 `delete Node(11)`；
4. Thread 1 立即获得 `Node(10)` 的锁（同时持有 `Node(5)` 与 `Node(10)`），此时它观测到的 `Node(10)->next` 已经是更新后的 `Node(18)`，安全地将 `Node(5)->next` 改指 `Node(18)` 并删除 `Node(10)`，最终链表正确地变为 `3 -> 5 -> 18`。

**细粒度手递手锁的完整代码实现（Slide 45）**：

```cpp
struct Node {
  int value;
  Node* next;
  Lock* lock;
};

struct List {
  Node* head;
  Lock* lock;
};

void insert(List* list, int value) {
  Node* n = new Node;
  n->value = value;
  // assume case of insert before head handled
  // here (to keep slide simple)
  Node* prev, *cur;

  lock(list->lock);
  prev = list->head;

  lock(prev->lock);
  unlock(list->lock);

  cur = prev->next;
  if (cur) lock(cur->lock);

  while (cur) {
    if (cur->value > value)
      break;

    Node* old_prev = prev;
    prev = cur;
    cur = cur->next;
    unlock(old_prev->lock);
    if (cur) lock(cur->lock);
  }
  n->next = cur;
  prev->next = n;
  unlock(prev->lock);
  if (cur) unlock(cur->lock);
}

void delete(List* list, int value) {
  // assume case of delete head handled here
  // (to keep slide simple)
  Node* prev, *cur;

  lock(list->lock);
  prev = list->head;
  lock(prev->lock);
  unlock(list->lock);

  cur = prev->next;
  if (cur) lock(cur->lock);

  while (cur) {
    if (cur->value == value) {
      prev->next = cur->next;
      unlock(prev->lock);
      unlock(cur->lock);
      delete cur;
      return;
    }
    Node* old_prev = prev;
    prev = cur;
    cur = cur->next;
    unlock(old_prev->lock);
    if (cur) lock(cur->lock);
  }
  unlock(prev->lock);
}
```

> **课堂思考题（Slide 45）**：上述 `insert()` 实现还有进一步优化的空间，应该如何改进？（提示：在确认 `cur->value > value` 并准备将新节点 `n` 插入 `prev` 与 `cur` 之间时，因为 `prev->lock` 已被当前线程持有，其他任何线程既无法修改 `prev->next` 也无法删除 `cur`，因此可以在修改指针前更早释放 `cur->lock`；此外，引入永不删除的哨兵头节点可彻底省去 `list->lock`。）

**细粒度锁的收益、挑战与成本（Slide 46）**：
- **目标**：开启数据结构操作内部的并行性，降低对单全局锁的争用（链表不同区段的操作可真正并行）；
- **挑战（正确性难以保证）**：
  - 精确判定哪些操作窗口需要互斥保护；
  - **死锁风险**（自检：为什么一眼就能判断上述手递手链表代码是无死锁的？因为所有线程严格按照链表从头到尾的单调顺序依次获取锁，不存在循环等待）；
  - **活锁风险**；
- **代价**：
  - 遍历每前进一个节点都需要执行一次加锁与解锁操作——不仅增加了大量额外指令，更致命的是**把原本纯只读的链表遍历变成了每一步都要触发缓存写失效（`BusRdX`）的内存写操作**；
  - 额外的存储开销（每个节点额外保存一把锁）；
  - **折中方案思考**：如何在并行度与锁开销之间取得平衡？类似任务划分粒度的权衡，可以采用**分段锁 / 锁条带化（Lock Striping）**或将多个连续元素打包为块节点，每块共享一把锁。

**课后拓展练习（Slide 47）**：为如下二叉搜索树（Binary Search Tree）设计支持 `insert` 与 `delete` 的细粒度锁实现：

```cpp
struct Tree {
  Node* root;
};

struct Node {
  int value;
  Node* left;
  Node* right;
};

void insert(Tree* tree, int value);
void delete(Tree* tree, int value);
```

### 3.4 延伸同步范式：乐观同步（Optimistic）与惰性同步（Lazy）链表

在并发数据结构体系（如 Herlihy & Shavit《多处理器编程的艺术》第 9 章，与本讲手递手锁和第 6 节 Harris 无锁链表一脉相承）中，为了解决细粒度手递手锁在遍历阶段每步加锁的沉重开销，衍生出了两种重要的中间范式：

1. **乐观同步（Optimistic Synchronization）**：
   - **核心思想**：搜索定位阶段**完全不加锁**（纯只读遍历，零缓存写流量），找到目标位置 `(prev, cur)` 后，按顺序锁住 `prev->lock` 与 `cur->lock`；
   - **二次验证（Validation）**：由于无锁遍历期间链表结构可能已被其他线程修改，获取双锁后必须从 `head` 重新遍历验证：`prev` 仍然从 `head` 可达，且 `prev->next == cur`。若验证通过则安全执行插入或删除；若验证失败则释放双锁并从头重试。
   - **代价**：每次操作（含 `contains`）都需要遍历链表两次（定位一次 + 验证一次），且 `contains` 仍需获取锁。

2. **惰性同步（Lazy Synchronization）**：
   - **核心思想**：在每个节点中增加一个布尔字段 `bool marked`（**逻辑删除标记**），将删除操作拆分为两个严格有序的阶段：
     - **阶段 1（逻辑删除）**：锁住 `prev` 与 `cur`，验证 `!prev->marked && !cur->marked && prev->next == cur` 后，置 `cur->marked = true`（此步即为删除操作的线性化点）；
     - **阶段 2（物理摘除）**：在仍持有双锁的情况下修改 `prev->next = cur->next`，将节点从链表中物理移除。
   - **关键收益**：验证操作不再需要从 `head` 重头遍历，仅需 $O(1)$ 检查 `!prev->marked && !cur->marked && prev->next == cur`；更重要的是，**`contains()` 操作完全无需加锁且为无等待（Wait-Free）**——只需无锁遍历至 `cur->value >= value`，返回 `cur->value == value && !cur->marked` 即可。

---

## 4. 无锁数据结构导论与单读写者无锁队列（Slides 48–53）

### 4.1 阻塞式算法 vs 非阻塞式 / 无锁算法（Slides 49–50）

**阻塞式算法 / 数据结构（Blocking Algorithms，Slide 49）**：
- 若一个算法允许**单个线程无限期地阻止其他线程完成对共享数据结构的操作**，则称该算法是阻塞式的。
- **典型场景**：Thread 0 获取了链表中某节点的锁，随后被操作系统换出（Preempted）、发生崩溃（Crash）或遭遇极慢的缺页中断（Page Fault）。此时虽然 Thread 0 本身没有在积极修改数据，但所有依赖该锁的其他线程全部无法完成操作。
- **重要结论**：**凡是使用锁的算法均为阻塞式算法**，无论底层锁实现采用忙等自旋（Spinning）还是操作系统休眠阻塞（Preemption）。

**无锁算法（Lock-Free Algorithms，Slide 50）**：
- 若一个非阻塞算法能够保证**在任意时刻总有至少某个线程能够取得进展（“系统级进展 / Systemwide Progress”）**，则称其为**无锁（Lock-Free）**算法。
- 在无锁设计中，操作系统不可能通过在“不合时宜的时机”抢占某个线程而让整个系统停摆。
- **注意**：无锁定义保证的是系统整体进展，**并不防止单个特定线程遭遇饥饿（Starvation）**。

**补充：非阻塞进展保证完整层级（Progress Guarantees）**：

| 进展级别 | 正式定义 | 抗线程挂起/抢占 | 抗单线程饥饿 | 典型案例 |
| :--- | :--- | :---: | :---: | :--- |
| **无障碍（Obstruction-Free）** | 若某个线程在**孤立执行**（无其他线程并发干扰）的情况下，能在有限步内完成操作 | 是 | 否（可能活锁） | 简易 STM、乐观退避算法 |
| **无锁（Lock-Free）** | 只要线程持续执行，在有限步内**至少有一个线程**保证完成操作（系统级进展） | 是 | 否（单线程可能饿死） | Treiber 栈、Michael-Scott 队列、Harris 链表 |
| **无等待（Wait-Free）** | **每一个线程**无论其他线程执行速度如何，均保证在有界有限步内完成自身操作 | 是 | 是（无饥饿） | 原子 Fetch-and-Add、Lazy 链表 `contains()`、SPSC 队列 |

### 4.2 单生产者单消费者（SPSC）有界无锁队列（Slide 51）

在仅有两个线程（1 个生产者写 `tail`，1 个消费者写 `head`）同时访问队列的场景下，环形数组队列完全不需要任何锁或原子 RMW 指令（假设顺序一致性内存模型，或在弱序硬件上配合适当的内存屏障 / C++11 `std::atomic`）：

```cpp
struct Queue {
  int data[N];
  int head;   // head of queue
  int tail;   // next free element
};

void init(Queue* q) {
  q->head = q->tail = 0;
}

// return false if queue is full
bool push(Queue* q, int value) {
  // queue is full if tail is element before head
  if (q->tail == MOD_N(q->head - 1))
    return false;

  q->data[q->tail] = value;
  q->tail = MOD_N(q->tail + 1);
  return true;
}

// returns false if queue is empty
bool pop(Queue* q, int* value) {
  // if not empty
  if (q->head != q->tail) {
    *value = q->data[q->head];
    q->head = MOD_N(q->head + 1);
    return true;
  }
  return false;
}
```

两个线程从不同步等待彼此：队列为空时 `pop` 直接返回 `false`，队列已满时 `push` 直接返回 `false`。

### 4.3 单生产者单消费者（SPSC）无界无锁队列（Slides 52–53）

当需要支持动态增长的无界队列时，可采用基于链表的 SPSC 无锁设计（源自 *Dr. Dobb's Journal*，同样假设顺序一致性或适当内存屏障）：

```cpp
struct Node {
  Node* next;
  int   value;
};

struct Queue {
  Node* head;
  Node* tail;
  Node* reclaim;
};

void init(Queue* q) {
  q->head = q->tail = q->reclaim = new Node;
}

void push(Queue* q, int value) {
  Node* n = new Node;
  n->next = NULL;
  n->value = value;

  q->tail->next = n;
  q->tail = q->tail->next;

  while (q->reclaim != q->head) {
    Node* tmp = q->reclaim;
    q->reclaim = q->reclaim->next;
    delete tmp;
  }
}

// returns false if queue is empty
bool pop(Queue* q, int* value) {
  if (q->head != q->tail) {
    *value = q->head->next->value;
    q->head = q->head->next;
    return true;
  }
  return false;
}
```

该设计包含三项精巧的不变式（Slide 52）：
- 若队列非空，`tail` 指向最后一个被加入的节点；
- `head` 始终指向队列**首个有效元素的前驱节点**（哨兵节点，避免空队列时的指针冲突）；
- 所有节点的内存分配（`new`）与回收（`delete`）**完全由同一个线程（生产者线程）在 `push` 中通过 `reclaim` 指针完成**，消费者绝不释放节点，从而避免了多线程内存回收竞态。

**指针状态演进追踪（Slide 53）**：
1. **初始状态（`init`）**：创建一个空哨兵节点 `S0`，`head = tail = reclaim = S0`。
2. **`push(3)`、`push(10)`**：链表变为 `S0 -> [3] -> [10]`；`head = reclaim = S0`，`tail = [10]`。
3. **`pop()`（返回 `3`）**：消费者读取 `head->next->value`（即 `3`）并将 `head` 前移至 `[3]`；此时 `reclaim = S0`，`head = [3]`，`tail = [10]`（节点 `S0` 已逻辑废弃，等待回收）。
4. **`pop()`（返回 `10`）**：消费者读取 `head->next->value`（即 `10`）并将 `head` 前移至 `[10]`；此时 `reclaim = S0`，`head = tail = [10]`。
5. **`pop()`（返回 `false`）**：检测到 `head == tail`，队列为空，直接返回 `false`。
6. **`push(5)`（触发回收）**：生产者追加 `[5]` 使 `tail = [5]`，随后 `while (reclaim != head)` 循环依次释放 `S0` 和 `[3]`，并推进 `reclaim` 直至 `reclaim == head == [10]`，最终链表仅保留 `[10](哨兵) -> [5]`。

---

## 5. 无锁栈、ABA 问题与安全内存回收（Slides 54–59）

当扩展到**多生产者多消费者（MPMC）**场景时，必须借助原子 `compare_and_swap`（CAS）协调并发修改。

### 5.1 无锁栈初版（Treiber Stack，Slide 54）

```cpp
struct Node {
  Node* next;
  int   value;
};

struct Stack {
  Node* top;
};

void init(Stack* s) {
  s->top = NULL;
}

void push(Stack* s, Node* n) {
  while (1) {
    Node* old_top = s->top;
    n->next = old_top;
    if (compare_and_swap(&s->top, old_top, n) == old_top)
      return;
  }
}

Node* pop(Stack* s) {
  while (1) {
    Node* old_top = s->top;
    if (old_top == NULL)
      return NULL;
    Node* new_top = old_top->next;
    if (compare_and_swap(&s->top, old_top, new_top) == old_top)
      return old_top;
  }
}
```

**核心思想**：只要在读取快照与提交修改之间没有其他线程改变过栈顶，当前线程的 CAS 修改即可提交成功。与细粒度锁的关键区别在于：细粒度锁仍会锁定数据结构的一部分，而无锁栈中线程**在任何时刻都不持有任何锁**（上述代码同样假设顺序一致性或适当内存屏障）。

### 5.2 ABA 问题（Slide 55）

然而，上述初版无锁栈隐藏着一个极其隐蔽的正确性缺陷——**ABA 问题**。

![Slide 55：无锁栈中的 ABA 问题时序图（注意：A、B、C、D 代表节点的内存地址而非节点内存储的数值）](/assets/images/finegrainedsync_s55.png)

假设初始栈结构为 `top -> A -> B -> C`（注意：`A`、`B`、`C`、`D` 均代表**节点的内存地址**，而非节点中存储的值）：
1. **Thread 0** 开始执行 `pop()`，读取局部变量 `old_top = A`、`new_top = A->next = B`，随后在执行 CAS 之前被抢占暂停；
2. **Thread 1** 执行完整 `pop()`，弹出并返回节点 `A`，此时栈变为 `top -> B -> C`；
3. **Thread 1** 执行 `push(D)`，将新节点 `D` 压入栈顶，栈变为 `top -> D -> B -> C`；
4. **Thread 1** 复用地址为 `A` 的节点（例如修改 `A->value = 42`）并执行 `push(A)`，此时栈变为 `top -> A -> D -> B -> C`；
5. **Thread 0** 恢复执行 `compare_and_swap(&s->top, A, B)`：由于当前 `s->top` 的地址恰好再次等于 `A`，**CAS 误判栈未发生变化而成功提交，将 `s->top` 强行改写为 `B`**！
6. 最终栈变为 `top -> B -> C`，**节点 `D` 凭空消失，栈结构遭到彻底破坏！**

### 5.3 基于计数器与双宽 CAS 解决 ABA 问题（Slides 56–57）

为检测节点地址虽相同但栈状态已变更的情况，可为栈引入单调递增的弹出计数器 `pop_count`（又称版本号 / Tagged Pointer 思想），在 `pop` 提交时使用**双比较并交换（DCAS / Doubleword CAS）**同时验证并更新 `top` 与 `pop_count`（Slide 56）：

```cpp
struct Node {
  Node* next;
  int   value;
};

struct Stack {
  Node* top;
  int   pop_count;
};

void init(Stack* s) {
  s->top = NULL;
}

void push(Stack* s, Node* n) {
  while (1) {
    Node* old_top = s->top;
    n->next = old_top;
    if (compare_and_swap(&s->top, old_top, n) == old_top)
      return;
  }
}

Node* pop(Stack* s) {
  while (1) {
    int pop_count = s->pop_count;
    Node* top = s->top;
    if (top == NULL)
      return NULL;
    Node* new_top = top->next;
    // test to see if either have changed
    // (assume function returns true if no changes)
    if (double_compare_and_swap(&s->top,       top,       new_top,
                                &s->pop_count, pop_count, pop_count + 1))
      return top;
  }
}
```

此外，也可通过严格控制节点内存分配与复用策略来缓解 ABA 问题。

**x86 架构上的双宽 CAS 指令（Slide 57）**：
- 严格来说，x86 并不支持任意两个不连续地址的通用“双地址 CAS（DCAS）”，但支持针对**内存连续区域**的**双倍字宽 CAS（Double-Wide CAS）**。只要确保结构体中 `top` 与 `pop_count` 字段在内存中紧邻排布，即可使用单条指令原子比较并交换二者：
  - **`cmpxchg8b`**（Compare and Exchange 8 Bytes）：原子比较并交换连续 8 字节（可用于两个 32 位值）；
  - **`cmpxchg16b`**（Compare and Exchange 16 Bytes）：原子比较并交换连续 16 字节（可用于两个 64 位值，如 64 位指针 + 64 位版本号）。

### 5.4 另一核心难题：访问已释放内存（Use-After-Free，Slide 58）

当栈接口改为按值 `push(s, int value)`（内部 `new Node`）和 `int pop(s)`（内部 `delete old.top`）时，即使引入了 `doubleword_compare_and_swap` 解决了 ABA 问题，依然存在致命的内存安全隐患：

```cpp
struct Node {
  Node* next;
  int   value;
};

struct Stack {
  Node* top;
  int   pop_count;
};

void init(Stack* s) {
  s->top = NULL;
}

void push(Stack* s, int value) {
  Node* n = new Node;
  n->value = value;
  while (1) {
    Node* old_top = s->top;
    n->next = old_top;
    if (compare_and_swap(&s->top, old_top, n) == old_top)
      return;
  }
}

int pop(Stack* s) {
  while (1) {
    Stack old;
    old.pop_count = s->pop_count;
    old.top = s->top;
    if (old.top == NULL)
      return NULL;

    Stack new_stack;
    new_stack.top = old.top->next;   // <--- 危险！old.top 此时可能已被其他弹出它的线程 delete！
    new_stack.pop_count = old.pop_count + 1;

    if (doubleword_compare_and_swap(s, old, new_stack)) {
      int value = old.top->value;
      delete old.top;
      return value;
    }
  }
}
```

在执行 `new_stack.top = old.top->next` 这一行解引用时，另一个线程可能已经抢先弹出了 `old.top` 并调用了 `delete old.top`，导致当前线程触发**释放后使用（Use-After-Free）**甚至段错误（Segmentation Fault）。

### 5.5 进阶主题：风险指针（Hazard Pointers，Slide 59）

为解决无锁数据结构中的安全内存回收问题，核心原则是：**在确认所有其他线程均不再持有某节点的引用之前，推迟释放该节点**。风险指针（Hazard Pointers）通过为每个线程维护一个公开可读的 `hazard` 指针以及私有的待回收列表 `retireList` 来实现该机制：

```cpp
struct Node {
  Node* next;
  int value;
};

struct Stack {
  Node* top;
  int pop_count;
};

// per thread ptr (node that cannot
// be deleted since the thread is
// accessing it)
Node* hazard;

// list of nodes this thread must
// delete (this is a per thread list)
Node* retireList;
int   retireListSize;

void init(Stack* s) {
  s->top = NULL;
}

void push(Stack* s, int value) {
  Node* n = new Node;
  n->value = value;
  while (1) {
    Node* old_top = s->top;
    n->next = old_top;
    if (compare_and_swap(&s->top, old_top, n) == old_top)
      return;
  }
}

int pop(Stack* s) {
  while (1) {
    Stack old;
    old.pop_count = s->pop_count;
    old.top = hazard = s->top;
    if (old.top == NULL) {
      return NULL;
    }

    Stack new_stack;
    new_stack.top = old.top->next;
    new_stack.pop_count = old.pop_count + 1;

    if (doubleword_compare_and_swap(s, old, new_stack)) {
      int value = old.top->value;
      retire(old.top);
      return value;
    }
    hazard = NULL;
  }
}

// delete nodes if possible
void retire(Node* ptr) {
  push(retireList, ptr);
  retireListSize++;
  if (retireListSize > THRESHOLD) {
    for (each node n in retireList) {
      if (n not pointed to by any thread's hazard pointer) {
        remove n from list;
        delete n;
      }
    }
  }
}
```

*(工程注：上述为课堂概念演示版代码；在工业级实现中，设置 `hazard = s->top` 后还必须插入内存屏障并二次验证 `s->top` 未发生变化，且 `pop` 返回前需清除 `hazard = NULL`，详情见精学指南的深度剖析。)*

---

## 6. 无锁链表、性能实测与工程实践权衡（Slides 60–66）

### 6.1 无锁链表插入（Slide 60）

如果假设链表**仅支持插入操作（不含删除）**，则无锁插入 `insert_after` 的实现非常简洁：

```cpp
struct Node {
  int value;
  Node* next;
};

struct List {
  Node* head;
};

// insert new node after specified node
void insert_after(List* list, Node* after, int value) {
  Node* n = new Node;
  n->value = value;
  // assume case of insert into empty list handled
  // here (keep code on slide simple for class discussion)
  Node* prev = list->head;
  while (prev->next) {
    if (prev == after) {
      while (1) {
        Node* old_next = prev->next;
        n->next = old_next;
        if (compare_and_swap(&prev->next, old_next, n) == old_next)
          return;
      }
    }
    prev = prev->next;
  }
}
```

相比第 3 节的细粒度手递手锁实现，该无锁插入具有两大显著优势：
- 遍历过程**完全没有加锁/解锁的指令与缓存写失效开销**；
- **零每节点锁存储开销**。

### 6.2 无锁链表删除的并发困境与 Harris (2001) 两阶段删除（Slide 61）

一旦需要同时支持**无锁删除**，数据结构设计就会陡然复杂。考虑链表 `A -> B -> C -> D` 上同时发生两个操作：
- **线程 1** 删除节点 `B`：执行 `CAS(&A->next, B, C)`；
- **线程 2** 在节点 `B` 之后插入新节点 `E`：设置 `E->next = C`，执行 `CAS(&B->next, C, E)`。

由于两次 CAS 分别作用于**两个互不相同的内存地址**（`&A->next` 与 `&B->next`），**两条 CAS 会同时成功**！结果是：
- 主链表变为 `A -> C -> D`；
- 节点 `B` 的 `next` 指向了 `E`（`B -> E -> C -> D`），但 `B` 自身已被从主链表中摘除！因此新插入的节点 `E` 实际上并未进入链表，造成静默数据丢失。

**经典文献方案（Slide 61 引用）**：
- **Harris (2001)**：《*A Pragmatic Implementation of Non-blocking Linked-Lists*》
- **Fomitchev (2004)**：《*Lock-free linked lists and skip lists*》

**延伸说明（Harris 2001 核心机制）**：由于 64 位/32 位对齐节点指针的最低位（LSB）恒为 `0`，Harris 算法借用 `next` 指针的最低位作为**逻辑删除标记位（Marked Bit）**，将删除严格分为两步：
1. **逻辑标记**：先用 CAS 原子性地将 `B->next` 从 `<C, 0>` 改为 `<C, 1>`（逻辑上宣告 `B` 已删除且冻结其 `next` 字段）。此后若线程 2 尝试 `CAS(&B->next, <C, 0>, <E, 0>)` 插入 `E`，因标记位变为 `1`，CAS 必然失败并触发重试；
2. **物理摘除（与协作 Helping）**：随后用 CAS 将 `A->next` 从 `<B, 0>` 改为 `<C, 0>`。若删除线程在两步之间被挂起，任何后续遍历遇到已标记节点的线程都会主动协助完成物理摘除，从而严格保证整个链表的无锁性（Lock-Freedom）。

### 6.3 无锁算法 vs 锁实现性能对比（Slide 62）

![Slide 62：无锁算法与细粒度锁相对于 pthread_mutex 互斥锁的归一化运行时间对比（横轴为线程数 1–128，纵轴越低越快；lf = lock-free，fg = fine-grained lock；图源：Hunt 2011）](/assets/images/finegrainedsync_s62.png)

Hunt (2011)《*Characterizing the Performance and Energy Efficiency of Lock-Free Data Structures*》在 1 至 128 线程下对比了队列（Queue）、双端队列（Dequeue）与链表（Linked List）的归一化运行时间（基准 `1.0` 为 `pthread_mutex` 全局锁，纵轴数值越低表示越快）：
- **链表（Linked List）**：细粒度手递手锁（`fg`）在 1–2 线程时比全局锁慢达 $2.7\times$，在 16 线程时短暂优于全局锁（约 $0.6\times$），但在 32–128 线程时因遍历路径上极端的锁争用与缓存行写失效风暴性能急剧崩塌（128 线程时退化至 $3.0\times - 3.5\times$）；而无锁链表（`lf`）从 2 线程起便持续领先，在 8–128 线程下稳定压低至 $0.1\times - 0.2\times$。
- **队列与双端队列（Queue / Dequeue）**：在低并发（1–16 线程）下，由于 CAS 循环重试与内存栅栏开销，无锁实现往往**慢于** `pthread_mutex`（归一化耗时达 $1.1\times - 2.3\times$）；只有在高并发（32–128 线程）下，无锁队列才逐步超越互斥锁（降至 $0.4\times - 0.7\times$）。

### 6.4 工程实践总结、事务内存预告与延伸阅读（Slides 63–66）

**工程实践中为何需要无锁数据结构？（Slide 63）**：
- 在本课程优化并行程序（如科学计算、图形学、机器学习、数据分析）时，通常假设**只有你的程序独占整台机器**以追求极致性能。在这种独占环境下，设计良好的基于锁的代码往往**与无锁代码一样快（甚至更快）**，而且实现简单得多。
- 但在多租户或高并发服务场景（如数据库、Web 服务器）中，线程数远超物理核心数，持锁线程在临界区内可能遭遇**缺页中断（Page Fault）**、**操作系统抢占（Preemption）**或崩溃。此时基于锁的设计会引发操作系统课程中经典的棘手性能与可靠性问题：
  - **优先级反转（Priority Inversion）**；
  - **锁护航效应（Lock Convoying）**；
  - **临界区内崩溃导致永久死锁**。
  在这些场景下，无锁非阻塞设计展现出不可替代的系统韧性。

**本讲总结（Slide 64）**：
- 使用**细粒度锁**可降低共享数据结构的锁争用、提升并发度，但会提高代码复杂度（更易引入竞态/死锁）并增加执行期加解锁开销；
- **无锁数据结构**提供了非阻塞方案以规避锁的诸多陷阱，但实现极其棘手（且解决 ABA、安全内存回收本身也带有不可忽视的额外开销），并且在现代弱内存一致性硬件上仍需正确插入内存栅栏；
- **关键认知**：**无锁设计并不消除争用（Contention）**——在高并发热点地址上，CAS 同样会频繁失败并迫使线程持续自旋重试。

**下讲预告：事务内存（Transactional Memory，Slide 65）**：
- **问**：在前述无锁实现中，`compare_and_swap` 究竟扮演了什么角色？
- **答**：用于检测“在当前线程执行操作中途，是否有其他线程修改了该数据结构”。
- **下讲主题（Lecture 17）**：**事务内存（Transactional Memory）**——一种更通用的推测并发机制，允许系统乐观推测整个复合操作能在其他线程修改结构前顺利完成，并在检测到并发冲突时提供自动“中止（Abort）与回滚”机制。

**延伸阅读（Slide 66）**：
- Michael & Scott (1996), *Simple, Fast and Practical Non-Blocking and Blocking Concurrent Queue Algorithms*（经典多读写者无锁队列算法）；
- Harris (2001), *A Pragmatic Implementation of Non-Blocking Linked-Lists*；
- Michael Sullivan, *Relaxed Memory Calculus (RMC) compiler* (`https://github.com/msullivan/rmc-compiler`)；
- 工程实践文章：
  - *Lock-Free Code: A False Sense of Security* (`http://www.drdobbs.com/cpp/lock-free-code-a-false-sense-of-security/210600279`)；
  - *Common Pitfalls in Writing Lock-Free Algorithms* (`http://developers.memsql.com/blog/common-pitfalls-in-writing-lock-free-algorithms/`)。
