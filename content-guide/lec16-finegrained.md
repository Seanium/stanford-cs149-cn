在 [Lecture 14（缓存一致性）](../lec14-coherence/) 与 [Lecture 15（内存一致性模型）](../lec15-consistency/) 中，我们分别解决了“单地址多副本一致”与“跨地址读写全局顺序”两大硬件地基问题。进入 **Stanford CS149 Lecture 16: Implementing Locks, Fine-Grained Synchronization, and Lock-Free Programming**，视角从硬件协议正式跃迁至**高并发同步原语与并发数据结构工程**：在缓存一致性硬件与原子指令之上，如何实现不打爆片上互连的高扩展锁？如何将全局互斥拆解为可证明无死锁的细粒度锁？以及何时该跨越阻塞边界，借助原子原语、内存安全回收与逻辑标记构建无锁（Lock-Free）数据结构？

本精学导读严格以 CS149 第 16 讲全部 66 页原始讲义为蓝本，从第一性原理出发，贯通**总线流量定量推导 → 硬件原子原语微架构 → 手递手锁全序无死锁证明 → SPSC/Treiber/Harris 无锁数据结构与 ABA/UAF 治理 → Hunt (2011) 实证性能边界**的完整技术链路。

---

## 一、核心脉络与直觉建立：从互斥正确性到互连可扩展性

### 1.1 模块 III 定位与全讲知识图谱

在 CS149 后半程共享内存并发架构栈中，本讲处于承上启下的枢纽位置：
- **承上（L14–L15）**：自旋锁在多核上为何崩溃，根因正是 L14 的 `BusRdX` 写失效风暴；无锁队列与风险指针在 ARM/RISC-V 上为何出现脏读或段错误，根因正是 L15 的弱内存序重排。
- **启下（L17–L18）**：无锁算法中反复用 `CAS` 检查“在我操作期间是否有人改过数据”，本质上是单字粒度的**乐观并发控制**——[Lecture 17（事务内存 I）](../lec17-transactions/) 将把这一模式推广为任意多字内存区域的声明式原子事务。

```text
                       [ Lecture 16: 细粒度同步与无锁并发架构全景 ]
                                           │
         ┌─────────────────────────────────┼─────────────────────────────────┐
         ▼                                 ▼                                 ▼
 1. 硬件锁实现与一致性流量           2. 细粒度锁与数据结构并发          3. 非阻塞与无锁编程
  - MSI 总线流量视角                 - 有序链表双线程指针破坏           - 阻塞 vs Lock-Free vs Wait-Free
  - T&S → TTAS → Ticket → MCS       - 全局锁 vs 手递手锁 (Coupling)     - SPSC 有界/无界无锁队列
  - 释放流量: 饱和 → O(P²) → O(P) → O(1) - 严格全序无死锁形式化证明       - Treiber 栈、ABA 与 cmpxchg16b
  - 原子原语: cmpxchg / LL-SC / atomic - 锁粒度权衡 (分段锁/哨兵节点)    - UAF、Hazard Pointers 与 EBR
                                                                       - Harris 两阶段无锁链表与 Hunt 基准
```

### 1.2 三大并发异常辨析与进展保证层级

设计任何并发同步机制前，必须先用精确的工程术语区分三类异常状态（Slides 3–13）：**死锁与活锁属于程序正确性缺陷**（系统无法产生有效输出），而**饥饿属于调度公平性缺陷**（系统整体仍在向前推进）。

| 并发异常 | 严格定义 | 故障类别 | 系统是否消耗 CPU | 典型系统与生活映射 |
| :--- | :--- | :---: | :---: | :--- |
| **死锁**（Deadlock） | 系统存在未完成操作，但相互占有对方所需排他资源且无人释放，**所有相关线程永久停滞** | **正确性** | 休眠阻塞（或无效自旋） | 双线程互向已满有限队列投递；环形阻塞 `MsgSend(id+1)` 后 `MsgRecv(id-1)` |
| **活锁**（Livelock） | 线程持续执行指令并切换状态，但**没有线程跨越有效进展边界** | **正确性** | **100% 满载空转** | 走廊迎面礼让反复撞到同侧；事务/重试循环持续冲突中止并重启 |
| **饥饿**（Starvation） | **系统整体持续取得进展**，但特定线程长期得不到资源调度（通常非永久状态） | **公平性** | 视等待方式而定 | 弱公平自旋锁下某核心持续抢输；低优先级队列被持续涌入的高优先级任务压制 |

触发**死锁**必须同时满足 **Coffman 四条件**（Slide 8）：① **互斥**（Mutual Exclusion，资源排他占有）、② **占有并等待**（Hold and Wait，持已有资源同时申请新资源）、③ **不可抢占**（No Preemption，未完成前不强制剥夺资源）、④ **循环等待**（Circular Wait，资源等待图存在有向环）。只要从架构上彻底破坏其中任意一条（最常见的是打破循环等待），死锁便在数学上被根除。

![Slide 6 精读：自然界中的经典死锁隐喻——左图苍鹭试图吞食青蛙却反被青蛙死死掐住咽喉，右图树蛙咬住蛇的同时蛇身死锁缠绕，双方各自占据对方推进所需的排他资源且拒不退让，精准对应 Coffman 循环等待条件](/assets/images/finegrainedsync_s06.png)

对比之下，**饥饿**的本质在于策略倾斜而非拓扑死环：如下方路口模型所示，只要南北向高优先级车流停止，东西向车辆即可立即恢复通行。

![Slide 13 精读：饥饿（Starvation）的交通模型——假设东西向黄车必须礼让南北向绿车，当绿车源源不断通过时，路口整体吞吐并未归零（系统有进展），但黄车被迫无限等待，直观体现饥饿属于公平性而非永久死锁](/assets/images/finegrainedsync_s13.png)

当我们将视野扩展到**无锁编程**时，必须清晰界定**阻塞算法**（Blocking）与**非阻塞算法**（Non-Blocking）的严格边界（Slides 49–50）：

> **核心判据（Slide 49）**：凡是允许一个线程的停顿（被 OS 抢占换出、发生缺页中断、进程崩溃或执行极慢）导致其他线程无限期无法完成操作的算法，都是**阻塞算法**。**只要算法使用了锁，无论底层实现是自旋锁（Spinlock）还是休眠互斥量（Mutex），它都必然是阻塞算法！**

非阻塞算法按严格强弱包含关系分为三级（$\text{Wait-Free} \subset \text{Lock-Free} \subset \text{Obstruction-Free}$）：

| 进展层级 | 形式化保证 | 免疫单线程被抢占/崩溃 | 免疫活锁 | 免疫单线程饥饿 | 典型代表 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **无障碍**（Obstruction-Free） | 任意线程在**孤立执行**（其他线程暂停）时必在有限步内完成 | 是 | 否 | 否 | 需外部竞争管理器的乐观 STM |
| **无锁**（Lock-Free） | 在任意并发交错下，有限步内**至少有一个线程**完成操作（**全局进展**） | 是 | 是 | **否** | Treiber 无锁栈、Michael-Scott 队列、Harris 无锁链表 |
| **无等待**（Wait-Free） | **每一个线程**均在有界步数内独立完成操作，不受他核调度影响 | 是 | 是 | **是** | 硬件原子 `fetch_add`、SPSC 环形队列、Lazy 链表 `contains()` |

### 1.3 第一性原理直觉：为什么“正确加锁”在多核上会反噬性能？

<div class="intuition-box" markdown="1">
<div class="box-label">核心直觉 · 同步开销的物理本质不是指令数，而是缓存行所有权迁移</div>

很多开发者以为互斥锁只是多执行了几条汇编指令，但在多核写回缓存（MSI/MESI）硬件上，**每一次原子读-改-写指令（`ts` / `lock cmpxchg` / `atomicAdd`）本质上都是一次内存写操作**，硬件必须通过 `BusRdX` 获取目标 64 B 缓存行的**独占修改权**（`M` 态），并强制作废全系统所有其他核心缓存中的副本。

这一物理事实直接推导出本讲贯穿始终的两条反直觉铁律：
1. **等待绝不能发写请求**：如果在自旋等待期间反复执行原子写（如朴素 Test-and-Set），等待线程会把互连总线彻底打满，甚至连**正在临界区干活的持锁核心**都被剥夺缓存行、被迫排队等待总线解锁；
2. **遍历绝不能轻易加写锁**：手递手细粒度锁虽然释放了逻辑并行度，却把链表原本纯只读（`S` 态零流量共享）的遍历变成了沿途每节点一次加锁写（`BusRdX`），在高核心数下反而会在链表头部引爆毁灭性的缓存行乒乓风暴。

</div>

---

## 二、关键机制、数学推导与代码剖析

### 2.1 硬件锁演进：从 MSI 总线流量推导 T&S → TTAS → Ticket → MCS

讲义第 15–16 页特意复习了 **MSI 写回无效化状态机**：本地读缺失发 `BusRd` 进 `S` 态，本地写（或 `S → M` 升级）发 `BusRdX` 进 `M` 态，远端 `M` 核监听到 `BusRd` / `BusRdX` 必须 `flush` 脏行并降级为 `S` / `I`。以此为硬件度量尺，评判一把锁优劣的五大工程维度是（Slide 22）：**低无争用延迟**、**低互连总线流量**、**多核可扩展性**、**低存储开销**与**公平性**。

下面逐代拆解四类经典自旋锁的代码路径与一致性流量。

#### 第一代：朴素 Test-and-Set（T&S）锁（Slides 17, 19–21）

```asm
; 原子指令语义: ts R0, mem[addr] -> 读 mem[addr] 入 R0；若为 0 则置 1（均视为写事务）
lock:
    ts  R0, mem[addr]     ; 每次迭代都执行 RMW，强制发出 BusRdX 抢占 M 态！
    bnz R0, lock          ; 若旧值非 0，继续死循环发 BusRdX
unlock:
    st  mem[addr], #0     ; 写 0 释放锁（同样需要发 BusRdX 抢回缓存行！）
```

- **Slide 20 课堂思考题深度解答**：在 Slide 19 的三核时序图中，当 P1 持有锁期间，P2 与 P3 不断循环执行 `T&S`，每次都向总线广播 `BusRdX` 抢走锁缓存行的独占权。因此，**P1 在持有锁的绝大多数时间里，其本地私有缓存中根本没有该锁变量的有效副本（处于 `I` 态）**！等 P1 终于执行完临界区准备 `unlock` 时，它自己反而发生写缺失，不得不和正在疯狂轰炸总线的 P2、P3 一起排队争抢总线仲裁权，进一步拉长持锁时间与临界区本身的数据访存延迟（Slide 21 Culler-Singh-Gupta 基准曲线随核心数急剧恶化）。

#### 第二代：Test-and-Test-and-Set（TTAS）锁（Slides 23–25）

核心洞察：**等锁期间只需要知道“锁是不是还被占着”，用普通只读加载即可，缓存行安稳停留在 `S` 态本地命中，彻底消除持锁等待期的总线流量**。

```cpp
void Lock(volatile int* lock) { // 工程中须用 std::atomic<int>，防止编译器将 *lock 缓存在寄存器！
    while (1) {
        while (*lock != 0);             // 内循环：本地 L1 Cache S 态只读命中，0 总线流量
        if (test_and_set(lock) == 0)    // 仅在观测到锁释放瞬间才发原子写抢锁
            return;
    }
}
void Unlock(volatile int* lock) {
    *lock = 0;                          // 释放锁：发出 1 次 BusRdX，作废所有等待核的 S 副本
}
```

> **编译器陷阱（Slide 23 注释警示）**：若参数声明为普通 `int* lock` 且开启 `-O2` 优化，编译器认为循环体内无人修改 `*lock`，会直接把 `*lock` 提升（Hoist）到寄存器中只读一次，导致 `while (*lock != 0);` 退化为**永久死循环**！在现代 C++ 中必须使用 `std::atomic<int>` 并显式指定内存序。

#### 第三代：Ticket Lock（票号锁，Slide 26）与第四代 MCS 队列锁

TTAS 虽然清零了持锁期间的总线流量，却在**锁释放瞬间**遭遇惨烈的**惊群效应**（Thundering Herd）：所有等待核同时醒来齐发 `BusRdX`。**Ticket Lock** 借鉴银行叫号机思想，将“排队取号”与“等待叫号”解耦：

```cpp
struct TicketLock {
    std::atomic<int> next_ticket{0};
    std::atomic<int> now_serving{0};
};

void Lock(TicketLock* l) {
    int my_ticket = l->next_ticket.fetch_add(1, std::memory_order_relaxed); // 入队仅 1 次原子写
    while (l->now_serving.load(std::memory_order_acquire) != my_ticket);    // 只读自旋，胜者无需原子写！
}

void Unlock(TicketLock* l) {
    int next = l->now_serving.load(std::memory_order_relaxed) + 1;
    l->now_serving.store(next, std::memory_order_release);                  // 普通原子写推进叫号
}
```

注意 Ticket Lock 两个极其精妙的工程红利：① **胜者零原子写**：当 `now_serving` 递增匹配 `my_ticket` 时，目标核读完直接进入临界区，彻底消灭释放瞬间的多核 `BusRdX` 踩踏；② **天然 FIFO 严格公平**：先取号者必先持锁，彻底根除饥饿。若再进一步把等待标志分散到每个等待线程的**私有节点缓存行**上（**MCS Lock**），解锁者仅需定向写入队列中下一个节点的私有 `locked = false`，即可把单次锁交接的全局总线流量压缩到理论下界 **$O(1)$**。

<div class="formula-card" markdown="1">
<div class="box-label">数学推导 · P 核高争用下四代自旋锁单次锁交接的互连总线流量复杂度</div>

假设共有 $P$ 个处理器核心竞争同一把锁：当前 P0 持有锁并执行时长为 $T_{\text{cs}}$ 的临界区，其余 $P - 1$ 个核心正在自旋等待；单次总线仲裁周期为 $T_{\text{bus}}$。

1. **Test-and-Set（T&S）**：
   持锁等待期间总线被 $P-1$ 个核心的 `BusRdX` 完全饱和，单次持锁周期内无效写失效流量高达：
   $$C_{\text{T\&S, wait}} = \Theta\!\left(\frac{T_{\text{cs}}}{T_{\text{bus}}}\right)$$
   该流量与 $T_{\text{cs}}$ 成正比，无上限地扼杀同一互连上所有其他内存流量。

2. **Test-and-Test-and-Set（TTAS，为何是 $O(P^2)$？）**：
   - **等待期**：$P - 1$ 个核均处于 `S` 态本地命中，流量为 **$0$**。
   - **释放瞬间惊群级联**：
     - P0 执行 `*lock = 0` 发出 1 次 `BusRdX`，作废所有 $P - 1$ 个等待核；
     - $P - 1$ 个核同时读缺失，各发 1 次 `BusRd` 读到 `0`，随即集体执行 `test_and_set` 向总线涌入 **$P - 1$ 次串行化的 `BusRdX`**；
     - 核 $k_1$ 最先赢得仲裁置锁为 `1`；随后第 $j$ 个（$j = 2, \dots, P - 1$）抢锁核的 `BusRdX` 依次使前一个持有最新行的核失效并读到 `1` 失败，退回内循环重新发 `BusRd` 拉入 `S` 态——但随后第 $j+1, \dots, P-1$ 个尚未执行完 `BusRdX` 的核会**反复把已经退回只读循环的前序失败者再次作废**！
     - 计入全部失效重取与缓存行乒乓，单次锁交接在全缓存场景下触发的累计总线事务为：
       $$C_{\text{TTAS, release}} = 1 + (P - 1) + \sum_{j=1}^{P-1} O(j) = O(P^2)$$
     （即便采用指数退避缓解，最坏释放冲突仍引发 $O(P)$ 次 `BusRdX` 串行争用，延迟随 $P$ 恶化。）

3. **Ticket Lock（如何严格降至 $O(P)$？）**：
   解锁时 `now_serving++` 仅发出 **1 次 `BusRdX`** 作废所有等待核的 `now_serving` 行；随后 $P - 1$ 个等待核各自发出 **1 次 `BusRd`** 读取新票号。其中唯一匹配的核直接进临界区（**0 次额外 `BusRdX`**），其余 $P - 2$ 个核继续安静地在 `S` 态自旋。单次锁交接严格满足：
   $$C_{\text{Ticket, release}} = 1 \text{ 次 } \text{BusRdX} + (P - 1) \text{ 次 } \text{BusRd} = \Theta(P)$$
   （注：工业界实现 Ticket Lock 时需把 `next_ticket` 与 `now_serving` 隔离或谨慎评估，避免新入队线程的 `fetch_add(&next_ticket)` 与等待线程自旋读 `now_serving` 发生伪共享！）

4. **MCS Queue Lock（理论下界 $O(1)$）**：
   解锁时前驱核仅定点写入后继核独占缓存行上的 `next->locked = 0`，仅触发 1 次跨核失效与 1 次后继核 `BusRd`：
   $$C_{\text{MCS, release}} = O(1)$$

</div>

四代锁的核心特征横向对照如下：

| 锁类型 | 无争用延迟 | 持锁等待期流量 | 单次释放交接流量 | 存储开销 | 公平性（防饥饿） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Test-and-Set** | 最低 | 饱和 $\Theta(T_{\text{cs}}/T_{\text{bus}})$ | 极高 | 1 `int` | 无（易饥饿） |
| **TTAS** | 略高（先读后写） | **0** | $O(P^2)$（惊群风暴） | 1 `int` | 无（易饥饿） |
| **Ticket Lock** | 低（1 次 `fetch_add`） | **0** | **$O(P)$**（仅 1 次写失效） | 2 `int` | **严格 FIFO** |
| **MCS Lock** | 中（队列指针操作） | **0** | **$O(1)$**（点对点唤醒） | 每等待线程 1 节点 | **严格 FIFO** |

---

### 2.2 硬件原子原语全谱：CAS、Fetch-and-Op、LL/SC 与 `std::atomic`

不同指令集与计算平台提供了看似各异的原子指令（Slides 18, 27–31），但从计算理论与微架构来看，它们可以归结为两大族：**单指令原子读-改-写**（以 x86 `lock cmpxchg` 与 CUDA `atomicCAS` 为代表）与**乐观监视指令对**（以 ARM `LDREX`/`STREX` 为代表的 LL/SC）。

#### 1. 万能原语 `CAS` 与任意 `fetch-and-op` 构造（Slides 18, 27–29）

x86 的 `lock cmpxchg dst, src` 在总线/缓存行锁保护下原子比较 `dst == EAX`：相等则置 `ZF = 1` 并写入 `dst = src`；否则置 `ZF = 0` 并将实际旧值回写 `EAX`。CUDA 则为 GPU 提供了丰富的原生原子函数家族（`atomicAdd/Sub/Exch/Min/Max/Inc/Dec/And/Or/Xor/CAS`，Slide 27）。

更重要的是，**`atomicCAS` 在并发理论中具有无限共识数（Consensus Number = $\infty$），能通用合成任意原子 `fetch-and-op` 与自旋锁**（Slides 28–29）：

```cpp
// Slide 28: 用 CAS 合成原子 atomic_min（任意自定义纯函数 op 均可照此模板构造）
void atomic_min(int* addr, int x) {
    int old = *addr;
    int next = (x < old) ? x : old;
    while (old != next && atomicCAS(addr, old, next) != old) { // 若 old <= x 还可提前早退，省去无谓 CAS！
        old = *addr;
        next = (x < old) ? x : old;
    }
}

// Slide 28 课堂练习补全：带返回旧值的原子自增 atomic_increment(addr, x)
int atomic_increment(int* addr, int x) {
    int old = *addr;
    while (atomicCAS(addr, old, old + x) != old) {
        old = *addr;
    }
    return old; // 返回递增前的旧值（与 std::atomic::fetch_add 语义一致）
}
```

Slide 29 同样用 `atomicCAS` 对比了两种锁写法：`while (atomicCAS(l, 0, 1) == 1);`（等价于 **T&S**，空转期间疯狂发 `BusRdX`）与先加内层只读循环 `while (*l == 1);` 再调用 `atomicCAS(l, 0, 1) == 0`（等价于 **TTAS**，等待期间本地 `S` 态零流量命中）。

#### 2. Load-Linked / Store-Conditional（LL/SC）硬件监视器原理解析（Slide 30）

Slide 30 抛出了一个经典的体系结构面试与考题：**如何在缓存一致性多核处理器上实现 ARM 的 `LDREX` / `STREX`（LL/SC）？**

```text
  Core 0 (CPU Pipeline + Local Monitor)          Coherence Interconnect (Snooping / Directory)
  +-----------------------------------------+
  | Reservation Addr Reg : [0x1040 (64B行)] | <--- 1. LDREX [0x1040]: 加载值，记录行地址并置 Valid=1
  | Reservation Valid Bit: [      1       ] |
  +-----------------------------------------+
                       ^
                       │ 2. 硬件监听到以下任意事件，立即异步清零 Reservation Valid = 0：
                       │    (a) 任意远端核对该 64B 缓存行发出 BusRdX / Invalidate
                       │    (b) 本地缓存因容量/冲突替换驱逐了该行
                       │    (c) 本地发生时钟中断、系统调用或上下文切换
                       v
  +-----------------------------------------+
  | 3. STREX [0x1040], new_val              | ---> 若 Valid==1：提交写入，置 Valid=0，返回 0 (成功)
  +-----------------------------------------+      若 Valid==0：放弃写入，返回 1 (失败重试)
```

从这个微架构图可以直接读出 LL/SC 与 CAS 的两大深层工程差异：
1. **对单缓存行 ABA 天然免疫**：CAS 比较的是“值是否相等”，而 LL/SC 监视的是“在 `LDREX` 和 `STREX` 之间该缓存行是否被写过”。即使另一核心把值从 `A` 改成 `B` 又改回 `A`，那两次写入产生的 `BusRdX` 早已把 Core 0 的 `Reservation Valid` 清零，因此 `STREX` 必然失败！
2. **虚假失败（Spurious Failure）与 C++11 `weak` vs `strong`**：由于保留监视器按**整条缓存行**粒度追踪，同一缓存行上无关变量的**伪共享写入**或一次时钟中断都会导致 `STREX` 即使在值未变的情况下也失败。为此，C++11 `std::atomic<T>`（Slide 31）专门区分了：
   - `compare_exchange_weak`：允许虚假失败，在 `while` 重试循环中使用最合适（在 ARM 上直接映射为单次 `LDREX/STREX`，避免双层嵌套循环）；
   - `compare_exchange_strong`：禁止虚假失败（在 ARM 上编译器会自动包裹内嵌重试循环），适合单次判断场景。
   - 此外，`std::atomic<T>` 对任意可平凡复制类型 `T` 均保证原子性，但**只有当 `i.is_lock_free() == true` 时底层才使用无锁硬件指令**，否则标准库会在背后静默使用分片互斥锁（Mutex）模拟；其默认内存序为最严格、代价最高的 `std::memory_order_seq_cst`。

---

### 2.3 细粒度并发数据结构：有序链表、手递手锁与无死锁严格证明

从 Slide 32 起，课程以**有序单链表**（`insert` / `delete`）作为解剖样本，展示如何突破单一全局锁的串行瓶颈。

#### 1. 无保护并发下的两类致命指针破坏（Slides 33–36）

设链表初始为 `3 -> 5 -> 10 -> 11 -> 18`：

```text
[竞态 A：并发 insert(6) 与 insert(7) —— 更新静默丢失]
T1 与 T2 均定位到窗口 prev = [5], cur = [10]：
  T1: n6->next = [10];   [5]->next = n6;      // 此时 5 -> 6 -> 10
  T2: n7->next = [10];   [5]->next = n7;      // 覆盖 [5]->next！
结果: [3] -> [5] -> [7] -> [10] -> [11] -> [18]   (节点 [6] 永久孤立与内存泄漏!)

[竞态 B：并发 insert(6) 与 delete(10) —— 悬空指针与链表腰斩]
T1(insert 6) 与 T2(delete 10) 均定位到 prev = [5], cur = [10]：
  T2: [5]->next = [11];  delete [10];         // [10] 已被释放！
  T1: n6->next = [10];   [5]->next = n6;      // [5]->next 被覆盖，[11]->[18] 全部丢失！
结果: [3] -> [5] -> [6] -> [FREED 10]         (Use-After-Free 段错误 + 后半段链断裂!)
```

#### 2. 手递手锁（Hand-over-Hand / Lock Coupling）机制与优化（Slides 40–46）

用一把全局 `list->lock` 保护整个链表（Slide 37）虽然正确，却将不重叠区段的操作完全串行化。**手递手锁**为每个节点配备独立锁，遍历时像攀爬悬空梯（Slide 40）一样，始终维护一个**长度为 2 的排他锁滑动窗口 `(prev, cur)`**：**必须先握紧下一个节点 `cur->lock`，再松开身后节点 `old_prev->lock`**，从而死死锁住 `prev -> cur` 这条边，杜绝他核在窗口间隙内插针或抽薪。

```cpp
// Slide 45 核心骨架：手递手锁 insert 与 delete
void insert(List* list, int value) {
    Node* n = new Node{value, nullptr, new Lock};
    Node *prev, *cur;
    lock(list->lock);
    prev = list->head;
    lock(prev->lock);
    unlock(list->lock);              // 拿到 head 锁后立刻释放全局入口锁
    cur = prev->next;
    if (cur) lock(cur->lock);
    while (cur) {
        if (cur->value > value) break;
        Node* old_prev = prev;
        prev = cur;
        cur = cur->next;
        unlock(old_prev->lock);      // 先推进指针，再释放旧前驱锁
        if (cur) lock(cur->lock);    // 获取新 cur 锁（此时仍牢牢握着 prev->lock！）
    }
    n->next = cur;
    prev->next = n;
    unlock(prev->lock);
    if (cur) unlock(cur->lock);
}
```

<div class="formula-card" markdown="1">
<div class="box-label">定理与严谨证明（Slide 46 自检题）· 手递手锁的绝对无死锁性</div>

**定理**：在 Slide 45 给出的有序单链表手递手锁协议下，任意多线程并发调用 `insert()` 与 `delete()` **永远不可能发生死锁**。

**证明**（通过构造严格全序打破 Coffman 第 4 条件“循环等待”）：
1. **定义全局严格全序 $\prec$**：
   记全系统锁集合为 $\mathcal{L} = \{L_{\text{list}}\} \cup \{L(u) \mid u \in \text{List}\}$。规定全局锁排在最前，链表中存活节点沿 `next` 指针拓扑方向（即有序键单调递增方向）严格递增：
   $$L_{\text{list}} \prec L(\text{head}) \prec L(u_1) \prec L(u_2) \prec \dots \prec L(u_k)$$
   即对链表中任意相邻节点对 $(u, v)$（满足 $u\text{->next} = v$），恒有 $L(u) \prec L(v)$。
2. **验证加锁单调性不变式**：
   检视代码中所有在持锁状态下申请新锁的位置：
   - 入口交接：持有 $\{L_{\text{list}}\}$ 时申请 $L(\text{head})$，满足 $L_{\text{list}} \prec L(\text{head})$；
   - 窗口滑动：释放 $L(\text{old\_prev})$ 后，线程仅持有 $\{L(\text{prev})\}$，随后读取受 $L(\text{prev})$ 保护、绝不会被并发篡改的 `cur = prev->next` 并申请 $L(\text{cur})$，严格满足 $L(\text{prev}) \prec L(\text{cur})$；
   - 拓扑变动保序性：`insert` 挂入的新节点 $n$ 在发布前不可见，发布后满足 $L(\text{prev}) \prec L(n) \prec L(\text{cur})$；`delete` 摘除 `cur` 后，剩余序关系从 $L(\text{prev}) \prec L(\text{cur}) \prec L(\text{next})$ 收缩为 $L(\text{prev}) \prec L(\text{next})$，严格偏序永不被颠倒。
3. **反证排除等待环**：
   假设某时刻等待图出现包含 $m \ge 2$ 个线程的死锁环 $T_0 \to T_1 \to \dots \to T_{m-1} \to T_0$，其中线程 $T_i$ 持有锁 $l_i$ 并等待 $T_{(i+1)\bmod m}$ 所持的锁 $l_{(i+1)\bmod m}$。由单调加锁不变式必得：
   $$l_0 \prec l_1 \prec l_2 \prec \dots \prec l_{m-1} \prec l_0$$
   由严格全序的传递性与反自反性推出 $l_0 \prec l_0$，**矛盾**！因此等待环永不存在，协议严格无死锁。$\blacksquare$

</div>

#### 3. 回答 Slide 45 与 Slide 46 的两个经典课堂挑战

1. **Slide 45 挑战：如何进一步优化 `insert()`？**
   - **提前释放 `cur->lock`**：当循环因 `cur->value > value` 退出后，线程仅需修改 `prev->next` 并把 `n->next` 指向 `cur`。只要节点 `value` 字段不可变，任何想删除 `cur` 或在 `prev` 后插入的线程**都必须先获取 `prev->lock`**。因此确认插入点后即可**立即 `unlock(cur->lock)`**，无需在完成插入前阻塞在 `cur` 后方推进的线程。
   - **引入哨兵头节点（Sentinel Head, `INT_MIN`）**：如果链表头部是一个永不被删除的哑节点（Dummy Head），则所有操作都可直接从 `lock(head->lock)` 起步，彻底消灭 `list->lock` 这一全局串行入口以及“头节点特判”的复杂分支！
2. **Slide 46 挑战：粗粒度全局锁与每节点细粒度锁的折中方案是什么？**
   - 手递手锁最大的问题在于**每走一步都要写一次锁内存**（触发 `BusRdX`），且每节点多占一把锁的空间。工程上的黄金折中与任务分块粒度权衡完全一致——**分段锁 / 粗化粒度**（Lock Striping / Chunked List）：要么采用**哈希桶分段锁**（将有序链表拆分为 $B$ 个桶，每桶 1 把锁），要么使用 **Unrolled Linked List**（每个节点存 16–64 个有序元素，共享 1 把节点锁），以极小的并行度折损换取 $16\times$–$64\times$ 的加锁指令与缓存行写流量削减。

纵观并发有序链表的完整演进光谱，工程上共发展出六代同步范式：

| 同步范式 | 遍历阶段有无内存写 | 单次操作加锁次数 | `contains()` 是否无锁 | 内存回收难度 | 核心工程瓶颈 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. 全局互斥锁** | 否 | $1$ | 否 | 极低 | 全部操作严格串行 |
| **2. 手递手细粒度锁** | **是（每步写锁）** | $O(L)$ | 否 | 极低 | 头部节点 `BusRdX` 写失效风暴 |
| **3. 乐观同步**（Optimistic） | 否（无锁寻址 + 锁后重验） | $2$ | 否 | 中 | 每次操作需二次扫描验证可达性 |
| **4. 惰性同步**（Lazy） | 否（增设逻辑标记 `marked`） | $2$（仅写操作） | **是（Wait-Free）** | 中 | 写操作仍阻塞 |
| **5. 无锁链表**（Harris 2001） | 否（仅修改点 CAS） | $0$ | **是（Lock-Free）** | **高（HP / EBR）** | 指针偷位标记 + 协作物理摘除 |
| **6. 事务内存**（HTM / STM） | 硬件缓存读写集追踪 | $0$（推测执行） | 乐观并发 | 低 | L1 Cache 容量溢出引发硬件中止 |

---

### 2.4 无锁数据结构实战：SPSC 队列、Treiber 栈、ABA 与 Harris 无锁链表

#### 1. SPSC 有界与无界无锁队列（Slides 51–53）

当并发模型收敛到**单生产者-单消费者**（SPSC）时，甚至**连 CAS 都不需要**，仅靠各自独占写入的索引指针就能实现**无等待**（Wait-Free）的极致吞吐：

- **有界环形队列（Slide 51）**：`head` 仅由消费者写，`tail` 仅由生产者写。牺牲 1 个槽位区分满/空（满条件：`tail == (head - 1) % N`；空条件：`head == tail`）。
  - **两大生产级陷阱**：① 在 ARM/RISC-V 或开启 `-O2` 时，生产者写 `data[tail]` 与写 `tail` 可能发生 Store-Store 重排，必须配对使用 `memory_order_release` / `memory_order_acquire`；② `head` 与 `tail` 若紧密排布，会落在同一条 64 B 缓存行引发惨烈伪共享，必须用 `alignas(64)` 隔离（详见自测题 4）。
- **无界链表 SPSC 队列（Slides 52–53，Dr. Dobb's 经典设计）**：如何做到动态分配节点却不引入跨核 `malloc`/`free` 争用与 Use-After-Free？答案是**哨兵哑节点 + 三指针单线程回收机制**：

```text
初始态（哨兵节点）： [dummy] <--- reclaim, head, tail

push(3), push(10)：  [dummy] ---> [3] ---> [10]
                      ^                      ^
                 reclaim, head              tail

pop() 返回 3：       [dummy] ---> [3] ---> [10]    // head 指向“队首元素的前驱”！
                      ^            ^         ^     // 消费者只推进 head，绝不 delete 节点
                   reclaim       head       tail

push(5) 触发回收：   生产者发现 reclaim != head，安全 delete [dummy]，将 reclaim 推进至 head！
                     [3] ---> [10] ---> [5]
                      ^                  ^
                 reclaim, head          tail
```

这一设计的绝妙之处在于：**① `head` 永远指向队首有效元素的前一个节点（哨兵）**，使链表中至少常驻 1 个节点，彻底消除了“队列变空时生产者写 `tail->next` 与消费者置空 `head` 撞车”的边界竞态；**② 节点的 `new` 与 `delete` 全部由生产者单一线程闭环完成**，且仅回收严格落在 `[reclaim, head)` 区间内已被消费者彻底越过的旧节点，无需任何 Hazard Pointers 或锁！

#### 2. MPMC Treiber 无锁栈（Slide 54）与 ABA 问题逐周期剖析（Slide 55）

当推广到**多生产者-多消费者**（MPMC）时，必须使用 CAS 乐观重试循环。在 Treiber 无锁栈的 `pop()` 中，线程读出 `old_top = s->top` 和 `new_top = old_top->next`，再尝试 `CAS(&s->top, old_top, new_top)`。表面上看只要栈顶没变就可以弹出，但它隐藏了一个致命错误假设——**误把“栈顶虚拟地址相同”等同于“栈拓扑结构未变”**。

![Slide 55 精读：Treiber 无锁栈中的 ABA 问题完整交错时序——请务必注意 A、B、C、D 代表的是节点虚拟内存地址而非节点数值，Thread 0 被抢占期间节点 A 经历弹出、插入 D、原地复用重压后再次回到栈顶，导致 Thread 0 的 CAS 误判通过并直接丢弃节点 D](/assets/images/finegrainedsync_s55.png)

按 CPU 调度周期精确追踪这场数据静默损毁：

| 周期 | 线程 0（执行 `pop()`） | 线程 1（并发 `pop` / `push`） | 共享栈顶 `s->top` 与链表拓扑 |
| :---: | :--- | :--- | :--- |
| $t_0$ | — | — | `top = 0xA`：`[0xA] -> [0xB] -> [0xC] -> NULL` |
| $t_1$ | 读 `old_top = 0xA` | — | 同上 |
| $t_2$ | 读 `new_top = 0xA->next = 0xB` | — | 同上 |
| $t_3$ | **被 OS 抢占暂停（在 CAS 前）** | `pop()` 成功弹出 `0xA` | `top = 0xB`：`[0xB] -> [0xC] -> NULL` |
| $t_4$ | 暂停中 | 分配并 `push(0xD)` | `top = 0xD`：`[0xD] -> [0xB] -> [0xC] -> NULL` |
| $t_5$ | 暂停中 | 复用地址 `0xA`（改写 `value=42`），`push(0xA)` | `top = 0xA`：`[0xA] -> [0xD] -> [0xB] -> [0xC] -> NULL` |
| $t_6$ | 恢复执行 `CAS(&s->top, 0xA, 0xB)`：**成功！** | — | `top = 0xB`：`[0xB] -> [0xC] -> NULL`（**节点 `0xD` 永久丢失！**） |

**双宽 CAS（Double-Wide CAS）治 ABA（Slides 56–57）**：
在 `Stack` 结构体中紧邻 `top` 增设单调递增版本号 `pop_count`，每次弹出原子检验并同时更新 `(top, pop_count) → (new_top, pop_count + 1)`。

> **架构辨析（Slide 57 极易混淆考点）**：x86-64 提供的 **`cmpxchg8b`**（双 32 位 = 8 字节）与 **`cmpxchg16b`**（双 64 位 = 16 字节）是**双宽连续 CAS**（Double-Wide CAS, **DWCAS**），要求两个字段在内存中**连续存放且 16 字节对齐**；它**并不是**可以对内存中两个任意不相邻地址同时 CAS 的 **DCAS**（Double CAS）！

#### 3. 释放后使用（UAF，Slide 58）与安全内存回收架构对比（Slide 59）

即便换上 `cmpxchg16b` 彻底封堵了 ABA，C/C++ 无锁栈依然潜伏着更致命的 **Use-After-Free（UAF）崩溃**（Slide 58）：线程 0 刚读出 `old.top = s->top`，还没来得及执行 `new_stack.top = old.top->next` 解引用，线程 1 就已经弹出并 `delete old.top` 将内存还给操作系统，导致线程 0 瞬间触发段错误（SIGSEGV）！

**风险指针**（Hazard Pointers, Michael 2004，Slide 59）的核心协议极其直观：**每个线程公开维护一份“我正在读的节点黑名单”（`hazard` 槽位）；弹出节点时不立即 `delete`，而是暂存进线程私有的 `retireList`；当列表超过 `THRESHOLD` 时，扫描全系统所有线程的 `hazard` 槽位，只释放完全无人引用的节点。**

<div class="callout" markdown="1">
<strong>关键 Pitfall 警示 1：Slide 59 课堂简化代码隐藏的“读取-发布竞态窗口”</strong><br>
Slide 59 为了版面简洁写成了 `old.top = hazard = s->top;` 并直接解引用 `old.top->next`。但硬件上这是两条独立指令：若线程 0 刚读完 `s->top` 就被抢占、尚未写入 `hazard`，线程 1 恰好弹出并扫描到 `hazard == NULL` 而立即 `delete` 该节点，线程 0 恢复后依然会触发 UAF！<strong>工业级 Hazard Pointer 必须严格遵循“读指针 → 写 hazard → 全内存屏障（`seq_cst`）→ 二次验证 `s->top` 未变”四步协议</strong>（完整推导见自测题 3）。<br><br>
<strong>关键 Pitfall 警示 2：Java / Go 等 GC 语言能免疫对象池 ABA 吗？</strong><br>
垃圾回收（GC）能防止系统分配器过早回收仍被栈帧引用的对象，因此天然消除了 UAF 与默认堆分配引发的 ABA。但如果工程师为了减压 GC 而手工维护了<strong>对象池（Object Pool / FreeList）</strong>，被弹出的节点 `A` 仍会被手动回收再压回栈顶，<strong>在 GC 语言中照样精准复现 ABA 损坏</strong>！此时仍须使用 `AtomicStampedReference`（带版本号的引用）。
</div>

工业界三大无锁安全内存回收与防 ABA 方案横向对比如下：

| 对比维度 | Tagged Pointer / `cmpxchg16b` | 风险指针（Hazard Pointers） | 基于纪元的回收（EBR / Linux RCU） |
| :--- | :--- | :--- | :--- |
| **核心机制** | 指针 + 64 位单调版本号打包 16 B 原子更新（或借 48 位地址高 16 位存 Tag） | 每线程维护 $K$ 个全局可读 `HP` 槽；访问前**发布 + 全屏障 + 二次验证**；`retire` 扫描释放 | 维护全局纪元 `global_epoch` 与每线程局部纪元；所有活跃线程跨过纪元 $e$ 后批量释放 $e-2$ 滞留袋 |
| **能否根治 ABA** | **能**（64 位计数数百年不回绕） | **能**（受保护期间地址绝不重分配） | **能**（读区结束前地址绝不重分配） |
| **能否根治 UAF** | **不能！**（不阻止 CAS 前解引用被释放） | **能**（受 `HP` 保护节点绝对存活） | **能**（当前纪元内所有可达节点存活） |
| **读/遍历路径开销** | 极低（单次 16 B 读） | **较高**（每步切换节点均需写 `HP` + `StoreLoad` 屏障） | **极低**（仅进出操作各 1 次原子访存，遍历全程**零屏障、零写**） |
| **待回收内存上界** | N/A（常配合永不释放对象池） | **严格有界** $O(T \cdot K)$ | **无界风险**（任一线程在读区内永久挂起会卡住全局回收） |
| **是否保持严格 Lock-Free** | 是 | **是**（回收本身无锁有界） | 否（回收受阻塞线程牵制，读密集工业系统首选，如 Rust `crossbeam-epoch`） |

#### 4. 无锁有序链表：为何单字 CAS 删除会崩坏与 Harris (2001) 两阶段解法（Slides 60–61）

Slide 60 展示的 `insert_after()` 用单条 `CAS(&prev->next, old_next, n)` 就能无锁插入，但脚注特意强调：**这仅在链表不支持 `delete` 时成立**。一旦并发加入朴素单字 CAS 删除，就会立刻爆发 Slide 61 揭示的结构性崩溃：

```text
初始链表:  [A] -----> [B] -----> [C] -----> [D]

并发交错：
  T1 (delete B)        : 定位 A->B->C，准备 CAS(&A->next, B, C)
  T2 (insert_after B,E): 定位 B->C，构造 E->next = C，准备 CAS(&B->next, C, E)

  t1: T1 执行 CAS(&A->next, B, C)  -->  成功！(修改地址 &A->next)
  t2: T2 执行 CAS(&B->next, C, E)  -->  也成功！(修改地址 &B->next，与 &A->next 毫不相干！)

最终内存拓扑（双 CAS 均返回成功，却发生灾难性数据丢失！）：
  主链表:   [A] ------------------> [C] -----> [D]
                                    ^
  孤立分支: [B] -----> [E] ---------+   <-- B 已脱离主链，新插入的 E 永久丢失！
```

同理，若 T1 `delete(B)` 与 T2 `delete(C)` 并发，T1 改写 `A->next = C` 而 T2 改写 `B->next = D`，会导致 **`C` 虽已被“成功删除”却永远残留于主链 `A -> C -> D` 中**！

**Harris (2001) 破局之道：指针低位偷窃 + 两阶段删除 + 协作（Helping）**：
单字 CAS 无法同时冻结两个内存地址，那就把“节点已逻辑删除”的标志位**塞进 `B->next` 这个指针字本身**！现代 64 位堆分配的 `Node` 至少 8 字节对齐，其地址最低位（LSB, Bit 0）恒为 `0`，可无损复用为删除标记位 `M`：

```text
64-bit Node* next 指针编码：
+-----------------------------------------------------------+---+
|               高 63 位：真实后继节点对齐物理地址              | M |
+-----------------------------------------------------------+---+
  M = 0 (Unmarked): 节点存活，允许对其 next 字段执行 CAS 修改
  M = 1 (Marked)  : 节点已逻辑删除，其 next 字段永久冻结，任何后续 CAS 必失败！
```

1. **阶段 1 — 逻辑删除（线性化点）**：T1 执行 `CAS(&B->next, <C, 0>, <C, 1>)`。一旦成功，`B` 在语义上即被删除；此时并发 `insert_after(B, E)` 的期望值是未标记的 `<C, 0>`，与当前内存值 `<C, 1>` 不匹配而**必然失败**，被迫从头重搜。
2. **阶段 2 — 物理摘除与无锁协作（Helping）**：T1 接着执行 `CAS(&A->next, <B, 0>, <C, 0>)` 物理绕过 `B`。关键在于，若 T1 完成阶段 1 后被 OS 挂起，绝不能让其他线程干等——在 Harris 算法的遍历函数 `search()` 中，**任何线程只要途经带有 `M = 1` 标记的节点 `B`，就会主动顺手执行 `CAS(&A->next, <B, 0>, <C, 0>)` 帮它完成物理摘除**！这正是“协作”机制如何守护全局 Lock-Free 进展的教科书级范例。

---

### 2.5 真实硬件性能边界与工程选型决策（Slides 62–65）

理论推导必须接受真实多核硅片的检验。下图是 Slide 62 引用的 **Hunt (2011)** 实测基准，纵轴为各类并发算法相对于 `pthread_mutex` 全局互斥锁的**归一化运行时间**（`1.0` 为持平，**越低越快**，`> 1.0` 反而比全局互斥锁更慢）：

![Slide 62 精读：Hunt (2011) 在 Queue、Dequeue 与 Linked List 上对比无锁（lf）、细粒度锁（fg）与 pthread_mutex 的归一化运行时间——横轴为 1 至 128 线程，纵轴 < 1.0 表示快于全局互斥锁，清晰揭示高并发下细粒度手递手锁的崩塌与单热点队列上无锁算法的低并发劣势](/assets/images/finegrainedsync_s62.png)

逐图解剖这三组极具反直觉价值的实验数据：

1. **Linked List（左下）：细粒度手递手锁（`fg`）为何呈 V 型反弹至 $3.5\times$ 崩塌？**
   - **1–2 线程**：`fg` 耗时高达全局锁的 **$2.7\times$**，因为每走一个节点都要执行昂贵的加锁/解锁原子指令，额外开销毫无并发红利可摊销；
   - **4–16 线程**：链表中后段开始获得区段并行性，`fg` 短暂跌至最低点约 **$0.6\times$**；
   - **32–128 线程垂直崩塌**：`fg` 猛烈反弹至 **$1.3\times \to 1.75\times \to 3.1\times\text{–}3.5\times$**！物理根因正是 1.3 节的第一性原理——**所有线程都必须从链表头出发**，手递手锁把原本只读共享的头部遍历变成了每核一次 `BusRdX` 写操作，64–128 线程在链表前几个节点上触发惨烈缓存行乒乓，吞吐暴跌至远不如 OS 休眠调度的单把全局锁；
   - **无锁链表（`lf`）大获全胜**：1 线程略慢（$1.3\times\text{–}1.6\times$），但自 2 线程起迅速跌破 `1.0`，并在 8–128 线程下牢牢压低至 **$0.08\times\text{–}0.15\times$**（超过 **$10\times$ 加速比**），因为遍历阶段**全程纯只读（缓存行停留在 `S` 态零写流量）**，仅在精确目标处执行一次 CAS！

2. **Queue（左上）与 Dequeue（右上）：为什么无锁算法在低并发甚至全区间都可能输给 Mutex？**
   - 与链表不同，队列和双端队列**没有“分散区段并行遍历”的空间红利**，所有线程的竞争死死焊在 `head` 与 `tail` 两个热点指针上。
   - 在 **Queue** 中，1–2 线程下无锁版耗时为 Mutex 的 $1.15\times\text{–}1.65\times$；`Producer/consumer (lf)` 与 `Random (lf)` 直到 4 线程以上才降至 $0.4\times\text{–}0.75\times$，而单端全砸在 `tail` 上的 `Insertions only (lf)` 直到 **32 线程**才勉强跨过 `1.0` 盈亏线。
   - 在 **Dequeue** 中，双端复杂 CAS 协同开销更为显著：`Insertions only (lf)` 在 16 线程时慢达 **$2.35\times$**，到 64 线程才刚与 Mutex 打平；而 **`Random Operations (lf)` 从 1 线程到 128 线程全程高于 `1.0`（始终维持在 $1.0\times\text{–}1.75\times$）**，从未跑赢过简单的 `pthread_mutex`！

<div class="callout" markdown="1">
<strong>系统工程黄金准则（Slides 63–64）：无锁绝不等于无争用！</strong><br>
1. <strong>警惕“无锁万能论”</strong>：无锁设计消除的是<strong>阻塞风险</strong>，但绝不消除硬件争用——当数十个核同时 CAS 同一个栈顶或队尾时，CAS 会反复失败重试，同样在总线上制造 <code>BusRdX</code> 风暴，还叠加了内存屏障与安全内存回收的固定税。<br>
2. <strong>独占计算密集型场景（科学计算、AI 训练/推理、图形渲染）</strong>：应用通常独占机器且线程数 $\approx$ 物理核数（无超卖），设计得当的<strong>粗粒度锁、分段锁、线程局部规约（Thread-Local Reduction）或 SPSC 环形队列</strong>往往比手写复杂 MPMC 无锁结构更快、更简洁、更不易埋雷。<br>
3. <strong>高超卖多租户基础设施（数据库索引、OS 内核、高频网络运行时）</strong>：线程数远超物理核数，临界区内极易遭遇缺页中断、时间片抢占、<strong>优先级反转</strong>（Priority Inversion）与<strong>锁护航</strong>（Lock Convoying）；此时 <strong>Lazy 同步、Harris 无锁链表、Michael-Scott 队列与 RCU/EBR</strong> 才是守住 P99 尾延迟与系统高可用的硬核底座。
</div>

---

## 三、互动实验与高阶工程自测思考题

### 3.1 互动实验：用 MESI 缓存行状态机透视自旋锁的 `BusRdX` 写失效风暴

还记得吗？锁变量 `int lock`（或 `now_serving`）在硬件眼里就是一条普通的 64 B 缓存行。借助下方交互状态机，将 Core 0 / Core 1 的读写事件映射为自旋锁操作，亲手重现 T&S、TTAS 与 Ticket Lock 在片上互连上的本质差异：

<div data-widget="cs149-mesi-sim"></div>

**四步对照实验路径**：
1. **模拟 TTAS 等待期（本地零流量）**：依次点击 **`Core 0 Read (Cold)`** → **`Core 1 Read (Shared)`**。观察两核和平共处于 **`S (Shared)`** 态——这就是 TTAS 内循环 `while (*lock != 0);` 与 Ticket Lock 等待 `now_serving` 期间总线流量严格为 `0` 的物理根因。
2. **模拟锁释放或原子抢锁（写前清场）**：点击 **`Core 1 Write (Upgrade)`**。观察 Core 1 发出 `BusUpgr / BusRdX` 强制将 Core 0 副本置为 **`I (Invalid)`** 才能进入 `M` 态。每执行一次 `test_and_set` / `lock cmpxchg`，硬件都必须走一遍这一高昂代价！
3. **重现 T&S 死循环与手递手锁链表头风暴**：反复交替点击 **`Core 1 Write (Upgrade)`** 与 **`Core 0 Write (False Sharing)`**。每次点击都是一次跨核 `BusRdX` 伴随脏行 Flush 的缓存行乒乓——把两核放大到 128 核，就是 Slide 62 中手递手锁链表在 128 线程下性能反弹至 $3.5\times$ 的微架构慢动作回放！
4. **对比 Ticket Lock 交接**：假设 Core 0 持锁，解锁时仅执行 1 次写（`Core 0 Write` 失效 Core 1），随后 Core 1 仅执行 1 次只读（`Core 1 Read`）发现票号吻合直接进临界区，不再触发第二次写抢占，从而将释放流量由 $O(P^2)$ 压降至 $O(P)$。

<div class="takeaway" markdown="1">
<strong>实验核心结论</strong>：自旋锁、细粒度锁与无锁链表之间的全部性能鸿沟，归根结底都可以翻译成一句话——<strong>尽量让高频等待与高频遍历停留在 <code>S</code> 态本地只读命中，把触发 <code>BusRdX</code> 的写所有权迁移严格压缩到真正提交状态变更的那一刻</strong>。
</div>

---

### 3.2 高阶工程自测思考题

先遮住解析独立推演以下四道硬核设计、证明与除错题，再逐一展开核对。

<details class="problem-details">
<summary>自测题 1：64 核场景下 T&S / TTAS / Ticket Lock 流量定量对比与 Ticket Lock 隐蔽伪共享诊断</summary>
<div class="details-body" markdown="1">

**题目**：
1. 在一台 64 核总线监听多处理器上（$P = 64$），P0 当前持有锁，其余 63 个核心正在自旋等待。请分别描述在 **T&S**、**TTAS** 与 **Ticket Lock** 下：① 持锁期间 P0 本地缓存是否持有锁变量的有效副本？② P0 解锁并完成下一次锁交接时，总线上至少经历多少次 `BusRdX` 写失效事务？
2. 审视 Slide 26 原始的 `struct lock { int next_ticket; int now_serving; };` 内存布局。当临界区很短、新线程持续高频调用 `Lock()` 入队排队时，这一结构体会触发什么隐蔽的缓存一致性性能退化？如何仅用一行 C++11 对齐修饰修复？

**完整推导与解答**：
1. **三类锁 64 核微观行为对比**：
   - **T&S**：① P0 持锁期间，其余 63 核循环发 `BusRdX`，P0 的锁缓存行几乎瞬间被置为 `I`（**不持有有效副本**），连 `unlock` 都要重新发 `BusRdX` 排队抢总线；② 释放交接期间持续发生大量 `BusRdX`，受临界区时长与总线频率饱和制约。
   - **TTAS**：① P0 持锁期间，其余 63 核发一次 `BusRd` 迫使 P0 由 `M` 降级为 `S`（P0 持有 `S` 态有效只读副本），随后等待期总线完全安静；② P0 解锁发 1 次 `BusRdX` 升级为 `M` 并作废 63 核，随后 63 核全部读到 `0` 并集体发起 `test_and_set`，产生高达 **$1 + 63 = 64$ 次 `BusRdX`** 串行抢占，连同失败者反复重读再被作废，累计总线流量达 $O(P^2)$。
   - **Ticket Lock**：① P0 持锁期间，`now_serving` 在所有核中保持 `S` 态（若无新线程入队干扰）；② P0 递增 `now_serving` 仅发出 **1 次 `BusRdX`**，随后 63 个核各发 1 次 `BusRd` 读取新票号，胜者**零原子写**直接进入临界区——全程仅 **1 次 `BusRdX`**，总流量严格为 $\Theta(P)$。

2. **Ticket Lock 的隐蔽伪共享与修复**：
   - **根因**：`next_ticket`（偏移 0 B）与 `now_serving`（偏移 4 B）紧挨着落在**同一条 64 B 缓存行**内！每当有新线程到达并执行 `atomic_increment(&l->next_ticket)` 时，它发出的 `BusRdX` 会**连带作废全部 63 个等待核正在安静自旋的 `now_serving` 缓存行**，逼迫 63 个核集体白发一轮 `BusRd`，把等待期的零流量优势彻底击穿！
   - **修复方案**：用 `alignas(64)` 将两个字段强制隔离到独立缓存行：
     ```cpp
     struct TicketLockAligned {
         alignas(64) std::atomic<int> next_ticket{0};
         alignas(64) std::atomic<int> now_serving{0};
     };
     ```

</div>
</details>

<details class="problem-details">
<summary>自测题 2：双向链表手递手锁死锁反例与二叉搜索树（Slide 47）细粒度删除锁序分析</summary>
<div class="details-body" markdown="1">

**题目**：
1. 若把有序单链表升级为**双向链表**，允许线程 A 沿 `next` 从左向右手递手遍历，线程 B 沿 `prev` 从右向左手递手遍历。请构造一个仅需 2 个节点就能必然触发死锁的交错序列，并给出两种标准修复策略。
2. 针对 Slide 47 课后练习——**细粒度锁二叉搜索树**（BST）的 `insert` 与 `delete`：为什么删除“同时拥有左右子树的节点 `target`”时，顺着右子树寻找中序后继 `succ` 并替换节点值，依然可以保持严格无死锁？什么情况下这种自顶向下的手递手锁会在平衡树（如 AVL / 红黑树）中失效？

**完整推导与解答**：
1. **双向手递手死锁反例（2 节点即触发）**：
   设相邻节点 `N1 <-> N2`：
   - $t_1$：线程 A 从左向右拿到 `lock(N1)`；
   - $t_2$：线程 B 从右向左拿到 `lock(N2)`；
   - $t_3$：线程 A 尝试沿 `N1->next` 获取 `lock(N2)` $\to$ 阻塞等待 B；
   - $t_4$：线程 B 尝试沿 `N2->prev` 获取 `lock(N1)` $\to$ 阻塞等待 A。
   **根因**：线程 A 按 $L(N_1) \prec L(N_2)$ 加锁，线程 B 按 $L(N_2) \prec L(N_1)$ 逆序加锁，破坏了全局严格全序，形成等待环 $A \to B \to A$。
   **修复策略**：① 强制所有方向均按统一全序加锁（如始终先锁 `key` 较小者或内存地址较小者）；② 反方向采用 `trylock` 失败后立即释放已持锁并配合随机退避重试（需随机退避以防活锁）。

2. **BST 细粒度 `delete()` 的锁序证明与平衡树边界**：
   - 在非平衡 BST 中，树结构是天然的**无环有向图**（DAG），可定义严格偏序：**祖先节点锁 $\prec$ 后代节点锁**（$L(\text{root}) \prec L(\text{parent}) \prec L(\text{child})$）。
   - 删除同时拥有左右子树的节点 `target` 时：线程先自顶向下手递手定位并**保持持有 `lock(target)`**（此时已释放 `target` 的父节点锁，且只要不释放 `lock(target)`，任何其他线程都无法修改或删除 `target` 及其子树入口）；接着从 `target->right` 起步，继续**严格自顶向下**手递手向左追踪到中序后继 `(succ_prev, succ)`。全程锁序严格满足：
     $$L(\text{target}) \prec L(\text{target->right}) \prec \dots \prec L(\text{succ\_prev}) \prec L(\text{succ})$$
     没有任何线程会“由子节点反向申请祖先节点锁”，因此依然**严格无死锁**！用 `succ->value` 覆写 `target->value` 并摘除 `succ` 后释放全部锁即可。
   - **平衡树失效边界**：在 AVL 树或红黑树中，插入/删除后的**树旋转**（Rotation）会反转父子拓扑关系（原子节点升为新父节点），并且重平衡往往需要**自底向上回溯**修改祖先指针，直接打破“祖先 $\prec$ 后代”的静态偏序。工业界 B+ 树与并发平衡树通常改用 **B-Link 树高键右链协议**、**乐观版本锁**（Optimistic Lock Coupling）或自顶向下预分裂/预合并来规避逆向加锁。

</div>
</details>

<details class="problem-details">
<summary>自测题 3：构造 Slide 59 简化版 Hazard Pointer 的精确 UAF 崩溃反例并写出工业级修复代码</summary>
<div class="details-body" markdown="1">

**题目**：
仔细审查 Slide 59 给出的课堂演示版 Hazard Pointer `pop()` 核心片段：
```cpp
Stack old;
old.pop_count = s->pop_count;
old.top = hazard = s->top;       // Line A
if (old.top == NULL) return NULL;
Stack new_stack;
new_stack.top = old.top->next;   // Line B
```
即使运行在严格顺序一致性（SC）硬件上，仅靠 `Line A` 而**不做二次验证**，是否能杜绝 `Line B` 发生 Use-After-Free 段错误？请构造精确的双线程交错反例，并写出在弱内存序（ARM / x86）下也严格正确的工业级修复代码与 Happens-Before 证明。

**完整推导与解答**：
**结论：不能！`Line A` 存在经典的“读取-发布竞态窗口”（Read-Publish Race Window）。**

1. **精确 Use-After-Free 反例**：
   将 `old.top = hazard = s->top;` 拆解为两条底层不可分割的机器步骤：
   - `(A1)`：`tmp = s->top;`（加载共享栈顶到私有寄存器）
   - `(A2)`：`hazard = tmp;`（把节点地址发布到全局风险指针槽位）

   假设初始栈顶为 `X`，且线程 1 的 `retireListSize` 恰好已达 `THRESHOLD`：
   - $t_1$：**线程 0** 执行 `(A1)` 读入 `tmp = X`，随后在 `(A2)` 前被操作系统抢占（此时线程 0 的全局 `hazard` 仍是 `NULL`！）；
   - $t_2$：**线程 1** 执行完整 `pop()`，CAS 将 `s->top` 改为 `Y`，并调用 `retire(X)`；
   - $t_3$：**线程 1** 扫描全系统 `hazard` 指针，看到线程 0 的槽位是 `NULL`，误判全系统无人引用 `X`，于是**立即 `delete X`**（归还物理页）；
   - $t_4$：**线程 0** 恢复执行 `(A2)`，迟到地将已释放地址写入 `hazard = X`，随即执行 `Line B` 解引用 `X->next`——**触发致命 Use-After-Free 段错误！**

2. **工业级修复协议（发布 + `seq_cst` 全内存屏障 + 二次验证）**：
   ```cpp
   Node* top_ptr = nullptr;
   do {
       top_ptr = s->top.load(std::memory_order_acquire);
       if (top_ptr == nullptr) {
           hazard.store(nullptr, std::memory_order_relaxed);
           return EMPTY;
       }
       // 1. 发布风险指针（seq_cst 禁止下方重读 s->top 越界提前，消除 StoreLoad 重排）
       hazard.store(top_ptr, std::memory_order_seq_cst);
       // 2. 二次验证：确认在 hazard 全局生效之后，top_ptr 依然稳居栈顶！
   } while (s->top.load(std::memory_order_seq_cst) != top_ptr);
   // 此刻起安全解引用 top_ptr->next；最终返回前须清空 hazard.store(nullptr, release)
   ```
   **正确性证明**：
   - 在 `retire()` 扫描全线程 `hazard` 槽位之前同样执行一次 `std::atomic_thread_fence(std::memory_order_seq_cst)`。由于两个线程都参与 `seq_cst` 全序：
     - **情形 1**：线程 0 的 `hazard.store(X)` 在全序上先于线程 1 的 `retire` 扫描 $\implies$ 线程 1 必然观测到 `hazard == X` 并跳过释放，`X` 绝对存活；
     - **情形 2**：线程 1 的 `pop` CAS（先于 `retire` 扫描）在全序上先于线程 0 的二次验证 `s->top.load()` $\implies$ 线程 0 二次验证必读到新栈顶 `Y != X`，循环重试，绝不会解引用已失效的 `X`。

</div>
</details>

<details class="problem-details">
<summary>自测题 4：SPSC 有界队列弱序失效与伪共享修复（Slide 51），以及无界队列哨兵不变量（Slide 52）</summary>
<div class="details-body" markdown="1">

**题目**：
1. 针对 Slide 51 的有界 SPSC 环形队列（生产者先写 `data[tail] = value` 再更新 `tail`；消费者先读 `head != tail` 再读 `data[head]` 并更新 `head`）：
   - 构造在 ARM / RISC-V 弱内存序下导致消费者读到**未初始化脏数据**、或生产者覆盖**未读完数据**的精确乱序轨迹；
   - 给出保障正确的**最小** C++11 内存序配对（不浪费 `seq_cst`），并消除结构体中的伪共享。
2. 针对 Slide 52 的无界链表 SPSC 队列（三指针 `reclaim` / `head` / `tail`）：为什么 `init()` 必须预先分配一个初始哨兵节点，且不能让消费者直接 `delete` 自己弹出的节点？

**完整推导与解答**：
1. **有界 SPSC 队列弱序失效、最小内存序与缓存行隔离**：
   - **脏读重排（Store-Store）**：生产者对 `data[tail]`（`W1`）与 `tail`（`W2`）的写入面向两个独立地址，无数据依赖。弱序 CPU 或编译器可能将 `W2` 提前刷出；消费者先看到新 `tail`（`R1`）随即读 `data[head]`（`R2`），此时 `W1` 尚未可见，读到垃圾脏值！
   - **过早覆盖（Load-Store）**：同理，若消费者将更新 `head`（`W3`）重排到读 `data[head]`（`R2`）之前，生产者会误判该槽已空并提前覆写尚未读出的元素。
   - **最小正确内存序（Acquire-Release 配对）**：
     - 生产者发布新 `tail` 用 `memory_order_release`，消费者读 `tail` 用 `memory_order_acquire`，建立 $\text{W1} \xrightarrow{\text{sb}} \text{W2} \xrightarrow{\text{sw}} \text{R1} \xrightarrow{\text{sb}} \text{R2}$ 的 Happens-Before 链；
     - 消费者发布新 `head` 用 `memory_order_release`，生产者读 `head` 用 `memory_order_acquire`，确保 `R2` 严格早于下一轮覆写；
     - 每个线程读取**自己独占写入**的索引（生产者读 `tail`、消费者读 `head`）仅需 `memory_order_relaxed`，零屏障开销。
   - **伪共享消除布局**：原始结构中 `head` 与 `tail` 仅隔 4 字节，共处同一条 64 B 缓存行导致双方每次更新都互相作废。工业级布局应隔离缓存行：
     ```cpp
     struct alignas(64) SPSCQueue {
         alignas(64) std::atomic<size_t> head{0}; // 消费者独占写
         alignas(64) std::atomic<size_t> tail{0}; // 生产者独占写
         alignas(64) int data[N];                 // 数据区与控制索引隔离
     };
     ```

2. **无界 SPSC 队列的哨兵不变量与单端回收精髓（Slide 52）**：
   - **为何必须有哨兵节点**：如果允许空队列时 `head == tail == NULL`，那么当队列从 0 变 1（`push`）或从 1 变 0（`pop`）时，生产者和消费者就必须**同时修改两个共享指针 `head` 与 `tail`**，立即破坏“生产者只写 `tail`、消费者只写 `head`”的单写者分离前提，退化为必须加锁或 CAS！常驻一个哨兵节点让 `head` 始终滞后一个身位（指向队首有效元素的前驱），保证链表永远至少含 1 个节点，两指针的写权限永远彻底解耦。
   - **为何由生产者统一 `reclaim` 而不让消费者 `delete`**：
     1. 若消费者弹出节点后直接 `delete`，它需要维护 `prev` 或在释放前确保生产者不再触碰 `tail`（当队列仅剩最后 1 个节点时 `head == tail`，释放它会导致生产者下一次 `q->tail->next = n` 立刻 UAF）；
     2. 延迟由生产者在 `push()` 时清理 `[reclaim, head)` 区间，既保证了任何被释放节点都严格位于 `head` 之前（消费者早已读完并永远不会回头访问，生产者也绝不会再经由 `tail` 触达），又实现了“谁分配、谁释放”的**单线程分配器亲和性**，彻底消除跨核堆分配锁争用。

</div>
</details>

---

<div class="next-section" markdown="1">

手写细粒度锁容易引入死锁与写失效风暴，手写无锁结构又必须与 ABA、Use-After-Free 和双阶段标记搏斗——能不能鱼与熊掌兼得，让程序员只声明 `atomic { ... }`，把冲突检测与回滚全部交给系统？继续前往 [Lecture 17：事务内存（Transactional Memory）I →](../lec17-transactions/)，或通过 [书面作业 4（WA4）](../written4/) 实战演练 MSI、LL/SC 与细粒度并发证明。

</div>
