本讲完整对应 Stanford CS149（2025 年秋季学期，Fall 2025）**Lecture 16：锁的实现、细粒度同步与无锁编程导论**（Implementing Locks, Fine-Grained Synchronization, and a Short Intro to Lock-Free Programming）的全部 66 页幻灯片内容。课程首先澄清并发编程中的三类基础异常状态（死锁、活锁与饥饿），接着回顾 MSI 缓存一致性协议并剖析 Test-and-Set、Test-and-Test-and-Set 与 Ticket Lock 在片上互连网络上的缓存一致性流量与扩展性，介绍硬件原子原语（x86 `cmpxchg`、CUDA 原子操作、LL/SC 与 C++11 `std::atomic<T>`）；随后以有序单向链表为核心案例，系统对比单全局锁与手递手细粒度锁的设计、正确性与开销权衡；最后进入无锁数据结构导论，依次剖析阻塞与无锁的进展定义、单读者单写者有界/无界无锁队列、无锁栈与 ABA 问题、双宽 CAS、已释放内存访问隐患与风险指针（Hazard Pointer）、无锁链表插入与删除难点，并结合实测性能数据探讨无锁与锁机制的工程取舍，预告下一讲的事务内存。

---

## 一、课程导言与并发基础术语（Slides 1–14）

### Slide 01 · 课程标题：锁的实现、细粒度同步与无锁编程导论

![Slide 01：Lecture 16 课程封面——锁的实现、细粒度同步与无锁编程导论](/assets/slides/lec16/slide-01.jpg)

- **课程名称**：Parallel Computing（并行计算）
- **开课信息**：Stanford CS149, Fall 2025
- **第 16 讲主题（Lecture 16）**：
  - 锁的实现（Implementing Locks）
  - 细粒度同步（Fine-Grained Synchronization）
  - 无锁编程简明导论（and (a short intro to) Lock-Free Programming）

---

### Slide 02 · 今日议程

![Slide 02：今日议程——锁的实现、细粒度锁实例与无锁数据结构设计](/assets/slides/lec16/slide-02.jpg)

**今日内容（Today）**：

- **锁的实现**（Lock implementations）
- **锁的使用**（Using locks）
  - 细粒度锁示例（Fine-grained locking examples）
  - 无锁数据结构设计（Lock-free data structure designs）

> 页面下方并排放置了三个“大脑爆炸 / 震撼”表情图标，形象预告本讲并发同步与无锁数据结构设计背后令人拍案叫绝的细节与微妙陷阱。

---

### Slide 03 · 预备知识：基本并发术语

![Slide 03：预备知识——死锁、活锁与饥饿的术语区分](/assets/slides/lec16/slide-03.jpg)

**预备知识：若干核心术语**（Preliminaries: some terminology）：

- **死锁**（Deadlock）
- **活锁**（Livelock）
- **饥饿**（Starvation）

> **核心辨析**：死锁与活锁关乎**程序正确性**（program correctness）；而饥饿本质上是一个**公平性**（fairness）问题。

---

### Slide 04 · 死锁的定义与十字路口模型

![Slide 04：死锁示意图——十字路口四辆车循环互锁及死锁的正式定义](/assets/slides/lec16/slide-04.jpg)

**死锁（Deadlock）**：

- **定义**：死锁是指系统中存在尚未完成的操作，但**没有任何操作能够取得进展**（make progress）的状态。
- **成因**：当每个操作都已经获取了另一个操作所需要的**共享资源**（shared resource）时，就可能发生死锁。
- **后果**：在死锁状态下，除非某个线程（或在左侧图示中，某辆汽车）主动放弃其占有的资源（“倒车让路” / backs up），否则没有任何线程能够继续取得进展。

**图示解析**：左侧十字路口中，南北向两辆绿车与东西向两辆黄车各自驶入交叉口并恰好顶住相邻方向车辆的前进路线，四辆车首尾相互阻挡，若无车辆倒车退出，整个路口将永久停滞。

---

### Slide 05 · 现实中的交通死锁

![Slide 05：现实生活中的交通死锁——旧金山路口红白公交车与银色轿车堵死交叉口](/assets/slides/lec16/slide-05.jpg)

**交通死锁（Traffic deadlock）**：

- **给有车同学的非技术小贴士**：死锁在旧金山（SF）的交通中简直时时刻刻都在发生（Deadlock happens all the `%$***` time in SF）。
- **趣味插曲**：不过，当一名公交车司机决定向另一位引发死锁的司机“友好提醒”时，死锁也会变得颇具喜感……比如冲对方喊出一句：“傻瓜，快去修 CS149 吧！（go take cs149 you fool!）”

**图示解析**：右侧实拍照片展示了一辆红色公交车与一辆银色轿车在城市交叉口互相卡死路权的真实场景。

---

### Slide 06 · 死锁的更多直观图示

![Slide 06：自然界与漫画中的死锁示例——扼住鹭鸶咽喉的青蛙与互相咬住的青蛙和蛇](/assets/slides/lec16/slide-06.jpg)

**死锁的更多图解**（More illustrations of deadlock）：

- **左图**：经典的“永不放弃”漫画——水鸟正张嘴吞咽一只青蛙，而青蛙用双手死死卡住水鸟的咽喉，令其无法咽下；水鸟不敢松口，青蛙更不敢松手，双方陷入僵持。
- **右图**（摄影：David Maitland, National Geographic）：热带雨林中的实拍瞬间——一只绿蛙张口咬住一条蛇的头部并用前肢按住蛇身，而蛇的口部同时咬住青蛙的肢体，双方互为死结。

**课堂思考**：**为什么这些例子都属于死锁？**（每一方都排他性地占有了对方完成目标所必需的资源，在对方放手前均拒绝放弃自己已持有的控制权，导致两方均无法推进。）

---

### Slide 07 · 计算机系统中的死锁实例

![Slide 07：计算机系统中的死锁实例——双向满容量工作队列与阻塞式环形消息收发](/assets/slides/lec16/slide-07.jpg)

**计算机系统中的死锁（Deadlock in computer systems）**：

#### 示例 1：有限容量双向工作队列（Example 1）

- 图中展示线程 `A` 与线程 `B` 各自维护一条工作队列，且两条队列当前均已满（`Work queue (full)`）：
  - **线程 A** 为 **线程 B** 的工作队列生产任务（箭头自 A 指向 B 的队列）；
  - **线程 B** 为 **线程 A** 的工作队列生产任务（箭头自 B 指向 A 的队列）。
- 队列容量是有限的（finite），当输出队列没有可用空间时，工作线程必须阻塞等待。
- 一旦两条队列同时被填满，A 等待 B 消费 B 的队列以腾出空间，B 等待 A 消费 A 的队列以腾出空间，双方均无法转去消费任务，系统彻底死锁。

#### 示例 2：阻塞式环形消息收发（Example 2）

```cpp
const int numEl = 1024;
float msgBuf1[numEl];
float msgBuf2[numEl];

int threadId = getThreadId();

// ... do work ...

MsgSend(msgBuf1, numEl * sizeof(int), threadId + 1, ...);
MsgRecv(msgBuf2, numEl * sizeof(int), threadId - 1, ...);
```

- 每个线程先向编号高一位的线程（`threadId + 1`）发送一条消息（**阻塞发送** / blocking send）；
- 随后再从编号低一位的线程（`threadId - 1`）接收消息。
- 若所有线程同时执行到 `MsgSend` 并阻塞等待对应接收方调用 `MsgRecv`，则没有任何线程能够跨过发送语句进入 `MsgRecv`，全员在环形依赖中永久挂起。

---

### Slide 08 · 死锁的四个必要条件

![Slide 08：死锁的四个必要条件——互斥、占有并等待、不可抢占与循环等待](/assets/slides/lec16/slide-08.jpg)

**死锁发生的必要条件**（Required conditions for deadlock，即经典 Coffman 条件）：

1. **互斥**（Mutual exclusion）：同一时刻只能有一个处理器持有某一给定资源。
2. **占有并等待**（Hold and wait）：处理器在**等待**（waiting）完成操作所需的其他资源时，必须继续**持有**（hold）其已获取的资源。
3. **不可抢占**（No preemption）：处理器在完成其预期执行的操作之前，不会放弃已持有的资源。
4. **循环等待**（Circular wait）：处于等待状态的处理器之间存在相互依赖关系（即资源依赖图中存在环路 / cycle）。

**图示解析**：页面下方并列展示了“双向满工作队列（A 与 B）”以及“十字路口双向排满绿车与黄车的交通阻塞”，直观呈现资源依赖环路的结构同构性。只要打破上述四个条件中的任意一个，即可消除死锁可能。

---

### Slide 09 · 活锁动画（一）：路口陷入僵局

![Slide 09：活锁动画第 1 帧——十字路口四辆车迎面卡在路口中央](/assets/slides/lec16/slide-09.jpg)

**活锁（Livelock）动画第 1 帧**：

- 初始状态与死锁场景相同：十字路口中心，南北向两辆绿车与东西向两辆黄车彼此堵死前进路线，谁也无法直接穿过路口。

---

### Slide 10 · 活锁动画（二）：四车同步倒车让路

![Slide 10：活锁动画第 2 帧——四辆车同时向后倒车退出路口中央](/assets/slides/lec16/slide-10.jpg)

**活锁（Livelock）动画第 2 帧**：

- 为了解除僵局，四辆车同时采取“礼让”策略——同步向后倒车退出交叉口中心，清空了路口中央的共享区域。

---

### Slide 11 · 活锁动画（三）：四车同步前进再次卡死

![Slide 11：活锁动画第 3 帧——四辆车再次同时向前驶入路口并重新堵死](/assets/slides/lec16/slide-11.jpg)

**活锁（Livelock）动画第 3 帧**：

- 看到路口中央已空出，四辆车又在同一时刻重新向前驶入路口，结果再次在中央完全顶死，回到与第 1 帧完全相同的困境。如此“同时后退—同时前进”的对称循环将不断重复下去。

---

### Slide 12 · 活锁的定义与系统实例

![Slide 12：活锁的正式定义与计算机系统实例——不断中止并重试导致零有效进展](/assets/slides/lec16/slide-12.jpg)

**活锁（Livelock）**：

- **定义**：活锁是指系统正在执行大量操作，但**没有任何线程取得实质性进展**（meaningful progress）的状态。
- **生活思考**：你能想到一个贴切的日常生活活锁例子吗？（例如：两个人在狭窄走廊迎面相遇，同时向左侧让步、又同时向右侧让步，反复同步避让却谁也过不去。）
- **计算机系统实例**：各个操作不断检测冲突、**持续中止并重试**（Operations continually abort and retry），CPU 始终满载忙碌，但有效吞吐为零。

---

### Slide 13 · 饥饿的定义与路口让行模型

![Slide 13：饥饿示意图——主干道绿车源源不断通行导致支路黄车持续等待](/assets/slides/lec16/slide-13.jpg)

**饥饿（Starvation）**：

- **定义**：系统整体上正在取得进展，但**部分进程或线程始终无法取得进展**的状态。
  - 在图示中，绿色车辆不断顺利通过路口，而黄色车辆一直停在原地动弹不得。
- **持续性特征**：饥饿通常**不是永久状态**（as soon as green cars pass, yellow cars can go——只要绿车车流过去，黄车就能通行）。
- **图示规则假设**：假设左右向行驶的车辆（黄色汽车）必须无条件礼让上下向行驶的车辆（绿色汽车）；当南北向绿车源源不断抵达时，东西向黄车便会遭遇饥饿。

---

### Slide 14 · 过渡页：正式开始

![Slide 14：过渡页——好了，让我们正式开始本讲核心内容](/assets/slides/lec16/slide-14.jpg)

**好了，让我们正式开始……**（Ok, let's get started…）

下面进入本讲第一大核心模块：从硬件缓存一致性协议出发，剖析多核处理器上各类互斥锁的底层实现与互连流量代价。

---

## 二、缓存一致性回顾与硬件锁实现（Slides 15–31）

### Slide 15 · 回顾：MSI 缓存一致性状态转移图

![Slide 15：MSI 缓存一致性协议状态转移图——M、S、I 三态及本地与远端总线事务](/assets/slides/lec16/slide-15.jpg)

**回顾：MSI 状态转移图**（Review: MSI state transition diagram \*）：

- **记号说明**：
  - `A / B`：若缓存控制器观测到事件 `A`，则执行动作 `B`（`--` 表示无需额外总线动作）。
  - **黑色实线箭头**：本地处理器发起的事务（Local processor initiated transaction）。
  - **蓝色虚线箭头**：远端处理器发起的一致性总线事务（Remote processor (coherence) initiated transaction）。
  - `flush`：将脏缓存行写回主存（flush dirty line to memory）。
- **三种缓存行状态与转移规则**：
  - **I（Invalid，无效态）**：
    - 本地读 `PrRd / BusRd` → 转移至 **S**；
    - 本地写 `PrWr / BusRdX` → 转移至 **M**。
  - **S（Shared，共享态）**：
    - 本地读 `PrRd / --` 或远端读 `BusRd / --` → 保持在 **S**；
    - 本地写 `PrWr / BusRdX` → 转移至 **M**；
    - 远端独占读 `BusRdX / --` → 转移至 **I**。
  - **M（Modified，已修改态）**：
    - 本地读 `PrRd / --` 或本地写 `PrWr / --` → 保持在 **M**；
    - 远端读 `BusRd / flush` → 写回数据并降级至 **S**；
    - 远端独占读 `BusRdX / flush` → 写回数据并失效至 **I**。

> **注（\*）**：请牢记，多核系统中的所有缓存都在**各自独立地执行这一状态机逻辑**，从而共同维持全局缓存一致性。

---

### Slide 16 · 理解检验：双核缓存一致性操作追踪实例

![Slide 16：MSI 缓存一致性理解检验——P0 与 P1 对不同缓存行地址 X 和 Y 的 12 步读写追踪表](/assets/slides/lec16/slide-16.jpg)

**示例：检验你的理解**（Example: testing your understanding）

考虑处理器 `P0` 与 `P1` 对内存地址 `X` 和 `Y` 执行如下加载（`LD`）与存储（`ST`）指令序列。假设 `X` 和 `Y` 位于**不同的缓存行**（different cache lines），且程序开始执行时两者的初始值均为 `0`（两核缓存初始均为空 / **I** 态）。下表逐行列出 Cache 0 与 Cache 1 的精确响应（幻灯片中以红字突出所有产生总线流量或脏行写回的开销事件）：

| 指令序列 | Cache 0 的动作（What cache 0 does） | Cache 1 的动作（What cache 1 does） |
| :--- | :--- | :--- |
| `P0: LD X` | 发出 `BusRd`，以 **S** 状态加载缓存行 `X` | 侦听到 `BusRd`，无操作（该行处于 **I** 状态） |
| `P0: LD X` | 缓存命中（cache hit） | 无操作（do nothing） |
| `P0: ST X ← 1` | 发出 `BusRdX`，以 **M** 状态加载缓存行 `X` | 侦听到 `BusRdX`，无操作（该行处于 **I** 状态） |
| `P0: ST X ← 2` | 缓存命中（cache hit） | 无操作（do nothing） |
| `P1: ST X ← 3` | 侦听到 `BusRdX`，**写回（flush）缓存行 X**，将其置为 **I** 状态 | 发出 `BusRdX`，以 **M** 状态加载缓存行 `X` |
| `P1: LD X` | 无操作（Do nothing） | 缓存命中（cache hit） |
| `P0: LD X` | 发出 `BusRd`，以 **S** 状态加载缓存行 `X` | 侦听到 `BusRd`，**写回（flush）缓存行 X**，转为 **S** 状态 |
| `P0: ST X ← 4` | 发出 `BusRdX`，以 **M** 状态加载缓存行 `X` | 侦听到 `BusRdX`，转为 **I** 状态 |
| `P1: LD X` | 侦听到 `BusRd`，**写回（flush）缓存行 X**，转为 **S** 状态 | 发出 `BusRd`，以 **S** 状态加载缓存行 `X` |
| `P0: LD Y` | 发出 `BusRd`，以 **S** 状态加载缓存行 `Y` | 侦听到 `BusRd`，无操作（缓存行 `Y` 处于 **I** 状态） |
| `P0: ST Y ← 1` | 发出 `BusRdX`，以 **M** 状态加载缓存行 `Y` | 侦听到 `BusRdX`，无操作（缓存行 `Y` 处于 **I** 状态） |
| `P1: ST Y ← 2` | 侦听到 `BusRdX`，**写回（flush）缓存行 Y**，将其置为 **I** 状态 | 发出 `BusRdX`，以 **M** 状态加载缓存行 `Y` |

---

### Slide 17 · 基于 Test-and-Set 的互斥锁

![Slide 17：基于原子 Test-and-Set 指令的汇编级自旋锁与解锁实现](/assets/slides/lec16/slide-17.jpg)

**基于 Test-and-Set 的锁**（Test-and-set based lock）：

**原子 Test-and-Set 指令语义**：

```asm
ts R0, mem[addr]    // 将 mem[addr] 加载到寄存器 R0 中
                    // 若 mem[addr] 为 0，则将其置为 1（整个读-改-写过程原子完成）
```

**加锁与解锁汇编实现**：

```asm
lock:
    ts  R0, mem[addr]   // 原子加载内存字到 R0 并尝试置 1
    bnz R0, lock        // 若原值为 0（R0 == 0），成功获取锁；否则非零继续自旋重试

unlock:
    st  mem[addr], #0   // 向锁地址写入 0，释放锁
```

---

### Slide 18 · x86 原子比较并交换指令 `cmpxchg`

![Slide 18：x86 架构下的 lock cmpxchg 指令格式、操作数标注与等价语义伪代码](/assets/slides/lec16/slide-18.jpg)

**x86 `cmpxchg` 指令**：

- **比较并交换**（Compare and exchange）：当与 `lock` 前缀配合使用时，该指令保证原子性（atomic when used with `lock` prefix）。

```asm
lock cmpxchg dst, src
```

**各部分标注说明**：
- `lock`：**lock 前缀**（lock prefix），指明该操作为原子操作。
- `dst`：目标操作数，**通常是一个内存地址**（often a memory address）。
- `EAX`：隐含参与比较的 **x86 寄存器**（x86 register）。
- `ZF`：**标志寄存器**（flag register），用于保存比较检查的结果。

**等价原子语义伪代码**：

```c
if (dst == EAX) {
    ZF = 1;
    dst = src;
} else {
    ZF = 0;
    EAX = dst;
}
```

---

### Slide 19 · Test-and-Set 锁的缓存一致性流量分析

![Slide 19：Test-and-Set 锁在三核处理器上的缓存一致性流量时序图——每次失败的自旋测试都触发 BusRdX 与全局失效](/assets/slides/lec16/slide-19.jpg)

**Test-and-Set 锁：审视缓存一致性流量**（Test-and-set lock: consider coherence traffic）

图示展示了 3 个处理器（Processor 1、Processor 2、Processor 3）竞争同一把 Test-and-Set 自旋锁的时间演化过程（橙色区域表示该线程当前持有锁）：

1. **P1 加锁成功**：P1 执行 `T&S`，发出 `BusRdX` 获取独占权，并在本地缓存中将锁行更新为 `1`（进入橙色持锁区）；P2 与 P3 均失效（`Invalidate line`）各自缓存中的该行。
2. **P2 自旋失败（引发第一次失效风暴）**：在 P1 持有锁期间（`[P1 is holding lock...]`），P2 执行 `T&S`。由于 `T&S` 本质是一次带写意图的原子指令，P2 发出 `BusRdX`，尝试更新但发现锁值为 `1` 因而 `t&s` 失败——**但这次 `BusRdX` 已经把正在持锁的 P1 缓存中的锁行置为无效（`Invalidate line`）**！
3. **P3 与 P2 交替自旋**：紧接着 P3 执行 `T&S` 发出 `BusRdX`（失败），使 P2 的缓存行失效；随后 P2 再次执行 `T&S` 发出 `BusRdX`（失败），使 P3 的缓存行失效；P3 又发出 `BusRdX`（失败），使 P2 失效……锁所在的缓存行在各个自旋等待的处理器之间疯狂“乒乓（ping-pong）”，持续挤占片上互连总线。
4. **P1 释放锁受阻**：P1 结束临界区准备解锁时，发现自己缓存中的锁行早已被失效，因此**连解锁写 0 也必须再次发出 `BusRdX`**，争抢总线后才得以将缓存行更新为 `0`（同时使 P3 的缓存行失效）。
5. **P2 最终接管锁**：P2 下一轮 `T&S` 发出 `BusRdX`，成功将缓存行更新为 `1` 并进入橙色持锁状态，同时使 P1 的缓存行失效。

---

### Slide 20 · 理解检验：持锁时长与有效缓存行时段

![Slide 20：理解检验问题——P1 持锁的持续时间 vs P1 本地缓存中真正持有锁变量有效副本的时间点](/assets/slides/lec16/slide-20.jpg)

**检验你的理解**（Check your understanding）：

- 在上一页（Slide 19）的时序图中，**运行在 P1 上的线程持有锁的持续时间是哪一段？**
  - *解析*：从 P1 将锁变量设为 `1` 开始，一直持续到 P1 将锁变量清零（设为 `0`）为止（即图中 P1 列完整的橙色时间跨度）。
- **在哪些时间点，P1 的本地缓存中才真正保存着包含该锁变量的有效缓存行副本？**
  - *解析*：尽管 P1 逻辑上全程持有锁，但 P1 的缓存仅仅在两个极短暂的窗口内持有该缓存行的有效副本——① 刚完成 `T&S` 将锁置 `1` 之后、被 P2 的首次 `BusRdX` 失效之前的瞬间；② 临近结束时 P1 再次发起 `BusRdX` 将锁置 `0` 之后、被 P2 下一轮 `T&S` 失效之前的瞬间。其余绝大部分持锁时间内，锁的缓存行根本不在 P1 的缓存里！

---

### Slide 21 · Test-and-Set 锁的性能扩展曲线

![Slide 21：Test-and-Set 锁性能实测曲线——随着处理器数量增加，单次加解锁耗时从不足 1 微秒飙升至 18 微秒以上](/assets/slides/lec16/slide-21.jpg)

**Test-and-Set 锁性能**（Test-and-set lock performance）：

- **基准测试设计**：由 $P$ 个处理器共同完成总计 $N$ 次加锁/解锁序列（aggregate）。每个线程循环执行：

```c
lock(L);
critical-section(c);
unlock(L);
```

- **绘图口径**：纵轴为时间（`Time (us)`，微秒，范围 `0`–`20`），横轴为处理器数量（`Number of processors`，`1` 至 `15+`）。图中已剔除临界区本身的执行时间，仅绘制**获取与释放锁所耗费的时间**。
- **曲线趋势与核心结论**：
  - 处理器数为 1–3 时，加解锁耗时很低（约 $0.3\ \mu\text{s}$ 到 $3.2\ \mu\text{s}$）；
  - 当处理器数增至 4–5 时，耗时骤增至约 $10.5\ \mu\text{s}$–$12.6\ \mu\text{s}$，并随核数进一步攀升至 11 核约 $16.5\ \mu\text{s}$、15 核超过 $18\ \mu\text{s}$。
  - **关键成因**：**片上互连网络争用大幅延长了锁移交所需的时间**（Interconnect contention increases amount of time to transfer lock）——连当前的持锁者想要释放锁，都必须排队等待抢占总线才能完成写 0 操作！
  - **未在图中体现的额外恶化**：互连总线争用同样会**拖慢临界区内部正常访存指令的执行速度**（Not shown: contention also slows down execution of critical section）。

> 图表来源（Figure credit）：Culler, Singh, and Gupta（*Parallel Computer Architecture*）。

---

### Slide 22 · 理想锁应具备的性能与语义特征

![Slide 22：优秀互斥锁的五大理想特征——低延迟、低互连流量、可扩展性、低存储开销与公平性](/assets/slides/lec16/slide-22.jpg)

**理想的锁性能特征**（Desirable lock performance characteristics）：

- **低延迟**（Low latency）：
  - 当锁处于空闲且无其他处理器竞争时，处理器应能迅速获取该锁。
- **低互连流量**（Low interconnect traffic）：
  - 若所有处理器同时尝试获取锁，它们应当以尽可能少的互连总线流量依次接管锁。
- **可扩展性**（Scalability）：
  - 延迟与互连流量应当随处理器数量 $P$ 的增加保持合理扩展，不致急剧恶化。
- **低存储开销**（Low storage cost）：
  - 锁数据结构本身占用的内存空间应尽量小。
- **公平性**（Fairness）：
  - 避免线程饥饿（starvation）或显著的不公平现象；
  - 一种理想目标：各处理器应当按照其请求访问的先后顺序依次获得锁（FIFO）。

**对简单 Test-and-Set 锁的综合画像**：低竞争下延迟低（low latency under low contention）、互连流量极高（high traffic）、扩展性差（poor scaling）、存储开销极低（仅需一个 `int`）、且**没有任何公平性保障**（no provisions for fairness）。

---

### Slide 23 · Test-and-Test-and-Set 锁实现

![Slide 23：Test-and-Test-and-Set 锁的 C 代码实现——先通过普通只读循环在本地缓存自旋，待锁释放后再发起原子 test_and_set](/assets/slides/lec16/slide-23.jpg)

**Test-and-Test-and-Set 锁（TTAS）**：

```c
void Lock(int* lock) {
    while (1) {
        while (*lock != 0);              // 当其他处理器持有锁时，仅执行普通读自旋……
                                         // （假设 *lock 未被编译器优化缓存在寄存器中）
        if (test_and_set(*lock) == 0)    // 当检测到锁被释放后，再尝试原子获取它
            return;
    }
}

void Unlock(int* lock) {
    *lock = 0;
}
```

> **设计动机**：将“等待锁释放”拆分为外层低代价的纯读检测（Test）与发现空闲后才触发的原子抢占（Test-and-Set），从而避免在锁已被占用期间持续向外发送 `BusRdX` 写失效请求。

---

### Slide 24 · Test-and-Test-and-Set 锁的缓存一致性流量分析

![Slide 24：Test-and-Test-and-Set 锁的缓存一致性流量时序图——等待期间零总线流量，释放瞬间所有等待者同时触发 BusRd 与 BusRdX 争抢](/assets/slides/lec16/slide-24.jpg)

**Test-and-Test-and-Set 锁：缓存一致性流量分析**（Test-and-test-and-set lock: coherence traffic）：

1. **P1 加锁成功**：P1 执行 `T&S` 发出 `BusRdX` 将锁更新为 `1`（进入橙色持锁区），P2 与 P3 的对应缓存行失效。
2. **P2、P3 纯读静默自旋**：P2 与 P3 各自仅发出一次 `BusRd` 将锁行拉入本地缓存并置于 **S**（Shared）状态；此后在 P1 持有锁的整个漫长期间，P2 与 P3 均仅执行**大量本地缓存命中读取**（`[Many reads from local cache]`），**不会产生任何互连总线流量**！
3. **P1 释放锁触发全局失效**：P1 准备解锁时，由于其缓存行此前被降级为 **S** 状态，P1 发出一次 `BusRdX` 将锁更新为 `0`，从而使 P2 与 P3 的本地缓存行同时失效（`Invalidate line`）。
4. **释放瞬间的“惊群”竞争**：
   - P2 与 P3 的读自旋双双发生缓存缺失，各自发出 `BusRd` 并都读到 `0`；
   - 随后两核同时跳出内层读循环并调用 `T&S`：P2 抢先发出 `BusRdX` 成功将锁置为 `1`（获取锁，并使 P1 缓存行失效）；
   - P3 紧随其后也发出 `BusRdX`，尝试更新但 `t&s` 失败（同时把刚拿到锁的 P2 缓存行也失效掉了）。

---

### Slide 25 · Test-and-Test-and-Set 锁的特征评估

![Slide 25：Test-and-Test-and-Set 锁的五大维度评估——相比 TAS 大幅降低流量，但锁释放瞬间仍有 O(P^2) 互连流量且无公平性保障](/assets/slides/lec16/slide-25.jpg)

**Test-and-Test-and-Set 锁的特征**（Test-and-test-and-set characteristics）：

- **无竞争延迟略高于 Test-and-Set**：
  - 必须先执行一次读取测试（test），再执行原子测试并置位（test-and-set）。
- **产生的互连流量大幅减少**：
  - 每次锁释放时，每个等待处理器都会触发一次缓存失效（共 $O(P)$ 次失效操作）；
  - 若所有 $P$ 个处理器都缓存了该锁，则广播失效与重新拉取在总线上产生 $O(P^2)$ 级别的互连流量（回忆：简单 Test-and-Set 锁在等待期间**每一次测试**就会对每个等待处理器引发失效）。
- **扩展性显著提升**（因总线流量大幅降低）。
- **存储开销不变**（仍仅需一个 `int`）。
- **依然没有任何公平性保障**（Still no provisions for fairness）。

---

### Slide 26 · 另一种锁实现：排队叫号锁（Ticket Lock）

![Slide 26：Ticket Lock 排队叫号锁——借用柜台“NOW SERVING 52”叫号机原理，实现 FIFO 公平且每次释放仅产生 O(P) 流量](/assets/slides/lec16/slide-26.jpg)

**另一种锁实现：排队叫号锁**（Another impl: ticket lock）

**Test-and-Set 类锁的核心症结**：一旦持锁者释放锁，**所有等待处理器都会同时试图用 `test-and-set` 抢占这把锁**，制造剧烈的写失效风暴。右上角配图以熟食店/银行常见的红色 LED 叫号牌（`NOW SERVING 52`）给出直观类比。

```c
struct lock {
    int next_ticket;
    int now_serving;
};

void Lock(lock* l) {
    int my_ticket = atomic_increment(&l->next_ticket);  // 原子取一个“排队号”
    while (my_ticket != l->now_serving);                // 在本地缓存静默等待叫到自己的号码
}

void unlock(lock* l) {
    l->now_serving++;
}
```

- **核心优势**：
  - 等待线程接管锁时**无需再执行原子写操作**，仅需读取 `now_serving` 即可确认轮到自己（No atomic operation needed to acquire the lock, only a read）！
  - **流量结果**：每次锁释放仅触发**一次写失效**（由 `now_serving++` 引起，使等待者重新读入新号），互连总流量降至 $O(P)$，不再有 $O(P^2)$ 的并发 `BusRdX` 争抢风暴！
  - **公平性**：天然提供严格的先来先服务（FIFO）公平顺序，彻底消除饥饿。

---

### Slide 27 · CUDA 提供的硬件原子操作

![Slide 27：CUDA 提供的常用 32 位整型与浮点硬件原子操作接口一览](/assets/slides/lec16/slide-27.jpg)

**CUDA 提供的原子操作**（Atomic operations provided by CUDA）：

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
int          atomicAnd(int* address, int val);   // 按位与（bitwise）
int          atomicOr(int* address, int val);    // 按位或（bitwise）
int          atomicXor(int* address, int val);   // 按位异或（bitwise）
```

> 注：上述列表省略了额外的 64 位整数及无符号整型（`unsigned int`）重载版本。

---

### Slide 28 · 基于 `atomicCAS` 实现原子 Fetch-and-Op

![Slide 28：使用通用原子比较并交换原语 atomicCAS 构造任意原子读-改-写操作（以 atomic_min 为例）](/assets/slides/lec16/slide-28.jpg)

**实现原子 Fetch-and-Op**（Implementing atomic fetch-and-op）：

**课堂练习**：如何仅用 `atomicCAS()` 构造出任意的原子 `fetch+op` 操作？以 `atomic_min()` 为例：

```c
// atomicCAS（"compare and swap"，比较并交换）
// 以下逻辑以原子方式整体执行：
int atomicCAS(int* addr, int compare, int val) {
    int old = *addr;
    *addr = (old == compare) ? val : old;
    return old;
}

void atomic_min(int* addr, int x) {
    int old = *addr;
    int new_val = min(old, x); // 幻灯片伪代码写作 int new = min(old, x);
    while (atomicCAS(addr, old, new_val) != old) {
        old = *addr;
        new_val = min(old, x);
    }
}
```

**延伸练习——那以下两个操作该如何用 `atomicCAS` 实现？**

```c
int  atomic_increment(int* addr, int x); // 适用于有符号整数 x
void lock(int* addr);
```

> 思路提示：对于 `atomic_increment`，只需在 CAS 循环中不断读取 `old = *addr`、尝试 `atomicCAS(addr, old, old + x)`，直到返回值等于 `old` 后返回 `old`（或 `old + x`）；`lock` 的实现将在下一页直接揭晓。

---

### Slide 29 · 课堂练习：使用 `atomicCAS` 构造互斥锁

![Slide 29：基于 atomicCAS 实现基础自旋锁与优化版 TTAS 风格自旋锁对比](/assets/slides/lec16/slide-29.jpg)

**另一项练习：构造一把互斥锁**（Another exercise: build a lock）

```c
// atomicCAS：
// 原子比较并交换，以原子方式执行以下逻辑
int atomicCAS(int* addr, int compare, int val) {
    int old = *addr;
    *addr = (old == compare) ? val : old;
    return old;
}
```

**直接基于 CAS 构造锁**：

```c
typedef int Lock; // 幻灯片原始写法为 typedef int lock;

void lock(Lock* l) {
    while (atomicCAS(l, 0, 1) == 1);
}

void unlock(Lock* l) {
    *l = 0;
}
```

**下面这种写法在竞争环境下可能更高效——为什么？**

```c
void lock(Lock* l) {
    while (1) {
        while (*l == 1);
        if (atomicCAS(l, 0, 1) == 0)
            return;
    }
}
```

> **原理解析**：这正是 Test-and-Test-and-Set（TTAS）思想的 CAS 版本。内层 `while (*l == 1);` 仅执行普通读操作，等待期间始终命中本地处于 **S** 状态的缓存行，不会像直接循环调用 `atomicCAS` 那样在每次迭代都发送 `BusRdX` 写失效风暴。

---

### Slide 30 · 链接加载与条件存储（LL/SC）

![Slide 30：链接加载与条件存储指令对（LL/SC）原理及 ARM 对应指令 LDREX/STREX](/assets/slides/lec16/slide-30.jpg)

**链接加载与条件存储**（Load-linked, store conditional，简称 LL/SC）：

- **成对协作的指令组合**（并非像 Compare-and-Swap 那样的单条原子指令）：
  - `load_linked(x)`：从内存地址 `x` 加载数值，并在硬件上标记对该地址的监视状态；
  - `store_conditional(x, value)`：仅当自配对的 `load_linked` 执行以来，**没有任何处理器向地址 `x` 写入过数据**时，才将 `value` 写入 `x` 并返回成功；否则写入失败并放弃修改。
- **ARM 架构中的对应指令**：`LDREX`（Load Register Exclusive）与 `STREX`（Store Register Exclusive）。
- **课堂思考**：**在支持缓存一致性的处理器上，硬件可以如何实现 LL/SC？**
  - *核心机制*：处理器核内可设置一个本地“独占监视寄存器（link register / exclusive monitor）”记录被 `load_linked` 的缓存行地址；一旦该缓存行在缓存一致性协议中收到远端写入/失效消息（如 `BusRdX`）或被替换出缓存，硬件立即清除监视标志，随后的 `store_conditional` 检测到标志失效便直接返回失败。

---

### Slide 31 · C++11 原子类型 `std::atomic<T>`

![Slide 31：C++11 标准库 std::atomic<T> 的用法示例、底层实现机制与默认顺序一致性内存序语义](/assets/slides/lec16/slide-31.jpg)

**C++11 `atomic<T>`**：

```cpp
atomic<int> i;
i++;                                // 原子地递增 i

int a = i;
// 执行其他计算...
i.compare_exchange_strong(a, 10);   // 若 i 的当前值等于 a，则将其原子置为 10

bool b = i.is_lock_free();          // 若该类型的原子性实现是无锁的，则返回 true
```

- **对象级原子操作**：为整个对象提供原子读、原子写以及原子读-改-写（read-modify-write）操作。
  - 底层原子性既可以由互斥锁（mutex）模拟，也可以在 `T` 为基础数据类型时直接映射到**处理器原生硬件原子指令**以获得极高效率。
- **内存序语义**（Memory ordering semantics）：明确约束原子操作之前与之后的普通内存访问的重排规则。
  - **默认保证**：**顺序一致性**（sequential consistency）；
  - 若需精细调优性能与内存栅栏开销，可查阅 `std::memory_order` 了解更宽松的内存序选项。

---

## 三、锁的使用与细粒度同步（Slides 32–47）

### Slide 32 · 章节过渡：锁的使用

![Slide 32：章节标题页——锁的使用（Using locks）](/assets/slides/lec16/slide-32.jpg)

**锁的使用**（Using locks）

前面我们已经了解了如何用硬件原子原语把锁本身实现得又快又省流量；接下来转向并发程序设计的核心问题：**如何在真实共享数据结构中合理运用锁，在正确性与并发度之间取得平衡？**

---

### Slide 33 · 核心案例：有序单向链表

![Slide 33：有序单向链表的无锁（未加同步）基础实现代码——insert 与 delete](/assets/slides/lec16/slide-33.jpg)

**示例：有序单向链表**（Example: a sorted linked list）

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

    // 为保持幻灯片简洁，假设“在表头之前插入”的边界情况已在此处处理
    Node* prev = list->head;
    Node* cur  = list->head->next;

    while (cur) {
        if (cur->value > value)
            break;
        prev = cur;
        cur  = cur->next;
    }

    n->next = cur;
    prev->next = n;
}

void delete_node(List* list, int value) { // 幻灯片中函数名为 delete
    // 为保持幻灯片简洁，假设“删除链表首节点”的边界情况已在此处处理
    Node* prev = list->head;
    Node* cur  = list->head->next;

    while (cur) {
        if (cur->value == value) {
            prev->next = cur->next;
            delete cur;
            return;
        }
        prev = cur;
        cur  = cur->next;
    }
}
```

**核心问题**：**如果多个线程同时操作这条有序链表，会出现什么问题？**

---

### Slide 34 · 并发竞争示例：同时插入（线程 1 视图）

![Slide 34：并发插入竞争图解（一）——有序链表 3->5->10->11->18 上线程 1 找到节点 5 与 10 之间准备插入 6](/assets/slides/lec16/slide-34.jpg)

**示例：同时插入**（Example: simultaneous insertion）

- 初始有序链表：`3 -> 5 -> 10 -> 11 -> 18 -> NULL`。
- 并发操作设定：
  - **线程 1** 尝试插入 `6`；
  - **线程 2** 尝试插入 `7`。
- **线程 1 的定位视图**：线程 1 遍历链表后定位到 `prev = 5`、`cur = 10`，准备将橙色新节点 `6` 接入 `5` 与 `10` 之间（`6->next = 10`、`5->next = 6`）。

---

### Slide 35 · 并发竞争示例：同时插入导致更新丢失

![Slide 35：并发插入竞争图解（二）——线程 1 与线程 2 定位到相同的 prev=5 和 cur=10，后写入者覆盖前者导致节点 6 丢失](/assets/slides/lec16/slide-35.jpg)

**示例：同时插入——竞争结果**（Example: simultaneous insertion）：

- **线程 1** 尝试插入 `6`，计算出 `prev = 5`、`cur = 10`；
- **线程 2** 同时尝试插入 `7`，也计算出完全相同的 `prev = 5`、`cur = 10`！
- **灾难性后果**：线程 1 和线程 2 计算出了相同的 `prev` 与 `cur`，**结果其中一次插入被静默丢失**（one of the insertions gets lost）！
- **具体结果**（假设线程 1 先于线程 2 更新 `prev->next`）：
  - 线程 1 先把 `5->next` 设为 `6`；
  - 紧接着线程 2 又把 `5->next` 覆写为 `7`（而 `7->next` 指向 `10`）；
  - 最终链表变为 `3 -> 5 -> 7 -> 10 -> 11 -> 18 -> NULL`，节点 `6` 彻底从链表中消失并造成内存泄漏。

---

### Slide 36 · 并发竞争示例：同时插入与删除导致悬垂指针

![Slide 36：并发插入与删除竞争图解——线程 1 插入 6 的同时线程 2 删除 10，导致新节点 6 指向已被释放的节点 10 并截断后续链表](/assets/slides/lec16/slide-36.jpg)

**示例：同时插入与删除**（Example: simultaneous insertion/deletion）：

- 并发操作设定：
  - **线程 1** 尝试插入 `6`（定位到 `prev = 5`、`cur = 10`，准备令 `6->next = 10`、`5->next = 6`）；
  - **线程 2** 同时尝试删除 `10`（定位到 `prev = 5`、`cur = 10`，将 `5->next` 跨过 `10` 指向 `11`，随后 `delete` 释放节点 `10`）。
- **可能的错误结果**（假设线程 2 先完成删除）：
  - 线程 2 将 `5->next` 改指 `11` 并销毁节点 `10`（图中以红色大叉标出）；
  - 随后线程 1 把 `5->next` 改指 `6`，而 `6->next` 依然指向**已经被释放销毁的节点 10**！
  - 最终链表结构彻底损毁：`3 -> 5 -> 6 -> [已释放的 10]`，不仅产生致命的悬垂指针，原本后半段的 `11 -> 18` 也全部丢失。

---

### Slide 37 · 方案一：单全局锁保护整条链表

![Slide 37：方案一——为整条链表配备一把 Per-list 全局互斥锁保护 insert 与 delete 全程](/assets/slides/lec16/slide-37.jpg)

**方案一：使用单把锁保护整条链表**（Solution 1: protect the list with a single lock）

```cpp
struct Node {
    int value;
    Node* next;
};

struct List {
    Node* head;
    Lock  lock;  // 每条链表配备一把锁（Per-list lock）
};

void insert(List* list, int value) {
    Node* n = new Node;
    n->value = value;

    lock(list->lock);
    // 为保持幻灯片简洁，假设“在表头之前插入”的边界情况已在此处处理
    Node* prev = list->head;
    Node* cur  = list->head->next;

    while (cur) {
        if (cur->value > value)
            break;
        prev = cur;
        cur  = cur->next;
    }

    n->next = cur;
    prev->next = n;
    unlock(list->lock);
}

void delete_node(List* list, int value) {
    lock(list->lock);
    // 为保持幻灯片简洁，假设“删除第一个元素”的边界情况已在此处处理
    Node* prev = list->head;
    Node* cur  = list->head->next;

    while (cur) {
        if (cur->value == value) {
            prev->next = cur->next;
            delete cur;
            unlock(list->lock);
            return;
        }
        prev = cur;
        cur  = cur->next;
    }
    unlock(list->lock);
}
```

> 细节注意：`insert()` 中特意将 `new Node` 放在 `lock(list->lock)` 之前执行，尽量缩短临界区长度；同时 `delete` 在找到目标提前 `return` 与遍历结束两条退出路径上都必须确保调用 `unlock(list->lock)`。

---

### Slide 38 · 每数据结构单全局锁的优缺点

![Slide 38：单全局锁方案的优缺点对比——实现简单正确，但串行化所有操作限制并行性能](/assets/slides/lec16/slide-38.jpg)

**每个数据结构一把全局锁**（Single global lock per data structure）：

- **优点（Good）**：
  - 为数据结构操作实现正确的互斥保护**相对非常简单**（我们刚刚就轻松做到了！）。
- **缺点（Bad）**：
  - 对该数据结构的所有操作都会被**彻底串行化**（serialized）；
  - 可能严重制约并行应用的整体性能。

---

### Slide 39 · 思考挑战：谁能做得更好？

![Slide 39：课堂思考挑战——回到无锁的有序链表代码，如何打破全局串行化瓶颈？](/assets/slides/lec16/slide-39.jpg)

**挑战：谁能做得更好？**（Challenge: who can do better?）

幻灯片再次并排展示有序链表图示（`3 -> 5 -> 10 -> 11 -> 18`）与未加锁的 `insert` / `delete` 代码，邀请学生思考：能否允许多个线程同时在链表的**不同位置**上并发遍历、插入或删除，同时又完全避免 Slide 35 与 Slide 36 中的并发破坏？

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
    // assume case of inserting before head of list is handled here
    Node* prev = list->head;
    Node* cur  = list->head->next;
    while (cur) {
        if (cur->value > value)
            break;
        prev = cur;
        cur  = cur->next;
    }
    prev->next = n;
    n->next = cur;
}

void delete_node(List* list, int value) {
    // assume case of deleting first element is handled here
    Node* prev = list->head;
    Node* cur  = list->head->next;
    while (cur) {
        if (cur->value == value) {
            prev->next = cur->next;
            delete cur;
            return;
        }
        prev = cur;
        cur  = cur->next;
    }
}
```

---

### Slide 40 · 手递手遍历的直观类比

![Slide 40：手递手遍历（Hand-over-hand traversal）类比——美国忍者勇士选手在云梯横杠间双手交替抓握前行](/assets/slides/lec16/slide-40.jpg)

**手递手遍历**（Hand-over-hand traversal）

配图取自电视竞技节目 *American Ninja Warrior*（摄影：Hal Boedeker, Orlando Sentinel）：选手在空中攀爬横梯时，**必须先用前手牢牢抓稳下一根横杠，才能松开后手所握的上一根横杠**，绝不会两手同时悬空。

这就是并发链表中经典的**手递手锁**（hand-over-hand locking，又称锁耦合 / lock coupling）的精髓：沿链表向前推进时，始终先锁住下一个节点，再释放前一个节点的锁。

---

### Slide 41 · 方案二：手递手锁演示（一）——线程 0 定位待删节点 11

![Slide 41：手递手锁演示第 1 帧——Thread 0 执行 delete(11)，沿链表推进并定位到 T0 prev=10、T0 cur=11](/assets/slides/lec16/slide-41.jpg)

**方案二：“手递手”锁**（Solution 2: "hand-over-hand" locking）——演示第 1 步：

- **操作**：`Thread 0: delete(11)`。
- **链表状态**：`3 -> 5 -> 10 -> 11 -> 18 -> NULL`。
- **图示解析**：线程 `T0` 从表头出发依次沿节点 `3`、`5`、`10`、`11` 推进（图中以红色 `T0` 锁框标识路径节点，并标明当前操作窗口为 `T0 prev = 10`、`T0 cur = 11`）。当 `T0` 推进到 `10` 与 `11` 时，它只需继续持有 `10` 和 `11` 的节点锁，此前经过的 `3` 与 `5` 便可以释放给后续线程使用。

---

### Slide 42 · 方案二：手递手锁演示（二）——线程 0 与线程 1 并发推进

![Slide 42：手递手锁演示第 2 帧——T0 持红锁于 10 和 11 的同时，T1 并发获取 3 和 5 的橙色节点锁执行 delete(10)](/assets/slides/lec16/slide-42.jpg)

**方案二：“手递手”锁**——演示第 2 步：

- **并发操作**：
  - `Thread 0: delete(11)`
  - `Thread 1: delete(10)`
- **图示解析**：此时 `T0` 已释放早先的节点 `3` 和 `5`，仅用红色锁框锁住 `10`（`T0 prev`）与 `11`（`T0 cur`）以执行删除；与此同时，新到达的 `T1` 无需像全局锁那样在链表外干等，而是直接**并发**锁住节点 `3` 和 `5`（橙色 `T1` 锁框）沿链表向前遍历！当 `T1` 试图继续向后锁住节点 `10` 时，才会暂时等待 `T0` 释放节点 `10` 的锁，从而自然避免冲突。

---

### Slide 43 · 方案二：手递手锁演示（三）——线程 0 完成删除，线程 1 接手节点 10

![Slide 43：手递手锁演示第 3 帧——T0 完成删除节点 11（10 直接指向 18）并释放锁，T1 顺畅前进并锁住节点 5 和 10](/assets/slides/lec16/slide-43.jpg)

**方案二：“手递手”锁**——演示第 3 步：

- **并发操作**：`Thread 0: delete(11)` 已完成，`Thread 1: delete(10)` 继续执行。
- **图示解析**：`T0` 已将 `10->next` 改指 `18`、释放节点 `11` 并解开 `10` 的锁；于是 `T1` 顺利释放节点 `3` 的锁，并同时持有节点 `5` 和 `10` 的橙色锁框，此时链表为 `3 -> 5 -> 10 -> 18 -> NULL`，`T1` 已经准确安全地锁定了待删节点 `10` 及其前驱 `5`。

---

### Slide 44 · 方案二：手递手锁演示（四）——线程 1 完成删除节点 10

![Slide 44：手递手锁演示第 4 帧——T1 将 5->next 指向 18 并删除节点 10，链表最终正确更新为 3->5->18](/assets/slides/lec16/slide-44.jpg)

**方案二：“手递手”锁**——演示第 4 步：

- **图示解析**：`T1` 将 `5->next` 指向 `18`，解锁并销毁节点 `10`（图中 `T1` 尚持有节点 `5` 的橙色锁框，紧接着即将释放），最终链表精确无误地变为 `3 -> 5 -> 18 -> NULL`。两个重叠相邻的并发删除操作在流水线般的细粒度锁定下完全正确地完成了。

---

### Slide 45 · 方案二：细粒度手递手锁的完整代码实现

![Slide 45：方案二细粒度手递手锁的完整 C++ 实现代码——每个节点自带一把锁，包含 insert 与 delete](/assets/slides/lec16/slide-45.jpg)

**方案二：细粒度锁实现**（Solution 2: fine-grained locking）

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

    // 为保持幻灯片简洁，假设“在表头之前插入”的情况已在此处处理
    Node *prev, *cur;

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
        cur  = cur->next;
        unlock(old_prev->lock);
        if (cur) lock(cur->lock);
    }

    n->next = cur;
    prev->next = n;

    unlock(prev->lock);
    if (cur) unlock(cur->lock);
}

void delete_node(List* list, int value) {
    // 为保持幻灯片简洁，假设“删除表头节点”的情况已在此处处理
    Node *prev, *cur;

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
        cur  = cur->next;
        unlock(old_prev->lock);
        if (cur) lock(cur->lock);
    }
    unlock(prev->lock);
}
```

**给同学们的思考挑战**（Challenge to students）：**上述 `insert()` 实现还有一种进一步优化的方法，它是什么？**

> **优化思路解析**：观察 `insert()` 循环退出后的写入动作——实际上只修改了 `prev->next`（以及尚未挂入链表的新节点 `n->next`），并未修改 `cur` 的任何字段。更重要的是，只要当前线程持有 `prev->lock`，其他任何线程都不可能删除 `cur`（因为删除 `cur` 必须先持有其前驱 `prev->lock`），且节点的 `value` 不可变；因此在检测到 `cur->value > value` 准备插入时，甚至不需要在插入瞬间持有 `cur->lock`（或者可以立即解锁 `cur` 再完成链接；只需在推进指针 `prev = cur` 之前获取 `cur->lock` 即可），从而进一步减少锁持有时间与不必要的加锁次数。

---

### Slide 46 · 细粒度锁的目标、正确性挑战与开销权衡

![Slide 46：细粒度锁全面复盘——并发目标、正确性验证（为何无死锁）、额外指令/访存/存储开销与折中粒度思考](/assets/slides/lec16/slide-46.jpg)

**细粒度锁总结**（Fine-grained locking）：

- **目标（Goal）**：在数据结构操作内部释放并行性（enable parallelism）
  - 降低对全局数据结构单锁的争用；
  - 以有序链表为例：单把大锁过于保守，实际上作用于链表不同区段的操作完全可以并行推进。
- **挑战（Challenge）**：确保并发正确性极为棘手
  - 准确判断哪些位置、哪些时段真正需要互斥；
  - **死锁问题（Deadlock?）**：*自测思考——在上面的手递手链表代码中，为什么你可以立刻断定该代码绝不会发生死锁？*
    - *解答*：所有线程均严格按照**从表头到表尾的统一全序**（`list->lock` → `node_0` → `node_1` → …）获取节点锁，绝不会逆向加锁，因此资源依赖图中不可能形成环路，彻底打破了死锁的“循环等待”条件！
  - **活锁问题（Livelock?）**：需要评估重试或让步逻辑是否可能陷入无进展空转。
- **代价（Costs?）**：
  - **遍历开销剧增**：每前进一步都要执行加锁与解锁操作——不仅多了大量指令，更关键的是原本**只读的链表遍历操作现在每一步都变成了内存写操作**（诱发大量缓存一致性写失效流量）！
  - **额外存储开销**：每个节点都必须附带一把锁（a lock per node）。
  - **粒度折中思考**：**是否存在一种折中方案，以牺牲少量并行度来换取更低的同步开销？**（提示：这与并行任务划分中“任务粒度选择”的问题本质相通——例如分段锁 / 锁条带化 lock striping，让一把锁保护连续的 $K$ 个节点或桶，而不是每个节点一把锁。）

---

### Slide 47 · 课后练习：二叉搜索树的细粒度锁实现

![Slide 47：课后自主练习——为支持 insert 与 delete 的二叉搜索树设计细粒度锁实现](/assets/slides/lec16/slide-47.jpg)

**自主练习（课后完成）**（Practice exercise, on your own time）：

- 请为支持插入（`insert`）与删除（`delete`）操作的**二叉搜索树**（binary search tree）设计一套**细粒度锁**（fine-grained locking）实现：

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
void delete_node(Tree* tree, int value); // 幻灯片中为 delete
```

> 练习要点提示：向下搜索时可采用类似链表的父子手递手锁；难点在于删除同时拥有左右子树的节点时，寻找中序后继（或前驱）并在不违背加锁偏序（防止死锁）的前提下安全交换数值并摘除节点。

---

## 四、无锁数据结构导论（Slides 48–62）

### Slide 48 · 章节过渡：无锁数据结构简明导论

![Slide 48：章节标题页——无锁数据结构简明导论（A quick introduction to lock-free data structures）](/assets/slides/lec16/slide-48.jpg)

**无锁数据结构简明导论**（A quick introduction to lock-free data structures）

能否在**完全不持有任何锁**的前提下，仅凭硬件原子原语就构建出线程安全的并发数据结构？下面正式展开无锁编程的核心概念与经典构造。

---

### Slide 49 · 阻塞式算法与阻塞式数据结构

![Slide 49：阻塞式算法定义——持锁线程若被操作系统换出、崩溃或发生缺页中断，将无限期阻塞其余所有线程](/assets/slides/lec16/slide-49.jpg)

**阻塞式算法 / 阻塞式数据结构**（Blocking algorithms/data structures）：

- **定义**：如果一种算法允许**某一个线程无限期地阻止其他线程完成对共享数据结构的操作**，则称其为**阻塞式算法**（blocking algorithm）。
- **典型场景示例**：
  - 线程 0 获取了链表中某个节点的锁；
  - 线程 0 随后被操作系统抢占换出（swapped out by the OS），或者发生崩溃（crashes），或者执行极其缓慢（例如触发缺页中断 / page fault）等；
  - 此时，尽管线程 0 根本没有在积极推进对数据结构的修改，**其他所有线程却全都无法完成对该数据结构的操作**。
- **本质结论**：**任何使用锁的算法都是阻塞式的**，无论其底层的锁实现采用的是用户态自旋（spinning）还是内核态休眠抢占（pre-emption）。

---

### Slide 50 · 无锁算法的定义与系统级进展保证

![Slide 50：无锁算法定义——非阻塞算法保证在任意时刻总有某个线程取得进展（系统级进展），但不保证消除单个线程饥饿](/assets/slides/lec16/slide-50.jpg)

**无锁算法**（Lock-free algorithms）：

- **定义**：如果一个非阻塞算法能够保证**总有至少一个线程能取得进展**（即“系统级进展” / systemwide progress），则称其为**无锁**（lock-free）算法。
  - 在无锁算法下，**不可能因为在不恰当的时机抢占或暂停某个线程，就导致系统其余部分无法继续取得进展**。
  - **重要说明**：无锁定义**并不保证防止某一个特定线程遭遇饥饿**（does not prevent starvation of any one thread）——若某线程的 CAS 反复因其他活跃线程抢先成功而失败，系统整体在持续前进（满足无锁），但该倒霉线程可能一直重试。（要求**每个**线程都在有限步内完成则是更强的“无等待 / wait-free”性质。）

---

### Slide 51 · 单读者单写者有界无锁队列

![Slide 51：单读者单写者有界环形无锁队列的 C 实现——无需锁与原子 CAS，靠头尾指针分离实现零同步等待](/assets/slides/lec16/slide-51.jpg)

**单读者、单写者有界队列**（Single reader, single writer bounded queue \*）：

```c
struct Queue {
    int data[N];
    int head;   // 队列头部位置（待读取元素）
    int tail;   // 下一个空闲槽位（待写入位置）
};

void init(Queue* q) {
    q->head = q->tail = 0;
}

// 若队列已满则返回 false
bool push(Queue* q, int value) {
    // 当 tail 位于 head 的前一个位置时，判定队列已满
    if (q->tail == MOD_N(q->head - 1))
        return false;
    q->data[q->tail] = value;
    q->tail = MOD_N(q->tail + 1);
    return true;
}

// 若队列为空则返回 false
bool pop(Queue* q, int* value) {
    // 若非空
    if (q->head != q->tail) {
        *value = q->data[q->head];
        q->head = MOD_N(q->head + 1);
        return true;
    }
    return false;
}
```

- **并发前提**：同一时刻最多只有**两个线程**访问该队列（一个生产者、一个消费者）。
- **零等待特性**：两个线程彼此**从不显式同步或阻塞等待对方**（生产者只写 `tail`，消费者只写 `head`）：
  - 当队列为空时，`pop` 直接返回失败；当队列已满时，`push` 直接返回失败。

> **注（\*）**：此处暂且假设底层为**顺序一致性内存系统**（sequentially consistent memory system），或者代码中已加入恰当的**内存屏障**（memory fences）或使用 C++11 `atomic<>` 来防止写入 `data[tail]` 与更新 `tail` 被编译器或 CPU 重排。

---

### Slide 52 · 单读者单写者无界无锁队列

![Slide 52：单读者单写者无界无锁链表队列实现——引入哨兵节点与 reclaim 指针，使节点的分配与回收全部归由生产者单线程完成](/assets/slides/lec16/slide-52.jpg)

**单读者、单写者无界队列**（Single reader, single writer unbounded queue \*）：

```cpp
struct Node {
    Node* next;
    int value;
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

// 若队列为空则返回 false
bool pop(Queue* q, int* value) {
    if (q->head != q->tail) {
        *value = q->head->next->value;
        q->head = q->head->next;
        return true;
    }
    return false;
}
```

- **指针不变式与精巧设计**：
  - `tail` 指向最新加入的最后一个元素（当队列非空时）；
  - `head` 始终指向**队列真正队首元素的前一个节点**（哑元 / 哨兵节点）；
  - **内存生命周期单线程化**：节点的分配（`new`）与销毁（`delete`）**全部由同一个线程（生产者线程）完成**，消费者仅需安全推进 `head` 指针，彻底避开了跨线程释放共享节点的同步难题。

> 出处（Source）：*Dr. Dobb's Journal*。
> **注（\*）**：同样假设顺序一致性内存模型，或已插入恰当内存屏障 / 使用 C++11 `atomic<>`。

---

### Slide 53 · 单读者单写者无界无锁队列的指针演化图解

![Slide 53：无界 SPSC 无锁队列的 6 步状态演化图——展示 head、tail 与 reclaim 指针在入队、出队及触发内存回收时的精确移动](/assets/slides/lec16/slide-53.jpg)

**单读者、单写者无界队列的状态演化图解**：

图示通过 6 个连续步骤直观追踪了 `head`、`tail` 与 `reclaim` 三个指针的推进轨迹：

1. **初始空队列**：仅有一个哑元节点指向 `NULL`，`head`、`tail`、`reclaim` 三者同时指向该哑元节点。
2. **`push 3, push 10`**：
   - 链表变为 `[哑元 (head, reclaim)] -> [3] -> [10 (tail)] -> NULL`。
3. **`pop`（返回 `3`）**：
   - 消费者读取 `head->next->value`（即 `3`），并将 `head` 推进至节点 `3`；
   - 链表变为 `[哑元 (reclaim)] -> [3 (head)] -> [10 (tail)] -> NULL`（此时原哑元已不再被消费者访问，等待回收）。
4. **`pop`（返回 `10`）**：
   - 消费者读取 `head->next->value`（即 `10`），并将 `head` 推进至节点 `10`；
   - 链表变为 `[哑元 (reclaim)] -> [3] -> [10 (tail, head)] -> NULL`。
5. **`pop`（返回 `false`……队列已空）**：
   - 检测到 `head == tail`，判定为空直接返回 `false`，指针与链表均不变。
6. **`push 5`（触发内存回收 / triggers reclaim）**：
   - 生产者新建节点 `5` 挂在节点 `10` 后，将 `tail` 移至 `5`；
   - 随即执行 `while (q->reclaim != q->head)` 循环，依次释放最前面的哑元节点与节点 `3`，并将 `reclaim` 追平至 `head`（即节点 `10`）；
   - 最终链表精简为 `[10 (reclaim, head)] -> [5 (tail)] -> NULL`。

---

### Slide 54 · 无锁栈的初次尝试（Treiber Stack）

![Slide 54：基于单字 CAS 的多生产者多消费者无锁栈初次实现（Treiber Stack 雏形）](/assets/slides/lec16/slide-54.jpg)

**无锁栈：初次尝试**（Lock-free stack, first try）：

```cpp
struct Node {
    Node* next;
    int value;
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

- **核心思想**：只要在当前线程准备提交修改期间**没有其他线程改动过栈顶**，当前线程的修改就能通过 CAS 原子生效；否则循环重试。
- **与细粒度锁的本质区别**：在细粒度锁中，算法会锁住数据结构的某一部分；而在这里，**线程根本不对数据结构持有任何锁**（threads do not hold lock on data structure at all）。

> **注（\*）**：同样暂且假设顺序一致性内存系统（或已配备合适的内存屏障 / C++11 `atomic<>`）。

---

### Slide 55 · ABA 问题详解

![Slide 55：ABA 问题完整时序图——Thread 0 暂停期间 Thread 1 弹出 A、压入 D 再压回同地址节点 A，导致 Thread 0 的 CAS 误判成功并永久丢失节点 D](/assets/slides/lec16/slide-55.jpg)

**ABA 问题**（The ABA problem \*）

> **重要警示（幻灯片顶部红字）**：**请注意，本页中的 `A`、`B`、`C`、`D` 代表的是节点的内存地址（addresses of nodes），而不是节点内部存储的数值！**

**故障交错时序（时间自上而下推进）**：

1. **初始栈状态**：`top -> A -> B -> C -> NULL`。
2. **Thread 0 开始出栈**：执行 `begin pop()`，读取局部变量 `old_top = A`、`new_top = B`，随后在执行 CAS 之前被操作系统抢占暂停（图中左侧竖直虚线）。
3. **Thread 1 弹出 `A`**：执行 `begin pop()`（`old_top == A`）并顺利完成 `complete pop()` 返回节点 `A`。此时栈变为 `top -> B -> C -> NULL`。
4. **Thread 1 压入新节点 `D`**：执行 `begin push(D)` 并完成 `complete push(D)`。此时栈变为 `top -> D -> B -> C -> NULL`。
5. **Thread 1 复用并压回节点 `A`**：修改节点 `A`（例如 `set value = 42`），然后执行 `begin push(A)` 并完成 `complete push(A)`。此时栈变为 `top -> A -> D -> B -> C -> NULL`。
6. **Thread 0 恢复执行并酿成灾难**：Thread 0 继续执行 `compare_and_swap(&s->top, A, B)`——它检查发现当前 `s->top` 的地址**依然是 `A`**，于是 **CAS 误判栈未改变而宣告成功，强行将 `top` 设为 `B`！** Thread 0 完成 `pop()` 并返回 `A`。
7. **最终状态**：栈变成 `top -> B -> C -> NULL`——**栈结构彻底损毁，节点 `D` 被永久丢失（Stack structure is corrupted! lost D）！**

> **右下角幽默脚注（\*）**：请勿将 ABA 问题与 **ABBA 问题**（附瑞典传奇流行乐队 ABBA 照片）相混淆——后者的影响力“或许还要更大一些”（which is arguably larger）。

---

### Slide 56 · 使用出栈计数器解决 ABA 问题的无锁栈

![Slide 56：通过引入 pop_count 版本计数器与双地址/双字 CAS（DCAS）消除 ABA 问题的无锁栈实现](/assets/slides/lec16/slide-56.jpg)

**使用计数器解决 ABA 问题的无锁栈**（Lock-free stack using counter for ABA soln）：

```cpp
struct Node {
    Node* next;
    int value;
};

struct Stack {
    Node* top;
    int pop_count;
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
        // 同时检查 top 与 pop_count 两者是否均未发生变化（假设未变并更新成功时返回 true）
        if (double_compare_and_swap(&s->top,       top,       new_top,
                                    &s->pop_count, pop_count, pop_count + 1))
            return top;
    }
}
```

- **核心机制**：
  - 维护一个记录 `pop` 操作次数的单调递增版本号计数器 `pop_count`；每次出栈成功时同步将其加 1，即便节点地址 `A` 被再次压回栈顶，`pop_count` 也已变化，从而令过期线程的 CAS 必然失败。
  - **硬件要求**：需要处理器支持“双比较并交换”（double compare and swap，DCAS）或**双字 CAS**（doubleword CAS）。
  - **替代思路**：也可以通过审慎的节点内存分配策略与元素复用策略来规避 ABA 问题（确保正在被并发读取的节点地址不会过早被重新分配并压回）。

---

### Slide 57 · x86 平台的双宽比较并交换指令

![Slide 57：x86 架构的双宽 CAS 指令 cmpxchg8b 与 cmpxchg16b 说明](/assets/slides/lec16/slide-57.jpg)

**x86 架构上的比较并交换**（Compare and swap on x86）：

- x86 处理器支持**双宽比较并交换指令**（"double-wide" compare-and-swap）：
  - 它并非上一页代码字面意义上针对两个任意分离内存地址的“双地址比较并交换（DCAS）”；
  - 但我们只需确保 `Stack` 结构体中的 `top` 与 `pop_count` 两个字段**在内存中连续紧邻存放**，即可直接利用下方单条双宽比较并交换指令一次性原子更新两者！
- **`cmpxchg8b`**（"compare and exchange eight bytes"，8 字节比较并交换）：
  - 可用于同时对两个 **32 位数值**（共 64 位）执行原子比较并交换。
- **`cmpxchg16b`**（"compare and exchange 16 bytes"，16 字节比较并交换）：
  - 可用于同时对两个 **64 位数值**（共 128 位，例如 64 位指针 + 64 位版本号）执行原子比较并交换。

---

### Slide 58 · 另一大隐患：访问已释放的内存（Use-After-Free）

![Slide 58：无锁栈中的释放后使用（Use-After-Free）隐患——标注 old.top->next 解引用时该节点可能已被其他线程弹出并 delete](/assets/slides/lec16/slide-58.jpg)

**另一个棘手问题：引用已释放的内存**（Another problem: referencing freed memory）

当无锁栈的接口从外部传入/返回 `Node*` 改为内部自行 `new` 与 `delete` 节点（`push(Stack* s, int value)` 与 `int pop(Stack* s)`）时，会立刻暴露严重的内存安全缺陷：

```cpp
struct Node {
    Node* next;
    int value;
};

struct Stack {
    Node* top;
    int pop_count;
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
        new_stack.top = old.top->next;  // <--- 危险红圈标注处！
        new_stack.pop_count = old.pop_count + 1;

        if (doubleword_compare_and_swap(s, old, new_stack)) {
            int value = old.top->value;
            delete old.top;
            return value;
        }
    }
}
```

> **幻灯片红色圈注警示**：执行到 `old.top->next` 这一行时，**`old.top` 所指向的节点可能已经被其他抢先弹出它的线程 `delete` 释放掉了！** 此时对其解引用会触发未定义行为甚至直接导致段错误（Segmentation Fault）崩溃。（注：幻灯片原代码在 `if (doubleword_compare_and_swap(...))` 行尾漏写了左花括号 `{`，此处补全以保持语法清晰。）

---

### Slide 59 · 进阶主题：风险指针（Hazard Pointer）安全内存回收

![Slide 59：进阶主题——风险指针（Hazard Pointer）机制的完整代码结构，通过每线程 hazard 声明与 retireList 延迟安全回收节点](/assets/slides/lec16/slide-59.jpg)

**[进阶主题] 风险指针：在确认没有任何其他线程持有对某节点的引用之前，避免释放该节点**（[Advanced topic] Hazard pointer: avoid freeing a node until it's known that all other threads do not hold reference to it）：

```cpp
struct Node {
    Node* next;
    int value;
};

struct Stack {
    Node* top;
    int pop_count;
};

// 每线程私有的风险指针（声明当前线程正在访问、因此不可被其他线程删除的节点）
Node* hazard;

// 每线程私有的待回收节点链表（本线程已摘除但暂未真正 delete 的节点）
Node* retireList;
int retireListSize;

// 若条件安全则批量释放待回收节点
void retire(Node* ptr) {
    push(retireList, ptr);
    retireListSize++;

    if (retireListSize > THRESHOLD) {
        for (each node n in retireList) {
            if (n not pointed to by any thread's hazard pointer) {
                // 从 retireList 中移除 n 并真正释放内存
                remove n from list;
                delete n;
            }
        }
    }
}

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
        old.top = hazard = s->top;      // 解引用前先通过 hazard 指针向全局公示保护！

        if (old.top == NULL) {
            return NULL;
        }

        Stack new_stack;
        new_stack.top = old.top->next;
        new_stack.pop_count = old.pop_count + 1;

        if (doubleword_compare_and_swap(s, old, new_stack)) {
            int value = old.top->value;
            retire(old.top);            // 不直接 delete，而是放入本地延迟回收队列
            return value;
        }
        hazard = NULL;
    }
}
```

> **核心思想**：在无锁环境下，不能在 `pop` 成功的瞬间立即 `delete` 节点；线程在读取共享指针时必须先将其登记到自己专属的 `hazard` 槽位中，任何线程执行 `retire` 批量清理时都会扫描所有活跃线程的 `hazard` 指针，仅释放无人登记的节点，从根源上杜绝释放后使用（Use-After-Free）问题（实际工程中还需确保登记 `hazard` 后二次验证 `s->top` 未变并插入内存屏障，以及在成功返回前清空 `hazard`）。

---

### Slide 60 · 无锁链表的节点插入

![Slide 60：仅支持插入操作的无锁链表 insert_after 实现——无需加解锁开销与每节点锁存储开销](/assets/slides/lec16/slide-60.jpg)

**无锁链表插入**（Lock-free linked list insertion \*）：

```cpp
struct Node {
    int value;
    Node* next;
};

struct List {
    Node* head;
};

// 在指定节点 after 之后插入新节点
void insert_after(List* list, Node* after, int value) {
    Node* n = new Node;
    n->value = value;

    // 为方便课堂讨论，假设向空链表插入的边界情况已在此处处理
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

**与细粒度锁实现相比的优势**：
- **没有获取与释放锁的执行开销**（No overhead of taking locks，遍历过程完全是纯读操作）；
- **没有每节点附带锁的存储开销**（No per-node storage overhead）。

> **注（\*）**：为简化演示，本页假设链表上**唯一**支持的操作只有插入（`insert`）。一旦需要同时支持删除（`delete`），问题将骤然复杂化。

---

### Slide 61 · 无锁链表的节点删除难题

![Slide 61：无锁链表并发删除与插入冲突图解——删除 B（修改 A->next）与在 B 后插入 E（修改 B->next）的两次 CAS 同时成功，导致 E 挂在已摘除的节点 B 下而丢失](/assets/slides/lec16/slide-61.jpg)

**无锁链表删除**（Lock-free linked list deletion）：

- **支持无锁删除会大幅提升数据结构的复杂度**（Supporting lock-free deletion significantly complicates data-structure）。
- **经典并发冲突场景**：考虑节点 `B` 被删除的同时，另一线程在 `B` 之后插入新节点 `E`：
  - 初始链表：`A -> B -> C -> D -> NULL`；
  - **删除线程**：对 `A->next` 执行 CAS，成功将其从 `B` 改指 `C`（图中红色叉号断开 `A -> B`，红色弧线连接 `A -> C`——`CAS succeeds on A->next`）；
  - **插入线程**：同时对 `B->next` 执行 CAS，成功将其从 `C` 改指新节点 `E`（并令 `E->next = C`——`CAS succeeds on B->next`）。
- **灾难结果**：两条 CAS 指令作用于**不同的内存地址**（`A->next` 与 `B->next`），因此**双方双双宣告成功**！结果 `B` 现在指向了 `E`，但 `B` 早已不在链表之中——**新插入的节点 `E` 随 `B` 一同游离失踪**！
- **延伸参考文献**（For the curious，经典逻辑删除标记位解法）：
  - Harris (2001). *"A Pragmatic Implementation of Non-blocking Linked-Lists"*
  - Fomitchev (2004). *"Lock-free linked lists and skip lists"*

---

### Slide 62 · 无锁与锁机制的性能实测对比

![Slide 62：Hunt 2011 论文实测对比曲线——队列、双端队列与链表在 1 至 128 线程下无锁（lf）与细粒度锁（fg）相对 pthread 互斥锁的归一化运行时间](/assets/slides/lec16/slide-62.jpg)

**无锁 vs. 锁机制性能对比**（Lock-free vs. locks performance comparison）

- **纵轴指标**：无锁算法（及细粒度锁）的运行时间，**以使用 `pthread` 互斥锁的运行时间为基准进行归一化**（`Normalized Runtime (x)`）。因此，**低于 `1.0` 表示比全局 `pthread` 互斥锁更快，高于 `1.0` 表示比互斥锁更慢**。
- **横轴指标**：线程数（`Number of Threads`，对数刻度 `1, 2, 4, 8, 16, 32, 64, 128`）。
- **图例缩写**：`lf = "lock free"`（无锁），`fg = "fine grained lock"`（细粒度锁）。
- **三组数据结构实测结果解读**：
  1. **队列（Queue，左上图，纵轴 `0.0`–`1.8`）**：
     - 1–2 线程下，三种无锁负载（`Insertions only`、`Producer/consumer`、`Random Operations`）耗时均大于 `1.0x`（约 `1.1x`–`1.8x`），因为无竞争时 CAS 与无锁协议开销高于简单互斥锁；
     - 从 4 线程起，`Producer/consumer (lf)` 与 `Random Operations (lf)` 降至 `0.4x`–`0.75x`，明显快于互斥锁；
     - `Insertions only (lf)` 在 16 线程以内仍高于 `1.0x`（最高约 `1.55x`），直到 32–128 线程才降至约 `0.5x`–`0.8x`。
  2. **双端队列（Dequeue，右上图，纵轴 `0.0`–`2.4`）**：
     - 无锁双端队列协议更为复杂：`Random Operations (lf)` 在 1 至 128 线程全程始终高于 `1.0x`（约 `1.0x`–`1.75x`），从未跑赢互斥锁；
     - `Insertions only (lf)` 在 16 线程时甚至飙升至近 `2.4x`，直到 128 线程才勉强降至约 `0.9x`；
     - 仅 `Producer/consumer (lf)` 在 32–128 线程区间稳定降至约 `0.7x`。
  3. **链表（Linked List，左下图，纵轴 `0.0`–`3.5`）**：
     - 两条无锁曲线（`Insertions only (lf)`、`Random operations (lf)`）仅在单线程下略慢于互斥锁（约 `1.3x`–`1.6x`），从 2 线程起便迅速跌破 `1.0x`，在 8–128 线程下稳定在极低的 `0.1x`–`0.15x`（展现出高达近 10 倍的扩展优势！）；
     - 两条细粒度锁曲线（`Insertions only (fg)`、`Random operations (fg)`）在 1–2 线程下因每节点加解锁开销高达 `2.6x`–`2.8x`，在 8–16 线程回落至约 `0.6x`–`0.85x`（短暂胜过全局互斥锁），但当线程数超额增至 32–128 时又急剧恶化反弹至 `3.0x`–`3.5x`。

> 数据来源（Source）：Hunt (2011). *Characterizing the Performance and Energy Efficiency of Lock-Free Data Structures*。

---

## 五、工程实践反思、本讲总结与延伸阅读（Slides 63–66）

### Slide 63 · 工程实践：为何及何时采用无锁数据结构

![Slide 63：工程实践思考——独占机器的高性能计算场景下锁往往简单且足够快，而多线程服务器与数据库场景下无锁可避免抢占与调度病症](/assets/slides/lec16/slide-63.jpg)

**在工程实践中：为什么需要无锁数据结构？**（In practice: why lock free data structures?）

- **独占机器的高性能计算假设**：
  - 在本课程（CS149）优化并行程序时，我们通常假设**整台机器只运行你自己的程序**（因为你追求极致性能）；
  - 这是科学计算（scientific computing）、图形学（graphics）、机器学习（machine learning）、数据分析（data analytics）等领域的典型运行假设。
- **在此前提下，编写良好的基于锁的代码往往与无锁代码一样快（甚至更快）**：
  - 而且在实现、调试与维护上**简单得多**（often much simpler to implement）。
- **但存在大量真实系统场景，基于锁的代码会遭遇极为棘手的性能与可靠性问题**：
  - 当系统并发运行着海量线程（例如**数据库**、**Web 服务器**等），线程在处于临界区期间随时可能遭遇**缺页中断**（page faults）、**操作系统抢占**（pre-emption）等不可控延迟；
  - 锁机制会诱发操作系统课程中重点探讨的一系列经典顽疾：**优先级反转**（priority inversion）、**锁护航效应**（convoying）、**持锁线程在临界区内崩溃**（crashing in critical section）等——在这些场景下，无锁的非阻塞进展保证具有不可替代的工程价值。

---

### Slide 64 · 本讲总结

![Slide 64：第 16 讲核心要点总结——细粒度锁权衡、无锁数据结构代价以及“无锁设计并不消除争用”](/assets/slides/lec16/slide-64.jpg)

**本讲总结**（Summary）：

- **善用细粒度锁降低争用、最大化并发度**：
  - 使用细粒度锁可以减少共享数据结构操作中的锁争用并提升并行度；
  - 但粒度越细，往往会显著推高代码复杂度（更容易引入隐蔽并发错误）并增加运行期的加解锁执行开销。
- **无锁数据结构：规避锁缺陷的非阻塞方案**：
  - 能够避免锁所带来的若干开销与调度陷阱；
  - 但实现起来异常棘手（而且为保障无锁环境下的正确性——如解决 ABA 问题与安全内存回收——本身也会引入不可忽视的额外开销）；
  - 在现代**弱一致性**（relaxed consistency）硬件平台上，依然必须正确配置**内存屏障**（memory fences）。
- **关键认知：无锁设计并不会消除争用**（A lock-free design does not eliminate contention）：
  - 在高强度竞争热点下，Compare-and-Swap 同样会频繁失败，迫使线程不断自旋重试。

---

### Slide 65 · 下讲预告：事务内存

![Slide 65：下讲预告——从 CAS 扮演的并发冲突检测角色自然引出下一讲主题“事务内存（Transactional Memory）”](/assets/slides/lec16/slide-65.jpg)

**下讲预告：事务内存**（Preview: transactional memory）：

- **问（Q）**：在我们前面所有的无锁数据结构实现中，`compare_and_swap`（CAS）究竟扮演了什么核心角色？
- **答（A）**：**用于检测在当前线程执行操作的中途，是否有其他线程修改了该共享数据结构。**
- **下一讲（Next time…）**：**事务内存**（Transactional Memory）
  - 一种更加通用的推测执行机制，允许系统乐观地推测某个复合操作能够在其他线程尝试修改共享结构之前顺利执行完成；
  - 并内置了自动**中止**（abort）并回滚该操作的机制，以应对确实发生其他线程并发修改的冲突情形。

---

### Slide 66 · 无锁数据结构延伸阅读

![Slide 66：无锁数据结构经典文献、RMC 编译器工具与工程实践文章延伸阅读清单](/assets/slides/lec16/slide-66.jpg)

**无锁数据结构延伸阅读**（More reading on lock-free structures）：

- **Michael and Scott (1996)**：*Simple, Fast and Practical Non-Blocking and Blocking Concurrent Queue Algorithms*
  - 经典的多读者/多写者（multiple reader/writer）无锁队列算法。
- **Harris (2001)**：*A Pragmatic Implementation of Non-Blocking Linked-Lists*
- **Michael Sullivan 的 Relaxed Memory Calculus（RMC）编译器**：
  - https://github.com/msullivan/rmc-compiler
- **网络上的优质技术博客与文章**：
  - http://www.drdobbs.com/cpp/lock-free-code-a-false-sense-of-security/210600279
  - http://developers.memsql.com/blog/common-pitfalls-in-writing-lock-free-algorithms/
