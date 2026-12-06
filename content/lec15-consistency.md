本讲完整呈现 Stanford CS149（Fall 2025）**Lecture 15：内存一致性与缓存一致性（Memory Coherency and Consistency）**的全部 60 页讲义内容，并系统补充与内存一致性契约紧密耦合的**硬件原子同步原语、自旋锁演进、线程屏障与 C++11 内存序规范**。全讲首先回顾多核缓存一致性协议（MSI、MESI 与目录协议）及其对程序员的性能启示（AMAT、NUMA 延迟、性能分析工具、伪共享与缓存行尺寸权衡），随后深入剖析内存一致性模型（SC、TSO、PC、PSO、弱序/释放一致性）、写缓冲区微架构优化、内存屏障指令、数据竞争与语言级 **SC-for-DRF** 契约。

> **课程行政说明（Slide 2）**：期中考试定于 11 月 18 日（周二）18:00–20:00（Hewlett 200 与 201 教室，当日无常规授课），完全闭卷，考查范围覆盖 Lecture 1 至 Lecture 14（直至缓存一致性主题）；助教（CA）将于 11 月 14 日（周五）16:00–18:00 在 420-040 教室举办期中习题复习课。

---

## 一、缓存一致性问题与协议回顾（Slides 3–12）

### 1.1 缓存一致性问题的根源（Slide 3）

现代多核处理器为了隐藏主存访存延迟，会将主存中的数据复制到各个处理器核心的本地缓存（Local Cache）中。这一硬件优化引发了**缓存一致性问题（Cache Coherence Problem）**：不同处理器可能在同一时刻对**同一个内存地址**观测到不同的数值。

假设整型变量 `int foo;` 存储在地址 `X`，其主存初始值为 `0`，且各处理器均采用**写回缓存（Write-Back Cache）**策略。下表追踪了 `P1`、`P2`、`P3`、`P4` 四个处理器的本地缓存与主存 `mem[X]` 在缺乏一致性协议时的演变过程：

| 步骤 | 处理器动作（Action） | P1 缓存 | P2 缓存 | P3 缓存 | P4 缓存 | 主存 `mem[X]` | 观测说明 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 0 | 初始状态（`int foo` 位于地址 `X`） | — | — | — | — | `0` | 仅主存持有初始值 `0` |
| 1 | `P1 load X` | `0`（miss） | — | — | — | `0` | P1 读缺失，从主存加载 `0` |
| 2 | `P2 load X` | `0` | `0`（miss） | — | — | `0` | P2 读缺失，从主存加载 `0` |
| 3 | `P1 store X`（写入 `1`） | `1` | `0` | — | — | `0` | 写回缓存仅更新 P1 本地副本；P2 缓存与主存仍为 `0` |
| 4 | `P2 load X` | `1` | `0`（hit） | — | — | `0` | P2 缓存命中，读到陈旧值 `0` |
| 5 | `P3 load X` | `1` | `0` | `0`（miss） | — | `0` | P3 读缺失，从主存读到陈旧值 `0` |
| 6 | `P3 store X`（写入 `2`） | `1` | `0` | `2` | — | `0` | P1、P2、P3 分别持有 `1`、`0`、`2` 三个冲突副本 |
| 7 | `P1 load Y`（假设导致 `X` 被驱逐写回） | — | `0` | `2` | — | `1` | P1 将脏行 `1` 写回主存，覆盖主存状态 |

**关键辨析**：
- **这是一个互斥（Mutual Exclusion）问题吗？能否通过在程序中加锁来修复？**
- **答案是否定的（NO）！** 即使程序严格使用互斥锁串行化所有对 `X` 的访问，只要数据副本被缓存在各处理器的私有缓存中而不进行一致性协调，后获得锁的处理器仍会从自己的缓存或过时主存中读取旧值。缓存一致性问题是由**在本地缓存中复制同一地址的数据**这一硬件结构直接造成的，必须由硬件一致性协议（或软件显式刷新/禁用缓存）解决。

### 1.2 缓存一致性的形式化定义（Slide 4）

一个存储系统被称为**一致的（Coherent）**，当且仅当对于并行程序的任意一次执行，针对**每一个单独的内存地址**，都存在一个假想的串行顺序（Hypothetical Serial Order），包含所有处理器对该地址执行的全部操作，且该串行顺序与程序的观测结果相容并满足以下两条性质：

1. **单处理器程序序保持**：任意单个处理器对该地址发出的内存操作，在该串行顺序中均按照该处理器发出的程序顺序出现。
2. **读返回最近写入值**：每次读操作返回的值，恰好等于该串行顺序中排在它之前的**最后一次写操作**所写入的值。

例如，针对单个地址 `X` 的一致时间线可表示为：
`P0 write: 5` $\to$ `P1 read (5)` $\to$ `P2 read (5)` $\to$ `P0 read (5)` $\to$ `P1 write: 25` $\to$ `P0 read (25)`。

### 1.3 MSI 写回无效化协议（Slides 5–8）

**MSI 写回无效化协议（MSI Write-Back Invalidation Protocol）**需要完成两项核心任务：
- 确保处理器在执行写操作之前获得该缓存行的**独占访问权（Exclusive Access）**；
- 在发生缓存缺失时，定位该缓存行的**最新数据副本**。

**三种缓存行状态**：
- **Invalid（I，无效）**：与单处理器缓存中的无效态含义相同，本地无有效副本。
- **Shared（S，共享）**：缓存行在一个或多个缓存中有效，且主存中的数据是最新的。
- **Modified（M，已修改）**：缓存行仅在唯一一个缓存中有效，处于“脏（dirty）”且独占的状态，主存副本已过时。

**两类本地处理器触发的操作**：
- `PrRd`：本地处理器发起读请求。
- `PrWr`：本地处理器发起写请求。

**三类一致性相关的总线事务（由远端缓存或本地缺失在共享总线上广播）**：
- `BusRd`：获取缓存行副本，无修改意图。
- `BusRdX`：获取缓存行副本，并带有修改意图（Read Exclusive，强制其他缓存失效）。
- `BusWB`：将脏缓存行写回主存（Write-Back）。

#### MSI 状态转移规则（Slide 6）

系统中所有缓存控制器都独立运行以下状态机逻辑以维持一致性（记号 `A / B` 表示观察到事件 `A` 时执行动作 `B`，`--` 表示无总线事务）：

| 当前状态 | 触发事件 | 触发源 | 输出总线事务 | 下一状态 | 协议语义说明 |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **I** | `PrRd` | 处理器 | `BusRd` | **S** | 即使系统仅此一份副本，读操作也进入共享态 S |
| **I** | `PrWr` | 处理器 | `BusRdX` | **M** | 写缺失发起独占读，使其他缓存失效 |
| **S** | `PrRd` | 处理器 | `--` | **S** | 共享读本地命中，零总线流量 |
| **S** | `PrWr` | 处理器 | `BusRdX` | **M** | 即使命中 S 态也必须广播 `BusRdX` 升级（Upgrade）为 M |
| **S** | `BusRd` | 总线 | `--` | **S** | 其他核只读共享，本核保持 S |
| **S** | `BusRdX` | 总线 | `--` | **I** | 其他核请求独占写，本核立即失效 |
| **M** | `PrRd` | 处理器 | `--` | **M** | 独占读命中 |
| **M** | `PrWr` | 处理器 | `--` | **M** | 独占写命中，直接修改脏行 |
| **M** | `BusRd` | 总线 | `BusWB` | **S** | 响应远端读请求，将脏行写回主存/提供数据并降级为 S |
| **M** | `BusRdX` | 总线 | `BusWB` | **I** | 响应远端独占写，写回脏行并使本地失效 |

#### MSI 缓存一致性执行追踪示例（Slide 7）

下表展示了单写多读协议下三个处理器交错访问地址 `x` 的状态迁移与数据来源（可见核间通信显著增加了访存延迟；而 `M → S` 降级机制确保其他核心读取脏行后，多核可继续并行只读共享）：

| 处理器动作 | P1 缓存状态 | P2 缓存状态 | P3 缓存状态 | 总线事务 | 数据来源 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `P1 read x` | **S** | `--` | `--` | `BusRd` | 主存（Memory） |
| `P3 read x` | **S** | `--` | **S** | `BusRd` | 主存（Memory） |
| `P3 write x` | **I** | `--` | **M** | `BusRdX` | 主存（Memory，仅需升级所有权） |
| `P1 read x` | **S** | `--` | **S** | `BusRd` | **P3 缓存**（P3 触发写回并提供最新数据） |
| `P1 read x` | **S** | `--` | **S** | `--`（命中） | **P1 缓存** |
| `P2 write x` | **I** | **M** | **I** | `BusRdX` | 主存（Memory，P1 与 P3 均失效） |

#### MSI 如何满足缓存一致性两大不变量（Slide 8）

1. **单写多读不变量（Single-Writer, Multiple-Reader, SWMR Invariant）**：
   - 在任意时刻，针对地址 `x`，要么至多只有一个缓存处于可读写（Read-Write）的 `M` 态（其余缓存全部收到失效消息处于 `I` 态），要么多个缓存同时处于只读（Read-Only）的 `S` 态。时间轴上呈现严格的互斥时段划分，例如：`[Read-Write: P0]` $\to$ `[Read-Only: P0, P1, P2]` $\to$ `[Read-Write: P1]` $\to$ `[Read-Only: P0, P1]`。
2. **数据值不变量 / 写串行化（Data-Value Invariant / Write Serialization）**：
   - 当总线上出现 `BusRd` 或 `BusRdX` 时，若某缓存处于 `M` 态，则由该缓存负责提供最新数据；
   - 共享总线本身为所有一致性事务确立了唯一的全局串行顺序。

### 1.4 MESI 无效化协议（Slides 9–10）

MSI 协议存在一个显著的性能缺陷：在极其常见的**“先读某地址、随后向该地址写入”**场景下，即便应用程序完全不存在任何跨核共享，MSI 仍需要发起**两次互连总线事务**：
- 事务 1：发起 `BusRd`，缓存行由 `I` 转为 `S`；
- 事务 2：发起 `BusRdX`，缓存行由 `S` 升级为 `M`。

**MESI 协议**（注意拼写为 MESI，而非 Messi）通过引入第四种状态 **E（Exclusive Clean，独占干净态）**解决该问题：
- 缓存行尚未被修改（主存副本仍有效），但**只有当前缓存持有该行副本**；
- 将**独占性（Exclusivity）**与**所有权/脏状态（Ownership / Dirty）**解耦；
- 当处理器写入处于 `E` 态的缓存行时，可直接**静默升级（`E → M`）**，**无需任何总线事务**。

#### MESI 完整状态转移表（Slide 10）

| 当前状态 | 触发事件 | 输出总线事务 | 下一状态 | 说明 |
| :---: | :--- | :--- | :---: | :--- |
| **I** | `PrRd`（无其他缓存拉高共享信号） | `BusRd` | **E** | 无其他共享者，直接进入独占干净态 |
| **I** | `PrRd`（有其他缓存拉高共享信号） | `BusRd` | **S** | 存在其他缓存持有该行，进入共享态 |
| **I** | `PrWr` | `BusRdX` | **M** | 写缺失直接独占并修改 |
| **E** | `PrRd` | `--` | **E** | 独占读命中 |
| **E** | `PrWr` | `--` | **M** | **静默升级**，无需总线事务 |
| **E** | `BusRd` | `--` | **S** | 其他核请求读取，降级为共享态 |
| **E** | `BusRdX` | `--` | **I** | 其他核请求独占写，本地失效（数据干净无需写回） |
| **S** | `PrRd` | `--` | **S** | 共享读命中 |
| **S** | `PrWr` | `BusRdX` | **M** | 必须通知其他共享者失效 |
| **S** | `BusRd` | `--` | **S** | 保持共享态 |
| **S** | `BusRdX` | `--` | **I** | 本地失效 |
| **M** | `PrRd` / `PrWr` | `--` | **M** | 本地读写命中 |
| **M** | `BusRd` | `BusWB` | **S** | 写回脏数据并降级为共享态 |
| **M** | `BusRdX` | `BusWB` | **I** | 写回脏数据并失效 |

### 1.5 基于目录的可扩展缓存一致性与 Intel Core i7 实例（Slides 11–12）

监听协议（Snooping）依赖向系统内所有缓存**广播（Broadcast）**一致性消息来查询其他缓存状态，因此受限于总线广播带宽，扩展性差且互连拓扑受限。

**目录协议（Directory-Based Coherence）**的核心思想是避免广播，将每个缓存行在全系统中的共享状态集中记录在一处数据结构——**目录（Directory）**中：
- 每个缓存行对应的目录表项记录了该行在所有缓存中的驻留状态（例如位向量 + 脏/共享标记）；
- 缓存按需查询目录，仅在“需要知道（need-to-know）”的缓存之间发送**点对点（Point-to-Point）消息**；
- 目录取代共享总线成为**一致性串行化点（Serialization Mechanism）**，依然严格维护 SWMR 与写串行化两大不变量。

**实例：Intel Core i7 CPU 的目录一致性架构（Slide 12）**：
- 4 个核心（`Core 0`–`Core 3`）各自拥有私有 L1 数据缓存与私有 L2 缓存，通过**环形互连（Ring Interconnect，而非总线）**连接到分体式**共享 L3 缓存**（每核对应一个 L3 Bank）；
- 由于 L3 采用**包容性（Inclusive）策略**，任何驻留在私有 L2 中的缓存行都必然同时驻留在 L3 中，因此 **L3 直接充当所有 L3 缓存行的集中式目录与串行化点**；
- L3 目录为每行维护持有该行的 L2 缓存列表（目录维度：$P = 4$ 核，$M = \text{L3 缓存行总数}$），发生写升级或缺失时仅向实际持有该行的 L2 发送点对点失效/探测消息，而无需向全部 L2 广播。

---

## 二、缓存一致性对程序员的性能启示（Slides 13–20）

### 2.1 多处理器通信开销与 AMAT 退化（Slide 14）

通信时间是并行程序最核心的开销之一，在共享内存多处理器上直接表现为**访存延迟的显著增加**：
- 在统一内存访问（UMA）系统中，一致性失效导致额外的跨核或主存访问，缓存缺失率显著高于单处理器；
- 在非统一内存访问（NUMA）系统中，访问远端节点内存会产生极高的额外延迟——哪怕仅有极小百分比（不到 1%）的访存落入远端 DRAM，也可能对整体运行时间造成决定性影响。

平均访存时间（Average Memory Access Time, AMAT）定义为各级存储访问频率与延迟的加权和：

$$\text{AMAT} = \sum_{i=0}^{n} \text{访问频率}_i \times \text{访问延迟}_i$$

由于多处理器环境下的寄存器分配压力、更高的 L1/L2 缺失率、跨核一致性传输以及 NUMA 远端访问，通常满足：

$$\text{AMAT}_{\text{Multiprocessor}} > \text{AMAT}_{\text{Uniprocessor}}$$

下表列出了 **Intel Core i7 Xeon 5500 系列**不同数据来源的近似访存延迟（讲义实测参考值）：

| 数据来源层级 | 近似延迟 | 说明 |
| :--- | :--- | :--- |
| **L1 缓存命中** | ~4 周期 | 核心内最快访问 |
| **L2 缓存命中** | ~10 周期 | 私有二级缓存 |
| **L3 缓存命中（未共享行）** | ~40 周期 | 共享三级缓存，无跨核探测开销 |
| **L3 缓存命中（另一核心处于 S 态）** | ~65 周期 | 需经过目录/环网一致性核查 |
| **L3 缓存命中（另一核心处于 M 态，远端脏行）** | ~75 周期 | 需从远端核心 L1/L2 转发脏数据 |
| **本地 DRAM（Local DRAM）** | ~30 ns（~120 周期） | 本地内存控制器访问 |
| **远端 DRAM（Remote DRAM，跨 NUMA 节点）** | ~100 ns（~400 周期） | 跨 QPI/UPI 互连访问，达 L1 延迟的 100 倍 |

### 2.2 使用系统性能工具诊断缓存瓶颈（Slide 15）

在真实并行调优中，应借助硬件性能计数器工具（如 **Intel VTune Profiler** 的 Memory Access Analysis 与 **Apple Xcode Instruments**）定位 LLC 缺失、Memory Bound 比例、NUMA 远端访问占比、IPC 与分支误预测等指标。

![Slide 15：使用系统性能分析工具优化缓存性能——左侧为 Intel VTune Memory Access Analysis 界面（展示 Loads/Stores、LLC Miss Count、L1/L2/L3/DRAM Bound、NUMA 远端访问占比与平均访存延迟指标），右侧为 Apple Xcode Instruments 采样界面（展示函数调用树中 IPC、分支误预测率与 L2 缓存缺失率）](/assets/images/sync_consistency_s15.png)

### 2.3 伪共享（False Sharing）与代码实测（Slides 16–18）

**问题引入（Slide 16）**：考虑以下为每个线程分配独立局部累加器的写法：

```c
// allocate per-thread variable for local per-thread accumulation
int myPerThreadCounter[NUM_THREADS];
```

尽管每个线程只读写属于自己的 `myPerThreadCounter[tid]`，逻辑上毫无数据共享，但该代码在多核上存在严重的性能隐患。将其改写为按缓存行大小填充（Padding）的结构体后，性能大幅提升：

```c
// allocate per thread variable for local accumulation
struct PerThreadState {
    int myPerThreadCounter;
    char padding[CACHE_LINE_SIZE - sizeof(int)];
};
PerThreadState myPerThreadCounter[NUM_THREADS];
```

#### 伪共享对比实验完整源码（Slide 17）

以下演示程序在 **4 核系统上启动 `num_threads = 8` 个线程**，每个线程高频递增自己的私有计数器：

```c
void* worker(void* arg) {
    volatile int* counter = (int*)arg;
    for (int i = 0; i < MANY_ITERATIONS; i++)
        (*counter)++;
    return NULL;
}

void test1(int num_threads) {
    pthread_t threads[MAX_THREADS];
    int counter[MAX_THREADS];
    for (int i = 0; i < num_threads; i++)
        pthread_create(&threads[i], NULL, &worker, &counter[i]);
    for (int i = 0; i < num_threads; i++)
        pthread_join(threads[i], NULL);
}

struct padded_t {
    int counter;
    char padding[CACHE_LINE_SIZE - sizeof(int)];
};

void test2(int num_threads) {
    pthread_t threads[MAX_THREADS];
    padded_t counter[MAX_THREADS];
    for (int i = 0; i < num_threads; i++)
        pthread_create(&threads[i], NULL, &worker, &(counter[i].counter));
    for (int i = 0; i < num_threads; i++)
        pthread_join(threads[i], NULL);
}
```

**实测执行时间对比（4 核系统，`num_threads = 8`）**：
- `test1`（紧凑整型数组，存在伪共享）：**14.2 秒**
- `test2`（按 `CACHE_LINE_SIZE` 填充隔离，消除伪共享）：**4.7 秒**（加速 **3.02×**）

#### 伪共享的本质（Slide 18）

**伪共享（False Sharing）**是指两个处理器写入的是**完全不同的内存地址**，但这些地址恰好映射到**同一个缓存行（Cache Line）**中。由于硬件一致性协议以整个缓存行（例如 64 字节，大于单个 4 字节 `int`）为粒度维护所有权，该缓存行会在写入处理器之间剧烈“乒乓弹跳（Ping-Pong）”，引发巨量的一致性无效化与回写流量。这其中**不存在任何程序固有的通信（No Inherent Communication）**，完全是由缓存行粒度引发的**人为通信（Artifactual Communication）**。

### 2.4 缓存行大小对缺失率构成的影响（Slide 19）

缓存行大小的选择存在经典权衡：增大缓存行能利用空间局部性显著降低**冷缺失（Cold Miss）**、**容量/冲突缺失（Capacity/Conflict）**以及部分**真共享缺失（True Sharing）**；但行尺寸过大时，不同线程的独立变量更容易落入同一行，导致**伪共享缺失（False Sharing）**急剧恶化。

下图展示了 Culler、Singh 和 Gupta 在 **1 MB 缓存**模拟环境下，四个典型并行应用（Barnes-Hut、Radiosity、Ocean Sim、Radix Sort）在缓存行尺寸从 **8 B 增至 256 B** 时的缺失率分解（由于纵轴尺度差异显著，分为左图 0–0.6% 与右图 0–12% 绘制）：

![Slide 19：1 MB 缓存下缓存行大小（8、16、32、64、128、256 字节）对四类应用缺失率构成的影响——左图 Barnes-Hut 与 Radiosity（纵轴 0–0.6%），右图 Ocean Sim 与 Radix Sort（纵轴 0–12%），堆叠分解为 Cold、Capacity/Conflict、True sharing、False sharing 与 Upgrade 缺失（图源：Culler, Singh, and Gupta）](/assets/images/sync_consistency_s19.png)

从图中可清晰观察到两类典型行为：
- **Ocean Sim**：网格访问具有极强的连续空间局部性，随着缓存行从 8 B 增大至 256 B，总缺失率单调下降。
- **Radix Sort**：当行尺寸从 8 B 增至 64 B 时，冷缺失与真共享缺失大幅下降，总缺失率在 **64 B** 处达到极小值（约 2.1%）；但继续增大至 128 B 和 256 B 时，**伪共享（False Sharing）**急剧膨胀，总缺失率反弹至近 5%。

### 2.5 缓存一致性小结（Slide 20）

- 缓存一致性问题的根源在于：单一共享地址空间的编程抽象并非由单一物理存储体实现，数据为了性能被分布并复制到各处理器的本地缓存中。
- 监听协议（Snooping）的核心机制是在发生可能影响一致性的缓存操作时向所有缓存控制器广播通知；其扩展性受限于全系统广播能力，因此大规模系统转向**目录协议（Directory）**。
- 硬件架构师的挑战在于最小化一致性协议开销；软件开发者的挑战在于警惕一致性协议引入的人为通信（例如伪共享）。

---

## 三、内存一致性模型（Slides 21–60）

### 3.1 共享内存行为与一致性 vs 内存一致性（Slides 21–26）

直觉上，程序员期望每次读操作（Load）都返回“最新写入的值”，但多核并行执行中“何为最新（What is latest）”必须分两个层面严格界定：
- **缓存一致性（Coherence）**：仅约束**单个内存地址**上的读写观测行为。所有处理器必须就地址 `X` 的读写全局顺序达成一致（能将涉及 `X` 的全部操作排在一条时间线上，且各核观测均与该时间线相符）。其目标是**让并行计算机的存储系统表现得如同不存在缓存一样**——一个根本没有缓存的系统不需要缓存一致性。
- **内存一致性（Consistency）**：定义**所有不同内存地址之间**读写的表观可见顺序（即一个线程执行的多个内存操作以何种顺序对其他线程可见）。一致性仅靠 Coherence 无法确定，因为 Coherence 只保证对 `X` 的写操作最终会传播到其他核，而不规定它相对于其他地址 `Y` 的读写何时可见。**无论系统是否存在缓存，都必须明确规定内存一致性模型**。

内存一致性模型直接决定两方面权衡：
1. **可编程性（Programmability）**：程序员如何推理多线程共享内存程序的合法执行结果；
2. **性能（Performance）**：制约硬件与编译器能否通过**重排内存操作（Reordering Memory Operations）**来隐藏访存延迟。

**谁需要深入理解内存一致性（Slide 23）？**
- 需要实现同步库（锁、屏障、信号量等）的工程师；
- 从事操作系统内核或设备驱动开发的人员；
- 设计与实现**无锁（Lock-Free）数据结构**的开发者。

**核心摘要（TL;DR，Slide 26）**：多处理器会以反直觉且奇特的方式重排内存操作；这种重排对性能至关重要；普通应用程序员很少直接遭遇它（因为被同步库屏蔽），但系统级（OS 与编译器）开发者无时无刻不在面对它。

### 3.2 四类内存操作定序约束与 Happens-Before 分析（Slides 27–29）

单个线程的程序代码定义了其加载（Load）和存储（Store）指令的**程序序（Program Order）**。针对访问不同地址 `X` 与 `Y` 的相邻操作，共有**四类内存操作定序约束**：

1. **$W_X \to R_Y$**：对 `X` 的写操作必须在程序序中后续对 `Y` 的读操作之前提交（即读 `Y` 发生时，写 `X` 的结果已全局可见）；
2. **$R_X \to R_Y$**：对 `X` 的读操作必须在后续对 `Y` 的读操作之前提交；
3. **$R_X \to W_Y$**：对 `X` 的读操作必须在后续对 `Y` 的写操作之前提交；
4. **$W_X \to W_Y$**：对 `X` 的写操作必须在后续对 `Y` 的写操作之前提交。

#### 多处理器执行示例与 Happens-Before 图（Slides 28–29）

考虑如下程序（初始状态 `A = B = 0`）：

```text
Initially A = B = 0

Proc 0              Proc 1
(1) A = 1           (3) B = 1
(2) print B         (4) print A
```

向同一输出流连续打印两个数字，可能输出 `"01"`、`"10"`、`"11"` 还是 `"00"`？

- 讲义指出：在符合直觉的顺序一致执行下，程序**不应输出 `"00"` 或 `"10"`**（注：按向共享标准输出顺序打印两个字符计算，先打印的线程若打印出 `1`，意味着另一线程的写操作已经提交，因此后打印的线程必然读到 `1` 而不可能再打印 `0`，故仅 `"01"` 与 `"11"` 合法；若改为分别存入寄存器 `r1 = B; r2 = A` 后按固定顺序 `(r1, r2)` 检查，则 `(0, 1)`、`(1, 0)`、`(1, 1)` 均合法，仅 `(0, 0)` 非法）。
- **Happens-Before 图判定法**：用有向边表示事件为产生特定输出所必须满足的先后次序（包括单核程序序边与“读到旧值 `0` 必须发生在对应写 `1` 之前”的因果边）。**如果图中存在环路（Cycle），则该结果在数学上不可能发生**——因为环路意味着某个事件必须发生在它自己之前。

### 3.3 顺序一致性（Sequential Consistency, SC）（Slides 30–36）

**顺序一致性（Sequential Consistency, SC）**由 Leslie Lamport 于 1976/1979 年提出（2013 年图灵奖得主），是程序员最自然的期望模型：
- 所有处理器执行的全部内存操作都按**某一个全局串行顺序**生效，宛如所有核心共同直接操作一块单一共享内存；
- 每个线程内部的操作在该全局顺序中严格维持其**程序序**。

从四类定序约束来看，顺序一致存储系统**严格保持全部四类约束**（$W_X \to R_Y$、$R_X \to R_Y$、$R_X \to W_Y$、$W_X \to W_Y$）。与单地址一致性时间线不同，SC 的全局时间线涵盖对**所有不同地址**（如 `X` 与 `Y`）的全部交错读写操作：

`P0 store: X ← 5` $\to$ `P1 store: X ← 10` $\to$ `P0 store: Y ← 1` $\to$ `P1 load: X (10)` $\to$ `P0 load: X (10)` $\to$ `P1 store: Y ← 20`。

**开关模型（Switch Metaphor，Slide 31）**：可将 SC 直观理解为所有处理器按程序序向中央内存发出读写请求，中央内存连接一个单刀多掷开关，每次随机选择一个处理器，将其一条内存操作完整执行到底，然后再切换选择下一个处理器。

#### SC 逐步执行追踪（Slides 32–36）

初始主存 `A = 0, B = 0`，`Processor 0` 执行 `A = 1; r1 = B`，`Processor 1` 执行 `B = 1; r2 = A`。开关逐条执行的一种合法交错如下：
1. 初始状态：主存 `A = 0, B = 0`，已执行列表为空（Slide 32）。
2. 开关选中 P0 执行 `A = 1`：主存更新为 `A = 1, B = 0`（Slide 33）。
3. 开关选中 P1 执行 `B = 1`：主存更新为 `A = 1, B = 1`（Slide 34）。
4. 开关选中 P1 执行 `r2 = A`：读取主存得 `r2 = 1`（Slide 35）。
5. 开关选中 P0 执行 `r1 = B`：读取主存得 `r1 = 1`（Slide 36）。

无论开关如何合法交错，`r1 = 0, r2 = 0` 都绝不可能出现。

### 3.4 松弛内存一致性与写缓冲区优化（Slides 37–43）

严格维持 SC 会带来巨大的性能惩罚：在缓存一致的多处理器系统中，一次写操作往往需要定位数据、广播无效化并等待应答，耗费**数百个时钟周期**（Slide 39）。然而在 `A = 1; r1 = B` 中，两条指令访问的是完全不冲突的不同地址，强迫处理器停顿数百周期等待 `Write A` 全局提交后才发起 `Read B` 会严重浪费硬件性能。

**松弛内存一致性模型（Relaxed Memory Consistency Models）**通过放宽四类定序约束中的部分规则，允许处理器重叠独立的内存访问以隐藏延迟（Slides 37–38）。

#### 硬件优化：写缓冲区（Write Buffer / Store Buffer）（Slides 40–43）

为了隐藏写延迟，几乎所有现代处理器（**Intel x86、ARM、RISC-V**）都在核心与 L1 缓存之间加入了**写缓冲区（Write Buffer / Store Buffer）**：
- 处理器执行写指令（如 `A = 1`）时，只需将地址与新值压入本地私有写缓冲区即可立即继续执行后续指令，由写缓冲区在后台异步写入缓存与主存；
- 每个处理器在执行读操作时会优先查询（转发）**自己的写缓冲区**以保持单线程正确性，但**看不到其他处理器写缓冲区中的未提交数据**。

这彻底改变了多线程内存可见行为（Slide 41）：
- `Proc 0` 将 `A = 1` 放入 `WB0`，随即绕过 `WB0` 直接从内存/缓存读取 `B`，得到 `r1 = 0`；
- `Proc 1` 将 `B = 1` 放入 `WB1`，随即绕过 `WB1` 直接从内存/缓存读取 `A`，得到 `r2 = 0`；
- 因此在启用写缓冲区的系统中，**`r1 = r2 = 0` 可以真实发生**（而在 SC 下不可能）。

#### 写缓冲区性能收益实测（Slide 42）

下图对比了严格顺序一致基准（`Base`：每次仅发射一条访存并停顿至完成）与松弛 $W \to R$ 约束（`W-R`：引入写缓冲区，读可越过未完成写）在三款并行基准测试（MP3D、LU、PTHOR）上的归一化执行时间：

![Slide 42：写缓冲区性能评测——左侧柱状图对比 Base（顺序一致）与 W-R（松弛写到读序）在 MP3D（100→71）、LU（100→95）、PTHOR（100→80）上的归一化执行时间拆解（Busy、Synch、Read、Write）；右侧示意处理器 Reads 直达 Cache 而 Writes 经由 Write Buffer 异步下刷的微架构通路](/assets/images/sync_consistency_s42.png)

可以看到，写缓冲区几乎完全消除了 Write 停顿时间：MP3D 总耗时下降 **29%**（100 → 71），PTHOR 下降 **20%**（100 → 80），LU 下降 **5%**（100 → 95）。正因如此，现代处理器选择放弃严格 SC，转而提供更弱但仍可推理的一致性模型——例如 **TSO（Total Store Order）**（x86 采用的是一种不完全形式化说明的 TSO 变体）。

### 3.5 各类松弛内存一致性模型谱系（Slides 44–49）

#### 1. 允许读越过写：TSO 与 PC（Slides 44–45）

**全存储序（Total Store Ordering, TSO）**与**处理器一致性（Processor Consistency, PC）**均**仅松弛 $W_X \to R_Y$ 约束**，仍然严格保持 $W_X \to W_Y$（同一线程的多次写按程序序依次提交，不发生写重排）、$R_X \to R_Y$ 与 $R_X \to W_Y$。二者的细微区别在于**写原子性（Write Atomicity）**：
- **TSO**：处理器 `P` 可以在自己对 `A` 的写入尚未被全系统观察到之前，提前读取 `B`（即仅允许处理器将**自己的读**提前到**自己的写**之前）；但**其他处理器**在写 `A` 对全系统可见之前，不能提前读到 `A` 的新值。
- **PC**：允许任意其他处理器在某次对 `A` 的写入尚未被所有处理器一致观察到之前，就先行读到 `A` 的新值（不要求全局统一的写原子性）。

#### 核心概念再澄清（Slide 46）

> - **缓存一致性（Cache Coherency）问题**源于硬件在多个处理器缓存中**复制数据副本**的优化，硬件必须确保这些副本彼此一致。
> - **松弛内存一致性（Relaxed Memory Consistency）问题**源于硬件或编译器对内存操作进行**重排（Reordering）**的优化——它与系统中是否存在缓存毫无关系。

#### 2. 允许写之间重排：PSO（Slides 47–48）

**部分存储序（Partial Store Ordering, PSO）**在松弛 $W_X \to R_Y$ 的基础上，进一步**松弛了 $W_X \to W_Y$**（例如写缓冲区中一条写操作缓存缺失时，允许后续缓存命中的写操作越过它提前提交）。这会导致经典的标志位发布模式失效：

```c
// Thread 1 (on P1)          // Thread 2 (on P2)
A = 1;                       while (flag == 0);
flag = 1;                    print A;
```

在 PSO 下，`P2` 可能先观察到 `flag` 变为 `1`，而此时 `A = 1` 尚未提交，导致 `print A` 打印出旧值 `0`（违背顺序一致性直觉）。

#### 3. 允许全部四类重排：弱序与释放一致性（Slides 48–49）

为了支持更激进的**乱序执行（Out-of-Order Execution）**（单指令流中重排独立指令的 $R_X \to W_Y$ 与 $R_X \to R_Y$），以便尽早发起读、尽可能延后写并重叠多路访存，**弱序（Weak Ordering, WO）**与**释放一致性（Release Consistency, RC）**等模型**松弛了全部四类定序约束**（$W_X \to R_Y, R_X \to R_Y, R_X \to W_Y, W_X \to W_Y$），对普通数据读写不提供任何跨核顺序保证。需注意，上述所有重排在单线程顺序程序上均是完全合法且语义等价的优化。

### 3.6 同步原语与内存屏障（Slides 50–51）

既然内存重排如此难以驾驭，每种松弛架构都提供了显式的**同步原语（Synchronization Primitives）**以在必要处恢复严格定序：
- **内存屏障指令（Memory Fence / Memory Barrier）**：强制屏障之前的所有内存操作全部完成提交后，才允许屏障之后的任何内存操作开始执行。屏障会阻断重排与并行重叠，因此开销较高，但在两次屏障之间的普通读写仍可自由重排以换取性能：

```text
...
[ 可自由重排的读/写操作区间 ]
...
========== MEMORY FENCE ==========
...
[ 可自由重排的读/写操作区间 ]
...
========== MEMORY FENCE ==========
```

- **单地址原子同步原语**：读-改-写指令（Read-Modify-Write, RMW）、比较并交换（Compare-and-Swap, CAS）、事务内存（Transactional Memory）等。

#### 典型处理器架构的屏障支持（Slide 51）

- **Intel x86 / x64（近似 TSO 模型）**：当软件需要超越 TSO 保证的特定顺序时，可使用内联屏障指令：
  - `_mm_lfence`（Load Fence）：等待之前所有加载操作完成；
  - `_mm_sfence`（Store Fence）：等待之前所有存储操作完成；
  - `_mm_mfence`（Memory Fence）：等待之前所有加载与存储操作全部完成（排空写缓冲区，修复 $W \to R$ 重排）。
- **ARM 处理器**：采用非常松弛的弱内存一致性模型（需要显式屏障如 `DMB`/`DSB` 或释放-获取指令 `STLR`/`LDAR`）。

**讲义推荐延伸文献（Slide 51）**：
- Bartosz Milewski，《Who Ordered Memory Fences on an x86?》：`http://bartoszmilewski.com/2008/11/05/who-ordered-memory-fences-on-an-x86/`
- ARM 官方编程参考，《Barrier Litmus Tests and Cookbook》：`http://infocenter.arm.com/help/topic/com.arm.doc.genc007826/Barrier_Litmus_Tests_and_Cookbook_A08.pdf`
- 剑桥大学 Peter Sewell 弱内存模型论文索引：`http://www.cl.cam.ac.uk/~pes20/weakmemory/`

### 3.7 数据竞争、同步程序与语言级内存模型（Slides 52–60）

#### 冲突访问与数据竞争（Slides 52–53）

此前展示的所有出现反直觉重排结果的程序都有一个共同特征：它们都包含**数据竞争（Data Race）**。
- **冲突数据访问（Conflicting Data Accesses）**：不同处理器发出的两次内存访问，访问**同一个内存地址**，且**至少其中一次是写操作**。
- **未同步程序（Unsynchronized Program）**：程序中存在未被同步操作（如屏障、Release/Acquire 原语、Barrier 等）定序的冲突访问。未同步程序包含数据竞争，其输出结果取决于处理器的相对执行速度（非确定性结果）。

#### 同步程序与“无数据竞争即顺序一致”（Slides 54–55）

- **同步程序（Synchronized Programs）**是不含数据竞争（Data-Race-Free, DRF）的程序。
- **核心结论**：**无数据竞争的同步程序，即便运行在非 SC 的松弛硬件系统上，也能保证产生与严格顺序一致（SC）完全等价的结果**。原因在于所有共享访问均已被同步原语隔开并建立先后序，同步操作内部强制恢复了所需的顺序约束，因此临界区内部独立访存的重排对其他线程不可见。
- **工程哲学（为常见情况优化）**：绝大多数内存访问并不存在跨核冲突，硬件不应让所有访问都为罕见的冲突支付 SC 的高昂代价；通过将屏障复杂性封装在锁、屏障等同步库中，既保证了软件可编程性，又保留了硬件重排的高性能。

#### 编程语言同样需要内存模型（Slides 56–60）

不仅硬件会重排访存，**编译器优化**同样会重排或合并内存访问。在单线程语义下完全不可见的经典优化（例如循环不变代码外提 Loop-Invariant Code Motion, LICM），在多线程共享变量场景下会对程序员产生直接可观测的语义改变：

![Slide 58：语言级内存模型的必要性——左侧原始代码中 Thread 1 在循环内反复执行 `X = 1; print X`，与并发执行 `X = 0` 的 Thread 2 交错时最多只会在某一次迭代输出单个 `0`（如 `11111011111...`）；右侧编译器将循环不变量 `X = 1` 外提至循环之前后，一旦 Thread 2 执行 `X = 0`，后续所有迭代都会持续输出 `0`（`11111000000...`），证明语言必须向程序员提供关于编译器内存重排的契约](/assets/images/sync_consistency_s58.png)

因此，现代编程语言（**C11、C++11**）以及较早引入规范的语言（**Java 5**）都定义了严格的**语言级内存模型（Language-Level Memory Models）**（Slides 59–60）：
- **SC for DRF（无数据竞争即顺序一致）**：只要程序无数据竞争，编译器就会自动约束优化重排，并根据目标架构（x86/ARM/RISC-V）自动插入必要的硬件同步/屏障指令，保证程序呈现顺序一致语义。
- **对含数据竞争的程序不提供任何保证**：在 C/C++11 中，数据竞争直接导致未定义行为（Undefined Behavior）。工程上应始终使用标准同步库或原子库。
- **总结（Slide 60）**：内存一致性模型是硬件/编译器与应用程序软件之间的契约，定义了允许的内存操作重排集合；尽管借助大量硬件投机资源也能让 SC 获得不错的性能，但采用弱模型并将复杂性封装在面向 DRF 程序的同步库中，是现代并行计算栈的通用工程基石。

---

## 四、同步机制延伸：硬件原子原语、自旋锁、屏障与 C++11 内存序

> 本节紧扣 CS149 并发同步栈，补充支撑上述“同步库封装一致性复杂性”这一核心原则的底层硬件原子原语、自旋锁实现、屏障结构与 C++11 内存序规范，便于与前文的 MESI 协议、伪共享及内存屏障形成完整技术闭环。

### 4.1 硬件原子原语（Atomic Hardware Primitives）

软件互斥锁与无锁算法无法仅靠普通 Load/Store 构造（除非依赖昂贵且易受重排破坏的 Dekker/Peterson 算法），必须依赖处理器 ISA 提供的不可分割**原子读-改-写（RMW）原语**（硬件通常通过在缓存控制器中锁定目标缓存行的 `M` 态所有权，或在执行期间阻断外部 `BusRd`/`BusRdX` 响应来实现原子性）：

#### 1. `test_and_set`（测试并置位）

原子地读取内存地址 `*addr` 的旧值，将其置为 `1`，并返回旧值（对应 x86 `XCHG` / `LOCK BTS`）：

```c
// 硬件保证整个函数体作为单一不可分割操作原子执行
int atomic_test_and_set(volatile int* addr) {
    int old = *addr;
    *addr = 1;
    return old;
}
```

#### 2. `compare_and_swap`（CAS，比较并交换）

原子地检查 `*addr` 是否等于期望值 `expected`，若相等则将其更新为 `desired` 并返回 `true`（或旧值），否则不修改并返回 `false`（对应 x86 `LOCK CMPXCHG`）：

```c
bool atomic_compare_and_swap(volatile int* addr, int expected, int desired) {
    if (*addr == expected) {
        *addr = desired;
        return true;
    }
    return false;
}
```

#### 3. `LL/SC`（Load-Linked / Store-Conditional，链接加载 / 条件存储）

RISC 架构（ARMv7 `LDREX`/`STREX`、ARMv8 `LDXR`/`STXR`、RISC-V `LR`/`SC`、MIPS）常提供一对配对指令替代单条重型 CAS：
- `LL(addr)`：读取 `*addr` 并在硬件独占监视器（Reservation Register / Exclusive Monitor）中标记监听该缓存行；
- `SC(addr, val)`：仅当自 `LL` 以来**没有任何其他核心写入或失效该缓存行**（且未发生上下文切换/异常中断）时，才写入 `val` 并返回成功；否则写入失败，软件循环重试。

```c
// 使用 LL/SC 实现原子加 1（atomic_increment）
void atomic_increment(volatile int* addr) {
    int val;
    do {
        val = LL(addr);
    } while (!SC(addr, val + 1));
}
```

### 4.2 自旋锁演进：从 `TS` 到 `TTS`、指数退避、Ticket 与 MCS 锁

在缓存一致的多核处理器上，不同的自旋锁实现会触发截然不同的总线失效流量：

#### 1. 朴素 Test-and-Set（`TS`）自旋锁

```c
void lock_ts(volatile int* lock) {
    while (atomic_test_and_set(lock) == 1) {
        // 空循环：每次迭代均执行原子写操作！
    }
}

void unlock_ts(volatile int* lock) {
    *lock = 0; // 需具备 release 语义
}
```

由于 `test_and_set` 无论锁是否已被占用都会执行写操作，所有等待核心在自旋期间不断向总线发送 `BusRdX`，互相疯狂失效对方的缓存行，造成严重的互连拥塞。

#### 2. Test-and-Test-and-Set（`TTS`）自旋锁

先在只读循环中本地自旋（缓存行保持在共享态 `S`，零总线流量），直到观察到锁变为 `0` 才发起一次原子 `test_and_set` 竞争：

```c
void lock_tts(volatile int* lock) {
    while (1) {
        while (*lock == 1) { /* 仅在本地 L1 S 态只读自旋 */ }
        if (atomic_test_and_set(lock) == 0)
            return;
    }
}
```

#### 3. 带指数退避的 `TTS` 锁（Exponential Backoff）

在锁释放瞬间，所有在 `S` 态自旋的核心会同时唤醒并蜂拥发起 `BusRdX`（惊群效应）。引入随机指数退避可错开竞争峰值：

```c
void lock_tts_backoff(volatile int* lock) {
    int delay = MIN_DELAY;
    while (1) {
        while (*lock == 1) {}
        if (atomic_test_and_set(lock) == 0)
            return;
        busy_wait(delay);
        delay = (delay * 2 < MAX_DELAY) ? (delay * 2) : MAX_DELAY;
    }
}
```

#### 4. 票据锁（Ticket Lock，保证 FIFO 公平性）

`TS`/`TTS` 无法避免线程饥饿。Ticket Lock 使用原子 `fetch_and_inc` 为每个请求线程分发唯一递增票号，释放时递增当前服务号 `now_serving`：

```c
struct ticket_lock_t {
    volatile int next_ticket;
    volatile int now_serving;
};

void lock_ticket(struct ticket_lock_t* l) {
    int my_ticket = atomic_fetch_and_inc(&l->next_ticket);
    while (l->now_serving != my_ticket) { /* 仍在共享变量 now_serving 上自旋 */ }
}

void unlock_ticket(struct ticket_lock_t* l) {
    l->now_serving++; // 释放时失效所有等待核的 now_serving 副本
}
```

#### 5. MCS 队列锁（Mellor-Crummey & Scott Lock，本地独立缓存行自旋）

为了彻底消除每次释放时对全部等待核心的 $O(P)$ 失效广播，MCS 锁将等待线程组织为显式隐式链表，**每个等待核心仅在自己节点私有的 `locked` 标志位上自旋**，解锁时仅点对点修改直接后继节点的 `locked` 标志（每次锁交接仅需 **$O(1)$ 远端一致性事务**）：

```c
struct mcs_node_t {
    struct mcs_node_t* volatile next;
    volatile int locked;
};

void lock_mcs(struct mcs_node_t* volatile* tail, struct mcs_node_t* my_node) {
    my_node->next = NULL;
    my_node->locked = 1;
    struct mcs_node_t* pred = atomic_exchange(tail, my_node);
    if (pred != NULL) {
        pred->next = my_node;
        while (my_node->locked == 1) { /* 仅在本地私有节点自旋，零远端流量 */ }
    }
}

void unlock_mcs(struct mcs_node_t* volatile* tail, struct mcs_node_t* my_node) {
    if (my_node->next == NULL) {
        if (atomic_compare_and_swap(tail, my_node, NULL))
            return; // 队列无后继者，直接置空尾指针
        while (my_node->next == NULL) {} // 等待后继者完成 pred->next 链接
    }
    my_node->next->locked = 0; // 点对点仅唤醒唯一后继核心
}
```

### 4.3 线程同步屏障（Barriers）

屏障（Barrier）要求全部 $P$ 个参与线程都抵达同步点后，才能共同越过屏障进入下一阶段。

#### 1. 存在重入竞态缺陷的朴素集中式屏障

```c
// 注意：连续两次调用该屏障时会发生死锁/活锁！
struct naive_barrier_t {
    int lock;
    int counter;
};

void barrier_naive(struct naive_barrier_t* b, int P) {
    lock_tts(&b->lock);
    if (b->counter == 0) b->counter = 0; // 省略初始化
    int arrived = ++b->counter;
    unlock_tts(&b->lock);
    if (arrived == P) {
        b->counter = 0; // 最后一个到达者重置计数
    } else {
        while (b->counter != 0) {} // 若快线程立刻进入下一轮屏障将改写 counter，慢线程永不退出！
    }
}
```

#### 2. 感知翻转集中式屏障（Sense-Reversing Centralized Barrier）

为每个线程维护私有布尔变量 `local_sense`，每次通过屏障翻转一次期望感知值，彻底杜绝快线程提前重入导致的竞态：

```c
struct sr_barrier_t {
    int lock;
    volatile int counter;
    volatile int flag;
};

void barrier_sense_reversing(struct sr_barrier_t* b, int P, int* local_sense) {
    *local_sense = !(*local_sense); // 每轮翻转本线程的期望标志
    lock_tts(&b->lock);
    int arrived = ++b->counter;
    if (arrived == P) {
        b->counter = 0;
        unlock_tts(&b->lock);
        b->flag = *local_sense; // 最后一个到达者翻转全局 flag，释放全体线程
    } else {
        unlock_tts(&b->lock);
        while (b->flag != *local_sense) {} // 在全局 flag 的 S 态副本上只读自旋
    }
}
```

#### 3. 组合树屏障（Combining Tree Barrier）

当处理器核数 $P$ 很大时，集中式屏障中对单一 `counter` 的串行争用耗时达 $O(P)$。**组合树屏障**（如 $k$ 叉树）将线程分组在叶节点局部汇合：每个子节点仅当组内 $k$ 个线程全部到达后，才由最后到达者代表该组向上一级父节点汇报，根节点凑齐后再自顶向下广播唤醒。它将单点热点拆散到不同缓存行，把关键路径延迟与争用降至 $O(\log_k P)$。

### 4.4 C++11 原子内存序（`std::memory_order`）

C++11 将上述硬件内存一致性模型抽象为 6 种标准内存序（其中 `consume` 已被现代标准实质弃用，核心工程实践围绕以下 5 种展开）：

| C++11 内存序 | 语义与同步保证 | 对应硬件重排禁止 | 典型工程用途 |
| :--- | :--- | :--- | :--- |
| `memory_order_relaxed` | 仅保证单地址操作原子性与单地址修改序，**无跨地址同步或定序保证** | 无跨地址屏障 | 纯统计计数器、引用计数递增 |
| `memory_order_acquire` | 用于读（Load）或 RMW；该操作**之后**的读写不得重排到其之前 | 禁止 $R \to R$、$R \to W$ 向上越界 | 锁获取（`lock`）、读取发布标志 |
| `memory_order_release` | 用于写（Store）或 RMW；该操作**之前**的读写不得重排到其之后 | 禁止 $R \to W$、$W \to W$ 向下越界 | 锁释放（`unlock`）、发布数据指针/标志 |
| `memory_order_acq_rel` | 用于 RMW 操作，同时具备 Acquire 与 Release 双向屏障语义 | 双向局部屏障 | 引用计数递减、无锁队列节点交换 |
| `memory_order_seq_cst` | 默认最强序：除满足 Acquire/Release 外，所有 `seq_cst` 操作存在唯一全局全序 | 全屏障（含禁止 $W \to R$，x86 需 `MFENCE`/`XCHG`） | Dekker 互斥、强全局顺序要求算法 |

此外，标准库提供 `std::atomic_thread_fence(order)` 用于在不绑定特定原子变量时显式插入独立内存屏障，使高级语言在 x86（TSO）与 ARM（弱序）上都能以最小代价编译出正确的底层同步指令序列。
