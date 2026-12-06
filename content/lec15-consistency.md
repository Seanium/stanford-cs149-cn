本讲完整呈现 Stanford CS149（Fall 2025）第 15 讲**内存连贯性与内存一致性**（Lecture 15: Memory Coherency and Consistency）的全部 60 页讲义内容（Slides 01–60 逐页原图与完整中文译注）。全讲承接[第 14 讲缓存一致性](../lec14-coherence/)的硬件基础，首先浓缩回顾多核**缓存一致性**（Cache Coherence）的问题根源、形式化定义、监听式 **MSI** / **MESI** 状态机与 Intel Core i7 包容性 L3 **目录协议**，并从程序员视角量化分析通信开销对平均访存时间（AMAT）的冲击、系统性能剖析工具、**伪共享**（False Sharing）的乒乓机制与缓存行尺寸权衡；随后全面转入本讲核心专题——**内存一致性**（Memory Consistency），辨析单地址连贯性与跨地址一致性的本质边界，系统阐述程序序与四类访存定序约束、Happens-Before 因果图与 Lamport **顺序一致性**（SC）开关模型；继而深入剖析**写缓冲区**（Write Buffer）隐藏写延迟的微架构优化及其引出的 **TSO**、**PC**、**PSO** 与 **WO** / **RC** 等松弛内存一致性模型谱系；最后阐明硬件**内存屏障**（Fence）与原子原语、**数据竞争**（Data Race）的精确定义、编译器重排优化以及现代编程语言（C11、C++11、Java 5）的 **SC for DRF** 核心契约，为[第 16 讲锁的实现与细粒度同步](../lec16-finegrained/)奠定坚实的内存模型基础。

---

## 一、课程主题与期中考试安排（Slides 01–02）

### Slide 01 · 第 15 讲：内存连贯性与内存一致性

![Slide 01：Lecture 15 课程封面——Memory Coherency and Consistency](/assets/slides/lec15/slide-01.jpg)

- **本讲标题**：Lecture 15：内存连贯性与内存一致性（Memory Coherency and Consistency）。
- **课程信息**：并行计算（Parallel Computing），Stanford CS149, Fall 2025。

---

### Slide 02 · 期中考试安排与考查范围

![Slide 02：期中考试时间、考查范围与考前复习课通知](/assets/slides/lec15/slide-02.jpg)

- **期中考试（Midterm）**：11 月 18 日（周二）18:00–20:00，地点为 Hewlett 200 与 201 教室。
- **停课通知**：11 月 18 日（周二）当天停课（No class on Tuesday, Nov 18th）。
- **考查范围**（Topic Coverage）：
  - 期中考试涵盖直至**缓存一致性**（cache coherence）为止的全部内容，即 **Lectures 1–14**；
  - 完全闭卷（Closed everything）。
- **考前复习课**（Review session，本周五）：
  - 时间：11 月 14 日（周五）16:00–18:00，地点在主四方院（Main Quad）420-040 教室；
  - 课程助教（CAs）将集中讲解练习题。

---

## 二、缓存一致性问题与硬件协议回顾（Slides 03–12）

### Slide 03 · 缓存一致性问题的根源

![Slide 03：缓存一致性问题——四核本地写回缓存复制导致的数值分歧追踪](/assets/slides/lec15/slide-03.jpg)

现代处理器会将主存中的数据复制到各自的本地缓存中，由此产生**缓存一致性问题**（The cache coherence problem）：不同处理器可能对**同一个内存地址**观测到互不相同的数值。

左上架构图展示了四个各自带有私有 `Cache` 的 `Processor`，通过 `Interconnect`（互连网络）连接到存放 `int foo;`（位于地址 `X`）的共享 `Memory`。针对右侧的两个关键提问：

- **这是一个互斥**（mutual exclusion）**问题吗？能否通过在程序中加锁来修复？**
- **不能（NO）！** 这一问题的根源在于硬件将存储在地址 `X` 的数据**复制到了各处理器的本地缓存中**。即使软件层面用锁将各核的读写严格串行化，只要缺乏缓存副本间的一致性维护机制，各核依然会在本地缓存中读到过时数值。

右下角表格追踪了变量 `foo`（地址 `X`）在各处理器本地缓存（`P1 $`、`P2 $`、`P3 $`、`P4 $`）与主存 `mem[X]` 中的数值演变（假设地址 `X` 初始值为 `0`，采用**写回缓存**策略）：

| 步骤 | 处理器动作（Action） | `P1 $` | `P2 $` | `P3 $` | `P4 $` | `mem[X]` | 缓存行为与状态说明 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 0 | 初始状态 | — | — | — | — | `0` | 仅主存保存初始值 `0` |
| 1 | `P1 load X` | `0`（miss） | — | — | — | `0` | P1 缓存缺失，从主存读入 `0`（图中红框标示） |
| 2 | `P2 load X` | `0` | `0`（miss） | — | — | `0` | P2 缓存缺失，从主存读入 `0`（图中红框标示） |
| 3 | `P1 store X`（写入 `1`） | `1` | `0` | — | — | `0` | 写回缓存仅更新 P1 本地副本为 `1`；P2 缓存与主存仍为 `0` |
| 4 | `P3 load X` | `1` | `0` | `0`（miss） | — | `0` | P3 缓存缺失，从主存读回过时值 `0`（图中红框标示） |
| 5 | `P3 store X`（写入 `2`） | `1` | `0` | `2` | — | `0` | P1、P2、P3 分别持有 `1`、`0`、`2` 三个相互矛盾的副本 |
| 6 | `P2 load X` | `1` | `0`（hit） | `2` | — | `0` | P2 本地缓存命中，继续读到过期旧值 `0`（图中红框标示） |
| 7 | `P1 load Y`（假设该加载导致 `X` 被驱逐） | — | `0` | `2` | — | `1` | P1 驱逐脏行 `X` 并将其写回主存，`mem[X]` 变为 `1` |

页面左下角引出核心问题：**我们该如何修复这一问题？**（How could we fix this problem?）

---

### Slide 04 · 缓存一致性的形式化定义

![Slide 04：缓存一致性的形式化定义与地址 X 的操作时间线](/assets/slides/lec15/slide-04.jpg)

一个存储系统被称为**一致的**（Coherent），当且仅当：

并行程序的执行结果满足——对于**每一个单独的内存地址**（for each memory location，图中红字加下划线强调），都存在一个由所有处理器对该地址执行的全部程序操作构成的假想**串行顺序**（hypothetical serial order），该顺序与实际执行结果相容，并且满足：

1. **单处理器序保持**：任意单个处理器发出的内存操作，在该串行顺序中均按照该处理器发出的顺序出现；
2. **读返回最新写入值**：每次读操作返回的值，等于该串行顺序中排在它之前的**最后一次写操作**向该地址写入的值。

右侧时间轴（Chronology of operations on address X）给出了针对单个地址 `X` 的合法操作序列示例：
`P0 write: 5` $\to$ `P1 read (5)` $\to$ `P2 read (5)` $\to$ `P0 read (5)` $\to$ `P1 write: 25` $\to$ `P0 read (25)`。

---

### Slide 05 · MSI 写回无效化协议概览

![Slide 05：MSI 写回无效化协议的核心任务、三种状态与总线事务](/assets/slides/lec15/slide-05.jpg)

**MSI 写回无效化协议**（MSI write-back invalidation protocol）的核心要素如下：

- **协议的两大关键任务**（Key tasks of protocol）：
  - 确保处理器在执行写操作之前获得**独占访问权**（exclusive access）；
  - 在发生缓存缺失时，定位并获取目标缓存行数据的**最新副本**。
- **三种缓存行状态**（Three cache line states）：
  - **Invalid**（`I`，无效态）：含义与单处理器缓存中的无效态相同；
  - **Shared**（`S`，共享态）：缓存行在一个或多个缓存中有效，且主存数据是最新的；
  - **Modified**（`M`，修改态）：缓存行仅在唯一一个缓存中有效（亦称“脏”状态 dirty 或“独占”状态 exclusive）。
- **两类处理器操作**（由本地 CPU 触发）：
  - `PrRd`：处理器读（read）；
  - `PrWr`：处理器写（write）。
- **三类一致性相关的总线事务**（来自远端缓存）：
  - `BusRd`：获取缓存行副本，无修改意图；
  - `BusRdX`：获取缓存行副本，且带有修改意图（Read Exclusive）；
  - `BusWB`：将脏缓存行写回主存（Write-Back）。

---

### Slide 06 · MSI 无效化协议状态转移图

![Slide 06：MSI 无效化协议状态转移机](/assets/slides/lec15/slide-06.jpg)

右侧状态机图中的边标注采用 `A / B` 记号：若缓存控制器观测到事件 `A`，则采取动作 `B`（`--` 表示无总线事务）。其中**绿色实线**表示处理器发起（Processor initiated），**红色虚线**表示总线发起（Bus initiated）。

左侧核心设计要点：

- **读操作以“共享”态获取缓存块**：即便它是全系统中唯一的缓存副本（`I → S` 发出 `BusRd`）；
- **写入之前必须先获得独占所有权**：
  - 发起 `BusRdX` 会令其他所有缓存中的副本失效；
  - 若另一缓存中该行处于 `M` 态，则会触发对方写回（`BusWB`）；
  - 即使写操作在本地 `S` 态命中，仍须发出 `BusRdX` 将其提升至 `M` 态（**升级**，upgrade）。

完整的 MSI 状态转移表如下：

| 当前状态 | 触发事件 | 触发源 | 输出总线事务 | 下一状态 | 协议行为说明 |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **I** | `PrRd` | 处理器（绿实线） | `BusRd` | **S** | 读缺失，即便唯一副本也进入共享态 |
| **I** | `PrWr` | 处理器（绿实线） | `BusRdX` | **M** | 写缺失，广播独占读并使他核副本失效 |
| **S** | `PrRd` | 处理器（绿实线） | `--` | **S** | 共享读本地命中，无总线流量 |
| **S** | `PrWr` | 处理器（绿实线） | `BusRdX` | **M** | 写命中共享态，广播 `BusRdX` 升级为独占修改态 |
| **S** | `BusRd` | 总线（红虚线） | `--` | **S** | 他核读共享，本地保持 `S` |
| **S** | `BusRdX` | 总线（红虚线） | `--` | **I** | 他核请求独占写，本地副本立即失效 |
| **M** | `PrRd` | 处理器（绿实线） | `--` | **M** | 独占读命中 |
| **M** | `PrWr` | 处理器（绿实线） | `--` | **M** | 独占写命中，直接修改本地脏行 |
| **M** | `BusRd` | 总线（红虚线） | `BusWB` | **S** | 响应远端读请求，写回脏数据并降级为 `S` |
| **M** | `BusRdX` | 总线（红虚线） | `BusWB` | **I** | 响应远端独占写，写回脏数据并使本地失效 |

> 底部脚注提示：请牢记，系统中的**所有缓存控制器都在独立运行这套完全相同的逻辑**，共同维护全局缓存一致性。

---

### Slide 07 · MSI 缓存一致性执行追踪示例

![Slide 07：MSI 协议下三个处理器读写共享变量 x 的执行追踪表](/assets/slides/lec15/slide-07.jpg)

下表完整呈现了三核系统（P1、P2、P3）在 MSI 协议下依次访问共享变量 `x` 的缓存行状态迁移、总线事务与数据来源（原表中**蓝色**标示发起操作核心的新状态，**红色**标示因总线监听而被降级或失效的核心状态）：

| 处理器动作（Proc Action） | `P1 $-state` | `P2 $-state` | `P3 $-state` | 总线事务（Bus Trans） | 数据来源（Data from） |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `P1 read x` | **S**（蓝） | `--` | `--` | `BusRd` | Memory |
| `P3 read x` | S | `--` | **S**（蓝） | `BusRd` | Memory |
| `P3 write x` | **I**（红） | `--` | **M**（蓝） | `BusRdX` | Memory |
| `P1 read x` | **S**（蓝） | `--` | **S**（红） | `BusRd` | **P3 缓存**（`P3 $`） |
| `P1 read x` | S | `--` | S | （无，本地命中） | **P1 缓存**（`P1 $`） |
| `P2 write x` | **I**（红） | **M**（蓝） | **I**（红） | `BusRdX` | Memory |

表格下方的三条总结与思考：

- 这是一种**单写多读协议**（Single writer, multiple reader protocol）；
- **为什么需要从 Modified 迁移到 Shared 状态**（Why do you need Modified to Shared）？因为当某核写入后另一核只需读取该数据时，允许写者降级为 `S` 态并与读者共同持有只读副本，可避免将写者缓存行直接驱逐失效、引发后续不必要的重新加载；
- **跨核通信会增加访存延迟**（Communication increases memory latency），例如第 4 步中 P1 读取 `x` 必须经由总线从 `P3 $` 获取最新脏数据。

---

### Slide 08 · MSI 如何满足缓存一致性两大不变量

![Slide 08：MSI 满足 SWMR 不变量与数据值不变量的机制及地址 x 时间轴](/assets/slides/lec15/slide-08.jpg)

1. **单写多读不变量**（Single-Writer, Multiple-Read, SWMR Invariant）：
   - 任意时刻**只能有一个缓存**处于 `M` 态，其余所有缓存都会收到失效消息；
   - 多个缓存可以同时处于只读的 `S` 态。
2. **数据值不变量 / 写串行化**（Data-Value Invariant / write serialization）：
   - 当总线上出现 `BusRd` 或 `BusRdX` 时，最新数据由处于 `M` 态的缓存提供；
   - 共享总线对系统内所有事务进行全局串行化（Bus serializes all transactions）。

底部时间轴（`Address x` 随 `time` 演进）展示了任意单一地址在时间维度上被严格划分为互不重叠的“独占读写期”与“多核只读期”：
`Read-Write (P0)` $\to$ `Read-Only (P0, P1, P2)` $\to$ `Read-Write (P1)` $\to$ `Read-Only (P0, P1)`。

---

### Slide 09 · MESI 无效化协议与引入 E 态的动机

![Slide 09：MESI 无效化协议的动机与独占干净态 E](/assets/slides/lec15/slide-09.jpg)

MSI 协议在处理最常见的一种访存模式——**先读取一个地址，随后向该地址写入**——时，需要耗费**两次互连总线事务**：

- **事务 1**：发起 `BusRd`，将状态从 `I` 迁移到 `S`；
- **事务 2**：发起 `BusRdX`，将状态从 `S` 迁移到 `M`。

**即便应用程序完全不存在任何线程间共享**，这种低效依然会发生。（页面右上角配有一张梅西球衣照片并幽默标注：**MESI, not Messi!**）

**解决方案**：新增状态 **E**（exclusive clean，**独占干净态**）：

- 缓存行尚未被修改，但**只有当前这一个缓存持有该行的副本**；
- 将**独占性**（exclusivity）与**行所有权 / 脏状态**（line ownership）解耦——由于该行并非脏行，主存中的副本仍然是有效数据；
- 从 `E` 态升级到 `M` 态（`E → M`）**不需要发起任何总线事务**（静默本地升级）。

---

### Slide 10 · MESI 状态转移图

![Slide 10：MESI 协议完整状态转移图](/assets/slides/lec15/slide-10.jpg)

状态转移图展示了 `M (Modified)`、`E (Exclusive)`、`S (Shared)`、`I (Invalid)` 四态间的全部迁移（图中左侧实线为本地处理器请求，其中红棕色实线标示由 `E` 态引入的关键路径 `I → E` 与 `E → M`；右侧红色虚线为总线监听事务）：

| 当前状态 | 触发事件 | 输出总线事务 | 下一状态 | 转移语义说明 |
| :---: | :--- | :--- | :---: | :--- |
| **I** | `PrRd`（无其他缓存拉高 shared 信号线） | `BusRd` | **E** | 全系统仅本核持有，直接进入独占干净态（红棕实线） |
| **I** | `PrRd`（有其他缓存拉高 shared 信号线） | `BusRd` | **S** | 其他核已有副本，进入共享态 |
| **I** | `PrWr` | `BusRdX` | **M** | 写缺失，直接获取独占并修改 |
| **E** | `PrRd` | `--` | **E** | 独占读命中 |
| **E** | `PrWr` | `--` | **M** | **静默升级**，无需总线事务（红棕实线） |
| **E** | `BusRd` | `--` | **S** | 他核读取，降级为共享态 |
| **E** | `BusRdX` | `--` | **I** | 他核独占写，本地直接失效（主存干净，无需 `BusWB`） |
| **S** | `PrRd` | `--` | **S** | 共享读命中 |
| **S** | `PrWr` | `BusRdX` | **M** | 广播失效他核副本，升级为独占脏态 |
| **S** | `BusRd` | `--` | **S** | 他核读共享，保持 `S` |
| **S** | `BusRdX` | `--` | **I** | 他核独占写，本地失效 |
| **M** | `PrRd` / `PrWr` | `--` | **M** | 本地读写直接命中 |
| **M** | `BusRd` | `BusWB` | **S** | 写回脏行并降级为共享态 |
| **M** | `BusRdX` | `BusWB` | **I** | 写回脏行并失效本地副本 |

---

### Slide 11 · 基于目录的可扩展缓存一致性

![Slide 11：基于目录的可扩展缓存一致性方案](/assets/slides/lec15/slide-11.jpg)

- 监听（Snooping）方案必须向所有缓存**广播**一致性消息，以探明某缓存行在其他缓存中的状态：这种方式**不可扩展**，且对互连拓扑限制过严。
- **替代思路**：将缓存行的状态信息集中记录在单一位置——**目录**（directory）中，从而避免全局广播：
  - 每个缓存行对应的目录表项保存了该行在所有缓存中的状态信息；
  - 各缓存按需向目录查询状态；
  - 缓存一致性通过在相关缓存之间按“需要知道”（need-to-know）原则收发**点对点消息**（point-to-point messages）来维持；
  - **目录取代共享总线**，充当一致性串行化机制（coherence serialization mechanism）：
    - 依然必须严格维持两大不变量：**SWMR** 与**写串行化**（Write serialization）。

---

### Slide 12 · Intel Core i7 CPU 中的目录一致性架构

![Slide 12：Intel Core i7 四核环形互连与共享 L3 目录一致性架构](/assets/slides/lec15/slide-12.jpg)

左侧硬件结构图展示了四核 Core i7 架构：底部四个核心（`Core 0`–`Core 3`）各自拥有私有 `L1 Data Cache` 与私有 `L2 Cache`，经由**环形互连**（Ring Interconnect，而非总线）接入顶部的**共享 L3 缓存**（Shared L3 Cache，每核对应一个存储体 Bank）。图中 L3 顶部的两个蓝色目录表项示例直观展示了共享者位向量：左侧 `S  • • ○ ○` 表示该缓存行处于共享态且仅驻留在 **Core 0 与 Core 1** 的 L2 中，右侧 `M  ○ ○ ○ •` 表示该缓存行处于修改态且仅由 **Core 3** 独占持有。

右侧核心要点：

- **L3 充当 L3 中所有缓存行的集中式目录**：
  - 作为全局**串行化点**（Serialization point）；
  - 由于 L3 是**包容性缓存**（inclusive cache），任何驻留在 L2 中的缓存行都必然同时驻留在 L3 中。
- **目录维护包含该行的 L2 缓存列表**：
  - 不再向所有 L2 广播一致性流量，而是**仅向实际持有该缓存行的 L2 发送一致性消息**。
- 架构补充说明与**目录维度**（Directory dimensions）：
  - Core i7 采用环形互连（ring），并非总线；
  - $P = 4$（4 个核心对应的存在位向量长度）；
  - $M = \text{L3 缓存行总数}$（number of L3 cache lines）。

---

## 三、缓存一致性对程序员的性能启示（Slides 13–20）

### Slide 13 · 专题过渡：缓存一致性对程序员的影响

![Slide 13：专题过渡页——Implications of cache coherence to the programmer](/assets/slides/lec15/slide-13.jpg)

- 本页为章节过渡页，正式从硬件一致性协议切入软件开发者视角：**缓存一致性对程序员的性能启示**（Implications of cache coherence to the programmer）。

---

### Slide 14 · 多处理器通信开销、AMAT 与层级访存延迟

![Slide 14：多处理器通信开销、AMAT 公式、访存频次对比图与 Xeon 5500 延迟数据](/assets/slides/lec15/slide-14.jpg)

- **通信时间是一项关键的并行开销**（Communication time is a key parallel overhead）：
  - 在多处理器中直接表现为**访存时间的增长**：$\text{AMAT}_{\text{Multiprocessor}} > \text{AMAT}_{\text{Uniprocessor}}$；
  - 在 **UMA** 系统中体现为额外的主存访问，必须评估相比单处理器而言缓存缺失率的上升幅度；
  - 在 **NUMA** 系统中部分访存具有极高延迟——**哪怕只有不到 1% 的一小部分访存落入远端，也足以造成显著性能损耗**！

**平均访存时间公式**：

$$\text{Average Memory Access Time (AMAT)} = \sum_{0}^{n} \text{frequency of access} \times \text{latency of access}$$

左下角对比图示以**宽度表示各存储层级的访问频率**（Width indicates frequency of access）：

- **单处理器**（Uniprocessor）：呈倒三角形，绝大部分访问集中在寄存器（Register）、L1 缓存与 L2 缓存，极少跌落至主存（Main Memory），无远端（Remote）层级；
- **多处理器**（Multiprocessor）：变为上下贯通的宽梯形——寄存器分配减少（less register allocation）、L1 缓存缺失率更高（higher miss rate）、L2 缓存缺失率更高、主存在 NUMA 中可能发生“缺失”（can "miss" in NUMA），并出现超长延迟的远端访问（Remote, extra long delays）。

右下角给出了 **Intel Core i7 Xeon 5500 系列**各数据来源的近似访存延迟：

| 数据来源（Data Source） | 近似延迟（Approx. Latency） |
| :--- | :--- |
| L1 命中（`L1 hit`） | ~4 cycles |
| L2 命中（`L2 hit`） | ~10 cycles |
| L3 命中，缓存行未共享（`L3 hit, line unshared`） | ~40 cycles |
| L3 命中，缓存行在另一核心中共享（`L3 hit, shared line in another core`） | ~65 cycles |
| L3 命中，缓存行在另一核心中已修改（`L3 hit, modified in another core`） | ~75 cycles remote |
| 本地 DRAM（`Local DRAM`） | ~30 ns（~120 cycles） |
| 远端 DRAM（`Remote DRAM`） | ~100 ns（~400 cycles） |

---

### Slide 15 · 使用系统工具优化缓存性能

![Slide 15：Intel VTune 与 Apple Xcode Instruments 缓存性能剖析界面](/assets/slides/lec15/slide-15.jpg)

借助专业系统性能剖析工具量化定位缓存缺失与带宽瓶颈：

- **Intel VTune**（左图）：展示了 Intel VTune Profiler（原 Intel VTune Amplifier）的**内存访问分析**（Memory Access Analysis for Cache Misses and High Bandwidth Issues）。它基于硬件事件采样（hardware event-based sampling）采集以下关键指标，并将性能事件归因到具体数据结构（memory objects）：
  - `Loads and Stores`（读写指令总数）；
  - `LLC Miss Count`（末级缓存缺失次数，细分为 `Local DRAM Access Count`、`Remote DRAM Access Count`、`Remote Cache Access Count`）；
  - `Memory Bound`（受访存阻塞的周期占比，细分为 `L1 Bound`、`L2 Bound`、`L3 Bound`、`L3 Latency`、`NUMA: % of Remote Accesses` 以及 `DRAM Bound` 下的 `Remote / Local DRAM Ratio`、`Local DRAM`、`Remote DRAM`、`Remote Cache`）；
  - `Average Latency`（平均加载延迟，单位为周期）。
- **Apple Xcode Instruments**（右图）：展示了时间轴性能计数器（`CPU Samples`、`IPC`、`Misprediction %`、`L2 Cache Miss %`、`CPU Usage` 与 `Life Cycle: Foreground - Active`）及函数调用树（`Call Tree`），可直接对比不同内核函数的运行时间占比、IPC 与 L2 缓存缺失率（如图中高亮行 `CameraExampleViewController runModel` 的 L2 缺失率高达 `51.987%`，IPC 骤降至 `0.723`）。

---

### Slide 16 · 由伪共享引发的意外通信

![Slide 16：未填充每线程计数器数组与按缓存行填充结构体的代码对比](/assets/slides/lec15/slide-16.jpg)

**1. 下面这段代码存在什么潜在性能问题？**（What is the potential performance problem with this code?）

```c
// allocate per-thread variable for local per-thread accumulation
int myPerThreadCounter[NUM_THREADS];
```

虽然每个线程逻辑上只累加属于自己的局部元素 `myPerThreadCounter[tid]`，但相邻的 `int` 元素在内存中紧密排列，必然映射到同一个缓存行中，导致多个核心反复争夺同一缓存行的独占所有权。

**2. 为什么下面这段代码可能性能更好？**（Why might this code be more performant?）

```c
// allocate per thread variable for local accumulation
struct PerThreadState {
    int myPerThreadCounter;
    char padding[CACHE_LINE_SIZE - sizeof(int)];
};
PerThreadState myPerThreadCounter[NUM_THREADS];
```

通过在结构体尾部显式填入 `CACHE_LINE_SIZE - sizeof(int)` 字节的 `padding`，使每个线程的计数器独占一个独立缓存行，从而彻底隔离各核之间的缓存行冲突。

---

### Slide 17 · 伪共享性能对比实验演示

![Slide 17：伪共享演示代码及 4 核 8 线程实测耗时对比（14.2 秒 vs 4.7 秒）](/assets/slides/lec15/slide-17.jpg)

所有工作线程执行相同的累加函数，高频更新各自的每线程计数器（threads update a per-thread counter many times）：

```c
void* worker(void* arg) {
    volatile int* counter = (int*)arg;
    for (int i = 0; i < MANY_ITERATIONS; i++)
        (*counter)++;
    return NULL;
}
```

左侧 `test1` 直接使用紧凑的整型数组 `int counter[MAX_THREADS]`，右侧 `test2` 使用按缓存行填充的结构体 `padded_t`：

```c
// 左：存在伪共享的 test1
void test1(int num_threads) {
    pthread_t threads[MAX_THREADS];
    int counter[MAX_THREADS];

    for (int i = 0; i < num_threads; i++)
        pthread_create(&threads[i], NULL, &worker, &counter[i]);
    for (int i = 0; i < num_threads; i++)
        pthread_join(threads[i], NULL);
}

// 右：按缓存行填充消除伪共享的 test2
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

**在 4 核系统上以 `num_threads = 8` 运行的实测执行时间**：

- `test1`（存在伪共享）：**14.2 sec**；
- `test2`（消除伪共享）：**4.7 sec**（性能提升约 **3.0×**）。

---

### Slide 18 · 伪共享的定义与本质

![Slide 18：伪共享定义与横跨 P1、P2 数据边界的同一缓存行示意图](/assets/slides/lec15/slide-18.jpg)

- **定义**：两个处理器写入的是**不同的内存地址**，但这些地址恰好映射到了**同一个缓存行**（the same cache line）。右侧二维网格示意图中，一条竖线将网格元素划分为左侧 `P1` 负责区与右侧 `P2` 负责区，而蓝色方框标出的单个 `Cache line` 横跨了这条划分边界（包含 2 个属于 `P1` 的元素和 2 个属于 `P2` 的元素）。
- **乒乓效应**：该缓存行会在两个执行写入的处理器缓存之间不断“**乒乓弹跳**”（ping-pongs），由一致性协议引发大量跨核通信流量。
- **人为通信本质**：这里并不存在程序算法本身的固有通信（No inherent communication），而是完全由硬件缓存行粒度大于 4 字节变量所带来的**人为通信**（artifactual communication, cachelines > 4B，图中加下划线强调）。
- 在面向缓存一致架构编写并行程序时，伪共享是一个不可忽视的重要性能因素。

---

### Slide 19 · 缓存行大小对缺失率构成的影响

![Slide 19：1 MB 缓存仿真下缓存行大小对四个典型并行应用缺失率构成的影响](/assets/slides/lec15/slide-19.jpg)

上图展示了基于 **1 MB 缓存**的仿真结果（四个典型并行应用，缓存行大小从 `8 B` 递增至 `256 B`；图源：Culler, Singh, and Gupta）。堆叠柱状图将总缺失率（`Miss Rate %`）自下而上分解为五类：**Cold**（冷缺失，黑）、**Capacity/Conflict**（容量/冲突缺失，深灰）、**True sharing**（真共享缺失，中灰）、**False sharing**（伪共享缺失，浅灰）与 **Upgrade**（权限升级缺失，白）。

> 底部注释：由于不同应用的纵轴量级差异巨大，讲义将结果拆分为两张图绘制——左图纵轴范围为 `0–0.6%`，右图纵轴范围为 `0–12%`。

- **Barnes-Hut**（左图）：缓存行从 `8 B` 增至 `64 B` 时，真共享缺失减小，总缺失率由约 `0.07%` 降至 `0.035%` 附近；继续增大至 `128 B` 和 `256 B` 时，**伪共享缺失上升**，使总缺失率略有回升。
- **Radiosity**（左图）：缓存行从 `8 B` 增至 `64 B` 时，冷缺失与真共享缺失显著降低（总缺失率由约 `0.21%` 降至 `0.12%`）；超过 `64 B` 后，不断增长的**伪共享缺失**抵消了空间局部性收益，总缺失率趋于平稳。
- **Ocean Sim**（右图）：具备极强空间局部性且几乎无伪共享，随着缓存行从 `8 B` 增至 `256 B`，容量/冲突与真共享缺失持续减少，总缺失率从约 `2.5%` 单调下降至约 `0.55%`。
- **Radix Sort**（右图）：呈现鲜明的 U 型权衡曲线——从 `8 B`（约 `10.2%`）增至 `64 B`（约 `2.1%`），冷缺失与真共享缺失大幅缩减；但一旦增大至 `128 B`（约 `3.5%`）和 `256 B`（约 `5.0%`），**伪共享缺失急剧膨胀**并占据总缺失率的绝大部分。

---

### Slide 20 · 缓存一致性小结

![Slide 20：缓存一致性核心概念与扩展性总结](/assets/slides/lec15/slide-20.jpg)

- **问题本质**：缓存一致性问题之所以存在，是因为“单一共享地址空间”的抽象并未由单一存储单元来实现：
  - 物理存储分散在主存与各个处理器的本地缓存之中；
  - 出于性能考虑，数据被复制到各处理器的本地缓存中。
- **监听式缓存一致性的核心思想**：每当发生可能影响一致性的缓存操作时，缓存控制器就向系统中**所有其他缓存控制器广播通知**：
  - **硬件架构师的挑战**：最小化一致性实现本身的开销；
  - **软件开发者的挑战**：警惕由一致性协议引发的人为通信（例如**伪共享**）。
- **扩展性限制与目录演进**：监听方案的可扩展性受限于向所有缓存广播一致性消息的能力，因此大规模多核系统需要借助**基于目录**（directory-based）的方法来扩展缓存一致性。

---

## 四、内存一致性基础与顺序一致性（Slides 21–36）

### Slide 21 · 专题封面：内存一致性

![Slide 21：专题过渡页——Lecture 15: Memory Consistency](/assets/slides/lec15/slide-21.jpg)

- 本讲由此正式进入第二大核心专题：**Lecture 15：内存一致性**（Memory Consistency）。

---

### Slide 22 · 共享内存行为：究竟什么是“最新值”？

![Slide 22：共享内存行为——Coherence 与 Consistency 对可编程性和性能的双重影响](/assets/slides/lec15/slide-22.jpg)

直觉告诉我们，读操作（loads）应当返回“最新写入的值”，但究竟**什么是最新**（What is latest）？

- **连贯性 / 缓存一致性**（Coherence）：仅针对**单个内存地址**；
- **内存一致性**（Consistency）：规定**所有内存地址**的表观定序——即一个线程执行的内存操作按照何种顺序对其他线程变得可见。

内存一致性直接影响以下两个维度：

- **可编程性**（Programmability）：程序员如何推理程序行为，以及多线程程序在共享内存上执行时允许出现哪些合法结果；
- **性能**（Performance）：限制或允许硬件与软件（编译器）采用哪些优化手段——尤其是**重排内存操作以隐藏访存延迟**。

---

### Slide 23 · 谁应当关心内存一致性？

![Slide 23：必须深入关注内存一致性的三类开发者](/assets/slides/lec15/slide-23.jpg)

以下人群必须高度重视内存一致性：

- 任何想要实现**同步库**（synchronization library）的人；
- 未来可能从事操作系统**内核**（kernel）或**驱动程序**（driver）开发工作的人；
- 试图实现**无锁数据结构**（lock-free data structures）的人（底部脚注：无锁数据结构是后续讲座的主题，详见[第 16 讲](../lec16-finegrained/)）。

---

### Slide 24 · 缓存一致性 vs. 内存一致性

![Slide 24：Memory coherence 与 Memory consistency 的精确定义对比及地址 X 时间线](/assets/slides/lec15/slide-24.jpg)

- **缓存一致性**（Memory coherence，图中红字标出）定义了针对**同一个内存地址**（same memory location，加下划线强调）的读写操作必须满足的观测行为要求：
  - 所有处理器必须就地址 `X` 上的读写顺序达成一致；
  - 换言之，可以把涉及 `X` 的全部操作排在一条时间线上，使得所有处理器的观测结果都与该时间线相符（如右侧时间线 `Observed chronology of operations on address X` 所示：`P0 write: 5` $\to$ `P1 read (5)` $\to$ `P2 write: 10` $\to$ `P2 write: 11` $\to$ `P1 read (11)`）。
- **内存一致性**（Memory consistency，图中红字标出）定义了（由其他处理器观测到的）针对**不同内存地址**（different locations，加下划线强调）的读写行为：
  - 缓存一致性仅保证对地址 `X` 的写操作**最终会**（will eventually）传播到其他处理器；
  - 内存一致性则规定对 `X` 的写操作在**何时**（when）传播到其他处理器——即它相对于其他地址上的读写操作之间的先后关系。

---

### Slide 25 · 再辨析：用“是否存在缓存”直观区分二者

![Slide 25：从“是否存在缓存”的视角直观辨析 Coherence 与 Consistency](/assets/slides/lec15/slide-25.jpg)

换一种更直观的说法再次重申二者的区别：

- **缓存一致性**（Cache coherence）的目标，是确保并行计算机中的存储系统表现得**就好像缓存不存在一样**——正如单处理器系统中的存储系统表现得如同没有缓存一样。
  - 一个根本没有缓存的系统，完全不需要缓存一致性。
- **内存一致性**（Memory consistency）定义了并行系统中对**不同地址**执行 Load 与 Store 所被允许的行为：
  - 无论系统中是否存在缓存，内存所允许的行为都必须被明确规定——而这正是**内存一致性模型**（memory consistency model）的职责。

---

### Slide 26 · 内存一致性核心摘要（TL;DR）

![Slide 26：内存一致性 TL;DR 四句核心要点](/assets/slides/lec15/slide-26.jpg)

太长不看版（TL;DR）：

- 多处理器会以反直觉且奇特的方式**重排内存操作**（reorder memory operations）；
- 这种行为对追求高性能而言是**必需的**；
- 应用程序员极少直接目睹这种行为；
- 系统级开发者（**操作系统与编译器**开发者）则无时无刻不在面对它。

---

### Slide 27 · 程序序与四类内存操作定序约束

![Slide 27：程序序与四类跨地址访存定序约束（WX→RY、RX→RY、RX→WY、WX→WY）](/assets/slides/lec15/slide-27.jpg)

一个程序定义了一串 Load 与 Store 序列，即这些加载与存储操作的**程序序**（program order）。针对不同地址 `X` 与 `Y`，共有**四类内存操作定序约束**：

- **$W_X \to R_Y$**：对 `X` 的写操作必须在后续对 `Y` 的读操作之前提交（commit）*；
- **$R_X \to R_Y$**：对 `X` 的读操作必须在后续对 `Y` 的读操作之前提交；
- **$R_X \to W_Y$**：对 `X` 的读操作必须在后续对 `Y` 的写操作之前提交；
- **$W_X \to W_Y$**：对 `X` 的写操作必须在后续对 `Y` 的写操作之前提交。

> * 底部澄清注释（To clarify）：“写必须在后续读之前提交”是指——当程序序中一个写操作位于一个读操作之前时，到该读操作发生之时，该写操作必须已经提交（即其写入结果已经可见）。

---

### Slide 28 · 多处理器并发执行示例

![Slide 28：双处理器并发读写 A 与 B 的输出可能性问题](/assets/slides/lec15/slide-28.jpg)

假设初始状态满足 `Initially A = B = 0`，两个处理器并发执行以下程序：

```text
Proc 0              Proc 1
(1) A = 1           (3) B = 1
(2) print B         (4) print A
```

**思考问题**：该程序可能打印出哪些结果（What can be printed?）？

- `"01"`？
- `"10"`？
- `"11"`？
- `"00"`？

---

### Slide 29 · 不应出现的执行顺序与 Happens-Before 图

![Slide 29：用 Happens-Before 因果图与环路证明不可能的输出结果](/assets/slides/lec15/slide-29.jpg)

对于上述程序（`Initially A = B = 0`）：

- 程序**不应该打印出 `"00"` 或 `"10"`**（注：此处两条 `print` 依次向同一输出流打印两个数字；若第一个打印出的数字是 `1`，无论是 `(2)` 先打印出 `B = 1` 还是 `(4)` 先打印出 `A = 1`，由于两个写操作均位于同核打印之前、且先打印者早于后打印者，后一个打印必然读到 `1`，故 `"10"` 同样不会出现；图中四条红色箭头演示了为什么 `"00"` 不可能出现）。
- **Happens-Before 图**（先行发生图）展示了为了得到某个特定结果，各事件之间必须满足的执行先后顺序。
- **如果图中存在环路（cycle），则该结果是不可能的**——因为环路意味着**某个事件必须发生在它自己之前**（an event must happen before itself）！

图中针对打印 `"00"` 所绘制的四条红色有向边构成了一个闭合环路：

1. `(1) A = 1` $\to$ `(2) print B`（Proc 0 程序序，左侧红弧线）；
2. `(2) print B` $\to$ `(3) B = 1`（若 `(2)` 打印 `0`，则必须发生在 `B = 1` 之前，左下方指向右上方红斜线）；
3. `(3) B = 1` $\to$ `(4) print A`（Proc 1 程序序，右侧红弧线）；
4. `(4) print A` $\to$ `(1) A = 1`（若 `(4)` 打印 `0`，则必须发生在 `A = 1` 之前，右下方指向左上方红斜线）。

闭环 `(1) → (2) → (3) → (4) → (1)` 产生逻辑矛盾，从而严格证明在直觉顺序语义下 `"00"` 绝不可能出现。

---

### Slide 30 · 程序员应当期待什么：顺序一致性（SC）

![Slide 30：Lamport 顺序一致性定义与跨地址 X、Y 的全局时间线](/assets/slides/lec15/slide-30.jpg)

**顺序一致性**（Sequential Consistency, SC）：

- 由 **Leslie Lamport** 于 **1976 年**提出（2013 年图灵奖得主）；
- 所有操作都按照**某一个串行顺序**（some sequential order）执行：
  - 就好像所有处理器都在操作**一块单一的共享内存**（a single shared memory）；
- **每个线程自身的操作**都严格按照其**程序序**（program order）发生。

一个**顺序一致**（sequentially consistent）的存储系统必须维持**全部四类内存操作定序约束**：$W_X \to R_Y$、$R_X \to R_Y$、$R_X \to W_Y$、$W_X \to W_Y$。

右侧图示（There is a chronology of **all memory operations** that is consistent with observed values）展示了包含**不同地址 `X` 与 `Y`** 的全局统一时间线（红字特别提醒：`Note, now timeline lists operations to addresses X and Y`）：
`P0 store: X ← 5` $\to$ `P1 store: X ← 10` $\to$ `P0 store: Y ← 1` $\to$ `P1 load: X` $\to$ `P0 load: X` $\to$ `P1 store: Y ← 20`。

---

### Slide 31 · 顺序一致性的“开关”隐喻

![Slide 31：顺序一致性的中央开关隐喻示意图](/assets/slides/lec15/slide-31.jpg)

- 所有处理器（`Processor 0`–`Processor 3`）都严格按照程序序依次发出 Load 与 Store 操作；
- 中央内存（`Memory`）通过一个旋转开关**随机选择一个处理器**（图中箭头指向 `Processor 2`），将其一条内存操作**执行至完全结束**（to completion），然后再随机选择另一个处理器，如此循环往复。

---

### Slide 32 · 顺序一致性执行示例：初始状态

![Slide 32：顺序一致性分步追踪初始状态（Memory 中 A=0, B=0）](/assets/slides/lec15/slide-32.jpg)

接下来通过 5 页动画逐步演示双核在 SC 开关模型下的执行过程。本页为**初始状态**：

- **Processor 0**（绿色块）待执行指令：`A = 1`、`r1 = B`；
- **Processor 1**（蓝色块）待执行指令：`B = 1`、`r2 = A`；
- **Memory**（浅红块）初始值：`A = 0`、`B = 0`；
- **Executed**（已执行序列）：为空；中央“开关”（`"switch" running one instruction at a time`）尚未接入任一处理器。

---

### Slide 33 · 顺序一致性执行示例：第 1 步（P0 执行 `A = 1`）

![Slide 33：顺序一致性分步追踪第 1 步——开关选中 Processor 0 执行 A=1](/assets/slides/lec15/slide-33.jpg)

- 开关指向 **Processor 0**，取出其第一条指令 `A = 1` 并原子执行至完成；
- **Memory** 更新为：`A = 1, B = 0`；
- **Executed** 记录第 1 条已执行指令（绿色）：`A = 1`。

---

### Slide 34 · 顺序一致性执行示例：第 2 步（P1 执行 `B = 1`）

![Slide 34：顺序一致性分步追踪第 2 步——开关选中 Processor 1 执行 B=1](/assets/slides/lec15/slide-34.jpg)

- 开关切换至 **Processor 1**，取出其第一条指令 `B = 1` 并完整执行；
- **Memory** 更新为：`A = 1, B = 1`；
- **Executed** 序列追加第 2 条指令（蓝色）：`A = 1` $\to$ `B = 1`。

---

### Slide 35 · 顺序一致性执行示例：第 3 步（P1 执行 `r2 = A`）

![Slide 35：顺序一致性分步追踪第 3 步——开关继续选中 Processor 1 执行 r2=A(1)](/assets/slides/lec15/slide-35.jpg)

- 开关继续停留在 **Processor 1**，执行其下一条指令 `r2 = A`；
- 从 **Memory** 读出 `A = 1`，存入寄存器 `r2`；
- **Executed** 序列追加第 3 条指令（蓝色）：`A = 1` $\to$ `B = 1` $\to$ `r2 = A (1)`。

---

### Slide 36 · 顺序一致性执行示例：第 4 步（P0 执行 `r1 = B`）

![Slide 36：顺序一致性分步追踪第 4 步——开关切回 Processor 0 执行 R1=B(1)](/assets/slides/lec15/slide-36.jpg)

- 开关切回 **Processor 0**，执行其剩余指令 `r1 = B`；
- 从 **Memory** 读出 `B = 1`，存入寄存器 `r1`（图中 `Executed` 栏写作 `R1 = B (1)`）；
- 最终全局串行执行序列：`A = 1` $\to$ `B = 1` $\to$ `r2 = A (1)` $\to$ `R1 = B (1)`。可见在开关模型约束下，绝无可能同时读得 `r1 = 0` 且 `r2 = 0`。

---

## 五、松弛内存一致性、写缓冲区与模型谱系（Slides 37–49）

### Slide 37 · 松弛内存操作定序约束

![Slide 37：松弛内存一致性模型允许违背部分定序约束](/assets/slides/lec15/slide-37.jpg)

- 一个**顺序一致**的存储系统维持全部四类内存操作定序约束：$W_X \to R_Y$、$R_X \to R_Y$、$R_X \to W_Y$、$W_X \to W_Y$；
- **松弛内存一致性模型**（Relaxed memory consistency models）允许放宽（违背）其中的特定定序约束。

---

### Slide 38 · 松弛一致性的动机：隐藏访存延迟

![Slide 38：通过重叠独立的 Write A 与 Read B 隐藏访存延迟](/assets/slides/lec15/slide-38.jpg)

我们为什么要放宽内存定序要求？

- **为了获取更高的性能**（To gain performance）；
- 具体而言，是为了**隐藏访存延迟**（hiding memory latency）：当两个内存访问操作相互独立时，允许它们与其他操作**重叠执行**（overlap）；
- 请谨记：在缓存一致系统中，一次访存操作涉及的工作远不只是简单地从主存读数据——还包括定位最新副本、发送一致性失效消息、等待确认应答等高耗时步骤。

页面下方的两条时间轴对比（`vs.`）直观展示了延迟隐藏效果：左侧串行执行，必须等黑箭头的 `Write A` 彻底完成后才开始蓝箭头的 `Read B`；右侧允许重叠，`Read B` 在 `Write A` 尚未结束时即启动，大幅缩短总体完成时间。

---

### Slide 39 · 严格顺序一致性的性能瓶颈

![Slide 39：SC 迫使互不冲突的 r1=B 等待耗时数百周期的 A=1 完成](/assets/slides/lec15/slide-39.jpg)

回到先前的开关示意图，图中用两个灰色标注气泡直指严格 SC 的性能痛点：

- 指向 `Processor 0` 的 `A = 1` 与 `r1 = B`：**这两条指令互不冲突——完全没有必要等第一条执行完毕再启动第二条！**（These two instructions don’t conflict—there’s no need to wait for the first one to finish!）
- 指向通往 `Memory` 的写路径：**写操作耗时极长：往往需要数百个时钟周期**（Writing takes a long time: 100s of cycles）。

---

### Slide 40 · 微架构优化：写缓冲区（Write Buffer）

![Slide 40：引入处理器私有写缓冲区微架构](/assets/slides/lec15/slide-40.jpg)

为了不让处理器干等耗时数百周期的写操作，硬件在每个处理器下方增加了一个私有**写缓冲区**（Write Buffer）：

- 如图所示，`Processor 0` 执行 `A = 1` 后，该写操作立即被记入 `Executed` 并暂存于 `Processor 0` 自己的 `Write Buffer`（`A = 1`），此时共享 `Memory` 中仍然保持 `A = 0, B = 0`；处理器无需停顿，可紧接着发射后续读指令 `r1 = B`。
- 右下角关键说明：**每个处理器都会从自己的写缓冲区中读取数据并向其中写入数据**（Each processor reads from and writes to own write buffer，即本地存储转发，但其他处理器看不见本核写缓冲区中的内容）。

---

### Slide 41 · 写缓冲区改变了多线程内存行为

![Slide 41：双核均带私有写缓冲区时 Litmus Test 能否产生 r1=r2=0](/assets/slides/lec15/slide-41.jpg)

当 `Processor 0` 和 `Processor 1` 各自配备私有 `Write Buffer` 并共享底层 `Memory`（`A = 0, B = 0`）时，重新考察这段程序：

```text
Initially A = B = 0

Proc 0              Proc 1
(1) A = 1           (3) B = 1
(2) r1 = B          (4) r2 = A
```

**能否观测到 `r1 = r2 = 0`？**（Can `r1 = r2 = 0`?）

- **SC**：**不能（No）**。
- **Write buffers**：原页留白作为课堂讨论，答案是**可以（Yes）**！具体过程为：`Proc 0` 将 `A = 1` 放入自己的写缓冲区后立即读取 `B`，因为本地写缓冲区不含 `B`，遂从主存读得 `r1 = 0`；同时 `Proc 1` 将 `B = 1` 放入自己的写缓冲区后立即读取 `A`，从主存读得 `r2 = 0`。

---

### Slide 42 · 写缓冲区性能实测

![Slide 42：Base（SC）与 W-R（写缓冲区松弛 W→R）在 MP3D、LU、PTHOR 上的归一化执行时间对比](/assets/slides/lec15/slide-42.jpg)

左侧柱状图对比了三个并行基准应用（**MP3D**、**LU**、**PTHOR**）的归一化执行时间（`Normalized Execution Time`），各柱条自下而上分解为 `Busy`（绿）、`Synch`（黑）、`Read`（橙）与 `Write`（灰）四部分；右侧结构图展示了 `Processor 1` 的读路径（`Reads`）直达 `Cache`，而写路径（`Writes`）先经由 `Write Buffer` 队列再异步刷入 `Cache`：

- **Base**：顺序一致执行。处理器每次仅发射一条内存操作，并停顿等待其彻底完成（各基准均归一化为 `100`）；
- **W-R**：放宽 $W \to R$ 定序约束——图中灰色的 `Write` 停顿时间几乎完全消失（**写延迟几乎被完全隐藏**，write latency almost fully hidden）：
  - **MP3D**：从 `100` 降至 **`71`**（耗时缩减近 29%）；
  - **LU**：从 `100` 降至 **`95`**；
  - **PTHOR**：从 `100` 降至 **`80`**（耗时缩减 20%）。

---

### Slide 43 · 写缓冲区的普及与 TSO 模型的诞生

![Slide 43：现代主流处理器全面采用写缓冲区及 TSO 模型引入](/assets/slides/lec15/slide-43.jpg)

- **显著的性能提升**（Performance improvement）使得**每一款现代处理器都在使用写缓冲区**：
  - 涵盖 **Intel x86、ARM、RISC-V** 等全部主流架构。
- **因此需要一个更弱的内存一致性模型**：
  - **TSO**：**全存储序**（Total Store Order）；
  - 相比 SC 推理起来稍微复杂一些；
  - **Intel x86** 实现的是一种未完全形式化规范的 TSO 形式（an incompletely specified form of TSO）。

---

### Slide 44 · 允许读越过写：TSO 与 PC

![Slide 44：划去 WX→RY 约束的 TSO 与 PC 模型](/assets/slides/lec15/slide-44.jpg)

在四类内存操作定序约束中，红线划去第一项 $W_X \to R_Y$，保留其余三项：

- ~~$W_X \to R_Y$：写必须在后续读之前完成~~（**放宽**）
- $R_X \to R_Y$：读必须在后续读之前完成
- $R_X \to W_Y$：读必须在后续写之前完成
- $W_X \to W_Y$：写必须在后续写之前完成

这一松弛允许处理器隐藏写操作的延迟（如右下角对比框图所示，`Read B` 无需等待 `Write A` 结束即可提前并发执行），对应两大经典模型：

- **全存储序**（Total Store Ordering, TSO）；
- **处理器一致性**（Processor Consistency, PC）。

---

### Slide 45 · TSO 与 PC 的语义差异

![Slide 45：TSO 与 PC 在其他处理器可见性及写原子性上的差异](/assets/slides/lec15/slide-45.jpg)

- **全存储序**（Total store ordering, TSO）：
  - 处理器 `P` 可以在它对 `A` 的写操作被所有处理器看到之前，先行读取 `B`（即**处理器可以将自己的读操作前移到自己的写操作之前**）；
  - 但是，在对 `A` 的写操作被**所有处理器**（all processors，图中加下划线强调）一致观测到之前，其他处理器的读操作不能返回 `A` 的新值（保证全局写原子性）。
- **处理器一致性**（Processor consistency, PC）：
  - 在对 `A` 的写操作被所有处理器观测到之前，**任意处理器**都可能先读到 `A` 的新值（放宽了全局写原子性）。
- **共同约束**：在 TSO 与 PC 中，**仅有 $W_X \to R_Y$ 顺序被放宽**；$W_X \to W_Y$ 约束依然严格保持——同一线程发出的多个写操作不会被重排，它们仍按程序序生效。

---

### Slide 46 · 核心概念再澄清（务必彻底掌握）

![Slide 46：澄清 Cache Coherency 与 Relaxed Memory Consistency 分别源自不同硬件优化](/assets/slides/lec15/slide-46.jpg)

**重要澄清**（Clarification — make sure you get this!）：

- **缓存一致性**（cache coherency）问题的存在，源于硬件实现了**在多个处理器缓存中复制数据副本**的优化，这些副本必须保持一致；
- **松弛内存一致性**（relaxed memory consistency）问题的产生，源于**对内存操作进行重排**（reordering memory operations）的优化。**内存一致性与系统中是否存在缓存毫无关系。**

---

### Slide 47 · 允许写之间重排：部分存储序（PSO）

![Slide 47：同时划去 WX→RY 与 WX→WY 的部分存储序 PSO 与标志位发布示例](/assets/slides/lec15/slide-47.jpg)

在四类内存操作定序约束中，红线同时划去 $W_X \to R_Y$ 与 $W_X \to W_Y$，仅保留 $R_X \to R_Y$ 与 $R_X \to W_Y$：

- ~~$W_X \to R_Y$：写必须在后续读之前完成~~
- $R_X \to R_Y$：读必须在后续读之前完成
- $R_X \to W_Y$：读必须在后续写之前完成
- ~~$W_X \to W_Y$：写必须在后续写之前完成~~

这就是**部分存储序**（Partial Store Ordering, PSO）：

- 在如下“程序 1”（标志位发布模式）上，PSO 的执行结果可能不再符合顺序一致性——**`P2` 可能在观测到 `A` 的变化之前，先观测到 `flag` 的变化**，从而打印出旧值 `0`：

```c
// Thread 1 (on P1)              // Thread 2 (on P2)
A = 1;                           while (flag == 0);
flag = 1;                        print A;
```

---

### Slide 48 · 允许更激进内存重排的微架构动机

![Slide 48：写缓冲区乱序合并与超标量乱序执行对重排的硬件动机](/assets/slides/lec15/slide-48.jpg)

为什么允许更激进的内存操作重排是有价值的？

- **$W_X \to W_Y$**：处理器可能会在写缓冲区内部重排写操作（例如前一个写发生缓存缺失而阻塞，后一个写恰好缓存命中，允许命中写先行提交）；
- **$R_X \to W_Y$ 与 $R_X \to R_Y$**：处理器可能在指令流中重排相互独立的指令，即现代超标量 CPU 普遍采用的**乱序执行**（out-of-order execution）。

> 核心提示：请记住，只要程序由**单一指令流**（单线程）组成，上述所有重排都是完全合法、不改变程序语义的优化。

---

### Slide 49 · 允许全部四类重排：弱序（WO）与释放一致性（RC）

![Slide 49：四类定序约束全部划去的弱序与释放一致性模型](/assets/slides/lec15/slide-49.jpg)

将四类内存操作定序约束全部用红线划去（~~$W_X \to R_Y$~~、~~$R_X \to R_Y$~~、~~$R_X \to W_Y$~~、~~$W_X \to W_Y$~~）：

- **对普通数据上的操作不提供任何跨核定序保证**（No guarantees about operations on data!）：一切均可被重排；
- **核心动机是追求极致性能**：
  - 在存储系统中同时重叠多个读操作与写操作；
  - 尽可能早地执行读操作、尽可能晚地执行写操作，以最大限度隐藏访存延迟。
- **典型模型示例**：
  - **弱序**（Weak ordering, WO）；
  - **释放一致性**（Release Consistency, RC）。

---

## 六、同步原语、数据竞争与语言级内存模型（Slides 50–60）

### Slide 50 · 同步原语力挽狂澜：内存屏障与单地址原子操作

![Slide 50：内存屏障阻断访存重排与单地址同步原语](/assets/slides/lec15/slide-50.jpg)

- 内存重排听起来宛如一场噩梦（事实也确实如此！）。
- 每一种处理器架构都提供了**同步原语**（synchronization primitives），用于按需收紧内存定序约束：
  - **屏障指令**（Fence / memory barrier）可以阻止内存重排，但执行开销高昂：
    - 屏障之前的所有内存操作必须全部完成，屏障之后的任何内存操作才能开始；
  - **其他同步原语**（针对单个地址，per address）：
    - 读-改-写（read-modify-write）/ 比较并交换（compare-and-swap）、事务内存（transactional memory）等。

右侧执行剖面示意了 `MEMORY FENCE` 如何将可自由重排的普通读写划分区段：

```text
reorderable reads
and writes here
...
MEMORY FENCE
...
reorderable reads
and writes here
...
MEMORY FENCE
```

---

### Slide 51 · 实践示例：在松弛模型中表达同步（x86/x64 与 ARM）

![Slide 51：Intel x86/x64 内存屏障指令、ARM 弱序模型与权威参考资料](/assets/slides/lec15/slide-51.jpg)

- **Intel x86/x64**（近似全存储序 TSO 模型）：
  - 当软件需要某种 TSO 模型本身不保证的特定指令定序时，提供以下同步屏障原语：
    - `mm_lfence`（“load fence”：等待此前所有加载操作完成）；
    - `mm_sfence`（“store fence”：等待此前所有存储操作完成）；
    - `mm_mfence`（“mem fence”：等待此前所有内存操作完成）。
- **ARM 处理器**：采用非常松弛的一致性模型（very relaxed consistency model）。

**讲义推荐延伸阅读**：

- 一篇讲解 x86 内存屏障作用的精彩博文：http://bartoszmilewski.com/2008/11/05/who-ordered-memory-fences-on-an-x86/
- ARM 程序员参考手册中的经典屏障石蕊测试与指南：http://infocenter.arm.com/help/topic/com.arm.doc.genc007826/Barrier_Litmus_Tests_and_Cookbook_A08.pdf
- 剑桥大学（Peter Sewell）整理的弱内存模型学术论文列表：http://www.cl.cam.ac.uk/~pes20/weakmemory/

---

### Slide 52 · 症结所在：数据竞争（Data Races）

![Slide 52：前述所有反直觉示例均包含数据竞争](/assets/slides/lec15/slide-52.jpg)

迄今为止展示的每一个出现反直觉结果的示例，都包含一个**数据竞争**（data race）：

- 对**同一个内存地址**的两次访问；
- 其中**至少有一次是写操作**；
- 两次访问之间**没有被同步操作定序**。

---

### Slide 53 · 冲突数据访问与未同步程序

![Slide 53：冲突数据访问的定义与未同步程序的非确定性](/assets/slides/lec15/slide-53.jpg)

- **冲突数据访问**（Conflicting data accesses）：不同处理器发起的两次内存访问构成冲突，当且仅当：
  - 它们访问**同一个内存地址**；
  - 且**至少其中一次是写操作**。
- **未同步程序**（Unsynchronized program）：
  - 冲突访问之间未通过同步操作（如 fence 屏障、具有 release/acquire 语义的操作、线程 barrier 等）建立先后顺序；
  - 未同步程序包含**数据竞争**：程序的输出结果取决于各处理器的相对执行速度，从而产生**非确定性的程序结果**（non-deterministic program results）。

---

### Slide 54 · 同步程序：无数据竞争即享顺序一致性

![Slide 54：无数据竞争的同步程序在非 SC 硬件上亦可获得 SC 结果](/assets/slides/lec15/slide-54.jpg)

- **同步程序在非 SC 系统上也能产生 SC 结果**（Synchronized programs yield SC results on non-SC systems）：
  - 同步程序是**无数据竞争的**（data-race-free, DRF）。
- **只要不存在数据竞争，底层的重排行为就无关紧要**：
  - 所有冲突访问都已由同步操作定序，而同步操作强制恢复了顺序一致性。
- **工程实践**：在真实项目中，你接触到的绝大多数并行程序都是经过良好同步的（借助同步库中实现的锁、屏障等原语），而不是像前文教学示例那样通过随意的裸读写（ad-hoc reads/writes）操作共享变量。

---

### Slide 55 · 松弛内存一致性小结

![Slide 55：松弛内存一致性的性能动机、软件代价与工程抽象总结](/assets/slides/lec15/slide-55.jpg)

- **核心动机**：通过允许重排内存操作（顺序一致性禁止重排）来换取更高的执行性能。
- **代价在于软件复杂性**：程序员或编译器必须在必要位置正确插入同步，以确保某些特定操作之间的先后顺序：
  - 但在实践中，这些复杂性被封装在同步库内部，向上提供直观的原语如 `lock`/`unlock`、`barrier`（以及更底层的 `fence`）；
  - **面向常见情况优化**（Optimize for the common case）：绝大多数内存访问并不存在跨核冲突，因此不应设计一个让所有访问都按“处处冲突”付出高昂代价的系统。
- **模型差异本质**：不同的松弛一致性模型，区别就在于它们各自**忽略了哪些内存定序约束**。

---

### Slide 56 · 编程语言同样需要内存模型：编译器重排示例

![Slide 56：编译器将循环内的 X=1 外提到循环外的优化变换](/assets/slides/lec15/slide-56.jpg)

不仅硬件会重排访存，**编译器**（compiler）也会在优化过程中重排内存读写！图中红色 `compiler` 箭头展示了编译器对 `Thread 1` 执行**循环不变代码外提**（LICM）优化，将循环体内的 `X = 1` 提到循环外部并合并掉先前的死存储 `X = 0`：

```text
// 优化前（Thread 1）                // 编译器优化后（Thread 1）
X = 0                                X = 1
for i=0 to 100:        ==compiler==> for i=0 to 100:
    X = 1                                print X
    print X
```

---

### Slide 57 · 单线程场景：编译器优化对程序员不可见

![Slide 57：单线程执行下优化前后均输出 11111111111...，优化不可见](/assets/slides/lec15/slide-57.jpg)

- 顶部方框标注：**优化对程序员不可见**（Optimization **not** visible to programmer）。
- 当程序中仅存在 `Thread 1` 单线程时，左边的原始代码与右边经编译器外提优化后的代码都会稳定输出完全一致的绿色序列 `11111111111...`，程序员无法察觉编译器所做的代码变换。

---

### Slide 58 · 多线程场景：编译器优化显露无遗

![Slide 58：多线程引入 Thread 2 执行 X=0 后，外提优化导致持续打印 0 的异常输出](/assets/slides/lec15/slide-58.jpg)

- 顶部方框标注：**优化对程序员清晰可见**（Optimization **is** visible to programmer）。
- 现在并发加入 `Thread 2` 执行 `X = 0`（共享变量 `X`）：
  - **左侧未优化代码**：正常情况下可能输出 `11111111111...`（绿）；即便 `Thread 2` 在某次循环的 `X = 1` 与 `print X` 之间插队写入 `X = 0`，也只会导致那一次迭代打印 `0`，下一次迭代又会重新写入 `X = 1`，输出为 `11111011111...`（红）；
  - **右侧编译器优化后代码**：一旦 `Thread 2` 在循环中途执行 `X = 0`，由于 `Thread 1` 的循环体内已不再包含 `X = 1`，后续全部迭代都会持续打印 `0`，输出变为 `11111000000...`（红）！
- 底部方框结论：**编程语言必须向程序员提供一份明确契约，规定编译器将如何重排内存操作（例如禁止对共享内存操作进行违背契约的重排）**（Provide a contract to programmers about how their memory operations will be reordered by the compiler e.g. no reordering of shared memory operations）。

---

### Slide 59 · 语言级内存模型：SC for DRF

![Slide 59：C11、C++11 与 Java 5 的语言级 SC for DRF 保证](/assets/slides/lec15/slide-59.jpg)

- 现代语言（**C11、C++11**）以及稍早规范化的语言（**Java 5**）都为**无数据竞争程序保证了顺序一致性**（“SC for DRF”）：
  - 编译器会自动插入必要的硬件同步指令，以适配底层目标处理器的内存一致性模型。
- **如果你的程序包含数据竞争，语言不提供任何保证！**（No guarantees if your program contains data races!）
  - 背后的工程直觉是：绝大多数程序员本来就会把存在数据竞争（racy）的程序视为有 Bug 的错误程序。
- **黄金实践建议**：**请使用同步库！**（Use a synchronization library!）

---

### Slide 60 · 内存一致性模型全讲总结

![Slide 60：内存一致性模型全讲核心总结](/assets/slides/lec15/slide-60.jpg)

- **核心定义**：内存一致性模型定义了**硬件与编译器**被允许对内存操作执行哪些重排；
- **系统契约**：它是硬件或编译器与上层应用软件之间的一份正式**契约**（contract）；
- **弱模型是否是良好性能的必要条件？**
  - 投入多得多的硬件资源（如大规模投机执行与冲突回滚机制）也可以让 SC 跑出不错的性能（SC can perform well with many more resources）；
- **复杂性隐藏**：内存模型的底层细节可以完全隐藏在**同步库**内部：
  - 其前提是上层应用程序保持**无数据竞争**（data race free, DRF）。

---

## 七、全讲知识对照：一致性模型谱系与系统契约总览

为便于将全讲 60 页内容串联成完整的体系框架，下面从“问题根源”与“定序模型谱系”两个维度做精炼对照。

### 7.1 缓存一致性 vs. 内存一致性速查对照

| 对比维度 | 缓存一致性（Cache Coherence） | 内存一致性（Memory Consistency） |
| :--- | :--- | :--- |
| **作用范围** | **单个内存地址**（例如地址 `X`） | **多个不同内存地址**（例如 `X` 与 `Y` 的相对顺序） |
| **硬件诱因** | 硬件在多个核的本地缓存中**复制数据副本** | 硬件（写缓冲区、乱序执行）与编译器**重排内存操作** |
| **无缓存时是否存在** | 不存在（无缓存即无副本分歧） | **依然存在**（只要存在跨地址访存重排就需要定义） |
| **核心保证** | 保证写操作**最终**传播到所有核，且全核认同单地址串行序 | 规定写操作**何时**相对于其他地址的读写变得可见 |
| **典型硬件机制** | 监听协议（MSI / MESI）、目录协议（Core i7 L3 目录） | 写缓冲区、内存屏障（`lfence`/`sfence`/`mfence`）、原子原语 |

### 7.2 内存一致性模型定序约束谱系

| 模型名称 | $W_X \to R_Y$ | $R_X \to R_Y$ | $R_X \to W_Y$ | $W_X \to W_Y$ | 全局写原子性 | 典型特征 / 代表架构 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **SC**（顺序一致性） | 保持 | 保持 | 保持 | 保持 | 是 | 中央开关隐喻；无写缓冲区重排 |
| **TSO**（全存储序） | **松弛** | 保持 | 保持 | 保持 | 是 | FIFO 写缓冲区；Intel x86/x64 近似采用 |
| **PC**（处理器一致性） | **松弛** | 保持 | 保持 | 保持 | **否** | 允许其他核在全局可见前读到新值 |
| **PSO**（部分存储序） | **松弛** | 保持 | 保持 | **松弛** | 视实现 | 允许写缓冲区内写重排，破坏无屏障标志位发布 |
| **WO / RC**（弱序 / 释放一致性） | **松弛** | **松弛** | **松弛** | **松弛** | 视实现 | 允许激进乱序与访存重叠；ARM / RISC-V 等弱序架构 |

依托 **SC for DRF** 语言契约，普通并行应用开发者只需通过标准同步库消除数据竞争即可按直觉的 SC 模型推理程序；而底层的锁实现、原子原语与无锁数据结构工程实践，将在下一讲[第 16 讲锁的实现与细粒度同步](../lec16-finegrained/)中继续展开。
