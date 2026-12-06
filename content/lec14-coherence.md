本讲系统阐述多处理器共享地址空间架构中的**缓存一致性**（Cache Coherence）问题及其硬件协议实现（对应 Stanford CS149 Fall 2025 Lecture 14，共 45 页讲义）。讲义首先通过 Intel Core i7 裸片面积、局部性访存示例、缓存行结构与写策略以及 Intel Skylake 多级缓存层次夯实单核缓存基础；随后剖析多核私有写回缓存复制数据副本所导致的过期读与写冲突异常，指出软件加锁无法解决数据复制引发的一致性问题，并给出一致性的形式化定义与两大硬件不变量（单写多读 SWMR 与数据值不变量）；继而系统推导共享缓存方案、基于总线广播监听（Snooping）的写直达无效化协议与写回 **MSI**、**MESI** 状态机（并延伸介绍 **MOESI**），对比以 Intel Core i7 包容式共享 L3 为代表的**基于目录**（Directory-based）的点对点可扩展一致性架构；最后回到程序员视角，量化剖析一致性通信对平均访存时间（AMAT）的影响、Intel VTune 内存剖析方法、**伪共享**（False Sharing）的机理与实测优化，以及缓存行大小在空间局部性与伪共享之间的经典权衡。

---

## 一、课程概览与单核缓存基础回顾（Slides 01–08）

### Slide 01 · 第 14 讲：缓存一致性

![Slide 01：第 14 讲 缓存一致性封面](/assets/slides/lec14/slide-01.jpg)

- **课程标题**：第 14 讲——缓存一致性（Lecture 14: Cache Coherence）。
- **课程信息**：并行计算（Parallel Computing），Stanford CS149, Fall 2025。

---

### Slide 02 · 本讲核心主题

![Slide 02：本讲核心主题](/assets/slides/lec14/slide-02.jpg)

本讲围绕**缓存一致性**（Cache Coherence）展开以下两大核心主题（Today’s Themes）：

- **内存一致性问题**（Memory coherence problem）：为何在由全局主存与各核本地缓存共同实现共享地址空间时，不同处理器会对同一内存地址观测到不同数值。
- **缓存一致性协议**（Cache coherence protocols）：硬件缓存控制器如何通过协议协作，维持所有处理器对共享内存视图的一致性。

---

### Slide 03 · Intel Core i7：片上缓存占据超过 30% 的裸片面积

![Slide 03：Intel Core i7-3960X 处理器裸片结构图与缓存面积占比](/assets/slides/lec14/slide-03.jpg)

幻灯片展示了 **Intel Core i7-3960X 处理器裸片细节图**（Intel® Core™ i7-3960X Processor Die Detail），直观呈现现代多核 CPU 的硅片面积分配：

- **裸片物理布局**：
  - 顶部为 **队列、非核心与 I/O**（Queue, Uncore & I/O）模块；
  - 底部为 **内存控制器**（Memory Controller）；
  - 正中央的大片规整 SRAM 阵列为 **共享三级缓存**（Shared L3 Cache）；
  - 共享 L3 的左右两侧对称排布着 6 个启用中的 **处理器核心**（Core，左右各 3 个，底部另有 2 块未标注的屏蔽核心区），每个核心内部还集成有私有 L1/L2 缓存。
- **核心数据结论**：**超过 30% 的芯片裸片面积用于缓存**（30+% of the die area is cache）。如此高比例的晶体管预算表明，理解缓存行为及其多核一致性机制是并行系统性能与正确性的基石。

---

### Slide 04 · 回顾：缓存示例 1（空间局部性与时间局部性）

![Slide 04：缓存示例 1——空间局部性与时间局部性](/assets/slides/lec14/slide-04.jpg)

通过第一个基础单核缓存示例回顾缓存工作原理与局部性概念（注：原幻灯片标题有拼写笔误 `Rewview:Cache example 1`，意为 Review: Cache example 1）：

- **主存中的 16 字节数组**（Array of 16 bytes in memory，按 4 字节对齐分为 4 条用颜色区分的缓存行）：
  - **Line `0x0`**（红框）：地址 `0x0`=16、`0x1`=255、`0x2`=14、`0x3`=0；
  - **Line `0x4`**（蓝框）：地址 `0x4`=0、`0x5`=0、`0x6`=6、`0x7`=0；
  - **Line `0x8`**（绿框）：地址 `0x8`=32、`0x9`=48、`0xA`=255、`0xB`=255；
  - **Line `0xC`**（紫框）：地址 `0xC`=255、`0xD`=0、`0xE`=0、`0xF`=0。
- **缓存硬件假设**（Assume）：
  - 缓存总容量为 $8\text{ bytes}$（Total cache capacity of 8 bytes）；
  - 缓存行大小为 $4\text{ bytes}$（Cache with 4-byte cache lines），因此缓存最多同时容纳 **2 条缓存行**（Line0 与 Line 1）；
  - 采用 **最近最少使用**（Least recently used, LRU）替换策略。

随时间推移（time）的访存动作与加载完成后的缓存状态（图中每条缓存行内以 4 个圆点代表该行装载的 4 个字节）：

| 访问地址（Address accessed） | 缓存动作（Cache action） | 缓存状态（加载完成后）：Line0 / Line 1 |
| :---: | :--- | :--- |
| `0x0` | “冷缺失”（“cold miss”），加载行 `0x0` | `0x0` / 空 |
| `0x1` | 命中（hit） | `0x0` / 空 |
| `0x2` | 命中（hit） | `0x0` / 空 |
| `0x3` | 命中（hit） | `0x0` / 空 |
| `0x2` | 命中（hit） | `0x0` / 空 |
| `0x1` | 命中（hit） | `0x0` / 空 |
| `0x4` | “冷缺失”（“cold miss”），加载行 `0x4` | `0x0` / `0x4` |
| `0x1` | 命中（hit） | `0x0` / `0x4` |

幻灯片右下方灰色总结框指出，该访问序列中包含两种形式的“**数据局部性**”（data locality）：

- **空间局部性**（Spatial locality）：将整条缓存行的数据加载进缓存，相当于“预加载”（preloads）了后续访问**同一缓存行内不同地址**（different addresses）所需的数据，从而带来缓存命中（例如加载 `0x0` 后，`0x1`、`0x2`、`0x3` 均直接命中）。
- **时间局部性**（Temporal locality）：对**同一地址**（same address）的重复访问直接命中缓存（例如再次访问 `0x2` 与 `0x1`）。

---

### Slide 05 · 回顾：缓存示例 2（LRU 驱逐与容量缺失）

![Slide 05：缓存示例 2——LRU 替换与容量缺失](/assets/slides/lec14/slide-05.jpg)

在与示例 1 完全相同的主存数组（16 字节、`0x0`–`0xF`，划分为 `Line 0x0`、`Line 0x4`、`Line 0x8`、`Line 0xC`）与缓存假设（总容量 $8\text{ bytes}$、$4\text{ bytes}$ 缓存行、仅容 2 行、LRU 替换策略）下，考察顺序遍历全部 16 字节后折返再次读取 `0x0` 的完整过程：

| 访问地址（Address accessed） | 缓存动作（Cache action） | 缓存状态（加载完成后）：Line0 / Line 1 |
| :---: | :--- | :--- |
| `0x0` | “冷缺失”（“cold miss”），加载行 `0x0` | `0x0` / 空 |
| `0x1` | 命中（hit） | `0x0` / 空 |
| `0x2` | 命中（hit） | `0x0` / 空 |
| `0x3` | 命中（hit） | `0x0` / 空 |
| `0x4` | “冷缺失”（“cold miss”），加载行 `0x4` | `0x0` / `0x4` |
| `0x5` | 命中（hit） | `0x0` / `0x4` |
| `0x6` | 命中（hit） | `0x0` / `0x4` |
| `0x7` | 命中（hit） | `0x0` / `0x4` |
| `0x8` | “冷缺失”（“cold miss”），加载行 `0x8`（驱逐 `0x0`） | `0x8` / `0x4` |
| `0x9` | 命中（hit） | `0x8` / `0x4` |
| `0xA` | 命中（hit） | `0x8` / `0x4` |
| `0xB` | 命中（hit） | `0x8` / `0x4` |
| `0xC` | “冷缺失”（“cold miss”），加载行 `0xC`（驱逐 `0x4`） | `0x8` / `0xC` |
| `0xD` | 命中（hit） | `0x8` / `0xC` |
| `0xE` | 命中（hit） | `0x8` / `0xC` |
| `0xF` | 命中（hit） | `0x8` / `0xC` |
| `0x0` | **“容量缺失”**（“capacity miss”），加载行 `0x0`（驱逐 `0x8`） | `0x0` / `0xC` |

由于工作集大小（$16\text{ B}$）超过缓存总容量（$8\text{ B}$），此前曾加载过的 `Line 0x0` 已被 LRU 替换出缓存，因此在最后一步重新访问 `0x0` 时触发了**容量缺失**（capacity miss）。

---

### Slide 06 · 缓存设计：缓存行布局与写策略回顾

![Slide 06：缓存行硬件布局与写策略问题回顾](/assets/slides/lec14/slide-06.jpg)

假设程序执行 `int x = 1;`（为简化讨论，假设变量 `x` 对应主存地址 `0x12345604`，且未保存在寄存器中）。幻灯片中展示了**单条缓存行**（One cache line）的物理结构：

- **行状态**（Line state）：位于行首的控制位域，图中红色箭头特别标出其中的 **脏位**（Dirty bit）；
- **标记位**（Tag）：用于匹配主存地址的高位部分；
- **数据域**（Data）：在现代 Intel 处理器上为 **$64\text{ bytes}$**（从 Byte 0 of line 至 Byte 63 of line）。由于地址 `0x12345604` 相对 64 字节对齐首地址 `0x12345600` 的行内偏移量为 `4`，图中以橙色高亮标出该行内第 4 至第 7 字节，按小端序存放 32 位整数 `1` 的四个字节 `1, 0, 0, 0`。

幻灯片下方提出两个关于缓存写策略的回顾问题：

1. **你知道写回（write back）缓存与写直达（write-through）缓存的区别吗？**
   - **写回**（Write-back）：写命中时仅更新本地缓存并置位脏位，直到该缓存行被替换驱逐（或因一致性协议需要）时才写回下级存储；
   - **写直达**（Write-through）：每次写操作在更新缓存的同时立即将新数据写透到主存（或下级缓存），主存始终最新，但写流量极大。
2. **写分配（write-allocate）与写不分配（write-no-allocate）缓存又有什么区别？**
   - **写分配**（Write-allocate）：发生写缺失时，先将对应整条缓存行从主存读入并分配到缓存中，再修改目标字节（通常与写回搭配）；
   - **写不分配**（Write-no-allocate）：发生写缺失时，直接绕过缓存将数据写入主存，不在缓存中为该地址分配空间（通常与写直达搭配）。

---

### Slide 07 · 单核情形下写分配、写回缓存在写缺失时的行为

![Slide 07：单核写分配、写回缓存在写缺失时的 5 步执行流程](/assets/slides/lec14/slide-07.jpg)

以单处理器（uniprocessor case）执行 `int x = 1;` 为例，**写分配、写回缓存**（write-allocate, write-back cache）在遭遇**写缺失**（write miss）时按以下 5 个步骤处理：

1. 处理器向在缓存中“缺失”（misses）的地址发起写操作；
2. 缓存选定用于安放该缓存行的槽位；若该槽位当前存放着一条**脏行**（dirty line），则先将该脏行写回主存；
3. 缓存从主存加载目标缓存行（即“在缓存中分配该行”，allocates line in cache）；
4. 取回整条 $64\text{ bytes}$ 缓存行，并更新其中的 $32\text{ bits}$（即变量 `x` 对应的 4 字节）；
5. 将该缓存行标记为**脏**（dirty，即置位下方图示行首 `Line state` 中的 `Dirty bit`）。

---

### Slide 08 · Intel Skylake CPU（2015）缓存层次与 3C 缺失模型

![Slide 08：Intel Skylake CPU（2015）缓存层次结构与 3C 缺失模型](/assets/slides/lec14/slide-08.jpg)

缓存通过利用局部性提升访存性能（Caches exploit locality）。本页展示四核 **Intel Skylake CPU（2015）** 的完整片上缓存层次（数据来源：*Intel 64 and IA-32 Architectures Optimization Reference Manual, June 2016*），全芯片统一采用 **$64\text{ byte}$ 缓存行大小**（64 byte cache line size），四个核心通过 **环形互连**（Ring Interconnect）共享 L3 缓存：

| 缓存层级 | 共享属性 | 容量与相联度 | 写策略 / 特性 | 带宽与访问延迟 |
| :--- | :--- | :--- | :--- | :--- |
| **L1 数据缓存**（L1 Data Cache） | 每核私有（private per core） | $32\text{ KB}$，8 路组相联 | 写回（write back） | 每周期 $2 \times 32\text{ B}$ 读 + $1 \times 32\text{ B}$ 写；**4 周期**延迟 |
| **L2 缓存**（L2 Cache） | 每核私有（private per core） | $256\text{ KB}$，4 路组相联 | 写回（write back） | 每周期 $64\text{ B}$；**12 周期**延迟 |
| **共享 L3 缓存**（Shared L3 Cache） | 每片共享（每核一个 Bank） | $8\text{ MB}$，16 路组相联 | 包容式（inclusive） | 每 Bank 每周期 $32\text{ B}$；**42 周期**延迟 |

同时，Skylake 每个核心的微架构支持高并发访存：可同时追踪 **72 条在途加载**（72 outstanding loads）与 **56 条在途存储**（56 outstanding stores）。

幻灯片左侧方框同步回顾了经典的 **3C 缓存缺失模型**（3 Cs cache miss model）：

- **冷缺失**（Cold）：首次访问某缓存行时不可避免的初始缺失；
- **容量缺失**（Capacity）：活跃工作集超出缓存总容量导致的替换缺失；
- **冲突缺失**（Conflict）：在组相联映射下，过多活跃块映射到同一组（set）引发的相互驱逐。

在多核并行系统中，除单核的 3C 之外，还会产生由多核缓存同步引起的第四类缺失——**一致性 / 通信缺失**（Coherence / Communication Miss）。

---

## 二、共享地址空间与缓存一致性问题（Slides 09–17）

### Slide 09 · 回顾：共享地址空间模型（编程抽象）

![Slide 09：回顾共享地址空间编程抽象模型](/assets/slides/lec14/slide-09.jpg)

在**共享地址空间模型**（Shared address space model）这一抽象层中：

- 多个线程通过读写共享变量开展协同工作：
  - **线程间通信隐含在内存操作之中**（Inter-thread communication is implicit in memory operations）：线程 1 向地址 `X` 执行存储（store），随后线程 2 读取 `X`（并观测到线程 1 对该值的更新）；
  - **操作同步原语**（Manipulating synchronization primitives）：例如通过使用锁（locks）保证临界区的互斥访问。
- 这一抽象是顺序编程模型向并行计算的自然延伸（This is a natural extension of sequential programming）。

---

### Slide 10 · 共享内存多处理器系统视图

![Slide 10：四核共享内存多处理器系统的简化硬件视图](/assets/slides/lec14/slide-10.jpg)

幻灯片下方给出了四个处理器及其共享地址空间的简化硬件视图：4 个 **处理器**（Processor）通过统一的 **互连网络**（Interconnect）连接到 **主存**（Memory）与 **I/O** 设备。

- 处理器读写共享变量——更准确地说，**处理器发出加载（load）与存储（store）指令**。
- 程序员对共享内存系统的一个合理预期是：**读取地址 `X` 处的值，应当返回任意处理器最近一次（last value，图中红字加下划线强调）写入地址 `X` 的值**。

---

### Slide 11 · 缓存一致性问题（多核私有缓存异常追踪）

![Slide 11：多核私有写回缓存引发的缓存一致性问题追踪表](/assets/slides/lec14/slide-11.jpg)

现代处理器为了性能，会将主存中的内容**复制**（replicate）到各核的本地缓存（local caches）中。由此引发了**缓存一致性问题**（The cache coherence problem）：**不同处理器可能对同一个内存位置观测到不同的数值**。

图中展示 4 个带有私有缓存的处理器通过互连接入主存，共享变量 `int foo;` 存放在地址 `X`。右侧表格追踪变量 `foo` 在主存 `mem[X]` 以及四个处理器缓存（`P1 $`、`P2 $`、`P3 $`、`P4 $`）中的数值变化（假设 `X` 的初始值为 `0`，且采用**写回**缓存行为；图中红框标出读操作返回的数值，红字标出被修改或写回的值）：

| 步骤 | 动作（Action） | `P1 $` | `P2 $` | `P3 $` | `P4 $` | `mem[X]` | 发生了什么 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 0 | 初始状态 | — | — | — | — | `0` | 地址 `X` 初始值为 `0` |
| 1 | `P1 load X` | **`0`**（miss） | — | — | — | `0` | P1 读缺失，从主存加载 `0` |
| 2 | `P2 load X` | `0` | **`0`**（miss） | — | — | `0` | P2 读缺失，从主存加载 `0` |
| 3 | `P1 store X` | **`1`** | `0` | — | — | `0` | P1 在本地写回缓存将 `X` 改为 `1`，主存仍为 `0` |
| 4 | `P3 load X` | `1` | `0` | **`0`**（miss） | — | `0` | **一致性失效**：P3 缺失并从主存读回过期值 `0` |
| 5 | `P3 store X` | `1` | `0` | **`2`** | — | `0` | P3 在本地将 `X` 改为 `2`，主存仍为 `0` |
| 6 | `P2 load X` | `1` | **`0`**（hit） | `2` | — | `0` | **一致性失效**：P2 命中本地旧副本，读出过期值 `0` |
| 7 | `P1 load Y`（假设此次加载导致 `X` 被驱逐） | — | `0` | `2` | — | **`1`** | **一致性失效**：P1 驱逐脏行将旧值 `1` 写回主存，与 P3 较新的 `2` 冲突 |

---

### Slide 12 · 缓存一致性不是互斥问题：加锁无法解决！

![Slide 12：加锁能否解决缓存一致性问题？答案是否定的](/assets/slides/lec14/slide-12.jpg)

基于 Slide 11 相同的系统与访存追踪表，本页抛出两个关键思考题并给出鲜明结论：

- **这是一个互斥（mutual exclusion）问题吗？你能通过在程序中加锁来修复这个问题吗？**
- **不能（NO!）**
  - **这是一个由于将存储在地址 `X` 的数据复制到本地缓存（local caches）中所造成的问题**。哪怕程序严格使用互斥锁保证上述每一步操作依次串行执行、绝不并发重叠，只要硬件缺乏缓存一致性机制，各核私有缓存中的副本仍会过期并彼此矛盾。
- **我们该如何解决这个问题？**（How could we fix this problem?——引出下文的形式化定义与硬件协议设计。）

---

### Slide 13 · 内存一致性问题的本质根源

![Slide 13：内存一致性问题源于全局主存与每核私有缓存并存](/assets/slides/lec14/slide-13.jpg)

- **对内存系统的直观行为预期**：读取地址 `X` 处的值，应当返回任意处理器最近一次写入地址 `X` 的值。
- **内存一致性问题之所以存在**，根本原因在于系统同时包含**全局存储**（主存，main memory）和**每处理器本地存储**（处理器缓存，processor caches），却要由这两类分散的物理存储共同实现**单一共享地址空间**的编程抽象。

---

### Slide 14 · 对共享内存的直观预期（单核情形与 DMA 例外）

![Slide 14：单核处理器容易满足直观预期，唯一例外是 DMA](/assets/slides/lec14/slide-14.jpg)

- **直观行为预期**：读取地址 `X` 处的值，应当返回任意处理器最近一次写入地址 `X` 的值。
- 在**单处理器**（uniprocessor）上提供这种行为相当简单，因为所有写操作通常只来自唯一源头——处理器自身。
  - **例外情况**：外部设备通过**直接内存访问**（Direct Memory Access, DMA）直接向主存写入或从主存读取数据（此时设备与 CPU 缓存之间同样需要一致性维护）。

---

### Slide 15 · 直观预期中的语义歧义：“最近一次”究竟指什么？

![Slide 15：多核环境下“last”的语义歧义与跨线程操作定序需求](/assets/slides/lec14/slide-15.jpg)

尽管“读取地址 `X` 应当返回任意处理器最近一次（last）写入地址 `X` 的值”听起来十分自然，但在多核并行系统中，这个直观表述隐藏着严重的定义漏洞——**“最近一次”（last）究竟是什么意思？**

- 如果两个处理器在**同一时刻**同时写入地址 `X`，哪一个算“最近一次”？
- 如果处理器 `P1` 发起一次写操作后，处理器 `P2` 在极短时间内发起读操作，时间间隔短到物理上根本来不及把 `P1` 写入的消息传递到 `P2`，那么 `P2` 应该读到什么？
- 在顺序程序中，“最近一次”是由**程序序**（program order）决定的，而不是由物理墙钟时间（time）决定的：
  - 这一规则在并行程序的**单个线程内部**依然成立；
  - 但我们必须建立一套严谨、有意义的方式，来刻画并行程序中**跨线程**（across threads）的操作顺序。

---

### Slide 16 · 缓存一致性的形式化定义

![Slide 16：缓存一致性的形式化定义与地址 X 操作编年史](/assets/slides/lec14/slide-16.jpg)

**定义：一致性**（Definition: Coherence）——一个内存系统被称为是**一致的**（coherent），当且仅当：

并行程序的执行结果满足：对于**每一个内存位置**（each memory location，图中红字加下划线强调），都存在一个涵盖所有处理器对该位置执行的全部程序操作的**假设串行序**（hypothetical serial order，红字强调），该串行序与程序的实际执行结果相容，并且满足以下两条准则：

1. **单核程序序保持**：任意单个处理器发出的内存操作，在该串行序中按照该处理器发出的先后顺序出现；
2. **读返回串行序中的最后一次写**：每次读操作返回的数值，等于该串行序中排在它之前的对该位置最后一次写操作所写入的值。

幻灯片右侧给出了地址 `X` 上操作编年史（Chronology of operations on address X）的时间轴示例：

`P0 write: 5` $\longrightarrow$ `P1 read (5)` $\longrightarrow$ `P2 read (5)` $\longrightarrow$ `P0 read (5)` $\longrightarrow$ `P1 write: 25` $\longrightarrow$ `P0 read (25)`。

> **概念区分预告**：请特别留意定义中红字强调的“**对于每一个内存位置**”（for each memory location）——缓存一致性只约束**单个内存地址**上所有读写操作的全局串行序；而涉及**多个不同内存地址**之间的操作可见顺序，则属于下一讲[第 15 讲：内存一致性模型](../lec15-consistency/)讨论的**内存一致性**（Memory Consistency）范畴。

---

### Slide 17 · 硬件实现准则：两大缓存一致性不变量

![Slide 17：缓存一致性硬件实现的两大不变量——SWMR 与数据值不变量](/assets/slides/lec14/slide-17.jpg)

为了将抽象的一致性定义转化为可执行的硬件规则，系统要求：对于任意内存地址 $x$，在任意给定的时间段（**时期**，epoch）内，必须严格维持以下两大**缓存一致性不变量**（Cache Coherence Invariants）：

1. **单写多读不变量**（Single-Writer, Multiple-Read (SWMR) Invariant）：
   - **读写时期**（Read-write epoch）：有且仅有**唯一一个**处理器可以向 $x$ 写入（同时该处理器也可以读取 $x$）；
   - **只读时期**（Read-Only epoch）：可以存在若干个处理器，但它们**只能读取** $x$。
2. **数据值不变量 / 写序列化**（Data-Value Invariant / write serialization）：
   - 任意一个 epoch 开始时该内存地址 $x$ 的数值，必须与**上一个读写时期结束时**该内存位置的值完全一致。

幻灯片底部展示了地址 $x$ 随时间（time）推移交替进入不同时期的示意图：

`[Read-Write: P0]` $\longrightarrow$ `[Read-Only: P0, P1, P2]` $\longrightarrow$ `[Read-Write: P1]` $\longrightarrow$ `[Read-Only: P0, P1]`。

---

## 三、一致性实现路线与共享缓存架构（Slides 18–20）

### Slide 18 · 实现一致性的软件与硬件路线

![Slide 18：软件粗粒度与硬件细粒度缓存一致性实现路线对比](/assets/slides/lec14/slide-18.jpg)

实现内存一致性共有软件与硬件两条技术路线：

- **基于软件的方案（粗粒度：虚拟内存页，VM page）**：
  - 操作系统借助**缺页异常**（page-fault）机制来拦截写访问并传播更新；
  - 可用于在工作站集群（clusters of workstations）上构建分布式共享内存一致性；
  - 本讲不展开讨论此类软件方案；
  - **严重的性能问题**：由于页粒度极大（如 $4\text{ KB}$），极易引发灾难性的**伪共享**（false sharing，后文将详细剖析）。
- **基于硬件的方案（细粒度：缓存行，cache line）**：
  - **基于监听的一致性实现**（“Snooping”-based coherence implementations，本讲核心内容）；
  - **基于目录的一致性实现**（Directory-based coherence implementations，本讲后半段简要介绍）。

---

### Slide 19 · 共享缓存：最简单的一致性架构及其利弊权衡

![Slide 19：全核共享单一缓存架构及破坏性干扰与建设性共享示例](/assets/slides/lec14/slide-19.jpg)

实现缓存一致性最直接的硬件办法，就是让**所有处理器共享唯一一个缓存**（One single cache shared by all processors）。如图所示，4 个 `Processor` 直接接入同一个 `Cache`，再通过 `Interconnect` 连接 `Memory` 与 `I/O`：

- **优点（消除根源）**：从物理上彻底消除了在多个缓存之间复制状态的问题；
- **明显的可扩展性瓶颈**（毕竟缓存存在的意义就是贴近处理器核心、实现本地且极速的访问）：
  - 多客户端同时争用同一缓存会导致严重的**相互干扰**（冲突缺失，conflict misses）与端口/带宽**争用**（contention），这属于**破坏性效应**（destructive）。
- **但共享缓存也带来独特收益**：
  - 有利于**细粒度共享**（重叠的工作集，overlapping working sets）；
  - 一个处理器发出的加载或存储操作，可能顺带为另一个处理器**预取**（pre-fetch）所需的缓存行，这属于**建设性效应**（constructive）。

幻灯片右侧给出了一个体现重叠工作集的并行循环代码片段：

```c
forall (i = 0; i++; i < N)
    x[i] = y[i] + y[i+1] + y[i+2];
```

相邻迭代会反复读取重叠的数组元素 `y[i+1]` 与 `y[i+2]`，共享缓存能高效复用这些相邻数据。

---

### Slide 20 · 共享缓存实例：SUN Niagara 2（UltraSPARC T2）

![Slide 20：SUN Niagara 2（UltraSPARC T2）芯片裸片图与交叉开关拓扑](/assets/slides/lec14/slide-20.jpg)

以 8 核处理器 **SUN Niagara 2（UltraSPARC T2）** 为例展示片上共享缓存的真实物理代价：

- 左侧为芯片裸片实拍与模块标注图（Eight cores）：芯片上下两排分布着 8 个 SPARC 核心（每排 4 核），外侧为 8 个 L2 数据体（L2 Data Bank）与标签阵列（L2 TAG），芯片正中央则是连接全部核心与共享 L2 的片上交叉开关（CCX）；
- 右侧逻辑框图展示了 8 个 **Processor** 经由 **Crossbar Switch** 连接到 4 组 **L2 cache** 与 **Memory** 通道。
- 图中红色长箭头醒目提示：**注意交叉开关（CCX）所占的芯片面积——几乎与芯片上一整颗处理器核心的面积相当**（Note area of crossbar (CCX): about same area as one core on chip）。当核数继续扩展时，全连接交叉开关的面积与布线复杂度呈平方级膨胀，难以无限扩展。

---

## 四、监听式（Snooping）协议与 MSI / MESI 状态机（Slides 21–35）

### Slide 21 · 监听式缓存一致性方案

![Slide 21：监听式缓存一致性架构与缓存控制器的双端响应](/assets/slides/lec14/slide-21.jpg)

**监听式缓存一致性方案**（Snooping cache-coherence schemes）的核心思想如下：

- **全局广播**：所有与一致性相关的活动都会**广播**（broadcast）给系统中的所有处理器——更准确地说，是广播给每个处理器的**缓存控制器**（cache controllers）；
- **持续监听**：所有缓存控制器时刻监视（即“**监听**”，they snoop）互连上的内存操作，并共同遵循**缓存一致性协议**（cache coherence protocol，图中红字强调）以维持内存一致性。

如图中架构与左侧两支红色箭头所示，现在每个缓存控制器必须同时响应来自“**两端**”（both ends）的请求与事件：

1. **来自本地处理器的 `LD`/`ST` 请求**（LD/ST requests from its local processor）；
2. **通过芯片互连广播过来的一致性相关活动**（Coherence-related activity broadcast over the chip’s interconnect）。

---

### Slide 22 · 极简一致性实现：写直达缓存 + 写无效化广播

![Slide 22：写直达缓存配合广播无效化消息的极简一致性协议与轨迹表](/assets/slides/lec14/slide-22.jpg)

先看一种最简单的监听一致性协议。做如下两点前提假设：

1. 采用**写直达缓存**（Write-through caches，图中红字突出）；
2. 一致性维护的粒度为**缓存行**（cache line）。

**一致性协议规则**（Coherence Protocol）：

- 当发生写操作时，缓存控制器向互连广播一条**无效化消息**（invalidation message）；
- 由此，其他处理器下一次读取该地址时将会触发**缓存缺失**（cache miss），并因写直达策略而直接从主存取回最新更新的值（processor retrieves updated value from memory due to write-through policy）。

幻灯片底部展示了 `P0`、`P1` 与主存地址 `X`（初始值为 `0`）的完整交互轨迹：

| 动作（Action） | 互连活动（Interconnect activity） | `P0 $` | `P1 $` | `mem location X` |
| :--- | :--- | :---: | :---: | :---: |
| 初始状态 | — | — | — | `0` |
| `P0 load X` | `cache miss for X` | `0` | — | `0` |
| `P1 load X` | `cache miss for X` | `0` | `0` | `0` |
| `P0 write 100 to X` | **`invalidation for X`**（红字标注） | `100` | *已作废* | `100` |
| `P1 load X` | `cache miss for X` | `100` | `100` | `100` |

---

### Slide 23 · 写直达策略的低效性

![Slide 23：写直达策略带宽开销过大，必须转向写回缓存一致性协议](/assets/slides/lec14/slide-23.jpg)

尽管写直达配合广播无效化极其简洁，但**写直达策略非常低效**（Write-through policy is inefficient）：

- 每一次写操作都必须直接写向主存，带来极高的互连与主存带宽需求（Very high bandwidth requirements）；
- 相比之下，**写回缓存**（Write-back caches）能将绝大多数写流量吸收为本地缓存命中，从而大幅削减带宽开销；
- 但随之而来的核心难题是：**在写回缓存架构下，该如何维持缓存一致性不变量？** 这就要求设计更精密的缓存一致性协议。

---

### Slide 24 · 写回缓存下的一致性与总线的两大关键属性

![Slide 24：写回缓存中脏态的独占所有权语义与共享总线属性](/assets/slides/lec14/slide-24.jpg)

图中展示了 `P0` 与 `P1` 通过共享**总线**（Bus）连接到主存的场景，以及右侧地址 `X` 的操作编年史（`P0 write` $\rightarrow$ `P1 read`）。当 `P0` 执行 `Write X` 将红框标出的 `X` 修改在其本地缓存中后，主存数据已经过时；随后 `P1` 执行 `Read X` 时，必须由 `P0` 将最新数据沿总线（图中红色实线箭头）传递给 `P1`。

幻灯片左侧提出了一个核心架构问题：**总线的两个重要属性是什么？**（What are two important properties of a bus?）

1. **广播能力**（Broadcast）：总线上发出的每一条事务都会被挂接在同一总线上的所有缓存控制器同时监听到；
2. **全局串行化**（Serialization / Atomicity）：总线同一时刻只允许一个事务占用并完成传输，天然为全系统所有一致性事务确立唯一的全局串行顺序（支撑写序列化不变量）。

在写回缓存中，缓存行的**脏状态**（Dirty state）如今直接代表**独占所有权**（exclusive ownership，即进入读写时期 Read-Write Epoch），包含双重含义：

- **已修改**（Modified）：该缓存是全系统唯一持有该行有效副本的缓存，因此本地处理器可以安全地继续对其写入；
- **所有者**（Owner）：当其他处理器试图从主存加载该缓存行时，本缓存负有向其传播最新数据的责任（否则其他处理器将从主存读到过期数据）。

---

### Slide 25 · 缓存一致性协议的工作模式

![Slide 25：缓存一致性协议由各处理器缓存控制器独立协作完成](/assets/slides/lec14/slide-25.jpg)

**缓存一致性协议**（Cache Coherence Protocol）是用于维持缓存一致性不变量的算法：

- 我们即将展开的协议状态机逻辑，由**每一个处理器的缓存控制器**各自独立执行，用以响应两类输入：
  - 来自本地处理器的**加载（loads）与存储（stores）**；
  - 来自总线上其他缓存发出的**消息（messages）**。
- 只要所有缓存控制器都严格遵循这套统一协议运转，系统级一致性就能得到保证——各缓存以分布式方式“**协作**”（cooperate）维护全局一致性。

---

### Slide 26 · 基于无效化的写回协议核心思想

![Slide 26：基于无效化的写回协议三大核心原则](/assets/slides/lec14/slide-26.jpg)

**基于无效化的写回协议**（Invalidation-based write-back protocol）建立在三条关键思想之上：

1. 处于“**已修改**”（modified）状态的缓存行可以被本地处理器直接修改，而**无需通知其他缓存**；
2. 处理器**只能**向处于 `modified` 状态的缓存行执行写入：
   - 因此需要一种机制通知所有其他缓存：本处理器希望获得该缓存行的**独占访问权**（exclusive access）；
   - 实现方式是向系统内所有其他缓存广播请求消息；
3. 当缓存控制器监听到针对本缓存中已驻留行的独占修改请求时，**必须立即将本地缓存中的该行置为无效**（invalidate）。

---

### Slide 27 · 回顾缓存行状态位

![Slide 27：回顾缓存行中的 Line state、Dirty bit、Tag 与 64B Data 域](/assets/slides/lec14/slide-27.jpg)

在正式引入 MSI 状态机之前，本页再次展示缓存行的硬件位域结构：**行状态**（Line state，红色箭头指向其中的 **脏位** Dirty bit）、**标记**（Tag）以及 **数据域**（Data，现代 Intel 处理器为 $64\text{ bytes}$）。缓存一致性协议的各个状态（如 `M`、`S`、`I` 或 `E`）正是直接编码存放在每条缓存行的 `Line state` 字段之中。

---

### Slide 28 · MSI 写回无效化协议：任务、状态、操作与总线事务

![Slide 28：MSI 写回无效化协议的定义要素](/assets/slides/lec14/slide-28.jpg)

**MSI 写回无效化协议**（MSI write-back invalidation protocol）的完整要素定义如下：

- **协议的两项核心任务**（Key tasks of protocol）：
  - 确保处理器在写入之前获得**独占访问权**（exclusive access）；
  - 在发生缓存缺失时定位该缓存行数据的**最新副本**（most recent copy）。
- **三种缓存行状态**（Three cache line states）：
  - **Invalid（`I`，无效）**：与单处理器缓存中的无效状态含义相同；
  - **Shared（`S`，共享）**：该缓存行在一个或多个缓存中有效，且**主存数据是最新的**（memory is up to date）；
  - **Modified（`M`，已修改）**：该缓存行**有且仅在一个缓存中有效**（亦称“脏”态或“独占”态，a.k.a. “dirty” or “exclusive” state）。
- **两类处理器操作**（Two processor operations，由本地 CPU 触发）：
  - **`PrRd`**（read）：本地处理器读；
  - **`PrWr`**（write）：本地处理器写。
- **三类一致性总线事务**（Three coherence-related bus transactions，来自/发往远程缓存）：
  - **`BusRd`**：获取缓存行副本，**无修改意图**（no intent to modify）；
  - **`BusRdX`**：获取缓存行副本，**有修改意图**（intent to modify，即读独占）；
  - **`BusWB`**：将脏缓存行写回主存（write dirty line out to memory）。

---

### Slide 29 · MSI 状态转移图与缩写对照表

![Slide 29：MSI 缓存一致性协议状态转移图与缩写对照表](/assets/slides/lec14/slide-29.jpg)

本页给出了完整的 **MSI 状态转移图**（MSI State Transition Diagram）与右侧粉红表头的缩写对照表。图中边标签格式 **`A / B`** 的含义为：**若缓存控制器观测到事件 `A`，则执行动作 `B`**（`--` 表示不发起任何总线事务）；**绿色实线**表示**处理器发起**（Processor initiated），**红色虚线**表示**总线发起**（Bus initiated）。

右侧缩写对照表（Abbreviation / Action）：

| 缩写（Abbreviation） | 含义（Action） | 颜色与发起方 |
| :--- | :--- | :--- |
| `PrRd` | Processor Read（处理器读） | 绿色，本地处理器发起 |
| `PrWr` | Processor Write（处理器写） | 绿色，本地处理器发起 |
| `BusRd` | Bus Read（总线读） | 红色，总线事务 |
| `BusRdX` | Bus Read Exclusive（总线读独占） | 红色，总线事务 |
| `BusWB` | Bus Writeback（总线写回） | 红色，总线事务 |

按图中全部有向边整理出精确的状态转移明细：

| 当前状态 | 观测事件（`A`） | 采取动作（`B`） | 目标状态 | 边类型与语义说明 |
| :---: | :--- | :--- | :---: | :--- |
| **`I`** | `PrRd` | `BusRd` | **`S`** | 绿色实线：读缺失，发 `BusRd` 取入共享副本 |
| **`I`** | `PrWr` | `BusRdX` | **`M`** | 绿色实线：写缺失，发 `BusRdX` 夺取独占权并写入 |
| **`S`** | `PrRd` | `--` | **`S`** | 自环（绿色）：读命中，无需总线事务 |
| **`S`** | `BusRd` | `--` | **`S`** | 自环（红色）：他核发起读，保持共享态 |
| **`S`** | `PrWr` | `BusRdX` | **`M`** | 绿色实线：本地虽命中但仅为共享态，仍需发 `BusRdX` 升级至独占 |
| **`S`** | `BusRdX` | `--` | **`I`** | 红色虚线：他核请求独占写，本地干净副本直接作废 |
| **`M`** | `PrRd` | `--` | **`M`** | 绿色实线自环：独占脏行读命中，无总线事务 |
| **`M`** | `PrWr` | `--` | **`M`** | 绿色实线自环：独占脏行写命中，无总线事务 |
| **`M`** | `BusRd` | `BusWB` | **`S`** | 红色虚线：他核读，本核触发 `BusWB` 刷出最新数据并降级为 `S` |
| **`M`** | `BusRdX` | `BusWB` | **`I`** | 红色虚线：他核独占写，本核触发 `BusWB` 刷出最新数据并作废为 `I` |

（注：当本地处于 `I` 态时监听到 `BusRd` 或 `BusRdX`，本地无有效副本，自然保持 `I` 态且无总线动作，图中省略了 `I` 的自环边。）

---

### Slide 30 · MSI 无效化协议规则精要

![Slide 30：MSI 无效化协议的核心运行规则](/assets/slides/lec14/slide-30.jpg)

对照右侧相同的 MSI 状态转移图，本页提炼了协议运行的两大关键特征：

- **读操作以“共享”（shared）状态获取缓存块**：
  - 即便全系统只有当前缓存持有这唯一一份副本，读缺失依然先进入 `S` 态。
- **在写入前必须先获取独占所有权**（Obtain exclusive ownership before writing）：
  - `BusRdX` 会使所有其他持有该行的缓存将其置为无效（invalidate）；
  - 如果该行在另一缓存中正处于 `M` 态，还会触发对方执行写回（writeback，即 `BusWB`）；
  - 即使本地缓存已在 `S` 态命中，执行写操作时**仍然必须发出 `BusRdX`**，将状态提升（promote / upgrade）至 `M` 态。
- **底部核心提醒**（`* Remember`）：系统中**所有缓存都在彼此独立地运行这套完全相同的状态机逻辑**，从而协作维持全局一致性。

---

### Slide 31 · MSI 缓存一致性执行示例追踪

![Slide 31：三核系统在 MSI 协议下的状态演变追踪表](/assets/slides/lec14/slide-31.jpg)

下表完整还原三核（`P1`、`P2`、`P3`）在 MSI 协议下对共享变量 `x` 连续执行 6 步操作的状态变化、总线事务与数据来源（注：原表中**蓝色状态**标识主动发起请求的处理器的新状态，**红色状态**标识被动监听总线事务而发生状态转换的远程处理器）：

| 处理器动作（Proc Action） | `P1 $-state` | `P2 $-state` | `P3 $-state` | 总线事务（Bus Trans） | 数据来源（Data from） |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `P1 read x` | **S**（蓝） | `--` | `--` | `BusRd` | Memory |
| `P3 read x` | S | `--` | **S**（蓝） | `BusRd` | Memory |
| `P3 write x` | **I**（红） | `--` | **M**（蓝） | `BusRdX` | Memory |
| `P1 read x` | **S**（蓝） | `--` | **S**（红） | `BusRd` | **`P3 $`** |
| `P1 read x` | S | `--` | S | *无* | `P1 $` |
| `P2 write x` | **I**（红） | **M**（蓝） | **I**（红） | `BusRdX` | Memory |

幻灯片底部给出三条重要总结与思考：

- **单写多读协议**（Single writer, multiple reader protocol）；
- **为什么需要 `Modified -> Shared` 的状态转换？**（对应第 4 步 `P1 read x` 时 `P3` 从 `M` 降为 `S`）：若直接把 `P3` 作废为 `I`，则 `P3` 后续仅需读取 `x` 时还要被迫再发生一次缺失；降级为 `S` 态既能把最新值交给 `P1`（并写回主存保持一致），又允许 `P1` 与 `P3` 共同进入只读共享期；
- **通信会增加内存访问延迟**（Communication increases memory latency）：例如第 4 步 `P1` 读缺失需经总线由 `P3 $` 响应提供数据，延迟远高于第 5 步本地命中 `P1 $`。

---

### Slide 32 · MSI 如何满足缓存一致性不变量？

![Slide 32：MSI 协议对 SWMR 与数据值两大不变量的满足证明](/assets/slides/lec14/slide-32.jpg)

本页回顾第 17 页的两大不变量与底部地址 $x$ 的时间轴（`[Read-Write: P0]` $\rightarrow$ `[Read-Only: P0, P1, P2]` $\rightarrow$ `[Read-Write: P1]` $\rightarrow$ `[Read-Only: P0, P1]`），并结合讲义动画中逐步揭示的证明要点，说明 MSI 协议为何能严格满足缓存一致性：

1. **单写多读不变量**（Single-Writer, Multiple-Read (SWMR) Invariant）：
   - 任意时刻**有且仅有一个缓存可以处于 `M` 态**——因为进入 `M` 态前必须发出 `BusRdX`，其他所有持有该行的缓存都会收到无效化消息并转入 `I` 态；
   - 多个缓存可以同时处于只读的 `S` 态。
2. **数据值不变量 / 写序列化**（Data-Value Invariant / write serialization）：
   - 当总线上出现 `BusRd` 或 `BusRdX` 时，数据由当前持有该行处于 `M` 态的缓存负责提供（触发 `BusWB`），确保后续时期读到上一个读写时期结束时的最新值；
   - 共享总线对所有事务实施**全局串行化**（Bus serializes all transactions）。

---

### Slide 33 · MSI 协议核心机制总结

![Slide 33：MSI 协议要点总结](/assets/slides/lec14/slide-33.jpg)

本页对 MSI 协议的核心规则做系统归纳：

- **处于 `M` 态的缓存行可以在不通知其他缓存的情况下被修改**：
  - 由于没有其他缓存驻留该行，其他处理器不可能读到这些新值（除非它们主动发起一次内存读总线事务）。
- **处理器只能向处于 `M` 态的缓存行执行写入**：
  - 如果处理器尝试写入一条在本地尚未独占的缓存行，缓存控制器必须先广播一条**读独占**（read-exclusive, `BusRdX`）事务，将该行迁入 `M` 态；
  - 读独占事务向所有其他缓存通告即将发生的写操作（相当于宣告：“你们不能再读了，因为我要写入了”）；
  - **即使该行在本地缓存中已经有效（但非独占，即处于 `S` 态），依然必须发出读独占事务（为什么？）**——因为脏状态隐含独占性（Dirty state implies exclusive），本地处于 `S` 态时其他缓存可能也存有副本，必须先使其他副本失效；
- **当缓存控制器在总线上监听到针对本缓存所含行的“读独占”请求时**：
  - **必须将本地缓存中的该行置为无效**（invalidate）；
  - 因为如果不作废，就会出现多个缓存同时持有该行的情况，从而破坏发起写操作的另一缓存所必须满足的独占性。

---

### Slide 34 · MESI 无效化协议：引入 E（独占干净）态

![Slide 34：MESI 无效化协议动机与 E（Exclusive Clean）状态引入](/assets/slides/lec14/slide-34.jpg)

MSI 协议在最常见的访存模式——**“先读一个地址，紧接着写入该地址”**——上存在明显的性能缺陷，**必须消耗两次互连总线事务**：

- **事务 1**：发起 `BusRd`，将状态从 `I` 迁移到 `S`；
- **事务 2**：发起 `BusRdX`，将状态从 `S` 迁移到 `M`。

**即便整个应用程序完全没有任何跨核共享**（no sharing at all），这种双重总线事务的低效依然存在！（注：幻灯片右上角贴有一张足球明星梅西的照片并配文幽默调侃：“是 **MESI**，不是 **Messi**！”）

**解决方案**：新增第四种状态 **`E`**（“exclusive clean”，独占干净态）：

- 该缓存行**尚未被修改**（干净），但**全系统只有当前这一个缓存持有该行的副本**；
- 它将**独占性**（exclusivity）与**行所有权 / 脏状态**（line ownership）解耦：由于该行尚未被修改（not dirty），主存中的副本依然是有效的最新数据；
- **关键收益**：当本地处理器写入处于 `E` 态的缓存行时，**从 `E` 升级到 `M` 不需要任何总线事务**（does not require a bus transaction，注：原幻灯片笔误写作 `an bus transaction`）。

---

### Slide 35 · MESI 完整状态转移图（与工业界 MOESI 延伸）

![Slide 35：MESI 协议完整状态转移图](/assets/slides/lec14/slide-35.jpg)

为了支持 `E` 态，硬件总线引入了一条**共享检测信号线**（shared signal）：当某缓存发出 `BusRd` 时，若其他任意缓存中驻留有该行，则拉高共享信号（assert shared）。幻灯片给出了四状态 `M (Modified)`、`E (Exclusive)`、`S (Shared)`、`I (Invalid)` 的完整状态转移图（黑色/红褐色实线代表本地处理器发起，红色虚线代表总线监听发起；与 MSI 相比新增的关键快速路径 `I -> E` 与 `E -> M` 均以红褐色实线标出）：

| 当前状态 | 观测事件（`A`） | 采取动作（`B`） | 目标状态 | 说明 |
| :---: | :--- | :--- | :---: | :--- |
| **`I`** | `PrRd`（无其他缓存声明共享） | `BusRd` | **`E`** | 独占加载，直接进入独占干净态 |
| **`I`** | `PrRd`（有其他缓存声明共享） | `BusRd` | **`S`** | 检测到他核已有副本，进入共享态 |
| **`I`** | `PrWr` | `BusRdX` | **`M`** | 写缺失，获取独占权并修改 |
| **`E`** | `PrRd` | `--` | **`E`** | 独占读命中，保持 `E` 态 |
| **`E`** | **`PrWr`** | **`--`** | **`M`** | **核心优化：静默升级，零总线事务！** |
| **`E`** | `BusRd` | `--` | **`S`** | 他核读请求，降级为 `S`（无需写回，同时声明共享） |
| **`E`** | `BusRdX` | `--` | **`I`** | 他核独占写，本地干净副本直接作废（无需写回） |
| **`S`** | `PrRd` | `--` | **`S`** | 共享读命中，保持 `S` 态 |
| **`S`** | `BusRd` | `--` | **`S`** | 他核读请求，保持 `S` 态 |
| **`S`** | `PrWr` | `BusRdX` | **`M`** | 共享态写需广播作废他核副本并升级至 `M` |
| **`S`** | `BusRdX` | `--` | **`I`** | 他核独占写，本地副本作废 |
| **`M`** | `PrRd` / `PrWr` | `--` | **`M`** | 独占脏行本地读写命中，无总线事务 |
| **`M`** | `BusRd` | `BusWB` | **`S`** | 他核读请求，触发写回提供最新数据并降级为 `S` |
| **`M`** | `BusRdX` | `BusWB` | **`I`** | 他核独占写，触发写回提供最新数据并作废为 `I` |

> **延伸拓展：MOESI 协议**
> 在真实工业级处理器（如 AMD x86 系列）中，常在 MESI 基础上再引入第五种状态 **`O`**（Owned，脏共享所有者态）构成 **MOESI** 协议。在标准 MESI 中，`M` 态响应远程 `BusRd` 时必须执行 `BusWB` 将脏行写回慢速 DRAM 才能降级为 `S` 态；而在 MOESI 中，`M` 态收到 `BusRd` 后转入 `O` 态，直接通过片上缓存到缓存转发（Cache-to-Cache Transfer）把最新数据交给请求核，**不必立刻写回主存**。主存继续保持过期，由唯一的 `O` 态缓存负责在未来被替换驱逐时写回主存，从而大幅节省片外内存写带宽。

---

## 五、基于目录（Directory）的可扩展一致性（Slides 36–37）

### Slide 36 · 使用目录实现可扩展的缓存一致性

![Slide 36：基于目录的可扩展缓存一致性协议原理](/assets/slides/lec14/slide-36.jpg)

监听式协议依赖向全系统**广播**（broadcast，图中加下划线强调）一致性消息来探明其他缓存中某缓存行的状态，这种机制在核数增多时**不可扩展**（not scalable）。

**替代思路**：通过将缓存行的状态信息集中存放在唯一位置——**“目录”**（directory，标题中加下划线强调）——来避免全系统广播：

- 每条缓存行对应的**目录项**（directory entry）记录了该缓存在系统所有缓存中的状态信息；
- 各缓存在必要时向目录查询状态信息；
- 缓存一致性通过在相关缓存之间按“**需知原则**”（need to know basis）发送**点对点消息**（point-to-point messages）来维持，而不再依赖广播机制。
- **不变的底线**：即便换用目录机制，依然必须严格维护两大核心不变量：
  - **SWMR**（单写多读）；
  - **写序列化**（Write serialization）。

---

### Slide 37 · Intel Core i7 CPU 中的片上目录一致性

![Slide 37：Intel Core i7 处理器利用包容式共享 L3 实现片上目录一致性](/assets/slides/lec14/slide-37.jpg)

本页以四核 **Intel Core i7 CPU** 为工程实例，说明现代多核处理器如何在片上高效实现目录一致性（注意括号中特别提示：**Core i7 的片上互连是环形互连 Ring Interconnect，而非共享总线**）：

- **共享 L3 缓存充当所有 L3 缓存行的集中式目录**（L3 serves as centralized directory for all lines in the L3 cache）：
  - L3 同时扮演全芯片一致性事务的**串行化点**（Serialization point，注：原幻灯片拼写为 `Serialization piont`）；
  - 由于 **L3 是包容式缓存**（inclusive cache），任何驻留在某个核心私有 L2 中的缓存行，必然同时也驻留在共享 L3 中。
- **精准点对点一致性消息**：
  - 目录为每条缓存行维护一份**包含该行的 L2 缓存列表**（List of L2 caches containing line）；
  - 与其向全部 L2 广播一致性流量，L3 只需向列表中**实际持有该行的 L2** 发送点对点一致性消息。
- **目录维度规模**（Directory dimensions）：
  - $P = 4$（对应 4 个核心的私有 L2，每条 L3 缓存行仅需 4 位存在位向量即可记录哪些 L2 持有副本）；
  - $M =$ L3 缓存行的总条数（借助 L3 包容性，目录只需跟踪 $M$ 条片上 L3 行，而无需为整个主存空间维护目录项，硬件开销极低）。

---

## 六、缓存一致性对程序员的性能启示与总结（Slides 38–45）

### Slide 38 · 章节过渡：缓存一致性对程序员的影响

![Slide 38：缓存一致性对程序员的影响章节导语页](/assets/slides/lec14/slide-38.jpg)

- **章节标题**：缓存一致性对程序员的启示（Implications of cache coherence to the programmer）。
- 本节从硬件协议转向软件性能工程，探讨一致性机制如何转化为程序可感知的访存延迟、如何借助性能剖析工具定位瓶颈，以及程序员如何规避“伪共享”陷阱。

---

### Slide 39 · 通信开销、AMAT 与多级访存延迟实测

![Slide 39：多核通信开销导致的 AMAT 恶化与 Xeon 5500 数据源延迟](/assets/slides/lec14/slide-39.jpg)

**通信时间是并行程序中的一项关键并行开销**（Communication time is a key parallel overhead）：

- 在多处理器上，通信开销直接表现为**内存访问时间的增加**：
  - 在 **UMA**（均匀访存架构）系统中表现为额外的主存访问——必须评估多核执行相对于单核执行的**缓存缺失率增幅**；
  - 在 **NUMA**（非均匀访存架构）系统中，部分访存会承受极高的远端延迟——**哪怕只有不到 1% 的远端访存（only a fraction of a %），其性能影响也可能极其显著！**
- 因此通常有：

$$\text{AMAT}_{\text{Multiprocessor}} > \text{AMAT}_{\text{Uniprocessor}}$$

其中**平均访存时间**（Average Memory Access Time, AMAT）定义为：

$$\text{AMAT} = \sum_{i=0}^{n} \text{访问频率}_i \times \text{访问延迟}_i$$

幻灯片左下角的漏斗对比图（宽度表示各存储层级的访问频率，Width indicates frequency of access）直观对比了**单处理器**（Uniprocessor）与**多处理器**（Multiprocessor）的访存分布变化：
- 单处理器呈尖锥形，绝大部分访存命中寄存器、L1 与 L2，几乎不触及主存且不存在远端访问；
- 箭头指向多处理器后变为向下大幅展宽的梯形：**寄存器分配减少**（Register, less register allocation）、**L1 缓存缺失率更高**（L1 Cache, higher miss rate）、**L2 缓存缺失率更高**（L2 Cache, higher miss rate）、**主存也可能在 NUMA 下“缺失”**（Main, can “miss” in NUMA），并出现**超长延迟的远端访存**（Remote, extra long delays）。

幻灯片右下方方框列出了 **Intel Core i7 Xeon 5500 系列数据源近似延迟**（Core i7 Xeon 5500 Series Data Source Latency (approx.)）：

| 数据来源（Data Source） | 近似访问延迟（Approx. Latency） | 相对 L1 命中倍数 |
| :--- | :--- | :---: |
| **L1 命中**（L1 hit） | $\sim 4\text{ cycles}$ | $1\times$ |
| **L2 命中**（L2 hit） | $\sim 10\text{ cycles}$ | $2.5\times$ |
| **L3 命中，缓存行未共享**（line unshared） | $\sim 40\text{ cycles}$ | $10\times$ |
| **L3 命中，另一核共享该行**（shared line in another core） | $\sim 65\text{ cycles}$ | $16.25\times$ |
| **L3 命中，另一核已修改该行**（modified in another core, remote） | $\sim 75\text{ cycles}$ | $18.75\times$ |
| **本地 DRAM**（Local DRAM） | $\sim 30\text{ ns}$（$\sim 120\text{ cycles}$） | $30\times$ |
| **远端 DRAM**（Remote DRAM） | $\sim 100\text{ ns}$（$\sim 400\text{ cycles}$） | $100\times$ |

---

### Slide 40 · 使用 Intel VTune 剖析内存系统性能

![Slide 40：使用 Intel VTune Profiler 开展缓存缺失与高带宽内存访问剖析](/assets/slides/lec14/slide-40.jpg)

在真实工程调优中，可以使用 **Intel VTune** 来深入了解内存系统的运行时行为（Use VTune to learn about memory system performance）。幻灯片截取了 **Intel VTune Profiler**（原 Intel VTune Amplifier）官方文档页面 **Memory Access Analysis for Cache Misses and High Bandwidth Issues**，演示如何通过硬件事件采样（hardware event-based sampling）定位 NUMA、缓存缺失和带宽受限问题，并将性能事件归因到具体的内存对象（数据结构、全局变量与函数调用栈）。

该分析模式采集的核心指标体系包括：

- **Loads and Stores**：总加载与存储指令数；
- **LLC Miss Count**：末级缓存（Last-Level Cache）总缺失次数，进一步拆分为：
  - **Local DRAM Access Count**：由本地内存服务的 LLC 缺失数；
  - **Remote DRAM Access Count**：访问远端插槽（remote socket）内存的次数；
  - **Remote Cache Access Count**：访问远端插槽缓存的次数；
- **Memory Bound**：等待按需加载/存储指令所消耗的周期比例，可逐级下钻：
  - **L1 Bound**（未发生 L1 数据缓存缺失但机器仍停顿的比例）；
  - **L2 Bound**（停顿在 L2 缓存的比例）；
  - **L3 Bound**（停顿在 L3 缓存或与兄弟核争用的比例）；
  - **L3 Latency**（无拥塞情形下命中 L3 的按需加载周期占比）；
  - **NUMA: % of Remote Accesses**（发往远端 DRAM 的访存请求百分比，越低越好）；
  - **DRAM Bound**（停顿在主存 DRAM 的比例，用于识别 **DRAM Bandwidth Bound**、**UPI Utilization Bound** 及 **Memory Latency** 问题，细分包含 **Remote / Local DRAM Ratio**、**Local DRAM**、**Remote DRAM** 与 **Remote Cache**）；
- **Average Latency**：以时钟周期为单位的平均加载延迟。

---

### Slide 41 · 伪共享引发的非预期通信（代码示例对比）

![Slide 41：紧密数组与缓存行填充结构体对比——规避伪共享](/assets/slides/lec14/slide-41.jpg)

思考下面两段同样用于“为每个线程分配局部累加计数器”的 C/C++ 代码：

**问题 1：下面这段代码存在什么潜在的性能问题？**（What is the potential performance problem with this code?）

```c
// allocate per-thread variable for local per-thread accumulation
int myPerThreadCounter[NUM_THREADS];
```

虽然每个线程只读写属于自己的 `myPerThreadCounter[tid]`，彼此之间没有任何逻辑数据共享，但由于一个 `int` 仅占 $4\text{ bytes}$，而一条缓存行通常为 $64\text{ bytes}$，最多有 **16 个线程的计数器会挤在同一条缓存行内**，并发写入时将引发剧烈的**伪共享**（false sharing）与跨核一致性流量。

**问题 2：为什么下面这段代码可能性能好得多？**（Why might this code be more performant?）

```c
// allocate per thread variable for local accumulation
struct PerThreadState {
    int myPerThreadCounter;
    char padding[CACHE_LINE_SIZE - sizeof(int)];
};
PerThreadState myPerThreadCounter[NUM_THREADS];
```

通过在结构体末尾添加 `padding` 填充字节，使每个 `PerThreadState` 元素恰好占据整条缓存行大小（`CACHE_LINE_SIZE`），从而将不同线程的计数器物理隔离到不同的缓存行中，彻底消除跨核缓存行争用。

---

### Slide 42 · 伪共享实测演示（Demo: False Sharing）

![Slide 42：4 核系统上 8 线程伪共享基准测试代码与 14.2s vs. 4.7s 实测结果](/assets/slides/lec14/slide-42.jpg)

本页给出了完整的课堂实测 `pthread` 基准代码：多个工作线程反复自增各自专属的计数器（使用 `volatile` 阻止编译器将自增操作缓存到寄存器中，确保每次迭代真实访问内存），在 **4 核系统上运行 `num_threads = 8`** 对比 `test1` 与 `test2` 的执行耗时：

```c
// 线程反复更新各自的每线程计数器（threads update a per-thread counter many times）
void* worker(void* arg) {
    volatile int* counter = (int*)arg;
    for (int i = 0; i < MANY_ITERATIONS; i++)
        (*counter)++;
    return NULL;
}
```

左侧 `test1`（紧密数组，存在严重伪共享）与右侧 `test2`（结构体缓存行填充，消除伪共享）对照如下：

```c
// test1：紧密 int 数组
// 4 核系统上 num_threads=8 实测执行时间：14.2 sec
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

// test2：按 CACHE_LINE_SIZE 填充隔离
// 4 核系统上 num_threads=8 实测执行时间：4.7 sec
void test2(int num_threads) {
    pthread_t threads[MAX_THREADS];
    padded_t counter[MAX_THREADS];

    for (int i = 0; i < num_threads; i++)
        pthread_create(&threads[i], NULL, &worker, &(counter[i].counter));

    for (int i = 0; i < num_threads; i++)
        pthread_join(threads[i], NULL);
}
```

- **实测对比结果**：在相同计算量下，`test1` 耗时 **`14.2 sec`**，而仅增加缓存行填充的 `test2` 耗时骤降至 **`4.7 sec`**，**获得了超过 $3\times$ 的性能加速**。

---

### Slide 43 · 伪共享（False Sharing）的机理与二维网格示例

![Slide 43：伪共享原理与二维网格垂直分割边界上的缓存行乒乓示意图](/assets/slides/lec14/slide-43.jpg)

本页精准定义并剖析**伪共享**（False sharing）：

- **定义**：两个处理器写入的是**不同的内存地址**，但这些地址恰好映射到**同一条缓存行**（same cache line）；
- **缓存行“乒乓”效应**（ping-ponging）：该缓存行会在两个写入处理器的本地缓存之间剧烈地来回弹跳（每次写入均触发 `BusRdX` 夺取独占权并作废对方缓存行），从而因缓存一致性协议产生巨额通信开销；
- **纯人为通信**（artifactual communication，图中加下划线强调）：算法本身不存在任何固有通信（no inherent communication），这完全是由缓存行粒度大于 $4\text{ B}$（`cachelines > 4B`）导致的**人为产物通信**；
- **编程实践提醒**：在面向缓存一致架构编写并行程序时，伪共享可能成为显著的性能瓶颈。

幻灯片右侧给出了一个经典的二维数据结构伪共享示意图：一个二维网格点阵被垂直中线分为左右两半，分别交由处理器 `P1` 与 `P2` 处理；但内存按行主序存储时，一条蓝色水平方框标出的 **缓存行**（Cache line，覆盖连续 4 个网格点）恰好横跨垂直分割线——左端 2 个点归 `P1` 写入，右端 2 个点归 `P2` 写入，导致沿整个垂直边界持续发生伪共享。

---

### Slide 44 · 缓存行大小对多核缓存缺失率的影响

![Slide 44：1 MB 缓存模拟下缓存行大小（8B–256B）对四个并行应用缺失率构成的影响](/assets/slides/lec14/slide-44.jpg)

本页引用 Culler、Singh 与 Gupta 经典教材的模拟实验结果（Results from simulation of a 1 MB cache），展示了四个并行基准应用（**Barnes-Hut**、**Radiosity**、**Ocean Sim**、**Radix Sort**）在缓存行大小（Cache Line Size）从 $8\text{ B}$、$16\text{ B}$、$32\text{ B}$、$64\text{ B}$、$128\text{ B}$ 增至 $256\text{ B}$ 时，**缓存缺失率**（Miss Rate %）及其五大构成项的变化。

每根堆叠柱从下到上依次代表 5 类缺失：
1. **Cold**（冷缺失，黑色）；
2. **Capacity/Conflict**（容量/冲突缺失，深灰）；
3. **True sharing**（真共享缺失，中灰）；
4. **False sharing**（伪共享缺失，浅灰）；
5. **Upgrade**（权限升级缺失，白色）。

（注：幻灯片底部特别注明：由于各应用的纵轴量级悬殊，作者将结果拆分绘制在两张图中——左图纵轴范围为 $0\text{–}0.6\%$，右图纵轴范围为 $0\text{–}12\%$。）

结合图中实测曲线可总结出缓存行大小的经典权衡：

- **Barnes-Hut**（左图，总缺失率 $< 0.08\%$）：从 $8\text{ B}$ 到 $32\text{ B}$–$64\text{ B}$，空间局部性使真共享缺失显著下降，总缺失率降至约 $0.035\%$ 谷底；但在 $128\text{ B}$ 与 $256\text{ B}$ 处，**伪共享缺失明显增长**，导致总缺失率轻微回升。
- **Radiosity**（左图，总缺失率 $0.11\%\text{–}0.21\%$）：缓存行从 $8\text{ B}$ 增至 $64\text{ B}$ 时冷缺失与真共享缺失持续减少；但超过 $64\text{ B}$ 后，逐渐增大的**伪共享缺失**抵消了空间局部性收益，总缺失率在 $0.115\%$ 左右进入平台期。
- **Ocean Sim**（右图，总缺失率 $0.55\%\text{–}2.5\%$）：典型空间局部性主导型网格模拟应用，伪共享几乎可以忽略，随着缓存行从 $8\text{ B}$ 增至 $256\text{ B}$，容量/冲突缺失与真共享缺失单调下降，总缺失率持续改善。
- **Radix Sort**（右图，总缺失率 $2.1\%\text{–}10.2\%$）：极具代表性的 U 型曲线——从 $8\text{ B}$ 到 $64\text{ B}$，冷缺失与真共享缺失断崖式下降，总缺失率从超过 $10\%$ 骤降至 **$64\text{ B}$ 处的最优谷底（约 $2.1\%$）**；但继续增大缓存行至 $128\text{ B}$ 和 $256\text{ B}$ 时，**伪共享缺失急剧爆发**，总缺失率反弹至近 $5\%$（几乎完全由伪共享主导）。这一实证权衡也解释了为何现代主流 CPU 普遍将缓存行大小折中定为 **$64\text{ B}$**。

---

### Slide 45 · 本讲总结：缓存一致性

![Slide 45：第 14 讲缓存一致性总结](/assets/slides/lec14/slide-45.jpg)

最后对第 14 讲的全部核心内容作三点总结（Summary: Cache coherence）：

1. **问题根源**：缓存一致性问题之所以存在，是因为“单一共享地址空间”的**抽象**（abstraction）并非由单一存储单元**实现**（implemented）：
   - 物理存储分散在主存与各处理器的本地缓存之中；
   - 为了追求性能，数据被复制到各核的本地缓存内。
2. **监听式缓存一致性的核心思想**：每当发生可能影响一致性的缓存操作时，缓存控制器就**向系统内所有其他缓存控制器广播通知**（broadcasts a notification to all other cache controllers in the system，图中红字强调）：
   - **对硬件架构师的挑战**：最小化缓存一致性实现的硬件与通信开销；
   - **对软件开发者的挑战**：时刻警惕由一致性协议引入的人为通信开销（例如**伪共享**）。
3. **可扩展性瓶颈与演进方向**：监听式实现的可扩展性受限于向所有缓存广播一致性消息的能力——面向大规模多核系统，必须采用**基于目录**（directory-based）的方案来扩展缓存一致性。
