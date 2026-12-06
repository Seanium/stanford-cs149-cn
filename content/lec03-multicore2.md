本讲（Stanford CS149, Fall 2025, Lecture 3，共 56 页幻灯片）由两大核心板块构成：前半部分承接上一讲（[Lecture 2：多核架构（上）](../lec02-multicore1/)）的吞吐量计算硬件设计，借助日常生活与计算机微架构实例，深入剖析**延迟**（Latency）、**带宽**（Bandwidth）与**流水线**（Pipelining）的本质区别，定量揭示现代 GPU 与多核 CPU 普遍面临的**内存带宽瓶颈**；后半部分正式引入贯穿全课程的方法论主线——**抽象与实现**（Abstraction vs. Implementation），以 Intel SPMD 编译器 **ISPC** 为教学载体，系统拆解 SPMD 编程模型、SIMD 底层映射、`uniform` 与 `varying` 语义、交错分配与分块分配的访存代价、`foreach` 抽象、跨程序实例通信原语、`task` 多核并行，以及迈向集合映射（NumPy / PyTorch）等更高层级数据并行抽象的设计演进。

---

## 一、课程引入、上讲回顾与吞吐量硬件的带宽思想实验（Slides 1–4）

### Slide 01 · Lecture 3 封面：多核架构（下）与并行编程抽象

![Slide 01：Lecture 3 课程封面——多核架构第二部分（延迟与带宽问题）与并行编程抽象](/assets/slides/lec03/slide-01.jpg)

- **课程名称**：Parallel Computing（Stanford CS149, Fall 2025）
- **第三讲主题（Lecture 3）**：
  - **多核架构（下）**：延迟与带宽问题（Multi-Core Architecture, Part II: latency/bandwidth issues）
  - **并行编程抽象**（Parallel Programming Abstractions）

### Slide 02 · 上讲回顾：吞吐量计算硬件的三大核心思想

![Slide 02：回顾上一讲——吞吐量计算硬件的三大核心思想](/assets/slides/lec03/slide-02.jpg)

回顾上一讲（Reviewing last time…），现代吞吐量导向（throughput-oriented）计算硬件的三大核心设计思想为：

- **多核执行**（Multi-core execution）：在单颗芯片上复制多个处理器核心，并行执行多条独立的指令流；
- **SIMD 执行**（SIMD execution）：单条指令同时驱动多个算术逻辑单元（vector lanes），对多个数据元素执行相同操作；
- **硬件多线程**（Hardware multi-threading）：在单个核心内部维护多个硬件执行上下文，当某线程因长延迟操作停顿时零开销切换至其他就绪线程（注：上一讲课堂时间有限未能讲完这一部分，因此本讲开篇先结合上一讲末尾的幻灯片将其补齐并回顾）。

> 幻灯片底部备注：`[Will review by going over slides from the end of lecture 2]`（将通过回顾 Lecture 2 末尾的幻灯片完成复习）。

### Slide 03 · 思想实验：大规模向量逐元素乘法

![Slide 03：思想实验——对包含数百万元素的两个向量 A 和 B 执行逐元素乘法 C = A × B](/assets/slides/lec03/slide-03.jpg)

**思想实验（Here's a thought experiment）**：

- **计算任务**：对两个向量 $A$ 和 $B$ 执行逐元素乘法（element-wise multiplication），假设向量包含数百万个元素（millions of elements）：

$$
C[i] = A[i] \times B[i]
$$

- **每个元素对应的四步操作**：
  1. 加载输入 `A[i]`（Load input `A[i]`）
  2. 加载输入 `B[i]`（Load input `B[i]`）
  3. 计算 `A[i] × B[i]`（Compute `A[i] × B[i]`）
  4. 将结果存入 `C[i]`（Store result into `C[i]`）

- **图示说明**：右侧展示了两个浅蓝色一维数组 $A$ 与 $B$，经由乘号 $\times$ 逐元素相乘后，得到橙色输出数组 $C$。
- **核心问题**：**这是一个适合在现代吞吐量导向并行处理器上运行的应用吗？**（*Is this a good application to run on a modern throughput-oriented parallel processor?*）

### Slide 04 · NVIDIA V100 实例：5120 个 ALU 的数据供给挑战

![Slide 04：NVIDIA V100 架构示意图——80 个 SM 核心共 5120 个 FP32 ALU、6 MB L2 缓存与 900 GB/s HBM 显存](/assets/slides/lec03/slide-04.jpg)

以 **NVIDIA V100** GPU 为例观察现代吞吐量处理器的硬件规模：

- **SM 与计算单元总量**：V100 芯片上共有 **80 个 SM（Streaming Multiprocessor）核心**（图中以 $8 \times 10$ 阵列排布），每个 SM 内置 64 个单精度浮点（FP32）ALU：

$$
80\text{ SM} \times 64\text{ FP32 ALU / SM} = 5120\text{ ALUs}
$$

- **片上缓存与片外显存**：
  - 所有 80 个 SM 共享一块 **6 MB L2 Cache**；
  - 芯片通过 **4096-bit 位宽接口**连接到 **16 GB GPU 显存（HBM）**，峰值显存带宽为 **900 GB/sec**。
- **发人深省的问题**（图中醒目红字）：**试想一下，在每一个时钟周期里，要同时为这 5120 个 ALU 源源不断地供给输入数据，内存系统将承受多大的压力！**（*Think about supplying all those ALUs with data each clock.*）

---

## 二、理解延迟、带宽与流水线（Slides 5–16）

### Slide 05 · 专题引入：理解延迟与带宽

![Slide 05：专题标题——理解延迟与带宽](/assets/slides/lec03/slide-05.jpg)

**理解延迟与带宽（Understanding latency and bandwidth）**——在定量解答上述向量乘法思想实验之前，先通过一组直观的物理与生活类比，厘清延迟、吞吐量/带宽与流水线这三个贯穿体系结构的核心概念。

### Slide 06 · 交通类比：开学返校，赶回斯坦福

![Slide 06：高速公路交通高峰实景——新学年即将开始，大家都得赶回斯坦福](/assets/slides/lec03/slide-06.jpg)

**“新学年即将开始……得赶回斯坦福了。”**（*The school year is starting… gotta get back to Stanford*）

幻灯片展示了一张通往南湾的高速公路实景照片：左侧方向车流密集、大巴与轿车排成长龙，右侧方向车流相对稀疏。接下来我们将用从旧金山驾车前往斯坦福的高速公路，类比处理器与内存之间的数据传输通道。

### Slide 07 · 背景对比：旧金山大雾 vs. 南湾阳光

![Slide 07：旧金山浓雾与斯坦福南湾晴朗阳光的对比照片](/assets/slides/lec03/slide-07.jpg)

**旧金山大雾 vs. 南湾阳光（San Francisco fog vs. South Bay sun）**：

- 左侧照片：**当旧金山（SF）看起来像这样时**（*When it looks like this in SF*——海滨与栈桥完全笼罩在白茫茫的浓雾之中）；
- 右侧照片：**斯坦福（Stanford）却是这番景象**（*It looks like this at Stanford*——碧空如洗、棕榈树摇曳、纪念教堂沐浴在温暖的阳光下）。

正因如此，人人都想从旧金山尽快赶回南湾！

### Slide 08 · 高速公路基准模型：单车行驶的延迟与吞吐量

![Slide 08：高速公路基准模型——单车道每次仅允许一辆车行驶，距离约 50 km、车速 100 km/hr，延迟 0.5 小时，吞吐量 2 辆/小时](/assets/slides/lec03/slide-08.jpg)

**人人都想回到南湾！（Everyone wants to get back to the South Bay!）**

- **假设条件**：
  - 高速公路的同一条车道上，**同一时间只允许行驶一辆车**；
  - 只有当公路上正在行驶的那辆车抵达斯坦福后，下一辆车才能从旧金山出发。
- **图示参数**：
  - 起点：旧金山（San Francisco），终点：斯坦福（Stanford），公路距离约 $50\text{ km}$；
  - 车辆行驶速度（Car's velocity）：$100\text{ km/hr}$。
- **性能指标**：
  - **从旧金山驾车到斯坦福的延迟**（Latency）：$50\text{ km} / (100\text{ km/hr}) = 0.5\text{ hours}$；
  - **系统吞吐量**（Throughput）：**每小时 2 辆车**（$2\text{ cars per hour}$）。

### Slide 09 · 提升吞吐量的两条思路：提速 vs. 扩建车道

![Slide 09：提升高速公路吞吐量的两种方法——方法 1 提速至 200 km/hr（4 辆/小时），方法 2 扩建至 4 条车道（8 辆/小时）](/assets/slides/lec03/slide-09.jpg)

**提升吞吐量（Improving throughput）**——在“每条车道每次仍仅允许一辆车”的前提下，有两种直观思路：

- **方法 1：开得更快！（Approach 1: drive faster!）**
  - 保持单车道不变，将车速提升至 $200\text{ km/hr}$；
  - 单车延迟减半至 $0.25\text{ hours}$，吞吐量翻倍至 **$4\text{ cars per hour}$**。
- **方法 2：多修车道！（Approach 2: build more lanes!）**
  - 车速保持 $100\text{ km/hr}$ 不变，将公路扩建为 **4 条并行车道**（每条车道同时允许 1 辆车）；
  - 每条车道吞吐量仍为 $2\text{ cars per hour}$，总吞吐量提升至 **$8\text{ cars per hour}$**（$2\text{ cars per hour per lane}$）。

### Slide 10 · 更高效地利用公路：车辆流水化与多车道并联

![Slide 10：更高效地利用公路——保持车速 100 km/hr 不变，车辆按 1 km 间距排布后单车道吞吐量达 100 辆/小时，四车道并联达 400 辆/小时](/assets/slides/lec03/slide-10.jpg)

**更高效地利用高速公路（Using the highway more efficiently）**：

上述方案浪费了长达 $50\text{ km}$ 的绝大部分路面空间。只要允许同一条车道上同时行驶多辆车（即**流水线化 / 管道化**），保持车速 $100\text{ km/hr}$ 不变，令相邻车辆保持 **$1\text{ km}$ 间距**：

- **单车道流水化**（上图）：每行驶 $1\text{ km}$ 就有一辆车进入公路、有一辆车抵达斯坦福，即每隔 $1/100\text{ hour}$ 到达 1 辆车，吞吐量飙升至 **$100\text{ cars/hr}$**（1 car every 1/100th of hour），而单辆车跑完全程的延迟仍为 $0.5\text{ hours}$；
- **四车道并联 + 流水化**（下图）：4 条车道同时按 $1\text{ km}$ 间距连续发车，每隔 $1/100\text{ hour}$ 同时到达 4 辆车，总吞吐量达到 **$400\text{ cars/hr}$**（4 cars every 1/100th of hour）。

### Slide 11 · 术语定义：内存带宽与单通道传输模型

![Slide 11：术语定义——内存带宽是指内存系统向处理器提供数据的速率，单通道示例带宽约 4 items/sec、单项延迟约 2 sec](/assets/slides/lec03/slide-11.jpg)

**核心术语（Terminology）**：

- **内存带宽**（Memory bandwidth）：
  - 定义：内存系统能够向处理器提供数据的**速率**（*The rate at which the memory system can provide data to a processor*）；
  - 典型示例：$20\text{ GB/s}$。
- **图示说明**：右侧内存（Memory）通过一条数据通道向左侧 Intel Core i9 处理器传输灰色方块代表的数据项。当前单通道配置下：
  - **带宽**（Bandwidth）：约 $4\text{ items/sec}$；
  - **传输任意单个数据项的延迟**（Latency of transferring any one item）：约 $2\text{ sec}$。

### Slide 12 · 术语深化：加宽内存通道提升带宽（延迟不变）

![Slide 12：加宽内存通道对比——同时并行传输两个数据项后带宽翻倍至约 8 items/sec，单个数据项传输延迟仍为约 2 sec](/assets/slides/lec03/slide-12.jpg)

对比 Slide 11，将内存与处理器之间的传输通道宽度翻倍（图中内存出口处并排同时发出**两个**灰色数据项，对应硬件中增加内存通道数或位宽）：

- **内存带宽**（Memory bandwidth）：
  - 定义不变：内存系统向处理器提供数据的速率（例：$20\text{ GB/s}$）。
- **图示变化**：
  - **带宽**（Bandwidth）：翻倍至约 **$8\text{ items/sec}$**；
  - **单个数据项的传输延迟**（Latency）：仍保持约 **$2\text{ sec}$** 不变。

这直观表明：**高带宽并不等价于低延迟**——增加并行通道宽度可以成倍提高吞吐率，但单个数据穿越链路所需的时间依然不变。

### Slide 13 · 流水线类比：洗衣服的三阶段流程与延迟

![Slide 13：经典流水线类比——洗衣服包含洗衣（45 分钟）、烘干（60 分钟）、叠衣（15 分钟）三步，完成一筐衣物的总延迟为 2 小时](/assets/slides/lec03/slide-13.jpg)

**示例：洗衣服（Example: doing your laundry）**

将“洗一筐衣服”拆解为三个依次执行的阶段（Operation: do your laundry）：

1. **洗衣**（Wash clothes）：洗衣机（Washer）耗时 **45 min**；
2. **烘干**（Dry clothes）：烘干机（Dryer）耗时 **60 min**；
3. **叠衣**（Fold clothes）：大学生（College Student）耗时 **15 min**。

因此，**完成 1 筐衣物的延迟**（Latency of completing 1 load of laundry）为：

$$
45\text{ min} + 60\text{ min} + 15\text{ min} = 120\text{ min} = 2\text{ hours}
$$

若严格串行（洗完、烘干、叠完一筐后再开始下一筐），系统吞吐量仅为 $0.5\text{ load/hour}$。

### Slide 14 · 提升洗衣吞吐量的方法一：复制执行资源

![Slide 14：提升洗衣吞吐量的方法一——将资源翻倍为两台洗衣机、两台烘干机并叫来一位朋友，2 小时完成 2 筐衣物，吞吐量翻倍至 1 筐/小时](/assets/slides/lec03/slide-14.jpg)

**提升洗衣吞吐量（Increasing laundry throughput）**

- **目标**：最大化处理大量衣物的吞吐量（*Goal: maximize throughput of many loads of laundry*）。
- **方法一：复制执行资源**（*One approach: duplicate execution resources*）——使用两台洗衣机、两台烘干机，再叫来一位朋友帮忙（图中将洗衣机、烘干机、大学生整套资源并排复制为两份）。
- **结果评估**：
  - 完成 2 筐衣物的延迟：仍为 **2 hours**；
  - 吞吐量提升为原来的 2 倍：**$1\text{ load/hour}$**；
  - 代价：所需硬件/人力资源也增加为原来的 2 倍（两台洗衣机、两台烘干机、两个人）。

### Slide 15 · 提升洗衣吞吐量的方法二：流水线化洗衣

![Slide 15：流水线化洗衣时序图——仅用一台洗衣机和一台烘干机，将五筐衣物的洗衣、烘干、叠衣阶段重叠执行，稳态吞吐量同样达到 1 筐/小时](/assets/slides/lec03/slide-15.jpg)

**流水线化洗衣（Pipelining laundry）**

- **目标**：同样是最大化多筐衣物的处理吞吐量，但**不增加设备数量**。
- **时序图解析**（横轴每小格代表 15 分钟，虚线分别标出 1 hr、2 hr、3 hr、4 hr、5 hr；蓝色箭头表示 45 min 洗衣，红色箭头表示 60 min 烘干，末尾人像表示 15 min 叠衣）：
  - **第 1 筐**：0:00–0:45 洗衣，0:45–1:45 烘干，1:45–2:00 叠衣完成；
  - **第 2 筐**：在第 1 筐离开洗衣机后投入洗衣机，待第 1 筐于 1:45 腾出烘干机后立即开始烘干（1:45–2:45），2:45–3:00 叠衣完成；
  - **第 3、4、5 筐**依次在 4 hr、5 hr、6 hr 处完成。由于最慢的瓶颈阶段是 **60 分钟的烘干机**，因此每隔 1 小时就能稳定产出 1 筐洗好叠齐的衣物。
- **结果对比**：
  - **延迟**（Latency）：完成 1 筐衣物仍需 **2 hours**；
  - **吞吐量**（Throughput）：达到 **$1\text{ load/hour}$**（与复制两套资源的吞吐量相同！）；
  - **资源消耗**（Resources）：仅需 **1 台洗衣机、1 台烘干机**（资源效率提升一倍）。

### Slide 16 · 串联瓶颈类比：两根相连水管的最大流量

![Slide 16：两根串联水管示意图——左侧水管 1 最大流量 100 升/秒，右侧水管 2 最大流量 50 升/秒，串联后整个系统的最大流量为 50 升/秒](/assets/slides/lec03/slide-16.jpg)

**另一个示例：两根相连的水管（Another example: two connected pipes）**

- **图示说明**：左侧粗管（Pipe 1）最大流量为 **$100\text{ liters/sec}$**，右侧细管（Pipe 2）最大流量为 **$50\text{ liters/sec}$**，水流从左向右依次流经两根串联的水管。
- **问题**：如果把这两根水管首尾相连，能够推动流过整个系统的最大流量是多少？
- **答案**：**$50\text{ liters/sec}$**。

串联系统中，整体稳态吞吐量永远受制于**最窄的那一级瓶颈**（即流水线中吞吐率最低的环节）。

---

## 三、内存带宽受限执行与硬件应对（Slides 17–25）

### Slide 17 · 将瓶颈模型映射到计算机：多线程核心的访存与计算模型

![Slide 17：多线程处理器核心结构与指令序列示例——核心每周期执行一条标量数学指令并可与加载指令并行发射，内存带宽为每周期 8 字节](/assets/slides/lec03/slide-17.jpg)

**将这一概念应用到计算机中（Applying this concept to a computer…）**

假设某程序在多个线程上不断重复执行以下由三条存在数据依赖的指令组成的序列：

```text
1. X = load 64 bytes
2. Y = add x + x
3. Z = add x + y
```

现在将这些线程运行在一个**多线程核心**（multi-threaded\* core）上，该核心具备如下硬件规格（右侧架构图包含 Data Cache、instruction selection、两个并行的 Fetch/Decode 单元、负责标量算术的 `ALU/EXEC`、负责访存的 `LD/ST` 以及多个硬件线程上下文 `Execution Context (HW thread)`）：

- 每个时钟周期可执行 **1 条数学运算指令**（`ALU/EXEC`）；
- 可将**加载指令**（`LD/ST`）与数学指令**并行发射**（co-issue）；
- 内存系统每个时钟周期向核心输送 **8 bytes/clock** 的数据。

> 底部星号注释（\*）：假设核心上拥有**足够多的硬件线程来完全隐藏内存延迟**（*Assume there are plenty of hardware threads to hide memory latency*）。

注意这里的供需比例：每次迭代仅包含 **2 条数学指令**（2 个时钟周期的计算工作量），却需要加载 **64 字节**数据（按 8 bytes/clock 计算需要 **8 个时钟周期**的内存传输时间）！

### Slide 18 · 逐周期执行轨迹：受限在途访存请求与停顿的产生

![Slide 18：每周期可执行一条加法并协同发射加载指令的处理器逐周期时序图——内存传输耗时 8 周期且最多允许 3 个在途请求，导致核心周期性停顿](/assets/slides/lec03/slide-18.jpg)

**每周期执行一条加法（且可协同发射 Load）的处理器时序轨迹（Processor that can do one add per clock (+ co-issues LDs)）**

- **图例说明**：
  - 橙色方块：数学指令（Math instruction，耗时 1 周期）；
  - 绿色方块：加载指令发射（Load instruction，可与第二条 Add 同周期协同发射）；
  - 灰色长条：加载命令发送至内存（Load command sent to memory，内存延迟的组成部分，图中为 4 周期）；
  - 蓝色长条：从内存实际回传数据（Transferring data from memory，传输速率 $8\text{ bytes/clock}$，传输 64 字节耗时 **8 周期**）。
- **附加假设（Assumptions）**：
  - 每次 `load` 传输 64 字节数据需要 **8 个时钟周期**；
  - 硬件最多允许 **3 个未完成的在途加载请求**（Up to 3 outstanding load requests）。
- **逐周期轨迹追踪**：
  1. 初始阶段前 3 次迭代（各 2 条 Add + 1 条协同发射的 Load）依次发射，在途请求数依次升至 `Loads in progress: 1`、`2`、`3`；
  2. 由于内存总线一次只能为一个请求传输数据，第 1 个请求的蓝色传输期结束后，第 2、第 3 个请求的蓝色传输紧随其后无缝衔接；
  3. 当准备发射第 4 次 `Load 64 bytes` 时，3 个在途请求槽位全部占满，核心被迫进入 **`Stall!`**（图中虚线框，停顿 6 个周期）；
  4. 直到第 1 个请求的蓝色数据传输完成（图中红色向下箭头所示），才腾出一个槽位，第 4 次 Load 与对应的两条 Add 得以执行，紧接着第 5 次 Load 再次进入 **`Stall!`**。

### Slide 19 · 稳态宏观视图：数学指令完成速率受限于内存带宽

![Slide 19：拉远视角的长时间执行时序图——每隔 8 个时钟周期仅能完成 2 条数学指令，同时内存总线上的蓝色数据传输条首尾相连连续满载](/assets/slides/lec03/slide-19.jpg)

**数学指令的完成速率受限于内存带宽（Rate of completing math instructions is limited by memory bandwidth）**

将 Slide 18 的时序图沿时间轴拉远观察十余个周期块（纵向细灰网格线每隔 8 个时钟周期划出一格）：

- 经过短暂的启动过渡期后，整个系统迅速进入**稳态**（steady state）；
- 观察代表内存数据传输的蓝色长条：它们首尾相接、毫无空隙地铺满时间轴，说明内存通道已达到 **100% 饱和**；
- 与之形成鲜明对比的是橙色数学指令：在每一个 8 周期的窗口里，核心只能发射 **2 条数学指令**，其余 6 个周期全部被迫空转。

### Slide 20 · 稳态带宽受限分析：核心闲置区域与满载的内存总线

![Slide 20：稳态带宽受限标注图——红色竖条标出核心等待数据而停顿的区间，蓝色数据条占满 100% 时间，稳态利用率仅取决于计算与内存吞吐量之比](/assets/slides/lec03/slide-20.jpg)

**数学指令的完成速率受限于内存带宽——稳态分析**：

- **内存带宽受限执行**（Memory bandwidth-bound execution!）：指令的完成速率完全由内存提供数据的速率决定（*Rate of instructions is determined by the rate at which memory can provide data.*）。
- **红色高亮区域**（Red regions）：核心处于**停顿状态**，正在苦苦等待下一条指令所需的数据（每 8 周期停顿 6 周期，核心计算利用率仅 $2/8 = 25\%$）。
- **内存通道满载**：请注意，内存 **100% 的时间都在传输数据**，已经无法传得更快（*Note that memory is transferring data 100% of time, it can't transfer data faster.*）。
- **关键思考练习**（底部黑字）：**请务必说服自己——在稳态下，处理器核心的利用率不足（core underutilization）仅仅是指令吞吐量与内存吞吐量的函数，而与内存延迟（memory latency）或允许的在途内存请求数量（number of outstanding memory requests）无关！**

换言之，即便把在途请求数从 3 增加到 300、或者把线程数增加十倍，只要每做 2 次加法就必须从内存搬运 64 字节而内存每周期只能给 8 字节，稳态下 ALU 的利用率上限就死死锁在 $25\%$——**多线程能隐藏延迟，但绝不可能凭空创造带宽**。

### Slide 21 · 硬件侧的带宽应对：高带宽显存（HBM2）

![Slide 21：高带宽显存（HBM2）封装实物图——NVIDIA V100 将多颗 HBM2 堆叠芯片紧邻 GPU 核心放置，实现 900 GB/s 显存带宽](/assets/slides/lec03/slide-21.jpg)

**高带宽显存（High bandwidth memories）**

- 现代 GPU 采用紧邻处理器封装的高带宽显存技术（*Modern GPUs leverage high bandwidth memories located near processor*）；
- **典型示例**：
  - **NVIDIA V100** 使用 **HBM2**（High Bandwidth Memory 2，图中紧贴中央 GPU 裸片上下两侧封装的四颗黑色矩形硅片即为 HBM2 堆栈，通过硅中介层极短超宽总线直连 GPU）；
  - 峰值带宽高达 **$900\text{ GB/s}$**。

### Slide 22 · 回到思想实验：V100 GPU 与八核 CPU 的效率测算

![Slide 22：回到向量逐元素乘法思想实验——每次乘法需 12 字节访存，喂饱 V100 需 98 TB/s 带宽，实际 GPU 算力利用率不足 1%，但仍远快于八核 CPU](/assets/slides/lec03/slide-22.jpg)

**回到我们的思想实验（Back to our thought experiment）**

重新审视 Slide 03 中数百万元素的向量逐元素乘法 $C[i] = A[i] \times B[i]$（每步执行 Load `A[i]`、Load `B[i]`、Compute `A[i] × B[i]`、Store `C[i]`）：

- **访存与计算比**：每执行 **1 次 FP32 乘法（MUL）**，必须进行 **3 次内存访问**（读 `A[i]` 4 字节 + 读 `B[i]` 4 字节 + 写 `C[i]` 4 字节），合计 **12 bytes**；
- **V100 的峰值计算吞吐**：NVIDIA V100 GPU 在 $1.6\text{ GHz}$ 主频下每周期可执行 **5120 次 FP32 乘法**；
- **喂饱全部 ALU 所需的理论带宽**：

$$
5120\text{ MUL/cycle} \times 1.6 \times 10^9\text{ cycle/sec} \times 12\text{ bytes/MUL} \approx 98.3\text{ TB/sec}
$$

需要约 **$98\text{ TB/sec}$** 的内存带宽才能让所有运算单元保持忙碌！然而 V100 实际 HBM2 带宽只有 **$900\text{ GB/sec}$**（$0.9\text{ TB/sec}$）：

$$
\text{GPU 算力利用率} \approx \frac{0.9\text{ TB/sec}}{98.3\text{ TB/sec}} \approx 0.92\% < 1\%
$$

- **最终结论**：
  - **GPU 算力效率不足 1%……但依然比八核 CPU 快得多！**（*<1% GPU efficiency… but still much faster than an eight-core CPU!*——注：原片 `"must faster"` 为 `"much faster"` 笔误）；
  - **对照参考**：一台 $3.2\text{ GHz}$ 的 **Xeon E5v4 八核 CPU** 配接 **$76\text{ GB/sec}$** 内存总线，运行该计算时的算力效率同样只有约 **$3\%$**；由于两者都完全受限于内存带宽，V100 凭借 $900 / 76 \approx 11.8\times$ 的带宽优势，端到端速度仍远超该八核 CPU。

### Slide 23 · 核心结论：该计算受内存带宽限制

![Slide 23：核心结论——向量乘法是带宽受限计算，克服带宽限制往往是现代吞吐量系统软件开发者的首要挑战](/assets/slides/lec03/slide-23.jpg)

**这项计算是带宽受限的！（This computation is bandwidth limited!）**

- 如果处理器请求数据的速率过高，内存系统根本无法跟上（*If processors request data at too high a rate, the memory system cannot keep up.*）。
- **克服带宽限制，往往是面向现代吞吐量优化系统的软件开发者所面临的最重要挑战**（*Overcoming bandwidth limits is often the most important challenge facing software developers targeting modern throughput-optimized systems.*）。

### Slide 24 · 现代高性能并行程序的优化准则

![Slide 24：现代计算中带宽是关键资源——高性能并行程序必须通过局部性优化、线程间共享数据与以算代存来大幅减少访存频率](/assets/slides/lec03/slide-24.jpg)

**在现代计算中，带宽是最稀缺的关键资源（In modern computing, bandwidth is the critical resource）**

高性能并行程序应当遵循以下设计原则：

- **重构计算组织方式，减少从主存获取数据的频次**：
  - **复用同一线程先前加载的数据**（时间局部性优化，temporal locality optimizations，使数据尽量留在寄存器或 L1/L2 缓存中）；
  - **在多个线程之间共享数据**（线程间协作，inter-thread cooperation，例如利用片上共享内存或缓存共享块数据）。
- **宁可多做算术运算，也尽量避免将中间结果写回主存再重新加载**（*Favor performing additional arithmetic to storing/reloading values*——在现代处理器上，算术运算几乎是“免费的”，the math is "free"）。
- **核心要点**：程序必须**极少访问慢速主存**（提升算术强度，即每字节访存对应的计算量），才能高效利用现代并行处理器。

### Slide 25 · 补充流水线实例：现代处理器的指令流水线

![Slide 25：四级指令流水线时序图——包含取指（IF）、译码与读寄存器（D）、执行（EX）、写回（WB），单条指令延迟 4 周期而稳态吞吐量达到每周期 1 条指令](/assets/slides/lec03/slide-25.jpg)

**另一个流水线实例：指令流水线（Another pipelining example: an instruction pipeline）**

许多同学常会疑惑：“处理器怎么可能在一个时钟周期里就做完一次乘法？”**当我们说一个核心“每周期执行一条操作”时，指的是指令吞吐量（INSTRUCTION THROUGHPUT），而不是单条指令的延迟（NOT LATENCY）。**

- **四级指令流水线（Four-stage instruction pipeline）**——完成一条指令所需的步骤：
  - `IF`：取指（instruction fetch）
  - `D`：指令译码 + 读取寄存器（instruction decode + register read）
  - `EX`：执行运算（execute operation）
  - `WB`：将结果“写回”寄存器（"write back" results to registers）
- **时序图解读**：图中 `instr 0` 至 `instr 5` 每个时钟周期依次错开 1 格进入流水线：
  - **延迟**（Latency）：单条指令从 `IF` 到 `WB` 耗时 **4 个时钟周期**（4 cycles）；
  - **吞吐量**（Throughput）：稳态下每个时钟周期完成 **1 条指令**（1 instruction per cycle）；
  - **相关性提示**：（当然，当连续两条指令存在数据依赖时，硬件必须通过转发/停顿等机制确保程序正确性。）
- **实际硬件深度**：现代 CPU 中真实的指令流水线长度是可变的（取决于指令类型），深度可达约 **20 级**（~20 stages）。

---

## 四、下半场主题：抽象与实现（Slides 26–28）

### Slide 26 · 下半场核心主题：抽象 vs. 实现

![Slide 26：本讲下半场主题——抽象与实现（Abstraction vs. implementation），混淆抽象语义与底层实现细节是本课程最常见的困惑根源](/assets/slides/lec03/slide-26.jpg)

**Part 2：今天下半场讲座的主题是——抽象 vs. 实现（Abstraction vs. implementation）**

> **警示**：将一种抽象的**语义**（semantics / meaning）与其**实现细节**（details of its implementation）混为一谈，是学习本课程时产生困惑的最常见根源。

### Slide 27 · 语义与实现（调度）的严格区分及课程目标

![Slide 27：语义与实现（调度）的对照说明——语义定义程序计算出什么答案，实现决定如何在并行机器上调度各线程、执行单元与向量通道](/assets/slides/lec03/slide-27.jpg)

**抽象 vs. 实现**（Abstraction vs. implementation）的左右对照：

- **语义（Semantics）**：编程模型所提供的各项操作究竟**意味着什么**？（*what do the operations provided by a programming model mean?*）
  - 给定一段程序，并给定其中所用操作的语义（含义），**这段程序应当计算出什么答案？**
- **实现，又称调度（Implementation, aka scheduling）**：这个答案将**如何在一台并行机器上被计算出来**？（*how will the answer be computed on a parallel machine?*）
  - 程序中的各项操作将以何种（潜在并行的）顺序执行？
  - 哪些操作将由哪一个线程计算？哪一个执行单元？向量指令的哪一个通道（lane）？

> **你作为本课程学生的学习目标（Your goal as a student）**：给定一段程序，并结合你对某种并行编程模型底层实现机制的理解，你能否在脑海中一步步“追踪”（trace）出程序执行每一步时，并行计算机的每一个部件究竟在做什么？

### Slide 28 · 实战范例引入：使用 ISPC 编程

![Slide 28：案例引入——使用 ISPC 进行并行编程](/assets/slides/lec03/slide-28.jpg)

**一个具体范例：使用 ISPC 编程（An example: Programming with ISPC）**——接下来我们以 ISPC 语言为切片，透彻体悟“编程抽象”与“硬件实现”之间的关系。

---

## 五、ISPC 与 SPMD 编程模型基础（Slides 29–40）

### Slide 29 · 认识 ISPC（Intel SPMD Program Compiler）

![Slide 29：ISPC 简介——Intel SPMD 程序编译器，单程序多数据模型，以及官方主页与 Matt Pharr 博客推荐阅读](/assets/slides/lec03/slide-29.jpg)

**ISPC 简介**：

- **全称**：Intel SPMD Program Compiler（Intel SPMD 程序编译器）；
- **SPMD**：单程序多数据（Single Program, Multiple Data）；
- **官方网站**：[http://ispc.github.com/](http://ispc.github.com/)；
- **强烈推荐的延伸阅读**：Matt Pharr 撰写的系列长文 *“The Story of ISPC”*：
  - [https://pharr.org/matt/blog/2018/04/30/ispc-all.html](https://pharr.org/matt/blog/2018/04/30/ispc-all.html)
  - 强烈建议去读一读！（*Go read it!*）

### Slide 30 · 回顾上讲示例程序：泰勒级数展开计算 `sinx()`

![Slide 30：回顾 Lecture 2 的串行 C++ 示例程序 sinx()，使用泰勒展开式对数组中 N 个浮点数逐个计算 sin(x)](/assets/slides/lec03/slide-30.jpg)

**回顾上一讲的示例程序（Recall: example program from last class）**

对包含 $N$ 个浮点数的数组中的每个元素，利用泰勒级数展开计算 $\sin(x)$：

$$
\sin(x) = x - \frac{x^3}{3!} + \frac{x^5}{5!} - \frac{x^7}{7!} + \cdots
$$

原始串行 C++ 代码如下：

```cpp
void sinx(int N, int terms, float* x, float* result)
{
    for (int i=0; i<N; i++)
    {
        float value = x[i];
        float numer = x[i] * x[i] * x[i];
        int denom = 6; // 3!
        int sign = -1;

        for (int j=1; j<=terms; j++)
        {
            value += sign * numer / denom;
            numer *= x[i] * x[i];
            denom *= (2*j+2) * (2*j+3);
            sign *= -1;
        }
        result[i] = value;
    }
}
```

### Slide 31 · 传统 C++ 中的 `sinx()` 调用与控制流转移

![Slide 31：传统 C++ 中 main.cpp 调用 sinx.cpp 的代码与单线程控制流示意图](/assets/slides/lec03/slide-31.jpg)

**在传统 C++ 中调用 `sinx()`（Invoking `sinx()`）**：

左侧为主程序 `main.cpp`：

```cpp
#include "sinx.h"

int main(int argc, void** argv) {
    int N = 1024;
    int terms = 5;
    float* x = new float[N];
    float* result = new float[N];

    // initialize x here

    sinx(N, terms, x, result);

    return 0;
}
```

右侧为 `sinx.cpp`（完整串行函数定义同 Slide 30）。

- **左下控制流图解析**：自始至终只有**单条黑色控制流箭头**。当 `main()` 调用 `sinx()` 时，控制权转移至红色区块标识的 `sinx()` 函数体内部顺序执行；当 `sinx()` 返回时，控制权重新交回 `main()` 继续顺序执行。

### Slide 32 · 用 ISPC 重写 `sinx()` 与 SPMD 编程抽象

![Slide 32：用 ISPC 重写 sinx() 的双栏代码对比与 SPMD 编程抽象说明，红色标识 uniform 共享变量，蓝色标识每个程序实例私有的局部变量](/assets/slides/lec03/slide-32.jpg)

**用 ISPC 编写 `sinx()`（`sinx()` in ISPC）**

- **左侧 C++ 调用端（`main.cpp`）**：仅需包含 ISPC 编译器自动生成的头文件 `sinx_ispc.h`，像调用普通 C 函数一样调用 `ispc_sinx(N, terms, x, result)`：

```cpp
#include "sinx_ispc.h"

int main(int argc, void** argv) {
    int N = 1024;
    int terms = 5;
    float* x = new float[N];
    float* result = new float[N];

    // initialize x here

    // execute ISPC code
    ispc_sinx(N, terms, x, result);
    return 0;
}
```

- **右侧 ISPC 实现（`sinx.ispc`）**（原片中红色字体标出 `uniform` 变量与 `programCount`，蓝色字体标出每实例私有的局部变量与 `programIndex`）：

```cpp
export void ispc_sinx(
    uniform int N,
    uniform int terms,
    uniform float* x,
    uniform float* result)
{
    // assume N % programCount = 0
    for (uniform int i=0; i<N; i+=programCount)
    {
        int idx = i + programIndex;
        float value = x[idx];
        float numer = x[idx] * x[idx] * x[idx];
        uniform int denom = 6; // 3!
        uniform int sign = -1;

        for (uniform int j=1; j<=terms; j++)
        {
            value += sign * numer / denom;
            numer *= x[idx] * x[idx];
            denom *= (2*j+2) * (2*j+3);
            sign *= -1;
        }
        result[idx] = value;
    }
}
```

- **SPMD 编程抽象（SPMD programming abstraction）的核心语义**：
  - 调用一个 `export` 导出的 ISPC 函数，会派生出一个由多个 ISPC **程序实例**（program instances）组成的 **Gang**（执行组）；
  - Gang 中所有程序实例**并发执行**同一份 ISPC 代码；
  - 每个程序实例都拥有各自独立的一份局部变量副本（即代码中以蓝色高亮的 `idx`、`value`、`numer` 等变量；稍后将详述红色的 `uniform` 修饰符）；
  - 当 ISPC 函数返回时，**所有程序实例均已执行完毕**。

### Slide 33 · 在 ISPC 中调用 `ispc_sinx()` 的控制流与 Gang 执行模型

![Slide 33：在 ISPC 中调用 ispc_sinx() 的控制流示意图——串行 C 代码调用 ISPC 函数后分叉出 0 到 7 共 8 个并发程序实例，返回时全部汇合并恢复串行执行](/assets/slides/lec03/slide-33.jpg)

**在 ISPC 中调用 `sinx()`（Invoking `sinx()` in ISPC）**

对比 Slide 31 的单箭头控制流，本页右侧展示了 **SPMD 的“分叉—汇合”控制流模型**（本图以 `programCount = 8` 为例）：

1. **调用前**：单条粗黑箭头在 `main()` 中执行串行 C/C++ 代码（Sequential execution, C code）；
2. **进入 `ispc_sinx()`**：红框内分叉为编号 `0, 1, 2, 3, 4, 5, 6, 7` 的 **8 条并行箭头**，代表并发执行 `programCount` 个 `ispc_sinx()` 程序实例（ISPC 代码）；
3. **从 `ispc_sinx()` 返回**：所有 8 个 ISPC 程序实例全部完成并隐式汇合，恢复为单条粗黑箭头继续执行 `main()` 的串行 C 代码。

左下角重申 SPMD 编程抽象的四条核心语义：派生 Gang、并发执行、各持私有局部变量副本、返回时全部实例完成。

### Slide 34 · ISPC 核心关键字：`programCount`、`programIndex` 与 `uniform`

![Slide 34：ISPC 交错分配代码与三个核心语言关键字说明——programCount、programIndex 与 uniform 类型修饰符](/assets/slides/lec03/slide-34.jpg)

本页以 `sinx.ispc` 的**交错分配**（"Interleaved" assignment of array elements to program instances）代码为例，正式界定 ISPC 的三个核心语言关键字：

- **`programCount`**：当前 Gang 中同时执行的程序实例总数（一个 `uniform` 标量值，对所有实例相同）；
- **`programIndex`**：当前程序实例在 Gang 中的唯一编号，取值范围 $0, 1, \dots, \text{programCount}-1$（一个非 uniform 值，即 **`varying`** 变量，每个实例的值不同）；
- **`uniform`**：一种**类型修饰符**（type modifier），声明该变量在 Gang 内所有程序实例中拥有完全相同的值。**使用 `uniform` 纯粹是一种性能优化提示（允许编译器生成标量寄存器与标量指令），并非程序正确性所必需。**（*Its use is purely an optimization. Not needed for correctness.*）

### Slide 35 · 循环迭代到程序实例的交错分配示意图

![Slide 35：交错分配映射图——当 programCount = 8 时，实例 0 处理元素 0、8、16，实例 1 处理 1、9、17，实例 2 处理 2、10、18，实例 3 处理 3、11、19](/assets/slides/lec03/slide-35.jpg)

**程序实例到循环迭代的交错分配（Interleaved assignment of program instances to loop iterations）**

图示以 `programCount = 8`（Gang 包含 `Instance 0` 至 `Instance 7`）和输出数组 `results` 的前 24 个元素（下标 `0..23`）为例，用彩色箭头直观呈现 `idx = i + programIndex`（其中 `i` 以步长 8 递增）的映射关系：

- **Instance 0**（`programIndex = 0`，红线）：负责元素 `0, 8, 16, ...`
- **Instance 1**（`programIndex = 1`，绿线）：负责元素 `1, 9, 17, ...`
- **Instance 2**（`programIndex = 2`，黄线）：负责元素 `2, 10, 18, ...`
- **Instance 3**（`programIndex = 3`，蓝线）：负责元素 `3, 11, 19, ...`
- 以此类推，**Instance 4–7** 分别负责 `4, 12, 20`、`5, 13, 21`、`6, 14, 22`、`7, 15, 23`。

### Slide 36 · 抽象落地：ISPC 使用 SIMD 指令实现 Gang 抽象

![Slide 36：ISPC 使用 SIMD 指令实现 Gang 抽象——编译器生成包含 SIMD 指令的目标文件 .o 并由常规 C++ 链接器链接](/assets/slides/lec03/slide-36.jpg)

**ISPC 使用 SIMD 指令来*实现* Gang 抽象（ISPC *implements* the gang abstraction using SIMD instructions）**

本页清晰地将**编程抽象**与**底层实现**上下分栏对照：

- **上层：SPMD 编程抽象**（SPMD programming abstraction）
  - 调用 ISPC 函数派生出一个由程序实例构成的 Gang；
  - 所有实例同时运行 ISPC 代码；
  - 返回时所有实例均已完成。
- **底层：ISPC 编译器生成的 SIMD 实现**（ISPC compiler generates SIMD implementation）
  - 一个 Gang 中的程序实例数量（`programCount`）通常设为目标硬件的 **SIMD 宽度**（或其小整数倍，例如 AVX2 32 位浮点对应 8，AVX-512 对应 16）；
  - ISPC 编译器将 `.ispc` 源码编译为一个标准的 C++ 函数目标二进制文件（`.o`），其函数体由硬件 **SIMD 向量指令**构成；
  - 宿主 C++ 代码像链接普通模块一样链接该 `.o` 目标文件即可，整个过程在单个 CPU 核心的单条操作系统线程内以零线程切换开销完成。

### Slide 37 · `sinx()` 的 ISPC 第二版：分块分配实现

![Slide 37：sinx() 的 ISPC 第二版（分块分配）代码——每个程序实例计算连续的 N/programCount 个数组元素](/assets/slides/lec03/slide-37.jpg)

**ISPC 中的 `sinx()` 第二版（`sinx()` in ISPC: version 2）**——数组元素到程序实例的**分块分配**（"Blocked" assignment of array elements to program instances）：

左侧 `main.cpp` 改为调用 `ispc_sinx_v2(N, terms, x, result)`；右侧 `sinx.ispc` 如下：

```cpp
export void ispc_sinx_v2(
    uniform int N,
    uniform int terms,
    uniform float* x,
    uniform float* result)
{
    // assume N % programCount = 0
    uniform int count = N / programCount;
    int start = programIndex * count;
    for (uniform int i=0; i<count; i++)
    {
        int idx = start + i;
        float value = x[idx];
        float numer = x[idx] * x[idx] * x[idx];
        uniform int denom = 6; // 3!
        uniform int sign = -1;

        for (uniform int j=1; j<=terms; j++)
        {
            value += sign * numer / denom;
            numer *= x[idx] * x[idx];
            denom *= (j+3) * (j+4);
            sign *= -1;
        }
        result[idx] = value;
    }
}
```

> 注：与 Slide 32 相比，本版将任务划分改为每个实例连续处理 `count = N / programCount` 个元素，起始下标为 `start = programIndex * count`（顺带一提，原片代码中 `denom *= (j+3) * (j+4)` 属于阶乘递推笔误，准确应为 `(2*j+2) * (2*j+3)`）。在语义层面，版本 1 与版本 2 计算出的结果数组完全一致，但它们在底层 SIMD 硬件上的性能表现却截然不同！

### Slide 38 · 循环迭代到程序实例的分块分配示意图

![Slide 38：分块分配映射图——当 N = 24、programCount = 8 时，实例 0 负责 0..2，实例 1 负责 3..5，实例 2 负责 6..8，实例 3 负责 9..11](/assets/slides/lec03/slide-38.jpg)

**程序实例到循环迭代的分块分配（Blocked assignment of program instances to loop iterations）**

图示以 `programCount = 8`、共 24 个元素（`count = 3`）为例展示分块映射关系：

- **Instance 0**（红线）：连续负责 `0, 1, 2`
- **Instance 1**（绿线）：连续负责 `3, 4, 5`
- **Instance 2**（黄线）：连续负责 `6, 7, 8`
- **Instance 3**（蓝线）：连续负责 `9, 10, 11`
- 其余 **Instance 4–7** 依次负责 `12..14`、`15..17`、`18..20`、`21..23`。

### Slide 39 · 调度轨迹分析（一）：交错分配与打包向量加载（`vmovaps`）

![Slide 39：交错分配的逐时间步调度表——每一轮循环中 8 个程序实例同时访问内存中连续的 8 个元素，仅需一条高效打包向量加载指令 vmovaps](/assets/slides/lec03/slide-39.jpg)

**调度轨迹：交错分配（Schedule: interleaved assignment）**

将时间轴纵向向下展开，观察 `programCount = 8` 个实例在每次循环迭代中同时访问的数组下标（注：原片标题中 `"Gang contains four instances: programCount = 8"` 系沿用旧版 4 通道图示时的文字残留，实际图示为 8 个实例）：

| 时间步（外层迭代） | Inst 0 | Inst 1 | Inst 2 | Inst 3 | Inst 4 | Inst 5 | Inst 6 | Inst 7 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 第 0 步（图中标 `i=0`） | **0** | **1** | **2** | **3** | **4** | **5** | **6** | **7** |
| 第 1 步（图中标 `i=1`） | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
| 第 2 步（图中标 `i=2`） | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
| 第 3 步（图中标 `i=3`） | 24 | 25 | 26 | 27 | 28 | 29 | 30 | 31 |

关键访存代码：

```cpp
// assumes N % programCount = 0
for (uniform int i=0; i<N; i+=programCount)
{
    int idx = i + programIndex;
    float value = x[idx];
    ...
}
```

- **底层 SIMD 指令映射**（图中红框圈出第 0 步的 `0, 1, 2, 3, 4, 5, 6, 7`）：
  - **单条“打包向量加载”指令**（packed vector load，x86 AVX 中的 `vmovaps`\*）即可高效实现所有 8 个程序实例的 `float value = x[idx];`，因为这 8 个浮点数在内存中**彼此紧邻连续**！
  - 底部脚注（\*）：参见 Intel intrinsic 内建函数 `_mm256_load_ps()`。

### Slide 40 · 调度轨迹分析（二）：分块分配与聚集指令（`vgatherdps`）

![Slide 40：分块分配的逐时间步调度表——每一轮循环中 8 个程序实例访问跨步不连续的内存地址（如 0、8、16、24、32、40、48、56），被迫使用开销更高的聚集指令 vgatherdps](/assets/slides/lec03/slide-40.jpg)

**调度轨迹：分块分配（Schedule: blocked assignment）**

同样以 `programCount = 8`、令 `count = 8`（$N = 64$）为例，纵向展开每一时间步 8 个实例同时访问的数组下标：

| 时间步（`i`） | Inst 0 | Inst 1 | Inst 2 | Inst 3 | Inst 4 | Inst 5 | Inst 6 | Inst 7 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `i = 0` | **0** | **8** | **16** | **24** | **32** | **40** | **48** | **56** |
| `i = 1` | 1 | 9 | 17 | 25 | 33 | 41 | 49 | 57 |
| `i = 2` | 2 | 10 | 18 | 26 | 34 | 42 | 50 | 58 |
| `i = 3` | 3 | 11 | 19 | 27 | 35 | 43 | 51 | 59 |

关键访存代码：

```cpp
uniform int count = N / programCount;
int start = programIndex * count;
for (uniform int i=0; i<count; i++) {
    int idx = start + i;
    float value = x[idx];
    ...
}
```

- **底层 SIMD 指令映射**（图中红框圈出 `i = 0` 的 `0, 8, 16, 24, 32, 40, 48, 56`）：
  - 此时 `float value = x[idx];` 对所有 8 个程序实例而言，访问的是内存中**互不连续的 8 个跨步地址**；
  - 编译器无法生成单条打包加载，必须改用“**聚集**”指令（gather instruction，x86 AVX2 中的 `vgatherdps`\*）来实现——而 gather 是一条**结构更复杂、执行开销也高得多的 SIMD 指令**！
  - 底部脚注（\*）：参见 Intel intrinsic 内建函数 `_mm256_i32gather_ps()`。

对比 Slide 39 与 Slide 40 可见：**在多核 CPU 线程间，分块分配往往有助于缓存行局部性并避免伪共享；但在单核 SIMD 通道间，交错分配才能让同一条向量指令一次装载连续内存**——这就是洞悉“抽象与实现”带来的直接性能红利。

---

## 六、使用 `foreach` 提升抽象层级与跨实例协作（Slides 41–50）

### Slide 41 · 使用 `foreach` 结构提升抽象层级

![Slide 41：使用 ISPC 的 foreach 结构改写 sinx()——程序员只需声明整个 Gang 需要完成的并行迭代空间，由 ISPC 编译器负责将迭代分配给各个程序实例](/assets/slides/lec03/slide-41.jpg)

**使用 `foreach` 提升抽象层级（Raising level of abstraction with `foreach`）**

利用 ISPC 内置的 `foreach` 语法，我们不再需要手动编写 `i += programCount` 或 `programIndex`，`sinx.ispc` 变得极为简洁：

```cpp
export void ispc_sinx(
    uniform int N,
    uniform int terms,
    uniform float* x,
    uniform float* result)
{
    foreach (i = 0 ... N)
    {
        float value = x[i];
        float numer = x[i] * x[i] * x[i];
        uniform int denom = 6; // 3!
        uniform int sign = -1;

        for (uniform int j=1; j<=terms; j++)
        {
            value += sign * numer / denom;
            numer *= x[i] * x[i];
            denom *= (2*j+2) * (2*j+3);
            sign *= -1;
        }
        result[i] = value;
    }
}
```

- **`foreach`：ISPC 的核心语言构造**：
  - `foreach` 用于声明**并行循环迭代空间**（parallel loop iterations）；
  - 程序员向编译器表达的语义是：**“这些是整个 Gang（而不是每个单独实例）需要共同完成的全部迭代”**；
  - **由 ISPC 编译器/运行时负责**将这些迭代合理地分配给 Gang 中的各个程序实例（并且能自动处理 $N$ 不能被 `programCount` 整除的尾部掩码问题）。

### Slide 42 · 同一种 `foreach` 抽象的四种合法底层实现

![Slide 42：foreach 抽象的四种可能底层实现——全由实例 0 串行执行、静态交错分配、静态分块分配以及基于原子自增的动态任务分配](/assets/slides/lec03/slide-42.jpg)

**`foreach` 可能是如何实现的？（How might `foreach` be implemented?）**

对于同一段使用 `foreach` 抽象写出的代码：

```cpp
foreach (i = 0 ... N)
{
    // do work for iteration i here...
}
```

只要循环体各迭代之间相互独立，以下**四种完全不同的底层实现**在语义上全都是合法的：

1. **实现 1：仅由程序实例 0 串行执行所有迭代**（Implementation 1: program instance 0 executes all iterations）

```cpp
if (programCount == 0) {
    for (int i=0; i<N; i++) {
        // do work for iteration i here...
    }
}
```

2. **实现 2：将迭代交错分配给各个程序实例**（Implementation 2: interleave iterations onto program instances——这也是 ISPC 编译器实际的典型做法，以契合打包 SIMD 访存）

```cpp
// assume N % programCount = 0
for (uniform int loop_i=0; loop_i<N; loop_i+=programCount)
{
    int i = loop_i + programIndex;
    // do work for iteration i here...
}
```

3. **实现 3：将迭代分块分配给各个程序实例**（Implementation 3: block iterations onto program instances）

```cpp
// assume N % programCount = 0
uniform int count = N / programCount;
int start = programIndex * count;
for (uniform int loop_i=0; loop_i<count; loop_i++)
{
    int i = start + loop_i;
    // do work for iteration i here...
}
```

4. **实现 4：将迭代动态分配给各个程序实例**（Implementation 4: dynamic assignment of iterations to instances，利用本地原子加实现动态领取）

```cpp
uniform int nextIter;
if (programCount == 0)
    nextIter = 0;

int i = atomic_add_local(&nextIter, 1);
while (i < N) {
    // do work for iteration i here...
    i = atomic_add_local(&nextIter, 1);
}
```

> 注：原片实现 1 与实现 4 的 `if (programCount == 0)` 为幻灯片笔误，意指 `if (programIndex == 0)`（仅让 0 号实例执行初始化或串行循环）。本页的核心思想在于说明：**高层抽象隐藏了调度决策，同一语义允许对应多种合法的底层实现策略。**

### Slide 43 · 面向迭代思考，而非直接操纵并行执行

![Slide 43：借助 foreach，程序员在许多简单场景下几乎可以像编写串行程序一样聚焦于单个迭代的计算逻辑](/assets/slides/lec03/slide-43.jpg)

**面向迭代思考，而非并行执行细节（Thinking about iterations, not parallel execution）**

在许多简单场景下，使用 `foreach` 可以让程序员几乎像编写普通串行程序一样表达并行逻辑：

```cpp
export void ispc_function(
    uniform int N,
    uniform float* x,
    uniform float* y)
{
    foreach (i = 0 ... N)
    {
        float val = x[i];
        float result;

        // do work here to compute
        // result from val

        y[i] = result;
    }
}
```

> 注：原片代码中 `x[I]` 为大小写笔误，应为 `x[i]`。

### Slide 44 · 语义分析练习（一）：`absolute_repeat()` 的功能与正确性

![Slide 44：语义分析示例 absolute_repeat()——计算输入数组 x 各元素的绝对值并在输出数组 y 中连续重复写入两次](/assets/slides/lec03/slide-44.jpg)

**这段程序做什么？（What does this program do?）**

```cpp
// ISPC code:
export void absolute_repeat(
    uniform int N,
    uniform float* x,
    uniform float* y)
{
    foreach (i = 0 ... N)
    {
        if (x[i] < 0)
            y[2*i] = -x[i];
        else
            y[2*i] = x[i];

        y[2*i+1] = y[2*i];
    }
}
```

```cpp
// main C++ code:
const int N = 1024;
float* x = new float[N/2];
float* y = new float[N];
// initialize N/2 elements of x here

// call ISPC function
absolute_repeat(N/2, x, y);
```

- **解析与结论**：这段 ISPC 程序计算输入数组 `x` 中每个元素的绝对值，然后将其在输出数组 `y` 中**连续重复存放两次**（即对任意 $i \in [0, N/2)$，写入 `y[2*i]` 和 `y[2*i+1]`）。
- 由于不同的迭代 $i$ 写入的输出位置 $\{2i, 2i+1\}$ **两两互不重叠**，不存在数据竞争，因此无论 `foreach` 采用何种底层调度实现，输出都是完全确定且正确的。

### Slide 45 · 语义分析练习（二）：`shift_negative()` 的未定义行为

![Slide 45：语义分析示例 shift_negative()——多个并行迭代可能同时写入同一内存位置，导致程序输出未定义](/assets/slides/lec03/slide-45.jpg)

**这段程序做什么？（What does this program do?）**

```cpp
// ISPC code:
export void shift_negative(
    uniform int N,
    uniform float* x,
    uniform float* y)
{
    foreach (i = 0 ... N)
    {
        if (i >= 1 && x[i] < 0)
            y[i-1] = x[i];
        else
            y[i] = x[i];
    }
}
```

```cpp
// main C++ code:
const int N = 1024;
float* x = new float[N];
float* y = new float[N];
// initialize N elements of x

// call ISPC function
shift_negative(N, x, y);
```

- **解析与结论**：**这段程序的输出是未定义的（The output of this program is undefined!）**
- **原因**：循环体的多个不同迭代**可能写入同一个内存位置**（*Possible for multiple iterations of the loop body to write to same memory location*）。例如，若 `x[k] >= 0` 且 `x[k+1] < 0`，迭代 `k` 会写入 `y[k]`，而迭代 `k+1` 也会写入 `y[k]`！由于 `foreach` 不保证不同迭代之间的执行先后顺序，最终留在 `y[k]` 中的值取决于底层调度实现，构成典型的写-写数据竞争。

### Slide 46 · 数组求和的两种常见错误写法与编译期类型检查

![Slide 46：用 ISPC 计算数组总和的两种错误实现——左侧试图返回 varying 变量导致类型错误，右侧试图将 varying 值累加到 uniform 变量导致类型错误](/assets/slides/lec03/slide-46.jpg)

**计算数组中所有元素之和——错误示范（Computing the sum of all elements in an array (incorrectly)）**

- **错误写法 1（左侧）：`sum_incorrect_1`**

```cpp
export uniform float sum_incorrect_1(
    uniform int N,
    uniform float* x)
{
    float sum = 0.0f;
    foreach (i = 0 ... N)
    {
        sum += x[i];
    }
    return sum;
}
```

  - **错在哪里？** `sum` 的类型是 `float`（即默认的 `varying float`，**每个程序实例各自持有一个不同的变量副本**）。函数不能把多份不同的变量副本一起返回给调用方 C 代码，因为 C 代码只期望接收**单个**标量 `float`（`uniform float`）返回值。
  - **结果**：**编译期类型错误**（compile-time type error）。

- **错误写法 2（右侧）：`sum_incorrect_2`**

```cpp
export uniform float sum_incorrect_2(
    uniform int N,
    uniform float* x)
{
    uniform float sum = 0.0f;
    foreach (i = 0 ... N)
    {
        sum += x[i];
    }
    return sum;
}
```

  - **错在哪里？** `sum` 的类型是 `uniform float`（**所有程序实例共享同一份变量副本**）。但循环体内的 `x[i]` 对每个程序实例而言都有不同的值——那么究竟该把哪一个值加进或写回 `sum` 呢？语义存在歧义。
  - **结果**：**编译期类型错误**（compile-time type error）。

### Slide 47 · 数组求和的正确写法：`reduce_add()` 与底层 AVX 等价实现

![Slide 47：用 ISPC 正确计算数组总和——各程序实例先无通信地累加私有部分和，再通过跨实例归约原语 reduce_add() 汇总为 uniform float，右侧给出等价的 C 语言 AVX intrinsics 实现](/assets/slides/lec03/slide-47.jpg)

**计算数组中所有元素之和——正确示范（Computing the sum of all elements in an array (correctly)）**

左侧 ISPC 正确代码：

```cpp
export uniform float sum_array(
    uniform int N,
    uniform float* x)
{
    uniform float sum;
    float partial = 0.0f;
    foreach (i = 0 ... N)
    {
        partial += x[i];
    }

    // reduce_add() is part of ISPC's cross
    // program instance standard library
    sum = reduce_add(partial);

    return sum;
}
```

- **执行机制解读**：
  1. **私有部分和累加（无通信）**：在 `foreach` 循环内，每个程序实例各自在私有寄存器 `partial`（`varying float`）中累加自己所负责元素的部分和，全程没有任何跨实例通信；
  2. **跨实例归约**：循环结束后，调用 ISPC 标准库提供的跨程序实例通信原语 `reduce_add(partial)`，将所有实例的部分和相加。`reduce_add()` 返回一个 **`uniform float`**，对 Gang 中所有程序实例都呈现相同的总和结果，从而合法返回给 C/C++ 调用者。

- **底层等价实现（右侧 C + AVX intrinsics）**：左侧 ISPC 代码的实际执行方式，与下面这段手写 AVX 向量内建函数的 C 代码高度相似（\*）：

```cpp
float sum_summary_AVX(int N, float* x) {

    float tmp[8]; // assume 16-byte alignment
    __mm256 partial = _mm256_broadcast_ss(0.0f);

    for (int i=0; i<N; i+=8)
        partial = _mm256_add_ps(partial, _mm256_load_ps(&x[i]));

    _mm256_store_ps(tmp, partial);

    float sum = 0.f;
    for (int i=0; i<8; i++)
        sum += tmp[i];

    return sum;
}
```

> 底部星号自测（\* **Self-test**）：如果你能够理解为什么右侧这段 AVX 实现**严格正确地实现了左侧 ISPC Gang 抽象的语义**，那么你就已经真正掌握了 ISPC！（注：原片伪代码中 `__mm256`、`16-byte alignment` 及 `_mm256_broadcast_ss(0.0f)` 均为教学示意简写，真实 AVX 头文件写法分别为 `__m256`、32 字节对齐及 `_mm256_set1_ps(0.0f)`。）

### Slide 48 · ISPC 跨程序实例标准库通信原语

![Slide 48：ISPC 跨程序实例标准库通信原语列表——reduce_add、reduce_min、broadcast 与 rotate](/assets/slides/lec03/slide-48.jpg)

**ISPC 的跨程序实例操作（ISPC's cross program instance operations）**

ISPC 标准库提供了一组用于在同一个 Gang 的不同程序实例之间交换或聚合数据的原语：

- **求 Gang 内所有程序实例中某变量之和**：
  ```cpp
  uniform int64 reduce_add(int32 x);
  ```
- **求 Gang 内所有程序实例中某变量的最小值**：
  ```cpp
  uniform int32 reduce_min(int32 a);
  ```
- **将指定编号实例的值广播给 Gang 中的所有实例**：
  ```cpp
  int32 broadcast(int32 value, uniform int index);
  ```
- **循环移位通信**：对所有实例 $i$，将实例 $i$ 中的 `value` 传递给实例 `(i + offset) % programCount`：
  ```cpp
  int32 rotate(int32 value, uniform int offset);
  ```

### Slide 49 · ISPC 深度辨析：抽象（SPMD）vs. 实现（SIMD）

![Slide 49：ISPC 的抽象与实现深度对照——上层是 SPMD 编程模型，底层是编译器生成的 SIMD 向量指令与掩码控制流，uniform 关键字使部分实现细节透出抽象边界](/assets/slides/lec03/slide-49.jpg)

**ISPC：抽象 vs. 实现（ISPC: abstraction vs. implementation）**

- **单程序多数据（SPMD）编程模型**（Single program, multiple data programming model）：
  - 程序员的**心智模型**是：运行一个 Gang，就相当于派生出 `programCount` 条独立的逻辑指令流（每条流拥有不同的 `programIndex` 值）；
  - 这就是**编程抽象**（programming abstraction）；
  - 程序完全围绕这一抽象来编写。
- **单指令多数据（SIMD）底层实现**（Single instruction, multiple data implementation）：
  - ISPC 编译器负责生成硬件向量指令（例如 x86 AVX2、ARM NEON）来承载一个 ISPC Gang 所执行的全部逻辑；
  - ISPC 编译器自动处理**条件分支控制流到向量指令的映射**（即通过给向量通道加执行掩码 masking vector lanes 来实现，正如你在 Assignment 1 中手工编写向量掩码所做的那样）。
- **ISPC 语义的微妙之处**（Semantics of ISPC can be tricky）：
  - SPMD 抽象与 `uniform` 修饰符的结合，使得底层的实现细节在一定程度上“透出”了抽象边界（*allows implementation details to peek through abstraction a bit*）。

### Slide 50 · SPMD 编程模型总结

![Slide 50：SPMD 编程模型总结——单控制流调用 SPMD 函数后并行运行多个逻辑控制流实例，函数返回后恢复单线程控制流](/assets/slides/lec03/slide-50.jpg)

**SPMD 编程模型总结（SPMD programming model summary）**

- **SPMD** = “单程序，多数据”（single program, multiple data）；
- **核心范式**：定义**一个函数**，随后在不同输入参数（或不同实例编号）上**并行运行该函数的多个实例**。
- **执行流图解**：
  1. **单控制流**（Single thread of control）顺序向下执行；
  2. **调用 SPMD 函数**（Call SPMD function）；
  3. **SPMD 并行执行期**（虚线框内多条并行箭头）：同一函数的多个实例并发运行（对应多条逻辑控制流，multiple logical threads of control）；
  4. **SPMD 函数返回**（SPMD function returns）；
  5. **恢复单控制流**（Resume single thread of control）。

---

## 七、迈向多核与更高层级的数据并行抽象（Slides 51–56）

### Slide 51 · ISPC `task` 抽象：从单核 SIMD 扩展到多核并行

![Slide 51：ISPC 任务（task）抽象——Gang 仅映射到单核单线程的 SIMD 指令，而 task 抽象用于跨越多个 CPU 核心实现多核并行](/assets/slides/lec03/slide-51.jpg)

**ISPC 任务（ISPC tasks）**

- 前文讨论的 **ISPC Gang 抽象**，底层是通过运行在**单个 x86 CPU 核心上的单条线程内执行的 SIMD 指令**来实现的（注：原片 `"within on thread"` 为 `"within one thread"` 笔误）；
- 因此，前面所有幻灯片展示的 ISPC 代码，在斯坦福教学集群 `myth` 机器的四个 CPU 核心上，**实际只会用到其中一个核心**！
- 为了获得真正的多核并行能力，ISPC 还提供了另一层抽象——**`task`**（任务），用于将多个 Gang 调度到多个 CPU 核心上并行执行。具体用法（如 `launch` 与 `sync`）将在你完成 **Assignment 1** 时通过阅读文档与动手实践深入掌握。

### Slide 52 · 反思数据并行思维：ISPC 的高层表达力与底层暴露

![Slide 52：对并行数据操作思维的反思——foreach 接近逐元素独立描述，但 uniform、跨实例原语及 programIndex/programCount 的暴露使 ISPC 本质上仍是低级语言](/assets/slides/lec03/slide-52.jpg)

**思考如何并行操作数据（Thinking about operating on data in parallel?）**

- 在许多简单场景下，使用 ISPC `foreach` 可以让程序员几乎像写串行代码一样组织程序（如右侧 `ispc_function` 所示）：
  - 程序员几乎可以把代码自然地解释为：**“相互独立地，对输入数组中的每一个元素……执行这段计算……”**
- **但存在若干例外情况**（Exceptions）：
  - `uniform` 共享变量；
  - 跨程序实例操作（标准库中的原语，例如 `reduce_add`）。
- **ISPC 本质上是一门低级编程语言（low-level programming language）**：由于它直接向程序员暴露了 `programIndex` 和 `programCount`，允许程序员精细掌控每个程序实例执行什么工作、访问哪些数据，因此带来了两面性：
  - 程序员可能写出**输出未定义的程序**（如 Slide 45）；
  - 程序员也可能写出**仅在特定 `programCount` 下才正确**的程序（缺乏可移植性）。

右侧示例代码与 Slide 43 一致（修正了大小写）：

```cpp
export void ispc_function(
    uniform int N,
    uniform float* x,
    uniform float* y)
{
    foreach (i = 0 ... N)
    {
        float val = x[i];
        float result;

        // do work here to compute
        // result from val

        y[i] = result;
    }
}
```

### Slide 53 · 底层能力的双刃剑：3 步对数归约实现 `vec8product()`

![Slide 53：高级跨实例协作示例 vec8product()——利用 shift 原语与 programIndex 条件判断，在 lg(8) = 3 步内并行算出 8 个数组元素的连乘积](/assets/slides/lec03/slide-53.jpg)

**但暴露底层细节也能表达非常高级的协作算法（But can express very advanced cooperation）**

下面这段程序展示了如何显式利用 `programIndex` 和跨通道移位原语 `shift()`，在仅 $\lg(8) = 3$ 步内并行计算出 8 元素数组所有元素的连乘积（树形并行归约，假定 Gang 大小严格为 8）：

```cpp
// compute the product of all eight elements in the
// input array. Assumes the gang size is 8.
export void vec8product(
    uniform float* x,
    uniform float* result)
{
    float val1 = x[programIndex];
    float val2 = shift(val1, 1);

    if (programIndex % 2 == 0)
        val1 = val1 * val2;

    val2 = shift(val1, 2);
    if (programIndex % 4 == 0)
        val1 = val1 * val2;

    val2 = shift(val1, 4);
    if (programIndex % 8 == 0) {
        *result = val1 * val2;
    }
}
```

- **三步归约过程追踪**：
  1. **第 1 步（跨距 1）**：`shift(val1, 1)` 将相邻元素右移对齐，偶数实例 `0, 2, 4, 6` 分别算出 $x_0 x_1$、$x_2 x_3$、$x_4 x_5$、$x_6 x_7$；
  2. **第 2 步（跨距 2）**：`shift(val1, 2)` 将结果对齐，实例 `0, 4` 分别算出 $x_0 x_1 x_2 x_3$ 与 $x_4 x_5 x_6 x_7$；
  3. **第 3 步（跨距 4）**：`shift(val1, 4)` 将两半乘积对齐，实例 `0` 计算出全部 8 个元素的总乘积并写入 `*result`。

> 注：原片代码第 17 行多出一枚多余右大括号 `}`、倒数第 3 行缺分号，此处展示已修正语法以便阅读。这段代码同时印证了 Slide 52 的观察：它高度精巧高效，但也强依赖于 `programCount == 8` 的底层假设。

### Slide 54 · 思想延伸（一）：如果 ISPC 不暴露 `programIndex` 与 `programCount`

![Slide 54：更高层抽象设想一——若语言禁止访问 programIndex 和 programCount 而只保留 foreach，程序员几乎无需再思考程序实例，foreach 之外的所有逻辑必然都是 uniform 的](/assets/slides/lec03/slide-54.jpg)

**如果 ISPC 不试图成为一门低级语言呢？（But what if ISPC was not trying to be a low-level language?）**

- **设想方案**：修改语言规范，**不再允许访问 `programIndex` 和 `programCount`**；
- 要求程序员只通过 `foreach` 表达并行计算；
- **结果**：程序员几乎完全不再需要考虑“程序实例（program instances）”的概念了！
  - **思考题**：在这种情况下，**处于 `foreach` 之外的一切值和逻辑都必然是 `uniform` 的。为什么？**
  - **解答提示**：因为在没有 `programIndex` 等实例标识之前，所有程序实例从函数入口拿到完全相同的输入参数 `N, x, y`，执行完全相同的确定性指令序列（如 `int twoN = 2 * N;`），没有任何渠道能产生实例间的差异；直到进入 `foreach (i = 0 ... twoN)` 后，迭代变量 `i` 才引入各实例不同的数据视图！

右侧示意代码（函数参数与 `twoN` 甚至无需再手写 `uniform` 关键字，全由编译器自动识别为 uniform，以红色高亮）：

```cpp
export void ispc_function(
    int    N,
    float* x,
    float* y)
{
    int twoN = 2 * N;

    foreach (i = 0 ... twoN)
    {
        float val = x[i];
        float result;

        // do work here to compute
        // result from val

        y[i] = result;
    }
}
```

### Slide 55 · 思想延伸（二）：消除数组索引——集合映射 `map` 与 NumPy / PyTorch

![Slide 55：更高层抽象设想二——彻底取消循环与数组下标索引，对集合数据结构应用高阶函数 map，类比 NumPy 与 PyTorch 的数组向量化编程模型](/assets/slides/lec03/slide-55.jpg)

**另一种更进一步的抽象方案（Another alternative）**

- **甚至彻底禁止数组下标索引！**（*Don't even allow array indexing!*）
- 针对某个“**集合**（collection）”数据结构中的每一个元素，分别调用一次纯粹的元素级计算函数；
- 程序员**既不写任何循环，也不执行任何数据索引操作**（从而在语言层面彻底杜绝 Slide 45 那样的下标越界与写-写竞争！）：

```cpp
float dowork(float x) {
    // do work here to compute
    // result from x
}

Collection x; // data structure of N

// invoke doWork for all elements of x,
// placing results in collection y
Collection y = map(doWork, x, y);
```

- **这一模型对于熟悉 NumPy、PyTorch 等框架的程序员而言应当再熟悉不过了，对吗？**（*This model should be very familiar to NumPy, PyTorch, etc. programmers, right?*——注：原片 `"very family"` 为 `"very familiar"` 笔误，红色箭头指向下方 Python/NumPy 示例）：

```python
import numpy as np

def addOne(i):
    return i+1
mapAddOne = np.vectorize(addOne);

X = np.arange(15) # create numPy array [0, 1, 2, 3, ...]
Y = np.arange(15) # create numPy array [0, 1, 2, 3, ...]

Z = X + Y;             # Z = [0, 2, 4, 6, ... ]
Zplus1 = mapAddOne(Z); # Zplus1 = [1, 3, 5, 7, ... ]
```

- 关于这类更高层级的数据并行抽象与现代框架，本课程后续还会有大量深入展开（*Much more on this to come*）。

### Slide 56 · 本讲核心总结

![Slide 56：Lecture 3 总结——编程模型为组织并行程序提供思维方式与抽象，允许对应多种合法的底层实现，贯穿本课程始终应坚持“抽象 vs. 实现”视角](/assets/slides/lec03/slide-56.jpg)

**本讲总结（Summary）**

- **编程模型**（Programming models）为程序员提供了组织并行程序结构的思维框架；
- 它们提供的是一种**抽象**（abstractions），同一种抽象允许存在**多种合法的底层实现**（multiple valid implementations）；
- 在本课程余下的全部内容中，**希望你始终带着“抽象 vs. 实现（abstraction vs. implementation）”的视角去思考每一个并行系统与程序。**

---

## 八、延伸衔接：本讲在三大经典并行编程抽象中的定位

结合本讲与下一讲（[Lecture 4：并行编程思维与三大编程模型](../lec04-thoughtprocess/)）的知识脉络，ISPC（SPMD + `foreach`）以及 NumPy / PyTorch 式的集合映射（`map`）均归属于并行计算**三大经典编程抽象**中的**数据并行**（Data Parallel）分支。下表总结了三大抽象的语义边界，便于后续对比学习：

| 并行编程抽象 | 地址空间与通信方式 | 同步机制 | 典型硬件映射 | 代表语言与框架 |
| :--- | :--- | :--- | :--- | :--- |
| **共享地址空间**（Shared Address Space） | 所有线程共享同一全局虚拟地址空间，通过读写共享变量隐式通信 | 显式同步原语：互斥锁、条件变量、栅栏（Barrier）、原子操作 | 共享内存多核 CPU（SMP）、片上缓存一致性多核处理器 | Pthreads、C++ `std::thread`、OpenMP |
| **消息传递**（Message Passing） | 各进程拥有完全私有的地址空间，必须经由显式 `send` / `recv` 交换数据 | 阻塞式收发自带点对点同步，配合集合通信栅栏（`MPI_Barrier`、`AllReduce`） | 分布式内存集群、多节点超算、无硬件一致性互连系统 | MPI、NCCL |
| **数据并行**（Data Parallel / SPMD） | 对数据集合的各元素执行同一函数或核程序，局部状态各自私有，按需借助结构化跨实例原语通信 | 隐式同步为主：`foreach` 结束、SPMD 函数返回汇合，或规约原语（如 `reduce_add`） | CPU SIMD 向量单元、GPU SM / Warp（SIMT）、专用张量加速器 | ISPC、CUDA、NumPy、PyTorch、Halide |
