本讲为斯坦福大学 CS149（Parallel Computing，Fall 2025）第 6 讲 **《性能优化（下）：局部性、通信与竞争》（Performance Optimization Part II: Locality, Communication, and Contention）** 的完整逐页精译。本讲聚焦并行程序性能工程中最核心的系统级瓶颈——处理器之间以及处理器与存储器之间的**通信开销（Communication）**与**资源竞争（Contention）**，系统剖析共享地址空间与消息传递模型的底层实现、广义存储层级、带宽受限执行、算术强度（Arithmetic Intensity）、固有通信与人为通信（Inherent vs. Artifactual Communication）、4C 缓存失效模型、分块（Blocking/Tiling）、循环融合（Loop Fusion）、数据布局与伪共享（False Sharing），并给出建立性能高水位线（High Watermarks）、Roofline 建模、硬件性能计数器分析与问题规模缩放（Scaling）的完整实战方法论。

## 1. 课程目标与共享地址空间的硬件实现（Slides 1–9）

本讲围绕两大主线展开：
1. **降低通信成本的技术**：包括处理器核心之间的通信，以及处理器与多级存储系统之间的通信。
2. **通用并行程序性能分析与优化技巧**：如何定量定位计算、内存带宽或同步瓶颈，并规避规模缩放分析中的常见陷阱。

到目前为止，课程中我们一直假设所有处理器都连接到一个提供**单一共享地址空间（Single Shared Address Space）**抽象的内存系统。然而，这一简洁编程抽象在现代计算机硬件上的底层实现极为复杂。

![Slide 4：现代多核处理器中共享内存地址空间抽象的底层层级实现——Core 1 至 Core 8 各自拥有私有 L1（32 KB）与 L2（256 KB）缓存，共享片上 L3 缓存（20 MB），并通过内存控制器访问 32 GB DRAM；单条 load 指令可能触发跨多级缓存与主存的复杂操作序列](/assets/images/perfopt2_s04.png)

如上图（Slide 4）所示，一条看似简单的汇编指令“将地址 `X` 中存储的值加载到寄存器 `R0`”，在硬件上可能需要依次查询私有 L1 缓存（32 KB）、私有 L2 缓存（256 KB）、共享 L3 缓存（20 MB），若全部未命中还需跨片上互连网络向内存控制器发起事务，从 DRAM（32 GB）中取回数据。

### 1.1 片上互连架构：环形总线 vs. 交叉开关（Slides 5–7）

在共享地址空间硬件架构中，任意处理器都可以直接引用任意内存地址，但不同处理器在物理互连拓扑上差异显著：

- **环形互连（Ring Interconnect）——以 Intel Core i7（Kaby Lake / Sandy Bridge）为例**：
  - Intel 从 Sandy Bridge 微架构起引入片上环形互连，将 4 个核心、集成 GPU、系统代理（System Agent / 内存控制器）与 4 个分布式 L3 缓存切片（L3 Cache Slice，每片 2 MB）连接在一起。
  - 物理上包含 **4 条独立环路**，分别承载四类消息：
    - `request`（请求环）
    - `snoop`（监听一致性环）
    - `ack`（确认应答环）
    - `data`（数据环，位宽 32 字节）
  - 共有 **6 个互连节点**（4 个 L3 缓存切片 + System Agent + Graphics），每个 L3 缓存 Bank 与环形总线双向相连两次。
  - 在 3.4 GHz 主频下，当每个核心都访问其物理上最近的本地 L3 切片时，核心到 L3 的理论峰值带宽可达 **$\approx 435\text{ GB/s}$**。
- **交叉开关互连（Crossbar Interconnect）——以 SUN Niagara 2（UltraSPARC T2）为例**：
  - 8 核处理器通过片上交叉开关（Crossbar Switch / CCX）直接连接 4 个 L2 缓存 Bank 与 4 个内存控制器。
  - Crossbar 实现了所有核心与所有缓存 Bank 之间的点对点直连，但硬件面积代价高昂：**交叉开关本身占据的芯片面积几乎与一颗处理器核心相当**，难以随核心数无限扩展。

### 1.2 非统一内存访问（NUMA）与共享地址空间模型总结（Slides 8–9）

在现代多插槽（Multi-Socket）服务器配置中（如 Socket 0 包含 Core 1–4 及本地内存控制器/DRAM，Socket 1 包含 Core 5–8 及本地内存控制器/DRAM，两路之间通过片间互连网络通信），系统呈现出显著的**非统一内存访问（Non-Uniform Memory Access, NUMA）**特性：
- 不同处理器核心访问同一内存地址 `X` 的**延迟（Latency）**不同；
- 同一内存位置向不同 CPU 核心提供数据的**带宽（Bandwidth）**也可能不同。
- **重要实践注记**：即便在单插槽（Single-Socket）多核芯片上，实际上也存在类似 NUMA 的物理效应——不同 L3 缓存切片在环形或网格互连上到各个核心的物理跳数（距离）并不相同。

**共享地址空间模型总结（Slide 9）**：
- **通信抽象**：线程通过读写共享地址空间中的变量进行隐式通信，并借助锁（Locks）、原子操作（Atomic Ops）等同步原语协调执行；它是单处理器编程模型的自然逻辑延伸（但在 NUMA 硬件上仍必须显式推理数据局部性才能获得高性能）。
- **硬件支持成本**：需要复杂的硬件机制（互连网络、缓存一致性协议等）确保任意核心都能高效加载和存储任意地址；将其扩展至超大规模核心数成本高昂（这也是高核心数服务器处理器价格昂贵的核心原因之一）。

---

## 2. 消息传递模型与显式通信实战（Slides 10–23）

在共享地址空间模型中，线程通过读写共享变量进行隐式通信。现在我们考察另一种将处理器间通信完全**显式化**的编程抽象——**消息传递（Message Passing）**。

### 2.1 消息传递抽象与集群实现（Slides 11–13）

- **抽象语义（图例源自 Culler, Singh, Gupta）**：
  - 每个线程（或进程）运行在各自独立的**私有地址空间（Private Address Space）**中，无法直接访问其他线程的变量。
  - 线程之间交换数据的唯一途径是显式调用收发原语：
    - `send(X, 2, my_msg_id)`：将本地变量 `X` 的内容作为消息发送给线程 2，并附带可选的消息标识标签（Tag）`my_msg_id`。
    - `recv(Y, 1, my_msg_id)`：接收来自线程 1、标签为 `my_msg_id` 的消息，并将其内容写入本地变量 `Y`。
  - 课堂上常以传统平信投递（Snail Mail）作类比来说明其显式寻址与异步封装语义：发件人必须明确指定收件人地址与信件内容，彼此无法直接读写对方私有的存储空间。
- **硬件实现优势**：
  - 硬件**无需**为所有处理器构建全局统一共享地址空间，只需提供节点间收发消息的网络机制（例如通过 InfiniBand 高速网络互连的商用工作站集群）。
  - 因此，消息传递成为分布式集群与超级计算机（如 MPI 生态）的主流并行编程模型。

### 2.2 案例研究：消息传递版 2D 网格求解器（Slides 14–19）

回顾此前课程中的 $N \times N$ 网格求解器（Red-Black 迭代求解）：并行更新所有红色网格点，完成后并行更新所有黑色网格点（满足对相邻红点的依赖），重复迭代直至收敛。

当我们在两台机器组成的集群或 4 个独立地址空间的线程上运行该求解器时，原本全局共享的二维数组被划分为 4 份独立的私有数组分配（分别位于 Thread 1–4 的私有地址空间中）。为了正确计算边界行，必须引入**数据复制（Data Replication）**与**幽灵单元（Ghost Cells）**：
- **Ghost Cells**：从远程地址空间复制而来的边界网格单元，其权威数据通常被称为由相邻线程“拥有（Owned）”。
- 例如，红点更新完毕后，Thread 1 和 Thread 3 各向 Thread 2 发送一行边界数据，Thread 2 将其存入自己私有数组 `local_data` 的第 `0` 行与第 `rows_per_thread+1` 行，从而在下一阶段独立更新黑点。

Thread 2 接收幽灵行的逻辑（Slide 17）：

```cpp
float* local_data = allocate(N+2, rows_per_thread+2);
int tid = get_thread_id();
int bytes = sizeof(float) * (N+2);
// receive ghost row cells (white dots)
recv(&local_data[0], bytes, tid-1);
recv(&local_data[rows_per_thread+1], bytes, tid+1);
// Thread 2 now has data necessary to perform
// its future computation
```

完整的消息传递求解器伪代码（Slide 18，源自 Culler, Singh, and Gupta）：

```cpp
int N;
int tid = get_thread_id();
int rows_per_thread = N / get_num_threads();
float* localA = allocate(rows_per_thread+2, N+2);
// assume localA is initialized with starting values
// assume MSG_ID_ROW, MSG_ID_DONE, MSG_ID_DIFF are constants used as msg ids
//////////////////////////////////////
void solve() {
  bool done = false;
  while (!done) {

    float my_diff = 0.0f;
    if (tid != 0)
       send(&localA[1,0], sizeof(float)*(N+2), tid-1, MSG_ID_ROW);
    if (tid != get_num_threads()-1)
       send(&localA[rows_per_thread,0], sizeof(float)*(N+2), tid+1, MSG_ID_ROW);

    if (tid != 0)
       recv(&localA[0,0], sizeof(float)*(N+2), tid-1, MSG_ID_ROW);
    if (tid != get_num_threads()-1)
       recv(&localA[rows_per_thread+1,0], sizeof(float)*(N+2), tid+1, MSG_ID_ROW);

    for (int i=1; i<rows_per_thread+1; i++) {
       for (int j=1; j<n+1; j++) {
         float prev = localA[i,j];
         localA[i,j] = 0.2 * (localA[i-1,j] + localA[i,j] + localA[i+1,j] +
                              localA[i,j-1] + localA[i,j+1]);
       my_diff += fabs(localA[i,j] - prev);
     }
  }
  if (tid != 0) {
     send(&mydiff, sizeof(float), 0, MSG_ID_DIFF);
     recv(&done, sizeof(bool), 0, MSG_ID_DONE);
  } else {
     float remote_diff;
     for (int i=1; i<get_num_threads()-1; i++) {
        recv(&remote_diff, sizeof(float), i, MSG_ID_DIFF);
        my_diff += remote_diff;
     }
     if (my_diff/(N*N) < TOLERANCE)
       done = true;
     for (int i=1; i<get_num_threads()-1; i++)
       send(&done, sizeof(bool), i, MSD_ID_DONE);
  }
  }
}
```

> **代码细节注记**：上述伪代码忠实保留自课程幻灯片（源自 Culler, Singh, Gupta 教材）。实际工程实现时需修正伪代码中的几处笔误：`n+1` 应为 `N+1`、`mydiff` 应为 `my_diff`、`MSD_ID_DONE` 应为 `MSG_ID_DONE`，且汇总与广播循环上界应为 `i < get_num_threads()`（覆盖最后一个线程 `P-1`）。

**消息传递示例要点（Slide 19）**：
- **计算**：数组索引完全相对于线程的本地私有地址空间；
- **通信**：通过显式 `send`/`recv` 实现，并天然采用**批量传输（Bulk Transfer）**——一次发送整行而非单个元素；
- **同步**：同样通过收发消息完成（所有工作线程将局部误差 `my_diff` 发给线程 0，线程 0 汇总判定收敛条件 `my_diff/(N*N) < TOLERANCE` 后将 `done` 标志发回各线程；可用类似模式用消息构造互斥锁、路障 Barrier 与事件标志）。

### 2.3 同步阻塞通信的死锁问题与异步非阻塞通信（Slides 20–23）

**同步（阻塞式）`send` 与 `recv` 的语义（Slide 20）**：
- `send(foo)`：将发送方缓冲区 `foo` 拷入网络缓冲区并发出消息，**直到收到接收方已将数据完整写入接收地址空间的确认（ack）后才返回**。
- `recv(bar)`：等待消息到达，将数据拷入接收方缓冲区 `bar`，向发送方发回确认 `ack`，随后返回。

**死锁陷阱（Slide 21）**：如果 Slide 18 中的求解器使用同步阻塞 `send`/`recv`，程序会立即发生**死锁（Deadlock）**！原因是所有线程都在调用 `recv()` 之前先执行 `send()`，导致每个线程都阻塞等待邻居进入 `recv()` 发回 `ack`，形成环形等待，无人能推进到接收阶段。

**奇偶交替防死锁方案（Slide 22）**：在保留同步阻塞 `send`/`recv` 的前提下，通过按线程编号奇偶配对打破循环等待——偶数编号线程先发后收，奇数编号线程先收后发：

```cpp
int N;
int tid = get_thread_id();
int rows_per_thread = N / get_num_threads();
float* localA = allocate(rows_per_thread+2, N+2);
// assume localA is initialized with starting values
// assume MSG_ID_ROW, MSG_ID_DONE, MSG_ID_DIFF are constants used as msg ids
//////////////////////////////////////
void solve() {
  bool done = false;
  while (!done) {

    float my_diff = 0.0f;
    if (tid % 2 == 0) {
       sendDown(); recvDown();
       sendUp();   recvUp();
    } else {
       recvUp();   sendUp();
       recvDown(); sendDown();
    }
    for (int i=1; i<rows_per_thread-1; i++) {
       for (int j=1; j<n+1; j++) {
         float prev = localA[i,j];
         localA[i,j] = 0.2 * (localA[i-1,j] + localA[i,j] + localA[i+1,j] +
                              localA[i,j-1] + localA[i,j+1]);
       my_diff += fabs(localA[i,j] - prev);
     }
  }
  if (tid != 0) {
     send(&mydiff, sizeof(float), 0, MSG_ID_DIFF);
     recv(&done, sizeof(bool), 0, MSG_ID_DONE);
  } else {
     float remote_diff;
     for (int i=1; i<get_num_threads()-1; i++) {
        recv(&remote_diff, sizeof(float), i, MSG_ID_DIFF);
        my_diff += remote_diff;
     }
     if (my_diff/(N*N) < TOLERANCE)
       done = true;
     if (int i=1; i<gen_num_threads()-1; i++)
       send(&done, sizeof(bool), i, MSD_ID_DONE);
  }
  }
}
```

**非阻塞（异步）`send` 与 `recv`（Slide 23）**：
- `h1 = send(foo)`：调用**立即返回**句柄 `h1`，底层通信库在后台与应用线程并发执行缓冲区拷贝与网络发送；在此期间调用线程可以执行其他计算任务（实现通信与计算重叠），但在调用 `checksend(h1)` 确认发送完成前，**禁止修改 `foo` 缓冲区**。
- `h2 = recv(bar)`：向通信库登记接收意图并**立即返回**句柄 `h2`；调用线程可继续计算，直到调用 `checkrecv(h2)` 确认接收完成后，才可安全读取 `bar` 中的数据。

---

## 3. 广义存储层级、带宽受限执行与算术强度（Slides 24–30）

讨论“通信”时，绝不仅仅指多机集群间的网络消息，还包括**片上核心之间、核心与各级缓存之间、核心与主存之间**的数据搬运。

### 3.1 将并行系统视为广义存储层级（Slide 25）

从单个处理器的视角出发，整个并行计算系统构成一条**广义存储层级（Extended Memory Hierarchy）**：

| 层级（由近及远） | 物理位置 | 延迟 / 带宽 / 容量特征 |
| :--- | :--- | :--- |
| 寄存器（Reg） | 核心内部 | 延迟最低、带宽最高、容量最小 |
| 本地 L1 缓存（Local L1） | 核心私有 | 极低延迟、极高带宽 |
| 本地 L2 缓存（Local L2） | 核心私有 | 较低延迟、高带宽 |
| 其他核心的 L2 / 共享 L3 缓存 | 片上互连 | 中等延迟与带宽（含一致性开销） |
| 本地主存（Local Memory / DRAM） | 本机内存控制器 | 较高延迟、有限内存总线带宽、大容量 |
| 远程内存（1 跳网络 / $N$ 跳网络） | 集群其他节点 | 延迟最高、带宽最低、容量最大 |

核心原则：**凡是无法在当前本地层级满足的访存请求，都会触发向下一层级的“通信”**。因此，管理数据局部性（Locality）以减少跨层级通信量，在存储金字塔的每一个层次都至关重要。

### 3.2 CPU-内存通信时间线与带宽饱和（Slides 26–29）

单次缓存未命中的 `load` 请求包含完整时间线（Slide 26）：处理器发射 `load` 指令 $\to$ L1 缓存查询未命中 $\to$ L2 缓存查询未命中 $\to$ 向主存发出请求 $\to$ 内存经由内存总线传回整个缓存行（Cache Line） $\to$ 将目标数据送入处理器寄存器。

回顾第 3 讲的**带宽受限执行（Memory Bandwidth-Bound Execution）**模型（Slides 27–28）：当处理器每加载一个缓存行仅执行 2 条算术指令时，内存总线在 100% 的时间内都在满载传输数据（带宽饱和），处理器核心则出现大量红色停顿区（Stall），被迫等待数据返回。

> **稳态带宽受限定理（Slide 28）**：在带宽饱和的稳态（Steady State）下，处理器核心的利用率**仅取决于核心指令吞吐率与内存总线带宽之比**，而**与内存访问延迟（Latency）或允许并发在途（Outstanding）的访存请求数量无关**（前提是已有足够并发度掩盖延迟并打满总线）。

**针对带宽时间线的四个核心思考题（Slide 29）**：
1. **如何从图中判断内存总线已被完全打满？** 观察时间轴上代表“内存总线传输缓存行”的色块首尾无缝衔接、占满 100% 时间，不存在总线空闲间隙。
2. **在请求流水化且总线带宽不变的前提下，更高的内存延迟在图上如何体现？** 从 `load` 发出到对应数据开始在总线上返回之间的水平时间跨度（延迟箭头）拉长，但稳态下总线依然被连续排满，总体吞吐速率不变。
3. **若提高内存总线带宽，图形如何变化？** 每个缓存行占用总线的传输时间块变窄，单位时间内可供消费的数据增多，核心停顿区（红区）缩短，算术指令完成速率同比上升，直到切换为计算受限。
4. **若大幅提高每条 `load` 对应的算术指令数，处理器还会停顿吗？** 当算术执行时间超过单次缓存行在总线上的传输时间后，核心将不再因等待数据而停顿，总线出现空闲间隙，程序从内存带宽受限转为计算受限。

### 3.3 算术强度（Arithmetic Intensity, Slide 30）

**算术强度（Arithmetic Intensity）**定量刻画程序在每单位通信量上执行的计算量：

$$\text{Arithmetic Intensity} = \frac{\text{计算量（如指令数或浮点运算数 FLOPs）}}{\text{通信量（如搬运字节数 Bytes）}}$$

- 其倒数 $1 / \text{Arithmetic Intensity}$ 即为**通信计算比（Communication-to-Computation Ratio）**。
- 当分子为计算执行时间特征时，该比值直接反映代码对平均内存带宽的需求。
- 现代并行处理器的峰值计算能力与可用内存带宽之比极高（如第 3 讲中的逐元素向量乘法），因此必须追求**高算术强度（低通信计算比）**才能充分释放硬件算力。

---

## 4. 固有通信 vs. 人为通信与缓存失效机制（Slides 31–40）

并行程序产生通信的原因可分为两大本质类别：**固有通信（Inherent Communication）**与**人为通信（Artifactual Communication）**。

### 4.1 固有通信与任务分配优化（Slides 32–34）

**固有通信**是指在给定算法与任务分配方案下，处理器之间为完成计算**在数学和逻辑上必须发生的信息交换**（假设拥有无限大缓存与最小粒度数据传输）。例如消息传递网格求解器中相邻线程交换的幽灵行即为固有通信。

优秀的**任务分配（Assignment）**策略可以显著降低固有通信、提高算术强度。以 $P$ 个处理器求解 $N \times N$ 二维网格为例：

| 分配策略 | 每处理器计算元素数 | 每处理器通信元素数 | 算术强度（计算 / 通信） | 扩展性评价 |
| :--- | :---: | :---: | :---: | :--- |
| **1D 交错分配（1D Interleaved）** | $\approx N^2 / P$ | $\approx 2 N^2 / P$ | $= 1/2$（常数） | 极差：每行上下邻居均在其他核，通信与计算同阶 |
| **1D 分块分配（1D Blocked）** | $\approx N^2 / P$ | $\approx 2N$ | $\propto N / P$ | 随 $P$ 线性下降：单核计算缩小 $P$ 倍但行宽 $N$ 不变 |
| **2D 分块分配（2D Blocked）** | $N^2 / P$ | $4 N / \sqrt{P}$ | $\propto N / \sqrt{P}$ | **渐近最优**：通信开销仅随 $P$ 亚线性增长，充分捕获二维空间局部性 |

### 4.2 人为通信与缓存行遍历失效案例（Slides 35–40）

**人为通信（Artifactual Communication）**是指除固有通信之外的所有额外数据搬运，源于计算机系统底层硬件实现的物理约束（有限缓存容量、固定传输粒度、缓存替换与一致性协议等）。

下面考察缓存行为引发的典型人为通信（Slides 37–39）：假设二维网格按**行主序（Row-Major）**存储，每个缓存行（Cache Line）容纳 **4 个网格元素**，缓存总容量仅为 **24 个元素（6 个缓存行）**。

![Slide 39：行主序遍历二维网格时的缓存容量失效分析——假设缓存行为 4 个元素、缓存容量为 6 个缓存行（24 个元素），当处理完第一行进入第二行首个输出点时，先前读取过的元素 (0,1)、(1,1)、(2,1)、(0,2)、(2,2) 已被逐出缓存，导致每计算 4 个输出元素必须重新加载 3 个缓存行](/assets/images/perfopt2_s39.png)

如上图（Slide 39）所示，行主序遍历的问题在于**同一数据两次访问之间的时间间隔（复用距离）过长**：当扫描完第一行全部 $N$ 个元素后，缓存中仅残留第一行末尾的 6 个缓存行；待折返处理第二行左侧首个输出元素（红点）时，此前明明访问过的邻域元素 `(0,1), (1,1), (2,1), (0,2), (2,2)` 早已被逐出缓存！结果该程序**每计算 4 个输出元素就必须从主存加载 3 个缓存行（12 个元素）**，造成大量人为容量失效通信。

**人为通信的典型硬件成因（Slide 40）**：
1. **系统存在最小数据传输粒度（Minimum Transfer Granularity）**：当程序仅需读取 1 个 4 字节 `float` 时，内存系统必须搬运整个 64 字节缓存行，引发 **$16\times$ 的额外通信量**。
2. **系统写策略引发的非必要读取（Write-Allocate 开销）**：当程序连续向内存写入 16 个 4 字节 `float`（完整覆盖整个 64 字节缓存行）时，常规写分配（Write-Allocate）缓存会先将该 64 字节缓存行从主存读入缓存，再全部覆写，随后写回主存——原本完全不需要的读操作带来了 **$2\times$ 的总带宽开销**。
3. **有限的本地复制容量（Finite Replication Capacity）**：缓存容量过小，无法在两次复用之间留存工作集，导致相同数据被反复从主存加载（即容量失效 Capacity Misses）。

### 4.3 延伸总结：4C 缓存失效分类、数据布局与伪共享

> **系统知识衔接注记**：在并行体系结构性能分析（包括 CS149 后续一致性章节与作业实战）中，上述人为通信与固有通信在缓存层面的表现统一归结为经典的 **4C 缓存失效（4C Cache Misses）** 分类，并与**内存数据布局（AoS vs. SoA）**及**伪共享（False Sharing）**紧密对应：

- **4C 缓存失效模型**：
  1. **冷失效 / 强制失效（Cold / Compulsory Miss）**：数据首次被访问时必然发生的加载，无法通过增大缓存消除，但可通过硬件/软件预取隐藏延迟。
  2. **容量失效（Capacity Miss）**：工作集超出缓存总容量导致数据被提前替换（如 Slide 39 行主序网格遍历），可通过**分块（Blocking）**与**循环融合（Loop Fusion）**消除。
  3. **冲突失效（Conflict Miss）**：在直接映射或有限路组相联（Set-Associative）缓存中，多个活跃地址映射到同一缓存组（Cache Set）引发相互驱逐（典型如步长为 2 的大幂次访问），可通过数组填充（Padding）或重排访问步长缓解。
  4. **通信 / 一致性失效（Communication / Coherence Miss）**：多核共享地址空间中，一个核心修改共享数据使其他核心缓存中的副本失效（Write-Invalidate）。它进一步分为**真共享（True Sharing，固有通信）**与**伪共享（False Sharing，人为通信）**。
- **AoS vs. SoA 数据布局与传输粒度利用率**：对应 Slide 40 的最小缓存行粒度问题。当结构体数组（Array of Structures, AoS）包含多个字段而内核只访问其中 1–2 个字段时，每个 64B 缓存行中充斥无用字段，浪费有效内存带宽并迫使 SIMD 单元执行低效的跨步聚集（Gather）；转换为数组结构体（Structure of Arrays, SoA）后，同一字段连续存放，实现 100% 缓存行有效利用率与满速连续 SIMD 加载。
- **伪共享（False Sharing）**：当不同处理器核心频繁修改位于**同一个 64 字节缓存行**内的**不同独立变量**（例如 `counters[tid]`）时，尽管逻辑上无数据依赖，硬件缓存一致性协议以缓存行为粒度维护所有权，导致该缓存行在多核 L1 缓存之间剧烈乒乓失效（Ping-Pong），制造大量人为通信与总线竞争。消除方法包括按 64 字节对齐填充（`alignas(64)`）或先在线程私有寄存器/栈变量中累加、循环结束后再一次性汇总。

---

## 5. 降低通信开销的核心优化技术（Slides 41–44）

### 5.1 分块（Blocking / Tiling）提升时间局部性（Slide 42）

**分块（Blocking）**通过重排计算遍历顺序，缩短同一数据两次访问之间的时间间隔，从而大幅削减容量失效。

![Slide 42：通过分块（Blocking）改变二维网格遍历顺序以提升时间局部性——在相同的 4 元素缓存行与 6 行（24 元素）缓存约束下，按竖条分块遍历后，完成首块第一行更新时相关缓存行仍完整驻留于缓存，使访存降至每计算 6 个输出元素仅加载 2 个缓存行](/assets/images/perfopt2_s42.png)

如上图（Slide 42）所示，在完全相同的硬件参数（行主序、4 元素/缓存行、24 元素/6 行缓存容量）下，将逐行全宽扫描改为**分块竖条遍历顺序**：先自上而下处理左侧宽度为 6 个输出元素的竖直条带（每行仅跨 2 个缓存行），再处理右侧条带。这样在向下推进到下一行时，上方两行刚访问过的 4 个缓存行仍稳稳留在容量为 6 行的缓存中！最终，程序仅需**每计算 6 个输出元素加载 2 个缓存行**（平均 0.333 缓存行/输出），相比行主序的“每 4 个输出加载 3 个缓存行”（0.75 缓存行/输出），内存通信量直接降低为原来的 **$4/9$（带宽需求减少 $2.25\times$）**。

### 5.2 循环融合（Loop Fusion）消除中间数组写回（Slide 43）

对比以下两段均用于计算 $E = D + (A + B) \times C$ 的 C/C++ 代码：

**未融合版本（模块化数组库风格，如 Python NumPy 逐算子调用）**：

```cpp
void add(int n, float* A, float* B, float* C) {
    for (int i=0; i<n; i++)
       C[i] = A[i] + B[i];
}
void mul(int n, float* A, float* B, float* C) {
    for (int i=0; i<n; i++)
       C[i] = A[i] * B[i];
}

float* A, *B, *C, *D, *E, *tmp1, *tmp2;
// assume arrays are allocated here
// compute E = D + ((A + B) * C)
add(n, A, B, tmp1);
mul(n, tmp1, C, tmp2);
add(n, tmp2, D, E);
```

- 每次 `add` 或 `mul` 循环对每个元素执行 **2 次加载 + 1 次存储**，仅完成 **1 次算术运算**，算术强度 $= 1/3$（运算/访存）；三步总计 9 次数组访存完成 3 次算术运算，整体算术强度仍仅为 **$1/3$**。若数组规模超过缓存，中间结果 `tmp1`、`tmp2` 必须完整写回主存再重新读出。

**循环融合版本（Fused Loop）**：

```cpp
void fused(int n, float* A, float* B, float* C, float* D, float* E) {
    for (int i=0; i<n; i++)
       E[i] = D[i] + (A[i] + B[i]) * C[i];
}
// compute E = D + (A + B) * C
fused(n, A, B, C, D, E);
```

- 中间值 `A[i] + B[i]` 与 `(A[i] + B[i]) * C[i]` 直接驻留在**处理器寄存器**中立即被下一算子消费，彻底消除了对 `tmp1` 和 `tmp2` 的分配与内存读写！
- 每次迭代仅需 **4 次加载 + 1 次存储** 即可完成 **3 次算术运算**，算术强度跃升至 **$3/5$**（相比 $1/3$ 提升 **$1.8\times$**，访存量减少 44.4%）。

### 5.3 利用数据共享（Co-location, Slide 44）

- **协同调度共享数据的任务**：将操作同一数据结构的不同线程或任务调度到**同一时间窗口、同一处理器核心（或共享同一 L2/L3 缓存的核心组）**上执行，直接复用片上缓存中的热数据，降低固有跨核通信。

---

## 6. 资源竞争（Contention）与通信优化总纲（Slides 45–51）

### 6.1 竞争的排队延迟放大效应（Slides 45–48）

即便单次操作的固有处理时间很短，多个请求在狭小时间窗口内涌向同一个吞吐量有限的共享资源，仍会引发严重的**竞争（Contention）**，导致操作端到端耗时剧增。

幻灯片以教授答疑时间（Office Hours，3:00–3:20pm，无预约）为例演示排队争用：
- **待执行操作**：Kayvon 教授解答一名学生的问题；**执行资源**：Kayvon 教授（单服务台）。
- **操作步骤**：(1) 学生从 Bytes Cafe 步行至办公室（5 分钟）；(2) 必要时排队等待；(3) 获得解答（5 分钟）。

![Slide 47：无预约集中访问共享资源引发的排队竞争时间线——Student 1 总耗时 10 分钟，而受前方请求串行化阻塞影响，Student 4 总耗时膨胀至 23 分钟，Student 5 甚至在时间窗口结束前始终处于等待状态](/assets/images/perfopt2_s47.png)

- **无错峰集中请求（Slide 47）**：5 名学生在 2:55–3:05 密集抵达。Student 1 无需等待，总耗时 10 分钟；Student 4 排队 13 分钟，总耗时飙升至 **23 分钟**；Student 5 直到 3:20 结束也未能获得服务。
- **错峰预约访问（Slide 48）**：若两名学生分别预约 3:00pm 与 4:30pm，访问时间被错开，两人均零排队、总耗时均维持在最优的 **10 分钟**。

### 6.2 热点竞争、树形通信与分布式工作窃取（Slides 49–50）

任何物理资源——主存通道、片上互连链路、网络服务器、共享锁——都存在固定的最大吞吐率（单位时间可完成的事务数）。当大量请求在短时间内集中涌向同一资源时，该资源即成为**热点（Hot Spot）**。

1. **树形通信 vs. 扁平通信（Slide 49，以更新共享变量/全局归约为例）**：
   - **扁平通信（Flat Communication）**：所有线程直接竞争更新同一个中心共享变量。无竞争时延迟极低（1 跳），但在高并发下引发剧烈串行化热点。
   - **树形通信（Tree-Structured Communication）**：将 $P$ 个线程组织为归约树逐层合并，显著分散并消除了单点竞争（代价是无竞争情况下的深度延迟增至 $O(\log P)$）。
2. **分布式工作队列与工作窃取（Work Stealing, Slide 50）**：
   - 单一全局共享任务队列在任务粒度较细时会成为严重的锁竞争热点。
   - **优化方案**：为每个工作线程分配各自的私有本地工作队列（Per-Worker Queue）。平时各线程仅从**自己的队列**取出任务并压入新生成的子任务，实现**零竞争**；仅当某线程的本地队列为空时，才随机向其他线程的队列**窃取（Steal）**任务——此时发生同步开销完全可以接受，因为该线程本来就会处于空闲状态。

### 6.3 降低通信成本的四大支柱总结（Slide 51）

| 优化维度 | 软件 / 应用开发者策略 | 硬件 / 体系结构策略 |
| :--- | :--- | :--- |
| **1. 降低收发固定开销（Overhead）** | 减少消息数量、增大单次消息体积以摊薄开销；将大量小消息合并（Coalesce）为大批量传输 | 硬件 DMA 引擎、零拷贝网络接口 |
| **2. 降低通信延迟（Latency）** | 重构代码与数据结构以挖掘时间/空间局部性（分块、融合、SoA） | 改进缓存层级与片上/片间互连架构 |
| **3. 降低资源竞争（Contention）** | 复制热点资源（线程本地副本、分布式队列、细粒度锁）；错峰调度热点访问；采用树形归约 | 多通道内存控制器、多 Bank 缓存与高带宽互连 |
| **4. 提高通信与计算重叠（Overlap）** | 使用异步非阻塞通信原语（`async send/recv`）；提供高于执行单元数量的**额外并发度** | 流水线（Pipelining）、硬件多线程（SMT）、硬件预取（Prefetching）、乱序执行（OoO） |

---

## 7. 并行软件性能分析与调优实战技巧（Slides 52–58）

### 7.1 黄金法则与 Roofline 性能模型（Slides 53–56）

> **首要原则（Slide 53）**：**永远、永远、永远先实现最简单的并行版本，再通过实测定位当前性能所处的位置！**（切忌在未测量前过早陷入复杂微优化。）

性能分析的核心在于回答：程序当前究竟受限于**计算能力（Compute）**、**内存带宽/延迟（Memory Bandwidth / Latency）**，还是**同步开销（Synchronization）**？并建立**高水位线（High Watermarks）**，评估实际实现距离理论/实践最优上限还有多大差距。

**Roofline 模型（Williams et al., 2009，Slides 55–56）**：
- 横轴（X 轴）：程序的**算术强度**（不同程序或不同优化阶段落在不同横坐标）；
- 纵轴（Y 轴）：在给定算术强度下硬件能够提供的**最大可达指令/浮点吞吐率**；
- 屋顶由两部分构成：
  - **斜坡区（Diagonal Region）**：**内存带宽受限执行**，性能上限随算术强度线性增长（斜率等于峰值内存带宽）；
  - **水平区（Horizontal Region）**：**计算受限执行**，达到处理器峰值算力天花板。
- **多级优化屋顶（Slide 56）**：在基准测试中可绘制不同优化等级对应的子天花板（例如开启 vs. 未开启 SIMD 向量指令、开启 vs. 未开启 FMA/指令级并行），直观识别当前实现受限于哪一层屋顶。

### 7.2 四大“高水位线”诊断实验（Slide 57）

通过受控的微改动观察执行时间敏感度，可快速锁定主导瓶颈：

| 诊断实验 | 操作方法 | 判读结论 |
| :--- | :--- | :--- |
| **1. 增加纯算术指令** | 在循环中人为增加额外数学指令（不增加访存） | 若总耗时随指令数呈**线性增长**，则有力证明代码处于**指令发射/计算受限**状态 |
| **2. 将所有数组访问改为 `A[0]`** | 把数组下标全部替换为固定常量 `0`（使全部访存命中 L1） | 测得的加速比给出**优化数据局部性所能获得的理论最高收益上限** |
| **3. 移除全部锁与原子操作** | 临时注释掉锁/原子指令（保持总体计算工作量基本不变） | 测得的加速比给出**削减同步开销所能获得的最高收益上限** |
| **4. 删除几乎所有算术、保留访存** | 保留完全相同的数据加载模式，仅移除绝大部分数学运算 | 若执行时间**下降极微**，说明程序严重受限于**内存瓶颈** |

> **重要注记（Slide 57 脚注）**：计算、访存与同步在硬件上几乎从未完全重叠，因此整体性能极少 100% 单一受限于某一项。但上述受控实验引发的耗时变化敏感度，依然是指示主导性能瓶颈的最有效工程手段。

### 7.3 使用硬件性能计数器与 Profiler（Slide 58）

操作系统自带的图形监控工具（例如 macOS Activity Monitor 中浏览 Chrome 时的“CPU 使用率”曲线）**对性能优化几乎没有帮助**——它仅反映操作系统将线程调度到 CPU 执行上下文的时间占比，哪怕核心 90% 的周期都在傻等 DRAM 数据返回，CPU 占用率依然显示 100%！

现代处理器均内置底层硬件事件**性能计数器（Performance Counters / PMU）**，可在专用寄存器中精确统计：已完成指令数（Instructions Completed）、时钟周期数（Clock Ticks）、L2/L3 缓存命中与失效次数、从内存控制器读取的总字节数等。常用工具包括 **Intel PCM（Performance Counter Monitor）**、**Intel VTune**、**PAPI** 以及 **oprofile / Linux `perf`**。

Intel PCM C++ API 使用示例（Slide 58）：

```cpp
PCM *m = PCM::getInstance();
SystemCounterState begin = getSystemCounterState();
// code to analyze goes here
SystemCounterState end = getSystemCounterState();
printf("Instructions per clock: %f\n", getIPC(begin, end));
printf("L3 cache hit ratio: %f\n", getL3CacheHitRatio(begin, end));
printf("Bytes read: %d\n", getBytesReadFromMC(begin, end));
```

---

## 8. 进阶专题：问题规模与并行扩展性陷阱（Slides 59–68）

假设你入职某顶尖芯片公司第一天，被任命主导下一代并行处理器设计，需要向老板证明新架构在核心应用上的卓越性能。如何严谨评估“好设计”？

### 8.1 性能评估指标与基准选择陷阱（Slides 61–62）

- **绝对性能（Absolute Performance）**：通常以挂钟时间（Wall-Clock Time）或每秒操作数（Ops/sec）衡量。
- **加速比（Speedup）**：衡量并行化带来的性能提升：
  $$\text{Speedup}(P) = \frac{T_{\text{seq}}}{T_P} = \frac{\text{Ops/sec on } P \text{ processors}}{\text{Ops/sec of sequential program}}$$
- **效率（Efficiency）**：单位资源产出，如每平方毫米芯片面积、每美元成本或每瓦特功耗对应的每秒操作数。
- **常见评估陷阱（Slide 62）**：以网格求解器为例，为了支持并行化我们可能更换了算法（如从串行 Gauss-Seidel 改为 Red-Black 并行迭代），新算法可能收敛更慢、需要更多迭代步。计算加速比时，必须以**最优串行算法（Best Sequential Program）**作为分母，切忌用“并行算法跑在单核上的成绩”作分母（那样极易人为粉饰出虚高的加速比）。

### 8.2 固定问题规模加速比分析的两大陷阱（Slides 63–67）

基于 32 核 SGI Origin 2000 机器上运行网格求解器的经典实测数据（源自 Culler, Singh, Gupta），固定问题规模（Strong Scaling）的评估存在两类极端误导：

1. **问题规模过小（Slides 63–65）**：
   - 回顾二维分块分配的算术强度 $\text{AI} \propto N / \sqrt{P}$：当网格规模 $N$ 过小或核数 $P$ 过大时，算术强度急剧坍塌，通信计算比居高不下。
   - 在 32 处理器 SGI Origin 2000 上，运行 $258 \times 258$ 网格时每个处理器仅分得极小网格片（幻灯片标注约 310 个网格单元/核；注：按总网格数 $258^2/32 \approx 2080$ 计，幻灯片数据意在强调每核分配极小），结果在 32 核上**不仅毫无加速，反而出现轻微减速**；而增大至 $1\text{K} \times 1\text{K}$ 网格（每核 $\approx 32\text{K}$ 单元）时则获得良好线性加速。
   - 事实上，小规模问题在单核上可能已足够快，强行用大型机器测小问题既不反映真实负载，也会掩盖大机器的真实潜力。
2. **问题规模过大引发的“超线性加速”（Slide 66）**：
   - 当固定问题规模针对大机器选取（对单核而言过大）时，单核运行时工作集装不下本地缓存（甚至装不下单机内存而触发**磁盘抖动 Thrashing to Disk**），导致单核基线异常缓慢；
   - 当核数 $P$ 增至足够大时，每核分摊到的网格子块突然能够完整装入每核私有缓存（或整个集群总内存），访存延迟断崖式下降，从而在加速比曲线上呈现出突破理想斜线的**超线性加速（Super-Linear Speedup）**。

**关于扩展性的系统认识（Slide 67）**：
- 问题规模与并行机规模之间存在复杂的非线性交互，会深刻影响负载均衡、同步开销、算术强度与数据局部性。
- 购买更大型并行机往往不仅是为了“把同一个小问题算得更快”（强扩展，Strong Scaling），更是为了**随机器规模同步放大问题规模以求解更大、更精细的问题**（弱扩展，Weak Scaling）。

### 8.3 性能优化总结建议（Slide 68）

- **持续测量（Measure, Measure, Measure）**：用数据和硬件计数器驱动每一次优化决策。
- **建立程序的高水位线（High Watermarks）**：明确判断当前瓶颈究竟是计算、同步还是内存带宽。
- **审视规模匹配性（Scaling Issues）**：评估当前问题规模与目标机器规模是否“匹配（Well-Sized）”。
