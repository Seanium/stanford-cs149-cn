本讲为斯坦福大学 CS149（Parallel Computing，Fall 2025）第 6 讲《**性能优化（下）：局部性、通信与竞争**》（*Performance Optimization Part II: Locality, Communication, and Contention*）的完整逐页精译与图解，涵盖全部 68 页原版幻灯片。继上一讲讨论负载均衡与同步之后，本讲将视角推进到并行计算机系统最核心的性能瓶颈——处理器之间以及处理器与存储器之间的**通信开销**（Communication）与**资源竞争**（Contention）。内容从共享地址空间的片上互连与 NUMA 硬件实现切入，对比显式消息传递模型及其同步/异步通信与死锁规避，进而建立“广义存储层级”的统一视角，系统剖析带宽受限执行、算术强度、固有通信与人为通信、缓存遍历局部性、分块（Blocking）、循环融合（Loop Fusion）、数据协同定位与工作窃取，并在后半部分给出 Roofline 性能建模、高水位线诊断微实验、硬件性能计数器以及强/弱扩展性评估陷阱的完整工程方法论。

---

## 1. 课程导览与共享地址空间的硬件实现（Slides 01–09）

### Slide 01 · 课程标题：性能优化（下）——局部性、通信与竞争

![Slide 01：Lecture 6 封面——Performance Optimization Part II: Locality, Communication, and Contention (how to be l33t)](/assets/slides/lec06/slide-01.jpg)

- **课程信息**：Parallel Computing — Stanford CS149, Fall 2025。
- **本讲标题**：第 6 讲：**性能优化（下）：局部性、通信与竞争**（*Lecture 6: Performance Optimization Part II: Locality, Communication, and Contention*）。
- **视觉细节说明**：幻灯片用一条红线划掉了“Performance Optimization”，并在其左上方以红色字体标注了 **`( how to be l33t )`**（极客俚语中“如何成为顶尖高手”之意），幽默地点明：真正决定并行程序性能上限的看家本领，正是对局部性、通信与竞争的深度把控。

### Slide 02 · 今日议程

![Slide 02：今日议程——降低通信成本的技术与通用程序优化技巧](/assets/slides/lec06/slide-02.jpg)

本讲围绕两大主线展开：

- **降低通信成本的技术**（Techniques for reducing the costs of communication）
  - 处理器之间（Between processors）的通信；
  - 处理器与存储器之间（Between processor(s) and memory）的通信。
- **通用程序优化技巧**（General program optimization tips）

### Slide 03 · 单一共享地址空间抽象背后的复杂现实

![Slide 03：单一共享地址空间抽象的底层硬件实现其实相当复杂](/assets/slides/lec06/slide-03.jpg)

- 到目前为止，本课程一直假设所有处理器都连接到一个提供**单一共享地址空间**（Single Shared Address Space）抽象的内存系统。
- 然而，这一简洁编程抽象在现代计算机上的底层实现其实**相当复杂**（can be quite complex）。

### Slide 04 · 现代计算机中内存地址空间抽象的层级实现

![Slide 04：现代多核处理器存储层级示意图——Core 1 至 Core 8 各自配备私有 L1（32 KB）和 L2（256 KB）缓存，共享 L3（20 MB），并连接 32 GB DRAM](/assets/slides/lec06/slide-04.jpg)

**原页标题**：现代计算机中内存地址空间抽象的实现非常复杂（*The implementation of the memory address space abstraction on a modern computer is complex*）。

- **硬件架构图解**：
  - 左侧为 8 颗处理器核心（`Core 1` … `Core 8`），每颗核心内部包含指令译码/调度前端（橙色块）、8 个 SIMD 算术逻辑单元（黄色小块）、执行上下文/寄存器文件（蓝色块），以及紧邻执行单元的私有 **L1 缓存**（32 KB）与私有 **L2 缓存**（256 KB）；
  - 中间为所有核心共享的片上 **L3 缓存**（20 MB）；
  - 右侧通过双向粗箭头连接片外主存 **DRAM**（32 GB）。
- **红色核心标注**（四个红色箭头分别指向 L1、L2、L3 与 DRAM）：
  > 一条看似简单的指令——“将存储在地址 `X` 的值加载到寄存器 `R0` 中”（*load the value stored at address X into register R0*）——在硬件背后可能需要触发多级数据缓存以及 DRAM 访问之间的一连串复杂操作序列。

### Slide 05 · 共享地址空间硬件架构：以 Intel Core i7（Kaby Lake）为例

![Slide 05：共享地址空间硬件架构——Intel Core i7（Kaby Lake）芯片裸片图与四核环形互连拓扑](/assets/slides/lec06/slide-05.jpg)

- **核心定义**：在共享地址空间硬件架构中，**任意处理器都可以直接引用任意内存位置**（*Any processor can directly reference any memory location*）。
- **实例：Intel Core i7 四核处理器（Kaby Lake）**：
  - **左图（芯片裸片图 Die Shot）**：左侧为系统代理（`System Agent`，含显示控制器 `Display Ctrl` 与 `I/O Ctrl`）；中上部与中下部排列 4 个 `CPU Core`，核心之间夹着多个 L3 缓存切片（`L3$`）；顶部为内存控制器（`Memory Controller`）；横贯 4 核中央的绿色通道为环形互连（`Ring / Interconnect`）；右侧占芯片近半面积的绿色区域为 `Gen9.5 GPU + Media Capabilities`（核显与媒体引擎）。
  - **右图（四核 Intel Core i7 拓扑抽象，互连为环形总线）**：`Core 1`–`Core 4`、集成显卡（`Integrated GPU`）与内存控制器（`Memory Controller`）通过片上环形互连相连，共同访问上方统一的主存（`Memory`）。

### Slide 06 · Intel 环形互连（Ring Interconnect）内部构造

![Slide 06：Sandy Bridge 引入的 Intel 环形互连——4 条消息环、6 个互连节点、4 片 2 MB L3 缓存切片与理论峰值带宽](/assets/slides/lec06/slide-06.jpg)

Intel 自 **Sandy Bridge** 微架构起引入片上环形互连，其物理拓扑与带宽特征如下：

- **四条独立环路**（Four rings），分别承载不同类型的消息：
  - `request`（请求环）
  - `snoop`（一致性监听/嗅探环）
  - `ack`（确认应答环）
  - `data`（数据环，位宽 **32 字节**）
- **六个互连节点**（Six interconnect nodes）：由 **4 个 L3 缓存“切片”**（L3 cache slice，每片容量 2 MB）+ **系统代理**（System Agent，位于环顶）+ **图形单元**（Graphics，位于环底）组成。
- **双路接入设计**：每个 L3 缓存 Bank 都与环形总线**连接两次**（图中每个 L3 切片上的橙色接口横跨左右两侧环路，实现顺/逆时针双向最短路径路由），右侧依次排布 4 个对应的物理核心（`Core`）。
- **理论峰值带宽**：在 3.4 GHz 主频下，核心到 L3 的理论峰值带宽约为 **$435\text{ GB/s}$**——前提是**每个核心都在访问其物理位置对应的本地 L3 切片**（When each core is accessing its local slice）。

### Slide 07 · SUN Niagara 2（UltraSPARC T2）：交叉开关互连（Crossbar）

![Slide 07：SUN Niagara 2（UltraSPARC T2）八核处理器裸片图与交叉开关（Crossbar Switch / CCX）拓扑示意图](/assets/slides/lec06/slide-07.jpg)

- **交叉开关定义**：**交叉开关（Crossbar）= 所有核心直接互连到所有其他节点**（*All cores connected directly to all others*）。
- **右图拓扑**：8 颗处理器核心（`Core`）左侧接入中央的 **Crossbar Switch**，右侧直连 4 个 `L2 cache` Bank，每个 L2 Bank 再各自对应一条 `Memory` 主存通道。
- **左图裸片图与面积代价标注**（Eight core processor）：
  - 芯片上下各排布 4 个 SPARC 核心（`Core 0`–`Core 7`），两侧为 `L2 Data Bank 0–7` 与内存控制器 `MCU0–MCU3`；
  - 红色粗箭头指向芯片正中央的交叉开关模块 **`CCX`**：**请注意交叉开关（CCX）的芯片面积——它几乎与芯片上一整颗处理器核心的面积相当！**（*Note area of crossbar (CCX): about same area as one core on chip*）。由于全互联布线复杂度随端口数呈平方级 $O(P^2)$ 增长，Crossbar 难以扩展到超多核规模。

### Slide 08 · 非统一内存访问（NUMA）

![Slide 08：现代多插槽服务器的非统一内存访问（NUMA）架构——主板实物图与双路 8 核拓扑示意图](/assets/slides/lec06/slide-08.jpg)

- **核心现象**：
  - 系统中不同的处理器核心访问同一个内存位置 `X` 时，所经历的**延迟**（Latency）可能各不相同；
  - 从同一内存位置向不同 CPU 核心提供数据的**带宽**（Bandwidth）也可能各不相同（`*`）。
- **实例：现代多插槽配置**（Example: modern multi-socket configuration）：
  - 左侧为双路服务器主板实物图（可见两个 CPU 插槽与多条内存通道）；
  - 右侧架构图展示了双路共 8 核：左路包含 `Core 1`–`Core 4`、本地 `Memory Controller` 与本地 `Memory`（黄色标记的目标地址 `X` 位于此处）；右路包含 `Core 5`–`Core 8`、片上网络（`On chip network`，红箭头标出）以及自身的本地 `Memory Controller` 与 `Memory`；两路芯片通过跨插槽互连总线桥接。显然，`Core 1`–`Core 4` 访问 `X` 走本地路径，而 `Core 5`–`Core 8` 访问 `X` 必须跨越片间互连，延迟更高、带宽受限。
- **底部脚注（`*`）**：在实践中，即便在**单插槽系统**（single-socket system）上同样会观察到 NUMA 行为——回想 Slide 06，不同 L3 缓存切片在片上互连中距离各个核心的物理跳数也是不同的。

### Slide 09 · 总结：共享地址空间模型

![Slide 09：共享地址空间模型的通信抽象与硬件实现总结](/assets/slides/lec06/slide-09.jpg)

- **通信抽象**（Communication abstraction）：
  - 线程通过读写共享地址空间中的变量来交换数据；
  - 线程通过操作同步原语（锁 `locks`、原子操作 `atomic ops` 等）来协调执行；
  - 它是单处理器编程模型的自然逻辑延伸（`*`）。
- **需要硬件支持才能高效实现**（Requires hardware support to implement efficiently）：
  - 任意处理器都必须能够对任意内存地址执行加载（load）与存储（store）；
  - 当扩展到大规模处理器数量时，维护这一抽象的硬件成本非常高昂（这也是高核心数服务器处理器价格昂贵的原因之一）。
- **底部脚注（`*`）**：但在 NUMA 硬件实现上，为了获得理想性能，程序员仍需显式地对**数据局部性**（locality）进行推理与优化。

---

## 2. 消息传递模型与显式通信编程（Slides 10–23）

### Slide 10 · 转向消息传递（Message Passing）

![Slide 10：章节过渡页——从隐式读写共享地址空间转向显式消息传递抽象](/assets/slides/lec06/slide-10.jpg)

- 在共享地址空间模型中，线程通过读写共享地址空间中的变量进行通信。
- 接下来，我们考察另一种能够让处理器之间的通信变得更加**显式**（explicit）的编程抽象——**消息传递**（Message Passing）。

### Slide 11 · 消息传递模型（抽象语义）

![Slide 11：消息传递模型抽象——线程运行于各自私有地址空间，仅能通过 send 与 recv 交换数据](/assets/slides/lec06/slide-11.jpg)

- **模型定义**（图示改编自 Culler, Singh, Gupta 教材）：
  - 每个线程都在各自独立的**私有地址空间**（private address space）中运行；
  - 线程之间通过发送和接收消息进行通信：
    - **`send`**：指定接收者（recipient）、待传输的数据缓冲区（buffer），以及可选的消息标识符（“tag”）；
    - **`receive`**：指定发送者（sender）、用于存放接收数据的缓冲区，以及可选的消息标识符；
    - **发送消息是线程 1 与线程 2 之间交换数据的唯一途径**（*the only way*）。
- **图中通信示意**（红色标注代表通信操作）：
  - 左侧为 `Thread 1 address space`，内含局部变量 `Variable X`；线程 1 调用 `send(X, 2, my_msg_id)`——语义为：将局部变量 `X` 的内容作为消息发送给线程 2，并为该消息贴上标签 `my_msg_id`。
  - 右侧为 `Thread 2 address space`，内含局部变量 `Variable Y`；线程 2 调用 `recv(Y, 1, my_msg_id)`——语义为：接收来自线程 1、标签为 `my_msg_id` 的消息，并将其内容存入局部变量 `Y`。
  - 两条红色弧线从 `X` 与 `Y` 分别汇向中央的红点，象征显式的数据传递交汇。

### Slide 12 · 常见类比：传统平信（Snail Mail）

![Slide 12：消息传递模型的直观生活类比——街头两只邮政信箱（Snail Mail）](/assets/slides/lec06/slide-12.jpg)

- 幻灯片展示了街边并排矗立的两只美国邮政蓝色信箱（USPS Mailboxes），以**传统平信**（snail mail）比喻消息传递模型：双方各自拥有彼此隔离的私人空间（无法直接读写对方内存），传递信息的唯一方式就是把数据装入信封、写明收件人与标记投递出去（`send`），再由接收方从信箱中取出拆阅（`recv`）。

### Slide 13 · 消息传递模型的系统实现

![Slide 13：消息传递模型的硬件实现——Oak Ridge Summit 超级计算机与基于 InfiniBand 网络的工作站集群](/assets/slides/lec06/slide-13.jpg)

- **硬件要求大幅简化**：硬件**不必**为所有处理器构建统一的全局共享地址空间，只需提供在计算节点之间收发消息的网络传输机制即可。
- **高性价比扩展**：可以直接把现成的商用计算机构建块（commodity systems）互联成庞大的并行计算机（消息传递正是**计算集群**与**超级计算机**的主流编程模型，例如 MPI）。
- **图示实例**：
  - 左图：美国橡树岭国家实验室的 **Summit** 超级计算机机柜阵列；
  - 右图：通过高速 **InfiniBand** 网络互连的工作站集群（*Cluster of workstations, Infiniband network*）。

### Slide 14 · 用消息传递表达网格求解器（回顾应用）

![Slide 14：回顾 N x N 红黑网格求解器——交替并行更新红点与黑点直至收敛](/assets/slides/lec06/slide-14.jpg)

回顾此前课程中的 $N \times N$ 网格求解器（grid solver）应用：

- 图中虚线框内为 $N \times N$ 的待求解内部网格点（外圈为固定边界点），红点与黑点呈棋盘格交替分布；左上角红点周围的 4 个黑色箭头表示每个点的更新依赖其上下左右 4 个直接邻居的值。
- **迭代流程**：
  1. 并行更新所有红点（Update all red cells in parallel）；
  2. 待红点全部更新完毕后，并行更新所有黑点（Update all black cells in parallel，严格满足对相邻红点新值的依赖关系）；
  3. 重复上述过程直至收敛（Repeat until convergence）。

### Slide 15 · 设想基于消息通信的并行网格求解器硬件配置

![Slide 15：消息传递硬件配置示例——两台各自拥有处理器、本地缓存和独立内存的计算机通过网络互连](/assets/slides/lec06/slide-15.jpg)

- 让我们思考如何用**消息通信**来编写并行网格求解器。
- **一种可能的消息传递机器配置**：由两台独立计算机（`Computer 1` 与 `Computer 2`）组成的集群——每台计算机都配备自己的处理器（`Processor`）、本地缓存（`Local Cache`）与私有主存（`Memory`），两机之间通过底部的共享网络（`Network`）互连。

### Slide 16 · 消息传递模型下的数据划分：每线程私有地址空间

![Slide 16：四个线程各自拥有独立地址空间，网格被切分为四份独立的每线程私有数组](/assets/slides/lec06/slide-16.jpg)

- **图中配置**：共 4 个线程（`Thread 1` 至 `Thread 4`）。
- 原本逻辑上完整的网格数据，如今被切分为 **4 份独立的内存分配**（four allocations），分别驻留在 4 个互不相通的线程私有地址空间中（即 4 个每线程私有数组 `four per-thread private arrays`）。

### Slide 17 · 正确执行必须引入数据复制：幽灵单元（Ghost Cells）

![Slide 17：数据复制与幽灵单元（Ghost Cells）示意图及 Thread 2 接收相邻边界行的代码逻辑](/assets/slides/lec06/slide-17.jpg)

**原页标题**：为了正确执行程序，现在必须进行数据复制（*Data replication is now required to correctly execute the program*）——网格数据存储在四个相互独立的地址空间（四个私有数组）中。

- **示例场景**：在红点阶段计算完成后，`Thread 1`（发送其最底行）与 `Thread 3`（发送其最顶行）分别向 `Thread 2` 发送一行数据（图中红框与红色 `Send row` 箭头），因为 `Thread 2` 在下一阶段更新黑点时需要用到最新的相邻红点数值。
- **概念定义**：“**幽灵单元**”（Ghost cells）是指从远程地址空间复制过来的网格单元（图中 `Thread 2` 地址空间最上方与最下方的两排**白色空心圆点**）。工程上通常称幽灵单元中的数据由其他线程所“**拥有**”（owned）。
- **Thread 2 的接收逻辑**（`Thread 2 logic`）：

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

### Slide 18 · 消息传递版网格求解器完整伪代码

![Slide 18：消息传递网格求解器完整伪代码——四阶段标注对应幽灵行通信、本地计算、局部误差上报与全局收敛广播](/assets/slides/lec06/slide-18.jpg)

整体代码结构与共享地址空间版求解器高度相似，但所有通信如今都**显式**地通过消息的 `send` 与 `recv` 表达（伪代码源自 Culler, Singh, and Gupta）：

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

**左侧红色括弧标注的四大代码区块**：
1. **向“邻居线程”收发幽灵行**（`Send and receive ghost rows to "neighbor threads"`）：对应前四条灰底高亮的 `send` / `recv` 语句。
2. **执行网格计算**（`Perform computation`）：与共享地址空间版求解器的核心计算循环完全一致。
3. **所有非 0 线程向线程 0 发送局部误差 `my_diff`**（`All threads send local my_diff to thread 0`），并等待接收全局收敛标志 `done`。
4. **线程 0 累加全局误差、判断终止条件并将结果发回其余所有线程**（`Thread 0 computes global diff, evaluates termination predicate and sends result back to all other threads`）。

> **原版伪代码勘误注记**：上述代码忠实还原自课程幻灯片。若将其改写为可编译运行的真实代码，需修正原伪代码中的几处笔误：内层循环 `n+1` 应为 `N+1`、`&mydiff` 应为 `&my_diff`、`MSD_ID_DONE` 应为 `MSG_ID_DONE`，且线程 0 汇总与广播循环的终止条件应为 `i < get_num_threads()`（以包含最后一个线程 `P - 1`）。

### Slide 19 · 消息传递示例要点小结

![Slide 19：消息传递示例的三大维度小结——计算、通信与同步](/assets/slides/lec06/slide-19.jpg)

- **计算**（Computation）：
  - 所有数组下标索引均相对于线程自己的**本地地址空间**。
- **通信**（Communication）：
  - 通过显式发送与接收消息来完成；
  - 天然属于**批量传输**（Bulk transfer）：每次直接发送一整行数据，而非逐个元素零散读写。
- **同步**（Synchronization）：
  - 同样通过发送与接收消息来实现；
  - 思考题：如何仅用消息收发原语来实现互斥锁（mutual exclusion）、路障（barriers）以及状态标志（flags）？

### Slide 20 · 同步（阻塞式）send 与 recv 语义

![Slide 20：同步阻塞式 send() 与 recv() 的时序交互图——需完成数据拷入接收方地址空间并回传 ack 后才返回](/assets/slides/lec06/slide-20.jpg)

- **`send()`**：当发送方收到**确认应答**（acknowledgement），得知消息数据已经驻留在接收方地址空间中之后，该调用才会返回。
- **`recv()`**：当接收到的消息数据被拷贝进接收方地址空间，且确认应答已经发回给发送方之后，该调用才会返回。
- **双边时序交互流程**（Sender 与 Receiver）：
  1. **发送方**：调用 `SEND(foo)` → 将发送方地址空间中缓冲区 `foo` 的数据拷贝至网络缓冲区 → `Send message`（黑色箭头指向接收方）；
  2. **接收方**：调用 `RECV(bar)` → `Receive message` → 将数据拷贝到接收方地址空间中的缓冲区 `bar` → `Send ack`（黑色箭头指回发送方）→ `RECV()` 返回；
  3. **发送方**：`Receive ack` → `SEND()` 返回。

### Slide 21 · 课堂提问：同步 send/recv 引发的致命缺陷

![Slide 21：思考题——若 Slide 18 采用同步阻塞 send/recv 会出现什么大问题？如何在保持同步接口下修复？](/assets/slides/lec06/slide-21.jpg)

- **问题**：按照前文（Slide 18）的代码实现，如果底层使用的是**同步（阻塞式）`send`/`recv`**，我们的消息传递求解器就会存在一个严重的问题！
- **为什么？**（Why?）
  - 因为所有线程都在进入任何 `recv()` 之前，率先调用了阻塞式的 `send()`。每个线程都会原地阻塞等待邻居调用 `recv()` 并回传 `ack`，形成环形等待，导致整个程序发生**死锁**（Deadlock）！
- **如何修复？**（How can we fix it?）——约束条件：**仍然使用同步阻塞式的 `send`/`recv`**。

### Slide 22 · 修复死锁的消息传递求解器（奇偶交替收发）

![Slide 22：修复死锁的消息传递求解器——偶数线程先发后收、奇数线程先收后发，以及 T0–T5 通信配对时序图](/assets/slides/lec06/slide-22.jpg)

**核心策略**：打破所有线程同时阻塞在 `send()` 的对称性——**偶数编号线程先发送再接收，奇数编号线程先接收再发送**（伪代码源自 Culler, Singh, and Gupta）：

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

- **左下角 `T0–T5` 时序配对图解析**（红色箭头 = `send`，黑色箭头 = 对应 `recv`，横轴为 `time`）：
  1. **第 1 拍**：偶数线程（`T0, T2, T4`）向下发送（`sendDown`），同时奇数线程（`T1, T3, T5`）向上接收（`recvUp`），三对相邻线程无冲突配对完成；
  2. **第 2 拍**：奇数线程（`T1, T3, T5`）向上发送（`sendUp`），同时偶数线程（`T0, T2, T4`）向下接收（`recvDown`）；
  3. **第 3 拍**：偶数线程（`T2, T4`）向上发送（`sendUp`），同时奇数线程（`T1, T3`）向下接收（`recvDown`）；
  4. **第 4 拍**：奇数线程（`T1, T3`）向下发送（`sendDown`），同时偶数线程（`T2, T4`）向上接收（`recvUp`）。
  - 由此在仅用同步阻塞原语的前提下彻底消除死锁。（注：原页伪代码计算循环中 `rows_per_thread-1` 及底部 `if (int i=1; i<gen_num_threads()-1; i++)` 均为原幻灯片笔误，工程上应为 `rows_per_thread+1` 与 `for (int i=1; i<get_num_threads(); i++)`。）

### Slide 23 · 非阻塞（异步）send 与 recv

![Slide 23：非阻塞异步 send/recv 时序图——调用立即返回句柄，底层数据拷贝与传输与应用线程并发执行](/assets/slides/lec06/slide-23.jpg)

- **`send()`**：调用**立即返回**（返回状态句柄 `h1`）。
  - 在消息真正发送完成前，调用线程**不能修改**传给 `send()` 的缓冲区，因为消息处理正在与应用线程的执行**并发进行**（concurrently）；
  - 调用线程可以在等待消息发出的同时继续执行其他计算任务。
- **`recv()`**：仅向系统登记未来准备接收消息的意图，然后**立即返回**（返回状态句柄 `h2`）。
  - 通过调用 `checksend()` 和 `checkrecv()` 来查询发送/接收的实际完成状态；
  - 调用线程可以在等待消息到达的同时执行其他计算工作（实现**通信与计算重叠**）。
- **时序图解析**（底部红色说明：`RED TEXT = executes concurrently with application thread`，即红字步骤与应用线程并发执行）：
  - **Sender（发送方）**：`Call SEND(foo)` → `SEND returns handle h1` → *（后台并发）将 `foo` 数据拷入网络缓冲区并 `Send message`* → `Call CHECKSEND(h1)`（若已发出，此时线程方可安全修改 `foo`）。
  - **Receiver（接收方）**：`Call RECV(bar)` → `RECV(bar) returns handle h2` → *（后台并发）`Receive message` 并由消息库将数据拷入 `bar`* → `Call CHECKRECV(h2)`（若已收到，此时线程方可安全读取 `bar`）。

---

## 3. 广义存储层级、带宽受限执行与算术强度（Slides 24–30）

### Slide 24 · 广义的“通信”概念

![Slide 24：通信不仅指多机之间的网络消息，更涵盖片上核间、核与缓存、核与内存之间的数据移动](/assets/slides/lec06/slide-24.jpg)

当我谈论“通信”（communication）时，指的并不仅仅是不同机器之间收发的网络消息。更普遍的例子包括：

- 同一芯片上**不同核心之间**的通信（Communication between cores on a chip）；
- 核心与其**缓存之间**的通信（Communication between a core and its cache）；
- 核心与**主存之间**的通信（Communication between a core and memory）。

### Slide 25 · 将并行系统视为广义存储层级

![Slide 25：从单处理器视角看到的广义存储层级金字塔——从寄存器、本地缓存、跨核缓存、本地内存一路延伸至多跳远程内存](/assets/slides/lec06/slide-25.jpg)

我希望你以更通用的方式理解“通信”：
- 处理器与其缓存之间的通信；
- 处理器与内存（例如同一台机器上的本地内存）之间的通信；
- 处理器与远程内存（例如集群中另一节点上的内存，需发送网络消息访问）之间的通信。

从单个处理器（`Proc`）视角出发，整套并行机器构成一座由快到慢、由小到大的**广义存储层级金字塔**（*Extended Memory Hierarchy*）：

| 金字塔层级（自顶向下） | 英文原标 | 延迟 / 带宽 / 容量趋势 |
| :--- | :--- | :--- |
| 处理器寄存器 | `Reg` | **延迟更低、带宽更高、容量更小**（Lower latency, higher bandwidth, smaller capacity） |
| 本地 L1 缓存 | `Local L1` | 极低延迟、极高带宽 |
| 本地 L2 缓存 | `Local L2` | 较低延迟、高带宽 |
| 其他核心的 L2 缓存 | `L2 from another core` | 跨核片上一致性通信 |
| 共享 L3 缓存 | `L3 cache` | 片上共享大容量缓存 |
| 本地主存 | `Local memory` | 片外 DRAM，受内存总线带宽限制 |
| 远程主存（1 跳网络） | `Remote memory (1 network hop)` | 跨节点单跳网络消息 |
| 远程主存（$N$ 跳网络） | `Remote memory (N network hops)` | **延迟更高、带宽更低、容量更大**（Higher latency, lower bandwidth, larger capacity） |

- **左侧核心论断**：
  - 凡是无法在本地存储器中满足的访问，都会触发向下一层级的通信（*Accesses not satisfied in local memory cause communication with next level*）；
  - 因此，**在每一个层级上管理好数据局部性以减少通信总量**，都至关重要（*So managing locality to reduce the amount of communication performed is important at all levels.*）。

### Slide 26 · 实例：CPU 到内存的单次通信时间线

![Slide 26：单次缓存未命中 Load 指令的 CPU 至内存通信时间线拆解](/assets/slides/lec06/slide-26.jpg)

上方展示了 `Processor`、`L1 Cache`、`L2 Cache` 与 `Memory` 之间的数据返回路径；下方时间轴（`time`）将一次发生 L1/L2 缓存未命中的 `load` 操作精确拆分为多个阶段：

1. **处理器发射 Load 指令**（绿色块：`Processor issues load instruction`）；
2. **L1 缓存查询**（第一个浅灰块：`L1 cache lookup`）；
3. **L2 缓存查询**（第二个浅灰块：`L2 cache lookup`）；
4. **向主存发送请求**（宽浅灰块：`Send request to memory`）——从发射指令直至首字节数据开始经内存总线返回这一区间，共同构成**访存总延迟**（`total latency of memory access`）；
5. **经内存总线传输整个缓存行**（蓝色块：`Transfer cache line from memory over memory bus`，图例标注：`蓝色块 = 在内存总线上发送缓存行所需的时间`）；
6. **将目标数值送入处理器寄存器**（蓝色块末端箭头：`Transfer value to processor register`）。

### Slide 27 · 回顾：第 3 讲中的带宽受限执行

![Slide 27：回顾第 3 讲带宽受限执行示例——每加载一个缓存行仅执行 2 条算术指令](/assets/slides/lec06/slide-27.jpg)

- **图例说明**（横轴为 `time`）：
  - **橙色块** = 算术指令（`Math instruction`）；
  - **绿色块** = 加载指令（`Load instruction`）；
  - **浅灰块** = 发往内存的加载命令等待期（`Load command sent to memory (part of mem latency)`）；
  - **蓝色块** = 从内存总线传输数据（`Transferring data from memory`）。
- **场景说明**：这是第 3 讲中讨论过的典型示例——**处理器每加载一个缓存行仅执行 2 条指令**（*This was an example where the processor executed 2 instructions for each cache line load*）。随着多条加载请求流水化发出，各缓存行的蓝色传输阶段在时间轴上迅速无缝拼接、占满整条内存总线。

### Slide 28 · 算术指令完成速率受限于内存带宽

![Slide 28：内存带宽受限执行稳态图——内存总线 100% 满载，处理器在红色阴影区间停顿等待数据](/assets/slides/lec06/slide-28.jpg)

**原页标题**：完成算术指令的速率受限于内存带宽（*Rate of completing math instructions is limited by memory bandwidth*）。

- **图例与红字核心结论**：
  - 橙色块 = 算术指令（`Math instruction`）；蓝色块 = 从内存传输数据（`Transferring data from memory`）。
  - **内存带宽受限执行！**（*Memory bandwidth-bound execution!*）：指令执行速率完全取决于内存系统供给数据的速率。
  - **红色纵向阴影区**（`Red regions`）：处理器核心处于**停顿**（stalled）状态，被迫等待下一条指令所需的数据从内存返回。
  - **总线满载**：注意蓝色块在稳态下占用了 **100% 的时间**——内存已经达到物理传输极限，不可能传得更快了！
- **稳态深度思考**（右下角黑字）：
  > 请说服自己：在**稳态**（steady state）下，处理器核心的利用率**仅仅是指令吞吐率与内存吞吐率的函数**，而**与内存访问延迟（memory latency）或在途未完成内存请求数（number of outstanding memory requests）无关**。

### Slide 29 · 针对上一页稳态图的四个深入问题

![Slide 29：针对带宽受限稳态执行时间线的四个课堂思考题](/assets/slides/lec06/slide-29.jpg)

关于 Slide 28 的几个好问题（附分析要点）：

1. **如何从图中看出内存总线已被完全利用？**
   - 观察时间轴上代表内存数据传输的蓝色块：在进入稳态后，各个蓝色块首尾严丝合缝地连续衔接，占满 100% 的时间轴，不存在任何总线空闲缝隙。
2. **如果要表现更高的内存延迟（注意：内存请求依然是流水化的，且内存总线带宽保持不变），该如何画出这张图？**
   - 每条加载请求发出后到对应蓝色数据块返回之间的水平等待跨度会向右拉长；但由于请求是流水化的且总线带宽未变，每个蓝色块的宽度不变，在进入稳态后它们依然首尾相连、100% 占满总线，因此稳态核心利用率与指令完成速率完全不变。
3. **如果内存总线带宽提高了，这张图会发生什么变化？**
   - 每个蓝色传输块的水平宽度（传输单个缓存行的时间）会按比例变窄，相邻两组算术指令之间的红色停顿区会明显缩短甚至完全消失，总执行时间大幅减少。
4. **如果算术指令与加载指令的比值大幅提高，处理器还会发生停顿吗？为什么？**
   - 不会（当每加载一个缓存行所需执行的算术指令耗时超过单个缓存行的总线传输耗时时）。因为核心在等待下一个缓存行送达之前有足够多的算术指令可以持续执行，反倒是内存总线会出现空闲间隙，程序由此从“内存带宽受限”转变为“计算受限”。

### Slide 30 · 算术强度（Arithmetic Intensity）

![Slide 30：算术强度的定义公式及其与通信计算比的倒数关系](/assets/slides/lec06/slide-30.jpg)

$$\text{算术强度（Arithmetic Intensity）} = \frac{\text{计算量（amount of computation，例如指令数或浮点运算数）}}{\text{通信量（amount of communication，例如字节数）}}$$

- **与带宽需求的关系**：如果将分子替换为计算所花费的执行时间，该比值（取倒数后，即通信字节数除以执行时间）便直接给出这段代码的**平均带宽需求**（*If numerator is the execution time of computation, ratio gives average bandwidth requirement of code*）。
- **与通信计算比的关系**：
  - $\dfrac{1}{\text{“Arithmetic intensity”}} =$ **通信计算比**（communication-to-computation ratio）；
  - 有些人习惯使用“通信计算比”这一说法；
  - 我（Kayvon 教授）觉得“算术强度”更加直观，因为**数值越高越好**（higher is better）；
  - 而且这个词听起来也更酷（*It also sounds cooler*）。
- **对现代硬件的决定性意义**：为了高效利用现代并行处理器，程序必须拥有**高算术强度**（即低通信计算比），因为现代芯片的峰值计算能力与可用内存带宽之间的比值极高（回想第 3 讲中的逐元素向量乘法示例）。

---

## 4. 固有通信、人为通信与缓存失效机制（Slides 31–40）

### Slide 31 · 通信的两大成因

![Slide 31：过渡页——产生通信的两大原因：固有通信与人为通信](/assets/slides/lec06/slide-31.jpg)

并行程序中通信的产生可分为两大截然不同的原因：

- **固有通信**（Inherent communication）
- **人为通信**（Artifactual communication）

### Slide 32 · 固有通信（Inherent Communication）

![Slide 32：固有通信示意图——网格求解器中 P1 与 P3 向 P2 发送幽灵行属于算法本质必需的通信](/assets/slides/lec06/slide-32.jpg)

- **定义**：在并行算法中**必须发生**（*must occur*）的通信；这种通信是由算法本质所决定的（fundamental to the algorithm）。
- **图示案例**：在课堂开篇的消息传递网格求解器示例中，相邻处理器（`P1` 与 `P3`）向 `P2` 发送边界幽灵行（`Send row`）的数据交换，正是典型的**固有通信**。

### Slide 33 · 降低固有通信：1D 分块分配 vs. 1D 交错分配

![Slide 33：任务分配对固有通信的影响——1D 分块分配（算术强度正比于 N/P）对比 1D 交错分配（算术强度恒为 1/2）](/assets/slides/lec06/slide-33.jpg)

优秀的**任务分配**（assignment）决策能够有效降低固有通信量（从而提高算术强度）。以 $P$ 个处理器求解 $N \times N$ 网格为例：

1. **1D 分块分配**（左图：`1D blocked assignment: N x N grid`）：
   - 将连续的 $N/P$ 行整体划归同一个处理器（`P1, P2, P3, P4`）；图中以 `P2` 为例，仅需与上下相邻处理器交换两条灰色高亮的边界行（共 $2N$ 个元素）。
   - 算术强度：
   $$\frac{\text{elements computed (per processor)} \approx N^2 / P}{\text{elements communicated (per processor)} \approx 2N} \propto \frac{N}{P}$$

2. **1D 交错分配**（右图：`1D interleaved assignment: N x N grid`）：
   - 按行轮流循环分配给 `P1, P2, P3, P4, P1, P2...`；图中以 `P2` 负责的每一行为例，更新该行都必须从上下两行（图中灰色高亮的 `P1` 与 `P3` 的行）接收数据，相当于每计算 1 行就要通信 2 行。
   - 算术强度退化为与 $N$、$P$ 无关的极低常数：
   $$\frac{\text{elements computed}}{\text{elements communicated}} = \frac{1}{2}$$

### Slide 34 · 降低固有通信：2D 分块分配（2D Blocked Assignment）

![Slide 34：2D 分块分配示意图——N x N 网格划分为 P 个二维子块，算术强度提升至 N/sqrt(P)](/assets/slides/lec06/slide-34.jpg)

将 $N \times N$ 网格（共 $N^2$ 个元素）按二维子块均匀划分为 $P$ 个正方形区域（左图展示 `P1`–`P9` 共 9 个处理器，每个子块边长为 $N/\sqrt{P}$）：

- **每处理器计算元素数**（elements computed per processor）：$\dfrac{N^2}{P}$
- **每处理器通信元素数**（elements communicated per processor）：$\propto \dfrac{N}{\sqrt{P}}$（四周 4 条边共计 $4N/\sqrt{P}$）
- **算术强度**（arithmetic intensity）：$\dfrac{N}{\sqrt{P}}$

**底部三点核心结论**：
- 通信扩展性在**渐近意义上优于** 1D 分块分配（$\frac{N}{\sqrt{P}}$ 显著优于 $\frac{N}{P}$）；
- 通信开销仅随处理器数 $P$ **亚线性**（sub-linearly）增长；
- 该任务分配方案自然契合了算法本身的**二维空间局部性**（2D locality）。

### Slide 35 · 人为通信（Artifactual Communication）

![Slide 35：固有通信与人为通信的严格定义区分](/assets/slides/lec06/slide-35.jpg)

- **固有通信**（Inherent communication）：在给定任务分配方案下，为完成算法在根本上必须在不同处理器间传递的信息量（前提是理想化假设：拥有无限容量的缓存、支持最小粒度的精确传输等）。
- **人为通信**（Artifactual communication）：**除此之外的一切其他通信**（人为通信源于现实计算机系统实现中的各类工程约束与硬件细节）。

### Slide 36 · 实例：由缓存行为引发的人为通信

![Slide 36：过渡页——以缓存行为为例剖析内存与处理器之间的人为通信](/assets/slides/lec06/slide-36.jpg)

- **示例**：由**缓存**（caches）行为所引发的人为通信。
- 在这一场景中，通信发生在**主存与处理器之间**（between memory and the processor）。

### Slide 37 · 网格求解器的行主序遍历：首个元素更新后的缓存状态

![Slide 37：行主序遍历第 1 步——更新左上角红点后，蓝色区域标出当前驻留在缓存中的 3 个缓存行](/assets/slides/lec06/slide-37.jpg)

**模型假设**：
- 网格数据在内存中采用**行主序**（row-major）存储布局；
- 每个缓存行（cache line）容纳 **4 个网格元素**；
- 缓存总容量为 **24 个网格元素**（即 **6 个缓存行**）。

**图解说明**（红字标注）：回顾网格求解器的五点模板访存模式。当处理器刚刚完成对左上角第一个内部元素（红点）的更新时，**蓝色区域**展示了此刻驻留在缓存中的数据——恰好是第 0、1、2 行最左侧的 3 个缓存行（共 12 个元素），缓存尚未装满。

### Slide 38 · 网格求解器的行主序遍历：完成第一行后的缓存状态

![Slide 38：行主序遍历第 2 步——处理完第一行所有红色输出元素后，容量仅 6 行的缓存中仅保留右侧 6 个缓存行](/assets/slides/lec06/slide-38.jpg)

- 维持相同假设：行主序布局、每缓存行 4 个网格元素、缓存总容量 24 个元素（6 个缓存行）。
- 当程序沿行主序从左到右扫描并完成**第一行全部输出元素**（整排红点）的更新后，**蓝色区域**展示了此时残留在缓存中的数据：由于缓存最多只装得下 6 个缓存行，第 0、1、2 行最左侧的 3 个缓存行早已被新加载的右侧缓存行逐出，缓存中仅剩下右端的 6 个缓存行。

### Slide 39 · 行主序遍历的缺陷：对同一数据的复用间隔过长

![Slide 39：行主序遍历引发容量失效——折返处理第 2 行首元素时，此前访问过的 (0,1),(1,1),(2,1),(0,2),(2,2) 已被逐出，导致每计算 4 个输出需加载 3 个缓存行](/assets/slides/lec06/slide-39.jpg)

**原页标题**：行主序遍历的问题在于——对同一数据的前后两次访问之间相隔时间太长（*Problem with row-major traversal: long time between accesses to same data*）。

- 维持相同假设：行主序布局、每缓存行 4 个网格元素、缓存总容量 24 个元素（6 个缓存行）。
- **容量失效分析**：尽管元素 `(x, y) = (0, 1), (1, 1), (2, 1), (0, 2), (2, 2)` 在处理第一行时全部已经被访问过，但在折返开始处理**第二行第一个输出元素**（红点）时，它们**已经不在缓存中了**（图中蓝色缓存区域全部停留在网格右上角）。
- **红色代价结论**：因此，该程序**每计算 4 个输出元素，就必须从内存加载 3 个缓存行**（*As a result, this program loads three cache lines for every four elements of output.*）。

### Slide 40 · 人为通信的三大硬件成因（附 4C 失效、数据布局与伪共享延伸）

![Slide 40：人为通信的三大典型硬件成因——最小传输粒度、写分配非必要读取与有限缓存容量](/assets/slides/lec06/slide-40.jpg)

幻灯片归纳了导致人为通信的三类典型系统细节：

1. **系统存在最小数据传输粒度**（System has minimum granularity of data transfer）：系统被迫传输比应用实际需求多得多的数据。
   - **例**：程序只需要加载 **1 个 4 字节 `float`**，但硬件必须从内存搬运整个 **64 字节缓存行**（通信量是实际所需的 **$16\times$**）。
2. **系统操作机制本身引发非必要通信**（System operation might result in unnecessary communication）：
   - **例**：程序向内存连续写入 **16 个 4 字节 `float`**（恰好完整覆写一个 64 字节缓存行），但常规写分配（Write-Allocate）机制仍会先从主存把整个 64 字节缓存行读入缓存、将其完全覆写、最后再写回主存——带来 **$2\times$ 的额外带宽开销**（由于整行都被覆写，事前那次加载完全多余）。
3. **有限的本地复制容量**（Finite replication capacity）：缓存容量不足以在两次访问之间留住热数据，导致同一份数据被反复从主存传输给处理器（即**容量失效**，capacity misses）。

> **体系结构延伸：4C 缓存失效模型、AoS/SoA 数据布局与伪共享**
>
> 在后续课程与并行优化实践中，上述内存通信现象在缓存层面对应经典的 **4C 缓存失效分类**、数据布局与一致性问题：
> - **冷失效 / 强制失效**（Cold / Compulsory Miss）：数据首次访问引发的必然加载，可通过预取隐藏延迟；
> - **容量失效**（Capacity Miss）：工作集超出缓存总容量导致数据被过早逐出（如 Slide 39），可通过**分块**与**循环融合**消除；
> - **冲突失效**（Conflict Miss）：在有限路组相联缓存中多个热地址映射到同一缓存组引发互相驱逐，可通过数组填充（Padding）缓解；
> - **通信 / 一致性失效**（Communication / Coherence Miss）：多核写入共享数据触发写失效协议，其中跨核共享同一逻辑变量为**真共享**（固有通信），而不同核心各自修改**位于同一 64 字节缓存行内的独立变量**则会触发剧烈的缓存行乒乓迁移——即**伪共享**（False Sharing，典型人为通信），需通过 64 字节对齐填充或线程本地累加消除；
> - **AoS vs. SoA 布局**：直接对应 Slide 40 的最小缓存行传输粒度问题——当循环仅访问结构体的部分字段时，将结构体数组（AoS）转为数组结构体（SoA）可避免将无用字段装入 64 字节缓存行，同时实现满速连续 SIMD 加载。

---

## 5. 降低通信开销的核心优化技术（Slides 41–44）

### Slide 41 · 降低通信开销的技术（章节转场）

![Slide 41：章节过渡页——Techniques for reducing communication（降低通信开销的技术）](/assets/slides/lec06/slide-41.jpg)

本节介绍在实际编程中削减通信量的三项核心技术：**分块遍历**（Blocking）、**循环融合**（Loop Fusion）以及**利用数据共享进行任务协同定位**（Co-location）。

### Slide 42 · 通过分块（Blocking）改变遍历顺序以提升时间局部性

![Slide 42：分块遍历顺序示意图——先纵向扫完左侧 6 列条带再扫右侧条带，在同样 6 行缓存容量下将访存降至每 6 个输出加载 2 个缓存行](/assets/slides/lec06/slide-42.jpg)

**原页副标题**：“**分块**”（Blocking）：重新排列计算顺序以减少容量失效（*reorder computation to reduce capacity misses*）。

- **模型假设保持不变**：行主序布局、每缓存行 4 个网格元素、缓存总容量 24 个元素（6 个缓存行）。
- **“分块”迭代顺序**（`"Blocked" iteration order`）：
  - 不再一次性横扫整行，而是将网格纵向切分为窄条带（图中红色之字形箭头：先自上而下逐行处理左侧宽为 6 个输出元素的竖直条带，再回头处理右侧宽为 4 个输出元素的竖直条带）；
  - 图中**蓝色区域**展示了完成第一个分块第一行计算后的缓存状态（共占用 6 个缓存行，正好全部装入缓存！）：当紧接着处理该分块第二行时，上方所需的缓存行依然全部稳稳驻留在缓存中，每前进一行只需新加载最底部对应的 **2 个缓存行**。
- **红色收益结论**：现在**每计算 6 个输出元素仅需加载 2 个缓存行**（*Now load two cache lines for every six elements of output*）——平均每个输出仅耗费 $1/3$ 个缓存行，相较 Slide 39 行主序遍历的“每 4 个输出加载 3 个缓存行”（$3/4$ 个缓存行/输出），内存通信量直接降至原来的 **$4/9$**（内存带宽需求降低 **$2.25\times$**）。

### Slide 43 · 通过“融合（Fusing）”循环提升时间局部性

![Slide 43：未融合数组函数链（整体算术强度 1/3）与融合单循环（算术强度 3/5）的 C++ 代码与访存对比](/assets/slides/lec06/slide-43.jpg)

对比以下两段均用于计算 $E = D + (A + B) \times C$ 的代码：

**上方：模块化但未融合的版本**（常见于数组数学库，如 Python 的 NumPy）：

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

- **红色访存标注**：
  - `add()`：每次算术运算对应 **2 次加载、1 次存储**（算术强度 $= 1/3$）；
  - `mul()`：每次算术运算对应 **2 次加载、1 次存储**（算术强度 $= 1/3$）；
  - 三步串联调用的**整体算术强度 $= 1/3$**（共 6 次加载 + 3 次存储 = 9 次内存访问，仅完成 3 次算术运算）。

**下方：循环融合版本**：

```cpp
void fused(int n, float* A, float* B, float* C, float* D, float* E) {
    for (int i=0; i<n; i++)
       E[i] = D[i] + (A[i] + B[i]) * C[i];
}

// compute E = D + (A + B) * C
fused(n, A, B, C, D, E);
```

- **红色访存标注**：每完成 **3 次算术运算**仅需 **4 次加载、1 次存储**（算术强度 $= 3/5$，相比 $1/3$ 提升 **$1.8\times$**）。
- **底部对比与思考**：
  - 上方代码更加模块化（例如 Python 中的 NumPy 等基于数组的数学库）；
  - 下方代码的性能则好得多——**为什么？** 因为融合后，中间值 `A[i] + B[i]` 与 `(A[i] + B[i]) * C[i]` 直接保留在处理器寄存器中供下一条指令立即消费，彻底消除了中间数组 `tmp1` 和 `tmp2` 反复跨越缓存/主存的读写通信。

### Slide 44 · 优化：通过共享数据提高算术强度

![Slide 44：利用数据共享——将访问同一数据结构的线程协同调度至同一时间、同一处理器以降低固有通信](/assets/slides/lec06/slide-44.jpg)

- **利用数据共享**（Exploit sharing）：将操作相同数据的任务**协同定位**（co-locate）在一起：
  - 将操作同一个数据结构的多个线程调度在**同一时间、同一处理器**（或共享末级缓存的核心组）上运行；
  - 从而直接**减少固有通信**（reduces inherent communication），让热数据停留在本地缓存中被连续复用。

---

## 6. 资源竞争（Contention）与通信优化总纲（Slides 45–51）

### Slide 45 · 竞争（Contention）章节标题

![Slide 45：章节过渡页——Contention（资源竞争）](/assets/slides/lec06/slide-45.jpg)

在延迟与带宽之外，多路请求在同一时间窗口内争抢有限共享资源所引发的**竞争**（Contention），是导致并行程序性能雪崩的另一大元凶。

### Slide 46 · 现实类比：下午 3:00–3:20 无预约答疑时间（Office Hours）

![Slide 46：答疑排队模型设定——操作、执行资源以及步行 5 分钟、排队、解答 5 分钟三个步骤](/assets/slides/lec06/slide-46.jpg)

以教授下午 3:00–3:20 的无预约答疑时间（office hours, no appointments）为例：

- **待执行操作**（Operation to perform）：Kayvon 教授帮一位学生解答问题；
- **执行资源**（Execution resource）：Kayvon 教授本人；
- **操作步骤**（Steps in operation）：
  1. 学生从 Bytes Cafe 步行至 Kayvon 办公室（5 分钟）；
  2. 学生在门外排队等待（如需要，if necessary）；
  3. 学生提问并获得富有洞见的解答（5 分钟）。

### Slide 47 · 无预约集中访问下的排队竞争时间线

![Slide 47：3:00–3:20 无预约答疑时间线——Student 1 耗时 10 分钟，Student 4 因排队飙升至 23 分钟，Student 5 直到结束仍未得到解答](/assets/slides/lec06/slide-47.jpg)

**图例说明**（横轴为 `Time`，刻度从 2:55pm 至 3:20pm）：
- **黄色条** = 步行前往 Kayvon 办公室（5 分钟）；
- **灰色条** = 排队等待（`Wait in line`）；
- **红色条** = 获得问题解答（`Get question answered`）。

**五位学生的经历**：
- **Student 1**（2:55pm 出发，3:00pm 到达）：无人排队，立刻得到解答，**总耗时 10 分钟**；
- **Student 2**（2:55pm 出发）：排队 5 分钟，3:05–3:10pm 得到解答（总耗时 15 分钟）；
- **Student 3**（约 2:57pm 出发）：排队至 3:10pm，3:10–3:15pm 得到解答；
- **Student 4**（约 2:58pm 出发）：在灰色区漫长排队 13 分钟，直到 3:15–3:20pm 才得到解答，**总耗时飙升至 23 分钟**；
- **Student 5**（3:05pm 出发，3:10pm 到达）：直到 3:20pm 答疑结束一直处于灰色排队状态，未能获得解答。

- **底部核心结论**：**对共享资源的竞争会导致整体操作耗时大幅拉长**（而且通常会显著增加每个请求者的等待代价）。

### Slide 48 · 错峰预约彻底消除资源竞争

![Slide 48：两位学生分别预约 3pm 与 4:30pm 错峰答疑——完全无排队，双方时间成本均为最优的 10 分钟](/assets/slides/lec06/slide-48.jpg)

- **情景**：两位学生提前分别预约了不同时段来和教授讨论课程内容（标题注明 **3:00pm** 与 **4:30pm**；注：图中 Student 2 左侧文字标签笔误印作 `appt @ 4pm`，其实际时间轴为 `4:25pm → 4:30pm → 4:35pm`，对应 4:30pm 预约）。
- **效果**：由于两位学生对共享资源的访问在时间上被**错开**（staggered），全程没有出现灰色排队区，**Student 1 与 Student 2 的时间成本均稳定保持在理论最优的 10 分钟**。

### Slide 49 · 竞争、热点与树形 vs. 扁平通信

![Slide 49：资源竞争与热点（Hot Spot）定义，以及更新共享变量时的扁平通信与树形结构化通信拓扑对比](/assets/slides/lec06/slide-49.jpg)

- 任何资源都只能按一定的**吞吐率**（throughput，即单位时间内能完成的事务数量）处理请求——例如内存、通信链路、服务器、答疑时的助教（CA）等。
- 当大量请求在一个很窄的时间窗口内同时涌向同一资源时，就会发生**竞争**（Contention），该资源随之成为系统的“**热点**”（hot spot）。
- **实例：更新一个共享变量**（`Example: updating a shared variable`）：
  - **左图：扁平通信**（`Flat communication`）：下方 7 个节点同时将箭头直接指向顶部唯一中心节点。**潜在竞争极高**（但在无竞争情况下延迟最低，仅 1 跳）。
  - **右图：树形结构化通信**（`Tree structured communication`）：节点按二叉树逐层两两归约后再上传至根节点。**显著降低竞争**（但在无竞争情况下由于路径变深，延迟更高）。

### Slide 50 · 实例：分布式工作队列与工作窃取（Work Stealing）

![Slide 50：分布式工作队列与工作窃取示意图——每线程操作私有队列消除竞争，本地队列为空时随机从他人队列窃取任务](/assets/slides/lec06/slide-50.jpg)

**背景**：旨在消除多线程争抢**单一共享工作队列**（single shared work queue）所带来的严重锁竞争。

- **子问题**（Subproblems）：亦称“任务”（tasks）或“待办工作”（work to do），对应顶部一排大小不一的灰色圆角任务块。
- **分布式工作队列集合**（Set of work queues）：通常为每个工作线程（图中 `T1`、`T2`、`T3`、`T4`）各分配一个私有队列。
- **工作线程的常态操作**：
  - 从**自己**（OWN）的工作队列中拉取任务；
  - 将新生成的子任务压入**自己**（OWN）的工作队列；
  - **红字收益**：**只要所有处理器都有活可干，各线程之间完全不存在竞争！**（*no contention when all processors have work to do*）。
- **当本地工作队列变空时**：
  - 随机挑选另一个工作队列**窃取**（STEAL）任务（图中红色 `Steal!` 箭头表示空闲的 `T2` 从 `T1` 的队列中窃取任务）；
  - **红字权衡**：**此时付出一点同步开销是完全可接受的，因为该线程本来就已经无事可做、即将空转！**（*synchronization okay at this point since the thread would have sat idle anyway*）。

### Slide 51 · 总结：降低通信开销的四大支柱

![Slide 51：降低通信成本的四大维度总结——降固定开销、降延迟、降竞争与提高通信计算重叠](/assets/slides/lec06/slide-51.jpg)

- **降低发送方/接收方的通信固定开销**（Reduce overhead of communication to sender/receiver）
  - 减少发送消息的次数，增大单条消息的体积（摊薄固定开销，amortize overhead）；
  - 将大量小消息合并（coalesce）为少量大消息批量发送。
- **降低通信延迟**（Reduce latency of communication）
  - **应用开发者**：重构代码以充分挖掘数据局部性；
  - **硬件实现者**：改进底层通信架构与存储层级。
- **降低资源竞争**（Reduce contention）
  - 复制存在竞争的热点资源（例如维护线程本地副本、采用细粒度锁）；
  - 错峰调度对竞争资源的访问（stagger access）。
- **提高通信与计算的重叠度**（Increase communication/computation overlap）
  - **应用开发者**：使用异步通信原语（例如非阻塞异步消息）；
  - **硬件实现者**：采用流水线（pipelining）、硬件多线程（multi-threading）、预取（pre-fetching）与乱序执行（out-of-order exec）；
  - **前提条件**：需要在应用程序中暴露出**额外的并发度**（程序中的并发任务数需大于硬件执行单元数量）。

---

## 7. 并行软件性能分析与调优实战（Slides 52–58）

### Slide 52 · 理解并行软件性能的实用技巧（章节转场）

![Slide 52：章节过渡页——理解并行软件性能的若干实用技巧](/assets/slides/lec06/slide-52.jpg)

接下来分享一套在工程实践中剖析和理解并行软件性能的实用技巧（*Here are some tricks for understanding the performance of parallel software*）。

### Slide 53 · 黄金第一法则：永远先写最简单的并行版，再实测

![Slide 53：性能优化第一信条——永远先尝试最简单的并行方案，然后测量性能摸清现状](/assets/slides/lec06/slide-53.jpg)

> **请牢记**（Remember）：**永远、永远、永远先尝试最简单的并行解决方案，然后实测性能，看看自己当前所处的位置。**（*Always, always, always try the simplest parallel solution first, then measure performance to see where you stand.*）

### Slide 54 · 行之有效的性能分析策略

![Slide 54：性能分析两大核心步骤——判定计算/带宽/延迟/同步瓶颈，并建立高水位线评估上限](/assets/slides/lec06/slide-54.jpg)

- **第一步：判定性能主导瓶颈**——你的程序究竟受限于**计算**（computation）、**内存带宽（或内存延迟）**，还是**同步**（synchronization）？
- **第二步：尝试建立“高水位线”**（Establish "high watermarks"）：
  - 在现实硬件条件下，你最好能做到什么程度？
  - 你当前的实现距离理想最佳场景还有多远？

### Slide 55 · Roofline 性能模型（Williams et al., 2009）

![Slide 55：Roofline 模型双对数曲线——对比 Opteron X2 与 Opteron X4 的斜坡内存带宽受限区与水平计算受限区](/assets/slides/lec06/slide-55.jpg)

- **坐标轴含义**（图源自 Williams et al. 2009，横纵坐标均为以 2 为底的对数刻度）：
  - **横轴（X 轴，`Operational Intensity (Flops/Byte)`）**：横轴上不同的点对应具有不同算术强度的不同程序（刻度从 $1/4$ 到 $16$）；
  - **纵轴（Y 轴，`Attainable GFlops/s`）**：对于具有给定算术强度的程序，硬件理论上所能达到的最大指令/浮点吞吐率（刻度从 $1/2$ 到 $128$）。
- **屋顶模型的两大区域**（图中对比了 `Opteron X2` 蓝色折线与 `Opteron X4` 黄绿色折线）：
  - **斜坡区域**（`diagonal region: memory bandwidth limited execution`）：**内存带宽受限执行**。两款处理器共享相同的内存带宽斜坡（约 $16\text{ GB/s}$，表现为在 $1/4\text{ Flops/Byte}$ 处可达 $4\text{ GFlops/s}$，在 $1\text{ Flops/Byte}$ 处可达 $16\text{ GFlops/s}$），性能上限随算术强度线性攀升；
  - **水平区域**（`horizontal region: compute limited execution`）：**计算受限执行**。到达拐点后撞上处理器峰值算力天花板（`Opteron X2` 约 $18\text{ GFlops/s}$，`Opteron X4` 约 $70\text{ GFlops/s}$），此后仅提高算术强度已无法继续提速。

### Slide 56 · Roofline 模型：多层优化天花板与优化区域

![Slide 56：Roofline 多层优化天花板图——标注 TLP only、ILP/SIMD、浮点平衡以及单位步长、内存亲和性与软件预取各层限制](/assets/slides/lec06/slide-56.jpg)

在基准测试中逐层启用不同级别的优化（例如分别测出使用与不使用 SIMD 指令时的最佳性能），即可在 Roofline 图上细化出多道分层的性能天花板（图源自 Williams et al. 2009，X 轴范围 $1/8$–$16\text{ Flops/Byte}$，Y 轴范围 $1/2$–$128\text{ GFlops/sec}$）：

- **计算侧水平天花板**（蓝色阴影区，自下而上）：
  1. `TLP only`（仅开启线程级并行，约 $2.2\text{ GFlops/sec}$）；
  2. `1. ILP or SIMD`（开启指令级并行或 SIMD 向量化，约 $9\text{ GFlops/sec}$）；
  3. `2. floating-point balance` / `peak floating-point performance`（达成浮点乘加指令平衡，触及 $16\text{ GFlops/sec}$ 理论峰值）。
- **访存侧斜坡天花板**（黄色阴影区，自下而上）：
  1. `3. unit stride accesses only`（仅具备单位步长连续访存）；
  2. `4. memory affinity`（叠加 NUMA 内存亲和性优化）；
  3. `5. software prefetching`（叠加软件预取）；
  4. `peak memory bandwidth (stream)`（触及 STREAM 基准测得的峰值内存带宽）。
- **两个核函数的诊断示例**（红色竖直虚线）：
  - **`Kernel 1`（算术强度 $= 1/2$）**：穿行于黄色与黄绿重叠区域，说明访存优化（亲和性、预取）与 SIMD 均可显著抬高其上限，但最终上限锁死在内存带宽斜坡上（约 $8\text{ GFlops/sec}$）；
  - **`Kernel 2`（算术强度 $= 4$）**：穿行于蓝色区域，即使仅靠基础连续访存也已接近满载，必须依次突破 `ILP or SIMD` 与 `floating-point balance` 才能触达 $16\text{ GFlops/sec}$ 峰值。

### Slide 57 · 建立“高水位线”的四大受控微实验

![Slide 57：通过四项受控微实验定位性能瓶颈并建立高水位线](/assets/slides/lec06/slide-57.jpg)

通过对源码做极小的受控改动，观察执行时间的变化敏感度，即可快速建立各项优化的“高水位线”：

1. **人为增加纯“数学”指令（非访存指令）**（`Add "math" (non-memory instructions)`）：
   - 随着算术操作数增加，执行时间是否随之**线性增长**？
   - 如果是，这就强有力地证明代码目前处于**指令执行速率受限**（instruction-rate limited）状态。
2. **移除几乎所有数学运算，但保留完全相同的数据加载**（`Remove almost all math, but load same data`）：
   - 执行时间下降了多少？如果下降幅度不大，就可以高度怀疑程序存在**内存瓶颈**（memory bottleneck）。
3. **将所有数组访问全部改为 `A[0]`**（`Change all array accesses to A[0]`）：
   - 代码变快了多少？
   - （此实验让几乎所有访存都命中 L1 缓存，从而建立了**优化数据访问局部性所能获得收益的理论上限**。）
4. **移除所有原子操作与锁**（`Remove all atomic operations or locks`）：
   - 在保证程序总工作量大致不变的前提下，代码变快了多少？
   - （这建立了**降低同步开销所能获得收益的理论上限**。）

> **底部脚注（`*`）**：计算、内存访问与同步在硬件上几乎从未实现完美重叠，因此整体性能很少 100% 单纯地受限于计算、带宽或同步中的某单一因素。即便如此，程序性能对上述修改的敏感程度，依然是指示主导性能成本的极佳信号。

### Slide 58 · 使用性能分析器与硬件性能计数器

![Slide 58：对比操作系统活动监视器 CPU 占用率图的局限性与基于 Intel PCM 硬件性能计数器的精确测量代码](/assets/slides/lec06/slide-58.jpg)

- **操作系统 CPU 使用率图的局限性**：
  - 幻灯片右侧截图（原页文本写作 `Image at left`，实为右图）展示了在一台四核 Core i7 笔记本上用 Chrome 浏览网页时，macOS Activity Monitor（活动监视器）给出的“CPU History”占用率图（8 条黑色通道对应 4 物理核 × 2 超线程，其中 4 个逻辑核显示绿色/红色活动波峰）。
  - 这张图仅仅统计**操作系统将进程线程调度到处理器执行上下文上的时间百分比**；
  - **它对性能优化几乎没有帮助**（哪怕 CPU 绝大部分周期都在停顿苦等主存数据，OS 依然认为核心处于 100% 忙碌状态）。
- **底层硬件“性能计数器”**（Performance Counters）：
  - 所有现代处理器都内置了底层事件性能计数器——它们是专用硬件寄存器，可精确统计：已完成指令数（instructions completed）、时钟周期数（clock ticks）、L2/L3 缓存命中与未命中次数、从内存控制器读取的字节数等关键指标。
- **示例：Intel Performance Counter Monitor（PCM）提供的 C++ API**：

```cpp
PCM *m = PCM::getInstance();
SystemCounterState begin = getSystemCounterState();

// code to analyze goes here

SystemCounterState end = getSystemCounterState();

printf("Instructions per clock: %f\n", getIPC(begin, end));
printf("L3 cache hit ratio: %f\n", getL3CacheHitRatio(begin, end));
printf("Bytes read: %d\n", getBytesReadFromMC(begin, end));
```

- **其他常用分析工具**：另见 **Intel VTune**、**PAPI**、**oprofile** 等。

---

## 8. 进阶专题：问题规模与并行扩展性陷阱（Slides 59–68）

### Slide 59 · 附加专题：理解问题规模对性能评估的重要性

![Slide 59：附加专题过渡页——理解问题规模（Problem Size）对评估程序性能大有裨益](/assets/slides/lec06/slide-59.jpg)

- **附加幻灯片**（Bonus slides）：在评估并行程序的性能与扩展性时，深刻理解**问题规模**（problem size）引发的各类微妙效应往往能提供极大帮助。

### Slide 60 · 情景思考：出任芯片公司首席架构师的第一天

![Slide 60：情景提问——第一天入职芯片公司受命主导下一代并行处理器设计，你会问哪些问题？](/assets/slides/lec06/slide-60.jpg)

假设你入职了 `[填上你最喜欢的芯片公司]`。入职第一天走进办公室，老板对你说：

> “我们所有的资深架构师都决定今年休假一年。你的任务是主导设计我们下一代并行处理器。”

**你会先提出哪些问题？**（*What questions might you ask?*）

### Slide 61 · 如何评价一个设计是否优秀：三大核心性能指标

![Slide 61：评估处理器与并行程序设计的三大指标——绝对性能、加速比与效率](/assets/slides/lec06/slide-61.jpg)

你的老板挑选了公司最重视的核心应用，并对你说：“我希望你在这个应用上展现出优异的性能。”你如何判断自己的设计是否足够好？

- **绝对性能**（Absolute performance）
  - 通常以**挂钟时间**（wall clock time）衡量；
  - 另一常见指标：每秒操作数（operations per second）。
- **加速比**（Speedup）：由并行化带来的性能提升
  - $\text{Speedup} = \dfrac{\text{串行程序执行时间}}{\text{在 } P \text{ 个处理器上的执行时间}}$
  - 或等价表述：$\text{Speedup} = \dfrac{P \text{ 个处理器上的每秒操作数}}{\text{串行程序的每秒操作数}}$
- **效率**（Efficiency）
  - 单位资源所换取的性能（Performance per unit resource）；
  - 例如：每单位芯片面积的每秒操作数、每美元的每秒操作数、每瓦特功耗的每秒操作数。

### Slide 62 · 测量扩展性（Scaling）时的基准陷阱

![Slide 62：测量扩展性的基准选择陷阱——切勿用并行算法跑在单核上作为加速比分母，而应对比最优串行程序](/assets/slides/lec06/slide-62.jpg)

- **以网格求解器为例**：
  - 为了让程序能够并行执行，我们改动了底层算法（例如改用红黑迭代）；
  - 新算法可能收敛得更慢，从而需要更多轮迭代才能达到同样精度。
- **核心问题**：衡量加速比时，究竟应该与**并行版本跑在单个处理器上的性能**对比，还是应该与**最优串行程序**（best sequential program）对比？
- **红色常见陷阱警告**（Common pitfall）：
  > 将并行程序的加速比拿去跟**并行算法跑在单核上的成绩**作比较——这样做确实**更容易让自己看起来很厉害**（*easier to make yourself look good*），但在科学评估中必须以最优串行实现作为基准。

### Slide 63 · 实测案例：258 × 258 网格在 32 核 SGI Origin 2000 上的加速比

![Slide 63：Ocean 258 x 258 网格求解器在 32 处理器 SGI Origin 2000 上的实测加速比曲线——16 核处见顶约 9x，32 核反而跌落至约 4.5x](/assets/slides/lec06/slide-63.jpg)

- 图源自 Culler, Singh, and Gupta，展示了求解器应用 `Ocean: 258 x 258` 网格在 32 处理器 **SGI Origin 2000** 上的实测加速比曲线（横轴为处理器数量 `1, 2, 4, 8, 16, 32`，纵轴为 `Speedup`，对比 `Ideal` 理想线性直线）：
  - 在 1、2、4、8 核阶段，实测曲线紧贴理想直线；
  - 扩展到 16 核时增长乏力，仅达到约 **9 倍**加速；
  - 进一步扩展到 32 核时，加速比不升反降，直接**跌落至约 4.5 倍**！为什么会出现这种反常退化？

### Slide 64 · 原因复盘：小 $N$ 或大 $P$ 导致算术强度坍塌

![Slide 64：回顾 2D 分块任务分配——红框强调算术强度为 N/sqrt(P)，小 N 或大 P 会导致算术强度过低](/assets/slides/lec06/slide-64.jpg)

回顾 2D 分块分配的网格求解器通信模型（$N^2$ 个元素、$P$ 个处理器）：

- 每处理器计算元素数：$\dfrac{N^2}{P}$
- 每处理器通信元素数：$\propto \dfrac{N}{\sqrt{P}}$
- **红框重点公式——算术强度**：$\dfrac{N}{\sqrt{P}}$
- **红字核心诊断**：**较小的 $N$（或较大的 $P$）会导致极低的算术强度！**（*Small N (or large P) yields low arithmetic intensity!*）当核心数增至 32 而网格规模固定在 $258 \times 258$ 时，每个核心分到的计算量太小，通信与同步开销迅速压垮计算收益。

### Slide 65 · 固定问题规模加速比分析陷阱 I：问题规模过小

![Slide 65：固定问题规模评估陷阱 I——对比 N=130、258、514、1026 在 32 核上的扩展曲线，N=130 在 32 核上甚至出现负加速](/assets/slides/lec06/slide-65.jpg)

图源自 Culler, Singh, and Gupta，在 32 处理器 SGI Origin 2000 上对比了 4 种固定网格尺寸（$N = 130, 258, 514, 1{,}026$）与虚线 `Ideal` 的加速比曲线：

- **四条曲线实测表现**：
  - `N = 1,026`（$1\text{K} \times 1\text{K}$）：在 32 核上获得约 **24.5 倍**的良好加速；
  - `N = 514`：在 32 核上达到约 **14 倍**加速；
  - `N = 258`：在 16 核处见顶（约 6.8 倍），32 核回落至约 **3.9 倍**；
  - `N = 130`（右侧红圈标出 32 核数据点）：4 核后即一路下行，到 32 核时加速比跌破 1——**毫无收益！（甚至出现轻微减速）**（*No benefit! (slight slowdown)*）。
- **右侧红字解析**：
  - 对于这台 32 核机器而言，该问题规模实在太小了（通信计算比过大）；
  - 而且，强行去扩展这么小的问题本身可能也没什么实际意义（它在单核上本来就已经跑得足够快了）。
- **底部工作量粒度对比**（忠实保留原页标注）：
  - `258 x 258` 网格跑在 32 处理器上：约 **310 个网格单元/处理器**（注：按全局 $258^2 / 32 \approx 2{,}080$ 计，原页此处系以极小分块尺度强调单核计算量微薄）；
  - `1K x 1K` 网格跑在 32 处理器上：约 **32K 个网格单元/处理器**。

### Slide 66 · 固定问题规模加速比分析陷阱 II：问题过大引发“超线性加速”

![Slide 66：固定问题规模评估陷阱 II——12K x 12K 大网格在 32 核 SGI Origin 2000 上出现突破理想直线的超线性加速，16 核达约 23.5x、32 核达约 46.5x](/assets/slides/lec06/slide-66.jpg)

图源自 Culler, Singh, and Gupta，展示了超大规模网格 `Grid solver: 12 K x 12 K` 在 32 处理器 SGI Origin 2000 上相对于 `Ideal` 直线的实测加速比：

- **现象观察**：在 1、2、4、8 处理器上曲线紧贴理想直线（8 核约 8 倍）；但从 16 核起发生剧烈跃迁——**16 核达到约 23.5 倍、24 核约 33.5 倍、32 核高达约 46.5 倍**，远超 32 核的理论线性上限！
- **右侧原理解析**：
  - **这里出现了超线性加速（super-linear speedup）！** 当处理器数量足够多时，分配给每个处理器的那块网格子区终于缩小到能够**装入本地缓存**（关键工作集完整驻留在每处理器私有缓存中），引发缓存命中率暴涨与访存开销断崖式下降。
  - **另一个典型例子**：如果固定问题规模对于单台机器而言过于庞大，单机运行时的工作集甚至装不下主存，导致频繁**向磁盘抖动交换**（thrashing to disk）——这会让问题搬到拥有更大总内存的大型并行机上后，测出的加速比看起来“惊为天人”！

### Slide 67 · 全面理解并行扩展性（Scaling）

![Slide 67：并行扩展性全面总结——问题规模与机器规模的复杂交互、固定规模评估双向陷阱与同步扩展问题规模的弱扩展思维](/assets/slides/lec06/slide-67.jpg)

- **问题规模与并行机规模之间存在复杂的交互关系**：
  - 它会直接影响负载均衡（load balance）、并行开销（overhead）、算术强度（arithmetic intensity）以及数据访问局部性（locality of data access）；
  - 这些影响往往非常剧烈，且高度依赖于具体应用。
- **采用固定问题规模（强扩展）来评估机器存在严重隐患**：
  - **问题太小**：
    - 并行化带来的额外开销盖过了并行收益（甚至导致性能倒退）；
    - 该规模也许适合小规模机器，但放在大规模机器上极不恰当（无法反映大型机器的真实使用场景！）。
  - **问题太大**（针对大型机器选定的问题规模）：
    - 关键工作集在小型机器上可能根本“装不下”（引发向磁盘抖动交换、工作集溢出缓存，或者干脆无法运行）；
    - 当关键工作集在大机器上“装得下”而在小机器上“装不下”时，就会产生虚高的**超线性加速**。
- **随机器规模同步放大问题规模（弱扩展思维）**：
  - 随着并行计算机规模不断扩大，**同步增大问题规模**往往是更合理的评估与应用方式——**人们花钱买一台更大的机器，通常是为了计算更大规模的问题，而不仅仅是为了把同一个小问题算得更快**（*buy a bigger machine to compute more, rather than just compute the same problem faster*）。

### Slide 68 · 全讲优化技巧总结（Summary of Tips）

![Slide 68：全讲优化技巧总复盘——持续测量、建立高水位线与审视问题规模匹配度](/assets/slides/lec06/slide-68.jpg)

- **测量、测量、再测量……**（Measure, measure, measure…）
- **为你的程序建立“高水位线”**（Establish high watermarks for your program）
  - 搞清楚你的程序究竟是**计算受限**（compute bound）、**同步受限**（synchronization bound），还是**带宽受限**（bandwidth bound）？
- **时刻留意规模缩放问题**（Be aware of scaling issues）：当前的问题规模对于你的目标机器来说，是否“大小合适”（well sized）？
