如果说 [Lecture 05](../lec05-perfopt1/) 聚焦于“让所有处理器核心都有活干”（通过负载均衡与动态调度压缩空闲等待 $T_{\text{idle}}$），那么本讲则直击多核与分布式并行系统的另一半生死线：**让拿到任务的核心不再干等数据与争抢资源**（通过局部性优化、通信削减与去竞争架构压缩通信停顿 $T_{\text{comm}}$ 与同步排队 $T_{\text{sync}}$）。

本精学导读基于 **Stanford CS149 Lecture 06**（Performance Optimization Part II: Locality, Communication, and Contention）原版 68 页讲义深度重构，沿“核心脉络与硬件拓扑直觉 → 显式通信、Roofline 与数学推导 → 人为通信、伪共享与竞争治理 → 性能剖析实战、互动实验与自测推导”主线展开，为后续 [Lecture 07（GPU 架构与 Shared Memory 分块）](../lec07-gpuarch/)、[Lecture 13（算子融合与调度搜索）](../lec13-aiperfopt/) 以及 [Lecture 14（缓存一致性协议）](../lec14-coherence/) 建立统一的量化心智模型。

---

## 一、核心脉络与直觉建立：打破“平坦内存”幻觉

### 1.1 第一性原理：抽象的简洁 vs 物理实现的昂贵

在前五讲中，我们默认所有处理器核都连接到一块提供“单一共享地址空间”的平坦内存，执行一条 `load R0, [X]` 似乎与执行一条加法指令同样轻巧。然而在现代计算机的硅片物理层面，这套统一抽象的底层是一座极其复杂的**多级缓存与互连网络迷宫**（Slides 3–4）。

![Slide 4：现代多核处理器共享地址空间的物理实现——每个核心独享 32 KB L1 与 256 KB L2 私有缓存，跨核共享 20 MB L3 缓存，最底层通过内存控制器连接 32 GB 片外 DRAM，单条 load 指令背后可能触发多级缓存查找与主存访问](/assets/images/perfopt2_s04.png)

要建立高性能并行程序的直觉，必须完成一次关键的**认知升维**（Slides 24–25）：**不要把“通信”狭义地理解为机器之间的网络发包，而要把整台并行计算机看作一座广义扩展的存储金字塔**。从单个处理器核心的视角向外看，任何未能在本层存储命中的访问，本质上都是在向更远层级发起一次“通信”：

```text
+---------------------------------------------------------------------------------+
| 存储层级（单核视角）          典型容量          访问延迟          峰值带宽        |
+---------------------------------------------------------------------------------+
| 寄存器 (Registers / YMM)      ~2–8 KB          1 cycle          > 10 TB/s       |
| 本地 L1d 缓存 (Private)       32–48 KB         4–5 cycles       ~1–2 TB/s       |
| 本地 L2 缓存 (Private)        256 KB–2 MB      12–15 cycles     ~400–800 GB/s   |
| 远端核 L2 / 共享 L3 切片      16–256 MB        40–70 cycles     ~200–500 GB/s   |
| 本地 DRAM (同 Socket)         64–512 GB        200–300 cycles   ~50–300 GB/s    |
| 跨 Socket NUMA / 1 跳网络     TB 级            400–3000 cycles  ~25–100 GB/s    |
| 远端节点内存 (N 跳网络)        PB 级            微秒–毫秒级      ~10–100 GB/s    |
+---------------------------------------------------------------------------------+
   <-- 越靠近核心：容量越小、延迟越低、带宽越高；越远离核心则全面反转 -->
```

<div class="intuition-box" markdown="1">
<div class="box-label">核心直觉 · 局部性是跨越所有硬件层级的统一货币</div>

无论是在单核内部把数据留住于 32 KB L1 缓存（避免访问 DRAM），还是在双路服务器中把线程绑在本地内存节点（避免跨 Socket 访问），抑或在超算集群里减少 InfiniBand 网络消息，底层遵守的都是同一条物理铁律：**计算越来越便宜，数据搬运越来越昂贵**。管理局部性（Locality）以削减通信量，是并行系统每一层级的头等要务。

</div>

### 1.2 共享地址空间的互连拓扑与 NUMA 现实

“任意核心可直接读写任意内存地址”的硬件承诺（Slide 5）在核数增长时会面临剧烈的互连面积与带宽约束（Slides 6–9）：

| 片上 / 跨片互连拓扑 | 代表硬件（讲义案例） | 架构机制与量化指标 | 扩展性与局部性代价 |
| :--- | :--- | :--- | :--- |
| **交叉开关（Crossbar）** | Sun Niagara 2 / UltraSPARC T2（8 核，Slide 7） | 任意核心直连任意 L2 存储体，$O(1)$ 跳统一延迟 | 硅片面积按 $O(P^2)$ 膨胀——仅 8 核的 Crossbar（CCX）就占掉约 **1 个完整 CPU 核心的面积**，极难扩至数十核 |
| **环形总线（Ring）** | Intel Sandy Bridge / Kaby Lake（Slide 6） | 4 条独立环分工传输：Request / Snoop / Ack / 32B Data；4 个 2 MB L3 切片 + 系统代理 + 核显共 6 节点，每 L3 存储体双向接环 | 面积仅 $O(P)$；3.4 GHz 下各核访问本地切片时峰值聚合带宽达 **~435 GB/s**，但远端切片跳数变长 |
| **多插槽与片内 NUMA** | 现代多路服务器与高核数 Mesh 处理器（Slide 8） | 物理内存分挂在不同 Socket 的内存控制器下，经片间互连互通 | **非均匀访存（NUMA）**：不同核心访问同一地址 $X$ 的延迟与带宽显著不同；即便在**单插槽芯片内**，各核到不同 L3 切片的距离差异也构成微 NUMA 效应 |

### 1.3 全讲优化知识图谱

整堂 Lecture 06 的核心工程武器库可以收束为一张四维诊断与优化地图：

```text
                       [ 并行程序通信与访存性能瓶颈 ]
                                     |
        +--------------------+-------+-------+--------------------+
        |                    |               |                    |
        v                    v               v                    v
  1. 显式通信与重叠     2. 削减固有通信   3. 消除人为通信       4. 治理热点竞争
  - 消息传递 + 幽灵单元 - Roofline 建模   - 空间/时间分块      - 错峰访问(Staggering)
  - 奇偶配对破死锁      - 1D -> 2D 划分   - 循环融合(Fusion)   - 树形归约替代扁平竞争
  - 异步 Isend/Irecv    - 任务数据共置    - 写分配绕过 / SoA   - 分布式队列 + 工作窃取
    与内部计算流水重叠                    - 消除伪共享(MESI)
                                     |
                                     v
           [ 实证闭环：高水位线受控实验 + 硬件 PMU 计数器 + 强/弱扩展评估 ]
```

---

## 二、关键机制、数学推导与代码剖析

### 2.1 消息传递模型：让通信显式化、消除死锁与实现计算重叠

当处理器规模突破单机共享内存的物理成本上限时，**消息传递模型（Message Passing）**成为集群与超级计算机（如 InfiniBand 互联工作站集群，Slides 10–13）的基石：每个线程/进程运行在完全隔离的**私有地址空间**中，彼此只能通过显式调用 `send(buf, dst, tag)` 与 `recv(buf, src, tag)` 交换数据。

#### 幽灵单元（Ghost Cells）与显式数据复制

以贯穿课程的 2D 网格求解器（红黑松弛 / 五点模板，Slides 14–18）为例：将 $N \times N$ 网格按行切分给 $P$ 个进程，每个进程分配 `(rows_per_thread + 2) × (N + 2)` 的本地数组 `localA`。其中第 `0` 行与第 `rows_per_thread + 1` 行称为**幽灵单元（Ghost Cells）**——它们不属于本进程“拥有”，而是从上下相邻进程的地址空间显式复制而来的边界只读副本。

```cpp
// Slide 18 原始结构（隐藏致命阻塞死锁陷阱！）
void solve_deadlock_prone() {
    bool done = false;
    while (!done) {
        float my_diff = 0.0f;
        // 阶段 1：所有线程同时先 send，再 recv
        if (tid != 0)
            send(&localA[1][0], sizeof(float) * (N + 2), tid - 1, MSG_ID_ROW);
        if (tid != num_threads - 1)
            send(&localA[rows_per_thread][0], sizeof(float) * (N + 2), tid + 1, MSG_ID_ROW);
        if (tid != 0)
            recv(&localA[0][0], sizeof(float) * (N + 2), tid - 1, MSG_ID_ROW);
        if (tid != num_threads - 1)
            recv(&localA[rows_per_thread + 1][0], sizeof(float) * (N + 2), tid + 1, MSG_ID_ROW);
        // 阶段 2：本地五点模板计算 + 规约收敛判断（略）
    }
}
```

#### 同步阻塞 `send/recv` 死锁根因与奇偶配对解法

观察 Slide 20–21 给出的同步（阻塞）语义：
- **`send()`** 必须等到接收方调用 `recv()`、将数据完整拷贝入接收方地址空间并发回 ACK 后才会返回；
- **`recv()`** 必须等到数据到达并完成拷贝、发出 ACK 后才会返回。

一旦上述代码使用同步阻塞 `send/recv`，就会立即触发**全员循环等待死锁**：`T0` 调用 `send` 向 `T1` 发消息并卡住等待 `T1` 的 `recv`；而 `T1` 也在第 1 条 `send` 中向 `T0` 发消息并卡住等待 `T0` 的 `recv`——没有任何一个线程能够推进到 `recv()` 语句！

**修复方案 1（同步奇偶配对，Slide 22）**：按线程编号奇偶性错开收发顺序，彻底打破环路等待：

```cpp
// Slide 22：奇偶配对（Odd-Even Ordering）消除同步 send/recv 死锁
if (tid % 2 == 0) {
    sendDown(); recvDown();   // 偶数线程先发后收（先向下配对，再向上配对）
    sendUp();   recvUp();
} else {
    recvUp();   sendUp();     // 奇数线程先收后发（与偶数邻居严格互补）
    recvDown(); sendDown();
}
```

> **讲义伪代码勘误提示**：Slide 18 与 Slide 22 摘自 Culler/Singh/Gupta 教材的伪代码中存在两处小笔误（Slide 22 内层行循环写成了 `i < rows_per_thread - 1` 漏算最后两行，且主线程汇总循环写成了 `i < get_num_threads() - 1` 漏收最后一个线程）。实际编写 MPI/C++ 代码时，内部有效行必须覆盖 `i = 1` 到 `rows_per_thread`（含），汇总循环必须覆盖 `i = 1` 到 `num_threads - 1`（含）。

#### 异步非阻塞通信与通信-计算重叠（Slide 23）

即便奇偶配对消除了死锁，同步通信期间 CPU 仍处于干等网络传输的空闲状态。高性能分布式求解器采用**非阻塞异步原语**（如 `MPI_Isend` / `MPI_Irecv` + `checksend` / `checkrecv`）：
1. **立刻发起异步句柄**：`h_send = send_async(buf, ...)` 与 `h_recv = recv_async(ghost, ...)` 立即返回，底层 DMA 与网卡在后台并发搬运数据；
2. **先算不依赖幽灵行的内部区域（Interior）**：立即更新第 `2` 行至 `rows_per_thread - 1` 行，将网络延迟完全隐藏在浮点计算之下；
3. **等待完成并更新边界行（Boundary）**：调用 `checkrecv(h_recv)` 确认幽灵行就绪后，仅计算第 `1` 行与第 `rows_per_thread` 行；在调用 `checksend(h_send)` 确认发送缓冲区已安全离手前，**严禁修改或覆写待发送缓冲区**（这是异步通信最隐蔽的数据竞争 Bug 来源）。

---

### 2.2 带宽饱和稳态定理、Little 定律与 Roofline 模型

回到单机片内通信，CPU 与 DRAM 之间的访存过程是深度流水化的（Slides 26–29）：处理器发出 load → 查 L1 → 查 L2 → 发请求至内存控制器 → 经内存总线传回整条缓存行 → 写入寄存器。

#### Little 定律与带宽饱和稳态

设内存系统峰值带宽为 $\text{BW}_{\text{peak}}$（Byte/s），单次主存延迟为 $L$（秒），缓存行大小为 $S_{\text{line}} = 64\text{ B}$。根据 **Little 定律**，要把流水化的内存总线打满到 $100\%$ 利用率，系统必须同时保持在途（In-Flight / Outstanding）的并发缓存行请求数至少为：

$$N_{\text{outstanding}} \ge \frac{\text{BW}_{\text{peak}} \times L}{S_{\text{line}}}$$

代入典型服务器参数（单核分得带宽 $32\text{ GB/s}$，$L = 80\text{ ns}$，$S_{\text{line}} = 64\text{ B}$）：

$$N_{\text{outstanding}} \ge \frac{32 \times 10^9 \times 80 \times 10^{-9}}{64} = 40\text{ 个并发在途缓存行请求}$$

现代 CPU 单核的 L1 缺失状态保持寄存器（MSHR / Line Fill Buffer）通常仅有 10–16 个，因此单核往往因并发请求不足而受延迟限制；但一旦多核并行运行，全芯片总在途请求轻松超过阈值，内存总线进入 **100% 满载的带宽饱和稳态**（Slide 28）。针对 Slide 29 的四个课堂核心追问，可得出严谨的稳态推论：
1. **如何判定总线已满载**：时间轴上代表“内存总线传输缓存行”的色块首尾无缝衔接、占满 $100\%$ 时间，而处理器时间轴上出现大片等待数据的红色停顿区间；
2. **若内存延迟增大但带宽不变**：在途请求的流水线变长、首次返回更晚，但在**稳态**下总线交付缓存行的速率严格等于 $\text{BW}_{\text{peak}}$，核心利用率与稳态吞吐**完全不变**（Slide 28 核心定理）；
3. **若内存总线带宽加倍**：每个缓存行的总线占用宽度减半，数据交付速率翻倍，核心停顿区间大幅缩窄直至可能转为计算受限；
4. **若显著提高算术指令与访存指令的比值**：处理器在处理当前数据时就能完全盖住下一批缓存行的总线传输时间，红色停顿彻底消失，瓶颈从内存带宽切换至计算单元吞吐。

#### 算术强度与 Roofline 性能上界

Slide 30 正式定义了衡量代码访存效率的核心标尺——**算术强度（Arithmetic Intensity, AI）**，它恰好是通信-计算比（Communication-to-Computation Ratio）的倒数（数值越大越好）：

$$\text{AI} = \frac{W_{\text{FLOP}}}{Q_{\text{Byte}}} \quad (\text{单位：FLOP/Byte})$$

在 **Roofline 模型**（Williams et al. 2009，Slides 55–56）中，硬件峰值算力 $P_{\text{peak}}$ 与峰值内存带宽 $\text{BW}_{\text{peak}}$ 共同围出程序可达性能的绝对天花板：

$$P_{\text{att}}(\text{AI}) = \min\Big(P_{\text{peak}},\; \text{BW}_{\text{peak}} \times \text{AI}\Big)$$

水平算力屋顶与斜坡带宽屋顶的交点称为**机器平衡脊点（Ridge Point）** $I^*$：

$$I^* = \frac{P_{\text{peak}}}{\text{BW}_{\text{peak}}}$$

```text
可达性能 P_att (GFLOP/s, 对数坐标)
  ^
  |                 ______________________  <- 峰值算力屋顶 (含 SIMD + FMA)
  |                /  ____________________  <- 标量/无 SIMD 算力屋顶 (Slide 56)
  |               /  /
  |   内存带宽   /  /   计算受限区 (Compute-Bound: AI >= I*)
  |   受限斜坡  /  /    -> 优化方向：SIMD、FMA、消除分支、提升 ILP
  | (斜率=BW)  /  /
  |           /  |
  +----------+---+------------------------------> 算术强度 AI (FLOP/Byte, 对数坐标)
                 ^
             脊点 I* = P_peak / BW_peak
```

<div class="callout" markdown="1">

**Roofline 优化次序铁律**：现代多核 AVX2 CPU 的脊点 $I^* \approx 10\text{–}30\text{ FLOP/Byte}$，而 AI 加速器（如 H100 FP16 Tensor Core）高达 $\approx 295\text{ FLOP/Byte}$。如果程序实测 $\text{AI} \ll I^*$，它就被钉死在斜坡区——此时无论手写多精妙的 SIMD 指令还是展开循环，性能都不会有半点起色；**必须先通过分块、融合或数据压缩向右移动 $\text{AI}$ 跨越脊点，再向上冲击更高层级的 SIMD/FMA 算力屋顶**。

</div>

---

### 2.3 削减固有通信：划分拓扑与周长-面积比定律

Slide 31–35 将并行系统的全部通信严格切分为两类：
- **固有通信（Inherent Communication）**：在给定算法与任务分配方案下，即使假设拥有**无限容量缓存**和**按单字最小粒度传输**，仍不可避免必须在处理器间交换的数据量；
- **人为通信（Artifactual Communication）**：除固有通信外的一切额外搬运，源于现实硬件的具体实现约束（有限缓存容量、64B 缓存行粒度、写分配策略、缓存一致性伪共享等）。

#### 2D 网格的 1D 交错 vs 1D 分块 vs 2D 分块（Slides 33–34）

考虑在 $P$ 个处理器上更新 $N \times N$ 网格的五点模板，每个处理器负责计算 $N^2 / P$ 个元素。不同的静态数据分配（Assignment）直接决定固有通信的渐近标度律：

| 划分方案 | 单核持有区域形状 | 单核每轮通信元素数 | 单核计算/通信比（算术强度 $\propto$） | 强扩展（$P$ 增大）趋势 |
| :--- | :--- | :---: | :---: | :--- |
| **1D 交错（Interleaved）** | 间隔分配的 $N/P$ 条离散行 | $2 \cdot \frac{N^2}{P}$（每行上下皆异核） | $\dfrac{1}{2}$（常数！） | 极差：通信量与计算量同阶 |
| **1D 行分块（1D Blocked）** | 连续的 $\frac{N}{P} \times N$ 细长条 | $2N$（仅上下 2 条边界行） | $\dfrac{N}{2P} \propto \dfrac{N}{P}$ | 较差：核数翻倍，AI 减半 |
| **2D 块分块（2D Blocked）** | $\frac{N}{\sqrt{P}} \times \frac{N}{\sqrt{P}}$ 方形子块 | $4 \cdot \frac{N}{\sqrt{P}}$（四条子块边） | $\dfrac{N}{4\sqrt{P}} \propto \dfrac{N}{\sqrt{P}}$ | **渐近最优**：通信随 $P$ 亚线性增长 |

这就是分布式与并行科学计算中的**周长-面积比（Surface-to-Volume Ratio）定律**：在固定面积 $N^2/P$ 下，正方形周长最小。当 $P > 4$ 时，2D 分块相对 1D 分块的通信削减倍数为 $\frac{2N}{4N/\sqrt{P}} = \frac{\sqrt{P}}{2}$——在 64 核上直接省下 **$4\times$** 跨核通信！

此外，Slide 44 指出另一条削减固有通信的重要原则——**利用共享并协同定位（Exploit Sharing / Co-location）**：把操作同一份共享数据结构的多个任务尽量调度到同一时间、同一处理器核上执行，使数据停留在本地 L1/L2 缓存中直接消费，避免反复跨核迁移。

---

### 2.4 消除人为通信：空间/时间分块、循环融合与 GEMM 下界

即便选定了最优的 2D 任务划分，现实硬件的三大物理机制（Slide 40）仍会制造数倍乃至数十倍的**人为通信**：
1. **最小传输粒度放大**：代码只读 1 个 4B `float`，硬件被迫搬运整条 64B 缓存行，造成高达 **$16\times$** 的通信放大；
2. **写分配（Write-Allocate / RFO）的双倍写入代价**：流式写满 16 个连续 `float`（覆盖整条 64B 缓存行）时，默认缓存写分配策略仍会先发一条 RFO（Read-For-Ownership）将旧的 64B 从 DRAM 读入缓存，覆写后再写回 DRAM——凭空产生 **$2\times$ 内存流量**（针对完全覆写且短期不再读取的大数组，应使用非临时流式存储如 AVX2 `_mm256_stream_ps` 绕过缓存直写合并缓冲）；
3. **有限缓存容量引发的容量失效（Capacity Miss）**：工作集大于缓存容量，导致数据在被下一次复用前就被 LRU 逐出，只能从主存反复重读。

#### 机制 1：2D 模板的空间分块（Spatial Blocking，Slides 37–39, 42）

对照讲义中极具洞察力的微缩缓存模型：**行主序存储的 $N \times N$ 网格，每条缓存行装 $L_e = 4$ 个网格元素，缓存总容量为 $C_{\text{lines}} = 6$ 条缓存行（共 24 个元素）**。

![Slide 39：行主序遍历二维网格时的容量失效困境——处理第 2 行首个输出点时，上一行刚刚访问过的左侧邻居数据早已被漫长的行尾扫描逐出 6 行缓存，导致每产出 4 个输出元素被迫重新加载 3 条缓存行](/assets/images/perfopt2_s39.png)

- **朴素行主序遍历（Slide 39）**：计算第 $i$ 行时，模板需要读取第 $i-1, i, i+1$ 三行。由于整行宽度远超 6 条缓存行的总容量，当扫描完第 $i$ 行折返第 $i+1$ 行开头时，先前载入缓存的左侧数据已被彻底冲刷。结果每推进 1 个缓存行宽度（产出 **4 个**输出点），都必须从主存重读上、中、下全部 **3 条缓存行**——平均访存代价高达 **$0.75$ 条缓存行 / 输出点**。

![Slide 42：采用竖条空间分块（Blocking）重排遍历顺序——完成第一个竖条块的首行计算时，上方两行数据完整留存在 6 行缓存中，后续逐行推进只需加载最底部新行，访存降至每 6 个输出元素仅加载 2 条缓存行](/assets/images/perfopt2_s42.png)

- **竖条空间分块（Slide 42）**：将遍历顺序改为按宽度 $B_x$ 的竖条从上到下扫描，严格约束三行条带的总缓存行占用不超过缓存容量：
  $$3 \cdot \left\lceil \frac{B_x + 2}{L_e} \right\rceil \le C_{\text{lines}}$$
  在 $L_e = 4, C_{\text{lines}} = 6$ 时，每行最多占 $6/3 = 2$ 条缓存行（共 8 个元素，除去左右各 1 个幽灵点，产出 $B_x = 6$ 个有效输出点）。向下推进第 $i+1$ 行时，第 $i-1$ 与 $i$ 行的 4 条缓存行全部在缓存命中，只需新载入第 $i+1$ 行的 **2 条缓存行**！访存代价骤降至 **每 6 个输出点仅 2 条缓存行**（平均 **$0.333$ 条缓存行 / 输出点**），主存通信量直接削减 **$2.25\times$**。

#### 进阶扩展：时间分块（Temporal Blocking）突破单步 AI 天花板

即便空间分块做到极致，单时间步 2D 五点模板（每点 5 FLOPs，至少 1 读 1 写共 8B）的算术强度仍被死死卡在 $\frac{5}{8} = \mathbf{0.625\text{ FLOP/Byte}}$。要突破此硬顶，必须在**时间维度**继续分块——一次载入带宽度为 $T$ 幽灵环的 $(B+2T)\times(B+2T)$ 输入区域，在片上缓存内连续推进 $T$ 个时间步，最后仅写回收缩后的 $B \times B$ 有效块。每有效输出点的主存搬运字数为：

$$q(B, T) = \frac{(B + 2T)^2 + B^2}{T B^2} = \frac{2}{T} + \frac{4}{B} + \frac{4T}{B^2}$$

固定 $B$ 对 $T$ 求导令 $\frac{\partial q}{\partial T} = 0$，得最优时间深度 $T^* = \frac{B}{\sqrt{2}}$，此时每点搬运字数降至 $\frac{4(1+\sqrt{2})}{B} \approx \frac{9.66}{B}$；结合双缓冲缓存约束 $2(B+2T^*)^2 \le M$，即可将模板算术强度从 $O(1)$ 推升至 $\Theta(\sqrt{M})$！

#### 机制 2：循环融合（Loop Fusion，Slide 43）

对比计算 $E = D + (A + B) \cdot C$ 的两种写法——这正是 NumPy / PyTorch 逐算子执行与算子融合（Kernel Fusion，见 [Lecture 13](../lec13-aiperfopt/)）之间性能天壤之别的微观缩影：

```cpp
// [模块化未融合] 3 次遍历 + 2 个大型中间数组 tmp1, tmp2 反复落盘 DRAM
add(n, A, B, tmp1);   // 2 读 + 1 写，1 运算 -> AI = 1/3 op/mem
mul(n, tmp1, C, tmp2);// 2 读 + 1 写，1 运算 -> AI = 1/3 op/mem
add(n, tmp2, D, E);   // 2 读 + 1 写，1 运算 -> AI = 1/3 op/mem
// 总计：6 读 + 3 写 = 9 次内存访问完成 3 次浮点运算 -> 整体 AI = 3/9 = 1/3

// [循环融合 Fused] 中间结果完全驻留于 CPU 寄存器，零主存往返！
void fused(int n, float* A, float* B, float* C, float* D, float* E) {
    for (int i = 0; i < n; i++)
        E[i] = D[i] + (A[i] + B[i]) * C[i];
}
// 总计：4 读 + 1 写 = 5 次内存访问完成 3 次浮点运算 -> 整体 AI = 3/5 (+80% 算术强度！)
```

如果 `n` 足够大以致 `tmp1`、`tmp2` 超过 L3 缓存容量，未融合版本每生成完 `tmp1` 就被驱逐到 DRAM，下一行 `mul` 再把它原封不动读回来——**融合直接砍掉了全部 4 次无意义的中间读写**，带宽需求瞬间下降 $44.4\%$（若计及 Write-Allocate 写分配，访存降幅甚至从 12 降至 6，直接提速 **$2\times$**！）。

#### 机制 3：分块 GEMM 与 Hong-Kung $\Omega(N^3/\sqrt{M})$ 通信下界

矩阵乘法 $C = A \times B$（$N \times N$，总算力 $2N^3$ FLOPs，片上快速存储容量 $M$ 字，每字 $s=4\text{ B}$）是局部性分块的终极理论标杆：
- **朴素 `i-j-k`**：即便 $A$ 的一行能留在缓存，也需对每个 $i$ 完整流式重读 $B$，总主存流量 $Q_{\text{naive}} \ge N^3\text{ words}$，算术强度锁死在 $\mathbf{0.5\text{ FLOP/B}}$（若计行主序跨步读 $B$ 的 $16\times$ 缓存行浪费，有效 AI 惨跌至 $\mathbf{0.031\text{ FLOP/B}}$）；
- **$b \times b$ 分块 GEMM**：令 $A, B, C$ 三个 $b \times b$ 子块同时驻留缓存（$3b^2 \le M \implies b_{\max} = \lfloor\sqrt{M/3}\rfloor$），每个 $C$ 子块沿 $k$ 维累加 $N/b$ 对子块后一次性写回，总通信量骤降至：
  $$Q_{\text{tiled}} = \left(\frac{N}{b}\right)^2\left(\frac{N}{b}\cdot 2b^2 + 2b^2\right) \approx \frac{2N^3}{b} = 2\sqrt{3}\,\frac{N^3}{\sqrt{M}}\text{ words}$$
  算术强度跃升至 $\text{AI}_{\text{tiled}} \approx \frac{b}{s} = \frac{\sqrt{M/3}}{s}$——对 256 KB L2（$b=128$）直接达到 $\mathbf{32\text{ FLOP/B}}$，跨越 CPU Roofline 脊点！
- **Hong-Kung (1981) 不可突破下界**：将执行划分为每次恰好消耗 $M$ 次慢存 I/O 的阶段（Phase）。单个阶段内快速存储最多触及 $2M$ 个 $A$、$2M$ 个 $B$ 和 $2M$ 个 $C$ 元素。由三维 **Loomis-Whitney 投影不等式**，该阶段最多完成 $|V_{\text{phase}}| \le \sqrt{(2M)^3} = 2\sqrt{2}\,M^{3/2}$ 次乘加，故完成全部 $N^3$ 次乘加所需的通信下界必然满足：
  $$Q_{\text{lower}} \ge M \cdot \frac{N^3}{2\sqrt{2}\,M^{3/2}} = \Omega\!\left(\frac{N^3}{\sqrt{M}}\right)$$
  这证明分块 GEMM 在渐近意义上已触及信息论通信下界，片上缓存容量 $M$ 的复用红利严格受制于平方根标度律。

#### 机制 4：4C 缓存失效模型、伪共享（False Sharing）与 AoS vs SoA

将单核与多核下的全部缓存缺失归入 **4C 缓存失效诊断矩阵**，可快速定位任何访存异常的硬件元凶：

| 失效类别 | 固有 / 人为 | 硬件触发根因 | 核心消除手段 |
| :--- | :---: | :--- | :--- |
| **Cold / Compulsory** | 固有 | 首次访问数据必缺失 | 硬件/软件预取、提高单次载入后的复用次数 |
| **Capacity** | 人为 | 活跃工作集 $> C_{\text{cache}}$ 被 LRU 逐出 | **空间/时间分块**、**循环融合**、降低精度（FP16/BF16） |
| **Conflict** | 人为 | 有限组相联下 2 的幂次步长地址撞入同一 Cache Set | 数组行宽填充（Padding 如 `N + 16`）、调整步长 |
| **Coherence（真/伪共享）** | 真=固有 / 伪=人为 | 写失效协议下他核写入同一 64B 缓存行置本地为 `I` | 真共享改 2D 分块/局部聚合；**伪共享用寄存器私有变量或 `alignas(64)`** |

**伪共享（False Sharing）与 AoS 带宽浪费的硬件解剖**：
1. **伪共享乒乓风暴**：当 Core 0 高频写 `counts[0]`、Core 1 高频写 `counts[1]`，尽管逻辑变量毫不相干，但二者挤在**同一条 64B 缓存行**内。每次写入都会发出 `BusRdX`（RFO）夺取整行独占权（`M`）并将对方副本置为失效（`I`），强迫对方在下次写入时承受跨核 `HITM` 脏行刷出与转移——本只需 **4 周期**的 L1 命中被拖慢至 **40–100 周期**（降速 $10\times\text{–}25\times$），核数越多越慢！
   - **双保险修复**：循环内一律累加于**栈/寄存器私有局部变量**（零内存写入、零一致性流量），退出时一次性写回 `alignas(64)` 对齐的共享槽位。
2. **AoS vs SoA 布局**：若粒子结构体 `struct Particle { float x,y,z,vx,vy,vz,m,q; };`（32B/粒子）以 **AoS** 存放，而位置积分内核只读 `x` 与 `vx`（8B），则缓存行有效载荷利用率暴跌至 **25%**（$4\times$ 带宽浪费），且拼装 8 宽 AVX2 向量被迫使用高延迟跨步 `vgatherdps`。重构为 **SoA**（独立连续数组 `x[N], vx[N]`）或 SIMD 宽度打包的 **AoSoA**（`struct Block8 { float x[8], vx[8], ...; };`），即可恢复 **100%** 缓存行利用率与单周期连续 `vmovaps` 向量加载！

---

### 2.5 竞争（Contention）排队模型与去中心化架构

即使单次操作本身延迟极低，当大量并发请求在极短时间窗口内涌向同一个吞吐受限的共享资源（内存通道、互连链路、全局锁、单汇总线程）时，该资源就会沦为**热点（Hot Spot）**，引发剧烈的排队延迟放大（Slides 45–49）。

![Slide 47：Kayvon 教授无预约答疑时间的竞争时间线——每位学生步行 5 分钟、答疑 5 分钟；但 5 位学生在 2:55–3:03 集中涌入，导致 Student 1 总耗时 10 分钟，而 Student 5 被迫漫长排队，总耗时暴增至 23 分钟](/assets/images/perfopt2_s47.png)

对比 Slide 47（无预约扎堆答疑）与 Slide 48（预约 3:00 与 4:30 错峰答疑，每位学生均只花 10 分钟），可以提炼出并行系统消除竞争的**三大工程范式**（Slides 48–51）：
1. **错峰访问（Staggering）与资源复制（Replication）**：通过错开突发同步点，或用线程本地副本/细粒度锁复制热点资源，消除排队积压；
2. **扁平通信 $\to$ 树形结构（Flat vs Tree，Slide 49）**：$P$ 个线程原子更新同一共享变量时，扁平结构在无竞争时延迟最低（$O(1)$），但高并发下串行排队深度高达 $O(P)$；改用二叉树逐层归约，虽增加了轻载时的树高延迟，却把满载竞争深度压至 $O(\log_2 P)$；
3. **中心任务队列 $\to$ 分布式私有队列 + 工作窃取（Work Stealing，Slide 50）**：每个工作线程优先从**自己的本地队列**压入与弹出任务（高负载稳态下**完全零竞争**）；只有当某个线程本地队列彻底变空时，才随机去窃取他人队列的任务——此时即便付出少量锁/原子同步开销也完全划算，因为该线程本来就要陷入空闲！

汇总 Slide 51，**降低通信总成本的四大正交纲领**如下：
- **摊薄收发开销**：减少消息条数、合并零碎小消息为大块批量传输（Bulk Transfer / Coalescing）；
- **削减通信延迟**：软件侧重构局部性（分块、融合、数据共置），硬件侧优化片上/片间互连；
- **消除资源竞争**：复制热点（私有累加器、细粒度锁、分布式队列）或错峰调度；
- **隐藏延迟（计算-通信重叠）**：软件侧采用异步消息，硬件侧靠流水线、硬件多线程、预取与乱序执行——但一切重叠的前提是**程序必须暴露出远大于物理执行单元数量的额外并发度**。

---

### 2.6 性能剖析实战：高水位线、PMU 计数器与扩展性陷阱

Slide 53 给出并行优化的第一条纪律：**永远先写出最简单、正确的并行版本，再实测定位瓶颈**——切忌在没有量测证据前盲目实施复杂优化。

#### 第一步：四项高水位线受控实验（High Watermarks，Slides 54, 57）

由于真实执行中计算、访存与同步通常部分重叠，单一指标难以直观判断瓶颈主导权。通过以下四项受控“消融实验”可迅速测出各维度的优化天花板：

| 受控实验修改 | 观测现象与诊断结论 | 揭示的优化天花板 |
| :--- | :--- | :--- |
| **1. 增加纯计算**（循环内插入无访存算术指令） | 若运行时间随新增指令数**线性增长** $\implies$ 处于 **Compute-Bound** | 需优化指令吞吐、SIMD 与 FMA |
| **2. 删除几乎全部计算**（保留完整数组读写） | 若运行时间**几乎不变** $\implies$ 处于 **Memory-Bound** | 需通过分块、融合或 SoA 降流量 |
| **3. 所有数组下标改为 `A[0]`**（强迫 100% 命中 L1） | 测得的加速比即**极致局部性改造的理论上限** | 判断是否值得砸精力做复杂分块 |
| **4. 移除所有锁与原子操作**（保持近似工作量） | 测得的加速比即**彻底消除同步竞争的理论上限** | 判断锁竞争是否为核心瓶颈 |

#### 第二步：抛弃 OS CPU 占用率，直读硬件 PMU 计数器（Slide 58）

操作系统活动监视器（如 macOS Activity Monitor / `top`）显示的“CPU 占用 100%”**对性能优化几乎毫无用处**——它只代表 OS 把线程调度在了该核上，哪怕核心有 95% 的周期都在傻等 DRAM 返回数据，OS 依然报告 100% 忙碌！必须使用硬件性能计数器工具（如 **Intel PCM**、`perf stat`、Intel VTune、PAPI）：

```cpp
// Slide 58：利用 Intel PCM C++ API 精确测量硬件微架构实测指标
PCM *m = PCM::getInstance();
SystemCounterState begin = getSystemCounterState();
run_kernel(); // 待测核心代码
SystemCounterState end = getSystemCounterState();

double ipc = getIPC(begin, end);
double l3_hit = getL3CacheHitRatio(begin, end);
uint64_t bytes_mc = getBytesReadFromMC(begin, end) + getBytesWrittenToMC(begin, end);
```

用有用总浮点运算量除以内存控制器实测总字节数 `bytes_mc`，即可算出程序的**实测 DRAM 算术强度** $\text{AI}_{\text{empirical}} = W_{\text{FLOP}} / \text{bytes\_mc}$。将其与理论固有通信 AI 相比，二者的比值精确暴露了你的代码存在多少倍的**人为通信放大**。

#### 第三步：警惕问题规模与扩展性评估的三大陷阱（Bonus Slides 59–68）

在汇报并行加速比（Speedup）与芯片效率（Perf/Area、Perf/Dollar、Perf/Watt）时，必须严守三条基准测试铁律：
1. **串行基线作弊陷阱（Slide 62）**：加速比分子必须是**最优串行算法**的耗时，绝不能拿“为了并行而收敛更慢、开销更大的并行算法跑在 1 核上”充当分母（那只是在自我陶醉地制造虚假高加速比）。
2. **固定问题规模过小导致负加速（Strong Scaling 坍塌，Slides 63–65）**：在 32 核 SGI Origin 2000 上运行 $258 \times 258$ 网格求解器时，每核仅分得约 **310 个网格点**；随着核数增至 32，由 $\text{AI} \propto N/\sqrt{P}$ 可知通信-计算比急剧恶化，并行同步开销彻底吞噬收益，甚至比 16 核更慢。用小玩具输入评测大机器毫无工程意义。
3. **固定问题规模过大制造“超线性加速”幻觉（Slide 66）**：同一台 32 核机器上跑 $1\text{K} \times 1\text{K}$ 网格时，曲线竟突破理想线性斜率出现**超线性加速（Super-linear Speedup）**！原因并非并行算法创造了魔法，而是 1 核跑时工作集溢出了单核缓存（乃至更大问题撑爆单机内存引发磁盘抖动 Thrashing），当核数增至足够多时，每核分到的子块**突然恰好装进各自私有缓存**，缓存命中率骤跳带来的非线性红利。因此成熟的性能评测应当结合 **Strong Scaling（固定总规模测降时延）** 与 **Weak Scaling（按核数同比放大问题规模测高吞吐）**，并明确标出缓存驻留临界点。

#### 五大高频工程误区（Pitfalls）速查

- **误区 1：只看 OS CPU 100% 就断定程序已吃满算力**。内存带宽受限或 False Sharing 严重停顿的程序在 `top` 中同样显示 100% 满载，唯有 PMU 的低 IPC、低 L3 命中率或满载 MC 带宽能揭露真相。
- **误区 2：用阻塞 `send/recv` 按统一顺序收发相邻数据**。在零缓冲或大消息超过 MPI eager 阈值时必然触发全员死锁；要么奇偶配对，要么全面升级为异步 `Isend`/`Irecv` + 内部计算重叠。
- **误区 3：给 Memory-Bound 内核拼命加 SIMD 宽化或超线程**。算术强度低于 Roofline 脊点 $I^*$ 时，加宽向量单元只会导致更长时间的空等总线；必须先分块、融合或重构 SoA。
- **误区 4：忽略 `counts[tid]++` 这类“逻辑独立”变量的缓存行对齐**。哪怕线程间零逻辑共享，只要物理地址落在同一 64B 缓存行内就会触发 MESI 跨核乒乓风暴，使 8 核比单核更慢。
- **误区 5：在大数组流式写场景下忽略 Write-Allocate 读分配**。普通 `C[i] = val` 会隐式产生与写流量等大的无用 DRAM 读流量，核算 Roofline 流量与优化内存带宽时极易漏算这 50% 的额外开销。

---

## 三、互动实验与自测思考题

### 3.1 互动实验：MESI 缓存一致性状态机与伪共享总线风暴追踪

下方交互状态机模拟了 **Core 0 与 Core 1 共享同一条 64 字节缓存行**时的监听一致性（Snooping MESI）状态变迁。建议按以下顺序逐步点击四个事件按钮，亲手验证“独享静默升级”与“伪共享乒乓风暴”的硬件本质差异：

1. 点击 **`Core 0 Read (Cold)`**：观察 Core 0 从主存冷加载后直接进入 **`E (Exclusive)`** 而非 `S`——这意味着后续若仅有 Core 0 自己写入，可直接静默升级 `E → M`，**零总线流量**。
2. 点击 **`Core 1 Read (Shared)`**：Core 1 发出 `BusRd`，Core 0 监听到后降级 `E → S`，两核同时持有只读副本（`S / S`），后续纯读操作均在各自 L1 本地高速命中。
3. 点击 **`Core 1 Write (Upgrade)`**：在写失效协议下，Core 1 必须先在总线广播 `BusUpgr / BusRdX` 将 Core 0 副本置为 **`I (Invalid)`**，才能安全升级为 **`M (Modified)`**。
4. 点击 **`Core 0 Write (False Sharing)`**：假设 Core 0 写入该 64B 行内的字节 0–7（如 `counts[0]`），而 Core 1 刚改写过字节 8–15（如 `counts[1]`）。Core 0 命中 `I` 触发 `BusRdX`，强迫 Core 1 将整条 64B 脏行 **Flush 回写并失效**！高频交替执行第 3、4 步，正是多核程序出现“越加核越慢”的伪共享总线风暴全过程。

<div data-widget="cs149-mesi-sim"></div>

### 3.2 高质量工程自测思考题

尝试先独立完成以下四道覆盖全讲核心考点的定量与架构推导题，再点击展开核对完整解答（对应 [WA2](../written2/) 与 [WA4](../written4/) 高频命题方向）。

<details class="problem-details">
<summary>自测题 1：阻塞消息传递死锁条件、奇偶配对时序与非阻塞通信-计算重叠（Slides 18–23）</summary>
<div class="details-body" markdown="1">

**题目**：
一个 $N \times N$ 的 2D 五点模板求解器按 1D 行分块部署在 $P = 8$ 个分布式节点上（节点编号 `0..7`，每节点拥有 $R = N / 8$ 行内部有效数据及上下各 1 条幽灵行）。
1. 为什么 Slide 18 中“所有节点先连续 `send` 上下边界，再连续 `recv` 上下幽灵行”的代码在使用**同步阻塞** `send/recv` 时会 100% 死锁？如果在某真实 MPI 实现上发现 $N = 16$ 时该代码“碰巧没死锁”，而扩大到 $N = 8192$ 时突然卡死，底层最可能是什么机制在起作用？
2. 若保留同步阻塞 `send/recv` 并改用 Slide 22 的奇偶配对方案（偶数先 `sendDown/recvDown` 再 `sendUp/recvUp`，奇数先 `recvUp/sendUp` 再 `recvDown/sendDown`），请写出完成全部上下边界双向交换共需要几个串行通信阶段（Rounds）。
3. 改用非阻塞 `Isend` / `Irecv` 实现**通信-计算完全重叠**：假设单行浮点计算耗时 $t_{\text{row}}$，单条边界行双向网络传输延迟为 $L_{\text{net}}$，要使网络延迟被内部行计算 100% 隐藏，每节点拥有的行数 $R$ 至少需满足什么不等式？

**解析与推导**：

1. **死锁根因与 MPI Eager 阈值陷阱**：
   - 在严格同步阻塞语义下，`send()` 必须等待对方进入 `recv()` 拷贝完毕并回送 ACK 才返回。节点 `tid` 在第 1 条 `send` 中等待邻居执行 `recv`，而所有邻居同样卡在自己的 `send` 中，形成全局循环等待，100% 死锁。
   - 现实 MPI 库对极小消息（如 $N=16$ 仅 64 字节）常采用 **Eager 协议**：提前将小消息拷贝进接收端预分配的内部缓冲后立即让 `send` 返回，掩盖了逻辑死锁；但当消息增大至 $N = 8192$（32 KB）超过 Eager 阈值后，MPI 自动切换为 **Rendezvous（握手）协议**，要求双方同步就绪，隐藏的死锁便立刻爆发！
2. **奇偶配对通信阶段数**：
   - 每次单向发送需要收发双方一一匹配，故需要 **4 个顺序微阶段**：
     1. 偶→奇向下传（`0→1, 2→3, 4→5, 6→7`）；
     2. 奇→偶向上回传（`1→0, 3→2, 5→4, 7→6`）；
     3. 偶→奇向上传（`2→1, 4→3, 6→5`）；
     4. 奇→偶向下回传（`1→2, 3→4, 5→6`）。
   - 虽然彻底打破了死锁，但通信呈 4 步串行且完全无法与计算重叠。
3. **非阻塞重叠所需最小行数**：
   - 节点内部第 `1` 行与第 `R` 行依赖上下幽灵行，必须在 `Waitall` 后计算；而中间共有 **$(R - 2)$ 行完全不依赖幽灵行**，可在发起 `Isend`/`Irecv` 后立即计算。
   - 要 100% 掩盖网络延迟 $L_{\text{net}}$，需满足：
     $$(R - 2) \cdot t_{\text{row}} \ge L_{\text{net}} \implies R \ge \left\lceil \frac{L_{\text{net}}}{t_{\text{row}}} \right\rceil + 2$$
   - 这也从另一角度解释了为何强扩展（$P$ 过大导致 $R = N/P$ 过小）不仅降低算术强度，还会破坏延迟隐藏条件！

</div>
</details>

<details class="problem-details">
<summary>自测题 2：Roofline 脊点、循环融合访存账本与 L2 分块 GEMM 最优尺寸推导（Slides 30, 43, 55–56）</summary>
<div class="details-body" markdown="1">

**题目**：
某多核处理器单核配备 AVX2 FMA 单元，在 3.0 GHz 主频下每周期可执行 2 条 8 宽 FP32 FMA 指令（每条 FMA 计 16 FLOPs），单核可用有效主存带宽 $\text{BW} = 24\text{ GB/s}$，私有 L2 缓存为 $256\text{ KB}$。
1. 计算该核的峰值算力 $P_{\text{peak}}$ 与 Roofline 脊点 $I^*$。
2. 在该核上计算大型 FP32 向量表达式 $E = D + (A + B) \cdot C$（所有数组远超 L3 缓存，**开启默认 Write-Allocate 写分配**）。对比 Slide 43 中“三步模块化分离调用”与“单循环融合版本”的 DRAM 总搬运字节数/元素、真实算术强度（FLOP/Byte）及 Roofline 预测吞吐加速比。
3. 若改为计算 $4096 \times 4096$ FP32 矩阵乘法 $C = A \times B$，分别求：(a) 行主序朴素 `i-j-k`（计入 $B$ 跨步访问引发的 64B 缓存行放大）的算术强度与 Roofline 性能；(b) 采用 $b \times b$ L2 分块（取 L2 容量的 75% 容纳 $3b^2$ 个元素以规避冲突失效）的最大 2 的幂次块尺寸 $b$ 与分块后算术强度，判断是否跨越脊点。

**解析与推导**：

1. **峰值算力与脊点**：
   - 每周期算力：$2 \times 8 \times 2 = 32\text{ FLOP/cycle}$；
   - $P_{\text{peak}} = 3.0 \times 10^9 \times 32 = \mathbf{96\text{ GFLOP/s}}$；
   - 脊点：$I^* = \frac{96\text{ GFLOP/s}}{24\text{ GB/s}} = \mathbf{4.0\text{ FLOP/Byte}}$。
2. **循环融合账本（计入 Write-Allocate）**：
   - 每个输出元素固定完成 **3 FLOPs**（2 加 1 乘）。在开启 Write-Allocate 时，每次对全新输出数组写 4B 实际会触发 4B RFO 读 + 4B 写回，共消耗 **8B** DRAM 流量；每次读消耗 **4B**。
   - **未融合（3 个循环，写 `tmp1, tmp2, E` 共 3 次、读 6 次）**：
     $$Q_{\text{unfused}} = 6 \times 4 + 3 \times 8 = 48\text{ B/elem}, \quad \text{AI}_{\text{unfused}} = \frac{3}{48} = \mathbf{0.0625\text{ FLOP/B}}$$
   - **循环融合（1 个循环，读 `A, B, C, D` 共 4 次、写 `E` 1 次）**：
     $$Q_{\text{fused}} = 4 \times 4 + 1 \times 8 = 24\text{ B/elem}, \quad \text{AI}_{\text{fused}} = \frac{3}{24} = \mathbf{0.125\text{ FLOP/B}}$$
   - **结论**：二者均远低于脊点 $4.0\text{ FLOP/B}$（完全内存带宽受限），但循环融合把真实 DRAM 流量腰斩，直接带来 **$2.0\times$ 实测加速**！若进一步对 `E` 使用 `_mm256_stream_ps` 消除写分配，流量可再降至 20B（$\text{AI} = 0.15\text{ FLOP/B}$，总提速 **$2.4\times$**）。
3. **朴素 vs L2 分块 GEMM**：
   - **(a) 朴素 `i-j-k`**：$B[k,j]$ 沿列跨步 $4096 \times 4 = 16\text{ KB}$，每次只用 4B 却搬运整条 64B 缓存行，且扫完一列即触及 $4096 \times 64\text{ B} = 256\text{ KB}$ 彻底挤爆 L2 毫无跨列复用。总流量 $Q \approx 64 N^3\text{ B}$，$\text{AI}_{\text{naive}} = \frac{2N^3}{64N^3} = \mathbf{0.03125\text{ FLOP/B}}$，预测性能仅 $24 \times 0.03125 = \mathbf{0.75\text{ GFLOP/s}}$（不足峰值的 $0.8\%$）。
   - **(b) L2 分块**：可用容量 $0.75 \times 256\text{ KB} = 192\text{ KB} = 49152$ 个 FP32 元素。约束 $3b^2 \le 49152 \implies b \le \sqrt{16384} = \mathbf{128}$。分块后主存流量 $Q_{\text{tiled}} \approx \frac{2N^3}{128} \times 4 = \frac{N^3}{16}\text{ B}$，算术强度跃升至：
     $$\text{AI}_{\text{tiled}} = \frac{2N^3}{N^3 / 16} = \mathbf{32\text{ FLOP/Byte}} \gg I^* = 4.0\text{ FLOP/Byte}$$
   - 已彻底跨越脊点进入 **Compute-Bound** 区，后续继续做 L1/YMM 寄存器微内核分块即可逼近 96 GFLOP/s。

</div>
</details>

<details class="problem-details">
<summary>自测题 3：2D 模板的 1D/2D 跨核通信、空间分块缓存行约束与时间分块收益（Slides 33–34, 39, 42, 65）</summary>
<div class="details-body" markdown="1">

**题目**：
在 $P = 64$ 核并行机上运行 $N \times N$ FP32 五点模板求解器（每点每轮 5 FLOPs）：
1. 令 $N = 1024$，对比 **1D 行分块** 与 **2D 块分块** 下每核每轮的单向幽灵边界发送字节数，以及跨核通信算术强度（FLOP / 跨核通信字节）。
2. 设单核缓存容量为 $C_{\text{lines}} = 12$ 条缓存行、每条缓存行含 $L_e = 8$ 个元素（行主序）。对超大网格（单行远超缓存容量）做类似 Slide 42 的竖条空间分块，求单条带最大有效输出宽度 $B_x$，以及相比朴素行主序遍历的缓存行加载削减倍数。
3. 若单核内改为 $B = 64$、融合 $T = 8$ 个时间步的重叠梯形时间分块，求 DRAM 层算术强度（忽略写分配），并校验双缓冲工作集是否能装入 256 KB L2。

**解析与推导**：

1. **1D vs 2D 跨核固有通信对比**（$N = 1024, P = 64, \sqrt{P} = 8$）：
   - 每核计算点数：$1024^2 / 64 = 16384$，每核算力 $W = 16384 \times 5 = 81920\text{ FLOPs}$；
   - **1D 行分块**：每核持有 $16 \times 1024$，需发送上下 2 条行共 $2 \times 1024 = 2048$ 个 `float` $= \mathbf{8192\text{ B}}$，跨核 AI $= 81920 / 8192 = \mathbf{10\text{ FLOP/B}}$；
   - **2D 块分块**：每核持有 $128 \times 128$，四边共 $4 \times 128 = 512$ 个 `float` $= \mathbf{2048\text{ B}}$，跨核 AI $= 81920 / 2048 = \mathbf{40\text{ FLOP/B}}$（跨核通信削减 $\frac{\sqrt{64}}{2} = \mathbf{4\times}$）。
2. **空间竖条分块精确缓存行账本**：
   - 朴素行主序：每前进 1 条缓存行（产出 $L_e = 8$ 个点）需重读上中下 **3 条缓存行**，即 $3/8 = \mathbf{0.375}$ 行/点；
   - 竖条分块约束：$3 \cdot \left\lceil \frac{B_x + 2}{8} \right\rceil \le 12 \implies \left\lceil \frac{B_x + 2}{8} \right\rceil \le 4$，每行最多占 4 条缓存行（32 元素），扣除左右各 1 个幽灵点，最大有效宽度 $B_x = 32 - 2 = \mathbf{30}$ 个输出点；
   - 推进下一行仅需加载底部新行的 4 条缓存行，故平均访存降至 $4/30 = \mathbf{0.1333}$ 行/点，访存削减倍数为 $\frac{3/8}{4/30} = \frac{90}{32} = \mathbf{2.8125\times}$。
3. **时间分块 DRAM 算术强度与 L2 校验**（$B = 64, T = 8$）：
   - 载入输入区 $(64 + 16)^2 = 6400$ 个 `float`（$25600\text{ B}$），写回输出区 $64^2 = 4096$ 个 `float`（$16384\text{ B}$），总流量 $Q = 41984\text{ B}$；
   - 有效计算量 $W = 8 \times 4096 \times 5 = 163840\text{ FLOPs}$；
   - 时间分块 AI $= \frac{163840}{41984} \approx \mathbf{3.90\text{ FLOP/B}}$，较单步空间分块（$0.625\text{ FLOP/B}$）跃升 **$6.24\times$**；
   - 双缓冲占用 $2 \times 80^2 \times 4\text{ B} = \mathbf{51.2\text{ KB}} \ll 256\text{ KB}$，稳稳驻留私有 L2。

</div>
</details>

<details class="problem-details">
<summary>自测题 4：用高水位线与 Intel PCM 计数器联合破案——False Sharing + AoS + Write-Allocate 复合雪崩（Slides 40, 57–58）</summary>
<div class="details-body" markdown="1">

**题目**：
某工程师用 8 线程并行处理 $N = 10^8$ 个粒子（`struct Particle { float x, y, z, vx, vy, vz, mass, charge; };`，32B/粒子）：统计 `x > 0` 的粒子总数（各线程直接 `counts[tid]++`），同时写入新位置 `out_x[i] = p[i].x + p[i].vx * dt`。实测 8 线程耗时竟然比 1 线程**慢了 $2.5\times$**，而系统监视器显示 8 个核全是 100% 占用。运行高水位线实验与 Intel PCM 后得到以下线索：
- 线索 A：将 `counts[tid]++` 注释掉后，8 线程瞬间反超单线程，且 `L1d/L3 HITM`（Hit Modified）事件数暴跌 99%；
- 线索 B：此时 `BytesReadFromMC` 实测仍高达 **3.6 GB**，`BytesWrittenToMC` 为 **0.4 GB**，且删除全部乘加计算后耗时几乎纹丝不动。

请完整诊断出造成性能雪崩的**三个底层硬件根因**，精确核算出 3.6 GB 读流量的构成，并给出总流量削减倍数与工程修复方案。

**解析与推导**：

1. **根因 1：伪共享（False Sharing）——导致 8 核比单核更慢的头号元凶**
   - 8 个线程的 `counts[0..7]`（32B 或 64B）紧挨在同一条 64B 缓存行内，8 核高频自增引发持续的 MESI `BusRdX` 与 `HITM` 脏行跨核乒乓转移；由于核心都在等待一致性事务完成，OS 仍将其记为 100% 忙碌。
   - **修复**：循环内使用线程栈/寄存器局部变量 `uint64_t local_cnt = 0;`，循环结束前一次性写入 `alignas(64)` 对齐数组。
2. **根因 2：AoS 布局引发 75% 缓存行有效载荷浪费（贡献 3.2 GB 读流量）**
   - $10^8$ 个 32B 结构体总重 $10^8 \times 32\text{ B} = \mathbf{3.2\text{ GB}}$。虽然内核只用 `x` 和 `vx` 两个字段（8B），硬件仍被迫将无用的 `y, z, vy, vz, mass, charge` 一并搬入缓存，同时阻碍连续 AVX2 加载。
   - **修复**：改组为 **SoA 布局**（独立连续数组 `float *x, *vx`），有效读流量直接压缩 $4\times$ 至 $10^8 \times 8\text{ B} = \mathbf{0.8\text{ GB}}$，并释放单周期 `vmovaps` 向量加载。
3. **根因 3：Write-Allocate 写分配制造额外 0.4 GB 无用读取**
   - 输出数组 `out_x` 大小为 $10^8 \times 4\text{ B} = \mathbf{0.4\text{ GB}}$。默认写分配策略在覆写每条新缓存行前先将其旧值从 DRAM 读进缓存，恰好解释了 $3.2 + 0.4 = \mathbf{3.6\text{ GB}}$ 的实测读流量！线索 B 中“删计算耗时不变”进一步印证程序已锁死在 DRAM 带宽斜坡上。
   - **修复**：改用非临时流式存储指令 `_mm256_stream_ps(&out_x[i], v_res)` 绕过缓存直写内存，彻底消除这 0.4 GB 无用读取。
4. **综合流量与性能核算**：
   - DRAM 总读写流量从 $3.6 + 0.4 = \mathbf{4.0\text{ GB}}$ 锐减至 $0.8 + 0.4 = \mathbf{1.2\text{ GB}}$（总流量削减 **$3.33\times$**）；叠加消除伪共享乒乓与释放 8 宽 AVX2 向量化，8 核端到端性能通常可跃升 **$15\times\text{–}30\times$**。

</div>
</details>
