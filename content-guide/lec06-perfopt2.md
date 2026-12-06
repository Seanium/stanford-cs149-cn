本精学指南面向 **Stanford CS149 Lecture 06（性能优化下：局部性、通信与竞争）**，从体系结构与硬件执行机理出发，对幻灯片中的核心概念进行**全量数学展开与硬件级直观建模**。你将完整推导出 Roofline 脊点与 Little 定律延迟隐藏边界、朴素 vs. 分块 GEMM 的算术强度与 **Hong-Kung $\Omega(N^3/\sqrt{M})$ I/O 下界**、2D 模板计算的**空间分块与时间分块（Temporal Blocking）**、64 字节缓存行上的 **MESI 伪共享（False Sharing）乒乓失效与 `alignas(64)` 消除**、以及 **AoS vs. SoA 消除 SIMD `vgather` 与带宽浪费**的精确量化账本。

## 1. 全栈坐标与核心问题地图

在 CS149 的并行系统知识图谱中，第 5 讲与第 6 讲共同构成多核 CPU 性能优化的“双翼”：
- **Lecture 05（负载均衡与调度）**解决的是“**让每个核心都有活干**”（最小化核心空闲时间 $T_{\text{idle}}$）；
- **Lecture 06（局部性、通信与竞争）**解决的是“**让每个核心拿到数据并全速运转**”（最小化访存停顿 $T_{\text{comm}}$ 与同步串行化 $T_{\text{sync}}$）。

这一讲确立的**算术强度、缓存分块、数据布局与一致性失效**规律，也是后续 **Lecture 07（GPU Coalescing 与 Shared Memory Tiling）**、**Lecture 10–13（AI 加速器 SRAM 显式分块与算子融合）**以及 **Lecture 14（MESI/目录缓存一致性协议）** 的统一理论底座。

![Slide 4：现代多核处理器的共享地址空间物理实现——私有 L1（32 KB）/L2（256 KB）、共享 L3（20 MB）与片外 DRAM（32 GB）构成的多级通信金字塔](/assets/images/perfopt2_s04.png)

### 广义存储层级与硬件量级基准

从单核视角看，任何未在当前存储层级命中的访问都会触发向下一层级的**显式或隐式通信**。理解数量级差距是所有局部性优化的前提：

```text
+------------------------------------------------------------------------------+
| 存储层级（单核视角）          典型容量        访问延迟         峰值带宽       |
+------------------------------------------------------------------------------+
| 寄存器 (Registers / YMM)     ~2–8 KB         1 cycle         > 10 TB/s       |
| 本地 L1d 缓存 (Private)      32–48 KB        4–5 cycles      ~1–2 TB/s       |
| 本地 L2 缓存 (Private)       256 KB–2 MB     12–15 cycles    ~400–800 GB/s   |
| 共享 L3 / 远端核 L2          16–256 MB       40–70 cycles    ~200–500 GB/s   |
| 本地 DRAM (同 Socket)        64–512 GB       200–300 cycles  ~50–300 GB/s    |
| 跨 Socket NUMA / 1-Hop 网络  TB 级           400–3000 cycles ~25–100 GB/s    |
+------------------------------------------------------------------------------+
```

> **片上互连扩展性约束**：如 Slides 6–7 对比所示，**交叉开关（Crossbar，如 UltraSPARC T2）**提供 $O(1)$ 跳直连但面积随核心数 $P$ 按 $O(P^2)$ 膨胀（8 核交叉开关即占去约 1 个核的面积）；**环形总线（Ring，如 Intel Sandy Bridge/Kaby Lake 的 4 条独立环：Request / Snoop / Ack / 32B Data）**以 $O(P)$ 面积实现 3.4 GHz 下 ~435 GB/s 本地切片聚合带宽，但随核数继续扩大需升级为 2D Mesh，从而在**单插槽芯片内部**就引入不同 L3 切片跳数差异导致的微 NUMA 效应。

---

## 2. 带宽饱和稳态定理、Little 定律与 Roofline 脊点推导

### 2.1 为什么稳态下“带宽”而非“延迟”决定核心利用率？

假设某处理器核心峰值算力为 $P_{\text{peak}}$（FLOP/s），内存总线峰值带宽为 $\text{BW}_{\text{peak}}$（Byte/s），单次 DRAM 访存延迟为 $L$（秒），缓存行大小为 $S_{\text{line}} = 64\text{ B}$。

依据 **Little 定律（Little's Law）**，为了把带宽为 $\text{BW}_{\text{peak}}$、延迟为 $L$ 的流水化内存总线彻底打满，硬件需要同时维持在途（Outstanding / In-Flight）的未决缓存行请求数至少为：

$$N_{\text{outstanding}} \ge \frac{\text{BW}_{\text{peak}} \times L}{S_{\text{line}}}$$

**代入典型服务器参数**：设单核可分配带宽 $\text{BW} = 32\text{ GB/s}$，内存延迟 $L = 80\text{ ns}$，$S_{\text{line}} = 64\text{ B}$：

$$N_{\text{outstanding}} \ge \frac{32 \times 10^9 \times 80 \times 10^{-9}}{64} = 40 \text{ 个并发在途缓存行请求}$$

现代 CPU 每核的 L1 缺失状态保持寄存器（MSHR / Line Fill Buffer）仅约 10–16 个，因此**单核往往因 MSHR 不足而受限于并发度（延迟受限），而多核聚合后总在途请求轻易超过总线容量进入带宽饱和稳态**。一旦总线 100% 满载，每加载 1 字节平均耗时固定为 $1 / \text{BW}_{\text{peak}}$，继续增加延迟 $L$ 只会拉长单次请求的流水线深度，而不会改变稳态下的数据交付速率与核心利用率（即 Slide 28 的稳态定理）。

### 2.2 Roofline 性能上界与机器平衡点（Ridge Point）

定义程序的**算术强度（Arithmetic Intensity, AI）**：

$$\text{AI} = \frac{W_{\text{FLOP}}}{Q_{\text{Byte}}} \quad (\text{单位：FLOP/Byte})$$

则程序在硬件上可达到的理论性能上限 $P_{\text{att}}$ 由计算屋顶与带宽斜坡共同裁定：

$$P_{\text{att}}(\text{AI}) = \min\Big(P_{\text{peak}},\; \text{BW}_{\text{peak}} \times \text{AI}\Big)$$

两条直线的交点称为**机器平衡点（Machine Balance / Ridge Point）** $I^*$：

$$I^* = \frac{P_{\text{peak}}}{\text{BW}_{\text{peak}}}$$

<div class="callout" markdown="1">
**Roofline 工程判据**：
- 若 $\text{AI} < I^*$：程序落在斜坡区（**Memory Bandwidth-Bound**），此时再怎么优化指令调度或加宽 SIMD 寄存器都几乎无益，唯一出路是**减少字节搬运 $Q$**（提升复用、循环融合、压缩数据类型、消除人为通信）。
- 若 $\text{AI} \ge I^*$：程序落在水平区（**Compute-Bound**），应着力释放 SIMD 宽度、FMA 融合乘加、消除分支与提升指令级并行（ILP）。
- 现代硬件的 $I^*$ 急剧攀升：典型多核 AVX2 CPU 的 $I^* \approx 10\text{–}30\text{ FLOP/Byte}$，而 NVIDIA H100 FP16 Tensor Core 的 $I^* \approx 295\text{ FLOP/Byte}$！
</div>

---

## 3. 核心数学推导 I：朴素 vs. 分块 GEMM 与 Hong-Kung I/O 下界

矩阵乘法 $C = A \times B$（$A, B, C \in \mathbb{R}^{N \times N}$，FP32 每元素 $s = 4\text{ B}$）是展示**通过分块将算术强度从 $O(1)$ 提升至 $O(\sqrt{M})$** 以及推导通信下界的黄金范式。

总浮点运算量为 $W = 2N^3$ FLOPs（$N^3$ 次乘加）。设快速片上缓存容量为 $M$ 个字（Words，每个字占 $s$ 字节），且问题规模满足 $N \gg \sqrt{M}$（整个矩阵远大于缓存，甚至单行 $N$ 与 $M$ 相当或更大）。

### 3.1 朴素三重循环 GEMM（Naive `i-j-k`）的访存与算术强度

```cpp
for (int i = 0; i < N; i++)
  for (int j = 0; j < N; j++) {
    float acc = 0.0f;
    for (int k = 0; k < N; k++)
      acc += A[i * N + k] * B[k * N + j];
    C[i * N + j] = acc;
  }
```

分析慢速主存与缓存之间的传输量 $Q_{\text{naive}}$（单位：元素字数）：
1. **情形 A（$N \ll M$，但 $N^2 \gg M$）**：内层 $k$ 循环扫描 $A$ 的第 $i$ 行（共 $N$ 个元素）可暂留缓存供相邻 $j$ 复用；但 $B$ 的第 $j$ 列每次都被完全重新流式读取（且行主序下跨步访问 $B[k,j]$ 引发剧烈缓存行浪费，即使理想按字计数也需读满整个 $B$ 共 $N^2$ 次，对每个 $i$ 重复读一次 $B$）。
   - 读取 $B$：$N \times N^2 = N^3$ 字；读取 $A$：$N^2$ 字；写回 $C$：$N^2$ 字。
   - 总访存：$Q_{\text{naive}}^{(A)} = N^3 + 2N^2 \approx N^3\text{ words} = 4N^3\text{ Bytes}$。
   - **算术强度**：$\text{AI}_{\text{naive}}^{(A)} \approx \frac{2N^3}{4N^3} = \mathbf{0.5\text{ FLOP/Byte}}$（实际若计及行主序跨步读 $B$ 带来的 $16\times$ 缓存行放大，有效 AI 甚至跌至 $\mathbf{0.031\text{ FLOP/Byte}}$！）。
2. **情形 B（$N > M$，单行都装不下缓存）**：$A$ 的同一行也无法跨 $j$ 留存，每次内层循环重读 $A[i,:]$ 与 $B[:,j]$：
   - 总访存：$Q_{\text{naive}}^{(B)} = 2N^3 + N^2 \approx 2N^3\text{ words} = 8N^3\text{ Bytes}$。
   - **算术强度**：$\text{AI}_{\text{naive}}^{(B)} \approx \frac{2N^3}{8N^3} = \mathbf{0.25\text{ FLOP/Byte}}$。

无论哪种情形，朴素 GEMM 的算术强度都是与缓存容量 $M$ 无关的 $O(1)$ 常数，被死死钉在 Roofline 的内存带宽斜坡底部！

### 3.2 分块 GEMM（Tiled GEMM）与 $O(\sqrt{M})$ 复用增益推导

将 $A, B, C$ 均划分为尺寸为 $b \times b$ 的子块（共 $(N/b) \times (N/b)$ 块）：

```text
   A (N x N)               B (N x N)               C (N x N)
+---+-------+           +-------+---+           +-------+---+
|   |       |           |       |   |           |       |   |
+---+-------+           |       | b |           |       |   |
| b | b x b |  *        +-------+---+    =      +-------+---+
+---+-------+           |       |bxb|           |       |bxb| <- 驻留片上累加
|   |       |           +-------+---+           +-------+---+
+---+-------+           |       |   |           |       |   |
                        +-------+---+           +-------+---+
```

```cpp
for (int ii = 0; ii < N; ii += b)
  for (int jj = 0; jj < N; jj += b) {
    // 将 C[ii:ii+b, jj:jj+b] 加载/初始化至片上缓存 (b^2 words)
    for (int kk = 0; kk < N; kk += b) {
      // 将 A[ii:ii+b, kk:kk+b] 与 B[kk:kk+b, jj:jj+b] 载入缓存 (各 b^2 words)
      // 在缓存内完成完整 b x b x b 子块乘加（零主存通信！）
      for (int i = ii; i < ii + b; i++)
        for (int k = kk; k < kk + b; k++)
          for (int j = jj; j < jj + b; j++)
            C[i * N + j] += A[i * N + k] * B[k * N + j];
    }
    // 将 C 子块一次性写回主存 (b^2 words)
  }
```

**容量约束与精确访存推导**：
- 为使 $A$ 子块、$B$ 子块与 $C$ 累加子块**同时驻留**在容量为 $M$ 字的缓存中，必须满足：
  $$3b^2 \le M \implies b_{\max} = \left\lfloor \sqrt{\frac{M}{3}} \right\rfloor$$
- 对每个 $C$ 子块（共 $(N/b)^2$ 个），需要沿 $k$ 维度加载 $N/b$ 对 $A, B$ 子块（每对 $2b^2$ 字），最后写回 1 次 $C$ 子块（$b^2$ 字，若含初始化读则 $2b^2$ 字）：
  $$Q_{\text{tiled}} = \left(\frac{N}{b}\right)^2 \cdot \left(\frac{N}{b} \cdot 2b^2 + 2b^2\right) = \frac{2N^3}{b} + 2N^2 \text{ words}$$
- 当 $N \gg b$ 且取 $b = \sqrt{M/3}$ 时，慢速主存通信量为：
  $$Q_{\text{tiled}} \approx \frac{2N^3}{b} = 2\sqrt{3}\cdot\frac{N^3}{\sqrt{M}} \text{ words}$$
- **分块后的算术强度**：
  $$\text{AI}_{\text{tiled}} = \frac{2N^3}{s \cdot Q_{\text{tiled}}} \approx \frac{2N^3}{s \cdot (2N^3 / b)} = \frac{b}{s} = \frac{\sqrt{M/3}}{s} \text{ FLOP/Byte}$$

**定量直觉**：对于 256 KB L2 缓存（$M = 65536$ 个 FP32 字），$b \approx \sqrt{65536/3} \approx 147$（工程取 128 对齐缓存行），则 $\text{AI}_{\text{tiled}} = 128 / 4 = \mathbf{32\text{ FLOP/Byte}}$——直接把算术强度拉升 **$64\times$**，轻松跨过现代 CPU 的 Roofline 脊点进入计算受限区！

### 3.3 Hong-Kung I/O 下界定理（$\Omega(N^3/\sqrt{M})$ 不可突破性证明概要）

我们能否设计更巧妙的循环重排，让矩阵乘法的数据复用突破 $O(\sqrt{M})$？**答案是数学上不可能**——这正是 **Hong & Kung (1981)** 与 **Irony-Toledo-Tiskin (2004)** 基于 **Loomis-Whitney 几何不等式**证明的通信下界定理：

1. 将整个执行时间切分为若干个“阶段（Phase）”，每个阶段恰好包含 $M$ 次慢速内存与快速内存之间的字传输（Load/Store）。
2. 在任意单个阶段开始时，快速内存中最多已有 $M$ 个字；阶段内最多又载入 $M$ 个字，因此整个阶段内快速内存**总共可触及的矩阵元素上限**满足：
   - 最多涉及 $2M$ 个 $A$ 元素（集合 $P_{ik}$）、$2M$ 个 $B$ 元素（集合 $P_{kj}$）、$2M$ 个 $C$ 元素（集合 $P_{ij}$）。
3. 每次乘加操作对应三维指标空间 $(i, j, k)$ 中的一个格点；只有当它在三个坐标平面上的投影同时落在 $P_{ij}, P_{ik}, P_{kj}$ 中时才能被计算。由 **Loomis-Whitney 几何投影不等式**：
   $$|V_{\text{phase}}| \le \sqrt{|P_{ij}| \cdot |P_{ik}| \cdot |P_{kj}|} \le \sqrt{(2M)(2M)(2M)} = 2\sqrt{2}\, M^{3/2}$$
   即**每消耗 $M$ 次慢存 I/O，任何合法调度最多只能完成 $2\sqrt{2}\, M^{3/2}$ 次乘加运算**！
4. 由于总共有 $N^3$ 次乘加，所需阶段数至少为 $\frac{N^3}{2\sqrt{2}\, M^{3/2}}$，因此总通信下界为：
   $$Q_{\text{lower}} \ge M \cdot \frac{N^3}{2\sqrt{2}\, M^{3/2}} = \frac{1}{2\sqrt{2}}\,\frac{N^3}{\sqrt{M}} = \Omega\!\left(\frac{N^3}{\sqrt{M}}\right)$$

这证明：**分块 GEMM 已经达到信息论意义下的渐近最优通信复杂度**，片上缓存容量 $M$ 与数据复用倍数之间存在刚性的平方根标度律 $O(\sqrt{M})$。

---

## 4. 核心数学推导 II：2D 模板（Stencil）的空间分块与时间分块

回顾课程核心案例——2D 五点模板网格求解器（$A^{t+1}[i,j] = 0.2(A^t[i-1,j]+A^t[i,j]+A^t[i+1,j]+A^t[i,j-1]+A^t[i,j+1])$）。

### 4.1 固有通信：1D 交错 vs. 1D 分块 vs. 2D 分块

对于 $P$ 个处理器分配 $N \times N$ 网格，每个处理器计算 $N^2 / P$ 个单元：
- **1D 交错（Interleaved）**：每行上下邻居均属异核，通信量 $2 N^2 / P$，算术强度常数 $1/2$；
- **1D 分块（Row-Block）**：每核持有 $(N/P) \times N$ 连续行，只需交换上下 2 条长为 $N$ 的幽灵行，通信量 $2N$，算术强度 $\propto N / P$；
- **2D 分块（2D Tile）**：每核持有 $(N/\sqrt{P}) \times (N/\sqrt{P})$ 方形子块，只需交换周长为 $4N/\sqrt{P}$ 的四条边，算术强度 $\propto N / \sqrt{P}$。周长-面积比（Surface-to-Volume Ratio）最小化决定了 2D 分块在强扩展下具有渐近最优通信伸缩性。

### 4.2 空间分块（Spatial Blocking）消除行主序容量失效

先对比 Slide 39 与 Slide 42 的精确缓存行账本（假设行主序、每缓存行 $L_e = 4$ 个元素、总缓存容量 $C = 6$ 行 $= 24$ 个元素）：

![Slide 39：行主序遍历二维网格导致复用距离过长——每计算 4 个输出元素被迫重新加载 3 个缓存行（12 元素），存在 3 倍人为容量失效放大](/assets/images/perfopt2_s39.png)

- **行主序遍历（Slide 39）**：计算第 $i$ 行时，模板同时读取第 $i-1, i, i+1$ 三行。由于单行宽度 $N$ 远超缓存容量（$3(N+2) > C$），待扫完第 $i$ 行折返第 $i+1$ 行起点时，先前读取的第 $i$ 行与第 $i+1$ 行左侧数据早已被逐出缓存！因此每前进 1 个缓存行宽度（4 个输出点），都必须从主存重读上、中、下全部 **3 个缓存行**（平均 **0.75 缓存行 / 输出点**）。

![Slide 42：空间分块（竖条遍历）将工作集宽度压缩至缓存容量内——完成首块第一行更新时前两行仍驻留缓存，使访存降至每 6 个输出元素仅加载 2 个缓存行](/assets/images/perfopt2_s42.png)

- **空间竖条分块（Slide 42）**：将网格按列切分为宽度为 $B_x$ 的竖条带，使相邻三行的条带工作集同时装入缓存：
  $$3 \cdot \left\lceil \frac{B_x + 2}{L_e} \right\rceil \le C_{\text{lines}}$$
  在幻灯片参数（$L_e = 4, C_{\text{lines}} = 6$）下，每行条带最多占 $6/3 = 2$ 个缓存行（含左右各 1 个幽灵点共 8 元素，产出 $B_x = 6$ 个有效输出点）。自上而下推进每一行时，只需新加载最底部第 $i+1$ 行的 **2 个缓存行**，上方第 $i-1, i$ 行全部在缓存命中！结果降至**每 6 个输出加载 2 个缓存行**（平均 **0.333 缓存行 / 输出点**），访存直接削减 **$2.25\times$**。

### 4.3 进阶推导：时间分块（Temporal Blocking）突破单步 AI 天花板

即便做到完美空间分块，**单时间步（Single-Timestep）**2D 5 点模板的算术强度仍然存在极低硬顶：每个点只做 5 次浮点运算（4 加 1 乘），却必须从主存读入 1 个旧值并写出 1 个新值（共 $2 \times 4 = 8\text{ B}$，若含 Write-Allocate 读分配甚至高达 $12\text{ B}$）：

$$\text{AI}_{\text{spatial-only}} = \frac{5\text{ FLOPs}}{8\text{ Bytes}} = \mathbf{0.625\text{ FLOP/Byte}}$$

这依然远低于现代 CPU 的 Roofline 脊点！突破瓶颈的唯一方法是在时间维度做分块——**时间分块（Temporal Blocking / Time-Skewing / Trapezoidal Tiling）**：将连续 $T$ 个时间步的更新融合在一次片上缓存驻留周期内完成。

```text
时间步 t (2D 截面示意：随时间步推进，有效计算区域每步向内收缩 1 格形成梯形/锥体)

  t = T   :        [==== B ====]           <- 最终写回主存 (B x B)
  t = T-1 :       [=====B+2=====]
    ...   :      /               \         <- 斜率 = 1 (依赖半径 r = 1)
  t = 1   :    [======B+2T-2======]
  t = 0   :   [========B+2T========]       <- 从主存一次性载入缓存 ((B+2T) x (B+2T))
```

**精确算术强度与最优时间深度 $T^*$ 推导**：
- **数据搬运**：为在时间步 $t = T$ 产出无依赖缺失的 $B \times B$ 输出块，需要在 $t = 0$ 从主存载入包含宽度为 $T$ 幽灵环的 $(B + 2T)^2$ 输入区域（双缓冲驻留缓存需 $2(B+2T)^2 \le M_{\text{words}}$），并在 $t = T$ 写回 $B^2$ 结果（若计入输出块自身，$Q \approx ((B+2T)^2 + B^2)\cdot s$ 字节）。
- **有效计算量**：若采用重叠梯形瓦片（Halo-Overlapped Tiling，相邻块冗余计算斜坡区以消除块间同步），每个块在 $T$ 步内至少贡献 $T \cdot B^2$ 次有效输出更新（共 $5 T B^2$ FLOPs），其有效每输出点主存搬运字数为：
  $$q(B, T) = \frac{(B + 2T)^2 + B^2}{T B^2} = \frac{2}{T} + \frac{4}{B} + \frac{4T}{B^2}$$
- **最优权衡**：固定有效块边长 $B$，对 $T$ 求导 $\frac{\partial q}{\partial T} = -\frac{2}{T^2} + \frac{4}{B^2} = 0$，得最优时间步深度：
  $$T^* = \frac{B}{\sqrt{2}}$$
  此时每有效更新的慢存访存降至 $q_{\min} = \frac{4(1 + \sqrt{2})}{B} \approx \frac{9.66}{B}\text{ words}$！
- 结合缓存容量约束 $2(B + 2T^*)^2 \le M \implies B = \Theta(\sqrt{M})$，最终算术强度随缓存容量平方根增长：
  $$\text{AI}_{\text{temporal}} = \Theta(\sqrt{M}) \cdot \text{AI}_{\text{spatial-only}}$$

---

## 5. 4C 缓存失效模型、伪共享与 AoS vs. SoA 硬件剖析

将 Slide 40 的人为通信成因与多核一致性行为系统化，即可得到并行性能工程师必须熟记的 **4C 缓存失效诊断矩阵**：

| 失效类型 | 固有 / 人为 | 硬件触发机理 | 典型 PMU 特征 | 核心消除技术 |
| :--- | :---: | :--- | :--- | :--- |
| **Cold / Compulsory（冷失效）** | 固有 | 数据首次访问，必然不在缓存中 | 初次流式扫描出现固定缺失率 | 软件/硬件预取（Prefetch）、增大块复用摊薄冷启动 |
| **Capacity（容量失效）** | 人为 | 工作集大小 $> C_{\text{cache}}$，复用前被 LRU 逐出 | L1/L2/L3 Miss 随问题规模阶跃上升 | **分块（Blocking）**、**循环融合（Loop Fusion）**、缩小数据类型 |
| **Conflict（冲突失效）** | 人为 | 有限组相联（如 8-way）下多个活跃地址哈希至同一 Cache Set | 即使总工作集 $< C_{\text{cache}}$ 仍出现高 L1 Miss（常见于 2 的幂次步长） | 数组行宽 Padding（如 `N+1` 或 `+16`）、改变访问步长 |
| **Communication / Coherence（一致性失效）** | 真共享=固有 / 伪共享=人为 | 写失效协议下其他核写入同一缓存行触发本地副本失效（`I`） | 大量 `HITM`（Hit Modified）与跨核 Snoop/RFO 事务 | 减少真共享通信（2D 分块、局部聚合）；消除**伪共享**（`alignas(64)`） |

> **补充硬件陷阱——写分配（Write-Allocate）导致的 $2\times$ 带宽开销（Slide 40）**：现代 x86 CPU 在流式写入大数组 `C[i] = ...` 时，即使程序会完整覆盖整条 64B 缓存行，默认 Write-Allocate 策略仍会先发一条 RFO（Read-For-Ownership）将旧的 64B 从 DRAM 读进缓存，覆盖后再写回，使写入流量的真实 DRAM 占用翻倍（128B/行）。在明确无需读取旧值的大数组输出场景，可使用**非临时流式存储指令（Non-Temporal Store，如 AVX2 `_mm256_stream_ps`）**绕过缓存直接写入合并缓冲（Write-Combining Buffer），直接砍掉 50% 无效读流量！

### 5.1 64 字节缓存行上的伪共享（False Sharing）乒乓机制与消除

当 Core 0 频繁累加 `counts[0]`、Core 1 频繁累加 `counts[1]` 时，尽管两个变量在程序语义上完全独立，但在物理内存中它们紧邻存放于**同一条 64 字节缓存行**内：

```text
[危险布局：False Sharing — 8 个线程的计数器挤在同一条 64B Cache Line 内]
字节偏移:  0   4   8  12  16  20  24  28  ...                      63
          +---+---+---+---+---+---+---+---+--------------------------+
CacheLine |c0 |c1 |c2 |c3 |c4 |c5 |c6 |c7 |       (unused 32B)       |
          +---+---+---+---+---+---+---+---+--------------------------+
            ^   ^
         Core0 Core1  --> 交替写入触发 MESI M -> I 跨核乒乓风暴！

[安全布局：alignas(64) 填充 — 每个线程独占独立 64B Cache Line]
Line 0:   +---+------------------------------------------------------+
          |c0 |                 60B Padding                          | -> 永驻 Core 0 L1 (M)
          +---+------------------------------------------------------+
Line 1:   +---+------------------------------------------------------+
          |c1 |                 60B Padding                          | -> 永驻 Core 1 L1 (M)
          +---+------------------------------------------------------+
```

**MESI 乒乓硬件代价量化**：
1. Core 0 写入 `c0`：发出 `BusRdX`（RFO），获取该 64B 缓存行的独占修改权（状态 `M`），使 Core 1 副本失效（状态 `I`）；
2. 紧接着 Core 1 写入 `c1`：命中 `I`（一致性失效！），被迫发出 `BusRdX`，迫使 Core 0 将整条 64B 脏行刷出（Flush / `HITM`）并转交给 Core 1，Core 0 副本再次变为 `I`；
3. 本应只需 **4 个时钟周期** 的本地 L1 命中写入，被硬生生拖慢为 **40–100 个周期** 的跨核一致性往返事务，性能暴跌 **$10\times\text{–}25\times$**，而且核心数越多减速越惨烈！

下方交互状态机可逐步观察 64B 缓存行在 Core 0 与 Core 1 读写交替时的 MESI 状态变迁与 False Sharing 总线风暴：

<div data-widget="cs149-mesi-sim"></div>

**工程级双保险修复（C++17）**：

```cpp
// 方法 1：按缓存行对齐填充（适用于必须在多线程间持续暴露结构的场景）
struct alignas(64) PaddedCounter {
    uint64_t value = 0;
};
PaddedCounter counts[NUM_THREADS];

// 方法 2（最优）：循环内使用栈/寄存器私有累加器，完全零缓存一致性流量！
void worker(int tid, const int* data, size_t start, size_t end, uint64_t* global_counts) {
    uint64_t local_sum = 0;  // 驻留于 CPU 寄存器，零内存写入、零 False Sharing
    for (size_t i = start; i < end; ++i) {
        if (data[i] > 0) local_sum++;
    }
    global_counts[tid] = local_sum;  // 仅在线程退出前写回 1 次
}
```

### 5.2 AoS vs. SoA 内存布局与 SIMD Vector Gather 消除

考虑物理仿真粒子数组，每个粒子包含 8 个 `float`（共 32 字节），而当前内核只需执行位置积分 `x[i] += vx[i] * dt`：

```text
[AoS: Array of Structures — struct Particle { x, y, z, vx, vy, vz, m, q }; (32B/粒子)]
Cache Line 0 (64B): | x0 | y0 | z0 |vx0 |vy0 |vz0 | m0 | q0 | x1 | y1 | z1 |vx1 |vy1 |vz1 | m1 | q1 |
                      ^              ^                        ^              ^
                   仅 4 个 float 有用（有效带宽利用率 = 16B / 64B = 25%！）
                   装满一条 8-wide AVX2 YMM 寄存器 {x0..x7} 需要跨 4 条 Cache Line + 昂贵 vgatherdps！

[SoA: Structure of Arrays — float x[N], vx[N], ...;]
x[]  Cache Line (64B): | x0 | x1 | x2 | x3 | x4 | x5 | x6 | x7 | x8 | x9 |...
                       |<------- 单条 vmovaps 载入 YMM0 ------->| (100% 有效利用率!)
vx[] Cache Line (64B): |vx0 |vx1 |vx2 |vx3 |vx4 |vx5 |vx6 |vx7 |vx8 |vx9 |...
                       |<------- 单条 vmovaps 载入 YMM1 ------->| (100% 有效利用率!)
```

| 性能指标（每处理 8 个粒子，AVX2 256-bit） | AoS 布局 | SoA 布局 | SoA 优势倍数 |
| :--- | :---: | :---: | :---: |
| 从主存读入缓存行数量 | 4 条（256 B） | 2 条（128 B，含后续 8 粒子共摊薄为 64 B） | **实际有效读流量减少 $4\times$** |
| 缓存行有效载荷利用率 | 25%（75% 为无用字段） | **100%** | **$4\times$** |
| SIMD 加载指令 | 跨步 `vgatherdps`（高延迟、占用多端口）或标量拼装 | 单周期连续向量加载 `vmovaps` + `vfmadd213ps` | 发射吞吐提升 **$3\times\text{–}6\times$** |

> **工程折中：AoSoA（Array of Structures of Arrays）**：若同一程序的不同阶段有时需要同时访问单个粒子的全部字段（利于 AoS 空间局部性），有时只需向量化扫描部分字段（利于 SoA），工程上常采用 **AoSoA 分块布局**——以硬件 SIMD 宽度 $W$（如 AVX2 取 $W=8$，AVX-512 取 $W=16$）为粒组打包：`struct ParticleBlock8 { float x[8], y[8], z[8], vx[8], ...; };`，兼得零 `vgather` 连续 SIMD 加载与单粒子多字段相邻局部性！

---

## 6. 竞争排队模型、消息传递重叠与高水位线诊断法

### 6.1 热点竞争的排队延迟放大与去中心化结构

在共享吞吐受限资源（如中心锁、单内存通道、单线程汇总节点）上，请求集中到达会触发典型的 **M/D/1 串行排队延迟放大**：

![Slide 47：单服务台吞吐受限资源上的突发请求竞争时间线——无错峰到达导致后序请求承受线性累积的排队阻塞，尾延迟成倍放大并出现饥饿](/assets/images/perfopt2_s47.png)

将 Slide 47–50 的核心工程机制提炼为三条并行架构去竞争原则：
1. **将扁平竞争改写为树形归约（Flat $\to$ Tree Reduction）**：全局求和操作若 $P$ 个线程原子累加同一变量，串行化耗时为 $O(P \cdot t_{\text{atomic}})$；改为二叉树逐层归约，串行深度降至 $O(\log_2 P)$，且底层大量归约完全并行。
2. **用分布式私有队列 + 工作窃取（Work Stealing）替代中心任务队列**：高负载稳态下，每个工作线程仅无锁/低争用操作本地双端队列（Deque）的底部（LIFO 兼具缓存热局部性）；仅当本地队列耗尽时才从随机受害者队列顶部窃取，把同步成本严格限定在原本就会空闲的线程上。
3. **消息传递中的死锁消除与通信-计算重叠**：
   - 同步阻塞 `send/recv` 必须通过**奇偶配对（Red-Black / Odd-Even Ordering）**打破环形等待；
   - 更高性能的方案是使用非阻塞原语（`MPI_Isend` / `MPI_Irecv`）：在每轮迭代开始先发起边界幽灵行的异步收发，随后**立即计算不依赖幽灵行的内部网格区域（Interior Cells）**，待 `MPI_Waitall` 返回后再更新外圈边界行（Boundary Cells），实现网络 DMA 传输与 CPU 浮点计算的完全流水重叠！

### 6.2 高水位线实验与硬件计数器（PMU）精准定界

切忌凭直觉盲目改代码，也切忌看操作系统任务管理器的“CPU 100% 占用率”（核心停顿等内存时 OS 仍计为忙碌）。标准 CS149 性能剖析流水线分为两步：

**第一步：四项高水位线受控实验（Slide 57）快速定性**
1. **加纯计算**：循环内插入无访存算术指令 $\to$ 若耗时线性上升，说明处于 **Compute-Bound**；
2. **去纯计算**：删除核心算术、保留完整数组读写 $\to$ 若耗时几乎不变，说明处于 **Memory-Bound**；
3. **下标归零（`A[i] -> A[0]`）**：强迫全部访存命中 L1 $\to$ 所得加速比即**局部性优化的天花板**；
4. **移除锁与原子操作**：评估同步热点移除后的**同步优化天花板**。

**第二步：用硬件性能计数器（Intel PCM / `perf stat`）量化真实 Roofline 坐标**

利用 Slide 58 中的 Intel PCM 接口读出实测 `IPC`、`L3CacheHitRatio` 以及内存控制器真实读写字节数 `BytesMC = getBytesReadFromMC + getBytesWrittenToMC`，即可直接计算程序在 DRAM 层的**实测算术强度（Empirical AI）**：

$$\text{AI}_{\text{empirical}} = \frac{\text{Total Useful FLOPs}}{\text{BytesMC}}$$

将其与算法的**理论最小固有通信 AI** 对比：两者的比值直接暴露了你的程序中隐藏了多少倍的**人为通信（Artifactual Communication）**！

<div class="callout" markdown="1">
**强扩展（Strong Scaling）与弱扩展（Weak Scaling）的评估纪律**：
1. 加速比基准必须使用**最优串行算法**，而非“并行算法跑在 1 核上”；
2. 固定小问题规模测大核数会因 $\text{AI} \propto N/\sqrt{P}$ 坍塌而出现负加速；固定大问题规模测多核可能因每核工作集突然装入 L2/L3 缓存而出现虚假的“超线性加速”；
3. 工程基准测试应同时报告 **Strong Scaling**（固定总问题规模 $N$）与 **Weak Scaling**（固定单核问题规模 $N^2/P$），并注明对应缓存驻留临界点。
</div>

---

## 7. 深度推导与工程自测思考题

{% details 思考题 1：分块 GEMM 的最优块大小计算与 Roofline 脊点跨越 %}
**题目**：某多核处理器单核具备 AVX2 FMA 单元，在 3.0 GHz 主频下每周期可执行 2 条 8-wide FP32 FMA 指令（每条 FMA 含 1 乘 1 加共 16 FLOPs）。单核可用的主存有效带宽为 $\text{BW} = 24\text{ GB/s}$，私有 L2 缓存容量为 $256\text{ KB}$。现在该核上计算 $N \times N$（$N = 4096$）的 FP32 矩阵乘法 $C = A \times B$：
1. 求该核心的理论峰值算力 $P_{\text{peak}}$ 与 Roofline 脊点 $I^*$；
2. 求朴素 `i-j-k` 矩阵乘法（假设按行主序且 $A$ 的一行可留在 L2 中，但 $B$ 跨步访问导致每次加载整条 64B 缓存行且无法复用）的算术强度与 Roofline 预测性能；
3. 若采用 $b \times b$ L2 缓存分块（保留 $3b^2$ 个 FP32 元素驻留于 L2 容量 75% 以规避冲突失效），求最大 2 的幂次分块尺寸 $b$、分块后的算术强度 $\text{AI}_{\text{tiled}}$，并判断其是否已跨越脊点进入计算受限区。

**参考解析**：
1. **峰值算力与脊点**：
   - 每周期浮点运算数：$2 \times 8 \times 2 = 32\text{ FLOP/cycle}$；
   - $P_{\text{peak}} = 3.0 \times 10^9 \times 32 = \mathbf{96\text{ GFLOP/s}}$；
   - Roofline 脊点：$I^* = \frac{P_{\text{peak}}}{\text{BW}} = \frac{96\text{ GFLOP/s}}{24\text{ GB/s}} = \mathbf{4.0\text{ FLOP/Byte}}$。
2. **朴素 GEMM（含跨步缓存行放大）**：
   - 总计算量：$2N^3$ FLOPs；
   - $B[k,j]$ 沿列跨步访问，步长 $N \times 4 = 16\text{ KB}$，每次访问仅用 4B 却必须搬运整条 64B 缓存行，且在回到下一列 `j+1` 前（需访问 $N = 4096$ 条缓存行 $= 256\text{ KB}$，恰好挤爆 L2）已被驱逐！因此每次 $B$ 访问引发 64B 流量，总流量 $Q \approx 64 N^3\text{ Bytes}$；
   - $\text{AI}_{\text{naive}} = \frac{2N^3}{64 N^3} = \mathbf{0.03125\text{ FLOP/Byte}}$；
   - 预测性能：$P_{\text{naive}} = 24 \times 0.03125 = \mathbf{0.75\text{ GFLOP/s}}$（不足峰值算力的 **0.8%**！）。
   - *注：即便通过 `i-k-j` 循环重排消除 $B$ 的跨步缓存行浪费，未分块时仍需每行 $A$ 流式读完整矩阵 $B$（$4N^3$ 字节），$\text{AI} = 0.5\text{ FLOP/Byte}$，性能也仅 $12\text{ GFLOP/s}$（12.5% 峰值）。*
3. **L2 分块尺寸与脊点跨越**：
   - 可用 L2 容量：$0.75 \times 256\text{ KB} = 192\text{ KB} = 49152\text{ FP32 元素}$；
   - 约束条件：$3b^2 \le 49152 \implies b \le \sqrt{16384} = \mathbf{128}$（恰好是 2 的幂次！）；
   - 分块后总主存字节数：$Q_{\text{tiled}} \approx \frac{2N^3}{b} \times 4 = \frac{8N^3}{128} = \frac{N^3}{16}\text{ Bytes}$；
   - $\text{AI}_{\text{tiled}} = \frac{2N^3}{N^3 / 16} = \mathbf{32\text{ FLOP/Byte}} \gg I^* = 4.0\text{ FLOP/Byte}$！
   - **结论**：经过 L2 分块，算术强度提升超过 **$1000\times$**（相比朴素跨步）或 **$64\times$**（相比 `i-k-j`），已彻底跨越脊点进入 **Compute-Bound** 区域（下一步只需继续对 L1 和 YMM 寄存器做二级微内核分块即可逼近 96 GFLOP/s）。
{% enddetails %}

{% details 思考题 2：2D 模板求解器的 1D vs. 2D 分配缩放与时间分块收益 %}
**题目**：在一个 $P = 64$ 核、互连延迟忽略、单核内存带宽受限的并行系统上运行 $N \times N$ 的 FP32 2D 5 点模板迭代求解器（每次迭代每网格点执行 5 FLOPs）：
1. 分别计算 $N = 1024$ 时，**1D 分块分配**与 **2D 分块分配**下每个核心每轮迭代的跨核幽灵单元通信字节数与跨核通信算术强度（FLOP / 跨核通信字节）；
2. 若在单核内部对 $B \times B$ 区域做时间分块（融合 $T = 8$ 个时间步，块边长 $B = 64$，忽略缓存行边界取整），相比仅做空间分块（$\text{AI} = 0.625\text{ FLOP/Byte}$），DRAM 层的算术强度提升了多少倍？双缓冲所需片上缓存容量是否能装入 256 KB L2？

**参考解析**：
1. **1D vs. 2D 跨核固有通信对比**（$N = 1024, P = 64, \sqrt{P} = 8$）：
   - 每核计算网格点数：$N^2 / P = 1024^2 / 64 = 16384$ 点，每核总计算量 $= 16384 \times 5 = 81920\text{ FLOPs}$；
   - **1D 分块**：每核持有 $16 \times 1024$ 细长条，需向左右（上下）邻居发送并接收各 2 条长为 1024 的幽灵行（单向发送 $2N = 2048$ 个 `float` $= 8192\text{ B}$；若计读写双向流量则 $16384\text{ B}$）。按单向传输元素数算，跨核算术强度为 $\frac{81920}{8192} = \mathbf{10\text{ FLOP/Byte}}$；
   - **2D 分块**：每核持有 $128 \times 128$ 方形块，四条边总长 $4 N / \sqrt{P} = 4 \times 128 = 512$ 个 `float` $= 2048\text{ B}$。跨核算术强度跃升至 $\frac{81920}{2048} = \mathbf{40\text{ FLOP/Byte}}$（通信量整整减少 **$4\times$**，普遍规律为 $\frac{2N}{4N/\sqrt{P}} = \frac{\sqrt{P}}{2}$ 倍！）。
2. **时间分块（$B = 64, T = 8$）的 DRAM 算术强度与缓存校验**：
   - 输入区域边长：$B + 2T = 64 + 16 = 80$，需从 DRAM 加载 $80^2 = 6400$ 个 `float`（$25600\text{ B}$）；
   - 输出区域写回 DRAM：$B^2 = 64^2 = 4096$ 个 `float`（$16384\text{ B}$）；
   - 总 DRAM 流量：$Q = 25600 + 16384 = 41984\text{ B}$；
   - 有效输出计算量：$W = T \cdot B^2 \cdot 5 = 8 \times 4096 \times 5 = 163840\text{ FLOPs}$；
   - 时间分块后 DRAM 算术强度：
     $$\text{AI}_{\text{temporal}} = \frac{163840}{41984} \approx \mathbf{3.90\text{ FLOP/Byte}}$$
   - 相比单步空间分块的 $0.625\text{ FLOP/Byte}$，算术强度直接提升 **$6.24\times$**！
   - **L2 缓存容量校验**：双缓冲（当前步与下一步数组）需占用 $2 \times 80^2 \times 4\text{ B} = \mathbf{51.2\text{ KB}} \ll 256\text{ KB}$，轻松完整驻留在私有 L2 缓存中！
{% enddetails %}

{% details 思考题 3：结合 Intel PCM 计数器诊断 False Sharing、Write-Allocate 与 AoS 复合瓶颈 %}
**题目**：某工程师用 8 线程并行统计 $N = 10^8$ 个粒子（`struct Particle { float x, y, z, vx, vy, vz, mass, charge; };`，32B/粒子）中满足 `x > 0` 的数量，同时将满足条件的粒子新坐标写入输出数组 `out_x[i] = p[i].x + p[i].vx * dt`。实测 8 线程居然比单线程还慢 $2.5\times$！通过 Intel PCM 观测到：
- `L1d` 与 `L3` 出现极高比例的 `HITM`（Hit Modified）一致性失效；
- 内存控制器读取字节数 `BytesReadFromMC` 高达 **3.6 GB**（而写入 `BytesWrittenToMC` 为 0.4 GB），实测带宽已打满。

请逐一指出造成该性能灾难的**三个底层硬件根因**，精确核算出 3.6 GB 读流量的来源，并给出完整修复方案。

**参考解析**：
1. **根因 1：False Sharing（导致 8 线程比 1 核更慢的核心元凶）**
   - 代码在循环内部直接累加共享数组 `counts[tid]++`。由于 8 个线程的计数器（共 32B 或 64B）位于同一条 64B 缓存行，8 个核高频写入触发剧烈 MESI `BusRdX` / `HITM` 乒乓失效风暴，核数越多一致性总线阻塞越严重。
   - **修复**：改为线程私有栈变量 `uint64_t local_cnt = 0;`，循环结束后一次性写入 `alignas(64)` 对齐数组。
2. **根因 2：AoS 内存布局浪费 75% 读取带宽（贡献 3.2 GB 读流量）**
   - $10^8$ 个 `Particle` 总大小 $= 10^8 \times 32\text{ B} = \mathbf{3.2\text{ GB}}$。由于采用 AoS 布局，尽管内核只用 `x` 和 `vx` 两个字段（8B，占 25%），缓存行仍被迫把全部 3.2 GB（含无用的 `y, z, vy, vz, mass, charge`）搬入片上，且阻碍连续 AVX2 加载。
   - **修复**：重构为 **SoA 布局**（独立连续数组 `float *x, *vx`），有效读流量直接从 3.2 GB 降至 $10^8 \times 8\text{ B} = \mathbf{0.8\text{ GB}}$（缩减 $4\times$），且支持全速 `vmovaps` 向量化！
3. **根因 3：Write-Allocate 写分配引发额外 0.4 GB 无用读取**
   - 输出数组 `out_x` 总大小为 $10^8 \times 4\text{ B} = \mathbf{0.4\text{ GB}}$。普通存储指令在写入全新缓存行前会触发 Write-Allocate 先将 `out_x` 的旧内容从 DRAM 读入缓存，恰好解释了多出来的 $3.2 + 0.4 = \mathbf{3.6\text{ GB}}$ 读流量！
   - **修复**：由于 `out_x` 会被完整覆写且短期不再读取，改用 AVX2 非临时流式存储 `_mm256_stream_ps(&out_x[i], v_res)` 绕过缓存直写内存，彻底消除这 0.4 GB 无用读流量。
4. **综合收益核算**：
   - 总 DRAM 读写流量从 $3.6 + 0.4 = \mathbf{4.0\text{ GB}}$ 降至 $0.8 + 0.4 = \mathbf{1.2\text{ GB}}$（通信量缩减 **$3.33\times$**）；叠加消除 False Sharing 乒乓与释放 8-wide AVX2 连续向量化，8 核端到端性能通常可提升 **$15\times\text{–}30\times$**！
{% enddetails %}
