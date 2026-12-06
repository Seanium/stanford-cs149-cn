在 CS149 的课程架构中，第 4 讲是从“理解并行硬件与编程模型（L01–L03）”迈向“系统性并行性能优化（L05–L06）”的关键枢纽。面对一个串行算法，工程师最容易陷入的误区是盲目套用线程池或加锁，结果因**隐藏的数据依赖、跨核通信风暴或高频同步开销**导致加速比停滞甚至倒退。本精学指南从硬件执行机制出发，将第 4 讲的 ISPC 底层映射、四步并行化方法论、2D 网格求解器的依赖图关键路径分析、周长-面积通信计算比推导、Ghost Cell / Halo Exchange 编排模式以及共享内存 `diff[3]` 屏障消减证明逐一展开。

---

## 一、全局定位：为什么第 4 讲决定并行程序的上限？

在现代多核 CPU 与 GPU 平台上，写对一个并行程序（无数据竞争、无死锁）只是起点，真正决定吞吐量的是**算法暴露出的并行度（Parallelism）**与**底层硬件访存/同步开销的比值**。本讲贯穿两条核心主线：

1. **抽象与实现的张力（ISPC 收尾）**：同一份 SPMD 逻辑代码，不同的任务分配策略会在 x86 AVX2 硬件上编译出性能悬殊的访存指令（`vmovaps` 连续加载 vs `vgatherdps` 跨步聚集）。
2. **四步并行化思维框架与 2D PDE 求解器实战**：从依赖图（DAG）入手重构算法（波前依赖 → 红黑着色），再围绕**通信-计算比（Communication-to-Computation Ratio）**选择任务划分拓扑，最后消除锁争用与冗余屏障。

<div class="callout" markdown="1">
**核心工程洞察**：并行化不是“给串行循环套上多线程外壳”。很多时候，**不修改算法遍历顺序就无法获得足够并行度**（例如原始 Gauss-Seidel 扫描）；而合理的空间划分（如 2D Tile vs 1D Strip）与微小的内存冗余（如 `diff[3]`）能将通信量与同步次数直接压低一个数量级。
</div>

---

## 二、ISPC SPMD-on-SIMD 底层硬件拆解

### 2.1 抽象 vs 实现：Gang 如何映射到物理 SIMD 通道

在编程抽象层，调用 `ispc_sinx()` 等价于派生出一个由 `programCount` 个逻辑程序实例组成的 Gang；而在物理硬件层，ISPC 编译器并没有创建任何操作系统线程，而是将其直接编译为单核单线程上的 SIMD 向量指令（如 AVX2 的 8-wide FP32 指令）：

![Slide 7：ISPC 使用 SIMD 指令实现 SPMD Gang 抽象。左侧为 C++ 宿主机调用入口，右侧展示单个物理线程在进入 `ispc_sinx()` 时展开为 8 个 SIMD 逻辑通道（Lane 0–7）并发执行、返回后收敛回标量指令流的过程。](/assets/images/thoughtprocess_s07.png)

从寄存器视角看，ISPC 的 `uniform` 与默认 `varying` 类型直接对应 CPU 内部两套完全不同的寄存器文件与执行路径：
- **`uniform` 变量**：全 Gang 共享同一个值，编译为普通标量寄存器（如 x86-64 GPR `eax`/`rcx` 或标量 XMM），指令执行标量运算（如循环计数 `for (uniform int i = 0; ...)`）；
- **`varying` 变量**（默认类型，如 `float value`、`int idx`）：每个通道独立存储一份值，编译为 256-bit AVX2 向量寄存器（`ymm0`–`ymm15`），8 个 32-bit `float` 并排占据 8 条 Lane。

### 2.2 交错分配（Interleaved）vs 分块分配（Blocked）的硬件访存解剖

为什么第 4 讲花四页幻灯片对比 `ispc_sinx` 的交错分配与分块分配？因为 SIMD 单元是**锁步（Lockstep）**执行同一条访存指令的——同一周期内 8 个 Lane 发出的地址在物理内存中的排布方式，直接决定了内存控制器的事务次数：

```text
假设 N = 64, programCount = 8 (AVX2, 1个Cache Line = 64B = 16个float)

[方案 A: Interleaved 交错分配] idx = i + programIndex
  t=0 (i=0): Lane 0..7 同时访问 x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]
             地址跨度: 32 Bytes 连续区间 ──► 仅命中 1 条 Cache Line！
             编译指令: vmovaps ymm0, [rax]  (1条打包向量加载, 吞吐 2条/周期)

[方案 B: Blocked 分块分配] idx = programIndex * 8 + i
  t=0 (i=0): Lane 0..7 同时访问 x[0], x[8], x[16], x[24], x[32], x[40], x[48], x[56]
             地址跨度: 步长 32B，横跨 4 条不同 Cache Line！(若 N=1024, 步长512B, 横跨 8 条 Cache Line!)
             编译指令: vgatherdps ymm0, [rax + ymm1*4], ymm2  (复杂微码拆解, 多周期延迟)
```

这就是使用 `foreach (i = 0 ... N)` 的工程价值：**抽象将“有哪些独立迭代”与“迭代如何映射到硬件 Lane”解耦**。

![Slide 13：`foreach (i = 0 ... N)` 抽象对应的四种合法实现策略。抽象本身不绑定具体调度方式，但面对 SIMD 硬件，编译器选择实现 2（交错分配）以最大化连续向量访存吞吐。](/assets/images/thoughtprocess_s13.png)

> **关键细节辨析**：
> 1. 当任务分配对象是**多核 CPU 线程（跨核心）**时，我们往往偏好**分块分配（Blocked）**，以保持单核的 Cache 空间局部性并避免多核争抢同一 Cache Line 引发的 False Sharing；
> 2. 当任务分配对象是**同一核心内的 SIMD Lanes（ISPC Gang / GPU Warp）**时，我们必须偏好**交错分配（Interleaved / Coalesced）**，以保证同一时钟周期内所有 Lane 访存连续合并为单条向量加载指令！
> 3. **多核 + SIMD 联合最优布局**是两级混合：**核心间分块（Blocked across cores/tasks），核心内交错（Interleaved across SIMD lanes）**。

### 2.3 跨通道归约与 `shift` 树形硬件执行

为什么 `sum_incorrect_1`（返回 varying）和 `sum_incorrect_2`（`uniform += varying`）都在编译期报错？因为它们违背了“单标量 vs 8 通道向量”的类型维度一致性。正确的 `sum_array` 分为两阶段：
1. **无通信并行累加阶段**：每条 Lane 在自己的向量寄存器槽位中维护 `partial[lane]`，循环体每步执行一条 `vaddps`；
2. **跨通道水平归约阶段（`reduce_add`）**：硬件通过树形洗牌（Shuffle / Permute）指令在 $\log_2 W$ 步内折叠 8 个槽位：

```text
初始向量 ymm0:  [ v0 | v1 | v2 | v3 | v4 | v5 | v6 | v7 ]
Step 1 (shift 1): 偶数槽位累乘/加右邻  → [ v01 |  *  | v23 |  *  | v45 |  *  | v67 |  *  ]
Step 2 (shift 2): 步长2折叠            → [v0..3|  *  |  *  |  *  |v4..7|  *  |  *  |  *  ]
Step 3 (shift 4): 步长4折叠            → [v0..7|  *  |  *  |  *  |  *  |  *  |  *  |  *  ]
```
Slide 24 的 `vec8product` 正是手工写出了这棵 $\log_2(8)=3$ 步的树形归约，而 `reduce_add()` 则是标准库封装好的高效跨 Lane 归约原语。

---

## 三、并行化四步方法论与 Amdahl 瓶颈量化

### 3.1 四阶段职责边界矩阵

将串行问题转化为高性能并行执行必须经历 **Decomposition（分解）→ Assignment（分配）→ Orchestration（编排）→ Mapping（硬件映射）** 四个阶段。不同并行编程框架的本质差异，就在于把哪几个阶段交给了系统自动完成：

| 并行化阶段 | 核心工程目标 | C++ `std::thread` | ISPC Gang (`foreach`) | ISPC `launch` Tasks | CUDA | MPI（消息传递） |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Decomposition（分解）** | 消除/重构依赖，暴露足量独立任务 | 程序员 | 程序员 | 程序员 | 程序员 | 程序员 |
| **2. Assignment（分配）** | 负载均衡 + 最小化跨单元通信 | 程序员（手动切块/任务队列） | **编译器**（交错映射） | **运行时**（动态线程池） | 程序员（Grid/Block划分） | 程序员（显式数据分区） |
| **3. Orchestration（编排）** | 同步正确性 + 通信隐藏 + 局部性 | 程序员（锁/条件变量/原子） | **编译器**（掩码+归约原语） | 程序员 + 运行时 `sync` | 程序员（`__syncthreads` / Shared Mem） | 程序员（Halo Exchange + 集合通信） |
| **4. Mapping（硬件映射）** | 绑定物理核心/SM/SIMD 通道 | **OS 调度器**（可绑核亲和性） | **编译器**（SIMD Lanes） | **OS + 运行时** | **GPU 硬件调度器**（Block→SM） | **OS + 作业调度器**（Rank→节点/核） |

### 3.2 Amdahl 定律与多核 × SIMD 联合加速分析

设串行总工作量归一化为 $1$，其中本质串行占比为 $S$，可并行占比为 $p = 1 - S$。若机器拥有 $C$ 个物理核心且每核具备宽度为 $W$ 的 SIMD 单元，则总硬件并行度 $P_{\text{hw}} = C \times W$，理论加速比为：

$$\text{Speedup}(C, W) = \frac{1}{(1 - p) + \frac{p}{C \cdot W}} < \frac{1}{1 - p} = \frac{1}{S}$$

在两步 $N \times N$ 图像计算案例（Step 1 像素乘 2，Step 2 求像素均值）中，我们可以清晰看到**并行算法开销（Parallel Overhead）**如何影响渐近加速比：
- 仅并行 Step 1（$S = 0.5$）：$T(P) = \frac{N^2}{P} + N^2 \implies \text{Speedup} = \frac{2}{1 + 1/P} < 2$；
- Step 2 改为“并行局部求和 + 串行合并 $P$ 个局部和”：
  $$T(P) = \frac{2N^2}{P} + P \implies \text{Speedup}(P) = \frac{2N^2}{\frac{2N^2}{P} + P} = \frac{P}{1 + \frac{P^2}{2N^2}}$$
- 若将末尾 $P$ 个局部和的串行合并进一步升级为**树形归约（Tree Reduction）**，合并开销由 $O(P)$ 降至 $O(\log_2 P)$：
  $$T_{\text{tree}}(P) = \frac{2N^2}{P} + \log_2 P \implies \text{Speedup}_{\text{tree}}(P) = \frac{P}{1 + \frac{P \log_2 P}{2N^2}}$$
  在大规模并行机（如 Summit 超算 $P \approx 1.486 \times 10^8$ ALU）上，哪怕 $S = 0.001$（$0.1\%$ 串行代码）也会将整机加速比死锁在 $1000\times$，使超过 $99.999\%$ 的硬件算力闲置！

拖动下方交互计算器，直观观察串行比例 $1-p$ 如何压制多核 $C$ 与 SIMD 宽度 $W$ 的联合加速效率：

<div data-widget="cs149-amdahl-simd"></div>

---

## 四、2D 网格求解器深度剖析：依赖图与关键路径（Work-Span 分析）

我们用并行算法理论中的 **Work-Span 模型（$T_1$ 总工作量、$T_\infty$ 关键路径长度/深度、平均并行度 $\bar{P} = T_1 / T_\infty$）**，定量对比原始 Gauss-Seidel 扫描与红黑着色重构的本质差距。

### 4.1 原始 Gauss-Seidel 扫描：波前依赖与关键路径

对于内部 $N \times N$ 网格（索引 $1 \le i, j \le N$），原地行主序更新公式为：

$$A^{(k+1)}[i, j] = 0.2 \Big( A^{(k)}[i, j] + A^{(k+1)}[i, j-1] + A^{(k+1)}[i-1, j] + A^{(k)}[i, j+1] + A^{(k)}[i+1, j] \Big)$$

因为右侧引用了同一轮迭代 $k+1$ 的左邻 $(i, j-1)$ 与上邻 $(i-1, j)$，单轮扫描内部的依赖向量集合为 $D = \{(1, 0), (0, 1)\}$：

![Slide 48：单次 Gauss-Seidel 迭代内网格点的数据依赖 DAG。每个节点同时存在来自左侧与上方的真数据依赖（RAW），形成自左上向右下推进的依赖网格。](/assets/images/thoughtprocess_s48.png)

由此可以精确写出节点 $(i, j)$ 的**最早可执行时间步（Earliest Execution Step）**：

$$t(i, j) = \max\big(t(i-1, j),\, t(i, j-1)\big) + 1 = i + j - 1 \quad (1 \le i, j \le N)$$

对应的**波前（Wavefront / Anti-Diagonal）执行时序图**如下（图中数字表示执行步数 $t$，以 $4 \times 4$ 内部网格为例）：

```text
原始 Gauss-Seidel 反对角线波前推进 (N = 4):
  j=1  j=2  j=3  j=4
i=1 [ 1 ]→[ 2 ]→[ 3 ]→[ 4 ]    t=1: 1个点   (并行度=1)
      ↓     ↓     ↓     ↓      t=2: 2个点   (并行度=2)
i=2 [ 2 ]→[ 3 ]→[ 4 ]→[ 5 ]    t=3: 3个点   (并行度=3)
      ↓     ↓     ↓     ↓      t=4: 4个点   (峰值并行度=N)
i=3 [ 3 ]→[ 4 ]→[ 5 ]→[ 6 ]    t=5: 3个点   (并行度=3)
      ↓     ↓     ↓     ↓      t=6: 2个点   (并行度=2)
i=4 [ 4 ]→[ 5 ]→[ 6 ]→[ 7 ]    t=7: 1个点   (并行度=1)
```

计算其 Work-Span 指标：
- **总工作量**：$T_1 = N^2$；
- **关键路径长度（Span）**：从 $(1,1)$ 到 $(N,N)$ 的最长有向路径长度为 $T_\infty = 2N - 1$；
- **平均并行度**：$\bar{P} = \frac{T_1}{T_\infty} = \frac{N^2}{2N - 1} \approx \frac{N}{2}$；
- **三大工程硬伤**：
  1. **起止爬坡/衰减饥饿**：前 $P-1$ 步和后 $P-1$ 步无法喂饱 $P$ 个处理器；
  2. **同步频次灾难**：每条波前对角线结束后均需一次同步，单轮扫描高达 **$2N - 1$ 次屏障同步**；
  3. **跨步访存破坏空间局部性**：沿反对角线访问 `(i, j), (i+1, j-1), ...` 在行主序内存中地址跳跃步长为 $N-1$，Cache Line 利用率极低且难以 SIMD 向量化。

### 4.2 红黑着色重构（Red-Black Coloring）：二分图解耦

利用二维五点模板图是**二分图（Bipartite Graph）**的数学性质，按 $(i + j) \bmod 2$ 将所有内部网格点划分为红点集 $V_R$ 与黑点集 $V_B$：

$$V_R = \{(i, j) \mid (i + j) \bmod 2 = 0\}, \qquad V_B = \{(i, j) \mid (i + j) \bmod 2 = 1\}$$

由于 $(i \pm 1, j)$ 与 $(i, j \pm 1)$ 的坐标和与 $(i, j)$ 的奇偶性**必然相反**，所有五点模板依赖边均只连接红点与黑点之间，**同色点集合内部依赖边数为零**！

![Slide 51：通过棋盘格红黑染色重排网格遍历顺序。任意红点的四个直接邻居均为黑点，因此所有红点可完全并行更新；完成后所有黑点同样可完全并行更新。](/assets/images/thoughtprocess_s51.png)

```text
红黑着色二分图布局 (R = 红点 Phase 1 并行, B = 黑点 Phase 2 并行):
  j=1   j=2   j=3   j=4   j=5   j=6
i=1  R  —  B  —  R  —  B  —  R  —  B     Phase 1: 全部 N²/2 个 R 点同时更新
     |     |     |     |     |     |               (只读上一轮的 B 点，零写冲突)
i=2  B  —  R  —  B  —  R  —  B  —  R     ──► [ Global Barrier / Halo Exchange ] ──►
     |     |     |     |     |     |     Phase 2: 全部 N²/2 个 B 点同时更新
i=3  R  —  B  —  R  —  B  —  R  —  B               (只读本轮新的 R 点，零写冲突)
```

对比原始波前法与红黑着色法的量化指标：

| 评估维度 | 原始行主序 Gauss-Seidel（波前法） | 红黑着色 Red-Black Gauss-Seidel |
| :--- | :--- | :--- |
| **总工作量 $T_1$** | $N^2$ | $N^2$（红点 $N^2/2$ + 黑点 $N^2/2$） |
| **关键路径长度 $T_\infty$**（不含全局归约） | $2N - 1$ | **$2$**（1 步红点 + 1 步黑点） |
| **平均并行度 $T_1 / T_\infty$** | $\approx N / 2$ | **$N^2 / 2$**（提升 $N$ 倍！） |
| **单轮扫描相间同步次数** | $2N - 1$ 次 | **仅 2 次**（红后 1 次 + 黑后 1 次） |
| **访存局部性** | 反对角线跨步访问（差） | 可按连续行分块/2D 块扫描（优） |
| **数值收敛特性** | 原地严格行主序收敛 | 中间浮点值不同，但具有同等渐近收敛阶（且对对称正定 PDE 往往收敛同样迅速） |

---

## 五、任务分配的几何学：周长-面积通信计算比推导

完成分解（红黑染色）后，进入阶段二 **Assignment（任务分配）**。对于 $N \times N$ 内部网格（记总内部网格单元数为 $E = N^2$）分配到 $P$ 个处理器上，每个处理器承担的计算量相同，均为 $W = \frac{E}{P} = \frac{N^2}{P}$ 次五点模板更新。但**跨处理器通信量**完全取决于切分几何形状的**周长-面积比（Perimeter-to-Area Ratio）**！

```text
比较三种划分方案（以 P = 4, N × N 网格为例）:

(1) 交错行分配 Interleaved     (2) 1D 行条带 1D Strip         (3) 2D 方形分块 2D Tile
┌────────────────────┐        ┌────────────────────┐        ┌──────────┬──────────┐
│ P0 ═══════════════ │        │        P0          │        │    P0    │    P1    │
│ P1 ═══════════════ │        ├────────────────────┤ ◄─ 边  │ (N/√P ×  │          │
│ P2 ═══════════════ │        │        P1 (N/P × N)│   界   │  N/√P)   │          │
│ P3 ═══════════════ │        ├────────────────────┤ ◄─ 行  ├──────────┼──────────┤
│ P0 ═══════════════ │        │        P2          │        │    P2    │    P3    │
│ P1 ═══════════════ │        ├────────────────────┤        │          │          │
└────────────────────┘        │        P3          │        └──────────┴──────────┘
 每行上下均跨核，几乎全网通信     每核交换上下 2 条长为 N 的边    每核交换上下左右 4 条长为 N/√P 的边
```

下面精确推导每轮完整扫描（红+黑两阶段合计，边界每网格点各传输一次）中**单个内部处理器**的计算量、通信量与**通信-计算比（Communication-to-Computation Ratio, CCR）**：

### 5.1 方案一：按行交错分配（Interleaved Row Assignment）
- **单核计算量（面积）**：$W = \frac{N^2}{P}$；
- **单核通信量**：每个处理器拥有 $\frac{N}{P}$ 行，每行上下两行均归属其他处理器，因此每行需读取上下各 $N$ 个邻居元素，总计 $C_{\text{interleaved}} = 2N \cdot \frac{N}{P} = \frac{2N^2}{P}$；
- **通信-计算比**：
  $$\text{CCR}_{\text{interleaved}} = \frac{2N^2 / P}{N^2 / P} = 2 = \Theta(1)$$
  无论网格尺寸 $N$ 多大，通信量永远与计算量同阶，完全无法利用局部性！

### 5.2 方案二：1D 按行条带分块（1D Blocked Row Strip）
将网格水平切分为 $P$ 个高 $\frac{N}{P}$、宽 $N$ 的连续行条带：
- **单核计算量（面积）**：$W = \frac{N^2}{P} = \frac{E}{P}$；
- **单核通信量（上下两条水平边界）**：每个内部条带只需与上方和下方两个邻居交换各 1 行（共 $2N$ 个元素）：
  $$C_{\text{1D}} = 2N$$
- **通信-计算比**：
  $$\text{CCR}_{\text{1D}} = \frac{2N}{N^2 / P} = \frac{2P}{N} = \frac{2P}{\sqrt{E}}$$

### 5.3 方案三：2D 方形分块（2D Blocked Square Tile）
将 $P$ 个处理器组织为 $\sqrt{P} \times \sqrt{P}$ 拓扑，每个处理器负责边长为 $b = \frac{N}{\sqrt{P}} = \sqrt{\frac{E}{P}}$ 的正方形子块：
- **单核计算量（面积）**：$W = b^2 = \frac{N^2}{P} = \frac{E}{P}$；
- **单核通信量（上下左右四条边界周长）**：
  $$C_{\text{2D}} = 4b = 4\sqrt{\frac{E}{P}} = \frac{4N}{\sqrt{P}}$$
- **通信-计算比**：
  $$\text{CCR}_{\text{2D}} = \frac{4\sqrt{E/P}}{E/P} = \frac{4}{\sqrt{E/P}} = \frac{4\sqrt{P}}{N}$$
  （若按部分教材习惯直接用 $N_{\text{total}}$ 表示网格总点数，上式即写为经典的 $\frac{4\sqrt{N_{\text{total}}/P}}{N_{\text{total}}/P}$；而在 $N \times N$ 边长记号下它严格等价于 $\frac{4\sqrt{P}}{N}$！）

### 5.4 渐近对比与硬件工程权衡

比较 $\text{CCR}_{\text{2D}}$ 与 $\text{CCR}_{\text{1D}}$ 的纯数据量临界点：

$$\frac{4\sqrt{P}}{N} < \frac{2P}{N} \iff 4 < 2\sqrt{P} \iff P > 4$$

- **通信数据量角度**：只要 $P > 4$，2D Tile 的单核通信量就严格小于 1D Strip，且随处理器数 $P$ 扩展时，2D 的通信占比仅按 $O(\sqrt{P})$ 增长，而 1D 按 $O(P)$ 线性恶化！
- **但真实硬件上并非总该盲目选 2D**（这正是 Slide 52 强调 “it depends on the system” 的深层原因）：
  1. **消息启动延迟（Latency $\alpha$）**：1D Strip 每核只需与 **2 个邻居**通信（上/下），而 2D Tile 需与 **4 个邻居**通信（上/下/左/右），在网格 $N$ 较小且网络延迟高时，4 次消息握手开销可能反超节省的带宽时间；
  2. **行主序内存非连续性**：在 C/C++ 行主序数组 `A[i][j]` 中，1D Strip 的上下边界行完全**内存连续**（可直接零拷贝 DMA 发送，且完美对齐 Cache Line）；而 2D Tile 的左右两列边界在内存中以步长 $N$ 离散分布——在共享内存架构下会造成 **Cache Line 浪费与左右边界伪共享（False Sharing）**，在 MPI 分布式架构下则需要额外执行 **Pack / Unpack 拷贝缓冲**！

---

## 六、编排实战（一）：Ghost Cell / Halo Exchange 模式（消息传递 vs 共享内存）

在分布式内存（Message Passing / MPI）或 GPU 多卡/片上 SRAM 显式管理架构中，处理器无法直接读写邻居内存，必须在本地子块四周额外分配一圈 **1 单元宽的幽灵区（Ghost Cells / Halo Region）** 来镜像邻居边界数据。

### 6.1 局部内存布局与 Halo Exchange 数据流

以 2D Tile 子块（尺寸 $b \times b$）为例，本地实际分配 $(b+2) \times (b+2)$ 数组 `myA`：

```text
局部数组 myA[0 .. b+1][0 .. b+1] (内部真实数据区为 [1..b][1..b]):

          j=0    j=1         ...         j=b    j=b+1
       ┌──────┬───────────────────────────────┬──────┐
  i=0  │ (角) │  Top Ghost Row (收自北邻居)    │ (角) │ ◄── Halo (只读镜像)
       ├──────┼───────────────────────────────┼──────┤
  i=1  │ Left │  Row 1 (发送给北邻居)          │Right │
  ...  │Ghost │                               │Ghost │
       │ Col  │  ● 内部区域 [2..b-1][2..b-1]  │ Col  │
  ...  │(收自 │    (不依赖任何 Halo，可提前算!) │(收自 │
  i=b  │西邻) │  Row b (发送给南邻居)          │东邻) │
       ├──────┼───────────────────────────────┼──────┤
 i=b+1 │ (角) │ Bottom Ghost Row (收自南邻居)  │ (角) │ ◄── Halo (只读镜像)
       └──────┴───────────────────────────────┴──────┘
```
*(注：由于五点模板不包含对角线邻居 `(i±1, j±1)`，四个角点无需交换；若是九点模板则还需角点交换。)*

### 6.2 阻塞通信死锁陷阱与“计算-通信重叠”编排

如果程序员在消息传递中天真地写出“所有进程先阻塞 `SEND`，再阻塞 `RECV`”：
- 当消息长度小于 MPI 的 Eager Protocol 缓冲区阈值时，代码可能侥幸运行通过；
- 一旦网格变大超过 Rendezvous Protocol 阈值，`SEND` 必须等待对端投递 `RECV` 才会返回——**所有进程同时卡死在 `SEND`，爆发系统级死锁（Deadlock）**！

工业级 Halo Exchange 编排有三种标准防死锁与性能优化范式：
1. **奇偶配对序（Even-Odd Pairing）**：偶数编号进程先 `SEND` 后 `RECV`，奇数编号进程先 `RECV` 后 `SEND`；
2. **组合收发原语（`MPI_Sendrecv`）**：由 MPI 运行时内部调度双向缓冲避免死锁；
3. **非阻塞异步收发 + 计算通信重叠（Communication-Computation Overlap）**：这是高性能 PDE/Stencil 求解器的黄金编排模式：
   ```cpp
   // 1. 立即发起非阻塞收发（NIC / RDMA 引擎在后台搬运 Halo）
   MPI_Irecv(top_ghost,    ..., north, ..., &reqs[0]);
   MPI_Irecv(bottom_ghost, ..., south, ..., &reqs[1]);
   MPI_Isend(row_1,        ..., north, ..., &reqs[2]);
   MPI_Isend(row_b,        ..., south, ..., &reqs[3]);

   // 2. 零等待！立刻计算不依赖 Halo 的纯内部区域 [2 .. b-1]
   compute_interior_cells(myA, 2, b - 1);

   // 3. 等待后台 Halo 传输全部落地
   MPI_Waitall(4, reqs, MPI_STATUSES_IGNORE);

   // 4. 计算依赖 Halo 的两行边界单元 i = 1 和 i = b
   compute_boundary_rows(myA, 1, b);
   ```
   只要内部计算时间 $T_{\text{interior}}$ 大于等于边界 Halo 传输时间 $T_{\text{halo}}$，网络通信延迟就被**完全隐藏**在计算流水线之后！

<div class="callout" markdown="1">
**共享内存 vs 消息传递的隐性成本对照**：
- 在**共享地址空间**中，无需编写 Halo Exchange 代码——当核心 `P1` 读取 `A[myMax, j]` 时，硬件缓存一致性协议（MESI/MOESI）自动通过片上互连拉取 `P2` 修改过的 Cache Line，通信隐式发生且以 64B Cache Line 为粒度；
- 在**消息传递**中，通信显式可见且可控（允许批量打包与非阻塞重叠），且进程无锁争用与 False Sharing 困扰，能够无缝扩展至数万节点的分布式集群。
</div>

---

## 七、编排实战（二）：共享内存求解器的锁优化与 `diff[3]` 屏障消减

回到第 4 讲后半段（Slides 60, 68–72）的共享地址空间求解器演进，这里隐藏着并发编程中最经典的两次重构。

### 7.1 消除锁争用：从 $O(N^2)$ 次加锁到 $O(P)$ 次加锁

- **Slide 68 反面版本**：内层每个网格点执行一次 `LOCK(myLock); diff += ...; UNLOCK(myLock);`。不仅加锁次数高达 $\frac{N^2}{2}$ 次，更致命的是所有核心高频争夺同一把锁对应的 64B Cache Line，触发严重的总线失效风暴（Cache Line Ping-Pong）。
- **Slide 69 私有化归约（Privatization）**：每个线程在寄存器/栈私有变量 `myDiff` 中独立累加，仅在扫描完毕后加锁一次。加锁次数从 $N^2/2$ 骤降为 $P$ 次，彻底消灭内层循环的同步瓶颈。

### 7.2 为什么基础版需要三个 Barrier？数据竞争逐条剖析

回顾 Slide 71 的循环体结构：
```cpp
while (!done) {
  myDiff = 0.f;
  diff = 0.f;                         // (S1) 写全局 diff
  barrier(myBarrier, NUM_PROCESSORS); // [Barrier #1]
  // ... 遍历网格更新 A[i,j] 并累加局部 myDiff ...
  lock(myLock);
  diff += myDiff;                     // (S2) 读-改-写全局 diff
  unlock(myLock);
  barrier(myBarrier, NUM_PROCESSORS); // [Barrier #2]
  if (diff/(n*n) < TOLERANCE)         // (S3) 读全局 diff
      done = true;                    // (S4) 写全局 done
  barrier(myBarrier, NUM_PROCESSORS); // [Barrier #3]
}
```

拆掉任意一个 Barrier 都会立刻触发致命竞争条件（Race Condition）：

| 若移除的屏障 | 必然触发的并发冒险类型 | 破坏正确性的具体线程交错时序 |
| :--- | :--- | :--- |
| **移除 Barrier #1** | WAW / RAW 竞争 (`S1` vs `S2`) | 线程 T0 快速算完网格并把 `myDiff` 加进 `diff`（`S2`）；随后慢线程 T1 才执行循环开头的 `diff = 0.f`（`S1`），**直接抹除 T0 的误差贡献**，导致误判提前收敛！ |
| **移除 Barrier #2** | RAW 真依赖破坏 (`S2` vs `S3`) | 线程 T0 在 T1 尚未汇总 `myDiff` 前就读取 `diff`（`S3`），读到残缺的总和导致各线程对收敛与否产生分歧（甚至部分线程提前退出而其余线程永久死锁在下一屏障）；同时网格 `A` 边界尚未写完。 |
| **移除 Barrier #3** | WAR 反依赖破坏 (`S3` vs 下一轮 `S1`) | 线程 T0 判定未收敛后抢先进入下一轮 `while` 循环，执行 `diff = 0.f`（`S1`）；此时慢线程 T1 刚刚执行到上一轮的 `S3`，读到被清零的 `diff = 0.f` 而误判 `done = true` 退出循环，T0 则在下一轮屏障处永久死锁！ |

### 7.3 空间换同步：`diff[3]` 打破 WAR 反依赖

观察上表可以发现：**Barrier #1 和 Barrier #3 存在的唯一理由，都是为了保护单一共享变量 `diff` 在“清零 → 累加 → 读取 → 下一轮清零”之间的跨迭代复写冲突（反依赖 Anti-dependency）！**

Slide 72 提出的优化方案非常精妙：用长度仅 3 的数组 `float diff[3]`（多耗费区区 8 字节内存）轮换使用，并让每个线程在**当前轮屏障前**顺手把下一轮将要用的槽位 `diff[(index + 1) % 3]` 预清零，从而将每轮的 **3 个 Barrier 直接缩减为 1 个 Barrier**！

> **工程严谨性提示（完整红黑求解器边界注意）**：Slide 72 的伪代码沿用 Slide 57/60 的简化假设（仅展示单一红点阶段）。如果把**红点更新 + 黑点更新**合并在同一个 `while` 循环内，则由于黑点依赖本轮更新后的红点、下一轮红点又依赖本轮更新后的黑点，**网格数组 `A` 本身在红阶段后和黑阶段后仍各需要 1 个 Barrier**（共 2 个屏障/完整红黑轮次）；但即便如此，`diff[3]` 依然成功省去了为归约变量 `diff` 额外插入的所有清零与判定屏障，做到“零额外归约屏障”！

---

## 八、深度推导与硬核自测

{% details 深度推导 1：为什么 diff[3] 不能精简为 diff[2]？三槽位环形缓冲的时序不变量证明 %}
**问题**：既然相邻两轮迭代只涉及“当前轮”和“下一轮”，为什么 Slide 72 必须分配 `float diff[3]`，而不能只用双缓冲 `float diff[2]`？

**严格反证（证明 `diff[2]` 会触发竞态）**：
假设改为双槽位 `diff[2]`，循环体如下：
```cpp
// 错误的双槽位尝试！
while (!done) {
  myDiff = 0.0f;
  // ... compute ...
  lock(myLock);
  diff[index] += myDiff;
  unlock(myLock);
  diff[(index + 1) % 2] = 0.0f;   // 预清零另一个槽位
  barrier(myBarrier, P);
  if (diff[index] / (n*n) < TOLERANCE)
    break;
  index = (index + 1) % 2;
}
```
考察第 $k = 0$ 轮（`index = 0`）刚越过 `barrier` 的瞬间，考虑快线程 T0 与慢线程 T1 的如下合法交错时序：
1. **T0 与 T1 均到达第 0 轮的 `barrier`**，此时 `diff[0]` 存有完整总和，`diff[1] == 0.0f`；
2. **T0 越过屏障**：读取 `diff[0]` 判定未收敛 → 令 `index = 1` → 快速完成第 1 轮计算 → 将 `myDiff` 累加到 `diff[1]` → **接着执行 `diff[(1 + 1) % 2] = diff[0] = 0.0f`！**
3. **此时慢线程 T1 刚刚越过第 0 轮的 `barrier`**（OS 调度延迟使其停在 `if (diff[0] / (n*n) < TOLERANCE)` 之前）：**T1 读取到被 T0 提前清零的 `diff[0] == 0.0f`**，于是误判收敛直接 `break` 退出！而 T0 则永远死锁在第 1 轮的 `barrier` 上！

**证明 `diff[3]` 的安全性（三槽位不变量）**：
因为循环体中存在 **1 个全局 `barrier`**，任意两个线程所处的迭代轮次差 $|k_{\text{fast}} - k_{\text{slow}}|$ **绝不可能超过 1**（快线程最多领先慢线程进入 $k+1$ 轮并停在第 $k+1$ 轮的 `barrier` 前，无法越过它进入 $k+2$ 轮）：
- 当慢线程位于第 $k$ 轮 `barrier` 之后、正在读取 **`diff[k % 3]`** 时；
- 快线程最多处于第 $k+1$ 轮 `barrier` 之前，它累加的是 **`diff[(k+1) % 3]`**，并且它预清零的是 **`diff[(k+2) % 3]`**；
- 三个模 3 同余类 $k \bmod 3$、$(k+1) \bmod 3$、$(k+2) \bmod 3$ **两两互不相交**！
  - 读集合 $= \{k \bmod 3\}$；
  - 累加集合 $= \{(k+1) \bmod 3\}$；
  - 清零集合 $= \{(k+2) \bmod 3\}$。
因此，三个槽位是**单屏障跨迭代无竞争的数学最小下界**！
{% enddetails %}

{% details 深度推导 2：带通信延迟与带宽项的 1D Strip vs 2D Tile 真实通信时间临界点 %}
**问题**：前文仅按传输数据量推导出 $P > 4$ 时 2D Tile 通信量小于 1D Strip。但在真实集群（采用 $\alpha$-$\beta$ 线性通信模型：发送 $m$ 字节耗时 $T_{\text{msg}}(m) = \alpha + \beta m$，其中 $\alpha$ 为单次消息启动延迟，$\beta = 1/B$ 为每字节传输倒数带宽）下，2D Tile 何时才真正快于 1D Strip？

**逐步推导**：
设网格边长为 $N$，每个元素占 $s = 4$ 字节（`float`），暂不考虑 2D 列打包拷贝开销（或将其计入 $\beta$）。考察每个内部处理器在单次半扫描（如红点阶段完成后交换边界，边界上红点占一半或整行发送 $N$ 个元素；此处按整边界发送计算）：

1. **1D Row Strip 通信时间**（与上下 **2** 个邻居各收发 1 条长 $N$ 元素的消息，假设双向收发由同一端口串行完成，数据量 $2 \times sN$）：
   $$T_{\text{comm, 1D}} = 2\alpha + 2\beta s N$$

2. **2D Square Tile 通信时间**（与上下左右 **4** 个邻居各收发 1 条长 $N/\sqrt{P}$ 元素的消息）：
   $$T_{\text{comm, 2D}} = 4\alpha + 4\beta s \frac{N}{\sqrt{P}}$$

3. **求解 2D 严格优于 1D 的条件** $T_{\text{comm, 2D}} < T_{\text{comm, 1D}}$：
   $$4\alpha + \frac{4\beta s N}{\sqrt{P}} < 2\alpha + 2\beta s N$$
   整理得：
   $$2\alpha < 2\beta s N \left(1 - \frac{2}{\sqrt{P}}\right) \implies \frac{\alpha}{\beta s} < N \left(1 - \frac{2}{\sqrt{P}}\right)$$

**工程结论**：
- 首先必须满足 $1 - \frac{2}{\sqrt{P}} > 0 \iff P > 4$（否则右侧 $\le 0$，2D 无论如何都不可能快于 1D）；
- 其次，记硬件特性长度 $N^* = \frac{\alpha}{\beta s}$（即“一次消息延迟等价于能传输多少个 `float` 的带宽时间”），则必须满足：
  $$N > \frac{N^*}{1 - 2/\sqrt{P}}$$
- **代入真实数值校验**：设 InfiniBand 网络延迟 $\alpha = 2\,\mu\text{s}$，有效带宽 $B = 25\,\text{GB/s}$（$\beta = 4 \times 10^{-11}\,\text{s/B}$），$s = 4\,\text{B}$，则 $N^* = \frac{2 \times 10^{-6}}{4 \times 10^{-11} \times 4} = 12{,}500$。若 $P = 16$（$\sqrt{P} = 4$），则 $1 - 2/4 = 0.5$，要求 $N > 25{,}000$ 时 2D 分块才能在延迟-带宽总时间上反超 1D 条带！如果网格仅有 $N = 4096$，虽然 2D 字节数省了一半，但多出的 2 次延迟握手反而让 2D 更慢！
{% enddetails %}

{% details 自测实战题：如何把红黑 2D 求解器进一步升级为支持 AVX2 SIMD 向量化的数据结构？ %}
**思考题**：在行主序二维数组 `A[i][j]` 中，同一行内的红点位于索引 `j = 1, 3, 5, 7, ...`（步长为 2）。如果直接对该数组做红点更新的 AVX2 SIMD（或 ISPC `foreach`）向量化，会出现什么硬件访存低效问题？应如何调整数据布局（Orchestration 阶段）来获得 100% 连续的 `vmovaps` 向量加载？

**参考解答与硬件分析**：
1. **原始布局的 SIMD 痛点**：
   - 在交错存储的 `A[i][j]` 中，红点与黑点交替相邻（`R B R B R B R B`）。
   - 当 8 条 SIMD Lane 同时更新某行的 8 个红点 `A[i, 1], A[i, 3], ..., A[i, 15]` 时，地址跨度为步长 2，无法用单条 `vmovaps` 装载，必须退化为 `vgatherdps` 或加载两条 256-bit 向量后用 `vshufps` / `vpermps` 解包（de-interleave）并在写回前重打包，带宽有效利用率仅 50%！

2. **编排层数据结构重构——红黑分离存储（Split Red-Black Arrays）**：
   - 将原本单一的网格 `A[N+2][N+2]` 拆分为两个完全独立的压缩数组：
     - `Red[N+2][(N+2)/2]`：每行紧凑连续存放该行所有红点；
     - `Black[N+2][(N+2)/2]`：每行紧凑连续存放该行所有黑点。
   - **验证邻接索引的连续性**：对于偶数行的第 $k$ 个红点 `Red[i][k]`，其四个黑点邻居恰好是：
     - 上邻 `Black[i-1][k]`、下邻 `Black[i+1][k]`、左邻 `Black[i][k-1]`、右邻 `Black[i][k]`（奇数行仅左右偏移 `+1`）！
   - **收益**：
     1. 8 个红点对应的 `Red[i][k..k+7]` 以及四组黑点邻居向量**全部在内存中严格连续（Unit-Stride）**，单条 `vmovups`/`vmovaps` 即可完成 8-wide 向量加载，彻底消除 Gather 与 Shuffle；
     2. 更新红点阶段，CPU L1/L2 Cache 中只载入活跃的 `Red`（写）与 `Black`（只读）连续缓存行，无无效颜色数据污染缓存，空间局部性与 SIMD 吞吐量同时拉满！
{% enddetails %}
