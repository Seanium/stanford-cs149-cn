在 CS149 的全栈课程架构中，第 4 讲是从“理解并行硬件与编程抽象（L01–L03）”迈向“系统性并行性能优化（L05–L06）”的关键方法论枢纽。面对一个串行算法，工程师最容易陷入的误区是盲目套用线程池或互斥锁，最终因**隐藏的数据依赖**、**跨核通信风暴**或**高频同步开销**导致加速比停滞甚至倒退。本精学导读从第一性原理出发，系统串联 ISPC 的抽象与硬件实现张力、Culler-Singh-Gupta 四步并行化方法论、Amdahl 并行开销量化模型，以及 2D 网格 PDE 求解器从依赖图重构（红黑着色）、周长-面积任务划分到 `diff[3]` 单屏障消减的完整工程演进。

<div class="callout announce" markdown="1">

**本讲核心工程问题地图**

1. **抽象如何映射到硅片？** 在 ISPC 的 SPMD 抽象下，交错分配与分块分配为何会在 AVX2 硬件上编译出性能悬殊的访存指令（`vmovaps` vs `vgatherdps`）？`foreach` 与跨通道归约原语如何隔离语义与调度？
2. **串行算法如何系统性并行化？** 如何用 **分解 → 分配 → 编排 → 硬件映射** 四步法切入未知问题，并用 Amdahl 定律与 Work-Span 模型定量评估并行度上限？
3. **如何在真实系统中压榨扩展性？** 在 2D 网格求解器中，如何通过算法重构打破波前依赖、利用几何周长-面积比压缩通信流量，并用微小的空间冗余消除锁争用与多余屏障？

</div>

---

## 一、核心脉络与直觉建立：从抽象解耦到四步并行化方法论

### 1.1 第一性原理：为什么直接给串行循环加多线程往往失败？

写对一个没有数据竞争与死锁的并行程序只是及格线，真正决定多核 CPU 或 GPU 吞吐量上限的是两个底层比值：**算法暴露出的有效并行度**与**底层硬件访存、通信及同步开销**之间的平衡。

<div class="intuition-box" markdown="1">
<div class="box-label">第一性原理直觉 · 并行化不是给串行代码套外壳</div>

并行计算中反复出现一条反直觉铁律：**很多时候，不改变原始串行算法的遍历顺序甚至数据结构，根本无法释放硬件所需的并行度**。例如原始行主序 Gauss-Seidel 网格更新在单次扫描内部强耦合了左邻与上邻，直接加线程只会受困于对角线波前同步；而通过领域知识改用棋盘格红黑染色，虽然改变了中间浮点计算顺序，却把并行度瞬间放大 $N$ 倍。同理，合理的空间切分拓扑与区区数字节的内存冗余（如 `diff[3]`），往往能将跨核通信量与屏障次数压低一个数量级。

</div>

### 1.2 并行化四步知识图谱与系统职责边界

CS149 沿用 Culler、Singh 与 Gupta 提出的经典四阶段框架，将“从串行问题到并行机器执行”拆解为一条清晰流水线：

```text
  [待解问题] ──(1. Decomposition 分解)──► [独立子任务 Tasks]
                                                 │
                                    (2. Assignment 任务分配)
                                                 ▼
  [并行硬件执行] ◄──(4. Mapping 硬件映射)── [通信协同的并发程序] ◄──(3. Orchestration 编排)── [逻辑 Worker 集合]
```

不同并行编程模型与运行时的本质差异，并非语法糖不同，而在于**把哪几个阶段留给程序员掌控，又把哪几个阶段交给编译器、运行时或硬件自动接管**：

| 并行化阶段 | 核心工程目标 | C++ `std::thread` | ISPC Gang (`foreach`) | ISPC `launch` Tasks | CUDA | MPI 消息传递 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Decomposition**（分解） | 识别或重构数据依赖，暴露足量独立任务 | 程序员 | 程序员 | 程序员 | 程序员 | 程序员 |
| **2. Assignment**（分配） | 负载均衡 + 最小化跨单元通信（静态或动态） | 程序员（手动切块/队列） | **编译器**（默认交错映射） | **运行时**（动态线程池） | 程序员（Grid/Block 划分） | 程序员（显式数据分区） |
| **3. Orchestration**（编排） | 同步正确性 + 通信隐藏 + 缓存局部性布局 | 程序员（锁/原子/条件变量） | **编译器**（掩码 + 归约原语） | 程序员 + 运行时 `sync` | 程序员（`__syncthreads` / Shared Mem） | 程序员（Halo Exchange + 集合通信） |
| **4. Mapping**（硬件映射） | 逻辑 Worker 绑定物理核心、SM 或 SIMD 通道 | **OS 调度器**（可设核亲和性） | **编译器**（物理 SIMD Lanes） | **OS + 运行时** | **GPU 硬件调度器**（Block → SM） | **OS + 作业调度器**（Rank → 节点/核） |

需要特别留意表中第 1 阶段与第 4 阶段的深层系统含义：
- **为何“全自动并行化编译器”在通用代码上至今未实现**（Slide 38）：编译器难以在编译期静态判定复杂指针别名（Pointer Aliasing）与运行时数据相关依赖，因此**分解几乎总由程序员主导**。
- **硬件映射的两种截然相反的亲和策略**（Slide 44）：将**相互协作、频繁共享数据的线程**调度到同一核心或相邻核心，可最大化缓存复用并降低同步延迟；而将**互不相关、资源互补的线程**（例如一个算力受限线程与一个访存带宽受限线程）同核共置（如 SMT），反而能填满闲置流水线，提升整机利用率。

### 1.3 ISPC 收尾：SPMD 编程抽象 vs SIMD 物理实现

在正式进入 2D 网格实战前，本讲先为 [Lecture 03](../lec03-multicore2/) 的 ISPC 语义收口，核心焦点始终是**抽象与实现分离**。

在**编程抽象层**，宿主 C++ 代码调用 `ispc_sinx()` 等价于派生出一个由 `programCount` 个并发逻辑实例组成的 **Gang**，每个实例拥有唯一的 `programIndex` 与独立的局部变量副本，直到所有实例结束才返回 C++ 串行流。而在**物理硬件层**，ISPC 编译器**并未创建任何操作系统线程**，而是将其编译为普通 `.o` 目标文件，在**单核单线程**上通过 AVX2 或 ARM NEON 等宽向量 SIMD 指令锁步执行整个 Gang：

![Slide 7：ISPC 使用 SIMD 指令实现 SPMD Gang 抽象。左侧为 C++ 宿主机调用入口，右侧展示单个物理线程进入 ispc_sinx 时展开为 8 条 SIMD 逻辑通道（Lane 0–7）并发执行、返回后收敛回标量指令流的完整生命周期](/assets/images/thoughtprocess_s07.png)

> **关键层次区分（Slide 22）**：仅凭 ISPC Gang 只能吃满单个 CPU 核心内的 SIMD 宽度（例如 AVX2 的 8 个 `float32` 通道），其余物理核心仍完全闲置。要同时驾驭多核 CPU，必须叠加 ISPC 的另一正交抽象——**`launch[K]` Task**（运行时通过后台线程池动态分发任务，详见 [Asst 1 精学指南](../lab-asst1/)）。

进一步提升抽象层级，ISPC 提供 `foreach (i = 0 ... N)` 关键字，允许程序员只声明“整个 Gang 需共同完成哪些相互独立的迭代”，而把“哪条 Lane 在何时执行哪个 `i`”的分配权彻底交还系统。同一段 `foreach` 代码在语义上允许至少四种完全合法的底层调度实现：

![Slide 13：foreach (i = 0 ... N) 抽象对应的四种合法底层实现——实现 1 由单实例串行执行全部迭代，实现 2 交错静态分配，实现 3 分块静态分配，实现 4 通过原子自增动态领取任务。抽象与实现解耦后，编译器得以针对 SIMD 硬件自动优选最高效的交错映射](/assets/images/thoughtprocess_s13.png)

如果把抽象再往上推两步（Slides 25–26）：先隐藏 `programIndex` 与 `programCount`（迫使 `foreach` 之外的一切逻辑均为 `uniform`），再进一步取消显式循环与数组下标，只对数据集合调用 `map(doWork, x)`，就自然过渡到了 **NumPy / PyTorch** 等高层张量与集合并行模型。

---

## 二、关键机制、数学推导与代码剖析

### 2.1 ISPC 硬件访存解剖与跨通道归约机制

#### 寄存器文件分裂：`uniform` vs `varying`

ISPC 的类型修饰符直接把底层微架构的“标量/向量双轨执行”暴露到了语言层面：
- **`uniform` 变量**：全 Gang 共享单一数值，编译至通用标量寄存器（如 x86-64 GPR `eax`/`rcx` 或标量 XMM），用于循环计数、指针基址等。它**纯粹是性能优化提示，不影响语义正确性**，但一旦用错就会暴露底层实现细节。
- **`varying` 变量**（ISPC 默认类型，如 `float value`、`int idx`）：每条通道独立存一份数值，编译至 256-bit AVX2 向量寄存器（`ymm0`–`ymm15`），8 个 32-bit `float` 并排占据 8 条 Lane。

#### 交错分配（Interleaved）vs 分块分配（Blocked）的 Cache Line 差异

Slides 5–11 对比了 `ispc_sinx` 的两种手工分配写法。因为 SIMD 单元是**锁步**（Lockstep）发射同一条访存指令的，同一时钟周期内 8 条 Lane 计算出的内存地址布局，直接决定了硬件是发出 1 条打包加载指令，还是被迫拆解为昂贵的跨步聚集指令：

```text
设 N = 1024, programCount = 8 (AVX2, 1 条 Cache Line = 64 Bytes = 16 个 float)

[方案 A: Interleaved 交错分配]  idx = i + programIndex
  i=0 周期: Lane 0..7 同时访问 x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]
            内存跨度: 32 Bytes 严格连续 ──► 仅命中 1 条 Cache Line!
            生成指令: vmovaps ymm0, [rax]  (_mm256_load_ps, 高吞吐单指令打包加载)

[方案 B: Blocked 分块分配]      count = N / 8 = 128; idx = programIndex * 128 + i
  i=0 周期: Lane 0..7 同时访问 x[0], x[128], x[256], x[384], x[512], x[640], x[768], x[896]
            内存跨度: 步长 512 Bytes ──► 横跨 8 条完全不同的 Cache Line!
            生成指令: vgatherdps ymm0, [rax + ymm1*4], ymm2  (_mm256_i32gather_ps, 多微码周期高开销)
```

<div class="takeaway" markdown="1">

**多核 + SIMD 两级混合最优调度原则**：
1. **跨物理核心（OS 线程 / ISPC Task 之间）**：优先采用**分块分配**（Blocked），最大化每个核心私有的 Cache 空间局部性，同时避免不同核心反复争抢同一条 64B Cache Line 触发伪共享（False Sharing，详见 [L06](../lec06-perfopt2/)）。
2. **单核内 SIMD 通道（ISPC Gang / GPU Warp 之间）**：必须采用**交错分配**（Interleaved / Coalesced），保证同一周期内所有 Lane 命中连续地址，合并为单条向量加载指令。
3. **全局最优组合**：**核间分块（Blocked across cores），核内交错（Interleaved across SIMD lanes）**。

</div>

#### `foreach` 合法性判据与跨通道归约代码剖析

判断一段 `foreach` 代码是否存在数据竞争的铁律是：**假设编译器采用 Slide 13 中的任意一种调度（包括完全乱序的动态调度），最终输出是否仍然唯一确定**？
- `absolute_repeat`（Slide 15）：迭代 $i$ 仅读写 `x[i]` 与 `y[2*i]`、`y[2*i+1]`，不同迭代的写目标集合两两不相交，完全合法。
- `shift_negative`（Slide 16）：若 `x[i] < 0` 则写 `y[i-1]`，否则写 `y[i]`——迭代 $i-1$ 与迭代 $i$ 可能同时写入 `y[i-1]`，执行顺序未定义，**输出构成未定义行为**（Data Race）。

而在数组求和任务中（Slides 17–19），直接返回 varying 变量 `float sum` 给 C++（`sum_incorrect_1`）或把 varying 的 `x[i]` 累加到 `uniform float sum`（`sum_incorrect_2`）都会触发编译期类型错误。正确范式必须拆分为**无通信私有累加**与**跨通道树形归约**两阶段：

```cpp
// Slide 18: ISPC 正确向量化求和范式
export uniform float sum_array(uniform int N, uniform float* x) {
    float partial = 0.0f;           // varying: 8 条 Lane 各自维护私有向量槽位（零通信）
    foreach (i = 0 ... N) {
        partial += x[i];            // 编译为单条 vaddps 向量累加指令
    }
    return reduce_add(partial);     // 跨实例标准库归约，返回单一 uniform float
}
```

ISPC 标准库提供 `reduce_add`、`reduce_min`、`broadcast(val, idx)`、`rotate(val, offset)` 与 `shift(val, offset)` 等跨实例通信原语。底层硬件通过向量寄存器洗牌指令在 $\log_2 W$ 步内完成水平折叠——这正是 Slide 24 手写 8 元素乘积 `vec8product` 的硬件实质：

```text
初始向量寄存器 ymm0:  [ v0 | v1 | v2 | v3 | v4 | v5 | v6 | v7 ]
Step 1 (shift 1):     [v01 |  * |v23 |  * |v45 |  * |v67 |  * ]  (programIndex % 2 == 0 激活)
Step 2 (shift 2):     [v0..3| * |  * |  * |v4..7| * |  * |  * ]  (programIndex % 4 == 0 激活)
Step 3 (shift 4):     [v0..7| * |  * |  * |  * |  * |  * |  * ]  (programIndex % 8 == 0 写回 *result)
```

---

### 2.2 Amdahl 定律、并行开销与多核 × SIMD 联合加速

设程序在单处理器上的总工作量归一化为 $1$，其中受数据依赖束缚、本质上必须串行执行的部分占比为 $S$，其余可并行部分占比为 $p = 1 - S$。若并行机拥有 $P$ 个等效并行执行单元（在多核 SIMD CPU 上，$P_{\text{hw}} = C \times W$，即核心数 $C$ 乘以单核 SIMD 宽度 $W$），则理想加速比满足 **Amdahl 定律**：

$$
\text{Speedup}(P) = \frac{T(1)}{T(P)} = \frac{1}{S + \dfrac{1 - S}{P}} = \frac{1}{(1 - p) + \dfrac{p}{C \cdot W}} < \frac{1}{S} = \frac{1}{1 - p}
$$

<div class="formula-card" markdown="1">
<div class="box-label">定量推演 · N × N 图像两步计算与并行算法开销（Slides 33–37）</div>

考虑对 $N \times N$ 图像执行两步操作：Step 1 将每个像素亮度乘 $2$（耗时 $N^2$，完全独立）；Step 2 求全部像素均值（串行耗时 $N^2$）。串行总耗时 $T(1) = 2N^2$。对比三种并行策略的端到端加速比：

1. **仅并行 Step 1，Step 2 串行**（$S = 0.5$）：
   $$
   T_{\text{v1}}(P) = \frac{N^2}{P} + N^2 \implies \text{Speedup}_{\text{v1}}(P) = \frac{2N^2}{N^2/P + N^2} = \frac{2}{1 + 1/P} < 2
   $$
2. **并行 Step 1 + Step 2 局部求和后串行汇总 $P$ 个局部和**（引入 $O(P)$ 并行归约开销）：
   $$
   T_{\text{v2}}(P) = \frac{2N^2}{P} + P \implies \text{Speedup}_{\text{v2}}(P) = \frac{2N^2}{\frac{2N^2}{P} + P} = \frac{P}{1 + \dfrac{P^2}{2N^2}}
   $$
   仅当 $N \gg P$ 时加速比才逼近 $P$；当处理器数 $P$ 逼近 $N$ 时，线性合并项 $P$ 会反噬掉并行收益。
3. **升级为树形归约合并**（将汇总开销从 $O(P)$ 压缩至 $O(\log_2 P)$）：
   $$
   T_{\text{tree}}(P) = \frac{2N^2}{P} + \log_2 P \implies \text{Speedup}_{\text{tree}}(P) = \frac{P}{1 + \dfrac{P \log_2 P}{2N^2}}
   $$

**超算级残酷现实（Slide 37）**：在拥有 $27{,}648$ 张 GPU、总计 $P = 27{,}648 \times 5{,}376 = 148{,}635{,}648$ 个 FP32 ALU 的 Summit 超算上，哪怕应用仅残留 **$0.1\%$ 的串行代码**（$S = 0.001$），最大加速比也被死锁在 $1000\times$，意味着超过 **$99.999\%$ 的硬件算力处于闲置状态**！

</div>

---

### 2.3 2D 网格 PDE 求解器（一）：Work-Span 关键路径与红黑着色重构

进入本讲最核心的完整案例（Slides 46–51）：在 $(N+2)\times(N+2)$ 网格上用 **Gauss-Seidel 迭代法**求解二维偏微分方程（边界固定，仅迭代更新内部 $N \times N$ 网格点），直至平均变化量小于 `TOLERANCE`。

#### 原始行主序扫描：波前依赖与三大硬伤

原地更新公式如下（$1 \le i, j \le N$）：

$$
A^{(k+1)}[i, j] = 0.2 \Big( A^{(k)}[i, j] + A^{(k+1)}[i, j-1] + A^{(k+1)}[i-1, j] + A^{(k)}[i, j+1] + A^{(k)}[i+1, j] \Big)
$$

由于右侧读取了本轮刚算出的左邻 $(i, j-1)$ 与上邻 $(i-1, j)$，单轮迭代内部的真数据依赖（RAW）构成自左上指向右下的有向无环图（DAG）：

![Slide 48：单次 Gauss-Seidel 迭代内部网格点的数据依赖图。每个内部节点均依赖于左邻与上邻的新值，形成二维网格状真数据依赖链](/assets/images/thoughtprocess_s48.png)

基于此 DAG，节点 $(i, j)$ 的最早可执行时间步为 $t(i, j) = \max\big(t(i-1, j),\, t(i, j-1)\big) + 1 = i + j - 1$，形成沿**反对角线推进的波前**（Wavefront，以 $N = 4$ 为例）：

```text
原始 Gauss-Seidel 反对角线波前时序 (格子内数字为最早执行步 t):
  j=1  j=2  j=3  j=4
i=1 [ 1 ]→[ 2 ]→[ 3 ]→[ 4 ]    t=1: 1 点  (并行度 = 1)
      ↓     ↓     ↓     ↓      t=2: 2 点  (并行度 = 2)
i=2 [ 2 ]→[ 3 ]→[ 4 ]→[ 5 ]    t=3: 3 点  (并行度 = 3)
      ↓     ↓     ↓     ↓      t=4: 4 点  (峰值并行度 = N)
i=3 [ 3 ]→[ 4 ]→[ 5 ]→[ 6 ]    t=5: 3 点  (并行度 = 3)
      ↓     ↓     ↓     ↓      t=6: 2 点  (并行度 = 2)
i=4 [ 4 ]→[ 5 ]→[ 6 ]→[ 7 ]    t=7: 1 点  (并行度 = 1)
```

用并行算法的 **Work-Span 模型**（总工作量 $T_1$、关键路径深度 $T_\infty$、平均并行度 $\bar{P} = T_1 / T_\infty$）诊断该方案，立即暴露出三个致命工程缺陷：
1. **起止爬坡饥饿**：平均并行度仅 $\bar{P} = \frac{N^2}{2N - 1} \approx \frac{N}{2}$，前 $P-1$ 步与后 $P-1$ 步无法喂饱处理器；
2. **高频同步灾难**：每条对角线之间均存在依赖，单轮扫描需要多达 **$2N - 1$ 次全局同步**；
3. **极差的访存局部性**：沿反对角线 $(i, j), (i+1, j-1), \dots$ 步进在行主序内存中跨度为 $N - 1$，彻底破坏 Cache Line 空间局部性并阻塞 SIMD 向量化。

#### 红黑着色重构：利用二分图性质将关键路径压缩 $N$ 倍

利用五点模板图是**二分图**（Bipartite Graph）的数学性质，按坐标和奇偶性将内部网格划分为红点集 $V_R$ 与黑点集 $V_B$：

$$
V_R = \{(i, j) \mid (i + j) \bmod 2 = 0\}, \qquad V_B = \{(i, j) \mid (i + j) \bmod 2 = 1\}
$$

因为任意点 $(i, j)$ 的上下左右四个邻居坐标和奇偶性必与其相反，**所有红点只依赖黑点，所有黑点只依赖红点，同色集合内部零依赖**！

![Slide 51：通过棋盘格红黑染色重排网格更新顺序。所有红点之间相互独立可全并行更新；同步之后，所有黑点之间同样相互独立可全并行更新](/assets/images/thoughtprocess_s51.png)

| 评估维度 | 原始行主序 Gauss-Seidel（波前法） | 红黑着色 Red-Black Gauss-Seidel |
| :--- | :--- | :--- |
| **总工作量 $T_1$** | $N^2$ | $N^2$（红点 $N^2/2$ + 黑点 $N^2/2$） |
| **关键路径长度 $T_\infty$**（不含全局归约） | $2N - 1$ | **$2$**（1 步红点 + 1 步黑点） |
| **平均并行度 $\bar{P} = T_1 / T_\infty$** | $\approx N / 2$ | **$N^2 / 2$**（直接放大 $N$ 倍） |
| **单轮扫描相间同步次数** | $2N - 1$ 次 | **仅 2 次**（红阶段后 + 黑阶段后） |
| **内存访问局部性** | 反对角线跨步访存（极差） | 支持行连续分块或 2D Tile 扫描（极佳） |
| **数值收敛性** | 严格行主序原地收敛 | 中间浮点轨迹不同，但依据 PDE 数值理论仍稳定收敛至同一解（需领域知识确认合法性） |

---

### 2.4 2D 网格 PDE 求解器（二）：任务分配几何学与周长-面积通信计算比

完成分解（红黑染色）后，进入第 2 阶段 **Assignment**。无论采用何种切分几何，将 $N \times N$ 内部网格（总单元数 $E = N^2$）均分给 $P$ 个处理器时，单核计算量恒为 $W = \frac{N^2}{P}$。但**跨处理器边界通信量**完全由子区域的**周长-面积比**（Perimeter-to-Area Ratio）决定：

```text
对比三种空间划分拓扑 (以 P = 4 为例):

(1) 按行交错 Interleaved      (2) 1D 行条带 1D Strip         (3) 2D 方形分块 2D Tile
┌────────────────────┐        ┌────────────────────┐        ┌──────────┬──────────┐
│ P0 ═══════════════ │        │        P0          │        │    P0    │    P1    │
│ P1 ═══════════════ │        ├────────────────────┤ ◄─ 边  │ (N/√P ×  │          │
│ P2 ═══════════════ │        │   P1 (N/P × N)     │   界   │  N/√P)   │          │
│ P3 ═══════════════ │        ├────────────────────┤ ◄─ 行  ├──────────┼──────────┤
│ P0 ═══════════════ │        │        P2          │        │    P2    │    P3    │
│ P1 ═══════════════ │        ├────────────────────┤        │          │          │
└────────────────────┘        │        P3          │        └──────────┴──────────┘
 每行上下均跨核，几乎全网通信     每核交换上下 2 条长为 N 的边     每核交换上下左右 4 条长为 N/√P 的边
```

精确推导单轮完整扫描（红+黑两阶段合计，每条共享边界点交换一次）中单个内部处理器的计算量 $W$、通信量 $C$ 与**通信-计算比**（Communication-to-Computation Ratio, CCR）：

1. **按行交错分配**（Interleaved Row）：每核分得 $\frac{N}{P}$ 行，每行上下两行均归属他核，需拉取 $2N \cdot \frac{N}{P}$ 个邻居元素：
   $$
   \text{CCR}_{\text{interleaved}} = \frac{2N^2 / P}{N^2 / P} = 2 = \Theta(1)
   $$
   通信量与计算量永远同阶，无法随网格放大而摊薄通信成本。
2. **1D 按行条带分块**（1D Blocked Row Strip）：每核负责连续 $\frac{N}{P}$ 行，仅需与上下 **2 个邻居**交换各 1 行（$C_{\text{1D}} = 2N$）：
   $$
   \text{CCR}_{\text{1D}} = \frac{2N}{N^2 / P} = \frac{2P}{N} = \frac{2P}{\sqrt{E}}
   $$
3. **2D 方形分块**（2D Blocked Square Tile）：将 $P$ 个处理器排成 $\sqrt{P}\times\sqrt{P}$ 网格，每核负责边长 $b = \frac{N}{\sqrt{P}}$ 的正方形子块，需与上下左右 **4 个邻居**交换四条边（$C_{\text{2D}} = 4b = \frac{4N}{\sqrt{P}}$）：
   $$
   \text{CCR}_{\text{2D}} = \frac{4N / \sqrt{P}}{N^2 / P} = \frac{4\sqrt{P}}{N} = \frac{4}{\sqrt{E / P}}
   $$

仅从**总传输字节数**看，2D Tile 优于 1D Strip 的临界条件是：

$$
\frac{4\sqrt{P}}{N} < \frac{2P}{N} \iff 2 < \sqrt{P} \iff P > 4
$$

且当处理器规模 $P$ 扩大时，2D 分块的通信占比按 $O(\sqrt{P})$ 缓慢上升，远优于 1D 条带的 $O(P)$ 线性恶化。**但这绝不意味着现实机器上只要 $P > 4$ 就无脑选 2D**（Slide 52 明确强调 *it depends on the system*）：
- **消息启动延迟翻倍**：2D Tile 每核需向 4 个邻居收发消息，是 1D 条带（2 个邻居）的两倍；当网格 $N$ 较小或网络延迟 $\alpha$ 较高时，额外 2 次握手延迟可能反超节省的带宽时间（见第三节定量推导）。
- **行主序内存非连续性**：在 C/C++ 行主序数组 `A[i][j]` 中，1D 条带的上下边界行完全连续，天然契合 Cache Line 与零拷贝 DMA；而 2D Tile 的左右两列边界以步长 $N$ 离散分布——在共享内存架构下会沿竖直边界引发严重的 **Cache Line 浪费与伪共享**，在 MPI 分布式架构下则必须额外执行 **Pack / Unpack 缓冲拷贝**，并借助幽灵区（Ghost Cells / Halo Region）与 `MPI_Isend` / `MPI_Irecv` 非阻塞通信将 Halo 传输隐藏在纯内部区域计算之后。

---

### 2.5 2D 网格 PDE 求解器（三）：编排模型对比、锁私有化与 `diff[3]` 单屏障消减

进入第 3 阶段 **Orchestration**，第 4 讲对比了**数据并行模型**（Slide 57）与**共享地址空间 SPMD 模型**（Slides 58–72）对同一红黑求解器的表达方式。

#### 数据并行表达 vs 共享地址空间表达

- **数据并行模型**（`for_all (red cells)` + 内置 `reduceAdd(diff, ...)`）：程序员只需维护单一逻辑控制流，`for_all` 块末尾隐含全局同步屏障，归约通信由系统原语自动编排，代码最简洁且不易引入并发 Bug。
- **共享地址空间模型**（SPMD 线程 + 显式锁与屏障）：通信隐式发生在对共享数组 `A` 与全局标量 `diff` 的 Load/Store 中（如 Slide 63 的“公告板”隐喻），但**互斥与阶段依赖必须由程序员显式管理**。这也引出了本讲后半段最精彩的两步性能重构：

#### 重构一：私有化局部归约，消灭内层循环锁争用（Slides 68–69）

在 Slide 68 的反面代码中，每个网格点更新后立刻执行 `LOCK(myLock); diff += abs(...); UNLOCK(myLock);`。这不仅触发高达 $O(N^2)$ 次加锁开销，更让所有物理核心高频抢夺同一条包含锁与 `diff` 的 64B Cache Line，爆发灾难性的 **Cache Line Ping-Pong**（详见 [L14 缓存一致性协议](../lec14-coherence/)）。

Slide 69 通过**局部私有化**（Privatization）让每个线程先在寄存器/栈变量 `myDiff` 中独立累加，循环结束后再加锁汇总一次，直接将加锁次数从 $O(N^2)$ 压缩至 $O(P)$。

#### 重构二：三屏障竞态剖析与 `diff[3]` 空间换同步（Slides 71–72）

即便是消除锁争用后的 Slide 71 版本，每轮 `while` 循环仍包含多达 **3 个全局 Barrier**：

```cpp
// Slide 71: 共享地址空间三屏障基础版（以单色阶段为例）
while (!done) {
    myDiff = 0.0f;
    diff = 0.0f;                          // (S1) 清零全局 diff
    barrier(myBarrier, NUM_PROCESSORS);   // [Barrier #1]
    // ... 更新本线程负责的红点并累加到线程私有 myDiff ...
    lock(myLock);
    diff += myDiff;                       // (S2) 原子汇总至全局 diff
    unlock(myLock);
    barrier(myBarrier, NUM_PROCESSORS);   // [Barrier #2]
    if (diff / (n * n) < TOLERANCE)       // (S3) 读取全局 diff 判定收敛
        done = true;                      // (S4) 写全局标志
    barrier(myBarrier, NUM_PROCESSORS);   // [Barrier #3]
}
```

拆掉其中任意一个屏障都会立即引发致命竞态或死锁：

| 若移除的屏障 | 破坏的依赖类型 | 必然触发的并发故障时序 |
| :--- | :--- | :--- |
| **移除 Barrier #1** | WAW / RAW 竞态（`S1` vs `S2`） | 快线程 T0 算完并执行 `diff += myDiff`（`S2`）；慢线程 T1 随后才执行循环开头的 `diff = 0.0f`（`S1`），**抹除 T0 的误差贡献**，导致误判提前收敛。 |
| **移除 Barrier #2** | RAW 真依赖破坏（`S2` vs `S3`） | 快线程 T0 在 T1 汇总完成前就读 `diff`（`S3`），读到残缺总和并误判退出循环，留 T1 永久死锁在下一屏障；同时数组 `A` 边界数据尚未就绪。 |
| **移除 Barrier #3** | WAR 反依赖破坏（`S3` vs 下一轮 `S1`） | 快线程 T0 判定未收敛，抢先进入下一轮执行 `diff = 0.0f`（`S1`）；慢线程 T1 此时才执行上一轮的 `S3`，读到被清零的 `diff == 0` 误判退出，T0 永久死锁在下一轮屏障！ |

洞察真相后，优化水到渠成：**Barrier #1 与 Barrier #3 保护的根本不是真数据依赖，而是单一变量 `diff` 在跨迭代复写时产生的假依赖（WAR / WAW 反依赖）！** Slide 72 仅用 **3 个槽位** `float diff[3]`（多耗 8 字节内存）轮换使用，并在每轮屏障前顺手把下一槽位预清零，一举将 3 个屏障砍为 **1 个屏障**：

```cpp
// Slide 72: 用 3 槽位环形缓冲 diff[3] 打破跨迭代反依赖，缩减为单屏障
float diff[3];                            // 全局 3 副本，空间换同步
void solve(float* A) {
    float myDiff;
    int index = 0;                        // 线程私有轮换索引
    diff[0] = 0.0f;
    barrier(myBarrier, NUM_PROCESSORS);   // 仅初始化阶段一次

    while (!done) {
        myDiff = 0.0f;
        // ... 执行本线程网格计算并累加到私有 myDiff ...
        lock(myLock);
        diff[index] += myDiff;            // 汇总至当前轮槽位
        unlock(myLock);

        diff[(index + 1) % 3] = 0.0f;     // 顺手预清零下一轮槽位
        barrier(myBarrier, NUM_PROCESSORS); // 唯一循环内屏障！

        if (diff[index] / (n * n) < TOLERANCE)
            break;
        index = (index + 1) % 3;
    }
}
```

> **完整红黑求解器的严谨边界补充**：Slide 72 沿用了 Slide 57/60 的单阶段简化写法。如果在一个 `while` 循环中完整串联**红点更新 + 黑点更新**，由于黑点真依赖于本轮红点、下一轮红点真依赖于本轮黑点，数组 `A` 自身在红阶段后和黑阶段后仍各需要 1 个 Barrier（共 2 个屏障/完整红黑轮次）；但即便如此，`diff[3]` 依然彻底消除了为归约标量 `diff` 额外插入的所有清零与判定屏障，做到**零额外归约屏障**。

---

### 2.6 本讲高频工程误区清单（Pitfalls）

- **误区 1：把跨核策略直接照搬到核内 SIMD 通道**。多核线程偏好 Blocked（防伪共享、保 L1 局部性），但 SIMD Gang 偏好 Interleaved（保单指令 `vmovaps` 连续加载）；在 ISPC 里手写 Blocked 分配会迫使编译器退化为昂贵的 `vgatherdps`。
- **误区 2：以为只有显式 `lock` 才存在跨核通信成本**。在共享地址空间中，线程读取邻居核心刚改写的网格边界 `A[myMax, j]` 会隐式触发硬件缓存一致性协议拉取整条 64B Cache Line，通信从未消失，只是被硬件隐藏了。
- **误区 3：用“只看字节数”替代完整延迟-带宽通信模型**。尽管 $P > 4$ 时 2D Tile 的边界字节数低于 1D Strip，但在小网格或高延迟网络上，4 邻居消息延迟与竖直列非连续访存开销可能让 2D 分块不升反降。
- **误区 4：忽视跨迭代 WAR 反依赖，试图把 `diff[3]` 缩水为 `diff[2]`**。少一个槽位就会在单屏障下产生快慢线程跨代覆盖竞态（详见下方自测题 1 的严格反证）。
- **误区 5：在分布式 Halo Exchange 中让所有进程同时先阻塞 `SEND` 再 `RECV`**。小网格时可能靠 MPI Eager Buffer 侥幸通过，一旦网格变大切换至 Rendezvous Protocol，全集群立即爆发死锁。

---

## 三、互动实验与硬核自测思考题

### 3.1 互动实验：多核 × SIMD 联合加速与 Amdahl 瓶颈沙盒

利用下方交互式计算器依次完成三步定量实验，亲手验证本讲的 Amdahl 串行瓶颈与硬件效率塌陷规律：

1. **基准标定**：观察默认 8 核 × 8-lane AVX2（$P_{\text{hw}} = 64\times$）下，$p = 95\%$（$5\%$ 串行或同步占比）时的实际加速比与硬件利用率。
2. **模拟超算扩容失灵**：保持 $p = 95\%$ 不变，把核心数与 SIMD 宽度拉满（如 64 核 × 16-lane AVX-512，$P_{\text{hw}} = 1024\times$），观察多买 $16\times$ 硬件算力仅换来多少微弱提速，以及效率跌至何种水平。
3. **验证软件重构 ROI**：退回 8 核 × 8-lane AVX2，将串行占比压低至 $1\%$（对应消除内层锁争用、合并局部归约或用红黑着色削减同步开销），直观对比“改算法/编排”与“堆硬件”的巨大差距。

<div data-widget="cs149-amdahl-simd"></div>

<div class="takeaway" markdown="1">

**实验核心结论**：在 8 核 × AVX2（$64\times$ 理论并行度）上，当串行占比仅 $5\%$ 时，实际加速比被压死在 **$15.42\times$**（并行效率仅 **$24.1\%$**）；即使暴力扩容 $16\times$ 至 $1024\times$ 硬件并行度，加速比也只能艰难爬升到 **$19.64\times$**（效率惨跌至 **$1.9\%$**）。反之，在原机器上把串行与同步占比压低至 $1\%$，加速比立刻翻倍飙升至 **$39.26\times$**（效率升至 **$61.3\%$**）。这正是本讲强调“先分解消串、再优化编排，最后才谈扩容”的定量根基。

</div>

### 3.2 深度推导与工程自测题

独立推演以下三道覆盖**并发不变量证明**、**延迟-带宽通信建模**与**SIMD 数据布局重构**的硬核工程题，再展开核对完整解答。

<details class="problem-details">
<summary>自测题 1：严格证明为何 Slide 72 的 diff[3] 不能精简为双缓冲 diff[2]？</summary>
<div class="details-body" markdown="1">

**题目**：既然相邻两轮迭代只涉及“当前轮累加读取”与“下一轮预清零”，为什么单屏障版本必须分配长度 3 的 `float diff[3]`，而不能改用双缓冲 `float diff[2]`？请构造一个触发死锁或错误退出的具体线程交错时序，并给出 `diff[3]` 绝对安全的不变量证明。

**参考解析与严格证明**：

1. **反证：双缓冲 `diff[2]` 必然触发 WAR 竞态与死锁**
   假设改为 `diff[2]`，循环末尾执行 `diff[(index + 1) % 2] = 0.0f;` 后接唯一 `barrier`，随后判断 `if (diff[index] / (n*n) < TOLERANCE) break;`。
   考察第 $k = 0$ 轮（`index = 0`）刚通过 `barrier` 的瞬间，设快线程 T0 与慢线程 T1 按如下合法 OS 调度时序交错：
   - T0 与 T1 均抵达第 0 轮 `barrier`，此时 `diff[0]` 存有第 0 轮完整误差和（未收敛），`diff[1] == 0.0f`。
   - **T0 率先越过 `barrier`**：读 `diff[0]` 判定未收敛 → 推进 `index = 1` → 快速算完第 1 轮网格并把 `myDiff` 累加到 `diff[1]` → **紧接着执行预清零 `diff[(1 + 1) % 2] = diff[0] = 0.0f`！**
   - **慢线程 T1 此时刚被 OS 调度唤醒**，正准备执行第 0 轮 `barrier` 之后的收敛判断 `if (diff[0] / (n*n) < TOLERANCE)`：**T1 读到已被 T0 提前清零的 `diff[0] == 0.0f`**，于是误判收敛直接 `break` 退出！而 T0 则永远死锁在第 1 轮的 `barrier` 上无法返回！

2. **正面证明：`diff[3]` 的三槽位模 3 互不相交不变量**
   由于循环体中存在 **1 个全局 `barrier`**，任意两个线程所处的迭代轮次差满足 $|k_{\text{fast}} - k_{\text{slow}}| \le 1$（快线程最多领先慢线程进入第 $k+1$ 轮并停在第 $k+1$ 轮 `barrier` 之前，不可能越过它进入第 $k+2$ 轮）。因此，在任意时刻：
   - 位于第 $k$ 轮 `barrier` 之后的慢线程，只读取 **`diff[k % 3]`**；
   - 位于第 $k+1$ 轮 `barrier` 之前的快线程，累加的是 **`diff[(k + 1) % 3]`**，预清零的是 **`diff[(k + 2) % 3]`**。
   三个模 3 同余类 $\{k \bmod 3\}$、$\{(k+1) \bmod 3\}$、$\{(k+2) \bmod 3\}$ **两两严格互不相交**，读集合、累加集合与清零集合完全隔离。故 $3$ 是单屏障跨迭代零竞争的数学最小槽位数。

</div>
</details>

<details class="problem-details">
<summary>自测题 2：在 α-β 延迟-带宽通信模型下，2D Tile 何时真正快于 1D Strip？</summary>
<div class="details-body" markdown="1">

**题目**：前文仅按传输数据量推出 $P > 4$ 时 2D Square Tile 通信量小于 1D Row Strip。现引入真实网络线性通信模型 $T_{\text{msg}}(m) = \alpha + \beta m$（$\alpha$ 为单次消息启动延迟，$\beta = 1/B$ 为每字节传输倒数带宽，$s = 4\text{ B}$ 为单 `float` 字节数）。
1. 推导 2D Tile 总通信时间严格小于 1D Strip 的解析条件（关于 $N, P, \alpha, \beta, s$）。
2. 代入典型集群参数 $\alpha = 2\,\mu\text{s}$、$B = 25\text{ GB/s}$、$P = 16$，计算 2D Tile 反超 1D Strip 所需的最小网格边长 $N$。

**参考解析与定量推导**：

1. **解析条件推导**
   以单个内部处理器单次完整边界交换（假设双向收发由同一端口串行发起，且暂忽略列 Pack/Unpack 额外内存拷贝）为例：
   - **1D Row Strip**（与上下 **2** 个邻居各交换 $N$ 个 `float`）：
     $$
     T_{\text{comm, 1D}} = 2\alpha + 2\beta s N
     $$
   - **2D Square Tile**（与上下左右 **4** 个邻居各交换 $N / \sqrt{P}$ 个 `float`）：
     $$
     T_{\text{comm, 2D}} = 4\alpha + 4\beta s \frac{N}{\sqrt{P}}
     $$
   令 $T_{\text{comm, 2D}} < T_{\text{comm, 1D}}$，移项整理得：
   $$
   2\alpha < 2\beta s N \left(1 - \frac{2}{\sqrt{P}}\right) \implies N \left(1 - \frac{2}{\sqrt{P}}\right) > \frac{\alpha}{\beta s}
   $$
   因此必须同时满足两条硬约束：
   - 处理器数 $P > 4$（否则左侧系数 $\le 0$，2D 永无可能胜出）；
   - 记硬件延迟-带宽等效特征长度 $N^* = \frac{\alpha}{\beta s}$，网格边长必须满足：
     $$
     N > \frac{N^*}{1 - 2/\sqrt{P}}
     $$

2. **真实集群数值校验**
   代入 $\alpha = 2 \times 10^{-6}\text{ s}$、$\beta = \frac{1}{25 \times 10^9} = 4 \times 10^{-11}\text{ s/B}$、$s = 4\text{ B}$：
   $$
   N^* = \frac{2 \times 10^{-6}}{4 \times 10^{-11} \times 4} = 12{,}500
   $$
   当 $P = 16$（$\sqrt{P} = 4$）时，$1 - 2/4 = 0.5$，故要求：
   $$
   N > \frac{12{,}500}{0.5} = 25{,}000
   $$
   **工程启示**：若网格仅为 $N = 4096$，虽然 2D Tile 传输字节数仅为 1D Strip 的一半，但多出的 2 次消息启动延迟会彻底吞噬带宽收益，**1D Row Strip 反而跑得更快**！

</div>
</details>

<details class="problem-details">
<summary>自测题 3：如何重构红黑网格的内存布局，使 AVX2 / ISPC 实现 100% 连续向量加载？</summary>
<div class="details-body" markdown="1">

**题目**：在原始行主序二维数组 `A[N+2][N+2]` 中，同一行内的红点与黑点交替排列（`R B R B R B ...`），红点下标步长为 $2$。如果直接在原数组上用 ISPC `foreach` 或 AVX2 向量化红点更新，会遇到什么硬件瓶颈？在 Orchestration 阶段应如何重构数据结构以换取 100% 单位步长（Unit-Stride）打包加载？

**参考解析与架构设计**：

1. **原始交错数组的 SIMD 瓶颈**
   当 8 条 AVX2 通道同时更新同一行中的 8 个红点 `A[i][1], A[i][3], ..., A[i][15]` 时，内存地址步长为 2 个 `float`（8 字节），无法使用单条 `vmovaps` 加载：
   - 编译器要么退化为高延迟的 `vgatherdps` / `vscatter`；
   - 要么被迫加载 2 条连续 256-bit 向量（16 个元素）再用多条 `vshufps` / `vpermps` 解包挑出红点、算完再重新交织写回，导致有效带宽利用率腰斩至 $50\%$ 且白白浪费 Cache 容量。

2. **Orchestration 数据布局重构：红黑分离存储（Split Red-Black Arrays）**
   将单一数组 `A[N+2][N+2]` 拆分为两张紧凑的半宽二维数组：
   - `Red[N+2][(N+2)/2]`：每行严格连续存放该行所有红点；
   - `Black[N+2][(N+2)/2]`：每行严格连续存放该行所有黑点。

   检验任意偶数行红点 `Red[i][k]` 的四个黑点邻居坐标：
   - 上邻：`Black[i-1][k]`
   - 下邻：`Black[i+1][k]`
   - 左邻：`Black[i][k-1]`
   - 右邻：`Black[i][k]`（奇数行仅左右邻偏移 `+1`，即 `Black[i][k]` 与 `Black[i][k+1]`）

   **双重硬件红利**：
   1. 8 条 SIMD Lane 同时处理的 `Red[i][k..k+7]` 及其全部四组邻居向量，**在内存中全部严格连续（步长 = 1）**，100% 命中高速 `vmovups`/`vmovaps` 向量指令，彻底消除 Gather 与 Shuffle；
   2. 配合**核间 1D/2D 分块、核内按行交错向量化**，更新红点阶段 L1/L2 Cache 仅流式吞吐活跃的 `Red`（写）与 `Black`（只读）连续缓存行，同时实现高局部性与满载 SIMD 吞吐。

</div>
</details>

<div class="next-section" markdown="1">

掌握了四步并行化思维框架与依赖图重构后，下一步将直面真实并行系统中的两大核心性能杀手：前往 [Lecture 05：性能优化 I——动态调度与 Work-Stealing 负载均衡（精学版）→](../lec05-perfopt1/)，拆解任务粒度权衡、中心队列争用消除与分布式双端工作窃取调度器；或回顾 [Lecture 03：并行编程抽象与 ISPC（精学版）](../lec03-multicore2/) 与 [Asst 2：异步 DAG 任务图运行时](../lab-asst2/) 深化工程实践。

</div>
