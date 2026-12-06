如果说 Lecture 07（GPU 架构与 CUDA）揭示了现代 SIMT 硬件“为何必须依赖海量规则线程与高带宽利用率”的底层物理规律，那么 **Lecture 08（Data-Parallel Thinking）**就是将不规则算法映射到这类硬件上的核心方法论。本精学版将全面拆解数据并行原语的数学复杂度、Blelloch 扫描的逐拍追踪、GPU 多级分层 Scan 与 Shared Memory Bank Conflict 消除推导，并直接打通至 **Stanford CS149 Assignment 3（`exclusive_scan`、`find_repeats` 与圆渲染器流压缩）**的实战编码细节。

---

## 一、全局定位与学习地图：为什么数据并行思维是 GPU 算法的转折点？

在多核 CPU 编程（Lectures 04–06）中，工程师习惯采用**以执行者为中心（worker-centric）**的思维：拆分任务、维护共享数据结构、使用锁或原子操作解决冲突。但一旦迁移到 NVIDIA V100 这类拥有 **80 个 SM、5,120 个 FP32 FMA ALU、最高 163,840 个并发驻留 CUDA 线程**的宽 SIMT 硬件上，传统并发模式会立刻遭遇三重崩塌：

1. **细粒度同步灾难**：数万线程争抢全局锁或同一热点的 `atomicAdd`，硬件执行流水线彻底串行化。
2. **不规则嵌套负载导致控制流发散（Warp Divergence）**：图顶点度数、稀疏矩阵每行非零元个数、粒子网格邻居数方差极大，直接按“外层对象→每线程内层循环”映射会让同一 Warp 内大多数通道空转等待长尾线程。
3. **显式任务调度开销过高**：GPU 缺乏 CPU 级别的 OS 线程调度与低延迟锁原语，动态任务分配极易成为瓶颈。

**数据并行思维（Data-Parallel Thinking）的本质破局**：放弃对共享可变状态的细粒度随机修改，将不规则问题转化为一系列作用在**扁平一维序列**上的无副作用规则原语（`map`、`reduce`、`scan`、`segmented scan`、`gather/scatter`、`filter/compact`、`sort`）。

<div class="callout" markdown="1">

**核心工程权衡（Fundamental Trade-off）**：
数据并行思维的本质是用**多遍规则内存扫描（消耗额外全局显存带宽）**与**额外辅助数组空间**，去换取**海量规则并发度（消除 Warp Divergence）**和**细粒度同步向粗粒度 Kernel 屏障同步的转化（消除锁争用）**。因此，评估一个数据并行方案是否划算，核心在于衡量**省下的同步/发散开销**是否大于**多遍访存的带宽代价**。

</div>

---

## 二、并行 Scan 深度数学推导：Hillis-Steele vs. Blelloch vs. 多核分块

给定输入序列 $A = [a_0, a_1, \dots, a_{N-1}]$ 与满足结合律的二元运算符 $\oplus$（单位元为 $I$，加法下 $I = 0$），设 $N = 2^m$：

- **包含扫描（Inclusive Scan）**：$y_i = a_0 \oplus a_1 \oplus \dots \oplus a_i$
- **排他扫描（Exclusive Scan）**：$y_0 = I,\quad y_i = a_0 \oplus a_1 \oplus \dots \oplus a_{i-1}\ (i \ge 1)$

在并行算法分析中，我们用 **Work（总工作量 $W$，所有处理器执行的有效操作总数）**和 **Span / Depth（关键路径跨度 $D$，无限并行度下的串行步数）**来度量算法优劣。若某并行算法满足 $W(N) = \Theta(W_{\text{seq}}(N))$，则称为**工作高效（Work-Efficient）**；由 Brent 定理，在 $P$ 个处理器上的执行时间满足：

$$T_P \le \frac{W}{P} + D$$

### 2.1 Hillis-Steele 包含扫描的精确 Work 与 Span

Hillis-Steele 算法共执行 $m = \log_2 N$ 轮，第 $d$ 轮（$d = 0, 1, \dots, m - 1$）步长为 $2^d$，所有满足 $i \ge 2^d$ 的位置并行执行一次加法：

$$x^{(d+1)}[i] = x^{(d)}[i - 2^d] \oplus x^{(d)}[i]$$

每轮活跃执行的加法次数为 $N - 2^d$，因此总工作量 $W_{\text{HS}}(N)$ 与跨度 $D_{\text{HS}}(N)$ 为：

$$W_{\text{HS}}(N) = \sum_{d=0}^{\log_2 N - 1} \left(N - 2^d\right) = N \log_2 N - (N - 1) = \Theta(N \log N)$$

$$D_{\text{HS}}(N) = \log_2 N = \Theta(\log N)$$

**瓶颈诊断**：串行扫描仅需 $W_{\text{seq}}(N) = N - 1$ 次加法。当 $N = 2^{20}$（约 100 万）时，Hillis-Steele 要执行约 $19N$ 次加法，在固定计算/带宽资源下反而比最优并行工作量浪费了近 $10\times \sim 20\times$！

### 2.2 Blelloch 排他扫描（工作高效 $O(N)$）的精确推导与 8 元素逐拍追踪

Blelloch 算法借助平衡二叉树，将计算分为**上扫（Up-Sweep / 归约）**与**下扫（Down-Sweep / 分发）**两个对称阶段：

![工作高效并行排他扫描（Blelloch 算法，$O(N)$ 工作量）在 16 个元素上的完整上扫与下扫数据流图：上半部分通过二叉树步长倍增逐层累加部分和（红色实线箭头），下半部分先将末端总和清零，再沿树自顶向下将父节点值向左子树直传（红色虚线箭头）、同时将原左子树部分和与父节点值相加写入右子树（红色实线箭头），最终原地输出全部 16 个排他前缀和](/assets/images/dataparallel_s16.png)

**数学复杂度精确求和**：

1. **上扫阶段（Up-Sweep，$d = 0 \to \log_2 N - 1$）**：第 $d$ 轮步幅 $2^{d+1}$，活跃节点数为 $N / 2^{d+1}$，每个节点执行 1 次加法：
   $$W_{\text{up}}(N) = \sum_{d=0}^{\log_2 N - 1} \frac{N}{2^{d+1}} = \frac{N}{2} + \frac{N}{4} + \dots + 1 = N - 1, \quad D_{\text{up}}(N) = \log_2 N$$
2. **根节点清零**：将 `a[N - 1] = 0`（丢弃总和，因为排他扫描中没有任何元素需要包含全部 $N$ 个元素的和；若需保留总和用于分块扫描，可在清零前先保存 `total_sum = a[N - 1]`）。
3. **下扫阶段（Down-Sweep，$d = \log_2 N - 1 \to 0$）**：第 $d$ 轮活跃节点数为 $N / 2^{d+1}$，每个节点执行 1 次左传赋值 + 1 次右传加法：
   $$W_{\text{down}}(N) = \sum_{d=0}^{\log_2 N - 1} \frac{N}{2^{d+1}} = N - 1 \text{ 次加法（外加 } N - 1 \text{ 次交换）}, \quad D_{\text{down}}(N) = \log_2 N$$
4. **总计**：
   $$W_{\text{Blelloch}}(N) = 2(N - 1) = \Theta(N), \quad D_{\text{Blelloch}}(N) = 2\log_2 N = \Theta(\log N)$$

**核心不变式（为什么下扫能算出精确排他前缀和？）**：
上扫完成后，树中任意节点保存的是其**所辖区间的元素总和**。下扫开始前，根节点被置为 $0$（代表“整个数组左侧所有元素之和”）。在下扫的每一步，若某父节点已正确持有**其所辖区间左侧所有元素之和** $S_{\text{left}}$：
- **左子区间**左侧的所有元素集合与父区间完全相同，因此直接下传 $S_{\text{left}}$ 给左子节点；
- **右子区间**左侧的所有元素等于“父区间左侧所有元素”加上“整个左子区间”，而左子节点中恰好还保存着上扫留下的左子区间总和 `tmp`，因此写入右子节点的值为 `tmp + S_left`。

由数学归纳法，下扫到叶节点（$d=0$）时，每个叶节点恰好持有其严格左侧全部元素的总和！

#### 具体 8 元素 Blelloch 逐拍追踪表

以 $N = 8$ 的具体输入序列 $A = [3, 1, 7, 0, 4, 1, 6, 3]$（总和 $25$）为例，完整追踪每一拍的数组状态（粗体标注本轮被写入的索引）：

| 阶段 / 步数 | 活跃索引对 `(left, right)` | `a[0]` | `a[1]` | `a[2]` | `a[3]` | `a[4]` | `a[5]` | `a[6]` | `a[7]` | 操作说明 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **初始输入** | — | 3 | 1 | 7 | 0 | 4 | 1 | 6 | 3 | 原始数组 |
| **Up $d=0$** | `(0,1),(2,3),(4,5),(6,7)` | 3 | **4** | 7 | **7** | 4 | **5** | 6 | **9** | 相邻两两归约（4 次加法） |
| **Up $d=1$** | `(1,3),(5,7)` | 3 | 4 | 7 | **11** | 4 | 5 | 6 | **14** | 步长 2 归约（2 次加法） |
| **Up $d=2$** | `(3,7)` | 3 | 4 | 7 | 11 | 4 | 5 | 6 | **25** | 步长 4 归约，得全数组总和 25（1 次加法） |
| **Root 清零** | `a[7] = 0` | 3 | 4 | 7 | 11 | 4 | 5 | 6 | **0** | 根节点置为单位元 0 |
| **Down $d=2$** | `(3,7)` | 3 | 4 | 7 | **0** | 4 | 5 | 6 | **11** | `tmp=11`；左得 `0`，右得 `11+0=11` |
| **Down $d=1$** | `(1,3),(5,7)` | 3 | **0** | 7 | **4** | 4 | **11** | 6 | **16** | `(1,3)`: `0, 4+0=4`；`(5,7)`: `11, 5+11=16` |
| **Down $d=0$** | `(0,1),(2,3),(4,5),(6,7)` | **0** | **3** | **4** | **11** | **11** | **15** | **16** | **22** | 全部叶节点就位（4 次交换+加法） |

验证最终结果 `[0, 3, 4, 11, 11, 15, 16, 22]`：每一项严格等于输入 `[3, 1, 7, 0, 4, 1, 6, 3]` 的排他前缀和，总计执行了 $7$ 次上扫加法 + $7$ 次下扫加法 $= 2(8-1) = 14$ 次加法！

### 2.3 多核 CPU 分块 Scan vs. GPU Warp 内 Hillis-Steele 的“反直觉”胜出

对比三种不同硬件尺度下的算法选择，能深刻体会 Lecture 08 Slide 25 提出的**算法异构性（Heterogeneity in Algorithm）**原则：

| 算法 / 适用层级 | 总工作量 $W(N)$ | 跨度 $D(N)$ | 空间局部性 | 核心工程考量 |
| :--- | :--- | :--- | :--- | :--- |
| **串行 Scan**（单核） | $N - 1$ | $N - 1$ | 极佳（连续流式） | 无任何并行度 |
| **$P$-核 CPU 分块 Scan**（少核） | $2N - \frac{N}{P} - 1$（$P=2$ 时约 $1.5N$） | $\approx \frac{2N}{P} + P$ | 极佳（每核连续扫描） | 仅做本地顺序扫 + 扫 $P$ 个块和 + 加基址，减少跨核同步 |
| **Hillis-Steele**（GPU Warp 32 宽） | $N \log_2 N - N + 1$ | $\log_2 N = 5$ | 寄存器 / 连续 SMEM | **32 宽 SIMT 锁步下发射周期最少** |
| **Blelloch**（GPU Block / 理论并行） | $2(N - 1)$ | $2\log_2 N$ | 跨步 $2^d$（需消除 Bank Conflict） | 大规模 $N$ 下总工作量最优 |

**为何在 32 线程 GPU Warp 内部，工作低效的 Hillis-Steele 反而完胜 Blelloch？**

![CUDA Warp 级 32 宽 SIMD 排他扫描（`scan_warp`）代码与 Hillis-Steele 步长倍增数据流图：32 个线程在 5 轮循环（$2^5=32$）中以 `shift = 1, 2, 4, 8, 16` 逐轮读取 `ptr[idx - shift]` 并与自身累加，循环间隙使用 `__syncwarp()` 同步，最终通过 `(lane > 0) ? ptr[idx-1] : 0` 返回排他前缀和](/assets/images/dataparallel_s20.png)

根源在于 GPU Warp 的 **SIMT 锁步发射机制**：无论当前指令中只有 1 个通道活跃，还是 32 个通道全部活跃，Warp 调度器都必须消耗**完全相同的 1 个指令发射槽位**！
- **Warp 内 Hillis-Steele**：只需 $\log_2 32 = 5$ 轮迭代，每轮仅含 1 次加法与读/写同步。
- **Warp 内 Blelloch**：必须执行 $\log_2 32 = 5$ 轮上扫 + $\log_2 32 = 5$ 轮下扫，共 **10 轮迭代**，且下扫每轮包含额外的 `tmp` 交换与条件索引计算；在顶层（$d=4, 3, 2$）虽然只有 1、2、4 个线程工作，但其余 28–31 个线程只能通过 Predication 掩码静默空转，**无法省下任何时钟周期**！

因此，在 32 宽 SIMD/Warp 尺度上，Blelloch 消耗的硬件指令发射数超过 Hillis-Steele 的 $2\times$。*现代工程补充*：在 NVIDIA Kepler 及更新架构（Volta/Ampere/Hopper）中，`scan_warp` 甚至无需读写 Shared Memory，而是直接使用寄存器级 Warp Shuffle 指令 `__shfl_up_sync(0xffffffff, val, shift)` 完成 5 轮 Hillis-Steele 扫描，零 Shared Memory 带宽占用！

---

## 三、GPU 多级分层 Scan 与 Shared Memory Bank Conflict 消除

### 3.1 跨 Block 百万级数组的三阶段分层 Scan 架构

单个 CUDA Thread Block 最多包含 1024 个线程（若采用 Blelloch 每线程处理 2 个元素，单 Block 最多处理 2048 个元素）。处理百万级（$N \gg 1024$）数组时，由于 CUDA **不支持跨 Block 的全局线程同步**（必须通过结束当前 Kernel、启动下一个 Kernel 来实现全局屏障），工程上采用经典的**三阶段递归分层 Scan（Scan-Then-Propagate）**：

```text
输入数组 A[0 .. N-1]  (按块大小 B 划分为 M = ceil(N / B) 个 Block)
   │
   ▼  [Kernel Launch 1: block_scan_kernel]   ── 每 Block 在片上 SMEM 完成局部排他扫描
   ├──► 写出各块局部排他扫描结果 partial_out[0 .. N-1]   (写全局内存: N 元素)
   └──► 每块写出本块总和 block_sums[0 .. M-1]            (写全局内存: M 元素)
            │
            ▼  [Kernel Launch 2: scan(block_sums)]  ── 若 M <= B 用单 Block 扫描；若 M > B 递归调用本三阶段流程！
            └──► 得到每块的全局起始偏移 block_offsets[0 .. M-1]
                        │
   ┌────────────────────┘
   ▼  [Kernel Launch 3: add_offsets_kernel]  ── 块 b 内所有线程将 block_offsets[b] 加到 partial_out
输出全局排他扫描结果 out[0 .. N-1]
```

**Roofline 与算术强度定量分析（为何 Scan 绝对受限于显存带宽？）**：
统计一次完整的三阶段 32-bit `int` 排他扫描在全局显存（HBM）上的访存量（忽略极小的 `block_sums` 读写 $O(N/B)$）：
- Kernel 1：读输入 $N$ 个元素 + 写局部结果 $N$ 个元素 $= 8N\text{ Bytes}$；
- Kernel 3：读局部结果 $N$ 个元素 + 写最终结果 $N$ 个元素 $= 8N\text{ Bytes}$；
- 总全局访存量 $\approx 16N\text{ Bytes}$，而有效整数加法总量仅约 $2N \sim 3N$ 次。
- **算术强度（Arithmetic Intensity）**：
  $$\text{AI}_{\text{scan}} \approx \frac{2.5 N\text{ ops}}{16 N\text{ Bytes}} \approx 0.156\text{ ops/Byte}$$
对比 V100 的 Roofline 拐点（$12.7\text{ TFLOP/s} \div 900\text{ GB/s} \approx 14.1\text{ FLOP/Byte}$），Scan 的算术强度低了近 **90 倍**！这也解释了为何优化 Scan 的核心目标永远是**减少全局显存遍数（如单遍 Decoupled Look-back Scan）与消除片上 Shared Memory 冲突**，而不是纠结个别 ALU 指令。

### 3.2 Shared Memory Bank Conflict 数学推导与无冲突索引宏

当我们在一个 Thread Block 的 Shared Memory 中实现 Blelloch 扫描（每个线程处理 2 个元素，共 $2T$ 个 4 字节 `int` 存入 `s_data[]`）时，会遇到 GPU 微架构中最隐蔽的性能杀手——**Shared Memory Bank Conflict**。

**硬件模型回顾**：现代 NVIDIA GPU 的片上 Shared Memory 划分为 **32 个独立的存储体（Banks）**，每 4 字节（32-bit word）循环交错映射：

$$\text{bank}(i) = i \bmod 32$$

同一 Warp 内 32 个线程同时访问 Shared Memory 时，如果多个线程落入**同一个 Bank 的不同地址**，硬件必须将这些访问**串行化重放（replay）**；若 $k$ 个线程撞在同一个 Bank，访问延迟直接放大 $k$ 倍（$k$-way bank conflict）。

**为什么 Blelloch 的 $2^d$ 跨步必然引发灾难级 Bank Conflict？**
在上扫第 $d$ 轮（步长 $s = 2^d$），线程 $t \in [0, 31]$ 访问的数组下标形如：

$$i(t) = s(2t + 1) - 1 = 2s \cdot t + (s - 1)$$

相邻线程的下标步长（stride）为 $\Delta = 2s = 2^{d+1}$。在 32 个 Bank 上，不同线程映射到同一个 Bank 的冲突度为 $\gcd(\Delta, 32)$：

- $d = 0$（$\Delta = 2$）：$\gcd(2, 32) = 2$ → **2-way conflict**（仅用到奇数 Bank 1, 3, 5, ..., 31，偶数 Bank 全空闲！）；
- $d = 1$（$\Delta = 4$）：$\gcd(4, 32) = 4$ → **4-way conflict**；
- $d = 2$（$\Delta = 8$）：$\gcd(8, 32) = 8$ → **8-way conflict**；
- $d = 3$（$\Delta = 16$）：$\gcd(16, 32) = 16$ → **16-way conflict**；
- $d = 4$（$\Delta = 32$）：$\gcd(32, 32) = 32$ → **32-way conflict**（整个 Warp 完全串行化！）。

**数学破局：`CONFLICT_FREE_OFFSET(n)` 填充映射**

在每 32 个逻辑元素之后，人工插入 **1 个空闲填充槽（padding slot）**，即将逻辑索引 $n$ 映射到物理 Shared Memory 索引 $n'$：

```cuda
#define LOG_NUM_BANKS 5
#define CONFLICT_FREE_OFFSET(n) ((n) >> LOG_NUM_BANKS)
// 即物理下标：n_padded = n + CONFLICT_FREE_OFFSET(n) = n + (n >> 5)
```

我们来验证这个一行宏为何能瞬间瓦解高阶 Bank Conflict：
- 任意两个原本相差 $32$ 的逻辑索引 $n$ 和 $n + 32$（原本必然落入同一 Bank），在填充后的物理下标差值为：
  $$(n + 32) + \left\lfloor \frac{n + 32}{32} \right\rfloor - \left(n + \left\lfloor \frac{n}{32} \right\rfloor\right) = 33 \equiv 1 \pmod{32}$$
- 原本在 $d=4$ 时 32 个线程步长为 $\Delta = 32$（全部撞在同一个 Bank），映射后物理步长变为 $33$。由于 $\gcd(33, 32) = 1$，32 个线程的物理 Bank 编号遍历模 32 的完整剩余系，**32-way Bank Conflict 直接降至 0 冲突（1-way，完全并行）**！
- **进一步完善（当单块数组长度超过 $1024 = 32^2$ 时）**：每经过 32 个 32-元素块，累计填充偏移达到 32，可能再次与 Bank 0 对齐。使用二级偏移即可彻底消除：
  ```cuda
  #define CONFLICT_FREE_OFFSET(n) (((n) >> 5) + ((n) >> 10))
  ```
- **代价**：只需多分配约 $1/32 \approx 3.1\%$ 的片上 Shared Memory 空间，就能消除所有高步长 Bank Conflict！

---

## 四、Segmented Scan 与不规则负载展平范式

真实系统中的数据结构几乎都是“变长列表的列表（ragged nested arrays）”，例如 CSR 稀疏矩阵的每一行、图邻接表的每个顶点、网格单元中的粒子列表。**分段扫描（Segmented Scan）**是把这类二维不规则嵌套结构压平（flatten）为一维规则并行流的核心引擎。

### 4.1 Segmented Scan 的代数本质与 Blelloch 双态传播规则

除了幻灯片 Slide 29 给出的原地 Blelloch 写法，从代数视角理解 Segmented Scan 更为直观：把每个元素扩充为二元组 $(v_i, f_i)$（其中 $f_i \in \{0, 1\}$ 为段起始标志），定义如下组合运算符 $\otimes$：

$$(v_1, f_1) \otimes (v_2, f_2) = \Big(\, f_2 = 1 \text{ ? } v_2 : (v_1 \oplus v_2),\quad f_1 \lor f_2 \,\Big)$$

可以严格证明：**只要 $\oplus$ 满足结合律，二元组运算符 $\otimes$ 也严格满足结合律！**
- 物理含义：如果右侧块内部出现了新的段起点（$f_2 = 1$），那么左侧块累计的值就被新段边界彻底“截断”，合并结果的值直接取 $v_2$；否则正常拼接 $v_1 \oplus v_2$。合并后的总标志位为 $f_1 \lor f_2$，表示合并区间内是否含任意段起点。

基于这一性质，观察 Slide 30 的 16 元素排他分段扫描追踪图就一目了然：

![工作高效排他分段扫描在 16 个元素上的完整追踪图：四个分段起点位于索引 0、5、8、10（灰色阴影列及红色 1 标志）。上扫阶段遇到标志位为 1 的右子树时阻断跨段累加（蓝色垂直箭头），并向上传递红色标志；下扫阶段在段起点处强制置零（蓝色 0），最终原地输出四个独立子段的排他前缀和 `[0, a0, a0-1, a0-2, a0-3 | 0, a5, a5-6 | 0, a8 | 0, a10, a10-11, a10-12, a10-13, a10-14]`](/assets/images/dataparallel_s30.png)

特别注意下扫阶段（Slide 29）为何**必须保存一份原始标志 `flag_original`**，并包含三个分支：
1. `if (flag_original[k + 2^d] == 1)`：右子树的**最左端第一个元素**本身就是一个新段的起点，因此右子树收到的左侧前缀和必须强制重置为 `0`（图中的蓝色 `0`）。
2. `else if (flag[k + 2^d - 1] == 1)`：右子树最左端不是段起点，但**左子树内部**包含了一个段起点；这意味着左子树上扫保存的值 `tmp` 已经是当前这一段的局部和，父节点传来的值属于更早的旧段、不能叠加，因此右子树直接继承 `tmp`。
3. `else`：左子树内部与右子树边界均无段起点，属于同一连续段，正常累加 `tmp + data[k + 2^(d+1) - 1]`。

### 4.2 四大经典不规则负载的数据并行展平模式

掌握了 `map`、`scan`、`segmented scan`、`gather/scatter` 与 `sort` 后，几乎所有 GPU 经典不规则算法都可以按照统一套路重构：

| 应用场景 | 传统不规则瓶颈 | 数据并行展平流水线 | 核心代价 |
| :--- | :--- | :--- | :--- |
| **CSR 稀疏矩阵向量乘（SpMV）** | 每行非零元长度差异巨大，按行分配导致严重 Warp Divergence | `gather(x, cols)` → `map(*)` → `inclusive_segmented_scan(+)` → 提取每段尾元素 | 多遍显存读写，中间数组 `products` 带宽开销 |
| **带冲突的 `scatterOp` / `atomicAdd`** | 热点下标引发严重原子锁串行化 | `sort_by_key(index, val)` → 相邻比较生成 `flags` → `segmented_scan(op)` | 引入全局 `sort` 的开销 |
| **N-body 粒子均匀网格构建 / 直方图** | 16 个单元锁竞争惨烈；按单元并行仅有 16 任务且工作低效 $16\times$ | `map(compute_cell)` → `sort_by_key(cell, pid)` → 相邻比较写 `cell_starts/ends`（直方图需向前跳过 `-1` 空桶） | 需要对全量粒子排序及多遍扫描 |
| **并行基数排序（Radix Sort 1-bit Split）** | 无法直接原地并行分区 | 见下方推导：用 1 次 `exclusive_scan` 将 0-bit 与 1-bit 元素无冲突散射到各自连续区间 | 每 bit 位需 1 轮 Scan + Scatter（工程上常按 4-bit/8-bit 块分组减少轮数） |
| **并行图 BFS 前沿（Frontier）扩展** | 每顶点出度不同，多线程向共享 `next_frontier` 追加冲突 | `map(out_degree)` → `exclusive_scan` 计算每顶点输出槽位偏移 → 并行写出邻接点 → `compact` 去重过滤 | 需要对边表与顶点掩码做多遍扫描 |

<div class="callout" markdown="1">

**Radix Sort 核心积木：如何用 `exclusive_scan` 实现 1-bit 并行稳定分割（Split）？**
给定数组 `A[0..N-1]`，按某二进制位 $b_i \in \{0, 1\}$ 将所有 $b_i=0$ 的元素稳序排到前半部、$b_i=1$ 的元素稳序排到后半部：
1. 计算零位标志：`e[i] = 1 - b[i]`（当且仅当该位为 0 时 `e[i] = 1`）。
2. 执行排他扫描：`f = exclusive_scan(e)`。此时 `f[i]` 恰好是所有 `b[i] == 0` 元素的**最终目标下标**！
3. 计算零位元素总数：`totalFalses = f[N - 1] + e[N - 1]`。
4. 任意 `b[i] == 1` 的元素前面有多少个 1？总共前面有 $i$ 个元素，其中有 `f[i]` 个 0，因此前面恰有 `i - f[i]` 个 1！故其目标下标为 `t[i] = i - f[i] + totalFalses`。
5. 统一无冲突散射：`dst[i] = b[i] ? t[i] : f[i]`，`out[dst[i]] = A[i]`。整个分割过程**零锁、零原子操作、完全稳定**！

</div>

---

## 五、直通 Stanford CS149 Assignment 3：Stream Compaction、`find_repeats` 与圆渲染器

Stanford CS149 Assignment 3 是 Lecture 07 与 Lecture 08 的直接工程落地，核心要求手写 CUDA `exclusive_scan`、`find_repeats`，并在并行圆渲染器（Circle Renderer）中使用块级 Scan + Stream Compaction 实现高性能透明圆绘制。

### 5.1 Stream Compaction（`filter` / `compact`）标准三步曲

给定输入序列 `in[0..N-1]` 与布尔谓词 `pred(x)`，要求保序保留所有满足 `pred(in[i]) == true` 的元素并紧密写入 `out[]`：

1. **Step 1（`map` 生成 0/1 标志数组）**：
   `flags[i] = pred(in[i]) ? 1 : 0`
2. **Step 2（`exclusive_scan` 计算密集写入偏移）**：
   `pos = exclusive_scan(flags)`
   此时，对于任意满足 `flags[i] == 1` 的元素，`pos[i]` 严格等于它前面被保留的元素个数——即它在压缩后数组中的**唯一无冲突目标下标**！
3. **Step 3（条件 `scatter` 写出结果 + 输出长度）**：
   `if (flags[i] == 1) out[pos[i]] = in[i]`
   保留元素总数 `out_count = pos[N - 1] + flags[N - 1]`。

### 5.2 Asst 3 核心任务：`find_repeats` 完整架构与易错陷阱

**任务定义**：给定整数数组 `A[0..N-1]`，找出所有满足 `A[i] == A[i + 1]` 的下标 `i`（其中 $0 \le i < N - 1$），按升序紧凑写入 `output[]`，并返回找到的重复位置总数。

只需将 Stream Compaction 的谓词设为“相邻元素相等”，即可 4 步完成：

```cuda
// Step 1: Map — 标记相邻相等位置（务必防范 i == N-1 越界！）
__global__ void mark_repeats_kernel(const int* A, int* flags, int N, int rounded_N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N - 1) {
        flags[idx] = (A[idx] == A[idx + 1]) ? 1 : 0;
    } else if (idx < rounded_N) {
        flags[idx] = 0; // 包含 idx == N-1 以及向上补齐 2 的幂次的填充区
    }
}

// Step 2: 对 flags[0 .. rounded_N-1] 调用 exclusive_scan，得到写入偏移 pos[]
// (注意：若使用原地 scan，需先保留一份 flags 或通过 pos[idx+1] != pos[idx] 判定)

// Step 3: Scatter — 将满足条件的下标 i 写入紧凑位置
__global__ void scatter_repeats_kernel(const int* flags, const int* pos,
                                       int* output, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N - 1 && flags[idx] == 1) {
        output[pos[idx]] = idx;
    }
}

// Step 4: 总个数直接从设备端拷回 1 个 int：
// 因为 flags[N - 1] 恒为 0，所以 total_repeats = pos[N - 1]！
```

<div class="callout" markdown="1">

**CS149 Asst 3 四大高频踩坑清单（Bug Traps）**：
1. **非 2 的幂次长度（Non-Power-of-2 `N`）**：Blelloch 上扫/下扫要求数组长度为 $2^m$。必须通过 `rounded_length = nextPow2(N)` 分配设备缓冲区，并确保 `[N, rounded_length)` 区间初始化为 `0`（否则脏数据会被扫进上扫树并污染高位，不过排他扫描前 `N` 个输出只依赖 `[0, N-1]`，但仍须确保缓冲区不越界）。
2. **全局 Blelloch 跨 Block 索引错位**：若直接用多 Kernel 启动实现 Blelloch（每层 $d$ 启动一次 Kernel，如 Asst 3 基础版要求），当 `two_dplus1 = 2 * two_d` 很大时，所需线程数仅为 `rounded_length / two_dplus1`。**切记不要盲目启动 `rounded_length` 个线程然后用 `if (idx % two_dplus1 == 0)` 过滤**——这会导致顶层绝大多数 Block 全部空转浪费调度；正确做法是仅启动 `num_active = rounded_length / two_dplus1` 个线程，由线性线程号 `tid` 直接计算 `k = tid * two_dplus1`（且 `two_d` 建议使用 `size_t` 或 `long long` 防止大数组移位溢出）。
3. **原地 Scan 覆盖 `flags` 导致 Step 3 失效**：若 `exclusive_scan` 原地修改了 `flags` 数组，则 Step 3 不能再读 `flags[idx]`，要么保留单独的 `flags` 数组，要么直接比较 `if (pos[idx + 1] != pos[idx]) output[pos[idx]] = idx`（因为 `flags[idx] == 1` 当且仅当排他前缀和在 `idx` 到 `idx + 1` 处增加了 1，且可省去一份显存读写！）。
4. **圆渲染器（Circle Renderer）中的 Tile 级 Stream Compaction**：渲染器必须严格维持**绘制顺序（painter's algorithm / 不可交换的 Alpha 混合）**。如果按圆并行，像素写冲突无法保序；如果按像素并行遍历全部 $C$ 个圆，工作量爆炸。正确解法正是利用**每 $16\times 16$ 或 $32\times 32$ 屏幕 Tile 分配一个 Thread Block**：Block 内所有线程并行检测一批圆是否与当前 Tile 的包围盒相交（`circleInBoxConservative`），对 0/1 相交结果调用片上 `sharedMemExclusiveScan`（即 Lecture 08 Slide 23 的 `scan_block`！）完成**保序 Stream Compaction**，将与本 Tile 相交的圆索引压缩到紧凑共享内存列表中，随后所有像素线程只需按序遍历这极少数命中的圆即可实现数十倍加速！

</div>

---

## 六、现代数据并行系统生态映射

Lecture 08 末尾（Slide 51）指出了一个贯穿整个 AI 与大数据基础设施的底层共识：无论是单卡 GPU 编程库还是万卡分布式集群引擎，其核心算子层都收敛到同一套数据并行原语之上：

![现代并行与分布式系统中的数据并行生态全景：展示 CUDA Thrust 算法目录树（含 Gathering/Scattering、Stream Compaction、Segmented Prefix Sums 等）、JAX、Pandas 与 Apache Spark RDD 变换原语表（`map`、`filter`、`flatMap`、`groupByKey`、`reduceByKey`、`join` 等）](/assets/images/dataparallel_s51.png)

- **CUDA Thrust / CUB**：提供生产级 GPU 封装（`thrust::exclusive_scan`、`thrust::copy_if`、`thrust::reduce_by_key`、`cub::DeviceScan`），内部实现了基于 Decoupled Look-back 的单遍扫描（全局显存访存从 $4N$ 降至接近理论下界 $2N$）。
- **JAX / PyTorch**：`jax.vmap` 对应高阶 `map`，`jax.lax.associative_scan` 直接利用 Blelloch 并行前缀和加速线性循环神经网络（如 Mamba / S4 状态空间模型 SSM 的并行训练！）。
- **Apache Spark / Pandas**：将相同的 `map`、`filter`、`groupByKey`、`reduceByKey`、`sort` 语义扩展到分布式集群与内存分析引擎。

---

## 七、深度推导与自测思考题

{% details 思考题 1：定量对比 Hillis-Steele、Blelloch 与 P-核 CPU 分块 Scan 的 Work、Span 及 GPU Warp 指令发射效率 %}

**题目**：
1. 设 $N = 1024$，分别精确计算（不要只写大 $O$ 渐近记号）：
   - 串行 Scan 的加法次数；
   - Hillis-Steele 算法的总加法次数与跨度；
   - Blelloch 算法的总加法次数与跨度；
   - $P = 4$ 核共享内存 CPU 分块 Scan（假设 4 核先各自串行扫 $N/4$ 个元素，再对 4 个块和做串行扫描，最后后 3 个核将块基址加到各自区间）的总加法次数。
2. 当 $N = 32$ 且运行在单个 NVIDIA GPU Warp（32 宽 SIMT）上时，为什么 Blelloch 的实际执行时间反而慢于 Hillis-Steele？如果数组扩大到 $N = 1024$（32 个 Warp 组成的 Thread Block），应如何组合两者？

**详细解答**：

1. **精确操作次数对比（$N = 1024, \log_2 N = 10$）**：
   - **串行 Scan**：$W_{\text{seq}} = N - 1 = 1023$ 次加法，跨度 $D = 1023$。
   - **Hillis-Steele**：
     $$W_{\text{HS}} = N \log_2 N - (N - 1) = 1024 \times 10 - 1023 = 9217 \text{ 次加法}$$
     跨度 $D_{\text{HS}} = \log_2 1024 = 10$ 步。工作量是串行的 **$9.01\times$**。
   - **Blelloch**：
     $$W_{\text{Blelloch}} = 2(N - 1) = 2 \times 1023 = 2046 \text{ 次加法（外加 } 1023 \text{ 次交换）}$$
     跨度 $D_{\text{Blelloch}} = 2 \log_2 1024 = 20$ 步。工作量约为串行的 **$2.00\times$**。
   - **$P = 4$ 核 CPU 分块 Scan**（每核 $256$ 个元素）：
     - 阶段 1（4 核各自串行扫 256 元素）：$4 \times (256 - 1) = 1020$ 次加法；
     - 阶段 2（扫描 4 个块总和，算出后 3 块的基址）：$3 - 1 = 2$ 次加法（若计算全总和则为 3 次）；
     - 阶段 3（将基址加到后 3 块的全部元素上）：$3 \times 256 = 768$ 次加法；
     - 总计：$1020 + 2 + 768 = 1790$ 次加法（渐近为 $(2 - 1/P)N = 1.75N$），不仅比 Blelloch 少做约 256 次加法和全部交换操作，且全程保持极佳的 L1 Cache 连续流式访存局部性！

2. **Warp 级 SIMT 与 Block 级分层组合**：
   - 在单 Warp（$N=32$）内，SIMT 执行单元以 32 通道锁步发射指令，被屏蔽的空闲通道不节省任何 Warp 发射周期。Hillis-Steele 仅需 5 轮循环（每轮 1 次加法）；Blelloch 需要 5 轮上扫 + 5 轮下扫共 10 轮循环，且下扫包含额外的临时变量交换与更复杂的下标移位，导致总 Warp 指令发射数超过 Hillis-Steele 的 $2\times$。
   - 当 $N = 1024$（32 个 Warp）时，最佳实践即 Slide 23 的**异构两级 `scan_block`**：先让 32 个 Warp 各自用 Hillis-Steele（或 `__shfl_up_sync`）在 5 步内完成片上扫描；再由每个 Warp 的 lane 31 将块和写入 `smem[0..31]`，由 `warp 0` 再执行一次 5 步 Hillis-Steele 扫描得到 32 个 Warp 基址；最后 31 个 Warp 并行加上各自基址。全过程仅需 $5 + 5 + 1 = 11$ 个 Warp 步，既免去了 Blelloch 的复杂树索引与高阶 Bank Conflict，又只产生极少的跨 Warp `__syncthreads()` 同步！

{% enddetails %}

{% details 思考题 2：Shared Memory Bank Conflict 精确计算与 `CONFLICT_FREE_OFFSET` 验证 %}

**题目**：
假设某 GPU 的 Shared Memory 有 32 个 Bank（每 Bank 宽 4 字节），一个 Thread Block 内对 `int s_data[64]` 执行 Blelloch 上扫算法（32 个线程，线程号 `tid = 0..31`）。
1. 在上扫第 $d = 2$ 轮（步长 $s = 2^2 = 4$，活跃线程数为 $64 / 8 = 8$，即 `tid = 0..7`），每个活跃线程需要读取 `ai = 8 * tid + 3` 和 `bi = 8 * tid + 7` 两个元素。请分别计算在**未填充**与**使用 `n + (n >> 5)` 填充**两种情况下，8 个线程同时读取 `s_data[ai]` 时各自访问的 Bank 编号与 Bank Conflict 程度（$k$-way）。
2. 如果数组扩大到 `int s_data[512]`，在上扫第 $d = 3$ 轮（步长 $s = 8$，活跃线程 `tid = 0..31` 共一整条 Warp），读取 `ai = 16 * tid + 7` 时未填充会产生几路 Bank Conflict？应用 `n + (n >> 5)` 后会产生几路 Bank Conflict？请严格计算验证。

**详细解答**：

1. **`s_data[64]`，$d = 2$（`tid = 0..7`，`ai = 8 * tid + 3`）**：
   - **未填充时**：
     - 8 个线程的逻辑下标 `ai` 依次为：`3, 11, 19, 27, 35, 43, 51, 59`。
     - 对 32 取模得 Bank 编号：`3, 11, 19, 27, 3, 11, 19, 27`。
     - 可见 `(tid 0, tid 4)` 撞在 Bank 3，`(tid 1, tid 5)` 撞在 Bank 11，`(tid 2, tid 6)` 撞在 Bank 19，`(tid 3, tid 7)` 撞在 Bank 27 → **2-way Bank Conflict**！
   - **使用 `n' = n + (n >> 5)` 填充后**：
     - 对于 `tid = 0..3`，`ai < 32`，`ai >> 5 = 0`，物理下标不变，Bank 为：`3, 11, 19, 27`。
     - 对于 `tid = 4..7`，`32 <= ai < 64`，`ai >> 5 = 1`，物理下标加 1 变为 `36, 44, 52, 60`，对 32 取模得 Bank：`4, 12, 20, 28`。
     - 8 个线程的 Bank 编号为 `{3, 11, 19, 27, 4, 12, 20, 28}`，全部互异 → **0 冲突（1-way，完全无冲突）**！

2. **`s_data[512]`，$d = 3$（整条 Warp `tid = 0..31`，`ai = 16 * tid + 7`）**：
   - **未填充时**：
     - `ai mod 32 = (16 * tid + 7) mod 32`：当 `tid` 为偶数时恒为 Bank `7`（共 16 个线程），当 `tid` 为奇数时恒为 Bank `23`（共 16 个线程）。
     - 结果：严重的 **16-way Bank Conflict**（访存吞吐跌至 $1/16$）！
   - **使用 `n' = n + (n >> 5)` 填充后**：
     - 令 `tid = 2q + r`（其中 $q \in \{0, 1, \dots, 15\}$，$r \in \{0, 1\}$），则：
       $$\text{ai} = 16(2q + r) + 7 = 32q + (16r + 7)$$
     - 于是 $\lfloor \text{ai} / 32 \rfloor = q$，填充后的物理下标为：
       $$\text{ai}' = 32q + 16r + 7 + q = 33q + 16r + 7$$
     - 对 32 取模得物理 Bank 编号：
       $$\text{bank}(\text{tid}) = (q + 16r + 7) \bmod 32$$
     - 当 $r = 0$（16 个偶数线程），$q \in [0, 15]$ 精确遍历 Bank `{7, 8, ..., 22}`（共 16 个不同 Bank）；
     - 当 $r = 1$（16 个奇数线程），$q \in [0, 15]$ 精确遍历 Bank `{23, 24, ..., 31, 0, 1, ..., 6}`（其余 16 个不同 Bank）！
     - 32 个线程**精确一对一铺满全部 32 个 Bank** → **16-way 冲突直接降为 0 冲突（16× 共享内存读取加速）**！

{% enddetails %}

{% details 思考题 3：用数据并行原语追踪 `find_repeats` 与非空稀疏直方图的边界陷阱 %}

**题目**：
1. 给定输入数组 `A = [1, 2, 2, 1, 1, 1, 3, 5, 3, 3]`（$N = 10$），请完整追踪 CS149 Asst 3 中 `find_repeats` 的每一步数组状态（`flags`、`pos = exclusive_scan(flags)`、`output` 及最终返回值 `count`），并说明如何无需保存单独的 `flags` 数组就能在 Step 3 完成 `scatter`。
2. 回顾 Lecture 08 Slide 49 的数据并行直方图函数 `bin_sizes()`：为什么不能像粒子网格（Slide 46）那样仅通过 `cell_ends[prev_cell] = thread_index` 在一次遍历中直接得出每个桶的大小？若输入数据极度偏斜（例如 `NUM_BINS = 65536` 且所有数据都落在 Bin 0，其余 65535 个桶全为空），Slide 49 的 `while` 循环会出现什么性能问题？如何用 `scan` 思路将其优化为严格的 $O(\log B)$ 或 $O(1)$ 每线程？

**详细解答**：

1. **`find_repeats` 完整状态追踪（$N = 10$）**：
   - 索引 `i`：`0, 1, 2, 3, 4, 5, 6, 7, 8, 9`
   - 输入 `A`：`[1, 2, 2, 1, 1, 1, 3, 5, 3, 3]`
   - **Step 1（`flags[i] = (i < 9 && A[i] == A[i+1])`）**：
     - `i=1`: `2==2` → `1`；`i=3`: `1==1` → `1`；`i=4`: `1==1` → `1`；`i=8`: `3==3` → `1`；其余（含 `i=9`）为 `0`。
     - `flags` = `[0, 1, 0, 1, 1, 0, 0, 0, 1, 0]`（若用 Blelloch 需向上补齐到 `nextPow2(10) = 16`，索引 `10..15` 填 `0`）。
   - **Step 2（`pos = exclusive_scan(flags)`）**：
     - `pos` = `[0, 0, 1, 1, 2, 3, 3, 3, 3, 4]`（补齐区 `10..15` 均为 `4`）。
   - **Step 3（`scatter` 写出满足条件的索引）**：
     - 即使 `flags` 已被原地覆盖成 `pos`，只要对 $0 \le i < N - 1$ 判断 **`if (pos[i + 1] != pos[i])`**，即可等价还原 `flags[i] == 1`！
     - 检查 `pos[i+1] != pos[i]`：
       - `i=1`: `pos[2]=1 != pos[1]=0` → `output[0] = 1`
       - `i=3`: `pos[4]=2 != pos[3]=1` → `output[1] = 3`
       - `i=4`: `pos[5]=3 != pos[4]=2` → `output[2] = 4`
       - `i=8`: `pos[9]=4 != pos[8]=3` → `output[3] = 8`
     - 输出 `output = [1, 3, 4, 8]`。
   - **Step 4（返回总数）**：因为 `flags[N - 1]` 恒等于 `0`，总重复数直接为 `pos[N - 1] = pos[9] = 4`。

2. **直方图 `bin_sizes()` 的空桶退化与无循环优化**：
   - **为何 Slide 49 出现了 `while` 循环？** 因为 Slide 48 的 `find_starts` 只记录了每个非空桶的起点 `bin_starts[b]`，而没有记录终点 `bin_ends[b]`；当 Bin $b$ 后面紧跟连续 $k$ 个空桶（`bin_starts == -1`）时，线程 $b$ 必须顺序向后扫描 $k$ 步才能找到下一个非空桶的起点。
   - **极端偏斜下的性能灾难**：若 `NUM_BINS = 65536` 且所有数据都在 Bin 0，那么负责 Bin 0 的线程 0 将在 `while` 循环中串行空转 65,535 次，导致整个 Warp 0 与整场 Kernel 被这 1 个线程严重拖死！
   - **彻底消除 `while` 循环的 $O(1)$ 解法**：直接采用 Slide 46 粒子网格的**双数组 `bin_starts` + `bin_ends`** 策略（均初始化为 `0`），在 `find_starts_and_ends` 单个 Kernel 中同时写入起点和前一个桶的终点：
     ```cuda
     int cur = sorted_bin_ids[tid];
     if (tid == 0) bin_starts[cur] = 0;
     else {
         int prev = sorted_bin_ids[tid - 1];
         if (cur != prev) {
             bin_starts[cur] = tid;
             bin_ends[prev] = tid;
         }
     }
     if (tid == N - 1) bin_ends[cur] = N;
     ```
     随后每个桶只需 $O(1)$ 计算 `histogram_bins[b] = bin_ends[b] - bin_starts[b]`（空桶自然满足 `0 - 0 = 0`），彻底杜绝任何数据偏斜引发的长尾循环！

{% enddetails %}
