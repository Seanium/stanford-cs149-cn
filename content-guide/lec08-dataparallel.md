如果说 [Lecture 07（GPU 架构与 CUDA）](../lec07-gpuarch/) 揭示了现代 SIMT 硬件“为何必须依赖海量规则线程与高带宽利用率”的硅片物理定律，那么本讲（**Stanford CS149 Lecture 08: Data-Parallel Thinking**）则给出了将**不规则算法**与**高争用数据结构**映射到这类宽并行机器上的核心方法论。

本精学导读基于原版 51 页讲义深度重构，沿“核心脉络与序列思维范式 → 核心原语代数性质、Scan/Segmented Scan 精确数学推导与 GPU 多级代码剖析 → 不规则负载展平实战（CSR SpMV、粒子网格 5 种解法演进、直方图与 CS149 Asst 3） → 现代系统生态与高阶工程自测”四层展开，直通 [Asst 3（CUDA Scan、Find Repeats 与并行圆渲染器）](../lab-asst3/) 与 [WA2（CSR 数据并行扫描）](../written2/) 的全部实战细节。

---

## 一、核心脉络与直觉建立：从“调度工人”转向“变换序列”

### 1.1 第一性原理：为什么传统多核并发思维在 GPU 上会崩塌？

在多核 CPU 编程（[Lecture 04](../lec04-thoughtprocess/)–[Lecture 06](../lec06-perfopt2/)）中，工程师习惯采用**以执行者为中心**（worker-centric）的思维：显式划分任务、安排每个线程执行什么循环、用锁或原子操作保护共享数据结构。然而，当我们面对讲义 Slide 4 所展示的 **NVIDIA V100 GPU** 硬件几何时，这套思维会遭遇根本性失配：

- **算力规模**：80 个 SM 核、1.245 GHz 主频，共 $80 \times 4 \times 16 = 5{,}120$ 个 FP32 乘加单元（FMA ALU），峰值算力 $5{,}120 \times 2 \times 1.245\text{ GHz} \approx 12.7\text{ TFLOP/s}$；
- **并发吞吐需求**：全芯片最高同时驻留 $80 \times 64 = 5{,}120$ 条交错 Warp，即 **163,840 个并发 CUDA 线程**，才能充分隐藏访存与指令延迟；
- **存储带宽约束**：片上 6 MB 共享 L2 缓存，片外 16 GB HBM 显存带宽 **900 GB/s**，Roofline 脊点高达 $12.7\text{ TFLOP/s} \div 900\text{ GB/s} \approx 14.1\text{ FLOP/Byte}$。

在 16 万级 SIMT 线程的尺度下，传统 worker-centric 写法会触发三重崩溃：
1. **细粒度同步灾难**：数万线程争抢全局锁或少量热点桶的 `atomicAdd`，流水线瞬间退化为全局串行排队。
2. **不规则嵌套引发控制流发散**：图邻接表度数、稀疏矩阵每行非零元数量、粒子空间网格密度方差极大；若“每线程负责一个外层对象并顺序遍历内层变长列表”，同一 Warp 内 31 个通道将长期空转等待最长的那条长尾线程。
3. **动态调度开销不可承受**：GPU 缺乏 OS 级低延迟线程切换与复杂锁原语，动态分配细粒度不规则任务极易成为瓶颈。

### 1.2 数据并行思维的核心破局与知识图谱

**数据并行思维**（Data-Parallel Thinking，Slides 2, 5–7）要求工程师完成一次彻底的抽象跃迁：**不再描述“每个工人如何抢占和修改共享状态”，而是把算法表达为作用在扁平有序序列（`Sequence<T>`）上的一组无副作用高阶原语组合**。

与传统数组不同，序列（如 C++ `Sequence<T>`、Scala `List[T]`、Pandas DataFrame、PyTorch/JAX $N$-D Tensor、Haskell `seq T`）**禁止程序随意做随机原地修改**，而是强制通过一组受控的集体算子访问元素。由于这些原语在语义上暴露了清晰的数据依赖图（Slide 5），硬件专家得以提前为它们编写极致优化的并行实现。

```text
                    [ 不规则并行问题 / 细粒度写冲突问题 ]
                                      |
             =========================|=========================
             v                        v                        v
      核心规整原语层             嵌套展平与重排层           高阶集合原语层
   - map (纯函数逐元素)        - segmented scan          - filter / compact
   - fold / reduce (结合律)    - gather (间接读)         - sort / radix split
   - scan (前缀和)             - scatter (间接写)        - groupByKey / join
             |                        |                        |
             +------------------------+------------------------+
                                      v
         [ 工程落地：SpMV / 粒子网格 / 直方图 / Radix Sort / Asst 3 圆渲染 ]
                                      |
                                      v
      [ 核心权衡铁律：多遍规则带宽消耗  vs  消除控制发散与细粒度同步争用 ]
```

<div class="intuition-box" markdown="1">
<div class="box-label">核心直觉 · 数据并行思维的第一性权衡（Slide 2 & Slide 50）</div>

Slide 2 在提出“基于数据并行原语的程序可以在并行机上高效运行”时，特意加了一个醒目的星号脚注：**前提是你能避免受限于内存带宽**（*if you can avoid being bandwidth bound*）。

数据并行方案本质上是用**多遍规则内存扫描**（消耗更多全局显存带宽）与**额外中间数组空间**，换取两大收益：
1. **将不规则并行转化为规则并行**（消除 Warp Divergence 与长尾负载失衡）；
2. **将细粒度锁/原子同步转化为粗粒度 Kernel 屏障同步**（消除热点争用）。

因此，判断一个数据并行方案是否划算，核心在于核算**省下的发散与锁争用耗时**是否远大于**多遍扫描消耗的额外显存带宽时间**——在现代 GPU 上，算子融合（Kernel Fusion，见 [Lecture 13](../lec13-aiperfopt/)）正是为了压缩中间序列落盘、夺回带宽红利的关键补充。

</div>

---

## 二、关键机制、数学推导与代码剖析

### 2.1 基础原语的代数前提：`map`、`fold` 与结合律边界

#### 1. `map`：无副作用即任意重排自由（Slides 8–9）
`map :: (a -> b) -> seq a -> seq b`（C++ `std::transform`、JAX `vmap`）将一元纯函数 $f$ 独立作用到输入序列的每个元素上，输出等长序列。由于 $f$ **严格无副作用**（side-effect free），元素间零依赖，运行时系统可任意将序列切分为 $P$ 个子序列并行映射再拼接，结果严格等价于串行执行。

#### 2. `fold` 到 `fold_par`：结合律与幺半群条件（Slides 10–11）
经典的左折叠 `foldLeft :: b -> ((b, a) -> b) -> seq a -> b` 从初值 `init` 出发逐元素串行累积，看似存在严格的链式真依赖。要将其并行化为二叉树归约（`fold_par`），必须满足两个严格的代数条件：
- 若输入与累积类型不同（$f :: (b, a) \to b$），除逐元素函数 $f$ 外，还必须提供一个**满足结合律的二元合并器** `comb :: (b, b) -> b`，且初始种子 `id :: b` 必须同时是 $f$ 与 `comb` 的**单位元**（identity element）。
- 当 $a = b$ 且 $f :: (b, b) \to b$ 本身就是满足结合律的二元运算符（即构成幺半群 $(B, f, \text{id})$）时，`comb` 直接退化为 $f$，无需单独定义。

<div class="callout" markdown="1">

**常见工程误区（Pitfall）：浮点加法不满足严格结合律**
数学实数加法满足 $(x + y) + z = x + (y + z)$，但 IEEE 754 浮点数因有限尾数舍入**不满足严格结合律**。因此，对 `float` 执行并行 `fold` 或 `scan`（按树形重排括号）时，结果与串行从左到右累加之间可能出现末位精度（ULP）差异，甚至在极端大数吃小数场景下产生显著偏差；此外，减法、除法等非结合运算**绝对不能**直接套用 `fold_par` 或并行 `scan`。

</div>

---

### 2.2 并行 Scan（前缀和）：Work、Span 与算法异构性

给定序列 $A = [a_0, a_1, \dots, a_{N-1}]$ 与满足结合律且带单位元 $I$ 的运算符 $\oplus$（加法下 $I = 0$，设 $N = 2^m$，Slides 12–14）：
- **包含扫描**（Inclusive Scan）：$\text{out}[i] = a_0 \oplus a_1 \oplus \dots \oplus a_i$
- **排他扫描**（Exclusive Scan）：$\text{out}[0] = I,\quad \text{out}[i] = a_0 \oplus a_1 \oplus \dots \oplus a_{i-1}\ (i \ge 1)$

在并行算法理论中，我们使用两个核心指标度量算法质量：
- **Work**（总工作量 $W$）：所有处理器执行的基本操作总数。若 $W(N) = \Theta(W_{\text{seq}}(N))$，则称算法**工作高效**（Work-Efficient）。
- **Span / Depth**（关键路径跨度 $D$）：无限多处理器下的最长串行依赖链长度。

由 **Brent 定理**，在 $P$ 个处理器上执行该算法的理论耗时满足：

$$T_P \le \frac{W}{P} + D$$

该不等式揭示了一个关键事实：当 $P \ll N$（现实硬件常态）时，$W/P$ 项占主导——**如果算法不是工作高效的，即使跨度很短，在固定算力/带宽的真实机器上也会因总工作量暴涨而比串行更慢**。

#### 2.2.1 Hillis-Steele 包含扫描的精确复杂度（Slide 15）

Hillis-Steele 算法共执行 $\log_2 N$ 轮；第 $d$ 轮（$d = 0, 1, \dots, \log_2 N - 1$）所有下标 $i \ge 2^d$ 的位置同时计算 $x^{(d+1)}[i] = x^{(d)}[i - 2^d] \oplus x^{(d)}[i]$。精确求和可得：

$$W_{\text{HS}}(N) = \sum_{d=0}^{\log_2 N - 1} \left(N - 2^d\right) = N\log_2 N - (N - 1) = \Theta(N \log N)$$

$$D_{\text{HS}}(N) = \log_2 N = \Theta(\log N)$$

串行扫描仅需 $W_{\text{seq}}(N) = N - 1$ 次加法。当 $N = 2^{20}$（约 100 万）时，Hillis-Steele 需做约 $19N$ 次加法，工作量膨胀近 **19 倍**，属于典型的工作低效算法。

#### 2.2.2 Blelloch 工作高效排他扫描的精确推导与不变式证明（Slides 16–17）

为了把总工作量压回 $O(N)$，Blelloch 算法借助平衡二叉树将计算拆为**上扫**（Up-Sweep / 归约）与**下扫**（Down-Sweep / 分发）两个镜像阶段：

![Slide 16：工作高效并行排他扫描（Blelloch 算法，$O(N)$ 工作量）在 16 个元素上的完整数据流图。上半部分为上扫阶段，步长按 $1, 2, 4, 8$ 倍增（红色实线箭头）逐层归约出子树部分和；中间虚线处将末端根元素清零；下半部分为下扫阶段，父节点值沿红色虚线箭头直传左子节点，同时将原左子节点部分和与父节点值相加（红色实线箭头）写入右子节点，最终原地生成全部 16 个排他前缀和](/assets/images/dataparallel_s16.png)

**核心伪代码与精确常量核算（Slide 17）**：

```cpp
// Up-Sweep (归约阶段): d = 0 .. log2(n) - 1
for (int d = 0; d < log2_n; d++) {
    int stride = 1 << (d + 1);
    int half   = 1 << d;
    forall (int k = 0; k < n; k += stride) { // 并行执行 n / 2^(d+1) 次
        a[k + stride - 1] = a[k + half - 1] + a[k + stride - 1];
    }
}

// 根节点清零（若分块扫描需要总和，必须在此之前保存 total = a[n - 1]）
a[n - 1] = 0;

// Down-Sweep (分发阶段): d = log2(n) - 1 .. 0
for (int d = log2_n - 1; d >= 0; d--) {
    int stride = 1 << (d + 1);
    int half   = 1 << d;
    forall (int k = 0; k < n; k += stride) { // 并行执行 n / 2^(d+1) 次
        int tmp           = a[k + half - 1];
        a[k + half - 1]   = a[k + stride - 1];       // 左传：直接继承父节点左侧和
        a[k + stride - 1] = tmp + a[k + stride - 1]; // 右传：父节点左侧和 + 原左子树和
    }
}
```

回答 Slide 17 留下的三个尖锐追问（*Work constant? Span constant? Locality?*）：
1. **Work 精确常量**：上扫执行 $\sum_{d=0}^{\log_2 N - 1} \frac{N}{2^{d+1}} = N - 1$ 次加法；下扫同样执行 $N - 1$ 次加法（外加 $N - 1$ 次数据交换）。总计 $W_{\text{Blelloch}}(N) = 2(N - 1)$ 次加法——渐近 $O(N)$，但相比串行扫描多付出了 **$2\times$ 算术常量**与额外交换。
2. **Span 精确常量**：上扫 $\log_2 N$ 步 + 下扫 $\log_2 N$ 步，总计 $D_{\text{Blelloch}}(N) = 2\log_2 N$——关键路径步数是 Hillis-Steele 的 **$2\times$**。
3. **Locality 隐患**：随着层数 $d$ 增大，访存步长按 $2^{d+1}$ 指数扩张，既破坏 CPU 缓存行空间局部性，又会在 GPU Shared Memory 中引爆灾难级的 2 的幂次 **Bank Conflict**（见 2.3 节）。

**数学归纳不变式（为什么下扫必然输出精确排他前缀和？）**：
上扫结束后，每个树节点保存其**所辖区间内所有元素之和**。下扫开始前，根节点 `a[N-1]` 被置为 $0$，语义上恰为“整个数组左侧全部元素之和”。假设下扫至某层时，父节点已正确持有**其所辖区间严格左侧所有元素之和** $S_{\text{left}}$：
- **左子区间**严格左侧的元素集合与父区间完全一致，故直接将 $S_{\text{left}}$ 写入左子节点；
- **右子区间**严格左侧的元素等于“父区间左侧元素”并上“整个左子区间”，而左子节点此刻恰好保留着上扫算出的左子区间总和 `tmp`，故写入右子节点的值 `tmp + S_left` 精确保持不变式。

归纳至叶节点层（$d = 0$），每个元素位置便精确存有其左侧所有元素的和！

#### 8 元素 Blelloch 原地逐拍追踪表

以 $A = [3, 1, 7, 0, 4, 1, 6, 3]$（总和 25）为例，完整追踪每一拍数组演变（加粗数值表示本拍写入位置）：

| 阶段 / 步数 | 活跃索引对 `(left, right)` | `a[0]` | `a[1]` | `a[2]` | `a[3]` | `a[4]` | `a[5]` | `a[6]` | `a[7]` | 说明 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **初始输入** | — | 3 | 1 | 7 | 0 | 4 | 1 | 6 | 3 | 原始序列 |
| **Up $d=0$** | `(0,1),(2,3),(4,5),(6,7)` | 3 | **4** | 7 | **7** | 4 | **5** | 6 | **9** | 4 次相邻加法 |
| **Up $d=1$** | `(1,3),(5,7)` | 3 | 4 | 7 | **11** | 4 | 5 | 6 | **14** | 2 次步长 2 加法 |
| **Up $d=2$** | `(3,7)` | 3 | 4 | 7 | 11 | 4 | 5 | 6 | **25** | 1 次加法得全和 25 |
| **Root 清零** | `a[7] = 0` | 3 | 4 | 7 | 11 | 4 | 5 | 6 | **0** | 根置单位元 0 |
| **Down $d=2$** | `(3,7)` | 3 | 4 | 7 | **0** | 4 | 5 | 6 | **11** | 左得 `0`，右得 `11+0=11` |
| **Down $d=1$** | `(1,3),(5,7)` | 3 | **0** | 7 | **4** | 4 | **11** | 6 | **16** | 两对同步左传 + 右加 |
| **Down $d=0$** | `(0,1),(2,3),(4,5),(6,7)` | **0** | **3** | **4** | **11** | **11** | **15** | **16** | **22** | 精确排他前缀和就位 |

---

#### 2.2.3 算法异构性：为什么少核 CPU 不用 Blelloch、而 GPU Warp 内反而用 Hillis-Steele？

Lecture 08 最深刻的系统洞见之一在于 Slides 18–25 揭示的**算法异构性**（Heterogeneity in Algorithm）：**最优算法不是由纯粹的渐近复杂度决定的，而是由目标硬件层级的并行宽度、同步代价与局部性决定的**。

1. **少核共享内存 CPU 场景（Slides 18–19）**：
   如果只有 2 个 CPU 核心，直接跑 Blelloch 树不仅要做 $2N$ 次加法，还会引入极差的跨步缓存局部性与多次跨核屏障同步。更优解法是**分块顺序扫描**：
   - 阶段 1：P1 连续顺序扫描 `[0..N/2-1]`，P2 连续顺序扫描 `[N/2..N-1]`（完全连续流式访存，L1 预取全中）；
   - 阶段 2：取出 P1 的总和 `base = a_{0..N/2-1}`，由 P1 和 P2 并行将其加到后半段 `[N/2..N-1]` 上。
   - **量化收益**：总工作量常数从 Blelloch 的 $2N$ 骤降至 **$1.5N$**（推广至 $P$ 核为 $(2 - 1/P)N$），且全局仅需 1–2 次粗粒度屏障！（注：Slide 19 提醒，在大型 NUMA 机器上 P1 去加后半段可能触发远端跨节点访存，需结合局部性权衡是否全由 P2 自行累加。）

2. **GPU 32 宽 Warp 内部（Slides 20–21）——Hillis-Steele 的反直觉逆袭**：

![Slide 20：CUDA Warp 级 32 宽 SIMD 排他扫描（`scan_warp`）代码与 Hillis-Steele 步长倍增数据流图。32 个线程在 5 轮循环（$2^5=32$）中按 `shift = 1, 2, 4, 8, 16` 读取 `ptr[idx - shift]` 并与自身值相加，通过成对 `__syncwarp()` 消除共享内存读写竞争，最终返回 `(lane > 0) ? ptr[idx-1] : 0` 作为排他扫描结果，同时 `ptr[]` 中保留包含扫描结果](/assets/images/dataparallel_s20.png)

为什么在 32 个线程组成的单个 GPU Warp 内部，总工作量 $O(N \log N)$ 的 Hillis-Steele 反而完胜工作高效 $O(N)$ 的 Blelloch？
- **物理根因（SIMT 锁步发射）**：GPU Warp 的 32 条通道共享同一个指令发射槽位。即便某轮只有 1 个或 2 个线程活跃，其余被 Predication 掩码屏蔽的通道依然占用完全相同的发射周期——**省下的算术工作量无法换回任何时钟周期**！
- **指令数对比**：Hillis-Steele 只需 $\log_2 32 = 5$ 轮迭代（每轮 1 次加法）；Blelloch 必须跑完 5 轮上扫 + 5 轮下扫共 **10 轮迭代**，且下扫还多出 `tmp` 交换与分支索引计算，实际发射的 Warp 指令数超过 Hillis-Steele 的 **$2\times$**！
- **代码细节剖析（Slide 20 双 `__syncwarp()` 的必要性）**：仔细看 `scan_warp` 循环体：
  ```cuda
  int tmp1 = ptr[idx - shift];
  int tmp2 = ptr[idx];
  __syncwarp();              // 屏障 1：确保所有通道读完旧值，防止 WAR 竞争
  ptr[idx] = tmp1 + tmp2;
  __syncwarp();              // 屏障 2：确保所有通道写完新值，防止下一轮 RAW 竞争
  ```
  从 Volta 架构引入独立线程调度（Independent Thread Scheduling）后，不能再假设 Warp 内线程隐式锁步同步，这两条 `__syncwarp()` 是保证原地读写零数据竞争的硬性要求。*现代工程进阶*：在现代 NVIDIA GPU 上，甚至可以直接用寄存器级 Warp Shuffle 指令 `__shfl_up_sync(0xffffffff, val, shift)` 完成 5 轮 Hillis-Steele 扫描，完全绕开 Shared Memory 读写！

| 硬件层级 / 算法 | 精确加法工作量 $W(N)$ | 关键路径跨度 $D(N)$ | 访存局部性 | 适用场景与胜出原因 |
| :--- | :--- | :--- | :--- | :--- |
| **串行 Scan** | $N - 1$ | $N - 1$ | 极佳（顺序流） | 单核基准 / 多核 CPU 块内子任务 |
| **$P$-核 CPU 分块 Scan** | $(2 - \frac{1}{P})N - 1$ | $\approx \frac{2N}{P} + P$ | 极佳（连续块） | 少核共享内存 CPU（常量低至 $1.5N$，同步极少） |
| **Hillis-Steele** | $N\log_2 N - N + 1$ | $\log_2 N$ | 连续 / 寄存器 | **GPU 32 宽 Warp 内**（仅 5 轮，发射周期最少） |
| **Blelloch** | $2(N - 1)$（+ $N-1$ 交换） | $2\log_2 N$ | 跨步 $2^d$（需去冲突） | 大规模 $N$ 理论最优 / 单 Block 无冲突共享内存扫描 |

---

### 2.3 GPU 多级分层 Scan 与 Shared Memory Bank Conflict 消除

#### 2.3.1 Thread Block 两级扫描与隐藏竞态陷阱（Slides 22–23）

当数组扩展至单 Block 规模（如 128 或 1024 元素，由多个 Warp 协作完成），Slide 23 给出了经典的异构两级 `scan_block`：先由每个 Warp 并行做 32 宽 `scan_warp`（返回值 `val` 是 Warp 内排他前缀和，同时 `ptr[idx]` 留下包含前缀和），再将每个 Warp 的总和（`lane == 31` 处的 `ptr[idx]`）收集起来交给 Warp 0 扫出各 Warp 的全局基址，最后其余 Warp 并行加上对应基址。

```cuda
// 基于 Slide 23 的工程修正版 scan_block（假设 blockDim.x <= 1024，且 ptr 位于 Shared Memory）
__device__ void scan_block_safe(int* ptr, const unsigned int idx) {
    const unsigned int lane    = idx & 31;   // Warp 内通道号 0..31
    const unsigned int warp_id = idx >> 5;   // Block 内 Warp 号 0..31

    // Step 1: 每个 Warp 在 ptr[] 内独立完成 32 元素扫描
    // val 为本元素在 Warp 内的排他前缀和；ptr[idx] 为包含前缀和
    int val = scan_warp(ptr, idx);
    int warp_sum = ptr[idx];                 // 暂存本通道包含和（lane 31 即整条 Warp 总和）
    __syncthreads();                         // 关键修复：防止快 Warp 提前覆写慢 Warp 尚未读完的 ptr[0..31]！

    // Step 2: 每个 Warp 的最后一条通道将本 Warp 总和写入共享内存前部
    if (lane == 31) ptr[warp_id] = warp_sum;
    __syncthreads();

    // Step 3: 仅由 Warp 0 对最多 32 个 Warp 总和执行一次 scan_warp，得到各 Warp 基址
    if (warp_id == 0) scan_warp(ptr, idx);
    __syncthreads();

    // Step 4: Warp 1..31 将前面所有 Warp 的总和（ptr[warp_id - 1]）加到本元素排他和上
    if (warp_id > 0) val += ptr[warp_id - 1];
    __syncthreads();
    ptr[idx] = val;
}
```

<div class="callout" markdown="1">

**代码审读陷阱（Slide 23 简化伪代码的真实硬件 Race）**：
对比原版 Slide 23，注意上面代码中 **Step 1 与 Step 2 之间新增的 `__syncthreads()`**。在真实 GPU 上，同一 Block 内不同 Warp 的执行进度相互独立：若 Warp 1 先于 Warp 0 跑完 `scan_warp` 并立刻执行 `ptr[1] = ptr[63]`，就会直接冲掉 Warp 0 正在读取的 `ptr[1]`，导致间歇性算错！工程实践中，要么在 Step 2 前插入 `__syncthreads()`（并将 `ptr[idx]` 先存进寄存器 `warp_sum`），要么为 Warp 总和单独声明一块 `__shared__ int warp_sums[32]` 缓冲区。

</div>

#### 2.3.2 百万级跨 Block 三阶段 Scan 与 Roofline 带宽账本（Slide 24）

CUDA **不支持跨 Thread Block 的全局屏障同步**；处理百万级（$N \gg 1024$）数组时，必须依靠**跨 Kernel 启动作为全局屏障**，构成三阶段递归分层架构（Scan-Then-Propagate）：

```text
输入 A[0 .. N-1] (按每 Block B 个元素划分为 M = ceil(N / B) 个块)
  │
  ▼  [Kernel 1: block_scan]      ── 各 Block 在 SMEM 完成局部排他扫描
  ├──► partial_out[0 .. N-1]     (写 HBM: N 个 int)
  └──► block_sums[0 .. M-1]      (写 HBM: M 个 int)
          │
          ▼  [Kernel 2: scan(block_sums)]  ── 若 M <= B 单块扫完；若 M > B 则递归调用三阶段！
          └──► block_offsets[0 .. M-1]
                  │
  ┌───────────────┘
  ▼  [Kernel 3: add_offsets]     ── 块 b 内每线程执行 out[i] = partial_out[i] + block_offsets[b]
输出全局排他前缀和 out[0 .. N-1]
```

**Roofline 定量核算**：对 32-bit `int` 数组执行上述三阶段全局 Scan（忽略微小的 $O(N/B)$ 块和数组），HBM 访存账本如下：
- Kernel 1 读入 $N$ + 写出 $N$ $= 8N\text{ Bytes}$；
- Kernel 3 读入 $N$ + 写出 $N$ $= 8N\text{ Bytes}$；
- 全局总访存量 $\approx 16N\text{ Bytes}$，有效整数算术操作仅 $\approx 2.5N$ 次，算术强度为：

$$\text{AI}_{\text{scan}} \approx \frac{2.5 N\text{ ops}}{16 N\text{ Bytes}} \approx 0.156\text{ ops/Byte}$$

对比 V100 约 $14.1\text{ FLOP/Byte}$ 的 Roofline 拐点，Scan 算术强度低了近 **90 倍**，100% 锁死在显存带宽墙上！因此，生产级 GPU 库（如 NVIDIA CUB / Thrust 的 `DeviceScan`）进一步发展出**单遍解耦回看扫描**（Single-Pass Decoupled Look-Back Scan），让后继 Block 通过全局状态标志动态查询前驱块的累计前缀，直接砍掉 Kernel 3，将全局访存量从 $16N\text{ Bytes}$ 逼近物理理论下限 $8N\text{ Bytes}$（1 读 + 1 写，提速近 $2\times$）。

#### 2.3.3 片上 Blelloch 的 Shared Memory Bank Conflict 数学推导与无冲突填充

如果在单个 Thread Block 的片上 Shared Memory 中实现经典的 Blelloch 上扫/下扫（每线程处理 2 个元素，共 $2T$ 个 4 字节 `int` 存入 `s_data[]`），跨步访问会触发严重的微架构瓶颈：

NVIDIA GPU 的 Shared Memory 划分为 **32 个独立的 4 字节宽存储体（Banks）**，映射关系为 $\text{bank}(i) = i \bmod 32$。同一 Warp 内若有 $k$ 个线程同时访问**同一 Bank 的不同字地址**，硬件被迫将其串行重放 $k$ 次（$k$-way bank conflict）。

在 Blelloch 上扫第 $d$ 轮（步长 $s = 2^d$），线程 $t \in [0, 31]$ 访问的索引形如 $i(t) = 2s \cdot t + (s - 1)$，相邻线程跨步为 $\Delta = 2^{d+1}$。在 32 个 Bank 上，冲突度精确等于 $\gcd(\Delta, 32)$：
- $d = 0$（$\Delta = 2$）：**2-way conflict**；
- $d = 1$（$\Delta = 4$）：**4-way conflict**；
- $d = 2$（$\Delta = 8$）：**8-way conflict**；
- $d = 3$（$\Delta = 16$）：**16-way conflict**；
- $d = 4$（$\Delta = 32$）：**32-way conflict**（整条 Warp 完全串行化！）。

**零冲突填充宏（Padding Trick）**：每 32 个逻辑元素后插入 1 个 4 字节填充槽，将逻辑下标 $n$ 映射为物理下标 $n' = n + \lfloor n / 32 \rfloor$：

```cuda
#define LOG_NUM_BANKS 5
#define CONFLICT_FREE_OFFSET(n) ((n) >> LOG_NUM_BANKS)
// 当单块数组长度 > 1024 (32^2) 时使用二级补偿，避免累计偏移满 32 后再次重合：
// #define CONFLICT_FREE_OFFSET(n) (((n) >> 5) + ((n) >> 10))
```

**数论验证**：任意两个原逻辑间距为 $32$ 的元素 $n$ 与 $n + 32$，映射后的物理间距变为：

$$(n + 32) + \left\lfloor \frac{n + 32}{32} \right\rfloor - \left(n + \left\lfloor \frac{n}{32} \right\rfloor\right) = 33 \equiv 1 \pmod{32}$$

由于 $\gcd(33, 32) = 1$，原本 $d = 4$ 时全部撞死在同一个 Bank 上的 32 个线程，填充后精确遍历模 32 的完整剩余系——以区区 **$1/32 \approx 3.1\%$ 的额外片上空间代价**，将 32-way Bank Conflict 彻底清零！

---

### 2.4 分段扫描（Segmented Scan）：展平不规则嵌套结构的通用引擎

真实并行计算中，最棘手的数据结构往往是**变长序列的序列**（ragged nested sequences，Slide 27）：图顶点的邻接边表、粒子周围半径 $R$ 内的邻居列表、文档集合中每篇文档的词列表。它们天然具备内外两层并行度，但内层长度极度不均。

**分段扫描**（Slides 28–30）通过**起始标志位**（start-flag）将二维不规则嵌套数组压缩为两个等长的一维扁平数组：例如 `A = [[1, 2, 3], [4, 5, 6, 7, 8]]` 表示为：
- `flag = [1, 0, 0, 1, 0, 0, 0, 0]`
- `data = [1, 2, 3, 4, 5, 6, 7, 8]`

#### 代数本质：把分段扫描归约为普通扫描

为每个元素构造二元组 $(v_i, f_i)$（$f_i \in \{0, 1\}$），定义组合运算符 $\otimes$：

$$(v_1, f_1) \otimes (v_2, f_2) = \Big(\, f_2 = 1 \text{ ? } v_2 : (v_1 \oplus v_2),\quad f_1 \lor f_2 \,\Big)$$

**结合律严格验证**：对任意三个二元组 $(v_1, f_1), (v_2, f_2), (v_3, f_3)$：
- 标志分量 $(f_1 \lor f_2) \lor f_3 = f_1 \lor (f_2 \lor f_3)$ 显然结合；
- 数值分量按 $(f_2, f_3)$ 穷举四种情况：
  - 若 $f_3 = 1$：左右结合均直接截断输出 $v_3$；
  - 若 $f_3 = 0, f_2 = 1$：左结合得 $v_2 \oplus v_3$，右结合得 $(v_1, f_1) \otimes (v_2 \oplus v_3, 1) = v_2 \oplus v_3$；
  - 若 $f_3 = 0, f_2 = 0$：左结合得 $(v_1 \oplus v_2) \oplus v_3$，右结合得 $v_1 \oplus (v_2 \oplus v_3)$，由 $\oplus$ 结合律保证相等！

只要 $\oplus$ 满足结合律，$\otimes$ 就严格满足结合律——这意味着**分段扫描与普通扫描拥有完全相同的 $O(N)$ Work 与 $O(\log N)$ Span**，可直接复用所有分层硬件扫描框架！

#### Work-Efficient 原地分段扫描追踪与三分支下扫（Slides 29–30）

![Slide 30：16 元素工作高效排他分段扫描的完整追踪图。四个段起点位于索引 0、5、8、10（灰色阴影列及红色 1 标志）。上扫阶段右子节点若携带标志 1 则阻断跨段相加（蓝色垂直箭头）并将标志向上传播；下扫阶段在段起点处强制写回蓝色 0，最终原地输出四个独立子段的排他前缀和 `[0, a0, a0-1, a0-2, a0-3 | 0, a5, a5-6 | 0, a8 | 0, a10, a10-11, a10-12, a10-13, a10-14]`](/assets/images/dataparallel_s30.png)

观察 Slide 29 的原地 Blelloch 分段扫描下扫核心逻辑，必须吃透为何要**同时保留原始标志 `flag_original` 与上扫传播后的标志 `flag`**：

```cpp
// Slide 29 Down-Sweep 核心三分支（d = log2(n)-1 down to 0）
int tmp = data[k + half - 1];
data[k + half - 1] = data[k + stride - 1];          // 左子节点直接继承父节点左侧前缀

if (flag_original[k + half] == 1) {                 // 分支 1：右子树最左端本身就是新段起点
    data[k + stride - 1] = 0;                       // -> 右子树左侧前缀强制截断归零（图中蓝色 0）
} else if (flag[k + half - 1] == 1) {               // 分支 2：左子树内部包含段起点，右子树承接该新段
    data[k + stride - 1] = tmp;                     // -> 丢弃旧段父节点值，直接继承左子树内新段局部和 tmp
} else {                                            // 分支 3：左右子树同属一个连续段
    data[k + stride - 1] = tmp + data[k + stride - 1];
}
flag[k + half - 1] = 0;                             // 清除已消费的传播标志
```

这三个分支构成了分段扫描最易写错的边界：漏掉 `flag_original[k + half] == 1` 会导致新段第一个元素错误继承前一段的累加和；漏掉 `flag[k + half - 1] == 1` 则会让旧段的父节点前缀穿透段边界污染后续分段。

---

### 2.5 Gather / Scatter 与四大不规则负载的展平流水线

#### 硬件层面的 `gather` 与 `scatter`（Slides 32–34）
- **`gather(index, input, output)`**：`output[i] = input[index[i]]`（多对一或一对一间接读取，无写冲突）。Intel 从 2013 年 AVX2 起提供硬件向量 `vpgatherdd` 指令，GPU 硬件原生支持。
- **`scatter(index, input, output)`**：`output[index[i]] = input[i]`（间接写入，若 `index` 有重复值则存在写竞争）。AVX2 **不支持** SIMD scatter（只能退化为标量循环），直到 AVX-512 才补齐硬件 scatter 指令；GPU 原生支持。
- **性能铁律**：即便有硬件指令支持，非连续的 gather/scatter 依然比连续向量 load/store 昂贵得多（触发多次独立 Cache Line 事务与非合并显存访问）。

#### 实战 1：CSR 稀疏矩阵向量乘 SpMV（Slides 35–36）
对于 CSR（Compressed Sparse Row）存储的稀疏矩阵，若每行分配一个线程，行长不均会造成严重 Warp Divergence。Slide 36 用 5 个规则数据并行原语将其彻底展平（以讲义 4×4 矩阵为例：`values = [[3,1], [2], [4], [2,6,8]]`, `cols = [[0,2], [1], [2], [1,2,3]]`, `row_starts = [0, 2, 3, 4]`）：

1. **`gather`**：按列号抓取向量元素 `gathered[i] = x[cols[i]]` $\to [x_0, x_2, x_1, x_2, x_1, x_2, x_3]$；
2. **`map`**：对全部非零元做规则逐元素乘法 `products[i] = values[i] * gathered[i]` $\to [3x_0, x_2, 2x_1, 4x_2, 2x_1, 6x_2, 8x_3]$；
3. **构造段首标志**：由 `row_starts` 生成 `flags = [1, 0, 1, 1, 1, 0, 0]`；
4. **`inclusive_segmented_scan(+)`**：跨全量非零元规则求每行前缀和 $\to [3x_0, \mathbf{3x_0+x_2}, \mathbf{2x_1}, \mathbf{4x_2}, 2x_1, 2x_1+6x_2, \mathbf{2x_1+6x_2+8x_3}]$；
5. **提取段尾**：取每段最后一个元素（即下一个段起点前一位及末尾元素），得到结果向量 $y$！

#### 实战 2：将冲突型 `scatterOp`（如 `atomicAdd`）彻底无锁化（Slides 37–38）
当需要并行执行 `output[index[i]] = atomicOp(output[index[i]], input[i])` 且 `index` 中存在大量重复热点下标时（如 `index = [1, 1, 0, 2, 0, 0]`）：
- **特例（无重复置换，Slide 37）**：`scatter` 直接等价于按 `index` 排序 `input`。
- **通用冲突场景（Slide 38）**：
  1. **`sort_by_key`**：按目标下标排序键值对 $\to$ 排序后 `index = [0, 0, 0, 1, 1, 2]`，`val = [in[2], in[4], in[5], in[0], in[1], in[3]]`；
  2. **相邻比较生成段起点**：`starts[i] = (i == 0 || sorted_idx[i] != sorted_idx[i-1])` $\to [1, 0, 0, 1, 0, 1]$；
  3. **`segmented_scan(op)`** + 取每段尾元素无冲突写出到 `output[sorted_idx[tail]]`！所有细粒度原子争用被彻底转化为排序 + 分段扫描。

#### 实战 3：100 万粒子构建 16 单元均匀网格——5 种并行方案演进（Slides 40–46）
为加速半径 $R$ 内的 N-body 邻近粒子查询，需要将 100 万个二维粒子放入 16 个网格单元（构建二维变长列表数组），运行在 80 SM（每 SM 最多 2048 线程）的 V100 上。讲义对比了 5 种架构演进，堪称并行设计决策树范本：

| 方案 | 思路 | 并发度 | 同步 / 锁争用 | 工作量与访存代价 | 工程诊断 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **方案 1** | 按粒子并行 + 1 把全局锁 | 100 万（极高） | 极度灾难（全芯片排队） | $O(N)$ | 彻底串行化，完全不可用 |
| **方案 2** | 按粒子并行 + 每格 1 把锁（16 把锁） | 100 万（极高） | 均匀分布下仅降 $16\times$，仍有上万线程抢单锁 | $O(N)$ | 面对 16 万并发线程依然惨烈，粒子聚集时更崩 |
| **方案 3** | 按单元并行（16 任务各自扫全量粒子） | 仅 16（严重不足） | 零同步 | **$16N$（工作低效 $16\times$）** | 80 个 SM 大量闲置且重复算 16 遍 |
| **方案 4** | **私有化（Privatization）**：每 Block 建局部网格再全局合并 | 高（$\ge 80$ Block） | 锁争用降为 Block 内共享内存级 | 需额外全局合并开销 + $N_{\text{blocks}}\times$ 内存占用 | 经典折中，当网格单元数极多时 SMEM 装不下 |
| **方案 5** | **数据并行**：`map(cell)` $\to$ `sort_by_key` $\to$ 相邻比较找 `starts/ends` | 全程 100 万规则并行 | **零细粒度锁**（仅 Kernel 间粗同步） | 增加 1 次全局排序 + 多遍显存读写 | **宽 SIMT 硬件最优通解**（前提是能承受排序带宽） |

**方案 5 追踪（Slide 46 6 粒子示例）**：
- 输入粒子 `pid = [0, 1, 2, 3, 4, 5]`；
- **Step 1 (`map`)**：算出所属网格 `grid_cell = [9, 6, 6, 4, 6, 4]`；
- **Step 2 (`sort_by_key`)**：按网格号排序键值对 $\to$ `grid_cell = [4, 4, 6, 6, 6, 9]`，`pid = [3, 5, 1, 2, 4, 0]`；
- **Step 3 (相邻差分写边界)**：每个线程处理一个下标 `tid`，在跳变边界写入左闭右开区间 `[cell_starts[c], cell_ends[c])` $\to$ 单元 4 为 `[0, 2)`、单元 6 为 `[2, 5)`、单元 9 为 `[5, 6)`！空单元保持初始 `0, 0`，区间长度为 0。

#### 实战 4：仅用 `map` + `sort` 构造并行直方图与空桶退化陷阱（Slides 47–49）
Slide 48–49 沿用完全相同的思路实现并行直方图：`compute_bin` (`map`) $\to$ `sort(bin_ids)` $\to$ `find_starts` $\to$ `bin_sizes`。但仔细审查 Slide 49 的 `bin_sizes` 会发现一个极其隐蔽的**长尾发散陷阱**：
- 因为 `find_starts` 只写了 `bin_starts[b]`（初始化为 `-1`）而没写 `bin_ends[b]`，计算第 `b` 个桶大小时被迫写了一个 `while (next_idx < num_bins && bin_starts[next_idx] == -1) next_idx++;` 向后搜寻下一个非空桶。
- 若数据极度偏斜（例如 `NUM_BINS = 65536` 而所有元素全落入 Bin 0），线程 0 将在 `while` 循环里串行空转 65,535 步！
- **无循环 $O(1)$ 修复**：直接复刻方案 5（Slide 46）的双数组 `bin_starts` + `bin_ends`（全初始化为 `0`），在相邻差分时同时记下 `bin_starts[cur] = tid` 与 `bin_ends[prev] = tid`，末尾置 `bin_ends[last] = N`，随后每个桶只需 $O(1)$ 计算 `bin_ends[b] - bin_starts[b]`，彻底杜绝空桶退化！

---

### 2.6 直通 CS149 Asst 3：Stream Compaction、`find_repeats` 与并行圆渲染器

**Stream Compaction**（流压缩 / `filter`，Slide 39）是 GPU 编程中使用频率最高的数据并行模式，也是 [Asst 3](../lab-asst3/) 的全部核心引擎。它由标准三步组成：
1. **`map`**：生成 0/1 保留标志 `flags[i] = pred(in[i]) ? 1 : 0`；
2. **`exclusive_scan`**：计算密集目标下标 `pos = exclusive_scan(flags)`；
3. **条件 `scatter`**：`if (flags[i]) out[pos[i]] = in[i]`，输出元素总数 `count = pos[N-1] + flags[N-1]`。

*(延伸：将同样的 1 次 `exclusive_scan` 推广，即可实现无锁稳定的 **1-bit Radix Sort Split**——设零位标志 `e[i] = 1 - b[i]`，`f = exclusive_scan(e)`，`totalFalses = f[N-1] + e[N-1]`，则 `b[i] == 0` 的元素去 `f[i]`，`b[i] == 1` 的元素前面共有 `i - f[i]` 个 1，因此直接去 `i - f[i] + totalFalses`！)*

#### Asst 3 `find_repeats` 实战实现与四大高频踩坑

任务要求：找出数组 `A[0..N-1]` 中所有满足 `A[i] == A[i+1]`（$0 \le i < N-1$）的下标 `i`，升序紧凑写入 `output[]` 并返回总数。

```cuda
// Step 1: Map 生成重复标志（注意：idx == N-1 恒为 0，且补齐至 nextPow2(N)）
__global__ void mark_repeats_kernel(const int* A, int* flags, int N, int rounded_N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N - 1)      flags[idx] = (A[idx] == A[idx + 1]) ? 1 : 0;
    else if (idx < rounded_N) flags[idx] = 0;
}

// Step 2: 原地执行 exclusive_scan(flags, rounded_N) -> flags 变为排他前缀和 pos[]

// Step 3: 零额外空间 Scatter —— 利用 pos[idx + 1] != pos[idx] 直接还原 flags[idx] == 1！
__global__ void scatter_repeats_kernel(const int* pos, int* output, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N - 1 && pos[idx + 1] != pos[idx]) {
        output[pos[idx]] = idx;
    }
}
// Step 4: 因 flags[N - 1] == 0，总重复数直接拷贝 1 个 int：count = pos[N - 1]
```

<div class="callout" markdown="1">

**CS149 Asst 3 四大高频 Bug 与性能陷阱清单**：
1. **非 2 的幂次数组长度**：Blelloch 上扫/下扫要求长度为 $2^m$。必须按 `rounded_N = nextPow2(N)` 分配设备内存并将 `[N, rounded_N)` 填 0，避免越界访问或污染高位归约节点。
2. **全局 Blelloch 多 Kernel 线程映射低效与整型溢出**：若每层 $d$ 启动一个 Kernel，千万不要每层都启动 `rounded_N` 个线程再用 `if (idx % two_dplus1 == 0)` 过滤（会导致高层几乎全部线程空转）；应仅启动 `num_active = rounded_N / two_dplus1` 个线程，由 `k = tid * two_dplus1` 直接定位，且 `two_d` 使用 `size_t` / `long long` 防止大数组左移溢出。
3. **原地 Scan 覆写 `flags` 导致 Scatter 读错**：原地调用 `exclusive_scan` 后原 `flags` 已被覆盖为 `pos`；利用单调性质 `flags[i] == 1` $\iff$ `pos[i+1] != pos[i]`，既能规避 Bug 又省下整份 `flags` 数组的全局内存读带宽！
4. **并行圆渲染器的 Tile 级保序流压缩**：透明圆 Alpha 混合不满足交换律，必须严格保持输入绘制顺序。按屏幕 Tile（如 $16 \times 16$ 或 $32 \times 32$ 像素）分配 Thread Block：Block 内线程并行检测一批圆是否与当前 Tile 包围盒相交，对 0/1 相交结果在 Shared Memory 内调用 Slide 23 的 `scan_block` 做**保序 Stream Compaction**，将命中的极少数圆下标压缩进紧凑列表，再由各像素线程按序遍历，即可在严格保序的前提下实现数十倍加速。

</div>

---

### 2.7 现代数据并行与分布式系统生态全景（Slide 51）

Lecture 08 结尾揭示了横跨单卡 GPU、AI 编译框架与万卡分布式集群的统一基石——无论上层封装如何演进，底层算子库最终都收敛到本讲的同一套序列原语：

![Slide 51：现代并行与分布式系统中的数据并行生态全景，涵盖 CUDA Thrust 算法目录树（Gathering/Scattering、Reductions、Partitioning、Stream Compaction、Segmented Prefix Sums、Sorting）、JAX、Pandas DataFrame，以及 Apache Spark RDD 变换原语全表（`map`、`filter`、`flatMap`、`groupByKey`、`reduceByKey`、`join`、`sortByKey` 等）](/assets/images/dataparallel_s51.png)

- **CUDA Thrust / CUB**：提供工业级 GPU 数据并行算法（`thrust::exclusive_scan`、`copy_if`、`reduce_by_key`、`sort_by_key` 与 CUB 的 Block/Device 级模板），内部集成单遍 Decoupled Look-Back 扫描与无冲突共享内存优化。
- **JAX / PyTorch**：`jax.vmap` 直接对应高阶向量化 `map`；`jax.lax.associative_scan` 更是现代大模型架构的秘密武器——**Mamba / S4 等线性状态空间模型**（SSM）正是把递推公式 $h_t = A_t h_{t-1} + B_t x_t$ 写成满足结合律的仿射变换组合 $(A_2, b_2) \circ (A_1, b_1) = (A_2 A_1,\; A_2 b_1 + b_2)$，从而通过 Blelloch 并行 Scan 将 $O(L)$ 串行训练深度压缩为 $O(\log L)$！
- **Apache Spark / Pandas**：将相同的 `map`、`filter`、`flatMap`、`groupByKey`、`reduceByKey`、`join`、`sort` 原语扩展到列式内存表与分布式集群 Shuffle 引擎之上。

---

## 三、互动实验与高阶工程自测题

建议先闭卷在草稿纸上完成以下四道工程推导与手算追踪，再展开详细解答核对每一步边界条件与硬件常量。

<details class="problem-details">
<summary>自测题 1：定量对比 Hillis-Steele、Blelloch 与 P-核 CPU 分块 Scan，及 GPU Warp 发射效率（Slides 15–23）</summary>
<div class="details-body" markdown="1">

**题目**：
1. 设 $N = 1024$，分别**精确计算**（给出具体数字而非大 $O$ 记号）：
   - 串行 Scan 的加法次数；
   - Hillis-Steele 算法的总加法次数与跨度；
   - Blelloch 算法的总加法次数与跨度；
   - $P = 4$ 核共享内存 CPU 分块 Scan（4 核各自顺序扫描 $N/4$ 元素 $\to$ 扫描 4 个块和算出后 3 块基址 $\to$ 后 3 块全部元素加上基址）的总加法次数。
2. 当 $N = 32$ 且运行在单条 NVIDIA GPU Warp 上时，为什么 Blelloch 反而慢于 Hillis-Steele？若扩展至 $N = 1024$（单 Block 32 条 Warp），如何利用异构分层最小化总步骤与同步次数？

**解析与推导**：

1. **精确操作数账本（$N = 1024, \log_2 N = 10$）**：
   - **串行 Scan**：$W_{\text{seq}} = N - 1 = \mathbf{1{,}023}$ 次加法，跨度 $D = 1{,}023$。
   - **Hillis-Steele**：
     $$W_{\text{HS}} = N\log_2 N - (N - 1) = 1024 \times 10 - 1023 = \mathbf{9{,}217\text{ 次加法}}$$
     跨度 $D_{\text{HS}} = \mathbf{10}$ 步；总工作量是串行的 **$9.01\times$**。
   - **Blelloch**：
     $$W_{\text{Blelloch}} = 2(N - 1) = \mathbf{2{,}046\text{ 次加法}}\quad (\text{外加 } 1{,}023\text{ 次交换})$$
     跨度 $D_{\text{Blelloch}} = 2\log_2 1024 = \mathbf{20}$ 步；工作量约为串行的 **$2.00\times$**。
   - **$P = 4$ 核 CPU 分块 Scan**（每块 256 元素）：
     - 阶段 1（4 核独立顺序扫描）：$4 \times (256 - 1) = 1{,}020$ 次加法；
     - 阶段 2（对前 3 个块总和求前缀得到 3 个基址）：$3 - 1 = 2$ 次加法（若连带求全总和为 3 次）；
     - 阶段 3（后 3 块所有元素加基址）：$3 \times 256 = 768$ 次加法；
     - 总计：$1{,}020 + 2 + 768 = \mathbf{1{,}790\text{ 次加法}}$（渐近系数 $2 - 1/4 = 1.75$），不仅少于 Blelloch 且零交换、全程 L1 顺序预取命中。

2. **SIMT 锁步下的算法异构组合**：
   - 单 Warp（$N = 32$）内 32 条通道锁步发射指令，被屏蔽通道不省任何发射周期。Hillis-Steele 仅需 5 轮加法；Blelloch 需 5 轮上扫 + 5 轮下扫共 10 轮循环且含额外交换与索引计算，发射周期超过 Hillis-Steele 的 $2\times$。
   - 面对 $N = 1024$（32 个 Warp）的 Thread Block，最优架构即 Slide 23 的两级 `scan_block`：32 条 Warp 并行用 5 步 Hillis-Steele（或 `__shfl_up_sync`）完成各自局部扫描 $\to$ `lane 31` 汇总 32 个 Warp 总和 $\to$ Warp 0 用 5 步 Hillis-Steele 扫出 32 个基址 $\to$ 31 条 Warp 用 1 步加上各自基址。总关键路径仅 $5 + 5 + 1 = 11$ 步，兼得高利用率、低延迟与极少 `__syncthreads()`！

</div>
</details>

<details class="problem-details">
<summary>自测题 2：Shared Memory Bank Conflict 精确数论验证与 `CONFLICT_FREE_OFFSET` 威力</summary>
<div class="details-body" markdown="1">

**题目**：
NVIDIA GPU 的 Shared Memory 包含 32 个 4 字节宽 Bank（$\text{bank}(i) = i \bmod 32$）。某 Thread Block 对片上 `int s_data[512]` 执行 Blelloch 上扫算法，考虑上扫第 $d = 3$ 轮（步长 $s = 2^3 = 8$），此时一整条 Warp（`tid = 0..31`）同时读取左子节点 `ai = 16 * tid + 7`。
1. 未做任何填充时，这 32 个线程分别命中哪些 Bank？会产生几路 Bank Conflict？
2. 引入填充映射 `n' = n + (n >> 5)` 后，请用模 32 同余推导全部 32 个线程的物理 Bank 编号，并给出最终冲突度与 Shared Memory 读取加速比。
3. 若单 Block 数组扩大到 `int s_data[2048]`，为什么单级 `n >> 5` 会再次出现冲突？应如何修正？

**解析与推导**：

1. **未填充时的冲突度**：
   - 计算 `ai mod 32 = (16 * tid + 7) mod 32`：
     - `tid` 为偶数（16 个线程）：`16 * tid` 是 32 的倍数，全部落入 **Bank 7**；
     - `tid` 为奇数（16 个线程）：`16 * tid ≡ 16 (mod 32)`，全部落入 **Bank 23**。
   - 仅用到 2 个 Bank，产生灾难性的 **16-way Bank Conflict**（带宽跌至 $1/16$）。

2. **使用 `n' = n + (n >> 5)` 填充后的严格验证**：
   - 将 `tid` 写成 `tid = 2q + r`，其中 $q \in \{0, 1, \dots, 15\}$，$r \in \{0, 1\}$。则逻辑下标为：
     $$\text{ai} = 16(2q + r) + 7 = 32q + (16r + 7)$$
   - 因为 $16r + 7 \in \{7, 23\} \subset [0, 31]$，所以 $\lfloor \text{ai} / 32 \rfloor = q$，填充后的物理下标为：
     $$\text{ai}' = 32q + 16r + 7 + q = 33q + 16r + 7$$
   - 对 32 取模得物理 Bank 编号：
     $$\text{bank}(\text{tid}) = (q + 16r + 7) \bmod 32$$
   - 当 $r = 0$（16 个偶数线程），$q = 0 \dots 15$ 精确一一覆盖 Bank `{7, 8, ..., 22}`；
   - 当 $r = 1$（16 个奇数线程），$q = 0 \dots 15$ 精确一一覆盖 Bank `{23, 24, ..., 31, 0, ..., 6}`。
   - 32 个线程**严丝合缝铺满全部 32 个不同 Bank**，冲突度由 16-way 直接清零为 **1-way（0 冲突）**，共享内存读取吞吐立涨 **$16\times$**！

3. **超大数组（$N = 2048 > 1024$）的二级回绕陷阱**：
   - 当逻辑下标跨度达到 1024（例如 `n` 与 `n + 1024`），单级填充后物理间距为 $1024 + 1024/32 = 1056 = 33 \times 32 \equiv 0 \pmod{32}$，两个元素再次撞在同一个 Bank 上！
   - 修正方案：每满 $32^2 = 1024$ 个逻辑元素再额外加 1 个填充槽，即 `#define CONFLICT_FREE_OFFSET(n) (((n) >> 5) + ((n) >> 10))`，此时物理间距变为 $1057 \equiv 1 \pmod{32}$，冲突再次归零。

</div>
</details>

<details class="problem-details">
<summary>自测题 3：手工追踪 `find_repeats` 与分段扫描的仿射递推（连接 Asst 3 与现代 SSM 并行化）</summary>
<div class="details-body" markdown="1">

**题目**：
1. 给定输入 `A = [1, 2, 2, 1, 1, 1, 3, 5, 3, 3]`（$N = 10$），完整写出 CS149 Asst 3 `find_repeats` 每一步的数组状态（含 `nextPow2` 补齐区），并说明如何在原地 `exclusive_scan` 覆盖掉 `flags` 的情况下不增加额外显存完成 `scatter`。
2. 现代序列模型（如 Mamba / 线性 RNN）的状态更新为 $h_t = a_t h_{t-1} + b_t$（设 $h_{-1} = 0$）。若要使用本讲的并行 `scan`（如 `jax.lax.associative_scan`）在 $O(\log L)$ 深度内一次性算出全部时刻隐藏状态 $[h_0, h_1, \dots, h_{L-1}]$，请构造每个时刻的二元组表示 $(A_t, B_t)$ 以及满足结合律的二元运算符 $\otimes$，并证明其结合律与单位元。

**解析与推导**：

1. **`find_repeats` 完整状态追踪（$N = 10 \to \text{rounded\_N} = 16$）**：
   - 下标 `i`：`0, 1, 2, 3, 4, 5, 6, 7, 8, 9`（补齐区 `10..15`）
   - `A`：`[1, 2, 2, 1, 1, 1, 3, 5, 3, 3]`
   - **Step 1 (`flags`)**：仅 `i=1, 3, 4, 8` 满足 `A[i] == A[i+1]`，故：
     `flags = [0, 1, 0, 1, 1, 0, 0, 0, 1, 0 | 0, 0, 0, 0, 0, 0]`
   - **Step 2 (原地 `pos = exclusive_scan(flags)`)**：
     `pos = [0, 0, 1, 1, 2, 3, 3, 3, 3, 4 | 4, 4, 4, 4, 4, 4]`
   - **Step 3 (无 `flags` 副本 `scatter`)**：因为 `pos[i+1] - pos[i] == flags[i]`，只需对 $0 \le i < 9$ 检查 `if (pos[i+1] != pos[i]) output[pos[i]] = i`：
     - `i=1`: `pos[2]=1 != pos[1]=0` $\to$ `output[0] = 1`
     - `i=3`: `pos[4]=2 != pos[3]=1` $\to$ `output[1] = 3`
     - `i=4`: `pos[5]=3 != pos[4]=2` $\to$ `output[2] = 4`
     - `i=8`: `pos[9]=4 != pos[8]=3` $\to$ `output[3] = 8`
     - 结果 `output = [1, 3, 4, 8]`，总数 `count = pos[9] = 4`。

2. **一阶线性递推的并行 Scan 构造（函数复合视角）**：
   - 把时刻 $t$ 视为仿射映射 $f_t(x) = a_t x + b_t$，用参数二元组 $e_t = (a_t, b_t)$ 表示。
   - 连续经过时刻 1 和时刻 2 的函数复合为：
     $$f_2(f_1(x)) = a_2(a_1 x + b_1) + b_2 = (a_2 a_1)x + (a_2 b_1 + b_2)$$
   - 因此定义二元运算符 $\otimes$（注意顺序不可交换，但满足结合律！）：
     $$(a_1, b_1) \otimes (a_2, b_2) = (a_2 a_1,\; a_2 b_1 + b_2)$$
   - **结合律证明**：因为函数复合天然满足结合律 $(f_3 \circ f_2) \circ f_1 = f_3 \circ (f_2 \circ f_1)$，展开验证也完全一致：
     $$\big((a_1, b_1) \otimes (a_2, b_2)\big) \otimes (a_3, b_3) = (a_3 a_2 a_1,\; a_3 a_2 b_1 + a_3 b_2 + b_3) = (a_1, b_1) \otimes \big((a_2, b_2) \otimes (a_3, b_3)\big)$$
   - **单位元**：恒等映射 $I = (1, 0)$。
   - 对序列 $[(a_0, b_0), \dots, (a_{L-1}, b_{L-1})]$ 执行一次 `scan_inclusive(⊗)` 后，每个输出二元组的第二个分量恰好就是 $h_t = f_t \circ \dots \circ f_0(0)$！而且，只需把 $a_t$ 置为 $0$ 就能天然实现“段边界重置”——**分段扫描其实正是 $a_t \in \{0, 1\}$ 时的特例**！

</div>
</details>

<details class="problem-details">
<summary>自测题 4：数据并行思维的带宽边界——何时该用数据并行，何时该回归 Privatization？（Slides 40–50）</summary>
<div class="details-body" markdown="1">

**题目**：
在 NVIDIA V100（HBM 带宽 $900\text{ GB/s}$，80 SM，每 SM 含 96 KB 可配置 Shared Memory）上，对 $N = 10^8$ 个 32-bit `float` 计算 **256 桶直方图**（`NUM_BINS = 256`）。
1. 对比以下两种实现的全局显存（HBM）最小理论流量：
   - **方案 A（Slide 48 纯数据并行 `map` + 8-bit Radix `sort` + `find_starts/ends`）**：假设 Radix Sort 需执行 1 轮 8-bit Split（包含 1 遍统计 + 1 遍散射），估算全流程总 HBM 读写量（以 GB 计）；
   - **方案 B（Slide 45 块级私有化 Privatization）**：每个 Thread Block 在片上 Shared Memory 中开辟 `int local_hist[256]`（仅占 1 KB），线程在 SMEM 中执行 `atomicAdd(&local_hist[bin], 1)`，Block 结束前将 256 个计数一次性原子累加到全局 `histogram_bins[256]`。估算全流程总 HBM 读写量。
2. 结合 Slide 2 与 Slide 50 的核心论断，总结在什么参数区间（`NUM_BINS` 大小与数据偏斜程度）下方案 B 完胜方案 A，又在什么场景下方案 A 不可替代？

**解析与推导**：

1. **HBM 流量定量对比（$N = 10^8$，单元素 4 Bytes $= 0.4\text{ GB}$）**：
   - **方案 A（纯数据并行）**：
     - `compute_bin`（读 `input` 0.4 GB + 写 `bin_ids` 0.4 GB）$= 0.8\text{ GB}$；
     - 1 轮 8-bit Radix Sort（至少 1 遍读 `bin_ids` 统计 0.4 GB + 1 遍读 `bin_ids` 并散射写出 `sorted_bin_ids` 0.8 GB）$\ge 1.2\text{ GB}$；
     - `find_starts_and_ends`（读 `sorted_bin_ids` 0.4 GB）$= 0.4\text{ GB}$；
     - 总计至少 **$2.4\text{ GB}$**（若使用通用多轮排序如 32-bit 4-pass Radix Sort，流量将飙升至 **$5.6\text{ GB}$ 以上**），在 900 GB/s 下仅显存搬运底线就需 $2.7\text{–}6.2\text{ ms}$。
   - **方案 B（SMEM 私有化）**：
     - 每个输入元素仅从 HBM **读取 1 次**（$0.4\text{ GB}$），全部直方图累加留在极高速片上 Shared Memory（且 1 KB 极小，甚至可为每 Warp 建多份副本消除 SMEM 原子热点！）；
     - 即使启动 1,000 个 Block，最终归并写回全局内存的总流量仅 $1000 \times 256 \times 4\text{ B} \approx 1\text{ MB}$（可忽略不计）。
     - 总 HBM 流量仅 **$0.4\text{ GB}$**，带宽底线仅 **$0.44\text{ ms}$**，比方案 A 快 **$6\times\text{–}14\times$**！

2. **架构选型边界**：
   - **何时选私有化（方案 B）**：当输出桶数 `NUM_BINS` 较小（单份私有直方图能轻松装入 SMEM，如 $\le 4\text{K–}8\text{K}$ 个桶）且数据分布未退化为全落入单一点时，单遍流式读取的私有化方案碾压多遍排序；
   - **何时必须用数据并行排序/分段扫描（方案 A）**：当需要保留**变长元素列表本身**（如粒子网格不仅要计数，还要把 100 万个粒子 ID 按格紧凑存成连续数组以便后续遍历邻居），或当桶数极大（如数百万个图顶点 / 稀疏键，SMEM 根本装不下私有副本）且冲突极度偏斜时，数据并行的 `sort_by_key` + `segmented_scan` 是唯一能够彻底消灭冲突、保持规则并行度与高访存局部性的通解！

</div>
</details>
