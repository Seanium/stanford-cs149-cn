本讲对应 Stanford CS149（Fall 2025）第 8 讲 **Data-Parallel Thinking（数据并行思维）**，共 51 页幻灯片（`08_dataparallel.pdf`）。在前几讲中，我们主要从“每个工作线程做什么（what workers do）”以及“如何把任务分配给工作线程（assigning work to workers）”的视角来编写并行程序；本讲将切换到一个更高层次的抽象视角——**通过作用在数据序列（sequences of data）上的核心原语来表达并行算法**，涵盖 `map`、`fold / reduce`、`scan`（含 Hillis-Steele、Blelloch 工作高效算法以及 GPU Warp/Block/Grid 多级实现）、`segmented scan`、`gather / scatter`、`filter`、`groupBy`、`sort`，并结合稀疏矩阵向量乘（SpMV）、N-body 粒子均匀网格构建与并行直方图等经典案例，系统阐述如何将不规则并行转化为规则的数据并行。

---

## 一、课程主题、硬件动机与数据并行模型（Slides 1–7）

### 1.1 今日主题：从“面向线程”到“面向序列”（Slide 2）

截至目前，我们已经习惯从“工作单元执行什么指令”以及“如何给工作单元派发任务”的角度来思考并行编程。本讲的核心目标，是学会**用作用在数据序列上的操作来描述算法**：

- `map`（映射）
- `filter`（过滤）
- `fold / reduce`（折叠 / 归约）
- `scan / segmented scan`（扫描 / 分段扫描）
- `sort`（排序）
- `groupBy`（按键分组）
- `join`（连接）
- `partition / flatten`（划分 / 展平）

**核心思想**：这些基础原语都已经有高度优化的高性能并行实现。因此，用这些原语组合表达的程序，通常能够在并行机器上高效运行——前提是**能够避免受限于访存带宽（bandwidth bound）**。

### 1.2 为什么必须暴露海量并行度？（Slides 3–4）

现代并行计算平台要求应用程序暴露极高规模的并发度，以充分驱动底层硬件执行单元：

- **高核心数单机（High-core count machines）**：需要足够多的独立线程填满所有物理核心。
- **大规模集群（Cloud clusters）**：跨多台机器分布式扩展。
- **SIMD 向量化 + 硬件多线程核心（SMT）**：单核内部就需要多倍并发度以填满向量通道并隐藏访存延迟。
- **GPU 架构**：对并行度的需求最为苛刻。

回顾 **NVIDIA V100 GPU 的硬件规模（Slide 4）**：

| 硬件指标 | V100 规格参数 |
| :--- | :--- |
| 核心时钟频率 | $1.245\text{ GHz}$ |
| SM 核心数量 | 每芯片 $80$ 个 SM 核心 |
| FP32 乘加（FMA）ALU 总数 | $80 \times 4 \times 16 = 5{,}120$ 个 ALU |
| FP32 峰值算力（乘加计为 2 FLOPs） | $12.7\text{ TFLOPs}$ |
| 并发交错驻留的 Warp 上限 | 最多 $80 \times 64 = 5{,}120$ 个 Warp / 芯片 |
| 并发驻留 CUDA 线程上限 | $5{,}120 \times 32 = 163{,}840$ 个 CUDA 线程 / 芯片（原幻灯片底部注记写作 163,860） |
| L2 缓存容量 | $6\text{ MB}$ |
| 显存（GPU Memory）容量与带宽 | $16\text{ GB}$，峰值带宽 $900\text{ GB/s}$ |

由于单颗芯片可以同时并发执行超过 16 万个 CUDA 线程，**任何未能暴露充足并行度、或缺乏高算术强度（arithmetic intensity）的程序，都无法在 GPU 上高效运行**。

### 1.3 理解数据依赖与数据并行抽象（Slides 5–7）

并行编程的关键在于准确识别操作之间的**依赖关系（dependencies）**：依赖关系的缺失即意味着并行执行的潜力。以如下三行代码为例（Slide 5）：

```c
x = a + b;
y = b * 7;
z = (x - y) * (x + y);
```

其依赖有向无环图（DAG）中，`a + b` 与 `b * 7` 之间无依赖，可并行执行；随后 `x - y` 与 `x + y` 之间也无依赖，可并行执行；最后二者相乘生成 `z`。

**数据并行模型（Data-parallel model，Slide 6）**将计算组织为对元素序列的统一操作（例如对序列中的每个元素执行同一个函数）。现代最广为人知的例子是 NumPy 中的向量加法 `C = A + B`（其中 `A`、`B`、`C` 为等长向量）。

**核心数据类型：序列（Sequences，Slide 7）**：

- 序列是元素的**有序集合（ordered collection of elements）**。
- 在不同语言与框架中的具体形态：
  - 类 C++ 语言：`Sequence<T>`
  - Scala 列表：`List[T]`
  - Python：Pandas `DataFrame`
  - PyTorch / JAX：`Tensor`（$N$ 维序列）
  - 函数式语言（如 Haskell）：`seq T`
- **重要约束**：与传统数组（arrays）不同，程序**只能通过特定原语操作**访问序列中的元素，而不能直接按任意索引进行裸元素访问。正是这一限制，赋予了底层运行时重排与并行执行的自由度。

---

## 二、基础序列原语：Map、Fold 与 Scan（Slides 8–14）

### 2.1 Map（映射）（Slides 8–9）

`map` 是一个**高阶函数（higher-order function，即接收函数作为参数的函数）**：它将一个**无副作用（side-effect free）**的一元函数 $f :: a \to b$ 应用于输入序列的每一个元素，生成长度相同的输出序列。

各语言中的类型签名与接口：

- **Haskell**：`map :: (a -> b) -> seq a -> seq b`
- **JAX**：`vmap`
- **C++ STL**：

```cpp
template<class InputIt, class OutputIt, class UnaryOperation>
OutputIt transform(InputIt first1, InputIt last1, OutputIt d_first,
                   UnaryOperation unary_op);
```

其中 `first1` 为输入起始迭代器，`last1` 为输入结束迭代器，`d_first` 为输出起始迭代器。对输入序列 `[3, 8, 4, 6, 3, 9, 2, 8]` 执行 $f(x) = x + 10$ 将得到输出 `[13, 18, 14, 16, 13, 19, 12, 18]`：

```cpp
// C++
int f(int x) { return x + 10; }
int a[] = {3, 8, 4, 6, 3, 9, 2, 8};
int b[8];
std::transform(a, a+8, b, f);
```

```haskell
-- Haskell
a = [3, 8, 4, 6, 3, 9, 2, 8]
f x = x + 10
b = map f a
```

**并行化 `map`（Slide 9）**：由于 $f :: a \to b$ 是纯函数（无副作用），对所有元素应用 $f$ 可以按**任意顺序**执行而不改变程序输出。因此，`map` 的底层实现可以自由地切分、重排与并行调度：

```text
map f s =
    partition sequence s into P smaller sequences
    for each subsequence s_i (in parallel)
        out_i = map f s_i
    out = concatenate out_i's
```

### 2.2 Fold / Reduce（折叠 / 归约）（Slides 10–11）

**左折叠（Fold left，Slide 10）**将二元操作 $f :: (b, a) \to b$ 依次作用于当前累积值与序列中的每一个元素，并以类型为 $b$ 的初始值（seed）启动归约：

- 函数式签名：`fold :: b -> ((b,a) -> b) -> seq a -> b`
- Scala 签名：`def foldLeft[A, B](init: B, f: (B, A) => B, l: List[A]): B`

以 `fold 10 +` 作用于输入序列 `[3, 8, 4, 6, 3, 9, 2, 8]` 为例，其串行求值链依次产生中间累加值：

$$10 \xrightarrow{+3} 13 \xrightarrow{+8} 21 \xrightarrow{+4} 25 \xrightarrow{+6} 31 \xrightarrow{+3} 34 \xrightarrow{+9} 43 \xrightarrow{+2} 45 \xrightarrow{+8} 53$$

最终输出单个标量 `53`。

**并行折叠（Parallel fold，Slide 11）**：为了打破左折叠严格的串行依赖链，并行折叠不仅需要二元操作 `f :: (b, a) -> b`，还需要一个额外的二元**合并器（combiner）**函数 `comb :: (b, b) -> b`，且初始值 `id`（类型为 $b$）必须同时是 `f` 与 `comb` 的**单位元（identity）**：

```text
f :: (b,a) -> b
comb :: (b,b) -> b
fold_par :: b -> ((b,a) -> b) -> ((b,b) -> b) -> seq a -> b
```

并行执行时，可将输入划分为多个子块，每个子块均以单位元 `id` 为起点独立归约，再通过二叉树形态的 `comb` 逐层合并部分结果。**注意**：如果 `f :: (b, b) -> b` 本身就是一个满足**结合律（associative）**的二元运算符，则无需单独提供 `comb`（直接复用 `f` 即可）。

### 2.3 Scan（扫描 / 前缀和）的定义（Slides 12–14）

`scan` 接收一个满足结合律的二元运算符 `f :: (a, a) -> a` 及初始单位元，输出与输入等长的累积结果序列：

```text
f :: (a,a) -> a     (associative binary op)
scan :: a -> ((a,a) -> a) -> seq a -> seq a
```

串行**包含扫描（inclusive scan）**的代码如下（Slide 12）：

```c
float op(float a, float b) { ... }

scan_inclusive(float* in, float* out, int N) {
  out[0] = in[0];
  for (i=1; i<N; i++)
    out[i] = op(out[i-1], in[i]);
}
```

对于输入序列 `[3, 8, 4, 6, 3, 9, 2, 8]`，`scan_inclusive +` 输出 `[3, 11, 15, 21, 24, 33, 35, 43]`。

另一种常用形式是**排他扫描（exclusive scan）**：`out[i]` 等于输入序列中索引 $i$ **之前（不含 `in[i]`）**所有元素的扫描结果。

**形式化定义（Slide 14）**：设输入序列 $A = [a_0, a_1, a_2, a_3, \dots, a_{n-1}]$，$\oplus$ 为带单位元 $I$ 的结合律二元运算符，则：

$$\text{scan\_inclusive}(\oplus, A) = [a_0,\; a_0 \oplus a_1,\; a_0 \oplus a_1 \oplus a_2,\; \dots]$$

$$\text{scan\_exclusive}(\oplus, A) = [I,\; a_0,\; a_0 \oplus a_1,\; \dots]$$

当运算符 $\oplus$ 为加法 `+` 时，`scan_inclusive(+, A)` 称为**前缀和（prefix sum）**：

$$\text{prefix\_sum}(A) = [a_0,\; a_0 + a_1,\; a_0 + a_1 + a_2,\; \dots]$$

---

## 三、并行 Scan 算法与多级硬件实现（Slides 15–25）

### 3.1 数据并行包含扫描：Hillis-Steele 算法（Slide 15）

从串行循环 `out[i] = op(out[i-1], in[i])` 表面上看，每个元素似乎强依赖于前一个元素。但利用 $\oplus$ 的**结合律**，可以构造基于倍增步长（$1, 2, 4, 8, \dots$）的并行包含扫描。对于 16 元素序列 $[a_0, \dots, a_{15}]$：

- **第 1 步（步长 1）**：每个位置 $i \ge 1$ 累加左侧距离 1 的元素，得到 $[a_0, a_{0\text{-}1}, a_{1\text{-}2}, a_{2\text{-}3}, \dots, a_{14\text{-}15}]$。
- **第 2 步（步长 2）**：每个位置 $i \ge 2$ 累加左侧距离 2 的元素，得到 $[a_0, a_{0\text{-}1}, a_{0\text{-}2}, a_{0\text{-}3}, a_{1\text{-}4}, \dots, a_{12\text{-}15}]$。
- **第 3 步（步长 4）**：每个位置 $i \ge 4$ 累加左侧距离 4 的元素，得到 $[a_0, a_{0\text{-}1}, \dots, a_{0\text{-}7}, a_{1\text{-}8}, \dots, a_{8\text{-}15}]$。
- **第 4 步（步长 8）**：每个位置 $i \ge 8$ 累加左侧距离 8 的元素，最终得到完整的包含前缀和 $[a_0, a_{0\text{-}1}, a_{0\text{-}2}, \dots, a_{0\text{-}15}]$。

（若需要排他扫描结果，可将包含扫描结果减去原始输入向量，或整体右移一位并在首部补单位元。）

**复杂度分析（Slide 15）**：

- **总工作量（Work，总计执行的操作次数）**：$O(N \log N)$ —— 与串行算法的 $O(N)$ 工作量相比**工作低效（work-inefficient）**！
- **跨度（Span / Depth，最长串行依赖链长度）**：$O(\log N)$。

### 3.2 工作高效并行排他扫描：Blelloch 算法（Slides 16–17）

为了将并行总工作量降至与串行算法同阶的 $O(N)$，可以采用基于平衡二叉树的两阶段**工作高效排他扫描（Work-efficient parallel exclusive scan，即 Blelloch 算法）**，分为**上扫（Up-sweep / 归约阶段）**与**下扫（Down-sweep / 分发阶段）**。

![工作高效并行排他扫描（Blelloch 算法，$O(N)$ 工作量）在 16 个元素上的完整上扫与下扫数据流图：上半部分通过二叉树步长倍增逐层累加部分和（红色实线箭头），下半部分先将末端总和清零，再沿树自顶向下将父节点值向左子树直传（红色虚线箭头）、同时将原左子树部分和与父节点值相加写入右子树（红色实线箭头），最终原地输出全部 16 个排他前缀和](/assets/images/dataparallel_s16.png)

当 $\oplus$ 为加法 `+` 时，工作高效排他扫描的完整伪代码如下（Slide 17）：

```text
// Up-sweep:
for d=0 to (log2n - 1) do
   forall k=0 to n-1 by 2^(d+1) do
     a[k + 2^(d+1) - 1] = a[k + 2^d - 1] + a[k + 2^(d+1) - 1]

// Down-sweep:
x[n-1] = 0    // 即 a[n-1] = 0
for d=(log2n - 1) down to 0 do
   forall k=0 to n-1 by 2^(d+1) do
     tmp = a[k + 2^d - 1]
     a[k + 2^d - 1] = a[k + 2^(d+1) - 1]
     a[k + 2^(d+1) - 1] = tmp + a[k + 2^(d+1) - 1]
```

幻灯片提出三个关键的工程追问：

- **Work（工作量）**：$O(N)$ —— **但是常数因子是多少？**（上扫约 $N$ 次操作，下扫约 $N$ 次加法加交换，总体常数约为 $2$，即工作量约为串行扫描的 2 倍。）
- **Span（跨度）**：$O(\log N)$ —— **但是常数因子是多少？**（上扫 $\log_2 N$ 步，下扫 $\log_2 N$ 步，跨度为 $2\log_2 N$，是 Hillis-Steele 的 2 倍。）
- **Locality（访存局部性）**：**局部性表现如何？**（随着层数 $d$ 增大，跨步访问距离呈 $2^d$ 增长，且读写跨越多遍，在缓存层级上的局部性并不理想。）

### 3.3 少核共享内存 CPU 上的 Scan 实现（Slides 18–19）

设想我们仅在**两个处理器核心（P1 与 P2）**上执行 16 个元素的扫描（Slide 18）：如果机械地将 Blelloch 树切分给两个核心，每个核心仍要执行大量跨步遍历和额外的上下扫操作。

而在共享内存双核机器上，真正高效的实现方式如下（Slide 19）：

1. **阶段 1（独立串行扫描）**：`P1` 对前一半元素 `[0..7]` 执行顺序串行扫描；同时 `P2` 对后一半元素 `[8..15]` 执行顺序串行扫描。
2. **阶段 2（累加基址偏移）**：令 $\text{base} = a_{0\text{-}7}$（即 `P1` 的总和）。`P1` 将 `base` 加到后半段的前半部分（$a_8$ 至 $a_{8\text{-}11}$），同时 `P2` 将 `base` 加到后半段的后半部分（$a_{8\text{-}12}$ 至 $a_{8\text{-}15}$）。

该实现的性能特征极为优越：

- **Work**：仍为 $O(N)$，但**常数因子从 2 骤降至仅 $1.5$**（两核扫全数组共 $N$ 次操作，再对后半段加基址共 $N/2$ 次操作）。
- **访存特性（Data-access）**：
  - 具备极高的**空间局部性（spatial locality）**，全部为连续内存访问。
  - 在具有非统一内存访问（NUMA）开销的大规模多核系统上，`P1` 访问位于 `P2` 区域的 $a_8$ 至 $a_{8\text{-}11}$ 可能代价较高；但在小规模共享内存多核系统上，其访问开销与 `P2` 基本相同。

### 3.4 CUDA 中的 Warp 级 SIMD 排他扫描（Slides 20–21）

转向 GPU：考虑在 32 宽 SIMD（Warp）上通过 SPMD 程序对 32 个元素执行排他扫描。当由一组 32 个 CUDA 线程共同调用 `scan_warp` 时，每个线程返回其对应元素 `idx` 的**排他扫描结果**；同时，函数执行完毕后，数组 `ptr[]` 中原地存储的是**包含扫描结果**。

![CUDA Warp 级 32 宽 SIMD 排他扫描（`scan_warp`）代码与 Hillis-Steele 步长倍增数据流图：32 个线程在 5 轮循环（$2^5=32$）中以 `shift = 1, 2, 4, 8, 16` 逐轮读取 `ptr[idx - shift]` 并与自身累加，循环间隙使用 `__syncwarp()` 同步，最终通过 `(lane > 0) ? ptr[idx-1] : 0` 返回排他前缀和](/assets/images/dataparallel_s20.png)

完整 CUDA 设备函数代码（Slides 20–21）：

```cuda
__device__ int scan_warp(int *ptr, const unsigned int idx)
{
   const unsigned int lane = idx % 32; // index of thread in warp (0..31)
   __syncwarp();
   for (int i=0; i<5; i++) { // 5 steps because 2^5 = 32
     int shift = 1<<i;
     if (lane >= shift)  {
       int tmp1 = ptr[idx - shift];
       int tmp2 = ptr[idx];
       __syncwarp();
       ptr[idx] = tmp1 + tmp2;
       __syncwarp();
     }
   }
   return (lane > 0) ? ptr[idx-1] : 0;
}
```

**思考与结论（Slide 21）**：上述实现的工作量是多少？答案是 **$O(N \log N)$**（Hillis-Steele 风格）。为何在 Warp 内部**不采用** $O(N)$ 的工作高效 Blelloch 算法？

- 在 32 宽 SIMD/SIMT 执行单元上，工作高效算法会导致**极低的 SIMD 利用率**（树的上层大部分线程处于掩码空闲状态，却仍占用整个 Warp 的指令发射周期）。
- 相比之下，工作高效算法在 Warp 内所需的**指令总数将超过上述 Hillis-Steele 实现的 2 倍以上**！因此，在 Warp 粒度内选择 $O(N\log N)$ 的 Hillis-Steele 反而是最优解。

### 3.5 多级扩展：Thread Block 级与百万元素 Grid 级 Scan（Slides 22–25）

**1. 线程块级 Scan（以 4-Warp、128 元素为例，Slides 22–23）**：

利用 `scan_warp` 作为积木，可以在一个 CUDA Thread Block 内协作完成更大规模的扫描（课程 Assignment 3 中也提供了类似代码，假设 `ptr` 数组长度等于每个 Block 的线程数）：

- **Step 1**：Block 内所有 Warp 并行执行长度 32 的 `scan_warp`（通过共享内存缓冲区 `ptr` 通信），得到各自 Warp 内部的排他扫描值 `val`，且此时 `ptr[idx]` 为各自 Warp 的包含扫描值。
- **Step 2**：每个 Warp 的最后一个线程（`lane == 31`）将该 Warp 的总和（$a_{0\text{-}31}, a_{32\text{-}63}, a_{64\text{-}95}, a_{96\text{-}127}$）拷贝到共享内存前端的 `ptr[warp_id]` 位置，随后调用 `__syncthreads()` 进行块内同步。
- **Step 3**：仅由 `warp 0` 对这些 Warp 总和执行一次 `scan_warp`，生成各 Warp 的基址偏移 `base`（即 $a_{0\text{-}31}, a_{0\text{-}63}, a_{0\text{-}95}, a_{0\text{-}127}$），随后 `__syncthreads()`。
- **Step 4**：对于 `warp_id > 0` 的所有线程，将对应的基址偏移 `ptr[warp_id - 1]` 加到自身的局部扫描结果 `val` 上；同步后将最终结果写回 `ptr[idx]`。

完整 CUDA 代码（Slide 23）：

```cuda
__device__ void scan_block(int* ptr, const unsigned int idx)
{
   const unsigned int lane = idx % 32;         // index of thread in warp (0..31)
   const unsigned int warp_id = idx >> 5;      // warp index in block
   int val = scan_warp(ptr, idx);              // Step 1. per-warp partial scan
                                               // (Performed by all threads in block,
                                               // with threads in same warp communicating
                                               // through shared memory buffer 'ptr')
   if (lane == 31) ptr[warp_id] = ptr[idx];    // Step 2. thread 31 in each warp copies
   __syncthreads();                            // partial-scan result into per-block
                                               // shared mem
   if (warp_id == 0) scan_warp(ptr, idx);      // Step 3. scan to accumulate bases
   __syncthreads();                            // (only performed by warp 0)
   if (warp_id > 0)                            // Step 4. apply bases to all elements
       val = val + ptr[warp_id-1];             // (performed by all threads in block)
   __syncthreads();
   ptr[idx] = val;
}
```

**2. 更大规模数组（例如 100 万元素，每 Block 1024 元素，Slide 24）**：

跨越单个 Thread Block 容量时，利用同样的分层思想通过三次 Kernel 启动（Kernel Launch）完成：

- **Kernel Launch 1**：启动 $N$ 个 Block（`Block 0 Scan` 至 `Block N-1 Scan`），每个 Block 在片上共享内存中独立扫描各自的 1024 个元素，并将本 Block 的元素总和写入全局辅助数组。
- **Kernel Launch 2**：启动单个 Block（`Block 0 scan`）对该全局辅助数组（共约 1024 个块总和）执行扫描，得到每个 Block 对应的全局基址偏移。
- **Kernel Launch 3**：启动 $N$ 个 Block（`Block 0 Add` 至 `Block N-1 Add`），将对应的块基址偏移并行加到每个 Block 内的所有元素上。

*注：若总元素数超过 100 万（即 $1024 \times 1024 = 1{,}048{,}576$），则需要将阶段 2（Kernel Launch 2）进一步递归划分为多个 Block 来执行。*

**3. Scan 工程实现的核心原则总结（Slide 25）**：

- **并行度（Parallelism）**：Scan 算法理论上具备 $O(N)$ 级并行度，但高效工程实现**只挖掘足以填满机器执行资源的并行度**，目标在于减少冗余工作量与通信/同步开销。
- **局部性（Locality）**：采用**多级分层实现**以匹配硬件存储层级（例如 CUDA 中每个 Block 的局部扫描完全在片上共享内存中完成）。
- **算法异构性（Heterogeneity in algorithm）**：在机器的不同硬件层级选用**不同的扫描策略**——例如 CUDA 在 Warp 内采用 Hillis-Steele SIMD 扫描，而在 Warp 间与 Block 间采用分层汇总扫描；少核 CPU 则主要依托高局部性的串行扫描分块实现。

---

## 四、并行分段扫描：Segmented Scan（Slides 26–31）

### 4.1 动机与问题定义（Slides 27–28）

实际工程中存在大量**嵌套序列（sequence of sequences）**上的计算：

- **图计算**：对图中的每个顶点 $v$，遍历与 $v$ 相连的每条边 $e$。
- **粒子模拟**：对每个粒子 $p$，遍历距离 $p$ 在半径 $D$ 以内的所有邻近粒子。
- **文本处理**：对文档集合中的每篇文档 $d$，遍历 $d$ 中的每个单词。

这类问题虽然包含两层可挖掘的并行性，但其结构高度**不规则（irregular）**：不同顶点的邻接边数、不同粒子的邻居数、不同文档的词数可能差异悬殊。

**分段扫描（Segmented scan，Slide 28）**是普通扫描的推广，能够**同时对输入序列中多个连续划分的子段（partitions）各自独立执行扫描**。例如：

```text
let A = [[1, 2], [6], [1, 2, 3, 4]]
let ⊕ = +
segmented_scan_exclusive(⊕, A) = [[0, 1], [0], [0, 1, 3, 6]]
```

为了将嵌套序列展平为一维规则数组，通常采用简洁的**起始标志位（start-flag）表示法**：每个子段的第一个元素对应 `flag = 1`，其余元素对应 `flag = 0`。例如对于嵌套序列 `A = [[1, 2, 3], [4, 5, 6, 7, 8]]`：

```text
flag: 1 0 0 1 0 0 0 0
data: 1 2 3 4 5 6 7 8
```

### 4.2 工作高效分段扫描算法与执行图解（Slides 29–31）

当 $\oplus = +$ 时，工作高效排他分段扫描（Work-efficient segmented scan）的伪代码如下（Slide 29）：

```text
// Up-sweep:
for d=0 to (log2n - 1) do:
   forall k=0 to n-1 by 2^(d+1) do:
     if flag[k + 2^(d+1) - 1] == 0:
        data[k + 2^(d+1) - 1] = data[k + 2^d - 1] + data[k + 2^(d+1) - 1]
     flag[k + 2^(d+1) - 1] = flag[k + 2^d - 1] || flag[k + 2^(d+1) - 1]

// Down-sweep:
data[n-1] = 0
for d=(log2n - 1) down to 0 do:
   forall k=0 to n-1 by 2^(d+1) do:
     tmp = data[k + 2^d - 1]
     data[k + 2^d - 1] = data[k + 2^(d+1) - 1]
     if flag_original[k + 2^d] == 1:       # must maintain copy of original flags
        data[k + 2^(d+1) - 1] = 0          # start of segment
     else if flag[k + 2^d - 1] == 1:
        data[k + 2^(d+1) - 1] = tmp
     else:
        data[k + 2^(d+1) - 1] = tmp + data[k + 2^(d+1) - 1]
     flag[k + 2^d - 1] = 0
```

算法核心要点：
- **上扫阶段**：仅当右子节点所在子树尚未包含段边界（`flag[right] == 0`）时，才将左子节点的值累加进右子节点；同时通过逻辑或 `||` 将段起始标志向上传播到父节点（`flag[right] = flag[left] || flag[right]`），记录整棵子树内是否存在段边界。
- **下扫阶段**：必须保留一份原始标志数组 `flag_original`。当右子树的第一个元素恰好是新段起点（`flag_original[k + 2^d] == 1`）时，向其写入单位元 `0`；否则若左子树内部包含段起点（`flag[k + 2^d - 1] == 1`），说明左子树的累计和 `tmp` 已属于当前段，直接传递 `tmp` 而不再叠加父节点传来的更早段的值；否则正常传递 `tmp + data[right]`。最后清除用过的 `flag[k + 2^d - 1] = 0`。

![工作高效排他分段扫描在 16 个元素上的完整追踪图：四个分段起点位于索引 0、5、8、10（灰色阴影列及红色 1 标志）。上扫阶段遇到标志位为 1 的右子树时阻断跨段累加（蓝色垂直箭头），并向上传递红色标志；下扫阶段在段起点处强制置零（蓝色 0），最终原地输出四个独立子段的排他前缀和 `[0, a0, a0-1, a0-2, a0-3 | 0, a5, a5-6 | 0, a8 | 0, a10, a10-11, a10-12, a10-13, a10-14]`](/assets/images/dataparallel_s30.png)

**Scan 与 Segmented Scan 小结（Slide 31）**：
- **Scan**：理论上拥有线性于元素数量的并行度；实践中必须善用局部性，只挖掘刚好填满执行资源的并行度，并在不同硬件层级组合异构策略。
- **Segmented Scan**：能够将不规则数据结构（例如列表的列表）上的计算转化为**规则的、数据并行**的执行形态。

---

## 五、Gather / Scatter、稀疏矩阵乘与高级序列原语（Slides 32–39）

### 5.1 Gather 与 Scatter 原语及硬件指令支持（Slides 32–34）

`gather`（聚集）与 `scatter`（散射）是实现非连续间接访存的关键数据并行原语：

- **`gather(index, input, output)`**：按 `index` 序列指定的下标从 `input` 中收集数据，即 `output[i] = input[index[i]]`。
  - 幻灯片示例（Slide 33）：从 16 元素 `data_seq` 中按 `index_seq = [3, 12, 4, 9, 9, 15, 13, 0]` 收集 8 个元素填入 `output_seq`。
- **`scatter(index, input, output)`**：按 `index` 序列指定的目标下标将 `input` 中的数据写散到 `output`，即 `output[index[i]] = input[i]`。
  - 幻灯片示例（Slide 33）：将 8 元素 `data_seq` 按 `index_seq = [3, 0, 4, 7, 1, 12, 9, 14]` 写入 16 元素 `output_seq` 的对应槽位。

**硬件机器指令支持现状（Slide 34）**：
- 以向量寄存器指令 `gather(R1, R0, mem_base)` 为例，硬件依据索引向量 `R0` 从基地址 `mem_base` 的内存缓冲区抓取数据到结果向量 `R1`。
- **CPU**：Intel 在 2013 年的 **AVX2** 中引入了硬件 SIMD `gather` 指令，但 AVX2 不支持 SIMD `scatter`（必须退化为标量循环）；随后的 **AVX-512** 补齐了硬件 `scatter` 指令。
- **GPU**：GPU 硬件原生支持 `gather` 与 `scatter` 访存语义。
- **性能警示**：尽管存在硬件支持，但相比连续向量的加载/存储（contiguous load/store），`gather` 与 `scatter` 依然是开销高昂的操作。

### 5.2 实战案例：用 Gather + Segmented Scan 实现稀疏矩阵向量乘（SpMV）（Slides 35–36）

在稀疏矩阵向量乘法 $y = A x$ 中，矩阵 $A$ 的绝大多数元素为零。虽然按行并行计算每行的点积在概念上很简单，但**每行非零元素数量差异极大**，会严重破坏宽 SIMD / GPU Warp 的执行效率。

采用经典的**压缩稀疏行（Compressed Sparse Row, CSR）**存储格式，以如下 $4 \times 4$ 矩阵为例（Slide 36）：

$$A = \begin{bmatrix} 3 & 0 & 1 & 0 \\ 0 & 2 & 0 & 0 \\ 0 & 0 & 4 & 0 \\ 0 & 2 & 6 & 8 \end{bmatrix}, \quad x = [x_0, x_1, x_2, x_3]^T$$

其 CSR 展平表示为：
- `values = [ [3, 1], [2], [4], [2, 6, 8] ]`（展平为 `[3, 1, 2, 4, 2, 6, 8]`）
- `cols = [ [0, 2], [1], [2], [1, 2, 3] ]`（展平为 `[0, 2, 1, 2, 1, 2, 3]`）
- `row_starts = [0, 2, 3, 4]`

借助数据并行原语，整场 SpMV 可分解为 **5 个完全规则的数据并行步骤**：

1. **Gather**：依据 `cols` 从向量 $x$ 中收集对应元素，`gathered[i] = x[cols[i]]`：
   `gathered = [x0, x2, x1, x2, x1, x2, x3]`
2. **Map（逐元素乘法）**：对所有非零元素执行乘法，`products[i] = values[i] * gathered[i]`：
   `products = [3x0, x2, 2x1, 4x2, 2x1, 6x2, 8x3]`
3. **构造标志向量**：根据 `row_starts` 生成段起始标志 `flags`：
   `flags = [1, 0, 1, 1, 1, 0, 0]`
4. **包含分段扫描（Inclusive Segmented Scan）**：对 `(products, flags)` 执行加法包含分段扫描：
   `[3x0, 3x0+x2, 2x1, 4x2, 2x1, 2x1+6x2, 2x1+6x2+8x3]`
5. **提取段尾结果**：取出每个分段的最后一个元素，即得最终结果向量 $y$：
   `y = [3x0+x2, 2x1, 4x2, 2x1+6x2+8x3]`

### 5.3 将 Scatter 转化为 Sort + Segmented Scan（Slides 37–38）

**特例：置换型 Scatter（Slide 37）**：当 `index` 中的元素互不相同且覆盖全部输出位置（即 `scatter` 是一个置换 / permutation）时，可以直接通过对 `(index, input)` 按 `index` 排序来完成 `scatter`：

```text
scatter(index, input, output) {
  output = sort input sequence by values in index sequence
}
```

例如 `input = [3, 8, 4, 6, 3, 9, 2, 8]`、`index = [0, 2, 1, 4, 3, 6, 7, 5]`，按 `index` 排序后直接得到 `output = [3, 4, 8, 3, 6, 8, 9, 2]`。

**一般情况：带冲突的原子聚合 `scatterOp`（Slide 38）**：当 `index` 中存在重复下标时，并行执行如下操作会产生写冲突，传统做法需要依赖原子操作（如 `atomicAdd(output[index[i]], input[i])`）：

```c
for all elements in sequence
    output[index[i]] = atomicOp(output[index[i]], input[i])
```

利用数据并行原语，可以彻底消除细粒度原子争用！以 `index = [1, 1, 0, 2, 0, 0]` 为例：

1. **Step 1（按键排序）**：将 `input` 序列按照 `index` 的值排序：
   - 排序后的索引：`[0, 0, 0, 1, 1, 2]`
   - 按索引重排后的输入：`[input[2], input[4], input[5], input[0], input[1], input[3]]`
2. **Step 2（标记段起点）**：并行比较相邻元素，找出每个相同索引区间的起始位置：
   - `starts = [1, 0, 0, 1, 0, 1]`
3. **Step 3（分段扫描归约）**：对各区间执行以 `op` 为运算符的分段扫描，取出每段末尾即得各目标槽位的聚合值：
   - `[op(op(input[2], input[4]), input[5]), op(input[0], input[1]), input[3]]`

### 5.4 更多高级序列原语（Slide 39）

除上述原语外，数据并行框架中还有三类高频基础原语：

- **`Group by key`（按键分组）**：签名 `Seq (key, T) -> Seq (key, Seq T)`，将拥有相同 `key` 的元素聚集为嵌套子序列。
  - 示例：输入 `[(1,3), (2,8), (2,4), (1,6), (3,3), (1,9), (1,2), (2,8)]`，分组后得到 `(1, [3, 6, 9, 2])`、`(2, [8, 4, 8])`、`(3, [3])`。
- **`Filter`（过滤 / 流压缩）**：移除序列中不满足谓词条件 `f` 的元素。
  - 示例：输入 `[3, 8, 4, 6, 3, 9, 2, 8]`，若 `f()` 滤除奇数元素，输出 `[8, 4, 6, 2, 8]`。
- **`Sort`（排序）**：对序列按键值重排（常用基数排序 Radix Sort 或双调排序等并行排序实现）。

---

## 六、综合工程案例：粒子均匀网格构建与并行直方图（Slides 40–49）

### 6.1 案例一：GPU 上构建 100 万粒子的均匀网格（Slides 40–46）

**问题描述（Slides 40–41）**：将 100 万（1M）个二维点粒子按照空间坐标放入一个 **16 单元（$4 \times 4$）均匀网格（uniform grid）**中，本质上是构建一个“由列表组成的二维数组（2D array of lists）”。在 **N-body 问题**中，为了寻找给定粒子半径 $R$ 内的所有邻近粒子，只需将粒子放入边长为 $R$ 的网格单元中，随后仅需检查周围邻近单元内的粒子即可。回顾 V100 GPU 规模：每 SM 最多 2048 个 CUDA 线程，共 80 个 SM。

下面逐一对比五种并行实现方案的优劣：

#### 方案 1：按粒子并行 + 全局单锁（Slide 42）

为每个粒子分配一个 CUDA 线程，计算所属单元后通过全局锁向对应列表追加：

```c
list cell_list[16];    // 2D array of lists
lock cell_list_lock;
for each particle p          // in parallel
   c = compute cell containing p
   lock(cell_list_lock)
   append p to cell_list[c]
   unlock(cell_list_lock)
```

- **致命缺陷**：**极端锁争用（massive contention）**——成千上万个线程争抢同一把全局锁，程序彻底退化为串行。

#### 方案 2：按粒子并行 + 每单元细粒度锁（Slide 43）

将单把全局锁拆分为 16 把每单元独立锁 `cell_list_lock[16]`：

```c
list cell_list[16];    // 2D array of lists
lock cell_list_lock[16];
for each particle p          // in parallel
   c = compute cell containing p
   lock(cell_list_lock[c])
   append p to cell_list[c]
   unlock(cell_list_lock[c])
```

- **分析**：若粒子在二维空间均匀分布，争用相比方案 1 下降约 $16\times$；但在拥有数万并发线程的 GPU 上，每个单元锁仍面临极高争用（且若粒子聚集在少数单元中将急剧恶化）。

#### 方案 3：按网格单元并行（Slide 44）

将工作按 16 个网格单元分解，每个单元独立遍历所有粒子并筛选落入本单元的粒子：

```c
list cell_lists[16];      // 2D array of lists
for each cell c           // in parallel
   for each particle p    // sequentially
       if (p is within c)
          append p to cell_lists[c]
```

- **优点**：完全消除了写争用与同步开销。
- **双重致命缺陷**：
  1. **并行度严重不足**：仅有 16 个并行任务，远无法填满需要数千独立任务的 GPU。
  2. **工作低效（Work-inefficient）**：粒子归属判定被重复执行了 $16\times$。

#### 方案 4：分块构造局部网格 + 最终归并（Slide 45）

并行生成 $N$ 份“局部网格”（例如创建 $N$ 个 Thread Block，数量不少于 SM 核数），同一 Block 内的线程在更快的片上 **CUDA Shared Memory** 中更新本 Block 的局部网格，最后合并 $N$ 份局部网格：

- **优点**：争用降低为原来的 $1/N$，且块内共享内存同步开销远低于全局内存。
- **代价**：需要在计算末尾执行额外的 $N$ 份网格归并工作；且显存占用扩大为 $N$ 份列表网格而非 1 份。

#### 方案 5：纯数据并行方案（Slide 46）

彻底摆脱细粒度锁，用三步规则数据并行操作完成构建。以 6 个粒子（编号 `0..5`）为例：

1. **Step 1（`map`）**：对所有粒子并行计算其所属网格编号 `grid_cell`：
   - `particle_index`: `[0, 1, 2, 3, 4, 5]`
   - `grid_cell`: `[9, 6, 6, 4, 6, 4]`
2. **Step 2（`sort`）**：以 `grid_cell` 为键执行排序，同时联动置换 `particle_index` 数组：
   - 排序后 `grid_cell`: `[4, 4, 6, 6, 6, 9]`
   - 排序后 `particle_index`: `[3, 5, 1, 2, 4, 0]`
3. **Step 3（并行寻找每个单元的起止索引）**：为排序后数组的每个位置启动一个线程（拥有唯一 `thread_index`），检查相邻元素变化来写入 `cell_starts` 与 `cell_ends`（左闭右开区间，not inclusive）：

```c
this_cell = grid_cell[thread_index];
prev_cell = grid_cell[thread_index-1];
if (thread_index == 0)              // special case for first cell
    cell_starts[this_cell] = 0;
else if (this_cell != prev_cell) {
    cell_starts[this_cell] = thread_index;
    cell_ends[prev_cell] = thread_index;
}
if (thread_index == numParticles-1) // special case for last cell
    cell_ends[this_cell] = thread_index+1;
```

对上述示例执行后得到：单元 4 对应 `[0, 2)`，单元 6 对应 `[2, 5)`，单元 9 对应 `[5, 6)`。

**工程权衡（Slide 46）**：数据并行方案既保持了海量并发度，又彻底消除了细粒度同步；但其代价是引入了一次**全局排序**以及对数据的**多遍扫描（消耗更多访存带宽）**。

### 6.2 案例二：仅用 Map 与 Sort 实现大规模并行直方图（Slides 47–49）

考虑对输入数组 `input[N]` 统计直方图（Slide 47），串行实现为：

```c
int f(float value);            // maps array values to histogram bin id's
float input[N];
int histogram_bins[NUM_BINS];  // assume bins are initialized to 0
for (int i=0; i<N; i++) {
   histogram_bins[f(input[i])]++;
}
```

**挑战**：如何仅借助 `map()` 和 `sort()` 构造一个大规模并行的直方图实现？

**数据并行直方图实现——第 1 部分（Slide 48）**：

```c
void compute_bin(float* input, int* bin_ids) {
   bin_ids[thread_index] = f(input[thread_index]);
}

void find_starts(int* bin_ids, int* bin_starts) {
   if (thread_index == 0 || bin_ids[thread_index] != bin_ids[thread_index-1])
      bin_starts[bin_ids[thread_index]] = thread_index;
}

float input[N];
int   histogram_bins[NUM_BINS];
// temporary buffers
int   bin_ids[N];            // bin_ids[i] = id of bin that element i goes in
int   sorted_bin_idx[N];
int   bin_starts[NUM_BINS];  // initialized to -1

// map f onto input sequence to get bin ids of all elements
launch<<<N>>>compute_bin(input, bin_ids);

// find starting point of each bin in sorted list
sort(N, bin_ids, sorted_bin_ids);
launch<<<N>>>find_starts(sorted_bin_ids, bin_starts);

// compute bin sizes (see definition of bin_sizes() on next slide)
launch<<<NUM_BINS>>>bin_sizes(bin_starts, histogram_bins, N, NUM_BINS);
```

*(注：上述代码中假设 `thread_index` 为每次 Kernel 调用关联的全局线程编号。)*

**数据并行直方图实现——第 2 部分（Slide 49）**：计算每个桶的元素个数时存在一个**棘手的边界情况（tricky edge case）**——如果紧邻的下一个桶为空（其 `bin_starts` 仍为初始值 `-1`），必须继续向后搜索直到找到下一个非空桶，或到达桶数组末尾（此时用 `num_items` 作为上界）：

```c
// launched with one thread per output bin
void bin_sizes(int* bin_starts, int* histogram_bins, int num_items, int num_bins) {
   if (bin_starts[thread_index] == -1) {
       histogram_bins[thread_index] = 0;    // no items in this bin
   } else {
       // find start of next bin in order to determined size of current bin
       // Tricky edge case: if the next bin is empty, then must search
       // forward to find the next non-empty bin
       int next_idx = thread_index+1;
       while(next_idx < num_bins && bin_starts[next_idx] == -1)
          next_idx++;
       if (next_idx < num_bins)
          histogram_bins[thread_index] = bin_starts[next_idx] - bin_starts[thread_index];
       else
          histogram_bins[thread_index] = num_items - bin_starts[thread_index];
   }
}
```

---

## 七、全讲总结与现代数据并行生态（Slides 50–51）

### 7.1 数据并行思维的三大特征与核心代价（Slide 50）

- **核心范式**：用简洁、高度可并行且已有高效底层实现的操作（作用在大规模数据集合上）来表达复杂算法。
- **核心优势 1**：将**不规则并行（irregular parallelism）转化为规则并行（regular parallelism）**。
- **核心优势 2**：将**细粒度同步（fine-grained synchronization）转化为粗粒度同步（coarse synchronization）**（例如 Kernel 间的屏障同步）。
- **核心代价**：绝大多数数据并行方案需要对数据进行**多遍读写（multiple passes over data）**，因此极度**消耗访存带宽（bandwidth hungry）**。

### 7.2 现代并行与分布式系统的基石（Slide 51）

数据并行原语构成了当今众多主流并行与分布式计算框架的底层基石：

- **CUDA Thrust 库**：提供完整的 GPU 数据并行算法族，包括 Searching（二分/向量搜索）、Copying（Gathering/Scattering）、Reductions、Merging、Reordering（Partitioning / Stream Compaction）、Prefix Sums（含 Segmented Prefix Sums）、Set Operations 与 Sorting。
- **Pandas DataFrame 操作**：表格数据上的列式向量化与 `groupby`/`filter` 原语。
- **JAX**：以 `vmap`、函数式张量变换为核心的可微并行计算框架。
- **Apache Spark / Hadoop**：以 RDD（弹性分布式数据集）变换为核心的分布式数据并行体系（涵盖 `map`、`filter`、`flatMap`、`sample`、`groupByKey`、`reduceByKey`、`union`、`join`、`cogroup`、`crossProduct`、`mapValues`、`sort`、`partitionBy` 等变换原语）。

![现代并行与分布式系统中的数据并行生态全景：展示 CUDA Thrust 算法目录树（含 Gathering/Scattering、Stream Compaction、Segmented Prefix Sums 等）、JAX、Pandas 与 Apache Spark RDD 变换原语表（`map`、`filter`、`flatMap`、`groupByKey`、`reduceByKey`、`join` 等）](/assets/images/dataparallel_s51.png)
