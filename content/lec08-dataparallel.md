本讲对应 Stanford CS149（Fall 2025）第 8 讲 **Data-Parallel Thinking**（数据并行思维），共 51 页幻灯片（`08_dataparallel.pdf`）。在此前的课程中，我们习惯从“工作线程做什么”与“如何向工作线程分配任务”的视角设计并行程序；本讲将切换至更高层次的声明式抽象——**以作用在数据序列上的核心原语来表达并行算法**，系统覆盖 `map`、`filter`、`fold / reduce`、`scan`（含 Hillis-Steele 步长倍增法、Blelloch 工作高效算法、双核共享内存优化及 GPU Warp / Block / Grid 多级实现）、`segmented scan`、`gather / scatter`、`sort` 与 `groupBy`，并通过稀疏矩阵向量乘（SpMV）、N-body 粒子均匀网格构建和并行直方图三个典型案例，展示如何将不规则并行与细粒度同步转化为规则的数据并行与粗粒度同步，同时剖析数据并行方法在多趟访存带宽上的核心权衡。

---

## 一、课程主题、并行动机与数据并行模型（Slides 1–7）

### Slide 01 · 第 8 讲：数据并行思维

![Slide 01：Lecture 8 Data-Parallel Thinking 标题页](/assets/slides/lec08/slide-01.jpg)

- **课程名称**：Parallel Computing（并行计算），Stanford CS149, Fall 2025
- **本讲标题**：Lecture 8: Data-Parallel Thinking（第 8 讲：数据并行思维）

---

### Slide 02 · 今日主题：以序列原语表达并行算法

![Slide 02：今日主题——用数据序列上的操作描述算法](/assets/slides/lec08/slide-02.jpg)

- 截至目前，你已经习惯从“工作单元执行什么（what workers do）”以及“如何把工作分配给工作单元（assigning work to workers）”的角度来思考并行编程。
- 今天，我希望你换一种视角，转而**通过作用在数据序列（sequences of data）上的操作来描述算法**：
  - `map`（映射）
  - `filter`（过滤）
  - `fold / reduce`（折叠 / 归约）
  - `scan / segmented scan`（扫描 / 分段扫描）
  - `sort`（排序）
  - `groupBy`（分组）
  - `join`（连接）
  - `partition / flatten`（划分 / 展平）
- **核心思想**：上述操作都已经存在高性能的并行实现。因此，基于这些原语编写的程序，通常都能在并行机器上高效运行 `*`。

> 页底脚注：`* if you can avoid being bandwidth bound`（前提是你能避免陷入访存带宽瓶颈）。

---

### Slide 03 · 动机：为什么应用必须暴露海量并行度

![Slide 03：动机——充分利用多核、集群、SIMD 与 GPU 架构](/assets/slides/lec08/slide-03.jpg)

- **为什么一个应用程序必须暴露出极其庞大的并行度？**
- 为了充分利用大规模的计算核心与并行执行资源：
  - **高核心数机器**（High-core count machines）
  - **多台机器组成的集群**（Many machines，例如云端的多机集群）
  - **SIMD 向量处理 + 硬件多线程核心**（SIMD processing + multi-threaded cores）需要更高量级的并行度才能同时填满向量通道并隐藏延迟
  - **GPU 架构**需要极其庞大的并行度才能发挥硬件算力

---

### Slide 04 · 回顾：NVIDIA V100 GPU 的硬件规模

![Slide 04：回顾 V100 GPU 的几何结构与硬件参数](/assets/slides/lec08/slide-04.jpg)

回顾 **NVIDIA V100 GPU** 的芯片结构与计算规模：

| 硬件参数 | V100 规格指标 |
| :--- | :--- |
| 时钟频率 | $1.245\text{ GHz}$ clock |
| SM 核心数量 | 每颗芯片 $80$ 个 SM 核心 |
| FP32 乘加（mul-add）ALU 数量 | $80 \times 4 \times 16 = 5{,}120$ 个 fp32 mul-add ALUs |
| 单精度峰值算力 | $12.7\text{ TFLOPs}$ `*`（`*` 注：一次乘加计为 $2\text{ FLOPs}$） |
| 芯片级交错驻留 Warp 上限 | 最多 $80 \times 64 = 5{,}120$ 个交错执行的 Warp（每芯片 $163{,}840$ 个 CUDA 线程） |
| 片上共享 L2 缓存 | $6\text{ MB}$ |
| GPU 显存容量与带宽 | $16\text{ GB}$，访存带宽 $900\text{ GB/sec}$ |

**图示说明**：图中上方矩形代表 V100 芯片上阵列排布的 $80$ 个 SM 核心（每个 SM 内含多个橙色执行上下文与蓝色 SIMD 执行单元），所有 SM 共享底部 $6\text{ MB}$ 的 L2 Cache，并通过 $900\text{ GB/sec}$ 的双向高带宽总线连接片外 $16\text{ GB}$ GPU 显存。

**底部红色警示总结**：这颗芯片能够并发执行多达 $163{,}840$ 个 CUDA 线程！（幻灯片底部红字标注为 `163,860`，系原文微小笔误。）**如果程序未能暴露出足够庞大的并行度，且不具备较高的算术强度（arithmetic intensity），它就无法在 GPU 上高效运行！**

---

### Slide 05 · 理解依赖关系是并行编程的关键

![Slide 05：操作间的数据依赖关系与计算 DAG 示例](/assets/slides/lec08/slide-05.jpg)

- 并行编程的核心环节之一，是理解**操作与操作之间何时存在依赖关系**（dependencies）。
- **不存在依赖关系，就意味着具备并行执行的潜力**。

以幻灯片下方的三行代码及其右侧的数据流有向无环图（DAG）为例：

```c
x = a + b;
y = b * 7;
z = (x - y) * (x + y);
```

**计算依赖图解读**：
1. **输入层**：操作数 `a`、`b` 与常量 `7`（其中 `b` 同时流入 `+` 和 `*` 两个节点）。
2. **第一级并行节点**：左侧执行 `a + b`（得到 `x`），右侧执行 `b * 7`（得到 `y`）；两者互不依赖，可同时并行执行。
3. **第二级并行节点**：`x` 与 `y` 交叉流入下一层的 `-`（计算 `x - y`）与 `+`（计算 `x + y`）；这两个运算彼此独立，也可并行执行。
4. **最终汇合节点**：将上一层的两个结果送入 `*` 节点相乘，输出最终结果 `z`。

---

### Slide 06 · 数据并行模型

![Slide 06：数据并行模型概述与 NumPy 向量加法示例](/assets/slides/lec08/slide-06.jpg)

- 将计算组织为**作用在元素序列（sequences of elements）上的操作**。
  - 例如：对一个序列中的所有元素执行相同的函数。
- 一个广为人知的现代示例是 **NumPy** 中的向量表达式：`C = A + B`（其中 `A`、`B` 和 `C` 是长度相同的向量）。

---

### Slide 07 · 核心数据类型：序列

![Slide 07：核心数据类型——序列及其在不同语言中的抽象](/assets/slides/lec08/slide-07.jpg)

- **定义**：元素的有序集合（ordered collection of elements）。
- **常见编程语言与框架中的对应类型**：
  - 类 C++ 语言：`Sequence<T>`
  - Scala 列表：`List[T]`
  - Python：Pandas Dataframes
  - PyTorch / JAX：Tensors（$N$ 维序列）
  - 函数式语言（如 Haskell）：`seq T`
- **重要特性**：与传统数组不同，程序**只能通过一组特定的高阶操作原语**来访问序列中的元素，而不能直接对单个元素进行随机下标访问。这种受限访问契约屏蔽了底层存储布局与遍历顺序，从而为运行时系统的自动并行化与重排调度创造了条件。

---

## 二、基础序列原语：Map、Fold 与 Scan（Slides 8–12）

### Slide 08 · Map 原语：定义、类型签名与跨语言示例

![Slide 08：Map 高阶函数定义、C++ 与 Haskell 示例及数据流图](/assets/slides/lec08/slide-08.jpg)

- **高阶函数**（Higher order function）：以另一个函数作为参数的函数。
- 将一个**无副作用（side-effect free）的一元函数** `f :: a -> b` 应用于输入序列的每一个元素，生成一个与输入等长的输出序列。
- **在函数式语言（例如 Haskell）中的类型签名**：
  - `map :: (a -> b) -> seq a -> seq b`
- **在 C++ 标准库中的对应接口**：

```cpp
template<class InputIt, class OutputIt, class UnaryOperation>
OutputIt transform(InputIt first1, InputIt last1, OutputIt d_first,
                   UnaryOperation unary_op);
```

- **在 JAX 中**：`vmap`

**对比代码示例**（将每个元素加 $10$）：

```cpp
// C++
int f(int x) { return x + 10; }

int a[] = {3, 8, 4, 6, 3, 9, 2, 8};
int b[8];
std::transform(a, a+8, b, f);
// 参数含义：a = 输入起始迭代器（Input start iterator），
//          a+8 = 输入结束迭代器（Input end iterator），
//          b = 输出起始迭代器（Output start iterator）
```

```haskell
-- Haskell
a = [3, 8, 4, 6, 3, 9, 2, 8]
f x = x + 10
b = map f a
```

**右侧数据流图解**：
- **高层抽象视图**（右上）：红色输入序列 `[3, 8, 4, 6, 3, 9, 2, 8]` 经过灰色模块 `map f`，整体映射为绿色输出序列 `[13, 18, 14, 16, 13, 19, 12, 18]`。
- **逐元素并行视图**（右下）：$8$ 个输入元素各自独立地通过一个 `f` 计算节点，彼此之间没有任何横向数据依赖，直接输出对应的 $8$ 个绿色结果。

---

### Slide 09 · 并行化 Map

![Slide 09：为什么以及如何并行化 Map 操作](/assets/slides/lec08/slide-09.jpg)

- 由于 `f :: a -> b` 是一个纯函数（无副作用），因此以任意顺序将 `f` 应用于序列中的所有元素，都不会改变程序的输出结果。
- 由此，`map` 的底层实现拥有充分的自由度，可以按最适合硬件的方式对序列元素的处理过程进行重排或并行化。

**并行实现伪代码**：

```text
map f s =
    partition sequence s into P smaller sequences
    for each subsequence s_i (in parallel)
        out_i = map f s_i
    out = concatenate out_i's
```

即将序列 $s$ 划分为 $P$ 个较小的子序列 $s_i$，并行地对每个子序列执行 `map f s_i`，最后将各段结果 `out_i` 拼接为完整输出 `out`。

---

### Slide 10 · Fold（左折叠）

![Slide 10：Fold（左折叠）定义、类型签名、Scala 接口及串行累加链图示](/assets/slides/lec08/slide-10.jpg)

- 将一个二元运算 `f` 依次应用于序列中的每个元素和当前的累计值（accumulated value）。
  - 计算由一个类型为 `b` 的初始值（initial value）作为起点。
- **类型签名**：
  - `f :: (b, a) -> b`
  - `fold :: b -> ((b, a) -> b) -> seq a -> b`
    - 第 1 个参数 `b`：初始元素（Initial element）
    - 第 2 个参数 `(b, a) -> b`：用于折叠的二元函数（Function to fold）
    - 第 3 个参数 `seq a`：输入序列（Input sequence）
    - 返回值 `b`：最终标量输出（Output）
- **例如在 Scala 中**：

```scala
def foldLeft[A, B](init: B, f: (B, A) => B, l: List[A]): B
```

**底部图示解读**（以 `fold 10 +` 作用在 `[3, 8, 4, 6, 3, 9, 2, 8]` 上为例）：
- **左图（抽象视图）**：红色输入序列 `[3, 8, 4, 6, 3, 9, 2, 8]` 经 `fold 10 +` 归约输出单个绿色结果 `53`。
- **右图（逐步执行链）**：从初始值 `10` 开始，从左到右严格串行地执行 $8$ 次加法：
  `10 -> 13 -> 21 -> 25 -> 31 -> 34 -> 43 -> 45 -> 53`。每一步都依赖前一步的累计结果。

---

### Slide 11 · 并行 Fold

![Slide 11：并行 Fold——分段局部折叠与组合器树状归约](/assets/slides/lec08/slide-11.jpg)

- 将 `f` 应用于每个元素与累计值，并实现并行化：
  - 除了二元函数 `f` 之外，还需要额外提供一个二元**组合器（combiner）函数** `comb` `*`
  - 由类型为 `b` 的初始值作为种子，且该初始值**必须是 `f` 和 `comb` 的单位元（identity）**
- **类型签名**：
  - `f :: (b, a) -> b`
  - `comb :: (b, b) -> b`
  - `fold_par :: b -> ((b, a) -> b) -> ((b, b) -> b) -> seq a -> b`

**树状归约图示解读**：
1. **分片并行局部折叠**：将输入序列切分为 $4$ 个子序列（每段 $8$ 个红色元素）。各分段均以单位元 `id` 为起点，独立、并行地调用 `f` 完成段内左折叠，分别产出 $4$ 个绿色局部累计值。
2. **组合器树状合并**：使用 `comb` 对 $4$ 个局部累计值进行两两归约（第 1 层两次 `comb` 合并为 $2$ 个中间值，第 2 层一次 `comb` 合并为最终结果）。

> 页底脚注：`* No need for comb if f :: (b, b) -> b is an associative binary operator`（如果 `f :: (b, b) -> b` 本身就是一个满足结合律的二元运算符，则无需单独提供 `comb`）。

---

### Slide 12 · Scan（前缀扫描）

![Slide 12：Scan 定义、类型签名、包含式扫描示例与串行实现](/assets/slides/lec08/slide-12.jpg)

- **二元运算符要求**：`f :: (a, a) -> a`（必须为**满足结合律的二元运算**，associative binary op）。
- **类型签名**：`scan :: a -> ((a, a) -> a) -> seq a -> seq a`

**图示示例**：对输入序列 `[3, 8, 4, 6, 3, 9, 2, 8]` 执行包含式加法扫描 `scan_inclusive +`，输出等长序列 `[3, 11, 15, 21, 24, 33, 35, 43]`。

**串行参考代码**：

```c
float op(float a, float b) { ... }

scan_inclusive(float* in, float* out, int N) {
    out[0] = in[0];
    for (i = 1; i < N; i++)
        out[i] = op(out[i-1], in[i]);
}
```

- **另一种形式：“不包含式扫描”（scan exclusive）**：`out[i]` 存储的是在 `in[i]` 之前、但**不包含** `in[i]` 在内的所有元素的扫描结果。

---

## 三、并行扫描算法与多级硬件实现（Slides 13–25）

### Slide 13 · 章节过渡：并行扫描

![Slide 13：Parallel Scan 章节过渡页](/assets/slides/lec08/slide-13.jpg)

本页为章节标题页：**Parallel Scan**（并行扫描）。从表面上看，`out[i] = op(out[i-1], in[i])` 存在明显的循环携带依赖（loop-carried dependency）；接下来我们将借助运算的结合律打破串行链，系统探讨并行扫描的理论算法与真实硬件实现。

---

### Slide 14 · 数据并行扫描的数学定义

![Slide 14：包含式扫描、不包含式扫描与前缀和的形式化定义](/assets/slides/lec08/slide-14.jpg)

设输入序列为：

$$A = [a_0, a_1, a_2, a_3, \dots, a_{n-1}]$$

设 $\oplus$ 为一个满足结合律的二元运算符，其单位元为 $I$。

- **包含式扫描**（Inclusive Scan）：

$$\operatorname{scan\_inclusive}(\oplus, A) = [a_0,\; a_0 \oplus a_1,\; a_0 \oplus a_1 \oplus a_2,\; \dots]$$

- **不包含式扫描**（Exclusive Scan）：

$$\operatorname{scan\_exclusive}(\oplus, A) = [I,\; a_0,\; a_0 \oplus a_1,\; \dots]$$

- 当运算符为加法 $+$ 时，$\operatorname{scan\_inclusive}(+, A)$ 即称为**前缀和**（prefix sum）：

$$\operatorname{prefix\_sum}(A) = [a_0,\; a_0 + a_1,\; a_0 + a_1 + a_2,\; \dots]$$

---

### Slide 15 · 数据并行包含式扫描（Hillis-Steele 算法）

![Slide 15：步长倍增的数据并行包含式扫描算法及其工作量与跨度分析](/assets/slides/lec08/slide-15.jpg)

本页展示了经典的步长倍增并行包含式扫描算法（Hillis-Steele 算法，以 $N = 16$ 为例；注：若要得到不包含式扫描结果，可将原向量从结果中减去，图中未展示）。

**逐轮计算过程解读**（符号 $a_{i\text{–}j}$ 表示区间 $[i, j]$ 内所有元素的归约和）：
1. **初始行**：$[a_0, a_1, a_2, \dots, a_{15}]$。
2. **第 1 轮（步长 $1$）**：每个位置 $k \ge 1$ 将左侧距离 $1$ 的元素加到自身，得到 $[a_0, a_{0\text{–}1}, a_{1\text{–}2}, a_{2\text{–}3}, \dots, a_{14\text{–}15}]$。
3. **第 2 轮（步长 $2$）**：每个位置 $k \ge 2$ 将左侧距离 $2$ 的元素加到自身，得到 $[a_0, a_{0\text{–}1}, a_{0\text{–}2}, a_{0\text{–}3}, a_{1\text{–}4}, \dots, a_{12\text{–}15}]$。
4. **第 3 轮（步长 $4$）**：每个位置 $k \ge 4$ 累加左侧距离 $4$ 的元素，前 $8$ 个元素已得到最终前缀和，后半段为 $a_{1\text{–}8}, \dots, a_{8\text{–}15}$。
5. **第 4 轮（步长 $8$）**：每个位置 $k \ge 8$ 累加左侧距离 $8$ 的元素，全部 $16$ 个位置完成包含式扫描：$[a_0, a_{0\text{–}1}, \dots, a_{0\text{–}15}]$。

**复杂度分析**：
- **工作量（Work，执行的总操作数）**：$O(N \lg N)$ —— **与 $O(N)$ 的串行算法相比不够工作高效（Inefficient compared to sequential algorithm）！**
- **跨度（Span，最长串行依赖链的长度）**：$O(\lg N)$。

---

### Slide 16 · 工作高效的并行不包含式扫描（Blelloch 算法）

![Slide 16：O(N) 工作量的并行不包含式扫描 Up-sweep 与 Down-sweep 图解](/assets/slides/lec08/slide-16.jpg)

为了将总工作量从 $O(N \lg N)$ 降至与串行算法同阶的 $O(N)$，本页展示了基于平衡二叉树的两阶段 **Blelloch 工作高效并行不包含式扫描**（仍以 $N = 16$ 为例，虚线将上下两阶段分隔）：

1. **上扫阶段（Up-sweep / 归约阶段，图上半部分）**：
   - 第 1 步（步长 $2$）：两两归约，更新奇数下标位置为 $a_{0\text{–}1}, a_{2\text{–}3}, \dots, a_{14\text{–}15}$。
   - 第 2 步（步长 $4$）：继续归约，更新下标 $3, 7, 11, 15$ 为 $a_{0\text{–}3}, a_{4\text{–}7}, a_{8\text{–}11}, a_{12\text{–}15}$。
   - 第 3 步（步长 $8$）：归约更新下标 $7, 15$ 为 $a_{0\text{–}7}, a_{8\text{–}15}$（若继续第 4 步则根节点 $a[15]$ 为总和 $a_{0\text{–}15}$，而紧接着在下扫开始前该位置会被清零，故图中虚线下方直接将末尾置 $0$）。
2. **下扫阶段（Down-sweep / 分发阶段，图下半部分）**：
   - **初始化根节点**：将数组末尾元素 `a[15]` 设为单位元 `0`。
   - **逐层向下展开**（共 $4$ 层，从步长 $8$ 递减到 $1$）：每对节点执行一次“左传右加”操作——**虚线箭头**将父节点（右端）的旧值直接复制到左子节点，**实线箭头**将左子节点的旧值与父节点的旧值相加写回右子节点：
     - 第 1 层：`a[7]` 置 `0`，`a[15]` 更新为 $0 + a_{0\text{–}7} = a_{0\text{–}7}$。
     - 第 2 层：下标 `3, 7, 11, 15` 变为 `0`, $a_{0\text{–}3}$, $a_{0\text{–}7}$, $a_{0\text{–}11}$。
     - 第 3 层：偶数跨度节点更新为 `0`, $a_{0\text{–}1}$, $a_{0\text{–}3}$, $a_{0\text{–}5}$, $a_{0\text{–}7}$, $a_{0\text{–}9}$, $a_{0\text{–}11}$, $a_{0\text{–}13}$。
     - 第 4 层：所有 $16$ 个位置得到精确的不包含式扫描结果：$[0, a_0, a_{0\text{–}1}, a_{0\text{–}2}, \dots, a_{0\text{–}14}]$。

---

### Slide 17 · 工作高效不包含式扫描的伪代码与复杂度反思

![Slide 17：工作高效不包含式扫描的 Up-sweep 与 Down-sweep 伪代码](/assets/slides/lec08/slide-17.jpg)

以二元运算 $\oplus = \text{“+”}$ 为例，Blelloch 工作高效不包含式扫描算法的伪代码如下：

**Up-sweep（上扫归约阶段）**：

```text
for d = 0 to (log2(n) - 1) do
    forall k = 0 to n - 1 by 2^(d+1) do
        a[k + 2^(d+1) - 1] = a[k + 2^d - 1] + a[k + 2^(d+1) - 1]
```

**Down-sweep（下扫分发阶段）**：

```text
x[n - 1] = 0          // 注：原页笔误写作 x[n-1]，即数组 a[n-1] = 0
for d = (log2(n) - 1) down to 0 do
    forall k = 0 to n - 1 by 2^(d+1) do
        tmp = a[k + 2^d - 1]
        a[k + 2^d - 1] = a[k + 2^(d+1) - 1]
        a[k + 2^(d+1) - 1] = tmp + a[k + 2^(d+1) - 1]
```

**算法性能追问**（幻灯片底部提出的三个关键工程问题）：
- **Work（总工作量）**：$O(N)$ —— **但是常数因子是多少？**（上扫约 $N$ 次加法、下扫约 $N$ 次加法外加交换读写，总加法次数约为 $2N$，是串行算法的约 $2$ 倍。）
- **Span（跨度）**：$O(\lg N)$ —— **但是常数因子是多少？**（上扫 $\lg N$ 步 + 下扫 $\lg N$ 步，共 $2\lg N$ 步，是 Hillis-Steele 步数的 $2$ 倍。）
- **Locality（局部性）**：`??`（随层数 $d$ 增大，步长 $2^{d+1}$ 指数级扩张，跨缓存行跳跃访问严重，空间局部性较差。）

---

### Slide 18 · 当机器只有两个核心时：审视 Blelloch 扫描

![Slide 18：将工作高效扫描算法映射到仅有两个核心 P1 和 P2 上的执行示意](/assets/slides/lec08/slide-18.jpg)

现在假设我们只在**两个处理器核心**（`P1` 与 `P2`）上实现扫描，用图中央的粗黑竖线将 $16$ 个元素一分为二：`P1` 负责 $a_0 \dots a_7$，`P2` 负责 $a_8 \dots a_{15}$。

观察直接套用 Blelloch 算法的现象：
- 在整个上扫阶段（前 3 步）与下扫阶段的最后 3 步中，`P1` 和 `P2` 实际上完全各自在自己的半区内计算，**唯一一次跨越 P1 与 P2 边界的通信**只发生在下扫第 1 步（将 `P1` 算出的 $a_{0\text{–}7}$ 传给 `P2` 并把 `0` 传给 `P1`）。
- 既然 `P1` 和 `P2` 各自都只有 1 个核心，在其各自半区内继续使用树状并行扫描不但毫无并行收益，反而白白付出了约 $2\times$ 的额外工作量与糟糕的缓存局部性！

---

### Slide 19 · 双处理器（共享内存）扫描优化实现

![Slide 19：面向双核共享内存的实用并行扫描方案及其工作量与局部性分析](/assets/slides/lec08/slide-19.jpg)

基于上一页的洞察，在只有 `P1` 和 `P2` 两个核心的共享内存机器上，更高效的做法是**在核心内部回归串行扫描，仅在跨核心处并行叠加基址**：

1. **阶段一（局部串行扫描）**：
   - `P1` 对元素 $[0\text{–}7]$ 执行连续的串行扫描；
   - `P2` 同时对元素 $[8\text{–}15]$ 执行连续的串行扫描。
2. **获取基址**：令 `base` $= a_{0\text{–}7}$（由 `P1` 在阶段一末尾顺带得出）。
3. **阶段二（双核分担基址累加）**：
   - `P1` 将 `base` 加到后半段的前半部分（元素 $a_8$ 至 $a_{8\text{–}11}$）；
   - `P2` 将 `base` 加到后半段的后半部分（元素 $a_{8\text{–}12}$ 至 $a_{8\text{–}15}$）。

**性能分析**：
- **工作量（Work）**：$O(N)$，但**常数因子降至仅 $1.5$**（阶段一合计 $N$ 次运算，阶段二仅需更新后半段 $N/2$ 个元素）。
- **数据访问特性（Data-access）**：
  - **极高的空间局部性**（连续顺序访存，contiguous memory access）。
  - 在具有非一致内存访问（NUMA）开销的大核心数系统上，`P1` 访问 $a_8$ 到 $a_{8\text{–}11}$ 可能会带来更高的跨节点访问代价；但在小规模多核系统上，其访问开销与 `P2` 访问本地内存基本相同。

---

### Slide 20 · 不包含式扫描的 CUDA SIMD 实现（Warp 级）

![Slide 20：32 宽 SIMD 执行模型下的 CUDA scan_warp 代码与数据流图](/assets/slides/lec08/slide-20.jpg)

**示例**：在 $32$ 宽 SIMD 执行模型下，以 SPMD 程序对长度为 $32$ 的数组执行不包含式扫描。

当一组 $32$ 个 CUDA 线程（一个 Warp）共同执行 `scan_warp` 时，每个线程返回元素 `idx` 对应的**不包含式扫描结果**；同时，函数执行完毕后，`ptr[]` 数组中保存的是**包含式扫描结果**。

```cuda
// idx: 调用者的 CUDA 线程索引（CUDA thread index of caller）
__device__ int scan_warp(int *ptr, const unsigned int idx)
{
    const unsigned int lane = idx % 32; // 线程在 warp 内的编号 (0..31)

    __syncwarp();
    for (int i = 0; i < 5; i++) {       // 共 5 步，因为 2^5 = 32
        int shift = 1 << i;
        if (lane >= shift) {
            int tmp1 = ptr[idx - shift];
            int tmp2 = ptr[idx];
            __syncwarp();
            ptr[idx] = tmp1 + tmp2;
            __syncwarp();
        }
    }
    return (lane > 0) ? ptr[idx - 1] : 0;
}
```

> 注：原幻灯片代码框中省略了 `if (lane >= shift)` 的闭合花括号（仅保留了 `for` 的 `}`）；此处补全结构以保证语法清晰。右下角图示对应 Hillis-Steele 步长倍增模式（步长依次为 $1, 2, 4, 8, 16$）。

幻灯片左下角提出思考题：**Work: ??**（这段代码的工作量复杂度是多少？）

---

### Slide 21 · 为什么 Warp 内反而选择工作非高效的算法

![Slide 21：分析 scan_warp 的 N lg N 工作量及其在 SIMD 架构下的指令效率优势](/assets/slides/lec08/slide-21.jpg)

揭晓上一页的答案（代码与 Slide 20 相同，展示 $32$ 宽 GPU SPMD 执行细节）：

- **Work**：$N \lg(N)$（采用的是 Hillis-Steele 步长倍增算法，而非 Blelloch 算法）。
- **为什么在 Warp 内不采用工作高效（work-efficient）的 Blelloch 算法？**
  - **工作高效的扫描算法在这一场景下并无优势，因为它会导致极低的 SIMD 通道利用率**（在树的上层，大多数 SIMD 通道处于屏蔽闲置状态，但整个 Warp 仍必须付出整条向量指令的发射与执行代价）。
  - **工作高效算法所需的指令条数反而是上述实现的 $2$ 倍以上！**（Hillis-Steele 仅需 $\lg 32 = 5$ 步，而 Blelloch 需要 $5$ 步上扫 + $5$ 步下扫以及额外的数据交换和索引计算，在固定 $32$ 宽锁步 SIMD 硬件上反而更慢。）

---

### Slide 22 · 在更大数组上构建扫描（四 Warp 线程块示例）

![Slide 22：使用 4 个 Warp 的线程块对 128 个元素执行分层扫描](/assets/slides/lec08/slide-22.jpg)

**示例**：使用包含 $4$ 个 Warp（共 $128$ 个线程）的 CUDA 线程块（thread block），完成 $128$ 个元素的扫描。

如图所示，分层执行共分三步：
1. **Warp 内并行扫描**：`warp 0`、`warp 1`、`warp 2`、`warp 3` 并行各自执行长度为 $32$ 的 SIMD 扫描，分别产生各段的局部扫描结果，并在各自末尾产出段总和：$a_{0\text{–}31}$、$a_{32\text{–}63}$、$a_{64\text{–}95}$、$a_{96\text{–}127}$。
2. **段总和汇总扫描**：将这 $4$ 个段总和收集到一块连续缓冲区中，仅由 `warp 0` 执行一次长度为 $4$ 的 SIMD 扫描，得到前缀基址数组 `base` $= [a_{0\text{–}31},\; a_{0\text{–}63},\; a_{0\text{–}95},\; a_{0\text{–}127}]$。
3. **跨 Warp 叠加基址**：`warp 1` 为其所有元素加上 `base[0]`（即 $a_{0\text{–}31}$），`warp 2` 加上 `base[1]`（即 $a_{0\text{–}63}$），`warp 3` 加上 `base[2]`（即 $a_{0\text{–}95}$）；`warp 0` 无需叠加，最终得到完整的 $128$ 元素扫描结果。

---

### Slide 23 · 多线程 + SIMD 的 CUDA 线程块扫描实现

![Slide 23：CUDA 线程块级 scan_block 完整实现代码与四步注释](/assets/slides/lec08/slide-23.jpg)

**示例**：一个 CUDA 线程块内的协作线程共同完成块内扫描（说明：我们在 Assignment 3 中提供了类似代码；该代码假设 `ptr` 指向的共享内存数组长度与每个线程块的线程数相等）。

```cuda
// idx: 调用者的 CUDA 线程索引（CUDA thread index of caller）
__device__ void scan_block(int* ptr, const unsigned int idx)
{
    const unsigned int lane    = idx % 32; // 线程在 warp 内的编号 (0..31)
    const unsigned int warp_id = idx >> 5; // warp 在线程块内的编号

    // 第 1 步：逐 Warp 局部扫描
    // （由块内所有线程执行；同一 Warp 内的线程通过共享内存缓冲区 ptr 通信）
    int val = scan_warp(ptr, idx);

    // 第 2 步：每个 Warp 的第 31 号线程将其局部扫描总和拷贝到块级共享内存前部
    if (lane == 31) ptr[warp_id] = ptr[idx];
    __syncthreads();

    // 第 3 步：对各 Warp 的局部总和执行扫描以累加基址（仅由 warp 0 执行）
    if (warp_id == 0) scan_warp(ptr, idx);
    __syncthreads();

    // 第 4 步：将基址累加到块内所有对应元素上（由块内所有线程执行）
    if (warp_id > 0)
        val = val + ptr[warp_id - 1];
    __syncthreads();

    ptr[idx] = val;
}
```

**细节说明**：之所以第 2 步可以直接复用 `ptr[warp_id]` 而不会破坏第 1 步的结果，是因为每个线程已将自己的 Warp 内不包含式扫描结果暂存在私有寄存器 `val` 中，且 `ptr[idx]`（当 `lane == 31` 时）保存的是 `scan_warp` 留在 `ptr` 中的该 Warp 包含式总和。

---

### Slide 24 · 构建百万级超大规模数组扫描（多 Kernel 启动）

![Slide 24：百万元素级 GPU 分层扫描架构——三次 Kernel Launch 流水线](/assets/slides/lec08/slide-24.jpg)

**示例**：对 $100$ 万（$1024 \times 1024 \approx 1\text{M}$）个元素执行扫描（每个 CUDA 线程块处理 $1024$ 个元素）。由于 CUDA 不提供跨线程块的全局栅栏同步，跨块扫描通过**三次独立的 Kernel 启动**（Kernel Launch）完成全局同步：

1. **Kernel Launch 1（块内并行扫描）**：并行启动 $N$ 个线程块（`Block 0 Scan`、`Block 1 Scan`、$\dots$、`Block N-1 Scan`）。每个块内部采用 Slide 23 的两级 Warp/Block 扫描（先各 Warp SIMD 扫描、再 `warp 0` 扫描块内基址、最后各 Warp 叠加基址），并将各自块的总和写入全局内存中的块总和数组。
2. **Kernel Launch 2（块总和数组扫描）**：启动单个线程块（`Block 0 scan`），对所有 $N$ 个线程块的局部总和组成的数组执行一次块级扫描，得到每个线程块的全局前缀基址。
3. **Kernel Launch 3（全局基址回加）**：并行启动 $N$ 个线程块（`Block 0 Add`、`Block 1 Add`、$\dots$、`Block N-1 Add`），将对应的全局前缀基址分别加到各自块内的所有元素上。

**底部扩展性说明**：**当元素数量超过 $100$ 万（$1024^2$）时，需要将第二阶段（Kernel Launch 2）进一步递归划分为多个线程块来执行**。

---

### Slide 25 · 扫描实现的核心设计原则总结

![Slide 25：Scan 实现的三大工程维度——并行度、局部性与算法异构性](/assets/slides/lec08/slide-25.jpg)

- **并行度（Parallelism）**
  - 理论上，扫描算法具备 $O(N)$ 的并行工作量；
  - 但在工程实践中，高效的实现**只利用刚好足以充分填满机器计算资源的并行度**；
  - 核心目标是**减少总工作量**，并**减少通信与同步开销**。
- **局部性（Locality）**
  - 采用与硬件存储层次相匹配的**多级分层实现**（例如在 CUDA 示例中，单块扫描完全在片上局部/共享内存中完成）。
- **算法异构性（Heterogeneity in algorithm）**：在机器的不同硬件层级上采用不同的扫描策略：
  - **CUDA 示例**：Warp 内部采用适合宽 SIMD 的 Hillis-Steele 算法，而跨 Warp / 跨 Block 层级采用分层归约加基址的策略。
  - **低核心数 CPU 示例**：绝大部分工作直接基于高局部性的串行扫描完成。

---

## 四、并行分段扫描（Slides 26–31）

### Slide 26 · 章节过渡：并行分段扫描

![Slide 26：Parallel Segmented Scan 章节过渡页](/assets/slides/lec08/slide-26.jpg)

本页为章节标题页：**Parallel Segmented Scan**（并行分段扫描）。接下来我们将看到如何把扫描推广到不规则的嵌套序列（序列的序列）上。

---

### Slide 27 · 为什么需要分段扫描：不规则的嵌套并行问题

![Slide 27：嵌套序列带来的两级不规则并行示例](/assets/slides/lec08/slide-27.jpg)

- **常见计算问题**：需要对“序列的序列”（sequence of sequences）执行操作。
- **典型应用场景**：
  - **图计算**：对图中的每个顶点 $v$，遍历与 $v$ 相连的每条边 $e$；
  - **粒子模拟**：对模拟系统中的每个粒子 $p$，遍历距离 $p$ 在 $D$ 以内的每个邻近粒子；
  - **文本处理**：对文档集合中的每篇文档 $d$，遍历文档 $d$ 中的每个单词。
- **双层并行与不规则挑战**：
  - 这类问题天然存在**两级并行度**（外层实体之间并行、内层元素之间并行），程序员往往希望同时加以利用。
  - 但它们高度**不规则（irregular）**：不同顶点的邻接边表长度、不同粒子的邻居数量、不同文档的词数之间往往差异悬殊，难以直接映射到规则的 SIMD 通道或均匀线程块中。

---

### Slide 28 · 分段扫描的定义与起始标志表示法

![Slide 28：分段扫描数学示例与起始标志（start-flag）展平表示](/assets/slides/lec08/slide-28.jpg)

- 分段扫描（Segmented scan）是普通扫描的推广形式。
- 它能够在输入序列的**多个连续分段（contiguous partitions）上同时独立地执行扫描**。

**运算示例**：

```text
let A = [[1, 2], [6], [1, 2, 3, 4]]
let ⊕ = +
segmented_scan_exclusive(⊕, A) = [[0, 1], [0], [0, 1, 3, 6]]
```

**嵌套序列的“起始标志”（start-flag）展平表示法**：

考虑嵌套序列 $A = [[1, 2, 3], [4, 5, 6, 7, 8]]$，可以将其展平为两个等长的一维扁平数组——一个标志数组 `flag`（每段首个元素标为 `1`，其余标为 `0`）和一个数据数组 `data`：

```text
flag: 1 0 0 1 0 0 0 0
data: 1 2 3 4 5 6 7 8
```

---

### Slide 29 · 工作高效的分段扫描算法伪代码

![Slide 29：工作高效分段不包含式扫描的 Up-sweep 与 Down-sweep 伪代码](/assets/slides/lec08/slide-29.jpg)

以二元运算 $\oplus = \text{“+”}$ 为例，在 Blelloch 算法基础上引入标志位传播与重置逻辑，即可得到工作高效的并行分段扫描算法：

**Up-sweep（上扫阶段）**：

```python
for d = 0 to (log2(n) - 1) do:
    forall k = 0 to n - 1 by 2^(d+1) do:
        if flag[k + 2^(d+1) - 1] == 0:
            data[k + 2^(d+1) - 1] = data[k + 2^d - 1] + data[k + 2^(d+1) - 1]
        flag[k + 2^(d+1) - 1] = flag[k + 2^d - 1] || flag[k + 2^(d+1) - 1]
```

**Down-sweep（下扫阶段）**：

```python
data[n - 1] = 0
for d = (log2(n) - 1) down to 0 do:
    forall k = 0 to n - 1 by 2^(d+1) do:
        tmp = data[k + 2^d - 1]
        data[k + 2^d - 1] = data[k + 2^(d+1) - 1]
        if flag_original[k + 2^d] == 1:       # 必须保留一份原始标志数组的副本
            data[k + 2^(d+1) - 1] = 0         # 右子树的起始位置恰是新段开头，直接清零
        else if flag[k + 2^d - 1] == 1:
            data[k + 2^(d+1) - 1] = tmp       # 左子树内部含段起点，不可叠加父节点的前缀值
        else:
            data[k + 2^(d+1) - 1] = tmp + data[k + 2^(d+1) - 1]
        flag[k + 2^d - 1] = 0
```

**核心直觉**：
- **上扫阶段**：若右子树已标记段起点（`flag == 1`），说明右子树结果属于新分段，不能把左子树的值加进来；同时通过逻辑或 `||` 将“子树内是否包含分段起点”向上冒泡。
- **下扫阶段**：右子节点分三种情况处理——（1）若右子树首元素在原始标志中就是新段起点（`flag_original[k + 2^d] == 1`），直接置单位元 `0`；（2）若左子树内部包含段起点（`flag[k + 2^d - 1] == 1`），说明父节点传下来的前缀属于更早的旧段，因此右子节点只继承左子树末尾和 `tmp`；（3）否则左右子树与父前缀同属一段，正常执行 `tmp + data[k + 2^(d+1) - 1]`。

---

### Slide 30 · 分段不包含式扫描的 16 元素完整图解

![Slide 30：16 元素分段不包含式扫描的 Up-sweep 与 Down-sweep 全流程追踪图](/assets/slides/lec08/slide-30.jpg)

本页以 $16$ 个元素为例，完整追踪 Slide 29 算法的每一步执行状态。

**初始分段结构**：图中四条竖直灰色阴影列标出了原始段起点（`flag_original == 1`），分别位于下标 `0`（$a_0$）、`5`（$a_5$）、`8`（$a_8$）和 `10`（$a_{10}$），将序列划分为 $4$ 个不等长分段：

$$[a_0, a_1, a_2, a_3, a_4], \quad [a_5, a_6, a_7], \quad [a_8, a_9], \quad [a_{10}, a_{11}, a_{12}, a_{13}, a_{14}, a_{15}]$$

**图例与分步解读**（红色小方块 `1` 表示当前位置的 `flag == 1`）：
1. **上扫阶段（黑色横线以上，共 3 步）**：
   - 当右子节点标有红色 `1` 时，图中以**蓝色竖直箭头**标示“跳过加法，保持原值”（例如第 1 步 $a_5$ 不加 $a_4$，第 2 步 $a_{10\text{–}11}$ 不加 $a_{8\text{–}9}$，第 3 步 $a_{5\text{–}7}$ 不加 $a_{0\text{–}3}$）。
   - 否则执行红色箭头所示的加法，并按逻辑或向上传播 `1` 标志。上扫结束时，下标 `3, 7, 11, 15` 分别存储 $a_{0\text{–}3}$、$a_{5\text{–}7}$、$a_{10\text{–}11}$、$a_{10\text{–}15}$。
2. **下扫阶段（黑色横线以下，共 4 步）**：
   - 先将末尾 `data[15]` 置为蓝色 `0`。
   - 逐层按虚线箭头向左侧传递父值、按实线箭头向右侧更新值；每当命中 `flag_original == 1` 的新段起点时（如进入下标 `8` 对应的第 1 层右侧、下标 `10` 对应的第 3 层右侧、以及第 4 层下标 `5`），右子节点直接重置为 `0`（蓝色数字标示清零位置），同时将消费完毕的 `flag` 复位为 `0`。
3. **最终输出（最底行）**：

$$[\underbrace{0,\; a_0,\; a_{0\text{–}1},\; a_{0\text{–}2},\; a_{0\text{–}3}}_{\text{段 1}},\; \underbrace{0,\; a_5,\; a_{5\text{–}6}}_{\text{段 2}},\; \underbrace{0,\; a_8}_{\text{段 3}},\; \underbrace{0,\; a_{10},\; a_{10\text{–}11},\; a_{10\text{–}12},\; a_{10\text{–}13},\; a_{10\text{–}14}}_{\text{段 4}}]$$

每一段都精确得到了独立的不包含式前缀和，而整个计算过程保持了完全规则的数据并行结构。

---

### Slide 31 · 扫描与分段扫描小结

![Slide 31：Scan 与 Segmented Scan 的理论与工程总结](/assets/slides/lec08/slide-31.jpg)

- **扫描（Scan）**
  - **理论层面**：问题本身蕴含的并行度与元素数量呈线性关系。
  - **实践层面**：充分利用访存局部性，仅暴露刚好足以填满机器执行资源的并行度。
  - 是在机器不同硬件层级上采用不同算法策略的绝佳典范。
- **分段扫描（Segmented scan）**
  - 能够以**规则、数据并行的方式**来表达并处理**不规则数据结构**（例如列表的列表）上的计算。

---

## 五、Gather / Scatter、稀疏矩阵乘法与更多序列原语（Slides 32–39）

### Slide 32 · Gather 与 Scatter：核心数据并行原语

![Slide 32：Gather（聚集读）与 Scatter（分散写）的形式化定义](/assets/slides/lec08/slide-32.jpg)

数据并行算法中另外两个基础索引重排原语：

- **`gather(index, input, output)`**（聚集读）：
  - `output[i] = input[index[i]]`
- **`scatter(index, input, output)`**（分散写）：
  - `output[index[i]] = input[i]`

---

### Slide 33 · Gather 与 Scatter 的可视化数据流

![Slide 33：Gather 与 Scatter 的序列映射与索引追踪示意图](/assets/slides/lec08/slide-33.jpg)

**上半图：`output_seq = gather(index_seq, data_seq)`**
- 含义：“根据 `index_seq` 中的下标，从 `data_seq` 中聚集读取数据”。
- 图中 `data_seq` 长度为 $16$（下标 $0 \dots 15$），`index_seq` 为 `[3, 12, 4, 9, 9, 15, 13, 0]`（长度为 $8$）。
- 每个输出位置 $i$ 按 `index_seq[i]` 从 `data_seq` 取出对应元素；注意下标 `9` 出现了两次，因此 `data_seq[9]` 被同时读取并写入输出的第 $3$ 和第 $4$ 个槽位（多读共享，天然无写冲突）。

**下半图：`output_seq = scatter(index_seq, data_seq)`**
- 含义：“根据 `index_seq` 中的目标下标，将 `data_seq` 中的数据分散写入输出序列”。
- 图中 `data_seq` 长度为 $8$（下标 $0 \dots 7$），`index_seq` 为 `[3, 0, 4, 7, 1, 12, 9, 14]`，将 $8$ 个元素分别写入长度为 $16$ 的 `output_seq` 的对应位置（例如 `data_seq[0]` 写入 `output_seq[3]`，`data_seq[1]` 写入 `output_seq[0]` 等）。若 `index_seq` 中出现重复目标下标，则会产生写冲突。

---

### Slide 34 · Gather 机器指令与硬件支持演进

![Slide 34：SIMD Gather 指令执行示意图与 CPU/GPU 硬件支持现状](/assets/slides/lec08/slide-34.jpg)

**指令语义**：`gather(R1, R0, mem_base);` —— “根据索引向量寄存器 `R0` 中指定的偏移量，从起始地址为 `mem_base` 的内存缓冲区聚集加载数据至结果向量寄存器 `R1`。”

**图示说明**：内存数组基址为 `mem_base`（展示下标 $0 \dots 15$）；向量寄存器 `R0` 存放索引 `[3, 12, 4, 9, 9, 15, 13, 0]`；单条 `gather` 向量指令按 `R0` 收集对应内存元素填入结果向量寄存器 `R1` 的 $8$ 条通道。

**CPU 与 GPU 硬件支持情况**：
- **AVX2**（2013 年推出）开始支持硬件 **Gather** 指令；
- 但 **AVX2 不支持 SIMD Scatter 指令**（在 AVX2 上必须退化为标量循环逐个写入）；
- **AVX-512** 架构正式提供了硬件 **Scatter** 指令；
- **GPU** 硬件原生支持 Gather 和 Scatter（通过合并访存/地址生成单元）；
- **性能警示**：无论在 CPU 还是 GPU 上，**与连续向量的常规 Load / Store 相比，Gather / Scatter 依然是开销高昂的操作**（因为非连续访存会触及多条缓存行，大幅降低有效带宽利用率）。

---

### Slide 35 · 分段扫描 + Gather：稀疏矩阵乘法示例

![Slide 35：稀疏矩阵向量乘法与压缩稀疏行（CSR）存储格式](/assets/slides/lec08/slide-35.jpg)

> 注：原页标题将 `Segmented scan` 误拼作 `Segmented scene`，实指 **Segmented scan + gather**。

考虑稀疏矩阵与向量的乘积（SpMV）：

$$\begin{bmatrix} y_0 \\ y_1 \\ y_2 \\ \vdots \\ y_{n-1} \end{bmatrix} = \begin{bmatrix} 3 & 0 & 1 & \cdots & 0 \\ 0 & 2 & 0 & \cdots & 0 \\ 0 & 0 & 4 & \cdots & 0 \\ \vdots & & & & \\ 0 & 2 & 6 & \cdots & 8 \end{bmatrix} \begin{bmatrix} x_0 \\ x_1 \\ x_2 \\ \vdots \\ x_{n-1} \end{bmatrix}$$

- **矩阵中的绝大多数元素为零**。
  - 注：按行拆分并并行计算每一行的点积，在概念上很容易并行化；
  - **但每行的非零元个数不同，导致各行工作量不均衡**（这使得宽 SIMD 执行变得复杂且容易产生通道发散）。
- **典型稀疏存储格式：压缩稀疏行（CSR，Compressed Sparse Row）**：
  - `values = [ [3, 1], [2], [4], ..., [2, 6, 8] ]`（按行展平存储的所有非零元数值）
  - `cols = [ [0, 2], [1], [2], ..., ]`（每个非零元对应的列号）
  - `row_starts = [0, 2, 3, 4, ...]`（每一行在展平数组中的起始下标）

---

### Slide 36 · 用 Scan 原语完成稀疏矩阵向量乘法

![Slide 36：基于 Gather、Map 与包含式分段扫描实现 SpMV 的五步演算](/assets/slides/lec08/slide-36.jpg)

以一个具体的 $4 \times 4$ 稀疏矩阵与向量 $x = [x_0, x_1, x_2, x_3]$ 相乘为例：

$$\begin{bmatrix} y_0 \\ y_1 \\ y_2 \\ y_3 \end{bmatrix} = \begin{bmatrix} 3 & 0 & 1 & 0 \\ 0 & 2 & 0 & 0 \\ 0 & 0 & 4 & 0 \\ 0 & 2 & 6 & 8 \end{bmatrix} \begin{bmatrix} x_0 \\ x_1 \\ x_2 \\ x_3 \end{bmatrix}$$

其 CSR 存储为：`values = [[3, 1], [2], [4], [2, 6, 8]]`、`cols = [[0, 2], [1], [2], [1, 2, 3]]`、`row_starts = [0, 2, 3, 4]`。

**五步纯数据并行计算流程**：

1. **依据 `cols` 从 `x` 中执行 Gather**：`gathered[i] = x[cols[i]]`
   - `gathered = [x0, x2, x1, x2, x1, x2, x3]`
2. **对所有非零元执行 Map（逐元素乘法）**：`products[i] = values[i] * gathered[i]`
   - `products = [3x0, x2, 2x1, 4x2, 2x1, 6x2, 8x3]`
3. **根据 `row_starts` 生成分段起始标志向量**：
   - `flags = [1, 0, 1, 1, 1, 0, 0]`
4. **对 `(products, flags)` 执行加法包含式分段扫描（inclusive segmented-scan）**：
   - 结果为 `[3x0, 3x0+x2, 2x1, 4x2, 2x1, 2x1+6x2, 2x1+6x2+8x3]`
   - （注：原页幻灯片用红字标出了每段末尾元素，其中第 5 个元素 `2x1` 误染了红色，实际第 4 段的末尾元素为 `2x1+6x2+8x3`。）
5. **提取每个分段的最后一个元素作为输出向量 `y`**：
   - `y = [3x0+x2, 2x1, 4x2, 2x1+6x2+8x3]`

通过这一变换，原本按行长短不一的不规则 SpMV 计算，完全转化为了作用在所有非零元等长扁平序列上的 `gather` + `map` + `segmented_scan` 规则数据并行流水线。

---

### Slide 37 · 将 Scatter 转化为 Sort / Gather（置换特例）

![Slide 37：当目标索引互不重复时，将 Scatter 等价转化为按索引排序](/assets/slides/lec08/slide-37.jpg)

**特殊情况**：假设 `index` 中的元素互不重复（unique），并且覆盖了输出数组中的所有位置（即此次 `scatter` 构成一个**置换**，permutation）。

此时，`scatter` 操作可以直接转化为按 `index` 排序：

```text
scatter(index, input, output) {
    output = sort input sequence by values in index sequence
}
```

**图示数值示例**：
- `index`：`[0, 2, 1, 4, 3, 6, 7, 5]`
- `input`：`[3, 8, 4, 6, 3, 9, 2, 8]`
- 按 `index` 键值升序重排 `input` 后得到的输出序列：`[3, 4, 8, 3, 6, 8, 9, 2]`。例如原位置 `1` 的值 `8` 对应 `index = 2`，排序后精准落入目标下标 `2`。

---

### Slide 38 · 用 Sort / Map / Segmented-Scan 实现带原子归约的 ScatterOp

![Slide 38：索引存在重复冲突时，以排序和分段扫描替代细粒度原子写](/assets/slides/lec08/slide-38.jpg)

现在放宽假设：**`index` 中的元素不再唯一（存在多个元素写入同一目标地址）**，因此传统实现需要通过原子同步来保证写操作的正确性：

```text
for all elements in sequence
    output[index[i]] = atomicOp(output[index[i]], input[i])
    // 示例：atomicAdd(output[index[i]], input[i])
```

**纯数据并行无锁替代方案**（以 `index = [1, 1, 0, 2, 0, 0]` 为例）：

1. **Step 1：根据 `index` 序列的值对 `input` 序列进行排序**
   - 排序后的索引 `Sorted index`：`[0, 0, 0, 1, 1, 2]`
   - 按索引重排后的输入 `Input sorted by index`：`[input[2], input[4], input[5], input[0], input[1], input[3]]`
2. **Step 2：计算每个相同索引区间的起始位置（通过相邻元素比较的 Map 实现）**
   - `starts`：`[1, 0, 0, 1, 0, 1]`
3. **Step 3：在每个区间上使用二元运算符 `op` 执行分段扫描（并取每段末尾值）**
   - 输出结果：`[op(op(input[2], input[4]), input[5]), op(input[0], input[1]), input[3]]`

原本充斥着细粒度原子争用（atomic contention）的随机写操作，被彻底重构为无原子锁冲突的排序 + 分段归约流水线。

---

### Slide 39 · 更多常用序列原语：GroupBy、Filter 与 Sort

![Slide 39：Group by key、Filter 与 Sort 序列原语定义与数据流图](/assets/slides/lec08/slide-39.jpg)

本页汇总了数据并行编程中另外三个高频原语：

- **按键分组（Group by key）**
  - 类型签名：`Seq (key, T) -> Seq (key, Seq T)`
  - 语义：构造一个“序列的序列”，将具有相同 `key` 的元素归集到同一个子序列中。
  - **右上图示**：输入键值对序列 `[(1,3), (2,8), (2,4), (1,6), (3,3), (1,9), (1,2), (2,8)]` 经过 `group by key`，输出 `[(1, [3, 6, 9, 2]), (2, [8, 4, 8]), (3, [3])]`。
- **过滤（Filter）**
  - 语义：从序列中移除所有不满足谓词条件（predicate）的元素。
  - **右下图示**：输入序列 `[3, 8, 4, 6, 3, 9, 2, 8]` 经过 `filter f`（假设 `f()` 滤除奇数值元素、保留偶数元素），输出紧缩后的绿色序列 `[8, 4, 6, 2, 8]`。（思考：并行 `filter` 本身即可通过 `map` 生成 0/1 掩码 + `exclusive scan` 计算输出偏移 + `scatter` 紧缩写入实现。）
- **排序（Sort）**
  - 对序列按指定键或比较器进行并行排序（如基数排序、双调排序、归并排序等）。

---

## 六、实战案例一：GPU 粒子均匀网格构建（Slides 40–46）

### Slide 40 · 案例引入：在 GPU 上构建粒子均匀网格数据结构

![Slide 40：将 100 万个二维粒子放入 16 格均匀网格的数据结构问题示意](/assets/slides/lec08/slide-40.jpg)

- **问题描述**：根据二维空间坐标，将 $100$ 万个点粒子（1M point particles）放入一个由 $16$ 个网格单元（16-cell）组成的均匀网格中。
  - 本质上是一个**并行数据结构构建问题**：构造一个由列表组成的二维数组（a 2D array of lists）。
- **硬件背景回顾**：在 NVIDIA V100 GPU 上，每个 SM 核心最多可驻留 $2{,}048$ 个 CUDA 线程，全芯片共 $80$ 个 SM 核心。

**图示与数据表说明**（以 6 个粒子 $0 \dots 5$ 落在 $4 \times 4$ 网格中为例）：
- 左侧 $4 \times 4$ 网格按行主序编号为单元 `0` 至 `15`：单元 `4` 中有粒子 `3` 和 `5`，单元 `6` 中有粒子 `1`、`2` 和 `4`，单元 `9` 中有粒子 `0`，其余单元为空。
- 右侧目标数据结构对照表：

| Cell id | Count | Particle id |
| :---: | :---: | :--- |
| 0 – 3 | 0 | （空） |
| 4 | 2 | 3, 5 |
| 5 | 0 | （空） |
| 6 | 3 | 1, 2, 4 |
| 7 – 8 | 0 | （空） |
| 9 | 1 | 0 |
| 10 – 15 | 0 | （空） |

---

### Slide 41 · 该数据结构的典型用途：N-Body 物理模拟

![Slide 41：N-Body 问题中利用边长为 R 的均匀网格加速半径 R 邻域查询](/assets/slides/lec08/slide-41.jpg)

- **常见计算需求**：计算每个粒子与其邻近粒子之间的相互作用力。
- **典型示例**：给定一个粒子，找出与它距离在半径 $R$ 以内的所有粒子：
  - 将空间划分为边长为 $R$ 的均匀网格，并将所有粒子按坐标放入对应单元格；
  - 查询时，**只需检查目标粒子所在单元格及其周围相邻的网格单元**（图中红色中心粒子周围半径为 $R$ 的红色虚线圈完全被灰色高亮的 $3 \times 3$ 邻域网格覆盖），从而将原本 $O(N^2)$ 的全对搜索大幅剪枝。

---

### Slide 42 · 方案 1：按粒子并行 + 全局单锁

![Slide 42：方案 1——按粒子并行更新，因单一全局锁引发严重锁争用](/assets/slides/lec08/slide-42.jpg)

- **思路**：为每个 CUDA 线程分配一个粒子。每个线程先计算该粒子所属的网格单元，随后以原子方式将其追加到对应单元的列表中。
- **致命缺陷：海量锁争用（massive contention）**——成千上万个线程同时争夺同一个共享数据结构上的唯一全局锁，导致执行几乎退化为串行。

```c
list cell_list[16];     // 由列表构成的二维网格数组
lock cell_list_lock;

for each particle p     // in parallel
    c = compute cell containing p
    lock(cell_list_lock)
    append p to cell_list[c]
    unlock(cell_list_lock)
```

---

### Slide 43 · 方案 2：采用更细粒度的逐单元锁

![Slide 43：方案 2——改用 16 把每单元独立锁缓解争用](/assets/slides/lec08/slide-43.jpg)

- **思路**：将单一全局锁拆分为 $16$ 把每单元独立锁（per-cell locks），以缓解锁争用。
  - 假设粒子在二维空间中呈均匀分布，锁争用强度相比方案 1 降低约 $16\times$。
- **局限性**：在拥有数万至十余万并发线程的 GPU 上，$16$ 把锁远远不够，每把锁上仍有数千线程剧烈争用；若粒子分布高度聚集（非均匀），热点单元格的争用会更加恶化。

```c
list cell_list[16];     // 由列表构成的二维网格数组
lock cell_list_lock[16];

for each particle p     // in parallel
    c = compute cell containing p
    lock(cell_list_lock[c])
    append p to cell_list[c]
    unlock(cell_list_lock[c])
```

---

### Slide 44 · 方案 3：按网格单元并行（无锁）

![Slide 44：方案 3——按网格单元拆分任务，消除同步但暴露并行度不足与工作低效问题](/assets/slides/lec08/slide-44.jpg)

- **思路**：改变任务分解维度，**按网格单元并行**——为每个单元格独立遍历全部粒子，筛选出落入本单元的粒子（由于每个单元只写自己的列表，完全不需要任何同步，彻底消除了争用）。
- **两大严重缺陷**：
  - **并行度严重不足（Insufficient parallelism）**：总共只有 $16$ 个并行任务，但高效利用 GPU 需要成千上万个独立任务；
  - **工作非高效（Work inefficient）**：每个粒子都要被 $16$ 个单元格各检测一次，执行了比串行算法多 $16$ 倍的粒子归属判定计算。

```c
list cell_lists[16];    // 由列表构成的二维网格数组

for each cell c         // in parallel
    for each particle p // sequentially
        if (p is within c)
            append p to cell_lists[c]
```

---

### Slide 45 · 方案 4：分块计算局部结果再合并

![Slide 45：方案 4——多线程块各自在共享内存中维护局部网格，最后汇总合并](/assets/slides/lec08/slide-45.jpg)

- **思路**：在并行阶段先生成 $N$ 份“局部（partial）”网格，最后再将这 $N$ 份网格合并为全局网格：
  - 例如：启动 $N$ 个线程块（线程块数量至少不少于 SM 核心数）；
  - 同一个线程块内的所有线程共同更新该块私有的局部网格。
- **优势**：
  - **更快的同步**：跨块无冲突，整体争用降至原来的 $1/N$；并且块内同步作用在线程块局部存储（CUDA shared memory）上，原子操作延迟远低于全局显存。
- **代价**：
  - **额外计算工作量**：计算结束时必须多一步将 $N$ 份局部网格归并起来的开销；
  - **额外内存占用**：需要存储 $N$ 份网格列表，而非原来的 $1$ 份。

---

### Slide 46 · 方案 5：纯数据并行解法（Map + Sort + 边界探测）

![Slide 46：方案 5——利用 Map、按单元格排序与并行边界检测构建粒子网格](/assets/slides/lec08/slide-46.jpg)

用数据并行思维彻底重写粒子网格构建流程（继续沿用 Slide 40 中的 $6$ 个粒子与 $16$ 个单元格图示）：

**Step 1：`map` —— 并行计算每个粒子所属的网格单元（按输入粒子并行）**
- `particle_index`：`[0, 1, 2, 3, 4, 5]`
- `grid_cell`：`[9, 6, 6, 4, 6, 4]`

**Step 2：`sort` —— 按单元格编号对结果排序（注意 `particle_index` 数组也随排序同步置换）**
- 排序后 `particle_index`：`[3, 5, 1, 2, 4, 0]`
- 排序后 `grid_cell`：`[4, 4, 6, 6, 6, 9]`
- （图中以粉色高亮下标 `2` 处的元素 `particle_index = 1, grid_cell = 6`，展示相邻单元格值发生变化的分界位置。）

**Step 3：并行定位每个非空单元格的起止下标（按 `particle_index` 元素并行）**

以下代码针对排序后 `particle_index` 数组的每一个元素并行执行一次（每次调用持有唯一的 `thread_index` 值；注：原页红字将 `value` 误拼作 `valid`）：

```c
this_cell = grid_cell[thread_index];
prev_cell = grid_cell[thread_index - 1];
if (thread_index == 0)                  // 首单元格特殊处理
    cell_starts[this_cell] = 0;
else if (this_cell != prev_cell) {
    cell_starts[this_cell] = thread_index;
    cell_ends[prev_cell]   = thread_index;
}
if (thread_index == numParticles - 1)   // 末单元格特殊处理
    cell_ends[this_cell] = thread_index + 1;
```

**底部输出数组示意**（`cell_ends` 为不包含右端点的半开区间 `[start, end)`）：
- `cell_starts[4] = 0`，`cell_ends[4] = 2` $\implies$ 对应粒子 `3, 5`
- `cell_starts[6] = 2`，`cell_ends[6] = 5` $\implies$ 对应粒子 `1, 2, 4`
- `cell_starts[9] = 5`，`cell_ends[9] = 6` $\implies$ 对应粒子 `0`

**核心权衡总结（右侧灰框）**：**这一方案保持了极其庞大的并行度，并且彻底消除了细粒度同步的需求……其代价是一次排序以及对数据的多趟扫描（额外的访存带宽开销，extra BW）！**

---

## 七、实战案例二：数据并行直方图与全讲总结（Slides 47–51）

### Slide 47 · 另一个经典案例：并行直方图

![Slide 47：串行直方图统计代码与仅使用 Map 和 Sort 并行化的挑战](/assets/slides/lec08/slide-47.jpg)

- 考虑为一个数值序列统计直方图（histogram）：

```c
int f(float value);                 // 将数组元素值映射为直方图桶编号（bin id）
float input[N];
int histogram_bins[NUM_BINS];       // 假设所有桶初始值均为 0

for (int i = 0; i < N; i++) {
    histogram_bins[f(input[i])]++;
}
```

- **挑战**：**假设仅允许使用序列上的 `map()` 和 `sort()` 原语，如何构建一个大规模并行的直方图实现？**

---

### Slide 48 · 数据并行直方图构建（第一部分：映射、排序与找起点）

![Slide 48：数据并行直方图的前三步——计算桶号、排序与定位每个非空桶起点](/assets/slides/lec08/slide-48.jpg)

```c
void compute_bin(float* input, int* bin_ids) {
    bin_ids[thread_index] = f(input[thread_index]);
}

void find_starts(int* bin_ids, int* bin_starts) {
    if (thread_index == 0 || bin_ids[thread_index] != bin_ids[thread_index - 1])
        bin_starts[bin_ids[thread_index]] = thread_index;
}

float input[N];
int   histogram_bins[NUM_BINS];

// 临时缓冲区
int   bin_ids[N];                   // bin_ids[i] = 元素 i 落入的桶编号
int   sorted_bin_idx[N];            // 注：原页声明为 sorted_bin_idx，下方调用写作 sorted_bin_ids
int   bin_starts[NUM_BINS];         // 全部初始化为 -1

// 1. 将 f 映射到输入序列，计算所有元素的桶编号
launch<<<N>>>compute_bin(input, bin_ids);

// 2. 对桶编号排序，并在有序列表中找出每个非空桶的起始位置
sort(N, bin_ids, sorted_bin_ids);
launch<<<N>>>find_starts(sorted_bin_ids, bin_starts);

// 3. 计算各桶大小（bin_sizes() 定义见下一页）
launch<<<NUM_BINS>>>bin_sizes(bin_starts, histogram_bins, N, NUM_BINS);
```

> 页底说明：假设变量 `thread_index` 代表当前核函数调用所关联的线程索引。

---

### Slide 49 · 数据并行直方图构建（第二部分：计算各桶元素数量）

![Slide 49：bin_sizes 核函数代码——通过查找下一个非空桶处理空桶边界情况](/assets/slides/lec08/slide-49.jpg)

```c
// 每个输出桶启动一个线程（launched with one thread per output bin）
void bin_sizes(int* bin_starts, int* histogram_bins, int num_items, int num_bins) {
    if (bin_starts[thread_index] == -1) {
        histogram_bins[thread_index] = 0;   // 该桶中没有任何元素
    } else {
        // 查找下一个桶的起始位置，以计算当前桶的大小
        // 棘手的边界情况：如果紧邻的下一个桶为空（-1），则必须继续向前搜索，
        // 直到找到下一个非空桶
        int next_idx = thread_index + 1;
        while (next_idx < num_bins && bin_starts[next_idx] == -1)
            next_idx++;

        if (next_idx < num_bins)
            histogram_bins[thread_index] = bin_starts[next_idx] - bin_starts[thread_index];
        else
            histogram_bins[thread_index] = num_items - bin_starts[thread_index];
    }
}
```

> 注：原幻灯片末尾多印了一个闭合花括号 `}`，此处已规范化缩进与括号配对。页底说明同上：假设变量 `thread_index` 代表当前核函数调用所关联的线程索引。

---

### Slide 50 · 全讲总结（一）：数据并行思维的核心收益与代价

![Slide 50：数据并行思维的核心价值与带宽权衡总结](/assets/slides/lec08/slide-50.jpg)

- **数据并行思维（Data parallel thinking）**：
  - 用作用在大规模数据集合上的简单原语（通常具备极高并行度且已有高度优化的现成实现）来构建复杂算法。
- **将不规则并行转化为规则并行**（Turn irregular parallelism into regular parallelism）。
- **将细粒度同步转化为粗粒度同步**（Turn fine-grained synchronization into coarse synchronization）。
- **核心代价**：**大多数纯数据并行方案都需要对数据进行多趟读写遍历——非常消耗访存带宽（bandwidth hungry）！**（因此在实际高性能系统中，常需配合算子融合 kernel fusion 等手段削减中间缓冲区的显存往返。）

---

### Slide 51 · 全讲总结（二）：现代并行与分布式系统的基石

![Slide 51：数据并行原语在 CUDA Thrust、Pandas、JAX 与 Apache Spark 中的广泛应用](/assets/slides/lec08/slide-51.jpg)

- **数据并行原语构成了当今众多主流并行计算与分布式系统的核心基石**：
  - **CUDA Thrust 库**（CUDA's Thrust Library）
  - **Pandas DataFrame 操作**（Pandas Dataframe operations）
  - **JAX**
  - **Apache Spark / Hadoop**

**配图模块详情**：
- **右侧截图（CUDA Thrust 算法库目录树）**：清晰展现了本讲原语在 GPU 标准库中的一一对应，包括迭代器（Iterators：Fancy Iterators、Iterator Tags）以及五大核心算法族——Searching（含 Vectorized Binary Search）、Copying（**Gathering**、**Scattering**）、Reductions（Counting、Comparisons、Extrema、Transformed Reductions、Logical、Predicates）、Merging、Reordering（**Partitioning**、**Stream Compaction**）、Prefix Sums（**Segmented Prefix Sums**、Transformed Prefix Sums）、Set Operations 与 **Sorting**。
- **左下角表格（Apache Spark RDD 转换算子表）**：列出了分布式弹性数据集 `RDD` 的核心数据并行转换原语，包括 `map`、`filter`、`flatMap`、`sample`、`groupByKey`、`reduceByKey`、`union`、`join`、`cogroup`、`crossProduct`、`mapValues`、`sort` 与 `partitionBy`——它们正是本讲数据并行思维在超大规模分布式集群上的直接延伸。
