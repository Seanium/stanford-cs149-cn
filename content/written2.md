本页完整收录并逐页对照呈现 **Stanford CS149（Parallel Computing）书面作业 2（Written Assignment 2）** 的全部 **43 页**原版内容，涵盖全部 6 道正式计分题（Graded Problems 1–6）与全部 14 道课后练习题（Practice Problems 1–14）。页面严格按照官方原版 `written_asst2.pdf` 的 **Slide 01 至 Slide 43** 顺序编排：每一页均先呈现原版页面图像，紧随其后给出完整、忠实的中文翻译、代码清单、数学公式与示意图解析，便于逐页对照推演与自测；如需查看全套完整解答与深度剖析，可切换至右上角 [交互精学版 →](../guide/written2/)。

---

## 第一部分：正式计分题 1–5（Graded Problems 1–5，Slides 01–11）

### Slide 01 · Problem 1：融合还是不融合（A 问）

![Slide 01：Problem 1A 融合还是不融合与 Amdahl 加速比极限](/assets/slides/written2/slide-01.jpg)

**Stanford CS149: Parallel Computing**
**Written Assignment 2（书面作业 2）**

**融合还是不融合（To Fuse or Not to Fuse）**

**Problem 1（计正确性，20 分）**

考虑下面这段调用辅助函数 `f1()`、`f2()` 与 `f3()` 的 C 程序。你可以假设这些函数只执行算术运算。在代码中出现 `parallel_for` 的位置，请假设该 `for` 循环的工作量会被完美地并行分配到各个工作线程上（例如，你可以假设线程创建/启动发生在每个 `parallel_for` 循环开始时，线程汇合发生在循环结束时，且所有这些线程管理开销均为“免费”）。

```cpp
// assume N is a billion elements
// assume array a[] is initialized to contain positive values > 1.0.

float a[N], b[N], c[N], d[N], e[N];
float maxValue = 0.0;

parallel_for(int i=0; i<N; i++)        // ****** parallel loop
    b[i] = f1(a[i]);                   // f1 performs 5 float ops

parallel_for(int i=0; i<N; i++)        // ****** parallel loop
    c[i] = f2(a[i], b[i]);             // f2 performs 4 float ops

for (int i=0; i<N; i++)                // ****** SEQUENTIAL loop
    maxValue = max(maxValue, c[i]);    // 1 float op

parallel_for(int i=0; i<N; i++);       // ****** parallel loop
    d[i] = c[i] / maxValue;            // 1 float op

parallel_for(int i=0; i<N; i++)        // ****** parallel loop
    e[i] = f3(d[i]);                   // f3 performs 4 float ops
```

> **译注**：原版题面第 4 个循环 `parallel_for(int i=0; i<N; i++);` 行尾带有一处印刷笔误分号，语义上与其余并行循环一致，均作用于紧随其后的赋值语句 `d[i] = c[i] / maxValue;`。

**A.（10 分）** 你的老板表示，他愿意建造一台拥有无限数量核心、无限内存带宽以及零访存延迟的机器……不惜一切代价，只为相对于串行版本代码（例如在单核上运行）获得 $20\times$ 的加速比。假设你**不能修改代码**，这是否可能？如果不可能，请解释原因；如果可能，请给出达到老板目标所需的最少核心数。

> 达到预期加速比需要 `[        ]` 个核心。

*Page 1*

---

### Slide 02 · Problem 1：算子融合与带宽受限运行时间（B 问）

![Slide 02：Problem 1B 算子融合重写与带宽受限执行时间](/assets/slides/written2/slide-02.jpg)

**B.（10 分）** 现在假设你在如下计算机上运行该程序：它拥有 **10 个单线程核心**，每个核心主频为 **1 GHz**，每时钟周期能够执行 1 条浮点指令。该机器具有零访存延迟，但**内存带宽为 4 GB/sec**（为便于计算，你可以假设 $1\text{ GB} = 10^9\text{ bytes}$）。该机器还配备了一个由所有核心共享的小容量 **256 KB 数据缓存**。

最重要的是，现在**允许你重写程序以获得最高性能**。为了辅助重写，你可以假设系统已经提供了如下方法的实现：

```cpp
atomicMax(float* a, float b)
```

该函数会以原子方式，将指针 `a` 所指向的地址中的值覆盖为该地址当前值与 `b` 二者中的较大者。

请重写该程序以获得最高性能，并给出在 $N = 10^9$（10 亿）时，**你修改后的程序的总运行时间（单位：秒）**。请只计入浮点运算；对已存储在缓存中的数据的读写视为“免费”。

- **提示 1**：你的方案只需使用 `parallel_for` 循环以及对 `atomicMax` 的调用。
- **提示 2**：该程序是计算受限（compute bound）还是带宽受限（bandwidth bound）？
- **提示 3**：存在哪些融合（fusion）机会？又有哪些依赖关系会阻碍融合？
- 请将从内存读取或向内存写入 1 个 `float` 计为 4 字节的内存流量。

> `[        ]` 秒

*Page 2*

---

### Slide 03 · Problem 2：理解 SPMD 与 SIMD（A 问）

![Slide 03：Problem 2A ISPC 8 宽 SIMD 最差利用率分析](/assets/slides/written2/slide-03.jpg)

**确保你真正理解 SPMD 与 SIMD（Making Sure You Understand SPMD and SIMD）**

**Problem 2（计正确性，20 分）**

**A.（10 分）** 考虑下面这段 ISPC 程序，它以 **Gang 大小为 8** 进行编译，并运行在一个可执行 **8 宽 SIMD 指令**的核心上：

```cpp
export void myFunc(uniform float* input, uniform float* output, int N) {

    foreach (i=0..N) {
        float x = input[i];
        if (input[i] > 0.0) {
            x *= 2.0;          // one float op
            if (input[i] < 10.0) {
                x -= 6.0;      // one float op
            } else {
                x = x * x + x; // **two** float ops
            }
        } else {
            x *= -1.0;         // one float op
        }
        output[i] = x;
    }
}
```

如果我们假设仅统计代码中标注出的浮点算术运算（所有加载/存储、整型运算和比较操作均视为免费），请描述一个会使该程序产生**最差 SIMD 利用率**的输入。该输入造成的 SIMD 利用率是多少？（答案保留为分数即可。）

> SIMD 利用率为 `[        ]`

*Page 3*

---

### Slide 04 · Problem 2：CUDA 二叉树随机遍历与 Warp 分化（B 问）

![Slide 04：Problem 2B CUDA 完全二叉树遍历的 SIMD 利用率](/assets/slides/written2/slide-04.jpg)

**B.（计正确性分）[本题与上一小题相互独立]** 考虑如下 CUDA 程序：一个线程块中的所有 CUDA 线程沿着一棵二叉树各自遍历一条随机路径，每个线程计算自己在遍历过程中遇到的最大元素值。

```cpp
struct Node {
    Node *left, *right;
    bool isLeaf;
    float value;
};

__global__ void myKernel(Node* n, float* results) {

    float value = VERY_SMALL;
    while (!n->isLeaf) {
        value = max(value, n->value);
        bool x = randBool(); // generate true or false at random
        if (x)
            n = n->left;
        else
            n = n->right;
    }
    // each thread writes result to a unique position in the array.
    results[threadIdx.x] = value;
}
```

假设该核函数以恰好 **1 个线程块**启动，且线程块大小为 **1024 个 CUDA 线程**。GPU 的 Warp 大小（SIMD 宽度）为 **32 个 CUDA 线程**。请回想：同一 Warp 中的线程只有在执行同一条指令时才能同时执行。

如果该核函数运行在一棵深度为 10 的**完全二叉树**上，那么这个 CUDA 核函数的 SIMD 利用率是多少？**请说明你得出该结论的原因。** 回顾：完全二叉树是指从根节点到任意叶节点的所有路径长度都相同的树（所有深度为 0–9 的节点都有 2 个子节点，所有深度为 10 的节点都是叶节点）。

> SIMD 利用率为 `[        ]`

*Page 4*

---

### Slide 05 · Problem 3：一道屏障胜过千把锁（A 问）

![Slide 05：Problem 3A SPMD 直方图代码与锁竞争性能瓶颈](/assets/slides/written2/slide-05.jpg)

**一道屏障胜过千把锁（A Barrier is Worth a 1000 Locks）**

**Problem 3（计正确性，20 分）**

考虑下面这段以 SPMD 风格编写的代码。请注意这不是 ISPC 代码，而是类 C 代码，但假设有 $N$ 个线程正在运行这段代码。各线程协作计算输入数组 `data` 中数值的直方图。你可以假设 `data` 中包含介于 0 到 100 之间的随机数，直方图共有 10 个桶（bin），并且 `bins[i]` 应当存放 `data` 中落在区间 $[10 \times i,\, 10 \times (i + 1))$ 内的元素个数。

```cpp
// These variables are global variables accessible to all threads.
const int N = VERY_LARGE_NUMBER; // assume N is a very large number
const int NUM_THREADS = 4;
int data[N];
int bins[10]; // assume initialized to 0
Lock myLock;

// This function is run in SPMD fashion by all threads
void run(int threadId) {
    int elsPerThread = N / NUM_THREADS;
    int start = threadId * elsPerThread;
    int end = start + elsPerThread;
    for (int i=start; i<end; i++) {
        int binId = data[i] / 10;
        myLock.lock();
        bins[binId]++;
        myLock.unlock();
    }
}
```

**A.（10 分）** 你在一台四核处理器上运行该程序，观察到它得到了正确答案，而且工作量也在各线程间分配得很均匀。然而，相对于单线程版本的代码，你并没有观察到良好的加速比。这里存在什么潜在的重大性能问题？

*Page 5*

---

### Slide 06 · Problem 3：单屏障无锁并行直方图设计（B 问）

![Slide 06：Problem 3B 使用单次 barrier 的无锁并行直方图模板](/assets/slides/written2/slide-06.jpg)

**B.（10 分）** 设想不再使用锁，而是允许你在代码中使用**单次 `barrier()` 调用**。请给出一个解决方案，使其能将工作量均匀分配到全部 4 个线程上，**不使用任何锁**，且**仅调用一次 `barrier()`**。你的方案允许分配新的全局变量或线程私有变量。**提示：请牢记题目假设 `N` 远远大于直方图的桶数。**

```cpp
const int N = VERY_LARGE_NUMBER; // assume N is a very large number
const int NUM_THREADS = 4;
int data[N];
int bins[10]; // assume initialized to 0


void run(int threadId) {

    int elsPerThread = N / NUM_THREADS;
    int start = threadId * elsPerThread;
    int end = start + elsPerThread;


    for (int i=start; i<end; i++) {

        int binId = data[i] / 10;


    }


}
```

*Page 6*

---

### Slide 07 · Problem 4：图计算的数据并行思维（数据结构与基线算法）

![Slide 07：Problem 4 CSR 有向图表示与邻接顶点均值代码](/assets/slides/written2/slide-07.jpg)

**图计算的数据并行思维（Data Parallel Thinking for Graphs）**

**Problem 4（按完成度评分，20 分）**

一种非常高效的表示有向图的方式是使用数组（即压缩稀疏行 CSR 格式）：

```cpp
int NUM_VERTS;                  // number of verts in the graph
int NUM_EDGES;                  // total number of edges in the graph
float vertValues[NUM_VERTS];    // the value stored at each vertex
int edgeStarts[NUM_VERTS+1];    // edgeStarts[v] is the index in 'edges' of the first
                                // edge leaving vertex v. Note: the last (extra) element
                                // of the array is the value NUM_EDGES, you'll find it
                                // useful to avoid boundary conditions.
int edges[NUM_EDGES];           // the index of the vertex on the other side of the edge
                                // (see example below)
```

例如，下面这个有向图在它的 4 个顶点上各保存了一个浮点数，并且包含 8 条有向边。它将按如下方式表示：

**图示说明（4 顶点 8 有向边示例图）**：

- 顶点 `vert 0`（值 `1.5`，位于顶部）：有 3 条出边，分别指向 `vert 1`、`vert 2` 和 `vert 3`。
- 顶点 `vert 1`（值 `3.1`，位于右侧）：有 2 条出边，分别指向 `vert 0` 和 `vert 3`。
- 顶点 `vert 2`（值 `5.0`，位于底部）：有 2 条出边，分别指向 `vert 1` 和 `vert 3`。
- 顶点 `vert 3`（值 `4.2`，位于左侧）：有 1 条出边，指向 `vert 2`。

```cpp
int NUM_VERTS = 4;
int NUM_EDGES = 8;
float vertValues = {1.5, 3.1, 5.0, 4.2};
int edgeStarts = {0, 3, 5, 7, 8};

// first 3 ints are the targets of edges from vert 0
// next 2 ints are targets of edges from vert 1
// next 2 ints are targets of edges from vert 2, etc.
int edges = {1,2,3,  0,3,  1,3,  2};
```

基于上述数据结构，下面的代码将每个顶点的值更新为**其所有邻接顶点值的平均值**。这是课上讲过的网格求解器（grid solver）代码在图上的变体！（同时也是著名图分析算法 PageRank 中的常见核心操作！）

```cpp
float newVertValues[NUM_VERTS];
for (int v=0; v<NUM_VERTS; v++) { // loop over all verts
    int start = edgeStarts[v];
    int end = edgeStarts[v+1];
    float sum = 0.0;
    for (int e=start; e<end; e++) { // loop over all edges from current vert
        sum += vertValues[edges[e]];
    }
    int numEdges = end-start;
    newVertValues[v] = sum / numEdges;
}
```

*Page 7*

---

### Slide 08 · Problem 4：数据并行原语库与段起始标记（A 问）

![Slide 08：Problem 4A 数据并行算子库与构造 segmentStarts](/assets/slides/written2/slide-08.jpg)

现在我们将使用数据并行算子来实现这一算法。你可以使用下面这个原语库。我们在课上已经讨论过所有这些函数，下方仍附有说明以供参考。

```cpp
// gathers from input into output according to indices (for inputs of any type T)
// N is the size of the **output** array (and the indices array)
// -- example: input=[1.0, 2.0, 3.0, 4.0], indices=[3,2,1] --> output=[4.0, 3.0, 2.0]
void gather(T* input, int* indices, T* output, int N);

// scatters from input to output according to indices (for inputs of any type T)
// N is the size of the **input** array (and the indices array)
// The values in indices are assumed to be in range for the output array.
// -- example: input=[1.0, 2.0, 3.0], indices=[4,0,1]
//          --> output=[2.0, 3.0, 0.0, 0.0, 1.0]
//              (assuming output is all zeros before the scatter)
void scatter(T* input, int* indices, T* output, int N);

// performs an **inclusive** segmented scan with the addition operator according
// to segmentStarts (for any type T)
// example: input=[1.0, 2.0, 3.0, 4.0, 5.0], segmentStarts=[1,0,1,0,0]
//       --> output=[1.0, 3.0, 3.0, 7.0, 12.0]
void segmentedScan(T* input, bool* segmentStarts, T* output, int N);

// shifts all values in the input array one element to the left (for any type T).
// decreasing the array size by one.
// N is the size of the input array. The output array is of size N-1.
// example: input=[1.0, 2.0, 3.0, 4.0], output=[2.0, 3.0, 4.0]
void shiftLeft(T* input, T* output, int N);
```

你还可以使用语法 `output = map(f, input)` 将一个函数映射到数组的所有元素上。例如，给定函数：

```cpp
int f(int x) { return x+1; }
```

你可以使用 `output = map(f, input)` 将数组 `input` 中的所有元素都加 1。

**A.（5 分）** 给定长度为 `NUM_VERTS` 的数组 `edgeStarts`，请你构造一个长度为 `NUM_EDGES` 的数组 `segmentStarts`：在所有对应新顶点起始边的位置上取值为 `1`，其余位置取值为 `0`。例如，对于上一页的图，`segmentStarts` 应当是 `[1,0,0,1,0,1,0,1]`。你可以假设能够使用诸如 `allOnes(myArray, N)` 这类便捷的数组初始化函数。

*Page 8*

---

### Slide 09 · Problem 4：计算邻接顶点和与最终均值（B、C 问）

![Slide 09：Problem 4B 与 4C 数据并行求 vertSums 与 newVertValues](/assets/slides/written2/slide-09.jpg)

**B.（10 分）** 给定上一问得到的 `segmentStarts`（你可以假设自己拥有一个正确的实现）以及所有图数据结构数组，请**仅使用上述数据并行原语库与 `map`** 输出一个长度为 `NUM_VERTS` 的数组 `vertSums`，其中 `vertSums[v]` 是所有与顶点 `v` 邻接的顶点的值之和。你不需要执行除法来求平均，只需计算总和即可。请一并定义你在调用 `map` 时所需的任何辅助函数。

**C.（5 分）** 现在，给定 B 问得到的 `vertSums`，计算长度为 `NUM_VERTS` 的数组 `newVertValues`（其中 `newVertValues` 的输出与本题开头给出的 C 代码完全相同：`newVertValues[v] = vertSums[v] / NUM_EDGES_LEAVING_VERT_V`）。

为了简化代码书写，你可以用 `a = b + c`（或减法）表示两个数组逐元素相加/相减，用 `a = b / c` 表示两个数组逐元素相除。**如果参与运算的两个数组长度不同，运算结果的长度取较小数组的长度**。例如，将一个长度为 $N$ 的数组与一个长度为 $N + 1$ 的数组相加，将得到一个长度为 $N$ 的数组（第 $N + 1$ 个元素被忽略）。

*Page 9*

---

### Slide 10 · Problem 5：粒子模拟（代码与问题设定）

![Slide 10：Problem 5 粒子模拟 O(N^2) 对称引力计算代码](/assets/slides/written2/slide-10.jpg)

**粒子模拟（Particle Simulation）**

**Problem 5（按完成度评分，20 分）**

考虑下面这段采用简单 $O(N^2)$ 算法计算粒子模拟中全部 $N$ 个粒子间引力相互作用的代码。该算法的一个重要细节在于力的计算是对称的（`gravity(i,j) = gravity(j,i)`）。因此，第 `i` 次迭代只需要计算与满足 $i < j$ 的粒子 `j` 之间的相互作用。由此，总共只需调用 $N^2 / 2$ 次 `gravity`，而非 $N^2$ 次。

在本题中，**假设该代码运行在一台双核处理器上，且内存带宽无限**。

```cpp
struct Particle {
    float force; // for simplicity, assume force is represented as a single float
    Lock l;
};

Particle particles[N];

void compute_forces(int threadId) {

    // thread 0 takes first half, thread 1 takes second half
    int start = threadId * N/2;
    int end = start + N/2;

    for (int i=start; i<end; i++) {

        // only compute forces for each pair (i,j) once, then accumulate force
        // into *both* particle i and j

        for (int j=i+1; j<N; j++) {
            float force = gravity(i, j);

            lock(particles[i].l);
            particles[i] += force;
            unlock(particles[i].l);

            lock(particles[j].l);
            particles[j] += force;
            unlock(particles[j].l);
        }
    }
}
```

**问题见下一页……**

*Page 10*

---

### Slide 11 · Problem 5：减半加锁次数与识别隐藏瓶颈（A、B 问）

![Slide 11：Problem 5A 与 5B 减少锁次数与负载均衡瓶颈分析](/assets/slides/written2/slide-11.jpg)

**A.（10 分）** 尽管上述代码只调用了 $N^2 / 2$ 次 `gravity()`，却执行了 $N^2$ 次加锁。请修改该代码，使得加锁/解锁操作次数**减少为原来的 $1/2$（即降低 $2\times$）**。你**不得分配额外的变量**，也**不得改变循环迭代到线程的映射方式**。

**B.（10 分）**（本小题可独立于 A 问作答）观察原始代码，还存在另一个**与加锁/解锁次数无关**的重大性能问题。请描述该问题，并给出一个解决方案。清晰地阐述一个可实现的解决策略即可，无需编写精确的伪代码。

*Page 11*

---

## 第二部分：课后练习题 1–6（Practice Problems 1–6，Slides 12–22）

### Slide 12 · Practice Problem 1：ISPC 中的数据并行思维

![Slide 12：Practice Problem 1 利用 doubleSort、scatter、transpose 消除 SIMD 分化](/assets/slides/written2/slide-12.jpg)

**ISPC 中的数据并行思维（Data-Parallel Thinking in ISPC）**

**PRACTICE PROBLEM 1（练习题 1）**

假设你拥有以下对集合进行操作的函数：`doubleSort`、`scatter` 和 `transpose`。它们的 ISPC 函数签名如下所示：

```cpp
// sorts the input array input1, but also permutes the contents of
// the integer array input2 based on the movement of elements in input1.
// If given [2.2 3.1 1.6 3.4] and [0 1 2 3] as input1 and input2,
// then output1 and output2 would be:
//      [1.6 2.2 3.1 3.4] and [2 0 1 3]
void doubleSort(uniform float* input1, uniform int* input2,
                uniform float* output1, uniform int* output2,
                uniform int N);

// scatters contents of the array 'input' into the array 'output'
// according to the values in the array indices
// If given [1.0 5.0 6.0 2.0] and [3 2 1 0] as input and indices,
// the result in output would be:
//      [2.0 6.0 5.0 1.0]
void scatter(uniform float* input, uniform int* indices,
             uniform float* output, uniform int N);

// transposes 'input' NxM matrix into 'output' MxN matrix.
// all matrices are stored row major (notation: NxM = HEIGHTxWIDTH)
void transpose(uniform float* input, uniform float* output,
               uniform int N, uniform int M);
```

请使用上述方法（以及前文 A 问中的函数 `myfunction()`）实现一段在功能上与 `myfunction()` 等价的代码（即计算出相同的输出），但在执行 `myfunction()` 时**几乎不会遭受 SIMD 分化**。**你的方案可以使用上述全部辅助函数，也可以只使用其中一部分。** 你可以编写伪代码来分配和初始化数组（例如 `float A[16] = 1.0, 5.0, 3.0 ...`），但你的方案应当仅通过上述序列操作以及对 `myfunction` 的调用来执行实质性计算。**本页有意只留出较小作答空间，以保持答案简洁。**

*Page 12*

---

### Slide 13 · Practice Problem 2：在 GPU 上运行 CUDA 代码（树结构与核函数）

![Slide 13：Practice Problem 2 深度 16 完全二叉树 CUDA 遍历代码](/assets/slides/written2/slide-13.jpg)

**在 GPU 上运行 CUDA 代码（Running CUDA Code on a GPU）**

**PRACTICE PROBLEM 2（练习题 2）**

考虑一棵深度为 16 的完全二叉树，每个节点存储一个浮点数，如下图所示（图中展示了截至深度 2 的部分）。

**二叉树示意图解析**：

- **深度 0（根节点）**：值为 `20`。
- **深度 1**：左子节点为 `123`，右子节点为 `200`。
- **深度 2**：`123` 的左右子节点分别为 `64` 和 `128`；`200` 的左右子节点分别为 `10` 和 `101`；每个深度 2 节点下方继续分出左右子树（标注 `...`）。
- **高亮路径**：图中用浅灰色粗边高亮了 `thread id = 2` 所走的路径。因为十进制 `2` 的二进制为 `...00000010`，从最低位（LSB）开始逐位判断（`0` 走左子树，`1` 走右子树），路径顺序为 `左 → 右 → 左 → 左 → 左 ...`，在图中即 `20 → 123 → 128 →（左子树）...`。

现在设想一个 CUDA 程序：每个 CUDA 线程对从根节点到叶节点路径上的所有数值依次应用函数 `f()` 或 `g()`，并计算这些结果的累加和。线程在树中所走的路径由其线程 ID 决定，具体如下方代码所示（上图中我们高亮标出了线程 ID 为 2 的路径，其二进制为 `...00000010`，即左-右-左-左-左……）。

```cpp
struct Node {
    Node *left, *right;
    float value;
};

void traverse(Node* root, float* output) {
    int threadId = blockDim.x * blockIdx.x + threadIdx.x; // compute 1D thread id
    float sum = 0.0;
    int pathBits = threadId;
    int depth = 0;
    Node* curNode = root;
    while (curNode != NULL) {

        // Consider this a single load of 12 bytes
        // Assume processor doesn't use arithmetic cycles to issue loads
        float val = curNode->value;   // 4 bytes
        Node* left = curNode->left;   // 4 bytes
        Node* right = curNode->right; // 4 bytes

        if (depth % 2 == 0)
            sum += f(val);   // 7 arithmetic instructions
        else
            sum += g(val);   // 7 arithmetic instructions

        // ***** count the lines below as 3 arithmetic instructions
        curNode = (pathBits & 1) ? right : left; // *** line "A" ***
        pathBits >> 1; // shift right by 1 bit
        depth++;
    }

    output[threadId] = sum; // each thread writes its result
}
```

**问题见下一页。**

*Page 13*

---

### Slide 14 · Practice Problem 2：Warp 级 SIMD 分化分析

![Slide 14：Practice Problem 2 32 宽 SIMD Warp 分化问题](/assets/slides/written2/slide-14.jpg)

假设该程序运行在一台 SIMD 宽度（即 CUDA Warp 大小）为 32 的 GPU 上。该程序是否会因 SIMD 分化而导致低利用率？为什么会，或为什么不会？（为简化分析，请假设代码行 A 中的条件运算符 `?` 是一条不会引起分化的单一语句。）

*Page 14*

---

### Slide 15 · Practice Problem 3：综合概念题（A、B 问）

![Slide 15：Practice Problem 3A 与 3B ISPC foreach 与 Cilk cilk_spawn 对比](/assets/slides/written2/slide-15.jpg)

**综合概念题（Miscellaneous Problems）**

**PRACTICE PROBLEM 3（练习题 3）**

**A.** 本课程的一个核心思想是区分**抽象（abstraction）**与**实现（implementation）**。请思考我们学过的两种抽象：ISPC 的 `foreach` 与 Cilk 的 `cilk_spawn` 语法结构。**请简要说明这两种抽象在语义上有何相似之处。**（提示：这些语言结构对所关联的循环迭代做出了怎样的声明？请精确表述！）**然后简要说明它们的底层实现为何大相径庭**（提示：请考虑它们在现代 CPU 上如何映射到执行上下文与 SIMD 向量指令）。作为提醒，下方给出了两者的语法示例：

**ISPC `foreach`**：

```cpp
foreach (i = 0 ... 100) {
    x[i] = y[i];
}
```

**Cilk**：

```cpp
void f(int i, float* x, float* y) {
    x[i] = y[i]
}

for (int i=0; i<100; i++) {
    cilk_spawn f(i, x, y);
}
```

**B.** 在讨论 Cilk 时，我们强调 `cilk_spawn foo()` 与普通 C 函数调用 `foo()` 的区别在于：Cilk 调用可以与调用者**异步**执行。请注意，Cilk 并没有显式规定被调用函数一定**与调用者并行运行**。请给出一个理由，说明为什么 Cilk 的设计者有意设计这样一种不规定被调用函数相对于调用者何时执行的语言？

*Page 15*

---

### Slide 16 · Practice Problem 3：LRU 缓存抖动与 RoboCup 加速比（C、D 问）

![Slide 16：Practice Problem 3C 与 3D LRU 缓存全未命中与 Amdahl 定律计算](/assets/slides/written2/slide-16.jpg)

**C.** 考虑一个容量为 32 KB、缓存行大小为 4 字节、全相联（即任意缓存行可以放置在缓存中的任意位置），且采用 LRU（最近最少使用——每次被驱逐的是最久未被访问的缓存行）替换策略的缓存。请解释为什么下面这段代码对数组 `A` 的**每一次数据访问都会发生缓存未命中（cache miss）**。

```cpp
const int SIZE = 1024 * 64;
float A[SIZE];
float sum = 0.0;
for (int reps=0; reps<32; reps++)
    for (int i=0, i<SIZE; i++)
        sum += A[i];
```

**D.** 你的朋友正在为下一届 RoboCup 竞赛设计一台踢足球的机器人。机器人上的软件必须每 **3 ms** 向电机发送一次力矩请求，机器人才能顺利行走。不幸的是，在你朋友当前的实现中，在机器人搭载的 **2 GHz 单核 CPU** 上串行计算一次力矩需要 **20 ms**。结果，你朋友的机器人在无人触碰的情况下就会不断摔倒。你嘲笑了你的朋友，并给他们的机器人取名“内马尔（Neymar）”！

你查看了朋友的代码，发现其中 **20%** 的代码本质上是串行的，其余部分则是完全可并行的。你从办公桌抽屉里翻出了两块处理器：

- **处理器 A**：64 核处理器，主频 1 GHz；
- **处理器 B**：8 核处理器，主频 4 GHz。

你能解决你朋友的性能问题吗？请通过计算他们能达到的最高性能来证明你的答案。

*Page 16*

---

### Slide 17 · Practice Problem 4：Roofline 图带宽反推（A 问）

![Slide 17：Practice Problem 4A 根据 Roofline 曲线计算处理器内存带宽](/assets/slides/written2/slide-17.jpg)

**更多练习（More Practice）**

**PRACTICE PROBLEM 4（练习题 4）**

**A.** 下图展示了一款特定处理器的“屋顶线（roofline）”性能图。图上的每一个点对应一个具有给定算术强度（横轴给出程序每从内存读取 1 字节所执行的算术操作数）的不同程序所达到的性能（纵轴为每秒操作数 ops/sec）。**该处理器可用的内存带宽是多少？请给出具体数值，并用 1–2 句话解释你的答案。**

**提示：思考为什么曲线在图形左侧向右上方倾斜？又为什么在图形右侧变得水平？**

**Roofline 图坐标与曲线数据解析**：

- **横轴**：算术强度 `Arithmetic intensity (ops/byte)`，采用以 2 为底的对数刻度，标有刻度 `0.5`、`1.0`、`2.0`、`4.0`、`8.0`。
- **纵轴**：吞吐量 `Throughput (GOps/sec)`，采用以 2 为底的对数刻度，标有刻度 `5`、`10`、`20`、`40`。
- **曲线走势**：
  - 左侧斜线段（带宽受限区）：从点 `(0.5, 10)` 出发，经过 `(1.0, 20)`，线性斜向上延伸至拐点 `(2.0, 40)`；
  - 右侧水平线段（算力受限区）：从 `(2.0, 40)` 起保持水平，经 `(4.0, 40)` 延伸至 `(8.0, 40)`，并在 `1.0`、`2.0`、`4.0`、`8.0` 处绘有垂直虚线参考线。

*Page 17*

---

### Slide 18 · Practice Problem 4：异步非阻塞发送的并发缺陷（B 问）

![Slide 18：Practice Problem 4B async_send 非阻塞发送引发的数据竞争 Bug](/assets/slides/written2/slide-18.jpg)

**B.** 你的朋友怀疑他们的程序遭受了过高的通信开销，因此为了重叠多条消息的发送过程，他们尝试将代码从同步阻塞发送改为异步非阻塞发送。修改后的代码如下所示（假设由双线程程序中的线程 1 执行）：

```cpp
float mydata[ARRAY_SIZE];
int dst_thread = 2;

update_data_1(mydata);   // updates contents of mydata
async_send(dst_thread, mydata, sizeof(float) * ARRAY_SIZE);
update_data_2(mydata);   // updates contents of mydata
async_send(dst_thread, mydata, sizeof(float) * ARRAY_SIZE);
```

你的朋友跑来对你说：“我的程序不再给出正确结果了。”请指出他们的 Bug 在哪里？

*Page 18*

---

### Slide 19 · Practice Problem 5：理解缓存行为（A、B 问）

![Slide 19：Practice Problem 5A 与 5B 128 KB 全相联缓存未命中率分析](/assets/slides/written2/slide-19.jpg)

**又一道理解缓存行为的练习！（Another exercise on understanding the behavior of caches!）**

**PRACTICE PROBLEM 5（练习题 5）**

考虑下面这段由单个线程在 CPU 上运行的 C 代码，该 CPU 配备了一个缓存行大小为 **64 字节（16 个 `float`）**、总容量为 **128 KB** 的缓存。假设该缓存采用最近最少使用（LRU）驱逐策略，且为全相联（任意缓存行均可放入缓存中任意可用位置）。**该处理器不执行任何数据预取（data pre-fetching）。**

```cpp
const int SIZE = 1024 * 1024 * 1024;
float input[SIZE];         // sizeof(float) * SIZE bytes
float output[SIZE];        // sizeof(float) * SIZE bytes

// assume input is appropriately initialized here

for (int i=0; i<SIZE; i++) {
    output[i] = input[i] * 2.0;
}
```

**A.** 在该 `for` 循环中，对 `input` 的加载操作有多大比例会发生缓存未命中？请简要说明原因。（**提示：请牢记缓存行大小。**）

**B.** 设想代码被改写为如下嵌套 `for` 循环形式：

```cpp
const int SIZE = 8 * 1024;
float input[SIZE];    // sizeof(float) * SIZE bytes
float output[SIZE];   // sizeof(float) * SIZE bytes

// assume input is appropriately initialized here

for (int j=0; j<10000; j++) {
    for (int i=0; i<SIZE; i++) {
        output[i] = output[i] + input[i] * 2.0;
    }
}
```

假设处理器缓存与 A 问完全相同。在 `j > 0` 的“常规情况”下，对 `input` 和 `output` 的所有访问（包括加载与存储）中，有多大比例会发生缓存未命中？请简要说明原因。

*Page 19*

---

### Slide 20 · Practice Problem 5：二维数组遍历与 32 KB 缓存优化（C 问）

![Slide 20：Practice Problem 5C 二维数组遍历与 32 KB 缓存分块优化](/assets/slides/written2/slide-20.jpg)

**C.** 现在考虑下面这段处理二维数组的代码：

```cpp
const int SIZE_1 = 1024 * 1024 * 1024;
const int SIZE_2 = 1024 * 8;
float input[SIZE_1][SIZE_2];
float output[SIZE_1-1][SIZE_2];

// assume input is appropriately initialized here

for (int j=0; j<SIZE_1-1; j++) {
    for (int i=0; i<SIZE_2; i++) {
        output[j][i] = input[j+1][i] + input[j][i];
    }
}
```

现在假设缓存仍具有之前的 **64 字节**缓存行大小，但总容量缩小为 **32 KB**。请重写这段代码以最小化缓存未命中次数。你**只能修改循环结构**（可以增删循环并调整循环边界）以及**修改数组索引方式**，但**不能改变所执行的数学运算次数**。使用伪代码即可，不必严格通过编译。但为了帮助阅卷人理解你的代码，请简短地（用一两句话）概述你方案的核心思路。

*Page 20*

---

### Slide 21 · Practice Problem 6：助教阅卷流水线（A、B 问）

![Slide 21：Practice Problem 6A 与 6B 助教流水线阅卷延迟与稳态吞吐量](/assets/slides/written2/slide-21.jpg)

**阅卷流水线（A Grading Pipeline）**

**PRACTICE PROBLEM 6（练习题 6）**

几位 CS149 助教（CA）组织起来批改期中试卷，你可以假设这份试卷共有 5 道大题。为了保证评分公平，他们决定每道题由同一名助教批改，并将自己组织成一条流水线来批改每份试卷：James 负责第 1 题，Arden 负责第 2 题，Raj 负责第 3 题，Keshav 负责第 4 题，Edmund 负责第 5 题。这几位助教在同一张桌子旁排成一列，对每份试卷，James 批完第 1 题后交给 Arden 批改第 2 题，Arden 批完再交给 Raj 批改第 3 题，以此类推。Pranil 和 Drew 摊了摊手说：“好像只有五道题，那我们这回就在旁边歇着吧！”

假设批改每份试卷各题的耗时如下：

| 助教 | 负责题目 | 单份试卷耗时 |
| :--- | :---: | :---: |
| James | Q1 | 5 分钟 |
| Arden | Q2 | 6 分钟 |
| Raj | Q3 | 15 分钟 |
| Keshav | Q4 | 5 分钟 |
| Edmund | Q5 | 5 分钟 |

助教们以流水线方式批改试卷，以最大化他们的吞吐量。

**A.** 在该配置下，完成任意**单份试卷**全部批改的**延迟**（latency）是多少？

**B.** 助教团队的**稳态吞吐量**（STEADY-STATE THROUGHPUT）是多少（单位：份试卷/小时）？请记住，助教们是流水化批改试卷的，因此 James 一旦批完当前试卷的 Q1，就会立刻拿起下一份试卷继续批改。（虽然这并不影响本题答案——因为题目问的是稳态吞吐量——但假设任意两位助教之间待批试卷堆的上限是一个较小的固定值，可能有助于你思考。）

*Page 21*

---

### Slide 22 · Practice Problem 6：增派人手消除流水线瓶颈（C 问）

![Slide 22：Practice Problem 6C 增派 Pranil 与 Drew 优化流水线瓶颈](/assets/slides/written2/slide-22.jpg)

**C.** 教授们因为助教还没批完试卷而开始焦急，于是给教学团队发了一封愤怒的邮件：“赶紧加快进度！”助教们看向 Pranil 和 Drew 说：“别再上网看关于机器学习加速器的文章了，快来帮忙！”假设 Pranil 和 Drew 批改任意题目的速度与其他助教完全相同，他们应该去帮着批改**哪一道题**？（请只选一道题）请解释原因。教学团队新的稳态吞吐量是多少（单位：份试卷/小时）？（无论选择哪道题，都假设 Pranil 和 Drew 的协助方式是与负责同一题的其他助教**并行批改不同的试卷**；他们的加入并不会缩短单份试卷上单道题的批改时间。）

*Page 22*

---

## 第三部分：课后练习题 7–13（Practice Problems 7–13，Slides 23–37）

### Slide 23 · Practice Problem 7：绘制双核 SIMD 处理器 Roofline 图（A 问）

![Slide 23：Practice Problem 7A 绘制 1 GHz 双核 4 宽 SIMD 处理器 Roofline 曲线](/assets/slides/written2/slide-23.jpg)

**综合练习题（Misc Problems）**

**PRACTICE PROBLEM 7（练习题 7）**

**A.** 我们在课上讲过绘制屋顶线图（roofline graph）的实用价值：它以程序的算术强度（每从内存传输 1 字节所执行的运算次数）为自变量，绘制机器的指令吞吐量（单位：gigaops/sec）。请注意，沿横轴移动意味着改变所运行代码的性质，而纵轴绘制的是机器运行特定程序时的性能。观察下方的屋顶线坐标系。请为如下配置的机器绘制屋顶线曲线：**一台 1 GHz 双核处理器，每个核心每时钟周期可执行一条 4 宽 SIMD 指令**，并连接到一个提供 **4 GB/sec 带宽**的内存系统。*提示：该处理器的峰值吞吐量是多少？运行具有给定算术强度的代码时，它对带宽的需求是多少？回顾：$(\text{ops/second}) \times (\text{bytes/op}) = \text{bytes/sec}$，而算术强度等于 $1 / (\text{bytes/op})$。*

请标出处理器在横轴每个算术强度刻度上运行代码时的预期吞吐量，并用折线连接各点。

**空白坐标系规格说明**：

- **横轴**：算术强度 `Arithmetic intensity (ops/byte)`，对数刻度依次为 `0.5`、`1.0`、`2.0`、`4.0`、`8.0`。
- **纵轴**：吞吐量 `Throughput (GOps/sec)`，对数刻度依次为 `1`、`2`、`4`、`8`。

*Page 23*

---

### Slide 24 · Practice Problem 7：循环融合与算术强度提升（B 问）

![Slide 24：Practice Problem 7B 三循环融合以最大化算术强度](/assets/slides/written2/slide-24.jpg)

**B.** 考虑下面这段 C 代码：

```cpp
float A[VERY_LARGE];
float B[VERY_LARGE];
float C[VERY_LARGE];
float D[VERY_LARGE];
float E[VERY_LARGE];

for (int i=0; i<VERY_LARGE; i++)
    C[i] = A[i] * B[i];

for (int i=0; i<VERY_LARGE; i++)
    D[i] = C[i] + B[i];

for (int i=0; i<VERY_LARGE; i++)
    E[i] = D[i] - A[i];
```

假设 `VERY_LARGE` 非常大，以致每个数组都达到数百 MB 的规模，并且该代码运行在一个配备 **8 MB 缓存的单核处理器**上。请修改该程序以**最大化其算术强度**。你只需要写入输出数组 `E`，如果没有必要，不需要填充 `C` 和 `D`。但是，**请不要改变所执行的数学运算次数**。如果我们假设修改前后该程序都处于**带宽受限**状态，你的修改将使程序性能提升多少倍？

*Page 24*

---

### Slide 25 · Practice Problem 8：Cardinal 四级指令流水线（A–D 问）

![Slide 25：Practice Problem 8A-D 四级指令流水线时序图与基础吞吐延迟分析](/assets/slides/written2/slide-25.jpg)

**Cardinal 处理器流水线（A Cardinal Processor Pipeline）**

**PRACTICE PROBLEM 8（练习题 8）**

快速成长的初创公司 Cardinal Processors, Inc. 打造了一款单核、单线程处理器，它采用一个简单的四级流水线来执行指令。如下图所示，流水线的每一个阶段（分别称为 `IF`、`D`、`EX` 和 `WB` 阶段）对一条指令只需 **1 个时钟周期**即可完成其工作。为简化问题，假设程序中的所有指令均满足这一条件，包括加载（load）和存储（store）指令（内存速度无限快）。

下图展示了包含六条**相互独立指令**的程序在该处理器上的执行情况。*然而，如果指令 B 依赖于指令 A 的结果，那么指令 B 直到指令 A 完成 `WB` 阶段的下一个时钟周期才能开始进入 `IF` 阶段。*

**四级指令流水线时序图解析**：

- **横轴**：时钟周期 `Clocks`（每个刻度代表 1 个时钟周期）。
- **四级流水线阶段定义**：
  - `IF`（橙色）：取指（instruction fetch）
  - `D`（蓝色）：译码与读寄存器（instruction decode + register read）
  - `EX`（黄色）：执行（execute）
  - `WB`（白色）：将结果“写回”寄存器（"write back" results to registers）
- **六条独立指令的排布**：
  - `instruction 1`：周期 1–4 依次执行 `IF`、`D`、`EX`、`WB`；
  - `instruction 2`：周期 2–5 依次执行 `IF`、`D`、`EX`、`WB`；
  - `instruction 3`：周期 3–6 依次执行 `IF`、`D`、`EX`、`WB`；
  - `instruction 4`：周期 4–7 依次执行 `IF`、`D`、`EX`、`WB`；
  - `instruction 5`：周期 5–8 依次执行 `IF`、`D`、`EX`、`WB`；
  - `instruction 6`：周期 6–9 依次执行 `IF`、`D`、`EX`、`WB`。

**A.** 假设程序中的所有指令都是**相互独立**的（是的，这有点不切实际），该处理器的指令吞吐量是多少？

**B.** 假设程序中的每一条指令都**依赖**于前一条指令，该处理器的指令吞吐量是多少？

**C.** 完成单条指令的**延迟**（latency）是多少？

**D.** 设想对 `IF` 阶段进行改造，使其吞吐量提高到每周期可取 **2 条指令**，但处理器的其他任何部分保持不变。此时处理器新的整体最大指令吞吐量是多少？

*Page 25*

---

### Slide 26 · Practice Problem 8：指令相关性与指令级并行改写（E、F 问）

![Slide 26：Practice Problem 8E 与 8F 循环体指令相关吞吐量与循环展开改写](/assets/slides/written2/slide-26.jpg)

**E.** 考虑下面这段 C 程序：

```cpp
float A[500000];
float B[500000];

// assume A is initialized here
for (int i=0; i<500000; i++) {
    float x1 = A[i];
    float x2 = 6 * x1;
    float x3 = 4 + x2;
    B[i] = x3;
}
```

假设我们只考虑循环体中的这四条指令（为简化起见，忽略用于控制循环或计算加载/存储地址的指令），该程序的平均指令吞吐量是多少？（提示：你应当考虑指令间的数据依赖关系，并且至少分析两次循环迭代的工作量。）

**F.** 请修改该程序，使其在该处理器上达到峰值指令吞吐量。请用类 C 伪代码给出你的答案。

*Page 26*

---

### Slide 27 · Practice Problem 8：硬件多线程隐藏流水线相关（G 问）

![Slide 27：Practice Problem 8G OpenMP 多线程隐藏指令相关所需的最小线程数](/assets/slides/written2/slide-27.jpg)

**G.** 现在假设程序恢复为 E 问中的原始代码，但其中的 `for` 循环使用名为 OpenMP 的 C++ 语言扩展进行了并行化。（OpenMP 是一组支持线程级并行执行的 C++ 编译器扩展；在下方代码中，带有 `omp parallel for` 标注的 `for` 循环的各次迭代将由线程池中的多个工作线程并行执行。）

```cpp
// assume iterations of this FOR LOOP are parallelized across multiple
// worker threads in a thread pool.
#pragma omp parallel for
for (int i=0; i<100000; i++) {
    float x1 = A[i];
    float x2 = 2*x1;
    float x3 = 3 + x2;
    B[i] = x3;
}
```

给定这段程序，假设你希望为这颗单核处理器增加硬件多线程能力，以获得峰值指令吞吐量（即执行资源利用率达到 100%）。在不允许修改程序的前提下，你的处理器最少需要支持多少个线程才能实现这一目标？

*Page 27*

---

### Slide 28 · Practice Problem 9：拥有最多 ALU 的教授（有时）能赢（A、B 问）

![Slide 28：Practice Problem 9A 与 9B Kayvon 多核宽 SIMD 处理器与 ISPC 多项式求值](/assets/slides/written2/slide-28.jpg)

**因为拥有最多 ALU 的教授（有时）会赢（Because The Professor with the Most ALUs (Sometimes) Wins）**

**PRACTICE PROBLEM 9（练习题 9）**

考虑下面这段 ISPC 代码，它对整个输入数组中的元素 $x$ 计算多项式 $ax^2 + bx + c$：

```cpp
void polynomial(float a, float b, float c,
                uniform float x[], uniform float output[], int elementsPerTask) {
    uniform int start = taskIndex * elementsPerTask;
    uniform int end = start + elementsPerTask;

    foreach (i = start ... end) {
        output[i] = (a * x[i] * x[i]) + (b * x[i]) + c; // 5 arithmetic ops
    }
}

// assume N is very, very large, and is a multiple of 1024
void run(int N, float a, float b, float c, float* input, float* output) {
    uniform int elementsPerTask = 1024;
    launch[N/elementsPerTask] polynomial(a, b, c, input, output, elementsPerTask);
}
```

Kayvon 教授为了抢占利润极其丰厚的多项式求值市场，打造了一颗塞满 ALU 的多核 CPU。他高喊道：“拥有最多 ALU 的教授就能赢！”这颗处理器具备以下规格：

- **4 个核心**，主频 **1 GHz**，每个核心每时钟周期可执行 1 条 **32 宽 SIMD 浮点指令**（1 次加法、1 次乘法等）；
- 每个核心具备 **2 个硬件执行上下文**；
- 每个核心配备 **1 MB 缓存**，缓存行大小为 **128 字节**（在本题中，假设内存分配均按缓存行对齐，因此每条 SIMD 向量加载或存储指令正好加载或存储一个缓存行；假设缓存命中耗时 0 周期）；
- 处理器连接到一个提供高达 **512 GB/sec 带宽**的内存系统；
- 内存加载（load）延迟为 **95 个时钟周期**（无硬件预取）；为简化起见，假设存储（store）延迟为 0 周期。

**A.** Kayvon 教授这颗处理器的峰值算术吞吐量是多少？

**B.** 在这颗处理器上运行上述 ISPC 程序时，Kayvon 教授应将 ISPC 的 Gang 大小设置为多少？

*Page 28*

---

### Slide 29 · Practice Problem 9：访存延迟瓶颈与架构改进（C、D 问）

![Slide 29：Practice Problem 9C 与 9D 实测峰值占比分析与无需加核的架构改造](/assets/slides/written2/slide-29.jpg)

**C.** Kayvon 教授在他的新处理器上运行这段 ISPC 代码，结果性能并不理想。运行该代码时实际观测到的性能占峰值性能的比例是多少？为什么没能达到峰值性能？

**D.** Olukotun 教授（原题拼作 Olukuton）看到了 Kayvon 的困境，趁机创办了自己的多项式计算处理器公司，其芯片达到了 Kayvon 芯片两倍的性能。Kayvon 叹道：“哎呀糟糕，现在我得把芯片里的核心数翻倍，那可得花一大笔钱。”

助教 Mario 给 Kayvon 写了一封邮件，信中写道：“在你原有设计的基础上，还有另一种方法可以达到峰值性能，而且不需要增加核心。”请描述一种对 Kayvon 教授处理器的改动方案，使其在原始工作负载上能够达到峰值性能。请具体说明你将如何实现峰值性能（给出精确数字）。

*Page 29*

---

### Slide 30 · Practice Problem 9：64 上下文新版处理器与任务切分（E–G 问）

![Slide 30：Practice Problem 9E-G 64 硬件上下文新版处理器与任务粒度负载均衡](/assets/slides/written2/slide-30.jpg)

次年，Kayvon 教授推出了他处理器的新版本。新版本**与本题开头描述的四核处理器完全相同，唯一的区别是现在每个核心支持 64 个硬件执行上下文**。同时，ISPC 代码也改为计算更复杂的多项式。在下方代码中，假设 `coeffs` 是一个包含几百个多项式系数的数组，而 `expensive_polynomial`（代码中写作 `expensive_poly`）包含数百条算术运算。

```cpp
void polynomial(uniform float coeffs[], uniform float input[],
                uniform float output[], int elementsPerTask) {
    uniform int start = taskIndex * elementsPerTask;
    uniform int end = start + elementsPerTask;
    foreach (i = start ... end) {
        output[i] = expensive_poly(coeffs, input[i]); // 100's of arithmetic ops
    }
}

void run(int N, float* coeffs, float* input, float* output) {
    uniform int elementsPerTask = 1024;
    launch[N/elementsPerTask] polynomial(coeffs, input, output, elementsPerTask);
}
```

**E.** Kayvon 教授这款新处理器的峰值算术吞吐量是多少？

**F.** 设想分别在 $N = 8 \times 1024$ 和 $N = 64 \times 1024$ 的情况下运行该程序。假设系统能够以高效方式将工作线程调度到可用的执行上下文上，这两个 $N$ 值中是否有哪一个能让程序接近机器的峰值利用率？为什么能，或为什么不能？（为简化分析，假设任务启动开销可以忽略不计。）

**G.** 现在考虑 $N = 9 \times 1024$ 的情况。此时会出现什么性能问题？请描述一种简单的代码修改，使程序能够获得接近机器峰值的利用率。（假设任务启动开销可以忽略不计。）

*Page 30*

---

### Slide 31 · Practice Problem 10：基于消息传递实现屏障同步

![Slide 31：Practice Problem 10 使用阻塞收发原语实现消息传递屏障](/assets/slides/written2/slide-31.jpg)

**消息传递（Sending Messages）**

**PRACTICE PROBLEM 10（练习题 10）**

在课上我们讨论过 `barrier()` 同步原语：在系统中的所有线程都到达屏障之前，没有任何线程能够越过该屏障继续执行。（换句话说，在确认所有线程都已经调用了 `barrier()` 之前，对 `barrier()` 的调用不会返回给调用者。）请考虑在一个**只允许通过阻塞发送（blocking send）和阻塞接收（blocking receive）进行通信**的消息传递程序中实现一个屏障。仅使用下方定义的辅助函数来实现 `barrier()`。你的方案不得对系统中的线程总数做任何特定假设。请牢记：消息传递程序中的所有线程都在各自的独立地址空间中执行——**不存在共享变量**。

```cpp
// send msg with id msgId and contents msgValue to thread dstThread
void blockingSend(int dstThread, int msgId, int value);

// recv message from srcThread. Upon return, msgId and msgValue are populated
void blockingRecv(int srcThread, int* msgId, int* msgValue);

// returns the id of the calling thread
int getThreadId();

// returns the number of threads in the program
int getNumThreads();
```

*Page 31*

---

### Slide 32 · Practice Problem 11：综合简答题（Cilk 异步调用语义）

![Slide 32：Practice Problem 11A Cilk cilk_spawn 异步调用语义设计动机](/assets/slides/written2/slide-32.jpg)

**综合简答题（Miscellaneous Short Problems）**

**PRACTICE PROBLEM 11（练习题 11）**

**A.** 在讨论 Cilk 时，我们强调 `cilk_spawn foo()` 与普通 C 函数调用 `foo()` 的区别在于：Cilk 调用可以与调用者异步执行。请注意，Cilk 并没有显式规定被调用函数一定**与调用者并行运行**。请给出一个理由，说明为什么 Cilk 的设计者有意设计这样一种不规定被调用函数相对于调用者何时执行的语言？

> **译注**：原版作业 PDF 在此处复用了与 Practice Problem 3B（Slide 15）相同的简答题作为独立练习页。

*Page 32*

---

### Slide 33 · Practice Problem 12：综合练习题（Roofline 曲线绘制，A 问）

![Slide 33：Practice Problem 12A 绘制双核 4 宽 SIMD 处理器 Roofline 曲线](/assets/slides/written2/slide-33.jpg)

**综合练习题（Misc Problems）**

**PRACTICE PROBLEM 12（练习题 12）**

**A.** 我们在课上讲过绘制屋顶线图（roofline graph）的实用价值：它以程序的算术强度（每从内存传输 1 字节所执行的运算次数）为自变量，绘制机器的指令吞吐量（单位：gigaops/sec）。请注意，沿横轴移动意味着改变所运行代码的性质，而纵轴绘制的是机器运行特定程序时的性能。观察下方的屋顶线坐标系。请为如下配置的机器绘制屋顶线曲线：**一台 1 GHz 双核处理器，每个核心每时钟周期可执行一条 4 宽 SIMD 指令**，并连接到一个提供 **4 GB/sec 带宽**的内存系统。*提示：该处理器的峰值吞吐量是多少？运行具有给定算术强度的代码时，它对带宽的需求是多少？回顾：$(\text{ops/second}) \times (\text{bytes/op}) = \text{bytes/sec}$，而算术强度等于 $1 / (\text{bytes/op})$。*

请标出处理器在横轴每个算术强度刻度上运行代码时的预期吞吐量，并用折线连接各点。

**空白坐标系规格说明**：

- **横轴**：算术强度 `Arithmetic intensity (ops/byte)`，对数刻度依次为 `0.5`、`1.0`、`2.0`、`4.0`、`8.0`。
- **纵轴**：吞吐量 `Throughput (GOps/sec)`，对数刻度依次为 `1`、`2`、`4`、`8`。

> **译注**：原版作业 PDF 在 Slide 33–35 复用了与 Practice Problem 7A、3C、7B 相同的三道题组成 Practice Problem 12。

*Page 33*

---

### Slide 34 · Practice Problem 12：全相联 LRU 缓存全未命中分析（B 问）

![Slide 34：Practice Problem 12B 32 KB 全相联 LRU 缓存抖动分析](/assets/slides/written2/slide-34.jpg)

**B.** 考虑一个容量为 32 KB、缓存行大小为 4 字节、全相联（即任意缓存行可以放置在缓存中的任意位置），且采用 LRU（最近最少使用——每次被驱逐的是最久未被访问的缓存行）替换策略的缓存。请解释为什么下面这段代码对数组 `A` 的**每一次数据访问都会发生缓存未命中（cache miss）**。

```cpp
const int SIZE = 1024 * 64;
float A[SIZE];
float sum = 0.0;
for (int reps=0; reps<32; reps++)
    for (int i=0, i<SIZE; i++)
        sum += A[i];
```

*Page 34*

---

### Slide 35 · Practice Problem 12：三循环融合与算术强度优化（C 问）

![Slide 35：Practice Problem 12C 三循环融合最大化算术强度与性能提升](/assets/slides/written2/slide-35.jpg)

**C.** 考虑下面这段 C 代码：

```cpp
float A[VERY_LARGE];
float B[VERY_LARGE];
float C[VERY_LARGE];
float D[VERY_LARGE];
float E[VERY_LARGE];

for (int i=0; i<VERY_LARGE; i++)
    C[i] = A[i] * B[i];

for (int i=0; i<VERY_LARGE; i++)
    D[i] = C[i] + B[i];

for (int i=0; i<VERY_LARGE; i++)
    E[i] = D[i] - A[i];
```

假设 `VERY_LARGE` 非常大，以致每个数组都达到数百 MB 的规模，并且该代码运行在一个配备 **8 MB 缓存的单核处理器**上。请修改该程序以**最大化其算术强度**。你只需要写入输出数组 `E`，如果没有必要，不需要填充 `C` 和 `D`。但是，**请不要改变所执行的数学运算次数**。如果我们假设修改前后该程序都处于**带宽受限**状态，你的修改将使程序性能提升多少倍？

*Page 35*

---

### Slide 36 · Practice Problem 13：融合，融合，再融合（数学库与调用链）

![Slide 36：Practice Problem 13 cs149_math 数学库实现与多步调用程序](/assets/slides/written2/slide-36.jpg)

**融合，融合，再融合（Fusion, Fusion, Fusion）**

**PRACTICE PROBLEM 13（练习题 13）**

你的老板让你采购一台计算机来运行下面这段程序。该程序调用了一个数学库（`cs149_math`）。这些库函数的含义显而易见，但下方仍给出了 `cs149math_add` 和 `cs149math_sum` 两个函数的示例实现：

```cpp
const int N = 10000000; // very large

void cs149math_sub(float* A, float* B, float* output);
void cs149math_mul(float* A, float* B, float* output);

void cs149math_add(float* A, float* B, float* output) {
    // Recall from written asst 1 that this OpenMP directive tells the
    // C compiler that iterations of the for loop are independent, and
    // that implementations of C compilers that support
    // OpenMP will parallelize this loop using multiple threads.
    #omp parallel for
    for (int i=0; i<N; i++)
        output[i] = A[i]+B[i];
}

float cs149math_sum(float* A) {    // compute sum of all elements of the input array
    atomic<float> x = 0.0;
    #omp parallel for
    for (int i=0; i<N; i++)
        x += A[i];
    return x;
}

//////////////////////////////////////////////////////////////////
// The program is below:
//////////////////////////////////////////////////////////////////

// assume arrays are allocated and initialized
float* src1, *src2, *src3, *tmp1, *tmp2, *tmp3, *dst;

cs149math_add(src1, src2, tmp1);   // 1
cs149math_mul(tmp1, src3, tmp2);   // 2
cs149math_mul(tmp2, src1, tmp3);   // 3
float x = cs149math_sum(tmp2) / N; // 4
if (x > 10.0) {
    cs149math_mul(tmp3, src1, tmp1); // 5
    cs149math_add(src1, tmp1, tmp2); // 6
    cs149math_add(src1, tmp2, dst);  // 7
} else {
    cs149math_add(tmp3, src2, tmp1); // 8
    cs149math_mul(src2, tmp1, tmp2); // 9
    cs149math_mul(src2, tmp2, dst);  // 10
}
```

**问题见下一页……**

*Page 36*

---

### Slide 37 · Practice Problem 13：算子融合后的算术强度与硬件选型

![Slide 37：Practice Problem 13 Computer A 与 Computer B 选型与算术强度分析](/assets/slides/written2/slide-37.jpg)

你有两台价格相同的计算机可供选择（假设两台机器均配备相同的 16 MB 缓存，且访存延迟为 0）：

1. **Computer A**：4 核，1 GHz，4 宽 SIMD，192 GB/sec 内存带宽；
2. **Computer B**：4 核，1 GHz，8 宽 SIMD，128 GB/sec 内存带宽。

**假设允许你重写代码，包括按需替换掉库函数调用**（前提是计算结果完全一致——你可以跨核心并行化、向量化、重排循环等，但**不允许**改变数学运算本身，例如把加法改写为乘法、消除公共子表达式等）。请假设每次加载和存储均产生 4 字节的数据传输（同时假设 $1\text{ GB} = 10^9\text{ bytes}$），给出你改写后新程序的**算术强度**。据此，你应该选择哪一台机器？为什么？（如果你决定修改程序，请给出改动的伪代码描述：哪些部分被并行化、哪些部分被向量化、循环结构长什么样等。）

*Page 37*

---

## 第四部分：正式计分题 6（Graded Problem 6，Slides 38–39）

### Slide 38 · Problem 6：一段有趣的 CUDA 程序（背景与 A 问）

![Slide 38：Problem 6A sortOfExp CUDA 核函数与每 Warp 执行周期计算](/assets/slides/written2/slide-38.jpg)

**一段有趣的 CUDA 程序（An Interesting CUDA Program）**

**Problem 6（计正确性，30 分）**

考虑下面实现的 CUDA 函数 `sortOfExp()`。这个函数很像幂运算函数，但又不完全一样。严格来说，对于大于或等于 2 的 `expValue`，它计算的是：

$$2 \times 2 \times 4^{\text{expValue}-2} \times \text{baseValue}^{\text{expValue}}$$

```cpp
__global__ void sortOfExp(int* inputExps, float* inputValues) {
    int threadId = blockIdx.x * blockDim.x + threadIdx.x;
    int expValue = inputExps[threadId];       // 1 int memory load
    float baseValue = inputValues[threadId];  // 1 float memory load
    float result = 1.0;

    for (int i=0; i<expValue; i++) {  // assume loop arithmetic is "free"
        result *= baseValue;          // 1 arithmetic op
        if (i < 2) {                  // assume this check is "free"
            result *= 2.0f;           // 1 arithmetic op
        } else {
            result *= 4.0f;           // 1 arithmetic op
        }
    }
    resultValues[threadId] = result;  // 1 float memory store
}
```

你在一个大小为 $1024 \times 1024 \times 1024$ 的 `inputExps` 数组上运行这个 CUDA 程序，数组以 1 到 8 之间的随机整数初始化，并且每连续 8 个数值中**至少包含一个数值 8**。例如：

```text
1 3 5 8 1 1 2 8   1 1 1 1 1 2 8 1   3 8 8 8 3 1 7 2   8 8 8 8 8 8 8 8 ...
```

你的应用程序会一次性批量启动 $1024^3$ 个 CUDA 线程（每个线程生成一个输出值）。尽管与本题无关，你可以假设线程块大小为 32。

请假设程序运行在如下规格的 GPU 上：主频 **1 GHz**，共 **8 个核心**（在 NVIDIA 术语中称为“SM”）。每个核心的 SIMD 宽度为 **32**（与 NVIDIA GPU 一致），拥有容纳 **32 个 CUDA 线程**的执行上下文（即 1 个“Warp”），且每个时钟周期能以 SIMD 方式为该 Warp 中的所有线程执行 **1 条指令**（算术、加载或存储指令；加载和存储与算术指令一样，各需 1 个周期发射/执行）。

**A.（10 分）** 假设具有连续线程 ID 的 CUDA 线程在同一个 Warp 中执行，那么完成每个 Warp 所包含的全部 CUDA 线程需要多少个时钟周期？请将发射加载指令和存储指令所消耗的周期一并计入你的计算中。

*Page 38*

---

### Slide 39 · Problem 6：带宽受限判定与隐藏访存延迟的最小 Warp 数（B、C 问）

![Slide 39：Problem 6B 与 6C GPU 带宽瓶颈分析与隐藏 75 周期延迟所需上下文数](/assets/slides/written2/slide-39.jpg)

**B.（10 分）** 无论你在上一问算出的答案是多少，现在我们统一假设上述程序为每个 Warp 发射全部指令共需要 **30 个处理器周期**。（请注意，30 并不是 A 问的正确答案，我们只是为了避免前后小题答案耦合而在此做此假设。）假设 GPU 规格与 A 问相同（1 GHz、8 个 SM 核心、32 宽 SIMD、每核 32 个执行上下文作为一个 Warp 协同运行），但现在该 GPU 的内存系统具有 **0 访存延迟**以及 **32 GB/sec 的内存带宽**。

在此设定下，该程序在这块 GPU 上是**访存受限（memory bound）**还是**计算受限（compute bound）**？请展示你的计算过程；如果你得出它是带宽受限的结论，请估算 GPU 在等待内存上所花费的时间比例。你可以将每次读取计为 4 字节内存流量，每次写入计为 4 字节内存流量；为便于计算，将 $1\text{ GB}$ 视为 $10^9\text{ bytes}$。

**C.（10 分）** 现在设想保持程序不变，并且与 B 问一样，假设每个 Warp 执行完一次核函数需要 30 个周期的（加载/存储/算术）指令。但现在 GPU 改为拥有**无限内存带宽**，且**内存延迟为 75 个时钟周期**（在第 0 周期发射的加载指令在第 75 周期可供使用）。假设 GPU 能支持无限数量的在途（outstanding）内存事务，并且 GPU 核心**绝不会**因等待存储（store）完成而停顿。在这些条件下，为了确保 GPU 核心**绝不会**因等待内存而停顿，每个核心最少需要多少个 CUDA 线程执行上下文（或者等价地，最少需要多少个 Warp 对应的执行上下文）？

*Page 39*

---

## 第五部分：课后练习题 14（Practice Problem 14：PKPU2.0，Slides 40–43）

### Slide 40 · Practice Problem 14：推出元宇宙 GPU —— PKPU2.0（架构与 A 问）

![Slide 40：Practice Problem 14A PKPU2.0 GPU 架构规格与峰值浮点吞吐量](/assets/slides/written2/slide-40.jpg)

**推出 PKPU2.0：面向元宇宙的 GPU（Introducing PKPU2.0: The GPU for the Metaverse）**

**PRACTICE PROBLEM 14（练习题 14）**

受到此前练习题和期中模拟题中早期成功的鼓舞，你们的 CS149 授课教师决定进军 GPU 设计行业、正面挑战 NVIDIA，并正式推出 **PKPU2.0**……一款（据他们营销团队宣称）专为元宇宙应用打造的 GPU！（PKPU 代表 Prof. Kayvon Processing Unit，或 Prof. Kunle Processing Unit。）PKPU2.0 运行 CUDA 程序的方式与课上讨论过的 NVIDIA GPU 完全相同，但具有如下硬件特征：

- 处理器拥有 **16 个核心**（类似于 NVIDIA 的 SM），主频为 **1 GHz**；
- 核心以隐式 SIMD 方式执行 CUDA 线程，将 **32 个连续编号的 CUDA 线程**编组，使用同一条指令流协同执行（即 PKPU2.0 实现了 32 宽的“Warp”）；
- 每个核心最多可为 **256 个 CUDA 线程**（即 **8 个 PKPU2.0 Warp**）提供执行上下文。与课上讨论的 GPU 一样，一旦某个 CUDA 线程被分配到一个执行上下文，处理器会一直将该线程运行至结束，之后才会为该上下文分配新的 CUDA 线程；
- 核心每时钟周期取指并译码 **1 条单精度浮点算术指令**（加法、乘法、比较等，即每个 ALU 每周期完成 1 次浮点运算）。请记住，该指令在那个时钟周期内作用于整个 Warp，因此每个周期恰好只有 **1 个 Warp** 向前推进。与前面多道题目一样，你可以假设所有其他指令（整型运算、加载/存储指令）均为“免费”，因为它们由核心中的其他硬件单元执行，而不占用主浮点 ALU。

**A.** 在峰值利用率下运行时，PKPU2.0 执行浮点数学运算的最大吞吐量是多少？

*Page 40*

---

### Slide 41 · Practice Problem 14：核函数执行与指令流分化判断（B 问）

![Slide 41：Practice Problem 14B CUDA 核函数输入模式与指令流分化分析](/assets/slides/written2/slide-41.jpg)

**B.** 考虑一次在该处理器上执行如下 CUDA 核函数的启动调用。在该程序中，每个 CUDA 线程利用输入数组 `X` 中的一个元素计算输出数组 `Y` 中的对应元素。假设：（1）程序运行在包含 **1.28 亿（128 million）个元素**的大数组上；（2）该 CUDA 程序编译时使用的 CUDA 线程块大小为 **128 个线程**；（3）批量线程启动创建了足够多的线程块，使得输出数组的每个元素恰好对应一个 CUDA 线程。

```cpp
__global__ void my_cuda_function(float* X, float* Y) {

    // get array index from CUDA block/thread id
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    float val = X[idx];         // load instr

    float output;
    float val2 = 2.0 * val;     // 1 arithmetic cycle
    if (val2 > 0.0) {           // 1 arithmetic cycle
        output = f1(val);       // 14 arithmetic cycles
    } else {
        output = f2(val);       // 14 arithmetic cyles
    }

    Y[idx] = output;            // memory store
}
```

输入数组 `X` 中的数值具有如下周期规律（请记住总计有 1.28 亿个元素）：

```text
[  1.0,  2.0, ...,  32.0,
  -1.0, -2.0, ..., -32.0,
   1.0,  2.0, ...,  32.0,
  -1.0, -2.0, ..., -32.0, ...]
```

这个工作负载是否会遭受指令流分化（instruction stream divergence）？请明确回答 **是（YES）** 或 **否（NO）**，并解释原因。

*Page 41*

---

### Slide 42 · Practice Problem 14：算术强度、延迟隐藏与带宽瓶颈（C–E 问）

![Slide 42：Practice Problem 14C-E Warp 级算术强度、50 周期延迟隐藏与 128 GB/s 带宽分析](/assets/slides/written2/slide-42.jpg)

**C.** 给定上一问所示的输入数值，该程序的算术强度是多少？**请以“PKPU2.0 浮点算术周期数（需考虑潜在分化）除以从内存传输的字节数”来表示**，并将答案写作分数形式。（提示：以一个 Warp 为粒度来计算最为方便！）

**D.** **假设在 PKPU2.0 上，内存加载（load）延迟为 50 个时钟周期**（假设存储延迟为 0，且暂时假设内存系统带宽非常高）。PKPU2.0 是否有能力隐藏加载操作带来的全部访存延迟？为什么能，或为什么不能？

**E.** 现在假设 PKPU2.0 的内存系统拥有 **128 GB/sec 的带宽**（且加载延迟仍为 50 个周期）。该程序在 PKPU2.0 上是计算受限还是带宽受限？（请展示得出结论的计算过程。）如果你判定 PKPU2.0 运行该代码时处于带宽受限状态，请给出此时处理器的利用率。**请记住：PKPU2.0 拥有 16 个运行在 1 GHz 的核心。**

*Page 42*

---

### Slide 43 · Practice Problem 14：四种硬件升级方案对比与加速比评估（F 问）

![Slide 43：Practice Problem 14F 四种 PKPU2.0 硬件升级方案对比与加速比分析](/assets/slides/written2/slide-43.jpg)

**F.** 你受聘去提升 PKPU2.0 在该工作负载上的性能。你手头有四个可选方案：

- **(a)** 将每个核心支持的最大 CUDA 线程执行上下文数量提升为原来的 **$2\times$**；
- **(b)** 将内存带宽提升为原来的 **3 倍**；
- **(c)** 增加一个可容纳输入与输出数组各 $1/2$ 元素的数据缓存；
- **(d)** 将 SIMD 宽度（即 Warp 大小）加倍至 **64**（同时仍维持每个周期为单个 Warp 执行恰好 1 条指令的能力）。

为了在给定输入数据上获得最佳性能，你会选择哪一个方案？与原始未修改的 PKPU2.0 相比，你预计这一改动会带来多大的**加速比**？请解释原因。（注意：假设在 CUDA 程序开始执行时，所有输入/输出数据都位于主存中，并不常驻于缓存内。）

*Page 43*
