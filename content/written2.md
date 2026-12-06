本页完整收录并忠实翻译 **Stanford CS149（Parallel Computing）书面作业 2（Written Assignment 2）** 的全部正式计分题（Graded Problems）与全部课后练习题（Practice Problems）。所有代码片段、指令序列、数据表、架构参数及官方原图均严格保留，便于逐题对照原版 PDF 进行推演与自测；如需查看全套推导解答与考场陷阱剖析，可随时切换至右上角 **[交互精学版 →](../guide/written2/)**。

---

## 书面作业 2（Written Assignment 2）：算子融合、SIMD/CUDA 分化、同步原语与 Roofline 分析

### Problem 1：融合还是不融合（计正确性，20 分）

考虑如下调用辅助函数 `f1()`、`f2()`、`f3()` 的 C 程序（假设这些辅助函数仅执行算术运算）。其中 `parallel_for` 表示该循环的工作被完美并行化到各工作线程（线程启动与归并视为零开销）：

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

parallel_for(int i=0; i<N; i++)        // ****** parallel loop
    d[i] = c[i] / maxValue;            // 1 float op

parallel_for(int i=0; i<N; i++)        // ****** parallel loop
    e[i] = f3(d[i]);                   // f3 performs 4 float ops
```

**A.（10 分）** 老板表示愿意建造一台拥有无限核心数、无限内存带宽和零访存延迟的机器，只求相对单核串行版获得 **$20\times$ 加速比**。假设**不能修改代码**，这是否可能？若不可能，请解释原因；若可能，请给出所需的最少核心数。

**B.（10 分）** 现假设该程序运行在一台 **10 核单线程**计算机上，每核主频 **1 GHz**、每周期执行 1 条浮点指令，零访存延迟，内存带宽 **4 GB/s**（按 $1\text{ GB} = 10^9\text{ B}$ 计算），并配备所有核心共享的 **256 KB 数据缓存**。现在**允许你重写程序以获得最高性能**，且可使用原子操作 `atomicMax(float* a, float b)`（原子地将 `*a` 更新为 `max(*a, b)`）。请重写程序，并给出 $N = 10^9$ 时修改后程序的总运行时间（秒）。仅计浮点运算；对缓存中数据的读写视为免费；每次从主存读或写 1 个 `float` 计为 4 字节流量。

---

### Problem 2：彻底理解 SPMD 与 SIMD（计正确性，20 分）

**A.（10 分）** 考虑如下 ISPC 程序，以 Gang 大小为 8 编译并运行在 8 宽 SIMD 核心上：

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

假设仅计代码中标注的浮点算术运算（访存、整型运算与比较免费），请构造一个使该程序产生**最差 SIMD 利用率**的输入，并给出该输入下的 SIMD 利用率（可用分数表示）。

**B.（计正确性，10 分）[本题与 A 问独立]** 考虑如下 CUDA 程序：一个线程块中的所有 CUDA 线程各自沿一棵二叉树随机下探一条路径，并计算路径上遇到的最大元素值：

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

假设仅启动 **1 个线程块**，块大小为 **1024 个 CUDA 线程**，GPU 的 Warp 大小（SIMD 宽度）为 **32**。若该 Kernel 运行在一棵**深度为 10 的满二叉树（Complete Binary Tree）**上（深度 0–9 的所有节点均有两个子节点，深度 10 的所有节点均为叶节点），该 CUDA Kernel 的 SIMD 利用率如何？请说明理由。

---

### Problem 3：一个屏障胜过一千把锁（计正确性，20 分）

考虑如下 SPMD 风格 C 代码（非 ISPC），由 4 个线程协作统计数组 `data`（元素取值 $[0, 100)$）的 10 桶直方图（`bins[i]` 统计落入 $[10i, 10(i+1))$ 的元素个数）：

```cpp
const int N = VERY_LARGE_NUMBER; // assume N is a very large number
const int NUM_THREADS = 4;
int data[N];
int bins[10];                    // assume initialized to 0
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

**A.（10 分）** 在 4 核处理器上运行该程序，结果正确且工作量均分到 4 个线程，但几乎没有获得相对单线程版本的加速。请指出其中最显著的性能瓶颈。

**B.（10 分）** 假设不使用任何锁，仅允许调用**一次 `barrier()`**，请给出一个能在 4 个线程上实现良好负载均衡与扩展性的解决方案（允许分配新的全局或线程私有变量；提示：$N$ 远大于直方图桶数 10）。

---

### Problem 4：面向图计算的数据并行思维（计完成度，20 分）

一种高效表示有向图的数组结构（CSR 格式）如下：

```cpp
int   NUM_VERTS;                  // number of verts in the graph
int   NUM_EDGES;                  // total number of edges in the graph
float vertValues[NUM_VERTS];      // the value stored at each vertex
int   edgeStarts[NUM_VERTS+1];    // edgeStarts[v]: first edge index leaving v; edgeStarts[NUM_VERTS] = NUM_EDGES
int   edges[NUM_EDGES];           // destination vertex index of each directed edge
```

例如，对于 4 顶点、8 条有向边的示例图：`vertValues = {1.5, 3.1, 5.0, 4.2}`，`edgeStarts = {0, 3, 5, 7, 8}`，`edges = {1,2,3, 0,3, 1,3, 2}`。如下串行代码将每个顶点的新值设为所有出边邻接顶点值的平均值：

```cpp
float newVertValues[NUM_VERTS];
for (int v=0; v<NUM_VERTS; v++) {
    int start = edgeStarts[v];
    int end = edgeStarts[v+1];
    float sum = 0.0;
    for (int e=start; e<end; e++) {
        sum += vertValues[edges[e]];
    }
    int numEdges = end-start;
    newVertValues[v] = sum / numEdges;
}
```

现提供如下数据并行库函数（以及 `output = map(f, input)` 和 `allOnes(myArray, N)` 等初始化函数）：

```cpp
// gathers from input into output according to indices (N = size of output & indices)
void gather(T* input, int* indices, T* output, int N);

// scatters from input to output according to indices (N = size of input & indices)
void scatter(T* input, int* indices, T* output, int N);

// performs an **inclusive** segmented scan with '+' according to segmentStarts
// example: input=[1,2,3,4,5], segmentStarts=[1,0,1,0,0] --> output=[1,3,3,7,12]
void segmentedScan(T* input, bool* segmentStarts, T* output, int N);

// shifts all values in input left by 1 element (N = input size, output size = N-1)
// example: input=[1,2,3,4] --> output=[2,3,4]
void shiftLeft(T* input, T* output, int N);
```

**A.（5 分）** 给定 `edgeStarts`（取前 `NUM_VERTS` 个元素），构造长度为 `NUM_EDGES` 的数组 `segmentStarts`，在每条对应新顶点起始边的位置为 `1`，其余为 `0`（对示例图应为 `[1,0,0,1,0,1,0,1]`）。

**B.（10 分）** 假设已有正确的 `segmentStarts` 及上述图数组，仅使用数据并行原语库与 `map`，计算长度为 `NUM_VERTS` 的数组 `vertSums`，其中 `vertSums[v]` 为顶点 $v$ 所有出边邻接点的值之和（暂不做除法）。请定义所需 `map` 辅助函数。

**C.（5 分）** 给定 B 问得到的 `vertSums`，计算长度为 `NUM_VERTS` 的 `newVertValues`（允许使用按元素数组加减除 `a = b + c`、`a = b / c`，不同长度数组按较短者截断）。

---

### Problem 5：粒子模拟（计完成度，20 分）

考虑利用引力对称性（`gravity(i, j) == gravity(j, i)`）的 $O(N^2 / 2)$ 粒子受力模拟程序，运行在**无限内存带宽的双核处理器**上：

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
            particles[i].force += force;
            unlock(particles[i].l);
            lock(particles[j].l);
            particles[j].force += force;
            unlock(particles[j].l);
        }
    }
}
```

**A.（10 分）** 尽管代码只调用了 $N^2 / 2$ 次 `gravity()`，却执行了 $N^2$ 次加锁/解锁。请修改代码将加锁/解锁次数减少 **$2\times$**（不允许分配额外变量，也不允许改变循环迭代到线程的映射方式）。

**B.（10 分）[与 A 问独立]** 原始代码中还存在另一个与加锁/解锁次数无关的重大性能缺陷。请描述该问题并给出一种可行的解决方案。

---

### Problem 6：一段有趣的 CUDA 程序（计正确性，30 分）

考虑如下 CUDA Kernel `sortOfExp()`（对 $\text{expValue} \ge 2$ 计算 $2 \times 2 \times 4^{\text{expValue}-2} \times \text{baseValue}^{\text{expValue}}$）：

```cpp
__global__ void sortOfExp(int* inputExps, float* inputValues) {
    int threadId = blockIdx.x * blockDim.x + threadIdx.x;
    int expValue = inputExps[threadId];        // 1 int memory load
    float baseValue = inputValues[threadId];   // 1 float memory load
    float result = 1.0;
    for (int i=0; i<expValue; i++) {           // assume loop arithmetic is "free"
        result *= baseValue;                   // 1 arithmetic op
        if (i < 2) {                           // assume this check is "free"
            result *= 2.0f;                    // 1 arithmetic op
        } else {
            result *= 4.0f;                    // 1 arithmetic op
        }
    }
    resultValues[threadId] = result;           // 1 float memory store
}
```

输入数组 `inputExps` 大小为 $1024 \times 1024 \times 1024$，元素为 1 到 8 之间的随机整数，且**每组连续 8 个元素中至少有 1 个等于 8**。应用批量启动 $1024^3$ 个 CUDA 线程（每线程块 32 线程）。目标 GPU 主频 **1 GHz**，含 **8 个核心（SM）**，SIMD 宽度（Warp 大小）为 **32**，每核维护 32 个执行上下文（1 个 Warp），每周期以 SIMD 方式为整个 Warp 执行 1 条指令（算术、加载或存储均占 1 周期）。

**A.（10 分）** 假设连续编号的 CUDA 线程在同一 Warp 内执行，完成每个 Warp 的 CUDA 线程共需多少个时钟周期（包括发射加载和存储指令的周期）？

**B.（10 分）** 无论 A 问答案如何，本题假设每个 Warp 发射所有指令共需 **30 个处理器周期**。GPU 规格同 A 问（1 GHz，8 SM，32 宽 SIMD，每核 1 个 Warp），但内存系统具有 **0 延迟**和 **32 GB/s** 带宽（读、写各按 4 字节流量计，$1\text{ GB} = 10^9\text{ B}$）。该程序在此 GPU 上是**带宽受限**还是**计算受限**？若带宽受限，请估算 GPU 等待内存的时间占比。

**C.（10 分）** 仍假设每个 Warp 执行 30 周期指令（含加载/存储/算术），但 GPU 改为拥有**无限带宽**、内存读延迟 **75 周期**（周期 0 发射的 Load 在周期 75 可用），支持无限个未完成访存请求，且写操作永不阻塞。在此条件下，每个 SM 至少需要多少个 CUDA 线程执行上下文（或等价地，多少个 Warp 的执行上下文），才能确保 GPU 核心**永不因等待内存而停顿**？

---

### Practice Problem 1：ISPC 中的数据并行思维

假设提供如下三个集合操作函数：`doubleSort`（按 `input1` 排序并同步置换 `input2`）、`scatter`（按 `indices` 散射）、`transpose`（$N \times M$ 行主序矩阵转置为 $M \times N$）：

```cpp
void doubleSort(uniform float* input1, uniform int* input2,
                uniform float* output1, uniform int* output2, uniform int N);
void scatter(uniform float* input, uniform int* indices,
             uniform float* output, uniform int N);
void transpose(uniform float* input, uniform float* output,
               uniform int N, uniform int M);
```

请结合书面作业 1 Problem 5 中的 `myfunction()` 与上述原语，编写功能等价但几乎**消除所有 SIMD 分化**的伪代码（可分配和初始化辅助数组，但核心计算必须通过上述原语及 `myfunction` 完成）。

---

### Practice Problem 2：在 GPU 上运行 CUDA 二叉树遍历

考虑一棵深度为 16、每个节点保存 1 个 `float` 的满二叉树。每个 CUDA 线程根据其 `threadId` 的二进制位决定从根到叶的路径（如 `threadId = 2` 即 `...000010` 对应左-右-左-左……），并对沿途节点值依深度奇偶交替应用 `f(val)` 或 `g(val)` 求和：

```cpp
struct Node {
    Node *left, *right;
    float value;
};

void traverse(Node* root, float* output) {
    int threadId = blockDim.x * blockIdx.x + threadIdx.x;
    float sum = 0.0;
    int pathBits = threadId;
    int depth = 0;
    Node* curNode = root;
    while (curNode != NULL) {
        // Consider this a single load of 12 bytes
        float val   = curNode->value; // 4 bytes
        Node* left  = curNode->left;  // 4 bytes
        Node* right = curNode->right; // 4 bytes
        if (depth % 2 == 0)
            sum += f(val);            // 7 arithmetic instructions
        else
            sum += g(val);            // 7 arithmetic instructions
        // ***** count the lines below as 3 arithmetic instructions
        curNode = (pathBits & 1) ? right : left; // *** line "A" ***
        pathBits >> 1;
        depth++;
    }
    output[threadId] = sum;
}
```

假设该程序运行在 Warp 大小为 32 的 GPU 上（且将 line A 的三目运算符视为无分化的单条指令）。该程序是否会因 SIMD 分化导致低利用率？为什么？

---

### Practice Problem 3：概念综合题（ISPC vs Cilk、缓存与 Amdahl 定律）

**A.** 比较 ISPC 的 `foreach` 与 Cilk 的 `cilk_spawn`：二者在**抽象语义**上有何相似之处（对循环迭代声明了什么）？在现代 CPU 上的**底层实现**（执行上下文与 SIMD 向量指令映射）又有何显著区别？

```cpp
// ISPC foreach:                    // Cilk:
foreach (i = 0 ... 100) {           void f(int i, float* x, float* y) {
    x[i] = y[i];                        x[i] = y[i];
}                                   }
                                    for (int i=0; i<100; i++) {
                                        cilk_spawn f(i, x, y);
                                    }
```

**B.** `cilk_spawn foo()` 仅表示被调函数**可以**与调用者异步执行，而不强制规定它**必须**并行执行。请给出 Cilk 语言设计者刻意不规定执行时机的至少一个原因。

**C.** 32 KB 全相联 LRU 缓存（4 字节缓存行）运行 64K `float` 数组的 32 次外层循环求和（同 WA1 Practice Problem 5C）：解释为何每次访问数组 `A` 都是缓存未命中。

**D.** 朋友为 RoboCup 设计的足球机器人必须每 **3 ms** 发送一次电机力矩指令，但当前在 **2 GHz 单核 CPU** 上串行计算需耗时 **20 ms**。分析发现代码有 **20%** 本质串行，其余 80% 可完美并行。手头有两颗芯片：处理器 A 为 **64 核 @ 1 GHz**；处理器 B 为 **8 核 @ 4 GHz**。能否满足 3 ms 的实时性要求？请分别计算两颗处理器的最短耗时并论证。

---

### Practice Problem 4：Roofline 带宽推算与异步发送竞态

**A.** 某处理器的 Roofline 曲线在对数坐标下呈两段折线：在算术强度 $\text{AI} = 0.5\text{ ops/byte}$ 时吞吐量为 $10\text{ GOps/s}$，$\text{AI} = 1.0$ 时为 $20\text{ GOps/s}$，$\text{AI} = 2.0$ 时到达拐点 $40\text{ GOps/s}$，并在 $\text{AI} = 4.0, 8.0$ 保持 $40\text{ GOps/s}$ 水平。求该处理器的可用内存带宽（GB/s），并用 1–2 句话解释。

**B.** 朋友为隐藏通信开销，将同步发送改为异步非阻塞发送，结果出现正确性 Bug。请指出如下代码中的 Bug：

```cpp
float mydata[ARRAY_SIZE];
int dst_thread = 2;
update_data_1(mydata); // updates contents of mydata
async_send(dst_thread, mydata, sizeof(float) * ARRAY_SIZE);
update_data_2(mydata); // updates contents of mydata
async_send(dst_thread, mydata, sizeof(float) * ARRAY_SIZE);
```

---

### Practice Problem 5：缓存行、时间局部性与二维循环重排

单线程 CPU 配有 **128 KB** 全相联 LRU 缓存，缓存行大小 **64 字节（16 个 `float`）**，无硬件预取。

**A.** 对于 `SIZE = 1024 * 1024 * 1024` 的如下循环，对 `input` 的加载操作中有多大比例是缓存未命中？简述理由。

```cpp
const int SIZE = 1024 * 1024 * 1024;
float input[SIZE];
float output[SIZE];
for (int i=0; i<SIZE; i++) {
    output[i] = input[i] * 2.0;
}
```

**B.** 将代码改为如下嵌套循环（`SIZE = 8 * 1024`）。在 `j > 0` 的稳态阶段，对 `input` 和 `output` 的所有读写访问中有多大比例是缓存未命中？简述理由。

```cpp
const int SIZE = 8 * 1024;
float input[SIZE];
float output[SIZE];
for (int j=0; j<10000; j++) {
    for (int i=0; i<SIZE; i++) {
        output[i] = output[i] + input[i] * 2.0;
    }
}
```

**C.** 考虑如下二维数组代码（缓存行仍为 64 字节，但**缓存容量缩小为 32 KB**）：

```cpp
const int SIZE_1 = 1024 * 1024 * 1024;
const int SIZE_2 = 1024 * 8;
float input[SIZE_1][SIZE_2];
float output[SIZE_1-1][SIZE_2];
for (int j=0; j<SIZE_1-1; j++) {
    for (int i=0; i<SIZE_2; i++) {
        output[j][i] = input[j+1][i] + input[j][i];
    }
}
```

请仅通过调整循环结构与数组索引（不改变数学运算总数）重写代码以**最小化缓存未命中次数**，并用 1–2 句话简述核心思路。

---

### Practice Problem 6：期中试卷批改流水线

5 名助教串联组成 5 级流水线批改 5 道期中题：James（Q1：5 分钟）、Arden（Q2：6 分钟）、Raj（Q3：15 分钟）、Keshav（Q4：5 分钟）、Edmund（Q5：5 分钟）。另有 Pranil 和 Drew 两位空闲助教。

**A.** 完成单份试卷全部 5 题批改的延迟是多少分钟？

**B.** 流水线的稳态吞吐量是多少（份/小时）？

**C.** 若让 Pranil 和 Drew 加入流水线（速度与其他助教相同，通过并行批改不同试卷协助同一道题），应将两人分配到哪道题？新的稳态吞吐量是多少（份/小时）？

---

### Practice Problem 7：Roofline 绘制与三循环融合

**A.** 请为如下处理器绘制 Roofline 曲线（横轴 $\text{AI} \in \{0.5, 1.0, 2.0, 4.0, 8.0\}$，纵轴吞吐量 GOps/s）：**1 GHz 双核**，每核每周期执行 1 条 **4 宽 SIMD** 指令，内存带宽 **4 GB/s**。

**B.** 考虑如下三段循环（数组规模达数百 MB，单核 CPU 配 8 MB 缓存）：

```cpp
float A[VERY_LARGE], B[VERY_LARGE], C[VERY_LARGE], D[VERY_LARGE], E[VERY_LARGE];
for (int i=0; i<VERY_LARGE; i++) C[i] = A[i] * B[i];
for (int i=0; i<VERY_LARGE; i++) D[i] = C[i] + B[i];
for (int i=0; i<VERY_LARGE; i++) E[i] = D[i] - A[i];
```

只需写出最终结果 `E`（无需填充 `C` 和 `D`），且不得改变数学运算次数。请修改程序以最大化算术强度；若修改前后均受带宽限制，性能提升了多少倍？

---

### Practice Problem 8：Cardinal 四级指令流水线处理器

Cardinal Processors, Inc. 构建了一款单核单线程 **4 级指令流水线（IF, D, EX, WB）**处理器，每级耗时 1 周期（含 Load/Store，内存无限快）。若指令 B 依赖于指令 A 的结果，则 B 必须在 A 完成 WB 之后的下一周期才能开始 IF（无旁路转发）。

![书面作业 2 Practice Problem 8 官方原图：Cardinal 处理器四级流水线（IF/D/EX/WB）执行 6 条独立指令的时序示意图](/assets/images/written_s25.png)

**A.** 假设程序中所有指令相互独立，处理器的指令吞吐量是多少（条/周期）？

**B.** 假设程序中每条指令都依赖于前一条指令，处理器的指令吞吐量是多少（条/周期）？

**C.** 完成单条指令的延迟是多少周期？

**D.** 若仅将 IF 级改造为每周期取 **2 条指令**，其余各级不变，处理器的最大整体指令吞吐量是多少？

**E.** 考虑如下循环（仅计循环体内的 4 条核心指令：Load、乘 6、加 4、Store）：

```cpp
for (int i=0; i<500000; i++) {
    float x1 = A[i];
    float x2 = 6 * x1;
    float x3 = 4 + x2;
    B[i] = x3;
}
```

该程序的平均指令吞吐量是多少？（提示：考虑跨迭代指令依赖。）

**F.** 请用 C 伪代码修改 E 问程序，使其在该单线程处理器上达到峰值指令吞吐量。

**G.** 若保留 E 问原始循环体，仅加上 OpenMP 并行指令在线程池上并行执行，并为单核增加硬件多线程以达到 100% 执行资源利用率，处理器最少需要支持多少个硬件线程？

```cpp
#pragma omp parallel for
for (int i=0; i<100000; i++) {
    float x1 = A[i];
    float x2 = 2*x1;
    float x3 = 3 + x2;
    B[i] = x3;
}
```

---

### Practice Problem 9：ALU 最多的教授（有时）能赢

考虑计算二次多项式 $ax^2 + bx + c$ 的 ISPC 程序（$N$ 极大且为 1024 倍数）：

```cpp
void polynomial(float a, float b, float c,
                uniform float x[], uniform float output[], int elementsPerTask) {
    uniform int start = taskIndex * elementsPerTask;
    uniform int end = start + elementsPerTask;
    foreach (i = start ... end) {
        output[i] = (a * x[i] * x[i]) + (b * x[i]) + c; // 5 arithmetic ops
    }
}
void run(int N, float a, float b, float c, float* input, float* output) {
    uniform int elementsPerTask = 1024;
    launch[N/elementsPerTask] polynomial(a, b, c, input, output, elementsPerTask);
}
```

Prof. Kayvon 的多核芯片规格：**4 核 @ 1 GHz**，每核每周期 1 条 **32 宽 SIMD** 浮点指令；每核 **2 个硬件执行上下文**；每核 **1 MB 缓存**（128 字节缓存行对齐，每次 SIMD 读写恰好对应 1 条缓存行，命中 0 周期）；内存带宽 **512 GB/s**；内存读延迟 **95 周期**（无预取，写延迟 0 周期）。

**A.** 该处理器的峰值算术吞吐量是多少？

**B.** 运行该 ISPC 程序时应将 Gang 大小设为多少？

**C.** 实测性能不佳：程序实际达到了峰值性能的几分之几？为何无法达到峰值？

**D.** 助教 Mario 指出无需增加核心数即可在原芯片设计上达到峰值性能。请给出具体硬件改动方案及所需量化参数。

次年芯片升级为**每核 64 个硬件执行上下文**，且程序改为计算包含数百次算术运算的 `expensive_poly(coeffs, input[i])`（`elementsPerTask = 1024`）：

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

**E.** 新处理器的峰值算术吞吐量是多少？

**F.** 分别在 $N = 8 \times 1024$ 与 $N = 64 \times 1024$ 下运行（忽略任务启动开销），哪一种情况能接近机器峰值利用率？为什么？

**G.** 若 $N = 9 \times 1024$，存在什么性能问题？请给出一种简单的代码修改方案使其接近峰值利用率。

---

### Practice Problem 10：消息传递实现屏障（Barrier）

在无共享变量的消息传递模型下，仅使用如下同步阻塞原语实现任意线程数通用的 `barrier()`：

```cpp
void blockingSend(int dstThread, int msgId, int value);
void blockingRecv(int srcThread, int* msgId, int* msgValue);
int  getThreadId();
int  getNumThreads();
```

---

### Practice Problem 11 & Practice Problem 12（综合回顾题）

> 注：原版 PDF 中 Practice Problem 11A 与 Practice Problem 3B 相同（Cilk `cilk_spawn` 异步语义设计动机）；Practice Problem 12A/B/C 分别与 Practice Problem 7A、3C、7B 相同（双核 4 宽 SIMD Roofline、32 KB LRU 缓存颠簸、三循环算子融合）。完整推导均在精学版中统一给出并交叉索引。

---

### Practice Problem 13：融合，融合，再融合（`cs149_math` 选型）

考虑调用并行向量数学库 `cs149_math`（`N = 10,000,000`）的程序：

```cpp
const int N = 10000000; // very large
// cs149math_add/sub/mul: #omp parallel for output[i] = A[i] op B[i]
// cs149math_sum(A): parallel reduction sum of A[0..N-1]

float *src1, *src2, *src3, *tmp1, *tmp2, *tmp3, *dst;
cs149math_add(src1, src2, tmp1);        // 1
cs149math_mul(tmp1, src3, tmp2);        // 2
cs149math_mul(tmp2, src1, tmp3);        // 3
float x = cs149math_sum(tmp2) / N;      // 4
if (x > 10.0) {
    cs149math_mul(tmp3, src1, tmp1);    // 5
    cs149math_add(src1, tmp1, tmp2);    // 6
    cs149math_add(src1, tmp2, dst);     // 7
} else {
    cs149math_add(tmp3, src2, tmp1);    // 8
    cs149math_mul(src2, tmp1, tmp2);    // 9
    cs149math_mul(src2, tmp2, dst);     // 10
}
```

现有两台同价位计算机（均配 16 MB 缓存、0 访存延迟）：
1. **Computer A**：4 核 @ 1 GHz，4 宽 SIMD，**192 GB/s** 带宽；
2. **Computer B**：4 核 @ 1 GHz，8 宽 SIMD，**128 GB/s** 带宽。

**允许重写代码并替换库调用**（可多核并行、向量化、循环融合，但不得做代数化简或消除公共子表达式）。请给出优化后程序的伪代码与算术强度（每次读写 `float` 计 4 字节），并说明应选择哪一台机器。

---

### Practice Problem 14：PKPU2.0——面向元宇宙的 GPU

PKPU2.0 规格：**16 个核心（SM）@ 1 GHz**；32 宽隐式 SIMD Warp；每核最多 **256 个 CUDA 线程执行上下文（8 个 Warp）**（线程绑定至上下文后运行至结束）；每核每周期为单个 Warp 取指/执行 **1 条单精度浮点算术指令**（含浮点比较），整型与访存指令视为免费。

**A.** PKPU2.0 的峰值单精度浮点算术吞吐量是多少？

**B.** 在 $1.28 \times 10^8$ 元素数组上启动 CUDA Kernel（每线程块 128 线程，每输出元素 1 个线程）：

```cpp
__global__ void my_cuda_function(float* X, float* Y) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float val = X[idx];           // load instr
    float output;
    float val2 = 2.0 * val;       // 1 arithmetic cycle
    if (val2 > 0.0) {             // 1 arithmetic cycle
        output = f1(val);         // 14 arithmetic cycles
    } else {
        output = f2(val);         // 14 arithmetic cycles
    }
    Y[idx] = output;              // memory store
}
```

输入数组 `X` 的模式为：`[1.0, 2.0, ..., 32.0, -1.0, -2.0, ..., -32.0, 1.0, 2.0, ..., 32.0, -1.0, ...]`。该负载是否遭受指令流分化？（选 YES 或 NO 并解释。）

**C.** 针对 B 问的输入模式，求该程序的算术强度，单位为“PKPU2.0 浮点算术周期数 / 访存字节数”（用分数表示，提示：以单个 Warp 为粒度计算）。

**D.** 若内存读延迟为 **50 周期**（写延迟 0，带宽充足），PKPU2.0 能否隐藏全部读延迟？为什么？

**E.** 若 PKPU2.0 内存带宽为 **128 GB/s**（读延迟仍为 50 周期），该程序是计算受限还是带宽受限？若带宽受限，处理器利用率是多少？

**F.** 现提供 4 项硬件升级方案，哪一项在该输入数据上带来的性能提升最大？相对原版 PKPU2.0 的加速比是多少？
- (a) 将每核最大 CUDA 线程上下文数量翻倍；
- (b) 将内存带宽提升至 **3 倍**；
- (c) 添加可容纳输入/输出数组一半元素的数据缓存（初始数据全在主存）；
- (d) 将 SIMD 宽度（Warp 大小）翻倍至 **64**（仍保持每核每周期执行 1 条 Warp 指令）。
