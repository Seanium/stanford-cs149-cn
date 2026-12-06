本页完整收录并忠实翻译 **Stanford CS149（Parallel Computing）书面作业 1（Written Assignment 1）** 的全部正式计分题（Graded Problems）与全部课后练习题（Practice Problems）。所有代码片段、指令序列、数据表、架构参数及官方原图均严格保留，便于逐题对照原版 PDF 进行推演与自测；如需查看全套推导解答与考场陷阱剖析，可随时切换至右上角 **[交互精学版 →](../guide/written1/)**。

---

## 书面作业 1（Written Assignment 1）：多核微架构、流水线、缓存与 ISPC / SIMD

### Problem 1：硬件基础（计正确性，20 分）

**A.（5 分）** 考虑一个包含 **3 个核心（Core）** 的多核处理器。每个核心的主频为 **1 GHz**（每秒 10 亿次时钟周期）。每个核心均为单线程（即仅维护单个执行上下文的状态），且每个时钟周期可完成 **1 条单精度浮点算术运算**。该处理器的峰值算术吞吐量（以每秒浮点运算次数计）是多少？

**B.（5 分）** 现在设想将 A 问中的每个核心升级为支持 **8 宽 SIMD（8-wide SIMD）指令**。假设每个核心仍然每周期完成 1 条此类 SIMD 指令，此时处理器的峰值算术吞吐量（每秒浮点运算次数）是多少？

**C.（5 分）** 接着设想 B 问中的每个核心进一步升级为**硬件多线程核心（Multi-threaded Core）**，每个核心可同时维护最多 **4 个硬件线程**的执行上下文。此时处理器的峰值算术吞吐量（每秒浮点运算次数）是多少？

**D.（5 分）** 最后设想将 C 问中的每个核心进一步改造为支持**超标量执行（Superscalar Execution）**，使得每个核心每周期可以从**同一个线程**中同时完成 **1 条标量浮点运算**和 **1 条 8 宽 SIMD 指令**（前提是这两条指令相互独立）。此时处理器的峰值算术吞吐量（每秒浮点运算次数）是多少？

---

### Problem 2：识别指令依赖与超标量执行（计正确性，20 分）

**A.（8 分）** 请为以下 9 条指令序列绘制**指令依赖图（Dependency Graph）**，并以指令编号标注每个节点：

```text
1. ADD R2 <- R0, R1
2. MUL R3 <- R0, R1
3. MUL R3 <- R2, R3
4. SUB R4 <- R0, R1
5. MUL R2 <- R2, R3
6. MUL R3 <- R3, R4
7. MUL R2 <- R2, R3
8. MUL R4 <- R4, R1
9. MUL R0 <- R2, R4
```

**B.（8 分）本题与 A 问相互独立。** 现考虑如下指令依赖图（DAG），图中节点分别标注为 `ADD` 与 `MUL`：

```text
  [1: ADD] ──┐          [5: MUL] ──┐
             ├──> [3: MUL] ──┐     ├──> [9: MUL] ──┐
  [2: MUL] ──┘               ├──> [6: MUL] ──┤     ├──> [10: MUL]
                  [4: MUL] ──┤               ├──> [8: MUL] ──┘
                             └──> [7: MUL] ──┘
```

（有向边集合：$1 \to 3, 2 \to 3, 3 \to 6, 4 \to 6, 4 \to 7, 5 \to 9, 6 \to 9, 6 \to 8, 7 \to 8, 8 \to 10, 9 \to 10$。）

假设该指令流运行在一台支持 **3 路超标量（Three-way Superscalar）** 的处理器上，但该处理器存在以下三项约束：
- (a) 在**同一时钟周期**开始执行的指令**必须全部为 `MUL` 指令**；
- (b) `MUL` 指令的完成延迟为 **2 个周期**。换言之，若任意指令 $Y$ 依赖于 `MUL` 指令 $X$，且 $X$ 在周期 $c$ 开始执行，则 $Y$ 最早只能在周期 $c + 2$ 开始执行（与 $X$ 独立的指令仍可在周期 $c + 1$ 运行）；
- (c) `ADD` 指令的完成延迟为 **1 个周期**。

请确定执行完该指令流所需的**最少时钟周期数**，并在下表（Clock 1 至 Clock 10）中标出每条指令在哪个时钟周期开始执行。

| Clock 1 | Clock 2 | Clock 3 | Clock 4 | Clock 5 | Clock 6 | Clock 7 | Clock 8 | Clock 9 | Clock 10 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| | | | | | | | | | |

**C.（4 分）** 如果你的目标仅是运行 B 问中给定 DAG 所表示的指令流，将处理器升级以支持 **5 路超标量执行**是否是一个好主意？为什么？（提示：在回答中使用“ILP”这一术语会很有帮助。）

---

### Problem 3：流水线（计完成度，20 分）

**A.（10 分）** 考虑一个由 **10 名 CS149 助教（CA）** 协作进行的期末试卷批改流水线。每份试卷有 **7 道题**，假设除第 1 题需要 1 名助教花 **3 分钟**批改外，其余每道题均需 1 名助教花 **1 分钟**批改。助教按如下方式组成流水线：
- **2 名助教**共同负责批改第 1 题（并行批改不同试卷）；
- **3 名助教**共同负责批改第 2 题（并行批改不同试卷）；
- 其余 5 道题（第 3–7 题）每道题各由 **1 名助教**负责批改。

当某位第 1 题批改助教完成一份试卷的第 1 题后，将其放入第 2 题 3 名助教的待批改堆中；第 2 题批改完成后放入第 3 题助教的待批改堆，以此类推。假设助教需要批改非常大数量的试卷，该批改流水线的**稳态吞吐量（Steady-State Throughput）**是多少（单位：份/分钟）？

**B.（10 分）** 在与 A 问相同的配置下，从某位第 1 题助教开始批改一份试卷起，完成该份试卷全部 7 道题批改的**延迟（Latency）**是多少分钟？（可假设只要有空闲助教，试卷一到达其待批改堆便立刻被拿起开始批改。）

---

### Problem 4：理解硬件多线程与缓存（计完成度，20 分）

假设某应用程序派生了 **2 个 C++ 线程**，每个线程均执行如下 C++ 函数（线程创建代码未示出）。注意该函数如何依据 `threadId` 划分不同的工作区间：

```cpp
// assume threadId is the id of the current thread
// assume numThreads evenly divides N
void my_function(float* in, float* out, int N, int numThreads, int threadId) {
    int start = threadId * N/numThreads;
    int end = start + N/numThreads;
    for (int i=0; i<1000; i++) {
        for (int j=start; j<end; j++) {
            float tmp = in[j];        // memory load
            for (int k=0; k<ITERS; k++)
                tmp *= tmp;           // 1 float op
            out[j] = tmp;             // memory store
        }
    }
}
```

**A.（10 分）** 假设你在如下机器上运行该应用程序：单核处理器，每周期可执行 1 次浮点运算，核心包含 **2 个硬件执行上下文**。该核心连接至一个拥有**无限带宽**、内存**读延迟 50 周期**、内存**写延迟 0 周期**的访存系统，并配备一个容量为 **16 MB**、缓存行（Cache Line）大小为 **4 字节**的缓存（缓存命中延迟为 0）。当 $N = 10^9$（10 亿）且 `ITERS = 10` 时，该核心的**稳态利用率（Steady-State Utilization）**是多少（百分比）？请给出简明推理。（请牢记应用程序共派生了 2 个线程。）

**B.（10 分）** 现在考虑将 $N$ 从 10 亿缩减为 **100 万（$10^6$）**。假设程序、处理器和存储系统的其余所有参数保持不变，你现在有两个升级选项：将处理器主频提高 **25%**，或者将内存读延迟降低至 **20 周期**。哪一个选项将带来更高的性能？为什么？（提示：回顾缓存容量为 16 MB、缓存行大小为 4 字节。）

---

### Problem 5：SIMD 分化及其规避（计完成度，20 分）

考虑一张宽 **16 像素**、高 **$N$ 像素**的图像。图中白色像素对应数值 `1.0`，深色像素对应数值 `0.0`。图像模式以 **13 行为一个周期**在垂直方向上循环重复（为简化计算，可假设 $N$ 是 13 的倍数）。在前 13 行（行号 $r = 0, 1, \dots, 12$）中，第 $r$ 行的连续 4 个深色像素位于列 $[r, r+3]$，其余 12 个像素为白色（例如：第 0 行为列 0–3 深色；第 1 行为列 1–4 深色；……；第 12 行为列 12–15 深色；第 13 行回到列 0–3 深色）：

```text
列号:  0 1 2 3 | 4 5 6 7 | 8 9 10 11 | 12 13 14 15
row 0: ■ ■ ■ ■ | □ □ □ □ | □ □  □  □ |  □  □  □  □
row 1: □ ■ ■ ■ | ■ □ □ □ | □ □  □  □ |  □  □  □  □
row 2: □ □ ■ ■ | ■ ■ □ □ | □ □  □  □ |  □  □  □  □
row 3: □ □ □ ■ | ■ ■ ■ □ | □ □  □  □ |  □  □  □  □
row 4: □ □ □ □ | ■ ■ ■ ■ | □ □  □  □ |  □  □  □  □
... (对角深色带每次右移 1 列，直至 row 12 占据列 12..15)
row12: □ □ □ □ | □ □ □ □ | □ □  □  □ |  ■  ■  ■  ■
row13: ■ ■ ■ ■ | □ □ □ □ | □ □  □  □ |  □  □  □  □  (开始下一个 13 行周期)
```

你编写了如下 ISPC 程序处理上述图像（假设 `foo()` 和 `bar()` 仅执行算术运算）：

```cpp
const int IMAGE_WIDTH = 16;
void myfunction(uniform float* input, uniform float* output, int imageHeight) {
    for (uniform int row=0; row<imageHeight; row++) {
        for (uniform int col=0; col<IMAGE_WIDTH; col+=programCount) {
            int idx = row*IMAGE_WIDTH + col + programIndex;
            float val = input[idx];   // load four bytes
            float result;
            if (val == 1.0) {
                result = foo(val);    // 1 cycle of arithmetic
            } else {
                result = bar(val);    // 10 cycles of arithmetic
            }
            output[idx] = result;     // store four bytes
        }
    }
}
```

**A.（10 分）** 假设以 ISPC Gang 大小等于 4（`programCount = 4`）运行该代码。目标硬件为单核、1 GHz 处理器，支持 **4 宽 SIMD 指令**，且单核支持 **8 个硬件线程（执行上下文）**。假设所有循环索引计算与访存操作均“免费”（0 周期），执行完整张图像共需多少时钟周期？请以 $N$ 的表达式作答（假设 $N$ 可被 13 整除）并展示推导过程。

**B.（10 分）** 基于 A 问的结果，在整个计算过程中处理器的**总体平均 SIMD 利用率**是多少？可用含 $N$ 的表达式或 $0\%$ 到 $100\%$ 之间的数值作答并展示步骤。（注意：本题结果并非整除整数。）

---

### Practice Problem 1：化身 ISPC 编译器

**A.** 研究下面将数组 `input` 所有元素乘以 2 的 ISPC 函数 `my_ispc_function`：

```cpp
// Recall ISPC's built-in variables:
//   'programCount' is the ISPC gang size
//   'programIndex' is a per-instance identifier between 0 and programCount-1;
void my_ispc_function(uniform int N, uniform float* input, uniform float* output) {
    // do not assume programCount divides N
    uniform int chunkSize = (N+programCount-1) / programCount;
    int start = programIndex * chunkSize;
    int end = start + chunkSize;
    if (end > N)
        end = N;
    for (int i=start; i<end; i++) {
        output[i] = 2 * input[i];
    }
}
```

假设你正在实现一个将 ISPC 程序翻译为使用向量内联函数（Vector Intrinsics）的 C 程序的编译器。可用的向量库接口如下：
- (a) 支持所有浮点与整型向量算术指令（`add`、`sub`、`mul`、`div` 等）；
- (b) 支持所有掩码二元逻辑运算（`and`、`or`、`equal` 等）；
- (c) 与 Assignment 1 相同，所有操作均可接受可选掩码参数（`1` 表示对应通道 ENABLED）；
- (d) 提供两类向量访存方法：打包连续访存（`loadVec`/`storeVec`）和非连续聚集/散射访存（`gatherVec`/`scatterVec`）。

```cpp
// Assume: intVec/floatVec are vectors of ints/floats of size PROGRAM_COUNT
// Assume: maskVec is a vector of bools: {111...111} = all lanes enabled
// ARITHMETIC EXAMPLES *****************************************************
intVec  initVec(int value, maskVec mask);              // set all elements to 'value'
maskVec initMaskVec(bool value, maskVec mask);         // set mask to all ones or zeros
intVec  copyVec(intVec a, maskVec mask);               // result = a;
intVec  addVec(intVec a, intVec b, maskVec mask);      // add vectors (same for: 'mul', 'sub', 'div')
maskVec lessThanVec(intVec a, intVec b, maskVec mask); // result[i] = a[i] < b[i]
maskVec andVec(maskVec a, maskVec b, maskVec mask);    // a && b (same for: 'equal', 'or')
maskVec notVec(maskVec a, maskVec mask);               // !a
int     countOnesVec(maskVec v, maskVec mask);         // returns number of 1's in v

// LOAD/STORE, GATHER/SCATTER EXAMPLES *************************************
// load A[0], A[1], A[2], ..., A[PROGRAM_COUNT-1] into vector
intVec loadVec(int* A, maskVec mask);
// store v into A[0], A[1], A[2], ..., A[PROGRAM_COUNT-1]
void   storeVec(int* A, intVec v, maskVec mask);
// load A[indices[0]], ..., A[indices[PROGRAM_COUNT-1]] into vector
intVec gatherVec(int* A, intVec indices, maskVec mask);
// store elements of v into A[indices[0]], ..., A[indices[PROGRAM_COUNT-1]]
void   scatterVec(int* A, intVec indices, intVec v, maskVec mask);

// YOUR IMPLEMENTATION GOES HERE (WE'VE STARTED IT FOR YOU) *****************
void my_vector_function(uniform int N, uniform float* in, uniform float* out) {
    // assume programIndex = {0, 1, 2, 3, ..., PROGRAM_COUNT-1};
    intVec programIndex;
    intVec programCount = initVec(PROGRAM_COUNT);
    intVec chunkSize    = divVec(addVec(initVec(N),
                                 addVec(programCount, initVec(-1))), programCount);
    intVec start        = mulVec(programIndex, chunkSize);
    intVec end          = addVec(start, chunkSize);
    // ... 请补全剩余向量翻译代码 ...
}
```

请补全 `my_vector_function`，使其工作到向量通道的映射与真正的 ISPC 编译器一致。

**B.** 当前的 `my_ispc_function` 实现存在一个性能缺陷。请解释该缺陷（提示：与访存效率相关），并重写**原始 ISPC 代码**（非内联函数版）以消除该缺陷。（若希望简化，可假设 `programCount` 整除 $N$，若不依赖该假设则更佳。）

---

### Practice Problem 2：多核架构综合复习

**A.** 考虑一颗 **2 核、主频 3 GHz** 的 CPU。每个核心每周期可执行 1 条 **8 宽 SIMD 指令**，并支持 **4 路硬件多线程**。该处理器的峰值算术吞吐量是多少（每秒浮点运算次数，1 条 SIMD 指令计为 8 次浮点运算）？

**B.** 考虑如下 C 程序：

```cpp
float A[1024];
float result = 0.0;
for (int i=0; i<10000; i++)
    for (int j=0; j<1024; j++)
        result += A[j];
```

假设你在芯片设计公司工作，需优化该代码在如下单核计算机上的性能：
- 核心为单线程；
- 配备 **32 KB 缓存**，缓存行大小 **4 字节**，采用最近最少使用（LRU）替换策略；
- 缓存命中延迟为 **1 周期**（数据在下一时钟周期即可使用）；
- 内存系统拥有无限带宽，但内存延迟为 **16 周期**。

老板给出两种方案：(1) 为现有核心添加 **32 路硬件多线程**（并将外层 `i` 循环迭代均匀划分给 32 个线程）；或 (2) 为处理器添加 **4 宽 SIMD 指令支持**，并重写最内层循环以使用 SIMD 指令。为获得最高性能，应选择哪一方案？为什么？所选方案比另一方案快多少倍？（提示：追踪程序执行，判断绝大多数访存是缓存命中还是未命中。）

**C.** 请为以下 9 条指令序列绘制依赖图（以指令编号标注节点），并假设其运行在**受限 2 路超标量核心**上：每周期最多可执行 2 条指令，**但仅当两条指令分别为 1 条 `MUL` 与 1 条 `ADD` 时才可同时执行**（不能同时执行两条 `MUL` 或两条 `ADD`）。请确定最少需要多少个时钟周期，并将节点按执行周期填入 Clock 1–Clock 9 列中。

```text
1. ADD R2 <- R0, R1
2. ADD R3 <- R2, R2
3. ADD R4 <- R0, R2
4. MUL R0 <- R3, R4
5. ADD R1 <- R2, R3
6. ADD R2 <- R0, R1
7. ADD R3 <- R0, R1
8. MUL R2 <- R1, R2
9. MUL R0 <- R2, R3
```

**D.** 考虑一个创建 2 个线程的程序。每个线程先执行 1 次内存加载（Load），随后执行 **10 条依赖该加载结果的算术指令**，该模式反复循环多次。假设程序运行在支持 **2 硬件线程**的单核上（每周期执行 1 条算术指令），访存系统拥有无限带宽但内存延迟为 **90 周期**。该处理器的稳态利用率是多少？

---

### Practice Problem 3：FLOPS 最高的 NBA 巨星（NBA2K 处理器）

勒布朗·詹姆斯（LeBron James）和克里斯·保罗（Chris Paul）成立了高吞吐量处理器公司 “Big FLOPS Processors”，推出代号 **“NBA2K”** 的芯片，其特性如下：
- **16 个核心**，主频 **2 GHz**；
- 每核心 **64 个硬件线程**；
- 核心每周期仅执行来自**单个线程**的指令（交错多线程，Interleaved Multi-threading）；
- 超标量能力：每周期可从同一线程发射执行 **4 条 32 宽 SIMD 指令**；
- 每核心配备 **32 KB 私有缓存**；
- 访存系统具有 **0 访存延迟**与**无限带宽**；
- 采用类似 Intel CPU 的**显式 SIMD（Explicit SIMD）**风格，每个线程直接发射显式 SIMD 向量指令。

**A.** 在理想代码条件下，NBA2K 处理器的峰值算术吞吐量是多少（标量运算次数/秒）？

**B.** NBA2K 处理器最多能**并发（Concurrently）**执行多少个线程？（注：“并发”指线程状态同时驻留在处理器硬件上下文中。）

**C.** 假设 ISPC Gang 大小为 32，程序创建 16 个 ISPC Task（`taskIndex` 为 0 至 15）执行如下函数（各 Task 读取相同 `input` 并写入各自的 `output[taskIndex]`）：

```cpp
const int N = 1024 * 1024 * 1024;
void my_ispc_code(uniform float* input, uniform float* output) {
    float accum = 0.0f;                       // arithmetic operation
    for (int i=programIndex * 4; i<N; i+=programCount) {
        float val = input[i];                 // load operation
        for (int j=0; j<4096; j++) {
            accum += val;                     // arithmetic operation
        }
    }
    output[taskIndex] = reduceAdd(accum);     // arithmetic operation
}
```

在 NBA2K 上运行上述代码，可达到峰值吞吐量的百分之多少？（仅计标注的浮点算术指令，整型运算和比较视为免费；提示：检查代码中的指令依赖。）

**D.** 考虑如下改写版本（计算结果与 C 问相同）：

```cpp
const int N = 1024 * 1024 * 1024;
void my_ispc_code(uniform float* input, uniform float* output) {
    float accum[4] = {0.0, 0.0, 0.0, 0.0};    // arithmetic operation
    int stepSize = 4 * programCount;
    for (int i=programIndex; i<N; i+=stepSize) {
        float val[4];
        val[0] = input[i];                    // load operation
        val[1] = input[i+1];                  // load operation
        val[2] = input[i+2];                  // load operation
        val[3] = input[i+3];                  // load operation
        for (int j=0; j<4096; j++) {
            accum[0] += val[0];               // arithmetic operation
            accum[1] += val[1];               // arithmetic operation
            accum[2] += val[2];               // arithmetic operation
            accum[3] += val[3];               // arithmetic operation
        }
    }
    float result = accum[0] + accum[1] + accum[2] + accum[3]; // arithmetic ops
    output[taskIndex] = result;               // store operation
}
```

在 NBA2K（“FLOPS GPU”）上运行该改写代码，可达到峰值吞吐量的百分之多少？

**E.** 回到 C 问的代码，但将 NBA2K 修改为：每核每周期仅能执行 **1 条 32 宽 SIMD 指令**（而非 4 条）；每核仅支持 **2 个硬件线程**（而非 64 个）；保持无限带宽，但引入 **256 周期访存延迟**。若为处理器的每个硬件执行上下文创建一个 Task，程序能否实现接近机器峰值的算术吞吐量？（选 Yes 或 No，并解释原因。）

---

### Practice Problem 4：多线程 CPU 上的任务队列

考虑单核 CPU，配有 **32 KB L1 缓存**与 **2 个硬件线程上下文（T0, T1）**。核心采用**仅在访存停顿时切换活跃线程**的交错执行方式。系统内存带宽无限，缓存未命中延迟为 **200 周期**，缓存命中延迟为 **1 周期**，缓存行大小 **4 字节**，采用 LRU 替换策略，且无硬件预取。

```text
+-----------------------------------+
| Core 1                            |
|  [T0]   [T1]  -->  [ Exec Unit ]  |
|                         |         |
|                [ 32 KB L1 Cache ] |
+-------------------------|---------+
                          v
                      to memory (200 clk miss latency, ∞ BW)
```

你正用工作线程池实现一个批量任务分发队列，每个工作线程循环执行如下伪代码：

```cpp
mutex  queue_lock;
int    next_task_id;                 // set to zero at time of bulk task launch
int    total_tasks;                  // set to total number of tasks at time of bulk task launch
float* task_args[MAX_NUM_TASKS];     // initialized elsewhere

while (1) {
    int my_task_id;
    LOCK(queue_lock);
    my_task_id = next_task_id++;
    UNLOCK(queue_lock);
    if (my_task_id < total_tasks)
        TASK_A(my_task_id, task_args[my_task_id]);
    else
        break;
}
```

**A.** 考虑 `TASK_A` 的如下实现：

```cpp
function TASK_A(int task_id, float* X) {
    for (int i=0; i<1000; i++) {
        for (int j=0; j<1024*64; j++) {
            load X[j]   // assume this is a cold miss when i=0
            // ... 50 non-memory instructions using X
        }
    }
}
```

内层循环扫描 64K 个元素（**256 KB**）的数组 `X`，每次加载后执行 **50 条算术指令**，重复 1000 遍。每个任务操作完全独立的数组 `X`（无共享数据），缓存为 32 KB。现创建 2 个工作线程 WT0 与 WT1 分别绑定到 T0 与 T1。相比仅使用 1 个工作线程，双线程池是否会显著加速？若会，请估算加速比；若不会，请解释原因。（注意考虑程序全生命周期的稳态行为，而非仅第一轮循环。）

**B.** 在与 A 问相同的配置下，该 CPU 核心需要支持多少个硬件线程才能在该负载上维持 **100% 峰值吞吐量**？

**C.** 若将 `TASK_A` 最内层循环修改为包含 **100,000 条算术指令**，双线程池相比单线程池是否会显著加速？请计算或解释。

**D.** 若将 L1 缓存容量扩大至 **1 MB** 并运行 A 问原始程序（内层 50 条指令），双线程池相比单线程池是否会显著加速？请计算或解释。

**E.** 若 L1 缓存容量修改为 **384 KB**，且不能修改 A 问中的 `TASK_A` 实现，你会选择使用 **1 个线程**还是 **2 个线程**的工作线程池？为什么这会提升性能？吞吐量提升多少倍？

---

### Practice Problem 5：多核架构练习

**A.** 考虑 **4 核、2 GHz** 处理器，每核每周期可执行 1 条 **8 宽 SIMD 向量指令**，支持每核 **4 硬件执行上下文**。该处理器的最大吞吐量（标量浮点运算/秒）是多少？请列出计算过程。

**B.** 若 A 问处理器运行一个完美多核并行、完美利用 SIMD 且**算术强度为 4**（每字节访存对应 4 次标量浮点运算）的程序，系统内存带宽为 **64 GB/s**（按 $1\text{ GB} = 10^9\text{ B}$ 计算），该程序是**计算受限（Compute-bound）**还是**带宽受限（Bandwidth-bound）**？请展示计算。

**C.** 考虑一个容量 **32 KB**、缓存行 **4 字节**、全相联、LRU 替换策略的缓存。请解释为什么如下代码对数组 `A` 的**每一次访问**都会发生缓存未命中：

```cpp
const int SIZE = 1024 * 64;
float A[SIZE];
float sum = 0.0;
for (int reps=0; reps<32; reps++)
    for (int i=0; i<SIZE; i++)
        sum += A[i];
```

---

### Practice Problem 6：依赖图、ILP 与超标量/多线程执行

考虑单线程内运行的如下 10 条标量指令序列：

```text
1.  LD  R0 <- mem[R4]     // load memory address given by R4 into R0
2.  ADD R1 <- R0, R0      // R1 = R0 + R0
3.  ADD R2 <- R0, R0      // R2 = R0 + R0
4.  ADD R3 <- R0, R0      // R3 = R0 + R0
5.  MUL R1 <- R1, R1
6.  MUL R2 <- R2, R2
7.  MUL R3 <- R3, R3
8.  ADD R1 <- R1, R2
9.  ADD R1 <- R1, R3
10. ST  mem[R5] <- R1     // store R1 into memory at address given by R5
```

**A.** 请绘制该指令序列的依赖图。

**B.** 该程序中存在的最大**指令级并行度（ILP）**是多少？（注意：ILP 完全是程序自身属性，与运行的机器无关。）

**C.** 假设该指令流运行在单核单线程、具备受限 2 路超标量的处理器上：每周期最多执行 2 条独立指令，**但必须恰好有 1 条为 `MUL`**（一个 ALU 执行加/加载/存储，另一个 ALU 仅执行乘法）。所有指令（含 LD/ST）均在 1 周期内完成，不得修改程序指令。执行完该序列最少需要多少周期？

**D.** 现将上述指令 1–10 放入循环体（每次迭代 `R4` 和 `R5` 地址不同），并通过 `std::thread` 将循环迭代完美并行化。运行在每周期处理 1 条指令（算术、LD 或 ST）的单核多线程处理器上；从发射 `LD` 起有 **25 周期延迟**（若在周期 $c$ 发射 `LD`，该 `LD` 占用周期 $c$，依赖其结果的指令最早在周期 $c + 25$ 执行）。需要交错多少个硬件线程才能使核心达到 **100% 利用率**？请证明。

---

### Practice Problem 7：图案很美，但 SIMD 效率未必如此

考虑如下处理 $16 \times 16$ 图像（像素为白、灰或黑）的 ISPC 代码：

```cpp
const int IMAGE_SIZE = 16;
void myfunction(uniform float* input, uniform float* output) {
    for (uniform int row=0; row<IMAGE_SIZE; row++) {
        for (uniform int col=0; col<IMAGE_SIZE; col+=programCount) {
            int idx = row*IMAGE_SIZE + col + programIndex;
            float val = input[idx];       // load four bytes
            float result;
            if (!isWhite(val)) {
                if (isGray(val)) {
                    result = foo1(val);   // 10 cycles of arithmetic
                } else {
                    result = foo2(val);   // 10 cycles of arithmetic
                }
            } else {
                result = foo3(val);       // 10 cycles of arithmetic
            }
            output[idx] = result;         // store four bytes
        }
    }
}
```

**A.** 图像 A 为 $16 \times 16$ 像素，**仅主对角线像素（`row == col`）为灰色**，其余所有像素均为白色。假设仅计代码中标注的算术周期（条件判断和访存免费），在 1 GHz 单核、SIMD 宽度（及 ISPC Gang 大小）为 **4** 的 CPU 上运行，总体 SIMD 效率是多少？

**B.** 图像 B 为 $16 \times 16$ 像素，每行像素颜色模式完全相同（垂直条纹向下延伸 16 行），16 列的像素颜色依次为（以 4 列为一个 Gang 分隔）：

```text
列 0..3:   [灰, 黑, 灰, 白]
列 4..7:   [灰, 白, 白, 白]
列 8..11:  [灰, 黑, 灰, 白]
列 12..15: [灰, 白, 白, 白]
```

在相同处理器上对图像 B 运行相同代码，获得的 SIMD 效率是多少？

**C.** 现提供转置函数 `transpose(uniform float* input, uniform float* output)`，将 $16 \times 16$ 矩阵转置（`output[i][j] = input[j][i]`）。请编写 `myNewFunction(float* input, float* output)` 的伪代码，通过调用 `myfunction` 和 `transpose`（可分配临时缓冲区）对图像 B 算出相同结果，且在执行 `myfunction` 时**完全消除执行分化**。

**D.** 假设该处理器连接至带宽为 **8 字节/周期**的内存总线。假设 `transpose` 为带宽受限操作（耗时等于读写数据通过总线的传输时间），`myfunction` 为计算受限操作（耗时等于所执行的算术周期数）。对图像 B 而言，C 问提出的方案比 B 问直接调用一次 `myfunction` 更快还是更慢？快（或慢）多少时钟周期？（每像素 4 字节，图像 $16 \times 16$。）

---

### Practice Problem 8：缓存基础

**A.** 假设处理器配有 **32 KB 数据缓存**，全相联、缓存行大小为 1 个 `float`（4 字节）、LRU 替换策略。运行如下代码：

```cpp
const int SIZE = 64 * 1024;
float mydata[SIZE]; // hint: how much data is this?
float sum = 0.0;
for (int i=0; i<100; i++) {
    for (int j=0; j<SIZE; j++) {
        sum += mydata[j];
    }
}
```

在整个程序执行过程中，对 `mydata` 数组的访问中有多大比例是缓存未命中？

**B.** 若将 `SIZE` 改为 **2048**，A 问的答案是否会改变？为什么？

**C.** 若运行如下流式遍历代码，你更愿意选择配备 **32 KB 数据缓存**的处理器，还是为其增加**硬件多线程**？为什么？

```cpp
float sum = 0.0;
for (int i=0; i<1000000; i++) {
    sum += 2.0 * myarray[i] + 1.0;
}
```

---

### Practice Problem 9：超标量与硬件多线程（标量 + 向量双单元）

考虑如下 12 条指令序列（带 `V` 前缀的指令操作向量寄存器 `Vx`，其余为标量指令）：

```text
1.  LD     R1 <- [R0]
2.  VSPLAT V0 <- R1      // copy R1 into all elements of V0
3.  MUL    R2 <- R1, R1
4.  ADD    R2 <- R2, 16  // R2 + 16
5.  VSPLAT V1 <- R2      // copy R2 into all elements of V1
6.  VMUL   V2 <- V0, V0
7.  VADD   V3 <- V0, V0
8.  VMUL   V3 <- V1, V3
9.  VMUL   V3 <- V2, V3
10. VRED   R1 <- V3      // reduction: sum all elements of V3 into R1
11. MUL    R1 <- R1, R2
12. ST     [R4] <- R1
```

**A.** 请绘制该指令序列的依赖图。

**B.** 假设该序列运行在单核单线程 2 路超标量处理器上，配备 **1 个标量执行单元**和 **1 个向量执行单元**（可乱序执行，但同一周期最多发射 1 条标量指令 + 1 条向量指令）。所有指令延迟均为 1 周期。执行完这 12 条指令最少需要多少周期？

**C.** 现将指令 1–12 置于如下并行循环中：

```cpp
float in[VERY_BIG];   // let VERY_BIG = 100,000,000
float out[VERY_BIG];
#pragma omp parallel for
for (int i=0; i<VERY_BIG; i++) {
    // assume myfunc() is the 10 non-LD/ST instrs in the seq above
    out[i] = myfunc(in[i]);
}
```

仍运行在 B 问的**单核单线程**处理器上，但现在 `LD` 指令延迟为 **20 周期**（周期 $c$ 在标量单元执行 `LD`，等待 19 周期后，依赖指令可在周期 $c + 20$ 开始执行），其余指令延迟仍为 1 周期。求此时**向量执行单元的利用率**（可用分数表示）。

**D.** 现将该核心改为**硬件多线程**，每周期可从同一线程或不同线程选择 1 条标量指令与 1 条向量指令同时执行。在此设计下，能否实现向量执行单元的 **100% 满利用率**？若能，总共需要多少个线程（请解释原因）；若不能，请说明理由。

---

### Practice Problem 10：为任务挑选合适的 CPU

你编写了一段 ISPC 代码，依据黑白掩码图像 `mask_image`（尺寸 $32 \times \text{height}$）调整同尺寸灰度图 `image` 的亮度：若掩码像素为白色（`1.0`），对应像素亮度放大 1000 倍；否则放大 10 倍。代码将任务划分为 128 个 ISPC Task（可完美均衡分配到所有 CPU 核心上）：

```cpp
void brighten_image(uniform int height, uniform float image[], uniform float mask_image[])
{
    uniform int NUM_TASKS = 128;
    uniform int rows_per_task = height / NUM_TASKS;
    launch[NUM_TASKS] brighten_chunk(rows_per_task, image, mask_image);
}

void brighten_chunk(uniform int rows_per_task, uniform float image[], uniform float mask_image[])
{
    // 'programCount' is the ISPC gang size.
    // 'programIndex' is a per-instance identifier between 0 and programCount-1.
    // 'taskIndex' is a per-task identifier between 0 and NUM_TASKS-1
    uniform int start_row = rows_per_task * taskIndex;
    for (uniform int j=start_row; j<start_row+rows_per_task; j++) {
        for (uniform int i=0; i<32; i+=programCount) {
            int idx = j*32 + i + programIndex;
            int iters = (mask_image[idx] == 1.f) ? 1000 : 10;
            float tmp = 0.f;
            for (int k=0; k<iters; k++)
                tmp += image[idx];    // these are the ops we want you to count
            image[idx] = tmp;
        }
    }
}
```

商店里有如下 3 款同价位 CPU 可供选购：
- **(A)** 1 GHz **单核** CPU，每周期可执行 1 条 **32 宽 SIMD** 浮点加法；
- **(B)** 1 GHz **12 核** CPU，每核每周期可执行 1 条 **2 宽 SIMD** 浮点加法；
- **(C)** 4 GHz **单核** CPU，每周期可执行 1 条**标量**浮点加法（无并行）。

![书面作业 1 Practice Problem 10 官方原图：三款候选 CPU 规格及 Mask Image 1（每 4 列一条白色竖纹）与 Mask Image 2（整行随机黑白）示意图](/assets/images/written_s40.png)

**A.** 若使用 **Mask Image 1**（每隔 4 个像素为一列白色像素，即第 0, 4, 8, 12, 16, 20, 24, 28 列为白色，其余为黑色），请按性能从高到低对三款 CPU 排序，并通过比较各处理器执行时间（仅计最内层 `k` 循环的浮点加法，ISPC Gang 大小等于 CPU 的 SIMD 宽度，无访存停顿）说明理由。

**B.** 若使用 **Mask Image 2**（随机全黑行或全白行），请按性能从高到低对三款 CPU 排序并简述理由（无需像 A 问那样做繁琐计算）。

---

### Practice Problem 11：化身并行处理器架构师（Lagunita Processors）

你受雇于 Lagunita Processors, Inc. 负责设计公司首款共享地址空间多核处理器（通过将公司最畅销的单核处理器多份集成到单芯片上）。老板要求该芯片在如下程序上实现**至少 $5\times$ 加速比**（不得修改程序）：
- 每个 Lagunita 核心每周期完成 **1 次浮点运算**；
- 主频 **1 GHz**，每核配有 **1 MB LRU 缓存**；
- 所有处理器（单核及多核）均连接至 **100 GB/s** 内存总线；
- 内存延迟被预取器完美隐藏。

```cpp
float A[N]; // let N = 100 million elements
float total = 0;
// ASSUME TIMER STARTS HERE //////////////////////////////////
for (int i=0; i<N; i++)
    total += A[i];
for (int i=0; i<9; i++) {
    // made up syntax for brevity: 'parallel_for'
    // Assume iterations of this loop are perfectly partitioned
    // using blocked assignment among X pthreads each running on
    // one of the processor's X cores.
    parallel_for(int j=0; j<N; j++) {
        A[j] = A[j] / total;
    }
}
// ASSUME TIMER STOPS HERE //////////////////////////////////
```

**A.** 你该如何回复老板？能否达成 $5\times$ 加速目标？若能，新多核处理器需要包含多少个核心？若不能，请解释原因。

**B.** 你告诉老板，如果允许对代码做少量修改，便能大幅提升并行加速比。你会如何修改代码？（简述即可，**不得**通过将多次除法合并为一次来作弊。）若 A 问回答为“不能”，修改后需要多少个核心即可达到 $5\times$ 加速？若 A 问回答为“能”，你此前提出的机器在新代码上预计可获得多大加速比？

**C.** 次年公司决定推出 **32 核**版本，老板允许你以相同成本在以下三项升级中任选其一：
- 将每核缓存翻倍至 **2 MB**；
- 将内存带宽提高 **50%**；
- 为每核添加 **4 宽 SIMD 单元**（每核每周期可执行 4 次浮点运算）。

针对你在 B 问中修改后的代码，你会向老板推荐哪一项？为什么？

---

### Practice Problem 12：SPMD 树搜索（Tree Search）

考虑一维线段集合及其层次化二叉树结构：叶节点对应线段，内部节点表示包含其所有子线段的最小空间区间（兄弟叶节点可相互重叠）。利用该树可查询“包含指定点 $p$ 的最长线段”（例如 $p = 0.15$ 的答案为叶节点 `N5`，区间 $[0.10, 0.25]$；$p = 0.75$ 的答案为叶节点 `N11`，区间 $[0.50, 0.80]$）。

```text
                           N0 [0.0 / 1.0]
                         /                \
               N1 [0.0 / 0.40]           N8 [0.50 / 1.0]
              /              \           /             \
       N2 [0.0 / 0.30]   N7 [0.35/0.40] N9 [0.50 / 0.90] N14 [0.95/1.0]
        /          \                     /            \
  N3 [0.0/0.10]  N4 [0.10/0.30]    N10 [0.50/0.80]  N13 [0.70/0.90]
                  /         \        /          \
           N5[0.10/0.25] N6[0.2/0.3] N11[0.5/0.8] N12[0.6/0.8]
```

下面给出两版功能等价的 ISPC 实现 `find_segment_1` 与 `find_segment_2`：

```cpp
struct Node {
    float min, max;        // if leaf: start/end of segment, else: bounds on all child segments.
    bool leaf;             // true if nodes is a leaf node
    int segment_id;        // segment id if this is a leaf
    Node* left, *right;    // child tree nodes
};

// 版本 1：find_segment_1（内层 while 持续下探直到叶节点）
export void find_segment_1(uniform float* points, uniform int* results, uniform Node* root_node) {
    Stack<Node*> stack;
    Node* node;
    float max_extent = 0.0;
    float p = points[programIndex];
    results[programIndex] = NO_SEGMENT;
    stack.push(root_node);
    while(!stack.size() == 0) {
        node = stack.pop();
        while (!node->leaf) {
            // [I-test]: test to see if point is contained within this interior node
            if (p >= node->min && p <= node->max) {
                // [I-hit]: p is within interior node... continue to child nodes
                push(node->right);
                node = node->left;
            } else {
                // [I-miss]: point not contained within node, pop the stack
                if (stack.size() == 0)
                    return;
                else
                    node = stack.pop();
            }
        }
        // [S-test]: test if point is within segment, and segment is largest seen so far
        if (p >= node->min && p <= node->max && (node->max - node->min) > max_extent) {
            // [S-hit]: mark this segment as "best-so-far"
            results[programIndex] = node->segment_id;
            max_extent = node->max - node->min;
        }
    }
}

// 版本 2：find_segment_2（单层 while，每次迭代按 if/else 仅处理一个节点）
export void find_segment_2(uniform float* points, uniform int* results, uniform Node* root_node) {
    Stack<Node*> stack;
    Node* node;
    float max_extent = 0.0;
    float p = points[programIndex];
    results[programIndex] = NO_SEGMENT;
    stack.push(root_node);
    while(!stack.size() == 0) {
        node = stack.pop();
        if (!node->leaf) {
            // [I-test]: test to see if point is contained within interior node
            if (p >= node->min && p <= node->max) {
                // [I-hit]: p is within interior node... continue to child nodes
                push(node->right);
                push(node->left);
            }
        } else {
            // [S-test]: test if point is within segment, and segment is largest seen so far
            if (p >= node->min && p <= node->max && (node->max - node->min) > max_extent) {
                // [S-hit]: mark this segment as "best-so-far"
                results[programIndex] = node->segment_id;
                max_extent = node->max - node->min;
            }
        }
    }
}
```

对于单个实例输入 $p = 0.1$，`find_segment_1` 执行的基本块序列为：`(I-test,N0), (I-hit,N0), (I-test,N1), (I-hit,N1), (I-test,N2), (I-hit,N2), (S-test,N3), (S-hit,N3), (I-test,N4), (I-hit,N4), (S-test,N5), (S-hit,N5), (S-test,N6), (S-test,N7), (I-test,N8), (I-miss,N8)`。

**A.** 考虑 4 实例 Gang 对 `points = {0.15, 0.35, 0.75, 0.95}` 执行 `find_segment_1` 与 `find_segment_2`。请从 SIMD 执行角度对比两种遍历方式的差异，特别指出 `find_segment_1` 在什么条件下会遭遇严重分化（提示：思考大型、高度不平衡树的情形）。

**B.** 若代码稍作改动：每当找到一个“当前最优”线段（即进入 `[S-hit]`）时，就调用一个**极其昂贵的函数**。此时应优先选择哪一种实现？为什么？
