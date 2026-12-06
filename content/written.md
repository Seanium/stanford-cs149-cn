本页完整收录并忠实翻译 **Stanford CS149（Parallel Computing）书面作业 1–4（Written Assignments 1–4）** 的全部正式计分题（Graded Problems）与全部课后练习题（Practice Problems）。所有代码片段、指令序列、数据表、架构参数及官方原图均严格保留，便于逐题对照原版 PDF 进行推演与自测。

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

---

## 书面作业 3（Written Assignment 3）：专用硬件局部性、Line Buffer、AI 加速器与 Meta-Pipelining

### Problem 1：在专用硬件上优化局部性（计正确性，30 分）

考虑如下两趟（Two-Pass）图像模糊 C 代码：先对输入图像做 1D 水平模糊写入 `tmp_buf`，再对 `tmp_buf` 做 1D 垂直模糊写入 `output`：

```cpp
int WIDTH = 1024;
int HEIGHT = 1024;
float input[(WIDTH+2) * (HEIGHT+2)];
float tmp_buf[WIDTH * (HEIGHT+2)];
float output[WIDTH * HEIGHT];
float weights[] = {1.0/3, 1.0/3, 1.0/3};

// blur image horizontally
for (int j=0; j<(HEIGHT+2); j++)
    for (int i=0; i<WIDTH; i++) {
        float tmp = 0.f;
        for (int ii=0; ii<3; ii++)
            tmp += input[j*(WIDTH+2) + i+ii] * weights[ii];
        tmp_buf[j*WIDTH + i] = tmp;
    }

// blur tmp_buf vertically
for (int j=0; j<HEIGHT; j++)
    for (int i=0; i<WIDTH; i++) {
        float tmp = 0.f;
        for (int jj=0; jj<3; jj++)
            tmp += tmp_buf[(j+jj)*WIDTH + i] * weights[jj];
        output[j*WIDTH + i] = tmp;
    }
```

**A.** 求该图像模糊代码的算术强度（浮点算术运算次数 / 片外内存传输字节数，含读与写，每个 `float` 写操作计 4 字节）。假设系统配有可容纳输入图像**若干行**（但不足以容纳整幅图像）的缓存，缓存命中不计入片外流量，且 `weights` 与 `tmp` 位于寄存器中。

**B.（5 分）** 给定一台内存带宽为 **1 TB/s**、峰值算术吞吐量为 **1 TFLOPS** 的处理器（按 $1\text{ TB} = 10^{12}\text{ B}$ 计），它在该模糊代码上可达到的峰值性能是多少 TFLOPS？

现在考虑为图像模糊设计专用硬件实现：使用两个线程，通过片上专用存储模块 **行缓冲区（`LINEBUFF`）** 通信：

```cpp
// line buffer with storage for numRows rows and numColumns columns
LINEBUFF<T> name[numRows][numColumns];

line_buffer.reset();              // reset (cur_column, cur_row) to (0, 0)
line_buffer.enq(T data);          // stalls if full; writes at (cur_column, cur_row) and advances cursor
T line_buffer.access(int col, int row); // returns element at (col, row)
line_buffer.deqline();            // stalls if NOT full; discards row 0, shifts rows, cur_row--
line_buffer.waitforrows(int rows);// stalls until cur_row >= rows (at least 'rows' complete rows)
```

**C.（15 分）** 使用 `LINEBUFF` 重写水平模糊（Thread 1）与垂直模糊（Thread 2）并发执行的伪代码，并明确给出 `LINEBUFF<float> line_buf[...][...]` 的尺寸参数。需选择**最小行数**，使其在最大化算术强度的同时，稳态下允许两个线程**始终并行向前推进**（假设两线程像素生成速率相同）。

**D.（5 分）** 假设 `LINEBUFF` 位于片上（不产生片外访存读写），你的专用硬件实现的算术强度是多少（ops/byte）？

**E.（5 分）** 在内存带宽 **1 TB/s**、峰值 **1 TFLOPS** 的双核处理器上，该专用硬件方案可达到的峰值性能是多少 TFLOPS？

---

### Problem 2：两个盒式模糊胜过一个（计正确性，35 分）

考虑连续执行两次 $F \times F$（`FILTER_SIZE` $\times$ `FILTER_SIZE`）二维卷积的程序：

```cpp
float input[HEIGHT][WIDTH];
float temp[HEIGHT][WIDTH];
float output[HEIGHT][WIDTH];
float weight; // assume initialized to (1/FILTER_SIZE)^2

void convolve(float output[HEIGHT][WIDTH], float input[HEIGHT][WIDTH], float weight) {
    for (int j=0; j<HEIGHT; j++) {
        for (int i=0; i<WIDTH; i++) {
            float accum = 0.f;
            for (int jj=0; jj<FILTER_SIZE; jj++) {
                for (int ii=0; ii<FILTER_SIZE; ii++) {
                    // count as one math op (one multiply add)
                    accum += weight * input[j-FILTER_SIZE/2+jj][i-FILTER_SIZE/2+ii];
                }
            }
            output[j][i] = accum;
        }
    }
}

// run two convolutions back to back
convolve(temp, input, weight);
convolve(output, temp, weight);
```

**A.（5 分）** 假设处理器缓存可轻松容纳 `FILTER_SIZE * WIDTH` 个图像元素，从而每次 `convolve` 对输入数组的每个元素仅从主存加载一次。求该程序的算术强度，单位为**“数学运算次数 / 内存传输元素个数”**。

为利用生产者-消费者局部性将算术强度翻倍，现改写为按 `CHUNK_SIZE` $\times$ `CHUNK_SIZE` 的 2D 输出分块一次性融合执行两趟卷积：

```cpp
for (int j=0; j<HEIGHT; j+=CHUNK_SIZE) {
    for (int i=0; i<WIDTH; i+=CHUNK_SIZE) {
        float temp[..][..]; // size computed in Part B
        // compute required elements of temp here (via convolution on region of input)
        // temp[0][0] .. temp[FILTER_SIZE-1][FILTER_SIZE-1] needed for top-left output pixel
        for (int chunkj=0; chunkj<CHUNK_SIZE; chunkj++) {
            for (int chunki=0; chunki<CHUNK_SIZE; chunki++) {
                int iidx = i + chunki;
                int jidx = j + chunkj;
                float accum = 0.f;
                for (int jj=0; jj<FILTER_SIZE; jj++) {
                    for (int ii=0; ii<FILTER_SIZE; ii++) {
                        accum += weight * temp[chunkj+jj][chunki+ii];
                    }
                }
                output[jidx][iidx] = accum;
            }
        }
    }
}
```

**B.（8 分）** 给出局部数组 `temp` 所需分配的**元素总数表达式**（用 `CHUNK_SIZE` 与 `FILTER_SIZE` 表示）。

**C.（7 分）** 假设 `CHUNK_SIZE = 8`、`FILTER_SIZE = 5`，给出上述分块融合代码在每个输出像素上执行的**总数学运算次数表达式**（不必化简为小数，也可同时算出数值）。

**D.（10 分）** 如果 A 问中的原始程序在该 `FILTER_SIZE` 下已经是**计算受限（Compute-bound）**的，上述 2D 分块融合变换会提升还是降低性能？为什么？

**E.（5 分）** 在能耗受限（Energy-constrained）的计算场景中，即使上述分块变换未必显著提升执行速度，为何仍然是有价值的优化？

---

### Problem 3：为 Softmax 设计专用硬件（计完成度，30 分）

下面分析 Softmax 中的指数运算（`EXP`）与行求和（`RowSum`）在 AI 加速器上的性能表现：

![书面作业 3 Problem 3 官方原图：AI 加速器上 $N \times N$ 矩阵的 Softmax 指数与行求和（$\text{Exp}(S) \to S' \to \text{RowSum}(S')$）数据流图与初始加速器代码](/assets/images/written_s09.png)

```cpp
auto A = IO_REGION("A", (N, N), float);
auto B = O_REGION("B", (N), float);
auto a_tile_shape = std::vector<float>({1, N}); // one row of the matrix

for (i = 0; i < N; i++) {
    auto a_tile   = LOAD_TILE(A, i, a_tile_shape); // dense load of a_tile from A
    auto out      = EXP(a_tile);                   // EXP calculates exp(i,j) for the tile
    auto out_tile = BUFFER(out);
    STORE_TILE(A, i, out_tile);                    // dense store of out_tile to A
}

auto out_sum(N); // length N vector
for (i = 0; i < N; i++) {
    auto a_tile     = LOAD_TILE(A, i, a_tile_shape); // dense load of a_tile from A
    auto out_sum[i] = row_sum(a_tile);               // calculate rowsum for the tile
}
auto out_tile = BUFFER(out_sum); // just a wrapper, no cost
STORE_TILE(B, out_tile);         // dense store of out_tile to B
```

**A.（6 分）** 求第一个 `EXP` 循环的浮点算术强度（FLOPs/byte），假设 `EXP` 对 Tile 中每个元素计为 **10 FLOPs**。

**B.（6 分）** 给定芯片内存带宽 **10 MB/s**、峰值算力 **10 MFLOPS**，$N = 1000$（忽略最后写回 `B` 的开销，`EXP` 计 10 FLOPs/元素，`row_sum` 计 1 FLOP/元素），整段代码的执行时间是多少秒？请展示计算过程。

**C.（6 分）** 不使用 Meta-Pipelining 原语（仅用普通 `for` 循环），请给出改进后的代码以提升性能（提示：算术强度）。

**D.（6 分）** 在与 B 问相同的芯片与参数下，计算 C 问改进代码的执行时间（秒）。

**E.（6 分）** 进一步使用 **Meta-Pipelining（`METAPIPE`）** 优化代码并写出改进后的伪代码。

**F.（6 分）** 在与 B 问相同的芯片与参数下，计算 E 问采用 Meta-Pipelining 后的执行时间（秒）。

---

### Problem 4：一段有趣的 CUDA 程序（计正确性，30 分）

> 注：书面作业 3 Problem 4（`sortOfExp` CUDA Kernel，含 A/B/C 三问）与书面作业 2 Problem 6 完全一致，题目与完整分步推导详见本页上方 WA2 Problem 6 及精学版对应折叠模块。

---

### Problem 5：数据并行网格求解器与可重构数据流架构（计完成度，18 分）

考虑 Lecture 4 中的二维棋盘格（红黑交替，各占 $1/2$ 网格点）网格求解器的红点更新代码（忽略边界条件）：

```cpp
const int N;
float* A = allocate(N, N);
void simple_solve_red(float* A, int iter_max) {
    for (i=0; i < iter_max; i++) {
        for_all (red cells (i,j)) {
            A[i,j] = 0.2f * (A[i-1,j] + A[i,j-1] + A[i,j] + A[i+1,j] + A[i,j+1]);
        }
    }
}
```

**A.（6 分）** 求该网格求解器代码的算术强度（FLOPs/byte，假设 `i, j` 位于寄存器，仅计对数组 `A` 的内存读写）。

**B.（6 分）** 将其改写运行在类似 SambaNova SN40L 的可重构数据流架构（RDA）上，采用顺序 `LOOP`（每次处理 $NN \times N = 100 \times 1000$ 的 Tile）：

```cpp
auto A = IO_REGION("A", (N, N), float);
auto NN = 100;
auto a_tile_shape = std::vector<int64_t>({NN, N});
for (i = 0; i < iter_max; i++) {
    LOOP(N / NN, [&]() { // sequential loop
        auto a_tile   = LOAD_TILE(A, a_tile_shape);
        auto out      = STENCIL(a_tile);
        auto out_tile = BUFFER(out);
        STORE_TILE(A, out_tile);
    });
}
```

芯片带宽 **4 MB/s**、峰值算力 **1 MFLOPS**，$N = 1000$。执行一次外层 `i` 循环（含 10 次 `LOOP` 迭代）需要多少秒？

**C.（6 分）** 将上述 `LOOP` 替换为流水线执行的 `METAPIPE(N / NN, ...)`，在相同芯片与参数下，执行一次外层 `i` 循环需要多少秒？简述推导过程。

---

### Practice Problem 1：数据并行思维练习——最大分段长度（`largest_segment_size`）

现提供 CUDA 风格的批量启动语法 `my_function<<<N>>>(...)`（每个实例内置编号 `id`）及加法前缀和 `exclusive_scan(N, in, out)`（例：`in = {1,2,3,4,5,6}` $\implies$ `out = {0,1,3,6,10,15}`）。请实现 `largest_segment_size(int N, int* flags)`，返回由首元素恒为 1 的分段起始标记数组 `flags` 所划分出的**最长分段长度**（例如 `flags = {1,0,0,0,1,0,1,0,1,1}` 的 5 个分段长度为 `{4,2,2,1,1}`，返回 `4`）。

```cpp
// 批量启动示例：
void foo(int* x) { printf("Instance %d : %d\n", id, x[id]); }
int A[] = {10, 20, 30};
foo<<<3>>>(A); // 输出 Instance 0 : 10 / Instance 1 : 20 / Instance 2 : 30
```

**A.** 利用批量启动函数与 `exclusive_scan` 实现 `segment_sizes`，算出段数 `num_segs` 及每段长度数组 `seg_sizes`（注意处理最后一段的边界情况；`seg_sizes` 已预分配长度 `N`）：

```cpp
// Example: N = 8, flags = {1, 0, 1, 0, 0, 0, 1, 0} --> num_segs = 3, sizes = {2, 4, 2}
void segment_sizes(int N, int* flags, int* num_segs, int* seg_sizes) {
    // TODO
}
```

**B.** 假设段数 `num_segs` 为 2 的幂，基于 `segment_sizes()` 实现 `largest_segment_size()`，要求最大化并行度并最小化总工作量，实现 $O(\lg(\text{num\_segs}))$ 的跨度（Span）：

```cpp
int largest_segment_size(int N, int* flags) {
    int num_segs;
    int seg_sizes[N];
    segment_sizes(N, flags, &num_segs, seg_sizes);
    // TODO
}
```

---

### Practice Problem 2：异步乱序消息乒乓（Async Message Ping Pong）

使用如下异步非阻塞消息 API（以及返回全局唯一随机整数的 `randomInt()`）：

```cpp
HANDLE asyncSend(int* ptr);
bool   testSendDone(HANDLE h);
HANDLE asyncRecv(int* ptr);
bool   testRecvDone(HANDLE h);
int    randomInt();
```

编写 `threadA()` 与 `threadB()`：Thread A 生成 `COUNT` 个随机整数异步发送给 Thread B；Thread B 全部接收后将其全部异步发回 Thread A；Thread A 确认收回全部相同数值后打印 `"DONE"`。要求在高延迟网络下实现**最大传输并行度**，且正确处理**网络乱序送达**（允许自旋轮询）：

```cpp
void threadA() {
    int outValues[COUNT];
    HANDLE sentHandles[COUNT];
    // initiate the initial sends
    for (int i=0; i<COUNT; i++) {
        outValues[i] = randomInt();
        sentHandles[i] = asyncSend(&outValues[i]);
    }
    // TODO
}

void threadB() {
    // TODO
}
```

---

### Practice Problem 3 & Practice Problem 4（综合回顾题）

> 注：原版 PDF 中 WA3 Practice Problem 3（PKPU2.0 GPU）与 WA2 Practice Problem 14 完全一致；WA3 Practice Problem 4（`cs149_math` 算子融合选型）与 WA2 Practice Problem 13 完全一致。

---

### Practice Problem 5：狗仔队异构多核相机（Paparazzi Camera）

设计一款异构多核实时“明星检测”相机芯片：每帧视频执行 1 次 `detect_face` 和 100 次 `match_face`（必须遍历全部 100 张数据库人脸），要求在调用 `process_video_frame` 后的 **500 ms 内**完成拍照决策。两类可选核心的资源开销与耗时如下表（系统带宽充足）：

```cpp
void process_video_frame(Image input_frame) {
    Image face_image = detect_face(input_frame);
    for (int i=0; i<100; i++)
        if (match_face(face_image, database_face[i]))
            take_high_res_photo();
}
```

| 核心类型 | 资源开销 | `detect_face` 耗时（ms） | `match_face` 耗时（ms） |
| :--- | :---: | :---: | :---: |
| **C1（固定功能硬件单元）** | 1 | 100 | N/A |
| **C2（通用可编程核心）** | 1 | 400 | 20 |

**A.** 假设每 500 ms 到达一帧视频。如果**仅使用 C2 核心**，最少需要多少个 C2 核心才能满足 500 ms 的实时要求？

**B.** 团队用大量 C2 核心实现了 $5.9\times$ 加速，并按 Amdahl 定律认为上限是 $2400/400 = 6\times$；老板却要求 **$10\times$ 加速**。你该如何向团队说明该目标在考虑表中全部选项时是合理的？（提示：团队的 Amdahl 定律假设错在哪里？）

**C.** 若同时允许使用 C1 和 C2 核心，为最小化总资源消耗并满足 A 问的 500 ms 要求，应各选多少个 C1 和 C2 核心？相比 A 问节省了多少资源？

**D.** 客户愿将延迟约束放宽至 **1500 ms** 以换取更高能效。已知主要功耗来自从内存加载数据库人脸，芯片缓存最多可同时容纳 **4 张**数据库人脸（沿用 C 问或 A 问的硬件）。请说明如何修改伪代码使相机的能效近似**翻倍**同时仍满足 1500 ms 延迟要求。

---

## 书面作业 4（Written Assignment 4）：缓存一致性（MSI）、LL/SC、内存模型与细粒度并发数据结构

### Problem 1：MSI 缓存一致性协议热身（计正确性，25 分）

考虑双核处理器（P0、P1），每个核心配备遵循 **MSI 协议**的私有缓存，容量足以同时容纳缓存行 X 与 Y（假设变量 X 与 Y 各占一整个缓存行，MSI 状态机参考下方 Problem 2B 官方原图）。请填写下表中每次操作后 P0 与 P1 缓存中 X 与 Y 的状态及命中/未命中标记（前 3 行为官方示例，其余 6 行待填）：

| 操作 | P0 X 状态 | P1 X 状态 | P0 Y 状态 | P1 Y 状态 |
| :--- | :---: | :---: | :---: | :---: |
| `P0 LOAD X` | `S [MISS]` | `I` | `I` | `I` |
| `P0 LOAD Y` | `S` | `I` | `S [MISS]` | `I` |
| `P1 LOAD Y` | `S` | `I` | `S` | `S [MISS]` |
| `P1 LOAD Y` | | | | |
| `P1 STORE Y` | | | | |
| `P0 STORE Y` | | | | |
| `P0 LOAD X` | | | | |
| `P1 STORE X` | | | | |
| `P0 LOAD X` | | | | |

---

### Problem 2：LL-SC（Load Linked / Store Conditional）与缓存一致性（计正确性，25 分）

LL-SC（加载链接 / 条件存储）由两条独立原语构成：当处理器用 `load_linked(addr)` 读取某地址后，后续对该地址的 `store_conditional(addr, new_val)` 仅在“自上次 LL 以来**没有任何处理器向该地址写入过**”时才会成功写入并返回 `true`，否则返回 `false`。下面给出基于 LL-SC 实现的读写锁（Read-Write Lock）：

```cpp
struct read_write_lock {
    int is_write_locked;
    int num_readers;
};

void write_lock(read_write_lock *l) {
    while (true) {
        if (load_linked(&l->is_write_locked) == 0 && store_conditional(&l->is_write_locked, 1))
            break;
    }
    while (l->num_readers > 0); // wait until all the readers are clear
}

void write_unlock(read_write_lock *l) {
    l->is_write_locked = 0;
}

void read_lock(read_write_lock *l) {
    while (true) {
        if (load_linked(&l->is_write_locked) == 0 && store_conditional(&l->is_write_locked, 1))
            break;
    }
    while (true) {
        int val = load_linked(&l->num_readers);
        if (store_conditional(&l->num_readers, val+1))
            break;
    }
    l->is_write_locked = 0;
}

void read_unlock(read_write_lock *l) {
    while (true) {
        int val = load_linked(&l->num_readers);
        if (store_conditional(&l->num_readers, val-1))
            break;
    }
}
```

**A.（5 分）** 上述读写锁与基于失效（Invalidation-based）的缓存一致性协议（如 MSI）在“保证读者与写者不同时访问同一数据”的策略上有何本质区别？请给出两条理由说明为何采用读写锁风格来实现硬件缓存一致性会非常困难。

**B.（20 分）** 下图（官方原图）展示了 3 个处理器（P0、P1、P2）并发执行 `read_unlock` 时对锁变量 `num_readers` 的访存序列。每步中每个处理器执行 LL、SC 或空操作；总线事务栏记录所有处理器发出的“兼容”总线事务，若总线事务冲突则编号最小的处理器胜出并占用总线。请补全表中的总线事务（Bus transactions）、缓存状态（Cache States）与数据来源（Data comes from）。

![书面作业 4 Problem 2B 官方原图：三处理器并发执行 read_unlock（LL/SC）的 MSI 总线事务追踪表与 MSI 协议状态机图](/assets/images/written_s04.png)

---

### Problem 3：一致性、内存模型与锁（计完成度，25 分）

**A.（10 分）** 考虑基于 `CAS` 实现的基本自旋锁：

```cpp
void lock(int* lock) { while (CAS(lock, 0, 1) == 1) {} }
void unlock(int* lock) { *lock = 0; }
```

在多核 MSI 系统中，当多个不同核心上的线程同时争抢该锁时，请解释**为什么当前实际持有锁的线程所在的核心，其私有缓存中未必将该锁变量所在缓存行保持在 `M` 状态**？（提示：从缓存一致性视角看，`CAS()` 始终是一次写操作。）

**B.（15 分）** 考虑如下用 CAS 锁保护共享计数器自增的代码：

```cpp
int x; // shared counter variable, initialized to 0
int l; // lock variable
// per-thread code
lock(&l);
x = x + 1;
unlock(&l);
```

假设该代码运行在同时放松了 **写后写（Write-After-Write）** 与 **写后读（Read-After-Write）** 内存序的弱一致性系统上。若线程 1 先获取锁并执行临界区，请解释为何线程 2 随后获取锁并进入临界区时仍可能读到 `x == 0`？（假设每次 `CAS` 在一致性协议中视作写操作。）

---

### Problem 4：双线程 + 双向链表 = 麻烦（计完成度，25 分）

考虑一个**有序双向链表**（示例状态：`0 <-> 10 <-> 25 <-> 30 <-> 75`），仅支持两个操作（**无删除操作**），且始终只有两个线程同时操作：线程 1 调用从表头正向遍历的 `insert_head`，线程 2 调用从表尾反向遍历的 `insert_tail`：

```cpp
struct Node {
    int value;
    Node *next, *prev;
};

void insert_head(Node* head, int value) {
    Node* n = new Node;
    n->value = value;
    Node* cur = head;
    // ignore insert at front of list case
    while ( /* position in list not found */ ) {
        if (n->value > cur->value && n->value <= cur->next->value) {
            n->next = cur->next;
            n->prev = cur;
            cur->next->prev = n; // link next back to n
            cur->next = n;       // link cur forward to n
            return;
        } else {
            cur = cur->next;     // step forward
        }
    }
}
```

**A.（6 分）** 在无锁版本中，线程 1 调用 `insert_head(8)`、线程 2 并发调用 `insert_tail(27)`。该代码对所有指令交错是否都能产生正确结果？若否，画出一种错误结构并说明导致它的交错。

**B.（6 分）** 若线程 1 调用 `insert_head(27)`、线程 2 并发调用 `insert_tail(26)`，无锁版本对所有交错是否都能产生正确结果？若否，给出一种错误结构及交错序列。

**C.（6 分）** 现改用 1-2-1 交替持锁（Hand-over-Hand Locking）：向下一节点移动前先获取下一节点的锁（同时持两把锁），再释放上一节点的锁；插入时必须同时持有新节点前后两个节点的锁。在线程 1 调用 `insert_head(27)` 与线程 2 调用 `insert_tail(26)` 时会出现什么问题？描述导致该问题的双线程持锁状态。

**D.（6 分）** 若提供非阻塞的 `trylock(Lock* l)`（空闲则加锁并返回 `true`，否则立即返回 `false`），请给出使用 `trylock` 解决 C 问问题的 `insert_head` 实现说明或伪代码，要求：
- 插入新节点 `n` 时必须同时持有前后两节点的锁；
- 失败时**不得**从表头重新遍历链表；
- 暂无需担心活锁（Livelock）。（提示：仅有插入操作不会删除节点，但未持锁期间后方可能被插入新节点。）

---

### Practice Problem 1：MSI 缓存一致性协议（补充状态追踪表）

与 Problem 1 相同双核 MSI 环境（每核可容下 X、Y 两条缓存行），请补全后 5 行状态：

| 操作 | P0 X 状态 | P1 X 状态 | P0 Y 状态 | P1 Y 状态 |
| :--- | :---: | :---: | :---: | :---: |
| `P0 LOAD X` | `S [MISS]` | `I` | `I` | `I` |
| `P0 LOAD X` | `S [HIT]` | `I` | `I` | `I` |
| `P1 STORE Y` | `S` | `I` | `I` | `M [MISS]` |
| `P1 STORE X` | `I` | `M [MISS]` | `I` | `M` |
| `P1 LOAD Y` | | | | |
| `P1 STORE Y` | | | | |
| `P1 LOAD Y` | | | | |
| `P0 STORE X` | | | | |
| `P0 STORE Y` | | | | |

---

### Practice Problem 2：愤怒的学生（Angry Students）

游戏中用结构体数组 `Student students[N]` 存储 $N$ 名学生状态。线程 0 执行 `update_positions()`，线程 1 执行 `update_angriness()`：

```cpp
struct Student {
    float position;   // assume position is 1D for simplicity
    float angriness;
};
Student students[N];

void update_positions() {
    for (int i=0; i<N; i++)
        students[i].position = compute_new_position(i);
}
void update_angriness() {
    for (int i=0; i<N; i++)
        students[i].angriness = compute_new_angriness(i);
}

std::thread t0(update_positions), t1(update_angriness);
t0.join(); t1.join();
```

**A.** 两线程间无任何显式同步且带宽充足，但在 64 字节缓存行、写失效一致性双核 CPU 上远未达到 $2\times$ 加速。原因是什么？

**B.** 请用伪代码修改数据结构或并行方式消除该问题（不改变每线程计算内容，且不显著增加内存开销）。

---

### Practice Problem 3：统计粉丝投票（Bad Bunny & Olivia Rodrigo）

在双核笔记本（每核 64 KB 私有缓存、64 字节缓存行、`sizeof(int) = 4`、MSI 协议）上统计投票：

```cpp
int votes[N];
int counts[NUM_SONGS];
int partial_counts[2][NUM_SONGS]; // 64-byte aligned, initialized to 0

// Thread 0:
for (int i=0; i<N/2; i++)
    if (votes[i] < NUM_SONGS) partial_counts[0][votes[i]]++;
barrier();
for (int i=0; i<NUM_SONGS; i++)
    counts[i] = partial_counts[0][i] + partial_counts[1][i];

// Thread 1:
for (int i=N/2; i<N; i++)
    if (votes[i] < NUM_SONGS) partial_counts[1][votes[i]]++;
barrier();
```

**A.（4 分）** 当 $N = 10{,}000{,}000$、`NUM_SONGS = 8` 时加速比远低于 2。Bad Bunny 认为需要重构代码消除负载不均，Olivia 认为只需把 `NUM_SONGS` 改成 **16** 即可获得近线性加速。谁的方案在当前机器上性能更好？为什么？

**B.（8 分）** Prof. Kayvon 借用该代码对 `NUM_SLIDES = 2000` 页幻灯片统计 `N = 5,000` 张投票，但加速比依然远不到 2。请修改伪代码使其在更大 `NUM_SLIDES` 下实现近线性扩展（清晰标出 `barrier()` 位置与两线程各自工作）。

---

### Practice Problem 4：缓存一致性与伪共享周期精确核算

双核私有缓存 MSI 系统执行 2 线程 `worker(&counter[i])`（`counter` 按缓存行边界对齐，`barrier()` 后清空所有缓存行，两核交替逐次迭代完成 `(*counter)++` 中的读+写）：

```cpp
void worker(int* counter) {
    barrier(); // invalidate all lines in all caches
    for (int i=0; i<NUM_ITERS; i++)
        (*counter)++; // load + incr + store
}
```

假设算术运算免费；每次处理器本地操作（`PrRd`/`PrWr`）耗时 **1 周期**；每次总线事务（`BusRd`/`BusRdX`/`BusWB`）耗时 **10 周期**（例：`PrWr` 引发 `BusRdX` 耗 $1+10=11$ 周期；若同时触发远端 `BusWB` 则耗 $1+10+10=21$ 周期）。

**A.（13 分）** 缓存容量 16 字节、全相联、**4 字节缓存行**：单个线程完成 `for` 循环的内存系统总耗时是多少周期？列出各类一致性状态转换的发生次数。

**B.（12 分）** 缓存容量 16 字节、全相联、**8 字节缓存行**：单个线程完成 `for` 循环的内存系统总耗时是多少周期？列出各类一致性状态转换的发生次数。

---

### Practice Problem 5：ISPC 在多核 MSI 下的缓存一致性开销

考虑 `ispc_sinx` 在 4 核 MSI 处理器（无限容量私有缓存、**32 字节缓存行**、`result` 缓存行对齐）上的执行：

```cpp
export void ispc_sinx(uniform int N, uniform int terms,
                      uniform float* x, uniform float* result) {
    foreach (i = 0 ... N) {
        float value = x[i];
        // compute first 'terms' terms of sin(value) here...
        result[i] = value;
    }
}
```

**A.** 根据 ISPC 编译器将单个 Gang 映射到硬件的方式，解释为何单个 Gang 执行时几乎无需担心跨核缓存一致性。

**B.** 现改写 ISPC 编译器，令 Gang 大小 4 中的每个程序实例分别由 4 个不同核心上的 4 个独立线程执行，且以**交错方式**写入 `result[0..31]`（`N = 32`，依次由核心 0 写 `result[0]`、核心 1 写 `result[1]`、核心 2 写 `result[2]`、核心 3 写 `result[3]`、核心 0 写 `result[4]`……）。沿用 Practice Problem 4 的周期模型（Pr=1，Bus=10，总线与回写完全串行化，仅计对 `result` 的写，初始全 `I`），整个 Gang 访问 `result` 共需多少周期？列出各状态转换次数：

```cpp
// Assume N = 32, programCount = 4
for (uniform int loop_i=0; loop_i<N; loop_i+=programCount) {
    int i = loop_i + programIndex;
    // do work for iteration i here...
    result[i] = ...
}
```

**C.** 将映射改为**分块（Blocked）分配**（每个实例连续写 8 个 `float`），在相同假设下共需多少周期？列出各状态转换次数：

```cpp
// Assume N = 32, programCount = 4
uniform int count = N / programCount;
int start = programIndex * count;
for (uniform int loop_i=0; loop_i<count; loop_i++) {
    int i = start + loop_i;
    // do work for iteration i here...
    result[i] = ...
}
```

---

### Practice Problem 6：并发有序双向链表与死锁消除

有序双向链表 `0 <-> 3 <-> 6 <-> 7 <-> 14` 支持交替持锁的 `insert_head`、`delete_head` 与反向交替持锁的 `insert_tail`。并发执行三组单元测试：
- Test 1：`insert_head(2)` 与 `delete_head(14)`
- Test 2：`insert_head(12)` 与 `delete_head(6)`
- Test 3：`insert_head(13)` 与 `insert_tail(4)`

**A.** Test 1 与 Test 2 正常通过，而 Test 3 异常且无法正确终止。请描述观察到的现象及其原因。

**B.** 若锁支持非阻塞 `trylock()`，请设计修复方案解决 A 问的问题，要求**避免活锁（Livelock）**（允许存在饥饿 Starvation 的可能）。

---

### Practice Problem 7：深入思考 `atomicMin`

对比如下两种基于 `atomicCAS` 的 `atomicMin` 实现：

```cpp
int atomicMin1(int* addr, int val) {
    int old = *addr;
    int new_val = min(old, val);
    while (atomicCAS(addr, old, new_val) != old) {
        old = *addr;
        new_val = min(old, val);
    }
}

int atomicMin2(int *addr, int val) {
    while (1) {
        int old = *addr;
        int new_val = min(old, val);
        if (new_val == old)
            return old;
        if (atomicCAS(addr, old, new_val) == old)
            return new_val;
    }
}
```

多线程以**交错方式**并行执行 `for (int i=0; i<VERY_LARGE; i++) atomicMin(&globalMin, values[i]);`（大规模多核 MSI 处理器）。对比两种初始化：(1) `values[i] = VERY_LARGE - i`（单调递减）；(2) `values[i] = i`（单调递增）。在哪一种初始化下，`atomicMin2` 相对 `atomicMin1` 的性能优势更大？为什么？

---

### Practice Problem 8：Eras Tour 来到斯坦福（Taylor Swift & Travis Kelce）

4 线程在 4 核 MSI 处理器上并行渲染随机方向的半透明线段（注意：不保证 `xstart <= xend` 或 `ystart <= yend`）：

```cpp
float pixels[HEIGHT][WIDTH];
Lock  pixelLocks[HEIGHT][WIDTH];

void renderLine(int xstart, int ystart, int xend, int yend) {
    int xcur = xstart, ycur = ystart;
    while (xcur != xend && ycur != yend) {
        LOCK(&pixelLocks[xcur][ycur]);
        pixels[xcur][ycur] += 0.1f;
        UNLOCK(&pixelLocks[xcur][ycur]);
        int xnext, ynext;
        nextPixel(xcur, ycur, &xnext, &ynext);
        xcur = xnext; ycur = ynext;
    }
}
```

**A.** 工作人员担心该渲染算法会发生死锁。他说得对吗？（选 Yes 或 No 并解释；若会死锁，给出保留细粒度锁的修复方法。）

**B.** 图像有数百万像素，4 线程随机绘制线段。比较下面两种自旋锁（`LOCK_A` 为 TAS，`LOCK_B` 为 TTAS，注：原题 `LOCK_B` 代码第 3 行有笔误写成 `== 1`，语义指标准的 TTAS 锁），请结合当前负载特征给出一个 `LOCK_A` 比 `LOCK_B` 更高效的理由：

```cpp
void LOCK_A(int* lk) { while (CAS(lk, 0, 1) == 1); }
void LOCK_B(int* lk) {
    while (true) {
        while (*lk != 0);
        if (CAS(lk, 0, 1) == 0) return; // 原题笔误写作 == 1，意为标准 TTAS
    }
}
```

**C.** 中场休息时 Travis Kelce 将 `renderLine` 改为同时对 `(xcur, ycur)` 与 `(xnext, ynext)` 加锁后根据像素差更新 `pixels[xcur][ycur]`：

```cpp
LOCK(&pixelLocks[xcur][ycur]);
LOCK(&pixelLocks[xnext][ynext]);
if (fabs(pixels[xcur][ycur] - pixels[xnext][ynext]) < 0.5)
    pixels[xcur][ycur] -= 0.1f;
else
    pixels[xcur][ycur] += 0.1f;
UNLOCK(&pixelLocks[xcur][ycur]);
UNLOCK(&pixelLocks[xnext][ynext]);
```

此时是否可能发生死锁？（选 Yes 或 No；若可能，给出保留细粒度锁的精确修复方法。）

**D.** 若无锁 API，仅允许在 C 问的 `renderLine` 中加入**一个 `atomic { ... }` 事务块**，请标出应放置的位置以实现相同逻辑、最大并发度、线程安全且无死锁。

---

### Practice Problem 9：细粒度同步——Harry Kane 点球模拟

多线程并行模拟点球寻找最低球高 `lowest_so_far`：

```cpp
int lowest_so_far;
void thread_main() {
    float ball_height;
    for (int i=0; i<1000000; i++) {
        simulate_random_kick(&ball_height);
        int old_lowest = lowest_so_far;
        int min_height = min(ball_height, old_lowest);
        while (atomicCAS(&lowest_so_far, old_lowest, min_height) != old_lowest) {
            old_lowest = lowest_so_far;
            min_height = min(ball_height, old_lowest);
        }
    }
    barrier();
    if (get_thread_id() == 0)
        printf("The lowest height is %d cm\n", lowest_so_far);
}
```

**A.** 说明程序中 `barrier()` 对正确性的必要性（若无屏障会出现什么错误）。

**B.** 若 `simulate_random_kick()` 非常耗时（每次超过 1 秒且各次耗时相同），在写失效多核处理器上能否获得近乎完美的加速比？为什么？能否进一步优化？

**C.** 若 `simulate_random_kick()` 极其轻量（仅几条指令），在多核写失效处理器上能否获得近乎完美的加速比？为什么？请用伪代码大幅优化。

**D.** 现同时保存最低球高对应的视频 `lowest_vid`：在 `while (atomicCAS(...))` 之后增加 `if (ball_height == min_height) lowest_vid = vid;`。指出其中的正确性缺陷。

**E.（5 分）** 用普通 `lock()`/`unlock()` 重写 D 问的 `for` 循环体，保证结果完全正确且**最小化临界区停留时间**。

---

### Practice Problem 10：棘手的小图（Graph Locking）

无向图节点包含 `Lock lock`、`float value`、`int num_edges` 和 `int* neighbor_ids`。更新函数 `update(int id)` 先锁自身，再按 `neighbor_ids[]` 数组顺序依次锁所有邻居：

```cpp
void update(int id) {
    Graph_node* n = &graph[id];
    LOCK(n->lock);
    for (int i=0; i<n->num_edges; i++)
        LOCK(graph[n->neighbor_ids[i]].lock);
    // now perform computation...
}
```

在以下两张图上分别对节点 0 和节点 1 **并行调用 `update(0)` 和 `update(1)`**，判断每张图是否可能发生死锁并说明理由：
- **Graph A 邻接表**：`0: [3, 4, 2, 1]`，`1: [0, 2, 3, 4]`，`2: [0, 1]`，`3: [0, 4, 1]`，`4: [0, 3]`
- **Graph B 邻接表**：`0: [1, 4]`，`1: [0, 2]`，`2: [1, 3]`，`3: [2, 4]`，`4: [0, 3]`

---

### Practice Problem 11：哈希表并发化

**A.** 线程 T0 与线程 T1 的加锁/解锁序列如下。指出其正确性问题并给出保持互斥的修复方案：

```cpp
// T0                   // T1
lock(l1);               lock(l3);
lock(l2);               lock(l2);
lock(l3);               lock(l1);
// critical section     // critical section
unlock(l3);             unlock(l1);
unlock(l2);             unlock(l2);
unlock(l1);             unlock(l3);
```

**B.** 为如下拉链法哈希表的 `tableInsert(HashTable* table, string s1, string s2)`（仅当 `s1` 与 `s2` 均不在表中时同时插入两者）设计支持**最大并发度**的并发版本（可更新结构体添加锁，不在单个链表内部做并发，注意处理死锁与哈希碰撞！）：

```cpp
struct Node { string value; Node* next; };
struct HashTable { Node* bins[NUM_BINS]; };
int  hashFunction(string str); // maps strings uniformly to [0, NUM_BINS)
bool findInList(Node* n, string str);
void insertInList(Node* n, string str);

bool tableInsert(HashTable* table, string s1, string s2) {
    int idx1 = hashFunction(s1);
    int idx2 = hashFunction(s2);
    bool result = false;
    if (!findInList(table->bins[idx1], s1) &&
        !findInList(table->bins[idx2], s2)) {
        insertInList(table->bins[idx1], s1);
        insertInList(table->bins[idx2], s2);
        result = true;
    }
    return result;
}
```

---

### Practice Problem 12：基于边锁的并发二叉搜索树（Concurrent BST）

一棵以**边（`Edge`）**为加锁单位的二叉搜索树 `t`（根指针也是边 `E1`）：

```text
           | E1
          (35)
       E2 /   \ E3
      (10)    (100)
     E4/\E5  E6/  \E7
            (50)  (150)
           E8/\E9 E10/\E11
```

其中 `Edge`、`Node`、`BST` 类及 `insert_sync` / `remove_max_sync` 的完整代码如下：

```cpp
class Edge {
private:
    Node *n; Lock plock;
public:
    Node *get(); void set(Node *n); void lock(); void unlock();
};
class Node {
public:
    Edge left, right; int value;
    Node(int v) { value = v; left.set(NULL); right.set(NULL); }
};
class BST {
private:
    Edge root;
public:
    bool insert(int val);
    bool remove_max(int *val);
};

bool BST::insert(int val) {
    root.lock();
    return insert_sync(&root, val);
}
bool BST::insert_sync(Edge *e, int val) {
    Node *n = e->get();
    if (n == NULL) {
        e->set(new Node(val));
        e->unlock();
        return true;
    }
    e->unlock();
    if (n->value == val) return false;
    Edge *next = (val < n->value) ? &n->left : &n->right;
    next->lock();
    return insert_sync(next, val);
}

bool BST::remove_max(int* val) {
    root.lock();
    return remove_max_sync(&root, val);
}
bool BST::remove_max_sync(Edge *e, int *val) {
    Node *n = e->get();
    if (n == NULL) {
        e->unlock();
        return false;
    }
    Edge *next = &n->right;
    next->lock();
    bool found = remove_max_sync(next, val);
    if (!found) {
        *val = n->value;
        Edge *left = &n->left;
        left->lock();
        e->set(left->get());
        left->unlock();
        delete n;
    }
    e->unlock();
    return true;
}
```

**A.** 在原始 BST `t` 上执行 `t.insert(40)`，写出发生的加锁（`Lx`）与解锁（`Ux`）完整序列。

**B.** 在原始 BST `t` 上执行 `t.remove_max()`，写出发生的加锁与解锁完整序列。

**C.** 从原始 BST `t` 出发，线程 1 执行 `t.insert(140)`，线程 2 执行 `t.remove_max(&v)`，且线程 1 先获取边 `E1` 的锁。找出一种双线程交错序列，使最终树中**仅剩 4 个节点**：(a) 给出具体的加锁、解锁与更新操作序列；(b) 画出或描述最终树结构。

**D.** 从原始 BST `t` 出发，线程 1 执行 `t.remove_max(&v)`，线程 2 执行 `t.insert(200)`，且线程 1 先获取边 `E1` 的锁。列出 `v` 所有可能被赋的值并证明为何这是完整集合。

**E.** 修改 `BST::insert_sync` 消除上述并发缺陷，同时保持细粒度并发能力。
