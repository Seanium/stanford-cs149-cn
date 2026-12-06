本页完整收录并逐页对照呈现 Stanford CS149（Parallel Computing）**书面作业 1**（Written Assignment 1）的全部 **48 页**原版内容，涵盖第 1–8 页全部正式计分题（Graded Problems 1–5）以及第 9–48 页全部课后练习题（Practice Problems 1–12）。每一页均先展示原版 PDF 渲染图，紧随其后给出完整、忠实的中文翻译、代码清单、指令序列、作答框与图表说明，便于逐页对照推演与自测；如需查看系统解答与交互精学解析，可前往[交互精学版 →](../guide/written1/)。

---

## 正式计分题：Graded Problems（Slide 01–08）

### Slide 01 · Problem 1：硬件基础（峰值吞吐量）

![Slide 01：Written Assignment 1 Problem 1 硬件基础](/assets/slides/written1/slide-01.jpg)

**Stanford CS149: Parallel Computing — Written Assignment 1**

**主题**：硬件基础（Hardware Basics）

**Problem 1（按正确性计分 — 20 分）**

- **A.（5 分）** 考虑一颗拥有 **3 个核心**（Core）的多核处理器。每个核心的主频为 **1 GHz**（每秒 10 亿次运算周期）。每个核心均为单线程（即仅维护单个执行上下文的状态），且每个时钟周期可完成 **1 次单精度浮点算术运算**。该处理器的峰值算术吞吐量（以每秒浮点运算次数计）是多少？
- **B.（5 分）** 现在设想将 A 问中的核心升级，使其能够执行 **8 宽 SIMD**（8-wide SIMD）指令。假设这些核心仍然每时钟周期完成 1 条此类 SIMD 指令，该处理器的峰值算术吞吐量（以每秒浮点运算次数计）是多少？
- **C.（5 分）** 最后设想将 B 问中的每个核心改为**多线程核心**（Multi-threaded Core），每个核心最多可维护 **4 个硬件线程**的执行上下文。该处理器的峰值算术吞吐量（以每秒浮点运算次数计）是多少？
- **D.（5 分）** 设想将 C 问中的每个核心进一步改造以支持**超标量执行**（Superscalar Execution），使得核心每个时钟周期可以从**同一个线程**中同时完成 **1 次标量浮点运算**与 **1 条 8 宽 SIMD 指令**（前提是这两条指令相互独立）。该处理器的峰值算术吞吐量（以每秒浮点运算次数计）是多少？

*原页页脚：Page 1*

---

### Slide 02 · Problem 2A：指令序列依赖图绘制

![Slide 02：Problem 2A 指令序列依赖图](/assets/slides/written1/slide-02.jpg)

**主题**：识别依赖关系与超标量执行简介（Identifying Dependencies + A Bit on Superscalar Execution）

**Problem 2（按正确性计分 — 20 分）**

- **A.（8 分）** 请为以下由 9 条指令组成的序列绘制**依赖图**（Dependency Graph）。请使用各条指令对应的序号来标注图中的每个节点：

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

*原页页脚：Page 2*

---

### Slide 03 · Problem 2B：受限 3 路超标量调度与 DAG

![Slide 03：Problem 2B 指令依赖图 DAG 与 3 路超标量调度表](/assets/slides/written1/slide-03.jpg)

- **B.（8 分）本题与 A 问相互独立。** 现在考虑如下指令依赖图（DAG），图中的各个节点分别标注为 `ADD` 或 `MUL`：

**原图依赖结构说明**：
- 节点类型：节点 `1` 为 `ADD`，节点 `2` 至 `10` 均为 `MUL`；
- 全部有向依赖边：
  $$1 \to 3,\quad 2 \to 3,\quad 3 \to 6,\quad 4 \to 6,\quad 4 \to 7,\quad 5 \to 9,\quad 6 \to 9,\quad 6 \to 8,\quad 7 \to 8,\quad 8 \to 10,\quad 9 \to 10$$

```text
  (1: ADD) ──┐              (5: MUL) ──┐
             ├──> (3: MUL) ──┐         ├──> (9: MUL) ──┐
  (2: MUL) ──┘               ├──> (6: MUL) ──┤         ├──> (10: MUL)
                  (4: MUL) ──┤               ├──> (8: MUL) ──┘
                             └──> (7: MUL) ──┘
```

假设该指令流运行在一台支持 **3 路超标量**（Three-way Superscalar）处理的处理器上，但该处理器受限于以下三个条件：

- **(a)** 在**同一时钟周期**开始执行的指令必须**全部为 `MUL` 指令**；
- **(b)** `MUL` 指令的完成延迟为 **2 个时钟周期**。换言之，若任意指令 $Y$ 依赖于 `MUL` 指令 $X$，且 $X$ 在周期 $c$ 执行，则 $Y$ 最早只能在周期 $c + 2$ 开始执行；其他与 $X$ 相互独立的指令仍可在周期 $c + 1$ 运行；
- **(c)** `ADD` 指令的完成延迟为 **1 个时钟周期**。

请确定该指令流执行完毕所需的**最少时钟周期数**，并在下方周期表（Clock 1 至 Clock 10）中列出每条指令在哪个时钟周期开始执行：

| Clock 1 | Clock 2 | Clock 3 | Clock 4 | Clock 5 | Clock 6 | Clock 7 | Clock 8 | Clock 9 | Clock 10 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| | | | | | | | | | |

*原页页脚：Page 3*

---

### Slide 04 · Problem 2C：5 路超标量与 ILP 分析

![Slide 04：Problem 2C 5 路超标量与 ILP 分析](/assets/slides/written1/slide-04.jpg)

- **C.（4 分）** 如果你的目标仅仅是运行上方 B 问中给定 DAG 所对应的指令流，考虑将处理器改造以支持 **5 路超标量执行**（5-way Superscalar Execution）是否是个好主意？为什么或为什么不是？（提示：在你的回答中使用“ILP”这一术语会很有帮助。）

*原页页脚：Page 4*

---

### Slide 05 · Problem 3：试卷批改流水线的吞吐量与延迟

![Slide 05：Problem 3 试卷批改流水线的吞吐量与延迟](/assets/slides/written1/slide-05.jpg)

**主题**：流水线（Pipelining）

**Problem 3（仅按完成度计分 — 20 分）**

- **A.（10 分）** 考虑一个由 **10 名 CS149 助教**（CA）协同批改期末试卷的流水线。每份试卷共有 **7 道题**，假设每道题需要 1 名助教花 **1 分钟**批改，唯有第 1 题例外，它需要 1 名助教花 **3 分钟**批改。设想助教们按如下方式组成流水线：
  - **2 名助教**合作负责批改第 1 题（助教之间并行处理不同的试卷）；
  - **3 名助教**负责批改第 2 题（助教之间并行处理不同的试卷）；
  - 其余 **5 道题**各有 **1 名助教**（每题 1 人）负责批改。

  每当某位第 1 题助教批改完一份试卷的第 1 题后，就将该试卷放入第 2 题 3 名助教的待批改堆中；一份试卷的第 2 题批改完成后，放入第 3 题 1 名助教的待批改堆中；第 3 题完成后放入第 4 题助教的待批改堆，以此类推。在给定配置下，假设助教们需要批改数量极其庞大的试卷，该批改流水线的**稳态吞吐量**（Steady-State Throughput，单位：份试卷/分钟）是多少？

  - 作答框：`[          ] exams per minute`（份试卷/分钟）

- **B.（10 分）** 在与 A 问相同的配置下，从某位第 1 题助教开始批改一份试卷算起，完成该试卷全部题目批改的**延迟**（Latency）是多少？（你可以假设：只要某位助教处于空闲状态，试卷一到达其待批改堆，他们便立即拿起并开始批改。）

  - 作答框：`[          ] minutes`（分钟）

*原页页脚：Page 5*

---

### Slide 06 · Problem 4：硬件多线程与缓存容量

![Slide 06：Problem 4 硬件多线程与缓存容量](/assets/slides/written1/slide-06.jpg)

**主题**：理解硬件多线程与缓存（Understanding Hardware Multi-Threading and Caches）

**Problem 4（仅按完成度计分 — 20 分）**

请假设某个应用程序派生了 **2 个 C++ 线程**，每个线程均执行如下 C++ 函数（线程创建代码未示出）。请注意该函数是如何依据 `threadId` 来分配不同工作量的：

```cpp
// assume threadId is the id of the current thread
// assume numThreads evenly divides N
void my_function(float* in, float* out, int N, int numThreads, int threadId) {
    int start = threadId * N/numThreads;
    int end = start + N/numThreads;
    for (int i=0; i<1000; i++) {
        for (int j=start; j<end; j++) {
            float tmp = in[j];  // memory load
            for (int k=0; k<ITERS; k++)
                tmp *= tmp;     // 1 float op
            out[j] = tmp;       // memory store
        }
    }
}
```

- **A.（10 分）** 假设你在如下机器上运行该应用程序：一颗**单核处理器**，每时钟周期可执行 **1 次浮点运算**；该核心拥有 **2 个硬件执行上下文**；**该核心连接至一个具备无限带宽、内存读延迟（READ latency）为 50 周期、内存写延迟（write latency）为 0 的存储系统，并配有一块缓存行大小为 4 字节、容量为 16 MB 的缓存；缓存命中的延迟为 0**。当该程序在此处理器上以 $N = 10^9$（10 亿）且 `ITERS = 10` 执行时，该核心的**稳态利用率**（Steady-State Utilization）是多少？请将答案填入方框并给出简明理由。（请记住应用程序一共派生了 2 个线程。）

  - 作答框：`[          ] % utilization`（利用率百分比）

- **B.（10 分）** **现在考虑将 $N$ 的值从 10 亿缩减为 100 万**（$10^6$）。假设程序、处理器与存储系统的其余所有方面均保持不变，你现在有两个选择：要么将处理器主频提高 **25%**，要么将内存延迟降低至 **20 周期**。哪一个选项能够带来最高的性能？为什么？**请牢记：该缓存的缓存行大小为 4 字节，容量为 16 MB。**

*原页页脚：Page 6*

---

### Slide 07 · Problem 5：SIMD 分化与 ISPC 图像处理代码

![Slide 07：Problem 5 图像模式与 ISPC 分支分化代码](/assets/slides/written1/slide-07.jpg)

**主题**：SIMD 分化及其规避（SIMD Divergence, and Avoiding It）

**Problem 5（仅按完成度计分 — 20 分）**

考虑下面这张宽 **16 像素**、高 **$N$ 像素**的图像。图中白色像素对应数值 `1.0`，深色（灰色）像素对应数值 `0.0`。图中仅展示了前 16 行，你应假设该图案在垂直方向上以 **13 行为一个周期**循环重复（是的，为简化计算，你可以假设 $N$ 是 13 的倍数）。

**原图结构说明**：
- 图像总宽标为 `16 pixels`，左侧大括号标出 `13 pixels` 作为一个纵向重复周期，下方以 `...` 与 `pattern continues for N rows...` 表示图案沿纵向延续至总共 $N$ 行；
- 网格中每隔 4 列与每隔 4 行以加粗黑线分隔（对应 4 宽 SIMD Gang 的列边界）；
- 每行恰好有 4 个连续深色像素：第 0 行位于第 0–3 列，此后每向下移 1 行，这 4 个深色像素整体右移 1 列，直至第 12 行位于第 12–15 列；从第 13 行起重新回到第 0–3 列，开始下一个 13 行周期（图中第 13–15 行即新周期的前 3 行）：

```text
列号:   0 1 2 3 | 4 5 6 7 | 8 9 10 11 | 12 13 14 15
row 0:  ■ ■ ■ ■ | □ □ □ □ | □ □  □  □ |  □  □  □  □
row 1:  □ ■ ■ ■ | ■ □ □ □ | □ □  □  □ |  □  □  □  □
row 2:  □ □ ■ ■ | ■ ■ □ □ | □ □  □  □ |  □  □  □  □
row 3:  □ □ □ ■ | ■ ■ ■ □ | □ □  □  □ |  □  □  □  □
row 4:  □ □ □ □ | ■ ■ ■ ■ | □ □  □  □ |  □  □  □  □
... (row 5..11 每行整体右移 1 列)
row 12: □ □ □ □ | □ □ □ □ | □ □  □  □ |  ■  ■  ■  ■
row 13: ■ ■ ■ ■ | □ □ □ □ | □ □  □  □ |  □  □  □  □   <- 下一个 13 行周期开始
row 14: □ ■ ■ ■ | ■ □ □ □ | □ □  □  □ |  □  □  □  □
row 15: □ □ ■ ■ | ■ ■ □ □ | □ □  □  □ |  □  □  □  □
        ... pattern continues for N rows...
```

你编写了如下 ISPC 程序来处理上述图像。假设 `foo()` 与 `bar()` 均为仅执行算术运算的辅助函数：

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

*原页页脚：Page 7*

---

### Slide 08 · Problem 5A & 5B：总时钟周期与平均 SIMD 利用率

![Slide 08：Problem 5A 与 5B 总时钟周期与平均 SIMD 利用率](/assets/slides/written1/slide-08.jpg)

- **A.（10 分）** 假设你使用大小为 4 的 ISPC Gang（`programCount = 4`）在上面的图像上运行该代码。目标硬件为一颗单核、1 GHz 处理器，支持 **4 宽 SIMD 指令**，且每核支持 **8 个硬件线程**（执行上下文）。如果我们假设所有循环索引计算与内存操作都是“免费”的，这段代码总共需要多少个时钟周期？你的答案应表示为关于 $N$ 的表达式（可以假设 $N$ 能被 13 整除）。请写出你的推导过程，并将答案填入方框。

  - 作答框：`[          ] clocks`（时钟周期）

- **B.（10 分）** 根据你在 A 问中的答案，处理器在整个计算期间的**总体平均 SIMD 利用率**（Overall Average SIMD Utilization）是多少？你的答案既可以是关于 $N$ 的表达式，也可以是 $0\%$ 到 $100\%$ 之间的最终数值。请写出推导过程，并将答案填入方框。（注意：本题的数学结果并不会化简为一个整洁的整数。）

  - 作答框：`[          ] utilization`（利用率）

*原页页脚：Page 8*

---

## 课后练习题：Practice Problems 1–4（Slide 09–22）

### Slide 09 · Practice Problem 1A（上）：化身 ISPC 编译器

![Slide 09：Practice Problem 1A ISPC 源码与向量编译规则](/assets/slides/written1/slide-09.jpg)

**主题**：化身 ISPC 编译器（Be An ISPC Compiler）

**PRACTICE PROBLEM 1**

- **A.** 请仔细阅读下方给出的 ISPC 函数 `my_ispc_function`。该函数的功能是将数组 `input` 中的所有元素乘以 2：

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

设想你正在编写一个 ISPC 编译器，用于将 ISPC 程序翻译为使用**向量内联函数**（Vector Intrinsics）的 C 程序。为了辅助你完成翻译，我们提供了一套与你在 Assignment 1 中使用过的库类似的向量内联函数库，其方法列表位于下一页。**注意：你不需要逐字深究这些函数的实现细节，只需掌握以下四点即可：**

- **(a)** 尽管未全部列出，但假设所有算术指令（`add`、`subtract`、`multiply`、`divide` 等）均已在该库中提供，并且同时存在浮点向量（vectors of floats）与整型向量（vectors of ints）两种版本；
- **(b)** 假设所有针对掩码（masks）的二元运算均已提供：`and`、`or`、`equal`；
- **(c)** 与 Assignment 1 一样，所有运算都可以接收一个可选的掩码参数（掩码中为 `1` 表示对应通道处于启用即 ENABLED 状态）；
- **(d)** 库中包含两类向量加载与存储方法：**打包加载与存储**（packed loads and stores，读写连续元素）以及**散射与聚集**（scatters and gathers，读写非连续元素）。

在下一页中，请将该 ISPC 程序翻译为其等价的向量版本 `my_vector_function`。你的实现可以是伪代码，但必须产生与真实 ISPC 编译器**完全相同的工作到向量通道的映射方式**（mapping of work to vector lanes）。

*原页页脚：Page 9*

---

### Slide 10 · Practice Problem 1A（下）：向量内联函数库与起始代码

![Slide 10：Practice Problem 1A 向量内联函数库与起始代码](/assets/slides/written1/slide-10.jpg)

本页给出了向量内联函数库的接口示例，以及为你写好开头的 `my_vector_function`（请在末尾续写完整实现）：

```cpp
// Assume: intVec/floatVec are vectors of ints/floats of size PROGRAM_COUNT
// Assume: maskVec is a vector of bools: {111...111} = all lanes enabled
// ARITHMETIC EXAMPLES *****************************************************
intVec  initVec(int value, maskVec mask);              // set all elements to 'value'
maskVec initMaskVec(bool value, maskVec mask);         // set mask to all ones or zeros
intVec  copyVec(intVec a, maskVec mask);               // result = a;
intVec  addVec(intVec a, intVec b, maskVec mask);      // add vectors
                                                       // (same for: 'mul', 'sub', 'div')
maskVec lessThanVec(intVec a, intVec b, maskVec mask); // result[i] = a[i] < b[i]
maskVec andVec(maskVec a, maskVec b, maskVec mask);    // a && b
                                                       // (same for: 'equal', 'or')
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
```

*原页页脚：Page 10*

---

### Slide 11 · Practice Problem 1B：访存效率缺陷与 ISPC 重写

![Slide 11：Practice Problem 1B 访存效率缺陷与 ISPC 代码重写](/assets/slides/written1/slide-11.jpg)

- **B.** 当前的 `my_ispc_function` 实现存在一个性能问题。请解释该问题，并重写**原始 ISPC 代码**（不是你使用向量内联函数写出的答案）以消除这一缺陷。（提示：该问题与**内存访问效率**有关。）为简化起见，如果愿意，你的实现可以假设 `programCount` 整除 $N$——不过如果不做该假设会更酷。（注：如果你忘记了精确的 ISPC 语法也没关系，写出清晰的伪代码即可。）

*原页页脚：Page 11*

---

### Slide 12 · Practice Problem 2A & 2B：多核架构与多线程/SIMD 权衡

![Slide 12：Practice Problem 2A 与 2B 多核架构综合复习](/assets/slides/written1/slide-12.jpg)

**主题**：多核架构复习（Multi-Core Arch Review）

**PRACTICE PROBLEM 2**

- **A.** 考虑一颗拥有 **2 个核心**、运行主频为 **3 GHz** 的 CPU。每个核心每时钟周期可执行 **1 条 8 宽 SIMD 指令**，并支持 **4 路硬件多线程**。该处理器的峰值算术吞吐量（以每秒运算次数计）是多少？**1 条 SIMD 运算应计为 8 次浮点运算。**

  - 作答框：`[          ] floating point operations per second`（每秒浮点运算次数）

- **B.** 考虑如下 C 程序：

```cpp
float A[1024];
float result = 0.0;
for (int i=0; i<10000; i++)
    for (int j=0; j<1024; j++)
        result += A[j];
```

设想你在一家芯片设计公司工作，你们团队的任务是提升该代码在一台具备如下特性的**单核计算机**上的性能：

- 该核心为**单线程**；
- 配备一块 **32 KB 缓存**，缓存行大小为 **4 字节**，采用最近最少使用（LRU）替换策略；
- 缓存命中（Cache Hits）的延迟为 **1 个时钟周期**（数据在紧接着的下一个时钟周期即可使用）；
- 核心的存储系统拥有**无限内存带宽**，但主存访问延迟为 **16 个时钟周期**。

你的老板给了团队两个方案：要么为现有核心添加 **32 路硬件多线程**（并将外层 `i` 循环的迭代均匀划分给 32 个线程）；要么为处理器添加 **4 宽 SIMD 指令支持**，并重写最内层循环以使用 SIMD 指令。如果你的目标是获得最高性能，哪一种方案能带给你最高性能？为什么？**请在回答中说明你选择的方案比另一种方案快多少倍。**（提示：追踪程序的执行过程，判断哪些内存访问是缓存未命中、哪些是缓存命中。如果绝大多数都是未命中，这意味着什么？如果绝大多数都是命中，又意味着什么？）

*原页页脚：Page 12*

---

### Slide 13 · Practice Problem 2C：指令依赖图与受限 2 路超标量

![Slide 13：Practice Problem 2C 指令序列与受限 2 路超标量调度表](/assets/slides/written1/slide-13.jpg)

- **C.** 请为以下 9 条指令序列绘制依赖图，并用正在执行的指令序号标注每个节点。同时设想你在一条 **2 路超标量核心**上运行这些指令，该核心每时钟周期最多可执行 2 条指令，**但前提是这两条指令必须是一条乘法和一条加法**（不能同时运行两条乘法或两条加法）。**绘制完 DAG 后，请给出在该核心上执行完该指令序列所需的最少时钟周期数**。为便于阅卷，请将你绘制的 DAG 中的每个节点直接画在它实际执行的那一周期对应的列中。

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

| Clock 1 | Clock 2 | Clock 3 | Clock 4 | Clock 5 | Clock 6 | Clock 7 | Clock 8 | Clock 9 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| | | | | | | | | |

- 作答框：`The instruction sequence takes [          ] clocks.`（该指令序列共耗时 `[   ]` 个时钟周期。）

*原页页脚：Page 13*

---

### Slide 14 · Practice Problem 2D：双线程稳态处理器利用率

![Slide 14：Practice Problem 2D 双线程稳态处理器利用率](/assets/slides/written1/slide-14.jpg)

- **D.** 考虑一个创建了 **2 个线程**的程序。每个线程先执行 **1 次内存加载操作**，紧接着执行 **10 条依赖于该加载结果的算术指令**；随后每个线程不断重复这一模式。假设你在支持 **2 个硬件线程**、每时钟周期可执行 1 条算术指令的核心上运行该程序。该核心连接的存储系统拥有无限内存带宽，但内存延迟为 **90 个时钟周期**。该处理器的稳态利用率（Steady-State Utilization）是多少？

*原页页脚：Page 14*

---

### Slide 15 · Practice Problem 3A & 3B：NBA2K GPU 规格与峰值算力

![Slide 15：Practice Problem 3A 与 3B NBA2K GPU 规格与峰值算力](/assets/slides/written1/slide-15.jpg)

**主题**：FLOPS 最高的 NBA 巨星（NBA Superstars with the Most FLOPS）

**PRACTICE PROBLEM 3**

随着职业生涯步入尾声，NBA 巨星勒布朗·詹姆斯（LeBron James）与克里斯·保罗（Chris Paul）决定迎接全新挑战，创办一家高吞吐量处理器公司，与 NVIDIA 争夺利润丰厚的 AI 市场。为了致敬二人的球风并着眼于高算术强度的工作负载，他们决定将公司命名为 “Big FLOPS Processors”。

这款代号为 **NBA2K** 的 Big FLOPS GPU 具有如下规格特性：

- **16 个核心**，主频为 **2 GHz**；
- 每核心支持 **64 个硬件线程**；
- 每个核心每时钟周期**恰好只能执行来自 1 个线程的指令**（交错多线程，Interleaved Multi-threading）；
- 具备超标量能力，每时钟周期可从**同一个线程**同时执行 **4 条 32 宽 SIMD 指令**；
- 每个核心配有一块 **32 KB 私有缓存**；
- 处理器连接至一个具有 **0 访存延迟**且**内存带宽无限**的存储系统。

NBA2K 处理器采用典型 Intel CPU 风格的“**显式 SIMD**”（Explicit SIMD）方式实现 SIMD：每个线程直接发射显式 SIMD 向量指令。

- **A.** 在理想代码条件下，NBA2K 处理器的峰值算术吞吐量（以**每秒标量运算次数**计）是多少？

  - 作答框：`[          ] scalar operations per second`（每秒标量运算次数）

- **B.** NBA2K 处理器最多能**并发**（Concurrently）执行多少个线程？（请记住，“并发”意味着这些线程的状态在同一时刻同时活跃地驻留在处理器上。）

  - 作答框：`[          ] threads`（线程数）

*原页页脚：Page 15*

---

### Slide 16 · Practice Problem 3C：累加依赖链与峰值吞吐量占比

![Slide 16：Practice Problem 3C 串行累加依赖链 ISPC 代码](/assets/slides/written1/slide-16.jpg)

- **C.** 假设 ISPC Gang 大小为 32，且程序创建了 16 个 ISPC Task 来执行下方函数（代码中 `taskIndex` 的取值范围为 0 到 15，含两端）。请观察到：该 ISPC 函数的每一次调用（即每一个 Task）都访问数组 `input` 中的相同元素，因此它们计算出的答案相同，但分别写入数组 `output` 中对应不同 Task 的元素：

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

给定上述代码，在 NBA2K 处理器上运行该代码时，所能获得的吞吐量占**峰值吞吐量的百分比**是多少？你可以假设代码中唯一的浮点算术指令就是注释标出的那些（假设整型算术与比较操作均“免费”）。**提示：你应当仔细检查代码，并考虑代码中的指令依赖关系。**

- 作答框：`[          ] percent of peak throughput`（占峰值吞吐量的百分比）

*原页页脚：Page 16*

---

### Slide 17 · Practice Problem 3D：四路累加器改写与峰值占比

![Slide 17：Practice Problem 3D 四路累加器改写代码](/assets/slides/written1/slide-17.jpg)

- **D.** 考虑下面对程序进行的改写。首先确认一下改写后的代码与之前计算出相同的结果（确实如此！）：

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

给定上述代码，在 “FLOPS GPU” 上运行该代码时，所能获得的吞吐量占**峰值吞吐量的百分比**是多少？你可以假设代码中唯一的浮点算术指令就是注释标出的那些（假设整型算术与比较操作均“免费”）。**提示：你应当仔细检查代码，并考虑代码中的指令依赖关系。**

- 作答框：`[          ] percent of peak throughput`（占峰值吞吐量的百分比）

*原页页脚：Page 17*

---

### Slide 18 · Practice Problem 3E：降级配置与 256 周期访存延迟

![Slide 18：Practice Problem 3E 降级配置与 256 周期访存延迟](/assets/slides/written1/slide-18.jpg)

- **E.** 现在设想我们回到 C 问的代码，但对 NBA2K 处理器作出如下改动：
  - 处理器每核心每时钟周期**仅能执行 1 条 32 宽 SIMD 指令**（而非 4 条）；
  - 处理器每核心仅支持 **2 个硬件线程**（而非 64 个）；
  - 保留无限内存带宽，但**引入 256 个时钟周期的内存延迟**。

  假设你采用**为处理器的每一个硬件执行上下文创建一个 Task** 的方式来运行该 ISPC 代码，你认为该程序能够达到接近机器峰值的算术吞吐量吗？为什么或为什么不能？

  - 圈选一项（Circle one）：`Yes` / `No`
  - 解释（Explain）：

*原页页脚：Page 18*

---

### Slide 19 · Practice Problem 4（背景）：多线程 CPU 与任务队列

![Slide 19：Practice Problem 4 单核双线程 CPU 与任务队列架构](/assets/slides/written1/slide-19.jpg)

**主题**：多核多线程 CPU 上的任务队列（A Task Queue on a Multi-Core, Multi-Threaded CPU）

**PRACTICE PROBLEM 4**

下方示意图展示了一颗配有 **32 KB L1 缓存**、最多支持 **2 个控制流线程上下文**（T0 与 T1）的单核 CPU。该核心以交错方式执行分配至上下文 T0–T1 的线程，**仅在发生访存停顿（Memory Stall）时切换活跃线程**；**该系统的内存带宽无限高，但缓存未命中时的内存延迟为 200 个时钟周期。**

**关于缓存的常见问题（FAQ）**：为保持简化，假设缓存命中仅耗时 **1 个时钟周期**。假设缓存行大小为 **4 字节**（单个浮点数值），且缓存实现最近最少使用（LRU）替换策略——即需要驱逐缓存行时，最久未被访问的那一行将被驱逐。思考以下情景会很有帮助：当程序一遍又一遍地读取 33 KB 连续字节的内存时，缓存会如何表现？（提示：请向自己确认，在此情景下每一次加载都将是缓存未命中。）

在本题中，假设 CPU **不执行任何预取**（No Prefetching）。

**原图架构说明**：
- 顶部总线 `to memory` 接入 `32 KB L1 cache`；
- 缓存下方为 `Core 1`，其内部包含单个执行单元 `Exec` 以及并排的两个硬件线程上下文 `T0` 与 `T1`：

```text
          to memory
              |
    +-------------------+
    |   32 KB L1 cache  |
    +-------------------+
    |       Core 1      |
    |       Exec        |
    |   [ T0 ] | [ T1 ] |
    +-------------------+
```

你正在为配有该 CPU 的系统实现一个任务队列（Task Queue）。该任务队列负责执行在批量启动（Bulk Launch）中创建的独立任务（非常类似 ISPC `launch` 创建大量独立任务的方式）。你使用一个在程序启动时便全部派生好的工作线程池（Pool of Worker Threads）来实现该任务系统。当任务被加入任务队列后，工作线程通过原子递增共享计数器 `next_task_id` 来领取下一个任务。工作线程的执行伪代码如下所示：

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

*原页页脚：Page 19*

---

### Slide 20 · Practice Problem 4A：256 KB 工作集与双线程池分析

![Slide 20：Practice Problem 4A TASK_A 代码与 T0/T1 时序图](/assets/slides/written1/slide-20.jpg)

- **A.** 考虑接续上一页代码的 `TASK_A` 的一种可能实现：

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

`TASK_A` 的内层循环扫描数组 `X` 的 64K 个元素（$= 256\text{ KB}$），在每次加载后执行 **50 条算术指令**，并将该过程在同一份数据上重复执行 1000 遍。**假设程序中没有其他显著的访存指令，且每个任务处理完全不同的输入数组 `X`（任务之间不存在数据共享）。请牢记缓存容量为 32 KB。**

为了处理批量启动的 `TASK_A`，你创建了两个工作线程 WT0 和 WT1，并将它们分配给 CPU 的执行上下文 T0 和 T1。相比仅使用单个工作线程，你预期程序在使用双线程工作池时会执行得**显著更快**吗？如果是，请估算快多少倍（答案无需精确，粗略的信封背面估算即可）；如果不是，请解释原因。

*（注意：请考虑程序在整个执行过程中的平均表现，即“稳态”行为。往届同学常常因只思考第一个任务的第一次循环迭代而掉入陷阱。）* 在下方时序图上画出线程何时在运行、何时因等待加载而停顿，可能会对思考有所帮助：

```text
T0   |
-----+--------------------------------------------------------->
T1   |
-----+--------------------------------------------------------->
Time (clocks)
```

*原页页脚：Page 20*

---

### Slide 21 · Practice Problem 4B & 4C：满利用率线程数与高计算量场景

![Slide 21：Practice Problem 4B 与 4C 满利用率线程数及 10 万条指令场景](/assets/slides/written1/slide-21.jpg)

- **B.** 考虑与上一问相同的配置。为了使该 CPU 核心在这一工作负载上维持峰值吞吐量（**100% 利用率**），核心需要配备多少个硬件线程？

- **C.** 现在考虑将程序修改为在最内层循环中包含 **100,000 条指令**。相比单线程池，你预期你的双线程工作池能显著更快地执行该程序吗？如果是，请估算快多少倍（答案无需精确，粗略估算即可）；如果不是，请解释原因。

*原页页脚：Page 21*

---

### Slide 22 · Practice Problem 4D & 4E：1 MB 缓存与 384 KB 缓存抉择

![Slide 22：Practice Problem 4D 1 MB 缓存时序图与 4E 384 KB 缓存抉择](/assets/slides/written1/slide-22.jpg)

- **D.** **现在考虑将缓存容量更改为 1 MB，并运行 A 问中的原始程序**（内层循环含 50 条数学指令）。在这台新机器上运行 A 问程序时，相比单线程池，你预期双线程工作池会执行得**显著更快**吗？如果是，请估算快多少倍（答案无需精确，粗略估算即可）；如果不是，请解释原因。

```text
T0   |
-----+--------------------------------------------------------->
T1   |
-----+--------------------------------------------------------->
Time (clocks)
```

- **E.** **现在考虑将 L1 缓存容量更改为 384 KB**。假设你无法更改 A 问中 `TASK_A` 的实现代码，你会选择使用 **1 个线程**还是 **2 个线程**的工作线程池？为什么这一选择会提升性能？你的方案能够获得高出多少倍的吞吐量？

*原页页脚：Page 22*

---

## 课后练习题：Practice Problems 5–8（Slide 23–34）

### Slide 23 · Practice Problem 5A & 5B：多核峰值算力与计算/带宽瓶颈

![Slide 23：Practice Problem 5A 与 5B 多核峰值算力及计算与带宽受限判断](/assets/slides/written1/slide-23.jpg)

**主题**：多核架构练习（Multi-Core Architecture Practice）

**PRACTICE PROBLEM 5**

- **A.** 考虑一颗主频为 **2 GHz**、拥有 **4 个核心**的多核处理器。每个核心每时钟周期最多可执行 **1 条 8 宽 SIMD 向量指令**，并支持每核 **4 个硬件执行上下文**的硬件多线程。该处理器的最大吞吐量（单位：每秒标量浮点运算次数）是多少？请写出你的计算过程。

- **B.** 考虑使用 A 问中的处理器运行一个程序：该程序可以完美地并行化到多个核心上，完美利用 SIMD 向量处理，且具有 **4 的算术强度**（每从内存传输 1 字节数据对应 4 次标量浮点运算）。如果我们假设该处理器连接至提供 **64 GB/sec** 带宽的存储系统，那么该程序在此处理器上是**计算受限**（Compute-bound）还是**带宽受限**（Bandwidth-bound）？为简化计算，你可以假设 $1\text{ GB/sec}$ 等于每秒十亿字节（$10^9$）。请写出你的推导步骤。

*原页页脚：Page 23*

---

### Slide 24 · Practice Problem 5C：全相联 LRU 缓存每访必未命中

![Slide 24：Practice Problem 5C 全相联 LRU 缓存每访必未命中分析](/assets/slides/written1/slide-24.jpg)

- **C.** 考虑一块容量为 **32 KB** 数据、缓存行大小为 **4 字节**、**全相联**（Fully Associative，即任意缓存行可以放置在缓存中的任意位置），并采用 **LRU**（最近最少使用——每次驱逐距离上次访问时间最久远的缓存行）替换策略的缓存。请解释为什么如下代码对数组 `A` 的**每一次数据访问**都会发生缓存未命中：

```cpp
const int SIZE = 1024 * 64;
float A[SIZE];
float sum = 0.0;
for (int reps=0; reps<32; reps++)
    for (int i=0, i<SIZE; i++)
        sum += A[i];
```

*（注：原 PDF 中内层循环 `i=0,` 处存在笔误，语义为 `for (int i=0; i<SIZE; i++)`。）*

*原页页脚：Page 24*

---

### Slide 25 · Practice Problem 6A：10 条标量指令依赖图

![Slide 25：Practice Problem 6A 10 条标量指令序列与依赖图绘制](/assets/slides/written1/slide-25.jpg)

**主题**：依赖图、ILP 与超标量/多线程执行（Dependency Graphs, ILP, and Superscalar/Multi-Threaded Execution）

**PRACTICE PROBLEM 6**

考虑在单个线程内运行的如下 10 条标量指令序列：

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

- **A.** 请为该指令序列绘制**指令依赖图**（Instruction Dependency Graph）。

*原页页脚：Page 25*

---

### Slide 26 · Practice Problem 6B & 6C：最大 ILP 与受限 2 路超标量

![Slide 26：Practice Problem 6B 最大 ILP 与 6C 受限 2 路超标量最少周期](/assets/slides/written1/slide-26.jpg)

- **B.** 该程序中存在的最大**指令级并行度**（ILP）是多少？请记住，ILP 完全是程序自身固有的属性，与它运行在哪台机器上无关。

- **C.** 考虑将该指令流运行在一台单核、单线程处理器上，该处理器具备每时钟周期最多执行 2 条指令的超标量执行能力，**前提是这两条指令中必须恰好有 1 条是 `MUL`**。换言之，该处理器拥有两个执行单元（ALU）：一个可以执行加法/加载/存储（add/load/store）指令，另一个只能执行乘法（multiplication）指令。请假设所有指令（包括加载与存储）各自都在 1 个周期内完成，且你不能修改程序中的指令。执行完该程序所需的最少时钟周期数是多少？（提示：仔细思考哪些指令被允许并发执行。只有当两条指令相互独立且恰好一条为乘法时，处理器才能同时运行它们。）

*原页页脚：Page 26*

---

### Slide 27 · Practice Problem 6D：25 周期加载延迟与多线程隐藏

![Slide 27：Practice Problem 6D 25 周期加载延迟下实现 100% 效率所需线程数](/assets/slides/written1/slide-27.jpg)

- **D.** 现在假设上述代码经过改动，满足：（1）运行在一个循环中，其中指令 1–10 构成循环体，且循环的每一次迭代中寄存器 `R4` 与 `R5` 保存的内存地址都各不相同；（2）循环迭代通过 `std::thread` 完美并行化。我们在单核、多线程处理器上运行这段代码，该处理器每时钟周期可处理 1 条指令（算术指令、`LD` 或 `ST`）。然而，从处理器开始执行一条加载（Load）指令的那一刻起，在依赖指令能够使用该数据之前存在 **25 个时钟周期的延迟**。为明确起见：如果核心在时钟周期 $c$ 发射一条 `LD`，该 `LD` 在周期 $c$ 占用核心，但核心直到周期 $c + 25$ 才能运行使用该加载值的指令。

  需要交错执行多少个线程，才能使核心以 **100% 的效率**运行？请说明你的理由。

*原页页脚：Page 27*

---

### Slide 28 · Practice Problem 7（背景）：三色图像处理的 ISPC 代码

![Slide 28：Practice Problem 7 16x16 三色图像处理的 ISPC 代码](/assets/slides/written1/slide-28.jpg)

**主题**：图案很美，但 SIMD 效率未必如此（The patterns are pretty, but the SIMD efficiency may not be）

**PRACTICE PROBLEM 7**

考虑如下 ISPC 代码，它处理一张包含白色、灰色或黑色像素的 $16 \times 16$ 输入图像（`input`），并生成一张 $16 \times 16$ 输出图像（`output`）：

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

（问题在下一页……）

*原页页脚：Page 28*

---

### Slide 29 · Practice Problem 7A：主对角线图像的 SIMD 效率

![Slide 29：Practice Problem 7A 仅主对角线为灰色的 16x16 图像](/assets/slides/written1/slide-29.jpg)

- **A.** 考虑在下方图像上运行上述代码。**注意完整图像尺寸为 $16 \times 16$ 像素……图中并未画出整张图像，但你可以假设图案按所示方式延续，仅有主对角线上的像素被着色（灰色）。**

  假设我们仅统计代码中注释标出的算术指令周期（所有条件判断以及加载/存储操作均为“免费”）。在一颗 1 GHz 单核、**SIMD 宽度（及对应 ISPC Gang 大小）为 4** 的 CPU 上运行该代码时，所能获得的总体 SIMD 效率（$50\%$、$100\%$ 等）是多少？换言之，该核心每时钟周期可执行 1 条 4 宽 SIMD 运算。（提示：可以先从计算执行一行工作所需的周期数入手。）

**原图说明**：
- 图示仅绘出 $16 \times 16$ 网格的左上角 $8 \times 8$ 区域，右侧、下方与右下角分别标有 `...` 表示按相同规律延续至完整 $16 \times 16$；
- 第 4 列边界处以纵向延长线标出 4 宽 SIMD 分组边界；
- 仅主对角线上的像素（即 `row == col`）为灰色，其余全部像素均为白色。

*原页页脚：Page 29*

---

### Slide 30 · Practice Problem 7B：垂直条纹图像的 SIMD 效率

![Slide 30：Practice Problem 7B 垂直条纹 16x16 图像](/assets/slides/written1/slide-30.jpg)

- **B.** 使用相同的代码与相同的处理器，但改为在下方图像上运行，所获得的 SIMD 效率是多少？再次牢记整张图像尺寸为 $16 \times 16$（即下方各列的垂直图案只需继续向下延伸另外 8 行即可）。

**原图说明**：
- 图示绘出全部 16 列的前 8 行，底部中央以纵向 `...` 表示这些垂直色带继续向下延伸 8 行（共 16 行）；
- 顶部与底部每隔 4 列标有短竖线，划分出 4 个 4 宽 SIMD Gang，每行 16 列的颜色排布完全一致：
  - 第 0–3 列：`[灰, 黑, 灰, 白]`
  - 第 4–7 列：`[灰, 白, 白, 白]`
  - 第 8–11 列：`[灰, 黑, 灰, 白]`
  - 第 12–15 列：`[灰, 白, 白, 白]`

*原页页脚：Page 30*

---

### Slide 31 · Practice Problem 7C：利用转置消除执行分化

![Slide 31：Practice Problem 7C 利用 transpose 消除执行分化的伪代码](/assets/slides/written1/slide-31.jpg)

- **C.** 现在设想向你提供如下函数：

```cpp
transpose(uniform float* input, uniform float* output)
```

该函数将 $16 \times 16$ 输入图像转置，并将结果存入 $16 \times 16$ 的 `output` 中（回想转置定义为 `output[i][j] = input[j][i]`）。请写出伪代码，说明你如何通过调用 `myfunction` 与 `transpose`，来构造一个在对 **B 问图像**运行 `myfunction` 时**彻底消除全部执行分化**（eliminates all execution divergence）的计算流程。是的，你可以按需分配临时缓冲区。

请在下方的 `myNewFunction` 中补全伪代码。你的实现必须计算出与 `myfunction(input, output)` 完全相同的输出图像 `output`：

```cpp
void myNewFunction(float* input, float* output)
```

*原页页脚：Page 31*

---

### Slide 32 · Practice Problem 7D：转置带宽开销与分化消除收益对比

![Slide 32：Practice Problem 7D 8 字节每周期总线下的性能对比](/assets/slides/written1/slide-32.jpg)

- **D.** 设想该代码运行在相同的处理器上，但现在配备了一个带宽为 **8 字节/时钟周期**的存储系统。请假设 `transpose` 操作是**带宽受限**（Bandwidth Bound）的，且其耗时等于向内存传输所需数据的读写时间；同时假设 `myfunction` 是**计算受限**（Compute Bound）的，其所需时间取决于执行的算术指令周期数。

  **当运行在 B 问的输入图像上时**，你在 C 问中提出的方案相比 B 问中单次直接调用 `myfunction` 是更快还是更慢？快（或慢）多少个时钟周期？

  请牢记处理器参数：
  - 每时钟周期可执行 1 条 4 宽 SIMD 运算；
  - 连接至一条每时钟周期可传输 8 字节数据的内存总线；
  - 输入与输出图像尺寸均为 $16 \times 16$ 个元素；
  - 每个图像元素（一个 `float`）占 4 字节。

  **提示**：先计算转置数据所需的时间，再计算在该修改后的输入上执行 `myfunction` 所需的时钟周期数。

*原页页脚：Page 32*

---

### Slide 33 · Practice Problem 8A & 8B：缓存基础与工作集容量

![Slide 33：Practice Problem 8A 与 8B 32 KB 缓存未命中比例分析](/assets/slides/written1/slide-33.jpg)

**主题**：缓存基础（Caching Basics）

**PRACTICE PROBLEM 8**

- **A.** 假设我们在一个带有数据缓存（Data Cache）的处理器上运行程序。所有从内存加载的数据都先被载入处理器的数据缓存，然后再从缓存传送至处理器寄存器（大多数系统皆如此）。**当新数据被调入缓存时，缓存采用驱逐最近最少使用数据（即距离上次访问时间最久远的数据）的策略**，以腾出空间存放新访问的数据。设想该缓存容量为 **32 KB**，考虑运行如下程序：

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

当处理器访问的数据不在缓存中时，就会发生**缓存未命中**（Cache Miss）。程序启动运行时，外层循环 `i = 0` 这一轮访问的每一个数据都是缓存未命中，因为这是程序首次访问该数据。现在考虑整个程序的执行过程：请说明对 `mydata` 数组的所有访问中，有多大比例会是缓存未命中。（对于熟悉缓存底层细节的读者，请假设该缓存是全相联的，且缓存行大小为 1 个 `float`。如果不熟悉这些术语，完全可以忽略它们……或者去搜索了解一下！）

- **B.** 现在考虑 `SIZE = 2048` 的情况。在这个新的数组规模下，你对 A 问的回答会改变吗？为什么或为什么不会？

*原页页脚：Page 33*

---

### Slide 34 · Practice Problem 8C：流式遍历下缓存与多线程的抉择

![Slide 34：Practice Problem 8C 流式遍历代码下的硬件配置抉择](/assets/slides/written1/slide-34.jpg)

- **C.** 现在假设你正在运行如下代码。你更愿意拥有一台配备 **32 KB 数据缓存**的处理器，还是更愿意为该处理器添加**多线程**（Multi-threading）支持？为什么或为什么不？

```cpp
float sum = 0.0;
for (int i=0; i<1000000; i++) {
    sum += 2.0 * myarray[i] + 1.0;
}
```

*原页页脚：Page 34*

---

## 课后练习题：Practice Problems 9–12（Slide 35–48）

### Slide 35 · Practice Problem 9A：标量与向量混合指令依赖图

![Slide 35：Practice Problem 9A 12 条标量与向量指令序列](/assets/slides/written1/slide-35.jpg)

**主题**：超标量与硬件多线程（Superscalar and Hardware Multi-Threading）

**PRACTICE PROBLEM 9**

考虑如下 12 条指令序列：先执行 1 条加载操作，接着是 10 条数学运算，最后是 1 条存储操作。注意其中部分指令是标量指令，另一些是操作向量寄存器（`Vx` 寄存器）的向量指令；所有向量操作的指令名均以字母 `"V"` 开头：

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

- **A.** 请为该指令序列绘制**依赖图**（Dependency Graph）。

*原页页脚：Page 35*

---

### Slide 36 · Practice Problem 9B：标量与向量异构 2 路超标量调度

![Slide 36：Practice Problem 9B 标量单元与向量单元异构 2 路超标量耗时](/assets/slides/written1/slide-36.jpg)

- **B.** 设想该指令序列运行在一台**单核、单线程处理器**上。该处理器支持超标量执行，每时钟周期最多可取指/译码 2 条指令，但它只包含 **1 个标量执行单元**（Scalar Execution Unit）和 **1 个向量执行单元**（Vector Execution Unit）。因此，只要**遵守程序依赖图，它可以以任意顺序执行指令**，但当且仅当**一条是标量指令、另一条是向量指令**时，才能在同一时钟周期同时执行两条相互独立的指令。假设所有指令均只需 1 个周期完成，完成该指令序列总共需要多少个时钟周期？

*原页页脚：Page 36*

---

### Slide 37 · Practice Problem 9C：20 周期加载延迟下的向量单元利用率

![Slide 37：Practice Problem 9C 20 周期加载延迟下的向量执行单元利用率](/assets/slides/written1/slide-37.jpg)

- **C.** 现在假设上一页的指令序列在一个循环中运行。例如：

```cpp
float in[VERY_BIG]; // let VERY_BIG = 100,000,000
float out[VERY_BIG];

// parallelize iterations of this loop using threads
#pragma omp parallel for
for (int i=0; i<VERY_BIG; i++) {
    // assume myfunc() is the 10 non-LD/ST instrs in the seq above
    out[i] = myfunc(in[i]);
}
```

该循环运行在与之前相同的**单核、单线程处理器**上，但现在 `LD` 指令的延迟为 **20 个时钟周期**。（也就是说，如果 `LD` 指令在周期 $c$ 开始，依赖该 `LD` 的指令可以在周期 $c + 20$ 开始——先占用处理器标量单元 1 个周期来执行 `LD` 指令，随后等待 19 个周期，依赖指令方可启动。）其余所有指令的延迟仍为 1 个周期。

在这一配置下，核心的**向量执行单元**（Vector Execution Unit）的利用率是多少？（即向量单元在多大比例的时钟周期中正在执行指令？提示：向量单元可能未被利用的原因都有哪些？注：答案直接以分数形式给出即可。）

*原页页脚：Page 37*

---

### Slide 38 · Practice Problem 9D：跨线程异构协同调度与满利用率

![Slide 38：Practice Problem 9D 多线程标量与向量协同发射能否打满向量单元](/assets/slides/written1/slide-38.jpg)

- **D.** 现在设想该核心支持**硬件多线程**，并且可以选择在同一时钟周期同时执行来自**同一个线程**或**不同线程**的两条指令，只要满足“每周期 1 条标量指令和 1 条向量指令”的约束即可。在此设计下，你能够实现向量单元的 **100% 满利用率**（Full Utilization）吗？如果可以，你总共需要多少个线程（请解释原因）？如果不行，请说明原因。

*原页页脚：Page 38*

---

### Slide 39 · Practice Problem 10（背景）：`brighten_image` 与 `brighten_chunk` 代码

![Slide 39：Practice Problem 10 brighten_image 与 brighten_chunk ISPC 代码](/assets/slides/written1/slide-39.jpg)

**主题**：为任务挑选合适的 CPU（Picking the Right CPU for the Job）

**PRACTICE PROBLEM 10**

你编写了一段 ISPC 代码，依据一张同尺寸黑白“掩码”（mask）图像的内容来修改一张尺寸为 $32 \times \text{height}$ 像素的灰度图：如果掩码图像中对应像素为白色（掩码值为 `1.0`），则将输入图像像素提亮 **1000 倍**；否则提亮 **10 倍**。

该代码将图像处理工作划分为 **128 个 ISPC Task**，你可以假设这些任务能够完美均衡地分配到所有可用的 CPU 处理器上：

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

    // compute starting image row for this task
    uniform int start_row = rows_per_task * taskIndex;

    // process all pixels in a chunk of rows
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

（问题接下一页）

*原页页脚：Page 39*

---

### Slide 40 · Practice Problem 10A：三款候选 CPU、掩码图与 Mask Image 1 排序

![Slide 40：Practice Problem 10 三款候选 CPU、Figure 1 掩码图与 10A 问题](/assets/slides/written1/slide-40.jpg)

你去商店选购一颗能够尽可能快地运行该计算的新 CPU。货架上有如下三款售价相同的 CPU 正在促销：

- **(A)** **1 GHz 单核** CPU，每时钟周期可执行 1 条 **32 宽 SIMD** 浮点加法；
- **(B)** **1 GHz 12 核** CPU，每核心每时钟周期可执行 1 条 **2 宽 SIMD** 浮点加法；
- **(C)** **4 GHz 单核** CPU，每时钟周期可执行 1 条标量浮点加法（无并行）。

**Figure 1 说明（控制 `brighten_image` 图像操作的两张掩码图，尺寸均为 $32 \times \text{height}$）**：
- **左图 — Mask Image 1（$32 \times \text{height}$，每隔 4 个像素为一列白色垂直条纹）**：第 $0, 4, 8, 12, 16, 20, 24, 28$ 列整列为白色像素，其余列整列为深色/黑色像素；底部以 `...` 表示向下延续至 `height` 行；
- **右图 — Mask Image 2（$32 \times \text{height}$，随机全黑或全白的行）**：每一整行的全部 32 个像素颜色一致（或整行全白，或整行全黑）；底部以 `...` 表示向下延续至 `height` 行。

- **A.** 如果你购买这颗 CPU 的唯一用途就是尽可能快地运行上述代码，且假设代码使用上方的 **Mask Image 1** 执行，请按**性能从高到低**对这三款机器排序，并通过比较各处理器上的执行时间来解释你的排序依据。在估算执行时间时，你可以假设：（1）唯一需要计入的运算是最内层 `k` 循环中的浮点加法；（2）ISPC Gang 大小将被设为对应 CPU 的 SIMD 宽度；（3）执行期间不存在由数据访问引起的停顿。（提示：先分析图像中每一行的执行时间往往最为简便。）

*原页页脚：Page 40*

---

### Slide 41 · Practice Problem 10B：Mask Image 2 下的三款 CPU 性能排序

![Slide 41：Practice Problem 10B Mask Image 2 下的三款 CPU 性能排序](/assets/slides/written1/slide-41.jpg)

- **B.** 针对 **Mask Image 2**，请按性能从高到低对这三款机器进行排序，并给出你的理由（无需像 A 问那样进行详细的数值计算）。

*原页页脚：Page 41*

---

### Slide 42 · Practice Problem 11（背景）：Lagunita 处理器规格与待加速程序

![Slide 42：Practice Problem 11 Lagunita 处理器规格与待加速程序](/assets/slides/written1/slide-42.jpg)

**主题**：化身并行处理器架构师（Be a Parallel Processor Architect）

**PRACTICE PROBLEM 11**

你受雇于 Lagunita Processors, Inc.，负责组建公司的并行处理器设计团队。老板告诉你，你需负责设计公司首款共享地址空间多核处理器，该处理器将把公司最畅销的单核处理器多份集成到同一块芯片上。老板期望该项目在下方程序上实现**至少 $5\times$ 的加速比**。你**不被允许修改程序**，并假设：

- 每个 Lagunita 核心每时钟周期可完成 **1 次浮点运算**；
- 核心主频为 **1 GHz**，且每个核心配备一块采用 LRU 替换策略的 **1 MB 缓存**；
- 所有 Lagunita 处理器（无论是单核还是多核）均连接至一条 **100 GB/s** 的内存总线；
- 内存延迟被完美隐藏（Lagunita 处理器拥有极佳的预取器）。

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

*原页页脚：Page 42*

---

### Slide 43 · Practice Problem 11A & 11B：5× 加速比可行性与代码重构

![Slide 43：Practice Problem 11A 瓶颈回复与 11B 代码修改后加速比](/assets/slides/written1/slide-43.jpg)

- **A.** 你该如何回复老板的要求？你认为自己能够达成这一性能目标吗？如果**可以**，新的多核处理器应当包含多少个核心？如果**不行**，请解释原因。

- **B.** 你告诉老板，如果允许你对代码做几处修改，你就能凭借这套并行处理器设计交付好得多的加速比。你会如何修改代码以通过改善加速比来提升性能？（用简明文字描述新代码即可。）如果在第一问你的回答是 **NO**，那么现在需要多少个处理器核心即可达到 $5\times$ 加速比？如果在第一问你的回答是 **YES**，你此前提出的机器在新代码上预计能获得多大的加速比？（**注意**：我们不寻求通过将多次除法合并为一次来“偷懒优化”程序的答案。）

*原页页脚：Page 43*

---

### Slide 44 · Practice Problem 11C：32 核芯片的三项硬件升级抉择

![Slide 44：Practice Problem 11C 32 核处理器三选一硬件升级](/assets/slides/written1/slide-44.jpg)

- **C.** 假设次年 Lagunita Processors, Inc. 决定推出你的并行 CPU 设计的 **32 核版本**。除了增加核心数之外，老板还允许你从以下三项改进中选择一项进一步增强处理器：
  - 将每个处理器的缓存翻倍至 **2 MB**；
  - 将内存带宽提升 **50%**；
  - 为每个核心添加 **4 宽 SIMD 单元**，使每个核心每时钟周期可执行 4 次浮点运算。

  如果这三个选项的成本相同，针对你在 B 问中写出的代码（结合你在 Assignment 1 中学到的知识），你会向老板推荐哪一项？为什么？

*原页页脚：Page 44*

---

### Slide 45 · Practice Problem 12（背景）：SPMD 树搜索与一维线段二叉树

![Slide 45：Practice Problem 12 一维线段集合、二叉搜索树与 Node 结构体](/assets/slides/written1/slide-45.jpg)

**主题**：SPMD 树搜索（SPMD Tree Search）

**PRACTICE PROBLEM 12**

**注意：这道题颇具技巧性。如果你能答对本题，说明你真正理解了 SPMD 编程模型是如何映射到 SIMD 执行上的！**

下方示意图展示了一维空间中的一组线段，以及一棵将这些线段组织为层次结构的二叉树数据结构。树的叶节点（图中阴影圆角框）对应各条线段；每个内部树节点（图中白色圆角框）表示一个空间区间，用于包络其全部子节点所对应的线段。请注意**兄弟叶节点之间可以（并且确实会）相互重叠**。借助这一数据结构，无需将查询点与场景中的所有线段逐一比对，即可回答“包含指定点的最长线段是哪一条”。

**例如**：对于查询点 $p = 0.15$，答案是线段 5（位于节点 `N5`）；对于查询点 $p = 0.75$，答案是节点 `N11` 中的线段 11。

**原图结构说明**：
- **一维线段集合（Line segments in 1D，坐标轴范围 $[0.0, 1.0]$）**：
  - `N3`：$[0.0, 0.10]$，长度 $0.10$
  - `N5`：$[0.10, 0.25]$，长度 $0.15$
  - `N6`：$[0.20, 0.30]$，长度 $0.10$
  - `N7`：$[0.35, 0.40]$，长度 $0.05$
  - `N11`：$[0.50, 0.80]$，长度 $0.30$
  - `N12`：$[0.60, 0.80]$，长度 $0.20$
  - `N13`：$[0.70, 0.90]$，长度 $0.20$
  - `N14`：$[0.95, 1.0]$，长度 $0.05$
- **二叉搜索树（Binary Search Tree，每个节点标注 `节点编号` 与 `min / max` 区间）**：

```text
                           N0 [0.0 / 1.0]
                         /                \
               N1 [0.0 / 0.40]           N8 [0.50 / 1.0]
              /              \           /             \
       N2 [0.0 / 0.30]   N7 [0.35/0.40] N9 [0.50 / 0.90] N14 [0.95/1.0]
        /          \       (leaf)        /            \      (leaf)
  N3 [0.0/0.10]  N4 [0.10/0.30]    N10 [0.50/0.80]  N13 [0.70/0.90]
    (leaf)        /         \        /          \       (leaf)
           N5[0.10/0.25] N6[0.2/0.30] N11[0.50/0.80] N12[0.60/0.80]
             (leaf)        (leaf)        (leaf)         (leaf)
```

```cpp
struct Node {
    float min, max;        // if leaf: start/end of segment, else: bounds on all child segments.
    bool leaf;             // true if nodes is a leaf node
    int segment_id;        // segment id if this is a leaf
    Node* left, *right;    // child tree nodes
};
```

在接下来的两页中，我们为你提供两个计算相同功能的 ISPC 函数 `find_segment_1` 与 `find_segment_2`：它们都利用上面的树结构来查找包含给定查询点的最长线段 ID。

*原页页脚：Page 45*

---

### Slide 46 · Practice Problem 12（代码 1）：`find_segment_1` 源码

![Slide 46：Practice Problem 12 find_segment_1 源码](/assets/slides/written1/slide-46.jpg)

本页给出 `Node` 结构体定义与第一个 ISPC 树搜索实现 `find_segment_1`：

```cpp
struct Node {
    float min, max;        // if leaf: start/end of segment, else: bounds on all child segments.
    bool leaf;             // true if nodes is a leaf node
    int segment_id;        // segment id if this is a leaf
    Node* left, *right;    // child tree nodes
};

// -- computes segment id of the largest segment containing points[programIndex]
// -- root_node is the root of the search tree
// -- each program instance processes one query point
export void find_segment_1(uniform float* points, uniform int* results, uniform Node* root_node) {
    Stack<Node*> stack;
    Node* node;
    float max_extent = 0.0;

    // p is point this program instance is searching for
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
            // [S-hit]: mark this segment as ''best-so-far''
            results[programIndex] = node->segment_id;
            max_extent = node->max - node->min;
        }
    }
}
```

*（注：原代码中 `while(!stack.size() == 0)` 语义为 `while(stack.size() != 0)`。）*

*原页页脚：Page 46*

---

### Slide 47 · Practice Problem 12（代码 2）：`find_segment_2` 源码与执行步骤定义

![Slide 47：Practice Problem 12 find_segment_2 源码与执行步骤定义](/assets/slides/written1/slide-47.jpg)

本页给出第二个 ISPC 树搜索实现 `find_segment_2` 以及单实例执行轨迹的步骤定义：

```cpp
export void find_segment_2(uniform float* points, uniform int* results, uniform Node* root_node) {
    Stack<Node*> stack;
    Node* node;
    float max_extent = 0.0;

    // p is point this program instance is sarch for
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
                // [S-hit]: mark this segment as ''best-so-far''
                results[programIndex] = node->segment_id;
                max_extent = node->max - node->min;
            }
        }
    }
}
```

请先从研究 `find_segment_1` 开始。给定输入 $p = 0.1$，单个程序实例将执行以下步序：`(I-test,N0), (I-hit,N0), (I-test, N1), (I-hit, N1), (I-test, N2), (I-hit, N2), (S-test,N3), (S-hit, N3), (I-test, N4), (I-hit, N4), (S-test, N5), (S-hit, N5), (S-test, N6), (S-test,N7), (I-test, N8), (I-miss, N8)`。其中上述每一个“步骤”（step）表示抵达代码中的一个基本块（见代码注释）：

- `(I-test, Nx)` 表示针对内部节点 `x` 执行点与内部节点的包含测试；
- `(I-hit, Nx)` 表示当判定 $p$ 位于内部节点 `x` 内时，向下遍历至其子节点的逻辑；
- `(I-miss, Nx)` 表示当点不在节点 `x` 内时，跳转遍历至兄弟/祖先节点的逻辑；
- `(S-test, Nx)` 表示针对叶节点 `x` 所代表线段的点-线段包含与长度测试；
- `(S-hit, Nx)` 表示发现新的最长线段节点 `x` 时更新最优解的基本块。

**问题在下一页……**

*原页页脚：Page 47*

---

### Slide 48 · Practice Problem 12A & 12B：SIMD 遍历分化对比与昂贵 `[S-hit]` 抉择

![Slide 48：Practice Problem 12A 与 12B SIMD 分化对比及昂贵 S-hit 调用分析](/assets/slides/written1/slide-48.jpg)

- **A.** 确认你理解上述过程后，考虑由 4 个程序实例组成的 Gang 执行上述两个 ISPC 函数 `find_segment_1` 与 `find_segment_2` 时的行为。例如，你可以考察在如下数组上的执行情形：

```cpp
points = {0.15, 0.35, 0.75, 0.95}
```

请在 **SIMD 执行**的语境下，描述 `find_segment_1` 与 `find_segment_2` 所采用遍历策略的差异。你的描述应当特别指出 **`find_segment_1` 在哪些条件下会遭受分化**（Divergence）。（提示 1：你可以绘制一张 4 列表格，每一行代表整个 Gang 向前推进的一步，每一列展示各个程序实例的执行状态。提示 2：思考在**大型、严重不平衡树**的情况下哪一种方案更优，可能会有所帮助。）

- **B.** 考虑对代码做一处微小改动：一旦找到一条“当前最优”（best-so-far）线段（即进入 `[S-hit]` 分支内部），代码便会调用一个**极其昂贵的函数**。在此情况下应当优先选择哪一种实现？为什么？

*原页页脚：Page 48*
