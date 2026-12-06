本讲对应 Stanford CS149（Fall 2025）第 4 讲 **Parallelizing Code: The Programming Thought Process**（共 74 页幻灯片）。前半部分延续第 3 讲，围绕 Intel SPMD 编译器 ISPC 深入辨析**编程抽象**（Abstraction）与**底层实现**（Implementation）之间的界限，涵盖交错分配与分块分配对 SIMD 访存指令的影响、`foreach` 抽象的多种实现、跨实例归约原语以及更高级的数据并行模型；后半部分系统梳理编写与优化并行程序的完整思维过程——**问题分解**、**任务分配**、**编排**与**硬件映射**，结合 Amdahl 定律定量分析串行瓶颈，并以经典的**二维网格偏微分方程求解器**（2D-Grid PDE Solver）为完整案例，逐步演示依赖分析、红黑染色算法重构，以及**数据并行**与**共享地址空间**两种编程模型下的实现与锁/屏障同步调优。

---

## 一、ISPC 语义进阶：抽象与实现（Slides 01–27）

### Slide 01 · 并行计算第 4 讲：代码并行化与编程思维过程

![Slide 01：Stanford CS149 Fall 2025 第 4 讲封面——Parallelizing Code: The Programming Thought Process](/assets/slides/lec04/slide-01.jpg)

- **课程**：Parallel Computing（并行计算）—— Stanford CS149，2025 年秋季学期（Fall 2025）
- **讲次与主题**：第 4 讲（Lecture 4）——**代码并行化：编程思维过程**（Parallelizing Code: The Programming Thought Process）

### Slide 02 · 今日议题：编写与优化并行程序的案例研究

![Slide 02：今日议题提纲——ISPC 语义进阶与并行程序编写优化案例研究](/assets/slides/lec04/slide-02.jpg)

今日议题：编写与优化并行程序的案例研究（case study on writing and optimizing a parallel program）：

- **深入理解 ISPC 语义**（完成第 3 讲未尽内容）
  - 核心关注点：**编程抽象与底层实现**（abstraction vs. implementation）的区分。
- **编写与优化并行程序的思维过程案例研究**
  - 在两种编程模型下分别演示：
    - **数据并行**（data parallel）模型
    - **共享地址空间**（shared address space）模型

### Slide 03 · 上讲回顾：ISPC 中的 `sinx()` 示例与 SPMD 编程抽象

![Slide 03：C++ 主程序 main.cpp 调用 sinx.ispc 中的 ispc_sinx()，展示 SPMD 编程抽象](/assets/slides/lec04/slide-03.jpg)

左侧为 C++ 主程序（`main.cpp`），右侧为 ISPC 代码（`sinx.ispc`）：

```cpp
// C++ code: main.cpp
#include "sinx_ispc.h"

int main(int argc, void** argv) {
    int N = 1024;
    int terms = 5;
    float* x = new float[N];
    float* result = new float[N];

    // initialize x here
    // execute ISPC code
    ispc_sinx(N, terms, x, result);
    return 0;
}
```

```cpp
// ISPC code: sinx.ispc
export void ispc_sinx(
    uniform int N,
    uniform int terms,
    uniform float* x,
    uniform float* result)
{
    // assume N % programCount = 0
    for (uniform int i = 0; i < N; i += programCount)
    {
        int idx = i + programIndex;
        float value = x[idx];
        float numer = x[idx] * x[idx] * x[idx];
        uniform int denom = 6; // 3!
        uniform int sign = -1;
        for (uniform int j = 1; j <= terms; j++)
        {
            value += sign * numer / denom;
            numer *= x[idx] * x[idx];
            denom *= (2 * j + 2) * (2 * j + 3);
            sign *= -1;
        }
        result[idx] = value;
    }
}
```

**SPMD 编程抽象**（SPMD programming abstraction）：

- 调用 ISPC 函数会派生出一个由 ISPC **程序实例**（program instances）组成的 **Gang**（实例组）；
- 所有程序实例**并发执行**同一份 ISPC 代码；
- 每个程序实例各自拥有一份独立的局部变量副本（即代码中蓝色高亮的 `varying` 变量；稍后会详细说明 `uniform` 的含义）；
- 当函数返回时，所有程序实例均已执行完成。

### Slide 04 · 在 ISPC 中调用 `sinx()` 的控制流示意

![Slide 04：main() 串行执行调用 ispc_sinx() 时派生 0 至 7 共 8 个并行实例、返回后恢复串行执行的控制流图](/assets/slides/lec04/slide-04.jpg)

左侧展示 C++ 代码 `main.cpp`（红色方框标出调用点 `ispc_sinx(N, terms, x, result);`），右侧控制流图以 `programCount = 8` 为例刻画了整个程序的逻辑执行过程：

1. **串行执行**（C 代码）：程序在 `main()` 中沿单一控制流顺序运行；
2. **调用 `ispc_sinx()`**：进入红色框标注的并行执行区，开始并发执行 `programCount` 个（图中编号 `0` 到 `7` 共 8 个）`ispc_sinx()` 程序实例（ISPC 代码）；
3. **`ispc_sinx()` 返回**：所有 ISPC 程序实例执行完毕并汇合，恢复单线程串行执行；
4. **串行执行**（C 代码）：回到 `main()` 继续执行后续代码直至返回。

**SPMD 编程抽象核心要点**：

- 调用 ISPC 函数会派生出一个由 ISPC 程序实例组成的 Gang；
- 所有实例并发执行 ISPC 代码；
- 每个实例拥有各自独立的局部变量副本；
- 函数返回时，所有实例均已完成；
- 本页图示中 `programCount = 8`。

### Slide 05 · `sinx()` 的交错分配与 ISPC 核心语言关键字

![Slide 05：sinx() 的交错分配代码以及 programCount、programIndex、uniform 三个核心关键字的定义](/assets/slides/lec04/slide-05.jpg)

本页代码与 Slide 03 相同，展示了将数组元素按**交错分配**（“Interleaved” assignment）方式指派给各个程序实例的写法（通过 `i += programCount` 与 `int idx = i + programIndex;` 实现），并正式给出三个 ISPC 核心语言关键字的语义：

- `programCount`：当前 Gang 中同时执行的程序实例数量（这是一个 `uniform` 值）。
- `programIndex`：当前程序实例在 Gang 中的编号（这是一个非 uniform 值，即 `varying` 值，范围为 `0` 到 `programCount - 1`）。
- `uniform`：一种类型修饰符，表示所有程序实例在该变量上都持有完全相同的值。**使用 `uniform` 纯粹是为了性能优化，并非保证程序正确性所必需。**

### Slide 06 · 交错分配：程序实例与循环迭代的映射图解

![Slide 06：programCount = 8 时交错分配模式下各程序实例映射到输出数组 results 元素 0 至 23 的示意图](/assets/slides/lec04/slide-06.jpg)

图示展示了当 Gang 包含 8 个程序实例（`programCount = 8`）时，交错分配如何将输出数组 `results` 的元素（索引 `0` 到 `23`）分配给各个程序实例：

- **Instance 0**（`programIndex = 0`，红色箭头）：处理输出数组索引 `0, 8, 16, ...`；
- **Instance 1**（`programIndex = 1`，绿色箭头）：处理输出数组索引 `1, 9, 17, ...`；
- **Instance 2**（`programIndex = 2`，黄色箭头）：处理输出数组索引 `2, 10, 18, ...`；
- **Instance 3**（`programIndex = 3`，蓝色箭头）：处理输出数组索引 `3, 11, 19, ...`；
- 依此类推，**Instance 4** 至 **Instance 7**（`programIndex = 4..7`）以步长 8 交错处理其余元素（例如 Instance 7 处理 `7, 15, 23, ...`）。

这种分配方式的核心特征是：在同一轮循环迭代中，Gang 内 8 个实例所访问的数组索引在内存中**紧密连续**。

### Slide 07 · ISPC 如何利用 SIMD 指令实现 Gang 抽象

![Slide 07：ISPC 编译器将 SPMD Gang 抽象编译为包含硬件 SIMD 指令的目标文件（.o）并与 C++ 代码链接](/assets/slides/lec04/slide-07.jpg)

本页明确区分了 ISPC 的**抽象层**与**实现层**（标题特别对 *implements* 加了下划线强调）：

- **SPMD 编程抽象**（程序员的心智模型）：
  - 调用 ISPC 函数会派生出一个由 ISPC 程序实例组成的 Gang；
  - 所有实例同时执行 ISPC 代码；
  - 函数返回时，所有实例均已完成。
- **ISPC 编译器生成的 SIMD 实现**（底层真实执行机制）：
  - 一个 Gang 中的实例数量等于底层硬件的 **SIMD 宽度**（或是 SIMD 宽度的小整数倍）；
  - ISPC 编译器将 `.ispc` 代码编译为一个包含 **SIMD 向量指令**的 C++ 函数二进制目标文件（`.o`）；
  - C++ 主程序（`main.cpp`）像链接普通目标文件一样链接该 `.o` 文件即可调用。

右侧控制流图与 Slide 04 一致，提醒读者：看似 8 条并发指令流的红色区域，在硬件上实际上是由单核 CPU 中的单条 SIMD 指令流同步驱动的。

### Slide 08 · ISPC 中的 `sinx()` 版本 2：分块分配

![Slide 08：采用分块分配（Blocked assignment）编写的 ispc_sinx_v2() 及其 C++ 调用代码](/assets/slides/lec04/slide-08.jpg)

本页展示了将数组元素按**分块分配**（“Blocked” assignment）方式指派给各个程序实例的 `ispc_sinx_v2()`：

```cpp
// C++ code: main.cpp
#include "sinx_ispc.h"

int main(int argc, void** argv) {
    int N = 1024;
    int terms = 5;
    float* x = new float[N];
    float* result = new float[N];

    // initialize x here
    // execute ISPC code
    ispc_sinx_v2(N, terms, x, result);
    return 0;
}
```

```cpp
// ISPC code: sinx.ispc
export void ispc_sinx_v2(
    uniform int N,
    uniform int terms,
    uniform float* x,
    uniform float* result)
{
    // assume N % programCount = 0
    uniform int count = N / programCount;
    int start = programIndex * count;
    for (uniform int i = 0; i < count; i++)
    {
        int idx = start + i;
        float value = x[idx];
        float numer = x[idx] * x[idx] * x[idx];
        uniform int denom = 6; // 3!
        uniform int sign = -1;
        for (uniform int j = 1; j <= terms; j++)
        {
            value += sign * numer / denom;
            numer *= x[idx] * x[idx];
            denom *= (j + 3) * (j + 4);
            sign *= -1;
        }
        result[idx] = value;
    }
}
```

> **勘误注记**：原幻灯片代码第 246 行写作 `denom *= (j+3) * (j+4);`，系原片笔误（正确泰勒级数阶乘递推应同 Slide 03 写作 `(2*j+2) * (2*j+3)`）；此页关注重点在于外层循环的分块索引方式 `start = programIndex * count` 与 `idx = start + i`。

### Slide 09 · 分块分配：程序实例与循环迭代的映射图解

![Slide 09：programCount = 8、数组长度 24 时，分块分配模式下各实例连续处理 3 个相邻元素的映射图](/assets/slides/lec04/slide-09.jpg)

图示以输出数组 `results` 的 `24` 个元素（索引 `0` 到 `23`）和 `programCount = 8`（故 `count = 24 / 8 = 3`）为例，展示分块分配（Blocked assignment）的映射方式：

- **Instance 0**（`programIndex = 0`，红色箭头）：负责连续元素 `0, 1, 2`；
- **Instance 1**（`programIndex = 1`，绿色箭头）：负责连续元素 `3, 4, 5`；
- **Instance 2**（`programIndex = 2`，黄色箭头）：负责连续元素 `6, 7, 8`；
- **Instance 3**（`programIndex = 3`，蓝色箭头）：负责连续元素 `9, 10, 11`；
- 依此类推，Instance 4 至 Instance 7 分别负责 `12..14`、`15..17`、`18..20`、`21..23`。

单看某一个实例，它处理的是连续数据块；但在 SIMD 同步执行视角下，同一时刻 8 个实例访问的地址却相隔 `count` 个元素。

### Slide 10 · 执行调度分析：交错分配与高效向量加载

![Slide 10：交错分配的时间调度表——每个时间步 8 个实例访问内存连续元素，单条 vmovaps 即可完成加载](/assets/slides/lec04/slide-10.jpg)

本页按时间轴（`time`，纵轴自上而下为循环轮次 `i=0, 1, 2, 3`）展开 Gang 内 8 个程序实例（`programCount = 8`，注：原片副标题误写为 “Gang contains four instances: programCount = 8”，实际图中共 8 个实例）在交错分配下的访问序列：

| 时间步 | Instance 0 | Instance 1 | Instance 2 | Instance 3 | Instance 4 | Instance 5 | Instance 6 | Instance 7 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `i=0`（红框高亮） | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| `i=1` | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
| `i=2` | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
| `i=3` | 24 | 25 | 26 | 27 | 28 | 29 | 30 | 31 |

对应核心代码片段：

```cpp
// assumes N % programCount = 0
for (uniform int i = 0; i < N; i += programCount)
{
    int idx = i + programIndex;
    float value = x[idx];
    ...
}
```

**底层 SIMD 实现优势**：

- 如图中第 `i=0` 行的红色方框所示，所有 8 个程序实例在同一时刻访问的元素（`x[0]` 到 `x[7]`）在内存中**完全连续**；
- 因此，编译器只需发射**单条打包向量加载指令**（packed vector load，例如 x86 AVX 的 `vmovaps`），即可一次性高效地为全部 8 个程序实例完成 `float value = x[idx];` 的加载操作。
- 脚注 `*`：参见 Intel AVX 内建函数 `_mm256_load_ps()`。

### Slide 11 · 执行调度分析：分块分配与高代价 Gather 指令

![Slide 11：分块分配的时间调度表——每个时间步 8 个实例跨步访问非连续内存，必须使用开销高昂的 vgatherdps 指令](/assets/slides/lec04/slide-11.jpg)

与 Slide 10 形成鲜明对照，本页展示分块分配在 `count = 8`（即 `N = 64`）、`programCount = 8` 时的时间调度表（原片副标题同样保留了 “Gang contains four instances: programCount = 8” 的笔误）：

| 时间步 | Instance 0 | Instance 1 | Instance 2 | Instance 3 | Instance 4 | Instance 5 | Instance 6 | Instance 7 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `i=0`（红框高亮） | 0 | 8 | 16 | 24 | 32 | 40 | 48 | 56 |
| `i=1` | 1 | 9 | 17 | 25 | 33 | 41 | 49 | 57 |
| `i=2` | 2 | 10 | 18 | 26 | 34 | 42 | 50 | 58 |
| `i=3` | 3 | 11 | 19 | 27 | 35 | 43 | 51 | 59 |

对应核心代码片段：

```cpp
uniform int count = N / programCount;
int start = programIndex * count;
for (uniform int i = 0; i < count; i++) {
    int idx = start + i;
    float value = x[idx];
    ...
}
```

**底层 SIMD 实现代价**：

- 如红框所示，在执行 `float value = x[idx];` 时，8 个程序实例在同一时刻触及内存中 **8 个不连续的位置**（`0, 8, 16, 24, 32, 40, 48, 56`）；
- 编译器不得不生成 **Gather（聚集加载）指令**（例如 `vgatherdps`）来实现这一访存操作；Gather 是一种**更复杂、开销显著更高**的 SIMD 指令（需要多次缓存行访问与地址拼接）。
- 脚注 `*`：参见 Intel AVX2 内建函数 `_mm256_i32gather_ps()`。

### Slide 12 · 使用 `foreach` 提升抽象层级

![Slide 12：使用 ISPC 的 foreach 关键字重写 sinx()，将迭代到实例的分配职责移交给编译器](/assets/slides/lec04/slide-12.jpg)

与其让程序员手动在交错分配与分块分配之间编写底层索引逻辑，不如通过 ISPC 的核心语言结构 `foreach` 提高抽象层级：

```cpp
// C++ code: main.cpp
#include "sinx_ispc.h"
int N = 1024;
int terms = 5;
float* x = new float[N];
float* result = new float[N];

// initialize x here
// execute ISPC code
sinx(N, terms, x, result);
```

```cpp
// ISPC code: sinx.ispc
export void ispc_sinx(
    uniform int N,
    uniform int terms,
    uniform float* x,
    uniform float* result)
{
    foreach (i = 0 ... N)
    {
        float value = x[i];
        float numer = x[i] * x[i] * x[i];
        uniform int denom = 6; // 3!
        uniform int sign = -1;
        for (uniform int j = 1; j <= terms; j++)
        {
            value += sign * numer / denom;
            numer *= x[i] * x[i];
            denom *= (2 * j + 2) * (2 * j + 3);
            sign *= -1;
        }
        result[i] = value;
    }
}
```

**`foreach`：ISPC 的核心语言结构**：

- `foreach` 用于声明**并行循环迭代**（parallel loop iterations）；
  - 程序员表达的语义是：“这些迭代是**整个 Gang**（而不是单个实例各自）必须共同完成的全部工作。”
- **ISPC 的具体实现**负责将这些迭代合理地分配给 Gang 中的各个程序实例。

### Slide 13 · `foreach` 抽象有哪些可能的实现方式？

![Slide 13：同一段 foreach 抽象代码可对应 4 种完全合法的底层实现——单实例串行、交错静态分配、分块静态分配、原子动态分配](/assets/slides/lec04/slide-13.jpg)

给定同一段使用 `foreach` 抽象编写的代码：

```cpp
// Code written using foreach abstraction:
foreach (i = 0 ... N)
{
    // do work for iteration i here...
}
```

只要满足 `foreach` 的语义契约，底层系统完全可以采用以下 **4 种不同的实现方案**：

**实现 1：由 0 号程序实例执行全部迭代**（完全合法但无并行加速）：

```cpp
// Implementation 1: program instance 0 executes all iterations
if (programCount == 0) { // 注：原片笔误，语义应为 programIndex == 0
    for (int i = 0; i < N; i++) {
        // do work for iteration i here...
    }
}
```

**实现 2：将迭代交错分配到各个程序实例**（ISPC 针对 SIMD 的典型高效实现）：

```cpp
// Implementation 2: interleave iterations onto program instances
// assume N % programCount = 0
for (uniform int loop_i = 0; loop_i < N; loop_i += programCount)
{
    int i = loop_i + programIndex;
    // do work for iteration i here...
}
```

**实现 3：将迭代分块分配到各个程序实例**：

```cpp
// Implementation 3: block iterations onto program instances
// assume N % programCount = 0
uniform int count = N / programCount;
int start = programIndex * count;
for (uniform int loop_i = 0; loop_i < count; loop_i++)
{
    int i = start + loop_i;
    // do work for iteration i here...
}
```

**实现 4：将迭代动态分配给各个程序实例**（基于共享计数器与原子加操作）：

```cpp
// Implementation 4: dynamic assignment of iterations to instances
uniform int nextIter;
if (programCount == 0) // 注：原片笔误，语义应为 programIndex == 0
    nextIter = 0;

int i = atomic_add_local(&nextIter, 1);
while (i < N) {
    // do work for iteration i here...
    i = atomic_add_local(&nextIter, 1);
}
```

这正是“抽象允许多种合法实现”的绝佳范例：程序员只声明并行迭代集合，由编译器或运行时根据目标架构特性选择最佳实现。

### Slide 14 · 面向“迭代”而非“并行执行”的思维方式

![Slide 14：借助 foreach，程序员在许多简单场景下几乎可以像写串行程序一样编写并行代码](/assets/slides/lec04/slide-14.jpg)

在许多简单场景下，使用 `foreach` 使程序员几乎可以**像编写串行程序一样**来表达自己的并行逻辑，只需思考每次迭代对单个元素要做什么，而无需显式操心底层并行执行细节：

```cpp
export void ispc_function(
    uniform int N,
    uniform float* x,
    uniform float* y)
{
    foreach (i = 0 ... N)
    {
        float val = x[i]; // 注：原片此处误印为大写 x[I]
        float result;
        // do work here to compute
        // result from val
        y[i] = result;
    }
}
```

### Slide 15 · 代码阅读练习 1：这段 ISPC 程序做什么？

![Slide 15：absolute_repeat() 示例代码，展示每次迭代写入互不重叠的相邻输出元素](/assets/slides/lec04/slide-15.jpg)

思考：下面这段程序的作用是什么？

```cpp
// ISPC code:
export void absolute_repeat(
    uniform int N,
    uniform float* x,
    uniform float* y)
{
    foreach (i = 0 ... N)
    {
        if (x[i] < 0)
            y[2 * i] = -x[i];
        else
            y[2 * i] = x[i];
        y[2 * i + 1] = y[2 * i];
    }
}
```

```cpp
// main C++ code:
const int N = 1024;
float* x = new float[N / 2];
float* y = new float[N];

// initialize N/2 elements of x here
// call ISPC function
absolute_repeat(N / 2, x, y);
```

- **解析**：该 ISPC 程序计算输入数组 `x` 中每个元素的绝对值，并将其在输出数组 `y` 中**连续重复写入两次**（`y[2*i]` 和 `y[2*i+1]`）。
- 由于不同的迭代 `i` 写入的目标内存地址完全互不相交，无论 `foreach` 以何种顺序或方式并行调度，程序结果都是**完全确定且正确的**。

### Slide 16 · 代码阅读练习 2：存在写入冲突的未定义行为

![Slide 16：shift_negative() 示例代码，不同迭代可能写入同一内存位置导致输出未定义](/assets/slides/lec04/slide-16.jpg)

思考：下面这段程序的作用又是什么？

```cpp
// ISPC code:
export void shift_negative(
    uniform int N,
    uniform float* x,
    uniform float* y)
{
    foreach (i = 0 ... N)
    {
        if (i >= 1 && x[i] < 0)
            y[i - 1] = x[i];
        else
            y[i] = x[i];
    }
}
```

```cpp
// main C++ code:
const int N = 1024;
float* x = new float[N];
float* y = new float[N];

// initialize N elements of x
// call ISPC function
shift_negative(N, x, y);
```

- **结论**：**该程序的输出是未定义的（undefined）！**
- **原因**：循环体的多个不同迭代**可能同时向同一个内存地址执行写操作**。例如，当 `x[k] >= 0` 且 `x[k+1] < 0` 时，迭代 `k` 会写入 `y[k]`，而迭代 `k+1` 也会写入 `y[(k+1)-1]` 即 `y[k]`。由于 `foreach` 不保证迭代之间的执行次序，最终结果取决于具体调度，形成数据竞争。

### Slide 17 · 计算数组所有元素之和的两种错误写法

![Slide 17：展示 sum_incorrect_1 与 sum_incorrect_2 两个编译期类型错误，剖析 uniform 与 varying 类型的严格语义](/assets/slides/lec04/slide-17.jpg)

本页对比两段试图对数组元素求和的错误 ISPC 代码，它们都会触发**编译期类型错误**（compile-time type error）：

**错误写法 1（左侧）**：这段程序错在哪里？

```cpp
export uniform float sum_incorrect_1(
    uniform int N,
    uniform float* x)
{
    float sum = 0.0f;
    foreach (i = 0 ... N)
    {
        sum += x[i];
    }
    return sum;
}
```

- `sum` 的类型是 `float`（即 `varying float`，每个程序实例各自持有一个不同的变量副本）；
- 调用方的 C 代码期望接收**唯一一个** `float` 类型的返回值（函数签名为 `export uniform float`），无法将多个实例的多个变量副本直接返回给 C 代码；
- **结果**：**编译期类型错误**（compile-time type error）。

**错误写法 2（右侧）**：这段程序错在哪里？

```cpp
export uniform float sum_incorrect_2(
    uniform int N,
    uniform float* x)
{
    uniform float sum = 0.0f;
    foreach (i = 0 ... N)
    {
        sum += x[i];
    }
    return sum;
}
```

- `sum` 的类型是 `uniform float`（所有程序实例共享唯一一份变量副本）；
- 而在 `foreach` 循环中，每个程序实例访问到的 `x[i]` 都是**不同的值**（`varying` 类型）；
- 那么把多个不同值加进同一个 `uniform` 变量 `sum` 时，究竟应该写入哪个实例的值？这违反了 `uniform` 的语义约束；
- **结果**：**编译期类型错误**（compile-time type error）。

### Slide 18 · 正确计算数组元素之和：`reduce_add()` 与底层 AVX 等价实现

![Slide 18：正确的 sum_array() ISPC 实现（私有局部和 + reduce_add 跨实例归约）及其等价的 C + AVX 内建函数实现](/assets/slides/lec04/slide-18.jpg)

左侧为正确的 ISPC 实现：

```cpp
export uniform float sum_array(
    uniform int N,
    uniform float* x)
{
    uniform float sum;
    float partial = 0.0f;
    foreach (i = 0 ... N)
    {
        partial += x[i];
    }
    // reduce_add() is part of ISPC's cross
    // program instance standard library
    sum = reduce_add(partial);
    return sum;
}
```

**工作原理说明**：

- 每个程序实例在 `foreach` 中各自向私有的 `varying` 变量 `partial` 累加**部分和**（完全无需跨实例通信）；
- 循环结束后，通过 ISPC 标准库提供的跨程序实例通信原语 `reduce_add()` 将所有实例的部分和汇总相加；其结果对 Gang 中的所有程序实例完全一致，因此 `reduce_add()` 返回一个 `uniform float` 值。

**底层硬件执行对照**：左侧 ISPC 代码的实际执行方式与下面这段使用 AVX 内建函数（intrinsics）手写的 C 代码高度相似：

```cpp
float sum_summary_AVX(int N, float* x) {
    float tmp[8]; // assume 16-byte alignment (注：AVX 256-bit 实际需 32 字节对齐)
    __mm256 partial = _mm256_broadcast_ss(0.0f);
    for (int i = 0; i < N; i += 8)
        partial = _mm256_add_ps(partial, _mm256_load_ps(&x[i]));
    _mm256_store_ps(tmp, partial);
    float sum = 0.f;
    for (int i = 0; i < 8; i++)
        sum += tmp[i];
    return sum;
}
```

- **自测题（`*`）**：如果你能彻底理解为什么右侧这段 AVX 代码准确实现了左侧 ISPC Gang 抽象的语义（即 8 条 SIMD 通道各自并行维护一个局部累加器，最后将 8 个通道水平相加），那么说明你已经很好地掌握了 ISPC。

### Slide 19 · ISPC 的跨程序实例通信原语

![Slide 19：ISPC 标准库中的四个跨程序实例原语——reduce_add、reduce_min、broadcast 与 rotate](/assets/slides/lec04/slide-19.jpg)

ISPC 标准库提供了一组跨程序实例（cross program instance）操作原语，用于在 Gang 内部不同程序实例之间交换或聚合数据：

- **计算 Gang 内所有程序实例某变量值的总和**：
  ```cpp
  uniform int64 reduce_add(int32 x);
  ```
- **计算 Gang 内所有程序实例某变量值的最小值**：
  ```cpp
  uniform int32 reduce_min(int32 a);
  ```
- **将单个指定实例（`index`）的值广播给 Gang 中的所有实例**：
  ```cpp
  int32 broadcast(int32 value, uniform int index);
  ```
- **对所有实例 $i$，将实例 $i$ 的值传递给实例 $(i + \text{offset}) \bmod \text{programCount}$**：
  ```cpp
  int32 rotate(int32 value, uniform int offset);
  ```

### Slide 20 · ISPC 总结：编程抽象与底层实现的辩证关系

![Slide 20：总结 ISPC 的 SPMD 编程抽象、SIMD 向量指令实现以及 uniform 变量带来的语义渗透](/assets/slides/lec04/slide-20.jpg)

- **SPMD 编程模型（Single Program, Multiple Data，单程序多数据）**：
  - 程序员的**思维方式**：运行一个 Gang 就如同派生出 `programCount` 条逻辑指令流（每条流持有各自不同的 `programIndex` 值）；
  - 这是**编程抽象**（programming abstraction）；
  - 程序逻辑完全围绕这一抽象来编写。
- **SIMD 底层实现（Single Instruction, Multiple Data，单指令多数据）**：
  - ISPC 编译器会发射硬件向量指令（如 x86 AVX2、ARM NEON）来执行整个 ISPC Gang 的计算逻辑；
  - ISPC 编译器自动负责将条件控制流（如 `if/else`）映射到向量指令上（通过对向量通道施加掩码 masking，正如大家在 Assignment 1 中手动完成的那样）。
- **ISPC 语义的微妙之处**：
  - SPMD 抽象再加上 `uniform` 类型修饰符，使得一部分**底层实现细节得以穿透抽象层显露出来**（peek through abstraction a bit），这也是其既能获得极致性能又略显微妙的原因。

### Slide 21 · SPMD 编程模型总览

![Slide 21：SPMD 编程模型执行流程图——单线程控制流调用 SPMD 函数后分叉为多条并行逻辑控制流，返回时重新汇合](/assets/slides/lec04/slide-21.jpg)

- **SPMD** = **单程序多数据**（single program, multiple data）。
- **核心模式**：定义**一个函数**，并在不同输入参数（或不同实例编号）上并发运行该函数的**多个实例**。
- **图示执行流程**：
  1. **单一控制线程**（Single thread of control）顺序执行；
  2. **调用 SPMD 函数**（Call SPMD function）；
  3. **SPMD 并行执行区**：虚线框内展开为多条并行的向下箭头，代表同一函数的多个实例并发执行（即多条逻辑控制线程，multiple logical threads of control）；
  4. **SPMD 函数返回**（SPMD function returns）；
  5. **恢复单一控制线程**（Resume single thread of control）。

### Slide 22 · ISPC 的多核抽象：Tasks（任务）

![Slide 22：说明 ISPC Gang 仅利用单个 CPU 核心内的 SIMD 单元，而多核并行需借助 ISPC task 抽象](/assets/slides/lec04/slide-22.jpg)

- ISPC 的 **Gang 抽象**底层是通过运行在**单个 x86 CPU 核心上的单条线程内的 SIMD 指令**实现的；
- 因此，前面所有幻灯片展示的 ISPC 代码，在斯坦福的 4 核 `myth` 机器上运行时，都**仅仅用到了 4 个核心中的 1 个核心**；
- 为了实现**多核并行执行**（multi-core execution），ISPC 提供了另一层抽象——**任务**（task，通过 `launch` 关键字启动）。关于它的具体用法，同学们将在完成 Assignment 1 的过程中进一步研读实践。

### Slide 23 · 思考并行操作数据：ISPC 的低层级定位

![Slide 23：剖析 ISPC 既可通过 foreach 提供近似串行的表达体验，又因暴露 programIndex 与 programCount 而保持低层级控制力](/assets/slides/lec04/slide-23.jpg)

- 在许多简单场景下，使用 ISPC 的 `foreach` 可以让程序员几乎像编写串行程序一样表达并行计算：
  - 几乎可以把代码直观地解释为：“**独立地，对输入数组中的每一个元素……执行如下操作……**”
- **例外情况**（超出纯独立逐元素抽象之处）：
  - `uniform` 变量；
  - 跨实例操作（标准库中的原语，例如 `reduce_add`，原片写作 `reduceAdd`）。
- **然而 ISPC 本质上是一门低层级编程语言**：由于它向程序员暴露了 `programIndex` 和 `programCount`，程序员能够精确指定每个程序实例执行什么工作、访问哪些数据：
  - 这样做的风险是：程序员可能写出**输出未定义**的程序；
  - 也可能写出**仅在特定 `programCount` 取值下才正确**的程序。

右侧代码再次展示了简洁的 `foreach` 模板：

```cpp
export void ispc_function(
    uniform int N,
    uniform float* x,
    uniform float* y)
{
    foreach (i = 0 ... N)
    {
        float val = x[i];
        float result;
        // do work here to compute
        // result from val
        y[i] = result;
    }
}
```

### Slide 24 · 低层级能力的回报：表达高度精巧的实例协作

![Slide 24：vec8product() 代码示例，利用 shift() 在 log2(8) = 3 步内完成 8 元素并行树形求积](/assets/slides/lec04/slide-24.jpg)

正因为 ISPC 暴露了 `programIndex` 与跨实例移位原语，程序员也能够表达**非常高级的实例间协作**。下面是一个在 $\lg(8) = 3$ 步内计算长度为 8 的数组所有元素乘积的树形归约程序：

```cpp
// compute the product of all eight elements in the
// input array. Assumes the gang size is 8.
export void vec8product(
    uniform float* x,
    uniform float* result)
{
    float val1 = x[programIndex];
    float val2 = shift(val1, 1);

    if (programIndex % 2 == 0)
        val1 = val1 * val2;

    val2 = shift(val1, 2);
    if (programIndex % 4 == 0)
        val1 = val1 * val2;
    } // 注：原片此处多出一个孤立的右花括号，且上行缺少对应左花括号

    val2 = shift(val1, 4);
    if (programIndex % 8 == 0) {
        *result = val1 * val2;
    }
}
```

- **算法解析**：该代码硬性假设 Gang 大小为 8（即仅对 `programCount == 8` 正确）。第 1 步相邻元素两两配对相乘（偏移量 1，保留在偶数索引实例 `0, 2, 4, 6`）；第 2 步跨距 2 配对相乘（保留在索引 `0, 4`）；第 3 步跨距 4 相乘，由 0 号实例将 8 个元素的总乘积写入 `*result`。

### Slide 25 · 思维实验：如果 ISPC 不追求做低层级语言呢？

![Slide 25：假设语言隐藏 programIndex 与 programCount，仅保留 foreach 后不再需要 uniform 关键字](/assets/slides/lec04/slide-25.jpg)

- **设想案例**：修改语言设计，**完全禁止访问 `programIndex` 和 `programCount`**；
- 要求程序员只能使用 `foreach` 表达并行性；
- 这样一来，程序员几乎完全不需要考虑“程序实例”的概念：
  - **`foreach` 之外的所有变量与逻辑必然都是 `uniform` 的。为什么？**
  - 因为没有 `programIndex` 就无法在 `foreach` 外部区分不同实例，所有代码自然表现得如同单一标量控制流，因此代码签名中也不再需要显式写 `uniform` 修饰符：

```cpp
export void ispc_function(
    int N,
    float* x,
    float* y)
{
    int twoN = 2 * N;
    foreach (i = 0 ... twoN)
    {
        float val = x[i];
        float result;
        // do work here to compute
        // result from val
        y[i] = result;
    }
}
```

### Slide 26 · 另一种更高层级的抽象：集合操作与 `map`

![Slide 26：取消显式循环与数组索引，基于 Collection 的 map() 抽象及 Python NumPy 示例](/assets/slides/lec04/slide-26.jpg)

我们甚至可以进一步提高抽象层级：

- **干脆连数组索引都不允许！**
- 针对一个**集合**（collection）数据结构中的每一个元素，自动调用一次指定的计算函数；
- 程序员**不写任何循环**，也**不执行任何显式数据索引**；
- 这种编程模型对熟悉 **NumPy**、**PyTorch** 等框架的开发者来说是不是非常眼熟？
- 后续课程还会深入展开这类数据并行模型。

概念伪代码（上方）：

```cpp
float doWork(float x) {
    // do work here to compute
    // result from x
}

Collection x; // data structure of N
// invoke doWork for all elements of x,
// placing results in collection y
Collection y = map(doWork, x, y);
```

Python NumPy 对应实例（下方）：

```python
import numpy as np

def addOne(i):
    return i + 1

mapAddOne = np.vectorize(addOne)
X = np.arange(15)         # create numPy array [0, 1, 2, 3, ...]
Y = np.arange(15)         # create numPy array [0, 1, 2, 3, ...]
Z = X + Y                 # Z = [0, 2, 4, 6, ...]
Zplus1 = mapAddOne(Z)     # Zplus1 = [1, 3, 5, 7, ...]
```

### Slide 27 · 第一部分小结：抽象与实现

![Slide 27：本节总结——编程模型提供允许不同合法实现的抽象，贯穿全课程的核心思维是抽象与实现的分离](/assets/slides/lec04/slide-27.jpg)

- **编程模型**（Programming models）提供了一种思考如何组织并行程序的方式；
- 它们提供的**抽象**允许存在**多种合法的底层实现**；
- 在本课程接下来的全部学习中，希望你始终保持一种核心思维习惯：**时刻区分“抽象”与“实现”**（abstraction vs. implementation）。

---

## 二、并行程序设计思维过程与 Amdahl 定律（Slides 28–44）

### Slide 28 · 章节过渡：编写与优化并行程序的思维过程

![Slide 28：第二部分章节标题页——Thought process of writing and optimizing a parallel program](/assets/slides/lec04/slide-28.jpg)

从本页开始，课程正式进入核心主题：**编写与优化并行程序的思维过程**（Thought process of writing and optimizing a parallel program）。

### Slide 29 · 构建并行程序的基本步骤与加速比定义

![Slide 29：构建并行程序的三步思维流程与固定计算量下的加速比 Speedup(P) 定义公式](/assets/slides/lec04/slide-29.jpg)

- **你的思维过程**（Your thought process）：
  1. **识别可以并行执行的工作**（Identify work that can be performed in parallel）；
  2. **划分工作**，以及与这些工作相关联的数据（Partition work and also data associated with the work）；
  3. **管理数据访问、通信与同步**（Manage data access, communication, and synchronization）。
- **最常见的优化目标是最大化加速比**（maximizing speedup `*`）。对于**固定的计算任务**（For a fixed computation）：

$$
\text{Speedup}(P\text{ processors}) = \frac{\text{Time}(1\text{ processor})}{\text{Time}(P\text{ processors})}
$$

- **脚注 `*`**：其他常见目标还包括实现更高的效率（成本、芯片面积、功耗等），或是求解规模大到单台机器无法容纳的超大问题。

### Slide 30 · 并行程序构建的四阶段流水线模型

![Slide 30：改编自 Culler, Singh, and Gupta 的并行程序四阶段流程图——分解、分配、编排与硬件资源映射](/assets/slides/lec04/slide-30.jpg)

本页以经典教材（Culler, Singh, and Gupta）中的框架为基础，用自上而下的五层架构图刻画了从“待解问题”到“并行机器执行”的**四个核心阶段**：

1. **待解问题**（Problem to solve） $\xrightarrow{\text{分解 Decomposition}}$ **子问题**（Subproblems，又称“任务 tasks”或“待办工作 work to do”，图中画作大小不一的圆角矩形块）；
2. **子问题** $\xrightarrow{\text{分配 Assignment (to threads, tasks, instances, etc)}}$ **并行线程**（Parallel Threads `**`，又称“工作单元 workers”，图中为 8 个虚线方框）；
3. **并行线程** $\xrightarrow{\text{编排 Orchestration}}$ **并行程序**（Parallel program，即相互通信的线程集合，图中各工作单元之间加上了表示通信与同步依赖的双向/单向箭头）；
4. **并行程序** $\xrightarrow{\text{硬件资源映射 Assignment to hardware resources}}$ **在并行机器上执行**（Execution on parallel machine，图中为 4 个多核/SIMD 处理器核心图标）。

- **关键洞察**：上述四个阶段的职责，既可以由**程序员**承担，也可以由**系统**（编译器、运行时系统、硬件）承担，或者由**两者共同分担**！
- **脚注 `**`**：之所以写作 “Parallel Threads”，仅仅是因为“我必须选定一个术语来指代执行单元”（I had to pick a term）。
- **出处标注**：改编自 Culler, Singh, and Gupta（*Parallel Computer Architecture: A Hardware/Software Approach*）。

### Slide 31 · 阶段一：问题分解

![Slide 31：问题分解的目标与最大挑战——识别依赖或无依赖关系](/assets/slides/lec04/slide-31.jpg)

- 将整个待解问题拆分为可以**并行执行的任务**（tasks）；
- **一般原则**：至少创建出**足够多的任务**，以使并行机器上的所有执行单元都保持忙碌；
- **问题分解的核心挑战**：**识别依赖关系**（identifying dependencies），或者反过来说——**识别不存在依赖关系的部分**（a lack of dependencies）。

### Slide 32 · Amdahl 定律：依赖关系决定了并行加速比的上限

![Slide 32：Amdahl 定律核心结论——若本质串行比例为 S，则并行最大加速比不超过 1/S](/assets/slides/lec04/slide-32.jpg)

- 假设你在运行自己最喜欢的串行程序……
- 令 $S$ 表示该串行程序执行时间中**本质上必须串行执行**的比例（即由于数据或控制依赖而无法并行化的部分）；
- 那么，仅靠并行执行所能获得的**最大加速比**必然满足：

$$
\text{Max Speedup} \le \frac{1}{S}
$$

### Slide 33 · 简单案例：对 $N \times N$ 图像的两步处理（串行基准）

![Slide 33：N×N 图像两步处理任务及其串行执行时间-并行度剖面图（总耗时约 2N²）](/assets/slides/lec04/slide-33.jpg)

- 考虑对一张 $N \times N$ 的图像（右侧示意网格图）执行两步计算：
  - **步骤 1**：将所有像素的亮度乘以 2（每个像素的计算彼此完全独立）；
  - **步骤 2**：计算所有像素值的平均值。
- **程序的串行实现**：
  - 两个步骤各自都需要约 $N^2$ 的时间，因此总执行时间约为 $2N^2$。
- **执行时间与并行度关系图**（左下角）：横轴为执行时间（Execution time），纵轴为并行度（Parallelism，此处恒为 `1`）。深灰色矩形（步骤 1，宽度 $N^2$）与浅灰色矩形（步骤 2，宽度 $N^2$）依次串行排列，总宽 $2N^2$，面积代表总工作量。

### Slide 34 · 第一次并行尝试（$P$ 个处理器）：仅并行步骤 1

![Slide 34：仅并行化步骤 1 时，加速比上限公式及其与串行执行剖面图的对比，最终加速比不超过 2](/assets/slides/lec04/slide-34.jpg)

- **并行策略**（使用 $P$ 个处理器）：
  - **步骤 1**：并行执行 $\implies$ 第 1 阶段耗时 $\dfrac{N^2}{P}$（并行度达到 $P$）；
  - **步骤 2**：保持串行执行 $\implies$ 第 2 阶段耗时 $N^2$（并行度跌回 $1$）。
- **总体性能分析**：

$$
\text{Speedup} \le \frac{2n^2}{\dfrac{n^2}{p} + n^2}
$$

无论处理器数量 $P$ 增加到多大（哪怕 $P \to \infty$），都有：

$$
\text{Speedup} \le 2
$$

- **右侧剖面图对比**：上方“Sequential program”总宽 $N^2 + N^2 = 2N^2$；下方“Parallel program”中，深灰色的步骤 1 变得高而窄（高 $P$、宽 $N^2/P$），但浅灰色的步骤 2 依然贴在并行度 $1$ 上拖出长达 $N^2$ 的长尾，严重制约了整体加速比。

### Slide 35 · 进一步并行化步骤 2：局部求和与串行归并

![Slide 35：并行化步骤 2 后执行剖面图与加速比公式——当 N 远大于 P 时加速比趋近于 P，红圈标出合并部分和的并行开销](/assets/slides/lec04/slide-35.jpg)

- **改进策略**（使用 $P$ 个处理器）：
  - **步骤 1**：并行执行 $\implies$ 第 1 阶段耗时 $\dfrac{N^2}{P}$；
  - **步骤 2**：各处理器并行计算各自负责区域的**部分和**（partial sums），最后将这 $P$ 个部分和**串行合并**为总和 $\implies$ 第 2 阶段耗时 $\dfrac{N^2}{P} + P$。
- **总体性能分析**：

$$
\text{Speedup} \le \frac{2n^2}{\dfrac{2n^2}{p} + p}
$$

- **关键结论**：当问题规模远大于处理器数（即 $N \gg P$）时，$\text{Speedup} \to P$，趋近于理想线性加速！
- **剖面图解读**：步骤 1（宽 $N^2/P$、高 $P$）与步骤 2 的局部求和部分（宽 $N^2/P$、高 $P$）均满载运行；末端红圈标出的窄小矩形（宽 $P$、高 $1$）即为**并行算法的额外开销：合并各处理器的部分和**（Overhead of parallel algorithm: combining the partial sums）。

### Slide 36 · Amdahl 定律的完整公式与扩展曲线

![Slide 36：Amdahl 定律公式及 S=0.01、S=0.05、S=0.1 三条曲线在 1 至 64 处理器下的最大加速比走势图](/assets/slides/lec04/slide-36.jpg)

- 令 $S$ 表示总工作量中**本质上必须串行**的比例；
- 在 $P$ 个处理器上可获得的最大加速比由 **Amdahl 定律**给出：

$$
\text{speedup} \le \frac{1}{s + \dfrac{1 - s}{p}}
$$

- **扩展曲线图解读**（横轴为处理器数 `Num Processors`，范围 `0` 至 `64`；纵轴为最大加速比 `Max Speedup`，范围 `0` 至 `40`）：
  - 当 $S = 0.01$（1% 串行）时，在 64 个处理器上最大加速比可达约 $39\times$（渐近上限 $100\times$）；
  - 当 $S = 0.05$（5% 串行）时，曲线迅速趋平，在 64 个处理器上最大加速比仅约 $15.4\times$（渐近上限 $20\times$）；
  - 当 $S = 0.1$（10% 串行）时，在 64 个处理器上最大加速比仅约 $8.8\times$（渐近上限被死死锁在 $10\times$）。

### Slide 37 · 现实警示：超大规模并行机上的微小串行区

![Slide 37：美国 Summit 超级计算机机柜实景照片与 Amdahl 定律计算思考题（0.1% 串行比例）](/assets/slides/lec04/slide-37.jpg)

- **极小的串行区域就能严重限制大规模并行机器的加速比**。
- 以 **Summit 超级计算机**（图中展示其庞大机柜阵列）为例：
  - 硬件规模：$27,648\text{ GPUs} \times 5,376\text{ ALUs/GPU} = 148,635,648\text{ ALUs}$；
  - 这台超级计算机能够同时并行执行约 **1.48 亿次单精度浮点运算**。
- **思考题**：如果某个应用程序中只有 **0.1%**（即 $S = 0.001$）的代码是串行的，在这台拥有 1.48 亿个 ALU 的超算上，最大加速比是多少？
  - 根据 Amdahl 定律：$\text{Speedup} \le \dfrac{1}{0.001} = 1000\times$——与 1.48 亿的硬件算力规模相比，资源利用率不足十万分之一！

### Slide 38 · 问题分解的责任归属与自动并行化难题

![Slide 38：讨论问题分解由谁负责，以及自动并行化编译器难以普及的根本原因](/assets/slides/lec04/slide-38.jpg)

- **谁来负责将一个程序分解为独立任务？**
  - 在绝大多数情况下：**程序员**（the programmer）。
- **对串行程序进行自动分解至今仍是一个极具挑战的研究课题**（在一般场景下非常困难）：
  - 编译器必须分析整个程序并精确识别所有依赖关系；
  - **如果依赖关系取决于运行时输入数据**（data dependent，在编译期根本不可知），编译器怎么办？
  - 研究人员仅在结构简单的循环嵌套（simple loop nests）上取得了有限成功；
  - 面向复杂通用代码的所谓“魔法自动并行化编译器”（magic parallelizing compiler）**至今仍未实现**。

### Slide 39 · 阶段二：任务分配

![Slide 39：任务分配的概念、优化目标（负载均衡与降低通信开销）、静态与动态策略及责任分工](/assets/slides/lec04/slide-39.jpg)

- **将任务指派给工作单元**（Assigning tasks to workers）：
  - 把“任务”（tasks）理解为需要完成的具体工作；
  - 什么是“工作单元”（workers）？它们可能是操作系统线程、ISPC 程序实例、SIMD 向量通道等。
- **核心目标**：实现良好的**负载均衡**（workload balance），并**降低通信开销**（reduce communication costs）。
- **执行时机**：既可以**静态完成**（在程序运行之前确定划分方案），也可以在程序运行期间**动态完成**（dynamically）。
- **责任划分**：尽管“问题分解”通常由程序员负责，但许多并行编程语言和运行时系统会接管“任务分配”的职责。

### Slide 40 · 静态分配案例：使用 C++11 线程实现 `parallel_sinx()`

![Slide 40：使用 C++11 std::thread 将 sinx 数组静态分块分配给主线程与子线程的代码示例](/assets/slides/lec04/slide-40.jpg)

```cpp
void my_thread_start(int N, int terms, float* x, float* result) {
    sinx(N, terms, x, result); // do work (注：原片形参名误作 results)
}

void parallel_sinx(int N, int terms, float* x, float* result) {
    int half = N / 2; // 注：原片句末误印为句点而非分号
    // launch thread to do work on first half of array
    std::thread t1(my_thread_start, half, terms, x, result);
    // do work on second half of array in main thread
    sinx(N - half, terms, x + half, result + half);
    t1.join();
}
```

- **问题分解**：按循环迭代（数组元素）分解工作；
- **任务分配**：由**程序员手动完成**对 C++ 线程的任务分配；
- 该程序采用**分块方式**（blocked fashion）将循环迭代静态分配给两个线程：数组前半部分交给新派生的子线程 `t1`，数组后半部分由主线程直接计算，最后通过 `t1.join()` 等待子线程结束。

### Slide 41 · ISPC 中的两种分配模式对比：手动静态分配 vs. 系统管理分配

![Slide 41：左右并列对比 ispc_sinx_interleaved（程序员手动静态交错分配）与 ispc_sinx_foreach（系统托管分配）](/assets/slides/lec04/slide-41.jpg)

**左侧：程序员手动管理分配（`ispc_sinx_interleaved`）**

```cpp
export void ispc_sinx_interleaved(
    uniform int N,
    uniform int terms,
    uniform float* x,
    uniform float* result)
{
    // assumes N % programCount = 0
    for (uniform int i = 0; i < N; i += programCount)
    {
        int idx = i + programIndex;
        float value = x[idx];
        float numer = x[idx] * x[idx] * x[idx];
        uniform int denom = 6; // 3!
        uniform int sign = -1;
        for (uniform int j = 1; j <= terms; j++)
        {
            value += sign * numer / denom;
            numer *= x[idx] * x[idx];
            denom *= (2 * j + 2) * (2 * j + 3);
            sign *= -1;
        }
        result[i] = value; // 注：原片笔误，正确索引应为 result[idx] = value;
    }
}
```

- **问题分解**：按循环迭代分解工作；
- **程序员管理的静态分配**：以交错方式手动将迭代指派给各个 ISPC 程序实例。

**右侧：系统托管分配（`ispc_sinx_foreach`）**

```cpp
export void ispc_sinx_foreach(
    uniform int N,
    uniform int terms,
    uniform float* x,
    uniform float* result)
{
    foreach (i = 0 ... N)
    {
        float value = x[i];
        float numer = x[i] * x[i] * x[i];
        uniform int denom = 6; // 3!
        uniform int sign = -1;
        for (uniform int j = 1; j <= terms; j++)
        {
            value += sign * numer / denom;
            numer *= x[i] * x[i];
            denom *= (2 * j + 2) * (2 * j + 3);
            sign *= -1;
        }
        result[i] = value;
    }
}
```

- **问题分解**：按循环迭代分解工作，`foreach` 结构向系统暴露了彼此独立的迭代任务；
- **系统管理的分配**：由系统决定如何将迭代分配给 ISPC 程序实例（该抽象在语义上为**动态分配**留出了空间，不过当前 ISPC 编译器实际采用的仍是与左侧代码一样的静态交错方案）。

### Slide 42 · 动态分配案例：ISPC Tasks 与线程池调度

![Slide 42：launch 创建 100 个任务队列，ISPC 运行时通过 Next task ptr 指针动态向 4 个工作线程分派未完成任务](/assets/slides/lec04/slide-42.jpg)

```cpp
void foo(uniform float* input,
         uniform float* output,
         uniform int N)
{
    // create a bunch of tasks
    launch[100] my_ispc_task(input, output, N);
}
```

- **ISPC 运行时系统**（对程序员透明）负责将任务队列中的任务分配给线程池（thread pool）里的各个工作线程；
- **图示底层实现机制**：
  - 上方为任务列表（`List of tasks`）：连续排列着 `task 0, task 1, task 2, task 3, task 4, ..., task 99`；
  - 红色向下箭头 `Next task ptr` 指向下一个尚未认领的任务（图中指向 `task 4`，说明 `task 0..3` 已分派给 4 个工作线程）；
  - 下方为线程池中的 4 个工作线程（`Worker thread 0` 至 `Worker thread 3`）；
  - **动态认领逻辑**：每当某个工作线程完成当前手中的任务后，就会主动检查任务列表并从 `Next task ptr` 处为自己领取下一个未完成的任务，从而自动实现动态负载均衡。

### Slide 43 · 阶段三：编排

![Slide 43：编排阶段的四项核心工作、优化目标及硬件特征对同步策略的影响](/assets/slides/lec04/slide-43.jpg)

- **编排（Orchestration）涵盖的核心内容**：
  - 组织与结构化**通信**（Structuring communication）；
  - 在必要时添加**同步**机制以维护程序依赖（Adding synchronization to preserve dependencies if necessary）；
  - 在内存中合理组织**数据结构**（Organizing data structures in memory）；
  - **调度任务**的执行顺序（Scheduling tasks）。
- **核心目标**：降低通信与同步开销、保持数据访问的**局部性**（locality of data reference）、减少额外调度与管理开销等。
- **硬件细节深刻影响编排决策**：
  - 例如，如果在目标机器上同步操作的代价非常高昂，程序员就应当更加稀疏、审慎地使用同步。

### Slide 44 · 阶段四：映射到硬件资源

![Slide 44：将逻辑工作线程映射到物理硬件执行单元的三种主体（OS、编译器、硬件）以及线程放置的权衡决策](/assets/slides/lec04/slide-44.jpg)

将逻辑上的“线程”（工作单元 workers）映射到物理硬件的执行单元上：

- **示例 1：由操作系统完成硬件映射**
  - 例如，将软件线程映射到某个 CPU 核心的硬件执行上下文（HW execution context）。
- **示例 2：由编译器完成硬件映射**
  - 例如，将 ISPC 程序实例映射到硬件的 SIMD 向量指令通道（vector instruction lanes）。
- **示例 3：由硬件自身完成硬件映射**
  - 例如，GPU 硬件调度器将 CUDA 线程块（thread blocks）动态映射到各个 GPU 核心上（后续课程将详细讲解）。
- **硬件映射中有趣的工程权衡**：
  - **将相关的协作线程放置在同一核心上**：最大化缓存局部性与数据共享，最小化通信与同步开销；
  - **将不相关的线程放置在同一核心上**：例如把一个受内存带宽限制的线程和一个受计算算力限制的线程配对放置，以互补方式更高效地利用硬件资源。

---

## 三、实战案例：二维网格偏微分方程求解器与依赖重构（Slides 45–55）

### Slide 45 · 案例引入：一个完整的并行编程实战示例

![Slide 45：第三部分过渡页——A parallel programming example](/assets/slides/lec04/slide-45.jpg)

接下来，我们通过一个经典的科学计算案例——**二维网格求解器**（2D-grid based solver），完整演练前述并行程序设计的思维过程。

### Slide 46 · 问题定义：二维网格上的 Gauss-Seidel 偏微分方程求解器

![Slide 46：(N+2)×(N+2) 二维网格示意图，虚线框内为 N×N 内部点，每个橙色网格点依赖自身及上下左右四个蓝色邻居更新](/assets/slides/lec04/slide-46.jpg)

- **待解问题**：在一个 $(N+2) \times (N+2)$ 的二维网格上求解偏微分方程（PDE）。
  - 图中最外圈一圈黑色圆点为固定边界点，虚线方框内为需要迭代更新的 $N \times N$ 内部网格点。
- **求解采用迭代算法**：
  - 在网格上反复执行 **Gauss-Seidel 扫描**（sweeps），直至结果收敛。
- **五点模板更新公式**（如图所示，橙色目标点 `A[i,j]` 的新值取自身与上、下、左、右四个蓝色邻居的算术平均）：

```cpp
A[i,j] = 0.2 * (A[i,j] + A[i,j-1] + A[i-1,j]
              + A[i,j+1] + A[i+1,j]);
```

- **案例出处**：Culler, Singh, and Gupta。

### Slide 47 · 网格求解器的串行算法伪代码

![Slide 47：二维网格 Gauss-Seidel 求解器的完整串行算法伪代码，包含收敛误差累计与阈值判定](/assets/slides/lec04/slide-47.jpg)

下面给出该求解器的串行算法伪代码（注意需从中找出数据依赖关系）：

```cpp
const int n;
float* A; // assume allocated for grid of N+2 x N+2 elements

void solve(float* A) {
    float diff, prev;
    bool done = false;
    while (!done) { // outermost loop: iterations
        diff = 0.f;
        for (int i = 1; i < n; i++) { // iterate over non-border points of grid (注：原片漏写分号且边界通常为 i <= n)
            for (int j = 1; j < n; j++) {
                prev = A[i,j];
                A[i,j] = 0.2f * (A[i,j] + A[i,j-1] + A[i-1,j] +
                                 A[i,j+1] + A[i+1,j]);
                diff += fabs(A[i,j] - prev); // compute amount of change
            }
        }
        if (diff / (n * n) < TOLERANCE) // quit if converged
            done = true;
    }
}
```

- **算法机制**：外层 `while (!done)` 循环执行多轮全网格扫描；每轮扫描中，内层双循环按行主序（row-major）原地更新 `A[i,j]`，并累计所有点的变化量之和 `diff`；当平均变化量 `diff / (n * n)` 小于预设阈值 `TOLERANCE` 时终止迭代。
- **案例出处**：Culler, Singh, and Gupta。

### Slide 48 · 第一步：识别数据依赖（问题分解阶段）

![Slide 48：单轮迭代内二维网格的数据依赖图——红色箭头表明每个元素依赖其左侧元素与上方元素](/assets/slides/lec04/slide-48.jpg)

在 Gauss-Seidel 算法的单轮原地扫描中，当程序按行从左到右、从上到下更新 `A[i,j]` 时，其左侧邻居 `A[i,j-1]` 与上方邻居 `A[i-1,j]` **在本轮迭代中已经被更新过**，而右侧 `A[i,j+1]` 和下方 `A[i+1,j]` 使用的仍是上一轮的旧值。

因此，图中红色箭头刻画了如下依赖结构：

- **同一行中的每个元素都依赖于其左侧相邻元素**（水平向右的红色箭头）；
- **每一行都依赖于其上一行**（垂直向下的红色箭头）。
- **注意**：本页所示依赖关系是指求解器**单次迭代内部**（即 `while (!done)` 循环的某一轮中）网格元素之间的数据依赖。

### Slide 49 · 沿反对角线的并行性与局限性

![Slide 49：在依赖图上叠加蓝色反对角线，展示波前并行性及其首尾并行度低、同步过于频繁的缺陷](/assets/slides/lec04/slide-49.jpg)

在依赖箭头图上画出一条条斜向的蓝色线条后可以发现：**沿着反对角线方向存在彼此独立的工作！**（There is independent work along the diagonals!）

- **好消息**：并行性确实存在！
  - **可能的实现策略**（波前法 / Wavefront）：
    1. 将同一条反对角线上的所有网格单元划分为并行任务；
    2. 并行更新该条反对角线上的所有值；
    3. 全部完成后，推进到下一条反对角线。
- **坏消息**：这种独立工作在实践中**很难高效利用**：
  - 在计算的**开始阶段（左上角）和结束阶段（右下角）并行度很低**（第一条和最后一条对角线上仅有 1 个点，随后是 2 个、3 个……）；
  - **同步过于频繁**（每完成一条反对角线就必须做一次全局同步，整轮迭代需同步约 $2N$ 次）。

### Slide 50 · 换个思路：修改算法使其更利于并行化

![Slide 50：通过改变网格更新顺序重构算法以大幅提升并行性，借助数值分析领域知识确保收敛到同一解](/assets/slides/lec04/slide-50.jpg)

与其硬着头皮并行化充满约束的原始顺序，不如让自己的工作更轻松一些：

- **核心思想**：通过**改变算法本身**，将其替换为更易于并行化的等价算法来提升性能：
  - **改变网格单元的更新顺序**；
  - 新算法最终迭代收敛到（近似）相同的解，只是收敛路径有所不同；
  - **注意**：中间步骤计算出的具体浮点数值与原算法并不完全一致，但最终解依然收敛到误差容限阈值以内；
  - 诚然，我们需要具备 **Gauss-Seidel 数值方法的领域知识**，才能确认这种更新顺序的调整在数学上是合法且收敛的；
  - 在并行编程实践中，**通过算法重构来释放并行性**是一项极其常见且至关重要的核心技术。

### Slide 51 · 新方法：通过红黑染色重排网格更新顺序

![Slide 51：棋盘格红黑染色网格图——所有红点的四邻居全是黑点，从而解耦为两阶段大规模并行更新](/assets/slides/lec04/slide-51.jpg)

将二维网格像国际象棋棋盘一样进行**红黑染色**（red-black coloring，相邻点颜色互异）。如图所示，任意一个红色网格点的上下左右四个邻居**全都是黑色点**，而任意一个黑色网格点的四个邻居**全都是红色点**。

由此彻底消除了同行和相邻行之间的紧耦合依赖，迭代流程简化为清晰的两阶段：

1. **并行更新所有红色网格点**（彼此之间毫无数据依赖，并行度高达 $N^2 / 2$）；
2. 待所有红色网格点更新完毕后，**并行更新所有黑色网格点**（严格满足黑点对新红点值的依赖关系）；
3. **重复上述两步直至收敛**。

### Slide 52 · 将工作分配给处理器的两种方案：分块分配 vs. 交错分配

![Slide 52：4 个处理器 P1 至 P4 划分 12 行红黑网格的两种方案——左侧为按连续行分块分配，右侧为逐行轮转交错分配](/assets/slides/lec04/slide-52.jpg)

在红黑染色遍历模式下，将 12 行内部网格分配给 4 个处理器（`P1, P2, P3, P4`）存在两种自然方案：

- **左侧：分块分配**（Blocked Assignment）
  - 每个处理器负责一整块**连续的网格行**：`P1` 负责第 1–3 行，`P2` 负责第 4–6 行，`P3` 负责第 7–9 行，`P4` 负责第 10–12 行。
- **右侧：交错分配**（Interleaved Assignment）
  - 按行轮转交替分配给各处理器：第 1、5、9 行归 `P1`，第 2、6、10 行归 `P2`，第 3、7、11 行归 `P3`，第 4、8、12 行归 `P4`。
- **思考题**：哪一种分配方案更好？这重要吗？
- **回答**：**取决于该程序所运行的底层硬件系统特性**（例如缓存行共享、处理器间通信开销、SIMD 访存模式等）。

### Slide 53 · 审视程序中的依赖与通信阶段

![Slide 53：红黑染色并行求解的七步执行循环及 P1 至 P4 的计算-等待-通信时序图](/assets/slides/lec04/slide-53.jpg)

结合右侧 `P1, P2, P3, P4` 四条并行执行时间线（灰色横条为计算阶段、黄色横条为全局等待 `Wait`、红黑交叉箭头为相邻处理器间的边界数据通信），整个程序的执行依赖步骤如下：

1. 并行执行红色网格点更新（`Compute red cells`）；
2. 等待直到所有处理器都完成更新（`Wait`）；
3. **将更新后的红色网格点数据通信发送给其他需要的处理器**（图中红色交叉箭头）；
4. 并行执行黑色网格点更新（`Compute black cells`）；
5. 等待直到所有处理器都完成更新（`Wait`）；
6. **将更新后的黑色网格点数据通信发送给其他需要的处理器**（图中黑色交叉箭头）；
7. 重复执行上述过程。

### Slide 54 · 不同任务分配方案带来的通信量对比

![Slide 54：灰底高亮每轮迭代必须发送给 P2 的边界行——分块分配仅需 2 行，而交错分配高达 6 行](/assets/slides/lec04/slide-54.jpg)

本页定量对比了在红黑染色求解器中，分块分配与交错分配在每轮迭代中产生的**处理器间通信量**（灰色阴影条标出**每轮迭代必须发送给 `P2` 的数据行**）：

- **左侧：分块分配**（Blocked Assignment）
  - `P2` 负责连续的 3 行，其中间行的上下邻居全部在 `P2` 自己本地；只有最上面一行需要 `P1` 的最底行，最下面一行需要 `P3` 的最顶行。
  - 因此，每轮迭代仅有 **2 行**数据（图中 2 条灰色阴影带）需要发给 `P2`。
- **右侧：交错分配**（Interleaved Assignment）
  - `P2` 负责的 3 行彼此完全分散，每一行的上方邻居都在 `P1` 中、下方邻居都在 `P3` 中！
  - 因此，每轮迭代需要发送给 `P2` 的数据高达 **6 行**（图中 6 条灰色阴影带，即 `P1` 的全部 3 行和 `P3` 的全部 3 行）。
- **结论**：对于二维网格这类邻域模板计算，**分块分配能够大幅减少处理器之间需要通信的数据量**（降低表面积与体积之比）。

### Slide 55 · 编写该求解器的两种编程思维模型

![Slide 55：预告接下来将分别在数据并行与 SPMD 共享地址空间两种模型下实现网格求解器](/assets/slides/lec04/slide-55.jpg)

接下来，我们将从两种截然不同的编程模型视角来思考并编写这个二维网格求解器：

- **数据并行思维**（Data parallel thinking）；
- **SPMD / 共享地址空间思维**（SPMD / shared address space）。

---

## 四、数据并行与共享地址空间实现及同步调优（Slides 56–74）

### Slide 56 · 求解器的数据并行表达

![Slide 56：数据并行表达章节标题页——Data-parallel expression of solver](/assets/slides/lec04/slide-56.jpg)

首先来看如何在**数据并行**（Data-parallel）编程模型中表达二维网格求解器。

### Slide 57 · 网格求解器的数据并行伪代码剖析

![Slide 57：数据并行网格求解器伪代码及红箭头标注——for_all 承担分解、隐式同步与 reduceAdd 归约由系统编排、分配策略被隐藏](/assets/slides/lec04/slide-57.jpg)

为简化伪代码，本页仅展示红色网格点的更新过程（黑点更新结构完全对称）：

```cpp
const int n;
float* A = allocate(n + 2, n + 2); // allocate grid (注：原片行末多印了一个右括号)

void solve(float* A) {
    bool done = false;
    float diff = 0.f;
    while (!done) {
        for_all (red cells (i, j)) {
            float prev = A[i,j];
            A[i,j] = 0.2f * (A[i-1,j] + A[i,j-1] + A[i,j] +
                             A[i+1,j] + A[i,j+1]);
            reduceAdd(diff, abs(A[i,j] - prev));
        }
        if (diff / (n * n) < TOLERANCE)
            done = true;
    }
}
```

对照并行程序四阶段模型，图中右侧的红色标注揭示了各阶段的责任归属：

- **问题分解**（Decomposition，红框指向 `for_all (red cells (i,j))`）：由程序员显式表达——处理每一个独立的红色网格元素构成互不依赖的并行工作。
- **任务分配**（Assignment）：`???`——代码中根本看不到任何分配逻辑，**完全由编译器/运行时系统在底层决定**（隐藏于抽象之下）。
- **编排——通信**（Orchestration，箭头指向 `reduceAdd(diff, abs(A[i,j] - prev))`）：**由系统处理**，通过语言内置的通信归约原语 `reduceAdd` 自动完成跨工作单元求和。
- **编排——同步**（Orchestration，箭头指向 `for_all` 块的结束右花括号 `}`）：**由系统处理**，`for_all` 语句块的末尾自带一个**隐式等待屏障**（implicit wait），确保所有工作单元全部完成后才返回单线程串行控制流执行收敛检查。
- **案例出处**：Culler, Singh, and Gupta。

### Slide 58 · 求解器的共享地址空间（SPMD 线程）表达

![Slide 58：共享地址空间章节标题页——Shared address space (with SPMD threads) expression of solver](/assets/slides/lec04/slide-58.jpg)

接下来转向第二种模型：如何在**基于 SPMD 线程的共享地址空间**（Shared address space with SPMD threads）模型中编写该求解器。

### Slide 59 · 共享地址空间中的同步责任与常见原语

![Slide 59：共享地址空间 SPMD 模型下程序员需负责同步，介绍锁（Locks）与屏障（Barriers）两种核心同步原语](/assets/slides/lec04/slide-59.jpg)

在 SPMD 执行模型下的共享地址空间中：

- **程序员必须亲自负责同步**（Programmer is responsible for synchronization）。
- **两种最常见的同步原语**：
  - **锁**（Locks，提供互斥访问 mutual exclusion）：任何时刻只允许**一个线程**进入临界区（critical region）；
  - **屏障**（Barriers）：让所有线程在此处相互等待，直到全部线程都到达该屏障点后才能继续向下执行（对应右侧时序图中的黄色 `Wait` 横条）。

### Slide 60 · 共享地址空间求解器伪代码（SPMD 执行模型）

![Slide 60：共享地址空间求解器 SPMD 伪代码，标注全局变量、线程行区间划分，并抛出关于锁与三个屏障作用的思考题](/assets/slides/lec04/slide-60.jpg)

下面给出采用 SPMD 执行模型编写的共享地址空间网格求解器伪代码（同样简化为仅展示红点更新）：

```cpp
// 假设以下为全局变量（所有线程均可访问）
int     n;          // grid size
bool    done = false;
float   diff = 0.0;
LOCK    myLock;
BARRIER myBarrier;

// allocate grid
float* A = allocate(n + 2, n + 2);

// 假设 solve() 函数由所有线程同时执行（SPMD 风格）
void solve(float* A) {
    float myDiff;
    int threadId = getThreadId();
    int myMin = 1 + (threadId * n / NUM_PROCESSORS);
    int myMax = myMin + (n / NUM_PROCESSORS); // 注：原片行末漏写分号

    while (!done) {
        float myDiff = 0.f;
        diff = 0.f;
        barrier(myBarrier, NUM_PROCESSORS);
        for (j = myMin to myMax) {
            for (i = red cells in this row) {
                float prev = A[i,j];
                A[i,j] = 0.2f * (A[i-1,j] + A[i,j-1] + A[i,j] + A[i+1,j] + A[i,j+1]); // 注：原片最后两项间误印为逗号
                myDiff += abs(A[i,j] - prev); // 注：原片行末多印一个右括号
            }
        }
        lock(myLock);
        diff += myDiff;
        unlock(myLock);
        barrier(myBarrier, NUM_PROCESSORS);
        if (diff / (n * n) < TOLERANCE) // check convergence, all threads get same answer
            done = true;
        barrier(myBarrier, NUM_PROCESSORS);
    }
}
```

图中右侧箭头标注了代码的关键设计，并提出两个核心问题：

- **全局变量灰框**：`n`、`done`、`diff`、`myLock`、`myBarrier` 为全体线程共享；
- **`solve()` 入口**：所有线程并发执行同一份 `solve()` 代码（SPMD 风格）；
- **`getThreadId()`**（红框）：每个 SPMD 线程实例拿到不同的 `threadId`，并借此计算出各自负责更新的网格行范围（`myMin` 到 `myMax`，即静态分块分配）；
- **思考题 1**（红框指向 `lock/diff += myDiff/unlock`）：**这把锁在这里起什么作用？（What's this lock doing here ?????）**
- **思考题 2**（淡红箭头同时指向循环内的三处 `barrier`）：**还有这三个屏障又分别有什么用？（And these barriers?）**
- **案例出处**：Culler, Singh, and Gupta。

### Slide 61 · 专题深入：共享地址空间中的同步机制

![Slide 61：共享地址空间同步专题过渡页——Synchronization in a shared address space](/assets/slides/lec04/slide-61.jpg)

为了透彻回答 Slide 60 提出的关于锁与屏障的两个问题，接下来专门回顾**共享地址空间中的通信与同步机制**（Synchronization in a shared address space）。

### Slide 62 · 共享地址空间模型（抽象层）

![Slide 62：Thread 1 写入共享变量 x、Thread 2 轮询读取 x 的抽象模型图，红色箭头标出隐式访存通信](/assets/slides/lec04/slide-62.jpg)

**核心定义**：在共享地址空间模型中，线程通过**读写共享地址空间中的同一内存位置**（共享变量）来完成通信。假设线程启动时 `x = 0`（为简洁起见，使用类 C 伪代码）：

```cpp
// Thread 1:
// Do work here...

// write to address holding
// contents of variable x
x = 1;
```

```cpp
// Thread 2:
void foo(int* x) {
    // read from addr storing
    // contents of variable x
    while (x == 0) {}
    print x;
}
```

- **右下方通信示意图**：
  - `Thread 1` 执行红色箭头 `Store to x`，将新值写入共享地址空间中的变量 `x`；
  - `Thread 2` 执行红色箭头 `Load from x`，从共享地址空间读出变量 `x`；
  - 图注强调：**通信操作以红色标出**（Communication operations shown in red）——在共享地址空间模型中，通信并非显式的发消息调用，而是**隐含在普通的内存读写指令之中**。

### Slide 63 · 直观类比：共享地址空间就像一块公共留言板

![Slide 63：贴满便签条的斯坦福宿舍门板照片，类比所有人皆可读写的公共留言板](/assets/slides/lec04/slide-63.jpg)

- **常见类比**：共享地址空间就像一块**公共留言板**（bulletin board）——**每个人都可以往上面写信息，也都可以读取上面写下的信息**（Everyone can read/write）。
- 右侧配图展示了贴满便利贴的斯坦福宿舍门板（图片来源：`https://thetab.com/us/stanford/2016/07/28/honest-packing-list-freshman-stanford-1278`）。

### Slide 64 · 使用同步原语协调对共享变量的并发访问

![Slide 64：Thread 1 与 Thread 2 均通过 my_lock.lock() / unlock() 互斥保护共享变量 x 的自增操作](/assets/slides/lec04/slide-64.jpg)

所有线程共享如下变量：

```cpp
// Shared (among all threads) variables:
int x = 0;
Lock my_lock;
```

两个线程分别对共享变量 `x` 执行加锁保护下的自增操作：

```cpp
// Thread 1:
my_lock.lock(); // 注：原片 Thread 1 写作 mylock，Thread 2 写作 my_lock，指同一把共享锁
x++;
my_lock.unlock();
print(x);
```

```cpp
// Thread 2:
my_lock.lock();
x++;
my_lock.unlock();
print(x);
```

### Slide 65 · 回顾：为什么必须使用互斥机制？

![Slide 65：展示 T1 与 T2 在无锁情况下执行读-改-写指令交错导致更新丢失（最终 x 仍为 1 而非 2）的时序表](/assets/slides/lec04/slide-65.jpg)

高级语言中的一句 `x++` 在底层并不是一条原子操作，每个线程实际依次执行以下三条机器指令：

1. 将内存中变量 `x` 的值加载（Load）到私有寄存器 `r1` 中（**这只是在寄存器中存了一份内存值的副本**）；
2. 将寄存器 `r2` 的内容加（Add）到寄存器 `r1` 上；
3. 将寄存器 `r1` 的结果存回（Store）变量 `x` 所在的内存地址。

**一种可能的并发交错执行序列**（假设初始值 `x = 0`，`r2 = 1`）：

| 时刻 | 线程 `T1` | 线程 `T2` | 实际发生的状态变化 |
| :---: | :--- | :--- | :--- |
| 1 | `r1 ← x` | | `T1` 读入值 `0` |
| 2 | | `r1 ← x` | `T2` 同样读入值 `0` |
| 3 | `r1 ← r1 + r2` | | `T1` 将自己的 `r1` 设为 `1` |
| 4 | | `r1 ← r1 + r2` | `T2` 也将自己的 `r1` 设为 `1` |
| 5 | `x ← r1` | | `T1` 向 `x` 的地址写入 `1` |
| 6 | | `x ← r1` | `T2` 也向 `x` 的地址写入 `1`（覆盖丢失了一次递增！） |

- **根本结论**：我们必须保证这三条指令构成的“读-改-写”序列作为一个整体是**原子执行**的（atomic）。

### Slide 66 · 保证原子性的典型机制

![Slide 66：保证原子性的三种典型机制——互斥锁临界区、硬件原子读改写内建函数与语言级 atomic 代码块](/assets/slides/lec04/slide-66.jpg)

常见的原子性保障机制包括三类：

- **使用互斥锁（Mutex）的加锁/解锁包围临界区**：
  ```cpp
  mylock.lock();
  // critical section
  mylock.unlock();
  ```
- **硬件支持的原子读-改-写操作内建函数**（Intrinsics for hardware-supported atomic read-modify-write operations）：
  ```cpp
  atomicAdd(x, 10);
  ```
- **部分编程语言直接提供语言原生的原子代码块支持**：
  ```cpp
  atomic {
      // critical section
  }
  ```

### Slide 67 · 共享地址空间模型小结

![Slide 67：总结共享地址空间模型——通过隐式访存读写共享变量通信、通过同步原语协调互斥，是串行编程的自然延伸](/assets/slides/lec04/slide-67.jpg)

- 线程之间通过以下两种方式进行交互与通信：
  - **读写共享地址空间中的共享变量**：线程间的数据通信**隐含在普通的内存加载（load）与存储（store）操作中**；
  - **操作同步原语**：例如使用锁（locks）来确保临界区的互斥访问。
- 这是**串行编程模型非常自然的延伸**：
  - 事实上，截至目前我们在课堂上讨论的所有共享内存多线程与多核内容，默认前提都是共享地址空间！

### Slide 68 · 性能诊断：在最内层循环中频繁加锁的严重瓶颈

![Slide 68：展示将 LOCK/UNLOCK 放在最内层 (i,j) 循环内的共享地址空间求解器代码，红色虚线箭头 Hint 指向该加锁位置](/assets/slides/lec04/slide-68.jpg)

回到我们的共享地址空间网格求解器，请观察下面这个把 `diff` 更新直接写在最内层循环里的版本：

```cpp
int     n;          // grid size
bool    done = false;
float   diff = 0.0;
LOCK    myLock;
BARRIER myBarrier;

// allocate grid
float* A = allocate(n + 2, n + 2);

void solve(float* A) {
    float myDiff;
    int threadId = getThreadId();
    int myMin = 1 + (threadId * n / NUM_PROCESSORS);
    int myMax = myMin + (n / NUM_PROCESSORS);

    while (!done) {
        float myDiff = 0.f;
        diff = 0.f;
        barrier(myBarrier, NUM_PROCESSORS);
        for (j = myMin to myMax) {
            for (i = red cells in this row) {
                float prev = A[i,j];
                A[i,j] = 0.2f * (A[i-1,j] + A[i,j-1] + A[i,j] + A[i+1,j] + A[i,j+1]);
                LOCK(myLock);
                diff += abs(A[i,j] - prev);
                UNLOCK(myLock);
            }
        }
        barrier(myBarrier, NUM_PROCESSORS);
        if (diff / (n * n) < TOLERANCE) // check convergence, all threads get same answer
            done = true;
        barrier(myBarrier, NUM_PROCESSORS);
    }
}
```

- **思考题**：你看出这个实现中隐藏的严重性能问题了吗？（图中红色虚线提示 `Hint` 直接指向最内层循环里的 `LOCK(myLock)`！）
- **原因剖析**：每更新**一个网格点**就去争抢全局互斥锁 `myLock` 一次，不仅同步指令开销极大，更会导致所有处理器核在全局锁上严重串行化争用（lock contention），彻底摧毁并行加速比！

### Slide 69 · 锁粒度优化：线程私有局部累加 + 迭代末尾单次全局归约

![Slide 69：将内层循环改为无锁累加至私有变量 myDiff，仅在双层循环外加锁归约一次，大幅消除锁争用](/assets/slides/lec04/slide-69.jpg)

**优化方案**：每个工作线程先在无锁状态下将误差变化累加到**本地私有部分和 `myDiff`**，待完成本轮分配的全部网格点后，仅在循环末尾加锁执行一次全局归约！

```cpp
    while (!done) {
        float myDiff = 0.f;
        diff = 0.f;
        barrier(myBarrier, NUM_PROCESSORS);
        for (j = myMin to myMax) {
            for (i = red cells in this row) {
                float prev = A[i,j];
                A[i,j] = 0.2f * (A[i-1,j] + A[i,j-1] + A[i,j] + A[i+1,j] + A[i,j+1]);
                myDiff += abs(A[i,j] - prev); // 线程私有部分和，无需加锁！
            }
        }
        lock(myLock);
        diff += myDiff;
        unlock(myLock);
        barrier(myBarrier, NUM_PROCESSORS);
        if (diff / (n * n) < TOLERANCE) // check convergence, all threads get same answer
            done = true;
        barrier(myBarrier, NUM_PROCESSORS);
    }
```

- **性能收益**（图中两条红色标注）：
  - 每个工作线程独立计算自己的局部部分和（Compute partial sum per worker）；
  - **现在每轮迭代每个线程只需要加锁 1 次，而不是在每次 `(i, j)` 网格点迭代中都加锁！**（将锁操作次数从 $O(N^2)$ 剧降至 $O(P)$）。

### Slide 70 · 屏障同步原语的语义特征

![Slide 70：barrier(num_threads) 同步原语说明及四处理器红黑计算被两个黄色 Barrier 划分阶段的示意图](/assets/slides/lec04/slide-70.jpg)

- **接口形式**：`barrier(num_threads)`；
- **保守的依赖表达方式**：屏障是一种**偏保守**（conservative）的依赖表达手段；
- **阶段划分作用**：屏障将整个并行计算切分为前后有序的多个阶段（phases）；
- **核心语义**：**所有线程在屏障之前的全部计算必须全部完成，任何线程才能开始执行屏障之后的任何计算**；
  - 换句话说，屏障隐含地假设：**屏障之后的所有计算都依赖于屏障之前的所有计算**（即使实际数据依赖只存在于相邻处理器之间，如图所示 `P1..P4` 仍需在黄色 `Barrier` 处全体对齐）。

### Slide 71 · 深度剖析：为什么迭代循环里需要三个屏障？

![Slide 71：用三个醒目红色方框标出 while 循环中的三处 barrier 调用，提出核心问题：Why are there three barriers?](/assets/slides/lec04/slide-71.jpg)

请仔细观察红框标出的三个 `barrier(myBarrier, NUM_PROCESSORS);`（分别位于① `diff = 0.f;` 之后、② `unlock(myLock);` 之后、③ `if (diff/(n*n) < TOLERANCE) done = true;` 之后），为什么一个都不敢删？

1. **第 1 个屏障**（在 `diff = 0.f;` 与网格计算之间）：
   - 防止跑得快的线程先算完并执行 `diff += myDiff;`，随后却被一个跑得慢、刚刚执行 `diff = 0.f;` 的线程把已经累加好的值**清零覆盖**！
2. **第 2 个屏障**（在 `diff += myDiff;` 归约与收敛判定 `if (diff/(n*n) < TOLERANCE)` 之间）：
   - 确保**所有线程**都已经完成了本轮红点更新（保证所有网格写入就绪）以及 `diff += myDiff` 全局累加，这样后续每个线程读到的 `diff` 才是完整准确的总误差，从而得出一致的收敛结论。
3. **第 3 个屏障**（在收敛判定与下一轮 `while (!done)` 循环开头之间）：
   - 防止跑得快的线程提前进入下一轮循环并立刻执行 `diff = 0.f;` 清零，从而破坏仍在读取上一轮 `diff` 做收敛判定的慢线程！同时确保所有线程在进入下一轮读取 `done` 之前，已对收敛状态达成一致。

### Slide 72 · 屏障优化：以三份 `diff[3]` 空间换取单屏障

![Slide 72：通过声明三元素全局数组 diff 轮换消除跨迭代反依赖，将每轮迭代内的屏障数量从 3 个缩减至 1 个](/assets/slides/lec04/slide-72.jpg)

能不能把每轮迭代中昂贵的 **3 个屏障**压缩到只剩 **1 个屏障**？答案是肯定的！核心思想是：**在连续的循环迭代中使用不同的 `diff` 变量副本，从而消除跨迭代的读写反依赖！**

```cpp
int     n;          // grid size
bool    done = false;
LOCK    myLock;
BARRIER myBarrier;
float   diff[3];    // global diff, but now 3 copies
float*  A = allocate(n + 2, n + 2);

void solve(float* A) {
    float myDiff;   // thread local variable
    int index = 0;  // thread local variable

    diff[0] = 0.0f;
    barrier(myBarrier, NUM_PROCESSORS); // one-time only: just for init

    while (!done) {
        myDiff = 0.0f;
        //
        // perform computation (accumulate locally into myDiff)
        //
        lock(myLock);
        diff[index] += myDiff;          // atomically update global diff
        unlock(myLock);
        diff[(index + 1) % 3] = 0.0f;
        barrier(myBarrier, NUM_PROCESSORS);
        if (diff[index] / (n * n) < TOLERANCE)
            break;
        index = (index + 1) % 3;
    }
}
```

- **设计精髓剖析**：
  - 为什么恰好需要 **3 份副本**（`diff[3]`）而不是 2 份？因为在任意时刻，全系统最多可能同时横跨三个相邻槽位：`diff[(index - 1 + 3) % 3]` 可能正被慢线程用于上一轮的收敛判断，`diff[index]` 正在被当前轮次累加与校验，而 `diff[(index + 1) % 3]` 则可以安全地提前清零为下一轮做好准备——三者互不干扰！
  - 在唯一保留的那 1 个屏障（红框标出）之前，所有线程已完成对 `diff[index]` 的累加并将下一轮槽位 `diff[(index + 1) % 3]` 清零；穿过该屏障后，所有线程安全读取完整的 `diff[index]` 判断是否 `break`，随后各自递增线程私有变量 `index = (index + 1) % 3` 直接进入下一轮。
- **普适的并行编程技巧**：**用轻微增加的内存占用（footprint）换取数据依赖的消除！**（Trade off footprint for removing dependencies!）

### Slide 73 · 两种编程模型下的网格求解器实现对比

![Slide 73：系统对比数据并行编程模型与共享地址空间模型在同步方式与通信机制上的异同](/assets/slides/lec04/slide-73.jpg)

本页从**同步**与**通信**两个核心维度总结对比了二维网格求解器在两种编程模型下的实现特征：

- **数据并行编程模型**（Data-parallel programming model）
  - **同步**（Synchronization）：
    - 单一逻辑控制流，但 `forall` 循环的各个迭代可由系统自动并行化（在 `forall` 循环体末尾带有**隐式屏障**）；
  - **通信**（Communication）：
    - 隐含在普通的内存加载与存储操作中（这一点与共享地址空间相同）；
    - 对于更复杂的通信模式，提供专门的**内置通信原语**（例如归约 `reduce`）。
- **共享地址空间模型**（Shared address space）
  - **同步**（Synchronization）：
    - 需要对共享变量实施**互斥保护**（例如通过锁 locks）；
    - 使用**屏障**（barriers）显式表达不同计算阶段之间的依赖关系；
  - **通信**（Communication）：
    - 隐含在对共享变量的内存加载与存储操作中。

| 对比维度 | 数据并行编程模型（Data-Parallel） | 共享地址空间模型（Shared Address Space） |
| :--- | :--- | :--- |
| **控制流与同步** | 单一逻辑控制流；`forall` 循环末尾隐含同步屏障 | 多线程 SPMD 并发；需显式使用锁实现互斥、使用屏障划分阶段 |
| **数据通信机制** | 隐式访存通信 + 内置集合通信原语（如 `reduce`） | 完全隐含在对共享变量的读/写访存操作中 |

### Slide 74 · 全讲总结

![Slide 74：第 4 讲核心总结——Amdahl 定律、构建并行程序的四大要素以及今日与后续关注焦点](/assets/slides/lec04/slide-74.jpg)

- **Amdahl 定律**（Amdahl's Law）
  - 并行化所能带来的总体最大加速比，从根本上受限于程序中**串行执行部分**所占的比例。
- **构建并行程序的四大要素**（Aspects of creating a parallel program）
  - **问题分解**（Decomposition）：拆解出可独立执行的工作；
  - **任务分配**（Assignment）：将工作指派给各个工作单元（workers）；
  - **编排**（Orchestration）：协调各工作单元对工作的处理、通信与同步；
  - **硬件映射**（Mapping to hardware）：将并发工作单元映射到物理硬件执行资源。
  - 在接下来的几讲中，我们将深入讨论如何在上述每一个阶段做出优秀的工程决策。
- **今日焦点**：识别（并重构）数据依赖（identifying dependencies）。
- **后续焦点**：发掘访存局部性、降低同步开销（identifying locality, reducing synchronization）。
