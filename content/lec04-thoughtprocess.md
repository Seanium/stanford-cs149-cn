本讲对应 Stanford CS149（Fall 2025）第 4 讲 **Parallelizing Code: The Programming Thought Process**（`04_progbasics.pdf`，共 74 页幻灯片）。前半部分延续第 3 讲，深入剖析 ISPC 的语言语义，重点强调**编程抽象（Abstraction）与底层实现（Implementation）**之间的边界；后半部分系统梳理编写与优化并行程序的四阶段方法论（分解、分配、编排、硬件映射）及 Amdahl 定律，并以经典的二维网格偏微分方程求解器（2D Grid Solver）为完整实战案例，逐步展示从依赖分析、红黑染色算法重构，到数据并行与共享地址空间（并对照消息传递模型）的完整并行化与同步调优过程。

---

## 一、ISPC 语义进阶：抽象与实现（Slides 1–27）

本讲涵盖两大核心议题：
1. **深入理解 ISPC 语义**（完成第 3 讲未尽内容），核心聚焦于**抽象 vs 实现**的区分；
2. **编写与优化并行程序的思维过程案例研究**，并在**数据并行（Data Parallel）**与**共享地址空间（Shared Address Space）**两种编程模型下分别演示。

### 1.1 回顾：ISPC 中的 `sinx()` 与 Gang 抽象（Slides 3–7）

在 C++ 主程序（`main.cpp`）与 ISPC 代码（`sinx.ispc`）协同执行 `sinx()` 的示例中，C++ 侧像调用普通函数一样调用 `ispc_sinx()`：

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

对应的 ISPC 实现采用**交错分配（Interleaved Assignment）**方式将数组元素映射到程序实例：

```cpp
// ISPC code: sinx.ispc
export void ispc_sinx(
   uniform int N,
   uniform int terms,
   uniform float* x,
   uniform float* result)
{
   // assume N % programCount = 0
   for (uniform int i=0; i<N; i+=programCount)
   {
    int idx = i + programIndex;
    float value = x[idx];
    float numer = x[idx] * x[idx] * x[idx];
    uniform int denom = 6;  // 3!
    uniform int sign = -1;
    for (uniform int j=1; j<=terms; j++)
    {
       value += sign * numer / denom;
       numer *= x[idx] * x[idx];
       denom *= (2*j+2) * (2*j+3);
       sign *= -1;
      }
      result[idx] = value;
   }
}
```

**SPMD（Single Program, Multiple Data）编程抽象**：
- 调用 ISPC 函数会派生出一个由 `programCount` 个 **ISPC 程序实例（program instances）**组成的 **Gang**（图示示例假设 `programCount = 8`，编号 0 到 7）；
- Gang 中的所有程序实例并发执行同一份 ISPC 代码；
- 每个程序实例拥有各自的局部变量副本（代码中未加 `uniform` 修饰的变量，即 `varying` 变量）；
- 当 ISPC 函数返回时，所有程序实例均已执行完毕，控制流回到 C++ 的单线程串行执行。

**ISPC 核心关键字语义**：
- `programCount`：当前 Gang 中同时执行的程序实例总数（`uniform` 值）；
- `programIndex`：当前程序实例在 Gang 中的编号（非 uniform 值，即 `varying` 类型）；
- `uniform`：类型修饰符，声明该变量在 Gang 内所有程序实例中具有完全相同的值。**使用 `uniform` 纯粹是为了性能优化，并非保证程序正确性所必需**。

在交错分配模式下（以 `programCount = 8` 为例），输出数组 `result` 的元素按步长 8 交错分配给 8 个实例：
- 实例 0（`programIndex = 0`）负责元素 `0, 8, 16, ...`；
- 实例 1（`programIndex = 1`）负责元素 `1, 9, 17, ...`；
- ……
- 实例 7（`programIndex = 7`）负责元素 `7, 15, 23, ...`。

![Slide 7：ISPC 使用 SIMD 指令实现 SPMD Gang 抽象。左侧为 C++ 调用 `ispc_sinx()` 代码及抽象/实现要点，右侧展示 `main()` 串行执行在进入 `ispc_sinx()` 时派生出 0–7 共 8 个并行实例、返回后恢复串行执行的控制流图。](/assets/images/thoughtprocess_s07.png)

**ISPC 编译器如何通过 SIMD 指令实现 Gang 抽象（Slide 7）**：
- 一个 Gang 中的程序实例数量等于底层硬件的 SIMD 宽度（或其小整数倍）；
- ISPC 编译器将 `.ispc` 源码编译为包含硬件 SIMD 指令的普通目标文件（`.o`）；
- C++ 代码按常规链接流程与该目标文件链接即可。

### 1.2 交错分配 vs 分块分配的底层 SIMD 调度差异（Slides 8–11）

如果改用**分块分配（Blocked Assignment）**来编写 `sinx()`（`ispc_sinx_v2`），每个程序实例处理一段连续区间：

```cpp
// ISPC code: sinx.ispc (version 2: blocked assignment)
export void ispc_sinx_v2(
   uniform int N,
   uniform int terms,
   uniform float* x,
   uniform float* result)
{
   // assume N % programCount = 0
   uniform int count = N / programCount;
   int start = programIndex * count;
   for (uniform int i=0; i<count; i++)
   {
    int idx = start + i;
    float value = x[idx];
    float numer = x[idx] * x[idx] * x[idx];
    uniform int denom = 6;  // 3!
    uniform int sign = -1;
    for (uniform int j=1; j<=terms; j++)
    {
       value += sign * numer / denom;
       numer *= x[idx] * x[idx];
       denom *= (j+3) * (j+4); // 注：原幻灯片 Slide 8 笔误，泰勒级数阶乘递推应为 (2*j+2)*(2*j+3)
       sign *= -1;
      }
      result[idx] = value;
   }
}
```

尽管两种写法在 SPMD 逻辑上都完成了全部 $N$ 个元素的计算，但在映射到硬件 SIMD 通道执行时，二者的访存指令效率截然不同（以 `programCount = 8` 为例）：

| 对比维度 | 交错分配（Interleaved，Slide 10） | 分块分配（Blocked，Slide 11） |
| :--- | :--- | :--- |
| **各实例在 `i=0` 时刻访问的索引** | `0, 1, 2, 3, 4, 5, 6, 7` | `0, 8, 16, 24, 32, 40, 48, 56`（假设 `count=8`） |
| **各实例在 `i=1` 时刻访问的索引** | `8, 9, 10, 11, 12, 13, 14, 15` | `1, 9, 17, 25, 33, 41, 49, 57` |
| **内存布局特征** | 同一时钟周期 8 个通道访问**连续内存地址** | 同一时钟周期 8 个通道访问**非连续跨步地址** |
| **底层 x86 AVX2 指令** | 单条打包向量加载指令 `vmovaps`（对应 `_mm256_load_ps()`） | 代价更高的聚集加载指令 `vgatherdps`（对应 `_mm256_i32gather_ps()`） |
| **性能表现** | 极高带宽利用率、单指令完成 | 指令更复杂、延迟高、吞吐显著下降 |

### 1.3 使用 `foreach` 提升抽象层级（Slides 12–14）

ISPC 提供了核心语言构造 `foreach`，让程序员无需手动用 `programIndex` 和 `programCount` 编写迭代分配逻辑：

```cpp
// ISPC code: sinx.ispc (using foreach)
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
    uniform int denom = 6;  // 3!
    uniform int sign = -1;
    for (uniform int j=1; j<=terms; j++)
    {
       value += sign * numer / denom;
       numer *= x[i] * x[i];
       denom *= (2*j+2) * (2*j+3);
       sign *= -1;
      }
      result[i] = value;
   }
}
```

- `foreach` 声明了一组**并行循环迭代**：程序员表达的是“**整个 Gang（而非单个实例）需要共同完成迭代 $0$ 到 $N-1$**”；
- **ISPC 的底层实现**负责决定如何将这些迭代分配给 Gang 中的各个程序实例。

![Slide 13：`foreach (i = 0 ... N)` 抽象对应的四种合法实现策略，涵盖单实例串行执行、静态交错分配、静态分块分配，以及基于原子加操作的动态迭代分配。](/assets/images/thoughtprocess_s13.png)

同一段 `foreach` 抽象代码，编译器/运行时可以采用多种完全符合语义的实现方式（Slide 13）：

```cpp
// 抽象代码：
foreach (i = 0 ... N)
{
   // do work for iteration i here...
}

// 实现 1：由 0 号程序实例串行执行所有迭代
// （注：原幻灯片代码此处写作 programCount == 0，实为 programIndex == 0 之笔误）
if (programCount == 0) {
   for (int i=0; i<N; i++) {
     // do work for iteration i here...
  }
}

// 实现 2：交错分配迭代到程序实例（当前 ISPC 默认高效实现）
// assume N % programCount = 0
for (uniform int loop_i=0; loop_i<N; loop_i+=programCount)
{
  int i = loop_i + programIndex;
  // do work for iteration i here...
}

// 实现 3：分块分配迭代到程序实例
// assume N % programCount = 0
uniform int count = N / programCount;
int start = programIndex * count;
for (uniform int loop_i=0; loop_i<count; loop_i++)
{
    int i = start + loop_i;
    // do work for iteration i here...
}

// 实现 4：基于原子计数器的动态分配
uniform int nextIter;
if (programCount == 0) // 同上，语义上应为 programIndex == 0
  nextIter = 0;
int i = atomic_add_local(&nextIter, 1);
while (i < N) {
  // do work for iteration i here...
  i = atomic_add_local(&nextIter, 1);
}
```

在许多简单场景下，使用 `foreach` 使程序员得以**围绕迭代本身而非底层并行执行细节来思考**，写出的代码几乎和串行程序一样直观（Slide 14）：

```cpp
export void ispc_function(
   uniform int    N,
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

### 1.4 正确性边界、未定义行为与跨实例归约（Slides 15–19）

**示例 A：合法的无冲突映射 `absolute_repeat`（Slide 15）**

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
        y[2*i] = -x[i];
     else
        y[2*i] = x[i];
     y[2*i+1] = y[2*i];
   }
}

// main C++ code:
const int N = 1024;
float* x = new float[N/2];
float* y = new float[N];
// initialize N/2 elements of x here
// call ISPC function
absolute_repeat(N/2, x, y);
```

该程序计算 `x` 中每个元素的绝对值，并将其重复写入输出数组 `y` 的相邻两个位置 `y[2*i]` 和 `y[2*i+1]`。不同迭代 `i` 写入的地址互不相交，语义明确且安全。

**示例 B：存在写冲突的未定义程序 `shift_negative`（Slide 16）**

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
       y[i-1] = x[i];
     else
       y[i] = x[i];
   }
}

// main C++ code:
const int N = 1024;
float* x = new float[N];
float* y = new float[N];
// initialize N elements of x
// call ISPC function
shift_negative(N, x, y);
```

**该程序的输出是未定义的（Undefined）！** 因为多个并行迭代可能写入同一内存地址（例如若 `x[k] >= 0` 且 `x[k+1] < 0`，则迭代 `k` 写 `y[k]`，迭代 `k+1` 也写 `y[k]`），而 `foreach` 不保证迭代的执行先后顺序。

**示例 C：数组求和中的编译期类型错误（Slide 17）**

以下两种错误写法都会直接触发编译期类型错误：

```cpp
// 错误写法 1：
export uniform float sum_incorrect_1(
   uniform int N,
   uniform float* x)
{
   float sum = 0.0f;       // sum 是 varying float（每个程序实例一份独立变量）
   foreach (i = 0 ... N)
   {
      sum += x[i];
   }
   return sum;             // 编译错误：无法把多个实例的多份副本作为单个 float 返回给 C++ 调用方
}

// 错误写法 2：
export uniform float sum_incorrect_2(
   uniform int N,
   uniform float* x)
{
   uniform float sum = 0.0f; // sum 是 uniform float（所有实例共享唯一一份变量）
   foreach (i = 0 ... N)
   {
      sum += x[i];           // 编译错误：x[i] 在各实例值不同，无法确定把哪个值累加进单一 uniform 变量
   }
   return sum;
}
```

**示例 D：正确的数组求和与等价 AVX 实现（Slide 18）**

正确做法是让每个实例先在私有的 `varying` 变量 `partial` 中无通信地累加局部和，循环结束后再调用 ISPC 跨实例通信原语 `reduce_add()` 计算总和（返回 `uniform float`）：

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

上述 ISPC 代码在底层的执行方式与下面使用 AVX 内联函数编写的 C 代码高度等价（课程自测题：如果能完全理解为何该 AVX 代码正确实现了 ISPC Gang 抽象的语义，就说明已经扎实掌握了 ISPC）：

```cpp
float sum_summary_AVX(int N, float* x) {
  float tmp[8];  // assume 16-byte (or 32-byte for AVX) alignment
  __m256 partial = _mm256_broadcast_ss(0.0f);
  for (int i=0; i<N; i+=8)
    partial = _mm256_add_ps(partial, _mm256_load_ps(&x[i]));
  _mm256_store_ps(tmp, partial);
  float sum = 0.f;
  for (int i=0; i<8; i++)
    sum += tmp[i];
  return sum;
}
```

**ISPC 常用跨程序实例通信原语（Slide 19）**：
- 求 Gang 内所有程序实例某变量之和：`uniform int64 reduce_add(int32 x);`
- 求 Gang 内所有程序实例某变量之最小值：`uniform int32 reduce_min(int32 a);`
- 将指定索引实例的值广播给 Gang 内所有实例：`int32 broadcast(int32 value, uniform int index);`
- 循环移位，将实例 `i` 的值传递给实例 `(i + offset) % programCount`：`int32 rotate(int32 value, uniform int offset);`

### 1.5 SPMD 抽象 vs SIMD 实现、ISPC Tasks 与高层抽象演进（Slides 20–27）

**ISPC 的抽象与实现分离（Slides 20–21）**：
- **SPMD 编程模型（抽象）**：程序员在逻辑上认为“运行一个 Gang 就是派生 `programCount` 条各自拥有不同 `programIndex` 的逻辑指令流”，代码按此抽象编写；调用 SPMD 函数时单线程控制流分叉为多条并发逻辑线程，返回后汇合为单线程。
- **SIMD 实现（底层）**：ISPC 编译器生成矢量指令（如 x86 AVX2、ARM NEON）来执行 Gang 的逻辑，并通过**向量通道掩码（masking vector lanes）**自动处理条件控制流分支（正如作业 1 中手工做的那样）。
- **语义上的微妙之处**：ISPC 将 SPMD 抽象与 `uniform` 类型结合，允许底层硬件实现细节在必要时“适度透出”抽象层，以换取极致性能。

**ISPC Tasks 实现多核并行（Slide 22）**：
- ISPC 的 **Gang 抽象**通过 SIMD 指令仅运行在 **CPU 单个核心的一个线程**上；因此前面所有代码在 4 核机器上都只会用到其中 1 个核心。
- 为了利用多核 CPU，ISPC 提供了另一层抽象——**`task`**（将在 Assignment 1 中深入使用）。

**低层原语的双刃剑与跨实例协同（Slides 23–24）**：
- ISPC 属于较底层的并行语言：由于暴露了 `programIndex` 和 `programCount`，程序员既可能写出结果未定义或仅在特定 `programCount` 下正确的代码，也能表达极高技巧的跨实例协同算法。
- 例如下面这段代码利用 `shift()` 在 $\log_2(8) = 3$ 步内完成 8 个数组元素的连乘归约（假设 Gang 大小为 8）：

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
   if (programIndex % 4 == 0) {
     val1 = val1 * val2;
   }
   val2 = shift(val1, 4);
   if (programIndex % 8 == 0) {
     *result = val1 * val2;
   }
}
```

**向更高层的数据并行抽象演进（Slides 25–26）**：
- **更高级语言设计 1（隐去 `programIndex`/`programCount`）**：如果语言不允许访问 `programIndex` 和 `programCount`，只允许程序员使用 `foreach`，那么程序员几乎无需关心“程序实例”的存在——并且 `foreach` 之外的所有变量和逻辑自然全为 `uniform`（因为外部只有单一逻辑控制流，不存在区分不同实例的来源）。
- **更高级语言设计 2（集合映射 `map`，隐去循环与显式索引）**：甚至不允许显式数组索引，直接对集合（Collection）的每个元素调用算子函数，正如 NumPy、PyTorch 等现代框架的做法：

```cpp
// 抽象集合 map 模型
float doWork(float x) {
  // do work here to compute result from x
}
Collection x;  // data structure of N
// invoke doWork for all elements of x, placing results in collection y
Collection y = map(doWork, x);
```

```python
# NumPy 中的向量化集合映射
import numpy as np
def addOne(i):
    return i + 1
mapAddOne = np.vectorize(addOne)
X = np.arange(15)       # [0, 1, 2, 3, ...]
Y = np.arange(15)       # [0, 1, 2, 3, ...]
Z = X + Y               # [0, 2, 4, 6, ...]
Zplus1 = mapAddOne(Z)   # [1, 3, 5, 7, ...]
```

**第一部分小结（Slide 27）**：编程模型提供了组织并行程序的思维方式；其提供的**抽象允许多种合法的底层实现**。在本课程接下来的所有学习中，都应时刻区分**抽象（Abstraction）与实现（Implementation）**。

---

## 二、编写与优化并行程序的四步思维过程（Slides 28–44）

构建一个高性能并行程序的核心思考路径包含三个要点：
1. **识别可以并行执行的工作**；
2. **划分工作（以及与工作关联的数据）**；
3. **管理数据访问、通信与同步**。

常见的优化目标是最大化**加速比（Speedup）**（对于固定计算量）：

$$\text{Speedup}(P\text{ processors}) = \frac{\text{Time}(1\text{ processor})}{\text{Time}(P\text{ processors})}$$

> 其他常见目标还包括：追求更高的能效/面积效率/成本效率，或利用多机聚合内存求解单机无法容纳的更大规模问题。

### 2.1 并行化四阶段经典框架（Slide 30）

借鉴 Culler、Singh 与 Gupta 经典教材《Parallel Computer Architecture》的体系，将一个待求解问题转化为并行机器上的高效执行包含四个阶段：

```text
待解问题 (Problem to solve)
   │  [1. 分解 Decomposition]
   ▼
子问题 / 任务 (Subproblems, a.k.a. "tasks", "work to do")
   │  [2. 分配 Assignment]
   ▼
并行工作线程 / 执行单元 (Parallel Threads / "workers")
   │  [3. 编排 Orchestration]
   ▼
并行程序 (Parallel program: communicating threads)
   │  [4. 硬件映射 Mapping / Assignment to hardware resources]
   ▼
并行机器上的物理执行 (Execution on parallel machine)
```

需要特别指出的是：**这四个阶段的职责可以由程序员承担，也可以由系统（编译器、运行时、操作系统或硬件）承担，或由二者共同承担**。

### 2.2 阶段一：问题分解（Decomposition）与 Amdahl 定律（Slides 31–38）

**问题分解的核心任务**：将问题拆分为可并行执行的任务（tasks）；总体原则是至少创建足够多的任务，以保持机器上所有执行单元持续繁忙。**分解阶段最核心的挑战在于识别依赖关系（或确认不存在依赖关系）**。

#### Amdahl 定律（Amdahl's Law）
设 $S$ 为串行程序中**本质上不可并行（受依赖约束必须串行执行）**的工作占比，则在 $P$ 个处理器上可获得的最大理论加速比为：

$$\text{Speedup}(P) = \frac{1}{S + \frac{1 - S}{P}} \le \frac{1}{S}$$

#### 两步图像计算案例（Slides 33–35）
考虑对一张 $N \times N$ 图像执行两步计算：
- **Step 1**：将所有像素亮度乘以 2（每个像素独立计算，串行耗时 $\approx N^2$）；
- **Step 2**：计算所有像素的平均值（串行耗时 $\approx N^2$）。
- **串行总时间**：$T(1) = 2N^2$。

1. **初次并行尝试（仅并行化 Step 1）**：
   - Step 1 并行耗时 $N^2/P$；Step 2 保持串行耗时 $N^2$；
   - 总加速比：
     $$\text{Speedup}(P) = \frac{2N^2}{N^2/P + N^2} = \frac{2}{1 + 1/P} < 2$$
   - 由于 $S = 0.5$，无论增加多少处理器，加速比永远无法突破 $2\times$。

2. **进一步并行化 Step 2（分治求局部和 + 串行合并）**：
   - Step 1 并行耗时 $N^2/P$；
   - Step 2 各处理器并行计算各自区域的局部和（耗时 $N^2/P$），再串行合并这 $P$ 个局部和（耗时 $P$，这就是并行算法引入的额外开销）；
   - 总加速比：
     $$\text{Speedup}(P) = \frac{2N^2}{N^2/P + N^2/P + P} = \frac{P}{1 + \frac{P^2}{2N^2}}$$
   - 当 $N \gg P$ 时，$\text{Speedup}(P) \to P$，接近理想线性加速。

#### 大规模并行机器上的微小串行区效应（Slides 36–37）
- 当 $S = 0.1$ 时，最大加速比上限仅 $10\times$；$S = 0.05$ 时上限 $20\times$；$S = 0.01$ 时上限 $100\times$。
- **Summit 超算实例**：Summit 拥有 $27{,}648$ 块 GPU $\times 5{,}376$ 个 ALU/GPU $= 148{,}635{,}648$ 个单精度 ALU，可同时执行约 1.48 亿次单精度运算。但如果应用中仅仅存在 **$0.1\%$（$S = 0.001$）的串行代码**，即使动用整台超算，最大理论加速比也被严格限制在：
  $$\text{Speedup}_{\max} \le \frac{1}{0.001} = 1000\times$$

#### 谁来负责分解？（Slide 38）
在绝大多数情况下，**分解由程序员负责**。串行程序的自动分解至今仍是极具挑战性的研究难题：编译器难以在编译期精确分析复杂指针别名或**数据相关依赖（data-dependent dependencies）**。尽管研究者在简单规则循环嵌套上取得了一定进展，但面向复杂通用代码的“魔法自动并行化编译器”尚未问世。

### 2.3 阶段二：任务分配（Assignment）（Slides 39–42）

**任务分配**是指将分解出的任务（tasks）指派给工作单元（workers，例如操作系统线程、ISPC 程序实例、SIMD 向量通道等）。
- **核心目标**：实现良好的**负载均衡（workload balance）**，并**降低通信开销（communication costs）**；
- **分配时机**：可分为**静态分配（static，运行前确定）**与**动态分配（dynamic，运行期按需领取）**；
- 尽管分解通常由程序员完成，但许多并行语言与运行时系统会接管分配职责。

**示例 1：使用 C++11 线程进行程序员手动静态分块分配（Slide 40）**

```cpp
void my_thread_start(int N, int terms, float* x, float* result) {
  sinx(N, terms, x, result); // do work
}

void parallel_sinx(int N, int terms, float* x, float* result) {
    int half = N / 2;

    // launch thread to do work on first half of array
    std::thread t1(my_thread_start, half, terms, x, result);
    // do work on second half of array in main thread
    sinx(N - half, terms, x + half, result + half);
    t1.join();
}
```
此处循环迭代的分解与分块分配（前半数组给子线程 `t1`，后半数组给主线程）均由程序员手动编写并静态决定。

**示例 2：ISPC 中的手动静态分配 vs 系统管理分配（Slide 41）**

```cpp
// 左：程序员手动静态交错分配
export void ispc_sinx_interleaved(
   uniform int N,
   uniform int terms,
   uniform float* x,
   uniform float* result)
{
   // assumes N % programCount = 0
   for (uniform int i=0; i<N; i+=programCount)
   {
    int idx = i + programIndex;
    float value = x[idx];
    float numer = x[idx] * x[idx] * x[idx];
    uniform int denom = 6;  // 3!
    uniform int sign = -1;
    for (uniform int j=1; j<=terms; j++)
    {
       value += sign * numer / denom;
       numer *= x[idx] * x[idx];
       denom *= (2*j+2) * (2*j+3);
       sign *= -1;
      }
      result[idx] = value; // 注：原幻灯片写作 result[i] = value，语义上应为 result[idx]
   }
}

// 右：通过 foreach 将独立工作暴露给系统，由系统管理分配
// （抽象允许动态分配，当前 ISPC 实现采用与左侧相同的静态交错策略）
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
    uniform int denom = 6;  // 3!
    uniform int sign = -1;
    for (uniform int j=1; j<=terms; j++)
    {
       value += sign * numer / denom;
       numer *= x[i] * x[i];
       denom *= (2*j+2) * (2*j+3);
       sign *= -1;
      }
      result[i] = value;
   }
}
```

**示例 3：使用 ISPC Tasks 实现运行时动态分配（Slide 42）**

```cpp
void foo(uniform float* input,
         uniform float* output,
         uniform int N)
{
  // create a bunch of tasks
  launch[100] my_ispc_task(input, output, N);
}
```
在底层实现上，ISPC 运行时维护一个任务列表（`task 0, task 1, ..., task 99`）与指向下一个待领任务的指针 `Next task ptr`，以及一组后台工作线程（如 `Worker thread 0..3`）。每当某个工作线程完成当前任务后，便从任务列表中动态认领下一个未完成任务，整个过程对程序员透明。

### 2.4 阶段三：编排（Orchestration）（Slide 43）

编排阶段负责组织并发工作单元之间的协作细节，具体包括：
- **构造通信机制**（Structuring communication）；
- **在必要处加入同步原语**以保证数据依赖不被破坏；
- **组织内存中的数据结构布局**；
- **调度任务执行次序**。

**核心目标**：降低通信与同步代价、保持数据引用的时间与空间局部性、压缩运行时额外开销。**底层机器特性直接左右编排决策**——例如如果目标机器的同步原语非常昂贵，程序员就需要设计更稀疏的同步频率。

### 2.5 阶段四：硬件映射（Mapping / Assignment to Hardware）（Slide 44）

硬件映射负责将逻辑上的工作线程（workers）绑定到物理硬件执行单元上，具体可由不同层次完成：
1. **操作系统负责映射**：将软件线程映射到某颗 CPU 核心的硬件执行上下文（HW execution context）；
2. **编译器负责映射**：将 ISPC 程序实例映射到 SIMD 向量指令通道（vector lanes）；
3. **硬件调度器负责映射**：将 CUDA 线程块（Thread Blocks）映射到 GPU 的流式多处理器核心（SM）。

硬件映射包含两类极具价值的策略权衡：
- **将协作紧密的相关线程（cooperating threads）放在同一核心**：最大化缓存局部性与数据共享，最小化跨核通信与同步延迟；
- **将特征互补的无关线程（unrelated threads）放在同一核心**：例如将一个访存带宽受限（bandwidth-limited）线程与一个计算受限（compute-limited）线程共置，以更充分地压榨硬件执行部件利用率。

---

## 三、完整实战案例：二维网格 PDE 求解器（Slides 45–74）

本案例同样取材自 Culler、Singh 与 Gupta 教材：在一个 $(N+2) \times (N+2)$ 的二维网格上求解偏微分方程（PDE），四周最外圈为固定边界，内部 $N \times N$ 网格点采用迭代式 **Gauss-Seidel 扫描（Sweeps）**直至收敛。

### 3.1 串行算法与五点模板（Slides 46–47）

每个内部网格点 `A[i,j]` 按上下左右及自身五个点的均值更新：

```cpp
const int n;
float* A;                    // assume allocated for grid of N+2 x N+2 elements

void solve(float* A) {
  float diff, prev;
  bool done = false;
  while (!done) {                       // outermost loop: iterations
    diff = 0.f;
    for (int i=1; i<=n; i++) {          // iterate over non-border points of grid（原幻灯片写作 i<n 简写）
      for (int j=1; j<=n; j++) {
        prev = A[i,j];
        A[i,j] = 0.2f * (A[i,j] + A[i,j-1] + A[i-1,j] +
                                  A[i,j+1] + A[i+1,j]);
        diff += fabs(A[i,j] - prev);    // compute amount of change
      }
    }

    if (diff/(n*n) < TOLERANCE)         // quit if converged
      done = true;
  }
}
```

### 3.2 第一步：依赖识别与波前并行性的局限（Slides 48–49）

在单次 `while (!done)` 迭代内部，按行主序从左到右、从上到下原地更新 `A[i,j]` 时，`A[i,j-1]` 与 `A[i-1,j]` 已经在本轮迭代中被更新过，而 `A[i,j+1]` 与 `A[i+1,j]` 仍是上一轮的值。因此本轮迭代内存在严格的网格数据依赖：
- **行内依赖**：每个元素依赖其左侧相邻元素 `A[i,j-1]`；
- **行间依赖**：每一行依赖其上一行对应元素 `A[i-1,j]`。

![Slide 48：单次 Gauss-Seidel 迭代内 $(N+2)\times(N+2)$ 网格的数据依赖图。红色向右箭头表示行内左邻依赖，红色向下箭头表示行间上邻依赖。](/assets/images/thoughtprocess_s48.png)

观察依赖图可以发现：**沿反对角线（diagonals）方向的网格点彼此没有依赖，可以并行更新**（Slide 49）：
- **可能策略**：将同一反对角线上的点划分为任务并行更新，完成后推进到下一条反对角线；
- **优点**：确实发掘出了严格保持原串行顺序语义的并行性；
- **缺点**：极难高效利用——计算起始与结束阶段的对角线极短，**并行度严重不足**；而且每处理完一条对角线就需要一次全局同步，**同步过于频繁**。

### 3.3 算法重构：红黑着色（Red-Black Coloring）（Slides 50–51）

既然严格遵守原始遍历顺序会让并行化寸步难行，一个在并行计算中极为常见且高效的思路是：**借助领域知识修改算法更新顺序，换取极佳的并行友好性**。

基于对 Gauss-Seidel 数值收敛性质的领域认知，改变网格点更新顺序虽然会导致每轮迭代产生的中间浮点数值与原始串行版本不同，但算法依然能够稳定收敛到满足误差阈值 `TOLERANCE` 的同一物理解。

![Slide 51：通过棋盘格红黑染色重排网格更新顺序。每个红点仅依赖其上下左右四个黑点邻居，从而实现所有红点全并行更新、随后所有黑点全并行更新的两阶段迭代。](/assets/images/thoughtprocess_s51.png)

**红黑染色（Red-Black Coloring）重排策略**：
将二维网格按棋盘格交替染为红色与黑色，使得**任意红点的上下左右 4 个邻居均为黑点，任意黑点的上下左右 4 个邻居均为红点**：
1. **并行更新所有红点**（彼此完全独立，无任何依赖）；
2. **等待所有红点更新完成后**，尊重黑点对新红点的依赖，**并行更新所有黑点**；
3. **重复上述过程直至收敛**。

### 3.4 任务分配与通信开销对比（Slides 52–54）

引入红黑染色后，完整的单轮迭代执行与通信依赖流程为（Slide 53）：
1. 各处理器并行更新各自区域内的红点；
2. 等待所有处理器完成红点更新（Wait / Barrier）；
3. 将更新后的红点边界数据通信给相邻处理器；
4. 各处理器并行更新各自区域内的黑点；
5. 等待所有处理器完成黑点更新（Wait / Barrier）；
6. 将更新后的黑点边界数据通信给相邻处理器；
7. 循环往复。

关于如何将网格分配给各个处理器（如按连续行分块 **Blocked**、按行交错 **Interleaved**、或二维分块 **2D Blocked**，Slide 52 & 54）：
- **哪一种最好？取决于目标系统的硬件架构与通信代价**；
- 就通信总量而言，**分块分配（Blocked assignment）显著优于交错分配**：在连续行分块下，处理器 `P2` 每轮只需接收上下相邻两行边界元素；而在交错分配下，几乎每一行的上下邻居都归属其他处理器，需要跨处理器传输海量数据。

### 3.5 实现方式一：数据并行模型（Slides 56–57）

在数据并行（Data-Parallel）模型下表达该求解器（为简化伪代码，此处仅展示红点更新阶段）：

```cpp
const int n;
float* A = allocate(n+2, n+2);   // allocate grid

void solve(float* A) {
   bool done = false;
   float diff = 0.f;
   while (!done) {
     diff = 0.f; // 注：每轮收敛误差需清零重置
     for_all (red cells (i,j)) {
         float prev = A[i,j];
         A[i,j] = 0.2f * (A[i-1,j] + A[i,j-1] + A[i,j] +
                          A[i+1,j] + A[i,j+1]);
         reduceAdd(diff, abs(A[i,j] - prev));
     }

     if (diff/(n*n) < TOLERANCE)
       done = true;
   }
}
```

分析各阶段职责划分：
- **分解（Decomposition）**：由程序员通过 `for_all` 显式指明每个红点网格元素的更新构成独立工作；
- **分配（Assignment）**：交给系统（编译器/运行时）决定，对程序员隐藏；
- **编排（Orchestration）**：由系统全权管理——`for_all` 代码块结束处带有**隐式屏障（implicit wait）**，确保所有工作单元完成后再回到主控逻辑；全局误差累加由内置通信原语 `reduceAdd` 自动完成。

### 3.6 实现方式二：共享地址空间（SPMD Threads）与同步基础（Slides 58–67）

在共享地址空间（Shared Address Space + SPMD 执行模型）下，所有线程并发执行同一个 `solve()` 函数，**程序员必须显式负责线程同步**：
- **锁（Locks）**：提供互斥访问（mutual exclusion），保证同一时刻最多只有一个线程进入临界区；
- **屏障（Barriers）**：所有参与线程都必须到达屏障点后，才能继续向后执行。

#### 共享地址空间通信与互斥原理回顾（Slides 61–67）

在共享地址空间抽象中，线程通过读写共享变量隐式完成通信（例如 Thread 1 执行 `x = 1;`，Thread 2 轮询 `while (x == 0) {}` 后读取 `x`；幻灯片中常将其形象比喻为所有人皆可读写的公共布告栏）。

当多个线程并发修改同一共享变量（如执行 `x++`）时，若无互斥保护，底层三条机器指令（Load → Add → Store）的交错执行将导致**更新丢失（Lost Update）**：

| 时序步骤 | Thread 1 指令 | Thread 2 指令 | 寄存器与内存 `x` 状态（初始 `x = 0, r2 = 1`） |
| :--- | :--- | :--- | :--- |
| 1 | `r1 <- x` | | T1 读入 `x = 0` 到私有 `r1` |
| 2 | | `r1 <- x` | T2 同样读入 `x = 0` 到私有 `r1` |
| 3 | `r1 <- r1 + r2` | | T1 将私有 `r1` 变为 1 |
| 4 | | `r1 <- r1 + r2` | T2 将私有 `r1` 变为 1 |
| 5 | `x <- r1` | | T1 将 1 写回内存 `x` |
| 6 | | `x <- r1` | T2 将 1 写回内存 `x`（最终 `x = 1` 而非 `2`！） |

因此，上述“读-改-写（Read-Modify-Write）”三指令序列必须作为一个不可分割的**原子操作（atomic）**执行。常用原子性保障机制包括（Slide 66）：
1. **互斥锁临界区**：`mylock.lock(); /* critical section */ mylock.unlock();`
2. **硬件原子读-改-写内联函数**：`atomicAdd(x, 10);`
3. **语言级原生原子代码块**：`atomic { /* critical section */ }`

**共享地址空间模型小结（Slide 67）**：线程通过读写共享地址空间中的变量进行**隐式通信**，并结合锁、屏障等同步原语协调访问；它是串行编程模型的自然延伸。

### 3.7 共享地址空间求解器的逐步演进与同步优化（Slides 60, 68–72）

#### 版本 A：内层循环高频加锁的反面案例（Slide 68）

```cpp
// 全局共享变量（所有线程可见）
int     n;               // grid size
bool    done = false;
float   diff = 0.0;
LOCK    myLock;
BARRIER myBarrier;
float* A = allocate(n+2, n+2);  // allocate grid

// 所有线程以 SPMD 方式并发执行 solve()
void solve(float* A) {
   float myDiff;
   int threadId = getThreadId();
   int myMin = 1 + (threadId * n / NUM_PROCESSORS);
   int myMax = myMin + (n / NUM_PROCESSORS);

   while (!done) {
     float myDiff = 0.f;
     diff = 0.f;
     barrier(myBarrier, NUM_PROCESSORS);
     for (j = myMin; j < myMax; j++) {
        for (i = red cells in this row) {
           float prev = A[i,j];
           A[i,j] = 0.2f * (A[i-1,j] + A[i,j-1] + A[i,j] + A[i+1,j] + A[i,j+1]);
           LOCK(myLock);
           diff += abs(A[i,j] - prev);
           UNLOCK(myLock);
        }
     }
     barrier(myBarrier, NUM_PROCESSORS);
     if (diff/(n*n) < TOLERANCE)            // check convergence, all threads get same answer
         done = true;
     barrier(myBarrier, NUM_PROCESSORS);
   }
}
```

**严重性能缺陷**：每次更新单个网格点 `(i,j)` 都要对全局锁 `myLock` 执行一次加锁/解锁！所有线程会在 `myLock` 上剧烈争用，导致整个计算退化为串行执行，且锁开销远超浮点计算本身。

#### 版本 B：局部累加私有化（消除锁争用，Slides 60 & 69）

优化方法：每个线程先将误差增量累加到**线程私有的局部变量 `myDiff`** 中，等整块网格扫描完毕后，每轮每线程仅加锁一次汇总到全局 `diff`：

```cpp
int     n;               // grid size
bool    done = false;
float   diff = 0.0;
LOCK    myLock;
BARRIER myBarrier;
float* A = allocate(n+2, n+2);

void solve(float* A) {
   float myDiff;
   int threadId = getThreadId();
   int myMin = 1 + (threadId * n / NUM_PROCESSORS);
   int myMax = myMin + (n / NUM_PROCESSORS);

   while (!done) {
     myDiff = 0.f;
     diff = 0.f;
     barrier(myBarrier, NUM_PROCESSORS);         // Barrier #1
     for (j = myMin; j < myMax; j++) {
        for (i = red cells in this row) {
           float prev = A[i,j];
           A[i,j] = 0.2f * (A[i-1,j] + A[i,j-1] + A[i,j] + A[i+1,j] + A[i,j+1]);
           myDiff += abs(A[i,j] - prev);
        }
     }
     lock(myLock);
     diff += myDiff;
     unlock(myLock);
     barrier(myBarrier, NUM_PROCESSORS);         // Barrier #2
     if (diff/(n*n) < TOLERANCE)                 // check convergence, all threads get same answer
         done = true;
     barrier(myBarrier, NUM_PROCESSORS);         // Barrier #3
   }
}
```

#### 深度解析：为何上述代码需要三个 Barrier？（Slides 70–71）

屏障（Barrier）是一种保守的依赖表达方式，将计算划分为严格有序的阶段——屏障之前所有线程的全部计算必须在任何线程越过屏障之前完成：
- **Barrier #1（紧跟 `diff = 0.f` 之后）**：防止速度快的线程率先算完网格并执行 `diff += myDiff`，随后慢线程才刚执行到循环开头的 `diff = 0.f`，把快线程辛辛苦苦累加的 `diff` 覆盖清零！
- **Barrier #2（紧跟 `diff += myDiff` 之后）**：确保所有线程均已完成网格更新与局部误差汇总，这样每个线程随后读取全局 `diff` 做收敛判定时，读到的都是完整一致的全局误差总和（同时确保跨线程边界网格更新可见）。
- **Barrier #3（紧跟收敛判定 `if (...) done = true;` 之后）**：防止快线程判定未收敛后抢先进入下一轮 `while (!done)` 循环执行 `diff = 0.f`，冲掉慢线程尚未读取用于本轮收敛判定的 `diff`（同时也防止快线程提前修改下一轮共享变量导致竞态）。

#### 版本 C：空间换同步——使用 `diff[3]` 缩减为每轮 1 个 Barrier（Slide 72）

能否消除多余的屏障？核心思路是：**通过为连续迭代轮次使用不同的 `diff` 变量副本，打破迭代间对同一共享变量的反依赖（以极小内存占用换取同步开销大幅下降）**：

```cpp
int     n;               // grid size
bool    done = false;
LOCK    myLock;
BARRIER myBarrier;
float diff[3];           // global diff, but now 3 copies
float *A = allocate(n+2, n+2);

void solve(float* A) {
  float myDiff;          // thread local variable
  int index = 0;         // thread local variable
  diff[0] = 0.0f;
  barrier(myBarrier, NUM_PROCESSORS);  // one-time only: just for init
  while (!done) {
    myDiff = 0.0f;
    //
    // perform computation (accumulate locally into myDiff)
    //
    lock(myLock);
    diff[index] += myDiff;             // atomically update global diff
    unlock(myLock);
    diff[(index+1) % 3] = 0.0f;        // pre-clear slot for NEXT iteration
    barrier(myBarrier, NUM_PROCESSORS);
    if (diff[index]/(n*n) < TOLERANCE)
      break;
    index = (index + 1) % 3;
  }
}
```

通过维护 3 个轮换槽位 `diff[0..2]`：当前轮次 `index` 正在累加与读取，下一个槽位 `(index+1)%3` 在屏障前提前清零准备给下一轮使用，而上一轮残留的 `(index+2)%3` 此时可能仍有慢线程刚刚退出读取——三槽位循环彻底解除了相邻迭代之间关于 `diff` 清零与读取的冲突，将每轮的 3 个 Barrier 精简为仅 1 个 Barrier！

---

### 3.8 补充对照：消息传递模型（Message Passing / Ghost Cell）实现（Culler-Singh-Gupta 原典对照）

为了完整建立三种经典并行编程模型的横向对比（与第 3 讲及 Culler-Singh-Gupta 原书第 2 章保持一致），下面给出同一二维网格求解器在**消息传递（Message Passing，如 MPI）**模型下的典型编排方式。

在消息传递模型中，各进程拥有**完全独立的私有地址空间**，进程 `pid` 仅分配自己负责的局部网格块 `myA`（高度为 $N/P + 2$，其中第 `0` 行和第 `N/P + 1` 行称为**幽灵行 / Halo Row / Ghost Cells**，用于缓存上下邻居进程传来的边界数据）：

```cpp
// 消息传递模型（Message Passing）伪代码对照（1D 按行分块，仅示单阶段扫描）
int pid = getProcessId();
int rows = n / NUM_PROCESSORS;
float* myA = allocate(rows + 2, n + 2); // 含上下各 1 行 Ghost Row（索引 0 与 rows+1）

void solve_mp(float* myA) {
  bool done = false;
  while (!done) {
    float myDiff = 0.0f;

    // 1. 显式边界交换（Ghost Cell / Halo Exchange）
    if (pid != 0)
      SEND(&myA[1, 0],     (n+2)*sizeof(float), pid - 1, ROW_TAG);
    if (pid != NUM_PROCESSORS - 1)
      SEND(&myA[rows, 0],  (n+2)*sizeof(float), pid + 1, ROW_TAG);
    if (pid != 0)
      RECV(&myA[0, 0],     (n+2)*sizeof(float), pid - 1, ROW_TAG);
    if (pid != NUM_PROCESSORS - 1)
      RECV(&myA[rows+1,0], (n+2)*sizeof(float), pid + 1, ROW_TAG);

    // 2. 纯本地计算（完全访问私有内存，无锁、无隐式一致性流量）
    for (int i = 1; i <= rows; i++) {
      for (int j = 1; j <= n; j++) {
        float prev = myA[i,j];
        myA[i,j] = 0.2f * (myA[i,j] + myA[i,j-1] + myA[i-1,j]
                                    + myA[i,j+1] + myA[i+1,j]);
        myDiff += fabs(myA[i,j] - prev);
      }
    }

    // 3. 显式全局归约并广播收敛判定（或由 0 号进程汇总后广播）
    float globalDiff = ALLREDUCE_SUM(myDiff);
    if (globalDiff / (n * n) < TOLERANCE)
      done = true;
  }
}
```

### 3.9 编程模型对比与全讲总结（Slides 73–74）

| 维度 | 数据并行（Data-Parallel） | 共享地址空间（Shared Address Space） | 消息传递（Message Passing，对照） |
| :--- | :--- | :--- | :--- |
| **控制流模型** | 单一逻辑控制流，由系统并行化 `for_all` 迭代 | 多线程 SPMD 并发执行 | 多进程 SPMD 并发执行（独立地址空间） |
| **同步机制** | `for_all` 块末尾自带**隐式屏障** | 显式**互斥锁（Lock）**保护共享变量 + 显式**屏障（Barrier）**划分阶段 | 通过 `SEND`/`RECV` 消息收发与 `ALLREDUCE` 集合通信隐含/显式同步 |
| **通信机制** | 读写访存**隐式通信** + 内置集合原语（如 `reduceAdd`） | 读写共享变量**隐式通信**（依赖底层缓存一致性硬件） | 程序员显式维护 Ghost Cells 并调用 `SEND`/`RECV` 显式传数 |
| **分配与编排负担** | 主要由编译器/运行时系统承担 | 程序员需显式设计分配、锁粒度与屏障数量 | 程序员还需显式管理分布式数据切分与边界打包/防死锁 |

**本讲核心要点总结（Slide 74）**：
1. **Amdahl 定律**：并行程序能够达到的最大总体加速比，从根本上受限于程序中本质串行执行的比例；
2. **并行程序构建四要素**：问题分解（构造独立工作）、任务分配（映射到工作单元）、编排（协调通信与同步）、硬件映射（绑定到物理资源）；后续课程将围绕如何在每个阶段做出最优工程决策展开深入讨论；
3. **本讲焦点**：识别并重构数据依赖；**后续焦点**：发掘访存局部性与压低同步开销。
