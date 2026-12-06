本讲（Stanford CS149 Fall 2025, Lecture 3，共 56 页幻灯片 `03_multicore2-ispc_WueDBzT.pdf`）分为两大部分：前半部分承接上一讲的多核处理器架构，从**延迟（Latency）、带宽（Bandwidth）与流水线（Pipelining）**三个基本概念出发，定量揭示现代吞吐量导向处理器（如 GPU 与多核 CPU）面临的**内存带宽瓶颈**；后半部分转入本课程的核心主线——**抽象与实现（Abstraction vs. Implementation）**，以 Intel SPMD 编译器 **ISPC** 为核心案例，系统讲解 SPMD 编程模型、SIMD 底层映射、`uniform` 与 `varying` 类型、`foreach`、跨实例通信、`task` 多核并行以及更高层级的数据并行抽象，并衔接并行计算的三大经典编程抽象（共享地址空间、消息传递、数据并行）。

---

## 一、上讲回顾与吞吐量处理器的带宽思想实验（Slides 2–4）

### 1.1 吞吐量计算硬件的三大核心思想（Slide 2）

回顾 Lecture 2，现代吞吐量导向（throughput-oriented）并行硬件的三大核心思想为：

- **多核执行（Multi-core execution）**：在单芯片上复制多个处理器核，并行执行多个指令流；
- **SIMD 执行（Single Instruction, Multiple Data）**：单条指令在多个数据通道（vector lanes）上同步执行相同算术/访存操作；
- **硬件多线程（Hardware multi-threading）**：在单个核心内维护多个硬件执行上下文（execution contexts），在某线程等待长延迟操作（如访存）时切换执行其他就绪线程，以隐藏延迟（上一讲未及展开，本讲先结合上讲末尾内容完成回顾）。

### 1.2 思想实验：逐元素向量乘法（Slides 3–4）

考虑如下计算任务：对两个包含数百万个元素的浮点向量 $A$ 和 $B$ 执行逐元素乘法（element-wise multiplication）：

$$
C[i] = A[i] \times B[i]
$$

对每个元素 $i$，处理器需要完成四步操作：

1. 从内存加载输入 `A[i]`；
2. 从内存加载输入 `B[i]`；
3. 计算 `A[i] × B[i]`；
4. 将结果写回内存 `C[i]`。

> **核心思考题**：这是一个适合运行在现代吞吐量导向并行处理器上的应用吗？

以 **NVIDIA V100 GPU** 为例观察其硬件规模（Slide 4）：

- **计算单元**：芯片上共有 **80 个 SM（Streaming Multiprocessor）核心**，每个 SM 包含 64 个 FP32 ALU，总计 $80 \times 64 = 5120$ 个 FP32 ALU；
- **片上二级缓存**：**L2 Cache（6 MB）**；
- **显存系统**：**16 GB GPU 显存（HBM）**，通过 **4096-bit** 位宽接口提供 **900 GB/sec** 带宽。

试想：要让这 **5120 个 ALU 在每一个时钟周期都持续获得输入数据并写回结果**，内存系统承受着怎样的压力？

---

## 二、理解延迟、带宽与流水线（Slides 5–16）

为了定量回答上述问题，本节先通过直观案例严格区分**延迟（Latency）**、**吞吐量/带宽（Throughput / Bandwidth）**与**流水线（Pipelining）**。

### 2.1 延迟与吞吐量的提升路径（Slides 6–10）

考虑从旧金山（San Francisco）驾车前往斯坦福（Stanford）的场景（距离约 $50\text{ km}$）：

- **基准情形（Slide 8）**：车速 $100\text{ km/hr}$，假设同一条车道上同时只能行驶一辆车（前车到达斯坦福后，后车才从旧金山出发）。
  - 单车从旧金山到斯坦福的**延迟（Latency）**：$50 / 100 = 0.5\text{ hours}$；
  - 系统**吞吐量（Throughput）**：$2\text{ cars/hr}$。
- **提升吞吐量的两种直接方法（Slide 9）**：
  - **方法 1（提高单次操作速度 / 降低延迟）**：将车速翻倍至 $200\text{ km/hr}$，延迟降为 $0.25\text{ hours}$，吞吐量翻倍至 $4\text{ cars/hr}$；
  - **方法 2（复制并行资源 / 扩建车道）**：保持车速 $100\text{ km/hr}$，扩建为 4 条并行车道，每条车道 $2\text{ cars/hr}$，总吞吐量提升至 $8\text{ cars/hr}$。
- **更高效地利用通道——流水线化（Slide 10）**：
  - 无需等待前车抵达终点再发车，而是在单条车道上按 $1\text{ km}$ 间距连续发车（车速仍为 $100\text{ km/hr}$）。此时单车延迟仍为 $0.5\text{ hours}$，但每隔 $1/100\text{ hour}$ 就有一辆车抵达终点，单车道吞吐量跃升至 **$100\text{ cars/hr}$**；
  - 若在此基础上并联 4 条车道，每 $1/100\text{ hour}$ 有 4 辆车抵达，总吞吐量进一步达到 **$400\text{ cars/hr}$**。

![Slide 10：提高高速公路利用率的流水线与多车道并行示例——车速保持 100 km/hr 不变，单车道按 1 km 间距排布后吞吐量提升至 100 辆/小时，四车道并联进一步达到 400 辆/小时](/assets/images/multicore2_s10.png)

### 2.2 内存带宽术语（Slides 11–12）

映射到计算机存储系统中：

- **内存带宽（Memory Bandwidth）**：内存系统向处理器提供数据的速率（例如 $20\text{ GB/s}$）。
- **带宽与延迟的正交性**：
  - 在 Slide 11 中，单个数据项从内存传输至处理器的延迟约为 $2\text{ sec}$，内存通道宽度支持约 $4\text{ items/sec}$ 的带宽；
  - 在 Slide 12 中，将通道拓宽一倍后，带宽翻倍至约 $8\text{ items/sec}$，但传输**任意单个数据项的延迟仍约为 $2\text{ sec}$**。

### 2.3 资源复制与流水线对比（Slides 13–15）

以洗衣服的三道串联工序为例（Slide 13）：洗衣机（Washer）45 分钟、烘干机（Dryer）60 分钟、叠衣服（College Student）15 分钟。完成 1 批衣物的**延迟（Latency）**为 $45 + 60 + 15 = 120\text{ min} = 2\text{ hours}$。

若目标是在处理多批衣物时**最大化吞吐量**：

- **方案 A：复制执行资源（Slide 14）**：使用 2 台洗衣机、2 台烘干机并找 1 位同伴帮忙。完成 2 批衣物的总延迟仍为 2 小时，吞吐量提升 $2\times$（达到 $1\text{ load/hour}$），但所需硬件资源也增加了 $2\times$。
- **方案 B：流水线执行（Slide 15）**：仅使用 1 台洗衣机和 1 台烘干机，当第 1 批衣物进入烘干机时，立即将第 2 批衣物放入洗衣机。此时单批衣物的延迟依然是 2 小时，但在稳态下每小时可完成 1 批（受限于最慢的 60 分钟烘干阶段），吞吐量同样达到 $1\text{ load/hour}$，而硬件资源没有翻倍。

### 2.4 串联系统的瓶颈法则（Slide 16）

考虑两根串联的水管：水管 1 的最大流量为 $100\text{ liters/sec}$，水管 2 的最大流量为 $50\text{ liters/sec}$。当两者串联在一起时，整个系统能够推送的最大流量被较窄的一端限制为 **$50\text{ liters/sec}$**。这一简单原理直接决定了处理器计算吞吐与内存带宽串联时的稳态性能上限。

---

## 三、处理器中的内存带宽墙与指令流水线（Slides 17–25）

### 3.1 多线程处理器核的访存-计算模型（Slides 17–20）

将上述串联瓶颈模型应用到计算机体系结构中（Slide 17）。假设某程序运行在多个线程上，每个线程循环执行以下三条存在数据依赖的指令序列：

```text
1. X = load 64 bytes
2. Y = add x + x
3. Z = add x + y
```

假设该程序运行在一个**多线程处理器核（multi-threaded core）**上，硬件能力如下：

- 每个时钟周期可执行 **1 条标量数学指令**（ALU/EXEC 单元）；
- 可以将 **load 指令与数学指令并行发射**（独立的 LD/ST 单元与取指/译码通道）；
- 每个时钟周期可从内存接收 **8 字节数据**（即一次 64 字节的 load 需要 **8 个时钟周期**完成数据传输）；
- 核内拥有**足够多的硬件线程（Execution Context）以完全隐藏内存访问延迟**。

![Slide 17：多线程处理器核执行访存-计算循环的架构模型——多个硬件线程共享 ALU/EXEC 与 LD/ST 执行单元，每周期执行 1 条标量数学指令、可并行发射访存指令，内存带宽为 8 字节/周期](/assets/images/multicore2_s17.png)

进一步设定访存微架构参数（Slide 18）：每次 64 字节 load 需要 **8 个周期**传输数据，内存子系统最多同时支持 **3 个在途（outstanding）load 请求**。追踪时序演化如下：

1. 初始阶段，线程连续发出 load 命令（在途请求数依次为 `Loads in progress: 1 -> 2 -> 3`）；
2. 一旦某个线程的 64 字节数据经由 8 个周期传输完毕，该线程即可在随后的 2 个周期内连续执行 2 条 `Add` 指令（`Y = x + x` 与 `Z = x + y`）；
3. 然而在发出 3 个在途请求后，内存总线已被 100% 占满（每 8 周期才能完成一次 64 字节传输）。当已有数据的线程执行完仅有的 2 条 `Add` 指令后，下一个 64 字节数据块仍在内存总线上缓慢传输，导致后续 6 个周期内核心无就绪数学指令可执行，被迫 **Stall（停顿）**。

在稳态下（Slides 19–20），呈现出典型的**内存带宽受限执行（Memory bandwidth-bound execution）**：

- **内存总线利用率 100%**：内存子系统始终以 8 字节/周期满速传输数据，已达物理上限；
- **计算核心严重欠载**：红色停顿区域占主导——核心每 8 个周期仅执行 2 条数学指令（ALU 利用率仅 $25\%$），其余 $75\%$ 的时间都在等待下一份数据；
- **核心洞察（Slide 20）**：请向自己证明——在稳态下，**核心的利用率不足（underutilization）仅取决于指令吞吐量与内存带宽吞吐量的比值，而与内存延迟（memory latency）或在途访存请求上限（number of outstanding memory requests）无关**。

### 3.2 高带宽内存与向量乘法实验复盘（Slides 21–24）

为了缓解带宽瓶颈，现代 GPU 采用紧邻处理器封装的**高带宽内存（High Bandwidth Memory, HBM）**（Slide 21），例如 NVIDIA V100 配备了带宽达 **900 GB/s** 的 **HBM2**。

回到本讲开篇的逐元素向量乘法实验 $C[i] = A[i] \times B[i]$（Slide 22）：

- **每条乘法指令的访存开销**：每计算 1 次 FP32 乘法，都需要 3 次 4 字节访存操作（读取 `A[i]`、读取 `B[i]`、写回 `C[i]`），合计 **12 字节**；
- **NVIDIA V100 的峰值算力与带宽需求**：V100 在 $1.6\text{ GHz}$ 频率下每周期可执行 5120 次 FP32 乘法，即峰值算力为 $5120 \times 1.6\text{ GHz} = 8.192\text{ TFLOP/s}$。若要让所有运算单元保持满载，所需内存带宽为：

$$
\text{Required Bandwidth} = 8.192 \times 10^{12}\text{ MUL/s} \times 12\text{ B/MUL} \approx 98.3\text{ TB/s}
$$

- **实测硬件效率对比**：由于 V100 实际 HBM2 带宽为 $900\text{ GB/s}$，该计算在 V100 上的计算单元效率**不足 $1\%$**（$0.9 / 98.3 \approx 0.92\%$）！但即便如此，其绝对运行速度仍远快于 8 核 CPU——作为对比，一台连接 $76\text{ GB/s}$ 内存总线的 3.2 GHz 8 核 Xeon E5v4 CPU 在该任务上的计算效率同样仅有约 **$3\%$**。

这一计算是典型的**带宽受限型（bandwidth limited）**任务（Slide 23）：当处理器请求数据的速率过高时，存储系统根本无法跟上。**克服带宽限制往往是软件开发者面向现代吞吐量优化系统时面临的最重要挑战。**

因此，在现代计算中，**带宽是决定性的稀缺资源**（Slide 24）。高性能并行程序必须遵循以下原则：

- **重构计算以减少访问主存的频率**：
  - 复用同一线程此前已加载的数据（**时间局部性优化，temporal locality optimizations**）；
  - 在多个线程之间共享已加载的数据（**线程间协作，inter-thread cooperation**）；
- **宁可多做额外算术计算，也不要将数据写回主存再重新加载**（在带宽受限场景下，额外的算术运算几乎是“免费的”，即 *"the math is free"*）；
- **核心要点**：程序必须**极少访问主存**，才能高效利用现代处理器的算力。

### 3.3 补充流水线示例：指令流水线（Slide 25）

许多学生常常疑惑：一条浮点乘法指令需要多步电路逻辑，处理器怎么可能“在一个时钟周期内完成一次乘法”？关键在于：**当我们说一个核心“每周期执行一次运算”时，指的是指令吞吐量（INSTRUCTION THROUGHPUT），而非指令延迟（LATENCY）**。

以经典的四级指令流水线（four-stage instruction pipeline）为例：

- **IF**：取指（instruction fetch）；
- **D**：译码与读寄存器（instruction decode + register read）；
- **EX**：执行运算（execute operation）；
- **WB**：将结果写回寄存器（write back results to registers）。

在该四级流水线中，单条指令（`instr 0`, `instr 1`, ..., `instr 5`）从 IF 到 WB 的**延迟为 4 个时钟周期**，但在流水线填满后的稳态下，每个时钟周期都有 1 条指令完成 WB，因此**吞吐量为 1 条指令/周期**（当然，当相邻指令存在数据依赖时，硬件必须通过旁路/停顿机制确保程序语义正确）。现代 CPU 的实际指令流水线长度因指令类型而异，深度可达约 **20 级**。

---

## 四、核心主题：抽象与实现（Slides 26–27）

本讲后半部分的核心主题是：**抽象（Abstraction）与实现（Implementation）的严格区分**（Slide 26）。将某种编程抽象的**语义（semantics，即操作含义）**与其底层的**实现细节（implementation details）**混为一谈，是学习并行计算时最常见的困惑根源。

两者界限如下（Slide 27）：

- **语义（Semantics）**：编程模型所提供的操作究竟“意味着什么”？给定一段程序及其所用操作的语义，**程序应该计算出的正确答案是什么？**
- **实现 / 调度（Implementation, aka scheduling）**：这个正确答案**如何在并行机器上被实际计算出来？**
  - 程序中的各个操作将以何种（可能并行的）顺序执行？
  - 哪些操作由哪个线程、哪个执行单元、或向量指令的哪一个通道（lane）来计算？

> **本课程对学生的核心训练目标**：给定一段并行程序，并掌握该并行编程模型的底层实现机制后，你应当能够在脑中精确“推演（trace）”程序每一步执行时，并行计算机的每一个硬件部件正在做什么。

---

## 五、ISPC 实战：SPMD 编程抽象与 SIMD 实现（Slides 28–40）

### 5.1 什么是 ISPC（Slide 29）

- **ISPC** 全称为 **Intel SPMD Program Compiler**（[http://ispc.github.com/](http://ispc.github.com/)）；
- **SPMD** 意为 **Single Program, Multiple Data（单程序多数据）**；
- 强烈推荐扩展阅读：Matt Pharr 所著博客长文 *"The Story of ISPC"*（[https://pharr.org/matt/blog/2018/04/30/ispc-all.html](https://pharr.org/matt/blog/2018/04/30/ispc-all.html)）。

### 5.2 回顾串行 C++ 示例：`sinx()`（Slides 30–31）

回顾上一讲的示例程序：利用泰勒级数展开式

$$
\sin(x) = x - \frac{x^3}{3!} + \frac{x^5}{5!} - \frac{x^7}{7!} + \dots
$$

对长度为 $N$ 的浮点数组 `x` 逐元素计算 $\sin(x)$。

**C++ 主调用代码 `main.cpp`（Slide 31）：**

```cpp
#include "sinx.h"
int main(int argc, void** argv) {
  int N = 1024;
  int terms = 5;
  float* x = new float[N];
  float* result = new float[N];
  // initialize x here
  sinx(N, terms, x, result);
  return 0;
}
```

**C++ 串行实现 `sinx.cpp`（Slides 30–31）：**

```cpp
void sinx(int N, int terms, float* x, float* result)
{
   for (int i=0; i<N; i++)
   {
      float value = x[i];
      float numer = x[i] * x[i] * x[i];
      int denom = 6;  // 3!
      int sign = -1;
      for (int j=1; j<=terms; j++)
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

在标准 C++ 串行模型中，`main()` 调用 `sinx()` 将单一控制流转交给 `sinx()`；当 `sinx()` 返回时，控制流交回 `main()`。

### 5.3 用 ISPC 重写 `sinx()` 与 SPMD Gang 抽象（Slides 32–36）

将上述函数改写为 ISPC 代码（版本 1：交错分配，Interleaved assignment）：

**C++ 主调用代码 `main.cpp`：**

```cpp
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

**ISPC 代码 `sinx.ispc`（Slides 32, 34）：**

```c
export void ispc_sinx(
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
      result[idx] = value;
   }
}
```

**SPMD 编程抽象语义（Slides 32–33）：**

- 从 C++ 调用一个 `export` 标记的 ISPC 函数时，会派生出一个由多个 ISPC **程序实例（program instances）** 组成的 **Gang（实例组）**；
- Gang 中的所有程序实例**并发执行**同一份 ISPC 函数代码；
- 每个实例都拥有各自独立的局部变量副本（即默认的 `varying` 变量，如 `idx`、`value`、`numer`）；
- 当 ISPC 函数返回至 C++ 主程序时，Gang 中所有实例均已执行完毕，恢复单线程串行执行。

**ISPC 核心语言关键字（Slide 34）：**

- `programCount`：当前 Gang 中同时执行的程序实例总数（`uniform` 值，例如图例中 `programCount = 8`）；
- `programIndex`：当前程序实例在 Gang 中的编号，取值范围为 `0` 到 `programCount - 1`（非统一值，即 `varying` 值）；
- `uniform`：类型修饰符，声明该变量在 Gang 内所有程序实例中具有**完全相同的值**。使用 `uniform` **纯粹是一种性能优化手段，对程序正确性并非必需**（去掉它程序语义不变，但会失去编译器标量优化机会）。

**交错分配（Interleaved assignment，Slide 35）**：在 `programCount = 8` 时，外层循环每次步进 `programCount`（8）：
- 第 0 轮（`i = 0`）：实例 0–7 分别处理输出数组元素 `0, 1, 2, 3, 4, 5, 6, 7`；
- 第 1 轮（`i = 8`）：实例 0–7 分别处理元素 `8, 9, 10, 11, 12, 13, 14, 15`；
- 第 2 轮（`i = 16`）：实例 0–7 分别处理元素 `16, 17, 18, 19, 20, 21, 22, 23`。

**ISPC 的底层 SIMD 实现（Slide 36）**：

ISPC 编译器将上述 SPMD Gang 抽象直接降级编译为 **SIMD 向量指令**：

- Gang 中的实例数量 `programCount` 等于目标硬件的 SIMD 宽度（或其小整数倍，例如 AVX2 下为 8）；
- ISPC 编译器生成一个标准的 C/C++ 目标文件（`.o`），其函数体由硬件 SIMD 指令构成；
- C++ 代码像链接普通对象文件一样与该 `.o` 文件链接即可调用。

![Slide 36：ISPC 使用 SIMD 指令实现 Gang 抽象的编译与执行流程——C++ 主程序调用 ispc_sinx() 派生 programCount 个逻辑实例，ISPC 编译器将其编译为包含硬件 SIMD 指令的目标文件（.o）并与 C++ 链接，函数返回后恢复串行执行](/assets/images/multicore2_s36.png)

### 5.4 `sinx()` 版本 2：分块分配及其 SIMD 访存代价（Slides 37–40）

如果我们换一种迭代分配方式——让每个程序实例处理数组中**连续的一整块**元素（**分块分配，Blocked assignment**），代码如 Slide 37 所示：

```c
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
         denom *= (j+3) * (j+4);
         sign *= -1;
      }
      result[idx] = value;
   }
}
```

> **勘误注记**：原课件 Slide 37 第 21 行写作 `denom *= (j+3) * (j+4);`（与 Slide 32/34 的 `denom *= (2*j+2) * (2*j+3);` 不同，后者才是正确的奇数阶乘递推）；此处忠实保留原片代码以便对照。

在分块分配（Slide 38）下，假设 `N = 64`、`programCount = 8`（即 `count = 8`），实例 0 负责 `0..7`，实例 1 负责 `8..15`，实例 2 负责 `16..23`，依此类推。

虽然版本 1（交错分配）与版本 2（分块分配）在 SPMD 抽象语义上计算出完全相同的结果，但在 **SIMD 底层硬件执行**上却有天壤之别（Slides 39–40）：

- **交错分配的 SIMD 访存（Slide 39）**：
  - 在 `i = 0` 时刻，8 个实例分别读取 `x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]`；
  - 在 `i = 8` 时刻，读取 `x[8..15]`；依此类推。
  - 由于 8 个程序实例在同一时刻访问的是**内存中完全连续的 8 个浮点数**，编译器只需生成**单条打包向量加载指令 `vmovaps`**（对应 AVX 内联函数 `_mm256_load_ps()`）即可高效完成全部 8 个通道的 `float value = x[idx];`。
- **分块分配的 SIMD 访存（Slide 40）**：
  - 在 `i = 0` 时刻，8 个实例同时访问 `x[0], x[8], x[16], x[24], x[32], x[40], x[48], x[56]`（若 $N=1024$ 则为 `x[0], x[128], x[256], ...`）；
  - 在 `i = 1` 时刻，同时访问 `x[1], x[9], x[17], x[25], x[33], x[41], x[49], x[57]`。
  - 同一时刻 8 个通道触及的是**内存中不连续的 8 个地址**，编译器被迫退化为生成**聚集加载（gather）指令 `vgatherdps`**（对应 AVX2 内联函数 `_mm256_i32gather_ps()`）。`gather` 是一条微架构复杂度更高、执行代价远高于连续向量加载的 SIMD 指令。

---

## 六、提升抽象层级：`foreach`、数据竞争与跨实例通信（Slides 41–48）

### 6.1 用 `foreach` 将调度权交给编译器（Slides 41–43）

与其让程序员手动编写 `i + programIndex` 或 `programIndex * count + i`，ISPC 提供了更高层的核心语言构造——**`foreach`**（Slide 41）：

```c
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

**`foreach` 的语义含义**：

- `foreach` 声明了一组**并行循环迭代（parallel loop iterations）**；
- 程序员向编译器表达的是：“这些迭代是**整个 Gang**（而不是每个实例各自重复执行一遍）需要共同完成的全部工作”；
- **ISPC 的底层实现**全权负责将这些迭代分配给 Gang 中的各个程序实例。

对于同一段 `foreach (i = 0 ... N)` 抽象代码，以下**四种底层实现在语义上都是合法的**（Slide 42）：

```c
// 抽象代码：
foreach (i = 0 ... N)
{
   // do work for iteration i here...
}
```

1. **实现 1：由 0 号程序实例串行执行全部迭代**
```c
if (programCount == 0) {   // 注：原片笔误，语义上应为 programIndex == 0
   for (int i=0; i<N; i++) {
      // do work for iteration i here...
   }
}
```
2. **实现 2：交错分配迭代到各个程序实例（ISPC 实际默认采用的 SIMD 友好策略）**
```c
// assume N % programCount = 0
for (uniform int loop_i=0; loop_i<N; loop_i+=programCount)
{
   int i = loop_i + programIndex;
   // do work for iteration i here...
}
```
3. **实现 3：分块分配迭代到各个程序实例**
```c
// assume N % programCount = 0
uniform int count = N / programCount;
int start = programIndex * count;
for (uniform int loop_i=0; loop_i<count; loop_i++)
{
   int i = start + loop_i;
   // do work for iteration i here...
}
```
4. **实现 4：基于原子操作动态分配迭代**
```c
uniform int nextIter;
if (programCount == 0)     // 注：原片笔误，语义上应为 programIndex == 0
   nextIter = 0;
int i = atomic_add_local(&nextIter, 1);
while (i < N) {
   // do work for iteration i here...
   i = atomic_add_local(&nextIter, 1);
}
```

![Slide 42：同一 foreach 抽象下的四种合法底层调度实现——单实例串行、交错分配、分块分配以及基于原子自增的动态分配](/assets/images/multicore2_s42.png)

借助 `foreach`，在许多简单场景中，程序员可以专注于“每次迭代做什么”，而几乎像写串行程序一样自然地表达并行计算（Slide 43）：

```c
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

### 6.2 `foreach` 的语义正确性与数据竞争判别（Slides 44–45）

因为 `foreach` 的迭代之间没有任何执行顺序保证（上述四种实现都合法），程序员必须确保不同迭代之间不存在写冲突。对比以下两个程序：

**示例 1：`absolute_repeat`（语义明确、结果确定，Slide 44）：**

```c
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
```

```cpp
// main C++ code:
const int N = 1024;
float* x = new float[N/2];
float* y = new float[N];
// initialize N/2 elements of x here
// call ISPC function
absolute_repeat(N/2, x, y);
```

该程序计算数组 `x` 每个元素的绝对值，并在输出数组 `y` 中连续写入两遍。因为迭代 $i$ 仅读写 `y[2*i]` 和 `y[2*i+1]`，任意两个不同迭代的写目标互不相交，所以无论采用哪种调度实现，输出结果都唯一确定。

**示例 2：`shift_negative`（未定义行为，Slide 45）：**

```c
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

**该程序的输出是未定义的（undefined）！** 因为多个循环迭代可能写入同一内存位置——例如当 `x[k] < 0` 且 `x[k-1] >= 0` 时，迭代 `k` 写 `y[k-1]`，同时迭代 `k-1` 也写 `y[k-1]`。不同的调度顺序将产生不同的结果。

### 6.3 数组求和：`uniform` vs `varying` 类型检查与跨实例规约（Slides 46–48）

下面通过“计算数组所有元素之和”剖析 ISPC 的类型系统与跨实例通信机制。

**错误写法 1（Slide 46 左）：**

```c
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

- **编译期类型错误**：`sum` 未加 `uniform` 修饰，因此是 `varying float`（每个程序实例各持有一份独立的局部和）；但函数签名声明返回单个 `uniform float` 给调用它的 C 代码，无法将 8 份不同的变量副本直接作为单一标量返回。

**错误写法 2（Slide 46 右）：**

```c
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

- **编译期类型错误**：`sum` 是 `uniform float`（全 Gang 共享的单一值），而 `x[i]` 对每个程序实例取值不同（`varying float`）。执行 `sum += x[i]` 时，究竟应该将哪一个实例的 `x[i]` 加到唯一的 `sum` 中？语义存在二义性，ISPC 编译器直接报错。

**正确写法：`sum_array` 与等价的 C + AVX 内联代码（Slide 47）：**

```c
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

- 每个实例先无通信地累加各自的私有部分和 `partial`（`varying float`）；
- 循环结束后，调用 ISPC 标准库中的跨程序实例通信原语 `reduce_add(partial)`，将所有实例的 `partial` 相加，返回一个在所有实例上一致的 `uniform float` 总和 `sum`。

上述 ISPC 代码在 x86 AVX 处理器上的底层执行方式，等价于下面这段手写 AVX 内联函数（intrinsics）的 C 代码：

```c
float sum_summary_AVX(int N, float* x) {
  float tmp[8];  // assume 16-byte alignment (注：AVX 256-bit 对齐通常要求 32-byte)
  __m256 partial = _mm256_broadcast_ss(0.0f);  // 原片写作 __mm256，标准类型为 __m256
  for (int i=0; i<N; i+=8)
    partial = _mm256_add_ps(partial, _mm256_load_ps(&x[i]));
  _mm256_store_ps(tmp, partial);
  float sum = 0.f;
  for (int i=0; i<8; i++)
    sum += tmp[i];
  return sum;
}
```

> **自我检验（Slide 47）**：如果你能完全理解为什么这段 C + AVX 代码精确实现了上述 ISPC Gang 抽象的语义，说明你已经扎实掌握了 ISPC 的本质。

**ISPC 标准库中的常用跨程序实例操作原语（Slide 48）：**

| 操作原型 | 功能语义 |
| :--- | :--- |
| `uniform int64 reduce_add(int32 x);` | 计算 Gang 中所有程序实例上变量 `x` 的总和（返回 `uniform` 值） |
| `uniform int32 reduce_min(int32 a);` | 计算 Gang 中所有程序实例上变量 `a` 的最小值（返回 `uniform` 值） |
| `int32 broadcast(int32 value, uniform int index);` | 将编号为 `index` 的实例持有的 `value` 广播给 Gang 中所有实例 |
| `int32 rotate(int32 value, uniform int offset);` | 对所有实例 $i$，将其 `value` 循环传递给实例 $(i + \text{offset}) \bmod \text{programCount}$ |

---

## 七、ISPC 的抽象边界、多核 `task` 与高阶数据并行模型（Slides 49–56）

### 7.1 ISPC：SPMD 抽象 vs. SIMD 实现（Slides 49–50）

总结 ISPC 的核心分层关系（Slide 49）：

- **单程序多数据（SPMD）编程模型（抽象层）**：
  - 程序员的心智模型是：调用一个 Gang 即派生 `programCount` 个逻辑指令流（各自拥有不同的 `programIndex`）；
  - 程序完全基于这一抽象编写。
- **单指令多数据（SIMD）实现（底层）**：
  - ISPC 编译器自动发射向量指令（如 x86 AVX2、ARM NEON）来执行整个 Gang 的逻辑；
  - 编译器自动将条件控制流（`if`/`else`/循环）映射为带掩码的向量通道执行（vector lane masking，与 Assignment 1 中手写掩码向量代码原理一致）。
- **ISPC 语义的微妙之处**：SPMD 抽象叠加 `uniform` 类型修饰符，使底层 SIMD 实现细节在一定程度上“渗透（peek through）”到了语言抽象层中。

SPMD 编程模型总结（Slide 50）：定义一个函数，并在不同的输入数据上并行运行该函数的多个逻辑实例（调用前为单一控制流 $\to$ SPMD 多逻辑控制流并行执行 $\to$ 函数返回后恢复单一控制流）。

### 7.2 ISPC `tasks`：跨多核执行（Slide 51）

务必注意硬件映射边界（Slide 51）：

- **ISPC Gang 抽象**是由运行在 **单个 x86 CPU 核心上的单个线程内的 SIMD 指令** 实现的；
- 这意味着前面所有幻灯片展示的 ISPC 代码，在斯坦福 Myth 机器（4 核 CPU）上**只会用到 4 个核心中的 1 个**；
- 为了实现真正的多核并行，ISPC 提供了另一层独立的抽象——**`task`（任务）**。程序员通过 `task` 关键字定义任务函数，并在导出函数中使用 `launch` 启动多个任务（由运行时线程池分发到多个 CPU 核心并行执行），再通过 `sync` 等待全部任务完成（将在 Assignment 1 中深入实践）。

典型的 ISPC `task` + `gang` 协作骨架如下（补充说明 Assignment 1 中的 `task` 语法）：

```c
task void sinx_task(uniform int N, uniform int terms,
                    uniform float* x, uniform float* result)
{
   // 每个 task 在一个 CPU 核心的线程上执行，内部仍是一个 SIMD gang
   uniform int span = N / taskCount;
   uniform int start = taskIndex * span;
   uniform int end = min(N, start + span);
   foreach (i = start ... end) {
      // ... 计算每个元素的 sin(x[i]) ...
   }
}

export void ispc_sinx_withtasks(uniform int N, uniform int terms,
                                uniform float* x, uniform float* result)
{
   launch[4] sinx_task(N, terms, x, result);  // 派生 4 个并行 task 映射到多核
   sync;                                      // 等待所有 task 完成
}
```

### 7.3 底层控制的威力与代价：树形乘积归约（Slides 52–53）

ISPC 本质上是一门**底层（low-level）并行编程语言**（Slide 52）：

- 在 `foreach` 覆盖的常规数据并行场景下，代码几乎可以读作“独立地对输入数组的每个元素执行某操作”（例外在于 `uniform` 变量与 `reduce_add` 等跨实例原语）；
- 但由于 ISPC 直接暴露了 `programIndex` 和 `programCount`，允许程序员精细定制每个实例的工作与访存，这既带来了风险（可能写出输出未定义的程序，或仅在特定 `programCount` 下才正确的代码），也赋予了表达**高级跨实例协作算法**的能力。

例如，Slide 53 展示了如何利用 `shift()` 在仅 $\log_2(8) = 3$ 步内并行计算 8 个元素的连乘积（假设 Gang 大小恰好为 8）：

```c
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
   val2 = shift(val1, 4);
   if (programIndex % 8 == 0) {
      *result = val1 * val2;
   }
}
```

### 7.4 迈向更高层级的数据并行抽象（Slides 54–56）

如果一门语言不追求做底层语言，抽象层级还可以继续向上提升：

- **抽象提升 1：隐藏 `programIndex` 与 `programCount`（Slide 54）**：
  - 禁止程序员访问 `programIndex` 和 `programCount`，仅允许使用 `foreach`；
  - 此时程序员几乎无需思考“程序实例”的存在，`foreach` 之外的所有变量与控制流必然全为 `uniform`（因为外部没有任何能区分不同实例的来源）：

```c
export void ispc_function(
   int    N,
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

- **抽象提升 2：消除显式循环与数组索引——集合映射 `map`（Slide 55）**：
  - 甚至不允许手动进行数组索引，而是针对集合（Collection）数据结构中的每个元素调用纯函数计算（程序员不写循环，也不写下标）：

```cpp
float doWork(float x) {
  // do work here to compute
  // result from x
}
Collection x;  // data structure of N elements
// invoke doWork for all elements of x,
// placing results in collection y
Collection y = map(doWork, x, y);
```

  - 这正是 **NumPy、PyTorch** 等现代数组/张量编程框架所采用的数据并行模型：

```python
import numpy as np
def addOne(i):
    return i + 1
mapAddOne = np.vectorize(addOne)
X = np.arange(15)       # create NumPy array [0, 1, 2, 3, ...]
Y = np.arange(15)       # create NumPy array [0, 1, 2, 3, ...]
Z = X + Y               # Z = [0, 2, 4, 6, ...]
Zplus1 = mapAddOne(Z)   # Zplus1 = [1, 3, 5, 7, ...]
```

### 7.5 本讲总结（Slide 56）

- **编程模型（Programming models）**为程序员提供了组织并行程序的思维框架；
- 它们提供的是**抽象（abstractions）**，同一个抽象允许对应多种合法的底层实现；
- 在本课程接下来的所有内容中，请始终保持“**抽象 vs. 实现**”的视角。

---

## 八、课程衔接：三大经典并行编程抽象全景

结合 CS149 Lecture 3 与 Lecture 4 的编程模型体系，ISPC 及其衍生的高阶集合映射处于并行计算**三大经典编程抽象**中的**数据并行（Data Parallel）**分支。三大抽象的核心语义特征对比如下：

| 并行编程抽象 | 通信模型与地址空间 | 同步机制 | 典型硬件映射 | 代表语言 / 框架 |
| :--- | :--- | :--- | :--- | :--- |
| **共享地址空间（Shared Address Space）** | 所有线程共享同一全局虚拟地址空间，通过读写共享内存变量隐式通信 | 显式同步原语：互斥锁（Locks / Mutex）、条件变量、栅栏（Barriers）、原子操作 | 多核 CPU（SMP）、片上缓存一致性多核处理器 | Pthreads、C++ `std::thread`、OpenMP |
| **消息传递（Message Passing）** | 每个进程拥有完全私有的地址空间，必须通过显式发送/接收消息（`send` / `recv`）交换数据 | 消息收发本身隐含同步（阻塞收发）或配合集合通信栅栏（`MPI_Barrier`、`AllReduce`） | 分布式内存集群、多节点超算、无硬件一致性的多机互连 | MPI（Message Passing Interface）、NCCL |
| **数据并行（Data Parallel / SPMD）** | 对数据集合的各个元素独立（或经由结构化集合原语）执行同一函数/核程序；局部状态私有 | 隐式同步：如 `foreach` 结束、SPMD 函数返回（Gang 汇合）或规约原语（`reduce_add`） | CPU SIMD 向量单元、GPU SM/Warp（SIMT）、专用张量加速器 | ISPC、CUDA、NumPy、PyTorch、Halide |

在下一讲（Lecture 4）中，我们将通过同一计算问题的实战案例，直接对比**数据并行模型**与**共享地址空间模型**在程序分解、分配、编排与性能优化上的异同。
