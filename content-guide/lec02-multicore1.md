如果说 [Lecture 01](../lec01-efficiency/) 用 CMOS 功耗方程与波拉克法则解释了“单核提频为何走到尽头”，本讲则直接剖开现代多核 CPU 与 GPU 的微架构硅片，从软件工程师的视角回答一个最底层的问题：**面对“串行指令流 + 线性字节数组内存”的软件抽象，现代并行处理器究竟靠哪三套硬件机制榨干晶体管吞吐，又会在哪些物理约束下瞬间失速？**

本精学导读基于 **Stanford CS149 Lecture 02（A Modern Multi-Core Processor, Part I）** 原版讲义深度重构，沿“第一性原理直觉 → 微架构与数学定量推导 → 芯片实测剖析与避坑 → 互动实验与自测推导”四层脉络展开，帮助你为后续 [Lecture 03（ISPC）](../lec03-multicore2/)、[Lecture 07（GPU 架构）](../lec07-gpuarch/) 以及 [Asst 1](../lab-asst1/) 奠定严格的硬件心智模型。

---

## 一、核心脉络与直觉建立：三道物理墙与三轴正交微架构

### 1.1 第一性原理：软件抽象与物理现实之间的鸿沟

在程序员眼中，计算机的抽象极其简洁（Slides 2–14）：
- **程序**是一条按程序计数器（PC）顺序推进的指令序列（Instruction Stream）；
- **处理器**不断循环执行“取指/译码（Fetch/Decode）→ 读写寄存器上下文（Execution Context）→ 在执行单元（ALU）完成算术或访存”；
- **内存**是一个平坦的按字节寻址数组，一条 `ld R0 ← mem[R2]` 看似与一条 `add` 一样只是一行指令。

然而一旦落到硅片物理层面，这套优雅抽象立刻撞上三道冷酷的物理高墙：

| 物理瓶颈 | 底层根源（量化事实） | 传统单核的应对极限 | 现代并行微架构的正交解法 |
| :--- | :--- | :--- | :--- |
| **1. ILP 墙与面积收益递减** | 单条指令流存在密集的真数据依赖（RAW）与控制依赖（分支） | 加宽乱序超标量（OoO）窗口的调度电路按 $O(W^2)$ 膨胀，性能仅服从波拉克法则 $\propto \sqrt{\text{面积}}$ | **多核（Multi-Core）**：用多个更精简的核心替代超大豪华单核，以面积线性换取多条独立指令流吞吐 |
| **2. 取指译码控制墙** | 取指、译码、重命名与分支预测占据大量面积与动态功耗 | 每个核心仅驱动少量标量 ALU，控制硅片占比远高于算术硅片占比 | **SIMD 向量执行**：1 套取指译码控制逻辑同时广播驱动 $W$ 个 ALU（8–32 宽），将控制开销摊薄至 $1/W$ |
| **3. 访存延迟与能耗墙** | 片外 DRAM 延迟达 ~248 cycles（Kaby Lake @ 4 GHz），读 64-bit LPDDR 能耗达 ~1200 pJ（浮点运算的 60 倍） | 缓存容量有限，硬件预取在间接寻址 `A[f()]` 下失效，ALU 长时间停顿（Stall）空转 | **硬件多线程（IMT / SMT）**：在单核片上保留多套执行上下文，当某线程因访存停顿时零开销切换至其他就绪线程 |

<div class="intuition-box" markdown="1">
<div class="box-label">核心范式转换 · 从延迟导向（Latency-Oriented）到吞吐导向（Throughput-Oriented）</div>

传统单核 CPU 是**延迟导向系统**：不惜砸入庞大的乱序窗口、激进分支预测器与巨型多级缓存，一切只为让**单条线程**尽快跑完。现代并行处理器（尤其是宽 SIMD 众核与 GPU）则彻底转向**吞吐导向系统**（Slide 74）：**允许单个线程的完成时间变长**（例如单个精简核频率更低、或者线程已就绪却在队列里等待其他线程让出 ALU），只要全芯片成百上千个 ALU 在几乎每个时钟周期都在执行有效计算，单位面积与单位瓦特的总吞吐量就能跃升 1–2 个数量级。

</div>

### 1.2 全讲知识图谱：从标量单核到现代多核 GPU 的四层叠装

Lecture 02 末尾的 Bonus Review（Slides 96–108）明确指出：掌握下面这张微架构叠装图，就打通了整讲的全部核心概念——**超标量（ILP）、SIMD（DLP）、多核（TLP）与硬件多线程（Latency Hiding）并非互斥替代品，而是可自由正交组合的四大维度**：

```text
维度 1 · 指令级并行 (Superscalar ILP)          维度 2 · 数据级并行 (SIMD / SIMT)
  单指令流 → 硬件动态寻找独立指令                单指令流 → 1 套 Fetch/Decode 广播至 W 个 ALU
  代表：双发射标量、异构 标量 + 向量 双发射        代表：CPU AVX2(8)/AVX-512(16), GPU Warp(32)
              \                                              /
               \_________________  正交叠装  ________________/
                                 \          /
                                  v        v
                 +------------------------------------------+
                 |     单个现代处理器核 / GPU SM 子核        |
                 |  [指令选择] + [标量/宽向量 ALU] + [多套上下文] |
                 +--------------------+---------------------+
                                      |
               _______________________|_______________________
              /                                               \
             v                                                 v
维度 3 · 线程级并行 (Multi-Core)               维度 4 · 延迟隐藏 (Hardware Multi-Threading)
  片上复制 C 个独立物理核                         核内保留 T 套寄存器上下文（PC + Regs）
  每核运行完全不同的指令流                        IMT（时间交错）或 SMT（同周期多线并发发射）
  代表：Intel 10核 / Apple 大小核 / V100 80 SM   代表：Intel 2-way HT / V100 64 Warps per SM
```

---

## 二、关键机制、数学推导与代码剖析

### 2.1 从超标量 ILP 到多核复制：波拉克法则与串行倒退陷阱

#### 乱序超标量的物理天花板

回顾 Slide 10–11：超标量处理器在硬件层面自动分析单条指令流内部的依赖图，将互不依赖的指令（如 `tmp4 = b + b` 与 `tmp5 = b * b`）派发到多个执行单元并行计算，同时由重排序缓冲区（ROB）保证对外提交结果严格**遵守程序顺序（Respect Program Order）**。

问题在于，并非所有代码段都存在可挖掘的 ILP。观察贯穿本讲的示例程序 `sinx`（Slide 27–30）：

```text
ld  r0, addr[r1]     // 加载 x[i]
mul r1, r0, r0       // 计算 x[i]^2，强依赖上一条的 r0
mul r1, r1, r0       // 计算 x[i]^3，强依赖上一条的 r1
```

在这一串紧耦合的真数据依赖（RAW）链条上，即便给核心配备双发射甚至八发射超标量窗口，每周期也只能干等 1 条指令完成。为了从更远的未来搜刮零星 ILP，架构师不得不把硅片塞满乱序调度逻辑、分支预测器与预取器（Slide 31）。芯片设计的经典经验定律 **Pollack 法则**揭示了这种路线的收益递减：在相同工艺下，将单个微架构核心的面积扩大为 $k$ 倍，单线程性能仅按平方根增长：

$$\text{Perf}_{\text{single}}(k \cdot A) \approx \sqrt{k} \cdot \text{Perf}_{\text{single}}(A)$$

#### 多核拆分的收益与“单线程性能倒退”警示

将原本面积为 $A$ 的豪华单核拆分为 $N$ 个面积各为 $A/N$ 的简洁核心，虽然每个简洁核的单线程性能下降为 $1/\sqrt{N}$，但只要软件能提供 $N$ 条独立线程，全芯片峰值吞吐反而跃升为：

$$\text{Throughput}_{\text{total}}(N) = N \times \frac{1}{\sqrt{N}} \cdot \text{Perf}_{\text{single}}(A) = \sqrt{N} \cdot \text{Perf}_{\text{single}}(A)$$

对应讲义 Slide 33 的经典数值算例：假设将 1 个复杂单核替换为 2 个更简单的核心，每个简单核运行单条指令流比原来慢 $25\%$（性能 $0.75$），双核并发时的总吞吐即达到 $2 \times 0.75 = 1.5\times$。

- **反直觉代价**（Slide 34）：如果程序员仍然提交单线程串行 `sinx` 代码，编译器只会生成一条指令流，操作系统只能将其调度到 2 个简单核中的 1 个上——结果程序在“新一代多核芯片”上反而**变慢了 25%**！这正是硬件演进倒逼软件必须显式表达并行性的根本动因。

现代芯片在此基础上进一步演化出同构众核与异构大小核（Slides 39–42）：
- **同构多核 CPU**：如 Intel 10 代 Core i9 "Comet Lake"（10 个完全相同的 x86 核心占据硅片主体）；
- **大规模众核 GPU**：如 NVIDIA RTX 4090 将面积极致倾向于复制 144 个 SM（Streaming Multiprocessor）；
- **异构大小核 SoC**：如 Apple A15 Bionic（2 大核 + 4 小核）与 Apple M1（4 大核 + 4 小核，不含 GPU 与神经网络引擎），将串行延迟敏感任务交由大核，将后台与高吞吐并行任务交由高能效小核。

![Slide 39：Intel Comet Lake 第 10 代 Core i9 10 核 CPU（2020）芯片裸片布局图，上下两排共 10 个同构处理器核心（Core 1–10）占据了硅片主体面积](/assets/images/multicore1_s39.png)

### 2.2 代码路径剖析：从串行 `sinx` 到 `std::thread`、`forall` 与 AVX2 Intrinsics

同一个按泰勒级数计算 $\sin(x) = x - \frac{x^3}{3!} + \frac{x^5}{5!} - \cdots$ 的算法，在三种不同并行表达方式下对应着截然不同的硬件执行机制（Slides 27, 35, 36, 46–47）：

```cpp
// [方式 1] 显式多核线程 (Slide 35): 手动切分数组，映射到 2 个物理核心的独立指令流
void parallel_sinx(int N, int terms, float* x, float* y) {
    my_args args = { N / 2, terms, x, y };
    std::thread worker(my_thread_func, &args);       // 线程 1 处理前半段 [0, N/2)
    sinx(N - args.N, terms, x + args.N, y + args.N); // 主线程处理后半段 [N/2, N)
    worker.join();                                   // 显式屏障汇合
}
```

```cpp
// [方式 2] 声明式数据并行 (Slide 36 / 49): 用 forall 承诺迭代完全独立
// 编译器既可自动生成多核线程代码，也可自动打包为核内 SIMD 向量指令
void sinx(int N, int terms, float* x, float* y) {
    forall (int i from 0 to N) {
        float value = x[i];
        float numer = x[i] * x[i] * x[i];
        int denom = 6; // 3!
        int sign = -1;
        for (int j = 1; j <= terms; j++) {
            value += sign * numer / denom;
            numer *= x[i] * x[i];
            denom *= (2 * j + 2) * (2 * j + 3);
            sign *= -1;
        }
        y[i] = value;
    }
}
```

```cpp
// [方式 3] 显式 AVX2 SIMD 向量内建函数 (Slide 46–47): 单指令同步推进 8 个 float
#include <immintrin.h>
void sinx_avx2(int N, int terms, float* x, float* y) {
    float three_fact = 6.0f;
    for (int i = 0; i < N; i += 8) {                       // 步长 8：每轮处理 8 个 32-bit float
        __m256 origx = _mm256_loadu_ps(&x[i]);             // 256-bit 向量加载 (vmovups ymm)
        __m256 value = origx;
        __m256 x2    = _mm256_mul_ps(origx, origx);        // 8 路并行乘法 (vmulps ymm)
        __m256 numer = _mm256_mul_ps(origx, x2);
        __m256 denom = _mm256_broadcast_ss(&three_fact);   // 标量广播到 8 条通道
        float sign = -1.0f;
        for (int j = 1; j <= terms; j++) {
            float factor = (float)((2 * j + 2) * (2 * j + 3));
            __m256 tmp = _mm256_div_ps(
                _mm256_mul_ps(_mm256_set1_ps(sign), numer), denom);
            value = _mm256_add_ps(value, tmp);
            numer = _mm256_mul_ps(numer, x2);
            denom = _mm256_mul_ps(denom, _mm256_set1_ps(factor));
            sign = -sign;
        }
        _mm256_storeu_ps(&y[i], value);                    // 256-bit 向量写回 (vmovups)
    }
}
```

> **工程细节纠偏**：Slide 46–47 为便于课堂演示采用了简写（如 `_mm256_set1ps`、直接向 `_mm256_broadcast_ss` 传右值整数、汇编简写为 `xmm`）。实际在 x86-64 GCC/Clang 上编译时，必须使用标准函数名 `_mm256_set1_ps`、确保 `_mm256_load_ps` 的指针按 32 字节对齐（否则须用 `_mm256_loadu_ps` 避免段错误），并且 AVX2 256-bit 寄存器在汇编中为 `ymm0–ymm15`（128-bit SSE 才是 `xmm`）。此外，注意循环步长 `i += 8` 要求单独处理 $N$ 不是 8 的倍数时的**尾部标量/掩码清理（Tail Handling）**。

### 2.3 SIMD 控制摊销与显式 / 隐式向量化架构对比

为什么有了多核还要引入 SIMD？因为 `sinx` 的每个数据元素执行的都是**完全相同的指令序列**。若为每个元素单独配置一套 `Fetch/Decode` 单元，控制电路将吞噬绝大部分芯片面积。

设 1 套取指译码控制逻辑面积为 $A_{\text{ctrl}}$，1 个 FP32 ALU 面积为 $A_{\text{ALU}}$（实际芯片中 $A_{\text{ctrl}} \gg A_{\text{ALU}}$）：
- **标量多核方案**（$W$ 个独立核）：总面积 $W (A_{\text{ctrl}} + A_{\text{ALU}})$，每个 ALU 承担的固定控制面积为 $A_{\text{ctrl}}$；
- **宽 SIMD 单核方案**（$W$ 宽向量核）：总面积 $A_{\text{ctrl}} + W \cdot A_{\text{ALU}}$，每个 ALU 分摊的控制面积暴降至 $A_{\text{ctrl}} / W$。

![Slide 59：单核双发射超标量、双核标量与四核 8 宽 SIMD 三种微架构对比，直观展现 ILP、多核 TLP 与核内 SIMD 在取指译码单元与执行单元配比上的结构差异](/assets/images/multicore1_s59.png)

现代处理器在软硬件界面上分化出两种截然不同的 SIMD 实现路径（Slides 56–58, 107）：

<div class="compare-grid">
  <div class="compare-card">
    <h4>显式 SIMD（Explicit SIMD · 现代 CPU）</h4>
    <p><strong>编译期静态向量化</strong>：由程序员手写 Intrinsics、并行语言（如 <a href="../lec03-multicore2/">ISPC</a> / <code>forall</code>）或编译器自动向量化生成。反汇编二进制文件时能直接看到宽向量指令（<code>vmulps</code>、<code>vaddps</code>）。</p>
    <p><strong>主流宽度</strong>：ARM NEON 128-bit（4×FP32）、Intel AVX2 256-bit（8×FP32）、Intel AVX-512 512-bit（16×FP32）。宽度直接编码进 ISA 指令集，换代升级需重新编译。</p>
  </div>
  <div class="compare-card">
    <h4>隐式 SIMD / SIMT（Implicit SIMD · 现代 GPU）</h4>
    <p><strong>运行期硬件动态打包</strong>：编译器输出的内核指令流仍是<strong>标量指令</strong>（单线程视角），但硬件始终把 $W$ 个程序实例（如 NVIDIA 32 线程组成 1 个 Warp）绑定在同一组 SIMD ALU 上锁步执行。</p>
    <p><strong>主流宽度</strong>：8 至 32 宽（NVIDIA GPU 为 32-lane Warp）。指令集与硬件物理 SIMD 宽度解耦，但一旦控制流发散，最坏效率可暴跌至 $1/32$。</p>
  </div>
</div>

### 2.4 SIMD 分支发散（Divergence）的精确数学模型

由于同一 SIMD 单元的所有通道共享单一 PC 与指令广播总线，遇到数据相关的条件分支 `if (cond) { A } else { B }` 时，硬件无法让不同通道同时执行不同指令，只能通过**执行掩码**（Execution Mask / Predication）逐个串行执行所有被至少一个通道命中的分支路径，并将未命中通道的 ALU 写回结果屏蔽丢弃。

<div class="formula-card" markdown="1">
<div class="box-label">核心定量公式 · SIMD 分支区间有效利用率</div>

设 SIMD 宽度为 $W$，互斥多路分支中共有 $B$ 条被至少一个通道进入的路径，第 $k$ 条路径含 $t_k$ 条（等吞吐）指令，且激活通道数为 $n_k$（满足 $\sum_{k=1}^{B} n_k = W$）。则在分支块内部，硬件消耗的总 ALU 槽位为 $W \cdot \sum_{k=1}^{B} t_k$，实际产生有效写回的槽位为 $\sum_{k=1}^{B} n_k t_k$，故有效利用率为：

$$U_{\text{SIMD}} = \frac{\sum_{k=1}^{B} n_k \cdot t_k}{W \cdot \sum_{k=1}^{B} t_k}$$

</div>

代入讲义 Slide 53 的经典算例：
- 向量宽 $W = 8$，条件 `t > 0.0` 在 8 个通道上的布尔掩码为 `[T, T, F, T, F, F, F, F]`，故 $n_{\text{if}} = 3$，$n_{\text{else}} = 5$；
- `if` 分支包含 3 条算术指令（`t = t * t`、`t = t * 50.0`、`t = t + 100.0`），故 $t_{\text{if}} = 3$；
- `else` 分支包含 2 条算术指令（`t = t + 30.0`、`t = t / 10.0`），故 $t_{\text{else}} = 2$。

代入公式立即算出分支块内的精确硬件利用率：

$$U_{\text{SIMD}} = \frac{3 \times 3 + 5 \times 2}{8 \times (3 + 2)} = \frac{9 + 10}{40} = \frac{19}{40} = 47.5\%$$

分支汇合后（`<resume unconditional code>`），所有通道重新恢复全宽 $100\%$ 执行。

![Slide 53：8 宽 SIMD 在条件分支期间的掩码执行时序图。橙色 if 块期间仅 ALU 1、2、4 有效（其余 5 路标红叉屏蔽），浅蓝色 else 块期间仅 ALU 3、5–8 有效，5 个分支周期内仅 19/40 = 47.5% 的 ALU 槽位贡献有效计算，汇合后恢复全宽运行](/assets/images/multicore1_s53.png)

由此直接导出两个决定实际代码生死的极端退化边界：
1. **单 `if` 最坏退化（Slide 54 Breakout Question）**：令 $n_{\text{if}} = 1,\; t_{\text{if}} = T$，无 `else` 块（$t_{\text{else}} = 0$）。其余 $W-1$ 个通道全程陪跑：
   $$U_{\min} = \frac{1 \cdot T}{W \cdot T} = \frac{1}{W}$$
   在 8 宽 AVX2 上跌至 $\mathbf{12.5\%}$，在 16 宽 AVX-512 上跌至 $\mathbf{6.25\%}$，在 32 宽 GPU Warp 上仅剩 $\mathbf{3.125\%}$！
2. **数据依赖变长循环（Mandelbrot 陷阱）**：当 `while (iter < max_iter && cond)` 的退出次数 $c_1, c_2, \dots, c_W$ 随通道数据变化时，整个向量必须运行至最慢通道退出为止，受制于严格木桶效应：
   $$U_{\text{loop}} = \frac{\sum_{i=1}^{W} c_i}{W \cdot \max_{1 \le i \le W} c_i}$$

> **关键术语辨析（Slide 55）**：**相干控制流（Coherent Control Flow）**是 SIMD 高效运行的**必要条件**（同向量内所有通道全 `True` 或全 `False` 时均无发散开销，现代硬件/编译器会在全 `False` 时直接跳过整个分支块）；但它**不是**跨多核并行的必要条件——每个独立物理核心拥有独立的 PC 与取指译码器，天然可以执行完全不同的指令流。

---

### 2.5 访存延迟、缓存局部性与能耗墙的硬物理约束

解决了“算力从哪来”之后，本讲下半场（Slides 15–25, 62–67）直指并行计算真正的头号杀手：**喂不饱 ALU 的内存系统**。

#### 延迟跨越两个数量级，能耗跨越三个数量级

根据讲义给出的 Intel Kaby Lake（4 GHz）延迟实测（Slide 24 / 64）与 Bill Dally（NVIDIA）/ Tom Olson（ARM）的能耗量级（Slide 25）：

| 存储层级 / 操作 | 典型容量（CPU） | 访问延迟（4 GHz 周期 / 纳秒） | 64-bit 操作能耗 | 10 GB/s 带宽对应功耗 |
| :--- | :---: | :---: | :---: | :---: |
| 整数逻辑运算（仅 ALU） | — | ~1 cycle（0.25 ns） | ~1 pJ | — |
| 浮点逻辑运算（仅 ALU） | — | ~3–4 cycles | ~20 pJ | — |
| 片上 L1 Cache / 局部 SRAM（1 mm） | 32 KB / 核 | 4 cycles（1.0 ns） | ~26 pJ（3.25 pJ/B） | ~0.033 W |
| 片上 L2 Cache | 256 KB / 核 | 12 cycles（3.0 ns） | — | — |
| 片上共享 L3 Cache | 8–20 MB | 38 cycles（9.5 ns） | — | — |
| 片外 DRAM（LPDDR / DDR4 最佳） | 16–64 GB | **~248 cycles（~62 ns）** | **~1200 pJ（150 pJ/B）** | **~1.5–1.6 W** |

> **能耗定量核算**：以 $10\text{ GB/s}$ 速率从移动 LPDDR 读取数据，相当于每秒执行 $\frac{10 \times 10^9\text{ B/s}}{8\text{ B}} = 1.25 \times 10^9$ 次 64-bit 传输；乘以 $1200\text{ pJ} = 1.2 \times 10^{-9}\text{ J}$，仅数据读取就消耗 $\mathbf{1.5\text{ W}}$（计入内存控制器开销约 $\mathbf{1.6\text{ W}}$），已经超过一整颗手机 GPU 的 $\mathbf{1\text{ W}}$ 功耗上限！

#### 缓存与硬件预取为什么还不够？

缓存（Cache）作为硬件透明实现，以固定大小的**缓存行**（Cache Line，现代 CPU 通常为 64 B）为单位搬运数据，依赖两种局部性缩短停顿（Slides 20–21, 65）：
- **空间局部性（Spatial Locality）**：访问 `0x0` 发生冷缺失（Cold Miss）时会把整条缓存行 `0x0..0x3` 载入，随后访问 `0x1, 0x2, 0x3` 全部命中；
- **时间局部性（Temporal Locality）**：工作集小于缓存容量时，近期访问过的数据再次访问即可命中；一旦工作集超过缓存总容量（如 Slide 21 中 16 字节数组在 8 字节 2-line LRU 缓存上两轮遍历），旧缓存行会在复用前被驱逐，触发灾难性的**容量缺失（Capacity Miss）**。

现代 CPU 还内置**硬件数据预取器（Hardware Prefetcher，Slide 66）**，通过监测规律步长提前将数据拉入缓存以隐藏延迟。但在面对不规则访问或数据依赖的间接寻址时（Slide 67）：

```cpp
int x = some_function();   // 运行期动态算出不可预测的下标
int y = A[x];              // 缓存未命中 + 硬件预取彻底失效！
```

硬件既无法命中缓存、又猜不到下一个地址（猜错反而浪费宝贵主存带宽并污染缓存），单线程核心只能白白停顿数百个周期。**这正是引入硬件多线程的终极动机。**

---

### 2.6 硬件多线程（IMT / SMT）、Little's Law 与上下文存储权衡

#### 精确周期填充下界与 Little's Law 统一推导

硬件多线程（Hardware Multi-Threading）**绝不缩短单次 DRAM 访问的物理延迟** $L_{\text{mem}}$（Slide 86），而是在核心内维护多套寄存器上下文（PC + 通用/向量寄存器），当线程 0 因访存陷入 $L_{\text{mem}}$ 周期的停顿时，立即在下一周期切换执行其他就绪线程的算术指令，把停顿空档彻底填平。

考虑讲义 Slide 78–85 的标准模型：单发射核心每周期执行 1 条算术指令；每个线程循环执行 $T_{\text{compute}}$ 周期的算术指令，随后触发一次耗时 $L_{\text{mem}}$ 周期的访存加载。

<div class="formula-card" markdown="1">
<div class="box-label">核心定量模型 · 延迟隐藏线程数下界与核心利用率</div>

1. **精确周期填充条件**：线程 0 停顿的 $L_{\text{mem}}$ 周期内，每个其他线程可贡献 $T_{\text{compute}}$ 周期的计算，故额外需要的在途线程数为 $N_{\text{extra}} \ge L_{\text{mem}} / T_{\text{compute}}$。加上当前占用 ALU 的线程 0 本身，达到 $100\%$ ALU 利用率所需的**最小硬件线程总数**为：
   $$N_{\text{total}} \ge \left\lceil 1 + \frac{L_{\text{mem}}}{T_{\text{compute}}} \right\rceil$$
2. **任意线程数 $N$ 下的实际核心利用率**：
   $$U_{\text{core}}(N) = \min\!\left(1,\;\; \frac{N \cdot T_{\text{compute}}}{T_{\text{compute}} + L_{\text{mem}}}\right)$$
3. **排队论 Little's Law 统一视角（$\text{Concurrency} = \text{Throughput} \times \text{Latency}$）**：
   - **线程域**：稳态下每经过 $T_{\text{compute}}$ 周期即发出 1 次新访存，发射率 $\lambda = 1 / T_{\text{compute}}$；每次访存驻留时间 $W = L_{\text{mem}}$，故任意时刻处于在途等待的线程数至少为 $N_{\text{in-flight}} = \lambda \cdot W = L_{\text{mem}} / T_{\text{compute}}$（加上 ALU 上正在执行的 1 个线程即得 $1 + L_{\text{mem}}/T_{\text{compute}}$；当 $L_{\text{mem}} \gg T_{\text{compute}}$ 时工程上常近似为 $L_{\text{mem}}/T_{\text{compute}}$）。
   - **带宽域（Bandwidth-Delay Product）**：要打满内存带宽 $\text{BW}$，全芯片必须同时维持的在途访存字节数为：
     $$\text{Bytes}_{\text{in-flight}} = \text{BW} \times L_{\text{mem}}$$

</div>

立刻核验讲义 Slide 79–85 的全部课堂算例与真实芯片数据：
- **Slide 79–83（$T_{\text{compute}} = 3,\; L_{\text{mem}} = 12$）**：
  - 1 线程：$U = \frac{3}{15} = 20\%$；2 线程：$U = \frac{6}{15} = 40\%$；
  - 满载阈值：$N_{\text{total}} = 1 + \frac{12}{3} = \mathbf{5}$ 线程（$U = 100\%$）；继续加到 8 线程仍为 $100\%$，收益饱和。
- **Slide 84–85（$T_{\text{compute}} = 6,\; L_{\text{mem}} = 12$）**：
  - 满载阈值降至 $N_{\text{total}} = 1 + \frac{12}{6} = \mathbf{3}$ 线程！这印证了 Slide 87 的黄金定律：**每次访存伴随的算术指令越多（算术强度越高），隐藏延迟所需的硬件线程数就越少。**
- **CPU vs GPU 带宽-延迟积反差**：
  - **Intel Kaby Lake CPU**（$\text{BW} = 38\text{ GB/s},\; L_{\text{mem}} \approx 62\text{ ns}$）：$\text{Bytes}_{\text{in-flight}} \approx 2.36\text{ KB}$（仅约 37 条 64 B 缓存行），依靠深度乱序窗口与预取即可接近饱和。
  - **NVIDIA V100 GPU**（$\text{BW} = 900\text{ GB/s},\; L_{\text{mem}} \approx 300\text{ ns}$）：$\text{Bytes}_{\text{in-flight}} \approx \mathbf{270\text{ KB}}$！这正是 V100 必须在 80 个 SM 上并发驻留高达 $80 \times 64 \times 32 = \mathbf{163,840}$ 个逻辑数据项的物理原因。

#### IMT vs SMT 逐周期调度解剖

硬件多线程按单周期内可发射指令的来源分为两类（Slides 88, 102–104）：
- **交错多线程（IMT / Temporal Multi-Threading）**：每个时钟周期从多个就绪线程中选择 **1 个线程**发射指令至核心 ALU，线程在时间轴上交替推进；
- **同时多线程（SMT / Simultaneous Multi-Threading）**：结合超标量多执行单元，在同一时钟周期内从**多个不同线程**同时发射独立指令到空闲的异构 ALU（如 Intel Hyper-Threading 2-way SMT），既隐藏长延迟停顿，又填补单个线程 ILP 不足留下的发射槽位气泡。

```text
Cycle:   01  02  03  04  05  06  07  08  09  10  11  12
--------------------------------------------------------------------
[1] 单线程标量核 (T_comp=3, L_mem=6)  -> ALU 利用率 = 3/9 = 33.3%
ALU0  :  T0  T0  T0   .   .   .   .   .   .  T0  T0  T0
        |<--计算-->|<-------访存停顿------->|

[2] 交错多线程 IMT (3 线程, 1 ALU)    -> ALU 利用率 = 9/9 = 100%
ALU0  :  T0  T0  T0  T1  T1  T1  T2  T2  T2  T0  T0  T0
        (每周期仅服务 1 个线程；T0 停顿期间 T1/T2 无缝接力)

[3] 异构超标量 + SMT (Slide 104: 4 线程, 1 标量 ALU + 1 8宽向量 ALU)
Scalar:  T3s T1s T2s T0s T3s T1s T2s T0s T3s T1s T2s T0s
Vec8  :  T0v T0v T2v T2v T1v T1v T3v T3v T0v T0v T2v T2v
         ^ 同一周期内，指令流 0 的 vector_mul 与指令流 3 的标量 mul 并发执行！
```

![Slide 104：4 硬件线程异构 2 路超标量核心示意图。左侧 4 条独立指令流中，橙色箭头标示核心在同一时钟周期内同时从指令流 0 发射 vector_mul 至 8 宽向量 ALU、并从指令流 3 发射 mul 至标量 ALU，融合了时间交错（IMT）与同时多线程（SMT）](/assets/images/multicore1_s104.png)

#### 没有免费的午餐：片上寄存器容量与占用率（Occupancy）约束

片上上下文存储（寄存器文件 Register File）是一块固定面积的高速 SRAM（Slides 75–77），直接决定延迟隐藏上限与单线程工作集之间的生死权衡：

```text
固定容量片上寄存器文件（例如 NVIDIA V100 单 SM = 256 KB = 65,536 个 32-bit 寄存器）
================================================================================
配置 A · 多而小的上下文（16 个轻量上下文）-> 强延迟隐藏，但复杂核易触发寄存器溢出 (Spill)
[C0][C1][C2][C3][C4][C5][C6][C7][C8][C9][C10][C11][C12][C13][C14][C15]

配置 B · 少而大的上下文（4 个重量上下文） -> 容纳大局部工作集，但延迟隐藏能力骤降 4x
[     Context 0     ][     Context 1     ][     Context 2     ][     Context 3     ]
================================================================================
```

以 NVIDIA V100 单 SM 为例（Slide 92）：共有 4 个子核 × 64 KB = **256 KB 寄存器文件**（65,536 个 32-bit 寄存器），硬件上限支持 **64 个 Warp**（2,048 个线程）同时驻留。
- 欲打满 64 Warp（$100\%$ 占用率），每线程平均寄存器用量不得超过 $\frac{65,536}{2048} = \mathbf{32}$ 个；
- 若某 CUDA Kernel 局部变量过多导致编译器每线程分配 **64 个寄存器**，单 SM 驻留上限立即腰斩至 $\lfloor 65536 / (64 \times 32) \rfloor = 32$ 个 Warp（$50\%$ 占用率），极易跌破 Little's Law 所需的延迟隐藏阈值。

---

### 2.7 真实处理器量化对比与五大高频工程误区（Pitfalls）

将本讲登场的三大代表性芯片（Slides 60–61, 89–93, 106）置于同一套定量标尺下对比，即可看清 CPU、众核与 GPU 在硬件资源配比上的根本分化：

| 架构指标 | 教学假想芯片（Slide 89） | Intel Core i7-7700K（Kaby Lake） | NVIDIA V100 GPU（Volta） |
| :--- | :---: | :---: | :---: |
| **物理核心数** | 16 cores | 4 cores | 80 SMs（每 SM 4 子核） |
| **每核 SIMD 算力单元** | 1 × 8-wide SIMD | 3 × 8-wide AVX2（2 MUL+ADD + 1 ADD）+ 4 标量 | 每 SM 4 × 16-wide FP32（2 周期执行 1 次 32-wide Warp 乘加） |
| **每核硬件线程上下文** | 4 threads / core | 2 threads / core（2-way SMT） | 64 Warps / SM（每 Warp 32 通道） |
| **全芯片并发数据项需求** | $16 \times 4 \times 8 = \mathbf{512}$ | $4 \times 2 \times 8 = 64$（不含 3 路超标量 ILP） | $80 \times 64 \times 32 = \mathbf{163,840}$ |
| **峰值 FP32 算力（讲义口径）** | — | ~400 GFLOP/s（$4 \times 8 \times 3 \times 4.2\text{ GHz}$） | ~16,000 GFLOP/s（$80 \times 128 \times 1.6\text{ GHz}$，~250 W） |
| **片外主存带宽** | — | ~38 GB/s（DDR4） | 900 GB/s（HBM2，4096-bit 位宽） |
| **机器平衡脊点（FLOP/Byte）** | — | $\frac{400}{38} \approx \mathbf{10.5\text{ FLOP/B}}$ | $\frac{16000}{900} \approx \mathbf{17.8\text{ FLOP/B}}$ |

> **算力口径注记**：Slide 60 以每 8-wide 单元每周期 1 次普通算术计得 $4 \times 8 \times 3 \times 4.2 = 403.2 \approx 400\text{ GFLOP/s}$；若按双端口 FMA（2 FLOP/cycle）计，i7-7700K 的理论 FMA 峰值为 $4 \times 8 \times 2 \times 2 \times 4.2 \approx 537.6\text{ GFLOP/s}$。无论采用哪种口径，核心结论不变：现代芯片每搬运 1 字节片外数据都必须配以十余次乃至数百次浮点运算（详见 [Lecture 06](../lec06-perfopt2/) 与 [Lecture 09](../lec09-dnninference/) 的 Roofline 分析）。

归结全讲，高效驱动现代并行处理器必须同时满足 **Slide 94 三大铁律**：
1. **足够宽的并行工作量**：足以填满所有核心与所有向量通道；
2. **同组工作项控制流相干**：确保 SIMD 通道不被分支掩码严重折损；
3. **超额暴露并发任务数**：工作项数量须远大于物理 ALU 总数，以便硬件多线程通过交错切换隐藏访存延迟。

在工程实践与课程实验（如 [Asst 1](../lab-asst1/) 与 [WA1](../written1/)）中，以下**五大高频误区**（Pitfalls）最容易导致性能反常：

- **误区 1：误以为开启超线程（SMT）能让核心算力翻倍**。硬件多线程只复制寄存器上下文，**不增加 ALU 数量**（Slide 88）。若单线程已将核心内的全部向量 ALU 跑满（高算术强度、几乎无 Cache Miss），在同一物理核上再塞入第 2 个计算密集线程，不仅零提速，还常因争抢共享的 32 KB L1 缓存导致总吞吐倒退。
- **误区 2：误以为硬件多线程缩短了访存延迟**。单次 DRAM 加载依然耗时 ~250 周期；多线程只是用其他线程的算术指令“盖住”了等待时间。如果程序只有 1 条关键路径线程，或需要极低的单请求尾延迟，硬件多线程完全无能为力。
- **误区 3：混淆软件线程数与硬件上下文数（Oversubscription 陷阱）**。硬件线程切换只需 **0–1 周期**（上下文常驻片上寄存器）；而当软件启动的 OS 线程数超过逻辑核数时（如 Slide 108 思考题中在 4 逻辑核上起 5 个线程），操作系统被迫通过时间片轮转执行软件上下文切换——把寄存器刷回内存再换入，耗费数千周期并彻底冲刷 L1/L2 缓存。
- **误区 4：忽略分支发散与变长循环中的“木桶效应”**。在 SIMD/Warp 执行中，即便 $87.5\%$（7/8）的通道只需 1 个周期就结束，只要同组内有 1 个通道进入长分支或高迭代循环，整个向量单元都必须陪跑到最慢通道结束。
- **误区 5：在内存带宽受限内核上盲目压榨算力**。例如向量加法 `z[i] = x[i] + y[i]` 每执行 1 次 FLOP 需搬运 12 字节（算术强度仅 $0.083\text{ FLOP/B}$，远低于 Kaby Lake 的 $10.5\text{ FLOP/B}$ 与 V100 的 $17.8\text{ FLOP/B}$）。此时即便加满线程与 AVX-512，也会立刻死死撞在主存带宽墙上，ALU 利用率跌破 $1\%$。

---

## 三、互动实验与自测思考题

### 3.1 互动实验：多核 × SIMD 联合加速与串行瓶颈沙盒

下方交互计算器精确建模了**多核数 $C$ × SIMD 向量宽 $W$** 与 **Amdahl 串行残余** $(1-p)$ 的联合效应。建议按以下三步完成定量对照实验：

1. **对照 Slide 59 四核 8 宽 SIMD**：将参数设为 $C = 4$、$W = 8$（理论总并行度 $32\times$），先观察 $p = 95\%$ 时的实测上限（$12.55\times$，硬件效率 $39.2\%$），再将 $p$ 推至 $99\%$，体会消除 $4\%$ 串行段如何让加速比跃升至 $24.43\times$（效率翻倍至 $76.3\%$）。
2. **对照 Slide 48 十六核 8 宽 SIMD**：设为 $C = 16$、$W = 8$（理论总并行度 $128\times$），在 $p = 95\%$ 下观察硬件效率如何暴跌至 $\mathbf{13.6\%}$（加速比仅 $17.41\times$，被 $20\times$ 天花板死死压住）。
3. **验证标量多核 vs 宽 SIMD 等价并行度**：对比“$C=32, W=1$（32 标量核）”与“$C=4, W=8$（4 核 AVX2）”，二者理论总并行度均为 $32\times$，但后者省下了 $7/8$ 的取指译码控制面积与功耗——代价则是要求代码具备高度相干的数据并行控制流。

<div data-widget="cs149-amdahl-simd"></div>

### 3.2 高质量工程自测思考题

尝试在不展开解析的前提下独立完成以下四道定量推导题（全面覆盖本讲四大核心考点及 [WA1](../written1/) 高频题型），再点击展开核对完整解答。

<details class="problem-details">
<summary>自测题 1：SIMD 分支发散精确核算、单 if 最坏构造与 Mandelbrot 变长循环（Slide 53–54 深化）</summary>
<div class="details-body" markdown="1">

**题目**：
1. 某 **16 宽 AVX-512** 核心执行一段 `forall` 循环：循环体入口先执行 4 条无条件浮点指令，随后进入 `if / else` 分支（`if` 块含 10 条指令，`else` 块含 6 条指令），汇合后再执行 2 条无条件指令。假设所有指令吞吐均为 1 周期且无访存停顿。若某组 16 个元素中有 3 个走 `if`、13 个走 `else`，求**整个循环体**的 SIMD 平均 ALU 利用率，以及相比理想无发散执行的时间膨胀倍数。
2. 回答 Slide 54 的课堂思考题：仅用一条不带 `else` 的 `if` 语句，如何在 8 宽 SIMD 上构造出利用率逼近 $1/8$ 的最坏代码？如果同组 8 个元素的条件判断**全部为假**（`False`），硬件还会付出分支发散代价吗？
3. 在 [Asst 1](../lab-asst1/) 的 Mandelbrot 集合计算中，8 宽向量通道的循环退出迭代次数分别为 `[2, 2, 2, 2, 2, 2, 2, 256]`，求该向量在循环期间的有效通道利用率。

**解析与推导**：

1. **逐段核算有效 ALU-周期与总槽位**：
   - 入口无条件段（4 周期）：$16 \times 4 = 64$ 有效工作，消耗 $64$ 槽位；
   - `if` 分支段（10 周期）：$3 \times 10 = 30$ 有效工作，消耗 $16 \times 10 = 160$ 槽位；
   - `else` 分支段（6 周期）：$13 \times 6 = 78$ 有效工作，消耗 $16 \times 6 = 96$ 槽位；
   - 出口无条件段（2 周期）：$16 \times 2 = 32$ 有效工作，消耗 $32$ 槽位。
   - 汇总：实际总周期 $T_{\text{actual}} = 4 + 10 + 6 + 2 = 22$ 周期；总槽位 $16 \times 22 = 352$；总有效计算量 $64 + 30 + 78 + 32 = 204$。
   - **整体 SIMD 利用率**：
     $$U_{\text{total}} = \frac{204}{352} = \frac{51}{88} \approx 57.95\%$$
   - **时间膨胀倍数**：完成同等 204 次标量有效运算在满载 16 宽 SIMD 上理论只需 $204 / 16 = 12.75$ 周期，故分支发散造成了 $\frac{22}{12.75} = \frac{88}{51} \approx \mathbf{1.73\times}$ 的执行时间膨胀。
2. **单 `if` 最坏构造与全 `False` 跳过**：
   - **最坏构造**：让每 8 个连续元素中恰好 1 个满足条件（如 `if (i % 8 == 0)`），并在 `if` 体内放入极重计算（如 $K = 1000$ 次迭代），分支外指令数极少。有效工作为 $K$，消耗槽位为 $8K$，利用率严格逼近 $1/8 = 12.5\%$。
   - **全 `False` 情形**：现代显式 SIMD 编译器会插入掩码零检测与条件跳转（如 x86 `vptest` + `jz`），GPU 硬件 Warp 调度器同样支持全 0 掩码直接跳过分支体。因此只要组内 8 个通道保持**相干**（全 `True` 或全 `False`），分支零发散！这正是后续通过数据重排与 Stream Compaction（见 [Lecture 08](../lec08-dataparallel/)）提升 SIMD 效率的理论依据。
3. **Mandelbrot 变长循环木桶效应**：
   $$U_{\text{loop}} = \frac{7 \times 2 + 256}{8 \times 256} = \frac{270}{2048} \approx \mathbf{13.18\%}$$
   仅 1 个靠近分形边界的高迭代像素，就拖累了同向量其余 7 个极早逃逸像素陪跑 254 轮空转。

</div>
</details>

<details class="problem-details">
<summary>自测题 2：硬件多线程 Little's Law 推导与寄存器容量受限下的真实利用率</summary>
<div class="details-body" markdown="1">

**题目**：
某简化单核交错多线程（IMT）处理器拥有 1 个 8 宽 FP32 SIMD 向量 ALU（每周期可执行 1 条 8 宽向量算术指令）和固定容量为 **24 KB** 的片上向量寄存器文件（每个 8 宽 `float` 向量寄存器占 $8 \times 4 = 32\text{ B}$）。现运行某向量内核，每个硬件线程循环执行 **5 条向量算术指令**，随后发起 1 次耗时 **45 周期**的向量访存加载：
1. 忽略寄存器容量上限，使向量 ALU 达到 $100\%$ 利用率最少需要多少个硬件线程？
2. 若编译器为每个硬件线程分配了 **128 个**向量寄存器，该核心物理上最多能同时驻留几个硬件线程？此时真实 ALU 利用率是多少？
3. 工程师通过循环重构将每线程活跃向量寄存器压降至 **64 个**（每轮算术指令数仍为 5 条、访存延迟仍为 45 周期），此时实际 ALU 利用率跃升至多少？相对重构前加速几倍？

**解析与推导**：

1. **无容量约束下的最小硬件线程数**：
   已知 $T_{\text{compute}} = 5$ cycles，$L_{\text{mem}} = 45$ cycles。由周期填充公式与 Little's Law：
   $$N_{\text{ideal}} = 1 + \frac{L_{\text{mem}}}{T_{\text{compute}}} = 1 + \frac{45}{5} = \mathbf{10\text{ 个硬件线程}}$$
   其中 1 个线程占据 ALU 执行，其余 9 个线程在途等待访存返回，正好以 $9 \times 5 = 45$ 周期完全填满停顿窗口。
2. **128 向量寄存器/线程时的占用率瓶颈**：
   - 每线程占用寄存器空间：$128 \times 32\text{ B} = 4096\text{ B} = 4\text{ KB}$；
   - 24 KB 寄存器文件最多容纳：$N_{\max,1} = \lfloor 24\text{ KB} / 4\text{ KB} \rfloor = \mathbf{6}$ 个硬件线程；
   - 因 $6 < 10$，每个 $5 + 45 = 50$ 周期的轮回中，核心仅工作 $6 \times 5 = 30$ 周期，停顿 20 周期，实际利用率为：
     $$U_1 = \frac{6 \times 5}{5 + 45} = \frac{30}{50} = \mathbf{60\%}$$
3. **压降至 64 向量寄存器/线程后的性能跃升**：
   - 每线程仅占 $64 \times 32\text{ B} = 2\text{ KB}$，物理驻留上限翻倍至 $N_{\max,2} = \lfloor 24\text{ KB} / 2\text{ KB} \rfloor = \mathbf{12}$ 个硬件线程；
   - 由于 $12 \ge N_{\text{ideal}} = 10$，核心每个周期均可调度就绪线程，真实 ALU 利用率跃升至 $\mathbf{100\%}$，端到端吞吐直接提升 $\frac{100\%}{60\%} = \mathbf{1.67\times}$！这正是 GPU/CUDA 性能调优中限制单线程寄存器用量（如 NVCC `--maxrregcount`）以换取高 Occupancy 的底层数学原理。

</div>
</details>

<details class="problem-details">
<summary>自测题 3：Slide 108 操作系统线程调度映射（2 线程 vs 5 线程）与内存带宽墙诊断</summary>
<div class="details-body" markdown="1">

**题目**：
考虑 Slide 108 给出的处理器：共 **2 个物理核心**，每核支持 **2 个硬件执行上下文**（操作系统可见 4 个逻辑核），每核为异构 2 路超标量（1 个标量 ALU + 1 个 8 宽 FP32 SIMD ALU），主频 3.0 GHz，系统片外 DDR4 内存带宽为 **30 GB/s**。
1. 该芯片单精度向量峰值算力（按每周期 1 次普通 ADD/MUL 而非 FMA 计算）是多少 GFLOP/s？若要填满全芯片全部核心、硬件上下文与 SIMD 通道，应用至少应暴露多少份独立数据项？
2. 回答 Slide 108 思考题第一问：若 C++ 程序启动 **2 个**纯向量计算密集型线程，操作系统应如何将其映射到 4 个硬件上下文？错误放置会损失多少算力？
3. 回答 Slide 108 思考题第二问：若程序改为启动 **5 个**完全相同的计算密集型工作线程（均执行等量工作并在末尾 `join()` 汇合），操作系统调度时会发生什么性能退化？
4. 若程序执行向量缩放 `y[i] = a * x[i]`（数组远超 L3 缓存，每元素 1 FLOP，理想流式写回下读 4 B 写 4 B 共 8 B 主存流量），即使开满 4 个硬件线程且完美 SIMD 向量化，实际可达的最高浮点吞吐量是多少？

**解析与推导**：

1. **峰值算力与全芯片并发度**：
   - 峰值 FP32 向量算力：$2\text{ cores} \times 8\text{ lanes/core} \times 1\text{ FLOP/cycle} \times 3.0\text{ GHz} = \mathbf{48\text{ GFLOP/s}}$；
   - 填满全部硬件槽位所需的最小独立数据项：$2\text{ cores} \times 2\text{ contexts/core} \times 8\text{ lanes} = \mathbf{32\text{ 份}}$。
2. **2 个计算密集型线程的最优 OS 放置**：
   - **正确策略（跨核分散）**：分配至 Core 0 的 Context 0 与 Core 1 的 Context 0。两个线程各自独占 1 套 8 宽 SIMD ALU 与私有 L1/L2 缓存，总吞吐打满 $48\text{ GFLOP/s}$；
   - **错误策略（同核挤占）**：若 OS 将两个线程放在同一物理核的 2 个上下文中，它们被迫争抢唯一 1 套 8 宽 SIMD ALU，而另一物理核彻底闲置，峰值吞吐腰斩至 $24\text{ GFLOP/s}$（损失 $50\%$ 算力）。
3. **5 个工作线程的超额订阅（Oversubscription）退化**：
   - 5 个软件线程超过 4 个硬件上下文，操作系统必须启用时间片轮转抢占调度：每次 OS 上下文切换需陷入内核保存/恢复完整寄存器状态（数千周期开销）并冲刷核内缓存；
   - 更致命的是**波次负载不均（Wave Quantization / Tail Effect）**：前 4 个线程并行跑完后，或 5 个线程交替抢占 4 个上下文，由于末尾存在 `join()` 同步，整体完成时间不仅无法优于 4 线程（甚至无法优于 2 线程，因每核只有 1 个 SIMD ALU），反而因频繁 OS 切换和负载切分不均导致尾延迟显著恶化。
4. **内存带宽墙诊断**：
   - `y[i] = a * x[i]` 的算术强度为 $I = \frac{1\text{ FLOP}}{8\text{ B}} = 0.125\text{ FLOP/B}$（若计入常规写分配 Cache Write-Allocate，写 `y[i]` 需先将旧缓存行读入，实际主存流量为 12 B，$I = 0.0833\text{ FLOP/B}$）；
   - 受限于 30 GB/s 带宽上限，最高可持续算力仅为：
     $$\text{Perf}_{\max} = 30\text{ GB/s} \times 0.125\text{ FLOP/B} = \mathbf{3.75\text{ GFLOP/s}}$$
     （写分配下更低至 $2.5\text{ GFLOP/s}$），仅占 48 GFLOP/s 硬件算力的 $\mathbf{7.8\%}$（或 $5.2\%$）！该算子严格处于 Memory-Bandwidth Bound 区域，唯有通过**算子融合**（Kernel Fusion）将多个逐元素运算合并在寄存器内完成，才能突破主存带宽天花板。

</div>
</details>

<details class="problem-details">
<summary>自测题 4：缓存容量缺失边界（Slide 65 讨论题）与三类访存隐藏手段选型</summary>
<div class="details-body" markdown="1">

**题目**：
1. 回答 Slide 65 的课堂讨论题：一个 16 字节数组 `0x0..0xF` 被程序完整顺序扫描两遍。假设缓存行大小为 4 字节（共 4 条缓存行：`0x0`、`0x4`、`0x8`、`0xC`），采用 LRU 替换策略：
   - 当缓存总容量为 **2 条缓存行（8 字节）** 时，为什么第二遍访问 `0x0` 和 `0x4` 均未命中？统计两遍扫描总共发生多少次冷缺失（Cold Miss）、容量缺失（Capacity Miss）与命中（Hit）？
   - 如果缓存总容量扩大为 **4 条缓存行（16 字节）**，两遍扫描的缺失分布与命中率会发生什么变化？
2. 面对以下三种访存场景，分别指出**多级缓存**、**硬件数据预取**、**硬件多线程**中哪一种是首要有效武器，并说明原因：
   - （A）小尺寸卷积核在 32 KB 图像分块上反复滑动复用；
   - （B）单线程顺序流式扫描 10 GB 大数组做简单归约；
   - （C）图神经网络（GNN）或光线追踪中大量相互独立的随机间接访存 `y = A[idx[k]]`（数组远大于 L3 缓存）。

**解析与推导**：

1. **2-line（8 B）vs 4-line（16 B）缓存行为精确追踪**：
   - **2-line LRU 缓存**：
     - 第一遍扫描：`0x0, 0x4, 0x8, 0xC` 触发 **4 次 Cold Miss**，每行其余 3 字节借空间局部性命中（12 次 Hit）。加载 `0x8` 时驱逐了 `0x0`，加载 `0xC` 时驱逐了 `0x4`，第一遍结束时缓存内仅剩 `{0x8, 0xC}`。
     - 第二遍扫描：访问 `0x0` 发生 **Capacity Miss**（并驱逐 `0x8`）；紧接着访问 `0x4` 发生 **Capacity Miss**（驱逐 `0xC`）；随后 `0x8`、`0xC` 依次已被驱逐，全部触发 **Capacity Miss**！这正是经典的 **LRU 循环抖动（Thrashing）**。
     - 汇总：32 次访存共 **4 次 Cold Miss + 4 次 Capacity Miss + 24 次 Hit**，命中率 $75\%$，跨轮次时间局部性复用率为 $\mathbf{0\%}$。
   - **4-line LRU 缓存**：
     - 第一遍扫描结束后，全部 4 条缓存行 `{0x0, 0x4, 0x8, 0xC}` 完整驻留片上，无一被驱逐。
     - 第二遍扫描的 16 次访存**全部命中**（0 次 Capacity Miss）！
     - 汇总：32 次访存仅 **4 次 Cold Miss + 0 次 Capacity Miss + 28 次 Hit**，命中率升至 $87.5\%$，片外主存流量直接减半。
2. **三类访存隐藏手段的精准选型**：
   - **场景 A → 多级缓存（时间 + 空间局部性）**：工作集完全装入 L1/L2，缓存直接把延迟压至 4–12 周期，且片上读能耗仅为片外 DRAM 的 $1/46$；
   - **场景 B → 硬件数据预取（规则流式隐藏延迟）**：10 GB 远超 L3 容量导致缓存无法复用，但单调连续地址步长极易被硬件预取器精准命中，提前将缓存行拉入 L1/L2 消除停顿（最终性能受制于主存带宽上限）；
   - **场景 C → 硬件多线程（不规则延迟隐藏）**：工作集远大于 L3 导致缓存失灵，随机间接寻址导致预取器失灵（甚至污染缓存）；此时唯有暴露海量独立并发任务，借助多线程零开销切换，用其他线程的算术指令覆盖 ~250 周期的 DRAM 停顿。

</div>
</details>

---

掌握了现代多核、SIMD 与硬件多线程的底层物理规则之后，下一步自然要问：**软件程序员如何用优雅且高性能的抽象，将代码同时映射到多核与宽 SIMD 硬件上，而不必天天手写晦涩的 AVX2 Intrinsics？** 请继续前往 [Lecture 03：并行编程抽象与 ISPC（SPMD on SIMD）模型 →](../lec03-multicore2/)，或结合 [书面作业 1（WA1）](../written1/) 与 [Asst 1 源码精解](../lab-asst1/) 立即将本讲定量模型付诸实战。
