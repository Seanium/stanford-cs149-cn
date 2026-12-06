本精学指南深入拆解 **Stanford CS149 Lecture 02（现代多核处理器微架构）** 的底层硬件权衡与量化推导。如果说 Lecture 01 回答了“为什么单核频率缩放撞上功耗墙”，本讲则直接打开现代 CPU 与 GPU 的芯片硅片，给出硬件架构师应对**指令级并行瓶颈（ILP Wall）**、**芯片面积/功耗墙（Area & Power Wall）**以及**访存延迟/带宽墙（Memory Wall）**的三大正交解法：**多核（Multi-Core）**、**SIMD 向量化**与**硬件多线程（IMT / SMT）**。掌握本讲的定量模型，是后续编写高效 ISPC、CUDA 及 AI 加速器 Kernel 的核心前提。

---

## 一、全栈定位：本讲解决哪三大硬件瓶颈？

在现代计算系统栈中，软件程序员面对的是“线性字节数组内存 + 顺序指令流”的简洁抽象，但芯片内部必须同时对抗三道物理高墙：

| 硬件瓶颈 | 物理根源 | 传统单核的局限 | 现代并行微架构解法 |
| :--- | :--- | :--- | :--- |
| **1. ILP 墙与面积收益递减** | 单条指令流存在密集的数据依赖（RAW）与控制依赖（分支） | 堆砌乱序执行（OoO）窗口与分支预测器服从 **Pollack 法则**：性能仅按 $\sqrt{\text{面积}}$ 增长 | **多核（Multi-Core）**：用多个更简洁的核心替代超大单核，面积换吞吐线性扩展 |
| **2. 取指译码控制墙** | 取指、译码、重命名与调度逻辑消耗大量硅片面积与动态功耗 | 每个核心仅配少量标量 ALU，控制/计算硅片比极高 | **SIMD 向量执行**：1 套控制逻辑驱动 $W$ 个 ALU（8–32 宽），摊薄控制成本 |
| **3. 访存延迟与能耗墙** | 片外 DRAM 访问延迟达 ~250 cycles，读 64-bit 能耗 ~1200 pJ（约为浮点运算的 60 倍） | 缓存容量有限、硬件预取在间接寻址（`A[f()]`）下失效，ALU 长时间停顿空转 | **硬件多线程（IMT/SMT）**：维护多套片上寄存器上下文，靠切换线程隐藏停顿 |

<div class="callout" markdown="1">
**核心思维转换：从“延迟导向（Latency-Oriented）”到“吞吐导向（Throughput-Oriented）”**

传统单核 CPU 优化的目标是**最小化单个线程的完成时间**（砸入大容量缓存、超深乱序窗口、激进分支预测器）。现代并行处理器（尤其是 GPU 与众核加速器）则转向**最大化单位面积与单位瓦特下的系统总吞吐量**——即使单个线程的执行时间变长（单核频率更低、线程在就绪队列等待调度），只要能让全芯片成百上千个 ALU 在绝大多数周期都处于有效计算状态，总体性能与能效就能跃升 1–2 个数量级。
</div>

---

## 二、硅片面积博弈：乱序控制逻辑 vs 多核 vs SIMD ALU

### 2.1 为什么继续做大单核会撞墙？（Pollack 法则与双核盈亏点）

现代乱序超标量核心（Out-of-Order Superscalar）为了从单条指令流中自动挖掘 ILP，需要极其昂贵的片上结构：指令译码器、寄存器重命名表（RAT）、重排序缓冲区（ROB）、发射队列（Issue Queue，含昂贵的 $O(N^2)$ 唤醒-选择逻辑）以及庞大的分支预测器。

芯片架构界经典的经验定律 **Pollack's Rule** 指出：在相同工艺下，若将单个微架构核心的硅片面积扩大为原来的 $k$ 倍，其单线程性能仅近似提升 $\sqrt{k}$ 倍：

$$\text{Perf}_{\text{single}}(k \cdot A) \approx \sqrt{k} \cdot \text{Perf}_{\text{single}}(A)$$

反过来看，若我们将原本占面积 $A$ 的“豪华单核”拆分为 $N$ 个面积各为 $A/N$ 的精简核心，则每个精简核的单线程性能约为原来的 $1/\sqrt{N}$；但只要软件能提供充分的线程级并行，芯片总吞吐量将达到：

$$\text{Throughput}_{\text{total}} = N \times \frac{1}{\sqrt{N}} = \sqrt{N} \cdot \text{Perf}_{\text{single}}(A)$$

对应讲义 Slide 33 的数值算例：假设将单核替换为 2 个更简单的核心，虽然每个简单核运行单线程比原先慢 $25\%$（性能 $0.75$），但双核并发时的峰值吞吐变为 $2 \times 0.75 = 1.5\times$。

- **隐含风险（Slide 34）**：如果软件仍然是单线程串行代码（例如未并行化的 `sinx`），它只能跑在其中一个简单核上，性能反而**倒退 $25\%$**！这就是现代硬件倒逼软件必须显式并行化的根本原因。

![Slide 39：Intel "Comet Lake" 第 10 代 Core i9 10 核 CPU（2020）芯片裸片布局图，清晰展示两排共 10 个同构处理器核心如何占据硅片主体面积](/assets/images/multicore1_s39.png)

### 2.2 三种并行机制的硅片结构对比与能耗透视

仅有“多核”仍然不够：每个独立核心都需要复制一整套 `Fetch/Decode`、控制逻辑与私有 L1 缓存。若工作负载是**数据并行（Data-Parallel）**的（例如 `forall` 对数组每个元素执行相同的 `sinx` 泰勒展开），给每个数据元素单独配一套取指译码器是极大的硅片浪费。

SIMD（单指令多数据）的本质是**控制开销摊销（Control Amortization）**：
- 假设 1 套控制逻辑（Fetch/Decode/调度）占面积 $A_{\text{ctrl}}$，1 个 FP32 ALU 占面积 $A_{\text{ALU}}$（通常 $A_{\text{ctrl}} \gg A_{\text{ALU}}$）。
- **标量多核方案**（$W$ 个独立核）：总面积 $W \cdot (A_{\text{ctrl}} + A_{\text{ALU}})$，每个 ALU 承担的控制面积为 $A_{\text{ctrl}}$。
- **$W$ 宽 SIMD 单核方案**：总面积 $A_{\text{ctrl}} + W \cdot A_{\text{ALU}}$，每个 ALU 分摊的控制面积骤降至 $A_{\text{ctrl}} / W$！

![Slide 59：单核双发射超标量、双核标量与四核 8 宽 SIMD 处理器架构对比，直观呈现 ILP、多核 TLP 与核内 SIMD 在取指译码与 ALU 占比上的结构差异](/assets/images/multicore1_s59.png)

同时，结合讲义 Slide 25 给出的 Bill Dally（NVIDIA）与 Tom Olson（ARM）能耗量级，我们可以直接算出**能效瓶颈不在计算，而在数据搬运**：

| 操作 | 能耗（64-bit / 次） | 相对整数运算倍数 | 10 GB/s 带宽对应功耗 |
| :--- | :---: | :---: | :---: |
| 整数运算（仅 ALU 逻辑） | ~1 pJ | $1\times$ | — |
| 浮点运算（仅 ALU 逻辑） | ~20 pJ | $20\times$ | — |
| 局部片上 SRAM（1 mm）读 64 bit | ~26 pJ | $26\times$ | ~0.033 W |
| 片外移动 DRAM（LPDDR）读 64 bit | ~1200 pJ | **$1200\times$** | **~1.5–1.6 W** |

> 换算验证：$10\text{ GB/s} = \frac{10 \times 10^9\text{ B/s}}{8\text{ B/transfer}} = 1.25 \times 10^9\text{ 次 64-bit 传输/s}$，乘以 $1200\text{ pJ} = 1.2 \times 10^{-9}\text{ J}$ 得 **$1.5\text{ W}$**（计入链路与接口开销约 $1.6\text{ W}$），已经超过整个移动 GPU 的 1 W 功耗上限！这直接印证了为何多级缓存与高计算访存比至关重要。

---

## 三、SIMD 向量利用率与分支发散量化分析

在宽 SIMD 单元（CPU AVX2 为 8 宽、AVX-512 为 16 宽、GPU Warp 为 32 宽）上，所有通道（Lane）共享同一条程序计数器（PC）与指令广播总线。当遇到数据相关的条件分支 `if (cond) { A } else { B }` 时，硬件必须通过**执行掩码（Execution Mask / Predication）**串行执行所有被任意通道触发的分支路径。

### 3.1 分支发散下的精确通道利用率公式

设 SIMD 宽度为 $W$，一段互斥多路分支共有 $B$ 个被至少一个通道进入的路径，第 $k$ 条路径包含 $t_k$ 条（等代价）指令且有 $n_k$ 个通道处于激活状态（满足 $\sum_{k=1}^B n_k = W$）。则在分支内部：
- **硬件消耗的总 ALU-周期预算**：$W \cdot \sum_{k=1}^B t_k$
- **实际产生有效写回的 ALU-周期数**：$\sum_{k=1}^B n_k \cdot t_k$

因此，分支区间内的 **SIMD 有效利用率** 为：

$$U_{\text{SIMD}} = \frac{\sum_{k=1}^{B} n_k \cdot t_k}{W \cdot \sum_{k=1}^{B} t_k}$$

将其代入讲义 Slide 53 的实例代码：
- $W = 8$；
- 掩码为 `[T, T, F, T, F, F, F, F]`，故 $n_{\text{if}} = 3$，$n_{\text{else}} = 5$；
- `if` 分支含 3 条运算指令（`t=t*t`, `t=t*50.0`, `t=t+100.0`），故 $t_{\text{if}} = 3$；
- `else` 分支含 2 条运算指令（`t=t+30.0`, `t=t/10.0`），故 $t_{\text{else}} = 2$。

代入公式立即得到该分支块的精确 SIMD 利用率：

$$U_{\text{SIMD}} = \frac{3 \times 3 + 5 \times 2}{8 \times (3 + 2)} = \frac{9 + 10}{40} = \frac{19}{40} = \mathbf{47.5\%}$$

![Slide 53：8 宽 SIMD 在条件分支期间的掩码执行时序图。ALU 1、2、4 在橙色 if 块有效而其余 5 路被屏蔽，随后 ALU 3、5–8 在蓝色 else 块有效而前 3 路被屏蔽，5 个分支周期内仅 19/40 = 47.5% 的 ALU 槽位产生有效计算](/assets/images/multicore1_s53.png)

### 3.2 最坏情况与数据依赖循环陷阱

考察公式的极值条件：
1. **单 `if`（无 `else`）最坏情况**：令 $n_{\text{if}} = 1, t_{\text{if}} = T$，其余 $W-1$ 个通道不执行任何操作（$t_{\text{else}} = 0$）。此时所有 $W$ 个 ALU 都必须陪跑 $T$ 个周期：
   $$U_{\min} = \frac{1 \cdot T}{W \cdot T} = \frac{1}{W}$$
   对于 8 宽 AVX2 仅为 **$12.5\%$**；对于 32 宽 GPU Warp 仅为 **$3.125\%$**！
2. **数据依赖循环（Data-Dependent Loop）**：例如曼德勃罗集（Mandelbrot Set，Lab 1 核心场景）中的 `while (iter < max_iter && |z| < 2)`。设 8 个通道所需迭代次数分别为 $c_1, c_2, \dots, c_W$，则整个向量必须运行到所有通道都退出为止，总耗时由最大值 $\max_i c_i$ 决定，利用率为：
   $$U_{\text{loop}} = \frac{\sum_{i=1}^{W} c_i}{W \cdot \max_{1 \le i \le W} c_i}$$
   哪怕 7 个像素在 1 次迭代就发散逃逸，只要同向量里 1 个像素跑到 256 次迭代，利用率就会暴跌至 $\frac{7 + 256}{8 \times 256} \approx 12.8\%$。

### 3.3 交互探索：Amdahl 定律与 SIMD 分支利用率模拟器

下方交互组件可动态调节多核并行比例、核心数、SIMD 宽度与分支相干度，直观观察串行瓶颈（Amdahl 定律）与发散执行对真实加速比的联合压制：

<div data-widget="cs149-amdahl-simd"></div>

---

## 四、硬件多线程的 Little's Law 推导与上下文存储权衡

### 4.1 隐藏停顿的严格周期条件与 Little's Law 视角

硬件多线程（Hardware Multi-Threading）不缩短单次 DRAM 访问的物理延迟 $L_{\text{mem}}$，而是通过在一个线程等待访存返回期间，切换执行其他硬件线程的算术指令，使 ALU 流水线持续饱和。

考虑讲义 Slide 78–85 的核心模型：单发射标量核心每周期可执行 1 条指令；每个硬件线程循环执行 $T_{\text{compute}}$ 个周期的算术指令，随后触发一次耗时 $L_{\text{mem}}$ 个周期的访存加载（假设加载指令本身在最后算术周期结束时发出，或计入停顿窗口）。

**1. 周期填充推导（Exact Cycle-Filling Bound）**：
当 Thread 0 完成它的 $T_{\text{compute}}$ 周期算术计算并陷入长度为 $L_{\text{mem}}$ 周期的停顿窗口时，核心需要在接下来的 $L_{\text{mem}}$ 个周期内调度其他线程来填满空档。每个其他线程可以提供 $T_{\text{compute}}$ 个周期的计算量，因此**额外需要**的驻留线程数为：

$$N_{\text{extra}} \ge \frac{L_{\text{mem}}}{T_{\text{compute}}}$$

加上正在等待返回的 Thread 0 本身，达到 $100\%$ ALU 利用率所需的**总硬件线程数**满足：

$$N_{\text{total}} \ge \left\lceil 1 + \frac{L_{\text{mem}}}{T_{\text{compute}}} \right\rceil$$

当系统仅有 $N < N_{\text{total}}$ 个硬件线程时，每个轮回周期 $T_{\text{cycle}} = T_{\text{compute}} + L_{\text{mem}}$ 内只能执行 $N \cdot T_{\text{compute}}$ 个有效算术周期，故核心利用率为：

$$U_{\text{core}}(N) = \min\!\left(1,\; \frac{N \cdot T_{\text{compute}}}{T_{\text{compute}} + L_{\text{mem}}}\right)$$

立刻校验讲义 Slide 79–85 的全部算例：
- **情况 A（$T_{\text{compute}} = 3,\; L_{\text{mem}} = 12$）**：
  - $N = 1 \implies U = \frac{1 \times 3}{3 + 12} = \frac{3}{15} = 20\%$
  - $N = 2 \implies U = \frac{2 \times 3}{15} = \frac{6}{15} = 40\%$
  - 满载阈值：$N_{\text{total}} = 1 + \frac{12}{3} = \mathbf{5}$ 线程（$U = \frac{15}{15} = 100\%$）。增加到 8 线程仍为 $100\%$。
- **情况 B（$T_{\text{compute}} = 6,\; L_{\text{mem}} = 12$）**：
  - 满载阈值：$N_{\text{total}} = 1 + \frac{12}{6} = \mathbf{3}$ 线程（$U = \frac{3 \times 6}{18} = 100\%$）。

**2. 排队论 Little's Law 视角（$L = \lambda \cdot W$）**：
在稳态流水线系统中，**Little's Law** 表明：系统内平均在途请求数（并发度）等于稳态吞吐率 $\lambda$ 与单次请求驻留延迟 $W$ 的乘积：

$$\text{Concurrency} = \text{Throughput} \times \text{Latency}$$

将 Little's Law 同时应用于**线程调度域**与**内存子系统域**：
- **线程并发度（隐藏访存停顿）**：核心每经过 $T_{\text{compute}}$ 周期就会消耗完一个线程的计算段并产生 1 次新的访存请求，因此稳态请求发射速率为 $\lambda = \frac{1}{T_{\text{compute}}}$（次访存/周期）。每次访存请求在内存子系统中驻留的时间为 $L_{\text{mem}}$（周期）。根据 Little's Law，任意时刻必须处于“在途等待访存”状态的线程数至少为：
  $$N_{\text{in-flight}} = \lambda \cdot L_{\text{mem}} = \frac{L_{\text{mem}}}{T_{\text{compute}}}$$
  再叠加当前正在 ALU 上执行的那 1 个活跃线程，即与上面的精确周期公式 $N_{\text{total}} = 1 + \frac{L_{\text{mem}}}{T_{\text{compute}}}$ 严丝合缝！当 $L_{\text{mem}} \gg T_{\text{compute}}$（如 GPU 面对 300 周期 DRAM 延迟）时，工程上常直接写为：
  $$N_{\text{threads}} \ge \frac{L_{\text{mem}}}{T_{\text{compute}}}$$
- **内存带宽打满所需的在途字节数（Bandwidth-Delay Product）**：要打满内存带宽 $\text{BW}$，芯片上同时处于未完成（in-flight）状态的访存字节总数必须满足：
  $$\text{Bytes}_{\text{in-flight}} = \text{BW} \times L_{\text{mem}}$$
  - **Intel Kaby Lake CPU**（$\text{BW} = 38\text{ GB/s}$，$L_{\text{mem}} \approx 248\text{ cycles} / 4\text{ GHz} = 62\text{ ns}$）：只需 $38 \times 62 \approx \mathbf{2.36\text{ KB}}$ 在途数据（约 37 条 64B 缓存行），靠单核乱序执行（MLP）与硬件预取即可基本饱和。
  - **NVIDIA V100 GPU**（$\text{BW} = 900\text{ GB/s}$，$L_{\text{mem}} \approx 300\text{ ns}$）：需要高达 $900 \times 300 = \mathbf{270\text{ KB}}$ 在途数据！这正是 V100 必须在 80 个 SM 上并发维护 $80 \times 64\text{ warps} \times 32\text{ lanes} = \mathbf{163,840}$ 个逻辑线程上下文的根本物理原因！

### 4.2 多核 / SIMD / IMT / SMT 逐周期执行时序图

下面的 ASCII 硬件流水线时序图对比了相同计算模式（每线程 3 周期算术 `C` + 6 周期访存停顿 `.`；或标量 `S` + 向量 `V` 异构双发射）在不同微架构上的逐周期调度行为：

```text
Cycle:  01  02  03  04  05  06  07  08  09  10  11  12  13  14  15
--------------------------------------------------------------------
[1] 单核单线程标量 (1 Core, 1 Thread, 1 ALU) -> 利用率 3/9 = 33%
ALU0 :  T0  T0  T0   .   .   .   .   .   .  T0  T0  T0   .   .   .
       |<--计算-->|<-------访存停顿------->|

[2] 交错多线程 IMT (1 Core, 3 Threads, 1 ALU) -> 利用率 9/9 = 100%
ALU0 :  T0  T0  T0  T1  T1  T1  T2  T2  T2  T0  T0  T0  T1  T1  T1
       (T0停顿期间 T1/T2 完美接力；每周期仅从 1 个线程发射)

[3] 异构超标量 + 同时多线程 SMT (Slide 104: 4 Threads, 1 Scalar + 1 Vec8)
Scalar: T0s T1s T3s T0s T2s T1s T3s T0s T2s T1s T3s T2s T0s T1s T3s
Vec8  : T0v T0v T0v T2v T2v T2v T1v T1v T1v T3v T3v T3v T0v T0v T0v
       ^同一周期内可同时发射来自【不同线程】的标量指令(T3s)与向量指令(T0v)！
```

![Slide 104：4 硬件线程异构 2 路超标量核心示意图。左侧展示 4 条独立指令流，橙色箭头标示该时钟周期内硬件同时从指令流 0 发射 vector_mul 到 8 宽向量 ALU、并从指令流 3 发射 mul 到标量 ALU，融合了时间交错与同时多线程（SMT）](/assets/images/multicore1_s104.png)

### 4.3 寄存器文件容量与占用率（Occupancy）的硬约束

硬件多线程并非线程越多越好（Slides 75–77）。片上寄存器文件（Register File, RF）是一块固定面积的高速 SRAM：

```text
总片上上下文存储（例如 NVIDIA V100 单 SM = 256 KB = 65,536 个 32-bit 寄存器）
==========================================================================
方案 A：16 个轻量上下文（每线程少量寄存器）-> 强延迟隐藏，但复杂核容易寄存器溢出(Spill)
[ C0 ][ C1 ][ C2 ][ C3 ][ C4 ][ C5 ][ C6 ][ C7 ][ C8 ]...[ C15 ]

方案 B：4 个大上下文（每线程大量寄存器）-> 容忍大工作集/零溢出，但停顿隐藏能力骤降
[      Context 0      ][      Context 1      ][   Context 2   ][   Context 3   ]
==========================================================================
```

在 NVIDIA V100 单个 SM 上，共有 **65,536 个 32-bit 寄存器**（4 个子核 × 64 KB），最多容纳 **64 个 Warp（2048 个线程）**：
- 若要跑满全部 64 个 Warp（$100\%$ 占用率），每个线程平均最多只能使用：
  $$\frac{65,536\text{ regs}}{2048\text{ threads}} = \mathbf{32\text{ 个 32-bit 寄存器/线程}}$$
- 如果你的 CUDA Kernel 局部变量过多，编译器给每个线程分配了 **64 个寄存器**，则单 SM 最多只能同时驻留 $\lfloor 65536 / (64 \times 32) \rfloor = \mathbf{32\text{ 个 Warp}}$（占用率直接腰斩至 $50\%$），可能跌破 Little's Law 所需的延迟隐藏下限！

---

## 五、内存带宽墙与算术强度前瞻（CPU vs GPU）

除了访存延迟，另一道更冷酷的物理限制是**片外主存带宽墙（Memory Bandwidth Wall）**。讲义 Slide 60、61、63、93 已经埋下了贯穿全课的伏笔（我们将在 Lecture 05–09 正式引入 Roofline 模型）：

| 处理器 | 峰值 FP32 算力 | 片外内存带宽 | **算术强度平衡点（Ridge Point）** |
| :--- | :---: | :---: | :---: |
| **Intel i7-7700K（4 核 AVX2）** | ~400 GFLOP/s | ~38 GB/s（DDR4） | $\frac{400}{38} \approx \mathbf{10.5\text{ FLOP / Byte}}$ |
| **NVIDIA V100（80 SM）** | ~16,000 GFLOP/s | 900 GB/s（HBM2） | $\frac{16000}{900} \approx \mathbf{17.8\text{ FLOP / Byte}}$ |

<div class="callout" markdown="1">
**工程师速查判据：算术强度（Arithmetic Intensity）决定你的程序是否撞墙**

在 `sinx` 程序中，每个元素读入 1 个 `float`（4 B）、写出 1 个 `float`（4 B），总共仅需 8 B 主存流量，却执行 $O(\text{terms})$ 次浮点运算（若 `terms=10`，约 60+ FLOP，算术强度 $> 7.5\text{ FLOP/B}$），偏向计算密集；而简单的向量加法 `z[i] = x[i] + y[i]` 每执行 1 次 FLOP 就需要 12 B 访存流量（算术强度仅 $0.083\text{ FLOP/B}$），即使给它 100 万个线程隐藏延迟，也会在启动瞬间死死撞在 **38 GB/s 或 900 GB/s 带宽天花板**上，ALU 利用率不足 $1\%$！
</div>

---

## 六、深度推导与自测思考题

{% details 思考题 1：SIMD 分支发散精确计算与“单 if 最坏情况”构造（Slide 53–54 深化） %}
**题目**：
1. 考虑一台 **16 宽 AVX-512** 处理器执行一段 `forall` 循环。循环体内首先执行 4 条无条件浮点指令，接着进入一个 `if / else` 分支（`if` 块 10 条指令，`else` 块 6 条指令），最后执行 2 条无条件指令。若某次 16 元素向量执行中，有 3 个元素走 `if` 块、13 个元素走 `else` 块，忽略指令延迟差异（假设每条指令吞吐为 1 周期），求**整个循环体**的 SIMD ALU 平均利用率，以及相比理想无分支相干执行的性能减速比。
2. 回答 Slide 54 的思考题：仅用一条不带 `else` 的 `if` 语句，如何构造出在 8 宽 SIMD 上利用率逼近 $1/8$ 的代码？如果 8 个元素**全部**为 `False`，硬件会产生发散开销吗？

**完整推导与解答**：
1. **逐段核算有效 ALU-周期与总 ALU-周期**：
   - 入口无条件段（4 周期）：全部 16 路有效 $\implies 16 \times 4 = 64$ 有效工作，总槽位 $16 \times 4 = 64$。
   - `if` 分支段（10 周期）：仅 3 路有效 $\implies 3 \times 10 = 30$ 有效工作，总槽位 $16 \times 10 = 160$。
   - `else` 分支段（6 周期）：仅 13 路有效 $\implies 13 \times 6 = 78$ 有效工作，总槽位 $16 \times 6 = 96$。
   - 出口无条件段（2 周期）：全部 16 路有效 $\implies 16 \times 2 = 32$ 有效工作，总槽位 $16 \times 2 = 32$。
   - 汇总总周期数：$T_{\text{actual}} = 4 + 10 + 6 + 2 = 22$ 周期；总 ALU 槽位：$16 \times 22 = 352$；总有效 ALU-周期：$64 + 30 + 78 + 32 = 204$。
   - **整体 SIMD 利用率**：
     $$U_{\text{total}} = \frac{204}{352} = \frac{51}{88} \approx \mathbf{57.95\%}$$
   - **等效理想无发散耗时**：完成同等有效指令量（204 次标量操作）在满载 16 宽 SIMD 上仅需 $204 / 16 = 12.75$ 周期，因此分支发散带来了 $22 / 12.75 \approx \mathbf{1.73\times}$ 的执行时间膨胀。
2. **单 `if` 最坏构造与全 `False` 跳过优化**：
   - 构造方式：让 8 个连续元素中**恰好 1 个**满足 `if (i % 8 == 0)`，且 `if` 体内包含极重计算（如 $K = 1000$ 次泰勒迭代），而分支外几乎无代码。此时有效工作为 $1 \times K$，消耗槽位为 $8 \times K$，利用率严格等于 $1/8 = 12.5\%$。
   - **全 `False` 情形**：现代显式 SIMD 编译器（生成 `ptest` + 条件跳转）和隐式 SIMD GPU 硬件（Warp 掩码全 0 检测）都能在检测到**所有通道掩码全为 0** 时**直接跳过整个 `if` 块**！因此，只要同一向量/Warp 内的元素**保持相干**（全 `True` 或全 `False`），就不会发生发散开销——这正是后续优化中通过“数据重排/按分支聚类（Stream Compaction）”提升 SIMD 效率的底层原理。
{% enddetails %}

{% details 思考题 2：硬件多线程 Little's Law 与寄存器容量受限下的真实利用率 %}
**题目**：
某简化单核多线程处理器支持**交错多线程（IMT）**，核心拥有 1 个 8 宽 SIMD 向量 ALU（每周期执行 1 条 8 宽向量指令）以及固定容量为 **24 KB** 的向量寄存器文件（每个 8 宽 `float` 向量寄存器占 $8 \times 4 = 32\text{ B}$）。
现运行一个向量化内核，每个硬件线程循环执行 **5 条向量算术指令**，随后发起 1 次 **45 周期延迟**的向量访存加载：
1. 若不考虑寄存器容量限制，使向量 ALU 达到 $100\%$ 利用率最少需要多少个硬件线程？
2. 若编译器为每个硬件线程分配了 **128 个**向量寄存器（用于存放中间累加器与系数），该核心物理上最多能同时驻留多少个硬件线程？此时实际 ALU 利用率是多少？
3. 程序员将算法重构（例如通过循环分块或重计算减少活跃变量），使每线程寄存器需求降至 **64 个**，但每轮算术指令保持 5 条不变。重构后核心利用率提升至多少？

**完整推导与解答**：
1. **无容量限制时的最小线程数（Little's Law）**：
   已知 $T_{\text{compute}} = 5$ cycles，$L_{\text{mem}} = 45$ cycles。
   $$N_{\text{ideal}} = 1 + \frac{L_{\text{mem}}}{T_{\text{compute}}} = 1 + \frac{45}{5} = \mathbf{10\text{ 个硬件线程}}$$
   （其中 1 个线程正在 ALU 上运行，其余 9 个线程处于在途访存停顿状态，完美填满 $9 \times 5 = 45$ 周期的访存空档。）
2. **128 寄存器/线程时的物理驻留上限与利用率**：
   - 每个线程占用寄存器空间：$128 \times 32\text{ B} = 4096\text{ B} = 4\text{ KB}$。
   - 24 KB 寄存器文件最多容纳硬件线程数：
     $$N_{\text{max,1}} = \left\lfloor \frac{24\text{ KB}}{4\text{ KB}} \right\rfloor = \mathbf{6\text{ 个硬件线程}}$$
   - 由于 $6 < 10$，核心无法完全隐藏 45 周期停顿。每个周期循环 $T_{\text{cycle}} = 5 + 45 = 50$ cycles 中，仅执行 $6 \times 5 = 30$ 周期有效算术指令，剩余 20 周期全部停顿：
     $$U_1 = \frac{6 \times 5}{5 + 45} = \frac{30}{50} = \mathbf{60\%}$$
3. **降至 64 寄存器/线程后的利用率跃升**：
   - 每线程仅占 $64 \times 32\text{ B} = 2\text{ KB}$，物理可驻留硬件线程数翻倍至：
     $$N_{\text{max,2}} = \left\lfloor \frac{24\text{ KB}}{2\text{ KB}} \right\rfloor = \mathbf{12\text{ 个硬件线程}}$$
   - 因为 $12 \ge N_{\text{ideal}} = 10$，硬件调度器随时都能找到就绪线程，实际 ALU 利用率跃升至 **$100\%$**（性能直接提升 $100\% / 60\% = 1.67\times$）！这解释了在 GPU/CUDA 优化中，适当降低每线程寄存器压力（如 `--maxrregcount`）为何能显著提升实际吞吐。
{% enddetails %}

{% details 思考题 3：全芯片并发度核算、OS 调度映射与带宽墙诊断（Slide 89 / 93 / 108 综合） %}
**题目**：
某双核处理器配置如 Slide 108 所示：共 **2 个物理核心**，每核支持 **2 个硬件线程上下文**（共 4 个逻辑核），每核为异构 2 路超标量（1 个标量 ALU + 1 个 8 宽 FP32 SIMD ALU），主频 3.0 GHz，系统片外 DDR4 内存带宽为 **30 GB/s**。
1. 该芯片的理论峰值单精度向量算力（仅算 8 宽 SIMD，假设每周期 1 次普通 ADD/MUL 而非 FMA）是多少 GFLOP/s？若要同时填满所有核心的 SIMD 通道与硬件线程上下文，应用至少应暴露多少份独立数据项？
2. 若你的程序仅启动 2 个纯向量计算密集型线程，分析操作系统将其调度在“同核 2 个上下文”与“跨 2 核各 1 个上下文”两种策略下的性能差异。
3. 若程序执行的是向量缩放 `y[i] = a * x[i]`（每元素 1 次浮点乘，读 4 B 写 4 B 共 8 B 主存流量，数组远大于 L3 缓存），在满载 4 个线程且完美 SIMD 向量化之后，实际能达到的最高浮点吞吐量是多少 GFLOP/s？它受限于算力还是带宽？

**完整推导与解答**：
1. **峰值算力与最小并发数据项**：
   - 理论单精度向量峰值：
     $$2\text{ cores} \times 8\text{ lanes/core} \times 1\text{ FLOP/cycle} \times 3.0\text{ GHz} = \mathbf{48\text{ GFLOP/s}}$$
   - 填满全部核心、上下文与 SIMD 通道所需独立数据项：
     $$2\text{ cores} \times 2\text{ HW threads/core} \times 8\text{ SIMD lanes} = \mathbf{32\text{ 份独立数据项}}$$
2. **OS 线程放置策略对比**：
   - **错误放置（同核 2 上下文）**：两个线程被迫争抢同一个核心内**唯一**的 1 个 8 宽 SIMD ALU 与同一套 L1/L2 缓存；由于计算密集很少停顿，第 2 个硬件上下文几乎无法带来额外向量吞吐，另一个物理核心完全闲置，实得算力上限仅为 $24\text{ GFLOP/s}$（浪费 $50\%$ 芯片）。
   - **正确放置（跨 2 核各 1 上下文）**：每个线程独占 1 个物理核心的 8 宽 SIMD ALU 与私有缓存，总算力立即翻倍至 $48\text{ GFLOP/s}$。
3. **内存带宽墙诊断**：
   - 计算 `y[i] = a * x[i]` 的算术强度（Arithmetic Intensity）：每处理 1 个 `float`，执行 $1\text{ FLOP}$，需读写主存 $4 + 4 = 8\text{ Bytes}$（若考虑写分配 cache write-allocate 机制，写 `y[i]` 还会先读入缓存行导致 12 B 流量；按理想流式写入/non-temporal store 算为 8 B）：
     $$\text{AI} = \frac{1\text{ FLOP}}{8\text{ B}} = 0.125\text{ FLOP/B}$$
   - 受限于 30 GB/s 内存带宽，最高可持续浮点吞吐为：
     $$\text{Perf}_{\max} = \text{BW} \times \text{AI} = 30\text{ GB/s} \times 0.125\text{ FLOP/B} = \mathbf{3.75\text{ GFLOP/s}}$$
   - 对比 48 GFLOP/s 的硬件算力峰值，该内核**严格受限于内存带宽墙（Memory-Bandwidth Bound）**，ALU 实际利用率上限不到 $3.75 / 48 \approx \mathbf{7.8\%}$（若计入写分配 12 B 则更低至 $2.5\text{ GFLOP/s}$）。此时继续加线程、换更宽 SIMD 均无法提速，唯有通过算子融合（Kernel Fusion）提高算术强度才能突破瓶颈。
{% enddetails %}
