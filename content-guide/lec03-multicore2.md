本讲在 Stanford CS149 的全栈知识体系中承担承上启下的枢纽角色：前半讲为 [Lecture 02](../lec02-multicore1/) 的多核、SIMD 与硬件多线程微架构做定量收口，从**吞吐与延迟的正交性**以及**稳态访存带宽墙**出发，解释为何即便延迟被彻底隐藏，现代 GPU 在逐元素算子上仍可能仅有不到 $1\%$ 的算力利用率；后半讲正式开启并行软件工程主线，确立“**抽象语义与底层调度实现分离**”的第一性原理，并借助 **ISPC**（Intel SPMD Program Compiler）完整剖析编译器如何将高层数据并行代码静态降级为单核 AVX2 掩码向量指令，再与多核 `task` 正交组合以榨干现代处理器。

---

## 一、核心脉络与直觉建立：从稳态带宽墙到抽象-实现分离

### 1.1 第一性原理：吞吐与延迟正交、木桶管道与稳态内存墙

开篇先看一个极具冲击力的思想实验（Slides 3–4）：对长度达数百万的浮点数组执行最朴素的逐元素乘法 `C[i] = A[i] * B[i]`。每次计算完全独立、无分支发散、无同步锁——直觉上它似乎是吞吐型并行处理器的“梦中情题”。然而将它放到配备 **80 个 SM、5,120 个 FP32 ALU**、高达 **900 GB/s HBM2 显存带宽**（4096-bit 位宽）的 NVIDIA V100 GPU 上运行时，算术单元的实际利用率却不足 **$1\%$**。

根源在于混淆了计算机体系结构中最基本的两个正交维度：**延迟**（Latency, $L$，单个事务从发起至完成的端到端耗时）与**吞吐量 / 带宽**（Throughput / Bandwidth, $B$，单位时间内完成的事务总数）。二者通过排队论中的 **Little 定律**与系统内的并发在途事务数 $C_{\text{in-flight}}$ 严格耦合：

$$
C_{\text{in-flight}} = B \times L
$$

讲义用三个层层递进的物理类比（Slides 8–16）把这一关系钉死：

1. **旧金山至斯坦福高速公路模型**（距离 $50\text{ km}$，车速 $100\text{ km/h}$，单车延迟 $L = 0.5\text{ h}$）：
   - 若整条车道同一时刻只允许 1 辆车行驶（无流水线），吞吐量仅为 $2\text{ cars/h}$。
   - **提速降延迟**（车速翻倍至 $200\text{ km/h}$）：吞吐升至 $4\text{ cars/h}$，对应硬件提升主频，但迅速撞上功耗墙。
   - **拓宽并行车道**（扩建 4 条车道，每道仍 1 车）：吞吐升至 $8\text{ cars/h}$，对应复制多核或加宽内存总线。
   - **深度流水线化**（保持 $100\text{ km/h}$ 与 $0.5\text{ h}$ 单车延迟不变，令车距缩小至 $1\text{ km}$，单车道在途车辆升至 50 辆）：单车道吞吐暴涨至 **$100\text{ cars/h}$**；叠加 4 车道并行后达到 **$400\text{ cars/h}$**！

![Slide 10：高速公路流水线化与多车道并联示意图。单车端到端延迟固定为 0.5 小时，在单车道内以 1 km 间距维持 50 辆在途并发可将吞吐推高至 100 辆/小时，叠加 4 条并行车道后进一步达到 400 辆/小时](/assets/images/multicore2_s10.png)

2. **洗衣服流水线与串联水管瓶颈**（Slides 13–16）：
   - 洗（45 min）→ 烘（60 min）→ 叠（15 min）单筒总延迟为 2 小时；通过时间重叠流水线化，仅用 1 套设备即可将稳态吞吐翻倍至 $1\text{ load/h}$，但上限被最慢环节（60 min 烘干机）锁死。
   - 若将最大流量 $100\text{ L/s}$ 与 $50\text{ L/s}$ 的两根水管首尾串联，整个系统的最大稳态流量只能是 $\min(100, 50) = 50\text{ L/s}$——**处理器 ALU 算力管与内存带宽管串联时，整体速率同样由更细的那根管子决定**。

<div class="intuition-box" markdown="1">
<div class="box-label">微架构关键纠偏 · 每周期 1 条指令是指吞吐，而非延迟（Slide 25）</div>

初学者常困惑：“浮点乘法逻辑这么复杂，CPU 核心怎么可能 1 个时钟周期就做完？”答案在于**指令流水线**（Instruction Pipeline）：以经典 4 级流水线 `IF`（取指）→ `D`（译码与读寄存器）→ `EX`（执行）→ `WB`（写回）为例，单条指令的端到端**延迟**为 4 周期（现代超标量 CPU 甚至深达 ~20 级），但只要流水线被无数据冲突的指令填满，每个周期都有 1 条指令走出 `WB` 级，因此稳态**指令吞吐量**达到 1 指令/周期。同理，内存系统单次访问延迟高达数百周期，但凭借高并发在途事务流水线，稳态带宽仍可达到数十至上千 GB/s。

</div>

### 1.2 核心范式跃迁：抽象（语义）与实现（调度）严格分离

明确了硬件算力与带宽约束之后，本讲下半场（Slides 26–56）转向并行软件设计的第一性原理：**严格区分编程模型的抽象语义与它在目标硬件上的具体调度实现**。

- **抽象与语义**（Abstraction / Semantics）：给定一段源程序及语言原语的语义定义，程序**在数学上应当计算出什么结果**？
- **实现与调度**（Implementation / Scheduling）：编译器与运行时**如何在物理并行机器上算出这个结果**——哪些运算按何种时序执行？分别映射到哪个物理核、哪条硬件线程、或是哪一条 SIMD 向量通道？

CS149 课程强调的核心工程能力，是在看到一段高层并行代码时，能够在脑中精准追踪**硬件每一级在每个时钟周期实际干了什么**。下面这张全讲知识图谱将硬件微架构、编译调度边界与三大并行编程抽象贯通在同一坐标系中：

```text
+========================================================================================+
|                           高层并行编程抽象层（Semantics / 表达意图）                      |
|   [共享地址空间: Pthreads/OpenMP]   [消息传递: MPI]   [数据并行/SPMD: ISPC, CUDA, NumPy]   |
+===========================================+============================================+
                                            |
        ======================  抽象与实现分离边界（Compiler / Runtime）  ==================
           • ISPC 编译器: 将 SPMD gang 静态降级为 AVX2/NEON 向量指令 + 掩码控制流
           • 任务运行时: 将 ISPC task 异步调度到 OS 线程池并分配至多个物理 CPU 核
                                            |
                                            v
+-------------------------------------------+--------------------------------------------+
|                    底层吞吐型并行硬件层（Implementation / 物理执行）                      |
|  多核并行 (Core 0..C-1)  ×  核内宽向量 SIMD (Lane 0..W-1)  ×  硬件多线程延迟隐藏 (HMT)    |
|  ----------------------- 串联物理约束：片外主存/HBM 带宽墙 -----------------------         |
|  稳态性能 = min(峰值算力, 算术强度 × 内存带宽)   |   缓存行粒度 = 64 B (16 × FP32)         |
+----------------------------------------------------------------------------------------+
```

先将 CS149 涉及的三大经典并行编程抽象放在统一工程标尺下对照：

| 对比维度 | 共享地址空间（Shared Address Space） | 消息传递（Message Passing） | 数据并行（Data Parallel / SPMD） |
| :--- | :--- | :--- | :--- |
| **核心语义抽象** | 多线程共享单一全局内存空间，通过读写共享变量通信 | 多个隔离地址空间进程，仅通过显式 `send` / `recv` 交换数据 | 对数据集合的各元素执行同一程序体，局部状态按实例私有 |
| **同步机制** | 显式锁（Mutex）、原子指令（CAS）、条件变量、屏障 | 阻塞点对点通信隐含同步，或集合通信栅栏（`AllReduce`） | 隐式结构化同步（`foreach` 结束、Gang 返回、跨通道规约） |
| **主要工程痛点** | 数据竞争、死锁、缓存行伪共享（False Sharing）、内存序 | 显式切分与通信编排繁琐，跨节点序列化与网络开销 | 分支发散（Divergence）、非连续访存退化为 Gather/Scatter |
| **典型硬件映射** | 共享内存多核 CPU（SMP + 缓存一致性） | 分布式多节点集群（RDMA / Ethernet） | CPU 宽向量 SIMD（AVX2/NEON）、GPU Warp（SIMT） |
| **代表语言与框架** | Pthreads、C++ `std::thread`、OpenMP | MPI、NCCL | **ISPC**、CUDA、NumPy、PyTorch、Halide |

---

## 二、关键机制、数学推导与代码剖析

### 2.1 稳态访存带宽受限的逐周期推导与核心利用率公式（Slides 17–20）

回到 Lecture 02 留下的关键问题：既然硬件多线程可以隐藏访存延迟，为什么处理器核心依然会频繁停顿（Stall）？观察 Slide 17 的经典多线程核心模型——每个硬件线程循环执行以下三条存在真数据依赖（RAW）的指令：

```text
1. X = load 64 bytes    // 从主存加载 1 条 64 B 缓存行
2. Y = add x + x        // 依赖 X
3. Z = add x + y        // 依赖 X 与 Y
```

![Slide 17：多线程处理器核的微架构配置图。核内配置独立的 ALU/EXEC（每周期 1 次标量算术）与 LD/ST 发射通道，主存总线稳态提供 8 B/cycle，核内多套硬件上下文用于隐藏访存延迟](/assets/images/multicore2_s17.png)

设定精确的硬件规格参数：
- 标量算术吞吐率：$T_{\text{math}} = 1\text{ op/cycle}$，且 `LD/ST` 单元可与 `ALU` 同周期双发射；
- 主存数据总线稳态带宽：$B_{\text{mem}} = 8\text{ B/cycle}$，因此传输 1 次 64 B 数据块需占用总线 $t_{\text{xfer}} = \frac{64\text{ B}}{8\text{ B/cycle}} = 8\text{ cycles}$；
- 核内具备足够多的硬件线程上下文与在途访存槽位（Slide 18 示例中最大在途请求数为 3），足以完全隐藏访存命令发往主存的端到端延迟。

追踪系统进入稳态后的逐周期流水线：内存数据总线每一拍都在以 8 B/cycle 满负荷交付数据，每 8 个时钟周期恰好凑齐 1 份 64 B 数据块交给某个就绪线程；该线程仅需 2 个周期即可打完两条 `add`，随后 ALU 被迫空等 6 个周期，直到下一份 64 B 数据传输完毕：

```text
Cycle:      t   t+1  t+2  t+3  t+4  t+5  t+6  t+7 | t+8  t+9  t+10 t+11 t+12 t+13 t+14 t+15
           +--------------------------------------+----------------------------------------+
Mem Bus:   |[====== 64B Transfer (Thread k) =====]|[===== 64B Transfer (Thread k+1) ======]| -> 100% 饱和
           +--------------------------------------+----------------------------------------+
LD/ST Unit: [LD k+2]  .    .    .    .    .    .  | [LD k+3]   .    .    .    .    .    .  | -> 随时可发射
           +--------------------------------------+----------------------------------------+
ALU / EXEC: [ADD] [ADD] [STALL...................] | [ADD] [ADD] [STALL...................] | -> 仅 2/8 = 25%
           +--------------------------------------+----------------------------------------+
            \__ Thread k-1 __/ \___ 空转 6 周期 ___/ \__ Thread k __/  \___ 空转 6 周期 ___/
```

<div class="formula-card" markdown="1">
<div class="box-label">核心定理 · 稳态带宽受限下的 ALU 利用率上限（Slide 20）</div>

设每次循环执行 $N_{\text{math}}$ 次数学运算、需从主存搬运 $V_{\text{bytes}}$ 字节数据，核心算力吞吐为 $T_{\text{math}}$，主存带宽为 $B_{\text{mem}}$。在足够多线程饱和总线的稳态下，核心 ALU 的最大可达利用率为：

$$
U_{\text{ALU}} = \min\!\left(1,\;\; \frac{N_{\text{math}} / T_{\text{math}}}{V_{\text{bytes}} / B_{\text{mem}}}\right) = \min\!\left(1,\;\; \frac{N_{\text{math}} / V_{\text{bytes}}}{T_{\text{math}} / B_{\text{mem}}}\right)
$$

代入 Slide 17 参数即得：

$$
U_{\text{ALU}} = \min\!\left(1,\;\; \frac{2 / 1}{64 / 8}\right) = \frac{2}{8} = \mathbf{25\%}
$$

**核心推论**：一旦在途并发足以让主存数据总线达到 $100\%$ 饱和，**稳态下的核心欠利用仅取决于计算吞吐与内存带宽之比，与内存物理延迟 $L_{\text{mem}}$ 以及最大在途请求数彻底无关**。此时即使把 DRAM 延迟砍半、或把硬件线程数翻倍，ALU 利用率依然被死死焊在 $25\%$！

</div>

### 2.2 算术强度与机器平衡比：V100 vs. Xeon E5v4 定量核算（Slides 21–24）

上述公式右端的分子与分母正是贯通整个并行计算（及后续 [Lecture 06 局部性](../lec06-perfopt2/)、[Lecture 09 大模型 Roofline](../lec09-dnninference/)）的两大核心无量纲指标：

- **程序算术强度**（Arithmetic Intensity, $\text{AI}$）：每搬运 1 字节片外主存数据所执行的浮点运算次数（单位：$\text{FLOP/Byte}$）；
- **机器平衡比**（Machine Balance / Ridge Point, $I_{\text{ridge}}$）：处理器峰值算力与主存峰值带宽之比（单位：$\text{FLOP/Byte}$）。

回看开篇思想实验 `C[i] = A[i] * B[i]`（32-bit `float` 占 4 字节）：每次乘法需从主存读取 `A[i]`（4 B）和 `B[i]`（4 B），再将结果写回 `C[i]`（4 B），共搬运 12 字节数据仅换来 1 次浮点乘：

$$
\text{AI}_{\text{vecmul}} = \frac{1\text{ FLOP}}{12\text{ Bytes}} \approx 0.0833\text{ FLOP/B}
$$

将它分别代入讲义 Slide 22 的两台真实机器——**NVIDIA V100 GPU** 与 **8 核 Intel Xeon E5v4 CPU**：

| 量化指标 | NVIDIA V100（80 SM × 64 ALU @ 1.6 GHz） | Intel Xeon E5v4（8 核 × 8-wide AVX2 @ 3.2 GHz） |
| :--- | :---: | :---: |
| **FP32 峰值乘法吞吐** | $5120 \times 1.6\text{ GHz} = \mathbf{8.192\text{ TFLOP/s}}$ | $8 \times 8 \times 3.2\text{ GHz} = \mathbf{204.8\text{ GFLOP/s}}$ |
| **片外主存峰值带宽** | $\mathbf{900\text{ GB/s}}$（HBM2，4096-bit） | $\mathbf{76\text{ GB/s}}$（DDR4） |
| **机器平衡比 $I_{\text{ridge}}$** | $9.10\text{ FLOP/Byte}$ | $2.69\text{ FLOP/Byte}$ |
| **喂饱全部 ALU 所需带宽** | $8.192\text{ T} \times 12\text{ B} \approx \mathbf{98.3\text{ TB/s}}$ | $204.8\text{ G} \times 12\text{ B} \approx \mathbf{2.46\text{ TB/s}}$ |
| **`vecmul` 可达实际吞吐** | $900 / 12 = \mathbf{75.0\text{ GFLOP/s}}$ | $76 / 12 = \mathbf{6.33\text{ GFLOP/s}}$ |
| **硬件计算单元利用率** | $\mathbf{0.92\%}$（不足 $1\%$） | $\mathbf{3.09\%}$（约 $3\%$） |

> **为什么效率不到 $1\%$ 的 GPU 依然比 CPU 快近 12 倍？** 因为两者都在同一道“内存带宽墙”上撞墙——端到端速度比完全等于显存带宽与主存带宽之比（$900\text{ GB/s} \div 76\text{ GB/s} \approx 11.8\times$）。现代计算中，**带宽才是第一稀缺资源，算术运算近乎“免费”**（Slide 24）。

由此直接导出高性能并行软件优化的三条铁律：
1. **算子融合**（Kernel Fusion）：把多个逐元素操作拼合进同一个循环/核函数的寄存器中完成，消除中间数组落盘 DRAM 再重读的字节开销；
2. **片上复用与线程协作**（Temporal Locality & Inter-thread Sharing）：利用 Cache Blocking 或 GPU Shared Memory，让加载到片上的每个字节参与数十次乃至数百次运算；
3. **以算代存**（Recomputation / Rematerialization）：当中间结果计算代价低而访存代价高时，宁可在 ALU 中重算一遍，也不要写回主存再读取。

---

### 2.3 ISPC（SPMD-on-SIMD）执行模型与 `uniform`/`varying` 编译降级（Slides 28–36, 46–49）

在软件层面，如何既避免手写冗长脆弱的 AVX2 Intrinsics（见 [Lecture 02](../lec02-multicore1/)），又能把单核 8 宽 / 16 宽 SIMD 算力吃满？**ISPC**（Intel SPMD Program Compiler，详见 Matt Pharr 经典长文 *The Story of ISPC*）给出了教科书级的“抽象与实现分离”范本：

- **面向程序员的抽象（SPMD）**：当 C++ 主程序调用一个 `export` 修饰的 ISPC 函数时，语义上会瞬间派生出一个由 `programCount` 个逻辑**程序实例**（Program Instances）组成的 **Gang**。所有实例并发执行同一份函数体，各自持有私有局部变量与唯一编号 `programIndex`（$0 \dots \text{programCount}-1$）；当函数返回 C++ 时，隐式保证全部实例已执行完毕（Fork-Join 屏障语义）。
- **面向硬件的编译实现（SIMD）**：底层**根本没有创建任何操作系统线程**！ISPC 编译器（基于 LLVM）将整个 Gang 静态编译为运行在**单个 CPU 核心单条线程**内的硬件 SIMD 向量指令（如 x86 AVX2 `ymm` 或 ARM NEON），生成标准目标文件 `.o` 与 C/C++ 头文件 `_ispc.h`，像普通 C 函数一样链接调用。

![Slide 36：ISPC 抽象与实现边界示意图。C++ 调用 ispc_sinx() 在语义上派生 programCount 个并发 SPMD 实例（Gang），但在物理实现上由 ISPC 编译器编译为包含 SIMD 向量指令的标准 .o 目标代码，运行于单个 CPU 核心的单一线程内](/assets/images/multicore2_s36.png)

#### `uniform` 与 `varying`：类型系统如何决定汇编指令级性能

在 ISPC 中，所有局部变量与参数默认均为 **`varying`**（每个实例拥有独立副本，即长度等于 `programCount` 的向量）；唯有显式标注 **`uniform`** 的变量才在全 Gang 内共享单一标量值。虽然 Slide 34 强调“从纯语义角度看，`uniform` 只是一项优化而非正确性必需”，但在编译降级层面，它直接决定了寄存器分配与能否避免灾难性的 Gather/Scatter 指令：

| 编译降级维度 | `uniform` 类型（如 `uniform int i`、`uniform float* x`） | `varying` 类型（如 `int idx`、`float value`） |
| :--- | :--- | :--- |
| **硬件寄存器分配** | 标量通用寄存器（`rax`, `rdi`）或标量 `xmm` | 256-bit AVX2 向量寄存器（`ymm0`–`ymm15`，8 个 32-bit 通道） |
| **算术与分支控制** | 标量指令（`add`, `cmp`, `jle`），全 Gang 共享一次跳转 | 向量指令（`vaddps`, `vmulps`, `vdivps`），8 通道锁步推进 |
| **对内存访问指令的决定性影响** | 地址模式形如 `uniform_base + programIndex` 时，编译器静态证明 8 通道步长为 1 连续 $\to$ 发射单条 **`vmovups` / `vmovaps`** | 若指针或偏移为通用 `varying` 导致无法证明连续，被迫退化为昂贵的 **`vgatherdps`** 与标量化 8 路 Scatter 存储 |

#### 跨实例归约与编译期类型安全（Slides 46–48）

观察数组求和的三种写法，能瞬间检验是否真正理解了 `uniform` 与 `varying` 的类型边界：

```cpp
// [编译错误 1] sum 默认是 varying float（8 份副本），无法作为单一 uniform float 返回给 C++！
export uniform float sum_incorrect_1(uniform int N, uniform float* x) {
    float sum = 0.0f;
    foreach (i = 0 ... N) { sum += x[i]; }
    return sum; // Compile-time type error!
}

// [编译错误 2] sum 是全 Gang 共享的单一 uniform float，x[i] 是 8 个不同的 varying 值，语义冲突！
export uniform float sum_incorrect_2(uniform int N, uniform float* x) {
    uniform float sum = 0.0f;
    foreach (i = 0 ... N) { sum += x[i]; } // Compile-time type error!
    return sum;
}

// [正确生产级写法] 两阶段归约：循环内零通信局部累加 + 循环外单次水平规约
export uniform float sum_array(uniform int N, uniform float* x) {
    float partial = 0.0f;            // varying: 8 个通道各自在 ymm 寄存器槽内累加，全程零通信！
    foreach (i = 0 ... N) {
        partial += x[i];             // 仅 1 条 vmovups + 1 条 vaddps
    }
    return reduce_add(partial);      // 跨实例标准库原语，返回 uniform float
}
```

在底层 AVX2 代码生成中，`reduce_add(partial)` 甚至无需像 Slide 47 教学伪代码那样把 `ymm` 写回栈数组 `tmp[8]` 再串行循环相加，而是直接在寄存器内执行仅需 $\log_2 8 = 3$ 步的水平树形规约（约 6–8 个周期）：`vextractf128`（拆出高 128-bit）→ `vaddps`（8 路变 4 路）→ 两次 `vhaddps`（4 路变 2 路再变 1 路标量）。除 `reduce_add` 外，ISPC 标准库还提供 `reduce_min`、`broadcast(val, idx)`、`rotate(val, offset)` 与 `shift(val, offset)` 等跨实例寄存器级原语（Slide 48）。

#### `if (varying cond)` 如何降级为 AVX2 掩码向量指令

当条件分支依赖 `varying` 数据（如 Slide 44 的 `if (x[i] < 0)`）时，同一向量寄存器内的 8 条通道可能部分为真、部分为假。由于硬件 SIMD 单元只有唯一程序计数器，ISPC 编译器自动维护一条**执行掩码**（Execution Mask），将控制流转换为谓词化向量执行：

1. **条件求值与掩码更新**：发射 `vcmpps` 为满足条件的通道生成全 1 位 `0xFFFFFFFF`，与外层活跃掩码相与得到 `mask_then = mask_active & cond`；
2. **相干短路检查**（Coherent Branch Check）：通过 `vmovmskps` 提取 8 位掩码整数；若全为 0，直接标量跳转跳过整个 `then` 块；
3. **带掩码状态合并**：执行 `then` 块计算后，用 `vblendvps(val, val_then, mask_then)` 仅更新活跃通道寄存器（若含内存写操作则发射 `vmaskmovps` 防止非活跃通道误写内存）；
4. **翻转掩码执行 `else` 块并恢复**：计算 `mask_else = mask_active & (~cond)`，同理执行并合并，最后恢复外层 `mask_active`。

> **何时显式使用 `cif`（Coherent `if`）？** 当分支体很短（仅几条算术指令）时，插入 `vmovmskps` 与标量分支预测测试反而可能带来分支误预测惩罚，此时普通 `if` 直接无分支跑完两条路径再 `vblendvps` 更快；反之当分支体极长且相邻数据大概率走向一致（空间相干性高，如 Mandelbrot 图像渲染或光线追踪）时，使用 `cif` 显式指示编译器注入全 0 / 全 1 短路跳转，可跳过大量无效计算。

---

### 2.4 `foreach` 四种等价调度、数据竞争判定与抽象层级光谱（Slides 41–45, 52–55）

手写 `for (uniform int i = 0; i < N; i += programCount)` 不仅需要操心 `N % programCount != 0` 的尾部边界，还把**迭代空间定义**与**实例映射策略**硬编码耦合在了一起。ISPC 引入 **`foreach (i = 0 ... N)`** 提升抽象层级：程序员仅声明“这 $N$ 次迭代相互独立，需要由**整个 Gang 共同完成**”，将具体调度权交还给编译器。

![Slide 42：同一 foreach 抽象对应的四种语义等价调度实现。包括单实例串行（Impl 1）、交错映射（Impl 2）、分块映射（Impl 3）与原子自增动态调度（Impl 4）](/assets/images/multicore2_s42.png)

> **原版讲义细节勘误**：Slide 42 中 Implementation 1 与 4 的框图内误印了 `if (programCount == 0)`，正确代码应为 `if (programIndex == 0)`（表示仅由 0 号实例执行串行循环或初始化共享计数器 `nextIter = 0`）。

在真实工程中，$N$ 往往不是 SIMD 宽度 $W=8$ 的整数倍（例如 $N = 1005$）。ISPC 编译器会将 `foreach (i = 0 ... N)` 自动拆分为**零掩码满载主循环**与**防越界掩码尾循环**两段：

```cpp
// ISPC 源码：foreach (i = 0 ... N) { y[i] = x[i] * x[i]; }
// 编译器降级后的概念等价 AVX2 实现（W = 8）：
uniform int aligned_N = N & ~(8 - 1);          // 向下对齐至 8 的倍数，如 1005 -> 1000

// 1. 满载主循环：全 8 通道激活，零掩码指令开销
for (uniform int i = 0; i < aligned_N; i += 8) {
    __m256 vx = _mm256_loadu_ps(&x[i]);        // vmovups
    _mm256_storeu_ps(&y[i], _mm256_mul_ps(vx, vx));
}

// 2. 掩码尾循环：仅激活前 5 条通道（i = 1000..1004），后 3 通道被 vmaskmovps 硬件屏蔽，绝不越界 SegFault
if (aligned_N < N) {
    __m256i vidx  = _mm256_add_epi32(_mm256_set1_epi32(aligned_N),
                                     _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    __m256i vmask = _mm256_cmpgt_epi32(_mm256_set1_epi32(N), vidx); // [T,T,T,T,T,F,F,F]
    __m256 vx     = _mm256_maskload_ps(&x[aligned_N], vmask);       // vmaskmovps (只读有效元素)
    _mm256_maskstore_ps(&y[aligned_N], vmask, _mm256_mul_ps(vx, vx));
}
```

#### 用“四调度等价法则”秒判数据竞争：`absolute_repeat` vs. `shift_negative`（Slides 44–45）

判断一段 `foreach` 是否合法，只需问一个问题：**如果编译器任意选用 Slide 42 的四种调度策略（乃至完全逆序或随机动态领取）来执行它，最终内存输出是否恒定不变？**

- **合法示例 `absolute_repeat`（Slide 44）**：每次迭代 $i$ 只读写 `x[i]` 并写入 `y[2*i]` 与 `y[2*i+1]`。不同迭代 $i \ne j$ 的写入地址集合 $\{2i, 2i+1\} \cap \{2j, 2j+1\} = \varnothing$ 严格互斥，因此任何调度顺序都得到完全相同的确定性结果。
- **未定义行为 `shift_negative`（Slide 45）**：

```cpp
export void shift_negative(uniform int N, uniform float* x, uniform float* y) {
    foreach (i = 0 ... N) {
        if (i >= 1 && x[i] < 0)
            y[i - 1] = x[i];   // 若 x[i] < 0，迭代 i 会写入 y[i-1]
        else
            y[i] = x[i];       // 若 x[i-1] >= 0，迭代 i-1 也会写入同一个 y[i-1]！
    }
}
```

当 `x[i-1] >= 0` 且 `x[i] < 0` 时，迭代 `i-1` 与迭代 `i` 同时竞争写入同一个内存地址 `y[i-1]`！采用顺序调度时后执行的迭代 `i` 胜出，而采用动态或乱序调度时结果不确定——这就是典型的**写-写数据竞争**（Undefined Behavior）。

#### 从低层跨通道协作到高层集合映射的抽象光谱（Slides 52–55）

ISPC 之所以是一门**低层并行语言**，是因为它允许程序员直接访问 `programIndex` 与 `programCount`——这既可能写出依赖特定 SIMD 宽度或产生竞态的代码，也赋予了工程师手工构造极致跨通道算法的能力。例如 Slide 53 的 `vec8product` 利用 `shift(val1, offset)` 将 8 元素连乘从 $O(W)$ 步压缩至 $\log_2(8) = 3$ 步树形规约：

```text
初始加载:      L0      L1      L2      L3      L4      L5      L6      L7
val1 =        [a0]    [a1]    [a2]    [a3]    [a4]    [a5]    [a6]    [a7]

Step 1: val2 = shift(val1, 1);  if (programIndex % 2 == 0) val1 *= val2;
活跃通道:      ✓       ×       ✓       ×       ✓       ×       ✓       ×     (4/8 活跃)
val1 =       [a0·a1]  (a1)   [a2·a3]  (a3)   [a4·a5]  (a5)   [a6·a7]  (a7)

Step 2: val2 = shift(val1, 2);  if (programIndex % 4 == 0) val1 *= val2;
活跃通道:      ✓       ×       ×       ×       ✓       ×       ×       ×     (2/8 活跃)
val1 =      [a0..a3]  ...     ...     ...   [a4..a7]  ...     ...     ...

Step 3: val2 = shift(val1, 4);  if (programIndex % 8 == 0) *result = val1 * val2;
活跃通道:      ✓       ×       ×       ×       ×       ×       ×       ×     (1/8 活跃)
*result =  [a0·a1·a2·a3·a4·a5·a6·a7]   (仅 L0 写回最终标量乘积)
```

注意活跃通道数沿 $4 \to 2 \to 1$ 逐级减半——这一模式正是后续 [Lecture 08（Parallel Scan & Reduction）](../lec08-dataparallel/) 与 GPU Warp Shuffle（`__shfl_down_sync`）的直接先声。如果反其道而行之，继续**抬高抽象层级**（Slides 54–55）：
1. **屏蔽 `programIndex` / `programCount`**：仅保留 `foreach`，则循环外部的所有逻辑自动成为 `uniform`，程序对 SIMD 宽度完全可移植；
2. **彻底移除循环与数组下标（集合级 `map` 模型）**：如 `Collection y = map(doWork, x)` 或 NumPy / PyTorch 张量表达式 `Z = X + Y`，从语法层面根除越界与下标数据竞争，将调度自由度最大化交给底层运行时与编译器。

---

### 2.5 核内 Interleaved vs. 核间 Blocked：Cache Line 映射与 ISPC `task` + `gang` 两级正交架构（Slides 37–40, 51）

在单核 8 宽 AVX2 上对比两种把 $N = 1024$ 个 `float` 分配给 8 个实例的策略（Slides 37–40）：
- **交错分配**（Interleaved：`idx = i + programIndex`）
- **分块分配**（Blocked：`count = N / 8 = 128; idx = programIndex * 128 + i`）

由于现代 x86 CPU 的 L1D 缓存行大小为 **64 字节 = 16 个 `float`**，而一条 AVX2 向量寄存器为 **32 字节 = 8 个 `float`**，首次迭代（`i = 0`）在硬件缓存行层面呈现出截然相反的物理行为：

```text
内存布局（每条 Cache Line = 64 B = 16 floats）：
CL 0 : [ x[0]   x[1]   x[2]   x[3]   x[4]   x[5]   x[6]   x[7]  | x[8]  ... x[15]  ]
CL 8 : [ x[128] x[129] ...                                      | ...   ... x[143] ]
CL 16: [ x[256] x[257] ...                                      | ...   ... x[271] ]
  ...
CL 56: [ x[896] x[897] ...                                      | ...   ... x[911] ]

======================================================================================
模式 A · Interleaved（交错分配）  idx = i + programIndex   （i = 0 时刻）
======================================================================================
AVX2 Lane:   L0     L1     L2     L3     L4     L5     L6     L7
访问元素:    x[0]   x[1]   x[2]   x[3]   x[4]   x[5]   x[6]   x[7]
              \___________________ 全部落入同 1 条 CL 0 ___________________/
发射指令:    1 × vmovaps ymm0, [x + 0]    （1 次 L1D 访存，1 条 uop！）
下轮迭代:    i=8 访问 x[8..15] -> 仍在已热加载的 CL 0 命中，空间局部性 100%！

======================================================================================
模式 B · Blocked（分块分配）      idx = programIndex * 128 + i   （i = 0 时刻）
======================================================================================
AVX2 Lane:   L0      L1      L2      L3      L4      L5      L6      L7
访问元素:   x[0]   x[128]  x[256]  x[384]  x[512]  x[640]  x[768]  x[896]
             |       |       |       |       |       |       |       |
所处缓存行: CL 0    CL 8   CL 16   CL 24   CL 32   CL 40   CL 48   CL 56
发射指令:   vgatherdps ymm0, [x + ymm_idx*4], ymm_mask
硬件代价:   同时横跨 8 条独立 Cache Line -> 8 次 Tag 查找与 L1D 端口争用！
            且 AVX2 无原生 Scatter 指令，写回被迫拆为 8 条标量存储！
            若 stride 恰为 4 KB 整数倍，8 通道还会撞进同一 L1D Set 引发冲突缺失抖动！
```

| 性能维度 | Interleaved（`idx = i + programIndex`） | Blocked（`idx = programIndex * count + i`） |
| :--- | :--- | :--- |
| **编译器生成的 AVX2 访存指令** | 打包连续加载/存储 `vmovaps` / `vmovups` | 向量聚集 `vgatherdps` + 8 路标量化存储 |
| **单次向量访存触及的缓存行数** | **1 条**（32 B 连续对齐） | 最多 **8 条**（各通道命中不同缓存行） |
| **L1D 发射吞吐** | 1 个 Load uop，每周期可发射 2 条 | 拆解为多条微指令，访存吞吐骤降 $4\times$–$8\times$ |
| **硬件预取器友好度** | 极高（单条线性步长流，100% 命中） | 较差（8 条并发流易挤爆预取器追踪表项） |
| **2 次幂步长 Set Conflict 风险** | 无 | 极高（步长对齐 4 KB 时触发组相联抖动） |

<div class="intuition-box" markdown="1">
<div class="box-label">体系结构黄金法则 · 核内 SIMD 用 Interleaved，核间多线程用 Blocked</div>

切忌把“Interleaved 永远优于 Blocked”当成死教条，必须明确并行发生在哪一层硬件边界：
- **单核内 SIMD 通道之间**（ISPC `gang`）：8 条通道共享同一颗核心的 L1D Cache，硬件要求同周期加载的地址连续以发射单条 `vmovaps` $\implies$ 必须使用 **Interleaved**。
- **多物理核之间**（ISPC `task` / Pthreads）：每个核心拥有私有 L1D Cache，若跨核心按元素或按 8 元素交错写入同一条 64 字节缓存行（16 个 `float`），多个核心将疯狂抢夺缓存行独占所有权，触发灾难性的**伪共享**（False Sharing，详见 [Lecture 06](../lec06-perfopt2/) 与 [Lecture 14](../lec14-coherence/)） $\implies$ 跨核心必须使用 **Blocked**，且块边界对齐 64 B 缓存行！

</div>

#### 两级正交架构：ISPC `task`（多核）+ `gang`（SIMD）

Slide 51 点出了初学者最常踩的盲区：**只写 `export void` 与 `foreach`，程序永远只跑在 1 个 CPU 核心的 1 条线程上！** 要吃满 8 核 AVX2 的全部 $8 \times 8 = 64\times$ 算力，必须将多核 `task` 与单核 `gang` 正交组合：

```text
                       C++ 主线程调用 ispc_sinx_withtasks(...)
                                         │
                        launch[numTasks] sinx_task(...)
                 ┌───────────────────────┼───────────────────────┐
                 ▼                       ▼                       ▼
         ┌───────────────┐       ┌───────────────┐       ┌───────────────┐
         │  CPU Core 0   │       │  CPU Core 1   │  ...  │ CPU Core C-1  │  <-- Level 2:
         │  OS Thread 0  │       │  OS Thread 1  │       │ OS Thread C-1 │      ISPC task
         │  taskIndex=0  │       │  taskIndex=1  │       │ taskIndex=C-1 │      (多核 Blocked)
         │ ┌───────────┐ │       │ ┌───────────┐ │       │ ┌───────────┐ │
         │ │ ISPC Gang │ │       │ │ ISPC Gang │ │       │ │ ISPC Gang │ │  <-- Level 1:
         │ │ [0..7]    │ │       │ │ [0..7]    │ │       │ │ [0..7]    │ │      ISPC gang
         │ │ AVX2 SIMD │ │       │ │ AVX2 SIMD │ │       │ │ AVX2 SIMD │ │      (核内 Interleaved)
         │ └───────────┘ │       │ └───────────┘ │       │ └───────────┘ │
         └───────────────┘       └───────────────┘       └───────────────┘
                 └───────────────────────┼───────────────────────┘
                                         ▼
                                       sync;  (等待所有异步 task 完成)
```

以下为 [Asst 1](../lab-asst1/) 生产级 `task` + `gang` 组合模板（修正了 Slide 37 演示代码中的阶乘分母笔误，统一采用 `(2*j+2) * (2*j+3)`）：

```cpp
task void sinx_task(uniform int N, uniform int terms,
                    uniform float* x, uniform float* result)
{
    // Level 2 (跨核 Blocked): 每个 task 领取一段连续大块 [start, end)，规避 64B Cache Line 伪共享
    uniform int span  = (N + taskCount - 1) / taskCount;
    uniform int start = taskIndex * span;
    uniform int end   = min(N, start + span);

    // Level 1 (核内 Interleaved): foreach 自动映射为 8 宽连续向量 vmovups + 尾循环掩码
    foreach (i = start ... end) {
        float value = x[i];
        float numer = x[i] * x[i] * x[i];
        uniform int denom = 6;   // 3!
        uniform int sign  = -1;
        for (uniform int j = 1; j <= terms; j++) {
            value += sign * numer / denom;
            numer *= x[i] * x[i];
            denom *= (2 * j + 2) * (2 * j + 3);
            sign  *= -1;
        }
        result[i] = value;
    }
}

export void ispc_sinx_withtasks(uniform int N, uniform int terms,
                                uniform float* x, uniform float* result)
{
    uniform int numTasks = 16; // 任务数常略大于物理核数（如 2x–4x），便于运行时动态均衡负载
    launch[numTasks] sinx_task(N, terms, x, result);
    sync;                      // 显式屏障：确保全部多核 task 完成后再返回 C++
}
```

### 2.6 本讲五大高频工程误区（Pitfalls）

- **误区 1：试图靠增加线程或降延迟拯救带宽受限内核**。当总线已达 $100\%$ 饱和（$\text{AI} < I_{\text{ridge}}$）时，稳态欠利用只由算术强度与机器平衡比决定，加线程或降 DRAM 延迟对稳态吞吐零贡献；唯一出路是减少片外字节流量（算子融合、分块复用、重计算）。
- **误区 2：误以为写完 ISPC `export void` 函数就能自动跑满多核 CPU**。未显式调用 `launch` 派生 `task` 时，所有 `foreach` 代码仅在单个物理核的 1 条线程上借 SIMD 执行，其余物理核心全程闲置。
- **误区 3：跨核与核内的分配策略用反**。跨核按元素或 32 字节（8 个 `float`）交错分配会在 64 字节缓存行上引爆 MESI 伪共享；核内对 SIMD 通道采用分块分配则会迫使编译器丢弃 `vmovaps`、退化为 `vgatherdps` 与标量存储。
- **误区 4：忽略指针与循环变量的 `uniform` 修饰**。忘记将基地址数组指针或步进偏移标为 `uniform`，会导致编译器无法静态证明 8 条通道的访存地址单位步长连续，悄无声息地生成慢 $4\times$–$8\times$ 的向量聚集指令。
- **误区 5：在 `foreach` 中暗中依赖顺序或交错执行次序**。如 `shift_negative` 中跨迭代写入重叠元素，哪怕在某版本 ISPC 编译器下碰巧跑出了看似合理的结果，本质上仍是未定义的数据竞争，换目标架构或开启编译优化即可能崩溃出错。

---

## 三、互动实验与高质量工程自测思考题

### 3.1 互动实验：ISPC `task`（多核）× `gang`（SIMD）联合扩展与串行瓶颈沙盒

借助下方交互式模拟器，将本讲的 **ISPC `gang`**（单核 SIMD 宽度 $W$）与 **ISPC `task`**（多核并发数 $C$）放入 Amdahl 联合模型中完成三组对照实验：

1. **单核 `gang` 上限验证**：固定 $C = 1$（未启用 ISPC `task`）、$p = 95\%$，将 SIMD 宽度从 $W = 1$ 切到 $W = 8$（AVX2）与 $W = 16$（AVX-512），观察仅靠单核向量化的加速天花板（分别为 $5.93\times$ 与 $9.14\times$）。
2. **叠装 `task` 多核正交爆发**：在 $W = 8$（AVX2）基础上启用 $C = 8$ 个物理核（总并行度跃升至 $64\times$），对比 $p = 95\%$（C++ 串行初始化与 `sync` 占比 $5\%$）与 $p = 99\%$ 时的端到端加速比与硬件利用率——体会为何在启用 `task` 后，原本不起眼的 C++ 串行包装代码会立刻变成最大瓶颈。
3. **评估单核宽度升级 vs. 消串 ROI**：在 $C = 8$、$p = 95\%$ 下，比较“从 AVX2 升级硬件到 AVX-512（$W: 8 \to 16$）”与“保持 AVX2 但把串行段从 $5\%$ 压缩到 $1\%$”的收益差距。

<div data-widget="cs149-amdahl-simd"></div>

### 3.2 高质量工程自测思考题

建议独立推导以下四道覆盖本讲定量公式、Roofline 改造、ISPC 语义判定与缓存行映射的工程题，再展开核对完整解答。

<details class="problem-details">
<summary>自测题 1：稳态带宽墙平衡点 $k_{\min}$、延迟隐藏最小线程数与“加线程无效”反证（Slides 17–20 深化）</summary>
<div class="details-body" markdown="1">

**题目**：沿用 Slide 17 的多线程核心模型——每周期可执行 1 条标量数学指令，LD/ST 单元与 ALU 可同周期双发射，主存总线稳态带宽 $B_{\text{mem}} = 8\text{ B/cycle}$，主存端到端物理延迟 $L_{\text{mem}} = 160\text{ cycles}$。每个硬件线程循环执行：先发起 1 次 `load 64 bytes`，随后执行 $k$ 条存在串行数据依赖的标量 `add` 指令（忽略发射与写回开销）。

1. 欲使程序从**内存带宽受限**转变为**计算受限**（稳态 ALU 利用率达到 $100\%$），每轮循环至少需要多少条 `add` 指令（求 $k_{\min}$）？
2. 当 $k = k_{\min}$ 时，为了彻底隐藏 $160\text{ cycles}$ 的主存延迟并维持 $100\%$ ALU 利用率，核内最少需要配置多少个硬件线程上下文？请分别用周期填充法与 Little 定律交叉验证。
3. 回到原题 $k = 2$ 的情形：若此时核内已有 25 个硬件线程，架构师将主存延迟从 $160\text{ cycles}$ 奇迹般缩短到 $40\text{ cycles}$，并将硬件线程翻倍至 50 个，稳态 ALU 利用率会提升多少？

**完整推导**：

1. **求解平衡点 $k_{\min}$**：
   - 主存交付 1 份 64 B 数据块占用的总线传输时间为：
     $$
     t_{\text{xfer}} = \frac{64\text{ B}}{8\text{ B/cycle}} = 8\text{ cycles}
     $$
   - ALU 执行 $k$ 条标量加法耗时 $t_{\text{alu}} = k\text{ cycles}$。令 $t_{\text{alu}} \ge t_{\text{xfer}}$ 即得：
     $$
     k_{\min} = \mathbf{8\text{ 条数学指令 / 每次 64 B 加载}}
     $$
   - 该核心的机器平衡比为 $8\text{ ops} / 64\text{ B} = 0.125\text{ ops/B}$。原题 $k = 2$ 远低于平衡点，故利用率被锁死在 $2/8 = 25\%$。

2. **求解隐藏延迟所需的最小硬件线程数 $N_{\text{threads}}$**：
   - **周期填充法**：当 $k = 8$ 时，单个线程每轮完整周转时间为 $T_{\text{iter}} = L_{\text{mem}} + k = 160 + 8 = 168\text{ cycles}$。当某线程等待 Load 返回的 $160$ 个周期内，其他线程需每 8 周期轮流接管 ALU，共需 $\lceil 160 / 8 \rceil = 20$ 个等待态线程，加上正在占用 ALU 的 1 个运行态线程：
     $$
     N_{\text{threads}} = \left\lceil \frac{L_{\text{mem}} + k}{k} \right\rceil = \left\lceil \frac{168}{8} \right\rceil = \mathbf{21\text{ 个硬件线程}}
     $$
   - **Little 定律交叉验证**：稳态下总线满载吞吐率为 $B = 1\text{ load} / 8\text{ cycles}$，为在 $L_{\text{mem}} = 160\text{ cycles}$ 延迟内保持总线不断流，必须维持 $C_{\text{in-flight}} = B \times L_{\text{mem}} = 160 / 8 = 20$ 个在途访存请求（即 20 个等待态线程），再加上 1 个处于 ALU 执行态的线程，精确合计 **21 个硬件线程**。

3. **$k = 2$ 时降延迟与加线程的稳态效应**：
   - 稳态 ALU 利用率提升为 **0**（始终停留在 $25\%$）。因为 25 个线程早已令 8 B/cycle 的内存总线处于 $100\%$ 饱和状态（事实上当 $L_{\text{mem}}=160$ 时仅需 $20 + 1 = 21$ 个线程即可打满总线）；在带宽瓶颈下，缩短延迟或翻倍线程都无法让总线每 8 周期交付超过 1 份 64 B 数据，因此 ALU 每 8 周期依然最多只能执行 2 条 `add`。

</div>
</details>

<details class="problem-details">
<summary>自测题 2：NVIDIA V100 算子融合与泰勒 `sinx` 的 Roofline 算术强度改造（Slides 22–24 深化）</summary>
<div class="details-body" markdown="1">

**题目**：沿用 Slide 22 的 NVIDIA V100 规格（FP32 峰值乘法/算术吞吐 $P_{\text{peak}} = 8.192\text{ TFLOP/s}$，HBM2 带宽 $B_{\text{mem}} = 900\text{ GB/s}$，机器平衡比 $I_{\text{ridge}} \approx 9.10\text{ FLOP/B}$）。考虑以下三个在大规模 `float` 数组（远超 6 MB L2 缓存）上运行的核函数，忽略 FMA 合并差异并按常规浮点算术计 FLOP：

- **内核 A（未融合三步逐元素流水）**：分 3 个独立 Kernel 依次执行 `T1[i] = A[i]*B[i]`、`T2[i] = T1[i]+A[i]`、`C[i] = T2[i]*T2[i]`（每次写回 HBM 再由下一 Kernel 读出）；
- **内核 B（算子融合版）**：将上述三步融合进单个 Kernel，在寄存器内完成全部计算，仅读 `A[i]`、`B[i]` 各一次、写 `C[i]` 一次；
- **内核 C（`sinx` 泰勒展开，`terms = 5`）**：读 `x[i]`（4 B）、写 `result[i]`（4 B）；展开 5 项共执行约 27 次浮点运算（初值 `x^3` 2 次乘 + 每项 5 次浮点乘/除/加 × 5 项）。

1. 分别计算内核 A、B、C 的算术强度 $\text{AI}$、V100 理论可达算力与硬件效率，并给出 B 相对 A 的端到端加速比。
2. 若想让单输入单输出核函数（读 4 B + 写 4 B = 8 B）在 V100 上真正摆脱带宽墙、进入计算受限区，每个元素至少需要做多少次浮点运算？

**完整推导**：

1. **三类内核的定量核算**：
   - **内核 A（未融合）**：共 3 FLOP；3 个 Kernel 总 HBM 搬运量为 $(12 + 12 + 8) = 32\text{ Bytes}$（Kernel 1 读 A,B 写 T1 = 12 B；Kernel 2 读 T1,A 写 T2 = 12 B；Kernel 3 读 T2 写 C = 8 B）。
     $$
     \text{AI}_A = \frac{3}{32} \approx 0.0938\text{ FLOP/B}, \quad P_A = 0.0938 \times 900 \approx \mathbf{84.4\text{ GFLOP/s}} \quad (\text{效率 } 1.03\%)
     $$
   - **内核 B（算子融合）**：同样 3 FLOP，但中间结果 `T1`、`T2` 全部驻留寄存器，HBM 搬运量骤降至 $4 + 4 + 4 = 12\text{ Bytes}$！
     $$
     \text{AI}_B = \frac{3}{12} = 0.25\text{ FLOP/B}, \quad P_B = 0.25 \times 900 = \mathbf{225\text{ GFLOP/s}} \quad (\text{效率 } 2.75\%)
     $$
     **融合加速比**：同为带宽受限，端到端耗时直接与 HBM 字节数成正比，故 B 比 A 快 $\frac{32}{12} = \mathbf{2.67\times}$！
   - **内核 C（`sinx(terms=5)`）**：27 FLOP / 8 Bytes：
     $$
     \text{AI}_C = \frac{27}{8} = 3.375\text{ FLOP/B} < 9.10\text{ FLOP/B}
     $$
     令人意外的是，即便做了 5 阶泰勒展开，在 V100 上它**依然处于带宽受限区**！可达算力为 $3.375 \times 900 = \mathbf{3.04\text{ TFLOP/s}}$，算力利用率约 $\mathbf{37.1\%}$。

2. **跨过 V100 脊点所需的最小每元素运算量**：
   对 8 字节读写的算子，需满足 $\frac{F}{8\text{ B}} \ge 9.10\text{ FLOP/B}$，即：
   $$
   F_{\min} \ge 8 \times 9.10 \approx \mathbf{73\text{ FLOPs / 元素}}
   $$
   这一数字直观揭示了为何现代 GPU 编程把“算子融合”与“片上分块复用”奉为头号优化手段。

</div>
</details>

<details class="problem-details">
<summary>自测题 3：ISPC `shift_negative` 竞态反例构造与 8 宽 AVX2 分支发散 / `cif` 精确核算</summary>
<div class="details-body" markdown="1">

**题目**：
1. 针对 Slide 45 的错误程序 `shift_negative`：
   ```cpp
   foreach (i = 0 ... N) {
       if (i >= 1 && x[i] < 0) y[i - 1] = x[i];
       else                    y[i] = x[i];
   }
   ```
   给定输入 `N = 4`、`x = [1, -2, 3, -4]`（`y` 初始化为全 0），假设 `programCount = 2`。分别追踪 Slide 42 的 **Implementation 1**（0 号实例顺序执行 `i = 0,1,2,3`）、**Implementation 2**（2 路交错映射）与 **Implementation 4**（原子自增动态调度），指出具体哪几个输出元素发生写-写冲突，以及不同调度如何产生相互矛盾的结果。
2. 某 8 宽 AVX2 ISPC `gang` 执行分支代码：`if (x[i] < thresh) y[i] = funcA(x[i]); else y[i] = funcB(x[i]);`，其中 `funcA` 耗时 10 周期、`funcB` 耗时 20 周期（忽略掩码检查开销）。分别计算以下三种通道分布下的**单次向量迭代耗时**与**有效 SIMD 通道利用率**：
   - （a）8 路全走 `funcA`；
   - （b）4 路走 `funcA`，4 路走 `funcB`；
   - （c）仅 1 路走 `funcA`，其余 7 路走 `funcB`。
   对比“无短路标准掩码执行”与“带全 0 短路的 `cif` 执行”。

**完整推导**：

1. **`shift_negative` 的数据竞争实证**：
   先列出 4 次迭代各自的写入动作：
   - `i = 0`（`i >= 1` 为假）：写 `y[0] = 1`；
   - `i = 1`（`x[1] = -2 < 0`）：写 `y[0] = -2`；
   - `i = 2`（`x[2] = 3 >= 0`）：写 `y[2] = 3`；
   - `i = 3`（`x[3] = -4 < 0`）：写 `y[2] = -4`。
   - **冲突落点**：`i = 0` 与 `i = 1` 同时写入 `y[0]`；`i = 2` 与 `i = 3` 同时写入 `y[2]`！
   - 在 **Impl 1**（串行顺序）下，`i = 1` 严格晚于 `i = 0`，故 `y[0] = -2`、`y[2] = -4`；
   - 若换为 **Impl 2**（2 路交错）：同一时钟周期内，通道 0 执行 `i = 0`（试图写 `y[0] = 1`），通道 1 **同时**执行 `i = 1`（试图写 `y[0] = -2`）——同一向量 Scatter 指令内两条通道同时命中同一地址，其最终写入结果取决于底层标量化存储循环的遍历方向（若反向降序写则 `y[0] = 1`，与 Impl 1 彻底矛盾）！若为 **Impl 4**（动态调度），哪个实例先抢到并最后提交更是完全不可控。因此该程序严格属于**未定义行为**（Undefined Behavior）。

2. **8 宽 AVX2 分支发散与 `cif` 量化对比**：
   先算各情形的有效计算总量（单位：lane-cycles）：
   - 情况 (a)：$W_{\text{useful}} = 8 \times 10 = 80$；
   - 情况 (b)：$W_{\text{useful}} = 4 \times 10 + 4 \times 20 = 120$；
   - 情况 (c)：$W_{\text{useful}} = 1 \times 10 + 7 \times 20 = 150$。

   - **无短路标准掩码执行**（每轮均跑完 `funcA` + `funcB`，耗时恒为 $10 + 20 = 30\text{ cycles}$，总槽位 $8 \times 30 = 240$）：
     - (a) $80 / 240 = \mathbf{33.3\%}$； (b) $120 / 240 = \mathbf{50.0\%}$； (c) $150 / 240 = \mathbf{62.5\%}$。
   - **带全 0 短路的 `cif` 执行**：
     - (a) `mask_else == 0`，直接跳过 `funcB`！耗时骤降至 **$10\text{ cycles}$**，利用率达到 $80 / (8 \times 10) = \mathbf{100\%}$（提速 $3\times$）；
     - (b) 两分支均有活跃通道，耗时仍为 **$30\text{ cycles}$**，利用率 $\mathbf{50.0\%}$；
     - (c) 尽管 7/8 通道走 `funcB`，但只要有 **1 个离群通道**走 `funcA`，整个 Gang 仍必须跑完 `funcA` 的 10 周期再跑 `funcB` 的 20 周期！耗时仍为 **$30\text{ cycles}$**，利用率 $\mathbf{62.5\%}$。

   **工程启示**：`cif` 的短路优化存在严格的“一票否决”门槛——唯有当相邻 8 个数据具备极高空间相干性（全真或全假）时才能兑现加速。

</div>
</details>

<details class="problem-details">
<summary>自测题 4：4 核 AVX2 平台的 Cache Line 边界陷阱——为何 8-float 跨核交错依然触发伪共享？</summary>
<div class="details-body" markdown="1">

**题目**：在一台 4 核 x86 CPU（每核配备 8 宽 AVX2 向量单元与私有 64 B L1D Cache Line）上，利用 ISPC `task` + `gang` 并行计算长度为 $N = 1024$ 的数组写入 `y[i] = compute(x[i])`（数组 `y` 首地址已按 64 字节对齐）。对比以下三种数据划分方案的 **AVX2 访存指令**与 **跨核 L1D 缓存一致性开销**：
- **方案 X1**：跨核按单元素交错（Core 0 写 `y[0], y[4], y[8], ...`）；
- **方案 X2**：跨核按 8-float 向量块轮转交错（Core 0 写 `y[0..7], y[32..39], ...`，Core 1 写 `y[8..15], y[40..47], ...`）；
- **方案 Y**：跨核采用连续分块（4 个 `task` 分别负责 `0..255`、`256..511`、`512..767`、`768..1023`），每个 `task` 内部采用 `foreach`（核内 Interleaved）。

**完整推导**：

1. **方案 X1（跨核单元素交错）——双重灾难**：
   - **核内**：Core 0 连续处理的下标步长为 4（`0, 4, 8, ...`），非单位步长连续，被迫放弃 `vmovaps` 退化为 `vgatherdps` 与 8 路标量写；
   - **核间**：1 条 64 B 缓存行装有 16 个 `float`，全部 4 个核心同时写入同一条缓存行，引发最剧烈的 **4 核 False Sharing 缓存行乒乓风暴**。

2. **方案 X2（跨核 8-float / 32 B 向量块交错）——最隐蔽的陷阱**：
   - **核内**：虽然每个核心拿到的 8 个元素连续，恢复了单条 `vmovaps`；
   - **核间**：致命之处在于 **1 条 Cache Line = 64 字节 = 16 个 `float`**，恰好等于 **2 个 AVX2 向量宽度**！因此 `y[0..7]`（Core 0 写入）与 `y[8..15]`（Core 1 写入）仍然落在**同一条 64 字节 Cache Line 0 的前半段与后半段**！Core 0 与 Core 1 在执行 `vmovaps` 写回时持续争抢同一条缓存行的 MESI `Modified` 独占权限，导致高频跨核缓存行失效。

3. **方案 Y（核间 Blocked + 核内 Interleaved）——唯一双优解**：
   - **核间零伪共享**：每个 `task` 负责 $256\text{ floats} = 1024\text{ Bytes} = 16$ 条完整且 64 B 对齐的 Cache Line，4 个物理核心写入的缓存行集合完全互斥，跨核一致性流量严格为 0；
   - **核内满速向量化**：`task` 内部的 `foreach` 以步长 1 交错驱动 8 条 AVX2 通道，每个核心仅发射 $256 / 8 = 32$ 条 `vmovaps` 加载与 32 条 `vmovaps` 存储，L1D 硬件预取器 100% 命中。

**通用下界公式**：在多核 + SIMD 平台上做 1D 写入划分时，跨核连续分块粒度必须是 $\text{LCM}(\text{CacheLineSize}, \text{SIMDWidth}) = 64\text{ B}$ 的整数倍（工程中常取数 KB 兼顾缓存行隔离与任务调度摊销），而块内交由 `foreach` 自动完成步长为 1 的 SIMD 交错映射。

</div>
</details>

---

打通了硬件带宽墙与 ISPC（SPMD-on-SIMD）两级正交模型之后，下一步将进入系统化的并行算法设计方法论：面对一个陌生的串行大程序，如何按步骤完成任务拆解、负载均衡与通信最小化？请继续前往 [Lecture 04：并行化思维与任务分解（精学版）→](../lec04-thoughtprocess/)，或立即结合 [书面作业 1（WA1）](../written1/) 与 [Asst 1 源码精解](../lab-asst1/) 在真实多核 AVX2 机器上验证本讲全部定量结论。
