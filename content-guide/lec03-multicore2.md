本讲在 CS149 整个并行计算知识栈中起承上启下的关键作用：前半段对 Lecture 2 的硬件微架构（多核、SIMD、硬件多线程）做定量收口，从**吞吐-延迟正交性**与**稳态访存带宽墙**推导出现代处理器的性能边界；后半段正式开启并行软件工程主线，确立**“抽象（语义）与实现（调度）分离”**的第一性原理，并借助 **ISPC（SPMD-on-SIMD）** 拆解编译器如何将高层数据并行代码降级为 AVX2 掩码向量指令与多核线程。

<div class="callout announce" markdown="1">
**本讲学习地图（解决哪两大核心系统瓶颈？）**

1. **硬件瓶颈——为何“延迟完全隐藏”后核心依然只有 $<1\%$ 算力利用率？** 通过稳态流水线与算术强度（Arithmetic Intensity）推导，区分**延迟受限（Latency-Bound）**与**带宽受限（Bandwidth-Bound）**，为后续 Roofline 分析与局部性优化建立定量直觉。
2. **软件瓶颈——如何避免手写脆弱的 SIMD Intrinsics，同时不损失硬件性能？** 掌握 ISPC 的两级正交模型（单核 SIMD `gang` + 多核线程 `task`）、`uniform`/`varying` 类型系统的编译降级机制、条件分支的 AVX2 掩码执行，以及交错（Interleaved）与分块（Blocked）在 Cache Line 层面的根本差异。
</div>

---

## 一、延迟、带宽与稳态内存墙的定量推导

### 1.1 吞吐量、延迟与 Little 定律

在微架构分析中，**延迟（Latency, $L$）**是单个事务从发起至完成的端到端耗时，而**吞吐量 / 带宽（Throughput / Bandwidth, $B$）**是单位时间内完成的事务总量。两者通过排队论中的 **Little 定律（Little's Law）** 与在途并发度（Concurrency, $C_{\text{inflight}}$）严格耦合：

$$
C_{\text{inflight}} = B \times L
$$

- **提高通道利用率的三种硬件维度**：
  1. **降低延迟 $L$**（如提高主频、缩短关键路径）——受限于功耗墙与物理光速/RC 延迟；
  2. **增加并行通路数**（复制多核、加宽内存总线位宽或 SIMD 通道数）——硬件面积线性增长；
  3. **流水线化（Pipelining）**——将长路径切分为深度为 $D$ 的流水级（如 4 级或 20 级 CPU 指令流水线、多级内存控制器事务流水线），在不降低单次延迟 $L$ 的前提下，通过维持 $C_{\text{inflight}}$ 个并发在途事务把吞吐量推高至通道物理极限。

![Slide 10 工程解读：并发度、流水深度与多通道并联——当单事务延迟固定时，提升总吞吐量的唯一路径是在单通路内深度流水化（增加在途事务密度）并叠加多通路并行](/assets/images/multicore2_s10.png)

> **关键微架构辨析（Slide 25）**：所谓现代 CPU 核“每时钟周期完成 1 条浮点乘加（FMA）”，指的是**稳态吞吐量 = 1 IPC**，而非单条指令延迟 = 1 周期（实际 FP32 FMA 延迟通常为 4 周期，整条超标量指令流水线深达 14–20 级）。只有当足够多的独立指令填满流水级时，稳态吞吐量才趋近峰值。

### 1.2 稳态带宽受限的逐周期推演（Slides 17–20）

考虑 Slide 17 的经典多线程核心模型：每个硬件线程循环执行三条存在 RAW（Read-After-Write）数据依赖的指令：

```text
1. X = load 64 bytes    // 从主存加载 1 条 Cache Line（64 B）
2. Y = add x + x        // 依赖 X
3. Z = add x + y        // 依赖 X 和 Y
```

![Slide 17 架构图：多线程处理器核的微架构配置——独立 ALU/EXEC（1 math/cycle）与 LD/ST 发射通道，主存带宽 8 B/cycle，多套硬件上下文（Execution Context）用于隐藏访存延迟](/assets/images/multicore2_s17.png)

给定硬件规格：
- 数学单元吞吐率：$T_{\text{math}} = 1\text{ op/cycle}$，且 LD/ST 单元可与 ALU 双发射；
- 主存数据总线带宽：$B_{\text{mem}} = 8\text{ B/cycle}$；
- 单次 64 B Load 占用内存数据传输时间：$t_{\text{xfer}} = \frac{64\text{ B}}{8\text{ B/cycle}} = 8\text{ cycles}$；
- 假设核内拥有充足的硬件线程与在途访存槽位（MSHRs），能够完全隐藏访存指令发起至数据返回之间的延迟 $L_{\text{mem}}$。

追踪稳态下的周期级执行流水线（每个 8 周期窗口恰好交付 1 份 64 B 数据块，供某个就绪线程执行 2 条 `ADD`）：

```text
Cycle:      t   t+1  t+2  t+3  t+4  t+5  t+6  t+7 | t+8  t+9  t+10 t+11 t+12 t+13 t+14 t+15
           +--------------------------------------+----------------------------------------+
Mem Bus:   |[====== 64B Transfer (Thread k) =====]|[===== 64B Transfer (Thread k+1) ======]|  -> 100% 满载
           +--------------------------------------+----------------------------------------+
LD/ST Unit: [LD k+2]  .    .    .    .    .    .  | [LD k+3]   .    .    .    .    .    .  |  -> 随时可发射
           +--------------------------------------+----------------------------------------+
ALU / EXEC: [ADD] [ADD] [STALL...................] | [ADD] [ADD] [STALL...................] |  -> 仅 2/8 = 25% 忙碌
           +--------------------------------------+----------------------------------------+
            \__ Thread k-1 __/ \___ 空转 6 周期 ___/ \__ Thread k __/  \___ 空转 6 周期 ___/
```

由此可直接推导**稳态 ALU 利用率公式**：

$$
U_{\text{ALU}} = \min\!\left(1,\; \frac{N_{\text{math}} / T_{\text{math}}}{V_{\text{bytes}} / B_{\text{mem}}}\right) = \min\!\left(1,\; \frac{2 / 1}{64 / 8}\right) = \frac{2}{8} = 25\%
$$

注意这个结果的深刻含义：**只要硬件线程数足以维持内存总线 100% 饱和，稳态下的核心利用率 $U_{\text{ALU}}$ 与内存延迟 $L_{\text{mem}}$ 以及最大在途请求数完全无关**——即便把主存延迟从 200 周期降到 20 周期，或者把硬件线程数翻倍，ALU 利用率依然被死死锁在 $25\%$！

### 1.3 算术强度与机器平衡比：V100 vs. Xeon E5v4（Slide 22）

将上述公式推广到任意处理器与计算核，定义两个贯穿全课的核心指标：

- **程序算术强度（Arithmetic Intensity, AI）**：每搬运 1 字节主存数据所执行的浮点运算次数（单位：$\text{FLOP/Byte}$）；
- **机器平衡比（Machine Balance / Ridge Point）**：处理器峰值算力与主存峰值带宽之比（单位：$\text{FLOP/Byte}$）。

以逐元素向量乘法 $C[i] = A[i] \times B[i]$（`float` 占 4 字节）为例：每次乘法读取 `A[i]`（4 B）、读取 `B[i]`（4 B）、写回 `C[i]`（4 B），共 12 字节：

$$
\text{AI}_{\text{vecmul}} = \frac{1\text{ FLOP}}{12\text{ Bytes}} \approx 0.0833\text{ FLOP/B}
$$

将其分别代入 **NVIDIA V100 GPU** 与 **8 核 Intel Xeon E5v4 CPU**：

| 硬件平台 | FP32 峰值乘法吞吐 | 主存带宽 | 机器平衡比（FLOP/B） | 跑满算力所需带宽 | `vecmul` 可达算力 | 计算单元利用率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **NVIDIA V100**（80 SM × 64 ALU @ 1.6 GHz） | $8.192\text{ TFLOP/s}$ | $900\text{ GB/s}$（HBM2） | $9.10\text{ FLOP/B}$ | $98.3\text{ TB/s}$ | $75.0\text{ GFLOP/s}$ | **$0.92\%$（$<1\%$）** |
| **Xeon E5v4**（8 核 × 8-wide AVX2 @ 3.2 GHz） | $204.8\text{ GFLOP/s}$ | $76\text{ GB/s}$（DDR4） | $2.69\text{ FLOP/B}$ | $2.46\text{ TB/s}$ | $6.33\text{ GFLOP/s}$ | **$\approx 3.1\%$** |

<div class="callout takeaway" markdown="1">
**核心工程洞察：算术是“免费的”，字节搬运才是账单主体**

在 V100 上，为了填饱算力，程序每从 HBM2 读入 1 个 4 字节 `float`，至少要做 $9.1 \times 4 \approx 36.4$ 次浮点运算！任何低算术强度的算子（如逐元素加法/乘法、ReLU、LayerNorm 的未融合实现）都是彻底的**带宽受限**任务。因此，高性能并行程序的核心策略必然是：
1. **算子融合（Kernel Fusion）**：把多个逐元素操作合并到同一轮寄存器计算中，避免中间结果落回主存；
2. **分块与片上复用（Cache / SRAM Tiling）**：利用时间局部性反复复用已加载的缓存行或片上共享内存；
3. **以算代存（Recomputation / Rematerialization）**：宁愿在 ALU 里重新算一遍中间值，也不将其写回 DRAM 后再读出。
</div>

---

## 二、抽象与实现分离：三大并行编程抽象全景

在硬件层面明确了多核、SIMD 与带宽墙后，软件层面面临的核心问题是：**程序员用什么语义模型表达并行性？编译器/运行时又如何将其调度到硬件上？**

将 CS149 的三大经典并行编程抽象放在同一工程坐标下对比：

| 维度 | 共享地址空间（Shared Address Space） | 消息传递（Message Passing） | 数据并行（Data Parallel / SPMD） |
| :--- | :--- | :--- | :--- |
| **核心抽象** | 多线程共享单一全局内存地址空间，通过读写共享变量通信 | 多个独立地址空间的进程，只能通过显式 `send`/`recv` 交换消息 | 对数据集合的各元素执行同一程序/核函数，局部状态按实例私有 |
| **同步方式** | 显式锁（Mutex）、原子操作（CAS）、条件变量、栅栏（Barrier） | 点对点阻塞通信隐含同步，或集合通信栅栏（`AllReduce`/`Barrier`） | 隐式结构化同步（`foreach` 结束、Gang 返回、跨通道 `reduce_add`） |
| **主要工程痛点** | 数据竞争（Data Race）、死锁、伪共享（False Sharing）、内存一致性序 | 显式数据切分与通信编排复杂，序列化/网络拷贝开销 | 分支发散（Divergence）、不规则访存退化为 Gather/Scatter |
| **典型硬件映射** | 共享内存多核 CPU（SMP + MESI 缓存一致性） | 分布式多节点集群（InfiniBand / Ethernet） | CPU SIMD（AVX2/NEON）、GPU Warp（SIMT）、AI 加速器 |
| **代表系统** | Pthreads、C++ `std::thread`、OpenMP | MPI、NCCL | **ISPC**、CUDA、NumPy、PyTorch、Halide |

**抽象（Semantics）vs. 实现（Scheduling）的铁律**：一个良定义的抽象允许编译器自由选择任意满足语义的底层调度。例如 ISPC 的 `foreach (i = 0 ... N)` 只承诺“每个 $i \in [0, N)$ 执行一次循环体，且迭代之间逻辑独立”，并未规定哪个实例以何种顺序执行哪次迭代：

![Slide 42 工程解读：同一 foreach 抽象对应四种语义等价的底层调度实现——单实例串行、交错映射、分块映射、以及原子自增动态调度；任何依赖特定执行顺序的代码（如 shift_negative）都将产生未定义的数据竞争](/assets/images/multicore2_s42.png)

> **写代码时的检验准则**：判断一段 `foreach` 是否合法（如对比 `absolute_repeat` 与 `shift_negative`），只需在脑中假设编译器用 Slide 42 的**任意一种**调度（包括完全随机打乱顺序的动态分配）去运行它——如果不同调度会产生不同输出，则程序存在**数据竞争（Undefined Behavior）**，而非编译器 bug。

---

## 三、SPMD-on-SIMD 编译降级深度拆解（ISPC $\to$ AVX2）

ISPC 的革命性设计在于：**向程序员暴露直观的 SPMD 多逻辑控制流抽象，却在底层由 LLVM 编译器将其静态编译为单核单线程的硬件 SIMD 向量指令**，并输出标准 `.o` 目标文件与 C++ 无缝链接。

![Slide 36 架构图：C++ 与 ISPC 的调用边界——主程序调用 ispc_sinx() 派生 programCount 个 SPMD 逻辑实例；底层并未创建操作系统线程，而是由 ISPC 编译器将 Gang 映射为目标架构的 SIMD 向量寄存器与指令](/assets/images/multicore2_s36.png)

### 3.1 `uniform` vs. `varying`：寄存器分配与避免 Gather/Scatter 的本质

在 ISPC 中，每个变量（除非显式标为 `uniform`）默认都是 **`varying`**。在目标平台为 x86-64 AVX2（`programCount = 8`）时，编译器对两种类型采取截然不同的代码生成策略：

| 维度 | `uniform` 类型（如 `uniform int j`, `uniform float* x`） | `varying` 类型（如 `int idx`, `float value`） |
| :--- | :--- | :--- |
| **硬件寄存器映射** | 标量通用寄存器（`eax`, `rcx`）或标量 `xmm` 寄存器 | 256-bit AVX2 向量寄存器（`ymm0`–`ymm15`，含 8 个 32-bit 通道） |
| **算术与循环控制指令** | 标量指令（`add`, `imul`, `cmp`, `jle`），全 Gang 共享一次跳转判断 | 打包向量指令（`vaddps`, `vmulps`, `vdivps`），8 通道同步执行 |
| **对访存指令的决定性影响** | 地址表达式若为 `uniform_base + programIndex`（步长为 1），编译器静态证明 8 通道地址连续 $\to$ 发射**单条 `vmovups`/`vmovaps`** | 若指针或下标是通用 `varying`（无法静态证明连续），编译器被迫发射**高开销 `vgatherdps` / 标量化 Scatter** |

**为什么 `uniform` 能避免冗余的 Gather/Scatter？** 观察 `ispc_sinx` 中的访存语句 `float value = x[idx]`：

1. 参数 `uniform float* x` 告诉编译器：8 个实例共享**同一个标量基地址寄存器** `rdi`（而不是 8 个各自指向不同数组的指针向量！）；
2. 外层循环 `for (uniform int i = 0; i < N; i += programCount)` 告诉编译器：`i` 是标量偏移寄存器 `rax`；
3. 下标 `int idx = i + programIndex` 的地址计算式为 $\text{addr}(k) = (\text{base} + 4i) + 4k$（其中 $k \in \{0,\dots,7\}$）。编译器一眼即可识别出这是一个**单位步长（unit-stride）连续地址**，于是直接生成 `vmovups ymm0, [rdi + rax*4]`。
4. 反之，若把 `x` 声明成 `varying float*` 或把 `i` 声明成 `varying int`，编译器必须假设每个通道可能指向完全无关的内存地址，只能退化为昂贵的 8 路向量聚集指令 `vgatherdps`！

### 3.2 `foreach (i = 0 ... N)` 的完整 AVX2 降级（含非对齐尾部掩码）

在 Slide 32 中为了教学简化假设了 `N % programCount == 0`。但在真实工程中，$N$ 可以是任意整数（如 $N = 1005$）。ISPC 编译器对 `foreach (i = 0 ... N)` 的实际降级分为**满载主循环**与**掩码尾循环**两部分：

```c
// ISPC 源码：
foreach (i = 0 ... N) {
    y[i] = x[i] * x[i];
}

// ISPC 编译器降级后的概念等价伪代码（AVX2, W = 8）：
uniform int aligned_N = N & ~(8 - 1);          // 向下对齐到 8 的倍数，例如 1005 -> 1000

// 1. 主循环：全通道激活（execution_mask = 0xFFFFFFFF），零掩码开销！
for (uniform int i = 0; i < aligned_N; i += 8) {
    __m256 vx = _mm256_loadu_ps(&x[i]);        // vmovups
    __m256 vy = _mm256_mul_ps(vx, vx);         // vmulps
    _mm256_storeu_ps(&y[i], vy);               // vmovups
}

// 2. 尾循环：处理剩余 5 个元素（i = 1000..1004），后 3 个通道掩码置 0，防止越界 SegFault！
if (aligned_N < N) {
    __m256i vidx  = _mm256_add_epi32(_mm256_set1_epi32(aligned_N),
                                     _mm256_setr_epi32(0,1,2,3,4,5,6,7));
    __m256i vmask = _mm256_cmpgt_epi32(_mm256_set1_epi32(N), vidx); // [T,T,T,T,T,F,F,F]
    __m256 vx     = _mm256_maskload_ps(&x[aligned_N], vmask);       // vmaskmovps (只读有效通道)
    __m256 vy     = _mm256_mul_ps(vx, vx);
    _mm256_maskstore_ps(&y[aligned_N], vmask, vy);                  // vmaskmovps (只写有效通道)
}
```

### 3.3 `if (varying cond)` 如何降级为 AVX2 掩码向量指令

当条件表达式依赖 `varying` 数据（例如 Slide 44 的 `if (x[i] < 0)`）时，同一个 SIMD 向量寄存器里的 8 个通道可能一部分满足条件、一部分不满足条件——这就是 **SIMD 控制流发散（Control-Flow Divergence）**。由于硬件 SIMD 单元只有单个 PC（程序计数器），无法让不同通道跳转到不同指令地址，ISPC 编译器必须将其转换为**基于执行掩码（Execution Mask）的谓词化执行**：

```c
// ISPC 源码：
if (x[i] < 0.0f) {
    val = -x[i];       // Then 分支
} else {
    val = x[i] + 1.0f; // Else 分支
}
```

**ISPC 编译器生成的 AVX2 掩码执行流程**：

1. **保存当前活跃掩码并求值条件**：
   - `cond = vcmpps(vx, 0.0f, _CMP_LT_OQ)`（为满足条件的通道生成全 1 位 `0xFFFFFFFF`，否则全 0）；
   - 计算 Then 分支掩码：`mask_then = mask_active & cond`。
2. **短路一致性优化（Coherent Branch Check）**：
   - 编译器提取掩码符号位 `int bits = vmovmskps(mask_then)`（得到 8-bit 整数）；
   - 若 `bits == 0`（全 8 个通道都不走 Then），直接标量跳转跳过整个 Then 代码块！
3. **执行 Then 分支并按掩码合并状态**：
   - 计算 `val_then = vxorps(vx, sign_bit_mask)`；
   - 通过 `val = vblendvps(val, val_then, mask_then)` 仅更新 `mask_then` 为 1 的通道（若分支内有内存写操作，则发射 `vmaskmovps` 带掩码写内存）。
4. **翻转掩码执行 Else 分支**：
   - 计算 `mask_else = mask_active & (~cond)`；
   - 若 `vmovmskps(mask_else) != 0`，计算 `val_else = vaddps(vx, 1.0f)` 并 `val = vblendvps(val, val_else, mask_else)`。
5. **恢复外层活跃掩码** `mask_active`，继续后续指令。

<div class="callout algorithm" markdown="1">
**何时使用 ISPC 的 `cif`（Coherent `if`）关键字？**

当分支体很短（仅几条算术指令）时，插入 `vmovmskps` + 标量分支预测检查反而可能引入分支误预测惩罚；此时标准 `if` 直接无分支执行两条路径再 `vblendvps` 往往更快。而当分支体非常长且绝大多数情况下同一 Gang 的 8 个通道走向一致（空间相干性高，如 Mandelbrot 图像渲染中的相邻像素）时，使用 `cif` 显式指示编译器插入全 0 / 全 1 短路测试，可跳过未命中分支的整段昂贵计算。
</div>

---

## 四、Blocked vs. Interleaved 访存模式与 Cache Line 映射

Slides 39–40 对比了 `ispc_sinx`（交错分配）与 `ispc_sinx_v2`（分块分配）。在现代 x86 CPU 中，**L1 Data Cache 的缓存行（Cache Line）大小为 64 字节 = 16 个 `float`**，而单条 AVX2 向量寄存器为 **32 字节 = 8 个 `float`**。下面用精确的内存-缓存行映射图展示两种分配策略在首次循环迭代（`i = 0`）时究竟触发了怎样的硬件访存行为（设 $N = 1024$，`programCount = 8`，分块大小 `count = 128`，即通道间距为 $128 \times 4 = 512\text{ B} = 8$ 条 Cache Line）：

```text
内存布局（64B Cache Line = 16 floats）：
CL 0 : [ x[0]   x[1]   x[2]   x[3]   x[4]   x[5]   x[6]   x[7]  | x[8]  ... x[15]  ]
CL 8 : [ x[128] x[129] ...                                      | ...   ... x[143] ]
CL 16: [ x[256] x[257] ...                                      | ...   ... x[271] ]
  ...
CL 56: [ x[896] x[897] ...                                      | ...   ... x[911] ]

======================================================================================
模式 A：Interleaved（交错分配）  idx = i + programIndex   （i = 0 时）
======================================================================================
AVX2 Lane:   L0     L1     L2     L3     L4     L5     L6     L7
访问元素:    x[0]   x[1]   x[2]   x[3]   x[4]   x[5]   x[6]   x[7]
              \___________________ 全部落入同 1 条 CL 0 ___________________/
发射指令:    1 × vmovaps ymm0, [x + 0]    （仅 1 次 L1D 缓存访问，1 条微指令 uop！）
下轮迭代:    i=8 访问 x[8..15] -> 仍在已热加载的 CL 0 命中！空间局部性 100%！

======================================================================================
模式 B：Blocked（分块分配）      idx = programIndex * 128 + i   （i = 0 时）
======================================================================================
AVX2 Lane:   L0      L1      L2      L3      L4      L5      L6      L7
访问元素:   x[0]   x[128]  x[256]  x[384]  x[512]  x[640]  x[768]  x[896]
             |       |       |       |       |       |       |       |
所处缓存行: CL 0    CL 8   CL 16   CL 24   CL 32   CL 40   CL 48   CL 56
发射指令:   vgatherdps ymm0, [x + ymm_idx*4], ymm_mask
硬件代价:   同时横跨 8 条不同 Cache Line -> 需 8 次独立地址翻译/L1D Tag 查找与端口争用！
            更致命的是：当 count 为 2 的大次幂（如 stride = 4096 B）时，8 个通道会精确映射到
            同一个 L1D Cache Set，触发严重的组相联冲突缺失（Cache Set Conflict Thrashing）！
```

### 两种分配策略的系统级量化对比

| 性能维度 | Interleaved（交错分配，`idx = i + programIndex`） | Blocked（分块分配，`idx = programIndex * count + i`） |
| :--- | :--- | :--- |
| **编译器生成的 AVX2 指令** | `vmovaps` / `vmovups`（打包连续向量加载/存储） | `vgatherdps`（向量聚集加载）+ 标量化 8 路存储（AVX2 无原生 Scatter） |
| **单次向量访存触及的 Cache Line 数** | **1 条**（32 B 连续对齐） | 最多 **8 条**（每通道各自命中不同缓存行） |
| **L1D 端口占用与吞吐** | 1 个 Load uop，Skylake/Zen 每周期可发射 2 条 | 拆分为多条微指令（8 次标量加载合并），吞吐骤降 $4\times$–$8\times$ |
| **硬件预取器友好度** | 极高（单条线性顺序流，L1/L2 Stride Prefetcher 100% 命中） | 较差（同时激活 8 条并发访存流，易挤爆 L1D 预取追踪器表项） |
| **2 次幂步长冲突风险** | 无 | 极高（当 `count * 4` 为 4 KB 倍数时，8 路通道撞击同一 L1D Set） |

<div class="callout takeaway" markdown="1">
**体系结构黄金法则：核内 SIMD 用 Interleaved，核间多线程用 Blocked！**

不要把“Interleaved 永远比 Blocked 好”当成教条，必须看清楚并行发生在**哪一个硬件层级**：
- **在单个 CPU 核的 SIMD 通道之间（ISPC `gang`）**：所有通道共享同一套 L1D Cache，且硬件要求同一时钟周期发射的向量访存尽量连续 $\implies$ 必须使用 **Interleaved（交错）** 以生成 `vmovaps`！
- **在多个物理 CPU 核心之间（ISPC `task` / Pthreads）**：每个核心拥有独立的私有 L1D Cache，若不同核心交错写入相邻的 `float` 元素，多个核心会疯狂抢夺同一条 64 字节 Cache Line 的所有权，触发灾难性的**伪共享（False Sharing）**缓存一致性风暴（Lecture 6 & 14 详解）$\implies$ 跨核心必须使用 **Blocked（分块，且块边界尽量对齐 64B Cache Line）**！
</div>

---

## 五、ISPC `gang` vs. `task`：单核 SIMD 与多核线程的两级正交架构

Slide 51 点出了初学者最常踩的坑：**单纯写一个 `export void` ISPC 函数（即便用了 `foreach`），它永远只跑在 1 个 CPU 核心的 1 个线程上！** 要吃满现代多核 CPU 的全部算力，必须将 ISPC 的两级正交抽象组合使用：

```text
                       C++ 主线程调用 ispc_sinx_withtasks(...)
                                         │
                        launch[numTasks] sinx_task(...)
                 ┌───────────────────────┼───────────────────────┐
                 ▼                       ▼                       ▼
         ┌───────────────┐       ┌───────────────┐       ┌───────────────┐
         │  CPU Core 0   │       │  CPU Core 1   │  ...  │ CPU Core C-1  │  <-- Level 2:
         │  OS Thread 0  │       │  OS Thread 1  │       │ OS Thread C-1 │      ISPC task
         │  taskIndex=0  │       │  taskIndex=1  │       │ taskIndex=C-1 │      (多核多线程)
         │ ┌───────────┐ │       │ ┌───────────┐ │       │ ┌───────────┐ │
         │ │ ISPC Gang │ │       │ │ ISPC Gang │ │       │ │ ISPC Gang │ │  <-- Level 1:
         │ │ [0..7]    │ │       │ │ [0..7]    │ │       │ │ [0..7]    │ │      ISPC gang
         │ │ AVX2 SIMD │ │       │ │ AVX2 SIMD │ │       │ │ AVX2 SIMD │ │      (单核 SIMD)
         │ └───────────┘ │       │ └───────────┘ │       │ └───────────┘ │
         └───────────────┘       └───────────────┘       └───────────────┘
                 └───────────────────────┼───────────────────────┘
                                         ▼
                                       sync;  (等待所有 task 返回)
```

### `gang` 与 `task` 核心机制对比

| 特性 | ISPC `gang`（程序实例组） | ISPC `task`（任务） |
| :--- | :--- | :--- |
| **硬件映射层** | 单核单线程内的 **SIMD 向量通道**（AVX2 = 8 路，AVX-512 = 16 路） | 跨多物理核心的 **OS 线程池工作线程** |
| **内建标识关键字** | `programIndex`（`varying`）、`programCount`（`uniform`） | `taskIndex`（`uniform`）、`taskCount`（`uniform`） |
| **同步与通信代价** | 隐式锁步执行，跨通道通信为寄存器内指令（1–3 周期，零内存开销） | 异步独立执行，需要显式 `sync` 栅栏；跨任务通信经由共享内存/缓存一致性 |
| **推荐数据划分** | 任务内部用 `foreach`（**Interleaved** 连续向量访存） | 跨任务按大块切分（**Blocked** 避免 False Sharing，若负载不均则多发小 `task` 动态调度） |

### 生产级 `task` + `gang` 组合模板（Assignment 1 标准范式）

```c
task void sinx_task(uniform int N, uniform int terms,
                    uniform float* x, uniform float* result)
{
   // 1. 跨核采用 Blocked 切分：每个 task 负责一段连续大块 [start, end)
   uniform int span  = (N + taskCount - 1) / taskCount;
   uniform int start = taskIndex * span;
   uniform int end   = min(N, start + span);

   // 2. 核内采用 foreach（Interleaved）向量化：每步 8 个连续 float，发射 vmovups
   foreach (i = start ... end) {
      float value = x[i];
      float numer = x[i] * x[i] * x[i];
      uniform int denom = 6;
      uniform int sign = -1;
      for (uniform int j = 1; j <= terms; j++) {
         value += sign * numer / denom;
         numer *= x[i] * x[i];
         denom *= (2*j+2) * (2*j+3);
         sign *= -1;
      }
      result[i] = value;
   }
}

export void ispc_sinx_withtasks(uniform int N, uniform int terms,
                                uniform float* x, uniform float* result)
{
   uniform int numTasks = 8; // 可略多于物理核数以改善负载均衡
   launch[numTasks] sinx_task(N, terms, x, result);
   sync;                     // 屏障：确保全部 task 完成后再返回 C++
}
```

下面通过交互式模拟器直观验证 **多核数 $C$（`task`）$\times$ SIMD 宽度 $W$（`gang`）** 的联合并行度，并观察 Amdahl 定律下串行部分 $(1-p)$ 如何快速拉低并行效率：

<div data-widget="cs149-amdahl-simd"></div>

---

## 六、跨实例规约与树形归约追踪（`reduce_add` 与 `vec8product`）

### 6.1 两阶段局部规约：`sum_array` 为何几乎零通信开销？

观察 Slide 47 的 `sum_array`：

1. **第一阶段（循环内，零通信）**：每个 SIMD 通道在自己的寄存器槽位中累加私有 `varying float partial`。循环体每次迭代仅需 1 条 `vmovaps` + 1 条 `vaddps`，8 通道全程互不通信；
2. **第二阶段（循环外，单次水平规约）**：调用 `reduce_add(partial)`。ISPC 编译器并不需要像 Slide 47 的示意 C 代码那样把 `ymm` 存到栈内存 `tmp[8]` 再串行加，而是直接生成**寄存器内水平树形规约指令**（仅需 $\log_2 8 = 3$ 步，约 6–8 个时钟周期）：
   - `vextractf128 xmm1, ymm0, 1`（拆出高 128-bit 的 4 个 float）
   - `vaddps xmm0, xmm0, xmm1`（8 路变 4 路）
   - `vhaddps xmm0, xmm0, xmm0`（4 路变 2 路）
   - `vhaddps xmm0, xmm0, xmm0`（2 路变 1 路标量总和）

### 6.2 `vec8product` 的 $\log_2(8) = 3$ 步移位树追踪（Slide 53）

Slide 53 展示了低层级 SPMD 原语 `shift(val1, offset)`（将实例 $k + \text{offset}$ 的值向左移至实例 $k$）如何把 $O(W)$ 串行连乘压缩为 $O(\log_2 W)$ 步并行归约。逐步追踪 8 个通道的数据流：

```text
初始加载:      L0      L1      L2      L3      L4      L5      L6      L7
val1 =        [a0]    [a1]    [a2]    [a3]    [a4]    [a5]    [a6]    [a7]

Step 1: val2 = shift(val1, 1);   if (programIndex % 2 == 0) val1 *= val2;
活跃通道:      ✓       ×       ✓       ×       ✓       ×       ✓       ×
val1 =       [a0·a1]  (a1)   [a2·a3]  (a3)   [a4·a5]  (a5)   [a6·a7]  (a7)

Step 2: val2 = shift(val1, 2);   if (programIndex % 4 == 0) val1 *= val2;
活跃通道:      ✓       ×       ×       ×       ✓       ×       ×       ×
val1 =      [a0..a3]  ...     ...     ...   [a4..a7]  ...     ...     ...

Step 3: val2 = shift(val1, 4);   if (programIndex % 8 == 0) *result = val1 * val2;
活跃通道:      ✓       ×       ×       ×       ×       ×       ×       ×
*result =  [a0·a1·a2·a3·a4·a5·a6·a7]  (仅 L0 写入最终标量乘积)
```

注意随着规约层级加深，活跃 SIMD 通道数按 $4 \to 2 \to 1$ 衰减，这正是后续 Lecture 8（Data-Parallel Scan & Reduction）与 GPU Warp Shuffle（`__shfl_down_sync`）的直接先声！

---

## 七、深度推导与工程自测题

{% details 问题 1（带宽墙定量推导）：计算-访存平衡点与延迟隐藏所需最小线程数 %}
**题目**：沿用 Slide 17–20 的多线程核心模型——每周期可执行 1 条标量数学指令，LD/ST 与 ALU 可并行发射，内存带宽为 $8\text{ B/cycle}$，每次循环先执行 1 条 `load 64 bytes`，随后执行 $k$ 条存在串行依赖的标量 `add` 指令。假设主存访问端到端延迟为 $L_{\text{mem}} = 160\text{ cycles}$，且忽略发射/写回额外开销。

1. 要使该程序从**内存带宽受限**转变为**计算受限（ALU 达到 100% 满载）**，每个循环内至少需要多少条数学指令 $k_{\min}$？
2. 当 $k = k_{\min}$ 时，为了在单核上完全隐藏 $160\text{ cycles}$ 的主存延迟并维持稳态 100% ALU 利用率，处理器核内至少需要配置多少个硬件线程上下文（Execution Contexts）？

---

**完整解答**：

1. **求解平衡点 $k_{\min}$**：
   - 内存系统每交付 1 次 64 字节 Load 所需的数据传输时间为：
     $$
     t_{\text{mem}} = \frac{64\text{ B}}{8\text{ B/cycle}} = 8\text{ cycles}
     $$
   - 核心执行 $k$ 条标量 `add` 指令所需的 ALU 时间为：
     $$
     t_{\text{alu}} = \frac{k\text{ ops}}{1\text{ op/cycle}} = k\text{ cycles}
     $$
   - 当 $t_{\text{alu}} \ge t_{\text{mem}}$ 时，系统摆脱内存带宽瓶颈，达到 100% 计算利用率：
     $$
     k_{\min} = 8\text{ 条数学指令 / 每次 64 B 加载}
     $$
   - 换言之，该核心的机器平衡比恰好为 $8\text{ ops} / 64\text{ B} = 0.125\text{ ops/B}$。原题仅有 $k=2$，故 ALU 利用率被限制在 $2/8 = 25\%$。

2. **求解最小硬件线程数 $N_{\text{threads}}$**：
   - 当 $k = 8$ 时，单个线程每完成一轮迭代的完整周转时间（1 次长延迟 Load + 8 周期连续 ALU 执行）为：
     $$
     T_{\text{iter}} = L_{\text{mem}} + k = 160 + 8 = 168\text{ cycles}
     $$
   - 在单个线程等待 Load 返回的 $160$ 个周期内，其他线程必须接管 ALU，每轮消耗 $8$ 个 ALU 周期。要让 ALU 在这 $160$ 个空窗期内一刻不停歇，所需的额外线程数为 $\lceil 160 / 8 \rceil = 20$，加上当前正在等待的线程本身，总计：
     $$
     N_{\text{threads}} = \left\lceil \frac{L_{\text{mem}} + k}{k} \right\rceil = \left\lceil \frac{168}{8} \right\rceil = 21\text{ 个硬件线程}
     $$
   - **用 Little 定律交叉验证**：稳态下需要保持主存总线满载（吞吐率 $B = 1\text{ load / 8 cycles}$），在 $L_{\text{mem}} = 160\text{ cycles}$ 的等待期内必须维持 $160 / 8 = 20$ 个在途访存请求（即 20 个线程处于等待态），外加 1 个正在占用 ALU 执行 8 条 `add` 的运行态线程，合计精确等于 **21 个硬件线程**。
{% enddetails %}

{% details 问题 2（ISPC 编译降级追踪）：分支发散代价、`cif` 短路与 SIMD 通道效率 %}
**题目**：某 8-wide AVX2 ISPC `gang` 执行如下代码，其中 `funcA()` 耗时 10 周期、`funcB()` 耗时 20 周期（两者内部无额外分支，且假设掩码切换开销忽略不计）：

```c
foreach (i = 0 ... N) {
    if (x[i] < threshold)
        y[i] = funcA(x[i]);   // 10 cycles
    else
        y[i] = funcB(x[i]);   // 20 cycles
}
```

分别计算以下三种数据分布下，**1 次向量迭代（8 个元素）的实际耗时**以及**有效 SIMD 通道利用率**（定义为 $\frac{\text{所有通道有效计算总周期}}{\text{8} \times \text{实际耗时}}$），并对比“无短路标准掩码执行”与“带全 0/全 1 检测的 `cif` 短路执行”：
- **情况 (a)**：全部 8 个通道均满足 `x[i] < threshold`；
- **情况 (b)**：4 个通道走 `funcA`，4 个通道走 `funcB`；
- **情况 (c)**：仅 1 个通道走 `funcA`，其余 7 个通道走 `funcB`。

---

**完整解答**：

首先明确有效工作量（单通道若串行执行所需的总周期之和）：
- 情况 (a)：$W_{\text{useful}} = 8 \times 10 = 80\text{ lane-cycles}$；
- 情况 (b)：$W_{\text{useful}} = 4 \times 10 + 4 \times 20 = 120\text{ lane-cycles}$；
- 情况 (c)：$W_{\text{useful}} = 1 \times 10 + 7 \times 20 = 150\text{ lane-cycles}$。

1. **无短路标准掩码执行**（无论掩码是否全 0，两条路径的向量指令都会顺序执行再 blend）：
   - 任意情况下，1 次向量迭代耗时恒为 $10 + 20 = 30\text{ cycles}$（总硬件槽位 $8 \times 30 = 240\text{ lane-cycles}$）。
   - 情况 (a) 利用率：$80 / 240 = 33.3\%$；
   - 情况 (b) 利用率：$120 / 240 = 50.0\%$；
   - 情况 (c) 利用率：$150 / 240 = 62.5\%$。

2. **带全 0/全 1 短路检测的 `cif` 执行**（`vmovmskps` 检测到某分支掩码全 0 时直接跳过）：
   - **情况 (a)**：`mask_else == 0`，跳过 `funcB`！实际耗时仅 **$10\text{ cycles}$**，有效利用率达到 **$80 / (8 \times 10) = 100\%$**（相比无短路提速 $3\times$）！
   - **情况 (b)**：两条分支均有活跃通道，无法跳过，耗时仍为 **$30\text{ cycles}$**，利用率 **$50.0\%$**；
   - **情况 (c)**：尽管 7 个通道都走 `funcB`，但**只要有哪怕 1 个通道走 `funcA`**，整个 Gang 就必须付出 `funcA` 的全部 10 周期，随后再付出 `funcB` 的 20 周期！总耗时仍为 **$30\text{ cycles}$**，利用率 **$62.5\%$**。

**工程启示**：SIMD 分支发散具有显著的**“一票否决”效应**——只要 Gang 中有 1 个离群元素走向另一分支，整个 8 路向量就要承担两条路径的耗时之和。因此提升 SIMD 效率的关键是让相邻数据（同一 Gang 内的元素）具有高度控制流相干性（例如先按条件重排/分桶数据，或保持空间局部性）。
{% enddetails %}

{% details 问题 3（多核 + SIMD 混合优化）：为何“核间 Blocked + 核内 Interleaved”是唯一最优解？ %}
**题目**：在一台 4 核 x86 CPU（每核配备 8-wide AVX2 与 64 字节私有 L1D Cache Line）上，使用 ISPC `task` + `gang` 并行处理长度为 $N = 1024$ 的 `float` 数组写操作 `y[i] = compute(x[i])`。对比以下两种映射方案在 **L1D 伪共享（False Sharing）** 与 **AVX2 访存指令选择** 上的表现：
- **方案 X（双层都用 Interleaved）**：`taskIndex` 按步长 4 交错领取元素（如 Core 0 处理 `0, 4, 8, ...`），或按 8 元素向量块轮转交错分配（Core 0 处理 `0..7, 32..39, ...`，Core 1 处理 `8..15, 40..47, ...`）；
- **方案 Y（核间 Blocked + 核内 Interleaved）**：4 个 `task` 按连续分块切分（Core 0 处理 `0..255`，Core 1 处理 `256..511`，Core 2 处理 `512..767`，Core 3 处理 `768..1023`），每个 `task` 内部用 `foreach`（交错分配给 8 条 AVX2 通道）。

---

**完整解答**：

1. **分析方案 X（跨核交错）的硬件灾难**：
   - 若按元素级跨核交错（Core 0 写 `y[0], y[4], ...`）：
     - 一方面，单核内 SIMD 通道访问的地址不连续（步长为 4 个 float），无法使用 `vmovaps`，被迫退化为 `vgatherdps` 与标量化存储；
     - 另一方面，同一条 64 字节 Cache Line（含 16 个 `float`）同时被全部 4 个核心写入，触发剧烈的 **4 核 False Sharing 缓存行乒乓效应**！
   - 即使改为“按 8 个 float（32 字节）为单位跨核交错”（Core 0 写 `y[0..7]`，Core 1 写 `y[8..15]`）：
     - 虽然单核内恢复了 `vmovaps`，但别忘了 **1 条 Cache Line = 64 字节 = 16 个 `float`**！`y[0..7]` 与 `y[8..15]` 恰好位于**同一条 64 字节 Cache Line 的前半段与后半段**！Core 0 与 Core 1 仍会持续争抢同一条缓存行的独占写权限（MESI 的 `M` 状态），导致每一次向量写入都可能触发跨核缓存失效！

2. **分析方案 Y（核间 Blocked + 核内 Interleaved）的双重最优性**：
   - **核间零 False Sharing**：每个 `task` 负责 $256\text{ floats} = 1024\text{ bytes} = 16$ 条完整的 64 字节 Cache Line，且起始地址（若数组按 64 B 对齐）严格对齐 Cache Line 边界。4 个核心写入的缓存行集合**完全互斥**，零缓存一致性流量！
   - **核内全 `vmovaps` 满速向量化**：在每个 `task` 内部的 `foreach (i = start ... end)` 中，8 个 AVX2 通道按步长 1 交错遍历连续的 256 个元素，每个核心仅需 $256 / 8 = 32$ 条 `vmovaps` 加载指令与 $32$ 条 `vmovaps` 存储指令（0 条 `vgatherdps`），L1D 硬件预取器 100% 命中！

**总结公式**：在多核 + SIMD 平台上做 1D 数据划分时，分块粒度（跨核 chunk size）至少必须是 $\text{LCM}(\text{CacheLineSize}, \text{SIMDWidth}) = 64\text{ B}$（工程中通常取数 KB 以摊销任务调度开销），而块内由 `foreach` 自动做单位步长的 Interleaved SIMD 映射。
{% enddetails %}
