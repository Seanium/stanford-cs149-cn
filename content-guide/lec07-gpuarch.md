本精学版围绕 **Stanford CS149 Lecture 07（GPU Architecture & CUDA Programming）** 展开全栈硬件微架构与 CUDA 性能工程深度拆解。与完整译本不同，本指南直接深入芯片微架构底层机制：系统推导 **NVIDIA SM 四维资源约束与占用率（Occupancy）精确公式**、**Warp SIMT 分支发散与硬件执行掩码栈**、**Global Memory 合并访存（32B/128B Sector）与 Shared Memory 32-Bank 冲突的严格数理证明（$\gcd(s,32)$ 与 `+1` Padding）**，并配套 NVIDIA V100 SM 完整 ASCII 硬件框图及三道工业级 CUDA 调优精解习题。

## 一、定位与全局图谱：吞吐优先架构与并行抽象映射

在 CS149 课程体系中，第 1–6 讲构建了多核 CPU、SIMD 向量化（ISPC）与 Cache 局部性优化的思维底座，而第 7 讲实现了从 **延迟优先（Latency-Oriented）CPU** 到 **吞吐优先（Throughput-Oriented）GPU** 的硬件范式跃迁。

| 架构设计维度 | 现代多核 CPU（延迟优先） | 现代 GPU，以 NVIDIA V100 为例（吞吐优先） |
| :--- | :--- | :--- |
| **晶体管面积主投向** | 深乱序执行窗口（ROB/RS）、庞大分支预测器、多级大容量缓存（L1/L2/L3） | 大规模 SIMD ALU 阵列（5,120 FP32 ALUs）、巨量片上寄存器文件（$80 \times 256\text{ KB} = 20\text{ MB}$） |
| **延迟隐藏手段** | 硬件预取 + 乱序执行（ILP）+ 大容量 Cache 降低平均访存时间（AMAT） | **零开销硬件多线程（Warp 交错切换）**：单芯片驻留高达 5,120 Warps（163,840 线程） |
| **上下文切换开销** | 操作系统线程切换数千周期（需保存/恢复寄存器至内存栈） | **单周期零开销切换**：所有活跃 Warp 的寄存器常驻片上 Register File，仅切换指针 |
| **内存系统瓶颈** | DDR4/DDR5 低延迟通道，带宽 $\sim 50\text{–}200\text{ GB/s}$ | HBM2 4096-bit 超宽位宽，峰值带宽 **$900\text{ GB/s}$**（H100 已达 $3.35\text{ TB/s}$） |

### 1.1 为何计算模式（Compute Mode）成为分水岭

2007 年前，GPU 硬件仅暴露图形渲染管线，科学计算不得不通过渲染覆盖全屏的两个三角形将片元着色器“伪装”为数组映射计算。

![Slide 22：2007 年前 GPU 仅提供固定图形管线接口，所有通用计算被迫伪装为顶点流并经过光栅化与片元着色器才能输出到帧缓冲](/assets/images/gpuarch_s22.png)

2007 年 NVIDIA Tesla 架构引入的 **Compute Mode（计算模式）** 与 **CUDA** 彻底移除了光栅化、顶点装配等图形前后端强制路径，直接开放 `launch(kernel, gridDim, blockDim)` 接口，保持极低的**抽象距离（Low Abstraction Distance）**——软件抽象直接映射到物理硬件的 SM、片上 SRAM 与寄存器切分机制。

### 1.2 精准回答本讲核心反思题：CUDA 究竟属于哪种并行模型？

| 编程抽象层级 | 对应的并行编程模型 | 硬件映射与并发语义 | 与 CPU 模型（ISPC / pthreads）类比 |
| :--- | :--- | :--- | :--- |
| **Host $\leftrightarrow$ Device** | **消息传递 / 分布式地址空间** | 独立物理内存，需显式 `cudaMemcpy`（PCIe/NVLink） | 类似分布式节点间的显式 Send/Recv |
| **Grid（跨 Thread Block）** | **数据并行（机器无关任务池）** | 硬件 Block Scheduler 动态派发至任意 SM，**无顺序保证** | 类比 **ISPC `launch` Tasks**（可按任意顺序调度） |
| **Block（块内线程间）** | **SPMD 共享地址空间** | 同一 Block 强制驻留**同一 SM**，物理并发运行，共享片上 SRAM，支持 `__syncthreads()` | 类比 **POSIX pthreads 共享内存协作**（但上下文极轻量） |
| **Warp（硬件 32 线程组）** | **动态 SIMT（隐式 SIMD 聚合）** | 标量指令流由硬件动态聚合到 16/32 宽向量 ALU | 性能特征类比 **ISPC Gang**，但 CUDA 在编译期不生成显式向量指令 |

<div class="callout" markdown="1">
**核心架构认知**：不要把 CUDA 线程等同于操作系统线程（pthread）。启动 `1,048,576` 个 CUDA 线程（8,192 个 Block）不会创建 100 万个内存栈与 TCB；硬件只为**当前实际驻留在各 SM 上的活跃 Block** 分配寄存器文件槽位与片上 Shared Memory，其余 Block 仅以极简计数器（`NEXT` / `TOTAL`）排队等待调度。
</div>

---

## 二、NVIDIA V100 SM 微架构深度拆解（ASCII 硬件框图）

理解一切 CUDA 性能优化的前提，是在脑中建立精确的 SM 硬件拓扑图。以下为单个 **NVIDIA Volta V100 Streaming Multiprocessor（SM）** 的完整片上微架构框图：

```text
+======================================================================================+
|                    NVIDIA V100 SM (全芯片共 80 个 SM @ 1.245 GHz)                     |
|     总寄存器: 256 KB (65,536 x 32-bit) | 最大并发: 64 Warps (2,048 Threads) / SM      |
+======================================================================================+
|                                                                                      |
|  +--------------------+  +--------------------+  +--------------------+  +---------+ |
|  |   Sub-core 0       |  |   Sub-core 1       |  |   Sub-core 2       |  |Sub-core3| |
|  |  (Processing Blk)  |  |  (Processing Blk)  |  |  (Processing Blk)  |  |  (同左)  | |
|  +--------------------+  +--------------------+  +--------------------+  +---------+ |
|  | [Warp Scheduler]   |  | [Warp Scheduler]   |  | [Warp Scheduler]   |  |   ...   | |
|  |  管理最多 16 Warps  |  |  管理最多 16 Warps  |  |  管理最多 16 Warps  |  | 16 Warps| |
|  | [Dispatch Unit]    |  | [Dispatch Unit]    |  | [Dispatch Unit]    |  |         | |
|  +--------------------+  +--------------------+  +--------------------+  +---------+ |
|  | Register File 64KB |  | Register File 64KB |  | Register File 64KB |  | RF 64KB | |
|  | (16,384 x 32-bit)  |  | (16,384 x 32-bit)  |  | (16,384 x 32-bit)  |  |         | |
|  | Warp 0,4,8...60    |  | Warp 1,5,9...61    |  | Warp 2,6,10...62   |  | 3,7..63 | |
|  +--------------------+  +--------------------+  +--------------------+  +---------+ |
|  | 16x FP32 (2 cyc/W) |  | 16x FP32 (2 cyc/W) |  | 16x FP32 (2 cyc/W) |  | 16 FP32 | |
|  | 16x INT32(2 cyc/W) |  | 16x INT32(2 cyc/W) |  | 16x INT32(2 cyc/W) |  | 16 INT32| |
|  |  8x FP64 (4 cyc/W) |  |  8x FP64 (4 cyc/W) |  |  8x FP64 (4 cyc/W) |  |  8 FP64 | |
|  |  2x Tensor Cores   |  |  2x Tensor Cores   |  |  2x Tensor Cores   |  | 2 TC    | |
|  |  8x LD/ST Units    |  |  8x LD/ST Units    |  |  8x LD/ST Units    |  | 8 LD/ST | |
|  +---------+----------+  +---------+----------+  +---------+----------+  +----+----+ |
|            |                       |                       |                  |      |
|            +-----------------------+-----------+-----------+------------------+      |
|                                                |  Crossbar / 32-Bank Interconnect    |
|  +---------------------------------------------v----------------------------------+  |
|  |      128 KB 统一片上 SRAM：可配置切分为 Shared Memory (最高 96 KB) + L1 Cache    |  |
|  |      [Bank 0] [Bank 1] [Bank 2] ... [Bank 30] [Bank 31]  (每 Bank 宽 4 Bytes)   |  |
|  +---------------------------------------------+----------------------------------+  |
+================================================|=====================================+
                                                 v  片上网络 (NoC)
                          +--------------------------------------------+
                          |        6 MB 统一 L2 Cache (80 SM 共享)      |
                          +----------------------+---------------------+
                                                 v  4096-bit HBM2 控制器
                          +--------------------------------------------+
                          |       16 GB HBM2 显存 @ 900 GB/s 峰值带宽   |
                          +--------------------------------------------+
```

### 2.1 子核发射节拍与 Little's Law 延迟隐藏推导

在单个 V100 Sub-core 中，FP32 ALU 物理宽度为 **16**，而一个 Warp 的逻辑宽度为 **32**：
- 一条 32 宽的 FP32 FMA 指令需要占据这 16 个 FP32 ALU 连续执行 **2 个时钟周期**（Cycle $t$ 执行 Lane 0–15，Cycle $t+1$ 执行 Lane 16–31）。
- 由于 INT32 ALU（16 个）与 FP32 ALU 拥有独立的数据通路，如果指令流中交替出现独立的 FP32 与 INT32 指令（如地址偏移计算与浮点乘加），子核可以在每个周期向不同功能单元交错发射，实现算术与地址计算的双发射重叠。
- **隐藏计算流水线延迟所需 Warp 数**：若 FP32 FMA 流水线延迟 $L_{\text{FMA}} = 4\text{ cycles}$，且每条 Warp 指令占 2 个发射周期，则单个 Sub-core 仅需：
  $$W_{\text{hide,FMA}} = \left\lceil \frac{L_{\text{FMA}}}{2\text{ cyc/instr}} \right\rceil = 2\text{ Warps}$$
  即可掩盖算术延迟（若单线程本身存在指令级并行 ILP，需求更低）。
- **隐藏片外 HBM 访存延迟所需字节数（Little's Law）**：假设 HBM2 延迟 $L_{\text{DRAM}} \approx 400\text{ ns}$，全芯片带宽 $B = 900\text{ GB/s}$，为打满显存总线，全芯片必须同时维持在途（In-Flight）访存数据量：
  $$\text{In-Flight Bytes} = B \times L_{\text{DRAM}} = 900\text{ GB/s} \times 400 \times 10^{-9}\text{ s} = 360\text{ KB}$$
  平摊到 80 个 SM 上，每个 SM 必须维持 $360\text{ KB} / 80 = 4.5\text{ KB}$ 的并发在途访存请求；若每个线程在途发射一条 4 字节（`float`）请求，每个 SM 至少需要 $4{,}500 / 4 = 1{,}125$ 个活跃线程（约 **36 个并发 Warp/SM**）才能在无 ILP 情况下彻底隐藏 DRAM 延迟！这正是高 **Occupancy（占用率）** 对访存密集型（Memory-Bound）核函数至关重要的物理根源。

---

## 三、Warp SIMT 执行模型、分支发散与硬件执行掩码栈

CUDA 线程在软件视角拥有独立的控制流，但在硬件执行层以 32 线程为粒度捆绑为 **Warp** 共享同一条取指/译码通道。

![Slide 54：SIMT 分支发散硬件示意图——当线程 6 位于独立分支 add r4, r1, r2 而其余线程位于 mul r1, r0, r0 时，SIMD 向量单元只能通过硬件执行掩码将 ALU 6 屏蔽（masked off）](/assets/images/gpuarch_s54.png)

### 3.1 经典 SIMT 执行掩码栈（Reconvergence Stack）工作机制

在 Pascal 及更早架构（以及 Volta+ 未显式使用独立调度重同步时的核心概念模型）中，硬件为每个 Warp 维护一个 **SIMT 执行栈**，栈中每个条目包含三元组 $\langle \text{ReconvPC},\; \text{NextPC},\; \text{ActiveMask} \rangle$。

假设一个 8-lane 微型 Warp（便于书写，真实 GPU 为 32-bit 掩码）执行如下嵌套分支：

```cpp
// 指令地址 PC0: 全部线程活跃，ActiveMask = 1111_1111
if (threadIdx.x < 4) {      // PC1 (Branch A): T0-T3 取 true，T4-T7 取 false
    A();                    // PC2
    if (threadIdx.x < 2) {  // PC3 (Branch B): T0-T1 取 true，T2-T3 取 false
        B1();               // PC4
    } else {
        B2();               // PC5
    }
    // Reconv_B = PC6
} else {
    C();                    // PC7
}
// Reconv_A = PC8
D();                        // PC8: 全部重新汇聚
```

硬件栈状态逐拍演进如下：

| 执行阶段 | 当前执行 PC | 当前 ActiveMask | 硬件栈内容（栈顶 $\rightarrow$ 栈底） | 有效 ALU 利用率 |
| :--- | :--- | :--- | :--- | :--- |
| 1. 进入外层 `if` | `PC1` | `1111_1111` | `[(Reconv: PC8, Mask: 1111_1111)]` | $8/8 = 100\%$ |
| 2. 发生外层发散，压栈两分支 | `PC2` (`A`) | `1111_0000` | `[(PC8, PC2, 1111_0000), (PC8, PC7, 0000_1111), (PC8, 1111_1111)]` | $4/8 = 50\%$ |
| 3. 进入内层 `if` 再发散 | `PC4` (`B1`) | `1100_0000` | `[(PC6, PC4, 1100_0000), (PC6, PC5, 0011_0000), (PC8, PC7, 0000_1111), ...]` | $2/8 = 25\%$ |
| 4. `B1` 到达 `PC6`，弹出栈顶 | `PC5` (`B2`) | `0011_0000` | `[(PC6, PC5, 0011_0000), (PC8, PC7, 0000_1111), ...]` | $2/8 = 25\%$ |
| 5. `B2` 到达 `PC6`，内层汇聚后到 `PC8` | `PC7` (`C`) | `0000_1111` | `[(PC8, PC7, 0000_1111), (PC8, 1111_1111)]` | $4/8 = 50\%$ |
| 6. `C` 到达 `PC8`，外层全部汇聚 | `PC8` (`D`) | `1111_1111` | `[]` | $8/8 = 100\%$ |

若一个 Warp 中有 $K$ 条互斥的发散执行路径，各路径耗时分别为 $T_1, T_2, \dots, T_K$，则该 Warp 的总耗时为串行累加：

$$T_{\text{warp}} = \sum_{k=1}^{K} T_k$$

在最坏情况下（32 个线程走向 32 条不同分支，或某一个线程执行极长循环而其余 31 个线程提前结束），Warp 的有效吞吐将暴跌至峰值的 **$1/32 = 3.125\%$**。

### 3.2 Volta（V100）及之后架构的独立线程调度（ITS）

从 NVIDIA Volta（V100）开始，硬件取消了全 Warp 共享单一 PC 的限制，为**每个线程维护独立的 PC 与调用栈**（Independent Thread Scheduling，ITS）：
- 同一 Warp 内处于不同分支的线程可以被硬件调度器**细粒度交错执行**，不再必须等到一个分支彻底结束才切到另一个分支（避免同一 Warp 内基于自旋锁的死锁）。
- **性能铁律不变**：在任一时钟周期内，子核依然只能向 16/32 宽 SIMD ALU 发射**一条指令**，只能合并执行当前 PC 相同的那部分活跃线程；因此分支发散造成的 ALU 掩码浪费与总吞吐下降依然完全存在！若需要强制重聚以最大化 SIMT 效率或进行 Warp Shuffle，需显式调用 `__syncwarp(mask)`。

---

## 四、SM 资源约束与占用率（Occupancy）精确数学推导

**占用率（Theoretical Occupancy）**定义为单个 SM 上实际并发驻留的活跃 Warp 数与该 SM 硬件支持的最大 Warp 数之比：

$$\text{Occupancy} = \frac{B_{\text{active}} \cdot W_{\text{blk}}}{W_{\max}}$$

其中 $W_{\text{blk}} = \left\lceil \frac{T_{\text{blk}}}{32} \right\rceil$ 为单个线程块包含的 Warp 数（$T_{\text{blk}}$ 为每块线程数），$W_{\max}$ 为 SM 硬件最大 Warp 容量（V100 上 $W_{\max} = 64$）。

### 4.1 四维硬件瓶颈精确公式

硬件线程块调度器在决定单个 SM 最多能同时驻留多少个线程块 $B_{\text{active}}$ 时，必须**同时满足四项硬性物理约束**：

$$B_{\text{active}} = \min\!\left(\; B_{\text{hw\_cap}},\;\; \left\lfloor \frac{W_{\max}}{W_{\text{blk}}} \right\rfloor,\;\; \left\lfloor \frac{R_{\text{SM}}}{R_{\text{blk}}} \right\rfloor,\;\; \left\lfloor \frac{S_{\text{SM}}}{S_{\text{blk}}} \right\rfloor \;\right)$$

每一项的硬件物理含义与对齐粒度（以 NVIDIA V100 Compute Capability 7.0 为例）如下：

| 约束维度 | 数学表达式 | V100（CC 7.0）硬件上限与真实分配粒度 |
| :--- | :--- | :--- |
| **1. 硬件块槽位上限** | $B_{\text{hw\_cap}}$ | 每个 SM 最多驻留 **$32$ 个 Thread Block**（即使块极小也不能超过 32 块） |
| **2. 最大 Warp/线程数** | $\left\lfloor \dfrac{W_{\max}}{W_{\text{blk}}} \right\rfloor$ | $W_{\max} = 64\text{ Warps/SM}$（$2{,}048\text{ Threads/SM}$）；单块上限 $T_{\text{blk}} \le 1{,}024$（32 Warps） |
| **3. 寄存器文件容量** | $\left\lfloor \dfrac{R_{\text{SM}}}{R_{\text{blk}}} \right\rfloor$ | $R_{\text{SM}} = 65{,}536$ 个 32-bit 寄存器（256 KB）；按 Sub-core 分区（每子核 16,384 regs），**寄存器按 256 个/Warp 向上对齐**：<br>$R_{\text{warp}} = \text{ceil\_to}(32 \cdot r_{\text{thread}},\; 256)$，且 $R_{\text{blk}} = W_{\text{blk}} \cdot R_{\text{warp}}$（更精确需按每子核槽位整除约束） |
| **4. 共享内存容量** | $\left\lfloor \dfrac{S_{\text{SM}}}{S_{\text{blk}}} \right\rfloor$ | V100 统一 128 KB SRAM 中 Shared Memory 可配上限 $S_{\text{SM}} \in \{0, 8, 16, 32, 64, 96\}\text{ KB}$；单块分配按 **256 字节向上对齐**：$S_{\text{blk}} = \text{ceil\_to}(s_{\text{raw}},\; 256\text{ B})$ |

### 4.2 直接对照讲义双核模型演练（Slides 58 & 65）

将上述通用公式套用到讲义中的微型双核 GPU（$W_{\max} = 12$ Warps 即 384 线程，$S_{\text{SM}} = 1.5\text{ KB} = 1{,}536\text{ B}$）运行 `convolve`（$T_{\text{blk}} = 128 \Rightarrow W_{\text{blk}} = 4$，$S_{\text{blk}} = 520\text{ B}$）：

- 线程数上限：$\lfloor 12 / 4 \rfloor = 3\text{ blocks/core}$；
- 共享内存上限：$\lfloor 1536 / 520 \rfloor = 2\text{ blocks/core}$（$3 \times 520 = 1560 > 1536$）；
- 最终驻留块数：$B_{\text{active}} = \min(3, 2) = \mathbf{2\text{ blocks/core}}$；
- 占用率：$\text{Occupancy} = \dfrac{2 \times 4}{12} = \mathbf{66.7\%}$，整整 $1/3$ 的线程上下文槽位（128 个线程）因 Shared Memory 瓶颈而闲置！

![Slide 58：调度初始阶段——Core 0 分配第一个线程块 Block 0（占 128 线程上下文与 520 B 共享内存），调度器 NEXT 指针前移](/assets/images/gpuarch_s58.png)

![Slide 65：稳态执行阶段——由于 3×520 B > 1.5 KB 导致每核上限锁定为 2 个 Block，当 Core 0 上原有块退出后，Block 4 与 Block 5 立即补位复用 0–255 槽位，而 256–383 槽位始终空置](/assets/images/gpuarch_s65.png)

<div class="callout" markdown="1">
**工程反直觉陷阱：100% Occupancy 并不总是性能最优！**
当使用编译选项 `-maxrregcount=32` 强行压低单线程寄存器数以换取 100% Occupancy 时，多余的局部变量会被编译器**溢出（Register Spilling）**到片外 Local Memory（实际位于 L1/L2/DRAM），导致访存流量激增、性能断崖式下跌。在算力密集型（Compute-Bound，如 GEMM）核函数中，保持 $50\%\text{–}62.5\%$ Occupancy 同时每线程持有充足寄存器做大尺寸 Register Tiling（提高 ILP 与数据复用率），往往远快于 100% Occupancy！
</div>

---

## 五、GPU 内存层次极限优化：Global 合并访存与 Shared 32-Bank 冲突

写对 CUDA 只是起点；写出逼近 $900\text{ GB/s}$ 显存峰值带宽的 CUDA，核心在于驾驭两级最关键的内存物理机制：**片外 Global Memory 合并访存（Coalescing）** 与 **片上 Shared Memory 32-Bank 并发访问**。

### 5.1 Global Memory 合并访存（32B Sector 与 128B Cache Line）

现代 NVIDIA GPU（Volta/Ampere/Hopper）的 L1/L2 缓存行大小为 **128 字节（Cache Line）**，并细分为 4 个 **32 字节扇区（Sector）**（片外 DRAM 传输的最小事务粒度为 32B Sector）。

当一个 Warp 的 32 个线程同时执行一条 4 字节（`float`）全局内存加载指令 `ld.global.f32` 时，硬件内存控制单元（Load/Store Unit）会检查这 32 个地址落在多少个不同的 32B Sector 中：

- **理想合并访存（Stride = 1，对齐访问）**：
  线程 $t \in [0, 31]$ 访问 `addr(t) = base + 4 * t`（其中 `base % 128 == 0`）。
  32 个线程共读取 $32 \times 4 = 128\text{ B}$，恰好落入 **1 条 128B Cache Line（4 个连续 32B Sector）**。
  有效带宽利用率：
  $$\eta_{\text{bw}} = \frac{128\text{ B (useful)}}{4 \times 32\text{ B (transferred)}} = \mathbf{100\%}$$
- **非对齐访存（Unaligned，如 `base` 偏移 4 字节）**：
  128 字节跨越了第 1 条 Cache Line 的 4 个 Sector 和第 2 条 Cache Line 的第 1 个 Sector，共触发 **5 个 32B Sector**（160 B），带宽利用率降至 $128 / 160 = \mathbf{80\%}$。
- **跨步访存（Strided Access，如 AoS 结构体数组或列主序访问矩阵）**：
  假设线程 $t$ 访问 `addr(t) = base + 4 * stride * t`：
  - 若 `stride = 2`（8B 间隔）：32 个线程覆盖 256 B，触发 8 个 32B Sector，利用率降至 **$50\%$**；
  - 若 `stride >= 8`（$\ge 32\text{ B}$ 间隔）：每个线程落入互不相同的 32B Sector！整条 Warp 指令裂变为 **32 次独立 32B 内存事务**（总传输 $1{,}024\text{ B}$，仅 128 B 有效），有效显存带宽暴跌至峰值的 **$12.5\%$（$8\times$ 性能损失）**！

**工程铁律**：永远将 **结构体数组（AoS：`struct {float x,y,z;} pts[N]`）** 重构为 **数组结构体（SoA：`float x[N], y[N], z[N]`）**，并确保相邻的 `threadIdx.x` 映射到内存中连续地址（Unit-Stride）。

### 5.2 Shared Memory 32-Bank 冲突精确数理推导与 `+1` Padding 证明

片上 Shared Memory 的物理本质是一块超高带宽、极低延迟（约 20–30 cycles）的 SRAM，为了在单周期内同时服务一个 Warp 的 32 个线程，硬件将其物理切分为 **32 个独立存储体（Banks）**，每个 Bank 宽度为 **4 字节（32-bit Word）**，每周期每个 Bank 仅能响应 **1 个地址**的读写请求。

#### 1. 地址到 Bank 的映射公式
对于 4 字节数组元素 `s[i]`（字节偏移 `byte_addr = 4 * i`），其所在的 Bank 编号为：

$$\text{Bank}(i) = \left\lfloor \frac{\text{byte\_addr}}{4} \right\rfloor \bmod 32 = i \bmod 32$$

#### 2. 跨步访问（Stride $s$）冲突路数的严格数论定理
假设 Warp 内线程 $t \in \{0, 1, \dots, 31\}$ 同时访问 `s[base + s * t]`（所有线程访问不同的内存字）。多个线程落入同一 Bank 当且仅当它们的索引在模 32 下同余：

$$(\text{base} + s \cdot t_1) \equiv (\text{base} + s \cdot t_2) \pmod{32} \iff s \cdot (t_1 - t_2) \equiv 0 \pmod{32}$$

令 $d = \gcd(s, 32)$。上式等价于：

$$\frac{s}{d} \cdot (t_1 - t_2) \equiv 0 \pmod{\frac{32}{d}}$$

由于 $\gcd(s/d,\; 32/d) = 1$，必有 $\frac{32}{d} \mid (t_1 - t_2)$。在 $t \in [0, 31]$ 范围内，共有精确的 **$d$ 个不同线程**映射到同一个 Bank！

因此得出 **Shared Memory Bank Conflict 核心定理**：

$$\text{Conflict Ways}(s) = \gcd(s,\; 32)$$

- **$s$ 为任意奇数**（例如 $s = 1, 3, 5, \dots, 33$）：$\gcd(s, 32) = 1$ $\implies$ **零 Bank 冲突（1-way，单周期满吞吐）**！
- **$s = 2$**：$\gcd(2, 32) = 2$ $\implies$ **2-way Bank Conflict**（带宽减半，需 2 个周期串行化）。
- **$s \equiv 0 \pmod{32}$**（例如访问 $32 \times 32$ 矩阵的同一列，`s = 32`）：$\gcd(32, 32) = \mathbf{32}$ $\implies$ **灾难性的 32-way Bank Conflict**（32 个线程全部挤进同一个 Bank，Shared Memory 访存耗时暴涨 $32\times$！）。
- **唯一例外——硬件广播（Broadcast）**：如果多个线程访问的是**同一个 Bank 中的同一个 32-bit 字地址**（例如所有线程读取 `s[0]`），硬件单次读出后直接广播给所有线程，**零冲突**！

#### 3. 经典矩阵转置中的 `+1` Padding 消除冲突图解

考虑对 $32 \times 32$ 分块做 Shared Memory 矩阵转置：
- **未填充**：`__shared__ float tile[32][32];`
  按行写入 `tile[ty][tx]` 时相邻线程 `tx` 跨度 $s = 1$（无冲突）；但按列读出 `tile[tx][ty]` 时，同一 Warp 中相邻线程 `tx` 访问的地址线性索引为 `tx * 32 + ty`，跨度 **$s = 32$**，全部落在 `Bank(ty)`，爆发 **32-way 冲突**！
- **加入 `+1` Padding**：`__shared__ float tile[32][33];`
  此时按列读出 `tile[tx][ty]` 的线性索引变为 `tx * 33 + ty`，跨度 **$s = 33$**。因为 $\gcd(33, 32) = 1$（且 $33 \equiv 1 \pmod{32}$），每一行的起始 Bank 自动右移 1 位，32 个线程精准分散到全部 32 个不同 Bank，实现 **0-way 冲突**！

```text
无 Padding: float tile[32][32]              +1 Padding: float tile[32][33]
按列访问 tile[tx][0] (Stride = 32)          按列访问 tile[tx][0] (Stride = 33)
Row\Col   0      1      2   ...   31        Row\Col   0      1      2   ...   31   [Pad]
Row 0:  [B00]  [B01]  [B02] ... [B31]       Row 0:  [B00]  [B01]  [B02] ... [B31]  [B00]
Row 1:  [B00]  [B01]  [B02] ... [B31]       Row 1:  [B01]  [B02]  [B03] ... [B00]  [B01]
Row 2:  [B00]  [B01]  [B02] ... [B31]       Row 2:  [B02]  [B03]  [B04] ... [B01]  [B02]
  ...     |                                   ...     |
Row 31: [B00]  [B01]  [B02] ... [B31]       Row 31: [B31]  [B00]  [B01] ... [B30]  [B31]
          ^                                           ^
  全部 32 线程撞击 B00 -> 32-way 串行化！     32 线程均匀分布 B00..B31 -> 0 冲突满速！
```

---

## 六、并发语义边界与致命死锁防坑清单

在编写生产级 CUDA Kernel 时，以下三条并发边界是最高频的 Bug 源头：

1. **禁止将 `__syncthreads()` 置于块内存在分支发散的条件语句中**
   - 错误示范：`if (threadIdx.x < 64) { ... __syncthreads(); }`
   - 硬件机理：`__syncthreads()` 对应的硬件指令 `BAR.SYNC` 在 SM 内部通过硬件屏障计数器等待**当前线程块内的全部活跃 Warp** 到达该指令。若只有部分线程执行了 `if` 分支，其余线程直接跳过屏障并最终退出，屏障计数器永远无法达到 `blockDim`，触发硬件级**永久挂起（Hang / Deadlock）**。
   - 正确做法：确保所有线程都能到达同一个 `__syncthreads()`；分支保护只能写在屏障之前或之后。
2. **严禁手写跨 Block 的自旋等待（Spin-Wait）同步**
   - 如讲义 Slide 70 所示：GPU 硬件不保证所有 Block 同时驻留在 SM 上。若等待方 Block 占满了所有 SM 槽位，被等待方 Block 永远无法启动，必然死锁。
   - 合法跨 Block 同步方案只有两种：① **拆分两次 Kernel Launch**（利用 Kernel 边界的隐式全设备屏障，开销仅数微秒）；② 使用 CUDA 9+ 的 **Cooperative Groups Grid Sync（`cudaLaunchCooperativeKernel`）**，由运行时强制校验并保证全 Grid 物理并发驻留。
3. **跨 Block 原子操作仅在满足交换律/互斥语义时合法**
   - 直方图统计 `atomicAdd(&counts[A[i]], 1)` 合法，因为加法满足交换律与结合律，不依赖 Block 的调度顺序。但海量线程竞争全局内存中仅 10 个 `counts` 桶会导致严重的 L2 原子序列化拥塞——工业界标准优化是**两级私有化归约（Privatization）**：先在每块片上 Shared Memory 中开私有直方图累加，最后仅用 10 次全局 `atomicAdd` 合并回 Global Memory。

---

## 七、深度推导与工程实战自测（3 题全解）

{% details 自测题 1：V100 SM 四维资源约束与 Occupancy 精准调优推导 %}

**题目背景**：
在 NVIDIA V100 SM（CC 7.0）上运行一个科学计算核函数，硬件参数如下：
- 最大活跃线程块数：$B_{\text{hw\_cap}} = 32\text{ blocks/SM}$；
- 最大活跃 Warp 数：$W_{\max} = 64\text{ warps/SM}$（$2{,}048$ 线程）；
- 寄存器文件总量：$R_{\text{SM}} = 65{,}536$ 个 32-bit 寄存器（假设按 256 regs/warp 对齐，且暂不计子核余数碎片）；
- 已配置 Shared Memory 上限：$S_{\text{SM}} = 64\text{ KB} = 65{,}536\text{ Bytes}$（按 256 B/block 对齐）。

现编译报告显示该核函数配置为：`blockDim = 256`，每线程使用 $r_{\text{thread}} = 48$ 个寄存器，每块静态申请共享内存 $s_{\text{raw}} = 12{,}000\text{ Bytes}$。

**问题**：
1. 分别计算四个硬件维度的最大允许驻留块数，求出最终 $B_{\text{active}}$ 与理论 Occupancy，并指出首要瓶颈资源。
2. 若想将 Occupancy 提升至 **$\ge 75\%$**，应优先优化哪一项资源？优化到什么阈值即可达标？

---

**完整分步解答**：

**第 1 问：逐项计算四维资源上限**
1. **单块 Warp 数**：$W_{\text{blk}} = 256 / 32 = 8\text{ warps/block}$。
2. **硬件块槽位限制**：$B_1 = B_{\text{hw\_cap}} = 32$。
3. **最大 Warp 数限制**：
   $$B_2 = \left\lfloor \frac{64}{8} \right\rfloor = 8\text{ blocks/SM}$$
4. **寄存器文件限制**：
   - 每 Warp 原始寄存器需求：$32 \times 48 = 1{,}536$ 个寄存器；
   - 按 256 粒度向上对齐：$1{,}536 \bmod 256 = 0 \implies R_{\text{warp}} = 1{,}536$；
   - 每块寄存器需求：$R_{\text{blk}} = 8 \times 1{,}536 = 12{,}288$ 个寄存器；
   - 允许驻留块数：
     $$B_3 = \left\lfloor \frac{65{,}536}{12{,}288} \right\rfloor = 5\text{ blocks/SM}$$
   *(注：更精细的 Sub-core 分区校验：每个 Sub-core 有 $16{,}384$ 寄存器，每个 8-warp 块平均分摊 2 个 Warp/Sub-core，占 $2 \times 1{,}536 = 3{,}072$ 寄存器，$\lfloor 16{,}384 / 3{,}072 \rfloor = 5$，结果完全一致！)*
5. **共享内存限制**：
   - 将 $12{,}000\text{ B}$ 按 256 字节向上对齐：$\lceil 12{,}000 / 256 \rceil \times 256 = 47 \times 256 = 12{,}032\text{ B}$；
   - 允许驻留块数：
     $$B_4 = \left\lfloor \frac{65{,}536}{12{,}032} \right\rfloor = 5\text{ blocks/SM}$$
6. **综合结果**：
   $$B_{\text{active}} = \min(32,\; 8,\; 5,\; 5) = \mathbf{5\text{ blocks/SM}}$$
   $$\text{Occupancy} = \frac{5 \times 8}{64} = \frac{40}{64} = \mathbf{62.5\%}$$
   此时**寄存器与共享内存同时构成双重瓶颈（Dual Bottleneck）**，均卡在 5 个块！

**第 2 问：提升至 $\ge 75\%$ Occupancy 的联合优化策略**
- 要达到 $75\%$ Occupancy，需要活跃 Warp 数 $\ge 64 \times 0.75 = 48$ Warps，即至少 **$B_{\text{active}} = 48 / 8 = 6\text{ blocks/SM}$**。
- **单改一项无效**！必须同时突破寄存器和共享内存两道墙：
  - **寄存器阈值**：要容纳 6 块（48 Warps，每 Sub-core 12 Warps），单 Warp 寄存器上限为 $\lfloor 16{,}384 / 12 \rfloor = 1{,}365$，按 256 向下对齐为 $R_{\text{warp}} \le 1{,}280$，对应每线程寄存器需降至：
    $$r_{\text{thread}} \le \frac{1{,}280}{32} = \mathbf{40\text{ regs/thread}}$$
    （可通过缩短局部临时变量生命周期或编译指定 `-maxrregcount=40` 并检查无 Local Spilling 实现）。
  - **共享内存阈值**：方法 A（零代码修改，最优）——利用 V100 支持动态重配 unified SRAM 的特性，调用 `cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, ...)` 将 $S_{\text{SM}}$ 从 64 KB 调高至 **96 KB**（$98{,}304\text{ B}$），则 $B_4 = \lfloor 98{,}304 / 12{,}032 \rfloor = 8$，直接消除共享内存瓶颈；方法 B（若 $S_{\text{SM}}$ 锁定 64 KB）——需将对齐后单块共享内存压至 $\lfloor 65{,}536 / 6 \rfloor = 10{,}922\text{ B} \implies \le 10{,}752\text{ B}$。

{% enddetails %}

{% details 自测题 2：2D 矩阵转置——Global 合并访存 + Shared Memory 32-Way Bank 冲突与 +1 Padding 量化推导 %}

**题目背景**：
对 $4096 \times 4096$ 的单精度矩阵 `A` 执行转置 `B[x][y] = A[y][x]`（行主序存储，元素 4 字节）。对比以下三种 CUDA 实现（采用 $32 \times 32$ 线程块，`dim3 block(32, 32)`）：
- **方案 1（Naive 直接转置）**：每个线程读 `A[y * N + x]`，直接写 `B[x * N + y]`。
- **方案 2（Shared Tile 无 Padding）**：使用 `__shared__ float tile[32][32]`，合并读入后按列转置写出，保证全局读写均合并。
- **方案 3（Shared Tile +1 Padding）**：将共享数组改为 `__shared__ float tile[32][33]`。

**问题**：
1. 计算方案 1 中一个 Warp（固定 `threadIdx.y`，`threadIdx.x = 0..31`）读取 `A` 与写入 `B` 分别产生的 32B 全局内存事务数及有效写带宽利用率。
2. 给出方案 3 的完整 CUDA Kernel 代码，并对比方案 2 与方案 3 在 Shared Memory 读阶段的 Bank 冲突路数与延迟倍数。

---

**完整分步解答**：

**第 1 问：方案 1 的 Global Memory 事务分析**
- **读 `A[y * 4096 + x]`**：同一 Warp 中 `y` 相同、`x` 连续递增 1，地址跨度为 4 字节（Unit-Stride），32 个线程共读 128 B，恰好合并为 **$4$ 个 32B Sector**（1 条 128B Cache Line），有效读带宽利用率 **$100\%$**。
- **写 `B[x * 4096 + y]`**：同一 Warp 中 `x` 递增 1，写地址跨度为 $4096 \times 4 = 16{,}384\text{ B} \gg 32\text{ B}$！32 个线程的写入落在 32 个完全不同的 32B Sector 中，触发 **$32$ 次独立 32B 写事务**（共传输 $1{,}024\text{ B}$，仅 128 B 有效）。
- **有效写带宽利用率**：$128 / 1024 = \mathbf{12.5\%}$，导致整体转置吞吐严重受限于非合并写！

**第 2 问：方案 3 完整代码与 Shared Memory Bank 冲突对比**

```cpp
#define TILE_DIM 32

__global__ void transposeCoalescedNoBankConflict(const float* __restrict__ A,
                                                 float* __restrict__ B,
                                                 int N) {
    // 关键：列宽声明为 TILE_DIM + 1 = 33，彻底消除按列读时的 32-way Bank 冲突
    __shared__ float tile[TILE_DIM][TILE_DIM + 1];

    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;

    // 1. 合并读取 Global A（相邻 threadIdx.x 读连续地址）
    //    按行写入 Shared tile（跨度 1，0 Bank 冲突）
    if (x < N && y < N) {
        tile[threadIdx.y][threadIdx.x] = A[y * N + x];
    }

    __syncthreads(); // 等待整块 32x32 数据全部写入 Shared Memory

    // 2. 转置块坐标，但保持 threadIdx.x 沿着 B 的行方向连续写出！
    int out_x = blockIdx.y * TILE_DIM + threadIdx.x;
    int out_y = blockIdx.x * TILE_DIM + threadIdx.y;

    //    按列读取 Shared tile[threadIdx.x][threadIdx.y]：
    //    相邻 threadIdx.x 索引跨度 s = 33，gcd(33, 32) = 1 -> 0 Bank 冲突！
    //    合并写入 Global B（相邻 threadIdx.x 写连续地址 -> 100% Coalesced！）
    if (out_x < N && out_y < N) {
        B[out_y * N + out_x] = tile[threadIdx.x][threadIdx.y];
    }
}
```

- **方案 2（`tile[32][32]`）**：读 `tile[threadIdx.x][threadIdx.y]` 时相邻 `threadIdx.x` 线性索引步长 $s = 32$，$\gcd(32, 32) = \mathbf{32\text{-way Bank Conflict}}$，单条共享内存加载指令被硬件拆分为 32 次串行发射，Shared Memory 吞吐骤降 $32\times$。
- **方案 3（`tile[32][33]`）**：步长 $s = 33$，$\gcd(33, 32) = \mathbf{1\text{-way (Conflict-Free)}}$，且全局读与全局写均实现 $100\%$ 合并访存，实测可逼近 V100 HBM 有效双向带宽极限（$>750\text{ GB/s}$），而额外存储代价仅为每块多占 $32 \times 4 = 128\text{ B}$。

{% enddetails %}

{% details 自测题 3：1D 卷积（Version 1 vs Version 2）算术强度、HBM 流量与分支发散 Roofline 分析 %}

**题目背景**：
回顾讲义中 `N = 1024 * 1024`（$1\text{M}$ 元素）、`THREADS_PER_BLK = 128` 的 3 点一维均值卷积（`output[i] = (input[i] + input[i+1] + input[i+2]) / 3.f`），运行在 NVIDIA V100（FP32 峰值 $12.7\text{ TFLOP/s}$，HBM 峰值带宽 $900\text{ GB/s}$）上。

**问题**：
1. 计算该卷积算子的理论最低片外内存访问量与算术强度（Arithmetic Intensity，FLOPs/Byte），并在 V100 Roofline 模型上判断它是 Compute-Bound 还是 Memory-Bound。
2. 对比 Version 1（直接读 Global）与 Version 2（Shared Memory `support[130]`）在**假设无 L1/L2 缓存**时的片外全局读指令数缩减比，并分析若开启 V100 L1/L2 缓存后两者的真实差距会如何变化。
3. 在 Version 2 中，Halo 加载代码为 `if (threadIdx.x < 2) support[128 + threadIdx.x] = input[index + 128];`。请问该 `if` 语句导致了多少个 Warp 发生分支发散？对全局读合并访存会产生什么影响？

---

**完整分步解答**：

**第 1 问：Roofline 瓶颈定位**
- 每个输出元素执行 2 次浮点加法 + 1 次浮点乘法（编译器将 `/ 3.f` 优化为 `* 0.33333334f`），共 **$3\text{ FLOPs/element}$**。
- 每个输出元素至少需从片外 HBM 读入 1 个 `float`（4 B，忽略 2 个边界元素）并写出 1 个 `float`（4 B），理论最低片外通信量为 **$8\text{ Bytes/element}$**。
- **算术强度**：
  $$\text{AI} = \frac{3\text{ FLOPs}}{8\text{ Bytes}} = \mathbf{0.375\text{ FLOP/Byte}}$$
- **V100 脊点（Ridge Point）**：
  $$\text{AI}_{\text{ridge}} = \frac{12{,}700\text{ GFLOP/s}}{900\text{ GB/s}} \approx \mathbf{14.1\text{ FLOP/Byte}}$$
- 由于 $0.375 \ll 14.1$，该核函数属于**极度访存受限（Deeply Memory-Bound）**，理论最高算力受限于 $900\text{ GB/s} \times 0.375 = 337.5\text{ GFLOP/s}$（不到 FP32 峰值的 $2.7\%$），且理想执行时间下界为 $8\text{ MB} / (900\text{ GB/s}) \approx 8.9\ \mu\text{s}$。

**第 2 问：Version 1 vs Version 2 全局访存指令与缓存效应分析**
- **无缓存假设下**：每块 128 线程在 Version 1 发出 $3 \times 128 = 384$ 条全局 `ld.global` 指令，在 Version 2 仅发出 $128 + 2 = 130$ 条全局 `ld.global` 指令，指令数缩减比达 $384 / 130 \approx \mathbf{2.95\times}$。
- **真实 V100（带 L1/L2 缓存）下**：Version 1 虽然发出了 3 倍的全局 load 指令，但同一线程块访问的 130 个连续 `float`（520 B）在第一次加载后大多命中片上 L1 Cache，因此片外 HBM 流量同样接近 1 次读取！不过 Version 2 仍有两大收益：① 当卷积核半径 $R$ 增大（例如 2D $7\times 7$ 卷积，重复复用达 $49\times$）时，Shared Memory 可完全避免 L1 Cache 容量颠簸与额外地址计算开销；② 在 Version 2 中，显式 `__shared__` 消除了 L1 Tag 查找开销，降低了 Load/Store 单元指令发射压力。

**第 3 问：Halo 分支发散与 Sector 合并效应分析**
- 一个 128 线程的块分为 4 个 Warp：Warp 0（`0..31`）、Warp 1（`32..63`）、Warp 2（`64..95`）、Warp 3（`96..127`）。
- 对于条件 `threadIdx.x < 2`：
  - **Warp 1、2、3**：全部 32 个线程条件均为 `false`，**完全不发散**，直接跳过该分支！
  - **仅 Warp 0** 发生分支发散：线程 0、1 活跃执行加载，线程 2–31 被掩码屏蔽（有效 ALU 利用率 $2/32 = 6.25\%$）。
- **访存合并影响**：线程 0 与线程 1 读取 `input[blockStart + 128]` 与 `input[blockStart + 129]`（共 8 字节），落在紧邻的 1 个 32B Sector 中（传输 32 B，仅 8 B 有效，该次 Halo 事务利用率为 $25\%$）。因为每个块仅额外消耗 1 个 32B Sector（相对主体 128 floats 的 16 个 32B Sector 仅增开销 $1/16 = 6.25\%$），且仅影响 1 个 Warp 的 1 条加载指令，整体性能代价极小。

{% enddetails %}
