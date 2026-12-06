在 Lecture 10 剖析了 AI 硬件为何必须走向专用化之后，**Lecture 11** 回答整个 AI 基础设施栈中最棘手的软件问题：**当底层硅片从标量/SIMT 核心演变为“巨型 2D 矩阵引擎 + 片上软件可控 SRAM + 异步 DMA 引擎”时，程序员究竟该如何编写能打满 90% 算力的内核？** 本篇交互精学版将深入拆解脉动阵列波前数学、ThunderKittens 在 H100 上的寄存器/SMEM 极限压榨、CUDA SIMT / Triton / ThunderKittens / NKI / RDU 五大抽象横评、双缓冲重叠条件 $T_{\text{DMA}} \le T_{\text{compute}}$ 的严格推导，并完整推演 **AWS Trainium2（CS149 Asst 4）** 在 $P=128$ 分区维约束下的 SBUF/PSUM 分块公式。

<div class="callout" markdown="1">
**本讲在 CS149 全课与工程栈中的核心定位**

- **承上（L07 / L10）**：解释为何传统 CUDA SIMT 线程级编程在 Hopper H100 / Blackwell B100 和 Trainium2 上遇到寄存器带宽墙与同步风暴（例如 FlashAttention-2 从 A100 迁往 H100 利用率从 70% 腰斩至 35%）。
- **启下（L12 / L13）**：单芯内部的显式异步重叠（DMA $\parallel$ Compute）与单芯外部的通信重叠（AllReduce $\parallel$ Weight Load $\parallel$ Compute）同源；而前端编程复杂度与编译器自动优化（Metapipelining / Triton / TVM）之间存在严格的“复杂度守恒”。
- **直通实验（Asst 4 Trainium2 & Asst 5 Kernels）**：本讲推导的分区维约束 $P \le 128$、自由维 DMA 摊销、PSUM 8-Bank 累加器上限以及 `affine_range` 双缓冲重叠，直接构成 CS149 Asst 4 编写高性能 NKI 向量加、转置与融合 Conv2D-MaxPool 内核的数学基石。
</div>

---

## 1. 范式跃迁的物理根源：硬件彩票、算术强度与脉动阵列数学

### 1.1 为什么稠密矩阵乘法统治了硬件与算法？（Hardware Lottery 数学解释）

![Hardware Lottery（硬件彩票）正反馈循环与 Sara Hooker 的定义：TPU 稠密矩阵乘法（OI ∝ n）推动 Transformer 架构设计并主导生态，反过来促使硬件进一步针对矩阵乘法专用化](/assets/images/proghardware_s25.png)

Slide 25 提出的“硬件彩票（Hardware Lottery）”并非偶然的文化现象，其背后是坚硬的**算术强度（Operational Intensity, OI）标度律**。考虑两个 $N \times N$ 的 BF16（每元素 $2\text{ B}$）稠密矩阵乘法 $C = A \cdot B$：

- 总浮点运算量（1 次 MAC 计为 2 FLOPs）：$\text{FLOPs} = 2 N^3$。
- 最小片外访存字节数（读入 $A, B$ 各一次，写出 $C$ 一次）：$\text{Bytes} = 3 \times 2 N^2 = 6 N^2\text{ B}$。
- 算术强度：
$$\text{OI}_{\text{GEMM}}(N) = \frac{2 N^3}{6 N^2} = \frac{N}{3} \propto N$$

因为算术强度随矩阵规模 $N$ **线性增长**，而芯片片上面积可以按 $O(P^2)$ 堆叠 $P \times P$ 个乘累加单元（PE），却只需在阵列边界提供 $O(P)$ 的片上 SRAM 带宽！这正是 Google TPU v1 将 **30% 芯片面积**直接倾注在 $256 \times 256$ 脉动阵列、控制逻辑近乎归零，却获得比通用 CPU 高 $20\times$ 以上能效的物理本质。

### 1.2 脉动阵列（Systolic Array）波前填充与利用率定量推导

以 Lecture 11 Slides 10–16 演示的**权重驻留（Weight-Stationary, WS）** $P \times P$ 脉动阵列为例：
- 权重矩阵 $W \in \mathbb{R}^{P \times P}$ 预装入 $P^2$ 个 PE 的本地寄存器中；
- 输入矩阵 $X \in \mathbb{R}^{P \times L}$（共 $L$ 个输入列向量，例如 Batch Size $\times$ Sequence Length）以倾斜波前（Skewed Wavefront）从左侧逐拍注入；
- 部分和自上而下逐拍累加，流入底部累加器阵列。

让我们精确计算总执行周期数与阵列利用率：
1. **首个完整输出产生延迟（Fill Latency）**：第 0 列输入 $x_{\cdot, 0}$ 从 $\text{PE}(0,0)$ 沿第 0 列下穿全部 $P$ 行需要 $P$ 拍；
2. **波前横跨全部列（Horizontal Skew）**：第 0 列输入水平传到最右列 $\text{PE}(0, P-1)$ 需要额外 $P - 1$ 拍，因此单个向量完全排空阵列（Drain）需 $2P - 1$ 拍；
3. **连续输入 $L$ 列的总周期数**（忽略权重预加载被双缓冲隐藏的时间）：
$$T_{\text{total}}(P, L) = (L - 1) + (2P - 1) = L + 2P - 2 \approx L + 2P - 1$$
4. **物理 PE 利用率（Hardware Utilization）**：总计完成 $P^2 L$ 次有效 MAC，而 $P^2$ 个 PE 在 $T_{\text{total}}$ 拍内的理论最大 MAC 数为 $P^2 (L + 2P - 1)$，因此：
$$U_{\text{systolic}}(P, L) = \frac{L}{L + 2P - 1}$$

代入实际硬件尺度立刻能看出设计规律：
- 当 $P = 128$（如 AWS Trainium2 Tensor Engine 或 TPU v2/v3 的 $128 \times 128$ MXU）：
  - 若每次仅送入单向量（$L = 1$，无批处理的 GEMV）：$U = \frac{1}{1 + 255} \approx 0.39\%$（阵列 99.6% 处于气泡空转！）；
  - 若送入 $L = 128$ 列：$U = \frac{128}{128 + 255} \approx 33.4\%$；
  - 若送入 $L = 512$ 列（正是 Trainium2 `gemm_moving_fmax = 512` 的单指令上限）：$U = \frac{512}{512 + 255} \approx 66.8\%$；
  - 若借助片上多组累加器连续流过 $L = 4096$ 列（对应 Slide 19–22 的 $8 \times 4096$ 示例）：$U = \frac{4096}{4096 + 255} \approx 94.1\%$！

这就是为何 Slide 16 特别强调“**必须配备多组累加器以容纳足够多的输出列**”，也是现代 AI 加速器把编程粒度强行拉升到 **Tile（二维分块）** 的直接硬件原因。

---

## 2. 从 SIMT 到 Tile 级显式编排：五大编程抽象深度横评

当 NVIDIA GPU 的 Tensor Core 算力占比从 50% 飙升至 **98%**（Slide 32），传统 SIMT 编程模型遭遇两重崩溃：
1. **寄存器文件带宽与容量瓶颈**：32 位标量寄存器文件既无法跟上 B100 Tensor Core 的吞吐需求（迫使 B100 引入独立 **TMEM**），又因为需要全 Warp 线程逐元素生成地址指令而消耗大量指令发射槽；
2. **异步编排失控**：H100 的 TMA（`cp.async.bulk.tensor`）+ `mbarrier` + 异步 `WGMMA` 与 B100 的单线程 `tcgen05.mma` 彻底打破了同步顺序执行假设。

为了驾驭这类高度异步的专用硅片，现代 AI 系统演化出五种截然不同的编程抽象。下表从系统架构的五个正交维度对它们进行精确对比：

| 对比维度 | **CUDA SIMT**（传统 GPU） | **OpenAI Triton**（Block DSL） | **ThunderKittens**（嵌入式 Tile DSL） | **AWS Trainium2 NKI**（显式 ISA DSL） | **SambaNova RDU**（Metapipelining） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **核心执行粒度** | 单线程 / 32 线程 Warp（标量指令流） | Program Block（2D/ND 张量块） | 128 线程 Warpgroup 上的 $16\times 16$ 基准 Tile | NeuronCore 级 2D Tile（分区维 $P \le 128$） | 空间展开的数据流图（PCU/PMU 阵列） |
| **片上存储模型** | 硬件管理 L1/L2 + 手动 SMEM + 线程私有寄存器 | 编译器自动管理 SMEM 与寄存器分配及 Swizzle | 显式类型化 `st_*`（SMEM）、`rt_*`（寄存器）、TMEM | 显式软件可控 **SBUF（24 MiB）** + **PSUM（2 MiB）**，无隐式数据缓存 | 分布式 **PMU（520 MB SRAM）**，每单元 0.5 MB |
| **片外/片上搬运机制** | 线程逐元素 `LDG/STG` 或 Warp 级 `LDGSTS` | 高层 `tl.load`/`tl.store`（编译器降级为向量拷贝/TMA） | 单线程发起显式 `tma::load_async`（硬件绕过 L1/Regs） | 显式 `nisa.dma_copy(src, dst)`（HBM $\leftrightarrow$ SBUF 专用 DMA 引擎） | 硬件 **AGCU** 自动生成地址与合并访存 + 片上 Mesh Switch 路由 |
| **同步与流水线模型** | 阻塞式 `__syncthreads()` / `__syncwarp()` | 块内隐式同步；编译器自动尝试软件流水线 | 显式 `mbarrier`（`expect` / `arrive`）+ `mma_async_wait()`，手写 Producer-Consumer | `nl.affine_range` 声明无依赖循环，硬件/编译器跨引擎（DMA/Tensor/Vector）自动异步重叠 | **无锁 Token 数据流控制** + 编译器自动插入级间双缓冲 PMU |
| **程序员 vs 编译器分工** | 程序员全权手写寻址与同步，难以驾驭异步新硬件 | 程序员写高层块算子，编译器承担大部分布局/流水优化 | 程序员显式控制 Tile 尺寸、寄存器配额与流水级数，DSL 屏蔽 PTX/Swizzle 细节 | 程序员显式规划 SBUF/PSUM 生命周期、分区维对齐与 DMA 块大小 | 程序员写高层并行模式（`METAPIPE` / `Map` / `Reduce`），编译器负责布局布线（Place & Route） |

### 2.1 剖析 ThunderKittens H100 Matmul 的三处硬核系统设计（Slides 37–40）

![ThunderKittens 的三阶段 Tile 处理流水线：Producer 负责通过 TMA 从 Global Memory (HBM/L2) 异步加载 Tile 至 Shared Memory，Consumer 负责在 Shared Memory、寄存器与 Tensor Cores 间执行 Tile 级矩阵计算，Finish 阶段负责将计算结果从寄存器经 Shared Memory 重排后合并写回 HBM/L2](/assets/images/proghardware_s37.png)

对照讲义 Slides 38–40 的 ThunderKittens 矩阵乘法源码，可以拆解出三条教科书级别的 H100 微架构工程技巧：

1. **Warp Specialization 动态寄存器重分配（精确到 1,024 寄存器的预算卡位）**：
   - H100 每个 SM 拥有 $65{,}536$ 个 32-bit 寄存器。
   - 在 `matmul_template` 中，每个 Thread Block 启动 **1 个 Producer Warpgroup（4 warps = 128 线程）** 与 **2 个 Consumer Warpgroup（`NUM_CONSUMER_WARPS=8`，共 256 线程）**。
   - Producer 仅需 1 个线程发起 `tma::load_async`，不需要缓存计算中间值，因此调用 `warpgroup::decrease_registers<40>()` 仅占用 $128 \times 40 = 5{,}120$ 个寄存器；
   - 2 个 Consumer Warpgroup 各自持有 $16 \times 256$ 的 FP32 累加器 Tile（`rt_fl<16, 256>`，注意按 Warpgroup 分布对应 $64 \times 256$ 输出块），调用 `warpgroup::increase_registers<232>()` 共占用 $256 \times 232 = 59{,}392$ 个寄存器；
   - 总计 $5{,}120 + 59{,}392 = 64{,}512 \le 65{,}536$，将 SM 寄存器文件压榨至 **98.4% 利用率**而不产生任何寄存器溢出（Register Spill）！
2. **4 级共享内存环形缓冲精确贴合 H100 228 KiB SMEM 上限**：
   - 单级 `input_block` 包含 `st_bf<64, 64> a[2]`（$2 \times 64 \times 64 \times 2\text{ B} = 16\text{ KiB}$）和 `st_bf<64, 256> b`（$64 \times 256 \times 2\text{ B} = 32\text{ KiB}$），合计 **$48\text{ KiB}/\text{stage}$**；
   - 当 `INPUT_PIPE_STAGES = 4` 时，输入环形队列共占 $4 \times 48\text{ KiB} = 192\text{ KiB} < 228\text{ KiB}$（H100 单 SM 最大可配置共享内存）。而 `finish_block`（$64\text{ KiB}$）在 `K` 维归约全部结束后才使用，与输入队列分时复用 SMEM 空间。若强行增至 5 级，则 $5 \times 48 = 240\text{ KiB} > 228\text{ KiB}$，直接编译/启动失败！
3. **为何 `finish` 必须“先写 SMEM，同步，再写 HBM”？**：
   - WGMMA 指令产出的寄存器累加器碎片（Register Fragments）按 Tensor Core 内部硬件映射分散在 128 个线程中，若直接从寄存器写回 HBM，会产生严重跨步非合并写入（Uncoalesced Stores），浪费数倍 HBM 事务带宽；
   - 先执行 `warpgroup::store(args.finish.c[wg], args.state.accum)` 写入 `st_bf<64, 256>` 并调用 `warpgroup::sync()`，相当于借片上 SRAM 完成一次**零成本矩阵重排（Layout Reorganization）**，随后再以连续 128B 缓存行突发写回 HBM。

---

## 3. 硬件约束下的 Tile 尺寸数学推导（直通 CS149 Asst 4 Trainium2）

在 **CS149 Assignment 4（AWS Trainium2 / NKI）** 中，你将亲手为没有硬件数据缓存（No L1/L2 Data Cache）的 NeuronCore-v3 编写内核。NeuronCore 内部包含完全独立并行运转的多类硬件引擎（**DMA 引擎**、**Tensor Engine 矩阵脉动阵列**、**Vector Engine**、**Scalar Engine**）以及两级软件显式片上存储（**SBUF** 与 **PSUM**）。合法且高效的 Tile 尺寸必须同时满足以下四组硬性数学约束：

### 3.1 分区维度（Partition Dimension, $P = 128$）与物理连线约束

Trainium2 的片上存储 **SBUF**（State Buffer，总容量 $C_{\text{SBUF}} = 24\text{ MiB}$）与 **PSUM**（Partial Sum Buffer，总容量 $C_{\text{PSUM}} = 2\text{ MiB}$）在物理硅片上被硬切分为 **$P_{\max} = 128$ 个并行存储分区（Partitions）**，直接硬连线至 $128 \times 128$ Tensor Engine 的 128 行输入端口。

因此，NKI 中任何片上张量均具有二维逻辑视图 `(P, F)`（第 0 维为**分区维 Partition Dimension**，其余维度展平为**自由维 Free Dimension**），且必须满足：

$$1 \le P \le P_{\max} = 128 \quad (\text{NKI 常量：}\texttt{nl.tile\_size.pmax = 128})$$

- **硬约束**：若 $P > 128$，硬件物理上不存在第 129 个分区，编译器直接报错。
- **利用率惩罚**：若 $P < 128$，空置的 $128 - P$ 个分区及对应的脉动阵列行全部静默空转，硬件并行度按 $P / 128$ 线性折损。

### 3.2 Tensor Engine（`nisa.nc_matmul`）自由维与 PSUM Bank 约束

执行矩阵乘法 $C_{T_M \times T_N} = A_{T_M \times T_K} \cdot B_{T_K \times T_N}$ 时，Trainium2 的 `nisa.nc_matmul(stationary, moving)` 要求两个操作数在 SBUF 中按收缩维 $T_K$ 对齐在分区维（即 `stationary` 为转置布局 $A^T$，形状 $(T_K, T_M)$；`moving` 为 $B$，形状 $(T_K, T_N)$），单条指令的硬性维度上限为：

$$\begin{aligned}
\text{收缩维（分区维）：} & \quad T_K \le P_{\max} = 128 \\
\text{驻留操作数自由维（}\texttt{gemm\_stationary\_fmax}\text{）：} & \quad f_{\text{stat}} \le 128 \\
\text{流式操作数自由维（}\texttt{gemm\_moving\_fmax}\text{）：} & \quad f_{\text{mov}} \le 512
\end{aligned}$$

单条 `nc_matmul` 指令将 $(128, 128)$ 的 `stationary` 载入脉动阵列，流过 $(128, 512)$ 的 `moving`，并将 FP32（$4\text{ B}$）结果直接原地累加至 **PSUM** 中的单个 Bank：
- **单个 PSUM Bank 容量**：$128 \times 512 \times 4\text{ B} = 262{,}144\text{ B} = 256\text{ KiB}$；
- **PSUM 总容量**：$8\text{ Banks} \times 256\text{ KiB} = 2\text{ MiB}$。

当我们在外层循环将输出 Tile 扩大至 $(T_M, T_N)$（由 $r_M = \lceil T_M / 128 \rceil$ 块驻留 Tile 与 $r_N = \lceil T_N / 512 \rceil$ 块流式 Tile 组合，以最大化数据复用）并驻留于 PSUM 进行跨 $K$ 维归约时，必须满足 **PSUM Bank 数量不等式**：

$$\left\lceil \frac{T_M}{128} \right\rceil \cdot \left\lceil \frac{T_N}{512} \right\rceil \le N_{\text{PSUM\_banks}} = 8$$

例如，选择 $(T_M, T_N) = (256, 2048)$ 需占用 $2 \times 4 = 8$ 个 PSUM Bank，或 $(T_M, T_N) = (512, 1024)$ 需占用 $4 \times 2 = 8$ 个 PSUM Bank，均可将 PSUM 打满且不发生溢写。

### 3.3 多级缓冲下的 SBUF 容量与单分区字节约束

在 SBUF 中维护 $S$ 级软件流水线（双缓冲时 $S = 2$）以预取下一轮的 $A$ 块（形状 $(T_K, T_M)$）与 $B$ 块（形状 $(T_K, T_N)$），同时保留片上输出回写暂存区（将 PSUM 的 FP32 结果拷贝/量化至 SBUF 后经 DMA 写回 HBM），输入精度 $b_{\text{in}}$ 字节（BF16 为 $2\text{ B}$），输出精度 $b_{\text{out}}$ 字节，则必须满足 **SBUF 容量不等式**：

$$S \cdot \Big(\underbrace{T_K \cdot T_M \cdot b_{\text{in}}}_{\text{SBUF 中 }A\text{ 缓冲区}} + \underbrace{T_K \cdot T_N \cdot b_{\text{in}}}_{\text{SBUF 中 }B\text{ 缓冲区}}\Big) + \underbrace{T_M \cdot T_N \cdot b_{\text{out}}}_{\text{输出暂存缓冲}} \le C_{\text{SBUF}} = 24\text{ MiB}$$

同时，由于 SBUF 的 $24\text{ MiB}$ 均匀切分到 128 个物理分区，**单个物理分区内的总字节占用**（即各驻留张量沿自由维的字节数之和）必须满足：

$$\sum_{i \in \text{live tensors}} F_i \cdot b_i \le \frac{C_{\text{SBUF}}}{128} = 192\text{ KiB/partition}$$

### 3.4 DMA 启动开销摊销约束（直通 Asst 4 Part 1 `vector_add_stream`）

为什么在 Asst 4 Part 1 中，将长度为 $M$ 的 1D 向量按 `(ROW_CHUNK=128, 1)` 分块做 `vector_add_tiled` 性能很差，而将其 `reshape` 为 `(128, FREE_DIM)`（如 `FREE_DIM = 1024` 或 `2048`）做 `vector_add_stream` 后延迟暴降数倍？

考虑单次 `nisa.dma_copy` 搬运 $(P, F)$ 块（每元素 $b$ 字节）的时间模型：

$$T_{\text{DMA}}(P, F) = \underbrace{t_{\text{setup}}}_{\text{描述符解析与传输启动固定开销}} + \frac{P \cdot F \cdot b}{\text{BW}_{\text{HBM}}}$$

其有效带宽为：

$$\text{BW}_{\text{eff}}(P, F) = \frac{P \cdot F \cdot b}{t_{\text{setup}} + \frac{P \cdot F \cdot b}{\text{BW}_{\text{HBM}}}} = \frac{\text{BW}_{\text{HBM}}}{1 + \frac{t_{\text{setup}} \cdot \text{BW}_{\text{HBM}}}{P \cdot F \cdot b}}$$

若要使有效 DMA 带宽达到物理带宽的 $\eta$（例如 $\eta = 90\%$），单次 DMA 搬运的自由维长度 $F$ 必须满足下界：

$$F \ge \frac{\eta}{1 - \eta} \cdot \frac{t_{\text{setup}} \cdot \text{BW}_{\text{HBM}}}{P \cdot b}$$

当 $F = 1$ 时（仅搬运 $128 \times 1 \times 4\text{ B} = 512\text{ B}$），$t_{\text{setup}}$ 完全主导总耗时，HBM 突发总线几乎处于闲置状态；而将 $F$ 拉大到数千（同时不超过单分区 $192\text{ KiB}$ 预算），即可把固定启动开销摊薄到可忽略不计，同时触发全 128 分区并发突发传输。

---

## 4. 显式 DMA 双缓冲、重叠条件与硬件流水线时序图

### 4.1 严格推导：DMA–Compute 完全重叠条件

考虑循环遍历归约维 $K$ 的 $N_K = K / T_K$ 个分块。在**同步阻塞执行**（Slide 4）下，单轮迭代时间为串行相加：
$$T_{\text{sync}} = T_{\text{DMA}} + T_{\text{compute}}$$

当引入**双缓冲（Double Buffering，$S = 2$）**或**多级缓冲（$S \ge 2$）**的异步流水线后，DMA 引擎在后台向 `Buf B` 预取第 $k+1$ 块的同时，Tensor Engine 正消费 `Buf A` 中的第 $k$ 块。稳态下每轮迭代时间收敛为两者的最大值：
$$T_{\text{async}} = \max\!\big(T_{\text{DMA}},\, T_{\text{compute}}\big)$$

因此，实现**零计算气泡（完全隐藏片外访存延迟）的充要条件**是：

$$T_{\text{DMA}} \le T_{\text{compute}}$$

将 BF16 GEMM 单轮迭代（维度 $T_M, T_N, T_K$，$b_{\text{in}} = 2\text{ B}$）的具体表达式代入不等式两端（忽略已被大块摊薄的 $t_{\text{setup}}$）：
- 搬运时间：$T_{\text{DMA}} = \frac{2 T_K (T_M + T_N)}{\text{BW}_{\text{HBM}}}$
- 计算时间：$T_{\text{compute}} = \frac{2 T_M T_N T_K}{\text{Peak}_{\text{Tensor}}}$

联立 $T_{\text{DMA}} \le T_{\text{compute}}$，分子分母中的 $2 T_K$ 恰好消去，得到极其优美的 **Tile 尺寸 Roofline 充要不等式**：

$$\frac{T_M \cdot T_N}{T_M + T_N} \ge \frac{\text{Peak}_{\text{Tensor}}}{\text{BW}_{\text{HBM}}} = \text{AI}_{\text{ridge}}$$

<div class="callout" markdown="1">
**从 $\frac{T_M T_N}{T_M + T_N} \ge \text{AI}_{\text{ridge}}$ 洞察三条硬件调优铁律**

1. **为什么 $T_K$ 消去了，但仍不能取太小？**：稳态带宽比与 $T_K$ 无关，但 $T_K$ 决定了单次 DMA 的消息长度（需摊薄 $t_{\text{setup}}$）以及同步信号（`mbarrier` / Engine Semaphore）的触发频率；在 Trainium2 上应尽可能取满 $T_K = 128$ 以填满全部 128 个物理分区。
2. **为什么输出分块 $(T_M, T_N)$ 越接近正方形（且越大）越容易隐藏 DMA？**：在固定面积 $T_M \cdot T_N$（即固定 PSUM/寄存器容量）下，由均值不等式 $T_M + T_N \ge 2\sqrt{T_M T_N}$，当 $T_M = T_N$ 时周长 $T_M + T_N$ 最小，算术强度达到极大值 $\frac{\sqrt{T_M T_N}}{2}$！
3. **何时需要 $S > 2$ 级流水线（例如 ThunderKittens 的 `INPUT_PIPE_STAGES = 4`）？**：上述推导仅比较吞吐带宽；若 HBM 端到端往返延迟 $L_{\text{HBM}}$ 大于单块计算时间 $T_{\text{compute}}$，双缓冲仍会出现等待延迟。由 **Little's Law（利特尔法则）**，完全掩盖访存延迟所需的在途缓冲级数为：
$$S \ge \left\lceil \frac{L_{\text{HBM}}}{T_{\text{compute}}} \right\rceil + 1$$
这正是 H100 上 ThunderKittens 选择 `INPUT_PIPE_STAGES = 4` 的底层队列论依据！
</div>

### 4.2 ASCII 硬件时序图：同步阻塞 vs 显式 DMA 双缓冲流水线

下图直观对比了单核（如 Trainium2 NeuronCore 或 H100 SM）在同步阻塞模式与显式双缓冲（Ping-Pong `Buf A / Buf B`）异步流水线模式下，**HBM$\to$SRAM 加载 DMA 引擎**、**Tensor 矩阵计算引擎**与**SRAM$\to$HBM 写回 DMA 引擎**的时间轴占用情况：

```text
====================================================================================
[模式 A] 同步阻塞执行 (Synchronous Blocking) —— 硬件引擎交替空等，利用率 < 50%
====================================================================================
Time ──►  t0        t1        t2        t3        t4        t5        t6
DMA-LD  : [ LD k=0 ]..........[ LD k=1 ]..........[ LD k=2 ]..........
Tensor  : ..........[ MMA k=0 ].........[ MMA k=1 ].........[ MMA k=2 ]
DMA-ST  : ............................................................[ ST C ]
          |<── 串行气泡 ──>|  |<── 串行气泡 ──>|


====================================================================================
[模式 B] 显式 DMA 双缓冲异步流水线 (Ping-Pong Double Buffering, T_DMA <= T_compute)
         Buf A / Buf B 交替充当“加载区”与“计算区”，经由 mbarrier / Token 交接
====================================================================================
Time ──►  Prologue |<────────────── 稳态满载重叠区 (Steady State) ──────────────>| Epilogue
          t0        t1            t2            t3            t4            t5

DMA-LD  : [LD k=0 ] [LD k=1 ]     [LD k=2 ]     [LD k=3 ]     (idle)
          ──►Buf A  ──►Buf B      ──►Buf A      ──►Buf B
               │         │             │             │
               ▼(sync)   ▼(sync)       ▼(sync)       ▼(sync)
Tensor  : (wait)    [ MMA k=0   ] [ MMA k=1   ] [ MMA k=2   ] [ MMA k=3   ]
                    ◄──Buf A      ◄──Buf B      ◄──Buf A      ◄──Buf B
                    └─►PSUM +=    └─►PSUM +=    └─►PSUM +=    └─►PSUM +=
                         │             │             │             │
                    (release A)   (release B)   (release A)        ▼(PSUM→SBUF)
DMA-ST  : (idle)    (idle)        (idle)        (idle)        (idle)        [ ST C ]
                                                                            (下一输出块可继续重叠!)
```

关键同步语义（对比两种实现）：
- **在 ThunderKittens（H100）中**：`Producer` 在完成 `LD k` 后由硬件自动递减 `args.inputs_arrived`（`mbarrier`），通知 `Consumer` 消费 `Buf A`；`Consumer` 完成 `MMA k` 后通过 `arrive(args.inputs_finished)` 释放 `Buf A`，允许 `Producer` 启动 `LD k+2` 覆盖 `Buf A`。
- **在 Trainium2 NKI（Asst 4）中**：当外层循环使用 `nl.affine_range(...)`（承诺无循环携带依赖）且 Tile 分配在 SBUF 中时，Neuron 编译器与硬件引擎自动借助跨引擎信号量（Engine Semaphores）将 `nisa.dma_copy` 与 `nisa.nc_matmul` 展开为上述双缓冲重叠流水线；而若错误使用了 `nl.sequential_range(...)` 或在循环间引入不必要的标量依赖，重叠即被强行打断退化为模式 A！

---

## 5. 可重构数据流架构（RDU）与元流水线（Metapipelining）深度剖析

### 5.1 空间执行 vs 时间复用：从 Plasticine 到 SambaNova SN40L

![AI 模型到 Plasticine 可重构数据流架构的映射：PyTorch 计算图先表达为 GEMM 与 map/filter/reduce 等并行模式数据流图，再空间映射至由 PCU、PMU 与片上网格 Switch 组成的二维阵列](/assets/images/proghardware_s44.png)

GPU 与 RDU 代表了两种截然不同的并行调度哲学：
- **GPU（时间复用为主，Temporal Execution）**：每个 Kernel 启动时独占整个芯片的 SM 阵列；算子 A 算完整个张量后必须落盘回写 HBM 并触发全局网格同步（Grid Sync），算子 B 才能启动并重新从 HBM 读取中间结果。
- **SambaNova SN40L RDU（空间流水展开，Spatial Execution）**：芯片上 1,040 个 PCU 与 PMU 配合 520 MB 分布式片上 SRAM，像流水线车间一样将一整串算子（例如 FlashAttention 的 `QKT → Mask → Softmax → Dropout → ×V`，乃至 Llama 3.1 8B 的整层 Decoder）**同时静态铺设在硅片的不同物理区域**，数据 Tile 以 Token 驱动的方式经由 Mesh Switch 逐级流过。

![高斯判别分析（GDA）的四级 Metapipelining 直觉示意：左侧给出外层 map(N) 代码，中间为单缓冲串行执行，右侧将级间 row、diff、vprod 缓冲区扩展为双缓冲 PMU，实现跨迭代 r 的流式并行重叠](/assets/images/proghardware_s50.png)

### 5.2 元流水线（Metapipelining）为何能解决“传统算子融合失效”的难题？

在普通逐元素算子融合（Elementwise Fusion，如 `ReLU(BiasAdd(x))`）中，元素 $i$ 仅依赖自身，可直接合并进同一个寄存器循环。但遇到如下两种场景时，传统逐元素融合立刻失效：
1. **归约依赖（Reduction Barrier）**：例如 Softmax 必须先扫描整行求 $\max$ 和 $\sum \exp(\cdot)$，才能做除法归一化；
2. **访存模式变换（Access Pattern Change / Transpose）**：如 GDA 中 `diff` 是 1D 向量，而 `vprod(i, j) = diff(i) * diff(j)` 需要按二维外积重复读取 `diff`；或者矩阵乘法前需要转置。

**Metapipelining** 通过在两个流水级之间插入**双缓冲 PMU**优雅破解了这一限制：
- 级间 PMU 的一侧槽位供上游 PCU 按写入模式完整写完第 $r$ 轮的归约/整行结果；
- 另一侧槽位同时供下游 PCU 按任意新访存模式（如转置、广播、外积重复读）消费第 $r-1$ 轮的数据；
- 只要各流水级间以硬件 Token 握手翻转双缓冲指针，**无需锁同步、无需落盘 HBM**，即可将包含归约与转置的多算子嵌套循环全线流水化！

### 5.3 定量透视 Llama 3.1 8B 端到端融合收益（Slides 55–59）

结合 Lecture 11 末尾的 Llama 3.1 8B 案例，可以从三个硬件指标看懂 RDU 激进融合的威力：
1. **片上存储墙跨越**：H100 片上可用 SRAM（L2 + SMEM 合计约 100 MB）远小于单层 Decoder 激活与权重的联合工作集，TensorRT-LLM 不得不将单层拆分为 `K1–K10` 十余个 Kernel，导致每生成一个 Token 需执行 **~800 次 Kernel Launch**，且中间激活反复进出 HBM；而 SN40L 的 **520 MB 分布式 SRAM（$5\times$ 优势）** 足以在片上承接整层 Decoder 的流式中间状态，将其融合为单个 Kernel `K0`，并通过跨层 Kernel Loop 将每 Token 启动次数压缩至 **3 次**（降低 $>100\times$），彻底消灭启动延迟与 GB 级片外中间激活流量。
2. **Decode 阶段 HBM 满载律**：LLM Decode 阶段算术强度极低（批大小较小时接近 GEMV），受限于 HBM 带宽。通过跨层异步流水线将下一层的权重读取与当前层计算完全重叠，可让 HBM 带宽利用率逼近 100%。
3. **零 HBM 占用的 AllReduce 重叠**：传统 GPU 集合通信常需通过 HBM 中转或与访存争抢带宽，而 RDU 将片间 AllReduce 直接接入片上数据流网络，与权重读取及矩阵计算三轨并发，且**零占用 HBM 容量与带宽**。

<div class="callout" markdown="1">
**系统架构的“复杂度守恒定律”**

对比本讲的两大终极方案——**NVIDIA H100 + ThunderKittens** 与 **SambaNova SN40L + Metapipelining**：
- **显式控制流派（ThunderKittens / NKI）**：将硬件异步机制（TMA、寄存器配额、SBUF/PSUM、DMA 块大小）清晰暴露给程序员。前端代码更底层，但性能确定性极高，不依赖“黑盒编译器奇迹”，最适合顶尖内核工程师压榨单算子极限。
- **数据流编译流派（Triton / SambaNova RDU）**：前端仅需声明 `METAPIPE`、`Map/Reduce` 或 `tl.dot` 等简洁张量/模式抽象，将复杂的分块搜索、双缓冲注入、布局布线（Place & Route）和 Token 死锁消除全部压给极其庞大的编译器栈。一旦模型算子落入编译器优势区，端到端融合收益惊人；但一旦超出编译器模式覆盖范围，调优难度反而陡增。
</div>

---

## 6. 深度推导与工程自测题（直通 CS149 Asst 4 Trainium2）

以下 3 道实战推导题将本讲所有核心公式落地到真实硬件参数上，建议先独立列式计算，再展开参考解答核对每一步推导。

{% details 自测题 1（Trainium2 NKI 分块与双缓冲约束）：为 $2048 \times 4096 \times 4096 \times 2048$ BF16 GEMM 设计合法且计算受限的 SBUF/PSUM 分块方案 %}

**题目背景（直通 CS149 Asst 4 Trainium2 NeuronCore-v3）**：
假设单个 Trainium2 NeuronCore-v3 具有如下硬件参数：
- Tensor Engine 脉动阵列：$128 \times 128$，BF16 稠密峰值算力 $\text{Peak}_{\text{Tensor}} = 81.25\text{ TFLOPS}$；
- 单核有效 HBM 带宽：$\text{BW}_{\text{HBM}} = 362.5\text{ GB/s}$；
- 片上 SBUF 容量：$24\text{ MiB}$（$P_{\max} = 128$ 分区，每分区 $192\text{ KiB}$）；
- 片上 PSUM 容量：$2\text{ MiB}$（$8$ 个 Bank，每个 Bank 为 $128 \times 512$ 的 FP32 累加器，即 $256\text{ KiB}$）；
- 单条 `nisa.nc_matmul` 限制：$T_K \le 128$，`gemm_stationary_fmax` $= 128$，`gemm_moving_fmax` $= 512$。

现在要计算 BF16 矩阵乘法 $C_{2048 \times 2048} = A_{2048 \times 4096} \cdot B_{4096 \times 2048}$（输入输出均为 BF16，$b_{\text{in}} = b_{\text{out}} = 2\text{ B}$）。
1. 求该核心的 Roofline 拐点算术强度 $\text{AI}_{\text{ridge}}$；
2. 检验方案一 $(T_M, T_N, T_K) = (128, 512, 128)$ 能否在双缓冲（$S=2$）下满足完全重叠条件 $T_{\text{DMA}} \le T_{\text{compute}}$？
3. 在不超出 8 个 PSUM Bank 且满足 SBUF 双缓冲容量限制的前提下，设计一个能使 $T_{\text{DMA}} \le T_{\text{compute}}$ 成立的合法分块方案 $(T_M, T_N, T_K)$，并核算其 PSUM Bank 占用、SBUF 总占用与单分区占用！

---

**完整分步推导解答**：

**第 1 步：计算 Roofline 拐点 $\text{AI}_{\text{ridge}}$**
$$\text{AI}_{\text{ridge}} = \frac{\text{Peak}_{\text{Tensor}}}{\text{BW}_{\text{HBM}}} = \frac{81.25 \times 10^{12}\text{ FLOPs/s}}{362.5 \times 10^9\text{ B/s}} \approx 224.14\text{ FLOPs/Byte}$$

**第 2 步：检验基础单 Bank 方案 $(T_M, T_N, T_K) = (128, 512, 128)$**
由本讲第 4.1 节推导，BF16 GEMM 稳态完全隐藏 DMA 的条件为：
$$\text{AI}_{\text{tile}} = \frac{T_M \cdot T_N}{T_M + T_N} \ge \text{AI}_{\text{ridge}} \approx 224.14$$
代入 $T_M = 128,\ T_N = 512$：
$$\text{AI}_{\text{tile}} = \frac{128 \times 512}{128 + 512} = \frac{65{,}536}{640} = 102.4\text{ FLOPs/Byte} < 224.14\text{ FLOPs/Byte}$$
**结论**：方案一仅使用了 1 个 PSUM Bank，虽然合法，但处于严重**访存受限（Memory-Bound）**状态，即使启用双缓冲，Tensor Engine 也有超过 $1 - 102.4 / 224.14 \approx 54.3\%$ 的时间在等待 HBM DMA！

**第 3 步：利用全部 8 个 PSUM Bank 扩大 $(T_M, T_N)$ 并核验全部硬约束**
我们需要最大化 $\frac{T_M T_N}{T_M + T_N}$，同时满足 PSUM Bank 上限 $\frac{T_M}{128} \cdot \frac{T_N}{512} \le 8$（即 $T_M \cdot T_N \le 8 \times 128 \times 512 = 524{,}288$）。
列出 8-Bank 的全部合法正整数分解 $(r_M, r_N)$（其中 $T_M = 128 r_M,\ T_N = 512 r_N$）：
- $(r_M=1, r_N=8) \Rightarrow (128, 4096)$：$\text{AI} = \frac{128 \times 4096}{4224} = 124.1$（不够，且 $4096 > N=2048$）；
- $(r_M=2, r_N=4) \Rightarrow (256, 2048)$：$\text{AI} = \frac{256 \times 2048}{2304} = 227.56 \ge 224.14$ ✅！
- $(r_M=4, r_N=2) \Rightarrow (512, 1024)$：$\text{AI} = \frac{512 \times 1024}{1536} = 341.33 \ge 224.14$ ✅✅（最接近正方形，余量高达 $+52\%$！）；
- $(r_M=8, r_N=1) \Rightarrow (1024, 512)$：$\text{AI} = \frac{1024 \times 512}{1536} = 341.33 \ge 224.14$ ✅✅（与 $(512, 1024)$ 对称，同样极优！）。

选定最优方案 **$(T_M, T_N, T_K) = (512, 1024, 128)$**，逐项核验硬件约束：
1. **分区维与 Matmul 合法性**：$T_K = 128 \le 128$，内层分解为 $4 \times 2 = 8$ 次 `nisa.nc_matmul`，每次输入 $(128, 128)$ 驻留块与 $(128, 512)$ 流式块，全部合法且 128 分区 100% 满载；
2. **PSUM 容量核验**：$4 \times 2 = 8\text{ Banks} = 2\text{ MiB}$，恰好满额不溢出；
3. **SBUF 双缓冲（$S=2$）总容量核验**：
   - 双缓冲 $A$ 块（4 个 $(128, 128)$ 子块 $\times 2$ 级）：$2 \times 128 \times 512 \times 2\text{ B} = 256\text{ KiB}$；
   - 双缓冲 $B$ 块（2 个 $(128, 512)$ 子块 $\times 2$ 级）：$2 \times 128 \times 1024 \times 2\text{ B} = 512\text{ KiB}$；
   - 输出暂存区 $C_{\text{tile}}$（$512 \times 1024$ BF16，切为 4 个 $(128, 1024)$ 块）：$512 \times 1024 \times 2\text{ B} = 1{,}024\text{ KiB} = 1\text{ MiB}$；
   - SBUF 总占用：$256 + 512 + 1{,}024 = 1{,}792\text{ KiB} = 1.75\text{ MiB} \ll 24\text{ MiB}$；
   - 单分区字节占用：$1{,}792\text{ KiB} / 128 = 14\text{ KiB/partition} \ll 192\text{ KiB/partition}$。
4. **DMA 重叠检验**：
   - 单轮 DMA 时间：$T_{\text{DMA}} = \frac{2 \times 128 \times (512 + 1024)}{362.5 \times 10^9} \approx 1.085\ \mu\text{s}$；
   - 单轮计算时间：$T_{\text{compute}} = \frac{2 \times 512 \times 1024 \times 128}{81.25 \times 10^{12}} \approx 1.652\ \mu\text{s}$；
   - 满足 $T_{\text{DMA}} (1.085\ \mu\text{s}) < T_{\text{compute}} (1.652\ \mu\text{s})$，DMA 延迟被完全隐藏！

**工程避坑提示（Asst 4 常见 Bug）**：在 NKI 中切勿把 $A$ 沿 $M$ 维直接做成 shape `(512, 128)`——任何片上张量的第 0 维都不可超过 `128`，必须显式组织为 `(128, 4, 128)` 或列表 `[nl.ndarray((128, 128), buffer=nl.sbuf) for _ in range(4)]`（或直接 `nl.ndarray((4, nl.par_dim(128), 128), buffer=nl.sbuf)`）！

{% enddetails %}

{% details 自测题 2（ThunderKittens 寄存器重分配与 H100 4 级流水线深度）：剖析为何 Producer 设 40 寄存器、Consumer 设 232 寄存器、流水线恰好取 4 级 %}

**题目**：
回看本讲 Slides 38–40 的 ThunderKittens H100 Matmul 代码：
- `NUM_CONSUMER_WARPS = 8`（另有默认 4 个 Producer Warps）；
- Producer：`warpgroup::decrease_registers<40>()`；
- Consumer：`warpgroup::increase_registers<232>()`；
- `input_block`：`st_bf<64, 64> a[2]; st_bf<64, 256> b;`；`INPUT_PIPE_STAGES = 4`；
- `finish_block`：`st_bf<64, 256> c[2];`；
- 已知 NVIDIA H100 每个 SM 拥有 $65{,}536$ 个 32-bit 寄存器、最高 $228\text{ KiB}$ 可配置 Shared Memory，单 SM BF16 Tensor Core 峰值约 $7.5\text{ TFLOPS}$（989 TFLOPS $\div$ 132 SM），HBM3 端到端访存延迟 $L_{\text{HBM}} \approx 500\text{ ns}$。

请定量回答：
1. 若不采用 Warp Specialization 动态寄存器重分配，3 个 Warpgroup（共 384 线程）均分 SM 寄存器文件，每个 Consumer 线程最多分得多少寄存器？为何这会导致 `rt_fl<16, 256> accum` 性能崩塌？
2. 核算 `INPUT_PIPE_STAGES = 4` 时的 Shared Memory 占用；若盲目将其改为 `INPUT_PIPE_STAGES = 5` 会发生什么？
3. 结合单轮迭代计算时间 $T_{\text{compute}}$ 与 HBM 延迟 $L_{\text{HBM}}$，用 Little's Law 证明为何双缓冲（`INPUT_PIPE_STAGES = 2`）不足以打满 H100，而 4 级流水线恰到好处？

---

**完整分步推导解答**：

**第 1 步：寄存器文件配额与溢出分析**
- 每个 Warpgroup 含 $4 \times 32 = 128$ 线程，共 3 个 Warpgroup（384 线程）。
- **均分模式**：$65{,}536 / 384 = 170.67 \Rightarrow$ 向下按硬件粒度对齐为 **168 个 32-bit 寄存器/线程**。
- 核算每个 Consumer 线程光存放累加器所需的寄存器数量：每个 Consumer Warpgroup 负责输出 $64 \times 256 = 16{,}384$ 个 FP32 累加值（`rt_fl<16, 256>` 是每 Warp 占 16 行，4 个 Warp 合占 64 行），分摊到 128 个线程上，**仅累加器本身就独占 $16{,}384 / 128 = 128$ 个 32-bit 寄存器/线程**！再加上地址、循环变量、TMA 屏障句柄以及写回转换临时寄存器，168 个寄存器捉襟见肘，极易触发 **Register Spill（寄存器溢出到 Local Memory/L1/HBM）**，使吞吐断崖式下跌。
- **动态重分配模式**：Producer 降至 40 寄存器（$128 \times 40 = 5{,}120$），2 个 Consumer 升至 232 寄存器（$256 \times 232 = 59{,}392$），总计 $64{,}512 \le 65{,}536$（且 40 和 232 均为 Hopper `setmaxnreg` 指令要求的 8 的倍数），为每个 Consumer 线程留出 $232 - 128 = 104$ 个充裕工作寄存器，实现零溢出！

**第 2 步：Shared Memory 容量卡位**
- 单级 `input_block` 大小（BF16 每元素 2 字节）：
  $$\text{Size}(\text{input\_block}) = 2 \times (64 \times 64 \times 2) + (64 \times 256 \times 2) = 16{,}384 + 32{,}768 = 49{,}152\text{ B} = 48\text{ KiB}$$
- 4 级输入环形队列占用：$4 \times 48\text{ KiB} = 192\text{ KiB}$。
- `finish_block` 大小：$2 \times (64 \times 256 \times 2) = 64\text{ KiB}$。在 ThunderKittens `lcf` 模板中，`finish` 在所有计算迭代排空后才执行，可复用 `input_block` 所在的 SMEM 区域，因此峰值 SMEM 为 $\max(192, 64) + \text{mbarrier 开销} \approx 193\text{ KiB} < 228\text{ KiB}$。
- 若改为 `INPUT_PIPE_STAGES = 5`，仅输入队列就需 $5 \times 48 = 240\text{ KiB} > 228\text{ KiB}$，超过 H100 单 SM 物理 Shared Memory 硬上限，内核将无法启动！

**第 3 步：Little's Law 推导流水线级数**
- 单轮迭代中，2 个 Consumer Warpgroup 共同计算输出块 $128 \times 256$、归约维 $K_{\text{tile}} = 64$ 的 BF16 矩阵乘：
  $$\text{FLOPs}_{\text{iter}} = 2 \times 128 \times 256 \times 64 = 4{,}194{,}304\text{ FLOPs} \approx 4.19\text{ MFLOPs}$$
- 单 SM 峰值计算时间：
  $$T_{\text{compute}} = \frac{4.194 \times 10^6\text{ FLOPs}}{7.5 \times 10^{12}\text{ FLOPs/s}} \approx 559\text{ ns}$$
  （注：考虑 L2 未命中及实际主频波动，某些请求延迟 $L_{\text{HBM}}$ 可达 $600\text{–}1000\text{ ns}$，约为 $1.1\text{–}1.8 \times T_{\text{compute}}$。）
- 由 Little's Law，隐藏 $L_{\text{HBM}}$ 延迟并额外留出 1 级供当前 Consumer 占用、1 级抗 HBM 尾部抖动（Tail Latency），需要：
  $$S \ge \left\lceil \frac{L_{\text{HBM}}}{T_{\text{compute}}} \right\rceil + 1 \approx 2 + 1 = 3 \sim 4\text{ stages}$$
- 因此，在不超过 $228\text{ KiB}$ SMEM 的前提下取满 **`INPUT_PIPE_STAGES = 4`**，恰好能把 HBM 延迟波动吸收殆尽！

{% enddetails %}

{% details 自测题 3（DMA 摊销、脉动阵列气泡与 RDU 融合流量削减）：定量剖析 Asst 4 向量分块与大模型推理的带宽账本 %}

**题目**：
1. **（直通 Asst 4 Part 1）** 在 Trainium2 上执行两个长度为 $M = 1{,}048{,}576$ 的 FP32 向量相加（单核 $\text{BW}_{\text{HBM}} = 362.5\text{ GB/s}$，假设单次 `nisa.dma_copy` 的固定描述符启动开销 $t_{\text{setup}} = 0.25\ \mu\text{s}$）。对比以下两种分块方案的有效 DMA 带宽与单向搬运总耗时：
   - 方案 A（`vector_add_tiled`，`ROW_CHUNK = 128`）：每次搬运形状 `(128, 1)`；
   - 方案 B（`vector_add_stream`，`PARTITION_DIM = 128, FREE_DIM = 2048`）：每次搬运形状 `(128, 2048)`。
2. **（脉动阵列气泡）** 若某加速器的 $128 \times 128$ WS 脉动阵列用于计算 LLM Decode 阶段（Batch Size $L = 8$）的线性投影，仅考虑波前填充/排空气泡，阵列峰值利用率上限是多少？若将 Batch Size 提升至 $L = 512$ 呢？
3. **（RDU 算子融合流量收益）** 考虑 Llama 3.1 8B（隐藏维 $d = 4096$，FFN 中间维 $d_{\text{ff}} = 14336$，BF16）在 Prefill 序列长度 $S = 4096$ 时单层 FFN 模块（`Gate GEMM` + `Up GEMM` $\to$ `SiLU` + `Mul` $\to$ `Down GEMM`）。若 GPU 未将 `Gate/Up/SiLU/Mul` 与 `Down` 融合导致中间张量（Gate 输出、Up 输出、SiLU*Up 乘积）各落盘并重读 HBM 一次，相比 RDU 全程片上 PMU 流式传递，**单层单次前向多产生多少 MB 的片外 HBM 中间流量**？全模型 32 层总计多出多少 GB？

---

**完整分步推导解答**：

**第 1 步：Asst 4 向量加法的 DMA 启动开销摊销对比**
每个 FP32 向量总大小：$1{,}048{,}576 \times 4\text{ B} = 4\text{ MiB} = 4{,}194{,}304\text{ B}$。
- **方案 A：Tile 形状 `(128, 1)`**
  - 单块字节数：$128 \times 1 \times 4\text{ B} = 512\text{ B}$；
  - 搬运次数：$1{,}048{,}576 / 128 = 8{,}192$ 次；
  - 单次纯数据传输时间：$512 / (362.5 \times 10^9) \approx 0.00141\ \mu\text{s}$；
  - 单次总耗时：$t_{\text{setup}} + t_{\text{xfer}} = 0.25 + 0.00141 = 0.2514\ \mu\text{s}$（**99.4% 的时间全浪费在启动开销上！**）；
  - 有效带宽：$\text{BW}_{\text{eff,A}} = \frac{512\text{ B}}{0.2514 \times 10^{-6}\text{ s}} \approx \mathbf{2.04\text{ GB/s}}$（不足物理带宽的 **0.6%**！）；
  - 单向搬运 4 MiB 总耗时：$8{,}192 \times 0.2514\ \mu\text{s} \approx \mathbf{2{,}059\ \mu\text{s}}$。
- **方案 B：Tile 形状 `(128, 2048)`**
  - 单块字节数：$128 \times 2048 \times 4\text{ B} = 1{,}048{,}576\text{ B} = 1\text{ MiB}$（单分区仅占 $8\text{ KiB} \ll 192\text{ KiB}$，完全合法）；
  - 搬运次数：$1{,}048{,}576 / (128 \times 2048) = 4$ 次；
  - 单次纯数据传输时间：$1{,}048{,}576 / (362.5 \times 10^9) \approx 2.893\ \mu\text{s}$；
  - 单次总耗时：$0.25 + 2.893 = 3.143\ \mu\text{s}$；
  - 有效带宽：$\text{BW}_{\text{eff,B}} = \frac{1{,}048{,}576\text{ B}}{3.143 \times 10^{-6}\text{ s}} \approx \mathbf{333.6\text{ GB/s}}$（达到物理带宽的 **92.0%**！）；
  - 单向搬运 4 MiB 总耗时：$4 \times 3.143\ \mu\text{s} \approx \mathbf{12.57\ \mu\text{s}}$，相比方案 A 加速 **$163.8\times$**！

**第 2 步：脉动阵列波前利用率对比**
利用公式 $U = \frac{L}{L + 2P - 1}$（其中 $P = 128 \implies 2P - 1 = 255$）：
- 当 Decode Batch Size $L = 8$：$U = \frac{8}{8 + 255} \approx \mathbf{3.04\%}$；
- 当 Batch Size $L = 512$：$U = \frac{512}{512 + 255} \approx \mathbf{66.75\%}$。
这定量解释了为何 LLM 推理服务（如 vLLM / Continuous Batching）必须千方百计把 Decode 批大小做大以喂饱脉动阵列与 Tensor Core。

**第 3 步：未融合 FFN 中间激活的片外 HBM 流量估算**
- 单个 FFN 中间激活张量（形状 $S \times d_{\text{ff}} = 4096 \times 14336$，BF16 每元素 $2\text{ B}$）的体积为：
  $$V_{\text{mid}} = 4096 \times 14336 \times 2\text{ B} = 117{,}440{,}512\text{ B} = 112\text{ MiB}$$
- 若三个中间张量（`Gate`、`Up`、`SiLU(Gate) * Up`）各自产生 1 次 HBM 写出与 1 次 HBM 读回（共 $3 \times 2 = 6$ 次全张量片外搬运）：
  - **单层额外 HBM 流量**：$6 \times 112\text{ MiB} = \mathbf{672\text{ MiB}}$；
  - **32 层 Llama 3.1 8B 累计额外 HBM 流量**：$32 \times 672\text{ MiB} = 21{,}504\text{ MiB} = \mathbf{21.0\text{ GiB}}$！
- 这还不算 Attention 中的 $Q, K, V, O$ 投影与 RMSNorm 残差中间量。由此可见，Slide 57 所言“SN40L 凭借 520 MB 片上 SRAM 实现单 Kernel 整层融合，消除 GB 级片外中间流量”有着完全精确的数量级物理支撑！

{% enddetails %}
