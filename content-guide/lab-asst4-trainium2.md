本精学导读面向 **Stanford CS149 Assignment 4: Programming a Machine Learning Accelerator**（原版任务书与 Starter Code 完整对照见 **[讲义精译版](../../lab-asst4-trainium2/)**），立足 **AWS Trainium2（NeuronCore-v3）** 与 **NKI（Neuron Kernel Interface）** 底层硬件视角，系统打通从**专用张量数据流微架构**、**显式片上存储管理（SBUF / PSUM）**、**异步引擎间流水线重叠**，到 Part 1（向量流式搬运、性能剖析与矩阵转置）与 Part 2（融合 Conv2D + MaxPool 与小图 3D-Moving Extra Credit）的完整工程实现与量化性能闭环。建议先结合 **[Lecture 10（硬件专用化与 AI 芯片）](../lec10-accelerators/)** 与 **[Lecture 11（专用 AI 硬件编程模型）](../lec11-proghardware/)** 建立体系结构直觉，再对照本导读推进代码与调优。

---

## 一、核心脉络与直觉建立：为什么不能用 CUDA 思维写 Trainium2？

Assignment 4 总计 100 分（另含最高 6 分 Extra Credit），所有实验均运行在 AWS `Trn2.3xlarge` 实例的**单个 NeuronCore-v3 核心**上。它与 **[Asst 3（NVIDIA GPU / CUDA）](../lab-asst3/)** 形成鲜明对照——不是另一套“线程网格 API”，而是计算范式从 **SIMT 标量线程群**向 **显式张量数据流加速器**的彻底跃迁：

| 实验阶段 | 分值占比 | 核心任务与源码入口 | 背后要攻克的系统问题 |
| :--- | :---: | :--- | :--- |
| **Part 0: 硬件架构建立** | 前置基础 | 理解 Trainium2 芯片、NeuronCore-v3 四大引擎与四级存储 | 从“硬件透明 Cache”切换为“100% 软件显式搬运”的思维模型 |
| **Part 1 Step 1–2: Vector Add & Profiler** | 15 分（报告） | `part1/kernels.py` 与 `run_benchmark.py`（`naive` / `tiled` / `stream`） | 128 通道 Partition 并行、2D `reshape` 摊销 DMA 启动开销、用 `neuron-profile` 平衡大 Tile 与流水线重叠 |
| **Part 1 Step 3: Matrix Transpose** | 10 代码 + 5 报告（+1 EC） | `part1/kernels.py` 中的 `matrix_transpose`（限定 `nisa.nc_transpose`） | 掌握 Tensor Engine → PSUM → `tensor_copy` → SBUF → DMA 全链路；冲刺 $4096\times 4096 < 700\,\mu\text{s}$ |
| **Part 2: Fused Conv2D + MaxPool** | 10 正确性 + 50 性能 + 10 报告（+5 EC） | `part2/conv2d.py` 与 `test_harness.py`（`fused_conv2d_maxpool`） | 空间移位矩阵乘法、权重 SBUF 常驻预转置、Output-Stationary PSUM 累加、双行打包、片上算子融合与小图 3D-Moving |

### 1.1 CUDA GPU 与 Trainium2 NeuronCore-v3 的设计哲学分歧

| 架构维度 | NVIDIA GPU（Asst 3 · CUDA） | AWS Trainium2 NeuronCore-v3（Asst 4 · NKI） | 对内核编写的决定性影响 |
| :--- | :--- | :--- | :--- |
| **编程抽象粒度** | **SIMT 标量线程网格**（Grid → Block → Warp → Thread） | **ISA 级张量指令流**（单指令流协同调度四大异构引擎） | 不再编写标量 `threadIdx` 索引，直接对 2D/3D Tile 张量发射矩阵与向量指令 |
| **算力单元组织** | 同构 SM 内嵌 CUDA Core + Tensor Core | **解耦四大专用引擎**：Tensor（$128\times 128$ 脉动阵列）、Vector（128-wide SIMD）、Scalar、GpSimd | 不同引擎拥有独立指令队列，必须通过合理分块制造**引擎间并行重叠** |
| **片上存储机制** | 硬件透明 L1/L2 Cache + 较小 Shared Memory（~64–228 KiB/SM） | **100% 软件显式管理**：SBUF（**28 MiB**）+ PSUM（**2 MiB**） | 无硬件 Cache 自动预取或淘汰；每一次 HBM↔SBUF 搬运必须显式调用 `nisa.dma_copy` |
| **访存并行模式** | 32 线程 Warp 合并访存（Coalesced 128B Cache Line） | **16 个异步 DMA 引擎**，沿 Partition 维（$\le 128$）并行 + Free 维长突发传输 | 必须用 `reshape` 构造足够长的连续 Free 维，摊销固定 DMA 启动开销 |
| **核心性能矛盾** | Occupancy 寄存器压力、Warp 分化、Bank Conflict | **SBUF 容量预算、PSUM 8-Bank 驻留、脉动宽度填充与 DMA/计算流水隐藏** | 循环顺序直接决定 PSUM 写回频次、Halo 重复加载量与 MFU 上限 |

![Trainium2 芯片架构总览：单芯片集成 8 颗独立 NeuronCore 与专属高带宽 HBM](/assets/images/asst4/trainium_chip.png)

![NeuronCore-v3 微架构框图：展示 Tensor、Vector、Scalar、GpSimd 四大引擎与片上存储互连](/assets/images/asst4/neuroncore_v3.png)

### 1.2 NeuronCore-v3 全链路物理数据通路

写下第一行 NKI 代码前，必须把下面这条不可违背的物理通路刻进脑海——后续几乎所有编译报错与性能瓶颈都能在这张图里直接定位：

```text
+========================================================================================+
|                           Device HBM (96 GiB / Trainium2 Chip)                         |
|           (NumPy 输入张量 X / 权重 W / 偏置 bias / 输出张量 X_out 默认驻留于此)             |
+===========================================+============================================+
                                            |
                    16x Asynchronous DMA Engines (nisa.dma_copy)
                    [固定描述符配置开销 T_setup -> 必须用大 Free Dim 突发传输摊销]
                    [物理限制: 仅连接 HBM <-> SBUF, 严禁直连 PSUM !]
                                            |
                                            v
+========================================================================================+
|                SBUF — State Buffer (28 MiB 片上 SRAM, 带宽约 HBM 的 20x)                 |
|     物理组织: 128 个硬连线独立分区 (P = 0..127), 每分区容量 = 28 MiB / 128 = 224 KiB       |
|     张量布局: 第 0 维强制为 Partition Dim (P <= 128), 其余维构成 Free Dim (F)              |
+=============+=======================================================+==================+
              |                                                       ^
              | Stationary [K<=128, M<=128]                           | nisa.tensor_copy /
              | Moving     [K<=128, N<=512]                           | nisa.tensor_scalar
              v                                                       | (PSUM -> SBUF 排空)
+------------------------------------------+                          |
|     Tensor Engine (128x128 脉动阵列)       |                          |
|  • nisa.nc_matmul(stationary, moving)    |                          |
|  • nisa.nc_transpose(tile)               |                          |
+--------------------+---------------------+                          |
                     | 硬件原生 Read-Add-Write 累加 (FP32)             |
                     v                                                |
+------------------------------------------+   直接读取 PSUM / SBUF    |
|    PSUM — Partial Sum Buffer (2 MiB)     +--------------------------+
|  • 8 个物理 Bank, 每 Bank = 128x512x4B    |     +--------------------------------------+
|    = 256 KiB (8 x 256 KiB = 2 MiB)       |     |  Vector Engine (128-wide SIMD)       |
|  • 专存 Tensor Engine 矩阵乘/转置输出      |     |  • tensor_scalar / tensor_tensor     |
+------------------------------------------+     |  • tensor_reduce (nl.max / nl.add)   |
                                                 |  Scalar Engine (非线性激活/规约)       |
                                                 |  GpSimd Engine (通用复杂向量操作)      |
                                                 +--------------------------------------+
```

![Trainium2 四级存储层次结构：Host DRAM、Device HBM、片上 SBUF 与 PSUM 的容量和带宽梯度](/assets/images/asst4/memory_hierarchy.png)

<div class="intuition-box" markdown="1">
<div class="box-label">第一性原理直觉 · 贯穿全作业的三大硬件律</div>

1. **软件显式搬运律**：传统 CPU/GPU Cache 对正确性透明，但 NeuronCore 没有硬件数据 Cache——数据的生命周期、驻留位置与复用次数完全由你的循环结构与 `nisa.dma_copy` 决定。
2. **数据面与控制面解耦律**：Tensor Engine、Vector Engine 与 16 个 DMA 引擎在硬件上异步并发运行。单 Tile 过小会被指令发射和 DMA 启动开销拖垮；单 Tile 过大则会扼杀引擎间流水线重叠并撑爆 SBUF。
3. **NKI 接口选型律**：本实验所有核函数均带有 `@nki.compiler.skip_middle_end_transformations`（关闭中端编译器自动重排以保证可观测性与可复现性）。务必优先使用底层 `nki.isa` 原语（`nisa.nc_matmul`、`nisa.dma_copy`、`nisa.tensor_scalar`、`nisa.tensor_tensor`、`nisa.tensor_reduce`），而非高层 `nl.matmul` / `nl.load` / `nl.store`，以获得确定性的硬件指令下沉行为。

</div>

---

## 二、硬件约束的底层数学推导：Partition 维、脉动阵列与 PSUM Bank

初学者编写 NKI 内核时最常见的挫败，是把 `P <= 128`、`lhsT` 转置约定和 `F_max = 512` 当作零散 API 规则死记硬背。只要还原它们背后的硅片物理布线，所有约束都会瞬间变成必然推论。

### 2.1 SBUF 二维物理切片：$P \le 128$ 的硬连线本质

![SBUF 二维片上存储物理布局：Partition Dimension (0..127) 与 Free Dimension 的映射关系](/assets/images/asst4/sbuf_layout.png)

28 MiB 的 SBUF 在硅片上并非一块平坦的随机访问 SRAM，而是被物理切分为 **128 个彼此独立的 SRAM Partition（分区）**：

$$\text{单 Partition 容量} = \frac{28\,\text{MiB}}{128} = 224\,\text{KiB} = 229{,}376\,\text{Bytes}$$

每个 Partition 最多容纳 $57{,}344$ 个 `float32` 或 $114{,}688$ 个 `float16` 元素。这 128 个分区与 **Tensor Engine 脉动阵列的 128 条行输入总线**以及 **Vector Engine 的 128 条 SIMD 算术通道**是一一硬连线直连的：
- 第 $p$ 号 Partition 中的元素只能直接馈入第 $p$ 条向量通道或脉动阵列第 $p$ 行；
- 硅片上不存在全互联 Crossbar 来任意重排不同 Partition 之间的数据，跨 Partition 交换必须借助 Tensor Engine 转置（`nisa.nc_transpose`）或特定路由指令。

由此直接推导出 NKI 的第一铁律：**所有片上张量（SBUF 与 PSUM）的第 0 维必须是 Partition Dimension，且严格满足 $1 \le P \le 128$（`nl.tile_size.pmax`）**。而第 1 维及更高维统称为 **Free Dimension**，它们驻留在各自 Partition 内部的连续地址空间里，供引擎逐拍流式扫过：
- 对 **Vector Engine** 单条向量指令，Free Dimension 上限高达 **64K**（单指令最多处理 $128 \times 64\text{K} = 8{,}192\text{K}$ 个元素）；
- 对 **Tensor Engine** 矩阵乘指令，Free Dimension 则受限于脉动阵列寄存器与 PSUM Bank 宽度。

### 2.2 脉动阵列与 `nisa.nc_matmul`：为何左操作数必须是转置态 `lhsT`？

![Tensor Engine 128×128 脉动阵列微架构：Stationary 与 Moving 双流输入及 PSUM 累加输出](/assets/images/asst4/tensor_engine.png)

考察标准矩阵乘法 $C = A \times B$，其中 $A \in \mathbb{R}^{M \times K}$，$B \in \mathbb{R}^{K \times N}$，$C \in \mathbb{R}^{M \times N}$。内积计算 $C_{m,n} = \sum_{k=0}^{K-1} A_{m,k} B_{k,n}$ 需要沿着**收缩维度（Contraction Dimension）$K$** 将 $A$ 的列与 $B$ 的行一一相乘并规约。

在 $128 \times 128$ **权重驻留型（Stationary）脉动阵列**上，128 条 Partition 同时向阵列的 128 行喂入数据。为了让收缩维度 $K$ 同步映射到这 128 条硬件输入行上，**两个输入操作数都必须把收缩维 $K$ 放在第 0 维（Partition 维）**：

1. **Stationary 操作数**：必须传入转置后的 `lhsT` $= A^T$，形状为 $(P, F_s) = (K, M)$，硬件硬上限 **$K \le 128$、`TILE_M` $= M \le 128$**（`nl.tile_size.gemm_stationary_fmax`）。它沿 128 条 Partition 在最多 $M \le 128$ 拍内预装入 $128 \times 128$ PE 寄存器中驻留。
2. **Moving 操作数**：直接传入 `rhs` $= B$，形状为 $(P, F_m) = (K, N)$，硬件硬上限 **$K \le 128$、`TILE_N` $= N \le 512$**（`nl.tile_size.gemm_moving_fmax`）。它沿同一组 128 条 Partition 逐列（共 $N$ 拍）流式穿过脉动阵列，每拍与驻留的 $M$ 行并行做乘加。
3. **PSUM 输出**：形状为 $(P_{\text{out}}, F_{\text{out}}) = (M, N)$，硬上限 **$M \le 128,\; N \le 512$**，始终以 **FP32 精度**原地累加。

$$\underbrace{\text{lhsT} = A^T}_{[K \le 128,\; M \le 128]\;\text{(SBUF)}} \;\otimes_{\,\texttt{nisa.nc\_matmul}}\; \underbrace{\text{rhs} = B}_{[K \le 128,\; N \le 512]\;\text{(SBUF)}} \;=\; \underbrace{C = A \cdot B}_{[M \le 128,\; N \le 512]\;\text{(PSUM, FP32)}}$$

### 2.3 PSUM 2 MiB 的 8-Bank 精确几何与两条性能黄金法则

为什么 `gemm_moving_fmax` 恰好是 512？直接核对字节数即可一目了然：

$$\text{单满宽 FP32 PSUM Tile 体积} = 128 \times 512 \times 4\,\text{Bytes} = 262{,}144\,\text{Bytes} = 256\,\text{KiB}$$

$$\text{PSUM 物理 Bank 数} = \frac{2\,\text{MiB}}{256\,\text{KiB / Bank}} = \mathbf{8\,\text{Banks}}$$

硬件 PSUM 最多同时驻留 **8 个互不冲突的 $(128, 512)$ FP32 输出块**。这意味着当 Tensor Engine 正在向 Bank $i+1$ 累加下一块矩阵乘时，Vector Engine 可以并行地从 Bank $i$ 排空已完成累加的结果并融合 Bias 加法、数据类型转换或 MaxPool 写入 SBUF——从而实现 **Tensor Engine 与 Vector Engine 的全速流水线重叠**。

<div class="callout" markdown="1">
<strong>牢记两条贯穿 Part 1 与 Part 2 的性能黄金法则</strong>

1. **Moving 宽度填充法则**：向脉动阵列装填 `stationary`（$K \times M$）消耗约 $M \le 128$ 拍，随后流式送入 `moving`（$K \times N$）消耗 $N$ 拍。即便硬件配备双缓冲影子权重寄存器，**只要 $N < 128$，流式计算时间就无法盖住下一轮权重装填延迟**，脉动阵列会大面积空转（这正是 Part 2 小图 $W_{\text{out}} = 14$ 性能崩塌的根源）。工程上应尽量把 `moving` 的 Free 维打包填近 512（至少 $\ge 128$）。
2. **Output-Stationary 原地累加法则**：PSUM 支持零额外搬运代价的硬件 Read-Add-Write。务必将所有收缩循环（GEMM 的 $K$ 维、Conv2D 的 $C_{\text{in}}$ 通道块与 $R \times S$ 滤波器窗口）放在最内层，使每个输出块在 PSUM 中彻底累加完毕后**仅向 SBUF 排空一次**。
</div>

---

## 三、Part 1 深度工程拆解：向量流式搬运、`neuron-profile` 与矩阵转置（30 分 + 1 EC）

Part 1 代码位于 `part1/kernels.py`，测试入口为 `part1/run_benchmark.py`（先调用 `nki.baremetal(kernel)` 验证 `np.allclose` 正确性，再运行 `nki.benchmark(warmup=1, iters=10)` 报告 **p99 延迟**）。

### 3.1 Step 1（6 分）：`vector_add_tiled` — 128 通道并行度与 Partition 越界

针对 $M = 25{,}600$ 的 `float32` 向量执行 `a + b`，Starter Code 中默认 `ROW_CHUNK = 1`，每次迭代拷贝形状 `(ROW_CHUNK, 1)` 并调用 `nisa.tensor_scalar(a_tile, nl.add, b_tile)`（注：当第二操作数是 `(N, 1)` 列向量或常量标量时，`tensor_scalar` 比通用 `tensor_tensor` 更轻量）。对比三种 `ROW_CHUNK` 设置：

| `ROW_CHUNK` 配置 | 循环迭代次数 | `nisa.dma_copy` 总调用数 | 有效 Vector Lane 利用率 | 现象与硬件归因 |
| :---: | :---: | :---: | :---: | :--- |
| `1` | $25{,}600$ | **$76{,}800$ 次**（每轮 2 读 1 写） | $1 / 128 = \mathbf{0.78\%}$ | 127 条向量通道闲置；海量 DMA 描述符建立与指令发射开销彻底压垮执行时间（编译与运行耗时长达数分钟） |
| `128` | $200$ | **$600$ 次** | $128 / 128 = \mathbf{100\%}$ | 每次并行加载 128 元素到全部 128 个 SBUF Partition，激活全部 128 条 SIMD 通道并发相加，相比 `ROW_CHUNK=1` 提速数十至上百倍 |
| `256` | 编译失败 | — | — | 报错根源：`a_tile = nl.ndarray((256, 1), ..., buffer=nl.sbuf)` 请求的 Partition 维 $P = 256$ 超出了 NeuronCore 硬件上限 $P_{\max} = 128$（`nl.tile_size.pmax`） |

关于循环原语细节：`nl.affine_range` 声明各迭代之间**无循环携带依赖**（Loop-Carried Dependency），在常规编译模式下允许编译器大胆展开与跨引擎流水线调度；存在跨迭代依赖时则需使用 `nl.sequential_range`。尽管本实验通过 `@nki.compiler.skip_middle_end_transformations` 禁用了中端变换，正确区分二者依然是良好的 NKI 工程习惯。

### 3.2 Step 2a & 2b（4 + 5 分）：`vector_add_stream` — DMA 启动摊销与流水线反转

![未 Reshape 的 1D DMA 搬运：每次仅在 128 个 Partition 上各传 1 个元素，固定启动开销主导](/assets/images/asst4/non_reshaped_DMA.png)

![经 Reshape 构造 2D Tile 后的流式 DMA 搬运：沿 Free Dimension 连续突发传输以摊销启动成本](/assets/images/asst4/reshaped_DMA.png)

单次异步 `nisa.dma_copy` 搬运 $L$ 字节的耗时遵循经典的 **启动延迟-带宽模型**：

$$T_{\text{DMA}}(L) = T_{\text{setup}} + \frac{L}{B_{\text{eff}}}$$

在 `vector_add_stream` 中，我们将长度为 $M$ 的 1D 向量 `reshape` 为 `(128, M // 128)` 的 2D 矩阵（由于第二操作数不再是 `(128, 1)`，计算指令必须从 `nisa.tensor_scalar` 切换为 `nisa.tensor_tensor(a_tile, b_tile, op=nl.add)`）：

1. **Step 2a（$M = 25{,}600$，总数据仅 $100\,\text{KiB}$/向量）**：
   - 矩阵形状为 `(128, 200)`。初始 `FREE_DIM = 2` 时需切分 100 块、发起 **300 次 DMA**，每次仅搬 $1\,\text{KiB}$；
   - 选定最大整除值 **`FREE_DIM = 200`** 后，整条向量合并为 **1 个 `(128, 200)` Tile**，全场仅需 **3 次 DMA**（读 `a`、读 `b`、写 `out`）和 1 次 `tensor_tensor`，将 $T_{\text{setup}}$ 摊销到极致。
2. **Step 2b（$M = 256{,}000$，放大 $10\times$，每向量 $1\,\text{MiB}$）**：
   - 运行 `--profile_name stream_256k_fd2k`（`FREE_DIM = 2000`）与 `stream_256k_fd1k`（`FREE_DIM = 1000`），用 `neuron-profile view --output-format summary-text -n <name>.neff -s <name>.ntff` 读取 `dma_transfer_count` 与 `total_time`；
   - **反直觉实验现象**：`FREE_DIM = 1000` 的 DMA 次数翻倍（6 次 vs 3 次），但 `total_time` 反而比 `FREE_DIM = 2000` **更短**！

![neuron-profile GUI 时间轴示例：重点对照 DMA-E79、VectorE、Pending DMA Count 与 DMA Throughput 轨道](/assets/images/asst4/profiler_gui.png)

在端口转发（`-L 3001:localhost:3001 -L 8086:localhost:8086`）后打开 `neuron-profile` GUI（按任务书在 `View Settings` 中切换 `Instruction Type` 配色并关闭 `Show individual NeuronCore layout` 与 `Show expanded DMA`），原因立刻水落石出：

```text
情形 A: FREE_DIM = 2000 (1 个 1 MiB 超大 Tile, 共 3 次 DMA -> 完全串行!)
  DMA-Read  : [===== Load A (1 MiB) =====][===== Load B (1 MiB) =====]
  VectorE   :                                                         [== Add (1 MiB) ==]
  DMA-Write :                                                                            [==== Store Out (1 MiB) ====]
  -------------------------------------------------------------------------------------------------------------------> Time
  总耗时 T_2000 = T_load(A) + T_load(B) + T_add + T_store  (VectorE 与 DMA 零重叠!)

情形 B: FREE_DIM = 1000 (2 个 500 KiB 中等 Tile, 共 6 次 DMA -> 引擎间深度流水重叠!)
  DMA-Read  : [== Load A0 ==][== Load B0 ==][== Load A1 ==][== Load B1 ==]
  VectorE   :                               [= Add 0 =]                   [= Add 1 =]
  DMA-Write :                                          [== Store Out0 ==]            [== Store Out1 ==]
  -------------------------------------------------------------------------------------------------------------------> Time
  总耗时 T_1000 ≈ T_load(A0,B0) + max(T_load(A1,B1), T_add0 + T_store0) + T_add1 + T_store1
  当单块传输耗时远大于 T_setup 时，DMA-Read / VectorE / DMA-Write 并发重叠节省的隐藏时间
  远大于多出的 3 次 DMA 启动成本 -> T_1000 < T_2000 !
```

**这一步的核心洞察**：在多引擎加速器上，Tile 的 Free Dimension 存在明确的 U 型最优区间——**太小暴露指令与 DMA 启动开销，太大摧毁跨引擎流水线并抬高 SBUF 容量压力**。

### 3.3 Step 3（10 代码 + 5 报告 + 1 EC）：`matrix_transpose` 剖析与 `< 700 μs` 突围

基础任务要求将形状 `(M, N)` 的 FP32 矩阵转置为 `(N, M)`（保证 $M, N$ 均为 128 的倍数），在 `1024×1024` 上验证并测量耗时，且**唯一允许使用的计算指令是 `nisa.nc_transpose`**（禁止使用 `nisa.dma_transpose` 或 `nl.transpose`）。注意官方 `part1/kernels.py` 中输出分配使用 `buffer=nl.hbm`（README 代码片段写作 `nl.shared_hbm`，实际编写应以 Starter Code 中 `nl.hbm` 为准）。

#### 1. Roofline 定量证明：为什么转置严格属于 Memory-Bound？

- **零算术强度**：矩阵转置不执行任何浮点算术运算（$\text{FLOPs} = 0$），算术强度 $I = 0\,\text{FLOP/Byte}$。
- **最小 HBM 流量与单核带宽物理下界**：对 $M \times N$ 的 FP32 矩阵，至少读取 $4MN$ 字节并写回 $4MN$ 字节（总流量 $8MN$ 字节）：
  - $1024 \times 1024$ FP32：总流量 $= 8\,\text{MiB}$；
  - $4096 \times 4096$ FP32：总流量 $= 128\,\text{MiB}$。
  - Trainium2 单芯片 8 核合计 HBM 带宽约 $2.9\,\text{TB/s}$，折合单 NeuronCore 峰值约 **$360\,\text{GB/s}$**，因此 $4096 \times 4096$ 转置的绝对带宽物理下界为：
    $$T_{\min} = \frac{128\,\text{MiB}}{360\,\text{GB/s}} \approx \mathbf{373\,\mu\text{s}}$$
- **`neuron-profile` 实证特征**：剖析时间轴上，**DMA-E79 轨道几乎全程连续占满（Pending DMA Count 维持高位）**，而 **TensorE（`nc_transpose`）与 VectorE（`tensor_copy`）呈稀疏窄脉冲**，绝大部分时间处于等待 DMA 完成的空闲状态，确证其为典型 **Memory / DMA-Bound** 内核。

#### 2. Extra Credit（+1 分）：如何将 `4096×4096` 延迟压至 `< 700 μs`？

切记：**测量 EC 延迟时严禁加 `--profile_name`**（该参数会向编译器注入 `--disable-dge` 并插入性能埋点，导致耗时虚高）。

分析朴素 $128 \times 128$ 逐块转置在 $4096 \times 4096$ 上远超 $700\,\mu\text{s}$ 的两大元凶：
1. **碎裂 DMA 洪峰**：$32 \times 32 = 1{,}024$ 个 Tile 触发 **$2{,}048$ 次**独立 `nisa.dma_copy`，每次仅搬运 $64\,\text{KiB}$；
2. **致命的 HBM 短突发跨步访问**：行主序布局中，读取 `[m*128:(m+1)*128, n*128:(n+1)*128]` 时，每行仅连续读取 **$128 \times 4 = 512\,\text{B}$** 就必须跳步 $4096 \times 4 = 16\,\text{KiB}$，读写双向均严重浪费 HBM DRAM Row-Buffer 与突发宽度！

**破局方案（两条路径均可轻松进入 $400\text{–}550\,\mu\text{s}$ 区间）**：
- **路径 A（2D 宏分块合并突发，纯 `nc_transpose` 即可达标）**：在 SBUF 内按宏块 $(B_M \times 128,\; B_N \times 128)$ 调度（例如 $B_M = B_N = 8$，即 $1024 \times 1024$ 宏块，读写双缓合计占用 $8\,\text{MiB} \ll 28\,\text{MiB}$ SBUF）。沿连续列方向每次用单条长 DMA 读入整条 `(128, 1024)`（连续行突发长度从 512 B 暴增 **$8\times$ 至 4 KiB**），片上批量转置拼装为 `(128, 1024)` 输出条带后再用单条长 DMA 写回。总 DMA 次数从 **2,048 次锐减 $8\times$ 至 256 次**，同时保留 $4 \times 4 = 16$ 个外层宏块供 DMA 与 Tensor/Vector 引擎深度流水重叠。
- **路径 B（硬件原生 `nisa.dma_transpose`，EC 明确允许尝试其他 API）**：利用 DMA 引擎内置的硬件转置能力在 HBM↔SBUF 搬运途中直接完成局部转置，彻底卸载 Tensor Engine → PSUM → `tensor_copy` 路径，配合大块拼装写回可进一步逼近单核 HBM 带宽极限。

<details class="problem-details">
<summary>展开参考代码：Part 1 Step 3 基础实现（严格 <code>nc_transpose</code>）与 EC 2D 宏分块高速实现</summary>
<div class="details-body" markdown="1">

**1. 基础提交版（满足 10 分正确性要求，严格仅使用 `nisa.nc_transpose`）**：

```python
@nki.compiler.skip_middle_end_transformations
@nki.jit
def matrix_transpose(a_tensor):
    M, N = a_tensor.shape
    out = nl.ndarray((N, M), dtype=a_tensor.dtype, buffer=nl.hbm)
    tile_dim = nl.tile_size.pmax  # 128

    assert M % tile_dim == N % tile_dim == 0, "Matrix dimensions not divisible by tile dimension!"

    n_tiles_m = M // tile_dim
    n_tiles_n = N // tile_dim

    for m in nl.affine_range(n_tiles_m):
        for n in nl.affine_range(n_tiles_n):
            # 1. HBM -> SBUF 加载 128x128 输入块
            a_tile = nl.ndarray((tile_dim, tile_dim), dtype=a_tensor.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                src=a_tensor[m * tile_dim : (m + 1) * tile_dim,
                             n * tile_dim : (n + 1) * tile_dim],
                dst=a_tile,
            )

            # 2. Tensor Engine 执行 128x128 转置，结果强制输出到 PSUM
            t_psum = nisa.nc_transpose(a_tile)

            # 3. DMA 无法直读 PSUM，必须经由 tensor_copy 排空至 SBUF
            t_sbuf = nl.ndarray((tile_dim, tile_dim), dtype=a_tensor.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(src=t_psum, dst=t_sbuf)

            # 4. SBUF -> HBM 写回转置坐标 [n, m]
            nisa.dma_copy(
                src=t_sbuf,
                dst=out[n * tile_dim : (n + 1) * tile_dim,
                        m * tile_dim : (m + 1) * tile_dim],
            )

    return out
```

**2. EC 极速版骨架（2D 宏分块合并突发，将 4096×4096 DMA 次数骤降 8× 且行突发拉宽至 4 KiB）**：

```python
@nki.compiler.skip_middle_end_transformations
@nki.jit
def matrix_transpose_fast(a_tensor):
    M, N = a_tensor.shape
    out = nl.ndarray((N, M), dtype=a_tensor.dtype, buffer=nl.hbm)
    P = nl.tile_size.pmax  # 128

    assert M % P == N % P == 0, "Matrix dimensions not divisible by tile dimension!"

    # 选择整除的宏分块因子 (对 4096x4096: BM=8, BN=8 -> 1024x1024 宏块, SBUF 读写共占 8 MiB)
    BM = 8 if (M // P) % 8 == 0 else (4 if (M // P) % 4 == 0 else 1)
    BN = 8 if (N // P) % 8 == 0 else (4 if (N // P) % 4 == 0 else 1)

    for mb in nl.affine_range(M // (BM * P)):
        for nb in nl.affine_range(N // (BN * P)):
            # 1. 长突发加载 BM 条 (128, BN*128) 输入条带 (连续行宽 = BN*512 B = 4 KiB)
            in_buf = nl.ndarray((BM, P, BN * P), dtype=a_tensor.dtype, buffer=nl.sbuf)
            for i in nl.affine_range(BM):
                m0 = (mb * BM + i) * P
                n0 = nb * BN * P
                nisa.dma_copy(src=a_tensor[m0 : m0 + P, n0 : n0 + BN * P], dst=in_buf[i])

            # 2. 片上批量转置并重组为 BN 条 (128, BM*128) 连续输出条带
            out_buf = nl.ndarray((BN, P, BM * P), dtype=a_tensor.dtype, buffer=nl.sbuf)
            for j in nl.affine_range(BN):
                for i in nl.affine_range(BM):
                    t_psum = nisa.nc_transpose(in_buf[i, :, j * P : (j + 1) * P])
                    nisa.tensor_copy(src=t_psum, dst=out_buf[j, :, i * P : (i + 1) * P])

            # 3. 长突发写回 BN 条 (128, BM*128) 输出条带 (连续行宽 = BM*512 B = 4 KiB)
            for j in nl.affine_range(BN):
                n0 = (nb * BN + j) * P
                m0 = mb * BM * P
                nisa.dma_copy(src=out_buf[j], dst=out[n0 : n0 + P, m0 : m0 + BM * P])

    return out
```

</div>
</details>

---

## 四、Part 2 深度工程攻略：融合 Conv2D + MaxPool 全链路设计（70 分 + 5 EC）

Part 2 要求在 `part2/conv2d.py` 中实现 `fused_conv2d_maxpool(X, W, bias, pool_size=1)`，参数规范如下：
- `X`：`(batch_size, in_channels, input_height, input_width)`，保证 `in_channels % 128 == 0`；
- `W`：`(out_channels, in_channels, filter_height, filter_width)`，保证 `filter_height == filter_width`、`out_channels % 128 == 0`，且**保证完整权重可放入 SBUF**；
- `bias`：`(out_channels,)`；
- `pool_size`：`1`（无池化）或 `2`（$2\times 2$ 窗口且步长为 2），保证 `out_height = input_height - filter_height + 1`、`out_width = input_width - filter_width + 1` 均可被 `pool_size` 整除，且 `out_width <= nl.tile_size.gemm_moving_fmax`（即 $\le 512$）；
- 卷积固定 `stride = 1`、无需补零（输入已由外侧预先填充）。

### 4.1 数学推导：为什么“$R \times S$ 次移位矩阵乘法”在 Trainium2 上完胜 `im2col`？

标准 2D 卷积（`stride = 1, padding = 0`）对批次 $b$、输出通道 $c_{\text{out}}$、输出空间坐标 $(h, w)$ 的数学定义为：

$$Y[b, c_{\text{out}}, h, w] = \text{bias}[c_{\text{out}}] + \sum_{r=0}^{R-1}\sum_{s=0}^{S-1}\sum_{c_{\text{in}}=0}^{C_{\text{in}}-1} W[c_{\text{out}}, c_{\text{in}}, r, s]\cdot X[b, c_{\text{in}}, h+r, w+s]$$

将空间坐标 $(h, w)$ 展平为列索引，对每一组固定的滤波器偏移 $(r, s)$：
- 权重切片为 $W_{r, s} \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}}}$，其转置 $W_{r, s}^T \in \mathbb{R}^{C_{\text{in}} \times C_{\text{out}}}$ 恰好满足 `nisa.nc_matmul` 的 `stationary` 布局 `[K, M] = [C_in, C_out]`；
- 移位后的输入切片为 $X^{(r, s)}_b \in \mathbb{R}^{C_{\text{in}} \times (H_{\text{out}} W_{\text{out}})}$，元素为 $X[b, :, h+r, w+s]$，直接契合 `moving` 布局 `[K, N] = [C_in, spatial]`；
- 整个卷积严格等价于 $R \times S$ 次共享同一 PSUM 累加器的独立矩阵乘法之和：

$$Y_b = \left(\sum_{r=0}^{R-1}\sum_{s=0}^{S-1} W_{r, s}\, X^{(r, s)}_b\right) + \text{bias}\cdot \mathbf{1}^T$$

![基于空间移位的卷积到矩阵乘法映射：通过零拷贝移位切片复用 SBUF 中的原始输入图像](/assets/images/asst4/conv2d_matmul_diagram.png)

**与课堂经典 `im2col` 方案的存储代价对比**：
- 若采用 `im2col`，对 $3\times 3$ 卷积会将单张 FP32 输入（$49\,\text{MiB}$）膨胀 $9\times$ 到 **$441\,\text{MiB}$**，不仅绝无可能塞进 28 MiB SBUF，而且展开重排本身就会白白烧掉数倍 HBM 带宽；
- **空间移位矩阵乘法**直接在已驻留 SBUF 的输入行块上按 `x_sbuf[ic, :, h+r : ..., s : s + out_width]` 做**零拷贝切片**——**输入体积零膨胀**，且相邻输出行之间共享 $R - 1 = 2$ 行重叠输入数据，只要按高度宏块（Height Chunk）加载，就能实现接近 $100\%$ 的片上 SRAM 复用。

### 4.2 精确 SBUF 容量预算与最外层权重预转置

在决定任何分块大小之前，先对性能基准规格（$B=1, C_{\text{in}}=256, C_{\text{out}}=256, H_{\text{in}}=W_{\text{in}}=224, R=S=3 \implies H_{\text{out}}=W_{\text{out}}=222$）建立精确字节账本：

| 张量对象 | 完整维度 | `float32` 字节数 | `float16` 字节数 | SBUF 驻留与调度策略 |
| :--- | :--- | ---: | ---: | :--- |
| **权重 `W`** | $(256, 256, 3, 3)$ | **$2.25\,\text{MiB}$** | **$1.125\,\text{MiB}$** | **全程常驻 SBUF！** 在 `batch` 循环之外一次性加载并预转置为 `[n_ic, n_oc, R, S, 128, 128]` |
| **偏置 `bias`** | $(256,)$ | **$1\,\text{KiB}$** | **$0.5\,\text{KiB}$** | **全程常驻 SBUF**，按 128 切片为 `[n_oc, 128, 1]` |
| **整张输入 `X[b]`** | $(256, 224, 224)$ | **$49.0\,\text{MiB}$** | **$24.5\,\text{MiB}$** | FP32 远超 28 MiB SBUF $\implies$ **必须沿高度 $H$ 切分宏块（Height Chunking）** |
| **单个输入宏块**（$H_{\text{chunk}}$ 输出行需加载 $H_{\text{chunk}} + R - 1$ 行输入） | $(256, H_{\text{chunk}}+2, 224)$ | $H_{\text{chunk}}=16$: **$3.94\,\text{MiB}$**<br>$H_{\text{chunk}}=32$: **$7.44\,\text{MiB}$** | $1.97\,\text{MiB}$<br>$3.72\,\text{MiB}$ | 仅占 SBUF 的 14%–26%，为输出缓冲与 DMA 预取流水留出充足空间 |
| **单个输出通道宏块**（128 输出通道） | $(128, H_{\text{chunk}}, 222)$ | $H_{\text{chunk}}=16$: **$1.73\,\text{MiB}$**<br>（`pool=2` 缩至 $0.43\,\text{MiB}$） | $0.87\,\text{MiB}$<br>（`pool=2` 缩至 $0.22\,\text{MiB}$） | 整块攒齐后用单条长突发 DMA 写回 HBM |

**关键工程细节——权重预转置必须提到最外层**：
- `W` 在 HBM 中按 `(out_channels, in_channels, R, S)` 存放，切出 128 通道块后形状为 `(128_out, 128_in)`；
- 而 `nisa.nc_matmul(stationary, moving)` 要求 `stationary` 形状为 **`(128_in, 128_out)`**！
- 若把 `nisa.nc_transpose` 留在空间行循环内部，对 222 行输出就会把相同的 $2 \times 2 \times 9 = 36$ 个权重块无意义地重复转置 **222 次**（累计 $7{,}992$ 次冗余转置）！
- **正确做法**：在 `for b in nl.affine_range(batch_size)` **之前**一次性把 `W` 加载进 SBUF 并通过 `nc_transpose` + `tensor_copy` 预转置为 `W_T_sbuf[ic, oc, r, s]`，后续所有批次、所有高度块零开销直接送入脉动阵列。

### 4.3 循环顺序与双行打包（Row Packing）：把脉动宽度利用率翻倍

对比两种常见内层循环嵌套结构（设已位于第 `b` 张图、第 `hc` 个高度宏块内）：

| 循环顺序 | PSUM 排空回 SBUF 次数 | 输入与权重 SBUF 复用 | 架构评价 |
| :--- | :--- | :--- | :--- |
| **方案 A（Output-Stationary，强烈推荐）**：<br>`for oc` → `for t (row tile)` → `for ic` → `for r` → `for s`: `res_psum += nc_matmul(...)` | 每个输出 Tile 累加彻底完成后**仅排空 1 次** | 宏块内全部输入行与常驻权重 100% 命中 SBUF | **最优！** 最大限度利用 PSUM 硬件 Read-Add-Write，FP32 累加零中间舍入损失 |
| **方案 B（Weight-Outer）**：<br>`for r` → `for s` → `for ic` → `for oc` → `for t` | 需将部分和在 SBUF 中反复读改写 $R \cdot S \cdot N_{\text{ic}} = 18$ 次 | 每次固定一个权重块 | 产生 18× 额外 PSUM↔SBUF 搬运与向量加法，显著慢于方案 A |

**更进一步——双行打包（Row Packing）突破单行宽度瓶颈**：
观察 $224 \times 224$ 基准的输出宽度 $W_{\text{out}} = 222$：
- 若每次 `nc_matmul` 只算 1 行（`moving` 宽度 222），仅利用了 PSUM 512 宽度的 $222 / 512 = 43.4\%$，且每算 1 行就要重装全部 18 次 `stationary` 权重；
- 将**相邻 2 行打包为一个 `moving` 块**：
  $$2 \times 222 = \mathbf{444 \le 512} = \text{gemm\_moving\_fmax}$$
  单次装填 `stationary` 权重后连续流过 **444 列像素**，权重切换与 `nc_matmul` 指令发射次数直接**腰斩**，PSUM 宽度利用率从 **$43.4\%$ 跃升至 $86.7\%$**！
- **天作之合的融合对齐**：当 `pool_size == 2` 时，打包在一起的这相邻 2 行恰好正是 $2\times 2$ MaxPool 配对规约所需的偶数行与奇数行！累加结束瞬间即可在片上完成 $2\times 2$ 池化，直接产出 1 行池化结果。

### 4.4 片上算子融合（Conv2D + Bias + MaxPool）：零中间 HBM 落盘

![融合 Conv2D + MaxPool 计算流：在片上完成卷积累加、偏置加法与 2×2 最大池化后直接写回 HBM](/assets/images/asst4/fused_kernel.png)

当一个输出 Tile 在 `res_psum`（FP32，形状 `(128, rows_per_tile * out_width)`）中累加完成后，沿着以下零 HBM 落盘流水线直接产出最终结果：

1. **PSUM 排空 + Bias 广播加法 + Dtype 转换三合一**：
   利用 Vector Engine 支持**直接以 PSUM 为源操作数**的硬件特性，一步调用：
   ```python
   conv_flat = nisa.tensor_scalar(
       data=res_psum, op0=nl.add, operand0=bias_sbuf[oc], dtype=X.dtype
   )
   ```
   单条指令同时完成 PSUM → SBUF 排空、按通道广播 `+ bias`、以及 `float32` → `X.dtype` 类型转换，彻底省去多余的 `tensor_copy`！
2. **片上融合 $2 \times 2$ MaxPool（`pool_size == 2`）**：
   - **方法 1（单步双轴规约）**：将 `conv_flat` 重塑为 5D 视图 `(128, rows_per_tile // 2, 2, out_pool_width, 2)`，直接调用 `nisa.tensor_reduce(op=nl.max, data=conv_5d, axis=[2, 4], dtype=X.dtype)` 一步规约为 `(128, rows_per_tile // 2, out_pool_width)`；
   - **方法 2（两步纯向量最大，零步长约束备选）**：先沿行向做 `row_max = nisa.tensor_tensor(conv_3d[:, 0::2, :], conv_3d[:, 1::2, :], op=nl.maximum)`，再对 `row_max.reshape((128, pooled_rows, out_pool_width, 2))` 沿最后一轴做 `nisa.tensor_reduce(op=nl.max, ..., axis=[3])`（或偶奇列 `nl.maximum`）。若特定 NKI 版本对 5D 双轴规约报步长错误，切到方法 2 即可零损绕过。
3. **单条长突发 DMA 写回 HBM**：将整个高度宏块 `out_chunk_sbuf` 一次性写回 `X_out[b, oc*128:(oc+1)*128, ...]`。

### 4.5 性能阈值定量反推、`test_harness.py` 评分机制与 MFU 读法

`part2/test_harness.py` 使用 `nki.benchmark(warmup=5, iters=20)` 统计 **p99 延迟**，在 $B=1, C_{\text{in}}=C_{\text{out}}=256, R=S=3$ 上设定了四档精确门槛：

| 测试规格（`pool_size=1` 与 `2` 同门槛） | 数据类型 | 宽松线（95% 性能分） | 满分线（100% 性能分） | 总计算量（FLOPs） | 满分线对应最低有效算力 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **大图基准 $224\times 224$**（$H_{\text{out}}=W_{\text{out}}=222$） | `float32` | `4964 μs` | **`4596 μs`** | $58.12\,\text{GFLOPs}$ | **$\ge 12.65\,\text{TFLOP/s}$** |
| **大图基准 $224\times 224$**（$H_{\text{out}}=W_{\text{out}}=222$） | `float16` | `1365 μs` | **`1002 μs`** | $58.12\,\text{GFLOPs}$ | **$\ge 58.00\,\text{TFLOP/s}$** |
| **小图 EC $32\times 16$**（$H_{\text{out}}=30,\; W_{\text{out}}=14$） | `float32` | `110 μs` | **`110 μs`** | $0.495\,\text{GFLOPs}$ | **$\ge 4.50\,\text{TFLOP/s}$** |
| **小图 EC $32\times 16$**（$H_{\text{out}}=30,\; W_{\text{out}}=14$） | `float16` | `84 μs` | **`84 μs`** | $0.495\,\text{GFLOPs}$ | **$\ge 5.90\,\text{TFLOP/s}$** |

> **源码级细节提示**：查看 `part2/test_harness.py` 第 142 行与第 156 行可见，若延迟落在宽松线与满分线之间，stdout 打印文案写的是 `90% credit`，但 `get_performance_score()` 实际按 README 规则给予 **`total_score * 0.95`（95% 性能分）**。此外，必须先通过全部正确性测试（包括 `batch_size=4` 的多批次用例），`test_harness.py` 才会继续执行性能评测。

**从 4.59× 阈值比洞悉大图瓶颈**：
- 大图总计算量 $\text{FLOPs} = 2 \times 1 \times 256 \times 256 \times 3 \times 3 \times 222 \times 222 = 58{,}120{,}470{,}528 \approx \mathbf{58.12\,\text{GFLOPs}}$；
- FP32 与 FP16 满分阈值之比 $4596 / 1002 \approx \mathbf{4.59\times}$，精准映射了 NeuronCore-v3 Tensor Engine 上 FP16/BF16 原生吞吐约为 FP32 模式 **$4\times$** 的硬件特性！
- 这铁证了**大图基准是强 Compute-Bound（Tensor Engine 主导）**：任何打断脉动阵列连续满载发射的因素——重复转置权重、单行宽利用率低、零碎 DMA 阻塞、片上多余 `tensor_copy`——都会在 FP16 `1002 μs` 门槛前被无情放大。

![在 neuron-profile 的 Estimated MFU 面板中悬停读取曲线末端的 Cumulative Utilization 即为报告所需 MFU 值](/assets/images/asst4/mfu.png)

报告中需要分别汇报 `float16` 与 `float32` 的 **MFU（Model FLOPs Utilization）**：运行 `python3 test_harness.py --test_maxpool --profile my_conv` 生成 `.neff` 与 `.ntff` 后，用 `neuron-profile view` 打开 GUI，忽略顶部关于 benchmarking 参数的警告，直接在 `Estimated MFU` 区域将鼠标移至 **`Cumulative Utilization` 曲线最右端**读取最终累积 MFU。

### 4.6 Extra Credit（+5 分）：小图 $32\times 16$ 为何 MFU 暴跌？3D-Moving 如何 $30\times$ 逆转？

小图规格为 $B=1, C_{\text{in}}=C_{\text{out}}=256, H_{\text{in}}=32, W_{\text{in}}=16, R=S=3 \implies H_{\text{out}}=30,\; W_{\text{out}}=14$：

1. **单行实现的灾难**：若沿用每轮算 1 行的逻辑，`moving` 的宽度只有 **$W_{\text{out}} = 14$**！脉动阵列装填 `stationary` 需要约 128 拍，有效计算却只有 14 拍，阵列宽度利用率跌至 $14 / 512 = \mathbf{2.7\%}$，同时被迫执行 $30 \times 36 = 1{,}080$ 次极窄矩阵乘，延迟往往飙升至 $250\text{–}400\,\mu\text{s}$，彻底无缘 `84 μs`（FP16）/ `110 μs`（FP32）的 EC 线。
2. **3D-Moving 终极解法**：算出整张小图输出的总像素数：
   $$H_{\text{out}} \times W_{\text{out}} = 30 \times 14 = \mathbf{420 \le 512} = \text{gemm\_moving\_fmax}$$
   整张输入特征图仅占 $256 \times 32 \times 16 \times 4\,\text{B} = 512\,\text{KiB}$，可直接**一次性 DMA 加载进 SBUF**！关键在于 **`nisa.nc_matmul` 原生支持高维（$>2\text{D}$）`moving` 操作数**——只要第 0 维满足 $P \le 128$ 且所有自由维度之积 $\prod F_i \le 512$，硬件会自动将其展平流式送入脉动阵列：
   ```python
   # x_sbuf[ic] 形状为 (128, 32, 16)
   # 切片 (128, 30, 14) 的总 Free 维 = 30 * 14 = 420 <= 512 -> 整张图一次算完！
   res_psum += nisa.nc_matmul(
       stationary=W_T_sbuf[ic, oc, r, s],            # (128_in, 128_out)
       moving=x_sbuf[ic, :, r : r + 30, s : s + 14], # (128_in, 30, 14) 3D moving!
   )
   ```
3. **统一自适应公式通杀大小图**：动态计算单个 PSUM Tile 打包的最大输出行数 `rows_per_tile = min(out_height, 512 // out_width)`（当 `pool_size == 2` 时确保为偶数）：
   - 对大图（$H_{\text{out}}=222, W_{\text{out}}=222$）：自动得到 **`rows_per_tile = 2`**（$2 \times 222 = 444 \le 512$，双行打包）；
   - 对小图（$H_{\text{out}}=30, W_{\text{out}}=14$）：自动得到 **`rows_per_tile = 30`**（$30 \times 14 = 420 \le 512$，全图单 Tile 3D-Moving，将 $1{,}080$ 次窄矩阵乘骤减 **$30\times$ 至仅 $36$ 次满宽矩阵乘**）！

<details class="problem-details">
<summary>展开参考代码：Part 2 完整工程架构（权重预转置 + 高度宏块含尾块支持 + 自适应 3D-Moving + 融合 Bias &amp; MaxPool）</summary>
<div class="details-body" markdown="1">

下面给出经过完整硬件约束校验的 `part2/conv2d.py` 实现蓝图。它同时整合了：（1）最外层一次性权重预转置；（2）支持任意非整除余数的固定大高度宏块（如 $H_{\text{chunk}} = 16$，将 $224\times 224$ 的 Halo 重复加载压降至最低）；（3）自适应 `rows_per_tile` 统一覆盖大图双行打包与小图全图 3D-Moving；（4）PSUM 直接融合 Bias 与 dtype 转换，零中间 HBM 流量完成 $2\times 2$ MaxPool。

```python
import numpy as np
import math

import neuronxcc.nki as nki
import neuronxcc.nki.language as nl
import neuronxcc.nki.isa as nisa


@nki.compiler.skip_middle_end_transformations
@nki.jit
def fused_conv2d_maxpool(X, W, bias, pool_size=1):
    batch_size, in_channels, input_height, input_width = X.shape
    out_channels, in_channels_, filter_height, filter_width = W.shape
    out_channels_ = bias.shape[0]

    assert (
        in_channels_ == in_channels and out_channels_ == out_channels
    ), f"Shape mismatch. {in_channels}, {in_channels_}, {out_channels}, {out_channels_}"

    out_height = input_height - filter_height + 1
    out_width = input_width - filter_width + 1
    out_pool_height = out_height // pool_size
    out_pool_width = out_width // pool_size

    P = nl.tile_size.pmax                  # 128
    F_MAX = nl.tile_size.gemm_moving_fmax  # 512

    assert in_channels % P == out_channels % P == 0
    assert F_MAX >= out_width

    X_out = nl.ndarray(
        shape=(batch_size, out_channels, out_pool_height, out_pool_width),
        dtype=X.dtype,
        buffer=nl.hbm,
    )

    n_tiles_c_in = in_channels // P
    n_tiles_c_out = out_channels // P

    # ------------------------------------------------------------------
    # 阶段 1：最外层一次性加载 bias 与 W，并预转置权重为 stationary 布局
    #   W_T_sbuf 形状: (n_tiles_c_in, n_tiles_c_out, R, S, 128_in, 128_out)
    # ------------------------------------------------------------------
    bias_sbuf = nl.ndarray((n_tiles_c_out, P, 1), dtype=bias.dtype, buffer=nl.sbuf)
    for oc in nl.affine_range(n_tiles_c_out):
        nisa.dma_copy(src=bias[oc * P : (oc + 1) * P], dst=bias_sbuf[oc])

    W_T_sbuf = nl.ndarray(
        (n_tiles_c_in, n_tiles_c_out, filter_height, filter_width, P, P),
        dtype=W.dtype,
        buffer=nl.sbuf,
    )
    for oc in nl.affine_range(n_tiles_c_out):
        w_chunk = nl.ndarray(
            (P, in_channels, filter_height, filter_width),
            dtype=W.dtype,
            buffer=nl.sbuf,
        )
        nisa.dma_copy(src=W[oc * P : (oc + 1) * P, :, :, :], dst=w_chunk)
        for ic in nl.affine_range(n_tiles_c_in):
            for r in nl.affine_range(filter_height):
                for s in nl.affine_range(filter_width):
                    w_t_psum = nisa.nc_transpose(
                        w_chunk[:, ic * P : (ic + 1) * P, r, s]
                    )
                    nisa.tensor_copy(src=w_t_psum, dst=W_T_sbuf[ic, oc, r, s])

    # ------------------------------------------------------------------
    # 阶段 2：自适应计算每个 PSUM Tile 打包的输出行数 (rows_per_tile)
    #   • 224x224 (out_w=222): rows_per_tile = 2  (2*222 = 444 <= 512)
    #   • 32x16   (out_w=14):  rows_per_tile = 30 (30*14 = 420 <= 512, 整图单 Tile!)
    # ------------------------------------------------------------------
    rows_per_tile = min(out_height, F_MAX // out_width)
    if pool_size == 2 and rows_per_tile > 2 and (rows_per_tile % 2 != 0):
        rows_per_tile -= 1
    while out_height % rows_per_tile != 0 or (
        pool_size == 2 and rows_per_tile % 2 != 0
    ):
        rows_per_tile -= 1

    # 外层高度宏分块：对大图选择 ~16 行/块以大幅降低 Halo 重复加载 (处理末尾尾块)
    # 对小图 (rows_per_tile == out_height) 自动退化为单个宏块整图加载
    target_chunk_rows = 16 if input_width >= 128 else out_height
    tiles_per_full_chunk = max(1, target_chunk_rows // rows_per_tile)
    full_chunk_out_rows = min(out_height, tiles_per_full_chunk * rows_per_tile)
    n_full_chunks = out_height // full_chunk_out_rows
    tail_out_rows = out_height - n_full_chunks * full_chunk_out_rows

    # 构造高度宏块列表 (编译期常量展开，避免动态变长分配)
    chunk_specs = [
        (hc * full_chunk_out_rows, full_chunk_out_rows)
        for hc in range(n_full_chunks)
    ]
    if tail_out_rows > 0:
        chunk_specs.append((n_full_chunks * full_chunk_out_rows, tail_out_rows))

    # ------------------------------------------------------------------
    # 阶段 3：主计算流水线（Batch -> Height Chunk -> Out Channel -> Tile）
    # ------------------------------------------------------------------
    for b in nl.affine_range(batch_size):
        for h_out_start, chunk_out_rows in chunk_specs:
            chunk_in_rows = chunk_out_rows + filter_height - 1
            n_tiles_h = chunk_out_rows // rows_per_tile

            # 3.1 批量加载当前高度宏块的全部输入通道 (含 R-1 行 Halo 边界)
            x_sbuf = nl.ndarray(
                (n_tiles_c_in, P, chunk_in_rows, input_width),
                dtype=X.dtype,
                buffer=nl.sbuf,
            )
            for ic in nl.affine_range(n_tiles_c_in):
                nisa.dma_copy(
                    src=X[
                        b,
                        ic * P : (ic + 1) * P,
                        h_out_start : h_out_start + chunk_in_rows,
                        :,
                    ],
                    dst=x_sbuf[ic],
                )

            # 3.2 Output-Stationary PSUM 累加 + 片上融合 Bias & MaxPool
            for oc in nl.affine_range(n_tiles_c_out):
                out_chunk_sbuf = nl.ndarray(
                    (P, chunk_out_rows // pool_size, out_pool_width),
                    dtype=X.dtype,
                    buffer=nl.sbuf,
                )

                for t in nl.affine_range(n_tiles_h):
                    h_local = t * rows_per_tile

                    # PSUM 累加器必须始终保持高精度 FP32
                    res_psum = nl.zeros(
                        (P, rows_per_tile * out_width),
                        dtype=nl.float32,
                        buffer=nl.psum,
                    )

                    # 最内层收缩维循环：全部输入通道块 x 滤波器空间窗口 (r, s)
                    for ic in nl.affine_range(n_tiles_c_in):
                        for r in nl.affine_range(filter_height):
                            for s in nl.affine_range(filter_width):
                                # 直接传递 3D moving 切片 (128_in, rows_per_tile, out_width)
                                x_slice = x_sbuf[
                                    ic,
                                    :,
                                    h_local + r : h_local + r + rows_per_tile,
                                    s : s + out_width,
                                ]
                                res_psum += nisa.nc_matmul(
                                    stationary=W_T_sbuf[ic, oc, r, s],
                                    moving=x_slice,
                                )

                    # 3.3 一步完成 PSUM->SBUF 排空 + Bias 广播加法 + dtype 转换
                    conv_flat = nisa.tensor_scalar(
                        data=res_psum,
                        op0=nl.add,
                        operand0=bias_sbuf[oc],
                        dtype=X.dtype,
                    )

                    # 3.4 融合 MaxPool 并写入输出宏块缓冲
                    if pool_size == 1:
                        conv_3d = conv_flat.reshape((P, rows_per_tile, out_width))
                        nisa.tensor_copy(
                            src=conv_3d,
                            dst=out_chunk_sbuf[:, h_local : h_local + rows_per_tile, :],
                        )
                    else:
                        pooled_rows = rows_per_tile // 2
                        p_start = h_local // 2
                        conv_5d = conv_flat.reshape(
                            (P, pooled_rows, 2, out_pool_width, 2)
                        )
                        pooled_tile = nisa.tensor_reduce(
                            op=nl.max,
                            data=conv_5d,
                            axis=[2, 4],
                            dtype=X.dtype,
                        )
                        nisa.tensor_copy(
                            src=pooled_tile,
                            dst=out_chunk_sbuf[:, p_start : p_start + pooled_rows, :],
                        )

                # 3.5 单条大突发 DMA 将整个高度宏块写回 HBM
                nisa.dma_copy(
                    src=out_chunk_sbuf,
                    dst=X_out[
                        b,
                        oc * P : (oc + 1) * P,
                        h_out_start // pool_size : (h_out_start + chunk_out_rows) // pool_size,
                        :,
                    ],
                )

    return X_out
```

**编译期调优补注**：
1. 上述 `chunk_specs` 是编译期确定的 Python 列表（对 $224\times 224$ 展开为 13 个 16 行主块 + 1 个 14 行尾块），NKI 会为所有主块生成一致的固定形状指令，同时把 Halo 重复加载次数从 37 次（按整除 6 行分块）削减至仅 **14 次**，进一步节省输入 HBM 带宽。若希望压缩编译后指令体大小，也可改用 `for hc in nl.affine_range(n_full_chunks)` 处理全部主块，再在循环后单独处理 1 个尾块。
2. 当 `pool_size == 1` 且 `n_tiles_h == 1`（例如小图 3D-Moving 全图单 Tile）时，可直接将 `conv_flat.reshape(...)` 作为 `nisa.dma_copy` 的 `src` 写回 HBM，省掉最后一次片上 `tensor_copy`，在小图 `84 μs` FP16 冲刺中能直接省下数微秒关键延迟！

</div>
</details>

---

## 五、NKI 实战高频陷阱、渐进式调试法与 Writeup 得分清单

### 5.1 七大高频 Bug 与性能陷阱诊断表

| 陷阱类别 | 典型报错或异常症状 | 硬件/编译器根因 | 标准修正方案 |
| :--- | :--- | :--- | :--- |
| **1. DMA 直连 PSUM** | 编译报错，拒绝 `dma_copy` 操作 PSUM | 硬件上 DMA 引擎仅连接 HBM↔SBUF，与 PSUM 无物理通路 | 先经 `nisa.tensor_copy` 或 `nisa.tensor_scalar` 排空至 SBUF，再 DMA 写回 HBM |
| **2. FP16 PSUM 累加器** | FP32 正常，切 FP16 后数值严重漂移或编译拒绝 | 脉动阵列累加器原生要求 **FP32 PSUM**；单像素累加 $256\times 9 = 2304$ 项极易在 FP16 下溢出 | `res_psum` 永远声明 `dtype=nl.float32`，排空回 SBUF 时再转换为 `X.dtype` |
| **3. 混淆引用重绑定与原地写入** | 循环结束后输出张量全为未初始化垃圾值 | `x = nl.load(...)` 仅重绑定 Python 局部变量，并未写入外层数组 | 优先使用带 `dst=` 参数的 `nisa` 指令，或显式切片赋值 `x[...] = ...` |
| **4. 嵌套切片与 `nl.arange()`** | 写出 `x_sbuf[ic][:, h:h+2, s:s+w]` 报前端解析错 | NKI 前端不支持链式嵌套切片与 `nl.arange()` | 合并为单次多维切片 `x_sbuf[ic, :, h:h+2, s:s+w]`；复杂索引统一用 `nl.mgrid` |
| **5. 带着 `--profile` 测最终耗时** | 优化完全到位但延迟莫名高出 10%–20% | `--profile` 强制附加 `--disable-dge` 并插入追踪探针 | 性能验收务必在**不带 `--profile` / `--profile_name`** 模式下运行 |
| **6. 嵌套函数 / `math.*` / Block Dim** | 神秘编译失败或触发非预期降级 | NKI JIT 要求纯模块级函数、`op=nl.*` 操作码，且不鼓励使用纯软件 Block Dim | 所有辅助函数定义在模块顶层；算子只传 `nl.*`；用 Free Dim 或张量列表代替 Block Dim |
| **7. 迷信 `--simulate` 忽视真机差异** | CPU 模拟通过但真机 `baremetal` 数值不符或报错 | `nki.simulate_kernel`（支持 `nl.device_print`）与真机硬件存在细微语义差异 | 用 `--simulate` 快速定位索引与形状 Bug，真机疑难排查改用返回中间张量比对 |

### 5.2 官方推荐的五步渐进式开发路线

不要试图一次性写出带 3D-Moving 和 MaxPool 的最终形态。严格按 `part2/test_harness.py` 的用例梯度推进：
1. **阶段 1（跑通小图纯卷积）**：先支持 $32\times 16$、无 bias、无 maxpool，必要时配合 `python3 test_harness.py --simulate` 用 `nl.device_print` 核对中间数值；
2. **阶段 2（扩展大图高度分块）**：引入 Height Chunking 处理超出 28 MiB SBUF 的 $224\times 224$ 输入，跑通前两项正确性测试；
3. **阶段 3（接入 Bias 融合）**：把 `bias` 预加载进 SBUF 并在 PSUM 排空时融合加法，拿下第 3 项正确性测试；
4. **阶段 4（融合 MaxPool）**：加上 `--test_maxpool`，完成片上 $2\times 2$ 规约，拿满全部 10 分正确性；
5. **阶段 5（Profiler 驱动调优与 EC）**：抓取 `.neff`/`.ntff`，检查 Tensor Engine 空闲间隙，依次落地**最外层权重预转置 → Output-Stationary → 双行打包 → 高度宏块 → 3D-Moving**，并在无 `--profile` 模式下验证全部 p99 延迟线。

### 5.3 Writeup 报告（30 分）与提交检查清单

- **`writeup.pdf`（Gradescope 提交，共 30 分）**：
  - **Part 1（20 分）**：记录 Step 1（`ROW_CHUNK = 1` vs `128` 耗时与加速归因，`256` 报错一句话解释）、Step 2a（`FREE_DIM = 2` vs `200` 耗时与多组加速比）、Step 2b（`FREE_DIM = 2000` vs `1000` 的 `total_time`、`dma_transfer_count` 以及基于 `neuron-profile` 的流水线解释）、Step 3（`1024×1024` 耗时、Memory-Bound 理论与 Profiler 双重证明；若做 EC 则补充 `4096×4096` 瓶颈剖析与 `< 700 μs` 优化说明）。
  - **Part 2（10 分）**：简明阐述 Conv2D + MaxPool 的张量布局、SBUF/PSUM 分块策略与融合方案；展示逐轮优化思路；**必须附上 `float16` 与 `float32` 两种精度下的实测 MFU 值**；若冲刺小图 EC，须对比大小图 MFU 差异并阐明 3D-Moving 优化原理。
- **代码打包（`sh create_submission.sh` 生成 `asst4.tar.gz`）**：提交前用 `tar -tzf asst4.tar.gz` 确认压缩包内同时包含修改后的 `kernels.py` 与 `conv2d.py`。

---

## 六、高阶工程自测思考题（可展开深度解析）

先尝试不看答案独立列式手算，再展开核对完整工程推导。

<details class="problem-details">
<summary>自测题 1：28 MiB SBUF 容量上限下的双缓冲最大高度分块 $H_{\text{chunk}}$ 与 Halo 读放大系数推导</summary>
<div class="details-body" markdown="1">

**题目**：在 $C_{\text{in}} = C_{\text{out}} = 256$、$H_{\text{in}} = W_{\text{in}} = 224$、$R = S = 3$、`float32`、`pool_size = 1` 下：
1. 若转置后的权重 `W_T_sbuf` 全程常驻 SBUF，并同时为输入宏块（含 256 输入通道）与单个输出通道块（128 输出通道）各保留**双缓冲**（2 份）以隐藏 DMA 延迟，理论上 $H_{\text{chunk}}$ 最大能取多少行？
2. 当 $H_{\text{chunk}}$ 从 $2$ 增大到 $32$ 时，由 $R - 1 = 2$ 行 Halo 边界引起的 HBM 输入读放大系数从多少降至多少？

**解析**：

1. **SBUF 精确字节方程**：
   - SBUF 总容量：$28\,\text{MiB} = 29{,}360{,}128\,\text{Bytes}$。
   - 常驻权重 `W_T_sbuf`：$256 \times 256 \times 3 \times 3 \times 4 = 2{,}359{,}296\,\text{Bytes} = 2.25\,\text{MiB}$（`bias_sbuf` 仅 $1\,\text{KiB}$，可忽略）。
   - 剩余可用双缓冲空间：$28 - 2.25 = 25.75\,\text{MiB} = 27{,}000{,}832\,\text{Bytes}$。
   - 单份输入宏块（$H_{\text{chunk}} + 2$ 行输入）：
     $$S_{\text{in}}(H_{\text{chunk}}) = 256 \times (H_{\text{chunk}} + 2) \times 224 \times 4 = 229{,}376\,(H_{\text{chunk}} + 2)\,\text{Bytes}$$
   - 单份输出通道宏块（128 输出通道，$H_{\text{chunk}}$ 行输出）：
     $$S_{\text{out}}(H_{\text{chunk}}) = 128 \times H_{\text{chunk}} \times 222 \times 4 = 113{,}664\,H_{\text{chunk}}\,\text{Bytes}$$
   - 代入双缓冲约束 $2\,[S_{\text{in}}(H_{\text{chunk}}) + S_{\text{out}}(H_{\text{chunk}})] \le 27{,}000{,}832$：
     $$686{,}080\,H_{\text{chunk}} + 917{,}504 \le 27{,}000{,}832 \implies H_{\text{chunk}} \le \lfloor 38.01 \rfloor = \mathbf{38\,\text{行}}$$
   - 预留临时向量缓冲与编译器对齐余量后，$H_{\text{chunk}} \in [16, 32]$ 是兼顾安全边界与高复用的最佳区间。

2. **Halo 行读放大系数**：
   - 222 行输出切分为 $N_c = \lceil 222 / H_{\text{chunk}} \rceil$ 个宏块，每块需读 $H_{\text{chunk}} + 2$ 行，总加载输入行数 $\approx 222 + 2 N_c$，相对原始 224 行的读放大系数为：
     $$\text{Read Amplification} = \frac{222 + 2 N_c}{224} \approx 1 + \frac{2}{H_{\text{chunk}}}$$
   - 当 $H_{\text{chunk}} = 2$ 时：$N_c = 111$，读放大系数 $= \frac{444}{224} = \mathbf{1.98\times}$（几乎把整张输入图白白重读了两遍）；
   - 当 $H_{\text{chunk}} = 32$ 时：$N_c = 7$，读放大系数 $= \frac{236}{224} = \mathbf{1.05\times}$（额外 Halo 读流量被压至仅 $5\%$）。

</div>
</details>

<details class="problem-details">
<summary>自测题 2：脉动阵列权重装填延迟隐藏阈值——为何 Moving Free Dim 必须 $\ge 128$？</summary>
<div class="details-body" markdown="1">

**题目**：在 $128\times 128$ 权重驻留脉动阵列上，假设向阵列预装一个 $(128, 128)$ 的 `stationary` 块需要 $T_{\text{load\_w}} = 128$ 拍，流式扫过宽度为 $F_m$ 的 `moving` 块需要 $F_m$ 拍，且硬件配备**双缓冲影子权重寄存器**（允许在当前 `moving` 执行的 $F_m$ 拍内在后台并行预装下一块权重）。
1. 推导完全隐藏权重装填延迟的最小 $F_m$；
2. 分别计算 $F_m = 14$（小图单行）、$F_m = 222$（大图单行）、$F_m = 420$（小图 3D-Moving）的稳态时间利用率。

**解析**：

1. **完全隐藏条件**：稳态下每执行一次 `nc_matmul` 耗时 $\max(T_{\text{load\_w}}, F_m) = \max(128, F_m)$ 拍，其中有效计算为 $F_m$ 拍。要彻底掩盖下一轮权重装填，必须满足：
   $$F_m \ge T_{\text{load\_w}} = \mathbf{128}$$
2. **各配置稳态利用率 $\eta(F_m) = \frac{F_m}{\max(128, F_m)}$**：
   - **$F_m = 14$（小图单行）**：$\eta = 14 / 128 = \mathbf{10.9\%}$！即使有影子权重寄存器，阵列仍有 $89.1\%$ 的时间停顿等权重，叠加 PSUM 排空与发射开销后实测 MFU 会跌入个位数；
   - **$F_m = 222$（大图单行）**：$\eta = 100\%$（权重装填已被隐藏，但双行打包至 $F_m = 444$ 可将权重切换与 `nc_matmul` 指令发射频次再砍半，缓解前端发射与 PSUM 排空压力）；
   - **$F_m = 420$（小图 3D-Moving）**：$\eta = 100\%$，且全图仅需 36 次权重装填即可完成全部卷积。

</div>
</details>

<details class="problem-details">
<summary>自测题 3：为何 <code>test_harness.py</code> 中“含 MaxPool”与“不含 MaxPool”共用完全相同的延迟阈值（<code>1002 μs</code> / <code>4596 μs</code>）？</summary>
<div class="details-body" markdown="1">

**题目**：以 $B=1, C_{\text{in}}=C_{\text{out}}=256, H_{\text{in}}=W_{\text{in}}=224, R=S=3, \text{pool\_size}=2$、`float16`（2 B/elem）为例，对比**未融合**与**片上融合**的 HBM 总流量与 Roofline 算术强度，解释为何融合 MaxPool 后几乎不增加任何端到端延迟。

**解析**：

1. **HBM 流量精确账本（FP16）**：
   - 输入 `X`：$256 \times 224 \times 224 \times 2 = 24.50\,\text{MiB}$；
   - 权重 `W`：$256 \times 256 \times 9 \times 2 = 1.125\,\text{MiB}$；
   - 中间卷积特征图 `Y_conv`：$256 \times 222 \times 222 \times 2 = 24.06\,\text{MiB}$；
   - 最终池化特征图 `Y_pool`：$256 \times 111 \times 111 \times 2 = 6.02\,\text{MiB}$。
   - **未融合总流量**（读 X + 读 W + 写 `Y_conv` + 读 `Y_conv` + 写 `Y_pool`）：$24.50 + 1.125 + 24.06 + 24.06 + 6.02 = \mathbf{79.77\,\text{MiB}}$；
   - **融合后总流量**（读 X + 读 W + 写 `Y_pool`）：$24.50 + 1.125 + 6.02 = \mathbf{31.65\,\text{MiB}}$（**净省 $48.12\,\text{MiB}$，HBM 流量暴降 $60.3\%$**！）。
2. **Roofline 算术强度与异构引擎并发真相**：
   - 独立 $2\times 2$ MaxPool 每 4 个元素执行 3 次比较（共 $9.46\,\text{M Ops}$）却消耗 $30.08\,\text{MiB}$ HBM 流量，算术强度仅 **$\approx 0.30\,\text{Op/Byte}$**，是极端 Memory-Bound 算子，单独启动至少多花 $\sim 88\,\mu\text{s}$ 及内核启动开销；
   - 融合 Conv2D + MaxPool 的算术强度高达：
     $$I_{\text{fused}} = \frac{58.12 \times 10^9\,\text{FLOPs}}{31.65\,\text{MiB} \approx 33.18\,\text{MB}} \approx \mathbf{1{,}751\,\text{FLOP/Byte}}$$
   - **延迟不变甚至略快的双重原因**：
     1. 卷积在 **Tensor Engine** 上处于强 Compute-Bound 状态时，**Vector Engine** 原本大面积闲置；融合后 $2\times 2$ MaxPool 在 Vector Engine 上与下一块的 Tensor Engine 卷积并行执行，完全被隐藏在关键路径之下；
     2. 融合后 HBM 写回数据量从 $24.06\,\text{MiB}$ 骤降 $4\times$ 至 $6.02\,\text{MiB}$，大幅减轻 DMA 写队列压力——因此写得好的融合内核延迟不仅不慢，往往还与纯 Conv2D 持平甚至更快！

</div>
</details>

<details class="problem-details">
<summary>自测题 4：在 <code>4096×4096</code> 矩阵转置 EC 中，为什么宏分块尺寸 $(B_M, B_N)$ 不是越大越好（例如直接设 $B_M = 16, B_N = 16$ 反而可能变慢甚至爆 SBUF）？</summary>
<div class="details-body" markdown="1">

**解析**：这是 Part 1 Step 2b 权衡定律在 2D 内存带宽型内核上的直接延伸，同时受制于 **SBUF 容量壁垒** 与 **跨引擎流水线粒度** 两道硬约束：

1. **SBUF 容量核算**：单个 $(B_M \times 128,\; B_N \times 128)$ FP32 宏块在 SBUF 中需要同时存放输入 `in_buf` 与转置重组后的 `out_buf`，总占用为：
   $$S_{\text{SBUF}}(B_M, B_N) = 2 \times (B_M \cdot 128) \times (B_N \cdot 128) \times 4\,\text{Bytes} = 128\,B_M B_N\,\text{KiB}$$
   - 若取 $B_M = B_N = 16$（$2048 \times 2048$ 宏块）：单份双缓冲区就高达 $128 \times 256\,\text{KiB} = \mathbf{32\,\text{MiB} > 28\,\text{MiB}}$，直接触发 **SBUF 容量溢出（OOM / Spill）**！
   - 即便取 $B_M = 16, B_N = 8$（占 $16\,\text{MiB}$），剩余 SBUF 空间已不足以容纳双缓冲（$2 \times 16 = 32\,\text{MiB} > 28\,\text{MiB}$），编译器无法在后台并行预取下一个宏块。
2. **HBM 突发收益边际递减与流水线深度**：
   - 当 $B_M = B_N = 8$ 时，单行连续突发长度已达 $8 \times 128 \times 4 = 4\,\text{KiB}$（已远超 DRAM Row-Buffer 与总线突发饱和点），继续拉长突发的带宽收益微乎其微；
   - 与此同时，$(B_M, B_N) = (8, 8)$ 仅占用 $8\,\text{MiB}$ SBUF（留足空间支持多宏块并发流水），并将 $4096\times 4096$ 切分为 $4 \times 4 = 16$ 个外层宏块，使 DMA-Read、TensorE/VectorE 转置与 DMA-Write 三个阶段能够像工厂流水线一样充分重叠。

</div>
</details>

---

## 七、延伸阅读与前后课程衔接

- **理论前置**：回看 **[Lecture 10（硬件专用化与 AI 芯片）](../lec10-accelerators/)** 理解脉动阵列如何以极低控制面积换取高能效算力；回看 **[Lecture 11（专用 AI 硬件编程模型）](../lec11-proghardware/)** 对照 NKI、Triton 与显式 Tile 抽象的设计哲学；回看 **[Written Assignment 3（专用硬件局部性与 Line Buffer）](../written3/)** 巩固 Halo 边界与片上缓冲复用推导。
- **横向演进**：将本实验的软件显式 SBUF/PSUM 编程与 **[Asst 3（NVIDIA GPU CUDA 渲染器）](../lab-asst3/)** 的 SIMT Shared Memory 分块对照，并向 **[Asst 5（2026 前沿 GPU / AI Kernels）](../lab-asst5-kernels/)** 延伸，体会“片上 SRAM 分块 + 异步流水线重叠 + 算子融合”如何成为贯穿 Conv2D、GEMM 与 FlashAttention 的统一底层法则。
