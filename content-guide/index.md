<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">模块 I · 多核、SIMD 与 GPU（L01–L08）</div>
    <p>从功耗墙与 CPU 超标量/AVX/SMT 出发，打通 ISPC（SPMD on SIMD）、并行四步法、Work-Stealing、缓存局部性、GPU SIMT 调度与 Blelloch Scan 原语。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">模块 II · AI 加速器与集群（L09–L13）</div>
    <p>拆解大模型推理 Roofline（Prefill/Decode）、Tensor Core / TPU / Trainium2 矩阵引擎、NKI/Triton Tile 显式 DMA、集群 DP/TP/PP/EP 映射与自动编译调优。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">模块 III · 一致性与并发同步（L14–L18）</div>
    <p>夯实共享内存系统的正确性与可扩展边界：MSI/MESI 监听与 Directory 目录协议、Store Buffer 与 SC/TSO/Relaxed 内存模型、细粒度锁、CAS 无锁结构与 STM/HTM。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">模块 IV · 书面题与 5 大 Lab 源码</div>
    <p>4 套官方书面推导全解 + 5 套高强度实验策略拆解：Xeon SIMD/ISPC、C++ DAG 线程池、CUDA 渲染器、AWS Trainium2 NKI 与 2026 前沿 GPU Kernels。</p>
  </div>
</div>

欢迎进入 **Stanford CS149: Parallel Computing**（Fall 2025/2026）交互精学版。由 **Kayvon Fatahalian** 与 **Kunle Olukotun** 两位教授联合打造的 CS149，核心目标并非罗列多线程或 GPU API 语法，而是训练一种可跨代迁移的系统工程能力——在**硅片物理约束**、**存储层级与互连带宽**以及**并行算法与编程抽象**之间建立严格的定量映射。若需要逐页对照官方 Slide 原文与完整 Starter 代码，可随时通过页面顶栏切回 [讲义精译版总览 →](../index.html)。

## 一、核心脉络与直觉建立：并行计算全栈知识图谱

### 1.1 第一性原理：驱动现代并行体系的四道物理墙

理解 CS149 全部 18 讲与 5 套实验，只需要抓住**四道无法绕开的底层物理约束**。每一代新硬件（多核 CPU → SIMD → GPU → TPU/Trainium2 → 数据中心集群）与每一种新编程抽象（Threads → ISPC → CUDA → Triton/NKI → Halide/TVM），本质上都是对这四道墙的工程妥协与突破：

1. **功耗墙与 ILP 墙**（L01–L02）：Dennard 缩放律失效后，单纯提升单核主频会导致动态功耗按 $P_{\text{dyn}} = \alpha C V^2 f \propto f^3$ 失控；而加宽乱序超标量核心的依赖检测与发射逻辑呈 $O(W^2)$ 面积扩张，单核性能却仅按波拉克法则 $\propto \sqrt{\text{Area}}$ 增长。硬件被迫将晶体管预算转向**多核复制**、**宽向量 SIMD** 与**高吞吐 SIMT**。
2. **存储与能耗墙**（L06, L09–L11）：访问片外 DRAM/HBM 的延迟高达数百周期，单次 64-bit 访存能耗是浮点算术运算的数十至上千倍。算力增长速度远超显存带宽增长速度，迫使系统通过**多级缓存分块**（Cache Blocking）、**显式片上 SRAM 管理**（Shared Memory / SBUF）与**算子融合**（Kernel Fusion）极限压榨数据复用。
3. **通信与可扩展墙**（L04–L05, L12）：算力核数从单机 8 核扩展到千卡集群后，串行临界区、负载不均、锁争用与跨节点网络带宽断层（Scale-Up NVLink vs Scale-Out RDMA）迅速主导端到端延迟。软件必须通过**异步 DAG 任务图**、**分布式 Work-Stealing** 与**多维集群并行映射**（DP/TP/PP/EP）将通信隐藏在计算流水线之后。
4. **共享内存正确性墙**（L14–L18）：私有 L1/L2 缓存的多副本性与核内 Store Buffer 乱序提交打破了直觉上的“全局统一内存视图”。必须借助 **MSI/MESI/Directory 缓存一致性协议**、**硬件内存一致性模型**（SC/TSO/Relaxed）以及**细粒度锁、CAS 无锁结构与事务内存**，在正确性与扩展性之间取得平衡。

### 1.2 软硬件四层全栈架构映射

下面这张全栈架构图将 CS149 的全部 18 讲、4 套书面作业与 5 套编程实验锚定在同一张软硬件坐标系中：

```text
+======================================================================================+
|                           并行编程抽象与编译栈（Software Stack）                        |
|  [Threads / Work-Stealing]  [ISPC SPMD]  [CUDA SIMT]  [Triton / NKI Tile]  [Halide/TVM]|
|       (L04-06, Asst 2)      (L03, Asst1) (L07-08,A3,5)   (L11, Asst 4)        (L13)   |
+=========================================+============================================+
                                          |  映射：分解 / 分配 / 编排 / 局部性 / 同步
                                          v
+-----------------------------------------+--------------------------------------------+
| Layer 1: 多核 CPU (L01-06, Asst 1-2)     | Layer 2: 通用 GPU (L07-08, Asst 3, Asst 5) |
|  • 延迟优化：OoO 超标量 + 大容量多级 Cache |  • 吞吐优化：海量 Warp 零开销切换隐藏访存延迟 |
|  • 数据并行：AVX2/AVX-512 宽向量 SIMD     |  • 执行模型：32-lane Warp SIMT 锁步执行      |
|  • 隐式存储：L1/L2/L3 硬件自动管理        |  • 混合存储：超大寄存器文件 + 显式 Shared Mem |
+-----------------------------------------+--------------------------------------------+
| Layer 3: 专用 AI 加速器 (L09-11, Asst 4) | Layer 4: 集群互连与一致性 (L12, L14-18)      |
|  • 算力核心：Tensor Core / 脉动阵列 MXU   |  • 节点内 Scale-Up：NVLink / NeuronLink     |
|  • 显式片上存储：SBUF / PSUM / Scratchpad |  • 跨节点 Scale-Out：RDMA / 集合通信 AllReduce|
|  • 流水线引擎：显式 DMA 与计算双缓冲重叠   |  • 共享内存正确性：MESI/Directory + TSO/Fence |
+-----------------------------------------+--------------------------------------------+
```

<div class="intuition-box" markdown="1">
<div class="box-label">核心架构直觉 · 硅片面积守恒与软件显式控制权的转移</div>

纵观四层硬件可以提炼出一条贯穿全课的演进规律：**在固定硅片面积与热设计功耗预算内，硬件越专用，分配给控制逻辑（分支预测、乱序发射、硬件缓存 Tag 比对）的晶体管占比就越低，释放给纯算术阵列（ALU / Tensor Core / 脉动阵列）的算力密度就越高**。其直接代价是**调度责任从硬件回流至软件**——CPU 允许程序员把缓存与乱序交给硬件隐式处理；GPU 要求程序员显式组织 Warp 合并访存与 Shared Memory 分块；Trainium2/TPU 则进一步要求通过 NKI/Triton 显式编排 Tile 级 DMA 搬运与双缓冲流水线。

</div>

这一软硬件接口演进的历史起点，在 Lecture 07 的经典架构对比中展现得尤为清晰：2007 年 CUDA 诞生之前，GPU 仅对外暴露 `drawPrimitives(vertex_buffer)` 固定图形渲染管线；CUDA 将其抽象为通用 SIMT 处理器，而面向现代大模型的高密度矩阵计算，架构栈又在更高抽象层上收敛至张量与 Tile 编程模型：

![Stanford CS149 Lecture 07 官方幻灯片：2007 年以前 GPU 仅暴露固定图形渲染管线接口（顶点输入 → 顶点处理 → 图元装配 → 光栅化 → 片元处理 → 像素输出），这一历史约束对比凸显了通用 SIMT 抽象与当代专用 AI 硬件编程栈之间的架构权衡](/assets/images/gpuarch_s22.png)

### 1.3 全课 28 节精学导航与定制学习路线

按工程角色选择最高效的切入路线，避免在庞大课程体系中迷失方向：

<div class="compare-grid">
  <div class="compare-card">
    <h4>路线 A · AI Infra 与 GPU / 加速器 Kernel 工程师</h4>
    <p>打通硬件算力、存储墙与算子优化闭环：先速通 <a href="lec01-efficiency/">L01</a>、<a href="lec06-perfopt2/">L06（局部性与通信界）</a>、<a href="lec07-gpuarch/">L07（GPU 架构）</a> 与 <a href="lec08-dataparallel/">L08（Scan 原语）</a>，随即精研整个模块 II（<a href="lec09-dnninference/">L09</a>–<a href="lec13-aiperfopt/">L13</a>），并重点拆解 <a href="lab-asst3/">Asst 3</a>、<a href="lab-asst4-trainium2/">Asst 4（Trainium2 NKI）</a> 与 <a href="lab-asst5-kernels/">Asst 5（2026 Kernels）</a>。</p>
  </div>
  <div class="compare-card">
    <h4>路线 B · 高性能 C++ / 系统运行时与并发架构师</h4>
    <p>聚焦多核微架构、调度运行时与共享内存正确性：顺序精读模块 I（<a href="lec01-efficiency/">L01</a>–<a href="lec06-perfopt2/">L06</a>），搭配 <a href="lab-asst1/">Asst 1</a> 与 <a href="lab-asst2/">Asst 2（DAG 任务图运行时）</a>，随后深挖模块 III（<a href="lec14-coherence/">L14 缓存一致性</a>、<a href="lec15-consistency/">L15 内存模型</a>、<a href="lec16-finegrained/">L16 无锁结构</a>、<a href="lec17-transactions/">L17</a>–<a href="lec18-wrapup/">L18 事务内存</a>）。</p>
  </div>
  <div class="compare-card">
    <h4>路线 C · 课程系统修读与考试/面试冲刺</h4>
    <p>严格按 <a href="lec01-efficiency/">L01</a> → <a href="lec18-wrapup/">L18</a> 顺序推进；每学完 4–5 讲立即切入对应书面作业（<a href="written1/">WA1</a> / <a href="written2/">WA2</a> / <a href="written3/">WA3</a> / <a href="written4/">WA4</a>）演练定量计算与并发证明，再结合各讲末尾的自测思考题查漏补缺。</p>
  </div>
</div>

#### 模块 I · 多核、SIMD 与 GPU（L01–L08）

- [L01 并行效率与硬件动机](lec01-efficiency/) — Dennard 缩放终结、功耗墙、多核/SIMD/专用化演进与 `FAST != EFFICIENT`
- [L02 现代多核 CPU 微架构](lec02-multicore1/) — 超标量 ILP、AVX/SSE 向量指令、SMT 延迟隐藏与存储带宽约束
- [L03 并行编程抽象与 ISPC](lec03-multicore2/) — 共享地址空间、消息传递、数据并行抽象与 ISPC Gang 执行机制
- [L04 并行化思维与任务分解](lec04-thoughtprocess/) — 分解→分配→编排→映射四步法与任务依赖图设计
- [L05 性能优化 I：负载调度](lec05-perfopt1/) — 分块粒度权衡、中心队列争用消除与分布式 Work-Stealing 双端队列
- [L06 性能优化 II：局部性](lec06-perfopt2/) — 时间/空间局部性、Cache Blocking、算术强度与 False Sharing 消除
- [L07 GPU 架构与 CUDA](lec07-gpuarch/) — SM 调度器、Warp SIMT 锁步执行、分支发散与资源占用率推导
- [L08 数据并行与 Scan 原语](lec08-dataparallel/) — Work-Efficient Blelloch Scan、Stream Compaction 与并行图/渲染算法

#### 模块 II · AI 加速器与集群优化（L09–L13）

- [L09 深度神经网络高效推理](lec09-dnninference/) — Prefill/Decode 瓶颈拆解、算术强度、量化与 KV Cache 管理
- [L10 硬件专用化与 AI 芯片](lec10-accelerators/) — Tensor Core、TPU 脉动阵列、AWS Trainium 矩阵引擎与片上 SBUF
- [L11 专用 AI 硬件编程模型](lec11-proghardware/) — 从线程级转向 Tile/张量级编程、NKI 与 Triton、显式 DMA 双缓冲
- [L12 大规模 AI 数据中心映射](lec12-aidatacenter/) — DP/TP/PP/EP 多维并行、NVLink/RDMA 带宽层级与集合通信隐藏
- [L13 AI 自动性能与编译优化](lec13-aiperfopt/) — 算法-调度解耦、算子融合、Halide/TVM/Triton 调度搜索与 Auto-tuning

#### 模块 III · 缓存一致性与并发同步（L14–L18）

- [L14 缓存一致性协议](lec14-coherence/) — Snooping（MSI/MESI）状态机、总线失效风暴与 Directory 目录扩展
- [L15 同步与内存一致性模型](lec15-consistency/) — Store Buffer 乱序、SC / x86 TSO / ARM 弱序与 Memory Fence 屏障
- [L16 细粒度同步与无锁结构](lec16-finegrained/) — Hand-over-Hand 锁、乐观并发校验、原子 CAS 与 ABA 问题剖析
- [L17 事务内存（TM）I](lec17-transactions/) — 原子组合语义、Read/Write Set 追踪、冲突检测与版本管理
- [L18 事务内存 II 与总复盘](lec18-wrapup/) — 硬件 HTM 缓存容量中止边界、STM/HTM 权衡与 CS149 全课原则闭环

#### 模块 IV · 官方书面作业与 5 大 Lab 源码

- [WA1 多核架构与 ISPC/SIMD](written1/) — 峰值算力公式、DAG 关键路径、SMT 延迟隐藏与 SIMD Gang 分化
- [WA2 算子融合、CUDA 与同步](written2/) — Roofline、算子融合与重计算、Warp 分化与 CSR 数据并行原语
- [WA3 专用硬件与 Line Buffer](written3/) — `LINEBUFF` 双缓冲行数证明、2D 分块 Halo 权衡与 `METAPIPE` 调度
- [WA4 缓存一致性与并发结构](written4/) — MSI 总线事务、LL/SC 仲裁与 ABA、SC/TSO 重排与细粒度锁线性化证明
- [Asst 1 CPU SIMD & ISPC](lab-asst1/) — Mandelbrot 负载均衡、手写 Vector Intrinsics、ISPC Gang/Task 与 K-Means
- [Asst 2 任务图运行时库](lab-asst2/) — Spinning/Sleeping 线程池设计与 `runAsyncWithDeps` 异步 DAG 拓扑调度器
- [Asst 3 CUDA 渲染器与 Scan](lab-asst3/) — CUDA Blelloch Scan、Find Repeats、像素 Tile 裁剪与保序并行圆渲染器
- [Asst 4 AWS Trainium2 NKI](lab-asst4-trainium2/) — NeuronCore SBUF/PSUM 显式片上存储、DMA 双缓冲与 NKI FlashAttention
- [Asst 5 2026 GPU Kernels](lab-asst5-kernels/) — 2026.03 最新 `asst5-kernels` 完整源码拆解、Roofline 诊断与极限调优

---

## 二、关键机制、数学推导与代码剖析

### 2.1 多核 × SIMD 联合加速模型与强弱扩展边界

Lecture 01 确立了全课首要工程铁律：**`FAST != EFFICIENT`**。现代单台多核节点的并行计算能力并非仅由核心数决定，而是**多核线程并行度** $C$（Core Count）与**单核 SIMD 向量宽度** $W$（Lane Width，例如 AVX2 对 `float32` 为 $W=8$，AVX-512 为 $W=16$）的乘积：

$$
P_{\max} = C \times W
$$

设程序原始串行执行时间为 $T_1$，其中可同时被多核与向量化加速的计算占比为 $p \in [0, 1]$，无法并行的串行占比为 $1 - p$（包括初始化、全局同步屏障、锁临界区与串行 I/O）。在理想负载均衡且忽略额外通信开销的前提下，若同时计入 SIMD/SIMT 执行中因条件分支导致的**有效通道激活率** $\eta_{\text{SIMD}} \in (0, 1]$，实际加速比由推广的 **Amdahl 定律**给出：

$$
S(p, C, W, \eta_{\text{SIMD}}) = \frac{T_1}{T_{\text{parallel}}} = \frac{1}{(1 - p) + \dfrac{p}{C \cdot W \cdot \eta_{\text{SIMD}}}}
$$

当无分支发散（$\eta_{\text{SIMD}} = 1$）时，退化为标准多核 × SIMD Amdahl 形式。由此立即导出两个决定硬件采购与软件优化 ROI 的核心边界：

1. **绝对渐近加速天花板**（Strong Scaling 上界）：即便投入无穷多算力单元（$C \cdot W \to \infty$），加速比仍被串行残余锁死：
   $$
   S_{\infty}(p) = \lim_{C \cdot W \to \infty} S = \frac{1}{1 - p}
   $$
   例如当程序残留 $5\%$ 串行代码（$p = 0.95$）时，无论部署在 16 核 AVX-512 还是万卡 GPU 集群上，强扩展加速比永远无法突破 $20\times$。
2. **硬件并行效率**（Parallel Efficiency）：衡量已购置晶体管的真实利用率：
   $$
   E(p, C, W) = \frac{S(p, C, W)}{C \cdot W} = \frac{1}{(1 - p)\cdot C \cdot W + p}
   $$
   只要 $1 - p > 0$，随着硬件并行度 $C \cdot W$ 线性扩张，并行效率 $E$ 会按反比例函数急剧塌陷。

<div class="formula-card" markdown="1">
<div class="box-label">边界辨析 · Amdahl 强扩展 vs Gustafson 弱扩展</div>

Amdahl 定律假定**问题规模固定**（Strong Scaling，追求把同一任务跑得更快）；而实际科学计算与 AI 渲染场景中，增加硬件算力后往往会同步扩大分辨率、网格精度或 Batch Size，使得并行工作量随 $P = C \cdot W$ 同比例增长，即 **Gustafson 定律**（Weak Scaling）：

$$
S_{\text{Gustafson}}(p, P) = (1 - p) + p \cdot P
$$

两条定律并不矛盾：如果业务需求是**降低单请求尾延迟**（如在线 LLM Decode 单用户延迟），你受制于严苛的 Amdahl 强扩展上限；如果业务需求是**提升集群吞吐或放大模型规模**，则可通过增大问题规模逼近 Gustafson 线性扩展。

</div>

### 2.2 贯通全课的统一性能边界：Roofline 算术强度与四类硬件对比

无论是在 CPU 上做矩阵分块（L06）、在 GPU 上写 Shared Memory 渲染器（L07/Asst 3），还是在 Trainium2 上实现 NKI FlashAttention（L11/Asst 4），核函数的实际可达吞吐 $P_{\text{attainable}}$（FLOP/s）始终受限于**计算天花板**与**存储带宽天花板**二者的最小值（Roofline 模型）：

$$
P_{\text{attainable}}(I) = \min\!\left(P_{\text{peak}},\; I \cdot B_{\text{mem}}\right), \qquad I = \frac{\text{总浮点运算量 (FLOPs)}}{\text{片外总访存字节数 (Bytes)}}
$$

两条屋顶线的交点定义了硬件的**脊点算术强度**（Ridge Point / 机器平衡点）：

$$
I_{\text{ridge}} = \frac{P_{\text{peak}}}{B_{\text{mem}}}\;\;[\text{FLOP/Byte}]
$$

- 当 $I < I_{\text{ridge}}$ 时，内核处于 **Memory-Bandwidth-Bound**（访存受限区）：继续堆叠算力单元毫无意义，必须通过片上 SRAM 分块复用、算子融合或低比特量化（FP16 → FP8/INT4）直接削减片外字节流量。
- 当 $I \ge I_{\text{ridge}}$ 时，内核处于 **Compute-Bound**（算力受限区）：优化重心转向压榨向量/矩阵指令发射吞吐、消除分支发散与隐藏指令延迟。

下表将 CS149 涵盖的四类主流硬件置于同一套定量指标体系下进行横向解剖：

| 硬件形态 | 对应课程与实验 | 核心执行单元 | 片上存储管理方式 | 核心延迟隐藏机制 | 最常见性能瓶颈 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **多核 SIMD CPU** | L01–L06, Asst 1–2 | 乱序超标量核 + AVX2/512 向量单元 | 硬件隐式多级 Cache（L1/L2/L3） | 乱序执行（OoO）+ 预取 + 2-way SMT | 负载不均、锁争用、伪共享、Cache 容量缺失 |
| **通用吞吐 GPU** | L07–L08, Asst 3, 5 | SM + 32-lane Warp SIMT 阵列 | 硬件 L1/L2 + 程序员显式 Shared Memory | 超大寄存器文件支撑海量 Warp 零开销切换 | Warp 分支发散、非合并访存、Shared Mem Bank 冲突、低占用率 |
| **专用 AI 加速器** | L09–L11, Asst 4 | Tensor Core / 脉动矩阵阵列（MXU/PE） | 程序员/编译器显式 Scratchpad（SBUF/PSUM） | 显式异步 DMA 与矩阵计算双缓冲流水线重叠 | 低算术强度算子（Decode）、DMA-计算流水线气泡、片上 SRAM 容量墙 |
| **AI 数据中心集群** | L12, L14–L18 | 多机多卡异构节点集合 | 分布式显存 + 跨节点 RDMA / NVLink | 集合通信（AllReduce/AllGather）与反向计算重叠 | Scale-Out 网络带宽墙、同步尾延迟（Straggler）、目录一致性开销 |

### 2.3 代码剖析：同一数据并行模式跨越三代编程抽象

CS149 极力强调：**换一个硬件层级，不是换一套语法糖，而是改变程序向硬件暴露并行度与数据局部性的方式**。以下用同一个高并发向量/分块计算任务，对比 CPU ISPC（L03）、GPU CUDA（L07）与加速器 Tile/DMA 模型（L11）的关键代码路径：

```cpp
// [1] CPU ISPC (L03 / Asst 1): SPMD on SIMD
// 编译器自动将 programCount 个相邻逻辑实例打包进单条 AVX2/AVX-512 向量指令
export void saxpy_ispc(uniform int N, uniform float a,
                       uniform float x[], uniform float y[]) {
    foreach (i = 0 ... N) {          // 隐式按 SIMD 宽度 (8/16) 步进
        y[i] = a * x[i] + y[i];      // 硬件自动走 L1/L2 Cache 隐式预取
    }
}
```

```cuda
// [2] GPU CUDA (L07 / Asst 3 & 5): SIMT + 显式 Shared Memory 分块
// 连续 threadIdx.x 访问连续地址以保证 128B 合并访存 (Memory Coalescing)
__global__ void tiled_kernel(const float* __restrict__ A, float* __restrict__ B, int N) {
    __shared__ float tile[BLOCK_DIM];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) tile[threadIdx.x] = A[idx];   // Warp 内 32 线程合并加载到片上 SRAM
    __syncthreads();                           // Block 级屏障，确保整块就绪
    if (idx < N) B[idx] = compute_with_reuse(tile, threadIdx.x);
}
```

```python
# [3] AI 加速器 Tile / 显式 DMA 抽象 (L11 / Asst 4 NKI & Triton 范式)
# 放弃逐线程寻址，直接以二维 Tile 为基本操作对象，由软件显式编排 HBM <-> SRAM 搬运
def tile_matmul_kernel(A_hbm, B_hbm, C_hbm):
    acc_psum = nl.zeros((TILE_M, TILE_N), dtype=nl.float32, buffer=nl.psum)
    for k in range(0, K, TILE_K):
        a_sbuf = nl.load(A_hbm[m_slice, k:k+TILE_K])   # 显式 DMA 搬入片上 SBUF
        b_sbuf = nl.load(B_hbm[k:k+TILE_K, n_slice])   # 可与上一轮矩阵乘双缓冲重叠
        acc_psum += nisa.nc_matmul(a_sbuf, b_sbuf)     # 触发脉动矩阵引擎整块累加至 PSUM
    nl.store(C_hbm[m_slice, n_slice], value=acc_psum)  # 一次性写回 HBM，最大化算术强度
```

三段代码精准折射了 CS149 从 L03 到 L11 的抽象跃迁：
- **ISPC** 隐藏了向量寄存器细节，但程序员仍需通过 `uniform` vs `varying` 区分标量广播与向量通道，并警惕跨通道 Gather/Scatter 代价；
- **CUDA** 以单线程视角编写逻辑，但性能完全取决于线程束（Warp）层面的合并访存、Shared Memory Bank 布局与寄存器占用率；
- **NKI / Triton** 彻底放弃单线程标量抽象，将 **Tile 形状**、**片上存储层级**（SBUF/PSUM）与 **DMA 异步流水线**直接暴露为一等公民，以匹配矩阵加速器的物理数据流。

### 2.4 官方五大编程实验战略与工程避坑总览

CS149 的 5 套官方编程实验占总成绩 **56%**，完整贯通了现代并行硬件光谱。下方的 Lecture 01 官方全景图清晰标定了五套实验的硬件平台与递进关系：

![Stanford CS149 Lecture 01 官方幻灯片：五套官方编程实验硬件栈——Asst 1 多核 CPU SIMD/ISPC、Asst 2 异步 DAG 任务图调度器、Asst 3 NVIDIA GPU CUDA 圆渲染器、Asst 4 AWS Trainium2 专用 AI 加速器 DNN 优化、Asst 5 极限性能 CUDA Kernel（含片上 SRAM 分块 Attention 计算）](/assets/images/efficiency_s16.png)

| 实验 | 目标平台 | 核心实现策略 | 高频调试与性能陷阱（Pitfalls） | 关键性能指标 / 瓶颈 | 精学入口 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Asst 1** | Intel Xeon 多核 CPU | 交错行划分（Interleaved Static）消除 Mandelbrot 负载不均；手写 Masked Vector Intrinsics；ISPC `task` 多核 + Gang 向量化 | 粗粒度连续块切分导致中心高迭代区严重拖尾；SIMD 掩码循环未提前退出空通道；K-Means 误把低占比函数并行化 | 逼近单核 AVX2 $8\times$ 与多核×SIMD 联合理论加速比 | [Asst 1 精学版](lab-asst1/) |
| **Asst 2** | 多核共享内存 CPU | 构建可复用 Worker 线程池（Sleeping 条件变量唤醒替代每轮新建线程），实现基于入度计数与就绪队列的 `runAsyncWithDeps` DAG 调度器 | 条件变量虚假唤醒（Spurious Wakeup）与丢失唤醒（Lost Wakeup）；锁粒度过大导致短任务队列争用；依赖完成回调中发生死锁 | 消除线程创建开销，确保无依赖子图充分并发且 `sync()` 零竞态 | [Asst 2 精学版](lab-asst2/) |
| **Asst 3** | NVIDIA GPU (CUDA) | 实现 $O(N)$ Work-Efficient Blelloch Exclusive Scan 与 Find Repeats；圆渲染器采用像素 Tile 分块 + Shared Memory 裁剪过滤 + 线程局部保序 Alpha 混合 | Scan 数组非 2 的幂次未向上对齐 Padding；对大圆做逐圆原子写导致严重写竞争且破坏绘制顺序（Painter's Algorithm）；全局显存反复读写 | 在严格保序前提下通过 Tile 裁剪把每像素扫描圆数量压缩 1–2 个数量级 | [Asst 3 精学版](lab-asst3/) |
| **Asst 4** | AWS Trainium2 | 面向 NeuronCore 显式规划 SBUF（24 MB）与 PSUM（2 MB）片上布局，通过 NKI 编排 Tile DMA 加载、矩阵乘加与在线 Softmax 分块（FlashAttention） | 张量分块维度未对齐 Partition 轴（128 通道）导致硬件利用率断崖下跌；SBUF 溢出触发隐式 Spill；忽视 DMA 与计算重叠产生大量流水线气泡 | 贴近 NeuronCore 矩阵引擎峰值吞吐与 HBM 带宽屋顶线 | [Asst 4 精学版](lab-asst4-trainium2/) |
| **Asst 5** | 现代 NVIDIA GPU | 剖析官方 `asst5-kernels`（2026.03 最新版）基准算子，结合 Roofline 定位瓶颈，综合应用片上 SRAM 分块、Warp Shuffle、向量化加载与 Tensor Core | 盲目调大 Block 尺寸导致寄存器溢出到 Local Memory（片外 DRAM）；忽视 Shared Memory Bank Conflict 与指令级流水线停顿 | 端到端毫秒级延迟对齐官方参考高性能 Kernel 基准线 | [Asst 5 精学版](lab-asst5-kernels/) |

### 2.5 贯穿全课的五大高频工程误区（Pitfalls）

在进入第一讲之前，先将这五个在实验与生产环境中反复出现的反直觉陷阱刻入检查清单：

- **误区 1：把“加速比大于 1”等同于高效**。在 8 核 + AVX2（$P_{\max}=64\times$）机器上跑出 $6\times$ 加速看似不错，实则并行效率不足 $10\%$；必须始终以**硬件理论算力/带宽上限**为分母评估性能。
- **误区 2：无数据竞争不等于无跨核通信开销**。多个线程各自写入相邻数组元素（如 `counts[tid]++`）虽然在语言层面完全合法，但落在同一条 64 字节 Cache Line 上会触发剧烈的 **False Sharing**（伪共享）与 MESI 失效风暴。
- **误区 3：在访存受限内核上盲目堆砌算力优化**。对于 $I \ll I_{\text{ridge}}$ 的逐元素算子或单请求 LLM Decode，减少算术指令几乎无法提速，唯一出路是减少片外字节搬运（算子融合、分块复用、量化）。
- **误区 4：忽略 Warp/SIMD 锁步执行下的分支发散**。在 32-lane Warp 中，哪怕只有 1 个线程进入极长分支，其余 31 个线程也必须被屏蔽等待至汇合点，直接将有效吞吐压低至 $1/32$。
- **误区 5：默认多核硬件严格按程序顺序执行内存读写**。现代 x86（TSO）允许 Store-Load 重排，ARM 允许几乎任意读写重排；无锁同步协议一旦遗漏恰当的 Memory Fence 或 C++ `std::memory_order_acquire/release`，就会在压力测试下出现极难复现的幽灵 Bug。

---

## 三、互动实验与入学诊断自测思考题

### 3.1 互动实验：多核 × SIMD 联合加速与效率塌陷沙盒

利用下方交互式计算器完成三步定量实验，亲手验证 Amdahl 串行瓶颈如何在高并发硬件上吞噬投资回报率：

1. **基准观测**：保持默认参数（$p = 95\%$，$C = 8$ cores，$W = 8$ lanes AVX2，理论并行度 $64\times$），读取此时的实际加速比与硬件并行效率。
2. **盲目扩容验证**：保持 $p = 95\%$ 不变，将硬件拉满至 $C = 64$ cores、$W = 16$ lanes（理论并行度暴涨 $16\times$ 至 $1024\times$），观察实际加速比仅提升多少、并行效率跌至何种惨烈水平。
3. **软件消串对比**：将硬件降回 $C = 8$、$W = 8$，把可并行比例 $p$ 从 $95\%$ 推高至 $99\%$（消除 $4\%$ 的串行或同步开销），对比“不花钱改软件”与“买 16 倍硬件”的端到端差距。

<div data-widget="cs149-amdahl-simd"></div>

<div class="takeaway" markdown="1">

**核心定量结论**：在 8 核 × 8-lane AVX2（$64\times$ 硬件并行度）上，当 $p=95\%$ 时，实际加速比上限仅约 **$15.42\times$**，硬件并行效率跌至 **$24.1\%$**；即使暴力扩容至 64 核 × AVX-512（$1024\times$ 并行度），加速比也仅微增至 **$19.64\times$**（效率崩塌至 **$1.9\%$**）。反之，在原硬件上将串行段压缩至 $1\%$（$p=99\%$），加速比立即跃升至 **$39.26\times$**（效率翻倍至 **$61.3\%$**）。这正是 CS149 强调“先定位并消灭串行段、同步锁与负载不均，再谈硬件扩容”的数学根基。

</div>

### 3.2 入学诊断自测思考题

翻开 Lecture 01 之前，尝试独立推演以下三道覆盖 CS149 三大核心模块（多核/SIMD、AI Roofline、缓存一致性）的工程诊断题，再展开核对完整定量推导。

<details class="problem-details">
<summary>自测题 1：多核 × SIMD 扩容 ROI 决策与分支发散联合折损</summary>
<div class="details-body" markdown="1">

**题目**：一台 16 核服务器 CPU 支持 AVX-512（单核可同时执行 $W = 16$ 个 `float32` 运算，理论联合并行度 $P_{\max} = 16 \times 16 = 256\times$）。某基准程序原始单线程标量耗时 $T_1 = 100\text{ ms}$，其中 $92\%$ 的时间可完全并行化，其余 $8\%$ 必须严格单线程标量串行执行。

1. 在无分支发散（$\eta_{\text{SIMD}} = 1$）条件下，计算该 16 核 AVX-512 机器上的理论最高加速比 $S$ 与硬件并行效率 $E$。
2. 预算允许在以下两方案中二选一：**方案 A** 将硬件升级至 64 核 AVX-512（$P_{\max}=1024\times$）；**方案 B** 保持 16 核不变，投入工程人力重构串行段，将串行占比从 $8\%$ 压低至 $1\%$。定量比较二者耗时与加速比。
3. 在方案 B 重构完成后，若并行段中新增了一段条件分支逻辑，导致 AVX-512 平均仅有半数通道处于激活状态（$\eta_{\text{SIMD}} = 0.5$），此时端到端耗时变为多少？

**解析与推导**：

1. **原始 16 核 AVX-512 基准**（$p = 0.92,\; 1-p = 0.08,\; P_{\max} = 256$）：
   $$
   T_{\text{par}} = 100 \times \left(0.08 + \frac{0.92}{256}\right) = 8.0 + 0.3594 = 8.3594\text{ ms}
   $$
   $$
   S = \frac{100}{8.3594} \approx 11.96\times, \qquad E = \frac{11.96}{256} \approx 4.67\%
   $$
   超过 $95\%$ 的硬件算力在串行段执行期间处于闲置状态。

2. **方案 A（硬件扩容至 64 核 AVX-512，$P_{\max} = 1024$）vs 方案 B（软件消串至 $1-p = 0.01$）**：
   $$
   T_A = 100 \times \left(0.08 + \frac{0.92}{1024}\right) = 8.0898\text{ ms} \implies S_A \approx 12.36\times,\; E_A \approx 1.21\%
   $$
   $$
   T_B = 100 \times \left(0.01 + \frac{0.99}{256}\right) = 1.3867\text{ ms} \implies S_B \approx 72.11\times,\; E_B \approx 28.17\%
   $$
   **决策结论**：方案 A 投入 4 倍硬件成本仅缩短 $3.2\%$ 耗时（受限于 $1/0.08 = 12.5\times$ 天花板）；方案 B 以零硬件扩容实现比方案 A 快 **$5.83\times$** 的端到端性能。

3. **引入 50% SIMD 分支发散后的影响**（有效并行度降为 $16 \times (16 \times 0.5) = 128$）：
   $$
   T_{B,\text{div}} = 100 \times \left(0.01 + \frac{0.99}{128}\right) = 1.0 + 0.7734 = 1.7734\text{ ms} \implies S_{B,\text{div}} \approx 56.39\times
   $$
   尽管并行段耗时翻倍，但因串行段仍占 $1.0\text{ ms}$，端到端耗时增长为 $27.9\%$。这说明随着串行占比被压低，**消除 SIMD/Warp 分支发散**（详见 [L03](lec03-multicore2/) 与 [L07](lec07-gpuarch/)）会迅速上升为新的首要优化项。

</div>
</details>

<details class="problem-details">
<summary>自测题 2：Roofline 脊点与大模型 Decode vs Prefill 硬件瓶颈定量判定</summary>
<div class="details-body" markdown="1">

**题目**：某专用 AI 加速器具备 $P_{\text{peak}} = 1000\text{ TFLOP/s}$（FP16）的矩阵峰值算力与 $B_{\text{mem}} = 2\text{ TB/s}$ 的 HBM 显存带宽。考虑线性层矩阵乘 $\mathbf{C} = \mathbf{A}\mathbf{B}$，其中 $\mathbf{A} \in \mathbb{R}^{M \times K}$、$\mathbf{B} \in \mathbb{R}^{K \times N}$ 均以 FP16（每元素 2 字节）存储。

1. 计算该硬件的脊点算术强度 $I_{\text{ridge}}$（单位：FLOP/Byte）。
2. 在理想片上 SRAM 分块下（每个输入/输出矩阵元素仅需进出 HBM 一次），分别计算 **Decode 阶段**（单 token 矩阵-向量乘：$M = 1,\; K = N = 4096$）与 **Prefill 阶段**（长上下文矩阵-矩阵乘：$M = 1024,\; K = N = 4096$）的算术强度与 Roofline 可达算力上限。
3. 基于上述定量结果，分别指出 Decode 与 Prefill 阶段最核心的架构级优化手段。

**解析与推导**：

1. **硬件脊点算术强度**：
   $$
   I_{\text{ridge}} = \frac{1000 \times 10^{12}\text{ FLOP/s}}{2 \times 10^{12}\text{ Byte/s}} = 500\text{ FLOP/Byte}
   $$
   每从 HBM 搬运 1 字节数据，片上矩阵引擎必须至少完成 500 次浮点运算才能不挨饿。

2. **理论最高算术强度通式**：
   矩阵乘总浮点运算量为 $2MNK$（1 次乘加 = 2 FLOP），理想最低 HBM 访存字节数为 $2(MK + KN + MN)\text{ Bytes}$（FP16 占 2B）：
   $$
   I(M, N, K) = \frac{2MNK}{2(MK + KN + MN)} = \frac{MNK}{MK + KN + MN}\text{ FLOP/Byte}
   $$
   - **Decode 阶段**（$M = 1,\; K = N = 4096$）：
     $$
     I_{\text{decode}} = \frac{1 \times 4096^2}{4096 + 4096^2 + 4096} \approx 1.00\text{ FLOP/Byte} \ll 500\text{ FLOP/Byte}
     $$
     严重 **Memory-Bandwidth-Bound**。实际可达算力上限仅为：
     $$
     P_{\text{decode}} = 1.00 \times 2\text{ TB/s} = 2\text{ TFLOP/s} \quad (\text{仅占峰值算力的 } 0.2\%!)
     $$
   - **Prefill 阶段**（$M = 1024,\; K = N = 4096$）：
     $$
     I_{\text{prefill}} = \frac{1024 \times 4096^2}{1024 \times 4096 + 4096^2 + 1024 \times 4096} = \frac{4096}{6} \approx 682.7\text{ FLOP/Byte} > 500\text{ FLOP/Byte}
     $$
     进入 **Compute-Bound** 区域，理论可达算力上限为完整的 **$1000\text{ TFLOP/s}$**。

3. **针对性优化路径**：
   - **Decode 优化**：核心是提高 $I_{\text{decode}}$ 或减少搬运字节数——包括**连续批处理**（Continuous Batching，增大有效 $M$ 以复用权重 $\mathbf{B}$）、**权重量化**（FP16 → INT4/FP4 使单元素字节数缩小 $4\times$，直接将带宽受限速度提升近 $4\times$）以及 **Speculative Decoding**。
   - **Prefill 优化**：核心是让实际 HBM 流量逼近上述“每元素只读一次”的理论下界——通过 **SRAM/SBUF 二维分块**（Tiling）、**显式异步 DMA 双缓冲**与 **FlashAttention 算子融合**消除中间注意力矩阵的 HBM 往返（详见 [L09](lec09-dnninference/)、[L11](lec11-proghardware/) 与 [Asst 4](lab-asst4-trainium2/)）。

</div>
</details>

<details class="problem-details">
<summary>自测题 3：无锁无数据竞争的多核计数程序为何反而越加核越慢？</summary>
<div class="details-body" markdown="1">

**题目**：在 8 核 CPU 上声明全局数组 `int counts[8];`，让线程 $t \in \{0,\dots,7\}$ 各自独立执行 `for (int i = 0; i < 100000000; i++) counts[t]++;`。8 个线程访问互不重叠的数组下标，程序完全没有数据竞争（Data Race），也没有任何互斥锁或原子指令。为什么实际测试中 8 核并发执行反而比单核顺序执行慢数倍？如何以零同步开销彻底修复，不同修复方案的权衡是什么？

**解析与推导**：

1. **硬件根因——伪共享（False Sharing）引发 MESI 失效风暴**：
   现代多核 CPU 的硬件缓存一致性协议（如 MESI，详见 [L14 缓存一致性协议](lec14-coherence/)）以 **64 字节缓存行**（Cache Line）为最小一致性维护粒度，而非 4 字节 `int`。数组 `int counts[8]` 总大小仅 $8 \times 4 = 32\text{ Bytes}$，8 个线程的计数器全部挤在**同一条 64 字节缓存行**内。
   每当核心 $t$ 写入 `counts[t]` 时，其 L1 Cache 必须将该缓存行升级为独占修改态 `M (Modified)`，在片上互连总线上广播 `BusRdX / Invalidate`，强行把其余 7 个核心 L1 中的同一缓存行置为无效态 `I (Invalid)`。紧接着另一核心写入时又触发跨核 Cache-to-Cache 转移与失效，造成剧烈的 **Cache Line Ping-Pong**，将原本 ~4 cycles 的 L1 写命中退化为数十至上百 cycles 的跨核一致性事务。

2. **两种零同步开销修复方案与权衡**：
   - **方案一：核内寄存器局部归约（首选）**：
     ```cpp
     int local_cnt = 0;                  // 驻留线程栈/寄存器，零跨核一致性流量
     for (int i = 0; i < 100000000; i++) local_cnt++;
     counts[t] = local_cnt;              // 循环结束后仅写回共享内存一次
     ```
     *权衡*：额外内存占用为零、L1 缓存利用率最高，但仅适用于无需实时向其他线程暴露中间进度的归约任务。
   - **方案二：缓存行对齐填充（Cache-Line Padding）**：
     ```cpp
     struct alignas(64) PaddedCounter { int value; };
     PaddedCounter counts[8];            // 每个计数器独占独立 64B 缓存行
     ```
     *权衡*：允许各线程高频原地更新共享状态且彻底消除 False Sharing，代价是数据结构内存占用膨胀 $16\times$（从 32B 增至 512B），在大规模线程数组场景下会轻微增加缓存容量压力（详见 [L06 局部性与伪共享](lec06-perfopt2/)）。

</div>
</details>

<div class="next-section" markdown="1">

准备好开启 Stanford CS149 全栈之旅了吗？前往 [Lecture 01：为什么需要并行？功耗墙、硬件效率与性能演进（精学版）→](lec01-efficiency/)，从 CMOS 功耗方程、ILP 临界路径与存储能耗第一性原理出发，建立坚实的并行系统定量直觉。

</div>
