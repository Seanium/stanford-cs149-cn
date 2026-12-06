<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">模块 I · 多核、SIMD 与 GPU（L01–L08）</div>
    <p>从功耗墙与 CPU 超标量/AVX/SMT 出发，掌握 ISPC（SPMD on SIMD）、并行四步法、Work-Stealing、缓存局部性、GPU SIMT 调度与 Blelloch Scan 原语。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">模块 II · AI 加速器与集群（L09–L13）</div>
    <p>直击现代大模型推理 Roofline（Prefill/Decode）、Tensor Core / TPU / Trainium2 矩阵引擎、NKI/Triton Tile 显式 DMA、集群 DP/TP/PP/EP 映射与自动编译优化。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">模块 III · 一致性与并发同步（L14–L18）</div>
    <p>吃透共享内存系统的正确性与可扩展边界：MSI/MESI 监听与 Directory 目录协议、Store Buffer 与 SC/TSO/Relaxed 内存模型、细粒度锁、CAS 无锁结构与 STM/HTM。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">模块 IV · 书面题与 5 大 Lab 源码</div>
    <p>4 套官方书面推导全解 + 5 套高强度实验逐行拆解：Xeon SIMD/ISPC、C++ DAG 线程池、CUDA 渲染器、AWS Trainium2 NKI 与 2026 前沿 GPU Kernels。</p>
  </div>
</div>

欢迎进入 **Stanford CS149: Parallel Computing（Fall 2025/2026）交互精学版**。由 **Kayvon Fatahalian** 与 **Kunle Olukotun** 两位教授共同打造的 CS149，核心并不在于背诵某门并行语言的语法，而在于建立**“硬件微架构特征 $\leftrightarrow$ 内存/通信物理瓶颈 $\leftrightarrow$ 并行算法与编程抽象”**之间的双向定量映射。若需要逐页查阅原始幻灯片翻译与完整 Starter 代码，可随时通过页面顶栏切回 **[讲义精译版总览 →](../index.html)**。

## 一、并行计算软硬件全栈架构图

CS149 Fall 2025/2026 跨越了当今计算机体系结构中全部四类主流并行形态：从单核内的宽向量 SIMD 与多核 SMT，到吞吐优先的 GPU SIMT，再到专为矩阵乘加设计的 AI 加速器（Trainium2 / TPU），直至多机互联的大规模数据中心与共享内存一致性协议。下面这张全栈架构图将全部 18 讲与 5 套实验锚定在同一张硬件坐标图上：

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
|  • 延迟优化：OoO 超标量 + 大容量多级 Cache |  • 吞吐优化：海量 Warp 上下文零开销切换隐藏延迟 |
|  • 数据并行：AVX2/AVX-512 宽向量 SIMD     |  • 执行模型：32-lane Warp SIMT 锁步执行      |
|  • 隐式缓存：L1/L2/L3 硬件自动管理        |  • 混合存储：超大寄存器文件 + 显式 Shared Mem |
+-----------------------------------------+--------------------------------------------+
| Layer 3: 专用 AI 加速器 (L09-11, Asst 4) | Layer 4: 集群互连与一致性 (L12, L14-18)      |
|  • 算力核心：Tensor Core / 脉动阵列 MXU   |  • 节点内 Scale-Up：NVLink / NeuronLink     |
|  • 显式片上存储：SBUF / PSUM / Scratchpad |  • 跨节点 Scale-Out：RDMA / 集合通信 AllReduce|
|  • 流水线引擎：显式 DMA 与计算双缓冲重叠   |  • 共享内存正确性：MESI/Directory + TSO/Fence |
+-----------------------------------------+--------------------------------------------+
```

<div class="intuition-box" markdown="1">
<div class="box-label">核心架构演化规律 · 为什么编程抽象从线程走向 Tile？</div>

观察上述四层硬件可以发现一条清晰的物理演进轨迹：**硬件越专用，用于控制逻辑（分支预测、乱序发射、硬件缓存 Tag 比对）的硅片面积与功耗占比就越低，释放给纯算术逻辑单元（ALU / MAC 阵列）的面积占比就越高**。代价则是软件必须承担更多显式调度责任——从 CPU 依赖硬件缓存与隐式乱序，到 GPU 显式管理 Shared Memory 与 Warp 合并访存，再到 Trainium2/TPU 通过 NKI/Triton 显式编排 Tile 级 DMA 搬运与双缓冲流水线。

</div>

这一硬件抽象演进的历史起点，在 Lecture 07 的经典回顾中表现得淋漓尽致：2007 年 CUDA 诞生之前，GPU 只是一台受限于 `drawPrimitives(vertex_buffer)` 固定图形管线的专用渲染设备；CUDA 将其抽象为通用 SIMT 处理器，而今天面对 Transformer 的高密度矩阵计算，硬件又在更高层次上向张量/Tile 专用加速器收敛：

![Stanford CS149 Lecture 07 官方幻灯片：2007 年以前 GPU 仅暴露固定图形渲染管线接口（顶点输入 → 顶点处理 → 图元装配 → 光栅化 → 片元处理 → 像素输出），这一历史约束对比凸显了通用 SIMT 抽象与当代专用 AI 硬件编程栈之间的架构权衡](/assets/images/gpuarch_s22.png)

## 二、量化直觉：Amdahl 定律 × 多核 × SIMD 联合加速模型

Lecture 01 反复强调的一条工程铁律是 **`FAST != EFFICIENT`**。现代单台多核 CPU 节点的并行度实际上是**多核线程并行度 $C$（Core Count）**与**单核向量并行度 $W$（SIMD Lane Width，如 AVX2 对 `float32` 为 $W=8$，AVX-512 为 $W=16$）**的乘积：

$$
P_{\max} = C \times W
$$

设程序中**可完美多核且向量化并行**的计算时间占比为 $p \in [0, 1]$，不可并行的串行部分（如初始化、全局规约同步、I/O、锁临界区等）占比为 $1 - p$。在理想负载均衡、无额外通信与访存受限的条件下，使用 $C$ 个核心与 $W$ 通道 SIMD 获得的理论加速比遵循 **Amdahl 定律（Amdahl's Law）**：

$$
S(p, C, W) = \frac{T_{\text{serial}}}{T_{\text{parallel}}} = \frac{1}{(1 - p) + \dfrac{p}{C \cdot W}}
$$

由此可立即推出两个决定并行系统投资回报率（ROI）的关键指标：

1. **绝对渐近加速上限（Asymptotic Speedup Bound）**：即便将硬件并行度推至无穷大（$C \cdot W \to \infty$），加速比也无法突破串行部分的倒数：
   $$
   S_{\infty}(p) = \lim_{C \cdot W \to \infty} S(p, C, W) = \frac{1}{1 - p}
   $$
   例如当程序仍有 $5\%$ 串行代码（$p = 0.95$）时，无论投入 64 核还是 10000 个 GPU ALU，绝对加速上限被死死锁在 $20\times$。
2. **硬件并行效率（Parallel Efficiency）**：衡量你实际利用了多少硬件理论算力：
   $$
   E(p, C, W) = \frac{S(p, C, W)}{C \cdot W} = \frac{1}{(1 - p)\cdot C \cdot W + p}
   $$
   当 $C \cdot W$ 增大而 $1-p > 0$ 时，效率 $E$ 会急剧衰减；此外，在实际 SIMD 执行中若存在分支发散（Control Divergence），设有效激活通道比例为 $\eta_{\text{SIMD}} \in (0, 1]$，则有效并行度进一步折损为 $C \cdot (W \cdot \eta_{\text{SIMD}})$。

拖动下方交互式计算器的三个滑块，观察串行比例 $1-p$ 如何在高核心数与宽向量硬件下迅速吞噬并行效率：

<div data-widget="cs149-amdahl-simd"></div>

<div class="takeaway" markdown="1">

**工程启示（如何用好 Amdahl 模型）**：在优化一个 8 核 × 8-lane AVX2（$P_{\max}=64\times$）的内核时，若 $p=0.95$，实测加速比上限仅约 $15.4\times$，硬件并行效率跌至 $24.1\%$。此时继续采购更多核心或升级至 AVX-512 几乎毫无收益——**唯一有效的架构手段是先消灭串行段与同步开销（将 $p$ 从 $95\%$ 推高至 $99.5\%$ 以上）**，这正是 Asst 1（消除分支发散与负载不均）与 Asst 2（消除锁竞争与异步任务图流水化）的核心目标。

</div>

## 三、官方 5 大编程实验与技能演进全景

CS149 最具含金量的部分在于 5 套覆盖完整硬件光谱的编程实验（总计占课程成绩 56%）。下面的 Lecture 01 官方全景图清晰标定了从 CPU 到 GPU 再到专用 AI 加速器的逐级进阶路径：

![Stanford CS149 Lecture 01 官方幻灯片：五套官方编程实验硬件栈——Asst 1 多核 CPU SIMD/ISPC、Asst 2 异步 DAG 任务图调度器、Asst 3 NVIDIA GPU CUDA 圆渲染器、Asst 4 AWS Trainium2 专用 AI 加速器 DNN 优化、Asst 5 极限性能 CUDA Kernel（含片上 SRAM 分块 Attention 计算）](/assets/images/efficiency_s16.png)

| 实验编号 | 目标硬件平台 | 核心工程任务 | 对应前置理论讲义 | 直达精学指南 |
| :--- | :--- | :--- | :--- | :--- |
| **Asst 1** | Intel Xeon 多核 CPU | 线程负载均衡、手写 SIMD Intrinsics、ISPC Gang/Task、K-Means 向量化 | L01–L03, L05 | [Asst 1 精学版](lab-asst1/) |
| **Asst 2** | 多核共享内存 CPU | 从零构建 Spinning/Sleeping 线程池与支持任意 DAG 依赖的 `runAsyncWithDeps` 运行时 | L04–L06, L15 | [Asst 2 精学版](lab-asst2/) |
| **Asst 3** | NVIDIA GPU (CUDA) | Blelloch Exclusive Scan、Find Repeats、Tile 裁剪与保序并行圆渲染器 | L07–L08 | [Asst 3 精学版](lab-asst3/) |
| **Asst 4** | AWS Trainium2 | NeuronCore SBUF/PSUM 显式片上管理、DMA 双缓冲、矩阵引擎与 NKI FlashAttention | L09–L11 | [Asst 4 精学版](lab-asst4-trainium2/) |
| **Asst 5** | 现代 NVIDIA GPU | 2026.03 最新 `asst5-kernels` 极限调优：Roofline 诊断、SRAM 分块、Warp/Tensor 优化 | L07, L09–L13 | [Asst 5 精学版](lab-asst5-kernels/) |

## 四、按目标角色定制学习路线

不同背景的读者可以根据自身工程需求选择最紧凑的切入路径：

<div class="compare-grid">
  <div class="compare-card">
    <h4>路线 A · AI Infra / GPU & 加速器 Kernel 工程师</h4>
    <p>重点打通硬件算力、存储墙与算子优化闭环：先速通 <a href="lec01-efficiency/">L01</a>、<a href="lec06-perfopt2/">L06（局部性与通信界）</a>、<a href="lec07-gpuarch/">L07（GPU 架构）</a> 与 <a href="lec08-dataparallel/">L08（Scan 原语）</a>，随后精研整个模块 II（<a href="lec09-dnninference/">L09</a>–<a href="lec13-aiperfopt/">L13</a>），并重点拆解 <a href="lab-asst3/">Asst 3</a>、<a href="lab-asst4-trainium2/">Asst 4（Trainium2 NKI）</a> 与 <a href="lab-asst5-kernels/">Asst 5（2026 Kernels）</a>。</p>
  </div>
  <div class="compare-card">
    <h4>路线 B · 高性能 C++ / 系统运行时与并发架构师</h4>
    <p>聚焦多核微架构、调度运行时与共享内存正确性：顺序精读模块 I（<a href="lec01-efficiency/">L01</a>–<a href="lec06-perfopt2/">L06</a>），搭配 <a href="lab-asst1/">Asst 1</a> 与 <a href="lab-asst2/">Asst 2（DAG 任务图运行时）</a>，随后深挖模块 III（<a href="lec14-coherence/">L14 缓存一致性</a>、<a href="lec15-consistency/">L15 内存模型</a>、<a href="lec16-finegrained/">L16 无锁结构</a>、<a href="lec17-transactions/">L17</a>–<a href="lec18-wrapup/">L18 事务内存</a>）。</p>
  </div>
  <div class="compare-card">
    <h4>路线 C · 课程系统修读与考试/面试冲刺</h4>
    <p>严格按 <a href="lec01-efficiency/">L01</a> → <a href="lec18-wrapup/">L18</a> 顺序推进；每学完 4–5 讲立即切入对应书面作业（<a href="written1/">WA1</a> / <a href="written2/">WA2</a> / <a href="written3/">WA3</a> / <a href="written4/">WA4</a>）演练定量计算题，再用各章末尾的折叠自测题检验盲区。</p>
  </div>
</div>

## 五、全课 28 节精学地图

### 模块 I · 多核、SIMD 与 GPU（L01–L08）

- [L01 并行效率与硬件动机](lec01-efficiency/) — 功耗墙、多核/SIMD/专用化演进与 `FAST != EFFICIENT`
- [L02 现代多核 CPU 微架构](lec02-multicore1/) — 超标量 ILP、SIMD 向量指令、SMT 延迟隐藏与存储带宽
- [L03 并行编程抽象与 ISPC](lec03-multicore2/) — 共享内存、消息传递、数据并行与 ISPC Gang 执行机制
- [L04 并行化思维与任务分解](lec04-thoughtprocess/) — 分解→分配→编排→映射四步法与任务依赖图设计
- [L05 性能优化 I：负载调度](lec05-perfopt1/) — 任务粒度权衡、锁竞争消除与分布式 Work-Stealing
- [L06 性能优化 II：局部性](lec06-perfopt2/) — 时间/空间局部性、Cache Blocking、算术强度与 False Sharing
- [L07 GPU 架构与 CUDA](lec07-gpuarch/) — SM 调度器、Warp SIMT 执行、分支发散与资源占用率推导
- [L08 数据并行与 Scan 原语](lec08-dataparallel/) — Work-Efficient Blelloch Scan、Stream Compaction 与并行图算法

### 模块 II · AI 加速器与集群优化（L09–L13）

- [L09 深度神经网络高效推理](lec09-dnninference/) — Prefill/Decode 瓶颈拆解、算术强度、量化与 KV Cache
- [L10 硬件专用化与 AI 芯片](lec10-accelerators/) — Tensor Core、TPU 脉动阵列、Trainium 矩阵引擎与 SBUF
- [L11 专用 AI 硬件编程模型](lec11-proghardware/) — Tile/张量编程范式、NKI 与 Triton、显式 DMA 双缓冲
- [L12 大规模 AI 数据中心映射](lec12-aidatacenter/) — DP/TP/PP/EP 多维并行、NVLink/RDMA 带宽层级与通信隐藏
- [L13 AI 自动性能与编译优化](lec13-aiperfopt/) — 算法-调度解耦、算子融合、Halide/TVM/Triton 自动调优

### 模块 III · 缓存一致性与并发同步（L14–L18）

- [L14 缓存一致性协议](lec14-coherence/) — Snooping（MSI/MESI）状态机、失效风暴与 Directory 扩展
- [L15 同步与内存一致性模型](lec15-consistency/) — Store Buffer 乱序、SC / x86 TSO / ARM 弱序与 Fence 屏障
- [L16 细粒度同步与无锁结构](lec16-finegrained/) — Hand-over-Hand 锁、乐观校验、CAS 与 ABA 问题剖析
- [L17 事务内存（TM）I](lec17-transactions/) — 原子组合语义、Read/Write Set、冲突检测与版本管理
- [L18 事务内存 II 与总复盘](lec18-wrapup/) — 硬件 HTM 容量中止边界、STM/HTM 权衡与 CS149 全课闭环

### 模块 IV · 书面作业与 5 大 Lab 源码

- [WA1 多核架构与 ISPC/SIMD](written1/) — 峰值算力、DAG 关键路径、SMT 延迟隐藏与 SIMD Gang 分化
- [WA2 算子融合、CUDA 与同步](written2/) — Roofline、算子融合与重计算、Warp 分化与 CSR 并行原语
- [WA3 专用硬件与 Line Buffer](written3/) — `LINEBUFF` 双缓冲行数、2D 分块 Halo 与 `METAPIPE` 映射
- [WA4 缓存一致性与并发结构](written4/) — MSI 状态机、LL/SC、SC/TSO 内存序与细粒度锁线性化证明
- [Asst 1 CPU SIMD & ISPC](lab-asst1/) — Mandelbrot 负载均衡、手写 SIMD Intrinsics、ISPC 与 K-Means
- [Asst 2 任务图运行时库](lab-asst2/) — 线程池设计与 `runAsyncWithDeps` 异步 DAG 调度器
- [Asst 3 CUDA 渲染器与 Scan](lab-asst3/) — CUDA Blelloch Scan、Find Repeats 与高性能圆渲染器
- [Asst 4 AWS Trainium2 NKI](lab-asst4-trainium2/) — NeuronCore SBUF/PSUM、显式 DMA 与 NKI FlashAttention
- [Asst 5 2026 GPU Kernels](lab-asst5-kernels/) — 2026 最新 `asst5-kernels` 完整源码剖析与极限优化

## 六、入学诊断自测题（动手建立硬件定量直觉）

在翻开 Lecture 01 之前，尝试用定量方式独立解答下面三道源自 CS149 核心考点的微架构诊断题，再展开核对完整推导。

{% details 自测题 1：多核 × SIMD 的效率陷阱与瓶颈定位 %}

**题目**：一台 16 核服务器 CPU 支持 AVX-512（单核可同时执行 $W = 16$ 个 `float32` 运算，理论最大指令级向量×多核并行度为 $16 \times 16 = 256\times$）。某基准程序原始串行耗时 $T_1 = 100\text{ ms}$，其中 $92\%$ 的时间可完全并行化且无分支发散，其余 $8\%$ 必须严格单线程标量串行执行。
1. 在该 16 核 AVX-512 机器上，该程序的理论最高加速比 $S$ 与硬件并行效率 $E$ 分别是多少？
2. 若公司预算允许你选择以下两个方案之一：**方案 A** 将硬件升级到 64 核 AVX-512；**方案 B** 不换硬件，投入工程人力重构串行段，将串行占比从 $8\%$ 压低至 $1\%$。请定量计算两者的最终执行时间与加速比，并给出工程决策结论。

**解析与推导**：

1. **原始 16 核 AVX-512 性能**：
   已知 $p = 0.92$，$1 - p = 0.08$，$P_{\max} = C \cdot W = 16 \times 16 = 256$。
   并行耗时为：
   $$
   T_{\text{par}} = 100 \times \left(0.08 + \frac{0.92}{256}\right) = 8.0 + 0.3594 = 8.3594\text{ ms}
   $$
   加速比与硬件并行效率分别为：
   $$
   S = \frac{100}{8.3594} \approx 11.96\times, \qquad E = \frac{S}{256} = \frac{11.96}{256} \approx 4.67\%
   $$
   尽管机器提供了 $256\times$ 并行度，但超过 $95\%$ 的算力处于空闲等待状态。

2. **方案 A（升级硬件至 64 核 AVX-512，$P_{\max} = 1024$）**：
   $$
   T_A = 100 \times \left(0.08 + \frac{0.92}{1024}\right) = 8.0 + 0.0898 = 8.0898\text{ ms}, \qquad S_A \approx 12.36\times
   $$
   硬件投入翻了 4 倍，端到端耗时仅缩短 $3.2\%$，仍被死锁在 $1/0.08 = 12.5\times$ 的渐近天花板之下。

3. **方案 B（保留 16 核 AVX-512，软件重构使 $1 - p = 0.01$，$p = 0.99$）**：
   $$
   T_B = 100 \times \left(0.01 + \frac{0.99}{256}\right) = 1.0 + 0.3867 = 1.3867\text{ ms}, \qquad S_B \approx 72.11\times
   $$
   **结论**：方案 B 在零新增硬件采购成本下实现了比方案 A 快 $5.8\times$ 的端到端性能，硬件效率跃升至 $28.2\%$。这正是 CS149 强调“先定位串行与通信瓶颈，再谈硬件扩容”的根本依据。

{% enddetails %}

{% details 自测题 2：算术强度（Arithmetic Intensity）与硬件瓶颈判定 %}

**题目**：某 AI 加速器具备 $1000\text{ TFLOP/s}$（FP16）峰值矩阵算力与 $2\text{ TB/s}$ 的 HBM 显存带宽。考虑一个矩阵乘加核函数 $\mathbf{C} = \mathbf{A}\mathbf{B}$，其中 $\mathbf{A} \in \mathbb{R}^{M \times K}$、$\mathbf{B} \in \mathbb{R}^{K \times N}$ 均以 FP16（每元素 2 字节）存储，假设无片上复用时需从 HBM 完整读取 $\mathbf{A}$、$\mathbf{B}$ 并写回 $\mathbf{C}$。
1. 计算该硬件的**脊点算术强度（Ridge Point / 机器平衡点）** $I_{\text{machine}}$（单位：FLOP/Byte）。
2. 分别考察 **Decode 阶段**（单 token 矩阵-向量乘：$M = 1, K = N = 4096$）与 **Prefill 阶段**（长序列矩阵-矩阵乘：$M = 1024, K = N = 4096$）的理论最低 HBM 访存算术强度，判断二者分别受限于算力（Compute-Bound）还是显存带宽（Memory-Bandwidth-Bound）。

**解析与推导**：

1. **硬件脊点算术强度**：
   $$
   I_{\text{machine}} = \frac{\text{Peak Compute}}{\text{Peak HBM Bandwidth}} = \frac{1000 \times 10^{12}\text{ FLOP/s}}{2 \times 10^{12}\text{ Byte/s}} = 500\text{ FLOP/Byte}
   $$
   这意味着每从 HBM 搬运 1 字节数据，至少需要在片上完成 500 次浮点运算才能喂饱矩阵计算单元。

2. **总计算量与最低总访存量公式**：
   矩阵乘 $\mathbf{C} = \mathbf{A}\mathbf{B}$ 需要 $2MNK$ 次浮点运算（一次乘加记为 2 FLOP）；在理想片上 SRAM 分块复用下，每个输入/输出元素只需进出 HBM 一次，最低总访存字节数为 $2(MK + KN + MN)\text{ Bytes}$。因此理论最高算术强度为：
   $$
   I(M, N, K) = \frac{2MNK}{2(MK + KN + MN)} = \frac{MNK}{MK + KN + MN}\text{ FLOP/Byte}
   $$

3. **Decode 阶段（$M = 1, K = N = 4096$）**：
   $$
   I_{\text{decode}} = \frac{1 \times 4096 \times 4096}{4096 + 4096^2 + 4096} \approx 1.0\text{ FLOP/Byte} \ll 500\text{ FLOP/Byte}
   $$
   **判定**：严重 **Memory-Bandwidth-Bound**。即便硬件有 $1000\text{ TFLOP/s}$ 算力，实测算力被显存带宽锁死在 $2\text{ TB/s} \times 1\text{ FLOP/Byte} = 2\text{ TFLOP/s}$（算力利用率仅 $0.2\%$）。优化方向必须是增大 Batch Size 提高权重复用、权重量化（FP16→INT4 减少字节数）或算子融合。

4. **Prefill 阶段（$M = 1024, K = N = 4096$）**：
   $$
   I_{\text{prefill}} = \frac{1024 \times 4096 \times 4096}{1024 \times 4096 + 4096^2 + 1024 \times 4096} = \frac{1024 \times 4096}{1024 + 4096 + 1024} = \frac{4096}{6} \approx 682.7\text{ FLOP/Byte} > 500\text{ FLOP/Byte}
   $$
   **判定**：**Compute-Bound**。只要通过片上 SRAM/SBUF 分块（Tiling）与显式 DMA 双缓冲实现足够高的片上数据复用，就能接近 $1000\text{ TFLOP/s}$ 的硬件算力天花板。这正是模块 II（L09–L11）与 Asst 4 / Asst 5 的核心定量主线。

{% enddetails %}

{% details 自测题 3：为什么无数据竞争的多核计数程序仍可能越加核越慢？ %}

**题目**：假设你在 8 核 CPU 上声明了一个长度为 8 的全局计数数组 `int counts[8];`，让线程 $t \in \{0,\dots,7\}$ 各自独立递增 `counts[t]` 共 $10^8$ 次。各线程访问互不重叠的数组下标，程序完全没有数据竞争（Data Race），也没有使用任何互斥锁。为什么实际运行时 8 核版本反而可能比单核版本慢数倍？如何以零同步开销彻底消除该退化？

**解析与推导**：

1. **硬件根因——伪共享（False Sharing）与 MESI 失效风暴**：
   现代 CPU 的缓存一致性协议（如 MESI，详见 [L14 缓存一致性协议](lec14-coherence/)）不是按 4 字节 `int` 粒度维护的，而是按 **64 字节缓存行（Cache Line）** 粒度维护的。`int counts[8]` 仅占用 $8 \times 4 = 32\text{ Bytes}$，全部 8 个计数器落在**同一个 64 字节缓存行**中。
   每当核心 $t$ 执行 `counts[t]++` 写入时，其 L1 Cache 必须将该缓存行升级为 `M (Modified)` 状态，从而在片上互连总线上广播 `BusRdX / Invalidate`，强行将其他 7 个核心 L1 中同一缓存行置为 `I (Invalid)`。下一周期另一个核心写入时又触发跨核 Cache-to-Cache 转移与失效，形成剧烈的 **Cache Line Ping-Pong**，把原本 4 周期的 L1 命中写退化为数十至上百周期的跨核一致性事务。

2. **零同步消除方案**：
   - **寄存器/栈局部累加（最优）**：每个线程在自己的局部变量（编译后驻留于核内寄存器）中完成全部 $10^8$ 次累加，循环结束后仅向共享内存写回一次。
   - **缓存行对齐填充（Cache-Line Padding）**：若必须频繁原地更新共享数组，使用 C++11 `alignas(64)` 将每个线程的计数器结构体按 64 字节对齐，确保 `counts[t]` 各自独占一条独立缓存行，彻底消除跨核伪共享（详见 [L06 局部性与伪共享](lec06-perfopt2/)）。

{% enddetails %}

<div class="next-section" markdown="1">

准备好进入第一讲了吗？前往 **[Lecture 01：为什么需要并行？功耗墙、硬件效率与性能演进（精学版）→](lec01-efficiency/)**，从 Dennard 缩放终结与硬件微架构的底层约束出发，开启 Stanford CS149 全栈之旅。

</div>
