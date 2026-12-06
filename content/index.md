本页面是 **Stanford CS149: Parallel Computing（Fall 2025/2026）** 中文双版本独立讲义站的**讲义精译版总览**。原课程由斯坦福大学 **Kayvon Fatahalian** 教授与 **Kunle Olukotun** 教授联合讲授，完整覆盖从现代多核 CPU 微架构（Superscalar / SIMD / SMT）、NVIDIA GPU（SIMT / CUDA / Shared Memory）、专用 AI 硬件加速器（Tensor Core / TPU 脉动阵列 / AWS Trainium2 NKI），到大规模 AI 数据中心集群映射、多核缓存一致性（MSI / MESI / Directory）、内存一致性模型（SC / TSO / Relaxed）、无锁数据结构与事务内存（STM / HTM）的全栈并行计算体系。

如果你希望在通读讲义前先建立硬件-软件全栈心智模型、通过交互式计算器量化 Amdahl 串行瓶颈与多核/SIMD 并行效率、并按工程师岗位规划学习路线，请切换至 **[交互精学版总览 →](guide/)**。

<div class="announce" markdown="1">

**双版本对照阅读说明**：本站每一讲、书面题与官方编程实验均提供两套独立页面。**讲义精译版（当前版本）**逐页忠实还原官方 Slide、数学推导、实验规范与 Starter/参考代码，保证零信息丢失；**交互精学版（[`guide/`](guide/)）**在覆盖全部知识点的基础上展开公式细节、补充微架构时序图解、内置交互实验组件与深度自测题，便于系统内化。

</div>

## 一、课程核心主题与体系定位

在 Lecture 01 开篇，Prof. Kayvon Fatahalian 与 Prof. Kunle Olukotun 将并行计算机定义为“协同工作以快速求解问题的处理单元集合”，并明确提出贯穿 CS149 全学期的**三大核心主题**：

1. **编写可扩展的并行程序（Designing and Writing Parallel Programs that Scale）**：掌握将串行问题转化为高效并行执行的系统化思维——分解（Decomposition）、分配（Assignment）、编排（Orchestration）与映射（Mapping），并熟练运用多核线程、ISPC（SPMD on SIMD）、任务图运行时、CUDA 与 AI 加速器 Tile 编程抽象。
2. **理解并行计算机硬件实现（Parallel Computer Hardware Implementation）**：深入处理器内部微架构与存储互连体系（L1/L2/L3 Cache、Shared Memory / SBUF、显式 DMA、NVLink 与片上监听/目录总线），理解“为何硬件特性直接决定软件性能上限”，并权衡性能、编程便利性与硬件面积/功耗成本。
3. **建立效率意识（Thinking about Efficiency：`FAST != EFFICIENT`）**：程序在并行机上跑得更快并不意味着充分压榨了硬件能力——例如在 10 核机器上仅获得 $2\times$ 加速比意味着 80% 的算力闲置。从程序员视角，需要使软件贴合给定机器的计算与带宽天花板；从硬件架构师视角，则需在给定硅片面积与热设计功耗（TDP）预算内配置单位能耗性能最高的计算单元。

随着 Dennard 缩放律（Dennard Scaling）终结与单核主频触及功耗墙，现代计算系统从通用标量核一路演进至多核 SIMD CPU、高吞吐 SIMT GPU 以及面向矩阵乘加的专用 AI 加速器。下方的课程官方幻灯片展示了在 2007 年 CUDA 诞生之前，GPU 仅能通过固定图形渲染管线（`drawPrimitives(vertex_buffer)`）对外暴露算力的历史起点，这一硬件抽象的演进正是 CS149 连接传统多核并行与现代 AI 系统架构的主线之一：

![Stanford CS149 Lecture 07 官方幻灯片：2007 年以前 GPU 仅支持固定图形渲染管线（顶点缓冲输入 → 顶点处理 → 图元装配 → 光栅化 → 片元处理 → 像素输出），应用只能通过 drawPrimitives 调用 GPU 算力，这直接催生了通用并行计算模型 CUDA 与后续 AI 专用编程栈](/assets/images/gpuarch_s22.png)

## 二、课程组织、考核结构与实验全景（Fall 2025/2026）

Stanford CS149（Fall 2025/2026）不强制指定纸质教科书，所有核心知识通过 **18 讲课程讲义**、**4 套书面作业（Written Assignments）** 与 **5 套高强度编程实验（Programming Assignments）** 闭环串联。官方考核权重如下：

| 考核模块 | 权重 | 形式与核心说明 |
| :--- | :---: | :--- |
| **5 套编程实验（Programming Assignments 1–5）** | **56%** | 可选 2 人组队；Asst 1–4 共享 8 天 Late Days 额度（Asst 5 不可使用）；覆盖 Xeon 多核/SIMD、任务图引擎、CUDA 渲染器、AWS Trainium2 与 2026 前沿 GPU Kernel |
| **4 套书面作业（Written Assignments 1–4）** | **12%** | 3 人随机组队，由往年真题改编，聚焦体系结构定量推导、Roofline/访存分析与并发正确性证明 |
| **期中考试（Midterm Exam）** | **12%** | 2 小时闭卷考核，聚焦多核微架构、并行分解优化、GPU 架构与数据并行原语 |
| **期末考试（Final Exam）** | **16%** | 全学期综合考核，重点覆盖 AI 加速器与集群映射、缓存一致性协议、内存模型与并发同步 |
| **随堂测验（Per-lecture Participation）** | **4%** | 后续 17 讲中完成至少 15 次随堂或 36 小时内线上测验即可拿满 |

下图来自 Lecture 01 官方幻灯片，直观呈现了 CS149 五套官方编程实验所横跨的硬件平台与核心任务——从 Intel Xeon 多核 SIMD/ISPC、异步 DAG 任务图调度器、NVIDIA GPU CUDA 渲染器，直达 AWS Trainium2 AI 加速器与 2026 极限性能 CUDA Kernel（含片上 SRAM 分块 FlashAttention 数据流）：

![Stanford CS149 Lecture 01 官方幻灯片：五套核心编程实验全景——Asst 1 多核 CPU ISPC/SIMD、Asst 2 异步任务图调度、Asst 3 NVIDIA GPU CUDA 圆渲染器、Asst 4 专用 AI 加速器（AWS Trainium2）DNN 算子优化、Asst 5 极限性能 CUDA Kernels（片上 SRAM 分块矩阵与 Attention 计算）](/assets/images/efficiency_s16.png)

## 三、全课 28 节独立讲义与实验总目录

全课按技术纵深划分为四个模块，共 **18 讲正课 + 4 套独立书面作业精解 + 5 套官方 Lab 源码精解**（全部 28 个独立章节均已打通讲义精译版与交互精学版双链接）：

### 模块 I · 多核 CPU、SIMD 与 GPU 并行基础（L01–L08）

夯实单机并行硬件机制与软件并行化方法论：从功耗墙出发，拆解超标量、SIMD 与硬件多线程（SMT），建立 SPMD on SIMD（ISPC）与并行四步法思维，攻克负载均衡、局部性与伪共享瓶颈，最终进入 NVIDIA GPU 的 SIMT 架构与 Work-Efficient 数据并行算法。

| 章节 | 讲义精译版 | 交互精学版 | 核心主题与关键技术 |
| :--- | :--- | :--- | :--- |
| **Lec 01** | [L01 并行效率与硬件动机](lec01-efficiency/) | [精学版](guide/lec01-efficiency/) | Dennard 缩放终结、功耗墙、多核/SIMD/专用化演进、`FAST != EFFICIENT` |
| **Lec 02** | [L02 现代多核 CPU 微架构](lec02-multicore1/) | [精学版](guide/lec02-multicore1/) | 超标量 ILP、AVX/SSE 向量指令、硬件多线程（SMT）延迟隐藏与存储带宽约束 |
| **Lec 03** | [L03 并行编程抽象与 ISPC](lec03-multicore2/) | [精学版](guide/lec03-multicore2/) | 共享地址空间、消息传递、数据并行抽象、ISPC Gang 跨通道 SPMD 执行模型 |
| **Lec 04** | [L04 并行化思维与任务分解](lec04-thoughtprocess/) | [精学版](guide/lec04-thoughtprocess/) | 分解→分配→编排→映射四步法、任务依赖图、静态 vs 动态分配与局部性规划 |
| **Lec 05** | [L05 性能优化 I：负载调度](lec05-perfopt1/) | [精学版](guide/lec05-perfopt1/) | 负载均衡、任务切分粒度权衡、中心队列锁争用与分布式 Work-Stealing 双端队列 |
| **Lec 06** | [L06 性能优化 II：局部性](lec06-perfopt2/) | [精学版](guide/lec06-perfopt2/) | 时间/空间局部性、Cache Blocking、通信-计算比（算术强度）与 False Sharing 消除 |
| **Lec 07** | [L07 GPU 架构与 CUDA](lec07-gpuarch/) | [精学版](guide/lec07-gpuarch/) | SM 硬件调度、Warp SIMT 锁步执行、分支发散、寄存器/Shared Memory 占用率 |
| **Lec 08** | [L08 数据并行与 Scan 原语](lec08-dataparallel/) | [精学版](guide/lec08-dataparallel/) | Blelloch 上扫/下扫 $O(N)$ Work-Efficient Prefix Sum、Stream Compaction 与并行过滤 |

### 模块 II · 专用 AI 加速器、集群映射与编译优化（L09–L13）

Fall 2025/2026 版本最具前瞻性的现代 AI Infra 核心模块：从深度神经网络推理的 Roofline 与 KV Cache 瓶颈出发，剖析矩阵专用引擎与片上显式 SRAM 架构，转向 Tile/张量级编程范式，并扩展至千卡级 AI 数据中心并行映射与自动化调度编译栈。

| 章节 | 讲义精译版 | 交互精学版 | 核心主题与关键技术 |
| :--- | :--- | :--- | :--- |
| **Lec 09** | [L09 深度神经网络高效推理](lec09-dnninference/) | [精学版](guide/lec09-dnninference/) | CNN/Transformer 算术强度分析、Prefill（计算受限）vs Decode（访存受限）、量化与 KV Cache |
| **Lec 10** | [L10 硬件专用化与 AI 芯片](lec10-accelerators/) | [精学版](guide/lec10-accelerators/) | 通用核心能效墙、NVIDIA Tensor Core、Google TPU 脉动阵列、AWS Trainium 架构与片上 SBUF |
| **Lec 11** | [L11 专用 AI 硬件编程模型](lec11-proghardware/) | [精学版](guide/lec11-proghardware/) | 从线程级 SIMT 转向 Tile/张量级编程、NKI 与 Triton、显式 DMA 与双缓冲流水线重叠 |
| **Lec 12** | [L12 大规模 AI 数据中心映射](lec12-aidatacenter/) | [精学版](guide/lec12-aidatacenter/) | DP/TP/PP/EP 多维并行映射、Scale-Up（NVLink）与 Scale-Out 互连层级、AllReduce 通信隐藏 |
| **Lec 13** | [L13 AI 自动性能与编译优化](lec13-aiperfopt/) | [精学版](guide/lec13-aiperfopt/) | Halide/TVM/Triton 算法与调度解耦、算子融合（Operator Fusion）、调度空间搜索与 Auto-tuning |

### 模块 III · 缓存一致性、内存模型与并发同步（L14–L18）

深入共享内存多处理器的正确性基石：从硬件层面的缓存一致性状态机与存储缓冲区乱序行为，一直延伸到软件层面的原子原语、细粒度锁、无锁数据结构与硬件/软件事务内存。

| 章节 | 讲义精译版 | 交互精学版 | 核心主题与关键技术 |
| :--- | :--- | :--- | :--- |
| **Lec 14** | [L14 缓存一致性协议](lec14-coherence/) | [精学版](guide/lec14-coherence/) | 写失效 vs 写更新、Snooping 总线监听（MSI / MESI）状态转移、总线带宽墙与 Directory 目录协议 |
| **Lec 15** | [L15 同步与内存一致性模型](lec15-consistency/) | [精学版](guide/lec15-consistency/) | 锁/屏障实现、Store Buffer 重排、顺序一致性（SC）、x86 TSO、ARM 弱序与 Memory Fence |
| **Lec 16** | [L16 细粒度同步与无锁结构](lec16-finegrained/) | [精学版](guide/lec16-finegrained/) | Hand-over-Hand 细粒度锁、乐观并发校验、原子 CAS、ABA 问题与无锁链表/队列正确性 |
| **Lec 17** | [L17 事务内存（TM）I](lec17-transactions/) | [精学版](guide/lec17-transactions/) | 原子块（Atomic Block）组合性语义、Read/Write Set 追踪、冲突检测（Eager vs Lazy）与版本管理 |
| **Lec 18** | [L18 事务内存 II 与总复盘](lec18-wrapup/) | [精学版](guide/lec18-wrapup/) | 硬件事务内存（Intel TSX / HTM）缓存容量中止边界、STM/HTM 权衡与 CS149 全栈原则闭环 |

### 模块 IV · 官方书面作业与 5 大编程实验源码精解

理论落地与极限性能调优实战区：涵盖 4 套官方书面作业全题精译与推导，以及 5 套官方编程实验（含最新 AWS Trainium2 NKI 与 2026.03 `asst5-kernels`）的完整代码结构、硬件瓶颈分析与优化路径。

| 章节 | 讲义精译版 | 交互精学版 | 核心主题与实战目标 |
| :--- | :--- | :--- | :--- |
| **WA 1** | [WA1 多核架构与 ISPC/SIMD](written1/) | [精学版](guide/written1/) | 峰值算力公式、DAG 关键路径与 ILP、多线程延迟隐藏、缓存复用与 SIMD 分化 |
| **WA 2** | [WA2 算子融合、CUDA 与同步](written2/) | [精学版](guide/written2/) | Roofline 算术强度与算子融合、ISPC/CUDA Warp 分化代价与并行扫描/同步 |
| **WA 3** | [WA3 专用硬件与 Line Buffer](written3/) | [精学版](guide/written3/) | Line Buffer 双缓冲行数、2D Halo 冗余计算、AI 加速器调度与 Meta-Pipelining |
| **WA 4** | [WA4 缓存一致性与并发结构](written4/) | [精学版](guide/written4/) | MSI 一致性状态机、LL/SC 与 ABA、SC/TSO/弱内存模型重排及细粒度锁证明 |
| **Asst 1** | [Asst 1 CPU SIMD & ISPC](lab-asst1/) | [精学版](guide/lab-asst1/) | Mandelbrot 线程负载均衡、手写 Vector Intrinsics、ISPC Gang/Task 并行与 K-Means 优化 |
| **Asst 2** | [Asst 2 任务图运行时库](lab-asst2/) | [精学版](guide/lab-asst2/) | C++ 高性能线程池（Spinning vs Sleeping）、条件变量同步与 `runAsyncWithDeps` 异步 DAG 调度器 |
| **Asst 3** | [Asst 3 CUDA 渲染器与 Scan](lab-asst3/) | [精学版](guide/lab-asst3/) | CUDA Blelloch Exclusive Scan、Find Repeats、像素 Tile 裁剪、Shared Memory 过滤与保序混合 |
| **Asst 4** | [Asst 4 AWS Trainium2 NKI](lab-asst4-trainium2/) | [精学版](guide/lab-asst4-trainium2/) | NeuronCore SBUF/PSUM 片上存储层级、显式 DMA 搬运、脉动矩阵引擎与 NKI FlashAttention 实战 |
| **Asst 5** | [Asst 5 2026 GPU Kernels](lab-asst5-kernels/) | [精学版](guide/lab-asst5-kernels/) | 官方 `asst5-kernels`（2026.03 最新版）完整源码拆解、Roofline 瓶颈诊断与 CUDA Kernel 极限优化 |

<div class="next-section" markdown="1">

准备开始系统学习？你可以从 **[Lecture 01：为什么需要并行？功耗墙、硬件效率与性能演进 →](lec01-efficiency/)** 顺序精读讲义，或先前往 **[交互精学版总览 →](guide/)** 查看硬件全栈架构图、体验 Amdahl × SIMD 交互计算器并选择专属学习路径。

</div>
