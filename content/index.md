本页面是 **Stanford CS149: Parallel Computing**（Fall 2025/2026 中文双版本）的**讲义精译版**总览。原课程由斯坦福大学 Kayvon Fatahalian 教授与 Kunle Olukotun 教授联合讲授（[课程官网](https://gfxcourses.stanford.edu/cs149/fall25)），系统贯穿从多核 CPU 微架构、SIMD 与 GPU 编程，到专用 AI 加速器、大规模数据中心映射，以及多核缓存一致性与无锁/事务并发的完整并行计算栈。

全站共收录 **28 个独立章节**——包含全部 **18 节官方课程讲义**（L01–L18）、**4 套独立书面作业**（Written 1–4）与 **5 套官方编程实验**（Asst 1–5，含最新 AWS Trainium2 NKI 与 2026 GPU Kernels），并以**讲义精译版**与 [**交互精学版**](guide/) 双版本呈现，总计 56 页。

<div class="announce" markdown="1">

**双版本对照阅读说明**：本站每个章节均提供两套独立页面并支持顶栏一键切换。**讲义精译版**（当前版本，在线地址：[seanium.github.io/stanford-cs149-cn/](https://seanium.github.io/stanford-cs149-cn/)）忠实对照官方幻灯片、数学推导、书面作业与实验源码逐节展开，确保零信息遗漏；**交互精学版**（[进入总览](guide/)，在线地址：[seanium.github.io/stanford-cs149-cn/guide/](https://seanium.github.io/stanford-cs149-cn/guide/)）在覆盖全部核心知识点的基础上补充架构图解、交互式量化计算器与深度自测，适合建立直觉与高效复盘。

</div>

## 一、课程核心主题与硬件演进主线

在 Lecture 01 开篇，两位主讲教授将并行计算机定义为“一组协同工作以快速求解问题的处理单元集合”（a collection of processing elements that cooperate to solve problems quickly）。衡量并行计算性能的基本指标是 $P$ 个处理单元相对于单处理器的**加速比**（Speedup）与**硬件并行效率**（Parallel Efficiency）：

$$
\text{Speedup}(P) = \frac{T_1}{T_P}, \qquad E(P) = \frac{\text{Speedup}(P)}{P}
$$

其中 $T_1$ 为单处理器执行时间，$T_P$ 为 $P$ 个处理单元协同执行时间。围绕如何在真实硬件上逼近理想加速比并保持高资源利用率，CS149 全学期确立了三大核心主题：

1. **设计与编写可扩展的并行程序**（Designing and Writing Parallel Programs that Scale）：建立从串行算法到并行执行的系统化工程思维——分解（Decomposition）、分配（Assignment）、编排（Orchestration）与映射（Mapping），有效控制任务负载不均与通信/同步开销，并掌握多核线程、ISPC（SPMD on SIMD）、异步任务图运行时、CUDA 与 Tile 级编程抽象。
2. **理解并行计算机的硬件实现**（Parallel Computer Hardware Implementation）：深入处理器与存储互连体系内部，剖析超标量（Superscalar）乱序执行、宽向量 SIMD、硬件多线程（SMT）、GPU 的 SIMT 调度与片上存储层级、AI 专用矩阵引擎与显式片上存储（SBUF / PSUM），以及监听/目录缓存一致性与硬件内存模型，在性能、编程便利性与硬件面积/功耗成本之间做出定量权衡。
3. **建立硬件效率思维**（Thinking about Efficiency：`FAST != EFFICIENT`）：程序在并行机上跑得更快并不意味着高效利用了硬件——在 10 核机器上仅获得 $2\times$ 加速比意味着 $80\%$ 算力处于闲置状态。从程序员视角，应使计算与访存贴合机器的 Roofline 天花板；从硬件架构师视角，则需在硅片面积与功耗墙约束下最大化单位成本与单位能耗的有效算力。

自 Dennard 缩放律（Dennard Scaling）终结与 CMOS 功耗墙（Power Wall）显现以来，处理器演进不再依靠单核主频提升，而是沿着“多核化 → 宽向量 SIMD / 高吞吐 GPU SIMT → 领域专用 AI 加速器”的路径持续分化。下图出自 Lecture 07 官方幻灯片，回顾了 2007 年 CUDA 诞生之前 GPU 仅通过固定图形渲染管线（`drawPrimitives(vertex_buffer)`）对外暴露算力的历史起点——硬件抽象如何从固定功能管线走向通用 SIMT，又在深度学习时代进一步演进为显式张量/Tile 编程模型，正是 CS149 串联体系结构与并行软件的核心主线：

![Stanford CS149 Lecture 07 官方幻灯片：2007 年以前 GPU 仅提供固定图形渲染管线（顶点缓冲输入 → 顶点处理 → 图元装配 → 光栅化 → 片元处理 → 像素输出），应用只能通过 drawPrimitives 调用 GPU 算力，这成为通用并行计算模型 CUDA 与后续 AI 加速器编程栈演进的历史起点](/assets/images/gpuarch_s22.png)

## 二、课程组织、考核权重与实验栈全景

Stanford CS149（Fall 2025/2026）不强制指定纸质教材，全部教学内容由 **18 节正课讲义**、**4 套书面作业**与 **5 套高强度编程实验**闭环组成。官方总评考核权重如下：

| 考核模块 | 权重 | 形式与核心说明 |
| :--- | :---: | :--- |
| **5 套编程实验**（Programming Assignments 1–5） | **56%** | 可选 2 人结对完成；Asst 1–4 共享全学期 8 天 Late Days（Asst 5 不可使用）；横跨多核 CPU、任务图引擎、CUDA、AWS Trainium2 与 2026 GPU Kernel |
| **期末考试**（Final Exam） | **16%** | 全学期综合考核，重点覆盖 AI 加速器与集群映射、缓存一致性协议、内存模型与并发同步 |
| **4 套书面作业**（Written Assignments 1–4） | **12%** | 3 人随机组队并引入组内互评，改编自往年真题，强化微架构定量推导、Roofline 分析与并发正确性证明 |
| **期中考试**（Midterm Exam） | **12%** | 2 小时考核，聚焦多核 CPU 微架构、并行分解与优化、GPU 硬件架构及数据并行原语 |
| **每讲课堂参与**（Per-lecture Participation） | **4%** | 首讲之后共 17 讲，完成至少 15 讲随堂测验或课后 36 小时内线上替代测验即可拿满 |

下图来自 Lecture 01 官方幻灯片，展示了 5 套官方编程实验在硬件平台与系统层次上的逐级递进——从多核 CPU 上的 SIMD/ISPC、异步 DAG 任务依赖调度器、NVIDIA GPU CUDA 并行渲染器，一路推进到专用 AI 加速器（AWS Trainium2）上的 DNN 算子优化与片上 SRAM 分块极致 CUDA Kernel 开发：

![Stanford CS149 Lecture 01 官方幻灯片：五套核心编程实验全景——Asst 1 多核 CPU ISPC/SIMD、Asst 2 异步任务图调度、Asst 3 NVIDIA GPU CUDA 圆渲染器、Asst 4 专用 AI 加速器（AWS Trainium2）DNN 算子优化、Asst 5 极限性能 CUDA Kernels（片上 SRAM 分块矩阵与 Attention 计算）](/assets/images/efficiency_s16.png)

## 三、全课 28 节完整目录（四大模块）

全课按知识纵深划分为四个模块，全部章节均已打通讲义精译版与交互精学版链接，便于顺序精读或按专题检索。

### 模块 I · 多核、SIMD 与 GPU（L01–L08）

奠定单机并行硬件机制与软件并行化工程方法论：从功耗墙与 CPU 微架构（超标量、AVX/SSE、SMT）出发，建立 ISPC 与并行四步法思维，攻克负载均衡、Work-Stealing、访存局部性与伪共享瓶颈，继而深入 GPU SIMT 执行模型与工作高效的数据并行 Scan 原语。

| 章节 | 讲义精译版 | 交互精学版 | 核心内容与关键技术 |
| :--- | :--- | :--- | :--- |
| **Lec 01** | [L01 并行效率与硬件动机](lec01-efficiency/) | [精学版](guide/lec01-efficiency/) | Dennard 缩放终结、功耗墙、多核/SIMD/专用硬件趋势与并行软件性能思维 |
| **Lec 02** | [L02 现代多核 CPU 微架构](lec02-multicore1/) | [精学版](guide/lec02-multicore1/) | 超标量 ILP、向量指令（AVX/SSE）、硬件多线程延迟隐藏（SMT）与片上存储带宽约束 |
| **Lec 03** | [L03 并行编程抽象与 ISPC](lec03-multicore2/) | [精学版](guide/lec03-multicore2/) | 共享地址空间、消息传递、数据并行抽象与 ISPC 跨通道 Gang 执行机制 |
| **Lec 04** | [L04 并行化思维与任务分解](lec04-thoughtprocess/) | [精学版](guide/lec04-thoughtprocess/) | 分解、分配、编排与映射四步法、任务依赖图、静态 vs 动态分配与局部性设计范式 |
| **Lec 05** | [L05 性能优化 I：负载调度](lec05-perfopt1/) | [精学版](guide/lec05-perfopt1/) | 负载均衡、分块粒度权衡、中心任务队列争用与分布式 Work-Stealing 双端队列 |
| **Lec 06** | [L06 性能优化 II：局部性](lec06-perfopt2/) | [精学版](guide/lec06-perfopt2/) | 时间/空间局部性、Cache Blocking、通信-计算比与伪共享（False Sharing）消除 |
| **Lec 07** | [L07 GPU 架构与 CUDA](lec07-gpuarch/) | [精学版](guide/lec07-gpuarch/) | SM 硬件调度、Warp SIMT 执行、寄存器/Shared Memory 占用率与 CUDA 内存层级 |
| **Lec 08** | [L08 数据并行与 Scan 原语](lec08-dataparallel/) | [精学版](guide/lec08-dataparallel/) | Blelloch 上扫/下扫 $O(N)$ 工作高效 Prefix Sum（Scan）、Stream Compaction 与并行图/渲染应用 |

### 模块 II · AI 加速器与集群优化（L09–L13）

聚焦现代 AI 基础设施的核心硬件与系统栈：剖析深度神经网络推理的计算/访存瓶颈与 KV Cache 约束，拆解 Tensor Core、TPU 脉动阵列与 Trainium 架构，切入 Tile/张量级显式 DMA 编程范式，并延伸至大规模 AI 数据中心并行映射与自动化编译调度搜索。

| 章节 | 讲义精译版 | 交互精学版 | 核心内容与关键技术 |
| :--- | :--- | :--- | :--- |
| **Lec 09** | [L09 深度神经网络高效推理](lec09-dnninference/) | [精学版](guide/lec09-dnninference/) | CNN/Transformer 算术强度、Prefill/Decode 瓶颈、量化与 KV Cache |
| **Lec 10** | [L10 硬件专用化与 AI 芯片](lec10-accelerators/) | [精学版](guide/lec10-accelerators/) | 通用核心触顶原因、Tensor Core、TPU 脉动阵列、Trainium 矩阵引擎与片上 SRAM（SBUF） |
| **Lec 11** | [L11 专用 AI 硬件编程模型](lec11-proghardware/) | [精学版](guide/lec11-proghardware/) | 从 SIMT 线程级转向 Tile/张量级编程、NKI 与 Triton、显式 DMA 与双缓冲流水线 |
| **Lec 12** | [L12 大规模 AI 数据中心映射](lec12-aidatacenter/) | [精学版](guide/lec12-aidatacenter/) | DP/TP/PP/EP 多维并行映射、NVLink/Scale-Out 带宽层级与集合通信延迟隐藏 |
| **Lec 13** | [L13 AI 自动性能与编译优化](lec13-aiperfopt/) | [精学版](guide/lec13-aiperfopt/) | Halide/TVM/Triton 调度解耦、算子融合、调度空间搜索与 Auto-tuning 代码生成 |

### 模块 III · 缓存一致性与并发同步（L14–L18）

深入共享内存多处理器的正确性基石与扩展边界：系统推导总线监听与目录缓存一致性状态机，解析硬件乱序重排与主流内存一致性模型，进而掌握细粒度锁、无锁数据结构与软硬件事务内存的设计权衡。

| 章节 | 讲义精译版 | 交互精学版 | 核心内容与关键技术 |
| :--- | :--- | :--- | :--- |
| **Lec 14** | [L14 缓存一致性协议](lec14-coherence/) | [精学版](guide/lec14-coherence/) | 写失效 vs 写更新、Snooping（MSI/MESI）状态机转换、总线带宽墙与 Directory 目录协议 |
| **Lec 15** | [L15 同步与内存一致性模型](lec15-consistency/) | [精学版](guide/lec15-consistency/) | 线程同步原语、Store Buffer 重排、顺序一致性（SC）、x86 TSO、ARM 弱序与 Memory Fence |
| **Lec 16** | [L16 细粒度同步与无锁结构](lec16-finegrained/) | [精学版](guide/lec16-finegrained/) | Hand-over-Hand 锁、乐观并发、原子 CAS、ABA 问题与无锁链表/队列正确性证明 |
| **Lec 17** | [L17 事务内存（TM）I](lec17-transactions/) | [精学版](guide/lec17-transactions/) | 原子语义、乐观并发、Read/Write Set 追踪、冲突检测、版本管理与 STM/HTM 权衡 |
| **Lec 18** | [L18 事务内存 II 与总复盘](lec18-wrapup/) | [精学版](guide/lec18-wrapup/) | Intel TSX/HTM 缓存容量中止边界、组合性优势与 CS149 全栈并行计算原则闭环 |

### 模块 IV · 官方书面题与 5 大 Lab 源码

覆盖全部 4 套官方书面作业全题精解与 5 套官方 GitHub 编程实验完整源码剖析，将课堂定量模型直接映射到真实代码与硬件剖析指标。

| 章节 | 讲义精译版 | 交互精学版 | 核心内容与实战目标 |
| :--- | :--- | :--- | :--- |
| **WA 1** | [WA1 多核架构与 ISPC/SIMD](written1/) | [精学版](guide/written1/) | 峰值算力公式、DAG 关键路径与 ILP、多线程延迟隐藏与 SIMD 分化全题详解 |
| **WA 2** | [WA2 算子融合、CUDA 与同步](written2/) | [精学版](guide/written2/) | Roofline 拐点、ISPC/CUDA Warp 分化代价、CSR 数据并行扫描与 Amdahl 定律 |
| **WA 3** | [WA3 专用硬件与 Line Buffer](written3/) | [精学版](guide/written3/) | Line Buffer 双缓冲行数证明、2D 分块 Halo 权衡、AI 加速器调度与异构性能建模 |
| **WA 4** | [WA4 缓存一致性与并发结构](written4/) | [精学版](guide/written4/) | MSI 总线事务与伪共享、LL/SC 仲裁与 ABA、TSO/弱内存序重排及细粒度锁证明 |
| **Asst 1** | [Asst 1 CPU SIMD & ISPC](lab-asst1/) | [精学版](guide/lab-asst1/) | Mandelbrot 负载均衡、手写 Vector Intrinsics、ISPC Gang/Task 并行与 K-Means 优化 |
| **Asst 2** | [Asst 2 任务图运行时库](lab-asst2/) | [精学版](guide/lab-asst2/) | Spinning vs Sleeping 线程池、条件变量同步与 `runAsyncWithDeps` 异步 DAG 拓扑调度 |
| **Asst 3** | [Asst 3 CUDA 渲染器与 Scan](lab-asst3/) | [精学版](guide/lab-asst3/) | Blelloch Exclusive Scan、Find Repeats、像素 Tile 裁剪、Shared Memory 过滤与保序 Alpha 混合 |
| **Asst 4** | [Asst 4 AWS Trainium2 NKI](lab-asst4-trainium2/) | [精学版](guide/lab-asst4-trainium2/) | NeuronCore SBUF/PSUM 片上存储架构、显式 DMA 搬运、矩阵引擎与 FlashAttention |
| **Asst 5** | [Asst 5 2026 GPU Kernels](lab-asst5-kernels/) | [精学版](guide/lab-asst5-kernels/) | 官方 `asst5-kernels`（2026.03 最新版）完整源码拆解、瓶颈分析与极限优化路径 |

## 四、项目源码与本地构建

本站全部源码托管于 [GitHub · Seanium/stanford-cs149-cn](https://github.com/Seanium/stanford-cs149-cn)。项目通过 `build.mjs` 将 `content/`（讲义精译版）与 `content-guide/`（交互精学版）统一构建至 `docs/` 与 `docs/guide/`，自动完成代码语法高亮、MathJax 公式保护、双版本导航互链与侧栏目录生成。在本地预览或二次构建只需执行：

```bash
npm install
npm run build
```

<div class="next-section" markdown="1">

从 [**Lecture 01：为什么需要并行？功耗墙、硬件效率与性能演进 →**](lec01-efficiency/) 开始顺序精读全部讲义，或切换至 [**交互精学版总览 →**](guide/) 查看硬件全栈架构图并体验交互式并行效率建模。

</div>
