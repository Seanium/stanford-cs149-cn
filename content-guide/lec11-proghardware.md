本精学导读面向 **Stanford CS149 Lecture 11: Programming Specialized Hardware for AI**（完整 60 页官方幻灯片逐页精译见 [讲义精译版 →](../../lec11-proghardware/)）。在 [Lecture 10](../lec10-accelerators/) 揭示了为何通用处理器在功耗墙下必然让位于专用硅片之后，本讲直击整个 AI 基础设施栈中最棘手的软件命题：**当底层硬件演变为“巨型 2D 脉动矩阵阵列 + 软件显式片上 SRAM + 异步 DMA 引擎 + 空间数据流网格”时，程序员与编译器究竟该如何编排计算，才能稳定榨出 90% 以上的物理峰值算力？** 我们将沿三条代表性工业路线——**Google TPU 脉动阵列**、**NVIDIA H100/B100 与 ThunderKittens DSL**、**SambaNova SN40L RDU 与 Metapipelining**——逐层建立第一性原理数学模型、代码级微架构直觉，并直接贯通 **CS149 Asst 4（AWS Trainium2 NKI）** 的显式分块与双缓冲推导。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">物理起点 · 异步执行与硬件彩票</div>
    <p>从同步阻塞气泡与算术强度标度律出发，看懂为何 Tensor Core 独占 98% 算力，以及专用化如何逼迫软件转向显式异步。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">GPU 极限压榨 · H100/B100 与 ThunderKittens</div>
    <p>逐行拆解 TMA、TMEM、单线程 MMA 与 ThunderKittens 四级流水线，精确核算 98.4% 寄存器配额与 228 KiB SMEM 边界。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">数据流革命 · SN40L 与 Metapipelining</div>
    <p>穿透无指令流 PCU/PMU/AGCU 空间布局、双缓冲元流水线与 Llama 3.1 8B 整层融合如何削减百倍 Kernel 启动。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">实战直通 · 显式 DMA 与 Trainium2 NKI</div>
    <p>严格推导 DMA-计算重叠充要条件、Little's Law 流水深度与 Asst 4 分区维 P≤128 和 PSUM 8-Bank 硬约束。</p>
  </div>
</div>

---

## 一、核心脉络与直觉建立：专用硬件的编程危机与三条路线

### 1.1 功耗墙下的必然演化：从同步阻塞到软硬件协同异步

回顾能效与可编程性权衡谱系（Slide 3，Pat Hanrahan 设计）：可编程性引入的取指、译码、分支预测与动态调度逻辑会直接吞噬硅片能效——在经典嵌入式处理器能耗剖面中（Dally et al., 2008），**指令供给占 42%、数据供给占 28%、时钟与控制占 24%，真正消耗在算术逻辑本身的能量仅占 6%**。从通用 CPU（$1\times$）向右走向 GPU（约 $10\times$）、领域专用加速器 DSA（如 Google TPU，约 $20\times$）、FPGA（约 $50\times$，学界尚无定论）乃至固定功能 ASIC（$100\text{–}1000\times$，但 NRE 设计验证成本高达数千万至数亿美元），硬件每向前跨出一步，都在用更窄的编程接口换取更高的 $\text{Perf/Watt}$。

一旦硬件剥离了庞大的乱序执行（Out-of-Order Execution）重排序缓冲与透明多级缓存，**同步阻塞执行**（Synchronous Blocking Execution，Slide 4）就会立刻暴露出致命的效率黑洞：

- **同步阻塞时间线**：`LD0 → AO0 → ST0 → LD1 → AO1 → ST1 → LD2 → AO2 → ST2`。在任一时刻，加载引擎、计算引擎与写回引擎三者仅有一处工作，其余硬件全程空等气泡；
- **异步非阻塞时间线**（Slide 5）：在前序操作尚未落定之前即提前发射后续操作（`LD_a1` 与 `AO_a0`、`ST_a0` 深度重叠）。既然 AI 芯片无法承受 CPU 级纯硬件乱序引擎的面积与功耗税，唯一出路便是 **软硬件协同异步**（Software + Hardware）：硬件暴露异步拷贝、异步矩阵乘与轻量级屏障原语，由软件或编译器显式编排跨迭代流水线。

这种硬件剧变带来了巨大的现实经济与工程冲击（Slides 31–33）：
1. **算力极度向矩阵核坍缩**：从 P100 到 B200，NVIDIA GPU 中 **Tensor Core 占整卡峰值算力的比重从 50%（P100）→ 89%（V100）→ 94%（A100）→ 96%（H100）飙升至 98%（B200）**。在 B200 上，任何无法映射到 Tensor Core 的标量/通用代码最多只能利用芯片 **2%** 的算力。
2. **代际迁移的“性能断崖”**：在 2025 年单季 GPU 营收超 470 亿美元、头部集群动辄部署十万至三十五万颗 H100（Meta 350,000 卡、xAI 100,000 卡）的体量下，内核利用率决定着数十亿美元资本开支的生死。在 A100 上利用率高达 **~70%** 的 **FlashAttention-2**，直接迁至引入全新异步机制的 H100 后利用率腰斩至 **~35%**；整个社区耗费整整 **2 年**，才通过异步 Warpgroup 流水重构的 **FlashAttention-3** 将利用率拉回 **~65%**。

<div class="intuition-box" markdown="1">
<div class="box-label">第一性原理直觉 · 专用 AI 编程的“复杂度守恒定律”</div>

硬件一旦具备异步 DMA、专用片上 SRAM 与巨型矩阵引擎，编排数据搬运与同步的固有复杂度**并不会凭空消失，只会在程序员与编译器之间转移**：

1. **显式控制流派**（NVIDIA H100/B100 + ThunderKittens、AWS Trainium2 + NKI）：把 Tile 尺寸、共享内存流水级数、寄存器配额与显式 DMA/Barrier 清晰地交由内核工程师掌控。前端写起来更底层，但性能边界确定、不依赖黑盒编译器奇迹，最适合将核心算子压榨到物理极限。
2. **数据流编译流派**（SambaNova SN40L RDU + Metapipelining、OpenAI Triton）：前端只声明高层数据并行模式（`METAPIPE`、`Map`、`Reduce` 或块级 `tl.dot`），将分块搜索、双缓冲注入、片上布局布线（Place & Route）与死锁消除全部压给极其庞大的编译器栈。一旦模型落入编译器优势区，端到端跨层融合收益惊人；但一旦越界，手工微调的空间反而变窄。

</div>

### 1.2 硬件彩票与算术强度标度律

![Hardware Lottery（硬件彩票）正反馈循环与 Sara Hooker 的定义：TPU 稠密矩阵乘法（OI ∝ n）推动 Transformer 架构设计并主导生态，反过来促使硬件进一步针对矩阵乘法专用化](/assets/images/proghardware_s25.png)

Slide 25 引用了 Sara Hooker 的经典论断——**硬件彩票**（Hardware Lottery）：*当一项研究想法胜出是因为它契合现有的软件和硬件，而非因为它在普适意义上优于其他替代方向时，便发生了硬件彩票。* 这一算法与硬件相互锁定的正反馈闭环并非偶然，其底层是坚硬的 **算术强度**（Operational Intensity, OI）标度律。考虑两个 $N \times N$ 的 BF16（每元素 $2\text{ B}$）稠密矩阵乘法 $C = A \cdot B$：

- 总浮点运算量（1 次 MAC 计 2 FLOPs）：$\text{FLOPs} = 2 N^3$；
- 最小片外访存字节数（读 $A, B$ 各一次，写 $C$ 一次）：$\text{Bytes} = 3 \times 2 N^2 = 6 N^2\text{ B}$；
- 算术强度随矩阵规模 **线性增长**：
$$
\text{OI}_{\text{GEMM}}(N) = \frac{2 N^3}{6 N^2} = \frac{N}{3} \propto N
$$

这一标度律与硅片物理拓扑天作之合：芯片可在二维平面内以 $O(P^2)$ 面积堆叠 $P \times P$ 个乘累加单元（PE），却只需在阵列边界提供 $O(P)$ 的片上 SRAM 读写带宽！因此，TPU 对稠密矩阵乘法的断层式能效优势催生了以大尺寸 GEMM 为核心的 Transformer 架构，而 Transformer 的生态统治又反过来驱使 NVIDIA、Google、AWS、SambaNova、Cerebras、Groq 等全行业投入千亿美元进一步围绕矩阵乘与片上流式数据通路定制硅片（Slides 6–7、26）。

### 1.3 五大现代 AI 编程抽象横评与全课坐标

为驾驭上述专用硅片，现代 AI 软件栈演化出五种截然不同的编程抽象。下表从五个正交系统维度对它们进行精确对比：

| 对比维度 | **CUDA SIMT**（传统 GPU） | **OpenAI Triton**（Block DSL） | **ThunderKittens**（嵌入式 Tile DSL） | **AWS Trainium2 NKI**（显式 ISA DSL） | **SambaNova RDU**（Metapipelining） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **核心执行粒度** | 单线程 / 32 线程 Warp（标量指令流） | Program Block（2D/ND 张量块） | 128 线程 Warpgroup 上的 $16\times 16$ 基准 Tile | NeuronCore 级 2D Tile（分区维 $P \le 128$） | 空间展开的数据流图（PCU / PMU 阵列） |
| **片上存储模型** | 硬件管理 L1/L2 + 手动 SMEM + 私有 RF | 编译器自动管理 SMEM、RF 分配与 Swizzle | 显式类型化 `st_*`（SMEM）、`rt_*`（RF）、TMEM | 显式软件可控 **SBUF**（24 MiB）+ **PSUM**（2 MiB），无隐式数据缓存 | 分布式 **PMU**（520 MB 片上 SRAM，每单元 0.5 MB） |
| **片外搬运机制** | 线程逐元素 `LDG/STG` 或 Warp 级 `LDGSTS` | 高层 `tl.load`/`tl.store`（编译器降级为向量搬运/TMA） | 单线程发起显式 `tma::load_async`（硬件绕过 L1 与 RF） | 显式 `nisa.dma_copy(src, dst)`（HBM $\leftrightarrow$ SBUF 专用多维 DMA） | 硬件 **AGCU** 自动生成地址并合并访存 + 片上 Mesh Switch 路由 |
| **同步与流水机制** | 阻塞式 `__syncthreads()` / `__syncwarp()` | 块内隐式同步；编译器自动尝试软件流水 | 显式 `mbarrier`（`expect`/`arrive`）+ `mma_async_wait()`，手写 Producer-Consumer | `nl.affine_range` 声明无携带依赖，软硬件借跨引擎信号量自动重叠 DMA/TE/VE | **无锁 Token 数据流控制** + 编译器自动注入级间双缓冲 PMU |
| **程序员 vs 编译器分工** | 程序员全权手写寻址与同步，难以驾驭异步新硬件 | 程序员写块级算子，编译器承担大部分布局与流水优化 | 程序员掌控 Tile 尺寸、寄存器配额与流水级数，DSL 屏蔽 PTX/Swizzle | 程序员规划 SBUF/PSUM 生命周期、分区维对齐与 DMA 块长度 | 程序员声明 `METAPIPE` / `Map` / `Reduce`，编译器包揽布局布线与代码生成 |

在 CS149 全课版图中，本讲上承 [Lecture 10：硬件专用化与 AI 芯片](../lec10-accelerators/) 的硅片微架构物理根源，下启 [Lecture 12：大规模 AI 数据中心映射](../lec12-aidatacenter/) 的跨卡通信重叠与 [Lecture 13：自动化 AI 性能与编译优化](../lec13-aiperfopt/) 的调度空间搜索，并直接作为 [Written Assignment 3（Meta-Pipelining 与 Line Buffer）](../written3/)、[Asst 4（AWS Trainium2 NKI）](../lab-asst4-trainium2/) 以及 [Asst 5（2026 GPU Kernels）](../lab-asst5-kernels/) 的理论引擎。

---

## 二、关键机制、数学推导与代码剖析

### 2.1 Google TPU 与脉动阵列：波前方程、大矩阵分块与十年演进

Google TPU v1（Jouppi et al., ISCA 2017，Slides 8–9）给出了“剥离控制税、极化计算与片上存储”的教科书范本：芯片将 **约 30% 面积** 倾注于算术部件（24% 为 $256\times 256$ INT8 矩阵乘法单元 MXU，单拍 64K MAC；6% 为激活流水线），**35% 面积** 倾注于显式片上存储（29% 为 24 MiB Unified Buffer，6% 为 4 MiB 32-bit 累加器），而全部 **控制逻辑仅占 2%**。整颗芯片无需标量指令流，仅由 5 条粗粒度 CISC 指令驱动：`read host memory`、`write host memory`、`read weights`、`matrix_multiply / convolve`、`activate`。

#### 1. 权重驻留脉动阵列的时空波前与利用率推导（Slides 10–16）

<div class="formula-card" markdown="1">
<div class="box-label">核心推导 · $P \times P$ 权重驻留脉动阵列的错位方程与 PE 利用率</div>

考察 $P \times P$ **权重驻留**（Weight-Stationary, WS）脉动阵列计算 $Y = W X$，其中权重矩阵 $W \in \mathbb{R}^{P \times P}$ 经顶部 Weights FIFO 预先驻留于 $P^2$ 个处理单元 $\text{PE}(r, c)$（第 $c$ 列自上而下存放 $w_{c,0}, \dots, w_{c,P-1}$），输入矩阵 $X \in \mathbb{R}^{P \times L}$（含 $L$ 个输入列向量，例如 Batch Size $\times$ Sequence Length）从左侧水平向右流过，部分和从上向下累加汇入底部 32-bit 累加器：

1. **波前错位注入方程（Skew Equation）**：
   设第 $l$ 列输入的第 0 行元素 $x_{0,l}$ 在周期 $t = l$ 注入 $\text{PE}(0,0)$。它逐拍右移至第 $c$ 列需 $c$ 拍，随后部分和沿第 $c$ 列逐拍下传至第 $r$ 行再需 $r$ 拍，因此第 $l$ 列的乘加波前在 $\text{PE}(r, c)$ 相遇的精确时刻为：
   $$
   t_{\text{meet}}(r, c, l) = r + c + l
   $$
   为保证行激活 $x_{r,l}$ 横跨 $c$ 列后恰好在同一拍抵达 $\text{PE}(r, c)$，第 $r$ 行的左边界注入时刻必须满足 $t_{\text{inject}}(r, l) + c = r + c + l$，即：
   $$
   t_{\text{inject}}(r, l) = r + l
   $$
   这证明了第 $r$ 行输入必须比第 0 行延迟 $r$ 拍形成对角线波前（由 TPU 的 `Systolic Data Setup` 硬件完成）。

2. **总计算周期与物理 PE 利用率**：
   首次有效计算在 $(0,0,0) \Rightarrow t_{\text{start}} = 0$，末次有效计算在 $(P-1, P-1, L-1) \Rightarrow t_{\text{end}} = 2P + L - 3$。因此包含 $P-1$ 拍灌满（Fill）与 $P-1$ 拍排空（Drain）的总计算周期为：
   $$
   T_{\text{total}}(P, L) = (t_{\text{end}} - t_{\text{start}}) + 1 = L + 2P - 2
   $$
   总有效 MAC 数为 $P^2 L$，而 $P^2$ 个 PE 在 $T_{\text{total}}$ 拍的理论上限为 $P^2 (L + 2P - 2)$，故硬件利用率为：
   $$
   U_{\text{WS}}(P, L) = \frac{L}{L + 2P - 2}
   $$
   （若采用 $1$-indexed 计法近似写为 $\frac{L}{L + 2P - 1}$，误差在 $P=128$ 时不足 $0.004$。）

</div>

将标准 $P = 128$（TPU v2–v5 / AWS Trainium2 Tensor Engine）代入上述公式，立刻能看清阵列尺度对批大小的严苛要求：
- **$L = 1$**（无批处理的单请求 GEMV）：$U = \frac{1}{255} \approx \mathbf{0.39\%}$——99.6% 的硅片都在空转气泡中浪费；
- **$L = 128$**：$U = \frac{128}{382} \approx \mathbf{33.5\%}$；
- **$L = 512$**（对应 Trainium2 `gemm_moving_fmax = 512` 单指令上限）：$U = \frac{512}{766} \approx \mathbf{66.8\%}$；
- **$L = 4096$**（对应 Slides 19–22 的 $8 \times 4096$ 长条流式输入）：$U = \frac{4096}{4350} \approx \mathbf{94.2\%}$！

这也直接解释了 Slide 16 与 Slides 19–22 的两条关键微架构设计：
1. **底部必须配备多组 32-bit 累加器**（Slide 16）：连续注入的 $L$ 个输入列会在不同周期依次流出底部，必须有足够深度的累加器 SRAM（如 4096 组）同时承接多个输出列。
2. **大矩阵分块必须“优先沿归约维 $K$ 原地累加”**（Slides 19–22）：用 $4\times 4$ 阵列计算 $C_{8\times 4096} = A_{8\times 8} \cdot B_{8\times 4096}$ 时，将 $A$ 切为 $2\times 2$ 块（$A_{00}, A_{01}, A_{10}, A_{11}$），先用 $A_{00}$ 流过 $B_0$ 写入 4096 组累加器，紧接着换入 $A_{01}$ 流过 $B_1$ **原地累加**得到完整的 $C_0 = A_{00}B_0 + A_{01}B_1$ 后再一次性写回；随后清空累加器以同样方式算 $C_1 = A_{10}B_0 + A_{11}B_1$。若颠倒循环序先算完 $A_{00}B_0$ 和 $A_{10}B_0$，则被迫把 4096 列 32-bit 中间部分和刷回片上缓冲再重读，徒增双倍高位宽流量。

#### 2. 三类脉动数据流、SIMD 对比与 TPU 十年演进（Slides 17–18、23–24）

| 对比维度 | **传统 SIMD 向量单元** | **权重驻留 WS**（TPU / Trainium） | **输出驻留 OS** | **输入驻留 IS** |
| :--- | :--- | :--- | :--- | :--- |
| **执行驱动与控制** | 控制驱动（集中式指令流） | **数据驱动**（分布式波前） | 数据驱动（分布式波前） | 数据驱动（分布式波前） |
| **PE 内驻留张量** | 无固定驻留 | 权重 $W$ | 部分和 / 输出 $Y$ | 输入激活 $X$ |
| **流经阵列张量** | 往返全局寄存器 / 内存 | 激活 $X$ 与部分和 | 输入 $X$ 与权重 $W$ | 权重 $W$ 与部分和 |
| **通信与局部性** | 全局通信，局部性有限 | **邻近 PE 局部直连**，兼具时空复用 | 邻近 PE 局部直连 | 邻近 PE 局部直连 |
| **核心优化目标** | 通用规则向量并行 | 最小化权重重复加载 | 最小化高精度累加结果搬运 | 最小化输入激活重复加载 |

正是这种分布式局部通信带来的极高 $\text{Perf/mm}^2$ 与 $\text{Perf/Watt}$，令 TPU v1 在生产负载上取得了相对同期 CPU **$83\times$**、相对 K80 GPU **$29\times$** 的加权平均增量能效比（Slide 23；假设换装高带宽显存的 TPU' 更飙升至 **$196\times$ / $68\times$**）。纵观 Google TPU 十年演进（Slide 24）：从 2015 年 v1（28nm、3B 晶体管、92 INT8 TOPS、DDR3）到 2025 年 Q4 **TPU v7p "Ironwood"**（3nm、274.4B 晶体管、原生 FP8 达 4,614 TFLOPS、192 GB HBM / 7,372 GB/s、4 组 $256\times 256$ MXU + 8 组面向稀疏 Embedding 的 **Dataflow SparseCores**、9,216 颗芯片 3D Torus 互联构成 42.5 ExaFLOPS 超级 Pod），演进轨迹清晰无比——**算力密度与精度下探双双拉满，同时靠专用数据流核补齐脉动阵列在稀疏访存上的软肋**。

---

### 2.2 NVIDIA H100 / B100 异步微架构与 ThunderKittens 代码深剖

面对 TPU 的专用化冲击，NVIDIA 将 GPU 一步步改造成了“披着 SIMT 外壳的异步张量巨兽”。Slide 29 展示了从 Volta 到 Blackwell 单条 PTX 矩阵指令吞吐的惊人跃迁——每 SM 每周期算力翻升 $32\times$，而单条 PTX 指令驱动的 FLOPs 更是暴涨 **$24{,}576\times$**：

| GPU 架构代际 | 每 SM 每周期 Tensor Core FLOPs | 最大 MMA 形状 | 单条 PTX 指令最大 FLOPs（$2mnk$） |
| :--- | :--- | :--- | :--- |
| **Volta**（V100） | F16：`1,024` | `m8n8k4` | `512` |
| **Ampere**（A100） | F16：`2,048` | `m16n8k16` | `4,096` |
| **Hopper**（H100，Warpgroup 级） | F16：`4,096`，F8：`8,192` | F16：`m64n256k16`，F8：`m64n256k64` | F16：`524,288`，F8：`2,097,152` |
| **Blackwell**（B100，2-SM 级） | F16：`8,192`，F8：`16,384`，F4：`32,768` | F16：`m256n256k16`，F8：`m256n256k32`，F4：`m256n256k96` | F16：`2,097,152`，F8：`4,194,304`，F4：**`12,582,912`** |

为了喂饱这头巨兽，Hopper 与 Blackwell 连续引入了两项颠覆传统 CUDA 心智模型的硬件机制：

1. **TMA（Tensor Memory Accelerator，Hopper H100，Slides 28–29）**：
   - 在 A100 上，即便使用 `LDGSTS` 异步拷贝，仍需全体线程计算多维内存地址（消耗数千条整数指令），且数据须穿越 `DRAM → L2 → L1 → RF → SMEM`；
   - H100 引入独立硬件引擎 TMA：仅需 **单个线程** 传入包含张量基址、全局宽高与子块尺寸的 **Copy Descriptor**（如 `cuda::memcpy_async` / `cp.async.bulk.tensor`），TMA 硬件即自主完成多维寻址、越界补零与异步搬运，数据沿 `DRAM → L2 → SMEM` **彻底绕过 L1 与寄存器堆**，并在全部字节落盘后自动更新 `mbarrier` 事务计数器。
2. **TMEM 与“单线程发射 MMA”（Blackwell B100，Slide 27）**：
   - 当 Blackwell Tensor Core 吞吐再次倍增，多端口通用寄存器堆（RF）的读写带宽彻底成为瓶颈；
   - B100 新增专用片上 **TMEM**（Tensor Memory），让 Tensor Core 直接从 TMEM 读写 `A` 与累加器 `D`、从 SMEM 读 `B`，完全绕开通用 RF；
   - 执行模型发生根本断裂：**发射异步 MMA 不再需要 32 线程 Warp 或 128 线程 Warpgroup 锁步拼凑操作数，单线程即可发射！**（Slide 27 戏称为 *"Not your father's CUDA"*），底层 PTX 收缩为严格的四步异步状态机：`tcgen05.alloc`（分配 TMEM 与描述符）$\to$ TMA `cp.async.bulk.tensor` + `mbarrier`（异步预取）$\to$ `tcgen05.mma` + `tcgen05.commit`（批量提交异步矩阵乘）$\to$ `tcgen05.fence`（定序退役）。

面对如此陡峭的底层复杂度，Slide 34 展示了新一代 GPU AI Kernel DSL 生态：**ThunderKittens**（Stanford 嵌入式 CUDA Tile 模板库）、**CuTe-DSL**（Python 版 CUTLASS）、**Mojo**（编译期元编程跨厂商 GPU 语言）与 **Mosaic GPU**（JAX 显式 Hopper 异步接口）。其中，**ThunderKittens**（Ben Spector et al., Slides 35–41）确立了榨取 H100 >90% 峰值算力的三条设计铁律：
- **原则 #1**：以 **$16\times 16$ Tile** 作为一等基础数据类型（`rt_*` 寄存器块、`rv_*` 寄存器向量、`st_*` 共享内存块、`sv_*` 共享内存向量），由库自动封装 Swizzle 布局与基础张量原语（`exp`、`mul`、`row_sum` 等）；
- **原则 #2**：**无处不在的异步性**，在冲击极限性能时将 `tma` 与 `mbarrier` 清晰暴露给开发者；
- **原则 #3**：内建 **Producer–Consumer–Finish** 高层 GPU 协同模板（`kittens::prototype::lcf`）。

![ThunderKittens 的三阶段 Tile 处理流水线：Producer 负责通过 TMA 从 Global Memory (HBM/L2) 异步加载 Tile 至 Shared Memory，Consumer 负责在 Shared Memory、寄存器与 Tensor Cores 间执行 Tile 级矩阵计算，Finish 阶段负责将计算结果从寄存器经 Shared Memory 重排后合并写回 HBM/L2](/assets/images/proghardware_s37.png)

#### 深度逐行剖析：ThunderKittens H100 BF16 Matmul 完整源码（Slides 38–40）

```cpp
#include "kittens.cuh"
#include "prototype.cuh"
using namespace kittens;
using namespace kittens::prototype;
using namespace kittens::prototype::lcf;

// Step 1: 声明 TMA 全局描述符、SMEM 流水块与 Consumer 寄存器累加器
struct matmul_layout {
  using a_global_layout = gl<bf16, 1, 1, -1, -1, st_bf<64, 64>>;  // 64x64 TMA 描述符
  using b_global_layout = gl<bf16, 1, 1, -1, -1, st_bf<64, 256>>; // 64x256 TMA 描述符
  using c_global_layout = gl<bf16, 1, 1, -1, -1>;                 // 输出直接合并写回，无需 TMA
  struct globals        { a_global_layout A; b_global_layout B; c_global_layout C; };
  struct input_block    { st_bf<64, 64> a[2]; st_bf<64, 256> b; }; // 单级 SMEM 输入 = 48 KiB
  struct finish_block   { st_bf<64, 256> c[2]; };                  // 输出重排中转区 = 64 KiB
  struct consumer_state { rt_fl<16, 256> accum; };                 // 每 Warp 16x256 FP32 累加器
};

// Step 2 & 3: 定义 4 级流水线、Producer (TMA 异步预取) 与 Consumer (WGMMA 计算 + 重排写回)
struct matmul_template {
  using layout = matmul_layout;
  static constexpr int NUM_CONSUMER_WARPS = 8, INPUT_PIPE_STAGES = 4; // 2 个 Consumer WG + 1 个 Producer WG
  static constexpr int PRODUCER_BARRIER_ARRIVALS = 1, CONSUMER_BARRIER_ARRIVALS = 2;

  __device__ static inline void common_setup(common_setup_args<layout> args) {
    args.num_iters = args.task_iter == 0 ? args.globals.A.cols / 64 : -1;
  }

  struct producer {
    __device__ static void setup(producer_setup_args<layout> args) {
      warpgroup::decrease_registers<40>(); // 压低 Producer 寄存器配额，让渡给 Consumer
    }
    __device__ static void load(producer_load_args<layout> args) {
      if (warpgroup::warpid() == 0) { // 单线程/单 Warp 发射全部 TMA 描述符
        tma::expect(args.inputs_arrived, args.input); // 按结构体字节数配置 mbarrier 期望值
        for (int i = 0; i < 2; i++) {
          tma::load_async(args.input.a[i], args.globals.A, {blockIdx.x * 2 + i, args.iter}, args.inputs_arrived);
        }
        tma::load_async(args.input.b, args.globals.B, {args.iter, blockIdx.y}, args.inputs_arrived);
      }
    }
  };

  struct consumer {
    __device__ static void setup(consumer_setup_args<layout> args) {
      warpgroup::increase_registers<232>(); // Consumer 扩容至 232 寄存器/线程，彻底杜绝 Spill
      zero(args.state.accum);
    }
    __device__ static void compute(consumer_compute_args<layout> args) {
      warpgroup::mma_AB(args.state.accum, args.input.a[warpgroup::groupid()], args.input.b);
      warpgroup::mma_async_wait();
      if (warpgroup::laneid() == 0) arrive(args.inputs_finished); // 每 WG 仅 0 号线程释放 SMEM 槽位
    }
    __device__ static void finish(consumer_finish_args<layout> args) {
      int wg = warpgroup::groupid();
      warpgroup::store(args.finish.c[wg], args.state.accum); // 先落 SMEM 重排 Tensor Core 寄存器碎片
      warpgroup::sync();
      warpgroup::store(args.globals.C, args.finish.c[wg], args.state.accum, {blockIdx.x * 2 + wg, blockIdx.y});
    }
  };
};
```

这段不到 60 行的代码藏着 **四处刀尖起舞的 H100 微架构精确卡位**：

1. **Warp Specialization 动态寄存器配额（压榨 SM 寄存器文件至 98.4%）**：
   - H100 每 SM 共 $65{,}536$ 个 32-bit 寄存器。本 Kernel 每个 Block 启动 1 个 Producer Warpgroup（128 线程）+ 2 个 Consumer Warpgroup（`NUM_CONSUMER_WARPS=8`，共 256 线程）；
   - Producer 只需单线程向 TMA 提交地址，调用 `decrease_registers<40>()` 仅耗 $128 \times 40 = 5{,}120$ 寄存器；
   - Consumer 需持有庞大的 FP32 累加器（每 Warpgroup 负责 $64\times 256$ 输出，分摊到 128 线程光累加器就独占 $128$ 个 32-bit 寄存器/线程），调用 `increase_registers<232>()` 共耗 $256 \times 232 = 59{,}392$ 寄存器；
   - 总计 $5{,}120 + 59{,}392 = \mathbf{64{,}512 \le 65{,}536}$——精准吃满硬件上限且零寄存器溢出！
2. **4 级环形缓冲卡位 H100 228 KiB SMEM 红线**：
   - 单级 `input_block` 包含 `a[2]`（$2 \times 64 \times 64 \times 2\text{ B} = 16\text{ KiB}$）与两个 WG 共享的 `b`（$64 \times 256 \times 2\text{ B} = 32\text{ KiB}$），合计 **$48\text{ KiB}/\text{stage}$**；
   - 取 `INPUT_PIPE_STAGES = 4` 时输入队列占 $4 \times 48 = \mathbf{192\text{ KiB} < 228\text{ KiB}}$（`finish_block` 的 $64\text{ KiB}$ 在归约结束后分时复用 SMEM）。若盲目增至 5 级（$240\text{ KiB}$）将直接触发启动失败！
3. **两 Consumer 共享 `b` 提升片上数据复用**：两个 Consumer Warpgroup 分别消费 `a[0]` 与 `a[1]`，但共同复用同一块 `64×256` 的 `b`，将单轮输出规模拉大至 $128 \times 256$，算术强度直接提升 $33\%$。
4. **`finish` 阶段 SMEM 零成本重排**：WGMMA 累加结果按硬件内部映射碎片化散落在 128 个线程的寄存器中，直接写 HBM 会导致灾难性的非合并访存（Uncoalesced Stores）；先经 `args.finish.c[wg]` 写入 SMEM 并 `sync()` 完成布局重排，再以 128B 连续突发合并写回 HBM。

实测性能极具震撼力（Slide 41，H100 方阵 BF16 Matmul 对比高度手工汇编调优的 cuBLAS）：
- $M=N=K=1024$：TK **`247`** vs cuBLAS `176` TFLOPs/s（**领先 +40%**）；
- $2048$：TK **`658`** vs cuBLAS `562` TFLOPs/s（**领先 +17%**）；
- $4096$：TK **`771`** vs cuBLAS `757` TFLOPs/s；
- $8192$ / $16384$：TK `810` / `793` vs cuBLAS `855` / `804` TFLOPs/s（逼近 cuBLAS **95%–99%** 峰值）。

---

### 2.3 显式 DMA 双缓冲数学推导与 AWS Trainium2 NKI 分块约束

无论是 H100 的 TMA 还是 **CS149 Assignment 4** 中 **AWS Trainium2（NeuronCore-v3）** 的 `nisa.dma_copy`，显式片上存储编程都服从同一套铁律。下面给出双缓冲完全重叠、流水线深度与 DMA 启动摊销的严格数学推导。

<div class="formula-card" markdown="1">
<div class="box-label">核心推导 · DMA–Compute 完全重叠条件、Little's Law 与 DMA 摊销下界</div>

1. **双缓冲完全隐藏片外访存的充要条件**：
   沿归约维 $K$ 迭代 $N_K = K / T_K$ 个分块。同步阻塞下每轮耗时 $T_{\text{sync}} = T_{\text{DMA}} + T_{\text{compute}}$；双缓冲异步流水（DMA 向 `Buf B` 预取第 $k+1$ 块的同时 Tensor 引擎消费 `Buf A` 中的第 $k$ 块）稳态每轮耗时收敛为 $T_{\text{async}} = \max(T_{\text{DMA}}, T_{\text{compute}})$。实现 **零计算气泡** 的充要条件为：
   $$
   T_{\text{DMA}} \le T_{\text{compute}}
   $$
   代入单轮输入字节精度 $b_{\text{in}}$（BF16 取 $2\text{ B}$）的分块搬运与计算时间（忽略已被大块摊薄的启动开销）：
   $$
   \frac{b_{\text{in}} \cdot T_K (T_M + T_N)}{\text{BW}_{\text{HBM}}} \le \frac{2 T_M T_N T_K}{\text{Peak}_{\text{Tensor}}} \iff \frac{T_M \cdot T_N}{T_M + T_N} \ge \frac{b_{\text{in}}}{2} \cdot \frac{\text{Peak}_{\text{Tensor}}}{\text{BW}_{\text{HBM}}}
   $$
   对 BF16/FP16（$b_{\text{in}} = 2\text{ B}$），系数 $\frac{b_{\text{in}}}{2} = 1$ 恰好消去，得到极简的 **Tile Roofline 充要不等式**：
   $$
   \frac{T_M \cdot T_N}{T_M + T_N} \ge \frac{\text{Peak}_{\text{Tensor}}}{\text{BW}_{\text{HBM}}} = \text{AI}_{\text{ridge}}
   $$
   *三条硬件调优推论*：
   - **正方形输出块最优**：由均值不等式 $T_M + T_N \ge 2\sqrt{T_M T_N}$，在固定输出块面积 $T_M T_N$（即固定寄存器或 PSUM 容量）下，越接近 $T_M = T_N$，算术强度 $\frac{T_M T_N}{T_M + T_N}$ 越大，越容易隐藏 DMA；
   - **$T_K$ 虽在稳态比中消去，仍须尽量取满**：$T_K$ 决定单次 DMA 事务长度与同步屏障频率；在 Trainium2 上应尽可能取满 $T_K = 128$ 以填满 128 个物理分区。

2. **Little's Law 决定多级缓冲深度 $S$**：
   上述不等式仅校验带宽吞吐；若片外 HBM 端到端往返延迟 $L_{\text{HBM}}$ 大于单轮计算耗时 $T_{\text{compute}}$，仅靠双缓冲（$S=2$）仍会遭遇延迟停顿。由 **Little's Law**（在途请求数 $=$ 到达率 $\times$ 延迟），彻底吸收延迟波动所需的最少流水级数为：
   $$
   S \ge \left\lceil \frac{L_{\text{HBM}}}{T_{\text{compute}}} \right\rceil + 1
   $$
   这正是 ThunderKittens 在 H100 上取 `INPUT_PIPE_STAGES = 4` 的队列论依据。

3. **DMA 固定启动开销摊销约束（直通 Asst 4 Part 1 `vector_add_stream`）**：
   单次 `nisa.dma_copy` 搬运 $(P, F)$ 块（每元素 $b$ 字节）耗时为 $T_{\text{DMA}}(P, F) = t_{\text{setup}} + \frac{P F b}{\text{BW}_{\text{HBM}}}$，其有效带宽为：
   $$
   \text{BW}_{\text{eff}}(P, F) = \frac{\text{BW}_{\text{HBM}}}{1 + \frac{t_{\text{setup}} \cdot \text{BW}_{\text{HBM}}}{P \cdot F \cdot b}}
   $$
   欲使有效带宽达到物理峰值的 $\eta$（如 $\eta = 90\%$），自由维长度 $F$ 必须满足下界：
   $$
   F \ge \frac{\eta}{1 - \eta} \cdot \frac{t_{\text{setup}} \cdot \text{BW}_{\text{HBM}}}{P \cdot b}
   $$

</div>

#### 硬件流水线时序图：同步阻塞 vs 显式 DMA 双缓冲

```text
====================================================================================
[模式 A] 同步阻塞执行 (Synchronous Blocking) —— 引擎交替空等，算力利用率 < 50%
====================================================================================
Time ──►  t0        t1        t2        t3        t4        t5        t6
DMA-LD  : [ LD k=0 ]..........[ LD k=1 ]..........[ LD k=2 ]..........
Tensor  : ..........[ MMA k=0 ].........[ MMA k=1 ].........[ MMA k=2 ]
DMA-ST  : ............................................................[ ST C ]
          |<── 串行气泡 ──>|  |<── 串行气泡 ──>|


====================================================================================
[模式 B] 显式 DMA 双缓冲异步流水 (Ping-Pong Double Buffering, T_DMA <= T_compute)
         Buf A / Buf B 交替充当加载槽与计算槽，经由 mbarrier / Engine Semaphore 交接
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
```

#### 直通 CS149 Asst 4：AWS Trainium2（NeuronCore-v3）NKI 四组硬性分块约束

AWS Trainium2 彻底移除隐式 L1/L2 数据缓存，向 NKI 程序员直接暴露独立并发的多类引擎（DMA、$128\times 128$ Tensor Engine、Vector Engine、Scalar Engine）与两级软件可控 SRAM——**SBUF**（State Buffer，$24\text{ MiB}$）与 **PSUM**（Partial Sum Buffer，$2\text{ MiB}$）。编写合法且高性能的 NKI Kernel 必须同时满足四条硬约束：

1. **物理分区维硬连线约束**：SBUF 与 PSUM 在硅片上硬切为 $P_{\max} = 128$ 个并行存储分区（直连 128 行矩阵与向量引擎），任意片上张量逻辑视图 `(P, F)` 必须满足：
   $$
   1 \le P \le P_{\max} = 128 \quad (\texttt{nl.tile\_size.pmax = 128})
   $$
   超过 128 直接编译报错；低于 128 则硬件并行度按 $P / 128$ 线性折损。
2. **Tensor Engine（`nisa.nc_matmul`）与 PSUM 8-Bank 约束**：`nc_matmul(stationary, moving)` 要求收缩维 $T_K$ 对齐在分区维（`stationary` 布局为 $A^T$ 形状 $(T_K, T_M)$，`moving` 为 $B$ 形状 $(T_K, T_N)$），单指令维度上限为 $T_K \le 128$、`gemm_stationary_fmax` $= 128$、`gemm_moving_fmax` $= 512$。单块结果写入 1 个 FP32 PSUM Bank（$128 \times 512 \times 4\text{ B} = 256\text{ KiB}$），整颗核心共 **8 个 Bank**（$2\text{ MiB}$），因此跨 $K$ 维原地累加的输出 Tile $(T_M, T_N)$ 必须满足：
   $$
   \left\lceil \frac{T_M}{128} \right\rceil \cdot \left\lceil \frac{T_N}{512} \right\rceil \le N_{\text{PSUM\_banks}} = 8
   $$
3. **SBUF $S$ 级缓冲总容量与单分区字节约束**：同时容纳 $S$ 级预取输入与输出写回暂存时，须满足总容量 $\le 24\text{ MiB}$ 且单个物理分区自由维驻留字节之和满足：
   $$
   S \cdot \big(T_K T_M b_{\text{in}} + T_K T_N b_{\text{in}}\big) + T_M T_N b_{\text{out}} \le 24\text{ MiB}, \qquad \sum_{i \in \text{live}} F_i \cdot b_i \le \frac{24\text{ MiB}}{128} = 192\text{ KiB/partition}
   $$
4. **跨引擎异步重叠语义**：在 NKI 中使用 `nl.affine_range(...)` 向编译器承诺循环迭代间无携带依赖，编译器与硬件即可借跨引擎信号量将 `nisa.dma_copy` 与 `nisa.nc_matmul` 自动展开为上述模式 B 双缓冲流水；一旦误用 `nl.sequential_range(...)` 或引入循环间标量依赖，重叠立刻退化为模式 A！

---

### 2.4 可重构数据流架构（RDU）、Metapipelining 与 Llama 3.1 8B 端到端融合

在领教了 ThunderKittens 与 NKI 仍需手动权衡寄存器、SMEM 级数与 Barrier 的高门槛之后，Slide 42 抛出全讲最具启发性的转折问题：**能否在获得极致异步性的同时，拥有一个更简单的编程模型？答案是转向“以数据为中心”（Data-Centric View）的空间数据流架构。**

#### 1. 从 Plasticine 到 SambaNova SN40L RDU（Slides 43–47）

![AI 模型到 Plasticine 可重构数据流架构的映射：PyTorch 计算图先表达为 GEMM 与 map/filter/reduce 等并行模式数据流图，再空间映射至由 PCU、PMU 与片上网格 Switch 组成的二维阵列](/assets/images/proghardware_s44.png)

现代 AI 模型在数学上天然是一张由 `GEMM`、`Map`、`Filter`、`Zip`、`Reduce`、`Gather`、`Scatter` 构成的 **数据流图**（Slides 43、48）。源自 Stanford 的 **Plasticine 可重构数据流架构**（Prabhakar, Zhang et al., ISCA 2017）及其商业旗舰 **SambaNova SN40L RDU**（Slide 47）放弃了 GPU “时间复用（Temporal Execution）——一个 Kernel 独占全芯、算完落盘 HBM、全局同步再启下一个 Kernel”的旧哲学，转向 **空间流水展开**（Spatial Execution）：

- **SN40L 硬件规格**：集成 **1,040 个 PCU 与 PMU**、**638 TFLOPS（BF16）**、**520 MB 分布式片上 SRAM**、64 GB HBM 与 1.5 TB DDR；
- **四大物理积木**：
  - **PCU**（Pattern Compute Unit）：兼具脉动阵列与 $16\times 8$ BF16 SIMD 算力；
  - **PMU**（Pattern Memory Unit）：每个单元 **0.5 MB** 高灵活度片上 SRAM，充当算子间本地高速缓冲区；
  - **S**（Mesh Switches）：高带宽可配置片上网格开关，实现计算单元到计算单元（CU-to-CU）直连；
  - **AGCU**（Address Generator and Coalescing Unit）：位于阵列两侧的片外 HBM/DDR/IO 地址生成与合并访存门户。

对照“理想 AI 加速器五大准则”（Slides 30 & 46）：GPU 虽然补齐了分块张量、异步计算与异步访存，但仍受困于顺序指令流与受限的 CU-to-CU 通信；而 RDU **彻底取消了逐条指令流（零取指与译码能耗）**，依靠硬件配置通路与 **无锁 Token 数据流控制**，原生实现了计算、片上访存与片间通信的全线极致异步！

#### 2. Metapipelining 核心原理与代码映射（Slides 48–54）

![高斯判别分析（GDA）的四级 Metapipelining 直觉示意：左侧给出外层 map(N) 代码，中间为单缓冲串行执行，右侧将级间 row、diff、vprod 缓冲区扩展为双缓冲 PMU，实现跨迭代 r 的流式并行重叠](/assets/images/proghardware_s50.png)

**元流水线**（Metapipelining，Slide 49）是将嵌套循环并行模式映射到空间硬件网格的核心编译抽象，被称为 **“流水线的流水线”**（Pipeline of Pipelines）。为什么说 **“在传统算子融合失效的场景下，Metapipelining 依然有效”**（*Metapipelining can work when fusion does not*）？

传统逐元素算子融合（如 `ReLU(x + bias)`）要求元素 $i$ 只依赖自身，一旦遇到两类高频结构即立刻失效：
1. **归约屏障**（Reduction Barrier）：如 Softmax（Slide 48）必须先对整行完成 `Map(exp) → Reduce(+)` 得到分母标量 $r$，下游 `Zip(/)` 才能开始归一化；
2. **访存模式突变**（Access Pattern Change / Transpose）：如高斯判别分析 GDA（Slide 50）中，`Pipe2` 逐元素生成 1D 向量 `diff(i)`，而 `Pipe3` 的二维外积 `vprod(i, j) = diff(i) * diff(j)` 需反复跨维读取整条 `diff` 向量（矩阵转置同理）。

**Metapipelining 的破局之道极其优雅**：在相邻两个流水级之间插入 **双缓冲 PMU**（如图 50 最右列的 `row`、`diff`、`vprod` 双槽块）。同一时间窗口内，上游 PCU 按写入顺序向 Slot 0 完整写完第 $r$ 轮的整行/归约结果，而下游 PCU 同时从 Slot 1 按任意新访存模式（外积广播、转置、二次扫描）读取第 $r-1$ 轮的数据！借由硬件 Token 握手在迭代边界翻转双缓冲指针，四级流水（`Pipe1 AGCU 读 → Pipe2 PCU 减法 → Pipe3 PCU 外积 → Pipe4 AGCU 写`）可让 $r = 1, 2, 3, 4$ 四轮迭代全速并发，并平滑吸收不均衡流水级的时延抖动。

再看 SambaNova 上仅需十余行的 **嵌套 `METAPIPE` 矩阵乘法**（Slides 51–53），对比前文近 60 行手动调寄存器与 Barrier 的 ThunderKittens 代码，编程简洁度的反差一目了然：

```cpp
// Slide 51: SambaNova RDU 嵌套 METAPIPE 矩阵乘法（开发者零手动同步、零手写双缓冲）
auto MM = 256, NN = 64;
METAPIPE(M / MM, [&]() {
  auto a_tile = LOAD_TILE(A, {MM, K});                  // 映射至 AGCU_A -> 双缓冲 PMU(a_tile)
  METAPIPE(N / NN, [&]() {
    auto b_tile = LOAD_TILE(B, {K, NN}, row_par = 4);   // 映射至 AGCU_B -> 双缓冲 PMU(b_tile)
    auto c = MAT_MUL(a_tile, b_tile);                   // 沿行并行展开为 4 个并联 PCU
    auto c_tile = BUFFER(c);                            // 映射至双缓冲 PMU(c_tile)
    STORE_TILE(C, c_tile);                              // 映射至 AGCU_C 异步写回片外
  });
});
```

编译器自动完成 **Tiling → Parallelization → Metapipelining → Place & Route → Codegen**，将外层 `a_tile` 加载与内层所有 `N/NN` 轮计算重叠加速，并将 `MAT_MUL` 展开为 4 个并行 PCU。在更复杂的 **FlashAttention**（Slide 54）中，芯片空间划分出 `QK^T → Mask → Softmax → Dropout → ×V` 五大 PCU/PMU 功能区，同一时钟拍内 `Tile 4` 到 `Tile 0` 五个分块沿网格直连并进，全程无软件锁、零 $O(N^2)$ 中间注意力矩阵落盘 HBM！

#### 3. 端到端实证：Llama 3.1 8B 整层融合与三重重叠（Slides 55–59）

讲义末尾用生产级 **Llama 3.1 8B**（32 层 Decoder，单层含 Attention 子层 + SwiGLU MLP 子层 + 两次 AllReduce）给出了 GPU 与 RDU 的震撼实测对比：

| 端到端系统指标（Slides 56–59） | **GPU（NVIDIA H100 + TensorRT-LLM）** | **RDU（SambaNova SN40L）** | 架构根因解析 |
| :--- | :--- | :--- | :--- |
| **片上可用 SRAM 容量** | ~100 MB（L2 + SMEM 合计） | **520 MB**（$5\times$ 容量优势） | SN40L 足以片上驻留整层 Decoder 流式中间态 |
| **单层 Decoder Kernel 切分** | **`K1`–`K10` 共 10 个独立 Kernel**（即便已用 FlashAttention） | **单个融合 Kernel `K0`**（含两次 AllReduce） | 消除 GB 级片外 HBM 中间激活往返流量 |
| **每生成 1 Token 的 Kernel 启动数** | **~800 次调用 / Token** | **3 次调用 / Token**（**削减 $>100\times$**） | RDU 靠跨多层 **Kernel Loop** 实现单次启动贯穿全部 Decoder |
| **Llama 3.1 8B (4K) HBM 带宽利用率** | BS1：`20%` / BS8：`19%`（8xH100） | **BS1：`72%` / BS8：`63%`**（SN40L-16） | 异步权重预取与当前层计算紧耦合重叠，时刻喂饱 HBM |
| **Llama 3.1 70B (4K) HBM 带宽利用率** | BS1：`48%` / BS8：`44%`（8xH100） | **BS1：`88%` / BS8：`82%`**（SN40L-16） | 超大模型访存墙下重叠与零启动开销优势持续放大 |
| **生成吞吐（Tokens/s）** | 2xH100: `205` / 4xH100: `265` / 8xH100: `293` | SN40L-8: **`584`** / SN40L-16: **`1,140`** | 8xH100 受限于 AllReduce 与非 Decoder 算子同步开销 |
| **单 Token 延迟分解（$\mu\text{s}$）** | 2xH100: `4462.4` / 8xH100: `2863.5` | SN40L-8: **`1666.7`** | RDU 将片间 AllReduce 直接接入片上数据流网络，**零消耗 HBM 容量与带宽** |

---

### 2.5 专用硬件编程高频工程误区（Pitfalls）

1. **误区 1：在异步新硬件上照搬同步 SIMT 内核逻辑**。FlashAttention-2 从 A100 到 H100 利用率从 70% 腰斩至 35% 证明：如果不拆分为异步 Producer-Consumer（TMA + WGMMA）并重叠访存与计算，新一代 Tensor Core 越快，同步气泡占比就越大。
2. **误区 2：忽视寄存器重分配与 SMEM 容量红线的相互掣肘**。在 Hopper 上不调低 Producer 寄存器配额（`decrease_registers`），Consumer 线程的巨型 FP32 累加器就会触发 Register Spill；而为了藏延迟盲目拉高 `INPUT_PIPE_STAGES` 又会瞬间撞穿 228 KiB SMEM 上限导致内核无法启动。
3. **误区 3：把“双缓冲（$S=2$）”当成万能延迟隐藏方案**。带宽满足 $T_{\text{DMA}} \le T_{\text{compute}}$ 只是必要条件；当单轮计算时间短于 HBM 端到端往返延迟 $L_{\text{HBM}}$ 时，必须按 Little's Law 配置 $S \ge \lceil L_{\text{HBM}} / T_{\text{compute}} \rceil + 1$ 级环形队列。
4. **误区 4：在 Trainium2 NKI 中误设维度或破坏异步循环语义**。将 1D 向量按 `(128, 1)` 发起 DMA 会让 99% 以上的时间耗在固定启动开销 $t_{\text{setup}}$ 上；把任意片上张量第 0 维设超 128 会直接编译失败；误用 `nl.sequential_range` 则会彻底扼杀硬件跨引擎重叠。
5. **误区 5：混淆 Elementwise Fusion 与 Metapipelining 的能力边界**。凡是包含行归约屏障（Softmax、LayerNorm）或访存模式变换（转置、外积）的算子链，传统寄存器级逐元素融合均会失效，必须借助片上双缓冲 SRAM/PMU 跨迭代解耦读写。
6. **误区 6：低估数据流架构的编译与片上容量边界**。RDU 前端代码虽然极其简洁，但高绩效高度依赖编译器的自动 Place & Route 与静态图可预测性；一旦动态控制流过重或单层状态超过 520 MB 片上 SRAM，仍需退化为分块回写并重新遭遇编排挑战。

---

## 三、互动推演实验与深度自测思考题

### 3.1 纸笔互动推演工作台

在展开下方 4 道深度工程自测题之前，强烈建议用 3 分钟完成这两组微推演，将最核心的微架构约束转化为条件反射：

1. **H100 资源三角敏感度实验**：回到 2.2 节 ThunderKittens `matmul_layout`，若你试图把 `b` 的 Tile 宽度从 `64×256` 缩半为 `64×128`：
   - 核算单级 `input_block` 从 48 KiB 降为多少 KiB？H100 的 228 KiB SMEM 此时最多能塞进几级 `INPUT_PIPE_STAGES`？
   - 但与此同时，输出块宽度减半会使单轮计算时间 $T_{\text{compute}}$ 减半、Tile 算术强度 $\frac{T_M T_N}{T_M + T_N}$ 如何变化？这说明为什么不是流水级数越多越好！
2. **GDA 四级双缓冲 PMU 时空追踪表**：对照图 50 的 `Pipe1–Pipe4`，手画周期 $t=1, 2, 3, 4, 5$ 的表格，标明每个周期 `row`、`diff`、`vprod` 三个双缓冲 PMU 中 **Slot 0 与 Slot 1 各自处于“被上游写”还是“被下游读”**，亲眼验证为何双缓冲能彻底消除 WAR/RAW 数据冒险。

### 3.2 高质量工程自测题（含完整定量推导）

<details class="problem-details">
<summary>自测题 1（直通 Asst 4 Trainium2 NKI）：为 2048×4096×2048 BF16 GEMM 设计合法且计算受限的 SBUF/PSUM 分块方案</summary>
<div class="details-body" markdown="1">

**题目**：假设单个 AWS Trainium2 NeuronCore-v3 具有如下硬件参数：
- Tensor Engine 脉动阵列：$128 \times 128$，BF16 稠密峰值算力 $\text{Peak}_{\text{Tensor}} = 81.25\text{ TFLOPS}$；
- 单核有效 HBM 带宽：$\text{BW}_{\text{HBM}} = 362.5\text{ GB/s}$；
- 片上 SBUF 容量：$24\text{ MiB}$（$P_{\max} = 128$ 分区，每分区 $192\text{ KiB}$）；
- 片上 PSUM 容量：$2\text{ MiB}$（$8$ 个 Bank，每 Bank 为 $128 \times 512$ FP32 累加器，即 $256\text{ KiB}$）；
- 单条 `nisa.nc_matmul` 限制：$T_K \le 128$、`gemm_stationary_fmax` $= 128$、`gemm_moving_fmax` $= 512$。

现计算 BF16 矩阵乘法 $C_{2048 \times 2048} = A_{2048 \times 4096} \cdot B_{4096 \times 2048}$（输入输出均为 BF16，$b_{\text{in}} = b_{\text{out}} = 2\text{ B}$）：
1. 求该核心的 Roofline 拐点算术强度 $\text{AI}_{\text{ridge}}$；
2. 检验方案一 $(T_M, T_N, T_K) = (128, 512, 128)$ 能否在双缓冲（$S=2$）下满足完全重叠条件 $T_{\text{DMA}} \le T_{\text{compute}}$？
3. 在不超出 8 个 PSUM Bank 且满足 SBUF 双缓冲容量限制的前提下，设计一个使 $T_{\text{DMA}} \le T_{\text{compute}}$ 成立的最优合法方案 $(T_M, T_N, T_K)$，并逐项核算 PSUM、SBUF 总容量、单分区容量及稳态重叠耗时！

**完整分步推导**：

1. **计算 Roofline 拐点**：
   $$
   \text{AI}_{\text{ridge}} = \frac{\text{Peak}_{\text{Tensor}}}{\text{BW}_{\text{HBM}}} = \frac{81.25 \times 10^{12}\text{ FLOPs/s}}{362.5 \times 10^9\text{ B/s}} \approx \mathbf{224.14\text{ FLOPs/Byte}}
   $$

2. **检验单 Bank 方案 $(128, 512, 128)$**：
   由 2.3 节推导的 BF16 Tile 重叠不等式 $\frac{T_M T_N}{T_M + T_N} \ge \text{AI}_{\text{ridge}}$：
   $$
   \text{AI}_{\text{tile}} = \frac{128 \times 512}{128 + 512} = \frac{65{,}536}{640} = \mathbf{102.4\text{ FLOPs/Byte}} < 224.14\text{ FLOPs/Byte}
   $$
   **结论**：该方案虽合法，但严重 **访存受限（Memory-Bound）**，即便启用双缓冲，Tensor Engine 仍有 $1 - 102.4 / 224.14 \approx \mathbf{54.3\%}$ 的周期在空等 HBM DMA！

3. **满额利用 8 个 PSUM Bank 并核验全部硬件约束**：
   令 $T_M = 128 r_M,\ T_N = 512 r_N$，约束 $r_M \cdot r_N \le 8$，枚举全部 8-Bank 正整数分解：
   - $(r_M=1, r_N=8) \Rightarrow (128, 4096)$：$\text{AI} = 124.1 < 224.14$（且 $4096 > N$，不可行）；
   - $(r_M=2, r_N=4) \Rightarrow (256, 2048)$：$\text{AI} = \frac{256 \times 2048}{2304} = 227.56 \ge 224.14$（勉强达标，余量仅 $+1.5\%$）；
   - $(r_M=4, r_N=2) \Rightarrow \mathbf{(512, 1024)}$：$\text{AI} = \frac{512 \times 1024}{1536} = \mathbf{341.33 \ge 224.14}$（最接近正方形，带宽余量高达 **$+52\%$**！对称方案 $(1024, 512)$ 同等最优）。

   选定 **$(T_M, T_N, T_K) = (512, 1024, 128)$** 逐项验算：
   - **分区维与指令合法性**：$T_K = 128$ 填满全部 128 分区；内层拆为 $4 \times 2 = 8$ 次合法 `nisa.nc_matmul`（每次 $(128, 128) \times (128, 512)$）；
   - **PSUM 容量**：$4 \times 2 = \mathbf{8\text{ Banks} = 2\text{ MiB}}$，恰好满载不溢出；
   - **SBUF 双缓冲（$S=2$）容量**：
     - $A$ 双缓冲：$2 \times 128 \times 512 \times 2\text{ B} = 256\text{ KiB}$；
     - $B$ 双缓冲：$2 \times 128 \times 1024 \times 2\text{ B} = 512\text{ KiB}$；
     - 输出写回暂存 $C_{\text{tile}}$（切分为 4 块 $(128, 1024)$ BF16）：$512 \times 1024 \times 2\text{ B} = 1{,}024\text{ KiB}$；
     - 总占用 $= 1{,}792\text{ KiB} = \mathbf{1.75\text{ MiB} \ll 24\text{ MiB}}$；单分区占用 $= 1{,}792 / 128 = \mathbf{14\text{ KiB/partition} \ll 192\text{ KiB/partition}}$。
   - **重叠时间验算**：
     - $T_{\text{DMA}} = \frac{2 \times 128 \times (512 + 1024)}{362.5 \times 10^9} \approx \mathbf{1.085\;\mu\text{s}}$；
     - $T_{\text{compute}} = \frac{2 \times 512 \times 1024 \times 128}{81.25 \times 10^{12}} \approx \mathbf{1.652\;\mu\text{s}}$；
     - 满足 $T_{\text{DMA}} < T_{\text{compute}}$，DMA 延迟被完全隐藏！

   *Asst 4 实战提醒*：在 NKI 中绝不可将 $A$ 直接声明为 shape `(512, 128)`，必须组织为 `nl.ndarray((4, nl.par_dim(128), 128), buffer=nl.sbuf)` 以严守分区维 $\le 128$！

</div>
</details>

<details class="problem-details">
<summary>自测题 2（ThunderKittens 寄存器配额与 H100 四级流水深度）：为何是 40 / 232 寄存器与 4 级流水线？</summary>
<div class="details-body" markdown="1">

**题目**：对照 2.2 节 ThunderKittens H100 Matmul 源码：
- 1 个 Producer Warpgroup（4 warps = 128 线程，`decrease_registers<40>()`）+ 2 个 Consumer Warpgroup（8 warps = 256 线程，`increase_registers<232>()`）；
- `input_block` 含 `st_bf<64, 64> a[2]` 与 `st_bf<64, 256> b`，`INPUT_PIPE_STAGES = 4`，`finish_block` 含 `st_bf<64, 256> c[2]`；
- 已知 H100 每 SM 拥有 $65{,}536$ 个 32-bit 寄存器、最高 $228\text{ KiB}$ 可配置 SMEM，单 SM BF16 Tensor Core 峰值约 $7.5\text{ TFLOPS}$（$989 \div 132$），HBM3 端到端未命中延迟 $L_{\text{HBM}} \approx 600\text{–}1000\text{ ns}$。

请定量回答：
1. 若不做动态寄存器重分配而由 384 个线程均分 SM 寄存器堆，为何 `rt_fl<16, 256> accum` 会引发严重性能崩塌？
2. 核算 `INPUT_PIPE_STAGES = 4` 与 `5` 的 SMEM 占用差异；
3. 用 Little's Law 推导为何仅用双缓冲（$S=2$）不足以打满 H100，而 $S=4$ 恰到好处。

**完整分步推导**：

1. **寄存器配额与溢出诊断**：
   - **均分模式**：$65{,}536 / 384 = 170.67 \Rightarrow$ 按 Hopper 硬件粒度（8 的倍数）向下对齐为每线程 **168 个寄存器**；
   - 每个 Consumer Warpgroup 负责输出 $64 \times 256 = 16{,}384$ 个 FP32 累加值（每 Warp 占 16 行，即 `rt_fl<16, 256>`），均摊到 128 个线程上，**仅累加器本身就独占 $16{,}384 / 128 = 128$ 个 32-bit 寄存器/线程**！剩余的 40 个寄存器既要装 TMA/SMEM 描述符、循环索引、指针与写回类型转换临时值，极易触发 **Register Spill（寄存器溢出至 Local Memory）** 导致吞吐断崖下跌；
   - **动态重分配**：$128 \times 40 + 256 \times 232 = 5{,}120 + 59{,}392 = \mathbf{64{,}512 \le 65{,}536}$（且 40 与 232 均为 `setmaxnreg` 要求的 8 的倍数），为 Consumer 留出 $232 - 128 = \mathbf{104}$ 个宽裕工作寄存器，彻底消除溢出！

2. **Shared Memory 容量边界**：
   - 单级 `input_block`：$2 \times (64 \times 64 \times 2) + (64 \times 256 \times 2) = 16 + 32 = \mathbf{48\text{ KiB}}$；
   - $S=4$ 时输入队列占 $4 \times 48 = \mathbf{192\text{ KiB}}$；`finish_block`（$64\text{ KiB}$）在归约结束后复用输入 SMEM 区域，故峰值 SMEM $\approx 192 + 1\text{ KiB (mbarrier)} = 193\text{ KiB} < 228\text{ KiB}$；
   - 若盲目改为 $S=5$，仅输入队列就需要 $5 \times 48 = \mathbf{240\text{ KiB} > 228\text{ KiB}}$，直接突破物理上限导致启动失败。

3. **Little's Law 推导流水深度**：
   - 单轮迭代计算量（输出 $128 \times 256$、$K_{\text{tile}} = 64$）：$\text{FLOPs}_{\text{iter}} = 2 \times 128 \times 256 \times 64 = 4.194\text{ MFLOPs}$；
   - 单 SM 峰值计算耗时：$T_{\text{compute}} = \frac{4.194 \times 10^6}{7.5 \times 10^{12}} \approx \mathbf{559\text{ ns}}$；
   - 面对 $L_{\text{HBM}} \approx 600\text{–}1000\text{ ns}$（约 $1.1\text{–}1.8 \times T_{\text{compute}}$），由 Little's Law 需在途预取 $\lceil L_{\text{HBM}} / T_{\text{compute}} \rceil = 2$ 个未到达请求，再加上 1 级供当前 Consumer 正在计算、1 级吸收 HBM 尾部抖动（Tail Latency）：
     $$
     S \ge \left\lceil \frac{L_{\text{HBM}}}{T_{\text{compute}}} \right\rceil + 1 = 3 \sim 4\text{ stages}
     $$
     因此，在 $228\text{ KiB}$ SMEM 红线内取满 **$S = 4$** 是最优全局解。

</div>
</details>

<details class="problem-details">
<summary>自测题 3（DMA 摊销、脉动阵列气泡与 Llama 3.1 8B 融合流量账本）：三组核心带宽与利用率核算</summary>
<div class="details-body" markdown="1">

**题目**：
1. **（直通 Asst 4 Part 1）** 在 Trainium2 上执行长度为 $M = 1{,}048{,}576$ 的 FP32 向量搬运（$\text{BW}_{\text{HBM}} = 362.5\text{ GB/s}$，设单次 `nisa.dma_copy` 固定启动开销 $t_{\text{setup}} = 0.25\;\mu\text{s}$）。对比方案 A `vector_add_tiled`（每块 `(128, 1)`）与方案 B `vector_add_stream`（每块 `(128, 2048)`）的有效带宽与单向总耗时；
2. **（脉动阵列气泡）** 用 $128 \times 128$ WS 脉动阵列计算 LLM Decode 线性层，对比批大小 $L = 8$ 与 $L = 512$ 的理论 PE 利用率上限；
3. **（RDU 算子融合流量收益）** 对 Llama 3.1 8B（隐藏维 $d = 4096$，FFN 中间维 $d_{\text{ff}} = 14336$，BF16）在 Prefill 长度 $S = 4096$ 下的 SwiGLU FFN 模块（`Gate GEMM` + `Up GEMM` $\to$ `SiLU` + `Mul` $\to$ `Down GEMM`），若未融合导致三个中间张量（`Gate`、`Up`、`SiLU*Up`）各落盘并重读 HBM 一次，计算单层与全网 32 层累计多产生的 HBM 流量。

**完整分步推导**：

1. **DMA 启动开销摊销对比**（单向量总体积 $= 1{,}048{,}576 \times 4\text{ B} = 4\text{ MiB}$）：
   - **方案 A `(128, 1)`**：单块仅 $512\text{ B}$，需 $8{,}192$ 次 DMA；单次纯传输仅 $0.00141\;\mu\text{s}$，总耗时 $0.2514\;\mu\text{s}$（**99.4% 耗在启动开销上**）；有效带宽仅 $\mathbf{2.04\text{ GB/s}}$（不足峰值 **0.6%**），单向总耗时 $\mathbf{2{,}059\;\mu\text{s}}$；
   - **方案 B `(128, 2048)`**：单块 $1\text{ MiB}$（单分区 $8\text{ KiB} \ll 192\text{ KiB}$），仅需 $4$ 次 DMA；单次传输 $2.893\;\mu\text{s}$ + 启动 $0.25\;\mu\text{s} = 3.143\;\mu\text{s}$；有效带宽跃升至 $\mathbf{333.6\text{ GB/s}}$（达峰值 **92.0%**），单向总耗时仅 $\mathbf{12.57\;\mu\text{s}}$，较方案 A 提速 **$163.8\times$**！

2. **脉动阵列波前利用率**：
   由 $U_{\text{WS}}(128, L) = \frac{L}{L + 254}$：
   - $L = 8$：$U = \frac{8}{262} \approx \mathbf{3.05\%}$；
   - $L = 512$：$U = \frac{512}{766} \approx \mathbf{66.84\%}$。
   这定量证明了在线推理框架（如 Continuous Batching）拉大有效批大小的物理必要性。

3. **未融合 FFN 的片外 HBM 流量账本**：
   - 单个中间张量体积：$4096 \times 14336 \times 2\text{ B} = 117{,}440{,}512\text{ B} = \mathbf{112\text{ MiB}}$；
   - 三个中间张量各 1 写 1 读（共 6 次全张量片外搬运）：
     - **单层额外 HBM 流量**：$6 \times 112\text{ MiB} = \mathbf{672\text{ MiB}}$；
     - **32 层累计额外 HBM 流量**：$32 \times 672\text{ MiB} = 21{,}504\text{ MiB} = \mathbf{21.0\text{ GiB}}$！
   由此可见，SN40L 凭借 520 MB 片上 SRAM 将整层融合成单 Kernel `K0` 消除“GB 级片外流量”（Slide 57）有着严密的数量级物理支撑。

</div>
</details>

<details class="problem-details">
<summary>自测题 4（Metapipelining 阶段失衡剖析与 Llama 3.1 8B 多卡扩展性）：为何 8xH100 扩展撞墙而 SN40L-16 接近线性翻倍？</summary>
<div class="details-body" markdown="1">

**题目**：
1. **（Metapipelining 瓶颈与空间复制）** 考察 Slide 50 的高斯判别分析（GDA）4 级元流水线（`Pipe1` AGCU 读、`Pipe2` PCU 减法、`Pipe3` PCU 外积、`Pipe4` AGCU 写），处理 $N = 1000$ 个样本。假设单样本在 4 级的单单元耗时分别为 $t_1 = 1\;\mu\text{s},\ t_2 = 2\;\mu\text{s},\ t_3 = 4\;\mu\text{s},\ t_4 = 1\;\mu\text{s}$：
   - 分别计算“单缓冲串行执行”与“双缓冲 4 级 Metapipeline”的总耗时及稳态吞吐；
   - 既然 `Pipe3`（二维外积）耗时是 `Pipe2` 的 2 倍、是 `Pipe1/4` 的 4 倍，RDU 编译器如何利用空间硬件网格（类比 Slide 51 的 `row_par`）打破 `Pipe3` 瓶颈，使稳态吞吐再翻升至 $4\times$？
2. **（Slide 58–59 多卡扩展瓶颈诊断）** 讲义实测显示：在 Llama 3.1 8B 推理中，H100 从 2 卡增至 4 卡再增至 8 卡，吞吐仅从 `205 → 265 → 293 Tokens/s`（8 卡较 2 卡芯片数翻 4 倍，吞吐却仅增 $1.43\times$）；而 SN40L 从 8 芯增至 16 芯，吞吐从 `584 → 1140 Tokens/s`（接近理想 $1.95\times$ 线性翻倍）。结合 Slide 58–59 的延迟分解图，给出三条体系结构层面的硬核解释。

**完整分步推导**：

1. **GDA Metapipelining 耗时与空间并行平衡**：
   - **单缓冲串行**：每样本串行耗 $1 + 2 + 4 + 1 = 8\;\mu\text{s}$，总耗时 $T_{\text{seq}} = 1000 \times 8 = \mathbf{8{,}000\;\mu\text{s}}$（吞吐 $0.125\text{ samples}/\mu\text{s}$）；
   - **4 级双缓冲 Metapipeline**：稳态启动间隔（Initiation Interval, II）由最慢级决定，$\text{II} = \max(t_1, t_2, t_3, t_4) = 4\;\mu\text{s}$，总耗时约：
     $$
     T_{\text{pipe}} = (t_1 + t_2 + t_3 + t_4) + (N - 1) \cdot \text{II} = 8 + 999 \times 4 = \mathbf{4{,}004\;\mu\text{s}}
     $$
     仅获得 $2.0\times$ 加速，此时 `Pipe1` 与 `Pipe4` 有 75% 时间在等 `Pipe3`；
   - **空间复制配平（Spatial Unrolling / `row_par`）**：由于 RDU 拥有上千个可自由分配的 PCU，编译器只需将 `Pipe2` 的计算并行度设为 **2 个 PCU**（单样本降至 $1\;\mu\text{s}$），将 `Pipe3` 的外积循环展开映射到 **4 个并联 PCU**（单样本降至 $1\;\mu\text{s}$），四级耗时即完全配平为 $(1, 1, 1, 1)\;\mu\text{s}$，启动间隔降至 $\text{II} = 1\;\mu\text{s}$，总耗时锐减至 $4 + 999 \times 1 = \mathbf{1{,}003\;\mu\text{s}}$，相对串行达到 **$8.0\times$** 加速！

2. **8xH100 扩展撞墙 vs SN40L-16 近似线性扩展的三重根因**：
   - **Amdahl 定律下的启动与非 Decoder 固定开销膨胀**：GPU 每 Token 需启动 ~800 个独立 Kernel（每层切 10 个）。随着卡数从 2 扩到 8，单卡分摊的 `GEMMs` 权重与算量缩小 $4\times$，但固定微秒级 Kernel Launch、主机同步与 `Non-decoder ops` 无法随卡数缩减，在 `8xH100` 的 `2863.5 us` 延迟中成为显著占比；而 RDU 靠 `Kernel Loop` 把启动压至 **3 次/Token**，几乎无固定同步尾项。
   - **AllReduce 通信与 HBM 争用**：在 8 卡张量并行下，每层两次 AllReduce 的同步延迟与显存中转占比急剧上升（Slide 59 柱状图中 `8xH100` 的黄色 `AllReduce` 区块占比极高）；而 RDU 将 AllReduce 织入片上数据流网络，与权重读取和矩阵计算三轨并发，且 **零占用 HBM 容量与带宽**。
   - **小矩阵切分导致 GPU HBM 利用率暴跌**：8B 模型切到 8 张 H100 上后，单卡权重矩阵过小，无法填满 H100 极宽的 SM 阵列与异步流水（8xH100 的 HBM 利用率跌至仅 **19%–20%**）；而 RDU 通过跨层持续预取与整层流式融合，即便在 16 芯上仍维持 **63%–72%** 的高 HBM 带宽利用率。

</div>
</details>

<div class="next-section" markdown="1">

掌握了单颗专用 AI 芯片内部的脉动波前、显式异步 DMA 与空间元流水线之后，下一步请前往 [Lecture 12：将大规模 AI 工作负载映射到数据中心集群 →](../lec12-aidatacenter/)，把“计算与访存重叠”升级为跨数千颗芯片的 DP/TP/PP/EP 通信重叠；或直接进入 [Asst 4：AWS Trainium2 NKI 源码精解](../lab-asst4-trainium2/) 与 [Asst 5：2026 GPU Kernels 实战](../lab-asst5-kernels/) 动手编写你的第一个高性能 Tile Kernel！

</div>
