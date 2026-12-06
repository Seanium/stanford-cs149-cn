如果说模块 I（[Lecture 01](../lec01-efficiency/)–[Lecture 08](../lec08-dataparallel/)）搭建了多核 CPU、SIMD 向量化、缓存局部性与 GPU SIMT 的并行计算通用工具箱，那么 **Lecture 09** 则是 Stanford CS149 全课承上启下的核心枢纽——从本讲起，课程正式进入**现代 AI 系统与专用加速器模块**（Lectures 09–13）。

本精学导读基于 **Stanford CS149 Fall 2025 Lecture 09**（Efficiently Evaluating DNNs）全套 75 页原版讲义深度重构，沿“核心脉络与 Roofline 直觉 → 算子算术强度、GEMM 硬件调度、算子融合/FlashAttention 与量化推导 → 诊断工作流与工程自测实战”主线展开，为你打通从单条乘加指令到现代大语言模型推理引擎的完整底层逻辑，并顺畅衔接后续 [Lecture 10（专用 AI 加速器）](../lec10-accelerators/)、[Lecture 11（Tile 编程模型与 NKI）](../lec11-proghardware/) 与 [Lecture 13（AI 编译与自动调度）](../lec13-aiperfopt/)。

---

## 一、核心脉络与直觉建立：AI 推理的“算力-带宽剪刀差”与统一计算视图

### 1.1 第一性原理：异构模型拓扑与持续扩大的硬件剪刀差

从并行系统视角审视深度神经网络（DNN）推理，其“极端效率挑战”（Slide 2）源自两个高度发散的维度激烈碰撞：一方面，上层 AI 模型在**拓扑结构与张量形状**上极度异质——从经典多分支 CNN（GoogLeNet、Inception-v4）、编解码分割网络、面向端侧的深度可分离卷积（MobileNet），到统治当下大模型的自回归 Transformer；另一方面，底层目标硬件横跨毫瓦级嵌入式 NPU 到千瓦级数据中心 GPU 集群，而硬件演进正让**算力增速远远甩开片外存储带宽增速**。

![Slide 2：多样化 AI 模型拓扑（GoogLeNet、Inception-v4、编解码分割网络、MobileNet 与 Transformer）与从端侧芯片到数据中心 GPU 的异构目标硬件全景](/assets/images/dnninference_s02.png)

Kayvon Fatahalian 在 Slides 10–11 抛出了全讲最具穿透力的第一性原理浓缩：只要真正吃透以下四条硬件物理约束，你就掌握了**现代 AI 软件侧性能优化几乎全部的底层心法**。

<div class="intuition-box" markdown="1">
<div class="box-label">核心直觉 · 现代 AI 软件侧性能优化的四条铁律（Slides 10–11）</div>

1. **吞吐由机器与算术强度共同锁定**：当通过流水线重叠通信与计算（隐藏访存延迟）后，程序的稳态指令吞吐唯一地由硬件能力（峰值算力 $P_{\text{peak}}$ 与片外带宽 $B_{\text{mem}}$）及程序的**算术强度**（Arithmetic Intensity, AI）决定，非此即彼地落入**带宽受限**（Bandwidth-Bound）或**算力受限**（Compute-Bound）。
2. **隐藏延迟必付片上容量代价**：重叠数据搬运与计算绝非免费——片上 SRAM / 寄存器必须同时容纳“正在计算的当前块”与“正在传输的下一块”（即**双缓冲**，Double Buffering），直接消耗 $2\times$ 片上存储预算。
3. **芯片越强，程序越容易撞上带宽墙**：提升硬件算力（更快的芯片）会把 Roofline 脊点不断向右推，让原本算力受限的程序重新跌入带宽受限区；唯有通过软件改写（分块、融合、低精度量化）提高程序的算术强度，才能将其推回算力受限区。
4. **软件优化的物理边界（衔接 Lecture 10）**：即便软件做到极致，仍有两条物理铁律无法绕过——数据搬运消耗的**能耗**远超算术计算，且**片上存储面积与计算单元面积直接零和竞争**（SRAM 占掉的硅片不能用来放乘加器），因此必须在保住复用的前提下把缓冲区压到最小。

</div>

整堂 Lecture 09 的知识脉络可以收束为一张从“物理界”到“软件三大武器”再到“专用硬件拐点”的闭环地图：

```text
                      [ 现代 AI 推理核心矛盾：算力暴涨 >> 带宽增长 ]
                                           |
                       1. 性能建模基座 (Slides 3–11, 48–49)
                       - 双缓冲流水线隐藏延迟 (代价：2x 片上工作集)
                       - Roofline 脊点 I_ridge = P_peak / B_mem 持续右移
                                           |
                       2. 统一计算抽象与畸形形状解剖 (Slides 12–33, 40)
                       - Linear / Conv2d / Transformer 全部归约为 GEMM / GEMV
                       - 识别三大低 AI 陷阱：B=1 GEMV、MobileNet Conv dw、LLM Decode KV
                                           |
          +--------------------------------+--------------------------------+
          |                                |                                |
          v                                v                                v
  武器一：多级分块与调度          武器二：跨算子融合               武器三：低精度量化
  (Slides 34–47, 50–54)          (Slides 55–69)                   (Slides 70–71)
  - L2/L1/寄存器三级分块         - Conv + Scale/Bias + Pool       - W4A16：AI 右移 4x
  - 2D 寄存器外积 SIMD           - Row Softmax (流量降 4x)        - W8A8/FP8：屋顶与 AI 双倍增
  - 隐式 GEMM 消除 im2col        - FlashAttention 在线重缩放       - 权衡精度与激活离群值
  - CUTLASS / Triton / TK        - torch.compile / XLA / TVM
          |                                |                                |
          +--------------------------------+--------------------------------+
                                           |
                                           v
              [ 软件触及通用 GPU 控制与面积损耗边界 → 引出 Lecture 10 专用加速器 ]
```

### 1.2 Roofline 物理基座、双缓冲代价与脊点右移

回顾 [Lecture 06](../lec06-perfopt2/) 建立的 Roofline 性能模型（Slides 4–8）：设硬件峰值算力为 $P_{\text{peak}}$（单位 $\text{FLOP/s}$），片外主存（DRAM / HBM）有效带宽为 $B_{\text{mem}}$（单位 $\text{Bytes/s}$）。对任意算子内核，若总浮点计算量为 $F$、必须穿越片外主存接口的读写总字节数为 $Q$，则其**算术强度**定义为：

$$I = \frac{F}{Q} \quad \text{(单位：FLOPs/Byte)}$$

在通过**流水线**（Pipelining）把访存延迟完全隐藏于计算之下的稳态前提下，内核所能触及的吞吐上限由 **Roofline 方程**唯一锚定：

$$\text{Throughput} \le \min\!\Big(P_{\text{peak}},\; I \cdot B_{\text{mem}}\Big), \qquad I_{\text{ridge}} = \frac{P_{\text{peak}}}{B_{\text{mem}}}$$

- **Slide 4 vs Slide 5 的直觉判别**：在时间轴流水线图上，若“加载/写回”色块连成一片无缝衔接、而“算术计算”色块之间留有空隙，则是典型的**带宽受限**（$I < I_{\text{ridge}}$）；反之若算术单元首尾紧咬、而访存总线存在空闲间隙，则是**算力受限**（$I \ge I_{\text{ridge}}$）。
- **双缓冲的片上容量税**（Slide 4 Question 2）：为了在计算第 $t$ 个数据块的同时预取第 $t+1$ 个数据块，片上高速缓冲区（SRAM / Shared Memory / 寄存器）必须为输入/输出分别准备两套槽位（Ping-Pong Buffer），工作集瞬间翻倍。正如后文自测题 4 所示，在容量受限的 GPU SM 上，双缓冲常常迫使单块尺寸 $B$ 折半。

下表量化展示了 NVIDIA 四代数据中心 GPU 的**脊点右移**趋势：

| 典型 GPU 平台 | 计算精度 | 峰值算力 $P_{\text{peak}}$ | HBM 带宽 $B_{\text{mem}}$ | 硬件脊点 $I_{\text{ridge}}$（FLOPs/Byte） |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA V100**（Slide 48） | FP32 | $15.7\text{ TFLOP/s}$ | $900\text{ GB/s}$ | $17.4$ |
| **NVIDIA V100 Tensor Core** | FP16 | $125\text{ TFLOP/s}$ | $900\text{ GB/s}$ | $138.9$ |
| **NVIDIA A100 SXM4**（Slide 73） | BF16 / FP16 | $312\text{ TFLOP/s}$ | $2{,}039\text{ GB/s}$ | $153.0$ |
| **NVIDIA H100 SXM5（Dense）** | BF16 / FP16 | $989\text{ TFLOP/s}$ | $3{,}350\text{ GB/s}$ | $295.2$ |
| **NVIDIA H100 SXM5（Dense）** | FP8 | $1{,}979\text{ TFLOP/s}$ | $3{,}350\text{ GB/s}$ | $590.7$ |

从 V100 FP16 到 H100 FP8，峰值算力暴涨 **$15.8\times$**，而 HBM 带宽仅提升 **$3.7\times$**，硬件脊点从 $139$ 一路右移至 **$591\text{ FLOPs/Byte}$**。硬件越先进，软件必须挖掘出越极致的片上数据复用才能“喂饱”矩阵引擎：

```text
Throughput (TFLOP/s, log scale)
  ^
  |                                      _____________________ H100 FP8 (1979 TFLOP/s)
  |                                     /
  |                            ________/______________________ H100 FP16 (989 TFLOP/s)
  |                           /        ^  I_ridge(FP8)=591
  |                     _____/_________|______________________ A100 FP16 (312 TFLOP/s)
  |                    /     ^         |
  |                   /      | I_ridge(FP16)=295 (H100)
  |                  /       |
  |                 /        |         ★ LLM Prefill / 大 Batch GEMM (Compute-Bound)
  |                / <------ | --- W4A16 量化或增大 Batch B 将 Decode 右推
  |               /          |
  |   ● Decode   /   ▲ MobileNet Conv dw (AI ≈ 4.5, 恒定 BW-Bound)
  |   (B=1,     /
  |    AI≈1)   /
  +-----------/----------------------------------------------------> Arithmetic Intensity
             1     4     16     64    153   295   591   2048         (FLOPs / Byte, log)
             |<--- Memory-BW Bound --->|<---- Compute Bound ---->|
```

### 1.3 万物归宗于 GEMM：从“电路视图”到三大核心层

剥离机器学习的统计学外衣，从计算机体系结构视角看（Slides 13–14），一个深度神经网络**本质上就是一张由乘加与逐元素非线性门构成的大型算术电路**（DAG）。单个神经元计算 $y = f\!\left(\sum_i x_i w_i + b\right)$，其中 $f$ 通常为 $\text{ReLU}(x) = \max(0, x)$ 或 Sigmoid；不同网络层无非规定了节点之间的**连接稀疏性与权重共享规则**（Slides 15–23）：

1. **全连接 / 线性层**（Slide 16）：每个输出节点连接全部输入节点。单样本推理对应**矩阵-向量乘**（GEMV，$y = f(Wx + b)$），几乎没有权重复用；多样本批处理则自然升级为**通用矩阵乘**（GEMM，$Y = f(XW + b)$）。
2. **二维卷积层**（Slides 17–23）：在“局部连接”的基础上进一步施加**空间参数共享**——整张特征图上的所有位置共用同一组 $R \times S$ 滤波器权重。Slide 17 的 $3 \times 3$ 均值滤波代码直观展现了这一滑动窗口结构，Slide 18 呈现了其空间低通平滑效果；换用 Sobel 核（Slide 20）即可响应水平或垂直边缘梯度，而在真实 CNN（如 AlexNet 首层 `96` 个 `11×11×3` 滤波器，Slide 21）中，每个滤波器对所有输入通道的响应求和，最终形成多通道特征图，再经 ReLU 与 $2 \times 2$ Max Pooling 将空间尺寸压缩为 $1/4$（Slide 23）。
3. **Transformer 注意力与前馈网络**（Slides 30–32）：输入一个 Token 序列、输出一个 Token 序列，其 QKV 线性投影、注意力得分 $S = QK^T$、加权聚合 $O = PV$、输出投影与 FFN 全部由密集矩阵乘法驱动。

![Slide 18：2D 3×3 卷积均值模糊的原图、输出与局部放大对比——每个输出像素由输入 3×3 邻域与共享权重加权求得](/assets/images/dnninference_s18.png)

由此引出 Slide 32 的核心论断：**密集矩阵-矩阵乘法（GEMM）是现代 AI 的通用心脏**——全连接层、卷积层与 Transformer 注意力模块全部可归约为 GEMM。但本讲同样敏锐地指出其反面：**把算子粗暴映射为现成 GEMM 并非银弹**，在显式展开内存膨胀（`im2col`）、极端长宽比张量（MobileNet `Conv dw`、LLM Decode）以及二次复杂度中间矩阵（Attention $N \times N$）面前，工程师必须深入底层硬件调度与算子融合。

---

## 二、关键机制、数学推导与代码剖析

### 2.1 算术强度精确推导：Linear、Conv2d 与 Transformer（Prefill vs Decode）

#### 1. 线性层（Linear）：GEMV vs Batched GEMM 与临界批大小定理

考虑线性层 $Y = XW + b$，输入激活 $X \in \mathbb{R}^{B \times d_{\text{in}}}$、权重 $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$、输出 $Y \in \mathbb{R}^{B \times d_{\text{out}}}$。记激活每元素占 $b_a$ 字节、权重每元素占 $b_w$ 字节，每次乘加（MAC）计 2 FLOPs：

- **浮点计算量**：$F_{\text{linear}} = 2 B \, d_{\text{in}} \, d_{\text{out}}$；
- **理想最小片外流量**（$X, W$ 各读一次，$Y$ 写一次，忽略偏置 $b$）：$Q_{\text{linear}} = b_a B d_{\text{in}} + b_w d_{\text{in}} d_{\text{out}} + b_a B d_{\text{out}}$；
- **精确算术强度**：

$$I_{\text{linear}}(B) = \frac{2 B d_{\text{in}} d_{\text{out}}}{b_a B d_{\text{in}} + b_w d_{\text{in}} d_{\text{out}} + b_a B d_{\text{out}}} = \frac{2}{\dfrac{b_a}{d_{\text{out}}} + \dfrac{b_w}{B} + \dfrac{b_a}{d_{\text{in}}}}$$

<div class="formula-card" markdown="1">
<div class="box-label">核心定理 · 线性层 Decode 临界批大小 $B^*$</div>

现代大模型隐藏维极大（$d_{\text{in}}, d_{\text{out}} \in [4096, 16384]$）。只要 $B \ll d_{\text{in}}, d_{\text{out}}$，权重搬运项 $b_w / B$ 占据绝对主导，上式简化为极其简洁的工程公式：

$$I_{\text{linear}}(B) \approx \frac{2B}{b_w} \quad \text{(FLOPs/Byte)}$$

要使线性层摆脱片外带宽墙、进入算力受限区（$I_{\text{linear}}(B) \ge I_{\text{ridge}}$），批大小必须跨越**临界批大小**：

$$B \ge B^* \approx \frac{b_w}{2} \cdot I_{\text{ridge}}$$

- **BF16 / FP16 权重**（$b_w = 2\text{ B}$）：$I_{\text{linear}}(B) \approx B$，故 $B^* \approx I_{\text{ridge}}$！
- **单请求推理**（$B = 1$ 的 GEMV，Slide 16）：$I_{\text{linear}}(1) \approx 1\text{ FLOP/Byte}$。在 H100 BF16（$I_{\text{ridge}} \approx 295$）上，**Tensor Core 利用率不足 $0.34\%$**，超过 $99.6\%$ 的算力都在空等 HBM 搬运权重！

</div>

#### 2. 二维卷积（Conv2d）：直接 7 重循环、显式 `im2col`、隐式 GEMM 与深度可分离卷积

Slide 25 给出了批处理多通道卷积的直接 7 重循环参考实现（输入 `N×H×W×C`，输出 `N×P×Q×K`，权重 `K×R×S×C`，单元素 $b$ 字节）：

```c
// Slide 25 批处理卷积直接实现（注：原幻灯片有两处小笔误，已在注释中修正）
for (int img = 0; img < N; img++)
  for (int j = 0; j < P; j++)
    for (int i = 0; i < Q; i++)
      for (int f = 0; f < K; f++) {
        float tmp = layer_biases[f]; // 原幻灯片笔误写成 layer_biases[LAYER_NUM_FILTERS]
        for (int kk = 0; kk < C; kk++)
          for (int jj = 0; jj < R; jj++)
            for (int ii = 0; ii < S; ii++) // 原幻灯片笔误写成 ii+
              tmp += layer_weights[f][jj][ii][kk] * input[img][j + jj][i + ii][kk];
        output[img][j][i][f] = tmp;
      }
```

该循环嵌套天然蕴含两类极高的数据复用：**同一滤波器权重**在全部 $N \cdot P \cdot Q$ 个输出位置间复用，**同一输入像素**在 $K$ 个滤波器及相邻 $R \times S$ 窗口间复用。其总计算量与理想最小片外流量为：

$$F_{\text{conv}} = 2 N P Q K R S C, \qquad Q_{\text{ideal}} = b \cdot (N H W C + K R S C + N P Q K)$$

当步长为 1（$H \approx P, W \approx Q$）时，理想算术强度可达：

$$I_{\text{conv, ideal}} = \frac{2 R S}{b \left(\dfrac{1}{K} + \dfrac{R S}{N P Q} + \dfrac{1}{C}\right)}$$

对于典型 ResNet 中间层（$R=S=3, C=K=256, b=2$），理想算术强度高达上千 FLOPs/Byte。但如何将其映射到高度优化的硬件 GEMM 内核？讲义对比了三种实现路线（Slides 26–29, 33, 42–43）：

| 卷积实现策略 | 矩阵映射与内存布局 | 额外片外显存 | 输入侧 DRAM 流量放大 | 核心评价 |
| :--- | :--- | :--- | :--- | :--- |
| **显式 GEMM（`im2col`，Slides 26–29, 33）** | 预先把输入展开物化为 $(NPQ) \times (RSC)$ 矩阵，与 $(RSC) \times K$ 权重调用现成 BLAS | $b \cdot NPQRSC$（膨胀 **$R \times S$ 倍**，$3\times 3$ 涨 $9\times$，$11\times 11$ 涨 $121\times$） | GEMM 读取阶段放大 **$R \times S$ 倍**；计入 `im2col` 写回则输入总流量膨胀 $(1 + 2RS)\times$ | 快速复用现成库，但显存容量与带宽代价极高 |
| **朴素隐式 GEMM（Slide 42）** | 不物化展开矩阵，在 GEMM 索引计算时即时把 $(m, k)$ 反向映射回 $(n, p, q, c, r, s)$ 读取原张量 | **0** | 仍缺少片上缓存分块，易发生非连续访存与重复加载 | 省掉显存但未释放片上带宽 |
| **分块隐式 GEMM（Slide 43，cuDNN / CUTLASS）** | 仅在 GPU 片上 **Shared Memory** 中按 Tile 实时拼装当前子块，再调用 Warp/Tensor Core 微内核 | **0** | **1×**（彻底恢复至理想流量 $Q_{\text{ideal}}$） | **工业界黄金标准**：兼得 0 显存膨胀与接近峰值的 GEMM 效率 |

**为什么 MobileNet 的深度可分离卷积（Slide 40）让算子库作者头痛不已？** MobileNet 将标准卷积拆为 **Depthwise Conv**（`Conv dw`，各通道独立做 $R \times S$ 卷积，无跨通道求和）与 **Pointwise $1 \times 1$ Conv**：
- 对 `Conv dw`（等价于 $K = C$ 且分组数 $G = C$）：
  $$F_{\text{dw}} = 2 N P Q C R S, \qquad Q_{\text{dw}} = b(N H W C + C R S + N P Q C) \approx 2 b N P Q C \implies I_{\text{dw}} \approx \frac{R S}{b}$$
  对 FP16（$b=2$）的 $3 \times 3$ 深度卷积，**无论把批大小 $N$ 调到多大**，$I_{\text{dw}} \approx 4.5\text{ FLOPs/Byte}$ 纹丝不动！它永远深陷带宽受限区，且很多层的通道数/空间维与硬件 SIMD 宽度不齐（Slide 40），必须通过**算子融合**消除其中间写回。
- 对 Pointwise $1 \times 1$ 卷积：无需任何 `im2col` 展开，直接对应 $(NPQ) \times C$ 乘 $C \times K$ 的标准高 AI GEMM，占据 MobileNet 95% 以上的算力开销。

#### 3. Transformer 推理双阶段解剖：Prefill vs Decode 与 KV Cache 缩放方程

将上述分析推进到现代 Decoder-Only LLM（$L$ 层，隐藏维 $d$，Query 头数 $n_q$，KV 头数 $n_{\text{kv}}$，分组比 $g = n_q / n_{\text{kv}}$，单头维 $d_h = d / n_q$），推理严格裂解为两个硬件画像截然相反的阶段：

- **阶段一：Prefill（提示词预填充）——高吞吐计算受限**
  批大小 $B$、提示词长 $S$ 时，单次前向并行吞吐 $T = B \cdot S$ 个 Token。即便 $B = 1$、只要 $S = 1024$，所有线性层（QKV、O、FFN）的有效批量维就高达 $1024 \gg I_{\text{ridge}}$，算术强度趋近 $d / b_a$（$d=4096, b_a=2$ 时约 $2000\text{ FLOPs/Byte}$）；自注意力总计算量为 $4 B S^2 d$，配合 FlashAttention 避免 $S \times S$ 落盘后同样稳稳跑在**算力受限区**。
- **阶段二：Decode（自回归逐 Token 生成）——双重内存带宽墙**
  每步仅输入 $1$ 个新 Token（总 Token 数 $T = B$），同时从 HBM 读回历史 $S$ 个 Token 的 **KV Cache**：
  1. **第一堵墙（线性层权重带宽墙，可通过增大 $B$ 缓解）**：权重跨同批次 $B$ 条请求完全共享，$I_{\text{proj}}(B) \approx 2B / b_w$；只要 $B < B^* \approx \frac{b_w}{2} I_{\text{ridge}}$，线性层就卡死在权重搬运上。
  2. **第二堵墙（Decode Attention KV 带宽墙，无法通过增大 $B$ 缓解！）**：每条请求的上下文历史相互独立，**KV Cache 无法跨请求共享**！对单条请求的每个 KV 组（$g$ 个 Query 头共享 1 个 KV 头），新 Query（$g \times d_h$）与历史 $K, V \in \mathbb{R}^{S \times d_h}$ 做点积和加权和，总计算量为 $4 g S d_h$，读取 $K, V$ 流量为 $2 S d_h b_{\text{kv}}$，故其算术强度精确等于：
     $$I_{\text{Decode-Attn}} = \frac{4 g S d_h}{2 S d_h b_{\text{kv}}} = \frac{2g}{b_{\text{kv}}} \quad \text{(FLOPs/Byte)}$$
     **极其深刻的体系结构推论**：在经典 MHA（$g = 1$）+ BF16（$b_{\text{kv}} = 2$）下，**$I_{\text{Decode-Attn}} \equiv 1\text{ FLOP/Byte}$——既不随批大小 $B$ 增长，也不随序列长度 $S$ 增长**！这正是 Llama-3、Mistral 等模型转向 **GQA**（如 $g = 8$ 将 AI 拉高至 $8$）、**FP8 KV Cache**（$b_{\text{kv}} = 1$ 再翻倍至 $16$）以及 DeepSeek **MLA**（压缩潜在向量放大等效复用率）的根本硬件动因。

与此同时，KV Cache 自身按四维线性膨胀，直接封死了可承载的最大并发批大小 $B_{\max}$：

$$\text{Memory}_{\text{KV}} = 2 \cdot L \cdot B \cdot S \cdot n_{\text{kv}} \cdot d_h \cdot b_{\text{kv}}$$

代入 **Llama-3 8B**（$L=32, n_q=32, n_{\text{kv}}=8, d_h=128$, BF16 $b_{\text{kv}}=2$）：每 Token 占 **$128\text{ KB}$**（若未用 GQA 则暴涨至 $512\text{ KB}$），$S = 128\text{K}$ 时单条请求即占 **$16\text{ GB}$**；代入 **Llama-3 70B**（$L=80, n_{\text{kv}}=8, d_h=128$, BF16）：每 Token 占 **$320\text{ KB}$**，$B=64, S=8192$ 仅 KV Cache 就吃掉 **$160\text{ GB}$ HBM**！

```text
+----------------------------------------------------------------------------+
|                  Transformer 推理双阶段硬件瓶颈全景对比                      |
+----------------------------------------------------------------------------+
| [Prefill 阶段]  输入: B x S Tokens (有效批量 T = B·S 极大)                  |
|   Tokens --> QKV/O/FFN (大矩阵 GEMM, AI >> I_ridge)   --> Compute-Bound    |
|          --> FlashAttention (片上 SRAM 分块, 无 N^2)  --> Compute-Bound    |
|          --> 写出初始 KV Cache [2·L·B·S·n_kv·d_h] 至 HBM                   |
+----------------------------------------------------------------------------+
| [Decode 阶段]   输入: B x 1 Token (每步每请求仅 1 个新 Token)               |
|   1 Token --> QKV/O/FFN (瘦 GEMM / GEMV, AI ≈ 2B/b_w)                      |
|                └─ B < B*: 受限于权重 HBM 带宽 (Weight-BW Bound)            |
|           --> Decode Attention (每请求独立读历史 KV, AI = 2g/b_kv)          |
|                └─ 恒受限于 KV HBM 带宽 (KV-BW Bound) + 显存容量卡死 B_max  |
+----------------------------------------------------------------------------+
```

---

### 2.2 密集 GEMM 的硬件级调度：多级分块、三种 SIMD 微内核与现代 Tile 生态

#### 1. 缓存分块界与“BLOCKSIZE 越大越好吗？”（Slides 34–36）

朴素三重循环矩阵乘 $C \mathrel{+}= A \times B$（Slide 34）在矩阵远大于缓存时，内层每次迭代都可能触发片外加载，访存总量高达 $O(N^3)$，算术强度退化为 $O(1)$。采用尺寸为 $T \times T$ 的正方形分块（Slide 35）后，为使 $A, B, C$ 三个子块同时驻留于容量为 $C_{\text{cache}}$ 字节的缓存中，必须满足：

$$3 \, T^2 \, b \le C_{\text{cache}} \implies T_{\max} \approx \sqrt{\frac{C_{\text{cache}}}{3 b}}$$

此时计算每个 $T \times T$ 输出块需遍历 $N/T$ 轮 `kblock`，每轮搬入 $2T^2 b$ 字节并完成 $2T^3$ FLOPs，主存流量从 $O(N^3)$ 降至 $O(N^3 / T)$，缓存接口处的算术强度精确跃升为：

$$I_{\text{blocked}}(T) = \frac{2 T^3}{2 T^2 b} = \frac{T}{b} \quad \text{(FLOPs/Byte)}$$

**直答 Slide 35 课堂自测题：我们希望 `BLOCKSIZE` 越大越好吗？为什么？**
**绝对不是**！虽然在 $3T^2 b \le C_{\text{cache}}$ 区间内增大 $T$ 会线性提升算术强度，但一旦超过临界值，将同时触发三大灾难：
1. **容量/冲突失效悬崖**：工作集溢出目标缓存（或因 2 的幂次步长撞上组相联冲突失效），复用瞬间归零，性能断崖暴跌；
2. **双缓冲与多级预取挤压**：还要为硬件预取或显式双缓冲预留空间，工程上常只取理论缓存容量的 $50\%\text{–}75\%$；
3. **跨核并行度枯竭**：外层按块分配任务（`#pragma omp parallel for`），若分块过大导致总任务块数 $(M/T) \times (N/T)$ 小于或仅略大于核心/SM 总数，将立刻陷入严重的**负载不均衡与尾延迟**（参见 [Lecture 05](../lec05-perfopt1/)）。

进一步地，现代处理器拥有多级存储金字塔（DRAM $\rightarrow$ L2 $\rightarrow$ L1 $\rightarrow$ 寄存器），只做单级分块仍会卡在更内层的带宽接口上。因此必须采用 **L2 Tile $\rightarrow$ L1 Tile $\rightarrow$ 寄存器微内核** 的多级嵌套分块（Slide 36，注：原幻灯片内层循环边界 `jblock1 < L1_BLOCKSIZE_J` 为笔误，实际应遍历到 `L2_BLOCKSIZE_J`），确保每一级存储带宽乘以该级算术强度都高于峰值算力。

#### 2. 块内三种 SIMD 向量化微内核深度解剖（Slides 37–39）

当数据已经留在 L1 缓存中，瓶颈转移到 **L1 $\rightarrow$ 向量寄存器带宽**与 **FMA 流水线延迟**。设向量寄存器宽为 $W = \text{SIMD\_WIDTH}$（如 AVX2 FP32 时 $W = 8$），对比讲义给出的三种块内向量化方案：

| SIMD 微内核方案 | 向量化维度 | 数据打包/转置 | 每轮 `k` 的加载指令 | 每轮 `k` 的向量 FMA | 加载-计算比（越低越好） | 核心优势与性能瓶颈 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **方案 1**（Slide 37） | 输出列 `i` | 无 | 1 次 `vec_load(B)` + 1 次 `splat(A)` | 1 次 | $2 : 1$ | 改善 `B` 空间局部性；但输出列 `N` 小时通道空置，且单累加器 `C_accum` 形成串行依赖链，受 4–5 周期 FMA 延迟锁死 |
| **方案 2**（Slide 38） | 规约维 `k` | 预转置块 $B^T$ | 2 次 `vec_load`（$A$ 与 $B^T$） | 1 次 `simd_dot` | $2 : 1$ | 专治输出列极小的瘦矩阵（如 GEMV/小 Batch）；但 `simd_dot` 需昂贵的跨通道水平归约指令 |
| **方案 3**（Slide 39） | `j` 与 `i` 二维外积 | 预转置 $A^T$ 与 $C^T$ | 1 次 `vec_load(B)` + 1 次 `vec_load(A^T)`（供 $W$ 次复用） | **$W$ 次独立 FMA** | **$2 : W$**（吞吐压力直降 $W/2\times$） | **OpenBLAS / BLIS / CUTLASS 的黄金范式**：$W \times W$ 输出块常驻 $W$ 个独立寄存器 `C_accum[0..W-1]`，彻底释放 ILP 隐藏 FMA 延迟 |

<div class="callout takeaway" markdown="1">

**微内核代码深读**（Slide 39）：为何多存 $W$ 个寄存器能换来数倍实测加速？

在典型 x86-64 AVX2 核心上，FMA 指令延迟为 4 周期、发射吞吐为每周期 2 条，即需要至少 **$4 \times 2 = 8$ 条彼此无数据依赖的在途 FMA** 才能吃满执行端口（详见 [Lecture 02](../lec02-multicore1/)）。
- **方案 1** 只有一个 `C_accum` 寄存器，下一轮 `k` 必须等上一轮 FMA 写回才能发射，吞吐直接腰斩至峰值的 **$1/8$**，同时每条 FMA 都伴随 2 次加载，极易撞上 L1 加载端口上限。
- **方案 3** 用 `C_accum[0..W-1]` 持有整个 $W \times W$ 子块：在单个 `k` 步内，先把 `Atrans[k][j..j+W-1]` 载入向量寄存器并复用 $W$ 次，分别与 `splat(bvec[kk])` 相乘累加到 $W$ 个互不相关的 `C_accum[kk]` 中——既把加载-计算比从 $2:1$ 压到 $2:W$，又瞬间提供了 $W = 8$ 路零依赖 ILP，完美打满双 FMA 流水线！

</div>

#### 3. 喂饱宽体 GPU 与现代 Tile 编程生态（Slides 44–54）

在 GPU 端（如 Slide 48 的 **NVIDIA V100**：80 个 SM、6 MB L2、16 GB HBM @ 900 GB/s，参见 [Lecture 07](../lec07-gpuarch/)），高效率还需要**充足的粗粒度并行工作量**（Slide 49）：
- 当 $N = 1, P = Q = 64, K = 128$ 时，全层仅有 $524\text{K}$ 个输出（$2\text{ MB}$ FP32），既塞不满 80 个 SM 的活跃 Warp，又缺少跨样本权重复用；
- 当 $N = 32, P = Q = 256, K = 128$ 时，输出增至 $256\text{M}$ 个（$1\text{ GB}$ FP32），SM 占用率与数据复用率同步拉满，吞吐暴涨。

为了避免每个算法工程师都从零手写汇编级多级分块内核，AI 基础设施界演化出了以 **Tile（数据块）为核心原语** 的现代编程与算子库生态（Slides 44–47, 51–54）：
- **底层厂商算子库**：NVIDIA **cuDNN**（自动在显式 GEMM、隐式 GEMM、预计算隐式 GEMM、Winograd、FFT 等多种卷积算法间择优，Slide 54）、cuBLAS、Intel oneDNN；
- **可编程 Tile 模板与 DSL**：**NVIDIA CUTLASS**（将 Shared Memory/Warp 级 GEMM 与张量迭代加载解耦为 C++ 模板）、**OpenAI Triton**（以块为单位声明片上加载与计算，支持 L2 友好的二维分组分块，Slides 45–46）、**斯坦福 ThunderKittens**（面向 CS149 级别工程师的 CUDA Tile 原语库，封装异步 TMA 搬运与复杂防 Bank Conflict 布局，Slide 47），以及 **AWS NKI**（面向 Trainium 专用加速器的显式 SRAM 编程，详见 [Lecture 11](../lec11-proghardware/) 与 [Asst 4](../lab-asst4-trainium2/)）。

---

### 2.3 跨算子融合与 FlashAttention：穿透片外带宽墙的数学与工程奇迹

当模型中出现大量逐元素操作、规约操作或超大中间张量时，即便每个单独算子都写到极致，**反复将中间结果写回 DRAM/HBM 再重新读出**仍会瞬间拖垮性能。这就是第二大武器——**算子融合**（Operator Fusion）的主战场。

#### 1. 从循环融合到 `Conv + Scale/Bias + 2×2 MaxPool`（Slides 9, 55–57）

Slide 9 / 55 给出了最凝练的教材示例：计算 $E = D + (A + B) \cdot C$。
- **未融合三函数调用**（`add` $\rightarrow$ `mul` $\rightarrow$ `add`）：每个算子 2 读 1 写，3 次运算共 9 次访存（读 6 写 3，不含写分配），算术强度仅 **$1/3$ ops/mem-access**；
- **单循环融合**：直接把中间值 `tmp1, tmp2` 留在寄存器内消费，3 次运算仅需 4 读 1 写（5 次访存），算术强度提升至 **$3/5$ ops/mem-access**（总访存削减 $44\%$，且免去分配两个大临时数组）。

推广到真实 CNN（Slide 56）：考虑 `Conv` $\rightarrow$ `Scale/Bias` $\rightarrow$ `2×2 MaxPool`。如果 `Conv` 产出 $1\text{ GB}$ 特征图后落盘 HBM，再被 `Scale/Bias` 读出并写回 $1\text{ GB}$，最后被 `MaxPool` 读出并写出 $0.25\text{ GB}$，仅中间激活搬运就白白烧掉 **$4\text{ GB}$ 毫无意义的流量**！将 `Scale/Bias` 直接内联到卷积累加器写回之前，再将空间外循环 `(j, i)` 按 $2 \times 2$ 分块、在寄存器内就地取最大值后再写回，激活总流量直接从 $5.25\text{ GB}$ 砍到 $1.25\text{ GB}$（完整代码推导见自测题 1）。

#### 2. 朴素 Row-wise Softmax 的精确 HBM 账本（Slides 58–59）

对于 $M \times N$ 矩阵 $S$，数值稳定版按行 Softmax 定义为 $m_i = \max_j S_{ij}$，$E_{ij} = \exp(S_{ij} - m_i)$，$l_i = \sum_j E_{ij}$，$P_{ij} = E_{ij} / l_i$。Slide 59 直接给出了惊人的流量对比——下面逐 Pass 精确拆解其来源：

| 执行 Pass（独立未融合内核） | 计算内容 | HBM 读取元素数 | HBM 写入元素数 |
| :--- | :--- | :--- | :--- |
| **Pass 1：行最大值规约** | $m_i = \max_j S_{ij}$ | $MN$（读 $S$） | $M$（写 $m$） |
| **Pass 2：逐元素减最大值** | $\hat{S}_{ij} = S_{ij} - m_i$ | $MN + M$（读 $S, m$） | $MN$（写 $\hat{S}$） |
| **Pass 3：逐元素指数** | $E_{ij} = \exp(\hat{S}_{ij})$ | $MN$（读 $\hat{S}$） | $MN$（写 $E$） |
| **Pass 4：行求和规约** | $l_i = \sum_j E_{ij}$ | $MN$（读 $E$） | $M$（写 $l$） |
| **Pass 5：逐元素归一化** | $P_{ij} = E_{ij} / l_i$ | $MN + M$（读 $E, l$） | $MN$（写 $P$） |
| **未融合合计（5 次 Launch）** | 4 个完整 $M \times N$ 中间态往返 | **$5MN + 2M$** | **$3MN + 2M$** |
| **单行融合内核（Fused）** | 单行常驻片上 SRAM / 寄存器 | **$MN$** | **$MN$** |

总片外访存量从 $8MN + 4M$ 骤降至 $2MN$——**仅凭算子融合便直接砍掉 $75\%$ 的片外流量，并消除了 4 次内核启动开销**！

#### 3. FlashAttention：在线 Softmax 数学证明与 SRAM 分块数据流（Slides 60–65）

当进入 Transformer 自注意力模块（$Q, K, V \in \mathbb{R}^{N \times d}$，计算 $S = QK^T$、$P = \text{softmax}(S)$、$O = PV$）时，单行融合遇到了致命障碍：**序列长度 $N$ 可达数万乃至数十万**！
- 单头单层 $N = 32{,}768$ 的 FP16 注意力矩阵 $S \in \mathbb{R}^{N \times N}$ 体积即达 **$2\text{ GB}$**；
- 既无法把整行放进每 SM 仅 $128\text{–}228\text{ KB}$ 的片上 Shared Memory，更不能像朴素实现那样把 $O(N^2)$ 矩阵写回 HBM。

**数学破局：Online Softmax 分块精确重缩放（Slide 63–64）**
将 $Q$ 按行切分为 $T_r = \lceil N / B_r \rceil$ 块（每块 $Q_i \in \mathbb{R}^{B_r \times d}$），将 $K, V$ 按行切分为 $T_c = \lceil N / B_c \rceil$ 块（每块 $K_j, V_j \in \mathbb{R}^{B_c \times d}$）。对固定的查询块 $Q_i$，按顺序流式扫过键值块 $j = 1, \dots, T_c$，维护前 $j-1$ 块的逐行统计量与已归一化输出 $(m_i^{(j-1)}, l_i^{(j-1)}, O_i^{(j-1)})$：

$$O_i^{(j-1)} = \operatorname{diag}\!\big(l_i^{(j-1)}\big)^{-1} \sum_{t=1}^{j-1} \exp\!\Big(S_{it} - m_i^{(j-1)}\Big) V_t$$

当第 $j$ 块 $(K_j, V_j)$ 载入片上 SRAM 后，只需四步即可完成**零近似误差**的精确合并：
1. 计算局部得分块：$S_{ij} = Q_i K_j^T \in \mathbb{R}^{B_r \times B_c}$（省略缩放因子 $1/\sqrt{d}$）；
2. 计算当前块的局部统计量：
   $$\tilde{m}_{ij} = \operatorname{rowmax}(S_{ij}), \qquad \tilde{P}_{ij} = \exp(S_{ij} - \tilde{m}_{ij}), \qquad \tilde{l}_{ij} = \operatorname{rowsum}(\tilde{P}_{ij})$$
3. 更新全局行最大值与全局归一化分母（Slide 63 核心恒等式）：
   $$m_i^{(j)} = \max\!\big(m_i^{(j-1)},\; \tilde{m}_{ij}\big), \qquad l_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}} l_i^{(j-1)} + e^{\tilde{m}_{ij} - m_i^{(j)}} \tilde{l}_{ij}$$
4. 精确重缩放历史累加器并并入新块贡献：
   $$\begin{aligned}
   O_i^{(j)} &= \operatorname{diag}\!\big(l_i^{(j)}\big)^{-1} \left[ \sum_{t=1}^{j-1} \exp\!\Big(S_{it} - m_i^{(j)}\Big) V_t + \exp\!\Big(S_{ij} - m_i^{(j)}\Big) V_j \right] \\
   &= \operatorname{diag}\!\big(l_i^{(j)}\big)^{-1} \Big( \operatorname{diag}\!\big(l_i^{(j-1)} e^{m_i^{(j-1)} - m_i^{(j)}}\big)\, O_i^{(j-1)} + \operatorname{diag}\!\big(e^{\tilde{m}_{ij} - m_i^{(j)}}\big)\, \tilde{P}_{ij} V_j \Big)
   \end{aligned}$$

<div class="callout algorithm" markdown="1">

**工程演进**：FlashAttention-1（Slide 64 外层 `j`）vs FlashAttention-2（外层 `i` + 延迟除法）

- **Slide 64 的循环序**（FlashAttention-1，外层 `for j`、内层 `for i`）：每遍历一个 $(K_j, V_j)$ 块，都要对所有 $i$ 块反复从 HBM 读回并写回 $O_i$，增加了额外 $O$ 流量，且不同 $j$ 块写回同一 $O_i$ 无法跨线程块并行。
- **FlashAttention-2 调换循环序**（外层并行分配 $Q_i$ 给各 Thread Block，内层流式遍历 $K_j, V_j$）：
  1. $Q_i$ 与未归一化分子累加器 $\tilde{O}_i$ 全程锁死在片上 SRAM/寄存器中，**$Q$ 仅读 1 次、$O$ 仅写 1 次**！
  2. 内层循环只维护分子递推：
     $$\tilde{O}_i^{(j)} = \operatorname{diag}\!\big(e^{m_i^{(j-1)} - m_i^{(j)}}\big)\, \tilde{O}_i^{(j-1)} + \operatorname{diag}\!\big(e^{\tilde{m}_{ij} - m_i^{(j)}}\big)\, \tilde{P}_{ij} V_j$$
     直到整个 `j` 循环结束前再统一除以 $l_i^{(T_c)}$ 一次，大幅压低昂贵的非矩阵乘（Non-Matmul）标量除法与重缩放指令占比。
- **核心权衡**（Slide 64 底部提示）：FlashAttention 并非减少了 FLOPs，反而因为每步重缩放历史 $O_i$ **略微增加了标量算术计算量**；但它用微不足道的额外算术，换取了 HBM 流量与显存占用的数量级崩塌——这正是“在算力充裕、带宽稀缺的芯片上用算力换带宽”的教科书典范！

</div>

片上 SRAM 与 HBM 之间的数据流与复杂度对比如下：

```text
  HBM (高容量 ~80 GB, 带宽 ~3.35 TB/s)                  SM 片上 SRAM / 寄存器 (~128–228 KB, ~20 TB/s)
 +-------------------------------------+               +----------------------------------------------+
 | Q [N×d] ──(每块仅读 1 次)───────────┼──────────────>| Q_i [B_r × d]  (驻留片上)                     |
 |                                     |               |       |                                      |
 | K [N×d] ──(流式加载块 K_j)──────────┼──────────────>| K_j [B_c × d] ──> S_ij = Q_i K_j^T [B_r×B_c] |
 |                                     |               |                         |                    |
 | V [N×d] ──(流式加载块 V_j)──────────┼──────────────>| V_j [B_c × d]     Online Softmax (m_i, l_i)  |
 |                                     |               |       |                 | P_ij [B_r×B_c]     |
 |                                     |               |       └────────> 重缩放 + 累加至 O_i [B_r×d]  |
 | O [N×d] <──(内循环结束仅写回 1 次)──┼───────────────┤                         (绝不落盘 S_ij/P_ij) |
 +-------------------------------------+               +----------------------------------------------+
```

设每 SM 可用 SRAM 容量为 $M$ 个元素，取 $B_r, B_c = \Theta(M / d)$：
- **标准 Attention**：必须写出并读回 $S, P \in \mathbb{R}^{N \times N}$，HBM 流量为 $\Theta(N^2 + Nd)$，额外显存 $O(N^2)$；
- **FlashAttention-2**：$Q, O$ 共读写 $2Nd$；$N/B_r$ 个查询块各自流式扫描 $K, V$（$2Nd$），总 HBM 流量降为：
  $$Q_{\text{HBM}}^{\text{FA}} = 2Nd + \frac{N}{B_r} \cdot 2Nd = \Theta\!\left(\frac{N^2 d^2}{M} + Nd\right)$$
  代入 $d = 128$、$128\text{ KB}$ FP16（$M = 65{,}536$），因子 $d^2 / M = 0.25$；对比标准实现至少读写 $4 N^2$ 元素，**HBM 流量直接锐减 $8\times\text{–}16\times$**，额外显存从 $O(N^2)$ 骤降至 $O(N)$。

#### 4. 从手工硬编码融合到现代 AI 编译器栈（Slides 66–69）

早期框架（Slide 67）依赖库作者手工硬编码固定组合（如 `Conv2DBiasActivation`），但随着现代大模型算子模式（`RMSNorm + QKV + RoPE`、`GEMM + SwiGLU`、带自定义掩码的 Attention）呈组合爆炸，手工穷举彻底失效。由此催生了从图捕获到自动融合调度的完整编译生态（Slides 68–69，详见 [Lecture 13](../lec13-aiperfopt/)）：`cuDNN Backend` 融合图引擎、`torch.compile`（TorchDynamo + TorchInductor 生成 Triton/C++ 融合内核）、JAX / XLA、Apache TVM、NVIDIA TensorRT 与 OpenAI Triton。

![Slide 69：现代深度学习自动调度与融合编译器栈全景——涵盖 Tensor Comprehensions、JAX/XLA、Apache TVM、Intel nGraph、NVIDIA TensorRT、PyTorch torch.compile 与 OpenAI Triton](/assets/images/dnninference_s69.png)

---

### 2.4 低精度量化在 Roofline 上的几何移动与专用硬件拐点

#### 1. 量化如何重塑 Roofline 坐标与屋顶（Slides 70–71）

Slide 70 指出低比特数值表示已从 16-bit、8-bit 快速演进至 4-bit 甚至 1-bit。在体系结构层面，**不同量化方案在 Roofline 图上产生截然不同的几何效应**：

| 量化方案 | 权重位宽 $b_w$ | 计算单元精度 | Roofline 几何移动 | 最佳适用场景与工程收益 |
| :--- | :--- | :--- | :--- | :--- |
| **W4A16（仅权重量化，如 AWQ / GPTQ）** | 4-bit（$0.5\text{ B}$） | FP16（寄存器实时反量化） | **不抬高算力屋顶**，但权重流量砍至 $1/4$ $\Rightarrow$ 算术强度 $I(B) \approx 4B$ **右移 $4\times$**，临界批大小 $B^*$ 缩至 $1/4$ | 专治 **Memory-BW Bound 的小 Batch LLM Decode**：直接换取接近 $3\text{–}3.8\times$ 的 Token 生成加速 |
| **W8A8 / FP8（权激双量化）** | 8-bit（$1\text{ B}$） | FP8 / INT8 Tensor Core 原生执行 | **双重跃升**：流量减半（AI 右移 $2\times$）**同时**计算屋顶 $P_{\text{peak}}$ 翻倍（H100 FP8 $1979$ vs FP16 $989\text{ TFLOP/s}$） | 同时加速 **Compute-Bound 的 Prefill** 与 **大 Batch Decode** |
| **W4A4 / NVFP4** | 4-bit（$0.5\text{ B}$） | FP4 Tensor Core（如 Blackwell） | 流量降为 $1/4$、算力屋顶再翻倍；需微块缩放（Microscaling）压制激活离群值（Outliers） | 超大规模集群推理与极低延迟部署 |

结合 Slide 71，现代 AI 高效推理的完整优化空间由**三大正交维度**构成：**更好的模型拓扑与算法**（深度、宽度、步长、NAS）、**更极致的软件调度**（多级分块、跨算子融合、自动代码生成）、**模型近似与压缩**（低比特量化、剪枝与蒸馏）。

#### 2. 为何通用 GPU 终究不是终点？（Slides 72–75 衔接 Lecture 10）

Slide 72–73 先客观肯定了 GPU 为何成为当前 AI 统治平台：高算术强度矩阵乘法高度契合 GPU 充沛的 FLOPs 与 SIMT/Tensor Core 阵列，且拥有 cuDNN / CUTLASS / Triton 等成熟软件栈。但 Slide 74 随即抛出点睛一问：**我们真的需要一颗“通用处理器”来跑 DNN 吗？**

哪怕软件栈把隐式 GEMM、2D 寄存器外积、FlashAttention 与 4-bit 量化全部推到极限，通用 GPU 仍背负着**无法靠软件消除的硅片面积与能效税**：指令提取/译码器、SIMT 分支掩码与线程调度器、大容量通用寄存器堆、硬件自动缓存标签（Tag Array）与一致性逻辑吞噬了大量晶体管与动态功耗。因此，下一讲 [Lecture 10（专用 AI 加速器）](../lec10-accelerators/) 将把目光转向 **Google TPU、Apple Neural Engine、AWS Trainium、GraphCore IPU、Cerebras 晶圆级引擎与 SambaNova**——用脉动阵列（Systolic Array）与软件显式管理的片上 SRAM，将硅片预算几乎全部倾注给矩阵乘加与确定性数据流。

![Slide 75：下一讲硬件专用化预告——Google TPU v3、Huawei Kirin NPU、Apple Neural Engine、GraphCore IPU、Intel DLIA、Cerebras 晶圆级引擎、SambaNova SN10 与 NVIDIA Ampere Tensor Core GPU](/assets/images/dnninference_s75.png)

#### 六大高频工程误区（Pitfalls）速查

- **误区 1：以为大模型推理全是算力受限，盲目追求更高 TFLOP/s 芯片**。LLM 的 Prefill 与 Decode 物理画像截然相反：小 Batch Decode 的线性层 $I \approx B$、MHA 注意力 $I \equiv 1$，在 H100 上超过 $99\%$ 算力空转；买算力更高但 HBM 带宽不变的芯片对单请求 Decode 几乎零收益。
- **误区 2：以为只要把 Batch Size 调大，就能把 LLM Decode 的全部算子推过 Roofline 脊点**。增大 $B$ 只能分摊共享的**模型权重**读取；每条请求独占的 **KV Cache** 无法跨请求共享，Decode Attention 的算术强度恒为 $2g / b_{\text{kv}}$，且显存容量上限 $B_{\max}$ 往往在 $B$ 触及 $B^*$ 前就已被 KV Cache 塞爆。
- **误区 3：以为卷积转 GEMM 总是免费加速**。显式 `im2col` 会制造 $R \times S$ 倍额外显存和输入流量；必须采用在片上 Shared Memory 按 Tile 即时索引的**分块隐式 GEMM** 才能既享 GEMM 高吞吐又保理想流量。
- **误区 4：以为 GEMM 缓存分块尺寸 `BLOCKSIZE` 越大越好**。一旦 $3T^2 b$ 突破目标缓存（或挤占双缓冲空间），就会触发容量/冲突失效悬崖，并因外层任务块数过少引发多核负载不均。
- **误区 5：以为 MobileNet FLOPs 极少就一定在 GPU 上跑得飞快**。其 `Conv dw` 的算术强度上限锁定在 $RS / b$（FP16 3×3 仅 $4.5$ FLOPs/Byte），且形状细碎难对齐 SIMD/Tensor Core 宽度；若不与相邻 `1×1 Conv` 或激活层融合，极易因带宽受限与启动开销跑出极低利用率。
- **误区 6：以为 FlashAttention 是通过近似计算减少 FLOPs 来提速的**。FlashAttention 在数学上与标准 Attention **完全等价（零近似误差）**，且因在线重缩放反而多做了一点标量计算；它的加速 $100\%$ 来自消除 $O(N^2)$ 矩阵的 HBM 读写往返。

---

## 三、互动实验与高质量工程自测题

### 3.1 思维实验：五步 Roofline 瓶颈诊断清单

面对任意一个新的神经网络层或推理服务（无论是实验室里的 [Asst 4（Trainium2 NKI）](../lab-asst4-trainium2/)、[Asst 5（GPU Kernels）](../lab-asst5-kernels/) 还是生产集群上的定制模型），建议在动手写第一行优化代码前，严格按以下五步在草稿纸上完成定量诊断：

1. **算出硬件脊点**：查出目标设备的 $P_{\text{peak}}$ 与 $B_{\text{mem}}$，计算 $I_{\text{ridge}} = P_{\text{peak}} / B_{\text{mem}}$（例如 H100 BF16 为 $295\text{ FLOPs/Byte}$）。
2. **核算理想算术强度**：列出该算子的总 FLOPs $F$ 与理论最小片外搬运字节 $Q_{\text{ideal}}$，得到 $I_{\text{ideal}} = F / Q_{\text{ideal}}$。
3. **判定物理落区**：
   - 若 $I_{\text{ideal}} < I_{\text{ridge}}$：算子**天生带宽受限**，任何微架构算力优化都徒劳无功——首选**跨算子融合**（砍掉中间落盘）、**增大批大小**（分摊共享权重）或**低精度权重量化 / GQA**（直接缩小 $Q$）；
   - 若 $I_{\text{ideal}} \ge I_{\text{ridge}}$：算子具备算力受限潜力，但未优化代码常因缓存未命中跌落至真实 $I_{\text{real}} \ll I_{\text{ideal}}$——首选**多级分块（L2/SRAM/寄存器）**、**分块隐式 GEMM** 与 **2D 寄存器外积微内核**把 $I_{\text{real}}$ 推回脊点右侧。
4. **校验双缓冲片上容量**：核算当前 Tile 的 SRAM/寄存器占用；若启用异步双缓冲隐藏延迟，验证 $2\times$ 缓冲区体积是否仍低于片上容量硬顶。
5. **检查并行度与尾延迟**：核对总输出 Tile 数是否远大于芯片 SM / 核心总数（避免 Slide 49 式的“算力饥饿”）。

### 3.2 高质量工程自测思考题

尝试先合上参考推导独立作答，再点击展开核对完整数学与代码剖析（高度覆盖 [WA2](../written2/) 与 [WA3](../written3/) 的核心命题范式）。

<details class="problem-details">
<summary>自测题 1（Slide 57 课堂原题）：手写 Conv + Scale/Bias + 2×2 MaxPool 融合内核并精确核算 DRAM 激活流量</summary>
<div class="details-body" markdown="1">

**题目**：
给定 Slide 57 的步长 1 卷积与 `Scale/Bias` 融合代码（输入 $N \times H \times W \times C$，滤波器 $K \times R \times S \times C$，假设 $H, W$ 为偶数）。
1. 请通过对空间外循环 `j, i` 分块，将紧随其后的 $2 \times 2$（步长 2）Max Pooling 融合进同一个循环中，写出完整 C/C++ 实现代码；
2. 取 Slide 49 / 56 的典型尺寸 $N = 32, H = W = 256, C = K = 128$（FP32，每元素 4 字节），忽略权重流量，定量对比**未融合三内核**与**全融合单内核**在（a）忽略 Write-Allocate、（b）计入 CPU 默认 Write-Allocate（每次新行写入额外触发等量 DRAM 读）两种口径下的片外激活总流量及削减倍数。

**解析与推导**：

**1. $2 \times 2$ 空间分块融合代码**：
将外层 `j, i` 改为遍历池化后的输出坐标 `pj`（`0..H/2-1`）与 `pi`（`0..W/2-1`），在寄存器内依次算出对应的 $2 \times 2$ 卷积及缩放结果并就地维护 `pool_max`，全过程不落盘任何中间特征图：

```c
// 输出张量空间尺寸直接缩至 1/4: output[N][H/2][W/2][K]
for (int img = 0; img < N; img++)
  for (int pj = 0; pj < H / 2; pj++)
    for (int pi = 0; pi < W / 2; pi++)
      for (int f = 0; f < K; f++) {
        float pool_max = -FLT_MAX;
        // 在寄存器内就地计算 2x2 空间邻域，充分利用重叠输入在 L1 的时间局部性
        for (int dj = 0; dj < 2; dj++) {
          for (int di = 0; di < 2; di++) {
            int j = pj * 2 + dj;
            int i = pi * 2 + di;
            float tmp = 0.0f;
            for (int kk = 0; kk < C; kk++)
              for (int jj = 0; jj < R; jj++)
                for (int ii = 0; ii < S; ii++)
                  tmp += layer_weights[f][jj][ii][kk] *
                         input[img][j + jj][i + ii][kk];
            float val = tmp * scale[f] + bias[f];
            if (val > pool_max) pool_max = val;
          }
        }
        output[img][pj][pi][f] = pool_max; // 仅写回 1/4 体积的最终结果！
      }
```

**2. 片外激活流量精确核算**：
- 原始输入张量体积：$32 \times 256 \times 256 \times 128 \times 4\text{ B} = 1{,}073{,}741{,}824\text{ B} = \mathbf{1.0\text{ GB}}$；
- 池化后输出张量体积：$1.0\text{ GB} / 4 = \mathbf{0.25\text{ GB}}$。
- **(a) 理想无写分配口径（典型 GPU 写透/流式写）**：
  - 未融合三内核：`Conv`（读 $1.0$ + 写 $1.0$）+ `Scale/Bias`（读 $1.0$ + 写 $1.0$）+ `MaxPool`（读 $1.0$ + 写 $0.25$）= **$5.25\text{ GB}$**；
  - 全融合单内核：仅读输入 $1.0\text{ GB}$ + 写最终输出 $0.25\text{ GB}$ = **$1.25\text{ GB}$**；
  - **流量削减倍数**：$5.25 / 1.25 = \mathbf{4.2\times}$，同时省去 $2.0\text{ GB}$ 中间显存缓冲！
- **(b) 计入默认 Write-Allocate（每次写 $X$ GB 实际消耗 $2X$ GB 流量）**：
  - 未融合三内核：总读 $3.0 + (1.0 + 1.0 + 0.25) = 5.25\text{ GB}$，总写 $2.25\text{ GB}$，合计 **$7.50\text{ GB}$**；
  - 全融合单内核：总读 $1.0 + 0.25 = 1.25\text{ GB}$，总写 $0.25\text{ GB}$，合计 **$1.50\text{ GB}$**；
  - **流量削减倍数**：$7.50 / 1.50 = \mathbf{5.0\times}$！

</div>
</details>

<details class="problem-details">
<summary>自测题 2（Slides 35, 37–39 微架构推导）：GEMM 缓存分块上限与 2D 寄存器外积 SIMD 的 ILP 吞吐定量对比</summary>
<div class="details-body" markdown="1">

**题目**：
某现代 x86-64 CPU 单核配备 AVX2（$W = 8$ 个 FP32 通道，16 个 256-bit YMM 向量寄存器），每周期最多发射 2 条向量 FMA 指令（延迟 $L_{\text{FMA}} = 4$ 周期）与 2 条 256-bit 向量加载指令（L1 命中），私有 L1d 缓存容量为 $32\text{ KB}$。现在其上执行大型 FP32 矩阵乘法 $C \mathrel{+}= A \times B$：
1. 若为私有 L1d 设计正方形分块（$A, B, C$ 三个 $T \times T$ 子块同时驻留，且保守预留 $25\%$ 容量防止冲突失效），求最大 2 的幂次分块尺寸 $T$ 及其 L1 接口算术强度 $I_{\text{L1}}$；
2. 分别分析 **Slide 37（方案 1：单累加器 `i` 维向量化）** 与 **Slide 39（方案 3：`8×8` 寄存器外积微内核）** 在内层 `k` 循环中的稳态每周期有效 FMA 发射率（占硬件峰值 2 FMA/cycle 的百分比），并验证方案 3 所需的 YMM 寄存器总数是否会溢出 16 个寄存器的物理上限！

**解析与推导**：

**1. L1d 分块尺寸与算术强度**：
- 可用 L1d 容量：$0.75 \times 32\text{ KB} = 24\text{ KB} = 6{,}144$ 个 FP32 元素；
- 约束条件：$3 T^2 \le 6{,}144 \implies T^2 \le 2{,}048 \implies T \le 45.25$；
- 取最大 2 的幂次得 **$T = 32$**（3 个 $32 \times 32$ 块共占 $3 \times 1024 \times 4 = 12\text{ KB}$，轻松装入并留足预取余量）；
- L1 接口算术强度：$I_{\text{L1}} = \frac{T}{b} = \frac{32}{4} = \mathbf{8.0\text{ FLOPs/Byte}}$。

**2. 方案 1 vs 方案 3 的流水线吞吐与寄存器预算审计**：
- **方案 1（Slide 37）**：
  - 每轮 `k` 只有 1 条依赖自身上一轮结果的 `C_accum` FMA，形成长度为 $L_{\text{FMA}} = 4$ 周期的串行环路依赖；
  - 因此每 4 周期最多发射 1 条 FMA，稳态速率仅 **$0.25\text{ FMA/cycle}$**，仅为硬件峰值（$2\text{ FMA/cycle}$）的 **$12.5\%$**！即便没有延迟链，其每条 FMA 需要 2 次加载（`splat(A)` + `vec_load(B)`），在 2 Load/cycle 限制下最高也只能跑到 $1.0\text{ FMA/cycle}$（$50\%$ 峰值）。
- **方案 3（Slide 39，$W = 8$ 二维外积）**：
  - **ILP 与加载端口**：单轮 `k` 内发射 8 条写入不同寄存器 `C_accum[0..7]` 的完全独立 FMA（$8 \ge 2 \times 4 = 8$，刚好 100% 掩盖 4 周期延迟！），同时只需要载入 1 个 `Atrans` 向量 + 8 个标量广播（或预先加载 1 个 `bvec` 再做寄存器内 shuffle/broadcast），加载-计算比远低于 $1:1$，稳态可逼近 **$2.0\text{ FMA/cycle}$（$100\%$ 峰值，相对方案 1 提速 $8\times$）**！
  - **寄存器预算精确审计**：
    - `C_accum[0..7]`：占用 **8 个** YMM 寄存器；
    - 当前步 `Atrans` 向量：占用 **1 个** YMM 寄存器；
    - `bvec` 及广播临时寄存器：占用 **2 个** YMM 寄存器；
    - 合计仅需 **$11$ 个 YMM 寄存器 $\le 16$**，完全不会发生寄存器溢出（Register Spill）！工业级 AVX2 GEMM 微内核（如 OpenBLAS 的 `6×16` 内核，用 12 个 YMM 存 $6 \times 2$ 向量累加器，留 4 个 YMM 做 $A/B$ 双缓冲）正是遵循这一完全相同的物理核算。

</div>
</details>

<details class="problem-details">
<summary>自测题 3（LLM 系统实战）：H100 部署 Llama-3 8B 的 Decode 临界批大小、KV Cache 显存天花板与量化跃迁</summary>
<div class="details-body" markdown="1">

**题目**：
在单张 **NVIDIA H100 SXM5 80GB**（BF16 峰值算力 $989\text{ TFLOP/s}$，HBM3 带宽 $3.35\text{ TB/s}$）上部署 **Llama-3 8B**（总参数约 $8 \times 10^9$，$L = 32$ 层，$n_q = 32$，$n_{\text{kv}} = 8$，$d_h = 128$）。假设所有请求上下文长度 $S = 8{,}192$ tokens，系统预留 $4\text{ GB}$ 显存给框架运行时与激活缓冲。
1. 当模型权重与 KV Cache 均采用 **BF16（$2\text{ B}$）** 时：
   - （a）线性层进入算力受限区所需的临界批大小 $B^*$ 是多少？
   - （b）80 GB 显存最多容纳多少并发请求 $B_{\max}$？此时线性层与 Decode Attention 分别处于什么状态？
   - （c）在 $B = B_{\max}$ 时，估算每生成一个 Decode Step 的权重加载耗时、KV Cache 加载耗时与理论输出吞吐（tokens/s）。
2. 若同时启用 **W4A16 权重量化**（$b_w = 0.5\text{ B}$）与 **FP8 KV Cache**（$b_{\text{kv}} = 1\text{ B}$），重新计算 $B^*$、$B_{\max}$ 以及在 $B = 64$ 时的延迟与吞吐增益。

**解析与推导**：

**1. 全 BF16 基线（$b_w = 2, b_{\text{kv}} = 2$）**：
- **(a) 临界批大小 $B^*$**：
  H100 BF16 脊点 $I_{\text{ridge}} = \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295.2\text{ FLOPs/Byte}$。线性层 $I(B) \approx \frac{2B}{2} = B \ge 295.2 \implies \mathbf{B^* = 296}$。
- **(b) 显存容量上限 $B_{\max}$**：
  - 静态权重占用：$8 \times 10^9 \times 2\text{ B} = 16\text{ GB}$；
  - 可用 KV 显存：$80 - 16 - 4 = 60\text{ GB}$；
  - 单请求（$S = 8{,}192$）KV Cache 体积：
    $$2 \times 32 \times 8{,}192 \times 8 \times 128 \times 2\text{ B} = 1{,}073{,}741{,}824\text{ B} = \mathbf{1.0\text{ GB / 请求}}$$
  - 因此 **$B_{\max} = \lfloor 60 / 1.0 \rfloor = 60$**。
  - 由于 $B_{\max} = 60 \ll B^* = 296$，**即便把 80 GB HBM 塞到溢出，线性层依然深陷权重带宽受限区**；同时 Decode Attention 的算术强度恒为 $I_{\text{Decode-Attn}} = \frac{2 \times 4}{2} = 4\text{ FLOPs/Byte} \ll 295.2$，同样严重带宽受限。
- **(c) $B = 60$ 时的带宽下界耗时**：
  - 读权重耗时：$t_W = \frac{16\text{ GB}}{3350\text{ GB/s}} \approx \mathbf{4.78\text{ ms}}$；
  - 读 KV Cache 耗时：$t_{\text{KV}} = \frac{60 \times 1.0\text{ GB}}{3350\text{ GB/s}} \approx \mathbf{17.91\text{ ms}}$（已占总耗时的 **$79\%$**！）；
  - 单步总耗时下界：$t_{\text{step}} \approx 22.69\text{ ms}$，系统聚合输出吞吐 $\approx \frac{60}{0.02269} \approx \mathbf{2{,}644\text{ tokens/s}}$。

**2. W4A16 权重 + FP8 KV Cache（$b_w = 0.5, b_{\text{kv}} = 1$）**：
- **新临界批大小 $B^*$**：
  $I(B) \approx \frac{2B}{0.5} = 4B \ge 295.2 \implies \mathbf{B^* = 74}$（门槛直降 $4\times$！）。
- **新显存容量上限 $B_{\max}$**：
  - 权重降至 $4\text{ GB}$，可用 KV 显存升至 $80 - 4 - 4 = 72\text{ GB}$；
  - 单请求 FP8 KV 体积减半为 $0.5\text{ GB}$；
  - **$B_{\max} = \lfloor 72 / 0.5 \rfloor = 144 > B^* = 74$**！系统终于首次具备跨越 Roofline 脊点、让线性层进入算力受限区的显存余量！
- **$B = 64$ 时的性能跃升**：
  - 读权重耗时：$4 / 3350 \approx \mathbf{1.19\text{ ms}}$；
  - 读 KV Cache 耗时：$(64 \times 0.5) / 3350 \approx \mathbf{9.55\text{ ms}}$；
  - 单步总耗时压至 **$10.74\text{ ms}$**，系统聚合吞吐跃升至 $\frac{64}{0.01074} \approx \mathbf{5{,}959\text{ tokens/s}}$——不仅吞吐暴涨 **$2.25\times$**，而且单个用户看到的吐字延迟也直接腰斩以上！

</div>
</details>

<details class="problem-details">
<summary>自测题 4（Slides 4, 10, 63–64 综合实战）：FlashAttention 在线重缩放零误差验证与单/双缓冲 SRAM Tile 设计</summary>
<div class="details-body" markdown="1">

**题目**：
1. 设某查询向量与 4 个 Key 向量的点积得分行为 $x = [2, 4, 1, 5]$，对应的值标量为 $V = [10, 20, 30, 40]^T$。请按两块 $x^{(1)} = [2, 4],\; V^{(1)} = [10, 20]^T$ 与 $x^{(2)} = [1, 5],\; V^{(2)} = [30, 40]^T$，严格执行 **FlashAttention Online Softmax 递推公式**，逐步写出 $m, l, O$ 的演化并验证最终结果与全局 Softmax 零误差一致；
2. 某 GPU 单个 SM 分配给 FlashAttention 的片上 Shared Memory 为 $128\text{ KB}$，头维度 $d = 128$，FP16 存储（$2\text{ B}$）。假设 SRAM 中需同时驻留 $Q_i (B \times d)$、$K_j (B \times d)$、$V_j (B \times d)$ 与 $S_{ij} (B \times B)$（累加器 $O_i$ 放于寄存器）。请分别求出**单缓冲**与**双缓冲**（异步预取下一块 $K_{j+1}, V_{j+1}$）下允许的最大 2 的幂次块尺寸 $B$，并量化双缓冲导致每 SM 流式扫描 $K, V$ 的总 HBM 读流量增加了多少倍。

**解析与推导**：

**1. Online Softmax 逐步数值追踪**：
- **第 1 块（$x^{(1)} = [2, 4],\; V^{(1)} = [10, 20]^T$）**：
  - $m^{(1)} = \max(2, 4) = 4$；
  - $\tilde{P}^{(1)} = [e^{2-4}, e^{4-4}] = [e^{-2}, 1]$；
  - $l^{(1)} = e^{-2} + 1$；
  - 已归一化输出：$O^{(1)} = \dfrac{10 e^{-2} + 20}{e^{-2} + 1}$。
- **第 2 块（$x^{(2)} = [1, 5],\; V^{(2)} = [30, 40]^T$）**：
  - 局部统计量：$\tilde{m}_2 = \max(1, 5) = 5$，$\tilde{P}_2 = [e^{-4}, 1]$，$\tilde{l}_2 = e^{-4} + 1$；
  - 全局最大值更新：$m^{(2)} = \max(4, 5) = 5$；
  - 全局分母重缩放更新：
    $$l^{(2)} = e^{4 - 5} l^{(1)} + e^{5 - 5} \tilde{l}_2 = e^{-1}(e^{-2} + 1) + (e^{-4} + 1) = e^{-3} + e^{-1} + e^{-4} + 1$$
  - 输出重缩放合并：
    $$\begin{aligned}
    O^{(2)} &= \frac{1}{l^{(2)}} \Big( l^{(1)} e^{4-5} O^{(1)} + e^{5-5} \tilde{P}_2 V^{(2)} \Big) \\
    &= \frac{e^{-1}(10 e^{-2} + 20) + (30 e^{-4} + 40)}{e^{-3} + e^{-1} + e^{-4} + 1} = \frac{10 e^{-3} + 20 e^{-1} + 30 e^{-4} + 40}{e^{-3} + e^{-1} + e^{-4} + 1} \approx \mathbf{32.264}
    \end{aligned}$$
- **全局 Softmax 验证**：全局最大值为 $5$，分子权重为 $[e^{2-5}, e^{4-5}, e^{1-5}, e^{5-5}] = [e^{-3}, e^{-1}, e^{-4}, 1]$，加权平均结果与 $O^{(2)}$ **逐项恒等，零近似误差**。

**2. 单缓冲 vs 双缓冲 SRAM 容量约束与 HBM 流量代价**：
$128\text{ KB}$ FP16 可容纳 $M = 131{,}072 / 2 = \mathbf{65{,}536}$ 个元素。
- **单缓冲约束**：驻留 $Q_i, K_j, V_j, S_{ij}$ 共需 $3Bd + B^2 \le 65{,}536$。代入 $d = 128$ 得 $B^2 + 384B \le 65{,}536$：
  - 试取 **$B = 128$**：$128^2 + 384 \times 128 = 16{,}384 + 49{,}152 = \mathbf{65{,}536}$ 元素（恰好 100% 填满 $128\text{ KB}$！）。
- **双缓冲约束（Slides 4 & 10）**：为重叠预取下一组 $(K_{j+1}, V_{j+1})$ 需额外预留 $2Bd$ 元素，约束变为 $B^2 + 5Bd \le 65{,}536$（即 $B^2 + 640B \le 65{,}536$）：
  - $B = 128$ 需要 $16{,}384 + 81{,}920 = 98{,}304 > 65{,}536$（严重溢出！）；
  - 最大 2 的幂次必须降为 **$B = 64$**（占 $64^2 + 640 \times 64 = 45{,}056$ 元素 $\approx 88\text{ KB}$，安全装入）。
- **HBM 流量权衡**：在 FlashAttention-2 中，$K, V$ 被重复扫描的次数等于查询块总数 $N / B_r$。由于 $B$ 从 $128$ 折半至 $64$，**流式读取 $K, V$ 的总 HBM 流量直接翻倍（$2\times$）**！在真实工程实现（如 FlashAttention-3 / Hopper TMA）中，正是通过仅对 $K, V$ 中之一做异步流水或用非对称分块（如 $B_r = 128, B_c = 64$，此时仅需 $128\times 128 + 4\times 64\times 128 + 128\times 64 = 57{,}344 \le 65{,}536$ 元素！）来同时保住 $B_r = 128$（不增加 $K, V$ 扫描遍数！）并实现双缓冲延迟隐藏。

</div>
</details>
