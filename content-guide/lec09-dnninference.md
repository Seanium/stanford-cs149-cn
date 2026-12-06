**Lecture 09 是 Stanford CS149 全课承上启下的核心枢纽**：前 8 讲建立了多核 CPU、SIMD 向量化、缓存局部性与 GPU SIMT 体系结构的基础工具箱；从本讲开始，课程正式进入**现代 AI 系统与专用加速器模块（Lectures 09–13）**。本精学版在完整保留本讲全部幻灯片主线与图解的基础上，逐一展开讲义中高度浓缩的数学与硬件推导——涵盖 **Linear / Conv2d / Transformer（Prefill vs Decode）的精确算术强度分析、Batch Size 临界点 $B \approx I_{\text{ridge}}$ 证明、KV Cache 容量缩放方程、多级分块与 2D 寄存器外积 SIMD、Softmax 访存拆解、FlashAttention SRAM 分块与在线重缩放推导，以及量化在 Roofline 上的几何移动规律**。

---

## 1. 全栈坐标与核心矛盾：为何现代 AI 推理极易陷入“访存墙”？

在并行计算视角下，深度神经网络推理的核心矛盾可以用两个高度发散的维度概括：**算子形状与网络拓扑的极端异质性**（CNN、深度可分离卷积、Transformer 自回归生成）与**硬件算力-带宽剪刀差的持续扩大**。

![Slide 2：多样化 AI 模型拓扑（Transformer、GoogLeNet、编解码分割网络、Inception-ResNet-A、MobileNet）与从嵌入式端侧到数据中心 GPU 的异构目标硬件全景](/assets/images/dnninference_s02.png)

<div class="callout announce" markdown="1">
**本讲核心学习地图（从硬件物理界到软件优化闭环）**
1. **性能模型基座**：双缓冲流水线 $\rightarrow$ Roofline 脊点 $I_{\text{ridge}}$ $\rightarrow$ 判断任意 AI 算子是算力受限还是带宽受限。
2. **统一计算内核**：Linear、2D Conv（显式 vs 隐式 GEMM）与 Transformer Attention/FFN 全部归约为 GEMM / GEMV；理解 MobileNet 与 LLM Decode 暴露的“畸形维度”挑战。
3. **穿透带宽墙的三大软件武器**：**多级分块（Blocking & 寄存器外积 SIMD）**、**跨算子融合（Conv+Pool、Row Softmax、FlashAttention）**、**低比特量化（W4A16 / FP8 / INT4）**。
4. **引出下一讲（Lecture 10）**：当软件侧优化触及 GPU 通用控制开销的物理边界时，为何必须走向 TPU / Trainium / Tensor Core 等专用硬件？
</div>

### 1.1 Roofline 方程与双缓冲的片上容量代价

设目标硬件的峰值算力为 $P_{\text{peak}}$（单位 $\text{FLOP/s}$），片外主存（DRAM / HBM）有效带宽为 $B_{\text{mem}}$（单位 $\text{Bytes/s}$）。对于任意给定内核，若其总浮点运算量为 $F$、必须经过片外内存搬运的总字节数为 $Q$，则其**算术强度（Arithmetic Intensity, AI）**定义为：

$$I = \frac{F}{Q} \quad \text{(单位：FLOPs/Byte)}$$

在通过**流水线（Pipelining）**完美隐藏访存延迟的前提下，程序可达到的理论吞吐上限由 **Roofline 方程**唯一决定：

$$\text{Throughput} \le \min\!\Big(P_{\text{peak}},\; I \cdot B_{\text{mem}}\Big)$$

两段折线的交点称为**硬件脊点（Ridge Point）** $I_{\text{ridge}}$：

$$I_{\text{ridge}} = \frac{P_{\text{peak}}}{B_{\text{mem}}} \quad \text{(单位：FLOPs/Byte)}$$

- 当 $I < I_{\text{ridge}}$：处于**带宽受限区（Memory-BW Bound）**，计算单元周期性等待数据，提升算力对性能零收益；
- 当 $I \ge I_{\text{ridge}}$：处于**算力受限区（Compute Bound）**，数据搬运耗时被算术计算完全掩盖，程序触及硬件峰值算力。

| 典型 GPU 平台 | 精度模式 | 峰值算力 $P_{\text{peak}}$ | HBM 带宽 $B_{\text{mem}}$ | 硬件脊点 $I_{\text{ridge}}$（FLOPs/Byte） |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA V100（Slide 48）** | FP32 | $15.7\text{ TFLOP/s}$ | $900\text{ GB/s}$ | $17.4$ |
| **NVIDIA V100（Tensor Core）** | FP16 | $125\text{ TFLOP/s}$ | $900\text{ GB/s}$ | $138.9$ |
| **NVIDIA A100 SXM4（Slide 73）** | BF16 / FP16 | $312\text{ TFLOP/s}$ | $2{,}039\text{ GB/s}$ | $153.0$ |
| **NVIDIA H100 SXM5（Dense）** | BF16 / FP16 | $989\text{ TFLOP/s}$ | $3{,}350\text{ GB/s}$ | $295.2$ |
| **NVIDIA H100 SXM5（Dense）** | FP8 | $1{,}979\text{ TFLOP/s}$ | $3{,}350\text{ GB/s}$ | $590.7$ |

> **硬件演进的残酷规律（Slides 7–10）**：从 V100 到 H100，FP16/FP8 峰值算力暴涨了 $8\times\text{–}16\times$，而 HBM 带宽仅增长约 $3.7\times$，导致脊点 $I_{\text{ridge}}$ 从 $139$ 一路右移至 $295\text{–}591\text{ FLOPs/Byte}$。**越先进的 AI 芯片，对软件算术强度的要求越苛刻！** 同时，为了用**双缓冲（Double Buffering）**重叠第 $t$ 块的算术计算与第 $t+1$ 块的片外加载，片上 SRAM / 寄存器缓冲区开销必然翻倍（$2\times\text{Working Set}$），挤压可用计算/块尺寸空间（Slide 4, 11）。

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
  |   ● Decode   /   ▲ Conv dw (MobileNet, AI≈4.5)
  |   (B=1,     /
  |    AI≈1)   /
  +-----------/----------------------------------------------------> Arithmetic Intensity
             1     4     16     64    153   295   591   2048         (FLOPs / Byte, log)
             |<--- Memory-BW Bound --->|<---- Compute Bound ---->|
```

---

## 2. 逐层数学推导：Linear、Conv2d 与 Transformer 的算术强度

### 2.1 全连接 / 线性层（Linear）：GEMV vs Batched GEMM 与 $B \approx I_{\text{ridge}}$ 定理

给定线性投影 $Y = XW + b$，其中输入激活 $X \in \mathbb{R}^{B \times d_{\text{in}}}$、权重 $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$、输出 $Y \in \mathbb{R}^{B \times d_{\text{out}}}$。设激活单元素占 $b_a$ 字节，权重单元素占 $b_w$ 字节：

1. **浮点运算量（1 次 MAC = 1 乘 + 1 加 = 2 FLOPs）**：
   $$F_{\text{linear}} = 2 B \, d_{\text{in}} \, d_{\text{out}}$$
2. **最小片外访存量（假设 $X, W$ 仅读一次、$Y$ 仅写一次，忽略偏置 $b$）**：
   $$Q_{\text{linear}} = b_a B d_{\text{in}} + b_w d_{\text{in}} d_{\text{out}} + b_a B d_{\text{out}}$$
3. **精确算术强度**：
   $$I_{\text{linear}}(B) = \frac{2 B d_{\text{in}} d_{\text{out}}}{b_a B d_{\text{in}} + b_w d_{\text{in}} d_{\text{out}} + b_a B d_{\text{out}}} = \frac{2}{\dfrac{b_a}{d_{\text{out}}} + \dfrac{b_w}{B} + \dfrac{b_a}{d_{\text{in}}}}$$

#### 关键推论：Decode 临界批大小 $B^*$

在现代大模型中，隐藏维度极大（例如 $d_{\text{in}}, d_{\text{out}} \in [4096, 16384]$）。当批大小 $B \ll d_{\text{in}}, d_{\text{out}}$ 时，权重访存项 $b_w / B$ 占绝对主导，上式简化为极其优美的近似公式：

$$I_{\text{linear}}(B) \approx \frac{2 B}{b_w} \quad \text{(FLOPs/Byte)}$$

- **当权重为 FP16 / BF16（$b_w = 2$ 字节）时**：
  $$I_{\text{linear}}(B) \approx B \quad \text{FLOPs/Byte}$$
  要使线性层摆脱内存带宽墙、进入算力受限区（$I_{\text{linear}}(B) \ge I_{\text{ridge}}$），批大小必须满足：
  $$B \ge B^* \approx \frac{b_w}{2} \cdot I_{\text{ridge}} \;\xlongequal{b_w = 2}\; I_{\text{ridge}}$$
- **单请求推理（$B=1$，GEMV，Slide 16）**：$I_{\text{linear}}(1) \approx 1\text{ FLOP/Byte}$！在 H100（$I_{\text{ridge}} \approx 295$）上，**算力利用率不足 $0.34\%$**，超过 $99.6\%$ 的 Tensor Core 处于空转状态！

### 2.2 二维卷积（Conv2d）：直接实现、显式 `im2col`、隐式 GEMM 与深度可分离卷积

在经典 CNN 中，卷积核既是局部连接又是空间参数共享（Slides 17–20）。例如 Slide 17 的 $3 \times 3$ 均值滤波代码展示了最简 2D 滑动窗口，而 Slide 18 直观呈现了其空间低通平滑效果。

![Slide 18：2D 3×3 卷积均值模糊的原图、输出与局部放大对比——每个输出像素由输入 3×3 邻域与共享权重加权求得](/assets/images/dnninference_s18.png)

对于一般批处理多通道卷积（Slide 25 / Slide 29 符号）：输入 $(N, H, W, C)$，输出 $(N, P, Q, K)$，卷积核 $(K, R, S, C)$，单元素 $b$ 字节：

- **总计算量**：
  $$F_{\text{conv}} = 2 N P Q K R S C$$
- **最小理想访存量（直接实现或分块隐式 GEMM，Slide 43）**：
  $$Q_{\text{ideal}} = b \cdot (N H W C + K R S C + N P Q K)$$
  若 $H \approx P, W \approx Q$（步长为 1），则理想算术强度为：
  $$I_{\text{conv, ideal}} = \frac{2 R S}{b \left(\dfrac{1}{K} + \dfrac{R S}{N P Q} + \dfrac{1}{C}\right)}$$
  由于每个输入像素在 $R \times S$ 窗口与 $K$ 个滤波器间复用，每个权重在 $N \cdot P \cdot Q$ 个位置间复用，标准密集卷积（如 ResNet 中间层 $R=S=3, C=K=256$）的算术强度可达数百 FLOPs/Byte。

#### 显式 GEMM（`im2col`，Slides 26–29, 33）的访存惩罚

若在片外 DRAM 中显式物化尺寸为 $(N P Q) \times (R S C)$ 的展开矩阵 $A_{\text{im2col}}$：
1. **额外显存容量**：$b \cdot N P Q R S C$，相比原始输入膨胀约 **$R \times S$ 倍**（$3 \times 3$ 卷积膨胀 $9\times$，$11 \times 11$ 卷积膨胀 $121\times$！）。
2. **额外 DRAM 流量**：`im2col` 核读取输入 $(NHWC)$ 并写出 $(NPQRSC)$，随后 GEMM 核再从 DRAM 读取 $(NPQRSC)$，输入侧主存流量膨胀约 $(1 + 2RS)\times$（在 GEMM 读取阶段本身放大 $R \times S$ 倍，即 Slide 33 强调的带宽代价）。
3. **分块隐式 GEMM（Slide 43）的破局**：利用坐标索引映射公式（将矩阵行索引 $m \in [0, NPQ)$ 分解为 $(n, p, q)$，将列索引 $k \in [0, RSC)$ 分解为 $(c, r, s)$），直接从原始输入张量按 Tile 加载进 GPU 片上 Shared Memory，**片外额外存储 = 0，DRAM 流量恢复至 $Q_{\text{ideal}}$**。

#### 深度可分离卷积（MobileNet `Conv dw`，Slide 40）为何必然带宽受限？

在 MobileNet 中，标准卷积被拆解为 **Depthwise Conv（`Conv dw`）+ Pointwise $1 \times 1$ Conv**：
- **Depthwise Conv**：每个通道独立做 $R \times S$ 卷积，无跨通道求和（相当于 $K=C$ 且分组数 $G=C$）：
  $$F_{\text{dw}} = 2 N P Q C R S, \qquad Q_{\text{dw}} = b (N H W C + C R S + N P Q C) \approx 2 b N P Q C$$
  $$I_{\text{dw}} \approx \frac{R S}{b}$$
  对 $3 \times 3$ FP16（$b=2$）卷积，**无论 Batch Size $N$ 多大**，$I_{\text{dw}} \approx 4.5\text{ FLOPs/Byte}$！它永远深陷带宽受限区，因此必须与前后 `1×1 Conv` 或激活层**算子融合**，绝不能裸跑读写主存。
- **Pointwise $1 \times 1$ Conv**：等价于维度为 $(NPQ) \times C$ 乘以 $C \times K$ 的标准 GEMM，拥有高算术强度，占据 MobileNet 95% 以上的计算量。

### 2.3 Transformer 推理双阶段解剖：Prefill vs Decode 与 KV Cache 缩放方程

考虑一个标准的 Decoder-Only Transformer（如 Llama 架构），共 $L$ 层，隐藏维度 $d$，Query 头数 $n_q$，KV 头数 $n_{\text{kv}}$（分组数 $g = n_q / n_{\text{kv}}$，MHA 时 $g=1$，GQA 时 $g > 1$），单头维度 $d_h = d / n_q$，FFN 中间维度 $d_{\text{ff}}$（SwiGLU 有 3 个线性矩阵 $W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$）。

#### 阶段一：Prefill（提示词预填充）——高吞吐计算受限的 GEMM

设批大小为 $B$，提示词长度为 $S$，一次前向并行处理 $T = B \cdot S$ 个 Token：
- **所有线性层（QKV、O 投影与 FFN）**：矩阵乘法的有效批量维是 $T = B \cdot S$（即便 $B=1$，只要提示词长度 $S = 1024$，就有 $T = 1024 \gg I_{\text{ridge}}$）。因此其算术强度接近 $\frac{2}{b_a (1/d_{\text{in}} + 1/d_{\text{out}})} \approx \frac{d}{b_a}$（$d=4096, b_a=2$ 时高达 $\sim 2000\text{ FLOPs/Byte}$），**完全处于 Compute-Bound 区域**！
- **自注意力计算**：每头执行 $Q K^T$（$S \times d_h$ 乘 $d_h \times S$）与 $P V$（$S \times S$ 乘 $S \times d_h$），总 FLOPs 为 $4 B n_q S^2 d_h = 4 B S^2 d$。采用 FlashAttention 避免物化 $S \times S$ 矩阵后，同样高效运行在算力受限区。

#### 阶段二：Decode（自回归逐 Token 生成）——双重内存带宽墙

生成第 $S+1$ 个 Token 时，每条请求仅输入 **1 个新 Token**（总 Token 数 $T = B$），同时为避免重复计算历史 $S$ 个 Token 的 Key/Value，系统将其缓存在显存的 **KV Cache** 中：

1. **第一堵带宽墙：线性层权重读取（受 $B$ 控制）**
   - 每个线性层输入形状仅为 $B \times d$，算术强度 $I_{\text{proj}}(B) \approx \frac{2B}{b_w}$。
   - 对 BF16 模型，在 **$B < I_{\text{ridge}}$（如 H100 上 $B < 295$）** 之前，线性层完全受限于从 HBM 搬运数十至数百 GB 权重的速度！
2. **第二堵带宽墙：Attention 读取 KV Cache（不受 $B$ 缓解！）**
   - 致命差异在于：**线性层权重在同批次的 $B$ 条请求间完全共享**，而 **每条请求各自拥有独立的 KV Cache 历史上下文**，无法跨请求共享！
   - 对单条请求的每个 KV 组（含 $g$ 个 Query 头共享 1 个 KV 头），新生成的 $g$ 个 Query 向量（$g \times d_h$）与该请求缓存的 $K, V \in \mathbb{R}^{S \times d_h}$ 做点积与加权和：
     - FLOPs：$2 \cdot (2 \cdot g \cdot S \cdot d_h) = 4 g S d_h$
     - HBM 读取字节数（$K$ 和 $V$ 占主导，$b_{\text{kv}}$ 字节/元素）：$2 S d_h b_{\text{kv}}$
     - **Decode 注意力算术强度**：
       $$I_{\text{Decode-Attn}} = \frac{4 g S d_h}{2 S d_h b_{\text{kv}}} = \frac{2 g}{b_{\text{kv}}} \quad \text{(FLOPs/Byte)}$$
   - **深刻洞察**：在经典 MHA（$g=1$）+ BF16（$b_{\text{kv}}=2$）下，**$I_{\text{Decode-Attn}} \equiv 1\text{ FLOP/Byte}$——既不随批大小 $B$ 增长，也不随上下文长度 $S$ 增长！** 这正是 Llama-2/3、Mistral 等现代大模型全面转向 **GQA**（如 $g=8$ 将 AI 提升至 $8$）、**FP8 KV Cache 量化**（$b_{\text{kv}}=1$ 再翻倍至 $16$）以及 **MLA**（多头潜在注意力，进一步放大等效 $g$）的根本体系结构动机。

#### KV Cache 显存容量缩放方程

单层单个 Token 需要存储 $K$ 和 $V$ 两个张量（因子 $2$），每个张量维度为 $n_{\text{kv}} \times d_h$。跨 $L$ 层、批大小 $B$、序列长度 $S$、元素字节数 $b_{\text{kv}}$ 时，总 KV Cache 显存占用为：

$$\text{Memory}_{\text{KV}} = 2 \cdot L \cdot B \cdot S \cdot n_{\text{kv}} \cdot d_h \cdot b_{\text{kv}}$$

以 **Llama-3 8B**（$L=32, n_q=32, n_{\text{kv}}=8, d_h=128$, BF16 $b_{\text{kv}}=2$）与 **Llama-3 70B**（$L=80, n_q=64, n_{\text{kv}}=8, d_h=128$, BF16 $b_{\text{kv}}=2$）为例：
- **Llama-3 8B 每 Token KV 占用**：$2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\text{ Bytes} = \mathbf{128\text{ KB/token}}$（若未用 GQA 而用 MHA $n_{\text{kv}}=32$，将暴增至 $512\text{ KB/token}$！）。当 $S = 128\text{K}$、$B = 1$ 时，单请求 KV Cache 即达 **$16\text{ GB}$**（已与整个 8B 模型 BF16 权重容量相当）。
- **Llama-3 70B 每 Token KV 占用**：$2 \times 80 \times 8 \times 128 \times 2 = \mathbf{320\text{ KB/token}}$。当 $B = 64, S = 8192$ 时，仅 KV Cache 就吞噬 **$160\text{ GB}$ HBM**，直接迫使批大小 $B$ 受限于显存容量而无法达到算力脊点 $B^*$。

```text
╔══════════════════════════════════════════════════════════════════════════╗
║              Transformer 推理双阶段数据流与硬件瓶颈对比                  ║
╠══════════════════════════════════════════════════════════════════════════╣
║  [Prefill 阶段]  输入: B×S Tokens (批量维 T = B·S 很大)                  ║
║   Tokens ──► QKV/O/FFN (大矩阵 GEMM, AI >> I_ridge) ──► Compute-Bound    ║
║          └──► FlashAttention (片上 SRAM 分块计算)   ──► Compute-Bound    ║
║          └──► 写出初始 KV Cache [2·L·B·S·n_kv·d_h] 至 HBM                ║
╠══════════════════════════════════════════════════════════════════════════╣
║  [Decode 阶段]   输入: B×1 Token (每步仅 1 新 Token)                     ║
║   1 Token ──► QKV/O/FFN (GEMV/瘦 GEMM, AI ≈ 2B/b_w)                      ║
║                 └─ 若 B < I_ridge: 受限于 HBM 权重带宽 (Weight-BW Bound) ║
║           ──► Decode Attention (每请求独占读历史 KV Cache, AI = 2g/b_kv) ║
║                 └─ 恒受限于 HBM KV 带宽 (KV-BW Bound) + 容量限制 B_max   ║
╚══════════════════════════════════════════════════════════════════════════╝
```

---

## 3. 密集 GEMM 的硬件级调度剖析：分块界与三种 SIMD 方案对比

### 3.1 缓存分块（Slides 34–36）的算术强度与最优块大小

考虑朴素 $N \times N$ 方阵乘法（Slide 34，单元素 $b$ 字节）：若缓存放不下整行/整列，每次最内层 `k` 迭代都可能从主存加载 $A[j][k]$ 和 $B[k][i]$，访存量为 $O(N^3)$，算术强度退化为 $O(1)$。

引入尺寸为 $T \times T$ 的正方形分块（Slide 35）：计算单个 $C$ 块需要遍历 $N/T$ 轮 `kblock`，每轮加载 $A$ 块（$T^2$ 元素）与 $B$ 块（$T^2$ 元素），并在片上完成 $2 T^3$ 次浮点运算。当三个子块（$A_{\text{tile}}, B_{\text{tile}}, C_{\text{tile}}$）同时驻留于容量为 $C_{\text{cache}}$ 字节的缓存时，约束条件为：

$$3 \, T^2 \, b \le C_{\text{cache}} \implies T_{\max} \approx \sqrt{\frac{C_{\text{cache}}}{3 b}}$$

此时主存访问总量从 $O(N^3)$ 降至 $O(N^3 / T)$，缓存级算术强度精确跃升为：

$$I_{\text{blocked}}(T) = \frac{2 T^3}{2 T^2 b} = \frac{T}{b} \quad \text{(FLOPs/Byte，计入 } C \text{ 读写则趋近 } \frac{T}{b}\text{)}$$

> **为何必须多级分块（Slide 36）？** 单纯填满 L2 缓存仍会导致 L1 缓存频繁容量缺失，而填满 L1 缓存仍会受限于 L1 到寄存器的加载吞吐。通过 **L2 Tile $\rightarrow$ L1 Tile $\rightarrow$ 寄存器 Micro-kernel** 三级嵌套，每一级存储接口都满足“下级带宽 $\times$ 本级算术强度 $\ge$ 计算峰值”。

### 3.2 三种块内 SIMD 向量化方案深度对比（Slides 37–39）

设向量寄存器宽度为 $W = \text{SIMD\_WIDTH}$（例如 AVX2 FP32 时 $W = 8$，AVX-512 时 $W = 16$），我们来对比讲义给出的三种典型微内核：

| 方案 | 向量化维度 | 数据布局预处理 | 每轮 $k$ 的向量加载次数 | 每轮 $k$ 的向量 FMA 次数 | 加载-计算比（越低越好） | 核心优劣与适用边界 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **方案 1（Slide 37）** | `i`（输出列） | 无 | 1 `vec_load(B)` + 1 `splat(A)` | 1 次 | $2 : 1$ | 改善 `B` 空间局部性；但 `N` 很小时 SIMD 通道空置，且 `C_accum` 链式依赖受 FMA 延迟限制 |
| **方案 2（Slide 38）** | `k`（规约维） | 预转置块 $B^T$ | 2 `vec_load`（$A$ 与 $B^T$） | 1 次 `simd_dot` | $2 : 1$ | 适合输出列 `N` 极小的瘦矩阵（如 GEMV/小 Batch）；但 `simd_dot` 需昂贵的跨通道水平归约指令 |
| **方案 3（Slide 39）** | `j` 和 `i` 二维外积 | 预转置 $A^T$ 与 $C^T$ | 1 `vec_load(B)` + 1 `vec_load(A^T)`（复用 $W$ 次） | **$W$ 次独立 FMA** | **$2 : W$**（大幅降低 $W/2\times$！） | **高性能 BLAS（如 OpenBLAS/BLIS/CUTLASS）的黄金范式**：$W \times W$ 累加器全驻留向量寄存器，`kk` 循环内 $W$ 条 FMA 零依赖，彻底隐藏 4–5 周期 FMA 延迟 |

<div class="callout takeaway" markdown="1">
**寄存器级外积微内核（Slide 39）的设计精髓**
假设 CPU 拥有 16 个 AVX2 向量寄存器（如 x86-64 YMM0–YMM15），FMA 指令延迟为 4 周期、吞吐为每周期 2 条（需要至少 $4 \times 2 = 8$ 条相互独立的 FMA 才能填满流水线）。方案 1 只有 1 个 `C_accum` 累加寄存器，每条 FMA 必须等前一条写回，吞吐直接腰斩至 $1/8$！而方案 3 用 $W$ 个独立向量寄存器 `C_accum[0..W-1]` 组成 2D 寄存器分块，在单个 `k` 步内发射 $W$ 条彼此毫无数据依赖的外积 FMA，不仅将寄存器加载开销摊薄 $W$ 倍，而且把流水线指令级并行（ILP）拉满。
</div>

---

## 4. 算子融合与 FlashAttention 的完整硬件-数学剖析

### 4.1 朴素 Row-wise Softmax 为何产生 $5MN + 2M$ 次读与 $3MN + 2M$ 次写？（Slide 59）

讲义 Slide 59 直接给出了 $M \times N$ 矩阵按行计算 Softmax 的精确访存计数，让我们逐 Pass 还原这组数字：

| 执行阶段（独立内核） | 数学操作 | 从 HBM 读取元素数 | 向 HBM 写入元素数 |
| :--- | :--- | :--- | :--- |
| **Pass 1：求行最大值** | $m_i = \max_j S_{ij}$ | $MN$（读 $S$） | $M$（写 $m$） |
| **Pass 2：逐元素减最大值** | $\hat{S}_{ij} = S_{ij} - m_i$ | $MN + M$（读 $S, m$） | $MN$（写 $\hat{S}$） |
| **Pass 3：逐元素指数** | $E_{ij} = \exp(\hat{S}_{ij})$ | $MN$（读 $\hat{S}$） | $MN$（写 $E$） |
| **Pass 4：行求和** | $l_i = \sum_j E_{ij}$ | $MN$（读 $E$） | $M$（写 $l$） |
| **Pass 5：逐元素归一化** | $P_{ij} = E_{ij} / l_i$ | $MN + M$（读 $E, l$） | $MN$（写 $P$） |
| **合计（Naive）** | 5 次 Kernel Launch | **$5MN + 2M$** | **$3MN + 2M$** |
| **融合实现（Fused）** | 单核驻留 SRAM/寄存器 | **$MN$** | **$MN$** |

总片外内存访问量从 $8MN + 4M$ 锐减至 $2MN$——**仅凭算子融合就砍掉了 $75\%$ 的片外流量并消除了 4 次内核启动开销**。

### 4.2 FlashAttention：在线 Softmax 精确重缩放推导与 SRAM Tiling

当输入序列长度 $N$ 极大（如 $N = 32{,}768$）时，注意力矩阵 $S = QK^T \in \mathbb{R}^{N \times N}$ 单头单层 FP16 就高达 $2\text{ GB}$，既放不进每 SM 仅 $128\text{–}228\text{ KB}$ 的片上 Shared Memory，也会瞬间打爆 HBM 容量与带宽。

#### 完整在线重缩放（Online Rescaling）数学证明（扩展 Slide 63–64）

将 $Q$ 按行切分为 $T_r = \lceil N / B_r \rceil$ 块（每块 $Q_i \in \mathbb{R}^{B_r \times d}$），将 $K, V$ 按行切分为 $T_c = \lceil N / B_c \rceil$ 块（每块 $K_j, V_j \in \mathbb{R}^{B_c \times d}$）。对固定的查询块 $Q_i$，当我们依次扫描键值块 $j = 1, 2, \dots, T_c$ 时，维护逐行历史统计量 $(m_i^{(j-1)}, l_i^{(j-1)}, O_i^{(j-1)})$，其中 $O_i^{(j-1)}$ 是仅基于前 $j-1$ 个 KV 块算出的**已归一化**精确注意力输出：

$$O_i^{(j-1)} = \operatorname{diag}\!\big(l_i^{(j-1)}\big)^{-1} \sum_{t=1}^{j-1} \exp\!\Big(S_{it} - m_i^{(j-1)}\Big) V_t$$

当第 $j$ 块 $(K_j, V_j)$ 载入片上 SRAM 后：
1. 计算局部得分块：$S_{ij} = Q_i K_j^T \in \mathbb{R}^{B_r \times B_c}$（省略缩放因子 $1/\sqrt{d}$）；
2. 计算当前块局部统计量：
   $$\tilde{m}_{ij} = \operatorname{rowmax}(S_{ij}), \qquad \tilde{P}_{ij} = \exp(S_{ij} - \tilde{m}_{ij}), \qquad \tilde{l}_{ij} = \operatorname{rowsum}(\tilde{P}_{ij})$$
3. 更新全局行最大值与全局归一化分母：
   $$m_i^{(j)} = \max\!\big(m_i^{(j-1)},\; \tilde{m}_{ij}\big)$$
   $$l_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}} l_i^{(j-1)} + e^{\tilde{m}_{ij} - m_i^{(j)}} \tilde{l}_{ij}$$
4. **推导 $O_i^{(j)}$ 的精确递推式**：
   $$\begin{aligned}
   O_i^{(j)} &= \operatorname{diag}\!\big(l_i^{(j)}\big)^{-1} \left[ \sum_{t=1}^{j-1} \exp\!\Big(S_{it} - m_i^{(j)}\Big) V_t + \exp\!\Big(S_{ij} - m_i^{(j)}\Big) V_j \right] \\
   &= \operatorname{diag}\!\big(l_i^{(j)}\big)^{-1} \left[ \operatorname{diag}\!\big(e^{m_i^{(j-1)} - m_i^{(j)}}\big) \underbrace{\sum_{t=1}^{j-1} \exp\!\Big(S_{it} - m_i^{(j-1)}\Big) V_t}_{\operatorname{diag}(l_i^{(j-1)})\, O_i^{(j-1)}} + \operatorname{diag}\!\big(e^{\tilde{m}_{ij} - m_i^{(j)}}\big) \tilde{P}_{ij} V_j \right] \\
   &= \operatorname{diag}\!\big(l_i^{(j)}\big)^{-1} \Big( \operatorname{diag}\!\big(l_i^{(j-1)} e^{m_i^{(j-1)} - m_i^{(j)}}\big)\, O_i^{(j-1)} + \operatorname{diag}\!\big(e^{\tilde{m}_{ij} - m_i^{(j)}}\big)\, \tilde{P}_{ij} V_j \Big)
   \end{aligned}$$

<div class="callout algorithm" markdown="1">
**工程进阶：FlashAttention-1（外层 $K,V$，Slide 64）vs FlashAttention-2（外层 $Q$ + 延迟除法）**
- **Slide 64 展示的是 FlashAttention-1 循环序（外层遍历 $j$、内层遍历 $i$）**：每轮 $j$ 都要从 HBM 读回并写回整个 $O_i$，产生额外的 $O$ 读写流量。
- **FlashAttention-2 调换循环序（外层并行分配 $Q_i$ 到各线程块、内层流式遍历 $K_j, V_j$）**：
  1. $Q_i$ 和输出累加器 $\tilde{O}_i$ 全程驻留在片上 SRAM/寄存器，**整个前向过程 $Q$ 只读一次、$O$ 只写一次**！
  2. 在内层循环中保持 $\tilde{O}_i$ 为**未除以 $l_i$ 的分子状态**：
     $$\tilde{O}_i^{(j)} = \operatorname{diag}\!\big(e^{m_i^{(j-1)} - m_i^{(j)}}\big)\, \tilde{O}_i^{(j-1)} + \operatorname{diag}\!\big(e^{\tilde{m}_{ij} - m_i^{(j)}}\big)\, \tilde{P}_{ij} V_j$$
     直到整个 $j$ 循环结束后再统一执行一次 $O_i = \operatorname{diag}(l_i^{(T_c)})^{-1} \tilde{O}_i^{(T_c)}$，大幅减少非矩阵乘（Non-matmul）标量除法与重缩放开销！
</div>

#### 片上 SRAM 数据流与 HBM 复杂度分析

```text
  HBM (高容量 ~80 GB, 带宽 ~3.35 TB/s)                  SM 片上 SRAM / 寄存器 (~128–228 KB, ~20 TB/s)
 ┌─────────────────────────────────────┐               ┌──────────────────────────────────────────────┐
 │ Q [N×d] ──(每块仅读 1 次)───────────┼──────────────►│ Q_i [B_r × d]  (驻留片上)                     │
 │                                     │               │       │                                      │
 │ K [N×d] ──(流式加载块 K_j)──────────┼──────────────►│ K_j [B_c × d] ──► S_ij = Q_i K_j^T [B_r×B_c] │
 │                                     │               │                         │                    │
 │ V [N×d] ──(流式加载块 V_j)──────────┼──────────────►│ V_j [B_c × d]     Online Softmax (m_i, l_i)  │
 │                                     │               │       │                 │ P_ij [B_r×B_c]     │
 │                                     │               │       └────────► 重缩放 + 累加至 O_i [B_r×d]  │
 │ O [N×d] ◄──(内循环结束仅写回 1 次)───┼───────────────┤                         (绝不落盘 S_ij/P_ij) │
 └─────────────────────────────────────┘               └──────────────────────────────────────────────┘
```

设每 SM 可用 SRAM 容量为 $M$ 个元素（如 $128\text{ KB}$ FP16 $\Rightarrow M = 65{,}536$）。片上需同时容纳 $Q_i (B_r d)$、$K_j (B_c d)$、$V_j (B_c d)$、$S_{ij}/P_{ij} (B_r B_c)$（$O_i$ 放寄存器或 SRAM），取 $B_r, B_c = \Theta(M / d)$：
- **标准 Attention 的 HBM 读写量**：$\Theta(N^2 + Nd)$（必须写出并读回 $S, P \in \mathbb{R}^{N \times N}$）。
- **FlashAttention-2 的 HBM 读写量**：$Q$ 和 $O$ 共 $2Nd$；对每个 $Q_i$ 块（共 $N/B_r$ 块）流式读取 $K, V$（$2Nd$），总 HBM 读写量为：
  $$Q_{\text{HBM}}^{\text{FA}} = 2Nd + \frac{N}{B_r} \cdot 2Nd = \Theta\!\left(\frac{N^2 d^2}{M} + Nd\right)$$
  代入典型参数 $d = 128, M = 65{,}536$（$128\text{ KB}$ FP16），因子 $d^2 / M = 16384 / 65536 = 0.25$，相比标准 Attention 至少读写 $4 N^2$（$S$ 写读 + $P$ 写读），**HBM 流量直接削减 $8\times\text{–}16\times$**，且额外显存占用从 $O(N^2)$ 骤降至 $O(N)$（仅存统计量 $m, l$）。

### 4.3 从手工融合到现代 AI 编译器栈（Slides 66–69）

随着算子组合（如 `RMSNorm + QKV Proj + RoPE`、`GEMM + SwiGLU`、带自定义 Mask 的 `FlashAttention`）呈指数级膨胀，手工维护算子库已不可持续，由此催生了现代编译与调度生态（Slide 69）：
- **图级融合编译器**：`torch.compile`（TorchDynamo 捕获 FX 图 $\rightarrow$ TorchInductor 生成 Triton/C++ 融合内核）、JAX + XLA、NVIDIA TensorRT、Apache TVM；
- **块级可编程 DSL / 模板库**：OpenAI Triton、NVIDIA CUTLASS、斯坦福 ThunderKittens（将 Shared Memory 分块、异步 TMA/cp.async 拷贝与 Tensor Core 指令封装为高抽象 Tile 原语）。

![Slide 69：现代深度学习自动调度与融合编译器栈全景——涵盖 Tensor Comprehensions、JAX/XLA、Apache TVM、Intel nGraph、NVIDIA TensorRT、PyTorch torch.compile 与 OpenAI Triton](/assets/images/dnninference_s69.png)

---

## 5. 低精度量化（Quantization）在 Roofline 上的物理机制与硬件边界

量化（Slide 70）绝不仅是“缩小模型文件体积”，它在体系结构层面以**两种截然不同的机制**改变 Roofline 性能点：

| 量化方案 | 权重位宽 $b_w$ | 激活/计算精度 | 对 Roofline 的物理影响 | 适用推理阶段与收益 |
| :--- | :--- | :--- | :--- | :--- |
| **W4A16（仅权重量化，如 AWQ / GPTQ）** | 4-bit ($0.5\text{ B}$) | FP16 计算（片上寄存器实时反量化） | **不抬高算力屋顶**，但将片外权重流量砍至 $1/4$ $\Rightarrow$ 算术强度 $I(B) \approx \frac{2B}{0.5} = 4B$ **右移 $4\times$**，临界批大小 $B^*$ 缩小至 $1/4$ | 专为 **Memory-BW Bound 的 LLM Decode** 设计：小 Batch 下直接获得接近 $3\text{–}3.8\times$ 的 Token 生成加速 |
| **W8A8 / FP8（权激双量化）** | 8-bit ($1\text{ B}$) | FP8 / INT8 Tensor Core 原生矩阵乘 | **双重增益**：流量减半（AI 右移 $2\times$）**同时**计算峰值 $P_{\text{peak}}$ 翻倍（H100 FP8 $1979$ vs FP16 $989\text{ TFLOP/s}$） | 同时加速 **Prefill（Compute-Bound）** 与 **大 Batch Decode** |
| **NVFP4 / INT4（W4A4）** | 4-bit ($0.5\text{ B}$) | FP4 Tensor Core（如 Blackwell） | 带宽流量减至 $1/4$，算力屋顶再翻倍，但对激活离群值（Outliers）敏感，需微块缩放（Microscaling） | 超大规模集群推理与极低延迟部署 |

### 为何最终走向专用 AI 硬件？（Slides 72–75 衔接 Lecture 10）

即使软件栈已经做到极致的隐式 GEMM、寄存器外积、FlashAttention 与 4-bit 量化，通用 GPU 仍存在无法通过软件消除的硅片面积与能效损耗（Slide 74）：取指译码器、乱序/分支掩码逻辑、大容量通用寄存器堆与通用缓存标签阵列占用了大量晶体管和动态功耗。因此，下一讲将揭开 **Google TPU、Apple Neural Engine、AWS Trainium、Cerebras WSE 等专用 AI 加速器**的架构秘密——用脉动阵列与软件显式管理的片上 SRAM，把几乎全部硅片预算倾注到矩阵乘加与数据流本身。

![Slide 75：下一讲硬件专用化预告——Google TPU v3、GraphCore IPU、Apple Neural Engine、Intel DLIA、Cerebras 晶圆级引擎、SambaNova SN10 与 NVIDIA Ampere Tensor Core GPU](/assets/images/dnninference_s75.png)

---

## 6. 深度推导与自测实战题（Worked Exercises）

{% details 练习 1（Slide 57 课堂原题）：手写融合 `Conv + Scale/Bias + 2×2 Max Pool` 内核并计算 DRAM 流量削减 %}

**题目**：给定 Slide 57 的步长 1 卷积与 `Scale/Bias` 融合代码（输入 $N \times H \times W \times C$，滤波器 $K \times R \times S \times C$，假设 $H, W$ 为偶数）。
1. 请通过对空间循环 `j, i` 分块，将紧随其后的 $2 \times 2$（步长 2）Max Pooling 融合进同一个循环中，写出 C/C++ 实现代码；
2. 取典型尺寸 $N=32, H=W=256, C=K=128$（FP32，单元素 4 字节，类似 Slide 49/56），定量对比**未融合三内核**与**全融合单内核**的片外 DRAM 激活总流量（忽略权重体积）。

**解答**：

**1. $2 \times 2$ 空间分块融合代码**：
将外层 `j, i` 改为遍历池化后的输出坐标 `pj`（范围 `0..H/2-1`）与 `pi`（范围 `0..W/2-1`），并在寄存器内连续计算对应的 $2 \times 2$ 卷积子块，直接维护局部最大值 `pool_max`：

```c
// 输出尺寸缩小为 1/4: [N][H/2][W/2][K]
for (int img = 0; img < IMAGE_BATCH_SIZE; img++)
  for (int pj = 0; pj < INPUT_HEIGHT / 2; pj++)
    for (int pi = 0; pi < INPUT_WIDTH / 2; pi++)
      for (int f = 0; f < LAYER_NUM_FILTERS; f++) {
        float pool_max = -FLT_MAX;
        // 在寄存器内就地计算 2×2 空间块
        for (int dj = 0; dj < 2; dj++) {
          for (int di = 0; di < 2; di++) {
            int j = pj * 2 + dj;
            int i = pi * 2 + di;
            float tmp = 0.0f;
            for (int kk = 0; kk < INPUT_DEPTH; kk++)
              for (int jj = 0; jj < LAYER_FILTER_Y; jj++)
                for (int ii = 0; ii < LAYER_FILTER_X; ii++)
                  tmp += layer_weights[f][jj][ii][kk] *
                         input[img][j + jj][i + ii][kk];
            float val = tmp * scale[f] + bias[f];
            if (val > pool_max) pool_max = val;
          }
        }
        output[img][pj][pi][f] = pool_max; // 仅写回 1/4 尺寸的输出！
      }
```
（注：由于 $2 \times 2$ 像素共享大量重叠的输入邻域，在 $2 \times 2$ 循环内输入激活具有极佳的 L1 缓存时间局部性。）

**2. 片外 DRAM 激活流量定量对比**：
- 原始输入张量体积：$32 \times 256 \times 256 \times 128 \times 4\text{ B} = 1{,}073{,}741{,}824\text{ B} = \mathbf{1.0\text{ GB}}$。
- 池化后输出张量体积：$1.0\text{ GB} / 4 = \mathbf{0.25\text{ GB}}$。
- **未融合三内核**：
  - `Conv`：读 $1.0\text{ GB}$ + 写 $1.0\text{ GB}$ = $2.0\text{ GB}$；
  - `Scale/Bias`：读 $1.0\text{ GB}$ + 写 $1.0\text{ GB}$ = $2.0\text{ GB}$；
  - `MaxPool`：读 $1.0\text{ GB}$ + 写 $0.25\text{ GB}$ = $1.25\text{ GB}$；
  - **总激活流量 = $5.25\text{ GB}$**。
- **全融合单内核**：
  - 仅读输入 $1.0\text{ GB}$ + 写最终池化输出 $0.25\text{ GB}$；
  - **总激活流量 = $1.25\text{ GB}$**。
- **结论**：算子融合直接将激活的片外内存流量降低了 **$5.25 / 1.25 = 4.2\times$**，且完全省去了 $2\text{ GB}$ 的中间显存缓冲分配！

{% enddetails %}

{% details 练习 2（LLM 系统实战）：在 NVIDIA H100 上部署 Llama-3 8B 的 Decode Roofline 临界批大小与 KV Cache 容量约束 %}

**题目**：在单张 **NVIDIA H100 SXM5 80GB** GPU（BF16 峰值算力 $989\text{ TFLOP/s}$，HBM3 带宽 $3.35\text{ TB/s}$）上部署 **Llama-3 8B**（约 $8 \times 10^9$ 参数，$L=32$ 层，$n_q=32$，$n_{\text{kv}}=8$，$d_h=128$）。假设服务序列长度为 $S = 8{,}192$ tokens，且预留 $4\text{ GB}$ 显存给框架运行时与激活缓冲。
1. 当模型权重与 KV Cache 均采用 **BF16（$2\text{ B}$）** 时：
   - （a）线性投影层达到算力受限区所需的临界批大小 $B^*$ 是多少？
   - （b）80 GB 显存最多支持多大的批大小 $B_{\max}$？此时线性层处于算力受限还是带宽受限？
   - （c）在 $B = 64$ 时，估算生成 1 个 Decode Step（全批输出 64 个 Token）读取权重与读取 KV Cache 各自的 HBM 耗时及吞吐（tokens/s）。
2. 若同时启用 **W4A16 权重量化**（$b_w = 0.5\text{ B}$）与 **FP8 KV Cache**（$b_{\text{kv}} = 1\text{ B}$），重新计算 $B^*$、$B_{\max}$ 以及 $B=64$ 时的延迟收益。

**解答**：

**1. 全 BF16 配置（$b_w = 2, b_{\text{kv}} = 2$）**：
- **(a) 临界批大小 $B^*$**：
  H100 BF16 脊点 $I_{\text{ridge}} = \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295.2\text{ FLOPs/Byte}$。
  线性层算术强度 $I(B) \approx \frac{2B}{b_w} = B$，故需：
  $$B^* \approx \mathbf{296}$$
- **(b) 显存容量上限 $B_{\max}$**：
  - 静态权重占用：$8 \times 10^9 \times 2\text{ B} = 16\text{ GB}$。
  - 可用于 KV Cache 的剩余显存：$80 - 16 - 4 = 60\text{ GB}$。
  - 单请求（$S = 8{,}192$）KV Cache 大小：
    $$2 \times 32 \times 8192 \times 8 \times 128 \times 2\text{ B} = 1{,}073{,}741{,}824\text{ B} = \mathbf{1.0\text{ GB / 请求}}$$
  - 因此最大并发批大小 $B_{\max} = \lfloor 60 / 1.0 \rfloor = \mathbf{60}$。
  - 由于 $B_{\max} = 60 \ll B^* = 296$，**即便把 80 GB 显存全部塞满 KV Cache，线性层依然深陷内存带宽受限区！**
- **(c) 带宽受限时间估算（取允许的上限近似 $B = 60$；若在 $S$ 略小允许 $B=64$ 下同理）**：
  以 $B = 60$ 为例（每步读取权重 $16\text{ GB}$ + 读取 KV Cache $60 \times 1.0 = 60\text{ GB}$，合计 $76\text{ GB}$）：
  - 权重加载时间：$t_W = \frac{16\text{ GB}}{3350\text{ GB/s}} \approx 4.78\text{ ms}$；
  - KV Cache 加载时间：$t_{\text{KV}} = \frac{60\text{ GB}}{3350\text{ GB/s}} \approx 17.91\text{ ms}$；
  - 单步总延迟（带宽下界）：$t_{\text{step}} \approx 22.69\text{ ms}$，系统总输出吞吐 $\approx \frac{60}{0.02269} \approx \mathbf{2{,}644\text{ tokens/s}}$。注意此时 **KV Cache 带宽已占总耗时的 $79\%$**！

**2. 启用 W4A16 权重 + FP8 KV Cache（$b_w = 0.5, b_{\text{kv}} = 1$）**：
- **新临界批大小 $B^*$**：
  $I(B) \approx \frac{2B}{0.5} = 4B \ge 295.2 \implies B^* \approx \mathbf{74}$（门槛骤降 $4\times$！）。
- **新显存容量上限 $B_{\max}$**：
  - 权重占用降至 $8\text{ B} \times 0.5\text{ B} = 4\text{ GB}$；
  - 剩余可用 KV 显存：$80 - 4 - 4 = 72\text{ GB}$；
  - 单请求 FP8 KV 体积降至 $0.5\text{ GB}$；
  - $B_{\max} = \lfloor 72 / 0.5 \rfloor = \mathbf{144} > B^* = 74$！**系统终于能够跨越 Roofline 脊点，让线性层进入算力受限区！**
- **$B = 64$ 时的延迟对比**：
  - 权重加载：$4\text{ GB} / 3350\text{ GB/s} \approx 1.19\text{ ms}$；
  - KV Cache 加载：$64 \times 0.5 = 32\text{ GB} / 3350\text{ GB/s} \approx 9.55\text{ ms}$；
  - 单步总延迟降至 $\approx 10.74\text{ ms}$，吞吐跃升至 $\frac{64}{0.01074} \approx \mathbf{5{,}959\text{ tokens/s}}$（超过 **$2.25\times$ 吞吐提升**，且单用户生成速度翻倍以上）。

{% enddetails %}

{% details 练习 3（FlashAttention 数值追踪与片上分块设计）：Online Softmax 精确性验证与 SRAM Tile 约束 %}

**题目**：
1. 设某查询向量与 4 个 Key 向量的点积得分行向量为 $x = [2, 4, 1, 5]$，对应的值标量向量为 $V = [10, 20, 30, 40]^T$。请将其拆分为两块 $x^{(1)} = [2, 4],\; V^{(1)} = [10, 20]^T$ 与 $x^{(2)} = [1, 5],\; V^{(2)} = [30, 40]^T$，严格按照 **Slide 63–64 的 Online Softmax 重缩放递推式**逐步计算输出 $O^{(1)}, O^{(2)}$，并验证 $O^{(2)}$ 与一次性全局 Softmax 结果完全一致。
2. 若某 GPU 单个 SM 可供 FlashAttention 使用的片上 Shared Memory 为 $128\text{ KB}$，头维度 $d = 128$，采用 FP16 存储（$2\text{ B}$）。假设 SRAM 中需同时驻留 $Q_i (B_r \times d)$、$K_j (B_c \times d)$、$V_j (B_c \times d)$ 以及 $S_{ij} (B_r \times B_c)$（$O_i$ 放于寄存器累加），且取 $B_r = B_c = B$，求满足容量的最大 2 的幂次分块大小 $B$。

**解答**：

**1. Online Softmax 逐块数值追踪**：
- **第 1 块（$x^{(1)} = [2, 4],\; V^{(1)} = [10, 20]^T$）**：
  - $m^{(1)} = \max(2, 4) = 4$
  - $\tilde{P}^{(1)} = [e^{2-4}, e^{4-4}] = [e^{-2}, 1]$
  - $l^{(1)} = e^{-2} + 1$
  - 归一化输出：$O^{(1)} = \dfrac{10 e^{-2} + 20 \cdot 1}{e^{-2} + 1}$
- **第 2 块（$x^{(2)} = [1, 5],\; V^{(2)} = [30, 40]^T$）**：
  - 局部统计量：$\tilde{m}_2 = \max(1, 5) = 5$，$\tilde{P}_2 = [e^{1-5}, e^{5-5}] = [e^{-4}, 1]$，$\tilde{l}_2 = e^{-4} + 1$
  - 更新全局最大值：$m^{(2)} = \max(m^{(1)}, \tilde{m}_2) = \max(4, 5) = 5$
  - 更新全局分母：
    $$l^{(2)} = e^{4 - 5} l^{(1)} + e^{5 - 5} \tilde{l}_2 = e^{-1}(e^{-2} + 1) + 1 \cdot (e^{-4} + 1) = e^{-3} + e^{-1} + e^{-4} + 1$$
  - 重缩放并合并输出：
    $$\begin{aligned}
    O^{(2)} &= \frac{1}{l^{(2)}} \Big( l^{(1)} e^{4-5} O^{(1)} + e^{5-5} \tilde{P}_2 V^{(2)} \Big) \\
    &= \frac{1}{l^{(2)}} \Big( e^{-1}(10 e^{-2} + 20) + 1 \cdot (30 e^{-4} + 40) \Big) \\
    &= \frac{10 e^{-3} + 20 e^{-1} + 30 e^{-4} + 40}{e^{-3} + e^{-1} + e^{-4} + 1}
    \end{aligned}$$
- **全局 Softmax 对照**：
  全局 $m = 5$，各权重分子为 $[e^{2-5}, e^{4-5}, e^{1-5}, e^{5-5}] = [e^{-3}, e^{-1}, e^{-4}, 1]$，与 $V = [10, 20, 30, 40]^T$ 点积并除以分母之和，得到**完全相同的精确结果**（约 $32.264$），零近似误差！

**2. 片上 SRAM Tile 容量约束计算**：
总 SRAM 字节需求为：
$$\text{Bytes}_{\text{SRAM}} = 2 \cdot \big(B \cdot d + B \cdot d + B \cdot d + B^2\big) = 2 \cdot (3 B d + B^2) \le 128 \times 1024 = 131{,}072\text{ B}$$
代入 $d = 128$：
$$B^2 + 384 B \le 65{,}536$$
逐一代入 2 的幂次检验：
- 取 $B = 128$：$128^2 + 384 \times 128 = 16{,}384 + 49{,}152 = \mathbf{65{,}536}$ 元素 $= 131{,}072\text{ B} = 128\text{ KB}$（恰好卡满单缓冲容量！）；
- 若进一步采用 **Slide 4 的双缓冲（Double Buffering）** 以重叠下一块 $K_{j+1}, V_{j+1}$ 的异步加载（额外需 $2 B d$ 元素），则约束变为 $B^2 + 5 B d \le 65{,}536$，此时 $B = 128$ 需 $81{,}920$ 元素（超出上限），需降为 **$B = 64$**（占用 $45{,}056$ 元素 $\approx 88\text{ KB}$，轻松装入并留足双缓冲余量）。这也直观印证了 Slide 4 与 Slide 10 的核心权衡：**双缓冲隐藏延迟必须以缩小片上 Tile 尺寸（或增加片上存储预算）为代价**。

{% enddetails %}
