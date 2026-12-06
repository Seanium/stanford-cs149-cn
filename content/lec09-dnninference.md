本讲聚焦 **Stanford CS149（Fall 2025）Lecture 9：深度神经网络的高效推理与求值（Efficiently Evaluating DNNs）**。在现代 AI 系统中，同一类基础线性代数与张量算子（全连接、卷积与自注意力）需要横跨云端 GPU 与端侧嵌入式芯片高效运行。本讲从硬件屋顶线（Roofline）与双缓冲流水线出发，系统剖析卷积神经网络（CNN）与 Transformer 的底层计算图与访存模式，深入对比显式/隐式 GEMM、多级分块（Blocking）与 SIMD 向量化、算子融合（含 Softmax 与 FlashAttention 在线归约）、编译器自动调度以及低比特量化等核心软件优化方法，并为下一讲的专用 AI 硬件加速器奠定理论基础。

---

## 1. 现代 AI 推理的极致效率挑战（Slides 1–2）

现代深度学习推理面临一个高度二维发散的“极致效率挑战（Extreme Efficiency Challenge）”：

1. **高度多样化的 AI 模型拓扑与规模**：既有序列到序列的 **Transformer**（包含 Multi-Head Attention、Feed-Forward、Add & Norm 与残差连接），也有多分支深度卷积网络 **GoogLeNet / Inception**（由 `7×7` 卷积、`MaxPool`、`LocalRespNorm`、多尺度 `1×1 / 3×3 / 5×5` 并行分支与 `DepthConcat` 组成，并带 `softmax0 / softmax1 / softmax2` 辅助分类头）、编解码对称结构的 **卷积-反卷积分割网络（Conv / Deconv）**、混合残差模块 **Inception-ResNet-A**（`35×35` 网格，结合多路 `1×1`、`3×3` 卷积与线性投影残差相加），以及面向移动端极致裁剪的 **MobileNet**（大量使用深度可分离卷积 `Conv dw` 与 `1×1` 逐点卷积）。
2. **高度异构的目标硬件平台**：同一模型生态必须部署在算力、片上缓存容量与功耗预算相差数个数量级的设备上——从微控制器/嵌入式模组、智能手表、智能摄像头、智能手机 SoC（如 Qualcomm Snapdragon 888），到桌面级多核 CPU（Intel Core i7）与独立桌面/数据中心 GPU（如 NVIDIA RTX 3090 / A100）。

![Slide 2：深度神经网络推理面临的“极致效率挑战”——左侧展示了 Transformer、GoogLeNet、编解码分割网络、Inception-ResNet-A 与 MobileNet 等多样化拓扑结构；右侧展示了从嵌入式开发板、智能手表、摄像头、手机 SoC 到桌面 CPU 与独立 GPU 的多元异构目标硬件](/assets/images/dnninference_s02.png)

---

## 2. 核心性能法则回顾：流水线、Roofline 与循环融合（Slides 3–11）

在切入神经网络算子之前，先回顾并行计算与计算机体系结构中最关键的几条第一性原理——正如本讲核心论断所指出：**掌握这些原理，就几乎掌握了现代 AI 软件侧性能优化的全部本质。**

### 2.1 用流水线隐藏访存延迟与双缓冲代价（Slides 4–5）

为了避免处理器在等待片外内存数据搬运时陷入空转，高性能算子普遍采用**流水线（Pipelining）**机制，使**数据加载（Load）**、**算术计算（Arithmetic Operations）**与**结果写回（Store）**在时间轴上重叠执行：

- **情形 A（计算受限，Compute-bound，Slide 4）**：当单次数据块上的算术运算耗时严格大于对应的数据加载与写回耗时时，数据传输被完全隐藏在计算周期背后，程序整体吞吐受限于处理器的算术吞吐峰值。
- **情形 B（带宽受限，Bandwidth-bound，Slide 5）**：当数据加载与写回的耗时超过算术运算耗时，计算单元周期性地等待下一批数据就绪，程序整体吞吐受限于存储系统的有效带宽。
- **重叠通信与计算的片上存储代价——双缓冲（Double Buffering）**：为了让“当前正在计算的数据块”与“正在从片外加载的下一块数据（或正在写回的上一块结果）”同时驻留片上 SRAM / 寄存器，片上缓冲区的容量需求必须翻倍（至少 $2\times$ 缓冲区空间）。

### 2.2 Roofline 屋顶线模型与硬件演进趋势（Slides 6–8）

**Roofline 曲线**以对数坐标展示程序性能上限：横轴为程序的**算术强度（Arithmetic Intensity，单位 $\text{Ops/Byte}$ 或 $\text{Ops/BW}$，刻度如 $1/4, 1/2, 1, 2, 4, 8, 16, \dots$）**，纵轴为实际可达到的**计算吞吐（Throughput，单位 $\text{Ops/sec}$）**。曲线由两段折线构成：

- **左侧斜坡（BW-bound 带宽受限区）**：吞吐随算术强度线性增长，受限于 $\text{AI} \times \text{Peak Bandwidth}$。
- **右侧水平平台（Compute-bound 计算受限区）**：当算术强度超过拐点（脊点，Ridge Point）后，吞吐触及硬件峰值算力 $\text{Peak Compute}$。

对比两类硬件升级对 Roofline 曲线的影响（Slides 7–8）：

1. **仅提升峰值算力、保持内存系统不变（Slide 7）**：水平屋顶向上平移，而左侧斜坡保持不变，导致拐点显著**右移**。这意味着更多原本处于计算受限区的程序会落入带宽受限区——**硬件算力越快，程序越容易变成带宽受限**。
2. **同时提升内存带宽与峰值算力（Slide 8）**：左侧斜坡整体向左上方平移，水平屋顶同步上移，才能让中低算术强度的工作负载真正享受算力提升带来的加速。

### 2.3 循环融合（Loop Fusion）提升算术强度（Slide 9）

考虑计算向量表达式 $E = D + ((A + B) \times C)$ 的两种实现：

```c
// Program 1：未融合（3 个独立循环，产生临时数组 tmp1、tmp2）
void add(int n, float* A, float* B, float* C) {
    for (int i = 0; i < n; i++)
        C[i] = A[i] + B[i];
}
void mul(int n, float* A, float* B, float* C) {
    for (int i = 0; i < n; i++)
        C[i] = A[i] * B[i];
}

float *A, *B, *C, *D, *E, *tmp1, *tmp2;
// 假设数组已在主存分配
// compute E = D + ((A + B) * C)
add(n, A, B, tmp1);   // 每次算术运算：2 次加载 + 1 次存储（AI = 1/3）
mul(n, tmp1, C, tmp2); // 每次算术运算：2 次加载 + 1 次存储（AI = 1/3）
add(n, tmp2, D, E);   // 每次算术运算：2 次加载 + 1 次存储（AI = 1/3）
// 整体算术强度 = 3 ops / 9 mem accesses = 1/3
```

```c
// Program 2：循环融合（Loop Fusion，消除中间结果的片外访存）
void fused(int n, float* A, float* B, float* C, float* D, float* E) {
    for (int i = 0; i < n; i++)
        E[i] = D[i] + (A[i] + B[i]) * C[i];
}
// compute E = D + (A + B) * C
fused(n, A, B, C, D, E);
// 每 3 次算术运算：4 次加载 + 1 次存储（整体 AI = 3/5）
```

通过将三个独立循环融合为单个循环（Loop Fusion），中间结果 `tmp1` 和 `tmp2` 仅存在于处理器寄存器中，不再写回主存再读回，算术强度从 $1/3$ 跃升至 $3/5$（提升了 $1.8\times$）。

### 2.4 现代 AI 软件性能优化的四大核心原则（Slides 10–11）

1. 当通信与计算通过流水线重叠（隐藏访存延迟）后，**机器硬件能力**（峰值算力与访存带宽）和**程序的算术强度**共同决定吞吐是带宽受限还是计算受限。
2. 重叠通信与计算需要付出**片上存储容量代价（Footprint）**，因为正在被处理的数据块和正在传输的数据块必须同时驻留片上。
3. 提升硬件算术吞吐（“更快的计算硬件”）会使程序**更容易陷入带宽受限**。
4. 提升程序的算术强度（“软件算法与调度重构”）会使程序**更可能进入计算受限区**，从而真正榨干芯片算力。

> **补充注记（Slide 11）**：除上述软件侧核心原则外，下一讲硬件专用化视角还会补齐另外两大物理约束：（1）数据搬运消耗的**能耗**远高于算术计算本身；（2）芯片上用于片上存储（SRAM/缓冲区）的硅片面积与晶体管资源无法用于部署算术计算单元，因此必须在满足数据复用的前提下**尽可能最小化缓冲区占用**。

---

## 3. 卷积神经网络（CNN）的计算本质速览（Slides 12–23）

### 3.1 从算术电路到基本神经元与全连接层（Slides 13–16）

从底层计算视角看，深度神经网络没有任何神秘之处——**它本质上就是一个由乘加与非线性节点构成的有向无环算术电路（Circuit）**，例如 Slide 13 给出的表达式树：

$$\max\Big(\max\big(0, (a \cdot b) + (c \cdot d)\big) + (e \cdot f) + (g \cdot h),\; i \cdot j\Big)$$

网络的基本单元（神经元，Unit / Neuron）接收 $n$ 个输入 $x_0, \dots, x_{n-1}$，由 $n+1$ 个可学习参数（权重 $w_0, \dots, w_{n-1}$ 与偏置 $b$）刻画：

$$y = f\!\left(\sum_{i} x_i w_i + b\right)$$

常见的非线性激活函数 $f(\cdot)$ 包括：
- **修正线性单元（ReLU）**：$f(x) = \max(0, x)$；
- **Sigmoid（用于二分类概率解释）**：$f(x) = \dfrac{1}{1 + e^{-x}}$。

按照层间连接拓扑，神经网络层主要分为两类（Slide 15）：
- **全连接层（Fully Connected Layer）**：当前层的每一个输出神经元都与上一层的全部输入节点相连。
- **稀疏/局部连接层（Sparsely / Locally Connected Layer）**：每个输出单元仅接收局部邻域（例如 3 个相邻输入节点）的输入。

全连接层的前向计算在数学上等价于一个**矩阵-向量乘法（GEMV）**加上偏置并逐元素应用激活函数 $f(\cdot)$（Slide 16）：

$$\mathbf{y} = f\!\left(
\begin{bmatrix}
w_{00} & w_{01} & w_{02} \\
w_{10} & w_{11} & w_{12} \\
w_{20} & w_{21} & w_{22} \\
w_{30} & w_{31} & w_{32}
\end{bmatrix}
\begin{bmatrix}
x_0 \\
x_1 \\
x_2
\end{bmatrix}
+
\begin{bmatrix}
b_0 \\
b_1 \\
b_2 \\
b_3
\end{bmatrix}
\right)$$

### 3.2 2D 图像卷积、参数共享与特征响应（Slides 17–23）

考虑以下对 $1024 \times 1024$ 图像执行的 2D 卷积 C 代码（Slide 17）：

```c
int WIDTH = 1024;
int HEIGHT = 1024;
float input[(WIDTH + 2) * (HEIGHT + 2)];
float output[WIDTH * HEIGHT];
float weights[] = {1.f/9, 1.f/9, 1.f/9,
                   1.f/9, 1.f/9, 1.f/9,
                   1.f/9, 1.f/9, 1.f/9};

for (int j = 0; j < HEIGHT; j++) {
    for (int i = 0; i < WIDTH; i++) {
        float tmp = 0.f;
        for (int jj = 0; jj < 3; jj++)
            for (int ii = 0; ii < 3; ii++)
                tmp += input[(j + jj) * (WIDTH + 2) + (i + ii)] * weights[jj * 3 + ii];
        output[j * WIDTH + i] = tmp;
    }
}
```

这段代码对每个像素取其周围 $3 \times 3$ 邻域的等权平均，执行的正是一个 **$3 \times 3$ 均值模糊（Box Blur）**。

![Slide 18：上述 2D 卷积代码执行的 3×3 均值模糊效果对比（上方为原图与输出图，下方为局部放大视图，直观展示空间邻域加权求和的平滑效应）](/assets/images/dnninference_s18.png)

由此可以精准定义**卷积层（Convolutional Layer，Slide 19）**：它不仅是**局部连接**的，而且该层所有空间位置的输出单元**共享完全相同的参数（同一组权重与同一个偏置）**。

更换不同的 $3 \times 3$ 卷积核权重，卷积核即可充当不同的**局部模式检测器（Pattern Detector）**，输出像素的幅值则代表滤波器对该空间邻域的**响应（Response）**。例如经典的水平与垂直 Sobel 梯度检测算子（Slide 20）：

$$G_{\text{horiz}} = \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix}, \qquad
G_{\text{vert}} = \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix}$$

实际 CNN 会同时对输入张量施加**多个独立滤波器**，并逐层堆叠非线性激活与空间下采样（Slides 21–23）：

- **多通道多滤波器卷积（Slides 21–22）**：以经典视觉网络首层为例，输入为 $W \times H \times 3$ 的 RGB 图像，施加 $96$ 个 $11 \times 11 \times 3$ 的 3D 滤波器，得到 $96$ 张归一化特征响应图；一般地，对单通道 $W \times H$ 输入施加 `num_filters` 组 $3 \times 3$ 权重，输出形状为 $W \times H \times \text{num\_filters}$。
- **典型 CNN 堆叠流水线（Slide 23）**：`Conv`（提取特征响应，$W \times H \times K$） $\rightarrow$ `ReLU`（逐元素非线性，$W \times H \times K$） $\rightarrow$ `Pool`（例如 $2 \times 2$ Max Pooling，降采样至 $W/2 \times H/2 \times K$，显著缩减空间数据量） $\rightarrow$ 下一级 `Conv`。

---

## 4. 卷积层与密集矩阵乘法（GEMM）的高效实现（Slides 24–54）

### 4.1 批处理卷积的直接 7 层循环实现（Slides 25, 50）

对一批（Batch）多通道输入激活执行步长为 1 的卷积，其直接实现是一个 **7 重嵌套循环**：

```c
float input[IMAGE_BATCH_SIZE][INPUT_HEIGHT][INPUT_WIDTH][INPUT_DEPTH];          // 输入激活
float output[IMAGE_BATCH_SIZE][INPUT_HEIGHT][INPUT_WIDTH][LAYER_NUM_FILTERS];   // 输出激活
float layer_weights[LAYER_NUM_FILTERS][LAYER_CONVY][LAYER_CONVX][INPUT_DEPTH];
float layer_biases[LAYER_NUM_FILTERS];

// 假设卷积步长 stride = 1（注：原幻灯片代码此处下标笔误为 LAYER_NUM_FILTERS 与 ii+，实际应为 f 与 ii++）
for (int img = 0; img < IMAGE_BATCH_SIZE; img++)                // 遍历 batch 中每张图像
    for (int j = 0; j < INPUT_HEIGHT; j++)
        for (int i = 0; i < INPUT_WIDTH; i++)                   // 遍历所有输出空间像素
            for (int f = 0; f < LAYER_NUM_FILTERS; f++) {       // 遍历所有输出通道/滤波器
                float tmp = layer_biases[f];
                for (int kk = 0; kk < INPUT_DEPTH; kk++)        // 累加所有输入通道的滤波响应
                    for (int jj = 0; jj < LAYER_FILTER_Y; jj++) // 空间卷积高度维度 (Y)
                        for (int ii = 0; ii < LAYER_FILTER_X; ii++) // 空间卷积宽度维度 (X)
                            tmp += layer_weights[f][jj][ii][kk] * input[img][j + jj][i + ii][kk];
                output[img][j][i][f] = tmp;
            }
```

这个 7 重循环蕴含极高的**数据复用潜力**：同一组滤波器权重在整幅图像的所有 $(j, i)$ 像素及整个 Batch 上被反复使用；同一个输入激活值又会被所有 $K$ 个滤波器以及空间上重叠的卷积窗口多次读取。

### 4.2 将卷积归约为显式 GEMM（`im2col`）与矩阵乘法的普适性（Slides 26–33）

为了直接复用高度调优的现成 BLAS 矩阵乘法库，可以将卷积展开为**显式矩阵乘法（Explicit GEMM，又称 `im2col`）**：

1. **单通道单滤波器（Slide 26）**：对经过零填充（0-pad）的 $W \times H$ 输入图像，把每个输出像素对应的 $3 \times 3$ 感受野展平为一行，构造出一个 $(W \cdot H) \times 9$ 的输入矩阵，再右乘 $9 \times 1$ 的权重列向量 $[w_0, w_1, \dots, w_8]^T$，转化为一次矩阵-向量乘（GEMV）。
2. **单通道多滤波器（Slide 27）**：将 $K$ 个滤波器的权重并排排列为 $9 \times K$ 矩阵，与 $(W \cdot H) \times 9$ 输入矩阵相乘，得到 $(W \cdot H) \times K$ 输出，转化为密集矩阵-矩阵乘（GEMM）。
3. **多通道多滤波器（Slide 28）**：对 $C$ 个输入通道分别展开 $9$ 列并水平拼接为 $(W \cdot H) \times (9C)$ 矩阵，右乘 $(9C) \times K$ 权重矩阵。点积过程自动完成对所有输入通道响应的求和，严格等价于在 $(W \times H \times C)$ 输入上执行 $(3 \times 3 \times C)$ 卷积。
4. **一般批处理形式（Slide 29，NVIDIA 符号约定）**：设批大小为 $N$，输出空间尺寸为 $P \times Q$，卷积核空间尺寸为 $R \times S$，输入通道数为 $C$，滤波器（输出通道）数为 $K$，则整个卷积层映射为：
   $$A_{(N \cdot P \cdot Q) \times (R \cdot S \cdot C)} \times B_{(R \cdot S \cdot C) \times K} = C_{(N \cdot P \cdot Q) \times K}$$

**GEMM 对现代 AI 的核心地位（Slides 30–32）**：不仅全连接层（批处理后）与卷积层可归约为密集矩阵乘法，现代 **Transformer 架构**（输入 Token 序列、输出 Token 序列）中的核心 **Attention 模块**（以及 Q/K/V/O 投影与前馈网络 FFN）同样以 GEMM 为计算心脏。因此，**密集矩阵-矩阵乘法（GEMM）是支撑全连接层、卷积层与 Transformer 注意力块的统一基础原语**。

**显式 GEMM 的代价（Slides 26, 33）**：若使用“开箱即用”的通用 GEMM 库，必须在内存中显式物化（Materialize）展开后的卷积输入矩阵。对于空间支持为 $R \times S$ 的滤波器，这会带来 **$O(R \cdot S)$ 倍的额外片外存储开销**，并使从激活张量读取并构造卷积矩阵的 **DRAM 访存流量放大 $R \times S$ 倍**。

### 4.3 密集矩阵乘法优化：多级分块（Blocking）与三种 SIMD 向量化策略（Slides 34–39）

考虑基础密集矩阵乘法 $C_{M \times N} \mathrel{+}= A_{M \times K} \times B_{K \times N}$：

```c
// 朴素实现（Slide 34）：缺少对 A、B 的时间局部性利用，算术强度低
float A[M][K], B[K][N], C[M][N];
#pragma omp parallel for
for (int j = 0; j < M; j++)
    for (int i = 0; i < N; i++)
        for (int k = 0; k < K; k++)
            C[j][i] += A[j][k] * B[k][i];
```

#### 单级与多级缓存分块（Slides 35–36）

通过**分块（Blocking / Tiling）**，让 $A$、$B$、$C$ 的小块同时驻留在缓存中，在块内完成尽可能多的乘加累加，大幅提升缓存级的算术强度：

```c
// 单级分块（Slide 35）
#pragma omp parallel for
for (int jblock = 0; jblock < M; jblock += BLOCKSIZE_J)
    for (int iblock = 0; iblock < N; iblock += BLOCKSIZE_I)
        for (int kblock = 0; kblock < K; kblock += BLOCKSIZE_K)
            for (int j = 0; j < BLOCKSIZE_J; j++)
                for (int i = 0; i < BLOCKSIZE_I; i++)
                    for (int k = 0; k < BLOCKSIZE_K; k++)
                        C[jblock + j][iblock + i] +=
                            A[jblock + j][kblock + k] * B[kblock + k][iblock + i];
```

> **课堂自检（Slide 35）**：`BLOCKSIZE` 是否越大越好？为什么？
> **要点**：在块工作集仍能完整装入目标缓存的前提下，块越大则块内复用率越高（算术强度 $\propto B$）；但一旦超过缓存容量，就会引发容量缺失与缓存抖动（Thrashing），导致性能断崖式下跌；此外过大的块也会减少外层可并行任务数，引发多核负载均衡问题。

现代高性能 GEMM 会进一步采用**层次化分块（Hierarchical Blocking，Slide 36）**：外层针对 L2 缓存分块（`L2_BLOCKSIZE`），中层针对 L1 缓存分块（`L1_BLOCKSIZE`），最内层则针对**寄存器局部性（Register Blocking）**进行分块，从而在存储层级的每一级都最大化算术强度。

#### 块内 SIMD 向量化的三种方案对比（Slides 37–39）

**方案 1：向量化 `i` 循环（Slide 37）**

```c
for (int j = 0; j < BLOCKSIZE_J; j++) {
    for (int i = 0; i < BLOCKSIZE_I; i += SIMD_WIDTH) {
        simd_vec C_accum = vec_load(&C[jblock + j][iblock + i]);
        for (int k = 0; k < BLOCKSIZE_K; k++) {
            // 将 A 的单个标量广播（splat）到向量寄存器
            simd_vec A_val = splat(&A[jblock + j][kblock + k]);
            simd_muladd(A_val, vec_load(&B[kblock + k][iblock + i]), C_accum);
        }
        vec_store(&C[jblock + j][iblock + i], C_accum);
    }
}
```
- **优点**：沿 `i` 方向连续读取 `B` 的行元素，显著改善对 `B` 的空间局部性。
- **缺点**：工作集增大了 `SIMD_WIDTH` 倍，且在 `k` 循环中仍以较大行跨度（Stride）遍历 `B`；若 `i` 维度本身很小，则向量通道利用率低下。

**方案 2：预转置 `B` 块并向量化最内层 `k` 循环（Slide 38）**

```c
// 先将 B 的子块拷贝并转置到临时缓冲区 Btrans
for (int j = 0; j < BLOCKSIZE_J; j++)
    for (int i = 0; i < BLOCKSIZE_I; i++) {
        float C_scalar = C[jblock + j][iblock + i];
        // C_scalar += dot(A 的行, Btrans 的行)
        for (int k = 0; k < BLOCKSIZE_K; k += SIMD_WIDTH) {
            C_scalar += simd_dot(vec_load(&A[jblock + j][kblock + k]),
                                 vec_load(&Btrans[iblock + i][kblock + k]));
        }
        C[jblock + j][iblock + i] = C_scalar;
    }
```
- **适用场景**：当矩阵的 `i`（输出列 $N$）维度很小时，方案 1 无法填满 SIMD 宽度；预转置 `B` 后，最内层 `k` 循环变成两个连续向量的点积，规避了跨步访存。

**方案 3：2D 外积寄存器分块（预转置 `A` 与 `C`，Slide 39）**

```c
// 假设 A 与 C 的子块已预转置为 Atrans 和 Ctrans
for (int j = 0; j < BLOCKSIZE_J; j += SIMD_WIDTH) {
    for (int i = 0; i < BLOCKSIZE_I; i += SIMD_WIDTH) {
        simd_vec C_accum[SIMD_WIDTH];
        // 将 C^T 的一个 SIMD_WIDTH × SIMD_WIDTH 块全部加载到向量寄存器组
        for (int k = 0; k < SIMD_WIDTH; k++)
            C_accum[k] = vec_load(&Ctrans[iblock + i + k][jblock + j]);

        for (int k = 0; k < BLOCKSIZE_K; k++) {
            simd_vec bvec = vec_load(&B[kblock + k][iblock + i]);
            for (int kk = 0; kk < SIMD_WIDTH; kk++) // 最内层各项彼此无数据依赖！
                simd_muladd(vec_load(&Atrans[kblock + k][jblock + j]),
                            splat(bvec[kk]), C_accum[kk]);
        }

        for (int k = 0; k < SIMD_WIDTH; k++)
            vec_store(&Ctrans[iblock + i + k][jblock + j], C_accum[k]);
    }
}
```
- **核心优势**：每次仅加载 1 个 `Atrans` 向量和 1 个 `B` 向量，即可驱动 `SIMD_WIDTH` 条相互完全独立的 `simd_muladd`（FMA）外积更新，既最大化寄存器级数据复用，又释放充足的指令级并行（ILP）以隐藏 FMA 流水线延迟。

### 4.4 网络层尺寸的高度异质性：MobileNet 案例（Slide 40）

同一神经网络内部不同层的张量尺寸与矩阵维度差异极大，需要完全不同的调度策略。下表完整列出 MobileNet 主干架构（Slides 2 & 40）：

| 层类型 / 步长（Type / Stride） | 卷积核形状（Filter Shape） | 输入张量尺寸（Input Size） |
| :--- | :--- | :--- |
| `Conv / s2` | $3 \times 3 \times 3 \times 32$ | $224 \times 224 \times 3$ |
| `Conv dw / s1` | $3 \times 3 \times 32\text{ dw}$ | $112 \times 112 \times 32$ |
| `Conv / s1` | $1 \times 1 \times 32 \times 64$ | $112 \times 112 \times 32$ |
| `Conv dw / s2` | $3 \times 3 \times 64\text{ dw}$ | $112 \times 112 \times 64$ |
| `Conv / s1` | $1 \times 1 \times 64 \times 128$ | $56 \times 56 \times 64$ |
| `Conv dw / s1` | $3 \times 3 \times 128\text{ dw}$ | $56 \times 56 \times 128$ |
| `Conv / s1` | $1 \times 1 \times 128 \times 128$ | $56 \times 56 \times 128$ |
| `Conv dw / s2` | $3 \times 3 \times 128\text{ dw}$ | $56 \times 56 \times 128$ |
| `Conv / s1` | $1 \times 1 \times 128 \times 256$ | $28 \times 28 \times 128$ |
| `Conv dw / s1` | $3 \times 3 \times 256\text{ dw}$ | $28 \times 28 \times 256$ |
| `Conv / s1` | $1 \times 1 \times 256 \times 256$ | $28 \times 28 \times 256$ |
| `Conv dw / s2` | $3 \times 3 \times 256\text{ dw}$ | $28 \times 28 \times 256$ |
| `Conv / s1` | $1 \times 1 \times 256 \times 512$ | $14 \times 14 \times 256$ |
| $5 \times$ `Conv dw / s1` | $3 \times 3 \times 512\text{ dw}$ | $14 \times 14 \times 512$ |
| $5 \times$ `Conv / s1` | $1 \times 1 \times 512 \times 512$ | $14 \times 14 \times 512$ |
| `Conv dw / s2` | $3 \times 3 \times 512\text{ dw}$ | $14 \times 14 \times 512$ |
| `Conv / s1` | $1 \times 1 \times 512 \times 1024$ | $7 \times 7 \times 512$ |
| `Conv dw / s2` | $3 \times 3 \times 1024\text{ dw}$ | $7 \times 7 \times 1024$ |
| `Conv / s1` | $1 \times 1 \times 1024 \times 1024$ | $7 \times 7 \times 1024$ |
| `Avg Pool / s1` | $\text{Pool } 7 \times 7$ | $7 \times 7 \times 1024$ |
| `FC / s1` | $1024 \times 1000$ | $1 \times 1 \times 1024$ |
| `Softmax / s1` | Classifier | $1 \times 1 \times 1000$ |

浅层空间大（$224 \times 224$）而通道极少（$3 \to 32$），深层空间极小（$7 \times 7$）而通道极大（$512 \to 1024$），其间还穿插无跨通道复用的深度卷积 `Conv dw` 与最后一层单向量全连接 `FC (1024×1000)`。面对现代宽 SIMD / Tensor Core 硬件，为每一种畸形尺寸手写最优内核对算子库开发者而言是沉重负担。

### 4.5 隐式 GEMM（Implicit GEMM）与现代 Tile 编程生态（Slides 41–54）

#### 隐式 GEMM（Slides 42–43）
为了消除显式 GEMM 的 $R \times S$ 倍额外显存占用与 DRAM 流量放大，现代 GPU 算子采用**隐式 GEMM（Implicit GEMM）**：

- **朴素隐式 GEMM（Slide 42）**：不物化卷积矩阵，而是通过地址映射函数直接索引原始输入激活张量与权重张量，但不做片上分块。
- **分块隐式 GEMM（Slide 43）**：每次仅在 **GPU 片上共享内存（Shared Memory）** 中实时动态构造（物化）卷积矩阵的一个**子块（Tile）**。它**不需要任何额外片外显存**，也**不增加主存 DRAM 流量**，同时能够直接调用高度调优的片上共享内存子块 GEMM 例程（例如 CUTLASS）。

#### 现代矩阵块（Tile）编程框架与底层库（Slides 44–47, 51–54）

| 工具 / 库 | 定位与核心抽象 |
| :--- | :--- |
| **NVIDIA CUTLASS**（Slide 44） | 高性能 C++ 模板原语库，提供共享内存级 GEMM、Warp 级 GEMM、高速块加载/张量索引迭代器与张量归约，适合定制非标准尺寸的高性能层。 |
| **OpenAI Triton**（Slides 45–46, 53） | 面向 GPU 的块级（Block-level）编程语言：显式将张量块加载至共享内存并执行块级数据并行计算；标准 GEMM 参考实现包含两级分块（L2 缓存亲和调度 + SRAM 块）。 |
| **ThunderKittens**（Slide 47） | 斯坦福推出的 CUDA Tile 编程原语库，面向具备 CS149 功底的进阶开发者，提供异步 Tile 加载/存储以及交错/分块等高级片上内存布局支持。 |
| **厂商底层算子库**（Slides 51–54） | 包括 **NVIDIA cuDNN**、**AWS NKI**（Neuron Kernel Interface）等；例如 cuDNN 卷积接口内部会根据张量尺寸自动在多种算法间择优（显式/隐式 GEMM、预计算索引隐式 GEMM、FFT、Winograd 等）。 |

#### 并行度与批处理（Batching）对 GPU 利用率的决定性影响（Slides 48–49）

回顾 NVIDIA V100 GPU 架构（Slide 48）：包含 **80 个 SM**、大量通用执行单元与 Tensor Core、**6 MB L2 缓存**，以及通过 4096-bit 位宽连接的 **16 GB HBM（900 GB/s）**。要喂饱如此庞大的并行计算阵列，工作负载必须提供“海量并行工作（A lot of parallel work）”。

Slide 49 对比了同一卷积层（$K = 128$）在两种批大小与分辨率下的工作量：
- **小规模情形（$N=1, P=Q=64$）**：仅 $64 \times 64 \times 128 \times 1 = 524\text{K}$ 个输出（约 $2\text{ MB}$ FP32），难以占满全部 80 个 SM 并隐藏访存延迟，硬件利用率低。
- **大规模批处理情形（$N=32, P=Q=256$）**：达 $256 \times 256 \times 128 \times 32 = 256\text{M}$ 个输出（约 $1\text{ GB}$ FP32），提供充足的线程块并行度与权重复用，显著拉升实际吞吐。

> **延伸至现代 LLM 推理（GEMM vs GEMV、Prefill vs Decode 与 KV Cache）**：上述批处理与矩阵形态规律在自回归大语言模型（LLM）推理中体现得尤为极端。LLM 推理分为两个截然不同的阶段：**预填充（Prefill）阶段**一次性并行处理长度为 $S$ 的全部输入提示词，线性投影与注意力均为高算术强度的密集 **GEMM**，处于 Roofline 的**计算受限区**；而**自回归解码（Decode）阶段**每次每条请求仅生成 1 个新 Token，单请求（$B=1$）下的线性投影退化为算术强度极低的 **GEMV**，同时还需从 HBM 逐层读取历史全部 Token 的 **KV Cache**，严重陷入**内存带宽受限区**。增大动态批大小 $B$ 能把 Decode 投影重新“拉回”GEMM，但在长上下文场景下，线性膨胀的 KV Cache 容量会迅速成为显存与带宽的新瓶颈（详见精学版完整公式推导）。

---

## 5. 算子融合（Operator Fusion）与 FlashAttention（Slides 55–69）

### 5.1 消除层间冗余访存：`Conv + Scale/Bias + Max Pool`（Slides 55–57）

再次回顾循环融合原则（Slide 55）：减少中间张量在片外内存中的读写次数是提升算术强度的关键。考虑典型的连续三层操作序列（Slide 56）：

$$\text{Conv}\;(N \times H \times W \times C \to N \times H \times W \times K) \;\longrightarrow\; \text{Scale/Bias}\;(N \times H \times W \times K) \;\longrightarrow\; \text{Max Pool}\;(N \times \tfrac{H}{2} \times \tfrac{W}{2} \times K)$$

若分三个内核独立执行，卷积层需将高达 **1 GB** 的输出激活写回 HBM，随后 `Scale/Bias` 内核再把这 1 GB 完整读回、仅做两次简单算术后又写回 1 GB，接着 `Max Pool` 内核再读回 1 GB 才压缩为 $1/4$ 大小！

**融合方案（Slides 56–57）**：
1. **融合 Scale/Bias**：逐元素缩放与加偏置可以在卷积累加出 `tmp` 后、写回内存前直接就地完成：
   ```c
   // 在卷积最内层循环完成后直接融合 Scale/Bias（Slide 57）
   output[img][j][i][f] = tmp * scale + bias;
   ```
2. **融合 $2 \times 2$ Max Pool（课堂思考题，Slide 57）**：只需对空间循环 `j` 和 `i` 按步长 2 进行分块（每次计算一个 $2 \times 2$ 输出小块），在寄存器中直接取该 $2 \times 2$ 区域内的最大值，最终只将缩小为 $1/4$ 的 $N \times (H/2) \times (W/2) \times K$ 张量写入片外主存！

### 5.2 行级 Softmax 的融合优化（Slides 58–59）

对矩阵 $S \in \mathbb{R}^{M \times N}$ 的每一行向量 $x$ 计算数值稳定的 Softmax：

$$m(x) = \max_i x_i, \qquad f(x) = \begin{bmatrix} e^{x_1 - m(x)} & e^{x_2 - m(x)} & \cdots & e^{x_N - m(x)} \end{bmatrix}, \qquad l(x) = \sum_i f(x)_i, \qquad \text{softmax}(x) = \frac{f(x)}{l(x)}$$

- **朴素逐算子实现（Slide 58–59）**：每一步（求行最大值、减最大值、逐元素指数、行求和、逐元素除法）都把整个 $M \times N$ 矩阵从片外主存读出并写回，共产生 **$5MN + 2M$ 次元素读取**与 **$3MN + 2M$ 次元素写入**，算术强度极低，完全受限于内存带宽。
- **融合实现（Slide 59）**：只要单行工作集能够驻留在片上存储（SRAM / 寄存器）中，即可按行调度：`加载整行 → 在片上完成整行 Softmax 全流程 → 写回结果行`。主存访存骤降至仅 **$MN$ 次读**与 **$MN$ 次写**（总流量压缩逾 $4\times$）。

### 5.3 Transformer 注意力融合：在线 Softmax 与 FlashAttention（Slides 60–65）

标准 Transformer 自注意力模块给定查询 $Q \in \mathbb{R}^{N \times d}$、键 $K \in \mathbb{R}^{N \times d}$ 与值 $V \in \mathbb{R}^{N \times d}$（$N$ 为输入序列长度，$d$ 为特征嵌入维度）：

$$S = QK^T \in \mathbb{R}^{N \times N}, \qquad P = \text{softmax}(S) \in \mathbb{R}^{N \times N}, \qquad O = PV \in \mathbb{R}^{N \times d}$$

**核心痛点（Slides 61–62）**：当序列长度 $N$ 达到数千甚至数万时，朴素实现必须在显存中物化 $N \times N$ 的中间矩阵 $S$ 与 $P$，带来灾难性的 **$O(N^2)$ 显存占用与片外带宽瓶颈**。

#### 分块在线 Softmax 数学原理（Slide 63）

将行向量 $x$ 切分为两块 $x = [x^{(1)},\; x^{(2)}]$，各自独立计算局部最大值 $m(\cdot)$、局部未归一化指数向量 $f(\cdot)$ 与局部归一化分母 $l(\cdot)$，则全局 Softmax 统计量可以通过**重缩放（Rescaling）**精确合并：

$$m(x) = \max\!\Big(m(x^{(1)}),\; m(x^{(2)})\Big)$$

$$f(x) = \Big[\, e^{m(x^{(1)}) - m(x)}\, f(x^{(1)}),\;\; e^{m(x^{(2)}) - m(x)}\, f(x^{(2)}) \,\Big]$$

$$l(x) = e^{m(x^{(1)}) - m(x)}\, l(x^{(1)}) + e^{m(x^{(2)}) - m(x)}\, l(x^{(2)})$$

这意味着 **Softmax 可以按块（In Chunks）增量流式计算，无需先看到整行全部 $N$ 个元素**！

#### 融合注意力（Fused Attention / FlashAttention）分块执行算法（Slides 64–65）

利用上述分块 Softmax 性质，可将 $Q, K, V, O$ 切分为适配片上缓存/共享内存的小块，执行双层分块循环：

```text
for each j:   // 遍历 K^T 和 V 的块
    for each i:   // 遍历 Q 和 O 的块
        1. 将块 Q_i, K^T_j, V_j, O_i 加载至片上共享内存
        2. 计算局部注意力分数块 S_ij = Q_i K^T_j
        3. 逐行计算局部统计量：M_ij = m(S_ij),  P_ij = f(S_ij),  l_ij = l(S_ij)
        4. 计算 P_ij V_j，并依据在线 Softmax 缩放因子对旧 O_i 重缩放后累加写回
```

- **节省显存占用**：全程在片上计算并消费 $S_{ij}$ 与 $P_{ij}$，**永远不在主存中物化 $N \times N$ 矩阵**。
- **大幅节省显存带宽（极高算术强度）**：每次仅从片外读入 3 个小块（$Q_i, K_j, V_j$），却在片上连续执行两次矩阵乘法（$Q_i K_j^T$ 与 $P_{ij} V_j$）以及若干行归约，并就地累加至驻留缓存的 $O_i$ 块。
- **代价权衡**：相比朴素版本会引入少量额外计算开销（每一步循环需对先前的 $O_i$ 累加值做重缩放），但在现代计算远快于访存的 GPU 上，以微小额外算力换取 $O(N^2)$ 级别的 HBM 流量消除可带来数倍端到端加速。Slide 65 进一步展示了基于 **ThunderKittens** 原语编写的简洁版 FlashAttention 内核。

### 5.4 现代框架与编译器中的自动融合与调度（Slides 66–69）

算子融合的工程实现经历了三个演进阶段：

1. **手工硬编码融合算子（Slide 67）**：早期框架（如 TensorFlow 1.x）由库作者手动编写少量常见组合的固定融合算子，灵活性极差、难以覆盖层出不穷的新结构。
2. **图级后端动态融合（Slide 68）**：以 **cuDNN Backend API** 为代表，允许用户描述由多个基础算子组成的子图，由后端编译器在运行时动态生成单一融合节点，消除中间内存通信与多次内核启动（Kernel Launch）开销。
3. **深度学习编译器自动调度（Slide 69）**：学术界与工业界涌现出丰富的编译器栈，自动完成分块、循环重排、算子融合与目标硬件代码生成，包括 **Tensor Comprehensions**（基于 Halide IR 与多面体 Polyhedral IR）、**JAX + XLA**、**Apache TVM**、**Intel nGraph**、**NVIDIA TensorRT**、**PyTorch `torch.compile`** 以及 **OpenAI Triton**。

![Slide 69：现代深度学习编译器自动调度与算子融合技术全景——包括 Tensor Comprehensions（Halide/Polyhedral IR）、JAX 与 XLA、Apache TVM、nGraph、NVIDIA TensorRT、PyTorch torch.compile 以及 OpenAI Triton](/assets/images/dnninference_s69.png)

---

## 6. 低精度量化、优化方法论总结与硬件平台反思（Slides 70–75）

### 6.1 低精度数值表示与量化（Slide 70）

另一种直接穿透 Roofline 瓶颈的利器是**降低权重与中间激活的数值位宽（Low Precision / Quantization）**：
- **16-bit（FP16 / BF16）与 8-bit（INT8 / FP8）**已成为工业界推理部署的常规配置；
- 当前前沿正加速迈向 **4-bit（INT4 / FP4）**；
- 在极端情形下甚至探索 **1-bit**（二值/三值网络）。

降低位宽同时带来三重硬件红利：（1）按比例缩减显存容量占用；（2）成倍降低片外 DRAM 搬运字节数，直接拉高每字节对应的算术强度；（3）在硬件支持低比特乘加单元（如 INT8/FP8/FP4 Tensor Core）时，同步成倍抬高芯片峰值算力屋顶。

### 6.2 深度神经网络推理优化的三大维度（Slide 71）

总结本讲全部软件与算法侧技术，DNN 高效推理归结为三条正交路线：

1. **更优的算法与模型架构设计**：手工调优网络深度、卷积核宽度、每层通道数、步长（如 MobileNet 的深度可分离卷积），或利用神经架构搜索（NAS）自动寻找帕累托最优拓扑。
2. **软件级高性能调度优化**：针对特定存储层级执行循环分块（Blocking / Tiling）与算子融合（Fusion）；传统上高度依赖人类专家手工调优，如今正向编译器自动调度演进。
3. **近似计算与模型压缩**：采用更低比特精度表示（量化）等有损但精度可控的压缩手段。

### 6.3 反思：GPU 为何擅长——又为何并非 DNN 推理的终极平台？（Slides 72–75）

**为何 GPU 是极佳的 DNN 执行平台？（Slides 72–73）**
- 密集矩阵乘法（GEMM）具备极高的算术强度，与算力充沛（FLOP-rich）的 GPU 架构（如 NVIDIA A100）高度契合；
- 批处理、空间像素、通道与 Token 维度蕴含极丰富的数据并行度，天然适配 GPU 的宽 SIMD/SIMT 执行引擎；
- 拥有超高 HBM 显存带宽与极其成熟的底层算子库生态（cuDNN、cuBLAS、CUTLASS、TensorRT）。

**为何 GPU 对 DNN 推理仍可能是次优平台？（Slide 74）**
> 核心追问：**我们真的需要一颗通用处理器（General-Purpose Processor）来执行高度规则的 DNN 推理吗？**

GPU 作为通用可编程处理器，依然在芯片面积与功耗中付出了可观的“通用性税”——包括复杂的指令取指/译码逻辑、支持任意控制流分支的 SIMT 调度与掩码硬件、庞大的通用寄存器堆以及硬件管理的缓存一致性/标签查找逻辑。而 DNN 推理的数据流高度规则且可静态预测，这直接催生了下一讲的主题：**通过专用 AI 硬件加速器实现能效与吞吐的极限跃升（Slide 75）**。

![Slide 75：下一讲预告——面向 DNN 推理与训练的专用硬件加速器全景，包括 Google TPU v3、GraphCore IPU、Apple Neural Engine（A11）、Intel DLIA、Cerebras Wafer Scale Engine（晶圆级引擎）、SambaNova Cardinal SN10 与搭载 Tensor Cores 的 NVIDIA Ampere GPU](/assets/images/dnninference_s75.png)
