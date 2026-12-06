本讲为 Stanford CS149（Fall 2025）第 9 讲《深度神经网络的高效求值》（*Efficiently Evaluating DNNs*，全讲共 **75 页幻灯片**）的逐页全量中文精译与深度解析。承接 [第 8 讲：数据并行与 SIMD](../lec08-dataparallel/) 的架构与编程基础，本讲聚焦现代深度神经网络（DNN）推理与前向计算的系统级软件优化：从流水线双缓冲、Roofline 屋顶线模型与循环融合等核心性能原则出发，系统拆解卷积神经网络（CNN）与 Transformer 自注意力（Attention）的底层计算结构，阐明全连接层、卷积层与注意力模块如何统一归约为稠密矩阵乘法（GEMM），深入对比显式 GEMM 与隐式 GEMM、多级分块（Blocking）及三种 SIMD 向量化调度方案，剖析 CUTLASS、Triton、ThunderKittens 与 cuDNN 等高性能内核生态，随后以卷积后处理融合、行级 Softmax 与 FlashAttention 分块在线归约为例揭示算子融合的本质，最后梳理现代编译器自动调度与低比特量化技术，并对 GPU 的适用边界做出反思，为 [第 10 讲：专用 AI 硬件加速器](../lec10-accelerators/) 做好铺垫。

---

## 一、现代 AI 推理的极致效率挑战（Slides 01–02）

### Slide 01 · 课程标题：深度神经网络的高效求值

![Slide 01：Stanford CS149 Fall 2025 第 9 讲标题页——Efficiently Evaluating DNNs](/assets/slides/lec09/slide-01.jpg)

- **课程信息**：Parallel Computing，Stanford CS149，Fall 2025
- **本讲标题**：**Lecture 9: Efficiently Evaluating DNNs**（第 9 讲：深度神经网络的高效求值）
- **核心议题**：探讨如何在现代通用并行处理器（CPU、GPU 等）上以极高硬件效率执行深度神经网络的前向求值与推理计算。

---

### Slide 02 · 极致效率挑战：多样化 AI 模型与异构目标硬件

![Slide 02：极致效率挑战——左侧展示 Transformer、GoogLeNet、编解码分割网络、Inception-ResNet-A 与 MobileNet 等多样化模型拓扑，右侧展示嵌入式板卡、智能手机、智能手表、摄像头、RTX 3090 GPU、Intel Core i7 CPU 与 Snapdragon 888 移动芯片等异构设备](/assets/slides/lec09/slide-02.jpg)

现代 AI 部署面临的核心矛盾在于**极致效率挑战**（Extreme efficiency challenge），它由两个高度发散的维度叠加而成：

1. **高度多样化的 AI 模型集合：拓扑结构与参数规模各异**（Diverse collection of AI models: topology and size，幻灯片左侧）：
   - **Transformer 编码器-解码器架构**（左上）：由输入嵌入（Input Embedding）与输出嵌入（Output Embedding）、位置编码（Positional Encoding）、$N\times$ 堆叠的编码器（含 Multi-Head Attention、Add & Norm、Feed Forward）与 $N\times$ 堆叠的解码器（含 Masked Multi-Head Attention、交叉 Multi-Head Attention、Feed Forward）以及顶部的 Linear 与 Softmax 输出概率层构成。
   - **GoogLeNet / Inception-v1 网络**（中上，出自论文 *Figure 3: GoogLeNet network with all the bells and whistles*）：深层多分支卷积拓扑，输入依次经过 `Conv 7×7+2(S)`、`MaxPool 3×3+2(S)`、`LocalRespNorm`、`Conv 1×1+1(V)`、`Conv 3×3+1(S)`、`LocalRespNorm`、`MaxPool 3×3+2(S)`，随后串联多组并行包含 `1×1`、`3×3`、`5×5` 卷积及 `MaxPool 3×3` 分支并通过 `DepthConcat` 拼接的 Inception 模块，末端经 `AveragePool 7×7+1(V)`、`FC` 与 `SoftmaxActivation (softmax2)` 输出分类结果（网络中段还接出两条带 `AveragePool 5×5+3(V)`、`Conv 1×1`、`FC` 与 `Softmax` 的训练期辅助分类头 `softmax0`、`softmax1`，推理时移除）。
   - **卷积-反卷积对称编解码网络**（中下，Convolution network / Deconvolution network）：典型用于图像语义分割，前半段通过卷积与池化（pooling）不断缩小空间尺寸、加深通道数，后半段通过反池化（unpooling）与反卷积（deconvolution）逐级恢复原始分辨率的像素级掩码。
   - **MobileNet 主干网络**（左下，*Table 1. MobileNet Body Architecture*）：专为端侧高效推理设计，交替堆叠 `3×3` 深度卷积（`Conv dw`）与 `1×1` 逐点卷积（`Conv / s1`），末端接入 `Avg Pool 7×7`、`FC 1024×1000` 与 `Softmax`。
   - **Inception-ResNet-A 模块**（中下方，*Figure 16: $35 \times 35$ 网格模块*）：在残差分支内并行三条 `1×1` / `3×3` 卷积路径（每路 32 通道），拼接后经 `1×1 Conv (256 Linear)` 投影并与恒等跳连相加，再经 `ReLU activation`。
2. **大量异构目标设备**（Many Target Devices，幻灯片右侧）：
   - 同一模型生态需要跨越多类算力、缓存与功耗相差数个数量级的目标平台运行，图中展示了：嵌入式微控制器/电路板、智能手机（iPhone）、智能手表（Apple Watch）、桌面旗舰独立 GPU（NVIDIA RTX 3090）、智能家居摄像头、桌面多核 CPU（Intel Core i7）以及移动端旗舰 SoC（Qualcomm Snapdragon 888 5G）。

---

## 二、核心性能法则回顾：流水线、Roofline 与循环融合（Slides 03–11）

### Slide 03 · 承上启下：已经掌握且务必牢记的核心原理

![Slide 03：过渡页——Things you already know — and should remember](/assets/slides/lec09/slide-03.jpg)

**已经掌握——而且务必时刻牢记的知识**（Things you already know — and should remember）。在正式展开深度神经网络算子优化之前，本节先重温贯穿整个 AI 性能优化体系的基础计算机体系结构法则。

---

### Slide 04 · 流水线重叠数据搬运与计算（情形 A：计算受限与双缓冲代价）

![Slide 04：流水线重叠数据搬运与计算的时序图（情形 A）——蓝色块为加载数据，橙色块为算术运算，绿色块为写回结果，算术运算耗时明显长于加载与写回](/assets/slides/lec09/slide-04.jpg)

**利用流水线将数据搬运与计算重叠**（Pipelining to overlap data movement with computation）：

- **图例说明**（沿底部时间轴 `time` 展开）：
  - 浅蓝色方块：`= Load data`（从片外内存加载数据到片上缓冲区）；
  - 橙色方块：`= Arithmetic operations`（片上算术单元执行计算）；
  - 绿色方块：`= Store result`（将计算结果写回片外内存）。
- **时序特征**：在第 1 批数据执行橙色算术运算的同时，流水线提前发起第 2 批数据的蓝色加载；在第 2 批数据执行算术运算的同时，第 1 批结果执行绿色写回，且第 3 批数据发起加载。每一轮的橙色算术块紧密衔接、毫无空隙。
- **问题 1**（Question 1）：该程序是计算受限（compute bound）还是带宽受限（BW bound）？
  - **分析与答案**：**计算受限**（Compute bound）。每块数据的算术执行时间（橙色块长度）大于数据加载（蓝色块）与结果写回（绿色块）的耗时，通信延迟被完全隐藏，算术单元可以持续满载执行，整体吞吐量由峰值算力决定。
- **问题 2**（Question 2）：将数据搬运与计算重叠需要付出怎样的片上存储代价？（提示：这通常被称为“双缓冲 / double buffering”。）
  - **分析与答案**：片上存储空间（SRAM / 寄存器）需求至少翻倍（**$2\times$ 缓冲区开销**）。为了实现重叠，芯片必须同时在片上保留两份缓冲区：一份供算术单元正在消费/生产的当前数据块，另一份用于异步预取下一块输入数据或暂存上一块待写回的输出数据。

---

### Slide 05 · 流水线重叠数据搬运与计算（情形 B：带宽受限）

![Slide 05：流水线重叠数据搬运与计算的时序图（情形 B）——加载与写回块拉长，导致相邻橙色算术运算块之间出现明显空闲停顿](/assets/slides/lec09/slide-05.jpg)

**利用流水线将数据搬运与计算重叠（对比情形）**（Pipelining to overlap data movement with computation）：

- **图例说明**（沿底部时间轴 `time` 展开）：浅蓝色 `= Load data`，橙色 `= Arithmetic operations`，绿色 `= Store result`。
- **时序特征**：相比上一页，蓝色加载块与绿色写回块相对更宽，而橙色算术块相对更短。从第 2 轮开始，算术单元完成当前块后，必须等待内存通道完成上一块的写回与下一块的加载，导致各个橙色算术块之间出现明显的空闲间隙。
- **问题 1**（Question 1）：该程序是计算受限（compute bound）还是带宽受限（BW bound）？
  - **分析与答案**：**带宽受限**（BW bound）。内存总线的读写传输时间超过了算术计算时间，算术单元无法保持连续忙碌，程序整体执行速度受限于存储系统带宽。

---

### Slide 06 · 屋顶线曲线（Roofline）：带宽受限区与计算受限区

![Slide 06：基础 Roofline 屋顶线模型——横轴为算术强度 Ops/BW，纵轴为吞吐量 Ops/sec，蓝色斜坡为带宽受限区，红色水平平台为计算受限区，拐点位于算术强度 1 处](/assets/slides/lec09/slide-06.jpg)

**屋顶线曲线**（A roofline curve）定量刻画了硬件性能上限与程序算术强度之间的关系：

- **横轴**：**算术强度**（Arithmetic Intensity，单位 $\text{Ops/BW}$），对数刻度依次为 $1/4,\; 1/2,\; 1,\; 2,\; 4,\; 8,\; 16$；
- **纵轴**：**计算吞吐量**（Throughput，单位 $\text{Ops/sec}$）；
- **两个工作区间**：
  - **带宽受限区**（BW-bound regime，蓝色斜坡）：位于拐点左侧（图中算术强度 $< 1$）。此时吞吐量随算术强度线性增长，受限于内存带宽与算术强度的乘积；
  - **计算受限区**（Compute bound regime，红色水平线）：位于拐点右侧（图中算术强度 $\ge 1$）。此时吞吐量触及处理器的峰值算力“屋顶”，继续提升算术强度不再带来吞吐收益。

---

### Slide 07 · Roofline 变化（一）：仅提升峰值算力而不改变内存系统

![Slide 07：仅提升峰值算力的 Roofline 曲线——红色水平屋顶上移，蓝色斜坡保持不变，拐点从算术强度 1 右移至 2](/assets/slides/lec09/slide-07.jpg)

**屋顶线曲线演进：相同内存系统、更高峰值算力的计算机**（Computer with the same memory system but higher peak compute capability）：

- **图形变化**：红色水平屋顶向上平移（峰值 $\text{Ops/sec}$ 翻倍），而蓝色斜坡的位置与斜率完全不变（内存带宽未变），导致两段直线的交汇拐点（脊点）从算术强度 $1$ **右移至 $2$**。
- **关键结论**：原本身处 $[1, 2)$ 区间、在旧机器上已达到计算受限的程序，在算力更强的新机器上反而落入了蓝色**带宽受限区**——单纯提高硬件算力会让更多程序变成带宽受限。

---

### Slide 08 · Roofline 变化（二）：同步提升内存带宽与峰值算力

![Slide 08：同时提升内存带宽与峰值算力的 Roofline 曲线——蓝色斜坡向左上方移动并更陡峭，拐点左移至算术强度 1/2](/assets/slides/lec09/slide-08.jpg)

**屋顶线曲线演进：更高吞吐内存系统与更高峰值算力的计算机**（Computer with the higher-throughput memory system and higher peak compute capability）：

- **图形变化**：当内存系统吞吐量大幅提升后，蓝色斜坡向左上方平移并变得更陡，使得新屋顶线的拐点大幅**左移至算术强度 $1/2$**。
- **关键结论**：提高存储带宽能够扩大红色计算受限区的覆盖范围，使原本受限于访存的中低算术强度程序也能充分吃满芯片的新增算力。

---

### Slide 09 · 回顾循环融合（Loop Fusion）：提升程序的算术强度

![Slide 09：循环融合代码对比——左侧 Program 1 通过三次独立循环读写中间数组 tmp1、tmp2，整体算术强度 1/3；右侧 Program 2 将三次运算融合到单一循环中，整体算术强度提升至 3/5](/assets/slides/lec09/slide-09.jpg)

**回顾循环融合变换：将多个循环合并为一个循环，以提高程序的算术强度**（Recall the loop fusion transformation: fuse multiple loops into one to increase a program's arithmetic intensity）。

图中对比了计算向量表达式 $E = D + ((A + B) \times C)$ 的两段代码：

```c
// Program 1：未融合版本（三个独立循环，借助中间数组 tmp1 与 tmp2 传递数据）
void add(int n, float* A, float* B, float* C) {
    for (int i = 0; i < n; i++)
        C[i] = A[i] + B[i];
}

void mul(int n, float* A, float* B, float* C) {
    for (int i = 0; i < n; i++)
        C[i] = A[i] * B[i];
}

float* A, *B, *C, *D, *E, *tmp1, *tmp2;
// assume arrays are allocated here（假设数组已在此分配）
// compute E = D + ((A + B) * C)
add(n, A, B, tmp1);    // 每次数学运算：2 次读 + 1 次写（算术强度 = 1/3）
mul(n, tmp1, C, tmp2); // 每次数学运算：2 次读 + 1 次写（算术强度 = 1/3）
add(n, tmp2, D, E);    // 每次数学运算：2 次读 + 1 次写（算术强度 = 1/3）
// 整体算术强度（Overall arithmetic intensity）= 3 ops / 9 accesses = 1/3
```

```c
// Program 2：循环融合版本（将三次逐元素算术操作合并进同一个循环）
void fused(int n, float* A, float* B, float* C, float* D, float* E) {
    for (int i = 0; i < n; i++)
        E[i] = D[i] + (A[i] + B[i]) * C[i];
}

// compute E = D + (A + B) * C
fused(n, A, B, C, D, E);
// 每 3 次数学运算：4 次读（A, B, C, D）+ 1 次写（E）（算术强度 = 3/5）
```

- **标注说明**：从 Program 1 到 Program 2 的代码变换称为**循环融合**（loop fusion）。它消除了临时数组 `tmp1` 和 `tmp2` 往返主存的读写流量，使算术强度从 $1/3$ 跃升至 $3/5$（几乎翻倍）。

---

### Slide 10 · 性能法则核心小结

![Slide 10：核心性能法则四条总结要点](/assets/slides/lec09/slide-10.jpg)

**回顾总结**（Review）：

- 当通信与计算实现重叠（隐藏内存访问延迟）时，**机器自身的能力**（算术吞吐量与通信带宽）**以及程序的算术强度**共同决定了程序整体指令吞吐率究竟受限于可用带宽（**带宽受限** / bandwidth bound），还是受限于机器的指令处理能力（**计算受限** / compute bound）。
- 重叠通信与计算会带来**片上存储占用代价**（footprint），因为芯片上必须同时维护**正在被处理的数据**以及**正在被传输的数据**所需的缓冲区。
- 提升算术处理能力（“更快的硬件”）会让程序**更容易变成带宽受限**。
- 提升程序的算术强度（“对程序的优化改造”）会让程序**更容易变成计算受限**。

---

### Slide 11 · 现代 AI 软件性能优化的“终极心法”

![Slide 11：金句过渡页——掌握上一页内容几乎就掌握了现代 AI 软件端性能优化的全部精髓，并在页底脚注预告下一讲的硬件视角](/assets/slides/lec09/slide-11.jpg)

> **如果你真正理解了上一页的内容，那么你就已经掌握了现代 AI 性能优化在软件层面$^*$几乎全部的核心知识。**
>
> （*If you know the previous slide, you know almost everything you need to know about the software side\* of performance optimization of modern AI.*）

- **页底脚注（$*$）**：如果你想了解其余部分，请等待下一讲（[第 10 讲：专用 AI 硬件加速器](../lec10-accelerators/)）……其核心本质归结为两点：
  1. **数据搬运消耗能量**（data movement costs energy）；
  2. **用于片上存储的芯片面积与晶体管资源无法再用于计算单元，因此必须尽可能压缩片上缓冲区规模**（chip resources used for on-chip storage are resources that cannot be used for compute, so minimize buffers as much as possible）。

---

## 三、卷积神经网络快速入门（Slides 12–23）

### Slide 12 · 章节导入：卷积神经网络微导论

![Slide 12：章节过渡页——Mini-intro: Convolutional Neural Networks](/assets/slides/lec09/slide-12.jpg)

**微导论：卷积神经网络**（Mini-intro: Convolutional Neural Networks）。接下来的 11 页将从最纯粹的“计算电路”视角快速建立深度神经网络与卷积层的数学及代码直观。

---

### Slide 13 · 剥离神秘面纱：神经网络本质上是算术表达式图

![Slide 13：表达式 max( max(0, (a*b) + (c*d)) + (e*f) + (g*h), i*j ) 对应的有向无环计算图](/assets/slides/lec09/slide-13.jpg)

**思考如下表达式**（Consider the following expression）：

```text
max( max(0, (a*b) + (c*d)) + (e*f) + (g*h), i*j )
```

- **计算图拆解**：
  - 输入节点 `a, b` 与 `c, d` 分别经乘法节点 `*` 得到 `a*b` 与 `c*d`，二者经加法节点 `+` 相加后，再与常量 `0` 一起送入 `max` 节点（即 ReLU 截断）；
  - 输入节点 `e, f` 与 `g, h` 分别经 `*` 后通过 `+` 相加，再与上支 `max` 结果经 `+` 汇总；
  - 输入节点 `i, j` 经 `*` 计算后，与前述总和一同送入末端的 `max` 节点输出最终结果。
- **直观启示**：从并行系统工程师的视角看，深度神经网络并没有什么神秘之处——它本质上就是一张由大量乘法、加法与取最大值（`max`）构成的有向计算图。

---

### Slide 14 · 什么是深度神经网络？基本单元的两种视角

![Slide 14：神经元基本单元结构图与两种解读视角——左侧展示带权重 w0..w3 与偏置 b 的单个神经元及 ReLU 示例，右侧对比“纯电路”计算视角与二分类 Sigmoid 概率的机器学习视角](/assets/slides/lec09/slide-14.jpg)

**什么是深度神经网络？**（What is a deep neural network?）

- **左侧：一个基本计算单元**（A basic unit）：
  - 具有 $n$ 个输入（图中为 $x_0, x_1, x_2, x_3$）的单元（即“神经元” / neuron）由 **$n + 1$ 个参数**刻画，即 $n$ 个权重（$w_0, w_1, w_2, w_3$）与 $1$ 个偏置（$b$）。
  - 输出计算公式为：
    $$y = f\left(\sum_i x_i w_i + b\right)$$
  - **激活函数示例**：修正线性单元（rectified linear unit, **ReLU**）：
    $$f(x) = \max(0, x)$$
- **右侧上方：基础计算视角**（Basic computational interpretation）：
  - **它不过是一张电路而已！**（It is just a circuit!）
- **右侧下方：机器学习视角**（Machine learning interpretation）：
  - 以**二分类器**（Binary classifier）为例：将单元输出解释为样本属于某一类别的概率，此时激活函数常采用 Sigmoid 曲线（图右侧给出 S 型函数曲线，横轴范围 $[-6, 6]$，在 $x=0$ 处取值为 $0.5$，两端渐近于 $0$ 和 $1$）：
    $$f(x) = \frac{1}{1 + e^{-x}}$$

---

### Slide 15 · 深度神经网络的拓扑连接：全连接层与稀疏（局部）连接层

![Slide 15：两种神经网络拓扑对比——左侧为层间两两相连的全连接网络，右侧为每个神经元仅接收 3 个相邻输入的局部连接层再接末端全连接输出层](/assets/slides/lec09/slide-15.jpg)

**深度神经网络：拓扑结构**（Deep neural network: topology）：

- **左图——全连接网络**（Fully connected layer）：输入层（4 个节点）连接到第 1 隐藏层（3 个节点），第 1 隐藏层通过红色全连接边连接到第 2 隐藏层（4 个节点，标注为 `Fully connected layer`），最后汇聚至单个输出节点（`Output`）。层内每个神经元都接收前一层所有神经元的输出。
- **右图——稀疏（局部）连接层与全连接输出层**：
  - 前半部分为**稀疏（局部）连接层**（Sparsely (locally) connected layer）：左侧 8 个输入节点向隐藏层 6 个节点连边，每个神经元**仅接收来自 3 个相邻输入节点的输入**（each unit only received inputs from three input nodes）；
  - 后半部分将这 6 个隐藏节点通过全连接层（`Fully connected layer`）映射到 2 个输出节点（`Outputs`）。

---

### Slide 16 · 全连接层的数学本质：矩阵-向量乘法

![Slide 16：全连接层映射到矩阵-向量乘法的公式与结构图——左侧 3 输入 4 输出的全连接层，右侧给出 4×3 权重矩阵乘以 3×1 输入向量加偏置向量再施加逐元素激活函数 f() 的矩阵表达式](/assets/slides/lec09/slide-16.jpg)

**将全连接层表示为矩阵-向量积**（Fully connected layer as matrix-vector product）：

- 左侧展示了一个包含 $3$ 个输入节点、$4$ 个输出节点的全连接层（`Fully connected layer`）。
- 若假设 $f(\cdot)$ 为逐元素取最大值函数（element-wise max function，即 **ReLU**），整层的前向计算可以直接写成矩阵-向量乘加形式：
  $$f\left(\begin{bmatrix} w_{00} & w_{01} & w_{02} \\ w_{10} & w_{11} & w_{12} \\ w_{20} & w_{21} & w_{22} \\ w_{30} & w_{31} & w_{32} \end{bmatrix} \begin{bmatrix} x_0 \\ x_1 \\ x_2 \end{bmatrix} + \begin{bmatrix} b_0 \\ b_1 \\ b_2 \\ b_3 \end{bmatrix}\right)$$
  （注：原幻灯片排版中第 3、4 行第一列印刷为 $w_{22}, w_{32}$，按行-列索引规范应为 $w_{20}, w_{30}$。）

---

### Slide 17 · 二维卷积代码初探：这段 C 代码在做什么？

![Slide 17：3×3 均匀权重二维卷积的 C 语言四重循环代码](/assets/slides/lec09/slide-17.jpg)

**二维卷积：下面这段 C 代码实现了什么功能？**（2D convolution: what does this C code do?）

```c
int WIDTH = 1024;
int HEIGHT = 1024;
float input[(WIDTH+2) * (HEIGHT+2)];
float output[WIDTH * HEIGHT];

float weights[] = {1.f/9, 1.f/9, 1.f/9,
                   1.f/9, 1.f/9, 1.f/9,
                   1.f/9, 1.f/9, 1.f/9};

for (int j = 0; j < HEIGHT; j++) {
    for (int i = 0; i < WIDTH; i++) {
        float tmp = 0.f;
        for (int jj = 0; jj < 3; jj++)
            for (int ii = 0; ii < 3; ii++)
                tmp += input[(j+jj)*(WIDTH+2) + (i+ii)] * weights[jj*3 + ii];
        output[j*WIDTH + i] = tmp;
    }
}
```

- **代码逻辑**：输入图像四周预先各填充了 1 像素边框（尺寸为 `(WIDTH+2) × (HEIGHT+2)`）；外层 `(j, i)` 遍历每个输出像素，内层 `(jj, ii)` 遍历其对应的 $3 \times 3$ 邻域，将 9 个相邻像素各自乘以 $1/9$ 后求和，即计算 **$3 \times 3$ 盒式均值滤波**。

---

### Slide 18 · 代码效果可视化：$3 \times 3$ 图像模糊

![Slide 18：3×3 卷积模糊前后对比图——上方为原尺寸前后对比，下方为局部放大视图（Zoomed view），可见清晰边缘变得平滑模糊](/assets/slides/lec09/slide-18.jpg)

**上一页的代码执行了一次 $3 \times 3$ 模糊滤波**（The code on the previous slide performed a 3x3 blur）：

- 上排展示了原始人像小图经 $3 \times 3$ 均值卷积（箭头指向右图）后的整体效果；
- 下排给出了放大对比视图（`(Zoomed view)`）：左侧清晰锐利的发丝、五官与衣袖边缘，在经过右侧 $3 \times 3$ 局部平均后整体变得柔和模糊。

---

### Slide 19 · 图像卷积层的本质：局部连接与参数共享

![Slide 19：3×3 图像卷积代码与网络拓扑对应图——左侧为四重循环代码，右侧以 1D 示意和 2D 网格窗口展示局部连接与全层共享同一套权重/偏置](/assets/slides/lec09/slide-19.jpg)

**图像卷积（$3 \times 3$ 卷积）**（Image convolution (3x3 conv)）：

```c
int WIDTH = 1024;
int HEIGHT = 1024;
float input[(WIDTH+2) * (HEIGHT+2)];
float output[WIDTH * HEIGHT];

float weights[] = {1.0/9, 1.0/9, 1.0/9,
                   1.0/9, 1.0/9, 1.0/9,
                   1.0/9, 1.0/9, 1.0/9};

for (int j = 0; j < HEIGHT; j++) {
    for (int i = 0; i < WIDTH; i++) {
        float tmp = 0.f;
        for (int jj = 0; jj < 3; jj++)
            for (int ii = 0; ii < 3; ii++)
                tmp += input[(j+jj)*(WIDTH+2) + (i+ii)] * weights[jj*3 + ii];
        output[j*WIDTH + i] = tmp;
    }
}
```

- **卷积层的核心定义**（幻灯片右侧红字）：**卷积层既是局部连接的，而且该层中的所有神经元都共享完全相同的参数（相同的权重 + 相同的偏置）**（Convolutional layer: locally connected AND all units in layer share the same parameters (same weights + same bias)）。
- **图示说明**：
  - 中间网络连线图仅绘制了一维卷积的连接关系（即仅展示 `ii` 循环的单次迭代，每个输出单元连接 3 个相邻输入单元）；
  - 右上方的二维像素网格直观展示了二维滑动窗口：黄色 $3 \times 3$ 输入块映射到输出左上角黄色像素，向右下平移一格的蓝色 $3 \times 3$ 输入块（与黄色块存在 $2 \times 2$ 重叠区域）映射到输出中对应的蓝色像素。

---

### Slide 20 · 梯度检测滤波器：把卷积核理解为“模式探测器”

![Slide 20：Sobel 梯度检测滤波器作用于砖墙照片的响应图——上方卷积核检测水平梯度（突出竖直砖缝），下方卷积核检测垂直梯度（突出水平砖缝）](/assets/slides/lec09/slide-20.jpg)

**梯度检测滤波器**（Gradient detection filters）：

将两种经典 $3 \times 3$ Sobel 卷积核分别与同一张红砖墙照片做卷积（$*$）：

1. **水平梯度响应滤波器**（Responds to horizontal gradients，突出图像中竖直方向的砖缝边缘）：
   $$\begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix}$$
2. **垂直梯度响应滤波器**（Responds to vertical gradients，突出图像中水平方向的砖缝条纹）：
   $$\begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix}$$

- **核心直觉**（Note）：你可以把每个滤波器（filter）看作某种视觉模式的“**探测器**”（detector），而输出图像中每个像素的数值幅值，就是该滤波器对输入图像中对应像素周围局部区域的“**响应强度**”（response）。

---

### Slide 21 · 对单张图像同时应用多个三维滤波器

![Slide 21：AlexNet 第一层多滤波器卷积可视化——左侧为 W×H×3 输入 RGB 图像，中间为 96 个学到的 11×11×3 彩色与纹理滤波器，右侧为对应的 96 张归一化响应特征图](/assets/slides/lec09/slide-21.jpg)

**同时向一张图像应用多个滤波器**（Applying many filters to an image at once）：

- **左图**：输入 RGB 彩色图像，张量尺寸为 $W \times H \times 3$（Input RGB image）。
- **中图**：**96 个 $11 \times 11 \times 3$ 滤波器**（96 11x11x3 filters，呈现为三维张量是因为它们同时跨 R、G、B 三个颜色通道运算）。图中上半部分滤波器主要捕获不同朝向与频率的灰度边角/条纹（Gabor-like 边缘探测器），下半部分主要捕获红绿、蓝黄等彩色斑块与色度对比。
- **右图**：**96 张归一化后的滤波器响应图**（96 responses (normalized)），每张响应图都高亮展示了输入图像中与对应滤波器模式匹配的区域。

---

### Slide 22 · 多滤波器卷积层的张量维度流转

![Slide 22：单通道图像经过多滤波器 3×3 空间卷积的张量尺寸示意——输入 W×H 经 3×3×num_filters 权重输出 W×H×num_filters 特征图](/assets/slides/lec09/slide-22.jpg)

**同时向图像应用多个滤波器的张量视图**（Applying many filters to an image at once）：

- **输入**（Input）：单通道图像，尺寸为 $W \times H$。
- **卷积权重**（3×3 spatial convolutions on image）：$3 \times 3 \times \text{num\_filters}$ 个权重参数。
  - 每个滤波器由一组互不相同的 $3 \times 3$ 权重刻画，各自对不同的图像视觉现象产生响应（Each filter described by unique set of 3x3 weights; each filter "responds" to different image phenomena）。
- **输出**（Output）：滤波器响应特征图（Filter response maps），共 $\text{num\_filters}$ 张，整体构成尺寸为 $W \times H \times \text{num\_filters}$ 的三维张量。

---

### Slide 23 · 堆叠更多网络层：Conv → ReLU → Pool 经典流水线

![Slide 23：完整卷积块张量流转图——输入 W×H 经 Conv 得到 W×H×num_filters，经 ReLU 尺寸不变，再经 2×2 Max Pool 降采样为 W/2×H/2×num_filters](/assets/slides/lec09/slide-23.jpg)

**添加更多网络层**（Adding additional layers）：

图中沿数据流展示了经典卷积块 `Conv → ReLU → Pool` 的张量尺寸变化：

1. **输入单通道图像**：$W \times H$；
2. **`Conv`（$3 \times 3$ 空间卷积，$3 \times 3 \times \text{num\_filters}$ 权重）**：输出滤波器响应特征图，尺寸 $W \times H \times \text{num\_filters}$；
3. **`ReLU`（逐元素非线性激活）**：输出 `After ReLU`，张量形状保持 $W \times H \times \text{num\_filters}$ 不变；
4. **`Pool`（$2 \times 2$ 区域内取最大响应，max response in 2x2 region）**：输出 `After Pool`，空间宽高各减半，尺寸缩减为 $(W/2) \times (H/2) \times \text{num\_filters}$。
- **红字提示**：注意池化（pooling）带来的显著**数据量缩减**（Note data reduction as a result of "pooling"），张量元素总数直接降低为原来的 $1/4$。

---

## 四、卷积层与 Transformer 注意力的 GEMM 映射（Slides 24–33）

### Slide 24 · 章节导入：高效实现卷积层

![Slide 24：章节过渡页——Efficiently implementing convolution layers](/assets/slides/lec09/slide-24.jpg)

**高效实现卷积层**（Efficiently implementing convolution layers）。接下来探讨如何将多层嵌套卷积转化为高算术强度、易并行、易向量化的底层计算形态。

---

### Slide 25 · 批处理卷积层的直接七重循环实现

![Slide 25：批处理二维卷积层的直接七重嵌套 C 循环代码与数据复用说明](/assets/slides/lec09/slide-25.jpg)

**批处理卷积层的直接实现**（Direct implementation of conv layer (batched)）：

```c
float input[IMAGE_BATCH_SIZE][INPUT_HEIGHT][INPUT_WIDTH][INPUT_DEPTH];          // 输入激活值
float output[IMAGE_BATCH_SIZE][INPUT_HEIGHT][INPUT_WIDTH][LAYER_NUM_FILTERS];   // 输出激活值
float layer_weights[LAYER_NUM_FILTERS][LAYER_CONVY][LAYER_CONVX][INPUT_DEPTH];
float layer_biases[LAYER_NUM_FILTERS];

// assumes convolution stride is 1（假设卷积步长为 1）
for (int img = 0; img < IMAGE_BATCH_SIZE; img++)
    for (int j = 0; j < INPUT_HEIGHT; j++)
        for (int i = 0; i < INPUT_WIDTH; i++)
            for (int f = 0; f < LAYER_NUM_FILTERS; f++) {
                float tmp = layer_biases[f]; // 原幻灯片印刷为 layer_biases[LAYER_NUM_FILTERS]
                for (int kk = 0; kk < INPUT_DEPTH; kk++)       // 对各输入通道的滤波响应求和
                    for (int jj = 0; jj < LAYER_FILTER_Y; jj++) // 空间卷积（Y 方向）
                        for (int ii = 0; ii < LAYER_FILTER_X; ii++) // 空间卷积（X 方向，原片笔误为 ii+）
                            tmp += layer_weights[f][jj][ii][kk] * input[img][j+jj][i+ii][kk];
                output[img][j][i][f] = tmp;
            }
```

- **核心特征**：这是一个包含大量输入数据复用的**七重循环**（Seven loops with significant input data reuse）：
  1. **滤波器权重的复用**：同一组滤波器权重在整张特征图的全部空间位置 $(j, i)$ 以及批次内的所有图像 `img` 上反复使用；
  2. **输入激活值的复用**：同一输入像素不仅在相邻滑动窗口中被重复读取，还会被 `LAYER_NUM_FILTERS` 个不同滤波器共同复用。

---

### Slide 26 · 将 $3 \times 3$ 单滤波器卷积转为矩阵-向量乘（显式 GEMM / `im2col`）

![Slide 26：单通道单滤波器 3×3 卷积展开为矩阵-向量乘的图解——将输入图像每个 3×3 滑动窗口（带 0 填充）拉平为一行，拼成 (W×H)×9 的输入数据矩阵，再右乘 9×1 权重列向量](/assets/slides/lec09/slide-26.jpg)

**将 $3 \times 3$ 卷积转化为矩阵-向量积（“显式 GEMM”）**（3x3 convolution as matrix-vector product ("explicit gemm")）：

- **构造方法**（Construct matrix from elements of input image）：
  - 对输入图像进行 **0 填充**（Note: 0-pad matrix）；
  - 将每个输出像素对应的 $3 \times 3$ 局部感受野拉平为长度为 $9$ 的一行，全部 $W \times H$ 个输出位置堆叠成一个 $(W \times H) \times 9$ 的输入数据矩阵：
    - 蓝色行（左上角 $(0,0)$ 窗口）：`0, 0, 0, 0, x00, x01, 0, x10, x11`
    - 绿色行（$(0,1)$ 窗口）：`0, 0, 0, x00, x01, x02, x10, x11, x12`
    - 黄色行（$(0,2)$ 窗口）：`0, 0, 0, x01, x02, x03, x11, x12, x13`
    - 紫色行（内部 $(1,1)$ 窗口）：`x00, x01, x02, x10, x11, x12, x20, x21, x22`
  - 右乘尺寸为 $9 \times 1$ 的滤波器权重向量 $[w_0, w_1, \dots, w_8]^\top$，即得到全部 $W \times H$ 个卷积输出值。
- **核心代价**：
  - 对于包含 $N$ 个元素的滤波器（此处 $N=9$），会引入 **$O(N)$ 倍的额外存储开销**（$O(N)$ storage overhead for filter with $N$ elements，每个输入像素被复制多份）；
  - **必须显式构造输入数据矩阵**（Must construct input data matrix）。

---

### Slide 27 · 推广到多滤波器：矩阵-矩阵乘法（显式 GEMM）

![Slide 27：多滤波器 3×3 卷积展开为矩阵-矩阵乘法——(W×H)×9 的输入展开矩阵乘以 9×num_filters 的权重矩阵](/assets/slides/lec09/slide-27.jpg)

**多滤波器 $3 \times 3$ 卷积作为矩阵-矩阵乘（“显式 GEMM”）**（3x3 convolution as matrix-vector product ("explicit gemm")）：

- 保持左侧 $(W \times H) \times 9$ 的输入展开矩阵不变；
- 将右侧 $N$ 个滤波器的权重向量按列拼成一个 $9 \times \text{num\_filters}$ 的权重矩阵：
  $$\begin{bmatrix} w_{00} & w_{01} & w_{02} & \cdots & w_{0N} \\ w_{10} & w_{11} & w_{12} & \cdots & w_{1N} \\ \vdots & \vdots & \vdots & \ddots & \vdots \\ w_{80} & w_{81} & w_{82} & \cdots & w_{8N} \end{bmatrix}$$
- 一次完整的矩阵-矩阵乘法即可同时算出全部 $\text{num\_filters}$ 张输出响应特征图，大幅提升输入矩阵的数据复用与算术强度。

---

### Slide 28 · 推广到多输入通道：多通道多滤波器的完整显式 GEMM

![Slide 28：多输入通道多滤波器卷积的显式 GEMM 展开——左侧按通道横向拼接为 (W×H)×(9×C) 矩阵，右侧按通道纵向拼接为 (9×C)×K 权重矩阵](/assets/slides/lec09/slide-28.jpg)

**多输入通道上的多组卷积**（Multiple convolutions on multiple input channels）：

- **输入特征图**：具有多个输入通道（图中展示了 `channel 0`、`channel 1`、`channel 2`）。
- **核心规则**：对于每一个输出滤波器，将其在各个输入通道上的卷积响应求和（For each filter, sum responses over input channels）；这等价于在尺寸为 $W \times H \times \text{num\_channels}$ 的三维输入张量上执行尺寸为 $3 \times 3 \times \text{num\_channels}$ 的三维卷积。
- **矩阵拼装形态**：
  - **左矩阵（输入激活展开矩阵）**：行数为 $W \times H$，列数为 $9 \times \text{num\_input\_channels}$——将 `channel 0 values`、`channel 1 values`、`channel 2 values` 对应的 $9$ 列数据按行横向拼接；
  - **右矩阵（滤波器权重矩阵）**：行数为 $9 \times \text{num\_input\_channels}$，列数为 $\text{num\_filters}$——将各输入通道对应的权重子块纵向堆叠（$w_{000}\dots w_{08N}$ 对应通道 0，$w_{100}\dots w_{18N}$ 对应通道 1，$w_{200}\dots w_{28N}$ 对应通道 2）；
  - 两者相乘时，内积维度 $K = 9 \times \text{num\_input\_channels}$ 自然完成了所有空间偏移与所有输入通道的乘加求和。

---

### Slide 29 · 卷积层到显式 GEMM 的标准张量映射规范（NVIDIA）

![Slide 29：NVIDIA 官方卷积到显式 GEMM 映射规范——四维激活、权重、输出张量分别映射为矩阵 A、B 与 C 三个二维矩阵](/assets/slides/lec09/slide-29.jpg)

**卷积层到显式 GEMM 的映射**（Conv layer to explicit GEMM mapping，图片来源：NVIDIA）：

四维张量上的批处理卷积运算 $y = \text{CONV}(x, w)$ 可以严格映射为二维矩阵上的通用矩阵乘法 $C = \text{GEMM}(A, B)$：

| 卷积四维张量表示（Convolution：$y = \text{CONV}(x, w)$） | 映射方向 | GEMM 二维矩阵表示（$C = \text{GEMM}(A, B)$） | 说明 |
| :--- | :---: | :--- | :--- |
| `x[N, H, W, C]`（4D 激活张量） | $\longrightarrow$ | `A[NPQ, RSC]` | 2D 卷积输入展开矩阵（Convolution matrix） |
| `w[K, R, S, C]`（4D 滤波器张量） | $\longrightarrow$ | `B[RSC, K]` | 2D 滤波器权重矩阵（Filter matrix） |
| `y[N, P, Q, K]`（4D 输出张量） | $\longrightarrow$ | `C[NPQ, K]` | 2D 输出特征矩阵（Output matrix） |

- **符号对照表**（Symbol reference）：
  - $R \times S$：滤波器的空间支集尺寸（Spatial support of filters）；
  - $C$：输入通道数（Input channels）；
  - $K$：滤波器数量 / 输出通道数（Number of filters）；
  - $N$：批处理大小（Batch size）；
  - $H \times W$：输入空间高宽；$P \times Q$：输出空间高宽。
- **底部示意图**：展示了原始细长激活张量（$NHW \times C$）被展开膨胀为宽大的卷积矩阵 $A$（$NPQ \times RSC$），再与权重矩阵 $B$（$RSC \times K$）相乘得到输出矩阵 $C$（$NPQ \times K$）。

---

### Slide 30 · 过渡页：矩阵乘法同样是 Transformer 注意力模块的核心

![Slide 30：过渡页——Matrix multiplication is also at the heart of the "attention" blocks of a transformer architecture](/assets/slides/lec09/slide-30.jpg)

**矩阵乘法同样处于 Transformer 架构中“注意力（attention）”模块的核心位置**（Matrix multiplication is also at the heart of the "attention" blocks of a transformer architecture）。

---

### Slide 31 · Transformer 架构全景：词元序列输入，词元序列输出

![Slide 31：标准 Transformer 编码器-解码器结构图，红色箭头重点指向编码器中的 Multi-Head Attention 与解码器中的 Masked Multi-Head Attention 模块](/assets/slides/lec09/slide-31.jpg)

**矩阵乘法是 Transformer 架构中“注意力”模块的心脏**（Matrix multiplication is at the heart of the "attention" blocks of a transformer architecture）：

- **高层抽象**：**输入一串词元序列，输出一串词元序列**（Sequence of tokens in, sequence of tokens out）。
- **右侧 Transformer 架构图**：
  - 编码器侧（左侧 $N\times$ 块）：`Inputs → Input Embedding + Positional Encoding → Multi-Head Attention → Add & Norm → Feed Forward → Add & Norm`；
  - 解码器侧（右侧 $N\times$ 块）：`Outputs (shifted right) → Output Embedding + Positional Encoding → Masked Multi-Head Attention → Add & Norm → Multi-Head Attention（结合编码器输出） → Add & Norm → Feed Forward → Add & Norm → Linear → Softmax → Output Probabilities`。
  - 图中红色箭头明确标出了计算重心——**Multi-Head Attention** 与 **Masked Multi-Head Attention** 模块，其内部绝大部分浮点运算（$Q, K, V$ 投影、$QK^\top$、$PV$ 及输出投影）以及 `Feed Forward` 均由 GEMM 驱动。

---

### Slide 32 · 稠密矩阵乘法（GEMM）对现代 AI 的基石地位

![Slide 32：总结 GEMM 是全连接层、卷积层与 Transformer 注意力模块三大支柱的共同核心算子](/assets/slides/lec09/slide-32.jpg)

**稠密矩阵-矩阵乘法（GEMM）对现代 AI 的重要性**（The importance of dense matrix-matrix multiplication (GEMM) to modern AI）：

GEMM 是以下三大现代深度神经网络支柱算子的共同计算内核（The kernel for…）：

- **全连接层**（Fully-connected layers）
- **卷积层**（Convolutional layers）
- **Transformer 的注意力模块**（The attention block of a transformer）

---

### Slide 33 · 现成高性能 GEMM 库与显式物化矩阵的代价

![Slide 33：NVIDIA cuBLAS 性能曲线（A100 混合精度、FP64 及 INT8/INT32 吞吐）与 Intel oneAPI MKL 介绍截图，以及显式构造卷积矩阵导致 R×S 倍 DRAM 流量与巨额额外存储的分析](/assets/slides/lec09/slide-33.jpg)

**业界已经存在高度优化的高性能 GEMM 实现**（High performance implementations of GEMM exist）：

- **上方截图——NVIDIA cuBLAS**：
  - 完整支持全部 152 个标准 BLAS 例程，支持半精度与整数矩阵乘法，针对 Volta / Turing / Ampere Tensor Core 及各类深度学习常见尺寸高度调优，并支持 CUDA Streams 并发执行。
  - 性能曲线展示了 NVIDIA A100 上的极致吞吐：FP16 / BF16 Tensor Core 接近 **290 TFLOPS**，TF32 Tensor Core 约 **135 TFLOPS**，FP64 Tensor Core (DMMA) 约 **19 TFLOPS**（V100 约 8 TFLOPS），INT8 Tensor Core 超过 **500 TOPS**（TU102 不足 200 TOPS）。
- **右下截图——Intel oneAPI Math Kernel Library（oneMKL）**：面向 Intel CPU、GPU 及加速器的高性能科学计算数学库（涵盖 BLAS、LAPACK、稀疏求解器、FFT 等，无缝升级自经典 Intel MKL）。
- **使用“开箱即用”GEMM 库的致命代价**（幻灯片左下）：
  - 要调用现成（"off the shelf"）矩阵乘法库，**必须先在内存中显式物化（materialize）输入矩阵**；
  - 对卷积层而言，从原始激活张量读取数据并构造“卷积展开矩阵”会使 **DRAM 访存流量暴增 $R \times S$ 倍**（例如 $3 \times 3$ 卷积增至 $9\times$）；
  - 同时还需要消耗**庞大的额外片外存储空间**（Also requires large amount of additional storage）。

---

## 五、稠密矩阵乘法（GEMM）的分块与 SIMD 向量化调度（Slides 34–40）

### Slide 34 · 朴素稠密矩阵乘法及其瓶颈

![Slide 34：朴素三重循环矩阵乘法 C += A * B 代码与维度图示，指出其未利用时间局部性导致算术强度过低](/assets/slides/lec09/slide-34.jpg)

**稠密矩阵乘法**（Dense matrix multiplication）：

```c
float A[M][K];
float B[K][N];
float C[M][N];

// compute C += A * B
#pragma omp parallel for
for (int j = 0; j < M; j++)
    for (int i = 0; i < N; i++)
        for (int k = 0; k < K; k++)
            C[j][i] += A[j][k] * B[k][i];
```

- **矩阵维度示意**：$C_{M \times N} = A_{M \times K} \times B_{K \times N}$。
- **问题诊断**：**这种实现有什么问题？**（What is the problem with this implementation?）
  - **算术强度过低——未能利用对 $A$ 和 $B$ 访问的时间局部性**（Low arithmetic intensity: does not exploit temporal locality in access to A and B）。当 $M, N, K$ 较大时，矩阵 $B$ 按列跨步访问会持续冲刷缓存，每计算一次乘加往往就要从慢速内存重新拉取元素。

---

### Slide 35 · 通过“分块（Blocking）”提升矩阵乘法的算术强度

![Slide 35：六重循环分块矩阵乘法代码与子块高亮图——每次计算 C 的一个子块，同时让所需的 A、B 子块驻留在高速缓存中](/assets/slides/lec09/slide-35.jpg)

**通过“分块”提升算术强度**（Increasing arithmetic intensity by "blocking"）：

```c
float A[M][K];
float B[K][N];
float C[M][N];

// compute C += A * B
#pragma omp parallel for
for (int jblock = 0; jblock < M; jblock += BLOCKSIZE_J)
    for (int iblock = 0; iblock < N; iblock += BLOCKSIZE_I)
        for (int kblock = 0; kblock < K; kblock += BLOCKSIZE_K)
            for (int j = 0; j < BLOCKSIZE_J; j++)
                for (int i = 0; i < BLOCKSIZE_I; i++)
                    for (int k = 0; k < BLOCKSIZE_K; k++)
                        C[jblock+j][iblock+i] += A[jblock+j][kblock+k] * B[kblock+k][iblock+i];
```

- **核心思想**（Idea）：当所需的 $A$ 子块（`BLOCKSIZE_J × BLOCKSIZE_K`）与 $B$ 子块（`BLOCKSIZE_K × BLOCKSIZE_I`）**驻留在高速缓存中**时，一气呵成算出 $C$ 子块（`BLOCKSIZE_J × BLOCKSIZE_I`）的部分累加结果（假设 `BLOCKSIZE` 的选取能确保 $A, B, C$ 的当前子块同时容身于缓存之内）。
- **自测思考题**（Self check）：**分块尺寸 `BLOCKSIZE` 是越大越好吗？为什么？**
  - **分析**：**不是越大越好**。在未超过缓存容量上限之前，增大 `BLOCKSIZE` 可以让每个加载进缓存的元素参与更多次乘加（算术强度随块边长 $B$ 线性增长，约 $\propto B$）；但一旦三块工作集总大小（$B_J B_K + B_K B_I + B_J B_I$）超出缓存容量，就会引发剧烈的容量缺失与缓存颠簸（thrashing），性能断崖式下跌；此外过大的分块还可能减少外层可供多核并行分配的块数，引发负载不均。

---

### Slide 36 · 多级层次化分块矩阵乘法（适配多级缓存层次）

![Slide 36：九重循环的多级层次化分块矩阵乘法代码——外层面向 L2 缓存分块，中层面向 L1 缓存分块，内层为微核循环](/assets/slides/lec09/slide-36.jpg)

**层次化分块矩阵乘法**（Hierarchical blocked matrix mult）：

```c
float A[M][K];
float B[K][N];
float C[M][N];

// compute C += A * B
#pragma omp parallel for
for (int jblock2 = 0; jblock2 < M; jblock2 += L2_BLOCKSIZE_J)
    for (int iblock2 = 0; iblock2 < N; iblock2 += L2_BLOCKSIZE_I)
        for (int kblock2 = 0; kblock2 < K; kblock2 += L2_BLOCKSIZE_K)
            for (int jblock1 = 0; jblock1 < L2_BLOCKSIZE_J; jblock1 += L1_BLOCKSIZE_J)
                for (int iblock1 = 0; iblock1 < L2_BLOCKSIZE_I; iblock1 += L1_BLOCKSIZE_I)
                    for (int kblock1 = 0; kblock1 < L2_BLOCKSIZE_K; kblock1 += L1_BLOCKSIZE_K)
                        for (int j = 0; j < BLOCKSIZE_J; j++)
                            for (int i = 0; i < BLOCKSIZE_I; i++)
                                for (int k = 0; k < BLOCKSIZE_K; k++)
                                    ...
```
（注：原幻灯片中层循环上界简写为 `L1_BLOCKSIZE_*`，完整语义为在当前 L2 块内按 `L1_BLOCKSIZE_*` 步长切分。）

- **设计目标**：充分利用现代处理器的**多级存储层次**（DRAM → L3 → L2 → L1），在每一级存储边界都最大化算术强度（Exploit multiple levels of memory hierarchy: increase arithmetic intensity when considering multiple levels of memory hierarchy）。
- **补充说明**：代码中**尚未展示最内一层面向寄存器局部性（register locality）的最终级分块**（Not shown: final level of "blocking" for register locality…）。

---

### Slide 37 · 向量化分块矩阵乘法（方案 1）：沿 `i` 维向量化

![Slide 37：向量化分块矩阵乘法方案 1——在块内对 i 循环按 SIMD_WIDTH 步进，广播 A 的标量元素并与 B 的连续水平向量做乘加，累加至 C 的向量寄存器](/assets/slides/lec09/slide-37.jpg)

**向量化、分块稠密矩阵乘法（1）**（Vectorized, blocked dense matrix multiplication (1)）——考察单个子块内部的 SIMD 并行性（Consider SIMD parallelism within a block）：

```c
...
for (int j = 0; j < BLOCKSIZE_J; j++) {
    for (int i = 0; i < BLOCKSIZE_I; i += SIMD_WIDTH) {
        simd_vec C_accum = vec_load(&C[jblock+j][iblock+i]);
        for (int k = 0; k < BLOCKSIZE_K; k++) {
            // C = A*B + C
            simd_vec A_val = splat(&A[jblock+j][kblock+k]); // 将单个标量元素广播填满整个向量寄存器
            simd_muladd(A_val, vec_load(&B[kblock+k][iblock+i]), C_accum);
        }
        vec_store(&C[jblock+j][iblock+i], C_accum);
    }
}
```

- **图解**：在子块 $C$ 中一次处理一行上的 `SIMD_WIDTH` 个连续元素（红色短横条）；`k` 循环推进时，依次从 $A$ 的第 $j$ 行取标量广播（小红点），与 $B$ 中对应第 $k$ 行的连续 `SIMD_WIDTH` 个元素（红色短横条，沿粉色竖带向下扫描）执行向量乘加（FMA）。
- **优缺点权衡**：
  - **策略**：向量化 `i` 循环（Vectorize `i` loop）。
  - **优点（Good）**：同步改善了对矩阵 $B$ 访问的**空间局部性**（沿行连续加载 `SIMD_WIDTH` 个元素，告别标量按列跨步）。
  - **缺点（Bad）**：内层工作集扩大了 `SIMD_WIDTH` 倍，而且在 `k` 维推进时仍然以较大行跨步遍历矩阵 $B$（working set increased by `SIMD_WIDTH`, still walking over B in large steps）。

---

### Slide 38 · 向量化分块矩阵乘法（方案 2）：预转置 $B$ 并沿最内层 `k` 维向量化

![Slide 38：向量化分块矩阵乘法方案 2——当 i 维度很小时将 B 块预转置为 B^T，在最内层 k 循环对 A 的行向量与 B^T 的行向量做 simd_dot 点积](/assets/slides/lec09/slide-38.jpg)

**向量化、分块稠密矩阵乘法（2）**（Vectorized, blocked dense matrix multiplication (2)）：

```c
...
for (int j = 0; j < BLOCKSIZE_J; j++)
    for (int i = 0; i < BLOCKSIZE_I; i++) {
        float C_scalar = C[jblock+j][iblock+i];
        // C_scalar += dot(row of A, row of B^T)
        for (int k = 0; k < BLOCKSIZE_K; k += SIMD_WIDTH) {
            C_scalar += simd_dot(vec_load(&A[jblock+j][kblock+k]),
                                 vec_load(&Btrans[iblock+i][kblock+k]));
        }
        C[jblock+j][iblock+i] = C_scalar;
    }
```

- **适用场景**：**假设 `i` 维度非常小**（图中 $C$ 块与 $B^\top$ 块均呈现狭长条状）。此时前面的方案（1）无法填满 SIMD 宽度、效果很差（Assume `i` dimension is small. Previous vectorization scheme (1) would not work well.）。
- **关键变换**：
  1. **预先转置 $B$ 的子块**：将 $B$ 子块拷贝至临时缓冲区并转置为 $B^\top$（Pre-transpose block of B: copy block of B to temp buffer in transposed form）；
  2. **向量化最内层 `k` 循环**：沿共享维度 `k` 从 $A$ 和 $B^\top$ 连续加载向量并执行 `simd_dot` 向量点积，累加回单个标量 `C_scalar`。

---

### Slide 39 · 向量化分块矩阵乘法（方案 3）：二维寄存器外积微核（转置 $A$ 与 $C$）

![Slide 39：向量化分块矩阵乘法方案 3——将 A、C 预转置为 A^T、C^T，在寄存器中常驻 SIMD_WIDTH × SIMD_WIDTH 的 C^T 累加器阵列，通过外积更新最大化数据复用](/assets/slides/lec09/slide-39.jpg)

**向量化、分块稠密矩阵乘法（3）**（Vectorized, blocked dense matrix multiplication (3)）：

```c
// assume blocks of A and C are pre-transposed as Atrans and Ctrans
// 假设 A 与 C 的子块已预转置为 Atrans 和 Ctrans（即计算 C^T += B^T * A 等价形式，图中 C^T = A^T × B 维度对应 BLOCKSIZE_I × BLOCKSIZE_J）
for (int j = 0; j < BLOCKSIZE_J; j += SIMD_WIDTH) {
    for (int i = 0; i < BLOCKSIZE_I; i += SIMD_WIDTH) {
        simd_vec C_accum[SIMD_WIDTH];
        for (int k = 0; k < SIMD_WIDTH; k++) // 为 C^T 中一块 SIMD_WIDTH × SIMD_WIDTH 的微块加载累加器
            C_accum[k] = vec_load(&Ctrans[iblock+i+k][jblock+j]);

        for (int k = 0; k < BLOCKSIZE_K; k++) {
            simd_vec bvec = vec_load(&B[kblock+k][iblock+i]);
            for (int kk = 0; kk < SIMD_WIDTH; kk++) // 最内层循环各次迭代彼此无数据依赖
                simd_muladd(vec_load(&Atrans[kblock+k][jblock+j]), splat(bvec[kk]), C_accum[kk]);
        }

        for (int k = 0; k < SIMD_WIDTH; k++)
            vec_store(&Ctrans[iblock+i+k][jblock+j], C_accum[k]);
    }
}
```

- **核心精妙之处**（图解与寄存器级算术强度）：
  - 在寄存器中同时常驻一个 $\text{SIMD\_WIDTH} \times \text{SIMD\_WIDTH}$ 的输出微块（`C_accum[SIMD_WIDTH]`，对应图示 $C^\top$ 左上角的深红色大方块）；
  - 每推进一格 `k`，只需从 $B$ 加载一条 `SIMD_WIDTH` 向量（`bvec`）并从 $A^\top$ 加载一条 `SIMD_WIDTH` 向量，即可通过 `kk` 循环执行 **`SIMD_WIDTH` 次独立的向量 FMA 外积累加**，一次性更新全部 $\text{SIMD\_WIDTH}^2$ 个输出元素；
  - 既实现了 $A^\top$、$B$、$C^\top$ 的**全连续行访问**，又彻底消除了最内层循环的数据依赖（便于硬件指令级并行与流水线发射），同时把寄存器级算术强度提升了 $O(\text{SIMD\_WIDTH})$ 倍。

---

### Slide 40 · 单一 DNN 内不同层的张量形状剧变：库开发者的噩梦

![Slide 40：MobileNet 主干网络各层尺寸表（Table 1）——输入空间分辨率从 224×224 骤降至 7×7 再到 1×1，通道数从 3 暴增至 1024，且穿插深度卷积与逐点卷积](/assets/slides/lec09/slide-40.jpg)

**同一个深度神经网络的不同网络层，往往需要截然不同的调度策略（因为对应的矩阵维度大相径庭）**（Different layers of a single DNN may benefit from unique scheduling strategies (different matrix dimensions)）。

- **表 1：MobileNet 主干网络架构（Table 1. MobileNet Body Architecture）**：

| 层类型 / 步长（Type / Stride） | 滤波器形状（Filter Shape） | 输入尺寸（Input Size） |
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
| $5 \times$ (`Conv dw / s1`, `Conv / s1`) | $3 \times 3 \times 512\text{ dw}$；$1 \times 1 \times 512 \times 512$ | $14 \times 14 \times 512$ |
| `Conv dw / s2` | $3 \times 3 \times 512\text{ dw}$ | $14 \times 14 \times 512$ |
| `Conv / s1` | $1 \times 1 \times 512 \times 1024$ | $7 \times 7 \times 512$ |
| `Conv dw / s2` | $3 \times 3 \times 1024\text{ dw}$ | $7 \times 7 \times 1024$ |
| `Conv / s1` | $1 \times 1 \times 1024 \times 1024$ | $7 \times 7 \times 1024$ |
| `Avg Pool / s1` | `Pool 7 × 7` | $7 \times 7 \times 1024$ |
| `FC / s1` | $1024 \times 1000$ | $1 \times 1 \times 1024$ |
| `Softmax / s1` | `Classifier` | $1 \times 1 \times 1000$ |

- **左侧核心批注**：
  - 请留意该网络中各层权重与激活值的尺寸变化（并结合现代处理器的 SIMD 宽度来思考）：浅层空间大（$224 \times 224$）但输入通道极窄（仅 $3$ 通道，远小于 SIMD 宽度）；深层通道极宽（$512 \sim 1024$）但空间尺寸极小（仅 $7 \times 7$ 甚至 $1 \times 1$）；并且交错出现深度卷积（`dw`，通道间不混合）与 $1 \times 1$ 逐点卷积。
  - **“对于算子库开发者而言，简直是一场噩梦！”**（Ug for library implementers!）——没有任何单一静态分块与向量化策略能同时跑满所有层。

---

## 六、工业级矩阵乘法与卷积实现生态：隐式 GEMM、CUTLASS、Triton、ThunderKittens 与 cuDNN（Slides 41–54）

### Slide 41 · 章节导入：矩阵乘法实现体系

![Slide 41：章节过渡页——Matrix multiplication implementations](/assets/slides/lec09/slide-41.jpg)

**矩阵乘法的工程实现**（Matrix multiplication implementations）。本节从隐式 GEMM（Implicit GEMM）出发，逐一介绍现代 GPU/AI 芯片上的高性能内核开发原语、编程框架与底层算子库。

---

### Slide 42 · 优化思路：不物化完整展开矩阵——朴素“隐式 GEMM”

![Slide 42：NVIDIA 朴素隐式 GEMM 三重循环代码与卷积-GEMM 维度索引映射图——通过 gemm_m、gemm_n、gemm_k 实时反算张量坐标 (n, h, w, c) 与 (k, r, s, c) 直接索引原张量](/assets/slides/lec09/slide-42.jpg)

**优化：不显式物化完整展开矩阵（“隐式 GEMM” / Implicit GEMM）**（Optimization: do not materialize full matrix ("implicit gemm")，图片来源：NVIDIA）：

- **左侧说明**：这是一个尚未加入分块的朴素实现，它不再构造完整的 $NPQ \times RSC$ 展开矩阵，而是通过下标换算直接索引原始的输入权重张量与激活张量（This is a naive implementation that does not perform blocking, but indexes into input weight and activation tensors）。
- **符号对照表**（Symbol reference）：滤波器空间支集 $R \times S$；输入通道数 $C$；滤波器数量 $K$；批处理大小 $N$。
- **右侧映射与三重循环代码**（`GEMM TRIPLE NEST LOOP` & `CONVOLUTION MAPPED TO GEMM`）：
  - 矩阵维度定义：`GEMM_M = NPQ`，`GEMM_N = K`，`GEMM_K = RSC`；
  - 数学等价式：
    $$C[\text{gemm\_m}, \text{gemm\_n}] = \sum_{\text{gemm\_k}=0}^{RSC-1} A[\text{gemm\_m}, \text{gemm\_k}] \cdot B[\text{gemm\_k}, \text{gemm\_n}]$$

```cpp
int GEMM_M = N * P * Q;
int GEMM_N = K;
int GEMM_K = R * S * C;

for (int gemm_m = 0; gemm_m < GEMM_M; ++gemm_m) {
    for (int gemm_n = 0; gemm_n < GEMM_N; ++gemm_n) {
        int n = gemm_m / (P * Q);
        int npq_residual = gemm_m % (P * Q);
        int p = npq_residual / Q;
        int q = npq_residual % Q;

        Accumulator accum = 0;
        for (int gemm_k = 0; gemm_k < GEMM_K; ++gemm_k) {
            int k = gemm_n;
            int crs_residual = gemm_k / C;
            int r = crs_residual / S;
            int s = crs_residual % S;
            int c = gemm_k % C;

            int h = h_bar(p, r);
            int w = w_bar(q, s);

            ElementA a = activation_tensor.at({n, h, w, c});
            ElementB b = filter_tensor.at({k, r, s, c});
            accum += a * b;
        }
        C[gemm_m * K + gemm_n] = accum;
    }
}
```

---

### Slide 43 · 进阶隐式 GEMM：仅在 GPU 片上共享内存中按块物化子矩阵

![Slide 43：基于 GPU 共享内存的分块隐式 GEMM 架构图——全局内存中仅存原始四维激活张量 x，每次仅在片上 Shared Memory 中动态拼装出 GEMM-A 的一个小蓝块与 GEMM-B 的小黄块相乘累加到 GEMM-C 的小绿块](/assets/slides/lec09/slide-43.jpg)

**优化：不物化完整矩阵（基于片上共享内存的分块“隐式 GEMM”）**（Optimization: do not materialize full matrix ("implicit gemm")，图片来源：NVIDIA）：

- **更优实现方案**（Better implementation）：**每次仅在 GPU 片上“共享内存（shared memory）”中按需物化卷积展开矩阵的一个子块（sub-block）**。
- **两大核心优势**：
  - **不需要任何额外的片外（off-chip）存储空间**，并且**不会增加所需的 DRAM 访存流量**（Does not require additional off-chip storage and does not increase required DRAM traffic）；
  - 可以直接复用高度调优的**共享内存级 GEMM 例程**来完成子块矩阵乘法（参见 **CUTLASS**）。
- **前向传播（Forward Propagation, Fprop）张量与维度**：
  - $y = \text{CONV}(x, w)$：`x[N, H, W, C]`（4D 激活张量，常驻 Global Memory）、`w[K, R, S, C]`（4D 滤波器张量）、`y[N, P, Q, K]`（4D 输出张量）；
  - `GEMM-M = NPQ`，`GEMM-N = K`，`GEMM-K = RSC`；
  - 图中虚线框 `GEMM-A` 表示逻辑上的卷积矩阵并不存在于全局内存中，而是每次将一小块蓝色子矩阵拼装进片上 Shared Memory，与右侧黄色 `GEMM-B` 子块相乘并累加至绿色 `GEMM-C` 输出子块。
- **符号对照表**（Symbol reference）：输出尺寸 $P \times Q$；滤波器空间支集 $R \times S$；输入通道数 $C$；滤波器数量（输出通道数）$K$；批处理大小 $N$。

---

### Slide 44 · NVIDIA CUTLASS：自定义高性能 DNN 层的模板原语库

![Slide 44：NVIDIA CUTLASS GitHub 仓库（CUTLASS 2.8）页面截图与核心原语列表](/assets/slides/lec09/slide-44.jpg)

**NVIDIA CUTLASS**：

- **定位**：用于编写自定义高性能 DNN 算子层的基础原语与构建模块——尤其适用于那些尚未被 cuDNN 深度手工调优的**非常规张量尺寸**（Basic primitives/building block for implementing your custom high performance DNN layers, e.g., unusual sizes that haven't been heavily tuned by cuDNN）。
- **左侧 GitHub 仓库简介（CUTLASS 2.8）**：CUTLASS 是一套 CUDA C++ 模板抽象集合，采用与 cuBLAS / cuDNN 相同的层次化分块分解与数据搬运设计，将“活动部件”解耦为线程级（thread-wide）、线程束级（warp-wide）、线程块级（block-wide）与设备级（device-wide）可复用 C++ 模板组件，支持自定义分块大小、数据类型与算法策略。
- **核心内置原语**：
  - 高速（片上共享内存级）GEMM（Fast (in-shared memory) GEMM）
  - 高速 WARP 级 GEMM（Fast WARP level GEMMs）
  - 用于高速块加载与张量索引的迭代器（Iterators for fast block loading/tensor indexing）
  - 张量归约原语（Tensor reductions）
  - 等等（Etc.）

---

### Slide 45 · Triton（一）：面向 GPU 块级编程的张量语言

![Slide 45：Triton 编程模型概述与简洁的伪代码分块矩阵乘法示例](/assets/slides/lec09/slide-45.jpg)

**Triton**：

- **核心特性**：
  - 提供对张量加载/存储（load/store tensors）操作的原生语言级支持；
  - 显式将数据“块（blocks）”加载到 GPU 共享内存中；
  - 在这些数据块上执行高吞吐的数据并行运算。
- **简洁的分块矩阵乘法示意**（A simple blocked matrix multiplication）：

```python
# Do in parallel（并行执行）
for m in range(0, M, BLOCK_SIZE_M):
    # Do in parallel（并行执行）
    for n in range(0, N, BLOCK_SIZE_N):
        acc = zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=float32)
        for k in range(0, K, BLOCK_SIZE_K):
            a = A[m : m+BLOCK_SIZE_M, k : k+BLOCK_SIZE_K]
            b = B[k : k+BLOCK_SIZE_K, n : n+BLOCK_SIZE_N]
            acc += dot(a, b)
        C[m : m+BLOCK_SIZE_M, n : n+BLOCK_SIZE_N] = acc
```

---

### Slide 46 · Triton（二）：完整两级分块矩阵乘法参考实现

![Slide 46：完整的 Triton @triton.jit matmul_kernel 参考代码——包含面向 L2 缓存复用的分组程序 ID 映射、边界掩码加载、FP32 累加、可选激活函数融合与结果写回](/assets/slides/lec09/slide-46.jpg)

**Triton 完整参考实现：两级分块（L2 分组调度 + 块内共享内存/寄存器分块）**（Full Triton reference implementation: two levels of blocking）：

```python
@triton.jit
def matmul_kernel(
    # 矩阵指针
    a_ptr, b_ptr, c_ptr,
    # 矩阵维度
    M, N, K,
    # 步长变量（沿某维度前进 1 个元素时指针的增量）
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    # 编译期元参数（Meta-parameters）
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    ACTIVATION: tl.constexpr
):
    """计算矩阵乘法 C = A x B；A 形状为 (M, K)，B 为 (K, N)，C 为 (M, N)"""
    # 1. 将程序 ID `pid` 映射到对应的 C 子块；采用分组排序（grouped ordering）以提升 L2 缓存数据复用
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # 2. 添加整数界假设，辅助后端优化访存地址偏移计算
    tl.assume(pid_m >= 0)
    tl.assume(pid_n >= 0)
    tl.assume(stride_am > 0)
    tl.assume(stride_ak > 0)
    tl.assume(stride_bn > 0)
    tl.assume(stride_bk > 0)
    tl.assume(stride_cm > 0)
    tl.assume(stride_cn > 0)

    # 3. 构造 A、B 首个子块的二维指针块（沿 K 维迭代推进）
    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    # 4. 沿 K 维分块迭代，在 FP32 累加器中累计乘积以保证数值精度
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        # 加载下一块 A 与 B，利用掩码检查 K 维越界并补 0
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
        accumulator = tl.dot(a, b, accumulator)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    # 趁累加器仍驻留于寄存器且为 FP32 时，可直接融合任意激活函数！
    if ACTIVATION == "leaky_relu":
        accumulator = leaky_relu(accumulator)
    c = accumulator.to(tl.float16)

    # 5. 带越界掩码将输出块写回 C
    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)
```

---

### Slide 47 · ThunderKittens：面向高阶 CUDA 开发者的瓦片（Tile）原语库

![Slide 47：ThunderKittens 架构图——左侧呈现 HBM→L2→Shared Memory→Register 存储金字塔及对应瓦片类型（rt<M,N> 与 st<M,N>），右侧展示基于共享多槽缓冲区的 Load/Store 异步搬运工作线程与 Compute 计算工作线程分工协作](/assets/slides/lec09/slide-47.jpg)

**ThunderKittens**（斯坦福 Hazy Research 团队开发的轻量级 CUDA 瓦片原语库）：

- **定位与目标**：
  - 一套提供实用瓦片级（tile-based）编程原语的 CUDA 库；
  - 专为高阶系统开发者（CS149 级别的工程师！）打造，大幅提高手写分块高性能 CUDA 代码的生产力：
    - 支持瓦片（tiles）的**异步加载与存储**（Async load/store of tiles）；
    - 内置对**高级内存布局**的支持（如分块瓦片、防 Bank 冲突的交错/Swizzled 布局等，blocked tiles, interleaved elements, etc.）。
- **底部架构图详解**：
  - **左侧存储金字塔（以 H100 为例）与瓦片抽象**：
    - **寄存器（Reg）**：64 KB、**130 TB/s** → **Tensor Core 寄存器瓦片**（`rt<M, N>`）；
    - **共享内存（Shared）**：227 KB、**33 TB/s** → **交错排布共享瓦片**（Swizzled shared tiles，`st<M, N>`）；
    - **L2 缓存（L2 Cache）**：50 MB、**12 TB/s**；
    - **高带宽显存（HBM）**：80 GB、**3 TB/s** → **全局张量**（Global Tensors）。
  - **右侧生产者-消费者（Warp Specialization）流水线**：
    - **加载与存储工作线程（Load and store workers）**：通过同步/异步原语在 HBM 与共享内存多槽缓冲区（Inputs 槽位 `0, 1, 2` 与 Output 槽位 `0, 1, 2`）间搬运数据，例如同步加载 `load(k_smem[0], K_global, idx0)`、TMA 异步预取 `tma::load_async(k_smem[1], K_global, idx1, bar)` 以及异步写回 `tma::store_async(O_global, o_smem, idx1)`；
    - **计算工作线程（Compute workers）**：在共享内存与寄存器瓦片上以类 PyTorch 的简洁语法执行计算，例如声明寄存器瓦片 `rt_fl<16, kv_height> attn_t;`、调用 Tensor Core 从 SMEM 到寄存器执行矩阵乘 `warpgroup::mm_ABt(attn_t, q_smem[workid], k_smem[0]);`、调用非 Tensor Core 向量单元执行逐元素指数 `exp(attn_t, attn_t);`。

---

### Slide 48 · 回顾 NVIDIA V100 GPU 架构：海量并行单元需要海量并行工作

![Slide 48：NVIDIA V100 GPU（80 个 SM）芯片结构图——包含 80 个流式多处理器、6 MB L2 缓存以及经由 4096-bit 900 GB/s 总线连接的 16 GB HBM 显存](/assets/slides/lec09/slide-48.jpg)

**回顾：NVIDIA V100 GPU（80 个 SM）**（Recall: NVIDIA V100 GPU (80 SMs)）：

- **硬件规格图示**：
  - 芯片上整齐排布着 **80 个流式多处理器（SM）**（图中为 $8 \times 10$ 阵列），每个 SM 内部包含大量标量执行单元与专用 Tensor Core；
  - 共享 **6 MB L2 缓存**（L2 Cache）；
  - 经由 **4096-bit 位宽、900 GB/sec 带宽**的高速接口连接 **16 GB GPU 显存（HBM）**。
- **核心警示**（右侧文字）：
  - 拥有如此众多的处理单元和 Tensor Core；
  - **需要“极其庞大的并行工作量”才能真正填满整台机器**（Need "a lot of parallel work" to fill the machine）。

---

### Slide 49 · “工作量越大，实测性能越高”：卷积吞吐随批大小与维度变化的实证曲线

![Slide 49：前向卷积吞吐（TFLOPS）随批大小 N、输出空间尺寸 P×Q、输入通道数 C 与卷积核尺寸 R×S 变化的双折线图，以及 N=1 与 N=32 输出张量规模对比](/assets/slides/lec09/slide-49.jpg)

**“更多工作量”带来更高的实际算力吞吐**（Higher performance with "more work"）：

- **两个规模对比算例**（左上）：
  - **$N=1, P=Q=64$ 情形**：$64 \times 64 \times 128 \times 1 = 524\text{K}$ 个输出元素 $= \mathbf{2\text{ MB}}$ 输出数据（`float32`）；
  - **$N=32, P=Q=256$ 情形**：$256 \times 256 \times 128 \times 32 = 256\text{M}$ 个输出元素 $= \mathbf{1\text{ GB}}$ 输出数据（`float32`）。
- **两张前向卷积实测性能曲线解读**：
  1. **左图（固定 $C=128, K=128, R=S=3$，横轴为批大小 $N \in [2^0, 2^8]$，纵轴为 TFLOPS）**：
     - 当空间尺寸较小（$P=Q=64$，绿线）且单样本推理（$N=1$）时，GPU 吞吐暴跌至仅约 **21 TFLOPS**（算力严重吃不饱）；随着批大小 $N$ 增至 $32$（$2^5$），吞吐一路爬升并稳定在约 **85 TFLOPS** 峰值平台；
     - 当空间尺寸足够大（$P=Q=256$，黑线）时，即使 $N=1$ 也能达到约 **80 TFLOPS** 并迅速饱和至 **85 TFLOPS**（红线 $P=Q=128$ 居中，从约 63 TFLOPS 升至 85 TFLOPS）。
  2. **右图（固定 $H=W=256, K=256, N=1$，横轴为输入通道数 $C \in [2^5, 2^{10}]$，不同曲线对应滤波器尺寸 $R=S \in \{1, 3, 5, 7\}$）**：
     - 对于 $R=S=3, 5, 7$，在 $C \ge 128$（$2^7$）后均迅速饱和至 **85+ TFLOPS**；
     - 而对于 $1 \times 1$ 卷积（$R=S=1$，绿线），由于每个输出元素对应的乘加次数大幅减少、算术强度偏低，吞吐始终明显低于大核卷积（$C=32$ 时仅约 15 TFLOPS，即使 $C=1024$ 也仅升至约 56 TFLOPS）。

---

### Slide 50 · 也可以直接手写七重卷积循环

![Slide 50：批处理卷积层的直接七重嵌套 C 循环代码，说明除了映射为 GEMM 外也可直接实现循环嵌套](/assets/slides/lec09/slide-50.jpg)

**直接实现**（Direct implementation）：

```c
float input[IMAGE_BATCH_SIZE][INPUT_HEIGHT][INPUT_WIDTH][INPUT_DEPTH];          // 输入激活值
float output[IMAGE_BATCH_SIZE][INPUT_HEIGHT][INPUT_WIDTH][LAYER_NUM_FILTERS];   // 输出激活值
float layer_weights[LAYER_NUM_FILTERS][LAYER_CONVY][LAYER_CONVX][INPUT_DEPTH];
float layer_biases[LAYER_NUM_FILTERS];

// assumes convolution stride is 1（假设卷积步长为 1）
for (int img = 0; img < IMAGE_BATCH_SIZE; img++)        // 遍历批次中的每张图像
    for (int j = 0; j < INPUT_HEIGHT; j++)
        for (int i = 0; i < INPUT_WIDTH; i++)
            for (int f = 0; f < LAYER_NUM_FILTERS; f++) { // 遍历所有输出通道
                float tmp = layer_biases[f]; // 原片印刷为 layer_biases[LAYER_NUM_FILTERS]
                for (int kk = 0; kk < INPUT_DEPTH; kk++)       // 汇总所有输入通道的滤波响应
                    for (int jj = 0; jj < LAYER_FILTER_Y; jj++) // 空间卷积（Y）
                        for (int ii = 0; ii < LAYER_FILTER_X; ii++) // 空间卷积（X，原片笔误为 ii+）
                            tmp += layer_weights[f][jj][ii][kk] * input[img][j+jj][i+ii][kk];
                output[img][j][i][f] = tmp;
            }
```

- **底部文字**：**或者你也可以干脆自己直接实现这套卷积循环嵌套**（Or you can just directly implement this loop nest directly yourself）——这也是许多专用直接卷积内核（Direct Convolution）及硬件加速器代码的起点。

---

### Slide 51 · 厂商底层芯片库为关键 DNN 层提供极致性能实现

![Slide 51：三大硬件厂商底层 DNN 算子库与目标芯片对应图——NVIDIA cuDNN 对应 GPU、Intel oneAPI DNNL 对应多核 CPU、AWS NKI 对应自研 AI 芯片](/assets/slides/lec09/slide-51.jpg)

**底层芯片库为关键 DNN 层提供高性能实现**（Low-level chip libraries offer high-performance implementations of key DNN layers）：

图中并列展示了三套典型硬件平台及其官方底层算子库：

1. **NVIDIA cuDNN** $\longrightarrow$ 面向 **NVIDIA GPU**（图中为 SXM 形态数据中心 GPU）；
2. **Intel oneAPI Deep Neural Network Library（oneDNN）** $\longrightarrow$ 面向 **Intel 多核 CPU**（图中芯片版图清晰标出多个 Core、Shared L3 Cache、Memory Controller、Queue、PCIe 与 Misc IO）；
3. **AWS NKI（Neuron Kernel Interface）** $\longrightarrow$ 面向 **AWS Trainium / Inferentia 定制 AI 芯片**（课程 [作业 4](../lab-asst4-trainium2/) 即基于 Trainium2 与 NKI 展开实战）。

---

### Slide 52 · 高层深度学习框架的标准化算子接口（以 PyTorch 为例）

![Slide 52：PyTorch 官方文档中 Convolution Layers、Normalization Layers 与 Transformer Layers 的 API 列表截图](/assets/slides/lec09/slide-52.jpg)

**提供关键 DNN 层高性能实现的算子库**（Libraries offering high-performance implementations of key DNN layers）：

幻灯片截取了 **PyTorch**（`torch.nn`）中三类最核心的标准层接口文档：

- **卷积层（Convolution Layers）**：`nn.Conv1d`、`nn.Conv2d`、`nn.Conv3d`、`nn.ConvTranspose1d/2d/3d`（转置卷积）以及延迟初始化版本 `nn.LazyConv1d/2d/3d`、`nn.LazyConvTranspose1d/2d`。
- **归一化层（Normalization Layers）**：`nn.BatchNorm1d/2d/3d`、`nn.LazyBatchNorm1d/2d/3d`、`nn.GroupNorm`、`nn.SyncBatchNorm`、`nn.InstanceNorm1d/2d/3d` 与 `nn.LazyInstanceNorm1d/2d`。
- **Transformer 层（Transformer Layers）**：`nn.Transformer`、`nn.TransformerEncoder`、`nn.TransformerDecoder`、`nn.TransformerEncoderLayer`、`nn.TransformerDecoderLayer`。

---

### Slide 53 · 软件栈调用链：从高层框架到底层 GPU 内核

![Slide 53：深度学习软件栈分层架构图——左侧 PyTorch 高层卷积算子通过箭头派发至中间层的 NVIDIA cuDNN 或 Triton 内核，最终映射到右侧 NVIDIA GPU 硬件执行](/assets/slides/lec09/slide-53.jpg)

**高层框架与底层内核库的衔接**（Libraries offering high-performance implementations of key DNN layers）：

- 开发者在高层只需调用 **PyTorch** 的统一算子接口（如 `nn.Conv2d`）；
- 框架后端根据算子类型、张量形状与编译配置，将其派发（dispatch）至 **NVIDIA cuDNN** 闭源手调内核库或 **Triton** 编译生成的自定义内核；
- 最终在底层 **NVIDIA GPU** 硬件上高效执行。

---

### Slide 54 · 实例剖析：cuDNN 前向卷积 API 与八大可选算法

![Slide 54：cuDNN cudnnConvolutionForward 函数签名（红框标出输入张量描述符 xDesc 与算法枚举 algo）及八种可选卷积算法官方文档说明](/assets/slides/lec09/slide-54.jpg)

**实例：cuDNN 卷积**（Example: CUDNN convolution）：

```c
cudnnStatus_t cudnnConvolutionForward(
    cudnnHandle_t                   handle,
    const void                      *alpha,
    const cudnnTensorDescriptor_t   xDesc,   // [红框高亮] 输入张量描述符（含形状、数据类型与内存布局）
    const void                      *x,
    const cudnnFilterDescriptor_t   wDesc,
    const void                      *w,
    const cudnnConvolutionDescriptor_t convDesc,
    cudnnConvolutionFwdAlgo_t       algo,    // [红框高亮] 指定底层执行的卷积算法
    void                            *workSpace,
    size_t                          workSpaceSizeInBytes,
    const void                      *beta,
    const cudnnTensorDescriptor_t   yDesc,
    void                            *y)
```

- **可选卷积算法列表（Possible algorithms）**（完整对应官方 `cudnnConvolutionFwdAlgo_t` 枚举说明）：
  1. **`CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM`**：将卷积表达为矩阵乘法，但**并不显式在内存中构造**保存输入张量展开数据的矩阵；
  2. **`CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM`**：同样不显式构造展开矩阵，但会使用少量额外显存工作区（workspace）**预先计算索引表**，以加速输入矩阵的隐式寻址构造；
  3. **`CUDNN_CONVOLUTION_FWD_ALGO_GEMM`**：将卷积表达为**显式矩阵乘法**，需要较大的工作区显存来存放展开后的输入数据矩阵；
  4. **`CUDNN_CONVOLUTION_FWD_ALGO_DIRECT`**：采用**直接卷积**算法计算（不显式也不隐式地转化为矩阵乘法）；
  5. **`CUDNN_CONVOLUTION_FWD_ALGO_FFT`**：利用**快速傅里叶变换**（FFT）将空间卷积转为频域逐点乘积，需要较大工作区存放中间频域结果；
  6. **`CUDNN_CONVOLUTION_FWD_ALGO_FFT_TILING`**：基于分块（tiling）的 FFT 卷积算法，同样需要可观的工作区，但在大尺寸图像上比常规 `FFT` 占用更少显存；
  7. **`CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD`**：利用 **Winograd 最小滤波变换**减少小卷积核（如 $3 \times 3$）的乘法次数，需要适中大小的工作区存放中间结果；
  8. **`CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED`**：非融合版的 Winograd 变换卷积，可能需要较大的工作区保存中间变换张量。

---

## 七、算子融合深度剖析：卷积融合、行级 Softmax 与 FlashAttention（Slides 55–65）

### Slide 55 · 再次温习循环融合：消除中间结果的内存往返

![Slide 55：再次回顾循环融合示例——左侧 Program 1 为分离的 add/mul/add（算术强度 1/3），右侧 Program 2 为单循环融合版（算术强度 3/5）](/assets/slides/lec09/slide-55.jpg)

**再次回顾循环融合变换：将多个循环融合为一个循环以提升程序的算术强度**（Recall the loop fusion transformation: fuse multiple loops into one to increase a program's arithmetic intensity）。

这一页有意重现 Slide 09 的对比代码，为接下来进入 DNN 跨层算子融合做直接铺垫：
- **Program 1（未融合）**：`add(n, A, B, tmp1); mul(n, tmp1, C, tmp2); add(n, tmp2, D, E);`——每个算子每做 1 次浮点运算都要 2 读 1 写，整体算术强度仅 $1/3$；
- **Program 2（已融合）**：`E[i] = D[i] + (A[i] + B[i]) * C[i];`——每 3 次浮点运算仅需 4 读 1 写，整体算术强度提升至 $3/5$。

---

### Slide 56 · 算子之间的内存流量瓶颈：`Conv + Scale/Bias + Max Pool` 融合

![Slide 56：三算子串联与融合对比图——上方为未融合的 Conv → Scale/Bias → Max Pool 流水线，中间两段张量均为 N×H×W×K；下方为融合单算子 Conv + Scale/Bias + Max Pool，直接输出 N×H/2×W/2×K](/assets/slides/lec09/slide-56.jpg)

**算子之间的内存流量**（Memory traffic between operations）：

- **考虑如下典型算子序列**：
  $$\text{输入 }(N \times H \times W \times C) \xrightarrow{\text{Conv}} (N \times H \times W \times K) \xrightarrow{\text{Scale/Bias}} (N \times H \times W \times K) \xrightarrow{\text{Max Pool}} (N \times H/2 \times W/2 \times K)$$
- **未融合的巨大带宽浪费**：想象一下把 **1 GB** 的卷积输出写回主存，接着立刻从主存整块读回来只为了对每个数做一次简单的缩放加偏置（scale & bias），写回后再整块读回来做池化（pool）所消耗的内存带宽代价！（原片在此配有流泪表情）
- **更优的融合方案**（Better solution）：
  - 逐元素的 `[scale + bias]` 操作完全可以在卷积算出每一个输出元素的**瞬间就地完成**（此时该值正躺在寄存器中）；
  - 最大池化（`Max Pool`）的输出则可以在每算出一个 **$2 \times 2$ 空间输出块**后立刻取最大值生成，无需把完整的未池化大特征图写回片外内存！
  - 融合后的数据流直接变为单个复合算子：
    $$\text{输入 }(N \times H \times W \times C) \xrightarrow{\text{Conv + Scale/Bias + Max Pool}} (N \times H/2 \times W/2 \times K)$$
    片外写回流量直接缩减为原来的 **$1/4$**，并彻底省去中间两轮 $1\text{ GB}$ 级全量读写。

---

### Slide 57 · 代码实战：融合 `Scale/Bias` 与课堂思考题（融合 `2×2 Max Pool`）

![Slide 57：融合 Scale/Bias 的卷积代码——黄色高亮输出像素 (j, i) 两重循环，粉色高亮内层通道与空间卷积及末尾 tmp*scale+bias，底部提出如何通过分块黄色循环来融合 2×2 Max Pool 的课堂练习](/assets/slides/lec09/slide-57.jpg)

**将缩放与偏置（Scale/Bias）融合进卷积层**（Fusing scale/bias with conv layer）：

```c
float input[IMAGE_BATCH_SIZE][INPUT_HEIGHT][INPUT_WIDTH][INPUT_DEPTH];
float output[IMAGE_BATCH_SIZE][INPUT_HEIGHT][INPUT_WIDTH][LAYER_NUM_FILTERS];
float layer_weights[LAYER_NUM_FILTERS][LAYER_CONVY][LAYER_CONVX][INPUT_DEPTH];

// assumes convolution stride is 1
for (int img = 0; img < IMAGE_BATCH_SIZE; img++)        // 遍历批次中所有图像
    // [黄色高亮区域：外层空间输出像素循环]
    for (int j = 0; j < INPUT_HEIGHT; j++)
        for (int i = 0; i < INPUT_WIDTH; i++)           // 遍历所有输出像素
            for (int f = 0; f < LAYER_NUM_FILTERS; f++) { // 遍历所有输出通道
                // [粉色高亮区域：单输出元素的完整卷积与后处理]
                float tmp = 0.0f;
                for (int kk = 0; kk < INPUT_DEPTH; kk++)       // 汇总所有输入通道响应
                    for (int jj = 0; jj < LAYER_FILTER_Y; jj++) // 空间卷积（Y）
                        for (int ii = 0; ii < LAYER_FILTER_X; ii++) // 空间卷积（X，原片笔误为 ii+）
                            tmp += layer_weights[f][jj][ii][kk] * input[img][j+jj][i+ii][kk];
                output[img][j][i][f] = tmp * scale + bias; // 原地融合 scale 与 bias！
            }
```

- **课堂思考练习**（Exercise to class）：**如何进一步把紧随该层之后的 `Max Pool`（对输出矩阵中每块 $2 \times 2$ 区域取最大值）也融合进来？**
- **提示**（Hint）：**你应当如何对黄色高亮的 `(j, i)` 两层循环进行“分块（block）”？**
  - **解答思路**：将黄色循环按步长 $2$ 分块——外层写 `for (int j = 0; j < INPUT_HEIGHT; j += 2)` 与 `for (int i = 0; i < INPUT_WIDTH; i += 2)`，在确定输出通道 `f` 后，初始化 `float pool_max = -INFINITY;`，在内部新增两层小循环 `for (int dj = 0; dj < 2; dj++) for (int di = 0; di < 2; di++)` 依次算出该 $2 \times 2$ 块内 4 个像素的 `val = tmp * scale + bias` 并即时更新 `pool_max = max(pool_max, val)`，最后只向片外写回一个压缩后的值 `output[img][j/2][i/2][f] = pool_max;`。

---

### Slide 58 · 算子融合案例二：对矩阵逐行计算 Softmax（朴素 PyTorch 实现）

![Slide 58：行级 Softmax 数学定义与朴素 PyTorch 实现代码——五步独立张量运算共需读取 5MN+2M 个元素并写入 3MN+2M 个元素](/assets/slides/lec09/slide-58.jpg)

**另一个例子：对矩阵的每一行计算 Softmax**（Another example: softmax on rows of a matrix）：

- **符号与数学定义**：$\text{softmax}(S)$ 表示对矩阵 $S$ 的**每一行**分别求 Softmax。对于长度为 $B$ 的某一行向量 $\mathbf{x}$：
  $$\text{softmax}(\mathbf{x}) = \frac{f(\mathbf{x})}{l(\mathbf{x})}$$
  其中（减去行最大值 $m(\mathbf{x})$ 以防止指数数值溢出）：
  $$m(\mathbf{x}) = \max_i(\mathbf{x}_i)$$
  $$f(\mathbf{x}) = \begin{bmatrix} e^{x_1 - m(\mathbf{x})} & e^{x_2 - m(\mathbf{x})} & \cdots & e^{x_B - m(\mathbf{x})} \end{bmatrix}$$
  $$l(\mathbf{x}) = \sum_i f(\mathbf{x})_i = \sum_i e^{x_i - m(\mathbf{x})}$$
  （注：原幻灯片中 $f(\mathbf{x})$ 第二项下标印刷笔误为 $x_1$，数学上为 $x_2$。）
- **朴素 PyTorch 代码（Naive code）与访存统计**（矩阵尺寸 $M \times N$）：

```python
def naive_softmax(x):
    """使用原生 PyTorch 计算矩阵 X 的逐行 Softmax。
    减去每行最大值以避免指数溢出（平移不变性）。
    """
    # 读 MN 个元素；写 M 个元素
    x_max = x.max(dim=1)[0]
    # 读 MN + M 个元素；写 MN 个元素
    z = x - x_max[:, None]
    # 读 MN 个元素；写 MN 个元素
    numerator = torch.exp(z)
    # 读 MN 个元素；写 M 个元素
    denominator = numerator.sum(dim=1)
    # 读 MN + M 个元素；写 MN 个元素
    ret = numerator / denominator[:, None]
    # 总计：读取 5MN + 2M 个元素；写入 3MN + 2M 个元素
    return ret
```

- **性能病根**：每执行一步独立算子，都要把整张 $M \times N$ 大矩阵从主存完整读出或写回一遍，导致该问题的**算术强度极低**（The problem is that an entire $M \times N$ "matrix" is read/written from memory each step. So the problem has low arithmetic intensity.）。

---

### Slide 59 · 融合版行级 Softmax（Triton 实现）：读写流量骤降 4 倍

![Slide 59：朴素 PyTorch Softmax 与融合版 Triton softmax_kernel 对比——前者读 5MN+2M 写 3MN+2M，后者每行仅一次加载进片上 SRAM 完整算完后一次写回，总计仅读 MN 写 MN](/assets/slides/lec09/slide-59.jpg)

**行级 Softmax 对比：朴素实现 vs. 融合 Triton 内核**（Another example: softmax on rows of a matrix）：

- **左侧——朴素实现（Naive code）**：
  - 每次基本运算都往返片外显存，总访存量高达：**读取 $5MN + 2M$ 个元素，写入 $3MN + 2M$ 个元素**（合计 $8MN + 4M$ 次元素访存）。
- **右侧——“融合”实现（"Fused" implementation，Triton 代码）**：

```python
@triton.jit
def softmax_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols,
                   num_stages: tl.constexpr):
    # 当前程序的起始行号与跨步
    row_start = tl.program_id(0)
    row_step = tl.num_programs(0)
    for row_idx in tl.range(row_start, n_rows, row_step, num_stages=num_stages):
        # 红框高亮：单行完整融合流水线
        row_start_ptr = input_ptr + row_idx * input_row_stride
        # BLOCK_SIZE 取大于等于 n_cols 的最小 2 的幂，使一整行落入单个块中
        col_offsets = tl.arange(0, BLOCK_SIZE)
        input_ptrs = row_start_ptr + col_offsets
        # 将整行一次性加载到片上 SRAM（越界位置填 -inf）
        mask = col_offsets < n_cols
        row = tl.load(input_ptrs, mask=mask, other=-float('inf'))
        # 在片上寄存器/SRAM 内一气呵成完成：减最大值 -> 指数 -> 求和 -> 归一化除法
        row_minus_max = row - tl.max(row, axis=0)
        numerator = tl.exp(row_minus_max)
        denominator = tl.sum(numerator, axis=0)
        softmax_output = numerator / denominator
        # 将最终结果一次性写回 DRAM
        output_row_start_ptr = output_ptr + row_idx * output_row_stride
        output_ptrs = output_row_start_ptr + col_offsets
        tl.store(output_ptrs, softmax_output, mask=mask)
```

- **融合收益总结**：
  - **执行模式**：对每一行而言，**加载该行 $\longrightarrow$ 在片上算完该行的全部 Softmax 步骤 $\longrightarrow$ 写回该行**；
  - **访存量**：假设单行工作集能够装入片上存储（SRAM / 寄存器），则全程仅需**读取 $MN$ 个元素、写入 $MN$ 个元素**（合计 $2MN$，访存流量直接降至朴素版本的约 **$1/4$**！）。

---

### Slide 60 · 过渡页：现代 Transformer 注意力计算的融合妙计

![Slide 60：过渡页——A good idea: fusion trick for computing "attention" in a modern transformer](/assets/slides/lec09/slide-60.jpg)

**一个绝妙的好主意：在现代 Transformer 中计算“注意力（attention）”的融合技巧**（A good idea: fusion trick for computing "attention" in a modern transformer）——即享誉学术界与工业界的 **FlashAttention** 核心思想。

---

### Slide 61 · 现代 Transformer 的注意力模块与 $O(N^2)$ 空间危机

![Slide 61：Scaled Dot-Product Attention 计算流图与矩阵维度定义——Q、K、V 均为 N×d，中间分数矩阵 S=QK^T 与概率矩阵 P=softmax(S) 均为 N×N，对长序列造成灾难性的 N^2 显存开销](/assets/slides/lec09/slide-61.jpg)

**现代 Transformer 中的注意力模块**（Attention module in a modern transformer）：

- **左侧计算流程图**：
  - $Q$ 与 $K$ 进入 `MatMul` $\longrightarrow$ `Scale` $\longrightarrow$ `Mask (opt.)` $\longrightarrow$ `SoftMax` $\longrightarrow$ 与 $V$ 进入第二个 `MatMul` 输出结果。
- **符号与矩阵维度定义**：
  - 令 $N$ 为输入序列长度（length of the input sequence）；
  - 令 $d$ 为特征嵌入维度（size of a feature embedding）；
  - 令 $Q \in \mathbb{R}^{N \times d}$、$K \in \mathbb{R}^{N \times d}$、$V \in \mathbb{R}^{N \times d}$；
  - 依次计算：
    $$S = Q K^\top \in \mathbb{R}^{N \times N}$$
    $$P = \text{softmax}(S) \in \mathbb{R}^{N \times N}\quad\text{（对 } S \text{ 的每一行求 Softmax）}$$
    $$O = P V \in \mathbb{R}^{N \times d}$$
- **红字警示（Notes）**：
  - 在长序列任务中，$N$ 可以非常大（例如数千甚至数万、数十万词元）；
  - **朴素实现需要显式物化 $S$ 和 $P$，占用 $O(N^2)$ 空间与访存带宽！大麻烦！！！**（Naive implementation uses $N^2$ space! Trouble!!!）

---

### Slide 62 · 剖析朴素注意力计算：为何 Softmax 看似阻碍了分块融合？

![Slide 62：朴素注意力三步矩阵流图与 Softmax 行规约依赖障碍——红框圈出 m(x)=max_i(x_i) 与 sum_i f(x)_i 并配上困惑哭泣表情，指出两者都需要遍历整行数据](/assets/slides/lec09/slide-62.jpg)

**计算注意力机制**（Computing attention）：

- **图示数据流**：
  1. 细长矩阵 $Q$（$N \times d$）乘以扁平矩阵 $K^\top$（$d \times N$）$\longrightarrow$ 巨大的方阵 $S = QK^\top$（$N \times N$）；
  2. 对 $S$ 的每一行 $S_i$ 做行级 Softmax $\longrightarrow$ 巨大的方阵 $P = \text{softmax}(S)$（$N \times N$）；
  3. 用方阵 $P$（$N \times N$）右乘细长矩阵 $V$（$N \times d$）$\longrightarrow$ 细长输出矩阵 $O = PV$（$N \times d$）。
- **直觉障碍（右下红框 + 哭泣/思考表情）**：
  - 令 $\mathbf{x} = S_i$ 为矩阵 $S$ 的第 $i$ 行，定义：
    $$\text{softmax}(\mathbf{x}) = \frac{f(\mathbf{x})}{l(\mathbf{x})},\quad m(\mathbf{x}) = \max_i(\mathbf{x}_i),\quad f(\mathbf{x}) = \begin{bmatrix} e^{x_1 - m(\mathbf{x})} & \cdots & e^{x_B - m(\mathbf{x})} \end{bmatrix},\quad l(\mathbf{x}) = \sum_i f(\mathbf{x})_i$$
  - 图中两个醒目的红框分别标出了 **$m(\mathbf{x}) = \max_i(\mathbf{x}_i)$** 与 **$\sum_i f(\mathbf{x})_i$**：它们都是跨越整行长度 $N$ 的全局归约——似乎在看完一整行 $S_i$ 之前，既无法确定真实最大值 $m(\mathbf{x})$，也无法确定归一化分母 $l(\mathbf{x})$，因此看似无法把 $S$ 切小块直接融合掉！

---

### Slide 63 · 破局关键：Softmax 的分块在线可合并性质（Online Softmax）

![Slide 63：将行向量 x 切分为 x^(1) 与 x^(2) 两块的数学推导——展示 m(x)、f(x) 与 l(x) 如何仅凭各自子块的局部统计量加上指数重缩放因子精确合并](/assets/slides/lec09/slide-63.jpg)

**让我们更深入地审视 Softmax……**（Let's look into softmax more closely…）：

回顾行向量 $\mathbf{x}$ 的安全 Softmax 定义：
$$\text{softmax}(\mathbf{x}) = \frac{f(\mathbf{x})}{l(\mathbf{x})},\quad f(\mathbf{x}) = \begin{bmatrix} e^{x_1 - m(\mathbf{x})} & e^{x_2 - m(\mathbf{x})} & \cdots & e^{x_B - m(\mathbf{x})} \end{bmatrix},\quad m(\mathbf{x}) = \max_i(\mathbf{x}_i),\quad l(\mathbf{x}) = \sum_i f(\mathbf{x})_i = \sum_i e^{x_i - m(\mathbf{x})}$$

现在，**将行向量 $\mathbf{x}$ 拆分为两个子块**（Let's break vector $\mathbf{x}$ into chunks）：
$$\mathbf{x} = \begin{bmatrix} \mathbf{x}^{(1)} & \mathbf{x}^{(2)} \end{bmatrix}$$

只需分别在两个子块上独立计算各自的局部统计量 $\big(m(\mathbf{x}^{(1)}), f(\mathbf{x}^{(1)}), l(\mathbf{x}^{(1)})\big)$ 与 $\big(m(\mathbf{x}^{(2)}), f(\mathbf{x}^{(2)}), l(\mathbf{x}^{(2)})\big)$，整行的精确统计量便可通过简单的**指数重缩放**（rescaling）无缝合并：

$$m(\mathbf{x}) = \max\Big(m(\mathbf{x}^{(1)}),\; m(\mathbf{x}^{(2)})\Big)$$

$$f(\mathbf{x}) = \begin{bmatrix} e^{m(\mathbf{x}^{(1)}) - m(\mathbf{x})} f(\mathbf{x}^{(1)}) & e^{m(\mathbf{x}^{(2)}) - m(\mathbf{x})} f(\mathbf{x}^{(2)}) \end{bmatrix}$$

$$l(\mathbf{x}) = e^{m(\mathbf{x}^{(1)}) - m(\mathbf{x})} l(\mathbf{x}^{(1)}) + e^{m(\mathbf{x}^{(2)}) - m(\mathbf{x})} l(\mathbf{x}^{(2)})$$

- **红字核心结论**：**因此，Softmax 完全可以分块增量计算！**（So softmax can be computed in chunks!）哪怕后续块中出现了更大的最大值 $m(\mathbf{x})$，只需给先前累积的分母 $l$ 与分子输出 $O$ 乘上修正因子 $e^{m_{\text{old}} - m_{\text{new}}}$，即可保证数学上 100% 精确等价。

---

### Slide 64 · 融合注意力（Fused Attention / FlashAttention）的分块算法与收益分析

![Slide 64：融合注意力（Fused Attention）分块遍历图与伪代码——外层遍历 j（K^T 与 V 块）、内层遍历 i（Q 与 O 块），片上直接完成 S_ij=Q_i K^T_j、局部 Softmax 统计与 P_ij V_j 重缩放累加，彻底消灭 N^2 中间矩阵](/assets/slides/lec09/slide-64.jpg)

**融合注意力**（Fused attention）：

- **分块遍历示意**：矩阵 $Q$（$N \times d$）和输出 $O$（$N \times d$）沿序列行方向做 `i loop` 切块；矩阵 $K^\top$（$d \times N$）沿列方向、$V$（$N \times d$）沿行方向同步做 `j loop` 切块。
- **核心分块伪代码**：

```text
for each j:
    for each i:
        Load block Q_i, K^T_j, V_j, O_i
        Compute S_ij = Q_i K^T_j
        Compute M_ij = m(S_ij), P_ij = f(S_ij), and l_ij = l(S_ij)
            (所有函数均按行作用在各个行向量上)
        Multiply P_ij V_j and accumulate into O_i with appropriate scalings
            (重缩放数学公式见上一页)
```

- **右侧三大核心剖析**（红字要点）：
  1. **大幅节省显存占用（Save memory footprint）**：**永远不在显存中物化 $N \times N$ 的巨型中间矩阵**（Never materialize $N^2$ matrix），空间复杂度从 $O(N^2)$ 降至 $O(N)$；
  2. **大幅节省内存带宽（Save memory bandwidth — 极高算术强度）**：
     - 仅需从片外读入 3 个小块（来自 $Q, K, V$）；
     - 在片上连续执行**两次矩阵乘法**（$Q_i K_j^\top$ 与 $P_{ij} V_j$）外加少量行级最大值/求和归约；
     - 直接累加到**驻留于片上高速缓存/共享内存中的 $O_i$ 块**内；
  3. **微妙的算力权衡**：相比原始未融合版本，该算法会引入**少量额外的算术计算量**——因为在每一步更新遇到新的行最大值时，都必须对先前已累加的 $O_i$ 数值执行重缩放（Note there is additional computation vs. the original version: must re-scale prior values of O each step）。但在带宽受限的现代 GPU 上，用极少的额外乘加换取巨量 HBM 访存的消除，能带来数倍端到端加速！

---

### Slide 65 · 实战代码：用 ThunderKittens 编写 FlashAttention 内核

![Slide 65：使用 ThunderKittens C++ 瓦片库实现的完整 FlashAttention CUDA 内核代码——涵盖 4 个 worker warp、3 级共享内存异步流水线、mma_ABt/mma_AB Tensor Core 调用与在线行级 Softmax 重缩放](/assets/slides/lec09/slide-65.jpg)

**用 ThunderKittens 实现“Flash-Attention”**（"Flash-Attention" in Thunderkittens）：

幻灯片展示了仅需几十行高可读性 C++ CUDA 代码即可基于 `kittens.cuh` 写出的工业级 FlashAttention 内核核心骨架：

- **左栏（类型定义、共享内存分配与 $Q$ 瓦片加载）**：
  - 配置 `NUM_WORKERS = 4`（每个线程块 4 个工作 Warp），定义 `bf16` 行/列布局寄存器瓦片 `qkvo_tile`、`float` 累加注意力块 `attn_tile` 以及共享内存瓦片 `shared_tile`；
  - 在共享内存中为 $K$ 和 $V$ 各分配 **3 级流水线槽位**（`k_smem[LOAD_BLOCKS][3]`、`v_smem[LOAD_BLOCKS][3]`），实现数据搬运与计算的深度异步重叠；
  - 初始化寄存器瓦片 `q_reg`、`k_reg`、`v_reg`、`o_reg`、`att_block`、`att_block_mma` 以及行最大值/归一化分母列向量 `max_vec_last`、`max_vec`、`norm_vec`；
  - 每个工作 Warp 经共享内存合并访存后，将自己负责的 $Q$ 瓦片载入寄存器 `q_reg`。
- **右栏（3 级异步流水线主循环与在线 Softmax 更新）**：
  - 温度缩放预先乘以 $\log_2(e)$（`1.44269504`），从而将昂贵的自然指数 $e^x$ 转化为 GPU 硬件高速指令 `exp2`（$2^x$）；
  - 预发起首批 $K, V$ 瓦片的异步加载（`load_group::load_async`），并在 `kv_idx` 主循环中一边用 `load_async` 预取下一阶段 `next_tic = (tic+1)%3` 的 $K, V$，一边用 `load_async_wait<2>()` 保持多组加载在途（in flight）；
  - 内层 `#pragma unroll LOAD_BLOCKS` 遍历当前就绪的子瓦片：
    1. `load(k_reg, k_smem[subtile][tic])` 并调用 Tensor Core `mma_ABt(att_block, q_reg, k_reg, att_block)` 计算 $Q K^\top$；
    2. `copy(max_vec_last, max_vec)` $\longrightarrow$ `row_max(max_vec, att_block, max_vec)` 更新行最大值；
    3. `sub_row` 减新最大值并 `exp2` 原地求指数；
    4. 用 `sub(max_vec_last, max_vec_last, max_vec)` 与 `exp2` 计算旧结果修正缩放因子，并依次通过 `mul` 缩放旧分母 `norm_vec`、`row_sum` 累加新分母、以及 `mul_row(o_reg, o_reg, max_vec_last)` 提前重缩放旧输出累加器；
    5. 将 `att_block` 转为 `bf16`（`att_block_mma`），载入 `v_reg`，调用 `mma_AB(o_reg, att_block_mma, v_reg, o_reg)` 累加 $PV$；
  - 主循环结束后执行最终行归一化 `div_row(o_reg, o_reg, norm_vec)`，再经共享内存合并写回全局显存 `g.Og`。

---

## 八、现代深度学习框架的融合演进、编译器自动调度与低精度量化（Slides 66–71）

### Slide 66 · 章节导入：现代 DNN 框架中的算子融合

![Slide 66：章节过渡页——Fusion in modern DNN frameworks](/assets/slides/lec09/slide-66.jpg)

**现代深度神经网络框架中的算子融合**（Fusion in modern DNN frameworks）。本节探讨算子融合如何从早期的手工硬编码演进为图编译与运行时 JIT 代码生成。

---

### Slide 67 · 传统做法：库作者手工硬编码少数“融合算子”

![Slide 67：早期硬编码融合算子示例——上方为 cuDNN 的 cudnnConvolutionBiasActivationForward 庞大签名与固定公式，下方为 TensorFlow 的 FusedBatchNorm 与 FusedResizeAndPadConv2D](/assets/slides/lec09/slide-67.jpg)

**旧风格：算子库开发者手工硬编码少数几个固定的“融合”算子**（Old style: library writers hardcoded a few "fused" ops）：

- **cuDNN 示例**：`cudnnConvolutionBiasActivationForward(...)`
  - 接收十余个描述符参数，把卷积、加残差、加偏置与激活函数写死在一条固定计算公式里：
    $$y = \text{act}\big(\alpha_1 \cdot \text{conv}(x) + \alpha_2 \cdot z + \text{bias}\big)$$
- **TensorFlow 示例**：
  - `tensorflow::ops::FusedBatchNorm`：融合批归一化（Batch normalization）；
  - `tensorflow::ops::FusedResizeAndPadConv2D`：在二维卷积前融合缩放与填充预处理（Performs a resize and padding as a preprocess during a convolution）。
- **局限性**：模型拓扑与后处理组合千变万化，依靠人工穷举每一种算子排列组合（组合爆炸）根本不可持续。

---

### Slide 68 · 更灵活的算子融合：cuDNN “Backend” 计算图与运行时编译引擎

![Slide 68：cuDNN Backend 算子图（Operation Graph）示例——串联 ConvOp、PointwiseOp(ADD Bias) 与 PointwiseOp(RELU_FWD)，并附上官方文档对离线模式匹配引擎与运行时动态图编译融合引擎的说明](/assets/slides/lec09/slide-68.jpg)

**更灵活的算子融合示例：cuDNN “Backend”**（More flexible fusion example: CUDNN "backend"）：

- **顶部计算图（Operation Graph）**：
  - 节点 1 **`ConvOp`**：接收真实张量 `X`、`W`（`IsVirtual = false`）与卷积描述符（`mode`、`accumulationType`、`padding`、`convStride`、`dilation`），其输出为**虚拟张量**（不落盘到全局显存）；
  - 节点 2 **`PointwiseOp`**：接收真实张量 `Bias` 与 `ConvOp` 输出，执行 `CUDNN_POINTWISE_ADD`（`CUDNN_DATA_FLOAT`）；
  - 节点 3 **`PointwiseOp`**：执行 `CUDNN_POINTWISE_RELU_FWD`（`nan_opt = CUDNN_PROPAGATE_NAN`），写出最终真实张量 `Y`（`IsVirtual = false`）。
- **中间官方文档解析（红底重点高亮部分）**：
  - cuDNN 通过两种机制支持算子融合：
    1. **离线编译引擎（offline compiled kernels）**：内置若干常见融合模式的预编译内核，尝试将用户提交的算子图与支持的模式做匹配；
    2. **运行时融合引擎（runtime fusion engines，红底高亮）**：不再被动匹配固定图模板，而是**主动遍历用户算子图，动态拼接代码块生成 CUDA 内核并在运行时即时编译（compile on the fly）**。这种运行时融合引擎支持范围灵活得多，不过由于构建执行计划需要运行时编译，其**一次性 CPU 开销高于其他引擎**。
- **底部总结**：**编译器生成全新的实现代码，将多个操作“融合”为一个高效执行的单一计算节点（无需额外运行时调度开销，也无需通过主存传递中间结果）**（Compiler generates new implementations that "fuse" multiple operations into a single node that executes efficiently without runtime overhead or communicating intermediate results through memory）。

---

### Slide 69 · 学术界与工业界的自动调度深度学习编译器生态

![Slide 69：七大深度学习自动编译与调度系统全景图——Tensor Comprehensions、JAX/XLA、TVM、Intel nGraph、NVIDIA TensorRT、Triton 与 PyTorch torch.compile](/assets/slides/lec09/slide-69.jpg)

**众多基于编译器的工作致力于自动调度关键 DNN 算子**（Many compiler-based efforts to automatically schedule key DNN operations）：

图中汇集了深度学习编译器发展史上的代表性系统：

1. **Tensor Comprehensions**（Meta/Facebook）：从高层张量表达式经 `Halide IR`（配合范围推导与特化）$\longrightarrow$ `Polyhedral IR`（多面体循环变换）$\longrightarrow$ 自动生成 `C Reference Impl / CUDA Kernel / ATen Expr` $\longrightarrow$ 经 `LLVM IR / CUDA Module / libTHC` 编译为可执行代码（`Exec`）；
2. **JAX（Autograd and XLA）** 与 **XLA**（Google）：将函数式数值计算与自动微分编译至 XLA（Accelerated Linear Algebra）图编译器，面向 GPU/TPU 自动融合与代码生成；
3. **Apache TVM（Open Deep Learning Compiler Stack）**：开源端到端深度学习编译器栈，弥合高层框架与异构硬件后端间的性能鸿沟；
4. **Intel nGraph**：Deep Learning Compiler（深度图优化编译器）；
5. **NVIDIA TensorRT**：Programmable Inference Accelerator（面向生产环境的可编程推理加速引擎）；
6. **Triton**（OpenAI）：面向神经网络的开源 GPU 块级编程与编译语言；
7. **PyTorch `torch.compile`**（右下代码示例）：以极简装饰器或一行 API 将 Python 函数或完整模型即时编译优化：
   ```python
   import torch

   # 编译单个函数
   @torch.compile
   def my_function(x):
       return x * 2 + 1

   # 编译整个模型
   model = MyModel()
   compiled_model = torch.compile(model)
   ```

---

### Slide 70 · 另一项核心杀手锏：使用低精度数值（16-bit → 8-bit → 4-bit → 1-bit）

![Slide 70：低精度计算要点与两篇代表性论文首页——左侧为 1-bit 极致二值化的 XNOR-Net 论文，右侧为 NVIDIA 2025 年 9 月发布的 NVFP4 大语言模型预训练技术报告](/assets/slides/lec09/slide-70.jpg)

**另一项关键技巧：使用低精度数值**（Another trick: use of low precision values）：

- 大量研究与工程实践致力于用低比特精度表示 DNN 的**权重**与**中间激活值**（大幅缩减显存占用、访存带宽需求，并成倍释放低比特硬件乘加吞吐）；
- **16-bit（FP16 / BF16）与 8-bit（INT8 / FP8）数值已非常普及**；
- **当前正加速迈向 4-bit（FP4 / INT4）数值**；
- **极端情形下甚至做到 1-bit** ;-)（In the extreme case: 1-bit ;-)）。
- **两篇配图代表作**：
  - **左图——1-bit 极端探索**：*XNOR-Net: ImageNet Classification Using Binary Convolutional Neural Networks*（Mohammad Rastegari, Vicente Ordonez, Joseph Redmon, Ali Farhadi，Allen Institute for AI & University of Washington）。提出二值权重网络（BWN，带来 $32\times$ 内存节省）与 XNOR-Net（权重和输入全二值化，将卷积转化为位运算 XNOR + popcount，带来 $58\times$ 卷积加速，可在 CPU 上实时跑视觉网络）。
  - **右图——前沿 4-bit 大模型训练**：NVIDIA 技术报告（2025-09-30）*Pretraining Large Language Models with NVFP4*。结合**随机阿达玛变换**（Random Hadamard Transforms, RHT）抑制块级离群值、前反向一致的**二维量化方案**、用于无偏梯度估计的**随机舍入**（stochastic rounding）以及选择性高精度层，在 **12B 参数模型、10 万亿（10T）词元**超长周期上完成 4-bit 预训练验证——在 MMLU-pro 上达到 **62.58%**，几乎追平 FP8 基线的 **62.62%**（由 NVIDIA Transformer Engine 提供支持）。

---

### Slide 71 · DNN 推理优化三大技术支柱全景总结

![Slide 71：DNN 推理优化三大方向总结——更优算法/模型结构设计、软件层调度优化（分块与融合）、模型近似压缩（低比特精度）](/assets/slides/lec09/slide-71.jpg)

**优化技术全景总结**（Optimization techniques）：

1. **更优的算法：人工或自动设计更高效的机器学习模型**（Better algorithms: manually designing better ML models）
   - 常见结构调节参数：网络深度（depth of network）、滤波器空间宽度（width of filters）、每层滤波器数量（number of filters per layer）、卷积步长（convolutional stride）等；
   - 如今也普遍通过**神经架构搜索**（NAS）自动搜索高效网络拓扑（Common to perform automatic search for efficient topologies）。
2. **软件优化：对性能关键算子进行精良的调度编排**（Software optimization: Good scheduling of performance-critical operations）
   - 核心手段：**循环分块/瓦片化（Loop blocking/tiling）**、**算子融合（fusion）**；
   - 传统上主要依赖专家手工调优，但业界正投入大量研究以实现**调度自动化**（编译器自动生成）。
3. **近似方法：压缩模型表示**（Forms of approximation: compressing models）
   - 核心手段：**更低的比特精度（Lower bit precision）**（量化、混合精度乃至低比特预训练）。

---

## 九、GPU 的适用性反思与专用 AI 加速器前瞻（Slides 72–75）

### Slide 72 · 思考题（一）：为什么 GPU 是执行 DNN 的良好平台？

![Slide 72：课堂思考题——从算术强度、SIMD、数据并行性与内存带宽需求四个维度思考为何 GPU 非常适合运行 DNN](/assets/slides/lec09/slide-72.jpg)

**为什么 GPU 是执行深度神经网络求值的理想平台？**（Why might a GPU be a good platform for DNN evaluation?）

- **思考维度提示**：请结合**算术强度**（arithmetic intensity）、**SIMD 向量化**、**大规模数据并行**（data-parallelism）以及**内存带宽需求**（memory bandwidth requirements）四个方面展开分析：
  - DNN 推理与训练的核心（批处理 GEMM、大卷积、注意力分块）天然具备海量彼此独立的数据并行工作量，契合 GPU 数以千计的轻量执行上下文与宽 SIMD（Warp）执行模型；
  - 经分块优化后的矩阵乘具有极高的算术强度，恰好匹配 GPU 高 FLOPS/Byte 配比；
  - 对于难以完全计算受限的算子（如逐元素操作、大词表 Softmax、自回归解码阶段），GPU 搭载的 HBM 显存也提供了远超传统 CPU DDR 的超高内存带宽。

---

### Slide 73 · GPU 上的深度神经网络优势总结（以 NVIDIA A100 为例）

![Slide 73：NVIDIA A100 GPU 实拍图与两大优势总结——高算术强度矩阵乘法契合高算力 GPU 架构，且拥有高度调优的 cuDNN 内核生态](/assets/slides/lec09/slide-73.jpg)

**GPU 上的深度神经网络**（Deep neural networks on GPUs）：

- 众多高性能 DNN 实现都将 GPU 作为核心目标平台：
  - **高算术强度的矩阵-矩阵计算**能够充分受益于**算力极其充沛（flop-rich）的 GPU 架构**；
  - GPU 平台已经积累了**高度调优的成熟算子内核库**（如 **cuDNN**）。
- 配图：数据中心旗舰级 **NVIDIA A100** SXM 模块实拍图（中央为大型计算芯片裸片，上下两侧紧邻多颗高带宽 HBM 显存堆栈）。

---

### Slide 74 · 思考题（二）：为什么 GPU 对 DNN 求值而言仍“并非最优”？

![Slide 74：反问思考题——Why might a GPU be a sub-optimal platform for DNN evaluation?（提示：我们真的需要一颗通用处理器吗？）](/assets/slides/lec09/slide-74.jpg)

**为什么 GPU 对于深度神经网络求值而言可能是次优平台？**（Why might a GPU be a sub-optimal platform for DNN evaluation?）

- **提示**（Hint）：**我们真的需要一颗通用处理器吗？**（is a general purpose processor really needed?）
- **深层启发**：通用 GPU 为了支撑图形渲染与任意通用并行程序，在芯片面积与功耗中仍保留了大量指令取指/译码、通用分支调度、复杂缓存一致性、多精度标量控制与通用互联开销；而 DNN 计算图高度规整、99% 以上算力集中在低精度矩阵乘加与规整张量数据流上——剥离通用包袱、把更多晶体管和能量直接投入专用矩阵阵列与定制片上数据流存储，就能获得数量级更高的能效比与算力密度！

---

### Slide 75 · 下讲预告：通过专用硬件加速器最大化 DNN 推理与训练效率

![Slide 75：七款代表性专用 AI 硬件加速器全景图——Google TPU3、GraphCore IPU、Apple Neural Engine（A11）、Intel DLIA、Cerebras Wafer Scale Engine、SambaNova Cardinal SN10 与带 Tensor Core 的 NVIDIA Ampere GPU](/assets/slides/lec09/slide-75.jpg)

**下讲预告：通过专用硬件加速最大化 DNN 推理/训练效率**（Next time: maximizing efficiency via specialized hardware acceleration for DNN inference/training —— 详见 [第 10 讲：专用 AI 硬件加速器](../lec10-accelerators/)）：

幻灯片集中展示了业界七类具有代表性的专用 AI 加速硬件架构：

1. **Google TPU3**：水冷板卡式张量处理单元（基于脉动阵列 Systolic Array 架构）；
2. **GraphCore IPU**（Intelligence Processing Unit）：面向细粒度图并行与海量片上 SRAM 的多核智能处理器；
3. **Apple Neural Engine**（图中展示 Apple A11 芯片封装）：集成于移动端 SoC 中的低功耗神经网络引擎；
4. **Intel Deep Learning Inference Accelerator（DLIA）**：PCIe 形态的深度学习推理加速卡；
5. **Cerebras Wafer Scale Engine（WSE）**：突破单颗芯片掩模面积极限的整片晶圆级巨型 AI 引擎；
6. **SambaNova Cardinal SN10**：面向可重构数据流架构（RDU）的专用 AI 处理器；
7. **Ampere GPU with Tensor Cores**：在通用 GPU 内部深度集成专用矩阵乘加硬件单元（Tensor Core）的异构融合路线。
