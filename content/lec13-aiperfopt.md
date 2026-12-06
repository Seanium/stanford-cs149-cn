本讲（Stanford CS149 Fall 2025 Lecture 13：**领域专用编程系统与自动性能优化**，*Domain-Specific Programming Systems and Automatic Performance Optimization*）探讨如何大幅提升并行性能优化的工程生产力——既包括让人类性能专家更高效地表达优化决策，也包括借助编译器自动搜索与大语言模型（LLM）实现全自动性能优化。课程从“性能—生产力—通用性”三角权衡出发，通过图像 $3 \times 3$ 盒式模糊（Box Blur）的逐步手写优化剖析底层编程的痛点，系统讲解 **Halide** 领域专用语言（DSL）的“算法与调度分离”范式、循环嵌套调度原语与自动调度器（树搜索 + 学习代价模型），并进一步延伸至面向深度神经网络（DNN）的现代 DSL/编译器栈（如 TVM、Triton、CUTLASS/CuTe、TileLang、`torch.compile`/TorchInductor）以及基于性能剖析反馈的 **LLM Agent 自动代码生成与反思优化闭环**。

## 1. 性能优化的生产力困境与三大核心思路（Slides 1–8）

在前序课程及编程作业（Assignments 1、2、3、4 等）的实践中，我们已经深刻体会到两个现实困境：
1. **具备 CS149 级别系统素养的并行计算程序员极其稀缺**（*CS149 educated programmers = hard to find*）；
2. **使用 C++、ISPC、CUDA 等底层语言进行手工性能优化的生产力极低**。

为了解决这一瓶颈，本讲围绕提升性能优化生产力的三大核心机制展开：
- **核心思路 1：提高抽象层级（Raise level of abstraction）**——通过领域专用语言（DSL）分离高阶语义与底层硬件映射；
- **核心思路 2：智能搜索（Intelligent search）**——在结构化的调度空间上结合搜索算法与学习代价模型自动寻找最优实现；
- **核心思路 3（前沿演进）：利用现代大语言模型（LLM）的问题求解与代码生成能力**——结合编译器/性能分析器反馈实现自主迭代优化。

### 1.1 理想并行语言的三难权衡与领域专用语言（DSL）

借鉴 Pat Hanrahan 的经典语言设计三角形（Slides 4–6），编程语言通常在三个顶点之间权衡：**性能（Performance，尤其是异构并行性能）**、**生产力（Productivity）**与**通用性（Generality）**。

![Slide 6：Pat Hanrahan 编程语言权衡三角——通往高生产力与高性能的路径是领域专用语言（DSL）](/assets/images/aiperfoptimization_s06.png)

从图中主流语言的分布可以看出，没有任何通用语言能够同时占据三角形的三个顶点：
- **底边（高生产力 + 高通用性，但低性能）**：Python、Ruby、JavaScript、PHP；
- **右边（高性能 + 高通用性，但低生产力）**：C/C++、Java、Rust、NVIDIA CUDA；
- **左边（高性能 + 高生产力，主动牺牲通用性）**：**领域专用语言（Domain-Specific Languages, DSLs）**，例如 SQL、MATLAB、PyTorch。

**领域专用语言（DSL）的定义与系统价值（Slides 7–8）：**
- **定义**：针对特定应用领域限制表达能力（restricted expressiveness）的编程语言；通常是高阶（high-level）、声明式（declarative）且确定性（deterministic）的。
- **核心思想**：提高程序表达的抽象层级，达成两大目标：
  1. 针对目标机器**快速编写**高性能程序；
  2. **一次编写（write one program）**，在多种不同硬件架构上高效运行。
- **引入面向特定应用领域的高阶编程原语**：
  - **高生产力（Productive）**：符合领域直觉、跨机器可移植，原语直接对应目标领域中最常用的计算模式；
  - **高性能（Performant）**：编译系统利用**领域知识（domain knowledge）**生成高度优化的实现；给定一台目标机器，系统知晓针对该领域应选用何种算法与并行化策略；
  - **软硬件协同（Co-design）**：优化不止于将软件高效映射到现有硬件，**硬件平台本身也可以针对这些高阶领域抽象进行专用化优化**；
- **代价**：丧失通用性/图灵完备意义下的任意任务表达能力（loss of generality/completeness）。

---

## 2. 高性能图像处理教程：从朴素 C 代码到极限手写 SSE（Slides 9–22）

为了直观展示领域专用系统的威力，课程以图像处理领域的代表性 DSL——**Halide**（Jonathan Ragan-Kelley、Andrew Adams 等，SIGGRAPH 2012 / PLDI 2013）作为核心案例。Halide 已在工业界大规模落地：Google 智能手机的相机处理管线（如 **HDR+**、人像模式的部分模块）均基于 Halide 实现，Instagram、Adobe 等公司也在生产环境中广泛使用（Slides 9–10）。

### 2.1 原始 2D $3 \times 3$ 盒式模糊（Box Blur）

先来看一段朴素 C 代码（Slides 13–15）：

```c
int WIDTH = 1024;
int HEIGHT = 1024;
float input[(WIDTH+2) * (HEIGHT+2)];
float output[WIDTH * HEIGHT];
float weights[] = {1.f/9, 1.f/9, 1.f/9,
                   1.f/9, 1.f/9, 1.f/9,
                   1.f/9, 1.f/9, 1.f/9};
for (int j=0; j<HEIGHT; j++) {
  for (int i=0; i<WIDTH; i++) {
    float tmp = 0.f;
    for (int jj=0; jj<3; jj++)
      for (int ii=0; ii<3; ii++)
        tmp += input[(j+jj)*(WIDTH+2) + (i+ii)] * weights[jj*3 + ii];
    output[j*WIDTH + i] = tmp;
  }
}
```

这段代码执行的是 **$3 \times 3$ 盒式模糊（3x3 box blur）**，其视觉效果如下图所示：

![Slide 14：3x3 盒式模糊（Box Blur）处理前后效果及局部放大对比](/assets/images/aiperfoptimization_s14.png)

**计算量分析（Slide 15）：**
- 对于 $3 \times 3$ 滤波器，每幅图像的总乘加工作量为 $9 \times \text{WIDTH} \times \text{HEIGHT}$；
- 推广到一般 $N \times N$ 滤波器，总计算量为 $N^2 \times \text{WIDTH} \times \text{HEIGHT}$。

### 2.2 双遍可分离模糊（Two-Pass Blur）与局部性分析

对于**二维可分离滤波器（2D separable filter）**（如盒式滤波器或高斯滤波器），一次 2D 滤波可分解为两次 1D 滤波操作：先做 **1D 水平模糊（Horizontal Blur）**，再做 **1D 垂直模糊（Vertical Blur）**（Slide 16，注：幻灯片示意图为便于视觉观察夸大了模糊半径，实际展示了 $30 \times 30$ 而非 $3 \times 3$ 效果）。

对应的双遍 C 代码如下（Slides 17–18）：

```c
int WIDTH = 1024;
int HEIGHT = 1024;
float input[(WIDTH+2) * (HEIGHT+2)];
float tmp_buf[WIDTH * (HEIGHT+2)];
float output[WIDTH * HEIGHT];
float weights[] = {1.f/3, 1.f/3, 1.f/3};

// Pass 1: 1D horizontal blur
for (int j=0; j<(HEIGHT+2); j++)
  for (int i=0; i<WIDTH; i++) {
    float tmp = 0.f;
    for (int ii=0; ii<3; ii++)
      tmp += input[j*(WIDTH+2) + i+ii] * weights[ii];
    tmp_buf[j*WIDTH + i] = tmp;
  }

// Pass 2: 1D vertical blur
for (int j=0; j<HEIGHT; j++) {
  for (int i=0; i<WIDTH; i++) {
    float tmp = 0.f;
    for (int jj=0; jj<3; jj++)
      tmp += tmp_buf[(j+jj)*WIDTH + i] * weights[jj];
    output[j*WIDTH + i] = tmp;
  }
}
```

**计算量、存储与算术强度分析（Slide 17）：**
- **总计算量下降**：对于 $3 \times 3$ 滤波器，总工作量降为 $6 \times \text{WIDTH} \times \text{HEIGHT}$；对于一般 $N \times N$ 滤波器，总工作量从 $N^2 WH$ 降至 $2N \times \text{WIDTH} \times \text{HEIGHT}$。
- **额外存储开销**：引入了尺寸为 $W \times (H+2)$ 的中间缓冲区 `tmp_buf`（约 $\text{WIDTH} \times \text{HEIGHT}$ 额外存储空间），三张缓冲区尺寸分别为 `input` $(W+2) \times (H+2)$、`tmp_buf` $W \times (H+2)$ 与 `output` $W \times H$。
- **算术强度反而比 2D Blur 降低约 2 倍（Why?）**：
  - 2D 单遍模糊仅读 1 遍 `input`、写 1 遍 `output`（总访存 $\approx 2WH$ 元素），做 $9WH$ 次乘加；
  - 双遍模糊不仅总计算量降为 $6WH$，还额外增加了 1 遍 `tmp_buf` 写入 + 1 遍 `tmp_buf` 读取（若图像大于缓存容量，总主存访存翻倍至 $\approx 4WH$ 元素），因此计算/访存比显著下降（精确比例为 $(6/4)/(9/2) = 1/3$；即便只算每个 pass 相对 2D 访存的算术强度也明显恶化，在内存受限机器上性能甚至可能反降）。

**缓存局部性与固有带宽分析（Slide 18）：**
- **Pass 1 对 `input` 的访问**：每个元素被复用 3 次（首次加载后立刻在接下来的两次 `i` 循环迭代中复用，此后不再读取），具备**完美的缓存行为**（每个所需数据只从主存加载一次）与**完美的 Cache Line 利用率**（不加载多余数据）。
- **Pass 2 对 `tmp_buf` 的访问**：每个元素同样被复用 3 次，但两次复用之间隔着一整行图像数据（共需同时访问 3 行）；只要缓存能容纳 3 行图像数据，就同样能做到只加载一次且完美利用 Cache Line。
- **核心矛盾**：双遍实现中对 `tmp_buf` 的读/写流量完全是**双遍实现方式人为引入的额外开销**，而非模糊算法的**固有带宽需求（intrinsic bandwidth requirement）**——算法本身固有只需要读取每个 `input` 元素一次并写出每个 `output` 元素一次。

### 2.3 分块融合（Chunked Fusion）：局部性与冗余计算的权衡

为了消除 `tmp_buf` 溢出缓存引起的主存往返流量，自然想到将两遍循环融合（Operator Fusion / Loop Fusion），只在缓存中保留一小块 `tmp_buf`。

#### 分块版本 1（逐行生产—消费，Slide 19）

```c
int WIDTH = 1024;
int HEIGHT = 1024;
float input[(WIDTH+2) * (HEIGHT+2)];
float tmp_buf[WIDTH * 3];
float output[WIDTH * HEIGHT];
float weights[] = {1.f/3, 1.f/3, 1.f/3};

for (int j=0; j<HEIGHT; j++) {
  // Produce 3 rows of tmp_buf (only what's needed for one row of output)
  for (int j2=0; j2<3; j2++)
    for (int i=0; i<WIDTH; i++) {
      float tmp = 0.f;
      for (int ii=0; ii<3; ii++)
        tmp += input[(j+j2)*(WIDTH+2) + i+ii] * weights[ii];
      tmp_buf[j2*WIDTH + i] = tmp;
    }

  // Combine them together to get one row of output
  for (int i=0; i<WIDTH; i++) {
    float tmp = 0.f;
    for (int jj=0; jj<3; jj++)
      tmp += tmp_buf[jj*WIDTH + i] * weights[jj];
    output[j*WIDTH + i] = tmp;
  }
}
```

- **优点**：仅需分配 $W \times 3$ 的极小中间缓冲区 `tmp_buf`，可完全驻留片上缓存，从 `tmp_buf` 的读取全部命中缓存。
- **严重缺陷（冗余重算）**：每计算 1 行 `output`，Step 1 都要重新计算 3 行 `tmp_buf`（$3 \times 3 \times W$ 工作量），Step 2 做 $3 \times W$ 工作量，导致整幅图像的总工作量暴涨至 **$12 \times \text{WIDTH} \times \text{HEIGHT}$**——竟然比未分离的原始 2D Blur（$9WH$）还要高！

#### 分块版本 2（按 `CHUNK_SIZE` 行批量生产—消费，Slide 20）

```c
int WIDTH = 1024;
int HEIGHT = 1024;
float input[(WIDTH+2) * (HEIGHT+2)];
float tmp_buf[WIDTH * (CHUNK_SIZE+2)];
float output[WIDTH * HEIGHT];
float weights[] = {1.f/3, 1.f/3, 1.f/3};

for (int j=0; j<HEIGHT; j += CHUNK_SIZE) {
  // Produce enough rows of tmp_buf to produce CHUNK_SIZE rows of output
  for (int j2=0; j2<CHUNK_SIZE+2; j2++)
    for (int i=0; i<WIDTH; i++) {
      float tmp = 0.f;
      for (int ii=0; ii<3; ii++)
        tmp += input[(j+j2)*(WIDTH+2) + i+ii] * weights[ii];
      tmp_buf[j2*WIDTH + i] = tmp;
    }

  // Produce CHUNK_SIZE rows of output
  for (int j2=0; j2<CHUNK_SIZE; j2++)
    for (int i=0; i<WIDTH; i++) {
      float tmp = 0.f;
      for (int jj=0; jj<3; jj++)
        tmp += tmp_buf[(j2+jj)*WIDTH + i] * weights[jj];
      output[(j+j2)*WIDTH + i] = tmp;
    }
}
```

- **缓冲区 sizing**：`tmp_buf` 尺寸为 $W \times (\text{CHUNK\_SIZE} + 2)$，合理选择 `CHUNK_SIZE` 使整个缓冲区恰好放入缓存，从而完整捕获**生产者—消费者局部性（producer-consumer locality）**。
- **工作量分摊（以 `CHUNK_SIZE = 16` 为例）**：
  - Step 1：生产 $16 + 2 = 18$ 行 `tmp_buf`，工作量 $18 \times 3 \times W$；
  - Step 2：生产 $16$ 行 `output`，工作量 $16 \times 3 \times W$；
  - 整幅图像总工作量：$\frac{18 + 16}{16} \times 3 \times W \times H = \frac{34}{16} \times 3 WH = 6.375 WH \approx 6.4 \times \text{WIDTH} \times \text{HEIGHT}$。
- 随着 `CHUNK_SIZE` 增大，边界 2 行的冗余重算被快速摊薄，总工作量趋近于双遍算法的理论最优值 $6 \times \text{WIDTH} \times \text{HEIGHT}$。

### 2.4 手写极限优化 C++ 代码的噩梦（Slides 12, 21–22）

即便完成了上述分块融合，距离榨干现代处理器性能仍有很长距离（Slide 21）：
- 尚未对循环做**多核并行化**（Multi-core execution）；
- 尚未利用 **SIMD 向量指令**执行循环体；
- 尚未应用循环展开（Loop unrolling）等基础优化。

当把多核并行、$256 \times 32$ 二维分块、双遍缓存融合与 SSE 向量内建函数（intrinsics）全部手工写入 C++ 后，就得到了 Slides 12 与 22 展示的代码：

![Slide 22：手工优化的 3x3 图像模糊 C++ SSE 代码——在四核 CPU 上提速约 10 倍，但绑定 SSE、仅限 CPU 且极难阅读维护](/assets/images/aiperfoptimization_s22.png)

以下是幻灯片中 `fast_blur` 的完整源码转录（对应 Slide 22 图像）：

```cpp
void fast_blur(const Image &in, Image &blurred) {
  __m128i one_third = _mm_set1_epi16(21846);
  #pragma omp parallel for
  for (int yTile = 0; yTile < in.height(); yTile += 32) {
    __m128i a, b, c, sum, avg;
    __m128i tmp[(256/8)*(32+2)];
    for (int xTile = 0; xTile < in.width(); xTile += 256) {
      __m128i *tmpPtr = tmp;
      for (int y = -1; y < 32+1; y++) {
        const uint16_t *inPtr = &(in(xTile, yTile+y));
        for (int x = 0; x < 256; x += 8) {
          a = _mm_loadu_si128((__m128i*)(inPtr-1));
          b = _mm_loadu_si128((__m128i*)(inPtr+1));
          c = _mm_load_si128((__m128i*)(inPtr));
          sum = _mm_add_epi16(_mm_add_epi16(a, b), c);
          avg = _mm_mulhi_epi16(sum, one_third);
          _mm_store_si128(tmpPtr++, avg);
          inPtr += 8;
      }}
      tmpPtr = tmp;
      for (int y = 0; y < 32; y++) {
        __m128i *outPtr = (__m128i *)(&(blurred(xTile, yTile+y)));
        for (int x = 0; x < 256; x += 8) {
          a = _mm_load_si128(tmpPtr+(2*256)/8);
          b = _mm_load_si128(tmpPtr+256/8);
          c = _mm_load_si128(tmpPtr++);
          sum = _mm_add_epi16(_mm_add_epi16(a, b), c);
          avg = _mm_mulhi_epi16(sum, one_third);
          _mm_store_si128(outPtr++, avg);
}}}}}
```

这段代码的四处关键手写优化对应图中的红色标注：
1. **多核执行（Multi-core execution）**：`#pragma omp parallel for` 沿图像垂直方向按 32 行条带并行划分；
2. **修改迭代顺序（Modified iteration order）**：$256 \times 32$ 二维 Tile 分块迭代以最大化缓存命中率；
3. **双遍融合为一（Two passes fused into one）**：局部栈数组 `tmp[(256/8)*(32+2)]` 常驻 L1/L2 缓存，第二遍直接从缓存读取中间数据；
4. **使用 SIMD 向量内建指令**：128 位 SSE 寄存器一次处理 8 个 `uint16_t` 像素，并用定点数乘法 `_mm_mulhi_epi16(sum, 21846)`（因 $\lceil 2^{16}/3 \rceil = 21846$）代替除法。

**评价**：
- **优点**：在四核 CPU 上比原始双遍 C 代码快约 **10 倍**；
- **致命缺陷**：硬编码绑定 SSE（甚至无法直接利用 AVX2），仅限 CPU 执行，且代码意图被底层优化彻底淹没，几乎看不出在算什么（更遑论在更大管线中修改算法或迁移到 GPU）。

---

## 3. Halide 语言：算法与调度彻底解耦（Slides 23–37）

Halide 的核心革命在于提出**两套正交的表示（Representations）**：一套声明式语言描述**“算什么”（Algorithm）**，另一套调度语言描述**“怎么算”（Schedule）**。

### 3.1 Halide 算法表示与 DAG 模型（Slides 23–27）

Halide 是嵌入在 C++ 中的简洁领域专用语言，用于描述一系列图像处理操作（Slide 23）：

```cpp
Var x, y;
Func blurx, blury, bright, out;
Halide::Buffer<uint8_t> in = load_image("myimage.jpg");
Halide::Buffer<uint8_t> lookup = load_image("s_curve.jpg");  // 255-pixel 1D image

// perform 3x3 box blur in two-passes
blurx(x,y) = 1/3.f * (in(x-1,y)    + in(x,y)      + in(x+1,y));
blury(x,y) = 1/3.f * (blurx(x,y-1) + blurx(x,y) + blurx(x,y+1));

// brighten blurred result by 25%, then clamp
bright(x,y) = min(blury(x,y) * 1.25f, 255);

// access lookup table to contrast enhance
out(x,y) = lookup(bright(x,y));

// execute pipeline to materialize values of out in range (0:1024,0:1024)
Halide::Buffer<uint8_t> result = out.realize(1024, 1024);
```

**核心概念（Slides 23–25）：**
- **Halide 函数（`Func`）**：定义在 $N$ 维离散整数坐标域上的无限值集合，将整数坐标映射到数值（例如对应像素的颜色）。
- **Halide 表达式（Expression）**：无副作用（side-effect free）的纯表达式，描述如何根据其他函数的值来计算当前函数在定义域某一点的值。
- **有向无环图（DAG，Slide 24）**：上述管线构成如下数据流 DAG：`myimage.jpg -> in -> blurx -> blury -> bright -> out`，同时 `s_curve.jpg -> lookup -> out`。
- **声明式点态视角（Declarative point-wise view，Slide 25）**：算法只定义计算每个点**需要什么依赖值**，**完全不规定迭代顺序**，也**不规定哪些中间域值需要被物化存储**；对定义域各点的遍历是隐式的（无显式循环）。

对于单独的两遍 $3 \times 3$ 模糊，算法部分仅需数行代码（Slide 25）：

```cpp
Var x, y;
Func blurx, out;
Halide::Buffer<uint8_t> in = load_image("myimage.jpg");

// perform 3x3 box blur in two-passes
blurx(x,y) = 1/3.f * (in(x-1,y)    + in(x,y)      + in(x+1,y));
out(x,y)   = 1/3.f * (blurx(x,y-1) + blurx(x,y) + blurx(x,y+1));

// execute pipeline on domain of size 1024x1024
Halide::Buffer<uint8_t> result = out.realize(1024, 1024);
```

在真实生产环境中，图像处理管线的复杂程度远超双遍模糊（Slide 26）：

| 基准应用（Benchmark） | Halide 函数数量（Number of Halide functions） |
| :--- | :---: |
| Two-pass blur（双遍模糊） | 2 |
| Histogram equalization（直方图均衡） | 7 |
| Bilateral filter（双边滤波） | 8 |
| Unsharp mask（非锐化掩模） | 9 |
| Max-brightness filter（最大亮度滤波） | 9 |
| Harris Corner detection（Harris 角点检测） | 13 |
| Non-local means denoising（非局部均值去噪） | 13 |
| Camera RAW processing（相机 RAW 管线） | 30 |
| Multi-scale interpolation（多尺度插值） | 52 |
| VGG-16 deep network eval（VGG-16 深度网络推理） | 64 |
| Synthetic depth-of-field（合成景深） | 74 |
| Local-laplacian filter（局部拉普拉斯滤波） | 103 |

真实世界生产应用可能包含成百上千个函数——例如 **Google HDR+ 管线拥有超过 2000 个 Halide 函数**。

#### 一种串行默认实现（Slide 27）

若不对上述双遍模糊指定任何特殊优化（等价于全局分别求值），其等价的“类 C”循环嵌套如下：

```c
allocate in(1024+2, 1024+2);   // (width,height)... initialize from image
allocate blurx(1024,1024+2);   // (width,height)
allocate out(1024,1024);       // (width,height)

for y=0 to 1024+2:
   for x=0 to 1024:
      blurx(x,y) = ... // compute from in

for y=0 to 1024:
   for x=0 to 1024:
      out(x,y) = ... // compute from blurx
```
*(注：原片第 27、31 页伪代码曾将两维上界简写为 `y=0 to 1024`、`x=0 to 1024+2`，按其上方 `allocate blurx(1024, 1024+2)` 与水平/垂直 stencil 边界实际对应 `y` 方向多 2 行。)*

### 3.2 第二套表示：调度原语与循环嵌套变换（Slides 28–34）

任何系统设计的核心都是**为任务选择“正确”的表示（Slide 28）**：
- 好的表示具有**高生产力**：体现思考问题的自然方式；
- 好的表示使系统能够提供**有价值的服务**：验证/提供特定保证（正确性、资源边界、守恒量、类型检查），以及性能转换（并行化、向量化、专用硬件利用）。

现在，任务不再是表达图像处理算法本身，而是**为一个给定的 Halide 程序生成高效的硬件实现**。为此，Halide 引入了第二套表示——**调度（Schedule，Slide 29）**：

```cpp
Func blurx, out;
Var  x, y, xi, yi;
Halide::Buffer<uint8_t> in = load_image("myimage.jpg");

// the "algorithm description" (declaration of what to do)
blurx(x,y) = (in(x-1, y) + in(x,y) + in(x+1,y)) / 3.0f;
out(x,y)   = (blurx(x,y-1) + blurx(x,y) + blurx(x,y+1)) / 3.0f;

// "the schedule" (how to do it)
out.tile(x, y, xi, yi, 256, 32).vectorize(xi, 8).parallel(y);
blurx.compute_at(out, x).vectorize(x, 8);

// execute pipeline on domain of size 1024x1024
Halide::Buffer<uint8_t> result = out.realize(1024, 1024);
```
*(注：Slide 29 简写为 `blurx.compute_at(x)`，Slide 33–34 给出了完整标准语法 `blurx.compute_at(out, x)`。)*

这两行简洁的调度代码精确刻画了整个并行执行“草图”，同时将底层平台相关代码生成（线程调度、SIMD 内建指令、边界处理）全权交给 Halide 编译器：
- `out.tile(x, y, xi, yi, 256, 32)`：对 `out` 采用 $256 \times 32$ 的二维分块迭代顺序（外层循环变量为 `x, y`，块内循环变量为 `xi, yi`）；
- `.vectorize(xi, 8)`：将块内最内层循环 `xi` 向量化为 8 宽 SIMD；
- `.parallel(y)`：使用多线程并行化外层 Tile 行循环 `y`（如 Slide 30 所示，不同线程 `t0, t1, ...` 并行处理不同块行，每个线程内部按二维分块顺序串行迭代）；
- `blurx.compute_at(out, x)`：针对 `out` 的每一个二维 Tile 按需生产所需的 `blurx` 元素；
- `.vectorize(x, 8)`：对 `blurx` 的最内层 `x` 循环进行 8 宽向量化。

#### 三种典型循环嵌套调度方案的精确对比（Slides 31–34）

通过调整 `compute_root()` 与 `compute_at(...)` 的位置，Halide 在**完全不改动算法代码**的前提下，生成结构截然不同的循环嵌套树与内存分配：

**方案 A：全局物化 `blurx.compute_root()`（Slide 31）**
- **调度**：`blurx.compute_root();`
- **循环嵌套树**：`<root>` 下依次挂载 `Alloc in`、`Alloc out`、`Alloc blurx`、计算 `blurx` 的两层循环（`blurx_y_loop -> blurx_x_loop`），以及计算 `out` 的两层循环（`out_y_loop -> out_x_loop`）。
- **等价 C 代码**：先分配完整 `blurx(1024, 1024+2)` 并算完整个中间图像，再算 `out(1024, 1024)`。无任何冗余计算，但 `blurx` 必须落盘主存再读回，生产者—消费者局部性最差。

**方案 B：极细粒度按点计算 `blurx.compute_at(out, xi)`（Slide 32）**
- **调度**：
  ```cpp
  out.tile(x, y, xi, yi, 256, 32);
  blurx.compute_at(out, xi);
  ```
- **循环嵌套树**：`<root>` 下挂载 `out_y_loop -> out_x_loop -> out_yi_loop -> out_xi_loop`，在最内层 `out_xi_loop` 内部挂载 `Alloc blurx` 与 `blurx_y_loop`。
- **等价 C 代码**：
  ```c
  allocate in(1024+2, 1024+2);   // (width,height)... initialize from image
  allocate out(1024,1024);       // (width,height)
  for y=0 to num_tiles_y:
     for x=0 to num_tiles_x:
        for yi=0 to 32:
           for xi=0 to 256:
              idx_x = x*256+xi;
              idx_y = y*32+yi;
              allocate blurx(1, 3);
              // compute 3 elements of blurx needed for out(idx_x, idx_y) here
              for blurx_y=0 to 3:
                 blurx(0, blurx_y) = ... // compute blurx from in
              out(idx_x, idx_y) = ...    // compute out from blurx
  ```
- **特征**：每次仅需分配 **3 个元素**（寄存器即可容纳），完全消除中间内存带宽开销；但每个 `blurx` 像素被相邻输出像素重复计算 3 次，总计算量激增。

**方案 C：分块按需生产 `blurx.compute_at(out, x)` + 并行与向量化（Slides 33–34）**
- **调度**：
  ```cpp
  out.tile(x, y, xi, yi, 256, 32).vectorize(xi, 8).parallel(y);
  blurx.compute_at(out, x).vectorize(x, 8);
  ```
- **循环嵌套树**：`<root>` 下挂载 `out_y_loop -> out_x_loop`，在 `out_x_loop` 内依次挂载 `Alloc blurx`、`blurx_yi_loop -> blurx_xi_loop` 与 `out_yi_loop -> out_xi_loop`。
- **等价并行循环嵌套（Slide 34）**：
  ```c
  allocate in(1024+2, 1024+2);
  allocate out(1024, 1024);
  for y=0 to num_tiles_y:   // iters of this loop are parallelized using threads
     for x=0 to num_tiles_x:
        allocate blur_x(258, 34);  // buffer for tile blurx (Slide 33 无向量化边界时为 256x34)
        for yi=0 to 32+2:
           for xi=0 to 256+2 BY 8:
              blurx(xi, yi) = ...  // compute blurx from in using 8-wide
                                   // SIMD instructions here
                                   // compiler generates boundary conditions
                                   // since 256+2 isn't evenly divided by 8
        for yi=0 to 32:
           for xi=0 to 256 BY 8:
              idx_x = x*256+xi;
              idx_y = y*32+yi;
              out(idx_x, idx_y) = ... // compute out from blurx using 8-wide
                                      // SIMD instructions here
  ```
- **特征**：每个 Tile 仅在栈/L1 缓存内分配约 $256 \times 34$（含对齐/halo 边界为 $258 \times 34$）大小的临时缓冲区，在**极低冗余重算（仅 2/32 行边界重叠）**、**片上缓存局部性**与**多核 + 8-wide SIMD 并行**之间取得理想平衡；更关键的是，诸如 `256+2` 不能被 8 整除时的尾边界条件（boundary conditions）均由编译器自动安全生成。

> **延伸注记（与 TVM / 现代张量编译器调度原语体系的对应）**：Halide 的“算法—调度分离”范式直接启发了后续的深度学习编译器 **TVM**（Chen et al., OSDI 2018）。在 Halide 与 TVM 的完整调度原语集里，除了本讲重点展示的 `tile`、`parallel`、`vectorize`、`compute_root`、`compute_at`，还包含基础循环变换原语：**`split`**（将单维循环拆分为外层与内层，2D `tile` 即是两维 `split` 加 `reorder` 的组合）、**`reorder`**（交换循环嵌套顺序以优化内存步长与空间局部性）、**`fuse`**（将多个嵌套循环合并为单维循环以扩大并行度）、**`unroll`**（循环展开以减少分支开销并暴露指令级并行 ILP），以及 **`store_at`**（将存储分配与计算层级解耦，支持循环缓冲区滑动窗口）。这些原语共同构成跨算子融合（核级与局部图级融合）的统一形式化语言。

### 3.3 Halide 的设计哲学、语言约束与早期学术成果（Slides 35–37）

**Halide 的核心哲学（Slide 35）：**
- 程序员负责清晰描述图像处理算法；
- 专家程序员虽然拥有“如何在目标机器上高效调度”的硬件直觉，但手写底层实现既慢又繁琐，因此 Halide 提供第二套语言用于表达高阶调度决策（代码循环结构、循环展开/向量化/多核并行化）；
- 早期 Halide 编译器本身“并不聪明”（is not smart），它提供的核心服务是**机械、无错地将高阶调度转化为目标机器的底层机制**（如 `pthreads`、AVX/SSE/NEON intrinsics、CUDA 等）。

**语言约束（使编译器得以提供上述服务，Slide 36）：**
- 应用领域限定在**规则 $N$ 维域（regular N-D domains）**上的计算；
- 仅支持**前馈管线（feed-forward pipelines）**（外加对归约 Reduction 与固定深度递归的专门支持）；
- 所有数据依赖必须可由编译器在**编译期推断（inferable by compiler）**。

**初版学术评估结果（Ragan-Kelley 2012，Slide 37）：**
1. **应用 1：相机 RAW 处理管线**（将 RAW 传感器数据转换为 RGB 图像）
   - 原始基线：463 行手工调优的 ARM NEON 汇编代码；
   - Halide 实现：**代码量减少 2.75 倍，性能快 5%**。
2. **应用 2：双边滤波（Bilateral filter）**（广泛使用的保边去噪滤波）
   - 原始基线：122 行 C++ 代码；
   - Halide 实现：**34 行算法 + 6 行调度**；
   - **CPU 性能提速 5.9 倍**；
   - **GPU 性能比手写 CUDA 还快 2 倍**。

---

## 4. 自动生成 Halide 调度：树搜索与 AI 学习代价模型（Slides 38–44）

### 4.1 人工编写调度的瓶颈与问题建模（Slides 38–39）

尽管 Halide 极大降低了实现成本，工业界实践暴露出新的瓶颈（Slide 38）：
- 事实证明，**极少数程序员具备写出优秀 Halide 调度的能力**——例如在 Google，有 80 多名工程师编写 Halide 算法，但只有极少数专家被信任编写调度代码。
- **解决方案**：扩展编译器以分析 Halide 程序并自动生成高效调度（Adams et al., SIGGRAPH 2019, *"Learning to Optimize Halide with Tree Search and Random Programs"*）。

**将调度建模为顺序决策过程（Slide 39）：**
从程序 DAG 的**末端（输出节点）向前反向遍历**，针对每个节点 $N$（例如示例 DAG $h \to g \to f$ 中先调度 $f$、再调度 $g$、最后调度 $h$）：
1. 选择当前节点 $N$ 在现有循环嵌套树中的放置位置（即确定 `N.compute_at(...)`）；
2. 为节点 $N$ 选择合适的 Tile 分块尺寸（默认假设外层维度通过多线程并行，最内层维度通过 SIMD 向量化）；
3. 重复上述步骤，直至整个 DAG 全部完成调度。

### 4.2 大规模调度空间搜索与轻量级 MLP 代价模型（Slides 40–41）

每一步决策都产生多个分支，形成一棵庞大的搜索树（每个节点代表一个**部分已调度的 DAG** 及其估计开销），系统利用**贪心搜索（Greedy Search）或束搜索（Beam Search）**在海量调度空间中寻找代价最低的方案（Slide 40）。

**核心挑战**：一次自动调度往往需要搜索**数十万甚至上百万个候选调度**——如果每个候选都实际编译并在真机上运行计时，开销完全无法承受。那么如何快速获取每个部分/完整调度的代价？

**使用 AI 进行代价估计（Slide 41）：**
- **输入与输出**：给定“程序 + 调度”特征，快速预测其运行代价；
- **推理速度**：采用一个**简单的多层感知机（MLP）**，单次调度评估仅需**几十微秒**（例如在 **166 秒内测试了 140 万个调度方案**）；
- **训练方式**：在大量**随机生成的 Halide 程序数据库**上训练，通过真实编译并运行这些训练程序来采集 Ground-Truth 执行耗时；
- **关键工程技巧（Slide 41 脚注）**：在实践中，MLP 并不直接端到端吐出一个无约束的标量延迟，而是**预测 27 个系数，并将这些系数代入一个手工构建的结构化硬件代价模型**中计算最终代价——兼顾了领域物理先验与数据驱动拟合能力。

### 4.3 自动调度器实测效果与核心启示（Slides 42–44）

- **Adams 2019 结论（Slide 42）**：在 CPU 图像处理应用上，自动调度器生成的调度在相对吞吐量（输出像素/秒）上已**与已知最强的人类专家手写调度不相上下**——想要靠手工写出比 Halide 自动调度器更快的 CPU 调度已非常困难。
- **为专家节省大量调优时间（Slide 43，注：此图为早期 Mullapudi 2016 的对比结果，早于 Adams 2019）**：

![Slide 43：Mullapudi 2016 自动调度器与两位人类 Halide 专家（Dillon 与 Andrew）在三类任务上随调优时间变化的吞吐量对比](/assets/images/aiperfoptimization_s43.png)

从三张曲线图可以看出：
- **非局部均值去噪（Non-local means denoising，0–120 分钟）**：自动调度器（绿线）瞬间给出的基线吞吐量，两位专家花近 110 分钟手工调优仍仅勉强接近；
- **镜头模糊（Lens blur，0–50 分钟）**：自动调度器（绿线）在 50 分钟内始终显著领先两位专家；
- **最大滤波器（Max filter，0–50 分钟）**：Dillon 耗时约 35 分钟追平自动调度器，Andrew 在约 25 分钟时反超并在 40 余分钟后凭借深度领域技巧取得约 2 倍吞吐量——说明自动调度器既能直接给出高质量结果，也能极大压缩人类专家探索的起步时间。

**关键收获（Takeaways，Slide 44）：**
- Halide 调度原语最初是为了提升人类性能专家编写图像处理调度的生产力而设计的；
- 但事实证明，**这套高阶调度抽象同时提供了一套清晰、结构化的方法来枚举所有合法调度空间，从而使自动化搜索成为可能**；
- 试想如果直接在原始 C++ 程序的任意等价变换空间里做自动搜索，空间既无结构又无法保证语义等价，几乎是不可能完成的任务。

---

## 5. 前沿演进：大语言模型（LLM）代码生成与自主性能优化 Agent（Slides 45–55）

随着大语言模型在代码生成与系统推理能力上的突破，本讲最后一部分探讨第三大思路：**如何让 LLM Agent 扮演高性能计算工程师的角色，自动完成算子编写与硬件优化？**

### 5.1 基于反思的试错优化闭环（Trial and Error via Reflection，Slide 46）

直接让 LLM 一次性写出最优 CUDA 代码往往效果有限，更有效的范式是将 LLM 接入“编译—执行—性能剖析（Profile）—反思（Reflect）—改写”的闭环反馈系统：

1. **初始生成提示词（Starting Code + LLM Prompt）**：
   > *"You are a performance optimization engineer in CS149. Please rewrite the following PyTorch code as high performance code in CUDA. Keep in mind the following code optimization principles we discussed in class..."*
   （“你是 CS149 的一名性能优化工程师。请将以下 PyTorch 代码改写为高性能 CUDA 代码，并牢记我们在课上讨论的各项代码优化原则……”）
2. **执行与硬件性能剖析（Execute / Profile）**：
   编译运行生成的 CUDA 代码并采集真实硬件指标，例如：
   - 正确性（Correct）：`Y / N`
   - 运行耗时（Timing）：`32 ms`
   - 硬件性能计数器统计（Stats）：
     - `SM util`: `42%`
     - `DRAM util`: `89%`
     - `L2 cache hit rate`: `68%`
3. **反思与定向迭代提示词（Reflection Prompt）**：
   > *"You are an optimization engineer in CS149. Given the input code and the profiling statistics produced by running the code on a H100 GPU, reflect on what might be slowing the program down. Then, given the code and your reflection, make an edit to the code to address the reason for the slowdown that you identified."*
   （“给定输入代码以及在 H100 GPU 上运行产生的性能剖析统计数据，请反思是什么拖慢了程序。随后结合代码与你的反思，对代码进行修改以解决你所识别的性能瓶颈。”）

### 5.2 KernelBench 与面向 DNN 的现代 DSL 生态（Slides 47–48）

- **KernelBench（Slide 47）**：一个包含**数百个 PyTorch Kernel** 的评测基准，用于衡量 LLM Agent 自动生成**既正确又快速**的 CUDA Kernel 的能力。
- **面向深度神经网络的 DSL 同样助力 LLM 自动化（Slide 48）**：
  正如 Halide 简化了人类和传统自动调度器的优化空间，面向 AI 加速器的现代领域专用语言/模板库——**Triton**、**CUTLASS / CuTe**、**TileLang**（以及工业界广泛部署的图级+核级编译栈如 PyTorch `torch.compile` / **TorchInductor**，它先捕获计算图并做图级算子融合，再自动降级生成 Triton 或 C++/OpenMP 内核）——同样大幅降低了 LLM 的优化门槛：
  - **优势**：LLM 现在只需要**组装高性能原语（如 Tile 级内存搬运、张量核矩阵乘与融合算子模板）**，而不必从零编写极易出错的底层线程级 CUDA 同步与指针算术，从而显著降低**正确性错误与幻觉（hallucinations）**的概率；
  - **挑战**：对于使用面相对较窄或较新的 DSL（例如 TileLang、最新 CuTe/NKI 接口），LLM 预训练数据量较少，短期内可能难以稳定写出语法与语义完全正确的代码（但随着生态积累与数据增长，这一瓶颈将逐步缓解）。

### 5.3 提升 LLM 性能优化 Agent 的四大进阶路线（Slides 49–54）

这引出了一个极具启发性的开放问题（Slide 49）：**一个 LLM Agent 能否成为一名顶尖的 CS149 学生？如果可以，需要付出多大的 Token 算力成本？**

课程系统梳理了当前推动 LLM Agent 自我进化的四种技术路线：

1. **思路 1：基于经验微调专用 LLM（Fine-tune LLMs based on experience，Slide 50）**
   - 收集大量编程与优化轨迹经验，针对特定类型的性能优化任务微调专用 LLM；
   - **局限**：需要海量任务样本，且依赖对大规模基座模型进行微调的算力与基础设施。
2. **思路 2：构建“范例解数据库”驱动的自进化 Agent（Database of example solutions，Slides 51–52）**
   - Agent 在解题过程中不断积累一个高质量 Kernel 编程范例库（例如使用 **ThunderKittens** 或 **CuTe** 编写的优秀实现）；
   - **关键设计**：数据库中**不仅存储最终代码解，更存储完整的优化决策序列（sequence of optimization decisions）**；
   - 面对新问题时，工作流为：`初始代码/问题描述 -> 从数据库检索最相关范例 -> LLM 生成代码 -> 执行与 Profile -> 结果反哺更新数据库`；
   - **实验成效（Slide 52）**：在“为领域专用加速器（DSA）编写 ML 库函数”以及“数据库编程任务”两类基准上，相较无数据库的初始 LLM 基线，基于范例数据库的自进化 Agent 在**成功解题数量**（注：该图纵轴衡量的是正确解决的问题数而非运行速度）上取得了显著提升。
3. **思路 3：基于经验自动优化 Prompt（Optimizing prompts from experience，Slide 53）**
   - 与思路 2 架构类似，但不止于检索历史范例，而是引入一个 **Prompt Optimizer（提示词优化器）**；
   - Prompt Optimizer 审查多轮 `LLM -> 执行/Profile -> 结果` 的优化轨迹，尝试将零散的试错经验**抽象总结为普适的重要硬件事实与优化原则**，动态更新提供给 LLM 的系统 Prompt。
4. **思路 4：穷举/启发式搜索 + LLM Agent 混合范式（Slide 54）**
   - 将传统的结构化搜索自动调优技术（如 Halide autotuner、TVM auto-scheduler）与上述 LLM Agent 反思/检索/提示词优化技术相结合；
   - **权衡**：编译与搜索阶段的优化成本极高，但往往能产出当前最顶尖的性能结果。

### 5.4 全讲总结（Slide 55）

- 底层性能优化需要极高的系统与硬件专业门槛；
- 即便对人类专家而言，手工调优依然繁琐、枯燥且耗时；
- 每当硬件架构换代（新 GPU/加速器）或算子形状略有变化，这套昂贵的调优过程就必须重头再来；
- 与此同时，科技公司每年在 AI 算力上投入高达**数千万至数亿美元甚至更多**（10's to 100's of millions of dollars a year or more）；
- 因此，**AI 性能优化是自动化的绝佳战场**；
- 未来的顶尖 CS149 工程师很可能会与自动化优化 Agent 协同工作，借此加速自己的系统思考与工程迭代；
- 一个值得持续深思的业界核心争论正在上演：**最终决定自动优化成败的真正价值，究竟在于高明的 DSL 抽象设计，还是在于强大的 LLM Agent 本身？**
