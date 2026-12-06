本讲对应 Stanford CS149（2025 年秋季学期）第 13 讲：**领域专用编程系统与自动性能优化**（*Domain-Specific Programming Systems and Automatic Performance Optimization*）。课程聚焦于如何显著提升并行性能优化的工程生产力——既让人类性能专家能够高效表达复杂的底层优化决策，也借助编译器自动化搜索与大语言模型（LLM）逐步实现自动性能优化。全讲从“性能—生产力—通用性”三角权衡出发，先通过 $3 \times 3$ 图像盒式模糊的手写 C++ 与 SSE 极致调优案例剖析传统底层编程的痛点，继而系统阐述 **Halide** 领域专用语言（DSL）的声明式算法表示、调度原语与循环嵌套变换，再深入讲解结合树搜索与轻量级机器学习代价模型的 Halide 自动调度器，最后延伸至面向 GPU Kernel 编写的 **LLM 代码生成、反思闭环、范例检索、提示词自进化与混合树搜索**等前沿范式。

---

## 1. 性能优化的生产力困境与领域专用语言（Slides 01–08）

### Slide 01 · 课程标题：领域专用编程系统与自动性能优化

![Slide 01：Lecture 13 课程标题页——领域专用编程系统与自动性能优化](/assets/slides/lec13/slide-01.jpg)

- **课程名称**：Parallel Computing（并行计算）——Stanford CS149, Fall 2025。
- **第 13 讲主题**：*Lecture 13: Domain-Specific Programming Systems and Automatic Performance Optimization*（领域专用编程系统与自动性能优化）。

### Slide 02 · 今日议程：提升性能优化生产力的三大核心思路

![Slide 02：今日议程与提升性能优化生产力的三大核心思路](/assets/slides/lec13/slide-02.jpg)

- **核心议题**：探讨能够提升性能优化生产力的机制与技术——既通过让人类专家程序员更加高效，也通过自动化手段来实现。
- **核心思路 1**：提高抽象层级（raise level of abstraction）。
- **核心思路 2**：智能搜索（intelligent search）。
- **前沿思路 3**（Emerging）：利用现代大语言模型（LLM）的问题求解能力与代码生成能力。

### Slide 03 · 底层并行编程的人才稀缺与低生产力现实

![Slide 03：CS149 级别的并行程序员稀缺且底层语言优化生产力低下](/assets/slides/lec13/slide-03.jpg)

- **现实痛点**：
  - 受过 CS149 级别系统训练的并行程序员非常稀缺（*CS149 educated programmers = hard to find*）。
  - 使用 C++、ISPC、CUDA 等底层语言进行性能优化的**生产力极低**（*Proof by assignments 1, 2, 3, 4, etc…*——课程前四次编程作业已经充分证明了这一点）。
- **图示解析**：幻灯片下方陈列了传统并行计算与硬件系统开发的 8 本经典工具书与系统手册，直观体现了极高的学习与工程门槛：
  - 上排（从左至右）：*MPI: The Complete Reference*、*Pthreads Programming*（O'Reilly）、*Parallel Programming in OpenMP*、*Verilog Digital System Design*（第 2 版）；
  - 下排（从左至右）：*CUDA by Example*、*Heterogeneous Computing with OpenCL*、*Professional Assembly Language*，以及 Linux 的 `numa(3)` 手册页（`numa - NUMA policy library`，`#include <numa.h>`）。

### Slide 04 · 理想的并行编程语言：三难权衡三角

![Slide 04：Pat Hanrahan 设计的理想并行编程语言三角权衡图](/assets/slides/lec13/slide-04.jpg)

- **图示解析**（本页及后续两页幻灯片设计致谢 Pat Hanrahan）：
  - 绿色三角形的三个顶点分别代表编程语言设计的三大追求：**性能**（Performance，顶角）、**生产力**（Productivity，左下角）与**通用性**（Generality，右下角）。
  - 三角形正中央绘制了一只彩虹光环中的**独角兽**，象征同时兼顾极致性能、极高生产力与完全通用性的“理想并行编程语言”——在现实的通用语言设计中，这种完美形态几乎如同独角兽一般难以企及。

### Slide 05 · 主流编程语言在权衡三角中的位置

![Slide 05：主流编程语言在性能、生产力与通用性三角中的分布](/assets/slides/lec13/slide-05.jpg)

- **主题**：主流编程语言分布（非穷举 `;-)`，设计致谢 Pat Hanrahan）。
- **图示解析**：绝大多数通用编程语言都只能落在三角形的某一条边上，被迫在三个维度中舍弃其一：
  - **底边**（兼顾高生产力与高通用性，但牺牲性能）：Python、Ruby、JavaScript（JS）、PHP；
  - **右边**（兼顾高性能与高通用性，但牺牲开发生产力）：C/C++、Java、Rust、NVIDIA CUDA。

### Slide 06 · 破局之道：领域专用语言（DSL）

![Slide 06：通往高生产力与异构并行高性能的路径——领域专用语言](/assets/slides/lec13/slide-06.jpg)

- **核心结论**：前进方向 $\Rightarrow$ **领域专用语言**（Domain-Specific Languages，设计致谢 Pat Hanrahan）。
- **图示解析**：
  - 顶部顶点进一步明确为**性能：异构并行**（Performance: Heterogeneous Parallelism）。
  - 既然通用语言难以同时获得高性能与高生产力，破局的关键在于主动放弃完全通用性，沿三角形的**左边**构建**领域专用语言**（Domain Specific Languages）。
  - 左侧边上自上而下依次标注了三个极具代表性的工业级系统：**SQL**（偏向高性能声明式查询优化）、**MATLAB**（矩阵与数值计算）以及 **PyTorch**（高生产力深度学习张量编程）。

### Slide 07 · 什么是领域专用语言（DSL）

![Slide 07：领域专用语言的定义特征与典型代表](/assets/slides/lec13/slide-07.jpg)

- **领域专用语言**（Domain Specific Languages, DSLs）的核心特征：
  - 面向某一特定应用领域、具有**受限表达能力**（restricted expressiveness）的编程语言；
  - 通常是**高阶的**（high-level）、**声明式的**（declarative）并且**确定性的**（deterministic）。
- **图示案例**：
  - 上排（从左至右）：**OpenGL**（实时图形渲染）、**MATLAB**（数值与矩阵计算）、**MySQL**（关系数据库 SQL 查询）、**TensorFlow**（张量计算与深度学习）；
  - 下排（从左至右）：**Ruby on Rails**（Web 应用框架）、$\text{\TeX}$（文档排版系统）、**PyTorch**（深度学习框架）。

### Slide 08 · 领域专用编程系统的核心思想与软硬件协同

![Slide 08：领域专用编程系统的目标、优势与代价](/assets/slides/lec13/slide-08.jpg)

- **核心思想**：提高表达程序的抽象层级（raise level of abstraction）。
  - **目标 1**：针对目标机器**快速编写**出高性能程序；
  - **目标 2**：**只编写一份程序**，即可在不同架构的机器上高效运行（性能可移植性）。
- **引入面向特定应用领域的高阶编程原语**：
  - **高生产力**（Productive）：使用方式符合直觉、可跨机器移植，且语言原语直接对应目标领域求解问题时的常见计算行为。
  - **高性能**（Performant）：编程系统能够借助**领域知识**（domain knowledge）提供高效、经过深度优化的实现。
    - 给定一台目标机器，系统清楚该领域应当选用何种算法以及采用何种并行化策略；
    - **优化并不止步于将软件高效映射到硬件！硬件平台本身也可以针对这些领域抽象进行专门优化**（即软硬件协同设计）。
- **代价**（Cost）：丧失通用性与完备性（loss of generality/completeness）。

---

## 2. 高性能图像处理实战教程：从朴素 C 到手写 SSE（Slides 09–22）

### Slide 09 · DSL 典型范例：Halide 图像处理语言

![Slide 09：DSL 案例引入——Halide 图像处理领域专用语言](/assets/slides/lec13/slide-09.jpg)

- **DSL 实例**：**Halide**——一种面向图像处理的领域专用语言（a domain-specific language for image processing）。
- **提出者与发表会议**：Jonathan Ragan-Kelley、Andrew Adams 等人，发表于 **SIGGRAPH 2012** 与 **PLDI 2013**。

### Slide 10 · Halide 的工业界落地实践

![Slide 10：Halide 在 Google Pixel 手机相机管线及工业界的应用](/assets/slides/lec13/slide-10.jpg)

- **Google 手机相机处理管线**：Halide 被用于实现 Google 手机（Pixel 系列）的相机成像处理管线，包括 **HDR+** 计算摄影以及**人像模式**（portrait mode）的诸多环节。
- **广泛的工业界应用**：同样应用于 **Instagram**、**Adobe** 等公司的核心图像处理产品。
- **图示解析**：右侧与底部配图展示了 Google Pixel 手机硬件、手机屏幕上的 HDR+ 逆光合影成像效果、背景虚化的人像模式样张，以及带亮度/色彩/饱和度/暗角调节滑块的交互式修图界面。

### Slide 11 · 过渡页：高性能图像处理速成教程

![Slide 11：高性能图像处理速成教程过渡页](/assets/slides/lec13/slide-11.jpg)

- **过渡主题**：*A quick tutorial on high-performance image processing*（高性能图像处理速成教程）——在深入 Halide 设计之前，先通过一个具体的图像滤镜优化实例，亲身体验手写高性能并行代码的复杂度。

### Slide 12 · 一段令人“望而生畏”的高性能代码

![Slide 12：一段极致优化的 C++ SSE 图像模糊代码及其优缺点](/assets/slides/lec13/slide-12.jpg)

- **问题**：这段代码到底在做什么？（标题附带 4 个哭笑不得的表情：`🤔😱😩😭`）
- **优点**（Good）：在四核 CPU 上比最初的双遍（two-pass）代码快约 **10 倍**。
- **缺点**（Bad）：强绑定 **SSE 指令集**（不支持 AVX2），仅限 CPU 执行，而且**几乎完全看不懂它到底在干什么**！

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

### Slide 13 · 直观对比：这段朴素 C 代码在做什么？

![Slide 13：清晰易懂的朴素 C 语言 3x3 盒式模糊代码](/assets/slides/lec13/slide-13.jpg)

与上一页晦涩的 SSE 代码形成鲜明对比，下面这段朴素 C 语言的逻辑一目了然：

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

### Slide 14 · 答案揭晓：$3 \times 3$ 盒式模糊（Box Blur）

![Slide 14：上一页代码所执行的 3x3 盒式模糊效果及局部放大对比](/assets/slides/lec13/slide-14.jpg)

- **结论**：上一页（以及 Slide 12）的代码执行的都是一个 $3 \times 3$ **盒式模糊**（3x3 box blur），即对每个像素取其 $3 \times 3$ 邻域的算术平均。
- **图示解析**：上方展示原图尺寸的模糊前后对比（左图清晰，箭头指向右图轻微模糊）；下方为同一组图像的**局部放大视图**（Zoomed view），更清晰地呈现像素平滑效果。

### Slide 15 · $3 \times 3$ 图像模糊的工作量分析

![Slide 15：2D 3x3 图像模糊的总计算量分析](/assets/slides/lec13/slide-15.jpg)

对 Slide 13 的朴素 2D 卷积代码进行总计算量（Total work）核算：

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

- **每幅图像总工作量**：$9 \times \text{WIDTH} \times \text{HEIGHT}$ 次乘加运算。
- **推广至 $N \times N$ 滤波器**：$N^2 \times \text{WIDTH} \times \text{HEIGHT}$。

### Slide 16 · 可分离滤波器的双遍模糊（Two-Pass Blur）

![Slide 16：2D 可分离滤波器拆分为 1D 水平模糊与 1D 垂直模糊的效果示意图](/assets/slides/lec13/slide-16.jpg)

- **核心性质**：二维可分离滤波器（2D separable filter，例如盒式滤波器或高斯滤波器）可以通过连续执行两次一维（1D）滤波操作来完成等价求值。
- **图示解析**：从左至右依次展示三幅图像：
  1. **输入原图**（Input）；
  2. **水平模糊**（Horizontal Blur）——沿水平方向产生动态拖影般的平滑效果；
  3. **垂直模糊**（Vertical Blur）——对水平模糊结果再做垂直一维滤波，得到最终二维模糊图像。
- **底部注释**：为便于视觉演示，图中特意夸大了模糊半径（最终结果实际为 $30 \times 30$ 模糊，而非 $3 \times 3$）。

### Slide 17 · 双遍 $3 \times 3$ 模糊：计算量、存储与算术强度

![Slide 17：双遍 3x3 模糊代码、数据流图及算术强度分析](/assets/slides/lec13/slide-17.jpg)

将 2D 模糊拆分为两遍 1D 模糊的 C 代码如下（图中标红了新增的中间缓冲区 `tmp_buf` 与两处长度缩减为 3 的内层循环）：

```c
int WIDTH = 1024;
int HEIGHT = 1024;
float input[(WIDTH+2) * (HEIGHT+2)];
float tmp_buf[WIDTH * (HEIGHT+2)];
float output[WIDTH * HEIGHT];

float weights[] = {1.f/3, 1.f/3, 1.f/3};

// 1D horizontal blur（一维水平模糊）
for (int j=0; j<(HEIGHT+2); j++)
  for (int i=0; i<WIDTH; i++) {
    float tmp = 0.f;
    for (int ii=0; ii<3; ii++)
      tmp += input[j*(WIDTH+2) + i+ii] * weights[ii];
    tmp_buf[j*WIDTH + i] = tmp;
  }

// 1D vertical blur（一维垂直模糊）
for (int j=0; j<HEIGHT; j++) {
  for (int i=0; i<WIDTH; i++) {
    float tmp = 0.f;
    for (int jj=0; jj<3; jj++)
      tmp += tmp_buf[(j+jj)*WIDTH + i] * weights[jj];
    output[j*WIDTH + i] = tmp;
  }
}
```

- **右侧数据流图**：`input` 尺寸为 $(W+2) \times (H+2)$ $\to$ 中间缓冲区 `tmp_buf`（黄色高亮）尺寸为 $W \times (H+2)$ $\to$ `output` 尺寸为 $W \times H$。
- **关键开销指标**：
  - **每幅图像总工作量**：$6 \times \text{WIDTH} \times \text{HEIGHT}$（相比单遍 2D 模糊的 $9WH$ 降低三分之一）；
  - **对于 $N \times N$ 滤波器**：$2N \times \text{WIDTH} \times \text{HEIGHT}$（从 $O(N^2)$ 降至 $O(N)$）；
  - **额外存储空间**：需要约 $\text{WIDTH} \times \text{HEIGHT}$ 的额外存储来保存 `tmp_buf`；
  - **算术强度显著降低**（原片标注：*2x lower arithmetic intensity than 2D blur. Why?*）：一方面，当整幅 `tmp_buf` 无法常驻缓存时，双遍实现必须额外将 `tmp_buf` 完整写回主存再读出，导致主存总访存量从约 $2WH$（读 `input` + 写 `output`）翻倍至约 $4WH$；另一方面，总计算量也从 $9WH$ 减少到 $6WH$，使得“计算量 / 访存字节数”之比大幅下滑（精确比值为 $(6/4)/(9/2) = 1/3$，仅访存翻倍这一项就足以使算术强度减半）。

### Slide 18 · 双遍图像模糊的局部性与固有带宽分析

![Slide 18：双遍图像模糊的数据复用、缓存行利用率与固有带宽需求分析](/assets/slides/lec13/slide-18.jpg)

本页在相同双遍代码的基础上，从存储层次与数据局部性视角给出四组逐点剖析（左侧代码以红字高亮访存索引表达式，右侧以箭头指向对应语句）：

1. **模糊算法的固有带宽需求**（Intrinsic bandwidth requirements of blur algorithm）：
   - 应用程序本身**固有只需要**读取输入图像 `input` 的每个元素一次，并写出输出图像 `output` 的每个元素一次。
2. **Pass 1 中对 `input` 数据的访问**（指向 `input[j*(WIDTH+2) + i+ii]`）：
   - 来自 `input` 的每个数据被复用 3 次（首次加载后立刻在紧接着的两次 `i` 循环迭代中被复用，此后永不再加载）。
   - **完美的缓存行为**（Perfect cache behavior）：绝不重复从主存加载所需数据超过一次。
   - **完美的缓存行利用**（Perfect use of cache lines）：不会将不需要的数据加载进缓存。
3. **双遍实现的核心额外开销**（红色高亮，双向箭头分别指向写入和读取 `tmp_buf` 的语句）：
   - 对 `tmp_buf` 的加载与存储操作属于纯粹的**额外开销**（*this memory traffic is an artifact of the two-pass implementation: it is not intrinsic to computation being performed*——这部分访存流量只是双遍实现方式人为引入的副产品，而非所执行计算本身的固有需求）。
4. **Pass 2 中对 `tmp_buf` 数据的访问**（指向 `tmp_buf[(j+jj)*WIDTH + i]`）：
   - 来自 `tmp_buf` 的每个数据同样被复用 3 次（但在两次复用之间穿插访问了三行图像数据）。
   - 只要缓存容量足够容纳**三行图像数据**（three rows of image），就永远不会重复加载所需数据超过一次。
   - 同样具有完美的缓存行利用率（不加载无用数据）。

### Slide 19 · 分块融合版本 1（Chunked v1）：逐行生产与消费

![Slide 19：双遍图像模糊的分块融合版本 1——仅分配 3 行 tmp_buf 但总计算量暴涨至 12WH](/assets/slides/lec13/slide-19.jpg)

为了消除 `tmp_buf` 溢出缓存所带来的主存读写开销，尝试将两遍循环融合：只分配 3 行大小的中间缓冲区，每计算 1 行输出就现算其所需的 3 行 `tmp_buf`：

```c
int WIDTH = 1024;
int HEIGHT = 1024;
float input[(WIDTH+2) * (HEIGHT+2)];
float tmp_buf[WIDTH * 3];
float output[WIDTH * HEIGHT];

float weights[] = {1.f/3, 1.f/3, 1.f/3};

for (int j=0; j<HEIGHT; j++) {
  for (int j2=0; j2<3; j2++)
    for (int i=0; i<WIDTH; i++) {
      float tmp = 0.f;
      for (int ii=0; ii<3; ii++)
        tmp += input[(j+j2)*(WIDTH+2) + i+ii] * weights[ii];
      tmp_buf[j2*WIDTH + i] = tmp;
    }

  for (int i=0; i<WIDTH; i++) {
    float tmp = 0.f;
    for (int jj=0; jj<3; jj++)
      tmp += tmp_buf[jj*WIDTH + i] * weights[jj];
    output[j*WIDTH + i] = tmp;
  }
}
```

- **红色标注与右侧数据流图**：
  - 仅需分配 **3 行**中间缓冲区 `tmp_buf`（尺寸 $W \times 3$，对应右侧图中 `input` 顶部 3 行黄色条带 $\to$ 黄色小条 `tmp_buf (Wx3)` $\to$ `output` 中的 1 行细黄色条带）；
  - 第一个内层循环：生产 3 行 `tmp_buf`（仅生产计算 1 行输出所需的数据）；
  - 第二个内层循环：将这 3 行组合起来得到 1 行 `output`。
- **工作量与缓存分析**：
  - 每行输出的总工作量：
    - Step 1：$3 \times 3 \times \text{WIDTH}$；
    - Step 2：$3 \times \text{WIDTH}$；
  - **每幅图像总工作量** $= 12 \times \text{WIDTH} \times \text{HEIGHT}$ `????`（因为相邻输出行之间重复计算了 2 行 `tmp_buf`，总工作量反倒比未分离的 2D 模糊 $9WH$ 还要高！）；
  - 优点在于：只要 `tmp_buf` 能放入缓存，所有从 `tmp_buf` 的读取都会命中缓存。

### Slide 20 · 分块融合版本 2（Chunked v2）：按 `CHUNK_SIZE` 批量生产与消费

![Slide 20：双遍图像模糊的分块融合版本 2——按 CHUNK_SIZE 分块摊薄边界冗余重算](/assets/slides/lec13/slide-20.jpg)

为了保留片上缓存局部性同时大幅摊薄边界重复计算，将融合粒度从 1 行扩大为 `CHUNK_SIZE` 行（注：原幻灯片外层 `for` 循环步进处简写为 `j+CHUNK_SIZE`，实际语义为 `j += CHUNK_SIZE`）：

```c
int WIDTH = 1024;
int HEIGHT = 1024;
float input[(WIDTH+2) * (HEIGHT+2)];
float tmp_buf[WIDTH * (CHUNK_SIZE+2)];
float output[WIDTH * HEIGHT];

float weights[] = {1.f/3, 1.f/3, 1.f/3};

for (int j=0; j<HEIGHT; j += CHUNK_SIZE) {
  for (int j2=0; j2<CHUNK_SIZE+2; j2++)
    for (int i=0; i<WIDTH; i++) {
      float tmp = 0.f;
      for (int ii=0; ii<3; ii++)
        tmp += input[(j+j2)*(WIDTH+2) + i+ii] * weights[ii];
      tmp_buf[j2*WIDTH + i] = tmp;
    }

  for (int j2=0; j2<CHUNK_SIZE; j2++)
    for (int i=0; i<WIDTH; i++) {
      float tmp = 0.f;
      for (int jj=0; jj<3; jj++)
        tmp += tmp_buf[(j2+jj)*WIDTH + i] * weights[jj];
      output[(j+j2)*WIDTH + i] = tmp;
    }
}
```

- **红色标注与右侧数据流图**：
  - 中间缓冲区 `tmp_buf` 尺寸设为 $W \times (\text{CHUNK\_SIZE} + 2)$，使其恰好能够**完全装入缓存**，从而完整捕获所有的**生产者—消费者局部性**（producer-consumer locality）；
  - Step 1：生产足够多行的 `tmp_buf`（$\text{CHUNK\_SIZE} + 2$ 行），以支持生成 `CHUNK_SIZE` 行输出；
  - Step 2：生产 `CHUNK_SIZE` 行 `output`。
- **工作量核算**（假设 `CHUNK_SIZE = 16`）：
  - 每个输出分块（chunk）的总工作量：
    - Step 1：$18 \times 3 \times \text{WIDTH}$；
    - Step 2：$16 \times 3 \times \text{WIDTH}$；
  - **每幅图像总工作量**：
    $$\frac{34}{16} \times 3 \times \text{WIDTH} \times \text{HEIGHT} = 6.375 \times \text{WIDTH} \times \text{HEIGHT} \approx 6.4 \times \text{WIDTH} \times \text{HEIGHT}$$
  - **渐近趋势**：随着 `CHUNK_SIZE` 增大，每个分块多算 2 行的额外比例持续降低，总计算量迅速趋近于双遍算法的理论理想值 $6 \times \text{WIDTH} \times \text{HEIGHT}$！

### Slide 21 · 仍未大功告成

![Slide 21：分块融合后仍待完成的多核并行、SIMD 向量化与循环展开等底层优化](/assets/slides/lec13/slide-21.jpg)

即便完成了生产者—消费者分块融合，这份代码距离榨干现代 CPU 性能仍有很长的路要走：
- 我们还没有对循环进行**多核并行化**（multi-core execution）；
- 我们还没有使用 **SIMD 向量指令**来执行循环体；
- 我们还没有实施其他基础底层优化：例如**循环展开**（loop unrolling）等……

### Slide 22 · 手写极致优化的 C++ SSE 代码全解

![Slide 22：手工极致优化的 3x3 图像模糊 C++ SSE 代码四重优化标注解析](/assets/slides/lec13/slide-22.jpg)

回到 Slide 12 的 `fast_blur` 代码（标题同样保留 `🤔😱😩😭`），四条红色标注箭头清晰揭示了其中层层叠叠的手工底层优化：
- **评价重申**：优点是在四核 CPU 上比最初的双遍代码快约 **10 倍**；缺点是强绑定 SSE（不支持 AVX2）、仅限 CPU 运行，且代码可读性与可维护性荡然无存。
- **四重优化逐一对应**：
  1. **多核执行**（Multi-core execution，指向 `#pragma omp parallel for`）：沿垂直方向切分图像，将不同的行条带分配给多个 CPU 核心并行计算；
  2. **修改迭代顺序**（Modified iteration order，指向 `yTile += 32` 与 `xTile += 256` 两层外循环）：采用 $256 \times 32$ 二维分块迭代（tiled iteration）以最大化缓存命中率；
  3. **使用 SIMD 向量内建指令**（use of SIMD vector intrinsics，指向 `_mm_add_epi16` 等 SSE 内建函数）：每条指令同时处理 8 个 16 位像素（并用高位定点乘法 `_mm_mulhi_epi16(sum, 21846)` 替代除以 3，因为 $\lceil 2^{16}/3 \rceil = 21846$）；
  4. **双遍融合为一**（two passes fused into one，指向栈上局部数组 `__m128i tmp[(256/8)*(32+2)]` 以及第二遍读取 `tmpPtr` 的加载语句）：将中间结果 `tmp` 限制在单个 Tile 内并直接从缓存中读取。

---

## 3. Halide 编程模型：算法与调度解耦（Slides 23–37）

### Slide 23 · Halide 语言：简洁的 C++ 嵌入式图像处理 DSL

![Slide 23：Halide 语言完整管线示例及函数与表达式的正式定义](/assets/slides/lec13/slide-23.jpg)

**Halide**（`[Ragan-Kelley / Adams 2012]`）是一种嵌入在 C++ 中的简洁领域专用语言，用于描述一系列图像处理操作。下面这段程序依次完成了“双遍 $3 \times 3$ 盒式模糊 $\to$ 提亮 25% 并截断至 255 $\to$ 查表对比度增强”：

```cpp
Var x, y;
Func blurx, blury, bright, out;
Halide::Buffer<uint8_t> in = load_image("myimage.jpg");
Halide::Buffer<uint8_t> lookup = load_image("s_curve.jpg"); // 255-pixel 1D image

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

- **红色标注说明**：
  - 指向 `Func blurx, blury, bright, out;`：**函数**（Functions）将整数坐标映射到数值（例如对应像素的颜色值）；
  - 指向 `blurx(x,y) = ...`：`blurx` 在坐标 $(x, y)$ 处的值由一个访问 `in` 的三个邻域值的表达式给出。
- **底部灰色概念框**（核心定义）：
  - **Halide 函数**（Halide function）：定义在 $N$ 维域上的无限（但离散）的值集合；
  - **Halide 表达式**（Halide expression）：一个**无副作用**（side-effect free）的表达式，描述如何根据其他函数的值来计算当前函数在其定义域某一点处的值。

### Slide 24 · 将图像处理应用表示为有向无环图（DAG）

![Slide 24：将 Slide 23 的图像处理管线表示为有向无环图 DAG](/assets/slides/lec13/slide-24.jpg)

- **图示解析**：Slide 23 的整条图像处理管线自然构成一张数据依赖**有向无环图**（DAG）：
  - **主数据流路径**：外部输入图像 `myimage.jpg` 载入白色矩形节点 `in` $\to$ 依次流经三个灰色圆角中间函数节点 `blurx` $\to$ `blury` $\to$ `bright` $\to$ 最终汇入白色输出节点 `out`；
  - **查找表支路**：外部一维曲线图像 `s_curve.jpg` 载入白色矩形节点 `lookup` $\to$ 经折线箭头直接接入最终输出节点 `out`。

### Slide 25 · 算法表示的关键特性：声明式与点态视角

![Slide 25：Halide 算法表示的声明式、点态视角与隐式迭代特性](/assets/slides/lec13/slide-25.jpg)

- **符合直觉的表达**（Intuitive expression）：
  - 采用局部的“**点态**”（point-wise）视角来表达算法；
  - **Halide 语言是声明式的**（declarative）——它不定义迭代顺序，也不规定定义域中的哪些数值需要被存储！
  - （红字强调）**它只定义计算这些值需要依赖什么**（It only defines what is needed to compute these values）；
  - （红字强调）**对定义域各点的遍历是隐式的**（没有显式循环，no explicit loops）。
- **双遍 $3 \times 3$ 盒式模糊示例**（右侧同步画出精简后的三级 DAG：`in` $\to$ `blurx` $\to$ `out`）：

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

### Slide 26 · 真实世界的图像处理管线包含极其复杂的函数序列

![Slide 26：真实世界图像处理基准应用所包含的 Halide 函数数量统计表](/assets/slides/lec13/slide-26.jpg)

与两步模糊相比，真实图像处理应用包含的函数级数往往高达数十甚至数千个：

| 基准应用（Benchmark） | Halide 函数数量（Number of Halide functions） |
| :--- | :---: |
| Two-pass blur（双遍模糊） | 2 |
| Unsharp mask（非锐化掩模） | 9 |
| Harris Corner detection（Harris 角点检测） | 13 |
| Camera RAW processing（相机 RAW 管线） | 30 |
| Non-local means denoising（非局部均值去噪） | 13 |
| Max-brightness filter（最大亮度滤波） | 9 |
| Multi-scale interpolation（多尺度插值） | 52 |
| Local-laplacian filter（局部拉普拉斯滤波） | 103 |
| Synthetic depth-of-field（合成景深） | 74 |
| Bilateral filter（双边滤波） | 8 |
| Histogram equalization（直方图均衡） | 7 |
| VGG-16 deep network eval（VGG-16 深度网络推理） | 64 |

- **底部强调**：真实生产级应用可能包含**成百上千个函数**！例如 **Google HDR+ 管线就包含超过 2000 个 Halide 函数**。

### Slide 27 · Halide 的一种默认（串行）实现

![Slide 27：Halide 双遍模糊算法及其一种等价的类 C 串行循环嵌套实现](/assets/slides/lec13/slide-27.jpg)

上面这段声明式 Halide 算法描述（仅声明“做什么”）可以通过最直接的方式翻译为串行“类 C”循环嵌套（右侧对应三级缓冲图：`input (W+2)x(H+2)` $\to$ 黄色高亮 `blurx W x (H+2)` $\to$ `out W x H`）：

```cpp
Func blurx, out;
Var  x, y, xi, yi;
Halide::Buffer<uint8_t> in = load_image("myimage.jpg");

// the "algorithm description" (declaration of what to do)
blurx(x,y) = (in(x-1, y) + in(x,y) + in(x+1,y)) / 3.0f;
out(x,y)   = (blurx(x,y-1) + blurx(x,y) + blurx(x,y+1)) / 3.0f;

// execute pipeline on domain of size 1024x1024
Halide::Buffer<uint8_t> result = out.realize(1024, 1024);
```

向下箭头指向其**等价的“类 C”循环嵌套**（Equivalent "C-style" loop nest）：

```c
allocate in(1024+2, 1024+2);   // (width,height)... initialize from image
allocate blurx(1024,1024+2);   // (width,height)
allocate out(1024,1024);       // (width,height)

for y=0 to 1024:
   for x=0 to 1024+2:
      blurx(x,y) = ... compute from in

for y=0 to 1024:
   for x=0 to 1024:
      out(x,y) = ... compute from blurx
```

*注：原幻灯片（第 27、31 页）伪代码将 `+2` 写在了内层 `x` 循环上界，按上方 `allocate blurx(1024, 1024+2)` 与垂直模糊边界实际应为 `y` 循环多出 2 行。*

### Slide 28 · 系统设计的核心原则：为当前任务选择“正确”的表示

![Slide 28：系统设计的关键——为不同任务选择最恰当的抽象表示](/assets/slides/lec13/slide-28.jpg)

任何系统设计中都存在一个关键环节：**为手头的任务选择“正确”的表示形式**（Choosing the "right" representations for the job）。
- **好的表示用起来极具生产力**：它体现人类思考该问题的自然方式（Embody the natural way of thinking about a problem）。
- **好的表示使系统能够为应用提供有价值的服务**：
  - **验证并提供特定保证**：包括正确性（correctness）、资源边界（resource bounds）、物理量守恒（conservation of quantities，原幻灯片笔误作 *conversation*）、类型检查（type checking）；
  - **性能优化**：并行化（parallelization）、向量化（vectorization）、专用硬件利用（use of specialized hardware）。
- **红字转折**：现在我们的任务不再是“表达一项图像处理计算”，而是“**为一个具体的 Halide 程序生成高效实现**”——因此我们需要引入第二套专门面向“调度”的表示。

### Slide 29 · 第二套表示：调度（Scheduling）原语

![Slide 29：Halide 的第二套表示——通过调度原语将并行执行草图与算法分离](/assets/slides/lec13/slide-29.jpg)

在灰色代码框中，Halide 引入了独立于算法描述的**调度**（Schedule）声明：

```cpp
Func blurx, out;
Var  x, y, xi, yi;
Halide::Buffer<uint8_t> in = load_image("myimage.jpg");

// the "algorithm description" (declaration of what to do)
blurx(x,y) = (in(x-1, y) + in(x,y) + in(x+1,y)) / 3.0f;
out(x,y)   = (blurx(x,y-1) + blurx(x,y) + blurx(x,y+1)) / 3.0f;

// "the schedule" (how to do it)
out.tile(x, y, xi, yi, 256, 32).vectorize(xi,8).parallel(y);
blurx.compute_at(x).vectorize(x, 8);

// execute pipeline on domain of size 1024x1024
Halide::Buffer<uint8_t> result = out.realize(1024, 1024);
```

*注：本页图示简写为 `blurx.compute_at(x)`，后续 Slide 33–34 展示了完整的双参数标准语法 `blurx.compute_at(out, x)`。*

- **红色标注逐项解析**：
  - `.tile(x, y, xi, yi, 256, 32)`：在计算 `out` 时采用二维分块（2D tiling）遍历顺序（循环变量命名为 `x, y, xi, yi`），分块尺寸为 $256 \times 32$；
  - `.vectorize(xi, 8)`：将 `xi` 循环做 8 宽 SIMD 向量化；
  - `.parallel(y)`：使用多线程并行化外层 `y` 循环；
  - `blurx.compute_at(x).vectorize(x, 8)`：针对 `out` 的每一个输出分块按需生产 `blurx` 元素，并将 `blurx` 的最内层 `x` 循环做 8 宽向量化。
- **底部核心总结**：调度原语允许程序员指定高层次的并行调度“草图”（sketch），而将生成底层平台相关代码的繁琐细节留给 Halide 编译器去完成。

### Slide 30 · 遍历 $N$ 维定义域的调度原语图解

![Slide 30：N 维定义域上的五种遍历顺序与并行化原语示意图](/assets/slides/lec13/slide-30.jpg)

- **右上角要点**：原语同时指定**迭代顺序**（order）以及**并行化方式**（多线程 multi-thread、通过 SIMD 指令向量化 vectorize via SIMD instr）。
- **底部图例**：网格中的数字表示**单个线程内部**的顺序处理次序。
- **五种典型网格示意图详解**：
  1. `serial y, serial x`（左上 $6 \times 6$ 网格）：行优先串行扫描，先沿第 0 行处理 $1 \to 2 \to \dots \to 6$，再换行处理 $7 \to \dots \to 12$，直至 $36$；
  2. `serial x, serial y`（中上 $6 \times 6$ 网格）：列优先串行扫描，先沿第 0 列向下处理 $1 \to 2 \to \dots \to 6$，再移至第 1 列 $7 \to \dots \to 12$，直至 $36$；
  3. `serial y, vectorized x`（左下 $6 \times 2$ 向量块网格）：沿 `y` 逐行串行，每行沿 `x` 方向按向量宽度（图中每块宽 3 像素）向量化执行，次序为 $1 \to 2$，换行 $3 \to 4$，直至 $11 \to 12$；
  4. `parallel y, vectorized x`（中下网格）：沿 `y` 维度分配给不同线程并行处理（左侧标示线程 `t0` 负责第 0 行、线程 `t1` 负责第 1 行，依此类推），每个线程内部按 `x` 方向向量化执行 $1 \to 2$；
  5. **二维分块迭代顺序**（2D blocked iteration order，右下 $6 \times 6$ 网格）：通过 `split x into 2x_o+x_i`、`split y into 2y_o+y_i` 并按 `serial y_o, x_o, y_i, x_i` 嵌套，将定义域切分为 $2 \times 2$ 小块——先遍历左上块内像素 $1, 2, 3, 4$，再移至右侧相邻块 $5, 6, 7, 8$ 与 $9, 10, 11, 12$，随后进入下一行分块 $13\text{--}24$ 与 $25\text{--}36$。

### Slide 31 · 排列 Halide 循环嵌套：全局物化 `blurx.compute_root()`

![Slide 31：Halide 循环嵌套结构图与等价 C 代码——blurx.compute_root() 全局物化](/assets/slides/lec13/slide-31.jpg)

*(注：Slides 31–33 沿用自 Stanford CS348K Spring 2025 讲义。)*

- **Halide 算法**：
  ```cpp
  blurx(x,y) = (in(x-1, y) + in(x,y) + in(x+1,y)) / 3.0f;
  out(x,y)   = (blurx(x,y-1) + blurx(x,y) + blurx(x,y+1)) / 3.0f;
  Halide::Buffer<uint8_t> result = out.realize(1024, 1024);
  ```
- **Halide 调度**：`blurx.compute_root();`
- **循环嵌套结构图**（Loop nest diagram of implementation）：在 `<root>` 主轴下依次挂载 `Alloc in`、`Alloc out`（以及全局 `blurx` 分配），随后顺序执行两棵彼此独立的循环子树——先执行 `blurx_y_loop` $\to$ `blurx_x_loop`，再执行 `out_y_loop` $\to$ `out_x_loop`。
- **等价 C 代码**：

```c
allocate in(1024+2, 1024+2);   // (width,height)... initialize from image
allocate blurx(1024,1024+2);   // (width,height)
allocate out(1024,1024);       // (width,height)

// Loops for computing values of blurx（计算 blurx 值的循环）
for y=0 to 1024:
   for x=0 to 1024+2:
      blurx(x,y) = ... compute from in

// Loops for computing values of out（计算 out 值的循环）
for y=0 to 1024:
   for x=0 to 1024:
      out(x,y) = ... compute from blurx
```

### Slide 32 · 排列 Halide 循环嵌套：逐点融合 `blurx.compute_at(out, xi)`

![Slide 32：Halide 循环嵌套结构图与等价 C 代码——blurx.compute_at(out, xi) 按输出像素即时计算](/assets/slides/lec13/slide-32.jpg)

保持 Halide 算法完全不变，仅将调度修改为两行：
```cpp
out.tile(x, y, xi, yi, 256, 32);
blurx.compute_at(out, xi);
```

- **循环嵌套结构图**：`<root>` 下挂载黄色虚线框 `Alloc in`、`Alloc out` 及四层 `out` 循环嵌套 `out_y_loop` $\to$ `out_x_loop` $\to$ `out_yi_loop` $\to$ `out_xi_loop`（深红高亮）；在最内层 `out_xi_loop` 之下挂载 `Alloc blurx` 与 `blurx_y_loop`。
- **另一种可能的实现**（Another possible implementation，等价 C 代码）：

```c
allocate in(1024+2, 1024+2);   // (width,height)... initialize from image
allocate out(1024,1024);       // (width,height)

// Outer loops over tiles of out（遍历 out 分块的外层循环）
for y=0 to num_tiles_y:
   for x=0 to num_tiles_x:

      // Inner loops for computing values of out（计算 out 值的内层循环）
      for yi=0 to 32:
         for xi=0 to 256:
            idx_x = x*256+xi;
            idx_y = y*32+yi;

            allocate blurx(1,3)   // Only allocate 3 elements of blurx（仅分配 3 个元素）

            // compute 3 elements of blurx needed for out(idx_x, idx_y) here
            for blurx_y=0 to 3:
               blurx(0, blurx_y) = ... // compute blurx from in

            out(idx_x, idx_y) = ...    // compute out from blurx
```

- **权衡特点**：每次只需分配 3 个元素大小的 `blurx(1, 3)`，彻底消除了中间缓冲区的主存流量；但相邻输出像素之间无法复用 `blurx`，导致每个 `blurx` 元素被重复计算 3 次。

### Slide 33 · 排列 Halide 循环嵌套：分块融合 `blurx.compute_at(out, x)`

![Slide 33：Halide 循环嵌套结构图与等价 C 代码——blurx.compute_at(out, x) 按 Tile 分块生产与消费](/assets/slides/lec13/slide-33.jpg)

同样保持 Halide 算法不动，仅将 `blurx` 的计算层级上移至 `out` 的分块循环 `x`：
```cpp
out.tile(x, y, xi, yi, 256, 32);
blurx.compute_at(out, x);
```

- **循环嵌套结构图**：`<root>` 下挂载 `Alloc in`、`Alloc out` 与外层分块循环 `out_y_loop` $\to$ `out_x_loop`（深红高亮）；在 `out_x_loop` 内部顺序挂载黄色高亮的 `Alloc blurx`、计算 `blurx` 分块的双层循环（`blurx_yi_loop` $\to$ `blurx_xi_loop`）以及计算 `out` 块内元素的双层循环（`out_yi_loop` $\to$ `out_xi_loop`）。
- **等价 C 代码**：

```c
allocate in(1024+2, 1024+2);   // (width,height)... initialize from image
allocate out(1024,1024);       // (width,height)

// Outer loops over tiles of out（遍历 out 分块的外层循环）
for y=0 to num_tiles_y:
   for x=0 to num_tiles_x:
      allocate blurx(256, 34)  // Only allocate a tile of blurx（仅分配一个分块的 blurx）
      // Loops for computing values of blurx（计算 blurx 值的循环）
      for yi=0 to 32+2:
         for xi=0 to 256:
            blurx(xi,yi) = // compute blurx from in

      // Inner loops for computing values of out (loops over elements)
      for yi=0 to 32:
         for xi=0 to 256:
            idx_x = x*256+xi;
            idx_y = y*32+yi;
            out(idx_x, idx_y) = // compute out from blurx
```

- **权衡特点**：每次仅为当前 Tile 分配 `blurx(256, 34)`，既能常驻片上缓存以捕获生产者—消费者局部性，又将冗余重算压缩到仅占 Tile 上下边界 2 行的极小开销。

### Slide 34 · $3 \times 3$ 盒式模糊调度的完整并行总结

![Slide 34：3x3 盒式模糊完整调度与等价多线程和 8 宽 SIMD 并行循环嵌套](/assets/slides/lec13/slide-34.jpg)

将算法声明与完整的分块 + 向量化 + 多线程调度合在一起：

```cpp
// the "algorithm description" (declaration of what to do)
blurx(x,y) = (in(x-1, y) + in(x,y) + in(x+1,y)) / 3.0f;
out(x,y)   = (blurx(x,y-1) + blurx(x,y) + blurx(x,y+1)) / 3.0f;
Halide::Buffer<uint8_t> result = out.realize(1024, 1024);

// "the schedule" (how to do it)
out.tile(x, y, xi, yi, 256, 32).vectorize(xi,8).parallel(y);
blurx.compute_at(out, x).vectorize(x, 8);
```

**等价并行循环嵌套**（Equivalent parallel loop nest）：

```c
allocate in(1024+2, 1024+2)
allocate out(1024, 1024)

for y=0 to num_tiles_y:   // iters of this loop are parallelized using threads
   for x=0 to num_tiles_x:
      allocate blur_x(258,34)  // buffer for tile blurx
      for yi=0 to 32+2:
         for xi=0 to 256+2 BY 8:
            blurx(xi,yi) = ... // compute blurx from in using 8-wide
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

- **图中色块对应关系与编译器服务**：
  - 绿色高亮的 `.parallel(y)` 直接映射为外层 `for y=0 to num_tiles_y` 的多线程并行执行；
  - 两处 `.vectorize(..., 8)` 分别将 `blurx` 与 `out` 的最内层 `xi` 循环转换为步长为 8 的 8 宽 SIMD 向量指令执行（原片色块在蓝/紫两色标注上略有对调，语义上各对应各自最内层向量化循环）；
  - 当横向循环长度 `256+2` 不能被 8 整除时，编译器会自动生成安全正确的尾部边界条件（boundary conditions），免去程序员手工编写繁琐掩码代码的负担。

### Slide 35 · Halide 的设计哲学

![Slide 35：Halide 的核心设计哲学——算法、第二调度语言与机械化编译器](/assets/slides/lec13/slide-35.jpg)

- **程序员**（Programmer）负责描述图像处理算法（声明做什么）；
- **程序员**（Programmer）具备如何在目标机器上高效调度应用的领域知识，但手写底层实现既慢又枯燥，因此 Halide 为程序员提供了**第二套语言**（second language）来表达高层次的调度决策：
  - 代码的循环结构（Loop structure of code）；
  - 循环展开 / 向量化 / 多核并行化（Unrolling / vectorization / multi-core parallelization）。
- **系统**（The system，即 Halide 编译器）并不“聪明”（is not smart），它提供的核心服务是**机械地**（mechanically）将这些调度细节落脚到目标机器可用的底层机制上（例如 `pthreads` [原片笔误作 `phthreads`]、AVX intrinsics 等）。

### Slide 36 · 为赋能编译器而施加的语言约束

![Slide 36：Halide 语言为支持编译器推理与自动代码生成所施加的三项核心约束](/assets/slides/lec13/slide-36.jpg)

为了使编译器能够可靠地提供上述调度变换与代码生成服务，Halide 对语言做出了三项约束：
- **应用领域范围**：仅针对规则 $N$ 维域（regular N-D domains）上的计算；
- **管线拓扑结构**：仅支持前馈管线（feed-forward pipelines），外加对归约（reductions）与固定深度递归（fixed depth recursion）的专门支持；
- **依赖可推断性**：所有数据依赖关系必须能由编译器在静态分析阶段推导出来（All dependencies inferable by compiler）。

### Slide 37 · 早期学术界 Halide 评估成果

![Slide 37：Halide 早期学术论文（Ragan-Kelley 2012）在相机 RAW 管线与双边滤波上的评估结果](/assets/slides/lec13/slide-37.jpg)

来自 `[Ragan-Kelley 2012]` 的两组里程碑式实测对比：

1. **应用 1：相机 RAW 处理管线**（将传感器 RAW 原始数据转换为 RGB 图像）
   - 原始基线：463 行手工精细调优的 ARM NEON 汇编代码；
   - Halide 实现：**代码量减少 2.75 倍，运行速度还快 5%**；
   - *右上流程图*：带噪点的马赛克 RAW 狗照片 $\to$ `Denoise`（去噪）$\to$ `Demosaic`（去马赛克）$\to$ `Color correct`（色彩校正）$\to$ `Tone curve`（色调曲线）$\to$ 清晰鲜艳的 RGB 成品照片。
2. **应用 2：双边滤波**（Bilateral filter，广泛应用于各类图像处理场景的保边滤波操作）
   - 原始基线：122 行 C++ 代码；
   - Halide 实现：**34 行算法 + 6 行调度**；
   - **CPU 实现**：提速 **5.9 倍**；
   - **GPU 实现**：比手写 CUDA 还快 **2 倍**；
   - *右下流程图*：输入山湖风景图 $\to$ `Grid construction (reduction)`（三维网格构建/归约）$\to$ `Blurring`（网格模糊）$\to$ `Slicing`（切片插值，同时结合原图引导）$\to$ 保边平滑输出图。

---

## 4. 自动生成 Halide 调度：树搜索与学习代价模型（Slides 38–44）

### Slide 38 · 自动生成 Halide 调度的现实动机

![Slide 38：人工编写优质 Halide 调度的稀缺性与自动调度器方案](/assets/slides/lec13/slide-38.jpg)

- **现实问题**：实践证明，**极少数程序员具备编写优秀 Halide 调度的能力**。
  - 在 Google 有 **80 多名程序员**在编写 Halide 算法；
  - 但其中只有**极少数人**被信任去编写调度代码。
- **解决方案**：扩展编译器以分析 Halide 程序，从而**自动为程序员生成高效调度**（`[Adams 2019]`）。
- **底部参考文献**：*See "Learning to Optimize Halide with Tree Search and Random Programs", Adams et al. SIGGRAPH 2019*。

### Slide 39 · 将调度建模为顺序决策过程

![Slide 39：将 Halide DAG 调度建模为反向顺序决策过程及六种候选后继状态](/assets/slides/lec13/slide-39.jpg)

- **顺序决策流程**：从程序 DAG 的**末端**（输出节点）开始反向遍历每一个节点 $N$：
  - 选择当前节点 $N$ 在现有循环嵌套中的放置位置（即确定 `N.compute_at()`）；
  - 为节点 $N$ 选择分块尺寸（默认假设外层维度通过多线程并行，内层维度通过 SIMD 向量化）；
  - 重复该过程，直至整个 DAG 全部完成调度。
- **图示解析**（左侧示例 DAG 为红 `h` $\to$ 绿 `g` $\to$ 蓝 `f`，中间展示已调度节点 `f` 和 `g` 后的当前循环嵌套状态：`for f.y1 f.x1 { allocate g; for g.y1 g.x1; for f.y2 f.x2 }`，右侧展示调度节点 `h` 时的 **6 种候选后继状态** `CANDIDATE SUCCESSOR STATES`）：
  - `(a)` 在根部计算（`compute at root`）：在 `f` 外层循环之前先完整分配并计算 `h`；
  - `(b)` 在已有分块处计算 `h`（`compute h at an existing tiling`）：将 `allocate h` 与 `for h.y1 h.x1` 置于 `for f.y1 f.x1` 内部；
  - `(c)` 在 `f` 的新外层分块处计算 `h`（`compute h at a new outer tiling of f`）：为 `f` 拆分出新的外层分块，并在该层计算 `h`；
  - `(d)` 在 `g` 的新子分块处计算 `h`（`compute h at a new sub-tiling of g`）：将 `g` 进一步拆分，在子分块内分配并计算 `h`；
  - `(e)` 将 `h` 存储在 `f` 的分块处，但在 `g` 的新子分块处计算 `h`（`store h at tiles of f, compute h at a new sub-tiling of g`）：利用滑动窗口解耦存储层级与计算层级；
  - `(f)` 将 `h` 存储在 `f` 的新外层分块处，并在 `f` 的子分块处计算 `h`（`store h at a new outer tiling of f, compute h at sub-tiles of f`）。

### Slide 40 · 使用树搜索在海量空间中寻找最佳调度

![Slide 40：利用贪心搜索与束搜索探索部分已调度 DAG 空间](/assets/slides/lec13/slide-40.jpg)

- **搜索策略**：在庞大的调度空间中执行启发式树搜索，例如**贪心搜索**（greedy search）或**束搜索**（beam search）。
- **图示解析**：
  - 黑色圆点 `●` 表示一个**部分已调度的 DAG**（a partially scheduled DAG）；
  - 节点旁的红色数字表示**截至当前所给出调度的估计代价**（estimated cost of schedule as given so far）。
  - 粉色高亮区域清晰展示了束宽（Beam Width）为 2 的搜索过程：
    - 第 1 层候选代价为 `19, 16, 25`，保留最优的 `19` 和 `16`；
    - 第 2 层展开 `19` 得到 `28, 10, 32`，展开 `16` 得到 `11, 42, 82`，从全部 6 个子节点中保留代价最低的 `10` 和 `11`；
    - 第 3 层展开 `10` 得到 `41, 23, 26`，展开 `11` 得到 `29, 36, 41`，保留最优的 `23` 和 `26`。
- **核心挑战**：搜索过程可能需要考察**数十万个**候选调度……我们究竟该如何快速获取一个调度的代价呢？

### Slide 41 · 使用 AI 进行高速代价估计

![Slide 41：基于轻量级 MLP 网络的 Halide 调度代价预测模型架构与精度散点图](/assets/slides/lec13/slide-41.jpg)

- **核心任务**：给定“程序 + 调度”，快速估计其运行代价（`*` 见底部脚注）。
- **轻量级推理速度**：采用一个**简单的多层感知机**（Simple MLP），每个调度仅需**几十微秒**即可完成推理（例如在 **166 秒内测试了 140 万个调度方案**）。
  - 在一个由**大量随机生成的 Halide 程序**构成的数据库上进行训练；
  - 将这些训练程序真正编译并在目标机器上执行，以收集真实的运行代价（actual cost）。
- **底部脚注**（`*`）：实际工程中，该网络并不直接端到端输出标量代价，而是**输出 27 个系数，并将它们代入一个手工设计的代价模型中**（*in practice, doesn't directly compute cost… it outputs 27 coefficients that are plugged into a hand-crafted cost model*）。
- **右侧 MLP 架构图**：
  - **调度分支**：`schedule features (size = 39)` $\to$ `log` $\to$ `FC layer (in = 39, out = 24)` $\to$ `ReLU` $\to$ `schedule embedding (size = 24)`；
  - **算法分支**：`algorithm features (size = 40x7)` $\to$ `FC layer (in = 40x7, out = 8)` $\to$ `algorithm embedding (size = 8)`；
  - **融合输出**：两路嵌入通过 `stack` 拼接为 `stacked embedding (size = 32)` $\to$ `FC layer (in = 32, out = 27)` $\to$ `ReLU` $\to$ 输出 `coefficients (size = 27)`。
- **左下角精度散点图**：横轴为模型预测耗时 `predicted runtime (ms)`，纵轴为实测耗时 `measured runtime (ms)`，在 $1\text{ ms}$ 至 $10^4\text{ ms}$ 的对数坐标跨度上，样本点紧密分布在黄色对角基准线附近。

### Slide 42 · 自动调度器性能已匹敌甚至超越顶尖人类调度

![Slide 42：Adams 2019 自动调度器与人类专家在 16 个 CPU 图像处理基准上的相对吞吐量对比](/assets/slides/lec13/slide-42.jpg)

- **图表说明**：柱状图绘制了 16 个 CPU 基准应用上的**相对吞吐量**（relative throughput，单位为 output pixels/second，以每项基准的最快方案归一化为 $1.0$）：
  - **上排 8 个基准**：`stencil chain`、`interpolate`、`max filter`、`resnet 50`、`camera pipe`、`histogram equalize`、`non-local means`、`lens blur`；
  - **下排 8 个基准**：`bilateral grid`、`matrix multiply`、`harris`、`local laplacian`、`conv + relu`、`IIR blur`、`BGU`、`unsharp mask`。
- **六种方法图例与相对 `Halide master` 的平均加速比**：
  - 蓝色：`Halide master`（旧版基线）；
  - 浅绿：`Ours, greedy (50% faster)`（贪心搜索）；
  - 深绿：`Ours, beam search (75% faster)`（束搜索）；
  - 粉红：`Ours, autotuned (95% faster)`（结合自动调参）；
  - 深红：`Ours, autotuned and retrained (135% faster)`（自动调参并重训练代价模型）；
  - 青色：`Human (70% faster)`（已知最佳人类专家手写调度；其中 `resnet 50` 缺乏人类手写基线，而 `BGU` 等复杂管线上自动调度器大幅领先人类专家）。
- **核心结论**（TL;DR）：在 `[Adams 2019]` 的评估中，对于 CPU 上的图像处理应用，**你必须付出极大的努力，才能手工写出一个比 Halide 自动调度器更快的调度方案**。

### Slide 43 · 自动调度器为人类专家节省大量调优时间

![Slide 43：Mullapudi 2016 自动调度器与两位专家（Dillon 与 Andrew）随调优耗时变化的吞吐量对比](/assets/slides/lec13/slide-43.jpg)

- **来源说明**：本页展示的是早期 `[Mullapudi 2016]` 的实验结果，而非 `[Adams 2019]`。
- **三幅折线图详解**（横轴为手工调优耗时 `Time (min)`，纵轴为吞吐量 `Throughput`；对比 **Auto scheduler** 绿色水平基线与两位 Halide 专家 **Dillon** 灰线、**Andrew** 红线）：
  1. **非局部均值去噪**（Non-local means denoising，0–120 分钟）：自动调度器瞬间给出的基线吞吐量，两位专家花费了近 110 分钟反复调优仍仅勉强逼近而未能超越；
  2. **镜头模糊**（Lens blur，0–50 分钟）：在整个 50 分钟的调优过程中，自动调度器始终以明显优势领先两位人类专家；
  3. **最大滤波器**（Max filter，0–50 分钟）：Dillon 在约 35 分钟时追平自动调度器，Andrew 在约 25 分钟时实现反超并在 40 余分钟达到近 2 倍吞吐量——表明即便在专家最终能胜出的场景下，自动调度器也能立刻提供极高起点并大幅节省调优时间。

### Slide 44 · Halide 篇章核心启示（Takeaways）

![Slide 44：Halide 调度原语的核心启示——同时赋能人类专家与自动化搜索](/assets/slides/lec13/slide-44.jpg)

- Halide 调度原语最初是为了**提升尝试调度图像处理代码的人类专家程序员的生产力**而设计的；
- 但这项面向调度的高抽象层级表示，同时也提供了一种清晰的方式来**枚举所有可能调度的空间**，从而使**自动化搜索**成为可能；
- 试想一下，如果试图在一个普通 C++ 程序的所有可能等价排列变换空间中直接执行搜索，那将会是一场怎样的噩梦（`😱`）！

---

## 5. LLM 代码生成与自主性能优化 Agent（Slides 45–55）

### Slide 45 · 过渡页：大语言模型（LLM）代码生成

![Slide 45：第三大前沿思路过渡页——LLM 代码生成](/assets/slides/lec13/slide-45.jpg)

- **过渡主题**：*LLM code generation*（大语言模型代码生成）——探讨本讲的第三大前沿思路：如何借助现代 LLM 的推理与代码生成能力来自动优化底层并行程序。

### Slide 46 · 基于反思的试错优化闭环（Trial and Error via Reflection）

![Slide 46：基于编译器执行与 H100 GPU 性能剖析反馈的 LLM 反思优化闭环](/assets/slides/lec13/slide-46.jpg)

幻灯片展示了一个“初始生成 $\to$ 执行与性能剖析 $\to$ 反思瓶颈 $\to$ 修改代码”的迭代闭环架构：

1. **起始代码（例如 PyTorch）+ 初始 LLM 提示词**（左侧粉色框）：
   ```python
   class Model(nn.Module):
       """
       Simple model that performs a matrix multiplication, scales the result, and applies batch normalization.
       """
       def __init__(self, in_features, out_features, scale_shape, eps=1e-5, momentum=0.1):
           super(Model, self).__init__()
           self.gemm = nn.Linear(in_features, out_features)
           self.scale = nn.Parameter(torch.randn(scale_shape))
           self.bn = nn.BatchNorm1d(out_features, eps=eps, momentum=momentum)

       def forward(self, x):
           x = self.gemm(x)
           x = x * self.scale
           x = self.bn(x)
           return x

   batch_size = 16384
   in_features = 4096
   out_features = 4096
   scale_shape = (out_features,)
   ```
   > **初始提示词**：“你是 CS149 的一名性能优化工程师。请将以上 PyTorch 代码改写为高性能 CUDA 代码。请牢记我们在课上讨论过的代码优化原则……”
2. **生成、执行与硬件性能剖析**（右侧主链路：`LLM` $\to$ `CUDA Code` $\to$ `Execute/Profile`）：
   在目标 H100 GPU 上运行生成的 CUDA 代码并收集反馈指标（右下角方框）：
   - `Correct: Y/N`（功能正确性检查）；
   - `Timing: 32 ms`（实测运行时间）；
   - `Stats:` 硬件剖析统计指标——`SM util 42%`（原片拼作 `SM ulit`，流式多处理器利用率）、`DRAM util: 89%`（显存带宽利用率）、`L2 cache hit rate: 68%`（L2 缓存命中率）。
3. **基于性能剖析反馈的反思与代码修改**（下方粉色框，将当前 `CUDA Code` 与剖析结果共同喂回 `LLM`）：
   > **反思提示词**：“你是 CS149 的一名优化工程师。给定输入代码以及该代码在 H100 GPU 上运行产生的性能剖析统计数据，请反思是什么因素可能拖慢了程序。随后，结合代码与你的反思结论，对代码进行修改，以解决你所识别的性能瓶颈。”

### Slide 47 · KernelBench：面向 LLM Agent 的 GPU Kernel 基准测试

![Slide 47：KernelBench 基准构成及主流大模型在全部 250 题上的错误分布与通过率](/assets/slides/lec13/slide-47.jpg)

- **基准简介**：
  - **KernelBench** 是一个包含**数百个 PyTorch Kernel** 的评测基准；
  - **LLM Agent** 的目标是自动生成**既快速又正确**的 CUDA Kernel（注：原片中 `LMM` 为 `LLM` 之笔误）。
- **四个难度层级构成**（We construct KernelBench to have 4 Levels of categories）：
  - **Level 1**：单 Kernel 算子（100 题）——神经网络的基础构建块（如卷积 Convolutions、矩阵乘法 Matrix multiplies、层归一化 Layer normalization）；
  - **Level 2**：简单融合模式（100 题）——融合后的 Kernel 比分离执行更快（如 `Conv + Bias + ReLU`、`Matmul + Scale + Sigmoid`）；
  - **Level 3**：完整模型架构（50 题）——端到端优化整套模型架构（如 MobileNet、VGG、MiniGPT、Mamba）；
  - **Level 4**：Hugging Face 级别——优化来自 HuggingFace 的完整模型架构。
- **右下角结果柱状图详解**（横轴：`Percentage of Errors in All 250 KernelBench Problems`，0%–100%）：
  - 错误类型分为两大类：**执行失败**（Execution Failure：包括 `NVCC Error`、`Python Error`、`CUDA Memory`、`Runtime Error`）与**功能正确性错误**（Functional Correctness：包括 `Output Shape Mismatch`、`Output Value Mismatch`），最右侧绿色对勾 `✓` 代表正确通过的比例。
  - 在 7 款评测模型中，推理模型 `openai-o1`（通过率约 60%）与 `deepseek-r1`（通过率约 55%）显著优于通用模型 `claude-3.5-sonnet`、`deepseek-V3`、`gpt-4o`（通过率约 22%–29%）以及开源基座 `llama-3.1-405b`、`llama-3.1-70b`（通过率不足 20%，且伴随大量 NVCC 编译与 CUDA 内存/运行时错误）。即便最强模型仍有大量编译或数值不匹配失败，表明直接生成高性能底层 CUDA 依然极富挑战。

### Slide 48 · 面向 DNN 的领域专用语言同样助力 LLM 自动化

![Slide 48：ThunderKittens、Triton、CUTLASS/CuTe、TileLang 等 DNN 专用 DSL 助力 LLM 自动化优化](/assets/slides/lec13/slide-48.jpg)

- **优势**（Good）：
  - 借助面向深度神经网络（DNN）的领域专用语言，LLM 不再需要手写繁琐易错的底层线程级 CUDA，而是转变为**组装高性能原语**（assembling high-performance primitives）；
  - 显著降低了发生**正确性错误或模型幻觉**（correctness mistakes/hallucinations）的概率。
- **挑战**（Challenge）：
  - 神经网络模型在编写**使用频率较低的新兴语言**时容易遇到困难，因为可用于训练的代码语料较少（不过这一问题会随着时间推移与生态积累而逐步缓解）。
- **底部展示的四大代表性 DNN Kernel DSL / 抽象库**：
  1. **ThunderKittens**：*A Simple Embedded DSL for AI kernels*（Stanford Hazy Research：Benjamin Spector、Aaryan Singhal、Simran Arora、Chris Ré）；
  2. **Triton**：面向块级（tile-level）GPU 编程的 Python 嵌入式 DSL；
  3. **CUTLASS/CuTe**：NVIDIA 面向张量布局（Layout）与分层分块矩阵乘的高性能 C++ 模板抽象库；
  4. **TileLang**：面向张量核与分块数据流的现代 Tile 级编程语言。

### Slide 49 · 核心开放问题

![Slide 49：核心开放问题——LLM Agent 能否成为优秀的 CS149 学生及 Token 成本考量](/assets/slides/lec13/slide-49.jpg)

- **开放问题**（Open question）：
  > **一个 LLM Agent 能否胜任一名优秀的 CS149 学生？如果可以，需要付出多大的 Token 成本**？
  > （*Can an LLM agent serve as a great CS149 student? At what token cost?*）

### Slide 50 · 思路 1：基于经验对 LLM 进行微调

![Slide 50：进阶思路 1——基于历史优化经验微调定制化 LLM](/assets/slides/lec13/slide-50.jpg)

- **核心做法**：利用积累的编程优化经验，针对某一特定类型的编程任务微调一个定制化的 LLM（注：原片 `partial type` 语义为 `particular type`，即特定类型任务）。
- **现实门槛**：需要**极其庞大的任务数量**作为训练数据，并且需要具备**对更大规模 LLM 进行微调**的算力与工程能力。

### Slide 51 · 思路 2：通过构建“范例解数据库”实现 LLM Agent 自进化

![Slide 51：进阶思路 2——构建范例解与优化决策序列数据库驱动 LLM Agent 自进化](/assets/slides/lec13/slide-51.jpg)

- **核心机制**：
  - Agent 在持续求解任务的过程中，逐步积累并构建一个**范例解数据库**（database of example solutions，类似于沉淀高质量的“练习题库”）；
  - 当面临一个新问题时，Agent 从数据库中检索最相关练习题的解决方案来辅助当前求解。
- **系统架构图解**：
  - **左侧数据库框**：存放针对 Kernel 编程难题的真正优质解（例如用 **ThunderKittens** 或 **CuTe** 编写的实现）；而且**不仅存储最终代码解，更存储完整的优化决策序列**（Not just a solution, but store sequence of optimization decisions）！
  - **右侧主闭环**：`Starter code/problem description`（初始代码/问题描述）与历史结果汇合后，一方面触发 `Retrieve relevant examples`（从数据库检索相关范例）送入 `LLM`，另一方面驱动 `LLM` $\to$ `Output Code` $\to$ `Execute/Profile` $\to$ `Results`，并将结果反馈回循环入口持续迭代。

### Slide 52 · 数据库驱动的自进化 Agent 实测收益

![Slide 52：基于范例数据库的自进化 Agent 在 DSA 算子库编写与数据库编程任务上的成效](/assets/slides/lec13/slide-52.jpg)

两幅实验图表量化展示了范例数据库带来的显著增益（**注**：图中衡量的是**成功正确解答的问题数量/通过率**，而非程序运行性能）：

- **左图：为领域专用加速器（DSA）编写机器学习库函数**（*Writing ML Library Functions for a Domain Specific Accelerator*）
  - 纵轴为 `Pass@n`（0.0–1.0），横轴对比 4 款模型（`Claude 3.5 Sonnet`、`GPT-4o`、`Llama 3.1-405B`、`DeepSeek-V3`），每款模型并列展示单次生成 `Single`（橙色）、普通 `Agent`（绿色）与数据库驱动自进化 `Self-improved`（蓝灰色）。
  - 相比 `Single` 基线，`Self-improved` 在四款模型上分别取得 **1.3 倍**（$\sim 0.73 \to 0.96$）、**3.5 倍**（$\sim 0.23 \to 0.81$）、**3.6 倍**（$\sim 0.19 \to 0.69$）和 **3.9 倍**（$\sim 0.15 \to 0.58$）的通过率提升。
- **右图：数据库编程任务**（*Database Programming Tasks*）
  - 横轴为数据库积累的训练任务数量 `Num. Training Tasks`（0 至 800），纵轴为问题求解成功率 `Success Rate`（0.74 至 0.82）。
  - 黑色箭头标出零数据库时的起点 `LLM starting point (no database)`（成功率约 $0.746$）；随着数据库不断充实至 800 个任务，四条不同策略曲线的成功率稳步攀升，最优曲线突破 $0.82$。

### Slide 53 · 思路 3：基于经验自动优化 Prompt 实现自进化

![Slide 53：进阶思路 3——利用 Prompt 优化器从历史轨迹提炼规则与代码模板更新提示词](/assets/slides/lec13/slide-53.jpg)

- **核心思路**：与思路 2 遵循相同的自进化理念，但不再仅仅检索历史范例，而是根据过往经验**直接更新提供给 LLM 的系统提示词**（Prompt）。
- **架构与工作流图解**：
  - 左侧保留 `Starter code/problem description` $\to$ `LLM` $\to$ `Output Code` $\to$ `Execute/Profile` $\to$ `Results` 的执行剖析闭环；
  - 中间引入 **Prompt 优化器**（Prompt optimizer）：审视多轮优化循环的完整轨迹（trajectories of optimization loops），尝试将其中的成败经验提炼总结为重要的事实与通用原则；
  - 右侧展示了自动生成的 **ACE 经验手册**（*The Generated ACE Playbook on AppWorld*），包含三大结构化模块：
    1. **策略与硬性规则**（`STRATEGIES AND HARD RULES`，如 `[shr-00009]` 强调从正确来源解析实体身份与采用规范时间区间比较）；
    2. **实用代码片段与模板**（`USEFUL CODE SNIPPETS AND TEMPLATES`，如 `[code-00013]` 沉淀的 `defaultdict(list)` 聚合模板）；
    3. **故障排查与常见陷阱**（`TROUBLESHOOTING AND PITFALLS`，如 `[ts-00003]` 总结的系统性鉴权排错步骤）。
  - 顶部红色虚线箭头将这份持续演进的经验手册回注到初始提示词中，持续提升后续任务的生成质量。

### Slide 54 · 思路 4：穷举搜索与 LLM Agent 的混合范式

![Slide 54：进阶思路 4——将穷举树搜索与 LLM Agentic 反思优化结合的分支探索树](/assets/slides/lec13/slide-54.jpg)

- **核心做法**：将**基于穷举/系统化搜索的技术**（例如前面介绍的 Halide 自动调优 autotune）与**上述 LLM Agentic 思路**结合起来；
- **代价与收益权衡**：优化阶段的计算与 Token 成本**极高**，但能够产出目前**最顶尖的性能结果**。
- **树状探索图解**：
  - 从参考实现 `<> ref` 生成初始 `<> code` 出发，在每一层搜索深度通过花括号展开多个并行的优化假设（`💡 idea -> <> code`），再对表现优异的分支继续展开下一轮树状衍生；
  - 图中两个蓝色气泡展示了具体的 GPU 底层优化假设示例：
    - *“双缓冲：将全局内存加载与 Tensor Core 计算重叠”*（`Double-buffer: overlap global-memory loads with Tensor-Core compute`）；
    - *“使用 `half2` 等更宽的数据类型实现向量化共享内存写入”*（`Implement vectorized shared memory writes by using wider data types like 'half2'`）。

### Slide 55 · 全讲总结（Summary）

![Slide 55：Lecture 13 全讲总结及关于 DSL 设计与 LLM Agent 价值的行业争论](/assets/slides/lec13/slide-55.jpg)

- 性能优化需要极高水平的专业知识与系统功底；
- 即便对于人类专家而言，手工性能优化依然繁琐且艰难；
- 而且每当遇到新机器架构或问题略有变化时，整个优化过程都必须重头再来；
- 与此同时，各大公司每年在 AI 计算成本上的支出高达**数千万至数亿美元甚至更多**（10's to 100's of millions of dollars a year or more）；
- 因此，这一领域堪称**自动化大展身手的绝佳场景**（Seems like a great case for automation）；
- 未来的顶尖 CS149 学生很可能会与自动化 Agent 协同工作（work in tandem，原片拼作 *in tangent*），以此加速自身的系统思考与工程实践；
- **值得深思的业界争论**（原片红字高亮）：在自动化性能优化迈向成功的道路上，**真正起决定性作用的价值究竟在于精妙的 DSL 设计，还是在于 LLM Agent 本身**？
