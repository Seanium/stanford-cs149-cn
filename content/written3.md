本页完整收录并逐页忠实翻译 **Stanford CS149（Parallel Computing）书面作业 3（Written Assignment 3）** 的全部 **31 页**原版内容，涵盖全部 5 道正式计分题（Graded Problems，包括计正确性题与计完成度题）及全部 5 道课后练习题（Practice Problems）。文档严格遵循原版 `written_asst3.pdf` 的 **Slide 01 至 Slide 31** 顺序编排：每一页均先嵌入原版页面图像，紧随其后给出该页所有正文、代码片段、API 规范、公式、数据表、答题栏与视觉流程图的完整中文翻译，便于逐页推演与自测；如需查看全套推导解答、分步计算与考场陷阱剖析，可随时切换至右上角 **[交互精学版 →](../guide/written3/)**。

---

## Problem 1：在专用硬件上优化局部性（计正确性，30 分）

### Slide 01 · Problem 1 题目背景：两趟图像模糊代码与数据流图

![Slide 01：Problem 1 题目背景与两趟图像模糊代码](/assets/slides/written3/slide-01.jpg)

**Stanford CS149: Parallel Computing — Written Assignment 3**

**主题：** 在专用硬件上优化局部性（Improving locality on Specialized Hardware）

**Problem 1（按正确性计分，30 分）**

CS149 的同学们总是热衷于寻找优化并行程序局部性的新方法；因此，在本季度这最后一道正式作业题中，让我们在设计**专用硬件**（Specialized Hardware）的语境下探索局部性优化。

考虑下面这段分两趟（two passes）计算图像模糊的 C 代码。代码首先对输入图像的每一行执行一维水平模糊（1D horizontal blur），然后将中间结果存入 `tmp_buf`，接着再对保存在 `tmp_buf` 中的中间结果按列执行一维垂直模糊（1D vertical blur）。

```cpp
int WIDTH = 1024;
int HEIGHT = 1024;
float input[(WIDTH+2) * (HEIGHT+2)];
float tmp_buf[WIDTH * (HEIGHT+2)];
float output[WIDTH * HEIGHT];

float weights[] = {1.0/3, 1.0/3, 1.0/3};

// blur image horizontally
for (int j=0; j<(HEIGHT+2); j++)
  for (int i=0; i<WIDTH; i++) {
    float tmp = 0.f;
    for (int ii=0; ii<3; ii++)
      tmp += input[j*(WIDTH+2) + i+ii] * weights[ii];
    tmp_buf[j*WIDTH + i] = tmp;
  }

// blur tmp_buf vertically
for (int j=0; j<HEIGHT; j++)
  for (int i=0; i<WIDTH; i++) {
    float tmp = 0.f;
    for (int jj=0; jj<3; jj++)
      tmp += tmp_buf[(j+jj)*WIDTH + i] * weights[jj];
    output[j*WIDTH + i] = tmp;
  }
```

**右侧数据流图说明：** 页面右侧以自上而下的三段方框流程图展示三块缓冲区及其二维尺寸：

1. 顶部浅灰色方框 `input`，尺寸为 $(W+2) \times (H+2)$，经向下箭头流入中间缓冲区；
2. 中部琥珀黄色高亮方框 `tmp_buf`，尺寸为 $W \times (H+2)$（高亮提示该中间缓冲区的片外读写是带宽瓶颈所在），经向下箭头流入输出缓冲区；
3. 底部浅灰色方框 `output`，尺寸为 $W \times H$。

**问题见下一页……**（第 1 页）

---

### Slide 02 · Problem 1 A：两趟图像模糊的算术强度

![Slide 02：Problem 1 A 两趟图像模糊的算术强度](/assets/slides/written3/slide-02.jpg)

**A.** 这段图像模糊代码的**算术强度**（arithmetic intensity）是多少？请以“从片外内存每传输 1 字节所对应的浮点算术运算次数”（floating point math ops per byte transferred from off-chip memory）作答（其中“传输”需同时计入**读与写**；假设写一个 `float` 产生 4 字节的内存流量）。可以假设系统配有一个能够保留输入图像**若干行**（但不足以容纳整幅输入图像）的缓存，且**在你的算术强度计算中，缓存命中（cache hits）不应计入内存流量**。假设变量 `weights` 与 `tmp` 保存在寄存器中，不产生任何内存流量。

- 答题框：`[          ]` ops per byte（每字节运算次数）

（第 2 页）

---

### Slide 03 · Problem 1 B 峰值性能与 LINEBUFF 行缓冲区 API 规范

![Slide 03：Problem 1 B 峰值性能与 LINEBUFF 行缓冲区 API](/assets/slides/written3/slide-03.jpg)

**B.（5 分）** 给定一台内存带宽为 **1 TB/sec**、峰值算术吞吐量为 **1 TFLOPS** 的处理器，它在该特定模糊代码上能够达到的峰值性能（以每秒浮点运算次数计）是多少？（将 $1\text{ TB}$ 近似视为 $10^{12}$ 字节而非 $1024^4$ 字节即可。）**提示：是什么限制了该程序的性能？**

- 答题框：`[          ]` TFLOPS

现在考虑为图像模糊开发一套专用硬件实现。你的实现将使用两个线程，并通过一种称为**行缓冲区**（line buffer）的专用存储模块进行通信：

```cpp
// line buffer with storage for numRows rows and numColumns columns
LINEBUFF<T> name[numRows][numColumns];
```

`LINEBUFF` 是一种片上专用数据存储模块，用于保存宽为 `numCols` 像素的图像中的 `numRows` 行数据。行缓冲区支持单个像素的入队（enqueue）以及整行的出队（dequeue）。在内部，你可以将行缓冲区视为维护着状态 `(cur_column, cur_row)`，用于标记下一次入队写入数据的地址。行缓冲区的“API”定义如下：

```cpp
// reset buffer's (cur_column, cur_row) cursors to 0
line_buffer.reset();

// *** enq will stall the calling thread if line_buffer is full ***
// if the line_buffer is not full, add data to buffer at the
// position given by internal line buffer state (cur_column, cur_row)
// if cur_column post-increment == numColumns, then:
//   - set cur_column = 0
//   - set cur_row = cur_row + 1;
line_buffer.enq(T data);

// Return the element at position given by (col, row)
T line_buffer.access(int col, int row)

// Discard the oldest row, shift all rows
// Line 0 is discarded, line 1 becomes line 0, line 2 becomes line 1, etc.
// Also set cur_row = cur_row - 1
// *** deqline will stall the calling thread if the line_buffer is not full ***
line_buffer.deqline()

// will stall the calling thread until the line buffer contains 'rows'
// complete rows of pixels. This is the case when cur_row >= rows.
//
// For example line_buffer.waitforrows(1) blocks until the line buffer
// has at least one full row of pixels
line_buffer.waitforrows(int rows)
```

**各 API 语义要点译注：**

- `line_buffer.reset()`：将行缓冲区内部游标 `(cur_column, cur_row)` 重置为 `(0, 0)`。
- `line_buffer.enq(T data)`：**若 `line_buffer` 已满，则阻塞（stall）调用线程**；若未满，则将 `data` 写入 `(cur_column, cur_row)` 并使 `cur_column` 自增；当自增后 `cur_column == numColumns` 时，重置 `cur_column = 0` 且将 `cur_row` 加 1。
- `line_buffer.access(int col, int row)`：返回位置 `(col, row)` 处的元素。
- `line_buffer.deqline()`：丢弃最旧的一行并整体前移各行（第 0 行被丢弃，第 1 行变为第 0 行，第 2 行变为第 1 行，依此类推），同时令 `cur_row = cur_row - 1`。**注意：若 `line_buffer` 尚未填满，调用 `deqline()` 会阻塞调用线程。**
- `line_buffer.waitforrows(int rows)`：阻塞调用线程，直至行缓冲区中包含至少 `rows` 个完整的像素行（即满足 `cur_row >= rows`）。例如 `line_buffer.waitforrows(1)` 会阻塞，直到行缓冲区内至少存有 1 个完整像素行。

**问题见下一页……**（第 3 页）

---

### Slide 04 · Problem 1 C：使用 LINEBUFF 实现双线程并发图像模糊

![Slide 04：Problem 1 C 使用 LINEBUFF 实现并发模糊](/assets/slides/written3/slide-04.jpg)

**C.（15 分）** 使用 `LINEBUFF` 来提升图像模糊的性能。假设水平模糊与垂直模糊的 `for` 循环将在不同线程中*并发*（concurrently）执行，且两个线程之间通过向行缓冲区模块插入和移除数据进行通信。请注意，调用 `enq()`、`deqline()` 以及 `waitforfull()`（译注：即第 3 页 API 中定义的 `waitforrows()`）会“阻塞”（block，即 stall 调用线程），直至满足返回条件才会返回给调用者。在你的伪代码中，务必明确给出 `LINEBUFFER` 的尺寸参数。你应当选择**最小的行数规模（minimum size in number of rows），使得该方案既能最大化算术强度，又能在稳态下允许两个线程始终保持向前推进**（假设两个线程生成像素的速率相同）。

```cpp
int WIDTH = 1024;
int HEIGHT = 1024;
float input[(WIDTH+2) * (HEIGHT+2)];
float tmp_buf[WIDTH * (HEIGHT+2)];
float output[WIDTH * HEIGHT];

float weights[] = {1.0/3, 1.0/3, 1.0/3};

// *** TODO by student: choose the LINEBUFF's size parameters ***
LINEBUFF<float>line_buf[     ][     ];

// give thread 1 code here //////////////////////////////////


// give thread 2 code here ////////////////////////////////////
```

（第 4 页）

---

### Slide 05 · Problem 1 D & E：片上行缓冲区的算术强度与双核峰值性能

![Slide 05：Problem 1 D 与 E 片上行缓冲区算术强度及双核峰值性能](/assets/slides/written3/slide-05.jpg)

**D.（5 分）** 假设行缓冲区的存储位于“片上”（on chip），不需要对片外内存进行读写，那么你的硬件实现的算术强度是多少？

- 答题框：`[          ]` operations per byte（每字节运算次数）

**E.（5 分）** 给定一台内存带宽为 **1 TB/sec**、峰值算力为 **1 TFLOPS** 的双核处理器，该处理器在这段模糊代码上能够达到的峰值性能是多少？

- 答题框：`[          ]` TFLOPS

（第 5 页）

---

## Problem 2：两次盒式模糊胜过一次（计正确性，35 分）

### Slide 06 · Problem 2 A：连续两次 2D 卷积与基础算术强度

![Slide 06：Problem 2 A 连续两次 2D 卷积与算术强度](/assets/slides/written3/slide-06.jpg)

**主题：** 两次盒式模糊胜过一次（Two Box Blurs are Better Than One）

**Problem 2（按正确性计分，35 分）**

考虑如下程序，它使用 `FILTER_SIZE` $\times$ `FILTER_SIZE` 的滤波器连续执行两次卷积（two back-to-back convolutions）。

```cpp
float input[HEIGHT][WIDTH];
float temp[HEIGHT][WIDTH];
float output[HEIGHT][WIDTH];

float weight;  // assume initialized to (1/FILTER_SIZE)^2

void convolve(float output[HEIGHT][WIDTH], float input[HEIGHT][WIDTH], float weight) {

    for (int j=0; j<HEIGHT; j++) {
        for (int i=0; i<WIDTH; i++) {
            float accum = 0.f;
            for (int jj=0; jj<FILTER_SIZE; jj++) {
                for (int ii=0; ii<FILTER_SIZE; ii++) {

                    // ignore out-of-bounds accesses (assume indexing off the end of image is
                    // handled by special case boundary code (not shown)

                    // count as one math op (one multiply add)
                    accum += weight * input[j-FILTER_SIZE/2+jj][i-FILTER_SIZE/2+ii];
                }
            }
            output[j][i] = accum;
        }
    }
}

// run two convolutions back to back
convolve(temp, input, weight);
convolve(output, temp, weight);
```

代码注释说明：

- `weight`：假设已初始化为 $(1 / \text{FILTER\_SIZE})^2$。
- 越界访问：忽略图像边界越界访问（假设超出图像范围的索引已由未展示的特殊边界代码处理）。
- 运算计数：最内层 `accum += weight * input[...][...];` 记为 **1 次数学运算**（一次乘加，one multiply add）。

**A.（5 分）** 假设上述代码运行在一台缓存可以轻松容纳 `FILTER_SIZE*WIDTH` 个图像元素的处理器上，从而在执行 `convolve` 时，`input` 数组中的每个元素恰好从主存加载一次。求该程序的算术强度，单位为**从主存每传输 1 个元素所对应的数学运算次数**（math operations per element transferred from memory）？

（第 6 页）

---

### Slide 07 · Problem 2 B & C：2D 分块融合卷积的临时数组规模与算术开销

![Slide 07：Problem 2 B 与 C 2D 分块融合卷积](/assets/slides/written3/slide-07.jpg)

Kayvon 教授在课堂上多次强调，需要通过利用**生产者-消费者局部性**（producer-consumer locality）来提高算术强度。但有时做到这一点并不容易。考虑下面一种实现，它试图通过每次生成输出图像的 2D 分块（2D chunks）来将上述程序的算术强度翻倍。具体而言，循环嵌套被改写为如下形式，**现在一次性同时完成两次卷积**（which now evaluates BOTH CONVOLUTIONS）：

```cpp
for (int j=0; j<HEIGHT; j+=CHUNK_SIZE) {
    for (int i=0; i<WIDTH; i+=CHUNK_SIZE) {

        float temp[..][..]; // you must compute the size of this allocation in 6B

        // compute required elements of temp here (via convolution on region of input)

        // Note how elements in the range temp[0][0] -- temp[FILTER_SIZE-1][FILTER_SIZE-1] are the temp
        // inputs needed to compute the top-left corner pixel of this chunk

        for (int chunkj=0; chunkj<CHUNK_SIZE; chunkj++) {
            for (int chunki=0; chunki<CHUNK_SIZE; chunki++) {
                int iidx = i + chunki;
                int jidx = j + chunkj;
                float accum = 0.f;
                for (int jj=0; jj<FILTER_SIZE; jj++) {
                    for (int ii=0; ii<FILTER_SIZE; ii++) {
                        accum += weight * temp[chunkj+jj][chunki+ii];
                    }
                }
                output[jidx][iidx] = accum;
            }
        }
    }
}
```

代码注释说明：

- `float temp[..][..];`：需在 B 问中计算该局部数组的分配大小（原文注释误写为 `6B`，即指本题 B 问）。
- 此处通过对 `input` 对应区域执行第一次卷积，计算出所需的 `temp` 元素。
- 注意范围 `temp[0][0]` 至 `temp[FILTER_SIZE-1][FILTER_SIZE-1]` 内的元素，恰好是计算当前分块左上角输出像素所需的 `temp` 输入。

**B.（8 分）** 给出 `temp` 数组分配中元素总数的表达式。

**C.（7 分）** 假设 `CHUNK_SIZE` 为 8、`FILTER_SIZE` 为 5，给出上述代码中**每个输出像素所执行的总算术运算量**（total amount of arithmetic performed per pixel of output）表达式。无需将表达式化简为最终数值。

（第 7 页）

---

### Slide 08 · Problem 2 D & E：计算受限场景下的性能影响与低功耗价值

![Slide 08：Problem 2 D 与 E 计算受限性能与能耗权衡](/assets/slides/written3/slide-08.jpg)

**D.（10 分）** 如果 A 问中的原始程序在该 `FILTER_SIZE` 下已经是*计算受限*（compute bound）的，那么上述变换会提升还是损害性能？为什么？

**E.（5 分）** 在**能耗受限**（energy constrained）的处理场景下，无论是否显著影响性能，上述分块（chunking）变换为何仍然是一项有价值的优化？

（第 8 页）

---

## Problem 3：为 Softmax 设计专用硬件（计完成度，30 分）

### Slide 09 · Problem 3 A：Softmax 指数与行求和加速器代码及算术强度

![Slide 09：Problem 3 A Softmax 加速器数据流图与初始代码](/assets/slides/written3/slide-09.jpg)

**主题：** 为 Softmax 设计专用硬件（Designing Hardware for Softmax）

**Problem 3（仅按完成度计分，30 分）**

CS149 的同学们总是热衷于探索提升 DNN 算法性能的技术。下面让我们分析 Softmax 中指数运算（exponential）与行求和（rowsum）两个组件在 AI 加速器上的性能表现。

**数据流图说明：** 页面中部的张量流程图展示了 Softmax 的两步计算数据流：

1. 左侧 $N \times N$ 矩阵 $S$ 经箭头 $\text{Exp}(S)$ 变换为中部 $N \times N$ 矩阵 $S'$；
2. 中部矩阵 $S'$ 中用粉红色水平条带高亮标出其中一行（对应形状 `{1, N}` 的行 Tile），经箭头 $\text{RowSum}(S')$ 归约为右侧细长列向量（长度 $N$，即输出向量 `B` / `out_sum`）中对应位置的粉红色高亮标量元素。

下面是该加速器的代码：

```cpp
auto A = IO_REGION("A", (N, N), float);
auto B = O_REGION("B", (N), float);
auto a_tile_shape = std::vector<float>({1, N});  // one row of the matrix

for (i= 0; i < N; i++){
    auto a_tile = LOAD_TILE(A, i, a_tile_shape); // dense load of a_tile from A
    auto out = EXP(a_tile); // EXP calculates exp(i,j) for the tile
    auto out_tile = BUFFER(out);
    STORE_TILE(A, i, out_tile); // dense store of out_tile to A
}

auto out_sum(N) // length N vector
for (i=0; i < N; i++){
    auto a_tile = LOAD_TILE(A, i, a_tile_shape); // dense load of a_tile from A
    auto out_sum[i] = row_sum(a_tile); // calculate rowsum for the tile
}
auto out_tile = BUFFER(out_sum);  // just a wrapper, no cost
STORE_TILE(B, out_tile);          // dense store of out_tile to B
```

**A.（6 分）** `EXP` 循环的浮点算术强度（FLOP arithmetic intensity）是多少？假设 `EXP` 按**Tile 中每个元素计 10 FLOPs**。

- 答题框：`[          ]` float ops/byte（每字节浮点运算次数）

（第 9 页）

---

### Slide 10 · Problem 3 B & C：初始执行时间与无 Meta-Pipelining 循环改进

![Slide 10：Problem 3 B 与 C 执行时间计算与循环改进](/assets/slides/written3/slide-10.jpg)

**B.（6 分）** 给定一颗内存带宽为 **10 MB/sec**、峰值算力为 **10 MFLOPS** 的芯片，当 $N = 1000$ 时，**整段代码**（entire code）的执行时间（单位：秒）是多少？请写出计算过程。忽略最终向 `B` 存储的开销。同前假设，`EXP` 对**Tile 中每个元素**计 **10 FLOPs**，`row_sum` 对**Tile 中每个元素**计 **1 FLOP**。请展示计算过程。

- 答题框：`[          ]` seconds（秒）

**C.（6 分）** 你对这一性能并不满意，决定加以改进。请提供能够提升性能的修改后代码。解答中**不要使用 Meta-Pipelining 原语**，仅使用常规的 `for` 循环。（提示：算术强度）

（第 10 页）

---

### Slide 11 · Problem 3 D & E：融合后执行时间与 Meta-Pipelining 优化

![Slide 11：Problem 3 D 与 E 融合后执行时间及 Meta-Pipelining 优化](/assets/slides/written3/slide-11.jpg)

**D.（6 分）** 给定一颗内存带宽为 **10 MB/sec**、峰值算力为 **10 MFLOPS** 的芯片，当 $N = 1000$ 时，运行你改进后的**整段代码**需要多少秒？忽略最终向 `B` 存储的开销。同前假设，`EXP` 对**Tile 中每个元素**计 **10 FLOPs**，`row_sum` 对**Tile 中每个元素**计 **1 FLOP**。请展示计算过程。

- 答题框：`[          ]` seconds（秒）

**E.（6 分）** 你对当前性能仍然不满意，因此决定使用 **Meta-Pipelining**（元流水线）进一步优化代码。请写出你改进后的代码。

（第 11 页）

---

### Slide 12 · Problem 3 F：采用 Meta-Pipelining 后的执行时间

![Slide 12：Problem 3 F Meta-Pipelining 执行时间计算](/assets/slides/written3/slide-12.jpg)

**F.（6 分）** 给定一颗内存带宽为 **10 MB/sec**、峰值算力为 **10 MFLOPS** 的芯片，当 $N = 1000$ 时，运行采用 Meta-Pipelining 改进后的**整段代码**需要多少秒？忽略最终向 `B` 存储的开销。同前假设，`EXP` 对**Tile 中每个元素**计 **10 FLOPs**，`row_sum` 对**Tile 中每个元素**计 **1 FLOP**。请展示计算过程。

- 答题框：`[          ]` seconds（秒）

（第 12 页）

---

## Practice Problem 1：数据并行思维练习——最大分段长度

### Slide 13 · Practice Problem 1 题面：批量启动与 exclusive_scan 原语

![Slide 13：Practice Problem 1 数据并行编程模型与任务定义](/assets/slides/written3/slide-13.jpg)

**主题：** 数据并行思维练习（An Exercise in Data-Parallel Thinking）

**PRACTICE PROBLEM 1：**

假设你获得了一个运行库，可以使用如下类似 CUDA 的语法对应用程序提供的函数执行 $N$ 个独立实例的批量启动（bulk launch）：

```cpp
my_function<<<N>>>(arg1, arg2, arg3...);
```

例如，下面这段代码会输出如下结果（`id` 是当前函数调用实例的内置编号）：

```cpp
void foo(int* x) {
    printf("Instance %d : %d\n", id, x[id]);
}
int A[] = {10,20,30}
foo<<<3>>>(A);

"Instance 0 : 10"
"Instance 1 : 20"
"Instance 2 : 30"
```

该库还提供了课上讨论过的数据并行函数 `exclusive_scan`（使用 `+` 运算符，即排他前缀和）：

```cpp
exclusive_scan(N, in, out);
```

使用示例：

```text
Example usage:
N   = 6
in  = {1, 2, 3, 4, 5, 6}
=====================================
out = {0, 1, 3, 6, 10, 15}
```

**在本题中，我们希望你设计 `largest_segment_size()` 的数据并行实现：给定一个表示数组分段划分的标记数组 `flags`，计算数组中最长分段的长度。**

```cpp
int largest_segment_size(int N, int* flags);
```

该函数接收包含 $N$ 个标记的数组 `flags` 作为输入（其中 `1` 表示分段的起始位置），并返回最大分段的长度。`flags` 的第一个元素始终为 `1`。例如，下面的 `flags` 数组描述了长度分别为 4、2、2、1 和 1 的五个分段：

```text
N     = 10
flags = {1, 0, 0, 0, 1, 0, 1, 0, 1, 1}
=============================================
result: = 4
```

**问题见下一页……**（第 13 页）

---

### Slide 14 · Practice Problem 1 A：实现 segment_sizes()

![Slide 14：Practice Problem 1 A 实现 segment_sizes()](/assets/slides/written3/slide-14.jpg)

**A.** 实现的第一步应当是计算每个分段的长度。请使用库所提供的函数（自定义函数的批量启动 + `exclusive_scan`）来实现下面的 `segment_sizes()` 函数。*提示：建议先完成基础版本，再考虑边界情况，例如如何计算最后一个分段的长度。*

```cpp
// Example output of segment_sizes(N, flags, num_segs, sizes):
// N     = 8
// flags = {1, 0, 1, 0, 0, 0, 1, 0}
// ===================================
// num_segs = 3
// sizes    = {2, 4, 2}

// you may wish to define functions used in bulk launches here


// You can allocate any required intermediate arrays in this function
// You may assume that `seg_sizes` is pre-allocated to hold N elements,
// which is enough storage for the worse case where the flags array
// is all 1's.
void segment_sizes(int N, int* flags, int* num_segs, int* seg_sizes) {

}
```

代码注释说明：

- 你可以在上方定义供批量启动调用的辅助函数。
- 你可以在 `segment_sizes` 内部按需分配任意中间数组。
- 可以假设 `seg_sizes` 已预先分配了容纳 `N` 个元素的空间，这对于 `flags` 数组全为 `1` 的最坏情况也足够容纳。

（第 14 页）

---

### Slide 15 · Practice Problem 1 B：实现 lg2(num_segs) 跨度的最大值归约

![Slide 15：Practice Problem 1 B 实现 largest_segment_size()](/assets/slides/written3/slide-15.jpg)

**B.** 现在将 `segment_sizes()` 作为子例程来实现 `largest_segment_size()`。**注意：即使未给出 A 问的有效解答，也可以独立作答本题。** 你的实现可以假设 `flags` 所描述的分段数量始终是 2 的幂。满分实现应当在从分段长度数组计算最大分段长度时**最大化并行度并最小化总工作量**。*提示：我们期望的是跨度（span）为 $\lg_2(\text{num\_segs})$ 的解法。*

```cpp
// you may want to implement helper functions here that are called via bulk launch


int largest_segment_size(int N, int* flags) {

    int num_segs;
    int seg_sizes[N];
    segment_sizes(N, flags, &num_segs, seg_sizes);

}
```

（第 15 页）

---

## Practice Problem 2：异步乱序消息乒乓

### Slide 16 · Practice Problem 2 题面：异步收发 API 与乱序网络约束

![Slide 16：Practice Problem 2 异步消息乒乓题目说明](/assets/slides/written3/slide-16.jpg)

**主题：** 异步消息乒乓（Async Message Ping Pong）

**PRACTICE PROBLEM 2：**

考虑如下用于发送和接收消息的 API。该 API 支持异步发送与异步接收，因此提供了用于发起发送/接收的调用，以及用于检查消息发送/接收是否完成的调用：

```cpp
HANDLE asyncSend(int* ptr);    // initiate send of int pointed to by ptr
bool   testSendDone(HANDLE h); // test to see if msg h is complete. Once complete
                               // will return true no matter how many times it's called

HANDLE asyncRecv(int* ptr);    // initiate recv of the int pointed to by ptr
bool   testRecvDone(HANDLE h); // test to see if the msg h is complete. Once complete
                               // will return true no matter how many times it's called
```

API 注释译注：

- `asyncSend(int* ptr)`：发起对 `ptr` 所指向 `int` 值的异步发送。
- `testSendDone(HANDLE h)`：检测消息 `h` 是否已完成发送；一旦完成，之后无论调用多少次均返回 `true`。
- `asyncRecv(int* ptr)`：发起对 `ptr` 所指向 `int` 位置的异步接收。
- `testRecvDone(HANDLE h)`：检测消息 `h` 是否已完成接收；一旦完成，之后无论调用多少次均返回 `true`。

此外假设你拥有一个返回唯一随机整数的函数。系统**保证** `randomInt` 返回的所有数值互不相同：

```cpp
int randomInt();
```

请使用上述 API 编写完成以下任务的程序：

- Thread A 必须生成 `COUNT` 个随机整数并将它们发送给 Thread B。
- Thread B 接收这 `COUNT` 个随机整数，随后将全部 `COUNT` 个数值发回给 Thread A。
- Thread A 必须校验其收回了全部相同的数值，并且**仅在确认已从 Thread B 收回全部正确数值之后**，才打印 `"DONE"`。
- 网络具有高延迟，但可以同时承载任意数量的未决（outstanding）消息。**你的解法应当在网络传输中实现最大并行度。**
- 网络向接收端投递消息的顺序**可能与发送端发送的顺序不同**。换言之，若线程 0 先向线程 1 发送消息 A、再发送消息 B，线程 1 完全有可能在消息 A 完成之前先确认消息 B 已完成。

你的解法可以分配任意临时变量。解法中允许通过“自旋”（spinning）轮询来确认操作是否完成（不存在睡眠并在关键事件发生时被唤醒的机制）。我们已经为你写好了 `threadA` 的开头部分。

**请在下一页写出你的解答。**（第 16 页）

---

### Slide 17 · Practice Problem 2 代码框架：threadA() 与 threadB()

![Slide 17：Practice Problem 2 代码框架](/assets/slides/written3/slide-17.jpg)

```cpp
// put logic for thread A here. You may allocate any variables you wish
void threadA() {
    int    outValues[COUNT];
    HANDLE sentHandles[COUNT];

    // initiate the initial sends
    for (int i=0; i<COUNT; i++) {
        outValues[i] = randInt();
        sentHandles[i] = asyncSend(&outValues[i]);
    }

}

// put logic for thread B here. You may allocate any variables you wish
void threadB() {

}
```

（译注：框架代码中调用的 `randInt()` 即第 16 页声明的 `randomInt()`；两个函数中均可按需分配任意局部变量。）

（第 17 页）

---

## Practice Problem 3：隆重推出 PKPU2.0——面向元宇宙的 GPU

### Slide 18 · Practice Problem 3 A：PKPU2.0 架构规格与峰值浮点吞吐量

![Slide 18：Practice Problem 3 A PKPU2.0 架构参数与峰值算力](/assets/slides/written3/slide-18.jpg)

**主题：** 隆重推出 PKPU2.0：面向元宇宙的 GPU（Introducing PKPU2.0: The GPU for the Metaverse）

**PRACTICE PROBLEM 3：**

受此前期中练习题所记载的早期成功鼓舞，你的 CS149 授课教师们决定在 GPU 设计领域向 NVIDIA 发起挑战，并推出 **PKPU2.0**——一款（其市场团队声称）专为元宇宙应用打造的 GPU！（PKPU 代表 Prof. Kayvon Processing Unit 或 Prof. Kunle Processing Unit。）PKPU2.0 运行 CUDA 程序的方式与课堂上讨论的 NVIDIA GPU 完全相同，但它具有以下特性：

- 该处理器拥有 **16 个核心**（类似于 NVIDIA 的 SM），运行主频为 **1 GHz**。
- 这些核心以**隐式 SIMD**（implicit SIMD）方式执行 CUDA 线程，将 **32 个连续编号的 CUDA 线程**编成一组，使用同一条指令流协同运行（PKPU2.0 实现了 32 宽的“warp”）。
- 每个核心最多为 **256 个 CUDA 线程**（即 8 个 PKPU2.0 warp）提供执行上下文（execution contexts）。与课堂讨论的 GPU 相同，一旦某个 CUDA 线程被分配到执行上下文，处理器就会运行该线程直至其完成，之后才会将该上下文分配给新的 CUDA 线程。
- 每个核心每个时钟周期会取指/译码 **1 条单精度浮点算术指令**（加法、乘法、比较等，即每个 ALU 每周期完成 1 次浮点运算）。请记住，该指令会在该时钟周期内作用于整个 warp，因此每个周期恰好有 1 个 warp 向前推进。与我们在先前题目中一贯的设定一样，你可以假设所有其他指令（整型运算、load/store）都是“免费的”，因为它们由核心中的其他硬件单元执行，不占用主浮点 ALU。

**A.** 当以峰值利用率运行时，PKPU2.0 执行**浮点数学运算**的**最大吞吐量**是多少？

（第 18 页）

---

### Slide 19 · Practice Problem 3 B：CUDA Kernel 与 Warp 指令流分化判定

![Slide 19：Practice Problem 3 B CUDA Kernel 与分化判定](/assets/slides/written3/slide-19.jpg)

**B.** 考虑一次在该处理器上执行如下 CUDA kernel 的核函数启动（kernel launch）。在该程序中，每个 CUDA 线程利用输入数组 `X` 的一个元素计算结果数组 `Y` 的一个元素。假设：（1）程序运行在包含 **1.28 亿（128 million）个元素**的大数组上；（2）CUDA 程序使用 **128 个线程的线程块大小**（thread-block size）进行编译；（3）批量线程启动创建了足够多的线程块，使得每个输出数组元素恰好对应一个 CUDA 线程。

```cpp
__global__ void my_cuda_function(float* X, float* Y) {

    // get array index from CUDA block/thread id
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    float val = X[idx];        // load instr

    float output;
    float val2 = 2.0 * val;    // 1 arithmetic cycle
    if (val2 > 0.0) {          // 1 arithmetic cycle
        output = f1(val);      // 14 arithmetic cycles
    } else {
        output = f2(val);      // 14 arithmetic cyles
    }

    Y[idx] = output;           // memory store
}
```

输入数组包含具有如下规律的数值（记住共有 128M 个元素）：

```text
[ 1.0,  2.0, ...,  32.0,
 -1.0, -2.0, ..., -32.0,
  1.0,  2.0, ...,  32.0,
 -1.0, -2.0, ..., -32.0, ...]
```

该工作负载是否会遭遇**指令流分化**（instruction stream divergence）？请回答 **YES** 或 **NO** 并解释原因。

（第 19 页）

---

### Slide 20 · Practice Problem 3 C / D / E：算术强度、延迟隐藏与带宽/计算瓶颈

![Slide 20：Practice Problem 3 C D E 算术强度、延迟隐藏与利用率](/assets/slides/written3/slide-20.jpg)

**C.** 给定上一问所示的输入数值，该程序的算术强度是多少？请以**每从内存传输 1 字节所对应的 PKPU2.0 浮点算术周期数**（需考虑可能存在的分化）作答，并将答案写成分数形式。（提示：按单个 warp 的粒度来计算最为方便！）

**D.** **假设在 PKPU2.0 上，load 的访存延迟为 50 个时钟周期。**（假设 store 延迟为 0，且暂时假设内存系统拥有极高带宽。）PKPU2.0 是否具备隐藏全部 load 访存延迟的能力？为什么或为什么不？

**E.** 现在假设 PKPU2.0 的内存系统拥有 **128 GB/sec** 的带宽（且 load 延迟仍为 50 个周期）。该程序在 PKPU2.0 上是**计算受限**（compute bound）还是**带宽受限**（bandwidth bound）？（请写出支撑你结论的计算过程。）如果你得出结论认为 PKPU2.0 在运行该代码时是带宽受限的，请告知此时处理器的**利用率**。**请记住 PKPU2.0 拥有 16 个运行在 1 GHz 的核心。**

（第 20 页）

---

### Slide 21 · Practice Problem 3 F：四选一架构升级方案与加速比分析

![Slide 21：Practice Problem 3 F 架构升级方案选择与加速比](/assets/slides/written3/slide-21.jpg)

**F.** 你受雇在该工作负载上提升 PKPU 的性能。你有四个可选方案：

- **(a)** 将最大 CUDA 线程执行上下文数量增加为 $2\times$。
- **(b)** 将内存带宽提升至 3 倍。
- **(c)** 增加一个可容纳输入数组与输出数组各 $1/2$ 元素的数据缓存。
- **(d)** 将 SIMD 宽度（即 warp 大小）翻倍至 64（同时仍保持每个时钟周期对每个 warp 恰好执行 1 条指令的能力）。

你会选择哪一个方案以在给定输入数据上获得最佳性能？相比原始未修改的 PKPU2.0，你预期该改动带来多大的**加速比**（speedup）？请解释原因。（注意：假设在 CUDA 程序开始执行时，所有输入/输出数据均位于主存中，且未驻留在缓存里。）

（第 21 页）

---

## Problem 4：一段有趣的 CUDA 程序（计正确性，30 分）

### Slide 22 · Problem 4 A：sortOfExp CUDA Kernel 与单 Warp 周期数

![Slide 22：Problem 4 A sortOfExp CUDA Kernel](/assets/slides/written3/slide-22.jpg)

**主题：** 一段有趣的 CUDA 程序（An Interesting CUDA Program）

**Problem 4（按正确性计分，30 分）**

考虑下面实现的 CUDA 函数 `sortOfExp()`。这个函数很像求幂函数，但又不完全相同。严格来说，对于大于或等于 2 的 `expValue`，它计算的是：

$$2 \times 2 \times 4^{\text{expValue}-2} \times \text{baseValue}^{\text{expValue}}$$

```cpp
__global__ void sortOfExp(int* inputExps, float* inputValues) {
    int threadId = blockIdx.x * blockDim.x + threadIdx.x;
    int expValue = inputExps[threadId];     // 1 int memory load
    float baseValue = inputValues[threadId]; // 1 float memory load
    float result = 1.0;

    for (int i=0; i<expValue; i++) {        // assume loop arithmetic is "free"
        result *= baseValue;                // 1 arithmetic op
        if (i < 2) {                        // assume this check is "free"
            result *= 2.0f;                 // 1 arithmetic op
        } else {
            result *= 4.0f;                 // 1 arithmetic op
        }
    }
    resultValues[threadId] = result;        // 1 float memory store
}
```

你在一个大小为 $1024 \times 1024 \times 1024$ 的 `inputExps` 数组上运行该 CUDA 程序，数组以 1 到 8 之间的随机整数初始化。在每连续 8 个数值构成的组中，**至少包含一个数值 8**。例如：

```text
1 3 5 8 1 1 2 8   1 1 1 1 1 2 8 1   3 8 8 8 3 1 7 2   8 8 8 8 8 8 8 8 ...
```

你的应用程序将发起一次包含 $1024^3$ 个 CUDA 线程的批量启动（每个线程生成一个输出）。虽然与本题无关，你可以假设线程块大小（thread block size）为 32。

请假设你运行在一颗主频为 **1 GHz**、拥有 **8 个核心**（按 NVIDIA 术语即 8 个 SM）的 GPU 上。每个核心的 SIMD 宽度为 **32**（与 NVIDIA GPU 一致），拥有容纳 **32 个 CUDA 线程**的执行上下文（即 1 个“warp”），且每个时钟周期可以以 SIMD 方式为 warp 内所有线程执行 **1 条指令**（算术、load 或 store 指令；load 和 store 与算术指令一样耗时 1 个周期）。

**A.（10 分）** 假设具有连续 `threadId` 的 CUDA 线程在同一个 warp 中执行，那么每个 warp 对应的 CUDA 线程组完成执行需要多少个时钟周期？请将发射 load 和 store 指令所用的周期数计入你的计算。

（第 22 页）

---

### Slide 23 · Problem 4 B & C：带宽瓶颈估算与隐藏延迟最小上下文数

![Slide 23：Problem 4 B 与 C 带宽瓶颈与延迟隐藏上下文数](/assets/slides/written3/slide-23.jpg)

**B.（10 分）** 无论你在上一问中算出的答案是多少，现在先假设上述程序为一个 warp 发射全部指令需要 **30 个处理器周期**。（注：这**并非 A 问的正确答案**，此处请你先假设为 30 以避免前后小问答案耦合。）假设 GPU 配置与 A 问相同（1 GHz、8 个 SM 核心、32 宽 SIMD、每核 32 个执行上下文组成一个 warp），但现在 GPU 的内存系统具有 **0 访存延迟**与 **32 GB/sec 内存带宽**。

在此设定下，**该程序在这颗 GPU 上是内存受限还是计算受限？** 请展示你的计算过程；并且**如果你得出结论认为它是带宽受限的，请估算 GPU 等待内存的时间占比是多少？** 你可以将每次读计为 4 字节内存流量、每次写计为 4 字节内存流量，且为便于计算，可将 $1\text{ GB}$ 视为 $10^9$ 字节。

**C.（10 分）** 现在设想程序保持不变，并沿用 B 问的设定：每个 warp 的 kernel 执行包含 30 个周期的（load / store / arithmetic）指令。但现在 GPU 改为拥有**无限内存带宽**和 **75 个周期的访存延迟**（在第 0 周期发射的 load 在第 75 周期准备就绪可用）。假设 GPU 可以支持无限数量的未决内存事务，且 GPU 核心**永远不会**因等待 store 完成而阻塞。在这些条件下，为了确保 GPU 核心**永远不会**因等待内存而阻塞，所需的 CUDA 线程执行上下文的**最小数量**（或等价地，所需 warp 级执行上下文的最小数量）是多少？

（第 23 页）

---

## Practice Problem 4：融合、融合、再融合

### Slide 24 · Practice Problem 4 题面：cs149_math 数学库与十步向量流水线

![Slide 24：Practice Problem 4 算子融合代码与 cs149_math 库](/assets/slides/written3/slide-24.jpg)

**主题：** 融合、融合、再融合（Fusion, Fusion, Fusion）

**PRACTICE PROBLEM 4：**

你的老板让你采购一台用于运行下面这段程序的计算机。该程序调用了一个数学库（`cs149_math`）。库函数的功能应当不言自明，下面仍给出了 `cs149math_add` 与 `cs149math_sum` 函数的示例实现：

```cpp
const int N = 10000000;   // very large

void  cs149math_sub(float* A, float* B, float* output);
void  cs149math_mul(float* A, float* B, float* output);

void cs149math_add(float* A, float* B, float* output) {
    // We haven't talked about the OpenMP (OMP) extension to C in
    // class, but the following directive tells the C compiler that
    // iterations of the for loop are independent, and that
    // implementations of C compilers that support OpenMP will
    // parallelize this loop using a thread pool
    #omp parallel for
    for (int i=0; i<N; i++)
        output[i] = A[i]+B[i];
}

float cs149math_sum(float* A) {    // compute sum of all elements of the input array
    atomic<float> x = 0.0;
    #omp parallel for
    for (int i=0; i<N; i++)
        x += A[i];
    return x;
}

//////////////////////////////////////////////////////////////////
// The program is below:
//////////////////////////////////////////////////////////////////

// assume arrays are allocated and initialized
float* src1, *src2, *src3, *tmp1, *tmp2, *tmp3, *dst;

cs149math_add(src1, src2, tmp1);   // 1
cs149math_mul(tmp1, src3, tmp2);   // 2
cs149math_mul(tmp2, src1, tmp3);   // 3
float x = cs149math_sum(tmp2) / N; // 4
if (x > 10.0) {
    cs149math_mul(tmp3, src1, tmp1); // 5
    cs149math_add(src1, tmp1, tmp2); // 6
    cs149math_add(src1, tmp2, dst);  // 7
} else {
    cs149math_add(tmp3, src2, tmp1); // 8
    cs149math_mul(src2, tmp1, tmp2); // 9
    cs149math_mul(src2, tmp2, dst);  // 10
}
```

代码注释说明：课堂上尚未讲授 C 语言的 OpenMP（OMP）扩展，但 `#omp parallel for` 编译指示会告知 C 编译器该 `for` 循环的各次迭代相互独立，支持 OpenMP 的 C 编译器会利用线程池将该循环并行化执行；`cs149math_sum` 用于计算输入数组所有元素的总和。

**问题见下一页……**（第 24 页）

---

### Slide 25 · Practice Problem 4 提问：算子融合重写、算术强度与机器选型

![Slide 25：Practice Problem 4 机器选型与算子融合重写](/assets/slides/written3/slide-25.jpg)

你有两台同价位的计算机可供选择（假设两台机器均配备相同的 **16 MB 缓存**，且**访存延迟为 0**）：

1. **Computer A**：4 核心，1 GHz，4 宽 SIMD，192 GB/sec 带宽
2. **Computer B**：4 核心，1 GHz，8 宽 SIMD，128 GB/sec 带宽

**假设允许你重写代码，如有需要也可以替换掉库函数调用**（前提是计算结果完全一致——你可以跨核并行化、向量化、重排循环等，但不允许改变数学运算将加法改为乘法、消除公共子表达式等）。**请给出你新程序的算术强度，假设 load 和 store 每次均产生 4 字节的数据传输（同时可将 $1\text{ GB}$ 视为 $10^9$ 字节）。** 据此你会选择哪台机器？为什么？（如果你决定修改程序，请给出修改方案的伪代码描述：哪些部分被并行化、哪些部分被向量化、循环结构是什么样的等。）

（第 25 页）

---

## Problem 5：数据并行网格求解器（计完成度，18 分）

### Slide 26 · Problem 5 A：网格求解器红点更新代码与算术强度

![Slide 26：Problem 5 A 数据并行网格求解器与算术强度](/assets/slides/written3/slide-26.jpg)

**主题：** 数据并行网格求解器（Data-Parallel Grid Solver）

**Problem 5（仅按完成度计分，18 分）**

下面来看看如何利用数据并行编程（data-parallel programming）与流水线执行（pipelined execution）的思想来提升课堂讨论过的网格求解器（Grid-solver）应用的性能。

考虑 Lecture 4 中简化的网格求解器代码，此处仅展示**红点更新**（red-cell update）部分。回想在网格求解器应用中存在一个二维网格单元，呈红黑相间的棋盘格（checkerboard）分布，因此 $1/2$ 的单元为红点，$1/2$ 的单元为黑点。以下代码基本与课堂讲义一致。（注：无需担心数组边界条件。）

```cpp
const int N;
float* A = allocate(N, N);  // allocate grid

void simple_solve_red(float* A, int iter_max) {
    for (i=0; i < iter_max; i++){
        for_all (red cells (i,j)) {
            A[i,j] = 0.2f * (A[i-1,j] + A[i,j-1] + A[i,j] +
                             A[i+1,j] + A[i,j+1]);
        }
    }
}
```

**A.（6 分）** 该网格求解器代码的算术强度（每次读写内存字节对应的浮点运算次数）是多少？假设 `i` 和 `j` 保存在寄存器中，唯一的数据传输来自对数组 `A` 的读写。

- 答题框：`[          ]` FLOPS/byte

（第 26 页）

---

### Slide 27 · Problem 5 B：可重构数据流架构上的顺序 LOOP 执行

![Slide 27：Problem 5 B 可重构数据流架构顺序 LOOP 执行](/assets/slides/written3/slide-27.jpg)

**B.（6 分）** 你决定考察这段代码在**可重构数据流架构**（reconfigurable dataflow architecture，例如课堂讨论的 SambaNova SN40L）上的运行情况。你将简化后的网格求解器代码改写如下：

```cpp
auto A = IO_REGION("A", (N, N), float);   // NxN cell region of memory
auto NN = 100;                            // tile size along N,
auto a_tile_shape = std::vector<int64_t>({NN, N});

for (i= 0; i < iter_max; i++){
    LOOP(N / NN, [&]() {       //sequential loop
        auto a_tile = LOAD_TILE(A, a_tile_shape); // dense load of a_tile from A
        auto out = STENCIL(a_tile);   // STENCIL calculates new A[i,j]s for tile
        auto out_tile = BUFFER(out);  // no work, prepares 'out' for transfer
        STORE_TILE(A, out_tile);      // dense store of out_tile to A
    });
}
```

给定一颗内存带宽为 **4 MB/sec**、峰值浮点算术吞吐量为 **1 MFLOPS** 的芯片，当 $N = 1000$ 时，执行一次外层 `i` 循环需要多长时间（**单位：秒**）？（这包含 10 次 `LOOP` 迭代。）请展示你的推导过程。（提示：分别确定循环中各个独立组件的运行时间。）

- 答题框：`[          ]` seconds（秒）

（第 27 页）

---

### Slide 28 · Problem 5 C：可重构数据流架构上的 METAPIPE 流水线执行

![Slide 28：Problem 5 C METAPIPE 流水线执行时间](/assets/slides/written3/slide-28.jpg)

**C.（6 分）** 你对这一性能并不满意，想要冲上排行榜前列，于是决定使用 **Meta-Pipelining**（元流水线）编写优化后的网格求解器 kernel，得到如下代码。**提醒：请假设 `METAPIPE` 代码块中的各阶段以流水线方式执行！**

```cpp
auto A = IO_REGION("A", (N, N), float);
auto NN = 100; // Tile size along N,
auto a_tile_shape = std::vector<int64_t>({NN, N});

for (i= 0; i < iter_max; i++){
    METAPIPE(N / NN, [&]() {
        auto a_tile = LOAD_TILE(A, a_tile_shape); // dense load of a_tile from A
        auto out = STENCIL(a_tile);   // STENCIL calculates new A[i,j]s for tile
        auto out_tile = BUFFER(out);  // no work, prepares 'out' for transfer
        STORE_TILE(A, out_tile);      // dense store of out_tile to A
    });
}
```

给定一颗内存带宽为 **4 MB/sec**、峰值算术吞吐量为 **1 MFLOPS** 的芯片，当 $N = 1000$ 时，执行一次外层 `i` 循环需要多长时间？（这包含 10 次 `METAPIPE` 迭代。）请简述你如何计算出该答案。（提示：是什么限制了流水线的整体吞吐量？）

- 答题框：`[          ]` seconds（秒）

（第 28 页）

---

## Practice Problem 5：狗仔队相机——异构多核与能效优化

### Slide 29 · Practice Problem 5 A：任务规格、异构核心表与纯 C2 方案

![Slide 29：Practice Problem 5 A 异构多核相机规格与纯 C2 需求](/assets/slides/written3/slide-29.jpg)

**主题：** 狗仔队相机（Paparazzi Camera）

**PRACTICE PROBLEM 5：**

你正在为未来的相机设计一款异构多核处理器（heterogeneous multi-core processor），用于执行实时“明星检测”（celebrity detection）。相机将持续处理低分辨率实时视频，每当在包含 100 位名人的数据库中识别出目标人物时，便抓拍一张高分辨率照片。其行为伪代码如下：

```cpp
void process_video_frame(Image input_frame)
{
    Image face_image = detect_face(input_frame);
    for (int i=0; i<100; i++)
        if (match_face(face_image, database_face[i]))
            take_high_res_photo();
}
```

**为了不错过抓拍时机，相机必须在最初调用 `process_video_frame` 后的 500 ms 内调用 `take_high_res_photo`！** 为简化起见：

- 假设无论是否找到匹配项，代码都会遍历全部 100 张数据库图像（例如我们需要找出所有匹配项）。
- 无论核心数量多少，系统都拥有充足的内存带宽。

芯片中可选用两种类型的核心：一种是用于加速 `detect_face` 的固定功能单元（fixed-function unit），另一种是通用可编程处理器。两类核心的资源开销（以芯片资源计）及其执行伪代码中关键函数的性能耗时（ms）如下表所示：

| 操作 / 指标（Operation） | 核心类型 C1（固定功能，fixed-function） | 核心类型 C2（可编程，Programmable） |
| :--- | :---: | :---: |
| **资源开销（Resource Cost）** | 1 | 1 |
| **耗时（ms）：`detect_face`** | 100 | 400 |
| **耗时（ms）：`match_face`** | N/A | 20 |

**A.** 假设每 **500 ms** 恰好到达一帧视频。**如果你只使用 C2 类型的核心**，你需要多少个核心才能满足视频流的性能要求？（不能更改算法，请给出论证过程。）

（第 29 页）

---

### Slide 30 · Practice Problem 5 B & C：Amdahl 定律争论与 C1+C2 异构最省资源设计

![Slide 30：Practice Problem 5 B 与 C Amdahl 定律辨析与异构核心配比](/assets/slides/written3/slide-30.jpg)

**B.** 你的团队刚刚建成了一颗包含大量 C2 类型核心的多核处理器，在上述相机工作负载上取得了 **$5.9\times$** 的加速比。团队认为依据 Amdahl 定律，本题相机流水线的最大加速比应为 $2400/400 = 6\times$，因此颇为满意。但当你的老板要求达到 **$10\times$ 加速比**时，团队震惊了，甚至因为觉得这是“无理要求”而濒临集体辞职。如果考虑到上表中的所有可行选项，你该如何向他们论证老板的目标是合理的？（提示：他们在套用 Amdahl 定律计算时隐含了什么假设？为什么该假设并不成立？）

**C.** 现在假设你可以在设计中同时使用 **C1** 和 **C2** 两类核心。为了在仍满足 A 问同样性能要求的前提下最小化资源使用量，你应当分别选择多少个 C1 核心和 C2 核心？你的新芯片相比 A 问方案使用的总资源是更多还是更少（多或少多少）？

（第 30 页）

---

### Slide 31 · Practice Problem 5 D：放宽延迟至 1500 ms 后的能效翻倍优化

![Slide 31：Practice Problem 5 D 放宽延迟后的能效翻倍与缓存复用](/assets/slides/written3/slide-31.jpg)

**D.** Beyonce 即将发布新专辑，你的狗仔队客户希望全天候跟拍她。他们要求相机具备更高的**能效**（energy efficient）。由于能效至关重要，他们愿意放宽性能要求，允许在视频帧到达后的 **1500 ms**（而非 500 ms）内完成高分辨率照片拍摄。你发现应用程序的主要功耗来源是从主存加载数据库中的人脸图像。请描述你将如何修改伪代码，在仍满足性能要求的前提下使相机的能效**大约翻倍**（approximately double）。你可以假设使用与 C 问（或就此而言与 A 问）相同的处理器设计，且你的处理器配有一个最多可容纳 **4 张**数据库图像的高速缓存。

（第 31 页）
