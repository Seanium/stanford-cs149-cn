本页完整收录并忠实翻译 **Stanford CS149（Parallel Computing）书面作业 3（Written Assignment 3）** 的全部正式计分题（Graded Problems）与全部课后练习题（Practice Problems）。所有代码片段、指令序列、数据表、架构参数及官方原图均严格保留，便于逐题对照原版 PDF 进行推演与自测；如需查看全套推导解答与考场陷阱剖析，可随时切换至右上角 **[交互精学版 →](../guide/written3/)**。

---

## 书面作业 3（Written Assignment 3）：专用硬件局部性、Line Buffer、AI 加速器与 Meta-Pipelining

### Problem 1：在专用硬件上优化局部性（计正确性，30 分）

考虑如下两趟（Two-Pass）图像模糊 C 代码：先对输入图像做 1D 水平模糊写入 `tmp_buf`，再对 `tmp_buf` 做 1D 垂直模糊写入 `output`：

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

**A.** 求该图像模糊代码的算术强度（浮点算术运算次数 / 片外内存传输字节数，含读与写，每个 `float` 写操作计 4 字节）。假设系统配有可容纳输入图像**若干行**（但不足以容纳整幅图像）的缓存，缓存命中不计入片外流量，且 `weights` 与 `tmp` 位于寄存器中。

**B.（5 分）** 给定一台内存带宽为 **1 TB/s**、峰值算术吞吐量为 **1 TFLOPS** 的处理器（按 $1\text{ TB} = 10^{12}\text{ B}$ 计），它在该模糊代码上可达到的峰值性能是多少 TFLOPS？

现在考虑为图像模糊设计专用硬件实现：使用两个线程，通过片上专用存储模块 **行缓冲区（`LINEBUFF`）** 通信：

```cpp
// line buffer with storage for numRows rows and numColumns columns
LINEBUFF<T> name[numRows][numColumns];

line_buffer.reset();              // reset (cur_column, cur_row) to (0, 0)
line_buffer.enq(T data);          // stalls if full; writes at (cur_column, cur_row) and advances cursor
T line_buffer.access(int col, int row); // returns element at (col, row)
line_buffer.deqline();            // stalls if NOT full; discards row 0, shifts rows, cur_row--
line_buffer.waitforrows(int rows);// stalls until cur_row >= rows (at least 'rows' complete rows)
```

**C.（15 分）** 使用 `LINEBUFF` 重写水平模糊（Thread 1）与垂直模糊（Thread 2）并发执行的伪代码，并明确给出 `LINEBUFF<float> line_buf[...][...]` 的尺寸参数。需选择**最小行数**，使其在最大化算术强度的同时，稳态下允许两个线程**始终并行向前推进**（假设两线程像素生成速率相同）。

**D.（5 分）** 假设 `LINEBUFF` 位于片上（不产生片外访存读写），你的专用硬件实现的算术强度是多少（ops/byte）？

**E.（5 分）** 在内存带宽 **1 TB/s**、峰值 **1 TFLOPS** 的双核处理器上，该专用硬件方案可达到的峰值性能是多少 TFLOPS？

---

### Problem 2：两个盒式模糊胜过一个（计正确性，35 分）

考虑连续执行两次 $F \times F$（`FILTER_SIZE` $\times$ `FILTER_SIZE`）二维卷积的程序：

```cpp
float input[HEIGHT][WIDTH];
float temp[HEIGHT][WIDTH];
float output[HEIGHT][WIDTH];
float weight; // assume initialized to (1/FILTER_SIZE)^2

void convolve(float output[HEIGHT][WIDTH], float input[HEIGHT][WIDTH], float weight) {
    for (int j=0; j<HEIGHT; j++) {
        for (int i=0; i<WIDTH; i++) {
            float accum = 0.f;
            for (int jj=0; jj<FILTER_SIZE; jj++) {
                for (int ii=0; ii<FILTER_SIZE; ii++) {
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

**A.（5 分）** 假设处理器缓存可轻松容纳 `FILTER_SIZE * WIDTH` 个图像元素，从而每次 `convolve` 对输入数组的每个元素仅从主存加载一次。求该程序的算术强度，单位为**“数学运算次数 / 内存传输元素个数”**。

为利用生产者-消费者局部性将算术强度翻倍，现改写为按 `CHUNK_SIZE` $\times$ `CHUNK_SIZE` 的 2D 输出分块一次性融合执行两趟卷积：

```cpp
for (int j=0; j<HEIGHT; j+=CHUNK_SIZE) {
    for (int i=0; i<WIDTH; i+=CHUNK_SIZE) {
        float temp[..][..]; // size computed in Part B
        // compute required elements of temp here (via convolution on region of input)
        // temp[0][0] .. temp[FILTER_SIZE-1][FILTER_SIZE-1] needed for top-left output pixel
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

**B.（8 分）** 给出局部数组 `temp` 所需分配的**元素总数表达式**（用 `CHUNK_SIZE` 与 `FILTER_SIZE` 表示）。

**C.（7 分）** 假设 `CHUNK_SIZE = 8`、`FILTER_SIZE = 5`，给出上述分块融合代码在每个输出像素上执行的**总数学运算次数表达式**（不必化简为小数，也可同时算出数值）。

**D.（10 分）** 如果 A 问中的原始程序在该 `FILTER_SIZE` 下已经是**计算受限（Compute-bound）**的，上述 2D 分块融合变换会提升还是降低性能？为什么？

**E.（5 分）** 在能耗受限（Energy-constrained）的计算场景中，即使上述分块变换未必显著提升执行速度，为何仍然是有价值的优化？

---

### Problem 3：为 Softmax 设计专用硬件（计完成度，30 分）

下面分析 Softmax 中的指数运算（`EXP`）与行求和（`RowSum`）在 AI 加速器上的性能表现：

![书面作业 3 Problem 3 官方原图：AI 加速器上 $N \times N$ 矩阵的 Softmax 指数与行求和（$\text{Exp}(S) \to S' \to \text{RowSum}(S')$）数据流图与初始加速器代码](/assets/images/written_s09.png)

```cpp
auto A = IO_REGION("A", (N, N), float);
auto B = O_REGION("B", (N), float);
auto a_tile_shape = std::vector<float>({1, N}); // one row of the matrix

for (i = 0; i < N; i++) {
    auto a_tile   = LOAD_TILE(A, i, a_tile_shape); // dense load of a_tile from A
    auto out      = EXP(a_tile);                   // EXP calculates exp(i,j) for the tile
    auto out_tile = BUFFER(out);
    STORE_TILE(A, i, out_tile);                    // dense store of out_tile to A
}

auto out_sum(N); // length N vector
for (i = 0; i < N; i++) {
    auto a_tile     = LOAD_TILE(A, i, a_tile_shape); // dense load of a_tile from A
    auto out_sum[i] = row_sum(a_tile);               // calculate rowsum for the tile
}
auto out_tile = BUFFER(out_sum); // just a wrapper, no cost
STORE_TILE(B, out_tile);         // dense store of out_tile to B
```

**A.（6 分）** 求第一个 `EXP` 循环的浮点算术强度（FLOPs/byte），假设 `EXP` 对 Tile 中每个元素计为 **10 FLOPs**。

**B.（6 分）** 给定芯片内存带宽 **10 MB/s**、峰值算力 **10 MFLOPS**，$N = 1000$（忽略最后写回 `B` 的开销，`EXP` 计 10 FLOPs/元素，`row_sum` 计 1 FLOP/元素），整段代码的执行时间是多少秒？请展示计算过程。

**C.（6 分）** 不使用 Meta-Pipelining 原语（仅用普通 `for` 循环），请给出改进后的代码以提升性能（提示：算术强度）。

**D.（6 分）** 在与 B 问相同的芯片与参数下，计算 C 问改进代码的执行时间（秒）。

**E.（6 分）** 进一步使用 **Meta-Pipelining（`METAPIPE`）** 优化代码并写出改进后的伪代码。

**F.（6 分）** 在与 B 问相同的芯片与参数下，计算 E 问采用 Meta-Pipelining 后的执行时间（秒）。

---

### Problem 4：一段有趣的 CUDA 程序（计正确性，30 分）

> 注：书面作业 3 Problem 4（`sortOfExp` CUDA Kernel，含 A/B/C 三问）与书面作业 2 Problem 6 完全一致，题目与完整分步推导详见本页上方 WA2 Problem 6 及精学版对应折叠模块。

---

### Problem 5：数据并行网格求解器与可重构数据流架构（计完成度，18 分）

考虑 Lecture 4 中的二维棋盘格（红黑交替，各占 $1/2$ 网格点）网格求解器的红点更新代码（忽略边界条件）：

```cpp
const int N;
float* A = allocate(N, N);
void simple_solve_red(float* A, int iter_max) {
    for (i=0; i < iter_max; i++) {
        for_all (red cells (i,j)) {
            A[i,j] = 0.2f * (A[i-1,j] + A[i,j-1] + A[i,j] + A[i+1,j] + A[i,j+1]);
        }
    }
}
```

**A.（6 分）** 求该网格求解器代码的算术强度（FLOPs/byte，假设 `i, j` 位于寄存器，仅计对数组 `A` 的内存读写）。

**B.（6 分）** 将其改写运行在类似 SambaNova SN40L 的可重构数据流架构（RDA）上，采用顺序 `LOOP`（每次处理 $NN \times N = 100 \times 1000$ 的 Tile）：

```cpp
auto A = IO_REGION("A", (N, N), float);
auto NN = 100;
auto a_tile_shape = std::vector<int64_t>({NN, N});
for (i = 0; i < iter_max; i++) {
    LOOP(N / NN, [&]() { // sequential loop
        auto a_tile   = LOAD_TILE(A, a_tile_shape);
        auto out      = STENCIL(a_tile);
        auto out_tile = BUFFER(out);
        STORE_TILE(A, out_tile);
    });
}
```

芯片带宽 **4 MB/s**、峰值算力 **1 MFLOPS**，$N = 1000$。执行一次外层 `i` 循环（含 10 次 `LOOP` 迭代）需要多少秒？

**C.（6 分）** 将上述 `LOOP` 替换为流水线执行的 `METAPIPE(N / NN, ...)`，在相同芯片与参数下，执行一次外层 `i` 循环需要多少秒？简述推导过程。

---

### Practice Problem 1：数据并行思维练习——最大分段长度（`largest_segment_size`）

现提供 CUDA 风格的批量启动语法 `my_function<<<N>>>(...)`（每个实例内置编号 `id`）及加法前缀和 `exclusive_scan(N, in, out)`（例：`in = {1,2,3,4,5,6}` $\implies$ `out = {0,1,3,6,10,15}`）。请实现 `largest_segment_size(int N, int* flags)`，返回由首元素恒为 1 的分段起始标记数组 `flags` 所划分出的**最长分段长度**（例如 `flags = {1,0,0,0,1,0,1,0,1,1}` 的 5 个分段长度为 `{4,2,2,1,1}`，返回 `4`）。

```cpp
// 批量启动示例：
void foo(int* x) { printf("Instance %d : %d\n", id, x[id]); }
int A[] = {10, 20, 30};
foo<<<3>>>(A); // 输出 Instance 0 : 10 / Instance 1 : 20 / Instance 2 : 30
```

**A.** 利用批量启动函数与 `exclusive_scan` 实现 `segment_sizes`，算出段数 `num_segs` 及每段长度数组 `seg_sizes`（注意处理最后一段的边界情况；`seg_sizes` 已预分配长度 `N`）：

```cpp
// Example: N = 8, flags = {1, 0, 1, 0, 0, 0, 1, 0} --> num_segs = 3, sizes = {2, 4, 2}
void segment_sizes(int N, int* flags, int* num_segs, int* seg_sizes) {
    // TODO
}
```

**B.** 假设段数 `num_segs` 为 2 的幂，基于 `segment_sizes()` 实现 `largest_segment_size()`，要求最大化并行度并最小化总工作量，实现 $O(\lg(\text{num\_segs}))$ 的跨度（Span）：

```cpp
int largest_segment_size(int N, int* flags) {
    int num_segs;
    int seg_sizes[N];
    segment_sizes(N, flags, &num_segs, seg_sizes);
    // TODO
}
```

---

### Practice Problem 2：异步乱序消息乒乓（Async Message Ping Pong）

使用如下异步非阻塞消息 API（以及返回全局唯一随机整数的 `randomInt()`）：

```cpp
HANDLE asyncSend(int* ptr);
bool   testSendDone(HANDLE h);
HANDLE asyncRecv(int* ptr);
bool   testRecvDone(HANDLE h);
int    randomInt();
```

编写 `threadA()` 与 `threadB()`：Thread A 生成 `COUNT` 个随机整数异步发送给 Thread B；Thread B 全部接收后将其全部异步发回 Thread A；Thread A 确认收回全部相同数值后打印 `"DONE"`。要求在高延迟网络下实现**最大传输并行度**，且正确处理**网络乱序送达**（允许自旋轮询）：

```cpp
void threadA() {
    int outValues[COUNT];
    HANDLE sentHandles[COUNT];
    // initiate the initial sends
    for (int i=0; i<COUNT; i++) {
        outValues[i] = randomInt();
        sentHandles[i] = asyncSend(&outValues[i]);
    }
    // TODO
}

void threadB() {
    // TODO
}
```

---

### Practice Problem 3 & Practice Problem 4（综合回顾题）

> 注：原版 PDF 中 WA3 Practice Problem 3（PKPU2.0 GPU）与 WA2 Practice Problem 14 完全一致；WA3 Practice Problem 4（`cs149_math` 算子融合选型）与 WA2 Practice Problem 13 完全一致。

---

### Practice Problem 5：狗仔队异构多核相机（Paparazzi Camera）

设计一款异构多核实时“明星检测”相机芯片：每帧视频执行 1 次 `detect_face` 和 100 次 `match_face`（必须遍历全部 100 张数据库人脸），要求在调用 `process_video_frame` 后的 **500 ms 内**完成拍照决策。两类可选核心的资源开销与耗时如下表（系统带宽充足）：

```cpp
void process_video_frame(Image input_frame) {
    Image face_image = detect_face(input_frame);
    for (int i=0; i<100; i++)
        if (match_face(face_image, database_face[i]))
            take_high_res_photo();
}
```

| 核心类型 | 资源开销 | `detect_face` 耗时（ms） | `match_face` 耗时（ms） |
| :--- | :---: | :---: | :---: |
| **C1（固定功能硬件单元）** | 1 | 100 | N/A |
| **C2（通用可编程核心）** | 1 | 400 | 20 |

**A.** 假设每 500 ms 到达一帧视频。如果**仅使用 C2 核心**，最少需要多少个 C2 核心才能满足 500 ms 的实时要求？

**B.** 团队用大量 C2 核心实现了 $5.9\times$ 加速，并按 Amdahl 定律认为上限是 $2400/400 = 6\times$；老板却要求 **$10\times$ 加速**。你该如何向团队说明该目标在考虑表中全部选项时是合理的？（提示：团队的 Amdahl 定律假设错在哪里？）

**C.** 若同时允许使用 C1 和 C2 核心，为最小化总资源消耗并满足 A 问的 500 ms 要求，应各选多少个 C1 和 C2 核心？相比 A 问节省了多少资源？

**D.** 客户愿将延迟约束放宽至 **1500 ms** 以换取更高能效。已知主要功耗来自从内存加载数据库人脸，芯片缓存最多可同时容纳 **4 张**数据库人脸（沿用 C 问或 A 问的硬件）。请说明如何修改伪代码使相机的能效近似**翻倍**同时仍满足 1500 ms 延迟要求。
