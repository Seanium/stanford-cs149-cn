本实验是 Stanford CS149（并行计算）的第一个编程与性能分析实验（**Assignment 1: Performance Analysis on a Quad-Core CPU**，总分 100 分 + 6 分附加题）。实验围绕现代多核 CPU 上的两种核心并行执行机制展开，包含 6 个由浅入深的实验程序（`prog1`–`prog6`）：多线程分形计算、SIMD 向量内建指令编程、ISPC SPMD 与 Task 并行、`sqrt` 向量发散极值分析、`saxpy` 内存带宽瓶颈剖析，以及 `K-Means` 性能热点定位与优化。

## 实验概述与硬件环境配置

### 实验目标

本实验旨在帮助学习者深入理解现代多核 CPU 中存在的两种主要并行执行形式：

1. **单处理核心内的 SIMD（单指令多数据）向量执行**；
2. **跨多个处理核心的并行执行**（同时观察 Intel 超线程技术 Hyper-Threading 的实际影响）。

此外，本实验将系统训练并行程序的性能测量（profiling）与定量推理能力。本实验需要编写的代码量不大，但包含大量硬件级性能分析。

### 目标硬件与环境配置

Stanford 官方评分环境为 `myth` 集群节点（主机名 `myth[51-66].stanford.edu`）。每台 `myth` 机器配备一颗 **4 核 4.2 GHz Intel Core i7-7700K（Kaby Lake 微架构）处理器**（支持动态睿频加速至 4.5 GHz）：

- **多核与超线程**：4 个物理核心，每个核心支持 **2 个硬件线程**（Intel Hyper-Threading），全芯片共提供 **8 个逻辑硬件线程上下文**；
- **SIMD 向量单元**：每个核心支持 **AVX2（256-bit）** 向量指令集，可在单条指令内对 **8 个单精度浮点数（8-wide SIMD）** 同时执行相同运算；
- **缓存层级**：8 MB 共享 L3 缓存（详细架构参数可参考 Intel Core i7-7700K 官方规格及 WikiChip Kaby Lake 文档）。

> **提示**：若在个人机器（包括 Apple Silicon ARM Mac，参见仓库内 `README_aarch64.md`）上运行实验，需先自行安装 Intel SPMD Program Compiler（ISPC），并在报告中明确标注所用的硬件平台；提交评分数据须以 `myth` 节点实测结果为准。

#### 1. 安装 ISPC 编译器

在 Linux 环境（如 `myth` 节点）中，可直接下载官方预编译二进制包并配置 `PATH`：

```bash
wget https://github.com/ispc/ispc/releases/download/v1.28.1/ispc-v1.28.1-linux.tar.gz
tar -xvf ispc-v1.28.1-linux.tar.gz
export PATH=$PATH:${HOME}/Downloads/ispc-v1.28.1-linux/bin
```

可将上述 `export` 语句写入 `~/.bashrc` 以永久生效（若使用 `csh` 则改用 `setenv`）。

#### 2. 获取实验框架代码

```bash
git clone https://github.com/stanford-cs149/asst1.git
```

### 公共基础模块（`common/`）

所有 6 个子程序共用高精度单调计时器 `common/CycleTimer.h` 以及用于分形可视化的图像输出模块 `common/ppm.cpp`。

#### `common/CycleTimer.h`

```cpp
#ifndef SYRAH_CYCLE_TIMER_H_
#define SYRAH_CYCLE_TIMER_H_

#include <chrono>
#include <cstdint>

class CycleTimer {
 public:
  using SysClock = std::uint64_t;
  using Clock = std::chrono::steady_clock;
  using Seconds = std::chrono::duration<double>;

  // Returns seconds elapsed since the first call, using a monotonic clock.
  // Thread-safe since C++11 (static local initialization is thread-safe).
  static inline double currentSeconds() {
    static const Clock::time_point t0 = Clock::now();
    return Seconds{Clock::now() - t0}.count();
  }

  // Utility class: no instances.
  CycleTimer() = delete;
  ~CycleTimer() = delete;
  CycleTimer(const CycleTimer&) = delete;
  CycleTimer& operator=(const CycleTimer&) = delete;
};

#endif  // SYRAH_CYCLE_TIMER_H_
```

#### `common/ppm.cpp`

```cpp
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <algorithm>

void
writePPMImage(int* data, int width, int height, const char *filename, int maxIterations)
{
    FILE *fp = fopen(filename, "wb");

    // write ppm header
    fprintf(fp, "P6\n");
    fprintf(fp, "%d %d\n", width, height);
    fprintf(fp, "255\n");

    for (int i = 0; i < width*height; ++i) {

        // Clamp iteration count for this pixel, then scale the value
        // to 0-1 range.  Raise resulting value to a power (<1) to
        // increase brightness of low iteration count
        // pixels. a.k.a. Make things look cooler.

        float mapped = pow( std::min(static_cast<float>(maxIterations),
                                     static_cast<float>(data[i])) / 256.f, .5f);

        // convert back into 0-255 range, 8-bit channels
        unsigned char result = static_cast<unsigned char>(255.f * mapped);
        for (int j = 0; j < 3; ++j)
            fputc(result, fp);
    }
    fclose(fp);
    printf("Wrote image file %s\n", filename);
}
```

---

## Program 1：基于线程的并行分形生成（20 分）

进入 `prog1_mandelbrot_threads/` 目录，执行 `make` 编译并运行 `./mandelbrot`。程序会生成 `mandelbrot-serial.ppm`，展示著名的复平面分形——**Mandelbrot 集**（Mandelbrot set）。在远程服务器上可通过 SSH X11 转发（`ssh -Y`，macOS 使用 XQuartz，Windows 使用 VcXsrv）并运行 `display` 命令查看 `.ppm` 图像。

图像中的每个像素对应复平面上的一个复数点 $c = c_{\text{re}} + i c_{\text{im}}$，像素亮度与判定该点是否逃逸出 Mandelbrot 集所需的迭代次数（即计算开销）成正比：越亮的区域计算量越大，纯白区域代表达到最大迭代次数（256 次）。通过命令行参数 `--view 2` 可切换至视角 2（View 2）。

![Mandelbrot 集的两个视角可视化（左：View 1，右：View 2）：像素亮度正比于判定该复数点是否属于 Mandelbrot 集的迭代计算开销，可通过 --view 2 切换视角](/assets/images/asst1_mandelbrot_viz.jpg)

本程序要求使用 C++11 `std::thread` 并行化图像生成。框架代码在 `mandelbrotThread.cpp` 的 `mandelbrotThread()` 中已创建了工作线程并通过 `join()` 等待其结束，但线程入口函数 `workerThreadStart()` 目前仅打印一条消息而未执行任何计算。你需要完善 `workerThreadStart()` 的实现（无需使用其他 `std::thread` 同步原语）。

### 实验任务要求

1. **双线程空间划分**：修改框架代码，使用两个线程并行计算 Mandelbrot 图像——线程 0 负责图像上半部分，线程 1 负责图像下半部分。这种将图像不同空间区域分配给不同处理器的划分方式称为**空间分解（spatial decomposition）**。
2. **2–8 线程扩展与加速比曲线**：将代码扩展为支持 2、3、4、5、6、7、8 个线程，按连续图像块（blocks）分配工作。注意处理器虽仅有 4 个物理核心，但每核支持 2 个超线程，因此可在硬件执行上下文上交错执行多达 8 个线程。在报告中绘制 **View 1 相对于串行基准实现的加速比（Speedup）随线程数变化的曲线图**。加速比是否随线程数线性增长？提出你的假设来解释原因（可同时绘制 View 2 的曲线辅助分析；提示：仔细观察 **3 线程** 数据点）。
3. **单线程耗时测量验证**：在 `workerThreadStart()` 的开头与结尾插入 `CycleTimer::currentSeconds()` 计时代码，分别测量每个线程完成自身工作所需的耗时。你的实测数据如何证实（或推翻）你在第 2 步提出的假设？
4. **改进任务映射以达到 7–8× 加速比**：修改任务到线程的映射策略，使程序在 **View 1 与 View 2 两个视角下均达到约 7–8× 的加速比**（超过 7× 即可）。约束如下：
   - **禁止使用任何线程间同步机制**（无锁、无原子操作、无动态任务队列）；
   - 必须采用适用于任意线程数的统一策略，**禁止针对特定线程数或特定视角硬编码划分方案**（提示：存在一种极其简洁的静态分配方式，无需任何线程间通信或同步即可达成目标）。
   在报告中说明你的并行化策略，并汇报最终 8 线程实测加速比。
5. **16 线程超额订阅分析**：使用改进后的代码运行 16 个线程。性能是否相比 8 线程有明显提升？为什么？

### 官方框架代码（`prog1_mandelbrot_threads/`）

#### `prog1_mandelbrot_threads/mandelbrotSerial.cpp`

```cpp
static inline int mandel(float c_re, float c_im, int count)
{
    float z_re = c_re, z_im = c_im;
    int i;
    for (i = 0; i < count; ++i) {

        if (z_re * z_re + z_im * z_im > 4.f)
            break;

        float new_re = z_re*z_re - z_im*z_im;
        float new_im = 2.f * z_re * z_im;
        z_re = c_re + new_re;
        z_im = c_im + new_im;
    }

    return i;
}

//
// MandelbrotSerial --
//
// Compute an image visualizing the mandelbrot set.  The resulting
// array contains the number of iterations required before the complex
// number corresponding to a pixel could be rejected from the set.
//
// * x0, y0, x1, y1 describe the complex coordinates mapping
//   into the image viewport.
// * width, height describe the size of the output image
// * startRow, totalRows describe how much of the image to compute
void mandelbrotSerial(
    float x0, float y0, float x1, float y1,
    int width, int height,
    int startRow, int totalRows,
    int maxIterations,
    int output[])
{
    float dx = (x1 - x0) / width;
    float dy = (y1 - y0) / height;

    int endRow = startRow + totalRows;

    for (int j = startRow; j < endRow; j++) {
        for (int i = 0; i < width; ++i) {
            float x = x0 + i * dx;
            float y = y0 + j * dy;

            int index = (j * width + i);
            output[index] = mandel(x, y, maxIterations);
        }
    }
}
```

#### `prog1_mandelbrot_threads/mandelbrotThread.cpp`

```cpp
#include <stdio.h>
#include <thread>

#include "CycleTimer.h"

typedef struct {
    float x0, x1;
    float y0, y1;
    unsigned int width;
    unsigned int height;
    int maxIterations;
    int* output;
    int threadId;
    int numThreads;
} WorkerArgs;


extern void mandelbrotSerial(
    float x0, float y0, float x1, float y1,
    int width, int height,
    int startRow, int numRows,
    int maxIterations,
    int output[]);


//
// workerThreadStart --
//
// Thread entrypoint.
void workerThreadStart(WorkerArgs * const args) {

    // TODO FOR CS149 STUDENTS: Implement the body of the worker
    // thread here. Each thread should make a call to mandelbrotSerial()
    // to compute a part of the output image.  For example, in a
    // program that uses two threads, thread 0 could compute the top
    // half of the image and thread 1 could compute the bottom half.

    printf("Hello world from thread %d\n", args->threadId);
}

//
// MandelbrotThread --
//
// Multi-threaded implementation of mandelbrot set image generation.
// Threads of execution are created by spawning std::threads.
void mandelbrotThread(
    int numThreads,
    float x0, float y0, float x1, float y1,
    int width, int height,
    int maxIterations, int output[])
{
    static constexpr int MAX_THREADS = 32;

    if (numThreads > MAX_THREADS)
    {
        fprintf(stderr, "Error: Max allowed threads is %d\n", MAX_THREADS);
        exit(1);
    }

    // Creates thread objects that do not yet represent a thread.
    std::thread workers[MAX_THREADS];
    WorkerArgs args[MAX_THREADS];

    for (int i=0; i<numThreads; i++) {

        // TODO FOR CS149 STUDENTS: You may or may not wish to modify
        // the per-thread arguments here.  The code below copies the
        // same arguments for each thread
        args[i].x0 = x0;
        args[i].y0 = y0;
        args[i].x1 = x1;
        args[i].y1 = y1;
        args[i].width = width;
        args[i].height = height;
        args[i].maxIterations = maxIterations;
        args[i].numThreads = numThreads;
        args[i].output = output;

        args[i].threadId = i;
    }

    // Spawn the worker threads.  Note that only numThreads-1 std::threads
    // are created and the main application thread is used as a worker
    // as well.
    for (int i=1; i<numThreads; i++) {
        workers[i] = std::thread(workerThreadStart, &args[i]);
    }

    workerThreadStart(&args[0]);

    // join worker threads
    for (int i=1; i<numThreads; i++) {
        workers[i].join();
    }
}
```

#### `prog1_mandelbrot_threads/main.cpp`

```cpp
#include <stdio.h>
#include <algorithm>
#include <getopt.h>

#include "CycleTimer.h"

extern void mandelbrotSerial(
    float x0, float y0, float x1, float y1,
    int width, int height,
    int startRow, int numRows,
    int maxIterations,
    int output[]);

extern void mandelbrotThread(
    int numThreads,
    float x0, float y0, float x1, float y1,
    int width, int height,
    int maxIterations,
    int output[]);

extern void writePPMImage(
    int* data,
    int width, int height,
    const char *filename,
    int maxIterations);

void
scaleAndShift(float& x0, float& x1, float& y0, float& y1,
              float scale,
              float shiftX, float shiftY)
{
    x0 *= scale;
    x1 *= scale;
    y0 *= scale;
    y1 *= scale;
    x0 += shiftX;
    x1 += shiftX;
    y0 += shiftY;
    y1 += shiftY;
}

void usage(const char* progname) {
    printf("Usage: %s [options]\n", progname);
    printf("Program Options:\n");
    printf("  -t  --threads <N>  Use N threads\n");
    printf("  -v  --view <INT>   Use specified view settings\n");
    printf("  -?  --help         This message\n");
}

bool verifyResult (int *gold, int *result, int width, int height) {
    int i, j;

    for (i = 0; i < height; i++) {
        for (j = 0; j < width; j++) {
            if (gold[i * width + j] != result[i * width + j]) {
                printf ("Mismatch : [%d][%d], Expected : %d, Actual : %d\n",
                            i, j, gold[i * width + j], result[i * width + j]);
                return 0;
            }
        }
    }

    return 1;
}

int main(int argc, char** argv) {

    const unsigned int width = 1600;
    const unsigned int height = 1200;
    const int maxIterations = 256;
    int numThreads = 2;

    float x0 = -2;
    float x1 = 1;
    float y0 = -1;
    float y1 = 1;

    // parse commandline options ////////////////////////////////////////////
    int opt;
    static struct option long_options[] = {
        {"threads", 1, 0, 't'},
        {"view", 1, 0, 'v'},
        {"help", 0, 0, '?'},
        {0 ,0, 0, 0}
    };

    while ((opt = getopt_long(argc, argv, "t:v:?", long_options, NULL)) != EOF) {
        switch (opt) {
        case 't':
        {
            numThreads = atoi(optarg);
            break;
        }
        case 'v':
        {
            int viewIndex = atoi(optarg);
            // change view settings
            if (viewIndex == 2) {
                float scaleValue = .015f;
                float shiftX = -.986f;
                float shiftY = .30f;
                scaleAndShift(x0, x1, y0, y1, scaleValue, shiftX, shiftY);
            } else if (viewIndex > 1) {
                fprintf(stderr, "Invalid view index\n");
                return 1;
            }
            break;
        }
        case '?':
        default:
            usage(argv[0]);
            return 1;
        }
    }
    // end parsing of commandline options

    int* output_serial = new int[width*height];
    int* output_thread = new int[width*height];

    //
    // Run the serial implementation.  Run the code five times and
    // take the minimum to get a good estimate.
    //
    double minSerial = 1e30;
    for (int i = 0; i < 5; ++i) {
        memset(output_serial, 0, width * height * sizeof(int));
        double startTime = CycleTimer::currentSeconds();
        mandelbrotSerial(x0, y0, x1, y1, width, height, 0, height, maxIterations, output_serial);
        double endTime = CycleTimer::currentSeconds();
        minSerial = std::min(minSerial, endTime - startTime);
    }

    printf("[mandelbrot serial]:\t\t[%.3f] ms\n", minSerial * 1000);
    writePPMImage(output_serial, width, height, "mandelbrot-serial.ppm", maxIterations);

    //
    // Run the threaded version
    //
    double minThread = 1e30;
    for (int i = 0; i < 5; ++i) {
        memset(output_thread, 0, width * height * sizeof(int));
        double startTime = CycleTimer::currentSeconds();
        mandelbrotThread(numThreads, x0, y0, x1, y1, width, height, maxIterations, output_thread);
        double endTime = CycleTimer::currentSeconds();
        minThread = std::min(minThread, endTime - startTime);
    }

    printf("[mandelbrot thread]:\t\t[%.3f] ms\n", minThread * 1000);
    writePPMImage(output_thread, width, height, "mandelbrot-thread.ppm", maxIterations);

    if (! verifyResult (output_serial, output_thread, width, height)) {
        printf ("Error : Output from threads does not match serial output\n");

        delete[] output_serial;
        delete[] output_thread;

        return 1;
    }

    // compute speedup
    printf("\t\t\t\t(%.2fx speedup from %d threads)\n", minSerial/minThread, numThreads);

    delete[] output_serial;
    delete[] output_thread;

    return 0;
}
```

---

## Program 2：使用 SIMD 向量内建指令进行代码向量化（20 分 + 1 分附加题）

阅读 `prog2_vecintrin/main.cpp` 中的 `clampedExpSerial` 函数。该函数对输入数组的每个元素计算 $\text{values}[i]^{\text{exponents}[i]}$，并将结果上限截断（clamp）在 `9.999999f`。本程序的任务是将该函数向量化，使其运行在支持 SIMD 向量指令的机器模型上。

为了降低初学门槛并便于观察每条向量指令的通道利用率，本实验不直接要求编写底层 x86 SSE/AVX2 内建函数，而是使用 CS149 提供的**模拟向量内建指令库** `CS149intrin.h`（CS149 "fake vector intrinsics"）。该库模拟了向量寄存器、掩码寄存器（mask register）与谓词化向量指令，并内置指令与通道日志统计器（`CS149Logger`）。`main.cpp` 中已给出 `absVector()` 作为使用示例——**注意该示例并不适用于所有输入**（请自行找出其缺陷）。

### 实现提示

- **掩码语义**：每条向量指令都接受一个掩码参数 `mask`。掩码中为 `0`（`false`）的通道（lane）被屏蔽，该通道上的目标寄存器或内存值**保持原值不变**；若未显式传入掩码，则等价于传入全 `1` 掩码。你的实现需要维护多个掩码寄存器并结合掩码逻辑运算。
- **循环终止判断**：`_cs149_cntbits(mask)` 可统计掩码中 `1` 的个数，非常适用于向量化 `while` 循环的退出判定。
- **非整除尾部边界**：考虑当数组长度 $N$ 不能被向量宽度 `VECTOR_WIDTH` 整除时的越界问题。务必使用 `./myexp -s 3` 进行测试（提示：善用 `_cs149_init_ones(first)`）。
- **调试日志**：运行 `./myexp -l` 可在末尾打印完整的向量指令执行轨迹及每条指令各通道的活跃状态（`*` 表示活跃，`_` 表示屏蔽）。可调用 `addUserLog()` 插入自定义调试标记。

程序会自动校验 `output` 与参考答案 `gold`（允许误差 `1e-5`），并输出向量单元统计信息：

- **Total Vector Instructions**：总向量指令数（可假设每条模拟向量指令耗时 1 个周期，作为衡量实现性能的核心指标）；
- **Vector Utilization**：向量通道利用率，即所有指令中活跃通道数占总通道数的百分比。

### 实验任务要求

1. **实现 `clampedExpVector()`**：编写 `clampedExpSerial` 的向量化版本。你的实现必须对**任意组合的输入长度 $N$ 和向量宽度 `VECTOR_WIDTH`** 均正确工作（包括 $N \bmod \text{VECTOR\_WIDTH} \ne 0$）。
2. **向量宽度扫描与利用率分析**：修改 `CS149intrin.h` 中的 `#define VECTOR_WIDTH`（依次取 `2, 4, 8, 16`），重新编译并运行 `./myexp -s 10000`，记录对应的 Vector Utilization。随着 `VECTOR_WIDTH` 增大，向量利用率是上升、下降还是保持不变？请解释根本原因。
3. **附加题（1 分）：实现 `arraySumVector()`**：编写 `arraySumSerial` 的向量化版本。可假设 `VECTOR_WIDTH` 为 2 的幂且能整除数组长度 $N$。串行实现的时间复杂度为 $O(N)$，你的向量化实现应达到 $O(N / W + W)$ 乃至 $O(N / W + \log_2 W)$ 的指令复杂度（提示：使用 `_cs149_hadd_float` 与 `_cs149_interleave_float`）。

### 官方框架代码（`prog2_vecintrin/`）

#### `prog2_vecintrin/CS149intrin.h`

```cpp
// Define vector unit width here
#define VECTOR_WIDTH 4

#ifndef CS149INTRIN_H_
#define CS149INTRIN_H_

#include <cstdlib>
#include <cmath>
#include "logger.h"

//*******************
//* Type Definition *
//*******************

extern Logger CS149Logger;

template <typename T>
struct __cs149_vec {
  T value[VECTOR_WIDTH];
};

// Declare a mask with __cs149_mask
struct __cs149_mask : __cs149_vec<bool> {};

// Declare a floating point vector register with __cs149_vec_float
#define __cs149_vec_float __cs149_vec<float>

// Declare an integer vector register with __cs149_vec_int
#define __cs149_vec_int   __cs149_vec<int>

//***********************
//* Function Definition *
//***********************

// Return a mask initialized to 1 in the first N lanes and 0 in the others
__cs149_mask _cs149_init_ones(int first = VECTOR_WIDTH);

// Return the inverse of maska
__cs149_mask _cs149_mask_not(__cs149_mask &maska);

// Return (maska | maskb)
__cs149_mask _cs149_mask_or(__cs149_mask &maska, __cs149_mask &maskb);

// Return (maska & maskb)
__cs149_mask _cs149_mask_and(__cs149_mask &maska, __cs149_mask &maskb);

// Count the number of 1s in maska
int _cs149_cntbits(__cs149_mask &maska);

// Set register to value if vector lane is active
//  otherwise keep the old value
void _cs149_vset_float(__cs149_vec_float &vecResult, float value, __cs149_mask &mask);
void _cs149_vset_int(__cs149_vec_int &vecResult, int value, __cs149_mask &mask);
// For user's convenience, returns a vector register with all lanes initialized to value
__cs149_vec_float _cs149_vset_float(float value);
__cs149_vec_int _cs149_vset_int(int value);

// Copy values from vector register src to vector register dest if vector lane active
// otherwise keep the old value
void _cs149_vmove_float(__cs149_vec_float &dest, __cs149_vec_float &src, __cs149_mask &mask);
void _cs149_vmove_int(__cs149_vec_int &dest, __cs149_vec_int &src, __cs149_mask &mask);

// Load values from array src to vector register dest if vector lane active
//  otherwise keep the old value
void _cs149_vload_float(__cs149_vec_float &dest, float* src, __cs149_mask &mask);
void _cs149_vload_int(__cs149_vec_int &dest, int* src, __cs149_mask &mask);

// Store values from vector register src to array dest if vector lane active
//  otherwise keep the old value
void _cs149_vstore_float(float* dest, __cs149_vec_float &src, __cs149_mask &mask);
void _cs149_vstore_int(int* dest, __cs149_vec_int &src, __cs149_mask &mask);

// Return calculation of (veca + vecb) if vector lane active
//  otherwise keep the old value
void _cs149_vadd_float(__cs149_vec_float &vecResult, __cs149_vec_float &veca, __cs149_vec_float &vecb, __cs149_mask &mask);
void _cs149_vadd_int(__cs149_vec_int &vecResult, __cs149_vec_int &veca, __cs149_vec_int &vecb, __cs149_mask &mask);

// Return calculation of (veca - vecb) if vector lane active
//  otherwise keep the old value
void _cs149_vsub_float(__cs149_vec_float &vecResult, __cs149_vec_float &veca, __cs149_vec_float &vecb, __cs149_mask &mask);
void _cs149_vsub_int(__cs149_vec_int &vecResult, __cs149_vec_int &veca, __cs149_vec_int &vecb, __cs149_mask &mask);

// Return calculation of (veca * vecb) if vector lane active
//  otherwise keep the old value
void _cs149_vmult_float(__cs149_vec_float &vecResult, __cs149_vec_float &veca, __cs149_vec_float &vecb, __cs149_mask &mask);
void _cs149_vmult_int(__cs149_vec_int &vecResult, __cs149_vec_int &veca, __cs149_vec_int &vecb, __cs149_mask &mask);

// Return calculation of (veca / vecb) if vector lane active
//  otherwise keep the old value
void _cs149_vdiv_float(__cs149_vec_float &vecResult, __cs149_vec_float &veca, __cs149_vec_float &vecb, __cs149_mask &mask);
void _cs149_vdiv_int(__cs149_vec_int &vecResult, __cs149_vec_int &veca, __cs149_vec_int &vecb, __cs149_mask &mask);

// Return calculation of absolute value abs(veca) if vector lane active
//  otherwise keep the old value
void _cs149_vabs_float(__cs149_vec_float &vecResult, __cs149_vec_float &veca, __cs149_mask &mask);
void _cs149_vabs_int(__cs149_vec_int &vecResult, __cs149_vec_int &veca, __cs149_mask &mask);

// Return a mask of (veca > vecb) if vector lane active
//  otherwise keep the old value
void _cs149_vgt_float(__cs149_mask &vecResult, __cs149_vec_float &veca, __cs149_vec_float &vecb, __cs149_mask &mask);
void _cs149_vgt_int(__cs149_mask &vecResult, __cs149_vec_int &veca, __cs149_vec_int &vecb, __cs149_mask &mask);

// Return a mask of (veca < vecb) if vector lane active
//  otherwise keep the old value
void _cs149_vlt_float(__cs149_mask &vecResult, __cs149_vec_float &veca, __cs149_vec_float &vecb, __cs149_mask &mask);
void _cs149_vlt_int(__cs149_mask &vecResult, __cs149_vec_int &veca, __cs149_vec_int &vecb, __cs149_mask &mask);

// Return a mask of (veca == vecb) if vector lane active
//  otherwise keep the old value
void _cs149_veq_float(__cs149_mask &vecResult, __cs149_vec_float &veca, __cs149_vec_float &vecb, __cs149_mask &mask);
void _cs149_veq_int(__cs149_mask &vecResult, __cs149_vec_int &veca, __cs149_vec_int &vecb, __cs149_mask &mask);

// Adds up adjacent pairs of elements, so
//  [0 1 2 3] -> [0+1 0+1 2+3 2+3]
void _cs149_hadd_float(__cs149_vec_float &vecResult, __cs149_vec_float &vec);

// Performs an even-odd interleaving where all even-indexed elements move to front half
//  of the array and odd-indexed to the back half, so
//  [0 1 2 3 4 5 6 7] -> [0 2 4 6 1 3 5 7]
void _cs149_interleave_float(__cs149_vec_float &vecResult, __cs149_vec_float &vec);

// Add a customized log to help debugging
void addUserLog(const char * logStr);

#endif
```

#### `prog2_vecintrin/CS149intrin.cpp`（核心模拟实现节选）

```cpp
// 掩码生成、比较与水平归约的核心实现（其余算术指令均遵循 mask.value[i] ? op : old 语义）
__cs149_mask _cs149_init_ones(int first) {
  __cs149_mask mask;
  for (int i=0; i<VECTOR_WIDTH; i++) {
    mask.value[i] = (i<first) ? true : false;
  }
  return mask;
}

template <typename T>
void _cs149_vgt(__cs149_mask &maskResult, __cs149_vec<T> &veca, __cs149_vec<T> &vecb, __cs149_mask &mask) {
  for (int i=0; i<VECTOR_WIDTH; i++) {
    maskResult.value[i] = mask.value[i] ? (veca.value[i] > vecb.value[i]) : maskResult.value[i];
  }
  CS149Logger.addLog("vgt", mask, VECTOR_WIDTH);
}

template <typename T>
void _cs149_hadd(__cs149_vec<T> &vecResult, __cs149_vec<T> &vec) {
  for (int i=0; i<VECTOR_WIDTH/2; i++) {
    T result = vec.value[2*i] + vec.value[2*i+1];
    vecResult.value[2 * i] = result;
    vecResult.value[2 * i + 1] = result;
  }
}

template <typename T>
void _cs149_interleave(__cs149_vec<T> &vecResult, __cs149_vec<T> &vec) {
  for (int i=0; i<VECTOR_WIDTH; i++) {
    int index = i < VECTOR_WIDTH/2 ? (2 * i) : (2 * (i - VECTOR_WIDTH/2) + 1);
    vecResult.value[i] = vec.value[index];
  }
}
```

#### `prog2_vecintrin/logger.h` 与 `logger.cpp`

```cpp
// logger.cpp 核心统计逻辑
void Logger::addLog(const char * instruction, __cs149_mask mask, int N) {
  Log newLog;
  strcpy(newLog.instruction, instruction);
  newLog.mask = 0;
  for (int i=0; i<N; i++) {
    if (mask.value[i]) {
      newLog.mask |= (((unsigned long long)1)<<i);
      stats.utilized_lane++;
    }
  }
  stats.total_lane += N;
  stats.total_instructions += (N>0);
  log.push_back(newLog);
}
```

#### `prog2_vecintrin/main.cpp`

```cpp
#include <stdio.h>
#include <algorithm>
#include <getopt.h>
#include <math.h>
#include "CS149intrin.h"
#include "logger.h"
using namespace std;

#define EXP_MAX 10

Logger CS149Logger;

void usage(const char* progname);
void initValue(float* values, int* exponents, float* output, float* gold, unsigned int N);
void absSerial(float* values, float* output, int N);
void absVector(float* values, float* output, int N);
void clampedExpSerial(float* values, int* exponents, float* output, int N);
void clampedExpVector(float* values, int* exponents, float* output, int N);
float arraySumSerial(float* values, int N);
float arraySumVector(float* values, int N);
bool verifyResult(float* values, int* exponents, float* output, float* gold, int N);

int main(int argc, char * argv[]) {
  int N = 16;
  bool printLog = false;

  // parse commandline options ////////////////////////////////////////////
  int opt;
  static struct option long_options[] = {
    {"size", 1, 0, 's'},
    {"log", 0, 0, 'l'},
    {"help", 0, 0, '?'},
    {0 ,0, 0, 0}
  };

  while ((opt = getopt_long(argc, argv, "s:l?", long_options, NULL)) != EOF) {
    switch (opt) {
      case 's':
        N = atoi(optarg);
        if (N <= 0) {
          printf("Error: Workload size is set to %d (<0).\n", N);
          return -1;
        }
        break;
      case 'l':
        printLog = true;
        break;
      case '?':
      default:
        usage(argv[0]);
        return 1;
    }
  }

  float* values = new float[N+VECTOR_WIDTH];
  int* exponents = new int[N+VECTOR_WIDTH];
  float* output = new float[N+VECTOR_WIDTH];
  float* gold = new float[N+VECTOR_WIDTH];
  initValue(values, exponents, output, gold, N);

  clampedExpSerial(values, exponents, gold, N);
  clampedExpVector(values, exponents, output, N);

  printf("\e[1;31mCLAMPED EXPONENT\e[0m (required) \n");
  bool clampedCorrect = verifyResult(values, exponents, output, gold, N);
  if (printLog) CS149Logger.printLog();
  CS149Logger.printStats();

  printf("************************ Result Verification *************************\n");
  if (!clampedCorrect) {
    printf("@@@ Failed!!!\n");
  } else {
    printf("Passed!!!\n");
  }

  printf("\n\e[1;31mARRAY SUM\e[0m (bonus) \n");
  if (N % VECTOR_WIDTH == 0) {
    float sumGold = arraySumSerial(values, N);
    float sumOutput = arraySumVector(values, N);
    float epsilon = 0.1;
    bool sumCorrect = abs(sumGold - sumOutput) < epsilon * 2;
    if (!sumCorrect) {
      printf("Expected %f, got %f\n.", sumGold, sumOutput);
      printf("@@@ Failed!!!\n");
    } else {
      printf("Passed!!!\n");
    }
  } else {
    printf("Must have N %% VECTOR_WIDTH == 0 for this problem (VECTOR_WIDTH is %d)\n", VECTOR_WIDTH);
  }

  delete [] values;
  delete [] exponents;
  delete [] output;
  delete [] gold;

  return 0;
}

// implementation of absSerial() above, but it is vectorized using CS149 intrinsics
void absVector(float* values, float* output, int N) {
  __cs149_vec_float x;
  __cs149_vec_float result;
  __cs149_vec_float zero = _cs149_vset_float(0.f);
  __cs149_mask maskAll, maskIsNegative, maskIsNotNegative;

  // Note: Take a careful look at this loop indexing.  This example
  // code is not guaranteed to work when (N % VECTOR_WIDTH) != 0.
  // Why is that the case?
  for (int i=0; i<N; i+=VECTOR_WIDTH) {

    // All ones
    maskAll = _cs149_init_ones();

    // All zeros
    maskIsNegative = _cs149_init_ones(0);

    // Load vector of values from contiguous memory addresses
    _cs149_vload_float(x, values+i, maskAll);               // x = values[i];

    // Set mask according to predicate
    _cs149_vlt_float(maskIsNegative, x, zero, maskAll);     // if (x < 0) {

    // Execute instruction using mask ("if" clause)
    _cs149_vsub_float(result, zero, x, maskIsNegative);      //   output[i] = -x;

    // Inverse maskIsNegative to generate "else" mask
    maskIsNotNegative = _cs149_mask_not(maskIsNegative);     // } else {

    // Execute instruction ("else" clause)
    _cs149_vload_float(result, values+i, maskIsNotNegative); //   output[i] = x; }

    // Write results back to memory
    _cs149_vstore_float(output+i, result, maskAll);
  }
}

// accepts an array of values and an array of exponents
//
// For each element, compute values[i]^exponents[i] and clamp value to
// 9.999999f.  Store result in output.
void clampedExpSerial(float* values, int* exponents, float* output, int N) {
  for (int i=0; i<N; i++) {
    float x = values[i];
    int y = exponents[i];
    if (y == 0) {
      output[i] = 1.f;
    } else {
      float result = x;
      int count = y - 1;
      while (count > 0) {
        result *= x;
        count--;
      }
      if (result > 9.999999f) {
        result = 9.999999f;
      }
      output[i] = result;
    }
  }
}

void clampedExpVector(float* values, int* exponents, float* output, int N) {
  //
  // CS149 STUDENTS TODO: Implement your vectorized version of
  // clampedExpSerial() here.
  //
  // Your solution should work for any value of
  // N and VECTOR_WIDTH, not just when VECTOR_WIDTH divides N
  //
}

// returns the sum of all elements in values
float arraySumSerial(float* values, int N) {
  float sum = 0;
  for (int i=0; i<N; i++) {
    sum += values[i];
  }
  return sum;
}

// returns the sum of all elements in values
// You can assume N is a multiple of VECTOR_WIDTH
// You can assume VECTOR_WIDTH is a power of 2
float arraySumVector(float* values, int N) {
  //
  // CS149 STUDENTS TODO: Implement your vectorized version of arraySumSerial here
  //
  for (int i=0; i<N; i+=VECTOR_WIDTH) {

  }
  return 0.0;
}
```

---

## Program 3：使用 ISPC 进行并行分形生成（20 分 + 2 分附加题）

在熟悉 SIMD 向量执行之后，我们回到与 Program 1 相同的 Mandelbrot 分形计算。不同之处在于，Program 3 同时利用了 CPU 的 **4 个物理核心** 与 **每核内的 SIMD 向量单元**，从而实现远高于纯多线程的加速比。

在 Program 1 中，程序员显式创建线程并将图像区域直接映射到核心；而在 Program 3 中，程序员使用 **ISPC** 语言结构来描述**相互独立的计算**（每个像素的迭代计算彼此独立），由 ISPC 编译器与运行时系统自动负责将这些计算高效地映射到硬件并行执行资源上。本程序包含一个性能缺陷（而非正确性缺陷），修复之后，程序相对串行基准 `mandelbrotSerial()` 的加速比将超过 **32×**。

### Part 1：ISPC 基础与单核 SIMD 执行（10 分）

阅读 ISPC 代码时必须牢记：**尽管 ISPC 语法与 C/C++ 极为相似，其执行模型与标准 C 完全不同**。在 ISPC 中，多个**程序实例（program instances）** 始终在 CPU 的 SIMD 向量单元上并行执行。并发实例的数量由编译器根据目标架构决定，可通过内建变量 `programCount` 访问；每个实例可通过 `programIndex` 获取自身编号。因此，C++ 代码调用一个 `export` ISPC 函数，等价于启动一组并发执行的 ISPC 程序实例（ISPC 文档称之为一个 **gang**）；整个 gang 执行完毕后，控制权返回给调用方 C++ 代码。

> **来自主讲教师的郑重提示**：请务必停下来将上面这一段再重读一遍。

以下示例展示了 C++ 与 ISPC 协同完成 1024 元素向量加法的两种写法：

```cpp
// C++ 调用端: myprogram.cpp
const int TOTAL_VALUES = 1024;
float a[TOTAL_VALUES];
float b[TOTAL_VALUES];
float c[TOTAL_VALUES];

// 初始化数组 a 和 b ...
sum(TOTAL_VALUES, a, b, c);
// 返回后 c 中存放 a + b 的结果
```

第一种写法（`sum`）是**命令式（imperative）** 的：程序员显式以 `programCount` 为步长将数组元素交错映射给各个程序实例：

```c
// ISPC 代码: myprogram.ispc (命令式显式映射)
export void sum(uniform int N, uniform float* a, uniform float* b, uniform float* c)
{
  // 假设 programCount 整除 N
  for (int i = 0; i < N; i += programCount)
  {
    c[programIndex + i] = a[programIndex + i] + b[programIndex + i];
  }
}
```

第二种写法（`sum2`）使用 ISPC 的 `foreach` 结构，是**声明式（declarative）** 的：它仅声明迭代空间内所有迭代相互独立、可按任意顺序执行，而由 ISPC 编译器负责将迭代空间分配给并发程序实例：

```c
// ISPC 代码 (声明式问题分解)
export void sum2(uniform int N, uniform float* a, uniform float* b, uniform float* c)
{
  foreach (i = 0 ... N)
  {
    c[i] = a[i] + b[i];
  }
}
```

#### Part 1 实验任务

1. 编译并运行 `mandelbrot_ispc`。**当前 ISPC 编译器配置为生成 8-wide AVX2 向量指令**。根据你对 `myth` CPU 的了解，理论上可期望的最大加速比是多少？为什么实测加速比低于这一理想值？（提示：分析当前计算本身的特征，指出图像中哪些区域对 SIMD 执行构成挑战；对比 View 1 与 View 2 的运行结果有助于验证你的假设。）
   - 注意：本小节中 ISPC 仅将 gang 映射到**单个核心**的 SIMD 单元执行，不同于 Program 1 的多核多线程并行。
   - 关于指令吞吐假设：在 `myth` CPU 上，可近似认为 8-wide 浮点向量执行单元的数量与标量浮点执行单元的数量相当。

### Part 2：ISPC Tasks 多核并行（10 分 + 2 分附加题）

除利用单核 SIMD 的 `foreach` 外，ISPC 还通过启动 **ISPC 任务（tasks）** 来利用多核处理器。在 `mandelbrot_ispc_withtasks` 中，`launch[2]` 启动了 2 个任务；每个任务定义了一段由单个 ISPC gang 执行的计算（处理图像的某一部分），而 `launch` 创建的多个任务可由运行时以任意顺序调度到不同的 CPU 核心上并行执行。

#### Part 2 实验任务

1. 带参数 `--tasks` 运行 `mandelbrot_ispc`。在 View 1 上观察到的总加速比是多少？相对于不使用 task 的单核 `mandelbrot_ispc` 获得了多少加速比？
2. **仅修改 `mandelbrot_ispc_withtasks()` 中的代码**，通过调整创建的任务数量，即可使程序在 View 1 上相对于串行版本达到 **超过 32× 的加速比**！你是如何确定最优任务数的？为什么你选择的任务数效果最好？
3. **附加题（2 分）：Thread 与 ISPC Task 抽象的深层差异**：对比 Program 1 中的线程抽象（`create`/`join`）与 Program 3 中的 ISPC 任务抽象（`launch`/`sync`）。除表面语义外，请从一般意义上（不局限于 Mandelbrot 程序）分析以下思想实验：**当你启动 10,000 个 ISPC 任务时会发生什么？当你创建 10,000 个操作系统线程时又会发生什么？**

> **思考题（来自爱思考的学生）**：既然 `foreach` 和 `launch` 都在向 ISPC 系统表达相互独立的可并行工作，为什么语言要提供两种不同的机制？编译器/运行时难道不能直接把 `foreach` 的迭代同时拆给所有核心并生成 SIMD 指令吗？

### 官方框架代码（`prog3_mandelbrot_ispc/`）

#### `prog3_mandelbrot_ispc/mandelbrot.ispc`

```c
static inline int mandel(float c_re, float c_im, int count) {
    float z_re = c_re, z_im = c_im;
    int i;
    for (i = 0; i < count; ++i) {

        if (z_re * z_re + z_im * z_im > 4.f)
           break;

        float new_re = z_re*z_re - z_im*z_im;
        float new_im = 2.f * z_re * z_im;
        z_re = c_re + new_re;
        z_im = c_im + new_im;
    }

    return i;
}

export void mandelbrot_ispc(uniform float x0, uniform float y0,
                            uniform float x1, uniform float y1,
                            uniform int width, uniform int height,
                            uniform int maxIterations,
                            uniform int output[])
{
    float dx = (x1 - x0) / width;
    float dy = (y1 - y0) / height;

    foreach (j = 0 ... height, i = 0 ... width) {
            float x = x0 + i * dx;
            float y = y0 + j * dy;

            int index = j * width + i;
            output[index] = mandel(x, y, maxIterations);
    }
}

// slightly different kernel to support tasking
task void mandelbrot_ispc_task(uniform float x0, uniform float y0,
                               uniform float x1, uniform float y1,
                               uniform int width, uniform int height,
                               uniform int rowsPerTask,
                               uniform int maxIterations,
                               uniform int output[])
{
    // taskIndex is an ISPC built-in
    uniform int ystart = taskIndex * rowsPerTask;
    uniform int yend = ystart + rowsPerTask;

    uniform float dx = (x1 - x0) / width;
    uniform float dy = (y1 - y0) / height;

    foreach (j = ystart ... yend, i = 0 ... width) {
            float x = x0 + i * dx;
            float y = y0 + j * dy;

            int index = j * width + i;
            output[index] = mandel(x, y, maxIterations);
    }
}

export void mandelbrot_ispc_withtasks(uniform float x0, uniform float y0,
                                      uniform float x1, uniform float y1,
                                      uniform int width, uniform int height,
                                      uniform int maxIterations,
                                      uniform int output[])
{
    uniform int rowsPerTask = height / 2;

    // create 2 tasks
    launch[2] mandelbrot_ispc_task(x0, y0, x1, y1,
                                     width, height,
                                     rowsPerTask,
                                     maxIterations,
                                     output);
}
```

#### `prog3_mandelbrot_ispc/main.cpp`

```cpp
// 核心执行与计时逻辑（width = 1200, height = 800, maxIterations = 256）
int main(int argc, char** argv) {
    const unsigned int width = 1200;
    const unsigned int height = 800;
    const int maxIterations = 256;

    float x0 = -2, x1 = 1, y0 = -1, y1 = 1;
    bool useTasks = false;
    // 解析 -t / --tasks 与 -v / --view 参数 ...

    int *output_serial = new int[width*height];
    int *output_ispc = new int[width*height];
    int *output_ispc_tasks = new int[width*height];

    double minSerial = 1e30;
    for (int i = 0; i < 3; ++i) {
        double startTime = CycleTimer::currentSeconds();
        mandelbrotSerial(x0, y0, x1, y1, width, height, 0, height, maxIterations, output_serial);
        double endTime = CycleTimer::currentSeconds();
        minSerial = std::min(minSerial, endTime - startTime);
    }
    printf("[mandelbrot serial]:\t\t[%.3f] ms\n", minSerial * 1000);

    double minISPC = 1e30;
    for (int i = 0; i < 3; ++i) {
        double startTime = CycleTimer::currentSeconds();
        mandelbrot_ispc(x0, y0, x1, y1, width, height, maxIterations, output_ispc);
        double endTime = CycleTimer::currentSeconds();
        minISPC = std::min(minISPC, endTime - startTime);
    }
    printf("[mandelbrot ispc]:\t\t[%.3f] ms\n", minISPC * 1000);
    verifyResult(output_serial, output_ispc, width, height);

    double minTaskISPC = 1e30;
    if (useTasks) {
        for (int i = 0; i < 3; ++i) {
            double startTime = CycleTimer::currentSeconds();
            mandelbrot_ispc_withtasks(x0, y0, x1, y1, width, height, maxIterations, output_ispc_tasks);
            double endTime = CycleTimer::currentSeconds();
            minTaskISPC = std::min(minTaskISPC, endTime - startTime);
        }
        printf("[mandelbrot multicore ispc]:\t[%.3f] ms\n", minTaskISPC * 1000);
        verifyResult(output_serial, output_ispc_tasks, width, height);
    }

    printf("\t\t\t\t(%.2fx speedup from ISPC)\n", minSerial/minISPC);
    if (useTasks) {
        printf("\t\t\t\t(%.2fx speedup from task ISPC)\n", minSerial/minTaskISPC);
    }
    // 释放内存 ...
}
```

---

## Program 4：迭代法求解平方根 `sqrt`（15 分 + 2 分附加题）

Program 4 是一个计算 2,000 万个 $(0, 3)$ 区间内随机数平方根的 ISPC 程序。它采用**牛顿迭代法（Newton's method）**求解方程 $\frac{1}{g^2} - S = 0$（求平方根倒数 $g = 1/\sqrt{S}$，最后乘以 $S$ 得到 $\sqrt{S}$），初始猜测值固定为 `1.0f`。

下图展示了在初始猜测值为 `1.0f` 时，输入值在 $(0, 3)$ 范围内收敛到精度阈值 `1e-5` 所需的迭代次数曲线（注意该牛顿迭代在此范围之外不收敛）。当输入恰好为 `1.0` 时零次迭代即收敛；当输入向 `0` 或 `3` 逼近时，迭代次数急剧上升（在输入接近 `3.0` 处迭代次数最高）。

![sqrt 迭代收敛次数曲线：输入范围 (0, 3)、初始猜测值 1.0 时，输入为 1.0 立即收敛，向 0 或 3 逼近时迭代次数显著增加，在接近 3 处达到峰值](/assets/images/asst1_sqrt_graph.jpg)

### 实验任务要求

1. **基准测试与加速比拆解**：编译并运行 `sqrt`。分别汇报单核 ISPC（无 tasks）与多核 ISPC（有 tasks）相对于串行实现的加速比。其中由 **SIMD 并行化** 贡献的加速比是多少？由 **多核并行化** 贡献的加速比是多少？
2. **构造最大化加速比输入**：修改 `main.cpp` 中数组 `values` 的初始化内容，构造一种能**最大化 ISPC 相对串行版本加速比**的特定输入，并汇报无 tasks 与有 tasks 两种情况的实测加速比。你的修改是否提升了 SIMD 加速比？是否提升了多核加速比（从无 tasks 到有 tasks 的额外收益）？请解释原因。
3. **构造最小化加速比输入**：构造一种能**最小化无 tasks ISPC 相对串行版本加速比**的特定输入。描述该输入、解释你的构造思路并汇报实测相对性能。效率严重损失的根本原因是什么？（请牢记 ISPC 使用 `--target=avx2` 生成 **8-wide SIMD** 指令。）
4. **附加题（最高 2 分）：手写 AVX2 Intrinsics 版本**：使用 Intel AVX2 内建指令手动编写你自己的 `sqrt` 函数。你的实现应达到接近甚至超越 ISPC 编译产物的运行速度（可参考 Intel Intrinsics Guide）。

### 官方框架代码（`prog4_sqrt/`）

#### `prog4_sqrt/sqrtSerial.cpp`

```cpp
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

void sqrtSerial(int N,
                float initialGuess,
                float values[],
                float output[])
{
    static const float kThreshold = 0.00001f;

    for (int i=0; i<N; i++) {

        float x = values[i];
        float guess = initialGuess;

        float error = fabs(guess * guess * x - 1.f);

        while (error > kThreshold) {
            guess = (3.f * guess - x * guess * guess * guess) * 0.5f;
            error = fabs(guess * guess * x - 1.f);
        }

        output[i] = x * guess;
    }
}
```

#### `prog4_sqrt/sqrt.ispc`

```c
static const float kThreshold = 0.00001f;

export void sqrt_ispc(uniform int N,
                      uniform float initialGuess,
                      uniform float values[],
                      uniform float output[])
{
    foreach (i = 0 ... N) {

        float x = values[i];
        float guess = initialGuess;

        float pred = abs(guess * guess * x - 1.f);

        while (pred > kThreshold) {
            guess = (3.f * guess - x * guess * guess * guess) * 0.5f;
            pred = abs(guess * guess * x - 1.f);
        }

        output[i] = x * guess;
    }
}

task void sqrt_ispc_task(uniform int N,
                         uniform int span,
                         uniform float initialGuess,
                         uniform float values[],
                         uniform float output[])
{
    uniform int indexStart = taskIndex * span;
    uniform int indexEnd = min(N, indexStart + span);

    foreach (i = indexStart ... indexEnd) {

        float x = values[i];
        float guess = initialGuess;

        float pred = abs(guess * guess * x - 1.f);

        while (pred > kThreshold) {
            guess = (3.f * guess - x * guess * guess * guess) * 0.5f;
            pred = abs(guess * guess * x - 1.f);
        }

        output[i] = x * guess;
    }
}

export void sqrt_ispc_withtasks(uniform int N,
                                uniform float initialGuess,
                                uniform float values[],
                                uniform float output[])
{
    uniform int span = N / 64;  // 64 tasks

    launch[N/span] sqrt_ispc_task(N, span, initialGuess, values, output);
}
```

#### `prog4_sqrt/main.cpp`

```cpp
#include <stdio.h>
#include <algorithm>
#include <pthread.h>
#include <math.h>

#include "CycleTimer.h"
#include "sqrt_ispc.h"

using namespace ispc;

extern void sqrtSerial(int N, float startGuess, float* values, float* output);

static void verifyResult(int N, float* result, float* gold) {
    for (int i=0; i<N; i++) {
        if (fabs(result[i] - gold[i]) > 1e-4) {
            printf("Error: [%d] Got %f expected %f\n", i, result[i], gold[i]);
        }
    }
}

int main() {
    const unsigned int N = 20 * 1000 * 1000;
    const float initialGuess = 1.0f;

    float* values = new float[N];
    float* output = new float[N];
    float* gold = new float[N];

    for (unsigned int i=0; i<N; i++)
    {
        // TODO: CS149 students.  Attempt to change the values in the
        // array here to meet the instructions in the handout: we want
        // to you generate best and worse-case speedups

        // starter code populates array with random input values
        values[i] = .001f + 2.998f * static_cast<float>(rand()) / RAND_MAX;
    }

    for (unsigned int i=0; i<N; i++)
        gold[i] = sqrt(values[i]);

    double minSerial = 1e30;
    for (int i = 0; i < 3; ++i) {
        double startTime = CycleTimer::currentSeconds();
        sqrtSerial(N, initialGuess, values, output);
        double endTime = CycleTimer::currentSeconds();
        minSerial = std::min(minSerial, endTime - startTime);
    }
    printf("[sqrt serial]:\t\t[%.3f] ms\n", minSerial * 1000);
    verifyResult(N, output, gold);

    double minISPC = 1e30;
    for (int i = 0; i < 3; ++i) {
        double startTime = CycleTimer::currentSeconds();
        sqrt_ispc(N, initialGuess, values, output);
        double endTime = CycleTimer::currentSeconds();
        minISPC = std::min(minISPC, endTime - startTime);
    }
    printf("[sqrt ispc]:\t\t[%.3f] ms\n", minISPC * 1000);
    verifyResult(N, output, gold);

    for (unsigned int i = 0; i < N; ++i)
        output[i] = 0;

    double minTaskISPC = 1e30;
    for (int i = 0; i < 3; ++i) {
        double startTime = CycleTimer::currentSeconds();
        sqrt_ispc_withtasks(N, initialGuess, values, output);
        double endTime = CycleTimer::currentSeconds();
        minTaskISPC = std::min(minTaskISPC, endTime - startTime);
    }
    printf("[sqrt task ispc]:\t[%.3f] ms\n", minTaskISPC * 1000);
    verifyResult(N, output, gold);

    printf("\t\t\t\t(%.2fx speedup from ISPC)\n", minSerial/minISPC);
    printf("\t\t\t\t(%.2fx speedup from task ISPC)\n", minSerial/minTaskISPC);

    delete [] values;
    delete [] output;
    delete [] gold;

    return 0;
}
```

---

## Program 5：BLAS `saxpy`（10 分 + 1 分附加题）

Program 5 实现了基础线性代数子程序库（BLAS）中最经典且经过高度优化的算子之一——**`saxpy`**（Single-Precision $a \cdot X + Y$）：对长度为 $N = 20\text{M}$ 的单精度向量 `X`、`Y` 与标量 `scale`，计算 `result[i] = scale * X[i] + Y[i]`。每处理 3 个数组元素仅执行 2 次浮点算术运算（1 次乘法 + 1 次加法）。`saxpy` 是典型的**天然可并行计算（trivially parallelizable）**，具有完全规则、可预测的内存访问模式与完全均衡的计算开销。

### 实验任务要求

1. **多核扩展性分析**：编译并运行 `saxpy`，程序将报告无 tasks 的单核 ISPC 与有 tasks 的多核 ISPC 的耗时、带宽（GB/s）与算力（GFLOPS）。使用 ISPC tasks 带来了多少加速比？请解释这一性能表现。你认为该程序能否通过改写代码获得显著的性能提升（例如实现接近线性的多核加速）？回答“能”或“不能”，并给出严密理由。
2. **附加题（1 分）：为何总访存字节数乘以 4 而非 3？** 观察 `main.cpp` 中的带宽计算公式 `TOTAL_BYTES = 4 * N * sizeof(float);`。尽管 `saxpy` 仅从 `X` 读取一个元素、从 `Y` 读取一个元素、向 `result` 写入一个元素，系数 `4` 实际上是正确的。请从 CPU 缓存工作机制的角度解释原因。
3. **开放附加题（视完成度酌情给分）**：尝试显著提升 `saxpy` 的性能（不是几个百分点的微调）。若成功，请说明你的优化技术以及该硬件平台上理论最优实现所能达到的性能上限。

### 官方框架代码（`prog5_saxpy/`）

#### `prog5_saxpy/saxpySerial.cpp`

```cpp
void saxpySerial(int N,
                 float scale,
                 float X[],
                 float Y[],
                 float result[])
{
    for (int i=0; i<N; i++) {
        result[i] = scale * X[i] + Y[i];
    }
}
```

#### `prog5_saxpy/saxpy.ispc`

```c
export void saxpy_ispc(uniform int N,
                       uniform float scale,
                       uniform float X[],
                       uniform float Y[],
                       uniform float result[])
{
    foreach (i = 0 ... N) {
        result[i] = scale * X[i] + Y[i];
    }
}

task void saxpy_ispc_task(uniform int N,
                          uniform int span,
                          uniform float scale,
                          uniform float X[],
                          uniform float Y[],
                          uniform float result[])
{
    uniform int indexStart = taskIndex * span;
    uniform int indexEnd = min(N, indexStart + span);

    foreach (i = indexStart ... indexEnd) {
        result[i] = scale * X[i] + Y[i];
    }
}

export void saxpy_ispc_withtasks(uniform int N,
                                 uniform float scale,
                                 uniform float X[],
                                 uniform float Y[],
                                 uniform float result[])
{
    uniform int span = N / 64;  // 64 tasks

    launch[N/span] saxpy_ispc_task(N, span, scale, X, Y, result);
}
```

#### `prog5_saxpy/main.cpp`

```cpp
#include <stdio.h>
#include <algorithm>

#include "CycleTimer.h"
#include "saxpy_ispc.h"

extern void saxpySerial(int N, float a, float* X, float* Y, float* result);

// return GB/s
static float toBW(int bytes, float sec) {
    return static_cast<float>(bytes) / (1024. * 1024. * 1024.) / sec;
}

static float toGFLOPS(int ops, float sec) {
    return static_cast<float>(ops) / 1e9 / sec;
}

static void verifyResult(int N, float* result, float* gold) {
    for (int i=0; i<N; i++) {
        if (result[i] != gold[i]) {
            printf("Error: [%d] Got %f expected %f\n", i, result[i], gold[i]);
        }
    }
}

using namespace ispc;

int main() {
    const unsigned int N = 20 * 1000 * 1000; // 20 M element vectors (~80 MB)
    const unsigned int TOTAL_BYTES = 4 * N * sizeof(float);
    const unsigned int TOTAL_FLOPS = 2 * N;

    float scale = 2.f;

    float* arrayX = new float[N];
    float* arrayY = new float[N];
    float* resultSerial = new float[N];
    float* resultISPC = new float[N];
    float* resultTasks = new float[N];

    for (unsigned int i=0; i<N; i++) {
        arrayX[i] = i;
        arrayY[i] = i;
        resultSerial[i] = 0.f;
        resultISPC[i] = 0.f;
        resultTasks[i] = 0.f;
    }

    double minSerial = 1e30;
    for (int i = 0; i < 3; ++i) {
        double startTime = CycleTimer::currentSeconds();
        saxpySerial(N, scale, arrayX, arrayY, resultSerial);
        double endTime = CycleTimer::currentSeconds();
        minSerial = std::min(minSerial, endTime - startTime);
    }

    double minISPC = 1e30;
    for (int i = 0; i < 3; ++i) {
        double startTime = CycleTimer::currentSeconds();
        saxpy_ispc(N, scale, arrayX, arrayY, resultISPC);
        double endTime = CycleTimer::currentSeconds();
        minISPC = std::min(minISPC, endTime - startTime);
    }

    verifyResult(N, resultISPC, resultSerial);

    printf("[saxpy ispc]:\t\t[%.3f] ms\t[%.3f] GB/s\t[%.3f] GFLOPS\n",
           minISPC * 1000,
           toBW(TOTAL_BYTES, minISPC),
           toGFLOPS(TOTAL_FLOPS, minISPC));

    double minTaskISPC = 1e30;
    for (int i = 0; i < 3; ++i) {
        double startTime = CycleTimer::currentSeconds();
        saxpy_ispc_withtasks(N, scale, arrayX, arrayY, resultTasks);
        double endTime = CycleTimer::currentSeconds();
        minTaskISPC = std::min(minTaskISPC, endTime - startTime);
    }

    verifyResult(N, resultTasks, resultSerial);

    printf("[saxpy task ispc]:\t[%.3f] ms\t[%.3f] GB/s\t[%.3f] GFLOPS\n",
           minTaskISPC * 1000,
           toBW(TOTAL_BYTES, minTaskISPC),
           toGFLOPS(TOTAL_FLOPS, minTaskISPC));

    printf("\t\t\t\t(%.2fx speedup from use of tasks)\n", minISPC/minTaskISPC);

    delete[] arrayX;
    delete[] arrayY;
    delete[] resultSerial;
    delete[] resultISPC;
    delete[] resultTasks;

    return 0;
}
```

---

## Program 6：加速 `K-Means` 聚类（15 分）

Program 6 使用经典的 **K-Means 聚类算法** 对 100 万个 100 维数据点进行聚类。给定 $K$ 个初始聚类中心（cluster centroids），算法在“为每个样本分配最近质心”和“重新计算各簇质心位置”之间迭代，直至满足收敛条件。下图展示了算法开始与收敛时的聚类状态可视化（红色星号表示质心，点的颜色表示所属簇）。

![K-Means 算法起始状态与收敛状态的可视化对比：100 维数据点经 PCA 投影至二维平面，红色星号为簇质心，颜色代表簇分配结果](/assets/images/asst1_kmeans.jpg)

框架代码已经提供了一个功能完全正确的 K-Means 实现，但运行速度远不够理想。本程序的核心训练目标是**隔离与定位性能热点（isolating a performance hotspot）**：题目不会告诉你哪里慢，你必须主动在代码中插入计时探针，找出占据绝大部分运行时间的阶段，深入理解其计算与访存特征，并设计高性价比的加速方案。

### 实验任务要求

1. **链接数据集并运行基线**：在 `prog6_kmeans/` 目录下建立指向测试数据集（约 800 MB）的符号链接：
   ```bash
   ln -s /afs/ir.stanford.edu/class/cs149/data/data.dat ./data.dat
   ```
   （若在本地运行，可通过 `scp [SUNetID]@myth[51-66].stanford.edu:/afs/ir.stanford.edu/class/cs149/data/data.dat ./data.dat` 拷贝）。编译并运行 `kmeans`，记录算法总运行时间（首次读取 800 MB 数据可能稍慢）。
2. **可视化验证**：执行 `pip install -r requirements.txt`，运行 `python3 plot.py`，由 `start.log` 和 `end.log` 生成 `start.png` 与 `end.png`。
   - **注意**：图中可能会看到少数点在二维平面上看起来并未归属于“视觉上最近”的质心——这是正常现象，因为原始数据为 100 维空间，可视化是通过 PCA 投影到 2 维平面展示的。只要整体聚类效果与框架基线一致即可判定正确。
3. **热点剖析**：使用 `common/CycleTimer.h` 中的 `CycleTimer::currentSeconds()` 测量代码各阶段的执行耗时。绝大部分时间消耗在哪些函数/循环中？
4. **优化实现与报告撰写**：基于测量结果优化程序，目标是相对于基线实现达到 **$\ge 2.1\times$ 的总加速比**（即 $\frac{T_{\text{old}}}{T_{\text{new}}} \ge 2.1$）。报告需按严谨的迭代实验流记录过程：“我测量到……，由此推断出瓶颈在于 X；为此我尝试了……，带来了……的加速/减速”。

### 约束条件与官方提示

- **文件与接口约束**：仅允许修改 `kmeansThread.cpp`；**严禁修改 `stoppingConditionMet()` 函数**，也不得更改 `kMeansThread()` 的函数签名（但可以向 `WorkerArgs` 添加字段、重写内部函数或分配新数组）。
- **正确性约束**：不得破坏算法语义或收敛性（例如不可删除主循环或篡改收敛代价的定义）。
- **单函数并行化约束（重要）**：在 `dist`、`computeAssignments`、`computeCentroids`、`computeCost` 这四个函数中，**最多只允许对其中一个函数进行多线程并行化**（使用 `std::thread`，参考 Program 1）。
- **提示**：
  - 官方参考解仅修改/新增约 20–25 行代码；
  - 定位热点后，务必关注数据规模中 $M$、$N$、$K$ 的相对大小关系（$M = 10^6, N = 100, K = 3$）；
  - 优先投入高回报的优化方向，思考问题中存在哪些不同的并行轴（axes of parallelism）；
  - 本题评分重点考察科学的性能剖析与调试思维，即使未完全达到目标加速比，只要报告中展示了扎实的测量与推理过程，依然可获得大部分分数。

### 官方框架代码（`prog6_kmeans/`）

#### `prog6_kmeans/kmeansThread.cpp`

```cpp
#include <algorithm>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <thread>

#include "CycleTimer.h"

using namespace std;

typedef struct {
  // Control work assignments
  int start, end;

  // Shared by all functions
  double *data;
  double *clusterCentroids;
  int *clusterAssignments;
  double *currCost;
  int M, N, K;
} WorkerArgs;


/**
 * Checks if the algorithm has converged.
 * NOTE: DO NOT MODIFY THIS FUNCTION!!!
 */
static bool stoppingConditionMet(double *prevCost, double *currCost,
                                 double epsilon, int K) {
  for (int k = 0; k < K; k++) {
    if (abs(prevCost[k] - currCost[k]) > epsilon)
      return false;
  }
  return true;
}

/**
 * Computes L2 distance between two points of dimension nDim.
 */
double dist(double *x, double *y, int nDim) {
  double accum = 0.0;
  for (int i = 0; i < nDim; i++) {
    accum += pow((x[i] - y[i]), 2);
  }
  return sqrt(accum);
}

/**
 * Assigns each data point to its "closest" cluster centroid.
 */
void computeAssignments(WorkerArgs *const args) {
  double *minDist = new double[args->M];

  // Initialize arrays
  for (int m =0; m < args->M; m++) {
    minDist[m] = 1e30;
    args->clusterAssignments[m] = -1;
  }

  // Assign datapoints to closest centroids
  for (int k = args->start; k < args->end; k++) {
    for (int m = 0; m < args->M; m++) {
      double d = dist(&args->data[m * args->N],
                      &args->clusterCentroids[k * args->N], args->N);
      if (d < minDist[m]) {
        minDist[m] = d;
        args->clusterAssignments[m] = k;
      }
    }
  }

  delete[] minDist;
}

/**
 * Given the cluster assignments, computes the new centroid locations for
 * each cluster.
 */
void computeCentroids(WorkerArgs *const args) {
  int *counts = new int[args->K];

  // Zero things out
  for (int k = 0; k < args->K; k++) {
    counts[k] = 0;
    for (int n = 0; n < args->N; n++) {
      args->clusterCentroids[k * args->N + n] = 0.0;
    }
  }

  // Sum up contributions from assigned examples
  for (int m = 0; m < args->M; m++) {
    int k = args->clusterAssignments[m];
    for (int n = 0; n < args->N; n++) {
      args->clusterCentroids[k * args->N + n] +=
          args->data[m * args->N + n];
    }
    counts[k]++;
  }

  // Compute means
  for (int k = 0; k < args->K; k++) {
    counts[k] = max(counts[k], 1); // prevent divide by 0
    for (int n = 0; n < args->N; n++) {
      args->clusterCentroids[k * args->N + n] /= counts[k];
    }
  }

  delete[] counts;
}

/**
 * Computes the per-cluster cost. Used to check if the algorithm has converged.
 */
void computeCost(WorkerArgs *const args) {
  double *accum = new double[args->K];

  // Zero things out
  for (int k = 0; k < args->K; k++) {
    accum[k] = 0.0;
  }

  // Sum cost for all data points assigned to centroid
  for (int m = 0; m < args->M; m++) {
    int k = args->clusterAssignments[m];
    accum[k] += dist(&args->data[m * args->N],
                     &args->clusterCentroids[k * args->N], args->N);
  }

  // Update costs
  for (int k = args->start; k < args->end; k++) {
    args->currCost[k] = accum[k];
  }

  delete[] accum;
}

void kMeansThread(double *data, double *clusterCentroids, int *clusterAssignments,
               int M, int N, int K, double epsilon) {

  // Used to track convergence
  double *prevCost = new double[K];
  double *currCost = new double[K];

  WorkerArgs args;
  args.data = data;
  args.clusterCentroids = clusterCentroids;
  args.clusterAssignments = clusterAssignments;
  args.currCost = currCost;
  args.M = M;
  args.N = N;
  args.K = K;

  for (int k = 0; k < K; k++) {
    prevCost[k] = 1e30;
    currCost[k] = 0.0;
  }

  /* Main K-Means Algorithm Loop */
  int iter = 0;
  while (!stoppingConditionMet(prevCost, currCost, epsilon, K)) {
    for (int k = 0; k < K; k++) {
      prevCost[k] = currCost[k];
    }

    args.start = 0;
    args.end = K;

    computeAssignments(&args);
    computeCentroids(&args);
    computeCost(&args);

    iter++;
  }

  delete[] currCost;
  delete[] prevCost;
}
```

#### `prog6_kmeans/main.cpp`（主入口与数据读取）

```cpp
int main() {
  srand(SEED);

  int M, N, K;
  double epsilon;
  double *data, *clusterCentroids;
  int *clusterAssignments;

  readData("./data.dat", &data, &clusterCentroids, &clusterAssignments, &M, &N,
           &K, &epsilon);

  printf("Running K-means with: M=%d, N=%d, K=%d, epsilon=%f\n", M, N,
         K, epsilon);

  logToFile("./start.log", SAMPLE_RATE, data, clusterAssignments,
            clusterCentroids, M, N, K);

  double startTime = CycleTimer::currentSeconds();
  kMeansThread(data, clusterCentroids, clusterAssignments, M, N, K, epsilon);
  double endTime = CycleTimer::currentSeconds();
  printf("[Total Time]: %.3f ms\n", (endTime - startTime) * 1000);

  logToFile("./end.log", SAMPLE_RATE, data, clusterAssignments,
            clusterCentroids, M, N, K);

  delete[] data;
  delete[] clusterCentroids;
  delete[] clusterAssignments;
  return 0;
}
```

#### `prog6_kmeans/plot.py`（PCA 二维降维聚类可视化）

```python
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

START_LOGFILE, END_LOGFILE = "./start.log", "./end.log"
START_PLOTFILE, END_PLOTFILE = "./start.png", "./end.png"

for title, logfile, plotfile in [("Start", START_LOGFILE, START_PLOTFILE), ("End", END_LOGFILE, END_PLOTFILE)]:
    assert os.path.exists(logfile), "Log file doesn't exist, try running the program."
    with open(logfile) as f:
        M, N, K = [int(x) for x in f.readline().split(',')]
        data, cluster_assignments, cluster_centroids = [], [], []
        for line in f.readlines():
            prefix = line.split(':')[0].split(' ')[0]
            if prefix == "Example":
                cluster_assignments.append(line.split(':')[0].split(' ')[-1])
                datapoint = line.split(':')[1].strip().split(' ')
                data.append(np.asarray(datapoint, dtype=float))
            elif prefix == "Centroid":
                centroid = line.split(':')[1].strip().split(' ')
                cluster_centroids.append(np.asarray(centroid, dtype=float))

    data = np.stack(data)
    cluster_assignments = np.asarray(cluster_assignments, dtype=int)
    cluster_centroids = np.stack(cluster_centroids)

    pca = PCA(n_components=2)
    pca.fit(data)
    data_2d = pca.transform(data)
    cluster_centroids_2d = pca.transform(cluster_centroids)

    plt.subplots(figsize=(10, 8))
    plt.scatter(data_2d[:, 0], data_2d[:, 1], c=cluster_assignments)
    plt.scatter(cluster_centroids_2d[:, 0], cluster_centroids_2d[:, 1], c='r', marker='*', edgecolors='black', s=1000)
    plt.title(f"K-Means: {title}")
    plt.savefig(plotfile)
```

---

## 补充说明、提交规范与延伸阅读

### 关于 ARM 架构 Mac（Apple Silicon）

拥有 Apple Silicon ARM 笔记本的学习者可参考仓库中的 `README_aarch64.md`，在 ARM NEON 向量架构上对比测试上述 6 个程序的 SIMD 与多核加速比。但注意提交至 Gradescope 的评分代码必须能在 `myth`（x86-64 AVX2）机器上直接编译运行。

### 延伸阅读

强烈推荐阅读 ISPC 共同作者 Matt Pharr 撰写的经典长文 **[The story of ispc](https://pharr.org/matt/blog/2018/04/30/ispc-all)**，文章深入剖析了并行编程语言设计中的核心权衡——尤其是**受限领域语言（SPMD）与通用语言自动向量化编译器之间的本质差异**，直接回答了“为什么编译器不能自动帮我并行化一切 C++ 代码”这一工程界长期疑问。

### Gradescope 提交规范

- **`Assignment 1 (Write-Up)`**：提交 `writeup.pdf`（需包含所有组员姓名与 SUNet ID）；
- **`Assignment 1 (Code)`**：
  - Program 2 的 `main.cpp` 重命名为 `prob2.cpp`；
  - Program 6 的 `kmeansThread.cpp` 重命名为 `prob6.cpp`；
  - 若完成了附加题，请同时提交对应代码并在报告中明确标注。

### 官方参考资料

- ISPC 官方文档与示例：<http://ispc.github.io/>
- Intel AVX2 架构技术文档：<http://software.intel.com/en-us/avx/>
- Intel Intrinsics Guide：<https://software.intel.com/sites/landingpage/IntrinsicsGuide/>
