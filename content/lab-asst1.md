本页为 Stanford CS149（并行计算）第一个编程与性能分析实验 **Assignment 1: Performance Analysis on a Quad-Core CPU**（四核 CPU 上的性能分析）的完整中文精译与核心初始代码（Starter Code）导读。

> **实验元信息**
> - **原课程截止时间**：10 月 6 日（周一）23:59（Due Mon Oct 6, 11:59pm）
> - **总分构成**：**100 分 + 6 分附加分**（Extra Credit）
> - **官方代码仓库**：<https://github.com/stanford-cs149/asst1>

## 概述（Overview）

本实验旨在帮助你深入理解现代多核 CPU 中存在的两种主要并行执行形式：

1. 单个处理核心内部的 **SIMD**（Single Instruction, Multiple Data，单指令多数据）向量执行；
2. 跨多个处理核心的并行执行（你还将观察到 Intel 超线程技术 Hyper-Threading 的实际影响）。

与此同时，你将积累测量与定量推理并行程序性能的实战经验——这是一项颇具挑战性、但在整门课程中至关重要的核心技能。本实验需要编写的代码量很少，但包含大量深入的性能分析！

## 环境配置（Environment Setup）

**本实验需要在新款 `myth` 集群机器上运行代码**（主机名为 `myth[51-66].stanford.edu`）。如果出于某种原因你在 `myth` 机器上没有主目录（home directory），请通过 [HelpSU 工单页面](https://stanford.service-now.com/it_services?id=sc_cat_item&sys_id=cab169801bd918d0685d4377cc4bcbe0) 提交申请。

这些机器配备了四核 4.2 GHz Intel Core i7 处理器（当芯片判定有益且条件允许时，动态睿频技术可将频率提升至 4.5 GHz）。处理器的每个物理核心支持**两个硬件线程**（Intel 称之为“超线程”，Hyper-Threading），且各核心均可执行 AVX2 向量指令——即在单条指令中对由 8 个单精度浮点数组成的向量同时执行相同的**8 通道 SIMD 运算**（eight-wide SIMD operation）。如果你对硬件细节感兴趣，可以查阅该 CPU 的 [完整官方规格参数（Intel Core i7-7700K）](https://www.intel.com/content/www/us/en/products/sku/97129/intel-core-i77700k-processor-8m-cache-up-to-4-50-ghz/specifications.html)；想要进一步深入微架构的同学，还可以阅读 [WikiChip Kaby Lake 微架构解析](https://en.wikichip.org/wiki/intel/microarchitectures/kaby_lake)。

> **说明**：出于评分要求，你需要汇报代码在 Stanford `myth` 机器上的实测性能。不过出于兴趣，你也可以在自己的个人电脑上运行本实验中的各个程序（需要先安装 Intel SPMD Program Compiler，即 ISPC，可前往 <http://ispc.github.io/> 获取）。欢迎在实验报告中一并分享你在其他机器上的测试发现，只需清晰注明所使用的机器型号与配置即可。

### 快速开始步骤

1. **安装 ISPC 编译器**：本实验中的多个程序都需要借助 ISPC 编译。在 `myth` 机器上，可通过以下步骤轻松完成安装：

   在 `myth` 机器上将 Linux 预编译二进制包下载到任意本地目录。你可以从 ISPC 的 [下载页面](https://ispc.github.io/downloads.html) 获取 Linux 版二进制文件。在 `myth` 上，推荐直接使用 `wget` 命令从下载页拉取（截至 2025 年秋季学期第 1 周，以下命令可直接运行）：

   ```bash
   wget https://github.com/ispc/ispc/releases/download/v1.28.1/ispc-v1.28.1-linux.tar.gz
   ```

   解压已下载的压缩包：

   ```bash
   tar -xvf ispc-v1.28.1-linux.tar.gz
   ```

   将 ISPC 的 `bin` 目录添加到系统 `PATH` 环境变量中。例如，若解压后生成的目录为 `~/Downloads/ispc-v1.28.1-linux`，则在 `bash` 中执行：

   ```bash
   export PATH=$PATH:${HOME}/Downloads/ispc-v1.28.1-linux/bin
   ```

   可将上述语句追加到你的 `.bashrc` 文件中，使其永久生效。如果你使用的是 `csh`，则需使用 `setenv` 更新 `PATH`（具体语法可自行检索）。

2. **获取初始代码**：Assignment 1 的初始代码托管在 <https://github.com/stanford-cs149/asst1>，请使用以下命令克隆仓库：

   ```bash
   git clone https://github.com/stanford-cs149/asst1.git
   ```

---

## Program 1：使用线程进行并行分形生成（20 分）

编译并运行代码库中 `prog1_mandelbrot_threads/` 目录下的程序（输入 `make` 编译，输入 `./mandelbrot` 运行）。该程序会生成名为 `mandelbrot-serial.ppm` 的图像文件，它可视化了著名的复数集合——**Mandelbrot 集**（Mandelbrot set）。大多数操作系统都具备 `.ppm` 图像查看工具。若需远程查看生成的图像，请先确保本机安装了 *X server*：Linux 系统无需额外下载；macOS 用户可安装 [XQuartz](https://www.xquartz.org/)；Windows 用户可安装 [VcXsrv](https://sourceforge.net/projects/vcxsrv/)。启用 SSH X11 转发后，使用 `ssh -Y` 登录 `myth` 机器，随后即可通过 `display` 命令直接查看图像。

如下图所示，输出结果是一幅经典而精美的分形图像。图像中的每个像素对应复平面上的一个数值，且每个像素的亮度与判定该复数是否属于 Mandelbrot 集所需的计算开销成正比。要生成视角 2（View 2）的图像，请传入命令行选项 `--view 2`（参见 `mandelbrotSerial.cpp` 中定义的 `mandelbrotSerial()` 函数）。关于 Mandelbrot 集的数学定义，可参阅 [Wikipedia: Mandelbrot set](http://en.wikipedia.org/wiki/Mandelbrot_set)。

![Mandelbrot 集的两个视角可视化：每个像素的计算开销与其亮度成正比。运行 Program 1 与 Program 3 时，可使用命令行选项 --view 2 切换至视角 2](/assets/images/asst1_mandelbrot_viz.jpg)

你的任务是使用 C++ 标准库的 [`std::thread`](https://en.cppreference.com/w/cpp/thread/thread) 来并行化该图像的生成计算。初始代码已在 `mandelbrotThread.cpp` 的 `mandelbrotThread()` 函数中提供了创建额外工作线程的框架：应用主线程通过构造函数 `std::thread(function, args...)` 创建新的工作线程，并通过调用线程对象的 `join` 方法等待其执行结束。当前启动的线程尚未执行任何计算便会直接返回，你需要在 `workerThreadStart` 函数中补充代码以完成并行计算。在本实验中，你不需要使用任何其他的 `std::thread` API。

### 实验任务要求

1. **双线程并行划分**：修改初始代码，使用两个处理器（线程）并行生成 Mandelbrot 图像。具体而言，由线程 0 计算图像的上半部分，线程 1 计算图像的下半部分。由于不同处理器分别负责图像的不同空间区域，这类问题分解方式被称为**空间分解**（spatial decomposition）。
2. **2 至 8 线程扩展与加速比曲线**：将你的代码扩展至支持 2、3、4、5、6、7 和 8 个线程，相应地划分图像生成工作（各线程各自领取图像的连续分块）。注意该处理器仅有 4 个物理核心，但每个核心支持 2 个超线程，因此总共可以在硬件执行上下文上交错执行 8 个线程。在实验报告中，针对 **View 1** 绘制一张**相对于参考串行实现的加速比（Speedup）随线程数变化的折线图**。加速比是否随线程数呈线性增长？请在报告中提出你的假设，解释为何如此（或为何并非线性）。你也可以为 View 2 绘制一张曲线图来辅助推导答案（提示：仔细观察 **3 线程** 对应的数据点）。
3. **单线程耗时测量与假设验证**：在 `workerThreadStart()` 函数的开头与结尾插入计时代码，分别测量每个线程完成自身任务所花费的时间。你的实测结果如何证实（或推翻）你在第 2 步中提出的假设？
4. **优化任务映射策略至 7–8× 加速比**：修改工作到线程的映射策略，使程序在 Mandelbrot 集的**两个视角（View 1 与 View 2）下均达到约 7–8× 的加速比**（只要高于 7× 即可，不必过分纠结）。你的方案中**不得使用任何线程间同步机制**。我们要求你设计一种适用于所有线程数的统一分解策略——严禁针对特定线程数硬编码定制方案！（提示：存在一种非常简洁的静态分配方式，无需任何线程间通信或同步即可达成该目标。）请在报告中阐述你的并行化方法，并汇报最终获得的 8 线程加速比。
5. **16 线程运行分析**：使用你改进后的代码在 16 个线程下运行程序。性能相比 8 线程是否有明显提升？为什么？

### 核心框架代码导读（`prog1_mandelbrot_threads/`）

#### `mandelbrotSerial.cpp`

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

#### `mandelbrotThread.cpp`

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

---

## Program 2：使用 SIMD 向量内建指令进行代码向量化（20 分）

查看 Assignment 1 代码库中 `prog2_vecintrin/main.cpp` 里的 `clampedExpSerial` 函数。`clampedExp()` 对输入数组的每个元素计算 `values[i]` 的 `exponents[i]` 次幂，并将结果上限截断（clamp）在 `9.999999`。在 Program 2 中，你的任务是将这段代码向量化，使其能够运行在支持 SIMD 向量指令的机器上。

不过，为了降低上手难度，我们不要求你直接使用映射到现代 CPU 真实 SIMD 指令的 SSE 或 AVX2 向量内建函数（intrinsics），而是要求你使用定义在 `CS149intrin.h` 中的 CS149“模拟向量内建指令”（fake vector intrinsics）来完成实现。`CS149intrin.h` 库提供了一组操作向量值和/或向量掩码（vector masks）的向量指令（这些函数并不会被翻译为真实的 CPU 向量指令，而是由我们在库中为你模拟执行，同时提供便于调试的反馈信息）。`main.cpp` 中给出了一个使用 CS149 内建指令的示例——向量化版本的 `abs()` 函数。该示例演示了基础的向量加载（load）、存储（store）以及掩码寄存器操作。**请注意：`abs()` 只是一个简单示例，事实上这段代码并不能正确处理所有输入！**（具体原因留给你自己发掘。）建议你通读 `CS149intrin.h` 中的所有注释和函数声明，以全面掌握可用的操作集合。

### 实现提示

- **掩码参数语义**：每条向量指令都接受一个可选的掩码（mask）参数，用于定义在本次操作中哪些通道（lanes）的输出处于“被屏蔽”状态。掩码中的 `0` 表示该通道被屏蔽，因此其原有值不会被本次向量操作的结果覆写；若指令未指定掩码，则表示所有通道均未被屏蔽（等价于传入全 `1` 掩码）。*提示*：你的实现需要借助多个掩码寄存器以及库中提供的多种掩码逻辑运算。
- *提示*：`_cs149_cntbits` 函数在本题中非常有用。
- **边界条件处理**：考虑当总循环次数不是 SIMD 向量宽度的整数倍时会发生什么情况。建议你使用 `./myexp -s 3` 测试你的代码。*提示*：你可能会发现 `_cs149_init_ones` 非常趁手。
- *提示*：运行 `./myexp -l` 可在程序末尾打印所有已执行向量指令的详细日志。你可以使用 `addUserLog()` 函数在日志中添加自定义调试信息，也可以按需额外调用 `CS149Logger.printLog()` 辅助排查问题。

程序运行输出会自动告知你的实现是否生成了正确结果。如果存在错误结果，程序将打印它发现的第一个不匹配项，并输出一份函数输入与输出对照表：你实现的输出紧跟在 `"output = "` 之后，它必须与 `"gold = "` 之后的参考答案完全一致。此外，程序还会打印一组描述 CS149 模拟向量单元利用情况的统计数据：你应当将 **Total Vector Instructions**（总向量指令数）视为衡量实现性能的核心指标（你可以假设在 CS149 模拟 SIMD CPU 上，每条模拟向量指令耗时 1 个时钟周期）；**Vector Utilization**（向量利用率）则表示所有向量指令中处于启用状态的通道所占的百分比。

### 实验任务要求

1. **实现 `clampedExpVector`**：在 `clampedExpVector` 中实现 `clampedExpSerial` 的向量化版本。你的实现必须对输入数组长度 `N` 与向量宽度 `VECTOR_WIDTH` 的**任意组合**均能正确工作。
2. **向量宽度扫描与利用率分析**：运行 `./myexp -s 10000`，并将向量宽度依次扫描为 `2`、`4`、`8` 和 `16`（通过修改 `CS149intrin.h` 中的 `#define VECTOR_WIDTH` 宏值并重新编译），记录对应的向量利用率（Vector Utilization）。随着 `VECTOR_WIDTH` 的变化，向量利用率是上升、下降还是保持不变？请解释原因。
3. **附加题（1 分）**：在 `arraySumVector` 中实现 `arraySumSerial` 的向量化版本。你的实现可以假设 `VECTOR_WIDTH` 能整除输入数组长度 `N`。串行实现的时间复杂度为 $O(N)$，而你的向量化实现应争取达到 $O(N / \text{VECTOR\_WIDTH} + \text{VECTOR\_WIDTH})$ 甚至 $O(N / \text{VECTOR\_WIDTH} + \log_2(\text{VECTOR\_WIDTH}))$ 的运行时间。你可能会发现 `hadd` 与 `interleave` 操作非常有用。

### 核心框架代码导读（`prog2_vecintrin/`）

#### `CS149intrin.h`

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

#### `main.cpp`（核心待实现与示例函数节选）

```cpp
// implementation of absSerial() above, but it is vectorized using CS149 intrinsics
void absVector(float* values, float* output, int N) {
  __cs149_vec_float x;
  __cs149_vec_float result;
  __cs149_vec_float zero = _cs149_vset_float(0.f);
  __cs149_mask maskAll, maskIsNegative, maskIsNotNegative;

//  Note: Take a careful look at this loop indexing.  This example
//  code is not guaranteed to work when (N % VECTOR_WIDTH) != 0.
//  Why is that the case?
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
// 9.999.  Store result in output.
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

## Program 3：使用 ISPC 进行并行分形生成（20 分）

现在你已经熟悉了 SIMD 执行机制，我们将回到 Mandelbrot 分形并行生成问题（与 Program 1 相同）。与 Program 1 类似，Program 3 也用于计算 Mandelbrot 分形图像，但它同时利用了 CPU 的**四个物理核心**以及**每个核心内部的 SIMD 执行单元**，从而实现了更加惊人的加速比。

在 Program 1 中，你通过为系统中的每个处理核心创建一个线程来并行化图像生成，并手动将部分计算分配给这些并发执行的线程（由于 Program 1 中线程与处理核心一一对应，你实质上是在显式地把工作指派给各个核心）。而 Program 3 不再显式指定计算到并发执行线程的具体映射，而是借助 ISPC 语言结构来描述**相互独立的计算**（independent computations）。这些计算可以并行执行而不会破坏程序正确性（事实上它们也确实会被并行执行！）。在 Mandelbrot 图像生成中，每个像素值的计算都是彼此独立的。掌握了这一语义信息后，ISPC 编译器与运行时系统便会接管底层调度，生成能够尽可能高效利用 CPU 各类并行执行资源的程序。

在由 C++ 与 ISPC 联合编写的 Program 3 中，你只需要进行一处简单的修复（现有缺陷属于性能问题，而非正确性问题）。正确修复后，你应能观察到相比原始串行实现 `mandelbrotSerial()` **超过 32 倍**的性能提升。

### Program 3, Part 1：ISPC 基础概念（占 20 分中的 10 分）

阅读 ISPC 代码时，必须牢记一点：**尽管 ISPC 代码在语法外观上与 C/C++ 非常相似，但 ISPC 的执行模型与标准 C/C++ 截然不同。**与 C 语言不同，一个 ISPC 程序的多个**程序实例**（program instances）始终在 CPU 的 SIMD 执行单元上并行执行。同时执行的程序实例数量由编译器决定（并针对底层目标硬件专门选取）。ISPC 程序员可以通过内建变量 `programCount` 获取这一并发实例总数，并可通过内建变量 `programIndex` 引用当前程序实例自身的编号。因此，从 C 代码调用一个 ISPC 函数，可以理解为启动了一组并发执行的 ISPC 程序实例（在 ISPC 官方文档中称为一个 **gang**）。这一组实例运行完毕后，控制权才会返回到发起调用的 C 代码。

> **请停下来。这是来自友好讲师的提醒：请务必将上面这一段再重读一遍。相信我。**

下面来看一个示例：该程序结合普通 C 代码与 ISPC 代码，对两个长度为 1024 的向量求和。正如课堂上所讨论的，由于一个 gang 中的每个实例彼此独立且执行完全相同的程序逻辑，因此可以借助 SIMD 指令加速执行。

以下 C 代码将调用对应的 ISPC 代码：

```cpp
// ------------------------------------------------------------------------
// C program code: myprogram.cpp
// ------------------------------------------------------------------------
const int TOTAL_VALUES = 1024;
float a[TOTAL_VALUES];
float b[TOTAL_VALUES];
float c[TOTAL_VALUES]

// Initialize arrays a and b here.

sum(TOTAL_VALUES, a, b, c);

// Upon return from sum, result of a + b is stored in c.
```

对应的 ISPC 代码如下：

```c
// ------------------------------------------------------------------------
// ISPC code: myprogram.ispc
// ------------------------------------------------------------------------
export sum(uniform int N, uniform float* a, uniform float* b, uniform float* c)
{
  // Assumption programCount divides N evenly.
  for (int i=0; i<N; i+=programCount)
  {
    c[programIndex + i] = a[programIndex + i] + b[programIndex + i];
  }
}
```

上述 ISPC 代码以交错方式在各个程序实例之间分配数组元素的处理。请注意它与 Program 1 的相似之处——在 Program 1 中，你也是以静态方式将图像的不同部分指派给各个线程的。

然而，相比于手动思考如何在程序实例之间拆分工作（即如何将工作映射到执行单元），只关注如何把问题分解为若干独立部分往往更加便捷且更具表现力。ISPC 的 `foreach` 结构正是用于表达问题分解的机制。在下面 `sum2` 函数中，`foreach` 循环定义了一个迭代空间，空间内的所有迭代彼此独立，因而可以按任意顺序执行；由 ISPC 编译器自动负责将循环迭代分配给并发的程序实例。`sum` 与 `sum2` 之间的差异微妙而关键：`sum` 是**命令式**（imperative）的，它显式规定了如何把工作映射到并发实例；而下面的 `sum2` 是**声明式**（declarative）的，它仅声明需要执行的工作集合。

```c
// -------------------------------------------------------------------------
// ISPC code:
// -------------------------------------------------------------------------
export sum2(uniform int N, uniform float* a, uniform float* b, uniform float* c)
{
  foreach (i = 0 ... N)
  {
    c[i] = a[i] + b[i];
  }
}
```

在继续之前，建议你先阅读 ISPC 官方示例导览 <http://ispc.github.io/example.html>，熟悉 ISPC 语言结构。该导览中的示例程序与 Program 3 中 `mandelbrot.ispc` 里的 `mandelbrot_ispc()` 实现几乎完全一致；在实验初始代码中，我们仅调整了 `foreach` 循环的边界写法，使实现更加直观清晰。

#### Part 1 实验任务要求

1. 编译并运行 `mandelbrot_ispc` 程序。**当前 ISPC 编译器配置为生成 8 通道（8-wide）AVX2 向量指令**。基于你对 `myth` 机器 CPU 的了解，你预期能够达到的最大加速比是多少？为什么你实际观察到的加速比会低于这一理想上限？（提示：思考你所执行计算本身的特征；指出图像中哪些区域会对 SIMD 执行带来挑战；对比渲染 Mandelbrot 集不同视角时的性能表现有助于验证你的假设。）

   需要提醒的是：在本小节的代码中，ISPC 编译器仅将程序实例的 gang 映射到**单个核心**上执行的 SIMD 指令。这与 Program 1 的并行化方案截然不同——Program 1 是通过在多个核心上运行线程来获得加速的。

   > **硬件执行单元假设**：如果你去查阅 `myth` 机器 CPU 的底层技术手册，会发现关于每个时钟周期能够同时发射多少条标量指令和向量指令存在着一套相当复杂的规则。在本实验的分析中，你可以近似认为：用于浮点运算的 8 通道向量执行单元数量与标量执行单元数量大致相当。

### Program 3, Part 2：ISPC 任务（占 20 分中的 10 分）

ISPC 的 **SPMD**（Single Program, Multiple Data，单程序多数据）执行模型以及 `foreach` 等语言结构非常适合编写利用 SIMD 并行处理的程序。除此之外，ISPC 还提供了另一种用于利用多核 CPU 的机制——启动**ISPC 任务**（ISPC tasks）。

查看 `mandelbrot_ispc_withtasks` 函数中的 `launch[2]` 语句。该命令启动了两个任务；每个任务定义了一段将由一个 ISPC 程序实例 gang 执行的计算。如 `mandelbrot_ispc_task` 函数所示，每个任务负责计算最终图像的一个区域。类似于 `foreach` 结构定义了可以按任意顺序（并由 ISPC 程序实例并行）执行的循环迭代，通过 `launch` 创建的各个任务也可以按任意顺序（并在不同的 CPU 核心上并行）执行。

#### Part 2 实验任务要求

1. 带参数 `--tasks` 运行 `mandelbrot_ispc`。你在 View 1 上观察到的总加速比是多少？相对于未将计算划分为任务的单核 `mandelbrot_ispc` 版本，又获得了多少倍加速？
2. 只需调整代码创建的任务数量，就能以一种非常简单的方式大幅提升 `mandelbrot_ispc --tasks` 的性能。**仅修改 `mandelbrot_ispc_withtasks()` 函数中的代码**，你就应当能够实现**超过串行版本 32 倍**的性能！你是如何确定应当创建多少个任务的？为什么你选定的任务数量效果最好？
3. **附加题（2 分）**：Program 1 中使用的线程抽象（thread abstraction）与 Program 3 中的 ISPC 任务抽象（ISPC task abstraction）有哪些区别？`create`/`join` 机制与 `launch`/`sync` 机制在表层语义上存在一些显而易见的差异，但这些差异所带来的深层影响则更为微妙。请借助下面这个思想实验来引导你的回答：**当你启动 10,000 个 ISPC 任务时会发生什么？当你创建 10,000 个线程时又会发生什么？**（进行该思想实验时，请从一般意义出发展开讨论，不要局限于当前的 Mandelbrot 程序。）

> **爱思考的学生的提问**：等等！既然 `foreach` 和 `launch` 都是在向 ISPC 系统表达相互独立、可并行的工作，为什么需要提供两种不同的机制？系统难道不能直接把 `foreach` 的大量迭代同时拆分到所有核心上，并为每个核心生成对应的 SIMD 代码吗？
>
> **回答**：好问题！而且有很多种可能的答案。欢迎来 Office Hours 一起讨论。

### 核心框架代码导读（`prog3_mandelbrot_ispc/mandelbrot.ispc`）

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

---

## Program 4：迭代法求解平方根 `sqrt`（15 分）

Program 4 是一个计算 2,000 万个位于 $(0, 3)$ 区间内的随机数平方根的 ISPC 程序。它采用了一种基于牛顿迭代法（Newton's method）的快速迭代平方根算法，通过求解方程 $\frac{1}{x^2} - S = 0$ 计算平方根倒数，并固定使用 `1.0` 作为初始猜测值。下图展示了在 $(0, 3)$ 区间内 `sqrt` 收敛到精确解所需的迭代次数（注意：该实现对于此范围之外的输入不会收敛）。可以看到，收敛速度直接取决于初始猜测值的准确程度。

> **说明**：本题用于复核与巩固你的理解，考察的核心概念与 Program 2 和 Program 3 一脉相承。

![sqrt 在区间 (0, 3) 内以 1.0 为初始猜测值的收敛曲线：输入为 1 时立即收敛，输入向 0 或 3 逼近时所需迭代次数持续上升（输入为 3 时达到最高）](/assets/images/asst1_sqrt_graph.jpg)

### 实验任务要求

1. **基准运行与加速比拆解**：编译并运行 `sqrt`。分别汇报单核 CPU（无 tasks）以及使用全部核心（带 tasks）时 ISPC 实现的加速比。其中由 SIMD 并行化带来的加速比是多少？由多核并行化带来的加速比是多少？
2. **构造最大化加速比的输入**：修改 `values` 数组的内容，以提高 ISPC 实现的相对加速比。构造一种能**最大化相对串行代码加速比**的特定输入，并汇报实际取得的加速比（同时包含带 tasks 与不带 tasks 两个 ISPC 版本）。你的修改是否提升了 SIMD 加速比？是否提升了多核加速比（即从无 tasks 的 ISPC 升级到带 tasks 的 ISPC 所获得的收益）？请解释原因。
3. **构造最小化加速比的输入**：为 `sqrt` 构造一种能**最小化无 tasks ISPC 版本相对于串行代码加速比**的特定输入。请描述该输入内容、说明你为何选择这一输入，并汇报各 ISPC 实现的相对性能结果。导致效率严重损失的原因是什么？（**请牢记我们在 ISPC 中使用了 `--target=avx2` 选项，它会生成 8 通道 SIMD 指令。**）
4. **附加题（最高 2 分）**：使用 AVX2 内建指令（intrinsics）手动编写你自己的 `sqrt` 函数版本。要获得加分，你的实现必须达到接近（或快于）ISPC 编译生成的二进制程序的速度。你可以查阅 [Intel Intrinsics Guide](https://software.intel.com/sites/landingpage/IntrinsicsGuide/)，它会非常有帮助。

### 核心框架代码导读（`prog4_sqrt/`）

#### `sqrtSerial.cpp`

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

#### `sqrt.ispc`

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

---

## Program 5：BLAS `saxpy`（10 分）

Program 5 实现了在各类系统上被广泛使用（且经过高度优化）的 **BLAS**（Basic Linear Algebra Subprograms，基础线性代数子程序库）中的 `saxpy` 例程。`saxpy` 执行的运算非常简单：`result = scale*X+Y`，其中 `X`、`Y` 和 `result` 是包含 `N` 个元素的向量（在 Program 5 中，`N` = 2,000 万），`scale` 是一个标量。注意，每处理 3 个数组元素，`saxpy` 只执行 2 次数学运算（一次乘法、一次加法）。`saxpy` 属于典型的*天然可并行计算*（trivially parallelizable computation），同时具备高度可预测、规则的数据访问模式以及完全可预测的执行开销。

### 实验任务要求

1. **多核任务性能剖析**：编译并运行 `saxpy`。程序会分别汇报无 tasks 的 ISPC 实现与带 tasks 的 ISPC 实现的性能指标。你观察到使用 ISPC tasks 带来了多少加速比？请解释该程序的性能表现。你认为这段程序的性能能够被大幅提升吗？（例如，你能否通过重写代码实现接近线性的多核加速比？回答“能”或“不能”，并详细论证你的观点。）
2. **附加题（1 分）**：请注意 `main.cpp` 中计算所消耗总内存带宽的公式为 `TOTAL_BYTES = 4 * N * sizeof(float);`。尽管 `saxpy` 仅从 `X` 读取一个元素、从 `Y` 读取一个元素，并向 `result` 写入一个元素，但乘以系数 `4` 却是正确的。为什么会这样？（提示：思考 CPU 缓存的工作机制。）
3. **附加题（视完成情况酌情计分）**：尝试显著提升 `saxpy` 的性能。我们期待的是幅度可观的加速，而非几个百分点的微调。如果你成功了，请在报告中说明你的优化方法，以及在该硬件系统上理论最优实现可能达到的性能水平。此外，如果成功，欢迎来告诉助教和老师，我们对此会很感兴趣！`;-)`

> **备注**：往届有一些同学在这道题上陷入了过度思考的误区。我们期待的是简洁切中要害的回答，不过运行本题得到的结果也可能会激发你脑海中的更多疑问——非常欢迎随时来和课程团队交流讨论。

### 核心框架代码导读（`prog5_saxpy/`）

#### `saxpySerial.cpp`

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

#### `saxpy.ispc`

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

---

## Program 6：加速 `K-Means` 聚类（15 分）

Program 6 使用 K-Means 数据聚类算法对 100 万个数据点进行聚类（参考 [Wikipedia: K-means clustering](https://en.wikipedia.org/wiki/K-means_clustering) 与 [Stanford CS 221 讲义](https://stanford.edu/~cpiech/cs221/handouts/kmeans.html)）。即使你之前不熟悉该算法也完全不必担心！算法的数学细节并非本练习的重点；从高层来看，给定 $K$ 个初始点（簇质心，cluster centroids），算法会迭代更新这些质心的位置，直至满足收敛条件。下图展示了程序起始与结束时的算法状态可视化，其中红色星号代表簇质心，数据点的颜色对应其所属的簇分配结果。

![K-Means 算法应用于二维投影数据的起始状态与收敛状态：红色星号为簇质心，数据点颜色代表其所属的簇](/assets/images/asst1_kmeans.jpg)

初始代码中已经为你提供了一套功能完全正确的 K-Means 实现，但在当前状态下，它的运行速度远未达到我们的期望。这正是你大显身手的地方！你的任务是找出这段实现**在哪里**需要改进，以及**如何**改进。你在本题中要刻意训练的核心技能是**定位性能热点**（isolating a performance hotspot）。我们不会直接告诉你该看代码的哪一行，你需要自己查明真相。你的第一反应应当是：代码把绝大部分时间消耗在了哪里？因此你应该在源代码中插入计时探针进行实测。基于这些测量结果，你再将注意力聚焦到占据显著运行时间的代码片段上，深入剖析其行为特征，从而判断是否存在加速空间。

### 实验任务要求

1. **链接数据集并运行基准程序**：在 `prog6_kmeans` 目录下执行以下命令，在当前目录创建指向数据集的符号链接：

   ```bash
   ln -s /afs/ir.stanford.edu/class/cs149/data/data.dat ./data.dat
   ```

   由于该文件体积较大（约 800 MB），使用符号链接是推荐的访问方式。不过，如果你希望在个人电脑上保存一份本地副本，可以在本机运行：

   ```bash
   scp [Your SUNetID]@myth[51-66].stanford.edu:/afs/ir.stanford.edu/class/cs149/data/data.dat ./data.dat
   ```

   准备好数据后，编译并运行 `kmeans`（首次运行时程序加载数据可能耗时稍长）。程序会汇报算法在该数据集上的总运行时间。
2. **生成可视化结果以校验正确性**：运行 `pip install -r requirements.txt` 安装所需的绘图依赖包，然后运行 `python3 plot.py`，脚本会根据 `kmeans` 生成的日志文件（`start.log` 与 `end.log`）在当前目录输出 `start.png` 与 `end.png`。这两张图像应当与上方示例图大致相似。

   > **警告**：你可能会注意到图中并非所有数据点都被分配给了“视觉上最近”的质心。**这是完全正常的！**（若你想了解原因：为了生成二维可视化，我们使用主成分分析 [PCA](https://en.wikipedia.org/wiki/Principal_component_analysis) 将 100 维数据点投影到了二维平面上。因此，尽管某个 100 维数据点在高维空间中确实靠近其对应的质心，但它与质心在二维平面上的投影却未必彼此紧邻。）只要聚类结果看起来“合理”（以第 2 步中初始代码生成的图像作为参照），且绝大多数数据点都归属于最近的质心，就说明你的代码依然正确。
3. **定位性能瓶颈**：使用 `common/CycleTimer.h` 中的计时函数确定代码中的性能瓶颈所在。你需要调用 `CycleTimer::currentSeconds()`，它会以浮点数形式返回当前时间（单位为秒）。代码中的绝大部分时间消耗在了哪里？
4. **实施优化并撰写分析报告**：基于你在上一步中的实测发现，改进代码实现。我们期望达到 **约 2.1× 或更高**的加速比（即 $\frac{\text{oldRuntime}}{\text{newRuntime}} \ge 2.1$）。请在报告中说明你是如何一步步得出最终方案的、你的最终实现是什么，以及取得的对应加速比。撰写这一过程时应当按步骤清晰叙述，我们期待类似如下的推理链条：“我测量得到……，这使我认为瓶颈在于 X；为了改进这一点，我尝试了……，最终带来了……的加速/减速。”

### 约束条件

- 你**只能修改 `kmeansThread.cpp` 中的代码**。严禁修改 `stoppingConditionMet` 函数，也不得改变 `kMeansThread` 的函数接口；除此之外的修改均被允许（例如向 `WorkerArgs` 结构体添加新成员、重写内部函数、分配新数组等）。然而……
- **务必确保不改变原实现的功能语义！如果算法无法收敛，或者运行 `python3 plot.py` 得到的图像与初始代码产物不一致，则说明实现有误**！例如，你不能简单删去主 `while` 循环，也不能篡改 `dist` 函数的语义，因为这会导致错误的结果。
- **重要限制**：在 `dist`、`computeAssignments`、`computeCentroids`、`computeCost` 这四个函数中，你**只能对其中的一个函数进行多线程并行化**。关于如何使用 `std::thread` 编写并行代码，请参考 `prog1_mandelbrot_threads/mandelbrotThread.cpp`。

### 提示与说明

- 本题并不需要编写大量代码。官方参考解答仅修改/新增了约 20–25 行代码。
- 使用计时器隔离出性能热点后，在着手优化之前，务必先弄清楚 $K$、$M$ 和 $N$ 三个维度各自的相对规模。
- 优先投入高回报的代码改进方向，并思考该问题中存在哪些不同的并行轴（axes of parallelism）以及如何加以利用。
- **本程序的核心教学目标，是让你获得更多性能剖析（profiling）与性能调试的实战训练。即使你最终没有达到目标加速比，只要在报告中展现了扎实、严谨的调试思维与推理过程，依然能够获得绝大部分分数。**

### 核心框架代码导读（`prog6_kmeans/kmeansThread.cpp`）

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
 * 
 * @param prevCost Pointer to the K dimensional array containing cluster costs 
 *    from the previous iteration.
 * @param currCost Pointer to the K dimensional array containing cluster costs 
 *    from the current iteration.
 * @param epsilon Predefined hyperparameter which is used to determine when
 *    the algorithm has converged.
 * @param K The number of clusters.
 * 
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
 * 
 * @param x Pointer to the beginning of the array representing the first
 *     data point.
 * @param y Poitner to the beginning of the array representing the second
 *     data point.
 * @param nDim The dimensionality (number of elements) in each data point
 *     (must be the same for x and y).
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

/**
 * Computes the K-Means algorithm, using std::thread to parallelize the work.
 *
 * @param data Pointer to an array of length M*N representing the M different N 
 *     dimensional data points clustered. The data is layed out in a "data point
 *     major" format, so that data[i*N] is the start of the i'th data point in 
 *     the array. The N values of the i'th datapoint are the N values in the 
 *     range data[i*N] to data[(i+1) * N].
 * @param clusterCentroids Pointer to an array of length K*N representing the K 
 *     different N dimensional cluster centroids. The data is laid out in
 *     the same way as explained above for data.
 * @param clusterAssignments Pointer to an array of length M representing the
 *     cluster assignments of each data point, where clusterAssignments[i] = j
 *     indicates that data point i is closest to cluster centroid j.
 * @param M The number of data points to cluster.
 * @param N The dimensionality of the data points.
 * @param K The number of cluster centroids.
 * @param epsilon The algorithm is said to have converged when
 *     |currCost[i] - prevCost[i]| < epsilon for all i where i = 0, 1, ..., K-1
 */
void kMeansThread(double *data, double *clusterCentroids, int *clusterAssignments,
               int M, int N, int K, double epsilon) {

  // Used to track convergence
  double *prevCost = new double[K];
  double *currCost = new double[K];

  // The WorkerArgs array is used to pass inputs to and return output from
  // functions.
  WorkerArgs args;
  args.data = data;
  args.clusterCentroids = clusterCentroids;
  args.clusterAssignments = clusterAssignments;
  args.currCost = currCost;
  args.M = M;
  args.N = N;
  args.K = K;

  // Initialize arrays to track cost
  for (int k = 0; k < K; k++) {
    prevCost[k] = 1e30;
    currCost[k] = 0.0;
  }

  /* Main K-Means Algorithm Loop */
  int iter = 0;
  while (!stoppingConditionMet(prevCost, currCost, epsilon, K)) {
    // Update cost arrays (for checking convergence criteria)
    for (int k = 0; k < K; k++) {
      prevCost[k] = currCost[k];
    }

    // Setup args struct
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

---

## 关于 ARM 架构的 Mac（What About ARM-Based Macs?）

如果你手头有新款 Apple Silicon（ARM 架构）笔记本电脑，可以查阅实验仓库中的 ARM 专用指导文档 `README_aarch64.md`。欢迎在新款 Apple ARM 架构笔记本上测试上述各个程序并撰写性能报告——课程团队非常好奇你的实测发现，尤其是你在 ARM 平台上通过 SIMD 执行获得了怎样的加速比。如果没有新款 MacBook，也可以尝试使用云服务商（如 AWS）提供的 ARM 架构服务器（不过课程团队尚未在云端 ARM 服务器上实测过）。**请注意：切勿将在 ARM 机器上修改运行的代码提交至 Gradescope。**

## 延伸阅读（强烈推荐）

想了解 ISPC 的前世今生以及它是如何诞生的吗？ISPC 的两位创始人之一 Matt Pharr 撰写了一篇**精彩绝伦的博客长文**，回顾了 ISPC 的整个研发历程：[The story of ispc](https://pharr.org/matt/blog/2018/04/30/ispc-all)。这篇文章触及了并行系统设计中的众多核心议题——特别是**限定编程语言适用范围**与**通用编程语言**之间的设计取舍，并针对工程实践中的经典疑问（例如“为什么编译器不能自动帮我把程序并行化？”）给出了极具洞见的真实答案。就个人而言，这是每一位 CS149 学生的必读文章！

## 提交说明（Hand-in Instructions）

作业通过 [Gradescope](https://www.gradescope.com) 提交。每个小组只需提交一份作业，但请务必在 Gradescope 提交页面中添加队友姓名。你需要分别向 Gradescope 上的两个入口提交文件：`Assignment 1 (Write-Up)` 和 `Assignment 1 (Code)`。

请将以下文件提交至 `Assignment 1 (Write-Up)`：

- 你的实验报告，命名为 `writeup.pdf`。若是两人小组，请确保文档中同时注明两位组员的姓名与 SUNet ID。

请将以下文件提交至 `Assignment 1 (Code)`：

- Program 2 中你实现的 `main.cpp`，重命名为 `prob2.cpp`；
- Program 6 中你实现的 `kmeansThread.cpp`，重命名为 `prob6.cpp`；
- 任何附加代码（例如，当你完成了某项附加题时）。

如果你完成了附加题，请在实验报告中明确告知助教（CA）查阅。**所有提交的代码必须能够在 `myth` 机器上开箱即用、直接编译并运行！**

## 参考资料与备注（Resources and Notes）

- 详尽的 ISPC 官方文档与示例可查阅 <http://ispc.github.io/>；
- 将 Mandelbrot 分形图像放大到复平面的不同区域观察，往往会带来令人着迷的视觉体验；
- Intel 在 <http://software.intel.com/en-us/avx/> 提供了大量关于 AVX2 向量指令的技术支持资料；
- [Intel Intrinsics Guide](https://software.intel.com/sites/landingpage/IntrinsicsGuide/) 是查阅底层向量内建指令的极佳工具。
