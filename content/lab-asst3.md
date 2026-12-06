本页为 Stanford CS149 官方编程作业 **Assignment 3: A Simple CUDA Renderer**（满分 100 分，另含最高 10 分加分）的完整中文精译与官方初始代码（Starter Code）汇编。作业由三部分循序渐进构成：**Part 1（CUDA SAXPY 热身，5 分）**、**Part 2（并行独占前缀和 Exclusive Scan 与 `find_repeats`，10 分）** 以及 **Part 3（高性能并行半透明圆渲染器，代码 72 分 + 报告 13 分；全作业写作共 18 分）**。完成渲染器并行化需要设计能够被 GPU 高效并行构建与操作的数据结构，并严格满足像素更新的**原子性（Atomicity）**与**输入顺序性（Order）**两大不变量。

## 1. 作业总览与 AWS GPU 环境部署

在本作业中，你将在 CUDA 上编写一个用于绘制彩色半透明圆的并行渲染器。尽管渲染器的数学模型非常简洁，但将其高效并行化需要你系统性地设计可并行构造与操作的数据结构。官方特别提醒：**这是一项极具挑战性的作业，请务必尽早开始。**

### 1.1 官方参考资料与硬件规格

- **性能测试环境**：所有性能基准测试均需在 Amazon Web Services（AWS）的 GPU 虚拟机实例上完成（具体配置见下方 `cloud_readme.md` 指南）。
- **获取 Starter Code**：
  ```bash
  git clone https://github.com/stanford-cs149/asst3
  ```
- **CUDA 官方文档**：推荐查阅 [CUDA C Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)（含 PDF 版与 Web 版）以及 NVIDIA Developer 官方教程。其中 **Table 21（Compute Capabilities）** 详细列出了各代 GPU 的每线程块最大线程数、线程块维度上限、Shared Memory 容量等关键参数。
- **目标 GPU 规格**：本作业使用的 AWS `g5g.xlarge` 实例搭载 **NVIDIA T4G GPU**，支持 **CUDA Compute Capability 7.5（Turing 架构）**，预装驱动对应的 CUDA 版本为 **12.8**，显存容量 **15360 MiB**。
- **C++ 语言参考**：如对 `virtual` 等 C++ 特性有疑问，官方推荐查阅由 Bjarne Stroustrup 参与编写的 [C++ Super-FAQ](https://isocpp.org/faq)。

### 1.2 AWS EC2 环境搭建步骤（`cloud_readme.md` 全文精译）

> **重要提醒**：每天完成开发后务必**关闭（Shut Down）** AWS 实例，避免整夜运行耗尽学生配额或产生额外费用！

1. **切换区域**：登录 AWS EC2 控制台，在页面右上角确认当前区域与你申请配额的区域一致（从 `us-west-2`、`ap-northeast-1`、`ap-northeast-2` 中随机分配）。
2. **启动实例**：点击 `Launch instance`。
3. **选择镜像（AMI）**：点击 `Browse more AMIs`，在 `Community AMIs` 标签页下搜索并选择：
   `Deep Learning ARM64 Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04) 20250613`
4. **选择实例类型**：选择 `g5g.xlarge`。
5. **配置存储容量**：将根卷大小修改为 **65 GiB**，以容纳作业所需的依赖包。
6. **创建并下载密钥对**：在 `Key pair (login)` 区域点击 `Create a new key pair`，下载 `<key_name>.pem` 私钥文件后确认并启动实例。
7. **SSH 登录实例**：在实例详情页点击 `Connect` → `SSH` 标签页获取公网 IPv4 DNS 名称，设置私钥权限并登录：
   ```bash
   chmod 400 path/to/key_name.pem
   ssh -i path/to/key_name.pem ubuntu@<public_dns_name>
   ```
8. **验证 GPU 与 CUDA 环境**：运行 `nvidia-smi` 检查输出，应看到 **NVIDIA T4G**、驱动版本 `570.133.20` 与 **CUDA Version: 12.8**：
   ```text
   +-----------------------------------------------------------------------------------------+
   | NVIDIA-SMI 570.133.20             Driver Version: 570.133.20     CUDA Version: 12.8     |
   |-----------------------------------------+------------------------+----------------------+
   | GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
   | Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
   |=========================================+========================+======================|
   |   0  NVIDIA T4G                     On  |   00000000:00:1F.0 Off |                    0 |
   | N/A   53C    P8             13W /   70W |       0MiB /  15360MiB |      0%      Default |
   +-----------------------------------------+------------------------+----------------------+
   ```
9. **安装 FreeGLUT 依赖并克隆代码**：
   ```bash
   sudo apt-get update && sudo apt-get install freeglut3-dev -y
   git clone https://github.com/stanford-cs149/asst3.git
   ```
10. **代码同步与安全关机**：建议使用私有 Git 仓库管理代码，或使用 `scp` 将文件拉回本地；结束工作后可在控制台停止实例或在终端执行 `sudo shutdown -h now`。

---

## 2. Part 1：CUDA 热身练习 1 —— SAXPY（5 分）

为了熟悉 CUDA 程序的基本结构与内存管理，第一个热身任务是在 CUDA 上重新实现 Assignment 1 中的 SAXPY 函数（$r_i = \alpha x_i + y_i$）。初始代码位于 `/saxpy` 目录，可在该目录下执行 `make` 和 `./cudaSaxpy` 进行编译与运行。

### 2.1 任务要求与异步计时规范

你需要在 `saxpy/saxpy.cu` 的 `saxpyCuda` 函数中补全以下操作：
1. 使用 `cudaMalloc` 在 GPU 全局显存（Device Global Memory）中为 `device_x`、`device_y` 与 `device_result` 分配缓冲区；
2. 在启动核函数之前，使用 `cudaMemcpy`（方向为 `cudaMemcpyHostToDevice`）将主机端输入数组 `X` 与 `Y` 拷贝至设备显存；
3. 启动 `saxpy_kernel<<<blocks, threadsPerBlock>>>(...)`；
4. 计算完成后，使用 `cudaMemcpy`（方向为 `cudaMemcpyDeviceToHost`）将结果拷回主机内存 `resultarray`；
5. 使用 `cudaFree` 释放全部设备端显存。

同时，你需要在 `saxpyCuda` 中增设第二组计时器，使程序同时报告两项时间与有效带宽：
- **端到端总时间（Starter Code 已有）**：覆盖主机到设备拷贝（H2D）、核函数执行以及设备到主机拷回（D2H）的完整流程；
- **纯核函数执行时间（需新增）**：**仅**统计 GPU 执行 `saxpy_kernel` 自身耗时，不包含任何主机与设备之间的数据搬运时间。

**异步执行陷阱警告**：默认情况下，CUDA 核函数在 GPU 上的执行相对于发起调用的 CPU 主线程是**异步（Asynchronous）**的。如果仅写出如下代码：

```cpp
double startTime = CycleTimer::currentSeconds();
saxpy_kernel<<<blocks, threadsPerBlock>>>(N, alpha, device_x, device_y, device_result);
double endTime = CycleTimer::currentSeconds();
```

你测得的将是极短的错误时间——因为这只测量了 CPU 向驱动提交核函数启动请求的 API 调用开销，而非 GPU 实际执行计算的时间。因此，必须在核函数调用之后紧跟 `cudaDeviceSynchronize()`，阻塞等待 GPU 上所有先前提交的工作全部完成后再读取结束时间：

```cpp
double startTime = CycleTimer::currentSeconds();
saxpy_kernel<<<blocks, threadsPerBlock>>>(N, alpha, device_x, device_y, device_result);
cudaDeviceSynchronize();
double endTime = CycleTimer::currentSeconds();
```

此外，在测量端到端总时间时，位于 D2H `cudaMemcpy()` 之后的结束计时器**不需要**额外调用 `cudaDeviceSynchronize()`，因为在本作业的使用条件下，`cudaMemcpy()` 是同步阻塞调用，只有当全部数据拷贝完成后才会返回调用线程。

### 2.2 官方思考题（需在报告中回答）

- **Question 1**：与你在 Assignment 1 Program 5 中测得的串行 CPU 版本 SAXPY 相比，GPU 版本的性能表现如何？
- **Question 2**：对比并解释两组计时器（纯核函数执行 vs 包含 H2D/D2H 数据搬运的完整过程）给出的耗时与有效带宽差异。实测带宽是否与机器各硬件组件的标称带宽大致吻合？（提示：查阅 NVIDIA T4 Datasheet 获取 GPU 显存理论带宽；AWS 实例上主机与 GPU 之间的实测总线带宽预期约为 **5.3 GB/s**，显著低于 16 通道 PCIe 3.0 的理论上限，原因包括主板芯片组性能以及主机端源内存是否采用**锁页内存 Pinned Host Memory**——后者允许 GPU 通过 DMA 直接访问物理内存而无需经历虚拟地址翻译与中间缓冲区拷贝。）

### 2.3 Part 1 官方 Starter Code

#### `saxpy/main.cpp`

```cpp
#include <stdlib.h>
#include <stdio.h>
#include <getopt.h>
#include <string>

void saxpyCuda(int N, float alpha, float* x, float* y, float* result);
void printCudaInfo();


void usage(const char* progname) {
    printf("Usage: %s [options]\n", progname);
    printf("Program Options:\n");
    printf("  -n  --arraysize <INT>  Number of elements in arrays\n");
    printf("  -?  --help             This message\n");
}


int main(int argc, char** argv)
{

    // default: arrays of 100M numbers
    int N = 100 * 1000 * 1000;

    // parse commandline options ////////////////////////////////////////////
    int opt;
    static struct option long_options[] = {
        {"arraysize",  1, 0, 'n'},
        {"help",       0, 0, '?'},
        {0 ,0, 0, 0}
    };

    while ((opt = getopt_long(argc, argv, "?n:", long_options, NULL)) != EOF) {

        switch (opt) {
        case 'n':
            N = atoi(optarg);
            break;
        case '?':
        default:
            usage(argv[0]);
            return 1;
        }
    }
    // end parsing of commandline options //////////////////////////////////////

    const float alpha = 2.0f;
    float* xarray = new float[N];
    float* yarray = new float[N];
    float* resultarray = new float[N];

    for (int i=0; i<N; i++) {
        xarray[i] = yarray[i] = i % 10;
        resultarray[i] = 0.f;
    }

    printCudaInfo();
    
    printf("Running 3 timing tests:\n");
    for (int i=0; i<3; i++) {
      saxpyCuda(N, alpha, xarray, yarray, resultarray);
    }

    delete [] xarray;
    delete [] yarray;
    delete [] resultarray;

    return 0;
}
```

#### `saxpy/saxpy.cu`

```cpp
#include <stdio.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <driver_functions.h>

#include "CycleTimer.h"


// return GB/sec
float GBPerSec(int bytes, float sec) {
  return static_cast<float>(bytes) / (1024. * 1024. * 1024.) / sec;
}


// This is the CUDA "kernel" function that is run on the GPU.  You
// know this because it is marked as a __global__ function.
__global__ void
saxpy_kernel(int N, float alpha, float* x, float* y, float* result) {

    // compute overall thread index from position of thread in current
    // block, and given the block we are in (in this example only a 1D
    // calculation is needed so the code only looks at the .x terms of
    // blockDim and threadIdx.
    int index = blockIdx.x * blockDim.x + threadIdx.x;


    // this check is necessary to make the code work for values of N
    // that are not a multiple of the thread block size (blockDim.x)
    if (index < N)
       result[index] = alpha * x[index] + y[index];
}


// saxpyCuda --
//
// This function is regular C code running on the CPU.  It allocates
// memory on the GPU using CUDA API functions, uses CUDA API functions
// to transfer data from the CPU's memory address space to GPU memory
// address space, and launches the CUDA kernel function on the GPU.
void saxpyCuda(int N, float alpha, float* xarray, float* yarray, float* resultarray) {

    // must read both input arrays (xarray and yarray) and write to
    // output array (resultarray)
    int totalBytes = sizeof(float) * 3 * N;

    // compute number of blocks and threads per block.  In this
    // application we've hardcoded thread blocks to contain 512 CUDA
    // threads.
    const int threadsPerBlock = 512;

    // Notice the round up here.  The code needs to compute the number
    // of threads blocks needed such that there is one thread per
    // element of the arrays.  This code is written to work for values
    // of N that are not multiples of threadPerBlock.
    const int blocks = (N + threadsPerBlock - 1) / threadsPerBlock;

    // These are pointers that will be pointers to memory allocated
    // *on the GPU*.  You should allocate these pointers via
    // cudaMalloc.  You can access the resulting buffers from CUDA
    // device kernel code (see the kernel function saxpy_kernel()
    // above) but you cannot access the contents these buffers from
    // this thread. CPU threads cannot issue loads and stores from GPU
    // memory!
    float* device_x = nullptr;
    float* device_y = nullptr;
    float* device_result = nullptr;
    
    //
    // CS149 TODO: allocate device memory buffers on the GPU using cudaMalloc.
    //
    // We highly recommend taking a look at NVIDIA's
    // tutorial, which clearly walks you through the few lines of code
    // you need to write for this part of the assignment:
    //
    // https://devblogs.nvidia.com/easy-introduction-cuda-c-and-c/
    //
        
    // start timing after allocation of device memory
    double startTime = CycleTimer::currentSeconds();

    //
    // CS149 TODO: copy input arrays to the GPU using cudaMemcpy
    //

   
    // run CUDA kernel. (notice the <<< >>> brackets indicating a CUDA
    // kernel launch) Execution on the GPU occurs here.
    saxpy_kernel<<<blocks, threadsPerBlock>>>(N, alpha, device_x, device_y, device_result);

    //
    // CS149 TODO: copy result from GPU back to CPU using cudaMemcpy
    //

    
    // end timing after result has been copied back into host memory
    double endTime = CycleTimer::currentSeconds();

    cudaError_t errCode = cudaPeekAtLastError();
    if (errCode != cudaSuccess) {
        fprintf(stderr, "WARNING: A CUDA error occured: code=%d, %s\n",
		errCode, cudaGetErrorString(errCode));
    }

    double overallDuration = endTime - startTime;
    printf("Effective BW by CUDA saxpy: %.3f ms\t\t[%.3f GB/s]\n", 1000.f * overallDuration, GBPerSec(totalBytes, overallDuration));

    //
    // CS149 TODO: free memory buffers on the GPU using cudaFree
    //
    
}

void printCudaInfo() {

    // print out stats about the GPU in the machine.  Useful if
    // students want to know what GPU they are running on.

    int deviceCount = 0;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);

    printf("---------------------------------------------------------\n");
    printf("Found %d CUDA devices\n", deviceCount);

    for (int i=0; i<deviceCount; i++) {
        cudaDeviceProp deviceProps;
        cudaGetDeviceProperties(&deviceProps, i);
        printf("Device %d: %s\n", i, deviceProps.name);
        printf("   SMs:        %d\n", deviceProps.multiProcessorCount);
        printf("   Global mem: %.0f MB\n",
               static_cast<float>(deviceProps.totalGlobalMem) / (1024 * 1024));
        printf("   CUDA Cap:   %d.%d\n", deviceProps.major, deviceProps.minor);
    }
    printf("---------------------------------------------------------\n");
}
```

---

## 3. Part 2：CUDA 热身练习 2 —— 并行前缀和（Exclusive Scan）与 `find_repeats`（10 分）

第二个热身任务要求实现并行函数 `find_repeats`：给定整数数组 $A$，返回所有满足 $A[i] == A[i+1]$ 的索引 $i$ 构成的有序列表。例如，输入 `{1, 2, 2, 1, 1, 1, 3, 5, 3, 3}` 时，输出应为 `{1, 3, 4, 8}`。

### 3.1 独占前缀和（Exclusive Prefix Sum）算法规范

作业要求你先实现并行**独占前缀和（Exclusive Prefix Sum / Exclusive Scan）**，再基于它实现 `find_repeats`。独占前缀和的输出在每个位置 $i$ 上等于输入数组中 $A[i]$ **之前**（不含 $A[i]$）所有元素之和：

$$\text{output}[i] = \sum_{k=0}^{i-1} A[k], \quad \text{output}[0] = 0$$

例如输入 $A = \{1, 4, 6, 8, 2\}$，输出为 $\text{output} = \{0, 1, 5, 11, 19\}$。官方给出与课堂 Lecture 08 对应的迭代版并行 Scan 伪代码（`parallel_for` 表示可并行展开的循环）：

```cpp
void exclusive_scan_iterative(int* start, int* end, int* output) {

    int N = end - start;
    memmove(output, start, N*sizeof(int));

    // upsweep phase
    for (int two_d = 1; two_d <= N/2; two_d*=2) {
        int two_dplus1 = 2*two_d;
        parallel_for (int i = 0; i < N; i += two_dplus1) {
            output[i+two_dplus1-1] += output[i+two_d-1];
        }
    }

    output[N-1] = 0;

    // downsweep phase
    for (int two_d = N/2; two_d >= 1; two_d /= 2) {
        int two_dplus1 = 2*two_d;
        parallel_for (int i = 0; i < N; i += two_dplus1) {
            int t = output[i+two_d-1];
            output[i+two_d-1] = output[i+two_dplus1-1];
            output[i+two_dplus1-1] += t;
        }
    }
}
```

你必须在 `scan/scan.cu` 中实现 `exclusive_scan(int* input, int N, int* result)`：
- 该函数运行在 CPU 主机线程上，但传入的 `input` 与 `result` 均为 **GPU 设备显存指针**；
- 你的实现需要通过多次 CUDA 核函数启动（对应伪代码中每次 `parallel_for` 迭代）来完成上扫与下扫阶段；
- **2 的幂次对齐约定**：参考算法假设数组长度 $N$ 为 2 的幂次。为此，测试框架 `cudaScan` 在 GPU 上分配显存时已自动通过 `nextPow2(N)` 向上取整分配缓冲区，但最终仅将前 $N$ 个有效元素拷回主机检验。你可以在 `exclusive_scan` 中充分利用缓冲区已对齐至 `nextPow2(N)` 的特性（且 `cudaScan` 已预先将输入拷贝至 `device_result`，允许原地 in-place 扫描，但从 `find_repeats` 调用 `exclusive_scan` 时需自行留意该前置条件）。

编译后生成可执行文件 `cudaScan`，命令行选项如下：

```text
Usage: ./cudaScan [options]

Program Options:
  -m  --test <TYPE>      Run specified function on input.  Valid tests are: scan, find_repeats (default: scan)
  -i  --input <NAME>     Run test on given input type. Valid inputs are: ones, random (default: random)
  -n  --arraysize <INT>  Number of elements in arrays
  -t  --thrust           Use Thrust library implementation
  -?  --help             This message
```

### 3.2 `find_repeats` 规范与评分标准

完成 `exclusive_scan` 后，在 `scan/scan.cu` 中实现 `int find_repeats(int* device_input, int length, int* device_output)`：
- 结合自定义 CUDA 核函数与一次（或多次）`exclusive_scan()` 调用；
- 将全部重复位置索引按升序写入设备数组 `device_output`，并向主机端返回结果列表的实际元素个数；
- 虽然外层 `cudaFindRepeats` 同样将设备缓冲区长度向上对齐至 `nextPow2(length)`，但实现必须保证针对**真实长度 `length`** 的边界结果完全正确（不得将超出 `length - 1` 的尾部垃圾数据误判为重复元素）。

**测试与评分方式**：
运行 `./checker.py scan` 与 `./checker.py find_repeats` 分别评测两个任务（各 5 分，共 10 分），每个任务在 4 个随机数组规模下计分（`1,000,000`、`10,000,000`、`20,000,000`、`40,000,000`，每档 `1.25` 分）：
- 若结果错误，该档得 0 分；
- 若结果正确且耗时满足 $T \le 1.20 \cdot T_{\text{ref}}$，获得该档满分 `1.25` 分；
- 否则按 $1.25 \times \frac{T_{\text{ref}}}{T}$ 线性折算得分。

官方提供的 K80 GPU 参考表格式示例如下：

| Element Count | Ref Time (ms) | Student Time | Score |
| :--- | :--- | :--- | :--- |
| 1000000 | 0.766 | 0.143 (F) | 0 |
| 10000000 | 8.876 | 0.165 (F) | 0 |
| 20000000 | 17.537 | 0.157 (F) | 0 |
| 40000000 | 34.754 | 0.139 (F) | 0 |

**关键性能提示**：本部分重在训练数据并行思维，直接移植上述伪代码即可拿满基础性能分，但有一个必须避开的陷阱——**切勿在每次外层迭代都盲目启动 $N$ 个线程再用 `if` 筛选活跃线程**（试想上扫最后几轮只有寥寥数个元素需要相加！）。满分实现应精确地为内层 `parallel_for` 的每一次有效迭代仅启动 1 个 CUDA 线程。

**加分项（Extra Credit）**：使用 `--thrust` 参数可对比 NVIDIA 官方 [Thrust 库](http://thrust.github.io/)的 `thrust::exclusive_scan` 性能。若你能写出与 Thrust 性能相媲美的实现，可获得最高 **2 分**额外加分。

### 3.3 Part 2 官方 Starter Code

#### `scan/scan.cu`

```cpp
#include <stdio.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <driver_functions.h>

#include <thrust/scan.h>
#include <thrust/device_ptr.h>
#include <thrust/device_malloc.h>
#include <thrust/device_free.h>

#include "CycleTimer.h"

#define THREADS_PER_BLOCK 256


// helper function to round an integer up to the next power of 2
static inline int nextPow2(int n) {
    n--;
    n |= n >> 1;
    n |= n >> 2;
    n |= n >> 4;
    n |= n >> 8;
    n |= n >> 16;
    n++;
    return n;
}

// exclusive_scan --
//
// Implementation of an exclusive scan on global memory array `input`,
// with results placed in global memory `result`.
//
// N is the logical size of the input and output arrays, however
// students can assume that both the start and result arrays we
// allocated with next power-of-two sizes as described by the comments
// in cudaScan().  This is helpful, since your parallel scan
// will likely write to memory locations beyond N, but of course not
// greater than N rounded up to the next power of 2.
//
// Also, as per the comments in cudaScan(), you can implement an
// "in-place" scan, since the timing harness makes a copy of input and
// places it in result
void exclusive_scan(int* input, int N, int* result)
{

    // CS149 TODO:
    //
    // Implement your exclusive scan implementation here.  Keep in
    // mind that although the arguments to this function are device
    // allocated arrays, this is a function that is running in a thread
    // on the CPU.  Your implementation will need to make multiple calls
    // to CUDA kernel functions (that you must write) to implement the
    // scan.


}


//
// cudaScan --
//
// This function is a timing wrapper around the student's
// implementation of scan - it copies the input to the GPU
// and times the invocation of the exclusive_scan() function
// above. Students should not modify it.
double cudaScan(int* inarray, int* end, int* resultarray)
{
    int* device_result;
    int* device_input;
    int N = end - inarray;  

    // This code rounds the arrays provided to exclusive_scan up
    // to a power of 2, but elements after the end of the original
    // input are left uninitialized and not checked for correctness.
    //
    // Student implementations of exclusive_scan may assume an array's
    // allocated length is a power of 2 for simplicity. This will
    // result in extra work on non-power-of-2 inputs, but it's worth
    // the simplicity of a power of two only solution.

    int rounded_length = nextPow2(end - inarray);
    
    cudaMalloc((void **)&device_result, sizeof(int) * rounded_length);
    cudaMalloc((void **)&device_input, sizeof(int) * rounded_length);

    // For convenience, both the input and output vectors on the
    // device are initialized to the input values. This means that
    // students are free to implement an in-place scan on the result
    // vector if desired.  If you do this, you will need to keep this
    // in mind when calling exclusive_scan from find_repeats.
    cudaMemcpy(device_input, inarray, (end - inarray) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(device_result, inarray, (end - inarray) * sizeof(int), cudaMemcpyHostToDevice);

    double startTime = CycleTimer::currentSeconds();

    exclusive_scan(device_input, N, device_result);

    // Wait for completion
    cudaDeviceSynchronize();
    double endTime = CycleTimer::currentSeconds();
       
    cudaMemcpy(resultarray, device_result, (end - inarray) * sizeof(int), cudaMemcpyDeviceToHost);

    double overallDuration = endTime - startTime;
    return overallDuration; 
}


// cudaScanThrust --
//
// Wrapper around the Thrust library's exclusive scan function
// As above in cudaScan(), this function copies the input to the GPU
// and times only the execution of the scan itself.
//
// Students are not expected to produce implementations that achieve
// performance that is competition to the Thrust version, but it is fun to try.
double cudaScanThrust(int* inarray, int* end, int* resultarray) {

    int length = end - inarray;
    thrust::device_ptr<int> d_input = thrust::device_malloc<int>(length);
    thrust::device_ptr<int> d_output = thrust::device_malloc<int>(length);
    
    cudaMemcpy(d_input.get(), inarray, length * sizeof(int), cudaMemcpyHostToDevice);

    double startTime = CycleTimer::currentSeconds();

    thrust::exclusive_scan(d_input, d_input + length, d_output);

    cudaDeviceSynchronize();
    double endTime = CycleTimer::currentSeconds();
   
    cudaMemcpy(resultarray, d_output.get(), length * sizeof(int), cudaMemcpyDeviceToHost);

    thrust::device_free(d_input);
    thrust::device_free(d_output);

    double overallDuration = endTime - startTime;
    return overallDuration; 
}


// find_repeats --
//
// Given an array of integers `device_input`, returns an array of all
// indices `i` for which `device_input[i] == device_input[i+1]`.
//
// Returns the total number of pairs found
int find_repeats(int* device_input, int length, int* device_output) {

    // CS149 TODO:
    //
    // Implement this function. You will probably want to
    // make use of one or more calls to exclusive_scan(), as well as
    // additional CUDA kernel launches.
    //    
    // Note: As in the scan code, the calling code ensures that
    // allocated arrays are a power of 2 in size, so you can use your
    // exclusive_scan function with them. However, your implementation
    // must ensure that the results of find_repeats are correct given
    // the actual array length.

    return 0; 
}


//
// cudaFindRepeats --
//
// Timing wrapper around find_repeats. You should not modify this function.
double cudaFindRepeats(int *input, int length, int *output, int *output_length) {

    int *device_input;
    int *device_output;
    int rounded_length = nextPow2(length);
    
    cudaMalloc((void **)&device_input, rounded_length * sizeof(int));
    cudaMalloc((void **)&device_output, rounded_length * sizeof(int));
    cudaMemcpy(device_input, input, length * sizeof(int), cudaMemcpyHostToDevice);

    cudaDeviceSynchronize();
    double startTime = CycleTimer::currentSeconds();
    
    int result = find_repeats(device_input, length, device_output);

    cudaDeviceSynchronize();
    double endTime = CycleTimer::currentSeconds();

    // set output count and results array
    *output_length = result;
    cudaMemcpy(output, device_output, length * sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(device_input);
    cudaFree(device_output);

    float duration = endTime - startTime; 
    return duration;
}
```

#### `scan/main.cpp` 核心 CPU 参考实现

```cpp
void cpu_exclusive_scan(int* start, int* end, int* output) {
//#define PARALLEL 1
#ifdef PARALLEL
    // note to students: this C code can be helpful when debugging the
    // output of intermediate steps of your CUDA segmented scan.
    int N = end - start;
    memmove(output, start, N*sizeof(int));
    
    // upsweep phase
    for (int twod = 1; twod < N/2; twod*=2) {
        int twod1 = twod*2;
        for (int i = 0; i < N; i += twod1) {
            output[i+twod1-1] = output[i+twod-1] + output[i+twod1-1];
        }
    }

    output[N-1] = 0;

    // downsweep phase
    for (int twod = N/2; twod >= 1; twod /= 2) {
        int twod1 = twod*2;
        for (int i = 0; i < N; i += twod1) {
            int tmp = output[i+twod-1];
            output[i+twod-1] = output[i+twod1-1];
            output[i+twod1-1] = tmp + output[i+twod1-1];
        }
    }
#else    
    int N = end - start;
    output[0] = 0;
    for (int i = 1; i < N; i++) {
        output[i] = output[i-1] + start[i-1];
    }
#endif
}

int cpu_find_repeats(int *start, int length, int *output) {
    int count = 0, idx = 0;
    while (idx < length - 1){ 
        if (start[idx] == start[idx + 1]){
            output[count] = idx;
            count++;
        }   
        idx++;
    }   
    return count;
}
```

---

## 4. Part 3：并行圆渲染器（A Simple Circle Renderer，85 分）

`/render` 目录包含一个彩色圆渲染器的完整框架。编译后运行 `./render -r cpuref rgb` 将输出包含红绿蓝三圆的 `output_0000.ppm` 图像；运行 `./render -r cpuref snow` 将输出飘雪图像（也可在配置 X11 转发后使用 `-i` 启动交互式 GLUT 窗口）。代码库提供两套渲染器实现：
- `refRenderer.cpp`：单线程串行 C++ 参考实现（定义正确的数学语义）；
- `cudaRenderer.cu`：官方提供的**错误**初始并行 CUDA 实现（缺少原子性与保序保证）。

### 4.1 渲染器算法与半透明 Alpha 混合语义

渲染器输入一组圆（3D 坐标 `position`、速度 `velocity`、半径 `radius`、颜色 `color`）。每帧依次调用 `clearImage()`、`advanceAnimation()`（本作业无需修改动画更新逻辑）与 `render()`，在首帧前调用 `setup()` 完成设备初始化。串行参考渲染算法如下：

```text
Clear image
for each circle
    update position and velocity
for each circle
    compute screen bounding box
    for all pixels in bounding box
        compute pixel center point
        if center point is within the circle
            compute color of circle at point
            blend contribution of circle into image for this pixel
```

- **覆盖判定（Point-in-Circle Test）**：所有坐标处于归一化屏幕空间 $[0, 1]^2$。像素 $(x, y)$ 的中心点为 $\left(\frac{x + 0.5}{W}, \frac{y + 0.5}{H}\right)$；当且仅当该中心点位于圆心距离 $\le r$ 的圆内时，圆对该像素产生颜色贡献。
- **半透明 Alpha 合成（Over 操作）**：每个像素以 RGBA 四元组浮点存储（$\alpha = 1$ 为完全不透明，$\alpha = 0$ 为完全透明）。将颜色为 $(C_r, C_g, C_b, C_\alpha)$ 的圆叠加绘制到当前颜色为 $(P_r, P_g, P_b)$ 的像素之上时，混合公式为：

$$\text{result}_r = C_\alpha \cdot C_r + (1.0 - C_\alpha) \cdot P_r$$

$$\text{result}_g = C_\alpha \cdot C_g + (1.0 - C_\alpha) \cdot P_g$$

$$\text{result}_b = C_\alpha \cdot C_b + (1.0 - C_\alpha) \cdot P_b$$

$$\text{result}_\alpha = C_\alpha + P_\alpha$$

**非交换性（Non-Commutativity）**：半透明合成不满足交换律（$X$ 覆盖在 $Y$ 之上 $\neq Y$ 覆盖在 $X$ 之上）。应用已保证输入圆数组按深度从远到近排序（例如 `rgb` 场景中红圆最远、绿圆居中、蓝圆最近），渲染器必须严格产生与按数组顺序逐圆绘制完全等价的结果。

### 4.2 两大正确性不变量（Renderer Requirements）

任何并行 CUDA 渲染器都必须严格维护以下两条在串行代码中天然成立的不变量：

1. **原子性（Atomicity）**：所有对帧缓冲区的像素更新必须是原子的。临界区包含三个连续步骤：读取像素的 4 个 `float`（RGBA）→ 将当前圆的颜色贡献混合进已有值 → 将新像素颜色写回显存。
2. **顺序性（Order）**：对于**同一个像素 $P$**，所有覆盖 $P$ 的圆对其执行的更新必须严格按照**圆输入索引从小到大**的顺序生效。即若圆 1 与圆 2 均覆盖像素 $P$，则圆 1 的贡献必须在圆 2 之前混合完毕。

**核心并行洞察**：顺序性约束**仅针对作用于同一像素的圆之间**；如果两个圆覆盖的像素集合互不相交，它们之间不存在任何顺序依赖，可以完全独立并行处理。

初始 `cudaRenderer.cu` 采用“1 个 CUDA 线程负责 1 个圆”的映射方式，既未保护读-改-写临界区，也未控制多线程写入顺序。运行 `./render -r cuda rand10k` 时，画面中会出现随帧随机变化的水平撕裂条纹伪影。**任何不满足上述两条正确性不变量的提交，在 Part 3 中最高仅得 12 分。**

### 4.3 命令行参数、场景列表与评分标准

```text
Usage: ./render [options] scenename
Valid scenenames are: rgb, rgby, rand10k, rand100k, rand1M, biglittle, littlebig, pattern, micro2M,
                      bouncingballs, fireworks, hypnosis, snow, snowsingle
Program Options:
  -r  --renderer <cpuref/cuda>  Select renderer: ref or cuda (default=cuda)
  -s  --size  <INT>             Rendered image size: <INT>x<INT> pixels (default=1024)
  -b  --bench <START:END>       Run for frames [START,END) (default=[0,1))
  -c  --check                   Check correctness of CUDA output against CPU reference
  -i  --interactive             Render output to interactive display
  -f  --file  <FILENAME>        Output file name (FILENAME_xxxx.ppm) (default=output)
  -S  --Seed  <INT>             Random seed for scene generation (default=0)
  -?  --help                    This message
```

运行 `./checker.py` 将对 **8 个计分场景**执行正确性校验（`-c -s 1024`，RGB 单通道误差容忍度 `0.1f`，允许最多 5 个边界舍入差异像素，忽略 Alpha 通道）与性能对比（`-b 0:4 -s 1024`，取 3 次运行最小值对比官方 `render_ref` 耗时 $T_{\text{ref}}$）：

| Scene Name | 场景几何与负载特征 | 官方示例 $T_{\text{ref}}$ (ms) | 单场景分值 |
| :--- | :--- | :--- | :--- |
| `rgb` | 3 个半径 $0.3$ 的超大重叠圆 | 0.2622 | 9 分（2 正确 + 7 性能） |
| `rand10k` | 1 万个随机圆，半径 $r \in [0.02, 0.08]$ | 3.0658 | 9 分（2 正确 + 7 性能） |
| `rand100k` | 10 万个随机圆，半径 $r \in [0.02, 0.08]$ | 29.6144 | 9 分（2 正确 + 7 性能） |
| `pattern` | $16^2$ 红圆网格 + $31^2$ 黄圆网格（1217 圆） | 0.4043 | 9 分（2 正确 + 7 性能） |
| `snowsingle` | 10 万片飘雪（从 `snow.par` 加载，含查表与指数衰减着色） | 19.7155 | 9 分（2 正确 + 7 性能） |
| `biglittle` | 9000 个超大圆（$r=0.25$）+ 右下角聚集 1000 个小圆（$r=0.05$） | 15.2422 | 9 分（2 正确 + 7 性能） |
| `rand1M` | 100 万个随机圆，半径 $r \in [0.009, 0.014]$ | 230.4780 | 9 分（2 正确 + 7 性能） |
| `micro2M` | 200 万个极微圆，半径 $r = 0.001$（直径约 2 像素） | 439.9369 | 9 分（2 正确 + 7 性能） |

**评分规则总览**：
- **Part 1（SAXPY）**：5 分；
- **Part 2（Scan & Find Repeats）**：10 分；
- **Part 3 渲染器实现**：72 分（8 场景 $\times$ 9 分）。测试图像尺寸始终为 256 的倍数。每场景含 2 分正确性分与 7 分性能分（仅在正确时可得性能分）：
  - 若 $T \le 1.20 \cdot T_{\text{ref}}$，得 7 分满分；
  - 若 $T > 10 \cdot T_{\text{ref}}$，得 0 分性能分；
  - 若 $1.20 \cdot T_{\text{ref}} < T \le 10 \cdot T_{\text{ref}}$，按 $\lceil 7 \cdot T_{\text{ref}} / T \rceil$ 计算（参见 `render/checker.py`）。
- **实验报告（Write-up）**：全作业报告共 18 分（其中 Part 3 报告 13 分），需包含：（1）组员姓名与 SUNet ID；（2）完整分数表与测试机型；（3）问题分解及向 Block / Thread / Warp 的工作映射；（4）同步点设计；（5）降低通信与全局显存带宽需求的措施；（6）演进路线与曾尝试过但淘汰的方案分析。
- **额外加分（Extra Credit，最高 10 分）**：
  - 最高 5 分：显著超越官方 `render_ref` 性能并清晰阐述方法；
  - 最高 5 分：基于多核与 SIMD（Intrinsics / ISPC / pthreads）实现高质量纯 CPU 并行渲染器，并深入对比 CPU 与 GPU 实现差异。

官方 `render/refTimings.txt` 还记录了历史参考实现在 $512 \times 512$ 与 $1024 \times 1024$ 分辨率下相对于单线程 CPU 的单帧 `render()` 加速比参考数据：

| 场景 | $512 \times 512$ CPU Ref (ms) | $512 \times 512$ CUDA (ms / Speedup) | $1024 \times 1024$ CPU Ref (ms) | $1024 \times 1024$ CUDA (ms / Speedup) |
| :--- | :--- | :--- | :--- | :--- |
| `rgb` | 1.94 | 0.13 (14.9×) | 8.02 | 0.49 (16.4×) |
| `rgby` | 1.05 | 0.12 (8.8×) | 4.31 | 0.46 (9.4×) |
| `pattern` | 4.32 | 0.49 (8.8×) | 18.86 | 1.76 (10.7×) |
| `rand10k` | 208.40 | 5.86 (35.6×) | 882.75 | 21.26 (41.5×) |
| `rand100k` | 2084.03 | 60.47 (41.3×) | 8860.17 | 217.72 (40.7×) |
| `snowsingle` | 255.55 | 29.72 (8.6×) | 1006.35 | 113.96 (8.8×) |

### 4.4 官方工程提示与 CUDA 错误检测宏

官方在 README 中汇总了以下极具价值的工程提示：
1. **双轴并行性**：渲染存在**跨像素并行**与**跨圆并行**两条轴线，高性能解法通常在不同计算阶段同时利用这两条轴线。
2. **善用圆-盒相交检测工具**：`render/circleBoxTest.cu_inl` 提供了保守检测 `circleInBoxConservative` 与精确检测 `circleInBox`。
3. **善用 Shared Memory 前缀和工具**：`render/exclusiveScan.cu_inl` 提供了单 Block 内的片上独占前缀和 `sharedMemExclusiveScan`。**严格前提**：数组长度必须为 2 的幂次，**Block 内线程总数必须等于数组长度且 $\le 1024$**，且线性线程索引必须按 `threadIdx.y * blockDim.x + threadIdx.x` 计算以保证每 32 个相邻索引处于同一 Warp。
4. **消除 `shadePixel` 的重复全局访存**：原始 `shadePixel` 每次命中都对全局显存执行读-改-写。应在核函数中使用**局部寄存器累加器**累积像素颜色，待全部圆处理完毕后仅执行**一次**全局显存写回。
5. **先解决顺序性，再看原子性**：不要急于在全局显存上用原子操作造锁——先思考如何在并行分解中天然保证更新顺序，你往往会发现原子性冲突随之彻底消失。
6. **严防大场景显存溢出（OOM）**：`rand1M`（100 万圆）与 `micro2M`（200 万圆）若分配过大的全局临时缓冲区极易耗尽显存，而 CUDA 默认静默返回错误码。调试阶段应使用如下宏包裹**所有** CUDA API 调用：

```cpp
#define DEBUG

#ifdef DEBUG
#define cudaCheckError(ans) { cudaAssert((ans), __FILE__, __LINE__); }
inline void cudaAssert(cudaError_t code, const char *file, int line, bool abort=true)
{
   if (code != cudaSuccess)
   {
      fprintf(stderr, "CUDA Error: %s at %s:%d\n",
        cudaGetErrorString(code), file, line);
      if (abort) exit(code);
   }
}
#else
#define cudaCheckError(ans) ans
#endif
```

由于核函数启动本身不返回值，核函数内部错误（如越界访问）会在下一次同步或 API 调用时暴露，因此典型用法为：

```cpp
kernel<<<gridDim, blockDim>>>(a);
cudaCheckError( cudaDeviceSynchronize() );
```

提交作业时，将实验报告导出为 `writeup.pdf`，并运行 `sh create_submission.sh` 生成压缩包上传至 Gradescope（注意该脚本会执行 `make clean`）。

---

### 4.5 Part 3 官方核心源码与辅助工具（Verbatim Starter Code）

#### `render/circleRenderer.h` 与 `render/cudaRenderer.h`

```cpp
// render/circleRenderer.h
#ifndef __CIRCLE_RENDERER_H__
#define __CIRCLE_RENDERER_H__

struct Image;

// fireworks constants
#define NUM_FIREWORKS 15
#define NUM_SPARKS 20

typedef enum {
    CIRCLE_RGB,
    CIRCLE_RGBY,
    CIRCLE_TEST_10K,
    CIRCLE_TEST_100K,
    PATTERN,
    SNOWFLAKES,
    FIREWORKS, 
    HYPNOSIS, 
    BOUNCING_BALLS, 
    SNOWFLAKES_SINGLE_FRAME,
    BIG_LITTLE,
    LITTLE_BIG,
    CIRCLE_TEST_1M,
    MICRO_2M,
} SceneName;


class CircleRenderer {
public:
    virtual ~CircleRenderer() { };
    virtual const Image* getImage() = 0;
    virtual void setup() = 0;
    virtual void loadScene(SceneName name, int seed = 0) = 0;
    virtual void allocOutputImage(int width, int height) = 0;
    virtual void clearImage() = 0;
    virtual void advanceAnimation() = 0;
    virtual void render() = 0;
};

#endif
```

```cpp
// render/cudaRenderer.h
#ifndef __CUDA_RENDERER_H__
#define __CUDA_RENDERER_H__

#include "circleRenderer.h"

class CudaRenderer : public CircleRenderer {
 private:
  Image* image;
  SceneName sceneName;

  int numCircles;
  float* position;
  float* velocity;
  float* color;
  float* radius;

  float* cudaDevicePosition;
  float* cudaDeviceVelocity;
  float* cudaDeviceColor;
  float* cudaDeviceRadius;
  float* cudaDeviceImageData;

 public:
  CudaRenderer();
  virtual ~CudaRenderer();

  const Image* getImage();
  void setup();
  void loadScene(SceneName name, int seed = 0);
  void allocOutputImage(int width, int height);
  void clearImage();
  void advanceAnimation();
  void render();

  void shadePixel(int circleIndex, float pixelCenterX, float pixelCenterY,
                  float px, float py, float pz, float* pixelData);
};

#endif
```

#### `render/circleBoxTest.cu_inl`（官方圆-包围盒相交检测库）

```cpp
// circleInBoxConservative --
//
// Tests whether circle with center (circleX, circleY) and radius
// `circleRadius` *may intersect* the box defined by coordinates for
// its left and right sides, and top and bottom edges.  For
// efficiency, this is a conservative test.  If it returns 0, then the
// circle definitely does not intersect the box.  However a result of
// 1 does not imply an intersection actually exists.
// Note: For a valid Box, you will want to use boxR >= boxL and 
// boxT >= boxB. 
__device__ __inline__ int
circleInBoxConservative(
    float circleX, float circleY, float circleRadius,
    float boxL, float boxR, float boxT, float boxB)
{
    // expand box by circle radius. Test if circle center is in the expanded box.
    if ( circleX >= (boxL - circleRadius) &&
         circleX <= (boxR + circleRadius) &&
         circleY >= (boxB - circleRadius) &&
         circleY <= (boxT + circleRadius) ) {
        return 1;
    } else {
        return 0;
    }
}

// circleInBox --
//
// This is a true circle in box test. It is more expensive than the
// function circleInBoxConservative above, but its 1/0 result is a
// definitive result.
// Note: For a valid Box, you will want to use boxR >= boxL and 
// boxT >= boxB. 
__device__ __inline__ int
circleInBox(
    float circleX, float circleY, float circleRadius,
    float boxL, float boxR, float boxT, float boxB)
{
    // clamp circle center to box (finds the closest point on the box)
    float closestX = (circleX > boxL) ? ((circleX < boxR) ? circleX : boxR) : boxL;
    float closestY = (circleY > boxB) ? ((circleY < boxT) ? circleY : boxT) : boxB;

    // is circle radius less than the distance to the closest point on the box?
    float distX = closestX - circleX;
    float distY = closestY - circleY;

    if ( ((distX*distX) + (distY*distY)) <= (circleRadius*circleRadius) ) {
        return 1;
    } else {
        return 0;
    }
}
```

#### `render/exclusiveScan.cu_inl`（官方 Block 内 Shared Memory 独占前缀和）

```cpp
// REQUIREMENTS:
//  - Input array must have power-of-two length.
//  - Number of threads in the thread block must be the size of the array!
//  - SCAN_BLOCK_DIM is both the number of threads in the block (must be power of 2) 
//         and the number of elements that will be scanned.
//    Note: shared-memory exclusive scan works correctly only if SCAN_BLOCK_DIM <= 1024
//  - The parameter sScratch should be a pointer to an array with 2*SCAN_BLOCK_DIM elements
//  - The 3 arrays should be in shared memory.
//
// USAGE:
//   #define SCAN_BLOCK_DIM BLOCKSIZE
//   #include "exclusiveScan.cu_inl"
//   int linearThreadIndex = threadIdx.y * blockDim.x + threadIdx.x;
//   __shared__ uint prefixSumInput[BLOCKSIZE];
//   __shared__ uint prefixSumOutput[BLOCKSIZE];
//   __shared__ uint prefixSumScratch[2 * BLOCKSIZE];
//   sharedMemExclusiveScan(linearThreadIndex, prefixSumInput, prefixSumOutput, prefixSumScratch, BLOCKSIZE);

#define LOG2_WARP_SIZE 5U
#define WARP_SIZE (1U << LOG2_WARP_SIZE)

inline __device__ uint
warpScanInclusive(int threadIndex, uint idata, volatile uint *s_Data, uint size){
    const uint lane = threadIndex & 31;
    unsigned full = __activemask();
    unsigned mask = __ballot_sync(full, lane < size);
    // If this lane doesn't participate, exit before any masked syncs
    if ((mask & (1u << lane)) == 0) return 0;

    uint pos = 2 * threadIndex - (threadIndex & (size - 1));
    s_Data[pos] = 0;
    pos += size;
    s_Data[pos] = idata;
    __syncwarp(mask);

    for(uint offset = 1; offset < size; offset <<= 1) {
        uint val = s_Data[pos - offset];
        __syncwarp(mask);
        s_Data[pos] += val;
        __syncwarp(mask);
    }

    return s_Data[pos];
}

inline __device__ uint warpScanExclusive(int threadIndex, uint idata, volatile uint *sScratch, uint size){
    return warpScanInclusive(threadIndex, idata, sScratch, size) - idata;
}

__inline__ __device__ void
sharedMemExclusiveScan(int threadIndex, uint* sInput, uint* sOutput, volatile uint* sScratch, uint size)
{
    if (size > WARP_SIZE) {
        uint idata = sInput[threadIndex];

        // Bottom-level inclusive warp scan
        uint warpResult = warpScanInclusive(threadIndex, idata, sScratch, WARP_SIZE);

        // Save top elements of each warp for exclusive warp scan
        __syncthreads();

        if ( (threadIndex & (WARP_SIZE - 1)) == (WARP_SIZE - 1) )
            sScratch[threadIndex >> LOG2_WARP_SIZE] = warpResult;

        __syncthreads();

        if ( threadIndex < (SCAN_BLOCK_DIM / WARP_SIZE)) {
            uint val = sScratch[threadIndex];
            sScratch[threadIndex] = warpScanExclusive(threadIndex, val, sScratch, size >> LOG2_WARP_SIZE);
        }

        __syncthreads();

        sOutput[threadIndex] = warpResult + sScratch[threadIndex >> LOG2_WARP_SIZE] - idata;

    } else if (threadIndex < WARP_SIZE) {
        uint idata = sInput[threadIndex];
        sOutput[threadIndex] = warpScanExclusive(threadIndex, idata, sScratch, size);
    }
}
```

#### `render/cudaRenderer.cu`（核心常量定义、清屏、着色、初始错误渲染核函数与主机调度）

```cpp
struct GlobalConstants {
    SceneName sceneName;

    int numCircles;
    float* position;
    float* velocity;
    float* color;
    float* radius;

    int imageWidth;
    int imageHeight;
    float* imageData;
};

__constant__ GlobalConstants cuConstRendererParams;

__constant__ int    cuConstNoiseYPermutationTable[256];
__constant__ int    cuConstNoiseXPermutationTable[256];
__constant__ float  cuConstNoise1DValueTable[256];

#define COLOR_MAP_SIZE 5
__constant__ float  cuConstColorRamp[COLOR_MAP_SIZE][3];

#include "noiseCuda.cu_inl"
#include "lookupColor.cu_inl"

__global__ void kernelClearImageSnowflake() {
    int imageX = blockIdx.x * blockDim.x + threadIdx.x;
    int imageY = blockIdx.y * blockDim.y + threadIdx.y;

    int width = cuConstRendererParams.imageWidth;
    int height = cuConstRendererParams.imageHeight;

    if (imageX >= width || imageY >= height)
        return;

    int offset = 4 * (imageY * width + imageX);
    float shade = .4f + .45f * static_cast<float>(height-imageY) / height;
    float4 value = make_float4(shade, shade, shade, 1.f);

    *(float4*)(&cuConstRendererParams.imageData[offset]) = value;
}

__global__ void kernelClearImage(float r, float g, float b, float a) {
    int imageX = blockIdx.x * blockDim.x + threadIdx.x;
    int imageY = blockIdx.y * blockDim.y + threadIdx.y;

    int width = cuConstRendererParams.imageWidth;
    int height = cuConstRendererParams.imageHeight;

    if (imageX >= width || imageY >= height)
        return;

    int offset = 4 * (imageY * width + imageX);
    float4 value = make_float4(r, g, b, a);

    *(float4*)(&cuConstRendererParams.imageData[offset]) = value;
}

// shadePixel -- (CUDA device code)
__device__ __inline__ void
shadePixel(int circleIndex, float2 pixelCenter, float3 p, float4* imagePtr) {

    float diffX = p.x - pixelCenter.x;
    float diffY = p.y - pixelCenter.y;
    float pixelDist = diffX * diffX + diffY * diffY;

    float rad = cuConstRendererParams.radius[circleIndex];
    float maxDist = rad * rad;

    // circle does not contribute to the image
    if (pixelDist > maxDist)
        return;

    float3 rgb;
    float alpha;

    if (cuConstRendererParams.sceneName == SNOWFLAKES || cuConstRendererParams.sceneName == SNOWFLAKES_SINGLE_FRAME) {

        const float kCircleMaxAlpha = .5f;
        const float falloffScale = 4.f;

        float normPixelDist = sqrt(pixelDist) / rad;
        rgb = lookupColor(normPixelDist);

        float maxAlpha = .6f + .4f * (1.f-p.z);
        maxAlpha = kCircleMaxAlpha * fmaxf(fminf(maxAlpha, 1.f), 0.f);
        alpha = maxAlpha * exp(-1.f * falloffScale * normPixelDist * normPixelDist);

    } else {
        // simple: each circle has an assigned color
        int index3 = 3 * circleIndex;
        rgb = *(float3*)&(cuConstRendererParams.color[index3]);
        alpha = .5f;
    }

    float oneMinusAlpha = 1.f - alpha;

    // BEGIN SHOULD-BE-ATOMIC REGION
    // global memory read
    float4 existingColor = *imagePtr;
    float4 newColor;
    newColor.x = alpha * rgb.x + oneMinusAlpha * existingColor.x;
    newColor.y = alpha * rgb.y + oneMinusAlpha * existingColor.y;
    newColor.z = alpha * rgb.z + oneMinusAlpha * existingColor.z;
    newColor.w = alpha + existingColor.w;

    // global memory write
    *imagePtr = newColor;
    // END SHOULD-BE-ATOMIC REGION
}

// kernelRenderCircles -- (CUDA device code)
// Each thread renders a circle. Since there is no protection to
// ensure order of update or mutual exclusion on the output image, the
// resulting image will be incorrect.
__global__ void kernelRenderCircles() {

    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= cuConstRendererParams.numCircles)
        return;

    int index3 = 3 * index;

    // read position and radius
    float3 p = *(float3*)(&cuConstRendererParams.position[index3]);
    float  rad = cuConstRendererParams.radius[index];

    short imageWidth = cuConstRendererParams.imageWidth;
    short imageHeight = cuConstRendererParams.imageHeight;
    short minX = static_cast<short>(imageWidth * (p.x - rad));
    short maxX = static_cast<short>(imageWidth * (p.x + rad)) + 1;
    short minY = static_cast<short>(imageHeight * (p.y - rad));
    short maxY = static_cast<short>(imageHeight * (p.y + rad)) + 1;

    short screenMinX = (minX > 0) ? ((minX < imageWidth) ? minX : imageWidth) : 0;
    short screenMaxX = (maxX > 0) ? ((maxX < imageWidth) ? maxX : imageWidth) : 0;
    short screenMinY = (minY > 0) ? ((minY < imageHeight) ? minY : imageHeight) : 0;
    short screenMaxY = (maxY > 0) ? ((maxY < imageHeight) ? maxY : imageHeight) : 0;

    float invWidth = 1.f / imageWidth;
    float invHeight = 1.f / imageHeight;

    // for all pixels in the bounding box
    for (int pixelY=screenMinY; pixelY<screenMaxY; pixelY++) {
        float4* imgPtr = (float4*)(&cuConstRendererParams.imageData[4 * (pixelY * imageWidth + screenMinX)]);
        for (int pixelX=screenMinX; pixelX<screenMaxX; pixelX++) {
            float2 pixelCenterNorm = make_float2(invWidth * (static_cast<float>(pixelX) + 0.5f),
                                                 invHeight * (static_cast<float>(pixelY) + 0.5f));
            shadePixel(index, pixelCenterNorm, p, imgPtr);
            imgPtr++;
        }
    }
}

void
CudaRenderer::setup() {
    // ... 查询 GPU 信息并拷贝场景数据至 Global Memory 与 Constant Memory ...
    cudaMalloc(&cudaDevicePosition, sizeof(float) * 3 * numCircles);
    cudaMalloc(&cudaDeviceVelocity, sizeof(float) * 3 * numCircles);
    cudaMalloc(&cudaDeviceColor, sizeof(float) * 3 * numCircles);
    cudaMalloc(&cudaDeviceRadius, sizeof(float) * numCircles);
    cudaMalloc(&cudaDeviceImageData, sizeof(float) * 4 * image->width * image->height);

    cudaMemcpy(cudaDevicePosition, position, sizeof(float) * 3 * numCircles, cudaMemcpyHostToDevice);
    cudaMemcpy(cudaDeviceVelocity, velocity, sizeof(float) * 3 * numCircles, cudaMemcpyHostToDevice);
    cudaMemcpy(cudaDeviceColor, color, sizeof(float) * 3 * numCircles, cudaMemcpyHostToDevice);
    cudaMemcpy(cudaDeviceRadius, radius, sizeof(float) * numCircles, cudaMemcpyHostToDevice);

    GlobalConstants params;
    params.sceneName = sceneName;
    params.numCircles = numCircles;
    params.imageWidth = image->width;
    params.imageHeight = image->height;
    params.position = cudaDevicePosition;
    params.velocity = cudaDeviceVelocity;
    params.color = cudaDeviceColor;
    params.radius = cudaDeviceRadius;
    params.imageData = cudaDeviceImageData;

    cudaMemcpyToSymbol(cuConstRendererParams, &params, sizeof(GlobalConstants));

    int* permX; int* permY; float* value1D;
    getNoiseTables(&permX, &permY, &value1D);
    cudaMemcpyToSymbol(cuConstNoiseXPermutationTable, permX, sizeof(int) * 256);
    cudaMemcpyToSymbol(cuConstNoiseYPermutationTable, permY, sizeof(int) * 256);
    cudaMemcpyToSymbol(cuConstNoise1DValueTable, value1D, sizeof(float) * 256);

    float lookupTable[COLOR_MAP_SIZE][3] = {
        {1.f, 1.f, 1.f}, {1.f, 1.f, 1.f},
        {.8f, .9f, 1.f}, {.8f, .9f, 1.f}, {.8f, 0.8f, 1.f},
    };
    cudaMemcpyToSymbol(cuConstColorRamp, lookupTable, sizeof(float) * 3 * COLOR_MAP_SIZE);
}

void
CudaRenderer::render() {
    dim3 blockDim(256, 1);
    dim3 gridDim((numCircles + blockDim.x - 1) / blockDim.x);

    kernelRenderCircles<<<gridDim, blockDim>>>();
    cudaDeviceSynchronize();
}
```

#### `render/benchmark.cu` 正确性判定核心逻辑

```cpp
static void compare_images(const Image* ref_image, const Image* cuda_image) {
    int mismatch_count = 0;
    if (ref_image->width != cuda_image->width || ref_image->height != cuda_image->height) {
        exit(1);
    }
    for (int i = 0; i < 4 * ref_image->width * ref_image->height; i++) {
        // Compare with floating point error tolerance of 0.1f and ignore alpha
        if ((!isfinite(cuda_image->data[i]) || fabs(ref_image->data[i] - cuda_image->data[i]) > 0.1f) && i%4 != 3) {
            mismatch_count++;
            int j = i/4;
            printf("Mismatch detected at pixel [%d][%d], value = %f, expected %f ...\n",
                   j/cuda_image->width, j%cuda_image->width,
                   cuda_image->data[i], ref_image->data[i]);
        }
        // Ignore 5 errors - may come up because of rounding in distance calculation
        if (mismatch_count > 5) {
            printf("ERROR : Mismatch detected between reference and actual\n");
            exit(1);
        }
    }
    printf("***************** Correctness check passed **************************\n");
}
```
