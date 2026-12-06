本页为 Stanford CS149（Parallel Computing）官方编程作业 **Assignment 3: A Simple CUDA Renderer**（原版截止时间：10 月 30 日周四 23:59 PST；满分 **100 分**，另含最高 **10 分**额外加分）的完整中文精译与官方初始代码（Starter Code）全量走读。全篇严格忠实于上游 `README.md` 与 `cloud_readme.md`，涵盖 **Part 1（CUDA SAXPY 热身，5 分）**、**Part 2（并行独占前缀和 Exclusive Scan 与 `find_repeats`，10 分）** 以及 **Part 3（高性能并行半透明圆渲染器，代码 72 分 + 报告 13 分；全作业写作共 18 分）**。如需对照算法推导、Tile 分块架构设计与交互演示，可随时切换至 **[交互精学版 →](../guide/lab-asst3/)**，并配合前置课程 **[Lecture 07：GPU 架构与 CUDA](../lec07-gpuarch/)** 与 **[Lecture 08：数据并行与 Scan 原语](../lec08-dataparallel/)** 一同研读。

![Assignment 3：CUDA 并行半透明圆渲染器效果预览](https://raw.githubusercontent.com/stanford-cs149/asst3/master/handout/teaser.jpg)

---

## 作业总览（Overview）

在本作业中，你将使用 **CUDA** 编写一个用于绘制彩色圆形的并行渲染器（Parallel Renderer）。尽管这个渲染器本身的几何与着色模型非常简洁，但要将其高效并行化，你必须设计并实现能够在 GPU 上并行构造与操作的高效数据结构。

这是一项极具挑战性的作业，课程组建议你尽早动手。**说真的，强烈建议你尽早开始。** 祝你好运！

---

## 环境配置与参考资料（Environment Setup）

1. 本作业的最终实验结果（即所有性能基准测试数据）需在 **Amazon Web Services（AWS）** 的 GPU 虚拟机实例上采集。请严格按照下方收录的 `cloud_readme.md` 指南完成云端测试机的创建与环境配置。
2. 使用如下命令从课程 GitHub 仓库克隆本作业的初始代码（Starter Code）：

```bash
git clone https://github.com/stanford-cs149/asst3
```

### 官方推荐参考文档

- **CUDA C 编程指南**：[CUDA C Programming Guide（PDF 版）](http://docs.nvidia.com/cuda/pdf/CUDA_C_Programming_Guide.pdf) 或 [CUDA C Programming Guide（Web 版）](https://docs.nvidia.com/cuda/cuda-c-programming-guide/) 是学习 CUDA 编程的绝佳权威手册。网络上（直接搜索即可）与 [NVIDIA 开发者文档站](http://docs.nvidia.com/cuda/) 也提供了丰富的 CUDA 教程和 SDK 示例；此外，课程组特别推荐免费的 Udacity 课程 [Introduction to Parallel Programming in CUDA](https://www.udacity.com/blog/2014/01/update-on-udacity-cs344-intro-to.html)。
- **NVIDIA T4 硬件规格速查**：[CUDA C Programming Guide — Compute Capabilities 中的 Table 21](https://docs.nvidia.com/cuda/cuda-c-programming-guide/#compute-capabilities) 是极佳的参数速查表，列出了每个线程块（Thread Block）的最大 CUDA 线程数、线程块各维度上限、共享内存（Shared Memory）容量等关键限制。本作业使用的 **NVIDIA T4 / T4G GPU** 支持 **CUDA Compute Capability 7.5**（Turing 架构）。
- **C++ 语言参考**：如果你对 C++ 特性存在疑问（例如 `virtual` 关键字的确切含义），推荐查阅 [C++ Super-FAQ](https://isocpp.org/faq)——它由 C++ 语言创始人 Bjarne Stroustrup 参与撰写，兼具深度与可读性。

### AWS 云端虚拟机配置指南（`cloud_readme.md` 全文）

为了进行性能测试，你需要在 Amazon Web Services（AWS）的虚拟机实例上运行本作业。课程会发放（或已发放）学生算力代金券用于抵扣账单。以下是 AWS 环境的完整搭建步骤。

> **重要提示（NOTE）**：每天结束工作后，请务必**关闭**（SHUT DOWN）你的 AWS 实例，避免整夜运行把学生配额消耗殆尽！

#### 1. 创建 AWS EC2 虚拟机实例

1. 登录 [AWS EC2 控制台](https://us-west-2.console.aws.amazon.com/ec2/home?region=us-west-2#Home)。在页面右上角确认当前所选区域（Region）与你申请 GPU 配额的区域完全一致（该区域从 `us-west-2`、`ap-northeast-1`、`ap-northeast-2` 中随机分配）。
2. 点击 **`Launch instance`** 按钮开始创建虚拟机。
3. 在镜像选择区点击 **`Browse more AMIs`**。
4. 切换到 **`Community AMIs`** 标签页，搜索并选择镜像：
   `Deep Learning ARM64 Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04) 20250613`
5. 在实例规格中选择 **`g5g.xlarge`**。
6. 在存储配置中，将根卷（Volume）容量修改为 **65 GiB**，以容纳本作业所需安装的各类依赖包。
7. 你需要密钥对（Key Pair）来访问实例。在 `Key pair (login)` 区域点击 **`Create a new key pair`** 并自定义名称，浏览器会自动下载 `<key_name>.pem` 私钥文件到本地，用于后续 SSH 登录。
8. 核对全部配置细节后，点击启动实例。
9. 实例创建完成后即可通过 **SSH** 登录。在实例详情页点击 **`Connect`** 按钮并切至 **SSH** 标签页获取公网 IPv4 DNS 名称（实例刚启动时需要稍候片刻才会分配到公网 IP）。先修改私钥权限：`chmod 400 path/to/key_name.pem`，随后运行：

```bash
ssh -i path/to/key_name.pem ubuntu@<public_dns_name>
```

> **警告（WARNING）**：如果在创建实例后、配置过程中需要暂时离开，请务必先将其关机。让实例持续空转会迅速耗尽课程配额，甚至产生额外费用。

#### 2. 验证与配置虚拟机软件环境

1. 镜像默认已预装 CUDA。运行 `nvidia-smi` 检查驱动与 CUDA 版本，你应看到 **CUDA Version: 12.8** 以及目标 GPU 型号 **NVIDIA T4G**（15360 MiB 显存）：

```text
$ nvidia-smi
Thu Oct 23 18:22:32 2025
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 570.133.20             Driver Version: 570.133.20     CUDA Version: 12.8     |
|-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA T4G                     On  |   00000000:00:1F.0 Off |                    0 |
| N/A   53C    P8             13W /   70W |       0MiB /  15360MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
```

2. 安装本作业编译与渲染所需的 FreeGLUT 开发库：

```bash
sudo apt-get update && sudo apt-get install freeglut3-dev -y
```

3. 克隆 `asst3` 代码仓库并开始开发：

```bash
git clone https://github.com/stanford-cs149/asst3.git
```

#### 3. 从 AWS 拉回代码与安全关机

课程组强烈建议创建**私有（Private）Git 仓库**来管理你的作业代码，既能降低代码丢失风险，也方便追踪历史优化版本。或者，也可以在本地终端使用 `scp` 从远程实例拷贝文件：

```bash
scp -i <path-to-your-private-key> lightsail-user@<instance-IP-addr>:/path/to/file /path/to/local_file
```

使用完毕后，可在 AWS 网页控制台点击停止实例（"stop computer"），或在虚拟机终端直接执行以下命令关机：

```bash
sudo shutdown -h now
```

---

## Part 1：CUDA 热身练习 1 —— SAXPY（5 分）

为了熟悉 CUDA 程序的基本结构与主机/设备内存管理，你的第一个热身任务是用 CUDA 重新实现 [Assignment 1](../lab-asst1/) 中的 SAXPY 函数（Single-Precision $A \cdot X + Y$）。本部分的初始代码位于仓库的 `/saxpy` 目录。你可以在 `/saxpy` 目录下运行 `make` 和 `./cudaSaxpy` 来编译并执行程序。

### 任务要求与异步计时陷阱

请在 `saxpy/saxpy.cu` 的 `saxpyCuda` 函数中补全 SAXPY 的完整 CUDA 实现：
1. 在执行计算之前，先在 GPU 设备全局内存（Device Global Memory）中为输入输出数组分配缓冲区，并将主机端数组 `X`、`Y` 与 `result` 的内容拷贝至 CUDA 设备内存；
2. 启动 CUDA 核函数（Kernel）执行并行计算；
3. 待 CUDA 计算完成后，将结果数组从设备内存拷贝回主机内存（Host Memory），并释放设备缓冲区。

关于 `cudaMemcpy` 的详细定义，请查阅 CUDA C Programming Guide（Web 版）第 3.2.2 节，或阅读初始代码注释中推荐的 [NVIDIA CUDA 入门教程](https://devblogs.nvidia.com/easy-introduction-cuda-c-and-c/)。

作为本部分实现的一部分，你还需要在 `saxpyCuda` 中围绕 CUDA 核函数调用添加计时代码。修改完成后，程序应同时测量两组执行时间：

- **端到端总时间（初始代码已提供）**：测量将输入数据拷贝到 GPU、执行核函数以及将结果数据拷回 CPU 的**整个过程**耗时。
- **纯核函数执行时间（需自行补充）**：**仅**测量 GPU 运行核函数本身所耗费的时间，**不包含** CPU 到 GPU 或 GPU 到 CPU 的任何数据传输时间。

**添加第二组计时代码时务必小心异步执行语义**：默认情况下，CUDA 核函数在 GPU 上的执行相对于发起调用的 CPU 主应用线程是**异步**（Asynchronous）的。例如，如果你写出下面这样的计时代码：

```cpp
double startTime = CycleTimer::currentSeconds();
saxpy_kernel<<<blocks, threadsPerBlock>>>(N, alpha, device_x, device_y, device_result);
double endTime = CycleTimer::currentSeconds();
```

你会测出一个“快得离谱”的核函数执行时间——因为这段代码仅仅测量了 CPU 端发起内核启动 API 调用本身的开销，而根本没有等待 GPU 真正执行完计算！

因此，必须在核函数调用之后紧跟一次 `cudaDeviceSynchronize()` 调用，阻塞等待 GPU 上所有先前提交的 CUDA 工作全部完成。只有当 GPU 上全部在途任务执行结束时，`cudaDeviceSynchronize()` 才会返回。值得注意的是，在 `cudaMemcpy()` 将数据传往 GPU 之后并不需要再调用 `cudaDeviceSynchronize()` 来确保传输完成，因为在本作业的使用条件下，`cudaMemcpy()` 是同步阻塞的（如需深入了解 CUDA API 同步行为，可参阅 [CUDA Runtime API Sync Behavior 官方文档](https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html#api-sync-behavior__memcpy-sync)）。正确的纯核函数计时写法如下：

```cpp
double startTime = CycleTimer::currentSeconds();
saxpy_kernel<<<blocks, threadsPerBlock>>>(N, alpha, device_x, device_y, device_result);
cudaDeviceSynchronize();
double endTime = CycleTimer::currentSeconds();
```

同理，在测量包含 H2D 与 D2H 数据搬运的端到端总时间时，位于将结果拷回 CPU 的 `cudaMemcpy()` 之后的最终计时器之前，同样**不需要**调用 `cudaDeviceSynchronize()`，因为 `cudaMemcpy()` 在拷贝彻底完成前不会返回调用线程。

### Part 1 思考题（需在报告中作答）

- **Question 1**：与你在 Assignment 1 Program 5 中测得的串行 CPU 版 SAXPY 相比，GPU 版本的性能表现如何？
- **Question 2**：对比并解释两组计时器（仅测核函数执行 vs. 测量包含主机与 GPU 间往返数据搬运在内的完整流程）所给出的耗时与带宽差异。你观测到的带宽数值是否与机器各个硬件组件的标称带宽**大致**吻合？
  > **提示**：请自行上网查阅 NVIDIA T4 GPU 的显存带宽规格（参考资料：[NVIDIA T4 Tensor Core Datasheet PDF](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet-951643.pdf)）。AWS 实例上内存总线的预期实测带宽约为 **5.3 GB/s**，并不等于 16 通道 [PCIe 3.0](https://en.wikipedia.org/wiki/PCI_Express) 的理论峰值带宽。多种因素会制约总线达到峰值，包括 CPU 主板芯片组性能，以及作为传输源的主机 CPU 内存是否属于**锁页内存（Pinned Host Memory）**——使用锁页内存可让 GPU 通过 DMA 直接访问物理内存，无需经过虚拟内存地址翻译。如有兴趣，可延伸阅读 [Optimizing Host-Device Data Communication I: Pinned Host Memory](https://kth.instructure.com/courses/12406/pages/optimizing-host-device-data-communication-i-pinned-host-memory)。

### Part 1 官方 Starter Code 走读

#### `saxpy/main.cpp`

主程序默认分配 1 亿（`100 * 1000 * 1000`）个单精度浮点数，打印 GPU 硬件信息后连续执行 3 次 `saxpyCuda` 计时测试：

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

重点留意 `saxpy_kernel` 的一维线程索引映射与越界保护 `if (index < N)`，以及 `saxpyCuda` 中的四处 `CS149 TODO` 标注：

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
    // *one the GPU*.  You should allocate these pointers via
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

## Part 2：CUDA 热身练习 2 —— 并行前缀和（Parallel Prefix-Sum，10 分）

现在你已经熟悉了 CUDA 程序的基本结构与布局。作为第二个热身练习，你需要设计并实现函数 `find_repeats` 的并行版本：给定一个整数列表 `A`，返回所有满足 `A[i] == A[i+1]` 的索引 `i` 构成的有序列表。

例如，给定输入数组 `{1,2,2,1,1,1,3,5,3,3}`，程序应当输出数组 `{1,3,4,8}`。

### 独占前缀和（Exclusive Prefix Sum）

本作业要求你先实现并行的**独占前缀和**（Exclusive Prefix Sum / Exclusive Scan）操作，再基于它完成 `find_repeats`。

独占前缀和接收一个输入数组 `A`，生成一个新数组 `output`，其中每个位置 `i` 存放的是输入数组中位于 `A[i]` **之前**（不含 `A[i]` 本身）的所有元素之和：

$$\text{output}[i] = \sum_{k=0}^{i-1} A[k], \quad \text{output}[0] = 0$$

例如，给定数组 `A = {1, 4, 6, 8, 2}`，其独占前缀和的输出为 `output = {0, 1, 5, 11, 19}`。

下面这段类 C 伪代码给出了迭代版的并行扫描（Blelloch Scan）算法，其中 `parallel_for` 表示可以并行展开的循环。这与课堂 [Lecture 08（Slide 17）](https://gfxcourses.stanford.edu/cs149/fall25/lecture/dataparallel/slide_17) 讲授的算法完全一致（参见本教材 [Lecture 08 精译](../lec08-dataparallel/)）：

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

请使用上述算法在 CUDA 上实现并行前缀和。你必须在 `scan/scan.cu` 中完成 `exclusive_scan` 函数。该实现同时包含主机端（Host）代码与设备端（Device）代码，并需要多次启动 CUDA 核函数（分别对应上述伪代码中的每一次 `parallel_for` 循环）。

> **注意（Note）**：在初始代码中，上述参考扫描算法假设输入数组的长度 `N` 为 **2 的幂次**。在 `cudaScan` 封装函数中，我们通过在 GPU 上分配缓冲区时将输入长度向上取整至下一个 2 的幂次来解决非 2 的幂次输入问题；但计算结束后，框架只会从 GPU 缓冲区中拷回前 `N` 个元素到 CPU 缓冲区。这一约定能够显著简化你的 CUDA 实现。

编译 `/scan` 目录会生成可执行文件 `cudaScan`，其命令行选项如下：

```text
Usage: ./cudaScan [options]

Program Options:
  -m  --test <TYPE>      Run specified function on input.  Valid tests are: scan, find_repeats (default: scan)
  -i  --input <NAME>     Run test on given input type. Valid inputs are: ones, random (default: random)
  -n  --arraysize <INT>  Number of elements in arrays
  -t  --thrust           Use Thrust library implementation
  -?  --help             This message
```

### 基于前缀和实现 `find_repeats`（Implementing "Find Repeats" Using Prefix Sum）

完成 `exclusive_scan` 后，请在 `scan/scan.cu` 中实现 `find_repeats` 函数。你需要编写额外的设备端核函数，并结合一次或多次 `exclusive_scan()` 调用。你的代码应将重复元素索引列表写入传入的输出指针（位于设备显存中），并返回输出列表的长度。

在 `find_repeats` 中调用你自己的 `exclusive_scan` 时，请牢记 `start` 数组的内容会被拷贝到 `output` 数组中（或若你实现了原地扫描，需注意前置拷贝约定）；同时，传给 `exclusive_scan` 的数组指针均假定位于**设备显存**（device memory）中。

### 评分标准、关键性能陷阱与测试框架

**评分方式（Grading）**：评测脚本会在随机输入数组上测试你代码的正确性与性能。

下方给出了官方在 K80 GPU 上运行简单 CUDA 实现得到的参考分数表示例。要检查你的 `scan` 与 `find_repeats` 实现的正确性与性能得分，请分别运行 **`./checker.py scan`** 和 **`./checker.py find_repeats`**。脚本会输出如下格式的对照表；你的得分完全取决于代码在正确前提下的运行性能。要获得满分，你的代码性能必须在官方参考解的 **20% 以内**（即 $T \le 1.20 \cdot T_{\text{ref}}$；结合 `scan/checker.py`，两个测试各占 5 分，分别在 4 档规模下各占 `1.25` 分，若超出 1.20 倍阈值则按 $1.25 \cdot T_{\text{ref}} / T$ 折算，结果错误则得 0 分）。

```text
-------------------------
Scan Score Table:
-------------------------
-------------------------------------------------------------------------
| Element Count   | Ref Time        | Student Time    | Score           |
-------------------------------------------------------------------------
| 1000000         | 0.766           | 0.143 (F)       | 0               |
| 10000000        | 8.876           | 0.165 (F)       | 0               |
| 20000000        | 17.537          | 0.157 (F)       | 0               |
| 40000000        | 34.754          | 0.139 (F)       | 0               |
-------------------------------------------------------------------------
|                                   | Total score:    | 0/5             |
-------------------------------------------------------------------------
```

**唯一需要注意的性能诀窍**：本部分的核心目的是加强 CUDA 编程练习与数据并行思维，而非深度性能调优。直接将上述算法伪代码移植到 CUDA 几乎无需任何底层调优即可拿满性能分。不过，有一个关键陷阱必须避开：一种朴素写法是在外层循环的每一次迭代中都启动 $N$ 个 CUDA 线程，再在核函数内部用条件分支判断哪些线程需要真正干活——**这种实现性能会非常糟糕！**（试想上扫阶段最外层的最后一次迭代：总共只有 2 个线程需要执行加法！）一个能拿满分的实现应当精确地**只为最内层 `parallel_for` 循环的每一次有效迭代启动 1 个 CUDA 线程**。

**测试框架（Test Harness）**：为了便于调试，测试程序默认运行在每次执行都相同的伪随机数组（或通过 `-i ones` 使用全 1 数组）上；传入参数 `-i random` 则会在随机数组上测试——正式评分时会启用该参数。课程组鼓励你构造更多边界输入来充分验证实现，也可以使用 `-n <size>` 选项调整输入数组长度。

传入 `--thrust` 参数可以运行 [Thrust 库](http://thrust.github.io/)内置的 [exclusive scan](https://docs.nvidia.com/cuda/archive/12.2.2/thrust/index.html?highlight=group%20prefix%20sums#prefix-sums) 实现作为性能对照。**任何能够写出性能与 Thrust 相媲美的实现，可获得最高 2 分的额外加分（Extra Credit）。**

### Part 2 官方 Starter Code 走读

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



void printCudaInfo()
{
    int deviceCount = 0;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);

    printf("---------------------------------------------------------\n");
    printf("Found %d CUDA devices\n", deviceCount);

    for (int i=0; i<deviceCount; i++)
    {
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

#### `scan/main.cpp` 核心 CPU 参考实现

`scan/main.cpp` 提供了用于正确性校验的串行 CPU 参考实现（取消注释 `#define PARALLEL 1` 还可逐阶段调试 Blelloch Scan 的中间结果）：

```cpp
void cpu_exclusive_scan(int* start, int* end, int* output) {

//#define PARALLEL 1
#ifdef PARALLEL

    // note to students: this C code can be helpful when debugging the
    // output of intermediate steps of your CUDA segmented scan.
    // Uncomment the line above to use it as a reference.
  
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

## Part 3：简易圆渲染器（A Simple Circle Renderer，85 分）

现在重头戏正式登场！

初始代码的 `/render` 目录包含一个用于绘制彩色圆形的渲染器。请先编译代码，并执行如下命令运行渲染器：`./render -r cpuref rgb`。程序将输出一张包含三个圆的图像 `output_0000.ppm`。接着运行 `./render -r cpuref snow`，输出图像则会变成飘雪场景。在 macOS 上可以通过系统自带的「预览（Preview）」直接打开 PPM 图像；在 Windows 上则可能需要下载专门的图像查看器。

> **提示**：你也可以使用 `-i` 选项将渲染输出直接发送到屏幕显示，而非写入文件（例如在 `snow` 场景中，你会看到雪花飘落的实时动画）。不过，使用交互模式需要配置从远程服务器到本地机器的 X-Windows 转发（可参考 [这篇指南](http://atechyblog.blogspot.com/2014/12/google-cloud-compute-x11-forwarding.html) 或 [这个 Stack Overflow 问答](https://stackoverflow.com/questions/25521486/x11-forwarding-from-debian-on-google-compute-engine)）。

初始代码包含两套渲染器实现：
- `refRenderer.cpp`：单线程串行 C++ 参考实现；
- `cudaRenderer.cu`：官方提供的**错误**并行 CUDA 实现。

### 渲染器概览（Renderer Overview）

建议先通读 `refRenderer.cpp` 中的参考实现以熟悉整个渲染器代码库的结构：
- **`setup`**：在渲染第一帧之前被调用。在你的 CUDA 加速渲染器中，所有初始化操作（如分配显存缓冲区、拷贝常量数据等）都应放在这里。
- **`render`**：每帧都会被调用，负责将所有圆形绘制到输出图像中。
- **`advanceAnimation`**：每帧同样会被调用一次，负责更新圆的位置与速度。本作业中**无需修改 `advanceAnimation`**。

渲染器接收一个圆形数组（包含每个圆的 3D 位置、速度、半径和颜色）作为输入。每帧渲染的基本串行算法如下：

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

下图展示了通过**点在圆内检测**（Point-in-Circle Test）计算圆对像素覆盖关系的基本算法。请注意：只有当某个像素的**中心点**落在圆内部时，该圆才会对该输出像素产生颜色贡献。

![点在圆内覆盖判定示意图：计算圆对输出图像贡献的基础算法——先测试圆的屏幕包围盒内所有像素，仅当像素中心点（黑点）位于圆内时才判定该像素被圆覆盖（图中以红点标出），随后仅对被覆盖的像素计算并混合该圆的颜色贡献](https://raw.githubusercontent.com/stanford-cs149/asst3/master/handout/point_in_circle.jpg)

本渲染器有一个至关重要的细节：它绘制的是**半透明（Semi-Transparent）**圆形。因此，任意一个像素的最终颜色并非由单个圆决定，而是所有覆盖该像素的半透明圆依次**混合**（Blend）各自贡献的结果（对应上方伪代码中的 `blend contribution` 步骤）。渲染器使用红（R）、绿（G）、蓝（B）与不透明度（Alpha）组成的四元组（RGBA）表示圆的颜色：$\alpha = 1$ 代表完全不透明，$\alpha = 0$ 代表完全透明。要将颜色为 $(C_r, C_g, C_b, C_\alpha)$ 的半透明圆叠加绘制到当前颜色为 $(P_r, P_g, P_b)$ 的像素之上，渲染器采用如下混合公式：

$$\text{result}_r = C_\alpha \cdot C_r + (1.0 - C_\alpha) \cdot P_r$$

$$\text{result}_g = C_\alpha \cdot C_g + (1.0 - C_\alpha) \cdot P_g$$

$$\text{result}_b = C_\alpha \cdot C_b + (1.0 - C_\alpha) \cdot P_b$$

```text
   result_r = C_alpha * C_r + (1.0 - C_alpha) * P_r
   result_g = C_alpha * C_g + (1.0 - C_alpha) * P_g
   result_b = C_alpha * C_b + (1.0 - C_alpha) * P_b
```

（在实际参考代码 `refRenderer.cpp` 与 `cudaRenderer.cu` 中，Alpha 通道同时按 $\text{result}_\alpha = C_\alpha + P_\alpha$ 累加，但正确性比对脚本忽略 Alpha 通道。）

请注意，半透明合成操作**不满足交换律**（物体 X 叠在 Y 之上，与物体 Y 叠在 X 之上的视觉效果截然不同）。因此，渲染器必须严格遵循应用程序提供的圆顺序进行绘制（你可以假定应用程序已经按深度从远到近排好顺序）。例如，在下方的对比图中，蓝色圆叠在绿色圆之上，绿色圆叠在红色圆之上：左图按照正确输入顺序绘制，右图打乱了绘制顺序，导致最终图像完全错误。

![半透明圆绘制顺序对比示意图：渲染器必须小心生成与按应用输入顺序逐个串行绘制完全一致的输出图像](https://raw.githubusercontent.com/stanford-cs149/asst3/master/handout/order.jpg)

### CUDA 渲染器现状（CUDA Renderer）

在通过参考代码熟悉了圆渲染算法之后，请研读 `cudaRenderer.cu` 中提供的初始 CUDA 渲染器实现。你可以通过命令行选项 `--renderer cuda`（或简写 `-r cuda`）运行 CUDA 版渲染器。

初始的 CUDA 实现采用**跨圆并行**策略，将每个输入圆分配给一个独立的 CUDA 线程。尽管该实现完整地编写了圆渲染的数学计算，但它存在严重的并发错误，这正是你需要在本作业中修复的核心问题：具体而言，当前实现既**没有保证图像更新是原子操作**，也**没有维持所要求的图像更新顺序**（顺序性要求详见下文）。

### 渲染器两大核心不变量（Renderer Requirements）

你的并行 CUDA 渲染器必须严格维持以下两条在串行实现中天然成立的不变量（Invariants）：

1. **原子性（Atomicity）**：所有图像像素更新操作都必须是原子的。完整的临界区包括：读取像素的 4 个 32 位浮点数（该像素当前的 RGBA 颜色）、将当前圆的贡献与现有像素值混合、再将新的像素颜色写回显存。
2. **顺序性（Order）**：渲染器必须严格按照**圆的输入顺序**（Circle Input Order）对图像像素执行更新。也就是说，如果圆 1 和圆 2 同时对像素 $P$ 产生贡献，那么圆 1 对像素 $P$ 的所有更新必须先于圆 2 对像素 $P$ 的更新生效。如前所述，保持顺序性是正确渲染半透明圆形的必要条件（同时它对现代图形系统还有诸多其他重要意义，如果你好奇，欢迎找 Kayvon 探讨）。**一个至关重要的观察是：顺序性的定义仅约束作用于同一个像素的更新顺序。** 因此，如下图所示，凡是不会覆盖同一个像素的圆之间不存在任何顺序依赖，完全可以彼此独立地并行处理。

![像素级顺序依赖示意图：圆 1、2、3 对重叠区域像素的颜色贡献必须严格按照输入顺序依次混合，而不重叠区域可独立并行](https://raw.githubusercontent.com/stanford-cs149/asst3/master/handout/dependencies.jpg)

由于初始 CUDA 实现对原子性与顺序性均未做任何保障，当你用它在 `rgb` 和多圆场景上运行时，立刻就能直观看到违规带来的后果：画面中会出现明显的水平条纹撕裂伪影（见下图底部），且这些条纹在每一帧都会随机跳动。

![缺少原子性与保序保证导致的渲染错误：画面底部出现明显的帧缓冲区竞态水平条纹伪影](https://raw.githubusercontent.com/stanford-cs149/asst3/master/handout/bug_example.jpg)

### 你需要完成的工作（What You Need To Do）

**你的目标是编写尽可能快且完全正确的 CUDA 渲染器实现。** 你可以采用任何你认为合适的并行算法与数据结构，但必须严格满足上述原子性与顺序性两大要求。**任何未能同时满足这两条要求的提交，在 Part 3 中最高仅得 12 分**——毕竟官方初始代码本身就已经给出了这样一个错误版本！

最佳起步方式是通读 `cudaRenderer.cu`，亲眼确认它**为什么**不满足正确性要求——特别是 `CudaRenderer::render` 如何启动 `kernelRenderCircles` 核函数（全部核心渲染逻辑都在 `kernelRenderCircles` 中）。为了直观看到违反上述两条约束的视觉后果，请先执行 `make` 编译程序，运行 `./render -r cuda rand10k` 查看含 1 万个圆的渲染输出（即上方示意图中底部所示的错乱图像），再运行 `./render -r cpuref rand10k` 与正确的串行参考结果进行对比。

课程组推荐按以下三步推进你的设计与优化：

1. 首先重写 CUDA 初始代码，使其在并行执行下**逻辑完全正确**（我们推荐采用**不需要锁或互斥同步**的并行分解思路）；
2. 接着分析并定位你这个正确基线版本的**性能瓶颈**所在；
3. 到了这一步，本作业真正精彩的算法设计思考才刚刚开始……（提示：`circleBoxTest.cu_inl` 中为你提供的圆-矩形盒相交检测函数是你的得力助手，强烈鼓励使用这些子程序。）

`./render` 的完整命令行选项如下：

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
  -?  --help                    This message
```

**正确性校验与自动评分脚本（Checker Code）**：为了便于验证结果正确性，`render` 提供了方便的 `--check`（`-c`）选项。它会同时运行单线程 CPU 参考渲染器与你的 CUDA 渲染器，并逐像素比对输出图像以验证正确性，同时打印 CUDA 渲染器的耗时。

本作业共提供 **8 个计分圆形场景数据集**；要获得满分，你的代码必须通过全部正确性测试。在 `/render` 目录下运行 **`./checker.py`**（注意 `.py` 后缀）即可自动检查全部测试集的正确性与性能得分。如果在初始代码上运行，脚本将打印类似下方的分数表：

```text
Score table:
------------
--------------------------------------------------------------------------
| Scene Name      | Ref Time (T_ref) | Your Time (T)   | Score           |
--------------------------------------------------------------------------
| rgb             | 0.2622           | (F)             | 0               |
| rand10k         | 3.0658           | (F)             | 0               |
| rand100k        | 29.6144          | (F)             | 0               |
| pattern         | 0.4043           | (F)             | 0               |
| snowsingle      | 19.7155          | (F)             | 0               |
| biglittle       | 15.2422          | (F)             | 0               |
| rand1M          | 230.478          | (F)             | 0               |
| micro2M         | 439.9369         | (F)             | 0               |
--------------------------------------------------------------------------
|                                    | Total score:    | 0/72            |
--------------------------------------------------------------------------
```

> **注意**：在某些运行中，由于初始 CUDA 渲染器存在非确定性数据竞争，你**偶尔**可能会在个别场景上侥幸通过校验拿到分数，但这丝毫不改变初始 CUDA 渲染器本质上错误的事实。

表中 **`Ref Time (T_ref)`** 表示官方参考实现（内置的 `render_ref` / `render_ref_x86` 可执行文件）在你当前机器上的实测性能；**`Your Time (T)`** 表示你的 CUDA 渲染器当前实测耗时，若标记 `(F)` 则表示未通过正确性校验。你的最终得分将根据你的实现耗时与参考实现耗时的比值计算（详见下方评分细则）。

**各计分场景负载特征速览**（结合 `render/sceneLoader.cpp` 与 `render/checker.py`）：

| 场景名称（Scene Name） | 几何规模与负载特征 | 官方示例 $T_{\text{ref}}$ (ms) | 单场景分值 |
| :--- | :--- | :---: | :---: |
| `rgb` | 3 个半径 $0.3$ 的大面积重叠圆（极低圆数、高像素覆盖） | 0.2622 | 9 分 |
| `rand10k` | 1 万个随机圆，半径 $r \in [0.02, 0.08]$ | 3.0658 | 9 分 |
| `rand100k` | 10 万个随机圆，半径 $r \in [0.02, 0.08]$ | 29.6144 | 9 分 |
| `pattern` | 规则网格排布的红黄圆阵（1217 个圆） | 0.4043 | 9 分 |
| `snowsingle` | 10 万片飘雪（从 `snow.par` 加载，含颜色查表与高斯指数衰减） | 19.7155 | 9 分 |
| `biglittle` | 9000 个超大圆（$r = 0.25$）+ 1000 个局部聚集小圆（$r = 0.05$），极端负载不均衡 | 15.2422 | 9 分 |
| `rand1M` | 100 万个随机圆，半径 $r \in [0.009, 0.014]$ | 230.4780 | 9 分 |
| `micro2M` | 200 万个极微圆，半径 $r = 0.001$（直径仅约 2 像素），极易暴露预处理/显存瓶颈 | 439.9369 | 9 分 |

此外，`render/refTimings.txt` 记录了历史官方参考实现在 $512 \times 512$ 与 $1024 \times 1024$ 分辨率下相对于单线程 CPU 的单帧 `render()` 耗时与加速比（使用 `--bench 0:4` 测得）：

| 场景 | $512 \times 512$ CPU Ref (ms) | $512 \times 512$ CUDA (ms / 加速比) | $1024 \times 1024$ CPU Ref (ms) | $1024 \times 1024$ CUDA (ms / 加速比) |
| :--- | :---: | :---: | :---: | :---: |
| `rgb` | 1.94 | 0.13 (14.9×) | 8.02 | 0.49 (16.4×) |
| `rgby` | 1.05 | 0.12 (8.8×) | 4.31 | 0.46 (9.4×) |
| `pattern` | 4.32 | 0.49 (8.8×) | 18.86 | 1.76 (10.7×) |
| `rand10k` | 208.40 | 5.86 (35.6×) | 882.75 | 21.26 (41.5×) |
| `rand100k` | 2084.03 | 60.47 (41.3×) | 8860.17 | 217.72 (40.7×) |
| `snowsingle` | 255.55 | 29.72 (8.6×) | 1006.35 | 113.96 (8.8×) |

### 实验报告要求（Write-up Requirements）

除代码外，你还需要提交一份清晰的高层次设计报告，说明你的渲染器是如何工作的，以及你如何一步步演进到最终方案。请务必重点阐述你在探索过程中尝试过的其他方案，以及你是如何定位并推进优化的（例如，你采集了哪些性能剖析测量数据来指导优化决策？）。

实验报告中应当明确涵盖以下 6 个方面：

1. 在报告开头写明**两位组员的姓名与 SUNet ID**；
2. 完整附上你的最终方案生成的**评分表（Score Table）**，并注明运行测试所使用的**机器型号**；
3. 详细描述你如何进行**问题分解**（Decomposition），以及如何将工作分配映射到 **CUDA 线程块（Thread Blocks）**、**线程（Threads）**（甚至 **Warp**）；
4. 说明你的方案中**同步**（Synchronization）发生在哪些位置；
5. 你采取了哪些措施来**降低通信需求**（例如减少同步开销或主存/全局显存带宽需求）？
6. 简述你演进至最终方案的完整历程：途中还尝试过哪些其他方法？它们各自存在什么问题？

### 评分细则（Grading Guidelines）

- **实验报告（Write-up）**：全作业书面报告总计 **18 分**（其中 Part 1 占 5 分、Part 3 报告占 13 分）。
- **Part 2 并行前缀和实现**：**10 分**。
- **Part 3 渲染器实现**：**72 分**，均分至 8 个计分场景，每个场景 **9 分**，具体构成如下：
  - **正确性分（每场景 2 分）**：测试时图像分辨率始终为 **256 的整数倍**。
  - **性能分（每场景 7 分，仅当正确性通过时才可获得）**：性能得分相对于官方基准参考渲染器耗时 $T_{\text{ref}}$ 计算：
    - 若你的耗时 $T$ 达到 $T_{\text{ref}}$ 的 10 倍及以上（`checker.py` 实现为 $T > 10 \cdot T_{\text{ref}}$），性能分为 **0 分**；
    - 若你的耗时处于参考解的 20% 以内，即 $T \le 1.20 \cdot T_{\text{ref}}$，获得该场景**全部 7 分**性能满分；
    - 对于介于其间的耗时（$1.20 \cdot T_{\text{ref}} < T < 10 \cdot T_{\text{ref}}$），性能分在 1 到 7 分之间按如下公式计算（`render/checker.py` 中对结果取上整 `math.ceil`）：

$$\text{Perf Score} = 7 \times \frac{T_{\text{ref}}}{T}$$

- **额外加分项 1（最高 5 分，由授课教师酌情评定）**：若你的 GPU 解决方案显著超越课程要求的性能基准，且在报告中清晰透彻地解释了优化原理，可获最高 5 分加分。
- **额外加分项 2（最高 5 分，由授课教师酌情评定）**：实现一个高质量的**纯 CPU 并行渲染器**，充分压榨所有 CPU 核心与核心内的 SIMD 向量执行单元（可自由选用 SIMD 内建指令、ISPC、pthreads 等任意工具）。要获得该加分，你需要在报告中深入对比 GPU 版与 CPU 版的性能表现，并剖析导致两者实现抉择差异的深层架构原因。

综上，本作业的总分分布汇总如下：

- **Part 1**：5 分
- **Part 2**：10 分
- **Part 3 实验报告**：13 分
- **Part 3 渲染器实现**：72 分
- **潜在额外加分（Extra Credit）**：最高 10 分（注：Part 2 另有与 Thrust 竞争的最高 2 分加分）

---

## 官方技巧与工程提示（Assignment Tips and Hints）

以下汇集了往届课程总结的实用技巧与工程提示。请注意，本渲染器存在多种可行的并行实现路径，并非每一条提示都适用于你的特定方案。

- **两条正交的并行轴**：本问题蕴含两条潜在的并行轴线——其一是**跨像素并行**（Parallelism across Pixels），其二是**跨圆并行**（Parallelism across Circles，前提是对重叠圆严格维护输入顺序）。高性能方案通常需要在计算的不同阶段同时开发这两条并行轴。
- **善用圆-盒相交测试库**：`circleBoxTest.cu_inl` 中提供的圆与矩形包围盒相交检测子程序（`circleInBoxConservative` 与 `circleInBox`）是你的得力助手，强烈建议直接复用。
- **善用共享内存前缀和工具**：`exclusiveScan.cu_inl` 中提供的共享内存（Shared Memory）独占前缀和实现可能对你的方案极有帮助（并非所有解法都必须使用它；前缀和简明说明见 [Thrust 文档](https://docs.nvidia.com/cuda/archive/12.2.1/thrust/index.html#prefix-sums)）。我们为你实现了作用于共享内存中 **2 的幂次长度数组** 的独占前缀和。**切记：该代码不支持非 2 的幂次长度输入，而且强制要求线程块内的线程总数必须严格等于数组长度（且不超过 1024）！请务必仔细阅读代码中的全部注释！**
- **优化 `shadePixel` 的全局访存**：仔细审视初始代码正在调用的 `shadePixel` 函数——它每命中一个圆就会对全局显存执行一次读-改-写，产生了大量高延迟全局访存。更明智的做法是在 `kernelRenderCircles` 中为像素维护一个**局部寄存器累加器**，先在寄存器中完成全部覆盖圆的颜色累积，待所有圆处理结束后仅执行**一次**全局显存写回。
- **关于 Thrust 库**：如果愿意，允许在你的实现中使用 [Thrust 库](http://thrust.github.io/)。不过，达到官方优化参考实现的性能**并不依赖** Thrust。实践中有两种广受欢迎的主流策略：一种使用我们提供的共享内存前缀和实现，另一种使用 Thrust 库中的全局前缀和例程——两者皆为合法且有效的解题路线。
- **挖掘数据复用（Data Reuse）**：渲染过程中是否存在显著的数据复用？你能利用片上存储采取哪些手段来充分开发这些数据复用？
- **先顺序性，再原子性**：既然 CUDA 语言并没有提供能够原子地执行“读-混合-写”复合逻辑的原生指令，该如何保证图像更新的原子性？用全局内存原子操作手写自旋锁固然是一种思路，但请牢记：即便图像更新本身是原子的，更新依然必须严格按照输入顺序执行。**我们强烈建议你首先思考如何在并行方案中保证顺序性，然后再回头检查原子性问题（看看它在你的方案里是否甚至已经自动消失了）。**
- **严防大场景显存溢出（OOM）**：对于包含海量圆形的测试场景——`rand1M`（100 万圆）与 `micro2M`（200 万圆）——在全局显存中分配临时数据结构时必须格外谨慎。如果分配了过大的全局内存，将耗尽设备显存。如果你不检查 `cudaMalloc` 返回的 `cudaError_t` 状态码，程序并不会立即崩溃，而是会静默继续运行，最终因为临时缓冲区未成功分配而莫名其妙地导致正确性校验失败。因此，强烈建议使用下方的 CUDA API 错误检查宏包裹所有 `cudaMalloc` 调用，以便在显存耗尽时第一时间报错。
- **自由创作**：如果你还有富余时间，不妨发挥创意编写属于你自己的炫酷圆形场景！

### 捕获 CUDA 错误（Catching CUDA Errors）

默认情况下，如果你在设备端越界访问数组、申请了超出上限的显存或触发其他运行时错误，CUDA 不会主动弹出提示，而是静默失败并返回一个错误码。你可以使用下面这个宏（欢迎按需修改）来包裹所有的 CUDA 运行时调用：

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

请注意，当你的代码调试正确后，可以取消定义 `DEBUG` 宏以关闭错误检查开销，从而获得最佳运行性能。

你可以按如下方式包裹 CUDA API 调用，自动检查并报告其返回错误：

```cpp
cudaCheckError( cudaMalloc(&a, size*sizeof(int)) );
```

需要注意的是，核函数启动语法（`<<<...>>>`）本身没有返回值，不能直接套进该宏；核函数内部的异步错误会在你下一次包裹的 CUDA 调用中被捕获：

```cpp
kernel<<<1,1>>>(a); // suppose kernel causes an error!
cudaCheckError( cudaDeviceSynchronize() ); // error is printed on this line
```

所有 CUDA Runtime API 函数——包括 `cudaDeviceSynchronize`、`cudaMemcpy`、`cudaMemset` 等——都可以使用该宏进行包裹。

**特别重要（IMPORTANT）**：如果先前某次 CUDA 函数调用发生错误但未被捕获，该错误状态会一直滞留，直到下一次被包裹的错误检查时才被报出——即使那一行调用的是另一个完全不同的 API 函数！例如：

```cpp
...
line 742: cudaMalloc(&a, -1); // executes, then continues
line 743: cudaCheckError(cudaMemcpy(a,b)); // prints "CUDA Error: out of memory at cudaRenderer.cu:743"
...
```

因此，在调试阶段强烈建议包裹**所有** CUDA API 调用（至少覆盖所有你自己编写的代码）。

（致谢：上述错误检查宏改编自 [这篇 Stack Overflow 经典回答](https://stackoverflow.com/questions/14038589/what-is-the-canonical-way-to-check-for-errors-using-the-cuda-runtime-api)。）

---

## 作业提交说明（3.4 Hand-in Instructions）

请通过 **Gradescope** 提交你的作业。如果你与搭档两人组队完成，请务必在 Gradescope 上关联标记你的搭档。

1. **请将你的实验报告保存并提交为文件 `writeup.pdf`。**
2. **请运行 `sh create_submission.sh` 生成压缩包并上传至 Gradescope。** 请注意，该脚本会在各个代码目录下执行 `make clean`（随后打包生成 `asst3.tar.gz`），因此之后如需再次本地运行程序，需要重新执行 `make`。如果运行脚本时报错 `'Permission denied'`，请先执行 `chmod +x create_submission.sh` 赋予可执行权限，再重新运行脚本。

课程的自动评分脚本将重新运行检查程序，以核实你的实测得分与 `writeup.pdf` 中汇报的成绩一致；此外，我们还可能在其他未公开数据集上运行你的代码以进一步检验正确性。

---

## Part 3 官方核心源码与辅助工具走读（Starter Code Reference）

为了便于脱离云端实例直接离线研读与推演架构，下文原样收录 `/render` 目录中的核心接口头文件、几何与扫描工具内联文件、CPU 参考渲染器核心逻辑、初始 CUDA 渲染器源码以及正确性比对代码。

### `render/circleRenderer.h` 与 `render/cudaRenderer.h`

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

### `render/circleBoxTest.cu_inl`（圆-矩形盒相交检测库）

`circleInBoxConservative` 通过将包围盒四边各向外扩张半径 `circleRadius` 进行快速粗筛（返回 `0` 时绝对不相交，返回 `1` 时可能相交）；`circleInBox` 则将圆心钳位至包围盒最近点后计算欧氏距离平方，给出精确相交判定：

```cpp
// circleInBoxConservative --
//
// Tests whether circle with center (circleX, circleY) and radius
// `circleRadius` *may intersect* the box defined by coordinates for
// it's left and right sides, and top and bottom edges.  For
// efficiency, this is a conservative test.  If it returns 0, then the
// circle definitely does not intersect the box.  However a result of
// 1 does not imply an intersection actually exists.  Further tests
// are needed to determine if an intersection actually exists.  For
// example, you could continue with actual point in circle tests, or
// make a subsequent call to circleInBox().
// Note: For a valid Box, you will want to use boxR >= boxL and 
// boxT >= boxB. 
__device__ __inline__ int
circleInBoxConservative(
    float circleX, float circleY, float circleRadius,
    float boxL, float boxR, float boxT, float boxB)
{

    // expand box by circle radius.  Test if circle center is in the
    // expanded box.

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
// This is a true circle in box test.  It is more expensive than the
// function circleInBoxConservative above, but it's 1/0 result is a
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

    // is circle radius less than the distance to the closest point on
    // the box?
    float distX = closestX - circleX;
    float distY = closestY - circleY;

    if ( ((distX*distX) + (distY*distY)) <= (circleRadius*circleRadius) ) {
        return 1;
    } else {
        return 0;
    }
}
```

### `render/exclusiveScan.cu_inl`（Block 内共享内存独占前缀和）

务必精读文件头部注释中的所有约束条件——尤其是 `SCAN_BLOCK_DIM <= 1024`、数组长度为 2 的幂且等于线程块总线程数，以及二维线程块必须采用行主序 `linearThreadIndex = threadIdx.y * blockDim.x + threadIdx.x` 以确保每 32 个连续逻辑索引恰好落入同一个 Warp：

```cpp
// exclusiveScan.cu_inl

// This is a shared-memory implementation of exclusive scan. Note that the
// exclusive scan you implemented in Part 1 uses slower *global* memory, and has
// overhead from performing multiple kernel launches.
// Because it uses shared memory, it must be run within a single thread block.


// REQUIREMENTS:
//  - Input array must have power-of-two length.
//  - Number of threads in the thread block must be the size of the array!
//  - SCAN_BLOCK_DIM is both the number of threads in the block (must be power of 2) 
//         and the number of elements that will be scanned. 
//          You should define this in your cudaRenderer.cu file, 
//          based on your implementation.
//    Note: shared-memory exclusive scan works correctly only if SCAN_BLOCK_DIM <= 1024
//  - The parameter sScratch should be a pointer to an array with 2*SCAN_BLOCK_DIM elements
//  - The 3 arrays should be in shared memory. 

// ================= USAGE (in cudaRenderer.cu) =====================

// at the top of the file:

// #define SCAN_BLOCK_DIM   BLOCKSIZE  // needed by sharedMemExclusiveScan implementation
// #include "exclusiveScan.cu_inl"

// ...

// in a kernel:

// If you're using 2D indices, compute a linear thread index as folows.
// NOTE: scan assumes that every 32 adjacent linear thread indices 
// (0-31, 32-63, ...) form a warp, which means they execute in lockstep.

// If you do linearThreadIndex = threadIdx.x * blockDim.x + threadIdx.y;
// you will get a linear thread index, but it won't be sorted into warps,
// which will break scan!

// int linearThreadIndex =  threadIdx.y * blockDim.x + threadIdx.x;

// __shared__ uint prefixSumInput[BLOCKSIZE];
// __shared__ uint prefixSumOutput[BLOCKSIZE];
// __shared__ uint prefixSumScratch[2 * BLOCKSIZE];
// sharedMemExclusiveScan(linearThreadIndex, prefixSumInput, prefixSumOutput, prefixSumScratch, BLOCKSIZE);


#define LOG2_WARP_SIZE 5U
#define WARP_SIZE (1U << LOG2_WARP_SIZE)

//Almost the same as naive scan1Inclusive, but doesn't need __syncthreads()
//assuming size <= WARP_SIZE
inline __device__ uint
warpScanInclusive(int threadIndex, uint idata, volatile uint *s_Data, uint size){
    // Note some of the calculations are obscure because they are optimized.
    // For example, (threadIndex & (size - 1)) computes threadIndex % size,
    // which works, assuming size is a power of 2.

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

        //Bottom-level inclusive warp scan
        uint warpResult = warpScanInclusive(threadIndex, idata, sScratch, WARP_SIZE);

        // Save top elements of each warp for exclusive warp scan sync
        // to wait for warp scans to complete (because s_Data is being
        // overwritten)
        __syncthreads();

        if ( (threadIndex & (WARP_SIZE - 1)) == (WARP_SIZE - 1) )
            sScratch[threadIndex >> LOG2_WARP_SIZE] = warpResult;

        // wait for warp scans to complete
        __syncthreads();

        if ( threadIndex < (SCAN_BLOCK_DIM / WARP_SIZE)) {
            // grab top warp elements
            uint val = sScratch[threadIndex];
            // calculate exclusive scan and write back to shared memory
            sScratch[threadIndex] = warpScanExclusive(threadIndex, val, sScratch, size >> LOG2_WARP_SIZE);
        }

        //return updated warp scans with exclusive scan results
        __syncthreads();

        sOutput[threadIndex] = warpResult + sScratch[threadIndex >> LOG2_WARP_SIZE] - idata;

    } else if (threadIndex < WARP_SIZE) {
        uint idata = sInput[threadIndex];
        sOutput[threadIndex] = warpScanExclusive(threadIndex, idata, sScratch, size);
    }
}
```

### `render/refRenderer.cpp`（串行 CPU 参考着色与渲染主循环）

```cpp
static inline void
lookupColor(float coord, float& r, float& g, float& b) {

    const int N = 5;

    float lookupTable[N][3] = {
        {1.f, 1.f, 1.f},
        {1.f, 1.f, 1.f},
        {.8f, .9f, 1.f},
        {.8f, .9f, 1.f},
        {.8f, 0.8f, 1.f},
    };

    float scaledCoord = coord * (N-1);

    int base = std::min(static_cast<int>(scaledCoord), N-1);

    // linearly interpolate between values in the table based on the
    // value of coord
    float weight = scaledCoord - static_cast<float>(base);
    float oneMinusWeight = 1.f - weight;

    r = (oneMinusWeight * lookupTable[base][0]) + (weight * lookupTable[base+1][0]);
    g = (oneMinusWeight * lookupTable[base][1]) + (weight * lookupTable[base+1][1]);
    b = (oneMinusWeight * lookupTable[base][2]) + (weight * lookupTable[base+1][2]);
}

// shadePixel --
//
// Computes the contribution of the specified circle to the
// given pixel.  All values are provided in normalized space, where
// the screen spans [0,1]^2.  The color/opacity of the circle is
// computed at the pixel center.
void
RefRenderer::shadePixel(
    int circleIndex,
    float pixelCenterX, float pixelCenterY,
    float px, float py, float pz,
    float* pixelData)
{
    float diffX = px - pixelCenterX;
    float diffY = py - pixelCenterY;
    float pixelDist = diffX * diffX + diffY * diffY;

    float rad = radius[circleIndex];
    float maxDist = rad * rad;

    // circle does not contribute to the image
    if (pixelDist > maxDist)
        return;

    float colR, colG, colB;
    float alpha;

    // there is a non-zero contribution.  Now compute the shading
    if (sceneName == SNOWFLAKES || sceneName == SNOWFLAKES_SINGLE_FRAME) {

        // Snowflake opacity falls off with distance from center.
        // Snowflake color is determined by distance from center and
        // radially symmetric.  The color value f(dist) is looked up
        // from a table.

        const float kCircleMaxAlpha = .5f;
        const float falloffScale = 4.f;

        float normPixelDist = sqrt(pixelDist) / rad;
        lookupColor(normPixelDist, colR, colG, colB);

        float maxAlpha = kCircleMaxAlpha * CLAMP(.6f + .4f * (1.f-pz), 0.f, 1.f);
        alpha = maxAlpha * exp(-1.f * falloffScale * normPixelDist * normPixelDist);

    } else {

        // simple: each circle has an assigned color
        int index3 = 3 * circleIndex;
        colR = color[index3];
        colG = color[index3+1];
        colB = color[index3+2];
        alpha = .5f;
    }

    // The following code is *very important*: it blends the
    // contribution of the circle primitive with the current state
    // of the output image pixel.  This is a read-modify-write
    // operation on the image, and it needs to be atomic.  Moreover,
    // (and even more challenging) all writes to this pixel must be
    // performed in same order as when the circles are processed
    // serially.
    //
    // That is, if circle 1 and circle 2 both write to pixel P.
    // circle 1's contribution *must* be blended in first, then
    // circle 2's.  If this invariant is not preserved, the
    // rendering of transparent circles will not be correct.

    float oneMinusAlpha = 1.f - alpha;
    pixelData[0] = alpha * colR + oneMinusAlpha * pixelData[0];
    pixelData[1] = alpha * colG + oneMinusAlpha * pixelData[1];
    pixelData[2] = alpha * colB + oneMinusAlpha * pixelData[2];
    pixelData[3] += alpha;
}

void
RefRenderer::render() {

    // render all circles
    for (int circleIndex=0; circleIndex<numCircles; circleIndex++) {

        int index3 = 3 * circleIndex;

        float px = position[index3];
        float py = position[index3+1];
        float pz = position[index3+2];
        float rad = radius[circleIndex];

        // compute the bounding box of the circle.  This bounding box
        // is in normalized coordinates
        float minX = px - rad;
        float maxX = px + rad;
        float minY = py - rad;
        float maxY = py + rad;

        // convert normalized coordinate bounds to integer screen
        // pixel bounds.  Clamp to the edges of the screen.
        int screenMinX = CLAMP(static_cast<int>(minX * image->width), 0, image->width);
        int screenMaxX = CLAMP(static_cast<int>(maxX * image->width)+1, 0, image->width);
        int screenMinY = CLAMP(static_cast<int>(minY * image->height), 0, image->height);
        int screenMaxY = CLAMP(static_cast<int>(maxY * image->height)+1, 0, image->height);

        float invWidth = 1.f / image->width;
        float invHeight = 1.f / image->height;

        // for each pixel in the bounding box, determine the circle's
        // contribution to the pixel.  The contribution is computed in
        // the function shadePixel.  Since the circle does not fill
        // the bounding box entirely, not every pixel in the box will
        // receive contribution.
        for (int pixelY=screenMinY; pixelY<screenMaxY; pixelY++) {

            // pointer to pixel data
            float* imgPtr = &image->data[4 * (pixelY * image->width + screenMinX)];

            for (int pixelX=screenMinX; pixelX<screenMaxX; pixelX++) {

                // When "shading" the pixel ("shading" = computing the
                // circle's color and opacity at the pixel), we treat
                // the pixel as a point at the center of the pixel.
                // We'll compute the color of the circle at this
                // point.  Note that shading math will occur in the
                // normalized [0,1]^2 coordinate space, so we convert
                // the pixel center into this coordinate space prior
                // to calling shadePixel.
                float pixelCenterNormX = invWidth * (static_cast<float>(pixelX) + 0.5f);
                float pixelCenterNormY = invHeight * (static_cast<float>(pixelY) + 0.5f);
                shadePixel(circleIndex, pixelCenterNormX, pixelCenterNormY, px, py, pz, imgPtr);
                imgPtr += 4;
            }
        }
    }
}
```

### `render/cudaRenderer.cu`（常量内存布局、清屏、初始错误渲染核函数与主机调度）

下方节选 `cudaRenderer.cu` 中与渲染与初始化直接相关的核心片段（省略四个无需修改的动画更新核函数 `kernelAdvance*`）：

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

// Global variable that is in scope, but read-only, for all cuda
// kernels.  The __constant__ modifier designates this variable will
// be stored in special "constant" memory on the GPU. (we didn't talk
// about this type of memory in class, but constant memory is a fast
// place to put read-only variables).
__constant__ GlobalConstants cuConstRendererParams;

// read-only lookup tables used to quickly compute noise (needed by
// advanceAnimation for the snowflake scene)
__constant__ int    cuConstNoiseYPermutationTable[256];
__constant__ int    cuConstNoiseXPermutationTable[256];
__constant__ float  cuConstNoise1DValueTable[256];

// color ramp table needed for the color ramp lookup shader
#define COLOR_MAP_SIZE 5
__constant__ float  cuConstColorRamp[COLOR_MAP_SIZE][3];


// including parts of the CUDA code from external files to keep this
// file simpler and to seperate code that should not be modified
#include "noiseCuda.cu_inl"
#include "lookupColor.cu_inl"


// kernelClearImageSnowflake -- (CUDA device code)
//
// Clear the image, setting the image to the white-gray gradation that
// is used in the snowflake image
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

    // write to global memory: As an optimization, I use a float4
    // store, that results in more efficient code than if I coded this
    // up as four seperate fp32 stores.
    *(float4*)(&cuConstRendererParams.imageData[offset]) = value;
}

// kernelClearImage --  (CUDA device code)
//
// Clear the image, setting all pixels to the specified color rgba
__global__ void kernelClearImage(float r, float g, float b, float a) {

    int imageX = blockIdx.x * blockDim.x + threadIdx.x;
    int imageY = blockIdx.y * blockDim.y + threadIdx.y;

    int width = cuConstRendererParams.imageWidth;
    int height = cuConstRendererParams.imageHeight;

    if (imageX >= width || imageY >= height)
        return;

    int offset = 4 * (imageY * width + imageX);
    float4 value = make_float4(r, g, b, a);

    // write to global memory: As an optimization, I use a float4
    // store, that results in more efficient code than if I coded this
    // up as four seperate fp32 stores.
    *(float4*)(&cuConstRendererParams.imageData[offset]) = value;
}

// shadePixel -- (CUDA device code)
//
// given a pixel and a circle, determines the contribution to the
// pixel from the circle.  Update of the image is done in this
// function.  Called by kernelRenderCircles()
__device__ __inline__ void
shadePixel(int circleIndex, float2 pixelCenter, float3 p, float4* imagePtr) {

    float diffX = p.x - pixelCenter.x;
    float diffY = p.y - pixelCenter.y;
    float pixelDist = diffX * diffX + diffY * diffY;

    float rad = cuConstRendererParams.radius[circleIndex];;
    float maxDist = rad * rad;

    // circle does not contribute to the image
    if (pixelDist > maxDist)
        return;

    float3 rgb;
    float alpha;

    // there is a non-zero contribution.  Now compute the shading value

    // suggestion: This conditional is in the inner loop.  Although it
    // will evaluate the same for all threads, there is overhead in
    // setting up the lane masks etc to implement the conditional.  It
    // would be wise to perform this logic outside of the loop next in
    // kernelRenderCircles.  (If feeling good about yourself, you
    // could use some specialized template magic).
    if (cuConstRendererParams.sceneName == SNOWFLAKES || cuConstRendererParams.sceneName == SNOWFLAKES_SINGLE_FRAME) {

        const float kCircleMaxAlpha = .5f;
        const float falloffScale = 4.f;

        float normPixelDist = sqrt(pixelDist) / rad;
        rgb = lookupColor(normPixelDist);

        float maxAlpha = .6f + .4f * (1.f-p.z);
        maxAlpha = kCircleMaxAlpha * fmaxf(fminf(maxAlpha, 1.f), 0.f); // kCircleMaxAlpha * clamped value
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
//
// Each thread renders a circle.  Since there is no protection to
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

    // compute the bounding box of the circle. The bound is in integer
    // screen coordinates, so it's clamped to the edges of the screen.
    short imageWidth = cuConstRendererParams.imageWidth;
    short imageHeight = cuConstRendererParams.imageHeight;
    short minX = static_cast<short>(imageWidth * (p.x - rad));
    short maxX = static_cast<short>(imageWidth * (p.x + rad)) + 1;
    short minY = static_cast<short>(imageHeight * (p.y - rad));
    short maxY = static_cast<short>(imageHeight * (p.y + rad)) + 1;

    // a bunch of clamps.  Is there a CUDA built-in for this?
    short screenMinX = (minX > 0) ? ((minX < imageWidth) ? minX : imageWidth) : 0;
    short screenMaxX = (maxX > 0) ? ((maxX < imageWidth) ? maxX : imageWidth) : 0;
    short screenMinY = (minY > 0) ? ((minY < imageHeight) ? minY : imageHeight) : 0;
    short screenMaxY = (maxY > 0) ? ((maxY < imageHeight) ? maxY : imageHeight) : 0;

    float invWidth = 1.f / imageWidth;
    float invHeight = 1.f / imageHeight;

    // for all pixels in the bonding box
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

    int deviceCount = 0;
    std::string name;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);

    printf("---------------------------------------------------------\n");
    printf("Initializing CUDA for CudaRenderer\n");
    printf("Found %d CUDA devices\n", deviceCount);

    for (int i=0; i<deviceCount; i++) {
        cudaDeviceProp deviceProps;
        cudaGetDeviceProperties(&deviceProps, i);
        name = deviceProps.name;

        printf("Device %d: %s\n", i, deviceProps.name);
        printf("   SMs:        %d\n", deviceProps.multiProcessorCount);
        printf("   Global mem: %.0f MB\n", static_cast<float>(deviceProps.totalGlobalMem) / (1024 * 1024));
        printf("   CUDA Cap:   %d.%d\n", deviceProps.major, deviceProps.minor);
    }
    printf("---------------------------------------------------------\n");
    
    // By this time the scene should be loaded.  Now copy all the key
    // data structures into device memory so they are accessible to
    // CUDA kernels
    //
    // See the CUDA Programmer's Guide for descriptions of
    // cudaMalloc and cudaMemcpy

    cudaMalloc(&cudaDevicePosition, sizeof(float) * 3 * numCircles);
    cudaMalloc(&cudaDeviceVelocity, sizeof(float) * 3 * numCircles);
    cudaMalloc(&cudaDeviceColor, sizeof(float) * 3 * numCircles);
    cudaMalloc(&cudaDeviceRadius, sizeof(float) * numCircles);
    cudaMalloc(&cudaDeviceImageData, sizeof(float) * 4 * image->width * image->height);

    cudaMemcpy(cudaDevicePosition, position, sizeof(float) * 3 * numCircles, cudaMemcpyHostToDevice);
    cudaMemcpy(cudaDeviceVelocity, velocity, sizeof(float) * 3 * numCircles, cudaMemcpyHostToDevice);
    cudaMemcpy(cudaDeviceColor, color, sizeof(float) * 3 * numCircles, cudaMemcpyHostToDevice);
    cudaMemcpy(cudaDeviceRadius, radius, sizeof(float) * numCircles, cudaMemcpyHostToDevice);

    // Initialize parameters in constant memory.  We didn't talk about
    // constant memory in class, but the use of read-only constant
    // memory here is an optimization over just sticking these values
    // in device global memory.  NVIDIA GPUs have a few special tricks
    // for optimizing access to constant memory.  Using global memory
    // here would have worked just as well.  See the Programmer's
    // Guide for more information about constant memory.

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

    // also need to copy over the noise lookup tables, so we can
    // implement noise on the GPU
    int* permX;
    int* permY;
    float* value1D;
    getNoiseTables(&permX, &permY, &value1D);
    cudaMemcpyToSymbol(cuConstNoiseXPermutationTable, permX, sizeof(int) * 256);
    cudaMemcpyToSymbol(cuConstNoiseYPermutationTable, permY, sizeof(int) * 256);
    cudaMemcpyToSymbol(cuConstNoise1DValueTable, value1D, sizeof(float) * 256);

    // last, copy over the color table that's used by the shading
    // function for circles in the snowflake demo

    float lookupTable[COLOR_MAP_SIZE][3] = {
        {1.f, 1.f, 1.f},
        {1.f, 1.f, 1.f},
        {.8f, .9f, 1.f},
        {.8f, .9f, 1.f},
        {.8f, 0.8f, 1.f},
    };

    cudaMemcpyToSymbol(cuConstColorRamp, lookupTable, sizeof(float) * 3 * COLOR_MAP_SIZE);

}

void
CudaRenderer::render() {

    // 256 threads per block is a healthy number
    dim3 blockDim(256, 1);
    dim3 gridDim((numCircles + blockDim.x - 1) / blockDim.x);

    kernelRenderCircles<<<gridDim, blockDim>>>();
    cudaDeviceSynchronize();
}
```

### `render/benchmark.cu`（图像正确性校验逻辑）

正确性校验仅检查 R、G、B 三个颜色通道（忽略 Alpha 通道），单通道绝对误差容限为 `0.1f`，允许全图最多出现 5 个因浮点距离舍入导致的边界误差像素：

```cpp
static void compare_images(const Image* ref_image, const Image* cuda_image) {
    int i;

    int mismatch_count = 0;
    
    if (ref_image->width != cuda_image->width || ref_image->height != cuda_image->height) {
        printf ("Error : width or height of reference and cuda not matching\n");
        printf ("Cuda : width = %d, height = %d\n", cuda_image->width, cuda_image->height);
        printf ("Ref : width = %d, height = %d\n", ref_image->width, ref_image->height);
        exit (1);
    }
    
    for (i = 0 ; i < 4 * ref_image->width * ref_image->height; i++) {
        // Compare with floating point error tolerance of 0.1f and ignore alpha
        if ((!isfinite(cuda_image->data[i]) || fabs(ref_image->data[i] - cuda_image->data[i]) > 0.1f) && i%4 != 3) {
            mismatch_count++;
            // Get pixel number and print values
            int j = i/4;
            printf ("Mismatch detected at pixel [%d][%d], value = %f, expected %f ", 
                    j/cuda_image->width, j%cuda_image->width, 
                    cuda_image->data[i], ref_image->data[i]);

            printf ("for color ");
            switch (i%4) {
                case 0 : printf ("Red\n"); break;
                case 1 : printf ("Green\n"); break;
                case 2 : printf ("Blue\n"); break;
            }


        }

        // Ignore 5 errors - may come up because of rounding in distance calculation
        if (mismatch_count > 5) {
            printf ("ERROR : Mismatch detected between reference and actual\n");
            exit (1);
        }

    }

    printf ("***************** Correctness check passed **************************\n");
}
```
