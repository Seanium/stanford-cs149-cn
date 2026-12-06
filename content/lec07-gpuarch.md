本讲是 Stanford CS149（Fall 2025）第 7 讲 **GPU Architecture & CUDA Programming（GPU 架构与 CUDA 编程）** 的完整讲义精译。本讲首先回顾图形处理器（GPU）从 3D 游戏实时渲染硬件演进为通用大规模并行计算引擎（GPGPU）的历史脉络，随后系统讲解 CUDA 编程模型的核心抽象（线程层级、地址空间与同步原语），最后深入 NVIDIA Volta V100 流式多处理器（SM）微架构、Warp SIMT 执行机制、硬件线程块调度过程以及 CUDA 并发语义的底层边界。

## 一、本讲导览与基础 GPU 架构回顾

### 1.1 本讲主题（Slides 1–2）

- **发展历史**：最初为加速 3D 游戏而设计的图形处理器（GPU），如何演变为面向深度学习（Deep Learning）、计算机视觉（Computer Vision）与科学计算（Scientific Computing）等广泛领域的高并行计算引擎。
- **GPU 编程**：如何使用 CUDA 语言编写 GPU 并行程序。
- **硬件微架构剖析**：更深入地考察现代 GPU 的硬件组织与执行机制。

### 1.2 基础 GPU 架构回顾（Slide 3）

回顾第 2 讲介绍的基础 GPU 架构：

- **片外显存（Memory）**：采用高带宽 DRAM（例如数 GB 的 GDDR5 DRAM），高端 GPU 带宽可达约 $150\text{–}300\text{ GB/s}$（较新一代架构已达 TB/s 级别）。
- **GPU 芯片核心特征**：
  - **多核芯片（Multi-core chip）**：片上集成大量并行计算核心。
  - **单核内 SIMD 执行（SIMD execution within a single core）**：大量执行单元在同一时钟下执行相同指令。
  - **单核内硬件多线程执行（Multi-threaded execution on a single core）**：单个核心可同时维护并交错执行多个硬件线程以隐藏访存延迟。

---

## 二、图形学基础与 GPU 演进史（Slides 4–19）

### 2.1 GPU 的原始使命：实时 3D 渲染（Slides 4–12）

GPU 最初是为了在实时帧率下完成高复杂度 3D 场景渲染而设计的（例如 Henrik Wann Jensen 的经典渲染图像、Epic Games 2015 年的 Unreal Engine Kite Demo 以及 Epic Nanite Demo）。

- **渲染任务的输入**：场景描述，包括 3D 表面几何体（例如三角形网格 Triangle Mesh）、表面材质（Materials）、光源（Lights）、虚拟相机（Camera）等。
- **渲染任务的输出**：该 3D 场景对应的二维图像。
- **渲染任务的简洁定义**：计算 3D 网格中的每一个三角形如何对输出图像中每一个像素的外观产生贡献。

实时图形学的核心几何图元（Primitives）包括：
- **顶点（Vertices）**：三维空间中的点。
- **图元（Primitives）**：由顶点构成的三角形、点或线段；物体表面通常表示为 3D 三角形网格（3D Triangle Meshes）。

**用一页幻灯片概括 3D 图形工作负载（Slide 10）**：
1. 给定一个三角形，根据虚拟相机的位置确定该三角形投影在屏幕上的区域。
2. 对该三角形所覆盖的所有输出图像像素，计算该像素处物体表面的颜色。

现实世界中的材质（如 Matusik et al. SIGGRAPH 2003 展示的各类材质反射特性）与光照具有极高的多样性，无法仅靠固定功能电路穷举，因此图形硬件引入了可编程的**着色器程序（Shader Program）**来计算每个表面点的外观。

### 2.2 着色器程序与数据并行本质（Slides 13–16）

下面是一个 OpenGL 着色语言（GLSL）片元着色器（Fragment Shader）示例，用于定义片元处理阶段的行为，对三角形覆盖的每一个片元（像素）运行一次：

```glsl
uniform sampler2D myTexture;   // 只读全局变量：纹理贴图
uniform float3 lightDir;       // 只读全局变量：光照方向

varying vec3 norm;             // 逐像素变化的输入（可视为着色器函数参数）：表面法线
varying vec2 uv;               // 逐像素变化的输入：纹理坐标

void myShader()
{
  vec3 kd = texture2D(myTexture, uv);
  kd *= clamp(dot(lightDir, norm), 0.0, 1.0);
  return vec4(kd, 1.0);        // 逐像素输出：该像素处的 RGBA 表面颜色
}
```

> 注：CS149 不要求掌握 GLSL 的具体语法细节；真正重要的是**着色器本质上是一个作用在输入流（Stream of Inputs）上的纯函数**。

经过着色处理后的输出图像中，每个被表面覆盖的像素都包含 `myShader()` 的计算结果（若同一像素被多个表面覆盖，则保留距离相机最近表面的输出，即深度测试结果）。

**为何 GPU 拥有大量高吞吐核心（Slide 15）？**
- 现代高端 GPU 配备数十 GB 的 GDDR6 / HBM 显存，带宽高达约 $1\text{ TB/s}$。
- 大量具备 SIMD 与硬件多线程能力的核心，恰好为海量相互独立的着色器程序提供了极高吞吐的执行平台。

**2001–2003 年间的关键洞察（Slide 16）**：
GPU 极其擅长在大规模数据集合（顶点流、片元流、像素流）上并行执行相同的计算（着色器程序）——这本质上就是 20 世纪 90 年代特种超级计算机上的**数据并行（Data-Parallelism）**！而且受游戏市场驱动，GPU 每年都在变得更快：更多的晶体管直接转化为更高的并行度。

### 2.3 早期 GPGPU“黑客式”通用计算与 Brook 语言（Slides 17–19）

在 GPU 尚未提供通用计算接口之前，科研人员采用了一种巧妙的“Hack”来实现基于 GPU 的科学计算（Slide 17）：
- 假设需要对一个 $512 \times 512$ 数组的所有元素执行某个函数。
- 将输出图像分辨率设为与数组尺寸一致（$512 \times 512$）。
- 渲染两个恰好铺满整个屏幕的三角形，四个顶点分别为 $v_0=(0,0)$、$v_1=(512,0)$、$v_2=(512,512)$、$v_3=(0,512)$。
- 由此，每个像素对应一次片元着色器计算，即数组中的一个输出元素；片元着色器函数被直接映射（map）到了 $512 \times 512$ 的数据集合上。

2002–2003 年间涌现了大量开创性的 **GPGPU（General-Purpose Computation on GPUs）** 工作（Slide 18）：
- Coupled Map Lattice Simulation（耦合映象格子模拟，[Harris 02]）
- Ray Tracing on Programmable Graphics Hardware（可编程图形硬件上的光线追踪，[Purcell 02]）
- Sparse Matrix Solvers（稀疏矩阵求解器，[Bolz 03]）

2004 年，斯坦福图形学实验室推出了 **Brook 流编程语言（Brook Stream Programming Language，[Buck 2004]）**（Slide 19），将 GPU 硬件抽象为数据并行流处理器：

```c
kernel void scale(float amount, float a<>, out float b<>)
{
   b = amount * a;
}

float scale_amount;
float input_stream<1000>;   // 流声明（stream declaration）
float output_stream<1000>;  // 流声明（stream declaration）
// 省略流元素初始化...

// 将 kernel 函数映射（map）到流上
scale(scale_amount, input_stream, output_stream);
```

Brook 编译器会将上述通用流程序自动翻译为当时的图形 API 命令（例如 `drawTriangles`）和一组图形着色器程序，从而在旧式 GPU 上运行。

---

## 三、GPU 计算模式的诞生：NVIDIA Tesla 与 CUDA（Slides 20–24）

### 3.1 回顾：CPU 如何运行代码（Slide 21）

当用户在多核 CPU 上运行程序时，流程如下：
1. 操作系统将程序代码（Program Text）加载到内存中。
2. 操作系统选择一个 CPU 执行上下文（Execution Context）。
3. 操作系统中断处理器，准备执行上下文（设置寄存器内容、程序计数器 PC 等）。
4. 启动执行（Go!）：处理器在取指/译码（Fetch/Decode）与算术逻辑单元（ALU）的配合下，从该执行上下文维护的环境中开始执行指令流。

### 3.2 2007 年之前如何在 GPU 上运行代码（Slide 22）

在 2007 年以前，用户如果想借助 GPU 绘制图像，必须通过如下图形管线流程：
- 应用程序（经由图形驱动）向 GPU 提供着色器程序二进制代码。
- 应用程序配置图形管线参数（例如输出图像尺寸）。
- 应用程序向 GPU 提供顶点缓冲区（Vertex Buffer）。
- 应用程序向 GPU 发送“绘制”命令：`drawPrimitives(vertex_buffer)`。

![Slide 22：2007 年之前 GPU 仅支持图形管线接口，数据必须依次流经顶点生成、顶点处理、图元生成、光栅化、片元处理与像素操作阶段才能写入输出缓冲区](/assets/images/gpuarch_s22.png)

如图 22 所示，这是当年访问 GPU 硬件的**唯一接口**——GPU 硬件**只能**执行图形管线计算（`Input vertex buffer` $\rightarrow$ `Vertex Generation` $\rightarrow$ `Vertex Processing` $\rightarrow$ `Primitive Generation` $\rightarrow$ `Fragment Generation ("Rasterization")` $\rightarrow$ `Fragment Processing` $\rightarrow$ `Pixel Operations` $\rightarrow$ `Output image buffer`）。

### 3.3 NVIDIA Tesla 架构（2007）与 CUDA 语言（Slides 23–24）

2007 年推出的 **NVIDIA Tesla 架构**首次为 GPU 硬件提供了非图形专用的替代接口——**计算模式（Compute Mode）**：
- 应用程序可以在 GPU 显存中分配缓冲区，并在主机与设备缓冲区之间拷贝数据。
- 应用程序（经由驱动）向 GPU 提供单一的核函数（Kernel）程序二进制。
- 应用程序指示 GPU 以 SPMD（单程序多数据）方式启动该核函数（“运行该核函数的 $N$ 个实例”）：
  `launch(myKernel, N)`。
- 有趣的是，计算模式启动操作实际上比图形管线的 `drawPrimitives()` 简单得多。

伴随 NVIDIA Tesla 架构同步推出的 **CUDA 编程语言**具有如下定位：
- 类 C 语言（C-like），用于编写运行在 GPU 计算模式硬件接口上的程序。
- **相对底层（Relatively low-level）**：CUDA 的抽象与现代 GPU 的硬件能力和性能特征高度贴合，其核心设计目标是**保持较低的抽象距离（Low Abstraction Distance）**。

---

## 四、CUDA 编程抽象（Slides 25–39）

### 4.1 路线图与贯穿全讲的思考题（Slides 25–26）

接下来按三个层次展开：
1. CUDA 编程抽象（Programming Abstractions）；
2. CUDA 在现代 GPU 上的实现方式；
3. 更深入的 GPU 硬件微架构细节。

**贯穿本讲的思考问题**：
- CUDA 是数据并行（Data-Parallel）编程模型吗？
- CUDA 属于共享地址空间（Shared Address Space）模型吗？还是消息传递（Message Passing）模型？
- 你能否将 CUDA 概念类比到 ISPC 的 program instances 和 tasks，以及 POSIX 的 pthreads？

**术语澄清（Slide 26）**：
本讲采用 CUDA 官方术语描述其抽象。需要特别注意“**CUDA 线程（CUDA thread）**”一词：在抽象语义上，CUDA 线程与 pthread 相似，两者都代表一条逻辑控制流；但 CUDA 线程的**底层实现**与 pthread 截然不同（将在后半讲详细剖析）。

### 4.2 线程层级与基本 CUDA 语法（Slides 27–30）

CUDA 程序由分层的并发线程构成：**网格（Grid）**包含多个**线程块（Thread Block）**，每个线程块包含多个 **CUDA 线程**。线程 ID 最高支持三维（`dim3`），非常适合自然呈现多维结构的问题（下面以二维矩阵加法为例）。

**示例 1：二维矩阵加法 `matrixAdd`（Slides 27–28）**

主机端代码（在 CPU 上作为常规 C/C++ 应用程序串行执行）：

```cpp
const int Nx = 12;
const int Ny = 6;
dim3 threadsPerBlock(4, 3);
dim3 numBlocks(Nx/threadsPerBlock.x, Ny/threadsPerBlock.y);

// 假设 A, B, C 均已分配为 Nx x Ny 的 float 数组（位于设备内存中）
// 此调用将批量启动 72 个 CUDA 线程：6 个线程块，每块 12 个线程
matrixAdd<<<numBlocks, threadsPerBlock>>>(A, B, C);
```

设备端核函数定义（在 GPU 上以 SPMD 方式执行，`__global__` 声明这是一个可从主机启动的 CUDA kernel 函数）：

```cpp
// kernel definition (runs on GPU)
__global__ void matrixAdd(float A[Ny][Nx],
                          float B[Ny][Nx],
                          float C[Ny][Nx])
{
   int i = blockIdx.x * blockDim.x + threadIdx.x;
   int j = blockIdx.y * blockDim.y + threadIdx.y;
   C[j][i] = A[j][i] + B[j][i];
}
```

关键语义说明：
- 每个线程根据自身在块内的位置（`threadIdx`）、线程块尺寸（`blockDim`）以及所在块在网格中的位置（`blockIdx`）计算全局网格线程坐标 `(i, j)`。
- `<<<numBlocks, threadsPerBlock>>>` 执行一次批量启动（“launch a grid of CUDA thread blocks”）；从抽象同步语义看，当网格内所有线程终止后算子执行完毕（实际运行时需注意主机端默认异步启动，显式或隐式同步时等待完成）。

**示例 2：主机代码与设备代码的静态清晰分离（Slide 29）**

CUDA 由程序员通过修饰符静态划分主机代码与设备代码。仅在 GPU 端被其他设备函数或 kernel 调用的辅助函数使用 `__device__` 修饰：

```cpp
// 主机端代码（CPU 串行执行）
const int Nx = 12;
const int Ny = 6;
dim3 threadsPerBlock(4, 3);
dim3 numBlocks(Nx/threadsPerBlock.x, Ny/threadsPerBlock.y);
// 此调用将执行 72 个线程：6 个线程块，每块 12 个线程
matrixAddDoubleB<<<numBlocks, threadsPerBlock>>>(A, B, C);
```

```cpp
// 设备端代码（GPU SPMD 执行）
__device__ float doubleValue(float x)
{
   return 2 * x;
}

// kernel definition
__global__ void matrixAddDoubleB(float A[Ny][Nx],
                                 float B[Ny][Nx],
                                 float C[Ny][Nx])
{
   int i = blockIdx.x * blockDim.x + threadIdx.x;
   int j = blockIdx.y * blockDim.y + threadIdx.y;
   C[j][i] = A[j][i] + doubleValue(B[j][i]);
}
```

**示例 3：SPMD 线程数量在程序中显式指定与越界保护（Slide 30）**

与图形着色器或 Brook 中的 `map(kernel, collection)` 不同，CUDA 中核函数启动的实例数**并非**由数据集合大小自动决定，而是由程序员显式指定。当数组维度不是线程块尺寸的整数倍时，必须向上取整计算块数，并在核函数内加入边界检查：

```cpp
// 主机端代码
const int Nx = 11;  // 不是 threadsPerBlock.x (4) 的整数倍
const int Ny = 5;   // 不是 threadsPerBlock.y (3) 的整数倍
dim3 threadsPerBlock(4, 3);
dim3 numBlocks((Nx+threadsPerBlock.x-1)/threadsPerBlock.x,
               (Ny+threadsPerBlock.y-1)/threadsPerBlock.y);

// 此调用仍将启动 72 个线程（6 个线程块，每块 12 个线程）
matrixAdd<<<numBlocks, threadsPerBlock>>>(A, B, C);
```

```cpp
// 设备端 kernel 定义
__global__ void matrixAdd(float A[Ny][Nx],
                          float B[Ny][Nx],
                          float C[Ny][Nx])
{
   int i = blockIdx.x * blockDim.x + threadIdx.x;
   int j = blockIdx.y * blockDim.y + threadIdx.y;

   // 防止数组越界访问
   if (i < Nx && j < Ny)
      C[j][i] = A[j][i] + B[j][i];
}
```

### 4.3 CUDA 执行模型与内存模型（Slides 31–34）

- **执行模型（Slide 31）**：
  - **Host（主机）**：串行执行，由 CPU 实现。
  - **CUDA Device（设备）**：SPMD 并行执行，由 GPU 实现。
- **主机/设备分离的地址空间（Slides 32–33）**：
  - **Host memory address space（主机内存地址空间）**与 **Device "global" memory address space（设备全局内存地址空间）**相互独立。
  - 必须通过 `memcpy` 原语在两个地址空间之间显式搬运数据：

```cpp
float* A = new float[N];  // 在主机内存中分配缓冲区

// 填充主机地址空间指针 A 指向的数据
for (int i = 0; i < N; i++)
   A[i] = (float)i;

int bytes = sizeof(float) * N;
float* deviceA;                 // 在设备地址空间中分配缓冲区
cudaMalloc(&deviceA, bytes);

// 将数据从主机拷贝到设备
cudaMemcpy(deviceA, A, bytes, cudaMemcpyHostToDevice);

// 注意：在主机端直接访问 deviceA[i] 是非法操作！
// 因为 deviceA 并非指向主机地址空间的指针，主机不能直接读写其内容。
```

> 讲义提问：`cudaMemcpy` 让你想起了哪种并行编程模型？（答案：显式的**消息传递 / 分布式地址空间**模型，数据必须通过显式传输原语跨越独立地址空间。）

- **CUDA 设备端三种地址空间（Slide 34）**：
  核函数在 GPU 端可见三种不同的地址空间，它们分别对应程序中不同层级的局部性（Locality），并对 GPU 硬件实现效率（例如硬件如何调度共享同一组变量的线程）具有深远影响：
  1. **Per-thread private memory（每线程私有内存）**：仅该单个线程可读写。
  2. **Per-block shared memory（每块共享内存）**：同一线程块内的所有线程均可读写。
  3. **Device global memory（设备全局内存）**：所有线程块的所有线程均可读写。

### 4.4 实战案例：CUDA 一维卷积（1D Convolution）（Slides 35–37）

考虑如下一维三点均值卷积：

$$\text{output}[i] = \frac{\text{input}[i] + \text{input}[i+1] + \text{input}[i+2]}{3.0}$$

其中输出数组长度为 $N$，输入数组长度为 $N + 2$。

**版本 1：直接读写全局内存（Slide 36）**

每个线程负责计算一个输出元素：

```cpp
#define THREADS_PER_BLK 128

// CUDA Kernel
__global__ void convolve(int N, float* input, float* output) {
   int index = blockIdx.x * blockDim.x + threadIdx.x;  // 线程局部变量
   float result = 0.0f;                                // 线程局部变量
   for (int i = 0; i < 3; i++)
     result += input[index + i];
   output[index] = result / 3.f;                       // 写入全局内存
}

// Host code
int N = 1024 * 1024;
cudaMalloc(&devInput, sizeof(float) * (N+2));  // 在设备内存分配输入数组
cudaMalloc(&devOutput, sizeof(float) * N);     // 在设备内存分配输出数组
// 在此正确初始化 devInput 内容...
convolve<<<N/THREADS_PER_BLK, THREADS_PER_BLK>>>(N, devInput, devOutput);
```

在版本 1 中，每个包含 128 个线程的线程块总共需要发出 $3 \times 128 = 384$ 条对全局内存 `input` 的加载（load）指令，而实际上整个线程块覆盖的输入区间仅为 `input[blockStart]` 到 `input[blockStart + 129]`，共 130 个元素，存在近 3 倍的重复读取。

**版本 2：利用每块共享内存（Shared Memory）暂存输入支撑区（Slide 37）**

所有线程协作将本块所需的 130 个输入元素从全局内存一次性搬入片上 `__shared__` 数组 `support`，随后执行块内屏障同步，再从高速共享内存中完成卷积计算：

```cpp
#define THREADS_PER_BLK 128

// CUDA Kernel
__global__ void convolve(int N, float* input, float* output) {
   __shared__ float support[THREADS_PER_BLK+2];        // 每线程块共享分配
   int index = blockIdx.x * blockDim.x + threadIdx.x;  // 线程局部变量

   // 全块线程协作将输入支撑区加载到共享内存
   // 总计仅需 130 条全局 load 指令，而非 3 * 128 = 384 条
   support[threadIdx.x] = input[index];
   if (threadIdx.x < 2) {
      support[THREADS_PER_BLK + threadIdx.x] = input[index + THREADS_PER_BLK];
   }

   __syncthreads();                                    // 块内全线程屏障同步

   float result = 0.0f;                                // 线程局部变量
   for (int i = 0; i < 3; i++)
     result += support[threadIdx.x + i];
   output[index] = result / 3.f;                       // 写回全局内存
}

// Host code
int N = 1024 * 1024;
cudaMalloc(&devInput, sizeof(float) * (N+2));
cudaMalloc(&devOutput, sizeof(float) * N);
// 在此正确初始化 devInput 内容...
convolve<<<N/THREADS_PER_BLK, THREADS_PER_BLK>>>(N, devInput, devOutput);
```

### 4.5 CUDA 同步原语与抽象总结（Slides 38–39）

**CUDA 提供的三类同步机制（Slide 38）**：
1. **`__syncthreads()`**：块内屏障（Barrier），等待同一线程块内的所有线程全部到达该点后才能继续执行。
2. **原子操作（Atomic Operations）**：例如 `float atomicAdd(float* addr, float amount)`；CUDA 同时支持对**全局内存地址**和**每块共享内存地址**执行原子操作。
3. **主机/设备同步（Host/Device Synchronization）**：在核函数返回（执行完毕）处存在跨所有设备线程的隐式屏障。

**CUDA 抽象小结（Slide 39）**：
- **执行模型（线程层级）**：批量启动海量线程（后文将进一步精确其语义），组织为两级层级——线程归属于线程块（Thread Blocks）。
- **分布式地址空间**：通过内置 `memcpy` 原语在主机与设备地址空间间搬运数据；设备内部区分三类地址空间——每线程私有、每块共享（Shared）、全程序全局（Global）。
- **同步原语**：块内线程屏障同步原语（`__syncthreads()`），以及面向共享变量与全局变量的原子操作原语。

---

## 五、CUDA 实现机制与 NVIDIA V100 SM 微架构（Slides 40–54）

### 5.1 CUDA 语义与工作分配的可扩展性（Slides 40–44）

当 `N = 1024 * 1024`、`THREADS_PER_BLK = 128` 时，`convolve<<<N/128, 128>>>` 一次启动了超过 **100 万个 CUDA 线程**（即 8,192 个线程块）。

> 注：原始讲义 Slide 40、42、71 的简写代码中 `cudaMalloc(&devInput, N+2)` 省略了 `sizeof(float) *`，且卷积末尾省略了 `/ 3.f`；实际可编译代码应以 Slide 36–37 的 `sizeof(float) * (N+2)` 为准。

这引出一个根本问题（Slide 40）：**运行这个 CUDA 程序时，系统会像调用 100 万次 `pthread_create()` 或 `std::thread` 那样，一次性分配 100 万份线程栈空间与操作系统控制块（TCB），并分配 8K 份 `support` 共享内存数组吗？**

答案是否定的。原因在于硬件可扩展性要求（Slide 41）：
- 同一份未经修改的 CUDA 程序必须既能在高端 GPU（例如 16 核）上运行，也能在中端 GPU（例如 6 核）上运行。
- 注意到前文所有 CUDA 代码中均**不包含** `num_cores`（核心数）这一概念；CUDA 线程启动在精神上类似于数据并行模型中的 `forall` 循环。

**CUDA 编译产物的资源元数据（Slide 42）**：
编译后的 CUDA 设备端二进制文件不仅包含程序指令文本（Program Text），还精确记录了每个线程块运行所需的硬件资源清单：
- 每线程块线程数：$128$ 个线程；
- 每线程局部数据量：$B$ 字节（决定寄存器等上下文占用）；
- 每线程块共享内存量：$(128 + 2) \times 4 = 130\text{ floats} = 520$ 字节。

**硬件线程块调度器（Thread Block Scheduler，Slide 43）**：
- 主机发送核函数启动命令 `launch(blockDim, convolve)` 后，GPU 内置的专用硬件**线程块调度器**接管这 8K 个线程块构成的网格（Grid）。
- **CUDA 核心假设**：**线程块之间可以按任意顺序执行（假设块间不存在执行顺序依赖）**。
- GPU 采用尊重各核心物理资源上限（线程上下文槽位、片上高速 Shared Memory 容量、寄存器容量）的**动态调度策略**，将线程块（即“工作单元”）分配到空闲的计算核心（SM）上。

**设计模式共鸣：工作线程池（Worker Pool，Slide 44）**：
这正是并行计算中“问题分解 $\rightarrow$ 子问题（任务/工作）$\rightarrow$ 固定规模的工作者池动态领取执行”这一通用设计模式的又一次体现。同类案例包括：
- **ISPC 的 task 启动实现**：为每个 CPU 超线程创建一个持久化 pthread，在程序生命周期内常驻并动态领取 task；
- **Web 服务器的线程池**：线程数量由 CPU 核心数决定，而非由并发请求数决定，启动时预先创建并等待请求到达。

### 5.2 NVIDIA V100 SM“子核（Sub-core）”微架构与 Warp 执行（Slides 45–49）

NVIDIA V100 的每个流式多处理器（SM）内部包含 4 个对称的 **子核（Sub-core / Processing Block）**。单个 V100 SM 子核包含以下硬件部件（Slide 45）：

| 硬件部件 | 单子核配置 | 吞吐特征 |
| :--- | :--- | :--- |
| **Warp Selector + Fetch/Decode** | 1 组取指/译码与 Warp 选择器 | 每时钟周期从最多 16 个活跃 Warp 中选取 1 个可运行 Warp 发射指令 |
| **SIMD FP32 功能单元** | 16 个单元共享同一控制逻辑 | 每周期 16 次 FP32 MUL-ADD（每 **2 个时钟周期**完成一条 32 宽 SIMD 指令） |
| **SIMD INT32 功能单元** | 16 个单元共享同一控制逻辑 | 每周期 16 次 INT32 MUL/ADD（每 **2 个时钟周期**完成一条 32 宽 SIMD 指令） |
| **SIMD FP64 功能单元** | 8 个单元共享同一控制逻辑 | 每周期 8 次 FP64 MUL/ADD（每 **4 个时钟周期**完成一条 32 宽 SIMD 指令） |
| **Load/Store 单元** | 专用访存执行单元 | 负责全局内存、共享内存与局部内存读写 |
| **Tensor Core 单元** | 专用矩阵乘加单元 | 用于深度学习低精度矩阵运算（后续课程详述） |
| **寄存器文件（Register File）** | 64 KB 标量寄存器 | 静态切分给驻留在本子核的所有 CUDA 线程（每线程拥有独立的 `R0, R1, R2, ...`） |

**Warp 与 SIMT 执行模型（Slides 46–48）**：
- 在一个线程块中，每连续 **32 个线程**组成一个硬件执行组，称为 **Warp**（线程 0–31 属于 Warp 0，线程 32–63 属于 Warp 1，依此类推）。
- 因此，一个 256 线程的线程块会被映射到 $256 / 32 = 8$ 个 Warp；V100 的每个子核最多可以同时驻留并交错调度 **16 个 Warp**。
- **SIMT（Single Instruction, Multiple CUDA Thread，单指令多线程）**：
  - 若同一 Warp 内的 32 个线程当前执行的是**同一条指令**，硬件就会以 SIMD 方式让它们共享控制逻辑并行执行。
  - 若这 32 个线程因条件分支而无法执行相同指令，就会发生**分支发散（Divergent Execution）**，性能将下降。
  - 这种映射与 ISPC 在一个 gang 内运行程序实例的方式非常相似，但存在本质区别：**CUDA 程序并未像 ISPC 那样在编译期显式编译为 SIMD 向量指令**；相反，CUDA 线程运行的是标量指令流，由 GPU 硬件在运行期动态检测同一 Warp 的 32 个独立线程是否处于相同指令位置，并在满足条件时将其合并到 SIMD ALU 上执行。
  - **Warp 并非 CUDA 核心语言抽象的一部分**（除了少数 Warp 级内建原语如 swizzle/shuffle 与 vote），但却是理解现代 NVIDIA GPU 性能的决定性实现细节。

**子核指令流水线执行示例（Slide 49）**：
考虑某个 Warp 中所有线程执行以下三条相互独立的标量指令流：

```text
00  fp32  mul r0 r1 r2
01  int32 add r3 r4 r5
02  fp32  mul r6 r7 r8
```

因为整个 Warp 包含 32 个 CUDA 线程，而单个子核只有 16 个 FP32 ALU 和 16 个 INT32 ALU：
- 时钟 1：取指指令 `00`；
- 时钟 2–3：指令 `00` 占用 16 个 FP32 ALU 连续执行 **2 个时钟周期**（先算前 16 个线程，再算后 16 个线程）；同时在时钟 2 取指指令 `01`；
- 时钟 3–4：指令 `01` 占用 16 个 INT32 ALU 执行 **2 个时钟周期**（与指令 `00` 的第二拍重叠并发执行）；同时取指指令 `02`；
- 时钟 4–5：指令 `02` 紧接着在 FP32 ALU 上执行 2 个时钟周期。

### 5.3 完整 NVIDIA V100 SM 与全芯片几何规格（Slides 50–54）

**单个 V100 SM 完整结构（Slides 50–51）**：
- 集成 **4 个子核**，每个子核拥有 64 KB 寄存器，整个 SM 共计 **256 KB 寄存器文件**，供最多 **64 个 Warp**（即 $64 \times 32 = 2{,}048$ 个 CUDA 线程）划分使用。
- 集成 **128 KB 统一片上存储**，可配置切分为 **Shared Memory + L1 Cache**。
- 每个时钟周期，SM 内的 4 个子核各自从自己的 16-Warp 分区中选择 1 个可运行 Warp，并为该 Warp 内所有活跃（或因发散被掩码选中的）CUDA 线程执行下一条指令。
- 以 `convolve` 核函数（128 线程/块，520 字节 `support`）为例：每个线程块拆分为 $128 / 32 = 4$ 个 Warp 映射到 SM 上执行，并在片上 Shared Memory 中占用 520 字节。

**完整 NVIDIA V100 芯片几何规格（Slides 52–53）**：

| 架构参数 | NVIDIA V100 规格 | 计算与说明 |
| :--- | :--- | :--- |
| **SM 核心总数** | $80\text{ SMs}$ | 全芯片共 80 个流式多处理器 |
| **核心时钟频率** | $1.245\text{ GHz}$ | 基准计算频率 |
| **FP32 FMA ALU 总数** | $5{,}120$ 个 | $80\text{ SMs} \times 4\text{ sub-cores} \times 16\text{ FP32 ALUs}$ |
| **FP32 峰值算力** | $12.7\text{ TFLOP/s}$ | $5{,}120 \times 2\text{ FLOPs (mul-add)} \times 1.245\text{ GHz} \approx 12.75\text{ TFLOP/s}$ |
| **全芯片最大并发 Warp 数** | $5{,}120\text{ Warps}$ | $80\text{ SMs} \times 64\text{ Warps/SM}$ |
| **全芯片最大并发 CUDA 线程数** | $163{,}840$ 线程 | $5{,}120\text{ Warps} \times 32\text{ threads/warp}$ |
| **片上 L2 缓存** | $6\text{ MB}$ | 所有 80 个 SM 共享 |
| **片外显存（HBM）** | $16\text{ GB}$ | 4096-bit 位宽，峰值带宽 **$900\text{ GB/s}$** |

**SIMT 与分支发散硬件示意图（Slide 54）**：

![Slide 54：GPU SIMT 执行模型回顾——8 路标量指令流共享同一 8 宽向量 ALU，当线程 6 因分支发散停留在 add r4, r1, r2 而其余 7 个线程执行 mul r1, r0, r0 时，硬件将 ALU 6 掩码屏蔽（masked off）](/assets/images/gpuarch_s54.png)

如图所示，现代 GPU 执行的硬件线程本身运行的是**纯标量指令流**；GPU 核心动态检测不同硬件线程是否正在执行同一指令，并利用 SIMD ALU 最多同时执行 SIMD 宽度的线程。当线程 6 的程序计数器（PC）指向 `add r4, r1, r2`，而线程 0–5 与线程 7 均指向 `mul r1, r0, r0` 时，执行 `mul` 指令周期内 ALU 6 将被**掩码关闭（masked off）**，线程 6 需在后续周期单独执行其发散路径。

---

## 六、端到端调度推演：在双核 GPU 上运行 CUDA 核函数（Slides 55–65）

为直观理解线程块动态调度与片上资源限制（即占用率瓶颈），本节在一个**假设的微型双核 GPU** 上逐步推演 `convolve` 核函数的完整执行过程。

### 6.1 假设硬件平台与核函数资源需求（Slide 56）

- **核函数需求**（`convolve<<<1000, 128>>>`）：
  - 总块数：`NUM_BLOCKS = 1000`；
  - 每块线程数：**128 个 CUDA 线程**（4 个 Warp）；
  - 每块共享内存：$130 \times \text{sizeof(float)} = \mathbf{520\text{ Bytes}}$。
- **假设双核 GPU 规格（Core 0 与 Core 1）**（比真实 V100 SM 规模小得多，便于演示）：
  - 每核执行上下文容量：**384 个 CUDA 线程**（12 个 Warp）；
  - 每核 Shared Memory 容量：**1.5 KB（1,536 字节）**；
  - 配备一个全局 **GPU Work Scheduler（硬件工作调度器）**。

### 6.2 逐步调度演进（Slides 57–65）

1. **Step 1（Slide 57）**：主机向 GPU 发送核函数执行命令：`EXECUTE: convolve`，`ARGS: N, input_array, output_array`，`NUM_BLOCKS: 1000`。
2. **Step 2（Slide 58）**：工作调度器将 **Block 0** 映射到 **Core 0**，在 Core 0 上预留 `contexts 0–127`（128 个线程上下文）以及 520 字节共享内存用于 `support` 数组，并将待分配计数器更新为 `NEXT = 1`（`TOTAL = 1000`）。

![Slide 58：CUDA 核函数执行 Step 2——GPU 工作调度器将 Block 0 映射至 Core 0，预留 128 个线程上下文槽位与 520 字节片上共享内存，计数器更新为 NEXT=1](/assets/images/gpuarch_s58.png)

3. **Step 3（Slides 59–61）**：调度器继续以交错（Interleaved）方式将线程块派发至空闲核心：
   - **Block 1** $\rightarrow$ Core 1（`contexts 0–127`，共享内存偏移 `0x0`，占 520 B，`NEXT = 2`）；
   - **Block 2** $\rightarrow$ Core 0（`contexts 128–255`，共享内存紧邻 Block 0 之后占 520 B，`NEXT = 3`）；
   - **Block 3** $\rightarrow$ Core 1（`contexts 128–255`，共享内存占 520 B，`NEXT = 4`）。
   - **关键停滞点（资源瓶颈）**：此时每个核心上**仅容纳了 2 个线程块（256 个线程）**！尽管每个核心的线程上下文槽位还空余 $384 - 256 = 128$ 个（理论上足够再装下第 3 个块），但共享内存已消耗 $2 \times 520 = 1{,}040\text{ B}$；若再塞入第 3 个块，需要 $3 \times 520 = 1{,}560\text{ B} > 1.5\text{ KB}$（1,536 B），因此**第 3 个线程块因共享内存不足而无法放入**，调度器暂停派发并等待已有块执行完毕。
   *(注：原始幻灯片中用 `@ 0x520` 标注第 2 个块的共享内存起始偏移，意指十进制偏移 520 字节，准确十六进制应为 `0x208`。)*
4. **Step 4（Slide 62）**：Core 0 上的 **Block 0** 执行完成，释放 `contexts 0–127` 以及其占用的 520 字节共享内存。
5. **Step 5（Slide 63）**：调度器立即将 **Block 4** 派发到 Core 0 空出的槽位（`contexts 0–127`，偏移 `0x0`，`NEXT = 5`）。
6. **Step 6（Slide 64）**：Core 0 上的 **Block 2** 执行完成，释放 `contexts 128–255` 及对应共享内存。
7. **Step 7（Slide 65）**：调度器随即将 **Block 5** 派发至 Core 0 的 `contexts 128–255`，计数器推进至 `NEXT = 6`。

![Slide 65：CUDA 核函数执行 Step 7——随着 Core 0 上原有线程块陆续完成并释放上下文与共享内存，调度器将 Block 4 与 Block 5 动态补位调度到 Core 0，而 Core 1 仍在执行 Block 1 与 Block 3](/assets/images/gpuarch_s65.png)

整个过程持续循环，直至全部 1,000 个线程块执行完毕。

---

## 七、进阶调度语义、并发陷阱与全讲总结（Slides 66–74）

理解下面几个调度问题，即意味着真正掌握了 CUDA 在 GPU 上的执行机制以及本课程迄今为止讨论的工作调度核心问题（Slide 66）。

### 7.1 为什么必须为线程块内的所有线程同时分配执行上下文？（Slide 67）

考虑一个包含 **256 个 CUDA 线程**的 `convolve` 线程块（`#define THREADS_PER_BLK 256`），运行在一个仅能同时容纳 **128 个线程（4 个 Warp）**的假设 SM 核心上。

**提问**：系统为什么不能先将线程 0–127 从头到尾运行完毕，再将线程 128–255 从头到尾运行完毕，从而执行完整个 256 线程的线程块呢？

**解答**：
- CUDA 核函数允许在**同一线程块内的线程之间建立依赖关系**，最典型的例子就是 `__syncthreads()` 屏障同步。
- 一旦存在块内依赖，系统就不能按任意串行批次执行块内线程：若先运行线程 0–127，它们会在 `__syncthreads()` 处永远阻塞，等待永远不会被调度上核的线程 128–255，导致**死锁（Deadlock）**。
- **CUDA 核心并发语义**：**同一线程块内的所有线程都在逻辑与物理上并发运行（Live at the same time）**；只要块内某个线程处于可运行状态，系统保证它最终一定会被执行（无死锁）。因此，一个线程块启动时，目标 SM 必须能一次性为其全部线程分配完整的寄存器与执行上下文。

### 7.2 CUDA 抽象的实现要点汇总（Slide 68）

- **线程块（Thread Blocks）可由系统按任意顺序调度**：
  - 系统假设线程块之间无执行顺序依赖（逻辑并发），这与 **ISPC tasks** 非常相似。
- **同一线程块内的 CUDA 线程真正并发驻留运行**：
  - 线程块开始执行时，块内所有线程同时存在并已分配好各自的寄存器状态（这一语义给硬件调度器施加了硬性资源约束）。
  - 单个线程块本身就是一个 SPMD 协作程序（类似 ISPC 的 program instances gang），块内线程是并发协作的“工作者（workers）”。
- **NVIDIA GPU 硬件实现细节**：
  - NVIDIA GPU 的 **Warp** 在性能特征上近似于 ISPC 的 gang（但与 ISPC gang 不同，Warp 概念在核心编程模型中并不显式存在，除 swizzle/vote 等 Warp 内建操作外）。
  - 同一线程块内的所有 Warp 必定被调度到**同一个 SM** 上，从而允许它们通过片上 Shared Memory 进行高带宽、低延迟的通信。
  - 只有当块内**所有线程**全部退出后，该线程块占用的资源（共享内存与 Warp 执行上下文）才会被回收并释放给下一个待调度的线程块。

### 7.3 块间通信辨析：合法原子互斥 vs 非法块间同步死锁（Slides 69–70）

**案例 A：合法的跨块原子直方图统计（Histogram，Slide 69）**

给定取值范围为 0–9 的整数数组 `int A[N]`，所有线程块并发统计各数值出现频次，并向全局内存中的 `int counts[10]` 执行原子累加：

```cpp
// Thread block 0 ... Thread block N 均执行：
atomicAdd(&counts[A[i]], 1);
```

- 注意：讲义从未宣称“CUDA 线程块之间必须完全独立（无数据交互）”，而仅仅指出 **CUDA 保留按任意顺序调度线程块的权利**。
- 上述直方图代码是**完全合法的**！因为这里的原子操作仅用于**互斥（Mutual Exclusion）**，无论线程块按何种先后顺序执行（先块 0 后块 $N$，或反过来，或交错执行），最终累加结果完全一致，丝毫不影响系统的调度自由度。

**案例 B：非法的跨块自旋等待（Deadlock 陷阱，Slide 70）**

假设全局内存中存在初始化为 0 的标志位 `int myFlag = 0`：

```cpp
// Thread block 0:
// do stuff here
atomicAdd(&myFlag, 1);

// Thread block 1:
while (atomicAdd(&myFlag, 0) == 0)
    { }
// do stuff here
```

**思考**：在只有一个 SM、且每 SM 仅能容纳 1 个线程块的 GPU 上运行这段代码会发生什么？
- 若硬件调度器恰好先调度 **Block 0**：Block 0 执行完毕将 `myFlag` 置 1 后退出，随后 Block 1 上核检查到 `myFlag == 1`，程序侥幸通过。
- 若硬件调度器恰好先调度 **Block 1**：Block 1 独占了唯一的 SM 槽位，并在 `while` 循环中死等 `myFlag` 变为非零；而负责修改 `myFlag` 的 Block 0 因 SM 已满永远无法被调度上核，整个程序陷入**永久死锁**！

因此，任何依赖“另一个线程块必须先执行到某一点”的跨块同步模式都违背了 CUDA 编程模型。

### 7.4 补充内容（Bonus）：“持久化线程（Persistent Thread）”风格（Slide 71）

某些底层极致优化场景会采用“Persistent Thread（持久化线程）”风格，其思路是：程序员直接结合目标 GPU 的精确硬件参数（SM 数与每 SM 最大驻留块数），**恰好启动刚好填满整张 GPU 的线程块数量**，并由应用程序代码自行实现工作分发（绕过 GPU 硬件线程块调度器）：

```cpp
#define THREADS_PER_BLK 128
#define BLOCKS_PER_CHIP 80 * (32*64/128) // 强绑定于 V100 GPU 规格（80 SMs * 16 blocks/SM）

__device__ int workCounter = 0;          // 全局内存共享工作计数器

__global__ void convolve(int N, float* input, float* output) {
  __shared__ int startingIndex;
  __shared__ float support[THREADS_PER_BLK+2];  // 块内共享

  while (1) {
     if (threadIdx.x == 0)
        startingIndex = atomicInc(workCounter, THREADS_PER_BLK); // 实际 CUDA API 为 atomicAdd(&workCounter, THREADS_PER_BLK)
     __syncthreads();
     if (startingIndex >= N)
        break;

     int index = startingIndex + threadIdx.x;   // 线程局部变量
     support[threadIdx.x] = input[index];
     if (threadIdx.x < 2)
        support[THREADS_PER_BLK+threadIdx.x] = input[index+THREADS_PER_BLK];
     __syncthreads();

     float result = 0.0f;                       // 线程局部变量
     for (int i = 0; i < 3; i++)
       result += support[threadIdx.x + i];
     output[index] = result;
     __syncthreads();
  }
}

// host code //////////////////////////////////////////////////////
int N = 1024 * 1024;
cudaMalloc(&devInput, N+2);   // 实际应为 sizeof(float) * (N+2)
cudaMalloc(&devOutput, N);    // 实际应为 sizeof(float) * N
// 在此正确初始化 devInput 内容...
convolve<<<BLOCKS_PER_CHIP, THREADS_PER_BLK>>>(N, devInput, devOutput);
```

- **代价与警告**：该写法把程序员的心智模型改写为“所有启动的 CUDA 线程此刻都在 GPU 上同时物理运行”，但它严重依赖特定型号 GPU 的硬件实现假设（例如 `BLOCKS_PER_CHIP` 写死了 V100 的参数），破坏了 CUDA 最核心的跨代硬件可移植性（讲义评价：*Ugg!*）。

### 7.5 全讲核心总结与延伸预告（Slides 72–74）

**CUDA 编程与执行模型总览（Slide 72）**：
- **执行语义**：
  - 将问题划分为多个线程块，在精神上属于**数据并行模型**（旨在做到与机器规模无关，由系统将块调度至任意数量的核心）。
  - 同一线程块内的线程**确实并发运行**（因为它们需要相互协作）。
  - 在单个线程块内部，属于 **SPMD 共享地址空间编程**。
  - 这些执行模型之间存在微妙而关键的差异——遇到任何新的并行编程系统时，都应追问其底层究竟采用了何种并发语义。
- **内存语义**：
  - **分布式地址空间**：主机内存与设备内存分离。
  - **设备内三层独立空间**：线程局部（Local）、块内共享（Shared）、全局（Global）变量；通过 load/store 指令在其间移动数据，因此将其视为三个不同地址空间是完全正确的。
- **关键硬件实现细节**：
  - 同一线程块内的所有线程被调度至同一个 GPU **SM**，以实现经由片上 Shared Memory 的高速通信。
  - 线程块内的线程按 32 个一组划分为 **Warp**，在 GPU 硬件上以 **SIMT** 方式执行。

**两点补充说明（Slides 73–74）**：
1. **固定功能图形硬件**：本讲聚焦于利用 CUDA 驱动 GPU 的可编程计算核心（通过硬件工作调度器映射任务）。别忘了 GPU 依然保留着图形管线接口，芯片上大量非可编程的专用图形加速硬件（如光栅化器、纹理过滤单元等）在运行 CUDA 程序时基本处于“关闭”状态（图形管线高效实现详见 Stanford CS248a / CS348K）。
2. **Tensor Core 预告**：本讲甚至尚未展开 SM 内部专为深度学习设计的 **Tensor Core**（提供数百 TFLOP/s 级矩阵算力），这将在本学期后续的 AI 加速器专题中深入探讨。
