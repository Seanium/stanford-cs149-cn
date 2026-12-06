从 [Lecture 01](../lec01-efficiency/) 到 [Lecture 06](../lec06-perfopt2/)，课程围绕多核 CPU 构建了 SIMD 向量化（ISPC）、任务负载均衡与缓存局部性优化的完整框架。而本讲标志着硬件范式的根本跃迁：从追求单线程最低延迟的**延迟优先处理器**（Latency-Oriented CPU），跨越到以极致晶体管密度换取海量并发的**吞吐优先处理器**（Throughput-Oriented GPU）。

本精学导读基于 **Stanford CS149 Lecture 07**（GPU Architecture & CUDA Programming）原版 74 页讲义重构，沿“核心脉络与硬件演化直觉 → CUDA 抽象模型与并发语义边界 → NVIDIA V100 SM 微架构与硬件调度追踪 → SM 占用率、合并访存与 32-Bank 冲突的严格数理推导 → 高频工程陷阱与自测实战”主线展开，为后续 [Lecture 08（数据并行与 Scan 原语）](../lec08-dataparallel/)、[Lecture 10（Tensor Core 与 AI 加速器）](../lec10-accelerators/) 以及 [Asst 3（CUDA 扫描与并行渲染器）](../lab-asst3/) 奠定底层硬件心智模型。

---

## 一、核心脉络与直觉建立：从图形管线到吞吐优先并行引擎

### 1.1 第一性原理：CPU 与 GPU 的晶体管面积账本

要理解 GPU 为什么快、又为什么会慢，必须先看清芯片面积的分配哲学。现代 CPU 将绝大部分晶体管投入到**缩短单条指令流的执行延迟**——庞大的多级缓存（L1/L2/L3）、复杂分支预测器、超深乱序执行窗口（ROB/RS）与硬件预取器；而 GPU 做出截然相反的赌注：假设程序天然存在**数万至数十万个独立并发任务**，因而大胆砍掉复杂乱序控制与巨型私有缓存，把硅片面积压向两样东西——**密排的 SIMD 算术单元阵列**与**巨量片上寄存器文件**（Slides 3, 15, 50–53）。

| 硬件设计维度 | 现代多核 CPU（延迟优先） | 现代 GPU，以 NVIDIA V100 为例（吞吐优先） |
| :--- | :--- | :--- |
| **晶体管面积主投向** | 深乱序执行引擎、高精度分支预测器、大容量多级缓存 | 大规模 SIMD ALU（5,120 个 FP32 单元）与巨型片上寄存器文件（$80 \times 256\text{ KB} = 20\text{ MB}$） |
| **延迟隐藏核心手段** | 用 Cache 降低平均访存延迟，用乱序执行挖掘单线程 ILP | **零开销硬件多线程**：单芯片可同时驻留 5,120 个 Warp（163,840 个线程），用指令流交错掩盖延迟 |
| **上下文切换成本** | OS 线程切换需数千周期（寄存器压栈/出栈与内核态开销） | **单周期零开销切换**：全部活跃 Warp 的寄存器常驻片上 Register File，切换仅需选通指针 |
| **主存系统设计** | 低延迟 DDR4/DDR5，典型带宽 $50\text{–}300\text{ GB/s}$ | 超宽位宽 HBM2（4096-bit），V100 峰值带宽达 $900\text{ GB/s}$（现代 H100 已突破 $3.35\text{ TB/s}$） |
| **单线程性能表现** | 极强（高主频 + 深度超标量发射） | 极弱（低主频 1.245 GHz + 顺序发射 + 无复杂预测） |

<div class="intuition-box" markdown="1">
<div class="box-label">核心直觉 · 为什么 GPU 必须靠“海量并发”活着</div>

在 CPU 上，多核多线程往往是为了提速；在 GPU 上，**海量并发连“维持基本正常运转”都是硬门槛**。因为 GPU 既没有巨大的私有缓存也没有深乱序窗口，一旦单核上同时活跃的线程数量太少，遇到一次约 400 ns（约 500 周期）的片外显存访问，整个计算阵列就会陷入漫长的空闲停顿。GPU 用“成千上万个轻量执行上下文常驻片上”换取了无需预测、无需缓存救场的吞吐机器。

</div>

### 1.2 历史演化：从 3D 渲染管线到 Compute Mode 的分水岭

GPU 之所以长成今天这副模样，源于它最初的宿主任务——**实时 3D 图形渲染**（Slides 5–15）：输入由数百万三角形网格、材质与光源描述的场景，在几十毫秒内计算每个三角形覆盖的屏幕像素颜色。

在图形管线中，决定像素表面外观的核心是**片元着色器**（Fragment Shader，Slide 13）：

```glsl
uniform sampler2D myTexture;   // 全局只读纹理（跨所有像素共享）
uniform float3 lightDir;       // 全局只读光照方向
varying vec3 norm;             // 逐像素插值输入：表面法线
varying vec2 uv;               // 逐像素插值输入：纹理坐标

vec4 myShader() {              // 对三角形覆盖的每个像素独立调用一次
    vec3 kd = texture2D(myTexture, uv);
    kd *= clamp(dot(lightDir, norm), 0.0, 1.0);
    return vec4(kd, 1.0);      // 输出当前像素的 RGBA 颜色
}
```

请抛开 GLSL 语法细节，抓住它背后的**计算本质**（Slide 13）：着色器是一个**作用于海量独立元素流（顶点流、片元流、像素流）上的纯函数**。这种天然的海量数据并行性（Data Parallelism），让图形硬件厂商每逢工艺进步就能直接把新增晶体管线性转化为更多 SIMD 多线程核心。

2001–2004 年间，科研人员敏锐地意识到这一算力红利，催生了早期 **GPGPU**（General-Purpose Computing on GPUs，Slides 16–19）浪潮：
- **早期 Hack（2002–2003）**：为了对一个 $512 \times 512$ 数组做通用计算，程序员不得不将输出窗口设为 $512 \times 512$，向 GPU 绘制两个刚好铺满全屏的三角形（顶点 `(0,0),(512,0),(512,512),(0,512)`），把数组装进纹理贴图，再把计算逻辑伪装成片元着色器，强行借道光栅化引擎完成 `map` 映射（如 Harris 的格子流体模拟、Purcell 的光线追踪与 Bolz 的稀疏矩阵求解）。
- **Brook 流编程语言（Stanford 2004）**：Ian Buck 等人在斯坦福图形实验室提出 Brook，首次用 `kernel void scale(float amount, float a<>, out float b<>)` 将 GPU 抽象为数据并行流处理器，但编译器底层仍被迫把流程序翻译成 `drawTriangles` 与图形着色器指令。

![Slide 22：2007 年前 GPU 硬件仅暴露固定的图形渲染管线接口（drawPrimitives），任何通用计算都必须伪装成顶点缓冲，依次穿过顶点处理、图元装配、光栅化与片元着色才能写回输出图像缓冲](/assets/images/gpuarch_s22.png)

真正的历史拐点发生在 **2007 年 NVIDIA Tesla 架构**（Slides 23–24）：GPU 首次打破“只能跑图形管线”的枷锁，在硬件层直接暴露了非图形专用的**计算模式接口**（Compute Mode）——允许主机在显存分配任意缓冲区、上传单一核函数二进制，并直接下发 `launch(myKernel, N)` 启动 SPMD 并行实例。讽刺的是，这个通用计算接口在硬件控制上反而比 `drawPrimitives()` 简单得多。与 Tesla 同期诞生的 **CUDA** 遵循一条核心设计哲学：**低抽象距离**（Low Abstraction Distance）——语言原语直接贴合 GPU 硬件的执行与存储物理特性，让程序员既能写出机器无关的可移植并行代码，又能精准触达硬件极限性能。

### 1.3 全讲知识图谱

```text
                       [ GPU 架构与 CUDA 编程核心全景 ]
                                      |
       +------------------------------+------------------------------+
       |                              |                              |
       v                              v                              v
 1. 编程抽象层 (CUDA)           2. 硬件微架构层 (V100)         3. 性能工程与语义边界
 - Host / Device 异构分离       - 80 SM × 4 Sub-core           - SM 四维约束与 Occupancy
 - Grid -> Block -> Thread      - 5120 FP32 ALU @ 1.245 GHz    - Little 定律延迟隐藏推导
 - 3 级设备存储空间             - 256 KB 寄存器 + 128 KB SRAM  - Global 32B/128B 合并访存
 - __syncthreads & Atomics      - 32-thread Warp 动态 SIMT     - Shared 32-Bank 冲突与 +1 Padding
 - 块间无序 vs 块内真并发       - 硬件 Work Scheduler 动态派发 - 死锁禁区与 Persistent Threads
```

---

## 二、CUDA 编程模型与抽象语义：混合并行范式与并发边界

### 2.1 线程层级、静态异构分离与显式边界保护

CUDA 程序在编译期由程序员**静态划分**为主机代码（Host，CPU 串行执行）与设备代码（Device，GPU SPMD 并发执行，Slides 27–31）：
- `__global__` 标记**核函数**（Kernel）：由 Host 发起、在 GPU 上以海量线程网格执行，返回类型必须为 `void`；
- `__device__` 标记**设备辅助函数**：只能被 GPU 上的核函数或其他 `__device__` 函数调用；
- 线程组织为两级结构（每级均支持最多 3 维索引 `dim3`）：整个核函数启动称为一个**网格**（Grid），Grid 包含若干**线程块**（Thread Block），每个 Block 包含若干 **CUDA 线程**（Thread）。

```cpp
// Slide 30：当矩阵尺寸 Nx=11, Ny=5 不是块尺寸 (4, 3) 的整数倍时
const int Nx = 11;
const int Ny = 5;
dim3 threadsPerBlock(4, 3);  // 每块 12 线程
dim3 numBlocks((Nx + threadsPerBlock.x - 1) / threadsPerBlock.x,   // ceil(11/4) = 3
               (Ny + threadsPerBlock.y - 1) / threadsPerBlock.y);  // ceil(5/3)  = 2

// 显式启动 3×2 = 6 个块，共 72 个 CUDA 线程（超出 11×5=55 个有效元素）
matrixAdd<<<numBlocks, threadsPerBlock>>>(d_A, d_B, d_C);

__global__ void matrixAdd(const float* A, const float* B, float* C) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    // 关键：CUDA 启动的是显式线程数，而非 map(kernel, collection)，必须手工做越界保护！
    if (i < Nx && j < Ny) {
        C[j * Nx + i] = A[j * Nx + i] + B[j * Nx + i];
    }
}
```

这里暗藏一个与早期图形着色器或高阶函数 `map(f, array)` 截然不同的语义要点（Slide 30）：**CUDA 的线程总数由启动配置 `<<<gridDim, blockDim>>>` 显式指定，而非由输入数组大小自动决定**。因此向上取整公式 `(N + B - 1) / B` 与核函数内部的 `if (idx < N)` 越界守卫是每一份工业级 CUDA 代码的标准骨架。

> **概念同步 vs 真实运行时异步说明**：讲义 Slide 28 与 Slide 38 为了简化概念模型，将核函数调用表述为“所有设备线程终止后返回、在核函数边界构成隐式全设备屏障”。在真实 CUDA C++ 运行时中，`kernel<<<...>>>` 发起后对 Host CPU 是**异步立即返回**的（Host 可以继续发射下一个 Kernel 或执行 CPU 计算），同一 CUDA Stream 中先后两个核函数在 GPU 端严格串行执行并自带隐式全局屏障；若 Host 需要等待结果就绪，需调用 `cudaDeviceSynchronize()` 或阻塞式 `cudaMemcpy()`。

### 2.2 分布式主机-设备存储与三级设备地址空间

CUDA 的存储模型清晰地映射了物理硬件的局部性边界（Slides 32–34）：

1. **主机内存与设备内存物理隔离**：CPU 内存地址空间与 GPU 显存地址空间彼此独立，必须通过 `cudaMalloc` 在设备端分配空间，再用 `cudaMemcpy(..., cudaMemcpyHostToDevice / cudaMemcpyDeviceToHost)` 显式搬运数据。在 Host 代码中直接解引用设备指针 `deviceA[i]` 会触发非法内存访问（Segfault）。
2. **核函数可见的三级设备地址空间**：
   - **线程私有内存**（Per-thread Private Memory）：仅单个线程可读写，编译器优先分配到零延迟的**片上寄存器**（Registers），放不下或动态索引时才溢出至片外 Local Memory；
   - **块内共享内存**（Per-block Shared Memory，`__shared__`）：同一 Thread Block 内所有线程可共同读写的高速片上 SRAM（延迟约 20–30 周期，带宽数 TB/s），生命周期与该 Block 绑定；
   - **设备全局内存**（Device Global Memory）：全 Grid 所有线程乃至跨核函数均可读写的片外 HBM/GDDR 显存（容量大，延迟约 400–500 周期）。

### 2.3 1D 卷积代码解剖：从 Global 直读到 Shared Memory 协作分块

讲义用 3 点一维均值卷积 `output[i] = (input[i] + input[i+1] + input[i+2]) / 3.f`（Slides 35–37）展示了三级存储空间如何直接转化为访存优化：

```cpp
#define THREADS_PER_BLK 128

// Version 1（Slide 36）：每线程直接从 Global Memory 读取 3 次 -> 每块共发出 3 × 128 = 384 条全局 load
__global__ void convolve_v1(int N, const float* input, float* output) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    float result = 0.0f;
    for (int i = 0; i < 3; i++)
        result += input[index + i];
    output[index] = result / 3.f;
}

// Version 2（Slide 37）：块内 128 线程协作将 130 个输入（含 2 个 Halo）搬入片上 Shared Memory
__global__ void convolve_v2(int N, const float* input, float* output) {
    __shared__ float support[THREADS_PER_BLK + 2];        // 每块 130 × 4B = 520 字节片上 SRAM
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    // 阶段 1：协作加载主体 128 个元素 + 边界 2 个光晕（Halo）元素 -> 仅 130 条全局 load！
    support[threadIdx.x] = input[index];
    if (threadIdx.x < 2) {
        support[THREADS_PER_BLK + threadIdx.x] = input[index + THREADS_PER_BLK];
    }

    __syncthreads();  // 块内硬件屏障：确保全部 130 个元素写完后才开始读

    // 阶段 2：每线程从高速 Shared Memory 读取相邻 3 点完成计算
    float result = 0.0f;
    for (int i = 0; i < 3; i++)
        result += support[threadIdx.x + i];
    output[index] = result / 3.f;
}
```

> **讲义源码细节勘误提示**：Slide 36–37 的主机端正确书写了 `cudaMalloc(&devInput, sizeof(float) * (N + 2))`，但在 Slide 40、42、71 的精简版代码中漏写了 `sizeof(float) *`（直接写成 `cudaMalloc(&devInput, N + 2)`）。在实战中这是排名第一的 CUDA 低级内存越界 Bug——`cudaMalloc` 的第二个参数单位永远是**字节**（Bytes）而非元素个数！

### 2.4 精准回答课堂灵魂四问：CUDA 究竟属于哪种并行模型？

Slide 25 抛出的反思问题贯穿整堂课，答案并不是“非此即彼”，而是**分层混合的并行抽象体系**（Slide 68, 72）：

| 编程抽象层级 | 所属并行模型 | 硬件映射与并发语义 | 与 CPU 模型（ISPC / pthreads）类比 |
| :--- | :--- | :--- | :--- |
| **Host $\leftrightarrow$ Device** | **分布式地址空间 / 消息传递** | 独立物理内存，显式 `cudaMemcpy` 搬运数据 | 类比集群节点间的显式 `send/recv` |
| **Grid（跨 Thread Block）** | **数据并行 / 机器无关任务池** | 硬件调度器将 Block 按**任意顺序**动态派发至任意 SM，无块间依赖假设 | 类比 **ISPC `launch` Tasks**（可按任意顺序调度） |
| **Block（块内线程间）** | **SPMD 共享地址空间** | 同一 Block 全部线程强制共驻**同一 SM**、物理并发运行，共享片上 SRAM，支持 `__syncthreads()` | 类比 **pthreads 共享内存协作**，但无独立 OS 栈与内核态调度 |
| **Warp（硬件 32 线程组）** | **动态 SIMT（隐式 SIMD 聚合）** | 标量指令流由硬件动态判定同 PC 线程并映射至 16/32 宽向量 ALU | 性能特征类比 **ISPC Gang**，但 CUDA 编译产物为标量指令而非显式向量指令 |

### 2.5 硬件语义铁律：为何 CUDA 线程绝不是 pthread？

面对 `convolve<<<8192, 128>>>` 启动的 **1,048,576 个线程**（8,192 个 Block，Slide 40），初学者常误以为系统会像 `pthread_create()` 那样瞬间分配 100 万份线程栈、100 万个线程控制块（TCB）和 8,192 份 `support` 数组。

事实完全相反（Slides 41–44）：CUDA 编译器在生成的设备二进制中，除了指令文本外，还会静态打包一份**单块资源需求清单**（`128 threads/block`、`B bytes local/thread`、`520 bytes shared/block`）。当 Host 发射核函数时，GPU 硬件的 **Thread Block Scheduler** 只需维护两个轻量计数器（`NEXT` 与 `TOTAL`），**只为当前真正分配到各 SM 上执行的活跃 Block** 预留片上寄存器和 Shared Memory；其余数千个 Block 根本尚未实例化，静静排队等待已有 Block 退出后复用同一片物理槽位。这与 [Lecture 05](../lec05-perfopt1/) 中的 ISPC 任务线程池、Web 服务器固定工作线程池同属一套经典的**工作池**（Worker Pool）设计模式，使同一份无 `num_cores` 硬编码的 CUDA 二进制能在 6 核笔记本 GPU 与 80 SM 数据中心 GPU 上无缝扩展。

---

## 三、GPU 硬件微架构与执行机制：V100 SM、Warp SIMT 与硬件调度

### 3.1 NVIDIA Volta V100 SM 与全芯片微架构框图

理解一切 CUDA 调优参数的前提，是在脑海中建立精确的片上硬件拓扑（Slides 45–53）。一颗 **NVIDIA V100 GPU** 在 1.245 GHz 主频下集成 **80 个流式多处理器**（Streaming Multiprocessor, SM），每个 SM 内部由 **4 个完全对称的子核**（Sub-core / Processing Block）和一块共享的 128 KB 统一片上 SRAM 组成：

```text
+======================================================================================+
|                    NVIDIA V100 SM（全芯片 80 SM @ 1.245 GHz）                         |
|      总寄存器: 256 KB (65,536 × 32-bit) | 最大并发: 64 Warps (2,048 Threads) / SM    |
+======================================================================================+
|                                                                                      |
|  +--------------------+  +--------------------+  +--------------------+  +---------+ |
|  |   Sub-core 0       |  |   Sub-core 1       |  |   Sub-core 2       |  |Sub-core3| |
|  +--------------------+  +--------------------+  +--------------------+  +---------+ |
|  | [Warp Selector]    |  | [Warp Selector]    |  | [Warp Selector]    |  |   ...   | |
|  | 管理最多 16 Warps  |  | 管理最多 16 Warps  |  | 管理最多 16 Warps  |  | 16 Warps| |
|  | [Fetch / Decode]   |  | [Fetch / Decode]   |  | [Fetch / Decode]   |  |         | |
|  +--------------------+  +--------------------+  +--------------------+  +---------+ |
|  | Register File 64KB |  | Register File 64KB |  | Register File 64KB |  | RF 64KB | |
|  | (16,384 × 32-bit)  |  | (16,384 × 32-bit)  |  | (16,384 × 32-bit)  |  |         | |
|  | Warp 0,4,8...60    |  | Warp 1,5,9...61    |  | Warp 2,6,10...62   |  | 3,7..63 | |
|  +--------------------+  +--------------------+  +--------------------+  +---------+ |
|  | 16× FP32 (2 cyc/W) |  | 16× FP32 (2 cyc/W) |  | 16× FP32 (2 cyc/W) |  | 16 FP32 | |
|  | 16× INT32(2 cyc/W) |  | 16× INT32(2 cyc/W) |  | 16× INT32(2 cyc/W) |  | 16 INT32| |
|  |  8× FP64 (4 cyc/W) |  |  8× FP64 (4 cyc/W) |  |  8× FP64 (4 cyc/W) |  |  8 FP64 | |
|  |  2× Tensor Cores   |  |  2× Tensor Cores   |  |  2× Tensor Cores   |  |  2 TC   | |
|  |  8× LD/ST Units    |  |  8× LD/ST Units    |  |  8× LD/ST Units    |  |  8 LD/ST| |
|  +---------+----------+  +---------+----------+  +---------+----------+  +----+----+ |
|            |                       |                       |                  |      |
|            +-----------------------+-----------+-----------+------------------+      |
|                                                |  Crossbar / 32-Bank 互连网络        |
|  +---------------------------------------------v----------------------------------+  |
|  |      128 KB 统一片上 SRAM：可配置切分为 Shared Memory（最高 96 KB）+ L1 Cache   |  |
|  |      [Bank 0] [Bank 1] [Bank 2] ... [Bank 30] [Bank 31]（每 Bank 宽 4 字节）    |  |
|  +---------------------------------------------+----------------------------------+  |
+================================================|=====================================+
                                                 v  片上互连网络 (NoC)
                          +--------------------------------------------+
                          |        6 MB 统一 L2 Cache（80 SM 共享）     |
                          +----------------------+---------------------+
                                                 v  4096-bit HBM2 内存控制器
                          +--------------------------------------------+
                          |       16 GB HBM2 显存 @ 900 GB/s 峰值带宽   |
                          +--------------------------------------------+
```

**全芯片算力与并发容量核算**（Slide 53）：
- **FP32 物理 ALU 总数**：$80\text{ SM} \times 4\text{ Sub-core/SM} \times 16\text{ FP32/Sub-core} = 5{,}120\text{ FP32 FMA ALUs}$；
- **FP32 峰值吞吐**（每条乘加 FMA 计 2 FLOPs）：
  $$P_{\text{peak,FP32}} = 5{,}120 \times 2\text{ FLOP/cyc} \times 1.245\text{ GHz} \approx \mathbf{12.75\text{ TFLOP/s}}$$
  （注：Tensor Core 的数百 TFLOP/s 矩阵算力将在 [Lecture 10](../lec10-accelerators/) 专项拆解）；
- **全芯片最大并发驻留**：$80 \times 64 = \mathbf{5{,}120\text{ Warps}}$，即同时在片上保持活跃上下文的线程高达 **$163{,}840$ 个**！

#### 子核双周期节拍与独立流水线重叠（Slide 49）

注意一个常被忽略的硬件细节：每个 Sub-core 只有 **16 个** FP32 ALU，而一个 Warp 逻辑宽 **32 个线程**。因此：
- 一条 32 线程的 FP32 指令必须连续占用这 16 个 FP32 ALU **2 个时钟周期**（第 1 拍执行 Lane 0–15，第 2 拍执行 Lane 16–31）；FP64 单元仅 8 个，一条 32 宽 FP64 指令占 **4 个时钟周期**；
- 由于 **INT32 单元**（16 个）与 **FP32 单元**（16 个）拥有独立的数据通路，当同一 Warp 或不同 Warp 交替发射独立的 `fp32 mul` 与 `int32 add`（如地址偏移计算与浮点计算交织）时，Sub-core 可以在连续两个周期内向两条流水线背靠背派发，实现算术与寻址计算的双发射重叠（Slide 49 时间线）。

### 3.2 Warp 动态 SIMT、分支发散与硬件执行掩码栈

CUDA 语言规范本身并没有把“Warp”写入核心编程模型（仅有 shuffle / vote 等底层原语暴露了它），但在 NVIDIA GPU 硬件实现中，同一 Thread Block 内的线程按连续编号每 **32 个**捆绑为一个**线程束**（Warp）：线程 `0–31` 构成 Warp 0，`32–63` 构成 Warp 1，依此类推。例如一个 128 线程的 `convolve` 块被切分为 4 个 Warp，分别映射到 SM 的 4 个 Sub-core（Slide 51）。

与 ISPC 在编译期直接生成显式 SIMD 向量指令不同，NVIDIA 的 **SIMT**（Single Instruction, Multiple Thread）模型让每个线程保持标量指令流视角，由硬件在运行时动态检测同 Warp 内哪些线程位于相同 PC，合并送入 SIMD ALU 执行（Slides 48, 54）。一旦同一 Warp 内线程走向不同分支，就发生**控制流发散**（Branch Divergence）。

![Slide 54：GPU SIMT 分支发散硬件机制——8 路微型模型中线程 0–5 与 7 正在执行 mul r1, r0, r0，而线程 6 跳转至 add r4, r1, r2，硬件必须将 ALU 6 置为掩码屏蔽（masked off），再于后续周期单独执行线程 6](/assets/images/gpuarch_s54.png)

#### 经典 SIMT 重聚栈（Reconvergence Stack）与 Volta 独立线程调度（ITS）

在经典 SIMT 模型中，硬件为每个 Warp 维护一个执行掩码栈，每条栈帧记录三元组 $\langle \text{ReconvPC},\; \text{NextPC},\; \text{ActiveMask} \rangle$。以一个 8-lane 微型 Warp 执行嵌套 `if-else` 为例：

```cpp
// PC0: 全部活跃 ActiveMask = 1111_1111
if (threadIdx.x < 4) {      // PC1 (外层分支): T0-T3 取 true，T4-T7 取 false
    A();                    // PC2
    if (threadIdx.x < 2) {  // PC3 (内层分支): T0-T1 取 true，T2-T3 取 false
        B1();               // PC4
    } else {
        B2();               // PC5
    }                       // 内层重聚点 Reconv_B = PC6
} else {
    C();                    // PC7
}
D();                        // 外层重聚点 Reconv_A = PC8
```

硬件状态逐阶段演进如下：

| 执行阶段 | 当前发射 PC | 活跃掩码 ActiveMask | SIMT 栈状态（栈顶 $\rightarrow$ 栈底） | 有效 ALU 利用率 |
| :--- | :--- | :--- | :--- | :--- |
| 1. 判定外层分支 | `PC1` | `1111_1111` | `[(Reconv: PC8, Mask: 1111_1111)]` | $8/8 = 100\%$ |
| 2. 执行外层 `true` 分支 | `PC2` (`A`) | `1111_0000` | `[(PC8, PC2, 1111_0000), (PC8, PC7, 0000_1111), ...]` | $4/8 = 50\%$ |
| 3. 嵌套发散，执行 `B1` | `PC4` (`B1`) | `1100_0000` | `[(PC6, PC4, 1100_0000), (PC6, PC5, 0011_0000), (PC8, PC7, ...)]` | $2/8 = 25\%$ |
| 4. `B1` 到 `PC6`，弹出切 `B2` | `PC5` (`B2`) | `0011_0000` | `[(PC6, PC5, 0011_0000), (PC8, PC7, 0000_1111), ...]` | $2/8 = 25\%$ |
| 5. 内层重聚后到 `PC8`，切 `C` | `PC7` (`C`) | `0000_1111` | `[(PC8, PC7, 0000_1111), (PC8, 1111_1111)]` | $4/8 = 50\%$ |
| 6. `C` 到 `PC8`，全员重聚 | `PC8` (`D`) | `1111_1111` | `[]` | $8/8 = 100\%$ |

若一个 Warp 分裂出 $K$ 条互斥执行路径，耗时分别为 $T_1, T_2, \dots, T_K$，则该 Warp 的总耗时为**串行总和**：

$$T_{\text{warp}} = \sum_{k=1}^{K} T_k$$

最坏情况下（32 条互斥路径，或 1 个线程跑极长循环而其余 31 个线程提前结束），Warp 有效算力将跌至峰值的 **$1/32 = 3.125\%$**。

**Volta（V100）及之后架构的独立线程调度（ITS）**：自 V100 起，硬件为 Warp 内**每个线程维护独立的 PC 与调用栈**（Independent Thread Scheduling），允许不同分支的线程细粒度交错推进，从而消除了旧架构下同 Warp 内自旋锁导致的活锁/死锁。但**性能物理铁律丝毫未变**：单个 Sub-core 在同一拍依然只能广播一条指令，只能合并执行当前 PC 相同的那组活跃线程，分支发散的 ALU 空转代价完全照旧。若需在发散后强制重新对齐以恢复满宽 SIMT 吞吐（或安全调用 Warp Shuffle），应显式使用 `__syncwarp(mask)`。

### 3.3 双核 GPU 调度全过程追踪：直观看见“资源悬崖”（Slides 56–65）

讲义用一个微型双核 GPU 模型完整演练了 `convolve_v2` 的调度过程：每个核心拥有 **384 个线程上下文槽位**（12 Warps）与 **1.5 KB（1,536 B）片上共享内存**；每个 `convolve` 线程块需要 **128 线程**（4 Warps）和 **520 B 共享内存**，Host 共下发 `NUM_BLOCKS = 1000`。

![Slide 58：Step 2 调度启动——GPU Work Scheduler 将 Block 0 派发至 Core 0，预留上下文 0–127 与 520 B 共享内存，调度器全局指针递增至 NEXT = 1](/assets/images/gpuarch_s58.png)

调度器以交错轮询方式向两核填装线程块：
1. Block 0 $\rightarrow$ Core 0（占上下文 `0–127`，Shared `0x0` 处 520 B）；
2. Block 1 $\rightarrow$ Core 1（占上下文 `0–127`，Shared `0x0` 处 520 B）；
3. Block 2 $\rightarrow$ Core 0（占上下文 `128–255`，Shared `0x520` 处 520 B）；
4. Block 3 $\rightarrow$ Core 1（占上下文 `128–255`，Shared `0x520` 处 520 B）。

此时**关键瓶颈爆发**（Slide 61）：虽然每个核心的线程上下文区还剩整整 128 个空位（`256–383`），但 3 个块共需 $3 \times 520 = 1{,}560\text{ B} > 1{,}536\text{ B}$，**仅多出 24 字节**就导致第 3 个块无法塞入！每核上限被死锁在 2 个块，整整 **$1/3$ 的硬件线程槽位永久闲置**（Occupancy 跌至 $8/12 = 66.7\%$）。

![Slide 65：Step 7 稳态交替——Core 0 上 Block 0 与 Block 2 先后执行完毕释放资源后，调度器迅速将 Block 4 与 Block 5 分别补位到 0–127 与 128–255 槽位，而 256–383 槽位始终因共享内存上限空置](/assets/images/gpuarch_s65.png)

---

## 四、数学推导与性能工程：SM 占用率、合并访存与 32-Bank 冲突

### 4.1 SM 四维资源约束与占用率（Occupancy）精确公式

**理论占用率**（Theoretical Occupancy）衡量单个 SM 上实际并发驻留的活跃 Warp 数占其硬件上限的比例：

$$\text{Occupancy} = \frac{B_{\text{active}} \cdot W_{\text{blk}}}{W_{\max}}, \qquad W_{\text{blk}} = \left\lceil \frac{T_{\text{blk}}}{32} \right\rceil$$

硬件线程块调度器决定每 SM 驻留块数 $B_{\text{active}}$ 时，必须同时满足**四维硬性物理约束**：

$$B_{\text{active}} = \min\!\left(\; B_{\text{hw\_cap}},\;\; \left\lfloor \frac{W_{\max}}{W_{\text{blk}}} \right\rfloor,\;\; B_{\text{reg}},\;\; \left\lfloor \frac{S_{\text{SM}}}{S_{\text{blk}}} \right\rfloor \;\right)$$

以 **NVIDIA V100（Compute Capability 7.0）** 为例，逐维展开其精确硬件上限与真实对齐粒度：

| 约束维度 | 数学表达 | V100（CC 7.0）物理上限与真实硬件分配粒度 |
| :--- | :--- | :--- |
| **1. 硬件块槽位** | $B_{\text{hw\_cap}}$ | 单 SM 最多同时跟踪 **$32$ 个 Thread Block**（即使块只有 32 线程也无法超过 32 块） |
| **2. 最大 Warp 数** | $\left\lfloor \dfrac{W_{\max}}{W_{\text{blk}}} \right\rfloor$ | $W_{\max} = 64\text{ Warps/SM}$（$2{,}048$ 线程）；单块上限 $T_{\text{blk}} \le 1{,}024$（32 Warps） |
| **3. 寄存器文件** | $B_{\text{reg}}$ | 总量 $R_{\text{SM}} = 65{,}536$ 个 32-bit 寄存器（4 个 Sub-core 各 $16{,}384$）；**按 256 regs/Warp 向上对齐**：<br>$R_{\text{warp}} = \lceil 32 \cdot r_{\text{thread}} / 256 \rceil \times 256$；每 Sub-core 可容 Warp 数 $w_{\text{sub}} = \lfloor 16{,}384 / R_{\text{warp}} \rfloor$，全 SM 最大 Warp 数 $W_{\text{reg}} = 4 \cdot w_{\text{sub}}$，故 $B_{\text{reg}} = \lfloor W_{\text{reg}} / W_{\text{blk}} \rfloor$ |
| **4. 共享内存** | $\left\lfloor \dfrac{S_{\text{SM}}}{S_{\text{blk}}} \right\rfloor$ | 128 KB 统一 SRAM 可配置 Shared Carveout $S_{\text{SM}} \in \{0, 8, 16, 32, 64, 96\}\text{ KB}$；**单块按 256 字节向上对齐**：$S_{\text{blk}} = \lceil s_{\text{raw}} / 256 \rceil \times 256$ |

#### Little 定律推导：为什么访存密集核函数高度依赖 Occupancy？

结合 [Lecture 06](../lec06-perfopt2/) 的 Little 定律，我们可以精确量化 V100 隐藏不同延迟所需的最小并发 Warp 数：

1. **隐藏 FP32 计算流水线延迟**：假设 FP32 FMA 流水线延迟 $L_{\text{FMA}} = 4\text{ cycles}$，而每条 Warp 指令占用 16 个 ALU 连续 2 周期，则单个 Sub-core 仅需：
   $$W_{\text{hide,FMA}} = \left\lceil \frac{4\text{ cycles}}{2\text{ cyc/instr}} \right\rceil = \mathbf{2\text{ Warps/Sub-core}} \quad (\text{即 } 8\text{ Warps/SM},\; 12.5\%\text{ Occupancy})$$
   若单线程内还有指令级并行（ILP），所需 Warp 数更少！
2. **隐藏片外 HBM2 访存延迟**：设 HBM2 端到端延迟 $L_{\text{HBM}} \approx 400\text{ ns}$，全芯片峰值带宽 $B = 900\text{ GB/s}$，为把显存总线打满至 $100\%$，全芯片同时在途（In-Flight）字节数必须达到：
   $$Q_{\text{in-flight}} = B \times L_{\text{HBM}} = 900\text{ GB/s} \times 400 \times 10^{-9}\text{ s} = \mathbf{360\text{ KB}}$$
   均摊到 80 个 SM 上，每个 SM 必须维持 $360\text{ KB} / 80 = 4.5\text{ KB}$ 在途请求。如果每个线程仅发射 1 条 4 字节（`float`）请求而无 ILP 或向量化加载（`float4`），每个 SM 至少需要 $4{,}500 / 4 = 1{,}125$ 个活跃线程——约 **36 Warps/SM**（$56.25\%$ Occupancy）才能彻底掩盖 HBM 延迟！反之，若用 `float4`（16B/请求）或单线程展开多路独立加载（提高每线程在途字节数），就能以更低 Occupancy 同样打满显存带宽。

### 4.2 Global Memory 合并访存（32B Sector 与 128B Cache Line）

现代 NVIDIA GPU（Volta / Ampere / Hopper）的 L1/L2 缓存行大小为 **128 字节**，细分为 4 个 **32 字节扇区**（Sector），而片外 HBM 传输的最小事务粒度为 **32B Sector**。当一个 Warp 的 32 个线程同时执行 `ld.global.f32`（每人读 4B，共需 128B 有效数据）时，Load/Store 单元会将 32 个地址合并归类到所落入的 32B Sector 中：

| 访问模式（线程 $t \in [0, 31]$） | 地址公式 | 触发 32B Sector 数 | 实际搬运字节 | 有效带宽利用率 $\eta_{\text{bw}}$ |
| :--- | :--- | :---: | :---: | :---: |
| **对齐连续访问（Stride = 1）** | `base + 4 * t`（128B 对齐） | **4**（1 条完整 Cache Line） | 128 B | $128 / 128 = \mathbf{100\%}$ |
| **非对齐连续访问（偏 4B）** | `(base + 4) + 4 * t` | **5**（跨 2 条 Cache Line） | 160 B | $128 / 160 = \mathbf{80\%}$ |
| **跨步访问（Stride = 2）** | `base + 8 * t` | **8** | 256 B | $128 / 256 = \mathbf{50\%}$ |
| **大跨步 / AoS（Stride $\ge 8$）** | `base + 4 * s * t`（$s \ge 8$） | **32**（每线程独占 1 个 Sector） | 1,024 B | $128 / 1024 = \mathbf{12.5\%}$（**$8\times$ 暴跌**） |

**工程铁律**：务必将 **AoS**（结构体数组，如 `struct { float x, y, z, w; } pts[N]`）重构为 **SoA**（数组结构体，`float x[N], y[N], z[N], w[N]`），并始终让同一 Warp 内相邻的 `threadIdx.x` 映射到内存中连续相邻的元素地址。

### 4.3 Shared Memory 32-Bank 冲突的严格数论证明与 `+1` Padding

为了在单周期内同时服务一个 Warp 的 32 个线程，片上 Shared Memory 在物理上被切分为 **32 个独立存储体**（Banks），每个 Bank 宽 **4 字节**（32-bit Word），单周期内每个 Bank 仅能响应 **1 个地址**的读写请求。

对于 4 字节数组 `s[i]`（字节偏移 `4 * i`），其物理 Bank 编号由地址模 32 决定：

$$\text{Bank}(i) = \left\lfloor \frac{\text{byte\_addr}}{4} \right\rfloor \bmod 32 = i \bmod 32$$

**定理（步长 $s$ 访存的 Bank 冲突路数）**：设同一 Warp 内线程 $t \in \{0, 1, \dots, 31\}$ 各自访问互不相同的元素 `s[base + s * t]`。两个线程 $t_1, t_2$ 落入同一 Bank 当且仅当：

$$(\text{base} + s \cdot t_1) \equiv (\text{base} + s \cdot t_2) \pmod{32} \iff s \cdot (t_1 - t_2) \equiv 0 \pmod{32}$$

记 $d = \gcd(s, 32)$。两边同除以 $d$ 得到：

$$\frac{s}{d} \cdot (t_1 - t_2) \equiv 0 \pmod{\frac{32}{d}}$$

因为 $\gcd(s/d,\; 32/d) = 1$，必有 $\frac{32}{d} \mid (t_1 - t_2)$。在 $t \in [0, 31]$ 中，对于任意余数类，恰好存在 **$d$ 个不同线程**映射到同一个 Bank！于是得到 **Shared Memory Bank 冲突核心公式**：

$$\text{Conflict Ways}(s) = \gcd(s,\; 32)$$

由此立即得出四条工程推论：
1. **任意奇数步长**（$s = 1, 3, 5, \dots, 33$）：$\gcd(s, 32) = 1 \implies$ **零冲突（1-way，单周期满吞吐）**；
2. **$s = 2$**：$\gcd(2, 32) = 2 \implies$ **2-way 冲突**（吞吐减半，需 2 拍串行化）；
3. **$s \equiv 0 \pmod{32}$**（如 $32 \times 32$ 矩阵按列读，`s = 32`）：$\gcd(32, 32) = \mathbf{32} \implies$ **灾难性 32-way 冲突**（32 个线程全堵在同一 Bank，延迟放大 $32\times$）；
4. **唯一例外——硬件广播**（Broadcast）：若多个线程访问的是**同一 Bank 的同一 32-bit 字地址**（例如全部线程读取 `s[0]`），硬件单次读出后直接广播，**零冲突**。

#### `+1` Padding 消除 32×32 矩阵转置 Bank 冲突图解

将 `__shared__ float tile[32][32]` 改为 `__shared__ float tile[32][33]` 后，按列读 `tile[tx][ty]` 的线性索引变为 `tx * 33 + ty`，步长 $s = 33$，因为 $\gcd(33, 32) = 1$，每行起始 Bank 自动右移 1 位，32 个线程精准分散到全部 32 个 Bank：

```text
无 Padding: float tile[32][32]              +1 Padding: float tile[32][33]
按列读 tile[tx][0] (Stride = 32)            按列读 tile[tx][0] (Stride = 33)
Row\Col   0      1      2   ...   31        Row\Col   0      1      2   ...   31   [Pad]
Row 0:  [B00]  [B01]  [B02] ... [B31]       Row 0:  [B00]  [B01]  [B02] ... [B31]  [B00]
Row 1:  [B00]  [B01]  [B02] ... [B31]       Row 1:  [B01]  [B02]  [B03] ... [B00]  [B01]
Row 2:  [B00]  [B01]  [B02] ... [B31]       Row 2:  [B02]  [B03]  [B04] ... [B01]  [B02]
  ...     |                                   ...     |
Row 31: [B00]  [B01]  [B02] ... [B31]       Row 31: [B31]  [B00]  [B01] ... [B30]  [B31]
          ^                                           ^
  全部 32 线程撞击 B00 -> 32-way 串行化！     32 线程均匀分布 B00..B31 -> 0 冲突满速！
```

---

## 五、典型工程误区与生产级防坑清单（Pitfalls）

本节直接串联讲义 Slides 66–71 的高级调度考题与工业界最常踩的六类致命陷阱。

### 5.1 为什么硬件不能“分两批”跑完一个 256 线程的 Block？（Slide 67）

假设一个虚拟 SM 仅有 128 个线程上下文槽位，能否先把一个 256 线程的 Block 里的线程 `0–127` 跑完，再跑线程 `128–255`？**绝对不行！** 因为块内存在 `__syncthreads()` 依赖：如果先运行线程 `0–127`，它们到达 `__syncthreads()` 后会永久等待线程 `128–255` 抵达，而后者永远拿不到硬件槽位，立刻**100% 死锁**。因此 CUDA 语义强制规定：**同一个 Thread Block 内的全部线程必须同时分配寄存器与上下文、在同一个 SM 上真正并发驻留**，才能保证可运行线程必然向前推进（Forward Progress）。

### 5.2 块内条件分支中的 `__syncthreads()` 硬件挂起

```cpp
// 致命错误：仅部分线程进入 if，BAR.SYNC 硬件屏障计数器永远达不到 blockDim -> 永久 Hang！
if (threadIdx.x < 64) {
    work();
    __syncthreads();  // 64..127 号线程根本没执行到这里！
}
```

**修正原则**：`__syncthreads()` 必须位于块内所有线程都能一致到达的控制流路径上（允许放在对整块取相同值的统一条件 `if (N > 0)` 内，严禁放在依赖 `threadIdx` 的发散条件内）。

### 5.3 合法跨块原子操作 vs 致命跨块自旋等待（Slides 69–70）

Slide 69 与 Slide 70 构成了一对极具迷惑性的对比——**CUDA 从未说“线程块之间必须完全独立”，只承诺“硬件保留以任意顺序调度线程块的权利”**：

- **合法场景（Slide 69，全局直方图）**：所有线程块并发执行 `atomicAdd(&counts[A[i]], 1)`。虽然块间存在共享数据写入，但加法满足交换律与结合律，无论块按何种顺序调度结果都完全一致（原子操作仅提供互斥，不引入执行序依赖）。
  - *性能优化提示*：数十万线程同时原子加全局内存仅 10 个桶会引发严重的 L2 原子队列拥塞；生产级标准解法是**两级私有化归约**（Privatization）——每块先在片上 Shared Memory 中统计私有直方图，`__syncthreads()` 后仅做 10 次全局 `atomicAdd` 汇总。
- **致命死锁（Slide 70，跨块自旋标志位）**：
  ```cpp
  // Thread Block 0:               // Thread Block 1:
  // do work...                    while (atomicAdd(&myFlag, 0) == 0) { } // 死等 Block 0！
  atomicAdd(&myFlag, 1);           // do work...
  ```
  设想一台单 SM 仅能容纳 1 个 Block 的 GPU：若调度器先派发 Block 0，程序碰巧通过；若调度器先派发 **Block 1**，Block 1 占死唯一 SM 槽位不停空转，Block 0 永远无法上核，**必然死锁**！
  - *合法替代方案*：① 将阶段拆分为**两次连续 Kernel Launch**（利用 Kernel 边界隐式全设备屏障，微秒级开销）；② 使用 CUDA 9+ 的 **Cooperative Groups**（`cudaLaunchCooperativeKernel` + `grid.sync()`），由运行时显式校验并保证全 Grid 物理并发驻留。

### 5.4 Persistent Threads 范式与其隐患（Slide 71）

Slide 71 展示了极具黑客色彩的 **Persistent Threads**（常驻线程）编程风格：程序员根据目标 GPU 型号精确计算整卡最大可驻留块数（如 V100 上 `BLOCKS_PER_CHIP = 80 * (32*64/128)`），只启动恰好填满全芯片的块，在核函数内用 `while(1)` 循环加全局原子计数器手动领取工作，彻底绕开 GPU 硬件 Block Scheduler。

```cpp
// Slide 71 思路精炼（附关键勘误：步长领取必须用 atomicAdd，而非模循环的 atomicInc！）
__device__ int workCounter = 0;
__global__ void persistent_convolve(int N, const float* input, float* output) {
    __shared__ int startingIndex;
    __shared__ float support[THREADS_PER_BLK + 2];
    while (true) {
        if (threadIdx.x == 0)
            // 注意：Slide 71 伪代码写了 atomicInc(workCounter, THREADS_PER_BLK)，
            // 在真实 CUDA 中 atomicInc(addr, val) 语义是 (old >= val ? 0 : old + 1)，
            // 要按块跨度推进工作指针应使用 atomicAdd(&workCounter, THREADS_PER_BLK)！
            startingIndex = atomicAdd(&workCounter, THREADS_PER_BLK);
        __syncthreads();
        if (startingIndex >= N) break;
        // ... 执行当前分块的卷积计算 ...
        __syncthreads();  // 必须等待整块读完 startingIndex 和 support 后再进入下一轮覆写！
    }
}
```

**工程权衡**：Persistent Threads 允许在 GPU 上构建动态任务队列、生产者-消费者流水线与自定义负载均衡（在光线追踪和 Megakernel LLM 推理中仍有实战价值），但它**彻底破坏了机器无关性**——一旦换到 SM 数量、寄存器上限或共享内存容量不同的新一代 GPU，硬编码的 `BLOCKS_PER_CHIP` 极易触发超额占位死锁或算力浪费。

### 5.5 反直觉性能陷阱：100% Occupancy 并不总是最快！

很多工程师迷信把 Occupancy 推到 100%，甚至强行给 `nvcc` 加上 `-maxrregcount=32` 压缩单线程寄存器。这种做法往往适得其反：
- **寄存器溢出**（Register Spilling）：强行压低寄存器上限会迫使编译器把临时变量溢出到片外 Local Memory（实际走 L1/L2/HBM），访存指令和显存流量瞬间激增，性能断崖式下跌；
- **Volkov 定律与 Register Tiling**：在算力密集型算子（如矩阵乘法 GEMM）中，让每线程持有 64–128 个寄存器做大尺寸寄存器分块（提高每线程 ILP 与片上数据复用），即使 Occupancy 只有 $50\%$ 甚至 $37.5\%$，其实际 TFLOP/s 往往远超 100% Occupancy 的低复用实现。

### 5.6 别忘了核函数里的 `float` 字节数与未对齐 Halo 陷阱

回顾 2.3 节提到的 `cudaMalloc(&devInput, N + 2)` 漏乘 `sizeof(float)` 陷阱，以及编译期默认开启的双精度字面量提升：在 CUDA 设备代码中写 `result / 3.0`（忘记加 `f` 后缀写成 `3.f`）会将整条表达式静默提升为 **FP64 双精度运算**——而 V100 的 FP64 吞吐只有 FP32 的一半（消费级 GeForce GPU 上甚至暴跌至 $1/32$ 或 $1/64$）！因此单精度核函数中所有浮点常量务必严格加 `f` 后缀（`0.0f`, `3.0f`）。

---

## 六、互动调参实验与工程自测思考题

### 6.1 参数敏感性对照实验台：V100 SM 资源悬崖一览

在动手做题前，对照下表观察**仅微调一个编译或分块参数**如何在 V100 SM（CC 7.0，设 $S_{\text{SM}} = 64\text{ KB}$）上触发剧烈的 Occupancy 阶跃悬崖：

| 实验配置 | `blockDim` ($W_{\text{blk}}$) | `regs/thread` ($R_{\text{warp}}$) | `shared/block`（对齐后） | 四维上限 $(B_{\text{cap}}, B_W, B_R, B_S)$ | 活跃块数 $B_{\text{active}}$ | Occupancy | 首要瓶颈诊断 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **基准 A** | 256 (8W) | 32 (1,024) | 8 KB (8,192 B) | $(32,\; 8,\; 8,\; 8)$ | **8** | **100%** | 完美平衡 |
| **微调 B：多 1 个寄存器** | 256 (8W) | **33** (**1,280**) | 8 KB (8,192 B) | $(32,\; 8,\; \mathbf{6},\; 8)$ | **6** | **75.0%** | 256 对齐颗粒触发寄存器悬崖！ |
| **微调 C：多 1 字节共享内存** | 256 (8W) | 32 (1,024) | **8,193 B** (**8,448 B**) | $(32,\; 8,\; 8,\; \mathbf{7})$ | **7** | **87.5%** | 256 B 对齐导致丢掉整整 1 个块！ |
| **微调 D：过小块尺寸** | **32 (1W)** | 32 (1,024) | 1 KB (1,024 B) | $(\mathbf{32},\; 64,\; 64,\; 64)$ | **32** | **50.0%** | 撞上每 SM 32 块槽位硬顶！ |
| **微调 E：超大寄存器分块** | 256 (8W) | **64** (2,048) | 16 KB (16,384 B) | $(32,\; 8,\; \mathbf{4},\; 4)$ | **4** | **50.0%** | 计算密集型（GEMM）常见甜点区 |

> **动手校验提示**：特别注意实验 B——当每线程寄存器从 32 个涨到 **33 个**时，$32 \times 33 = 1{,}056$ 必须按 256 粒度向上对齐到 $1{,}280$，每 Sub-core 可容 Warp 数从 $\lfloor 16384/1024 \rfloor = 16$ 瞬间跌至 $\lfloor 16384/1280 \rfloor = 12$，全 SM 最大 Warp 从 64 暴跌至 48，多出区区 1 个局部标量变量直接吃掉 **25% Occupancy**！

---

### 6.2 高质量工程自测题（点击展开完整推导）

<details class="problem-details">
<summary>自测题 1：V100 SM 四维资源约束、双重瓶颈诊断与 Occupancy 联合调优</summary>
<div class="details-body" markdown="1">

**题目**：
在 NVIDIA V100 SM（CC 7.0：$B_{\text{hw\_cap}} = 32$，$W_{\max} = 64\text{ Warps}$，4 个 Sub-core 各 16,384 个 32-bit 寄存器且按 256 regs/Warp 对齐，已配置 Shared Memory 上限 $S_{\text{SM}} = 64\text{ KB} = 65{,}536\text{ B}$ 且按 256 B/Block 对齐）上运行某物理仿真核函数。`nvcc --ptxas-options=-v` 报告显示：`blockDim = 256`，每线程使用 $r_{\text{thread}} = 48$ 个寄存器，每块静态申请共享内存 $s_{\text{raw}} = 12{,}000\text{ B}$。

1. 分别计算四个硬件维度的最大允许驻留块数，求出最终 $B_{\text{active}}$ 与理论 Occupancy，并指出瓶颈资源。
2. 若想将理论 Occupancy 提升至 **$\ge 75\%$**，单改寄存器或单改共享内存能否生效？请给出完整的联合优化方案与精确数值阈值，并说明为何不能盲目压低 `-maxrregcount`。

**解析与推导**：

1. **四维资源上限逐项核算**：
   - 单块 Warp 数：$W_{\text{blk}} = 256 / 32 = 8\text{ Warps/block}$。
   - **维度 1（硬件块槽位）**：$B_1 = 32$。
   - **维度 2（最大 Warp 数）**：$B_2 = \lfloor 64 / 8 \rfloor = 8\text{ blocks/SM}$。
   - **维度 3（寄存器文件，含 Sub-core 分区校验）**：
     - 单 Warp 需求：$32 \times 48 = 1{,}536$，恰好为 256 的整数倍 $\implies R_{\text{warp}} = 1{,}536$；
     - 单 Sub-core 可容 Warp 数：$w_{\text{sub}} = \lfloor 16{,}384 / 1{,}536 \rfloor = 10\text{ Warps/Sub-core}$；
     - 全 SM 最大 Warp 数：$W_{\text{reg}} = 4 \times 10 = 40\text{ Warps/SM}$；
     - 允许块数：$B_3 = \lfloor 40 / 8 \rfloor = \mathbf{5\text{ blocks/SM}}$。
   - **维度 4（共享内存，256 B 对齐）**：
     - 对齐后单块共享内存：$S_{\text{blk}} = \lceil 12{,}000 / 256 \rceil \times 256 = 47 \times 256 = 12{,}032\text{ B}$；
     - 允许块数：$B_4 = \lfloor 65{,}536 / 12{,}032 \rfloor = \mathbf{5\text{ blocks/SM}}$。
   - **综合结论**：
     $$B_{\text{active}} = \min(32,\; 8,\; 5,\; 5) = \mathbf{5\text{ blocks/SM}}, \qquad \text{Occupancy} = \frac{5 \times 8}{64} = \mathbf{62.5\%}$$
     此时**寄存器与共享内存构成双重瓶颈**（Dual Bottleneck），双双锁死在 5 个块！

2. **突破至 $\ge 75\%$ Occupancy 的联合调优方案**：
   - 达成 $75\%$ Occupancy 需活跃 Warp $\ge 64 \times 0.75 = 48$，即至少 **$B_{\text{active}} = 48 / 8 = 6\text{ blocks/SM}$**。由于寄存器和共享内存同时卡在 5 块，**只优化其中任意一项都毫无效果**，必须双管齐下：
   - **突破寄存器墙**：要容纳 48 Warps（每 Sub-core 12 Warps），要求 $R_{\text{warp}} \le \lfloor 16{,}384 / 12 \rfloor = 1{,}365$；按 256 向下对齐得 $R_{\text{warp}} \le 1{,}280$，对应每线程寄存器必须压至：
     $$r_{\text{thread}} \le \frac{1{,}280}{32} = \mathbf{40\text{ regs/thread}}$$
   - **突破共享内存墙**：
     - *最优方案（零算法修改）*：利用 V100 统一 128 KB SRAM 的动态切分能力，调用 `cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared)` 将 $S_{\text{SM}}$ 调高至 **96 KB**（$98{,}304\text{ B}$），则 $B_4 = \lfloor 98{,}304 / 12{,}032 \rfloor = 8$，直接消除共享内存限制；
     - *备选方案（若锁定 64 KB）*：需将对齐后的单块共享内存压缩至 $\lfloor 65{,}536 / 6 \rfloor = 10{,}922\text{ B} \implies S_{\text{blk}} \le 10{,}752\text{ B}$。
   - **Spilling 警告**：下调至 40 regs/thread 时必须核查 `ptxas -v` 输出中的 `lmem`（Local Memory 溢出字节数）是否为 0；若出现明显寄存器溢出，Local Memory 访问将引入额外片外带宽流量，反而得不偿失。

</div>
</details>

<details class="problem-details">
<summary>自测题 2：1D 卷积 Roofline 定位、缓存效应与 Halo 分支发散量化（Slides 36–37, 54）</summary>
<div class="details-body" markdown="1">

**题目**：
在 NVIDIA V100（FP32 峰值 $12.75\text{ TFLOP/s}$，HBM2 峰值带宽 $900\text{ GB/s}$）上运行讲义中的 3 点 1D 均值卷积（`N = 1024 * 1024`，`THREADS_PER_BLK = 128`）：
1. 计算该算子的理论算术强度（FLOP/Byte）与 V100 Roofline 脊点，判断瓶颈类型并给出理论耗时下界。
2. 对比 Version 1（直接读 Global）与 Version 2（Shared Memory `support[130]`）在**无缓存理想模型**下与**真实带 L1/L2 缓存的 V100** 上的全局访存行为差异。
3. 针对 Version 2 中的 Halo 加载 `if (threadIdx.x < 2) support[128 + threadIdx.x] = input[index + 128];`，回答：(a) 每块 4 个 Warp 中有几个发生 SIMT 分支发散？(b) 该 Halo 加载触发了几个 32B 全局内存 Sector，相对主体加载增加了多少带宽开销？

**解析与推导**：

1. **Roofline 瓶颈定位与时间下界**：
   - 每个输出元素执行 2 次加法 + 1 次乘以常数倒数（`1/3.f`），计 **$3\text{ FLOPs}$**；
   - 理论最低片外显存访问为读 1 个 `float`（4 B，忽略首尾 2 个全局边界）+ 写 1 个 `float`（4 B）$= \mathbf{8\text{ Bytes/elem}}$；
   - **算术强度**：$\text{AI} = 3 / 8 = \mathbf{0.375\text{ FLOP/Byte}}$；
   - **V100 脊点**：$\text{AI}_{\text{ridge}} = \frac{12{,}750\text{ GFLOP/s}}{900\text{ GB/s}} \approx \mathbf{14.17\text{ FLOP/Byte}}$；
   - 由于 $0.375 \ll 14.17$，该核函数**极度访存受限**（Deeply Memory-Bound），理论算力上限仅 $900 \times 0.375 = 337.5\text{ GFLOP/s}$（不足峰值算力的 $2.65\%$），理想执行时间下界为：
     $$T_{\min} = \frac{1024^2 \times 8\text{ B}}{900\text{ GB/s}} = \frac{8.389\text{ MB}}{900\text{ GB/s}} \approx \mathbf{9.3\ \mu\text{s}}$$

2. **Version 1 vs Version 2：无缓存模型 vs 真实 L1/L2 缓存**：
   - **无缓存假设下**：每块 128 线程在 Version 1 发射 $3 \times 128 = 384$ 条全局 load，Version 2 仅发射 $128 + 2 = 130$ 条全局 load，全局读指令数直降 $384 / 130 \approx \mathbf{2.95\times}$。
   - **真实带 L1/L2 的 V100 上**：Version 1 相邻线程读取高度重叠的 520 B 连续内存，首次缺失后几乎全部命中片上 L1 Cache，因此两者在**片外 HBM 流量上相差无几**。但 Version 2 仍有核心工程价值：① 当模板窗口扩大（如 2D $7 \times 7$ 卷积复用 $49\times$）时，显式 Shared Memory 彻底杜绝 L1 容量颠簸与缓存行替换；② Shared Memory 绕过 L1 Tag 查找并减少了 LD/ST 单元指令发射压力。

3. **Halo 分支发散与 32B Sector 账本**：
   - **(a) 分支发散范围**：128 线程对应 4 个 Warp（`0..31`、`32..63`、`64..95`、`96..127`）。条件 `threadIdx.x < 2` 对于 **Warp 1、2、3 全员为 `false`**，这 3 个 Warp **完全不发散**直接跳过！**仅有 Warp 0** 发生发散（Lane 0–1 活跃、Lane 2–31 被掩码屏蔽，该单条加载指令有效 ALU 利用率 $2/32 = 6.25\%$）。
   - **(b) 32B Sector 开销**：主体 128 个 `float`（512 B，对齐）占 $512 / 32 = \mathbf{16}$ 个 32B Sector；Halo 2 个 `float`（8 B）紧接其后，恰好落入 **1 个** 32B Sector（单次 Halo 事务有效载荷 $8/32 = 25\%$），相对主体读流量仅增加 $1 / 16 = \mathbf{6.25\%}$，总代价极微。

</div>
</details>

<details class="problem-details">
<summary>自测题 3：2D 矩阵转置——Global 合并访存 + Shared 32-Way Bank 冲突与 `+1` Padding 完整实现</summary>
<div class="details-body" markdown="1">

**题目**：
对行主序 $4096 \times 4096$ 单精度矩阵 `A` 执行转置 `B[x][y] = A[y][x]`，采用 `dim3 block(32, 32)`。对比三种实现：
- **方案 1（Naive）**：每线程直接执行 `B[x * N + y] = A[y * N + x]`；
- **方案 2（Shared 无 Padding）**：使用 `__shared__ float tile[32][32]` 暂存后转置写出，保证全局读写均合并；
- **方案 3（Shared +1 Padding）**：改为 `__shared__ float tile[32][33]`。

1. 核算方案 1 中单个 Warp（固定 `threadIdx.y`，`threadIdx.x = 0..31`）在全局读与全局写时各自触发的 32B Sector 数和有效带宽利用率。
2. 写出方案 3 的完整 CUDA Kernel，并证明为何仅多花 128 B 共享内存就能消除 32-way Bank 冲突。

**解析与推导**：

1. **方案 1 的 Global Memory 事务核算**：
   - **读 `A[y * 4096 + x]`**：同 Warp 内 `y` 固定、`x` 连续递增 1，步长 4 B，32 个线程共读 128 B，合并为 **$4$ 个 32B Sector**，有效读带宽利用率 **$100\%$**；
   - **写 `B[x * 4096 + y]`**：同 Warp 内 `x` 递增 1，写地址跨度 $4096 \times 4 = 16{,}384\text{ B} \gg 32\text{ B}$！32 个线程落入 32 个互不相同的 Sector，裂变为 **$32$ 次独立 32B 事务**（传输 $1{,}024\text{ B}$，仅 128 B 有效），有效写带宽利用率暴跌至 $128 / 1024 = \mathbf{12.5\%}$！

2. **方案 3 完整代码与数论证明**：

```cpp
#define TILE_DIM 32

__global__ void transposeNoBankConflict(const float* __restrict__ A,
                                        float* __restrict__ B,
                                        int N) {
    // 列宽 +1 变为 33，额外代价仅 32 × 4 = 128 Bytes/block
    __shared__ float tile[TILE_DIM][TILE_DIM + 1];

    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;

    // 1. Global 合并读（相邻 threadIdx.x 步长 1 -> 100% Coalesced）
    //    Shared 按行写（步长 1 -> gcd(1,32)=1 -> 0 Bank 冲突）
    if (x < N && y < N) {
        tile[threadIdx.y][threadIdx.x] = A[y * N + x];
    }

    __syncthreads();  // 块内全员同步，确保 32×32 Tile 加载完成

    // 2. 交换块坐标，但保持 threadIdx.x 沿输出矩阵 B 的行方向连续！
    int out_x = blockIdx.y * TILE_DIM + threadIdx.x;
    int out_y = blockIdx.x * TILE_DIM + threadIdx.y;

    //    Shared 按列读 tile[threadIdx.x][threadIdx.y]：步长 s = 33 -> gcd(33,32)=1 -> 0 冲突！
    //    Global 合并写（相邻 threadIdx.x 写 B 连续地址 -> 100% Coalesced！）
    if (out_x < N && out_y < N) {
        B[out_y * N + out_x] = tile[threadIdx.x][threadIdx.y];
    }
}
```

- **对比证明**：方案 2 按列读 `tile[threadIdx.x][threadIdx.y]` 时线性索引为 `threadIdx.x * 32 + threadIdx.y`，步长 $s = 32$，$\text{Conflict Ways} = \gcd(32, 32) = \mathbf{32\text{-way}}$，单条共享加载被迫拆为 32 次串行发射；方案 3 步长变为 $s = 33$，$\gcd(33, 32) = \mathbf{1\text{-way}}$，彻底零冲突且全局读写双向 $100\%$ 合并，实测有效带宽可逼近 HBM 极限。

</div>
</details>

<details class="problem-details">
<summary>自测题 4：CUDA 并发语义边界、死锁判别与 Persistent Threads 工程审计（Slides 67–71）</summary>
<div class="details-body" markdown="1">

**题目**：
判断下列四段 CUDA 设计在**任意合法 CUDA 硬件**（包括仅有 1 个 SM、每次仅能驻留 1 个 Block 的设备）上是否保证无死锁且正确，并给出底层原理解释或工业级优化方案：
- **片段 A**：在 `blockDim = 256` 的块内，每个线程先更新共享数组，随后执行 `if (blockIdx.x % 2 == 0) __syncthreads();`；
- **片段 B**：直方图核函数中所有 Block 并发执行 `atomicAdd(&globalBins[val], 1)`（共 16 个桶，`N = 10^8`）；
- **片段 C**：Block 0 执行计算后设置 `atomicExch(&ready, 1)`，Block 1 通过 `while (atomicAdd(&ready, 0) == 0) {}` 等待 Block 0；
- **片段 D**：采用 Slide 71 的 Persistent Threads 模式，按 V100 参数硬编码 `BLOCKS_PER_CHIP = 1280`，使用 `atomicAdd(&workCounter, 128)` 领取任务，但在核函数内加入了两个 `while` 循环轮次间共享的 `__shared__ int startingIndex` 且**省略了循环末尾的 `__syncthreads()`**。

**解析与推导**：

1. **片段 A：合法且无死锁！**
   - 仔细看条件表达式：`blockIdx.x % 2 == 0` 仅依赖 `blockIdx.x`，对**同一个 Thread Block 内的全部 256 个线程取值完全一致**（Uniform Branch）！偶数块的所有 256 个线程全部进入 `__syncthreads()`，奇数块的所有 256 个线程全部跳过，不存在块内分支发散，因此硬件屏障计数器严格匹配，完全合法。
2. **片段 B：逻辑完全合法，但存在严重性能瓶颈！**
   - 满足 Slide 69 原则：原子加满足交换律与结合律，不依赖 Block 调度顺序，即使在单 SM 串行跑块的 GPU 上也 100% 正确。
   - **性能瓶颈与修复**：1 亿个线程猛砸 16 个全局内存地址会导致 L2 原子单元剧烈序列化拥塞。工业标准做法是**Shared Memory 私有化**：每块开 `__shared__ unsigned int localBins[16]` 并清零 $\rightarrow$ 块内原子累加到 `localBins` $\rightarrow$ `__syncthreads()` $\rightarrow$ 由前 16 个线程各执行 1 次 `atomicAdd(&globalBins[tid], localBins[tid])`，将全局原子竞争压低数个数量级。
3. **片段 C：致命死锁（非法 CUDA 代码）！**
   - 违反 Slide 70 铁律：CUDA 允许硬件以任意顺序调度 Block。在单 SM 仅容 1 块的 GPU 上，一旦 Block 1 先被调度，它将永久占死 SM 槽位自旋，Block 0 永远无法上核，100% 死锁。必须拆成两次 Kernel Launch，或改用 `cudaLaunchCooperativeKernel` + `grid.sync()`。
4. **片段 D：存在双重严重缺陷（数据竞争 + 跨代不可移植）！**
   - **缺陷 1（块内数据竞争 Bug）**：循环末尾若省略 `__syncthreads()`，跑得快的 Warp 0（含线程 0）会提前进入下一轮 `while(true)`，立刻通过 `atomicAdd` 覆盖 `__shared__ int startingIndex` 和 `support[]`，而同块内较慢的 Warp 3 此时可能还在读取上一轮的 `support[]` 或 `startingIndex`，触发灾难性读后写（WAR）竞争！这正是 Slide 71 代码底部必须保留第 3 个 `__syncthreads()` 的深层原因。
   - **缺陷 2（架构硬编码风险）**：`BLOCKS_PER_CHIP = 1280` 绑定了 V100 特定资源余量；若代码改动导致单块寄存器增加或换到 SM 更少的 GPU 上，部分块无法同时驻留；若 Persistent 核函数内部再混入跨块通信，便会立刻演变为死锁。

</div>
</details>
