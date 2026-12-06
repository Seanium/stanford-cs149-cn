本讲为 Stanford CS149（Fall 2025）第 7 讲 **GPU 架构与 CUDA 编程**（GPU Architecture & CUDA Programming）的完整逐页精译与技术解析。本讲从最初用于加速 3D 实时游戏的图形处理器（GPU）讲起，完整梳理其演进为通用大规模并行计算引擎（GPGPU）的历史脉络；随后系统剖析 **CUDA 编程模型**的核心抽象（线程层级、主存与设备显存分离的地址空间、块内共享内存与同步原语）；最后深入 **NVIDIA V100** 流式多处理器（SM）微架构、Warp 与 SIMT 执行机制、动态线程块硬件调度流程，以及 CUDA 并发语义的深层边界与持久化线程（Persistent Threads）模式。

## 一、课程导览与基础 GPU 架构回顾（Slides 1–3）

### Slide 01 · 课程封面：GPU 架构与 CUDA 编程

![Slide 01：Lecture 7 封面——GPU 架构与 CUDA 编程](/assets/slides/lec07/slide-01.jpg)

- **课程名称**：Parallel Computing（并行计算），Stanford CS149，Fall 2025。
- **本讲标题**：Lecture 7: GPU Architecture & CUDA Programming（第 7 讲：GPU 架构与 CUDA 编程）。

### Slide 02 · 今日议程

![Slide 02：本讲三大核心议题——GPU 演进历史、CUDA 编程与 GPU 架构详解](/assets/slides/lec07/slide-02.jpg)

本讲涵盖以下三大核心内容：

- **发展历史**（History）：最初为加速 3D 游戏而设计的图形处理器，如何演变为面向广泛应用领域的高并行计算引擎，包括：
  - 深度学习（deep learning）
  - 计算机视觉（computer vision）
  - 科学计算（scientific computing）
- **GPU 编程**：使用 **CUDA** 语言对 GPU 进行编程。
- **GPU 架构深入剖析**：对现代 GPU 的内部微架构与执行机制进行更细致的考察。

### Slide 03 · 基础 GPU 架构回顾（来自第 2 讲）

![Slide 03：第 2 讲基础 GPU 架构回顾——多核 SIMD 多线程 GPU 芯片与高带宽 DDR5 显存](/assets/slides/lec07/slide-03.jpg)

本页回顾第 2 讲中建立的基础 GPU 硬件抽象模型（图示源自 CMU 15-418/618 Spring 2016）：

- **图示结构解析**：
  - **左侧（GPU 芯片）**：展示了一颗包含 $4 \times 4 = 16$ 个对称处理核心的多核芯片。每个核心顶部为橙色的取指/译码（控制）单元，中部为 $2 \times 4 = 8$ 个黄色方块代表的 SIMD 算术执行单元阵列，下部为 4 个蓝色区块代表的多组硬件执行上下文（用于支持单核多线程并发）。
  - **右侧（Memory，片外显存）**：采用 **DDR5 DRAM**，容量为数 GB（a few GB）。
  - **双向粗箭头（显存总线）**：高端 GPU 的显存带宽可达约 **150–300 GB/s**（high end GPUs）。
- **GPU 的三大核心硬件特征**：
  - **多核芯片**（Multi-core chip）：芯片上集成大量并行的处理核心。
  - **单核内 SIMD 执行**（SIMD execution within a single core）：单个核心内部配备大量执行单元，同时执行同一条指令。
  - **单核内多线程执行**（Multi-threaded execution on a single core）：单个核心并发执行多个硬件线程，用于隐藏访存等长延迟操作。

---

## 二、图形学基础与 GPGPU 演进史（Slides 4–19）

### Slide 04 · 图形学 101 与 GPU 发展史

![Slide 04：过渡页——图形学 101 与 GPU 发展史](/assets/slides/lec07/slide-04.jpg)

本节以轻松导览的方式介绍 **图形学入门知识**（Graphics 101）与 **GPU 发展史**（GPU history, for fun），解释 GPU 硬件为何会演化出大量高吞吐、多线程 SIMD 核心的独特形态。

### Slide 05 · GPU 最初的设计目标：3D 渲染

![Slide 05：3D 渲染任务定义——从三维三角形网格输入到真实感图像输出](/assets/slides/lec07/slide-05.jpg)

GPU 最初设计的根本任务就是 **3D 渲染**（3D rendering）：

- **左侧图示（输入）**：对一个三维场景的描述（图中展示经典的犹他茶壶线框网格），包含：
  - 3D 表面几何体（例如三角形网格，triangle mesh）
  - 表面材质（surface materials）、光源（lights）、虚拟相机（camera）等参数
- **右侧图示（输出）**：该三维场景从相机视角成像得到的二维图像（右图为 Henrik Wann Jensen 渲染的真实感金属茶壶，Image credit: Henrik Wann Jensen）。
- **渲染任务的简洁定义**：计算 3D 网格中的每一个三角形，如何对输出图像中每一个像素的外观（颜色）作出贡献。

### Slide 06 · 实时 3D 渲染案例：Unreal Engine Kite Demo

![Slide 06：Epic Games 2015 年 Unreal Engine Kite Demo 实时渲染画面](/assets/slides/lec07/slide-06.jpg)

本页以 **Unreal Engine Kite Demo**（Epic Games, 2015）为例，直观展现 GPU 最初的设计使命：在实时交互帧率下渲染广阔山谷、草地、岩石、远景山脉、复杂光照与动态角色等高度逼真的 3D 游戏世界。

### Slide 07 · 实时渲染高复杂度 3D 场景

![Slide 07：Epic Nanite Demo 展示实时渲染极高几何复杂度的 3D 古代遗迹场景](/assets/slides/lec07/slide-07.jpg)

随着图形硬件算力持续跃升，以 **Epic Nanite Demo** 为代表的现代实时图形技术，已经能够实时渲染包含极高几何细节、精细雕刻纹理与复杂全局光照的电影级高复杂度 3D 场景（Render high complexity 3D scenes, in real-time）。

### Slide 08 · 3D 图形计算工作负载

![Slide 08：过渡页——3D 图形计算工作负载剖析](/assets/slides/lec07/slide-08.jpg)

接下来将上述宏大的 3D 渲染画面抽象拆解，深入剖析 **3D 图形工作负载**（The 3D graphics workload）背后的计算本质。

### Slide 09 · 实时图形图元与几何实体

![Slide 09：实时图形图元与实体——空间顶点与由顶点组成的三角形网格](/assets/slides/lec07/slide-09.jpg)

在实时图形学中，物体表面统一表示为 **3D 三角形网格**（Represent surfaces as 3D triangle meshes）：

- **左图**：犹他茶壶由成百上千个微小三角形拼接而成的三维网格表面。
- **中图——顶点**（Vertices）：三维空间中的离散坐标点（图中标出 4 个空间点 1、2、3、4）。
- **右图——图元**（Primitives）：由顶点连接构成的基本几何单元，例如三角形（triangles）、点（points）和线段（lines）；图中由这 4 个顶点构成两个共边三角形。

### Slide 10 · 一页概括 3D 图形工作负载

![Slide 10：一页概括 3D 图形工作负载的两大核心步骤](/assets/slides/lec07/slide-10.jpg)

整个 3D 实时图形渲染的核心计算工作负载可以用两句话概括：

- 给定一个三维三角形，根据虚拟相机（virtual camera）的位置，确定该三角形投影在屏幕上的位置。
- 对于该三角形所覆盖的所有输出图像像素，逐一计算物体表面在该像素处的颜色。

### Slide 11 · 物体表面在某一点的外观由什么决定？

![Slide 11：Matusik et al. SIGGRAPH 2003 采集的 100 种真实世界材质球外观](/assets/slides/lec07/slide-11.jpg)

**问题**：物体表面在空间某一点究竟呈现什么外观（What does the surface look like at a point?）？

- 右图（源自 Matusik et al. SIGGRAPH 2003）展示了 $10 \times 10 = 100$ 种真实世界的实测材质球，涵盖漫反射塑料、抛光镀铬金属、哑光石材、丝绒、半透明材料与多彩漆面等。
- 不同材质与光线的交互规律千差万别，无法用单一的固定硬件公式描述，这直接催生了可编程着色器的需求。

### Slide 12 · 现实世界中极度多样的材质与光照

![Slide 12：现实世界多样材质与光照渲染效果——皮肤、大理石、镀铬金属、闪粉漆面与丝绸织物](/assets/slides/lec07/slide-12.jpg)

本页以五幅典型渲染图进一步说明现实世界中材质与光照的极大丰富性（Great diversity of materials and lights in the world!）：

- **上排左**：人体嘴唇与皮肤的细腻光泽及次表面散射效果；
- **上排中**：强侧光照射下大理石雕像的明暗过渡与半透明感；
- **上排右**：镜面镀铬金属茶壶对周围环境的高精度反射；
- **下排左**：带有微观金属闪粉颗粒（局部放大图清晰可见）的红色高跟鞋漆面材质；
- **下排右**：覆盖在圆桌上带有复杂金色暗纹与垂坠褶皱的紫色丝绸桌布。

正因视觉外观算法无穷无尽，现代 GPU 必须允许程序员编写自定义的着色程序来计算每个像素的表面颜色。

### Slide 13 · 着色器程序示例

![Slide 13：GLSL 片段着色器程序示例与二维纹理坐标贴图示意](/assets/slides/lec07/slide-13.jpg)

本页展示了一个 **OpenGL 着色语言**（OpenGL shading language, GLSL）编写的**片段着色器程序**（fragment shader program），用于定义片段处理阶段的行为，并在三角形所覆盖的**每一个片段**（即每一个被覆盖像素）上执行一次：

```glsl
uniform sampler2D myTexture;   // 只读全局变量（read-only global variables）
uniform float3 lightDir;

varying vec3 norm;             // 随像素变化的输入：可视为着色器函数的形参
varying vec2 uv;               // （Inputs whose value changes per pixel）

void myShader()                // “着色器”函数：被调用以计算当前像素颜色
{
    vec3 kd = texture2D(myTexture, uv);
    kd *= clamp(dot(lightDir, norm), 0.0, 1.0);
    return vec4(kd, 1.0);      // 逐像素输出：该像素处的 RGBA 表面颜色
}
```

- **右侧图示**：`myTexture` 是一张二维**纹理贴图**（texture map），以横轴 $u$ 和纵轴 $v$ 作为采样坐标。
- **代码核心标注**：
  - `uniform` 声明的 `myTexture` 与 `lightDir` 为**只读全局变量**，对所有像素保持一致；
  - `varying` 声明的 `norm`（表面法线）与 `uv`（纹理坐标）为**逐像素变化的输入**，相当于着色器函数的输入参数；
  - `myShader()` 函数体先按 `(u, v)` 从纹理贴图中采样基础漫反射颜色 `kd`，再乘以光源方向 `lightDir` 与表面法线 `norm` 的点积并截断到 $[0.0, 1.0]$，最后返回该像素的 RGBA 表面颜色 `vec4(kd, 1.0)`。
- **页底脚注**：本段代码的 GLSL 语法与细节对 CS149 并非重点（Syntax/details of this code not important to CS149）；**真正关键的洞察在于：着色器本质上是一个作用在输入数据流上的纯函数**（a shader is a pure function invoked on a stream of inputs）。

### Slide 14 · 着色渲染结果

![Slide 14：逐像素执行 myShader 后的 3D 角色与网格地形着色结果](/assets/slides/lec07/slide-14.jpg)

本页展示对三维角色模型及其脚下起伏地面执行 `myShader()` 后的最终渲染输出图像：

- 图像中每个被表面覆盖的像素，都保存着该像素调用 `myShader()` 算出的颜色结果（图中清晰可见网格纹理贴图被映射到曲面表面，并呈现出由 `dot(lightDir, norm)` 计算出的明暗漫反射光照）。
- 若某一像素同时被多个三维表面覆盖，最终图像只保留**距离相机最近的表面**所对应的着色器输出结果（深度测试 / Z-buffer 遮挡消隐）。

### Slide 15 · 为什么 GPU 拥有大量高吞吐核心？

![Slide 15：高吞吐多核 SIMD 多线程 GPU 架构配合约 1 TB/s DDR6 显存高效执行着色器](/assets/slides/lec07/slide-15.jpg)

**核心问题**：为什么 GPU 内部设计了如此众多的高吞吐计算核心（Why do GPUs have many high-throughput cores?）？

- **直接答案**：大量支持 **SIMD** 与**硬件多线程**的核心，能够以极高效率并行执行数以百万计相互独立的着色器程序实例（Many SIMD, multi-threaded cores provide efficient execution of shader programs）。
- **与 Slide 03 的架构演进对比**：右侧显存已从早期 DDR5（数 GB、150–300 GB/s）演进为现代高端 GPU 的 **DDR6 DRAM**，容量达到**数十 GB**（10s of GB），片外显存带宽跃升至约 **1 TB/s**（~1 TB/sec）。

### Slide 16 · 2001–2003 年间的关键洞察

![Slide 16：2001 至 2003 年的关键观察与 Intel CPU 性能趋势曲线图](/assets/slides/lec07/slide-16.jpg)

2001–2003 年前后，计算机体系结构与图形学研究者做出了一个改变计算历史的关键观察：

- **左侧核心洞察**：
  - GPU 是一种**极其高速**的处理器，擅长在庞大数据集合（顶点流、片段流与像素流）上并行执行完全相同的计算（着色器程序）。
  - “等等！这听起来非常像**数据并行**（data-parallelism）！我想起 90 年代那些昂贵稀有的超级计算机上就有数据并行。”
  - 而且 GPU 每年都在持续提速，因为在 GPU 架构中，**更多的晶体管可以直接转化为更高的并行度**（more transistors = more parallelism）。
- **右侧趋势图（Intel CPU Trends，1970–2010）**：
  - 数据来源：Intel、Wikipedia、K. Olukotun，纵轴为对数刻度（$0$ 至 $10{,}000{,}000$），横轴为年份（1970–2010），标注了 386、Pentium、Pentium 4、Dual-Core Itanium 2 等里程碑处理器。
  - **绿色曲线（Transistors, 千个）**：晶体管数量依然沿摩尔定律呈指数飙升；
  - **深蓝曲线（Clock Speed, MHz）**、**浅蓝三角（Power, W）** 与 **紫色曲线（Perf/Clock, ILP）**：在 2003–2005 年左右受限于功耗墙与指令级并行瓶颈，集体趋于平缓停滞。这一鲜明反差正是 GPU 凭并行算力强势崛起的时代背景。

### Slide 17 · 早期 GPU 科学计算的“巧妙黑客手段”

![Slide 17：用两个覆盖全屏的三角形在 GPU 上对 512x512 数组执行数据并行计算的早期技巧](/assets/slides/lec07/slide-17.jpg)

在 GPU 还没有通用计算接口的年代，科学家如何把图形芯片当作并行计算器来用？本页展示了一个经典的“**Hack**”手法：

- **需求**：假设你想对一个 $512 \times 512$ 数组的每一个元素运行同一个计算函数。
- **实现步骤**：
  1. 将图形管线的输出图像分辨率设置为与数组尺寸一致（$512 \times 512$）。
  2. 构造 4 个屏幕顶点 $v_0 = (0, 0)$、$v_1 = (512, 0)$、$v_2 = (512, 512)$、$v_3 = (0, 512)$，沿对角线 $v_3\text{–}v_1$ 拆分成**两个恰好铺满整个屏幕的直角三角形**（如右图所示）并提交渲染。
  3. 光栅化后会为每个像素触发一次片段着色器计算（每个像素一次着色器计算 = 对输出数组每个元素做一次计算）。
- **效果**：通过这种“借壳渲染”的技巧，开发者得以像使用数据并行编程系统一样驱动 GPU——片段着色器函数被直接映射（map）到了 $512 \times 512$ 的元素集合上。

### Slide 18 · 2002–2003 年的“GPGPU”浪潮

![Slide 18：2002 至 2003 年 GPGPU 早期代表性应用——耦合映射格仿真、稀疏矩阵求解与光线追踪](/assets/slides/lec07/slide-18.jpg)

**GPGPU** 即 **GPU 通用计算**（general purpose computation on GPUs）。2002–2003 年间涌现了一批极具影响力的先驱工作，本页展示了三项代表性成果：

- **左上图**：**耦合映射格仿真**（Coupled Map Lattice Simulation, `[Harris 02]`）——在 GPU 上完成流体与反应扩散等三维格点物理仿真。
- **右上图**：**稀疏矩阵求解器**（Sparse Matrix Solvers, `[Bolz 03]`）——利用 GPU 并行求解大规模稀疏线性方程组（图中展示四帧连续演化的流体涡旋求解结果）。
- **下方组图**：**可编程图形硬件上的光线追踪**（Ray Tracing on Programmable Graphics Hardware, `[Purcell 02]`）——突破传统光栅化限制，将光线追踪算法映射至片段着色器执行（图中展示斯坦福兔子在不同阴影、反射与全局光照条件下的四幅渲染效果）。

### Slide 19 · Brook 流编程语言（2004）

![Slide 19：斯坦福图形实验室 2004 年提出的 Brook 流编程语言与示例代码](/assets/slides/lec07/slide-19.jpg)

为了让科学计算开发者摆脱“画两个全屏三角形、手写图形 API”的痛苦，斯坦福大学图形学实验室推出了 **Brook 流编程语言**（`[Buck 2004]`）：

- **项目背景**：斯坦福图形学实验室（Stanford graphics lab）的研究项目。
- **核心理念**：将 GPU 硬件抽象为通用的**数据并行处理器**（data-parallel processor）。
- **Brook 代码示例**：

```c
kernel void scale(float amount, float a<>, out float b<>)
{
    b = amount * a;
}

float scale_amount;
float input_stream<1000>;    // 流声明（stream declaration）
float output_stream<1000>;   // 流声明（stream declaration）

// 省略流元素的初始化过程...

// 将核函数映射（map）到流上执行
scale(scale_amount, input_stream, output_stream);
```

- **编译机制**：Brook 编译器会自动将通用的流程序（stream program）翻译为当时 GPU 唯一能理解的图形渲染命令（例如 `drawTriangles`）和一组图形着色器程序，从而在旧式图形 GPU 上无缝运行。

---

## 三、GPU 计算模式与 CUDA 编程模型（Slides 20–39）

### Slide 20 · GPU 计算模式

![Slide 20：过渡页——GPU 计算模式](/assets/slides/lec07/slide-20.jpg)

随着 GPGPU 需求爆发，GPU 硬件接口迎来了从“纯图形管线”到“**GPU 计算模式**（GPU compute mode）”的根本性转折。

### Slide 21 · 回顾：如何在 CPU 上运行代码

![Slide 21：回顾多核 CPU 上操作系统加载并执行程序的流程](/assets/slides/lec07/slide-21.jpg)

在对比 GPU 之前，先回顾用户如何在多核 CPU（右图展示了双核 CPU，每个核心包含橙色 Fetch/Decode、黄色 ALU Execute 与蓝色 Execution Context）上运行一段程序：

- 操作系统（OS）将程序指令文本加载到内存中；
- 操作系统选择一个可用的 CPU 执行上下文（execution context）；
- 操作系统中断处理器，准备执行上下文（设置寄存器内容、程序计数器 PC 等状态）；
- 启动运行（Go!）；
- 处理器开始在该执行上下文维护的环境中逐条取指并执行指令。

### Slide 22 · 2007 年以前如何在 GPU 上运行代码

![Slide 22：2007 年以前 GPU 的唯一硬件接口——固定顺序图形渲染管线](/assets/slides/lec07/slide-22.jpg)

在 2007 年之前，假设用户想用 GPU 绘制一幅图像，必须严格按照以下图形管线流程操作：

- 应用程序（通过图形驱动）向 GPU 提供着色器程序二进制代码；
- 应用程序配置图形管线状态参数（例如输出图像分辨率）；
- 应用程序向 GPU 提交一份顶点缓冲区（buffer of vertices）；
- 应用程序向 GPU 发送“绘制”命令：`drawPrimitives(vertex_buffer)`。
- **右侧图形管线流程**：`Input vertex buffer`（输入顶点缓冲区）→ `Vertex Generation`（顶点生成）→ `Vertex Processing`（顶点处理）→ `Primitive Generation`（图元装配）→ `Fragment Generation ("Rasterization")`（片段生成 / 光栅化）→ **`Fragment Processing`**（片段处理，黄色高亮，即着色器运行阶段）→ `Pixel Operations`（像素操作）→ `Output image buffer (pixels)`（输出图像像素缓冲区）。各阶段之间均通过中间队列缓冲区衔接。
- **关键局限**（红色强调）：**这是当时访问 GPU 硬件的唯一接口；GPU 硬件只能执行图形管线计算**（GPU hardware *could only* execute graphics pipeline computations）。

### Slide 23 · NVIDIA Tesla 架构（2007）：首次引入计算模式接口

![Slide 23：2007 年 NVIDIA Tesla 架构首次引入非图形专用的计算模式硬件接口](/assets/slides/lec07/slide-23.jpg)

2007 年发布的 **NVIDIA Tesla 架构**带来了历史性突破——首次为 GPU 硬件提供了独立于图形管线的通用“**计算模式**”（compute mode）接口：

- **非图形程序在 GPU 可编程核心上的执行流程**（右图展示 GPU 上整齐排列的 $3 \times 4 = 12$ 个通用可编程计算核心，每个核心包含取指/译码、ALU 与执行上下文，彻底绕开光栅化等图形固定管线）：
  - 应用程序可以直接在 GPU 显存中分配缓冲区，并在主机与显存缓冲区之间拷贝数据；
  - 应用程序（通过图形驱动）只需向 GPU 提供单个**核函数**（kernel）程序二进制文件；
  - 应用程序通知 GPU 以 **SPMD**（单程序多数据）方式并行启动该核函数（即“运行该核函数的 $N$ 个实例”）：`launch(myKernel, N)`。
- **耐人寻味的对比**（红色强调）：有趣的是，相比复杂的图形绘制指令 `drawPrimitives()`，计算模式的 `launch(myKernel, N)` 反而是**简单得多**的硬件操作！

### Slide 24 · CUDA 编程语言

![Slide 24：CUDA 编程语言的诞生背景与低抽象距离设计哲学](/assets/slides/lec07/slide-24.jpg)

- **诞生时间**：2007 年随 NVIDIA Tesla 架构同步推出。
- **语言定位**：一种**类 C**（C-like）编程语言，专门用于编写借助计算模式硬件接口在 GPU 上运行的并行程序。
- **抽象层级**：相对偏**底层**（Relatively low-level）——CUDA 的编程抽象与现代 GPU 的硬件能力及性能特征高度贴合，其核心设计目标就是保持**低抽象距离**（maintain low abstraction distance）。

### Slide 25 · 后续讲解计划与核心思考题

![Slide 25：本讲后续三阶段路线图与贯穿全程的四大编程模型对比思考题](/assets/slides/lec07/slide-25.jpg)

接下来本讲按三个阶段推进：

1. **CUDA 编程抽象**（CUDA programming abstractions）
2. **CUDA 在现代 GPU 上的实现机制**（CUDA implementation on modern GPUs）
3. **GPU 硬件架构的更多细节**（More detail on GPU architecture）

**贯穿本讲的思考题**（Things to consider throughout this lecture）：

- CUDA 是一种数据并行编程模型吗？
- CUDA 是共享地址空间模型的实例吗？
- 还是消息传递模型的实例？
- 你能否将它与 ISPC 的程序实例（instances）和任务（tasks）做类比？与 `pthreads` 相比又如何？

### Slide 26 · 术语澄清：谨慎理解“CUDA 线程”

![Slide 26：重要术语澄清——CUDA 线程在抽象上类似 pthread 但底层实现截然不同](/assets/slides/lec07/slide-26.jpg)

本页再次重申并行计算课程中的重要原则——**严格区分编程抽象与硬件实现**：

- 接下来将使用 CUDA 官方术语来描述其编程抽象。
- 尤其需要警惕 **CUDA 线程**（CUDA thread）一词：在抽象层面上，一个 CUDA 线程与一个 `pthread` 相似，两者都代表一条**逻辑控制流**（logical thread of control）；但 CUDA 线程的底层**实现方式截然不同**。
- 本讲后半部分将详细揭示这些底层实现差异。

### Slide 27 · CUDA 程序的并发线程层级结构

![Slide 27：CUDA 二维线程网格与线程块层级图示及主机端启动代码](/assets/slides/lec07/slide-27.jpg)

CUDA 程序由分层的并发线程组织而成（CUDA programs consist of a hierarchy of concurrent threads）：

- **多维线程编号**：线程 ID 最高支持 **3 维**（本页以 2D 矩阵加法为例）；对于天然具有多维结构的问题（如图像、矩阵、三维体数据），多维线程 ID 非常直观方便。
- **左侧层级图示**：
  - 绿色外框代表一个 **Grid**（线程网格），由 $3 \times 2 = 6$ 个黄色的 **Block**（线程块）组成，坐标从 `Block (0, 0)` 到 `Block (2, 1)`。
  - 将 `Block (1, 1)` 局部放大后可见其内部包含 $4 \times 3 = 12$ 个橙色方块，每个方块代表一条独立的 **Thread**（线程），块内坐标从 `Thread (0, 0)` 到 `Thread (3, 2)`。
- **右侧代码（运行在 CPU 主机端的常规应用线程）**：

```cuda
const int Nx = 12;
const int Ny = 6;

dim3 threadsPerBlock(4, 3);
dim3 numBlocks(Nx/threadsPerBlock.x, Ny/threadsPerBlock.y);

// 假设 A、B、C 已分配为 Nx x Ny 的 float 数组

// 本次调用将启动 72 条 CUDA 线程：
// 共 6 个线程块，每个线程块包含 12 条线程
matrixAdd<<<numBlocks, threadsPerBlock>>>(A, B, C);
```

### Slide 28 · CUDA 基础语法

![Slide 28：CUDA 基础语法——主机端串行启动与设备端核函数 SPMD 执行](/assets/slides/lec07/slide-28.jpg)

本页将主机代码与设备核函数代码并列对照，展示完整的 CUDA 基础语法结构：

- **主机端代码**（Host code，右上）：作为普通 C/C++ 应用的一部分在 CPU 上**串行执行**。
- **批量线程启动**（`matrixAdd<<<numBlocks, threadsPerBlock>>>(A, B, C);`）：批量启动大量 CUDA 线程，即“**启动一个由 CUDA 线程块构成的网格**（launch a grid of CUDA thread blocks）”；从概念抽象上看，该调用在所有线程终止后返回（注：实际异步运行时需配合同步，此处从教学语义模型阐述）。

```cuda
// 运行在 CPU（“主机”）上的常规应用线程
const int Nx = 12;
const int Ny = 6;

dim3 threadsPerBlock(4, 3);
dim3 numBlocks(Nx/threadsPerBlock.x, Ny/threadsPerBlock.y);

// 假设 A、B、C 已分配为 Nx x Ny 的 float 数组
// 本次调用将启动 72 条 CUDA 线程：6 个线程块，每块 12 条线程
matrixAdd<<<numBlocks, threadsPerBlock>>>(A, B, C);
```

- **设备端核函数的 SPMD 执行**（右下）：
  - `__global__` 修饰符标识这是一个运行在 GPU 上的 **CUDA 核函数**（device kernel function）。
  - 每条线程根据自己在块内的位置（`threadIdx`）、线程块尺寸（`blockDim`）以及所在块在网格中的位置（`blockIdx`），计算出全局网格坐标 `(i, j)`：

```cuda
// 核函数定义（运行在 GPU 上）
__global__ void matrixAdd(float A[Ny][Nx],
                          float B[Ny][Nx],
                          float C[Ny][Nx])
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    C[j][i] = A[j][i] + B[j][i];
}
```

### Slide 29 · 主机代码与设备代码的清晰分离

![Slide 29：CUDA 通过修饰符静态划分主机代码与设备代码](/assets/slides/lec07/slide-29.jpg)

在 CUDA 中，程序执行划分为主机代码与设备代码的工作是由程序员在**编译期静态完成**的（performed statically by the programmer）：

- **主机端代码**（左侧，在 CPU 上串行执行）：

```cuda
const int Nx = 12;
const int Ny = 6;

dim3 threadsPerBlock(4, 3);
dim3 numBlocks(Nx/threadsPerBlock.x, Ny/threadsPerBlock.y);

// 假设 A、B、C 已分配为 Nx x Ny 的 float 数组
// 本次调用将执行 72 条线程：6 个块，每块 12 条线程
matrixAddDoubleB<<<numBlocks, threadsPerBlock>>>(A, B, C);
```

- **设备端代码**（右侧，在 GPU 上以 SPMD 方式执行）：
  - `__device__` 修饰符定义只能由 GPU 设备端代码调用的普通设备辅助函数（如 `doubleValue`）；
  - `__global__` 修饰符定义由主机端启动的核函数入口（如 `matrixAddDoubleB`）。

```cuda
__device__ float doubleValue(float x)
{
    return 2 * x;
}

// 核函数定义
__global__ void matrixAddDoubleB(float A[Ny][Nx],
                                 float B[Ny][Nx],
                                 float C[Ny][Nx])
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    C[j][i] = A[j][i] + doubleValue(B[j][i]);
}
```

### Slide 30 · 显式指定 SPMD 线程数量与越界保护

![Slide 30：CUDA 中线程数量由程序显式指定而非由数据规模自动推导，需配合向上取整与越界检查](/assets/slides/lec07/slide-30.jpg)

本页强调 CUDA 与图形着色器编程的一个关键区别：

- **线程数由程序显式指定**：核函数调用的实例数**并非**由输入数据集合的大小自动决定——不像图形着色器编程中那样隐式表达为 `map(kernel, collection)`。
- **非整除尺寸的处理方法**：当矩阵尺寸 `Nx = 11`、`Ny = 5` 不是 `threadsPerBlock(4, 3)` 的整数倍时：
  1. **主机端向上取整计算块数**：采用整数向上取整公式 `(Nx + threadsPerBlock.x - 1) / threadsPerBlock.x`，结果仍启动 $3 \times 2 = 6$ 个线程块、共 $72$ 条线程（超过实际的 $11 \times 5 = 55$ 个数组元素）。
  2. **设备端加入边界守卫**：在核函数内通过 `if (i < Nx && j < Ny)` 防止多余的 $17$ 条边界线程越界访问数组内存。

```cuda
// 主机端代码
const int Nx = 11; // 不是 threadsPerBlock.x 的整数倍
const int Ny = 5;  // 不是 threadsPerBlock.y 的整数倍

dim3 threadsPerBlock(4, 3);
dim3 numBlocks((Nx + threadsPerBlock.x - 1) / threadsPerBlock.x,
               (Ny + threadsPerBlock.y - 1) / threadsPerBlock.y);

// 假设 A、B、C 已分配为 Nx x Ny 的 float 数组
// 本次调用仍将执行 72 条线程（6 个块，每块 12 条线程）
matrixAdd<<<numBlocks, threadsPerBlock>>>(A, B, C);
```

```cuda
// CUDA 核函数定义
__global__ void matrixAdd(float A[Ny][Nx],
                          float B[Ny][Nx],
                          float C[Ny][Nx])
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    // 防止数组越界访问（guard against out of bounds array access）
    if (i < Nx && j < Ny)
        C[j][i] = A[j][i] + B[j][i];
}
```

### Slide 31 · CUDA 执行模型

![Slide 31：CUDA 异构执行模型——主机端 CPU 串行执行与设备端 GPU SPMD 执行](/assets/slides/lec07/slide-31.jpg)

本页以极简双框图呈现 CUDA 的异构执行模型（CUDA execution model）：

- **左侧——主机**（Host）：负责串行执行（serial execution），底层硬件实现为 **CPU**。
- **右侧——CUDA 设备**（CUDA device）：负责 SPMD 并行执行（SPMD execution），底层硬件实现为 **GPU**。

### Slide 32 · CUDA 内存模型：分离的主机与设备地址空间

![Slide 32：CUDA 内存模型——主机内存地址空间与设备全局内存地址空间相互独立](/assets/slides/lec07/slide-32.jpg)

在执行模型的基础上，本页展示 CUDA 的顶层内存模型：

- **主机与设备拥有彼此独立的地址空间**（Distinct host and device address spaces）：
  - **主机侧（CPU）**：拥有**主机内存地址空间**（Host memory address space）。
  - **设备侧（GPU）**：拥有**设备“全局”内存地址空间**（Device "global" memory address space）。
- 两者之间以一条互联通道（例如 PCIe 总线）相连，不能像统一共享内存那样直接解引用对方空间的指针。

### Slide 33 · 跨地址空间的数据搬运原语：`cudaMemcpy`

![Slide 33：使用 cudaMalloc 与 cudaMemcpy 在主机和设备地址空间之间显式搬运数据](/assets/slides/lec07/slide-33.jpg)

由于主机与设备地址空间相互隔离，必须使用 `memcpy` 原语显式搬运数据（Move data between address spaces）：

```cuda
float* A = new float[N];        // 在主机内存中分配缓冲区

// 在主机地址空间中填充指针 A 指向的数据
for (int i = 0; i < N; i++)
    A[i] = (float)i;

int bytes = sizeof(float) * N;
float* deviceA;                 // 在设备地址空间中分配缓冲区
cudaMalloc(&deviceA, bytes);

// 将主机数据拷贝至设备显存，填充 deviceA
cudaMemcpy(deviceA, A, bytes, cudaMemcpyHostToDevice);

// 注意：在此处直接访问 deviceA[i] 是非法操作！
// 无法从主机端直接读写 deviceA 的内容，因为 deviceA 不是指向主机地址空间的指针
```

- **课堂思考**（右侧图下方的提问）：`cudaMemcpy` 让你联想到了之前学过的什么并行编程模型？（What does `cudaMemcpy` remind you of?）
  - **启示**：显式在不同地址空间之间收发数据块，这正是**消息传递模型**（Message Passing，如 MPI 的 `send`/`recv`）的典型特征！

### Slide 34 · CUDA 设备端三级内存模型

![Slide 34：CUDA 设备内部三种不同局部性作用域的地址空间——线程私有、块内共享与设备全局内存](/assets/slides/lec07/slide-34.jpg)

深入 GPU 设备内部，核函数可见**三种截然不同的地址空间**（Three distinct types of address spaces visible to kernels）：

1. **逐线程私有内存**（Per-thread private memory）：仅可由单个线程自身读写（Readable/writable by thread）。
2. **逐块共享内存**（Per-block shared memory）：可由同一线程块内的所有线程共同读写（Readable/writable by all threads in block）；图中多条双向箭头均指向 `Block (0, 0)` 内部的不同线程。
3. **设备全局内存**（Device global memory）：可由整个网格中的所有线程共同读写（Readable/writable by all threads）；图中双向箭头连接整个 `Grid 0` 与右侧巨大的全局内存块。

**架构级设计洞察**：

- 不同的地址空间直接刻画了程序中不同粒度的**数据局部性区域**（regions of locality）。
- 正如随后将看到的，这种显式暴露局部性的设计对 GPU 高效实现 CUDA 具有极其深远的影响——例如，如果你**事先就知道**某一组线程会高频访问同一批共享变量，你会如何将它们调度到硬件核心上？答案正是把整个线程块绑定到同一个 SM 上，并使用超高速片上 SRAM 承载共享内存。

### Slide 35 · CUDA 实战案例：一维卷积（1D Convolution）

![Slide 35：1D 三点均值卷积的数据依赖关系示意图](/assets/slides/lec07/slide-35.jpg)

本页引入一个贯穿后半讲的经典算子——**一维 3 点均值卷积**（1D convolution）：

$$\text{output}[i] = \frac{\text{input}[i] + \text{input}[i+1] + \text{input}[i+2]}{3.0}$$

- **图示数据流**：上方为长度为 $10$ 的输入数组 `input[0..9]`，下方为长度为 $8$ 的输出数组 `output[0..7]`。
- 图中箭头展示了前两个输出的依赖关系：`output[0]` 读取 `input[0..2]`，`output[1]` 读取 `input[1..3]`。可以清晰看到相邻输出元素对输入数组存在高度重叠的**邻域复用**（例如 `input[1]` 和 `input[2]` 被多个相邻输出共同读取）。

### Slide 36 · CUDA 实现一维卷积（版本 1：直接访存）

![Slide 36：1D 卷积 CUDA 版本 1——每条线程直接从全局内存读取 3 个输入并写出 1 个输出](/assets/slides/lec07/slide-36.jpg)

**版本 1 策略**：每个输出元素分配一条 CUDA 线程（One thread per output element），直接从设备全局内存读取数据。

- **上方阵列图**：输入数组共 $N + 2$ 个元素（`input[0]` 至 `input[N+1]`），输出数组共 $N$ 个元素（`output[0]` 至 `output[N-1]`）。第一个线程块负责 `output[0..127]`（需要读取 `input[0..129]`），最后一个线程块负责 `output[N-128..N-1]`（需要读取 `input[N-128..N+1]`）。
- **CUDA 核函数**：

```cuda
#define THREADS_PER_BLK 128

__global__ void convolve(int N, float* input, float* output) {
    int index = blockIdx.x * blockDim.x + threadIdx.x; // 线程局部变量

    // 每条线程计算一个输出元素的结果
    float result = 0.0f; // 线程局部变量
    for (int i = 0; i < 3; i++)
        result += input[index + i];

    // 每条线程将结果写回全局内存
    output[index] = result / 3.f;
}
```

- **主机端代码**：

```cuda
int N = 1024 * 1024;
cudaMalloc(&devInput, sizeof(float) * (N + 2)); // 在设备显存中分配输入数组
cudaMalloc(&devOutput, sizeof(float) * N);      // 在设备显存中分配输出数组

// 在此处正确初始化 devInput 的内容 ...

convolve<<<N/THREADS_PER_BLK, THREADS_PER_BLK>>>(N, devInput, devOutput);
```

- **性能隐患**：每个线程块包含 $128$ 条线程，每条线程执行 $3$ 次全局内存读取，整块共计发起 $3 \times 128 = 384$ 次全局内存加载指令，存在大量冗余读取。

### Slide 37 · CUDA 实现一维卷积（版本 2：使用块内共享内存暂存）

![Slide 37：1D 卷积 CUDA 版本 2——使用 __shared__ 共享内存与 __syncthreads 屏障将全局加载从 384 次降至 130 次](/assets/slides/lec07/slide-37.jpg)

**版本 2 策略**：仍保持每条线程负责一个输出元素，但先将整个线程块所需的输入数据协同搬运（stage）到**块内共享内存**（per-block shared memory）中复用：

```cuda
#define THREADS_PER_BLK 128

__global__ void convolve(int N, float* input, float* output) {
    __shared__ float support[THREADS_PER_BLK + 2];     // 逐块分配的共享内存数组
    int index = blockIdx.x * blockDim.x + threadIdx.x; // 线程局部变量

    // 1. 块内所有线程协作，将本块的支撑区域从全局内存加载到共享内存
    //    （总共只需 130 条全局加载指令，而非原来的 3 * 128 = 384 条）
    support[threadIdx.x] = input[index];
    if (threadIdx.x < 2) {
        support[THREADS_PER_BLK + threadIdx.x] = input[index + THREADS_PER_BLK];
    }

    // 2. 块内路障同步（等待块内所有线程完成加载）
    __syncthreads();

    // 3. 每条线程从高速共享内存读取并计算一个输出元素
    float result = 0.0f; // 线程局部变量
    for (int i = 0; i < 3; i++)
        result += support[threadIdx.x + i];

    // 4. 将最终结果写回全局内存
    output[index] = result / 3.f;
}
```

- **主机端代码**（与版本 1 相同，启动 `N / 128` 个线程块，每块 `128` 条线程）：

```cuda
int N = 1024 * 1024;
cudaMalloc(&devInput, sizeof(float) * (N + 2)); // 在设备显存中分配输入数组
cudaMalloc(&devOutput, sizeof(float) * N);      // 在设备显存中分配输出数组

// 在此处正确初始化 devInput 的内容 ...

convolve<<<N/THREADS_PER_BLK, THREADS_PER_BLK>>>(N, devInput, devOutput);
```

- **关键收益**：每个线程块仅需发起 $128 + 2 = 130$ 次全局内存读取指令，取代原先的 $3 \times 128 = 384$ 次全局内存读取，全局访存流量下降近 $3\times$；其中前两条线程（`threadIdx.x < 2`）额外负责搬运块尾部的 2 个边界光晕（halo）元素。

### Slide 38 · CUDA 同步原语

![Slide 38：CUDA 三类核心同步机制——块内屏障、原子操作与主机设备隐式屏障](/assets/slides/lec07/slide-38.jpg)

CUDA 提供以下三类主要同步机制（CUDA synchronization constructs）：

- **`__syncthreads()`**：
  - **路障（Barrier）**：等待当前线程块内的**所有线程**都到达该同步点后，再统一放行继续执行。
- **原子操作**（Atomic operations）：
  - 例如：`float atomicAdd(float* addr, float amount)`。
  - CUDA 同时支持对**设备全局内存地址**以及**块内共享内存地址**执行原子操作。
- **主机/设备同步**（Host/device synchronization）：
  - 核函数返回（执行结束）时，在概念上等价于跨越整个网格所有线程的一次**隐式全局屏障**（Implicit barrier across all threads at return of kernel）。

### Slide 39 · 小结：CUDA 编程抽象体系

![Slide 39：CUDA 编程抽象小结——线程层级、分布式地址空间、块内屏障与原子操作](/assets/slides/lec07/slide-39.jpg)

本页系统总结 CUDA 语言的四大核心抽象：

- **执行抽象：线程层级**（thread hierarchy）
  - 批量启动大量线程（原注：这种表述略显粗略，稍后会做精确澄清）。
  - **两级层级结构**：线程被分组组织为线程块（thread blocks），线程块构成网格（grid）。
- **分布式地址空间**（Distributed address space）
  - 提供内置 `memcpy` 原语，用于在主机与设备地址空间之间显式拷贝数据。
  - 设备端内部细分三种地址空间：逐线程私有（per thread）、逐块共享（per block, "shared"）和全程序全局（per program, "global"）。
- **块内屏障同步原语**：面向同一线程块内线程的 `__syncthreads()`。
- **原子操作原语**：面向共享内存变量与全局内存变量的补充同步手段。

---

## 四、CUDA 执行语义与硬件映射基础（Slides 40–44）

### Slide 40 · CUDA 语义追问：启动百万线程意味着什么？

![Slide 40：对比 pthread_create 与启动超百万 CUDA 线程的资源分配问题](/assets/slides/lec07/slide-40.jpg)

本页以前述 1D 卷积代码为例（$N = 1024 \times 1024 = 2^{20}$，`THREADS_PER_BLK = 128`），提出了一个触及 GPU 本质的核心问题（注：本页及后续示意代码中 `cudaMalloc(&devInput, N+2)` 为板书简写，实际需乘以 `sizeof(float)`）：

- 调用 `convolve<<<N/THREADS_PER_BLK, THREADS_PER_BLK>>>(N, devInput, devOutput)` 会启动超过 **100 万条 CUDA 线程**（确切为 $1{,}048{,}576$ 条线程，即 $8{,}192$ 个线程块，over 8K thread blocks）。
- **对比传统 CPU 线程**（`pthread_create()` 或 `std::thread()`）：
  - 每次创建操作系统线程时，系统必须为该线程真实分配线程状态：
    - 为该线程分配独立的栈空间（stack space）；
    - 分配线程控制块（TCB），以便操作系统对其进行调度。
- **灵魂拷问**（红色高亮）：
  - 运行这段 CUDA 程序时，GPU 真的会一次性同时创建 **100 万份**局部变量与逐线程栈空间实例吗？
  - 真的会同时分配 **8K 份**共享内存数组 `support` 吗？
  - 答案显然是否定的！GPU 并没有为全部 8K 个线程块同时分配物理资源。

### Slide 41 · 任务分配与跨代硬件可移植性

![Slide 41：CUDA 程序不含核心数概念，可不加修改地运行在 16 核高端 GPU 与 6 核中端 GPU 上](/assets/slides/lec07/slide-41.jpg)

本页并排对比了两颗规模不同的 GPU：

- **左侧**：高端 GPU（High-end GPU），拥有 **16 个核心**（$4 \times 4$ 布局）。
- **右侧**：中端 GPU（Mid-range GPU），拥有 **6 个核心**（$2 \times 3$ 布局）。
- **核心设计目标**：我们希望同一份 CUDA 程序**无需任何修改**，即可无缝运行在这些核心数量各异的 GPU 上（并随核心数自动扩展性能）。
- **关键观察**：回顾前面展示的所有 CUDA 程序，代码中完全没有 `num_cores`（核心数）的概念——CUDA 的线程网格启动在精神上非常类似于数据并行模型中的 `forall` 循环：程序员只需声明有多少逻辑工作单元，而把工作到物理核心的映射交给系统完成。

### Slide 42 · CUDA 编译产物与静态资源需求描述

![Slide 42：编译后的 CUDA 设备二进制文件包含指令文本与每个线程块的精确硬件资源需求](/assets/slides/lec07/slide-42.jpg)

GPU 硬件之所以能够智能调度海量的线程块，得益于编译器在编译期精确统计好了资源账单。一份编译后的 **CUDA 设备二进制文件**（compiled CUDA device binary）包含两部分核心信息：

- **程序文本**（Program text）：设备端的机器指令序列。
- **所需硬件资源信息**（Information about required resources）：
  - 每个线程块包含 **128 条线程**（128 threads per block）；
  - 每条线程需要 **$B$ 字节的局部数据**（$B$ bytes of local data per thread，主要对应寄存器占用）；
  - 每个线程块需要 $128 + 2 = 130$ 个 `float`，即 **$520$ 字节的共享内存空间**（520 bytes of shared space per thread block）。

（注：本页核函数末行简化写为 `output[index] = result;`，主机端启动 8K 个线程块 `launch 8K thread blocks`。）

### Slide 43 · CUDA 线程块硬件动态分配架构

![Slide 43：GPU 专用硬件线程块调度器依据资源需求将 8K 个线程块动态映射到各计算核心](/assets/slides/lec07/slide-43.jpg)

本页全景展示了 CUDA 线程块从主机发射到 GPU 各核心的硬件调度机制：

- **顶部队列**：本次核函数启动所指定的 **8K 个 `convolve` 线程块组成的网格**（Grid of 8K `convolve` thread blocks）。每个线程块的资源需求已随编译后的核函数二进制文件一起给出：
  - $128$ 条线程；
  - $520$ 字节共享内存；
  - $(128 \times B)$ 字节局部内存（寄存器/局部存储）。
- **左侧硬件数据通路**：
  1. 主机下发核函数启动命令：`launch(blockDim, convolve)`；
  2. 命令送入 GPU 内部的一块**专用硬件单元**（Special HW in GPU）——**线程块调度器**（Thread block scheduler）；
  3. 调度器将线程块分发给下方多个计算核心，每个核心内部都配有高速的**片上共享内存**（Shared mem is fast on-chip memory）；
  4. 所有核心底部共同连接至片外的**设备全局内存**（Device global memory, DRAM）。
- **CUDA 的核心前提假设**：
  - **线程块的执行顺序可以是任意的**，块与块之间不存在执行顺序依赖（Major CUDA assumption: thread block execution can be carried out in any order — no dependencies between blocks）。
  - 基于这一假设，GPU 硬件实现可以采用满足资源约束的**动态调度策略**（dynamic scheduling policy that respects resource requirements），将线程块（即“工作单元”）实时映射到有空闲资源的核心上执行。

### Slide 44 · 又一个通用并行设计模式的体现：工作线程池

![Slide 44：并行计算通用设计模式——问题分解为子任务并动态分配给固定规模的工作线程池](/assets/slides/lec07/slide-44.jpg)

GPU 的线程块调度机制，本质上是我们在并行计算课程中反复遇到的通用设计模式——**工作线程池**（a pool of worker "threads"）：

- **图示流程**：`Problem to solve`（待解问题）$\xrightarrow{\text{Decomposition（分解）}}$ `Sub-problems (aka "tasks", "work")`（长度各异的子问题/任务/工作单元）$\xrightarrow{\text{Assignment（分配）}}$ 固定数量的 `Worker Threads`（工作线程）。
- **课程中的其他同类实例**：
  - **ISPC 的任务启动实现**（ISPC's implementation of launching tasks）：为 CPU 上的每个超线程创建一个 `pthread`，这些工作线程在程序整个生命周期内保持常驻并持续领任务。
  - **Web 服务器中的线程池**（Thread pool in a web server）：线程数量取决于 CPU 核心数，而非当前挂起的网络请求数；工作线程在 Web 服务器启动时预先创建，静候请求到来后动态领取处理。
- 在 GPU 中，每个物理核心上有限的硬件执行槽位就是“硬件工作线程池”，而 8K 个 CUDA 线程块则是等待被领取的“子任务”。

---

## 五、NVIDIA Volta V100 微架构与 SIMT 执行机制（Slides 45–54）

### Slide 45 · NVIDIA V100 SM 子核微架构

![Slide 45：NVIDIA V100 SM 单个子核内部微架构——Warp 选择器、多种 SIMD 功能单元与寄存器堆](/assets/slides/lec07/slide-45.jpg)

本页正式切入真实旗舰 GPU——**NVIDIA Volta V100** 的微架构细节，首先剖析单个 **SM 子核**（SM "sub-core"）的内部组成：

- **顶部控制逻辑**：**Warp 选择器**（Warp Selector）与**取指/译码单元**（Fetch/Decode）。
- **中部算术与访存执行单元阵列**（右侧图中按列整齐排布，每列 8 行）：
  - **黄色双框方块（2 列 $\times$ 8 行 = 16 个）**：**SIMD FP32 功能单元**，16 个单元共享同一控制逻辑，每时钟周期执行 $16$ 次单精度浮点乘加（`16 x MUL-ADD per clock *`）。
  - **浅橙色方块（2 列 $\times$ 8 行 = 16 个）**：**SIMD INT 功能单元**，16 个单元共享同一控制逻辑，每时钟周期执行 $16$ 次整数乘/加（`16 x MUL/ADD per clock *`）。
  - **紫红色方块（1 列 $\times$ 8 行 = 8 个）**：**SIMD FP64 功能单元**，8 个单元共享同一控制逻辑，每时钟周期执行 $8$ 次双精度浮点乘加（`8 x MUL/ADD per clock **`）。
  - **深红色宽矩形**：**张量核心单元**（Tensor core unit），专用于深度学习矩阵乘加运算。
  - **绿色方块**：**加载/存储单元**（Load/store unit），负责内存读写地址计算与访存指令发射。
- **底部蓝色网格**：大规模片上**寄存器堆**（Register File），横向按 32 列（编号 `0, 1, 2, ..., 30, 31`）组织，纵向按多组 `R0, R1, R2, ...` 分段排列。
- **页底速率脚注**：
  - `*`：每 **2 个时钟周期**完成一条 32 宽（32-wide）SIMD 运算（因为 16 个功能单元处理 32 个线程需分两拍完成）；
  - `**`：每 **4 个时钟周期**完成一条 32 宽（32-wide）SIMD 运算（因为 8 个 FP64 单元处理 32 个线程需分四拍完成）。

### Slide 46 · V100 SM 子核寄存器堆中的逐线程标量寄存器

![Slide 46：V100 SM 子核寄存器堆中单条 CUDA 线程私有标量寄存器的竖列排布](/assets/slides/lec07/slide-46.jpg)

本页用两条红色指示线精准定位子核底部寄存器堆的存储布局：

- 蓝色寄存器网格的每一**竖列**（在某一个分段内，例如第 `0` 列的 `R0, R1, R2, ...`）保存着**一条 CUDA 线程的私有标量寄存器**（Scalar registers for one CUDA thread: `R0, R1, etc...`）。
- 另一条竖列（例如第 `2` 列的 `R0, R1, R2, ...`）则保存着**另一条 CUDA 线程的私有标量寄存器**。
- 纵向堆叠的不同分段依次承载更多线程的寄存器上下文（图中标出线程编号 `0..31`、`32..63`、`64..95`、`96..127` 等）。由于所有活跃线程的寄存器都常驻片上寄存器堆，线程切换几乎是**零开销**的。

### Slide 47 · 线程束（Warp）的概念与映射规则

![Slide 47：V100 SM 子核中的 Warp 定义——每 32 条线程组成一个 Warp，单子核最多交错调度 16 个 Warp](/assets/slides/lec07/slide-47.jpg)

本页在寄存器堆上用红色大框圈出了完整的一整行分段（覆盖列 `0` 至列 `31`），引出 NVIDIA GPU 最核心的硬件调度单位——**线程束**（Warp）：

- **红色标注**：同一个“**Warp**”中 32 条线程的标量寄存器集合（Scalar registers for 32 threads in the same "warp"）。
- **Warp 的核心定义与规则**：
  - 线程块中每 **32 条连续线程**组成一个 **Warp**（A group of 32 threads in thread block is called a warp）。
  - 在一个线程块内，线程 `0–31` 归入同一个 Warp，线程 `32–63` 归入下一个 Warp，依此类推。
  - 因此，一个包含 **256 条 CUDA 线程**的线程块会被映射为 $256 / 32 = 8$ 个 Warp。
  - V100 的每个 SM 子核最多可以同时调度并交错执行 **16 个 Warp**（图中该子核承载了 `Warp 0`、`Warp 4`、……、`Warp 60`，共 16 个 Warp）。

### Slide 48 · Warp 的 SIMT 执行与分支发散

![Slide 48：NVIDIA SIMT 执行机制、分支发散性能惩罚及与 ISPC Gang 的本质对比](/assets/slides/lec07/slide-48.jpg)

本页深入阐述 Warp 的 **SIMT** 执行机制，并将其与课程前面学过的 ISPC Gang 进行精准辨析：

- **SIMT 执行条件**：**如果**一个 Warp 内的 32 条线程当前执行的是**同一条指令**（if they share the same instruction），硬件就会以 **SIMD 方式**同步执行它们。
  - NVIDIA 将这种机制称为 **SIMT**（Single Instruction, Multiple CUDA Thread，单指令多线程）。
  - 如果这 32 条 CUDA 线程执行的不是同一条指令（例如因 `if/else` 条件分支走向不同路径），就会发生**分支发散**（divergent execution），导致硬件掩码屏蔽部分通道并串行化各分支路径，从而造成性能下降。
  - 这种映射在性能行为上非常类似于 ISPC 在一个 **gang** 中运行程序实例的方式（`*`）。
- **重要抽象边界**：**Warp 并非 CUDA 编程模型本身的一部分**，但它是现代 NVIDIA GPU 上实现 CUDA 时至关重要的底层硬件细节（理解 Warp 是写出高性能 CUDA 代码的前提）。
- **页底脚注（`*`）——SIMT 与 ISPC SIMD 的本质区别**：GPU 硬件是在**运行时动态检测** 32 条彼此独立的 CUDA 线程是否共享同一条指令，若共享则用 SIMD 硬件同时执行全部 32 条线程；CUDA 程序**并没有**像 ISPC gang 那样在编译期就被静态编译成显式 SIMD 向量指令。

### Slide 49 · Warp 内指令流的流水线执行时序

![Slide 49：Warp 指令流在 V100 子核 16 宽 FP32 与 INT32 单元上的时钟周期交错执行时序图](/assets/slides/lec07/slide-49.jpg)

本页通过一段 3 条相互独立的指令流，精确演示一个 32 线程 Warp 在 V100 子核上的逐周期流水线执行过程：

- **Warp 内所有 CUDA 线程共同执行的指令流**（本例中各条指令彼此无数据依赖）：

```text
00  fp32  mul r0 r1 r2
01  int32 add r3 r4 r5
02  fp32  mul r6 r7 r8
...
```

- **逐时钟周期执行时序图**（横轴为 `Time (clocks)`）：

| 指令 | Cycle 0 | Cycle 1 | Cycle 2 | Cycle 3 | Cycle 4 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `00 fp32 mul` | `Fetch` | `fp32`（前 16 线程） | `fp32`（后 16 线程） | — | — |
| `01 int32 add` | — | `Fetch` | `int32`（前 16 线程） | `int32`（后 16 线程） | — |
| `02 fp32 mul` | — | — | `Fetch` | `fp32`（前 16 线程） | `fp32`（后 16 线程） |

- **时序关键解读**：
  - 切记，是**整个 Warp 的全部 32 条 CUDA 线程**在运行这条指令流，因此每条指令都要由 Warp 内的全部 32 条线程执行完毕。
  - 由于每个 V100 子核拥有 **16 个**同类型 ALU（16 个 FP32 单元、16 个 INT32 单元），因此为整个 32 线程 Warp 执行完一条指令需要 **2 个时钟周期**。
  - 因为子核内 FP32 单元与 INT32 单元是物理独立的，指令 `01`（`int32`）在 Cycle 2 可以与指令 `00`（`fp32`）的后半拍完全重叠并发执行，指令 `02`（`fp32`）紧接着在 Cycle 3 接管空闲下来的 FP32 单元，实现极高的指令吞吐。

### Slide 50 · 完整的 NVIDIA V100 GPU SM 单元架构

![Slide 50：完整的单个 NVIDIA V100 SM 流式多处理器微架构——4 个子核、256 KB 寄存器堆与 128 KB 共享内存/L1 缓存](/assets/slides/lec07/slide-50.jpg)

将 4 个完全相同的子核并排组合，再加上底部统一片上存储，便构成了一颗完整的 **NVIDIA V100 流式多处理器**（Streaming Multi-processor, SM）：

- **4 个对称子核**：每个子核各自配有独立的 Warp Selector、Fetch/Decode、16 个 FP32 单元、16 个 INT 单元、8 个 FP64 单元、Tensor Core 单元、Load/Store 单元以及 **64 KB 寄存器堆**。
  - 4 个子核以交错编号方式管理最多 64 个 Warp：子核 0 负责 `Warp 0, 4, ..., 60`；子核 1 负责 `Warp 1, 5, ..., 61`；子核 2 负责 `Warp 2, 6, ..., 62`；子核 3 负责 `Warp 3, 7, ..., 63`。
- **SM 级寄存器总量**：$4 \times 64\text{ KB} = 256\text{ KB}$ 寄存器（256 KB registers in total per SM），动态切分给 SM 上最多 **64 个活跃 Warp**（即最多 $64 \times 32 = 2{,}048$ 条并发 CUDA 线程）。
- **SM 级共享片上存储**：底部蓝色长条为所有 4 个子核共享的 **128 KB 统一存储**，可在**共享内存**（Shared memory）与 **L1 缓存**（L1 cache storage）之间灵活配置。
- **底部图例重申**：黄色双框 = 16 个 SIMD FP32 单元（每 2 周期一条 32 宽操作 `*`）；浅橙 = 16 个 SIMD INT 单元（每 2 周期一条 32 宽操作 `*`）；紫红 = 8 个 SIMD FP64 单元（每 4 周期一条 32 宽操作 `**`）；深红 = Tensor Core 单元；绿色 = Load/Store 单元。

### Slide 51 · 在 V100 SM 上运行一个 `convolve` 线程块

![Slide 51：128 线程的 convolve 线程块在 V100 SM 上的资源占用——跨 4 个子核占用 4 个 Warp 与 520 字节共享内存](/assets/slides/lec07/slide-51.jpg)

本页将前面的 1D 卷积核函数（`THREADS_PER_BLK = 128`）实际放到一颗 V100 SM 上执行，直观呈现硬件资源的占用情况：

- **线程块的 Warp 映射**：一个 `convolve` 线程块由 **4 个 Warp** 执行（$4\text{ warps} \times 32\text{ threads/warp} = 128$ 条 CUDA 线程）。如图左侧红框高亮所示，这 4 个 Warp 均匀分布在 SM 的 4 个子核中（`Warp 0`、`Warp 1`、`Warp 2`、`Warp 3`），同时该线程块在底部 128 KB 共享内存中占据一块 **520 字节**的 `support` 区域（右下红框标注）。
- **SM 核心在每个时钟周期的操作**：
  - 每个子核从自己分区所管理的最多 16 个 Warp 中，**挑选一个就绪可运行的 Warp**（selects one runnable warp）。
  - 每个子核为该 Warp 中的 CUDA 线程执行下一条指令（视分支发散情况，该指令可能作用于 Warp 内的全部线程或部分活跃子集）。
- **右侧对照代码**：

```cuda
#define THREADS_PER_BLK 128

__global__ void convolve(int N, float* input, float* output)
{
    __shared__ float support[THREADS_PER_BLK + 2];
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    support[threadIdx.x] = input[index];
    if (threadIdx.x < 2) {
        support[THREADS_PER_BLK + threadIdx.x] = input[index + THREADS_PER_BLK];
    }

    __syncthreads();

    float result = 0.0f; // 线程局部变量
    for (int i = 0; i < 3; i++)
        result += support[threadIdx.x + i];

    output[index] = result;
}
```

- **硬件细节点评**：可以看到，仅运行 1 个 `convolve` 线程块远远填不满一颗 V100 SM（只用了 4/64 个 Warp 和 520 B / 128 KB 共享内存），因此硬件调度器会在同一颗 SM 上并发驻留多个线程块以充分填满算力并隐藏延迟。

### Slide 52 · NVIDIA V100 完整芯片布局（80 个 SM）

![Slide 52：完整 NVIDIA V100 GPU 芯片架构——80 个 SM、6 MB L2 缓存与 900 GB/s 16 GB HBM 显存](/assets/slides/lec07/slide-52.jpg)

将视距拉远至整颗 **NVIDIA V100 GPU** 芯片，呈现令人震撼的片上规模：

- **计算阵列**：片上整齐排布了 $8 \times 10 = 80$ 个完全相同的 **SM 核心**。
- **片上二级缓存**：所有 80 个 SM 共享一块 **6 MB L2 缓存**（L2 Cache）。
- **片外高带宽显存**：通过超宽的 **4096-bit 显存位宽接口**（4096 bit interface），以 **900 GB/s** 的惊人带宽连接至 **16 GB HBM**（高带宽显存，GPU memory）。

### Slide 53 · 小结：NVIDIA V100 GPU 的硬件规模与算力参数

![Slide 53：NVIDIA V100 GPU 核心几何参数、12.7 TFLOPs 单精度峰值算力与 163,840 并发线程数汇总](/assets/slides/lec07/slide-53.jpg)

本页定量汇总 V100 GPU 的全芯片几何参数与峰值吞吐指标：

| 硬件维度 | 规格参数与推导公式 |
| :--- | :--- |
| 核心主频 | $1.245\text{ GHz}$ |
| SM 核心数 | $80\text{ SM cores / chip}$ |
| FP32 乘加 ALU 总数 | $80 \times 4 \times 16 = 5{,}120\text{ 个 FP32 mul-add ALUs}$ |
| FP32 理论峰值算力 | $5{,}120 \times 2\text{ FLOPs/cycle} \times 1.245\text{ GHz} \approx 12.7\text{ TFLOP/s}^*$ |
| 全芯片最大交错 Warp 数 | $80 \times 64 = 5{,}120\text{ 个 interleaved warps / chip}$ |
| 全芯片最大并发 CUDA 线程数 | $5{,}120 \times 32 = 163{,}840\text{ CUDA threads / chip}$ |
| 片上 L2 缓存 | $6\text{ MB}$ |
| 片外显存容量与带宽 | $16\text{ GB}$ HBM，$900\text{ GB/s}$ |

- **页底脚注（`*`）**：一次乘加运算（mul-add, FMA）按 **2 次浮点运算**（2 FLOPs）计算。

### Slide 54 · 重温 GPU“SIMT”（单指令多线程）的硬件本质

![Slide 54：GPU SIMT 硬件执行机制示意图——8 条标量指令流与线程 6 分支发散导致的 ALU 6 掩码屏蔽](/assets/slides/lec07/slide-54.jpg)

本页以一个 8 宽向量 ALU 核心为例，再次巩固 **GPU SIMT**（single instruction, multiple thread）的底层工作原理：

- **左侧 8 条标量指令流**（`Instr stream 0` 至 `Instr stream 7`）：
  - 现代许多 GPU 执行的硬件线程，其指令流中**仅包含标量指令**（only *scalar instructions*，如 `ld r0, addr[r1]`、`mul r1, r0, r0`、`add r2, r0, r0`、`st addr[r2], r0`）。
  - 当前时刻，线程 `0, 1, 2, 3, 4, 5, 7` 的程序计数器（PC）都指向相同的橙色高亮指令 `mul r1, r0, r0`。
  - 唯有 `Instr stream 6` 的 PC 指向了另一条指令 `add r4, r1, r2`，红箭头明确标注为**分支发散执行**（divergent execution）。
- **右侧硬件核心结构**：上方连接 `Memory` 与 `Data Cache`，核心内部包含 `instruction selection`（指令选择）、`Fetch/Decode`（取指/译码）、8 个黄色 `ALU` 组成的 `8-wide vector ALU`，以及底部 `Execution Context 0` 至 `Execution Context 7`。
- **硬件动态打包与掩码机制**：
  - GPU 核心动态检测不同硬件线程是否正在执行同一条指令，并利用 SIMD ALU 实现最多达到 SIMD 宽度的多线程同步执行。
  - 在本图场景中，由于线程 6 执行的指令与其他 7 条硬件线程不同，执行 `mul` 指令时 **ALU 6** 将被“**掩码屏蔽**”（masked off），处于空闲状态；待该指令执行完后，再单独为线程 6 执行其发散分支。

---

## 六、CUDA 核函数在 GPU 上的动态调度演练（Slides 55–65）

### Slide 55 · 在 GPU 上运行一个 CUDA 程序

![Slide 55：过渡页——在 GPU 上运行 CUDA 程序的逐步动态调度演练](/assets/slides/lec07/slide-55.jpg)

下面通过一个精细的逐步动画演练，追踪 `convolve` 核函数启动后，GPU 硬件工作调度器如何实时分配与回收核心资源（Running a CUDA program on a GPU）。

### Slide 56 · 演练设定：在虚构的双核 GPU 上运行 `convolve` 核函数

![Slide 56：演练环境设定——convolve 线程块资源需求与虚构双核 GPU 的硬件容量](/assets/slides/lec07/slide-56.jpg)

- **`convolve` 核函数的单块资源需求**：
  - 每个线程块必须执行 **128 条 CUDA 线程**；
  - 每个线程块需要分配 $130 \times \text{sizeof(float)} = 520$ 字节的共享内存。
- **启动规模**：假设数组规模 $N$ 非常大，主机端核函数启动语句会生成数以千计的线程块：

```cuda
#define THREADS_PER_BLK 128
convolve<<<N/THREADS_PER_BLK, THREADS_PER_BLK>>>(N, input_array, output_array);
```

- **虚构的双核 GPU 硬件参数**（注：为了便于演示，这里虚构的核心比前面讲过的 V100 SM“小得多”——执行单元更少、支持活跃 Warp 更少、共享内存更小）：
  - 顶部为 **GPU 工作调度器**（GPU Work Scheduler）；
  - 下方为 **Core 0** 与 **Core 1** 两个对称核心，每个核心包含：
    - `Fetch/Decode` 控制单元与 $2 \times 16 = 32$ 个黄色 SIMD ALU；
    - **执行上下文存储**：最多容纳 **384 条 CUDA 线程**（即 12 个 Warp）；
    - **共享内存存储**（"Shared" memory storage）：总容量为 **1.5 KB**（即 $1{,}536$ 字节）。

### Slide 57 · Step 1：主机向 GPU 下发核函数执行命令

![Slide 57：Step 1——主机向 GPU 工作调度器发送 convolve 核函数执行命令，共 1000 个线程块](/assets/slides/lec07/slide-57.jpg)

- **Step 1**：主机向 CUDA 设备（GPU）发送一条命令（“执行此核函数”）：
  - `EXECUTE: convolve`
  - `ARGS: N, input_array, output_array`
  - `NUM_BLOCKS: 1000`
- 此时 Core 0 与 Core 1 的执行上下文存储（384 线程）和共享内存存储（1.5 KB）均处于完全空闲状态，等待调度器分派任务。

### Slide 58 · Step 2：调度器将 Block 0 映射到 Core 0

![Slide 58：Step 2——调度器将 Block 0 分配到 Core 0，预留上下文 0-127 与 520 字节共享内存](/assets/slides/lec07/slide-58.jpg)

- **Step 2**：GPU 工作调度器将 **Block 0** 映射到 **Core 0**（图中以深红色高亮新分配的资源）：
  - **Core 0 执行上下文**：预留 `Block 0 (contexts 0-127)`，占用 $128 / 384$ 个线程槽位；
  - **Core 0 共享内存**：预留 `Block 0: support (520 bytes)`；
  - **调度器内部计数器更新**：`NEXT = 1`，`TOTAL = 1000`。

### Slide 59 · Step 3（a）：调度器交错映射 Block 1 到 Core 1

![Slide 59：Step 3 续——调度器以交错方式将 Block 1 映射到 Core 1](/assets/slides/lec07/slide-59.jpg)

- **Step 3（继续映射）**：调度器以轮询交错映射（interleaved mapping）的方式，将 **Block 1** 映射到 **Core 1**（深红色高亮）：
  - **Core 0**：继续运行 `Block 0`（上下文 `0-127`，共享内存 `520 bytes @ 0x0`）；
  - **Core 1**：新分配 `Block 1`（上下文 `0-127`，共享内存 `520 bytes @ 0x0`）；
  - **调度器计数器更新**：`NEXT = 2`，`TOTAL = 1000`。

### Slide 60 · Step 3（b）：调度器将 Block 2 映射到 Core 0

![Slide 60：Step 3 续——调度器将 Block 2 映射到 Core 0，占用上下文 128-255 与第二块共享内存](/assets/slides/lec07/slide-60.jpg)

- **Step 3（继续映射）**：Core 0 仍有充足剩余资源，调度器将 **Block 2** 映射到 **Core 0**（深红色高亮）：
  - **Core 0**：同时驻留 `Block 0`（上下文 `0-127`，`520 bytes @ 0x0`）和 `Block 2`（上下文 `128-255`，`520 bytes 0x520`）；
  - **Core 1**：继续驻留 `Block 1`（上下文 `0-127`，`520 bytes @ 0x0`）；
  - **调度器计数器更新**：`NEXT = 3`，`TOTAL = 1000`。

### Slide 61 · Step 3（c）：Block 3 映射到 Core 1，共享内存成为驻留瓶颈

![Slide 61：Step 3 完成初始填满——Block 3 映射到 Core 1，因 3x520 字节大于 1.5 KB 共享内存，每核最多仅容 2 个线程块](/assets/slides/lec07/slide-61.jpg)

- **Step 3（初始饱和）**：调度器将 **Block 3** 映射到 **Core 1**（深红色高亮），此时两颗核心均达到并发上限：
  - **Core 0**：驻留 `Block 0` 与 `Block 2`（已用 256/384 线程上下文，已用 $1{,}040$ 字节共享内存）；
  - **Core 1**：驻留 `Block 1` 与 `Block 3`（已用 256/384 线程上下文，已用 $1{,}040$ 字节共享内存）；
  - **调度器计数器更新**：`NEXT = 4`，`TOTAL = 1000`。
- **关键资源瓶颈分析**：为什么每颗核心明明还剩 $128$ 个空闲线程上下文槽位（$384 - 256 = 128$），却**放不下第 3 个线程块**？
  - 因为共享内存总容量仅为 $1.5\text{ KB}$（$1{,}536\text{ bytes}$），而 3 个线程块需要 $3 \times 520 = 1{,}560\text{ bytes} > 1.5\text{ KB}$！
  - 这直观揭示了 GPU 编程中著名的**占用率受限**（occupancy limit）现象：寄存器、线程上下文与共享内存三者中的**最短板**决定了单 SM 能同时驻留的线程块上限。

### Slide 62 · Step 4：Core 0 上的 Block 0 执行完毕并释放资源

![Slide 62：Step 4——Core 0 上的 Block 0 执行完成，释放上下文 0-127 与首段 520 字节共享内存](/assets/slides/lec07/slide-62.jpg)

- **Step 4**：Core 0 上的 **Block 0 执行完成**（completes on core 0）：
  - Block 0 占用的 `contexts 0-127` 与共享内存 `520 bytes @ 0x0` 随即被完整释放回收；
  - Core 0 上目前仅剩 `Block 2`（上下文 `128-255`，`520 bytes 0x520`）仍在运行；
  - Core 1 上的 `Block 1` 与 `Block 3` 继续运行；
  - 调度器计数器保持 `NEXT = 4`，`TOTAL = 1000`。

### Slide 63 · Step 5：调度器将 Block 4 动态补位到 Core 0

![Slide 63：Step 5——调度器将 Block 4 调度至 Core 0 刚空出的上下文 0-127 与共享内存槽位](/assets/slides/lec07/slide-63.jpg)

- **Step 5**：调度器检测到 Core 0 有足够空闲资源，立即将 **Block 4** 调度到 **Core 0**（深红色高亮）：
  - **Core 0**：`Block 4` 接管刚释放的 `contexts 0-127` 与共享内存 `520 bytes @ 0x0`，与正在运行的 `Block 2` 并发执行；
  - **Core 1**：`Block 1` 与 `Block 3` 继续运行；
  - **调度器计数器更新**：`NEXT = 5`，`TOTAL = 1000`。

### Slide 64 · Step 6：Core 0 上的 Block 2 执行完毕并释放资源

![Slide 64：Step 6——Core 0 上的 Block 2 执行完成，释放上下文 128-255 与第二段共享内存](/assets/slides/lec07/slide-64.jpg)

- **Step 6**：Core 0 上的 **Block 2 执行完成**（completes on core 0）：
  - Block 2 占用的 `contexts 128-255` 与共享内存 `520 bytes 0x520` 释放回收；
  - Core 0 上目前仅剩 `Block 4`（上下文 `0-127`，`520 bytes @ 0x0`）在运行；
  - Core 1 上的 `Block 1` 与 `Block 3` 依然在运行（说明不同核心上的线程块完成速度不必同步一致）；
  - 调度器计数器保持 `NEXT = 5`，`TOTAL = 1000`。

### Slide 65 · Step 7：调度器将 Block 5 补位到 Core 0

![Slide 65：Step 7——调度器将 Block 5 调度至 Core 0 的上下文 128-255，展现动态负载均衡](/assets/slides/lec07/slide-65.jpg)

- **Step 7**：调度器将 **Block 5** 调度到 **Core 0**（深红色高亮）：
  - **Core 0**：`Block 5` 占用刚空出的 `contexts 128-255` 与共享内存 `520 bytes 0x520`，与 `Block 4` 并发运行；
  - **Core 1**：`Block 1` 与 `Block 3` 仍在运行；
  - **调度器计数器更新**：`NEXT = 6`，`TOTAL = 1000`。
- **演练启示**：硬件动态调度器就像一台高效率的流水线发牌机——哪颗核心先干完活、腾出足够资源，就立刻补发下一个线程块，天然实现跨核心的**动态负载均衡**（即使某些线程块因计算量不同而快慢不一）。

---

## 七、高阶调度语义、线程块同步边界与课程总结（Slides 66–74）

### Slide 66 · 高阶调度思考题导引

![Slide 66：过渡页——检验是否真正吃透 CUDA 执行与硬件调度机制的高阶思考题](/assets/slides/lec07/slide-66.jpg)

**高阶调度问题**（More advanced scheduling questions）：

- 原注寄语：如果你能透彻理解下面几个例子，就说明你真正掌握了 CUDA 程序在 GPU 上的运行原理，也牢固把握了课程迄今为止探讨的所有并行工作调度核心议题。

### Slide 67 · 为什么 CUDA 必须为块内所有线程同时分配执行上下文？

![Slide 67：为什么 256 线程的线程块不能在仅支持 128 线程上下文的 SM 上分两批串行执行](/assets/slides/lec07/slide-67.jpg)

**思想实验**：

- 设想一个包含 **256 条 CUDA 线程**的 `convolve` 线程块（见右上代码：`#define THREADS_PER_BLK 256`）。
- 假设有一颗虚构的 SM 核心（左上图所示），硬件上只提供 **128 条线程**（4 个 Warp：`Warp 0` 至 `Warp 3`）的并行执行上下文存储。
- **提问**：为什么 GPU 不能先将线程 `0–127` 运行到结束，释放上下文之后，再把线程 `128–255` 运行到结束，以此完成整个线程块的执行呢？

**根本原因与 CUDA 语义保证**：

- CUDA 核函数可以在同一线程块内的不同线程之间建立**相互依赖**（dependencies between threads in a block）。
- 最简单的例子就是代码中的 **`__syncthreads()`** 路障同步。
- 当依赖存在时，系统**绝不能**以任意先后顺序分批执行块内线程——如果先跑线程 `0–127`，它们会在 `__syncthreads()` 处永远苦等尚未被调度上核的线程 `128–255`，直接引发**死锁**（deadlock）！
- **CUDA 并发语义**：同一线程块内的所有线程**确实在真正并发地运行**（ARE running concurrently）。只要块内某条线程处于可运行状态，硬件就保证它最终一定会被调度执行（确保无死锁）。因此，硬件在接纳一个线程块上核时，**必须一次性为该块内的全部线程分配好物理执行上下文**。

### Slide 68 · CUDA 抽象的底层实现总结

![Slide 68：总结 CUDA 线程块、块内线程与 Warp 在抽象语义和硬件实现上的精确对应关系](/assets/slides/lec07/slide-68.jpg)

本页系统梳理了 CUDA 三个层次在“语义承诺”与“硬件实现”上的完整脉络：

- **线程块层级**（Thread blocks）：
  - 可由系统以**任意顺序**调度（scheduled in any order by the system）；
  - 系统假定不同线程块之间**没有执行顺序依赖**；
  - 彼此之间仅是**逻辑并发**（Logically concurrent），并不保证同时在物理硬件上存活；
  - 这与 **ISPC tasks** 的设计理念高度一致。
- **同一线程块内的 CUDA 线程**（CUDA threads in same block）：
  - **真正并发运行**（run concurrently / live at same time）；
  - 当一个线程块开始执行时，块内所有线程同时存在且都已分配好寄存器状态（这一强语义对硬件调度器施加了硬性资源约束）；
  - 单个 CUDA 线程块本身就是一个 **SPMD 程序**（类似于一个 ISPC gang 的程序实例集合）；
  - 块内线程是并发协作的“工作者”（concurrent, cooperating "workers"）。
- **CUDA 硬件实现细节**：
  - NVIDIA GPU 的 **Warp** 在性能特征上与 ISPC 的程序实例 **gang** 如出一辙（但与 ISPC gang 不同，Warp 概念并不属于 CUDA 基础编程模型本身`*`）；
  - 同一线程块内的所有 Warp 会被统一调度到**同一颗 SM** 上，从而能够通过片上共享内存变量进行极高带宽、极低延迟的通信；
  - 只有当块内**所有线程全部执行完毕**后，该线程块占用的全部资源（共享内存分配、Warp 执行上下文）才会被回收并交由下一个线程块使用。
- **页底脚注（`*`）**：该论断的例外情况包括 Warp 内部的内置原语操作，例如洗牌/混洗（swizzle/shuffle）与投票（vote）指令。

### Slide 69 · 案例辨析（一）：使用全局原子操作的直方图程序合法吗？

![Slide 69：直方图统计示例——多线程块使用 atomicAdd 更新全局计数数组属于完全合法的 CUDA 代码](/assets/slides/lec07/slide-69.jpg)

**示例场景**：统计数组 `int A[N]`（元素取值为 $0\text{–}9$ 之间的整数，如 `{0, 3, 4, 1, 9, 2, ..., 8, 4, 1}`）中各数值出现的频次，构建全局直方图 `int counts[10]`：

- 所有 CUDA 线程（跨越 `Thread block 0` 到 `Thread block N`）都通过全局内存原子操作并发累加共享计数变量：

```cuda
atomicAdd(&counts[A[i]], 1);
```

- **精准语义辨析**：
  - 请注意，主讲人**从未**声称 CUDA 线程块之间必须完全“互不独立”（没有共享数据访问）；主讲人只声明过 **CUDA 保留以任意顺序调度线程块的权利**（reserves the right to schedule them in any order）。
- **结论**（红色高亮）：**这是一段完全合法的 CUDA 代码！** 这种原子操作的使用**丝毫不影响**底层实现以任意顺序调度线程块的能力——因为原子操作在此处仅用于保证**互斥访问**（mutual exclusion），而不引入任何块间执行先后顺序依赖。

### Slide 70 · 案例辨析（二）：这段跨块自旋等待的 CUDA 代码合理吗？

![Slide 70：反面警示案例——Block 1 通过全局原子变量自旋等待 Block 0 置位，在单槽位 SM 上必然死锁](/assets/slides/lec07/slide-70.jpg)

再看一段极具迷惑性的跨线程块同步代码：假设全局内存中有一个初始化为 `0` 的标志变量 `int myFlag`。

- **Thread block 0**：

```cuda
// 执行某些工作（do stuff here）
atomicAdd(&myFlag, 1);
```

- **Thread block 1**：

```cuda
while (atomicAdd(&myFlag, 0) == 0)
{ }
// 执行某些工作（do stuff here）
```

**拷问**：假设把这段程序放到一颗**单 SM、且该 SM 的资源一次仅能容纳 1 个 CUDA 线程块**的 GPU 上运行：

- **如果 CUDA 实现先调度运行 Block 0 会怎样？** Block 0 顺利完成计算并将 `myFlag` 加 1 后退出，释放 SM；随后 Block 1 上核，读到 `myFlag == 1`，跳出 `while` 循环并正常结束。程序看似“侥幸成功”。
- **如果 CUDA 实现先调度运行 Block 1 会怎样？** Block 1 占据整颗 SM 进入无限自旋等待 `myFlag` 变为非零；但 Block 1 不退出就绝不会释放 SM 资源，导致 Block 0 永远无法被调度上核执行 `atomicAdd(&myFlag, 1)`——系统陷入**永久死锁**（Deadlock）！
- **结论**：这是一段**不合理、非法的 CUDA 代码**，因为它暗中假设了不同线程块之间存在“真正同时驻留”或特定先后顺序，违背了 CUDA 线程块可按任意顺序调度的核心契约。

### Slide 71 · 彩蛋页：“持久化线程”CUDA 编程风格

![Slide 71：彩蛋页——绕过 GPU 硬件线程块调度器的持久化线程（Persistent Thread）编程范式与代码示例](/assets/slides/lec07/slide-71.jpg)

如果高级开发者出于极特殊的需求，真的想让所有启动的线程块同时常驻在 GPU 上并发运行，该怎么办？本页介绍了一种著名的进阶（但高耦合）技巧——**持久化线程编程风格**（"persistent thread" CUDA programming style）：

```cuda
#define THREADS_PER_BLK 128
#define BLOCKS_PER_CHIP 80 * (32 * 64 / 128) // 强绑定于特定 V100 GPU 硬件参数

__device__ int workCounter = 0; // 全局内存任务计数器

__global__ void convolve(int N, float* input, float* output) {
    __shared__ int startingIndex;
    __shared__ float support[THREADS_PER_BLK + 2]; // 块内共享

    while (1) {
        // 由块内 0 号线程原子领取下一批 128 个元素的工作区间
        if (threadIdx.x == 0)
            startingIndex = atomicInc(workCounter, THREADS_PER_BLK);
        __syncthreads();

        if (startingIndex >= N)
            break;

        int index = startingIndex + threadIdx.x; // 线程局部变量
        support[threadIdx.x] = input[index];
        if (threadIdx.x < 2)
            support[THREADS_PER_BLK + threadIdx.x] = input[index + THREADS_PER_BLK];

        __syncthreads();

        float result = 0.0f; // 线程局部变量
        for (int i = 0; i < 3; i++)
            result += support[threadIdx.x + i];
        output[index] = result;

        __syncthreads();
    }
}

// 主机端代码 //////////////////////////////////////////////////////
int N = 1024 * 1024;
cudaMalloc(&devInput, N + 2); // 在设备显存中分配数组（板书简写）
cudaMalloc(&devOutput, N);    // 在设备显存中分配数组（板书简写）

// 在此处正确初始化 devInput 的内容 ...

convolve<<<BLOCKS_PER_CHIP, THREADS_PER_BLK>>>(N, devInput, devOutput);
```

- **核心思想与权衡**：
  - 编写依赖底层 GPU 硬件细节（核心数、每个核心最多驻留块数）的 CUDA 代码——例如针对 V100 精确计算 `80 * (32 * 64 / 128) = 1,280` 个线程块。
  - 程序员**恰好启动刚好能填满整颗 GPU 的线程块数量**（Programmer launches exactly as many thread blocks as will fill the GPU）。
  - **代价警示**（红色高亮）：程序对底层 GPU 实现做出了危险的强假设——假定 GPU 确实会将这些线程块全部同时并发运行（原注吐槽：`Ugg!`），这牺牲了跨代 GPU 的硬件可移植性。
  - 此时，向线程块分派工作的逻辑完全由应用程序自己通过全局原子计数器实现，彻底**绕过了 GPU 的硬件线程块调度器**（circumvents GPU's thread block scheduler）。
  - 在这种模式下，程序员的心智模型转变为：**全部 CUDA 线程都在同一时刻真正并发运行在 GPU 上**。

### Slide 72 · CUDA 全景总结

![Slide 72：CUDA 编程模型与硬件实现全景总结——执行语义、内存语义与关键实现细节](/assets/slides/lec07/slide-72.jpg)

本页将整讲的 CUDA 知识浓缩为三大支柱：

- **执行语义**（Execution semantics）：
  - 将问题划分为线程块的思路契合**数据并行模型**的精神（追求机器无关性：系统可将线程块自由调度到任意数量的物理核心上）。
  - 同一线程块内的各条线程**确实在真正并发执行**（因为它们需要相互协作与同步）。
  - 在单个线程块内部，采用的是 **SPMD 共享地址空间编程模型**。
  - 这些执行模型之间存在微妙而关键的差异——务必彻底弄懂（并且今后每当接触一个新的并行编程系统时，都要先追问它底层究竟采用何种并发语义）。
- **内存语义**（Memory semantics）：
  - **分布式地址空间**：主机内存与设备显存相互独立。
  - 设备内存内部细分为三层：**线程局部变量**、**块内共享变量**与**全局变量**。
  - 需要通过加载/存储指令在它们之间搬运数据（因此把局部内存、共享内存和全局内存视为彼此独立的地址空间是完全正确的认知）。
- **关键底层实现细节**（Key implementation details）：
  - 同一线程块内的所有线程会被调度到**同一颗 GPU SM** 上，以借助片上共享内存实现高速通信。
  - 同一线程块内的线程会被硬件打包成 **Warp**，在 GPU 硬件上以 **SIMT** 方式执行。

### Slide 73 · 最后补充一点：别忘了图形管线硬件

![Slide 73：补充说明——除可编程计算核心外，GPU 仍包含在 CUDA 模式下基本关闭的专用图形管线固定硬件](/assets/slides/lec07/slide-73.jpg)

- 本讲重点讨论了如何面向 GPU 内部的**可编程核心**编写 CUDA 程序：
  - 工作负载（由 CUDA 核函数启动描述）通过硬件工作调度器映射到各可编程核心上执行。
- 别忘了，GPU 依然保留着用于驱动图形渲染的**图形管线接口**：
  - GPU 芯片上还有大量非常精巧的**非可编程专用硬件单元**（如光栅化器、纹理过滤单元、光追核心等），专门用于加速图形管线操作。
  - 在运行 CUDA 通用计算程序时，这些图形专用硬件基本处于“**关闭/闲置**”状态（more or less "turned off"）。
- GPU 如何高效实现整条实时图形渲染管线，属于计算机图形学课程的范畴（`*` 页底脚注：参见斯坦福 **CS248a** 或 **CS348K**）。

### Slide 74 · 以及……留待后续揭晓的张量核心

![Slide 74：预告——本讲尚未展开的 SM 内数百 TFLOPs 级 Tensor Cores 将在学期后半段深入讲解](/assets/slides/lec07/slide-74.jpg)

- 本讲甚至还没有展开讨论 V100 等现代 GPU 的 SM 内部蕴藏着**数百 TFLOP/s** 惊人算力的 **Tensor Cores**（张量核心，专为深度学习矩阵运算加速而设计）。
- 这将是本学期后半段课程的重要主题（A topic for later in the quarter；页底保留脚注 `* See CS248 or CS348K`）。
