Stanford CS149 Assignment 1（总分 100 分 + 6 分附加题）是一份“代码量克制、性能剖析极深”的系统实战。它将 [Lecture 02](../lec02-multicore1/) 的多核 SMT/SIMD 微架构、[Lecture 03](../lec03-multicore2/) 的 ISPC SPMD 编程模型，以及 [Lecture 05](../lec05-perfopt1/) 与 [Lecture 06](../lec06-perfopt2/) 的负载均衡、缓存局部性与 Roofline 带宽墙理论，完整映射到真实四核 CPU 硅片上的 6 个基准程序中。

---

## 核心脉络与直觉建立：单机多核 CPU 的性能物理边界

现代多核 CPU 的并行加速绝非“把循环丢给多线程就能线性提速”。从第一性原理出发，单机 CPU 存在两个**正交的硬件并行维度**——跨核心的**多核线程并行**（MIMD + SMT 超线程）与单核内部的**数据级向量并行**（SIMD）。这两个维度能否相乘兑现出理论加速比，完全受制于三条硬性物理约束：

1. **短板约束（负载均衡）**：同步栅栏（如 `join()` 或 `sync`）的墙钟耗时由最慢的那一条线程决定。只要任务静态切分与计算密度分布错位，哪怕只多出 1 条线程，也可能引发加速比倒退。
2. **锁步约束（SIMD 分支发散）**：宽向量执行单元对同一向量寄存器内的 $W$ 条通道执行相同指令；遇到变长 `while` 循环或条件分支时，先完成的通道必须被掩码关闭并空等最慢通道。
3. **带宽约束（Roofline 内存墙）**：当工作集远超共享 L3 缓存且算术强度低于硬件拐点（Ridge Point）时，单核就足以打满片外 DRAM 内存控制器；此时增加核心数只会让更多执行单元在内存总线前排队。

### 目标硬件定量基线（Stanford `myth` 节点 vs Apple Silicon ARM）

所有实验的官方计分基线均运行在 Stanford `myth[51-66].stanford.edu` 节点上，搭载 **Intel Core i7-7700K**（Kaby Lake 微架构）。建立以下定量参数表，是解读后续 6 个程序一切实验数据的前提：

| 硬件维度 | Intel Core i7-7700K（`myth` 计分基线） | Apple Silicon M 系列（ARM 选做对照） | 对 Asst 1 实验的直接制约 |
| :--- | :--- | :--- | :--- |
| **物理核 / 硬件线程** | 4 物理核 × 2 路 SMT = **8 硬件线程**，4.2 GHz（睿频 4.5 GHz） | 4–12 性能核（P-core），**无 SMT**（每核 1 硬件线程） | `myth` 4 核靠 SMT 可在计算密集任务上跑出 **7×–7.8×**；ARM 无 SMT，线程数超过性能核数即见顶 |
| **SIMD 向量宽度** | 256-bit **AVX2**（每核 2 个 256-bit FMA 端口），单指令 **8 个 FP32** | 128-bit **NEON**（单指令 **4 个 FP32**，每核多条执行流水线） | `myth` 单核 SIMD 理论上限 **8×**；ARM NEON 理论上限 **4×**（但高 IPC 标量前端可能压缩相对加速比） |
| **多核 × SIMD 算力峰值** | $4 \times 4.2\text{ GHz} \times 2\text{ FMA} \times 8 \times 2 \approx 537.6\text{ GFLOP/s}$ | 视型号而定，NEON 宽向量算力相对温和 | Prog 3 与 Prog 4 的联合计算密集核在 `myth` 上可轻松突破 **32×–45×** |
| **片上缓存层级** | L1d：32 KB/核（64B Cache Line）；L2：256 KB/核；L3：8 MB 共享 | L1d：128 KB/核（128B Cache Line）；L2：16–32 MB 共享 | `saxpy`（单数组 80 MB）与 `K-Means`（800 MB）必然打穿 L3 直面 DRAM |
| **主存持续带宽** | 双通道 DDR4-2400，理论 38.4 GB/s，实测持续约 **25–30 GB/s** | 统一内存 LPDDR5，带宽高达 **100–400 GB/s** | `myth` 上 Roofline 拐点 $I^* \approx 18\text{--}21\text{ FLOP/B}$，`saxpy`（$0.125\text{ FLOP/B}$）彻底被带宽锁死 |

### 六大子程序知识图谱与达标指标总览

| 程序 | 分值 | 并行抽象 | 核心实验现象与瓶颈根因 | 关键优化手段与达标线 |
| :--- | :---: | :--- | :--- | :--- |
| **Program 1** | 20 分 | `std::thread` | 连续行块划分导致 3 线程慢于 2 线程，8 线程卡在 ~3× | 静态循环行交错（无锁、零伪共享），双视图达 **7×–8×** |
| **Program 2** | 20 + 1 分 | CS149 模拟 SIMD | 尾部越界写 + 向量加宽导致顺序统计量利用率单调下滑 | 动态有效掩码 + `hadd`/`interleave` 的 $O(N/W + \log_2 W)$ 归约 |
| **Program 3** | 20 + 2 分 | ISPC `foreach` + `launch` | 默认 `launch[2]` 仅用 2 线程；`launch[8]` 复现块划分失衡 | 过分解 `launch[40..80]`（整除 `height=800`），总加速 **> 32×** |
| **Program 4** | 15 + 2 分 | ISPC / AVX2 Intrinsics | 变长牛顿迭代引发严重 SIMD 分支发散 | 全 `2.998f` 达 **~40×+**；周期 8 对抗模式令单核 ISPC 跌至 **< 1×** |
| **Program 5** | 10 + 1 分+ | ISPC / AVX2 Stream | 80 MB 数组击穿 L3，DRAM 带宽饱和 + 写分配（RFO）放大流量 | 多核仅 **~1.1×**；`_mm256_stream_ps` 消 RFO 逼近 **1.33×** 物理极限 |
| **Program 6** | 15 分 | `std::thread` + 局部性 | `pow()` 开销 + 外层 `k` 扫 3 遍 800 MB + 误沿 $K=3$ 并行 | `diff*diff` + `distSq` + 循环重排 + 沿 $M$ 8 线程，达 **4.5×–6×**（要求 $\ge 2.1\times$） |

<div class="callout" markdown="1">
<strong>环境配置与实验测量纪律：</strong>
<ol>
<li><strong>ISPC 工具链</strong>：在 <code>myth</code> 上下载 Linux 版 <code>ispc-v1.28.1-linux.tar.gz</code>（ARM Mac 使用对应 MacOS 包）并把 <code>bin</code> 目录加入 <code>PATH</code>；注意 ARM 平台测试仅作对比参考，<strong>严禁将 ARM 编译或改写后的代码提交至 Gradescope</strong>。</li>
<li><strong>为何取最小值（<code>min</code>）而非均值</strong>：所有框架代码均重复运行 3–5 轮并取最小耗时（如 <code>minSerial</code>、<code>minThread</code>）。因为操作系统中断、后台进程抢占和缓存冷启动只会引入单向正噪声（拉长耗时），最小值最接近无干扰下的真实硬件执行下界。</li>
<li><strong>独占测量</strong>：<code>myth</code> 为多用户共享节点，运行前建议用 <code>top</code> 或 <code>uptime</code> 确认当前机器负载较低，避免他人编译或跑实验污染加速比曲线。</li>
</ol>
</div>

---

## Program 1：多线程 Mandelbrot 与负载均衡（20 分）

![Mandelbrot 集 View 1（左）与 View 2（右）的像素计算密度分布：像素亮度正比于逃逸迭代次数，纯白心形区域跑满 256 次迭代，外部黑色区域仅 1–5 次即逃逸](/assets/images/asst1_mandelbrot_viz.jpg)

`prog1_mandelbrot_threads/` 渲染分辨率为 $1600 \times 1200$、`maxIterations = 256` 的分形图像。核心函数 `mandel()` 对复平面每个采样点迭代 $z_{n+1} = z_n^2 + c$ 直到 $|z_n|^2 > 4$ 或达到上限 256。启动框架 `mandelbrotThread()` 仅派生 `numThreads - 1` 个工作线程，主线程自身兼任 0 号工作线程执行 `workerThreadStart(&args[0])`。

### 关键机制与数学推导

#### 1. 为什么连续行块划分在 3 线程处出现“负扩展拐点”？

观察 View 1（$x \in [-2, 1],\; y \in [-1, 1]$）的空间计算密度分布：

- **2 线程（对称假象）**：View 1 关于实轴 $y = 0$ 上下严格对称，线程 0（行 `[0, 600)`）与线程 1（行 `[600, 1200)`）工作量精确相等，加速比接近理想值 **~1.95×**。
- **3 线程（短板崩塌）**：图像被等分为上 `[0, 400)`、中 `[400, 800)`、下 `[800, 1200)` 三块。几乎整个高迭代率的白色心形主体都集中在**中间块（线程 1）**，承担了全图约 **60%–65%** 的总迭代次数。线程 0 和线程 2 早早完工空等，整体耗时完全由最慢的线程 1 决定：
  $$S(3) = \frac{T_{\text{serial}}}{\max(T_0, T_1, T_2)} \approx \frac{1}{0.60} \approx 1.67\times < S(2)$$
  因此 3 线程反而比 2 线程更慢！在 `workerThreadStart()` 首尾插入 `CycleTimer::currentSeconds()` 计时，即可直接打印出 $T_1 \approx 3 \times T_0$ 的铁证。
- **8 线程连续行块（平台期）**：居中的线程 3（`[450, 600)`）与线程 4（`[600, 750)`）几乎全行都在满迭代区域内，两端线程几乎全黑，8 线程加速比被锁死在 **~2.5×–3.5×**；而在非对称的 View 2（`--view 2`，顶部密集、底部稀疏）上，连 2 线程都会严重失衡。

#### 2. 静态循环行交错（Cyclic Row Interleaving）与零伪共享证明

题目禁止使用任何线程间同步原语（无锁、无原子任务队列），且要求单一策略适配所有线程数与视图。最优解是将连续行块改为**按行模 $P$ 循环交错映射**——线程 `tid` 负责所有满足 $\text{row} \equiv \text{tid} \pmod{P}$ 的行：

```text
连续行块划分 (Spatial Block - 负载严重失衡)     循环行交错划分 (Cyclic Row Interleaving - 静态均衡)
┌──────────────────────────────┐               ┌──────────────────────────────┐
│ Thread 0: rows [  0 .. 149]  │ ← 全黑 (极快)  │ row 0 → T0, row 1 → T1, ...  │
│ Thread 1: rows [150 .. 299]  │               │ row 8 → T0, row 9 → T1, ...  │
│ ...                          │               │ ...                          │
│ Thread 3: rows [450 .. 599]  │ ← 全白 (最慢!) │ 每条线程在顶部/中部/底部均匀采样 │
│ Thread 4: rows [600 .. 749]  │ ← 全白 (最慢!) │ 相邻 8 行像素密度高度相关且均衡  │
│ ...                          │               │ ...                          │
│ Thread 7: rows [1050..1199]  │ ← 全黑 (极快)  │ row 1192→T0, ..., row 1199→T7│
└──────────────────────────────┘               └──────────────────────────────┘
```

必须从缓存微架构层面验证**伪共享**（False Sharing）风险：

$$\text{Row Size} = \text{width} \times \text{sizeof}(\text{int}) = 1600 \times 4\text{ B} = 6400\text{ B} = 100 \times 64\text{ B}$$

单行像素恰好占据 **100 条完整的 64 字节 L1d 缓存行**，相邻两行在物理内存中绝不共享同一条 Cache Line，因此行级交错实现了**零同步、零伪共享**的近完美负载均衡。

#### 3. 为什么 4 核 CPU 上 8 线程能跑到 7×–7.8×，而 16 线程不再提速？

- **8 线程超越 4× 的 SMT 机理**：`mandel()` 核心循环内部存在紧密的循环携带数据依赖（下一轮的 `z_re`、`z_im` 强依赖上一轮结果，Kaby Lake 浮点乘加延迟约 4 cycles）。单线程执行时，乱序引擎无法填满每核 2 条浮点执行端口的发射槽位；开启 2 路超线程（SMT）后，同一核心上的 2 个硬件线程交替向空闲执行端口发射相互独立的指令流，从而在 4 个物理核上跑出接近 **7.2×–7.8×** 的加速比（关于 SMT 延迟隐藏的数学推导可复习 [书面作业 1](../written1/)）。
- **16 线程不再提升（甚至略降）**：i7-7700K 仅有 8 个硬件线程上下文。启动 16 个 OS 线程后，超出的 8 个线程只能在内核就绪队列里排队等待时间片轮转，不仅无法增加任何 ALU 吞吐，反而引入额外的线程创建、上下文切换（Context Switch）与缓存颠簸开销。

### 实现策略、参考代码与调试陷阱

在 `prog1_mandelbrot_threads/mandelbrotThread.cpp` 中直接复用 `mandelbrotSerial()`，每次计算 1 行：

```cpp
void workerThreadStart(WorkerArgs * const args) {
    // 步骤 3 剖析各线程耗时时，取消以下两处注释：
    // double startTime = CycleTimer::currentSeconds();

    // [步骤 2 对比基线：连续行块划分 —— 仅用于绘制失衡曲线]
    /*
    int rowsPerThread = args->height / args->numThreads;
    int startRow = args->threadId * rowsPerThread;
    int numRows = (args->threadId == args->numThreads - 1)
                      ? (args->height - startRow)
                      : rowsPerThread;
    mandelbrotSerial(args->x0, args->y0, args->x1, args->y1,
                     args->width, args->height,
                     startRow, numRows,
                     args->maxIterations, args->output);
    */

    // [步骤 4 最优解：静态循环行交错 —— 无同步、零伪共享、适配任意线程数与视图]
    for (unsigned int row = args->threadId; row < args->height; row += args->numThreads) {
        mandelbrotSerial(args->x0, args->y0, args->x1, args->y1,
                         args->width, args->height,
                         row, 1,
                         args->maxIterations, args->output);
    }

    // double endTime = CycleTimer::currentSeconds();
    // printf("[Thread %d]: %.3f ms\n", args->threadId, (endTime - startTime) * 1000);
}
```

**高频调试陷阱与性能验收**：
- **余数行漏算**：在步骤 2 的块划分中，遇到 `height = 1200` 不能被 `numThreads = 7` 整除时，若未把余数行交给最后一个线程，会直接触发 `verifyResult` 校验失败；而步骤 4 的 `row < args->height` 循环天然精准覆盖所有行。
- **反面陷阱（像素级交错）**：若把交错粒度细化到单个像素（`col = tid; col += numThreads`），相邻 8 个线程会同时写入同一条 64B Cache Line 中的 16 个 `int`，引发灾难性的 MESI `BusRdX` 缓存行乒乓风暴，性能不升反降。
- **函数调用开销疑虑**：单行计算量高达 $1600 \times \text{数十次迭代}$（数万周期），单行调用一次 `mandelbrotSerial` 仅开销几个周期（占比 $< 0.01\%$），无需为了省调用而破坏代码简洁性。
- **性能达标线**：8 线程下 View 1 与 View 2 均稳定达到 **7.0×–7.8×**。

---

## Program 2：CS149 模拟 SIMD Intrinsics 与对数级归约（20 分 + 1 分附加题）

`prog2_vecintrin/` 使用教学模拟库 `CS149intrin.h`（默认 `#define VECTOR_WIDTH 4`）训练**掩码向量化思维（Predicated SIMD）**，并提供指令级日志（`./myexp -l`）与向量利用率统计。`clampedExpSerial` 对每个元素计算 $\min(\text{values}[i]^{\text{exponents}[i]},\; 9.999999)$，其中 `exponents[i]` 均匀采样自 $\{0, 1, \dots, 9\}$（`EXP_MAX = 10`）。

### 关键机制与数学推导

#### 1. `absVector` 示例隐藏的越界写 Bug

框架中的 `absVector()` 全程使用全 1 掩码 `maskAll = _cs149_init_ones()`。当数组长度 $N$ 不能被 `VECTOR_WIDTH` 整除时（例如 `./myexp -s 3` 且 $W = 4$）：
- 虽然 `main.cpp` 刻意多分配了 `new float[N + VECTOR_WIDTH]` 避免段错误，但 `verifyResult()` 会严格检查 `[0, N + VECTOR_WIDTH)` 整个区间；
- `absVector` 在尾部把多余通道写进了 `output[3]`，覆盖了初始值 `0.f`，立刻触发报错：`You have written to out of bound value!`。

**铁律**：每轮向量迭代必须按剩余有效元素构造 `validLanes = std::min(VECTOR_WIDTH, N - i)` 与 `maskValid = _cs149_init_ones(validLanes)`，所有加载、比较、计算与写回操作均不得越过 `maskValid`。

#### 2. 为什么向量利用率随 `VECTOR_WIDTH` 增大而严格单调下降？

在 `clampedExpVector` 中，每组 $W$ 条通道共享同一个 `while (_cs149_cntbits(maskActive) > 0)` 循环。设各通道的指数 $Y_1, \dots, Y_W \stackrel{\text{i.i.d.}}{\sim} \text{Uniform}\{0, 1, \dots, E-1\}$（这里 $E = 10$）。对于需进入循环的乘法步数 $C_j = \max(Y_j - 1, 0)$，整个向量寄存器必须一直迭代，**直到组内最大指数耗尽为止**。

利用连续均匀分布的顺序统计量期望近似：
- 单通道平均有效乘法步数：$\mathbb{E}[Y_j] \approx \frac{E - 1}{2}$；
- 组内最大通道所需的向量循环轮数：$\mathbb{E}\!\left[\max_{1 \le j \le W} Y_j\right] \approx (E - 1) \cdot \frac{W}{W + 1}$；
- 乘法循环阶段的理论通道利用率：
  $$U_{\text{loop}}(W) = \frac{\mathbb{E}[Y_j]}{\mathbb{E}[\max_j Y_j]} \approx \frac{1/2}{W / (W + 1)} = \frac{W + 1}{2W} = \frac{1}{2} + \frac{1}{2W}$$

由此可见，$W$ 越大，单组向量抽中大指数（如 8 或 9）的概率 $1 - (0.8)^W$ 越趋近于 1，绝大多数小指数通道被迫长期处于掩码关闭的空转状态：

| `VECTOR_WIDTH` ($W$) | 组内含 $y \ge 8$ 的概率 | 理论循环利用率 $\frac{W+1}{2W}$ | `./myexp -s 10000` 典型总利用率 | 微架构直觉 |
| :---: | :---: | :---: | :---: | :--- |
| **2** | 36.0% | 75.0% | ~77% – 83% | 仅 2 条通道配对，长尾拖拽最轻 |
| **4** | 59.0% | 62.5% | ~70% – 76% | 半数以上向量组被 8 或 9 拖慢 |
| **8** | 83.2% | 56.3% | ~66% – 72% | 超八成向量组必须跑满 7–8 轮循环 |
| **16** | 97.2% | 53.1% | ~63% – 69% | 几乎每组都跑满上限，近半数通道在循环内空转 |

（注：总利用率略高于纯循环理论值，因为循环外的 `vload`、`vstore`、`veq` 与截断比较均以 100% 满通道利用率执行，拉高了整体均值。）

#### 3. 附加题 `arraySumVector` 的 $O(N/W + \log_2 W)$ 树状水平归约

第一阶段用 $N / W$ 次全满掩码的向量加载与加法，将整个数组压缩进单个累加寄存器 `vecSum = [s0, s1, ..., s_{W-1}]`。第二阶段仅用 `_cs149_hadd_float`（相邻两两求和并复制）与 `_cs149_interleave_float`（偶索引前移、奇索引后移）交替执行 $\log_2 W$ 轮，以 $W = 8$ 为例：

```text
初始 vecSum:        [ s0,    s1,    s2,    s3,    s4,    s5,    s6,    s7   ]
                     └──┬──┘        └──┬──┘        └──┬──┘        └──┬──┘
第 1 轮 hadd:       [ s01,   s01,   s23,   s23,   s45,   s45,   s67,   s67  ]
第 1 轮 interleave: [ s01,   s23,   s45,   s67,   s01,   s23,   s45,   s67  ]
                     └───┬──┘       └───┬──┘
第 2 轮 hadd:       [ s0..3, s0..3, s4..7, s4..7, s0..3, s0..3, s4..7, s4..7]
第 2 轮 interleave: [ s0..3, s4..7, s0..3, s4..7, s0..3, s4..7, s0..3, s4..7]
                     └────┬────┘
第 3 轮 hadd:       [ s0..7, s0..7, s0..7, s0..7, s0..7, s0..7, s0..7, s0..7]
```

总向量指令数精确为 $O(N/W + \log_2 W)$，相比朴素标量 $O(N)$ 或逐通道读出 $O(N/W + W)$ 在宽向量架构上具有本质优势。

### 实现策略、参考代码与四大隐蔽 Bug 陷阱

以下参考代码同时优化了**总向量指令数**（严格区分 $y=0$ 与 $y \ge 1$，使 $y=1$ 零轮次直接退出）并避开了 `CS149intrin.cpp` 底层实现的两个隐藏坑：

```cpp
void clampedExpVector(float* values, int* exponents, float* output, int N) {
  __cs149_vec_float x, result;
  __cs149_vec_int y, count;
  __cs149_vec_int vecZeroInt = _cs149_vset_int(0);
  __cs149_vec_int vecOneInt  = _cs149_vset_int(1);
  __cs149_vec_float vecClamp = _cs149_vset_float(9.999999f);

  for (int i = 0; i < N; i += VECTOR_WIDTH) {
    // 1. 构造尾部安全掩码（处理 N % VECTOR_WIDTH != 0）
    int validLanes = std::min(VECTOR_WIDTH, N - i);
    __cs149_mask maskValid = _cs149_init_ones(validLanes);

    _cs149_vload_float(x, values + i, maskValid);
    _cs149_vload_int(y, exponents + i, maskValid);

    // 2. 分离 y == 0 与 y > 0 通道（所有比较输出掩码必须先清零！）
    __cs149_mask maskZero = _cs149_init_ones(0);
    _cs149_veq_int(maskZero, y, vecZeroInt, maskValid);
    _cs149_vset_float(result, 1.f, maskZero);

    // 【编译陷阱注意】：_cs149_mask_and 接收非 const 左值引用，不可直接嵌套临时返回值
    __cs149_mask maskNotZeroRaw = _cs149_mask_not(maskZero);
    __cs149_mask maskNotZero = _cs149_mask_and(maskNotZeroRaw, maskValid);

    // 3. y >= 1 分支：result = x, count = y - 1（使 y == 1 零迭代直接完成，最小化指令数）
    _cs149_vmove_float(result, x, maskNotZero);
    _cs149_vsub_int(count, y, vecOneInt, maskNotZero);

    // 4. 筛选仍需乘法的活跃通道：count > 0 且属于 maskNotZero
    __cs149_mask maskActive = _cs149_init_ones(0);
    _cs149_vgt_int(maskActive, count, vecZeroInt, maskNotZero);

    while (_cs149_cntbits(maskActive) > 0) {
      _cs149_vmult_float(result, result, x, maskActive);
      _cs149_vsub_int(count, count, vecOneInt, maskActive);
      _cs149_vgt_int(maskActive, count, vecZeroInt, maskActive);
    }

    // 5. 上限截断至 9.999999f（maskClamp 同样须先清零）
    __cs149_mask maskClamp = _cs149_init_ones(0);
    _cs149_vgt_float(maskClamp, result, vecClamp, maskNotZero);
    _cs149_vmove_float(result, vecClamp, maskClamp);

    // 6. 仅写回有效通道，防止越界写污染 output[N..N+W-1]
    _cs149_vstore_float(output + i, result, maskValid);
  }
}

float arraySumVector(float* values, int N) {
  __cs149_mask maskAll = _cs149_init_ones();
  __cs149_vec_float vecSum = _cs149_vset_float(0.f);
  __cs149_vec_float vecVal, vecTmp;

  // 第一阶段：跨向量累加，耗时 N / VECTOR_WIDTH
  for (int i = 0; i < N; i += VECTOR_WIDTH) {
    _cs149_vload_float(vecVal, values + i, maskAll);
    _cs149_vadd_float(vecSum, vecSum, vecVal, maskAll);
  }

  // 第二阶段：log2(VECTOR_WIDTH) 轮水平归约
  // 【底层源码陷阱注意】：_cs149_interleave_float 不可原地自别名，必须写入独立 vecTmp！
  for (int stride = VECTOR_WIDTH; stride > 1; stride >>= 1) {
    _cs149_hadd_float(vecTmp, vecSum);
    _cs149_interleave_float(vecSum, vecTmp);
  }

  float result = 0.f;
  __cs149_mask maskFirst = _cs149_init_ones(1);
  _cs149_vstore_float(&result, vecSum, maskFirst);
  return result;
}
```

**四大高频调试陷阱（来自上游源码逐行审计）**：
1. **掩码未清零引发死循环**：`_cs149_vgt_int(maskActive, ...)` 仅更新 `mask` 为 1 的通道，非活跃尾部通道会保留栈上未初始化的垃圾布尔值；若垃圾值为 `true`，`_cs149_cntbits(maskActive)` 永远 $> 0$ 导致程序卡死。务必先用 `_cs149_init_ones(0)` 初始化所有输出掩码！
2. **非 `const` 引用编译失败**：`CS149intrin.h` 中 `_cs149_mask_and(__cs149_mask &a, __cs149_mask &b)` 接受的是非 `const` 左值引用，写成 `_cs149_mask_and(_cs149_mask_not(m), maskValid)` 会因临时右值无法绑定而编译报错，必须先存入具名局部变量。
3. **`_cs149_interleave_float` 原地自别名污染**：上游 `CS149intrin.cpp` 的实现是单循环直接赋值 `vecResult.value[i] = vec.value[index]`。若传入同一对象 `_cs149_interleave_float(vecSum, vecSum)`，写入前半段 `vecSum[1]` 时会覆盖尚未读取的原始 `vecSum[1]`，污染后半段通道！使用 `vecTmp` 与 `vecSum` 交替承接可彻底规避。
4. **日志调试技巧**：先用 `./myexp -s 3 -l` 验证非整除尾部逻辑，再扫 `VECTOR_WIDTH = 2, 4, 8, 16` 跑 `./myexp -s 10000` 记录指标。

---

## Program 3：ISPC SPMD、Task 调度与多核 × SIMD 乘数效应（20 分 + 2 分附加题）

`prog3_mandelbrot_ispc/` 渲染 $1200 \times 800$ 图像（注意与 Prog 1 的 $1600 \times 1200$ 不同！），展示如何用 ISPC（Intel SPMD Program Compiler）同时撬动**单核 8 宽 AVX2** 与**4 核 8 线程多核任务池**。

### 关键机制与架构解剖

#### 1. SPMD 执行模型与两层正交并行

调用一个 ISPC 函数时，并非只启动 1 个标量执行流，而是同步拉起一个由 `programCount`（AVX2 下为 8）个并发程序实例组成的 **Gang**，它们在单核 SIMD 寄存器中锁步执行，各自通过 `programIndex` 区分身份。ISPC 提供两种表达方式：
- **命令式映射**（手动按 `programIndex + i` 步进 `programCount`）：显式指定元素到通道的静态分配；
- **声明式分解**（`foreach (j = 0 ... height, i = 0 ... width)`）：只声明迭代空间相互独立，由编译器自动将迭代打包映射到 SIMD 通道并处理边界掩码。

引入 `launch[numTasks]` 后，形成清晰的双层正交执行架构：

```text
                       ISPC 双层正交并行架构（4 物理核 / 8 硬件线程 × 8-wide AVX2）
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  第 2 层：多核动态任务并行 —— launch[numTasks] mandelbrot_ispc_task(...)                │
│  将 80 个轻量任务推入用户态任务队列，由固定 8 个持久 OS 工作线程动态领取（消除负载失衡）      │
└───────┬──────────────────────────┬──────────────────────────┬──────────────────────────┘
        ▼                          ▼                          ▼
  [Core 0 / HT 0..1]         [Core 1 / HT 0..1]   ...   [Core 3 / HT 0..1]
  执行 Task #k 的 foreach     执行 Task #m 的 foreach      执行 Task #n 的 foreach
        │                          │                          │
        ▼                          ▼                          ▼
  ┌───────────────────┐      ┌───────────────────┐      ┌───────────────────┐
  │ 8-wide AVX2 Gang  │      │ 8-wide AVX2 Gang  │      │ 8-wide AVX2 Gang  │ ← 第 1 层：
  │ [p0|p1|p2|...|p7] │      │ [p0|p1|p2|...|p7] │      │ [p0|p1|p2|...|p7] │   单核 SIMD
  └───────────────────┘      └───────────────────┘      └───────────────────┘
```

#### 2. 定量分析：为什么单核 ISPC 达不到 8×？为什么 `launch[8]` 也不够？

1. **单核 ISPC（无 `--tasks`）实测仅 ~4.5×–5.5×（远低于理论 8×）**：
   - 在 `Makefile` 中，ISPC 以 `--target=avx2-i32x8 --opt=disable-fma` 编译（禁 FMA 是为了与禁用 `-ffp-contract=off` 的 C++ 串行版逐比特对齐，防止分形混沌边界出现 1-ULP 舍入差异导致 `verifyResult` 失败）。
   - 虽然硬件具备 8-wide AVX2，但 `foreach` 沿水平方向每次打包 8 个相邻像素构成一个 Gang；在分形边界处，同一 Gang 内有的像素 5 次逃逸、有的像素跑满 256 次，触发 **SIMD 分支发散**，同时每轮循环的掩码更新与跨通道逃逸测试（`vmovmskps`）额外消耗指令吞吐。对比 View 1 与 View 2（边界细丝占比不同），SIMD 效率差异立即可见。
2. **`launch[2]` 与 `launch[8]` 的双重陷阱**：
   - 默认 `launch[2]` 只切出 2 个任务，最多驱动 2 个逻辑线程，相对单核 ISPC 仅提速 ~1.8×–2.0×（相对串行约 ~9×–11×）；
   - 若机械地把任务数改成硬件线程数 `launch[8]`，由于 `mandelbrot_ispc_task` 按连续行块 `ystart = taskIndex * rowsPerTask` 切分，**会 100% 复现 Prog 1 的中部负载失衡**，总加速比仍卡在 ~20×–24×！
3. **正解：任务过分解（Over-decomposition）**：
   - 将任务数设为硬件线程数的 $5\times\text{--}10\times$（如 `40`、`50` 或 `80`），把图像切成细长条带。ISPC 运行时的 8 个后台工作线程采用**动态任务领取**：算完顶部稀疏条带的核立刻继续领取中部密集条带，将多核负载均衡推至 95%+。
   - 两层正交加速相乘：$\sim 5.2\times\text{ (AVX2 SIMD)} \times \sim 7.2\times\text{ (4C/8T)} \approx \mathbf{37\times > 32\times}$！

#### 3. 附加题精解：10,000 个 ISPC Tasks vs 10,000 个 OS Threads

| 对比维度 | 启动 10,000 个 `std::thread`（OS 线程） | 启动 10,000 个 ISPC `task`（任务抽象） |
| :--- | :--- | :--- |
| **内存与内核资源** | 每个线程分配内核 `task_struct` 与独立调用栈（Linux 默认 8 MB 虚拟地址空间 + 数十 KB 物理页），总计消耗数百 MB 内存甚至触及 `ulimit`/OOM | 每个 task 仅是用户态几十字节的轻量闭包描述符（函数指针 + 参数 + `taskIndex`），10,000 个仅占几百 KB，复用固定 8 个工作线程的栈 |
| **创建与销毁延迟** | 每次创建触发 `clone()` 系统调用陷入内核并修改调度红黑树，总开销可达数百毫秒 | `launch[10000]` 仅在用户态无锁任务队列中批量入队，微秒级完成 |
| **调度与缓存局部性** | OS 抢占式调度在万级就绪线程间频繁**上下文切换**（保存/恢复 YMM 向量寄存器、冲刷 L1/L2 Cache 与 TLB），有效吞吐断崖式下跌 | 工作线程采用非抢占协作式执行，跑完一个 task 再取下一个，**零多余上下文切换**，保持极高 L1/L2 与 TLB 命中率 |
| **适用场景** | 需要独立阻塞 I/O、异步事件响应或抢占式公平调度的长生命周期并发控制流 | 纯计算型、无阻塞依赖的异步数据并行工作单元（与 CUDA Block、Intel TBB、Ray Task 理念一脉相承） |

### 实现策略、整除陷阱与深度思考

官方限定**仅修改 `mandelbrot_ispc_withtasks()`**。而 `mandelbrot_ispc_task` 的行尾计算写成 `uniform int yend = ystart + rowsPerTask;`（没有任何 `min(height, ...)` 保护！），且 `prog3/main.cpp` 中设定 `height = 800`。

> **致命整除陷阱**：如果随手写成 `launch[64]`，则 `rowsPerTask = 800 / 64 = 12`，全部任务只覆盖 $64 \times 12 = 768$ 行，底部 32 行根本不会被计算，直接触发 `verifyResult` 校验失败！必须选取能**整除 800** 且位于过分解甜点区的值（如 `40`、`50`、`80` 或 `100`）。

```c
export void mandelbrot_ispc_withtasks(uniform float x0, uniform float y0,
                                      uniform float x1, uniform float y1,
                                      uniform int width, uniform int height,
                                      uniform int maxIterations,
                                      uniform int output[])
{
    // 选取能整除 height=800 且为硬件线程数 10 倍的细粒度任务数：80 个任务 × 10 行/任务
    // 任务数过少（如 8）负载失衡；过多（如 800）会放大任务入队与同步争用开销
    uniform int numTasks = 80;
    uniform int rowsPerTask = height / numTasks;

    launch[numTasks] mandelbrot_ispc_task(x0, y0, x1, y1,
                                          width, height,
                                          rowsPerTask,
                                          maxIterations,
                                          output);
}
```

<details class="problem-details">
<summary>延伸问答（爱思考的学生之问）：为什么 ISPC 不把 <code>foreach</code> 和 <code>launch</code> 合并成同一种抽象？</summary>
<div class="details-body" markdown="1">

理论上编译器确实可以把一个大 `foreach` 自动切给多核再切给 SIMD，但系统工程实践中有四条硬理由要求显式分层：
1. **同步与跨通道通信代价天壤之别**：同一 `foreach` Gang 内的 8 条通道在同一核心的寄存器内锁步执行，支持单周期级跨通道归约/混洗（`reduce_add`、`shuffle`、`broadcast`），不产生任何总线流量；而跨核 `task` 完全异步，同步必须付出昂贵的共享内存一致性与 `sync` 栅栏代价。
2. **缓存局部性与伪共享控制**：程序员通过 `launch` 显式控制粗粒度数据分块（例如每个 task 独占连续 10 行），既保证核心私有 L1/L2 的空间局部性，又彻底避免跨核写入同一 Cache Line。
3. **静态编译展开 vs 运行期动态调度**：`foreach` 在编译期静态映射为定宽 SIMD 指令，零调度开销；`launch` 依赖运行期线程池与工作队列，只应在工作量足以摊薄派发开销的粗粒度外层启用。
4. **外层并发组合性（Composability）**：允许已拥有自有线程池的 C++ 宿主程序（如游戏引擎、数据库执行器或 OpenMP/TBB）直接调用纯单核 SIMD 的 ISPC 函数，避免“外层多线程 + 内层再起线程池”的嵌套超额订阅（Nested Oversubscription）。

</div>
</details>

---

## Program 4：迭代 `sqrt` 的分支发散极值与手写 AVX2（15 分 + 2 分附加题）

![sqrt 在 (0, 3) 区间以初值 1.0 运行牛顿迭代时的收敛步数曲线：x=1.0 处为 0 次迭代，越靠近 0 或 3 迭代次数越多，在 x 趋近 3 时达到最高峰](/assets/images/asst1_sqrt_graph.jpg)

`prog4_sqrt/` 对 $N = 20{,}000{,}000$ 个浮点数（数组大小 $80\text{ MB}$）求平方根。它通过牛顿法求解方程 $f(g) = \frac{1}{g^2} - x = 0$ 以避免昂贵的浮点除法，迭代更新公式为：

$$g_{k+1} = g_k - \frac{g_k^{-2} - x}{-2 g_k^{-3}} = \frac{1}{2}\left(3 g_k - x g_k^3\right)$$

当误差 $|g^2 x - 1| \le 10^{-5}$ 时停止迭代，并输出 $x \cdot g_\infty = x \cdot x^{-1/2} = \sqrt{x}$。

### 关键机制与三种输入的定量剖析

1. **默认随机输入（$x \sim \text{Uniform}(0.001, 2.999)$）**：
   - **单核 ISPC（无 tasks）**：约 **4.0×–5.0×**。8 条 AVX2 通道独立随机抽样，迭代步数在 0 到 ~20 之间剧烈波动，组内最慢通道拖累造成约 35%–45% 的 SIMD 效率折损。
   - **多核 ISPC（64 tasks）**：叠加 4C/8T 多核扩展（~6×–7×），总加速比约 **25×–33×**。
2. **构造最大化加速比的输入**：将全部元素设为 `values[i] = 2.998f`（收敛区间内接近 3.0 的极值）。
   - **常见误区——为何不能全设为 `1.0f`？** 虽然全 `1.0f` 也零分支发散，但 `|1*1*1 - 1| = 0 <= kThreshold`，**`while` 循环执行 0 次**！程序退化为纯数组搬运（类似 `saxpy`），瞬间跌入 DRAM 带宽受限区（Memory-Bound），单核与多核加速比极惨（仅 ~1.5×–3×）。
   - **为何全 `2.998f` 同时拉满 SIMD 与多核加速比？**
     - **SIMD 维度（逼近 ~6.5×–7.5×）**：所有 8 条通道以完全相同的约 18–20 轮牛顿迭代同步收敛、同步退出，分支发散归零，通道利用率 **100%**；
     - **多核维度（相对单核再获 ~6.5×–7.5×，总计突破 ~40×–50×）**：每元素执行约 20 轮 × ~7 FLOP/轮 $\approx 140\text{ FLOPs}$，仅搬运 8 B（读 `values` + 写 `output`，计入 RFO 亦仅 12 B），算术强度高达 **11.7–17.5 FLOP/B**，彻底推入 **Compute-Bound** 区间，完美掩盖 80 MB 数组的 DRAM 访存延迟！
3. **构造最小化无 task ISPC 加速比的输入（触发负优化 < 1.0×）**：
   利用 `--target=avx2-i32x8` 的 8 宽打包规律，构造周期为 8 的对抗模式：
   ```cpp
   values[i] = (i % 8 == 0) ? 2.998f : 1.0f;
   ```
   核算每 8 个连续元素的真实计算量：
   - **串行标量版**：1 个元素执行 ~20 轮迭代，其余 7 个元素执行 **0 轮** $\implies$ 总计仅 **20 次标量迭代**；
   - **8-wide ISPC 版**：这 8 个元素恰好装进同一个 AVX2 向量寄存器！Lane 0 需要 20 轮，Lane 1–7 需要 0 轮，锁步执行强迫整个向量跑满 **20 次向量迭代**（有效通道利用率跌至 $1/8 = 12.5\%$），并且每轮还要额外执行掩码比较（`vcmpps`）、条件混合（`vblendvps`）与退出检测（`vmovmskps`）！
   - **实测结果**：单核 ISPC 的总指令数与关键路径延迟全面劣于标量版，加速比暴跌至 **~0.75×–0.90×（比串行还慢！）**。

### 附加题参考实现：手写 AVX2 + FMA3 `sqrtAVX2`

`prog4_sqrt/Makefile` 已默认开启 `-O3 -march=native`，在 `main.cpp` 引入 `<immintrin.h>` 即可直接编译运行，性能通常持平甚至小幅超越 ISPC 生成的二进制代码：

```cpp
#include <immintrin.h>

void sqrtAVX2(int N, float initialGuess, float values[], float output[]) {
    const __m256 vThreshold = _mm256_set1_ps(0.00001f);
    const __m256 vOne       = _mm256_set1_ps(1.0f);
    const __m256 vThree     = _mm256_set1_ps(3.0f);
    const __m256 vHalf      = _mm256_set1_ps(0.5f);
    const __m256 vInitGuess = _mm256_set1_ps(initialGuess);
    // 符号位掩码 0x80000000 (-0.0f)：配合 andnot 单周期清除符号位，无分支实现 fabs()
    const __m256 vSignBit   = _mm256_set1_ps(-0.0f);

    int i = 0;
    for (; i + 8 <= N; i += 8) {
        __m256 vx     = _mm256_loadu_ps(values + i);
        __m256 vguess = vInitGuess;

        // error = |guess * guess * x - 1.0f|
        __m256 vgg   = _mm256_mul_ps(vguess, vguess);
        __m256 verr  = _mm256_andnot_ps(vSignBit, _mm256_fmsub_ps(vgg, vx, vOne));
        __m256 vmask = _mm256_cmp_ps(verr, vThreshold, _CMP_GT_OQ);

        while (_mm256_movemask_ps(vmask) != 0) {
            // next = (3.0f * guess - x * guess^3) * 0.5f
            __m256 vg3   = _mm256_mul_ps(vgg, vguess);
            __m256 vnum  = _mm256_fnmadd_ps(vx, vg3, _mm256_mul_ps(vThree, vguess));
            __m256 vnext = _mm256_mul_ps(vnum, vHalf);

            // 仅更新未收敛通道，防止已收敛通道继续迭代引发冗余或舍入漂移
            vguess = _mm256_blendv_ps(vguess, vnext, vmask);

            vgg   = _mm256_mul_ps(vguess, vguess);
            verr  = _mm256_andnot_ps(vSignBit, _mm256_fmsub_ps(vgg, vx, vOne));
            vmask = _mm256_cmp_ps(verr, vThreshold, _CMP_GT_OQ);
        }

        _mm256_storeu_ps(output + i, _mm256_mul_ps(vx, vguess));
    }

    // 处理 N % 8 != 0 的标量尾部
    for (; i < N; ++i) {
        float x = values[i], guess = initialGuess;
        float error = fabs(guess * guess * x - 1.f);
        while (error > 0.00001f) {
            guess = (3.f * guess - x * guess * guess * guess) * 0.5f;
            error = fabs(guess * guess * x - 1.f);
        }
        output[i] = x * guess;
    }
}
```

**细节亮点**：`vgg` 在每轮末已算完 `vguess * vguess`，下一轮直接复用 `vgg * vguess` 得 `vg3`，每轮省下 1 条向量乘法指令；同时 `_mm256_fmsub_ps` 与 `_mm256_fnmadd_ps` 利用 Kaby Lake 双端口 FMA3 压缩关键路径延迟。

---

## Program 5：BLAS `saxpy`、Roofline 带宽墙与写分配消除（10 分 + 附加题）

`prog5_saxpy/` 对 $N = 20{,}000{,}000$ 个单精度元素执行 `result[i] = scale * X[i] + Y[i]`。单个数组即占 $80\text{ MB}$，三个数组合计 $240\text{ MB}$，远超 i7-7700K 的 8 MB 共享 L3 缓存。它完全无分支、规则访存、天然数据并行——却在开启 64 个多核 ISPC tasks 后几乎毫无加速（仅 **~1.05×–1.20×**）。

### 关键机制与数学推导

#### 1. 附加题揭秘：为何 `TOTAL_BYTES = 4 * N * sizeof(float)` 而非 `3`？

表面上看每个元素只读 `X[i]`（4B）、读 `Y[i]`（4B）、写 `result[i]`（4B），共 12 字节。但在 x86 标准的 **Write-Back + Write-Allocate（写回 + 写分配）** 缓存策略下，向不在缓存中的 `result[i]` 执行普通写指令会触发 **Write Miss**：

```text
普通写指令 (vmovups) 执行 result[i] = scale * X[i] + Y[i] 时的真实 DRAM 总线流量：
  1. Load  X[i]      ──► DRAM Read  64B Cache Line（摊销 4 B/elem）
  2. Load  Y[i]      ──► DRAM Read  64B Cache Line（摊销 4 B/elem）
  3. Store result[i] ──► Write Miss! 触发 RFO (Read-For-Ownership / BusRdX)：
                         先从 DRAM 把旧的 64B 缓存行完整读入 L1（摊销 4 B/elem）!
  4. 后续 Cache 驱逐  ──► 修改后的脏缓存行被换出 L3，写回 DRAM（摊销 4 B/elem）
───────────────────────────────────────────────────────────────────────────────
实际 DRAM 总搬运量 = 4 + 4 + 4 (RFO) + 4 (Write-Back) = 16 Bytes / element!
```

硬件之所以必须发 RFO 预读旧行，是因为缓存的最小一致性与有效位跟踪粒度是 **64 字节** 而非 4 字节——在执行第一条局部写指令时，控制器无法预知软件稍后会覆写整条 64B 行，必须先读入旧数据以保证行内其余字节不损坏。这正是 `main.cpp` 第 35 行写 `4 * N * sizeof(float)` 的微架构依据。

#### 2. Roofline 模型证明：为何多线程无法带来线性加速？

代入 i7-7700K 的屋顶参数（持续 DRAM 带宽 $\text{BW} \approx 28\text{ GB/s}$，算力峰值 $537.6\text{ GFLOP/s}$）：

1. **算术强度（Arithmetic Intensity）**：
   $$I_{\text{naive}} = \frac{2\text{ FLOPs}}{16\text{ Bytes}} = \mathbf{0.125\text{ FLOP/Byte}}$$
2. **Roofline 性能硬墙**：
   $$\text{Perf}_{\max} = \min\!\big(537.6\text{ GFLOP/s},\; 28\text{ GB/s} \times 0.125\big) = \mathbf{3.5\text{ GFLOP/s}}$$
   芯片超过 **99.3%** 的浮点算力处于闲置状态！
3. **单核饱和效应**：单个物理核心凭借 AVX2 向量发射、硬件流式预取器（Hardware Stream Prefetcher）与约 10 个未完成访存槽位（LFB, Line Fill Buffers），已经足以把双通道 DDR4 内存控制器打到 **80%–90%** 饱和度。启动 64 个 tasks 调用全部 4 核 8 线程，共享的仍是同一组片外内存通道，至多把最后 10%–20% 的内存控制器并发度吃满（实测加速比 ~1.05×–1.20×），**绝对不可能通过常规重构获得近线性多核加速**。

#### 3. 开放附加题：用 Non-Temporal Streaming Store 斩断 RFO 流量

既然 `result[]` 在写入后短期内不会被再次读取（无时间局部性），x86 AVX2 提供了**非临时流式存储指令** `_mm256_stream_ps`（汇编 `vmovntps`）：
- 数据绕过 L1/L2/L3 缓存，直接写入核心内的 **写合并缓冲（Write-Combining Buffer, WCB）**；
- 攒满整条 64B 后整行直接刷入 DRAM，**彻底跳过 RFO 读流量**，且不再污染缓存去驱逐有用的 `X`/`Y` 预取行；
- 每元素真实 DRAM 搬运量从 $16\text{ B}$ 降至物理下界 $12\text{ B}$，理论带宽天花板直接抬高 $16 / 12 = \mathbf{1.333\times}$（叠加 4 个物理核打满内存控制器，实测端到端相对单核 `saxpy_ispc` 可达 **~1.35×–1.55×**）。

### 参考实现与微架构陷阱

```cpp
#include <immintrin.h>
#include <thread>
#include <vector>
#include <cstdint>

void saxpyStreamWorker(int start, int end, float scale,
                       const float* X, const float* Y, float* result) {
    int i = start;

    // 1. 标量前导：推进至 result + i 满足 32 字节严格对齐（_mm256_stream_ps 硬性要求！）
    while (i < end && (reinterpret_cast<uintptr_t>(result + i) & 31) != 0) {
        result[i] = scale * X[i] + Y[i];
        ++i;
    }

    // 2. 主体循环：AVX2 FMA + Non-Temporal Store（消除 RFO 读流量，不污染缓存）
    __m256 vscale = _mm256_set1_ps(scale);
    for (; i + 8 <= end; i += 8) {
        __m256 vx = _mm256_loadu_ps(X + i);
        __m256 vy = _mm256_loadu_ps(Y + i);
        __m256 vr = _mm256_fmadd_ps(vscale, vx, vy);
        _mm256_stream_ps(result + i, vr);
    }

    // 3. 标量收尾
    for (; i < end; ++i) {
        result[i] = scale * X[i] + Y[i];
    }

    // 4. 内存屏障：非临时写为弱序存储，必须用 sfence 确保后续验证读看到全部结果
    _mm_sfence();
}

void saxpyOptimized(int N, float scale, const float* X, const float* Y, float* result) {
    // 4 个物理核已足以打满双通道 DDR4；启用 8 超线程反而争抢 WCB 写合并缓冲槽位
    const int numThreads = 4;
    std::vector<std::thread> workers;
    int chunk = N / numThreads;
    for (int t = 1; t < numThreads; ++t) {
        int s = t * chunk;
        int e = (t == numThreads - 1) ? N : s + chunk;
        workers.emplace_back(saxpyStreamWorker, s, e, scale, X, Y, result);
    }
    saxpyStreamWorker(0, chunk, scale, X, Y, result);
    for (auto& w : workers) w.join();
}
```

**调试陷阱**：
- `_mm256_stream_ps` 要求目标指针**严格 32 字节对齐**，否则直接触发 `SIGSEGV`（General Protection Fault），标量前导对齐循环不可或缺；
- 非临时存储不服从 x86 默认 TSO 强写序，离开工作函数前必须执行 `_mm_sfence()`；
- 在 30 GB/s 主存带宽下，无复用的独立三数组流式 `saxpy` 物理理论下界为 $(20\text{M} \times 12\text{ B}) / (30\text{ GB/s}) = 8.0\text{ ms}$——任何优化都无法突破这条热力学般的硬件底线。

---

## Program 6：K-Means 性能剖析与热点系统化消除（15 分）

![K-Means 对 100 维百万点数据集经 PCA 降维至 2D 的初始状态（左）与收敛状态（右）对比，红星表示聚类质心](/assets/images/asst1_kmeans.jpg)

Program 6 模拟真实工程中的性能调优闭环：官方给你一份完全正确但很慢的 K-Means 代码，要求在不改变算法语义与函数接口、且**仅允许并行化一个函数**的前提下，实现 **$\ge 2.1\times$** 的端到端加速，并在报告中完整呈现“测量 $\to$ 提出假设 $\to$ 改动验证”的因果链条。（注：使用 `python3 plot.py` 校验聚类图时，由于 100 维空间经 PCA 投影到 2D 存在几何失真，个别点在 2D 图上看似离另一质心更近属于正常现象，只要整体聚类形态与基线一致即正确。）

### 第一步：插桩剖析与数据尺度诊断

在 `kMeansThread()` 的 `while` 循环内，用 `CycleTimer::currentSeconds()` 分别累加 `computeAssignments`、`computeCentroids`、`computeCost` 三阶段耗时，并审视 `data.dat` 的真实超参数（$M = 1{,}000{,}000,\; N = 100,\; K = 3$，`double` 精度 8 B）：

| 关键数据结构 / 子函数 | 内存体积 / 调用次数 | 典型基线占比 | 硬件层级定位 |
| :--- | :--- | :---: | :--- |
| `data[M * N]` | $10^6 \times 100 \times 8\text{ B} = \mathbf{800\text{ MB}}$ | — | 远超 8 MB L3，每次遍历必走 DRAM |
| `clusterCentroids[K * N]` | $3 \times 100 \times 8\text{ B} = \mathbf{2.4\text{ KB}}$ | — | **完整常驻 32 KB L1d Cache！** |
| `computeAssignments` | 调用 $M \times K = 3 \times 10^6$ 次 `dist()` | **~70%–75%** | 绝对第一热点（唯一并行化目标） |
| `computeCost` | 调用 $M = 1 \times 10^6$ 次 `dist()` | **~22%–25%** | 不可并行化的串行大头（Amdahl 瓶颈） |
| `computeCentroids` | 仅做 $M \times N$ 次加法累加 | **~2%–4%** | 几乎可忽略 |

### 第二步：三层隐蔽性能杀手逐级拔除

#### 杀手 1：`dist()` 中的 `pow(..., 2)` 与冗余 `sqrt()`

原版 `dist()` 内层写的是 `accum += pow((x[i] - y[i]), 2);`。未开 `-ffast-math` 时，调用 `libm` 的通用 `pow(double, 2)` 会阻碍编译器将 100 维点积内循环自动向量化为 AVX2 4-wide `double` FMA，并引入极高的函数调用与分支开销。
- 改为 `double diff = x[i] - y[i]; accum += diff * diff;` 后，配合 `Makefile` 既有的 `-O3 -march=native`，GCC 自动生成紧凑的 AVX2 向量化归约——**这一行改动同时大幅加速了 `computeAssignments` 和无法并行化的 `computeCost`**！
- 进一步观察：`computeAssignments` 仅需比较距离大小以挑出最近质心。由于 $\sqrt{u}$ 在 $[0, +\infty)$ 上严格单调递增，在 `computeAssignments` 中改用平方距离 `distSq()` 数学上完全等价，每轮立省 $3{,}000{,}000$ 次高延迟的 `vsqrtsd` 指令！（注意：`computeCost` 仍必须调用带 `sqrt()` 的真实 L2 `dist()`，以严格保证 `stoppingConditionMet` 的 `epsilon` 收敛判据不变。）

#### 杀手 2：循环次序反置导致的 3 倍 DRAM 流量放大

观察框架代码 `computeAssignments` 的双层循环顺序：

```cpp
for (int k = args->start; k < args->end; k++) {    // 外层：K = 3
  for (int m = 0; m < args->M; m++) {              // 内层：M = 1,000,000（800 MB!）
    double d = dist(&data[m * N], &centroids[k * N], N);
    if (d < minDist[m]) { minDist[m] = d; assignments[m] = k; }
  }
}
```

每换一个质心 $k$，都要把 **800 MB 的 `data` 完整重扫一遍**，每轮总 DRAM 读取量高达 $3 \times 800\text{ MB} = \mathbf{2.4\text{ GB}}$，还额外分配/读写 8 MB 的堆数组 `minDist[M]`！

**循环重排（Loop Interchange）**：把 `m` 放外层、`k` 放内层：
- 仅 **2.4 KB** 的全部 3 个质心牢牢驻留在 32 KB L1d 缓存中；
- 每个样本点（$100 \times 8\text{ B} = 800\text{ B}$）从 DRAM 读入 L1d 后，立刻与 3 个质心全部算完距离再释放，**DRAM 读流量直降 3×（$2.4\text{ GB} \to 800\text{ MB}$）**；
- 彻底删除 `new double[M]`，`minDistSq` 退化为单标量寄存器变量！

#### 杀手 3：识破框架里的“并行轴诱饵”——沿 $M$ 并行而非沿 $K$ 并行

框架特意在 `WorkerArgs` 中预设 `args.start = 0; args.end = K;`——这是一个经典的**工程误导陷阱**：
- $K = 3$ 最多只能开 3 个线程，且多条线程同时读写同一 `clusterAssignments[m]` 与 `minDist[m]` 会立刻造成数据竞争（Data Race）；
- **正确策略**：严格遵守“只并行化一个函数”的规则，对占比 75% 的 `computeAssignments` **沿样本轴 $M$（$10^6$）做 8 线程连续分块并行**。每条线程独占区间 `[mStart, mEnd)`，只读共享 `data` 与 `clusterCentroids`，独占写 `clusterAssignments[mStart .. mEnd-1]`，**零锁、零原子操作、零伪共享**！

> **Amdahl 定律检验**：若不做 `pow` 优化，单靠 8 线程并行化占 75% 的 `computeAssignments`，理论天花板仅 $1 / (0.25 + 0.75/8) = 2.91\times$；而先用 `diff * diff` 压扁串行 `computeCost`，再叠加循环重排砍掉 2/3 DRAM 流量与 8 线程并行，实测端到端加速比可达 **4.5×–6.0×**，轻松翻倍超越 2.1× 达标线。

### 完整参考实现与迭代提速实证

以下 `kmeansThread.cpp` 严格保留 `stoppingConditionMet` 与 `kMeansThread` 签名，且仅对 `computeAssignments` 引入 `std::thread`：

```cpp
#include <algorithm>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <thread>

#include "CycleTimer.h"

using namespace std;

static constexpr int NUM_THREADS = 8;

typedef struct {
  int start, end; // 复用为样本分块区间 [start, end)
  double *data;
  double *clusterCentroids;
  int *clusterAssignments;
  double *currCost;
  int M, N, K;
} WorkerArgs;

// NOTE: DO NOT MODIFY THIS FUNCTION!!!
static bool stoppingConditionMet(double *prevCost, double *currCost,
                                 double epsilon, int K) {
  for (int k = 0; k < K; k++) {
    if (abs(prevCost[k] - currCost[k]) > epsilon)
      return false;
  }
  return true;
}

// 平方距离辅助函数：消除 pow() 并解锁 -O3 -march=native 的 AVX2 自动向量化
static inline double distSq(const double *__restrict__ x,
                            const double *__restrict__ y, int nDim) {
  double accum = 0.0;
  for (int i = 0; i < nDim; i++) {
    double diff = x[i] - y[i];
    accum += diff * diff;
  }
  return accum;
}

// 严格保持 L2 距离语义，供 computeCost 及外部调用使用
double dist(double *x, double *y, int nDim) {
  return sqrt(distSq(x, y, nDim));
}

// 单线程工作块：外层 m、内层 k（2.4KB 质心常驻 L1d，800MB data 仅扫 1 遍，零堆分配）
static void computeAssignmentsWorker(WorkerArgs *const args) {
  const int N = args->N;
  const int K = args->K;
  const double *data = args->data;
  const double *centroids = args->clusterCentroids;
  int *assignments = args->clusterAssignments;

  for (int m = args->start; m < args->end; m++) {
    const double *point = &data[m * N];
    double minDistSq = 1e30;
    int bestK = -1;

    for (int k = 0; k < K; k++) {
      double d2 = distSq(point, &centroids[k * N], N);
      if (d2 < minDistSq) {
        minDistSq = d2;
        bestK = k;
      }
    }
    assignments[m] = bestK;
  }
}

// 唯一并行化函数：沿样本轴 M 切分为 NUM_THREADS 块
void computeAssignments(WorkerArgs *const args) {
  std::thread workers[NUM_THREADS];
  WorkerArgs threadArgs[NUM_THREADS];

  int chunk = args->M / NUM_THREADS;
  for (int t = 0; t < NUM_THREADS; t++) {
    threadArgs[t] = *args;
    threadArgs[t].start = t * chunk;
    threadArgs[t].end = (t == NUM_THREADS - 1) ? args->M : (t + 1) * chunk;
  }

  for (int t = 1; t < NUM_THREADS; t++) {
    workers[t] = std::thread(computeAssignmentsWorker, &threadArgs[t]);
  }
  computeAssignmentsWorker(&threadArgs[0]);

  for (int t = 1; t < NUM_THREADS; t++) {
    workers[t].join();
  }
}

void computeCentroids(WorkerArgs *const args) {
  int *counts = new int[args->K];
  for (int k = 0; k < args->K; k++) {
    counts[k] = 0;
    for (int n = 0; n < args->N; n++) {
      args->clusterCentroids[k * args->N + n] = 0.0;
    }
  }
  for (int m = 0; m < args->M; m++) {
    int k = args->clusterAssignments[m];
    double *centroid = &args->clusterCentroids[k * args->N];
    const double *point = &args->data[m * args->N];
    for (int n = 0; n < args->N; n++) {
      centroid[n] += point[n];
    }
    counts[k]++;
  }
  for (int k = 0; k < args->K; k++) {
    counts[k] = max(counts[k], 1);
    double invCount = 1.0 / counts[k];
    for (int n = 0; n < args->N; n++) {
      args->clusterCentroids[k * args->N + n] *= invCount;
    }
  }
  delete[] counts;
}

void computeCost(WorkerArgs *const args) {
  double *accum = new double[args->K];
  for (int k = 0; k < args->K; k++) {
    accum[k] = 0.0;
  }
  for (int m = 0; m < args->M; m++) {
    int k = args->clusterAssignments[m];
    accum[k] += dist(&args->data[m * args->N],
                     &args->clusterCentroids[k * args->N], args->N);
  }
  for (int k = args->start; k < args->end; k++) {
    args->currCost[k] = accum[k];
  }
  delete[] accum;
}

void kMeansThread(double *data, double *clusterCentroids, int *clusterAssignments,
                  int M, int N, int K, double epsilon) {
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

**典型迭代提速轨迹（可直接作为实验报告结构）**：
1. **基线**：1.00×（`computeAssignments` 占 ~73%，`computeCost` 占 ~24%）；
2. **消除 `pow()` + `distSq()`**：总提速跃升至 **~2.0×–2.5×**（同时大幅削减了单线程 `computeCost`）；
3. **循环重排（`m` 在外、`k` 在内，删 `minDist[M]`）**：砍掉 2/3 DRAM 扫描，累计提速至 **~2.8×–3.3×**；
4. **`computeAssignments` 沿 $M$ 启用 8 线程**：累计总提速达到 **~4.5×–6.0×**（此时新瓶颈已转移至受规则限制保持单线程的 `computeCost` 与 DRAM 带宽）。

**合规与调试清单**：
- 严禁修改 `stoppingConditionMet`、严禁改变 `kMeansThread` 函数签名、严禁同时并行化 `computeAssignments` 和 `computeCost`；
- 切勿在 `computeCost` 中偷省 `sqrt()`，否则 `currCost` 量级平方放大，导致 `abs(prevCost[k] - currCost[k]) > epsilon` 收敛条件彻底改变；
- 记得在 `prog6_kmeans/` 目录下建立软链接 `ln -s /afs/ir.stanford.edu/class/cs149/data/data.dat ./data.dat`，不要把 800 MB 数据文件误打包提交。

---

## 互动实验与高阶工程自测题

### 互动推演：用 Amdahl × SIMD 计算器量化 Asst 1 性能上限

拖动下方计算器的三个滑块（可并行比例 $p$、核心/线程数 $C$、SIMD 宽度 $W$），对照 Asst 1 中的三个关键场景完成参数验证：

<div data-widget="cs149-amdahl-simd"></div>

1. **实验 A（验证 Prog 3 目标 > 32×）**：将滑块调至 $p = 99\%$、$C = 8$（代表 4 核 8 超线程）、$W = 8$（AVX2）。观察理论并行度 $C \times W = 64\times$，即便只有 $1\%$ 的串行派发/同步残留，Amdahl 实际加速比就会从 $64\times$ 跌至 **$39.26\times$**——这正是为何 Prog 3 实测落在 35×–40× 区间。
2. **实验 B（验证 Prog 6 仅并行 `computeAssignments` 的天花板）**：将滑块调至 $p = 75\%$、$C = 8$、$W = 1$（暂不计 SIMD 变化）。观察到绝对渐近上限仅为 $1 / (1 - 0.75) = \mathbf{4.0\times}$，8 线程实际加速仅 **$2.91\times$**！直观证明了为什么必须用 `diff * diff` 同步优化占 25% 的串行 `computeCost`。
3. **实验 C（体会串行短板的毁灭性）**：固定 $C = 16, W = 8$（理论 $128\times$），将 $p$ 从 $100\%$ 微调至 $95\%$。硬件并行效率瞬间从 $100\%$ 暴跌至 **$13.6\%$**（实际加速仅 $17.4\times$），这就是并行系统设计的黄金准则——**先消串行与失衡，再堆核数**。

### 高阶工程自测思考题

<details class="problem-details">
<summary>自测题 1（Prog 1 缓存一致性）：如果把静态单行交错改成“按 4 行分块交错”或“按单像素交错”，性能会如何分化？</summary>
<div class="details-body" markdown="1">

- **按 4 行分块交错（`row += 4 * numThreads`）**：性能与单行交错几乎持平（同样达 **7×–7.8×**）。每行 6400 字节为 64B Cache Line 的整数倍，零伪共享；4 行块仅占图像高度 1200 的 $0.33\%$，空间采样粒度依然足够细，负载高度均衡。
- **按单像素交错（`col = tid; col += numThreads`）**：性能**灾难性暴跌**！原因有二：
  1. **剧烈伪共享（False Sharing）**：相邻 8 个线程写入的 8 个 `int`（共 32 字节）全部落在**同一条 64 字节 L1d 缓存行**中，每写一个像素就会触发 MESI 写失效事务（`BusRdX`），引发跨核总线乒乓风暴；
  2. **破坏写合并与硬件预取**：每个线程的写地址步长变为 32 字节，无法连续填满整条缓存行，大幅拉低访存效率。

</div>
</details>

<details class="problem-details">
<summary>自测题 2（Prog 4 计算/访存反转）：为什么将 <code>sqrt</code> 输入全设为 <code>2.998f</code> 后，不仅单核 SIMD 加速比上升，连“多核相对单核”的加速比也显著上升？</summary>
<div class="details-body" markdown="1">

核心原因是**算术强度跨越了 Roofline 拐点**：
- 当输入为默认随机值时，数组里大量元素接近 `1.0f`，只需 1–4 轮迭代就退出，平均算术强度较低；启用 4 核 8 线程扫描总计 160 MB（`values` + `output`）的数组时，部分区间会短暂撞上 ~28 GB/s 的 DRAM 带宽墙，压低了多核相对单核的扩展倍数。
- 当全部输入设为 `2.998f` 时，每个元素都稳定执行约 20 轮牛顿迭代，单元素浮点计算量跃升至 ~140 FLOPs，算术强度推高至 **11.7–17.5 FLOP/B**，完全将内核锁定在 **Compute-Bound** 区域。此时 DRAM 访存时间相对庞大的计算耗时几乎可以忽略，因此不仅单核 SIMD 达到 100% 通道利用率，多核相对单核的扩展性也从带宽拖拽中彻底解放，趋近 4C/8T 的算力上限！

</div>
</details>

<details class="problem-details">
<summary>自测题 3（Prog 5 缓存层级跃迁）：如果把 <code>saxpy</code> 的数组长度 <code>N</code> 从 20,000,000 缩小到 200,000，多核 ISPC tasks 还会没有加速比吗？</summary>
<div class="details-body" markdown="1">

**会重新出现显著的多核加速比！**
- 当 $N = 200{,}000$ 时，单个数组大小仅为 $200{,}000 \times 4\text{ B} = 800\text{ KB}$，三个数组（`X`、`Y`、`result`）总计仅 **2.4 MB**，**完全能够常驻 8 MB 共享 L3 缓存**（且分块到 4 个核后，工作集进一步逼近每核私有的 256 KB L2 缓存）。
- 此时数据不再经过仅 ~28 GB/s 的片外共享 DRAM 总线，而是由每核独立的 L1/L2 端口（单核 > 100 GB/s）及 L3 切片环网（聚合 > 200 GB/s）并行供给。随着核心数增加，聚合片上带宽近似线性放大，多核加速比随之重现（但若 $N$ 继续缩小至几千，ISPC task 入队与 `sync` 同步开销又会反超计算耗时，导致加速比再次回落）。

</div>
</details>

<details class="problem-details">
<summary>自测题 4（Prog 6 架构泛化）：如果某真实生产数据集的规模变为 <code>M = 100,000, N = 100, K = 64</code>，循环重排与并行策略是否仍然成立？</summary>
<div class="details-body" markdown="1">

先按第一性原理重新核算缓存占用与并行轴：
- `data` 体积：$10^5 \times 100 \times 8\text{ B} = \mathbf{80\text{ MB}}$（依然远超 8 MB L3，必走 DRAM）；
- `clusterCentroids` 体积：$64 \times 100 \times 8\text{ B} = \mathbf{51.2\text{ KB}}$（**略超 32 KB L1d，但完整装入 256 KB L2 Cache！**）。
- **结论**：
  1. **外层 `m`、内层 `k` 的循环重排不仅依然成立，而且收益从 3× 暴涨至 64×**（避免将 80 MB `data` 反复从 DRAM 扫 64 遍，节省 $63 \times 80\text{ MB} \approx 5\text{ GB}$ 的主存读流量）！
  2. **并行轴仍应选 $M$ 而非 $K$**：沿 $M$ 分块每个线程独占输出 `clusterAssignments[m]`，彻底无写冲突与归约同步；若沿 $K=64$ 并行，每条线程必须维护私有的局部 `minDist[M]` 再做跨线程归约，既增加内存带宽又引入额外同步。
  3. **进阶微调（Cache Blocking）**：若 $K$ 增大到令质心超 L1d，可在 `m` 维外加一层小分块（如每次取 $B_m = 16$ 个样本点与全部 $K$ 个质心做分块矩阵乘风格的内积计算，复用每个质心从 L2 读入 L1d 的流量），这正是通往 [Lecture 06 缓存分块](../lec06-perfopt2/) 与 GEMM 优化的核心桥梁！

</div>
</details>

---

### 延伸阅读与下一站衔接

- **ISPC 设计哲学必读**：ISPC 共同作者 Matt Pharr 的长文 [The story of ispc](https://pharr.org/matt/blog/2018/04/30/ispc-all) 深刻阐明了“为何通用语言难以全自动并行化，以及限制语言抽象边界如何换取确定性极致性能”。
- **知识体系衔接**：完成本实验后，建议结合 [Lecture 05：负载均衡与工作窃取](../lec05-perfopt1/) 与 [Lecture 06：局部性与伪共享](../lec06-perfopt2/) 巩固调度与缓存理论，随后进入 [Assignment 2：手写高性能线程池与异步 DAG 任务运行时](../lab-asst2/)，亲手实现类似 ISPC 底层 `tasksys` 的多线程任务调度引擎。
