Stanford CS149 Assignment 1 是将**多核 SMT、SIMD 向量化与 Roofline 内存带宽模型**从理论公式落地到真实硅片性能测量的关键实战。六个程序环环相扣：从显式多线程的负载均衡（Prog 1），到掩码 SIMD 硬件执行机制（Prog 2），再到多核 × SIMD 乘数效应（Prog 3）与分支发散极值（Prog 4），随后遭遇 Roofline 内存带宽硬墙（Prog 5），最终在真实百万级数据聚类任务中完成完整的性能剖析与热点消除闭环（Prog 6）。

## 全局实验图谱与硬件性能天花板

在分析任何加速比之前，必须先建立目标硬件（Stanford `myth` 节点：**Intel Core i7-7700K，Kaby Lake 微架构**）的定量屋顶模型（Roofline）参数基线：

| 硬件维度 | Intel Core i7-7700K 实测/规格参数 | 对 Asst 1 实验的直接制约 |
| :--- | :--- | :--- |
| **物理核 / 逻辑线程** | 4 物理核心，每核 2 路 SMT（Hyper-Threading），共 **8 个硬件线程** | 多线程纯算力扩展：物理核提供 $4\times$，SMT 隐藏流水线延迟可推高至 **$7\times\text{--}7.8\times$**；超过 8 线程触发 OS 抢占 |
| **SIMD 向量宽度** | 256-bit **AVX2**（每核心 2 个 256-bit FMA 端口），单指令 **8 个 FP32** | 单核 SIMD 理论峰值相对标量约 **$8\times$**（受限于标量吞吐与分支掩码发散，实际通常 $4.5\times\text{--}7.5\times$） |
| **多核 × SIMD 联合算力** | $4\text{ cores} \times 4.2\text{ GHz} \times 2\text{ FMA} \times 8\text{ lanes} \times 2\text{ FLOP} \approx \mathbf{537.6\text{ GFLOP/s}}$ | Prog 3/4 等计算密集型内核的联合加速比可轻松突破 **$32\times\text{--}40\times$** |
| **片上缓存层级** | L1d：32 KB/核（64B Cache Line）；L2：256 KB/核；L3：8 MB 共享 | `saxpy`（单数组 80 MB）与 `K-Means`（`data` 800 MB）均远超 L3，必然直接暴露主存带宽瓶颈 |
| **主存 DRAM 带宽** | 双通道 DDR4-2400，理论 $38.4\text{ GB/s}$，实测持续带宽约 **$25\text{--}30\text{ GB/s}$** | Roofline 拐点（Ridge Point）$I^* \approx 18\text{--}21\text{ FLOP/B}$；`saxpy` 算术强度仅 $0.125\text{ FLOP/B}$，彻底被带宽锁死 |

<div data-widget="cs149-amdahl-simd"></div>

六个子程序在并行计算知识体系中的定位与核心瓶颈对照如下：

| 程序 | 并行编程模型 | 计算/访存特征 | 默认实现的瓶颈根因 | 优化后核心结论 |
| :--- | :--- | :--- | :--- | :--- |
| **Prog 1** | `std::thread` 多核 | 计算密集（空间不均匀） | 连续行块划分导致中间线程承担 60%+ 迭代量 | 静态循环行交错（无锁、无 False Sharing）达 **7.5×** |
| **Prog 2** | CS149 模拟 SIMD | 分支与变长 `while` 循环 | 尾部越界写 + 宽向量下最慢通道拖累整体利用率 | 尾部动态掩码 + `hadd`/`interleave` $O(\log W)$ 归约 |
| **Prog 3** | ISPC `foreach` + `launch` | 计算密集（双层并行） | `launch[2]` 仅用 2 线程；粗粒度块划分负载失衡 | 过分解 `launch[40..80]` 结合动态任务池突破 **35×–40×** |
| **Prog 4** | ISPC / AVX2 Intrinsics | 变长牛顿迭代 | 向量内 8 通道收敛次数差异导致严重 SIMD 发散 | 全 `2.998f` 达 **~38×**；周期 8 构造使无 task ISPC 退化至 **< 1×** |
| **Prog 5** | ISPC / AVX2 Stream | 极低算术强度访存流 | 80 MB 数组打穿 L3，DRAM 带宽饱和 + 写分配（RFO） | 单核已接近带宽上限，多线程仅 **~1.1×**；NT Store 消除 RFO 最多提速 **1.33×** |
| **Prog 6** | `std::thread` + 缓存优化 | 大数据扫描（800 MB） | `pow()` 开销 + `k` 在外层导致 3 次扫描 800 MB + 误沿 $K$ 并行 | `diff*diff` + 循环重排 `m` 在外 + 沿 $M$ 8 线程并行达 **> 4×** |

<div class="callout" markdown="1">
<strong>核心工程洞察：</strong>多核（Threads/Tasks）与单核向量化（SIMD）是两个<strong>正交的并行维度</strong>，只有在算术强度高于硬件 Roofline 拐点（Compute-Bound）且负载均衡、无分支发散时，二者才能相乘产生 $32\times\text{--}40\times$ 的叠加加速；一旦落入带宽受限区（Memory-Bound，如 `saxpy`），增加核心数只能让更多执行单元一起在内存控制器前排队等待。
</div>

---

## Program 1 深度精解：Mandelbrot 多核负载失衡与静态交错划分

![Mandelbrot 集 View 1（左）与 View 2（右）的像素计算密度分布：纯白心形区域需执行满 256 次迭代，外部黑色区域仅需 1–5 次迭代即逃逸](/assets/images/asst1_mandelbrot_viz.jpg)

### 为什么连续行块划分在 3 线程和 8 线程下严重失速？

观察 View 1 的像素计算密度分布（$1600 \times 1200$，$y \in [-1, 1]$）：

- **2 线程（看似完美）**：View 1 关于水平中轴线 $y = 0$ 上下完全对称，线程 0（行 `[0, 600)`）与线程 1（行 `[600, 1200)`）工作量精确相等，因此加速比接近理想值 **~1.95×**。
- **3 线程（剧烈拐点）**：图像被均分为上 `[0, 400)`、中 `[400, 800)`、下 `[800, 1200)` 三段。几乎全部高迭代的白色心形主体都落在**中间段（线程 1）**，导致线程 1 承担了全图 **60%–65%** 的总迭代量，而线程 0 和线程 2 在约 1/4 的时间内就早早结束进入空等！按短板效应（木桶原理，决定总时间的是最慢线程）：
  $$S(3) = \frac{T_{\text{serial}}}{\max(T_0, T_1, T_2)} \approx \frac{1}{0.60} \approx 1.67\times < S(2)$$
  这就是为什么在 3 线程数据点上，**3 线程竟然比 2 线程更慢**！
- **8 线程连续行块（平台期陷阱）**：同样地，居中位置的线程 3（`[450, 600)`）和线程 4（`[600, 750)`）几乎全行都在心形内部执行满 256 次迭代，而两端的线程 0 和线程 7 几乎全是黑色逃逸区，整体加速比被卡死在 **~2.4×–3.5×** 左右，无法随线程数继续增长。

### 静态循环行交错（Cyclic Row Interleaving）与伪共享（False Sharing）校验

不引入任何锁或原子任务队列，只需将连续块映射改为**按行轮转交错映射**：线程 `tid` 负责所有满足 $\text{row} \equiv \text{tid} \pmod{P}$ 的行：

```text
连续行块划分 (Spatial Block - 负载严重失衡)     循环行交错划分 (Cyclic Row Interleaving - 负载均衡)
┌──────────────────────────────┐               ┌──────────────────────────────┐
│ Thread 0: rows [  0 .. 149]  │ ← 全黑 (极快)  │ row 0 → T0, row 1 → T1, ...  │
│ Thread 1: rows [150 .. 299]  │               │ row 8 → T0, row 9 → T1, ...  │
│ ...                          │               │ ...                          │
│ Thread 3: rows [450 .. 599]  │ ← 全白 (极慢!) │ 每条线程在顶部/中部/底部均匀采样 │
│ Thread 4: rows [600 .. 749]  │ ← 全白 (极慢!) │ 相邻 8 行计算量几乎完全一致      │
│ ...                          │               │ ...                          │
│ Thread 7: rows [1050..1199]  │ ← 全黑 (极快)  │ row 1192→T0, ..., row 1199→T7│
└──────────────────────────────┘               └──────────────────────────────┘
```

**关键微架构验证：循环行交错会引发伪共享（False Sharing）吗？**

计算单行像素在 `output[]` 中占据的字节数：
$$\text{Row Size} = \text{width} \times \text{sizeof}(\text{int}) = 1600 \times 4\text{ B} = 6400\text{ B} = 100 \times 64\text{ B}$$
由于 $6400$ 恰好是 x86 L1d **64 字节缓存行（Cache Line）的整数倍（整 100 个缓存行）**，相邻两行在物理内存中**完全不会落入同一个缓存行**，因此行级交错实现了 **零伪共享（Zero False Sharing）**！

> **反面警示**：若改用**像素级交错**（线程 `tid` 计算 `i = tid; i += numThreads`），相邻 8 个线程会同时写入同一个 64B 缓存行（16 个 `int`），触发灾难性的 MESI `BusRdX` 缓存行乒乓风暴（Cache Line Ping-Pong），性能会暴跌数倍！

### 为什么 4 核 CPU 上 8 线程能跑到 ~7.5×，而 16 线程不再提升？

1. **为什么 8 线程 > 4×？** Intel i7-7700K 虽只有 4 个物理核心，但每个核心拥有 2 套寄存器堆与前端上下文（SMT Hyper-Threading）。`mandel()` 的核心循环存在紧密的浮点数据依赖链（`z_re`, `z_im` 每轮迭代互相依赖，单条 FMA/Mul 延迟约 4 cycles），单线程执行时难以填满核心的乱序执行发射槽位；开启 2 路 SMT 后，同一核心上的两个硬件线程交替向浮点流水线发射无依赖的指令流，从而在 4 个物理核上跑出接近 **7.2×–7.8×**（接近线性于 8 逻辑线程，或相对 4 物理核的 ~1.85× SMT 增益；注：具体加速比亦取决于编译优化级别与单核流水线饱和度）。
2. **为什么 16 线程没有明显收益（甚至略微变慢）？** 处理器总共只有 8 个硬件线程上下文。当创建 16 个操作系统线程时，同一时刻最多只能有 8 个线程在硅片上运行，其余 8 个线程处于就绪队列等待 OS 时间片轮转调度，不仅无法提供额外算力，反而额外引入了线程创建、上下文切换（Context Switch）以及 L1/L2 缓存抖动开销。

{% details Program 1 参考实现与逐行性能剖析：workerThreadStart 静态交错划分 %}

将 `prog1_mandelbrot_threads/mandelbrotThread.cpp` 中的 `workerThreadStart` 实现如下（直接复用 `mandelbrotSerial` 每次计算 1 行，无需修改函数签名与 `mandelbrotThread` 主体）：

```cpp
void workerThreadStart(WorkerArgs * const args) {
    // 若需完成步骤 3 的单线程耗时剖析，可取消注释计时代码：
    // double startTime = CycleTimer::currentSeconds();

    // 方案 A（步骤 2 对比基线：连续行块划分，View 1 存在严重负载失衡）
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

    // 方案 B（步骤 4 最优解：静态循环行交错划分，无同步、零伪共享）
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

**工程细节检查**：
- **通用性**：当 `height` 不能被 `numThreads` 整除（例如 7 线程处理 1200 行）时，循环条件 `row < args->height` 自动精准覆盖全部 `[0, height)` 行，无越界也无遗漏；
- **进阶微优化**：若嫌每行调用一次 `mandelbrotSerial` 有极微小的函数调用与 `dx/dy` 重复计算开销，也可以采用小步长分块交错（例如每次算 `CHUNK = 4` 或 `8` 行：`row += CHUNK * numThreads`），但因为单行计算量高达 $1600 \times \text{几十次迭代}$（数万周期），单行一次函数调用的开销（约 5 周期）占比 $< 0.01\%$，几乎可完全忽略。

{% enddetails %}

---

## Program 2 深度精解：SIMD 掩码控制流与对数级向量归约

### 1. `absVector` 示例代码中的边界 Bug 剖析

框架代码中的 `absVector()` 使用了全 `1` 掩码 `maskAll = _cs149_init_ones()` 并在循环中执行 `_cs149_vstore_float(output + i, result, maskAll)`。当 $N \bmod W \ne 0$ 时（例如 `N = 3, VECTOR_WIDTH = 4`）：
- 第 1 轮迭代 `i = 0` 会向 `output[3]` 写入计算结果，覆盖了有效区间 `[0, N)` 之外的缓冲区域；
- 在 `main.cpp` 中虽然刻意多分配了 `new float[N + VECTOR_WIDTH]` 防止段错误（Segfault），但 `verifyResult()` 专门扫描 `[0, N + VECTOR_WIDTH)` 全部位置，一旦发现 `output[3] != gold[3]`（`gold[3]` 保持为 `0.f`），立刻报错：`You have written to out of bound value!`。

**修复原则**：在每轮向量循环开始时，用当前剩余有效元素数动态生成有效通道掩码：
```cpp
int validLanes = std::min(VECTOR_WIDTH, N - i);
__cs149_mask maskValid = _cs149_init_ones(validLanes);
```
所有 `vload`、`vstore`、比较与算术指令均受 `maskValid`（或其子掩码）约束！

### 2. 为什么向量利用率随 `VECTOR_WIDTH` 增大而严格单调下降？

在 `clampedExpVector` 中，`exponents[i]` 独立同分布于离散均匀分布 $\text{Uniform}\{0, 1, \dots, E-1\}$（源码中 `EXP_MAX = 10`，即取值 `0..9`）。对于宽度为 $W$ 的 SIMD 向量，其 `while (count > 0)` 循环必须持续运行，**直到全部 $W$ 个通道中指数最大的那一条通道耗尽为止**！

设一条向量内各通道的指数为 $Y_1, Y_2, \dots, Y_W \stackrel{\text{i.i.d.}}{\sim} \text{Uniform}\{0, \dots, E-1\}$：
- **单通道平均有效乘法次数**：
  $$\mathbb{E}[\text{Useful Iters}] \approx \frac{E - 1}{2}$$
- **向量必须执行的总循环轮数**（由最大值决定，顺序统计量期望）：
  $$\mathbb{E}\left[\max_{1 \le j \le W} Y_j\right] \approx (E - 1) \cdot \frac{W}{W + 1}$$
- **乘法循环阶段的理论通道利用率**：
  $$U_{\text{loop}}(W) = \frac{\mathbb{E}[\text{Useful Iters}]}{\mathbb{E}[\max_j Y_j]} \approx \frac{1/2}{W / (W + 1)} = \frac{W + 1}{2W} = \frac{1}{2} + \frac{1}{2W}$$

代入 $W = 2, 4, 8, 16$ 可直观看到利用率随向量加宽单调递减的数学规律：

| `VECTOR_WIDTH` ($W$) | 理论循环利用率 $\frac{W+1}{2W}$ | 含固定读写/截断开销的典型实测利用率 | 物理本质 |
| :---: | :---: | :---: | :--- |
| **2** | 75.0% | ~77% – 82% | 仅有 2 个通道竞争，抽中极端大指数（如 9）的概率较低 |
| **4** | 62.5% | ~70% – 75% | 4 通道中至少出现一个 8 或 9 的概率升至 $1 - 0.8^4 = 59\%$ |
| **8** | 56.3% | ~66% – 71% | 8 通道中几乎每组都包含 8 或 9（概率 $1 - 0.8^8 = 83\%$），其余小指数通道长期空转 |
| **16** | 53.1% | ~63% – 68% | 16 通道中 97% 的组必须跑满 8–9 轮循环，平均一半通道处于掩码关闭状态 |

### 3. `arraySumVector` 的 $O(N/W + \log_2 W)$ 水平归约图解

如何仅用 `_cs149_hadd_float` 和 `_cs149_interleave_float` 在 $\log_2 W$ 步内将一个向量寄存器内所有 $W$ 个元素归约求和？以 $W = 8$ 为例，先用 $N / W$ 次向量加法将整个数组累加进单个向量寄存器 `vecSum = [s0, s1, s2, s3, s4, s5, s6, s7]`，再执行 $\log_2(8) = 3$ 轮 `hadd + interleave`：

```text
初始累加寄存器 vecSum: [ s0,   s1,   s2,   s3,   s4,   s5,   s6,   s7  ]
                         └─┬─┘       └─┬─┘       └─┬─┘       └─┬─┘
第 1 轮 hadd:          [ s01,  s01,  s23,  s23,  s45,  s45,  s67,  s67 ]
第 1 轮 interleave:    [ s01,  s23,  s45,  s67,  s01,  s23,  s45,  s67 ]  (偶数位前移, 奇数位后移)
                         └──┬──┘     └──┬──┘
第 2 轮 hadd:          [ s0..3, s0..3, s4..7, s4..7, s0..3, s0..3, s4..7, s4..7 ]
第 2 轮 interleave:    [ s0..3, s4..7, s0..3, s4..7, s0..3, s4..7, s0..3, s4..7 ]
                         └────┬────┘
第 3 轮 hadd:          [ s0..7, s0..7, s0..7, s0..7, s0..7, s0..7, s0..7, s0..7 ]
```

经过恰好 $\log_2 W$ 轮后，向量寄存器的第 0 号通道（实际上所有通道）均存放完整的全局总和 $\sum_{k=0}^{N-1} \text{values}[k]$！总向量指令数为：
$$T_{\text{inst}} = \frac{N}{W} \text{（加载+累加）} + 2\log_2 W \text{（水平归约）} = O\left(\frac{N}{W} + \log_2 W\right)$$

{% details Program 2 完整参考实现：clampedExpVector 与 arraySumVector（含高频 Bug 陷阱） %}

#### 1. `clampedExpVector` 完整实现

```cpp
void clampedExpVector(float* values, int* exponents, float* output, int N) {
  __cs149_vec_float x, result;
  __cs149_vec_int y, count;
  __cs149_vec_int vecZeroInt = _cs149_vset_int(0);
  __cs149_vec_int vecOneInt  = _cs149_vset_int(1);
  __cs149_vec_float vecClamp = _cs149_vset_float(9.999999f);

  for (int i = 0; i < N; i += VECTOR_WIDTH) {
    // 1. 构造有效通道掩码，安全处理 N % VECTOR_WIDTH != 0 尾部边界
    int validLanes = std::min(VECTOR_WIDTH, N - i);
    __cs149_mask maskValid = _cs149_init_ones(validLanes);

    // 2. 加载输入向量
    _cs149_vload_float(x, values + i, maskValid);
    _cs149_vload_int(y, exponents + i, maskValid);

    // 3. 初始化所有有效通道 result = 1.0f（天然覆盖 y == 0 的情况！）
    _cs149_vset_float(result, 1.f, maskValid);

    // 4. 筛选仍需乘法的活跃通道：count = y; maskActive = (count > 0) & maskValid
    // 【高频 Bug 陷阱】：必须先将 maskActive 清零！
    // 因为 _cs149_vgt_int 仅写入 maskValid 为 1 的通道，未清零的尾部垃圾值会导致死循环！
    __cs149_mask maskActive = _cs149_init_ones(0);
    _cs149_vmove_int(count, y, maskValid);
    _cs149_vgt_int(maskActive, count, vecZeroInt, maskValid);

    // 5. 向量化 while 循环：只要仍有至少 1 条通道 count > 0 就继续迭代
    while (_cs149_cntbits(maskActive) > 0) {
      _cs149_vmult_float(result, result, x, maskActive);       // result *= x
      _cs149_vsub_int(count, count, vecOneInt, maskActive);    // count--
      // 仅对当前活跃通道更新活跃掩码（已退出的通道保持为 0）
      _cs149_vgt_int(maskActive, count, vecZeroInt, maskActive);
    }

    // 6. 上限截断：if (result > 9.999999f) result = 9.999999f
    __cs149_mask maskClamp = _cs149_init_ones(0);
    _cs149_vgt_float(maskClamp, result, vecClamp, maskValid);
    _cs149_vmove_float(result, vecClamp, maskClamp);

    // 7. 仅写回有效通道，严防越界写污染 output[N..N+W-1]
    _cs149_vstore_float(output + i, result, maskValid);
  }
}
```

> **精妙简化点**：将 `result` 统一初始化为 `1.f` 且直接以 `count = y` 迭代 `y` 次，相比逐字翻译串行版的 `if (y == 0) ... else { result = x; count = y - 1; }` 少维护了 `maskIsZero` 与 `maskNotZero` 两个分支掩码（虽然乘法多了一轮针对 `y>=1` 的 `1.f * x`，但若追求极致最小指令数，也可按串行分支先初始化 `result = x`、`count = y - 1`，再以 `maskIsZero` 覆写 `1.f`，二者皆完全正确）。

#### 2. `arraySumVector` 完整实现（$O(N/W + \log_2 W)$）

```cpp
float arraySumVector(float* values, int N) {
  __cs149_mask maskAll = _cs149_init_ones();
  __cs149_vec_float vecSum = _cs149_vset_float(0.f);
  __cs149_vec_float vecVal;

  // 第一阶段：跨向量累加，耗时 N / VECTOR_WIDTH 次向量加法
  for (int i = 0; i < N; i += VECTOR_WIDTH) {
    _cs149_vload_float(vecVal, values + i, maskAll);
    _cs149_vadd_float(vecSum, vecSum, vecVal, maskAll);
  }

  // 第二阶段：单向量内树状水平归约，仅需 log2(VECTOR_WIDTH) 轮
  for (int stride = VECTOR_WIDTH; stride > 1; stride >>= 1) {
    _cs149_hadd_float(vecSum, vecSum);
    _cs149_interleave_float(vecSum, vecSum);
  }

  // 从第 0 号通道提取标量结果（完全使用 intrinsic 接口）
  float result = 0.f;
  __cs149_mask maskFirst = _cs149_init_ones(1);
  _cs149_vstore_float(&result, vecSum, maskFirst);
  return result;
}
```

{% enddetails %}

---

## Program 3 深度精解：ISPC Gang、Task 调度与多核×SIMD 乘数效应

### 两层正交并行架构：Gang（单核 SIMD）vs Task（多核线程池）

```text
                       ISPC 程序并行执行层级（4 物理核 / 8 硬件线程 × 8-wide AVX2）
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  launch[numTasks] mandelbrot_ispc_task(...)    ← 第 2 层：粗粒度多核任务并行（ISPC Runtime）│
│  将 80 个任务压入任务队列，由固定大小的 OS 工作线程池（8 个 worker 对应 8 个硬件线程）动态领取    │
└───────┬──────────────────────────┬──────────────────────────┬──────────────────────────┘
        ▼                          ▼                          ▼
  [Core 0 / HT 0..1]         [Core 1 / HT 0..1]   ...   [Core 3 / HT 0..1]
  执行 Task #k 的 foreach     执行 Task #m 的 foreach      执行 Task #n 的 foreach
        │                          │                          │
        ▼                          ▼                          ▼
  ┌───────────────────┐      ┌───────────────────┐      ┌───────────────────┐
  │ 8-wide AVX2 Gang  │      │ 8-wide AVX2 Gang  │      │ 8-wide AVX2 Gang  │ ← 第 1 层：单核
  │ [p0|p1|p2|...|p7] │      │ [p0|p1|p2|...|p7] │      │ [p0|p1|p2|...|p7] │   SIMD 向量并行
  └───────────────────┘      └───────────────────┘      └───────────────────┘
```

### 关键实验现象定量解释

1. **单核 ISPC（无 `--tasks`）为什么拿不到满分 $8.0\times$？**
   - 在 8-wide AVX2 下，理想最大加速比上限为 **$8\times$**。
   - 实测 View 1 仅在 **~4.5×–5.5×** 左右，原因有二：
     - **SIMD 分支发散（Control Flow Divergence）**：每组 8 个水平相邻像素共享同一个 `while` 循环掩码；在分形边界处（黑白交界或高频卷须处），8 个像素的逃逸迭代次数各不相同，先逃逸的像素通道必须被掩码关闭，等待同组最慢的像素迭代完成；
     - **向量化指令额外开销**：掩码更新、水平跨通道检测（`vmovmskps` 检查是否全逃逸）以及循环控制指令带来了额外标量/向量周期。
   - 对比 View 2（局部放大后的边界卷须更多或不同密度分布），可以看到分支发散程度直接决定了单核 SIMD 效率与 $8\times$ 理想值之间的落差。
2. **为什么默认 `launch[2]` 远不如预期？为何 `launch[8]` 仍然不够好？**
   - `launch[2]` 仅生成 2 个任务，最多只能喂饱 **2 个逻辑线程**，其余 6 个硬件线程完全闲置，因此相对单核 ISPC 仅加速 ~1.8–2.0×（相对串行约 ~9–11×）。
   - 如果直接改成 `launch[8]`，虽然有 8 个任务，但 `mandelbrot_ispc_task` 按连续行块 `ystart = taskIndex * rowsPerTask` 划分图像——这会**精确复现 Program 1 的 View 1 负载失衡**（中间 2 个任务最重，边缘 2 个任务最轻），总加速比仍会卡在 ~20–24×。
   - **正解：任务过分解（Over-decomposition）**！将任务数设为逻辑线程数的 $4\times\text{--}10\times$（如 `numTasks = 40` 或 `80`），使图像被切分成 40–80 条细长水平条带。ISPC 运行时的工作线程池在后台执行**动态负载均衡**：当某个核快速算完顶部稀疏条带后，立刻从队列中领取中部密集条带，从而将 8 个硬件线程的利用率推至 ~95%+，总加速比轻松达到 **$5.2\times\text{ (SIMD)} \times 7.2\times\text{ (4C/8T)} \approx 37\times > 32\times$**！

### 附加题核心剖析：10,000 个 ISPC Tasks vs 10,000 个 OS Threads

| 对比维度 | 启动 10,000 个 `std::thread`（OS 线程） | 启动 10,000 个 ISPC `task`（任务抽象） |
| :--- | :--- | :--- |
| **底层实体与内存占用** | 每个 OS 线程由内核分配独立内核数据结构（`task_struct`）与虚拟调用栈（Linux 默认 8 MB 虚拟地址空间 + 数十 KB 常驻物理页），10,000 线程消耗数百 MB 内存甚至触发 `EAGAIN`/OOM | Task 只是用户态堆/栈上的极轻量结构体（几十字节：函数指针 + 参数快照 + `taskIndex`），10,000 个 task 仅占几百 KB，由固定数量（如 8 个）持久工作线程复用栈空间依次消费 |
| **创建与销毁开销** | 每次 `std::thread` 触发 `clone()` 系统调用陷入内核、修改调度红黑树，总创建耗时可达数百毫秒 | `launch[10000]` 仅是用户态无锁队列批量入队操作，微秒级完成 |
| **调度与缓存局部性** | OS 抢占式调度在 10,000 个就绪线程间频繁执行**上下文切换**（保存/恢复全部通用及 AVX2 YMM 寄存器、刷爆 L1/L2 Cache 与 TLB），吞吐量断崖式暴跌 | 工作线程协作式（非抢占）逐个运行完一个 task 再取下一个，**无多余上下文切换**，保持极高的 L1/L2 缓存与 TLB 命中率 |
| **适用语义** | 适合需要独立阻塞 I/O、异步事件响应、抢占式公平调度的长生命周期并发控制流 | 适合纯计算型、无阻塞依赖的**异步数据并行工作单元**（与 CUDA Thread Block / TBB Task / Ray Task 思想同源） |

{% details Program 3 参考实现与思考题精解：mandelbrot_ispc_withtasks 优化 + foreach 与 launch 区分原因 %}

#### 1. `mandelbrot_ispc_withtasks` 唯一修改点（注意整除陷阱！）

审题注意：官方要求**仅修改 `mandelbrot_ispc_withtasks()`**。而 `mandelbrot_ispc_task` 中的边界计算为 `yend = ystart + rowsPerTask`（没有 `min(height, ...)` 保护），同时 `main.cpp` 中设定 `height = 800`。

- **常见踩坑**：如果随意写 `launch[64]`，`rowsPerTask = 800 / 64 = 12`，总覆盖行数为 $64 \times 12 = 768 < 800$，底部 32 行根本不会被计算，直接导致 `verifyResult` 失败！
- **正确实现**：选取能**整除 `height`（800）**且为硬件线程数 $5\times\text{--}10\times$ 的任务数（如 `40`、`50`、`80` 或 `100`，`800` 的因子）：

```c
export void mandelbrot_ispc_withtasks(uniform float x0, uniform float y0,
                                      uniform float x1, uniform float y1,
                                      uniform int width, uniform int height,
                                      uniform int maxIterations,
                                      uniform int output[])
{
    // 800 / 80 = 10 行/任务（完美整除 height=800，且 80 个细粒度任务可被 8 硬件线程动态均衡消费）
    // 若任务数过大（如 800），任务队列同步与派发开销会略有上升；40~80 通常处于最优甜点区
    uniform int numTasks = 80;
    uniform int rowsPerTask = height / numTasks;

    launch[numTasks] mandelbrot_ispc_task(x0, y0, x1, y1,
                                          width, height,
                                          rowsPerTask,
                                          maxIterations,
                                          output);
}
```

#### 2. “爱思考的学生”之问：为什么 ISPC 要区分 `foreach` 与 `launch`？

如果语言只提供 `foreach`，编译器/运行时在理论上固然可以同时把迭代切分到多核与 SIMD，但工程实践中有四个核心理由要求显式区分两层抽象：
1. **同步与内存一致性语义不同**：`foreach` 内的 8 个 program instances 在同一核心的 SIMD 寄存器内**锁步执行（lock-step）**，支持极低延迟的跨通道指令（如 `reduce_add`、`shuffle`、`broadcast`），无需缓存一致性总线流量；而跨核 `task` 之间完全异步，交互必须走昂贵的共享内存与 `sync` 栅栏。
2. **局部性与缓存复用控制**：程序员通过 `launch` 显式决定粗粒度数据分块（如一个 task 负责连续 10 行或一个 2D Tile），确保每个核心的 L1/L2 缓存具备良好空间局部性且不产生跨核 False Sharing；若自动将细粒度 `foreach` 乱拆给多核，极易破坏缓存局部性并引入过高的调度开销。
3. **编译期静态确定 vs 运行期动态调度**：`foreach` 映射到固定宽度的硬件 SIMD 指令，完全在**编译期**静态展开；`launch` 依赖运行期线程池与工作窃取调度器，只有在问题规模足够大、足以摊平任务入队/同步开销时才值得启用。
4. **嵌套调用组合性**：允许上层并行任务调度器（如 C++ 侧已有的 OpenMP/TBB/游戏引擎作业系统）只调用单核无 `launch` 的 ISPC 函数，避免“外层多线程 + 内层再起线程池”的嵌套超额订阅（nested oversubscription）。

{% enddetails %}

---

## Program 4 深度精解：迭代 `sqrt` 的分支发散极值与手写 AVX2 Intrinsics

### 数学原理与迭代收敛特性

Program 4 计算 $\sqrt{x}$ 的方式是先用牛顿法求倒数平方根 $g = x^{-1/2}$，即求解 $f(g) = g^{-2} - x = 0$：
$$g_{k+1} = g_k - \frac{g_k^{-2} - x}{-2 g_k^{-3}} = g_k + \frac{1}{2} g_k (1 - x g_k^2) = \frac{1}{2}(3 g_k - x g_k^3)$$
收敛后返回 $x \cdot g_\infty = x \cdot \frac{1}{\sqrt{x}} = \sqrt{x}$。

![sqrt 在 (0, 3) 区间以 1.0 为初值时的收敛迭代次数曲线：在 x=1.0 处为 0 次迭代，越靠近 0 或 3 迭代次数越多，在 x→3 处达到最高峰](/assets/images/asst1_sqrt_graph.jpg)

### 基准、最优与最劣输入的硬件级定量分析

#### 1. 默认随机输入（$x \sim \text{Uniform}(0.001, 2.999)$）
- **单核 ISPC（无 tasks）**：约 **4.0×–5.0×**。8 条 AVX2 通道各自随机抽样，迭代次数在 0 到 ~20 次之间随机分布，组内最大值拖累导致 SIMD 利用率折损约 35–45%。
- **多核 ISPC（64 tasks）**：在单核 ISPC 基础上再叠加上 4C/8T 多核加速（~6×–7×），总加速比约 **25×–33×**。

#### 2. 最大化加速比的输入构造：全部设为 `values[i] = 2.998f`
- **为什么不能全设为 `1.0f`？** 虽然全 `1.0f` 也没有分支发散，但 `values[i] == 1.0f` 时 `error = |1*1*1 - 1| = 0 <= kThreshold`，**`while` 循环执行 0 次**！此时内核退化为纯读写数组（类似 `saxpy`），完全落入 **Memory-Bandwidth Bound** 区间，单核 SIMD 和多核任务都会被 DRAM 带宽瞬间锁死，加速比极低（仅 ~1.5–3×）。
- **为什么全设为 `2.998f`（靠近 3.0 的最大值）是最优解？**
  1. **SIMD 加速比显著提升（趋近 ~6.5×–7.5×）**：所有 8 个通道输入完全相同，同时经过约 18–20 轮牛顿迭代并在同一轮精准退出，**分支发散为 0，向量通道利用率 100%**；
  2. **多核加速比显著提升（趋近 ~6.5×–7.5×，总计 ~40×–50×）**：高迭代次数（20 轮 × 每轮 ~7 FLOPs = 140 FLOPs / 8 Bytes = **17.5 FLOP/B**）大幅拉高算术强度，彻底将内核推入 **Compute-Bound** 区间，完全隐藏了 `values` 与 `output`（各 80 MB）的 DRAM 读写延迟，使 4 核 8 线程得以满载扩展！

#### 3. 最小化无 task ISPC 加速比的输入构造：周期 8 对抗模式（实测 **< 1.0×，慢于标量！**）
利用 `--target=avx2` 生成 **8-wide SIMD** 的特性，构造如下周期为 8 的输入：
```cpp
values[i] = (i % 8 == 0) ? 2.998f : 1.0f;
```
让我们算一笔精确的账（每 8 个连续元素）：
- **串行标量版本**：1 个元素执行 ~20 轮迭代，其余 7 个元素执行 **0 轮**迭代 $\implies$ 总计只需 **20 次标量迭代**。
- **8-wide ISPC 版本**：这 8 个元素恰好被打包进同一个 AVX2 向量寄存器！Lane 0 需要 20 轮，Lane 1–7 需要 0 轮，但 SIMD 锁步执行迫使整个向量寄存器跑满 **20 次向量迭代**（有效通道利用率低至 $1/8 = 12.5\%$），并且每轮还需执行掩码比较（`vcmpps`）、掩码混合（`vblendvps`）与全零检测（`vmovmskps`）等额外控制指令！
- **结果**：向量版的指令数与延迟均**高于**标量版，实测单核 ISPC 加速比暴跌至 **~0.75×–0.90×（负优化）**！

{% details Program 4 完整参考实现：手写 AVX2 Intrinsics sqrtAVX2（附加题满分方案） %}

编译时需加上 `-mavx2 -mfma -O3` 标志，并在 `main.cpp` 中包含 `<immintrin.h>`：

```cpp
#include <immintrin.h>

void sqrtAVX2(int N, float initialGuess, float values[], float output[]) {
    const __m256 vThreshold = _mm256_set1_ps(0.00001f);
    const __m256 vOne       = _mm256_set1_ps(1.0f);
    const __m256 vThree     = _mm256_set1_ps(3.0f);
    const __m256 vHalf      = _mm256_set1_ps(0.5f);
    const __m256 vInitGuess = _mm256_set1_ps(initialGuess);
    // 符号位掩码（0x80000000 = -0.0f），配合 andnot 可单周期清零符号位实现高效 fabs()
    const __m256 vSignBit   = _mm256_set1_ps(-0.0f);

    int i = 0;
    for (; i + 8 <= N; i += 8) {
        __m256 vx     = _mm256_loadu_ps(values + i);
        __m256 vguess = vInitGuess;

        // error = |guess * guess * x - 1.0f|
        __m256 vgg   = _mm256_mul_ps(vguess, vguess);
        __m256 verr  = _mm256_andnot_ps(vSignBit, _mm256_fmsub_ps(vgg, vx, vOne));
        __m256 vmask = _mm256_cmp_ps(verr, vThreshold, _CMP_GT_OQ);

        // 只要 8 条通道中仍有任意一条误差 > threshold（movemask != 0）就继续迭代
        while (_mm256_movemask_ps(vmask) != 0) {
            // next = (3.0f * guess - x * guess * guess * guess) * 0.5f
            __m256 vg3   = _mm256_mul_ps(_mm256_mul_ps(vguess, vguess), vguess);
            __m256 vnum  = _mm256_fnmadd_ps(vx, vg3, _mm256_mul_ps(vThree, vguess));
            __m256 vnext = _mm256_mul_ps(vnum, vHalf);

            // 仅更新未收敛通道，保留已收敛通道精度不变
            vguess = _mm256_blendv_ps(vguess, vnext, vmask);

            vgg   = _mm256_mul_ps(vguess, vguess);
            verr  = _mm256_andnot_ps(vSignBit, _mm256_fmsub_ps(vgg, vx, vOne));
            vmask = _mm256_cmp_ps(verr, vThreshold, _CMP_GT_OQ);
        }

        __m256 vres = _mm256_mul_ps(vx, vguess);
        _mm256_storeu_ps(output + i, vres);
    }

    // 处理 N % 8 != 0 的标量尾部
    for (; i < N; ++i) {
        float x = values[i];
        float guess = initialGuess;
        float error = fabs(guess * guess * x - 1.f);
        while (error > 0.00001f) {
            guess = (3.f * guess - x * guess * guess * guess) * 0.5f;
            error = fabs(guess * guess * x - 1.f);
        }
        output[i] = x * guess;
    }
}
```

**工程性能亮点**：
- 使用 `_mm256_andnot_ps(-0.0f, val)` 实现单周期位运算绝对值，避免调用分支或标量 `fabs`；
- 利用 FMA3 指令 `_mm256_fmsub_ps` 与 `_mm256_fnmadd_ps` 将乘加合并为单指令，减少吞吐延迟；
- 经 `-O3 -mavx2 -mfma` 编译后，其速度通常可**持平甚至小幅超越 ISPC 生成的二进制代码**。

{% enddetails %}

---

## Program 5 深度精解：`saxpy` 内存带宽墙、Roofline 证明与写分配消除

### 1. 附加题揭秘：为什么 `TOTAL_BYTES = 4 * N * sizeof(float)` 而不是 `3`？

从程序语义上看，`result[i] = scale * X[i] + Y[i]` 似乎只读取 `X[i]`（4B）、读取 `Y[i]`（4B）、写入 `result[i]`（4B），合计 12 字节。然而，在 x86 的**写回（Write-Back）+ 写分配（Write-Allocate）**缓存策略下，当数组规模（$80\text{ MB}$）远超 8 MB L3 缓存时，首次向 `result[i]` 执行普通写操作必然发生 **Write Miss**：

```text
普通写指令 (vmovups / Normal Store) 执行 result[i] 写入时的实际 DRAM 总线流量：
  1. Load  X[i]      ──► DRAM Read  64B Cache Line (摊销 4 B/elem)
  2. Load  Y[i]      ──► DRAM Read  64B Cache Line (摊销 4 B/elem)
  3. Store result[i] ──► Cache Miss! 触发 RFO (Read-For-Ownership / BusRdX)：
                         先从 DRAM 把旧的 64B 缓存行完整读入 L1 (摊销 4 B/elem)!
  4. 后续 Cache 驱逐  ──► 脏缓存行被换出 L3，写回 DRAM           (摊销 4 B/elem)
───────────────────────────────────────────────────────────────────────
实际 DRAM 总搬运量 = 4 + 4 + 4 (RFO) + 4 (Write-Back) = 16 Bytes / element!
```

缓存控制器之所以必须先发 RFO 读入整条 64B 缓存行，是因为缓存的最小一致性与状态跟踪粒度是 **64 字节（而非 4 字节）**；硬件在执行单次 store 时无法预知软件是否会写满整条 64B 行的其余字节，因此必须先读入旧数据以维持缓存行内其余字节的正确性。这就是 `main.cpp` 中写 `TOTAL_BYTES = 4 * N * sizeof(float)` 的硬核微架构依据！

### 2. Roofline 模型严格证明：为什么 `saxpy` 无法随多核线性扩展？

代入 Intel Core i7-7700K 的硬件参数进行 Roofline 定量核算：

1. **算术强度（Arithmetic Intensity, AI）**：
   $$I_{\text{naive}} = \frac{2\text{ FLOPs}}{16\text{ Bytes}} = \mathbf{0.125\text{ FLOP/Byte}}$$
   （即便消除 RFO，理论上限也仅为 $2 / 12 = \mathbf{0.167\text{ FLOP/Byte}}$。）
2. **Roofline 性能上限**：
   $$\text{Attainable Perf} = \min\Big(\text{Peak FLOP/s},\; \text{Sustained BW} \times I\Big) = \min\Big(537.6\text{ GFLOP/s},\; 28\text{ GB/s} \times 0.125\Big) = \mathbf{3.5\text{ GFLOP/s}}$$
   实际算力甚至不到芯片峰值算力的 **0.7%**！
3. **为什么多核加速比只有 ~1.05×–1.20×？**
   - 单个核心运行 AVX2 配合硬件预取器（Hardware Prefetcher）和乱序执行引擎的多个未完成访存请求槽位（LFB, Line Fill Buffers），就已经能够打满双通道 DDR4 内存控制器 **80%–90%** 的可用带宽；
   - 启用 64 个 ISPC tasks 将计算分散到 4 核 8 线程后，虽然核心数翻了 4 倍，但所有核心共享同一条片外 DRAM 内存总线，最多只能把剩余 10%–20% 的内存控制器并发度吃满（加速比 ~1.1×–1.2×），绝对不可能实现线性加速！

### 3. 开放附加题：用非临时流式存储（Non-Temporal Streaming Store）突破写分配瓶颈

x86 AVX2 提供了绕过缓存层级、直接通过**写合并缓冲（Write-Combining Buffer, WCB）**批量刷入主存的**非临时存储指令 `_mm256_stream_ps`（汇编 `vmovntps`）**：

```text
流式写指令 (_mm256_stream_ps / vmovntps) 的 DRAM 总线流量：
  1. Load   X[i]      ──► DRAM Read 4 B/elem
  2. Load   Y[i]      ──► DRAM Read 4 B/elem
  3. Stream result[i] ──► 直接写入 64B WCB，攒满整行后直接写回 DRAM (4 B/elem)，彻底跳过 RFO！
───────────────────────────────────────────────────────────────────────
实际 DRAM 总搬运量从 16 B 降至 12 B ──► 物理带宽极限直接提升 16/12 = 1.333× (+33.3%)！
且不再污染 L1/L2/L3 缓存，避免驱逐有用的 X/Y 预取行！
```

{% details Program 5 附加题参考实现：AVX2 Non-Temporal Streaming Store + 多线程 saxpy 优化 %}

注意 `_mm256_stream_ps` **严格要求目标地址 32 字节对齐**，且非临时存储为弱序写，必须在结束前调用 `_mm_sfence()` 确保全局可见性：

```cpp
#include <immintrin.h>
#include <thread>
#include <vector>
#include <cstdint>

void saxpyStreamWorker(int start, int end, float scale,
                       const float* X, const float* Y, float* result) {
    int i = start;

    // 1. 标量前导：推进至 result + i 满足 32 字节对齐
    while (i < end && (reinterpret_cast<uintptr_t>(result + i) & 31) != 0) {
        result[i] = scale * X[i] + Y[i];
        ++i;
    }

    // 2. 主体循环：AVX2 FMA + Non-Temporal Streaming Store（消除 RFO 读流量！）
    __m256 vscale = _mm256_set1_ps(scale);
    for (; i + 8 <= end; i += 8) {
        __m256 vx = _mm256_loadu_ps(X + i);
        __m256 vy = _mm256_loadu_ps(Y + i);
        __m256 vr = _mm256_fmadd_ps(vscale, vx, vy);
        _mm256_stream_ps(result + i, vr);  // 绕过 L1/L2/L3，直接经 WCB 写回 DRAM
    }

    // 3. 标量收尾：处理剩余不足 8 个元素
    for (; i < end; ++i) {
        result[i] = scale * X[i] + Y[i];
    }

    // 4. 内存屏障：保证弱序流式写对后续验证读取完全可见
    _mm_sfence();
}

void saxpyOptimized(int N, float scale, const float* X, const float* Y, float* result) {
    // 4 个物理核心即可彻底打满双通道 DDR4 控制器（过多超线程反而争抢 WCB 资源）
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

**实测与理论天花板**：
- 在双通道 DDR4 系统上，结合 4 线程 + `_mm256_stream_ps` 相比原始 `saxpy_ispc` 通常可获得 **~1.35×–1.55×** 的真实端到端加速（其中 ~1.1× 来自多线程填满内存通道队列，~1.33× 来自消除 RFO 读流量）；
- **这已触及硬件物理下界**：对不可复用的独立三数组流式 `saxpy`，每元素至少需要传输 12 字节（读 `X`、读 `Y`、写 `result`），总搬运量 $20\text{M} \times 12\text{ B} = 240\text{ MB}$，在 $30\text{ GB/s}$ 内存带宽下绝对不可能快于 $240\text{ MB} / 30\text{ GB/s} = 8.0\text{ ms}$。

{% enddetails %}

---

## Program 6 深度精解：K-Means 性能剖析与热点系统化消除

![K-Means 100 维百万点数据集经 PCA 降维至 2D 的初始状态（左）与收敛状态（右）对比](/assets/images/asst1_kmeans.jpg)

Program 6 考察的是系统工程师最核心的实战工作流：**先测量定位，再看数据规模，最后逐层拔除瓶颈**。

### 第一步：插桩剖析（Profiling）与数据维度诊断

在 `kMeansThread()` 主循环中对三个子函数分别插入 `CycleTimer::currentSeconds()` 累计计时，同时查看 `data.dat` 的真实规模：
- **数据集规模**：$M = 1{,}000{,}000$（数据点数），$N = 100$（特征维度），$K = 3$（聚类中心数），`double` 精度（8 Bytes）。
- **数据内存占用**：
  - `data` 矩阵：$10^6 \times 100 \times 8\text{ B} = \mathbf{800\text{ MB}}$（远超 8 MB L3 Cache，每次全量遍历必走 DRAM）；
  - `clusterCentroids` 矩阵：$3 \times 100 \times 8\text{ B} = \mathbf{2.4\text{ KB}}$（**可以完整常驻 32 KB L1d Cache！**）；
  - `clusterAssignments` 数组：$10^6 \times 4\text{ B} = 4\text{ MB}$。
- **典型基线耗时分布**（总计 ~20–30 秒，迭代约 10–15 轮）：
  - **`computeAssignments`：占总耗时的 ~70%–75%**（绝对第一热点！调用 $M \times K = 3\times 10^6$ 次 `dist()`）；
  - **`computeCost`：占总耗时的 ~22%–25%**（调用 $M = 1\times 10^6$ 次 `dist()`）；
  - **`computeCentroids`：仅占 ~2%–4%**（不含距离计算，单纯累加）。

### 第二步：逐层拔除三大隐蔽性能杀手

#### 杀手 1：`dist()` 中的 `pow(..., 2)` 与无效 `sqrt()`
1. 原版 `dist()` 内层循环写的是 `accum += pow((x[i] - y[i]), 2);`。在 C/C++ 中，未开启 `-ffast-math` 时调用 `pow(double, 2)` 往往会触发通用指数函数逻辑或阻碍编译器生成紧凑的 SIMD FMA 向量指令！改为 `double diff = x[i] - y[i]; accum += diff * diff;` 后，仅此一行就能同时加速 `computeAssignments` 和 `computeCost`，并让 GCC/Clang `-O3` 自动生成 AVX2 向量化归约！
2. 在 `computeAssignments` 中，我们只需比较距离大小以找最近质心。由于 $f(u) = \sqrt{u}$ 在 $[0, +\infty)$ 上严格单调递增，**直接比较欧氏距离的平方 `distSq`** 在数学上完全等价，每轮迭代立省 $3{,}000{,}000$ 次昂贵的 `sqrt()` 指令！（注意：`computeCost` 中仍需调用带 `sqrt()` 的真实 L2 距离 `dist()`，以严格保持与 `stoppingConditionMet` 中 `epsilon` 收敛判据一致。）

#### 杀手 2：`computeAssignments` 的循环次序反了！（DRAM 流量放大 3 倍）
观察框架代码的双层循环顺序：
```cpp
for (int k = args->start; k < args->end; k++) {      // 外层：K = 3
  for (int m = 0; m < args->M; m++) {                // 内层：M = 1,000,000 (800 MB!)
    double d = dist(&data[m * N], &centroids[k * N], N);
    if (d < minDist[m]) { minDist[m] = d; assignments[m] = k; }
  }
}
```
这种写法犯了严重的局部性大忌：
- 每切换一个质心 $k$，就要把 **800 MB 的 `data`** 从 DRAM 重新流式读取一遍，每轮迭代总 DRAM 读取量高达 $3 \times 800\text{ MB} = \mathbf{2.4\text{ GB}}$！
- 还必须在堆上动态分配/读写 8 MB 的 `minDist[M]` 数组。

**循环重排（Loop Interchange）**：把 `m` 放到外层、`k` 放到内层！
- 仅 **2.4 KB** 的全部 $K=3$ 个质心常驻 L1d Cache；
- 每个数据点 `data[m * N .. (m+1)*N - 1]`（仅 800 Bytes）从 DRAM 读入 L1d 后，**立刻与全部 3 个质心算完距离再丢弃**，全轮迭代 DRAM 读取量直降 **3×**（$2.4\text{ GB} \to 800\text{ MB}$）；
- 彻底删除 `new double[M]` 堆分配，`minDist` 退化为一个标量寄存器变量 `double minDist = 1e30;`！

#### 杀手 3：识别框架代码里的“诱饵陷阱”——沿 $M$ 并行而非沿 $K$ 并行！
框架代码特意在 `WorkerArgs` 中预设了 `args.start = 0; args.end = K;`——这是一个典型的**性能误导陷阱**：
- 因为 $K = 3$，沿 $K$ 切分最多只能用到 3 个线程，且多线程同时读写同一 `clusterAssignments[m]` 与 `minDist[m]` 会引发严重的数据竞争（Data Race）；
- **正确并行轴**：严格遵守“只并行化一个函数”的规则，对占比最大（75%）的 **`computeAssignments` 沿样本维度 $M$（$10^6$）做 8 线程连续分块并行**！每个线程独占一段样本 `[mStart, mEnd)`，只读共享 `data` 与 `clusterCentroids`，独占写 `clusterAssignments[mStart .. mEnd-1]`，**零锁、零原子操作、零伪共享**！

> **Amdahl 定律验证**：假设优化前 `computeAssignments` 占 75%、`computeCost` 占 22%、`computeCentroids` 占 3%。即使只并行化 `computeAssignments` 一个函数，单靠多线程加速上限约为 $\frac{1}{0.25 + 0.75/8} \approx 2.9\times$；再叠加 `pow` $\to$ `diff*diff`（对串行 `computeCost` 也带来 ~2–3× 加速！）以及循环重排砍掉 3× DRAM 带宽，整体实测端到端加速比可达 **4.0×–5.5×**，远超官方 2.1× 的满分基准！

{% details Program 6 完整参考实现与迭代提速记录：kmeansThread.cpp（严格遵守单函数并行约束） %}

以下 `kmeansThread.cpp` 完整保留 `stoppingConditionMet` 与 `kMeansThread` 接口，仅对 `computeAssignments` 使用 `std::thread` 并行化（完全符合所有官方约束）：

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
  // Control work assignments (复用为数据点 m 的分块区间 [start, end))
  int start, end;

  // Shared by all functions
  double *data;
  double *clusterCentroids;
  int *clusterAssignments;
  double *currCost;
  int M, N, K;
} WorkerArgs;

/**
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
 * 优化后的平方距离辅助函数（供 computeAssignments 比较最近质心，省去 M*K 次 sqrt）
 */
static inline double distSq(const double *__restrict__ x,
                            const double *__restrict__ y, int nDim) {
  double accum = 0.0;
  for (int i = 0; i < nDim; i++) {
    double diff = x[i] - y[i];
    accum += diff * diff;
  }
  return accum;
}

/**
 * 保持精确 L2 距离语义（消除 pow() 开销，供 computeCost 及外部调用使用）
 */
double dist(double *x, double *y, int nDim) {
  return sqrt(distSq(x, y, nDim));
}

/**
 * 单线程工作块：对区间 [args->start, args->end) 内的数据点分配最近质心
 * 关键优化：外层循环 m、内层循环 k（2.4KB 质心常驻 L1d，800MB data 仅扫 1 遍，零堆分配）
 */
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

/**
 * 唯一多线程并行化的函数：沿样本维 M 启动 NUM_THREADS 个线程
 */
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

/**
 * 计算新质心（保持单线程，仅占总耗时 <4%）
 */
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

/**
 * 计算各簇代价（保持单线程，但自动受益于 dist() 消除 pow() 的加速）
 */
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

**典型迭代优化轨迹（`myth` 实测趋势）**：
1. 基线实现：1.00×（`computeAssignments` 占 ~73%，`computeCost` 占 ~24%）；
2. `pow(diff, 2)` $\to$ `diff * diff` + `distSq`：总提速跃升至 **~2.0×–2.5×**（同时优化了分配与代价计算）；
3. 循环重排（`m` 在外、`k` 在内 + 去掉 `minDist[M]`）：消除 2/3 的 DRAM 流量，累计提速至 **~2.8×–3.3×**；
4. 对 `computeAssignments` 沿 $M$ 启用 8 线程：累计总提速达 **~4.5×–6.0×**（此时瓶颈转移至不可并行化的单线程 `computeCost` 与 DRAM 带宽）。

{% enddetails %}

---

## 综合自测思考题

{% details 思考题 1：为什么在 Program 1 中如果改为“按 4 行分块交错”或“按像素交错”，性能表现会截然不同？ %}

- **按 4 行分块交错（`row += 4 * numThreads`）**：与单行交错一样，每行 6400 字节（100 个 64B 缓存行），零伪共享；4 行块尺寸仅占图像高度 1200 的 0.33%，负载均衡度与单行交错几乎完全一致，性能基本持平。
- **按像素交错（`col = tid; col += numThreads`）**：灾难性退化！原因有二：
  1. **严重伪共享（False Sharing）**：相邻 8 个线程写入的 8 个 `int`（32 Bytes）全部落在**同一条 64 字节 L1d 缓存行**中，每写一个像素都会触发 MESI 缓存一致性失效（`BusRdX`），引发剧烈跨核总线拥堵；
  2. **破坏空间局部性与硬件预取**：每个线程的写步长为 `8 * 4 = 32` 字节，且无法连续填满缓存行。

{% enddetails %}

{% details 思考题 2：在 Program 5（saxpy）中，如果将数组长度 N 从 20,000,000 缩小到 200,000，多线程 ISPC tasks 还会没有加速比吗？ %}

**会重新出现显著的多核加速比！**
- 当 $N = 200{,}000$ 时，单个数组大小仅为 $200{,}000 \times 4\text{ B} = 800\text{ KB}$，三个数组（`X`、`Y`、`result`）总计仅 **2.4 MB**，**完全可以驻留在 8 MB 共享 L3 缓存中**（并在切分给 4 核后进一步落入各核私有的 256 KB L2 缓存附近）！
- 此时数据不再经过瓶颈低至 ~28 GB/s 的片外 DRAM 总线，而是由每核独立的 L1/L2 带宽（单核 >100 GB/s）与 L3 切片带宽（聚合 >200 GB/s）供给；因为每核拥有独立的 L1/L2 端口，多线程的聚合访存带宽随核心数近似线性增长，从而重新展现出明显的多核加速比（但需注意 $N$ 过小时，ISPC task 派发与同步开销会反过来限制加速比）。

{% enddetails %}
