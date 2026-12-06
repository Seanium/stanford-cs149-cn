本精学导读面向 **Stanford CS149 Assignment 3: A Simple CUDA Renderer**（原版任务书与 Starter Code 完整对照见 **[讲义精译版](../../lab-asst3/)**），基于官方源码（`saxpy/`、`scan/`、`render/`）与目标硬件 **NVIDIA T4G（Turing CC 7.5）** 规格，系统打通从**底层硬件物理约束**到**数据并行原语构建**再到**零原子锁保序并行渲染器**的完整工程闭环。建议先配合 **[Lecture 07（GPU 架构与 CUDA）](../lec07-gpuarch/)** 与 **[Lecture 08（数据并行与 Scan 原语）](../lec08-dataparallel/)** 建立理论直觉，再逐阶段推进代码实现与性能调优。

---

## 一、核心脉络与直觉建立：为什么 Asst 3 是 GPU 系统工程的分水岭？

Assignment 3 总计 100 分（另含最高 10 分 Extra Credit），表面上是三道独立题目，实则是按**GPU 系统瓶颈演化规律**精密设计的三级工程阶梯：

| 实验模块 | 分值占比 | 核心工程问题 | 本质物理/算法矛盾 | 对应的 GPU 系统能力 |
| :--- | :---: | :--- | :--- | :--- |
| **Part 1: SAXPY** | 5 分 | 对比端到端总耗时与纯 Kernel 耗时 | PCIe 主机互联墙（~5.3 GB/s）vs 显存带宽（320 GB/s）的 60× 落差 | 异构内存管理、异步核函数计时、数据常驻原则 |
| **Part 2: Scan & `find_repeats`** | 10 分（+2 EC） | 实现工作高效排他前缀和与相邻重复索引提取 | 将串行依赖与不规则稀疏输出转化为规则无冲突的并行写入 | Blelloch 二叉树 Scan、Stream Compaction 流压缩范式 |
| **Part 3: CUDA Circle Renderer** | 72 代码 + 13 报告（+5/+5 EC） | 实现满足**原子性**与**严格输入顺序**的高速半透明圆渲染器 | **按圆并行**（竞态 + 发散）vs **按像素并行**（$10^{12}$ 级扫描爆炸）的双轴困境 | 2D 屏幕空间分块（Tiling）、片上 SRAM 协作剔除、寄存器累加、分级空间分桶 |

### 1.1 目标硅片硬件基线：NVIDIA T4 / T4G（Turing CC 7.5）

在 AWS `g5g.xlarge` 实例（CUDA 12.8，NVIDIA T4G 15 GiB 显存）上编写任何 CUDA 核函数前，必须先锚定 Compute Capability 7.5 的硬性硬件天花板——所有线程块大小、共享内存预算、像素粗化因子与性能预期都由这张表定量决定：

| 硬件维度（NVIDIA T4 / T4G, CC 7.5） | 精确规格 | 对 Asst 3 核函数设计的直接约束 |
| :--- | :--- | :--- |
| **SM 数量 / FP32 核心总数** | 40 SM / 2,560 FP32 Cores（64 Cores/SM） | 启动的 Thread Block 数须远大于 40（建议 $\ge 160$）才能饱和全部 SM 并隐藏长尾 |
| **单 SM 最大驻留线程数 / Warp 数** | 1,024 Threads / 32 Warps（最多 16 Blocks/SM） | 采用 256 线程/Block 时，单 SM 最多并发驻留 **4 个 Block**（达到 100% 占用率） |
| **单 SM 寄存器文件（Register File）** | 65,536 个 32-bit 寄存器（256 KB） | 100% 占用率（1,024 线程/SM）下每线程预算 $\le 64$ 个寄存器；超限将触发占用率骤降或 Local Memory Spill |
| **单 SM 片上 Shared Memory / L1** | 共享 96 KB SRAM，Shared Memory 上限 **64 KB** | 4 个 Block 并驻单 SM 时，单 Block 的 Shared Memory 须控制在 $\le 16\text{ KB}$ |
| **全局显存带宽（GDDR6）** | **320 GB/s**（256-bit @ 10 Gbps），实测流式可达 ~230–260 GB/s | SAXPY 纯 Kernel、大数组 Scan 与圆列表扫描的绝对吞吐上限 |
| **主机-GPU 互联带宽（AWS PCIe）** | Gen3 x16 理论 15.75 GB/s；Pageable Host Memory 实测约 **5.3 GB/s** | 跨 PCIe 往返比 GPU 内部显存慢 **40×–60×**；单次低算术强度算子无法靠卸载到 GPU 获益 |
| **单精度浮点算力与 Roofline 拐点** | 8.1 TFLOPS（FP32） $\implies$ 拐点 $I^* = \frac{8100}{320} \approx 25.3\text{ FLOP/B}$ | 算术强度远低于 25 FLOP/B 的算子（SAXPY、Scan、圆剔除）全属 **Memory-Bound** |

<div class="intuition-box" markdown="1">
<div class="box-label">第一性原理直觉 · 贯穿全作业的统一抽象</div>

GPU 并不是“更快的 CPU”，而是一台依靠**海量规则并发线程隐藏百周期访存延迟**、并依赖**片上高带宽 SRAM（Register + Shared Memory）放大数据复用**的吞吐型机器。Part 1 教你敬畏 PCIe 通信墙；Part 2 交给你把不规则过滤问题变成规则密集数组的工具（Prefix Sum）；Part 3 则逼迫你把两者合一——**把“全局显存中的百万圆 × 百万像素”压缩到“片上 Shared Memory 中的局部候选圆 × 寄存器中的局部像素”**。

</div>

---

## 二、Part 1 深度剖析：SAXPY 与 PCIe 互联墙的定量建模（5 分）

Part 1 对应 `saxpy/saxpy.cu` 与 `saxpy/main.cpp`，默认规模 $N = 10^8$（1 亿个 `float`），执行 $r_i = \alpha x_i + y_i$，并在 `main.cpp` 中连续执行 3 次计时循环（第 1 次通常包含 CUDA 上下文冷启动与驱动初始化开销，后 2 次反映稳态性能）。

### 2.1 算术强度、显存带宽与 PCIe 带宽的定量拆解

对于 $N = 10^8$ 个 `float`（每数组 $400\text{ MB} \approx 0.3725\text{ GiB}$）：

1. **有效访存总量**：核函数读 `x`（400 MB）、读 `y`（400 MB）、写 `result`（400 MB），总计：
   $$B_{\text{total}} = 3 \times 4 \times 10^8\text{ B} = 1.2 \times 10^9\text{ B} \approx 1.1176\text{ GiB}$$
2. **算术强度（Arithmetic Intensity）**：每元素仅 1 次乘加（2 FLOP）对应 12 字节读写：
   $$I_{\text{SAXPY}} = \frac{2\text{ FLOP}}{12\text{ B}} \approx 0.167\text{ FLOP/B} \ll 25.3\text{ FLOP/B}$$
   属于极端 **访存受限**（Memory-Bound）算子，计算单元几乎全程空等显存数据。
3. **纯 Kernel 时间（GPU 内部 GDDR6）**：`saxpy_kernel` 中相邻线程访问相邻下标（完美 128B Coalesced Access），在 T4G 上可持续跑出约 $230\text{–}260\text{ GB/s}$（标称 320 GB/s 的 72%–81%）：
   $$t_{\text{kernel}} \approx \frac{1.1176\text{ GiB}}{240\text{ GiB/s}} \approx 4.66\text{ ms}$$
4. **端到端时间（含 H2D 与 D2H 拷贝）**：
   `main.cpp` 通过常规 `new float[N]` 分配**可分页主机内存（Pageable Host Memory）**。由于操作系统随时可能换出或重映射虚拟页，GPU DMA 引擎无法直接发起物理直传，CUDA 驱动必须在内核态先由 CPU 将数据拷贝至**锁页中转缓冲区（Pinned Staging Buffer）**，再走 PCIe DMA 搬入显存。这一双重拷贝与芯片组开销使 AWS 实例实测有效总线带宽跌落至约 **5.3 GB/s**：
   $$t_{\text{PCIe}} \approx \frac{0.745\text{ GiB (H2D)} + 0.373\text{ GiB (D2H)}}{5.3\text{ GiB/s}} \approx 211\text{ ms}$$
   因此端到端总时间 $t_{\text{total}} \approx 216\text{ ms}$，**超过 97.5% 的时间消耗在 PCIe 搬运，真正做计算的时间不足 2.5%**！

```text
Host Side (CPU + System DRAM)                     Device Side (NVIDIA T4G GPU)
+-----------------------------------+             +----------------------------------+
| Pageable Heap: new float[N]       |             | Global Memory (GDDR6, 320 GB/s)  |
|   xarray, yarray, resultarray     |             |   device_x, device_y, dev_res    |
+----------------+------------------+             +-----------------+----------------+
                 | 1. CPU 内存拷贝（页表翻译 + 钉住）                 ^
                 v                                                  | 3. Coalesced 读写
+----------------+------------------+   2. PCIe DMA (~5.3 GB/s)     |    (~240 GB/s)
| Driver Pinned Staging Buffer      +==============================>+
+-----------------------------------+   (占比 > 97.5% 总耗时!)       v
                                                  +-----------------+----------------+
                                                  | 40 SMs · 2,560 FP32 Cores        |
                                                  | saxpy_kernel: ~4.7 ms (< 2.5%)   |
                                                  +----------------------------------+
```

### 2.2 计时同步语义与常见实现陷阱

- **异步发射计时陷阱**：`saxpy_kernel<<<blocks, threadsPerBlock>>>(...)` 是**异步非阻塞调用**，CPU 将启动指令推入 GPU 命令队列后立刻返回（微秒级）。若不在结束计时前显式插入 `cudaDeviceSynchronize()`，测得的将是 API 发射开销而非真实执行时间，算出的“带宽”会荒谬地飙升至数万 GB/s。
- **`cudaMemcpy` 的隐式同步语义**：在默认流（Default Stream）下，同步 `cudaMemcpy` 会等待此前所有同流核函数执行完毕并在传输彻底完成后才返回主机线程，因此端到端计时器放在 D2H `cudaMemcpy` 之后无需额外 `cudaDeviceSynchronize()`。
- **勿做多余的 `result` H2D 拷贝**：虽然任务书口头提及拷贝 `X, Y, result`，但 `saxpy_kernel` 会完全覆写 `device_result` 的每个元素，只需拷贝 `xarray` 与 `yarray` 到设备即可；多拷一次全零的 `resultarray`（400 MB）会白白浪费 ~75 ms 的 PCIe 传输时间。
- **32-bit 整型字节数溢出隐患**：Starter Code 中 `int totalBytes = sizeof(float) * 3 * N;` 与 `GBPerSec(int bytes, float sec)` 使用有符号 32 位 `int`。$N = 10^8$ 时 `totalBytes = 1.2e9` 侥幸未溢出（`< 2.147e9`），但只要命令行传入 `-n 200000000` 就会发生有符号整数溢出变成负数；工程上应统一升级为 `size_t`。

<div class="callout" markdown="1">
<strong>Part 1 思考题（Question 1 &amp; Question 2）标准分析框架</strong>

1. **Question 1（对比 Asst 1 的 CPU SAXPY）**：回顾 **[Asst 1 Program 5](../lab-asst1/)**，多核 CPU 本地 DDR4 持续带宽约 25–30 GB/s（现代服务器可达 100+ GB/s）。若仅执行单次 SAXPY 并计入 H2D/D2H 传输，GPU 端到端有效带宽（~5.2 GB/s）**显著慢于 CPU**；但剔除传输仅看纯 Kernel 时，GPU 凭借 ~240 GB/s 显存带宽比 CPU 快 **8×–10×**。
2. **Question 2（双计时器差异与硬件带宽一致性）**：端到端实测约 5.2 GB/s 与 AWS 可分页 PCIe 预期 5.3 GB/s 高度吻合；纯 Kernel 实测约 230–255 GB/s 与 T4 标称 320 GB/s GDDR6 带宽（考虑 ECC 与协议开销后约 75%–80% 利用率）高度吻合。结论：**使用 GPU 的第一铁律是让工作集常驻显存，用多轮高算术强度计算摊销一次性 PCIe 传输；必要时通过 `cudaHostAlloc` 锁页内存配合 CUDA Streams 重叠传输与计算**。
</div>

<details class="problem-details">
<summary>展开参考代码：Part 1 完整实现蓝图（<code>saxpy/saxpy.cu</code> 双计时器与内存安全）</summary>
<div class="details-body" markdown="1">

```cpp
float GBPerSec(size_t bytes, double sec) {
    return static_cast<float>(bytes) / (1024.0 * 1024.0 * 1024.0) / static_cast<float>(sec);
}

void saxpyCuda(int N, float alpha, float* xarray, float* yarray, float* resultarray) {
    size_t arrayBytes = sizeof(float) * static_cast<size_t>(N);
    size_t totalBytes = 3 * arrayBytes;

    const int threadsPerBlock = 512;
    const int blocks = (N + threadsPerBlock - 1) / threadsPerBlock;

    float* device_x = nullptr;
    float* device_y = nullptr;
    float* device_result = nullptr;

    // 1. 分配设备显存（不计入下方拷贝+执行计时）
    cudaMalloc(&device_x, arrayBytes);
    cudaMalloc(&device_y, arrayBytes);
    cudaMalloc(&device_result, arrayBytes);

    // 端到端计时开始
    double startTime = CycleTimer::currentSeconds();

    // 2. Host -> Device 拷贝输入数组（result 完全被覆写，无需 H2D 拷贝）
    cudaMemcpy(device_x, xarray, arrayBytes, cudaMemcpyHostToDevice);
    cudaMemcpy(device_y, yarray, arrayBytes, cudaMemcpyHostToDevice);

    // 3. 纯 Kernel 计时区间：必须以 cudaDeviceSynchronize() 收尾
    double kernelStartTime = CycleTimer::currentSeconds();
    saxpy_kernel<<<blocks, threadsPerBlock>>>(N, alpha, device_x, device_y, device_result);
    cudaDeviceSynchronize();
    double kernelEndTime = CycleTimer::currentSeconds();

    // 4. Device -> Host 拷回结果（同步 API，返回时传输已完成）
    cudaMemcpy(resultarray, device_result, arrayBytes, cudaMemcpyDeviceToHost);

    // 端到端计时结束
    double endTime = CycleTimer::currentSeconds();

    cudaError_t errCode = cudaPeekAtLastError();
    if (errCode != cudaSuccess) {
        fprintf(stderr, "WARNING: A CUDA error occured: code=%d, %s\n",
                errCode, cudaGetErrorString(errCode));
    }

    double overallDuration = endTime - startTime;
    double kernelDuration  = kernelEndTime - kernelStartTime;
    printf("Kernel-only BW by CUDA saxpy: %.3f ms\t\t[%.3f GB/s]\n",
           1000.f * kernelDuration, GBPerSec(totalBytes, kernelDuration));
    printf("Effective BW by CUDA saxpy:   %.3f ms\t\t[%.3f GB/s]\n",
           1000.f * overallDuration, GBPerSec(totalBytes, overallDuration));

    // 5. 释放设备显存
    cudaFree(device_x);
    cudaFree(device_y);
    cudaFree(device_result);
}
```

</div>
</details>

---

## 三、Part 2 深度剖析：Blelloch Exclusive Scan 与 Stream Compaction（10 分）

Part 2 对应 `scan/scan.cu`，包含两项计分测试（各 5 分，通过 `./checker.py scan` 和 `./checker.py find_repeats` 在 $N \in \{10^6, 10^7, 2\times 10^7, 4\times 10^7\}$ 随机数组上评分；单点满分要求 $T \le 1.20 \cdot T_{\text{ref}}$，追平 Thrust 额外奖 +2 分）。

### 3.1 为什么全局 Scan 必须采用 Work-Efficient Blelloch 算法？

设输入长度 $N$，测试框架 `cudaScan` 与 `cudaFindRepeats` 已通过 `nextPow2(N)` 将显存向上对齐到 2 的幂次 $M = 2^k$（注意：$N = 4 \times 10^7$ 时 $M = 2^{26} = 67{,}108{,}864$）。

- **Hillis-Steele 的工作量灾难**：共 $\log_2 M$ 轮，每轮对 $M - 2^d$ 个元素做加法，总工作量 $W_{\text{HS}} = M \log_2 M - (M - 1) = \Theta(M \log M)$。当 $M = 2^{26}$ 时，全局显存读写量被放大约 **26 倍**，完全淹没在 GDDR6 带宽墙中。
- **Blelloch 算法（二叉树 Up-Sweep + Down-Sweep）**：将数组视作满二叉树叶子，精确划分两阶段：
  1. **Up-Sweep（上扫归约）**：步长 $s = 2^d$ 从 $1$ 倍增至 $M/2$（共 $k$ 轮）。每轮仅活跃 $K = \frac{M}{2s}$ 对节点：
     $$A[(t+1)\cdot 2s - 1] \mathrel{+}= A[(t+1)\cdot 2s - 1 - s], \quad t \in [0, K)$$
     总加法数为 $\sum_{d=0}^{k-1} \frac{M}{2^{d+1}} = M - 1$。结束后每个对齐子树的右端点保存该子树总和，$A[M-1]$ 为全数组总和。
  2. **根节点清零**：置 $A[M - 1] \leftarrow 0$（代表整棵树左侧所有元素之和为 0）。
  3. **Down-Sweep（下扫分发）**：步长 $s = 2^d$ 从 $M/2$ 折半至 $1$（共 $k$ 轮），每轮同样活跃 $K = \frac{M}{2s}$ 对节点：
     $$\text{tmp} = A[\text{left}], \quad A[\text{left}] = A[\text{right}], \quad A[\text{right}] = \text{tmp} + A[\text{right}]$$
     不变量证明：若父节点 `right` 持有其子树左侧所有元素之和 $S_{\text{left}}$，则左子树左侧元素集合与父节点相同（得 $S_{\text{left}}$），右子树左侧元素等于父左侧加上原左子树和（得 $\text{tmp} + S_{\text{left}}$）。
  4. **复杂度结论**：总工作量 $W = 2(M - 1) = \Theta(M)$（**工作高效**），并行深度 $D = 2\log_2 M = \Theta(\log M)$。

![Blelloch 排他前缀和上扫与下扫平衡二叉树数据流图（来自 CS149 Lecture 08）](/assets/images/dataparallel_s16.png)

以 8 元素 `A = [3, 1, 7, 0, 4, 1, 6, 3]` 为例，逐层原地演化如下（括号标注本轮写入位置）：

```text
Index:                0    1    2    3    4    5    6    7
Initial A:         [  3,   1,   7,   0,   4,   1,   6,   3 ]
-------------------------------------------------------------------------
Up-Sweep:
  s=1 (K=4 pairs):    3   (4)   7   (7)   4   (5)   6   (9)   // (0,1),(2,3),(4,5),(6,7)
  s=2 (K=2 pairs):    3    4    7  (11)   4    5    6  (14)   // (1,3),(5,7)
  s=4 (K=1 pair ):    3    4    7   11    4    5    6  (25)   // (3,7) -> 总和 25
-------------------------------------------------------------------------
Clear Root:
  A[7] = 0:           3    4    7   11    4    5    6   (0)
-------------------------------------------------------------------------
Down-Sweep:
  s=4 (K=1 pair ):    3    4    7   (0)   4    5    6  (11)   // tmp=11, A[3]=0, A[7]=11
  s=2 (K=2 pairs):    3   (0)   7   (4)   4  (11)   6  (16)   // (1,3) & (5,7)
  s=1 (K=4 pairs):   (0)  (3)  (4) (11) (11) (15) (16) (22)   // 全部叶节点就位
-------------------------------------------------------------------------
Output (Exclusive): [ 0,   3,   4,  11,  11,  15,  16,  22 ]
```

### 3.2 Part 2 四大高频工程陷阱与边界条件

1. **陷阱一：固定发射 $M$ 个线程再用取模过滤（直接失去性能满分）**
   官方 README 明确点破：若每轮都启动 $\lceil M / 256 \rceil$ 个 Block，在 Kernel 内写 `if (idx % two_dplus1 == 0)`，当 $s \ge 16$ 时每条 Warp 里 31 个线程完全空转，最后几轮更是启动数十万个空 Block 只为执行 1 次加法！**正确做法**是每轮严格按活跃节点对数 $K = M / (2s)$ 启动 `blocks = (K + 255) / 256` 个 Block，线程 $t \in [0, K)$ 直接通过 `right = (t + 1) * two_dplus1 - 1` 精准定位。
2. **陷阱二：在 Host 端直接解引用设备指针 `result[M - 1] = 0`**
   `exclusive_scan` 是运行在 CPU 上的主机函数，但其参数 `input` 和 `result` 均指向 GPU 全局显存。在 CPU 上直接写 `result[M - 1] = 0` 会立刻触发 Segmentation Fault！必须调用 `cudaMemset(result + (M - 1), 0, sizeof(int))`（或启动单线程 Kernel）。
3. **陷阱三：32-bit 索引乘法溢出与 $N = 1$ 边界**
   当 $N = 4 \times 10^7$ 时 $M = 2^{26}$，虽然 `(t + 1) * two_dplus1` 恰好不超 `int` 上限（最大 $6.7 \times 10^7$），但为防止大数组测试溢出，内核索引变量应统一使用 `size_t`。此外检查 $N = 1$（`nextPow2(1) == 1`）：上扫条件 `two_d < M` 与下扫条件 `two_d >= 1`（`two_d = M >> 1 = 0`）均执行 0 次，仅执行 `cudaMemset(result, 0, sizeof(int))`，结果 `[0]` 严格正确。
4. **陷阱四：`cudaScan` 隐含的尾部未初始化区域与原地语义**
   阅读 `scan.cu` 第 83–95 行可见：`cudaScan` 将输入同时拷入 `device_input` 与 `device_result`，但 `[N, M)` 尾部**未清零**。对纯 `exclusive_scan` 而言，由于索引 `< N` 的排他前缀和只依赖其严格左侧元素，尾部垃圾值不会向左传播；但当你从 `find_repeats` 内部调用 `exclusive_scan(flags, length, scanned)` 时，若采用原地扫描或复用同一缓冲区，必须自己保证 `input != result` 时的拷贝或显式原地调用，并且严格清零 `flags[length - 1]` 及尾部！

### 3.3 `find_repeats`：GPU 流压缩（Stream Compaction）三步范式

`find_repeats` 要求返回所有满足 $i < L - 1 \land A[i] == A[i+1]$ 的索引 $i$，按升序紧凑写入 `device_output` 并返回总数。这是 GPU 编程最核心的**三步流压缩范式**：

1. **Step 1 — Predicate Marking（并行生成 0/1 标志）**：
   遍历 $i \in [0, M)$：
   $$\text{flags}[i] = \begin{cases} 1, & i < L - 1 \land A[i] == A[i+1] \\ 0, & i \ge L - 1 \text{ 或 } A[i] \neq A[i+1] \end{cases}$$
   **关键边界**：$i = L - 1$ 必须显式写 `0`（末元素无右邻居，且防止越界读 `A[L]`）。
2. **Step 2 — Exclusive Scan（计算无冲突写入位置）**：
   原地对 `flags` 执行 `exclusive_scan(flags, L, flags)`，得到偏移数组 `scanned`。此时每个命中位置 $i$ 对应的 `scanned[i]` 恰好是其左侧全部重复对的个数，即它在 `device_output` 中的唯一无竞争下标。
3. **Step 3 — Parallel Scatter & O(1) 读取总数**：
   - **相邻差分省内存技巧**：因为 $\text{flags}[i] \in \{0, 1\}$，所以 $\text{flags}[i] == 1 \iff \text{scanned}[i] \neq \text{scanned}[i + 1]$！这意味着 Scatter 核函数只需读取 `scanned` 一个数组即可判断是否命中，直接省下分配与读写第二份 `flags` 数组的全部显存带宽：
     ```cpp
     if (scanned[i] != scanned[i + 1]) device_output[scanned[i]] = i;
     ```
   - **总数提取**：由于 $\text{flags}[L - 1] = 0$，根据排他前缀和定义：
     $$\text{scanned}[L - 1] = \sum_{k=0}^{L-2} \text{flags}[k] = \text{totalRepeats}$$
     只需 1 次 4 字节的 `cudaMemcpy(&count, scanned + (L - 1), sizeof(int), cudaMemcpyDeviceToHost)` 即可精确拿到总数！（注意特判 $L \le 1$ 直接返回 0。）

<details class="problem-details">
<summary>展开参考代码与进阶路线：Part 2 完整实现（含追平 Thrust 的 +2 Extra Credit 架构）</summary>
<div class="details-body" markdown="1">

```cpp
__global__ void upsweep_kernel(int* data, size_t numPairs, size_t two_d, size_t two_dplus1) {
    size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= numPairs) return;

    size_t right = (t + 1) * two_dplus1 - 1;
    size_t left  = right - two_d;
    data[right] += data[left];
}

__global__ void downsweep_kernel(int* data, size_t numPairs, size_t two_d, size_t two_dplus1) {
    size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= numPairs) return;

    size_t right = (t + 1) * two_dplus1 - 1;
    size_t left  = right - two_d;
    int tmp = data[left];
    data[left]  = data[right];
    data[right] += tmp;
}

void exclusive_scan(int* input, int N, int* result) {
    if (N <= 0) return;
    size_t M = static_cast<size_t>(nextPow2(N));

    if (input != result) {
        cudaMemcpy(result, input, sizeof(int) * static_cast<size_t>(N), cudaMemcpyDeviceToDevice);
    }

    // 1. Up-Sweep: 步长 1 -> M/2，每轮仅发射活跃对数 K = M / (2*two_d)
    for (size_t two_d = 1; two_d < M; two_d <<= 1) {
        size_t two_dplus1 = two_d << 1;
        size_t numPairs = M / two_dplus1;
        int blocks = static_cast<int>((numPairs + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);
        upsweep_kernel<<<blocks, THREADS_PER_BLOCK>>>(result, numPairs, two_d, two_dplus1);
    }

    // 2. 设备端清零根节点（切忌在 CPU 解引用 result[M - 1]）
    cudaMemset(result + (M - 1), 0, sizeof(int));

    // 3. Down-Sweep: 步长 M/2 -> 1
    for (size_t two_d = M >> 1; two_d >= 1; two_d >>= 1) {
        size_t two_dplus1 = two_d << 1;
        size_t numPairs = M / two_dplus1;
        int blocks = static_cast<int>((numPairs + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);
        downsweep_kernel<<<blocks, THREADS_PER_BLOCK>>>(result, numPairs, two_d, two_dplus1);
    }
}

__global__ void mark_repeats_kernel(const int* input, int* flags, int length, size_t roundedLen) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= roundedLen) return;

    flags[idx] = (idx < static_cast<size_t>(length - 1) && input[idx] == input[idx + 1]) ? 1 : 0;
}

__global__ void scatter_repeats_kernel(const int* scanned, int* output, int length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length - 1) return;

    int pos = scanned[idx];
    if (pos != scanned[idx + 1]) {
        output[pos] = idx;
    }
}

int find_repeats(int* device_input, int length, int* device_output) {
    if (length <= 1) return 0;

    size_t roundedLen = static_cast<size_t>(nextPow2(length));
    int* device_flags = nullptr;
    cudaMalloc(&device_flags, sizeof(int) * roundedLen);

    int markBlocks = static_cast<int>((roundedLen + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);
    mark_repeats_kernel<<<markBlocks, THREADS_PER_BLOCK>>>(device_input, device_flags, length, roundedLen);

    // 原地扫描：device_flags 变为排他前缀和数组 scanned
    exclusive_scan(device_flags, length, device_flags);

    int scatterBlocks = (length - 1 + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    scatter_repeats_kernel<<<scatterBlocks, THREADS_PER_BLOCK>>>(device_flags, device_output, length);

    int totalRepeats = 0;
    cudaMemcpy(&totalRepeats, device_flags + (length - 1), sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(device_flags);
    return totalRepeats;
}
```

**如何追平 Thrust 赢取 +2 Extra Credit？**

上述全局内存 Blelloch 实现在 $M = 2^{26}$ 时发起 52 次核函数启动，尽管每轮元素减半，但最底层几轮仍反复将整个 256 MB 数组从 GDDR6 读出写回，总全局显存流量约为 $8M \times 4\text{ B}$。要逼近 Thrust（底层基于 CUB `DeviceScan`）的速度，需要消除无谓的全局显存往返：

1. **方案 A（三级分层 Shared Memory Scan，全局流量降至 3× 读写）**：
   - **Pass 1**：每个 Block（如 256 线程，每线程用 `int4` 向量化加载 4 个元素，单 Block 吞吐 1,024 元素）先在寄存器内局部扫描，再用 `__shfl_up_sync` 完成 Warp Scan，通过 Shared Memory 完成 Warp 间扫描，写回块内局部前缀和，并将该 Block 总和写入 `blockSums[blockIdx.x]`（规模缩小 $1024\times$）。
   - **Pass 2**：对 `blockSums` 递归执行同一 Scan（$N = 4 \times 10^7$ 时仅剩 ~39,063 个块和，两层即可收敛到单 Block）。
   - **Pass 3**：单次遍历将 `blockOffsets[blockIdx.x]` 加回对应 1,024 个元素。
2. **方案 B（单遍 Decoupled Look-Back，全局流量压至理论下界 2× = 1 读 1 写）**：
   这是 CUB / Thrust 的核心绝招——每个 Block 在片上完成局部 Scan 后，通过全局原子状态机（`X` 未就绪 / `A` 仅本块聚合和就绪 / `P` 全局前缀和就绪）向前回溯极少数相邻块即可拼出全局偏移，**单次 Kernel 发射即可打满 T4 的 GDDR6 240+ GB/s 物理极限**。

</div>
</details>

---

## 四、Part 3 深度剖析：高性能并行圆渲染器（85 分）

Part 3 是整个 CS149 最富代表性的 GPU 架构设计大题：你将从零重构 `render/cudaRenderer.cu`，在 8 个特征迥异的渲染场景中同时满足**严格的图形学正确性不变量**与**逼近甚至超越官方优化版 `render_ref` 的吞吐性能**。

### 4.1 问题本质：两大正确性不变量与双轴并行困境

渲染器将每个半透明圆 $(C_r, C_g, C_b, \alpha)$ 按应用输入的深度顺序（由远及近）通过 **Over 算子**混合到像素 $(P_r, P_g, P_b)$ 上：

$$
P_{\text{new}} = \alpha C + (1 - \alpha) P_{\text{old}}
$$

连续混合圆 1 与圆 2 展开可得：

$$
P_{1 \to 2} = \alpha_2 C_2 + (1 - \alpha_2)\alpha_1 C_1 + (1 - \alpha_2)(1 - \alpha_1) P_0 \neq P_{2 \to 1}
$$

由于 Over 混合**不满足交换律**，任何并行渲染器必须同时维持两条铁律：
1. **原子性（Atomicity）**：读取像素 RGBA $\to$ 混合计算 $\to$ 写回 RGBA 必须是原子临界区，禁止 Lost Update。
2. **局部保序性（Per-Pixel Order）**：若圆 $i$ 与圆 $j$（$i < j$）同时覆盖像素 $p$，则圆 $i$ 对 $p$ 的贡献必须严格先于圆 $j$ 生效。**关键推论：覆盖不同像素的圆之间完全没有任何顺序依赖！**

由此立刻看清为什么两种朴素并行分解全部失败：

| 并行分解轴 | 正确性（原子 + 保序） | 性能与微架构表现 | 致命缺陷 |
| :--- | :--- | :--- | :--- |
| **朴素按圆并行**（Starter Code：1 线程 = 1 圆） | **双重崩塌**：无锁导致随机撕裂条纹；即使加像素自旋锁也无法保证输入顺序 | `rgb` 仅启动 3 线程（39/40 SM 闲置）；`biglittle` 大小圆混杂触发灾难性 Warp Divergence | 既错又慢（最多得 12 分） |
| **朴素按像素并行**（1 线程 = 1 像素，顺序遍历所有圆） | **天然满分**：每像素仅由唯一线程独占写回，按 `c = 0..N-1` 遍历天然零原子锁且 100% 保序 | `rand1M` / `micro2M` 需执行 $10^{12}\text{–}2\times 10^{12}$ 次点-圆测试，全局显存读取量高达数十 TB | 算力与带宽双重爆炸 |
| **双轴融合：2D 屏幕分块 + 协作流压缩**（正解） | **天然满分**：单像素归属唯一线程，Shared Memory Scan 严格保序压缩候选圆 | 阶段 1 跨圆并行批量剔除（合并访存 + 广播复用）；阶段 2 跨像素并行寄存器累加 | **同时赢下正确性与极致吞吐** |

### 4.2 评测规则与 8 大计分场景定量画像

直接剖析 `render/checker.py`、`render/benchmark.cu` 与 `render/sceneLoader.cpp` 的真实源码，把评分机制和 8 个场景的几何负载全部量化摊平：

- **正确性判定（`benchmark.cu`）**：以随机种子渲染 1 帧 $1024 \times 1024$ 图像，与 CPU `refRenderer` 逐像素比对 RGB 通道（忽略 Alpha 通道），单通道绝对误差阈值 `0.1f`，全图最多容忍 5 个浮点边界舍入误差像素。官方承诺仅在尺寸为 **256 的倍数**的图像上测试。
- **性能评分（`checker.py`）**：每个场景以 `-b 0:4` 连续渲染 4 帧并记录单帧均值 **`Total = (Clear + Advance + Render) / 4`**（注意 `clearImage` 与 `advanceAnimation` 也计入总耗时！），重复 3 次取最小值 $T$，与本机 `render_ref` 最小值 $T_{\text{ref}}$ 对比：
  - 每场景 9 分 = 2 分正确性 + 7 分性能（8 场景共 72 分）；
  - $T \le 1.20 \cdot T_{\text{ref}}$ 得满 7 分性能；$T > 10 \cdot T_{\text{ref}}$ 得 0 分性能；中间区间按 $\lceil 7 \cdot T_{\text{ref}} / T \rceil$ 计分。

| 场景名称 | 圆总数 $N$ | 半径分布 $r$（归一化） | 单圆像素覆盖估计（$1024^2$） | 平均像素重绘层数（Overdraw） | README 参考耗时 $T_{\text{ref}}$ | 核心架构压力点 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `rgb` | 3 | $0.30$ | ~296,000 px | ~0.85 | 0.26 ms | 极少圆下的 SM 并行度与严格 R→G→B 保序 |
| `pattern` | 1,217 | $0.03125$ | ~3,217 px | ~3.7 | 0.40 ms | 规则重叠网格，检验 Tile 边界与保序精度 |
| `rand10k` | 10,000 | $[0.02, 0.08]$ | ~9,200 px | ~88 | 3.07 ms | 中等规模常规渲染吞吐基准 |
| `rand100k` | 100,000 | $[0.02, 0.08]$ | ~9,200 px | **~880** | 29.61 ms | 高 Overdraw 下的片上寄存器累加与 SRAM 广播复用 |
| `snowsingle` | 100,000 | $[0.0075, 0.24]$ | 异构分布 | 中高 | 19.72 ms | 昂贵雪花着色器（`sqrtf` / `expf` / 查表）的寄存器压力与分支消除 |
| `biglittle` | 10,000 | 9k 个 $0.25$ + 1k 个 $0.05$ | 206k px / 8.2k px | **~1,775** | 15.24 ms | **极端空间倾斜 + 巨圆重绘**：测试局部负载均衡与精确 `circleInBox` 剔除 |
| `rand1M` | 1,000,000 | $[0.009, 0.014]$ | ~435 px | ~415 | 230.48 ms | 百万圆筛选带宽墙 + 细粒度着色并行 |
| `micro2M` | 2,000,000 | $0.001$ | **~3.3 px** | **~6.3** | 439.94 ms | **终极筛选瓶颈**：几乎无着色工作，纯拼如何降低“Tile 数 × 200 万圆”的扫描乘积 |

### 4.3 核心架构：2D Screen-Space Tiling + 片上协作流压缩

先构建最干净、零额外全局显存开销、100% 确定性保序的 **Single-Level 2D Tiled Renderer** 主干架构：

1. **屏幕分块映射**：将 $W \times H$ 图像切分为互不重叠的 2D Tile（如基础版 $16 \times 16$ 像素，或像素粗化版 $32 \times 32$ 像素），**1 个 CUDA Thread Block（256 线程，`dim3(16, 16)`）唯一负责 1 个 Tile**。
2. **寄存器预取帧缓冲**：核函数入口处，每个线程将自己负责的像素（1×1 或 2×2）从 `imageData` 通过 128-bit `float4` 一次加载到片上寄存器 `accColor` 中；整个渲染过程**零全局帧缓冲读写**，全部圆处理完毕后仅执行 **1 次** `float4` 向量化写回！
3. **分批协作筛选（Chunked Cooperative Culling）**：
   Block 内 256 个线程协力，以 `CHUNK = 256` 步长顺序滑过 `0 .. numCircles - 1`：
   - **合并加载与圆-盒剔除（跨圆并行）**：线程 `linearTid` 读取全局第 `c = chunkStart + linearTid` 个圆的位置与半径（相邻线程读相邻圆，实现满分 Coalesced Load），调用 `circleInBoxConservative` + `circleInBox` 判定是否与当前 Tile 相交，写入 `sFlags[linearTid] ∈ {0, 1}`。
   - **片上保序流压缩**：调用官方 `sharedMemExclusiveScan(linearTid, sFlags, sScan, sScratch, 256)`。由于排他前缀和严格单调，所有 `hit == 1` 的线程把圆属性**按原输入递增顺序**紧凑写入 Shared Memory 数组 `sPosX/Y/Z[dst]`、`sRad[dst]`（以及非雪花场景下按需加载的 `sColR/G/B[dst]`）。
   - **跳过空批**：总命中数 `numHits = sScan[255] + sFlags[255]`。若 `numHits == 0`，全 Block 瞬间跳过着色循环，直接进入下一批 256 个圆！
4. **片上广播着色与寄存器累加（跨像素并行）**：
   每个线程顺序遍历 `k = 0 .. numHits - 1`：
   - 同一 Warp 内 32 个像素线程同时读**同一个** `sPosX[k]`、`sRad[k]`，触发 GPU Shared Memory **硬件 Broadcast（单周期零 Bank Conflict 多播）**！原本每个像素从全局显存各读 1 次圆数据，现在全 Tile 256~1,024 个像素共享 **1 次**全局读取，带宽复用率提升 **$256\times\text{–}1024\times$**！
   - 严格按 `k` 递增在寄存器 `accColor` 中完成点-圆测试与 Alpha 混合——**完全不需要任何原子操作或锁**！

```text
+========================================================================================+
|             2D Tiled CUDA Circle Renderer Pipeline (Per Thread Block / Tile)           |
+========================================================================================+
  1024x1024 Image ---> Grid of 32x32 Tiles (Each Tile = 32x32 px, Block = 16x16 threads,
                                            Each Thread handles 2x2 pixels in registers)

  [Init]  Load 2x2 pixels via float4 -> Registers accColor[2][2]
          Compute Tile AABB [boxL, boxR] x [boxB, boxT]

  ====== Loop chunkStart = 0, 256, 512, ..., numCircles (Strict Input Order) ======
  |
  |  [Stage 1 · Circle-Parallel Culling (Coalesced Global Load)]
  |    c = chunkStart + linearTid  (linearTid = threadIdx.y * blockDim.x + threadIdx.x!)
  |    hit = (c < numCircles) && circleInBoxConservative(...) && circleInBox(...)
  |    sFlags[linearTid] = hit
  |    __syncthreads()
  |
  |  [Stage 2 · Shared-Memory Order-Preserving Compaction]
  |    sharedMemExclusiveScan(linearTid, sFlags, sScan, sScratch, 256)
  |    if (hit): pack (px, py, pz, rad[, rgb]) into SoA Shared Mem at dst = sScan[tid]
  |    __syncthreads()
  |    numHits = sScan[255] + sFlags[255]
  |
  |  [Stage 3 · Pixel-Parallel Register Shading (SRAM Broadcast, ZERO Atomics)]
  |    for k = 0 .. numHits - 1:
  |        broadcast sPosX[k], sPosY[k], sPosZ[k], sRad[k] to all 256 threads
  |        update accColor[0..1][0..1] in registers if dist^2 <= rad^2
  |    __syncthreads()   // 保护下一轮覆写 Shared Memory
  =================================================================================

  [Finish] Store accColor[2][2] back to Global Memory (Single 128-bit float4 per pixel)
```

### 4.4 六大微架构与调试致命陷阱（Debugging Pitfalls）

在真实开发 Asst 3 时，90% 的隐蔽 Bug 与性能断崖全部来自以下六个细节：

<div class="callout" markdown="1">
<strong>陷阱 1（最高频 Bug）：<code>circleBoxTest.cu_inl</code> 的参数顺序是 <code>boxT</code> 在 <code>boxB</code> 之前！</strong>

仔细核对 `circleBoxTest.cu_inl` 源码签名：
`circleInBox(float circleX, float circleY, float circleRadius, float boxL, float boxR, float boxT, float boxB)`
绝大多数工程师习惯性写成 `(boxL, boxR, boxB, boxT)`！一旦写反，`boxT < boxB` 导致 `circleY >= boxB - r && circleY <= boxT + r` 几乎恒假，整屏圆神秘消失或仅剩极少数残片。**调用时务必牢记 `L, R, T, B`（左右上下，且满足 $R \ge L,\; T \ge B$）！**
</div>

<div class="callout" markdown="1">
<strong>陷阱 2（最高危死锁/错乱）：2D Block 的 <code>linearTid</code> 必须行主序，且严禁部分线程提前 <code>return</code>！</strong>

1. **行主序铁律**：CUDA 硬件严格按 `threadIdx.y * blockDim.x + threadIdx.x` 将 2D 线程块切分为每 32 线程一组的 Warp。官方 `exclusiveScan.cu_inl` 的 `warpScanInclusive` 内部使用 `__activemask()`、`__ballot_sync` 和 `__syncwarp(mask)`，假设相邻 32 个 `threadIndex` 同属一个硬件 Warp。若误写成 `threadIdx.x * blockDim.y + threadIdx.y`，在 Turing（CC 7.5 独立线程调度 ITS）上会直接导致 Scan 算错甚至死锁！
2. **禁止越界线程提前返回**：如果图像尺寸非 Tile 整数倍，或当前批次 `c >= numCircles`，绝不能写 `if (pixX >= width) return;`——因为所有 256 个线程必须全体到达 `__syncthreads()` 和 `sharedMemExclusiveScan()`！正确做法是用条件判断仅屏蔽越界线程的全局读写与着色，让其正常参与同步屏障。
</div>

3. **陷阱 3：Shared Memory 布局（SoA vs AoS）与 100% Occupancy 容量账本**
   - 256 线程下片上数组总量：`sFlags[256]`（1 KB）+ `sScan[256]`（1 KB）+ `sScratch[512]`（2 KB）+ `sPosX/Y/Z[256]`（3 KB）+ `sRad[256]`（1 KB）+ `sColR/G/B[256]`（3 KB）= **11 KB / Block**（雪花模式甚至只需 8 KB）。
   - 单 SM 上限 64 KB Shared Memory，11 KB 允许 **4 个 256-thread Block 全速并驻**（$4 \times 11 = 44\text{ KB} \le 64\text{ KB}$），稳保 **100% 理论线程占用率（1,024 threads/SM）**。
   - **SoA 拆分优势**：将 `float3` 拆成独立的 `sPosX/Y/Z` 数组（4B 步长）而非 `float3 sPos[256]`（12B 步长），彻底避免阶段 1/2 写入时的 3-way Shared Memory Bank Conflict。
4. **陷阱 4：模板特化消除内层分支与寄存器溢出**
   Starter Code 在 `shadePixel` 最内层循环里判断 `if (sceneName == SNOWFLAKES ...)`。即便所有线程走同一分支，雪花路径中的 `sqrtf`、`expf` 和 `lookupColor` 也会把整个核函数的寄存器占用撑爆，导致 `rand100k`/`biglittle` 的占用率暴跌。用 `template <bool IsSnowflake>` 编译期特化核函数，可让编译器对常规场景执行彻底死代码消除（DCE），显著压低每线程寄存器数；同时在非雪花场景下仅在 `hit == 1` 时才读全局 `color` 数组，避免为未命中的圆白白浪费 12B 全局读取。
5. **陷阱 5：`circleInBox` 精筛消除 21.5% 假阳性与像素中心紧凑包围盒**
   圆的外接正方形有 $1 - \frac{\pi}{4} \approx 21.5\%$ 的四角空白区。先用 `circleInBoxConservative` 快速短路，通过后再补一次精确 `circleInBox`（仅多 2 次 clamp + 2 次乘加），可在 `biglittle` 与 `rand100k` 中直接砍掉超过五分之一的无效 Tile-圆配对。更进一步，由于点-圆测试只检验像素中心 `invW * (x + 0.5f)`，Tile 有效包围盒还可收紧 0.5 像素至 `[invW*(tileStartX+0.5f), invW*(tileEndX-0.5f)]`（需保证 `tileEndX > tileStartX`），对 `micro2M` 这类超小圆能进一步减少跨边界假命中！
6. **陷阱 6：全局内存 OOM 静默失败与 `cudaCheckError` 延迟归因**
   在 `rand1M`（100 万圆）与 `micro2M`（200 万圆）下，切忌为每个 Tile 预分配定长全局候选数组（例如 `4096 Tiles × 2M × 4B = 32 GB`，直接撑爆 T4G 15 GB 显存）。所有 CUDA API 调用务必用官方 README 提供的 `cudaCheckError(...)` 宏包裹，且在调试阶段紧跟每次 Kernel 启动执行 `cudaCheckError(cudaDeviceSynchronize())`——因为未捕获的异步内核错误会延迟到下一条无关 API 才报错。

### 4.5 攻克 `rand1M` 与 `micro2M` 的性能跃迁：突破“Tile 数 × 圆数”带宽墙

做一道决定满分与 Extra Credit 分水岭的定量算术题。考察最苛刻的 **`micro2M`**（$N = 2 \times 10^6$ 个 $r = 0.001$ 微圆，$1024 \times 1024$ 图像）：

- **基础 $16 \times 16$ 单层 Tiling 的物理下界**：
  整张图有 $64 \times 64 = 4{,}096$ 个 Block。每个 Block 独立扫描全部 200 万个圆（每圆读取 `pos` 12B + `rad` 4B = 16B）：
  $$\text{总圆-盒测试数} = 4{,}096 \times 2 \times 10^6 \approx 8.19 \times 10^9 \text{ 次}$$
  $$\text{总全局显存读取量} = 4{,}096 \times 2 \times 10^6 \times 16\text{ B} \approx \mathbf{131.1\text{ GB}}$$
  即便吃满 T4G 240 GB/s 持续带宽，**单靠读圆列表的绝对时间下界就高达 $\frac{131.1}{240} \approx 546\text{ ms}$**（已经慢于 `render_ref` 的 `439.9 ms`！）。

为了把这 131 GB 扫描流量直接削减 **4× 至 64×**，工程上有三条逐级进阶的优化路径：

| 优化策略 | 核心机制 | `micro2M` 全局扫描流量 | 理论带宽下界（@240 GB/s） | 实现复杂度与适用性 |
| :--- | :--- | :---: | :---: | :--- |
| **基线：$16 \times 16$ 单层 Tiling** | 4,096 Blocks，每线程 1×1 像素 | 131.1 GB | ~546 ms | 最简单，但 `micro2M` 撞带宽墙 |
| **策略 A：2×2 像素粗化（$32 \times 32$ Tile）** | 仍用 256 线程/Block，每线程在寄存器持 2×2=4 像素，Grid 骤减为 1,024 Blocks | **32.8 GB**（立降 **4×**） | **~136 ms** | **性价比极高！** 改动极小，零额外显存，可全场景达标甚至超 `render_ref` |
| **策略 B：两级 Super-Tile 分层裁剪** | Pass 1：$8 \times 8 = 64$ 个 $128\times 128$ Super-Tile 预筛生成紧凑候选列表；Pass 2：$32\times 32$（或 $16\times 16$）Fine Tile 仅扫所属 Super-Tile 列表 | Pass 1: 2.05 GB + Pass 2: ~1.05 GB = **3.1 GB**（暴降 **42×**） | **~13 ms** | 需两遍 Kernel + 少量显存（~10 MB），轻松冲击 **+5 Extra Credit** |
| **策略 C：Circle-Parallel 分桶 + 稳定 Radix Sort** | 1 线程/圆计算跨越的 Tile 范围 $\to$ Scan 计算偏移 $\to$ 发射 `(tileId, circleId)` $\to$ CUB/Thrust 稳定 Radix Sort $\to$ Fine Tile 仅扫本 Tile 区间 | 读圆 **1 遍（32 MB）** + 排序 ~2.5M 对（~60 MB） | **~4–8 ms** | `micro2M`/`rand1M` 速度天花板；但 `biglittle` 巨圆会生成过多对，需按圆半径/总对数自适应回退至策略 A/B |

<div class="takeaway" markdown="1">

**实操选型建议**：
1. **稳拿 72/72 满分的最短路径**：直接实现 **策略 A（256 线程/Block + 2×2 像素粗化 $\implies$ $32 \times 32$ Tile + Shared Memory Scan + SoA 缓冲 + 模板特化）**。每线程 4 个 `float4` 仅需 16 个寄存器（总寄存器远低于 64 阈值），$32 \times 32$ Tile 将全图 Block 数压至 1,024（仍远超 T4 的 40 SM × 4 = 160 并发容量），一举把 `rand1M` 与 `micro2M` 的扫描流量砍掉 4 倍！
2. **冲击 +5 分 Extra Credit**：在策略 A 之上，当 `numCircles >= 50000` 时启用 **策略 B（8×8 Super-Tile 预筛）**——利用 `exclusive_scan` 精确计算每个 Super-Tile 的命中数与偏移（避免定长数组溢出），然后让 Fine Tile 核函数仅遍历所属 Super-Tile 的紧凑索引列表，在 `micro2M` 上可将渲染时间从数百毫秒一路压进 20 ms 以内！

</div>

<details class="problem-details">
<summary>展开参考代码：Part 3 参数化高性能 2D Tiled CUDA Renderer 完整实现（<code>render/cudaRenderer.cu</code>）</summary>
<div class="details-body" markdown="1">

下面给出完整、可直接嵌入 `cudaRenderer.cu` 的参数化实现：只需修改 `PPT_X` / `PPT_Y`（Pixels Per Thread）即可在 `1x1`（$16 \times 16$ Tile）与 `2x2`（$32 \times 32$ 粗化 Tile）之间一键切换，且同时内置了像素中心紧凑包围盒、SoA 零冲突共享内存布局、模板特化与按需颜色加载。

```cpp
// 置于 cudaRenderer.cu 顶部（必须在 #include "exclusiveScan.cu_inl" 之前定义 SCAN_BLOCK_DIM）
#define BLOCK_DIM_X 16
#define BLOCK_DIM_Y 16
#define BLOCK_SIZE  (BLOCK_DIM_X * BLOCK_DIM_Y) // 256 threads/block
#define SCAN_BLOCK_DIM BLOCK_SIZE

// 2x2 像素粗化：每个 16x16 Block 负责 32x32 像素 Tile，全局扫描流量立降 4x
#define PPT_X 2
#define PPT_Y 2
#define TILE_W (BLOCK_DIM_X * PPT_X) // 32
#define TILE_H (BLOCK_DIM_Y * PPT_Y) // 32

#include "circleBoxTest.cu_inl"
#include "exclusiveScan.cu_inl"

template <bool IsSnowflake>
__device__ __inline__ void
shadePixelInRegister(
    float pixelCenterX, float pixelCenterY,
    float px, float py, float pz, float rad,
    float rCol, float gCol, float bCol,
    float4& accColor)
{
    float diffX = px - pixelCenterX;
    float diffY = py - pixelCenterY;
    float pixelDist = diffX * diffX + diffY * diffY;
    float maxDist = rad * rad;

    if (pixelDist > maxDist)
        return;

    float3 rgb;
    float alpha;

    if (IsSnowflake) {
        const float kCircleMaxAlpha = .5f;
        const float falloffScale = 4.f;

        float normPixelDist = sqrtf(pixelDist) / rad;
        rgb = lookupColor(normPixelDist);

        float maxAlpha = .6f + .4f * (1.f - pz);
        maxAlpha = kCircleMaxAlpha * fmaxf(fminf(maxAlpha, 1.f), 0.f);
        alpha = maxAlpha * expf(-1.f * falloffScale * (pixelDist / maxDist));
    } else {
        rgb = make_float3(rCol, gCol, bCol);
        alpha = .5f;
    }

    float oneMinusAlpha = 1.f - alpha;
    accColor.x = alpha * rgb.x + oneMinusAlpha * accColor.x;
    accColor.y = alpha * rgb.y + oneMinusAlpha * accColor.y;
    accColor.z = alpha * rgb.z + oneMinusAlpha * accColor.z;
    accColor.w = alpha + accColor.w;
}

template <bool IsSnowflake>
__global__ void kernelRenderTile() {
    // 铁律：严格行主序线性编号，保证每 32 个相邻 linearTid 同属一个硬件 Warp
    const int linearTid = threadIdx.y * blockDim.x + threadIdx.x;

    const int width  = cuConstRendererParams.imageWidth;
    const int height = cuConstRendererParams.imageHeight;
    const int numCircles = cuConstRendererParams.numCircles;
    const float invWidth  = 1.f / width;
    const float invHeight = 1.f / height;

    // 当前 Tile 的像素范围与精确像素中心包围盒 [boxL, boxR] x [boxB, boxT]
    const int tileStartX = blockIdx.x * TILE_W;
    const int tileStartY = blockIdx.y * TILE_H;
    const int tileEndX   = min(tileStartX + TILE_W, width);
    const int tileEndY   = min(tileStartY + TILE_H, height);

    const float boxL = invWidth  * (static_cast<float>(tileStartX) + 0.5f);
    const float boxR = invWidth  * (static_cast<float>(max(tileEndX - 1, tileStartX)) + 0.5f);
    const float boxB = invHeight * (static_cast<float>(tileStartY) + 0.5f);
    const float boxT = invHeight * (static_cast<float>(max(tileEndY - 1, tileStartY)) + 0.5f);

    // 1. 预加载本线程负责的 PPT_Y x PPT_X 个像素到寄存器（全过程零帧缓冲全局读写）
    float4 accColor[PPT_Y][PPT_X];
    float  pixCenterX[PPT_X];
    float  pixCenterY[PPT_Y];
    int    pixX[PPT_X];
    int    pixY[PPT_Y];

    #pragma unroll
    for (int ix = 0; ix < PPT_X; ix++) {
        pixX[ix] = tileStartX + threadIdx.x * PPT_X + ix;
        pixCenterX[ix] = invWidth * (static_cast<float>(pixX[ix]) + 0.5f);
    }
    #pragma unroll
    for (int iy = 0; iy < PPT_Y; iy++) {
        pixY[iy] = tileStartY + threadIdx.y * PPT_Y + iy;
        pixCenterY[iy] = invHeight * (static_cast<float>(pixY[iy]) + 0.5f);
        #pragma unroll
        for (int ix = 0; ix < PPT_X; ix++) {
            if (pixX[ix] < width && pixY[iy] < height) {
                int offset = 4 * (pixY[iy] * width + pixX[ix]);
                accColor[iy][ix] = *(float4*)(&cuConstRendererParams.imageData[offset]);
            }
        }
    }

    // 2. 片上 Shared Memory（SoA 布局消除 Bank Conflict，单 Block 仅占 ~11 KB）
    __shared__ uint  sFlags[BLOCK_SIZE];
    __shared__ uint  sScan[BLOCK_SIZE];
    __shared__ uint  sScratch[2 * BLOCK_SIZE];

    __shared__ float sPosX[BLOCK_SIZE];
    __shared__ float sPosY[BLOCK_SIZE];
    __shared__ float sPosZ[BLOCK_SIZE];
    __shared__ float sRad[BLOCK_SIZE];
    __shared__ float sColR[BLOCK_SIZE];
    __shared__ float sColG[BLOCK_SIZE];
    __shared__ float sColB[BLOCK_SIZE];

    // 3. 分批协作扫描全局圆列表（每次 256 个圆，严格保序）
    for (int chunkStart = 0; chunkStart < numCircles; chunkStart += BLOCK_SIZE) {
        int c = chunkStart + linearTid;
        float px = 0.f, py = 0.f, pz = 0.f, rad = 0.f;
        uint hit = 0;

        if (c < numCircles) {
            int idx3 = 3 * c;
            float3 p = *(float3*)(&cuConstRendererParams.position[idx3]);
            px = p.x; py = p.y; pz = p.z;
            rad = cuConstRendererParams.radius[c];

            // 注意参数顺序：circleInBox*(px, py, rad, boxL, boxR, boxT, boxB)！
            if (circleInBoxConservative(px, py, rad, boxL, boxR, boxT, boxB)) {
                hit = static_cast<uint>(circleInBox(px, py, rad, boxL, boxR, boxT, boxB));
            }
        }

        sFlags[linearTid] = hit;
        __syncthreads();

        // 片上排他前缀和：将命中圆严格按原顺序紧凑压缩
        sharedMemExclusiveScan(linearTid, sFlags, sScan, sScratch, BLOCK_SIZE);

        if (hit) {
            uint dst = sScan[linearTid];
            sPosX[dst] = px;
            sPosY[dst] = py;
            sPosZ[dst] = pz;
            sRad[dst]  = rad;
            // 非雪花场景仅对命中圆读取全局颜色，避免未命中圆浪费带宽
            if (!IsSnowflake) {
                int idx3 = 3 * c;
                float3 col = *(float3*)(&cuConstRendererParams.color[idx3]);
                sColR[dst] = col.x;
                sColG[dst] = col.y;
                sColB[dst] = col.z;
            }
        }

        __syncthreads();

        // 计算本批命中数；若为 0 则整个 Block 立刻跳过着色循环
        uint numHits = sScan[BLOCK_SIZE - 1] + sFlags[BLOCK_SIZE - 1];

        for (uint k = 0; k < numHits; k++) {
            float cx  = sPosX[k];
            float cy  = sPosY[k];
            float cz  = sPosZ[k];
            float cr  = sRad[k];
            float crR = IsSnowflake ? 0.f : sColR[k];
            float crG = IsSnowflake ? 0.f : sColG[k];
            float crB = IsSnowflake ? 0.f : sColB[k];

            #pragma unroll
            for (int iy = 0; iy < PPT_Y; iy++) {
                #pragma unroll
                for (int ix = 0; ix < PPT_X; ix++) {
                    if (pixX[ix] < width && pixY[iy] < height) {
                        shadePixelInRegister<IsSnowflake>(
                            pixCenterX[ix], pixCenterY[iy],
                            cx, cy, cz, cr, crR, crG, crB,
                            accColor[iy][ix]);
                    }
                }
            }
        }

        // 必须同步：确保全块线程读完本批共享内存后，下一轮才能覆写
        __syncthreads();
    }

    // 4. 单次 128-bit 向量化写回全局帧缓冲
    #pragma unroll
    for (int iy = 0; iy < PPT_Y; iy++) {
        #pragma unroll
        for (int ix = 0; ix < PPT_X; ix++) {
            if (pixX[ix] < width && pixY[iy] < height) {
                int offset = 4 * (pixY[iy] * width + pixX[ix]);
                *(float4*)(&cuConstRendererParams.imageData[offset]) = accColor[iy][ix];
            }
        }
    }
}

void CudaRenderer::render() {
    dim3 blockDim(BLOCK_DIM_X, BLOCK_DIM_Y);
    dim3 gridDim(
        (image->width  + TILE_W - 1) / TILE_W,
        (image->height + TILE_H - 1) / TILE_H);

    if (sceneName == SNOWFLAKES || sceneName == SNOWFLAKES_SINGLE_FRAME) {
        kernelRenderTile<true><<<gridDim, blockDim>>>();
    } else {
        kernelRenderTile<false><<<gridDim, blockDim>>>();
    }
    cudaDeviceSynchronize();
}
```

</div>
</details>

### 4.6 Write-Up 报告高分清单（13 分 + 5 分 Part 1 分析）

官方对 `writeup.pdf` 有明确评审维度，撰写时直接对照以下六点提供**定量数据与实验归因**，避免空泛叙述：
1. **顶部署名与硬件平台**：标明成员姓名、SUNet ID、AWS 实例型号（`g5g.xlarge`，NVIDIA T4G，CC 7.5，CUDA 12.8）与完整 `./checker.py` 成绩表。
2. **Part 1 双计时器定量分析**：给出纯 Kernel 带宽 vs 端到端带宽实测表，明确用 Pageable Host Memory + Staging Copy 解释 ~5.3 GB/s PCIe 瓶颈，并与 Asst 1 CPU 结果横向对比。
3. **任务分解与硬件映射**：清晰说明 Grid/Block/Thread/Warp 如何映射到 Screen Tiles、Circle Chunks 与寄存器像素网格，给出单 Block 共享内存与寄存器容量核算。
4. **同步边界说明**：逐处标明核函数内 `__syncthreads()` 与 `sharedMemExclusiveScan` 内 `__syncwarp()` 的精确目的，并解释为何完全消除了全局原子锁。
5. **通信与带宽缩减量化**：量化帧缓冲寄存器累加（全局写入从 $O(\text{Overdraw})$ 降至 $1\times$）、Shared Memory 广播复用（$256\times$）、2×2 像素粗化（全局圆扫描降 $4\times$）或 Super-Tile 两级裁剪（降 $40\times$）的字节数对比。
6. **迭代演进与实证剖析**：展示至少 2–3 个版本（如 16×16 朴素分块 $\to$ 精确 `circleInBox` + 模板特化 $\to$ 32×32 像素粗化 / 两级分桶）在 `biglittle`、`snowsingle`、`micro2M` 上的实测耗时对比表，说明每一步优化是如何由瓶颈测量驱动的。

---

## 五、高阶自测思考题（可展开深度解析）

请先独立推演并手算关键数据，再点击展开核对解析。

<details class="problem-details">
<summary>自测题 1：若把 Part 1 的主机数组改用 <code>cudaHostAlloc</code> 锁页内存，SAXPY 端到端速度就能超过 CPU 吗？</summary>
<div class="details-body" markdown="1">

**解析：依然不能（在单次 SAXPY 下仍慢于现代多核 CPU 本地内存）！**

1. **定量核算**：使用 `cudaHostAlloc`（Pinned Memory）消除了驱动层的 CPU 中转拷贝，使 DMA 直达主机物理页，PCIe Gen3 x16 有效单向带宽可从 ~5.3 GB/s 提升至 **~11–12 GB/s**（Gen4 x16 约 ~24–25 GB/s）。
2. **端到端耗时**：搬运 1.1176 GiB 仍需 $\frac{1.1176}{12} \approx 93\text{ ms}$（加上 4.7 ms 纯 Kernel 共 ~98 ms），端到端有效带宽约 **11.4 GB/s**。
3. **对比 CPU**：即使是 Asst 1 中的四核桌面 CPU（双通道 DDR4），持续本地内存带宽也能达到 **25–30 GB/s**（服务器多通道 DDR4/DDR5 可达 150–300 GB/s），且无需跨总线搬运。
4. **本质结论**：锁页内存可把 PCIe 传输加速 2×，但无法改变 PCIe 带宽与本地 DRAM/GDDR6 带宽的数量级落差。只有让数据驻留 GPU 并在显存内连续执行数十次以上算子（或执行高算术强度算子如大矩阵乘法 GEMM），GPU 才能摊销搬运成本。

</div>
</details>

<details class="problem-details">
<summary>自测题 2：<code>scan.cu</code> 的 <code>cudaScan</code> 没有将 <code>[N, nextPow2(N))</code> 尾部清零，为什么 <code>exclusive_scan</code> 结果依然正确，但 <code>find_repeats</code> 若不清零尾部却可能出错？</summary>
<div class="details-body" markdown="1">

**解析**：

1. **为什么纯 `exclusive_scan` 不受尾部垃圾值影响？**
   在 Blelloch 二叉树中，任意节点 $u$ 的上扫归约只合并其自身子树的值；根节点 $A[M-1]$ 在进入下扫前会被**无条件置零**，彻底切断“全树总和（含尾部垃圾值）”的向下传播！在下扫过程中，节点只将父节点传来的左侧和传给左孩子，并将“父左侧和 + 原左子树和”传给右孩子。由于所有有效下标 $i < N$ 均严格位于尾部下标 $[N, M)$ 的左侧，**任何尾部子树和永远只可能流向更右侧的尾部下标，绝不会向左回流到 $[0, N)$**，而 `cudaScan` 最终只拷回前 $N$ 个元素。
2. **为什么 `find_repeats` 必须显式置零 `flags[L - 1]`（及尾部）？**
   - 当 $i = L - 1$ 时，`input[L - 1]` 没有右邻居，若漏写 `flags[L - 1] = 0`，不仅可能越界读 `input[L]`，更会污染 `scanned[L - 1]`（或导致 `L - 2` 处用 `scanned[L-2] != scanned[L-1]` 正常但 `scanned[L-1]` 与 `totalRepeats` 的关系失效——若用 `scanned[L-1] + flags[L-1]` 也会出错）。
   - 若直接按 `roundedLen` 启动 `mark_repeats_kernel` 并将 `idx >= length - 1` 统一置 0，则既保证逻辑无越界，又保证 `scanned[length - 1]` 严格等于全部重复对总数，零额外分支隐患。

</div>
</details>

<details class="problem-details">
<summary>自测题 3：在 <code>dim3(16, 16)</code> 的 Block 中，为什么误写 <code>linearTid = threadIdx.x * blockDim.y + threadIdx.y</code> 会在 Turing（CC 7.5）上导致 <code>sharedMemExclusiveScan</code> 算错甚至挂死？</summary>
<div class="details-body" markdown="1">

**解析**：

1. **硬件 Warp 绑定不可更改**：NVIDIA GPU 硬件永远按 **x 维最快变化**（行主序）将线程划分进 32 线程的 Warp：
   $$\text{hwLinearId} = \text{threadIdx.y} \times \text{blockDim.x} + \text{threadIdx.x}, \quad \text{warpId} = \lfloor \text{hwLinearId} / 32 \rfloor$$
   对 `dim3(16, 16)` 而言，Hardware Warp 0 包含 `y = 0, x = 0..15` 与 `y = 1, x = 0..15`。
2. **列主序导致的双重毁灭**：
   - 若误写列主序 `linearTid = threadIdx.x * 16 + threadIdx.y`，则 Hardware Warp 0 内的 32 个线程算出的 `linearTid` 变成了 `{0, 1, 16, 17, 32, 33, ..., 240, 241}`——**分散在 8 个不同的逻辑 Warp 中**！
   - 翻看 `exclusiveScan.cu_inl` 第 59–76 行：`warpScanInclusive` 用 `lane = threadIndex & 31` 计算掩码 `mask = __ballot_sync(full, lane < size)` 并调用 `__syncwarp(mask)`，且假设 `pos = 2 * threadIndex - (threadIndex & 31)` 对应的 32 个连续槽位由**同一物理 Warp 同步执行**。列主序下：
     - **阶段 1（底层 Warp Scan）**：属于不同物理 Warp 的线程并发读写同一段 `sScratch` 区域，且彼此之间没有 `__syncthreads()`，触发严重数据竞争导致结果完全错乱；
     - **阶段 2（顶层 `if (threadIndex < 8)` 归约）**：这 8 个逻辑线程（`x=0, y=0..7`）分布在 **4 个不同的物理 Warp**（每 2 行一个物理 Warp）中，它们各自的 `__ballot_sync` 掩码互不相通且 `lane` 号与物理 Lane 不匹配，在 Volta/Turing 的独立线程调度（ITS）模型下直接触发 **未定义行为或 `__syncwarp` 永久挂死**！

</div>
</details>

<details class="problem-details">
<summary>自测题 4：为什么单层 <code>16×16</code> Tiling 在 <code>biglittle</code> 表现良好，却在 <code>micro2M</code> 败给 <code>render_ref</code>？而如果盲目对全部场景启用“每圆发射 <code>(fineTileId, circleId)</code> + Radix Sort”，又会在哪个场景反过来爆炸？</summary>
<div class="details-body" markdown="1">

**解析**：

1. **为什么单层 `16×16` 在 `biglittle` 快，在 `micro2M` 慢？**
   - `biglittle` 只有 $N = 10{,}000$ 个圆，4,096 个 Block 扫描全部圆的总全局读取量仅 $4{,}096 \times 10^4 \times 16\text{ B} \approx \mathbf{0.65\text{ GB}}$（仅需 ~2.7 ms），主要耗时在 9,000 个大圆的片上寄存器混合，Tiled 架构的 $256\times$ SRAM 复用完美契合！
   - `micro2M` 有 $N = 2 \times 10^6$ 个微圆（$r = 0.001$），单层 `16×16` 扫描总量暴增至 $4{,}096 \times 2\times 10^6 \times 16\text{ B} = \mathbf{131\text{ GB}}$（理论下界 ~546 ms），而实际点-圆命中总次数只有 ~660 万次，99.9% 的算力与带宽全浪费在无效剔除上。
2. **为什么盲目对全部场景启用“精细 Tile（16×16）全局分桶 + Radix Sort”会反噬 `biglittle` 和 `rand100k`？**
   - 算一下 `(fineTileId, circleId)` 的总对数：
     - 在 `biglittle` 中，9,000 个 $r = 0.25$ 巨圆每个覆盖约 $32 \times 32 \approx 1{,}024$ 个 $16\times 16$ Tile $\implies$ 生成约 **920 万对**；
     - 在 `rand100k` 中，100,000 个平均 $r = 0.05$（覆盖约 $7 \times 7 \approx 49$ 个 Tile）的圆会生成约 **500 万对**；
     - 在 `rand1M` 中，1,000,000 个 $r \approx 0.0115$（直径 ~1.5 个 Tile，平均跨 $(1+1.5)^2 \approx 6$ 个 Tile）会生成约 **600 万对**！
   - 相比之下，如果分桶粒度选为 **粗粒度 Super-Tile（如 $8 \times 8 = 64$ 个 $128 \times 128$ 块）** 再接 Fine Tile 片上扫描：
     - `biglittle` 仅生成 $\approx 9000 \times 20 = 18$ 万对（< 0.8 MB）；
     - `micro2M` 仅生成 $\approx 2\text{M} \times 1.03 = 206$ 万对（~8.2 MB）；
     - **两级分层架构（Coarse Super-Tile + Fine Tile）在全部 8 个场景下同时具备极低显存占用与极低带宽流量，没有任何退化死角！**

</div>
</details>

<details class="problem-details">
<summary>自测题 5：如果某圆半径极大（如 <code>rgb</code> 中 $r = 0.30$），且圆心完全落在当前 Tile 内部或整个 Tile 完全被该圆包住，还能怎么进一步压榨渲染耗时？</summary>
<div class="details-body" markdown="1">

**解析：Tile 全覆盖短路优化（Fully-Covered Tile Fast Path）**

1. **几何充要条件**：对于一个轴对齐矩形 Tile $[L, R] \times [B, T]$，距离圆心 $(p_x, p_y)$ 最远的点必然是矩形的四个角点之一。因此只要计算最远角点距离平方：
   $$dx_{\max} = \max(|p_x - L|,\, |p_x - R|), \quad dy_{\max} = \max(|p_y - B|,\, |p_y - T|)$$
   若满足 $dx_{\max}^2 + dy_{\max}^2 \le r^2$，则**当前 Tile 内的全部像素 100% 落在该圆内部**！
2. **收益（以 `biglittle` 与 `rand100k` 为例）**：
   - 在非雪花场景下，该圆对 Tile 内所有像素的 `rgb` 和 `alpha = 0.5f` 完全相同！
   - 进入着色循环时，若检测到“全覆盖标志”，线程可直接跳过 `diffX`, `diffY`, `pixelDist <= maxDist` 全部几何判断与分支，直接执行纯粹的 FMA 混合指令 `accColor = 0.5f * rgb + 0.5f * accColor`——**实现零 Warp 分支发散与最高 FMA 吞吐**！
   - 更进一步，在连续多个全覆盖且非雪花圆出现时，甚至可以先在单个线程/共享内存中把多个全覆盖圆的仿射变换系数 $(s, \mathbf{b})$ 合并（因为仿射函数复合满足结合律！），再一次性施加到像素寄存器上——这正是高阶并行前缀和（Affine Composition Scan）在实时图形学中的经典延伸。

</div>
</details>

---

## 六、延伸阅读与前后课程衔接

- **理论前置**：回溯 **[Lecture 07（GPU 架构与 CUDA）](../lec07-gpuarch/)** 复核 SM Occupancy 与 Warp 调度机制；回溯 **[Lecture 08（数据并行与 Scan 原语）](../lec08-dataparallel/)** 复习分段扫描（Segmented Scan）与流压缩生态。
- **横向对比**：对照 **[Asst 1（多核 CPU & SIMD）](../lab-asst1/)** 的 `saxpy` 实测数据理解异构带宽差异；对照 **[Asst 4（AWS Trainium2 NKI）](../lab-asst4-trainium2/)** 与 **[Asst 5（2026 GPU Kernels）](../lab-asst5-kernels/)** 体会“片上 SRAM Tiling + 显式数据复用”如何从图形渲染一脉相承到 FlashAttention 等现代 AI 算子。
