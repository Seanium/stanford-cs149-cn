Assignment 3 是 Stanford CS149 从多核 CPU 跨越到大规模吞吐型 GPU 架构的实战总检阅。三个部分并非孤立的小题，而是一条层层递进的 **GPU 系统工程能力阶梯**：**Part 1（SAXPY）**量化 PCIe 互联墙与显存带宽的悬殊鸿沟；**Part 2（Blelloch Scan & `find_repeats`）**锻造数据并行流压缩（Stream Compaction）原语；**Part 3（Parallel Circle Renderer）**综合运用二维空间分块（2D Screen-Space Tiling）、片上 Shared Memory 协作筛选与寄存器累加，在**零原子锁**的前提下同时拿下 100% 确定性保序正确性与极致渲染吞吐。

## 1. 全局系统栈视角与硬件基线（NVIDIA T4 / Turing CC 7.5）

在动手写任何 CUDA 核函数之前，必须先把目标硬件 **NVIDIA T4 / T4G（Turing 架构，Compute Capability 7.5）** 的硬边界铭记于心，所有分块尺寸、共享内存布局与带宽预期都由此推导而出：

| 硬件参数（NVIDIA T4 / CC 7.5） | 精确数值 | 对 Asst 3 核函数设计的直接约束 |
| :--- | :--- | :--- |
| SM 数量 / 总 CUDA Core | 40 SM / 2,560 FP32 Cores | 启动的 Thread Block 数需远大于 40（建议 $\ge 160$）才能打满全部 SM |
| 单 SM 最大驻留线程数 / Warp 数 | 1,024 Threads / 32 Warps | 256 线程/Block 时单 SM 最多驻留 4 个 Block（100% 占用率） |
| 单 SM 寄存器文件（Register File） | 65,536 个 32-bit 寄存器 | 100% 占用率下每线程寄存器预算 $\le 64$ 个，超限将触发 Register Spill |
| 单 SM 片上 Shared Memory 上限 | 64 KB（与 L1 共用 96 KB） | 4 个 Block 并存时单 Block 共享内存应控制在 $\le 16\text{ KB}$ |
| 全局显存峰值带宽（GDDR6） | $320\text{ GB/s}$（256-bit @ 10 Gbps） | SAXPY 纯 Kernel 与大数组 Scan 的理论性能天花板 |
| 主机-GPU 互联带宽（AWS PCIe） | 理论 Gen3 x16 $15.75\text{ GB/s}$；Pageable 实测 $\approx 5.3\text{ GB/s}$ | 跨 PCIe 拷贝比 GPU 内部显存慢 **40×–60×** |

---

## 2. Part 1 深度剖析：PCIe 互联墙 vs GPU 显存带宽的定量建模

### 2.1 为什么端到端总时间远大于纯 Kernel 时间？

默认配置下 `saxpy` 处理 $N = 10^8$ 个 `float` 元素，核函数执行 $r_i = \alpha x_i + y_i$。我们直接做精确的数据量与时间拆解：

- **有效数据搬运总量**：读入 `x`（$400\text{ MB}$）、读入 `y`（$400\text{ MB}$）、写出 `result`（$400\text{ MB}$），总计：
  $$B_{\text{total}} = 3 \times 4 \times 10^8\text{ Bytes} = 1.2 \times 10^9\text{ Bytes} \approx 1.1176\text{ GiB}$$
- **算术强度（Arithmetic Intensity）**：每个元素仅执行 1 次 FMA（2 FLOP）却读写 12 Bytes：
  $$I_{\text{SAXPY}} = \frac{2\text{ FLOP}}{12\text{ Bytes}} \approx 0.167\text{ FLOP/Byte}$$
  该数值远低于 NVIDIA T4 的 Roofline 拐点（$8.1\text{ TFLOPS} / 320\text{ GB/s} \approx 25.3\text{ FLOP/Byte}$），属于极端 **Memory-Bound（访存受限）** 算子。
- **纯 Kernel 执行时间（GPU GDDR6 / HBM 内部）**：
  T4 上合并访存（Coalesced Access）的流式读写通常可达到标称 $320\text{ GB/s}$ 的 $70\%\text{–}80\%$（约 $230\text{–}260\text{ GB/s}$），因此纯核函数执行耗时极短：
  $$t_{\text{kernel}} \approx \frac{1.1176\text{ GiB}}{240\text{ GiB/s}} \approx 4.7\text{ ms}$$
  （注：在搭载 HBM2e/HBM3、显存带宽达 $2000\text{–}3350\text{ GB/s}$ 的 A100/H100 上，同一 Kernel 耗时更可压至 $0.4\text{–}0.6\text{ ms}$！）
- **端到端总时间（包含 H2D 与 D2H PCIe 传输）**：
  - 即使在 **PCIe Gen4 x16**（理论单向峰值 $31.5\text{ GB/s}$，锁页内存实测 $\approx 25\text{ GB/s}$）上，单向搬运 $1.1176\text{ GiB}$ 也需 $\approx 45\text{ ms}$，约为 HBM 核函数耗时的 $80\times$；
  - 在本作业的 AWS `g5g.xlarge` 上，由于 `main.cpp` 使用常规 C++ `new float[N]` 分配**可分页主机内存（Pageable Host Memory）**，GPU 的 DMA 引擎无法直接对可能被操作系统换出的虚拟页发起物理直传，CUDA 驱动必须在内核态先将数据从 Pageable Memory 通过 CPU 拷贝至一块临时的**锁页中转区（Pinned Staging Buffer）**，再触发 PCIe DMA 传输，导致有效 PCIe 带宽跌落至 $\approx 5.3\text{ GB/s}$：
    $$t_{\text{PCIe}} = t_{\text{H2D}}(0.745\text{ GiB}) + t_{\text{D2H}}(0.373\text{ GiB}) \approx \frac{1.1176\text{ GiB}}{5.3\text{ GiB/s}} \approx 211\text{ ms}$$
  - 于是 $t_{\text{total}} \approx t_{\text{PCIe}} + t_{\text{kernel}} \approx 216\text{ ms}$，**超过 97.5% 的时间全部浪费在 PCIe 数据搬运上**！

```text
Host Side (CPU + System DRAM)                     Device Side (NVIDIA T4 GPU)
+-----------------------------------+             +----------------------------------+
| Pageable Heap (new float[N])      |             | Global Memory (GDDR6, 320 GB/s)  |
|   xarray, yarray, resultarray     |             |   device_x, device_y, dev_res    |
+----------------+------------------+             +-----------------+----------------+
                 | 1. CPU memcpy (OS 页表翻译)                       ^
                 v                                                  | 3. Coalesced R/W
+----------------+------------------+   2. PCIe DMA (~5.3 GB/s)     |    (~240 GB/s)
| Pinned Staging Buffer (Driver)    +==============================>+
+-----------------------------------+   (PCIe Gen4 锁页也仅 ~25GB/s) |
                                                                    v
                                                  +-----------------+----------------+
                                                  | 40 SMs · 2560 FP32 Cores         |
                                                  | saxpy_kernel: ~4.7 ms (2.2% 时间) |
                                                  +----------------------------------+
```

<div class="callout" markdown="1">
**核心工程法则与 Question 1/2 回答要点**：
1. 对比 Asst 1 串行 CPU SAXPY：若只做一次 SAXPY 且计入 H2D/D2H 拷贝，GPU 端到端有效带宽（$\approx 5.2\text{ GB/s}$）反而**慢于**现代多核 CPU 的本地 DDR 内存带宽（$30\text{–}100\text{ GB/s}$）；但仅看纯 Kernel 时，GPU 凭借 $\sim 240\text{ GB/s}$ 显存带宽完胜 CPU。
2. 正确使用 GPU 的前提是**让工作集长期驻留在设备显存中**，通过多轮计算（如神经网络训练迭代、Part 3 中多帧粒子仿真与渲染）摊薄一次性 PCIe 传输开销；若确实必须频繁通信，应使用 `cudaHostAlloc` 分配 Pinned Memory 并配合 CUDA Stream 实现异步传输与计算重叠。
3. 核函数启动 `<<< >>>` 是**异步非阻塞**的，测量纯核函数耗时必须在结束计时前显式调用 `cudaDeviceSynchronize()`；而默认流下的 `cudaMemcpy`（同步拷贝）已自带隐式同步屏障。
</div>

{% details Part 1 完整参考实现蓝图（`saxpy/saxpy.cu` 双计时器与内存管理） %}
```cpp
void saxpyCuda(int N, float alpha, float* xarray, float* yarray, float* resultarray) {
    // 防止 N=100M 时 3 * 4 * N 接近 int 上限，建议用 size_t 计算字节数
    size_t arrayBytes = sizeof(float) * static_cast<size_t>(N);
    size_t totalBytes = 3 * arrayBytes;

    const int threadsPerBlock = 512;
    const int blocks = (N + threadsPerBlock - 1) / threadsPerBlock;

    float* device_x = nullptr;
    float* device_y = nullptr;
    float* device_result = nullptr;

    // 1. 分配 GPU 全局显存
    cudaMalloc(&device_x, arrayBytes);
    cudaMalloc(&device_y, arrayBytes);
    cudaMalloc(&device_result, arrayBytes);

    // 端到端计时开始（不含 cudaMalloc）
    double startTime = CycleTimer::currentSeconds();

    // 2. Host -> Device 拷贝输入数组（注意：无需拷贝全零的 resultarray）
    cudaMemcpy(device_x, xarray, arrayBytes, cudaMemcpyHostToDevice);
    cudaMemcpy(device_y, yarray, arrayBytes, cudaMemcpyHostToDevice);

    // 3. 纯 Kernel 计时开始
    double kernelStartTime = CycleTimer::currentSeconds();
    saxpy_kernel<<<blocks, threadsPerBlock>>>(N, alpha, device_x, device_y, device_result);
    cudaDeviceSynchronize(); // 必须同步，否则仅测到异步启动 API 开销！
    double kernelEndTime = CycleTimer::currentSeconds();

    // 4. Device -> Host 拷回计算结果（同步阻塞）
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
> **注意细节**：Starter Code 中的 `GBPerSec(int bytes, float sec)` 接收 `int bytes`，对于 $N = 10^8$，`3 * 4 * 10^8 = 1.2e9 < 2.147e9` 尚未溢出，但若测试 $N = 2 \times 10^8$ 就会发生 32 位有符号整数溢出，工程上应改为 `size_t bytes`。
{% enddetails %}

---

## 3. Part 2 深度剖析：Blelloch Exclusive Scan 与 Stream Compaction

### 3.1 Blelloch 并行前缀和的工作量证明与精确索引映射

给定数组长度 $N$，外层驱动已将其显存向上对齐到 2 的幂次 $M = \text{nextPow2}(N) = 2^k$。
为什么在 GPU 上大数组 Scan 采用 **Blelloch（上扫 + 下扫）** 而非朴素 Hillis-Steele 算法？
- Hillis-Steele 每层几乎对全部 $M$ 个元素做加法，共 $\log_2 M$ 层，总工作量 $W = O(M \log M)$，访存带宽被放大 $\log_2 M$ 倍（$M = 2^{26}$ 时高达 26 倍额外带宽浪费！）；
- **Blelloch 算法**把数组视为一棵平衡二叉树，将计算分为两个对称阶段：
  1. **Up-Sweep（上扫归约阶段）**：步长 $s = 2^d$ 从 $1$ 倍增至 $M/2$（共 $\log_2 M$ 轮）。每轮仅有 $K = \frac{M}{2s}$ 个活跃节点对需要相加：
     $$A[(t+1)\cdot 2s - 1] \mathrel{+}= A[(t+1)\cdot 2s - 1 - s], \quad t \in [0, K)$$
     总加法次数为 $\sum_{d=0}^{k-1} \frac{M}{2^{d+1}} = M - 1$。上扫结束后，每个长度为 $2s$ 的对齐子树根位置保存了该子树全部元素之和（$A[M-1]$ 为全数组总和）。
  2. **根置零**：将 $A[M-1] \leftarrow 0$（代表整棵树左侧没有任何元素）。
  3. **Down-Sweep（下扫分发阶段）**：步长 $s = 2^d$ 从 $M/2$ 折半至 $1$（共 $\log_2 M$ 轮）。每轮活跃节点对数为 $K = \frac{M}{2s}$，每个节点将其“左侧前缀和”直接传给左孩子，而将“左侧前缀和 + 原左子树和”传给右孩子：
     $$\text{tmp} = A[\text{left}], \quad A[\text{left}] = A[\text{right}], \quad A[\text{right}] = \text{tmp} + A[\text{right}]$$
     总操作次数仍为 $M - 1$。因此全过程总工作量 $W = 2(M - 1) = O(M)$（**Work-Efficient，工作高效**），并行深度（Span）仅 $2\log_2 M = O(\log M)$。

以 8 元素数组 `A = [3, 1, 7, 0, 4, 1, 6, 3]` 为例，逐层状态演化如下：

```text
Index:               0    1    2    3    4    5    6    7
Initial A:        [  3,   1,   7,   0,   4,   1,   6,   3 ]
------------------------------------------------------------------------
[Up-Sweep]
  s=1 (K=4 pairs):   3   (4)   7   (7)   4   (5)   6   (9)   // right = 2t+1, left = 2t
  s=2 (K=2 pairs):   3    4    7  (11)   4    5    6  (14)   // right = 4t+3, left = 4t+1
  s=4 (K=1 pair ):   3    4    7   11    4    5    6  (25)   // right = 7,    left = 3
------------------------------------------------------------------------
[Clear Root]
  A[7] = 0:          3    4    7   11    4    5    6   (0)
------------------------------------------------------------------------
[Down-Sweep]
  s=4 (K=1 pair ):   3    4    7   (0)   4    5    6  (11)   // swap(3,7), A[7]+=old A[3]
  s=2 (K=2 pairs):   3   (0)   7   (4)   4  (11)   6  (16)   // (1,3) & (5,7)
  s=1 (K=4 pairs):  (0)  (3)  (4) (11) (11) (15) (16) (22)   // (0,1),(2,3),(4,5),(6,7)
------------------------------------------------------------------------
Result (Exclusive): [0,   3,   4,  11,  11,  15,  16,  22 ]  (总和 = 22 + 3 = 25)
```

<div class="callout" markdown="1">
**Part 2 两大必避工程陷阱**：
1. **精确线程发射数（拒绝空转线程）**：切忌每轮固定启动 $\lceil M / 256 \rceil$ 个 Block 再用 `if (idx % (2*s) == 0)` 过滤！当 $s = 16$ 时每条 Warp 里只有 1 个线程干活，31 个线程完全浪费；正确做法是按活跃对数 $K = M / (2s)$ 启动 `numBlocks = (K + 255) / 256` 个 Block，线程 $t$ 直接通过 `size_t right = ((size_t)t + 1) * two_dplus1 - 1` 定位目标元素。
2. **禁止在 Host 端解引用设备指针 + 32-bit 乘法防溢出**：将 `result[M - 1] = 0` 必须通过 `cudaMemset(&result[M - 1], 0, sizeof(int))` 或单线程核函数完成，绝不能在 CPU 代码里直接写 `result[M - 1] = 0`（立刻触发 Segmentation Fault）。同时当 $N = 4 \times 10^7$ 时 $M = 2^{26} = 67{,}108{,}864$，计算 `(t + 1) * two_dplus1` 应显式提升为 `size_t` / `long long` 防止 32-bit `int` 溢出。
</div>

### 3.2 `find_repeats`：三步流压缩（Stream Compaction）范式

`find_repeats` 的本质是在数组 $A[0 \dots L-1]$ 中筛选所有满足谓词 $P(i) \equiv (i < L - 1 \land A[i] == A[i+1])$ 的索引 $i$ 并将其**紧密打包**到连续输出数组 `output` 中。这是 GPU 上极其通用的三步 **Stream Compaction** 范式：

1. **Step 1 — Predicate Marking（并行生成 0/1 标志数组）**：
   启动 1 个核函数遍历 $i \in [0, M)$：
   $$\text{flags}[i] = \begin{cases} 1, & \text{if } i < L - 1 \text{ and } A[i] == A[i+1] \\ 0, & \text{otherwise (含 } i \ge L - 1 \text{ 的尾部清零)} \end{cases}$$
   **注意**：必须对 $i = L - 1$ 显式置 `0`（最后一个元素没有右邻居），并且对 $i \in [L, M)$ 全部清零，避免未初始化显存污染前缀和。
2. **Step 2 — Exclusive Prefix Sum（计算紧凑写入偏移）**：
   调用 `exclusive_scan(flags, L, scanned)`（若你的 `exclusive_scan` 是原地操作，先将 `flags` 拷入或直接对 `flags` 扫描并保留 `flags` 副本，或用下文“相邻差分技巧”省去一份数组！）。
   此时对任意满足 $A[i] == A[i+1]$ 的索引 $i$，`scanned[i]` 恰好是它左侧所有重复项的总数，即它在 `output` 中的**唯一、确定、无冲突的写入下标**！
3. **Step 3 — Parallel Scatter & Total Count Extraction（并行写入与总数读取）**：
   启动 1 个核函数遍历 $i \in [0, L - 1)$：
   - 若 `flags[i] == 1`（或等效地，无需额外 `flags` 数组时直接判断 `scanned[i] != scanned[i+1]`），执行：
     $$\text{output}[\text{scanned}[i]] = i$$
   - **总重复数获取**：因为 $\text{flags}[L-1] = 0$，根据独占前缀和定义：
     $$\text{scanned}[L - 1] = \sum_{k=0}^{L-2} \text{flags}[k] = \text{totalRepeats}$$
     只需一次 4 字节的 `cudaMemcpy(&count, &scanned[L - 1], sizeof(int), cudaMemcpyDeviceToHost)` 即可精确取回总数！（注意特判 $L \le 1$ 直接返回 0。）

{% details Part 2 完整 CUDA 参考实现蓝图（`exclusive_scan` + `find_repeats` + 追平 Thrust 进阶优化） %}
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

    // 若 input != result，拷贝有效元素（cudaScan 已预先拷贝，但保留此判断可使接口自洽）
    if (input != result) {
        cudaMemcpy(result, input, sizeof(int) * N, cudaMemcpyDeviceToDevice);
    }
    // 将 [N, M) 尾部填充为 0（保证任意内部调用语义干净）
    if (M > static_cast<size_t>(N)) {
        cudaMemset(result + N, 0, sizeof(int) * (M - N));
    }

    // 1. Up-Sweep Phase
    for (size_t two_d = 1; two_d < M; two_d <<= 1) {
        size_t two_dplus1 = two_d << 1;
        size_t numPairs = M / two_dplus1;
        int blocks = static_cast<int>((numPairs + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);
        upsweep_kernel<<<blocks, THREADS_PER_BLOCK>>>(result, numPairs, two_d, two_dplus1);
    }

    // 2. Clear Root Element on Device
    cudaMemset(result + (M - 1), 0, sizeof(int));

    // 3. Down-Sweep Phase
    for (size_t two_d = M >> 1; two_d >= 1; two_d >>= 1) {
        size_t two_dplus1 = two_d << 1;
        size_t numPairs = M / two_dplus1;
        int blocks = static_cast<int>((numPairs + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);
        downsweep_kernel<<<blocks, THREADS_PER_BLOCK>>>(result, numPairs, two_d, two_dplus1);
    }
}

__global__ void mark_repeats_kernel(const int* input, int* flags, int length, size_t roundedLength) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= roundedLength) return;

    if (idx < static_cast<size_t>(length - 1)) {
        flags[idx] = (input[idx] == input[idx + 1]) ? 1 : 0;
    } else {
        flags[idx] = 0;
    }
}

__global__ void scatter_repeats_kernel(const int* scanned, int* output, int length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length - 1) return;

    // 省去额外读取 flags：因为 flags[idx] ∈ {0,1}，故 flags[idx]==1 当且仅当 scanned[idx] != scanned[idx+1]
    int pos = scanned[idx];
    if (pos != scanned[idx + 1]) {
        output[pos] = idx;
    }
}

int find_repeats(int* device_input, int length, int* device_output) {
    if (length <= 1) return 0;

    size_t roundedLength = static_cast<size_t>(nextPow2(length));
    int* device_flags = nullptr;
    cudaMalloc(&device_flags, sizeof(int) * roundedLength);

    // Step 1: 标记相邻重复元素
    int markBlocks = static_cast<int>((roundedLength + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);
    mark_repeats_kernel<<<markBlocks, THREADS_PER_BLOCK>>>(device_input, device_flags, length, roundedLength);

    // Step 2: 原地独占前缀和（将 device_flags 变为 scanned 偏移数组）
    exclusive_scan(device_flags, length, device_flags);

    // Step 3: 并行 Scatter 写出重复索引
    int scatterBlocks = (length - 1 + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    scatter_repeats_kernel<<<scatterBlocks, THREADS_PER_BLOCK>>>(device_flags, device_output, length);

    // Step 4: 读取总数 scanned[length - 1]
    int totalRepeats = 0;
    cudaMemcpy(&totalRepeats, device_flags + (length - 1), sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(device_flags);
    return totalRepeats;
}
```

**进阶优化思路（如何追平 Thrust 赢得 +2 Extra Credit）**：
上述全局内存 Blelloch Scan 会发起 $2\log_2 M$ 次核函数启动（$M = 2^{26}$ 时达 52 次），且每次启动都将全部数组从 GDDR6 往返搬运一遍，全局访存量约为 $O(M)$ 但常数因子偏高（约 $6M\text{–}8M$ 次读写）。Thrust（底层使用 CUB `DeviceScan`）采用 **Decoupled Look-Back（单遍块级扫描）** 或 **三级分块 Shared Memory Scan**：
1. 每个 Block（如 256 线程处理 1024 个元素，每线程 4 元素向量化 `int4` 加载）在片上 Shared Memory + `__shfl_up_sync` 内一步完成局域 Scan，并将各 Block 总和写入一个规模缩小 $1024\times$ 的 `blockSums` 数组；
2. 递归对 `blockSums` 做 Scan；
3. 最后一个核函数把 `blockOffsets[blockIdx.x]` 广播加回到对应 Block 的每个元素。
如此全局显存往返被压至仅 **2 读 1 写（共 3 次遍历）**，直接触及 T4 的 GDDR6 带宽极限（$\sim 240\text{ GB/s}$）！
{% enddetails %}

---

## 4. Part 3 深度剖析：高性能分块并行圆渲染器（Tiled CUDA Renderer）

### 4.1 为什么官方 Starter Code 在正确性与性能上双重崩塌？

Starter Code 的 `kernelRenderCircles` 采用“**1 个 CUDA 线程负责 1 个圆**”的对象级分解（Object-Space Parallelism），它在两个维度上同时失败：

1. **正确性双重崩塌**：
   - **数据竞争（Lost Update）**：`shadePixel` 对帧缓冲指针 `*imagePtr` 执行非原子的 Read-Modify-Write（读 16 字节 `float4` $\to$ 乘加混合 $\to$ 写回 16 字节）。当两个圆覆盖同一像素且对应线程并发执行时，后写者直接覆盖先写者的混合结果，在画面上撕出随机水平条纹。
   - **非交换性保序破坏**：半透明 Over 混合展开为：
     $$P_{\text{after } 1, 2} = \alpha_2 C_2 + (1-\alpha_2)\big(\alpha_1 C_1 + (1-\alpha_1)P_0\big) = \alpha_2 C_2 + (1-\alpha_2)\alpha_1 C_1 + (1-\alpha_2)(1-\alpha_1)P_0$$
     显然对 $C_1, C_2$ 不对称（$P_{\text{after } 1,2} \neq P_{\text{after } 2,1}$）。即便在全局显存上为每个像素建立 `atomicCAS` 自旋锁解决了互斥性，GPU 硬件对 Warp/Block 的调度顺序是不确定的，仍会导致圆 2 在圆 1 之前混合而破坏深度顺序！
2. **性能双重崩塌**：
   - **极端负载不均与 SM 空置**：在 `rgb` 场景（仅 3 个大圆），整个 GPU 仅启动 3 个线程，T4 的 40 个 SM 中 39 个完全闲置，活跃率 $< 0.12\%$；在 `biglittle` 场景，大圆（$r = 0.25$，包围盒覆盖 $\sim 262{,}144$ 像素）与小圆（$r = 0.05$，覆盖 $\sim 10{,}485$ 像素）混在同一 Warp 内，触发灾难性 **Warp Divergence**（整条 Warp 被迫等待最慢线程跑完 26 万次循环）。
   - **为什么朴素的“1 线程 = 1 像素”同样惨败？**
     把分解轴反转成像素级并行（每个像素线程按顺序循环 `for c = 0 .. numCircles - 1`）确实瞬间同时满足了**零原子性冲突**和**100% 确定性输入顺序**！但是计算量彻底爆炸：在 `rand1M`（$10^6$ 圆 $\times 1024^2$ 像素）和 `micro2M`（$2 \times 10^6$ 圆 $\times 1024^2$ 像素）下，总点-圆测试次数高达 $10^{12}\text{–}2\times 10^{12}$ 次，即使每个圆仅需 16 字节位置半径数据，全局显存访存带宽需求也会膨胀到数十 TB！

### 4.2 破局架构：2D 屏幕空间分块（Tiling）+ 片上 Shared Memory 协作筛选

要同时兼顾“**按像素独占写入（零原子 + 严格保序）**”与“**跨圆并行剔除（消除无关圆遍历）**”，现代 GPU 光栅化（Tile-Based Rasterizer）给出的标准答案是 **2D 屏幕空间分块 + 块内协作流压缩（Cooperative Shared-Memory Culling）**：

1. **屏幕空间划分（Grid of Tiles）**：
   将 $W \times H$ 的输出图像（如 $1024 \times 1024$）切分为互不重叠的二维矩形瓦片（Tile），例如每个 Tile 为 $16 \times 16 = 256$ 像素（或 $32 \times 32 = 1024$ 像素），**1 个 CUDA Thread Block 唯一负责 1 个 Tile**。以 $16 \times 16$ 为例，整张 $1024 \times 1024$ 图像共生成 $64 \times 64 = 4096$ 个独立 Thread Block——哪怕 `rgb` 只有 3 个圆，也能瞬间打满 T4 全部 40 个 SM！
2. **阶段 A — 跨圆并行批量筛选（Chunked Parallel Culling in Shared Memory）**：
   设 Block 含 $B$ 个线程（如 $B = 256$）。Block 内的所有 $B$ 个线程合作，以批大小 $B$ 顺序滑过全部 `numCircles` 个圆：
   - 在当前批次 `[chunkStart, chunkStart + B)` 中，线性编号为 `tid` 的线程负责读取第 `c = chunkStart + tid` 个圆的 `(px, py, rad)`（**相邻线程读取相邻圆，实现完美合并访存 Coalesced Load**！）。
   - 调用 `circleInBox(px, py, rad, tileL, tileR, tileT, tileB)`（精确检测，或先用 `circleInBoxConservative`）判定该圆是否与当前 Tile 相交，将 `1` 或 `0` 写入共享内存 `sFlags[tid]`。
   - 调用官方提供的 **`sharedMemExclusiveScan(tid, sFlags, sScan, sScratch, B)`**，在片上 SRAM 内完成微秒级前缀和！
   - 若 `sFlags[tid] == 1`，线程将圆的全局索引 `c`（更优做法：**直接连同 `float3 pos`、`float rad` 甚至非雪花场景的 `float3 color` 一并打包写入 Shared Memory**）存入 `sTileCircles[sScan[tid]]`。
   - 当前批次命中该 Tile 的圆总数为：
     $$\text{numHits} = \text{sScan}[B - 1] + \text{sFlags}[B - 1]$$
   **关键数学性质**：由于 `sharedMemExclusiveScan` 是严格单调保序的流压缩，`sTileCircles[0 ... numHits - 1]` 中存放的候选圆索引**必然严格单调递增**！
3. **阶段 B — 跨像素并行着色与寄存器累加（Zero-Atomic Ordered Shading）**：
   经过 `__syncthreads()` 后，若 `numHits > 0`，Block 内每个线程回归自己负责的像素 $(x, y)$，**仅遍历与本 Tile 相交的 `numHits` 个候选圆**，在**片上寄存器** `float4 pixelColor` 中依次执行点-圆判定与 Alpha 混合！
   - 原本 256 个线程重复读取全局显存 256 次的同一个圆，现在仅从全局显存读取 **1 次**并广播给同 Tile 内 256 个像素（**全局带宽压缩 $256\times$**）！
   - 整个 Tile 处理完所有批次后，每个像素线程仅执行 **1 次** `float4` 128-bit 向量化全局显存写回！

```text
+======================================================================================+
|             2D Tiled CUDA Circle Renderer Pipeline (Per Thread Block / Tile)         |
+======================================================================================+
  Image (1024x1024) ---> Grid of 64x64 Tiles (Each Tile = 16x16 Pixels = 256 Threads)

  [Init] Each thread loads its initial framebuffer pixel -> Register `float4 accColor`
         Compute Tile normalized AABB: [boxL, boxR, boxB, boxT]

  ====== Loop over circle chunks: chunkStart = 0, 256, 512, ..., numCircles ======
  |
  |  [Phase 1: Cooperative Culling (Circle-Parallel, Coalesced Global Load)]
  |    Thread tid (0..255) loads circle c = chunkStart + tid: (px, py, pz, rad)
  |    sFlags[tid] = (c < numCircles) ? circleInBox(px, py, rad, boxL..boxT) : 0
  |
  |  [Phase 2: Shared-Memory Stream Compaction (Order-Preserving)]
  |    __syncthreads()
  |    sharedMemExclusiveScan(tid, sFlags, sScan, sScratch, 256)
  |    if (sFlags[tid]) -> sCircleIdx[sScan[tid]] = c  (and cache pos/rad in SRAM!)
  |    numHits = sScan[255] + sFlags[255]
  |    __syncthreads()
  |
  |  [Phase 3: Per-Pixel Ordered Blending (Pixel-Parallel, ZERO Atomics)]
  |    for k = 0 .. numHits - 1:             // 严格按圆输入顺序！
  |        read circle data from Shared Memory (SRAM Broadcast, ~1-2 cycles)
  |        if (dist2 <= rad2):
  |            accColor = alphaBlend(accColor, circleColor, alpha)  // 纯寄存器运算！
  |    __syncthreads()
  ================================================================================

  [Finish] Single 128-bit vectorized Global Store: *(float4*)imgPtr = accColor
```

### 4.3 硬件微架构深度优化与四大关键陷阱

写出上述基础 Tiled 版本即可保证 **100% 正确性**，并在多数场景（`rgb`, `pattern`, `rand10k`, `rand100k`, `snowsingle`, `biglittle`）拿到接近或超越 `render_ref` 的速度。但要全面碾压全部 8 个场景（特别是 `rand1M` 和 `micro2M`），必须深入处理以下四个硬件微架构细节：

<div class="callout" markdown="1">
**陷阱 1：`linearThreadIndex` 行主序铁律与 Warp 级同步**
在 2D Thread Block（如 `dim3(16, 16)`）中，CUDA 硬件严格按 **`threadIdx.y * blockDim.x + threadIdx.x`** 将线程打包成 32 线程的 Warp。官方 `exclusiveScan.cu_inl` 内部使用 `warpScanInclusive`（含 `__activemask()`、`__ballot_sync`、`__syncwarp(mask)`）依赖连续 32 个 `threadIndex` 属于同一 Warp。若误写成 `threadIdx.x * blockDim.y + threadIdx.y`，同一 Warp 内的线程会跳步写入 `sScratch` 并发生错误归约，在 Volta/Turing（独立线程调度 ITS）架构上甚至会因掩码不匹配导致结果错乱或挂死！
</div>

<div class="callout" markdown="1">
**陷阱 2：Shared Memory Bank Conflict、容量预算与寄存器压力**
- **容量计算（$B = 256$）**：
  - `sFlags[256]`（1 KB）+ `sScan[256]`（1 KB）+ `sScratch[512]`（2 KB）+ `sCircleIdx[256]`（1 KB）+ 缓存的 `sPos[256]`（`float3`，3 KB）+ `sRad[256]`（1 KB）= **仅 9 KB / Block**！
  - NVIDIA T4 单 SM 可配置 64 KB Shared Memory，9 KB 允许 4 个 256-thread Block 全速并存（$4 \times 9 = 36\text{ KB} < 64\text{ KB}$），达到 **100% SM 线程占用率（1024 threads/SM）**。
- **Bank Conflict 规避**：GPU Shared Memory 划分为 32 个 4-byte Bank。阶段 3 中，同一 Warp 的 32 个像素线程在循环迭代 `k` 中读取**同一个** `sPos[k]` 与 `sRad[k]`，触发硬件 **Broadcast（多播）机制**，**零 Bank Conflict**！注意将 `float3` 拆分为 `sPosX[256]`, `sPosY[256]`, `sPosZ[256]`（SoA 布局）而非 `float3 sPos[256]`（AoS 12-byte stride），既便于编译期对齐又彻底杜绝阶段 1 写入时的 3-way 跨 Bank 访问。
- **模板特化消除分支与寄存器溢出**：`shadePixel` 中的 `if (sceneName == SNOWFLAKES ...)` 若留在内层循环，不仅增加分支指令，还会迫使编译器为非雪花场景保留 `expf`/`sqrtf`/查表所需的额外寄存器！将核函数改写为 `template <bool IsSnowflake> __global__ void kernelRenderTile()`，可在编译期死代码消除，大幅降低常规场景寄存器占用。
</div>

#### 陷阱 3：`circleInBox` vs `circleInBoxConservative` 的几何剔除效率对比
对于半径为 $r$ 的圆，其轴对齐外接正方形（AABB）面积为 $4r^2$，而圆自身面积为 $\pi r^2$，四角存在 $1 - \frac{\pi}{4} \approx 21.5\%$ 的假阳性区域。在 `biglittle`（9000 个 $r = 0.25$ 超大圆）和 `rand100k` 中，`circleInBox` 仅比 `circleInBoxConservative` 多出 2 次 clamp 与 2 次乘加（4–6 个时钟周期），却能在进入像素循环前精准剔除掉所有仅擦过圆外接框四角的 Tile，显著降低内层 256 次像素测试浪费。工程最佳实践：**在筛选阶段直接调用精确 `circleInBox`（或先用 `circleInBoxConservative` 快速短路再 `circleInBox` 二次精筛）**。

#### 陷阱 4：攻克 `rand1M` 与 `micro2M` 的终极武器 —— 降低“Tile 数 × 圆数”的筛选乘积！
做一道关键算术题：在 `micro2M` 中，共有 $N = 2 \times 10^6$ 个半径 $r = 0.001$（直径仅约 2 像素）的微圆。
- 如果直接用单层 $16 \times 16$ Tile（共 $64 \times 64 = 4096$ 个 Block），每个 Block 都要把全部 200 万个圆从全局显存扫描一遍：
  $$\text{总圆-盒测试数} = 4096 \times 2 \times 10^6 \approx 8.19 \times 10^9 \text{ 次}$$
  $$\text{总全局显存读取量} = 4096 \times 2 \times 10^6 \times 16\text{ B} \approx 131\text{ GB}$$
  在 $240\text{ GB/s}$ 有效带宽下，**仅扫描圆列表本身的下界时间就高达 $131 / 240 \approx 546\text{ ms}$**（超过 `render_ref` 的 `439.9 ms`）！
- **如何把扫描带宽直接砍掉 4×–16×？两种正交优化策略**：
  1. **策略 A — 线程粗化（Pixel Coarsening，增大 Tile 尺寸至 $32 \times 32$ 或 $64 \times 32$）**：
     保持每 Block 256 个线程（或 512 线程），但让**每个线程负责 $2 \times 2 = 4$ 个像素**（Tile 覆盖 $32 \times 32$ 像素，Grid 数量从 4096 锐减为 $32 \times 32 = 1024$ 个 Block！）。
     - 全局圆列表总扫描带宽瞬间下降 **$4\times$**（从 $131\text{ GB}$ 降至 $32.8\text{ GB}$，时间下界降至 $\sim 136\text{ ms}$）！
     - 虽然单个 Tile 命中的圆数增至 $4\times$，但因为每个圆直径只有 2 像素，可以在片上寄存器内对这 4 个像素同时测试，甚至用 Tile 内子块（Sub-Tile）微掩码进一步剪枝！
     - 寄存器账本：每个线程维护 4 个 `float4` 像素颜色仅需 16 个寄存器，远低于 64 寄存器上限。
  2. **策略 B — 两级分层空间分桶（Two-Level Coarse-to-Fine Binning）**：
     当 `numCircles` 极大（如 $\ge 50{,}000$）时，先启动一个极轻量的 **Coarse Grid（例如 $8 \times 8 = 64$ 个 Super-Tile，每块 $128 \times 128$ 像素）** 预筛核函数（或对每个圆算出其跨越的 Super-Tile 范围，通过全局 Prefix Sum 构造压缩的 Super-Tile 候选圆列表）：
     - 对 `micro2M`，每个半径 $0.001$ 的圆平均只落入 **1.03 个** $128 \times 128$ Super-Tile！
     - 于是每个 $16 \times 16$ Fine Tile 只需扫描所属 Super-Tile 内的约 $2\times 10^6 / 64 \approx 31{,}250$ 个圆，全局读取量从 $131\text{ GB}$ 暴降至 **$2.0\text{ GB}$**（提速数十倍，轻松斩获 **+5 分 Extra Credit**）！

{% details Part 3 完整可运行 CUDA 核函数蓝图（2D Tiled + Shared Memory Scan + SoA 缓冲 + 模板特化 + 2×2 像素粗化扩展） %}
以下代码展示清晰、高吞吐且 100% 满足原子性与保序性的 **2D Tiled CUDA Renderer** 核心实现（以 $16 \times 16$ 基础 Tile 与 $32 \times 32$ 粗化 Tile 为统一参数化架构，只需修改 `PIXELS_PER_THREAD_X/Y` 即可一键切换 $16 \times 16$ 与 $32 \times 32$ 模式！）：

```cpp
// 在 cudaRenderer.cu 顶部包含官方辅助库（必须先定义 SCAN_BLOCK_DIM）
#define BLOCK_DIM_X 16
#define BLOCK_DIM_Y 16
#define BLOCK_SIZE  (BLOCK_DIM_X * BLOCK_DIM_Y) // 256 threads/block
#define SCAN_BLOCK_DIM BLOCK_SIZE

// 每线程负责的像素网格：1x1 -> Tile=16x16；2x2 -> Tile=32x32（大幅削减 rand1M/micro2M 带宽）
#define PPT_X 2
#define PPT_Y 2
#define TILE_W (BLOCK_DIM_X * PPT_X) // 32
#define TILE_H (BLOCK_DIM_Y * PPT_Y) // 32

#include "circleBoxTest.cu_inl"
#include "exclusiveScan.cu_inl"

template <bool IsSnowflake>
__device__ __inline__ void
shadePixelInRegister(
    int circleIndex,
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
        alpha = maxAlpha * expf(-1.f * falloffScale * normPixelDist * normPixelDist);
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
    // 严格按行主序计算线性线程号，保证每 32 个相邻 tid 位于同一 Warp！
    const int linearTid = threadIdx.y * blockDim.x + threadIdx.x;

    const int width  = cuConstRendererParams.imageWidth;
    const int height = cuConstRendererParams.imageHeight;
    const int numCircles = cuConstRendererParams.numCircles;
    const float invWidth  = 1.f / width;
    const float invHeight = 1.f / height;

    // 计算当前 Tile 的像素坐标与归一化坐标边界 [boxL, boxR] x [boxB, boxT]
    const int tileStartX = blockIdx.x * TILE_W;
    const int tileStartY = blockIdx.y * TILE_H;
    const int tileEndX   = min(tileStartX + TILE_W, width);
    const int tileEndY   = min(tileStartY + TILE_H, height);

    const float boxL = invWidth  * static_cast<float>(tileStartX);
    const float boxR = invWidth  * static_cast<float>(tileEndX);
    const float boxB = invHeight * static_cast<float>(tileStartY);
    const float boxT = invHeight * static_cast<float>(tileEndY);

    // 1. 预加载当前线程负责的 PPT_Y x PPT_X 个像素至寄存器（仅读 1 次全局显存）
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

    // 2. 片上 Shared Memory 声明（SoA 布局，避免写入 Bank Conflict，总计 ~12 KB）
    __shared__ uint  sFlags[BLOCK_SIZE];
    __shared__ uint  sScan[BLOCK_SIZE];
    __shared__ uint  sScratch[2 * BLOCK_SIZE];

    __shared__ int   sIdx[BLOCK_SIZE];
    __shared__ float sPosX[BLOCK_SIZE];
    __shared__ float sPosY[BLOCK_SIZE];
    __shared__ float sPosZ[BLOCK_SIZE];
    __shared__ float sRad[BLOCK_SIZE];
    __shared__ float sColR[BLOCK_SIZE];
    __shared__ float sColG[BLOCK_SIZE];
    __shared__ float sColB[BLOCK_SIZE];

    // 3. 分批扫描全局圆数组（每次 BLOCK_SIZE = 256 个圆）
    for (int chunkStart = 0; chunkStart < numCircles; chunkStart += BLOCK_SIZE) {
        int c = chunkStart + linearTid;
        float px = 0.f, py = 0.f, pz = 0.f, rad = 0.f;
        uint hit = 0;

        if (c < numCircles) {
            int idx3 = 3 * c;
            float3 p = *(float3*)(&cuConstRendererParams.position[idx3]);
            px = p.x; py = p.y; pz = p.z;
            rad = cuConstRendererParams.radius[c];

            // 先保守过滤再精确圆-盒测试，兼顾速度与零假阳性
            if (circleInBoxConservative(px, py, rad, boxL, boxR, boxT, boxB)) {
                hit = static_cast<uint>(circleInBox(px, py, rad, boxL, boxR, boxT, boxB));
            }
        }

        sFlags[linearTid] = hit;
        __syncthreads();

        // 片上独占前缀和（严格保持圆顺序）
        sharedMemExclusiveScan(linearTid, sFlags, sScan, sScratch, BLOCK_SIZE);

        // 若命中当前 Tile，直接将圆属性紧凑存入 Shared Memory（所有像素线程共享复用）
        if (hit) {
            uint dst = sScan[linearTid];
            sIdx[dst]  = c;
            sPosX[dst] = px;
            sPosY[dst] = py;
            sPosZ[dst] = pz;
            sRad[dst]  = rad;
            if (!IsSnowflake) {
                int idx3 = 3 * c;
                float3 col = *(float3*)(&cuConstRendererParams.color[idx3]);
                sColR[dst] = col.x;
                sColG[dst] = col.y;
                sColB[dst] = col.z;
            }
        }

        __syncthreads();

        // 统计本批命中总数；若为 0 则整个 Block 直接跳过着色阶段！
        uint numHits = sScan[BLOCK_SIZE - 1] + sFlags[BLOCK_SIZE - 1];

        for (uint k = 0; k < numHits; k++) {
            int   cid = sIdx[k];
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
                            cid, pixCenterX[ix], pixCenterY[iy],
                            cx, cy, cz, cr, crR, crG, crB,
                            accColor[iy][ix]);
                    }
                }
            }
        }

        // 必须同步！确保全部线程读完本批 sPos/sRad 后，下一轮才能覆写 Shared Memory
        __syncthreads();
    }

    // 4. 全部圆处理完毕：每个像素仅执行 1 次 128-bit 向量化全局显存写回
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
> **微调提示**：上述代码中 `sColR/G/B` 在非雪花模式下仅在 `hit == 1` 时才读取全局颜色数组，避免了未命中圆的白费显存读取；对于极大规模 `micro2M`，可再加一层主机侧分支（如 `if (numCircles >= 100000)` 先执行全局 $8 \times 8$ Super-Tile 分桶，再让 `kernelRenderTile` 仅遍历所属 Super-Tile 的压缩列表），可将 `rand1M` 与 `micro2M` 耗时进一步压缩至 10–30 ms 级别！
{% enddetails %}

---

## 5. 深度自测与架构思考题

{% details 自测题 1：为什么在 `exclusiveScan.cu_inl` 中写错 `linearThreadIndex` 顺序会在 Turing（CC 7.5）上引发错误甚至挂死？ %}
**题目**：假设 2D Block 为 `dim3(16, 16)`，若将 `linearThreadIndex` 错误地写成 `threadIdx.x * blockDim.y + threadIdx.y`，在调用 `sharedMemExclusiveScan` 时会发生什么硬件级故障？

**解析**：
1. **CUDA 硬件 Warp 映射规则**：硬件永远按 `laneId = (threadIdx.y * blockDim.x + threadIdx.x) & 31` 将线程编组为 Warp。对于 `16×16` Block，Warp 0 包含 `threadIdx.y ∈ {0, 1}` 且 `threadIdx.x ∈ [0, 15]` 的 32 个线程。
2. **逻辑编号与物理 Warp 错位**：如果用 `threadIdx.x * 16 + threadIdx.y` 作为 `threadIndex`，物理 Warp 0 的 32 个线程拿到的 `threadIndex` 将是 `{0, 16, 32, 48, ..., 240, 1, 17, 33, ..., 241}`——它们分散在 8 个不同的逻辑 Warp 区间内！
3. **两重灾难后果**：
   - 第一，在 `warpScanInclusive` 中，`const uint lane = threadIndex & 31` 与物理线程的真实 `laneId` 完全不符。代码调用 `__ballot_sync(full, lane < size)` 返回的是按**物理 lane 位图**排列的 `mask`，紧接着用 `if ((mask & (1u << lane)) == 0)` 检测的是错误比特位，直接导致部分合法线程提前退出，或让物理同一 Warp 内的线程传入不一致的 `mask` 给 `__syncwarp(mask)`（在 Volta/Turing 独立线程调度 ITS 架构上属于**未定义行为 / 永久死锁**）。
   - 第二，即使不死锁，原本应该由同一个物理 Warp 同步完成的 `s_Data[pos - offset]` 读-加-写操作被拆散到不同物理 Warp 之间，完全没有 `__syncthreads()` 保护，引发严重数据竞争！
{% enddetails %}

{% details 自测题 2：如何在 `rgb`（3 个大圆）与 `micro2M`（200 万微圆）两个极端场景之间平衡 Tile 尺寸？ %}
**题目**：比较 $16 \times 16$ 单层 Tiling、$32 \times 32$ 粗化 Tiling 与“Super-Tile 全局分桶 + Fine Tile 渲染”在 `rgb` 与 `micro2M` 两个极端场景下的计算/访存瓶颈。

**解析**：
1. **`rgb`（3 个半径 $0.3$ 的超大圆，几乎覆盖半屏）**：
   - 计算完全受限于**像素着色吞吐量与 SM 占用率**，圆筛选开销几乎为零（仅 1 个 Chunk）。
   - 若 Tile 过大（如 $64 \times 64$），$1024 \times 1024$ 图像仅有 256 个 Block，其中约一半完全为空，活跃 Block 数不足以充分隐藏延迟；而 $16 \times 16$（4096 Blocks）或 $32 \times 32$（1024 Blocks）均能轻松喂饱 T4 的 40 个 SM，耗时仅 $\sim 0.15\text{–}0.25\text{ ms}$。
   - 此外，`rgb` 不应启动额外的全局分桶核函数，因为多次核函数启动开销（每次 $\sim 5\text{–}10\ \mu\text{s}$）加上 `cudaMalloc` 反而会拖慢仅有 0.26 ms 的基准时间。
2. **`micro2M`（200 万半径 $0.001$ 的微圆，直径约 2 像素）**：
   - 每个微圆仅覆盖 $\sim 3\text{–}4$ 个像素，总着色计算量仅约 $7 \times 10^6$ 次点-圆测试（微不足道！），瓶颈 100% 在**全局圆列表的重复扫描带宽**（$\text{GridBlocks} \times N \times 16\text{ B}$）。
   - 单层 $16 \times 16$（4096 Blocks）需读 $131\text{ GB}$；单层 $32 \times 32$（1024 Blocks，每线程 $2\times 2$ 像素）降至 $32.8\text{ GB}$；而两级分桶（如 $16 \times 16 = 256$ 个 Super-Tile，每块 $64 \times 64$ 像素，每个微圆仅落入 $\approx 1.06$ 个 Super-Tile）将全局圆数据读取降至约 $32\text{ MB}$（构建分桶）+ $0.5\text{ GB}$（细粒度扫描），彻底打破带宽墙！
3. **自适应最优调度策略**：在 `CudaRenderer::render()` 中根据 `numCircles` 静态阈值分流——中小场景（如 `numCircles < 100000`）直接走零额外分配开销的单核 `kernelRenderTile`（$16 \times 16$ 或 $32 \times 32$）；超大场景（`rand1M` / `micro2M`）启用两级分桶管线，实现全场景通吃。
{% enddetails %}

{% details 自测题 3：为什么 `benchmark.cu` 允许最多 5 个像素的浮点误差且容差设为 `0.1f`？ %}
**题目**：在 `render/benchmark.cu` 的 `compare_images()` 中，为何校验逻辑忽略 Alpha 通道且允许最多 5 个像素的 RGB 差异超过 `0.1f`？

**解析**：
1. **像素中心恰好落在圆周边界的浮点舍入敏感性**：点-圆判定条件为 $(p_x - c_x)^2 + (p_y - c_y)^2 \le r^2$。CPU（x86/ARM 标量指令）与 GPU（CUDA 默认开启 **FMA 融合乘加指令 `fmaf`**，中间乘法不经二次舍入）在计算 `diffX * diffX + diffY * diffY` 时，最后 1 ULP 可能出现微小差异。
2. **离散跳变放大效应**：当某个像素中心恰好位于某个不透明/半透明圆的精确边界上时，1 ULP 的距离误差就会导致“命中 vs 未命中”的**二值跳变**，直接令该像素的颜色偏移达 $\alpha |C_{\text{circle}} - P_{\text{bg}}| \approx 0.5$（远超常规浮点误差 $10^{-6}$）！
3. **Alpha 通道为何被忽略**：观察 `shadePixel` 中 `newColor.w = alpha + existingColor.w`（仅做简单累加而非标准 Porter-Duff alpha 合成），`ppm.cpp` 导出 RGB 图像时完全不使用第 4 通道，因此只要 RGB 三通道与 CPU 参考输出在容差内匹配且边界跳变像素不超过 5 个，即判定正确。
{% enddetails %}
