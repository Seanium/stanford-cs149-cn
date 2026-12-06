本精学详解版针对 **Stanford CS149 书面作业 2（WA2）（算子融合、SIMD/CUDA 分化、同步原语与 Roofline 分析）** 提供**全题逐问完整解答、数学推导展开、硬件微架构时序证明、参考伪代码与考场高频陷阱剖析**。所有题目均对应原版 PDF 的正式计分题与练习题（原题题干见 **[讲义精译版](../../written2/)**），建议先独立推演再展开可折叠解析核对。

---

## 书面作业 2（WA2）全题详解：算子融合、SIMD/CUDA 分化、同步原语与 Roofline 分析

<div class="callout" markdown="1">
<strong>WA2 核心工程铁律与考场避坑清单</strong>
<ol>
<li><strong>算子融合（Loop Fusion）边界定理</strong>：相邻循环可以融合当且仅当不存在<strong>跨所有元素的全局数据依赖（如全局规约 <code>max</code> / <code>sum</code>）</strong>。面对全局规约时，必须拆为两趟（Pass 1 融合规约前的计算与局部规约；Pass 2 融合规约后的计算），若受带宽受限且算力富余，甚至可以通过<strong>重计算（Rematerialization）</strong>消除中间数组写回主存！</li>
<li><strong>Roofline 拐点计算</strong>：机器平衡点（Ridge Point）为 $\text{AI}_{\text{ridge}} = \frac{\text{Peak FLOPS}}{\text{Memory BW}}$。若 $\text{AI}_{\text{prog}} < \text{AI}_{\text{ridge}}$ 则受带宽限制，实际吞吐量 $= \text{AI}_{\text{prog}} \times \text{BW}$，核心利用率 $= \frac{\text{AI}_{\text{prog}}}{\text{AI}_{\text{ridge}}}$。</li>
<li><strong>CUDA Warp 分化辨析</strong>：只要条件判断只依赖于 Warp 内所有线程完全相同的值（如统一循环变量 <code>i &lt; 2</code>、<code>depth % 2 == 0</code> 或每 32 连续元素同号），<strong>零分支分化</strong>；若循环终止条件因线程而异（如 <code>i &lt; expValue</code>），则整个 Warp 必须跑满 $\max(\text{expValue})$ 轮。</li>
</ol>
</div>

{% details WA2 Problem 1（A–B）完整推导：Amdahl 上界、两趟算子融合与重计算优化 %}
**A. 能否在不改代码的前提下实现 $20\times$ 加速？**
- 统计单个元素的浮点运算量：
  - Loop 1 (`parallel_for` `f1`): 5 FLOPs
  - Loop 2 (`parallel_for` `f2`): 4 FLOPs
  - Loop 3 (**串行** `max`): **1 FLOP**
  - Loop 4 (`parallel_for` `/`): 1 FLOP
  - Loop 5 (`parallel_for` `f3`): 4 FLOPs
  - 合计每元素 $5 + 4 + 1 + 1 + 4 = 15$ FLOPs，其中本质串行比例 $s = \frac{1}{15}$。
- 由 Amdahl 定律，即便拥有无限核心、无限带宽与零延迟，最大加速比上界为：
  $$S_{\max} = \frac{1}{s} = \frac{1}{1/15} = \mathbf{15\times} < 20\times$$
- 结论：**不可能（No）**，无法达到 $20\times$ 加速。

**B. 10 核（10 GFLOPS）、4 GB/s 带宽、256 KB 共享缓存重写与最短运行时间**
- 规模核查：$N = 10^9$，单个数组占 **4 GB** $\gg 256\text{ KB}$ 共享缓存，任何写入主存的中间数组都会立刻被驱逐，必须重新从主存读回。
- 依赖分析：Loop 4 需要全局 `maxValue`，它依赖全部 `c[0..N-1]`，因此**必须至少执行两趟遍历**。
- **方案 1（标准两趟融合：缓存 `c[]` 至主存，消除 `b[]` 和 `d[]`）**：
  - Pass 1：融合 Loop 1 + 2 + 3（使用每线程局部最大值 + 末尾一次 `atomicMax` 避免原子锁争用），读 `a[i]`（4 B），写 `c[i]`（4 B）；
  - Pass 2：融合 Loop 4 + 5，读 `c[i]`（4 B），写 `e[i]`（4 B）。
  - 流量：$16\text{ B/elem} \implies 16\text{ GB}$；带宽耗时 $= \frac{16\text{ GB}}{4\text{ GB/s}} = \mathbf{4.0\text{ s}}$；算力耗时 $= \frac{15\text{ GFLOPs}}{10\text{ GFLOPS}} = 1.5\text{ s}$。总运行时间 = **4.0 秒**。
- **方案 2（极限带宽优化：重计算 Rematerialization，连 `c[]` 都不写主存！）**：
  - 由于算力极其富余（10 GFLOPS，1.5 s 远小于 4.0 s 带宽时间），在 Pass 1 不写 `c[i]`，而在 Pass 2 重读 `a[i]` 并重算 `f1` 与 `f2`：

```cpp
float maxValue = 0.0f;
// Pass 1: 仅读 a[i] (4 B/elem)，每线程局部求 max 后仅调用 1 次 atomicMax
parallel_for (int t = 0; t < 10; t++) {
    float localMax = 0.0f;
    for (int i = start(t); i < end(t); i++) {
        float ai = a[i];
        float ci = f2(ai, f1(ai));
        localMax = max(localMax, ci);
    }
    atomicMax(&maxValue, localMax);
}
// Pass 2: 读 a[i] (4 B) + 重算 c_i + 写 e[i] (4 B)
parallel_for (int i = 0; i < N; i++) {
    float ai = a[i];
    float ci = f2(ai, f1(ai));
    e[i] = f3(ci / maxValue);
}
```
  - 流量核算：Pass 1 读 `a`（4 GB）+ Pass 2 读 `a`（4 GB）写 `e`（4 GB）$= \mathbf{12\text{ GB}}$！
  - 带宽时间 $= \frac{12\text{ GB}}{4\text{ GB/s}} = \mathbf{3.0\text{ s}}$；算力时间 $= \frac{(5+4+1) + (5+4+1+4)}{10} = \frac{24}{10} = \mathbf{2.4\text{ s}} < 3.0\text{ s}$！
  - 总运行时间进一步压缩至 **3.0 秒**！（若题目隐含保留最终 `b, c, d` 语义则选方案 1 得 **4.0 s**；若仅需最终输出 `e`，重计算方案 2 达到理论最优 **3.0 s**！）
{% enddetails %}

{% details WA2 Problem 2（A–B）完整推导：ISPC 最差 SIMD 利用率与 CUDA 满二叉树遍历 %}
**A. 8 宽 SIMD 最差输入构造与利用率计算**
先列出三条互斥执行路径及各自的浮点操作数：
- 路径 1（`x <= 0`）：`x *= -1.0` $\implies$ **1 FLOP**；
- 路径 2（`0 < x < 10`）：`x *= 2.0` (1) + `x -= 6.0` (1) $\implies$ **2 FLOPs**；
- 路径 3（`x >= 10`）：`x *= 2.0` (1) + `x = x*x + x` (2) $\implies$ **3 FLOPs**。

若一个 8 宽 Gang 同时触发全部 3 条路径，硬件必须依次执行：
1. `x *= 2.0`（1 周期）
2. `x -= 6.0`（1 周期）
3. `x = x*x + x`（2 周期）
4. `x *= -1.0`（1 周期）
合计 **5 个 SIMD 周期**（$= 8 \times 5 = 40$ 个通道-周期）。为最小化分子（有效标量操作数），只需分配 **1 个通道**走路径 3（如 `10.0`，3 ops）、**1 个通道**走路径 2（如 `5.0`，2 ops），其余 **6 个通道**全部走操作最少的路径 1（如 `-1.0`，各 1 op）：
$$\text{有效操作数} = 3 + 2 + 6 \times 1 = 11, \quad \text{SIMD Utilization} = \frac{11}{8 \times 5} = \mathbf{\frac{11}{40} = 27.5\%}$$
（验算只触发 2 条路径的情形：1 通道路径 3 + 7 通道路径 1 $\implies \frac{3+7}{8 \times 4} = \frac{10}{32} = 31.25\% > 27.5\%$；1 通道路径 2 + 7 通道路径 1 $\implies \frac{2+7}{8 \times 3} = \frac{9}{24} = 37.5\%$。故 **每 8 个元素为 `{-1, -1, -1, -1, -1, -1, 5, 10}`** 严格取得全局最低利用率 **$11/40 = 27.5\%$**！）

**B. CUDA 满二叉树（深度 10）随机路径的 SIMD 利用率**
- **关键洞察 1（无循环长度分化）**：因为是一棵**深度为 10 的满二叉树**，从根到任意叶节点的路径长度**严格相等（均为 10 层）**！同一 Warp 内全部 32 个线程同时进入 `while (!n->isLeaf)`，也同时完成第 10 轮循环退出，**完全不存在早退/长尾循环分化**！
- **关键洞察 2（`if/else` 指针选择的微弱分化或谓词化）**：每层循环体内 `value = max(...)` 与 `randBool()` 均为 100% 满通道执行；唯一潜在分化在于 `if (x) n = n->left; else n = n->right;`。在 SIMT 执行下，平均一半线程走 `if`、一半走 `else`，仅这一条赋值语句表现为 50% 利用率（而在现代 GPU PTX 编译中，简单赋值往往被编译为单条无分化的谓词选择指令 `SEL`/`CMOV`，使整个 Kernel 利用率接近 **100%**；即使未谓词化，由于 `if/else` 仅占循环体极少指令比例，总体 SIMD 利用率依然极高）。
{% enddetails %}

{% details WA2 Problem 3（A–B）完整推导：全局锁争用与单屏障私有直方图归约 %}
**A. 性能瓶颈诊断**
- **粗粒度全局锁争用（Lock Contention）导致完全串行化**：4 个线程在每一次循环迭代（共 $N$ 次）都要争抢同一把全局锁 `myLock`。每次仅允许 1 个线程更新 `bins[binId]`，不仅把整个核心计算彻底串行化，还引发剧烈的**缓存行乒乓（Cache Line Ping-Pong）**（包含 `myLock` 和 `bins` 的缓存行在 4 个核心间不断失效与回写），甚至比单线程版本更慢。

**B. 无锁 + 单 `barrier()` 高性能实现**
核心思想：每个线程维护私有局部直方图 `local_bins[NUM_THREADS][10]`（注意最好按 64 字节缓存行填充对齐，避免伪共享！），主循环零锁零同步统计，仅调用 **1 次 `barrier()`** 后合并 10 个桶（因为 $10 \ll N$，最终归约耗时可忽略）：

```cpp
const int N = VERY_LARGE_NUMBER;
const int NUM_THREADS = 4;
int data[N];
int bins[10];
// 64B 对齐填充（16 ints = 64B）防止不同线程写 local_bins 时发生伪共享
int local_bins[NUM_THREADS][16]; // 初始化为 0

void run(int threadId) {
    int elsPerThread = N / NUM_THREADS;
    int start = threadId * elsPerThread;
    int end = start + elsPerThread;

    // 阶段 1：完全并行、无锁更新线程私有桶
    for (int i = start; i < end; i++) {
        int binId = data[i] / 10;
        local_bins[threadId][binId]++;
    }

    barrier(); // 唯一一次全局屏障

    // 阶段 2：归约合并 10 个桶（可由 thread 0 完成，或 4 线程按桶并行分摊）
    if (threadId == 0) {
        for (int b = 0; b < 10; b++) {
            int sum = 0;
            for (int t = 0; t < NUM_THREADS; t++)
                sum += local_bins[t][b];
            bins[b] = sum;
        }
    }
}
```
{% enddetails %}

{% details WA2 Problem 4（A–C）完整推导：CSR 图邻接均值的数据并行原语实现 %}
以示例图追踪验证每一步：`vertValues = [1.5, 3.1, 5.0, 4.2]`，`edgeStarts = [0, 3, 5, 7, 8]`，`edges = [1, 2, 3, 0, 3, 1, 3, 2]`，`NUM_VERTS = 4, NUM_EDGES = 8`。

**A. 构造 `segmentStarts[NUM_EDGES]`**
将全 1 数组（长度 `NUM_VERTS`）按照前 `NUM_VERTS` 个起始索引 `edgeStarts[0..NUM_VERTS-1]` 散射（`scatter`）到初始化为全 0 的 `segmentStarts`：

```cpp
bool ones[NUM_VERTS];
allOnes(ones, NUM_VERTS);                   // [1, 1, 1, 1]
bool segmentStarts[NUM_EDGES];
allZeros(segmentStarts, NUM_EDGES);         // [0, 0, 0, 0, 0, 0, 0, 0]
scatter(ones, edgeStarts, segmentStarts, NUM_VERTS);
// 结果: [1, 0, 0, 1, 0, 1, 0, 1]
```

**B. 计算 `vertSums[NUM_VERTS]`**
1. 用 `gather` 按 `edges` 收集每条出边指向的目标顶点值：`edgeVals[e] = vertValues[edges[e]]`；
2. 对 `edgeVals` 按 `segmentStarts` 执行**包含式分段前缀和（`segmentedScan`）**——此时**每个顶点对应分段的最后一个元素**恰好就是该顶点所有邻居值之和！
3. 每个顶点 $v$ 分段的最后一个边下标恰好是 `edgeStarts[v+1] - 1`！用 `shiftLeft(edgeStarts, shiftedEnds, NUM_VERTS + 1)` 得到 `[edgeStarts[1], ..., edgeStarts[NUM_VERTS]]`，再用 `map(subOne, ...)` 减 1 即得 `lastEdgeIdx = [2, 4, 6, 7]`；
4. 用 `gather` 从分段扫描结果中抽取这些末尾下标即得 `vertSums`！

```cpp
int subOne(int x) { return x - 1; }

float edgeVals[NUM_EDGES];
gather(vertValues, edges, edgeVals, NUM_EDGES);
// edgeVals = [3.1, 5.0, 4.2,  1.5, 4.2,  3.1, 4.2,  5.0]

float scannedVals[NUM_EDGES];
segmentedScan(edgeVals, segmentStarts, scannedVals, NUM_EDGES);
// scannedVals = [3.1, 8.1, 12.3,  1.5, 5.7,  3.1, 7.3,  5.0]

int edgeEnds[NUM_VERTS];
shiftLeft(edgeStarts, edgeEnds, NUM_VERTS + 1);   // [3, 5, 7, 8]
int lastEdgeIdx[NUM_VERTS];
lastEdgeIdx = map(subOne, edgeEnds);              // [2, 4, 6, 7]

float vertSums[NUM_VERTS];
gather(scannedVals, lastEdgeIdx, vertSums, NUM_VERTS);
// vertSums = [12.3, 5.7, 7.3, 5.0]
```

**C. 计算 `newVertValues[NUM_VERTS]`**
每个顶点的出度 `numEdges[v] = edgeStarts[v+1] - edgeStarts[v]`，利用数组减法截断规则直接算出：

```cpp
int edgeEnds[NUM_VERTS];
shiftLeft(edgeStarts, edgeEnds, NUM_VERTS + 1); // [3, 5, 7, 8]
int degrees[NUM_VERTS];
degrees = edgeEnds - edgeStarts;                // [3-0, 5-3, 7-5, 8-7] = [3, 2, 2, 1]
float newVertValues[NUM_VERTS];
newVertValues = vertSums / degrees;             // [4.1, 2.85, 3.65, 5.0]
```
{% enddetails %}

{% details WA2 Problem 5（A–B）完整推导：粒子模拟减半加锁与三角循环负载不均 %}
**A. 不增加变量、不改变循环映射，将加锁/解锁次数减半（$N^2 \to N^2 / 2$）**
- 仔细观察原代码：在外层 `i` 的整个内层 `j` 循环期间，每迭代一次 `j` 都要对 `particles[i].l` 重复加锁与解锁！
- 如果直接把 `lock(particles[i].l)` 提到内层 `j` 循环之外会有**死锁风险**（如果同时持 `i` 又锁 `j`）吗？**检查锁序！** 内层循环满足严格不等式 **$i < j$**！两个线程无论如何都不会出现反向锁序（总是由小编号锁到大编号），因此**绝不会死锁**！
- 将 `lock(particles[i].l)` 与 `unlock(particles[i].l)` 移到内层 `j` 循环之外（每次 `i` 仅加锁 1 次，共 $N$ 次 + 内层 `j` 的 $N^2/2$ 次 $\approx N^2/2$，相比原版 $N^2$ 次精确减少 $2\times$！）：

```cpp
for (int i = start; i < end; i++) {
    lock(particles[i].l);            // 外提：只锁 1 次，且满足 i < j 严格全序无死锁！
    for (int j = i + 1; j < N; j++) {
        float force = gravity(i, j);
        particles[i].force += force;
        lock(particles[j].l);
        particles[j].force += force;
        unlock(particles[j].l);
    }
    unlock(particles[i].l);
}
```
（注：虽然在持 `particles[i].l` 期间可能短暂阻塞试图更新 `particles[i]` 的另一线程——由于线程 0 的 $i \in [0, N/2)$ 而线程 1 的 $j > i \ge N/2$，线程 1 **永远不会访问 $j < N/2$ 的粒子**，所以线程 0 持 `particles[i].l` 根本不会阻塞线程 1！零额外阻塞、零死锁、零新变量！）

**B. 与锁次数无关的重大性能缺陷及修复**
- **性能缺陷：严重的静态负载不均衡（Load Imbalance）！**
  - 内层循环范围是 `j = i+1 .. N-1`，是一个**上三角工作量**：
    - Thread 0（`i = 0 .. N/2 - 1`）的工作量 $= \sum_{i=0}^{N/2-1}(N - 1 - i) \approx \mathbf{\frac{3}{8} N^2}$（占总计算量的 **75%**！）；
    - Thread 1（`i = N/2 .. N - 1`）的工作量 $= \sum_{i=N/2}^{N-1}(N - 1 - i) \approx \mathbf{\frac{1}{8} N^2}$（仅占 **25%**！）。
  - Thread 1 早早结束并空闲，双核加速比上限被卡死在 $\frac{1/2}{3/8} = \mathbf{1.33\times}$！
- **解决方案**（任选其一）：
  1. **交错分配（Interleaved / Cyclic Assignment）**：Thread 0 处理偶数 `i`，Thread 1 处理奇数 `i`（或首尾配对：Thread 0 取 `[0, N/4) U [3N/4, N)`），使两线程各精确承担 $50\%$ 工作量；
  2. **动态任务队列 / Work-Stealing**：以小块（如每次 64 个 `i`）动态分配，自动平衡三角负载。
{% enddetails %}

{% details WA2 Problem 6（A–C）（同 WA3 Problem 4）完整推导：CUDA `sortOfExp` 周期、带宽与最小 Warp 数 %}
**A. 每个 Warp 的指令总周期数**
1. 加载指令：`expValue = inputExps[threadId]`（1 周期）+ `baseValue = inputValues[threadId]`（1 周期）$= \mathbf{2\text{ 周期}}$。
2. 循环体分析：每 8 个连续元素至少有一个 8，故每个 32 宽 Warp（含 4 组连续 8 元素）内必然存在 `expValue == 8` 的线程，循环必须执行满 **8 轮**（`i = 0..7`）。
   - **关键防坑点**：`if (i < 2)` 判定的是**所有活跃线程完全一致的循环变量 `i`**！当 `i = 0, 1` 时所有活跃线程同走 `if` 分支（1 次乘法）；当 `i = 2..7` 时所有活跃线程同走 `else` 分支（1 次乘法）。**`if (i < 2)` 没有任何分支分化！**
   - 每轮循环仅执行 2 条算术指令（`result *= baseValue` 与 `result *= 2.0f / 4.0f`），8 轮共 $8 \times 2 = \mathbf{16\text{ 周期}}$。
3. 存储指令：`resultValues[threadId] = result` $= \mathbf{1\text{ 周期}}$。
- **合计**：$2 + 16 + 1 = \mathbf{19\text{ 周期/Warp}}$。

**B. 假设 30 周期/Warp、32 GB/s 带宽：瓶颈判定与等待占比**
- 每 Warp 访存流量：32 线程 $\times$（读 4 B `int` + 读 4 B `float` + 写 4 B `float`）$= 32 \times 12 = \mathbf{384\text{ B/Warp}}$。
- 8 个 SM @ 1 GHz 满速运行时的 Warp 完成速率 $= \frac{8 \times 10^9\text{ clk/s}}{30\text{ clk/Warp}} = \frac{8}{30} \times 10^9\text{ Warp/s}$。
- 满速所需内存带宽：
  $$\text{BW}_{\text{req}} = \frac{8 \times 10^9}{30} \times 384\text{ B} = \frac{3072}{30}\text{ GB/s} = \mathbf{102.4\text{ GB/s}} > 32\text{ GB/s}$$
- 结论：**内存带宽受限（Memory-bandwidth bound）**！
- 核心计算利用率 $= \frac{32}{102.4} = \frac{5}{16} = 31.25\%$；**GPU 等待内存的时间占比** $= 1 - \frac{5}{16} = \mathbf{\frac{11}{16} = 68.75\%}$！

**C. 75 周期读延迟、30 周期/Warp、无限带宽：核心永不停顿所需最少 Warp 数**
- 两次加载 `inputExps[threadId]` 与 `inputValues[threadId]` 相互独立：Warp 在周期 0 发射 Load 1（周期 75 就绪），在周期 1 发射 Load 2（周期 76 就绪），随后因循环判定依赖 `expValue` 在周期 2–74 共停顿 **73 周期**（即便按保守记法仅 1 次 Load 后停顿 74 周期，结论完全相同）。
- 稳态下，每个 Warp 需消耗 **30 个核心执行周期**，并在发射完 2 次 Load 后等待 **73–74 个空闲周期**。若每 SM 驻留 $W$ 个 Warp，当某 Warp 进入等待窗口时，其余 $W - 1$ 个 Warp 必须提供至少 73–74 个执行周期：
  $$(W - 1) \times 30 \ge 73 \implies W - 1 \ge \lceil 73/30 \rceil = 3 \implies W = \mathbf{4\text{ 个 Warp（即 128 个 CUDA 线程执行上下文）}}$$
- 验算 $W = 3$：其余 2 个 Warp 仅提供 $2 \times 30 = 60 < 73$ 周期，核心停顿 13 周期；$W = 4$ 提供 $3 \times 30 = 90 > 73$ 周期，稳态核心 **0 停顿**！
{% enddetails %}

{% details WA2 Practice Problem 1–7 完整解答（数据并行消分化、CUDA 树、Cilk、Roofline、缓存、流水线） %}
- **Practice Problem 1（用 `doubleSort` + `scatter` 消除 WA1 P5 的 SIMD 分化）**：
  - 思路：像素值为 `0.0` 或 `1.0`。先构造原始索引数组 `idx = {0, 1, ..., 16*N - 1}`，调用 `doubleSort(input, idx, sortedInput, sortedIdx, 16*N)`，将所有 `0.0` 聚集到前半段、所有 `1.0` 聚集到后半段；接着调用 `myfunction(sortedInput, sortedOutput, N)`（此时全图仅在 0/1 交界处的最多 1 个 Gang 发生分化，几乎零分化！）；最后调用 `scatter(sortedOutput, sortedIdx, output, 16*N)` 将结果还原回原像素位置！
- **Practice Problem 2（深度 16 满二叉树 CUDA `traverse` 分化分析）**：
  - **不会（No）！** 因为：(1) 满二叉树所有叶节点同处深度 16，所有线程同步迭代 16 次并同时退出 `while`；(2) `if (depth % 2 == 0)` 仅依赖所有线程完全一致的 `depth`，同 Warp 内 32 线程走完全相同的 `f(val)` 或 `g(val)` 分支；(3) 题目已假设 line A 的三目选择无分化。故 SIMD 利用率高达 **100%**（主要性能瓶颈反而是非合并随机内存访问而非指令分化）。
- **Practice Problem 3（ISPC vs Cilk、缓存、RoboCup 机器人 Amdahl）**：
  - **A**：语义相似点——两者都向系统声明**循环迭代之间相互独立（无顺序依赖），可按任意顺序或并发执行**。底层实现差异——ISPC `foreach` 由编译器静态映射到**单线程内的 SIMD 向量指令通道**（同一执行上下文共享 PC）；Cilk `cilk_spawn` 由运行时动态生成细粒度任务，通过**多核 Work-Stealing 线程池**映射到不同核心的独立硬件线程上下文执行。
  - **B**：不强制并行允许运行时在所有核心都繁忙时直接将 `cilk_spawn` 退化为普通的栈上函数调用（**Work-First / Lazy Task Creation**），避免高昂的线程创建与队列管理开销，同时保持确定性的串行内存栈占用与跨核心数可移植性。
  - **C**：同 WA1 PP5C（256 KB > 32 KB，4 B 行 + LRU 导致 100% 未命中）。
  - **D（RoboCup 机器人“Neymar”能否在 3 ms 内完成？）**：
    - 基准机（2 GHz 单核）：总耗时 20 ms = 串行部分 **4 ms**（20%）+ 并行部分 **16 ms**（80%）。
    - **处理器 A（64 核 @ 1 GHz，主频减半 $\implies$ 单核耗时翻倍！）**：
      $$T_A = 4 \times 2 + \frac{16 \times 2}{64} = 8 + 0.5 = \mathbf{8.5\text{ ms}} > 3\text{ ms}\text{（失败！）}$$
    - **处理器 B（8 核 @ 4 GHz，主频翻倍 $\implies$ 单核耗时减半！）**：
      $$T_B = \frac{4}{2} + \frac{16 / 2}{8} = 2 + 1 = \mathbf{3.0\text{ ms}} \le 3\text{ ms}\text{（成功达标！）}$$
    - 结论：**可以！选择处理器 B（8 核 @ 4 GHz），恰好在 3 ms 内完成**。高单核主频压缩了 20% 串行部分是胜出关键！
- **Practice Problem 4（Roofline 推算带宽 & 异步发送 Bug）**：
  - **A**：在斜坡（带宽受限）区，$\text{Throughput} = \text{AI} \times \text{BW}$。代入任意斜坡点（如 $\text{AI}=1.0$ 时 $20\text{ GOps/s}$，或 $\text{AI}=2.0$ 拐点时 $40\text{ GOps/s}$），得：
    $$\text{BW} = \frac{20\text{ GOps/s}}{1.0\text{ ops/B}} = \mathbf{20\text{ GB/s}}$$
    左侧斜坡受 20 GB/s 带宽限制随 AI 线性上升，右侧在 40 GOps/s 平台处受处理器峰值算力封顶。
  - **B**：**缓冲区竞态覆写（Buffer Overwrite Race）**！第一次 `async_send` 立即返回并在后台异步读取 `mydata`，主线程未等待其发送完成就紧接着调用 `update_data_2(mydata)` 覆盖了同一块内存，导致接收方收到的第一条消息内容被污染（混杂新旧数据）。必须使用双缓冲或在修改前等待第一次 `async_send` 完成。
- **Practice Problem 5（64 B 缓存行、128 KB 缓存与 2D 循环分块）**：
  - **A**：顺序扫描 4 GB 数组，每条 64 B 缓存行装 16 个 `float`，每 16 次加载仅首元素冷未命中、后 15 次全命中 $\implies$ 未命中比例 $= \mathbf{\frac{1}{16} = 6.25\%}$。
  - **B**：`input`（32 KB）+ `output`（32 KB）$= \mathbf{64\text{ KB}} < 128\text{ KB}$ 缓存！第 1 轮 `j = 0` 后两数组全部常驻缓存，稳态 `j > 0` 未命中比例 $= \mathbf{0\%}$！
  - **C（32 KB 缓存下的 2D 循环重写）**：
    - 诊断：单行 `input[j]` 大小 $= 8192 \times 4\text{ B} = \mathbf{32\text{ KB}}$，已占满整个 32 KB 缓存！原循环按行扫描 `i = 0..8191` 时同时读取 `input[j]` 和 `input[j+1]`（共 64 KB > 32 KB），导致 `input[j+1]` 刚加载进缓存就在遍历到行尾前被驱逐，到下一轮 `j+1` 时必须重新加载，**每行都被从主存加载 2 次**！
    - 优化：**列方向分块（Strip-mining / Blocking along `i`）**，例如按 `BLOCK = 1024`（每块每行仅占 4 KB，3 行输入+输出仅 12 KB $\ll 32\text{ KB}$），外层遍历列块、内层遍历所有行 `j`，使 `input[j+1]` 块始终留在缓存供下一行 `j+1` 直接命中（加载次数减半！）：

```cpp
const int B = 1024; // 4 KB/行，远小于 32 KB 缓存
for (int ii = 0; ii < SIZE_2; ii += B)
    for (int j = 0; j < SIZE_1 - 1; j++)
        for (int i = ii; i < ii + B; i++)
            output[j][i] = input[j+1][i] + input[j][i];
```
- **Practice Problem 6（期中批改流水线）**：
  - **A（延迟）**：$5 + 6 + 15 + 5 + 5 = \mathbf{36\text{ 分钟}}$。
  - **B（稳态吞吐量）**：瓶颈为 Raj（Q3，15 分钟/份）$\implies \frac{60}{15} = \mathbf{4\text{ 份/小时}}$。
  - **C（分配 Pranil 和 Drew）**：两人都应去协助瓶颈 **Q3**（共 3 人并行批改 Q3，平均每 $15/3 = 5$ 分钟完成 1 份，吞吐量升至 12 份/小时）。此时新瓶颈转移至 **Arden（Q2，6 分钟/份）**，新稳态吞吐量 $= \frac{60}{6} = \mathbf{10\text{ 份/小时}}$！
- **Practice Problem 7（同 PP12A/C：Roofline 绘制与三循环融合）**：
  - **A**：峰值算力 $= 2\text{ cores} \times 1\text{ GHz} \times 4 = \mathbf{8\text{ GOps/s}}$，带宽 $= 4\text{ GB/s}$，拐点 $\text{AI} = 8/4 = \mathbf{2.0\text{ ops/B}}$。各点坐标：`(0.5, 2), (1.0, 4), (2.0, 8), (4.0, 8), (8.0, 8)`。
  - **B（三循环融合）**：
    - 原代码每元素流量：Loop 1 读 A,B 写 C（3）；Loop 2 读 C,B 写 D（3）；Loop 3 读 D,A 写 E（3）$\implies$ **共 9 次数组元素传输（36 B）**，3 次算术运算，AI $= 3/36 = 1/12\text{ ops/B}$。
    - 融合后：`for (int i=0; i<VERY_LARGE; i++) E[i] = (A[i] * B[i] + B[i]) - A[i];`（仅读 A, B，写 E，共 **3 次传输 = 12 B**，AI $= 3/12 = 1/4\text{ ops/B}$）。
    - 带宽受限加速比 $= \frac{36\text{ B}}{12\text{ B}} = \mathbf{3\times}$！
{% enddetails %}

{% details WA2 Practice Problem 8（A–G）：Cardinal 四级流水线深度解析 %}
![书面作业 2 Practice Problem 8 官方原图：Cardinal 处理器四级流水线（IF/D/EX/WB）执行 6 条独立指令的时序示意图](/assets/images/written_s25.png)

- **A（全独立指令吞吐量）**：每周期有 1 条指令从 WB 退出 $\implies \mathbf{1\text{ 条指令/周期}}$。
- **B（全串行依赖指令吞吐量）**：无旁路转发，后一条必须等前一条完成 4 级（IF-D-EX-WB）后才能开始 IF $\implies \mathbf{0.25\text{ 条指令/周期}}$（每 4 周期完成 1 条）。
- **C（单条指令延迟）**：4 级流水线 $\implies \mathbf{4\text{ 周期}}$。
- **D（仅把 IF 翻倍为 2 条/周期）**：D、EX、WB 级仍为 1 条/周期，受最慢级限制，最大吞吐量仍为 **$\mathbf{1\text{ 条指令/周期}}$**。
- **E（4 指令循环的平均吞吐量）**：
  - 单次迭代内 4 条指令构成串行链：`Load -> Mul -> Add -> Store`，相邻依赖需间隔 4 周期，故单个迭代 `i` 跨越 $4 \times 4 = 16$ 周期。
  - **关键！不同迭代 `i` 与 `i+1` 相互独立**，但单线程顺序取指在迭代 `i` 内部按顺序发射 `Load(i)` → 停顿 3 周期 → `Mul(i)` → 停顿 3 周期 → `Add(i)` → 停顿 3 周期 → `Store(i)`，随后下一周期即可启动 `Load(i+1)`（与 `Store(i)` 独立，紧挨着发射！）。因此每次迭代从 `Load(i)` 到 `Load(i+1)` 的间隔为 **$4 + 4 + 4 + 1 = \mathbf{13\text{ 周期}}$**（如果编译器/硬件不做跨迭代乱序，严格按程序顺序在 13 周期内发射 4 条指令 $\implies$ 平均吞吐量 $= \mathbf{4/13 \approx 0.308\text{ instr/clk}}$；注：若机器完全等上条迭代 Store WB 完成才进下轮则是 $4/16 = 0.25\text{ instr/clk}$；因为 `Load(i+1)` 不依赖 `Store(i)`，13 周期是更精确的按序发射值）。
- **F（循环展开 + 软件流水交错达到 1.0 instr/clk 峰值）**：将循环 **4 路展开（Unroll by 4）** 并按阶段交错排布（先发 4 条独立 Load，再发 4 条独立 Mul，再发 4 条独立 Add，再发 4 条独立 Store），任意相邻指令间隔至少 4 周期，彻底填满 4 级流水线气泡！

```cpp
for (int i = 0; i < 500000; i += 4) {
    float x1_0 = A[i],   x1_1 = A[i+1], x1_2 = A[i+2], x1_3 = A[i+3];
    float x2_0 = 6*x1_0, x2_1 = 6*x1_1, x2_2 = 6*x1_2, x2_3 = 6*x1_3;
    float x3_0 = 4+x2_0, x3_1 = 4+x2_1, x3_2 = 4+x2_2, x3_3 = 4+x2_3;
    B[i] = x3_0; B[i+1] = x3_1; B[i+2] = x3_2; B[i+3] = x3_3;
}
```
- **G（硬件多线程隐藏 4 级流水线相关停顿）**：单个线程每发 1 条指令后需等待 **3 周期**才能发下一条依赖指令，因此最少需要 **4 个硬件线程**轮流发射（T0, T1, T2, T3, T0, ...），即可 100% 占满流水线！
{% enddetails %}

{% details WA2 Practice Problem 9–14 完整解答（Kayvon 多项式芯片、消息屏障、Fusion 选型、PKPU2.0 GPU） %}
- **Practice Problem 9（Prof. Kayvon 多项式处理器）**：
  - **A**：$4\text{ cores} \times 1\text{ GHz} \times 32 = \mathbf{128\text{ GFLOPS}}$。
  - **B**：Gang 大小应设为 SIMD 宽度 **32**。
  - **C**：每个 32 宽向量迭代需 1 次 128 B 加载（95 周期延迟）+ **5 周期**浮点算术运算，单线程周期长度 $= 95 + 5 = 100$ 周期。每核仅有 **2 个硬件线程**，每 100 周期仅执行 $2 \times 5 = 10$ 周期有效算术 $\implies$ 仅达峰值的 **$\mathbf{10\%}$（1/10）**！瓶颈不是带宽（每核每 100 周期才读写 256 B，4 核总需仅 20.5 GB/s $\ll$ 512 GB/s），而是**硬件上下文数严重不足以隐藏 95 周期读延迟**！
  - **D**：将每核硬件执行上下文数增至至少 $\frac{95 + 5}{5} = \mathbf{20\text{ 个硬件线程/核}}$（或在硬件上增加**流式预取器**提前 95 周期预取连续缓存行，同时验证带宽需求：满载时 4 核每 5 周期读写 $4 \times 256 = 1024\text{ B} \implies 204.8\text{ GB/s} < 512\text{ GB/s}$，完全满足！）。
  - **E**：峰值算力仍为 **128 GFLOPS**（增加上下文不改变 ALU 数量）。
  - **F**：`elementsPerTask = 1024`。$N = 8 \times 1024$ 仅产生 **8 个 Task**，分到 4 个核心每核仅 2 个 Task；`expensive_poly` 有数百次算术运算（远超 95 周期延迟），单核只要有 **2 个线程**（甚至 1 个线程！）就足以隐藏 95 周期延迟（如 500 周期算术 vs 95 周期延迟，2 线程即 100% 满载）！因此 **$N = 8 \times 1024$（8 Tasks，每核 2 个）与 $N = 64 \times 1024$（64 Tasks，每核 16 个）均能实现接近峰值利用率**！
  - **G**：$N = 9 \times 1024$ 产生 **9 个 Task**，分配到 4 个核心为 `3, 2, 2, 2` 个 Task——发生严重**尾部负载不均**（1 核干 3 份，其余 3 核干完 2 份就闲置，利用率仅 $9 / (4 \times 3) = 75\%$）！修复：将 `elementsPerTask` 调小（如改为 **128** 或 **256**，生成 36 或 72 个更细粒度的 Task，均分给 4 核即可消除尾效应，接近 100% 利用率）。
- **Practice Problem 10（基于阻塞消息传递实现 `barrier()`）**：
  - 集中式两阶段协议（Thread 0 为协调者，所有其他线程先发到达消息再等待释放广播，无死锁且适用于任意 $P$）：

```cpp
void barrier() {
    int tid = getThreadId(), P = getNumThreads();
    int dummyId, dummyVal;
    if (tid == 0) {
        for (int i = 1; i < P; i++)
            blockingRecv(i, &dummyId, &dummyVal); // 收集所有线程到达
        for (int i = 1; i < P; i++)
            blockingSend(i, 0, 0);                // 广播放行
    } else {
        blockingSend(0, 0, 0);                    // 通知到达
        blockingRecv(0, &dummyId, &dummyVal);     // 等待放行
    }
}
```
- **Practice Problem 13（同 WA3 PP4：`cs149_math` 算子融合与 Computer A/B 选型）**：
  - 数据规模：$N = 10^7$ floats = **40 MB/数组** $\gg 16\text{ MB}$ 缓存。
  - **最优两趟融合重写**：
    - Pass 1（融合步骤 1, 2, 3, 4）：多核 + SIMD 并行遍历 `i = 0..N-1`，读 `src1[i], src2[i], src3[i]`（12 B），算 `t1 = s1+s2`（1 op），`t2 = t1*s3`（1 op），`t3 = t2*s1`（1 op），累加局部和 `localSum += t2`（1 op），仅将 `tmp3[i]` 写回主存（4 B）——或者甚至不写 `tmp3`，但若不写 `tmp3`，Pass 2 需重读 `src1, src2, src3`（12 B）并重算 3 次运算，与直接写 `tmp3`（Pass 1 写 4 B + Pass 2 读 `tmp3` 4 B + 读 `src1/2` 4 B = 总 12 B）相比，**写 `tmp3` 总流量 = $12+4 + 8+4 = \mathbf{28\text{ B/elem}}$**；而不写 `tmp3` 时 Pass 1 读 12 B + Pass 2 读 12 B 写 `dst` 4 B $= \mathbf{28\text{ B/elem}}$（流量完全相同，但写 `tmp3` 运算量更少，不重复计算！）。
    - 核算标准两趟融合（写 `tmp3`）的运算量与流量：
      - Pass 1：4 FLOPs（`+, *, *, sum+`），流量 $= 3\text{ 读} + 1\text{ 写} = 16\text{ B}$；
      - Pass 2（`if` 或 `else` 均一样）：3 FLOPs，读 `tmp3` 和 `src1`（或 `src2`）（8 B），写 `dst`（4 B）$= 12\text{ B}$；
      - **合计**：$4 + 3 = \mathbf{7\text{ FLOPs}}$，总流量 $= 16 + 12 = \mathbf{28\text{ B}}$ $\implies \text{AI} = \frac{7}{28} = \mathbf{0.25\text{ FLOPs/byte}}$！
  - **机器选型对比**：
    - Computer A：峰值 $4 \times 1 \times 4 = 16\text{ GFLOPS}$，带宽允许上限 $= 192 \times 0.25 = 48\text{ GFLOPS} \implies$ 受算力封顶：**16 GFLOPS**！
    - Computer B：峰值 $4 \times 1 \times 8 = 32\text{ GFLOPS}$，带宽允许上限 $= 128 \times 0.25 = 32\text{ GFLOPS} \implies$ 恰好在拐点满载：**32 GFLOPS**！
    - 结论：**选择 Computer B（速度是 Computer A 的 $2\times$！）**。
- **Practice Problem 14（同 WA3 PP3：PKPU2.0 GPU 完整 6 问）**：
  - **A（峰值算力）**：$16\text{ SM} \times 1\text{ GHz} \times 32 = \mathbf{512\text{ GFLOPS}}$。
  - **B（是否分化？）**：**NO！** 输入数组以 32 个正数、32 个负数交替排列，恰好对齐 32 宽 Warp 边界！每个 Warp 内 32 个线程要么全为正（全走 `f1`），要么全为负（全走 `f2`），**零指令分化**！
  - **C（算术强度，按 Warp 算术周期 / 字节）**：每个 Warp 执行 $1(\text{mul}) + 1(\text{cmp}) + 14(f_1/f_2) = \mathbf{16\text{ 算术周期}}$（即 $16 \times 32 = 512$ FLOPs），读写 $32 \times (4 + 4) = \mathbf{256\text{ B}}$：
    - 以题目要求的“PKPU2.0 浮点算术周期数 / 字节”计：$\frac{16\text{ cycles}}{256\text{ B}} = \mathbf{\frac{1}{16}\text{ cycles/byte}}$（等价于标量 $\text{AI} = \frac{512}{256} = 2\text{ FLOPs/B}$）。
  - **D（能否隐藏 50 周期读延迟？）**：**能（Yes）！** 每核有 8 个 Warp；当 1 个 Warp 发起读停顿 50 周期时，其余 7 个 Warp 共可提供 $7 \times 16 = \mathbf{112\text{ 周期}} > 50\text{ 周期}$ 的计算量，轻松 100% 隐藏读延迟！
  - **E（128 GB/s 带宽：瓶颈与利用率）**：
    - 16 SM @ 1 GHz 满速需要带宽 $= 16\text{ Gcycles/s} \div (1/16\text{ cycles/B}) = \mathbf{256\text{ GB/s}} > 128\text{ GB/s}$！（等价于标量：$512\text{ GFLOPS} / 2\text{ FLOP/B} = 256\text{ GB/s}$）。
    - 结论：**带宽受限**！处理器利用率 $= \frac{128}{256} = \mathbf{50\%}$。
  - **F（4 选 1 硬件升级）**：
    - (a) 线程上下文翻倍：已无延迟瓶颈，无加速（$1\times$）；
    - **(b) 内存带宽增至 3 倍（384 GB/s）**：$384 > 256\text{ GB/s}$，彻底解除带宽瓶颈转为计算受限，利用率从 50% 升至 100%，获得 **$\mathbf{2\times}$ 加速比**！
    - (c) 加大缓存：数据流式仅读写各一次，无时间局部性，且初始全在主存，无加速（$1\times$）；
    - (d) 64 宽 Warp：一方面仍受 128 GB/s 带宽限制，另一方面 64 宽 Warp 恰好同时跨越 32 个正数与 32 个负数，**反而制造 50% 指令分化**！
    - 结论：选择 **(b) 将内存带宽提升至 3 倍**，预期加速比 **$2\times$**！
{% enddetails %}
