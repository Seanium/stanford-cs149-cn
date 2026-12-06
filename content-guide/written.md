本精学详解版针对 **Stanford CS149 书面作业 1–4（Written Assignments 1–4）** 提供**全题逐问完整解答、数学推导展开、硬件微架构时序证明、参考伪代码与考场高频陷阱剖析**。所有题目均对应原版 PDF 的正式计分题（Problem）与全部练习题（Practice Problem），并在每个模块嵌入官方原图与可折叠详解模块，建议先独立推演再展开核对。

### 全套书面作业知识映射与瓶颈分析框架

| 书面作业 | 对应核心课程模块 | 核心定量模型与微架构机制 | 考场最高频失分陷阱 |
| :--- | :--- | :--- | :--- |
| **WA 1** | 多核微架构、流水线、缓存、ISPC/SIMD | 峰值 FLOPS 公式、DAG 关键路径与 ILP、多线程延迟隐藏、SIMD 分化与 Gang 利用率 | 误将硬件线程数乘入峰值 FLOPS；忽略 `N` 较小时工作集完全驻留缓存（0 延迟）；漏算 SIMD 掩码通道周期 |
| **WA 2** | 算子融合、Roofline、CUDA Warp、同步原语 | Amdahl 上界、Roofline 带宽/算力拐点、算子融合与重计算、Warp 隐式 SIMD 与延迟隐藏、CSR 数据并行原语 | 跨全局规约错误融合；误把 `if(i<2)`（统一循环变量）当成分化分支；算流量时漏计写回字节 |
| **WA 3** | 专用硬件局部性、Line Buffer、AI 加速器 | `LINEBUFF` 最小双缓冲行数、2D 分块 Halo 冗余计算、加速器 `LOOP` vs `METAPIPE`、异构核 Amdahl 定律 | `LINEBUFF` 误选 3 行导致生产者阻塞；计算受限时盲目做 2D Tiling 导致 Halo 重算变慢；漏算 `METAPIPE` 共享内存端口 |
| **WA 4** | 缓存一致性（MSI）、LL/SC、内存模型、细粒度锁 | MSI 状态机与总线周期模型、LL/SC 冲突仲裁、弱内存序（W→W / R→W 重排）、伪共享、Hand-over-Hand 死锁 | 忘记 `CAS` 恒为写操作触发 `BusRdX`；双向链表/图/哈希表加锁未定全序或漏判 `idx1 == idx2`；BST 先解锁父边再锁子边导致悬空指针 |

---

## 书面作业 1（WA1）全题详解：多核架构、流水线、缓存与 ISPC / SIMD

<div class="callout" markdown="1">
<strong>WA1 核心工程铁律与考场避坑清单</strong>
<ol>
<li><strong>峰值算力公式只取决于执行单元，与硬件线程数无关</strong>：$$\text{Peak FLOPS} = N_{\text{cores}} \times f_{\text{clk}} \times W_{\text{SIMD}} \times N_{\text{issue/clk}}$$ 硬件多线程（SMT / IMT）的作用是<strong>隐藏访存或指令延迟以逼近峰值</strong>，绝不能乘进峰值算力。</li>
<li><strong>多线程延迟隐藏条件</strong>：若单线程每轮执行 $T_{\text{comp}}$ 周期有效计算后触发 $L$ 周期访存停顿，则单核需要至少 $T_{\text{needed}} = \left\lceil \frac{T_{\text{comp}} + L}{T_{\text{comp}}} \right\rceil = 1 + \left\lceil \frac{L}{T_{\text{comp}}} \right\rceil$ 个硬件线程才能达到 100% 核心利用率；若线程数 $K < T_{\text{needed}}$，稳态利用率为 $\frac{K \cdot T_{\text{comp}}}{T_{\text{comp}} + L}$。</li>
<li><strong>SIMD 平均利用率定义</strong>：$$\text{SIMD Utilization} = \frac{\sum \text{各通道实际执行的有效标量操作数}}{W_{\text{SIMD}} \times \text{总执行时钟周期数}}$$ 只要同一 Gang 内存在至少 1 条通道走 <code>if</code>、至少 1 条通道走 <code>else</code>，硬件就必须串行执行两个分支（耗时为两分支之和）。</li>
</ol>
</div>

{% details WA1 Problem 1（A–D）完整推导：峰值算术吞吐量与架构维度拆解 %}
- **A（单核单标量）**：
  $$\text{Peak} = 3\text{ cores} \times 1\text{ GHz} \times 1\text{ FLOP/clk} = \mathbf{3\text{ GFLOPS}} \quad (3 \times 10^9\text{ FLOP/s})$$
- **B（升级为 8 宽 SIMD）**：每个核心每周期完成 1 条 8 宽 SIMD 指令（等价 8 次标量浮点运算）：
  $$\text{Peak} = 3 \times 1\text{ GHz} \times 8 = \mathbf{24\text{ GFLOPS}}$$
- **C（每核增加 4 硬件线程）**：**仍为 $\mathbf{24\text{ GFLOPS}}$**。每核仍然只具备 1 套 8 宽 SIMD 算术单元，每周期最多完成 1 条 8 宽 SIMD 指令；4 个硬件上下文用于掩盖延迟、提高稳态利用率，但不提高理论峰值。
- **D（超标量：每周期同线程可并发 1 标量 + 1 条 8 宽 SIMD）**：每核每周期最多完成 $1 + 8 = 9$ 次浮点运算：
  $$\text{Peak} = 3 \times 1\text{ GHz} \times (1 + 8) = \mathbf{27\text{ GFLOPS}}$$
{% enddetails %}

{% details WA1 Problem 2（A–C）完整推导：指令依赖图、3 路受限超标量调度与 ILP %}
**A. 9 条指令的真数据依赖（RAW）图**

逐条追踪每个源寄存器最近一次的写者：
- `1: R2 <- R0, R1`（无前驱）
- `2: R3 <- R0, R1`（无前驱）
- `3: R3 <- R2(1), R3(2)` $\implies 1 \to 3, \; 2 \to 3$
- `4: R4 <- R0, R1`（无前驱）
- `5: R2 <- R2(1), R3(3)` $\implies 1 \to 5, \; 3 \to 5$
- `6: R3 <- R3(3), R4(4)` $\implies 3 \to 6, \; 4 \to 6$
- `7: R2 <- R2(5), R3(6)` $\implies 5 \to 7, \; 6 \to 7$
- `8: R4 <- R4(4), R1` $\implies 4 \to 8$
- `9: R0 <- R2(7), R4(8)` $\implies 7 \to 9, \; 8 \to 9$

```text
  [1] ──┬──────────────> [5] ──┐
        ├──> [3] ──┬───>       ├──> [7] ──┐
  [2] ──┘          └───> [6] ──┘          ├──> [9]
  [4] ─────────────┬───>                  │
                   └──────────────> [8] ──┘
```

（注：硬件通过寄存器重命名消除 WAR/WAW 伪依赖，因此标准数据流 DAG 仅保留上述 RAW 真依赖边；其中 $1 \to 5$ 为直接真依赖边，虽可通过 $1 \to 3 \to 5$ 传递到达，画出更严谨。）

**B. 3 路受限超标量最优调度（最短 10 周期完成）**

- 关键路径分析：路径 `2(MUL) -> 3(MUL) -> 6(MUL) -> 9(MUL) -> 10(MUL)`（以及经 `8` 的对称路径）包含 **5 条串联的 `MUL` 指令**。每条 `MUL` 延迟为 2 周期（在周期 $c$ 发射，则依赖者最早在周期 $c+2$ 发射），因此 5 条串联 `MUL` 发射周期最早分别为 **Clock 1, 3, 5, 7, 9**，而第 10 号指令在 Clock 9 发射并耗时 2 周期，于 **Clock 10 结束时完成**。
- 关键决策：**Clock 1 必须优先发射 3 条独立 `MUL`（2, 4, 5），把唯一的 `ADD`（1）留到 Clock 2 单独发射！** 因为约束 (a) 规定同周期并发指令必须全为 `MUL`，若 Clock 1 发射 `1(ADD)`，则 `2` 被迫推迟到 Clock 2，导致关键路径整体延后 1 周期（变成 11 周期）。而在 Clock 1 发射 `2, 4, 5` 后，Clock 2 发射 `1(ADD)`（延迟 1 周期），到 **Clock 3 时指令 `1` 和 `2` 恰好同时就绪**，指令 `3` 与 `7` 立刻在 Clock 3 发射！

| Clock 1 | Clock 2 | Clock 3 | Clock 4 | Clock 5 | Clock 6 | Clock 7 | Clock 8 | Clock 9 | Clock 10 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2, 4, 5` | `1` | `3, 7` | （空闲，等 MUL） | `6` | （空闲，等 MUL） | `8, 9` | （空闲，等 MUL） | `10` | （`10` 第 2 周期完成） |

- 结论：指令流完成所需的最少周期数为 **10 个时钟周期**（最后一条指令 `10` 于 Clock 9 开始执行，于 Clock 10 末完成）。

**C. 升级为 5 路超标量是否合理？**
- **不合理（No）**。该指令流自身的**指令级并行度（ILP）非常有限**：整个 DAG 在任意时刻最多只有 4 条相互独立的指令（起始层的 `{1, 2, 4, 5}`，且在全 `MUL` 约束下最多仅 3 条能同周期发射），在后续周期中由于长依赖链制约，每周期可发射指令数更降至 1–2 条。执行时间完全受限于 10 周期的关键路径，扩展到 5 路超标量无法带来任何加速，只会白白增加发射逻辑面积与功耗。
{% enddetails %}

{% details WA1 Problem 3（A–B）完整推导：流水线稳态吞吐量与单份延迟 %}
先计算流水线各级（Stage）的处理能力（份/分钟）：
- **Stage 1（Q1）**：2 名助教并行，每人 3 分钟/份 $\implies \text{吞吐量} = \frac{2}{3}\text{ 份/分钟}$；
- **Stage 2（Q2）**：3 名助教并行，每人 1 分钟/份 $\implies \text{吞吐量} = \frac{3}{1} = 3\text{ 份/分钟}$；
- **Stage 3–7（Q3–Q7）**：各 1 名助教，每人 1 分钟/份 $\implies \text{吞吐量} = 1\text{ 份/分钟}$。

- **A（稳态吞吐量）**：流水线稳态吞吐量取决于最慢的瓶颈级：
  $$\text{Throughput} = \min\!\left(\frac{2}{3},\, 3,\, 1,\, 1,\, 1,\, 1,\, 1\right) = \mathbf{\frac{2}{3}\text{ 份/分钟}}$$
- **B（单份试卷延迟）**：由于上游入口（Q1）输出速率为 $2/3\text{ 份/分钟}$，严格低于所有下游各级的能力（$\ge 1\text{ 份/分钟}$），因此稳态下任何下游队列均**不会发生堆积等待**。每份试卷到达各级后立刻被批改，总延迟为各级服务时间之和：
  $$\text{Latency} = 3 + 1 + 1 + 1 + 1 + 1 + 1 = \mathbf{9\text{ 分钟}}$$
{% enddetails %}

{% details WA1 Problem 4（A–B）完整推导：硬件多线程利用率与缓存工作集临界点 %}
**A（$N = 10^9$，`ITERS = 10` 时的稳态利用率）**
1. **缓存行为判定**：数组 `in` 包含 $10^9$ 个 `float`，占用 $4\text{ GB}$ 内存；每个线程扫描 $2\text{ GB}$，远超 $16\text{ MB}$ 缓存容量。同时缓存行大小为 $4\text{ B}$（仅 1 个 `float`），既无空间局部性，又在 1000 轮外层循环中因容量溢出丧失时间局部性。因此**每一次 `in[j]` 读操作都是缓存未命中**，需等待 **50 周期**。写延迟为 0。
2. **双线程交错时序追踪**：
   - 每个线程每轮内层 `j` 循环包含：**1 次未命中读（停顿 50 周期）+ 10 周期浮点计算**，单线程单轮周期长度为 $10 + 50 = 60$ 周期。
   - 稳态下（假设核心每周期做 1 次浮点运算，访存停顿时切换线程）：
     ```text
     周期:  0..9   10..19  20..............59  60..69  70..79  80.............119
     T0:   [计算10][---- 读未命中停顿 50 周期 ----][计算10][---- 读未命中停顿 50 周期 ----]
     T1:   [等CPU ][计算10][---- 读未命中停顿 50 周期 ----][计算10][---- 停顿 50 ----]
     核心:  [ T0  ][ T1  ][     核心完全空闲 40 周期     ][ T0  ][ T1  ][  空闲 40  ]
     ```
   - 每 60 个时钟周期构成一个完整稳态循环，期间核心仅工作 $10 + 10 = 20$ 周期：
     $$\text{Utilization} = \frac{20}{60} = \frac{1}{3} \approx \mathbf{33.3\%}$$

**B（$N = 10^6$ 时：升频 25% vs 读延迟降至 20 周期）**
- 关键尺寸核算：$N = 10^6$ 个 `float` 仅占 **$4\text{ MB}$**！输入数组 `in`（4 MB）与输出数组 `out`（4 MB）之和仅为 **$8\text{ MB} < 16\text{ MB}$ 缓存容量**！
- 在第 1 轮外层循环（`i = 0`）发生冷未命中后，整个 `in` 和 `out` 数组全部常驻于 16 MB 缓存中；后续 **999 轮外层循环（占 99.9% 执行量）的缓存命中率为 100%（0 延迟）**！
- 因此稳态下程序完全是**计算受限（Compute-bound）**的：
  - 降低内存读延迟（50 → 20 周期）仅加速 `i = 0` 这 0.1% 的冷启动阶段，整体性能提升微乎其微（$< 0.5\%$）；
  - **将主频提升 25%** 直接将 99.9% 的计算阶段缩短至原来的 $1/1.25$，带来接近 **25% 的整体性能提升**。
- 结论：选择**将处理器主频提高 25%**。
{% enddetails %}

{% details WA1 Problem 5（A–B）完整推导：13 行周期斜带图像的 SIMD 周期与利用率 %}
图像每行宽 16 像素，按 `programCount = 4` 划分为 4 个 Gang：`[0..3], [4..7], [8..11], [12..15]`。
- 纯白 Gang（4 个 `1.0`）：只执行 `foo()` $\implies$ **1 周期**；
- 纯黑 Gang（4 个 `0.0`）：只执行 `bar()` $\implies$ **10 周期**；
- 混合分化 Gang（既有 `1.0` 又有 `0.0`）：必须先后执行 `foo()` 与 `bar()` $\implies 1 + 10 = \mathbf{11\text{ 周期}}$。

**A. 逐行统计 13 行完整周期（$r = 0, 1, \dots, 12$，黑像素位于 $[r, r+3]$）**
- **对齐行（共 4 行：$r \in \{0, 4, 8, 12\}$）**：4 个黑像素恰好完整落入 1 个 Gang，其余 3 个 Gang 全白：
  $$\text{每行周期} = 10 + 1 + 1 + 1 = \mathbf{13\text{ 周期}}$$
- **跨界分化行（共 9 行：$r \in \{1,2,3, 5,6,7, 9,10,11\}$）**：4 个黑像素横跨相邻 2 个 Gang（导致 2 个分化 Gang），其余 2 个 Gang 全白：
  $$\text{每行周期} = 11 + 11 + 1 + 1 = \mathbf{24\text{ 周期}}$$
- **每 13 行的总时钟周期**：
  $$T_{13} = 4 \times 13 + 9 \times 24 = 52 + 216 = \mathbf{268\text{ 周期}}$$
- **整张 $N$ 行图像的总时钟周期**（$N$ 为 13 倍数）：
  $$T_{\text{total}}(N) = \mathbf{\frac{268}{13} N \text{ clocks}}$$

**B. 总体平均 SIMD 利用率**
- 每一行（无论对齐与否）都恰好有 4 个黑像素（各需 10 次有效标量运算）和 12 个白像素（各需 1 次有效标量运算），因此每行总有效标量运算量恒为：
  $$W_{\text{row}} = 4 \times 10 + 12 \times 1 = \mathbf{52\text{ 有效标量运算}}$$
- 每 13 行的有效标量运算总量 $= 13 \times 52 = 676$；每 13 行 4 宽 SIMD 提供的总通道-周期数 $= 4 \times 268 = 1072$：
  $$\text{Avg SIMD Utilization} = \frac{13 \times 52}{4 \times 268} = \frac{676}{1072} = \mathbf{\frac{169}{268} \approx 63.06\%}$$
{% enddetails %}

{% details WA1 Practice Problem 1（A–B）：ISPC 向量内联翻译与分块转交错优化 %}
**A. 完整向量内联函数实现（注意必须用 `gatherVec` / `scatterVec`！）**

```cpp
void my_vector_function(uniform int N, uniform float* in, uniform float* out) {
    intVec programIndex; // {0, 1, ..., PROGRAM_COUNT-1}
    maskVec allOn       = initMaskVec(true);
    intVec programCount = initVec(PROGRAM_COUNT, allOn);
    intVec nVec         = initVec(N, allOn);
    intVec chunkSize    = divVec(addVec(nVec, addVec(programCount, initVec(-1, allOn), allOn), allOn),
                                 programCount, allOn);
    intVec start        = mulVec(programIndex, chunkSize, allOn);
    intVec end          = addVec(start, chunkSize, allOn);

    // if (end > N) end = N;
    maskVec clampMask   = lessThanVec(nVec, end, allOn); // N < end
    end                 = copyVec(nVec, clampMask);      // masked write: only lanes where end > N

    // for (int i = start; i < end; i++)
    intVec i            = copyVec(start, allOn);
    intVec one          = initVec(1, allOn);
    floatVec two        = initVec(2.0f, allOn);
    maskVec loopMask    = lessThanVec(i, end, allOn);
    while (countOnesVec(loopMask, allOn) > 0) {
        // 各通道的 i 间隔 chunkSize，并非连续地址！必须用 gather/scatter
        floatVec val    = gatherVec(in, i, loopMask);
        floatVec res    = mulVec(two, val, loopMask);
        scatterVec(out, i, res, loopMask);
        i               = addVec(i, one, loopMask);
        loopMask        = lessThanVec(i, end, allOn);
    }
}
```

**B. 性能缺陷与 ISPC 重写**
- **性能缺陷**：原代码采用**分块（Blocked）映射**，同一时钟周期内各 SIMD 通道访问的地址为 `0, chunkSize, 2*chunkSize, ...`，步长高达 `chunkSize`，导致编译器无法生成高效的连续向量加载/存储（`loadVec`/`storeVec`），只能退化为昂贵的 `gather`/`scatter` 指令，且严重破坏空间局部性与缓存行利用。
- **优化重写（交错映射 / `foreach`）**：

```cpp
void my_ispc_function(uniform int N, uniform float* input, uniform float* output) {
    for (uniform int i = 0; i < N; i += programCount) {
        int idx = i + programIndex;
        if (idx < N) {
            output[idx] = 2.0f * input[idx]; // 连续打包 loadVec / storeVec!
        }
    }
    // 或直接等价写作: foreach (i = 0 ... N) { output[i] = 2.0f * input[i]; }
}
```
{% enddetails %}

{% details WA1 Practice Problem 2（A–D）：多核架构、32 KB 缓存、2 路受限超标量与多线程 %}
- **A（峰值吞吐量）**：$2\text{ cores} \times 3\text{ GHz} \times 8 = \mathbf{48\text{ GFLOPS}}$（4 路多线程不乘入峰值）。
- **B（32 路多线程 vs 4 宽 SIMD）**：
  - 数组 `A[1024]` 大小仅为 $1024 \times 4\text{ B} = \mathbf{4\text{ KB}} \ll 32\text{ KB}$ 缓存！
  - 第 1 轮外层循环（`i = 0`）后 `A` 全部常驻缓存，后续 9999 轮（99.99%）**缓存命中率 100%**（命中仅 1 周期，无 16 周期长访存停顿！）。
  - 因此单核已几乎无访存停顿，添加 32 路多线程几乎带来 **1×（无加速）**；而添加 **4 宽 SIMD** 可将内层求和向量化（使用 4 路部分和向量累加器并在末尾规约），获得接近 **$4\times$** 的加速比！
  - 结论：**选择 4 宽 SIMD，比 32 路多线程快约 $4\times$**。
- **C（9 指令 DAG 与 1 MUL + 1 ADD 2 路超标量）**：
  - RAW 依赖边：$1 \to 2, 1 \to 3, 1 \to 5$；$2 \to 4, 2 \to 5$；$3 \to 4$；$4 \to 6, 4 \to 7$；$5 \to 6, 5 \to 7, 5 \to 8$；$6 \to 8$；$7 \to 9$；$8 \to 9$。
  - 注意 `2, 3` 都是 `ADD`，无法同周期执行；而 `4(MUL)` 与 `5(ADD)` 互相独立，恰好可在同一周期并发！同理 `7(ADD)` 与 `8(MUL)` 独立且类型互补，也可同周期并发！
  - 最优调度（共 **7 个时钟周期**）：
    - Clock 1: `1 (ADD)`
    - Clock 2: `2 (ADD)`
    - Clock 3: `3 (ADD)`
    - Clock 4: `4 (MUL)` + `5 (ADD)`（双发射！）
    - Clock 5: `6 (ADD)`
    - Clock 6: `7 (ADD)` + `8 (MUL)`（双发射！）
    - Clock 7: `9 (MUL)`
  - 最少周期数：**7 clocks**。
- **D（2 线程核，1 Load + 10 算术，90 周期延迟）**：
  - 单线程周期长度 $= 10\text{（算术）} + 90\text{（访存延迟）} = 100$ 周期（注：若 Load 发射另占 1 周期且延迟指等待 90 周期，则为 $10+90=100$ 周期内两线程各做 10 次算术）。
  - 2 个线程在每个 100 周期窗口内共执行 $2 \times 10 = 20$ 周期算术计算，稳态利用率 $= \frac{20}{100} = \mathbf{20\%}$。
{% enddetails %}

{% details WA1 Practice Problem 3（A–E）：NBA2K 处理器（显式 4 路超标量 32 宽 SIMD） %}
- **A（峰值吞吐量）**：$16\text{ cores} \times 2\text{ GHz} \times 4\text{ instr/clk} \times 32\text{ lanes} = \mathbf{4096\text{ GFLOPS}}$（$4.096 \times 10^{12}$ 标量运算/秒）。
- **B（最大并发线程数）**：$16\text{ cores} \times 64\text{ threads/core} = \mathbf{1024\text{ threads}}$。
- **C（单累加器 `accum += val` 峰值占比）**：
  - 16 个 Task 恰好占满 16 个核心，Gang=32 恰好占满 32 宽 SIMD，0 访存延迟。
  - **致命瓶颈**：最内层 `for (j=0; j<4096; j++) accum += val;` 的前后两次迭代存在**严格的数据依赖（Loop-carried RAW dependency on `accum`）**！同线程的 ILP 仅为 **1**，核心每周期只能发射 **1 条** 32 宽 SIMD 指令，4 路超标量宽度有 3 路闲置！
  - 峰值占比 $= \frac{1}{4} = \mathbf{25\%}$。
- **D（4 路独立累加器 `accum[0..3]` 峰值占比）**：
  - 展开为 4 条互相独立的累加链（`accum[0]..accum[3]`），单线程 ILP 提升至 **4**，恰好喂满每核每周期 4 条 32 宽 SIMD 超标量发射宽度！
  - 峰值占比 $\approx \mathbf{100\%}$。
- **E（1 路 32 宽 SIMD、2 硬件线程/核、256 周期访存延迟）**：
  - **Yes！** 内层 `j` 循环每做 1 次 `input[i]` 加载（停顿 256 周期），就会执行 **4096 周期**的向量算术计算（`4096 >> 256`）！
  - 当线程 0 触发 256 周期访存停顿时，切换到线程 1 执行其 4096 周期计算，远远超过 256 周期延迟，从而 100% 隐藏访存延迟，实现接近 **100% 峰值算术吞吐量**！
{% enddetails %}

{% details WA1 Practice Problem 4（A–E）：多线程任务队列与缓存容量颠簸边界 %}
核心参数：单核，L1 缓存 32 KB（4 B 缓存行，LRU），命中 1 周期，未命中 200 周期，无预取，单 `TASK_A` 数组 `X` 大小 $= 64\text{K} \times 4\text{ B} = \mathbf{256\text{ KB}}$。

- **A（32 KB 缓存，内层 50 条指令）**：
  - **显著加速！约 $2\times$（接近 2 倍）**。
  - 原因：单个任务的 `X`（256 KB）已经远大于 32 KB 缓存，因此无论是 1 线程还是 2 线程，在全部 1000 轮循环中**每一次 `load X[j]` 都是缓存未命中**（200 周期延迟）！
  - 1 线程利用率：$\frac{50}{50 + 200} = 20\%$；
  - 2 线程利用率：$\frac{2 \times 50}{50 + 200} = 40\%$（双线程交错隐藏了一部分 200 周期延迟，吞吐翻倍，加速比 $\approx \mathbf{2\times}$）。
- **B（达到 100% 峰值所需硬件线程数）**：
  - 单线程每做 50 周期计算就停顿 200 周期，需满足 $T \times 50 \ge 250 \implies T = 1 + \frac{200}{50} = \mathbf{5\text{ 个硬件线程}}$。
- **C（内层改为 100,000 条指令）**：
  - **几乎无加速（约 $1.002\times$）**。单线程利用率已高达 $\frac{100000}{100000 + 200} = 99.8\%$，核心早已接近 100% 满载，增加第 2 个线程无法突破单核计算上限。
- **D（缓存扩大至 1 MB，内层 50 条指令）**：
  - **几乎无加速（$\approx 1\times$）**。2 个线程的工作集总和为 $2 \times 256\text{ KB} = 512\text{ KB} < 1\text{ MB}$！第 1 轮冷启动后（仅占 $1/1000$），后续 999 轮全部缓存命中（1 周期），单线程稳态利用率已达 $\frac{50}{51} \approx 98\%$（或按命中 1 周期即已无长停顿），多线程无法显著加速。
- **E（经典陷阱题！缓存改为 384 KB，选 1 线程还是 2 线程？）**：
  - **必须选择 1 个工作线程！**
  - 致命分析：
    - **1 个线程**：工作集 $= 256\text{ KB} < 384\text{ KB}$！除第 1 轮外，999 轮全部**缓存命中**！每元素耗时 $1 + 50 = \mathbf{51\text{ 周期}}$。
    - **2 个线程**：合并工作集 $= 2 \times 256\text{ KB} = \mathbf{512\text{ KB}} > 384\text{ KB}$！两个线程互相把对方尚未重用的缓存行从 LRU 缓存中挤出（**缓存颠簸 / Cache Thrashing**），导致**每一次加载都变成 200 周期未命中**！双线程在 250 周期内共完成 2 次迭代（100 周期计算），平均每次迭代需 $250 / 2 = \mathbf{125\text{ 周期}}$！
  - 性能对比：单线程池的吞吐量是双线程池的 $\frac{125}{51} \approx \mathbf{2.45\times}$（若忽略 1 周期命中延迟则为 $\frac{125}{50} = 2.5\times$）！
{% enddetails %}

{% details WA1 Practice Problem 5（A–C）：多核 Roofline 判定与 LRU 缓存颠簸 %}
- **A（峰值吞吐量）**：$4\text{ cores} \times 2\text{ GHz} \times 8 = \mathbf{64\text{ GFLOPS}}$。
- **B（AI = 4，带宽 64 GB/s）**：
  - 带宽允许的最大算力 $= 64\text{ GB/s} \times 4\text{ FLOP/B} = \mathbf{256\text{ GFLOPS}} > 64\text{ GFLOPS}$（峰值算力）。
  - 结论：**计算受限（Compute-bound）**（机器平衡点为 $64 / 64 = 1\text{ FLOP/B}$，程序 AI $= 4 > 1$）。
- **C（32 KB LRU 缓存每次均未命中）**：
  - 数组 `A` 大小 $= 64\text{K} \times 4\text{ B} = 256\text{ KB}$，远超 32 KB（仅能存 8192 个 `float`）。
  - 缓存行大小仅 4 字节（无空间局部性），且顺序遍历 `0..65535` 时，当访问到 `A[8192]` 时就会按 LRU 驱逐最早访问的 `A[0]`；当下一轮外层循环再次访问 `A[0]` 时，缓存里存的是末尾的 `A[57344..65535]`，`A[0]` 早已被驱逐，从而 **100% 发生容量未命中**。
{% enddetails %}

{% details WA1 Practice Problem 6（A–D）：ILP、受限超标量与 25 周期延迟多线程 %}
- **A（依赖图）**：
  - $1(\text{LD}) \to \{2, 3, 4\}(\text{ADD})$；$2 \to 5(\text{MUL})$，$3 \to 6(\text{MUL})$，$4 \to 7(\text{MUL})$；$\{5, 6\} \to 8(\text{ADD})$；$\{8, 7\} \to 9(\text{ADD})$；$9 \to 10(\text{ST})$。
- **B（最大 ILP）**：指令 `{2, 3, 4}`（以及 `{5, 6, 7}`）彼此独立，程序本身的最大 ILP 为 **3**。
- **C（1 个非乘 ALU + 1 个乘 ALU 的 2 路超标量最短周期）**：
  - 一旦 `2(ADD)` 在周期 2 完成，`5(MUL)` 就可以在周期 3 与 `3(ADD)` 并发！同理 `6(MUL)` 与 `4(ADD)` 在周期 4 并发，`7(MUL)` 可在周期 5 启动（但此时 `8` 要等 `5, 6`，恰好 `5, 6` 都已在周期 4 结束，所以 `8(ADD)` 与 `7(MUL)` 在周期 5 并发！）：
    - Clock 1: `1 (LD)`
    - Clock 2: `2 (ADD)`
    - Clock 3: `3 (ADD)` + `5 (MUL)`
    - Clock 4: `4 (ADD)` + `6 (MUL)`
    - Clock 5: `8 (ADD)` + `7 (MUL)`
    - Clock 6: `9 (ADD)`
    - Clock 7: `10 (ST)`
  - 最少周期数：**7 周期**！
- **D（每周期 1 指令，LD 延迟 25 周期所需线程数）**：
  - 每个线程每次迭代执行 **10 条指令**（周期 $c$ 执行 `LD`，随后等待 24 个空档周期——从 $c+1$ 到 $c+24$——才能在 $c+25$ 执行指令 2，指令 2–10 共占 9 周期）。
  - 要在单个线程的 **24 个等待周期**内把核心 100% 填满，其余 $T - 1$ 个线程每轮可提供 $10$ 个执行周期（1 条 LD + 9 条后续指令），因此要求：
    $$(T - 1) \times 10 \ge 24 \implies T - 1 \ge 3 \implies T = \mathbf{4\text{ 个线程}}$$
  - 验证 $T = 4$：总执行工作 $= 4 \times 10 = 40$ 周期 $\ge 25 + 9 = 34$ 周期（每线程发射 LD 后有 $3 \times 10 = 30 > 24$ 周期由另外 3 个线程执行，核心永不停顿！），而 $T = 3$ 时仅提供 $2 \times 10 = 20 < 24$ 周期，核心会停顿 4 周期。故最少需要 **4 个硬件线程**。
{% enddetails %}

{% details WA1 Practice Problem 7（A–D）：图像 SIMD 分化、转置重排与带宽代价核算 %}
- **A（主对角线灰色，其余白色，4 宽 SIMD）**：
  - 每行 16 像素 = 4 个 Gang：3 个纯白 Gang（各 10 周期），1 个含 1 灰 3 白的分化 Gang（`foo1` 10 周期 + `foo3` 10 周期 = 20 周期）。
  - 每行周期 $= 3 \times 10 + 20 = 50$ 周期；每行有效标量工作 $= 16 \times 10 = 160$；总通道-周期 $= 4 \times 50 = 200$。
  - SIMD 效率 $= \frac{160}{200} = \mathbf{80\%}$。
- **B（垂直条纹图像，4 宽 SIMD）**：
  - 每行 4 个 Gang 分别包含：`[灰,黑,灰,白]`（3 分支 = 30 周期）、`[灰,白,白,白]`（2 分支 = 20 周期）、`[灰,黑,灰,白]`（3 分支 = 30 周期）、`[灰,白,白,白]`（2 分支 = 20 周期）。
  - 每行总周期 $= 30 + 20 + 30 + 20 = \mathbf{100\text{ 周期}}$（整张 16 行图共 $16 \times 100 = \mathbf{1600\text{ 周期}}$）。
  - SIMD 效率 $= \frac{160}{4 \times 100} = \mathbf{40\%}$。
- **C（转置消除分化伪代码）**：
  ```cpp
  void myNewFunction(float* input, float* output) {
      float tmp1[16 * 16], tmp2[16 * 16];
      transpose(input, tmp1);   // 垂直条纹变为水平纯色行！
      myfunction(tmp1, tmp2);   // 每行颜色完全一致，SIMD 效率 100%！
      transpose(tmp2, output);  // 转置回原方向
  }
  ```
- **D（带宽 8 B/clk 下的总周期对比）**：
  - 图像大小 $= 16 \times 16 \times 4\text{ B} = 1024\text{ B}$。
  - 单次 `transpose` 需读 1024 B + 写 1024 B $= 2048\text{ B} \implies \frac{2048}{8} = 256$ 周期；两次转置共 **$512$ 周期**。
  - 无分化 `myfunction`：$16\text{ 行} \times 4\text{ Gang/行} \times 10\text{ 周期} = \mathbf{640\text{ 周期}}$。
  - C 问方案总耗时 $= 512 + 640 = \mathbf{1152\text{ 周期}}$，比 B 问（1600 周期）**更快**，快了 $1600 - 1152 = \mathbf{448\text{ 周期}}$！
{% enddetails %}

{% details WA1 Practice Problem 8（A–C）：缓存容量阈值与流式访存选型 %}
- **A（`SIZE = 64*1024`）**：`mydata` 占 $256\text{ KB} > 32\text{ KB}$ 缓存，且缓存行为 4 B、LRU 替换，每次循环访问元素前该元素已被驱逐，**100%（$1.0$）未命中**。
- **B（`SIZE = 2048`）**：`mydata` 仅占 $8\text{ KB} < 32\text{ KB}$！仅第 1 轮（`i = 0`）发生 2048 次冷未命中，后续 99 轮全部命中，未命中率降至 **$\mathbf{1/100 = 1\%}$**。
- **C（百万元素单趟流式遍历：缓存 vs 多线程）**：
  - **选择硬件多线程**（若缓存行大则缓存有一定空间局部性，但本题若以单趟无时间重用的核心原理看，32 KB 缓存无法提供任何**时间局部性**命中，因为 `myarray[i]` 每个元素仅访问一次！相比之下，将循环分块/并行化并用硬件多线程可在某线程等待内存加载时切换其他线程执行计算，有效隐藏访存延迟）。
{% enddetails %}

{% details WA1 Practice Problem 9（A–D）：标量 + 向量双单元超标量与多线程满载条件 %}
- **A（依赖图）**：
  - `1(LD R1) -> 2(VSPLAT V0), 3(MUL R2)`
  - `2(V0) -> 6(VMUL V2), 7(VADD V3)`
  - `3(R2) -> 4(ADD R2) -> 5(VSPLAT V1), 11(MUL R1)`
  - `5(V1), 7(V3) -> 8(VMUL V3)`
  - `6(V2), 8(V3) -> 9(VMUL V3) -> 10(VRED R1) -> 11(MUL R1) -> 12(ST)`
- **B（1 标量 + 1 向量双单元，单线程 1 周期延迟，最短 9 周期）**：
  - 注意向量指令共 **6 条**（`2, 5, 6, 7, 8, 9, 10` — 仔细数一下：`2:VSPLAT, 5:VSPLAT, 6:VMUL, 7:VADD, 8:VMUL, 9:VMUL, 10:VRED`，共 **7 条向量指令**！标量指令共 **5 条**：`1:LD, 3:MUL, 4:ADD, 11:MUL, 12:ST`）。
  - 最优调度（每个周期最多 1 标量 + 1 向量）：
    - Clock 1: `1 (LD)` [S]
    - Clock 2: `3 (MUL)` [S] + `2 (VSPLAT)` [V]
    - Clock 3: `4 (ADD)` [S] + `6 (VMUL)` [V]
    - Clock 4: `7 (VADD)` [V]（此时 `5(VSPLAT)` 也是向量指令，只能与 `7` 串行！）
    - Clock 5: `5 (VSPLAT)` [V]
    - Clock 6: `8 (VMUL)` [V]
    - Clock 7: `9 (VMUL)` [V]
    - Clock 8: `10 (VRED)` [V]
    - Clock 9: `11 (MUL)` [S]
    - Clock 10: `12 (ST)` [S]
  - 验证能否压缩到 9 周期？看向量单元本身：`2` 必须在 Clock 2 后完成，`6, 7` 依赖 `2`，`5` 依赖 `4`（Clock 3 结束 $\implies 5$ 最早 Clock 4），所以 Clock 2–8 的 **7 条向量指令**（`2, 6, 7, 5, 8, 9, 10`）恰好连续无缝占满向量单元 7 个周期（Clock 2..8），之后 `11` 依赖 `10`（Clock 9），`12` 依赖 `11`（Clock 10）！
  - 最少周期数：**10 个时钟周期**（1 标量前置 + 7 连续向量 + 2 标量后置）！
- **C（单线程，LD 延迟 20 周期时的向量单元利用率）**：
  - `1(LD)` 在 Clock 1 发射，依赖它的 `2` 与 `3` 必须等到 Clock 21 才能发射（多等 19 周期）！
  - 单次迭代总周期 $= 10 + 19 = \mathbf{29\text{ 周期}}$，期间向量单元忙 **7 周期**。
  - 向量单元利用率 $= \mathbf{\frac{7}{29} \approx 24.14\%}$。
- **D（多线程能否让向量单元达到 100% 利用率？需要多少线程？）**：
  - **能（Yes）！**
  - 检查资源配比：每个线程每轮需 **7 周期向量单元**、**5 周期标量单元**（$5 < 7$，标量单元不成为瓶颈！）。
  - 单个线程从 `LD` 到 `ST` 的总跨度为 **29 周期**（其中 7 周期占用向量单元）。要在 29 周期跨度内把向量单元的 29 个周期全部填满，需要线程数 $T$ 满足：
    $$T \times 7 \ge 29 \implies T \ge \lceil 29 / 7 \rceil = \mathbf{5\text{ 个线程}}$$
  - （验证：5 个线程每 35 周期执行 35 周期向量工作与 25 周期标量工作，单线程跨度 29 周期 $< 35$ 周期，故在 5 个线程交错下每个线程的 LD 延迟被完全隐藏，向量单元利用率可达 **100%**！）
{% enddetails %}

{% details WA1 Practice Problem 10（A–B）：三款 CPU 在两类 Mask 下的性能排序 %}
![书面作业 1 Practice Problem 10 官方原图：三款候选 CPU 规格及 Mask Image 1 与 Mask Image 2 示意图](/assets/images/written_s40.png)

**A. Mask Image 1（每行 32 像素，每 4 列有 1 个白像素，即 8 白 24 黑）**
逐一计算每行平均执行时间（单位：ns）：
1. **CPU (A)**（1 GHz，1 核，32 宽 SIMD）：整行 32 像素装入 **1 个 Gang**，同时含白（1000 次加法）与黑（10 次加法），被迫跑满 1000 周期：
   $$t_A = \frac{1000\text{ cycles}}{1\text{ GHz}} = \mathbf{1000\text{ ns/row}}$$
2. **CPU (B)**（1 GHz，12 核，2 宽 SIMD）：每行拆成 **16 个 2 宽 Gang**，其中 8 个为 `(白, 黑)`（各 1000 周期），8 个为 `(黑, 黑)`（各 10 周期），单核每行需 $8 \times 1000 + 8 \times 10 = 8080$ 周期。128 个 Task 完美均分到 12 核：
   $$t_B = \frac{8080\text{ cycles}}{12 \times 1\text{ GHz}} \approx \mathbf{673.3\text{ ns/row}}$$
3. **CPU (C)**（4 GHz，1 核，标量）：无分化，每行需 $8 \times 1000 + 24 \times 10 = 8240$ 周期：
   $$t_C = \frac{8240\text{ cycles}}{4\text{ GHz}} = \mathbf{2060\text{ ns/row}}$$
- **Mask Image 1 性能排名（快 → 慢）**：**B > A > C**！

**B. Mask Image 2（整行全白或整行全黑，行内完全无分化！）**
- 此时三款处理器均达到 100% SIMD 利用率，直接比较峰值浮点吞吐量：
  - (A): $1 \times 1 \times 32 = \mathbf{32\text{ GFLOPS}}$
  - (B): $12 \times 1 \times 2 = \mathbf{24\text{ GFLOPS}}$
  - (C): $1 \times 4 \times 1 = \mathbf{4\text{ GFLOPS}}$
- **Mask Image 2 性能排名（快 → 慢）**：**A > B > C**！
{% enddetails %}

{% details WA1 Practice Problem 11（A–C）：Lagunita 处理器——Amdahl 定律与带宽瓶颈 %}
- **A（能否在不改代码的前提下实现 $5\times$ 加速？）**
  - 先检验单核是否受带宽限制：数组 `A` 大小 $= 10^8 \times 4\text{ B} = 400\text{ MB} \gg 1\text{ MB}$ 缓存。每次迭代（1 FLOP）需读 4 B（第 1 循环）或读写 8 B（后 9 循环），单核 1 GHz 最高仅需 $8\text{ GB/s} \ll 100\text{ GB/s}$，故单核为计算受限。
  - 计算串行比例：第 1 个求和循环（串行）执行 $1N$ 次浮点运算；后 9 个 `parallel_for` 循环共执行 $9N$ 次浮点运算。串行比例 $s = \frac{1}{10} = 10\%$，并行比例 $1 - s = 90\%$。
  - 设核心数为 $X$，要达到 $5\times$ 加速：
    $$\frac{1}{0.1 + 0.9 / X} \ge 5 \implies 0.1 + \frac{0.9}{X} \le 0.2 \implies \frac{0.9}{X} \le 0.1 \implies X \ge \mathbf{9\text{ 个核心}}$$
  - 检验 9 核带宽：后 9 循环中 9 核并行每周期做 9 次除法，读写 $9 \times 8\text{ B} = 72\text{ B/clk} \implies 72\text{ GB/s} < 100\text{ GB/s}$，带宽足够！
  - 结论：**能（Yes），最少需要 9 个核心**。
- **B（允许改代码时的优化与新加速比）**
  - **修改方案**：将第 1 个串行求和循环改为**并行规约（Parallel Reduction）**（各线程求局部和后汇总到 `total`），消除 10% 的串行瓶颈！
  - 9 核运行修改后的代码：第 1 循环带宽需求 $9 \times 4 = 36\text{ GB/s} < 100\text{ GB/s}$，后 9 循环带宽需求 $72\text{ GB/s} < 100\text{ GB/s}$，全部计算受限 $\implies$ 加速比从 $5\times$ 跃升至接近 **$\mathbf{9\times}$**！
- **C（32 核版本的 3 选 1 硬件升级）**
  - **核算 32 核瓶颈**：32 核峰值算力 $= 32\text{ GFLOPS}$，但后 9 个循环的算术强度仅为 $\frac{1\text{ FLOP}}{8\text{ B}} = 0.125\text{ FLOP/B}$！100 GB/s 内存总线最多仅能支撑 $100 \times 0.125 = \mathbf{12.5\text{ GFLOPS}}$（远低于 32 GFLOPS），系统已**严重带宽受限**！
  - 2 MB 缓存仍远小于 400 MB 数组（无用）；4 宽 SIMD 只增加闲置算力（无用）；**将内存带宽提升 50%（至 150 GB/s）** 可直接带来约 **50% 性能提升**！
  - 结论：推荐**将内存带宽提高 50%**。
{% enddetails %}

{% details WA1 Practice Problem 12（A–B）：SPMD 树搜索中的两种循环结构分化深度对比 %}
**A. `find_segment_1` vs `find_segment_2` 的 SIMD 执行本质差异**
- **`find_segment_1`（双层循环：内层 `while (!node->leaf)`）**：
  - 只要 Gang 中有**任意 1 个通道**还停留在内部节点上，整个 Gang 就会被困在内层 `while` 循环中继续做 `[I-test]`，已经到达叶节点的通道只能被屏蔽空等，直到**所有 4 个通道全部抵达叶节点**才能一起走出内层循环同步执行 `[S-test]`！
  - **分化条件**：在**深度不同、高度不平衡的树**中（例如部分点在浅层早早命中叶节点，另一部分点在深层子树持续下探 20 层），`find_segment_1` 的内层循环会产生严重的**长尾等待分化**；但优势在于退出内层循环时能把所有通道的叶节点测试 `[S-test]` 对齐聚合在一起执行。
- **`find_segment_2`（单层循环 + `if (!node->leaf) ... else ...`）**：
  - 每次外层迭代把整个 Gang 分裂为两组：正在处理内部节点的通道走 `if` 分支，正在处理叶节点的通道走 `else` 分支。只要既有内部节点又有叶节点，每一步都要先后执行两个分支，但在高度不平衡树中，已经完成浅层叶测试的通道可立刻弹出栈中下一个节点继续推进，不会像 `find_segment_1` 那样被最深分支死死卡在空等状态。
- 以 `points = {0.15, 0.35, 0.75, 0.95}` 为例：
  - $p=0.95$ 经 `N0 -> N8 -> N14` 仅 2 步就到叶节点，而 $p=0.15$ 经 `N0 -> N1 -> N2 -> N4 -> N5` 需 4 步。在 `find_segment_1` 中 $p=0.95$ 到达 `N14` 后被迫干等其余通道下探，直到全部到达叶节点才统一测 `[S-test]`。

**B. 若 `[S-hit]` 内包含极其昂贵的函数，应选哪一种？**
- **优先选择 `find_segment_1`！**
- 原因：`find_segment_1` 的内层 `while` 相当于在进入 `[S-test]`/`[S-hit]` 之前插入了一道**同步屏障（Reconvergence Barrier）**，强制把所有通道重新汇聚到叶节点阶段，使得多个通道的昂贵 `[S-hit]` 函数尽可能在**同一 SIMD 周期内合并并行执行**！相反，`find_segment_2` 中不同通道会在不同外层迭代中零散地触发 `[S-hit]`，每次只有 1 条通道激活昂贵函数，导致极差的 SIMD 利用率（最坏慢 $W_{\text{SIMD}}\times$）。
{% enddetails %}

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

---

## 书面作业 3（WA3）全题详解：专用硬件局部性、Line Buffer、AI 加速器与 Meta-Pipelining

<div class="callout" markdown="1">
<strong>WA3 核心工程铁律与考场避坑清单</strong>
<ol>
<li><strong>行缓冲区（Line Buffer）最小行数定理</strong>：若消费者执行 $K$-tap 垂直滤波需要同时读取 $K$ 行完整数据，为了使生产者与消费者在稳态下<strong>同时推进而不互相阻塞</strong>，片上 Line Buffer 的最小行数必须为 <strong>$K + 1$ 行</strong>（$K$ 行正在被消费者读取，第 $K+1$ 行并发接收生产者新写入的数据——即行级双缓冲！）。</li>
<li><strong>2D 分块融合（Tiling）的算力-带宽权衡</strong>：2D 分块虽然通过将中间结果留在片上消除了片外流量，但在卷积/模板计算中会对相邻 Tile 重叠的 Halo（光晕）边界进行<strong>冗余重计算</strong>。若程序原本就是<strong>计算受限</strong>的，2D 分块会因为增加总运算量而<strong>降低性能</strong>；但在能耗受限系统中，由于片外 DRAM 访存功耗比片上 ALU 高 2–3 个数量级，仍极具价值。</li>
<li><strong>AI 加速器 <code>LOOP</code> vs <code>METAPIPE</code> 精确计时</strong>：
  <ul>
  <li>普通 <code>LOOP</code>：各阶段串行，$T = N_{\text{tiles}} \times (t_{\text{load}} + t_{\text{compute}} + t_{\text{store}})$；</li>
  <li><code>METAPIPE</code>：阶段流水重叠，稳态启动间隔（II）取决于<strong>计算单元耗时</strong>与<strong>共享内存接口总耗时（$t_{\text{load}} + t_{\text{store}}$）</strong>之较大者：$$T \approx t_{\text{fill}} + N_{\text{tiles}} \times \max\!\big(t_{\text{compute}},\, t_{\text{load}} + t_{\text{store}}\big) + t_{\text{drain}}$$</li>
  </ul>
</li>
</ol>
</div>

{% details WA3 Problem 1（A–E）完整推导：两趟图像模糊与 `LINEBUFF` 专用硬件设计 %}
**A. 原始两趟代码的算术强度**
- 有效像素数 $W \times H = 1024 \times 1024$（边界 $+2$ 项对大尺寸 $1024$ 影响 $< 0.2\%$，以下同时给出渐近与精确值）。
- **浮点运算量**：
  - 水平模糊：每像素 3 次乘加（`+= ... * ...`）$= 6\text{ FLOPs}$；
  - 垂直模糊：每像素 3 次乘加 $= 6\text{ FLOPs}$；
  - 每输出像素总算力 $= \mathbf{12\text{ FLOPs}}$（注：若按 FMA 计为 1 次运算则为 $6\text{ ops}$）。
- **片外内存流量**（缓存仅容下若干行，远小于 4 MB 的 `tmp_buf`，因此 `tmp_buf` 必须写回片外并在第二趟重新读入）：
  - Pass 1：每像素读 `input` 1 次（4 B）+ 写 `tmp_buf` 1 次（4 B）$= 8\text{ B}$；
  - Pass 2：每像素读 `tmp_buf` 1 次（4 B）+ 写 `output` 1 次（4 B）$= 8\text{ B}$；
  - 合计每像素片外流量 $\approx \mathbf{16\text{ B}}$。
- **算术强度**：
  $$\text{AI}_{\text{orig}} = \frac{12\text{ FLOPs}}{16\text{ B}} = \mathbf{0.75\text{ FLOPs/byte}}$$
  （精确含 $+2$ 边界：$\frac{6 \cdot 1024 \cdot 1026 + 6 \cdot 1024^2}{4(1026^2 + 2 \cdot 1024 \cdot 1026 + 1024^2)} \approx 0.7495\text{ FLOPs/byte}$；若按 FMA=1 op 计则为 $6/16 = 0.375\text{ ops/B}$。）

**B. 1 TB/s 带宽、1 TFLOPS 峰值的处理器实际性能**
- 机器平衡点 $= \frac{1\text{ TFLOPS}}{1\text{ TB/s}} = 1.0\text{ FLOP/B}$。
- 因 $0.75 < 1.0$，程序**带宽受限**，实际峰值性能：
  $$P_{\text{orig}} = 0.75\text{ FLOP/B} \times 1\text{ TB/s} = \mathbf{0.75\text{ TFLOPS}}$$

**C. `LINEBUFF` 最小尺寸与双线程并发伪代码**
- **最小尺寸推导**：垂直模糊（Thread 2）计算 1 行输出需要同时访问 3 行完整水平模糊结果（行 `0, 1, 2`）。若 `line_buf` 仅分配 3 行，当它存满 3 行供 Thread 2 读取时，缓冲区已满，Thread 1 调用 `enq()` 会立刻阻塞，无法并发生产下一行！分配 **4 行**（`LINEBUFF<float> line_buf[4][WIDTH]`）后：
  - Thread 2 读取行 `0, 1, 2` 的同时，Thread 1 并发向第 4 行（行 `3`）写入下一行数据；
  - Thread 2 算完当前输出行后调用 `deqline()`（自动等待第 4 行写满即缓冲区 full，然后丢弃行 `0`、整体前移一行、`cur_row` 由 4 减为 3），紧接着双线程无缝进入下一轮并发！

```cpp
LINEBUFF<float> line_buf[4][WIDTH]; // 最小行数 = 3 + 1 = 4 行，每行 1024 列

// =================== Thread 1（水平模糊生产者）===================
void thread1_horizontal() {
    for (int j = 0; j < HEIGHT + 2; j++) {
        for (int i = 0; i < WIDTH; i++) {
            float tmp = 0.f;
            for (int ii = 0; ii < 3; ii++)
                tmp += input[j * (WIDTH + 2) + i + ii] * weights[ii];
            line_buf.enq(tmp); // 若已满 4 行则自动阻塞等待 Thread 2 调用 deqline()
        }
    }
}

// =================== Thread 2（垂直模糊消费者）===================
void thread2_vertical() {
    for (int j = 0; j < HEIGHT; j++) {
        line_buf.waitforrows(3); // 等待至少 3 行完整数据就绪（行 0, 1, 2）
        for (int i = 0; i < WIDTH; i++) {
            float tmp = 0.f;
            for (int jj = 0; jj < 3; jj++)
                tmp += line_buf.access(i, jj) * weights[jj];
            output[j * WIDTH + i] = tmp;
        }
        // 最后一行（j == HEIGHT - 1）后不再有新行入队，无需再等满 4 行 deqline！
        if (j < HEIGHT - 1) {
            line_buf.deqline(); // 等第 4 行写满后弹出最旧行，释放 1 行空间给 Thread 1
        }
    }
}
```
（细节点睛：加上 `if (j < HEIGHT - 1)` 防止最后一行 `j = HEIGHT - 1` 时因 Thread 1 早已结束不再填充第 4 行而导致 `deqline()` 永久死锁！）

**D. 片上 `LINEBUFF` 实现的新算术强度**
- 中间结果 `tmp_buf` 完全保留在片上 `LINEBUFF` 中，彻底消除其片外读（4 B）和片外写（4 B）！
- 片外流量仅剩：读 `input`（4 B）+ 写 `output`（4 B）$= \mathbf{8\text{ B/pixel}}$！
- 新算术强度：
  $$\text{AI}_{\text{new}} = \frac{12\text{ FLOPs}}{8\text{ B}} = \mathbf{1.5\text{ FLOPs/byte}}\text{（直接翻倍！）}$$

**E. 双核 1 TB/s、1 TFLOPS 处理器上的新峰值性能**
- 此时 $\text{AI}_{\text{new}} = 1.5 > 1.0$（机器平衡点），转为**计算受限**，达到处理器理论算力上限 **$\mathbf{1.0\text{ TFLOPS}}$**！
{% enddetails %}

{% details WA3 Problem 2（A–E）完整推导：双盒式卷积、2D 分块 Halo 重算与能耗权衡 %}
令 $F = \text{FILTER\_SIZE}$，$C = \text{CHUNK\_SIZE}$。

- **A（原版两趟卷积的算术强度，单位：数学运算/元素）**：
  - 每趟 `convolve` 对每个输出像素执行 $F^2$ 次乘加运算（题目指定 1 次乘加计为 1 次 math op），两趟共 **$2 F^2$ ops/pixel**。
  - 缓存可容纳 $F \times W$ 元素，每趟仅从主存读 1 次输入元素、写 1 次输出元素：Pass 1 读 `input`（1）写 `temp`（1），Pass 2 读 `temp`（1）写 `output`（1），共 **4 个元素/pixel**。
  - 算术强度 $= \frac{2 F^2}{4} = \mathbf{\frac{F^2}{2}\text{ ops/element}}$。
- **B（局部 `temp` 数组元素总数）**：
  - 要算出 $C \times C$ 的 `output` 块，每个方向上的 2D 卷积窗口需要向外延伸 $F - 1$ 个元素（左右各 $(F-1)/2$），故 `temp` 维度为 $(C + F - 1) \times (C + F - 1)$：
  $$\text{Elements in } \texttt{temp} = \mathbf{(C + F - 1)^2} = (\text{CHUNK\_SIZE} + \text{FILTER\_SIZE} - 1)^2$$
- **C（$C = 8, F = 5$ 时每输出像素的总运算量）**：
  - `temp` 块大小 $= (8 + 5 - 1)^2 = 12^2 = 144$ 个元素。
  - 计算这 144 个 `temp` 元素需 $12^2 \times 5^2 = 3600$ ops；计算 $8 \times 8 = 64$ 个 `output` 元素需 $8^2 \times 5^2 = 1600$ ops。
  - 分摊到 64 个输出像素上：
  $$\text{Ops/pixel} = \frac{(8 + 5 - 1)^2 \times 5^2 + 8^2 \times 5^2}{8^2} = \frac{12^2 \times 25 + 64 \times 25}{64} = (2.25 + 1) \times 25 = \mathbf{81.25\text{ ops/pixel}}$$
  （相比原版 $2 \times 5^2 = 50$ ops/pixel，因相邻块对 Halo 区域的冗余重算，算术总量增加了 **$62.5\%$**！）
- **D（若原版已为计算受限，该变换会加速还是减速？）**：
  - **会显著降低性能（Hurt performance）！** 因为原版已受算力瓶颈制约，减少片外访存无法带来任何收益，而分块引入的冗余重算把每像素计算量从 $50$ ops 增加到 $81.25$ ops，导致总执行时间反而变慢至原来的 $\frac{81.25}{50} = \mathbf{1.625\times}$！
- **E（为何在能耗受限场景仍有价值？）**：
  - 在现代半导体工艺中，一次片外 DRAM 访存的能耗（~数千 pJ）比一次片上 FP32 乘加运算（~数 pJ）高出 **2–3 个数量级**！2D 分块彻底消除了中间数组 `temp` 的片外读写（DRAM 流量减半），即使多付出 $62.5\%$ 的片上 ALU 算术能耗，整体系统能耗仍能大幅下降。
{% enddetails %}

{% details WA3 Problem 3（A–F）完整推导：AI 加速器 Softmax 算子融合与 `METAPIPE` 流水化 %}
![书面作业 3 Problem 3 官方原图：AI 加速器上 $N \times N$ 矩阵的 Softmax 指数与行求和（$\text{Exp}(S) \to S' \to \text{RowSum}(S')$）数据流图与初始加速器代码](/assets/images/written_s09.png)

核心规模（$N = 1000$）：矩阵 $A$ 共 $N^2 = 10^6$ 个 `float` $= \mathbf{4\text{ MB}}$；每行（1 Tile）$= 1000$ floats $= \mathbf{4\text{ KB}}$。芯片带宽 **10 MB/s**，峰值算力 **10 MFLOPS**。

- **A（`EXP` 循环的浮点算术强度）**：
  - 每行 Tile：读 $4N$ 字节 + 写 $4N$ 字节 $= 8N$ 字节；执行 $10N$ FLOPs。
  $$\text{AI}_{\text{EXP}} = \frac{10N}{4N + 4N} = \mathbf{1.25\text{ FLOPs/byte}}$$
- **B（原代码总执行时间，普通 `for` 循环无重叠）**：
  - Loop 1（`EXP`）：`LOAD`（$\frac{4\text{ MB}}{10\text{ MB/s}} = 0.4\text{ s}$）+ `EXP`（$\frac{10\text{ MFLOPs}}{10\text{ MFLOPS}} = 1.0\text{ s}$）+ `STORE`（$0.4\text{ s}$）$= \mathbf{1.8\text{ s}}$；
  - Loop 2（`row_sum`）：`LOAD`（$0.4\text{ s}$）+ `row_sum`（$\frac{1\text{ MFLOPs}}{10\text{ MFLOPS}} = 0.1\text{ s}$）$= \mathbf{0.5\text{ s}}$；
  - **总时间** $= 1.8 + 0.5 = \mathbf{2.3\text{ 秒}}$。
- **C（普通 `for` 循环算子融合改进代码）**：
  - 将两个循环融合，把 `EXP(a_tile)` 结果留在片上直接送入 `row_sum(out)`，彻底省去第二趟 `LOAD_TILE(A)`（注：因 `A` 声明为 `IO_REGION` 且 Softmax 后续除法需用到 $S' = \exp(S)$，保留 `STORE_TILE(A, i, out_tile)`）：
  ```cpp
  auto out_sum(N);
  for (int i = 0; i < N; i++) {
      auto a_tile     = LOAD_TILE(A, i, a_tile_shape); // 仅读一次 A
      auto out        = EXP(a_tile);                   // 10 FLOPs/elem
      auto out_tile   = BUFFER(out);
      out_sum[i]      = row_sum(out_tile);             // 片上直接行求和，1 FLOP/elem
      STORE_TILE(A, i, out_tile);                      // 写回 S' = exp(S) 至 A
  }
  auto sum_tile = BUFFER(out_sum);
  STORE_TILE(B, sum_tile);
  ```
- **D（C 问融合代码执行时间）**：
  - 保留 `STORE_TILE(A)`：`LOAD` ($0.4\text{ s}$) + `EXP` ($1.0\text{ s}$) + `row_sum` ($0.1\text{ s}$) + `STORE` ($0.4\text{ s}$) $= \mathbf{1.9\text{ 秒}}$（节省了 0.4 s；若仅要求输出 `B` 且不需写回 `A`，去掉 `STORE_TILE(A)` 则为 $0.4 + 1.0 + 0.1 = \mathbf{1.5\text{ 秒}}$）。
- **E（加入 `METAPIPE` 元流水线优化代码）**：
  ```cpp
  auto out_sum(N);
  METAPIPE(N, [&](int i) {
      auto a_tile     = LOAD_TILE(A, i, a_tile_shape);
      auto out        = EXP(a_tile);
      auto out_tile   = BUFFER(out);
      out_sum[i]      = row_sum(out_tile);
      STORE_TILE(A, i, out_tile);
  });
  auto sum_tile = BUFFER(out_sum);
  STORE_TILE(B, sum_tile);
  ```
- **F（`METAPIPE` 版本执行时间）**：
  - 核算单个 Tile（1 行，1000 元素 = 4 KB）的各阶段耗时：
    - `LOAD_TILE`：$4\text{ KB} / 10\text{ MB/s} = 0.4\text{ ms}$；
    - `STORE_TILE`：$4\text{ KB} / 10\text{ MB/s} = 0.4\text{ ms}$；
    - 共享内存端口总耗时 $= 0.4 + 0.4 = \mathbf{0.8\text{ ms/tile}}$；
    - 片上计算耗时（`EXP` + `row_sum`）$= 1.0 + 0.1 = \mathbf{1.1\text{ ms/tile}}$！
  - 稳态流水线瓶颈为计算阶段（$\max(0.8, 1.1) = \mathbf{1.1\text{ ms/tile}}$），访存（读+写 0.8 ms）完全被 1.1 ms 计算隐藏！
  - 1000 个 Tile 总耗时 $= 0.4\text{ ms（首 Tile Load）} + 1000 \times 1.1\text{ ms} + 0.4\text{ ms（末 Tile Store）} = \mathbf{1.1008\text{ 秒} \approx 1.1\text{ 秒}}$！（比原版 2.3 秒提速 **$2.09\times$**！）
{% enddetails %}

{% details WA3 Problem 5（A–C）完整推导：红黑网格求解器与 SambaNova 风格 `METAPIPE` %}
- **A（`simple_solve_red` 的算术强度）**：
  - 红点占网格总数的一半（$N^2 / 2$），每个红点执行 4 次加法 + 1 次乘法 $= \mathbf{5\text{ FLOPs}}$，全网格一轮共 $2.5 N^2\text{ FLOPs}$。
  - 若缓存可保留至少 3 行数据（使每个网格元素仅读一次）：需读入全部 $N^2$ 个元素（红点与黑点均作邻居，共 $4 N^2\text{ B}$），仅写回 $N^2 / 2$ 个红点（$2 N^2\text{ B}$），合计 $6 N^2\text{ B}$ $\implies \text{AI} = \frac{2.5 N^2}{6 N^2} = \mathbf{\frac{5}{12} \approx 0.417\text{ FLOPs/byte}}$。（注：若按无缓存每红点独立 5 读 1 写 = 24 B，则 $\text{AI} = \frac{5}{24} \approx 0.208\text{ FLOPs/B}$；若按 B 问全 Tile 写回 $8 N^2\text{ B}$ 则为 $\frac{2.5}{8} = 0.3125\text{ FLOPs/B}$。）
- **B（顺序 `LOOP`，10 个 Tile，$N = 1000, NN = 100$，BW = 4 MB/s，算力 = 1 MFLOPS）**：
  - 单 Tile 尺寸：$100 \times 1000 = 10^5$ 个 `float` $= \mathbf{0.4\text{ MB}}$，含 $5 \times 10^4$ 个红点（$5 \times 5 \times 10^4 = \mathbf{0.25\text{ MFLOPs}}$）。
  - 单 Tile 各阶段耗时：
    - `LOAD_TILE`：$\frac{0.4\text{ MB}}{4\text{ MB/s}} = \mathbf{0.1\text{ s}}$；
    - `STENCIL`（红点更新）：$\frac{0.25\text{ MFLOPs}}{1\text{ MFLOPS}} = \mathbf{0.25\text{ s}}$；
    - `STORE_TILE`：$\frac{0.4\text{ MB}}{4\text{ MB/s}} = \mathbf{0.1\text{ s}}$。
  - 顺序执行 10 个 Tile 总时间 $= 10 \times (0.1 + 0.25 + 0.1) = \mathbf{4.5\text{ 秒}}$。（注：若 `STENCIL` 按全部 $10^5$ 单元计 0.5 s，则单 Tile 0.7 s，共 7.0 s；按题目明确限定的红点更新为 **4.5 秒**。）
- **C（`METAPIPE` 流水执行 10 个 Tile）**：
  - 共享内存端口每 Tile 耗时 $= t_{\text{load}} + t_{\text{store}} = 0.1 + 0.1 = 0.2\text{ s} < t_{\text{stencil}} = \mathbf{0.25\text{ s}}$！
  - 瓶颈为 `STENCIL` 阶段（启动间隔 $0.25\text{ s/tile}$）。
  - 总耗时 $= t_{\text{load}}(\text{首 Tile}) + 10 \times t_{\text{stencil}} + t_{\text{store}}(\text{末 Tile}) = 0.1 + 10 \times 0.25 + 0.1 = \mathbf{2.7\text{ 秒}}$！
{% enddetails %}

{% details WA3 Practice Problem 1, 2, 5 完整解答（数据并行最大段长、异步乱序乒乓、异构狗仔相机） %}
- **Practice Problem 1（数据并行 `segment_sizes` 与 $O(\lg M)$ `largest_segment_size`）**：
  - **A（`segment_sizes`）**：
    1. 对 `flags` 做 `exclusive_scan(N, flags, seg_id)`，使每个段起始位置 `flags[i]==1` 处恰好对应其分段编号 `seg_id[i]`，且总段数 `*num_segs = seg_id[N-1] + flags[N-1]`！
    2. 批量启动 `N` 个实例：凡 `flags[id] == 1` 者，把起始下标 `id` 写入 `seg_starts[seg_id[id]] = id`（类似 Stream Compaction！）；并在末尾补一个哨兵 `seg_starts[*num_segs] = N`！
    3. 批量启动 `*num_segs` 个实例：`seg_sizes[id] = seg_starts[id + 1] - seg_starts[id]`，优雅统一地解决了最后一段边界问题！
    ```cpp
    void scatter_starts(int* flags, int* seg_id, int* seg_starts) {
        if (flags[id] == 1) seg_starts[seg_id[id]] = id;
    }
    void compute_diffs(int* seg_starts, int* seg_sizes) {
        seg_sizes[id] = seg_starts[id + 1] - seg_starts[id];
    }
    void segment_sizes(int N, int* flags, int* num_segs, int* seg_sizes) {
        int seg_id[N], seg_starts[N + 1];
        exclusive_scan(N, flags, seg_id);
        *num_segs = seg_id[N - 1] + flags[N - 1];
        scatter_starts<<<N>>>(flags, seg_id, seg_starts);
        seg_starts[*num_segs] = N; // 哨兵处理最后一段！
        compute_diffs<<<*num_segs>>>(seg_starts, seg_sizes);
    }
    ```
  - **B（$O(\lg(\text{num\_segs}))$ 并行树规约求最大值）**：
    ```cpp
    void max_step(int* arr, int stride) {
        arr[id] = max(arr[id], arr[id + stride]);
    }
    int largest_segment_size(int N, int* flags) {
        int num_segs, seg_sizes[N];
        segment_sizes(N, flags, &num_segs, seg_sizes);
        for (int stride = num_segs / 2; stride >= 1; stride /= 2) {
            max_step<<<stride>>>(seg_sizes, stride); // 每轮步长减半，共 lg(num_segs) 轮！
        }
        return seg_sizes[0];
    }
    ```
- **Practice Problem 2（异步乱序消息乒乓）**：
  - 关键设计点：(1) **批量先发出全部 `COUNT` 个 `asyncSend` / `asyncRecv`**，把所有消息同时送入高延迟网络以最大化并行度；(2) **支持乱序到达**：Thread B 轮询所有 `recvHandles`，任意一个完成就立刻触发对应的 `asyncSend` 回传（或者全部收齐后批量发回，流水逐个回传并行度更高！）；(3) **Thread A 乱序校验**：不能按索引 `inValues[i] == outValues[i]` 逐一比对！必须用**哈希集合（`std::unordered_set`）或排序后比对**验证收到的 `COUNT` 个唯一整数集合与发送集合完全一致，且确认所有初始发送句柄完成避免栈内存过早释放，最后打印 `"DONE"`！
  ```cpp
  void threadA() {
      int outValues[COUNT], inValues[COUNT];
      HANDLE sentHandles[COUNT], recvHandles[COUNT];
      for (int i = 0; i < COUNT; i++) {
          outValues[i] = randomInt();
          sentHandles[i] = asyncSend(&outValues[i]);
          recvHandles[i] = asyncRecv(&inValues[i]); // 立即提前挂起全部接收请求
      }
      // 等待全部发送和接收完成
      for (int i = 0; i < COUNT; i++) {
          while (!testSendDone(sentHandles[i])) {}
          while (!testRecvDone(recvHandles[i])) {}
      }
      // 乱序集合校验（排序比对或哈希表）
      std::sort(outValues, outValues + COUNT);
      std::sort(inValues, inValues + COUNT);
      for (int i = 0; i < COUNT; i++)
          if (outValues[i] != inValues[i]) return;
      printf("DONE\n");
  }

  void threadB() {
      int buf[COUNT];
      HANDLE recvHandles[COUNT], sendHandles[COUNT];
      bool forwarded[COUNT] = {false};
      for (int i = 0; i < COUNT; i++)
          recvHandles[i] = asyncRecv(&buf[i]); // 一次性发起全部异步接收

      int numForwarded = 0;
      while (numForwarded < COUNT) {
          for (int i = 0; i < COUNT; i++) {
              if (!forwarded[i] && testRecvDone(recvHandles[i])) {
                  sendHandles[i] = asyncSend(&buf[i]); // 随到随发回，最大化网络流水重叠！
                  forwarded[i] = true;
                  numForwarded++;
              }
          }
      }
      for (int i = 0; i < COUNT; i++)
          while (!testSendDone(sendHandles[i])) {} // 确保缓冲区安全释放
  }
  ```
- **Practice Problem 5（异构多核狗仔相机：C1 专用核 + C2 通用核）**：
  - **A（仅用 C2 核心）**：1 个 C2 做 `detect_face` 耗 **400 ms**，仅剩 $500 - 400 = \mathbf{100\text{ ms}}$ 完成 100 次 `match_face`（总工作 $100 \times 20 = 2000\text{ ms}$）。需 $\frac{2000\text{ ms}}{100\text{ ms}} = \mathbf{20\text{ 个 C2 核心}}$（资源总开销 = 20）。
  - **B（为何老板要求 $10\times$ 加速合理？）**：团队的 Amdahl 定律计算 $2400 / 400 = 6\times$ 隐含了一个错误假设——**“串行部分 `detect_face` 耗时 400 ms 不可压缩”**！如果引入专用的固定功能核 **C1**，串行部分 `detect_face` 将从 400 ms 直接压缩 $4\times$ 至 **100 ms**！此时新的 Amdahl 理论上限跃升至 $\frac{2400}{100} = \mathbf{24\times} \gg 10\times$，因此 $10\times$ 加速完全合理！
  - **C（C1 + C2 混合最小资源配置）**：
    - 使用 **1 个 C1** 执行 `detect_face`（耗 **100 ms**），剩余时间预算长达 $500 - 100 = \mathbf{400\text{ ms}}$！
    - 400 ms 内完成 2000 ms 的 `match_face` 工作仅需 $\frac{2000}{400} = \mathbf{5\text{ 个 C2 核心}}$！
    - 总资源开销 $= 1 + 5 = \mathbf{6}$ 单位资源（相比 A 问的 20 单位资源，**节省了 14 单位资源，面积缩减 $70\%$！**）。
  - **D（放宽延迟至 1500 ms 使能效翻倍）**：
    - 每 500 ms 到达 1 帧，延迟放宽到 1500 ms 允许我们在处理前**批量缓冲 2 帧（Batching 2 frames）**！
    - 对第 1 帧（$t=0$ 到达）和第 2 帧（$t=500\text{ ms}$ 到达）分别跑完 `detect_face` 后，**外层循环改为遍历 100 张数据库人脸，内层循环同时用当前加载进缓存的这 1 张（或 4 张）数据库人脸去匹配批内的 2 张视频人脸**！
    - 这样每 2 帧视频只需从主存加载 **1 遍** 100 张数据库人脸，数据库主存加载流量减半 $\implies$ **能效提升约 $2\times$**！
    - 验证延迟：帧 1 在 $t=0$ 到达，等帧 2 在 $t=500\text{ ms}$ 到达，帧 2 做 `detect_face`（100 ms → $t=600\text{ ms}$），5 个 C2 核并行跑 2 帧共 200 次 `match_face`（$4000 / 5 = 800\text{ ms}$ → $t = 1400\text{ ms} < 1500\text{ ms}$）！完全满足 1500 ms 延迟约束！
{% enddetails %}

---

## 书面作业 4（WA4）全题详解：缓存一致性（MSI）、LL/SC、内存模型与细粒度并发数据结构

<div class="callout" markdown="1">
<strong>WA4 核心工程铁律与考场避坑清单</strong>
<ol>
<li><strong>MSI 协议与 <code>CAS</code> 隐式写语义</strong>：在写失效一致性协议下，<strong>无论 <code>CAS</code> 比较成功还是失败，硬件都将其视为一次写操作（<code>PrWr</code>）</strong>，触发 <code>BusRdX</code> 抢占 <code>M</code> 状态并失效其他所有核的副本。因此在高争用下必须先做只读检测（TTAS / Test-before-CAS）；而在极低争用下，直接 <code>CAS</code>（TAS）反而少了一次从 <code>I→S→M</code> 的两跳总线升级。</li>
<li><strong>弱内存一致性（Relaxed Ordering）破局三步法</strong>：看到允许 <code>W→W</code> 和 <code>R→W</code> 重排的题目，立即写出两线程的底层 <code>Load/Store</code> 序列，检查：(a) 写者是否把临界区内的 <code>STORE x</code> 重排到了 <code>STORE l = 0</code>（释放锁）之后；(b) 读者是否把临界区内的 <code>LOAD x</code> 提前重排到了 <code>CAS(&amp;l, 0, 1)</code>（获取锁）之前。二者之一就会彻底击穿互斥语义！</li>
<li><strong>消除死锁与悬空指针的黄金准则</strong>：
  <ul>
  <li><strong>多把锁同时持有</strong>（图邻居、哈希双桶、相邻像素）：必须确立<strong>严格全局加锁全序（Global Lock Ordering）</strong>，且显式处理<strong>同一把锁重复加锁（自死锁，如 <code>idx1 == idx2</code>）</strong>；</li>
  <li><strong>链式遍历（Hand-over-Hand）</strong>：只能单向推进；绝对禁止先解锁当前节点/边再锁下一节点/边（否则会产生悬空指针 / 节点丢失）。</li>
  </ul>
</li>
</ol>
</div>

{% details WA4 Problem 1 完整推导：MSI 缓存一致性状态追踪表（9 行逐行解析） %}
每行依据 MSI 状态机（见下方 Problem 2B 原图）精确推导：

| # | 操作 | 触发总线事务与远端动作 | P0 X 状态 | P1 X 状态 | P0 Y 状态 | P1 Y 状态 |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | `P0 LOAD X` | P0 `I→S` (`BusRd`) | `S [MISS]` | `I` | `I` | `I` |
| 2 | `P0 LOAD Y` | P0 `I→S` (`BusRd`) | `S` | `I` | `S [MISS]` | `I` |
| 3 | `P1 LOAD Y` | P1 `I→S` (`BusRd`) | `S` | `I` | `S` | `S [MISS]` |
| 4 | `P1 LOAD Y` | P1 命中 `S→S`（无总线事务） | `S` | `I` | `S` | **`S [HIT]`** |
| 5 | `P1 STORE Y` | P1 `S→M` (`BusRdX`)，P0 嗅探 `BusRdX` 失效 `S→I` | `S` | `I` | **`I`** | **`M [MISS]`** |
| 6 | `P0 STORE Y` | P0 `I→M` (`BusRdX`)，P1 嗅探 `BusRdX` 触发 `BusWB` 并 `M→I` | `S` | `I` | **`M [MISS]`** | **`I`** |
| 7 | `P0 LOAD X` | P0 命中 `S→S`（无总线事务） | **`S [HIT]`** | `I` | `M` | `I` |
| 8 | `P1 STORE X` | P1 `I→M` (`BusRdX`)，P0 嗅探 `BusRdX` 失效 `S→I` | **`I`** | **`M [MISS]`** | `M` | `I` |
| 9 | `P0 LOAD X` | P0 `I→S` (`BusRd`)，P1 嗅探 `BusRd` 触发 `BusWB` 并 `M→S` | **`S [MISS]`** | **`S`** | `M` | `I` |

（注意第 5 行：`S → M` 在 MSI 协议中是一次写权限未命中 / Upgrade Miss，必须发出 `BusRdX` 使其他核的 `S` 副本失效。）
{% enddetails %}

{% details WA4 Problem 2（A–B）完整推导：LL-SC 读写锁 vs MSI 协议 & 三处理器总线追踪表 %}
![书面作业 4 Problem 2B 官方原图：三处理器并发执行 read_unlock（LL/SC）的 MSI 总线事务追踪表与 MSI 协议状态机图](/assets/images/written_s04.png)

**A. 读写锁 vs 写失效缓存一致性协议（MSI）的本质区别及两大难点**
- **本质区别（被动等待 vs 主动驱逐失效）**：
  - 在软件**读写锁**中，写者必须**被动阻塞等待**（`while (l->num_readers > 0);`）直到所有现有读者**主动调用 `read_unlock` 释放读锁**后才能获得写权限；
  - 在**基于失效的缓存一致性协议（MSI）**中，写者通过广播 `BusRdX` **主动强制失效（抢占驱逐）**所有其他核上的共享读副本（`S → I`），无需等待读者主动“释放”缓存行，且协议无需显式记录当前读者数量。
- **为何难以用读写锁风格实现硬件缓存一致性（任选两条核心理由）**：
  1. **硬件无法得知“读者何时完成读取”**：普通 CPU `LOAD` 指令没有配对的 `unlock_read` 指令，硬件不知道核心上的程序是否还会继续读该缓存行，若写者被动等待读者主动释放，写者可能**无限期饥饿甚至死锁**；
  2. **巨大的硬件元数据与序列化开销**：每个 64 B 缓存行都需要额外维护全局 `num_readers` 计数器和 `is_write_locked` 标志，每次读缓存都要修改全局计数（把原本纯本地命中的 `PrRd` 变成了高争用的全局原子写），彻底摧毁读共享的可扩展性；
  3. **多缓存行交错访问极易死锁**：若同时持有多条缓存行的读锁又申请写锁，硬件级循环等待会直接锁死整个处理器。

**B. 三处理器并发 `read_unlock`（LL/SC）完整总线追踪表**

核心机制：
- `LL` 对应读操作（`PrRd`），同时在本地建立地址监视链接（Link Register）；多个核心同时执行 `BusRd` 是兼容的，可同周期完成。
- `SC` 对应条件写操作（`PrWr`），在 `S` 状态下申请 `BusRdX`；多个核心同时申请 `BusRdX` 会发生总线冲突，**编号最小的核心胜出**，将其 `BusRdX` 放到总线上并成功转入 `M`；其余落败核心嗅探到该 `BusRdX` 后缓存行失效（`S → I`），本地 LL 链接被打断，其 `SC` 返回 `false`（必须重跑循环再次执行 `LL`）。

| P0 | P1 | P2 | Bus transactions（总线事务） | Cache States（缓存状态） | Data comes from（数据来源） |
| :-: | :-: | :-: | :--- | :--- | :--- |
| `LL` | `LL` | `LL` | `P0:BusRd, P1:BusRd, P2:BusRd` | `P0:S, P1:S, P2:S` | Memory |
| `SC` | `SC` | `SC` | **`P0:BusRdX`**（冲突，P0 编号最小胜出；P1/P2 的 SC 失败） | **`P0:M, P1:I, P2:I`** | **P0 Cache**（无数据传输，仅权限升级 `S→M`） |
| | `LL` | `LL` | **`P1:BusRd, P2:BusRd, P0:BusWB`**（P0 嗅探 `BusRd` 回写脏行） | **`P0:S, P1:S, P2:S`** | **P0 Cache**（通过 `BusWB` 供给） |
| | `SC` | `SC` | **`P1:BusRdX`**（冲突，P1 胜出；P2 的 SC 失败，P0/P2 失效） | **`P0:I, P1:M, P2:I`** | **P1 Cache**（仅权限升级 `S→M`） |
| | | `LL` | **`P2:BusRd, P1:BusWB`**（P1 嗅探 `BusRd` 回写脏行） | **`P0:I, P1:S, P2:S`** | **P1 Cache**（通过 `BusWB` 供给） |
| | | `SC` | **`P2:BusRdX`**（P2 升级成功，P1 失效） | **`P0:I, P1:I, P2:M`** | **P2 Cache**（仅权限升级 `S→M`） |
{% enddetails %}

{% details WA4 Problem 3（A–B）完整推导：MSI 下的 CAS 锁所有权分离 & 弱内存序破坏互斥 %}
**A. 为何持锁线程所在核心未必持有锁缓存行的 `M` 状态？**
- 当核心 A 上的线程通过 `CAS(lock, 0, 1)` 成功获取锁（将 `*lock` 从 0 改为 1）时，核心 A 的缓存行处于 **`M` 状态**，随后线程进入临界区执行用户代码（不再访问 `lock`）。
- 与此同时，其他核心（如核心 B、核心 C）上的等待线程仍在自旋循环中反复调用 `CAS(lock, 0, 1)`！
- **关键点**：从 MSI 一致性协议的角度看，**每一次 `CAS`（哪怕比较失败、写回原值 `1`）都是一次写操作（`PrWr`）**！核心 B 执行失败的 `CAS` 时会向总线发出 **`BusRdX`**，强迫核心 A 将锁缓存行回写（`BusWB`）并**失效（`M → I`）**，而核心 B 接管该缓存行的 **`M` 状态**！
- 因此，锁的逻辑持有者仍是核心 A 上的线程，但锁缓存行的硬件 `M` 状态已被正在自旋失败的等待核心抢走（并在所有自旋核心之间疯狂乒乓跳转）！

**B. 放松 `Write-After-Write` 与 `Read-After-Write` 后，为何线程 2 进入临界区可能读到 `x == 0`？**
两个机制（任一单独发生或共同发生）均可导致线程 2 看到 `x == 0`：
1. **线程 1 的 `W → W` 重排（写释放锁越过写共享数据）**：
   - 线程 1 临界区末尾的两条写操作为：`STORE x = 1`（写 1）随后 `STORE l = 0`（写 2，即 `unlock`）。
   - 由于系统放松了**写后写（W→W）**内存序，`STORE l = 0` 可以比 `STORE x = 1` **更早对其他处理器全局可见**！
   - 线程 2 看到 `l == 0`，立即通过 `CAS(&l, 0, 1)` 成功拿到锁进入临界区并执行 `LOAD x`，此时线程 1 的 `STORE x = 1` 尚未刷新出写缓冲区（Store Buffer）或尚未完成对线程 2 的失效，于是线程 2 读到旧值 **`x == 0`**！
2. **线程 2 的 `R → W` 重排（读共享数据越过获取锁的写操作）**：
   - 线程 2 依次执行：`CAS(&l, 0, 1)`（在一致性协议中为 **Write** 操作）随后 `LOAD x`（**Read** 操作）。
   - 由于系统放松了**写后读（R→W，即后方的 Read 可重排到前方的 Write 之前执行）**，线程 2 可以**提前投机执行 `LOAD x`**（在线程 1 完成 `x = 1` 甚至释放锁之前就读入了 `x == 0`），然后再执行 `CAS(&l, 0, 1)` 成功获取锁，导致线程 2 在临界区内使用的是早已读入的陈旧值 **`x == 0`**！
- **工程启示**：这正是锁的 `lock()` 必须包含 **Acquire 内存屏障**、`unlock()` 必须包含 **Release 内存屏障**的根本原因！
{% enddetails %}

{% details WA4 Problem 4（A–D）完整推导：无锁双向链表交错破坏、交替锁死锁与非回退 `trylock` 修复 %}
初始链表：`0 <-> 10 <-> 25 <-> 30 <-> 75`。

**A. `insert_head(8)` 与 `insert_tail(27)`（无锁）：是否对所有交错都正确？**
- **正确（Yes）！**
- 证明：线程 1 将 `8` 插入在 `0` 与 `10` 之间，仅修改 `0->next` 与 `10->prev`；线程 2 将 `27` 插入在 `25` 与 `30` 之间，仅修改 `25->next` 与 `30->prev`。
  - 线程 1 的遍历路径仅涉及 `0 -> 10`，根本不会触及 `25` 和 `30`；
  - 线程 2 的遍历路径仅涉及 `75 -> 30 -> 25`，根本不会触及 `0` 和 `10`！
  - 两个线程读写的节点集合**完全不相交**，因此无论指令如何交错，结果永远正确。

**B. `insert_head(27)` 与 `insert_tail(26)`（无锁）：是否对所有交错都正确？**
- **错误（No）！** 两线程同时试图在**同一个区间 `(25, 30)`** 内插入新节点，存在严重数据竞争！
- **一种典型错误交错**：
  1. T1（插 `27`）定位到 `cur = 25, cur->next = 30`，执行 `27->next = 30; 27->prev = 25;`；
  2. T2（插 `26`）从尾部定位到 `cur = 30, cur->prev = 25`，完整执行完插入：`26->prev = 25; 26->next = 30; 25->next = 26; 30->prev = 26;`（此时链表为 `25 <-> 26 <-> 30`）；
  3. T1 恢复执行最后两行：`30->prev = 27; 25->next = 27;`！
- **破坏后的链表结构（节点 `26` 彻底丢失 / 悬空）**：
  - 正向：`0 -> 10 -> 25 -> 27 -> 30 -> 75`（`26` 被覆写丢弃！）；
  - 或者若 T1/T2 交替覆写 `25->next` 与 `30->prev`，甚至出现**前后指针不一致的分裂链表**：正向 `25 -> 27 -> 30`，但反向 `30 -> 26 -> 25`！

**C. 1-2-1 交替持锁（Hand-over-Hand）在 `insert_head(27)` 与 `insert_tail(26)` 时的问题**
- **发生经典死锁（Deadlock）！**
- **死锁持锁状态**：
  - 线程 1（从头向右推进）已经持有节点 **`25` 的锁**，并阻塞等待获取节点 **`30` 的锁**；
  - 线程 2（从尾向左推进）已经持有节点 **`30` 的锁**，并阻塞等待获取节点 **`25` 的锁**！
  - 二者形成**循环等待（Circular Wait）**，永久卡死。

**D. 使用 `trylock` 解决死锁的 `insert_head`（无需回退重头遍历）**
- **核心思路**：正向遍历推进时，线程 1 持有 `cur` 的锁，尝试用 `trylock(cur->next)` 获取下一节点的锁：
  - 若 `trylock` **成功**：按常规检查是否应在 `cur` 与 `next` 之间插入（若满足则插入并释放两把锁返回；否则释放 `cur` 的锁，步进 `cur = next` 继续）；
  - 若 `trylock` **失败**（说明 `insert_tail` 迎面撞上了！）：**立即释放 `cur` 的锁**以打破循环等待！但**保留当前局部指针 `cur`**（不回到 `head`！因为题设**没有删除操作**，节点 `cur` 永不消失，且由于 `cur->value < value`，正确插入位置一定仍在 `cur` 之后！）；
  - 随后重新调用 `lock(cur)`（等待对方安全通过 `cur` 后），**重新读取 `cur->next`**（因为未持锁期间对方可能在 `cur` 后面插入了新节点，比如插了 `26`！），再继续从 `cur` 向后检查与推进！

```cpp
void insert_head(Node* head, int value) {
    Node* n = new Node;
    n->value = value;
    Node* cur = head;
    lock(&cur->lock);
    while (true) {
        Node* next = cur->next; // 每次必须重新读取 cur->next（可能已被 T2 更新）
        if (!trylock(&next->lock)) {
            unlock(&cur->lock); // 释放 cur 打破死锁，不回退到 head！
            // （可选：短暂停顿后）重新锁住同一个 cur（无删除，cur 永远有效且 cur->value < value）
            lock(&cur->lock);
            continue;
        }
        // 现同时持有 cur 与 next 两把锁
        if (value <= next->value) {
            n->next = next;
            n->prev = cur;
            next->prev = n;
            cur->next = n;
            unlock(&next->lock);
            unlock(&cur->lock);
            return;
        } else {
            unlock(&cur->lock);
            cur = next; // 保持持有 next 的锁，继续前进
        }
    }
}
```
{% enddetails %}

{% details WA4 Practice Problem 1–6 完整解答（MSI 续表、伪共享精确周期、Bad Bunny/Kayvon 投票、ISPC MSI、无活锁链表） %}
- **Practice Problem 1（MSI 状态表后 5 行）**：
  - Row 5 (`P1 LOAD Y`): `I`, `M`, `I`, **`M [HIT]`**
  - Row 6 (`P1 STORE Y`): `I`, `M`, `I`, **`M [HIT]`**
  - Row 7 (`P1 LOAD Y`): `I`, `M`, `I`, **`M [HIT]`**
  - Row 8 (`P0 STORE X`): **`M [MISS]`** (`BusRdX` 触发 P1 `BusWB` + `M→I`), **`I`**, `I`, `M`
  - Row 9 (`P0 STORE Y`): `M`, `I`, **`M [MISS]`** (`BusRdX` 触发 P1 `BusWB` + `M→I`), **`I`**
- **Practice Problem 2（Angry Students 伪共享）**：
  - **A**：`Student` 结构体大小 8 字节，一条 64 字节缓存行打包了 **8 个连续学生的 `position` 与 `angriness`**！线程 0 写 `position`、线程 1 写 `angriness` 频繁命中同一条 64 B 缓存行，触发严重的**伪共享（False Sharing）**与 MSI 缓存行来回失效回写（Ping-Pong）。
  - **B（两种低内存开销修复方案）**：
    1. **AoS 转 SoA（Structure of Arrays）**：拆成两个独立数组 `float positions[N]; float angriness[N];`（零额外内存开销，彻底隔离两线程写的缓存行）；
    2. **按学生索引分块划分线程（Blocked by `i`）**：Thread 0 更新 `students[0 .. N/2 - 1]` 的 `position` 和 `angriness`，Thread 1 更新 `students[N/2 .. N - 1]` 的 `position` 和 `angriness`（且缓存局部性更好！）。
- **Practice Problem 3（Bad Bunny & Olivia 粉丝投票 + Prof. Kayvon 幻灯片投票）**：
  - **A**：**Olivia 是正确的！** 当 `NUM_SONGS = 8` 时，`partial_counts[0][0..7]` 仅占 $8 \times 4 = \mathbf{32\text{ 字节}}$，因此 `partial_counts[0]` 与 `partial_counts[1]` **挤在完全同一条 64 字节缓存行内**！双核在 $10^7$ 次投票循环中对同一条缓存行产生极端**伪共享**！将 `NUM_SONGS` 改为 **16** 后，`partial_counts[0][0..15]` 恰好占满整整 **64 字节**，`partial_counts[1]` 自动对齐到**下一条独立的 64 字节缓存行**，伪共享彻底消失，立刻获得近 $2\times$ 线性加速！
  - **B（Prof. Kayvon：`NUM_SLIDES = 2000`，`N = 5000`）**：
    - 诊断：当 `NUM_SLIDES = 2000`、`N = 5000` 时，每个线程统计阶段仅跑 $2500$ 次循环，而 `barrier()` 之后由 Thread 0 **独自串行**归约 `2000` 个桶（占总工作量近一半！），受 Amdahl 定律串行段拖累无法扩展！
    - 修复：**把 `barrier()` 之后的归约循环也平分给两个线程并行执行**（Thread 0 汇总 `0 .. NUM_SLIDES/2 - 1`，Thread 1 汇总 `NUM_SLIDES/2 .. NUM_SLIDES - 1`；确保 `NUM_SLIDES/2` 为 16 的倍数以免 `counts` 边界伪共享）：
    ```cpp
    // Thread 0:
    for (int i = 0; i < N / 2; i++)
        if (votes[i] < NUM_SLIDES) partial_counts[0][votes[i]]++;
    barrier();
    for (int i = 0; i < NUM_SLIDES / 2; i++)
        counts[i] = partial_counts[0][i] + partial_counts[1][i];

    // Thread 1:
    for (int i = N / 2; i < N; i++)
        if (votes[i] < NUM_SLIDES) partial_counts[1][votes[i]]++;
    barrier();
    for (int i = NUM_SLIDES / 2; i < NUM_SLIDES; i++)
        counts[i] = partial_counts[0][i] + partial_counts[1][i];
    ```
- **Practice Problem 4（`(*counter)++` 在 4 B vs 8 B 缓存行下的 MSI 精确周期核算）**：
  - **A（4 B 缓存行——无伪共享）**：`counter[0]` 与 `counter[1]` 位于不同缓存行。
    - Iter 0：`PrRd` (`I→S`, `BusRd`, $1+10=11$ cyc) + `PrWr` (`S→M`, `BusRdX`, $1+10=11$ cyc) $= 22$ cyc；
    - Iter $1 \dots \text{NUM\_ITERS}-1$：`PrRd` (`M→M`, 1 cyc) + `PrWr` (`M→M`, 1 cyc) $= 2$ cyc/轮；
    - 单线程总周期 $= 22 + 2(\text{NUM\_ITERS} - 1) = \mathbf{2 \cdot \text{NUM\_ITERS} + 20}$ 周期！
    - 转换次数（单核）：`I→S`: 1 次，`S→M`: 1 次，`M→M (PrRd)`: $\text{NUM\_ITERS}-1$ 次，`M→M (PrWr)`: $\text{NUM\_ITERS}-1$ 次。
  - **B（8 B 缓存行——每轮伪共享！）**：`counter[0]` 与 `counter[1]` 共享同一 8 B 缓存行，两核交替执行！
    - Core 0 Iter 0：`I→S` (11 cyc) + `S→M` (11 cyc) $= 22$ cyc；
    - Core 1 Iter 0：Core 0 处于 `M`！Core 1 `PrRd` (`I→S`, `BusRd` + 远端 `BusWB`, $1+10+10=21$ cyc) + `PrWr` (`S→M`, `BusRdX` 使 Core 0 `S→I`, $1+10=11$ cyc) $= \mathbf{32\text{ cyc}}$；
    - 此后两核每一轮均面对“对方在 `M`、自己在 `I`”，每轮耗 **32 周期**！
    - Core 0 总周期 $= 22 + 32(\text{NUM\_ITERS} - 1) = \mathbf{32 \cdot \text{NUM\_ITERS} - 10}$；Core 1 总周期 $= \mathbf{32 \cdot \text{NUM\_ITERS}}$（比 4 B 缓存行慢了整整 **$16\times$**！）。
    - 转换次数（以先执行的 Core 0 为例）：`I→S`: `NUM_ITERS`（1 次无 WB，其余触发远端 WB），`S→M`: `NUM_ITERS`，被动 `M→S (BusRd/BusWB)`: `NUM_ITERS`，被动 `S→I (BusRdX)`: `NUM_ITERS`。
- **Practice Problem 5（ISPC `ispc_sinx` 在 4 核 MSI 32 B 缓存行下的周期）**：
  - **A**：单个 ISPC Gang 的所有程序实例都在**同一个硬件核心的同一线程中以 SIMD 指令并行执行**，共享同一个私有 L1 缓存，不涉及跨核私有缓存通信，因此缓存一致性协议几乎不介入。
  - **B（4 核交错写入 `result[0..31]`，每条 32 B 缓存行装 8 个 `float`，共 4 条缓存行）**：
    - 每条缓存行被按顺序写入 8 次（`P0, P1, P2, P3, P0, P1, P2, P3`）：
      - 第 1 次写（`P0`）：`I→M`（`BusRdX`，无远端脏行）$= 11$ 周期；
      - 第 2–8 次写（共 7 次）：前一个核心持有 `M`！每次引发 `I→M` (`BusRdX`) + 远端 `M→I` (`BusWB`) $= 21$ 周期；
      - 每条缓存行耗时 $= 11 + 7 \times 21 = 158$ 周期；4 条缓存行共 $4 \times 158 = \mathbf{632\text{ 周期}}$！
    - 总转换次数：`I→M` 共 **32 次**（4 次无回写、28 次伴随远端回写），`M→I` 共 **28 次**。
  - **C（4 核分块写入：每核独占 1 条 32 B 缓存行，零伪共享！）**：
    - 每核第 1 次写 `I→M`（11 周期），后 7 次写全部本地命中 `M→M`（各 1 周期）！
    - 转换总次数（全部 4 核）：`I→M` **4 次**，`M→M` **28 次**（`M→I` **0 次**！）。
    - 周期数：4 核累计总工作周期 $= 4 \times (11 + 7) = \mathbf{72\text{ core-cycles}}$；若考虑总线事务串行化而本地命中并行，壁钟时间仅 **$4 \times 10\text{（4 次串行 BusRdX）} + 1 + 7 = \mathbf{48\text{ 周期}}$**（相较 632 周期提速 **$13\times$ 以上**！）。
- **Practice Problem 6（并发链表 Test 3 死锁与无活锁 `trylock` 修复）**：
  - **A**：Test 1 与 Test 2 中两个操作都从表头同向推进（单调锁序，无环），绝不死锁；**Test 3** 中 `insert_head(13)` 从左向右获取锁，而 `insert_tail(4)` 从右向左获取锁，二者在链表中部迎面相遇时各持一节点锁并互等对方节点的锁，导致**死锁（永久挂起，无法终止）**。
  - **B（避免活锁的修复方案）**：**不对称退让策略（Asymmetric Backoff）**——仅要求**反向操作 `insert_tail`** 使用 `trylock`（失败即释放当前节点锁并重试），而**所有正向操作（`insert_head` / `delete_head`）始终使用阻塞 `lock()` 永不退让**！因为正向线程拥有绝对优先权、必能不断向前推进直至完成释放锁，故绝不会出现双方互相无限退让的活锁（仅可能出现 `insert_tail` 饥饿，符合题目允许饥饿的要求）。
{% enddetails %}

{% details WA4 Practice Problem 7–11 完整解答（`atomicMin`、Taylor Swift Eras Tour、Harry Kane 点球、图与哈希表锁） %}
- **Practice Problem 7（`atomicMin2` vs `atomicMin1` 在递减 vs 递增数组上的性能对比）**：
  - **在第二种初始化 `values[i] = i`（单调递增）下，`atomicMin2` 的相对优势压倒性地更大！**
  - 原因分析：
    - 在递增数组 `values[i] = i` 中，极小值 `0` 在最初几个迭代就被写入 `globalMin`！此后**几乎 100% 的迭代都满足 `values[i] >= globalMin`（即 `new_val == old`）**！
    - `atomicMin2` 仅做只读检查 `if (new_val == old) return old;`，所有核心的 `globalMin` 缓存行永久稳定在 **`S`（Shared）状态**，全部本地只读命中、**零总线事务、零失效**！
    - `atomicMin1` 却盲目地对每一个元素都调用 `atomicCAS`（写操作！），不断发出 `BusRdX` 引发全核缓存行失效风暴与剧烈总线争用！
    - 而在递减数组 `VERY_LARGE - i` 中，`values[i]` 持续变小，频繁真正触发最小值更新，两者的 `CAS` 次数接近，优势小得多。
- **Practice Problem 8（Taylor Swift Eras Tour 四问）**：
  - **A**：**No（不会死锁）！** 每个线程每次最多只持有 **1 把像素锁**（锁住单个 `(xcur, ycur)`，加 0.1，立即解锁），不存在“持有并等待（Hold and Wait）”多把锁的条件，不可能死锁。
  - **B（极低争用下为何 `LOCK_A` TAS 优于 `LOCK_B` TTAS？）**：图像有数百万像素而只有 4 条随机线段，任意两线程撞上同一像素的概率微乎其微（**几乎零锁争用**）！在无争用且缓存行初始为 `I` 的情况下：
    - `LOCK_A` 直接发起 `CAS`（`PrWr`），仅需 **1 次总线事务**（`I → M`，一次 `BusRdX`）即拿到锁；
    - `LOCK_B` 先执行只读循环 `while (*lk != 0);`（`PrRd`），先发一次 `BusRd` 把行拉到 `S`，紧接着再执行 `CAS`（`PrWr`）发第二次总线事务 `BusRdX` 升级为 `M`！在无争用负载下多付出了整整 **1 次额外总线事务与读操作**！
  - **C**：**Yes（会死锁）！** 线段端点随机（不保证 `xstart <= xend` 或 `ystart <= yend`），线程 1 可能正从像素 $A$ 走向相邻像素 $B$（先锁 $A$ 再锁 $B$），而线程 2 恰好从 $B$ 走向 $A$（先锁 $B$ 再锁 $A$），形成循环等待死锁！
    - **修复（全局像素锁序）**：将二维坐标映射为一维线性编号 `id(x, y) = y * WIDTH + x`，每次总是先锁编号较小的像素锁、再锁编号较大的像素锁（且 `xcur,ycur` 与 `xnext,ynext` 不同，无自死锁）：
    ```cpp
    int id1 = ycur * WIDTH + xcur, id2 = ynext * WIDTH + xnext;
    Lock *first  = (id1 < id2) ? &pixelLocks[xcur][ycur] : &pixelLocks[xnext][ynext];
    Lock *second = (id1 < id2) ? &pixelLocks[xnext][ynext] : &pixelLocks[xcur][ycur];
    LOCK(first); LOCK(second);
    // ... 更新 pixels[xcur][ycur] ...
    UNLOCK(second); UNLOCK(first);
    ```
  - **D（单 `atomic { ... }` 事务块）**：为了**最大化并发度**，事务块应只包裹对两个共享像素的读-改-写最小临界区（绝不可包住整个 `while` 循环或 `nextPixel` 计算）：
    ```cpp
    atomic {
        if (fabs(pixels[xcur][ycur] - pixels[xnext][ynext]) < 0.5)
            pixels[xcur][ycur] -= 0.1f;
        else
            pixels[xcur][ycur] += 0.1f;
    }
    ```
- **Practice Problem 9（Harry Kane 点球模拟五问）**：
  - **A**：若无 `barrier()`，线程 0 可能在其他线程尚未跑完 100 万次模拟之前就提前打印 `lowest_so_far`，输出不完整的错误结果。
  - **B（每次模拟 > 1 秒）**：**能获得近乎完美的线性加速！** 计算耗时（>1 s）比一次 `atomicCAS`（几十 ns）大 7–8 个数量级，锁/缓存一致性开销占比趋近于 0。（仍可进一步优化为每线程先记录局部变量 `local_min`，循环全部结束后再统一更新全局 `lowest_so_far`。）
  - **C（每次模拟仅几条指令）**：**不能！加速比极差（甚至慢于单线程）！** 所有核心每隔几纳秒就疯狂调用 `atomicCAS(&lowest_so_far, ...)`，产生灾难性总线写失效争用。
    - **优化**：每个线程用局部私有变量 `local_min` 跑完整个 `for` 循环，最后只做 **1 次** 全局 `atomicCAS` 规约（彻底消除循环内全部通信）：
    ```cpp
    int local_min = INT_MAX;
    for (int i = 0; i < 1000000; i++) {
        simulate_random_kick(&ball_height);
        if (ball_height < local_min) local_min = ball_height;
    }
    // 退出循环后仅全局同步一次（且先做只读判断！）
    while (local_min < lowest_so_far) {
        int old = lowest_so_far;
        if (local_min >= old) break;
        if (atomicCAS(&lowest_so_far, old, local_min) == old) break;
    }
    ```
  - **D（保存 `lowest_vid` 的正确性 Bug）**：更新 `lowest_so_far` 与写入 `lowest_vid` **不是原子的**！例如：T1 发现新低 50 cm 并 CAS 更新 `lowest_so_far = 50`，在执行 `lowest_vid = vid1` 前被抢占；T2 发现更低 30 cm，CAS 更新 `lowest_so_far = 30` 并完成 `lowest_vid = vid2`；随后 T1 恢复执行 `lowest_vid = vid1`，把更优的 `vid2` 覆盖掉（或者两线程同时写 `Video` 结构体导致视频数据撕裂损坏）！
  - **E（普通锁最小化临界区方案）**：模拟放在锁外；先在锁外快速无锁只读过滤 `if (ball_height < lowest_so_far)`（或更优：线程内维护局部最优，只在循环末尾加锁一次；若限定仅重写 `for` 循环体，则使用 **Double-Checked Locking** 模式最小化进临界区频率与时长）：
    ```cpp
    simulate_random_kick(&ball_height, &vid);
    if (ball_height < lowest_so_far) {      // 无锁快速过滤，绝大多数迭代不进临界区
        lock(&my_lock);
        if (ball_height < lowest_so_far) {  // 进锁后二次确认！
            lowest_so_far = ball_height;
            lowest_vid = vid;
        }
        unlock(&my_lock);
    }
    ```
- **Practice Problem 10（Graph A 与 Graph B 并行 `update(0)` 与 `update(1)` 死锁分析）**：
  - **Graph A**：`update(0)` 加锁顺序为 **`0 -> 3 -> 4 -> 2 -> 1`**；`update(1)` 加锁顺序为 **`1 -> 0 -> 2 -> 3 -> 4`**。**会发生死锁！** 例如：T0 先锁住 `0`，T1 先锁住 `1`；随后 T1 试图锁 `0` 阻塞，而 T0 顺次锁住 `3, 4, 2` 后试图锁 `1` 阻塞，形成 `0 <-> 1` 循环等待！
  - **Graph B**：`update(0)` 加锁顺序为 **`0 -> 1 -> 4`**；`update(1)` 加锁顺序为 **`1 -> 0 -> 2`**。**同样会发生死锁！** T0 锁住 `0` 等 `1`，T1 锁住 `1` 等 `0`，直接循环等待！（两张图只要把每个节点要锁的集合 `{id} U neighbor_ids` 按**节点编号升序排列**再依次加锁即可彻底消除死锁。）
- **Practice Problem 11（三锁死锁与高并发双字符串哈希表插入）**：
  - **A**：T0 锁序 `l1 → l2 → l3`，T1 锁序 `l3 → l2 → l1`，极易发生循环等待死锁（如 T0 持 `l1`、T1 持 `l3`，双方卡在 `l2` 或互等 `l1/l3`）。修复：强制所有线程按统一顺序 `l1 → l2 → l3` 加锁。
  - **B（高并发 `tableInsert`——细粒度每桶锁 + 升序加锁 + 处理 `idx1 == idx2`！）**：
  ```cpp
  struct HashTable {
      Node* bins[NUM_BINS];
      Lock  binLocks[NUM_BINS]; // 每桶独立一把锁，最大化跨桶并发度
  };

  bool tableInsert(HashTable* table, string s1, string s2) {
      int idx1 = hashFunction(s1);
      int idx2 = hashFunction(s2);
      bool result = false;

      if (idx1 == idx2) {
          // 关键边界：两字符串哈希到同一桶，绝不能对同一把锁连续 lock 两次（否则自死锁！）
          lock(&table->binLocks[idx1]);
          if (!findInList(table->bins[idx1], s1) && !findInList(table->bins[idx1], s2)) {
              insertInList(table->bins[idx1], s1);
              if (s1 != s2) insertInList(table->bins[idx1], s2);
              result = true;
          }
          unlock(&table->binLocks[idx1]);
      } else {
          // 按桶下标升序加锁，彻底消除跨线程死锁！
          int lo = min(idx1, idx2), hi = max(idx1, idx2);
          lock(&table->binLocks[lo]);
          lock(&table->binLocks[hi]);
          if (!findInList(table->bins[idx1], s1) && !findInList(table->bins[idx2], s2)) {
              insertInList(table->bins[idx1], s1);
              insertInList(table->bins[idx2], s2);
              result = true;
          }
          unlock(&table->binLocks[hi]);
          unlock(&table->binLocks[lo]);
      }
      return result;
  }
  ```
{% enddetails %}

{% details WA4 Practice Problem 12（A–E）完整推导：基于边锁的并发 BST 竞态漏洞与交替持锁修复 %}
原始 BST `t`：`E1 -> 35`，`35.L = E2 -> 10 (E4, E5)`，`35.R = E3 -> 100`，`100.L = E6 -> 50 (E8, E9)`，`100.R = E7 -> 150 (E10, E11)`。

- **A（`t.insert(40)` 的加锁/解锁序列）**：
  - 路径 `35 (40>35, R=E3) -> 100 (40<100, L=E6) -> 50 (40<50, L=E8) -> NULL`，因为原版 `insert_sync` 在锁下一条边前就释放当前边：
  $$\mathbf{L1,\; U1,\; L3,\; U3,\; L6,\; U6,\; L8,\; U8}$$
- **B（`t.remove_max()` 的加锁/解锁序列）**：
  - `remove_max_sync` 沿最右路径一路持锁到底（不提前释放），到达 `E11 -> NULL` 后解锁 `E11` 返回 `false`；回溯到节点 `150`（对应边 `E7`）时加锁 `E10`、执行 `E7->set(NULL)`、解锁 `E10`、删除 `150`，随后逐层向上解锁 `E7, E3, E1`：
  $$\mathbf{L1,\; L3,\; L7,\; L11,\; U11,\; L10,\; U10,\; U7,\; U3,\; U1}$$
- **C（`T1: t.insert(140)` 与 `T2: t.remove_max(&v)`，T1 先得 `E1`，最终树仅剩 4 个节点）**：
  - **(a) 具体并发交错序列**（漏洞根源：T1 在锁 `E10` 之前提前释放了 `E7`！）：
    1. T1 执行 `L1, U1, L3, U3, L7`，读取 `n = 150`，随后执行 **`U7`**（释放 `E7`！此时 T1 仍握着指向节点 `150` 的指针 `n`，正准备调用 `E10->lock()`）；
    2. T2 趁机抢入，完整执行 `L1, L3, L7, L11, U11, L10`，执行 **`E7->set(NULL)`**（将节点 `150` 从树中摘除！），执行 `U10`（注：即便在 `delete 150` 之前或之后，T1 拿到 `L10` 并向已摘除节点 `150` 的左子边 `E10` 写入 `new Node(140)`，再 `U10`；若 `delete 150` 已执行还会触发 Use-After-Free 内存破坏！），T2 完成 `delete 150, U7, U3, U1`；
    3. 节点 `140` 被挂到了已经脱离树（甚至已被释放）的节点 `150` 下面，**在整棵树中永久丢失**！
  - **(b) 最终树结构（仅剩 4 个节点：`35, 10, 100, 50`）**：
    ```text
             | E1
            (35)
         E2 /   \ E3
        (10)    (100)
       E4/\E5  E6/  \E7 (NULL)
              (50)
             E8/\E9
    ```
- **D（`T1: t.remove_max(&v)` 与 `T2: t.insert(200)`，T1 先得 `E1`，求 `v` 的所有可能值）**：
  - **唯一可能值：`v = 150`！**
  - 证明：`T1` 先获取了根边锁 **`E1`（`L1`）**，并且根据 `remove_max_sync` 的实现，`T1` 在整个递归摘除最大节点完成并回溯到根之前**绝不会释放 `E1`**！`T2` 在 `insert(200)` 第一步就调用 `root.lock()`（申请 `L1`），被迫一直阻塞在树根之外，直到 `T1` 彻底完成 `remove_max`（删掉 `150` 并赋值给 `v`）释放 `E1` 后，`T2` 才能进入树中插入 `200`。因此 `v` 只能是 `150`。
- **E（修改 `BST::insert_sync` 消除竞态并保持细粒度并发）**：
  - 改为标准的**边级交替持锁（Hand-over-Hand Locking）**：直到成功锁住子边 `next->lock()` **之后**，才调用 `e->unlock()` 释放父边（若发现重复值则释放 `e` 后返回 `false`）！
  ```cpp
  bool BST::insert_sync(Edge *e, int val) {
      Node *n = e->get();
      if (n == NULL) {
          e->set(new Node(val));
          e->unlock();
          return true;
      }
      if (n->value == val) {
          e->unlock();           // 重复值退出前释放当前边锁
          return false;
      }
      Edge *next = (val < n->value) ? &n->left : &n->right;
      next->lock();              // 先锁子边（顺着树自顶向下单调锁序，无死锁！）
      e->unlock();               // 再解锁父边，确保 n 在访问 next 期间绝不会被 remove_max 摘除！
      return insert_sync(next, val);
  }
  ```
{% enddetails %}
