本精学详解版针对 **Stanford CS149 书面作业 1（WA1）（多核架构、流水线、缓存与 ISPC / SIMD）** 提供**全题逐问完整解答、数学推导展开、硬件微架构时序证明、参考伪代码与考场高频陷阱剖析**。所有题目均对应原版 PDF 的正式计分题与练习题（原题题干见 **[讲义精译版](../../written1/)**），建议先独立推演再展开可折叠解析核对。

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
