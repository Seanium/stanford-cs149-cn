本精学详解版针对 **Stanford CS149 书面作业 3（WA3）（专用硬件局部性、Line Buffer、AI 加速器与 Meta-Pipelining）** 提供**全题逐问完整解答、数学推导展开、硬件微架构时序证明、参考伪代码与考场高频陷阱剖析**。所有题目均对应原版 PDF 的正式计分题与练习题（原题题干见 **[讲义精译版](../../written3/)**），建议先独立推演再展开可折叠解析核对。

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
