本精学导读面向 **Stanford CS149 书面作业 3（Written Assignment 3, WA3）**，系统拆解全部 **5 道正式计分题（Problem 1–5）** 与 **5 道课后练习题（Practice Problem 1–5）** 的第一性原理、数学推导、硬件微架构时序、无死锁参考伪代码及高频工程陷阱（原版 31 页逐页题干与配图见 [讲义精译版 →](../../written3/)）。

如果说 [WA1](../written1/) 奠定了单核与 SIMD 的微架构直觉、[WA2](../written2/) 打通了通用多核与 GPU 的基础分析，那么 **WA3 的核心主线就是“跳出通用缓存与同构核心的舒适区”**：当芯片从隐式缓存走向片上显式 **Line Buffer**、从顺序循环走向 **AI 加速器 Meta-Pipelining**、从同构多核走向 **固定功能核与通用核异构协同** 时，工程师如何通过严密的定量计算重构程序与硬件边界？

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">片上局部性 · Line Buffer 与 2D 分块</div>
    <p>证明 K-tap 垂直滤波稳态并发的 K+1 行下界与末尾防死锁条件，量化 2D 分块 Halo 重算在算力与能耗之间的反直觉权衡。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">数据流流水 · Softmax 与 METAPIPE</div>
    <p>穿透 AI 加速器中算子融合与双缓冲元流水线的精确周期账本，核算共享内存端口带宽与片上算力的瓶颈切换。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">SIMT 与选型 · Warp 调度与算子融合</div>
    <p>拆解均匀循环谓词零分化、稳态循环 Warp 延迟隐藏构造，以及两趟算子融合如何精准跨越 Roofline 拐点逆转硬件选型。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">并行与异构 · Scan、异步通信与批处理</div>
    <p>掌握 O(lg M) 数据并行段长规约、乱序高延迟网络异步流水乒乓，以及专用核 C1 击穿同构 Amdahl 上界与跨帧批处理节能。</p>
  </div>
</div>

---

## 一、核心脉络与直觉建立：WA3 的系统工程全景与第一性原理

### 1.1 串联全部 10 道题的四条底层物理主线

WA3 的 10 道题表面跨越了图像处理、卷积网络、Softmax、网格求解器、CUDA GPU、消息传递与异构相机，但在体系结构底层，它们全部围绕**四条硬物理约束**展开：

1. **片上显式存储消除中间结果写回**（Problem 1、Problem 2、Problem 3、Practice 4）：多阶段计算（水平模糊 $\to$ 垂直模糊、连续两次 2D 卷积、`EXP` $\to$ `row_sum`、线性算子链）在隐式缓存容量不足时，被迫把庞大的中间数组写回片外 DRAM 并在下一阶段重读。只要通过 **行缓冲区**（Line Buffer）、**2D 分块**（Tiling）或 **循环融合**（Loop Fusion）让生产者与消费者在片上直接交接数据，就能直接砍掉 $50\%$ 以上的片外流量。
2. **用流水重叠取代阶段串行气泡**（Problem 1C、Problem 3E–F、Problem 5C、Practice 2）：单纯消除多余访存仍不足以打满硬件——在顺序循环 `LOAD → COMPUTE → STORE` 中，任意时刻三分之二的硅片都在空等。无论是 `LINEBUFF` 的 $K+1$ 行双缓冲、AI 加速器的 `METAPIPE` 元流水线，还是高延迟网络中的非阻塞 `asyncSend`/`asyncRecv` 并发扇出，本质都是用**额外的一份缓冲空间**换取生产、传输与计算的时间重叠。
3. **算力、带宽与能耗的三元权衡**（Problem 2D–E、Problem 4、Practice 3、Practice 4）：优化手段从来不是无条件的“银弹”。2D 分块因 Halo 边界重叠会引入高达 $62.5\%$ 的冗余重算，若基线已是计算受限反而会减速 $1.625\times$，却因 DRAM 访存能耗高出片上 ALU 2–3 个数量级而在移动端极具价值；同样，一段未融合的向量链在 Roofline 上受限于带宽，而两趟融合一旦把算术强度从 $7/88$ 推高至 $7/28 = 0.25$，最优采购方案便立刻从高带宽机器翻转为宽 SIMD 机器。
4. **打破同构 Amdahl 墙与数据并行思维**（Practice 1、Practice 5）：经典 Amdahl 定律的悲观上界 $1/s$ 建立在“串行部分耗时不可压缩”的同构假设之上；引入专用固定功能单元（如人脸检测核 `C1`）可直接把串行瓶颈压缩数倍，同时把总芯片资源成本削减 $70\%$。而在并行算法层，借助 `exclusive_scan` 与并行树规约，原本看似强串行的变长分段统计也能在 $O(\log M)$ 跨度内完成。

<div class="intuition-box" markdown="1">
<div class="box-label">第一性原理直觉 · WA3 考场与工程的“三步定位法”</div>

面对任何一道专用硬件或性能建模题，按以下三步切入可避免 90% 的审题偏差：

1. **先画数据流与字节账本**：标出每个张量的真实字节数与片上缓存/缓冲区容量的大小关系（是否会被驱逐回 DRAM？），明确每元素读写次数及算术计数口径（FMA 是计 1 次 op 还是 2 次 FLOPs，题干与 Roofline 拐点必有互证）。
2. **再核对硬件瓶颈与并行粒度**：计算程序算术强度 $\text{AI}$ 并与机器平衡点 $\text{AI}_{\text{ridge}} = \text{Peak} / \text{BW}$ 对比；在 GPU 题中以 **Warp（32 线程）** 为基本分析单元，检查分支谓词是否全 Warp 统一、循环上界是否因长尾元素拉齐。
3. **最后验证稳态重叠与边界退出**：凡涉及流水线（`LINEBUFF`、`METAPIPE`、多 Warp 隐藏延迟、跨帧 Batching），既要算**稳态启动间隔（II）**，也必须验证**首尾边界条件**（如最后一行是否死锁、首帧截止时间是否越界、栈缓冲区是否在异步发送完成前释放）。

</div>

### 1.2 WA3 全题知识图谱与课程坐标

下表将 WA3 全部 10 道题的定量结论、核心陷阱及对应的 CS149 讲义与实验坐标集中映射，便于复习定位与交叉印证：

| 题号与性质 | 题目核心场景 | 关键定量结论 | 最高频工程 / 考场陷阱 | 对应课程坐标 |
| :--- | :--- | :--- | :--- | :--- |
| **Problem 1**（计分 30 pts） | 两趟 3-tap 图像模糊 + `LINEBUFF` 专用硬件 | $\text{AI}: 0.75 \to 1.5\text{ FLOPs/B}$；性能 $0.75 \to 1.0\text{ TFLOPS}$；最小缓冲 **4 行** | 误配 3 行导致双线程串行乒乓；末尾行误调 `deqline()` 触发永久死锁 | [L06 局部性](../lec06-perfopt2/)、[L10 加速器](../lec10-accelerators/) |
| **Problem 2**（计分 35 pts） | 双 $F\times F$ 盒式卷积 + 2D 分块融合 | $\text{AI}_{\text{orig}} = F^2/2$；`temp` 占 $(C+F-1)^2$；$C=8, F=5$ 算量增至 **81.25 ops/px**（$+62.5\%$） | 忽略 Halo 冗余重算，误以为分块在计算受限时也能加速 | [L06 局部性](../lec06-perfopt2/)、[L13 编译优化](../lec13-aiperfopt/) |
| **Problem 3**（尽力 30 pts） | AI 加速器 Softmax（`EXP` + `row_sum`） | $\text{AI}_{\text{EXP}} = 1.25$；耗时 **2.3 s $\to$ 1.9 s（融合）$\to$ 1.1 s（`METAPIPE`）** | `METAPIPE` 忘记将 `LOAD` 与 `STORE` 合并计入共享内存端口耗时 | [L09 推理](../lec09-dnninference/)、[L11 加速器编程](../lec11-proghardware/) |
| **Problem 4**（计分 30 pts） | CUDA `sortOfExp` 分化、带宽与延迟隐藏 | 单 Warp **19 周期**；带宽受限，**68.75%** 时间等内存；零停顿至少 **4 Warps（128 线程）** | 误判均匀条件 `i < 2` 存在分支分化；忽略双 Load 后的稳态循环排程 | [L07 GPU 架构](../lec07-gpuarch/)、[Asst 3](../lab-asst3/) |
| **Problem 5**（尽力 18 pts） | 红黑网格求解器与 SambaNova `METAPIPE` | $\text{AI} = 5/12 \approx 0.417\text{ FLOPs/B}$；顺序 `LOOP` **4.5 s** $\to$ `METAPIPE` **2.7 s** | 忘记红点仅占网格一半（$N^2/2$），将 `STENCIL` 算量多算一倍 | [L04 任务分解](../lec04-thoughtprocess/)、[L11 加速器编程](../lec11-proghardware/) |
| **Practice 1**（练习） | 数据并行 `segment_sizes` 与 `largest_segment_size` | 1 次 `exclusive_scan` + 2 次 bulk launch；树规约跨度 $O(\lg M)$、工作量 $O(M)$ | 遗漏最后一段长度计算（需补哨兵 `seg_starts[*num_segs] = N`） | [L08 Scan 原语](../lec08-dataparallel/)、[Asst 3](../lab-asst3/) |
| **Practice 2**（练习） | 高延迟乱序网络的异步消息乒乓 | 全量提前扇出 `asyncSend`/`asyncRecv` + 随到随回流水 + 集合校验 | 按下标 `inValues[i] == outValues[i]` 逐项比对，未应对网络乱序 | [L03 编程抽象](../lec03-multicore2/)、[L12 数据中心](../lec12-aidatacenter/) |
| **Practice 3**（练习） | PKPU2.0 元宇宙 GPU 全套微架构分析 | 峰值 **512 GFLOPS**；零分化；$\text{AI} = 1/16\text{ cyc/B}$；利用率 **50%**；选 **(b) 提速 $2\times$** | 选 (d) 64 宽 Warp 反而引入 100% 跨正负区分支分化；忽视冷缓存无复用 | [L07 GPU 架构](../lec07-gpuarch/)、[WA2](../written2/) |
| **Practice 4**（练习） | 算子融合链与 Computer A vs B 硬件选型 | 未融合 $\text{AI}=7/88$（选 A）；两趟融合 $\text{AI}=7/28=0.25$（选 **B**，提速 **$2\times$**） | 未发现全局规约 `sum` 强制拆为两趟，或盲目做单趟投机计算导致算力变慢 | [L06 局部性](../lec06-perfopt2/)、[L09 推理](../lec09-dnninference/) |
| **Practice 5**（练习） | 异构多核狗仔相机（`C1` + `C2` + 跨帧批处理） | 纯 C2 需 **20 核**；`1 C1 + 5 C2` 仅 **6 单位**（省 70%）；2 帧批处理能效 **$2\times$** | 把同构 Amdahl 上界 $6\times$ 当成绝对定律；批处理未校验首帧 1500 ms 延迟 | [L01 并行效率](../lec01-efficiency/)、[L10 加速器](../lec10-accelerators/) |

---

## 二、关键机制、数学推导与代码剖析

### 2.1 专用硬件局部性：Line Buffer 行级双缓冲与 2D 分块 Halo 权衡（Problem 1 & 2）

在图像流水线（ISP）、视频编解码与卷积神经网络中，绝大多数算子由多个连续的局部窗口滤波器串联而成。Problem 1 与 Problem 2 分别从 **一维流式行缓冲**（Line Buffer）与 **二维空间分块**（2D Tiling）两条路线切入，揭示了消除片外中间流量背后的精确代价模型。

<div class="formula-card" markdown="1">
<div class="box-label">核心定理 · Line Buffer 最小行数定理与 2D 分块 Halo 膨胀律</div>

1. **Line Buffer 稳态并发下界定理**：
   设生产者线程逐像素产出中间行并写入片上 `LINEBUFF`，消费者线程每计算一行输出需要同时读取连续 $K$ 行完整数据，且生产者与消费者以相同像素速率并发推进。要使双方在稳态下**永不因缓冲区满/空而互相阻塞**，片上行缓冲区的最小行数严格为：
   $$
   N_{\text{rows, min}} = K + 1
   $$
   物理机制即**行级双缓冲**：前 $K$ 行锁定供消费者读取，第 $K+1$ 行同步承接生产者正在写入的下一行数据。若只分配 $K$ 行，缓冲区一凑齐 $K$ 行即满，生产者立刻被 `enq()` 阻塞，退化为两线程交替执行的串行乒乓。

2. **双 $F \times F$ 卷积 2D 分块（Chunk Size $C \times C$）的 Halo 膨胀与重算因子**：
   为输出一个 $C \times C$ 像素块，中间数组 `temp` 必须在两个维度上各向外扩张 $F - 1$ 像素以覆盖第二趟卷积窗口，所需局部存储为 $(C + F - 1)^2$。每输出像素的总乘加运算量从原版的 $2 F^2$ 膨胀为：
   $$
   \text{Ops}_{\text{tiled}}(C, F) = F^2 \left[ 1 + \left(1 + \frac{F - 1}{C}\right)^2 \right], \qquad \text{相对算量膨胀率} = \frac{1}{2}\left[\left(1 + \frac{F - 1}{C}\right)^2 - 1\right]
   $$
   可见冗余重算随 Halo-块长比 $(F-1)/C$ 急剧恶化；仅当片上 SRAM 足够大、能够支撑大块尺寸 $C \gg F - 1$ 时，重算开销才趋近于零。

</div>

#### Problem 1（A–E）完整推导：两趟图像模糊与 `LINEBUFF` 专用硬件设计

考察 $W = 1024, H = 1024$ 的可分离 3-tap 盒式模糊：`input[(W+2)*(H+2)]` $\xrightarrow{\text{水平}}$ `tmp_buf[W*(H+2)]` $\xrightarrow{\text{垂直}}$ `output[W*H]`。缓存仅能留住若干行（远小于 $4\text{ MB}$ 的 `tmp_buf`），`weights` 与局部累加器 `tmp` 驻留寄存器，每次 `float` 读写计 4 字节片外流量。

- **1A（原版两趟代码的算术强度）**：
  - **浮点运算量**：每行水平模糊执行 3 次乘加（`+= ... * ...`，每次 1 乘 + 1 加 $= 2\text{ FLOPs}$），共 $6\text{ FLOPs/px}$；垂直模糊同样为 $6\text{ FLOPs/px}$，合计每输出像素 **$12\text{ FLOPs}$**。（关于口径校验：结合 1B 与 1E 中 $1\text{ TB/s}$ 与 $1\text{ TFLOPS}$ 的机器平衡点 $1.0\text{ FLOP/B}$，唯有按 1 次乘加 = 2 FLOPs 核算，算术强度才会从 $0.75$ 翻倍跨越 $1.0$ 达到 $1.5$，使 1B 带宽受限而 1E 计算受限；若个别场景将 FMA 计为 1 op，则对应 $6/16 = 0.375\text{ ops/B}$。）
  - **片外内存流量**：由于缓存可保留相邻数行，Pass 1 中每像素仅从主存读 1 次 `input`（4 B）并写 1 次 `tmp_buf`（4 B），随后 `tmp_buf` 被后续行驱逐出缓存；Pass 2 必须重新从主存读 1 次 `tmp_buf`（4 B）并写 1 次 `output`（4 B）。总片外流量 $= 4 + 4 + 4 + 4 = \mathbf{16\text{ B/px}}$。
  - **算术强度**：
    $$
    \text{AI}_{\text{orig}} = \frac{12\text{ FLOPs}}{16\text{ B}} = \mathbf{0.75\text{ FLOPs/byte}}
    $$
    （若计入 $+2$ 边界项精确值：$\frac{6 \cdot 1024 \cdot 1026 + 6 \cdot 1024^2}{4(1026^2 + 2 \cdot 1024 \cdot 1026 + 1024^2)} \approx 0.7495\text{ FLOPs/byte}$，对 $1024$ 图像误差不足 $0.1\%$。）

- **1B（1 TB/s 带宽、1 TFLOPS 峰值处理器上的实际性能）**：
  - 机器平衡点 $\text{AI}_{\text{ridge}} = \frac{1\text{ TFLOPS}}{1\text{ TB/s}} = 1.0\text{ FLOP/B}$。
  - 因 $\text{AI}_{\text{orig}} = 0.75 < 1.0$，程序受**内存带宽约束**，处理器可达到的峰值性能为：
    $$
    P_{\text{orig}} = 0.75\text{ FLOP/B} \times 1\text{ TB/s} = \mathbf{0.75\text{ TFLOPS}}
    $$

- **1C（`LINEBUFF` 最小尺寸与双线程并发无死锁实现）**：
  - 由最小行数定理，$K = 3$ 时必须分配 **$N_{\text{rows}} = 4$ 行**（`LINEBUFF<float> line_buf[4][WIDTH]`）。对比 3 行与 4 行在稳态下的执行时间线，差距一目了然：

```text
[方案错误：line_buf[3][WIDTH]] —— 满 3 行即阻塞，双线程退化为串行乒乓！
T1 (水平): [产Row0][产Row1][产Row2][---阻塞等deqline---][产Row3][---阻塞等deqline---]
T2 (垂直): [--------等3行--------][消费Row0..2][deq][---等Row3---][消费Row1..3][deq]

[方案最优：line_buf[4][WIDTH]] —— 行级双缓冲，稳态双核 100% 并发零气泡！
T1 (水平): [产Row0][产Row1][产Row2][产Row3][产Row4][产Row5][产Row6]... (永不停顿)
T2 (垂直): [--------等3行--------][消费0..2][deq][消费1..3][deq][消费2..4][deq]...
                                   ^^^ 与 T1 写 Row3 完美重叠！
```

  - **关键 API 陷阱与末尾死锁证明**：题干对 `deqline()` 规定——**若 `line_buf` 未满（`cur_row < 4`），`deqline()` 将阻塞调用线程！** 追踪行号：Thread 1 总计只生产 $H + 2$ 行（行号 $0, 1, \dots, H+1$）。当 Thread 2 计算最后一行输出 `j = HEIGHT - 1` 时，它读取的是行 $H-1, H, H+1$（当前占据槽位 `0, 1, 2`，`cur_row == 3`）。此时 Thread 1 早已退出循环，**永远不会再写入第 4 行**！如果 Thread 2 在最后一轮结束后盲目调用 `deqline()`，将永久阻塞导致**死锁**。因此必须用 `if (j < HEIGHT - 1)` 保护 `deqline()`：

```cpp
int WIDTH = 1024;
int HEIGHT = 1024;
float input[(WIDTH + 2) * (HEIGHT + 2)];
float output[WIDTH * HEIGHT];
float weights[] = {1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f};

// 最小行数为 3 + 1 = 4 行，每行 WIDTH = 1024 列（仅占 16 KB 片上 SRAM）
LINEBUFF<float> line_buf[4][WIDTH];

// ================= Thread 1：水平模糊生产者 =================
void thread1() {
    for (int j = 0; j < HEIGHT + 2; j++) {
        for (int i = 0; i < WIDTH; i++) {
            float tmp = 0.f;
            for (int ii = 0; ii < 3; ii++)
                tmp += input[j * (WIDTH + 2) + i + ii] * weights[ii];
            line_buf.enq(tmp); // 若已满 4 行则自动阻塞，直到 Thread 2 调用 deqline()
        }
    }
}

// ================= Thread 2：垂直模糊消费者 =================
void thread2() {
    for (int j = 0; j < HEIGHT; j++) {
        line_buf.waitforrows(3); // 等待至少 3 行完整水平模糊结果就绪（槽位 0, 1, 2）
        for (int i = 0; i < WIDTH; i++) {
            float tmp = 0.f;
            for (int jj = 0; jj < 3; jj++)
                tmp += line_buf.access(i, jj) * weights[jj];
            output[j * WIDTH + i] = tmp;
        }
        // 关键边界保护：最后一轮 (j == HEIGHT - 1) 后已无新行入队，不可调用 deqline() 防死锁！
        if (j < HEIGHT - 1) {
            line_buf.deqline(); // 等待第 4 行写满后弹出最旧行，整体前移并令 cur_row 减 1
        }
    }
}
```

- **1D（片上 `LINEBUFF` 实现的新算术强度）**：
  - 中间结果完全滞留在 $16\text{ KB}$ 的片上 `LINEBUFF` 中，彻底消除了 `tmp_buf` 的写回（4 B）与重读（4 B）。片外流量缩减一半，仅剩读 `input`（4 B）+ 写 `output`（4 B）$= \mathbf{8\text{ B/px}}$：
    $$
    \text{AI}_{\text{new}} = \frac{12\text{ FLOPs}}{8\text{ B}} = \mathbf{1.5\text{ FLOPs/byte}}\quad\text{（精准翻倍）}
    $$

- **1E（双核 1 TB/s、1 TFLOPS 处理器上的新峰值性能）**：
  - 此时 $\text{AI}_{\text{new}} = 1.5 > 1.0$（机器平衡点），瓶颈转为**计算受限**；同时得益于 4 行双缓冲保证两个核心在稳态下 100% 并发推进，系统完整达到理论峰值算力 **$\mathbf{1.0\text{ TFLOPS}}$**（若 1C 错用 3 行，单核轮流空等会让实际算力腰斩回 $0.5\text{ TFLOPS}$！）。

#### Problem 2（A–E）完整推导：双盒式卷积、2D 分块 Halo 重算与能耗权衡

设 $F = \text{FILTER\_SIZE}$，$C = \text{CHUNK\_SIZE}$，题目明确规定每轮内层乘加（`accum += weight * ...`）计为 **1 次 math op**。

- **2A（原版两趟卷积的算术强度，单位：ops/element）**：
  - 每趟 `convolve` 对每个输出像素做 $F^2$ 次乘加，两趟共 **$2 F^2\text{ ops/px}$**。
  - 缓存可容纳 $F \times W$ 元素，故每趟对输入数组每个元素只从主存读 1 次、输出写 1 次：Pass 1 读 `input`（1）+ 写 `temp`（1），Pass 2 读 `temp`（1）+ 写 `output`（1），合计 **4 elements/px**。
  - 算术强度：
    $$
    \text{AI}_{\text{orig}} = \frac{2 F^2}{4} = \mathbf{\frac{F^2}{2}\text{ ops/element}}
    $$

- **2B（2D 分块局部 `temp` 数组元素数）**：
  - 输出块大小为 $C \times C$，每个维度需额外延伸 $F - 1$ 个边界元素（上下/左右各 $\lfloor F/2 \rfloor$）作为第二趟卷积的 Halo 输入区：
    $$
    N_{\text{temp}} = \mathbf{(\text{CHUNK\_SIZE} + \text{FILTER\_SIZE} - 1)^2}
    $$

- **2C（$C = 8, F = 5$ 时每输出像素的总运算量）**：
  - 局部 `temp` 尺寸为 $(8 + 5 - 1)^2 = 12^2 = 144$ 元素；计算这 144 个 `temp` 元素需 $12^2 \times 5^2 = 3{,}600\text{ ops}$；计算 $8 \times 8 = 64$ 个输出像素需 $8^2 \times 5^2 = 1{,}600\text{ ops}$。
  - 分摊到 64 个输出像素上：
    $$
    \text{Ops/px} = \frac{(8 + 5 - 1)^2 \times 5^2 + 8^2 \times 5^2}{8^2} = \frac{12^2 \times 25 + 64 \times 25}{64} = 56.25 + 25 = \mathbf{81.25\text{ ops/px}}
    $$
  - 与原版 $2 \times 5^2 = 50\text{ ops/px}$ 相比，因相邻 Tile 重叠的 Halo 区域被重复计算，总算术量暴增 **$+62.5\%$**。

- **2D（若原版已为计算受限，该分块变换会加速还是减速？）**：
  - **必然显著降低性能（Hurt performance）**。当原程序已受计算瓶颈制约时，片外带宽尚有富余，消除 `temp` 访存无法缩短关键路径；相反，每像素运算量从 $50$ 增至 $81.25\text{ ops}$，直接把端到端运行时间拉长至原来的 $\frac{81.25}{50} = \mathbf{1.625\times}$（吞吐跌至原版的 $61.5\%$）。

- **2E（为何在能耗受限场景仍极具价值？）**：
  - 现代工艺下，一次片外 DRAM 访存的能耗（数百至数千 pJ）比一次片上 FP32 乘加运算（约 1–5 pJ）高出 **2–3 个数量级**。2D 分块将片外 DRAM 流量直接腰斩（消除 `temp` 的全部片外读与写），节省的访存功耗远远压倒多付出的 $62.5\%$ 片上 ALU 算术功耗，从而实现整机能效（Frames/Joule）的大幅跃升。

---

### 2.2 AI 加速器数据流调度：算子融合与 `METAPIPE` 元流水线（Problem 3 & 5）

进入 AI 加速器（如 SambaNova SN40L RDU、Google TPU、AWS Trainium2）后，数据搬运不再由硬件 Cache 隐式接管，而是暴露为显式的 `LOAD_TILE` / `STORE_TILE` 与片上算子流水。Problem 3（Softmax 指数与行求和）与 Problem 5（红黑网格求解器）精确量化了**算子融合**与 **`METAPIPE` 元流水线**两级优化的时间账本。

![书面作业 3 Problem 3 官方原图：AI 加速器上 $N \times N$ 矩阵的 Softmax 指数与行求和（$\text{Exp}(S) \to S' \to \text{RowSum}(S')$）数据流图与初始加速器代码](/assets/images/written_s09.png)

<div class="formula-card" markdown="1">
<div class="box-label">核心模型 · 顺序 `LOOP` vs `METAPIPE` 共享内存端口计时公式</div>

设整个张量切分为 $M$ 个 Tile，单 Tile 的片外读取、片上计算与片外写回耗时分别为 $t_{\text{load}}$、$t_{\text{comp}}$、$t_{\text{store}}$。

1. **普通顺序 `LOOP`（阶段无重叠）**：
   $$
   T_{\text{loop}} = M \cdot \left(t_{\text{load}} + t_{\text{comp}} + t_{\text{store}}\right)
   $$
2. **双缓冲 `METAPIPE`（访存与计算跨 Tile 重叠，读写共享芯片总内存带宽）**：
   稳态下芯片内存接口每处理 1 个 Tile 需同时承担“读入下一个 Tile”与“写回上一个 Tile”，总带宽占位为 $t_{\text{mem}} = t_{\text{load}} + t_{\text{store}}$；因此稳态启动间隔（Initiation Interval, II）取决于片上计算与内存总带宽二者中的较慢者：
   $$
   \text{II} = \max\!\left(t_{\text{comp}},\; t_{\text{load}} + t_{\text{store}}\right)
   $$
   当计算为瓶颈（$t_{\text{comp}} \ge t_{\text{load}} + t_{\text{store}}$）时，除首 Tile 加载与末 Tile 写回外，全部访存被计算完全掩盖，总耗时精确为：
   $$
   T_{\text{metapipe}} = t_{\text{load}} + M \cdot t_{\text{comp}} + t_{\text{store}}
   $$

</div>

下面的甘特图直观展示了 Problem 3F 中 `METAPIPE` 如何把共享内存端口的读（$0.4\text{ ms}$）与写（$0.4\text{ ms}$）完全塞进 $1.1\text{ ms}$ 的计算窗口内：

```text
时间轴 (ms):   0.0  0.4         1.5         2.6         3.7    ...
-------------------------------------------------------------------
内存端口:     [LD0][LD1][空]    [ST0][LD2]  [ST1][LD3]  [ST2]  ...  每轮占 0.4+0.4 = 0.8 ms
片上计算引擎:  [空][  COMP 0  ][  COMP 1  ][  COMP 2  ][  COMP 3 ]  每轮占 1.0+0.1 = 1.1 ms（瓶颈！）
-------------------------------------------------------------------
稳态启动间隔 II = max(0.8, 1.1) = 1.1 ms/tile；内存端口每轮留有 0.3 ms 富余！
```

#### Problem 3（A–F）完整推导：AI 加速器 Softmax 算子融合与 `METAPIPE`

给定 $N = 1000$，矩阵 `A` 为 `IO_REGION("A", (N, N), float)`，总体积 $10^6 \times 4\text{ B} = \mathbf{4\text{ MB}}$，单行 Tile 为 $1000$ floats $= \mathbf{4\text{ KB}}$。芯片内存带宽 **10 MB/s**，峰值算力 **10 MFLOPS**；`EXP` 计 **10 FLOPs/elem**，`row_sum` 计 **1 FLOP/elem**；忽略末尾将长度 $N$ 的向量写入 `B` 的耗时。

- **3A（`EXP` 循环的浮点算术强度）**：
  - 每行 Tile 读 $4N\text{ B}$、写 $4N\text{ B}$，执行 $10N\text{ FLOPs}$：
    $$
    \text{AI}_{\text{EXP}} = \frac{10N\text{ FLOPs}}{4N\text{ B} + 4N\text{ B}} = \mathbf{1.25\text{ FLOPs/byte}}
    $$

- **3B（原始双循环代码总执行时间）**：
  - **Loop 1（`EXP`）**：读 `A`（$\frac{4\text{ MB}}{10\text{ MB/s}} = 0.4\text{ s}$）+ `EXP`（$\frac{10\text{ MFLOPs}}{10\text{ MFLOPS}} = 1.0\text{ s}$）+ 写 `A`（$0.4\text{ s}$）$= \mathbf{1.8\text{ s}}$；
  - **Loop 2（`row_sum`）**：读 `A`（$0.4\text{ s}$）+ `row_sum`（$\frac{1\text{ MFLOPs}}{10\text{ MFLOPS}} = 0.1\text{ s}$）$= \mathbf{0.5\text{ s}}$；
  - **总耗时** $= 1.8 + 0.5 = \mathbf{2.3\text{ 秒}}$。

- **3C（普通 `for` 循环算子融合改写）**：
  - 融合两个循环，让 `EXP(a_tile)` 产物留在片上直接馈入 `row_sum`，彻底消除第二趟 `LOAD_TILE(A)`。注意因 `A` 声明为 `IO_REGION` 且 Softmax 后续归一化除法仍需矩阵 $S' = \exp(S)$，保留 `STORE_TILE(A, i, out_tile)`：

```cpp
auto A = IO_REGION("A", (N, N), float);
auto B = O_REGION("B", (N), float);
auto a_tile_shape = std::vector<float>({1, N});
auto out_sum(N);

for (int i = 0; i < N; i++) {
    auto a_tile   = LOAD_TILE(A, i, a_tile_shape); // 仅读一次 A (0.4 ms)
    auto out      = EXP(a_tile);                   // 片上计算指数 (1.0 ms)
    auto out_tile = BUFFER(out);
    out_sum[i]    = row_sum(out_tile);             // 复用片上 out_tile 直接求和 (0.1 ms)
    STORE_TILE(A, i, out_tile);                    // 写回 S' = exp(S) 至 A (0.4 ms)
}
auto sum_tile = BUFFER(out_sum);
STORE_TILE(B, sum_tile);
```

- **3D（融合后普通 `for` 循环执行时间）**：
  - 单行耗时 $0.4 + 1.0 + 0.1 + 0.4 = 1.9\text{ ms}$，1000 行总计 **$\mathbf{1.9\text{ 秒}}$**（省去整趟 $0.4\text{ s}$ 读回流量；注：若语义不要求更新片外 `A` 而只要求输出 `B`，删去 `STORE_TILE(A)` 则进一步降至 $1.5\text{ 秒}$）。

- **3E（加入 `METAPIPE` 元流水线优化代码）**：

```cpp
auto out_sum(N);
METAPIPE(N, [&](int i) {
    auto a_tile   = LOAD_TILE(A, i, a_tile_shape);
    auto out      = EXP(a_tile);
    auto out_tile = BUFFER(out);
    out_sum[i]    = row_sum(out_tile);
    STORE_TILE(A, i, out_tile);
});
auto sum_tile = BUFFER(out_sum);
STORE_TILE(B, sum_tile);
```

- **3F（`METAPIPE` 版本执行时间）**：
  - 核对单 Tile（$4\text{ KB}$）耗时：$t_{\text{load}} = 0.4\text{ ms}$，$t_{\text{store}} = 0.4\text{ ms}$，共享内存端口共 $0.8\text{ ms}$；片上总计算 $t_{\text{comp}} = 1.0 + 0.1 = \mathbf{1.1\text{ ms}}$。
  - 因 $1.1 > 0.8$，流水线为**计算受限**，$\text{II} = 1.1\text{ ms/tile}$，且从全局物理下界看，10 MFLOPS 芯片执行 11 MFLOPs 至少需 $1.1\text{ s}$。
  - 精确总耗时：
    $$
    T_{\text{metapipe}} = 0.4\text{ ms（首 Tile Load）} + 1000 \times 1.1\text{ ms} + 0.4\text{ ms（末 Tile Store）} = \mathbf{1.1008\text{ 秒} \approx 1.1\text{ 秒}}
    $$
    相比初始版本（$2.3\text{ s}$）实现 **$2.09\times$** 端到端提速，达到物理算力极限的 **99.9%**！

#### Problem 5（A–C）完整推导：红黑网格求解器与 SambaNova 风格 `METAPIPE`

考察棋盘格红黑网格求解器（红点占总网格点的一半，即 $N^2/2$ 个），每个红点执行 `A[i,j] = 0.2f * (A[i-1,j] + A[i,j-1] + A[i,j] + A[i+1,j] + A[i,j+1])`，共 **4 加 + 1 乘 = 5 FLOPs/红点**，整轮迭代总算量 $2.5 N^2\text{ FLOPs}$。

- **5A（`simple_solve_red` 的算术强度）**：
  - 在标准多行缓存假设（缓存至少留住 3 行网格数据）下：全网格所有 $N^2$ 个点（红点自身及其 4 个黑点邻居）各从主存读入一次（$4 N^2\text{ B}$），仅 $N^2/2$ 个红点被写回主存（$2 N^2\text{ B}$），合计片外流量 $6 N^2\text{ B}$：
    $$
    \text{AI} = \frac{2.5 N^2\text{ FLOPs}}{6 N^2\text{ B}} = \mathbf{\frac{5}{12} \approx 0.417\text{ FLOPs/byte}}
    $$
  - *假设口径辨析*：若假设完全无缓存复用，每红点独立 5 读 1 写 $= 24\text{ B}$，则 $\text{AI} = 5/24 \approx 0.208\text{ FLOPs/B}$；若像 5B 那样以稠密 Tile 方式写回全部 $N^2$ 个单元（$8 N^2\text{ B}$），则 $\text{AI} = 2.5/8 = 0.3125\text{ FLOPs/B}$。答题时显式写明缓存假设即可严密无懈。

- **5B（顺序 `LOOP`，10 个 Tile，$N = 1000, NN = 100$，BW = 4 MB/s，Peak = 1 MFLOPS）**：
  - 单 Tile 含 $100 \times 1000 = 10^5$ 个 `float` $= \mathbf{0.4\text{ MB}}$，其中包含 $5 \times 10^4$ 个红点（总算量 $5 \times 5 \times 10^4 = \mathbf{0.25\text{ MFLOPs}}$）。
  - 单 Tile 各阶段耗时：
    - `LOAD_TILE`：$\frac{0.4\text{ MB}}{4\text{ MB/s}} = \mathbf{0.1\text{ s}}$；
    - `STENCIL`：$\frac{0.25\text{ MFLOPs}}{1\text{ MFLOPS}} = \mathbf{0.25\text{ s}}$；
    - `STORE_TILE`：$\frac{0.4\text{ MB}}{4\text{ MB/s}} = \mathbf{0.1\text{ s}}$。
  - 顺序执行 10 个 Tile 总时间 $= 10 \times (0.1 + 0.25 + 0.1) = \mathbf{4.5\text{ 秒}}$。（注：若误按全网格 $10^5$ 点计算 `STENCIL` 会算出 $0.5\text{ s/tile}$ 与 $7.0\text{ s}$——题干明确强调本代码是“just the red-cell update, 1/2 the cells were red”，务必乘 $1/2$！）

- **5C（`METAPIPE` 流水执行 10 个 Tile）**：
  - 共享内存端口每 Tile 耗时 $= t_{\text{load}} + t_{\text{store}} = 0.1 + 0.1 = 0.2\text{ s} < t_{\text{stencil}} = \mathbf{0.25\text{ s}}$，流水线瓶颈在 `STENCIL` 阶段（$\text{II} = 0.25\text{ s/tile}$）。
  - 10 个 Tile 总耗时：
    $$
    T_{\text{metapipe}} = t_{\text{load}}(\text{Tile 0}) + 10 \times t_{\text{stencil}} + t_{\text{store}}(\text{Tile 9}) = 0.1 + 10 \times 0.25 + 0.1 = \mathbf{2.7\text{ 秒}}
    $$
    单凭调度模式从 `LOOP` 切为 `METAPIPE`，硬件丝毫未改即斩获 **$1.67\times$** 提速。

---

### 2.3 GPU/CUDA 微架构剖析与算子融合硬件选型（Problem 4 & Practice 3–4）

这一组三道题（正式计分题 Problem 4 与高含金量练习题 Practice 3、4）直击 CS149 考试中最易失分的三大微架构定量分析：**SIMT 均匀谓词与长尾循环分化**、**稳态多 Warp 延迟隐藏的严格构造**，以及**算子融合跨 Roofline 拐点逆转硬件选型**。

<div class="formula-card" markdown="1">
<div class="box-label">核心法则 · SIMT 分化判定与稳态多 Warp 延迟隐藏下界</div>

1. **SIMT 分支分化 vs 循环长度分化**：
   - 若条件表达式在任意时刻对同一 Warp 内所有活跃线程取值完全相同（如**统一循环变量** `i < 2`，或连续 32 个输入元素同号），硬件只走单条分支，**零分支分化**；
   - 若循环次数由每线程私有输入决定（如 `i < expValue`），整个 Warp 必须执行满 $\max_{t \in \text{warp}}(\text{expValue}_t)$ 轮，早退线程通过执行掩码屏蔽并空占 ALU 通道。
2. **多 Warp 稳态零停顿条件**：
   设单 Warp 完成一次 Kernel 执行共需 $C_{\text{active}}$ 个发射周期（含 $C_{\text{ld}}$ 个背靠背 Load 发射周期与 $C_{\text{rest}} = C_{\text{active}} - C_{\text{ld}}$ 个后续计算/存储周期），内存读延迟为 $L$ 周期（第 $k$ 周期发射的 Load 在第 $k + L$ 周期就绪）。在最后一条依赖 Load 发射完毕后，该 Warp 需静候 $L - 1$ 个周期才能发射首条计算指令，其最小周转周期为：
   $$
   T_{\text{turnaround}} = C_{\text{ld}} + (L - 1) + C_{\text{rest}} = C_{\text{active}} + L - 1
   $$
   因此单 SM 要在稳态下**永不停顿**，至少需要的并发 Warp 上下文数为：
   $$
   W_{\min} = \left\lceil \frac{T_{\text{turnaround}}}{C_{\text{active}}} \right\rceil = \left\lceil \frac{C_{\text{active}} + L - 1}{C_{\text{active}}} \right\rceil
   $$

</div>

#### Problem 4（A–C）完整推导：CUDA `sortOfExp` 分化、带宽占比与延迟隐藏

硬件规格：1 GHz、8 个 SM 核心、32 宽 SIMD、每 SM 仅 1 个 Warp（32 线程上下文），每周期可对整个 Warp 发射 1 条指令（算术、Load 或 Store 均占 1 周期；循环递增与 `if (i < 2)` 判定“免费”）。输入数组 `inputExps` 每 8 个连续元素中至少包含一个 `8`。

- **4A（每个 Warp 完成执行所需的总周期数）**：
  逐条清点 Warp 指令流：
  1. `int expValue = inputExps[threadId];` $\to$ **1 周期**（Load）；
  2. `float baseValue = inputValues[threadId];` $\to$ **1 周期**（Load）；
  3. `for (int i = 0; i < expValue; i++)`：
     - **循环轮数**：每个 32 线程 Warp 包含 4 组连续 8 元素，必至少含 1 个 `expValue == 8` 的线程，故整个 Warp 必须完整运行 **8 轮**（`i = 0, 1, ..., 7`）；
     - **关键排雷（`if (i < 2)` 零分化！）**：循环变量 `i` 对 Warp 内全部 32 个线程**严格一致**！在 `i = 0, 1` 时所有活跃线程统一走 `result *= 2.0f`（1 周期）；在 `i = 2..7` 时所有活跃线程统一走 `result *= 4.0f`（1 周期），**绝不会同时执行两条分支**！加上每轮 1 次 `result *= baseValue`（1 周期），每轮固定消耗 **2 周期**，8 轮共 $8 \times 2 = \mathbf{16\text{ 周期}}$；
  4. `resultValues[threadId] = result;` $\to$ **1 周期**（Store）。
  - **单 Warp 总周期数** $= 2 + 16 + 1 = \mathbf{19\text{ 周期}}$。（如果误判 `if (i < 2)` 分化，会误算成 $2 + 8 \times 3 + 1 = 27$ 周期！）

- **4B（假设单 Warp 需 30 周期，0 延迟、32 GB/s 带宽：瓶颈判定与等待内存时间占比）**：
  - 单 Warp 片外流量：32 线程 $\times$（读 4 B `int` + 读 4 B `float` + 写 4 B `float`）$= 32 \times 12 = \mathbf{384\text{ B/warp}}$。
  - 8 个 SM 在 100% 满载计算时，每 30 ns 完成 8 个 Warp，所需峰值带宽为：
    $$
    \text{BW}_{\text{req}} = \frac{8 \times 384\text{ B}}{30\text{ ns}} = \frac{3{,}072}{30}\text{ GB/s} = \mathbf{102.4\text{ GB/s}}
    $$
  - 实际显存带宽仅 $32\text{ GB/s} < 102.4\text{ GB/s}$，因此程序严格**内存带宽受限（Memory-bound）**！
  - GPU 有效计算利用率 $= \frac{32}{102.4} = \frac{5}{16} = \mathbf{31.25\%}$，故 GPU **等待内存的时间占比**为：
    $$
    f_{\text{wait}} = 1 - \frac{5}{16} = \frac{11}{16} = \mathbf{68.75\%}
    $$

- **4C（单 Warp 30 周期，无限带宽、75 周期 Load 延迟、Store 零停顿：永不停顿所需最少上下文数）**：
  - 追踪单个 Warp 的精确依赖：Cycle 0 发射 Load 1（Cycle 75 就绪），Cycle 1 发射 Load 2（Cycle 76 就绪），二者之后必须等待 $76 - 2 = \mathbf{74\text{ 周期}}$ 才能于 Cycle 76 发射首条依赖 `baseValue` 的算术指令，再连续执行剩余 $30 - 2 = 28$ 周期完成全部指令（总周转 $2 + 74 + 28 = 104$ 周期）。
  - 代入稳态公式：$W_{\min} = \lceil 104 / 30 \rceil = \lceil 3.467 \rceil = \mathbf{4\text{ 个 Warp}}$（等价于 **$4 \times 32 = \mathbf{128\text{ 个 CUDA 线程执行上下文}}$**）。
  - **严密性验证（显式构造 120 周期无气泡稳态排程表）**：

```text
4 个 Warp 按 30 周期相位交错，构成周期为 120 的零停顿稳态循环：
Cycle   0..1  : W0 发射 2 Loads  (就绪于 Cycle 76)
Cycle   2..29 : W1 执行 28 Comp+Store (其 Load 已于上轮 Cycle 30..31 发射，早已就绪！)
Cycle  30..31 : W1(新) 发射 2 Loads (就绪于 Cycle 106)
Cycle  32..59 : W2 执行 28 Comp+Store (就绪于上轮 Cycle 136 → 本轮 Cycle 16，早已就绪！)
Cycle  60..61 : W2(新) 发射 2 Loads (就绪于 Cycle 136)
Cycle  62..89 : W3 执行 28 Comp+Store
Cycle  90..91 : W3(新) 发射 2 Loads
Cycle  92..119: W0 执行 28 Comp+Store (92 >= 76，提前 16 周期就绪！零停顿！)
--------------------------------------------------------------------------------
反证 3 个 Warp 为何必然停顿：周期 90 时，W0 在 Cycle 0..1 发 Load 后，其余 2 个 Warp
合计仅能填满 2 × 30 = 60 周期（Cycle 2..61），Cycle 62..75 出现 14 周期硬件死等！
```

#### Practice Problem 3（A–F）完整推导：PKPU2.0 元宇宙 GPU 架构优化决策

PKPU2.0 规格：16 核（SM）@ 1 GHz，32 宽 Warp，每核 256 线程上下文（8 Warps），每核每周期执行 1 条 32 宽单精度浮点指令（含加、乘、比较；整数与 Load/Store 免费）。输入数组呈 `[1..32, -1..-32, 1..32, -1..-32, ...]` 周期模式，每线程读 `X[idx]`（4 B）、写 `Y[idx]`（4 B）。

- **A（峰值浮点算力）**：$16\text{ cores} \times 1\text{ GHz} \times 32\text{ lanes} = \mathbf{512\text{ GFLOPS}}$。
- **B（是否存在指令流分化？）**：**否（NO）**。Warp 由 32 个连续编号线程组成，偶数 Warp 全部读取 `1.0..32.0` 统一进入 `if`（`f1`），奇数 Warp 全部读取 `-1.0..-32.0` 统一进入 `else`（`f2`），任意 Warp 内部 **100% 路径一致，零分化**。
- **C（算术强度，单位：PKPU2.0 浮点周期 / 字节）**：
  - 按 Warp 粒度核算：浮点周期 $= 1\text{ (`2.0*val`)} + 1\text{ (`val2 > 0.0`)} + 14\text{ (`f1` 或 `f2`)} = \mathbf{16\text{ cycles/warp}}$；
  - 访存字节数 $= 32 \times (4\text{ B load} + 4\text{ B store}) = \mathbf{256\text{ B/warp}}$；
  - 算术强度 $= \frac{16}{256} = \mathbf{\frac{1}{16}\text{ cycles/byte}}$（等价于 $\frac{16 \times 32}{256} = 2.0\text{ FLOPs/byte}$）。
- **D（50 周期 Load 延迟，能否完全隐藏？）**：**能（YES）**。单 Warp 含 16 周期计算，隐藏 50 周期延迟需 $1 + \lceil 50 / 16 \rceil = \mathbf{5\text{ 个 Warp}}$（160 线程）；每核拥有 **8 个 Warp**（其余 7 个 Warp 提供 $7 \times 16 = 112 \gg 50$ 周期有效工作），完全隐藏访存延迟。
- **E（128 GB/s 带宽下的瓶颈与利用率）**：
  - 16 核满载速率为 $16\text{ Gcycles/s}$，由 $\text{AI} = 1/16\text{ cyc/B}$（每周期消耗 16 B）得满载所需带宽 $\text{BW}_{\text{req}} = 16 \times 16 = \mathbf{256\text{ GB/s}} > 128\text{ GB/s}$。
  - 因此为**带宽受限**，核心利用率 $= \frac{128}{256} = \mathbf{50\%}$（实测 $256\text{ GFLOPS}$）。
- **F（四选一架构升级方案与加速比）**：
  - **(a) 上下文翻倍至 16 Warps**：$1\times$（延迟早已 100% 隐藏，无法缓解带宽墙）；
  - **(b) 内存带宽增至 3 倍（384 GB/s）**：$384 > 256\text{ GB/s}$，瓶颈翻转为计算受限，利用率从 $50\%$ 跃升至 $100\%$ $\implies$ **$\mathbf{2\times}$ 加速（唯一最优解！）**；
  - **(c) 增加可装下 1/2 数组的缓存**：$1\times$（流式访问冷启动且每个元素仅读写一次，零时间复用）；
  - **(d) Warp 宽度翻倍至 64**：$1\times$（**双重反效果**：不仅仍被 128 GB/s 带宽锁死，更致命的是 64 宽 Warp 恰好横跨 32 个正数与 32 个负数，凭空制造出 **100% 组内分支分化**，单 Warp 周期从 16 暴涨至 30！）。

#### Practice Problem 4 完整推导：算子融合跨越 Roofline 拐点与硬件选型逆转

数组规模 $N = 10^7$（单数组 $40\text{ MB} \gg 16\text{ MB}$ 缓存），需在两台同价机器中选型：
- **Computer A**：4 核 1 GHz，4 宽 SIMD $\implies$ **16 GFLOPS**，**192 GB/s**，机器平衡点 $\text{AI}_{\text{ridge}, A} = \frac{16}{192} = \frac{1}{12} \approx \mathbf{0.0833\text{ FLOPs/B}}$；
- **Computer B**：4 核 1 GHz，8 宽 SIMD $\implies$ **32 GFLOPS**，**128 GB/s**，机器平衡点 $\text{AI}_{\text{ridge}, B} = \frac{32}{128} = \mathbf{0.25\text{ FLOPs/B}}$。

1. **为什么未融合代码会诱导错误选型？**
   原代码逐个调用库函数，6 个二元算子每次 2 读 1 写（12 B）+ 1 次全局求和（4 B），总流量高达 **$88\text{ B/elem}$**，总算量仅 **7 FLOPs/elem**，算术强度仅 $\text{AI}_{\text{orig}} = \frac{7}{88} \approx \mathbf{0.0795} < 0.0833$！在未融合基线下，两台机器全部受带宽卡死，Computer A（$192 \times 0.0795 = 15.3\text{ GFLOPS}$）反而领先 Computer B（$10.2\text{ GFLOPS}$）。
2. **依赖分析与最优两趟算子融合**：
   第 4 步 `x = sum(tmp2) / N` 是**跨全部元素的全局规约**，后续 `if (x > 10.0)` 必须等全局均值算完后才能判定，因此最少需拆为**两趟并行向量化循环**（不可省略中间数组 `tmp3`，因其体积 $40\text{ MB} > 16\text{ MB}$ 缓存）：

```cpp
// Pass 1：多核 OpenMP + 8 宽 SIMD 融合算子 1~4，消除 tmp1、tmp2 落盘；每线程局部规约避免原子锁争用
double global_sum = 0.0;
#pragma omp parallel for reduction(+:global_sum) simd
for (int i = 0; i < N; i++) {
    float s1 = src1[i], s2 = src2[i], s3 = src3[i]; // 读 12 B
    float t1 = s1 + s2;                             // Op 1
    float t2 = t1 * s3;                             // Op 2
    tmp3[i]  = t2 * s1;                             // Op 3 + 写 4 B
    global_sum += t2;                               // Op 4（寄存器累加，零内存写）
}
float x = (float)(global_sum / N);

// Pass 2：按分支融合算子 5~7 或 8~10，全部中间值留驻向量寄存器
if (x > 10.0f) {
    #pragma omp parallel for simd
    for (int i = 0; i < N; i++) {
        float t3 = tmp3[i], s1 = src1[i];           // 读 8 B
        float t1 = t3 * s1;                         // Op 5
        float t2 = s1 + t1;                         // Op 6
        dst[i]   = s1 + t2;                         // Op 7 + 写 4 B
    }
} else {
    #pragma omp parallel for simd
    for (int i = 0; i < N; i++) {
        float t3 = tmp3[i], s2 = src2[i];           // 读 8 B
        float t1 = t3 + s2;                         // Op 8
        float t2 = s2 * t1;                         // Op 9
        dst[i]   = s2 * t2;                         // Op 10 + 写 4 B
    }
}
```

3. **算术强度跃升与最终采购决策**：
   - 总流量 $= (12 + 4) + (8 + 4) = \mathbf{28\text{ B/elem}}$（暴降 $68\%$！），总算量保持 **7 FLOPs/elem**：
     $$
     \text{AI}_{\text{fused}} = \frac{7\text{ FLOPs}}{28\text{ B}} = \mathbf{0.25\text{ FLOPs/byte}}
     $$
   - **选型对比**：
     - **Computer A**：$0.25 > 0.0833$，被算力封顶于 **16 GFLOPS**（耗时 $4.375\text{ ms}$）；
     - **Computer B**：$0.25 == 0.25$，**恰好同时打满 32 GFLOPS 算力与 128 GB/s 带宽**（耗时 $2.1875\text{ ms}$）！
   - **结论**：选择 **Computer B**，端到端速度达到 Computer A 的整整 **$2\times$**！
   - *进阶排雷（为何不选单趟投机或重计算？）*：单趟同时算完两个分支需要 $10\text{ FLOPs/elem}$，在已打满 32 GFLOPS 的 Computer B 上反而会把耗时拖慢至 $10/32$（减速 $43\%$）；而 Pass 2 重读 `src1, src2, src3` 重算 `tmp3` 不仅总流量仍是 $12 + 16 = 28\text{ B}$ 毫无收益，还白白多算 3 FLOPs。两趟融合即为理论全局最优！

---

### 2.4 数据并行原语、异步乱序通信与异构系统设计（Practice 1, 2, 5）

#### Practice Problem 1（A–B）：数据并行最大段长（`exclusive_scan` + 树规约）

核心技巧与 [Lecture 08：Stream Compaction](../lec08-dataparallel/) 一脉相承：**用 `exclusive_scan(flags)` 为每个段分配紧致索引，再借哨兵元素统一消除末段特判**。

- **1A（`segment_sizes`）**：对 `flags` 做前缀和得到 `seg_id`，则每个 `flags[i] == 1` 处的 `seg_id[i]` 正好是该段的编号，总段数 `*num_segs = seg_id[N - 1] + flags[N - 1]`。将所有段起始下标散射至 `seg_starts`，在末尾补入哨兵 `seg_starts[*num_segs] = N`，最后一次并行差分即得全部段长：

```cpp
void scatter_starts(int* flags, int* seg_id, int* seg_starts) {
    if (flags[id] == 1) seg_starts[seg_id[id]] = id;
}

void compute_diffs(int* seg_starts, int* seg_sizes) {
    seg_sizes[id] = seg_starts[id + 1] - seg_starts[id];
}

void segment_sizes(int N, int* flags, int* num_segs, int* seg_sizes) {
    int seg_id[N];
    int seg_starts[N + 1];
    exclusive_scan(N, flags, seg_id);
    *num_segs = seg_id[N - 1] + flags[N - 1];
    scatter_starts<<<N>>>(flags, seg_id, seg_starts);
    seg_starts[*num_segs] = N; // 哨兵优雅统一处理最后一段长度！
    compute_diffs<<<*num_segs>>>(seg_starts, seg_sizes);
}
```

- **1B（$O(\lg M)$ 跨度、$O(M)$ 工作高效 `largest_segment_size`）**：利用段数 $M = \text{num\_segs}$ 为 2 的幂次，采用折半步长并行树规约，共 $\log_2 M$ 轮，总比较次数 $\frac{M}{2} + \frac{M}{4} + \dots + 1 = M - 1 = O(M)$：

```cpp
void max_reduce_step(int* arr, int stride) {
    int a = arr[id], b = arr[id + stride];
    arr[id] = (a > b) ? a : b;
}

int largest_segment_size(int N, int* flags) {
    int num_segs;
    int seg_sizes[N];
    segment_sizes(N, flags, &num_segs, seg_sizes);
    for (int stride = num_segs / 2; stride >= 1; stride /= 2) {
        max_reduce_step<<<stride>>>(seg_sizes, stride);
    }
    return seg_sizes[0];
}
```

#### Practice Problem 2：高延迟乱序网络的异步消息乒乓

面对高延迟、支持任意在途消息且**可能乱序投递**的网络，高性能且正确的实现必须守住三条铁律：
1. **最大化在途并行度**：Thread A 一次性发起全部 `COUNT` 个 `asyncSend` **以及**全部 `COUNT` 个 `asyncRecv`；Thread B 一次性挂起全部 `COUNT` 个 `asyncRecv`，消除逐条往返串行延迟；
2. **随到随回的流式回传**：Thread B 轮询所有接收句柄，**任意一条消息完成即刻触发回传 `asyncSend`**，不必死等全部 `COUNT` 条收齐再发回；
3. **乱序集合校验与生命周期安全**：绝不可按数组下标比对 `inValues[i] == outValues[i]`！必须经排序或哈希集合校验两集合完全相等（题目保证 `randomInt()` 返回值互异）；且两线程退出前必须确认所有 `sentHandles` 完成，防止函数返回销毁栈数组时底层 DMA 仍在读取悬空内存！

```cpp
void threadA() {
    int outValues[COUNT], inValues[COUNT];
    HANDLE sentHandles[COUNT], recvHandles[COUNT];

    // 1. 一次性扇出全部发送与接收请求，充分打满高延迟网络管道
    for (int i = 0; i < COUNT; i++) {
        outValues[i]   = randomInt();
        sentHandles[i] = asyncSend(&outValues[i]);
        recvHandles[i] = asyncRecv(&inValues[i]);
    }

    // 2. 等待所有发送完成（保 outValues 生命周期）与所有回传接收完成
    for (int i = 0; i < COUNT; i++) {
        while (!testSendDone(sentHandles[i])) {}
        while (!testRecvDone(recvHandles[i])) {}
    }

    // 3. 乱序集合一致性校验（排序后逐项核对，或用 std::unordered_set）
    std::sort(outValues, outValues + COUNT);
    std::sort(inValues, inValues + COUNT);
    for (int i = 0; i < COUNT; i++) {
        if (outValues[i] != inValues[i]) return;
    }
    printf("DONE\n");
}

void threadB() {
    int buf[COUNT];
    HANDLE recvHandles[COUNT], sendHandles[COUNT];
    bool forwarded[COUNT] = {false};

    // 1. 提前挂起全部异步接收
    for (int i = 0; i < COUNT; i++)
        recvHandles[i] = asyncRecv(&buf[i]);

    // 2. 乱序感知：任意消息到达即刻异步回传，最大化双向重叠
    int numForwarded = 0;
    while (numForwarded < COUNT) {
        for (int i = 0; i < COUNT; i++) {
            if (!forwarded[i] && testRecvDone(recvHandles[i])) {
                sendHandles[i] = asyncSend(&buf[i]);
                forwarded[i]   = true;
                numForwarded++;
            }
        }
    }

    // 3. 确保所有回传发送完毕后再释放栈空间 buf[]
    for (int i = 0; i < COUNT; i++)
        while (!testSendDone(sendHandles[i])) {}
}
```

#### Practice Problem 5（A–D）：异构多核狗仔相机（打破 Amdahl 墙与跨帧批处理节能）

实时约束：每 $500\text{ ms}$ 到达一帧视频，单帧必须在其到达后 $500\text{ ms}$ 内完成 `detect_face` + 100 次 `match_face`（全部执行完）。核心资源表：`C1`（固定功能，成本 1，`detect_face` 100 ms）、`C2`（通用核，成本 1，`detect_face` 400 ms，`match_face` 20 ms）。

- **5A（仅用 `C2` 核满足 500 ms 实时约束）**：
  - 1 颗 `C2` 执行 `detect_face` 耗 **400 ms**，仅余 $500 - 400 = \mathbf{100\text{ ms}}$ 执行 100 次 `match_face`（总工作量 $100 \times 20 = 2{,}000\text{ ms}$）。
  - 至少需要 $\frac{2{,}000\text{ ms}}{100\text{ ms}} = \mathbf{20\text{ 颗 C2 核心}}$（总芯片资源成本 = **20**）。
- **5B（为何老板要求 $10\times$ 加速完全合理？）**：
  - 团队套用 Amdahl 定律算出 $2400 / 400 = 6\times$ 上界时，隐含了一个**错误的同构假设**——“串行部分 `detect_face` 恒定耗时 400 ms 无法缩短”。
  - 一旦引入异构专用固定功能核 **C1**，串行部分 `detect_face` 直接被加速 $4\times$ 压缩至 **100 ms**！此时系统全新的理论加速比上界跃升为 $\frac{2{,}400\text{ ms}}{100\text{ ms}} = \mathbf{24\times} \gg 10\times$（只需 1 颗 `C1` + 15 颗 `C2`，总耗时 $100 + 2000/15 \approx 233\text{ ms} < 240\text{ ms}$，即稳超 $10\times$！）。
- **5C（`C1` + `C2` 混合最小资源方案）**：
  - 部署 **1 颗 `C1`** 执行 `detect_face`（耗 **100 ms**），为 `match_face` 释放出长达 $500 - 100 = \mathbf{400\text{ ms}}$ 的充裕预算！
  - 仅需 $\frac{2{,}000\text{ ms}}{400\text{ ms}} = \mathbf{5\text{ 颗 C2 核心}}$ 即可按时完成全部比对。
  - 总资源成本 $= 1 + 5 = \mathbf{6}$ 单位资源——相比纯 `C2` 方案的 20 单位，**节省 14 单位资源（硬件开销暴降 70%）**！
- **5D（放宽延迟至 1500 ms，利用 4 张人脸缓存使能效翻倍）**：
  - **核心改造（跨帧批处理 Batching + 循环交换 Loop Interchange）**：每 500 ms 到一帧，允许将**连续 2 帧**凑成一批处理。`C1` 在每帧到达时照常立即完成人脸检测；随后把匹配循环**内外颠倒**——外层遍历 100 张数据库人脸（每次加载 1 至 4 张常驻缓存），内层立即用已入缓存的同一张数据库人脸**同时匹配当前批次内的 2 张视频人脸**！
  - **能效收益**：每处理 2 帧视频仅从片外主存加载 **1 遍** 100 张数据库人脸，主导整机功耗的 DRAM 加载流量减半 $\implies$ **能效提升约 $2\times$**！
  - **严格延迟与稳态排程核验（基于 5C 的 `1 C1 + 5 C2` 芯片）**：
    - `frame0` 于 $t = 0$ 到达（死线 $1500\text{ ms}$），`C1` 于 $[0, 100]$ 检测完毕；
    - `frame1` 于 $t = 500\text{ ms}$ 到达（死线 $2000\text{ ms}$），`C1` 于 $[500, 600]$ 检测完毕；
    - 5 颗 `C2` 在 $t = 600\text{ ms}$ 启动批匹配（2 帧共 $4{,}000\text{ ms}$ 工作量 $/ 5 = 800\text{ ms}$），于 **$t = 1400\text{ ms}$** 同时输出两帧结果！
    - 验证死线：`frame0` 延迟 $1400 \le 1500\text{ ms}$，`frame1` 延迟 $900 \le 1500\text{ ms}$；下一批（`frame2` 于 $t=1000$、`frame3` 于 $t=1500$）在 `C1` 上于 $[1000,1100]$ 与 $[1500,1600]$ 独立完成检测，`C2` 于 $[1600, 2400]$ 完成匹配（`frame2` 延迟 $1400 \le 1500\text{ ms}$），**稳态可持续零积压**！

<div class="callout" markdown="1">
<strong>WA3 终极考场防坑速查表（5 条红线）</strong>
<ol>
<li><strong>Line Buffer 死锁与并发双陷阱</strong>：$K$-tap 垂直滤波最小行数为 $K+1$（非 $K$）；由于 `deqline()` 在未满时阻塞，最后一轮循环（<code>j == HEIGHT - 1</code>）绝不可调用 `deqline()`。</li>
<li><strong>2D 分块只降带宽、必增算量</strong>：先判断基线处于 Roofline 哪一侧！计算受限时做 2D 分块是负优化；只有带宽受限或能耗受限时才产生正收益。</li>
<li><strong><code>METAPIPE</code> 内存总线必须合并读写</strong>：单内存接口芯片上，稳态启动间隔是 $\max(t_{\text{comp}},\, t_{\text{load}} + t_{\text{store}})$，绝不能把 `LOAD` 与 `STORE` 当成独立无竞争的两条总线！</li>
<li><strong>CUDA 分化盯紧“是否全 Warp 统一”</strong>：循环变量条件（如 `i < 2`）零分化；而循环次数 `i < expValue` 按 Warp 内最大值拉齐；加宽 SIMD（32 $\to$ 64）若跨过输入周期边界反而会凭空制造分化。</li>
<li><strong>异步通信与多线程隐藏的两个隐蔽点</strong>：异步函数返回前务必确认所有 `asyncSend` 完成以防栈内存悬空；多 Warp 延迟隐藏务必用稳态周期排程核验 $\lceil (C_{\text{active}} + L - 1) / C_{\text{active}} \rceil$。</li>
</ol>
</div>

---

## 三、互动实验与高阶工程自测思考题

### 3.1 互动实验：直观验证“同构 Amdahl 墙”与宽 SIMD 硬件选型

借助下方内置的 **多核 $\times$ SIMD 联合加速计算器**，亲手复现 WA3 中两道核心架构题的定量直觉：
1. **复现 Practice Problem 5（同构 Amdahl 墙）**：将可并行比例 `p` 调至 `83%`（对应原版 `C2` 上 `match_face` 占 $2000/2400 = 83.3\%$），把核心数 `C` 一路拉到 `64`，观察加速比如何死死锁死在 **$6\times$** 之下；随后将 `p` 调升至 `95%`（对应 `C1` 将串行部分大幅压缩后的有效串行占比），立刻见证理论上限瞬间打开至 **$20\times$**！
2. **复现 Practice Problem 4（Computer A vs Computer B）**：设定 `p = 100%`、`C = 4`，分别将 `W` 从 `4`（Computer A，总并行度 $16\times$）拨至 `8`（Computer B，总并行度 $32\times$），体会为何只有经过两趟算子融合将 $\text{AI}$ 抬升至 $0.25$ 解除带宽封印后，翻倍的 SIMD 宽度才能真正兑现为 $2\times$ 端到端加速。

<div data-widget="cs149-amdahl-simd"></div>

### 3.2 高阶工程变式自测题（点击展开完整推导）

下面 4 道进阶变式题在 WA3 原题基础上改变了硬件参数、滤波窗口或输入分布，专门检验你是否真正掌握了第一性原理而非死记硬背原题数字：

<details class="problem-details">
<summary>自测题 1（Line Buffer 边界变式）：5-tap 垂直滤波与非对称速率下的缓冲设计</summary>
<div class="details-body" markdown="1">

**题目**：在 Problem 1 中，若将水平与垂直滤波器均改为 **5-tap**（权重数组长度为 5，输入维度 $(W+4)\times(H+4)$）：
1. 在原版 `LINEBUFF` 语义下，保持稳态双线程并发且最小化片上存储，应分配多少行？Thread 2 的 `waitforrows(...)` 参数与防死锁 `if (j < ...)` 条件各应如何修改？
2. 若 Thread 1（水平模糊）的像素生成速度是 Thread 2（垂直模糊）消费速度的 **2 倍**，把 `LINEBUFF` 从最小行数再加倍到 12 行，能否提升端到端吞吐量？请从队列稳态角度严格解释。

**完整分步推导**：

1. **5-tap 最小行数与边界保护**：
   - 消费者每算 1 行输出需同时访问 $K = 5$ 行完整数据（槽位 `0..4`）；为了在消费这 5 行时允许生产者并发写入下一行，由最小行数定理需分配 $K + 1 = \mathbf{6\text{ 行}}$（`LINEBUFF<float> line_buf[6][WIDTH]`）。
   - Thread 1 循环范围为 `j = 0 .. HEIGHT + 3`（共产出 $H + 4$ 行）。
   - Thread 2 每轮先调用 `line_buf.waitforrows(5)`，内层遍历 `jj = 0..4`，末尾防死锁保护条件依然是 **`if (j < HEIGHT - 1) line_buf.deqline();`**（因为计算 `j = HEIGHT - 1` 时读取的是最后 5 行 $H-1 \dots H+3$，之后再无新行入队）。

2. **非对称速率下盲目扩容缓冲区的无效性**：
   - **不能提升稳态吞吐量！** 稳态吞吐量永远受限于流水线中最慢的瓶颈级（本题为消费速率较慢的 Thread 2）。
   - 当生产速率 $2r >$ 消费速率 $r$ 时，无论片上缓冲区是 6 行还是 12 行，只需极短的冷启动时间缓冲区就会被填满；此后 Thread 1 仍会被 `enq()` 施加**背压（Backpressure）**，被迫降速至与 Thread 2 相同的速率 $r$。在稳定速率流水中，超出 $K + 1$ 的额外行数只浪费片上 SRAM 面积，对吞吐零增益（额外缓冲仅在两级瞬时速率存在**随机抖动**时才起平抑作用）。

</div>
</details>

<details class="problem-details">
<summary>自测题 2（2D 分块 Halo 临界平衡点）：原版已带宽受限时，C=8 为何依然可能变慢？</summary>
<div class="details-body" markdown="1">

**题目**：考察 Problem 2 的双 $5 \times 5$ 盒式卷积（$F = 5$）。现将其运行在一台机器平衡点为 **$B = 20\text{ ops/element}$**（例如峰值算力 $20\text{ Gops/s}$、主存带宽 $1\text{ Gelem/s}$）的处理器上。
1. 判断原版两趟卷积（Problem 2A）在该机器上是计算受限还是带宽受限？每像素耗时多少？
2. 若套用 Problem 2C 的 2D 分块代码（假设缓存足以保证 `input` 每元素仅从 DRAM 读 1 次，故分块后总流量为 2 elements/px），分别验证 $C = 8$、$C = 9$ 与 $C = 16$ 相对原版是**加速还是减速**，并求出实现严格正加速的最小整数块长 $C_{\min}$！

**完整分步推导**：

1. **原版基线性能**：
   - 原版每像素算量 $2 \times 5^2 = 50\text{ ops}$，片外流量 $4\text{ elements/px}$，算术强度 $\text{AI}_{\text{orig}} = 12.5\text{ ops/elem} < B = 20$，因此**严格带宽受限**！
   - 每像素耗时 $= \max\!\left(\frac{50}{20},\; \frac{4}{1}\right) = \max(2.5,\; 4.0) = \mathbf{4.0\text{ ns/px}}$。

2. **分块后临界块长求解与反直觉陷阱**：
   - 分块后片外流量减半至 $2\text{ elements/px}$（带宽耗时降至 $2.0\text{ ns/px}$），但每像素算量膨胀为 $25\left[1 + (1 + 4/C)^2\right]$。
   - 欲使分块严格快于原版的 $4.0\text{ ns/px}$，其计算耗时必须严格低于 $4.0\text{ ns/px}$：
     $$
     \frac{25\left[1 + \left(1 + \frac{4}{C}\right)^2\right]}{20} < 4.0 \iff \left(1 + \frac{4}{C}\right)^2 < 2.2 \iff \frac{4}{C} < \sqrt{2.2} - 1 \approx 0.48324 \iff C > 8.277
     $$
   - 故实现严格正加速的最小整数块长为 **$\mathbf{C_{\min} = 9}$**！逐一验算：
     - **$C = 8$**：算量 $81.25\text{ ops/px}$，耗时 $\frac{81.25}{20} = \mathbf{4.0625\text{ ns/px}} > 4.0\text{ ns/px}$！即便原版是带宽受限的，过小的块长仍因 Halo 重算过重而**反向越过算力红线导致净减速**；
     - **$C = 9$**：算量 $25[1 + (13/9)^2] \approx 77.16\text{ ops/px}$，耗时 $\mathbf{3.858\text{ ns/px}}$（开始实现 $1.04\times$ 正加速）；
     - **$C = 16$**：算量 $25[1 + (20/16)^2] = 64.0625\text{ ops/px}$，耗时 $\mathbf{3.203\text{ ns/px}}$（斩获 $1.25\times$ 实质加速）。

</div>
</details>

<details class="problem-details">
<summary>自测题 3（`METAPIPE` 瓶颈反转）：算力翻倍后为何加速比远不到 2×？</summary>
<div class="details-body" markdown="1">

**题目**：在 Problem 3（$N = 1000$，保留 `STORE_TILE(A)`）中，芯片架构师将片上峰值算力从 **10 MFLOPS 翻倍至 20 MFLOPS**，但片外内存带宽维持 **10 MB/s** 不变。
1. 分别计算普通融合循环（3C）与 `METAPIPE` 版本（3E）的新执行时间；
2. 解释为何片上算力翻倍后，`METAPIPE` 版本相对原 10 MFLOPS 芯片（1.10 s）的加速比远低于 $2\times$？

**完整分步推导**：

1. **新硬件单 Tile（4 KB，11 kFLOPs）阶段耗时**：
   - `LOAD_TILE`：$0.4\text{ ms}$；`STORE_TILE`：$0.4\text{ ms}$；共享内存端口总耗时维持 **$0.8\text{ ms/tile}$**；
   - 片上计算（`EXP` + `row_sum`）：$\frac{11{,}000\text{ FLOPs}}{20\text{ MFLOPS}} = \mathbf{0.55\text{ ms/tile}}$（较原版减半）。
   - **普通融合 `for` 循环**：$1000 \times (0.4 + 0.55 + 0.4) = \mathbf{1.35\text{ 秒}}$。
   - **`METAPIPE` 版本**：此时 $\max(t_{\text{comp}},\; t_{\text{load}} + t_{\text{store}}) = \max(0.55,\; 0.80) = \mathbf{0.80\text{ ms/tile}}$！流水线**从计算受限翻转为内存带宽受限**，总耗时约 **$1000 \times 0.8\text{ ms} \approx \mathbf{0.80\text{ 秒}}$**（含末 Tile 少量排空尾项约 $0.80055\text{ s}$）。

2. **加速比受限根因**：
   - 相对 10 MFLOPS 的 `METAPIPE`（$1.10\text{ s}$），算力翻倍仅换来 $\frac{1.10}{0.80} = \mathbf{1.375\times}$ 提速（远不及 $2\times$）。
   - 物理原因在于：共享内存端口承担了全矩阵 4 MB 读 + 4 MB 写 $= 8\text{ MB}$ 的刚性下界流量，在 10 MB/s 带宽下无论片上算力多强，端到端时间永远无法突破 $\frac{8\text{ MB}}{10\text{ MB/s}} = \mathbf{0.80\text{ s}}$ 的带宽天花板；片上计算引擎此时有 $(0.80 - 0.55)/0.80 = 31.25\%$ 的周期处于空转等数据状态。

</div>
</details>

<details class="problem-details">
<summary>自测题 4（CUDA `sortOfExp` 进阶）：输入预排序收益与单 Load 延迟隐藏不变性</summary>
<div class="details-body" markdown="1">

**题目**：围绕 Problem 4 的 `sortOfExp` Kernel：
1. 若 `inputExps` 中 $1 \dots 8$ 均匀随机分布，假设执行 Kernel 前输入数组已按 `expValue` **预先排序**（忽略排序本身开销），求每个 Warp 的平均执行周期数，以及相对未排序（19 周期/Warp）的理论计算加速比；
2. 回到 Problem 4C（总指令数仍为 30 周期/Warp，内存延迟 75 周期，无限带宽）：若将开头的 **2 条独立 Load** 合并为仅 **1 条 Load**（其余 29 周期全为计算与存储），零停顿所需的最小 Warp 上下文数会从 4 减少到 3 吗？请给出精确周期证明。

**完整分步推导**：

1. **输入预排序消除长尾循环分化**：
   - 在 $1024^3$ 个元素（$3.35 \times 10^7$ 个 Warp）按值排序后，除 7 个跨越取值边界的过渡 Warp 外，几乎每个 Warp 内全部 32 个线程拥有完全相同的 `expValue = k`（$k \in \{1, 2, \dots, 8\}$ 均匀分布）。
   - 取值为 $k$ 的统一 Warp 耗时 $2\text{ (Loads)} + 2k\text{ (Loop)} + 1\text{ (Store)} = 2k + 3$ 周期。
   - 由期望线性性（$\mathbb{E}[k] = \frac{1+8}{2} = 4.5$）：
     $$
     \mathbb{E}[\text{Cycles/Warp}] = 2 \times 4.5 + 3 = \mathbf{12\text{ 周期/Warp}}
     $$
   - 相对未排序的 19 周期，Warp 有效计算吞吐提升 $\frac{19}{12} \approx \mathbf{1.58\times}$！（这也是生产级 GPU 推理引擎如变长序列 Bucketing / 射线追踪 Ray Sorting 广泛采用“按工作量分桶排序”消除 SIMT 长尾气泡的数学本质。）

2. **单 Load 下的最小 Warp 数不变性证明**：
   - **不会减少，依然严格需要 4 个 Warp（128 线程上下文）！**
   - 追踪周期：Cycle 0 发射唯一 Load（Cycle 75 就绪），Cycles 1..74 停顿 **74 周期**，Cycles 75..103 执行剩余 29 周期指令，单 Warp 最小周转周期为 $1 + 74 + 29 = \mathbf{104\text{ 周期}}$——与双独立 Load 情形（$2 + 74 + 28 = 104$）**完全一致**！
   - 因为两条独立 Load 的延迟高度流水重叠：多发 1 条背靠背 Load 只把最终就绪时刻推迟 1 周期，同时把后续依赖计算缩短了 1 周期，两者精确抵消！3 个 Warp 最多覆盖 $2 \times 30 = 60 < 74$ 周期的停顿窗口，仍会产生 14 周期气泡，故最少仍需 $\lceil 104 / 30 \rceil = \mathbf{4\text{ 个 Warp}}$。

</div>
</details>

<div class="next-section" markdown="1">

攻克了 WA3 的专用片上缓冲、数据流元流水线与异构性能建模后，下一步建议立即前往 [Written Assignment 4：缓存一致性（MSI）、LL/SC、内存模型与无锁并发 →](../written4/)，把硬件优化视野从单卡吞吐推进至多核共享内存系统的正确性边界；若想亲手在真实 AI 加速器上编写显式 DMA 与双缓冲 Tile Kernel，可直接切入 [Lecture 11：专用 AI 硬件编程模型](../lec11-proghardware/) 或 [Asst 4：AWS Trainium2 NKI 源码精解](../lab-asst4-trainium2/)！

</div>
