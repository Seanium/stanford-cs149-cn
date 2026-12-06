本精学指南将带你穿透“AI 加速器很快”的表象，从**能耗账本、指令控制摊销公式、脉动阵列时空波前方程、显式片上 SRAM（SBUF/PSUM）硬件微架构以及可重构空间数据流**五个核心维度，建立硬件专用化的第一性原理直觉。这一讲在 Stanford CS149 课程体系中扮演着承上启下的关键枢纽：它解释了为什么前 8 讲极力优化的多核 CPU 与 SIMT GPU 依然会撞上能效墙，并直接为第 11 讲（NKI / Triton 分块张量编程）与 Asst 4（AWS Trainium2 实战）奠定硬件底层心智模型。

---

## 一、全栈定位与能效账本：通用架构为何天生低效？

在 Dennard 缩放定律终结之后，无论是无风扇手机 SoC 还是部署数十万张加速卡的 AI 超算集群，芯片都工作在严格的**热设计功耗（TDP）上限**下。将功率公式改写为性能表达式：

$$\text{Performance}\;\left(\frac{\text{Ops}}{\text{s}}\right) = \frac{\text{Power}_{\text{fixed}}\;(\text{W})}{E_{\text{op}}\;(\text{J}/\text{Op})}$$

这一公式揭示了一个冰冷的硬件事实：**在功耗预算固定时，提升算力的唯一杠杆就是压低单次操作的能耗 $E_{\text{op}}$**。

### 1. 通用处理器的双重能耗税：指令控制税 + 数据搬运税

根据 Mark Horowitz（ISSCC 2014，45nm 工艺基准）与 Bill Dally / Tom Olson 在本讲提供的量级数据，一次纯粹的算术逻辑运算本身廉价到几乎可以忽略，真正吞噬能量的是**把指令送进来**和**把数据搬过来**：

| 硬件操作类别 | 典型能耗（45nm / 讲义量级） | 相对单次 FP16 FMA（$\sim 1.5\text{ pJ}$）倍数 | 硬件耗能根源 |
| :--- | :---: | :---: | :--- |
| **INT8 乘加（MAC）** | $\sim 0.2\text{–}1\text{ pJ}$ | $\sim 0.13\text{–}0.67\times$ | 极短位宽组合逻辑翻转 |
| **FP16 乘加（FMA）** | $\sim 1.5\text{ pJ}$ | $1\times$ | 11-bit 尾数乘法器 + 对阶加法 |
| **FP32 / 广义浮点运算** | $\sim 4.6\text{–}20\text{ pJ}$ | $3\text{–}13\times$ | 24-bit 尾数乘法器（面积与能耗 $\propto W_M^2$） |
| **读 64-bit 局部 SRAM（1 mm）** | $\sim 26\text{ pJ}$ | $\sim 17\times$ | 位线/字线充放电 + 灵敏放大器 |
| **取指 + 译码 + 调度（单指令）** | $\sim 30\text{–}70\text{ pJ}$ | $20\text{–}45\times$ | I-Cache、TLB、uop 缓存、记分牌、多端口 RF 译码 |
| **读 64-bit LPDDR DRAM** | $\sim 1200\text{ pJ}$ | $\sim 800\times$ | 驱动片外 PCB 走线大电容 + DRAM 行激活 |

这就解释了 Hameed 等人（ISCA 2010）在 H.264 视频编码中的震撼发现：即便使用了 SIMD，真正执行算术运算的 **FU（Functional Units）** 仅消耗极小比例的能量，而 **IF（取指/I-Cache）、RF（寄存器堆）、Ctrl（流水线控制）、Pip（级间寄存器）与 D-\$（数据缓存）** 吃掉了超过 85%–90% 的功耗！

### 2. 指令控制开销摊销的精确数学推导

设前端取指、译码、发射与操作数控制的总开销为常数 $E_{\text{ctrl}}$，单次 FP16 乘加逻辑能耗为 $E_{\text{FMA}}$。当一条指令触发 $N_{\text{FMA}}$ 次乘加操作时，控制开销相对纯计算能耗的比例为：

$$\text{Control Overhead Ratio} = \frac{E_{\text{ctrl}}}{N_{\text{FMA}} \cdot E_{\text{FMA}}}$$

对照 Slide 32 给出的实测估算值，可以一眼看穿 Tensor Core 设计的数学本质：

1. **标量 FP16 FMA**（$N_{\text{FMA}} = 1$）：控制开销高达 **$2000\%$**（即 $E_{\text{ctrl}} \approx 20\,E_{\text{FMA}}$，每干 1 份算术活，要花 20 份电去解释“要干什么”）；
2. **4 维点积 DP4**（$N_{\text{FMA}} = 4$）：$2000\% / 4 = \mathbf{500\%}$，控制税缩减 4 倍，但依然是计算本身的 5 倍；
3. **$4\times 4$ 矩阵乘加 MMA**（$N_{\text{FMA}} = 4^3 = 64$）：$2000\% / 64 = 31.25\%$，再叠加矩阵块内寄存器数据复用，最终骤降至仅 **$\mathbf{27\%}$**！

当指令粒度进一步扩大到 TPU / Trainium 的 **$128\times 128$ 脉动阵列指令**（单条 `matrix_multiply` 指令可触发数百万次 MAC），前端控制能耗占比直接跌破 **$0.1\%$**。

![效率与可编程性权衡谱系（Slide 19，Pat Hanrahan 设计）：横向展示从通用 CPU、GPU（约 10 倍）、可编程 DSP、领域专用加速器 TPU（约 20 倍）、FPGA（约 50 倍待定）到固定功能 ASIC（100–1000 倍）的能效与编程难度权衡。](/assets/images/accelerators_s19.png)

### 3. 每 MAC 芯片面积与能耗的跨架构横向对比

| 架构层级 | 典型代表 | 控制/调度逻辑面积占比 | 片上算术阵列形态 | 相对每 MAC 面积开销 | 相对每 MAC 能耗（计算密集态） |
| :--- | :--- | :---: | :--- | :---: | :---: |
| **通用多核 CPU** | x86 / ARM 超标量核 | $>50\%$（分支预测、乱序重命名、大缓存） | 宽 SIMD（AVX-512） | $1\times$（基准最高） | $1\times$（基准最高） |
| **GPU SIMT 核心** | H100 FP32 CUDA Core | $\sim 20\text{–}25\%$（Warp 调度 + 256 KB 多端口 RF） | 32 宽 SIMT 管线 | $\sim 1/6$ | $\sim 1/10$ |
| **GPU Tensor Core** | A100/H100/B100 MMA | $\sim 5\text{–}10\%$（块级 MMA + TMA/TMEM） | 局部 $16\times 16$ 脉动/点积树 | $\sim 1/30$ | $\sim 1/30\text{–}1/50$ |
| **AI 领域专用加速器** | Google TPU / AWS Trainium | $<2\%$（粗粒度 CISC/VLIW，无乱序/无 Cache） | $128\times 128$ 脉动阵列 | $\sim 1/100$ | $\sim 1/50\text{–}1/100$ |
| **固定功能 ASIC** | 视频编解码 / Anton | 接近 $0\%$（硬件状态机固化） | 专用定制数据通路 | $\sim 1/500\text{–}1/1000$ | $\sim 1/100\text{–}1/1000$ |

<div class="callout" markdown="1">
**工程第一性原理总结**：CPU → GPU → Tensor Core → TPU/Trainium 的演进，本质上是两步持续的“减法”：第一步用**更粗粒度的张量原语**不断压缩指令控制税（$2000\% \to 500\% \to 27\% \to <0.1\%$）；第二步用**显式片上存储 + 空间数据直连**不断消除片外 DRAM 搬运税（$1200\text{ pJ} \to 26\text{ pJ} \to <0.2\text{ pJ}$ 邻近寄存器直传）。
</div>

---

## 二、数值格式与 NVIDIA Tensor Core 的四代演进：从 Warp 走向 TMEM 单线程

### 1. 为什么压缩尾数位宽会带来“平方级”硬件红利？

回顾 IEEE 浮点数公式 $(-1)^S \times (1 + M \times 2^{-W_M}) \times 2^{E - \text{bias}}$。在数字电路中，浮点乘法的核心硬件是一个 $(W_M + 1) \times (W_M + 1)$ 位无符号定点乘法器阵列，其**晶体管面积与翻转功耗近似随有效尾数位宽的平方缩放**：

$$\text{Area}_{\text{mult}} \propto (W_M + 1)^2, \qquad E_{\text{mult}} \propto (W_M + 1)^2$$

直接代入位宽即可算出惊人的硬件缩放比：
- **FP32**（$W_M = 23 \Rightarrow 24$-bit）：$24^2 = 576$；
- **FP16**（$W_M = 10 \Rightarrow 11$-bit）：$11^2 = 121$（乘法器面积缩小约 **$4.8\times$**）；
- **BF16**（$W_M = 7 \Rightarrow 8$-bit）：$8^2 = 64$（相比 FP32 缩小 **$9\times$**，却完整保留了 8 位指数与 $10^{-38}\text{–}10^{38}$ 动态范围，无需像 FP16 那样依赖复杂的 Loss Scaling 防止梯度下溢！）；
- **FP8 E4M3**（$W_M = 3 \Rightarrow 4$-bit）：$4^2 = 16$（相比 FP32 缩小 **$36\times$**！）；
- **FP8 E5M2**（$W_M = 2 \Rightarrow 3$-bit）：$3^2 = 9$（牺牲 1 位尾数换取与 FP16 相同的 5 位指数动态范围 $0\text{–}57344$，专门适配动态跨度极大的反向传播梯度）。

![数值数据格式位宽、动态范围与精度对比（Slide 33，Bill Dally）：展示 FP32、FP16、Int32/16/8、BF16 及 FP8（E4M3 与 E5M2）的符号位、指数位与尾数位分配，直观呈现精度与动态范围的工程权衡。](/assets/images/accelerators_s33.png)

### 2. AI 数据流图驱动 GPU 架构重构（A100 → H100 → B100）

![AI 模型本质上是数据流图（Slide 25）：上层多模态 AI 应用底层统一映射为 GEMM、Pooling、SoftMax 与残差 Sum 组成的有向无环计算图。](/assets/images/accelerators_s25.png)

观察 NVIDIA 四代数据中心 GPU（V100 → A100 → H100 → B100），Tensor Core 算力在整卡总算力中的占比已从 **50% 飙升至 98%**。这一飙升彻底改写了 GPU 的微架构瓶颈，催生了两个里程碑式的硬件革新：

#### 革新一：Hopper H100 的 TMA（Tensor Memory Accelerator）
在 A100 时代，将多维张量从 Global Memory 搬入 Shared Memory 需要整个 Warp 的 32 个线程用大量整数指令计算多维索引、做越界掩码判断并发起分散的 `cp.async`。Hopper 新增的 **TMA 单元**将整套逻辑彻底硬件化：
- 仅需**单个线程**提交一个包含张量基址、步长、块尺寸的 **Copy Descriptor**；
- TMA 硬件自主完成多维地址生成、边界自动补零、Swizzle 防 Bank Conflict 排布以及异步 DMA 搬运；
- 搬运完成后自动更新硬件 **mbarrier**，把宝贵的 SM 算术指令发射带宽完全释放给 Tensor Core。

#### 革新二：Blackwell B100 为何引入 TMEM 并宣告“No More Warps”？
在 H100 上，每个 SM 的 4 个 Tensor Core 与 SIMD 单元共享 256 KB 通用寄存器堆（RF）。当第五代 Tensor Core（B100）吞吐再度翻倍并迈向 FP4/FP8 时，**通用寄存器堆的读写带宽与功耗彻底撞墙**——继续通过 32 线程 Warp 从多端口 RF 给 Tensor Core 喂数既耗电又堵车。

Blackwell 的破局方案极具颠覆性：
1. 在 SM 内设立独立于通用寄存器堆之外的专用 **TMEM（Tensor Memory）** 累加存储，张量操作数直接位于 **SMEM + TMEM**；
2. 发射一条 `tcgen05.mma` 异步矩阵指令不再需要 32 个线程以 Warp 协同方式拼凑操作数，**仅需单个线程即可发射**（`tcgen05.alloc` → TMA `cp.async.bulk.tensor` + `mbarrier` → `tcgen05.mma` + `tcgen05.commit` → `tcgen05.fence`）。

这标志着 GPU 在内部微架构上已演化为一颗“**披着 SIMT 外壳的异步张量加速器**”，也解释了为何手动写传统 CUDA 越来越难，产业界全面转向 **CUTLASS / CuTe-DSL、Triton、ThunderKittens 与 Mosaic GPU** 等分块张量 DSL。

---

## 三、脉动阵列（Systolic Array）数据流深度推导：WS vs. OS

为了摆脱 GPU 依然残留的 Warp/SIMT 控制包袱，Google TPU 与 AWS Trainium 直接采用了**二维脉动阵列（2D Systolic Array）**作为核心矩阵引擎。

### 1. Weight-Stationary（权重驻留）微架构与逐拍波前图解

以讲义 Slides 52–58 中的 $4\times 4$ 权重驻留脉动阵列计算 $Y = W X$ 为例：每个处理单元 $\text{PE}(r, c)$（$r$ 为行号、$c$ 为列号，$0 \le r, c < N$）仅包含**极简固定逻辑**：1 个权重寄存器（及用于后台预加载的影子寄存器）、1 个乘加器（MAC）、1 个向右传递激活值的流水寄存器、1 个向下传递部分和的流水寄存器——**完全没有指令译码器、没有分支逻辑、没有多端口寄存器堆！**

```text
                    Weights FIFO（预加载权重，可借影子寄存器后台双缓冲）
                       │           │           │           │
                       ▼           ▼           ▼           ▼
   t=0: x0 ────►┌──────────┐┌──────────┐┌──────────┐┌──────────┐
                │ PE(0,0)  ││ PE(0,1)  ││ PE(0,2)  ││ PE(0,3)  │
                │ [ w00 ] ─┼► [ w10 ] ─┼► [ w20 ] ─┼► [ w30 ]  │  ──► 激活值 x 逐拍右移
                └────┬─────┘└────┬─────┘└────┬─────┘└────┬─────┘
                     ▼ psum      ▼ psum      ▼ psum      ▼ psum
   t=1: x1 ────►┌──────────┐┌──────────┐┌──────────┐┌──────────┐
                │ PE(1,0)  ││ PE(1,1)  ││ PE(1,2)  ││ PE(1,3)  │
                │ [ w01 ] ─┼► [ w11 ] ─┼► [ w21 ] ─┼► [ w31 ]  │
                └────┬─────┘└────┬─────┘└────┬─────┘└────┬─────┘
                     ▼           ▼           ▼           ▼
   t=2: x2 ────►┌──────────┐┌──────────┐┌──────────┐┌──────────┐
                │ PE(2,0)  ││ PE(2,1)  ││ PE(2,2)  ││ PE(2,3)  │
                │ [ w02 ] ─┼► [ w12 ] ─┼► [ w22 ] ─┼► [ w32 ]  │
                └────┬─────┘└────┬─────┘└────┬─────┘└────┬─────┘
                     ▼           ▼           ▼           ▼
   t=3: x3 ────►┌──────────┐┌──────────┐┌──────────┐┌──────────┐
                │ PE(3,0)  ││ PE(3,1)  ││ PE(3,2)  ││ PE(3,3)  │
                │ [ w03 ] ─┼► [ w13 ] ─┼► [ w23 ] ─┼► [ w33 ]  │
                └────┬─────┘└────┬─────┘└────┬─────┘└────┬─────┘
                     ▼           ▼           ▼           ▼
                ┌──────────┐┌──────────┐┌──────────┐┌──────────┐
                │  Acc 0   ││  Acc 1   ││  Acc 2   ││  Acc 3   │  ◄── 32-bit 累加器 SRAM
                │ (y0 汇入)││ (y1 汇入)││ (y2 汇入)││ (y3 汇入)│      （按输出列多 Bank 排布）
                └──────────┘└──────────┘└──────────┘└──────────┘

   【单个 PE(r,c) 内部微架构】
               psum_in (from North)
                       │
                       ▼
      x_in ──►[Reg]──►(× w_{c,r})──►(+)──►[Reg]──► psum_out (to South)
                │
                └────────────────────────► x_out (to East)
```

### 2. 精确错位（Skewing）方程与硬件利用率数学推导

#### 为什么输入必须按行错位（Skew）？
考察列 $c$ 计算输出元素 $y_{c, m} = \sum_{r=0}^{N-1} w_{c, r} \, x_{r, m}$（其中 $m \in \{0, \dots, M-1\}$ 是输入矩阵 $X \in \mathbb{R}^{N\times M}$ 的第 $m$ 列，如 Batch 或 Token 维）：
- 设第 $m$ 列的首元素 $x_{0, m}$ 在周期 $t = m$ 进入左上角 $\text{PE}(0,0)$；
- 它每向右跨过 1 列消耗 1 个时钟周期，因此抵达 $\text{PE}(0, c)$ 的时刻为 $t = c + m$；
- 此时 $\text{PE}(0, c)$ 算出首项部分和 $p^{(0)} = w_{c, 0} x_{0, m}$，并将其向下传递：每向下跨过 1 行消耗 1 个时钟周期，因此该部分和抵达第 $r$ 行 $\text{PE}(r, c)$ 的时刻必然是：

$$t_{\text{meet}}(r, c, m) = r + c + m$$

- 为了让激活值 $x_{r, m}$ **恰好在同一周期**从左侧横移 $c$ 列后抵达 $\text{PE}(r, c)$，第 $r$ 行的输入发射时刻必须满足 $t_{\text{inject}}(r, m) + c = r + c + m$，即：

$$t_{\text{inject}}(r, m) = r + m$$

这就从时空对齐方程严格推导出：**第 $r$ 行激活流必须比第 $0$ 行延迟整整 $r$ 个时钟周期（对角波前错位）**！

#### 脉动阵列总周期数与硬件利用率 $\eta$ 推导
对于规模为 $N \times N$ 的脉动阵列计算 $W_{N\times N} \times X_{N\times M}$：
- 最早触发有效乘加的时空事件：$(r, c, m) = (0, 0, 0) \implies t_{\text{start}} = 0$；
- 最晚触发有效乘加的时空事件：$(r, c, m) = (N-1, N-1, M-1) \implies t_{\text{end}} = 2N + M - 3$；
- **纯计算流总周期数**（含 $N-1$ 拍启动灌满 Ramp-up 与 $N-1$ 拍排空 Drain）：

$$T_{\text{compute}} = (t_{\text{end}} - t_{\text{start}}) + 1 = 2N + M - 2$$

总有效 MAC 数为 $N^2 M$，而 $N^2$ 个 PE 在 $T_{\text{compute}}$ 周期内的理论峰值 MAC 数为 $N^2 (2N + M - 2)$，因此**有效硬件利用率 $\eta$** 为：

$$\eta_{\text{WS}} = \frac{N^2 M}{N^2 (2N + M - 2)} = \frac{M}{M + 2N - 2}$$

这一公式直接揭示了大模型推理中 **Decode 与 Prefill 性能悬殊** 的物理根源！以 $N = 128$（Google TPU / AWS Trainium 标准尺寸）为例：
- **单样本自回归 Decode（$M = 1$）**：$\eta = \frac{1}{1 + 254} = \mathbf{0.39\%}$！99.6% 的 PE 都在空转等波前扫过；
- **中等 Batch（$M = 128$）**：$\eta = \frac{128}{382} = \mathbf{33.5\%}$；
- **大 Batch / 长序列 Prefill（$M = 4096$）**：$\eta = \frac{4096}{4350} = \mathbf{94.2\%}$，几乎触及理论峰值！

> **双缓冲影子权重寄存器的必要性**：若阵列没有后台影子寄存器（Shadow Weight Register），每次切换新权重块需额外停顿 $N$ 周期串行移入权重，总耗时退化为 $T_{\text{no-shadow}} = 3N + M - 2$。有了影子寄存器后，只要当前输入流长度满足 **$M \ge N$**，下一块权重的 $N$ 周期预加载就能完全隐藏在当前矩阵乘计算中！

### 3. Weight-Stationary（WS）vs. Output-Stationary（OS）vs. Input-Stationary（IS）

不同数据流的核心差异在于：**把哪一个矩阵钉死在 PE 内部寄存器中不动，而让另外两个矩阵沿水平/垂直方向流过阵列**。

| 数据流类型 | 驻留在 PE 内的操作数 | 横向/纵向流过的操作数 | 高精度累加器位置 | 核心优势与最优负载场景 |
| :--- | :--- | :--- | :--- | :--- |
| **Weight-Stationary（WS）**<br>（Google TPU、AWS Trainium） | 权重 $W$ | 激活 $X$ 横向流；部分和 $P$ 纵向流 | 阵列底部的集中式 32-bit Accumulator SRAM | 单 PE 极小（无需在每个 PE 内放 32-bit 累加器）；极易沿 $K$ 维跨 Tile 原地累加；当批尺寸 $M \gg N$ 时权重复用极致 |
| **Output-Stationary（OS）** | 输出部分和 $Y_{ij}$（每个 PE 固定算一个输出元素） | 权重 $W$ 纵向流；激活 $X$ 横向流 | 分布在每个 PE 内部（需 FP32 寄存器） | 当归约维 $K \gg N$ 时，部分和全程不离开 PE，彻底消除部分和读写流量；缺点是单 PE 面积较大且结果排空需额外周期 |
| **Input-Stationary（IS）** | 输入激活 $X$ | 权重 $W$ 流过；部分和 $P$ 流过 | 阵列边缘累加器 | 当单一输入需与极多不同权重滤波器（大输出通道、小 Batch）相乘时复用输入 |

### 4. 大矩阵分块映射机制（Slides 60–63 深度解析）

当目标矩阵 $C_{8\times 4096} = A_{8\times 8} \times B_{8\times 4096}$ 大于 $4\times 4$ 阵列时，硬件通过**外积式分块 + 累加器原地归约**解决：
- 将 $A$ 切为 $2\times 2$ 个 $4\times 4$ 块（$A_{00}, A_{01}, A_{10}, A_{11}$），将 $B$ 切为上下两条 $4\times 4096$ 长条（$B_0, B_1$）；
- **核心秘诀在于循环次序**：先固定输出行块 $C_0 = A_{00} B_0 + A_{01} B_1$，在 4096 组底部累加器中**原地完成 $K$ 维累加**后再一次性写出最终的 $C_0$，然后再算 $C_1 = A_{10} B_0 + A_{11} B_1$。如果反过来先算完 $A_{00}B_0$ 和 $A_{10}B_0$，则必须把未算完的 FP32 中间部分和先刷回片上缓冲区再读回，徒增一倍高带宽访存！

---

## 四、AWS Trainium / NeuronCore 架构剖析：为何显式 SRAM 击败硬件 Cache？

作为 CS149 衔接第 11 讲与 Asst 4 的核心真实芯片，**AWS Trainium / Trainium2** 内部的 **NeuronCore** 将“异构专用引擎 + 显式软件管理片上 SRAM”的哲学推向了极致。

### 1. NeuronCore 微架构数据通路图解

```text
  ┌──────────────────────────────────────────────────────────────────────┐
  │                       Off-Chip HBM3 / HBM2e                          │
  └───────────────────────────────▲──────────────────────────────────────┘
                                  │ 异步多维 DMA 引擎（nisa.dma_copy，双缓冲重叠）
  ┌───────────────────────────────▼──────────────────────────────────────┐
  │        SBUF (State Buffer) —— 24 MB (v2) / 28 MB (v3) 显式 SRAM      │
  │   物理切分为 128 个 Partition (P=0..127) × 扁平 Free Dimension        │
  │   【无 Tag 阵列 / 无硬件 Cache / 零冲突缺失 / 极高聚合片上带宽】        │
  └───┬───────────────────────▲──────────────────────▲───────────────▲───┘
      │ 128 行并行直连         │                      │               │
      ▼ (BF16/FP16/FP8)       │ 写回/读取             │ 写回/读取      │
 ┌────────────────────┐       │                      │               │
 │   Tensor Engine    │       │                      │               │
 │  128×128 脉动阵列   │       │                      │               │
 │ (nc_matmul 专攻GEMM)│       │                      │               │
 └─────────┬──────────┘       │                      │               │
           │ FP32 累加         │                      │               │
           ▼                  │                      │               │
 ┌────────────────────┐       │               ┌──────┴───────┐ ┌─────┴───────┐
 │ PSUM (2 MB, FP32)  ├───────┴──────────────►│Vector Engine │ │Scalar Engine│
 │ 128 Partitions ×   │  Bank i 累加的同时     │128 通道 SIMD │ │128 通道非线性│
 │ 8 Banks (512 FP32) │  Bank i-1 可并行排空   │(Reduce/Norm) │ │(Exp/GeLU)   │
 └────────────────────┘                       └──────────────┘ └─────────────┘
  注：另配 GpSimd Engine 处理自定义通用向量算子；所有引擎通过显式指令队列与硬件信号量异步并行。
```

### 2. 深度拆解：为什么显式软件管理 SRAM（SBUF/PSUM）完胜硬件 Cache？

通用 CPU 依赖硬件自动管理的 L1/L2/L3 Cache，而 TPU（Unified Buffer + Accumulators）、AWS Trainium（SBUF + PSUM）以及最新 GPU（Shared Memory + TMEM）在 AI 核心数据通路上无一例外选择了**软件显式管理的片上便签存储（Scratchpad SRAM）**。原因来自五个不可妥协的物理与架构约束：

| 对比维度 | 硬件管理缓存（CPU L1/L2 Cache） | 显式软件管理 SRAM（SBUF / PSUM / TPU UB / TMEM） | 对 AI 张量计算的工程影响 |
| :--- | :--- | :--- | :--- |
| **Tag 与比较器面积/能耗税** | 每条 Cache Line 需配 Tag SRAM、有效/脏位、多路组相联并行比较器与 LRU 状态机，额外消耗 **15%–30% 面积与动态能耗** | **零 Tag、零比较器、零一致性监听逻辑**，纯粹通过物理地址直接读写数据 SRAM 阵列 | 相同硅片面积可塞入更大容量片上存储，每次访问能耗显著更低 |
| **冲突缺失与确定性（Conflict Miss）** | 矩阵跨步常为 2 的幂次（如 1024、4096），极易映射到相同 Cache Set 引发灾难性 **Conflict Miss**，导致不可预测的停顿 | **100% 命中率与周期级确定性**：矩阵分块访问模式在编译期完全静态已知，编译器精确规划每块 Tile 的物理地址 | 彻底消除抖动与抖动引发的脉动阵列空转，实现满载流水 |
| **预取与异步双缓冲（Double Buffering）** | 硬件预取器只能被动猜测线性步长，面对高维张量转置/卷积窗口极易误取浪费带宽 | **显式多维 DMA（`nisa.dma_copy` / TMA）** 精准搬运 2D/4D Tile 至交替缓冲区 `buf[0]/buf[1]`，与计算引擎完美并发 | 轻松隐藏数百纳秒 HBM 延迟，达成接近 100% 的计算-访存重叠 |
| **数据通路物理拓扑对齐** | 多核通过复杂 Crossbar 或环形总线共享缓存，长距离片上布线功耗极高 | **SBUF 128 个物理 Partition 直接一对一布线至 128 行 Tensor Engine 与 128 通道 VE/SE** | 无需全互联 Crossbar 即获数十 TB/s 本地带宽（约 HBM 的 $20\times$） |
| **读写/累加分离与 Bank 并行** | 读输入、写输出、存高精度累加值全挤在同一缓存层级，极易相互驱逐（Thrashing） | **SBUF（输入/中间张量）与 PSUM（FP32 8-Bank 累加器）物理分离**：TE 向 Bank $i$ 累加时，VE/SE 同步处理 Bank $i-1$ | 实现 GEMM + Bias + Activation 跨引擎零落盘流水融合 |

<div class="callout" markdown="1">
**衔接第 11 讲与 Asst 4 的核心洞察**：在 Asst 4 的 NKI 编程中，你会发现硬件强制要求所有 SBUF 张量的第 0 维（Partition Dimension）不超过 `128`，且必须手动调用 `nisa.dma_copy` 与 `nl.psum`。这并非编译器偷懒，而是为了让你直接掌控上述**零 Tag 开销、128 分区硬连线带宽、以及 TE/VE/SE 跨 Bank 异步流水**的硬件红利！
</div>

---

## 五、可重构数据流架构（Plasticine）与硬件彩票

即便在 TPU 与 Trainium 上，不同算子之间仍需频繁通过片上大缓冲区（Unified Buffer / SBUF）中转并由指令队列触发。Stanford 团队提出的 **Plasticine 可重构数据流架构（ISCA 2017，SambaNova 架构前身）** 迈出了更激进的一步：**彻底取消指令流，把整个 AI 计算图直接空间铺展在芯片的 PCU（模式计算单元）、PMU（模式存储单元）与片上交换开关（Switch）阵列上**。

![AI 模型向可重构数据流架构的映射（Slide 68，Prabhakar, Zhang 等，ISCA 2017）：展示 PyTorch 计算图经由 map、filter、reduce、GEMM 并行模式降级并空间映射到 Plasticine 芯片的 PCU/PMU/Switch 阵列的全流程。](/assets/images/accelerators_s68.png)

### 1. 数据流算子融合案例：FlashAttention MetaPipeline

在传统 GPU 编程中，若未做精细的 Shared Memory 算子融合，标准 Attention 的中间矩阵 $S = QK^T$（尺寸 $N\times N$）需要写入 HBM 再读出做 Mask、Softmax、Dropout，产生 $O(N^2)$ 昂贵的片外访存。而在 Plasticine 空间数据流架构上，整个链条被编译为一张跨越芯片物理空间的 **MetaPipeline（元流水线）**：

```text
  HBM ──►[PMU: Q, K^T]──►[PCU: QK^T]──►[PMU]──►[PCU: Mask]──►[PMU]──►[PCU: Softmax]
                          (Tile 4)              (Tile 3)               (Tile 2)
                                                                           │
  HBM ◄──[PMU: Out]◄────[PCU: × V]◄───[PMU]◄──[PCU: Dropout]◄────[PMU]◄────┘
                         (Tile 0)              (Tile 1)
                            ▲
                       [PMU: V]
  【关键特性】5 个阶段在同一时刻并行处理 5 个不同 Tile；所有中间注意力分数仅在相邻 PMU 间
  通过片上 Switch 流式传递，全程零 HBM 往返、零取指译码开销！
```

### 2. 四大 AI 计算平台架构全景对比

| 架构维度 | 通用多核 CPU | 现代 GPU（H100 / B100） | 脉动阵列 DSA（TPU / Trainium） | 可重构数据流（Plasticine / SambaNova） |
| :--- | :--- | :--- | :--- | :--- |
| **执行驱动模型** | 乱序标量 + 宽 SIMD 指令流 | SIMT Warp + 异步张量指令（B100 单线程 MMA） | 粗粒度张量指令驱动波前脉动阵列 | **无指令流**：纯空间配置 + 数据驱动 |
| **片上存储哲学** | 硬件全自动 L1/L2/L3 Cache | 混合：L1/L2 Cache + 显式 SMEM/TMEM | **纯显式 SRAM**（UB/SBUF + 独立累加器 PSUM） | 分布式细粒度多缓冲 PMU 阵列 |
| **算子间融合方式** | 依赖大 Cache 碰运气命中 | 软件手工编写融合 Kernel（如 FlashAttention） | 跨引擎（TE→PSUM→VE/SE）片上流水 | **硬件原生 MetaPipeline 空间直连** |
| **可编程性挑战** | 最低（标准 C/C++） | 中高（需借助 Triton/CUTLASS/CuTe） | 高（依赖 XLA/Neuron 编译器或 NKI） | 最高（需数据流图编译器做空间布局布线） |

### 3. 系统架构师的冷思考：硬件彩票（Hardware Lottery）

Sara Hooker 提出的**硬件彩票**提醒我们：Transformer 之所以横扫 AI 领域，很大程度上是因为它的核心计算（QKV 投影、Attention、FFN）可以完美规约为**算术强度 $\text{OI} \propto n$ 的稠密矩阵乘法（Dense GEMM）**，从而在 Tensor Core 与 TPU 脉动阵列上买中了“算力头彩”。反过来，一旦新兴算法转向细粒度非结构化稀疏、动态路由小专家（MoE）、稀疏图神经网络或超长上下文 KV Cache 检索，原本为大矩阵稠密计算量身定制的 $128\times 128$ 脉动阵列利用率便会断崖式下跌。理解硬件专用化的边界，正是下一代 AI 系统协同设计（Algorithm-Hardware Co-Design）的起点。

---

## 六、核心公式推导与实战自测题（3 道深度精解）

{% details 自测题 1：128×128 脉动阵列的 LLM Decode vs. Prefill 利用率与权重加载隐藏条件 %}
**题目**：某 AI 加速器（类 Google TPU / AWS Trainium Tensor Engine）采用 $N \times N = 128 \times 128$ 的权重驻留（Weight-Stationary）脉动阵列，计算矩阵乘法 $Y = W X$，其中权重块 $W \in \mathbb{R}^{128\times 128}$，输入激活矩阵 $X \in \mathbb{R}^{128\times M}$（$M$ 对应推理 Batch 大小或 Prefill Token 数）。
1. 假设硬件具备**影子权重寄存器（Shadow Weight Registers）**，权重预加载完全被隐藏，请推导 $M = 1$（单请求 LLM Decode）、$M = 32$ 与 $M = 2048$（Prefill）三种场景下的纯计算周期数 $T_{\text{compute}}$ 与硬件有效利用率 $\eta$。
2. 若硬件**没有**影子权重寄存器（每次计算前必须停顿 $N = 128$ 周期串行移入 $W$），重新计算 $M = 128$ 与 $M = 2048$ 时的利用率。
3. 在连续处理多个背靠背权重块（具备影子寄存器）的稳态流水下，$M$ 至少需要多大才能完全隐藏下一权重块的加载时间？

**解答**：

1. **带影子寄存器的纯计算周期与利用率**：
   由正文推导的波前时空方程，PE $(r, c)$ 处理第 $m$ 列输入的时刻为 $t = r + c + m$，因此单块计算总周期数为：
   $$T_{\text{compute}} = 2N + M - 2 = 254 + M$$
   硬件有效利用率为：
   $$\eta = \frac{N^2 M}{N^2 (2N + M - 2)} = \frac{M}{M + 254}$$
   代入三个 $M$ 值：
   - **$M = 1$（单请求 Decode）**：$T_{\text{compute}} = 255\text{ cycles}$，$\eta = \frac{1}{255} \approx \mathbf{0.392\%}$。
   - **$M = 32$（小批量 Decode）**：$T_{\text{compute}} = 286\text{ cycles}$，$\eta = \frac{32}{286} \approx \mathbf{11.19\%}$。
   - **$M = 2048$（长序列 Prefill）**：$T_{\text{compute}} = 2302\text{ cycles}$，$\eta = \frac{2048}{2302} \approx \mathbf{88.97\%}$。

   > **工程启示**：在 LLM Decode 阶段，哪怕显存带宽无限大，若 Batch 太小，仅凭 $128\times 128$ 脉动阵列自身的启动/排空气泡就会让算力利用率跌破 1%——这解释了为什么大尺寸脉动阵列对 **Continuous Batching** 高度敏感，也解释了为何部分推理芯片更偏好较小颗粒度（如 $16\times 16$ 或 $32\times 32$）的矩阵单元组合。

2. **无影子寄存器时的停顿代价**：
   每次加载权重需额外串联 $N = 128$ 周期，总周期数变为 $T_{\text{no-shadow}} = 3N + M - 2 = 382 + M$：
   - **$M = 128$**：$\eta_{\text{no-shadow}} = \frac{128}{510} = \mathbf{25.10\%}$（相比带影子寄存器的 $\frac{128}{382} = 33.51\%$ 损失了超过四分之一的有效吞吐）；
   - **$M = 2048$**：$\eta_{\text{no-shadow}} = \frac{2048}{2430} = \mathbf{84.28\%}$。

3. **稳态连续流水下的最小隐藏长度 $M_{\min}$**：
   在背靠背连续切换权重块时，上一个块的排空（Drain）可与下一个块的灌满（Ramp-up）在阵列不同对角线上重叠，输入列的发射节拍为每周期 1 列，发射完 $M$ 列需要 $M$ 个时钟周期；与此同时，后台串行向影子寄存器灌入下一块 $128\times 128$ 权重需要 $N = 128$ 个时钟周期。为保证新权重在当前 $M$ 列输入发射完毕前就绪，必须满足：
   $$M \ge N = \mathbf{128}$$
{% enddetails %}

{% details 自测题 2：指令控制摊销与数据搬运能效账本定量对比 %}
**题目**：基于本讲 Slide 31–32 的能耗基准：单次 FP16 FMA 逻辑运算本身耗能 $E_{\text{FMA}} = 1.5\text{ pJ}$，单条标量指令前端控制开销为计算能耗的 $2000\%$（即 $E_{\text{ctrl}} = 30\text{ pJ}/\text{instr}$），从局部 SRAM 读/写 64 bit 耗能 $26\text{ pJ}$（折合每 FP16 操作数 $6.5\text{ pJ}$，每 FP32 累加数 $13\text{ pJ}$），从 LPDDR DRAM 读/写 64 bit 耗能 $1200\text{ pJ}$（折合每 FP16 操作数 $300\text{ pJ}$）。请分别计算以下四种执行方式下**每次 FP16 MAC 的总能耗及 ALU 有效能耗占比**：
1. 标量 CPU 执行 FP16 FMA（$d = a \cdot b + c$），4 次操作数读写全部命中 LPDDR DRAM；
2. 标量 CPU 执行 FP16 FMA，4 次操作数读写全部命中局部 SRAM；
3. GPU Tensor Core 执行单条 $4\times 4$ MMA 指令（$64$ 次 MAC），控制开销按 Slide 32 为 $27\%$，输入矩阵 $A, B, C$ 与输出 $D$（共 $4\times 16 = 64$ 个 FP16 元素）均从局部 SRAM 读写；
4. $128\times 128$ 权重驻留脉动阵列对 $M = 1024$ 列激活执行矩阵乘：权重从 SRAM 读入一次后复用 1024 次，激活每行从 SRAM 读入一次后经 PE 间局部连线（每次跳传耗能 $0.15\text{ pJ}$）横向复用 128 次，最终输出列按 FP32 写回累加器 SRAM，粗粒度指令控制开销可忽略（$\approx 0.01\text{ pJ}/\text{MAC}$）。

**解答**：

1. **标量 FMA + LPDDR DRAM**：
   $$E_{\text{a}} = E_{\text{FMA}} + E_{\text{ctrl}} + 4 \times E_{\text{DRAM,16b}} = 1.5 + 30 + 4 \times 300 = \mathbf{1231.5\text{ pJ/MAC}}$$
   ALU 有效能耗占比仅为 $\frac{1.5}{1231.5} \approx \mathbf{0.12\%}$（超过 97% 烧在片外 DRAM 搬运上）。

2. **标量 FMA + 局部 SRAM**：
   $$E_{\text{b}} = 1.5 + 30 + 4 \times 6.5 = \mathbf{57.5\text{ pJ/MAC}}$$
   ALU 有效能耗占比仍只有 $\frac{1.5}{57.5} \approx \mathbf{2.61\%}$（即便零片外访存，指令控制与标量 SRAM 读写仍吃掉 97.4% 的能耗！）。

3. **Tensor Core $4\times 4$ MMA + 局部 SRAM**：
   - 控制开销：$27\% \times 1.5 \approx 0.405\text{ pJ/MAC}$（顺便验证：$2000\% / 64 = 31.25\%$，与 27% 高度吻合）；
   - SRAM 搬运开销：64 次 MAC 共访问 64 个 FP16 元素，即平均每 MAC 仅 1 次 FP16 SRAM 读写（较标量减少 $4\times$），耗能 $6.5\text{ pJ/MAC}$；
   $$E_{\text{c}} = 1.5 + 0.405 + 6.5 = \mathbf{8.41\text{ pJ/MAC}}$$
   ALU 有效占比提升至 $\frac{1.5}{8.41} \approx \mathbf{17.8\%}$，相比 (1) 节能 **$146\times$**，相比 (2) 节能 **$6.8\times$**。

4. **$128\times 128$ 脉动阵列（$M = 1024$）**：
   总 MAC 数 $= 128^2 \times 1024$：
   - 权重 SRAM 摊销：$\frac{128^2}{128^2 \times 1024} \times 6.5 = \frac{6.5}{1024} \approx 0.006\text{ pJ/MAC}$；
   - 激活 SRAM 摊销：$\frac{128 \times 1024}{128^2 \times 1024} \times 6.5 = \frac{6.5}{128} \approx 0.051\text{ pJ/MAC}$；
   - FP32 输出写回累加器 SRAM 摊销：$\frac{128 \times 1024}{128^2 \times 1024} \times 13 = \frac{13}{128} \approx 0.102\text{ pJ/MAC}$；
   - PE 间邻近寄存器跳传 + 极微控制开销：$0.15 + 0.01 = 0.16\text{ pJ/MAC}$；
   $$E_{\text{d}} \approx 1.5 + 0.006 + 0.051 + 0.102 + 0.16 = \mathbf{1.82\text{ pJ/MAC}}$$
   **ALU 有效能耗占比一举跃升至 $\frac{1.5}{1.82} \approx \mathbf{82.4\%}$**，相比片上标量执行再省电 **$31.6\times$**，相比 DRAM 标量执行总计节能高达 **$677\times$**！
{% enddetails %}

{% details 自测题 3：AWS Trainium NeuronCore 的 SBUF/PSUM 显式分块与双缓冲容量设计 %}
**题目**：某 AWS Trainium 级别的单颗 NeuronCore 硬件参数如下：
- **Tensor Engine（TE）**：$128 \times 128$ 脉动阵列，主频 $2.5\text{ GHz}$，BF16 峰值算力 $2 \times 128^2 \times 2.5\text{ GHz} = 81.92\text{ TFLOPS}$（支持 BF16 输入、FP32 累加）；
- **SBUF**：总容量 **24 MB**，物理划分为 128 个 Partition（每 Partition 192 KB）；
- **PSUM**：总容量 **2 MB**，物理划分为 128 个 Partition × 8 个独立 Bank（每 Bank 尺寸为 $128 \times 512$ 个 FP32 元素，即 256 KB）；
- **单核可用 HBM 带宽**：$410\text{ GB/s}$。

现需计算 BF16 矩阵乘法 $C_{1024 \times 2048} = A_{1024 \times 4096} \times B_{4096 \times 2048}$（结果经 Vector Engine 转回 BF16 写回 HBM）。
1. 若选取输出分块为 $(M_t, N_t) = (128, 512)$，请验证单块输出与**双缓冲输出（TE 累加与 VE 排空并行）**分别占用多少个 PSUM Bank，是否满足容量约束？
2. 若希望在 24 MB SBUF 中**消除矩阵 $B$ 的重复 HBM 读取**，如何设计常驻驻留与双缓冲分块策略？请核算 SBUF 精确容量占用。
3. 对比“优化后的驻留方案”与“未利用 SBUF 复用导致 $B$ 被反复重读 8 次的朴素分块方案”的总 HBM 流量、DMA 耗时与 Roofline 状态（Compute-Bound 还是 Memory-Bound）。

**解答**：

1. **PSUM Bank 容量核算**：
   - 单个 $(M_t, N_t) = (128, 512)$ 的 FP32 累加输出块恰好占用：
     $$128 \times 512 \times 4\text{ Bytes} = 262{,}144\text{ Bytes} = \mathbf{256\text{ KB}} = \mathbf{1\text{ 个 PSUM Bank}}$$
   - 采用双缓冲（TE 向 Bank 0 累加当前块 $C_{\text{tile}}[i]$ 的 32 步 $K_t=128$ 归约时，VE 同步从 Bank 1 读取上一已完成块 $C_{\text{tile}}[i-1]$ 并转为 BF16 写入 SBUF）仅需 **2 个 PSUM Bank**（总计 $512\text{ KB}$，占 8 Bank 的 25%），完全满足硬件约束。

2. **SBUF 驻留与双缓冲分块策略设计**：
   先核算三张矩阵的总大小（BF16 = 2 Bytes/元素）：
   - 完整 $A_{1024 \times 4096}$：$1024 \times 4096 \times 2\text{ B} = \mathbf{8\text{ MB}}$；
   - 完整 $B_{4096 \times 2048}$：$4096 \times 2048 \times 2\text{ B} = \mathbf{16\text{ MB}}$；
   - 完整 $C_{1024 \times 2048}$：$1024 \times 2048 \times 2\text{ B} = \mathbf{4\text{ MB}}$。

   由于 $A$（8 MB）远小于 24 MB SBUF，可以采取**“$A$ 全量驻留 SBUF + $B$ 分块双缓冲流式扫描”**（或外层循环遍历 $B$ 的 4 个 $4096\times 512$ 列条带，内层遍历 $A$ 的 8 个 $128\times 4096$ 行条带！）：
   - $A$ 全量驻留于 SBUF（按 $8 \times 32$ 个 $128\times 128$ 块排布）：占 **$8.0\text{ MB}$**（每 Partition $64\text{ KB}$）；
   - $B$ 按单条带 $(K=4096, N_t=512)$ 切分（每条带仅 $4\text{ MB}$），采用双缓冲 DMA 预取（处理条带 $j$ 时异步预取条带 $j+1$）：占 $2 \times 4\text{ MB} = \mathbf{8.0\text{ MB}}$（每 Partition $64\text{ KB}$）；
   - $C$ 的输出双缓冲暂存区（$2 \times 128 \times 512 \times 2\text{ B}$）：占 **$0.25\text{ MB}$**（每 Partition $2\text{ KB}$）；
   - **SBUF 总占用** $= 8.0 + 8.0 + 0.25 = \mathbf{16.25\text{ MB}} < 24\text{ MB}$（每 Partition $130\text{ KB} < 192\text{ KB}$），留有充足余量！

   关键收益：**$A$ 仅从 HBM 读 1 次，$B$ 的 4 个条带也各自仅从 HBM 读 1 次，$C$ 仅写回 HBM 1 次！**

3. **Roofline 与 DMA 延迟隐藏定量对比**：
   - **总计算量与理想 TE 计算耗时**：
     $$\text{FLOPs} = 2 \times 1024 \times 2048 \times 4096 = 17.18\text{ GFLOPs}$$
     $$T_{\text{compute}} = \frac{17.18 \times 10^9}{81.92 \times 10^{12}} = \mathbf{209.7\text{ }\mu\text{s}}$$
     硬件 Roofline 拐点（Ridge Point）：$\text{AI}_{\text{ridge}} = \frac{81{,}920\text{ GFLOP/s}}{410\text{ GB/s}} = \mathbf{199.8\text{ FLOP/Byte}}$。
   - **优化方案（SBUF 显式驻留 + 双缓冲）**：
     - 总 HBM 流量 $= 8 + 16 + 4 = \mathbf{28\text{ MB}}$；
     - 有效算术强度 $\text{AI}_{\text{opt}} = \frac{17.18\text{ GFLOPs}}{28\text{ MB}} = \mathbf{613.6\text{ FLOP/Byte}} \gg 199.8\text{ FLOP/Byte}$；
     - HBM DMA 耗时 $T_{\text{DMA,opt}} = \frac{28\text{ MB}}{410\text{ GB/s}} = \mathbf{68.3\text{ }\mu\text{s}} \ll 209.7\text{ }\mu\text{s}$ $\implies$ **完全 Compute-Bound**，DMA 延迟可被双缓冲 100% 隐藏！
   - **朴素方案（外层按 $M_t=128$ 切 8 份，每份都重新从 HBM 读一遍 16 MB 的 $B$）**：
     - 总 HBM 流量 $= 8 + 8 \times 16 + 4 = \mathbf{140\text{ MB}}$；
     - 有效算术强度跌至 $\text{AI}_{\text{naive}} = \frac{17.18\text{ GFLOPs}}{140\text{ MB}} = \mathbf{122.7\text{ FLOP/Byte}} < 199.8\text{ FLOP/Byte}$；
     - HBM DMA 耗时飙升至 $T_{\text{DMA,naive}} = \frac{140\text{ MB}}{410\text{ GB/s}} = \mathbf{341.5\text{ }\mu\text{s}} > 209.7\text{ }\mu\text{s}$ $\implies$ **退化为 Memory-Bound**，TE 算力利用率暴跌至 $209.7 / 341.5 = 61.4\%$！

   这正是软件显式控制 SBUF 布局与循环次序在专用 AI 芯片上决定生死的根本原因。
{% enddetails %}
