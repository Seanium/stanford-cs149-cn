本精学导读面向 **Stanford CS149 Assignment 5: Write a Fast Kernel**（官方 `asst5-kernels` 完整题目与基线对照见 **[讲义精译版](../../lab-asst5-kernels/)**），聚焦 **NVIDIA H100**（Hopper `sm_90`）上的开放式极限内核优化。建议先回顾 **[Lecture 07（GPU 架构与 CUDA）](../lec07-gpuarch/)**、**[Lecture 09（DNN 推理特征）](../lec09-dnninference/)**、**[Lecture 10（硬件专用化与 Tensor Core）](../lec10-accelerators/)**、**[Lecture 11（Tile 编程模型）](../lec11-proghardware/)** 与 **[Lecture 13（自动性能调优与算子融合）](../lec13-aiperfopt/)**，再结合本指南对 5 道前沿算子题建立从 **Speed-of-Light（SOL）物理建模** 到 **NCU 计数器诊断**、再到 **CUDA / Triton / TileLang 工程落地** 的完整闭环。

---

## 一、核心脉络与直觉建立：开放式 GPU 性能工程与 H100 Roofline 锚定

与此前有明确参考速度门槛的 **[Asst 1（CPU SIMD / ISPC）](../lab-asst1/)**、**[Asst 3（CUDA 渲染器）](../lab-asst3/)** 与 **[Asst 4（AWS Trainium2 NKI）](../lab-asst4-trainium2/)** 不同，Assignment 5 的定位是一次贴近工业界真实场景的 **开放式性能工程微型期末项目**（总分 100 分，无延迟提交宽限日）：

- **自选算子与技术栈**：从 5 道 AI 与科学计算前沿内核（`1d-occupancy-decoder`、`flashattention`、`histogram`、`rk4`、`swiglu`）中任选一道或多道进行优化；语言与框架完全自由，可使用原生 **CUDA**、**Triton**（队列环境版本 `3.5.1`）或 **TileLang**（版本 `0.1.6.post2`）；若有 Asst 4 剩余额度，也可在 Trainium 上探索（不计入 H100 排行榜）。
- **以“数据驱动的推理过程”而非单一绝对速度定分**：官方明确不设达标毫秒线，而是通过你提交的 **Work Log**（`handin.pdf` + 关键迭代版本代码打包为单个 `.zip`）评判：
  - **80 分**：投入基础精力，能运用课程概念完成数轮有效优化并获得一定加速；
  - **95 分**：扎实完成多轮 `测量 → 解读 Profiler → 提出假设 → 改动验证` 闭环，合理解释性能瓶颈并探索了合理的优化空间；
  - **95–110 分**：在扎实工程论证的基础上实现令人印象深刻的突破（如跻身排行榜前列或展现深刻的硬件级洞察）。
- **开放 LLM 协作但严审工程归因**：允许使用 Stanford AI Playground 中的任意 LLM 协助编写代码、构思优化或解读 NCU 报告，但必须在 Work Log 中清晰说明每一次演进的机理、如何验证/推翻假设，以及为何在当前性能点决定停止。

<div class="intuition-box" markdown="1">
<div class="box-label">第一性原理直觉 · 性能工程的四步科学闭环</div>

没有参考实现可抄时，高手与新手的分水岭在于**是否先算清物理天花板（Speed-of-Light, SOL）**。在写第一行优化代码前，必须用四步闭环约束决策：

1. **运行与基准测量**：通过 `popcorn-cli` 在远程 H100 队列执行 `--mode test`、`--mode benchmark` 与 `--mode profile`；
2. **剖析硬件指标**：查看 `eval.py` 提取的 13 项 Nsight Compute（NCU）计数器与完整 `.ncu-rep` 报告，定量判断算子受限于算力、显存带宽、缓存流量还是延迟开销；
3. **基于数据流建立假设**：围绕课程四大杠杆——**提升并行度、削减访存流量、隐藏访存延迟、缓解原子/缓存争用**——提出可证伪的改进假设；
4. **实验验证与迭代**：落盘版本快照，重测并对比假设是否成立，直到逼近 H100 硬件物理极限。

</div>

### 1.1 目标硬件物理基线：NVIDIA H100（Hopper `sm_90`）

作业队列的评测机器为 **NVIDIA H100**（下表以主流数据中心版 **H100 SXM5** 为基准；若实际分配节点为 H100 PCIe，HBM 带宽约为 `2.0 TB/s`、FP16 稠密 Tensor Core 约为 `756 TFLOP/s`，Roofline 推导方法完全一致）。本地开发机（如 AWS `g6.xlarge` 上的 NVIDIA L4）只应用于正确性调试，**切勿把 L4 的分块参数原样搬到 H100**，因为两者的 SM 数量、SMEM 容量与算力带宽比（Ridge Point）差异悬殊。

| 硬件子系统 | H100 SXM5 规格参数 | 对 Kernel 设计的硬约束 |
| :--- | :--- | :--- |
| **流多处理器（SM）** | `132` 个 SM，每 SM 4 个 Warp Scheduler（每周期发射 4 条 Warp 指令） | Grid 总 Block 数须远大于 `132`（建议 $\ge 264$ 或接近 `132` 的整数倍），消除浪尾效应（Tail Wave） |
| **寄存器文件（RF）** | `256 KB / SM`（`65,536` 个 32-bit 寄存器/SM；单线程上限 `255`） | 寄存器过多会压低 Occupancy；但对 Compute-Bound GEMM，应优先保住 Register Blocking，同时监控 `Local Memory` 溢出为 `0 B` |
| **片上共享内存 / L1** | 最大可配置 `228 KB / SM`，32 个 4-Byte Bank | 每 Bank 每周期 4 B 带宽；必须用转置布局、Padding 或 XOR Swizzling 消除 Bank Conflict |
| **统一 L2 Cache** | `50 MB`（实测片内带宽约 `~12 TB/s`） | 小尺寸热点权重与潜变量 KV（如 `1d-occupancy-decoder` 仅 `3 MB`）可全量常驻 L2；需配合 CTA L2 Swizzling 调度 |
| **HBM3 显存带宽** | `3.35 TB/s`（理论峰值；实测持续流式带宽约 `2.8–3.0 TB/s`） | 所有 Memory-Bound 算子的绝对时间下界 $t_{\text{mem}} = \text{Bytes} / 3.35\text{ TB/s}$ |
| **FP32 CUDA Core 算力** | `67 TFLOP/s`（FFMA） | 脊点（Ridge Point） $\text{AI}_{\text{FP32}} = 67 / 3.35 \approx \mathbf{20\text{ FLOP/B}}$ |
| **TF32 Tensor Core 算力** | `495 TFLOP/s`（稠密） | 脊点 $\text{AI}_{\text{TF32}} = 495 / 3.35 \approx \mathbf{148\text{ FLOP/B}}$ |
| **FP16 / BF16 Tensor Core** | `989 TFLOP/s`（稠密） | 脊点 $\text{AI}_{\text{FP16}} = 989 / 3.35 \approx \mathbf{295\text{ FLOP/B}}$ |
| **Hopper 专属硬件引擎** | **TMA**（异步多维张量拷贝）与 **WGMMA**（4-Warp 128 线程异步矩阵乘） | 支持 Producer / Consumer Warp Specialization，将全局显存搬运、Tensor Core 计算与 SFU 特殊函数彻底重叠 |

### 1.2 评测队列机制与五大算子 Roofline 全景矩阵

审阅官方评测驱动 `problems/eval.py` 可以发现三项直接影响优化与调试的关键机制：

1. **计时前强制清 L2 缓存**：`_run_single_benchmark` 每次计时前都会调用 `clear_l2_cache()`，确保测得的是真实冷 L2 下的持续延迟，不能指望跨次调用白嫖 L2 缓存；
2. **自适应重复次数与精度门控**：正式 benchmark 先做一次强制正确性校验，再执行 `3–100` 次计时（直至相对标准误 `err / mean < 0.1%` 或总时长达到上限）；
3. **CUDA 封装脚手架注意编译参数**：队列仅接受 `submission.py`，CUDA 选手需运行 `python wrap_cuda_submission.py <SUNet ID>` 将 `submission.cu` 内联包装进 `torch.utils.cpp_extension.load_inline`。注意官方 `wrap_cuda_submission.py` 默认注释了 `extra_cuda_cflags`——在合法范围内显式配置 `-O3`、`-arch=sm_90a`（启用 Hopper TMA/WGMMA）以及按需开启 `--use_fast_math`（注意 `rk4` 的 `1e-6` 精度红线禁止无脑开 fast math）往往带来立竿见影的收益。

结合各题 `test_cases/test.txt` 正式评测形状，下表给出 5 道题的精确 Roofline 审计与 H100 SXM5 物理天花板：

| 题目 | 正式 Benchmark 规模与精度 | 精度容差（`rtol`, `atol`） | 有效总计算量 | 理论最小 HBM 流量 | 算术强度（AI） | 主导瓶颈类型 | 官方基线延迟 | H100 理论极限（SOL） |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. `1d-occupancy-decoder`** | `B=1, Q=250k, K=1024, D=768, H=12` (FP16) | `1e-2`, `1e-2` | 未折叠 `1.675 TFLOPs` → 代数折叠后 `1.380 TFLOPs` | 未融合 `~4.5 GB` → 融合后 `~0.77 GB` | 折叠+融合后 `~1,790 FLOP/B` | 中间张量物化 + 冗余 GEMM（Fusion-Bound → FP16 TC Compute-Bound） | PyTorch `7.399 ms` | **`1.40 ms`**（实测工程极限 `~1.8–2.4 ms`） |
| **2. `flashattention`** | Large `(4, 64, 8192, 128)` (FP16) | `1e-2`, `1e-2` | **`8.796 TFLOPs`** | 朴素 `~137 GB` → Flash `2.15 GB` | Flash 后 `~4,096 FLOP/B` | FP16 Tensor Core + SFU `exp2` 流水线（Compute-Bound） | PyTorch Ref `127 ms` / FA `28 ms` | **`8.89 ms`**（Hopper FA-3 可压至 `~12–14 ms`） |
| **3. `histogram`** | `[1048576, 512]` `uint8` → `[512, 256]` `int32` | `1e-3`, `1e-3`（实质要求整型精确） | 仅整数累加（`5.37×10⁸` 次加 1） | **`537.4 MB`**（512 MiB 读 + 0.5 MiB 写） | `< 1 Op/B` | HBM 带宽 + 合并访存 + SMEM Bank / 原子争用（Memory-Bound） | 512 次 `bincount`（数 ms 级） | **`0.160 ms`**（优化可达 `~0.18–0.21 ms`） |
| **4. `rk4`** | `600³` FP32，25 点模板，10 步 × 4 阶段 | **`1e-6`, `1e-6`**（最严苛） | `~332 GFLOPs` | 空间单阶段 `138–147 GB`；时域融合 `~23–75 GB` | 空间分块 `~2.4 FLOP/B` | 纯粹 HBM3 带宽受限（Memory-Bound） | PyTorch `1458 ms` / Naive CUDA `148 ms` | 空间下界 **`41.3–43.8 ms`**；时域融合 **`~10–24 ms`** |
| **5. `swiglu`** | `B=256, S=64 (M=16384), K=2048, N=4096` (FP32) | `1e-2`, `1e-2` | **`549.76 GFLOPs`** | 未融合 `~2.21 GB` → 融合 `~0.47 GB` | **`1,170 FLOP/B`** | Compute-Bound（FP32 CUDA Core vs TF32 Tensor Core 精度权衡） | PyTorch 分离双 GEMM | FP32 **`8.21 ms`** / TF32x3 **`3.33 ms`** / TF32 **`1.11 ms`** |

### 1.3 Nsight Compute（NCU）13 项指标与反例解剖

`eval.py` 中的 `parse_ncu_report` 会自动从 `.ncu-rep` 中抽取 13 项核心硬件计数器（对 `rk4` 默认展示前 20 个 Kernel）。我们先解剖官方 `README.md` 留下的思考题——**为什么下面的 `heat_step_kernel` 没有用好 GPU？**

```text
Kernel 13: heat_step_kernel
  Duration            : 7.10 us
  Compute_Throughput  : 18.45%
  SM_Busy             : 31.12%
  L1_Cache_Throughput : 46.35%
  L2_Cache_Throughput : 23.55%
  DRAM_Throughput     : 4.45%
  L1_Cache_Hit_Rate   : 80.99%
  L2_Cache_Hit_Rate   : 85.49%
  DRAM_Read           : 1.01 MB
  DRAM_Write          : 0.00 B
  L2_to_L1_Traffic    : 3.87 MB
  L1_to_L2_Traffic    : 1.04 MB
  L2_to_SHMEM_Traffic : 0.00 B
```

<div class="callout" markdown="1">
<strong>实战诊断：逐层拆解 <code>heat_step_kernel</code> 的三大病灶</strong>

1. **算力与带宽双双极低（Launch / Latency Bound）**：`Compute_Throughput = 18.45%`、`DRAM_Throughput = 4.45%`、`L2_Cache_Throughput = 23.55%` 全线远低于 60%，既未打满计算单元也未打满显存带宽。
2. **单 Kernel 粒度过碎**：整个核函数仅运行 `7.10 us`、仅读入 `1.01 MB` DRAM、写出几乎全停留在 L2（`DRAM_Write = 0.00 B`），大量周期浪费在核函数启动开销、Wave Quantization 与指令发射停顿上。
3. **数据复用法未用上 SMEM 异步直通**：`L2_to_SHMEM_Traffic = 0.00 B` 表明完全没用 `cp.async` 或 TMA 将数据异步搬入 Shared Memory，反而让 L1/TEX 承受了最高的 `46.35%` 压力（`L2_to_L1_Traffic = 3.87 MB`，是 `DRAM_Read` 的近 4 倍，说明多 SM 在反复从 L2 重复拉取邻域数据）。

**对症下药**：通过 **算子融合（Kernel Fusion）** 合并细碎小内核、增大单 Kernel 覆盖的工作量，并引入 **Shared Memory / 寄存器分块** 消化片内邻域复用。
</div>

#### `eval.py` 13 项 NCU 指标诊断速查表

| NCU 指标名称 | 对应硬件计数器与物理含义 | 异常信号与根因诊断 | 对应优化动作 |
| :--- | :--- | :--- | :--- |
| `Compute_Throughput` | `sm__throughput.avg.pct_of_peak_sustained_elapsed` | Compute-Bound 算子 `< 60%`：未走 Tensor Core、SFU 阻塞或地址整数指令占比过高 | 切至 WGMMA / `tl.dot`、以 `exp2f` 替代 `expf`、减少内循环除法与取模 |
| `SM_Busy` | `sm__instruction_throughput.avg.pct_of_peak_sustained_active` | 远高于 `Compute_Throughput`：发射了大量非计算指令（标量加载、索引计算） | 向量化访存（`float4`/`uint4`）、循环展开、简化寻址 |
| `DRAM_Throughput` | `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed` | Memory-Bound 算子 `< 70%`：非合并访存、活跃 Warp 不足或严重原子争用 | 对齐 128B 合并访问、增大 Grid 并行度、将全局原子私有化到 SMEM |
| `DRAM_Read` / `DRAM_Write` | 实际 HBM 读写总字节数 | 远超理论最小数据集体积：存在**中间张量物化**、**跨步扇区浪费**或**缺乏分块复用** | 算子融合、调整张量布局保证连续访存、Shared Memory / Temporal Blocking |
| `L1_Cache_Throughput` & `Hit_Rate` | L1/TEX 带宽占比与扇区命中率 | L1 吞吐高但命中率低：跨步读造成 Sector 浪费；命中率高但性能差：高频重复读未进寄存器/SMEM | 显式将高频复用的 Tile 或 Halo 驻留寄存器与 SMEM |
| `L2_Cache_Throughput` & `Hit_Rate` | L2 带宽占比与扇区命中率 | GEMM / Cross-Attn 中 `L2_Hit < 60%`：CTA 线性调度破坏了跨 Block 权重复用 | 采用 **L2 Swizzling（Grouped Tile Ordering）** 聚合相邻 CTA |
| `L2_to_L1_Traffic` vs `DRAM_Read` | L2 到 L1 流量与 DRAM 读流量之比 | 比值过大说明热点数据反复穿越 L2–L1 互联，或非合并加载放大了 L1 事务 | 增大单 Block Tile 尺寸、合并 128-bit 事务 |
| `L2_to_SHMEM_Traffic` | `ldgsts` 旁路 L1 直通 SMEM 的字节数 | 需要软件流水线的 CUDA Kernel 显示 `0 B`：仍在用同步寄存器中转加载 | 升级为 `cp.async` 多级缓冲或 Hopper TMA 异步张量加载 |

---

## 二、题目 1 精解：1D Occupancy Decoder（`1d-occupancy-decoder`）

本题复刻自开源 3D 网格生成模型 **Roblox Cube3D** 的解码器前向传播（源码见 `problems/1d-occupancy-decoder/model.py`），核心特征是 **极端不对称的 Cross-Attention**：海量 3D 空间查询点（`Q = 250,000`）查询紧凑的潜变量序列（`K = 1,024`），最后回归每个空间点的占据率标量（`[B, 250k, 1]`）。

### 2.1 形状核算与未融合基线瓶颈（为何 CA 的 Triton 反而慢 19%）

根据 `test_cases/test.txt`（`B=1, num_queries=250000, num_latents=1024, width=768, num_heads=12, q_in_dim=3`，全程 FP16，仅 Softmax 与 LayerNorm 内部走 FP32），把 PyTorch 基线 `7.399 ms` 的每一步算力与 HBM 流量彻底拆开：

| 阶段 | 算子计算 | 输出形状（FP16） | 计算量（GFLOPs） | 仅中间张量写回 + 下步读取 HBM 流量 |
| :--- | :--- | :--- | :---: | :--- |
| **1. `in_layer + SiLU`** | `[250k, 3] @ [3, 768] + b` + SiLU | `[250k, 768]` (`384 MB`) | `1.15` | PyTorch 拆为 Linear + SiLU 两次读写，高达 `1,536 MB` |
| **2. `out_layer`** | `[250k, 768] @ [768, 768] + b` | `[250k, 768]` (`384 MB`) | `294.91` | `384 MB × 2 = 768 MB` |
| **3. `c_q`** | `[250k, 768] @ [768, 768] + b` | `[250k, 768]` (`384 MB`) | `294.91` | `384 MB × 2 = 768 MB` |
| **4. `c_k`, `c_v`** | `[1024, 768] @ [768, 768] + b` (×2) | `[1024, 768]` (`1.5 MB` ×2) | `2.42` | `< 10 MB`（几乎可忽略） |
| **5. `SDPA (Cross-Attn)`** | `Q[12, 250k, 64] × K,V[12, 1024, 64]` | `[12, 250k, 64]` (`384 MB`) | `786.43` | 读 `Q` + 写 `y` + `transpose().contiguous()` 再搬运 `768 MB` |
| **6. `c_proj`** | `[250k, 768] @ [768, 768] + b` | `[250k, 768]` (`384 MB`) | `294.91` | `384 MB × 2 = 768 MB` |
| **7. `LayerNorm (FP32)`** | `[250k, 768]` 无仿射归一化（`eps=1e-6`） | `[250k, 768]` (`384 MB`) | `~1.0` | `384 MB × 2 = 768 MB` |
| **8. `out_proj`** | `[250k, 768] @ [768, 1] + b` | `[250k, 1]` (`0.5 MB`) | `0.38` | `0.5 MB` |

**一眼看穿官方 README 中最反直觉的数据**：助教用 5–6 小时把 `MLPEmbedder` 和 `CrossAttention` 分别改写成无融合 Triton 后，耗时反而从 `7.399 ms` 恶化到 **`9.158 ms`**（慢了 19%），而仅替换 `MLPEmbedder` 时仅快 2%（`7.277 ms`）。根因极为清晰：

1. **整条流水线的真实输入只有 `queries`（`1.5 MB`）和 `latents`（`1.5 MB`），真实输出只有 `[250k, 1]`（`0.5 MB`）**；但未融合流水线在 HBM 里反复物化了 **6–7 遍 `[250k, 768]`（每次 `384 MB`）**，凭空产生 **超过 `4.5 GB`** 的 HBM 往返流量（仅显存搬运就耗掉 `~1.5–2.0 ms`）。
2. **不改计算图、只做逐算子翻译必输无疑**：PyTorch 底层已经调用了 NVIDIA 汇编级调优的 cuBLASLt 与 FlashAttention/cuDNN SDPA。不消除中间张量物化和冗余 GEMM，手写单算子 Triton 既打不过官方库，又原封不动承受全部 HBM 流量。

### 2.2 四阶段优化策略：代数权重折叠、端到端融合与三统计量恒等式

#### 阶段 1：零成本代数权重折叠（直接消灭 `295 GFLOPs` + `768 MB`）

对照 `model.py` 中 `MLPEmbedder.forward` 与 `CrossAttention.forward`：

$$h = \text{SiLU}(x W_{\text{in}}^T + b_{\text{in}}), \qquad q_{\text{emb}} = h W_{\text{out}}^T + b_{\text{out}}, \qquad q = q_{\text{emb}} W_q^T + b_q$$

**关键结构洞见**：`MLPEmbedder.out_layer` 与 `CrossAttention.c_q` 之间 **没有任何非线性激活函数或归一化层**！连续两个线性仿射层严格满足矩阵结合律：

$$q = \bigl(h W_{\text{out}}^T + b_{\text{out}}\bigr) W_q^T + b_q = h \underbrace{\bigl(W_q W_{\text{out}}\bigr)^T}_{W_{\text{fused}}^T} + \underbrace{\bigl(b_{\text{out}} W_q^T + b_q\bigr)}_{b_{\text{fused}}}$$

- 预乘 $W_{\text{fused}} = W_q W_{\text{out}}$ 仅需 $2 \times 768^3 \approx 0.91\text{ GFLOPs}$，在 H100 上耗时 **`< 10 µs`**；
- 回报却是 **凭空砍掉一整个 `[250k, 768] × [768, 768]` 大矩阵乘**（总计算量从 `1.675 TFLOPs` 骤降至 **`1.380 TFLOPs`**，同时省去 `768 MB` HBM 读写）！

#### 阶段 2：前端流式全融合（`in_layer + SiLU + W_fused` 直出多头布局 `Q`）

输入 `queries` 仅 3 列（`q_in_dim = 3`），`W_in`（`[768, 3]`，仅 `4.5 KB`）与 `b_in`（`1.5 KB`）微不足道：
- 每个 CTA 加载 `BM = 128` 行的 3D 坐标（仅 `768 B` 常驻寄存器）；
- 在 `K` 维度主循环内按 `BK = 64` 分块，在片上即时合成 $h_{\text{tile}} = \text{SiLU}(x_{\text{tile}} W_{\text{in}}^T + b_{\text{in}})$ 并直接送入 `tl.dot(h_tile, W_fused_tile)`；
- 在 Epilogue 加上 `b_fused` 后，**直接按 `(B, H=12, Q=250k, d=64)` 的转置布局写出 `Q`**，彻底消灭 `in_layer`、`SiLU`、`out_layer` 与 `transpose()` 的全部中间 HBM 读写。

#### 阶段 3：L2 常驻的极端不对称 Cross-Attention

观察潜变量 $K, V$ 的形状 `[1, 12, 1024, 64]`（FP16）：
- 单个 Head 的 $K$ 与 $V$ 各仅占 `128 KB`，全部 12 个 Head 的 $K$ 与 $V$ 总计只有 **`3.0 MB`**，**100% 永久常驻 H100 的 `50 MB` L2 Cache**！
- 按 `(head, q_block)` 启动约 `23,448` 个 CTA（`BLOCK_M = 128, BLOCK_N = 128`，内循环仅需 `1024 / 128 = 8` 次迭代），令同 Head 的 CTA 连续调度以吃满 L2 命中率；
- **关键布局优化**：在 Attention Epilogue 中直接按行优先 `[250k, 768]` 写出 `O`，彻底消除 PyTorch 中 `y.transpose(1, 2).contiguous()` 整整 **`768 MB`** 的纯内存拷贝开销！

#### 阶段 4：后端三合一融合（`c_proj + FP32 LayerNorm + out_proj` 的三统计量恒等式）

末尾三步为 `y = O @ W_proj^T + b_proj`（`[250k, 768]`）→ 无仿射 FP32 `LayerNorm(y)` → 与常向量 `w = out_proj_weight[0]`（长度 `768`）做点积加 `b_out` 输出标量 `[250k, 1]`。将 `out_proj` 展开代入 `LayerNorm` 定义：

$$\text{out}_i = b_{\text{out}} + \sum_{j=0}^{D-1} w_j \frac{y_{i,j} - \mu_i}{\sqrt{\sigma_i^2 + \epsilon}} = b_{\text{out}} + \frac{\left(\sum_{j=0}^{D-1} w_j y_{i,j}\right) - \mu_i \left(\sum_{j=0}^{D-1} w_j\right)}{\sqrt{\max\!\left(\frac{1}{D}\sum_{j=0}^{D-1} y_{i,j}^2 - \mu_i^2,\; 0\right) + \epsilon}}$$

**震撼的工程意义**：由于 `out_proj` 是线性泛函，**根本不需要把 `[250k, 768]` 写回 HBM，甚至不需要把整行 `y` 缓存在 SMEM 里做二遍扫描**！只需让每个 CTA 负责 `BM = 64` 行的全部 `D = 768` 列（按 `BN = 128` 循环 6 块），在寄存器中为每行维护三个 FP32 标量累加器——$S_1 = \sum y_{i,j}$、$S_2 = \sum y_{i,j}^2$、$S_w = \sum w_j y_{i,j}$——循环结束一步直出最终标量 `[250k, 1]`（仅 `0.5 MB`），**一举消灭后端 `1.54 GB` HBM 流量**！

```text
未融合 PyTorch 流水线（总计 ~4.5 GB HBM 流量，1.675 TFLOPs，7.399 ms）：
queries[250k,3] ─► in_layer ─►[384MB]─► SiLU ─►[384MB]─► out_layer ─►[384MB]─► c_q ─►[384MB]
                ─► SDPA ─►[384MB]─► contiguous() ─►[384MB]─► c_proj ─►[384MB]─► LN ─►[384MB]─► out_proj ─►[0.5MB]

代数折叠 + 三核全融合流水线（HBM 流量骤降至 ~0.77 GB，1.380 TFLOPs，目标 ~1.8–2.4 ms）：
queries[250k,3] ─► [Kernel 1: Fused in_layer + SiLU + Folded(W_q·W_out)] ─► Q[12,250k,64] (384MB)
latents[1k,768] ─► [cuBLAS c_k, c_v (<15us)] ───────────────────────────► K,V[12,1k,64]  (3MB 常驻 L2)
                ─► [Kernel 2: L2-Resident Cross-Attn, 直出行优先布局] ────► O[250k,768]    (384MB)
                ─► [Kernel 3: Single-Pass c_proj + 3-Stat LN + out_proj] ─► out[250k,1]   (0.5MB!)
```

### 2.3 精度红线、调试陷阱与参考实现

- **精度红线 1（FP32 Softmax 与 FP32 LayerNorm）**：`README.md` 明确要求全链路张量用 `float16`，但 Attention 中的 Softmax（以及 `model.py` 中 `LayerNorm.forward` 的 `input.float()`）必须在 **`float32`** 中计算再转回 `float16`。
- **精度红线 2（权重折叠在 FP32 中完成）**：计算 `W_fused = (W_q.float() @ W_out.float()).half()` 和 `b_fused = (b_out.float() @ W_q.float().T + b_q.float()).half()` 务必在 FP32 中执行，防止小矩阵 FP16 舍入误差累积放大。
- **单遍方差稳定性预警**：三统计量公式中 $\frac{1}{D}\sum y^2 - \mu^2$ 在均值极大、方差极小时存在灾难性抵消风险。本题权重经正态 / Kaiming 初始化且容差为 `rtol=1e-2, atol=1e-2`，单遍公式完全稳健；若遇到病态分布，可将 `64 × 768` 的 FP16 Tile（仅 `96 KB`）暂存于 H100 `228 KB` SMEM 中做标准两遍居中方差。
- **CUDA 接口解包注意**：使用 `wrap_cuda_submission.py` 提交 `.cu` 时，包装脚本会自动将 `weights` 字典拆包为 **14 个独立张量参数** 传入 `custom_kernel`，C++ 函数签名顺序必须与 `wrap_cuda_submission.py` 逐字一致。

<details class="problem-details">
<summary>展开参考实现蓝图：1D Occupancy Decoder 代数折叠 + 前端/后端融合 Triton 骨架</summary>
<div class="details-body" markdown="1">

```python
import torch
import triton
import triton.language as tl
from task import input_t, output_t


@triton.jit
def fused_mlp_cq_kernel(
    X_ptr, W_in_ptr, b_in_ptr, W_fused_ptr, b_fused_ptr, Q_ptr,
    M, N, K_HID,
    stride_xm, stride_xk,
    stride_win_k, stride_win_c,
    stride_wf_k, stride_wf_n,
    stride_qh, stride_qm, stride_qd,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """融合 in_layer + SiLU + Folded(W_out -> c_q)，直接按 (H, M, HEAD_DIM) 写出 Q。"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    # 3D 坐标仅占 768 B/CTA，常驻寄存器
    x0 = tl.load(X_ptr + offs_m * stride_xm + 0 * stride_xk, mask=mask_m, other=0.0).to(tl.float32)
    x1 = tl.load(X_ptr + offs_m * stride_xm + 1 * stride_xk, mask=mask_m, other=0.0).to(tl.float32)
    x2 = tl.load(X_ptr + offs_m * stride_xm + 2 * stride_xk, mask=mask_m, other=0.0).to(tl.float32)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k_start in range(0, K_HID, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        w0 = tl.load(W_in_ptr + offs_k * stride_win_k + 0 * stride_win_c).to(tl.float32)
        w1 = tl.load(W_in_ptr + offs_k * stride_win_k + 1 * stride_win_c).to(tl.float32)
        w2 = tl.load(W_in_ptr + offs_k * stride_win_k + 2 * stride_win_c).to(tl.float32)
        bi = tl.load(b_in_ptr + offs_k).to(tl.float32)

        h = x0[:, None] * w0[None, :] + x1[:, None] * w1[None, :] + x2[:, None] * w2[None, :] + bi[None, :]
        h = (h * tl.sigmoid(h)).to(tl.float16)

        wf_ptrs = W_fused_ptr + offs_k[:, None] * stride_wf_k + offs_n[None, :] * stride_wf_n
        wf = tl.load(wf_ptrs, mask=mask_n[None, :], other=0.0)
        acc = tl.dot(h, wf, acc)

    bf = tl.load(b_fused_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    q_out = (acc + bf[None, :]).to(tl.float16)

    head_ids = offs_n // HEAD_DIM
    dim_ids = offs_n % HEAD_DIM
    q_ptrs = Q_ptr + head_ids[None, :] * stride_qh + offs_m[:, None] * stride_qm + dim_ids[None, :] * stride_qd
    tl.store(q_ptrs, q_out, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def fused_cproj_ln_out_kernel(
    O_ptr, Wp_ptr, bp_ptr, Wout_ptr, bout_ptr, Y_ptr,
    M, D: tl.constexpr, eps,
    stride_om, stride_od,
    stride_wp_k, stride_wp_n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """单遍三统计量融合：c_proj + FP32 LayerNorm + out_proj 直接输出 [M, 1]。"""
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M

    sum_y = tl.zeros((BLOCK_M,), dtype=tl.float32)
    sum_y2 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    sum_wy = tl.zeros((BLOCK_M,), dtype=tl.float32)
    sum_w = 0.0

    for n_start in range(0, D, BLOCK_N):
        offs_n = n_start + tl.arange(0, BLOCK_N)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for k_start in range(0, D, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            o_tile = tl.load(
                O_ptr + offs_m[:, None] * stride_om + offs_k[None, :] * stride_od,
                mask=mask_m[:, None], other=0.0,
            )
            wp_tile = tl.load(Wp_ptr + offs_k[:, None] * stride_wp_k + offs_n[None, :] * stride_wp_n)
            acc = tl.dot(o_tile, wp_tile, acc)

        bp = tl.load(bp_ptr + offs_n).to(tl.float32)
        wo = tl.load(Wout_ptr + offs_n).to(tl.float32)

        # 对齐参考实现的 FP16 -> FP32 LayerNorm 语义
        y_tile = (acc + bp[None, :]).to(tl.float16).to(tl.float32)
        sum_y += tl.sum(y_tile, axis=1)
        sum_y2 += tl.sum(y_tile * y_tile, axis=1)
        sum_wy += tl.sum(y_tile * wo[None, :], axis=1)
        sum_w += tl.sum(wo, axis=0)

    inv_d = 1.0 / D
    mean = sum_y * inv_d
    var = tl.maximum(sum_y2 * inv_d - mean * mean, 0.0)
    rstd = tl.rsqrt(var + eps)
    bout = tl.load(bout_ptr).to(tl.float32)

    out_val = (sum_wy - mean * sum_w) * rstd + bout
    tl.store(Y_ptr + offs_m, out_val.to(tl.float16), mask=mask_m)
```

**端到端性能预期**：折叠后总计算量 `1.380 TFLOPs`，H100 FP16 Tensor Core 理论计算下界为 `1.40 ms`；配合前端折叠融合、L2 常驻 Cross-Attention（行优先写出）与后端三统计量融合，实测延迟可从 PyTorch 的 `7.399 ms` 压至 **`~1.8–2.4 ms`**（实现 **`3.1×–4.1×`** 端到端加速）。

</div>
</details>

---

## 三、题目 2 精解：FlashAttention（`flashattention`）

标准缩放点积注意力 $O = \text{softmax}\!\left(\frac{QK^T}{\sqrt{D}}\right)V$ 同时遭遇 $O(S^2)$ 复杂度与 **内存墙** 双重夹击。本题提供 3 档 FP16 测试规模（`test_cases/test.txt`）：Small `(1, 64, 1024, 128)`、Medium `(2, 64, 4096, 128)` 与远程 H100 正式评分项 Large **`(4, 64, 8192, 128)`**（注意小显存本地机器运行 Large 容易 OOM）。

### 3.1 算力与显存流量定量建模（从 Memory-Bound 到 Compute-Bound）

对正式评测规模 Large `(B=4, N=64, S=8192, D=128)` 进行精确 Roofline 审计：

1. **总浮点计算量（FLOPs）**：$S = QK^T$ 与 $O = PV$ 各占 $2 B N S^2 D$（Softmax 占比 `< 0.5%`）：

$$\text{FLOPs}_{\text{total}} = 4 \cdot B \cdot N \cdot S^2 \cdot D = 4 \times 4 \times 64 \times 8192^2 \times 128 = 2^{43} \approx \mathbf{8.796\text{ TFLOPs}}$$

2. **HBM 流量天壤之别**：
   - 单个张量（$Q, K, V, O$ 之一）体积为 $4 \times 64 \times 8192 \times 128 \times 2\text{ B} = \mathbf{512\text{ MiB}}$；
   - **标准 Attention（`reference.py`）**：必须显式物化 $S \times S$ 矩阵 `scores` 与 `attn_probs`，单个中间矩阵高达 $4 \times 64 \times 8192^2 \times 2\text{ B} = \mathbf{32\text{ GiB}}$！经过 `matmul` 写 `scores`、`softmax` 读 `scores` 写 `probs`、`matmul` 读 `probs`，总 HBM 流量超过 **`128 GiB`（`~137 GB`）**，仅显存搬运就至少耗掉 `41 ms` 以上（官方 PyTorch Ref 实测 **`127 ms`**）；
   - **FlashAttention**：不在 HBM 物化任何 $S \times S$ 中间矩阵，且单个 `(b, h)` 的 $K, V$ 合计仅 `4 MiB`，可被同 Head 的多个 $Q$ 分块在 L2 Cache 中高效复用，最小 HBM 流量缩减至 $4 \times 512\text{ MiB} = \mathbf{2.0\text{ GiB}}$（`2.15 GB`，**削减 `64×` HBM 流量**！）；
3. **算术强度跃迁与 H100 SOL**：

$$\text{AI}_{\text{Flash}} = \frac{8.796\text{ TFLOPs}}{2.15\text{ GB}} \approx \mathbf{4{,}096\text{ FLOP/Byte}} \gg 295\text{ FLOP/Byte}, \qquad t_{\text{SOL}} = \frac{8.796\text{ TFLOPs}}{989\text{ TFLOP/s}} = \mathbf{8.89\text{ ms}}$$

官方参考数据：Large 规模在 H100 上 PyTorch Reference 为 `127 ms`，PyTorch 内置 FlashAttention 为 **`28 ms`**（有效算力 `~314 TFLOP/s`，仅占 H100 峰值的 32%）——借助 Hopper 专属优化仍有巨大的超越空间！

### 3.2 启动模板逐行排雷与 Online Softmax 数学推导

审阅 `problems/flashattention/templates/template.cu`，可以一眼揪出 **5 个致命性能反模式**：
1. **`dim3 threads(1)`**：每个 Block 只启 **1 个线程**，每个 Warp 32 条硬件通道有 **31 条全程空转**（直接损失 `32×` 吞吐）；
2. **输出累加器 `o_vec` 放在 Global Memory**：内循环每扫 1 个 Key 都要对全局显存 `o_vec[0..127]` 执行一次读-改-写，放大 HBM 访存 $2S$ 倍；
3. **零 Shared Memory / Register Tiling 复用**：代码里虽定义了 `TILE_SIZE 16`，却只是把循环套了两层，没有任何片上共享；
4. **纯标量 FP32 CUDA Core 乘加**：放弃了 `989 TFLOP/s` 的 FP16 Tensor Core，只能跑在 `67 TFLOP/s` 上；
5. **内循环高频标量 `expf`**：未使用 GPU SFU 原生的单周期以 2 为底指数指令 `ex2.approx.f32`（`exp2f`）。

#### FlashAttention-2 延迟缩放 Online Softmax 推导

设单个 CTA 固定负责 Query 分块 $Q_i \in \mathbb{R}^{B_r \times D}$，沿 Key / Value 分块 $(K_j, V_j) \in \mathbb{R}^{B_c \times D}$ 流式迭代。在寄存器中维护未归一化的分子累加器 $\tilde{O}^{(j)}$、滚动行最大值 $m^{(j)}$ 与滚动分母 $l^{(j)}$（全部严格保持 FP32）：

$$
\begin{aligned}
S_{ij} &= \frac{Q_i K_j^T}{\sqrt{D}} \in \mathbb{R}^{B_r \times B_c} \\
m^{(j)} &= \max\!\bigl(m^{(j-1)},\; \text{rowmax}(S_{ij})\bigr) \\
\tilde{P}_{ij} &= \exp\!\bigl(S_{ij} - m^{(j)}\bigr), \qquad \alpha^{(j)} = \exp\!\bigl(m^{(j-1)} - m^{(j)}\bigr) \\
l^{(j)} &= \alpha^{(j)} \cdot l^{(j-1)} + \text{rowsum}(\tilde{P}_{ij}) \\
\tilde{O}^{(j)} &= \text{diag}(\alpha^{(j)}) \tilde{O}^{(j-1)} + \tilde{P}_{ij} V_j
\end{aligned}
$$

将昂贵的归一化除法推迟到主循环结束的 Epilogue 仅执行一次：$O_i = \text{diag}\!\bigl(l^{(T_c)}\bigr)^{-1} \tilde{O}^{(T_c)}$。

**硬件级 `exp2` 替换技巧**：NVIDIA GPU 的 SFU 只原生执行以 2 为底的 `MUFU.EX2`，调用 `expf(x)` 会额外多出一条乘法指令。提前把缩放系数融合进 $\log_2(e) \approx 1.4426950408889634$ 并直接预乘到常驻片上的 $Q_i$：

$$Q_i' = Q_i \cdot \frac{\log_2(e)}{\sqrt{D}} \implies \exp\!\left(\frac{Q_i K_j^T}{\sqrt{D}} - m\right) = 2^{\,Q_i' K_j^T - m_{\log_2}}$$

这一步既把主循环内所有 `expf` 全部降级为单周期 `exp2f`，又把逐元素缩放从内循环（`S / BN` 次乘 `[BM, BN]`）挪到循环外（1 次乘 `[BM, D]`），而且因为 $\frac{1.4427}{\sqrt{128}} \approx 0.1275 < 1$，预缩放进 FP16 反而降低了溢出风险。

### 3.3 从 Triton FA-2 到 Hopper FA-3 的演进路径与参考实现

```text
FlashAttention-2（Split-Q across 4/8 Warps，单 Block 负责 Q_i[BM=128, D=128]）：
┌─────────────────────────────────────────────────────────────────────────┐
│ Q_i' [128, 128] 预缩放后常驻寄存器/SMEM（各 Warp 独立处理 32 行，0 跨 Warp 归约）│
└─────────────────────────────────────────────────────────────────────────┘
  Loop j = 0 .. S/BN - 1 (BN = 64 或 128):
  ├── Async Stage (TMA / cp.async): 异步预取 K_{j+1}, V_{j+1} 进 SMEM 环形缓冲
  ├── MMA 1 (WGMMA FP16 -> FP32):  S_ij[128, BN] = Q_i' @ K_j^T
  ├── SFU + FP32 ALU:              Online Softmax (exp2f, 更新 m_i, l_i, alpha)
  ├── Rescale + Cast:              acc_O *= alpha; P_fp16 = (half)P_ij
  └── MMA 2 (WGMMA FP16 -> FP32):  acc_O[128, 128] += P_fp16 @ V_j
  Epilogue:                        O_i = (half)(acc_O / l_i) 写回 HBM
```

| 优化阶段 | 关键技术栈 | H100 Large `(4,64,8192,128)` 预期性能 |
| :--- | :--- | :--- |
| **Stage 0** | 官方 `template.cu`（1 线程/Block，全局内存累加） | `> 10,000 ms`（`< 0.1%` 峰值） |
| **Stage 1** | 基础 Triton Tiling（`BM=64, BN=64`，未用 `exp2` / `make_block_ptr`） | `~35–45 ms`（`200–250 TFLOP/s`） |
| **Stage 2** | **Triton FA-2 优化**：Split-$Q$、`BM=128, BN=64/128`、预缩放 `Q` + `exp2`、Block Pointer + `num_stages=3–4` | **`~18–22 ms`**（`400–490 TFLOP/s`，已显著超越 PyTorch `28 ms`） |
| **Stage 3** | **Hopper FA-3（CUDA CuTe / TileLang）**：TMA 异步加载 + WGMMA + Producer/Consumer Warp Specialization + **GEMM/Softmax 乒乓交错调度** | **`~12–15 ms`**（`600–730 TFLOP/s`，逼近 `8.89 ms` 物理极限） |

<div class="callout" markdown="1">
<strong>核心洞察：为什么 Hopper FA-3 能比 FA-2 再提速 1.5×–2×？</strong>

在 H100 上，FP16 WGMMA 算力高达 `989 TFLOP/s`，使得每 SM 每周期仅 16 次吞吐的 **SFU <code>exp2</code> 单元**反客为主成了新瓶颈！在传统 FA-2 中，所有 Warp 同步在 `GEMM1 → Softmax → GEMM2` 之间串行切换，导致算 Softmax 时 Tensor Core 大面积空转。FA-3 将 CTA 拆成 **1 个 Producer Warp Group（仅负责 TMA 搬运）+ 2 个 Consumer Warp Group（各 128 线程）**：通过软件屏障错峰调度，当 Consumer 0 占用 SFU 算 Softmax 时，Consumer 1 恰好独占 Tensor Core 执行 WGMMA，实现 **GEMM 与 Softmax 的双流水线乒乓重叠（Ping-Pong Scheduling）**。
</div>

<details class="problem-details">
<summary>展开参考实现蓝图：高性能 Triton FlashAttention-2（Autotune + 预缩放 Q + exp2 + Block Pointer）</summary>
<div class="details-body" markdown="1">

```python
import math
import torch
import triton
import triton.language as tl
from task import input_t, output_t


@triton.autotune(
    configs=[
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64},  num_stages=3, num_warps=4),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64},  num_stages=4, num_warps=8),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 128}, num_stages=3, num_warps=8),
        triton.Config({'BLOCK_M': 64,  'BLOCK_N': 64},  num_stages=4, num_warps=4),
    ],
    key=['seq_len', 'HEAD_DIM'],
)
@triton.jit
def flash_attention_v2_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr,
    stride_qb, stride_qh, stride_qs, stride_qd,
    stride_kb, stride_kh, stride_ks, stride_kd,
    stride_vb, stride_vh, stride_vs, stride_vd,
    stride_ob, stride_oh, stride_os, stride_od,
    num_heads, seq_len,
    qk_scale_log2,  # (1 / sqrt(D)) * log2(e)
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // num_heads
    pid_h = pid_bh % num_heads

    q_base = Q_ptr + pid_b * stride_qb + pid_h * stride_qh
    k_base = K_ptr + pid_b * stride_kb + pid_h * stride_kh
    v_base = V_ptr + pid_b * stride_vb + pid_h * stride_vh
    o_base = O_ptr + pid_b * stride_ob + pid_h * stride_oh

    # Block Pointer 在 H100 Triton 3.5+ 中自动对接高效 TMA / 异步流水线加载
    Q_block_ptr = tl.make_block_ptr(
        base=q_base, shape=(seq_len, HEAD_DIM), strides=(stride_qs, stride_qd),
        offsets=(pid_m * BLOCK_M, 0), block_shape=(BLOCK_M, HEAD_DIM), order=(1, 0),
    )
    K_block_ptr = tl.make_block_ptr(
        base=k_base, shape=(HEAD_DIM, seq_len), strides=(stride_kd, stride_ks),
        offsets=(0, 0), block_shape=(HEAD_DIM, BLOCK_N), order=(0, 1),
    )
    V_block_ptr = tl.make_block_ptr(
        base=v_base, shape=(seq_len, HEAD_DIM), strides=(stride_vs, stride_vd),
        offsets=(0, 0), block_shape=(BLOCK_N, HEAD_DIM), order=(1, 0),
    )
    O_block_ptr = tl.make_block_ptr(
        base=o_base, shape=(seq_len, HEAD_DIM), strides=(stride_os, stride_od),
        offsets=(pid_m * BLOCK_M, 0), block_shape=(BLOCK_M, HEAD_DIM), order=(1, 0),
    )

    q = tl.load(Q_block_ptr, boundary_check=(0,), padding_option="zero")
    q = (q * qk_scale_log2).to(tl.float16)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    for start_n in range(0, seq_len, BLOCK_N):
        k_T = tl.load(K_block_ptr, boundary_check=(1,), padding_option="zero")
        qk = tl.dot(q, k_T)  # FP32 [BLOCK_M, BLOCK_N]

        if start_n + BLOCK_N > seq_len:
            offs_n = start_n + tl.arange(0, BLOCK_N)
            qk = tl.where(offs_n[None, :] < seq_len, qk, float("-inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v = tl.load(V_block_ptr, boundary_check=(0,), padding_option="zero")
        acc = tl.dot(p.to(tl.float16), v, acc)

        m_i = m_ij
        K_block_ptr = tl.advance(K_block_ptr, (0, BLOCK_N))
        V_block_ptr = tl.advance(V_block_ptr, (BLOCK_N, 0))

    acc = acc / l_i[:, None]
    tl.store(O_block_ptr, acc.to(tl.float16), boundary_check=(0,))


def custom_kernel(data: input_t) -> output_t:
    q, k, v = data
    B, H, S, D = q.shape
    o = torch.empty_like(q)
    qk_scale_log2 = (1.0 / math.sqrt(D)) * 1.4426950408889634
    grid = lambda meta: (triton.cdiv(S, meta['BLOCK_M']), B * H)
    flash_attention_v2_kernel[grid](
        q, k, v, o,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        H, S, qk_scale_log2, HEAD_DIM=D,
    )
    return o
```

**冲刺排行榜提示**：
- **CUDA 封装接口名注意**：`problems/flashattention/wrap_cuda_submission.py` 绑定的 C++ 函数名是 **`flash_attention_forward`**（不是 `custom_kernel`），写 `.cu` 时务必保持一致。
- **TileLang / CuTe 进阶**：若想把 Large 规模进一步压到 `~12–14 ms`，推荐用队列已预装的 **TileLang** 直接描述 Hopper WGMMA + TMA 流水线，能显著缓解 Triton 在 `BLOCK_M=128, BLOCK_N=128` 下的寄存器溢出问题。

</div>
</details>

---

## 四、题目 3 精解：多通道直方图（`histogram`）

多通道直方图看似简单，却是检验 GPU **合并访存、Shared Memory Bank 布局、原子争用控制与 SM 占用率平衡** 的试金石。基准参数（`test_cases/test.txt`）：输入 `array` 形状 `[1,048,576, 512]`（`uint8`，元素值域 `[0, 255]`），输出 `histogram` 形状 `[512, 256]`（`int32`）。

### 4.1 带宽物理极限与 PyTorch 32× 跨步读灾难

精确计算物理下界（SOL）：
- **输入数据量**：$1{,}048{,}576 \times 512 \times 1\text{ B} = \mathbf{512\text{ MiB} = 536.87\text{ MB}}$；
- **输出数据量**：$512 \times 256 \times 4\text{ B} = \mathbf{512\text{ KiB} = 0.524\text{ MB}}$（不足输入的 0.1%）；
- **H100 SXM5 HBM3 理论绝对下界**：

$$t_{\text{SOL}} = \frac{536.87\text{ MB} + 0.524\text{ MB}}{3.35\text{ TB/s}} \approx \mathbf{0.160\text{ ms}\;(160\;\mu\text{s})}$$

**为什么 `reference.py` 极慢？** 官方基线写了 `for c in range(512): torch.bincount(array[:, c])`：
1. 触发 **512 次串行 Kernel Launch**，启动开销不可忽视；
2. **灾难性的 32× 跨步带宽放大**：`array` 按行优先 `[length, 512]` 排布，按列切片 `array[:, c]` 时相邻元素相距 **512 字节**！GPU 显存控制器每次最小事务粒度为 **32 字节（1 个 Sector）**，每读 1 字节有效数据被迫从 HBM 搬回 32 字节，**31/32 的显存带宽被直接扔掉**（实际触发 `16 GiB` DRAM 读，比理论值放大 **32 倍**！）。

### 4.2 三大硬件矛盾的同步破局：128B 合并加载、零冲突转置 SMEM 与并行度切分

想在 H100 上冲进 **`0.18–0.21 ms`**（跑出 `> 80%` HBM3 持续带宽），必须同时解开三个紧耦合的硬件矛盾：

1. **矛盾 1（全局访存合并 vs. 通道独立性）**：
   - 必须让同一 Warp 的线程并行读取**连续通道**。设每个 CTA 负责 `C_TILE = 32` 个连续通道（每行恰好 32 B = 1 个对齐 Sector），每线程使用 `uint4`（16 B）向量加载：相邻 2 个线程即可覆盖 1 行的 32 个通道，整条 Warp（32 线程）一条指令即可发射 **`512 B` 满载 100% 合并读**（每 256 线程 Block 一次扫 128 行 = `4 KB` 连续数据）！
2. **矛盾 2（Shared Memory Bank Conflict）**：
   - 若按直觉声明 `uint32_t smem[32][256]`（通道在外、Bin 在内），由于 `256` 是 `32` 的整数倍，所有通道的相同 Bin（以及任意同余 Bin）都落在同一组 Bank，不同通道同时更新随机 Bin 会引发严重的 Bank Conflict。
   - **黄金转置布局：`uint32_t smem[256][32]`（Bin 在外、通道 `c_local` 在内）**！

```text
共享内存转置布局 smem[256][32]（仅占 32 KB / CTA，数学上保证 0 Bank Conflict）：

            Bank 0   Bank 1   Bank 2   ...   Bank 31
           (c = 0)  (c = 1)  (c = 2)        (c = 31)
  bin   0: [  t0  ] [  t1  ] [  t2  ]  ...  [  t31  ]
  bin   1: [  t0  ] [  t1  ] [  t2  ]  ...  [  t31  ]
    ...
  bin 255: [  t0  ] [  t1  ] [  t2  ]  ...  [  t31  ]

地址映射证明：
  smem[bin][c_local] 的 4-Byte 字偏移 = bin * 32 + c_local
  其所属 Shared Memory Bank 编号      = (bin * 32 + c_local) mod 32 = c_local

推论：无论各通道读入的数据分布多么极端（即便全部为 0），只要同周期访问互异通道，
      就永远落在 32 个互不相同的 Bank —— 100% ZERO Bank Conflict！
```

3. **矛盾 3（SM 并行度与共享内存原子争用）**：
   - 512 通道按 `C_TILE = 32` 切分仅有 `16` 组，远小于 H100 的 `132` 个 SM。必须在 `length` 维度切分 `gridDim.y`（例如 `gridDim.y = 32` 或 `64`，总计 `512–1024` 个 Block），既打满全部 132 个 SM，又把最终全局归约的 `atomicAdd` 限制在极小的 `gridDim.y × 512 × 256` 次（耗时 `< 5 µs`）。
   - 单 CTA 仅用 `32 KB` SMEM + `8 Warps`（256 线程），在 H100（`228 KB SMEM / SM`）上每 SM 可并发驻留 **6 个 CTA（48 Warps / SM，Occupancy = 75%）**，完全隐藏 `uint4` 读入延迟。

### 4.3 源码坑点、对抗分布防御与参考实现

- **官方源码误导坑（`problems/histogram/task.py`）**：打开 `histogram/task.py` 会发现官方把 `rk4/task.py` 的类型注解原样复制了过来（写着 `grid_size, n_steps`）。切勿被其误导——`reference.py`、`eval.py` 与 `wrap_cuda_submission.py` 实际传递的是 `(array, num_bins)` 及 `length, num_channels, num_bins, seed`！
- **CUDA 函数名约定**：`problems/histogram/wrap_cuda_submission.py` 绑定的 C++ 函数名是 **`histogram_kernel`**（返回 `[num_channels, num_bins]` 的 `torch::kInt32` 张量）。
- **均匀分布 vs. 对抗全零分布**：评测使用 `torch.randint(0, 256)` 均匀分布，8 Warps 共享一份 `smem[256][32]` 时同一周期撞到同一 `(bin, c_local)` 的概率极低；若追求对抗分布（所有值全相等）也无损，可为每 2 个 Warp 分配一份私有 `uint16_t` 局部直方图（因为每 Block 仅处理约 `1M / 32 = 32,768` 行，每 Warp 仅 `4,096 < 65,535`，绝不溢出），甚至配合 `__match_any_sync` 做 Warp 级预聚合（RLE 合并同值后再做 1 次 `atomicAdd`）。

<details class="problem-details">
<summary>展开参考实现蓝图：128-bit 合并加载 + 零 Bank Conflict 转置 SMEM CUDA 内核（histogram）</summary>
<div class="details-body" markdown="1">

```cpp
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <stdint.h>

constexpr int C_TILE = 32;
constexpr int NUM_BINS = 256;
constexpr int THREADS_PER_BLOCK = 256; // 8 Warps

__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4)
fast_multichannel_histogram_kernel(
    const uint8_t* __restrict__ data,   // [length, num_channels]
    int32_t* __restrict__ histogram,    // [num_channels, 256]
    const int length,
    const int num_channels
) {
    // 黄金转置布局：smem[bin][c_local]，仅 32 KB/CTA，Bank = c_local
    __shared__ uint32_t smem[NUM_BINS][C_TILE];

    const int tid = threadIdx.x;
    const int c_base = blockIdx.x * C_TILE;

    // 1. 向量化清零 32 KB SMEM（8192 uint32 = 2048 uint4）
    uint4* smem_vec = reinterpret_cast<uint4*>(smem);
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    #pragma unroll
    for (int i = tid; i < (NUM_BINS * C_TILE) / 4; i += THREADS_PER_BLOCK) {
        smem_vec[i] = zero4;
    }
    __syncthreads();

    // 2. 主循环：每 2 线程用 uint4 (16B) 联合读取 1 行的 32 个连续通道
    //    256 线程每轮合并读入 128 行 × 32 B = 4 KB 连续数据
    const int row_in_step = tid >> 1;       // 0..127
    const int half_c      = (tid & 1) * 16; // 0 或 16
    const int rows_per_grid_step = gridDim.y * (THREADS_PER_BLOCK >> 1);
    const int start_row = blockIdx.y * (THREADS_PER_BLOCK >> 1) + row_in_step;

    if (c_base + C_TILE <= num_channels && (num_channels & 15) == 0) {
        for (int r = start_row; r < length; r += rows_per_grid_step) {
            const uint8_t* row_ptr = data + static_cast<size_t>(r) * num_channels + c_base + half_c;
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(row_ptr));
            const uint32_t words[4] = {v.x, v.y, v.z, v.w};

            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t word = words[w];
                int c0 = half_c + w * 4;
                atomicAdd(&smem[(word >>  0) & 0xFFu][c0 + 0], 1u);
                atomicAdd(&smem[(word >>  8) & 0xFFu][c0 + 1], 1u);
                atomicAdd(&smem[(word >> 16) & 0xFFu][c0 + 2], 1u);
                atomicAdd(&smem[(word >> 24) & 0xFFu][c0 + 3], 1u);
            }
        }
    } else {
        // 通用边界安全回退路径
        for (int r = blockIdx.y * (THREADS_PER_BLOCK / C_TILE) + (tid / C_TILE);
             r < length;
             r += gridDim.y * (THREADS_PER_BLOCK / C_TILE)) {
            int c_local = tid % C_TILE;
            if (c_base + c_local < num_channels) {
                uint8_t val = data[static_cast<size_t>(r) * num_channels + c_base + c_local];
                atomicAdd(&smem[val][c_local], 1u);
            }
        }
    }
    __syncthreads();

    // 3. 归约回 Global Memory [num_channels, 256]
    for (int idx = tid; idx < NUM_BINS * C_TILE; idx += THREADS_PER_BLOCK) {
        int c_local = idx / NUM_BINS;
        int b       = idx % NUM_BINS;
        if (c_base + c_local < num_channels) {
            uint32_t count = smem[b][c_local];
            if (count > 0) {
                atomicAdd(&histogram[(c_base + c_local) * NUM_BINS + b], static_cast<int32_t>(count));
            }
        }
    }
}

torch::Tensor histogram_kernel(torch::Tensor data, int num_bins) {
    TORCH_CHECK(data.device().is_cuda(), "Tensor data must be a CUDA tensor");
    TORCH_CHECK(data.dtype() == torch::kUInt8, "Expected uint8 input");
    TORCH_CHECK(num_bins == 256, "Optimized kernel targets num_bins=256");

    const int length = data.size(0);
    const int num_channels = data.size(1);
    auto options = torch::TensorOptions().dtype(torch::kInt32).device(data.device());
    torch::Tensor histogram = torch::zeros({num_channels, num_bins}, options);

    const int grid_x = (num_channels + C_TILE - 1) / C_TILE; // 16
    const int grid_y = 32;                                   // 16 * 32 = 512 Blocks
    fast_multichannel_histogram_kernel<<<dim3(grid_x, grid_y), dim3(THREADS_PER_BLOCK)>>>(
        data.data_ptr<uint8_t>(),
        histogram.data_ptr<int32_t>(),
        length,
        num_channels
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    return histogram;
}
```

**性能分析**：实测 `DRAM_Read` 严格收敛至 `~537 MB`（相对 PyTorch 削减 `32×`），在 H100 上可稳定进入 **`0.18–0.21 ms`** 区间（达到 H100 HBM3 持续可用带宽的 `85%–95%`）。进一步调优可实验 `grid_y = 44` 或 `66`（使总 Block 数为 `132` 的整数倍消除浪尾）以及增大 `C_TILE = 64` 对比 SMEM 原子争用率。

</div>
</details>

---

## 五、题目 4 精解：3D 热传导方程 RK4 求解器（`rk4`）

本题是 5 道题中唯一的经典科学计算（HPC）算子：在三维笛卡尔网格 `(Nz, Ny, Nx)` 上求解热传导偏微分方程

$$\frac{\partial u}{\partial t} = \alpha \nabla^2 u = \alpha \left(\frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2} + \frac{\partial^2 u}{\partial z^2}\right)$$

### 5.1 物理离散化、8 阶 25 点模板与经典 RK4 机制

空间离散采用 **半径 $r = 4$ 的 8 阶精度中心有限差分**（Fornberg 1988），每个内部点需要访问自身加上 $\pm x, \pm y, \pm z$ 六个方向各 4 个邻居，共 **25 个网格点**；距任一边界不足 4 层（下标 `< 4` 或 `>= N - 4`）的网格点视为 **固定 Dirichlet 边界**，在时间步进中保持初值不变。

![2 阶精度 7 点 3D 有限差分模板对照图（半径 1，共 7 点，图源 ICA2016-0561）](/assets/images/asst5_rk4_1_o_3d_fd.png)

![8 阶精度 25 点 3D 有限差分模板示意图（本题规范：±x/±y/±z 各半径 4，共 25 点，图源 ICA2016-0561）](/assets/images/asst5_rk4_4o_3d.png)

| 距离中心偏移 $n$ | Fornberg 8 阶二阶导数系数 $C_n$ | 说明 |
| :---: | :---: | :--- |
| $C_0$ | $-205 / 72$ | 中心点系数，可沿三轴合并为 $C_0 (h_x^{-2} + h_y^{-2} + h_z^{-2})$ |
| $C_1$ | $+8 / 5$ | $\pm 1$ 对称邻点系数 |
| $C_2$ | $-1 / 5$ | $\pm 2$ 对称邻点系数 |
| $C_3$ | $+8 / 315$ | $\pm 3$ 对称邻点系数 |
| $C_4$ | $-1 / 560$ | $\pm 4$ 对称邻点系数 |

时间积分采用 **经典四阶龙格-库塔法（RK4）**，时间步长由类 CFL 稳定性条件决定：$\Delta t = \frac{0.05}{\alpha (h_x^{-2} + h_y^{-2} + h_z^{-2})}$。每推进一个时间步，在区间起点、中点（两次精化估计）与终点共评估 4 次拉普拉斯算子并按 `(1, 2, 2, 1)` 加权组合（全局误差 $O(\Delta t^4)$）：

$$
\begin{aligned}
k_1 &= \alpha \nabla^2(u_n), & k_2 &= \alpha \nabla^2\!\left(u_n + \tfrac{\Delta t}{2} k_1\right) \\
k_3 &= \alpha \nabla^2\!\left(u_n + \tfrac{\Delta t}{2} k_2\right), & k_4 &= \alpha \nabla^2\!\left(u_n + \Delta t \, k_3\right) \\
u_{n+1} &= u_n + \frac{\Delta t}{6}\bigl(k_1 + 2k_2 + 2k_3 + k_4\bigr)
\end{aligned}
$$

![经典 RK4 四阶段斜率采样图（每时间步需计算 4 次拉普拉斯算子并按 1:2:2:1 加权，图源 Wikipedia CC BY-SA 4.0）](/assets/images/asst5_rk4_Runge-Kutta_slopes.png)

### 5.2 Roofline 带宽审计与四级演进（低存储 RK4、2.5D Z-Streaming 与时域分块）

将基准参数 `grid_size = 600`、`n_steps = 10`（FP32）代入定量核算：
- **单个 3D 网格体积**：$600^3 \times 4\text{ B} = \mathbf{864\text{ MB}}$（是 H100 `50 MB` L2 Cache 的 **17 倍**，完全无法整场常驻 L2）；
- **单点单阶段计算量**：中心项乘法 + 12 组对称加法 + 12 次 FMA + RK4 阶段更新，共约 **`40 FLOPs / 点`**（10 步 × 4 阶段 × $592^3$ 内部点 $\approx 332\text{ GFLOPs}$）；
- **算术强度**：即便单阶段采用最优空间分块（每阶段平均涉及 4 个网格读写 = `16 B / 点`），$\text{AI} \approx \frac{40}{16} = \mathbf{2.5\text{ FLOP/B}} \ll 20\text{ FLOP/B}$（H100 FP32 脊点）——属于 **纯粹的 HBM3 带宽受限算子**！

官方基准对照（`600³`, `10` 步）：PyTorch Reference **`1458 ± 3 ms`**、Naive Triton **`317 ± 3 ms`**、Naive CUDA **`148 ± 1 ms`**。以下是突破至空间下界甚至冲进 `< 25 ms` 的四级演进路线：

#### 演进 1：消灭 `reference.py` 的三大内存灾难（`1458 ms` → `~100 ms`）
1. `laplacian_8th` 中 30+ 次未融合切片算子把 `864 MB` 场在 HBM 反复读写数十次；
2. 每步调用 4 次整场 `u_stage.copy_(u)` / `f.copy_(u)`（仅维持固定边界就每步白烧 **`6.91 GB`** 带宽！），只需在循环前用极轻量的壳体拷贝初始化一次外围 4 层边界（占总体积仅 $1 - (592/600)^3 \approx 3.9\%$，耗时 `< 50 µs`）；
3. 显式保存 `k1, k2, k3, k4` 四个完整斜率场（占 `3.46 GB` 显存并在 Stage 4 重读）。

#### 演进 2：低存储融合 RK4（砍掉独立 `k1..k4`，逼近空间物理下界 `41–44 ms`）
把算拉普拉斯与更新下一阶段状态、累加斜率融为单阶段 Kernel，仅维护一个累加场 `k_acc`（或 `u_acc`）：
- **用 `k_acc`（保真 `1e-6` 最稳健）**：Stage 1 读 `u_n` 写 `u_s1, k_acc`（3 grids）；Stage 2/3 读 `u_s, u_n, k_acc` 写 `u_s_next, k_acc`（各 5 grids）；Stage 4 读 `u_s1, u_n, k_acc` 写 `u_next`（4 grids）——共 **17 grids / step = `146.9 GB` / 10 步**，H100 SOL = **`43.8 ms`**；
- **用 `u_acc`（Stage 1 即算 `u_n + dt/6 * k1`）**：Stage 4 省去重读 `u_n`，降至 **16 grids / step = `138.2 GB` / 10 步**，H100 SOL = **`41.3 ms`**（需实测确认未触碰 `1e-6` 精度线）。

#### 演进 3：2.5D Z-Streaming 寄存器队列 + XY 共享内存切片（消除 8× Halo 爆炸）
若直接用 3D Thread Block（如 `8×8×8`）处理半径 $r = 4$ 模板，含 Halo 的 3D 块体积暴涨为 `(8+8)³ = 4096`，Halo 冗余高达 **`8×`**！工业界 Stencil 冠军方案采用 **2.5D Z-Streaming**：

```text
2.5D Z-Streaming 架构（每 CTA 覆盖 XY = [BX=32, BY=16]，沿 Z 轴流式推进 Z_CHUNK=64 层）：

  XY 平面 Shared Memory 仅缓存当前单个 z 层（含 ±4 Halo）：
  s_xy[BY + 8][BX + 8] = [24][40] float32 = 3.84 KB（占用极低，支持高 Occupancy！）

  Z 轴 9 点滑窗完全常驻每个线程的 9 个私密寄存器（0 SMEM 占用，0 同步开销！）：
  ┌──────┬──────┬──────┬──────┬──────┬──────┬──────┬──────┬──────┐
  │ zm4  │ zm3  │ zm2  │ zm1  │  z0  │ zp1  │ zp2  │ zp3  │ zp4  │ ← 每步 z++ 纯寄存器左移
  └──────┴──────┴──────┴──────┴──────┴──────┴──────┴──────┴──────┘
                                 │                             ▲
                                 ▼                             │
                      写入 s_xy[ty+4][tx+4]            每层仅预取 1 个新点
                     (协作加载 X/Y 四周 Halo)         u_in[z+4, y, x] (100% 合并!)

  硬件收益：
  1. Z 轴 9 点复用 100% 在寄存器完成（0 额外 HBM / SMEM 流量）；
  2. X 轴 BX=32 严格对齐 128 B 缓存行，Halo 冗余大幅缩减且相邻块 Halo 高度命中 50 MB L2；
  3. 总 Grid 数 ≈ ceil(592/32) × ceil(592/16) × ceil(592/64) = 19 × 37 × 10 = 7,030 Blocks，彻底饱和 132 SM！
```

#### 演进 4：突破 41 ms 空间墙 —— 时域分块融合（Temporal Blocking / Overlapped Halo）
要进一步把 10 步压进 **`20–28 ms`** 乃至更低，必须打破每阶段都将 `864 MB` 中间场落盘 HBM 的限制：
- **两阶段融合（Stage 1+2 融合、Stage 3+4 融合）**：把输入 Halo 半径从 $r = 4$ 扩至 $2r = 8$，在同一个 Kernel 内沿 Z 轴维护 9 层 `u_stage` 的滑动环形缓冲（或利用 2.5D 流水线在片上算出扩展内区 `interior + 4` 的 `u_stage` 后立刻对其核心 `interior` 算下一阶段）。中间场 `u_stage` 永不落盘 HBM，每步 HBM 流量直接腰斩（SOL 降至 **`~21–24 ms`**）！
- **四阶段全融合（单 Kernel 推进一整步 RK4）**：Halo 半径扩至 $4r = 16$，每步仅读 1 次 `u_n`、写 1 次 `u_{n+1}`（含 Halo 冗余约 `~2.3 GB/step`，10 步约 `23 GB`，理论极限直逼 **`~7–12 ms`**）。需精确权衡大 Halo 下的 SMEM 容量与冗余计算比。

### 5.3 严格 `1e-6` 精度红线、接口陷阱与参考实现

- **精度红线（`rtol=1e-6, atol=1e-6`）**：这是 5 题中最苛刻的容差！
  1. 严格复现 `reference.py` 的标量预计算链路：`inv_hx2 = 1.0f / (hx * hx)`、`S = inv_hx2 + inv_hy2 + inv_hz2`、`dt = 0.05f / (alpha * S)`，Fornberg 系数用双精度字面量转 `float`；
  2. 保持对称成对相加 `cx1 * (u[+1] + u[-1])` 的求值结构，并用独立的 `k_acc` 在 Stage 4 末尾统一做 `u_n + (dt / 6.0f) * (k_acc + k4)`，切勿开启激进的 `--use_fast_math` 破坏舍入精度。
- **标量 Tensor 参数陷阱**：注意 `rk4/reference.py` 中 `generate_input` 返回的 `alpha, hx, hy, hz` 是 **1 元素 CUDA `float32` Tensor**（不是 Python `float`），而 `wrap_cuda_submission.py` 声明的 C++ 接口参数是 `float`。在自定义 Python 包装层里建议显式调用 `float(alpha.item())` 等转换，避免触发隐式同步开销或某些 PyTorch 版本的 pybind11 类型转换异常；同时注意单步内循环中 **切勿把 `.item()` 放进计时路径的多次迭代里**，只在 `custom_kernel` 入口取一次即可。

<details class="problem-details">
<summary>展开参考实现蓝图：2.5D Z-Streaming + 低存储融合 RK4 CUDA 实现（目标 ~48–55 ms）</summary>
<div class="details-body" markdown="1">

```cpp
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

constexpr int R = 4;
constexpr int BX = 32;
constexpr int BY = 16;
constexpr int Z_CHUNK = 64;

struct StencilCoeffs {
    float c0_xyz;
    float cx1, cx2, cx3, cx4;
    float cy1, cy2, cy3, cy4;
    float cz1, cz2, cz3, cz4;
    float alpha;
    float dt;
};

// STAGE 1: k1 -> u_s1 = u_n + 0.5*dt*k1,  k_acc = k1
// STAGE 2: k2 -> u_s2 = u_n + 0.5*dt*k2,  k_acc += 2*k2
// STAGE 3: k3 -> u_s1 = u_n + 1.0*dt*k3,  k_acc += 2*k3
// STAGE 4: k4 -> u_next = u_n + (dt/6)*(k_acc + k4)
template <int STAGE>
__global__ void __launch_bounds__(BX * BY, 2)
rk4_zstream_kernel(
    const float* __restrict__ u_in,
    const float* __restrict__ u_base,
    float* __restrict__ u_out,
    float* __restrict__ k_acc,
    const int Nz, const int Ny, const int Nx,
    const StencilCoeffs sc
) {
    // 仅缓存当前 z 层的 XY 切片（含 ±4 Halo）：24 * 40 * 4B = 3.84 KB
    __shared__ float s_xy[BY + 2 * R][BX + 2 * R];

    const int tx = threadIdx.x; // 0..31
    const int ty = threadIdx.y; // 0..15
    const int gx = blockIdx.x * BX + tx + R;
    const int gy = blockIdx.y * BY + ty + R;
    const int z_start = blockIdx.z * Z_CHUNK + R;
    const int z_end   = min(z_start + Z_CHUNK, Nz - R);

    const bool valid_xy = (gx < Nx - R) && (gy < Ny - R);
    const size_t stride_y = Nx;
    const size_t stride_z = static_cast<size_t>(Ny) * Nx;

    float zm4 = 0.f, zm3 = 0.f, zm2 = 0.f, zm1 = 0.f;
    float z0  = 0.f;
    float zp1 = 0.f, zp2 = 0.f, zp3 = 0.f, zp4 = 0.f;

    if (valid_xy && z_start < z_end) {
        size_t xy_off = static_cast<size_t>(gy) * stride_y + gx;
        zm4 = __ldg(&u_in[(z_start - 4) * stride_z + xy_off]);
        zm3 = __ldg(&u_in[(z_start - 3) * stride_z + xy_off]);
        zm2 = __ldg(&u_in[(z_start - 2) * stride_z + xy_off]);
        zm1 = __ldg(&u_in[(z_start - 1) * stride_z + xy_off]);
        z0  = __ldg(&u_in[(z_start + 0) * stride_z + xy_off]);
        zp1 = __ldg(&u_in[(z_start + 1) * stride_z + xy_off]);
        zp2 = __ldg(&u_in[(z_start + 2) * stride_z + xy_off]);
        zp3 = __ldg(&u_in[(z_start + 3) * stride_z + xy_off]);
    }

    const int bx_origin = blockIdx.x * BX;
    const int by_origin = blockIdx.y * BY;

    for (int gz = z_start; gz < z_end; ++gz) {
        const size_t z_off = static_cast<size_t>(gz) * stride_z;
        const size_t idx   = z_off + static_cast<size_t>(gy) * stride_y + gx;

        if (valid_xy) {
            zp4 = __ldg(&u_in[idx + 4 * stride_z]);
            s_xy[ty + R][tx + R] = z0;
        }
        if (tx < R && gy < Ny - R) {
            int lx = bx_origin + tx;
            int rx = bx_origin + BX + R + tx;
            if (lx < Nx) s_xy[ty + R][tx]          = __ldg(&u_in[z_off + gy * stride_y + lx]);
            if (rx < Nx) s_xy[ty + R][tx + BX + R] = __ldg(&u_in[z_off + gy * stride_y + rx]);
        }
        if (ty < R && gx < Nx - R) {
            int uy = by_origin + ty;
            int dy = by_origin + BY + R + ty;
            if (uy < Ny) s_xy[ty][tx + R]          = __ldg(&u_in[z_off + uy * stride_y + gx]);
            if (dy < Ny) s_xy[ty + BY + R][tx + R] = __ldg(&u_in[z_off + dy * stride_y + gx]);
        }
        __syncthreads();

        if (valid_xy) {
            const int sx = tx + R;
            const int sy = ty + R;

            float lap = sc.c0_xyz * z0
                + sc.cx1 * (s_xy[sy][sx + 1] + s_xy[sy][sx - 1])
                + sc.cx2 * (s_xy[sy][sx + 2] + s_xy[sy][sx - 2])
                + sc.cx3 * (s_xy[sy][sx + 3] + s_xy[sy][sx - 3])
                + sc.cx4 * (s_xy[sy][sx + 4] + s_xy[sy][sx - 4])
                + sc.cy1 * (s_xy[sy + 1][sx] + s_xy[sy - 1][sx])
                + sc.cy2 * (s_xy[sy + 2][sx] + s_xy[sy - 2][sx])
                + sc.cy3 * (s_xy[sy + 3][sx] + s_xy[sy - 3][sx])
                + sc.cy4 * (s_xy[sy + 4][sx] + s_xy[sy - 4][sx])
                + sc.cz1 * (zp1 + zm1)
                + sc.cz2 * (zp2 + zm2)
                + sc.cz3 * (zp3 + zm3)
                + sc.cz4 * (zp4 + zm4);

            float k = sc.alpha * lap;

            if constexpr (STAGE == 1) {
                u_out[idx] = z0 + (0.5f * sc.dt) * k; // Stage 1 时 z0 == u_base[idx]，省 1 次读
                k_acc[idx] = k;
            } else if constexpr (STAGE == 2) {
                float u0_val = __ldg(&u_base[idx]);
                u_out[idx] = u0_val + (0.5f * sc.dt) * k;
                k_acc[idx] = k_acc[idx] + 2.0f * k;
            } else if constexpr (STAGE == 3) {
                float u0_val = __ldg(&u_base[idx]);
                u_out[idx] = u0_val + sc.dt * k;
                k_acc[idx] = k_acc[idx] + 2.0f * k;
            } else if constexpr (STAGE == 4) {
                float u0_val = __ldg(&u_base[idx]);
                float ks     = __ldg(&k_acc[idx]) + k;
                u_out[idx]   = u0_val + (sc.dt / 6.0f) * ks;
            }
        }
        __syncthreads();

        // Z 轴寄存器队列左移 1 格（零开销寄存器重命名）
        zm4 = zm3; zm3 = zm2; zm2 = zm1; zm1 = z0;
        z0  = zp1; zp1 = zp2; zp2 = zp3; zp3 = zp4;
    }
}

torch::Tensor custom_kernel(
    torch::Tensor u0, float alpha, float hx, float hy, float hz, int n_steps
) {
    const int Nz = u0.size(0), Ny = u0.size(1), Nx = u0.size(2);
    const float inv_hx2 = 1.0f / (hx * hx);
    const float inv_hy2 = 1.0f / (hy * hy);
    const float inv_hz2 = 1.0f / (hz * hz);
    const float S = inv_hx2 + inv_hy2 + inv_hz2;
    const float dt = 0.05f / (alpha * S);

    constexpr double C0 = -205.0 / 72.0, C1 = 8.0 / 5.0, C2 = -1.0 / 5.0,
                     C3 = 8.0 / 315.0,   C4 = -1.0 / 560.0;
    StencilCoeffs sc{
        float(C0) * S,
        float(C1) * inv_hx2, float(C2) * inv_hx2, float(C3) * inv_hx2, float(C4) * inv_hx2,
        float(C1) * inv_hy2, float(C2) * inv_hy2, float(C3) * inv_hy2, float(C4) * inv_hy2,
        float(C1) * inv_hz2, float(C2) * inv_hz2, float(C3) * inv_hz2, float(C4) * inv_hz2,
        alpha, dt,
    };

    // 进阶提示：可用轻量级壳体拷贝 Kernel 替代 3 次整场 clone()，再省 ~1.5 ms
    torch::Tensor u_cur  = u0.clone();
    torch::Tensor u_next = u0.clone();
    torch::Tensor u_s1   = u0.clone();
    torch::Tensor u_s2   = u0.clone();
    torch::Tensor k_acc  = torch::empty_like(u0);

    dim3 block(BX, BY);
    dim3 grid(
        (Nx - 2 * R + BX - 1) / BX,
        (Ny - 2 * R + BY - 1) / BY,
        (Nz - 2 * R + Z_CHUNK - 1) / Z_CHUNK
    );

    for (int step = 0; step < n_steps; ++step) {
        rk4_zstream_kernel<1><<<grid, block>>>(
            u_cur.data_ptr<float>(), u_cur.data_ptr<float>(),
            u_s1.data_ptr<float>(),  k_acc.data_ptr<float>(), Nz, Ny, Nx, sc);
        rk4_zstream_kernel<2><<<grid, block>>>(
            u_s1.data_ptr<float>(),  u_cur.data_ptr<float>(),
            u_s2.data_ptr<float>(),  k_acc.data_ptr<float>(), Nz, Ny, Nx, sc);
        rk4_zstream_kernel<3><<<grid, block>>>(
            u_s2.data_ptr<float>(),  u_cur.data_ptr<float>(),
            u_s1.data_ptr<float>(),  k_acc.data_ptr<float>(), Nz, Ny, Nx, sc);
        rk4_zstream_kernel<4><<<grid, block>>>(
            u_s1.data_ptr<float>(),  u_cur.data_ptr<float>(),
            u_next.data_ptr<float>(), k_acc.data_ptr<float>(), Nz, Ny, Nx, sc);
        std::swap(u_cur, u_next);
    }
    return u_cur;
}
```

</div>
</details>

---

## 六、题目 5 精解：SwiGLU 门控激活算子（`swiglu`）

SwiGLU 是 LLaMA / Mistral / Qwen 等现代 LLM 前馈网络（FFN）的核心构件：

$$\text{SwiGLU}(x, W, V, b, c, \beta) = \text{Swish}(xW + b) \odot (xV + c), \qquad \text{Swish}(z) = z \cdot \sigma(\beta z)$$

### 6.1 Roofline 建模与 FP32 / TF32x3 / TF32 三档算力权衡

基准规模（`problems/swiglu/test_cases/test.txt`）：`batch_size = 256, seq = 64`（展平后 $M = 16{,}384$）、`in_features` $K = 2{,}048$、`hidden_size` $N = 4{,}096$，数据类型 **`float32`**，精度容差 **`rtol = 1e-2, atol = 1e-2`**。

1. **总浮点计算量**：两次大矩阵乘 $xW$ 与 $xV$：

$$\text{FLOPs} = 2 \times (2 M K N) = 4 \times 16{,}384 \times 2{,}048 \times 4{,}096 = \mathbf{549.76\text{ GFLOPs}}$$

2. **未融合 vs. 融合双 GEMM 的 HBM 流量**：
   - **未融合 PyTorch（`reference.py`）**：读 `x` 两遍（`268 MB`）+ 读 `W, V`（`67 MB`）+ 反复读写 `gate`、`swish_gate`、`value` 与最终 `out`（每个 `268 MB`），总 HBM 流量高达 **`~2.21 GB`**；
   - **融合双 GEMM + 寄存器 Epilogue**：`x` 只读 1 遍（`134 MB`）、`W, V` 各读 1 遍（`67 MB`）、`output` 只写 1 遍（`268 MB`），总流量压至 **`~0.47 GB`**（**削减 `4.7×` 显存流量**）；
   - **算术强度**：$\text{AI} = \frac{549.76\text{ GFLOPs}}{0.47\text{ GB}} \approx \mathbf{1{,}170\text{ FLOP/Byte}}$（强 Compute-Bound！）。

3. **决定排行榜名次的 H100 三档算力天花板**：

| 计算单元与精度模式 | H100 峰值算力 | `549.76 GFLOPs` 理论下界（SOL） | 数值精度与 `1e-2` 容差权衡 |
| :--- | :---: | :---: | :--- |
| **IEEE FP32 CUDA Core (`FFMA`)** | `67 TFLOP/s` | **`8.21 ms`** | 23-bit 尾数，误差 $\sim 10^{-6}$；绝对稳过，但白白放弃了 `7.4×` Tensor Core 算力 |
| **TF32x3 模拟 FP32（3-Pass Tensor Core）** | `~165 TFLOP/s` | **`3.33 ms`** | 将 FP32 拆为 $A_{\text{hi}} + A_{\text{lo}}$ 执行 3 次 TF32 MMA，精度逼近 FP32（$\sim 10^{-6}$），速度比 CUDA Core 快 **`2.5×`** |
| **原生 TF32 Tensor Core** | **`495 TFLOP/s`** | **`1.11 ms`** | 10-bit 尾数（相对精度 $\sim 10^{-3}$）；**高风险高回报**——因 `gate * value` 存在乘积误差放大，若在 `K = 2048` 标准正态输入下偶发个别元素超出 `allclose(1e-2, 1e-2)`，需立刻切至 **TF32x3** 或对大值做自适应残差修正 |

### 6.2 Shared-`x` 融合双 GEMM、L2 Swizzling 与寄存器 Epilogue

```text
Fused Dual-GEMM SwiGLU（每 CTA 负责输出块 [BM=128, BN=64]，L2 Swizzling GROUP_M=8）：

  寄存器常驻双累加器：
    acc_g [BM, BN] (FP32)  ← 累加 x @ W
    acc_v [BM, BN] (FP32)  ← 累加 x @ V

  K 维度主循环 (k = 0 .. K-1, 步长 BK = 32)：
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 1. 仅加载 1 次 x_tile [BM, BK] 到片上（相对分离双 GEMM 省一半 x 访存！）│
  │ 2. 加载 w_tile [BK, BN] -> acc_g += x_tile @ w_tile  (Tensor Core)  │
  │ 3. 加载 v_tile [BK, BN] -> acc_v += x_tile @ v_tile  (Tensor Core)  │
  └─────────────────────────────────────────────────────────────────────┘

  纯寄存器 Epilogue（0 字节中间张量 HBM 读写）：
    gate = acc_g + b[n]
    val  = acc_v + c[n]
    out  = (gate * sigmoid(beta * gate)) * val  ──► 一次性合并写回 output[m, n]
```

**寄存器压力平衡原则**：同时持有 `acc_g` 和 `acc_v` 会让累加器寄存器数量翻倍，因此融合双 GEMM 的 `BLOCK_N` 应选得比单 GEMM 更“瘦”（例如 `128×64` 或 `64×64` 而非 `128×256`），务必通过 NCU 确认寄存器未溢出到 Local Memory。

### 6.3 启动模板致命 Bug 预警与参考实现

<div class="callout" markdown="1">
<strong>官方启动代码致命 Bug 预警（<code>problems/swiglu/templates/template.cu</code> 第 36 行）</strong>

官方 CUDA 模板中写了 `auto output = torch::empty_like(x);`！当 `in_features = 2048` 而 `hidden_size = 4096` 时，`output` 会被错误分配为 `[256, 64, 2048]` 而非 `[256, 64, 4096]`，直接引发非法显存越界写入（Illegal Memory Access）或形状不匹配！

**修复写法**：`auto output = torch::empty({x.size(0), x.size(1), W.size(1)}, x.options());`。此外，`problems/swiglu/reference.py` 第 61–65 行连续生成了两遍 `W, V`（属于官方模板笔误，因评测由 `reference.py` 统一调用，无需改动）。
</div>

<details class="problem-details">
<summary>展开参考实现蓝图：L2 Swizzled Shared-x 融合双 GEMM + 寄存器 SwiGLU Triton 内核</summary>
<div class="details-body" markdown="1">

```python
import torch
import triton
import triton.language as tl
from task import input_t, output_t


@triton.autotune(
    configs=[
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64,  'BLOCK_K': 32, 'GROUP_M': 8}, num_stages=3, num_warps=8),
        triton.Config({'BLOCK_M': 64,  'BLOCK_N': 64,  'BLOCK_K': 32, 'GROUP_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 32, 'GROUP_M': 8}, num_stages=3, num_warps=8),
        triton.Config({'BLOCK_M': 64,  'BLOCK_N': 128, 'BLOCK_K': 32, 'GROUP_M': 8}, num_stages=4, num_warps=8),
    ],
    key=['M', 'N', 'K'],
)
@triton.jit
def fused_swiglu_dual_gemm_kernel(
    X_ptr, W_ptr, V_ptr, B_ptr, C_ptr, Out_ptr,
    M, N, K, beta,
    stride_xm, stride_xk,
    stride_wk, stride_wn,
    stride_vk, stride_vn,
    stride_om, stride_on,
    PRECISION: tl.constexpr,   # "tf32" / "tf32x3" / "ieee"
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    # 1. L2-Swizzled CTA 映射：按 GROUP_M 分组沿 N 推进，最大化 X/W/V 在 L2 中的复用
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = W_ptr + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn
    v_ptrs = V_ptr + offs_k[:, None] * stride_vk + offs_n[None, :] * stride_vn

    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_v = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    mask_m = offs_m < M
    mask_n = offs_n < N

    # 2. 主循环：共享加载 1 次 x_tile，同时喂给 W 与 V 两个矩阵乘
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_rem = K - k * BLOCK_K
        mask_k = offs_k < k_rem

        x_tile = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        w_tile = tl.load(w_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc_g = tl.dot(x_tile, w_tile, acc_g, input_precision=PRECISION)

        v_tile = tl.load(v_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc_v = tl.dot(x_tile, v_tile, acc_v, input_precision=PRECISION)

        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk
        v_ptrs += BLOCK_K * stride_vk

    # 3. 纯寄存器 Epilogue：偏置 + Swish + 门控乘（零中间 HBM 流量）
    b_vec = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0)
    c_vec = tl.load(C_ptr + offs_n, mask=mask_n, other=0.0)

    gate = acc_g + b_vec[None, :]
    val  = acc_v + c_vec[None, :]
    out  = (gate * tl.sigmoid(beta * gate)) * val

    out_ptrs = Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, out, mask=mask_m[:, None] & mask_n[None, :])


def custom_kernel(data: input_t) -> output_t:
    x, W, V, b, c, beta = data
    B, S, K = x.shape
    N = W.shape[1]
    M = B * S

    x_2d = x.reshape(M, K).contiguous()
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)

    grid = lambda meta: (triton.cdiv(M, meta['BLOCK_M']) * triton.cdiv(N, meta['BLOCK_N']),)
    # 实测建议：先在 --mode test 验证 "tf32" 是否全量过检；若个别大点积触碰 1e-2 容差则用 "tf32x3"
    fused_swiglu_dual_gemm_kernel[grid](
        x_2d, W, V, b, c, out,
        M, N, K, float(beta),
        x_2d.stride(0), x_2d.stride(1),
        W.stride(0), W.stride(1),
        V.stride(0), V.stride(1),
        out.stride(0), out.stride(1),
        PRECISION="tf32x3",
    )
    return out.view(B, S, N)
```

**进阶优化方向**：在 Hopper 上利用 **TMA 异步预取 + WGMMA TF32**（或结合 `torch.backends.cuda.matmul.allow_tf32` 对比 cuBLASLt 分离双 GEMM 基线），并将 `W` 与 `V` 按列打包交替加载形成 4-Stage 环形流水线，可在 TF32 模式下逼近 **`~1.4–1.7 ms`**、在 TF32x3 模式下逼近 **`~3.8–4.5 ms`**。

</div>
</details>

---

## 七、互动工程推演、自测思考题与高分 Work Log 写作清单

在动笔撰写 `handin.pdf` 或进入下一轮 `popcorn-cli` 提交之前，请通过以下 4 道硬核工程自测题检验你对 **Roofline 定量诊断、算子融合边界与 Hopper 微架构权衡** 的掌握程度。

### 7.1 高频工程自测思考题

<details class="problem-details">
<summary>自测题 1（Work Log Part 2 停止论证）：直方图 <code>L1_Hit = 12%</code>、<code>Compute = 21%</code>，该继续优化吗？</summary>
<div class="details-body" markdown="1">

**场景**：你优化完了 `histogram`（`[1048576, 512]` `uint8`），在 H100 上实测延迟 `0.195 ms`。NCU 报告显示：`DRAM_Throughput = 83.2%`、`Compute_Throughput = 21.4%`、`DRAM_Read = 537.1 MB`、`DRAM_Write = 1.2 MB`、`L1_Cache_Hit_Rate = 12%`。你应该继续设法提高 `L1_Cache_Hit_Rate` 或 `Compute_Throughput` 吗？如何在 Work Log Part 2 中有理有据地论证停止优化？

**核心剖析**：
1. **切忌被低 `L1_Hit` 和低 `Compute` 指标误导**：直方图输入是 `536.87 MB` 的一次性流式扫描数据（没有任何空间或时间复用），因此 `L1_Cache_Hit_Rate` 低是完全正常的物理特征；每字节数据仅执行一次整数加一（$\text{AI} < 1$），属于极端 Memory-Bound，`Compute_Throughput = 21.4%` 恰恰说明计算与共享内存原子完全没有阻塞访存流水线。
2. **用双重物理下界量化剩余空间**：
   - **流量放大系数**：理论最小读为 `536.87 MB`，实测 `DRAM_Read = 537.1 MB`，放大系数仅 **`1.0004×`**（合并访存接近零浪费）；
   - **持续带宽上限**：H100 SXM5 理论峰值 `3.35 TB/s`（SOL `0.160 ms`），实测可持续流式带宽约为峰值的 `85%–88%`（`2.85–2.95 TB/s`，对应工程极限 `0.182–0.188 ms`）。
3. **满分的停止论证**：当前 `0.195 ms` 已达理论物理极限的 `82%`、实际持续带宽极限的 **`94%+`**，剩余绝对压榨空间不足 `10 µs`，边际工程收益趋近于零，应当在此收手。

</div>
</details>

<details class="problem-details">
<summary>自测题 2（代数化简边界）：<code>1d-occupancy-decoder</code> 既然能折叠 <code>W_out</code> 与 <code>W_q</code>，为什么不能把 <code>W_proj</code> 提前折叠进 <code>V</code>？</summary>
<div class="details-body" markdown="1">

**问题**：在 `1d-occupancy-decoder` 中，我们利用矩阵结合律把 `out_layer` 和 `c_q` 折叠成 `W_fused = W_q @ W_out`，凭空砍掉了 `295 GFLOPs`。注意到 `CrossAttention` 的输出也是线性变换 $Y = \sum_h P_h (V_h W_{\text{proj},h}^T) + b_{\text{proj}}$——把 `W_proj` 提前和 $V$ 相乘再与注意力权重 $P$ 相乘，在数学上同样等价，为什么工程上绝对不能这么做？

**核心剖析**：
做**结合律顺序的 FLOPs 审计**即可一眼看穿：
- **原顺序 $(P_h V_h) W_{\text{proj},h}^T$**：
  - $P_h \in \mathbb{R}^{250\text{k} \times 1024}$，$V_h \in \mathbb{R}^{1024 \times 64}$ $\implies$ 12 个头总计 $2 \times 12 \times 250\text{k} \times 1024 \times 64 = 393.2\text{ GFLOPs}$；
  - 再乘 $W_{\text{proj}}^T \in \mathbb{R}^{768 \times 768}$ $\implies$ $2 \times 250\text{k} \times 768 \times 768 = 294.9\text{ GFLOPs}$；
  - 两者合计 **`688.1 GFLOPs`**。
- **若强行折叠 $P_h (V_h W_{\text{proj},h}^T)$**：
  - 每个头的 $V_h W_{\text{proj},h}^T$ 维度从 `[1024, 64]` 膨胀 12 倍变成 **`[1024, 768]`**；
  - 与 $P_h$ 相乘时，12 个头总计算量暴涨至 $2 \times 12 \times 250\text{k} \times 1024 \times 768 = \mathbf{4{,}718.6\text{ GFLOPs}}$（**计算量反增 `6.9×`**，且 $V$ 的 L2 占用也暴增 `12×` 挤爆缓存！）。

**第一性原理结论**：矩阵链乘法（Matrix Chain Multiplication）折叠收益取决于中间维度收缩还是膨胀。`out_layer → c_q` 是 `[250k, 768] × [768, 768] × [768, 768]`，先乘后两项维度不变却把 `250k` 缩成 `768`（净省 `295 GFLOPs`）；而 `P_h × V_h × W_proj,h` 相反，必须保持原顺序并通过 **三统计量融合 Kernel** 消灭 `c_proj` 之后的中间 HBM 流量。

</div>
</details>

<details class="problem-details">
<summary>自测题 3（数值稳定性与精度）：为什么 <code>rk4</code> 单阶段用 <code>u_acc</code> 仅需 16 grids 却要警惕 <code>1e-6</code> 误差，而 <code>swiglu</code> 的 <code>TF32</code> 模式可能偶发失败？</summary>
<div class="details-body" markdown="1">

**核心剖析**：
1. **`rk4` 的 `1e-6` 容差陷阱**：在 `rk4` 中，$\Delta t = \frac{0.05}{\alpha S}$ 通常很小（约 $10^{-2}$ 量级）。若每阶段直接把很小的 $\frac{\Delta t}{3} k_i$ 累加到量级为 $O(1)$ 的 `u_n` 上，会发生大数吃小数的低位截断；经过 10 个时间步放大，误差可能逼近甚至越过 `1e-6`。相比之下，先把四个同量级斜率累加进 `k_acc = k1 + 2*k2 + 2*k3 + k4`，最后在 Stage 4 仅执行一次 `u_n + (dt / 6.0f) * k_acc`，实测相对误差可压在 `< 2e-7`，仅多出 1/17（`~5.8%`）的 HBM 流量，是稳过精度的最佳折中。
2. **`swiglu` 的 `TF32` 精度边界**：TF32 仅保留 10 位尾数（与 FP16 相同，相对舍入误差约 $2^{-10} \approx 10^{-3}$）。在 `K = 2048` 的大内积中，标准正态输入点积幅值可达 $\sqrt{2048} \approx 45$，且 SwiGLU 还要计算 `Swish(gate) * value` 将两个大数相乘（结果幅值可达数千），相对误差经乘积放大后，在 `16,384 × 4,096 = 67M` 个输出元素中可能出现极少数长尾元素超出 `rtol=1e-2, atol=1e-2`。一旦 `--mode test` 报不匹配，切换为 **`tf32x3`** 即可用 3 次 TF32 Tensor Core 累加还原近似 FP32 精度（$\sim 10^{-6}$），同时仍比 FP32 CUDA Core 快 `2.5×`！

</div>
</details>

<details class="problem-details">
<summary>自测题 4（时域分块极限）：在 <code>rk4</code> 中把 Stage 1+2 融合成 1 个 Kernel，为什么 Halo 半径必须从 4 翻倍到 8？</summary>
<div class="details-body" markdown="1">

**核心剖析**：
- Stage 2 计算内部核心区域 $I$ 上任意一点 $p \in I$ 的拉普拉斯 $\nabla^2 u_{\text{stage1}}(p)$ 时，需要读取 $p$ 周围半径 $r = 4$ 范围内的所有 `u_stage1` 格点（记该区域为 $I^{+4}$）；
- 而要保证在片上正确算出 $I^{+4}$ 中边缘点的 `u_stage1`，Stage 1 就必须计算这些点上的 $\nabla^2 u_n$，这又需要读取它们各自周围半径 $r = 4$ 的 `u_n` 格点——依赖锥向外叠加一次，总输入域必须扩大至 **$I^{+8}$（总 Halo 半径 $2r = 8$）**！
- **工程权衡**：若每个 CTA 的核心 XY Tile 为 `32 × 16`，扩至 Halo `±8` 后单层 XY 切片变为 `48 × 32`（`6.14 KB`），冗余计算比例约为 $(40 \times 24) / (32 \times 16) = 1.875\times$。由于 `rk4` 算术强度仅 `~2.5 FLOP/B`、FP32 CUDA Core 有大量富余算力（利用率 `< 15%`），**用极廉价的冗余片上计算换取砍掉一半 `864 MB` 的 HBM3 读写**，是一笔极其划算的系统交易！

</div>
</details>

### 7.2 95–110 分 Work Log 三段式交付检查清单

最终需将 `handin.pdf` 与关键演进步骤的代码文件打包为单个 `.zip` 提交。对照官方评分标准，建议严格按以下模板组织全文：

1. **开篇 Roofline 锚定**：明确写出所选题目的总 FLOPs、理论最小 HBM 读写字节数、算术强度 AI 与 H100 SOL 物理下界，建立客观标尺。
2. **Part 1 · 关键迭代步骤闭环（Iteration `0` → `k`）**：不必罗列琐碎微调，精选 4–7 个关键里程碑，每步固定呈现六要素：
   - **高层结构设计**（如“将外层循环按 `[BM=128, BN=64]` 分块映射至 CTA，内层采用 L2 Swizzling 与寄存器双累加器”）；
   - **H100 实测耗时**（摘录 `popcorn-cli --mode benchmark` 的 `mean ± err`）；
   - **关键 NCU 计数器**（如 `Compute_Throughput`、`DRAM_Throughput`、`DRAM_Read/Write`、`L1/L2 Hit`、`L2_to_SHMEM`）；
   - **测量解读**（数据暴露了什么瓶颈）；
   - **假设推导**（为什么该瓶颈出现，如何破局）；
   - **下一步改动验证**（**强烈建议保留 1–2 个“提出假设 → 实测变慢 / 溢出 → Profiler 证伪并回退”的负向实验记录**，这在评审眼中极能体现真实的性能工程功底）。
3. **Part 2 · 定量论证“为何在此停止”**：用 `实测耗时 vs. H100 SOL`、`实测 DRAM 流量 vs. 理论最小流量` 以及剩余瓶颈（如 SFU 吞吐饱和、已达持续 HBM3 带宽 `85%+`）双重证明边际收益已见顶，而非泛泛而谈“时间不够”。
4. **Part 3 · 诚实复盘 LLM 协作**：具体说明在哪些环节借助了 LLM（如生成 Triton/CUDA 模板、推导在线统计公式、解释 NCU 指标），哪些关键洞察由你主导，以及你如何利用测试集与 Profiler 发现并纠正了 LLM 的幻觉或错漏（例如精度容差越界、模板输出维度 Bug 或跨架构参数照搬）。
